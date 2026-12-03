#!/usr/bin/env python3
"""D6-1 / DEF-34 threshold scan (2026-12 rd_followup): how many free registers per SM does the
Level-3 trap need?

kernels/rfprobe.cu is compiled with -maxrregcount=R (NACC = R - 6 live accumulators: exactly R
registers, no spills) and launched with --threads per CTA and --ctas-per-sm x SMs CTAs, so every SM
holds exactly that many CTAs and its register file has

    free = regs_per_sm - ctas_per_sm * warps_per_cta * ceil(R * 32 / 256) * 256

registers left. The kernel runs ~--kernel-ms; a preemptor suspends it at a random point, holds,
resumes. A suspension that returns within --fast-ms took the trap (eviction); otherwise it waited for
the kernel (DEF-34: the trap was not taken). Outputs must match the native golden either way.

  python test_rf_threshold_rd.py --R 255 --threads 128 --ctas-per-sm 2      # 0 free
"""
import argparse, ctypes, os, random, subprocess, sys, time
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)


def build(R):
    src = os.path.join(HERE, "kernels", "rfprobe.cu")
    cache = os.environ.get("XSCHED_TEST_CACHE", os.path.expanduser("~/.cache/xsched_tests"))
    os.makedirs(cache, exist_ok=True)
    so = os.path.join(cache, f"librfprobe_r{R}.so")
    if not os.path.exists(so) or os.path.getmtime(so) < os.path.getmtime(src):
        nvcc = os.path.join(os.environ.get("CUDA_HOME_LOCAL", "/usr/local/cuda"), "bin", "nvcc")
        cxx = os.environ.get("CXX") or ("/usr/bin/g++-13" if os.path.exists("/usr/bin/g++-13") else "g++")
        out = subprocess.run([nvcc, "-ccbin", cxx, "-arch=sm_120", "-O3", f"-maxrregcount={R}", "-Xptxas", "-v",
                              f"-DNACC={R - 6}", "-shared", "-Xcompiler", "-fPIC", "-o", so, src],
                             capture_output=True, text=True)
        if out.returncode != 0:
            raise SystemExit("nvcc failed:\n" + out.stderr[-2000:])
    return so


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--R", type=int, required=True, help="registers per thread")
    ap.add_argument("--threads", type=int, required=True)
    ap.add_argument("--ctas-per-sm", type=int, required=True)
    ap.add_argument("--suspensions", type=int, default=40)
    ap.add_argument("--kernel-ms", type=float, default=10.0)
    ap.add_argument("--fast-ms", type=float, default=2.0)
    ap.add_argument("--hold-us", type=float, default=300.0)
    a = ap.parse_args()
    lib = ctypes.CDLL(build(a.R))
    lib.launch_rfprobe.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_void_p]
    lib.rfprobe_attrs.argtypes = [ctypes.c_int] + [ctypes.POINTER(ctypes.c_int)] * 3
    torch.cuda.set_device(0)
    prop = torch.cuda.get_device_properties(0)
    sms = prop.multi_processor_count
    regs, lmem, maxb = ctypes.c_int(0), ctypes.c_int(0), ctypes.c_int(0)
    rc = lib.rfprobe_attrs(a.threads, ctypes.byref(regs), ctypes.byref(lmem), ctypes.byref(maxb))
    assert rc == 0, rc
    rf = getattr(prop, "regs_per_multiprocessor", 65536)
    warps = (a.threads + 31) // 32
    per_warp = ((regs.value * 32 + 255) // 256) * 256
    free = rf - a.ctas_per_sm * warps * per_warp
    geom = (f"R={regs.value} lmem={lmem.value} threads={a.threads} ctas/sm={a.ctas_per_sm} (max {maxb.value}) "
            f"rf={rf} free={free}")
    if maxb.value != a.ctas_per_sm or free < 0:
        print(f"[RF-THRESH {geom}] SKIP | occupancy does not give exactly {a.ctas_per_sm} CTAs per SM", flush=True)
        return 2
    blocks = a.ctas_per_sm * sms
    lp = torch.cuda.Stream()
    x = torch.rand(4096, device="cuda") + 0.5
    out = torch.empty(blocks * a.threads, device="cuda")
    torch.cuda.synchronize()

    def call(iters):
        rc = lib.launch_rfprobe(ctypes.c_void_p(x.data_ptr()), ctypes.c_void_p(out.data_ptr()), iters, blocks,
                                a.threads, ctypes.c_void_p(lp.cuda_stream))
        assert rc == 0, rc

    call(200); lp.synchronize()
    t0 = time.perf_counter(); call(2000); lp.synchronize(); t2k = time.perf_counter() - t0
    iters = max(200, int(2000 * a.kernel_ms / 1e3 / t2k))
    call(iters); lp.synchronize(); gold = out.clone()
    t0 = time.perf_counter(); call(iters); lp.synchronize(); k_ms = (time.perf_counter() - t0) * 1e3
    det = torch.equal(out, gold)

    from bench_mp_serving_p34 import Bridge
    xs = Bridge()
    hwq, xq = xs.create(lp, 3)
    call(iters); lp.synchronize()                 # first launch (instrumentation)
    rng = random.Random(3)
    lat, bad = [], 0
    for i in range(a.suspensions):
        with torch.cuda.stream(lp):
            out.zero_()
        call(iters)
        time.sleep(rng.uniform(0.2, 0.6) * k_ms / 1e3)   # mid-kernel
        t1 = time.perf_counter()
        xs.pre.XQueueSuspend(xq, 0)
        lat.append((time.perf_counter() - t1) * 1e3)
        time.sleep(a.hold_us / 1e6)
        xs.pre.XQueueResume(xq, 0)
        lp.synchronize()
        if not torch.equal(out, gold):
            bad += 1
    xs.destroy(hwq, xq)
    fast = sum(1 for v in lat if v < a.fast_ms)
    s = sorted(lat)
    ok = det and bad == 0
    print(f"[RF-THRESH {geom}] {'PASS' if ok else 'FAIL'} | trapped (fast < {a.fast_ms} ms) {fast}/{len(lat)} | "
          f"suspend p50 {s[len(s) // 2]:.3f} max {s[-1]:.3f} ms | kernel {k_ms:.1f} ms | wrong {bad} | det {det}",
          flush=True)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())

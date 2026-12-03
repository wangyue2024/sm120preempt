#!/usr/bin/env python3
"""Round 2 P1-a (2026-12-03): drain-only Level-3 for hardware-mbarrier / TMA kernels.

kernels/mbarprobe.cu: each CTA waits on an mbarrier for 1-D bulk copies (TMA) and does a per-iteration
read-modify-write of its global output slot (non-idempotent). Today XSched routes such kernels to the
Level-1 boundary (a suspension waits for the whole kernel). With XSCHED_SM120_MBARRIER_DRAIN=1 they are
instrumented and a suspension only drains: CTAs that have not started exit at the Entry Guardian
(cmd = 3), running CTAs finish, and the restore wave replays the drained CTAs (Mode 1 replay).

The test runs the kernel natively for a golden output, then under a Level-3 XQueue with synchronous
suspensions at random points mid-kernel, and checks every run bitwise. Prints the suspend latency
(synchronous: until the stream is idle) and the route statistics.

  python test_mbarrier_drain_rd.py [--suspensions 40] [--kernel-ms 20] [--waves 8] [--threads 128]
"""
import argparse, ctypes, os, random, subprocess, sys, time
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
ROUTES = ["lv3_killable", "lv1_mbarrier", "lv1_coop", "lv1_cluster", "lv1_graph", "lv1_uninstr", "lv1_short_cta",
          "lv1_glb", "rf_full", "lv1_rf_full", "lv1_no_engine", "starvation_lv1", "lv1_name", "lv3_drain"]


def build():
    src = os.path.join(HERE, "kernels", "mbarprobe.cu")
    cache = os.environ.get("XSCHED_TEST_CACHE", os.path.expanduser("~/.cache/xsched_tests"))
    os.makedirs(cache, exist_ok=True)
    so = os.path.join(cache, "libmbarprobe.so")
    if not os.path.exists(so) or os.path.getmtime(so) < os.path.getmtime(src):
        nvcc = os.path.join(os.environ.get("CUDA_HOME_LOCAL", "/usr/local/cuda"), "bin", "nvcc")
        cxx = os.environ.get("CXX") or ("/usr/bin/g++-13" if os.path.exists("/usr/bin/g++-13") else "g++")
        out = subprocess.run([nvcc, "-ccbin", cxx, "-arch=sm_120", "-O3", "-shared", "-Xcompiler", "-fPIC",
                              "-o", so, src], capture_output=True, text=True)
        if out.returncode != 0:
            raise SystemExit("nvcc failed:\n" + out.stderr[-2000:])
    return so


def route_stats(reset=False):
    try:
        f = ctypes.CDLL("libhalcuda.so").XSm120GetRouteStats
    except (OSError, AttributeError):
        return {}
    arr = (ctypes.c_uint64 * len(ROUTES))()
    n = f(arr, len(ROUTES), 1 if reset else 0)
    return {ROUTES[i]: int(arr[i]) for i in range(min(n, len(ROUTES))) if arr[i]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--suspensions", type=int, default=40)
    ap.add_argument("--kernel-ms", type=float, default=20.0)
    ap.add_argument("--waves", type=int, default=8)
    ap.add_argument("--threads", type=int, default=128)
    ap.add_argument("--chunk", type=int, default=4096, help="floats per bulk copy (multiple of 4)")
    ap.add_argument("--hold-us", type=float, default=300.0)
    ap.add_argument("--tag", default="")
    ap.add_argument("--peer", action="store_true",
                    help="a second Level-3 queue in this process runs normal (Mode 5) kernels and is suspended "
                         "every ~1 ms: its pulses trap the mbarrier kernel's warps, which must take the NO-OP path")
    ap.add_argument("--workload", default="mbar", choices=["mbar", "cudnn-sdpa"],
                    help="mbar: kernels/mbarprobe.cu; cudnn-sdpa: cuDNN fused attention (TMA / mbarrier on sm_120)")
    ap.add_argument("--seq", type=int, default=8192, help="cudnn-sdpa sequence length")
    ap.add_argument("--mixed", action="store_true",
                    help="interleave a normal non-idempotent kernel with the mbarrier kernel on the same stream")
    a = ap.parse_args()
    lib = ctypes.CDLL(build())
    lib.launch_mbar.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int,
                                ctypes.c_int, ctypes.c_void_p]
    lib.mbar_occupancy.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.POINTER(ctypes.c_int)]
    torch.cuda.set_device(0)
    sms = torch.cuda.get_device_properties(0).multi_processor_count
    bps = ctypes.c_int(0)
    assert lib.mbar_occupancy(a.threads, a.chunk, ctypes.byref(bps)) == 0
    blocks = a.waves * sms * max(1, bps.value)
    lp = torch.cuda.Stream()
    inp = torch.rand(64 * a.chunk, device="cuda")
    out = torch.zeros(blocks * a.threads, device="cuda")
    torch.cuda.synchronize()

    mix = torch.ones(1 << 20, device="cuda")

    def call(iters):
        with torch.cuda.stream(lp):
            out.zero_()
            if a.mixed:
                mix.fill_(1.0)
        rc = lib.launch_mbar(ctypes.c_void_p(inp.data_ptr()), ctypes.c_void_p(out.data_ptr()), iters, a.chunk,
                             blocks, a.threads, ctypes.c_void_p(lp.cuda_stream))
        assert rc == 0, rc
        if a.mixed:
            with torch.cuda.stream(lp):
                for _ in range(8):
                    mix.mul_(1.0001).add_(0.5)         # non-idempotent chain after the mbarrier kernel
            rc = lib.launch_mbar(ctypes.c_void_p(inp.data_ptr()), ctypes.c_void_p(out.data_ptr()), iters // 4,
                                 a.chunk, blocks, a.threads, ctypes.c_void_p(lp.cuda_stream))
            assert rc == 0, rc

    if a.workload == "cudnn-sdpa":
        from torch.nn.attention import sdpa_kernel, SDPBackend
        q = torch.randn(2, 16, a.seq, 128, device="cuda", dtype=torch.bfloat16)
        o = torch.empty_like(q)
        reps = {"n": 1}

        def call(iters):                               # iters = repetitions of the attention call
            with torch.cuda.stream(lp), sdpa_kernel(SDPBackend.CUDNN_ATTENTION):
                for _ in range(max(1, iters // 1000)):
                    o.copy_(torch.nn.functional.scaled_dot_product_attention(q, q, q, is_causal=True))
        blocks = -1

        def result():
            return (o.clone(),)
    else:
        def result():
            return (out.clone(), mix.clone()) if a.mixed else (out.clone(),)

    def same(r, g):
        return all(torch.equal(x, y) for x, y in zip(r, g))

    if a.workload == "cudnn-sdpa":
        call(1000); lp.synchronize()
        t0 = time.perf_counter(); call(1000); lp.synchronize(); t1 = time.perf_counter() - t0
        iters = 1000 * max(1, int(a.kernel_ms / 1e3 / t1))
    else:
        call(20); lp.synchronize()
        t0 = time.perf_counter(); call(200); lp.synchronize(); t200 = time.perf_counter() - t0
        iters = max(20, int(200 * a.kernel_ms / 1e3 / t200))
    call(iters); lp.synchronize(); gold = result()
    t0 = time.perf_counter(); call(iters); lp.synchronize(); k_ms = (time.perf_counter() - t0) * 1e3
    det = same(result(), gold)

    from bench_mp_serving_p34 import Bridge
    xs = Bridge()
    hwq, xq = xs.create(lp, 3)
    route_stats(reset=True)
    call(iters); lp.synchronize()                    # first launch (instrumentation)
    first_ok = same(result(), gold)
    import threading
    stop = threading.Event()
    peer_stat = {"suspends": 0, "bad": 0}
    if a.peer:
        ps = torch.cuda.Stream()
        px = torch.randn(1024, 1024, device="cuda") / 32
        with torch.cuda.stream(ps):
            pg = px.clone()
            for _ in range(4):
                pg = torch.tanh(pg @ px)
        ps.synchronize()
        phwq, pxq = xs.create(ps, 3)

        def peer():
            r = random.Random(11)
            while not stop.is_set():
                with torch.cuda.stream(ps):
                    y = px.clone()
                    for _ in range(4):
                        y = torch.tanh(y @ px)
                time.sleep(r.uniform(0.3, 1.2) / 1e3)
                xs.pre.XQueueSuspend(pxq, 1)
                time.sleep(0.0002)
                xs.pre.XQueueResume(pxq, 0)
                peer_stat["suspends"] += 1
                ps.synchronize()
                if not torch.equal(y, pg):
                    peer_stat["bad"] += 1
        pth = threading.Thread(target=peer, daemon=True)
        pth.start()
    rng = random.Random(7)
    lat, bad = [], 0
    for i in range(a.suspensions):
        call(iters)
        time.sleep(rng.uniform(0.15, 0.7) * k_ms / 1e3)   # mid-kernel
        t1 = time.perf_counter()
        xs.pre.XQueueSuspend(xq, 1)                     # synchronous: until the queue's stream is idle
        lat.append((time.perf_counter() - t1) * 1e3)
        time.sleep(a.hold_us / 1e6)
        xs.pre.XQueueResume(xq, 0)
        lp.synchronize()
        if not same(result(), gold):
            bad += 1
    # with --peer: also some runs that are never suspended (the peer's pulses hit them with cmd 0)
    unsusp_bad = 0
    for i in range(10 if a.peer else 0):
        call(iters); lp.synchronize()
        if not same(result(), gold):
            unsusp_bad += 1
    stop.set()
    rs = route_stats()
    if a.peer:
        pth.join()
        xs.destroy(phwq, pxq)
    xs.destroy(hwq, xq)
    pulses = -1
    try:
        g = ctypes.CDLL("libhalcuda.so").XSm120Pulses
        g.restype = ctypes.c_uint64
        pulses = int(g())
    except (OSError, AttributeError):
        pass
    drains = -1
    try:
        g = ctypes.CDLL("libhalcuda.so").XSm120DrainOnlyRounds
        g.restype = ctypes.c_uint64
        drains = int(g())
    except (OSError, AttributeError):
        pass
    s = sorted(lat)
    ok = det and first_ok and bad == 0 and unsusp_bad == 0 and peer_stat["bad"] == 0
    mode = "lv1" if os.environ.get("XSCHED_SM120_MBARRIER_DRAIN") == "0" else "drain"
    mode += "+cudnn-sdpa" if a.workload == "cudnn-sdpa" else ""
    mode += "+peer" if a.peer else ""
    mode += "+mixed" if a.mixed else ""
    print(f"[MBAR-DRAIN {mode}{(' ' + a.tag) if a.tag else ''}] {'PASS' if ok else 'FAIL'} | blocks {blocks} "
          f"({a.waves} waves x {sms} SM x {bps.value}/SM) iters {iters} kernel {k_ms:.1f} ms | suspend (sync) "
          f"p50 {s[len(s) // 2]:.3f} p90 {s[int(len(s) * .9)]:.3f} max {s[-1]:.3f} ms | wrong {bad}/{len(lat)} "
          f"| det {det} first {first_ok} | unsuspended-with-peer wrong {unsusp_bad} | peer suspends "
          f"{peer_stat['suspends']} wrong {peer_stat['bad']} | pulses {pulses} drain rounds {drains} | routes {rs}",
          flush=True)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())

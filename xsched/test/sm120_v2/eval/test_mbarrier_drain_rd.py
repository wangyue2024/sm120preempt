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
          "lv1_glb", "rf_full", "lv1_rf_full", "lv1_no_engine", "starvation_lv1", "lv1_name", "lv3_drain", "lv1_clc"]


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
    ap.add_argument("--workload", default="mbar", choices=["mbar", "cudnn-sdpa", "fp8-rowwise"],
                    help="mbar: kernels/mbarprobe.cu; cudnn-sdpa: cuDNN fused attention (TMA / mbarrier on sm_120); "
                         "fp8-rowwise: torch._scaled_mm with row-wise scales (CUTLASS sm120 TMA GEMM)")
    ap.add_argument("--gemm", type=int, default=8192, help="fp8-rowwise: M = N = K")
    ap.add_argument("--stale-scan", action="store_true",
                    help="R2-25: after every suspended run, count CTA state entries left non-zero on idle streams")
    ap.add_argument("--unsuspended", type=int, default=10,
                    help="with --peer: runs that are never suspended (only the peer's pulses hit them)")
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

    snapshots = {}                                     # R2-28: inputs / goldens must stay unchanged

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
    elif a.workload == "fp8-rowwise":
        g = torch.Generator(device="cuda").manual_seed(5)
        a8 = (torch.randn(a.gemm, a.gemm, device="cuda", generator=g) / 4).to(torch.float8_e4m3fn)
        b8 = (torch.randn(a.gemm, a.gemm, device="cuda", generator=g) / 4).to(torch.float8_e4m3fn).t()
        sa = torch.rand(a.gemm, 1, device="cuda", generator=g) + 0.5
        sb = torch.rand(1, a.gemm, device="cuda", generator=g) + 0.5
        acc = torch.zeros(a.gemm, a.gemm, device="cuda", dtype=torch.bfloat16)
        for _n, _t in (("fp8 A", a8), ("fp8 B", b8), ("scale a", sa), ("scale b", sb)):
            snapshots[_n] = (_t, _t.view(torch.uint8).cpu().clone() if _t.dtype == torch.float8_e4m3fn
                             else _t.cpu().clone())

        def call(iters):                               # iters = repetitions; acc makes the chain non-idempotent
            with torch.cuda.stream(lp):
                acc.zero_()
                for _ in range(max(1, iters // 1000)):
                    acc.mul_(0.5).add_(torch._scaled_mm(a8, b8, sa, sb, out_dtype=torch.bfloat16))
        blocks = -1

        def result():
            return (acc.clone(),)
    else:
        def result():
            return (out.clone(), mix.clone()) if a.mixed else (out.clone(),)

    def same(r, g):
        return all(torch.equal(x, y) for x, y in zip(r, g))

    if a.workload in ("cudnn-sdpa", "fp8-rowwise"):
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
    snapshots["golden"] = (gold[0], gold[0].cpu().clone())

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
        snapshots["peer px"] = (px, px.cpu().clone())
        snapshots["peer golden"] = (pg[0] if isinstance(pg, tuple) else pg, (pg[0] if isinstance(pg, tuple) else pg).cpu().clone())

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
                    if peer_stat["bad"] <= 3:                  # diagnostics: how wrong, and where
                        d = (y - pg).abs()
                        nz = torch.nonzero(d.flatten()).flatten()
                        peer_stat.setdefault("diag", []).append(
                            (peer_stat["suspends"], int(nz.numel()), float(d.max()),
                             int(nz[0]) if nz.numel() else -1, int(nz[-1]) if nz.numel() else -1))
        pth = threading.Thread(target=peer, daemon=True)
        pth.start()
    rng = random.Random(7)
    lat, bad = [], 0
    diag = []
    stale_runs, stale_max, stale_scanned = 0, 0, 0
    try:
        stale_fn = ctypes.CDLL("libhalcuda.so").XSm120DebugStaleCtaStates if a.stale_scan else None
    except (OSError, AttributeError):
        stale_fn = None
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
            if bad <= 2 and a.workload == "fp8-rowwise":        # diagnostics: which 128x128 tiles differ
                r0, g0 = result()[0].float(), gold[0].float()
                d = (r0 - g0).abs()
                n = d.shape[0] // 128
                tiles = (d.reshape(n, 128, n, 128).amax(dim=(1, 3)) > 0)
                ratio = (r0 / g0.where(g0 != 0, torch.ones_like(g0)))[d > 0]
                diag.append((i, int((d > 0).sum()), int(tiles.sum()), n * n, float(d.max()),
                             float(ratio.median()) if ratio.numel() else 0.0))
        if stale_fn is not None:
            v = [ctypes.c_uint64(0) for _ in range(3)]
            stale_fn(*[ctypes.byref(x) for x in v])
            stale_scanned = max(stale_scanned, v[1].value)
            if v[0].value:
                stale_runs += 1
                stale_max = max(stale_max, v[0].value)
    # with --peer: also some runs that are never suspended (the peer's pulses hit them with cmd 0)
    unsusp_bad = 0
    for i in range(a.unsuspended if a.peer else 0):
        call(iters); lp.synchronize()
        if not same(result(), gold):
            unsusp_bad += 1
    stop.set()
    rs = route_stats()
    if a.peer:
        pth.join()
        xs.destroy(phwq, pxq)
    torch.cuda.synchronize()
    code_verify = ""
    if os.environ.get("XSCHED_SM120_DEBUG_CODE_VERIFY") == "1":
        try:
            cv = [ctypes.c_uint64(0), ctypes.c_uint64(0)]
            ctypes.CDLL("libhalcuda.so").XSm120DebugVerifyCode(ctypes.byref(cv[0]), ctypes.byref(cv[1]))
            code_verify = f" | code images checked {cv[0].value} corrupted {cv[1].value}"
        except (OSError, AttributeError):
            pass
    changed = []
    for _n, (_t, _c) in snapshots.items():
        _now = _t.view(torch.uint8).cpu() if _t.dtype == torch.float8_e4m3fn else _t.cpu()
        if not torch.equal(_now, _c):
            changed.append(f"{_n} ({int((_now != _c).sum())} elems)")
    xs.destroy(hwq, xq)
    # R2-28: after the queues are gone, recompute natively (no XQueue, no suspension)
    post_native = ""
    if a.peer:
        call(iters); lp.synchronize()
        fp8_ok = same(result(), gold)
        with torch.cuda.stream(ps):
            y = px.clone()
            for _ in range(4):
                y = torch.tanh(y @ px)
        ps.synchronize()
        post_native = f" | native after destroy: main {'ok' if fp8_ok else 'WRONG'} peer {'ok' if torch.equal(y, pg) else 'WRONG'}"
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
    ok = det and first_ok and bad == 0 and unsusp_bad == 0 and peer_stat["bad"] == 0 and stale_runs == 0 and not changed
    mode = "lv1" if os.environ.get("XSCHED_SM120_MBARRIER_DRAIN") == "0" else "drain"
    mode += ("+" + a.workload) if a.workload != "mbar" else ""
    mode += "+peer" if a.peer else ""
    mode += "+mixed" if a.mixed else ""
    print(f"[MBAR-DRAIN {mode}{(' ' + a.tag) if a.tag else ''}] {'PASS' if ok else 'FAIL'} | blocks {blocks} "
          f"({a.waves} waves x {sms} SM x {bps.value}/SM) iters {iters} kernel {k_ms:.1f} ms | suspend (sync) "
          f"p50 {s[len(s) // 2]:.3f} p90 {s[int(len(s) * .9)]:.3f} max {s[-1]:.3f} ms | wrong {bad}/{len(lat)} "
          f"| det {det} first {first_ok} | unsuspended-with-peer wrong {unsusp_bad}/{a.unsuspended if a.peer else 0} | peer suspends "
          f"{peer_stat['suspends']} wrong {peer_stat['bad']} | pulses {pulses} drain rounds {drains} | routes {rs}"
          + (f" | stale CTA states: {stale_runs}/{len(lat)} runs, max {stale_max} of {stale_scanned} entries"
             if stale_fn is not None else "")
          + (f" | peer diag (iter, n_wrong, max_abs, first, last) {peer_stat['diag']}" if peer_stat.get("diag") else "")
          + (f" | diag (run, n_wrong, wrong_tiles, tiles, max_abs, median_ratio) {diag}" if diag else "")
          + (f" | INPUTS CHANGED: {changed}" if changed else (" | inputs intact" if snapshots else ""))
          + code_verify + post_native,
          flush=True)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())

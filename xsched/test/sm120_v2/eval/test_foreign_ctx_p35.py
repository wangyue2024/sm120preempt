#!/usr/bin/env python3
"""Phase 3.5 (OBS-8 / OBS-22): does a Level-3 BAR0 pulse hit a *foreign* CUDA context?

The BAR0 STOP_TRIGGER pulse is GPU-wide. Without MPS, contexts time-share the graphics engine; a
pulse fired while another context is resident traps that context's warps, which have no XSched
trap handler installed. This test runs, on the same GPU:

  victim     a native process (no XSched libraries) that loops a GEMM chain and checks every result
             against its own golden (reports wrong results, CUDA errors, exit status);
  aggressor  this process: a Level-3 XQueue running GEMMs that a preemptor thread suspends and
             resumes every few hundred microseconds.

Both are the caller's own processes. Run it only on a GPU with no other tenant (guarded runner).

  python test_foreign_ctx_p35.py [--seconds 20] [--gap-us 600] [--victim-only]
Environment: NATIVE_LD_LIBRARY_PATH for the victim (default /usr/lib/x86_64-linux-gnu).
"""
import argparse, json, os, random, subprocess, sys, threading, time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

VICTIM = r'''
import json, sys, time, torch
torch.backends.cuda.matmul.allow_tf32 = False
secs = float(sys.argv[1])
torch.manual_seed(1)
a = torch.randn(2048, 2048, device="cuda") / 64
x0 = torch.randn(2048, 2048, device="cuda")
def chain():
    x = x0
    for _ in range(8):
        x = torch.tanh(a @ x)
    return x
gold = chain().clone(); torch.cuda.synchronize()
n = bad = 0; err = ""
t_end = time.time() + secs
try:
    while time.time() < t_end:
        y = chain(); torch.cuda.synchronize()
        n += 1
        if not torch.equal(y, gold):
            bad += 1
except Exception as e:
    err = f"{type(e).__name__}: {str(e).splitlines()[0][:200]}"
print("VICTIM " + json.dumps({"iters": n, "wrong": bad, "error": err}), flush=True)
'''


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seconds", type=float, default=20.0)
    ap.add_argument("--gap-us", type=float, default=600.0)
    ap.add_argument("--hold-us", type=float, default=200.0)
    ap.add_argument("--no-victim", action="store_true", help="control: aggressor only (no foreign context)")
    ap.add_argument("--agg-linear", action="store_true",
                    help="aggressor uses F.linear(x, W) with W [N,K] (vLLM's layout: 'tn' cuBLAS kernels, split-K for small M)")
    ap.add_argument("--agg-shapes", default="",
                    help="aggressor bf16 GEMM shapes M,K,N;M,K,N;... (default: one 4096^3 GEMM). "
                         "e.g. vLLM Qwen2.5-3B prefill projections: 8192,2048,2560;8192,2048,22016;8192,11008,2048")
    ap.add_argument("--victim-only", action="store_true", help="control run: no aggressor")
    a = ap.parse_args()
    susp_stat = ''
    env = {k: v for k, v in os.environ.items() if not k.startswith("XSCHED_")}
    env["LD_LIBRARY_PATH"] = os.environ.get("NATIVE_LD_LIBRARY_PATH", "/usr/lib/x86_64-linux-gnu")
    env.pop("LD_PRELOAD", None)
    victim = None if a.no_victim else subprocess.Popen([sys.executable, "-c", VICTIM, str(a.seconds + 4)], env=env,
                                                       stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    if victim is not None:
        time.sleep(4)                               # victim context created and running
    n_pre, agg_err = 0, ""
    agg_iters = agg_bad = -1
    if not a.victim_only:
        import torch
        torch.cuda.set_device(0)
        lp = torch.cuda.Stream()
        shapes = [tuple(int(v) for v in t.split(",")) for t in a.agg_shapes.split(";") if t] or [(4096, 4096, 4096)]
        with torch.cuda.stream(lp):
            ops = []                                 # 2026-12 (rd_followup K-69): aggressor checked too
            for (M, K, N) in shapes:
                x = torch.randn(M, K, device="cuda", dtype=torch.bfloat16) / 64
                if a.agg_linear:
                    w = torch.randn(N, K, device="cuda", dtype=torch.bfloat16) / 64
                    ops.append((x, w, torch.nn.functional.linear(x, w)))
                else:
                    w = torch.randn(K, N, device="cuda", dtype=torch.bfloat16) / 64
                    ops.append((x, w, torch.mm(x, w)))
        lp.synchronize()
        agg_iters = agg_bad = 0
        from bench_mp_serving_p34 import Bridge
        xs = Bridge()
        hwq, xq = xs.create(lp, 3)
        stop = threading.Event()
        susp_ms, susp_rt = [], []

        def preemptor():
            nonlocal n_pre
            rng = random.Random(5)
            while not stop.is_set():
                time.sleep(rng.uniform(0.3, 1.7) * a.gap_us / 1e6)
                t_s = time.perf_counter()
                rt_s = time.time_ns()
                xs.pre.XQueueSuspend(xq, 1)
                susp_ms.append((time.perf_counter() - t_s) * 1e3)
                susp_rt.append((rt_s, time.time_ns()))
                time.sleep(a.hold_us / 1e6)
                xs.pre.XQueueResume(xq, 0)
                n_pre += 1

        th = threading.Thread(target=preemptor, daemon=True)
        th.start()
        t_end = time.time() + a.seconds
        try:
            while time.time() < t_end:
                with torch.cuda.stream(lp):
                    mm = torch.nn.functional.linear if a.agg_linear else torch.mm
                    ys = [(mm(x, w), g) for (x, w, g) in ops for _ in range(max(1, 4 // len(ops)))]
                lp.synchronize()
                agg_iters += 1
                agg_bad += sum(0 if torch.equal(y, g) else 1 for (y, g) in ys)
        except Exception as e:
            agg_err = f"{type(e).__name__}: {str(e).splitlines()[0][:160]}"
        stop.set()
        th.join()
        xs.destroy(hwq, xq)
        if susp_rt and os.environ.get("A3_SUSP_LOG"):        # K-109: (start, end) CLOCK_REALTIME per sync suspend
            with open(f"{os.environ['A3_SUSP_LOG']}.{os.getpid()}", "w") as f:
                f.writelines(f"{b} {e}\n" for b, e in susp_rt)
        if susp_ms:
            q = sorted(susp_ms)
            susp_stat = (f" | suspend latency (sync) p50 {q[len(q) // 2]:.3f} p90 {q[int(len(q) * .9)]:.3f} "
                         f"p99 {q[int(len(q) * .99)]:.3f} max {q[-1]:.3f} ms")
    vrc = "-"
    if victim is not None:
        out, _ = victim.communicate(timeout=a.seconds + 120)
        v = {"iters": 0, "wrong": 0, "error": "no report"}
        for line in out.splitlines():
            if line.startswith("VICTIM "):
                v = json.loads(line[7:])
        vrc = victim.returncode
        hit = v["wrong"] > 0 or v["error"] != "" or victim.returncode != 0
    else:
        v, hit = {"iters": 0, "wrong": 0, "error": "none (--no-victim)"}, False
    pulses = settles = resettles = -1
    hbstat = '-'
    evstat = ''
    if not a.victim_only:   # 2026-12: show whether pulses were actually fired (block mode withholds them)
        try:
            import ctypes
            f = ctypes.CDLL("libhalcuda.so").XSm120Pulses
            f.restype = ctypes.c_uint64
            pulses = int(f())
            g = getattr(ctypes.CDLL("libhalcuda.so"), "XSm120FenceSettles", None)
            if g is not None:
                g.restype = ctypes.c_uint64
                settles = int(g())
            h = getattr(ctypes.CDLL("libhalcuda.so"), "XSm120FenceResettles", None)
            if h is not None:
                h.restype = ctypes.c_uint64
                resettles = int(h())
            hb = getattr(ctypes.CDLL("libhalcuda.so"), "XSm120HeartbeatStats", None)
            if hb is not None:
                hg, ht = ctypes.c_uint64(0), ctypes.c_uint64(0)
                hb(ctypes.byref(hg), ctypes.byref(ht))
                hbstat = f"{hg.value}/{ht.value}"
            ev = getattr(ctypes.CDLL("libhalcuda.so"), "XSm120EvictStats", None)
            if ev is not None and os.environ.get("XSCHED_SM120_EVICT_STATS") == "1":
                vals = [ctypes.c_uint64(0) for _ in range(5)]
                ev(*[ctypes.byref(x) for x in vals])
                evstat = (f" | evict stats (K-108): rounds {vals[0].value} with Mode 5 evictions {vals[4].value} | "
                          f"CTAs evicted {vals[1].value} drained {vals[2].value} mode1 {vals[3].value}")
        except Exception:
            pulses = -1
    mode = "victim-only" if a.victim_only else f"aggressor lv3 gap {a.gap_us:.0f} us"
    print(f"[FOREIGN-CTX {mode}] victim {'HIT' if hit else 'unaffected'} | victim iters {v['iters']} wrong {v['wrong']} "
          f"rc {vrc} error '{v['error']}' | aggressor suspensions {n_pre} pulses {pulses} (fence settles {settles} re-settles {resettles} heartbeat gates/timeouts {hbstat}) "
          f"error '{agg_err}' | aggressor iters {agg_iters} wrong GEMMs {agg_bad} | "
          f"foreign_ctx={os.environ.get('XSCHED_SM120_FOREIGN_CTX', 'fence (default)')}{evstat}{susp_stat}", flush=True)
    return 1 if (hit or agg_bad > 0 or agg_err) else 0


if __name__ == "__main__":
    sys.exit(main())

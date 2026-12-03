#!/usr/bin/env python3
"""Phase 3.5: several busy Level-3 XQueues in one process, each suspended / resumed independently.

The BAR0 pulse is GPU-wide, so a suspension of queue A traps the warps of queue B's kernels as well,
including while B is in the middle of its own restore wave. Each queue runs a chain of
non-idempotent in-place updates (t.addmm_(a, t) -- a re-executed or half-restored kernel changes the
result) and its own preemptor thread suspends and resumes it at random times. The final tensors must
be bit-identical to a native run of the same sequence.

usage: test_multiqueue_lv3_p35.py [--queues 3] [--steps 300] [--n 1024] [--preempt independent|group]

--preempt group (D3, 2026-12): one preemptor suspends ALL queues together (as the scheduler does when a
high-priority task arrives), bracketed by XSm120SuspendBatchBegin/End; with XSCHED_SM120_BATCH_PREEMPT=1
the queues of the context are trapped by one pulse, otherwise one pulse per busy queue. Reports the
group suspension latency (first Suspend call -> all queues suspended).
--preempt sched: no preemptor thread; a high-priority queue submits a short GEMM every ~gap and the
in-process scheduler (XSCHED_SCHEDULER=LCL XSCHED_POLICY=HPF, set in the environment) suspends all
low-priority queues in one operation (the executor's SuspendBatch path). Reports the HP latency.
"""
import argparse, ctypes, os, random, subprocess, sys, threading, time
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)



def pulses_fired():
    try:
        import ctypes
        f = ctypes.CDLL("libhalcuda.so").XSm120Pulses
        f.restype = ctypes.c_uint64
        return int(f())
    except Exception:
        return -1


def recovery_pulses():
    """Recovery pulses fired by the SM120 trap engine so far (OBS-21 investigation)."""
    try:
        import ctypes
        f = ctypes.CDLL("libhalcuda.so").XSm120RecoveryPulses
        f.restype = ctypes.c_uint64
        return int(f())
    except Exception:
        return -1

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--queues", type=int, default=3)
    ap.add_argument("--level", type=int, default=3, choices=[1, 3], help="XQueue level of the queues (D5-2 fault test)")
    ap.add_argument("--steps", type=int, default=300)
    ap.add_argument("--n", type=int, default=1024)
    ap.add_argument("--gap-us", type=float, default=1500.0)
    ap.add_argument("--hold-us", type=float, default=300.0)
    ap.add_argument("--allow-display", action="store_true", help="keep the pulse rate on a display GPU")
    ap.add_argument("--watchdog-s", type=float, default=20.0, help="dump queue state if the run takes longer")
    ap.add_argument("--procs", type=int, default=1, help="run this many processes, each with --queues queues "
                                                          "(cross-process pulses; DEF-38 host-wide lock)")
    ap.add_argument("--preempt", default="independent", choices=["independent", "group", "sched"])
    ap.add_argument("--rank", type=int, default=-1, help=argparse.SUPPRESS)
    ap.add_argument("--sync-dir", default="", help=argparse.SUPPRESS)
    a = ap.parse_args()
    if a.procs > 1 and a.rank < 0:
        import tempfile
        sync = tempfile.mkdtemp(prefix="multiq_")
        args = [x for x in sys.argv[1:]]
        kids = [subprocess.Popen([sys.executable, os.path.abspath(__file__)] + args + ["--rank", str(r), "--sync-dir", sync])
                for r in range(a.procs)]
        rcs = [k.wait() for k in kids]
        mode = os.environ.get("XSCHED_SM120_HOST_PULSE_GATE", "1")
        print(f"[MULTIQ-LV3 procs={a.procs} host_gate={mode}] {'PASS' if all(r == 0 for r in rcs) else 'FAIL'} | "
              f"process exit codes {rcs}", flush=True)
        return 0 if all(r == 0 for r in rcs) else 1
    torch.cuda.set_device(0)
    # OBS-14: on a GPU that drives a display, frequent pulses make the desktop's time-slice context
    # switches hit warps inside the trap handler (Xid 109). Use a 4x lower rate there.
    # (`display_active` reports Disabled on a PRIME / Wayland desktop GPU; graphics processes do not lie.)
    try:
        smi = subprocess.run(["nvidia-smi", "-i", "0"], capture_output=True, text=True, timeout=20).stdout
    except Exception:
        smi = ""
    graphics = any(f.split()[5:6] in (["G"], ["C+G"]) for f in smi.splitlines() if f.startswith("|") and "MiB" in f)
    if graphics and not a.allow_display:
        a.gap_us, a.hold_us = a.gap_us * 4, a.hold_us * 2
        print(f"[MULTIQ-LV3] display GPU: gap {a.gap_us:.0f} us, hold {a.hold_us:.0f} us", flush=True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.manual_seed(0)
    streams = [torch.cuda.Stream() for _ in range(a.queues)]
    # T-30: the first version (t.addmm_(A, t, beta=.5, alpha=.5) with A ~ randn/n) halved t every step
    # (all zeros after ~150 steps, so later comparisons were vacuous) and aliased the GEMM output with
    # its input (non-deterministic early steps). Now: a bounded chaotic recurrence without aliasing,
    # two non-idempotent kernels per step (u = 0.5 u + 0.5 A t in place, then u = tanh(u) in place,
    # swap t <-> u), checked at 12 checkpoints; any corruption spreads to every later checkpoint.
    A = [torch.randn(a.n, a.n, device="cuda") * (1.5 / a.n ** 0.5) for _ in range(a.queues)]
    T0 = [torch.randn(a.n, a.n, device="cuda") * 0.5 for _ in range(a.queues)]
    torch.cuda.synchronize()                      # T-26: inputs from the legacy stream
    every = max(1, a.steps // 12)

    def run_all():
        cps = [[] for _ in range(a.queues)]
        ts, us = [None] * a.queues, [None] * a.queues
        for q in range(a.queues):
            with torch.cuda.stream(streams[q]):
                ts[q], us[q] = T0[q].clone(), T0[q] * 0.25
        for i in range(1, a.steps + 1):
            for q in range(a.queues):
                with torch.cuda.stream(streams[q]):
                    us[q].addmm_(A[q], ts[q], beta=0.5, alpha=0.5)
                    us[q].tanh_()
                    ts[q], us[q] = us[q], ts[q]
                    if i % every == 0:
                        cps[q].append(ts[q].clone())   # on the queue's stream (T-29)
        for s in streams:
            s.synchronize()
        return cps

    gold = run_all()
    gold2 = run_all()
    det = all(torch.equal(x, y) for gq, g2q in zip(gold, gold2) for x, y in zip(gq, g2q))
    valid = all(float(gq[-1].abs().mean()) > 0.05 for gq in gold)

    from bench_mp_serving_p34 import Bridge
    xs = Bridge()
    if a.preempt == "sched":
        if os.environ.get("XSCHED_SCHEDULER") != "LCL" or os.environ.get("XSCHED_POLICY") != "HPF":
            print("[MULTIQ-LV3] --preempt sched needs XSCHED_SCHEDULER=LCL XSCHED_POLICY=HPF", flush=True)
            return 2
        qs = [xs.create(s, 3, prio=0) for s in streams]
        hp_stream = torch.cuda.Stream()
        hp_q = xs.create(hp_stream, 1, prio=2)
        HA = torch.randn(512, 512, device="cuda")
        torch.cuda.synchronize()
    else:
        qs = [xs.create(s, a.level) for s in streams]
    run_all()                                      # first launches (instrumentation)
    stop = threading.Event()
    n_pre = [0] * a.queues

    def preemptor(q):
        rng = random.Random(100 + q)
        xq = qs[q][1]
        while not stop.is_set():
            time.sleep(rng.uniform(0.3, 1.7) * a.gap_us / 1e6)
            xs.pre.XQueueSuspend(xq, 1)
            time.sleep(a.hold_us / 1e6)
            xs.pre.XQueueResume(xq, 0)
            n_pre[q] += 1

    group_lat = []
    hal = ctypes.CDLL("libhalcuda.so")
    has_batch = hasattr(hal, "XSm120SuspendBatchBegin")

    def group_preemptor():
        rng = random.Random(100)
        while not stop.is_set():
            time.sleep(rng.uniform(0.3, 1.7) * a.gap_us / 1e6)
            t1 = time.perf_counter()
            if has_batch:
                hal.XSm120SuspendBatchBegin()
            for _, xq in qs:
                xs.pre.XQueueSuspend(xq, 0)
            if has_batch:
                hal.XSm120SuspendBatchEnd()
            group_lat.append(time.perf_counter() - t1)
            time.sleep(a.hold_us / 1e6)
            for _, xq in qs:
                xs.pre.XQueueResume(xq, 0)
            for q in range(a.queues):
                n_pre[q] += 1

    hp_lat = []

    def hp_client():
        rng = random.Random(7)
        while not stop.is_set():
            time.sleep(rng.uniform(0.3, 1.7) * a.gap_us / 1e6)
            t1 = time.perf_counter()
            with torch.cuda.stream(hp_stream):
                HB = HA @ HA
            hp_stream.synchronize()
            hp_lat.append(time.perf_counter() - t1)
            del HB

    if a.preempt == "group":
        ths = [threading.Thread(target=group_preemptor, daemon=True)]
    elif a.preempt == "sched":
        ths = [threading.Thread(target=hp_client, daemon=True)]
    else:
        ths = [threading.Thread(target=preemptor, args=(q,), daemon=True) for q in range(a.queues)]
    for th in ths:
        th.start()
    torch.cuda.synchronize()
    finished = threading.Event()

    def watchdog():
        # Diagnostics for a stall: dump every Level-3 queue's host stage, control header and CTA
        # states (XSm120DumpStreams needs no CUDA context and takes no locks) and the GPU load.
        for k in range(3):
            if finished.wait(a.watchdog_s if k == 0 else 10.0):
                return
            print(f"[MULTIQ-LV3] watchdog: run not finished after {a.watchdog_s + 10 * k:.0f} s", flush=True)
            try:
                ctypes.CDLL("libhalcuda.so").XSm120DumpStreams()
                u = subprocess.run(["nvidia-smi", "-i", "0", "--query-gpu=utilization.gpu,power.draw",
                                    "--format=csv,noheader"], capture_output=True, text=True, timeout=20).stdout
                print(f"[MULTIQ-LV3] watchdog: GPU {u.strip()}", flush=True)
            except Exception as e:
                print(f"[MULTIQ-LV3] watchdog: dump failed: {e}", flush=True)

    threading.Thread(target=watchdog, daemon=True).start()
    if a.rank >= 0:                                 # start the stress phase of all processes together
        open(os.path.join(a.sync_dir, f"ready.{a.rank}"), "w").close()
        t_wait = time.time() + 120
        while len([f for f in os.listdir(a.sync_dir) if f.startswith("ready.")]) < a.procs and time.time() < t_wait:
            time.sleep(0.01)
    print("[MULTIQ-LV3] STRESS_START", flush=True)   # D5-2 fault test: kill point reference
    t0 = time.perf_counter()
    got = run_all()
    wall = time.perf_counter() - t0
    finished.set()
    stop.set()
    for th in ths:
        th.join()
    for hwq, xq in qs:
        xs.destroy(hwq, xq)
    if a.preempt == "sched":
        xs.destroy(*hp_q)
    bad = [q for q in range(a.queues) if any(not torch.equal(x, y) for x, y in zip(got[q], gold[q]))]
    ok = det and valid and not bad
    mode = os.environ.get("XSCHED_SM120_CTX_PULSE_GATE", "1")
    tag = f" rank={a.rank}" if a.rank >= 0 else ""
    if a.preempt == "sched":
        bops, bst = ctypes.c_uint64(0), ctypes.c_uint64(0)
        if hasattr(hal, "XSm120BatchStats"):
            hal.XSm120BatchStats(ctypes.byref(bops), ctypes.byref(bst))
        hl = sorted(hp_lat)
        pct = lambda p: hl[min(len(hl) - 1, int(p * len(hl)))] * 1e3 if hl else float("nan")
        tag += f" preempt=sched batch={os.environ.get('XSCHED_SM120_BATCH_PREEMPT', '0')}"
        print(f"[MULTIQ-LV3 SCHED] hp requests {len(hl)} | hp latency p50 {pct(0.5):.3f} p90 {pct(0.9):.3f} "
              f"p99 {pct(0.99):.3f} max {pct(1.0):.3f} ms | batched pulses {bops.value} streams {bst.value}", flush=True)
    if a.preempt == "group":
        bops, bst = ctypes.c_uint64(0), ctypes.c_uint64(0)
        if hasattr(hal, "XSm120BatchStats"):
            hal.XSm120BatchStats(ctypes.byref(bops), ctypes.byref(bst))
        gl = sorted(group_lat)
        pct = lambda p: gl[min(len(gl) - 1, int(p * len(gl)))] * 1e3 if gl else float("nan")
        batch_env = os.environ.get("XSCHED_SM120_BATCH_PREEMPT", "0")
        tag += f" preempt=group batch={batch_env}"
        print(f"[MULTIQ-LV3 GROUP] suspensions {len(gl)} | group suspend p50 {pct(0.5):.3f} p90 {pct(0.9):.3f} "
              f"p99 {pct(0.99):.3f} max {pct(1.0):.3f} ms | batched pulses {bops.value} streams {bst.value}", flush=True)
    print(f"[MULTIQ-LV3 q={a.queues}{tag} pulse_gate={mode}] {'PASS' if ok else 'FAIL'} | steps {a.steps} | "
          f"wrong queues {bad} | preemptions {n_pre} | pulses {pulses_fired()} recovery pulses {recovery_pulses()} | wall {wall:.2f}s | checkpoints {len(gold[0])} valid {valid} | native deterministic {det}", flush=True)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())

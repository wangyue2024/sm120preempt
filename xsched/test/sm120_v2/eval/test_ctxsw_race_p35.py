#!/usr/bin/env python3
"""DEF-27 experiment: what makes a Level-3 trap window collide fatally with a time-slice context switch.

Two processes share the GPU without MPS (two time-sliced contexts):
  lp    Level-3 XQueue; launches kernels/ctxsw_race.cu back to back (one of four bodies, --mode) while
        a preemptor thread suspends / resumes it every ~--gap-us; checks every result against a native
        golden; prints progress (suspensions, pulses) every 0.5 s so the exposure before a failure is known.
  peer  Level-1 XQueue (so XSched installs its trap handler in this context and registers it as a
        tenant: pulses that land in its time slice take the no-op path), keeps the GPU busy with ALU
        kernels so a context switch is requested at every time-slice expiry (default 2048 us).
Optional: --timeslice-us sets both contexts' TSG time slice (cuXtraSetTimeslice); --no-peer runs the
lp alone (control: no context switches). Xid events are counted from dmesg (run as root).

Hypothesis H1 (doc: advisor_discussion_sources/03): a fatal collision needs the switch request to arrive
while the warps of one CTA are still entering the trap (warps split between the driver's switch path and
our BAR.SYNC.TRAP); it predicts more failures for bodies that delay trap entry (sleep, mem) and no
dependence on the handler length (smem). The alternative predicts failures growing with the handler time.

usage: test_ctxsw_race_p35.py --mode alu|sleep|mem|smem [--seconds 60] [--no-peer] [--timeslice-us N]
"""
import argparse, ctypes, json, os, random, signal, subprocess, sys, threading, time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
MODES = {"alu": 0, "sleep": 1, "mem": 2, "smem": 3}
STOP_FILE = "/tmp/xsched_ctxsw_race.stop"


def build():
    src = os.path.join(HERE, "kernels", "ctxsw_race.cu")
    cache = os.environ.get("XSCHED_TEST_CACHE", os.path.expanduser("~/.cache/xsched_tests"))
    os.makedirs(cache, exist_ok=True)
    so = os.path.join(cache, "libctxsw_race.so")
    if not os.path.exists(so) or os.path.getmtime(so) < os.path.getmtime(src):
        nvcc = os.path.join(os.environ.get("CUDA_HOME_LOCAL", "/usr/local/cuda"), "bin", "nvcc")
        cxx = os.environ.get("CXX") or ("/usr/bin/g++-13" if os.path.exists("/usr/bin/g++-13") else "g++")
        r = subprocess.run([nvcc, "-ccbin", cxx, "-arch=sm_120", "-O3", "-shared", "-Xcompiler", "-fPIC",
                            "-o", so, src], capture_output=True, text=True)
        if r.returncode != 0:
            raise SystemExit("nvcc failed:\n" + r.stderr[-2000:])
    return so


def hal_fn(name, restype=ctypes.c_uint64, argtypes=None):
    f = getattr(ctypes.CDLL("libhalcuda.so"), name)
    f.restype = restype
    if argtypes is not None:
        f.argtypes = argtypes
    return f


def counter(name):
    try:
        return int(hal_fn(name)())
    except Exception:
        return -1


MODE_NAMES = {0: "WFI", 1: "CTA", 2: "CILP"}


def ctxsw_mode(set_to=None):
    """Compute preemption mode of the current context (phase B, 2026-12): optionally set it first."""
    cu = ctypes.CDLL("libcuda.so.1")
    ctx = ctypes.c_void_p()
    assert cu.cuCtxGetCurrent(ctypes.byref(ctx)) == 0 and ctx.value
    st = None
    if set_to is not None:
        st = int(hal_fn("XSm120SetComputePreemptMode", ctypes.c_uint, [ctypes.c_void_p, ctypes.c_int])(ctx, set_to))
    m = int(hal_fn("XSm120GetComputePreemptMode", ctypes.c_int, [ctypes.c_void_p])(ctx))
    return MODE_NAMES.get(m, str(m)) + ("" if st is None else f"(set st=0x{st:x})")


STAGE_NAMES = {1: "wait-pulse-mutex", 2: "wait-other-restores", 3: "tenant-check", 31: "read-header",
               32: "wait-prior-restore", 33: "queue-cmd-writes", 4: "sync-cmd-writes",
               5: "wait-trap-inflight", 50: "residency-fence", 51: "pulse", 6: "wait-drain",
               10: "restore:wait-locks", 11: "restore:prepare", 12: "restore:sync-writes", 20: "reset:sync"}


def stage_stats():
    """Per-stage time of PreemptStream / PrepareRestore (XSm120StageStats, phase A4); {} if unavailable."""
    try:
        f = hal_fn("XSm120StageStats", ctypes.c_int, [ctypes.POINTER(ctypes.c_uint64)] * 3 + [ctypes.c_int])
    except Exception:
        return {}
    n = 64
    sm, cn, mx = (ctypes.c_uint64 * n)(), (ctypes.c_uint64 * n)(), (ctypes.c_uint64 * n)()
    k = f(sm, cn, mx, n)
    return {STAGE_NAMES.get(i, str(i)): {"n": int(cn[i]), "mean_us": round(sm[i] / cn[i] / 1e3, 1),
                                         "max_us": round(mx[i] / 1e3, 1)}
            for i in range(k) if cn[i]}


def set_timeslice(us):
    """Set the current context's TSG time slice; returns (before, after) in us."""
    cu = ctypes.CDLL("libcuda.so.1")
    ctx = ctypes.c_void_p()
    assert cu.cuCtxGetCurrent(ctypes.byref(ctx)) == 0 and ctx.value
    get = hal_fn("cuXtraGetTimeslice", ctypes.c_size_t, [ctypes.c_void_p])
    before = int(get(ctx))
    if us > 0:
        s = hal_fn("cuXtraSetTimeslice", ctypes.c_int, [ctypes.c_void_p, ctypes.c_size_t])
        s(ctx, us)
    return before, int(get(ctx))


class Kernel:
    def __init__(self, a, torch, stream):
        self.lib = ctypes.CDLL(build())
        self.lib.launch_ctxsw_race.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_void_p,
                                               ctypes.c_uint, ctypes.c_void_p, ctypes.c_int, ctypes.c_int,
                                               ctypes.c_void_p]
        self.torch, self.stream, self.mode = torch, stream, MODES[a.mode]
        sms = torch.cuda.get_device_properties(0).multi_processor_count
        self.blocks, self.threads, self.sleep_ns = a.blocks_per_sm * sms, a.threads, a.sleep_ns
        self.chain, self.mask = None, 0
        with torch.cuda.stream(stream):
            if self.mode == 2:
                n = 1 << a.chain_log2
                perm = torch.randperm(n, device="cuda", generator=torch.Generator(device="cuda").manual_seed(11))
                chain = torch.empty(n, dtype=torch.int64, device="cuda")
                chain[perm] = torch.roll(perm, -1)
                self.chain, self.mask = chain.to(torch.int32), n - 1
            self.out = torch.empty(self.blocks * self.threads, device="cuda")
        stream.synchronize()
        if a.iters > 0:
            self.iters = a.iters
        else:
            # Calibrate to about --kernel-ms per launch (native, alone on the GPU, after a warm-up).
            self.iters = 64
            self.time_one(); self.time_one()
            for _ in range(8):
                t = self.time_one()
                if t > 0.3 * a.kernel_ms:
                    break
                self.iters *= 4
            for _ in range(2):
                self.iters = max(16, int(self.iters * a.kernel_ms / max(self.time_one(), 1e-3)))
        self.kernel_ms = self.time_one()

    def launch(self):
        rc = self.lib.launch_ctxsw_race(self.mode, self.iters, self.sleep_ns,
                                        ctypes.c_void_p(self.chain.data_ptr() if self.chain is not None else 0),
                                        self.mask, ctypes.c_void_p(self.out.data_ptr()), self.blocks, self.threads,
                                        ctypes.c_void_p(self.stream.cuda_stream))
        assert rc == 0, rc

    def time_one(self):
        self.launch(); self.stream.synchronize()
        t0 = time.perf_counter(); self.launch(); self.stream.synchronize()
        return (time.perf_counter() - t0) * 1e3


def role_lp(a):
    if a.lp_force_mode1:   # B6: Mode 1 eviction (no state save, no CTA-level barrier in the handler)
        os.environ["XSCHED_SM120_FORCE_MODE1"] = "1"
    import torch
    torch.cuda.set_device(0)
    s = torch.cuda.Stream()
    k = Kernel(a, torch, s)
    gold = k.out.clone(); s.synchronize()
    k.launch(); s.synchronize()
    det = torch.equal(k.out, gold)
    from bench_mp_serving_p34 import Bridge
    xs = Bridge()
    hwq, xq = xs.create(s, 3)
    ts = set_timeslice(a.lp_timeslice_us)
    want = {"default": None, "cta": 1, "wfi": 0, "cilp": 2}[a.lp_ctxsw_mode]
    pm = ctxsw_mode(want)
    print(f"LP_READY mode={a.mode} iters={k.iters} kernel_ms={k.kernel_ms:.2f} blocks={k.blocks} "
          f"threads={k.threads} timeslice={ts} det={det} preempt={pm}", flush=True)
    stop, n_susp, lat = threading.Event(), [0], []
    # Phase record (survives a crash): 1 in XQueueSuspend, 2 suspended, 3 in XQueueResume, 4 running.
    import mmap
    pf = open(a.phase_file, "w+b"); pf.write(b"\0" * 64); pf.flush()
    ph = mmap.mmap(pf.fileno(), 64)

    def phase(code):
        ph[0:16] = f"{code} {n_susp[0]:<12d}".encode()[:16].ljust(16)
        ph[16:40] = f"{time.time():.6f}".encode().ljust(24)

    nvtx = torch.cuda.nvtx if a.nvtx else None
    lp_ctx = ctypes.c_void_p()
    assert ctypes.CDLL("libcuda.so.1").cuCtxGetCurrent(ctypes.byref(lp_ctx)) == 0 and lp_ctx.value
    noop_fn = (hal_fn("XSm120TestNoopPulse2", ctypes.c_int, [ctypes.c_void_p, ctypes.c_int])
               if a.lp_action in ("noop", "noop-fenced", "noop-held") else None)
    fenced = {"noop-fenced": 1, "noop-held": 2}.get(a.lp_action, 0)
    noop_pulse = (lambda: noop_fn(lp_ctx, fenced)) if noop_fn is not None else None
    noop_rc = {}

    def preemptor():
        rng = random.Random(5)
        while not stop.is_set():
            time.sleep(rng.uniform(0.3, 1.7) * a.gap_us / 1e6)
            if noop_pulse is not None:   # B6: pulse only, nothing written, nothing evicted
                phase(5)
                if nvtx: nvtx.range_push("noop_pulse")
                rc = noop_pulse()
                if nvtx: nvtx.range_pop()
                noop_rc[rc] = noop_rc.get(rc, 0) + 1
                phase(4)
                n_susp[0] += 1
                continue
            phase(1)
            if nvtx: nvtx.range_push(f"suspend {n_susp[0]}")
            t0 = time.perf_counter()
            xs.pre.XQueueSuspend(xq, 1)
            lat.append((time.perf_counter() - t0) * 1e6)
            if nvtx: nvtx.range_pop()
            phase(2)
            time.sleep(a.hold_us / 1e6)
            phase(3)
            if nvtx: nvtx.range_push(f"resume {n_susp[0]}")
            xs.pre.XQueueResume(xq, 0)
            if nvtx: nvtx.range_pop()
            phase(4)
            n_susp[0] += 1

    th = threading.Thread(target=preemptor, daemon=True)
    th.start()
    t_end, t_prog, calls, bad = time.time() + a.seconds, 0.0, 0, 0
    while time.time() < t_end:
        for _ in range(8):
            k.launch()
        s.synchronize()
        calls += 8
        if not torch.equal(k.out, gold):
            bad += 1
        if time.time() - t_prog > 0.5:
            t_prog = time.time()
            print(f"PROG susp={n_susp[0]} pulses={counter('XSm120Pulses')} recovery={counter('XSm120RecoveryPulses')} "
                  f"calls={calls} bad={bad}", flush=True)
    stop.set(); th.join()
    s.synchronize()
    lat.sort()
    print("LP_RESULT " + json.dumps({"susp": n_susp[0], "pulses": counter("XSm120Pulses"),
                                     "recovery": counter("XSm120RecoveryPulses"), "calls": calls, "bad": bad,
                                     "susp_us_p50": lat[len(lat) // 2] if lat else None,
                                     "susp_us_p99": lat[int(len(lat) * 0.99)] if lat else None,
                                     "noop_rc": noop_rc}), flush=True)
    print("LP_STAGES " + json.dumps(stage_stats()), flush=True)
    try:                                   # round 2: Mode 5 evictions vs Guardian drains (XSCHED_SM120_EVICT_STATS=1)
        ev = ctypes.CDLL("libhalcuda.so").XSm120EvictStats
        vals = [ctypes.c_uint64(0) for _ in range(5)]
        ev(*[ctypes.byref(x) for x in vals])
        print("LP_EVICT " + json.dumps({"rounds": vals[0].value, "rounds_with_evictions": vals[4].value,
                                        "ctas_evicted": vals[1].value, "ctas_drained": vals[2].value,
                                        "mode1": vals[3].value,
                                        "starvation_fallbacks": int(ctypes.CDLL("libhalcuda.so").XSm120StarvationFallbacks())
                                        if hasattr(ctypes.CDLL("libhalcuda.so"), "XSm120StarvationFallbacks") else -1}),
              flush=True)
    except (OSError, AttributeError):
        pass
    xs.destroy(hwq, xq)


def role_peer(a):
    import torch
    torch.cuda.set_device(0)
    s = torch.cuda.Stream()
    pa = argparse.Namespace(**vars(a)); pa.mode = "alu"; pa.kernel_ms = a.peer_kernel_ms; pa.iters = 0
    k = Kernel(pa, torch, s)
    gold = k.out.clone(); s.synchronize()
    from bench_mp_serving_p34 import Bridge
    xs = Bridge()
    hwq, xq = xs.create(s, 1)          # Level 1: trap handler installed, tenant registered, never pulses
    ts = set_timeslice(a.peer_timeslice_us)
    print(f"PEER_READY mode={a.peer_mode} kernel_ms={k.kernel_ms:.2f} timeslice={ts} preempt={ctxsw_mode()}",
          flush=True)
    # peer_mode: busy = launch continuously (always a runnable switch target);
    #            idle = resident tenant that never launches after setup (no runnable work to switch TO);
    #            duty = launch a burst then sleep so a runnable target exists only `--peer-duty` of the time.
    t_end, calls, bad = time.time() + a.seconds + 30, 0, 0
    while time.time() < t_end and not os.path.exists(a.peer_stop):
        if a.peer_mode == "idle":
            time.sleep(0.02)
            continue
        for _ in range(4):
            k.launch()
        s.synchronize()
        calls += 4
        if not torch.equal(k.out, gold):
            bad += 1
        if a.peer_mode == "duty" and a.peer_duty < 1.0:
            burst = 4 * k.kernel_ms / 1e3           # wall time of the burst just launched
            time.sleep(burst * (1.0 / max(a.peer_duty, 1e-3) - 1.0))
    print("PEER_RESULT " + json.dumps({"mode": a.peer_mode, "calls": calls, "bad": bad}), flush=True)
    xs.destroy(hwq, xq)


def dmesg_xids():
    try:
        out = subprocess.run(["dmesg"], capture_output=True, text=True, errors="replace").stdout.splitlines()
    except Exception:
        return None
    return [l for l in out if "NVRM: Xid" in l]


def health():
    nat = dict(os.environ, LD_LIBRARY_PATH=os.environ.get("NATIVE_LD_LIBRARY_PATH", "/usr/lib/x86_64-linux-gnu"))
    try:
        r = subprocess.run([sys.executable, "-c", "import torch; x=torch.ones(1<<20,device='cuda'); "
                            "torch.cuda.synchronize(); print('HEALTH_OK', float(x.sum()))"],
                           env=nat, capture_output=True, text=True, timeout=120)
        return "HEALTH_OK" in r.stdout
    except Exception:
        return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--role", default="run")
    ap.add_argument("--mode", default="alu", choices=sorted(MODES))
    ap.add_argument("--seconds", type=float, default=60.0)
    ap.add_argument("--gap-us", type=float, default=600.0)
    ap.add_argument("--hold-us", type=float, default=150.0)
    ap.add_argument("--kernel-ms", type=float, default=2.0)
    ap.add_argument("--peer-kernel-ms", type=float, default=1.0)
    ap.add_argument("--blocks-per-sm", type=int, default=2)
    ap.add_argument("--threads", type=int, default=256)
    ap.add_argument("--sleep-ns", type=int, default=1000)
    ap.add_argument("--chain-log2", type=int, default=26)
    ap.add_argument("--timeslice-us", type=int, default=0, help="set both contexts' TSG timeslice (0 = leave default)")
    ap.add_argument("--lp-timeslice-us", type=int, default=-1, help="LP timeslice (fallback: --timeslice-us)")
    ap.add_argument("--peer-timeslice-us", type=int, default=-1, help="peer timeslice (fallback: --timeslice-us)")
    ap.add_argument("--peer-mode", default="busy", choices=["busy", "idle", "duty"])
    ap.add_argument("--lp-action", default="suspend", choices=["suspend", "noop", "noop-fenced", "noop-held"],
                    help="B6: suspend/resume (default) or fire no-op pulses (nothing written or evicted); "
                         "noop-fenced: each no-op pulse preceded by the residency fence (H-03); "
                         "noop-held: hold kernel + fence around each pulse (H-03')")
    ap.add_argument("--lp-force-mode1", action="store_true", help="B6: Mode 1 eviction (XSCHED_SM120_FORCE_MODE1)")
    ap.add_argument("--nvtx", action="store_true", help="A3: NVTX ranges around suspend / resume / pulse")
    ap.add_argument("--lp-ctxsw-mode", default="default", choices=["default", "cta", "wfi", "cilp"],
                    help="LP context's compute preemption mode (phase B; default: leave CUDA's CILP)")
    ap.add_argument("--peer-duty", type=float, default=0.25, help="runnable fraction for --peer-mode duty")
    ap.add_argument("--iters", type=int, default=0, help="kernel iterations (0: calibrate to --kernel-ms)")
    ap.add_argument("--no-peer", action="store_true")
    ap.add_argument("--peer-stop", default="/tmp/xsched_ctxsw_race_peer.stop")
    ap.add_argument("--phase-file", default="/tmp/xsched_ctxsw_race.phase")
    a = ap.parse_args()
    if a.lp_timeslice_us < 0:
        a.lp_timeslice_us = a.timeslice_us
    if a.peer_timeslice_us < 0:
        a.peer_timeslice_us = a.timeslice_us
    if a.role == "lp":
        return role_lp(a)
    if a.role == "peer":
        return role_peer(a)
    if a.role == "calib":
        import torch
        torch.cuda.set_device(0)
        k = Kernel(a, torch, torch.cuda.Stream())
        print(f"CALIB {k.iters} {k.kernel_ms:.3f}", flush=True)
        return 0
    peer_tag = "no" if a.no_peer else a.peer_mode + (f":{a.peer_duty}" if a.peer_mode == "duty" else "")
    tag = (f"mode={a.mode} peer={peer_tag} gap={a.gap_us:.0f} "
           f"ts_lp={a.lp_timeslice_us or 'def'} ts_peer={a.peer_timeslice_us or 'def'} lp_ctxsw={a.lp_ctxsw_mode} "
           f"action={a.lp_action}{'+mode1' if a.lp_force_mode1 else ''}")
    if os.path.exists(STOP_FILE):
        print(f"[CTXSW-RACE {tag}] SKIP | stop file present (an earlier run left the GPU unhealthy)", flush=True)
        return 0
    if os.path.exists(a.peer_stop):
        os.remove(a.peer_stop)
    me = [sys.executable, os.path.abspath(__file__)] + [x for x in sys.argv[1:] if not x.startswith("--role")]
    if a.iters <= 0:   # calibrate alone (natively, no peer yet), then pass the count to the lp
        nat = dict(os.environ, LD_LIBRARY_PATH=os.environ.get("NATIVE_LD_LIBRARY_PATH", "/usr/lib/x86_64-linux-gnu"))
        r = subprocess.run(me + ["--role", "calib"], env=nat, capture_output=True, text=True, errors="replace",
                           timeout=300)
        cal = next((l.split() for l in r.stdout.splitlines() if l.startswith("CALIB")), None)
        if cal is None:
            raise SystemExit("calibration failed: " + r.stdout[-300:] + r.stderr[-300:])
        me += ["--iters", cal[1]]
        print(f"  calibrated iters {cal[1]} ({cal[2]} ms)", flush=True)
    x0 = dmesg_xids()
    peer, plog = None, a.peer_stop + ".log"
    if not a.no_peer:
        pf = open(plog, "w")
        peer = subprocess.Popen(me + ["--role", "peer"], stdout=pf, stderr=subprocess.STDOUT)
        line, t_wait = "", time.time() + 120
        while time.time() < t_wait and peer.poll() is None:
            line = next((l for l in open(plog, errors="replace") if l.startswith("PEER_READY")), "")
            if line:
                break
            time.sleep(0.2)
        print("  " + (line.strip() or "peer not ready"), flush=True)
    t0 = time.time()
    lp = subprocess.Popen(me + ["--role", "lp"], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                          errors="replace")
    try:
        out, _ = lp.communicate(timeout=a.seconds + 150)
    except subprocess.TimeoutExpired:
        lp.kill()
        out, _ = lp.communicate()
        out += "\nLP_TIMEOUT"
    t_lp = time.time() - t0
    open(a.peer_stop, "w").close()
    pout = ""
    if peer is not None:
        try:
            peer.wait(timeout=120)
        except subprocess.TimeoutExpired:
            peer.kill(); peer.wait()
        pf.close()
        pout = open(plog, errors="replace").read()
        os.remove(plog)
    os.remove(a.peer_stop)
    x1 = dmesg_xids()
    try:
        raw = open(a.phase_file, "rb").read(40).decode(errors="replace").split()
        phase_txt = {"1": "in-suspend", "2": "suspended", "3": "in-resume", "4": "running",
                     "5": "in-noop-pulse"}.get(raw[0], raw[0]) + \
            f" (susp #{raw[1]}, began {time.strftime('%H:%M:%S', time.localtime(float(raw[2])))}{raw[2][raw[2].find('.'):]})"
    except Exception:
        phase_txt = "-"
    err_ts = next((l.split(" @ ")[2].split("]")[0] for l in out.splitlines() if "cuda error 719" in l), "-")
    new = x1[len(x0):] if x0 is not None and x1 is not None else []
    xid109 = sum(1 for l in new if "): 109," in l)
    lines = out.splitlines()
    ready = next((l for l in lines if l.startswith("LP_READY")), "")
    progs = [l for l in lines if l.startswith("PROG")]
    res = next((l for l in lines if l.startswith("LP_RESULT")), None)
    pres = next((l for l in pout.splitlines() if l.startswith("PEER_RESULT")), None)
    errs = [l for l in lines if "error" in l.lower() or "Xid" in l][:3]
    ok_health = health()
    if not ok_health:
        open(STOP_FILE, "w").close()
    status = "FAIL" if (xid109 or res is None or lp.returncode != 0) else "OK"
    print(f"[CTXSW-RACE {tag}] {status} | lp rc {lp.returncode} peer rc {peer.returncode if peer else '-'} | "
          f"{ready[9:]} | last {progs[-1] if progs else '-'} | result {res[10:] if res else '-'} | "
          f"peer {pres[12:] if pres else '-'} | lp wall {t_lp:.1f}s | new Xid {len(new)} (109: {xid109}) | "
          f"health {'ok' if ok_health else 'BAD'} | last phase {phase_txt} | first 719 at {err_ts}", flush=True)
    st = next((l for l in lines if l.startswith("LP_STAGES")), None)
    if st:
        print("  stages: " + st[10:], flush=True)
    evl = next((l for l in lines if l.startswith("LP_EVICT")), None)
    if evl:
        print("  evict: " + evl[9:], flush=True)
    for l in new[:4]:
        print("  xid: " + l.split("NVRM: ", 1)[-1][:200], flush=True)
    for l in errs:
        print("  err: " + l[:200], flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())

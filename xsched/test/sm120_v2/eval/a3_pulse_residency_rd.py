#!/usr/bin/env python3
"""A3 (2026-12 rd_followup K-108): where do Level-3 pulses land relative to context residency?

Ground truth from the GPU, no injection: the FECS context-switch trace (probes/fecs_reader_rd, root) gives
every context's resident intervals [SIMPLE_START, SIMPLE_END] in GPU PTIMER time; the engine logs each
BAR0 pulse in CLOCK_REALTIME (XSCHED_SM120_PULSE_LOG); probes/gtcal_rd measures the PTIMER - REALTIME
offset before and after (linear interpolation, ~2 us accuracy). For every pulse we report whether the
pulsing process's own context was resident, how long after its switch-in the pulse fired, and whether
another context was resident instead.

  sudo python a3_pulse_residency_rd.py --reader R --gtcal G [--seconds 20] [--env K=V ...] [--tag T]
Default workload: test_foreign_ctx_p35.py (Level-3 aggressor + native victim GEMM loop).
"""
import argparse, bisect, csv, glob, json, os, subprocess, sys, tempfile, time

HERE = os.path.dirname(os.path.abspath(__file__))


def gtcal(path, env):
    r = subprocess.run([path, "300"], capture_output=True, text=True, env=env, timeout=120)
    t = time.time_ns()
    for line in r.stdout.splitlines():
        if line.startswith("GTCAL offset_ns"):
            f = line.split()
            return t, int(f[2]), int(f[4])
    raise RuntimeError("gtcal failed: " + r.stdout + r.stderr)


def pct(v, q):
    return v[min(len(v) - 1, int(len(v) * q))] if v else float("nan")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reader", required=True)
    ap.add_argument("--gtcal", required=True)
    ap.add_argument("--seconds", type=int, default=20)
    ap.add_argument("--env", action="append", default=[], help="extra K=V for the workload")
    ap.add_argument("--tag", default="")
    ap.add_argument("--agg-args", default="--agg-linear --agg-shapes 16,2048,2560;16,11008,2048",
                    help="aggressor arguments for test_foreign_ctx_p35.py ('' = its default 4096^3 GEMM)")
    ap.add_argument("--keep", default="", help="directory to keep fecs.csv, pulse logs and calibration")
    ap.add_argument("--analyze", default="", help="only analyse a kept directory")
    a = ap.parse_args()
    if a.analyze:
        cal = json.load(open(os.path.join(a.analyze, "cal.json")))
        return analyze(a.analyze, tuple(cal["cal0"]), tuple(cal["cal1"]), a.tag, cal.get("workload", ""), "")
    work = a.keep or tempfile.mkdtemp(prefix="a3_pulse_")
    os.makedirs(work, exist_ok=True)
    native_env = dict(os.environ, LD_LIBRARY_PATH=os.environ.get("NATIVE_LD_LIBRARY_PATH", "/usr/lib/x86_64-linux-gnu"))
    native_env = {k: v for k, v in native_env.items() if not k.startswith("XSCHED_") and k != "LD_PRELOAD"}
    cal0 = gtcal(a.gtcal, native_env)
    stop = os.path.join(work, "stop")
    if os.path.exists(stop):
        os.unlink(stop)
    fecs_csv = os.path.join(work, "fecs.csv")
    rd = subprocess.Popen([a.reader, "--seconds", "3600", "--flush-us", "200", "--csv", fecs_csv, "--stop-file", stop],
                          stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    time.sleep(1.0)
    env = dict(os.environ, XSCHED_SM120_PULSE_LOG=os.path.join(work, "pulses"), A3_SUSP_LOG=os.path.join(work, "susp"))
    for kv in a.env:
        k, v = kv.split("=", 1)
        env[k] = v
    cmd = [sys.executable, os.path.join(HERE, "test_foreign_ctx_p35.py"), "--seconds", str(a.seconds)] + a.agg_args.split()
    w = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=a.seconds * 10 + 600)
    wline = next((l for l in w.stdout.splitlines() if l.startswith("[FOREIGN-CTX")), (w.stdout + w.stderr)[-300:])
    open(stop, "w").close()
    rout = rd.communicate(timeout=120)[0]
    cal1 = gtcal(a.gtcal, native_env)
    json.dump({"cal0": cal0, "cal1": cal1, "workload": wline}, open(os.path.join(work, "cal.json"), "w"))
    return analyze(work, cal0, cal1, a.tag, wline, rout)


def analyze(work, cal0, cal1, tag, wline, rout):
    fecs_csv = os.path.join(work, "fecs.csv")

    # Clock mapping. Preferred: the engine logs the GPU PTIMER read through BAR0 at each pulse (3rd column),
    # which needs no calibration, and every pulse is also an (host realtime, PTIMER) sample, so host-side
    # timestamps (suspensions) use the offset of the nearest pulse. On the RTX 5080 the PTIMER-REALTIME
    # offset jumped by ~1.9 ms within one run (v41), which made the gtcal interpolation unusable there.
    samples = []
    for pf in glob.glob(os.path.join(work, "pulses.*")):
        if pf.endswith(".rounds"):
            continue
        for line in open(pf):
            f = line.split()
            if len(f) >= 3 and int(f[2]) > 0:
                samples.append(((int(f[0]) + int(f[1])) // 2, (int(f[0]) + int(f[1])) // 2 - int(f[2])))
    samples.sort()
    s_rt = [x for x, _ in samples]

    def gpu_time(rt):          # host CLOCK_REALTIME -> GPU PTIMER
        if samples:
            i = min(range(max(0, bisect.bisect_left(s_rt, rt) - 1), min(len(samples), bisect.bisect_left(s_rt, rt) + 1)),
                    key=lambda j: abs(s_rt[j] - rt))
            return rt - samples[i][1]
        (t0, o0, _), (t1, o1, _) = cal0, cal1
        o = o0 + (o1 - o0) * (rt - t0) / max(1, t1 - t0)
        return rt - o

    # FECS intervals per (pid, ctx)
    starts, ivs = {}, {}
    with open(fecs_csv) as f:
        for r in csv.DictReader(f):
            key = (int(r["pid"]), int(r["context_id"]))
            ftag, ts = int(r["tag"]), int(r["gpu_ts_ns"])
            if ftag == 6:
                starts[key] = ts
            elif ftag == 7 and key in starts:
                ivs.setdefault(key, []).append((starts.pop(key), ts))
    pulse_files = [p for p in glob.glob(os.path.join(work, "pulses.*"))
                   if os.path.getsize(p) > 0 and not p.endswith(".rounds")]
    print(f"[A3-PULSE {tag}] workload: {wline[wline.find('aggressor suspensions'):][:520]}", flush=True)
    if samples:
        offs = sorted(o for _, o in samples)
        print(f"[A3-PULSE {tag}] clock: BAR0 PTIMER at {len(samples)} pulses (REALTIME-PTIMER offset "
              f"{offs[0] / 1e6:.3f} .. {offs[-1] / 1e6:.3f} ms over the run)", flush=True)
    print(f"[A3-PULSE {tag}] calibration offset {cal0[1]} -> {cal1[1]} ns (spread {cal0[2]}/{cal1[2]} ns) | "
          f"FECS intervals: " + ", ".join(f"pid {k[0]} ctx {k[1]:#x}: {len(v)}" for k, v in sorted(ivs.items())), flush=True)
    for pf in pulse_files:
        pid = int(pf.rsplit(".", 1)[1])
        pulses = []
        with open(pf) as f:
            for line in f:
                fl = line.split()
                if len(fl) >= 3 and int(fl[2]) > 0:
                    pulses.append(int(fl[2]))                     # PTIMER read during the pulse
                else:
                    pulses.append((gpu_time(int(fl[0])) + gpu_time(int(fl[1]))) / 2)
        own = sorted(iv for k, v in ivs.items() if k[0] == pid for iv in v)
        other = sorted(iv for k, v in ivs.items() if k[0] != pid for iv in v)
        own_s = [s for s, _ in own]
        oth_s = [s for s, _ in other]
        oth_by_end = sorted(e for _, e in other)

        def inside(lst, ls, g):
            i = bisect.bisect_right(ls, g) - 1
            return (i >= 0 and lst[i][0] <= g <= lst[i][1]), (lst[i] if i >= 0 else None)

        n_own = n_other = n_none = 0
        since, until, since_f = [], [], []
        t_lo = own[0][0] if own else 0
        t_hi = own[-1][1] if own else 0
        n_in_window = 0
        for g in pulses:
            if not (t_lo <= g <= t_hi):
                continue
            n_in_window += 1
            ins, iv = inside(own, own_s, g)
            if ins:
                n_own += 1
                since.append((g - iv[0]) / 1e3)
                until.append((iv[1] - g) / 1e3)
                j = bisect.bisect_right(oth_by_end, g) - 1      # last time another process's context left GR
                if j >= 0:
                    since_f.append((g - oth_by_end[j]) / 1e3)
                continue
            ins_o, _ = inside(other, oth_s, g)
            if ins_o:
                n_other += 1
            else:
                n_none += 1
        since.sort(); until.sort(); since_f.sort()
        slices = sorted((e - s) / 1e3 for s, e in own)
        print(f"[A3-PULSE {tag}] pid {pid}: pulses {len(pulses)} ({n_in_window} inside the traced window) | "
              f"own context resident {n_own} | another context resident {n_other} | none resident {n_none} | "
              f"since own switch-in (us) min {pct(since, 0):.1f} p1 {pct(since, .01):.1f} p50 {pct(since, .5):.1f} | "
              f"< 20 us {sum(1 for x in since if x < 20)} < 50 us {sum(1 for x in since if x < 50)} | "
              f"until switch-out p1 {pct(until, .01):.1f} us | own slices {len(own)} p50 {pct(slices, .5):.0f} us", flush=True)
        print(f"[A3-PULSE {tag}] pid {pid}: since another process's context left GR (us) min {pct(since_f, 0):.1f} "
              f"p1 {pct(since_f, .01):.1f} p50 {pct(since_f, .5):.1f} | < 20 us {sum(1 for x in since_f if x < 20)} "
              f"< 50 us {sum(1 for x in since_f if x < 50)} of {len(since_f)}", flush=True)
    # K-109: what held GR during slow synchronous suspensions (> 2 ms)?
    for sf in glob.glob(os.path.join(work, "susp.*")):
        pid = int(sf.rsplit(".", 1)[1])
        allv = sorted((s, e, k[0]) for k, v in ivs.items() for s, e in v)
        slow = []
        for line in open(sf):
            b, e = map(int, line.split())
            if e - b > 2_000_000:
                slow.append((gpu_time(b), gpu_time(e)))
        if not slow:
            print(f"[A3-PULSE {tag}] suspensions of pid {pid}: none slower than 2 ms", flush=True)
            continue
        own_t = oth_t = tot = 0.0
        per_pid = {}
        for gb, ge in slow:
            tot += ge - gb
            for s, e, p in allv:
                if e < gb or s > ge:
                    continue
                d = min(e, ge) - max(s, gb)
                if p == pid:
                    own_t += d
                else:
                    oth_t += d
                    per_pid[p] = per_pid.get(p, 0) + d
        top = ", ".join(f"pid {p} {d / tot * 100:.0f}%" for p, d in sorted(per_pid.items(), key=lambda x: -x[1])[:4])
        print(f"[A3-PULSE {tag}] {len(slow)} suspensions of pid {pid} slower than 2 ms (total {tot / 1e6:.1f} ms): "
              f"own context resident {own_t / tot * 100:.0f}% | other contexts {oth_t / tot * 100:.0f}% ({top}) | "
              f"idle / switching {max(0, 100 - (own_t + oth_t) / tot * 100):.0f}%", flush=True)
    # K-109: per-round eviction vs. residency at the start of the suspension (needs EVICT_STATS + PTIMER)
    for rf in glob.glob(os.path.join(work, "pulses.*.rounds")):
        pid = int(rf.split(".")[-2])
        own = sorted(iv for k, v in ivs.items() if k[0] == pid for iv in v)
        own_s = [x for x, _ in own]
        susp = []
        sfs = glob.glob(os.path.join(work, f"susp.{pid}"))
        if sfs:
            susp = sorted((gpu_time(int(b)), gpu_time(int(e))) for b, e in (l.split() for l in open(sfs[0])))
        su_s = [b for b, _ in susp]

        def own_at(g):
            i = bisect.bisect_right(own_s, g) - 1
            return i >= 0 and own[i][0] <= g <= own[i][1], (own[i][0] if i >= 0 else None)

        buckets = {}
        for line in open(rf):
            pt, ev, dr = map(int, line.split())
            j = bisect.bisect_right(su_s, pt) - 1
            start_res = None
            if j >= 0 and susp[j][0] <= pt <= susp[j][1] + 1e6:
                start_res, _ = own_at(susp[j][0])
            _, sw = own_at(pt)
            since = (pt - sw) / 1e3 if sw is not None else -1
            key = ("start: own resident" if start_res else ("start: not resident" if start_res is not None else "start: unknown"),
                   "<100us" if 0 <= since < 100 else ("100us-1ms" if 0 <= since < 1000 else ">=1ms"))
            b = buckets.setdefault(key, [0, 0, 0])
            b[0] += 1; b[1] += 1 if ev > 0 else 0; b[2] += ev
        for k in sorted(buckets):
            n, ne, ce = buckets[k]
            print(f"[A3-PULSE {tag}] rounds | {k[0]:22s} | pulse {k[1]:9s} after own switch-in | {n:5d} rounds, "
                  f"{ne / max(1, n) * 100:5.1f}% with evictions, {ce / max(1, n):.1f} CTAs evicted / round", flush=True)
    rsum = [l for l in rout.splitlines() if l.startswith("[FECS-READER]") and "records" in l]
    if rsum:
        print(f"[A3-PULSE {tag}] {rsum[0][:200]}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())

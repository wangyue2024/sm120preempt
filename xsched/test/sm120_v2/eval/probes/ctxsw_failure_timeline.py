#!/usr/bin/env python3
"""A3 (2026-12): merge NVTX marks (pulses / suspends from test_ctxsw_race_p35.py --nvtx) with GPU
context-switch events from an nsys sqlite export, and print the timeline around the last mark of the
LP process (the one that failed) plus per-pulse statistics of "distance to the nearest switch event".

usage: ctxsw_failure_timeline.py <file.sqlite> [--window-ms 20] [--last N]
"""
import argparse
import bisect
import sqlite3


def pid_of(g):
    return (g >> 24) & 0xFFFFFF


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("db")
    ap.add_argument("--window-ms", type=float, default=20.0)
    ap.add_argument("--last", type=int, default=40)
    a = ap.parse_args()
    db = sqlite3.connect(a.db)
    names = {r[0]: r[1] for r in db.execute("select id, name from ENUM_GPU_CTX_SWITCH")}
    sw = [(ts, names.get(tag, str(tag)), ctx, pid_of(gp))
          for tag, ctx, ts, gp in db.execute(
              "select tag, contextId, timestamp, globalPid from GPU_CONTEXT_SWITCH_EVENTS order by timestamp")]
    try:
        marks = [(s, e, t, pid_of(g)) for s, e, t, g in db.execute(
            "select start, end, coalesce(text, ''), globalTid from NVTX_EVENTS where text is not null order by start")]
    except sqlite3.OperationalError:
        marks = []
    if not marks:
        print("no NVTX marks")
        return
    lp = marks[-1][3]
    lpm = [m for m in marks if m[3] == lp]
    ctx_pid = {}
    for ts, n, ctx, p in sw:
        ctx_pid[ctx] = p
    print(f"switch events {len(sw)}; contexts {ctx_pid}; NVTX marks {len(marks)} (LP pid {lp}: {len(lpm)})")
    lp_ctx = {c for c, p in ctx_pid.items() if p == lp}

    # Per pulse: distance from mark start to the nearest LP RESTORE_START / SAVE_END.
    ev = sorted((ts, n) for ts, n, ctx, p in sw if ctx in lp_ctx)
    times = [t for t, _ in ev]
    near = []
    for s, e, t, p in lpm:
        i = bisect.bisect_left(times, s)
        cands = []
        if i < len(times):
            cands.append((times[i] - s, ev[i][1]))
        if i > 0:
            cands.append((times[i - 1] - s, ev[i - 1][1]))
        if cands:
            near.append(min(cands, key=lambda x: abs(x[0])))
    if near:
        d = sorted(abs(x[0]) / 1e3 for x in near)
        print("per-mark |distance to nearest LP switch event| us: "
              f"p1={d[int(.01 * (len(d) - 1))]:.1f} p10={d[int(.1 * (len(d) - 1))]:.1f} "
              f"p50={d[len(d) // 2]:.1f} min={d[0]:.2f}")

    # Timeline around the last LP mark.
    last_s = lpm[-1][0]
    lo, hi = last_s - a.window_ms * 1e6, last_s + 6.0e9
    rows = [(s, "MARK", f"{t} ({(e - s) / 1e3:.1f} us)", p) for s, e, t, p in lpm if lo <= s <= hi]
    rows += [(ts, n, f"ctx {ctx}", p) for ts, n, ctx, p in sw if lo <= ts <= hi]
    rows.sort()
    print(f"--- timeline: {a.window_ms} ms before the last LP mark .. 6 s after (t=0 at last mark) ---")
    for ts, kind, txt, p in rows[-a.last * 3:]:
        who = "LP" if p == lp else f"pid {p}"
        print(f"{(ts - last_s) / 1e3:12.1f} us  {who:10s} {kind:14s} {txt}")


if __name__ == "__main__":
    main()

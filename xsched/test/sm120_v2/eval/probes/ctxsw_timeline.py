#!/usr/bin/env python3
"""Summarize GPU context-switch timelines from an nsys sqlite export (nsys profile --gpuctxsw=true).

For every context: number of residency intervals (RESTORE_START -> next SAVE_END of the same
context) and their length distribution. Optionally dumps the raw interval list.

usage: ctxsw_timeline.py <file.sqlite> [--dump]
"""
import sqlite3
import statistics
import sys


def pct(v, p):
    if not v:
        return 0.0
    v = sorted(v)
    return v[min(len(v) - 1, int(p * (len(v) - 1) + 0.5))]


def main():
    db = sqlite3.connect(sys.argv[1])
    dump = "--dump" in sys.argv
    names = {r[0]: r[1] for r in db.execute("select id, name from ENUM_GPU_CTX_SWITCH")}
    rows = list(db.execute(
        "select tag, contextId, timestamp, globalPid from GPU_CONTEXT_SWITCH_EVENTS order by timestamp, seqNo"))
    tags = {}
    for tag, *_ in rows:
        tags[names.get(tag, tag)] = tags.get(names.get(tag, tag), 0) + 1
    print("events:", len(rows), "tags:", tags)
    open_at, runs, pid_of = {}, {}, {}
    gaps = []
    last_save = None
    for tag, ctx, ts, gpid in rows:
        name = names.get(tag, tag)
        pid_of[ctx] = gpid >> 24
        if name == "RESTORE_START":
            open_at[ctx] = ts
            if last_save is not None:
                gaps.append(ts - last_save)
        elif name == "SAVE_END" and ctx in open_at:
            runs.setdefault(ctx, []).append((open_at.pop(ctx), ts))
            last_save = ts
    for ctx, iv in sorted(runs.items()):
        lens = [(b - a) / 1e6 for a, b in iv]
        print(f"context {ctx} pid {pid_of[ctx]}: intervals={len(iv)} run_ms p50={pct(lens, .5):.3f} "
              f"p90={pct(lens, .9):.3f} max={max(lens):.3f} total={sum(lens):.1f}")
        if dump:
            for a, b in iv:
                print(f"   {a / 1e6:12.3f} .. {b / 1e6:12.3f}  ({(b - a) / 1e6:.3f} ms)")
    if gaps:
        g = [x / 1e3 for x in gaps]
        print(f"switch gap (SAVE_END -> next RESTORE_START) us: p50={pct(g, .5):.1f} p90={pct(g, .9):.1f} "
              f"max={max(g):.1f} mean={statistics.mean(g):.1f}")


if __name__ == "__main__":
    main()

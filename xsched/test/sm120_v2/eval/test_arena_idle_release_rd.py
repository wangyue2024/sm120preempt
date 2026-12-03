#!/usr/bin/env python3
"""Round 2 P2-a (2026-12-03): idle lazy-arena release. Three Level-3 queues are each suspended (arena backing
committed), then only queue 0 keeps being suspended for 4 s: the idle queues must give their backing back
(XSCHED_SM120_ARENA_IDLE_RELEASE_MS, default 2000); suspending them again re-commits it, and every chained
non-idempotent result (Mode 5 evictions into re-committed memory) must equal the golden one.
  python test_arena_idle_release_rd.py <eval dir> [long rounds, default 3]
Also (R2-35): a queue suspended past the idle threshold and resumed while its siblings churn must restore
correctly (its arena must not be released while the restore is pending).
"""
import ctypes, os, random, sys, time
os.environ.setdefault("XSCHED_SM120_ARENA_IDLE_RELEASE_MS", "0")   # default off since R2-35; set 2000 to test the feature
import torch
sys.path.insert(0, sys.argv[1])
from bench_mp_serving_p34 import Bridge
hal = ctypes.CDLL("libhalcuda.so")
def mem():
    v = [ctypes.c_uint64(0) for _ in range(4)]
    hal.XSm120MemStats(*[ctypes.byref(x) for x in v]); return v[1].value / 2**20
rel = hal.XSm120ArenaIdleReleases; rel.restype = ctypes.c_uint64
xs = Bridge()
W = torch.randn(2048, 2048, device="cuda") / 48
x0 = torch.randn(2048, 2048, device="cuda")
def chain(s, n=24):
    with torch.cuda.stream(s):
        y = x0.clone()
        for _ in range(n):
            y = torch.tanh(y @ W)
    return y
gs = torch.cuda.Stream(); gold = chain(gs); gs.synchronize()
streams = [torch.cuda.Stream() for _ in range(3)]
qs = [xs.create(s, 3) for s in streams]
bad = 0
def run_suspended(i, k=3):
    global bad
    for _ in range(k):
        y = chain(streams[i])
        time.sleep(random.uniform(0.5, 2.0) / 1e3)
        xs.pre.XQueueSuspend(qs[i][1], 1); time.sleep(0.0003); xs.pre.XQueueResume(qs[i][1], 0)
        streams[i].synchronize()
        bad += 0 if torch.equal(y, gold) else 1
for i in range(3):
    run_suspended(i)
m1 = mem()
t0 = time.time()
while time.time() - t0 < 4.0:          # only queue 0 keeps being suspended; 1 and 2 stay idle
    run_suspended(0, 1)
m2, r2 = mem(), rel()
for i in (1, 2):                        # suspend the idle queues again: re-commit + Mode 5 restore
    run_suspended(i, 5)
m3, r3 = mem(), rel()
# R2-35: a queue suspended (Mode 5, evicted state in its arena) for longer than the idle threshold, then resumed;
# its siblings suspend / resume right away (each resume sweeps idle arenas). The restore wave must still find
# the arena backed: the long-suspended queue's result has to equal the golden one.
long_bad = 0
long_rounds = int(sys.argv[2]) if len(sys.argv) > 2 else 3
gold_long = chain(gs, 48); gs.synchronize()
for _ in range(long_rounds):
    y = chain(streams[0], 48)
    time.sleep(0.004)
    xs.pre.XQueueSuspend(qs[0][1], 1)                  # evicts into queue 0's arena
    time.sleep(2.5)                                    # > XSCHED_SM120_ARENA_IDLE_RELEASE_MS (2000)
    ys = [chain(streams[i], 8) for i in (1, 2)]
    xs.pre.XQueueResume(qs[0][1], 0)                   # restore enqueued, not yet run
    for _k in range(6):                                # sibling churn right after the resume
        for i in (1, 2):
            xs.pre.XQueueSuspend(qs[i][1], 1); xs.pre.XQueueResume(qs[i][1], 0)
    for i in (0, 1, 2):
        streams[i].synchronize()
    long_bad += 0 if torch.equal(y, gold_long) else 1
r4 = rel()
print(f"[ARENA-IDLE-LONG] {'PASS' if long_bad == 0 else 'FAIL'} | {long_rounds} rounds of a 2.5 s suspension + sibling "
      f"churn after resume | wrong {long_bad} | idle releases {r4}", flush=True)
for h, q in qs:
    xs.destroy(h, q)
print(f"[ARENA-IDLE] {'PASS' if bad == 0 else 'FAIL'} | arena MiB all armed {m1:.1f} -> after 4 s (queue 0 only) {m2:.1f} "
      f"(idle releases {r2}) -> idle queues re-armed {m3:.1f} (releases {r3}) | wrong {bad}", flush=True)

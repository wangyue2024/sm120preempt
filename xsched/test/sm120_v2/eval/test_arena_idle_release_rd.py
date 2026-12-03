#!/usr/bin/env python3
"""Round 2 P2-a (2026-12-03): idle lazy-arena release. Three Level-3 queues are each suspended (arena backing
committed), then only queue 0 keeps being suspended for 4 s: the idle queues must give their backing back
(XSCHED_SM120_ARENA_IDLE_RELEASE_MS, default 2000); suspending them again re-commits it, and every chained
non-idempotent result (Mode 5 evictions into re-committed memory) must equal the golden one.
  python test_arena_idle_release_rd.py <eval dir>
"""
import ctypes, random, sys, time, torch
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
for h, q in qs:
    xs.destroy(h, q)
print(f"[ARENA-IDLE] {'PASS' if bad == 0 else 'FAIL'} | arena MiB all armed {m1:.1f} -> after 4 s (queue 0 only) {m2:.1f} "
      f"(idle releases {r2}) -> idle queues re-armed {m3:.1f} (releases {r3}) | wrong {bad}", flush=True)

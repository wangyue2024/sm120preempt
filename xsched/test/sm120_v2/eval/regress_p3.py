#!/usr/bin/env python3
"""
One-command SM120 regression pipeline (Phase 3.2).

  1. build native test binaries:   bash build_regress_bins.sh <env_file>
  2. generate a test plan:         python3 regress_p3.py plan --env <env_file> --suites quick > plan.txt
  3. run it (root, GPU-guarded):   printf '%s\\n' "$PW" | sudo -S -p '' bash p3_guarded_run.sh plan.txt run.log
  4. summarize:                    python3 regress_p3.py summarize run.log [--jsonl-dir DIR] [--md out.md]

<env_file> is a bash file exporting: XSCHED (install prefix), OUT (binary dir), PY (python), EVAL (this
directory), CUDA_HOME_LOCAL, LD_LIBRARY_PATH (XSched lib first), CUDA_MPS_PIPE_DIRECTORY, optional
HF_HOME / TRITON_CACHE_DIR. See regress_env.example.sh.

Suite groups:
  syn    synthetic trap-frame tests (partial exit, convergence/register sweep, DEF-21 stress)
  s1     Suite 1 closed-source libs + Blackwell HW features (NP=2) + LIB-08 x10
  s4     Suite 4 extended CUDA libraries
  s5     Suite 5 production DNNs        (python)
  s6     Suite 6 production LLMs        (python, Mode 5)
  s7     Suite 7 production operators   (lv3 + lv3m5; s7full = native/shim/lv1/lv3/lv3m5)
         lv3m5 = Level-3 with the DEF-17 short-CTA router off (pure Mode 5)
  s8     Suite 8 real-model serving     (needs HF weights; native/solo/lv1/lv3 x policies)
  acc    Phase 3.2 acceptance repeats (C1 x10 np=2/3, 12-kernel chain, HW-06 x20, dnn06 x5)
  quick  = syn,s1,s4,s7          full = syn,s1,s4,s5,s6,s7full,s8,acc
"""
import argparse
import json
import os
import re
import sys
from collections import OrderedDict

LIBS = ["LIB-01", "LIB-02", "LIB-03", "LIB-04", "LIB-05", "LIB-06", "LIB-07",
        "HW-01", "HW-02", "HW-03", "HW-04", "HW-05", "HW-06", "HW-07"]
LIBS4 = ["LIB-09", "LIB-10", "LIB-11", "LIB-12", "LIB-13", "LIB-14"]
DNN = ["dnn01", "dnn02", "dnn03", "dnn04", "dnn05", "dnn06", "dnn07", "dnn08"]
LLM = ["llm01", "llm02", "llm03", "llm04", "llm05", "llm08", "llm06:m5", "llm07:m5"]
GROUPS = {"quick": ["syn", "s1", "s4", "s7"],
          "full": ["syn", "s1", "s4", "s5", "s6", "s7full", "s8", "s9", "acc"]}


def ops_list():
    here = os.path.dirname(os.path.abspath(__file__))
    sys.path.insert(0, here)
    src = open(os.path.join(here, "bench_prod_ops_p3.py")).read()
    return re.findall(r'^\s*@register\("([a-z0-9_]+)"|^\s*register\("([a-z0-9_]+)"', src, re.M)


def op_names():
    names = []
    for a, b in ops_list():
        names.append(a or b)
    return names


def plan(args):
    env = os.path.abspath(args.env)
    E = f"source {env} &&"
    nat = "LD_LIBRARY_PATH=$CUDA_HOME_LOCAL/lib64:/usr/lib/x86_64-linux-gnu"
    out_dir = args.result_dir
    groups = []
    for g in args.suites.split(","):
        groups += GROUPS.get(g, [g])
    lines = [f"# regress_p3 plan: suites={args.suites} env={env}"]

    def L(label, tmo, cmd):
        lines.append(f"{label} | {tmo} | {E} {cmd}")

    # Mechanism suites must exercise the Mode 5 trap path on every kernel, so the DEF-17 short-CTA
    # Level-1 router (a production performance policy) is disabled for them.
    M5 = "XSCHED_SM120_SHORT_CTA_LV1=0"

    for g in OrderedDict.fromkeys(groups):
        if g == "syn":
            L("SYN-partial", 300, f"{M5} $OUT/test_partial_exit_p3 all 5 3")
            L("SYN-convbar-np3", 600, f"{M5} $OUT/test_convbar_p3 all 3 3")
            L("SYN-stress-g2", 900, f"{M5} GRID_MULT=2 CHAIN=6 GAP_US=1000 TARGET_MS=4 $OUT/test_convbar_p3 all 3 10")
            L("SYN-stress-g8", 900, f"{M5} GRID_MULT=8 CHAIN=6 GAP_US=1000 TARGET_MS=4 $OUT/test_convbar_p3 all 3 10")
            L("SYN-stress-gap300", 900, f"{M5} GRID_MULT=8 CHAIN=4 GAP_US=300 $OUT/test_convbar_p3 all 3 8")
            for m in ("lv1", "lv3"):
                L(f"SYN-percall-{m}", 120, f"$OUT/test_percall_p3 {m} 2000")
            # Arena trimming exercised under preemption (1 MiB threshold => frequent frees).
            # Phase 3.4-2 (DEF-25): XQueueQuery must report Idle after every synchronize.
            L("SYN-xq-idle", 120, "$PY $EVAL/test_xqueue_idle_p34.py")
            # DEF-09: preemption inside a CUDA graph (flattening) on a non-idempotent training step.
            L("SYN-graph-preempt", 900, "$PY $EVAL/test_graph_preempt_p35.py --layers 8 --dim 2048 --batch 1024 --replays 40 --preempts 15")
            # Phase 3.5: non-blocking cross-stream waits on XQueue events (Level-3 bridge, Level-1 GPU wait),
            # and the hazard the bridge prevents (plain GPU wait corrupts under Level-3 preemption).
            L("SYN-event-bridge-lv3", 600, "$PY $EVAL/test_event_bridge_p35.py --level 3 --iters 30")
            L("SYN-event-bridge-lv1", 600, "$PY $EVAL/test_event_bridge_p35.py --level 1 --iters 20")
            L("SYN-event-bridge-modload", 600, "$PY $EVAL/test_event_bridge_p35.py --level 3 --iters 10 --module-load")
            # DEF-31: a whole CUDA graph must never run twice when a Level-3 queue is restored.
            L("SYN-graph-relaunch-whole", 600, "XSCHED_CUDA_GRAPH_FLATTEN=0 $PY $EVAL/test_graph_relaunch_p35.py --iters 60")
            L("SYN-graph-relaunch-flat", 600, "$PY $EVAL/test_graph_relaunch_p35.py --iters 60")
            # Maximum-register kernel (255 reported, R0..R252 live through a long loop) restored
            # bit-exactly while HP work scrubs the register files during every suspension.
            L("SYN-regpress255", 900, "$PY $EVAL/test_regpress255_p35.py --calls 600")
            # Production 255-register kernel (PyTorch flash attention) under frequent preemption.
            L("SYN-flash-stress", 900, "$PY $EVAL/test_lv3_stress_kernel_p35.py --kernel flash --iters 600 --gap-us 1500")
            # DEF-38: four Level-3 queues of one process suspended / resumed independently (moderate
            # pulse rate: the RTX 5060 drives the desktop, see OBS-14).
            L("SYN-multiq-lv3", 600, "XSCHED_SM120_WATCHDOG_MS=5000 $PY $EVAL/test_multiqueue_lv3_p35.py --queues 4 "
                                     "--steps 1500 --gap-us 1500 --hold-us 300")
            # DEF-41: two Level-3 LP processes + a Level-1 HP process under xserver (HPF Level-3 peer
            # rotation, quiescent peers may be pulsed); no Xid, every checkpoint exact.
            L("SYN-lv3-peers-glb", 600, f"NATIVE_LD_LIBRARY_PATH=/usr/lib/x86_64-linux-gnu $PY $EVAL/test_lv3_peers_glb_p35.py "
                                        f"--seconds 15 --ref {out_dir}/lv3_peers_ref.json")
            # DEF-27 / DEF-41 structural fix: two Level-3 processes as MPS clients (one hardware context,
            # no time slicing) with default settings, and a non-XSched MPS client left untouched.
            L("SYN-mps-lv3", 900, "$PY $EVAL/test_mps_lv3_p35.py --steps 6000")
            # Driver-internal memset / copy kernels under pulses, and the OBS-23 starvation guard
            # (256 MiB buffers, suspension every ~0.4 ms: no progress without the guard).
            L("SYN-driver-kernels", 600, "$PY $EVAL/test_lv3_driver_kernels_p35.py --mib 256 --iters 60 --gap-us 400")
            # Tier-1 item 4: an unrecognised driver trap-handler layout must degrade to the Level-1
            # boundary (one warning, correct results), never abort.
            L("SYN-no-engine", 600, "XSCHED_SM120_SIMULATE_UNSUPPORTED_DRIVER=1 $PY $EVAL/test_lv3_stress_kernel_p35.py "
                                    "--kernel gemm --iters 100 --gap-us 3000")
            # DEF-37: default-stream PyTorch under automatic Level-3 XQueues (native reference first).
            L("SYN-auto-legacy-lv3", 600, f"{nat} $PY $EVAL/test_auto_legacy_p35.py --ref {out_dir}/auto_legacy_ref.json "
                                          f"--write && XSCHED_AUTO_XQUEUE=1 XSCHED_AUTO_XQUEUE_LEVEL=3 $PY "
                                          f"$EVAL/test_auto_legacy_p35.py --ref {out_dir}/auto_legacy_ref.json")
            # R2-25: drain-only + cluster launch control. FP8 row-wise scaled_mm (CUTLASS sm120, UGETNEXTWORKID) must
            # take the Level-1 boundary; with a suspended peer queue no run may leave stale CTA state entries.
            # R2-37: a real-model bitwise check in the quick suite. The short post-restore settle (R2-30) passed
            # ~2M synthetic suspensions and the quick suite, but corrupted this perplexity LP (GLB, separate HP
            # process); only the full suite caught it. Real model kernels (multi-warp CTAs, block barriers)
            # expose partial evictions that the synthetic race kernels do not.
            L("SYN-real-ppl-glb-lv3", 600, f"HF_HUB_OFFLINE=1 $PY $EVAL/bench_mp_serving_p34.py run --mode glb-lv3 --lp ppl "
                                           f"--out {os.path.join(out_dir, 'quick_real_ppl.jsonl')}")
            L("SYN-fp8-clc-peer", 900, "$PY $EVAL/test_mbarrier_drain_rd.py --workload fp8-rowwise --kernel-ms 20 "
                                       "--peer --suspensions 60 --unsuspended 10 --stale-scan")
            L("SYN-cudnn-drain-peer", 900, "$PY $EVAL/test_mbarrier_drain_rd.py --workload cudnn-sdpa --kernel-ms 15 "
                                           "--peer --suspensions 60 --unsuspended 10 --stale-scan")
            L("SYN-event-bridge-hazard", 600, "XSCHED_CUDA_ASYNC_EVENT_WAIT=2 $PY $EVAL/test_event_bridge_p35.py --level 3 --iters 10 --expect-fail")
            L("SYN-stress-trim", 900, f"{M5} XSCHED_SM120_ARENA_TRIM_MIN_MB=1 GRID_MULT=8 CHAIN=6 GAP_US=1000 TARGET_MS=4 $OUT/test_convbar_p3 all 3 10")
        elif g == "acc":
            L("ACC-C1-np2", 600, f"{M5} $OUT/test_convbar_p3 C1 10 2")
            L("ACC-C1-np3", 600, f"{M5} $OUT/test_convbar_p3 C1 10 3")
            L("ACC-chain12", 900, f"{M5} CHAIN=12 $OUT/test_convbar_p3 C1 3 3")
            for i in range(1, 21):
                L(f"ACC-HW06-r{i}", 60, f"{M5} TEST_NP=2 $OUT/test_libs_and_features HW-06")
            for i in range(1, 6):
                L(f"ACC-dnn06-r{i}", 240, "$PY $EVAL/test_real_dnn_prod_p3.py dnn06")
        elif g == "s1":
            for c in LIBS + ["LIB-08"]:
                L(f"S1-{c}", 60, f"{M5} TEST_NP=2 $OUT/test_libs_and_features {c}")
            for i in range(1, args.lib08_reps + 1):
                L(f"S1-LIB08-r{i}", 60, f"{M5} TEST_NP=2 $OUT/test_libs_and_features LIB-08")
        elif g == "s4":
            for c in LIBS4:
                L(f"S4-{c}", 90, f"{M5} TEST_NP=2 $OUT/test_real_cuda_libs_p3 {c}")
        elif g == "s5":
            for c in DNN:
                L(f"S5-{c}", 240, f"$PY $EVAL/test_real_dnn_prod_p3.py {c}")
        elif g == "s6":
            for c in LLM:
                L(f"S6-{c}", 300, f"$PY $EVAL/test_real_llm_prod_p3.py {c}")
            L("S6-llm08-trim", 300, "XSCHED_SM120_ARENA_TRIM_MIN_MB=1 $PY $EVAL/test_real_llm_prod_p3.py llm08")
        elif g in ("s7", "s7full"):
            res = os.path.join(out_dir, "suite7.jsonl")
            for op in op_names():
                modes = ["native", "shim", "lv1", "lv3", "lv3m5"] if g == "s7full" else ["lv3", "lv3m5"]
                for m in modes:
                    # lv3m5 = Level-3 with the short-CTA router off (Mode 5 on every kernel); its
                    # results go to suite7_m5.jsonl to keep the mode column of suite7.jsonl intact.
                    pre = nat + " " if m == "native" else (M5 + " " if m == "lv3m5" else "")
                    mm = "lv3" if m == "lv3m5" else m
                    out = res.replace("suite7.jsonl", "suite7_m5.jsonl") if m == "lv3m5" else res
                    L(f"S7-{op}-{m}", 300, f"{pre}$PY $EVAL/bench_prod_ops_p3.py run --op {op} --mode {mm} --out {out}")
        elif g == "s9":
            # Phase 3.4-2: HP and LP in separate processes (no shared GIL). glb-* run XSched's
            # cross-process global scheduler (xserver HPF); Lv3 kernels use the Level-1 boundary
            # there by default (DEF-27).
            res = os.path.join(out_dir, "suite9_mp.jsonl")
            L("S9-ppl-solo", 600, f"{nat} HF_HUB_OFFLINE=1 $PY $EVAL/bench_mp_serving_p34.py run --mode solo --lp ppl --out {res}")
            L("S9-ppl-native", 600, f"{nat} HF_HUB_OFFLINE=1 $PY $EVAL/bench_mp_serving_p34.py run --mode native --lp ppl --out {res}")
            for m in ("req-lv1", "req-lv3", "glb-lv1", "glb-lv3", "auto-lv1", "auto-lv3"):
                L(f"S9-ppl-{m}", 600, f"HF_HUB_OFFLINE=1 $PY $EVAL/bench_mp_serving_p34.py run --mode {m} --lp ppl --out {res}")
        elif g == "s8":
            res = os.path.join(out_dir, "suite8.jsonl")
            for lpk in ("ppl", "prefill"):
                L(f"S8-{lpk}-solo", 400, f"{nat} HF_HUB_OFFLINE=1 $PY $EVAL/bench_real_serving_p3.py run --mode solo --lp {lpk} --out {res}")
                L(f"S8-{lpk}-native", 400, f"{nat} HF_HUB_OFFLINE=1 $PY $EVAL/bench_real_serving_p3.py run --mode native --lp {lpk} --out {res}")
                for m in ("lv1", "lv3"):
                    for pol in ("request", "prefill", "slo"):
                        L(f"S8-{lpk}-{m}-{pol}", 400, f"HF_HUB_OFFLINE=1 $PY $EVAL/bench_real_serving_p3.py run --mode {m} --policy {pol} --lp {lpk} --out {res}")
        else:
            sys.exit(f"unknown suite group: {g}")
    print("\n".join(lines))


RES_PAT = re.compile(r"^\[(?:P3-CONVBAR|P3-PARTIAL|P3-PERCALL|LIB-\d+|HW-\d+|DNN-\d+|LLM-\d+|OPS|SERVE)[^\]]*\].*?\b(PASS|FAIL|ERR)\b")


def summarize(args):
    text = open(args.log, errors="replace").read().splitlines()
    tests = OrderedDict()
    cur = None
    for line in text:
        m = re.match(r"^>>> \[(.+?)\]", line)
        if m:
            cur = m.group(1)
            tests[cur] = {"rc": None, "fails": 0, "passes": 0, "notes": []}
            continue
        m = re.match(r"^<<< \[(.+?)\] rc=(-?\d+)", line)
        if m and m.group(1) in tests:
            tests[m.group(1)]["rc"] = int(m.group(2))
            cur = None
            continue
        if re.match(r"^>>> \[(.+?)\] SKIPPED_GPU_BUSY", line):
            lab = re.match(r"^>>> \[(.+?)\]", line).group(1)
            tests[lab] = {"rc": "skipped", "fails": 0, "passes": 0, "notes": ["GPU busy"]}
            continue
        if cur is None:
            continue
        r = RES_PAT.search(line)
        if r:
            if r.group(1) == "PASS":
                tests[cur]["passes"] += 1
            else:
                tests[cur]["fails"] += 1
                tests[cur]["notes"].append(line.strip()[:160])
        elif "cuda error" in line or "Traceback" in line:
            tests[cur]["notes"].append(line.strip()[:160])

    def ok(t):
        return t["rc"] == 0 and t["fails"] == 0

    suites = OrderedDict()
    for lab, t in tests.items():
        key = lab.split("-")[0]
        s = suites.setdefault(key, {"pass": 0, "total": 0, "bad": []})
        s["total"] += 1
        if ok(t):
            s["pass"] += 1
        else:
            s["bad"].append((lab, t))
    out = ["| suite | pass / total | failing tests |", "|---|---:|---|"]
    for k, s in suites.items():
        bad = ", ".join(f"`{lab}`(rc={t['rc']})" for lab, t in s["bad"]) or "-"
        out.append(f"| {k} | {s['pass']}/{s['total']} | {bad} |")
    total = sum(s["total"] for s in suites.values())
    passed = sum(s["pass"] for s in suites.values())
    out.append(f"| **all** | **{passed}/{total}** | |")
    details = []
    for k, s in suites.items():
        for lab, t in s["bad"]:
            details.append(f"- `{lab}`: rc={t['rc']} " + " / ".join(t["notes"][:3]))
    if details:
        out += ["", "Failure details:", ""] + details
    text_out = "\n".join(out)
    print(text_out)
    if args.md:
        with open(args.md, "w") as fh:
            fh.write(text_out + "\n")
    return 0 if passed == total else 1


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = ap.add_subparsers(dest="cmd", required=True)
    p = sp.add_parser("plan")
    p.add_argument("--env", required=True)
    p.add_argument("--suites", default="quick")
    p.add_argument("--result-dir", default=".")
    p.add_argument("--lib08-reps", type=int, default=30)
    s = sp.add_parser("summarize")
    s.add_argument("log")
    s.add_argument("--md")
    a = ap.parse_args()
    if a.cmd == "plan":
        plan(a)
    else:
        sys.exit(summarize(a))


if __name__ == "__main__":
    main()

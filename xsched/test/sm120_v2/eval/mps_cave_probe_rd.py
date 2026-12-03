#!/usr/bin/env python3
"""D5-2 diagnostics (2026-12 rd_followup K-103): under MPS, do two Level-3 clients patch caves at the same
virtual addresses (one shared trap handler) or at different ones? Starts a private MPS daemon, runs two short
Level-3 clients (test_multiqueue_lv3_p35.py) concurrently and prints each client's
"sm120_trap_engine: pid N cave VAs ..." line. Also runs the same two clients without MPS for comparison.
"""
import os, re, shutil, subprocess, sys, tempfile, time

HERE = os.path.dirname(os.path.abspath(__file__))


def run_pair(env, tag):
    cmd = [sys.executable, os.path.join(HERE, "test_multiqueue_lv3_p35.py"), "--queues", "2", "--steps", "1500",
           "--gap-us", "1500", "--hold-us", "300"]
    ps = [subprocess.Popen(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace")
          for _ in range(2)]
    outs = [p.communicate(timeout=600)[0] for p in ps]
    for i, o in enumerate(outs):
        caves = [l.split("cave VAs", 1)[1].strip() for l in o.splitlines() if "cave VAs" in l]
        res = next((l for l in o.splitlines() if l.startswith("[MULTIQ-LV3 q=")), "no result")
        hold_off = any("pulse hold kernel off" in l for l in o.splitlines())
        print(f"[CAVE-PROBE {tag}] client {i} pid {ps[i].pid}: caves {caves[:2]} | hold off (K-110) {hold_off} | "
              f"{res[:90]}", flush=True)
    return outs


def main():
    env0 = dict(os.environ)
    run_pair(env0, "no-mps")
    if shutil.which("nvidia-cuda-mps-control") is None:
        print("[CAVE-PROBE] no MPS control binary", flush=True)
        return 0
    root = tempfile.mkdtemp(prefix="xsched_mps_cave_")
    env = dict(env0, CUDA_MPS_PIPE_DIRECTORY=os.path.join(root, "pipe"), CUDA_MPS_LOG_DIRECTORY=os.path.join(root, "log"))
    os.makedirs(env["CUDA_MPS_PIPE_DIRECTORY"]); os.makedirs(env["CUDA_MPS_LOG_DIRECTORY"])
    ctl = subprocess.Popen(["nvidia-cuda-mps-control", "-f"], env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    time.sleep(1.0)
    try:
        run_pair(env, "mps")
    finally:
        subprocess.run(["nvidia-cuda-mps-control"], input="quit\n", text=True, env=env, timeout=60)
        try:
            ctl.wait(timeout=60)
        except subprocess.TimeoutExpired:
            ctl.kill()
        shutil.rmtree(root, ignore_errors=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())

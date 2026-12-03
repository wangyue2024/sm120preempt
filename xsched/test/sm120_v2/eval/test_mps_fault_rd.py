#!/usr/bin/env python3
"""D5-2 (2026-12 rd_followup): MPS fault injection with Level-3 clients.

MPS clients share one hardware context, i.e. one fault domain. This test starts a private MPS control
daemon and two Level-3 clients (test_multiqueue_lv3_p35.py: Level-3 queues suspended / resumed at a high
rate, non-idempotent chained updates checked at 12 checkpoints). After --kill-after seconds client A is
killed with SIGKILL (it is usually inside a suspension / restore at that moment). Client B must still
finish with every checkpoint exact, the MPS server must still accept a new client afterwards (a short
native CUDA check), and new Xid events are reported (root: kernel log).

  python test_mps_fault_rd.py [--kill-after 8] [--steps 60000] [--rounds 3]
"""
import argparse, os, re, shutil, signal, subprocess, sys, tempfile, time

HERE = os.path.dirname(os.path.abspath(__file__))

NATIVE_A = r'''
import time, torch
a = torch.randn(4096, 4096, device="cuda"); torch.cuda.synchronize()
t0 = time.time(); started = False
while True:
    b = a @ a; torch.cuda.synchronize()
    if not started and time.time() - t0 > 20:
        print("[MULTIQ-LV3] STRESS_START", flush=True); started = True
'''

CHECK = r'''
import torch
a = torch.randn(1024, 1024, device="cuda"); b = a @ a; torch.cuda.synchronize()
print("MPS_CLIENT_OK", float(b.abs().sum()) > 0, flush=True)
'''


def xid_count():
    for cmd in (["journalctl", "-k", "-b", "--no-pager", "-q"], ["dmesg"]):
        try:
            r = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
        except (OSError, subprocess.TimeoutExpired):
            continue
        if r.returncode == 0 and r.stdout:
            return sum(1 for l in r.stdout.splitlines() if "NVRM: Xid" in l)
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kill-after", type=float, default=3.0, help="max s after A enters its stress phase")
    ap.add_argument("--steps", type=int, default=60000)
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--a-kind", default="lv3", choices=["lv3", "lv1", "native"],
                    help="client A: Level-3 / Level-1 multiqueue client, or a native (non-XSched) GEMM loop")
    ap.add_argument("--b-level", type=int, default=3, choices=[1, 3])
    a = ap.parse_args()
    if shutil.which("nvidia-cuda-mps-control") is None:
        print("[MPS-FAULT] SKIP | nvidia-cuda-mps-control not found", flush=True)
        return 0
    root = tempfile.mkdtemp(prefix="xsched_mps_fault_")
    env = dict(os.environ, CUDA_MPS_PIPE_DIRECTORY=os.path.join(root, "pipe"),
               CUDA_MPS_LOG_DIRECTORY=os.path.join(root, "log"))
    os.makedirs(env["CUDA_MPS_PIPE_DIRECTORY"]); os.makedirs(env["CUDA_MPS_LOG_DIRECTORY"])
    x0 = xid_count()
    ctl = subprocess.Popen(["nvidia-cuda-mps-control", "-f"], env=env, stdout=subprocess.DEVNULL,
                           stderr=subprocess.DEVNULL)
    time.sleep(1.0)
    results = []
    try:
        for r in range(a.rounds):
            cmd = [sys.executable, os.path.join(HERE, "test_multiqueue_lv3_p35.py"), "--queues", "2",
                   "--steps", str(a.steps), "--gap-us", "600", "--hold-us", "150"]
            if a.a_kind == "native":
                aenv = {k: v for k, v in env.items() if not k.startswith("XSCHED_")}
                aenv["LD_LIBRARY_PATH"] = os.environ.get("NATIVE_LD_LIBRARY_PATH", "/usr/lib/x86_64-linux-gnu")
                acmd = [sys.executable, "-c", NATIVE_A]
            else:
                aenv, acmd = env, cmd + ["--level", "3" if a.a_kind == "lv3" else "1"]
            pa = subprocess.Popen(acmd, env=aenv, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                                  errors="replace", start_new_session=True)
            pb = subprocess.Popen(cmd + ["--level", str(a.b_level)], env=env, stdout=subprocess.PIPE,
                                  stderr=subprocess.STDOUT, text=True, errors="replace", start_new_session=True)
            # Kill A a random 0.5 .. kill_after s after it entered its Level-3 stress phase (marker line),
            # i.e. while it is being suspended / restored at ~1,600 pulses per second.
            import random, threading
            started = threading.Event()

            def watch():
                for line in pa.stdout:
                    if "STRESS_START" in line:
                        started.set()
            threading.Thread(target=watch, daemon=True).start()
            in_stress = started.wait(timeout=600)
            time.sleep(random.Random(r).uniform(0.5, max(0.6, a.kill_after)))
            killed = in_stress and pa.poll() is None
            if pa.poll() is None:
                os.killpg(pa.pid, signal.SIGKILL)
            pa.wait(timeout=60)
            try:
                out_b, _ = pb.communicate(timeout=900)
            except subprocess.TimeoutExpired:
                os.killpg(pb.pid, signal.SIGKILL)
                out_b = "TIMEOUT"
            line_b = next((l for l in out_b.splitlines() if l.startswith("[MULTIQ-LV3 q=")), out_b[-200:])
            b_ok = pb.returncode == 0 and "PASS" in line_b
            chk = subprocess.run([sys.executable, "-c", CHECK], env=env, capture_output=True, text=True, timeout=300)
            server_ok = "MPS_CLIENT_OK True" in chk.stdout
            pulses = re.search(r"pulses (\d+)", line_b)
            results.append((killed, b_ok, server_ok))
            print(f"[MPS-FAULT round {r}] A pid {pa.pid} killed in its Level-3 stress phase {killed} | B pid {pb.pid} "
                  f"{'PASS' if b_ok else 'FAIL'} (pulses {pulses.group(1) if pulses else '-'}) | "
                  f"MPS server accepts new client {server_ok}", flush=True)
            if not b_ok:
                tail = [l for l in out_b.splitlines() if l.strip()][-6:]
                print("[MPS-FAULT] B output tail: " + " || ".join(t[:200] for t in tail), flush=True)
            if not server_ok:
                break
    finally:
        subprocess.run(["nvidia-cuda-mps-control"], input="quit\n", text=True, env=env, timeout=60)
        try:
            ctl.wait(timeout=60)
        except subprocess.TimeoutExpired:
            ctl.kill()
        shutil.rmtree(root, ignore_errors=True)
    x1 = xid_count()
    xid = (x1 - x0) if (x0 is not None and x1 is not None) else None
    ok = results and all(k and b and s for k, b, s in results)
    print(f"[MPS-FAULT A={a.a_kind} B=lv{a.b_level}] {'PASS' if ok else 'FAIL'} | rounds {len(results)} | {results} | new Xid {xid}", flush=True)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())

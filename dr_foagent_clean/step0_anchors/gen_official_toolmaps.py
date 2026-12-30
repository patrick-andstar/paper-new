#!/usr/bin/env python3
"""Start official ForgeryVCR tool services, generate Classic-7 ELA/NPP/FFT maps, and clean up GPU."""

from __future__ import annotations

import argparse
import os
import shutil
import signal
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

PYTHON_BIN = "/root/autodl-tmp/envs/forgeryvcr/bin/python"
FORGERYVCR_ROOT = Path("/root/autodl-tmp/ForgeryVCR")
STEP0_ROOT = Path("/root/autodl-tmp/dr_foagent_clean/step0_anchors")
CACHE_832_ROOT = STEP0_ROOT / "cache_832"
TOOL_MAPS_ROOT = STEP0_ROOT / "tool_maps"
TOOL_LOGS_DIR = STEP0_ROOT / "tool_logs"

CLASSIC7_OFFICIAL_KEYS = [
    "casia1_tp", "casia1_au",
    "coverage_tp", "coverage_au",
    "glide_tp", "glide_au",
    "columbia_tp", "columbia_au",
    "dso_tp", "dso_au",
    "korus_tp", "korus_au",
    "in_the_wild_tp",
]


def wait_gateway_ready(timeout_sec: int = 180) -> bool:
    url = "http://127.0.0.1:5000/health"
    t0 = time.time()
    while time.time() - t0 < timeout_sec:
        try:
            with urllib.request.urlopen(url, timeout=3) as resp:
                if resp.status == 200:
                    return True
        except Exception:
            pass
        time.sleep(1.5)
    return False


def stop_service_group(proc: subprocess.Popen | None) -> None:
    if proc is None:
        return
    try:
        pgid = os.getpgid(proc.pid)
        os.killpg(pgid, signal.SIGTERM)
        proc.wait(timeout=15)
    except Exception:
        try:
            pgid = os.getpgid(proc.pid)
            os.killpg(pgid, signal.SIGKILL)
        except Exception:
            pass
    # Safety check for any straggler backend workers
    subprocess.run(
        ["pkill", "-f", "ela_persistent_service|fft_persistent_service|npp_persistent_service_multi|tool_api_server.py"],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    time.sleep(2.0)


def verify_all_tool_maps() -> int:
    missing = 0
    total = 0
    for key in CLASSIC7_OFFICIAL_KEYS:
        txt = CACHE_832_ROOT / key / f"{key}.txt"
        lines = [l.strip() for l in txt.read_text(encoding="utf-8").splitlines() if l.strip()]
        for rel in lines:
            stem = Path(rel).stem
            for tool in ("ELA", "NPP", "FFT"):
                total += 1
                p = TOOL_MAPS_ROOT / key / tool / f"{stem}_{tool}.png"
                if not p.is_file() or p.stat().st_size == 0:
                    missing += 1
    print(f"[verify_tool_maps] total_expected={total}, missing={missing}", flush=True)
    return missing


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=32)
    ap.add_argument("--cleanup-after-gate0", action="store_true", help="Delete tool_maps/ to reclaim 12-20GB")
    args = ap.parse_args()

    if args.cleanup_after_gate0:
        if TOOL_MAPS_ROOT.exists():
            shutil.rmtree(TOOL_MAPS_ROOT)
            print(f"[CLEANUP] Deleted {TOOL_MAPS_ROOT}", flush=True)
        else:
            print(f"[CLEANUP] Already clean: {TOOL_MAPS_ROOT} does not exist.", flush=True)
        return

    TOOL_LOGS_DIR.mkdir(parents=True, exist_ok=True)
    TOOL_MAPS_ROOT.mkdir(parents=True, exist_ok=True)

    env = os.environ.copy()
    env["PYTHON"] = PYTHON_BIN
    env["INSTANCES"] = "1"
    env["LOG_DIR"] = str(TOOL_LOGS_DIR)
    for k in ("http_proxy", "https_proxy", "HTTP_PROXY", "HTTPS_PROXY"):
        env.pop(k, None)
    env["no_proxy"] = "*"
    env["NO_PROXY"] = "*"

    print("[toolmaps] Starting official ForgeryVCR forensic services...", flush=True)
    srv_log = open(TOOL_LOGS_DIR / "start_sh.log", "w", encoding="utf-8")
    srv_proc = subprocess.Popen(
        ["bash", str(FORGERYVCR_ROOT / "tools" / "start.sh")],
        env=env,
        stdout=srv_log,
        stderr=subprocess.STDOUT,
        start_new_session=True,
    )

    try:
        if not wait_gateway_ready(180):
            raise RuntimeError(f"Forensic gateway did not become ready. Inspect {TOOL_LOGS_DIR}")
        print("[toolmaps] Gateway ready on 127.0.0.1:5000. Running generate_tool_maps.py...", flush=True)
        t0 = time.time()
        cmd = [
            PYTHON_BIN,
            str(FORGERYVCR_ROOT / "data" / "prepare" / "generate_tool_maps.py"),
            "--base_dir", str(CACHE_832_ROOT),
            "--datasets", *CLASSIC7_OFFICIAL_KEYS,
            "--out_root", str(TOOL_MAPS_ROOT),
            "--tools", "ELA", "NPP", "FFT",
            "--workers", str(args.workers),
            "--log", str(STEP0_ROOT / "tool_maps_failed.log"),
        ]
        res = subprocess.run(cmd, env=env)
        if res.returncode != 0:
            raise RuntimeError(f"generate_tool_maps.py exited with {res.returncode}")
        print(f"[toolmaps] Generation completed in {time.time()-t0:.1f}s", flush=True)
        missing = verify_all_tool_maps()
        if missing > 0:
            raise RuntimeError(f"{missing} tool maps missing after generation!")
    finally:
        print("[toolmaps] Shutting down forensic services and releasing GPU...", flush=True)
        stop_service_group(srv_proc)
        srv_log.close()

    # Confirm disk usage and GPU memory
    subprocess.run(["du", "-sh", str(CACHE_832_ROOT), str(TOOL_MAPS_ROOT)], check=False)
    subprocess.run(
        ["nvidia-smi", "--query-gpu=memory.used,memory.free", "--format=csv"],
        check=False,
    )


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Step 2 (P1): Export Native-Resolution uint8 Lossless Grayscale PNG M_mmf Heatmaps for >832px Images ONLY.

Scope (~2,022 unique >832px images across strictly allowed train/dev pools; ZERO blind-test contact):
  - hd_png_inpaint (278 training disagreements, all >832px)
  - Classic-7 (1,075 images >832px)
  - SID-500 (499 images >832px)
  - GRIP (160 images >832px)
  - AutoSplice (10 images >832px)

Strict guardrails:
  - Saves ONLY uint8 compressed grayscale PNG (NEVER float16 .npy -> total disk < 0.35 GB).
  - Hard-asserts blind allowlist on every path.
  - Hard-asserts shape == (orig_h, orig_w) for every exported PNG.
  - Verifies on 20 cross-suite samples that max|z_new - z_cached| < 1e-4 and max|m_max_new - m_max_cached| < 1e-4
    (plus uint8 quantization roundtrip error <= 1/255).
"""

from __future__ import annotations

import gc
import hashlib
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import cv2
import numpy as np
import torch
from tqdm import tqdm

CLEAN_ROOT = Path("/root/autodl-tmp/dr_foagent_clean")
OUT_DIR = CLEAN_ROOT / "step5_v6_native_spectral/step2_native_pm"
PNG_DIR = OUT_DIR / "png_u8"

sys.path.insert(0, str(CLEAN_ROOT / "common"))
sys.path.insert(0, str(CLEAN_ROOT / "step0_anchors"))
sys.path.insert(0, str(CLEAN_ROOT / "step5_v6_native_spectral"))

from metrics_and_io import save_json  # noqa: E402
from native_forensic_4view import assert_blind_allowlist, load_pm_valid  # noqa: E402
from run_frozen_mmfusion_v1 import load_mmf_v1, run_mmf_native  # noqa: E402


def main() -> None:
    t0 = time.time()
    PNG_DIR.mkdir(parents=True, exist_ok=True)
    print("================ [STEP 2] Export Native uint8 Grayscale PNG M_mmf (>832px ONLY) ================", flush=True)

    # Collect unique >832px images with their cached z_mmf_v1 & m_max for parity checks
    jobs_by_path: Dict[str, Dict[str, Any]] = {}

    def add_job(suite: str, native_path: str, orig_w: int, orig_h: int, z_cached: float, m_max_cached: float, pm832_lb: str):
        if max(orig_w, orig_h) <= 832:
            return
        rp = str(Path(native_path).resolve())
        if rp not in jobs_by_path:
            h16 = hashlib.sha256(rp.encode()).hexdigest()[:16]
            jobs_by_path[rp] = {
                "suite": suite,
                "native_path": native_path,
                "resolved_path": rp,
                "orig_w": int(orig_w),
                "orig_h": int(orig_h),
                "z_cached": float(z_cached),
                "m_max_cached": float(m_max_cached),
                "pm832_lb_path": pm832_lb,
                "out_png": str(PNG_DIR / f"{suite}_{h16}.png"),
            }

    # 1. hd_png_inpaint (278 training disagreements)
    tr_v3 = json.loads((CLEAN_ROOT / "step4_arbiter/v3_pool/dataset_l2_v3/train_l2_v3.json").read_text())
    hd_phys_by_path = {}
    hd_phys_p = CLEAN_ROOT / "step4_arbiter/v3_pool/hd_png_inpaint_cache/frozen_mmfusion_v1_hd_png_inpaint.json"
    if hd_phys_p.is_file():
        for pr in json.loads(hd_phys_p.read_text()):
            hd_phys_by_path[str(Path(pr["native_path"]).resolve())] = pr
    for r in tr_v3:
        if r["dataset"] == "hd_png_inpaint":
            rp = str(Path(r["native_path"]).resolve())
            pr = hd_phys_by_path.get(rp, {})
            add_job(
                "hd_png", r["native_path"], int(r["orig_w"]), int(r["orig_h"]),
                float(pr.get("z_mmf_v1", float(r["b"]) * 2.8391)),
                float(pr.get("m_max", -1.0)),
                r["pm832_lb_path"],
            )

    # 2. Classic-7 (>832px: 1,075)
    c7_phys = json.loads((CLEAN_ROOT / "step3_phase2_cache/classic7_phys/frozen_mmfusion_v1_classic7.json").read_text())
    for r in c7_phys:
        add_job("c7", r["native_path"], int(r["orig_w"]), int(r["orig_h"]), float(r["z_mmf_v1"]), float(r["m_max"]), r["pm832_lb_path"])

    # 3. SID-500 (>832px: 499)
    sid_phys = json.loads((CLEAN_ROOT / "step3_phase2_cache/native_sidset_s500_probe/frozen_mmfusion_v1_native_sidset_s500.json").read_text())
    for r in sid_phys:
        add_job("sid500", r["native_path"], int(r["orig_w"]), int(r["orig_h"]), float(r["z_mmf_v1"]), float(r["m_max"]), r["pm832_lb_path"])

    # 4. GRIP (>832px: 160)
    grip_phys = json.loads((CLEAN_ROOT / "step4_arbiter/v4_probe/grip_phys/frozen_mmfusion_v1_grip_cmfd.json").read_text())
    for r in grip_phys:
        add_job("grip", r["native_path"], int(r["orig_w"]), int(r["orig_h"]), float(r["z_mmf_v1"]), float(r["m_max"]), r["pm832_lb_path"])

    # 5. AutoSplice (>832px: 10)
    pool_v3 = CLEAN_ROOT / "step4_arbiter/l2_v2_clean_pool_v3"
    as_man = {int(r["idx"]): r for r in json.loads((pool_v3 / "l2_v2_pool_manifest.json").read_text()) if r["dataset"] == "autosplice"}
    as_phys = json.loads((pool_v3 / "phys_cache/frozen_mmfusion_v1_l2v2_v3_full.json").read_text())
    for r in as_phys:
        if int(r["idx"]) in as_man:
            add_job("as", r["native_path"], int(r["orig_w"]), int(r["orig_h"]), float(r["z_mmf_v1"]), float(r["m_max"]), r["pm832_lb_path"])

    jobs = list(jobs_by_path.values())
    assert_blind_allowlist([j["native_path"] for j in jobs])
    suite_cnts = {}
    for j in jobs:
        suite_cnts[j["suite"]] = suite_cnts.get(j["suite"], 0) + 1
    print(f"[STEP 2 SCOPE] Total unique >832px images = {len(jobs)} ({suite_cnts}) | ZERO blind contact", flush=True)

    # Pick 20 deterministic cross-suite verification samples (with cached m_max >= 0)
    verify_keys = set()
    for s in ("c7", "sid500", "grip", "as", "hd_png"):
        cands = [j["resolved_path"] for j in jobs if j["suite"] == s and j["m_max_cached"] >= 0.0]
        for k in cands[:5]:
            if len(verify_keys) < 20:
                verify_keys.add(k)
    for j in jobs:
        if len(verify_keys) >= 20:
            break
        if j["m_max_cached"] >= 0.0:
            verify_keys.add(j["resolved_path"])

    modal_extractor, mmf_model = load_mmf_v1("cuda")
    n_written = 0
    n_skipped = 0
    n_failed = 0
    verify_errs_z: List[float] = []
    verify_errs_mmax: List[float] = []
    verify_errs_u8: List[float] = []
    index_map: Dict[str, str] = {}

    for j in tqdm(jobs, desc="Step 2 Native MMFv1 PNG (>832px)"):
        out_p = Path(j["out_png"])
        need_verify = j["resolved_path"] in verify_keys
        if out_p.is_file() and not need_verify:
            # Quick shape header verification on already-exported file
            pm_chk = cv2.imread(str(out_p), cv2.IMREAD_GRAYSCALE)
            if pm_chk is not None and pm_chk.shape == (j["orig_h"], j["orig_w"]):
                index_map[j["native_path"]] = str(out_p)
                index_map[j["resolved_path"]] = str(out_p)
                n_skipped += 1
                continue

        try:
            pm, z_new, _, _, _, _ = run_mmf_native(modal_extractor, mmf_model, j["native_path"], device="cuda")
            assert pm.shape == (j["orig_h"], j["orig_w"]), f"PM shape {pm.shape} != ({j['orig_h']},{j['orig_w']})"
            u8 = np.clip(np.round(pm * 255.0), 0, 255).astype(np.uint8)
            ok = cv2.imwrite(str(out_p), u8, [int(cv2.IMWRITE_PNG_COMPRESSION), 6])
            assert ok, f"cv2.imwrite failed: {out_p}"

            if need_verify:
                reloaded = load_pm_valid(j["pm832_lb_path"], j["orig_w"], j["orig_h"], pm_native_path=str(out_p))
                assert reloaded.shape == (j["orig_h"], j["orig_w"])
                dz = abs(float(z_new) - j["z_cached"])
                dm = abs(float(pm.max()) - j["m_max_cached"])
                du8 = float(np.max(np.abs(reloaded - pm)))
                verify_errs_z.append(dz)
                verify_errs_mmax.append(dm)
                verify_errs_u8.append(du8)

            index_map[j["native_path"]] = str(out_p)
            index_map[j["resolved_path"]] = str(out_p)
            n_written += 1
        except Exception as e:
            n_failed += 1
            print(f"  [WARN] Failed {j['native_path']}: {e}", flush=True)

    del modal_extractor, mmf_model
    gc.collect()
    torch.cuda.empty_cache()

    fail_rate = n_failed / max(1, len(jobs))
    max_dz = max(verify_errs_z) if verify_errs_z else 0.0
    max_dm = max(verify_errs_mmax) if verify_errs_mmax else 0.0
    max_du8 = max(verify_errs_u8) if verify_errs_u8 else 0.0
    total_mb = sum(p.stat().st_size for p in PNG_DIR.glob("*.png")) / (1024 ** 2)

    print(
        f"\n[STEP 2 SUMMARY] written={n_written} skipped={n_skipped} failed={n_failed} ({fail_rate*100:.2f}%) | "
        f"disk={total_mb:.1f} MB ({total_mb/1024:.3f} GB) | "
        f"20-sample parity: max|dz|={max_dz:.6f}, max|dm_max|={max_dm:.6f}, max_u8_rt={max_du8:.5f}",
        flush=True,
    )
    assert fail_rate < 0.02, f"Failure rate {fail_rate:.4f} >= 2%!"
    assert max_dz < 1e-4, f"max|dz|={max_dz:.6f} >= 1e-4!"
    assert max_dm < 1e-4, f"max|dm_max|={max_dm:.6f} >= 1e-4!"
    assert max_du8 <= (1.0 / 255.0 + 1e-5), f"uint8 roundtrip err={max_du8:.5f} > 1/255!"

    save_json(OUT_DIR / "native_pm_index.json", index_map)
    save_json(OUT_DIR / "step2_native_pm_report.json", {
        "wall_sec": round(time.time() - t0, 1),
        "total_jobs": len(jobs),
        "suite_counts": suite_cnts,
        "written": n_written,
        "skipped": n_skipped,
        "failed": n_failed,
        "disk_mb": round(total_mb, 2),
        "verify_n": len(verify_errs_z),
        "max_dz": round(max_dz, 6),
        "max_dm_max": round(max_dm, 6),
        "max_u8_roundtrip": round(max_du8, 6),
    })
    print(f"[SAVED] {OUT_DIR / 'native_pm_index.json'} & step2_native_pm_report.json in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()

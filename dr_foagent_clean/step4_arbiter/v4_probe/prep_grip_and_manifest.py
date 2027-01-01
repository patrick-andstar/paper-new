#!/usr/bin/env python3
"""Stage-1 Prep: Prepare official GRIP CMFD manifest AND build frozen Stage-1 Probe Manifest.

Two modes:
  1) --prep-grip: Ingest extracted GRIP CMFD (80 AU + 80 TP native 1024x768 PNGs) -> grip_manifest.json
  2) --build-probe-manifest: After GRIP upstream (md_step200 + MMFusion v1) finishes, compute CB-CBC
     on GRIP and assemble the unified Stage-1 probe manifest covering:
       - fit_clean: clean debiased training sources (hd_png_inpaint_1024 + inpaint_coco + debiased native_dslr)
       - eval_grip: ALL GRIP CMFD disagreements (100% real human native PNG Copy-Move)
       - eval_autosplice: ALL 581 AutoSplice CB-CBC disagreements (zero-training OOD modern)
       - eval_classic7: ALL 1,080 Classic-7 CB-CBC disagreements (for exact zero-sampling-error P4)
       - eval_sid_p1: ALL 149 SID-500 P1 CB-CBC disagreements (incl. all 37 patched)
       - eval_sid_p2: ALL 168 SID-500 P2 CB-CBC disagreements
     For EVERY disagreement item, deterministically computes:
       - sus_xyxy: strict square crop [x1, y1, x2, y2] in native coords (using CB-CBC patched boxes!)
       - ref_xyxy: strict same-side square clean reference crop [x1, y1, x2, y2] in SAME image
                   (min physical anomaly mean, zero overlap when feasible, non-flat texture guard sigma_gray>=12)
     Hard-asserts ZERO intersection with the 20,640 untouched blind test images!
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import shutil
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
from PIL import Image, ImageFile

ImageFile.LOAD_TRUNCATED_IMAGES = True
Image.MAX_IMAGE_PIXELS = None

CLEAN_ROOT = Path("/root/autodl-tmp/dr_foagent_clean")
sys.path.insert(0, str(CLEAN_ROOT / "common"))
sys.path.insert(0, str(CLEAN_ROOT / "step2_synergy_audit"))
sys.path.insert(0, str(CLEAN_ROOT / "step4_arbiter"))

from eval_unsupervised_calibration import estimate_b_cb_cbc  # noqa: E402
from metrics_and_io import CLASSIC7, save_json  # noqa: E402
from render_forensic_4view import compute_v3_crop_box, pick_largest_valid_rgb_box_native, unletterbox_pm832  # noqa: E402


def compute_srcv_sus_box(
    rp: bool,
    rgb_rec: Dict[str, Any],
    phys_rec: Dict[str, Any],
    orig_w: int,
    orig_h: int,
    patched_boxes: Optional[List[List[float]]] = None,
) -> Tuple[List[int], str]:
    """Compute a compact square suspect window S x S suitable for within-image Self-Ref Contrast (SRCV).

    Unlike 4-view 832px context-ring cropping (which enforces min_side=333 and fills 100% of 256-384px images,
    leaving zero room for a disjoint same-image reference), SRCV uses proportional bounds:
      - Tight around target (expand=1.25) so P_sus isolates the suspect region
      - S <= 0.65 * min(W, H) whenever target fits, guaranteeing a clean non-overlapping same-side P_ref!
      - S >= max(64, int(0.28 * min(W, H))) so small targets keep enough texture context.
    """
    raw_box = None
    src = "center50"
    if rp:
        b_rgb = pick_largest_valid_rgb_box_native(rgb_rec.get("pred_boxes"), orig_w, orig_h)
        if b_rgb is not None:
            raw_box, src = b_rgb, "rgb_box"
        elif patched_boxes:
            b_pat = pick_largest_valid_rgb_box_native(patched_boxes, orig_w, orig_h)
            if b_pat is not None:
                raw_box, src = b_pat, "rgb_box_patched"
    if raw_box is None:
        pbox = phys_rec.get("peak_roi_xyxy")
        m_max = float(phys_rec.get("m_max") or 0.0)
        p_area = float(phys_rec.get("peak_roi_area_frac") or 0.0)
        if pbox is not None and m_max >= 0.20 and p_area < 0.85:
            raw_box, src = [float(v) for v in pbox], "phys_peak"
    if raw_box is None:
        # Compact center 45% square fallback so ref can sit cleanly in a corner
        S_fb = max(64, int(round(0.45 * min(orig_w, orig_h))))
        x1 = (orig_w - S_fb) // 2
        y1 = (orig_h - S_fb) // 2
        return [x1, y1, x1 + S_fb, y1 + S_fb], "center45"

    bx1, by1, bx2, by2 = [float(v) for v in raw_box]
    bx1, bx2 = max(0.0, min(orig_w, min(bx1, bx2))), max(0.0, min(orig_w, max(bx1, bx2)))
    by1, by2 = max(0.0, min(orig_h, min(by1, by2))), max(0.0, min(orig_h, max(by1, by2)))
    bw = max(1.0, bx2 - bx1)
    bh = max(1.0, by2 - by1)
    cx = 0.5 * (bx1 + bx2)
    cy = 0.5 * (by1 + by2)

    min_dim = float(min(orig_w, orig_h))
    max_dim = float(max(orig_w, orig_h))
    min_s = max(64.0, 0.28 * min_dim)
    # Cap S so that at least one clean disjoint S x S ref fits along the longer axis (<= 0.48 * max_dim when feasible)
    cap_disjoint = max(min_s, min(0.75 * min_dim, 0.48 * max_dim))
    target_s = max(bw, bh) * 1.25
    if max(bw, bh) <= cap_disjoint:
        S = int(round(min(max(target_s, min_s), cap_disjoint)))
    else:
        # Genuine huge target (>48% of long side): cap at min_dim so no gray bars
        S = int(round(min(max(bw, bh), min_dim)))
    S = max(32, min(S, int(min_dim)))
    x1 = max(0, min(orig_w - S, int(round(cx - 0.5 * S))))
    y1 = max(0, min(orig_h - S, int(round(cy - 0.5 * S))))
    return [x1, y1, x1 + S, y1 + S], src

STD_RGB_C7 = 4.1551
STD_PHYS_C7 = 2.8391
PROBE_ROOT = CLEAN_ROOT / "step4_arbiter/v4_probe"


def prep_grip(grip_raw: Path, out_root: Path) -> None:
    # Official GRIP layout: CMFDdb_grip/images/IMG_C01_001.png <-> CMFDdb_grip/forged_images/TP_C01_001_copy.png
    orig_by: Dict[str, Path] = {}
    copy_by: Dict[str, Path] = {}
    for p in sorted(grip_raw.rglob("*.png")):
        st = p.stem
        if st.startswith("IMG_") and ("trim" not in st) and ("alpha" not in st):
            key = st[len("IMG_"):]
            orig_by[key] = p
        elif st.startswith("TP_") and st.endswith("_copy"):
            key = st[len("TP_"):-len("_copy")]
            copy_by[key] = p
    common = sorted(set(orig_by.keys()) & set(copy_by.keys()))
    assert len(common) >= 75, f"Expected >=75 GRIP pairs, found {len(common)} in {grip_raw}"

    nat_dir = out_root / "grip_clean/native"
    png_dir = out_root / "grip_clean/png_832"
    nat_dir.mkdir(parents=True, exist_ok=True)
    png_dir.mkdir(parents=True, exist_ok=True)

    rows: List[Dict[str, Any]] = []
    idx = 0
    for k, stem in enumerate(common):
        for gt_fake, src_p in ((False, orig_by[stem]), (True, copy_by[stem])):
            tag = "tp" if gt_fake else "au"
            dst_nat = nat_dir / f"grip_{tag}_{k:04d}.png"
            dst_832 = png_dir / f"grip_{tag}_{k:04d}.png"
            shutil.copy2(src_p, dst_nat)
            with Image.open(dst_nat) as im:
                rgb = im.convert("RGB")
                ow, oh = rgb.size
                rgb.resize((832, 832), Image.Resampling.LANCZOS).save(dst_832, format="PNG")
            rows.append(
                {
                    "idx": idx,
                    "uid": f"grip_{tag}_{k:04d}",
                    "dataset": "grip_cmfd",
                    "gt_fake": gt_fake,
                    "native_path": str(dst_nat),
                    "img_832_path": str(dst_832),
                    "orig_w": ow,
                    "orig_h": oh,
                    "file_ext": ".png",
                    "base_stem": stem,
                }
            )
            idx += 1

    save_json(out_root / "grip_manifest.json", rows)
    print(f"[GRIP PREP] Saved {len(rows)} native images ({len(common)} pairs) -> {out_root / 'grip_manifest.json'}", flush=True)


def _box_iou(b1: List[int], b2: List[int]) -> float:
    x1 = max(b1[0], b2[0])
    y1 = max(b1[1], b2[1])
    x2 = min(b1[2], b2[2])
    y2 = min(b1[3], b2[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    a1 = max(1, (b1[2] - b1[0]) * (b1[3] - b1[1]))
    a2 = max(1, (b2[2] - b2[0]) * (b2[3] - b2[1]))
    return float(inter) / float(a1 + a2 - inter)


def find_clean_ref_window(
    native_path: str,
    pm832_lb_path: str,
    sus_xyxy: List[int],
    orig_w: int,
    orig_h: int,
) -> Tuple[List[int], Dict[str, float]]:
    """Deterministically find a same-side square clean reference window in the SAME image.

    Zero labels, zero dataset stats.
    Searches a dense deterministic grid (+ mirror candidates) of same-side S x S windows:
      - Primary objective: zero overlap with sus_xyxy (if geometrically possible; else min IoU)
      - Secondary objective: lowest physical anomaly mean in pm_valid
      - Guardrail against benign sky/flat bias (R1): prefers non-flat natural texture (sigma_gray >= 12)
        and lightly penalizes extreme texture-variance mismatch vs sus_xyxy.
    """
    sx1, sy1, sx2, sy2 = [int(v) for v in sus_xyxy]
    S = max(16, int(sx2 - sx1))
    S_eff = min(S, orig_w, orig_h)

    pm_valid = unletterbox_pm832(pm832_lb_path, orig_w, orig_h)
    ph, pw = pm_valid.shape[:2]

    # Downscale grayscale native image to pm_valid size for fast O(1) integral-image variance checks
    im_bgr = cv2.imread(native_path, cv2.IMREAD_COLOR)
    if im_bgr is None:
        with Image.open(native_path) as pil_im:
            im_gray = np.asarray(pil_im.convert("L"), dtype=np.float32)
    else:
        im_gray = cv2.cvtColor(im_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    gray_s = cv2.resize(im_gray, (pw, ph), interpolation=cv2.INTER_AREA)

    # Integral images for O(1) box mean & std
    int_pm = cv2.integral(pm_valid.astype(np.float64))
    int_g = cv2.integral(gray_s.astype(np.float64))
    int_g2 = cv2.integral((gray_s.astype(np.float64)) ** 2)

    def box_stats(bx1: int, by1: int, bx2: int, by2: int) -> Tuple[float, float]:
        px1 = max(0, min(pw - 1, int(round(bx1 * pw / float(orig_w)))))
        py1 = max(0, min(ph - 1, int(round(by1 * ph / float(orig_h)))))
        px2 = max(px1 + 1, min(pw, int(round(bx2 * pw / float(orig_w)))))
        py2 = max(py1 + 1, min(ph, int(round(by2 * ph / float(orig_h)))))
        area = float((px2 - px1) * (py2 - py1))
        pm_m = (int_pm[py2, px2] - int_pm[py1, px2] - int_pm[py2, px1] + int_pm[py1, px1]) / area
        g_m = (int_g[py2, px2] - int_g[py1, px2] - int_g[py2, px1] + int_g[py1, px1]) / area
        g2_m = (int_g2[py2, px2] - int_g2[py1, px2] - int_g2[py2, px1] + int_g2[py1, px1]) / area
        g_std = math.sqrt(max(0.0, g2_m - g_m * g_m))
        return float(pm_m), float(g_std)

    sus_pm, sus_std = box_stats(max(0, sx1), max(0, sy1), min(orig_w, sx2), min(orig_h, sy2))
    scx, scy = 0.5 * (sx1 + sx2), 0.5 * (sy1 + sy2)

    # Candidate grid (9x9 + 4 corners + 3 mirrors)
    cands: List[Tuple[int, int]] = []
    max_x = max(0, orig_w - S_eff)
    max_y = max(0, orig_h - S_eff)
    xs = sorted(set(int(round(max_x * i / 8.0)) for i in range(9))) if max_x > 0 else [0]
    ys = sorted(set(int(round(max_y * i / 8.0)) for i in range(9))) if max_y > 0 else [0]
    for yy in ys:
        for xx in xs:
            cands.append((xx, yy))
    # Mirror candidates
    for mx, my in [
        (orig_w - sx2, sy1),
        (sx1, orig_h - sy2),
        (orig_w - sx2, orig_h - sy2),
    ]:
        cands.append((max(0, min(max_x, int(mx))), max(0, min(max_y, int(my)))))
    cands = sorted(set(cands))

    best_box = [0, 0, S_eff, S_eff]
    best_score = 1e18
    best_meta = {"ref_iou": 1.0, "ref_pm": 1.0, "ref_std": 0.0, "sus_pm": sus_pm, "sus_std": sus_std}

    diag = math.hypot(float(orig_w), float(orig_h)) + 1e-6
    for xx, yy in cands:
        cand = [xx, yy, xx + S_eff, yy + S_eff]
        iou = _box_iou(sus_xyxy, cand)
        pm_m, g_std = box_stats(xx, yy, xx + S_eff, yy + S_eff)
        flat_pen = 0.40 if g_std < 12.0 else 0.0
        # Mild texture-similarity regularization to avoid comparing detailed face vs blank sky
        std_gap = abs(math.log1p(g_std) - math.log1p(sus_std)) * 0.05
        ccx, ccy = xx + 0.5 * S_eff, yy + 0.5 * S_eff
        dist_bonus = -0.02 * (math.hypot(ccx - scx, ccy - scy) / diag)
        # Strong penalty on overlap so disjoint windows always win when available
        score = 5.0 * iou + pm_m + flat_pen + std_gap + dist_bonus
        if score < best_score:
            best_score = score
            best_box = cand
            best_meta = {
                "ref_iou": round(iou, 4),
                "ref_pm": round(pm_m, 4),
                "ref_std": round(g_std, 2),
                "sus_pm": round(sus_pm, 4),
                "sus_std": round(sus_std, 2),
                "side_ratio": round(S_eff / float(S), 4),
            }

    # If original S > min(W, H) (rare wide-box reflect case), center ref around best_box with exact side S
    if S > S_eff:
        rcx = 0.5 * (best_box[0] + best_box[2])
        rcy = 0.5 * (best_box[1] + best_box[3])
        rx1 = int(round(rcx - 0.5 * S))
        ry1 = int(round(rcy - 0.5 * S))
        best_box = [rx1, ry1, rx1 + S, ry1 + S]
    return best_box, best_meta


def assert_blind_isolation(items: List[Dict[str, Any]]) -> None:
    """Hard assertion: zero touch of untouched 20,640 NIST16 / SID-Set blind images."""
    s500_paths = {
        str(Path(r["native_path"]).resolve())
        for r in json.loads(
            (CLEAN_ROOT / "step3_phase2_cache/native_sidset_s500_probe/native_sidset_s500_png832_manifest.json").read_text()
        )
    }
    for it in items:
        np_str = str(Path(it["native_path"]).resolve())
        if "nist16_raw" in np_str:
            raise RuntimeError(f"BLIND TEST VIOLATION: nist16_raw touched -> {np_str}")
        if "native_sidset/" in np_str and np_str not in s500_paths:
            raise RuntimeError(f"BLIND TEST VIOLATION: untouched native_sidset touched -> {np_str}")


def build_probe_manifest(out_root: Path) -> None:
    patch_dir = CLEAN_ROOT / "step4_arbiter/v3_cbcbc_patched_boxes"
    v3_rep = json.loads((CLEAN_ROOT / "step4_arbiter/runs_4c_v3/v3_primary_bd/eval_v3_primary_bd_step234.json").read_text())

    def collect_suite_dis(
        split_name: str,
        man: List[Dict[str, Any]],
        rgb_by: Dict[int, Dict[str, Any]],
        phys_by: Dict[int, Dict[str, Any]],
        shifts: Dict[str, float],
        patched_by: Optional[Dict[str, Any]] = None,
    ) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
        patched = patched_by or {}
        all_rows = []
        dis_items = []
        for m in man:
            idx = int(m["idx"])
            ds = m["dataset"]
            gt = bool(m["gt_fake"])
            rr = rgb_by[idx]
            pr = phys_by[idx]
            b_hat = float(shifts[ds])
            zc = float(rr["z_rgb_exact"]) - b_hat
            zp = float(pr["z_mmf_v1"])
            a = zc / STD_RGB_C7
            b = zp / STD_PHYS_C7
            z_sum = a + b
            rp = a > 0.0
            pp = b > 0.0
            all_rows.append({
                "idx": idx, "dataset": ds, "gt_fake": gt,
                "a": round(a, 5), "b": round(b, 5), "z_sum": round(z_sum, 5),
                "rp": rp, "pp": pp, "dis": (rp != pp),
            })
            if rp != pp:
                p_rec = patched.get(str(idx), {})
                p_boxes = p_rec.get("pred_boxes") if p_rec.get("has_valid_nonfull_box") else None
                sus_xyxy, crop_src = compute_srcv_sus_box(
                    rp, rr, pr, int(m["orig_w"]), int(m["orig_h"]),
                    patched_boxes=p_boxes,
                )
                ref_xyxy, ref_meta = find_clean_ref_window(
                    m["native_path"], pr["pm832_lb_path"], sus_xyxy, int(m["orig_w"]), int(m["orig_h"])
                )
                dis_items.append({
                    "split": split_name,
                    "key": f"{split_name}:{idx}_{int(rp)}",
                    "cache_key": f"{idx}_{int(rp)}",
                    "idx": idx,
                    "dataset": ds,
                    "gt_fake": gt,
                    "rp": rp,
                    "pp": pp,
                    "a": round(a, 5),
                    "b": round(b, 5),
                    "z_sum": round(z_sum, 5),
                    "native_path": m["native_path"],
                    "pm832_lb_path": pr["pm832_lb_path"],
                    "orig_w": int(m["orig_w"]),
                    "orig_h": int(m["orig_h"]),
                    "file_ext": Path(m["native_path"]).suffix.lower(),
                    "crop_source": crop_src,
                    "sus_xyxy": sus_xyxy,
                    "ref_xyxy": ref_xyxy,
                    "ref_meta": ref_meta,
                    "phys_stats": {
                        "m_max": float(pr.get("m_max", 0.0)),
                        "m_p95": float(pr.get("m_p95", 0.0)),
                        "m_mean": float(pr.get("m_mean", 0.0)),
                        "area_gt05": float(pr.get("area_gt05", 0.0)),
                        "peak_to_noise": float(pr.get("peak_to_noise", 0.0)),
                        "peak_roi_area_frac": float(pr.get("peak_roi_area_frac", 0.0)),
                        "peak_roi_energy": float(pr.get("peak_roi_energy", 0.0)),
                    },
                    "box_area_frac": float(rr.get("box_area_frac") or 0.0),
                    "has_native_box": bool(rr.get("has_valid_box")),
                })
        return all_rows, dis_items

    # 1. GRIP CMFD (new external real human traditional)
    grip_man = json.loads((out_root / "grip_manifest.json").read_text())
    grip_rgb = {int(r["idx"]): r for r in json.loads((out_root / "grip_rgb/grip_cmfd_merged.json").read_text())}
    grip_phys = {int(r["idx"]): r for r in json.loads((out_root / "grip_phys/frozen_mmfusion_v1_grip_cmfd.json").read_text())}
    grip_pat_p = out_root / "grip_patched_boxes.json"
    grip_pat = json.loads(grip_pat_p.read_text()) if grip_pat_p.is_file() else {}
    zr_g = np.asarray([float(grip_rgb[int(m["idx"])]["z_rgb_exact"]) for m in grip_man], dtype=np.float64)
    zp_g = np.asarray([float(grip_phys[int(m["idx"])]["z_mmf_v1"]) for m in grip_man], dtype=np.float64)
    b_grip, b_grip_info = estimate_b_cb_cbc(zr_g, zp_g, d_min=2.0, use_bayes=False)
    print(f"[GRIP CB-CBC] b_hat={b_grip:.4f}, info={b_grip_info}", flush=True)
    grip_all, grip_dis = collect_suite_dis("eval_grip", grip_man, grip_rgb, grip_phys, {"grip_cmfd": float(b_grip)}, grip_pat)

    # 2. AutoSplice (independent modern OOD)
    pool_v3 = CLEAN_ROOT / "step4_arbiter/l2_v2_clean_pool_v3"
    as_man = [r for r in json.loads((pool_v3 / "l2_v2_pool_manifest.json").read_text()) if r["dataset"] == "autosplice"]
    as_rgb = {int(r["idx"]): r for r in json.loads((pool_v3 / "rgb_cache_md200/l2v2_v3_pool_merged.json").read_text())}
    as_phys = {int(r["idx"]): r for r in json.loads((pool_v3 / "phys_cache/frozen_mmfusion_v1_l2v2_v3_full.json").read_text())}
    as_pat = json.loads((patch_dir / "autosplice_loso_patched_boxes.json").read_text())
    as_all, as_dis = collect_suite_dis(
        "eval_autosplice", as_man, as_rgb, as_phys,
        v3_rep["suites"]["autosplice_loso"]["cb_cbc_shifts"], as_pat
    )

    # 3. Classic-7
    c7_man = json.loads((CLEAN_ROOT / "step0_anchors/classic7_manifest.json").read_text())
    c7_rgb = {int(r["idx"]): r for r in json.loads((CLEAN_ROOT / "step1_agent_rgb/eval_runs/md_step200/classic7_merged.json").read_text())}
    c7_phys = {int(r["idx"]): r for r in json.loads((CLEAN_ROOT / "step3_phase2_cache/classic7_phys/frozen_mmfusion_v1_classic7.json").read_text())}
    c7_pat = json.loads((patch_dir / "classic7_patched_boxes.json").read_text())
    c7_all, c7_dis = collect_suite_dis(
        "eval_classic7", c7_man, c7_rgb, c7_phys,
        v3_rep["suites"]["classic7"]["cb_cbc_shifts"], c7_pat
    )

    # 4. SID-500 P1 & P2
    sid_dir = CLEAN_ROOT / "step3_phase2_cache/native_sidset_s500_probe"
    sid_man = json.loads((sid_dir / "native_sidset_s500_png832_manifest.json").read_text())
    sid_phys = {int(r["idx"]): r for r in json.loads((sid_dir / "frozen_mmfusion_v1_native_sidset_s500.json").read_text())}
    sid_p1_rgb = {int(r["idx"]): r for r in json.loads((sid_dir / "md200_rgb_mapped.json").read_text())}
    sid_p2_raw = {int(r["idx"]): r for r in json.loads((sid_dir / "md_step200_native_png832_exact.json").read_text())}
    sid_p2_rgb = {}
    for k, rec in sid_p2_raw.items():
        mr = dict(sid_p1_rgb[k])
        mr["z_rgb_exact"] = float(rec["z_rgb_exact"])
        mr["pred_fake"] = bool(float(rec["z_rgb_exact"]) > 0.0)
        if not mr["pred_fake"]:
            mr["pred_boxes"] = []
            mr["has_valid_box"] = False
        sid_p2_rgb[k] = mr
    p1_pat = json.loads((patch_dir / "sid500_p1_hf_patched_boxes.json").read_text())
    p2_pat = json.loads((patch_dir / "sid500_p2_png_patched_boxes.json").read_text())
    p1_all, p1_dis = collect_suite_dis(
        "eval_sid_p1", sid_man, sid_p1_rgb, sid_phys,
        v3_rep["suites"]["sid500_p1_hf"]["cb_cbc_shifts"], p1_pat
    )
    p2_all, p2_dis = collect_suite_dis(
        "eval_sid_p2", sid_man, sid_p2_rgb, sid_phys,
        v3_rep["suites"]["sid500_p2_png"]["cb_cbc_shifts"], p2_pat
    )

    # 5. Clean debiased fit_clean pool (ZERO Classic-7 / SID / AutoSplice / GRIP; ZERO k%2 jpg shortcut!)
    # From existing train_l2_v3.json:
    #   - hd_png_inpaint_1024 (100% PNG, zero k%2 bug)
    #   - inpaint_coco (100% PNG, zero k%2 bug)
    #   - native_dslr_splice & native_dslr_copymove: ONLY keep balanced .jpg subset (equal AU/TP .jpg count)
    #     so inside fit_clean, P(fake|.jpg) == 0.50 and P(fake|.png) is balanced via sample weights!
    tr_v3 = json.loads((CLEAN_ROOT / "step4_arbiter/v3_pool/dataset_l2_v3/train_l2_v3.json").read_text())
    fit_raw = []
    # Keep all hd_png_inpaint & inpaint_coco
    for r in tr_v3:
        ds = r["dataset"]
        if ds in ("hd_png_inpaint", "inpaint_coco"):
            fit_raw.append(r)
    # For native_dslr_splice / copymove, restrict strictly to .jpg-only balanced pairs to completely eliminate
    # the k%2 (.jpg+poisson vs .png+feather) codec shortcut during Stage-1 linear/MLP probing!
    for ds in ("native_dslr_splice", "native_dslr_copymove"):
        sub_jpg_au = [r for r in tr_v3 if r["dataset"] == ds and (not r["gt_fake"]) and Path(r["native_path"]).suffix.lower() == ".jpg"]
        sub_jpg_tp = [r for r in tr_v3 if r["dataset"] == ds and r["gt_fake"] and Path(r["native_path"]).suffix.lower() == ".jpg"]
        # Match count cleanly so AU == TP within .jpg
        n_keep = min(len(sub_jpg_au), len(sub_jpg_tp))
        fit_raw.extend(sub_jpg_au[:n_keep])
        fit_raw.extend(sub_jpg_tp[:n_keep])

    # Load phys caches by native_path (immune to idx renumbering across pools)
    hd_phys = {r["native_path"]: r for r in json.loads((CLEAN_ROOT / "step4_arbiter/v3_pool/hd_png_cache/phys_cache/frozen_mmfusion_v1_hd_png_inpaint.json").read_text())}
    dslr_phys = {r["native_path"]: r for r in json.loads((CLEAN_ROOT / "step4_arbiter/v3_pool/native_dslr/phys_cache/frozen_mmfusion_v1_v3_native_dslr.json").read_text())}
    as_phys_by_path = {r["native_path"]: r for r in as_phys.values()}

    fit_dis = []
    for r in fit_raw:
        ds = r["dataset"]
        idx = int(r["idx"])
        rp = bool(r["rgb_pred"])
        pp = bool(r["phys_pred"])
        np_k = r["native_path"]
        pr = hd_phys.get(np_k) or as_phys_by_path.get(np_k) or dslr_phys.get(np_k) or {}
        # Re-compute compact SRCV sus_xyxy from raw_box_xyxy so fit_clean has matching disjoint ref geometry!
        rb = r.get("raw_box_xyxy")
        ow_f, oh_f = int(r["orig_w"]), int(r["orig_h"])
        if rb and len(rb) == 4:
            bx1, by1, bx2, by2 = [float(v) for v in rb]
            bw, bh = max(1.0, bx2 - bx1), max(1.0, by2 - by1)
            cx, cy = 0.5 * (bx1 + bx2), 0.5 * (by1 + by2)
            min_d, max_d = float(min(ow_f, oh_f)), float(max(ow_f, oh_f))
            min_s = max(64.0, 0.28 * min_d)
            cap_dj = max(min_s, min(0.75 * min_d, 0.48 * max_d))
            S = int(round(min(max(max(bw, bh) * 1.25, min_s), cap_dj))) if max(bw, bh) <= cap_dj else int(round(min(max(bw, bh), min_d)))
            S = max(32, min(S, int(min_d)))
            x1 = max(0, min(ow_f - S, int(round(cx - 0.5 * S))))
            y1 = max(0, min(oh_f - S, int(round(cy - 0.5 * S))))
            sus_xyxy = [x1, y1, x1 + S, y1 + S]
        else:
            sus_xyxy = [int(v) for v in r["crop_xyxy"]]
        ref_xyxy, ref_meta = find_clean_ref_window(
            r["native_path"], r["pm832_lb_path"], sus_xyxy, int(r["orig_w"]), int(r["orig_h"])
        )
        fit_dis.append({
            "split": "fit_clean",
            "key": f"fit_clean:{ds}:{idx}_{int(rp)}",
            "cache_key": f"{ds}:{idx}_{int(rp)}",
            "idx": idx,
            "dataset": ds,
            "gt_fake": bool(r["gt_fake"]),
            "rp": rp,
            "pp": pp,
            "a": round(float(r["a"]), 5),
            "b": round(float(r["b"]), 5),
            "z_sum": round(float(r["z_sum"]), 5),
            "native_path": r["native_path"],
            "pm832_lb_path": r["pm832_lb_path"],
            "orig_w": int(r["orig_w"]),
            "orig_h": int(r["orig_h"]),
            "file_ext": Path(r["native_path"]).suffix.lower(),
            "crop_source": r.get("crop_source", "unknown"),
            "sus_xyxy": sus_xyxy,
            "ref_xyxy": ref_xyxy,
            "ref_meta": ref_meta,
            "phys_stats": {
                "m_max": float(pr.get("m_max", 0.0)),
                "m_p95": float(pr.get("m_p95", 0.0)),
                "m_mean": float(pr.get("m_mean", 0.0)),
                "area_gt05": float(pr.get("area_gt05", 0.0)),
                "peak_to_noise": float(pr.get("peak_to_noise", 0.0)),
                "peak_roi_area_frac": float(pr.get("peak_roi_area_frac", 0.0)),
                "peak_roi_energy": float(pr.get("peak_roi_energy", 0.0)),
            },
            "box_area_frac": 0.0,
            "has_native_box": r.get("crop_source") == "rgb_box",
        })

    all_dis = fit_dis + grip_dis + as_dis + c7_dis + p1_dis + p2_dis
    assert_blind_isolation(all_dis)

    # Check fit_clean codec symmetry
    fc_ext = Counter((r["file_ext"], r["gt_fake"]) for r in fit_dis)
    print("[FIT_CLEAN codec x gt]:", dict(fc_ext), flush=True)
    for sp_name, lst in [
        ("fit_clean", fit_dis), ("eval_grip", grip_dis), ("eval_autosplice", as_dis),
        ("eval_classic7", c7_dis), ("eval_sid_p1", p1_dis), ("eval_sid_p2", p2_dis),
    ]:
        disjoint_pct = 100.0 * sum(1 for x in lst if x["ref_meta"]["ref_iou"] < 0.05) / max(1, len(lst))
        print(f"  {sp_name:16s}: n_dis={len(lst):4d} (rp1={sum(x['rp'] for x in lst):3d}, rp0={sum(not x['rp'] for x in lst):3d}, AU={sum(not x['gt_fake'] for x in lst):3d}, TP={sum(x['gt_fake'] for x in lst):3d}) | disjoint_ref={disjoint_pct:.1f}%", flush=True)

    # Freeze manifest hash
    keys_str = "\n".join(x["key"] for x in all_dis)
    sha = hashlib.sha256(keys_str.encode()).hexdigest()[:16]

    pkg = {
        "manifest_sha256_16": sha,
        "grip_cbcbc": {"b_hat": float(b_grip), "info": b_grip_info},
        "all_rows_by_suite": {
            "eval_grip": grip_all,
            "eval_autosplice": as_all,
            "eval_classic7": c7_all,
            "eval_sid_p1": p1_all,
            "eval_sid_p2": p2_all,
        },
        "dis_items": all_dis,
    }
    save_json(out_root / "v4_probe_manifest.json", pkg)
    print(f"[SAVED] {out_root / 'v4_probe_manifest.json'} (total dis={len(all_dis)}, sha256={sha})", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--prep-grip", action="store_true")
    ap.add_argument("--build-probe-manifest", action="store_true")
    ap.add_argument("--grip-raw", default=str(PROBE_ROOT / "grip_raw"))
    ap.add_argument("--out-root", default=str(PROBE_ROOT))
    args = ap.parse_args()
    if args.prep_grip:
        prep_grip(Path(args.grip_raw), Path(args.out_root))
    if args.build_probe_manifest:
        build_probe_manifest(Path(args.out_root))


if __name__ == "__main__":
    main()

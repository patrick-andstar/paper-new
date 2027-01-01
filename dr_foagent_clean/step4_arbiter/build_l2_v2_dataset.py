#!/usr/bin/env python3
"""Build Step 4C-v2 pure-visual training JSON (2,500-4,000 items) + held-out LOSO cross-source val JSON.

Implements all P0-2 / P0-3 / Reconstruction 1-2 rules:
  1. Strict Leave-One-Source-Out (LOSO) separation:
       - Held-out LOSO validation source (default 'autosplice'): 0 samples ever enter training!
       - Training sources: all remaining clean sources ('lorenzo_splicing', 'object_removal', 'inpaint_coco').
  2. Breaks the tiny 1:1:1:1 truncation deadlock via:
       - Keeping ALL true disagreements D across train sources and balancing the 4 quadrants
         (Q2_FP, Q2_FN, Q3_FP, Q3_FN) via inverse-frequency `sample_weight` (mean weight = 1.0,
         overall Real:Fake = 1:1 and RGB-wins:Phys-wins = 1:1).
       - Augmenting with high-value upstream Hard Cases (consistent errors Q4 + low-margin
         boundary Q1 samples, strictly balanced 1:1 Real:Fake, `is_disagreement=False` so P0-3
         isomorphic residual loss masks them with `m_dis=0`!) to reach target 2,800-3,600 items.
  3. Uses exact Classic-7 frozen std_rgb & std_phys from the locked Step 3A-v2 upstream model so
     train-time z_sum and test-time z_sum are 100% scale-aligned.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

CLEAN_ROOT = Path("/root/autodl-tmp/dr_foagent_clean")
sys.path.insert(0, str(CLEAN_ROOT / "common"))
sys.path.insert(0, str(CLEAN_ROOT / "step4_arbiter"))

from metrics_and_io import compute_image_metrics, save_json, sigmoid  # noqa: E402
from run_arbiter_vlm import compute_crop_and_delta_mode  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--rgb-json", required=True)
    ap.add_argument("--phys-json", required=True)
    ap.add_argument("--std-rgb", type=float, required=True, help="Frozen Classic-7 std_rgb of locked upstream")
    ap.add_argument("--std-phys", type=float, required=True, help="Frozen Classic-7 std_phys of MMFusion v1")
    ap.add_argument("--loso-dataset", default="autosplice")
    ap.add_argument("--hard-cases-per-class", type=int, default=0, help="Must stay 0 per [P0-3] (Q4 forbidden to prevent View-3 heatmap inversion)")
    ap.add_argument("--hard-case-weight", type=float, default=0.75, help="Sample weight for non-disagreement hard cases")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    rng = random.Random(args.seed)
    manifest = json.loads(Path(args.manifest).read_text(encoding="utf-8"))
    rgb_by = {int(r["idx"]): r for r in json.loads(Path(args.rgb_json).read_text(encoding="utf-8"))}
    phys_by = {int(r["idx"]): r for r in json.loads(Path(args.phys_json).read_text(encoding="utf-8"))}

    std_rgb = float(args.std_rgb)
    std_phys = float(args.std_phys)

    # Diagnostic per-source upstream AUROC/ACC report
    by_ds: Dict[str, List[Dict[str, Any]]] = {}
    for m in manifest:
        by_ds.setdefault(m["dataset"], []).append(m)

    source_diagnostics: Dict[str, Any] = {}
    for ds, ms in sorted(by_ds.items()):
        gts = [bool(m["gt_fake"]) for m in ms]
        zr = [float(rgb_by[int(m["idx"])]["z_rgb_exact"]) for m in ms]
        zp = [float(phys_by[int(m["idx"])]["z_mmf_v1"]) for m in ms]
        mr = compute_image_metrics(gts, probs=[sigmoid(z) for z in zr], preds=[z > 0 for z in zr])
        mp = compute_image_metrics(gts, probs=[sigmoid(z) for z in zp], preds=[z > 0 for z in zp])
        source_diagnostics[ds] = {
            "n": len(ms),
            "role": "LOSO_VAL" if ds == args.loso_dataset else "TRAIN",
            "rgb_acc": mr["ACC"],
            "rgb_auroc": mr["AUROC"],
            "phys_acc": mp["ACC"],
            "phys_auroc": mp["AUROC"],
        }

    train_dis: List[Dict[str, Any]] = []
    train_hard_au: List[Dict[str, Any]] = []
    train_hard_tp: List[Dict[str, Any]] = []

    loso_all_rows: List[Dict[str, Any]] = []
    loso_dis_items: List[Dict[str, Any]] = []

    for m in manifest:
        idx = int(m["idx"])
        rr = rgb_by[idx]
        pr = phys_by[idx]
        gt = bool(m["gt_fake"])
        zr = float(rr["z_rgb_exact"])
        zp = float(pr["z_mmf_v1"])
        a = zr / std_rgb
        b = zp / std_phys
        z_sum = a + b
        rp = zr > 0.0
        pp = zp > 0.0
        is_dis = rp != pp

        if rp == gt and pp == gt:
            quad = "Q1"
        elif rp != gt and pp == gt:
            quad = "Q2_FN" if gt else "Q2_FP"
        elif rp == gt and pp != gt:
            quad = "Q3_FN" if gt else "Q3_FP"
        else:
            quad = "Q4_FN" if gt else "Q4_FP"

        if m["dataset"] == args.loso_dataset:
            loso_all_rows.append(
                {
                    "idx": idx,
                    "dataset": m["dataset"],
                    "gt_fake": gt,
                    "rgb_pred": rp,
                    "phys_pred": pp,
                    "is_disagreement": is_dis,
                    "quad": quad,
                    "a": round(a, 5),
                    "b": round(b, 5),
                    "z_sum": round(z_sum, 5),
                    "aligned_score": round(0.5 * sigmoid(a) + 0.5 * sigmoid(b), 6),
                    "aligned_pred": bool(z_sum > 0.0),
                }
            )
            if is_dis:
                crop_xyxy, crop_source, _ = compute_crop_and_delta_mode(rp, rr, pr, int(m["orig_w"]), int(m["orig_h"]))
                loso_dis_items.append(
                    {
                        "idx": idx,
                        "dataset": m["dataset"],
                        "gt_fake": gt,
                        "rgb_pred": rp,
                        "quad": quad,
                        "z_sum": round(z_sum, 5),
                        "native_path": m["native_path"],
                        "pm832_lb_path": pr["pm832_lb_path"],
                        "crop_xyxy": crop_xyxy,
                        "crop_source": crop_source,
                    }
                )
            continue

        # Training source sample
        crop_xyxy, crop_source, _ = compute_crop_and_delta_mode(rp, rr, pr, int(m["orig_w"]), int(m["orig_h"]))
        rec = {
            "idx": idx,
            "uid": m["uid"],
            "dataset": m["dataset"],
            "gt_fake": gt,
            "rgb_pred": rp,
            "phys_pred": pp,
            "is_disagreement": is_dis,
            "quad": quad,
            "z_sum": round(z_sum, 5),
            "abs_z_sum": round(abs(z_sum), 5),
            "native_path": m["native_path"],
            "pm832_lb_path": pr["pm832_lb_path"],
            "crop_xyxy": crop_xyxy,
            "crop_source": crop_source,
        }
        if is_dis:
            train_dis.append(rec)
        # [P0-3]: Q4 non-disagreements are strictly excluded to prevent 180-deg View-3 heatmap semantic inversion.
        elif quad == "Q1" and args.hard_cases_per_class > 0:
            rec["_hard_key"] = (1, abs(z_sum))
            if gt:
                train_hard_tp.append(rec)
            else:
                train_hard_au.append(rec)

    # 1. Assign exact 4-quadrant balanced sample_weights on ALL true disagreements ([P0-3] exact 1:1:1:1 total weight!)
    q_counts = Counter(r["quad"] for r in train_dis)
    total_dis = len(train_dis)
    active_quads = [q for q in ("Q2_FP", "Q2_FN", "Q3_FP", "Q3_FN") if q_counts[q] > 0]
    assert len(active_quads) == 4, f"Missing disagreement quadrant(s): {dict(q_counts)}"
    target_per_quad = total_dis / 4.0

    # Clip per-sample weight for numerical stability, then re-normalize EACH quadrant's sum to EXACT target_per_quad!
    raw_w_by_quad = {q: min(3.0, max(0.35, target_per_quad / q_counts[q])) for q in active_quads}
    sum_by_quad = {q: raw_w_by_quad[q] * q_counts[q] for q in active_quads}
    renorm_w_by_quad = {q: raw_w_by_quad[q] * (target_per_quad / sum_by_quad[q]) for q in active_quads}
    for r in train_dis:
        r["sample_weight"] = round(renorm_w_by_quad[r["quad"]], 6)

    eff_quad_w_sums = {q: round(sum(r["sample_weight"] for r in train_dis if r["quad"] == q), 3) for q in active_quads}
    eff_rf_w = {
        "real": round(sum(r["sample_weight"] for r in train_dis if not r["gt_fake"]), 3),
        "fake": round(sum(r["sample_weight"] for r in train_dis if r["gt_fake"]), 3),
    }

    # 2. Optional Q1-only low-margin cases (default 0 per [P0-3])
    train_hard_au.sort(key=lambda x: x["_hard_key"])
    train_hard_tp.sort(key=lambda x: x["_hard_key"])
    n_hard = min(args.hard_cases_per_class, len(train_hard_au), len(train_hard_tp))
    hard_selected = train_hard_au[:n_hard] + train_hard_tp[:n_hard]
    for r in hard_selected:
        r.pop("_hard_key", None)
        r["sample_weight"] = float(args.hard_case_weight)

    train_all = train_dis + hard_selected
    rng.shuffle(train_all)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    save_json(out_dir / "train_l2_v2.json", train_all)
    save_json(
        out_dir / "loso_val_l2_v2.json",
        {"loso_dataset": args.loso_dataset, "all_rows": loso_all_rows, "dis_items": loso_dis_items},
    )

    summary = {
        "std_rgb_frozen": std_rgb,
        "std_phys_frozen": std_phys,
        "loso_dataset": args.loso_dataset,
        "source_diagnostics": source_diagnostics,
        "train_total": len(train_all),
        "train_dis_n": len(train_dis),
        "train_hard_n": len(hard_selected),
        "train_by_dataset": dict(Counter(r["dataset"] for r in train_all)),
        "train_by_quad": dict(Counter(r["quad"] for r in train_all)),
        "train_dis_by_quad": dict(q_counts),
        "effective_quad_weight_sums": eff_quad_w_sums,
        "effective_real_fake_weight_sums": eff_rf_w,
        "train_real_fake": dict(Counter("fake" if r["gt_fake"] else "real" for r in train_all)),
        "train_crop_sources": dict(Counter(r["crop_source"] for r in train_all)),
        "loso_all_n": len(loso_all_rows),
        "loso_dis_n": len(loso_dis_items),
        "loso_dis_by_quad": dict(Counter(r["quad"] for r in loso_dis_items)),
    }
    save_json(out_dir / "l2_v2_dataset_summary.json", summary)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()

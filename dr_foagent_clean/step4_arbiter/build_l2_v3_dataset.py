#!/usr/bin/env python3
"""Step 4C-v3 Step 1c: Assemble multi-paradigm pure-disagreement dataset + dual LOSO validation sets.

Implements implementation_plan.md v4.2 strictly:
  1. Unifies 5 training sub-sources + 2 independent LOSO validation suites:
       - Training Trad-PS (50% total weight):
           * `native_dslr_splice`   (32% budget)
           * `native_dslr_copymove` (18% budget)
       - Training Modern-AI (50% total weight):
           * `hd_png_inpaint`       (16.67% budget)
           * `inpaint_coco`         (16.67% budget, reused from l2_v2_clean_pool_v3)
           * `object_removal`       (16.67% budget, reused from l2_v2_clean_pool_v3)
       - LOSO-Modern: `autosplice` (855:855, reused from l2_v2_clean_pool_v3 + Step 0 patched boxes)
       - LOSO-Trad-Human: `loso_trad_grip` (80:80 real human CopyMove) + `loso_trad_splice` (200:200 cross-camera Splice)
  2. Runs per-subsource zero-label CB-CBC (`estimate_b_cb_cbc(..., d_min=2.0, use_bayes=False)`) so train
     disagreement routing & `z_sum_cal` match test-time Level 1 CB-CBC 100% identically!
  3. Runs optional 1-pass `md_step200` forced-prefix box patching (`<answer>fake, `) on CB-CBC flipped-positive
     boxless disagreements across the NEW sources (`hd_png_inpaint`, `native_dslr_*`, `loso_trad_*`) so
     training & validation share the exact same `rgb_box / rgb_box_patched / phys_peak` crop distribution.
  4. Computes IPF-balanced `sample_weight` enforcing ALL hard assertions simultaneously:
       - Zero Q4 hard-case poisoning (`train_hard_n == 0`)
       - Per-subsource AU:TP total weight == 1:1
       - Global Trad:Modern total weight == 50:50
       - Global 4-quadrant (`Q2_FP / Q2_FN / Q3_FP / Q3_FN`) total weight == 1:1:1:1
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import random
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
from PIL import Image
from tqdm import tqdm

os.environ.setdefault("MAX_PIXELS", "1003520")

CLEAN_ROOT = Path("/root/autodl-tmp/dr_foagent_clean")
sys.path.insert(0, str(CLEAN_ROOT / "common"))
sys.path.insert(0, str(CLEAN_ROOT / "step2_synergy_audit"))
sys.path.insert(0, str(CLEAN_ROOT / "step4_arbiter"))

from eval_unsupervised_calibration import estimate_b_cb_cbc  # noqa: E402
from extract_exact_z_rgb import DEFAULT_SYSTEM_PROMPT, DEFAULT_USER_PROMPT  # noqa: E402
from metrics_and_io import compute_image_metrics, parse_forgeryvcr_response, save_json, sigmoid  # noqa: E402
from render_forensic_4view import compute_v3_crop_box, pick_largest_valid_rgb_box_native  # noqa: E402

STD_RGB_C7 = 4.1551
STD_PHYS_C7 = 2.8391

TRAIN_BUDGETS = {
    "native_dslr_splice": 0.32,
    "native_dslr_copymove": 0.18,
    "hd_png_inpaint": 1.0 / 6.0,
    "inpaint_coco": 1.0 / 6.0,
    "object_removal": 1.0 / 6.0,
}
TRAD_SOURCES = {"native_dslr_splice", "native_dslr_copymove"}
MODERN_SOURCES = {"hd_png_inpaint", "inpaint_coco", "object_removal"}


def load_source_bundle(
    manifest_path: Path,
    rgb_json: Path,
    phys_json: Path,
    keep_datasets: Optional[set] = None,
    patched_boxes_json: Optional[Path] = None,
) -> List[Dict[str, Any]]:
    man = json.loads(manifest_path.read_text(encoding="utf-8"))
    rgb_by = {int(r["idx"]): r for r in json.loads(rgb_json.read_text(encoding="utf-8"))}
    phys_by = {int(r["idx"]): r for r in json.loads(phys_json.read_text(encoding="utf-8"))}
    patched = (
        json.loads(patched_boxes_json.read_text(encoding="utf-8"))
        if (patched_boxes_json and patched_boxes_json.is_file())
        else {}
    )
    out = []
    for m in man:
        ds = m["dataset"]
        if keep_datasets is not None and ds not in keep_datasets:
            continue
        idx = int(m["idx"])
        rr = rgb_by[idx]
        pr = phys_by[idx]
        p_rec = patched.get(str(idx), {})
        p_boxes = p_rec.get("pred_boxes") if p_rec.get("has_valid_nonfull_box") else None
        out.append(
            {
                "uid": m.get("uid", f"{ds}_{idx}"),
                "orig_idx": idx,
                "dataset": ds,
                "gt_fake": bool(m["gt_fake"]),
                "native_path": m["native_path"],
                "img_832_path": m.get("img_832_path") or m["native_path"],
                "orig_w": int(m["orig_w"]),
                "orig_h": int(m["orig_h"]),
                "pm832_lb_path": pr["pm832_lb_path"],
                "z_rgb_exact": float(rr["z_rgb_exact"]),
                "z_mmf_v1": float(pr["z_mmf_v1"]),
                "rgb_rec": rr,
                "phys_rec": pr,
                "patched_boxes": p_boxes,
            }
        )
    return out


def patch_missing_cbcbc_boxes(
    records: List[Dict[str, Any]],
    b_by_ds: Dict[str, float],
    model_path: str,
    cache_path: Path,
) -> None:
    """Run 1-pass forced-prefix `<answer>fake, ` box recovery on CB-CBC flipped-positive boxless targets."""
    existing: Dict[str, Any] = json.loads(cache_path.read_text(encoding="utf-8")) if cache_path.is_file() else {}
    targets: List[Dict[str, Any]] = []
    for r in records:
        ds = r["dataset"]
        if ds in ("inpaint_coco", "object_removal", "autosplice"):
            continue  # Reuse existing clean caches / Step 0 patched boxes per plan v4.2
        b_hat = b_by_ds[ds]
        rp_cal = (r["z_rgb_exact"] - b_hat) > 0.0
        pp = r["z_mmf_v1"] > 0.0
        has_orig = pick_largest_valid_rgb_box_native(r["rgb_rec"].get("pred_boxes"), 1000, 1000) is not None
        if rp_cal and (rp_cal != pp) and (not has_orig) and (r["patched_boxes"] is None):
            if r["uid"] in existing:
                rec_e = existing[r["uid"]]
                if rec_e.get("has_valid_nonfull_box"):
                    r["patched_boxes"] = rec_e["pred_boxes"]
            else:
                targets.append(r)

    if not targets:
        print(f"[PATCH-NEW] 0 new targets need forced box patching (reused {len(existing)} cached).", flush=True)
        return

    print(f"[PATCH-NEW] Recovering conditional boxes for {len(targets)} new CB-CBC flipped-positive targets...", flush=True)
    from transformers import AutoProcessor

    try:
        from transformers import AutoModelForImageTextToText as AutoVLMModel
    except ImportError:
        from transformers import AutoModelForVision2Seq as AutoVLMModel

    processor = AutoProcessor.from_pretrained(model_path, trust_remote_code=True)
    if hasattr(processor, "image_processor"):
        processor.image_processor.max_pixels = 1003520
    processor.tokenizer.padding_side = "left"
    if processor.tokenizer.pad_token_id is None:
        processor.tokenizer.pad_token = processor.tokenizer.eos_token

    forced_prefix = "<answer>fake, "
    msgs = [
        {"role": "system", "content": DEFAULT_SYSTEM_PROMPT},
        {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": DEFAULT_USER_PROMPT}]},
    ]
    prompt_str = processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True) + forced_prefix

    model = AutoVLMModel.from_pretrained(
        model_path, torch_dtype=torch.bfloat16, attn_implementation="sdpa", device_map="cuda", trust_remote_code=True
    )
    model.eval()

    n_valid = 0
    with torch.inference_mode():
        for r in tqdm(targets, desc="Patching new-source CB-CBC boxes"):
            with Image.open(r["img_832_path"]) as im:
                rgb_im = im.convert("RGB")
                if rgb_im.size != (832, 832):
                    rgb_im = rgb_im.resize((832, 832), Image.Resampling.LANCZOS)
            inp = processor(text=[prompt_str], images=[rgb_im], return_tensors="pt", padding=True).to("cuda")
            in_len = inp["input_ids"].shape[1]
            out_ids = model.generate(
                **inp,
                do_sample=False,
                max_new_tokens=48,
                pad_token_id=processor.tokenizer.pad_token_id,
                eos_token_id=processor.tokenizer.eos_token_id,
            )
            gen_txt = processor.tokenizer.decode(out_ids[0][in_len:], skip_special_tokens=False)
            gen_txt = (gen_txt.split("</answer>")[0] if "</answer>" in gen_txt else gen_txt.split("<|im_end|>")[0]) + "</answer>"
            full_txt = forced_prefix + gen_txt
            parsed = parse_forgeryvcr_response(full_txt)
            valid = pick_largest_valid_rgb_box_native(parsed["pred_boxes"], 1000, 1000) is not None
            if valid:
                n_valid += 1
                r["patched_boxes"] = parsed["pred_boxes"]
            existing[r["uid"]] = {
                "dataset": r["dataset"],
                "pred_boxes": parsed["pred_boxes"],
                "has_valid_nonfull_box": valid,
                "raw_output": full_txt,
            }

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    save_json(cache_path, existing)
    print(f"[PATCH-NEW] Recovered {n_valid}/{len(targets)} ({100.0*n_valid/len(targets):.1f}%) valid boxes -> {cache_path}", flush=True)
    del model
    gc.collect()
    torch.cuda.empty_cache()


def compute_ipf_weights(train_dis: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Iterative Proportional Fitting enforcing simultaneously:
      1. Per-subsource AU:TP total weight == 1:1
      2. Global Trad:Modern total weight == 50:50 (exact sub-source budgets)
      3. Global 4-quadrant (Q2_FP / Q2_FN / Q3_FP / Q3_FN) total weight == 1:1:1:1
    """
    n = len(train_dis)
    assert n > 0
    # Normalize budgets across active train sources
    active_ds = sorted({r["dataset"] for r in train_dis})
    for ds in active_ds:
        assert ds in TRAIN_BUDGETS, f"Unexpected train dataset: {ds}"
    tot_b = sum(TRAIN_BUDGETS[ds] for ds in active_ds)
    budgets = {ds: TRAIN_BUDGETS[ds] / tot_b for ds in active_ds}

    # Verify every source has both AU and TP disagreements, and all 4 global quadrants are non-empty
    ds_cls_idxs: Dict[Tuple[str, bool], List[int]] = {}
    quad_idxs: Dict[str, List[int]] = {}
    for i, r in enumerate(train_dis):
        ds_cls_idxs.setdefault((r["dataset"], bool(r["gt_fake"])), []).append(i)
        quad_idxs.setdefault(r["quad"], []).append(i)
    for ds in active_ds:
        assert len(ds_cls_idxs.get((ds, False), [])) > 0, f"{ds} missing AU disagreements!"
        assert len(ds_cls_idxs.get((ds, True), [])) > 0, f"{ds} missing TP disagreements!"
    for q in ("Q2_FP", "Q2_FN", "Q3_FP", "Q3_FN"):
        assert len(quad_idxs.get(q, [])) > 0, f"Missing global quadrant {q}!"

    w = np.ones(n, dtype=np.float64)
    # Initialize to exact per-source AU/TP budgets (sum(w) = n)
    for (ds, gt), idxs in ds_cls_idxs.items():
        w[idxs] = (0.5 * budgets[ds] * n) / float(len(idxs))

    # IPF raking: 60 outer iterations (first 40 softly clamped to [0.20, 5.0], last 20 exact convergence)
    for it in range(60):
        # Step A: match global 4 quadrants to 0.25 * n each
        for q, idxs in quad_idxs.items():
            cur = float(w[idxs].sum())
            if cur > 0:
                w[idxs] *= (0.25 * n) / cur
        # Step B: match each (ds, gt) cell to 0.5 * budgets[ds] * n
        for (ds, gt), idxs in ds_cls_idxs.items():
            cur = float(w[idxs].sum())
            if cur > 0:
                w[idxs] *= (0.5 * budgets[ds] * n) / cur
        if it < 40:
            w = np.clip(w, 0.20, 5.0)
            w *= float(n) / float(w.sum())

    # One final exact global quadrant pass if needed, then verify all 3 constraints!
    # Check max residual; if quadrant drift > 0.005, do 40 unclipped alternating passes
    for _ in range(40):
        for q, idxs in quad_idxs.items():
            w[idxs] *= (0.25 * n) / float(w[idxs].sum())
        for (ds, gt), idxs in ds_cls_idxs.items():
            w[idxs] *= (0.5 * budgets[ds] * n) / float(w[idxs].sum())
    # Final normalize so sum(w) == n (mean weight == 1.0)
    w *= float(n) / float(w.sum())

    for i, r in enumerate(train_dis):
        r["sample_weight"] = round(float(w[i]), 6)

    # Audit & hard assertions
    w_tot = float(sum(r["sample_weight"] for r in train_dis))
    w_trad = float(sum(r["sample_weight"] for r in train_dis if r["dataset"] in TRAD_SOURCES))
    w_mod = float(sum(r["sample_weight"] for r in train_dis if r["dataset"] in MODERN_SOURCES))
    q_sums = {q: round(float(sum(r["sample_weight"] for r in train_dis if r["quad"] == q)) / w_tot, 4) for q in ("Q2_FP", "Q2_FN", "Q3_FP", "Q3_FN")}
    ds_sums = {}
    for ds in active_ds:
        w_au = float(sum(r["sample_weight"] for r in train_dis if r["dataset"] == ds and not r["gt_fake"]))
        w_tp = float(sum(r["sample_weight"] for r in train_dis if r["dataset"] == ds and r["gt_fake"]))
        ds_sums[ds] = {"au_frac": round(w_au / w_tot, 4), "tp_frac": round(w_tp / w_tot, 4), "tot_frac": round((w_au + w_tp) / w_tot, 4)}
        assert abs(w_au - w_tp) / max(1e-9, w_au + w_tp) < 0.015, f"{ds} AU/TP weight imbalance: {w_au} vs {w_tp}"

    assert abs(w_trad / w_tot - 0.50) < 0.015, f"Trad/Modern imbalance: {w_trad/w_tot:.4f}"
    for q, frac in q_sums.items():
        assert abs(frac - 0.25) < 0.015, f"Quadrant {q} weight fraction drifted: {frac}"

    return {
        "mean_w": round(w_tot / n, 4),
        "min_w": round(float(w.min()), 4),
        "max_w": round(float(w.max()), 4),
        "p95_w": round(float(np.percentile(w, 95)), 4),
        "trad_frac": round(w_trad / w_tot, 4),
        "modern_frac": round(w_mod / w_tot, 4),
        "quad_fracs": q_sums,
        "per_source_fracs": ds_sums,
    }


def build_suite_payload(
    suite_name: str,
    records: List[Dict[str, Any]],
    b_by_ds: Dict[str, float],
    local_size: int = 832,
) -> Dict[str, Any]:
    """Build exact LOSO evaluation payload matching CB-CBC Level 1 calibration."""
    all_rows: List[Dict[str, Any]] = []
    dis_items: List[Dict[str, Any]] = []

    for seq_idx, r in enumerate(records):
        ds = r["dataset"]
        b_hat = b_by_ds[ds]
        zc = r["z_rgb_exact"] - b_hat
        zp = r["z_mmf_v1"]
        a = zc / STD_RGB_C7
        b = zp / STD_PHYS_C7
        z_sum = a + b
        rp = a > 0.0
        pp = b > 0.0
        is_dis = rp != pp
        gt = r["gt_fake"]
        if rp == gt and pp == gt:
            quad = "Q1"
        elif rp != gt and pp == gt:
            quad = "Q2_FN" if gt else "Q2_FP"
        elif rp == gt and pp != gt:
            quad = "Q3_FN" if gt else "Q3_FP"
        else:
            quad = "Q4_FN" if gt else "Q4_FP"

        all_rows.append(
            {
                "idx": seq_idx,
                "uid": r["uid"],
                "dataset": ds,
                "gt_fake": gt,
                "z_rgb_raw": round(r["z_rgb_exact"], 5),
                "b_hat": round(b_hat, 5),
                "a": round(a, 5),
                "b": round(b, 5),
                "z_sum": round(z_sum, 5),
                "rgb_pred": rp,
                "phys_pred": pp,
                "is_disagreement": is_dis,
                "quad": quad,
                "aligned_pred": bool(z_sum > 0.0),
            }
        )
        if is_dis:
            crop_xyxy, crop_src = compute_v3_crop_box(
                rp, r["rgb_rec"], r["phys_rec"], r["orig_w"], r["orig_h"], patched_boxes=r["patched_boxes"], local_size=local_size
            )
            dis_items.append(
                {
                    "idx": seq_idx,
                    "uid": r["uid"],
                    "dataset": ds,
                    "gt_fake": gt,
                    "rgb_pred": rp,
                    "phys_pred": pp,
                    "quad": quad,
                    "a": round(a, 5),
                    "b": round(b, 5),
                    "z_sum": round(z_sum, 5),
                    "native_path": r["native_path"],
                    "orig_w": r["orig_w"],
                    "orig_h": r["orig_h"],
                    "pm832_lb_path": r["pm832_lb_path"],
                    "crop_xyxy": crop_xyxy,
                    "crop_source": crop_src,
                }
            )
    return {
        "suite_name": suite_name,
        "cb_cbc_shifts": {ds: round(b_by_ds[ds], 5) for ds in sorted({r["dataset"] for r in records})},
        "all_rows": all_rows,
        "dis_items": dis_items,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default=str(CLEAN_ROOT / "step4_arbiter/v3_pool/dataset_l2_v3"))
    ap.add_argument("--model-path", default=str(CLEAN_ROOT / "step1_agent_rgb/merged_ckpts_multidomain/md_step200"))
    ap.add_argument("--d-min", type=float, default=2.0)
    ap.add_argument("--local-size", type=int, default=832)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(args.seed)

    # 1. Load all 3 bundles
    old_pool = CLEAN_ROOT / "step4_arbiter/l2_v2_clean_pool_v3"
    hd_root = CLEAN_ROOT / "step4_arbiter/v3_pool/hd_png_cache"
    dslr_root = CLEAN_ROOT / "step4_arbiter/v3_pool/native_dslr"

    recs_old_train = load_source_bundle(
        old_pool / "l2_v2_pool_manifest.json",
        old_pool / "rgb_cache_md200/l2v2_v3_pool_merged.json",
        old_pool / "phys_cache/frozen_mmfusion_v1_l2v2_v3_full.json",
        keep_datasets={"inpaint_coco", "object_removal"},
    )
    recs_autosplice = load_source_bundle(
        old_pool / "l2_v2_pool_manifest.json",
        old_pool / "rgb_cache_md200/l2v2_v3_pool_merged.json",
        old_pool / "phys_cache/frozen_mmfusion_v1_l2v2_v3_full.json",
        keep_datasets={"autosplice"},
        patched_boxes_json=CLEAN_ROOT / "step4_arbiter/v3_cbcbc_patched_boxes/autosplice_loso_patched_boxes.json",
    )
    recs_hd = load_source_bundle(
        CLEAN_ROOT / "step1_agent_rgb/stage2_calib_v3/hd_png_inpaint_1024/hd_png_manifest_with_refs.json",
        hd_root / "rgb_cache_md200/hd_png_inpaint_merged.json",
        hd_root / "phys_cache/frozen_mmfusion_v1_hd_png_inpaint.json",
        keep_datasets={"hd_png_inpaint"},
    )
    recs_dslr_all = load_source_bundle(
        dslr_root / "v3_native_dslr_manifest.json",
        dslr_root / "rgb_cache_md200/v3_native_dslr_merged.json",
        dslr_root / "phys_cache/frozen_mmfusion_v1_v3_native_dslr.json",
    )
    recs_dslr_train = [r for r in recs_dslr_all if r["dataset"] in TRAD_SOURCES]
    recs_loso_trad = [r for r in recs_dslr_all if r["dataset"].startswith("loso_trad_")]

    all_records = recs_old_train + recs_hd + recs_dslr_train + recs_autosplice + recs_loso_trad

    # 2. Compute per-subsource zero-label CB-CBC shift + upstream diagnostic report
    by_ds: Dict[str, List[Dict[str, Any]]] = {}
    for r in all_records:
        by_ds.setdefault(r["dataset"], []).append(r)

    b_by_ds: Dict[str, float] = {}
    source_diag: Dict[str, Any] = {}
    for ds, rows in sorted(by_ds.items()):
        zr = np.asarray([r["z_rgb_exact"] for r in rows], dtype=np.float64)
        zp = np.asarray([r["z_mmf_v1"] for r in rows], dtype=np.float64)
        b_hat, info = estimate_b_cb_cbc(zr, zp, d_min=args.d_min, use_bayes=False)
        b_by_ds[ds] = float(b_hat)

        gts = [r["gt_fake"] for r in rows]
        zc = zr - b_hat
        mr_raw = compute_image_metrics(gts, probs=[sigmoid(x) for x in zr.tolist()], preds=(zr > 0).tolist())
        mr_cal = compute_image_metrics(gts, probs=[sigmoid(x) for x in zc.tolist()], preds=(zc > 0).tolist())
        mp = compute_image_metrics(gts, probs=[sigmoid(x) for x in zp.tolist()], preds=(zp > 0).tolist())
        z_sum = zc / STD_RGB_C7 + zp / STD_PHYS_C7
        ma = compute_image_metrics(gts, probs=[sigmoid(x) for x in z_sum.tolist()], preds=(z_sum > 0).tolist())
        n_dis = int(((zc > 0) != (zp > 0)).sum())
        source_diag[ds] = {
            "n": len(rows),
            "b_hat": round(float(b_hat), 4),
            "cb_cbc_mode": info.get("mode"),
            "rgb_raw_acc": mr_raw["ACC"],
            "rgb_cal_acc": mr_cal["ACC"],
            "rgb_auroc": mr_raw["AUROC"],
            "phys_acc": mp["ACC"],
            "phys_auroc": mp["AUROC"],
            "cbcbc_aligned_acc": ma["ACC"],
            "cbcbc_aligned_auroc": ma["AUROC"],
            "n_dis_cal": n_dis,
        }
        print(f"[SRC] {ds:22s}: n={len(rows):4d} b_hat={b_hat:+.3f} ({info.get('mode')}) "
              f"RGB={mr_cal['ACC']*100:.1f}%({mr_raw['AUROC']:.3f}) Phys={mp['ACC']*100:.1f}%({mp['AUROC']:.3f}) "
              f"Aln={ma['ACC']*100:.1f}% n_dis={n_dis}", flush=True)

    # 3. Patch CB-CBC flipped-positive boxless disagreements across new sources
    patch_missing_cbcbc_boxes(
        all_records,
        b_by_ds,
        args.model_path,
        out_dir / "v3_new_sources_patched_boxes.json",
    )

    # 4. Build pure disagreement training set (ZERO Q4, ZERO Q1)
    train_records = recs_dslr_train + recs_hd + recs_old_train
    train_dis: List[Dict[str, Any]] = []
    for seq_i, r in enumerate(train_records):
        ds = r["dataset"]
        b_hat = b_by_ds[ds]
        zc = r["z_rgb_exact"] - b_hat
        zp = r["z_mmf_v1"]
        a = zc / STD_RGB_C7
        b = zp / STD_PHYS_C7
        z_sum = a + b
        rp = a > 0.0
        pp = b > 0.0
        if rp == pp:
            continue  # Strictly pure true disagreements only (train_hard_n == 0)!
        gt = r["gt_fake"]
        if rp != gt and pp == gt:
            quad = "Q2_FN" if gt else "Q2_FP"
        else:
            quad = "Q3_FN" if gt else "Q3_FP"
        crop_xyxy, crop_src = compute_v3_crop_box(
            rp, r["rgb_rec"], r["phys_rec"], r["orig_w"], r["orig_h"], patched_boxes=r["patched_boxes"], local_size=args.local_size
        )
        # Keep raw box for lightweight scale jitter during training!
        raw_box = None
        if rp:
            raw_box = pick_largest_valid_rgb_box_native(r["rgb_rec"].get("pred_boxes"), r["orig_w"], r["orig_h"])
            if raw_box is None and r["patched_boxes"]:
                raw_box = pick_largest_valid_rgb_box_native(r["patched_boxes"], r["orig_w"], r["orig_h"])
        if raw_box is None:
            pr_roi = r["phys_rec"].get("peak_roi_xyxy")
            if pr_roi is not None and float(r["phys_rec"].get("m_max") or 0.0) >= 0.20 and float(r["phys_rec"].get("peak_roi_area_frac") or 0.0) < 0.85:
                raw_box = [float(x) for x in pr_roi]

        train_dis.append(
            {
                "idx": seq_i,
                "uid": r["uid"],
                "dataset": ds,
                "paradigm": "trad" if ds in TRAD_SOURCES else "modern",
                "gt_fake": gt,
                "rgb_pred": rp,
                "phys_pred": pp,
                "is_disagreement": True,
                "quad": quad,
                "a": round(a, 5),
                "b": round(b, 5),
                "z_sum": round(z_sum, 5),
                "native_path": r["native_path"],
                "orig_w": r["orig_w"],
                "orig_h": r["orig_h"],
                "pm832_lb_path": r["pm832_lb_path"],
                "crop_xyxy": crop_xyxy,
                "raw_box_xyxy": [round(x, 2) for x in raw_box] if raw_box else None,
                "crop_source": crop_src,
            }
        )

    w_audit = compute_ipf_weights(train_dis)
    rng.shuffle(train_dis)

    # 5. Build dual LOSO validation suites (100% disjoint from training)
    loso_modern = build_suite_payload("loso_modern_autosplice", recs_autosplice, b_by_ds, local_size=args.local_size)
    loso_trad = build_suite_payload("loso_trad_human", recs_loso_trad, b_by_ds, local_size=args.local_size)

    save_json(out_dir / "train_l2_v3.json", train_dis)
    save_json(out_dir / "loso_modern_autosplice.json", loso_modern)
    save_json(out_dir / "loso_trad_human.json", loso_trad)

    summary = {
        "std_rgb_frozen": STD_RGB_C7,
        "std_phys_frozen": STD_PHYS_C7,
        "d_min": args.d_min,
        "train_total": len(train_dis),
        "train_hard_n": 0,
        "train_by_dataset": dict(Counter(r["dataset"] for r in train_dis)),
        "train_by_quad": dict(Counter(r["quad"] for r in train_dis)),
        "train_by_paradigm": dict(Counter(r["paradigm"] for r in train_dis)),
        "train_crop_sources": dict(Counter(r["crop_source"] for r in train_dis)),
        "weight_audit": w_audit,
        "loso_modern": {
            "all_n": len(loso_modern["all_rows"]),
            "dis_n": len(loso_modern["dis_items"]),
            "dis_by_quad": dict(Counter(r["quad"] for r in loso_modern["dis_items"])),
            "crop_sources": dict(Counter(r["crop_source"] for r in loso_modern["dis_items"])),
        },
        "loso_trad": {
            "all_n": len(loso_trad["all_rows"]),
            "dis_n": len(loso_trad["dis_items"]),
            "by_dataset": dict(Counter(r["dataset"] for r in loso_trad["all_rows"])),
            "dis_by_dataset": dict(Counter(r["dataset"] for r in loso_trad["dis_items"])),
            "dis_by_quad": dict(Counter(r["quad"] for r in loso_trad["dis_items"])),
            "crop_sources": dict(Counter(r["crop_source"] for r in loso_trad["dis_items"])),
        },
        "source_diagnostics": source_diag,
    }
    save_json(out_dir / "l2_v3_dataset_summary.json", summary)
    print("\n=== L2-V3 DATASET SUMMARY ===", flush=True)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()

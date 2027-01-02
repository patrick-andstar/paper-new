#!/usr/bin/env python3
"""Step 7: Deterministic bs=1 Full 5-Suite Orthogonal Ablation, Counterfactual Audit & Champion Verdict.

Evaluates the Gate-1-locked champion Arbiter v6.0 checkpoint in deterministic bs=1 across all 5 allowed suites
(Classic-7, AutoSplice, SID-500 P1, SID-500 P2, GRIP; STRICTLY ZERO contact with 20,640 blind test set),
producing:
  1. Complete 2x2 orthogonal ablation matrix under frozen 1-sigma CG-BARF
     (sigma_AS recomputed ONCE on external AutoSplice, min_abs_z_sum=0.03, NIST16 fixed at empirical 69.00%):
       - v5.1 locked baseline (Orig upstream + P8)
       - Module A only (ModA + P8)
       - Arbiter v6.0 only (Orig upstream + Arbiter v6.0)
       - Combined (ModA + Arbiter v6.0)
     plus CB-CBC v2 baselines without arbiter!
  2. Counterfactual & shortcut audits:
       - SID-P2 AU area correlation: |corr(z_arb, log_area | AU)| <= 0.15
       - SID-P1 50 native rectangular AU center-crop square counterfactual:
           |mean(z_sq - z_rect)| <= 0.25 AND |AUC(sq vs rect) - 0.50| <= 0.06
  3. Replacement win-line check vs v5.1:
       (C7 >= 87.40% OR Full-9 P1 >= 85.40%)
       AND DSO >= 94.5%, Korus >= 71.5%, CocoGlide >= 78.1%, SID-P1 >= 86.0%,
           AutoSplice >= 83.3%, C6 AUROC >= 0.9145, C6 FPR <= 12.5%, AND all counterfactuals PASS.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import cv2
import numpy as np
import torch
from PIL import Image, ImageFile
from sklearn.metrics import roc_auc_score
from tqdm import tqdm

ImageFile.LOAD_TRUNCATED_IMAGES = True
Image.MAX_IMAGE_PIXELS = None
os.environ["MIN_PIXELS"] = "65536"
os.environ["MAX_PIXELS"] = "1003520"

CLEAN_ROOT = Path("/root/autodl-tmp/dr_foagent_clean")
PROBE_ROOT = CLEAN_ROOT / "step4_arbiter/v4_probe"
V6_ROOT = CLEAN_ROOT / "step5_v6_native_spectral"

sys.path.insert(0, str(CLEAN_ROOT / "common"))
sys.path.insert(0, str(V6_ROOT))

from arbiter_v6_trainer import VARIANT_PRESETS, get_pm_native_path, load_native_pm_index  # noqa: E402
from metrics_and_io import save_json  # noqa: E402
from native_forensic_4view import (  # noqa: E402
    assert_blind_allowlist,
    build_v6_prompt_text,
    compute_native_square_crop_v6,
    load_pm_valid,
    lock_processor_pixels,
    render_native_forensic_views,
    select_raw_box_v6,
)
from step1_moduleA_dualscale import NIST16_FIXED_ACC, eval_rows_cgbarf  # noqa: E402


def safe_auc(y: List[int], s: List[float]) -> Optional[float]:
    if len(y) < 2 or len(set(y)) < 2:
        return None
    return float(roc_auc_score(y, s))


def pearson_corr(x: List[float], y: List[float]) -> Optional[float]:
    if len(x) < 3:
        return None
    xa, ya = np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64)
    if float(xa.std()) < 1e-12 or float(ya.std()) < 1e-12:
        return None
    return round(float(np.corrcoef(xa, ya)[0, 1]), 4)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", required=True, choices=list(VARIANT_PRESETS.keys()))
    ap.add_argument("--ckpt", required=True, help="Path to winning Arbiter v6.0 PEFT adapter dir")
    ap.add_argument("--out-dir", default=str(V6_ROOT / "step7_final_eval"))
    ap.add_argument("--module-a-on", action="store_true", help="Whether Module A was enabled at Gate 1")
    args = ap.parse_args()

    t0 = time.time()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    vcfg = VARIANT_PRESETS[args.variant]
    n_views = 3 if vcfg["drop_view3"] else 4
    local_size = int(vcfg.get("local_size", 576))
    refine_large = bool(vcfg["refine_large_rgb_box"])

    print(f"================ [STEP 7 FINAL EVAL] {args.variant} | ckpt={args.ckpt} ================", flush=True)
    pm_index = load_native_pm_index()

    # 1. Load Orig CB-CBC v2 rows & Module A CB-CBC v2 rows from Step 1
    orig_suites = json.loads((V6_ROOT / "step1_moduleA/orig_v2_all_rows_by_suite.json").read_text())
    moda_suites = json.loads((V6_ROOT / "step1_moduleA/moduleA_all_rows_by_suite.json").read_text())

    # Load all dev manifests, RGB caches, Phys caches, and CB-CBC patched boxes
    c7_man = {int(r["idx"]): r for r in json.loads((CLEAN_ROOT / "step0_anchors/classic7_manifest.json").read_text())}
    c7_rgb = {int(r["idx"]): r for r in json.loads((CLEAN_ROOT / "step1_agent_rgb/eval_runs/md_step200/classic7_merged.json").read_text())}
    c7_phys = {int(r["idx"]): r for r in json.loads((CLEAN_ROOT / "step3_phase2_cache/classic7_phys/frozen_mmfusion_v1_classic7.json").read_text())}
    c7_pat = json.loads((CLEAN_ROOT / "step4_arbiter/v3_cbcbc_patched_boxes/classic7_patched_boxes.json").read_text())

    pool_v3 = CLEAN_ROOT / "step4_arbiter/l2_v2_clean_pool_v3"
    as_man = {int(r["idx"]): r for r in json.loads((pool_v3 / "l2_v2_pool_manifest.json").read_text()) if r["dataset"] == "autosplice"}
    as_rgb = {int(r["idx"]): r for r in json.loads((pool_v3 / "rgb_cache_md200/l2v2_v3_pool_merged.json").read_text())}
    as_phys = {int(r["idx"]): r for r in json.loads((pool_v3 / "phys_cache/frozen_mmfusion_v1_l2v2_v3_full.json").read_text())}
    as_pat = json.loads((CLEAN_ROOT / "step4_arbiter/v3_cbcbc_patched_boxes/autosplice_loso_patched_boxes.json").read_text())

    sid_dir = CLEAN_ROOT / "step3_phase2_cache/native_sidset_s500_probe"
    sid_man = {int(r["idx"]): r for r in json.loads((sid_dir / "frozen_mmfusion_v1_native_sidset_s500.json").read_text())}
    sid_phys = sid_man
    sid_p1_rgb = {int(r["idx"]): r for r in json.loads((sid_dir / "md200_rgb_mapped.json").read_text())}
    sid_p2_raw = {int(r["idx"]): r for r in json.loads((sid_dir / "md_step200_native_png832_exact.json").read_text())}
    sid_p2_rgb = {}
    for k_idx, rec in sid_p2_raw.items():
        mr = dict(sid_p1_rgb[k_idx])
        mr["z_rgb_exact"] = float(rec["z_rgb_exact"])
        mr["pred_fake"] = bool(float(rec["z_rgb_exact"]) > 0.0)
        if not mr["pred_fake"]:
            mr["pred_boxes"] = []
            mr["has_valid_box"] = False
        sid_p2_rgb[k_idx] = mr
    p1_pat = json.loads((CLEAN_ROOT / "step4_arbiter/v3_cbcbc_patched_boxes/sid500_p1_hf_patched_boxes.json").read_text())
    p2_pat = json.loads((CLEAN_ROOT / "step4_arbiter/v3_cbcbc_patched_boxes/sid500_p2_png_patched_boxes.json").read_text())

    grip_man = {int(r["idx"]): r for r in json.loads((PROBE_ROOT / "grip_manifest.json").read_text())}
    grip_rgb = {int(r["idx"]): r for r in json.loads((PROBE_ROOT / "grip_rgb/grip_cmfd_merged.json").read_text())}
    grip_phys = {int(r["idx"]): r for r in json.loads((PROBE_ROOT / "grip_phys/frozen_mmfusion_v1_grip_cmfd.json").read_text())}

    lookup = {
        "eval_classic7": (c7_man, c7_rgb, c7_phys, c7_pat),
        "eval_autosplice": (as_man, as_rgb, as_phys, as_pat),
        "eval_sid_p1": (sid_man, sid_p1_rgb, sid_phys, p1_pat),
        "eval_sid_p2": (sid_man, sid_p2_rgb, sid_phys, p2_pat),
        "eval_grip": (grip_man, grip_rgb, grip_phys, {}),
    }

    # Collect UNION of all disagreements across Orig & Module A so we score each unique (split, idx, rp) ONCE!
    union_items: Dict[str, Dict[str, Any]] = {}
    for suites_dict in (orig_suites, moda_suites):
        for sn, rows in suites_dict.items():
            man, rby, pby, pat = lookup[sn]
            for r in rows:
                if not r["dis"]:
                    continue
                k = f"{sn}:{r['idx']}_{int(r['rp'])}"
                if k in union_items:
                    continue
                idx = int(r["idx"])
                m, rr, pr = man[idx], rby[idx], pby[idx]
                ow, oh = int(m["orig_w"]), int(m["orig_h"])
                p_rec = pat.get(str(idx), {})
                p_boxes = p_rec.get("pred_boxes") if p_rec.get("has_valid_nonfull_box") else None
                raw_box, bsrc = select_raw_box_v6(
                    bool(r["rp"]), rr, pr, ow, oh, patched_boxes=p_boxes, refine_large_rgb_box=refine_large
                )
                union_items[k] = {
                    "key": k, "split": sn, "dataset": r["dataset"], "idx": idx,
                    "rp": bool(r["rp"]), "gt_fake": bool(r["gt_fake"]),
                    "native_path": m["native_path"],
                    "pm832_lb_path": pr["pm832_lb_path"],
                    "pm_native_path": get_pm_native_path(m["native_path"], pm_index),
                    "orig_w": ow, "orig_h": oh,
                    "crop_v6": compute_native_square_crop_v6(raw_box, ow, oh),
                    "box_src": bsrc,
                }

    items_list = list(union_items.values())
    assert_blind_allowlist([x["native_path"] for x in items_list])
    print(f"[UNION DISAGREEMENTS] Scoring {len(items_list)} unique items in deterministic bs=1 (ZERO blind contact)...", flush=True)

    # 2. Load Arbiter v6.0 champion with fp32 Aligner promotion BEFORE PeftModel
    from peft import PeftModel
    from transformers import AutoProcessor
    try:
        from transformers import AutoModelForImageTextToText as AutoVLMModel
    except ImportError:
        from transformers import AutoModelForVision2Seq as AutoVLMModel

    model_path = str(CLEAN_ROOT / "models/Qwen3-VL-4B-Instruct")
    processor = AutoProcessor.from_pretrained(model_path, trust_remote_code=True)
    lock_processor_pixels(processor)
    processor.tokenizer.padding_side = "left"
    if processor.tokenizer.pad_token_id is None:
        processor.tokenizer.pad_token = processor.tokenizer.eos_token
    fake_id = processor.tokenizer.encode("fake", add_special_tokens=False)[0]
    real_id = processor.tokenizer.encode("real", add_special_tokens=False)[0]
    prompt_text = build_v6_prompt_text(processor, n_views=n_views)

    base = AutoVLMModel.from_pretrained(
        model_path, torch_dtype=torch.bfloat16, attn_implementation="sdpa", device_map="cuda", trust_remote_code=True
    )
    base.model.visual.merger.float()
    if hasattr(base.model.visual, "deepstack_merger_list"):
        for m_layer in base.model.visual.deepstack_merger_list:
            m_layer.float()
    model = PeftModel.from_pretrained(base, args.ckpt).eval()

    @torch.no_grad()
    def score_views(views: List[Image.Image]) -> float:
        inp = processor(text=[prompt_text], images=[views], padding=True, return_tensors="pt").to("cuda", non_blocking=True)
        with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            last = model(**inp, use_cache=False, logits_to_keep=1).logits[:, -1, :].float()
        return float((last[0, fake_id] - last[0, real_id]).item())

    z_v6_raw: Dict[str, float] = {}
    z_v6: Dict[str, float] = {}
    for it in tqdm(items_list, desc=f"Step 7 {args.variant} bs=1 ({len(items_list)})"):
        views = render_native_forensic_views(
            it["native_path"], it["pm832_lb_path"], it["crop_v6"], it["orig_w"], it["orig_h"],
            pm_native_path=it["pm_native_path"],
            view1_target_side=int(vcfg["view1_target_side"]),
            local_size=local_size, view4_target_side=512, drop_view3=bool(vcfg["drop_view3"]),
        )
        zv = score_views(views)
        z_v6_raw[it["key"]] = zv
        z_v6[it["key"]] = round(zv, 5)

    # Determinism repeat check on first 4 items (compare raw floats to avoid 5e-6 rounding artifact)
    det_diffs = []
    for it in items_list[:4]:
        views = render_native_forensic_views(
            it["native_path"], it["pm832_lb_path"], it["crop_v6"], it["orig_w"], it["orig_h"],
            pm_native_path=it["pm_native_path"],
            view1_target_side=int(vcfg["view1_target_side"]),
            local_size=local_size, view4_target_side=512, drop_view3=bool(vcfg["drop_view3"]),
        )
        det_diffs.append(abs(score_views(views) - z_v6_raw[it["key"]]))
    print(f"[BS=1 DETERMINISM] 4-sample repeat max|dz| = {max(det_diffs):.6f}", flush=True)

    # 3. SID-P1 50 Native Rectangular AU Center-Square Counterfactual Audit
    rect_au_50 = [r for r in sid_man.values() if (not r["gt_fake"]) and int(r["orig_w"]) != int(r["orig_h"])]
    rect_au_50.sort(key=lambda x: int(x["idx"]))
    rect_au_50 = rect_au_50[:50]
    assert len(rect_au_50) == 50, f"Expected 50 SID-P1 rectangular AU, got {len(rect_au_50)}"
    assert_blind_allowlist([r["native_path"] for r in rect_au_50])

    cf_z_rect, cf_z_sq = [], []
    for r in tqdm(rect_au_50, desc="Step 7 SID-P1 50-AU Rect->Sq CF"):
        idx = int(r["idx"])
        ow, oh = int(r["orig_w"]), int(r["orig_h"])
        pm_nat = get_pm_native_path(r["native_path"], pm_index)
        pm_full = load_pm_valid(r["pm832_lb_path"], ow, oh, pm_native_path=pm_nat)
        if pm_full.shape != (oh, ow):
            pm_full = cv2.resize(pm_full, (ow, oh), interpolation=cv2.INTER_LINEAR)

        # Keep IDENTICAL center local crop (inside the inscribed square) so ONLY View 1/4 aspect ratio changes!
        s_sq = min(ow, oh)
        ox = (ow - s_sq) // 2
        oy = (oh - s_sq) // 2
        crop_s = max(128, int(round(0.50 * s_sq)))
        # Center crop in original rect coordinates (8px aligned)
        cx1 = ((ox + (s_sq - crop_s) // 2) // 8) * 8
        cy1 = ((oy + (s_sq - crop_s) // 2) // 8) * 8
        # Ensure crop lies strictly inside the center square [ox, ox+s_sq] x [oy, oy+s_sq]
        cx1 = max(ox, min(ox + s_sq - crop_s, cx1))
        cy1 = max(oy, min(oy + s_sq - crop_s, cy1))
        crop_rect = [cx1, cy1, cx1 + crop_s, cy1 + crop_s]
        crop_sq = [cx1 - ox, cy1 - oy, cx1 - ox + crop_s, cy1 - oy + crop_s]

        with Image.open(r["native_path"]) as im_raw:
            im_rect = im_raw.convert("RGB")
            im_sq = im_rect.crop((ox, oy, ox + s_sq, oy + s_sq))
        pm_sq = pm_full[oy : oy + s_sq, ox : ox + s_sq]

        v_rect = render_native_forensic_views(
            r["native_path"], r["pm832_lb_path"], crop_rect, ow, oh,
            view1_target_side=int(vcfg["view1_target_side"]), local_size=local_size, view4_target_side=512,
            drop_view3=bool(vcfg["drop_view3"]), override_rgb_pil=im_rect, pm_valid_override=pm_full,
        )
        v_sq = render_native_forensic_views(
            r["native_path"], r["pm832_lb_path"], crop_sq, s_sq, s_sq,
            view1_target_side=int(vcfg["view1_target_side"]), local_size=local_size, view4_target_side=512,
            drop_view3=bool(vcfg["drop_view3"]), override_rgb_pil=im_sq, pm_valid_override=pm_sq,
        )
        cf_z_rect.append(score_views(v_rect))
        cf_z_sq.append(score_views(v_sq))

    del model, base, processor
    gc.collect()
    torch.cuda.empty_cache()

    cf_mean_diff = float(np.mean(np.asarray(cf_z_sq) - np.asarray(cf_z_rect)))
    cf_auc = safe_auc([0] * 50 + [1] * 50, cf_z_rect + cf_z_sq) or 0.5
    cf_pass = (abs(cf_mean_diff) <= 0.25) and (abs(cf_auc - 0.50) <= 0.06)

    # SID-P2 AU area correlation audit (on Orig disagreements & ModA disagreements)
    def compute_sid_p2_corr(suites_dict):
        la, zs = [], []
        for r in suites_dict["eval_sid_p2"]:
            if r["dis"] and not r["gt_fake"]:
                m = sid_man[int(r["idx"])]
                la.append(math.log10(max(1.0, float(int(m["orig_w"]) * int(m["orig_h"])))))
                zs.append(z_v6[f"eval_sid_p2:{r['idx']}_{int(r['rp'])}"])
        return pearson_corr(la, zs)

    corr_au_orig = compute_sid_p2_corr(orig_suites)
    corr_au_moda = compute_sid_p2_corr(moda_suites)
    corr_pass_orig = (corr_au_orig is not None) and (abs(corr_au_orig) <= 0.15)
    corr_pass_moda = (corr_au_moda is not None) and (abs(corr_au_moda) <= 0.15)
    corr_pass = corr_pass_orig and corr_pass_moda

    print(
        f"\n[COUNTERFACTUAL AUDITS] "
        f"SID-P2 corr_au: orig={corr_au_orig} ({'PASS' if corr_pass_orig else 'FAIL'}), "
        f"modA={corr_au_moda} ({'PASS' if corr_pass_moda else 'FAIL'}) (req |corr|<=0.15) | "
        f"SID-P1 50-AU rect->sq: mean(z_sq-z_rect)={cf_mean_diff:+.4f} (req <=0.25), AUC={cf_auc:.4f} (req |AUC-0.5|<=0.06) -> {'PASS' if cf_pass else 'FAIL'}",
        flush=True,
    )

    # 4. Disagreement diagnostics for Arbiter v6.0
    diag = {}
    for label, sn, filt in [
        ("Classic-7 ALL", "eval_classic7", lambda r: True),
        ("Classic-7 rp=1", "eval_classic7", lambda r: r["rp"]),
        ("Classic-7 rp=0", "eval_classic7", lambda r: not r["rp"]),
        ("  DSO", "eval_classic7", lambda r: r["dataset"] == "dso"),
        ("  Korus", "eval_classic7", lambda r: r["dataset"] == "korus"),
        ("  CocoGlide", "eval_classic7", lambda r: r["dataset"] == "cocoglide"),
        ("  Coverage", "eval_classic7", lambda r: r["dataset"] == "coverage"),
        ("  CASIA1", "eval_classic7", lambda r: r["dataset"] == "casia1"),
        ("AutoSplice ALL", "eval_autosplice", lambda r: True),
        ("SID-P1 ALL", "eval_sid_p1", lambda r: True),
        ("SID-P2 ALL", "eval_sid_p2", lambda r: True),
        ("GRIP ALL", "eval_grip", lambda r: True),
    ]:
        sub = [r for r in orig_suites[sn] if r["dis"] and filt(r)]
        y = [int(bool(r["gt_fake"])) for r in sub]
        zs = [z_v6[f"{sn}:{r['idx']}_{int(r['rp'])}"] for r in sub]
        auc = safe_auc(y, zs)
        za = np.asarray(zs) if zs else np.asarray([0.0])
        diag[label.strip()] = {"n": len(sub), "auc": round(auc, 4) if auc is not None else None, "mean": round(float(za.mean()), 3), "std": round(float(za.std()), 3)}
        print(f"  [DisDiag {label:16s}] n={len(sub):4d} AUC={auc if auc else float('nan'):.4f} mean={za.mean():+.2f} std={za.std():.2f}", flush=True)

    # 5. Assemble Full 2x2 Orthogonal Ablation Matrix (frozen 1-sigma CG-BARF, sigma_AS on external AutoSplice ONCE)
    p8_dir = PROBE_ROOT / "p8_v26_color3view_2ep"
    p8_z_map = dict(json.loads((p8_dir / "p8_v26_full5_scorecard.json").read_text())["z_map"])
    p8_z_map.update(json.loads((p8_dir / "p8_bugfix_verify.json").read_text())["new_scores"])
    if (V6_ROOT / "step1_moduleA/moduleA_p8_new_scores.json").is_file():
        p8_z_map.update(json.loads((V6_ROOT / "step1_moduleA/moduleA_p8_new_scores.json").read_text()))

    sig_p8_orig = float(np.std([float(p8_z_map[f"eval_autosplice:{r['idx']}_{int(r['rp'])}"]) for r in orig_suites["eval_autosplice"] if r["dis"]]))
    sig_p8_moda = float(np.std([float(p8_z_map[f"eval_autosplice:{r['idx']}_{int(r['rp'])}"]) for r in moda_suites["eval_autosplice"] if r["dis"]]))
    sig_v6_orig = float(np.std([float(z_v6[f"eval_autosplice:{r['idx']}_{int(r['rp'])}"]) for r in orig_suites["eval_autosplice"] if r["dis"]]))
    sig_v6_moda = float(np.std([float(z_v6[f"eval_autosplice:{r['idx']}_{int(r['rp'])}"]) for r in moda_suites["eval_autosplice"] if r["dis"]]))

    matrix_cfgs = [
        ("0_orig_cbcbc_only",      orig_suites, p8_z_map, sig_p8_orig, False),
        ("1_modA_cbcbc_only",      moda_suites, p8_z_map, sig_p8_moda, False),
        ("2_v51_orig_plus_P8",     orig_suites, p8_z_map, sig_p8_orig, True),
        ("3_modA_plus_P8",         moda_suites, p8_z_map, sig_p8_moda, True),
        ("4_orig_plus_ArbV6",      orig_suites, z_v6,     sig_v6_orig, True),
        ("5_modA_plus_ArbV6",      moda_suites, z_v6,     sig_v6_moda, True),
    ]

    print(f"\n================ [STEP 7: 2x2 ORTHOGONAL ABLATION MATRIX] (NIST16={NIST16_FIXED_ACC*100:.2f}%, min_abs_z=0.03) ================")
    print(f"{'Config':22s} | {'GRIP':>6s} | {'C7':>6s} | {'NC1':>6s} | {'C6_AUC':>6s} | {'FPR':>5s} | {'CG':>6s} | {'KOR':>6s} | {'DSO':>5s} | {'ITW':>6s} | {'AS_ACC/AUC':>13s} | {'P1_ACC/AUC':>13s} | {'P2_ACC/AUC':>13s} | {'Full9':>6s}")
    ablation = {}
    for name, suites_d, smap, sig, active in matrix_cfgs:
        res = {sn: eval_rows_cgbarf(rows, smap, sn, sig, active=active, min_abs_z_sum=0.03) for sn, rows in suites_d.items()}
        f9 = (4148 * res["eval_classic7"]["w_acc"] + 1440 * NIST16_FIXED_ACC + 20000 * res["eval_sid_p1"]["w_acc"]) / 25588.0
        res["full9_p1_est"] = round(f9, 4)
        res["sigma_as"] = round(sig, 5)
        ablation[name] = res
        gr, c7, am, p1, p2 = res["eval_grip"], res["eval_classic7"], res["eval_autosplice"], res["eval_sid_p1"], res["eval_sid_p2"]
        print(
            f"{name:22s} | {gr['w_acc']*100:5.2f}% | {c7['w_acc']*100:5.2f}% | {c7['nc1_acc']*100:5.2f}% | "
            f"{c7['macro_auroc']:6.4f} | {c7['macro_fpr']*100:4.1f}% | "
            f"{c7['per_ds']['cocoglide']['acc']*100:5.2f}% | {c7['per_ds']['korus']['acc']*100:5.2f}% | "
            f"{c7['per_ds']['dso']['acc']*100:4.1f}% | {c7['per_ds']['in_the_wild']['acc']*100:5.2f}% | "
            f"{am['w_acc']*100:5.2f}%/{am['macro_auroc']:.4f} | "
            f"{p1['w_acc']*100:5.2f}%/{p1['macro_auroc']:.4f} | "
            f"{p2['w_acc']*100:5.2f}%/{p2['macro_auroc']:.4f} | {f9*100:5.2f}%",
            flush=True,
        )

    # 6. Check Win-Line vs v5.1 (decouple orig vs modA corr checks; restrict championship competition to Gate-1-eligible configs)
    def check_winline(cname: str, res: Dict[str, Any], cf_ok: bool) -> Dict[str, Any]:
        c7 = res["eval_classic7"]
        p1 = res["eval_sid_p1"]
        am = res["eval_autosplice"]
        f9 = res["full9_p1_est"]
        checks = {
            "c7_ge_87.40_or_f9_ge_85.40": (c7["w_acc"] >= 0.8740 - 1e-9) or (f9 >= 0.8540 - 1e-9),
            "dso_ge_94.5": c7["per_ds"]["dso"]["acc"] >= 0.9450 - 1e-9,
            "korus_ge_71.5": c7["per_ds"]["korus"]["acc"] >= 0.7150 - 1e-9,
            "cocoglide_ge_78.1": c7["per_ds"]["cocoglide"]["acc"] >= 0.7810 - 1e-9,
            "sid_p1_ge_86.0": p1["w_acc"] >= 0.8600 - 1e-9,
            "autosplice_ge_83.3": am["w_acc"] >= 0.8330 - 1e-9,
            "c6_auc_ge_0.9145": c7["macro_auroc"] >= 0.9145 - 1e-9,
            "c6_fpr_le_12.5": c7["macro_fpr"] <= 0.1250 + 1e-9,
            "counterfactuals_pass": bool(cf_ok),
        }
        return {"all_pass": all(checks.values()), "checks": checks, "c7": c7["w_acc"], "full9": f9}

    win_checks = {
        "3_modA_plus_P8": check_winline("3_modA_plus_P8", ablation["3_modA_plus_P8"], cf_ok=True),
        "4_orig_plus_ArbV6": check_winline("4_orig_plus_ArbV6", ablation["4_orig_plus_ArbV6"], cf_ok=(cf_pass and corr_pass_orig)),
        "5_modA_plus_ArbV6": check_winline("5_modA_plus_ArbV6", ablation["5_modA_plus_ArbV6"], cf_ok=(cf_pass and corr_pass_moda)),
    }
    eligible_keys = ["3_modA_plus_P8", "4_orig_plus_ArbV6", "5_modA_plus_ArbV6"] if args.module_a_on else ["4_orig_plus_ArbV6"]
    passing = [k for k in eligible_keys if win_checks[k]["all_pass"]]
    if passing:
        best_cand = max(passing, key=lambda k: (win_checks[k]["full9"], win_checks[k]["c7"]))
        verdict = f"NEW_CHAMPION:{best_cand}"
    else:
        best_cand = "2_v51_orig_plus_P8"
        verdict = "KEEP_V51_BASELINE"

    print(f"\n[STEP 7 VERDICT] {verdict}", flush=True)
    for k, v in win_checks.items():
        failed = [ck for ck, ok in v["checks"].items() if not ok]
        print(f"  {k:22s}: {'PASS' if v['all_pass'] else 'FAIL'} (C7={v['c7']*100:.2f}%, F9={v['full9']*100:.2f}%, failed={failed})", flush=True)

    save_json(out_dir / "step7_final_ablation_report.json", {
        "wall_sec": round(time.time() - t0, 1),
        "variant": args.variant,
        "ckpt": args.ckpt,
        "verdict": verdict,
        "best_candidate": best_cand,
        "win_checks": win_checks,
        "bs1_repeat_max_dz": round(max(det_diffs), 6),
        "counterfactuals": {
            "sid_p2_corr_au_orig": corr_au_orig,
            "sid_p2_corr_au_moda": corr_au_moda,
            "sid_p2_corr_pass": bool(corr_pass),
            "sid_p1_50au_rect_to_sq_mean_diff": round(cf_mean_diff, 5),
            "sid_p1_50au_rect_to_sq_auc": round(cf_auc, 5),
            "sid_p1_cf_pass": bool(cf_pass),
        },
        "diagnostics_orig_dis": diag,
        "ablation_matrix": ablation,
        "z_v6_map": z_v6,
    })
    print(f"[SAVED] {out_dir / 'step7_final_ablation_report.json'} in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()

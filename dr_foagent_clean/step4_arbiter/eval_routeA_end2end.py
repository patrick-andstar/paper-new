#!/usr/bin/env python3
"""Route A End-to-End Evaluation: Locked md_step200 + Frozen MMFv1 + CB-CBC + 4C-v2 Arbiter.

Evaluates the full 2x2 ablation matrix on:
  1. Independent OOD AutoSplice LOSO (1,710 images) -> executes >= +0.5% causal stop-loss check
  2. Classic-7 (4,148 images, per-dataset incl. all-fake In-the-Wild)
  3. SID-500 Protocol 1 (Official HF 832x: AU=JPG95, TP=PNG) + native MMFv1
  4. SID-500 Protocol 2 (Symmetric 832 PNG: AU=PNG, TP=PNG) + native MMFv1
  + Exact weighted Full-9 estimate vs ForgeryVCR Table 1 (82.32%).

Strictly NEVER touches the 20,640 untouched blind test samples!
Uses live fp32 PEFT adapter under bf16 autocast to match train-time LOSO eval bit-for-bit.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
from tqdm import tqdm

os.environ["MAX_PIXELS"] = "1003520"

CLEAN_ROOT = Path("/root/autodl-tmp/dr_foagent_clean")
sys.path.insert(0, str(CLEAN_ROOT / "common"))
sys.path.insert(0, str(CLEAN_ROOT / "step2_synergy_audit"))
sys.path.insert(0, str(CLEAN_ROOT / "step4_arbiter"))

from eval_unsupervised_calibration import estimate_b_cb_cbc  # noqa: E402
from metrics_and_io import (  # noqa: E402
    CLASSIC6_BAL,
    CLASSIC7,
    NON_CASIA1_6,
    aggregate_suite,
    compute_image_metrics,
    save_json,
    sigmoid,
)
from run_arbiter_vlm import (  # noqa: E402
    ARBITER_SYSTEM_PROMPT,
    build_pure_visual_3view_prompt,
    compute_crop_and_delta_mode,
    render_3views,
)

STD_RGB_C7 = 4.1551
STD_PHYS_C7 = 2.8391


def build_prompt_text(processor: Any) -> str:
    msgs = [
        {"role": "system", "content": ARBITER_SYSTEM_PROMPT},
        {
            "role": "user",
            "content": [
                {"type": "image"},
                {"type": "image"},
                {"type": "image"},
                {"type": "text", "text": build_pure_visual_3view_prompt()},
            ],
        },
    ]
    return processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True) + "<answer>"


def load_live_arbiter(model_path: str, adapter_path: str):
    from peft import PeftModel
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

    fake_id = processor.tokenizer.encode("fake", add_special_tokens=False)[0]
    real_id = processor.tokenizer.encode("real", add_special_tokens=False)[0]
    prompt_text = build_prompt_text(processor)

    base = AutoVLMModel.from_pretrained(
        model_path,
        torch_dtype=torch.bfloat16,
        attn_implementation="sdpa",
        device_map="cuda",
        trust_remote_code=True,
    )
    model = PeftModel.from_pretrained(base, adapter_path) if adapter_path else base
    model.eval()
    return model, processor, prompt_text, fake_id, real_id


def score_items_arbiter(
    model: Any,
    processor: Any,
    prompt_text: str,
    fake_id: int,
    real_id: int,
    items: List[Dict[str, Any]],
    canvas_size: int = 832,
    batch_size: int = 4,
    desc: str = "Arbiter",
) -> Dict[str, float]:
    """Score unique (key -> z_arb) once with live fp32 PEFT under bf16 autocast."""
    z_map: Dict[str, float] = {}
    if not items:
        return z_map

    # Quick bs vs bs=1 parity check on first 4 items
    if batch_size > 1 and len(items) >= 4:
        sub = items[:4]
        with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            imgs4 = []
            for it in sub:
                imgs4.extend(render_3views(it["native_path"], it["pm832_lb_path"], it["crop_xyxy"], canvas_size=canvas_size))
            in4 = processor(text=[prompt_text] * 4, images=imgs4, padding=True, return_tensors="pt").to(model.device)
            l4 = model(**in4, use_cache=False, logits_to_keep=1).logits[:, -1, :].float()
            z4 = (l4[:, fake_id] - l4[:, real_id]).cpu().tolist()
            z1 = []
            for it in sub:
                imgs1 = list(render_3views(it["native_path"], it["pm832_lb_path"], it["crop_xyxy"], canvas_size=canvas_size))
                in1 = processor(text=[prompt_text], images=imgs1, padding=True, return_tensors="pt").to(model.device)
                l1 = model(**in1, use_cache=False, logits_to_keep=1).logits[:, -1, :].float()
                z1.append(float((l1[0, fake_id] - l1[0, real_id]).item()))
        max_diff = max(abs(a - b) for a, b in zip(z4, z1))
        if max_diff >= 0.25:
            print(f"  [PARITY WARN] {desc} bs={batch_size} vs bs=1 max|dz|={max_diff:.4f}, falling back to bs=1", flush=True)
            batch_size = 1

    with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
        for st in tqdm(range(0, len(items), batch_size), desc=desc):
            batch = items[st : st + batch_size]
            images = []
            for it in batch:
                images.extend(render_3views(it["native_path"], it["pm832_lb_path"], it["crop_xyxy"], canvas_size=canvas_size))
            inp = processor(text=[prompt_text] * len(batch), images=images, padding=True, return_tensors="pt").to(model.device, non_blocking=True)
            last = model(**inp, use_cache=False, logits_to_keep=1).logits[:, -1, :].float()
            zs = (last[:, fake_id] - last[:, real_id]).cpu().tolist()
            for it, z in zip(batch, zs):
                z_map[it["key"]] = float(z)
    return z_map


def prepare_suite_rows(
    suite_name: str,
    manifest: List[Dict[str, Any]],
    rgb_by: Dict[int, Dict[str, Any]],
    phys_by: Dict[int, Dict[str, Any]],
) -> List[Dict[str, Any]]:
    rows = []
    for m in manifest:
        idx = int(m["idx"])
        rr = rgb_by[idx]
        pr = phys_by[idx]
        rows.append(
            {
                "idx": idx,
                "dataset": m["dataset"],
                "gt_fake": bool(m["gt_fake"]),
                "native_path": m["native_path"],
                "orig_w": int(m["orig_w"]),
                "orig_h": int(m["orig_h"]),
                "pm832_lb_path": pr["pm832_lb_path"],
                "z_rgb": float(rr["z_rgb_exact"]),
                "z_phys": float(pr["z_mmf_v1"]),
                "rgb_rec": rr,
                "phys_rec": pr,
            }
        )
    return rows


def evaluate_suite_modes(
    suite_name: str,
    rows: List[Dict[str, Any]],
    ds_order: List[str],
    model: Any,
    processor: Any,
    prompt_text: str,
    fake_id: int,
    real_id: int,
    gammas: List[float],
    d_min: float = 2.0,
    use_bayes: bool = False,
    batch_size: int = 4,
    cache_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    # Compute per-dataset CB-CBC shift (zero-label)
    b_by_ds: Dict[str, float] = {}
    b_mode_by_ds: Dict[str, str] = {}
    for ds in ds_order:
        sub = [r for r in rows if r["dataset"] == ds]
        if not sub:
            continue
        zr = np.asarray([r["z_rgb"] for r in sub], dtype=np.float64)
        zp = np.asarray([r["z_phys"] for r in sub], dtype=np.float64)
        b_hat, info = estimate_b_cb_cbc(zr, zp, d_min=d_min, use_bayes=use_bayes)
        b_by_ds[ds] = float(b_hat)
        b_mode_by_ds[ds] = str(info.get("mode", ""))

    # Collect union of all disagreement items across Static (b=0) and CB-CBC (b=b_hat), keyed by (idx, rp_cal)
    # Note: crop_xyxy depends on whether calibrated RGB predicts fake (rgb_box) or real (phys_peak)!
    arb_items_by_key: Dict[str, Dict[str, Any]] = {}
    for r in rows:
        for tag, b_val in (("static", 0.0), ("cbcbc", b_by_ds[r["dataset"]])):
            zc = r["z_rgb"] - b_val
            rp = zc > 0.0
            pp = r["z_phys"] > 0.0
            if rp != pp:
                key = f"{r['idx']}_{int(rp)}"
                if key not in arb_items_by_key:
                    crop_xyxy, crop_src, _ = compute_crop_and_delta_mode(rp, r["rgb_rec"], r["phys_rec"], r["orig_w"], r["orig_h"])
                    arb_items_by_key[key] = {
                        "key": key,
                        "idx": r["idx"],
                        "dataset": r["dataset"],
                        "native_path": r["native_path"],
                        "pm832_lb_path": r["pm832_lb_path"],
                        "crop_xyxy": crop_xyxy,
                        "crop_source": crop_src,
                    }

    cache_p = (cache_dir / f"{suite_name}_z_arb_cache.json") if cache_dir is not None else None
    if cache_p is not None and cache_p.is_file():
        z_arb_map = json.loads(cache_p.read_text(encoding="utf-8"))
        missing_items = [it for k, it in arb_items_by_key.items() if k not in z_arb_map]
    else:
        z_arb_map = {}
        missing_items = list(arb_items_by_key.values())

    if missing_items:
        print(f"[{suite_name}] Scoring {len(missing_items)}/{len(arb_items_by_key)} unique disagreement views across Static U CB-CBC...", flush=True)
        new_z = score_items_arbiter(
            model, processor, prompt_text, fake_id, real_id, missing_items, batch_size=batch_size, desc=suite_name
        )
        z_arb_map.update(new_z)
        if cache_p is not None:
            cache_p.parent.mkdir(parents=True, exist_ok=True)
            save_json(cache_p, z_arb_map)
    else:
        print(f"[{suite_name}] Reused all {len(arb_items_by_key)} cached z_arb scores from {cache_p}", flush=True)

    out_modes: Dict[str, Any] = {}
    for cal_name, use_cal in (("static", False), ("cbcbc", True)):
        # Compute base aligned + arbiter fusion for each gamma
        per_g: Dict[str, Any] = {}
        for g_val in [0.0] + gammas:
            g_tag = "aligned_only" if g_val == 0.0 else f"arb_g{g_val}"
            per_ds_m: Dict[str, Dict[str, Any]] = {}
            w2r_tot = r2w_tot = n_dis_tot = q4_fn_tot = q4_fp_tot = 0
            wrong_gts, wrong_zs = [], []
            follow_rgb = 0

            for ds in ds_order:
                sub = [r for r in rows if r["dataset"] == ds]
                if not sub:
                    continue
                b_val = b_by_ds[ds] if use_cal else 0.0
                gts, probs, preds = [], [], []
                for r in sub:
                    zc = r["z_rgb"] - b_val
                    zp = r["z_phys"]
                    rp = zc > 0.0
                    pp = zp > 0.0
                    a = zc / STD_RGB_C7
                    b = zp / STD_PHYS_C7
                    z_sum = a + b
                    aligned_pred = z_sum > 0.0
                    gt = r["gt_fake"]

                    if rp == pp:
                        if gt and (not rp):
                            q4_fn_tot += 1
                        if (not gt) and rp:
                            q4_fp_tot += 1
                        # [P0-EVAL-1 FIX] Unified logit-scale probability sigmoid(z_sum) across agreement & disagreement
                        score = sigmoid(z_sum)
                        pred = aligned_pred
                    else:
                        n_dis_tot += 1
                        za = z_arb_map[f"{r['idx']}_{int(rp)}"]
                        if g_val == 0.0:
                            score = sigmoid(z_sum)
                            pred = aligned_pred
                        else:
                            zf = z_sum + g_val * za
                            score = sigmoid(zf)
                            pred = zf > 0.0
                            if aligned_pred != gt and pred == gt:
                                w2r_tot += 1
                            elif aligned_pred == gt and pred != gt:
                                r2w_tot += 1
                        if (za > 0.0) == rp:
                            follow_rgb += 1
                        if aligned_pred != gt:
                            wrong_gts.append(gt)
                            wrong_zs.append(za)
                    gts.append(gt)
                    probs.append(float(score))
                    preds.append(bool(pred))
                per_ds_m[ds] = compute_image_metrics(gts, probs=probs, preds=preds)

            all_agg = aggregate_suite(per_ds_m, ds_order)
            entry: Dict[str, Any] = {
                "w_acc": all_agg.get("W_ACC"),
                "macro_fpr": all_agg.get("Macro_FPR"),
                "macro_auroc": all_agg.get("Macro_AUROC"),
                "n_dis": int(n_dis_tot),
                "q4_fn": int(q4_fn_tot),
                "q4_fp": int(q4_fp_tot),
                "w2r": int(w2r_tot),
                "r2w": int(r2w_tot),
                "net_flips": int(w2r_tot - r2w_tot),
                "follow_rgb_rate": round(follow_rgb / max(1, n_dis_tot), 4),
                "per_dataset": per_ds_m,
            }
            if wrong_gts and len(set(wrong_gts)) == 2:
                wm = compute_image_metrics(wrong_gts, probs=[sigmoid(z) for z in wrong_zs], preds=[z > 0 for z in wrong_zs])
                entry["aligned_wrong_n"] = len(wrong_gts)
                entry["aligned_wrong_auroc"] = wm["AUROC"]
                entry["aligned_wrong_acc"] = wm["ACC"]
            if suite_name == "classic7":
                entry["nc1_w_acc"] = aggregate_suite(per_ds_m, NON_CASIA1_6).get("W_ACC")
                c6 = aggregate_suite(per_ds_m, CLASSIC6_BAL)
                entry["c6_macro_fpr"] = c6.get("Macro_FPR")
                entry["c6_macro_auroc"] = c6.get("Macro_AUROC")
            per_g[g_tag] = entry
        out_modes[cal_name] = per_g

    return {"cb_cbc_shifts": b_by_ds, "cb_cbc_modes": b_mode_by_ds, "results": out_modes}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-path", default=str(CLEAN_ROOT / "models" / "Qwen3-VL-4B-Instruct"))
    ap.add_argument("--adapter-dir", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--out-json", required=True)
    ap.add_argument("--gammas", default="0.3,0.5")
    ap.add_argument("--d-min", type=float, default=2.0)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--cache-only", action="store_true", help="Recompute metrics purely from cached z_arb JSONs without loading GPU model")
    args = ap.parse_args()

    gammas = [float(x) for x in args.gammas.split(",") if x.strip()]
    t0 = time.time()
    if args.cache_only:
        model = processor = prompt_text = fake_id = real_id = None
    else:
        model, processor, prompt_text, fake_id, real_id = load_live_arbiter(args.model_path, args.adapter_dir)

    report: Dict[str, Any] = {
        "tag": args.tag,
        "adapter_dir": args.adapter_dir,
        "d_min": args.d_min,
        "std_rgb_c7": STD_RGB_C7,
        "std_phys_c7": STD_PHYS_C7,
        "suites": {},
    }

    cache_dir = Path(args.out_json).parent / f"{args.tag}_score_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)

    # 1. Independent OOD AutoSplice LOSO (1,710)
    pool_dir = CLEAN_ROOT / "step4_arbiter/l2_v2_clean_pool_v3"
    as_man = [r for r in json.loads((pool_dir / "l2_v2_pool_manifest.json").read_text()) if r["dataset"] == "autosplice"]
    as_rgb = {int(r["idx"]): r for r in json.loads((pool_dir / "rgb_cache_md200/l2v2_v3_pool_merged.json").read_text())}
    as_phys = {int(r["idx"]): r for r in json.loads((pool_dir / "phys_cache/frozen_mmfusion_v1_l2v2_v3_full.json").read_text())}
    as_rows = prepare_suite_rows("autosplice", as_man, as_rgb, as_phys)
    report["suites"]["autosplice_loso"] = evaluate_suite_modes(
        "autosplice_loso", as_rows, ["autosplice"], model, processor, prompt_text, fake_id, real_id, gammas, d_min=args.d_min, batch_size=args.batch_size, cache_dir=cache_dir
    )

    # 2. Classic-7 (4,148) — use Step 3B-1 phys cache containing pm832_lb_path & peak_roi_xyxy!
    c7_man = json.loads((CLEAN_ROOT / "step0_anchors/classic7_manifest.json").read_text())
    c7_rgb = {int(r["idx"]): r for r in json.loads((CLEAN_ROOT / "step1_agent_rgb/eval_runs/md_step200/classic7_merged.json").read_text())}
    c7_phys = {int(r["idx"]): r for r in json.loads((CLEAN_ROOT / "step3_phase2_cache/classic7_phys/frozen_mmfusion_v1_classic7.json").read_text())}
    c7_rows = prepare_suite_rows("classic7", c7_man, c7_rgb, c7_phys)
    report["suites"]["classic7"] = evaluate_suite_modes(
        "classic7", c7_rows, CLASSIC7, model, processor, prompt_text, fake_id, real_id, gammas, d_min=args.d_min, batch_size=args.batch_size, cache_dir=cache_dir
    )

    # 3. SID-500 Protocol 1 (Official HF 832x) & Protocol 2 (Symmetric 832 PNG) + Native MMFv1
    sid_dir = CLEAN_ROOT / "step3_phase2_cache/native_sidset_s500_probe"
    sid_man = json.loads((sid_dir / "native_sidset_s500_png832_manifest.json").read_text())
    sid_phys = {int(r["idx"]): r for r in json.loads((sid_dir / "frozen_mmfusion_v1_native_sidset_s500.json").read_text())}
    sid_p1_rgb = {int(r["idx"]): r for r in json.loads((sid_dir / "md200_rgb_mapped.json").read_text())}
    # Protocol 2 inherits boxes from p1_rgb (identical native image) while replacing z_rgb_exact with symmetric PNG exact logit
    sid_p2_raw = {int(r["idx"]): r for r in json.loads((sid_dir / "md_step200_native_png832_exact.json").read_text())}
    sid_p2_rgb = {}
    for k, rec in sid_p2_raw.items():
        merged_r = dict(sid_p1_rgb[k])
        merged_r["z_rgb_exact"] = float(rec["z_rgb_exact"])
        merged_r["pred_fake"] = bool(float(rec["z_rgb_exact"]) > 0.0)
        if not merged_r["pred_fake"]:
            merged_r["pred_boxes"] = []
            merged_r["has_valid_box"] = False
        sid_p2_rgb[k] = merged_r

    ds_sid = list(dict.fromkeys(r["dataset"] for r in sid_man))
    p1_rows = prepare_suite_rows("sid500_p1", sid_man, sid_p1_rgb, sid_phys)
    p2_rows = prepare_suite_rows("sid500_p2", sid_man, sid_p2_rgb, sid_phys)
    report["suites"]["sid500_p1_hf"] = evaluate_suite_modes(
        "sid500_p1_hf", p1_rows, ds_sid, model, processor, prompt_text, fake_id, real_id, gammas, d_min=args.d_min, batch_size=args.batch_size, cache_dir=cache_dir
    )
    report["suites"]["sid500_p2_png"] = evaluate_suite_modes(
        "sid500_p2_png", p2_rows, ds_sid, model, processor, prompt_text, fake_id, real_id, gammas, d_min=args.d_min, batch_size=args.batch_size, cache_dir=cache_dir
    )

    # 4. Exact Full-9 weighted estimates (NIST16=0.6833 static / 0.6933 cbcbc dual-ref on nist16_s300) + Causal Stop-Loss Verdict
    # [P1-4 FIX] Select best gamma on held-out AutoSplice LOSO by maximizing unified-logit AUROC subject to dACC >= +0.005 & follow_RGB <= 0.75
    as_st = report["suites"]["autosplice_loso"]["results"]["static"]
    as_base_acc = as_st["aligned_only"]["w_acc"]
    as_base_auc = as_st["aligned_only"]["macro_auroc"]
    eligible_g = [
        g for g in gammas
        if (as_st[f"arb_g{g}"]["w_acc"] - as_base_acc >= 0.005)
        and (as_st[f"arb_g{g}"]["follow_rgb_rate"] <= 0.75)
    ]
    if eligible_g:
        best_g_loso = max(eligible_g, key=lambda g: (as_st[f"arb_g{g}"]["macro_auroc"], as_st[f"arb_g{g}"]["w_acc"]))
    else:
        best_g_loso = max(gammas, key=lambda g: (as_st[f"arb_g{g}"]["macro_auroc"], as_st[f"arb_g{g}"]["w_acc"]))
    as_best_acc = as_st[f"arb_g{best_g_loso}"]["w_acc"]
    as_best_auc = as_st[f"arb_g{best_g_loso}"]["macro_auroc"]
    loso_delta = as_best_acc - as_base_acc
    adopt_arbiter = bool(loso_delta >= 0.005 and as_st[f"arb_g{best_g_loso}"]["follow_rgb_rate"] <= 0.75)

    full9_table = {}
    for cal_name, nist_acc in (("static", 0.6833), ("cbcbc", 0.6933)):
        for g_tag in ["aligned_only"] + [f"arb_g{g}" for g in gammas]:
            c7_acc = report["suites"]["classic7"]["results"][cal_name][g_tag]["w_acc"]
            s1_acc = report["suites"]["sid500_p1_hf"]["results"][cal_name][g_tag]["w_acc"]
            s2_acc = report["suites"]["sid500_p2_png"]["results"][cal_name][g_tag]["w_acc"]
            full9_table[f"{cal_name}_{g_tag}"] = {
                "c7_w_acc": round(c7_acc, 4),
                "c6_macro_fpr": round(report["suites"]["classic7"]["results"][cal_name][g_tag]["c6_macro_fpr"], 4),
                "c6_macro_auroc": round(report["suites"]["classic7"]["results"][cal_name][g_tag]["c6_macro_auroc"], 4),
                "sid_p1_acc": round(s1_acc, 4),
                "sid_p1_auroc": round(report["suites"]["sid500_p1_hf"]["results"][cal_name][g_tag]["macro_auroc"], 4),
                "sid_p1_q4_fn": report["suites"]["sid500_p1_hf"]["results"][cal_name][g_tag]["q4_fn"],
                "sid_p2_acc": round(s2_acc, 4),
                "sid_p2_auroc": round(report["suites"]["sid500_p2_png"]["results"][cal_name][g_tag]["macro_auroc"], 4),
                "autosplice_acc": round(report["suites"]["autosplice_loso"]["results"][cal_name][g_tag]["w_acc"], 4),
                "autosplice_auroc": round(report["suites"]["autosplice_loso"]["results"][cal_name][g_tag]["macro_auroc"], 4),
                "full9_p1_est": round((4148 * c7_acc + 1440 * nist_acc + 20000 * s1_acc) / 25588.0, 4),
                "full9_p2_est": round((4148 * c7_acc + 1440 * nist_acc + 20000 * s2_acc) / 25588.0, 4),
            }

    report["causal_stop_loss"] = {
        "selection_rule": "max_autosplice_loso_auroc_subject_to_dacc_ge_0.005_and_follow_rgb_le_0.75",
        "autosplice_static_base_acc": round(as_base_acc, 4),
        "autosplice_static_base_auroc": round(as_base_auc, 4),
        "best_gamma": best_g_loso,
        "autosplice_static_arb_acc": round(as_best_acc, 4),
        "autosplice_static_arb_auroc": round(as_best_auc, 4),
        "delta_acc": round(loso_delta, 4),
        "delta_auroc": round(as_best_auc - as_base_auc, 4),
        "threshold_required": 0.005,
        "follow_rgb_rate": as_st[f"arb_g{best_g_loso}"]["follow_rgb_rate"],
        "adopt_4c_v2": adopt_arbiter,
    }
    report["full9_summary"] = full9_table
    report["wall_sec"] = round(time.time() - t0, 1)

    save_json(Path(args.out_json), report)
    print("\n================ ROUTE A END-TO-END SUMMARY ================", flush=True)
    print(json.dumps({"causal_stop_loss": report["causal_stop_loss"], "full9_summary": full9_table}, indent=2), flush=True)


if __name__ == "__main__":
    main()

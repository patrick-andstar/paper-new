#!/usr/bin/env python3
"""Step 4C-v3 Step 3: End-to-End 2x2 Dev Evaluation + 7-Hard-Gate Scorecard + Gray-Bar Shortcut Audit.

Evaluates frozen Agent-Arbiter v3 (`V3-Primary` or `V3-Abl-TrustRoute`) at exact bs=1,
512/832/832/512 Forensic-Align 4-View, live fp32 PeftModel + verify_head.pt, ZERO secondary z_arb debiasing
(`b_arb = 0`), unified sigmoid(z_final) AUROC across:
  1. Independent OOD AutoSplice LOSO (1,710)
  2. Independent LOSO-Trad-Human (GRIP CMFD + cross-camera Splice)
  3. Classic-7 (4,148, with Step 0 CB-CBC patched boxes)
  4. SID-500 Protocol 1 (Official HF 832x) + native MMFv1
  5. SID-500 Protocol 2 (Symmetric 832 PNG) + native MMFv1 + |corr(z_arb, log_area | AU)| audit

STRICTLY NEVER touches the 20,640 untouched blind test samples!
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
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
from render_forensic_4view import compute_v3_crop_box, render_forensic_4view  # noqa: E402
from train_arbiter_v3 import build_4view_prompt_str, fuse_logit_scalar  # noqa: E402

STD_RGB_C7 = 4.1551
STD_PHYS_C7 = 2.8391


def pearson_corr(x: List[float], y: List[float]) -> Optional[float]:
    if len(x) < 3:
        return None
    xa = np.asarray(x, dtype=np.float64)
    ya = np.asarray(y, dtype=np.float64)
    if float(np.std(xa)) < 1e-12 or float(np.std(ya)) < 1e-12:
        return None
    return round(float(np.corrcoef(xa, ya)[0, 1]), 4)


def load_v3_arbiter(model_path: str, ckpt_dir: str):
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

    prompt_rp1 = build_4view_prompt_str(processor, True)
    prompt_rp0 = build_4view_prompt_str(processor, False)

    base = AutoVLMModel.from_pretrained(
        model_path,
        torch_dtype=torch.bfloat16,
        attn_implementation="sdpa",
        device_map="cuda",
        trust_remote_code=True,
    )
    model = PeftModel.from_pretrained(base, ckpt_dir)
    # Ensure LoRA & modules_to_save stay fp32 matching train-time precision
    for name, p in model.named_parameters():
        if "lora_" in name or "modules_to_save" in name:
            p.data = p.data.float()
    model.eval()

    vh_ckpt = torch.load(Path(ckpt_dir) / "verify_head.pt", map_location="cuda")
    h_dim = int(vh_ckpt["weight"].shape[1])
    v_head = nn.Linear(h_dim, 1, bias=True).to("cuda", dtype=torch.float32)
    with torch.no_grad():
        v_head.weight.copy_(vh_ckpt["weight"].to("cuda", dtype=torch.float32))
        v_head.bias.copy_(vh_ckpt["bias"].to("cuda", dtype=torch.float32))
    v_head.eval()
    return model, v_head, processor, prompt_rp1, prompt_rp0


def score_items_v3(
    model: Any,
    v_head: nn.Linear,
    processor: Any,
    prompt_rp1: str,
    prompt_rp0: str,
    items: List[Dict[str, Any]],
    global_size: int = 512,
    local_size: int = 832,
    desc: str = "V3",
) -> Dict[str, float]:
    """Exact bs=1 scoring on unique (idx, rp) disagreement views."""
    z_map: Dict[str, float] = {}
    if not items:
        return z_map
    with torch.inference_mode():
        for it in tqdm(items, desc=f"{desc} (bs=1)"):
            imgs = list(
                render_forensic_4view(
                    it["native_path"],
                    it["pm832_lb_path"],
                    it["crop_xyxy"],
                    global_size=global_size,
                    local_size=local_size,
                )
            )
            ptxt = prompt_rp1 if bool(it["rgb_pred"]) else prompt_rp0
            inp = processor(text=[ptxt], images=[imgs], padding=True, return_tensors="pt").to(
                model.device, non_blocking=True
            )
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                base_inner = model.base_model.model.model
                out = base_inner(**inp, use_cache=False)
                h_last = out.last_hidden_state[:, -1, :].float()
            zv = float(v_head(h_last).squeeze().item())
            z_map[it["key"]] = zv
    return z_map


def prepare_suite_rows(
    manifest: List[Dict[str, Any]],
    rgb_by: Dict[int, Dict[str, Any]],
    phys_by: Dict[int, Dict[str, Any]],
    patched_by: Optional[Dict[str, Any]] = None,
) -> List[Dict[str, Any]]:
    patched = patched_by or {}
    rows = []
    for m in manifest:
        idx = int(m["idx"])
        rr = rgb_by[idx]
        pr = phys_by[idx]
        p_rec = patched.get(str(idx), {})
        p_boxes = p_rec.get("pred_boxes") if p_rec.get("has_valid_nonfull_box") else None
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
                "patched_boxes": p_boxes,
            }
        )
    return rows


def evaluate_suite_v3(
    suite_name: str,
    rows: List[Dict[str, Any]],
    ds_order: List[str],
    model: Any,
    v_head: Any,
    processor: Any,
    prompt_rp1: str,
    prompt_rp0: str,
    fusion_mode: str,
    presets: List[Tuple[str, float, float, float]],
    t_tanh: float = 2.5,
    d_min: float = 2.0,
    global_size: int = 512,
    local_size: int = 832,
    cache_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    b_by_ds: Dict[str, float] = {}
    b_mode_by_ds: Dict[str, str] = {}
    for ds in ds_order:
        sub = [r for r in rows if r["dataset"] == ds]
        if not sub:
            continue
        zr = np.asarray([r["z_rgb"] for r in sub], dtype=np.float64)
        zp = np.asarray([r["z_phys"] for r in sub], dtype=np.float64)
        b_hat, info = estimate_b_cb_cbc(zr, zp, d_min=d_min, use_bayes=False)
        b_by_ds[ds] = float(b_hat)
        b_mode_by_ds[ds] = str(info.get("mode", ""))

    # Collect union of disagreements across Static and CB-CBC
    arb_items_by_key: Dict[str, Dict[str, Any]] = {}
    for r in rows:
        for b_val in (0.0, b_by_ds[r["dataset"]]):
            rp = (r["z_rgb"] - b_val) > 0.0
            pp = r["z_phys"] > 0.0
            if rp != pp:
                key = f"{r['idx']}_{int(rp)}"
                if key not in arb_items_by_key:
                    crop_xyxy, crop_src = compute_v3_crop_box(
                        rp, r["rgb_rec"], r["phys_rec"], r["orig_w"], r["orig_h"],
                        patched_boxes=r["patched_boxes"], local_size=local_size,
                    )
                    arb_items_by_key[key] = {
                        "key": key,
                        "idx": r["idx"],
                        "dataset": r["dataset"],
                        "rgb_pred": rp,
                        "native_path": r["native_path"],
                        "pm832_lb_path": r["pm832_lb_path"],
                        "crop_xyxy": crop_xyxy,
                        "crop_source": crop_src,
                    }

    cache_p = (cache_dir / f"{suite_name}_z_v3_cache.json") if cache_dir is not None else None
    if cache_p is not None and cache_p.is_file():
        z_map = json.loads(cache_p.read_text(encoding="utf-8"))
        missing = [it for k, it in arb_items_by_key.items() if k not in z_map]
    else:
        z_map = {}
        missing = list(arb_items_by_key.values())

    if missing:
        print(f"[{suite_name}] Scoring {len(missing)}/{len(arb_items_by_key)} unique 4-View disagreements...", flush=True)
        z_map.update(
            score_items_v3(
                model, v_head, processor, prompt_rp1, prompt_rp0, missing, global_size, local_size, desc=suite_name
            )
        )
        if cache_p is not None:
            cache_p.parent.mkdir(parents=True, exist_ok=True)
            save_json(cache_p, z_map)
    else:
        print(f"[{suite_name}] Reused all {len(arb_items_by_key)} cached V3 scores from {cache_p}", flush=True)

    out_modes: Dict[str, Any] = {}
    for cal_name, use_cal in (("static", False), ("cbcbc", True)):
        per_p: Dict[str, Any] = {}
        for pname, pg, pk, prt in [("aligned_only", 0.0, 0.0, 0.0)] + presets:
            per_ds_m: Dict[str, Dict[str, Any]] = {}
            w2r = r2w = n_dis = q4_fn = q4_fp = 0
            rp1_w2r = rp1_r2w = rp0_w2r = rp0_r2w = 0
            rp1_gts, rp1_zs, rp0_gts, rp0_zs = [], [], [], []
            all_dis_gts, all_dis_zs = [], []
            wr_gts, wr_zs = [], []
            au_log_areas, au_zs, all_log_areas, all_zs = [], [], [], []
            trad6_log_areas, trad6_zs = [], []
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
                            q4_fn += 1
                        if (not gt) and rp:
                            q4_fp += 1
                        score = sigmoid(z_sum)
                        pred = aligned_pred
                    else:
                        n_dis += 1
                        zv = z_map[f"{r['idx']}_{int(rp)}"]
                        all_dis_gts.append(gt)
                        all_dis_zs.append(zv)
                        la = math.log10(max(1.0, float(r["orig_w"] * r["orig_h"])))
                        all_log_areas.append(la)
                        all_zs.append(zv)
                        if not gt:
                            au_log_areas.append(la)
                            au_zs.append(zv)
                        if suite_name == "classic7" and ds != "cocoglide":
                            trad6_log_areas.append(la)
                            trad6_zs.append(zv)
                        if rp:
                            rp1_gts.append(gt)
                            rp1_zs.append(zv)
                        else:
                            rp0_gts.append(gt)
                            rp0_zs.append(zv)
                        if aligned_pred != gt:
                            wr_gts.append(gt)
                            wr_zs.append(zv)
                        if (zv > 0.0) == rp:
                            follow_rgb += 1

                        if pname == "aligned_only":
                            score = sigmoid(z_sum)
                            pred = aligned_pred
                        else:
                            zf = fuse_logit_scalar(z_sum, a, b, zv, fusion_mode, pg, pk, t_tanh, prt)
                            score = sigmoid(zf)
                            pred = zf > 0.0
                            if aligned_pred != gt and pred == gt:
                                w2r += 1
                                if rp:
                                    rp1_w2r += 1
                                else:
                                    rp0_w2r += 1
                            elif aligned_pred == gt and pred != gt:
                                r2w += 1
                                if rp:
                                    rp1_r2w += 1
                                else:
                                    rp0_r2w += 1
                    gts.append(gt)
                    probs.append(float(score))
                    preds.append(bool(pred))
                per_ds_m[ds] = compute_image_metrics(gts, probs=probs, preds=preds)

            def _sauc(gs: List[bool], zs: List[float]) -> Optional[float]:
                return compute_image_metrics(gs, probs=[sigmoid(z) for z in zs])["AUROC"] if len(set(gs)) >= 2 else None

            all_agg = aggregate_suite(per_ds_m, ds_order)
            entry: Dict[str, Any] = {
                "w_acc": all_agg.get("W_ACC"),
                "macro_fpr": all_agg.get("Macro_FPR"),
                "macro_auroc": all_agg.get("Macro_AUROC"),
                "n_dis": n_dis,
                "q4_fn": q4_fn,
                "q4_fp": q4_fp,
                "w2r": w2r,
                "r2w": r2w,
                "net_flips": w2r - r2w,
                "rp1_n": len(rp1_gts),
                "rp1_dis_auroc": _sauc(rp1_gts, rp1_zs),
                "rp1_w2r": rp1_w2r,
                "rp1_r2w": rp1_r2w,
                "rp1_net": rp1_w2r - rp1_r2w,
                "rp0_n": len(rp0_gts),
                "rp0_dis_auroc": _sauc(rp0_gts, rp0_zs),
                "rp0_w2r": rp0_w2r,
                "rp0_r2w": rp0_r2w,
                "rp0_net": rp0_w2r - rp0_r2w,
                "dis_auroc": _sauc(all_dis_gts, all_dis_zs),
                "aligned_wrong_n": len(wr_gts),
                "aligned_wrong_auroc": _sauc(wr_gts, wr_zs),
                "z_arb_mean": round(float(np.mean(all_dis_zs)), 4) if all_dis_zs else 0.0,
                "z_arb_std": round(float(np.std(all_dis_zs)), 4) if all_dis_zs else 0.0,
                "follow_rgb_rate": round(follow_rgb / max(1, n_dis), 4),
                "corr_log_area_all": pearson_corr(all_log_areas, all_zs),
                "corr_log_area_au": pearson_corr(au_log_areas, au_zs),
                "per_dataset": per_ds_m,
            }
            if suite_name == "classic7":
                entry["nc1_w_acc"] = aggregate_suite(per_ds_m, NON_CASIA1_6).get("W_ACC")
                c6 = aggregate_suite(per_ds_m, CLASSIC6_BAL)
                entry["c6_macro_fpr"] = c6.get("Macro_FPR")
                entry["c6_macro_auroc"] = c6.get("Macro_AUROC")
                entry["trad6_corr_log_area"] = pearson_corr(trad6_log_areas, trad6_zs)
            per_p[pname] = entry
        out_modes[cal_name] = per_p

    return {"cb_cbc_shifts": b_by_ds, "cb_cbc_modes": b_mode_by_ds, "results": out_modes}


def check_7_gates(report: Dict[str, Any], preset_key: str) -> Dict[str, Any]:
    """Automated 7-Hard-Gate Scorecard per implementation_plan.md v4.2 Section 5."""
    c7 = report["suites"]["classic7"]["results"]["cbcbc"][preset_key]
    as_m = report["suites"]["autosplice_loso"]["results"]["cbcbc"][preset_key]
    s1 = report["suites"]["sid500_p1_hf"]["results"]["cbcbc"][preset_key]
    s2 = report["suites"]["sid500_p2_png"]["results"]["cbcbc"][preset_key]

    dso_acc = c7["per_dataset"]["dso"]["ACC"]
    itw_acc = c7["per_dataset"]["in_the_wild"]["ACC"]
    corr_au = s2["corr_log_area_au"]
    corr_ok = (corr_au is not None) and (abs(corr_au) <= 0.15)

    gates = {
        "G1_classic7_w_acc": {
            "val": c7["w_acc"],
            "req": ">= 0.8750",
            "pass": bool(c7["w_acc"] >= 0.8750),
        },
        "G2_nc1_w_acc": {
            "val": c7["nc1_w_acc"],
            "req": ">= 0.8340",
            "pass": bool(c7["nc1_w_acc"] >= 0.8340),
        },
        "G3_c6_auroc_and_fpr": {
            "val": {"auroc": c7["c6_macro_auroc"], "fpr": c7["c6_macro_fpr"]},
            "req": "AUROC >= 0.9180 & FPR <= 0.1200",
            "pass": bool(c7["c6_macro_auroc"] >= 0.9180 and c7["c6_macro_fpr"] <= 0.1200),
        },
        "G4_trad_bidir_and_floors": {
            "val": {
                "rp0_dis_auroc": c7["rp0_dis_auroc"],
                "rp1_net": c7["rp1_net"],
                "rp0_net": c7["rp0_net"],
                "dso_acc": dso_acc,
                "itw_acc": itw_acc,
            },
            "req": "rp0_AUC>=0.70, rp1_net>0, rp0_net>0, DSO>=0.935, ITW>=0.925",
            "pass": bool(
                (c7["rp0_dis_auroc"] or 0.0) >= 0.70
                and c7["rp1_net"] > 0
                and c7["rp0_net"] > 0
                and dso_acc >= 0.935
                and itw_acc >= 0.925
            ),
        },
        "G5_autosplice_ood": {
            "val": {"acc": as_m["w_acc"], "auroc": as_m["macro_auroc"]},
            "req": "ACC >= 0.8550 & AUROC >= 0.9250",
            "pass": bool(as_m["w_acc"] >= 0.8550 and as_m["macro_auroc"] >= 0.9250),
        },
        "G6_sid500_p1_hf": {
            "val": {"acc": s1["w_acc"], "auroc": s1["macro_auroc"]},
            "req": "ACC >= 0.8640 & AUROC >= 0.9370",
            "pass": bool(s1["w_acc"] >= 0.8640 and s1["macro_auroc"] >= 0.9370),
        },
        "G7_sid500_p2_and_no_shortcut": {
            "val": {"acc": s2["w_acc"], "auroc": s2["macro_auroc"], "corr_log_area_au": corr_au},
            "req": "ACC >= 0.7900 & AUROC >= 0.8750 & |corr_au| <= 0.15",
            "pass": bool(s2["w_acc"] >= 0.7900 and s2["macro_auroc"] >= 0.8750 and corr_ok),
        },
    }
    n_pass = sum(1 for g in gates.values() if g["pass"])
    sec_floor = bool(
        c7["w_acc"] >= 0.870
        and c7["c6_macro_auroc"] >= 0.916
        and s1["w_acc"] >= 0.858
        and s2["w_acc"] >= 0.788
        and dso_acc >= 0.930
        and corr_ok
    )
    return {
        "preset": preset_key,
        "gates_passed": f"{n_pass}/7",
        "all_7_pass": (n_pass == 7),
        "secondary_floor_pass": sec_floor,
        "gates": gates,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-path", default=str(CLEAN_ROOT / "models/Qwen3-VL-4B-Instruct"))
    ap.add_argument("--ckpt-dir", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--out-json", required=True)
    ap.add_argument("--fusion-mode", choices=["bounded_decay", "trust_route"], default="bounded_decay")
    ap.add_argument("--global-size", type=int, default=512)
    ap.add_argument("--local-size", type=int, default=832)
    ap.add_argument("--g-max", type=float, default=1.0)
    ap.add_argument("--kappa", type=float, default=0.5)
    ap.add_argument("--t-tanh", type=float, default=2.5)
    ap.add_argument("--lambda-rt", type=float, default=0.85)
    ap.add_argument("--d-min", type=float, default=2.0)
    ap.add_argument("--cache-only", action="store_true")
    args = ap.parse_args()

    t0 = time.time()
    if args.fusion_mode == "trust_route":
        presets = [
            (f"rt_{args.lambda_rt}", args.g_max, args.kappa, args.lambda_rt),
            ("rt_0.65", args.g_max, args.kappa, 0.65),
            ("rt_1.0", args.g_max, args.kappa, 1.0),
        ]
    else:
        presets = [
            (f"bd_g{args.g_max}_k{args.kappa}", args.g_max, args.kappa, args.lambda_rt),
            ("bd_g0.8_k0.5", 0.8, 0.5, args.lambda_rt),
            ("bd_g1.2_k0.4", 1.2, 0.4, args.lambda_rt),
        ]
    seen = set()
    uniq_presets = []
    for p in presets:
        if p[0] not in seen:
            seen.add(p[0])
            uniq_presets.append(p)
    primary_key = uniq_presets[0][0]

    if args.cache_only:
        model = v_head = processor = prompt_rp1 = prompt_rp0 = None
    else:
        model, v_head, processor, prompt_rp1, prompt_rp0 = load_v3_arbiter(args.model_path, args.ckpt_dir)

    cache_dir = Path(args.out_json).parent / f"{args.tag}_score_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    patch_dir = CLEAN_ROOT / "step4_arbiter/v3_cbcbc_patched_boxes"

    report: Dict[str, Any] = {
        "tag": args.tag,
        "ckpt_dir": args.ckpt_dir,
        "fusion_mode": args.fusion_mode,
        "primary_preset": primary_key,
        "global_size": args.global_size,
        "local_size": args.local_size,
        "b_arb_fixed": 0.0,
        "suites": {},
    }

    # 1. AutoSplice LOSO
    pool_dir = CLEAN_ROOT / "step4_arbiter/l2_v2_clean_pool_v3"
    as_man = [r for r in json.loads((pool_dir / "l2_v2_pool_manifest.json").read_text()) if r["dataset"] == "autosplice"]
    as_rgb = {int(r["idx"]): r for r in json.loads((pool_dir / "rgb_cache_md200/l2v2_v3_pool_merged.json").read_text())}
    as_phys = {int(r["idx"]): r for r in json.loads((pool_dir / "phys_cache/frozen_mmfusion_v1_l2v2_v3_full.json").read_text())}
    as_pat = json.loads((patch_dir / "autosplice_loso_patched_boxes.json").read_text())
    report["suites"]["autosplice_loso"] = evaluate_suite_v3(
        "autosplice_loso", prepare_suite_rows(as_man, as_rgb, as_phys, as_pat), ["autosplice"],
        model, v_head, processor, prompt_rp1, prompt_rp0, args.fusion_mode, uniq_presets,
        args.t_tanh, args.d_min, args.global_size, args.local_size, cache_dir,
    )

    # 2. Classic-7
    c7_man = json.loads((CLEAN_ROOT / "step0_anchors/classic7_manifest.json").read_text())
    c7_rgb = {int(r["idx"]): r for r in json.loads((CLEAN_ROOT / "step1_agent_rgb/eval_runs/md_step200/classic7_merged.json").read_text())}
    c7_phys = {int(r["idx"]): r for r in json.loads((CLEAN_ROOT / "step3_phase2_cache/classic7_phys/frozen_mmfusion_v1_classic7.json").read_text())}
    c7_pat = json.loads((patch_dir / "classic7_patched_boxes.json").read_text())
    report["suites"]["classic7"] = evaluate_suite_v3(
        "classic7", prepare_suite_rows(c7_man, c7_rgb, c7_phys, c7_pat), CLASSIC7,
        model, v_head, processor, prompt_rp1, prompt_rp0, args.fusion_mode, uniq_presets,
        args.t_tanh, args.d_min, args.global_size, args.local_size, cache_dir,
    )

    # 3. SID-500 P1 & P2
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
    ds_sid = list(dict.fromkeys(r["dataset"] for r in sid_man))
    p1_pat = json.loads((patch_dir / "sid500_p1_hf_patched_boxes.json").read_text())
    p2_pat = json.loads((patch_dir / "sid500_p2_png_patched_boxes.json").read_text())

    report["suites"]["sid500_p1_hf"] = evaluate_suite_v3(
        "sid500_p1_hf", prepare_suite_rows(sid_man, sid_p1_rgb, sid_phys, p1_pat), ds_sid,
        model, v_head, processor, prompt_rp1, prompt_rp0, args.fusion_mode, uniq_presets,
        args.t_tanh, args.d_min, args.global_size, args.local_size, cache_dir,
    )
    report["suites"]["sid500_p2_png"] = evaluate_suite_v3(
        "sid500_p2_png", prepare_suite_rows(sid_man, sid_p2_rgb, sid_phys, p2_pat), ds_sid,
        model, v_head, processor, prompt_rp1, prompt_rp0, args.fusion_mode, uniq_presets,
        args.t_tanh, args.d_min, args.global_size, args.local_size, cache_dir,
    )

    # 2x2 Ablation Summary + Exact Weighted Full-9 Estimates
    full9_table = {}
    for cal_name, nist_acc in (("static", 0.6833), ("cbcbc", 0.6933)):
        for pname in ["aligned_only"] + [p[0] for p in uniq_presets]:
            c7_e = report["suites"]["classic7"]["results"][cal_name][pname]
            s1_e = report["suites"]["sid500_p1_hf"]["results"][cal_name][pname]
            s2_e = report["suites"]["sid500_p2_png"]["results"][cal_name][pname]
            as_e = report["suites"]["autosplice_loso"]["results"][cal_name][pname]
            full9_table[f"{cal_name}_{pname}"] = {
                "c7_w_acc": round(c7_e["w_acc"], 4),
                "nc1_w_acc": round(c7_e["nc1_w_acc"], 4),
                "c6_macro_fpr": round(c7_e["c6_macro_fpr"], 4),
                "c6_macro_auroc": round(c7_e["c6_macro_auroc"], 4),
                "c7_net_flips": c7_e["net_flips"],
                "c7_rp1_net": c7_e["rp1_net"],
                "c7_rp0_net": c7_e["rp0_net"],
                "c7_rp0_dis_auc": c7_e["rp0_dis_auroc"],
                "dso_acc": c7_e["per_dataset"]["dso"]["ACC"],
                "itw_acc": c7_e["per_dataset"]["in_the_wild"]["ACC"],
                "autosplice_acc": round(as_e["w_acc"], 4),
                "autosplice_auroc": round(as_e["macro_auroc"], 4),
                "sid_p1_acc": round(s1_e["w_acc"], 4),
                "sid_p1_auroc": round(s1_e["macro_auroc"], 4),
                "sid_p1_q4_fn": s1_e["q4_fn"],
                "sid_p2_acc": round(s2_e["w_acc"], 4),
                "sid_p2_auroc": round(s2_e["macro_auroc"], 4),
                "sid_p2_corr_au": s2_e["corr_log_area_au"],
                "full9_p1_est": round((4148 * c7_e["w_acc"] + 1440 * nist_acc + 20000 * s1_e["w_acc"]) / 25588.0, 4),
                "full9_p2_est": round((4148 * c7_e["w_acc"] + 1440 * nist_acc + 20000 * s2_e["w_acc"]) / 25588.0, 4),
            }

    report["full9_summary"] = full9_table
    report["scorecards"] = {p[0]: check_7_gates(report, p[0]) for p in uniq_presets}
    report["wall_sec"] = round(time.time() - t0, 1)

    save_json(Path(args.out_json), report)
    print("\n================ 4C-v3 END-TO-END 2x2 SUMMARY ================", flush=True)
    print(json.dumps({"full9_summary": full9_table, "primary_scorecard": report["scorecards"][primary_key]}, indent=2), flush=True)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Dual-branch quadrant, scale-aligned rule baseline, and CocoGlide divergence auditor.

Reused for:
  1. Step 1-Probe (5-second diagnostic with 1-Base Zero-Shot RGB vs frozen MMFusion v1)
  2. Step 2 (formal audit with 1C LoRA RGB vs frozen MMFusion v1)

Zero test-label fitting; strictly excludes Sentinel-800 (832x PNG) from physical synergy claims.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

CLEAN_ROOT = Path("/root/autodl-tmp/dr_foagent_clean")
STEP0_ROOT = CLEAN_ROOT / "step0_anchors"
STEP2_ROOT = CLEAN_ROOT / "step2_synergy_audit"

sys.path.insert(0, str(CLEAN_ROOT / "common"))

from metrics_and_io import (  # noqa: E402
    CLASSIC6_BAL,
    CLASSIC7,
    FORGERYVCR_TABLE1,
    NON_CASIA1_6,
    aggregate_suite,
    compute_image_metrics,
    save_json,
    sigmoid,
)

TRADITIONAL_6 = ["casia1", "coverage", "columbia", "dso", "korus", "in_the_wild"]
DIFFUSION_1 = ["cocoglide"]
DIFFUSION_DATASETS = {"cocoglide", "sid_set", "sid_set_s500"}
PAPER_C7_WACC = 0.8505
PAPER_NC1_WACC = 0.8027
OFFICIAL_VLLM23_C7_WACC = 0.8177
OFFICIAL_VLLM23_NC1_WACC = 0.7558
OFFICIAL_VLLM23_C6_FPR = 0.2540


def lookup_paper_acc(ds: str) -> Optional[float]:
    if ds in FORGERYVCR_TABLE1:
        return FORGERYVCR_TABLE1[ds]["ACC"]
    alias = {"nist16": "nist16_s300", "sid_set": "sid_set_s500"}.get(ds)
    if alias and alias in FORGERYVCR_TABLE1:
        return FORGERYVCR_TABLE1[alias]["ACC"]
    return None


def compute_box_pm_contrast(
    pred_boxes: List[List[float]], pm128_path: str
) -> Dict[str, Any]:
    """Compute in_box_mean - out_box_mean strictly on valid non-fullframe boxes (area < 0.95)."""
    if not pred_boxes:
        return {
            "has_valid_box": False,
            "is_fullframe_box": False,
            "box_area_frac": 0.0,
            "in_box_mean": None,
            "out_box_mean": None,
            "box_contrast": None,
        }
    grid = 128
    mask = np.zeros((grid, grid), dtype=bool)
    valid_any = False
    for b in pred_boxes:
        if not isinstance(b, (list, tuple)) or len(b) != 4:
            continue
        x1, y1, x2, y2 = [float(v) for v in b]
        x1, x2 = max(0.0, min(1000.0, min(x1, x2))), max(0.0, min(1000.0, max(x1, x2)))
        y1, y2 = max(0.0, min(1000.0, min(y1, y2))), max(0.0, min(1000.0, max(y1, y2)))
        if x2 <= x1 or y2 <= y1:
            continue
        valid_any = True
        gx1 = max(0, min(grid - 1, int(math.floor(x1 / 1000.0 * grid))))
        gy1 = max(0, min(grid - 1, int(math.floor(y1 / 1000.0 * grid))))
        gx2 = max(gx1 + 1, min(grid, int(math.ceil(x2 / 1000.0 * grid))))
        gy2 = max(gy1 + 1, min(grid, int(math.ceil(y2 / 1000.0 * grid))))
        mask[gy1:gy2, gx1:gx2] = True

    if not valid_any:
        return {
            "has_valid_box": False,
            "is_fullframe_box": False,
            "box_area_frac": 0.0,
            "in_box_mean": None,
            "out_box_mean": None,
            "box_contrast": None,
        }

    area_frac = float(mask.mean())
    is_full = area_frac >= 0.95
    if is_full or int(mask.sum()) == 0 or int((~mask).sum()) == 0:
        return {
            "has_valid_box": True,
            "is_fullframe_box": is_full,
            "box_area_frac": round(area_frac, 4),
            "in_box_mean": None,
            "out_box_mean": None,
            "box_contrast": None,
        }

    pm = np.load(pm128_path).astype(np.float32) / 255.0
    assert pm.shape == (grid, grid), f"Unexpected pm128 shape {pm.shape} for {pm128_path}"
    in_mean = float(pm[mask].mean())
    out_mean = float(pm[~mask].mean())
    return {
        "has_valid_box": True,
        "is_fullframe_box": False,
        "box_area_frac": round(area_frac, 4),
        "in_box_mean": round(in_mean, 4),
        "out_box_mean": round(out_mean, 4),
        "box_contrast": round(in_mean - out_mean, 4),
    }


def classify_quadrant(gt: bool, rgb_pred: bool, phys_pred: bool) -> str:
    rgb_ok = rgb_pred == gt
    phys_ok = phys_pred == gt
    if rgb_ok and phys_ok:
        return "Q1"
    if (not rgb_ok) and phys_ok:
        return "Q2_FP" if not gt else "Q2_FN"
    if rgb_ok and (not phys_ok):
        return "Q3_FP" if not gt else "Q3_FN"
    return "Q4_FP" if not gt else "Q4_FN"


def summarize_quadrants(items: List[Dict[str, Any]]) -> Dict[str, Any]:
    n = len(items)
    cnt = {k: 0 for k in ("Q1", "Q2_FP", "Q2_FN", "Q3_FP", "Q3_FN", "Q4_FP", "Q4_FN")}
    for x in items:
        cnt[x["quadrant"]] += 1
    q1 = cnt["Q1"]
    q2 = cnt["Q2_FP"] + cnt["Q2_FN"]
    q3 = cnt["Q3_FP"] + cnt["Q3_FN"]
    q4 = cnt["Q4_FP"] + cnt["Q4_FN"]
    rgb_acc = (q1 + q3) / max(1, n)
    phys_acc = (q1 + q2) / max(1, n)
    oracle_acc = (q1 + q2 + q3) / max(1, n)
    n_au = sum(1 for x in items if not x["gt_fake"])
    n_tp = sum(1 for x in items if x["gt_fake"])
    rgb_rec = sum(1 for x in items if x["gt_fake"] and x["rgb_pred"]) / n_tp if n_tp else None
    phys_rec = sum(1 for x in items if x["gt_fake"] and x["phys_pred"]) / n_tp if n_tp else None
    rgb_fpr = sum(1 for x in items if (not x["gt_fake"]) and x["rgb_pred"]) / n_au if n_au else None
    phys_fpr = sum(1 for x in items if (not x["gt_fake"]) and x["phys_pred"]) / n_au if n_au else None
    return {
        "n": n,
        "n_au": n_au,
        "n_tp": n_tp,
        **cnt,
        "Q2": q2,
        "Q3": q3,
        "Q4": q4,
        "rgb_acc": round(rgb_acc, 4),
        "phys_acc": round(phys_acc, 4),
        "oracle_acc": round(oracle_acc, 4),
        "rgb_fpr": round(rgb_fpr, 4) if rgb_fpr is not None else None,
        "phys_fpr": round(phys_fpr, 4) if phys_fpr is not None else None,
        "rgb_recall": round(rgb_rec, 4) if rgb_rec is not None else None,
        "phys_recall": round(phys_rec, 4) if phys_rec is not None else None,
    }


def eval_rule(
    rows: List[Dict[str, Any]],
    score_fn,
    pred_fn,
    ds_order: List[str],
) -> Dict[str, Any]:
    by_ds: Dict[str, List[Dict[str, Any]]] = {}
    for r in rows:
        by_ds.setdefault(r["dataset"], []).append(r)

    per_ds: Dict[str, Dict[str, Any]] = {}
    for ds in ds_order:
        items = by_ds.get(ds, [])
        if not items:
            continue
        gts = [x["gt_fake"] for x in items]
        scores = [float(score_fn(x)) for x in items]
        preds = [bool(pred_fn(x)) for x in items]
        per_ds[ds] = compute_image_metrics(gts, probs=scores, preds=preds)

    all_agg = aggregate_suite(per_ds, ds_order)
    bal_ds = [d for d in ds_order if d in per_ds and per_ds[d].get("FPR") is not None]
    all_bal = aggregate_suite(per_ds, bal_ds)
    c7 = aggregate_suite(per_ds, CLASSIC7)
    nc1 = aggregate_suite(per_ds, NON_CASIA1_6)
    c6 = aggregate_suite(per_ds, CLASSIC6_BAL)
    t6 = aggregate_suite(per_ds, TRADITIONAL_6)
    trad_ds = [d for d in ds_order if d not in DIFFUSION_DATASETS]
    diff_ds = [d for d in ds_order if d in DIFFUSION_DATASETS]
    trad_agg = aggregate_suite(per_ds, trad_ds)
    diff_agg = aggregate_suite(per_ds, diff_ds)
    cg = per_ds.get("cocoglide")
    return {
        "all_w_acc": all_agg.get("W_ACC"),
        "all_w_f1": all_agg.get("W_F1"),
        "all_macro_fpr": all_bal.get("Macro_FPR"),
        "all_macro_auroc": all_bal.get("Macro_AUROC"),
        "c7_w_acc": c7.get("W_ACC"),
        "c7_w_f1": c7.get("W_F1"),
        "nc1_w_acc": nc1.get("W_ACC"),
        "nc1_macro_acc": nc1.get("Macro_ACC"),
        "c6_macro_fpr": c6.get("Macro_FPR"),
        "c6_macro_auroc": c6.get("Macro_AUROC"),
        "trad6_w_acc": t6.get("W_ACC"),
        "trad_all_w_acc": trad_agg.get("W_ACC"),
        "diff_all_w_acc": diff_agg.get("W_ACC"),
        "cocoglide_acc": cg["ACC"] if cg else None,
        "cocoglide_fpr": cg["FPR"] if cg else None,
        "cocoglide_fnr": cg["FNR"] if cg else None,
        "per_dataset": per_ds,
    }


def feat_summary(items: List[Dict[str, Any]]) -> Dict[str, Any]:
    n = len(items)
    if n == 0:
        return {"n": 0}

    def _med_mean(vals: List[float]) -> Dict[str, Optional[float]]:
        if not vals:
            return {"n": 0, "median": None, "mean": None, "p25": None, "p75": None}
        a = np.asarray(vals, dtype=np.float64)
        return {
            "n": len(vals),
            "median": round(float(np.median(a)), 4),
            "mean": round(float(np.mean(a)), 4),
            "p25": round(float(np.percentile(a, 25)), 4),
            "p75": round(float(np.percentile(a, 75)), 4),
        }

    boxed = [x for x in items if x["has_valid_box"]]
    nonfull = [x for x in items if x["box_contrast"] is not None]
    jpeg_n = sum(1 for x in items if x["is_jpeg"])
    hi_res_n = sum(1 for x in items if x["pixel_area"] >= 1_000_000)

    return {
        "n": n,
        "jpeg_rate": round(jpeg_n / n, 4),
        "hi_res_ge1MP_rate": round(hi_res_n / n, 4),
        "z_rgb": _med_mean([x["z_rgb"] for x in items]),
        "p_rgb_tilde": _med_mean([x["p_rgb_tilde"] for x in items]),
        "z_phys": _med_mean([x["z_phys"] for x in items]),
        "p_phys_tilde": _med_mean([x["p_phys_tilde"] for x in items]),
        "abs_p_tilde_diff": _med_mean([x["abs_p_tilde_diff"] for x in items]),
        "m_max": _med_mean([x["m_max"] for x in items]),
        "m_p95": _med_mean([x["m_p95"] for x in items]),
        "area_gt05": _med_mean([x["area_gt05"] for x in items]),
        "peak_to_noise": _med_mean([min(x["peak_to_noise"], 500.0) for x in items]),
        "has_valid_box_rate": round(len(boxed) / n, 4),
        "non_fullframe_box_n": len(nonfull),
        "non_fullframe_box_rate": round(len(nonfull) / n, 4),
        "box_area_frac": _med_mean([x["box_area_frac"] for x in nonfull]),
        "in_box_mean": _med_mean([x["in_box_mean"] for x in nonfull]),
        "out_box_mean": _med_mean([x["out_box_mean"] for x in nonfull]),
        "box_contrast": _med_mean([x["box_contrast"] for x in nonfull]),
    }


def bucket_disagreements(
    dis_rows: List[Dict[str, Any]],
    key_fn,
    bucket_order: List[str],
) -> List[Dict[str, Any]]:
    groups: Dict[str, List[Dict[str, Any]]] = {k: [] for k in bucket_order}
    for r in dis_rows:
        k = key_fn(r)
        if k is not None and k in groups:
            groups[k].append(r)
    out: List[Dict[str, Any]] = []
    for k in bucket_order:
        grp = groups[k]
        q2_fp = sum(1 for x in grp if x["quadrant"] == "Q2_FP")
        q2_fn = sum(1 for x in grp if x["quadrant"] == "Q2_FN")
        q3_fp = sum(1 for x in grp if x["quadrant"] == "Q3_FP")
        q3_fn = sum(1 for x in grp if x["quadrant"] == "Q3_FN")
        q2 = q2_fp + q2_fn
        q3 = q3_fp + q3_fn
        tot = q2 + q3
        out.append(
            {
                "bucket": k,
                "n": tot,
                "Q2_FP": q2_fp,
                "Q2_FN": q2_fn,
                "Q3_FP": q3_fp,
                "Q3_FN": q3_fn,
                "phys_win_rate": round(q2 / tot, 4) if tot > 0 else None,
            }
        )
    return out


def format_pct(v: Optional[float]) -> str:
    return "-" if v is None else f"{v*100:.2f}%"


def format_num(v: Optional[float], nd: int = 3) -> str:
    return "-" if v is None else f"{v:.{nd}f}"


def render_markdown(report: Dict[str, Any]) -> str:
    lines: List[str] = []
    ds_order: List[str] = report.get("datasets") or CLASSIC7
    is_exact_classic7 = set(ds_order) == set(CLASSIC7) and len(ds_order) == len(CLASSIC7)
    suite_label = "Classic-7" if is_exact_classic7 else f"Suite ({len(ds_order)} datasets)"
    lines.append(f"# Dual-Branch Synergy Audit [{report['tag']}]")
    lines.append("")
    sc = report["logit_scale_stats"]
    lines.append(f"## 0. Logit Distribution & Scale Diagnostics ({suite_label}, n={report['total_n']:,}, zero label use)")
    lines.append(
        f"- Active scale source: `{sc['scale_source']}` "
        f"(`std_rgb_used={sc['std_rgb_used']:.4f}`, `std_phys_used={sc['std_phys_used']:.4f}`, "
        f"ratio=**{sc['used_ratio_rgb_over_phys']:.2f}x**)"
    )
    lines.append(
        f"- Observed eval `z_rgb`: mean={sc['rgb_mean']:.3f}, **std={sc['rgb_std']:.3f}**, "
        f"median(|z|)={sc['rgb_med_abs']:.3f}, p90(|z|)={sc['rgb_p90_abs']:.3f}, "
        f"extreme(`p<0.01 or p>0.99`)={sc['rgb_extreme_rate']*100:.2f}%"
    )
    lines.append(
        f"- Observed eval `z_phys`: mean={sc['phys_mean']:.3f}, **std={sc['phys_std']:.3f}**, "
        f"median(|z|)={sc['phys_med_abs']:.3f}, p90(|z|)={sc['phys_p90_abs']:.3f}, "
        f"extreme(`p<0.01 or p>0.99`)={sc['phys_extreme_rate']*100:.2f}%"
    )
    lines.append(
        f"- Observed eval scale ratio `std(z_rgb) / std(z_phys)` = **{sc['std_ratio_rgb_over_phys']:.2f}x** "
        f"(ghost boxes ignored on HF-real rows: `{sc['ghost_boxes_ignored']}`)"
    )
    lines.append("")

    # Table 1: Quadrants & Oracle vs Paper Table 1
    lines.append("## 1. Quadrant Breakdown (Default Threshold z>0) & Post-hoc Oracle vs Paper Table 1")
    lines.append("")
    lines.append(
        "| Dataset | N | RGB ACC | Phys ACC | Q1 (Both OK) | Q2-FP (Phys saves AU) | Q2-FN (Phys catches TP) | "
        "Q3-FP (RGB saves AU) | Q3-FN (RGB catches TP) | Q4 (FP/FN) | Oracle ACC | vs Paper |"
    )
    lines.append("| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    q_ds = report["quadrants"]["per_dataset"]
    for ds in ds_order:
        q = q_ds[ds]
        paper = lookup_paper_acc(ds)
        diff_s = f"{(q['oracle_acc'] - paper)*100:+.2f}%" if paper is not None else "-"
        lines.append(
            f"| {ds} | {q['n']} | {format_pct(q['rgb_acc'])} | {format_pct(q['phys_acc'])} | "
            f"{q['Q1']} | {q['Q2_FP']} | {q['Q2_FN']} | {q['Q3_FP']} | {q['Q3_FN']} | "
            f"{q['Q4']} ({q['Q4_FP']}/{q['Q4_FN']}) | **{format_pct(q['oracle_acc'])}** | {diff_s} |"
        )
    agg_rows: List[Tuple[str, str, Optional[float]]] = []
    if not is_exact_classic7:
        agg_rows.append(("**All Datasets Total**", "all", None))
    if "classic7" in report["quadrants"]["aggregates"]:
        agg_rows.append(("**Classic-7 Total**", "classic7", PAPER_C7_WACC))
    if "non_casia1_6" in report["quadrants"]["aggregates"]:
        agg_rows.append(("**Non-CASIA1 (6-bench)**", "non_casia1_6", PAPER_NC1_WACC))
    if "traditional_6" in report["quadrants"]["aggregates"]:
        agg_rows.append(("**Traditional-6 (excl. CocoGlide)**", "traditional_6", None))
    elif "traditional_all" in report["quadrants"]["aggregates"]:
        agg_rows.append(("**Traditional (Non-Diffusion)**", "traditional_all", None))
    if "cocoglide" in report["quadrants"]["aggregates"]:
        agg_rows.append(("**Diffusion-1 (CocoGlide)**", "cocoglide", FORGERYVCR_TABLE1["cocoglide"]["ACC"]))
    if "diffusion_all" in report["quadrants"]["aggregates"] and not is_exact_classic7:
        agg_rows.append(("**Diffusion All**", "diffusion_all", None))
    if "unseen_phase2" in report["quadrants"]["aggregates"]:
        agg_rows.append(("**Phase 2 Unseen (NIST16 + SID-Set)**", "unseen_phase2", None))

    for label, key, paper_ref in agg_rows:
        q = report["quadrants"]["aggregates"][key]
        diff_s = f"**{(q['oracle_acc'] - paper_ref)*100:+.2f}%**" if paper_ref is not None else "-"
        lines.append(
            f"| {label} | {q['n']} | {format_pct(q['rgb_acc'])} | {format_pct(q['phys_acc'])} | "
            f"{q['Q1']} | {q['Q2_FP']} | {q['Q2_FN']} | {q['Q3_FP']} | {q['Q3_FN']} | "
            f"{q['Q4']} ({q['Q4_FP']}/{q['Q4_FN']}) | **{format_pct(q['oracle_acc'])}** | {diff_s} |"
        )
    if "in_the_wild" in q_ds:
        itw = q_ds["in_the_wild"]
        lines.append("")
        lines.append(
            f"> Note: `in_the_wild` has 0 authentic images (`n_tp={itw['n_tp']}`) and is excluded from Macro FPR. "
            f"Recall: RGB={format_pct(itw['rgb_recall'])}, Phys={format_pct(itw['phys_recall'])}."
        )
    lines.append("")

    # Table 2: Deduplicated Zero-Label Rule Baselines
    lines.append("## 2. Zero-Label Rule Fusion Baselines (Deduplicated: Raw vs Logit Scale-Aligned)")
    lines.append("")
    lines.append(
        "> Note: Equal-weight `Score Avg (0.5/0.5)`, `Max-Confidence`, `Prob Sum (0.5/0.5)`, and `Logit Sum (0.5/0.5)` "
        "produce mathematically identical binary decisions (`sigma(-x) = 1 - sigma(x)`); redundant rows are merged."
    )
    lines.append("")
    if is_exact_classic7:
        lines.append(
            "| Method | Classic-7 W_ACC | Non-CASIA1 W_ACC | Classic-6 Macro FPR | Classic-6 Macro AUROC | "
            "Trad-6 W_ACC | CocoGlide ACC (FPR / FNR) | vs Official 81.77% | vs Paper 85.05% |"
        )
        lines.append("| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
        for name, m in report["rule_baselines"].items():
            cg = f"{format_pct(m['cocoglide_acc'])} ({format_pct(m['cocoglide_fpr'])} / {format_pct(m['cocoglide_fnr'])})"
            lines.append(
                f"| {name} | **{format_pct(m['c7_w_acc'])}** | {format_pct(m['nc1_w_acc'])} | "
                f"{format_pct(m['c6_macro_fpr'])} | {format_num(m['c6_macro_auroc'], 4)} | "
                f"{format_pct(m['trad6_w_acc'])} | {cg} | "
                f"{(m['c7_w_acc'] - OFFICIAL_VLLM23_C7_WACC)*100:+.2f}% | "
                f"{(m['c7_w_acc'] - PAPER_C7_WACC)*100:+.2f}% |"
            )
        oq = report["quadrants"]["aggregates"]["classic7"]["oracle_acc"]
        onq = report["quadrants"]["aggregates"]["non_casia1_6"]["oracle_acc"]
        otq = report["quadrants"]["aggregates"]["traditional_6"]["oracle_acc"]
        ocg = report["quadrants"]["aggregates"]["cocoglide"]["oracle_acc"]
        lines.append(
            f"| **Post-hoc Oracle Upper Bound** | **{format_pct(oq)}** | {format_pct(onq)} | - | - | "
            f"{format_pct(otq)} | {format_pct(ocg)} | "
            f"{(oq - OFFICIAL_VLLM23_C7_WACC)*100:+.2f}% | **{(oq - PAPER_C7_WACC)*100:+.2f}%** |"
        )
    else:
        lines.append(
            "| Method | Suite W_ACC | Suite W_F1 | Balanced Macro FPR | Balanced Macro AUROC | "
            "Classic-7 W_ACC | Trad W_ACC | Diffusion W_ACC |"
        )
        lines.append("| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
        for name, m in report["rule_baselines"].items():
            lines.append(
                f"| {name} | **{format_pct(m['all_w_acc'])}** | {format_pct(m['all_w_f1'])} | "
                f"{format_pct(m['all_macro_fpr'])} | {format_num(m['all_macro_auroc'], 4)} | "
                f"{format_pct(m['c7_w_acc'])} | {format_pct(m['trad_all_w_acc'])} | "
                f"{format_pct(m['diff_all_w_acc'])} |"
            )
        o_all = report["quadrants"]["aggregates"]["all"]["oracle_acc"]
        o_c7 = report["quadrants"]["aggregates"].get("classic7", {}).get("oracle_acc")
        o_trad = report["quadrants"]["aggregates"].get("traditional_all", {}).get("oracle_acc")
        o_diff = report["quadrants"]["aggregates"].get("diffusion_all", {}).get("oracle_acc")
        lines.append(
            f"| **Post-hoc Oracle Upper Bound** | **{format_pct(o_all)}** | - | - | - | "
            f"{format_pct(o_c7)} | {format_pct(o_trad)} | {format_pct(o_diff)} |"
        )
    lines.append("")

    # Table 2B: Multi-preset std sensitivity (if provided)
    presets_res = report.get("std_preset_sensitivity") or {}
    if presets_res:
        lines.append("## 2B. Sensitivity Across Frozen / Unsupervised `std` Scale Presets (Aligned 0.5/0.5)")
        lines.append("")
        if is_exact_classic7:
            lines.append(
                "| Preset | `std_rgb` | `std_phys` | Ratio | Classic-7 W_ACC | Non-CASIA1 W_ACC | "
                "Classic-6 Macro FPR | Classic-6 Macro AUROC | CocoGlide ACC |"
            )
            lines.append("| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
            for pname, pm in presets_res.items():
                lines.append(
                    f"| {pname} | {pm['std_rgb']:.4f} | {pm['std_phys']:.4f} | {pm['ratio']:.2f}x | "
                    f"**{format_pct(pm['c7_w_acc'])}** | {format_pct(pm['nc1_w_acc'])} | "
                    f"{format_pct(pm['c6_macro_fpr'])} | {format_num(pm['c6_macro_auroc'], 4)} | "
                    f"{format_pct(pm['cocoglide_acc'])} |"
                )
        else:
            lines.append(
                "| Preset | `std_rgb` | `std_phys` | Ratio | Suite W_ACC | Balanced Macro FPR | "
                "Balanced Macro AUROC | Classic-7 W_ACC | Diffusion W_ACC |"
            )
            lines.append("| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
            for pname, pm in presets_res.items():
                lines.append(
                    f"| {pname} | {pm['std_rgb']:.4f} | {pm['std_phys']:.4f} | {pm['ratio']:.2f}x | "
                    f"**{format_pct(pm['all_w_acc'])}** | {format_pct(pm['all_macro_fpr'])} | "
                    f"{format_num(pm['all_macro_auroc'], 4)} | {format_pct(pm['c7_w_acc'])} | "
                    f"{format_pct(pm['diff_all_w_acc'])} |"
                )
        lines.append("")

    # Table 3: Diffusion vs Traditional PS Slice (Leakage-free endogenous features only)
    lines.append("## 3. Diffusion vs Traditional PS Divergence Slice")
    lines.append("")
    lines.append(
        "> Strictly excludes `file_ext / is_jpeg`, native resolution, and `dataset_name` from Arbiter-facing "
        "features (`Columbia` and `SID-Set` have 180-degree opposite extension-label bindings)."
    )
    lines.append("")
    lines.append(
        "| Slice | N | med z_rgb | med z_phys | med |dp_tilde| | med m_max | "
        "med peak/noise | ValidBox% | NonFullBox (N) | med in_box | med out_box | **med (in-out)** |"
    )
    lines.append("| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for sname, f in report["cocoglide_vs_trad_slices"].items():
        if f.get("n", 0) == 0:
            lines.append(f"| {sname} | 0 | - | - | - | - | - | - | - | - | - | - |")
            continue
        lines.append(
            f"| {sname} | {f['n']} | "
            f"{format_num(f['z_rgb']['median'], 2)} | {format_num(f['z_phys']['median'], 2)} | "
            f"{format_num(f['abs_p_tilde_diff']['median'], 3)} | {format_num(f['m_max']['median'], 3)} | "
            f"{format_num(f['peak_to_noise']['median'], 1)} | {format_pct(f['has_valid_box_rate'])} | "
            f"{f['non_fullframe_box_n']} ({format_pct(f['non_fullframe_box_rate'])}) | "
            f"{format_num(f['in_box_mean']['median'], 3)} | {format_num(f['out_box_mean']['median'], 3)} | "
            f"**{format_num(f['box_contrast']['median'], 3)}** |"
        )
    lines.append("")

    # Table 4: Endogenous Feature Disagreement Buckets (No File Format / No Resolution / No Dataset Name)
    lines.append(f"## 4. Endogenous Feature Disagreement Analysis (All {suite_label} Q2 vs Q3, Leakage-Free Features Only)")
    lines.append("")
    for group_title, rows in report["endogenous_disagreement_buckets"].items():
        lines.append(f"### {group_title}")
        lines.append("| Bucket | Disagreements (N) | Q2-FP | Q2-FN | Q3-FP | Q3-FN | Phys Win Rate (Q2/(Q2+Q3)) |")
        lines.append("| :--- | ---: | ---: | ---: | ---: | ---: | ---: |")
        for b in rows:
            lines.append(
                f"| {b['bucket']} | {b['n']} | {b['Q2_FP']} | {b['Q2_FN']} | {b['Q3_FP']} | {b['Q3_FN']} | "
                f"**{format_pct(b['phys_win_rate'])}** |"
            )
        lines.append("")

    # Table 5: Residual Error Battlefield after Aligned 0.5/0.5 (True Arbiter Headroom)
    rb = report.get("residual_battlefield")
    if rb:
        lines.append(
            f"## 5. Residual Error Battlefield after Aligned 0.5/0.5 "
            f"(N={rb['total_residual_disagreements']} solvable errors -> +{rb['total_residual_disagreements']/report['total_n']*100:.2f}% to Oracle)"
        )
        lines.append("")
        lines.append(
            "| Slice | Total Disagreements | Solved by Aligned 0.5/0.5 | **Residual Errors (Arbiter Target)** | "
            "Share of Residual | flat (<0.25) | mid (0.25-0.75) | **strong (>=0.75)** |"
        )
        lines.append("| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
        for item in rb["by_slice"]:
            lines.append(
                f"| {item['slice']} | {item['total_n']} | {item['solved_n']} ({format_pct(item['solved_rate'])}) | "
                f"**{item['residual_n']}** | {format_pct(item['share_of_residual'])} | "
                f"{item['flat']} | {item['mid']} | **{item['strong']}** |"
            )
        lines.append(
            f"| **Total (All Disagreements)** | {rb['total_disagreements']} | "
            f"{rb['total_solved']} ({format_pct(rb['total_solved'] / max(1, rb['total_disagreements']))}) | "
            f"**{rb['total_residual_disagreements']}** | 100.00% | "
            f"{rb['total_flat']} | {rb['total_mid']} | **{rb['total_strong']}** |"
        )
        lines.append("")

    return "\n".join(lines)


def parse_std_presets(raw: str) -> List[Tuple[str, float, float]]:
    out: List[Tuple[str, float, float]] = []
    if not raw.strip():
        return out
    for part in raw.split(";"):
        part = part.strip()
        if not part:
            continue
        name, vals = part.split(":", 1)
        s_rgb_s, s_phys_s = vals.split(",", 1)
        s_rgb, s_phys = float(s_rgb_s.strip()), float(s_phys_s.strip())
        assert s_rgb > 1e-8 and s_phys > 1e-8, f"Invalid std preset '{part}'"
        out.append((name.strip(), s_rgb, s_phys))
    return out


def summarize_residual_battlefield(
    trad_rows: List[Dict[str, Any]],
    diff_rows: List[Dict[str, Any]],
    trad_prefix: str = "Trad6",
    diff_prefix: str = "CocoGlide",
) -> Dict[str, Any]:
    slice_defs = [
        (f"{trad_prefix}_Q2_FP", [r for r in trad_rows if r["quadrant"] == "Q2_FP"]),
        (f"{diff_prefix}_Q2_FP", [r for r in diff_rows if r["quadrant"] == "Q2_FP"]),
        (f"{trad_prefix}_Q2_FN", [r for r in trad_rows if r["quadrant"] == "Q2_FN"]),
        (f"{diff_prefix}_Q2_FN", [r for r in diff_rows if r["quadrant"] == "Q2_FN"]),
        (f"{trad_prefix}_Q3_FN", [r for r in trad_rows if r["quadrant"] == "Q3_FN"]),
        (f"{diff_prefix}_Q3_FN", [r for r in diff_rows if r["quadrant"] == "Q3_FN"]),
        (f"{trad_prefix}_Q3_FP", [r for r in trad_rows if r["quadrant"] == "Q3_FP"]),
        (f"{diff_prefix}_Q3_FP", [r for r in diff_rows if r["quadrant"] == "Q3_FP"]),
    ]
    all_dis = [r for _, grp in slice_defs for r in grp]
    all_res = [r for r in all_dis if ((0.5 * r["p_rgb_tilde"] + 0.5 * r["p_phys_tilde"]) >= 0.5) != r["gt_fake"]]
    tot_res = len(all_res)

    by_slice: List[Dict[str, Any]] = []
    for name, grp in slice_defs:
        res_grp = [r for r in grp if ((0.5 * r["p_rgb_tilde"] + 0.5 * r["p_phys_tilde"]) >= 0.5) != r["gt_fake"]]
        solved_n = len(grp) - len(res_grp)
        flat_n = sum(1 for r in res_grp if r["m_max"] < 0.25)
        mid_n = sum(1 for r in res_grp if 0.25 <= r["m_max"] < 0.75)
        strong_n = sum(1 for r in res_grp if r["m_max"] >= 0.75)
        by_slice.append(
            {
                "slice": name,
                "total_n": len(grp),
                "solved_n": solved_n,
                "solved_rate": round(solved_n / len(grp), 4) if grp else 0.0,
                "residual_n": len(res_grp),
                "share_of_residual": round(len(res_grp) / max(1, tot_res), 4),
                "flat": flat_n,
                "mid": mid_n,
                "strong": strong_n,
            }
        )
    by_slice.sort(key=lambda x: x["residual_n"], reverse=True)
    return {
        "total_disagreements": len(all_dis),
        "total_solved": len(all_dis) - tot_res,
        "total_residual_disagreements": tot_res,
        "total_flat": sum(x["flat"] for x in by_slice),
        "total_mid": sum(x["mid"] for x in by_slice),
        "total_strong": sum(x["strong"] for x in by_slice),
        "by_slice": by_slice,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rgb-json", required=True, help="Path to Agent-RGB classic7_merged.json")
    ap.add_argument("--phys-json", default=str(STEP0_ROOT / "frozen_mmfusion_v1_classic7.json"))
    ap.add_argument("--manifest", default=str(STEP0_ROOT / "classic7_manifest.json"))
    ap.add_argument("--tag", required=True, help="e.g. 1probe_zeroshot or step2_lora")
    ap.add_argument("--out-dir", default=str(STEP2_ROOT))
    ap.add_argument(
        "--std-rgb",
        type=float,
        default=0.0,
        help="Optional frozen std_rgb constant (>0 disables test-set std computation)",
    )
    ap.add_argument(
        "--std-phys",
        type=float,
        default=0.0,
        help="Optional frozen std_phys constant (>0 disables test-set std computation)",
    )
    ap.add_argument("--std-source", default="", help="Label for active std source (e.g. frozen_dev_set)")
    ap.add_argument(
        "--std-presets",
        default="",
        help="Optional multi-preset sensitivity table, e.g. 'dev:5.20,2.84;c7:5.1913,2.8391'",
    )
    args = ap.parse_args()

    rgb_recs = json.loads(Path(args.rgb_json).read_text(encoding="utf-8"))
    phys_recs = json.loads(Path(args.phys_json).read_text(encoding="utf-8"))
    manifest = json.loads(Path(args.manifest).read_text(encoding="utf-8"))

    assert len(manifest) > 0, "Empty manifest"
    assert len(rgb_recs) == len(phys_recs) == len(manifest), (
        f"Length mismatch: rgb={len(rgb_recs)}, phys={len(phys_recs)}, manifest={len(manifest)}"
    )

    manifest_ds = list(dict.fromkeys(m["dataset"] for m in manifest))
    ds_order = [d for d in CLASSIC7 if d in manifest_ds] + [d for d in manifest_ds if d not in CLASSIC7]
    is_exact_classic7 = set(ds_order) == set(CLASSIC7) and len(ds_order) == len(CLASSIC7)

    rgb_by = {r["idx"]: r for r in rgb_recs}
    phys_by = {r["idx"]: r for r in phys_recs}

    # Compute observed eval-set std diagnostics; allow frozen CLI constants for non-transductive evaluation
    z_rgb_all = np.asarray([float(rgb_by[m["idx"]]["z_rgb_exact"]) for m in manifest], dtype=np.float64)
    z_phys_all = np.asarray([float(phys_by[m["idx"]]["z_mmf_v1"]) for m in manifest], dtype=np.float64)
    obs_std_rgb = float(np.std(z_rgb_all))
    obs_std_phys = float(np.std(z_phys_all))
    assert obs_std_rgb > 1e-8 and obs_std_phys > 1e-8, f"Degenerate logit std: rgb={obs_std_rgb}, phys={obs_std_phys}"

    if args.std_rgb > 0.0 or args.std_phys > 0.0:
        assert args.std_rgb > 0.0 and args.std_phys > 0.0, "Provide both --std-rgb and --std-phys > 0"
        std_rgb = float(args.std_rgb)
        std_phys = float(args.std_phys)
        scale_source = args.std_source or "frozen_cli_constants"
    else:
        std_rgb = obs_std_rgb
        std_phys = obs_std_phys
        scale_source = args.std_source or "unsupervised_eval_set_exploratory"

    p_rgb_all = np.asarray([sigmoid(z) for z in z_rgb_all], dtype=np.float64)
    p_phys_all = np.asarray([sigmoid(z) for z in z_phys_all], dtype=np.float64)

    rows: List[Dict[str, Any]] = []
    ghost_boxes_ignored = 0
    for m in manifest:
        idx = m["idx"]
        rr = rgb_by[idx]
        pr = phys_by[idx]
        assert rr["dataset"] == pr["dataset"] == m["dataset"], f"Dataset mismatch at idx={idx}"
        assert bool(rr["gt_fake"]) == bool(pr["gt_fake"]) == bool(m["gt_fake"]), f"GT mismatch at idx={idx}"

        gt = bool(m["gt_fake"])
        z_rgb = float(rr["z_rgb_exact"])
        p_rgb = float(rr["p_rgb_exact"])
        z_phys = float(pr["z_mmf_v1"])
        p_phys = float(pr["p_mmf_v1"])
        z_rgb_t = z_rgb / std_rgb
        z_phys_t = z_phys / std_phys
        p_rgb_t = sigmoid(z_rgb_t)
        p_phys_t = sigmoid(z_phys_t)

        rgb_pred = z_rgb > 0.0
        phys_pred = z_phys > 0.0
        quad = classify_quadrant(gt, rgb_pred, phys_pred)
        raw_boxes = rr.get("pred_boxes") or []
        if (not rgb_pred) and raw_boxes:
            ghost_boxes_ignored += 1
        eff_boxes = raw_boxes if rgb_pred else []
        box_info = compute_box_pm_contrast(eff_boxes, pr["pm128_path"])
        ext = str(m.get("file_ext", "")).lower()

        rows.append(
            {
                "idx": idx,
                "dataset": m["dataset"],
                "gt_fake": gt,
                "is_cocoglide": m["dataset"] == "cocoglide",
                "is_diffusion": m["dataset"] in DIFFUSION_DATASETS,
                "file_ext": ext,
                "is_jpeg": ext in (".jpg", ".jpeg"),
                "orig_w": int(m["orig_w"]),
                "orig_h": int(m["orig_h"]),
                "pixel_area": int(m["pixel_area"]),
                "z_rgb": z_rgb,
                "p_rgb": p_rgb,
                "z_phys": z_phys,
                "p_phys": p_phys,
                "z_rgb_tilde": z_rgb_t,
                "z_phys_tilde": z_phys_t,
                "p_rgb_tilde": p_rgb_t,
                "p_phys_tilde": p_phys_t,
                "abs_p_tilde_diff": abs(p_rgb_t - p_phys_t),
                "rgb_pred": rgb_pred,
                "phys_pred": phys_pred,
                "quadrant": quad,
                "m_max": float(pr["m_max"]),
                "m_p95": float(pr["m_p95"]),
                "area_gt05": float(pr["area_gt05"]),
                "peak_to_noise": float(pr["peak_to_noise"]),
                **box_info,
            }
        )

    scale_stats = {
        "scale_source": scale_source,
        "std_rgb_used": round(std_rgb, 4),
        "std_phys_used": round(std_phys, 4),
        "used_ratio_rgb_over_phys": round(std_rgb / std_phys, 4),
        "rgb_mean": round(float(np.mean(z_rgb_all)), 4),
        "rgb_std": round(obs_std_rgb, 4),
        "rgb_med_abs": round(float(np.median(np.abs(z_rgb_all))), 4),
        "rgb_p90_abs": round(float(np.percentile(np.abs(z_rgb_all), 90)), 4),
        "rgb_extreme_rate": round(float(np.mean((p_rgb_all < 0.01) | (p_rgb_all > 0.99))), 4),
        "phys_mean": round(float(np.mean(z_phys_all)), 4),
        "phys_std": round(obs_std_phys, 4),
        "phys_med_abs": round(float(np.median(np.abs(z_phys_all))), 4),
        "phys_p90_abs": round(float(np.percentile(np.abs(z_phys_all), 90)), 4),
        "phys_extreme_rate": round(float(np.mean((p_phys_all < 0.01) | (p_phys_all > 0.99))), 4),
        "std_ratio_rgb_over_phys": round(obs_std_rgb / obs_std_phys, 4),
        "ghost_boxes_ignored": ghost_boxes_ignored,
    }

    # 1. Quadrants
    quad_per_ds = {ds: summarize_quadrants([r for r in rows if r["dataset"] == ds]) for ds in ds_order}
    quad_agg: Dict[str, Any] = {
        "all": summarize_quadrants(rows),
    }
    if all(d in quad_per_ds for d in CLASSIC7):
        quad_agg["classic7"] = summarize_quadrants([r for r in rows if r["dataset"] in CLASSIC7])
    if any(d in quad_per_ds for d in NON_CASIA1_6):
        quad_agg["non_casia1_6"] = summarize_quadrants([r for r in rows if r["dataset"] in NON_CASIA1_6])
    if any(d in quad_per_ds for d in TRADITIONAL_6):
        quad_agg["traditional_6"] = summarize_quadrants([r for r in rows if r["dataset"] in TRADITIONAL_6])
    trad_rows = [r for r in rows if not r["is_diffusion"]]
    diff_rows = [r for r in rows if r["is_diffusion"]]
    if trad_rows:
        quad_agg["traditional_all"] = summarize_quadrants(trad_rows)
    if diff_rows:
        quad_agg["diffusion_all"] = summarize_quadrants(diff_rows)
    if "cocoglide" in quad_per_ds:
        quad_agg["cocoglide"] = quad_per_ds["cocoglide"]
    unseen_rows = [r for r in rows if r["dataset"] in ("nist16", "sid_set")]
    if unseen_rows:
        quad_agg["unseen_phase2"] = summarize_quadrants(unseen_rows)

    # 2. Deduplicated Zero-Label Rule Fusion Baselines (Raw vs Logit Scale-Aligned)
    rule_baselines: Dict[str, Any] = {
        "RGB Solo (exact z_rgb > 0)": eval_rule(rows, lambda r: r["p_rgb"], lambda r: r["rgb_pred"], ds_order),
        "Phys Solo (MMFusion v1 z_phys > 0)": eval_rule(rows, lambda r: r["p_phys"], lambda r: r["phys_pred"], ds_order),
        "Raw Score Avg (0.5/0.5)": eval_rule(
            rows,
            lambda r: 0.5 * r["p_rgb"] + 0.5 * r["p_phys"],
            lambda r: (0.5 * r["p_rgb"] + 0.5 * r["p_phys"]) >= 0.5,
            ds_order,
        ),
        "Aligned Score Avg (0.5/0.5, eq. Max-Conf/Logit 0.5)": eval_rule(
            rows,
            lambda r: 0.5 * r["p_rgb_tilde"] + 0.5 * r["p_phys_tilde"],
            lambda r: (0.5 * r["p_rgb_tilde"] + 0.5 * r["p_phys_tilde"]) >= 0.5,
            ds_order,
        ),
        "Aligned Logit Sum (w_rgb=0.3, w_phys=0.7)": eval_rule(
            rows,
            lambda r: sigmoid(0.3 * r["z_rgb_tilde"] + 0.7 * r["z_phys_tilde"]),
            lambda r: (0.3 * r["z_rgb_tilde"] + 0.7 * r["z_phys_tilde"]) > 0.0,
            ds_order,
        ),
        "Aligned Logit Sum (w_rgb=0.7, w_phys=0.3)": eval_rule(
            rows,
            lambda r: sigmoid(0.7 * r["z_rgb_tilde"] + 0.3 * r["z_phys_tilde"]),
            lambda r: (0.7 * r["z_rgb_tilde"] + 0.3 * r["z_phys_tilde"]) > 0.0,
            ds_order,
        ),
    }

    # 2B. Optional Multi-Preset std Sensitivity Comparison
    std_preset_sensitivity: Dict[str, Any] = {}
    parsed_presets = parse_std_presets(args.std_presets)
    if parsed_presets:
        all_presets = [("raw (1.0/1.0)", 1.0, 1.0), ("eval_unsupervised", obs_std_rgb, obs_std_phys)] + parsed_presets
        for pname, s_r, s_p in all_presets:
            ev = eval_rule(
                rows,
                lambda r, sr=s_r, sp=s_p: 0.5 * sigmoid(r["z_rgb"] / sr) + 0.5 * sigmoid(r["z_phys"] / sp),
                lambda r, sr=s_r, sp=s_p: (r["z_rgb"] / sr + r["z_phys"] / sp) > 0.0,
                ds_order,
            )
            std_preset_sensitivity[pname] = {
                "std_rgb": round(s_r, 4),
                "std_phys": round(s_p, 4),
                "ratio": round(s_r / s_p, 4),
                "all_w_acc": ev["all_w_acc"],
                "all_macro_fpr": ev["all_macro_fpr"],
                "all_macro_auroc": ev["all_macro_auroc"],
                "c7_w_acc": ev["c7_w_acc"],
                "nc1_w_acc": ev["nc1_w_acc"],
                "c6_macro_fpr": ev["c6_macro_fpr"],
                "c6_macro_auroc": ev["c6_macro_auroc"],
                "diff_all_w_acc": ev["diff_all_w_acc"],
                "cocoglide_acc": ev["cocoglide_acc"],
            }

    # 3. Diffusion vs Traditional PS Slices
    trad_prefix = "Trad6" if is_exact_classic7 else "Trad"
    diff_prefix = "CocoGlide" if is_exact_classic7 else "Diffusion"
    slices = {
        f"{trad_prefix}_Q2_FP (AU: RGB wrong, Phys right)": feat_summary([r for r in trad_rows if r["quadrant"] == "Q2_FP"]),
        f"{diff_prefix}_Q3_FN (TP: RGB right, Phys misses Diffusion)": feat_summary([r for r in diff_rows if r["quadrant"] == "Q3_FN"]),
        f"{trad_prefix}_Q3_FN (TP: RGB right, Phys misses PS)": feat_summary([r for r in trad_rows if r["quadrant"] == "Q3_FN"]),
        f"{diff_prefix}_Q2_FP (AU: RGB wrong, Phys right)": feat_summary([r for r in diff_rows if r["quadrant"] == "Q2_FP"]),
        f"{trad_prefix}_Q2_FN (TP: RGB misses, Phys right)": feat_summary([r for r in trad_rows if r["quadrant"] == "Q2_FN"]),
        f"{diff_prefix}_Q2_FN (TP: RGB misses, Phys right)": feat_summary([r for r in diff_rows if r["quadrant"] == "Q2_FN"]),
        f"{trad_prefix}_Q3_FP (AU: RGB right, Phys wrong)": feat_summary([r for r in trad_rows if r["quadrant"] == "Q3_FP"]),
        f"{diff_prefix}_Q3_FP (AU: RGB right, Phys wrong)": feat_summary([r for r in diff_rows if r["quadrant"] == "Q3_FP"]),
    }

    # 4. Leakage-Free Endogenous Feature Buckets on Disagreement Samples (Q2 + Q3)
    # File Format (file_ext/is_jpeg) & Native Resolution are intentionally excluded to prevent leakage.
    dis_rows = [r for r in rows if r["quadrant"] in ("Q2_FP", "Q2_FN", "Q3_FP", "Q3_FN")]
    buckets = {
        "By Aligned Confidence Gap |p_rgb_tilde - p_phys_tilde|": bucket_disagreements(
            dis_rows,
            lambda r: "< 0.25" if r["abs_p_tilde_diff"] < 0.25 else ("0.25 - 0.50" if r["abs_p_tilde_diff"] < 0.50 else ">= 0.50"),
            ["< 0.25", "0.25 - 0.50", ">= 0.50"],
        ),
        "By Physical Heatmap m_max": bucket_disagreements(
            dis_rows,
            lambda r: "flat (< 0.25)" if r["m_max"] < 0.25 else ("mid (0.25 - 0.75)" if r["m_max"] < 0.75 else "strong (>= 0.75)"),
            ["flat (< 0.25)", "mid (0.25 - 0.75)", "strong (>= 0.75)"],
        ),
        "By Physical Peak-to-Noise Ratio": bucket_disagreements(
            dis_rows,
            lambda r: "< 5" if r["peak_to_noise"] < 5.0 else ("5 - 20" if r["peak_to_noise"] < 20.0 else ">= 20"),
            ["< 5", "5 - 20", ">= 20"],
        ),
        "By Spatial Box Contrast (in_box_mean - out_box_mean, valid non-fullframe boxes only)": bucket_disagreements(
            [r for r in dis_rows if r["box_contrast"] is not None],
            lambda r: "<= 0.00 (no phys inside box)" if r["box_contrast"] <= 0.0 else ("0.00 - 0.15 (weak)" if r["box_contrast"] < 0.15 else ">= 0.15 (strong overlap)"),
            ["<= 0.00 (no phys inside box)", "0.00 - 0.15 (weak)", ">= 0.15 (strong overlap)"],
        ),
    }

    # 5. Residual Error Battlefield after Aligned 0.5/0.5
    residual_battlefield = summarize_residual_battlefield(
        trad_rows, diff_rows, trad_prefix=trad_prefix, diff_prefix=diff_prefix
    )

    report = {
        "tag": args.tag,
        "rgb_json": args.rgb_json,
        "phys_json": args.phys_json,
        "datasets": ds_order,
        "total_n": len(rows),
        "logit_scale_stats": scale_stats,
        "quadrants": {"per_dataset": quad_per_ds, "aggregates": quad_agg},
        "rule_baselines": rule_baselines,
        "std_preset_sensitivity": std_preset_sensitivity,
        "cocoglide_vs_trad_slices": slices,
        "endogenous_disagreement_buckets": buckets,
        "residual_battlefield": residual_battlefield,
    }

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    json_out = out_dir / f"dual_branch_audit_{args.tag}.json"
    md_out = out_dir / f"dual_branch_audit_{args.tag}.md"
    save_json(json_out, report)
    md_text = render_markdown(report)
    md_out.write_text(md_text, encoding="utf-8")

    print(md_text, flush=True)
    print(f"\n[SAVED] {json_out}\n[SAVED] {md_out}", flush=True)


if __name__ == "__main__":
    main()

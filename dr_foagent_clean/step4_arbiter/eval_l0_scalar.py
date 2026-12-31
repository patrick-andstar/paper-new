#!/usr/bin/env python3
"""Step 4A (L0): Leakage-free scalar-only meta-classifier baseline on disagreement routing D.

Evaluates L2 LogisticRegression and shallow GBDT (max_depth=2) using strictly endogenous
features (zero file_ext / is_jpeg / resolution / dataset_name) under:
  1. Stratified 5-Fold CV across Classic-7 disagreements
  2. Leave-One-Dataset-Out (LODO) CV across Classic-7 datasets
Consistent samples (Q1/Q4) bypass directly with Aligned Score Avg (0.5/0.5), matching
the exact routing protocol of VLM Agent-Arbiter.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

CLEAN_ROOT = Path("/root/autodl-tmp/dr_foagent_clean")
STEP0_ROOT = CLEAN_ROOT / "step0_anchors"
STEP4_ROOT = CLEAN_ROOT / "step4_arbiter"

sys.path.insert(0, str(CLEAN_ROOT / "common"))
sys.path.insert(0, str(CLEAN_ROOT / "step2_synergy_audit"))

from audit_dual_branch_quadrants import (  # noqa: E402
    DIFFUSION_DATASETS,
    PAPER_C7_WACC,
    TRADITIONAL_6,
    compute_box_pm_contrast,
)
from metrics_and_io import (  # noqa: E402
    CLASSIC6_BAL,
    CLASSIC7,
    NON_CASIA1_6,
    aggregate_suite,
    compute_image_metrics,
    save_json,
    sigmoid,
)

FEATURE_NAMES = [
    "a_rgb_tilde",
    "b_phys_tilde",
    "z_sum",
    "abs_z_diff",
    "dir_rgb_fake",
    "m_max",
    "m_p95",
    "m_mean",
    "area_gt05",
    "log1p_p2n",
    "delta",
    "delta_na_flag",
]


def load_rows(rgb_json: Path, phys_json: Path, manifest_json: Path) -> Tuple[List[Dict[str, Any]], float, float]:
    rgb_recs = {r["idx"]: r for r in json.loads(rgb_json.read_text(encoding="utf-8"))}
    phys_recs = {r["idx"]: r for r in json.loads(phys_json.read_text(encoding="utf-8"))}
    manifest = json.loads(manifest_json.read_text(encoding="utf-8"))

    zr_all = np.asarray([float(rgb_recs[m["idx"]]["z_rgb_exact"]) for m in manifest], dtype=np.float64)
    zp_all = np.asarray([float(phys_recs[m["idx"]]["z_mmf_v1"]) for m in manifest], dtype=np.float64)
    std_rgb = float(np.std(zr_all))
    std_phys = float(np.std(zp_all))

    rows: List[Dict[str, Any]] = []
    for m in manifest:
        idx = m["idx"]
        rr, pr = rgb_recs[idx], phys_recs[idx]
        z_rgb = float(rr["z_rgb_exact"])
        z_phys = float(pr["z_mmf_v1"])
        a = z_rgb / std_rgb
        b = z_phys / std_phys
        rgb_pred = z_rgb > 0.0
        phys_pred = z_phys > 0.0
        eff_boxes = (rr.get("pred_boxes") or []) if rgb_pred else []
        box_info = compute_box_pm_contrast(eff_boxes, pr["pm128_path"])
        bc = box_info["box_contrast"]
        delta_na = 1.0 if bc is None else 0.0
        delta_val = 0.0 if bc is None else float(bc)

        feat = [
            a,
            b,
            a + b,
            abs(a - b),
            1.0 if rgb_pred else 0.0,
            float(pr["m_max"]),
            float(pr["m_p95"]),
            float(pr["m_mean"]),
            float(pr["area_gt05"]),
            math.log1p(min(float(pr["peak_to_noise"]), 500.0)),
            delta_val,
            delta_na,
        ]
        rows.append(
            {
                "idx": idx,
                "dataset": m["dataset"],
                "gt_fake": bool(m["gt_fake"]),
                "is_disagreement": rgb_pred != phys_pred,
                "aligned_score": float(0.5 * sigmoid(a) + 0.5 * sigmoid(b)),
                "aligned_pred": bool((a + b) > 0.0),
                "feat": feat,
            }
        )
    return rows, std_rgb, std_phys


def eval_full_flow(rows: List[Dict[str, Any]], scores: np.ndarray, preds: np.ndarray) -> Dict[str, Any]:
    by_ds: Dict[str, List[int]] = {}
    for i, r in enumerate(rows):
        by_ds.setdefault(r["dataset"], []).append(i)
    per_ds: Dict[str, Dict[str, Any]] = {}
    for ds in CLASSIC7:
        idxs = by_ds.get(ds, [])
        if not idxs:
            continue
        gts = [rows[i]["gt_fake"] for i in idxs]
        per_ds[ds] = compute_image_metrics(gts, probs=scores[idxs].tolist(), preds=preds[idxs].tolist())
    c7 = aggregate_suite(per_ds, CLASSIC7)
    nc1 = aggregate_suite(per_ds, NON_CASIA1_6)
    c6 = aggregate_suite(per_ds, CLASSIC6_BAL)
    t6 = aggregate_suite(per_ds, TRADITIONAL_6)
    cg = per_ds.get("cocoglide", {})
    dis_idxs = [i for i, r in enumerate(rows) if r["is_disagreement"]]
    dis_acc = float(np.mean([bool(preds[i]) == rows[i]["gt_fake"] for i in dis_idxs]))
    return {
        "c7_w_acc": c7["W_ACC"],
        "nc1_w_acc": nc1["W_ACC"],
        "c6_macro_fpr": c6["Macro_FPR"],
        "c6_macro_auroc": c6["Macro_AUROC"],
        "trad6_w_acc": t6["W_ACC"],
        "cocoglide_acc": cg.get("ACC"),
        "cocoglide_fpr": cg.get("FPR"),
        "cocoglide_fnr": cg.get("FNR"),
        "disagreement_acc": round(dis_acc, 4),
        "per_dataset": per_ds,
    }


def make_models(seed: int):
    return {
        "L2_LogReg (C=1.0)": lambda: make_pipeline(
            StandardScaler(), LogisticRegression(C=1.0, max_iter=1000, random_state=seed)
        ),
        "L2_LogReg_Bal (C=0.5)": lambda: make_pipeline(
            StandardScaler(),
            LogisticRegression(C=0.5, class_weight="balanced", max_iter=1000, random_state=seed),
        ),
        "Shallow_GBDT (depth=2, n=50)": lambda: GradientBoostingClassifier(
            max_depth=2, n_estimators=50, learning_rate=0.05, subsample=0.8, random_state=seed
        ),
    }


def run_cv_suite(rows: List[Dict[str, Any]], seed: int = 42) -> Dict[str, Any]:
    n = len(rows)
    base_scores = np.asarray([r["aligned_score"] for r in rows], dtype=np.float64)
    base_preds = np.asarray([r["aligned_pred"] for r in rows], dtype=bool)
    dis_idx = np.asarray([i for i, r in enumerate(rows) if r["is_disagreement"]], dtype=np.int64)
    X_dis = np.asarray([rows[i]["feat"] for i in dis_idx], dtype=np.float64)
    y_dis = np.asarray([int(rows[i]["gt_fake"]) for i in dis_idx], dtype=np.int64)
    ds_dis = np.asarray([rows[i]["dataset"] for i in dis_idx])

    out: Dict[str, Any] = {}
    out["Aligned_0.5_0.5 (Baseline)"] = eval_full_flow(rows, base_scores, base_preds)

    # 1. Stratified 5-Fold CV on disagreements
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    for mname, factory in make_models(seed).items():
        oof_p = np.zeros(len(dis_idx), dtype=np.float64)
        for tr, va in skf.split(X_dis, y_dis):
            clf = factory()
            clf.fit(X_dis[tr], y_dis[tr])
            oof_p[va] = clf.predict_proba(X_dis[va])[:, 1]
        scores = base_scores.copy()
        preds = base_preds.copy()
        scores[dis_idx] = oof_p
        preds[dis_idx] = oof_p >= 0.5
        out[f"5Fold | {mname}"] = eval_full_flow(rows, scores, preds)

    # 2. Leave-One-Dataset-Out (LODO) CV across Classic-7
    for mname, factory in make_models(seed).items():
        oof_p = np.zeros(len(dis_idx), dtype=np.float64)
        for held_ds in CLASSIC7:
            va = np.where(ds_dis == held_ds)[0]
            tr = np.where(ds_dis != held_ds)[0]
            if len(va) == 0:
                continue
            clf = factory()
            clf.fit(X_dis[tr], y_dis[tr])
            oof_p[va] = clf.predict_proba(X_dis[va])[:, 1]
        scores = base_scores.copy()
        preds = base_preds.copy()
        scores[dis_idx] = oof_p
        preds[dis_idx] = oof_p >= 0.5
        out[f"LODO  | {mname}"] = eval_full_flow(rows, scores, preds)

    return out


def format_table(tag: str, res: Dict[str, Any], n_dis: int) -> str:
    base_acc = res["Aligned_0.5_0.5 (Baseline)"]["c7_w_acc"]
    lines = [
        f"# Step 4A (L0) Scalar-Only Arbiter Baseline [{tag}] (N=4,148, Routed D={n_dis})",
        "",
        "> Strictly endogenous features only (no file_ext, no resolution, no dataset_name). Consistent Q1/Q4 bypass unchanged.",
        "",
        "| Model | Classic-7 W_ACC | vs Aligned | vs Paper 85.05% | Non-CASIA1 W_ACC | C6 Macro FPR | C6 AUROC | Trad-6 W_ACC | CocoGlide ACC (FPR/FNR) | Disagreement ACC |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for name, m in res.items():
        cg = f"{m['cocoglide_acc']*100:.2f}% ({m['cocoglide_fpr']*100:.2f}%/{m['cocoglide_fnr']*100:.2f}%)"
        lines.append(
            f"| {name} | **{m['c7_w_acc']*100:.2f}%** | {(m['c7_w_acc']-base_acc)*100:+.2f}% | "
            f"{(m['c7_w_acc']-PAPER_C7_WACC)*100:+.2f}% | {m['nc1_w_acc']*100:.2f}% | "
            f"{m['c6_macro_fpr']*100:.2f}% | {m['c6_macro_auroc']:.4f} | {m['trad6_w_acc']*100:.2f}% | "
            f"{cg} | {m['disagreement_acc']*100:.2f}% |"
        )
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rgb-json", required=True)
    ap.add_argument("--phys-json", default=str(STEP0_ROOT / "frozen_mmfusion_v1_classic7.json"))
    ap.add_argument("--manifest", default=str(STEP0_ROOT / "classic7_manifest.json"))
    ap.add_argument("--tag", required=True)
    ap.add_argument("--out-dir", default=str(STEP4_ROOT / "l0_scalar"))
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    rows, std_rgb, std_phys = load_rows(Path(args.rgb_json), Path(args.phys_json), Path(args.manifest))
    n_dis = sum(1 for r in rows if r["is_disagreement"])
    res = run_cv_suite(rows, seed=args.seed)
    md = format_table(args.tag, res, n_dis)
    print("\n" + md + "\n", flush=True)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    save_json(
        out_dir / f"l0_scalar_{args.tag}.json",
        {
            "tag": args.tag,
            "features": FEATURE_NAMES,
            "std_rgb": round(std_rgb, 4),
            "std_phys": round(std_phys, 4),
            "n_disagreements": n_dis,
            "results": res,
        },
    )
    (out_dir / f"l0_scalar_{args.tag}.md").write_text(md + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()

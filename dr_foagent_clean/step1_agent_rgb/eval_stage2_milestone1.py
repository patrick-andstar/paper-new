#!/usr/bin/env python3
"""Milestone 1 Complete Evaluation Suite for Stage-2 Calibrated Agent-RGB.

Given a Stage-2 PEFT adapter checkpoint selected strictly on held-out in-domain val + AutoSplice LOSO:
  1. Exports standalone merged HF/vLLM checkpoint (verifying Aligner L2 diff > 0).
  2. Runs full single-turn evaluation (`eval_agent_rgb_singleturn.py` subprocess) on:
       - Classic-7 (4,148): vLLM boxes + HF exact z_rgb
       - Sentinel-800 (NIST16_s300 + Official HF 832x SID-500 [AU=JPG95, TP=PNG]): vLLM boxes + HF exact z_rgb
  3. Checks `valid_box_rate_on_pred_fake` on Classic-7:
       - If >= 0.990: keeps unified single merged weight for both classification & localization!
       - If <  0.990: automatically constructs decoupled classification-localization JSON
         (Stage-2 HF exact z_rgb primary judge + `md_step200` vLLM boxes, clearing ghost boxes when HF=real).
  4. Runs Classic-7 dual-branch audit (`audit_dual_branch_quadrants.py`) against frozen MMFusion v1.
  5. Evaluates Clean Symmetric `832 PNG` SID-500 (`native_sidset_s500_png832_manifest.json`) + `AutoSplice`
     via HF exact 1-step prefill, and computes dual-branch Aligned 0.5/0.5 + Q4-FN for BOTH SID-500 protocols
     plus exact Full-9 weighted estimates vs ForgeryVCR Table 1 (82.32%).
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np

os.environ.setdefault("MAX_PIXELS", "1003520")

CLEAN_ROOT = Path("/root/autodl-tmp/dr_foagent_clean")
STEP1_ROOT = CLEAN_ROOT / "step1_agent_rgb"
STEP2_ROOT = CLEAN_ROOT / "step2_synergy_audit"
SID_PROBE_DIR = CLEAN_ROOT / "step3_phase2_cache/native_sidset_s500_probe"
PYTHON_BIN = "/root/autodl-tmp/envs/forgeryvcr/bin/python"

sys.path.insert(0, str(CLEAN_ROOT / "common"))
from extract_exact_z_rgb import extract_exact_z_rgb  # noqa: E402
from metrics_and_io import compute_image_metrics, save_json, sigmoid  # noqa: E402


def run_cmd(cmd: List[str], desc: str) -> None:
    print(f"\n=== [{desc}] ===\n$ {' '.join(cmd)}", flush=True)
    t0 = time.time()
    subprocess.run(cmd, check=True)
    print(f"=== [{desc} DONE in {time.time()-t0:.1f}s] ===", flush=True)


def sweep_opt(gts: List[bool], zs: List[float]) -> Tuple[float, float]:
    g = np.asarray(gts, dtype=bool)
    z = np.asarray(zs, dtype=np.float64)
    bt, ba = 0.0, 0.0
    for t in np.linspace(-8.0, 8.0, 129):
        acc = float(((z > t) == g).mean())
        if acc > ba or (abs(acc - ba) < 1e-12 and abs(t) < abs(bt)):
            ba, bt = acc, float(t)
    return round(bt, 3), round(ba, 4)


def summarize_solo(gts: List[bool], zs: List[float]) -> Dict[str, Any]:
    m = compute_image_metrics(gts, probs=[sigmoid(z) for z in zs], preds=[z > 0.0 for z in zs])
    au = [z for g, z in zip(gts, zs) if not g]
    tp = [z for g, z in zip(gts, zs) if g]
    mu_au = float(np.mean(au)) if au else 0.0
    mu_tp = float(np.mean(tp)) if tp else 0.0
    ot, oa = sweep_opt(gts, zs)
    return {
        "n": len(gts),
        "ACC": m["ACC"],
        "FPR": m["FPR"],
        "FNR": m["FNR"],
        "AUROC": m["AUROC"],
        "z_au_mean": round(mu_au, 4),
        "z_tp_mean": round(mu_tp, 4),
        "z_mid": round(0.5 * (mu_au + mu_tp), 4),
        "z_sep": round(mu_tp - mu_au, 4),
        "opt_t": ot,
        "opt_acc": oa,
    }


def eval_dual_sid500(sid_rows: List[Dict[str, Any]], z_by_idx: Dict[int, float], std_rgb: float, std_phys: float) -> Dict[str, Any]:
    phys_list = json.loads((SID_PROBE_DIR / "frozen_mmfusion_v1_native_sidset_s500.json").read_text(encoding="utf-8"))
    phys_by = {int(r["idx"]): float(r["z_mmf_v1"]) for r in phys_list}
    gts, probs, preds = [], [], []
    quads = Counter()
    for r in sid_rows:
        i = int(r["idx"])
        gt = bool(r["gt_fake"])
        zr = z_by_idx[i]
        zp = phys_by[i]
        rp, pp = zr > 0.0, zp > 0.0
        a, b = zr / std_rgb, zp / std_phys
        gts.append(gt)
        probs.append(0.5 * sigmoid(a) + 0.5 * sigmoid(b))
        preds.append((a + b) > 0.0)
        if rp == gt and pp == gt:
            quads["Q1"] += 1
        elif rp != gt and pp == gt:
            quads["Q2_FN" if gt else "Q2_FP"] += 1
        elif rp == gt and pp != gt:
            quads["Q3_FN" if gt else "Q3_FP"] += 1
        else:
            quads["Q4_FN" if gt else "Q4_FP"] += 1
    m = compute_image_metrics(gts, probs=probs, preds=preds)
    return {
        "aligned_acc": m["ACC"],
        "aligned_fpr": m["FPR"],
        "aligned_fnr": m["FNR"],
        "aligned_auroc": m["AUROC"],
        "quads": dict(quads),
        "oracle_acc": round((len(gts) - quads["Q4_FN"] - quads["Q4_FP"]) / len(gts), 4),
    }


def build_decoupled_classic7(stage2_merged_path: Path, md200_merged_path: Path, out_path: Path) -> Dict[str, Any]:
    """Use Stage-2 HF exact z_rgb as classifier + md_step200 vLLM boxes for localization (ghost-box cleared)."""
    s2 = json.loads(stage2_merged_path.read_text(encoding="utf-8"))
    md = {int(r["idx"]): r for r in json.loads(md200_merged_path.read_text(encoding="utf-8"))}
    decoupled = []
    n_pred_fake = n_boxed = n_ghost = 0
    for r in s2:
        idx = int(r["idx"])
        mr = md[idx]
        hf_pred = bool(r["z_rgb_exact"] > 0.0)
        nr = dict(r)
        if hf_pred:
            n_pred_fake += 1
            boxes = mr.get("pred_boxes", [])
            has_box = bool(mr.get("has_valid_box", False))
            area = float(mr.get("box_area_frac", 0.0))
            box_src = "md_step200_decoupled"
            if not has_box and r.get("has_valid_box", False):
                # Fallback to Stage-2's own box if md_step200 predicted real and had no box
                boxes = r.get("pred_boxes", [])
                has_box = True
                area = float(r.get("box_area_frac", 0.0))
                box_src = "stage2_fallback_box"
            nr["pred_boxes"] = boxes
            nr["has_valid_box"] = has_box
            nr["box_area_frac"] = area
            nr["is_fullframe_box"] = bool(has_box and area >= 0.95)
            nr["box_source"] = box_src
            if has_box:
                n_boxed += 1
        else:
            if mr.get("has_valid_box", False):
                n_ghost += 1
            nr["pred_boxes"] = []
            nr["has_valid_box"] = False
            nr["box_area_frac"] = 0.0
            nr["is_fullframe_box"] = False
            nr["box_source"] = "cleared_hf_real"
        decoupled.append(nr)
    save_json(out_path, decoupled)
    return {
        "n_pred_fake": n_pred_fake,
        "n_boxed": n_boxed,
        "valid_box_rate_on_pred_fake": round(n_boxed / max(1, n_pred_fake), 4),
        "ghost_cleared": n_ghost,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-model", default=str(STEP1_ROOT / "merged_ckpts_multidomain/md_step200"))
    ap.add_argument("--adapter-dir", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--merged-dir", required=True)
    ap.add_argument("--keep-merged", action="store_true", help="Keep standalone merged weights after eval")
    args = ap.parse_args()

    merged_dir = Path(args.merged_dir)
    eval_dir = STEP1_ROOT / "eval_runs" / args.tag
    eval_dir.mkdir(parents=True, exist_ok=True)

    # 1. Export standalone merged checkpoint
    if not (merged_dir / "config.json").is_file():
        run_cmd(
            [
                PYTHON_BIN,
                str(STEP1_ROOT / "train_agent_rgb_stage2_calib.py"),
                "--model-path",
                args.base_model,
                "--export-adapter",
                args.adapter_dir,
                "--out-dir",
                str(merged_dir),
            ],
            "Export Merged Stage-2 Checkpoint",
        )

    # 2. Run standard single-turn eval on Classic-7 + Sentinel-800 (vLLM + HF exact z_rgb)
    run_cmd(
        [
            PYTHON_BIN,
            str(STEP1_ROOT / "eval_agent_rgb_singleturn.py"),
            "--model-path",
            str(merged_dir),
            "--tag",
            args.tag,
        ],
        f"Eval Classic-7 & Sentinel-800 ({args.tag})",
    )

    c7_sum = json.loads((eval_dir / "classic7_summary.json").read_text(encoding="utf-8"))
    s8_sum = json.loads((eval_dir / "sentinel800_summary.json").read_text(encoding="utf-8"))
    box_rate = float(c7_sum["bbox_stats_overall"]["valid_box_rate_on_pred_fake"] or 0.0)
    fmt_rate = float(c7_sum["format_valid_rate"])

    localization_mode = "unified_single_weight"
    decoupled_stats = None
    c7_for_audit = eval_dir / "classic7_merged.json"
    if box_rate < 0.990 or fmt_rate < 0.990:
        print(
            f"[DECOUPLE TRIGGERED] Unified merged box_rate={box_rate:.4f}, format={fmt_rate:.4f} < 0.990 -> "
            f"activating decoupled classification-localization head (Stage-2 HF z_rgb + md_step200 vLLM boxes)!",
            flush=True,
        )
        localization_mode = "decoupled_head_md200_boxes"
        dec_path = eval_dir / "classic7_merged_decoupled.json"
        decoupled_stats = build_decoupled_classic7(
            eval_dir / "classic7_merged.json",
            STEP1_ROOT / "eval_runs/md_step200/classic7_merged.json",
            dec_path,
        )
        c7_for_audit = dec_path

    # 3. Run Classic-7 dual-branch audit against frozen MMFusion v1
    audit_tag = f"step3a_v3_{args.tag}"
    run_cmd(
        [
            PYTHON_BIN,
            str(STEP2_ROOT / "audit_dual_branch_quadrants.py"),
            "--rgb-json",
            str(c7_for_audit),
            "--phys-json",
            str(CLEAN_ROOT / "step3_phase2_cache/classic7_phys/frozen_mmfusion_v1_classic7.json"),
            "--tag",
            audit_tag,
        ],
        f"Dual-Branch Audit Classic-7 ({audit_tag})",
    )
    c7_audit = json.loads((STEP2_ROOT / f"dual_branch_audit_{audit_tag}.json").read_text(encoding="utf-8"))
    std_rgb = float(c7_audit["logit_scale_stats"]["std_rgb_used"])
    std_phys = float(c7_audit["logit_scale_stats"]["std_phys_used"])

    # 4. Run HF exact 1-step prefill on Clean Symmetric 832 PNG SID-500 + AutoSplice LOSO dev
    sid_png_manifest = json.loads((SID_PROBE_DIR / "native_sidset_s500_png832_manifest.json").read_text(encoding="utf-8"))
    pool_all = json.loads((STEP1_ROOT / "stage2_calib_v3/stage2_pool_v3_final.json").read_text(encoding="utf-8"))
    autosplice_rows = [r for r in pool_all if r["role"] == "dev_loso"]

    extra_items = [
        {"idx": int(r["idx"]), "dataset": "sid500_png832", "img_832_path": r["img_832_path"]} for r in sid_png_manifest
    ] + [
        {"idx": 200000 + int(r["idx"]), "dataset": "autosplice_dev", "img_832_path": r["img_832_path"]} for r in autosplice_rows
    ]
    extra_res = extract_exact_z_rgb(str(merged_dir), extra_items, batch_size=32)
    ez_by = {int(x["idx"]): float(x["z_rgb_exact"]) for x in extra_res}

    # Protocol 2 (Symmetric 832 PNG SID-500)
    sid_png_z_map = {int(r["idx"]): ez_by[int(r["idx"])] for r in sid_png_manifest}
    sid_png_solo = summarize_solo([bool(r["gt_fake"]) for r in sid_png_manifest], [sid_png_z_map[int(r["idx"])] for r in sid_png_manifest])
    sid_png_dual = eval_dual_sid500(sid_png_manifest, sid_png_z_map, std_rgb, std_phys)

    # Protocol 1 (Official HF 832x SID-500: AU=JPG95, TP=PNG) from sentinel800_merged.json mapped by stem
    s8_merged = json.loads((eval_dir / "sentinel800_merged.json").read_text(encoding="utf-8"))
    s8_sid_by_stem = {Path(r["img_832_path"]).stem: float(r["z_rgb_exact"]) for r in s8_merged if r["dataset"] == "sid_set_s500"}
    sid_hf_z_map = {int(r["idx"]): s8_sid_by_stem[r["stem"]] for r in sid_png_manifest}
    sid_hf_solo = summarize_solo([bool(r["gt_fake"]) for r in sid_png_manifest], [sid_hf_z_map[int(r["idx"])] for r in sid_png_manifest])
    sid_hf_dual = eval_dual_sid500(sid_png_manifest, sid_hf_z_map, std_rgb, std_phys)

    # AutoSplice LOSO dev
    as_solo = summarize_solo([bool(r["gt_fake"]) for r in autosplice_rows], [ez_by[200000 + int(r["idx"])] for r in autosplice_rows])

    # Exact Full-9 weighted estimates (vs ForgeryVCR Table 1 exact weighted = 82.32%)
    al_key = "Aligned Score Avg (0.5/0.5, eq. Max-Conf/Logit 0.5)"
    al_blk = c7_audit["rule_baselines"][al_key]
    c7_aligned_acc = float(al_blk["c7_w_acc"])
    c6_aligned_fpr = float(al_blk["c6_macro_fpr"])
    c6_aligned_auc = float(al_blk["c6_macro_auroc"])
    q_c7 = c7_audit["quadrants"]["aggregates"]["classic7"]
    nist_solo_acc = float(s8_sum["per_dataset"]["nist16_s300"]["ACC"])
    full9_official_hf_est = round((4148 * c7_aligned_acc + 1440 * nist_solo_acc + 20000 * sid_hf_dual["aligned_acc"]) / 25588.0, 4)
    full9_sym_png_est = round((4148 * c7_aligned_acc + 1440 * nist_solo_acc + 20000 * sid_png_dual["aligned_acc"]) / 25588.0, 4)

    # Save canonical per-sample native SID-500 PNG832 exact logits for this checkpoint
    save_json(
        eval_dir / "native_sidset_s500_png832_exact.json",
        [
            {
                "idx": int(r["idx"]),
                "stem": r["stem"],
                "gt_fake": bool(r["gt_fake"]),
                "file_ext": r["file_ext"],
                "z_rgb_exact": round(sid_png_z_map[int(r["idx"])], 6),
            }
            for r in sid_png_manifest
        ],
    )

    report = {
        "tag": args.tag,
        "adapter_dir": args.adapter_dir,
        "merged_dir": str(merged_dir),
        "localization_mode": localization_mode,
        "unified_vllm_format_valid": fmt_rate,
        "unified_vllm_box_rate_on_pred_fake": box_rate,
        "decoupled_box_stats": decoupled_stats,
        "std_rgb_c7": std_rgb,
        "std_phys_c7": std_phys,
        "classic7": {
            "solo_w_acc": c7_sum["weighted"]["W_ACC"],
            "solo_non_casia1_w_acc": c7_sum["non_casia1_6"]["W_ACC"],
            "solo_c6_macro_fpr": c7_sum["classic6_bal"]["Macro_FPR"],
            "solo_c6_macro_auroc": c7_sum["classic6_bal"]["Macro_AUROC"],
            "aligned_w_acc": c7_aligned_acc,
            "aligned_c6_macro_fpr": c6_aligned_fpr,
            "aligned_c6_macro_auroc": c6_aligned_auc,
            "oracle_acc": q_c7["oracle_acc"],
            "q4_fn": q_c7["Q4_FN"],
            "q4_fp": q_c7["Q4_FP"],
        },
        "nist16_s300_solo": s8_sum["per_dataset"]["nist16_s300"],
        "autosplice_loso_dev": as_solo,
        "sid500_protocol1_official_hf_832x": {
            "solo": sid_hf_solo,
            "dual_branch_aligned": sid_hf_dual,
        },
        "sid500_protocol2_symmetric_832_png": {
            "solo": sid_png_solo,
            "dual_branch_aligned": sid_png_dual,
        },
        "full9_weighted_estimates_vs_paper_8232": {
            "paper_table1_exact": 0.8232,
            "protocol1_official_hf_est": full9_official_hf_est,
            "protocol2_symmetric_png_est": full9_sym_png_est,
        },
    }
    save_json(eval_dir / "milestone1_full_report.json", report)
    print("\n================ MILESTONE 1 FULL EVALUATION REPORT ================", flush=True)
    print(json.dumps(report, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()

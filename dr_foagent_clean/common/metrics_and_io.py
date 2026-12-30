#!/usr/bin/env python3
"""Unified metrics, response parsing, and summary formatting for DR-FoAgent clean branch."""

from __future__ import annotations

import json
import math
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

FORGERYVCR_EVAL_DIR = "/root/autodl-tmp/ForgeryVCR/eval"
if FORGERYVCR_EVAL_DIR not in sys.path:
    sys.path.insert(0, FORGERYVCR_EVAL_DIR)

from evaluate import parse_model_response_strict  # noqa: E402

CLASSIC7 = [
    "casia1",
    "coverage",
    "cocoglide",
    "columbia",
    "dso",
    "korus",
    "in_the_wild",
]
NON_CASIA1_6 = [
    "coverage",
    "cocoglide",
    "columbia",
    "dso",
    "korus",
    "in_the_wild",
]
CLASSIC6_BAL = [
    "casia1",
    "coverage",
    "cocoglide",
    "columbia",
    "dso",
    "korus",
]
SENTINEL800 = ["nist16_s300", "sid_set_s500"]

# ForgeryVCR paper Table 1 (arXiv:2602.14098v2) published image-level results
FORGERYVCR_TABLE1: Dict[str, Dict[str, float]] = {
    "casia1":       {"ACC": 0.9180, "Class_F1": 0.9193, "n": 1720},
    "coverage":     {"ACC": 0.7800, "Class_F1": 0.7963, "n": 200},
    "cocoglide":    {"ACC": 0.7842, "Class_F1": 0.7835, "n": 1024},
    "columbia":     {"ACC": 0.8953, "Class_F1": 0.9045, "n": 363},
    "dso":          {"ACC": 0.8550, "Class_F1": 0.8497, "n": 200},
    "korus":        {"ACC": 0.6909, "Class_F1": 0.6284, "n": 440},
    "in_the_wild":  {"ACC": 0.9453, "Class_F1": 0.9719, "n": 201},
    "nist16_s300":  {"ACC": 0.7556, "Class_F1": 0.7271, "n": 1440},
    "sid_set_s500": {"ACC": 0.8224, "Class_F1": 0.7887, "n": 20000},
}


def sigmoid(x: float) -> float:
    x = max(-60.0, min(60.0, float(x)))
    return 1.0 / (1.0 + math.exp(-x))


def compute_auroc(gts: Sequence[int], scores: Sequence[float]) -> Optional[float]:
    y = np.asarray(gts, dtype=np.int64)
    s = np.asarray(scores, dtype=np.float64)
    n_pos = int((y == 1).sum())
    n_neg = int((y == 0).sum())
    if n_pos == 0 or n_neg == 0:
        return None
    order = np.argsort(s, kind="mergesort")
    s_sorted = s[order]
    y_sorted = y[order]
    n = len(s_sorted)
    ranks = np.empty(n, dtype=np.float64)
    i = 0
    while i < n:
        j = i + 1
        while j < n and s_sorted[j] == s_sorted[i]:
            j += 1
        avg_rank = 0.5 * (i + 1 + j)
        ranks[i:j] = avg_rank
        i = j
    sum_pos_ranks = ranks[y_sorted == 1].sum()
    auc = (sum_pos_ranks - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)
    return float(auc)


def compute_ece(gts: Sequence[int], probs: Sequence[float], n_bins: int = 15) -> float:
    y = np.asarray(gts, dtype=np.float64)
    p = np.clip(np.asarray(probs, dtype=np.float64), 0.0, 1.0)
    if len(y) == 0:
        return 0.0
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for b in range(n_bins):
        lo, hi = bins[b], bins[b + 1]
        if b == n_bins - 1:
            mask = (p >= lo) & (p <= hi)
        else:
            mask = (p >= lo) & (p < hi)
        cnt = int(mask.sum())
        if cnt == 0:
            continue
        acc_bin = float(y[mask].mean())
        conf_bin = float(p[mask].mean())
        ece += (cnt / len(y)) * abs(acc_bin - conf_bin)
    return float(ece)


def compute_image_metrics(
    gts: Sequence[int],
    probs: Optional[Sequence[float]] = None,
    preds: Optional[Sequence[int]] = None,
    thresh: float = 0.5,
) -> Dict[str, Any]:
    y = np.asarray([int(bool(g)) for g in gts], dtype=np.int64)
    if preds is not None:
        pred_arr = np.asarray([int(bool(x)) for x in preds], dtype=np.int64)
    elif probs is not None:
        pred_arr = (np.asarray(probs, dtype=np.float64) >= thresh).astype(np.int64)
    else:
        raise ValueError("Either probs or preds must be provided")

    n = int(len(y))
    n_tp = int((y == 1).sum())
    n_au = int((y == 0).sum())
    tp = int(((pred_arr == 1) & (y == 1)).sum())
    fp = int(((pred_arr == 1) & (y == 0)).sum())
    fn = int(((pred_arr == 0) & (y == 1)).sum())
    tn = int(((pred_arr == 0) & (y == 0)).sum())

    acc = float((tp + tn) / n) if n > 0 else 0.0
    f1 = float((2 * tp) / max(1, 2 * tp + fp + fn))
    fpr = float(fp / n_au) if n_au > 0 else None
    fnr = float(fn / n_tp) if n_tp > 0 else None

    auc = None
    ece = None
    if probs is not None:
        auc = compute_auroc(y, probs)
        ece = compute_ece(y, probs)

    return {
        "n": n,
        "n_tp": n_tp,
        "n_au": n_au,
        "TP": tp,
        "FP": fp,
        "TN": tn,
        "FN": fn,
        "ACC": round(acc, 4),
        "Class_F1": round(f1, 4),
        "FPR": round(fpr, 4) if fpr is not None else None,
        "FNR": round(fnr, 4) if fnr is not None else None,
        "AUROC": round(auc, 4) if auc is not None else None,
        "ECE": round(ece, 4) if ece is not None else None,
    }


def aggregate_suite(per_ds: Dict[str, Dict[str, Any]], ds_list: Sequence[str]) -> Dict[str, Any]:
    present = [d for d in ds_list if d in per_ds and per_ds[d]["n"] > 0]
    if not present:
        return {}
    total_n = sum(per_ds[d]["n"] for d in present)
    w_acc = sum(per_ds[d]["ACC"] * per_ds[d]["n"] for d in present) / total_n
    w_f1 = sum(per_ds[d]["Class_F1"] * per_ds[d]["n"] for d in present) / total_n
    macro_acc = float(np.mean([per_ds[d]["ACC"] for d in present]))
    macro_f1 = float(np.mean([per_ds[d]["Class_F1"] for d in present]))

    fprs = [per_ds[d]["FPR"] for d in present if per_ds[d].get("FPR") is not None]
    fnrs = [per_ds[d]["FNR"] for d in present if per_ds[d].get("FNR") is not None]
    aucs = [per_ds[d]["AUROC"] for d in present if per_ds[d].get("AUROC") is not None]
    eces = [per_ds[d]["ECE"] for d in present if per_ds[d].get("ECE") is not None]

    return {
        "datasets": present,
        "total_n": total_n,
        "W_ACC": round(float(w_acc), 4),
        "W_F1": round(float(w_f1), 4),
        "Macro_ACC": round(macro_acc, 4),
        "Macro_F1": round(macro_f1, 4),
        "Macro_FPR": round(float(np.mean(fprs)), 4) if fprs else None,
        "Macro_FNR": round(float(np.mean(fnrs)), 4) if fnrs else None,
        "Macro_AUROC": round(float(np.mean(aucs)), 4) if aucs else None,
        "Macro_ECE": round(float(np.mean(eces)), 4) if eces else None,
    }


def parse_forgeryvcr_response(response_text: str) -> Dict[str, Any]:
    text = response_text or ""
    pred_fake, pred_boxes = parse_model_response_strict(text)
    ans_matches = re.findall(r"<answer>(.*?)</answer>", text, re.DOTALL | re.IGNORECASE)
    format_valid = False
    if ans_matches:
        inner = ans_matches[-1].strip().lower()
        if any(
            k in inner
            for k in (
                "fake",
                "manipulated",
                "tampered",
                "forged",
                "altered",
                "real",
                "authentic",
                "genuine",
                "original",
            )
        ):
            format_valid = True
    tool_call_leak = bool(re.search(r"<tool_call>", text, re.IGNORECASE))
    return {
        "pred_fake": bool(pred_fake),
        "pred_boxes": pred_boxes,
        "format_valid": format_valid,
        "tool_call_leak": tool_call_leak,
    }


def save_json(path: Path | str, obj: Any) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp.replace(p)


def format_metrics_table(
    title: str,
    per_ds: Dict[str, Dict[str, Any]],
    ds_list: Sequence[str],
    ref_table: Optional[Dict[str, Dict[str, float]]] = None,
) -> str:
    lines = [f"### {title}", ""]
    header = "| Dataset | N | ACC | F1 | FPR | FNR | AUROC | ECE |"
    sep = "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"
    if ref_table is not None:
        header += " Ref ACC | Diff |"
        sep += " ---: | ---: |"
    lines.extend([header, sep])

    def _fmt(v: Any, pct: bool = True) -> str:
        if v is None:
            return "-"
        return f"{v*100:.2f}%" if pct else f"{v:.4f}"

    for d in ds_list:
        if d not in per_ds:
            continue
        m = per_ds[d]
        row = (
            f"| {d} | {m['n']} | {_fmt(m['ACC'])} | {_fmt(m['Class_F1'])} | "
            f"{_fmt(m['FPR'])} | {_fmt(m['FNR'])} | {_fmt(m['AUROC'], False)} | {_fmt(m['ECE'], False)} |"
        )
        if ref_table is not None:
            ref = ref_table.get(d, {}).get("ACC")
            diff = (m["ACC"] - ref) if ref is not None else None
            diff_s = f"{diff*100:+.2f}%" if diff is not None else "-"
            row += f" {_fmt(ref)} | {diff_s} |"
        lines.append(row)

    agg = aggregate_suite(per_ds, ds_list)
    if agg:
        row = (
            f"| **Weighted ({agg['total_n']})** | {agg['total_n']} | "
            f"**{_fmt(agg['W_ACC'])}** | **{_fmt(agg['W_F1'])}** | "
            f"{_fmt(agg['Macro_FPR'])} (Macro) | {_fmt(agg['Macro_FNR'])} (Macro) | {_fmt(agg['Macro_AUROC'], False)} | "
            f"{_fmt(agg['Macro_ECE'], False)} |"
        )
        if ref_table is not None:
            present_refs = [d for d in ds_list if d in per_ds and d in ref_table]
            if present_refs:
                ref_w = sum(ref_table[d]["ACC"] * per_ds[d]["n"] for d in present_refs) / sum(
                    per_ds[d]["n"] for d in present_refs
                )
                row += f" **{_fmt(ref_w)}** | **{(agg['W_ACC'] - ref_w)*100:+.2f}%** |"
            else:
                row += " - | - |"
        lines.append(row)
    return "\n".join(lines)

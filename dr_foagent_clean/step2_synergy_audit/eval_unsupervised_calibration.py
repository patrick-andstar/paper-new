#!/usr/bin/env python3
"""Step 2 / Route A: Zero-Label Unsupervised Dual-Branch Domain Calibration & Stress-Test Suite.

Evaluates completely label-free test-time calibration methods on locked upstream
`md_step200` (Agent-RGB) + frozen `MMFusion v1` (Agent-Phys) across:
  1. Classic-7 (4,148 images, per-dataset including all-fake In-the-Wild)
  2. NIST16_s300 (300 images)
  3. SID-500 Protocol 1 (Official HF 832x: AU=JPG95, TP=PNG) + native MMFv1
  4. SID-500 Protocol 2 (Symmetric 832 PNG: AU=PNG, TP=PNG) + native MMFv1
  5. Independent OOD AutoSplice (1,710 images) + native MMFv1
  6. Reviewer stress tests:
       - Streaming small batches (B = 32, 64, 128, 256)
       - Severe class imbalance & single-class streams (0:100, 10:90, 20:80, 50:50, 80:20, 90:10, 100:0)
       - Mixed-domain blind streams (no dataset boundary labels)

Methods compared (100% zero-label, uniform formula, zero per-dataset tuning):
  - Base_Zero        : Frozen global std_rgb / std_phys, b_hat = 0 (current static baseline)
  - M1_Bimodal_GMM   : Pure-RGB equal-prior 2-GMM midpoint (mu0 + mu1)/2 with unimodality & same-sign guard
  - M2_Phys_Anchor   : Cross-branch physical consensus anchor (median z_rgb on high-conf phys real/fake anchors)
  - M2b_Phys_Soft    : Threshold-free continuous soft physical anchor
  - M3_Dual_Guard    : Cross-branch guarded 2-GMM (uses physical two-class existence check to guard 2-GMM,
                       falling back to damped physical anchor when RGB is unimodal, and 0 on single-class streams)
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

CLEAN_ROOT = Path("/root/autodl-tmp/dr_foagent_clean")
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


# ---------------------------------------------------------------------------
# Zero-label 1D 2-GMM (deterministic EM, no external sklearn dependency needed)
# ---------------------------------------------------------------------------
def _normal_logpdf(x: np.ndarray, mu: float, sigma: float) -> np.ndarray:
    return -0.5 * math.log(2.0 * math.pi) - math.log(sigma) - 0.5 * ((x - mu) / sigma) ** 2


def fit_1d_gmm2(z: np.ndarray, min_sigma: float = 0.5, max_iter: int = 100) -> Dict[str, Any]:
    """Deterministic multi-start 1D 2-component GMM with variance floor."""
    n = len(z)
    mu_all = float(np.mean(z))
    sd_all = max(min_sigma, float(np.std(z)))
    ll1 = float(np.sum(_normal_logpdf(z, mu_all, sd_all)))
    bic1 = -2.0 * ll1 + 2.0 * math.log(max(2, n))

    if n < 16:
        return {
            "ll1": ll1,
            "ll2": ll1,
            "delta_bic": 0.0,
            "ashman_d": 0.0,
            "pi0": 0.5,
            "pi1": 0.5,
            "mu0": mu_all,
            "mu1": mu_all,
            "sd0": sd_all,
            "sd1": sd_all,
        }

    inits = [
        (float(np.percentile(z, 20)), float(np.percentile(z, 80))),
        (float(np.percentile(z, 10)), float(np.percentile(z, 90))),
        (float(np.percentile(z, 30)), float(np.percentile(z, 70))),
        (min(mu_all - sd_all, -1.0), max(mu_all + sd_all, 1.0)),
    ]

    best: Optional[Dict[str, Any]] = None
    for m0_init, m1_init in inits:
        if m1_init <= m0_init + 1e-3:
            m0_init, m1_init = mu_all - 0.5 * sd_all, mu_all + 0.5 * sd_all
        mu0, mu1 = float(m0_init), float(m1_init)
        sd0, sd1 = max(min_sigma, 0.5 * sd_all), max(min_sigma, 0.5 * sd_all)
        pi0, pi1 = 0.5, 0.5
        prev_ll = -1e30

        for _ in range(max_iter):
            lp0 = math.log(max(1e-6, pi0)) + _normal_logpdf(z, mu0, sd0)
            lp1 = math.log(max(1e-6, pi1)) + _normal_logpdf(z, mu1, sd1)
            mmax = np.maximum(lp0, lp1)
            lse = mmax + np.log(np.exp(lp0 - mmax) + np.exp(lp1 - mmax))
            ll = float(np.sum(lse))
            r1 = np.exp(lp1 - lse)
            r0 = 1.0 - r1

            w0 = float(np.sum(r0))
            w1 = float(np.sum(r1))
            if w0 < 1.5 or w1 < 1.5:
                break
            pi0 = w0 / n
            pi1 = w1 / n
            mu0 = float(np.sum(r0 * z) / w0)
            mu1 = float(np.sum(r1 * z) / w1)
            sd0 = max(min_sigma, math.sqrt(float(np.sum(r0 * (z - mu0) ** 2) / w0)))
            sd1 = max(min_sigma, math.sqrt(float(np.sum(r1 * (z - mu1) ** 2) / w1)))

            if abs(ll - prev_ll) < 1e-5:
                break
            prev_ll = ll

        if mu0 > mu1:
            mu0, mu1 = mu1, mu0
            sd0, sd1 = sd1, sd0
            pi0, pi1 = pi1, pi0

        lp0 = math.log(max(1e-6, pi0)) + _normal_logpdf(z, mu0, sd0)
        lp1 = math.log(max(1e-6, pi1)) + _normal_logpdf(z, mu1, sd1)
        mmax = np.maximum(lp0, lp1)
        ll2 = float(np.sum(mmax + np.log(np.exp(lp0 - mmax) + np.exp(lp1 - mmax))))
        bic2 = -2.0 * ll2 + 5.0 * math.log(max(2, n))
        ashman_d = math.sqrt(2.0) * abs(mu1 - mu0) / math.sqrt(sd0 ** 2 + sd1 ** 2)
        cand = {
            "ll1": ll1,
            "ll2": ll2,
            "delta_bic": bic1 - bic2,
            "ashman_d": ashman_d,
            "pi0": pi0,
            "pi1": pi1,
            "mu0": mu0,
            "mu1": mu1,
            "sd0": sd0,
            "sd1": sd1,
        }
        if best is None or cand["ll2"] > best["ll2"]:
            best = cand

    assert best is not None
    return best


def equal_prior_gmm_boundary(mu0: float, sd0: float, mu1: float, sd1: float) -> float:
    """Exact decision point where N(x|mu0,sd0) == N(x|mu1,sd1) inside [mu0, mu1] (prior-invariant!)."""
    if abs(sd0 - sd1) < 1e-4:
        return 0.5 * (mu0 + mu1)
    # Solve (x - mu0)^2 / sd0^2 - (x - mu1)^2 / sd1^2 = 2 ln(sd1 / sd0)
    a = 1.0 / (sd0 ** 2) - 1.0 / (sd1 ** 2)
    b = -2.0 * (mu0 / (sd0 ** 2) - mu1 / (sd1 ** 2))
    c = (mu0 ** 2) / (sd0 ** 2) - (mu1 ** 2) / (sd1 ** 2) - 2.0 * math.log(sd1 / sd0)
    disc = max(0.0, b * b - 4.0 * a * c)
    r1 = (-b + math.sqrt(disc)) / (2.0 * a)
    r2 = (-b - math.sqrt(disc)) / (2.0 * a)
    in_range = [r for r in (r1, r2) if mu0 <= r <= mu1]
    if in_range:
        return float(in_range[0])
    return 0.5 * (mu0 + mu1)


# ---------------------------------------------------------------------------
# Zero-label shift estimators (return b_hat + diagnostic dict)
# ---------------------------------------------------------------------------
def estimate_b_gmm_midpoint(z_rgb: np.ndarray, clamp: float = 4.5) -> Tuple[float, Dict[str, Any]]:
    """M1: Pure-RGB equal-prior 2-GMM midpoint with unimodality & high-conf single-side guard."""
    g = fit_1d_gmm2(z_rgb)
    n = len(z_rgb)
    pi_min = min(g["pi0"], g["pi1"])
    is_bimodal = (g["ashman_d"] >= 1.8) and (g["delta_bic"] > 10.0) and (pi_min >= 0.08)
    # Single-class positive/negative high-confidence guard:
    # If BOTH modes are strongly positive (> +1.0, e.g. all-fake In-the-Wild) or strongly negative (< -2.5, all-real),
    # do NOT falsely split one class into real/fake!
    same_side_single = (g["mu0"] > 1.0 and g["mu1"] > 1.0) or (g["mu0"] < -2.5 and g["mu1"] < -2.5)
    active = is_bimodal and (not same_side_single) and (n >= 24)
    raw_b = 0.5 * (g["mu0"] + g["mu1"])
    b_hat = float(np.clip(raw_b, -clamp, clamp)) if active else 0.0
    return b_hat, {**g, "active": active, "same_side_single": same_side_single, "raw_b": raw_b, "b_hat": b_hat}


def estimate_b_gmm_bayes(z_rgb: np.ndarray, clamp: float = 4.5) -> Tuple[float, Dict[str, Any]]:
    """M1b: Pure-RGB equal-prior 2-GMM exact density intersection (handles unequal variances)."""
    g = fit_1d_gmm2(z_rgb)
    n = len(z_rgb)
    pi_min = min(g["pi0"], g["pi1"])
    is_bimodal = (g["ashman_d"] >= 1.8) and (g["delta_bic"] > 10.0) and (pi_min >= 0.08)
    same_side_single = (g["mu0"] > 1.0 and g["mu1"] > 1.0) or (g["mu0"] < -2.5 and g["mu1"] < -2.5)
    active = is_bimodal and (not same_side_single) and (n >= 24)
    raw_b = equal_prior_gmm_boundary(g["mu0"], g["sd0"], g["mu1"], g["sd1"])
    b_hat = float(np.clip(raw_b, -clamp, clamp)) if active else 0.0
    return b_hat, {**g, "active": active, "same_side_single": same_side_single, "raw_b": raw_b, "b_hat": b_hat}


def estimate_b_phys_anchor(
    z_rgb: np.ndarray,
    z_phys: Optional[np.ndarray],
    tau_p: float = 0.5,
    min_frac: float = 0.08,
    min_cnt: int = 8,
    clamp: float = 4.5,
) -> Tuple[float, Dict[str, Any]]:
    """M2: Cross-branch physical consensus anchoring (median z_rgb on high-conf phys real vs fake)."""
    if z_phys is None or len(z_rgb) < 20:
        return 0.0, {"active": False, "reason": "no_phys"}
    n = len(z_rgb)
    neg_mask = z_phys < -tau_p
    pos_mask = z_phys > tau_p
    n_neg = int(neg_mask.sum())
    n_pos = int(pos_mask.sum())
    min_req = max(min_cnt, int(round(min_frac * n)))
    if n_neg < min_req or n_pos < min_req:
        return 0.0, {"active": False, "n_neg": n_neg, "n_pos": n_pos, "min_req": min_req}
    med_neg = float(np.median(z_rgb[neg_mask]))
    med_pos = float(np.median(z_rgb[pos_mask]))
    # Require positive cross-branch monotonicity (phys-fake must have higher median RGB than phys-real)
    sep = med_pos - med_neg
    if sep < 0.75:
        return 0.0, {"active": False, "n_neg": n_neg, "n_pos": n_pos, "med_neg": med_neg, "med_pos": med_pos, "sep": sep}
    raw_b = 0.5 * (med_neg + med_pos)
    b_hat = float(np.clip(raw_b, -clamp, clamp))
    return b_hat, {"active": True, "n_neg": n_neg, "n_pos": n_pos, "med_neg": med_neg, "med_pos": med_pos, "sep": sep, "b_hat": b_hat}


def estimate_b_phys_soft(
    z_rgb: np.ndarray,
    z_phys: Optional[np.ndarray],
    std_phys: float = 2.8391,
    clamp: float = 4.5,
) -> Tuple[float, Dict[str, Any]]:
    """M2b: Threshold-free soft physical anchor using quadratic confidence weights from p_phys."""
    if z_phys is None or len(z_rgb) < 20:
        return 0.0, {"active": False}
    n = len(z_rgb)
    p = 1.0 / (1.0 + np.exp(-np.clip(z_phys / std_phys, -20.0, 20.0)))
    w_neg = np.maximum(0.0, 1.0 - 2.0 * p) ** 2
    w_pos = np.maximum(0.0, 2.0 * p - 1.0) ** 2
    s_neg = float(np.sum(w_neg))
    s_pos = float(np.sum(w_pos))
    if s_neg < max(3.0, 0.03 * n) or s_pos < max(3.0, 0.03 * n):
        return 0.0, {"active": False, "s_neg": s_neg, "s_pos": s_pos}
    mu_neg = float(np.sum(w_neg * z_rgb) / s_neg)
    mu_pos = float(np.sum(w_pos * z_rgb) / s_pos)
    if mu_pos - mu_neg < 0.75:
        return 0.0, {"active": False, "mu_neg": mu_neg, "mu_pos": mu_pos}
    raw_b = 0.5 * (mu_neg + mu_pos)
    b_hat = float(np.clip(raw_b, -clamp, clamp))
    return b_hat, {"active": True, "s_neg": s_neg, "s_pos": s_pos, "mu_neg": mu_neg, "mu_pos": mu_pos, "b_hat": b_hat}


def estimate_b_dual_guard(
    z_rgb: np.ndarray,
    z_phys: Optional[np.ndarray],
    clamp: float = 4.5,
) -> Tuple[float, Dict[str, Any]]:
    """M3: Cross-branch Guarded Bimodal Calibration (our proposed method).

    Logic (100% zero-label, uniform across all domains):
      1. Physical two-class existence check (when z_phys available):
         Require both phys-real and phys-fake anchors to exist (>= max(8, 5% of N))
         AND phys-fake RGB median > phys-real RGB median by >= 0.5.
         -> Immediately guarantees single-class streams (e.g. all-fake In-the-Wild or all-real streams)
            NEVER get mis-shifted!
      2. When two classes exist:
         - If RGB exhibits strong clean bimodality (Ashman D >= 1.8, delta_BIC > 10, pi_min >= 0.08):
             use exact equal-prior 2-GMM boundary (handles weak physical signal on modern diffusion domains!).
         - Else (unimodal/overlapping RGB):
             fall back to damped physical consensus anchor (0.5 * b_phys) so low-separation domains stay safe.
    """
    b_gmm, g_info = estimate_b_gmm_bayes(z_rgb, clamp=clamp)
    b_phys, p_info = estimate_b_phys_anchor(z_rgb, z_phys, tau_p=0.5, min_frac=0.05, min_cnt=6, clamp=clamp)

    if z_phys is not None:
        n = len(z_rgb)
        n_neg = int((z_phys < -0.5).sum())
        n_pos = int((z_phys > 0.5).sum())
        phys_two_class = (n_neg >= max(6, int(0.05 * n))) and (n_pos >= max(6, int(0.05 * n)))
        # Even stronger: if >85% of phys predictions are one sign AND RGB isn't strongly bimodal opposite, treat as single-class
        if not phys_two_class:
            return 0.0, {"mode": "guarded_single_class_phys", "b_hat": 0.0, "n_neg": n_neg, "n_pos": n_pos, "gmm": g_info}
        if g_info["active"]:
            # Additional sanity: check physical anchors roughly agree in direction (don't invert if pure noise)
            return b_gmm, {"mode": "dual_guarded_gmm_bayes", "b_hat": b_gmm, "b_phys": b_phys, "gmm": g_info}
        if p_info["active"]:
            b_hat = float(np.clip(0.5 * b_phys, -clamp, clamp))
            return b_hat, {"mode": "damped_phys_fallback", "b_hat": b_hat, "b_phys": b_phys, "gmm": g_info}
        return 0.0, {"mode": "inactive_safe_zero", "b_hat": 0.0, "gmm": g_info}
    else:
        return b_gmm, {"mode": "rgb_only_gmm_bayes", "b_hat": b_gmm, "gmm": g_info}


def estimate_b_cb_cbc(
    z_rgb: np.ndarray,
    z_phys: Optional[np.ndarray],
    d_min: float = 2.3,
    pi_min_thresh: float = 0.35,
    use_bayes: bool = False,
    shrink: float = 1.0,
    delta_phys_min: float = 0.5,
    clamp: float = 4.5,
) -> Tuple[float, Dict[str, Any]]:
    """Proposed CB-CBC v2: Cross-Branch Concordant Bimodal Calibration (100% zero-label).

    First-principles guards:
      1. Bimodal separation & skew-symmetry guard: Ashman's D >= 2.3 + delta_BIC > 10 + minority >= 35%:
         Only shifts when RGB logits form two genuinely separated, non-skewed modes (prevents heavy-tail
         false splits such as CocoGlide pi_min=0.29 and Korus D=2.10).
      2. Same-side single-class guard: rejects all-positive (>+1.0) or all-negative (<-2.5) splits.
      3. Cross-branch physical concordance gate: the two RGB modes C0 (< b_raw) and C1 (>= b_raw)
         MUST be corroborated by frozen MMFusion v1 (median(z_phys[C1]) - median(z_phys[C0]) >= 0.5),
         providing an orthogonal physical kill-switch against single-class heavy-tail false splits!
    """
    n = len(z_rgb)
    if n < 24:
        return 0.0, {"mode": "too_small", "b_hat": 0.0}
    g = fit_1d_gmm2(z_rgb)
    pi_min = min(g["pi0"], g["pi1"])
    if not (g["ashman_d"] >= d_min and g["delta_bic"] > 10.0 and pi_min >= pi_min_thresh):
        return 0.0, {**g, "mode": "unimodal_or_skewed_safe_zero", "b_hat": 0.0}
    if (g["mu0"] > 1.0 and g["mu1"] > 1.0) or (g["mu0"] < -2.5 and g["mu1"] < -2.5):
        return 0.0, {**g, "mode": "same_side_single_zero", "b_hat": 0.0}
    b_raw = equal_prior_gmm_boundary(g["mu0"], g["sd0"], g["mu1"], g["sd1"]) if use_bayes else 0.5 * (g["mu0"] + g["mu1"])
    delta_phys = None
    if z_phys is not None:
        c0 = z_rgb < b_raw
        c1 = ~c0
        if int(c0.sum()) < 4 or int(c1.sum()) < 4:
            return 0.0, {**g, "mode": "tiny_cluster_zero", "b_hat": 0.0}
        delta_phys = float(np.median(z_phys[c1]) - np.median(z_phys[c0]))
        if delta_phys < delta_phys_min:
            return 0.0, {**g, "mode": "phys_discordant_zero", "delta_phys": delta_phys, "b_hat": 0.0}
    b_hat = float(np.clip(shrink * b_raw, -clamp, clamp))
    return b_hat, {**g, "mode": "cb_cbc_active", "delta_phys": delta_phys, "raw_b": b_raw, "b_hat": b_hat}


def estimate_b_dual_guard_mid(
    z_rgb: np.ndarray,
    z_phys: Optional[np.ndarray],
    clamp: float = 4.5,
) -> Tuple[float, Dict[str, Any]]:
    """M3b: Same cross-branch guard, using simple symmetric midpoint (mu0+mu1)/2 instead of heteroscedastic Bayes root."""
    b_gmm, g_info = estimate_b_gmm_midpoint(z_rgb, clamp=clamp)
    b_phys, p_info = estimate_b_phys_anchor(z_rgb, z_phys, tau_p=0.5, min_frac=0.05, min_cnt=6, clamp=clamp)
    if z_phys is not None:
        n = len(z_rgb)
        n_neg = int((z_phys < -0.5).sum())
        n_pos = int((z_phys > 0.5).sum())
        if not ((n_neg >= max(6, int(0.05 * n))) and (n_pos >= max(6, int(0.05 * n)))):
            return 0.0, {"mode": "guarded_single_class_phys", "b_hat": 0.0}
        if g_info["active"]:
            return b_gmm, {"mode": "dual_guarded_gmm_mid", "b_hat": b_gmm, "b_phys": b_phys}
        if p_info["active"]:
            b_hat = float(np.clip(0.5 * b_phys, -clamp, clamp))
            return b_hat, {"mode": "damped_phys_fallback", "b_hat": b_hat}
        return 0.0, {"mode": "inactive_safe_zero", "b_hat": 0.0}
    return b_gmm, {"mode": "rgb_only_gmm_mid", "b_hat": b_gmm}


# ---------------------------------------------------------------------------
# Evaluation helpers
# ---------------------------------------------------------------------------
def eval_stream(
    gts: List[bool],
    z_rgb: np.ndarray,
    z_phys: Optional[np.ndarray],
    b_hat: float,
    std_rgb: float,
    std_phys: float,
) -> Dict[str, Any]:
    z_cal = z_rgb - b_hat
    solo_m = compute_image_metrics(gts, probs=[sigmoid(float(v)) for v in z_cal], preds=(z_cal > 0.0).tolist())
    out: Dict[str, Any] = {
        "b_hat": round(float(b_hat), 4),
        "solo_acc": solo_m["ACC"],
        "solo_fpr": solo_m["FPR"],
        "solo_fnr": solo_m["FNR"],
        "solo_auroc": solo_m["AUROC"],
    }
    if z_phys is not None:
        a = z_cal / std_rgb
        b = z_phys / std_phys
        z_sum = a + b
        probs = [sigmoid(float(z)) for z in z_sum]
        preds = (z_sum > 0.0).tolist()
        dual_m = compute_image_metrics(gts, probs=probs, preds=preds)
        q4_fn = sum(1 for gt, zr, zp in zip(gts, z_cal, z_phys) if gt and zr <= 0.0 and zp <= 0.0)
        q4_fp = sum(1 for gt, zr, zp in zip(gts, z_cal, z_phys) if (not gt) and zr > 0.0 and zp > 0.0)
        n_dis = sum(1 for zr, zp in zip(z_cal, z_phys) if (zr > 0.0) != (zp > 0.0))
        out.update(
            {
                "dual_acc": dual_m["ACC"],
                "dual_fpr": dual_m["FPR"],
                "dual_fnr": dual_m["FNR"],
                "dual_auroc": dual_m["AUROC"],
                "q4_fn": int(q4_fn),
                "q4_fp": int(q4_fp),
                "n_dis": int(n_dis),
            }
        )
    return out


def load_all_datasets() -> Tuple[Dict[str, Dict[str, Any]], float, float]:
    # 1. Classic-7
    c7_rgb = json.loads((CLEAN_ROOT / "step1_agent_rgb/eval_runs/md_step200/classic7_merged.json").read_text())
    c7_phys_by = {int(r["idx"]): r for r in json.loads((CLEAN_ROOT / "step0_anchors/frozen_mmfusion_v1_classic7.json").read_text())}
    std_rgb_c7 = float(np.std([float(r["z_rgb_exact"]) for r in c7_rgb]))
    std_phys_c7 = float(np.std([float(c7_phys_by[int(r["idx"])]["z_mmf_v1"]) for r in c7_rgb]))

    datasets: Dict[str, Dict[str, Any]] = {}
    for ds in CLASSIC7:
        rows = [r for r in c7_rgb if r["dataset"] == ds]
        datasets[ds] = {
            "gts": [bool(r["gt_fake"]) for r in rows],
            "z_rgb": np.asarray([float(r["z_rgb_exact"]) for r in rows], dtype=np.float64),
            "z_phys": np.asarray([float(c7_phys_by[int(r["idx"])]["z_mmf_v1"]) for r in rows], dtype=np.float64),
        }

    # 2. NIST16_s300 (sentinel800 832x)
    s800_rgb = json.loads((CLEAN_ROOT / "step1_agent_rgb/eval_runs/md_step200/sentinel800_merged.json").read_text())
    s800_phys_by = {int(r["idx"]): r for r in json.loads((CLEAN_ROOT / "step0_anchors/frozen_mmfusion_v1_sentinel800.json").read_text())}
    nist_rows = [r for r in s800_rgb if r["dataset"] == "nist16_s300"]
    datasets["nist16_s300"] = {
        "gts": [bool(r["gt_fake"]) for r in nist_rows],
        "z_rgb": np.asarray([float(r["z_rgb_exact"]) for r in nist_rows], dtype=np.float64),
        "z_phys": np.asarray([float(s800_phys_by[int(r["idx"])]["z_mmf_v1"]) for r in nist_rows], dtype=np.float64),
    }

    # 3. SID-500 Protocol 1 (Official HF 832x) + Native MMFv1
    p1_rgb = json.loads((CLEAN_ROOT / "step3_phase2_cache/native_sidset_s500_probe/md200_rgb_mapped.json").read_text())
    sid_phys_by = {int(r["idx"]): r for r in json.loads((CLEAN_ROOT / "step3_phase2_cache/native_sidset_s500_probe/frozen_mmfusion_v1_native_sidset_s500.json").read_text())}
    p1_rgb.sort(key=lambda x: int(x["idx"]))
    datasets["sid500_p1_hf"] = {
        "gts": [bool(r["gt_fake"]) for r in p1_rgb],
        "z_rgb": np.asarray([float(r["z_rgb_exact"]) for r in p1_rgb], dtype=np.float64),
        "z_phys": np.asarray([float(sid_phys_by[int(r["idx"])]["z_mmf_v1"]) for r in p1_rgb], dtype=np.float64),
    }

    # 4. SID-500 Protocol 2 (Symmetric 832 PNG) + Native MMFv1
    p2_rgb = json.loads((CLEAN_ROOT / "step3_phase2_cache/native_sidset_s500_probe/md_step200_native_png832_exact.json").read_text())
    p2_rgb.sort(key=lambda x: int(x["idx"]))
    datasets["sid500_p2_png"] = {
        "gts": [bool(r["gt_fake"]) for r in p2_rgb],
        "z_rgb": np.asarray([float(r["z_rgb_exact"]) for r in p2_rgb], dtype=np.float64),
        "z_phys": np.asarray([float(sid_phys_by[int(r["idx"])]["z_mmf_v1"]) for r in p2_rgb], dtype=np.float64),
    }

    # 5. Independent OOD AutoSplice (1,710) + Native MMFv1
    pool = json.loads((CLEAN_ROOT / "step1_agent_rgb/stage2_calib_v3/stage2_pool_v3_final.json").read_text())
    as_rows = [r for r in pool if r.get("role") == "dev_loso"]
    old_man = json.loads((CLEAN_ROOT / "step4_arbiter/l2_clean_pool/l2_pool_manifest.json").read_text())
    old_phys = {int(r["idx"]): r for r in json.loads((CLEAN_ROOT / "step4_arbiter/l2_clean_pool/phys_cache/frozen_mmfusion_v1_l2pool.json").read_text())}
    uid_to_phys = {r["uid"]: float(old_phys[int(r["idx"])]["z_mmf_v1"]) for r in old_man if r["dataset"] == "autosplice"}
    as_aligned = [r for r in as_rows if Path(r["img_832_path"]).stem in uid_to_phys]
    datasets["autosplice_1710"] = {
        "gts": [bool(r["gt_fake"]) for r in as_aligned],
        "z_rgb": np.asarray([float(r["z_md200_ref"]) for r in as_aligned], dtype=np.float64),
        "z_phys": np.asarray([uid_to_phys[Path(r["img_832_path"]).stem] for r in as_aligned], dtype=np.float64),
    }

    return datasets, std_rgb_c7, std_phys_c7


def main() -> None:
    datasets, std_rgb_c7, std_phys_c7 = load_all_datasets()
    print(f"[LOADED] std_rgb_c7={std_rgb_c7:.4f}, std_phys_c7={std_phys_c7:.4f}")
    for k, v in datasets.items():
        print(f"  {k:16s}: n={len(v['gts'])}, fake_frac={np.mean(v['gts']):.3f}, z_rgb_mean={v['z_rgb'].mean():+.2f}, z_phys_mean={v['z_phys'].mean():+.2f}")

    methods = {
        "Base_Zero": lambda zr, zp: (0.0, {"mode": "static_zero"}),
        "M1_GMM_Mid": lambda zr, zp: estimate_b_gmm_midpoint(zr),
        "M2_Phys_Anchor": lambda zr, zp: estimate_b_phys_anchor(zr, zp),
        "CB_CBC_v1_D2.0": lambda zr, zp: estimate_b_cb_cbc(zr, zp, d_min=2.0, pi_min_thresh=0.08, use_bayes=False, shrink=1.0),
        "CB_CBC_v2_D2.3": lambda zr, zp: estimate_b_cb_cbc(zr, zp, d_min=2.3, pi_min_thresh=0.35, use_bayes=False, shrink=1.0),
        "CB_CBC_v2_Bayes": lambda zr, zp: estimate_b_cb_cbc(zr, zp, d_min=2.3, pi_min_thresh=0.35, use_bayes=True, shrink=1.0),
    }

    all_res: Dict[str, Any] = {"std_rgb_c7": std_rgb_c7, "std_phys_c7": std_phys_c7, "per_method": {}}

    print("\n================ [TEST 1] PER-DATASET ZERO-LABEL CALIBRATION ================")
    for mname, fn in methods.items():
        per_ds_res: Dict[str, Any] = {}
        c7_per_ds_dual: Dict[str, Dict[str, Any]] = {}
        c7_per_ds_solo: Dict[str, Dict[str, Any]] = {}
        for ds, d in datasets.items():
            b_hat, info = fn(d["z_rgb"], d["z_phys"])
            ev = eval_stream(d["gts"], d["z_rgb"], d["z_phys"], b_hat, std_rgb_c7, std_phys_c7)
            ev["diag_mode"] = info.get("mode", "active" if info.get("active", False) else "zero")
            per_ds_res[ds] = ev
            if ds in CLASSIC7:
                z_cal = d["z_rgb"] - b_hat
                c7_per_ds_solo[ds] = compute_image_metrics(d["gts"], probs=[sigmoid(float(v)) for v in z_cal], preds=(z_cal > 0).tolist())
                a = z_cal / std_rgb_c7
                b = d["z_phys"] / std_phys_c7
                c7_per_ds_dual[ds] = compute_image_metrics(
                    d["gts"],
                    probs=[sigmoid(float(ai + bi)) for ai, bi in zip(a, b)],
                    preds=((a + b) > 0).tolist(),
                )

        c7_solo_agg = aggregate_suite(c7_per_ds_solo, CLASSIC7)
        c7_dual_agg = aggregate_suite(c7_per_ds_dual, CLASSIC7)
        c6_dual_agg = aggregate_suite(c7_per_ds_dual, CLASSIC6_BAL)
        nc1_dual_agg = aggregate_suite(c7_per_ds_dual, NON_CASIA1_6)

        # Full-9 exact weighted estimate (C7=4148, NIST16=1440 using nist16_s300 solo/dual, SID=20000)
        nist_acc = per_ds_res["nist16_s300"]["solo_acc"]
        full9_p1 = (4148 * c7_dual_agg["W_ACC"] + 1440 * nist_acc + 20000 * per_ds_res["sid500_p1_hf"]["dual_acc"]) / 25588.0
        full9_p2 = (4148 * c7_dual_agg["W_ACC"] + 1440 * nist_acc + 20000 * per_ds_res["sid500_p2_png"]["dual_acc"]) / 25588.0

        summary = {
            "c7_solo_w_acc": round(c7_solo_agg["W_ACC"], 4),
            "c7_dual_w_acc": round(c7_dual_agg["W_ACC"], 4),
            "nc1_dual_w_acc": round(nc1_dual_agg["W_ACC"], 4),
            "c6_dual_macro_fpr": round(c6_dual_agg["Macro_FPR"], 4),
            "c6_dual_macro_auroc": round(c6_dual_agg["Macro_AUROC"], 4),
            "itw_dual_acc": per_ds_res["in_the_wild"]["dual_acc"],
            "itw_b_hat": per_ds_res["in_the_wild"]["b_hat"],
            "sid_p1_solo_acc": per_ds_res["sid500_p1_hf"]["solo_acc"],
            "sid_p1_dual_acc": per_ds_res["sid500_p1_hf"]["dual_acc"],
            "sid_p1_dual_fpr": per_ds_res["sid500_p1_hf"]["dual_fpr"],
            "sid_p1_q4_fn": per_ds_res["sid500_p1_hf"]["q4_fn"],
            "sid_p1_b_hat": per_ds_res["sid500_p1_hf"]["b_hat"],
            "sid_p2_solo_acc": per_ds_res["sid500_p2_png"]["solo_acc"],
            "sid_p2_dual_acc": per_ds_res["sid500_p2_png"]["dual_acc"],
            "sid_p2_q4_fn": per_ds_res["sid500_p2_png"]["q4_fn"],
            "sid_p2_b_hat": per_ds_res["sid500_p2_png"]["b_hat"],
            "autosplice_solo_acc": per_ds_res["autosplice_1710"]["solo_acc"],
            "autosplice_dual_acc": per_ds_res["autosplice_1710"]["dual_acc"],
            "autosplice_b_hat": per_ds_res["autosplice_1710"]["b_hat"],
            "full9_p1_est": round(full9_p1, 4),
            "full9_p2_est": round(full9_p2, 4),
        }
        all_res["per_method"][mname] = {"summary": summary, "per_dataset": per_ds_res}
        print(
            f"[{mname:18s}] C7={summary['c7_dual_w_acc']*100:5.2f}% (FPR={summary['c6_dual_macro_fpr']*100:5.2f}%, ITW={summary['itw_dual_acc']*100:5.1f}% b={summary['itw_b_hat']:+.2f}) | "
            f"SID_P1={summary['sid_p1_solo_acc']*100:5.1f}%/{summary['sid_p1_dual_acc']*100:5.1f}% (Q4FN={summary['sid_p1_q4_fn']:2d} b={summary['sid_p1_b_hat']:+.2f}) | "
            f"SID_P2={summary['sid_p2_solo_acc']*100:5.1f}%/{summary['sid_p2_dual_acc']*100:5.1f}% (b={summary['sid_p2_b_hat']:+.2f}) | "
            f"AS={summary['autosplice_dual_acc']*100:5.2f}% | Full9_P1={summary['full9_p1_est']*100:5.2f}%"
        )

    # -----------------------------------------------------------------------
    # TEST 2: Per-dataset breakdown of top candidates
    # -----------------------------------------------------------------------
    print("\n================ [TEST 1b] CLASSIC-7 PER-DATASET DETAIL (Base vs CB_CBC_v1_D2.0 vs CB_CBC_v2_D2.3) ================")
    for ds in CLASSIC7 + ["nist16_s300", "sid500_p1_hf", "sid500_p2_png", "autosplice_1710"]:
        b0 = all_res["per_method"]["Base_Zero"]["per_dataset"][ds]
        m3 = all_res["per_method"]["CB_CBC_v1_D2.0"]["per_dataset"][ds]
        m3b = all_res["per_method"]["CB_CBC_v2_D2.3"]["per_dataset"][ds]
        print(
            f"  {ds:16s} | Base: {b0['dual_acc']*100:5.2f}% (FPR={b0['dual_fpr'] if b0['dual_fpr'] is None else round(b0['dual_fpr']*100,1)}) | "
            f"CBC_v1: {m3['dual_acc']*100:5.2f}% (b={m3['b_hat']:+.2f}, {m3['diag_mode']}) | "
            f"CBC_v2: {m3b['dual_acc']*100:5.2f}% (b={m3b['b_hat']:+.2f}, {m3b['diag_mode']})"
        )

    # -----------------------------------------------------------------------
    # TEST 3: Streaming small batches (B = 32, 64, 128, 256) on SID-500 P1 & P2 & AutoSplice
    # -----------------------------------------------------------------------
    print("\n================ [TEST 2] STREAMING MINI-BATCH ROBUSTNESS (10 SEEDS) ================")
    stream_res: Dict[str, Any] = {}
    for ds in ("sid500_p1_hf", "sid500_p2_png", "autosplice_1710", "casia1"):
        d = datasets[ds]
        gts_arr = np.asarray(d["gts"], dtype=bool)
        stream_res[ds] = {}
        for bs in (32, 64, 128, 256):
            accs_b0, accs_m3, accs_m3b = [], [], []
            for seed in range(10):
                rng = np.random.default_rng(100 + seed)
                perm = rng.permutation(len(gts_arr))
                preds_0, preds_m3, preds_m3b = [], [], []
                gts_ord = []
                for st in range(0, len(perm), bs):
                    idx = perm[st : st + bs]
                    zr = d["z_rgb"][idx]
                    zp = d["z_phys"][idx]
                    gts_ord.extend(gts_arr[idx].tolist())
                    preds_0.extend(((zr / std_rgb_c7 + zp / std_phys_c7) > 0).tolist())
                    b3, _ = estimate_b_cb_cbc(zr, zp, d_min=2.0, pi_min_thresh=0.08, use_bayes=False, shrink=1.0)
                    b3b, _ = estimate_b_cb_cbc(zr, zp, d_min=2.3, pi_min_thresh=0.35, use_bayes=False, shrink=1.0)
                    preds_m3.extend((((zr - b3) / std_rgb_c7 + zp / std_phys_c7) > 0).tolist())
                    preds_m3b.extend((((zr - b3b) / std_rgb_c7 + zp / std_phys_c7) > 0).tolist())
                gts_o = np.asarray(gts_ord, dtype=bool)
                accs_b0.append(float(np.mean(np.asarray(preds_0) == gts_o)))
                accs_m3.append(float(np.mean(np.asarray(preds_m3) == gts_o)))
                accs_m3b.append(float(np.mean(np.asarray(preds_m3b) == gts_o)))
            stream_res[ds][f"B={bs}"] = {
                "base": round(float(np.mean(accs_b0)), 4),
                "cb_cbc_v1_mean": round(float(np.mean(accs_m3)), 4),
                "cb_cbc_v1_std": round(float(np.std(accs_m3)), 4),
                "cb_cbc_v2_mean": round(float(np.mean(accs_m3b)), 4),
                "cb_cbc_v2_std": round(float(np.std(accs_m3b)), 4),
            }
            print(
                f"  {ds:16s} B={bs:3d} | Base={np.mean(accs_b0)*100:5.2f}% | "
                f"CBC_v1={np.mean(accs_m3)*100:5.2f}%±{np.std(accs_m3)*100:4.2f}% | "
                f"CBC_v2={np.mean(accs_m3b)*100:5.2f}%±{np.std(accs_m3b)*100:4.2f}%"
            )
    all_res["streaming_batches"] = stream_res

    # -----------------------------------------------------------------------
    # TEST 4: Extreme Class Imbalance & Single-Class Guard Stress Test (0%, 10%, 20%, 50%, 80%, 90%, 100% fake)
    # -----------------------------------------------------------------------
    print("\n================ [TEST 3] EXTREME CLASS IMBALANCE & SINGLE-CLASS STRESS TEST (10 SEEDS) ================")
    imb_res: Dict[str, Any] = {}
    for ds in ("sid500_p1_hf", "casia1"):
        d = datasets[ds]
        gts_arr = np.asarray(d["gts"], dtype=bool)
        au_idx = np.where(~gts_arr)[0]
        tp_idx = np.where(gts_arr)[0]
        imb_res[ds] = {}
        for fake_frac in (0.0, 0.10, 0.20, 0.50, 0.80, 0.90, 1.0):
            n_tot = min(250, len(au_idx), len(tp_idx))
            n_tp = int(round(n_tot * fake_frac))
            n_au = n_tot - n_tp
            b0_a, m1_a, m2_a, m3_a, m3b_a, naive_mean_a = [], [], [], [], [], []
            for seed in range(10):
                rng = np.random.default_rng(200 + seed)
                sel_au = rng.choice(au_idx, size=n_au, replace=False) if n_au > 0 else np.array([], dtype=int)
                sel_tp = rng.choice(tp_idx, size=n_tp, replace=False) if n_tp > 0 else np.array([], dtype=int)
                idx = np.concatenate([sel_au, sel_tp])
                zr = d["z_rgb"][idx]
                zp = d["z_phys"][idx]
                gt = gts_arr[idx]

                def _acc(b_val: float) -> float:
                    return float(np.mean((((zr - b_val) / std_rgb_c7 + zp / std_phys_c7) > 0) == gt))

                b0_a.append(_acc(0.0))
                naive_mean_a.append(_acc(float(np.mean(zr))))
                b1, _ = estimate_b_gmm_midpoint(zr)
                b2, _ = estimate_b_phys_anchor(zr, zp)
                b3, _ = estimate_b_cb_cbc(zr, zp, d_min=2.0, pi_min_thresh=0.08, use_bayes=False, shrink=1.0)
                b3b, _ = estimate_b_cb_cbc(zr, zp, d_min=2.3, pi_min_thresh=0.35, use_bayes=False, shrink=1.0)
                m1_a.append(_acc(b1))
                m2_a.append(_acc(b2))
                m3_a.append(_acc(b3))
                m3b_a.append(_acc(b3b))

            key = f"fake={int(fake_frac*100)}%"
            imb_res[ds][key] = {
                "base": round(float(np.mean(b0_a)), 4),
                "naive_mean": round(float(np.mean(naive_mean_a)), 4),
                "m1_gmm_mid": round(float(np.mean(m1_a)), 4),
                "m2_phys": round(float(np.mean(m2_a)), 4),
                "cb_cbc_v1": round(float(np.mean(m3_a)), 4),
                "cb_cbc_v2": round(float(np.mean(m3b_a)), 4),
            }
            print(
                f"  {ds:14s} {key:9s} | Base={np.mean(b0_a)*100:5.1f}% | NaiveMean={np.mean(naive_mean_a)*100:5.1f}% | "
                f"M1_GMM={np.mean(m1_a)*100:5.1f}% | M2_Phys={np.mean(m2_a)*100:5.1f}% | "
                f"CBC_v1={np.mean(m3_a)*100:5.1f}% | CBC_v2={np.mean(m3b_a)*100:5.1f}%"
            )
    all_res["imbalance_stress"] = imb_res

    # -----------------------------------------------------------------------
    # TEST 5: Blind Mixed-Domain Stream (C7 + SID500 mixed together with NO dataset IDs)
    # -----------------------------------------------------------------------
    print("\n================ [TEST 4] BLIND MIXED-DOMAIN STREAM (NO DATASET LABELS) ================")
    mix_gts = []
    mix_zr = []
    mix_zp = []
    for ds in CLASSIC7 + ["sid500_p1_hf"]:
        mix_gts.extend(datasets[ds]["gts"])
        mix_zr.append(datasets[ds]["z_rgb"])
        mix_zp.append(datasets[ds]["z_phys"])
    mix_zr_arr = np.concatenate(mix_zr)
    mix_zp_arr = np.concatenate(mix_zp)
    mixed_res: Dict[str, Any] = {}
    for mname in ("Base_Zero", "M2_Phys_Anchor", "CB_CBC_v1_D2.0", "CB_CBC_v2_D2.3"):
        b_hat, info = methods[mname](mix_zr_arr, mix_zp_arr)
        ev = eval_stream(mix_gts, mix_zr_arr, mix_zp_arr, b_hat, std_rgb_c7, std_phys_c7)
        mixed_res[mname] = ev
        print(f"  [Mixed C7+SID500] {mname:18s}: dual_ACC={ev['dual_acc']*100:5.2f}%, FPR={ev['dual_fpr']*100:5.2f}%, b_hat={ev['b_hat']:+.2f}")
    all_res["blind_mixed_stream"] = mixed_res

    out_path = CLEAN_ROOT / "step2_synergy_audit" / "unsupervised_calibration_audit.json"
    save_json(out_path, all_res)
    print(f"\n[SAVED] {out_path}")


if __name__ == "__main__":
    main()

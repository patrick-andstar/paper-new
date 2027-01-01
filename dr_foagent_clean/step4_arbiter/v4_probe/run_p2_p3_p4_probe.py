#!/usr/bin/env python3
"""Stage-1 Fast CPU Probe Analyzer (P1 + P2 + P3 + P4 Twin-Diff End-to-End Scorecard in <15s).

Reads cached .npz / .json features from extract_v4_probe_features.py and produces:
  - Table 1 (P1): Zero-shot SRCV dual-order antisymmetric debiasing vs single-patch (zero-shift reduction & SID-P1 patched37)
  - Table 2 (P2): Frozen visual backbone PK (Qwen3-VL-4B-Instruct vs md_step200; ViT vs LLM; single vs SRCV diff)
  - Table 3 (P3): Native physical contrast gate (conf + anom_logit + Noiseprint++ + Bayar + SRM + CMNeXt-s4)
                  STRICTLY stratified by rp=1 vs rp=0 weak (b<=0.45) vs rp=0 strong (b>0.45)!
  - Table 4 (P4): Route B (`Twin-Diff <3M` frozen visual + native physical contrastive head + BARF)
                  fit STRICTLY on `fit_clean` (ZERO Classic-7 / SID / AutoSplice / GRIP leakage!),
                  hyperparameters chosen ONLY on `GRIP + AutoSplice` external validation, then evaluated
                  end-to-end on full Classic-7 (4,148), AutoSplice (1,710), SID-P1 (500), SID-P2 (500), GRIP (160).
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

STD_RGB_C7 = 4.1551
STD_PHYS_C7 = 2.8391


def safe_auc(y: np.ndarray, s: np.ndarray) -> Optional[float]:
    if len(y) < 2 or len(np.unique(y)) < 2:
        return None
    return float(roc_auc_score(y, s))


def balanced_weights(items: List[Dict[str, Any]]) -> np.ndarray:
    """Balanced weights inside fit_clean: equal source weight + 1:1 AU:TP + 1:1:1:1 quadrants."""
    n = len(items)
    w = np.ones(n, dtype=np.float64)
    # 20 iterations of IPF over (dataset, gt) and (rp, gt)
    ds_list = sorted(set(x["dataset"] for x in items))
    for _ in range(25):
        # 1) Equal weight per (dataset, gt)
        for ds in ds_list:
            for g in (False, True):
                mask = np.array([x["dataset"] == ds and x["gt_fake"] == g for x in items])
                if mask.any():
                    w[mask] *= (n / (2.0 * len(ds_list))) / w[mask].sum()
        # 2) Equal weight per (rp, gt)
        for rp in (False, True):
            for g in (False, True):
                mask = np.array([x["rp"] == rp and x["gt_fake"] == g for x in items])
                if mask.any():
                    w[mask] *= (n / 4.0) / w[mask].sum()
    return w


def l2_norm_rows(x: np.ndarray) -> np.ndarray:
    nrm = np.linalg.norm(x, axis=1, keepdims=True) + 1e-6
    return x / nrm


def build_vis_repr(sus: np.ndarray, ref: np.ndarray, mode: str) -> np.ndarray:
    """Construct single-patch or self-referential contrastive visual representation."""
    us = l2_norm_rows(sus.astype(np.float32))
    ur = l2_norm_rows(ref.astype(np.float32))
    if mode == "single":
        return us
    elif mode == "diff":
        return us - ur
    elif mode == "diff_abs":
        cos = (us * ur).sum(axis=1, keepdims=True)
        return np.concatenate([us - ur, np.abs(us - ur), cos], axis=1)
    elif mode == "full_srcv":
        cos = (us * ur).sum(axis=1, keepdims=True)
        return np.concatenate([us, us - ur, np.abs(us - ur), cos], axis=1)
    raise ValueError(mode)


def fit_and_score_logreg(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    w_tr: np.ndarray,
    X_all: np.ndarray,
    C: float = 0.05,
    pca_dim: Optional[int] = None,
) -> np.ndarray:
    scaler = StandardScaler()
    Xs_tr = scaler.fit_transform(X_tr)
    Xs_all = scaler.transform(X_all)
    if pca_dim is not None and Xs_tr.shape[1] > pca_dim:
        # Fast SVD projection fit ONLY on fit_clean
        mean = Xs_tr.mean(axis=0, keepdims=True)
        _, _, vt = np.linalg.svd(Xs_tr - mean, full_matrices=False)
        proj = vt[:pca_dim].T
        Xs_tr = (Xs_tr - mean) @ proj
        Xs_all = (Xs_all - mean) @ proj
    clf = LogisticRegression(C=C, max_iter=1000, solver="lbfgs")
    clf.fit(Xs_tr, y_tr, sample_weight=w_tr)
    return clf.decision_function(Xs_all).astype(np.float64)


def barf_fuse_scalar(
    a: float, b: float, zv: float,
    delta_max: float = 0.50, temp: float = 3.5, kappa: float = 0.8,
    alpha0: float = 1.0, beta: float = 4.5, rp0_confirm_only: bool = False,
) -> float:
    z_sum = a + b
    rp = a > 0.0
    pp = b > 0.0
    if rp == pp:
        return z_sum
    e = math.tanh(zv / temp)
    if rp:
        return z_sum + math.exp(-kappa * abs(z_sum)) * delta_max * e
    else:
        if rp0_confirm_only and e < 0.0:
            return z_sum
        return z_sum + alpha0 * math.exp(-beta * max(0.0, b)) * math.exp(-kappa * abs(z_sum)) * delta_max * e


def eval_suite_end2end(
    all_rows: List[Dict[str, Any]],
    score_by_key: Dict[str, float],
    split_name: str,
    fuse_kwargs: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    ds_list = sorted(set(r["dataset"] for r in all_rows))
    tot_c = nc1_c = nc1_n = 0
    w2r = r2w = rp1_net = rp0_net = 0
    aucs, fprs = [], []
    per_ds = {}
    for ds in ds_list:
        sub = [r for r in all_rows if r["dataset"] == ds]
        gts, scs = [], []
        c = fp = au = 0
        for r in sub:
            zf = float(r["z_sum"])
            if r["dis"] and fuse_kwargs is not None:
                k = f"{split_name}:{r['idx']}_{int(r['rp'])}"
                zv = score_by_key[k]
                zf = barf_fuse_scalar(float(r["a"]), float(r["b"]), zv, **fuse_kwargs)
                if (zf > 0.0) != (float(r["z_sum"]) > 0.0):
                    if (zf > 0.0) == bool(r["gt_fake"]):
                        w2r += 1
                        rp1_net += 1 if r["rp"] else 0
                        rp0_net += 0 if r["rp"] else 1
                    else:
                        r2w += 1
                        rp1_net -= 1 if r["rp"] else 0
                        rp0_net -= 0 if r["rp"] else 1
            pred = zf > 0.0
            if pred == bool(r["gt_fake"]):
                c += 1
            if not bool(r["gt_fake"]):
                au += 1
                if pred:
                    fp += 1
            gts.append(int(bool(r["gt_fake"])))
            scs.append(zf)
        tot_c += c
        if ds != "casia1":
            nc1_c += c
            nc1_n += len(sub)
        a_ds = safe_auc(np.asarray(gts), np.asarray(scs))
        if a_ds is not None:
            aucs.append(a_ds)
        if au > 0:
            fprs.append(fp / au)
        per_ds[ds] = {"acc": round(c / len(sub), 4), "auroc": round(a_ds, 4) if a_ds is not None else None}
    return {
        "w_acc": round(tot_c / len(all_rows), 4),
        "nc1_acc": round(nc1_c / nc1_n, 4) if nc1_n else None,
        "macro_auroc": round(sum(aucs) / len(aucs), 4) if aucs else None,
        "macro_fpr": round(sum(fprs) / len(fprs), 4) if fprs else None,
        "net_flips": w2r - r2w,
        "w2r": w2r,
        "r2w": r2w,
        "rp1_net": rp1_net,
        "rp0_net": rp0_net,
        "per_ds": per_ds,
    }


def analyze_p1(p1_path: Path) -> Dict[str, Any]:
    rows = json.loads(p1_path.read_text(encoding="utf-8"))
    print("\n================ [P1] ZERO-SHOT SRCV DUAL-ORDER DEBIASING ================")
    groups = [
        ("GRIP (real human PNG)", [r for r in rows if r["split"] == "eval_grip"]),
        ("DSO (lossless PNG)", [r for r in rows if r["dataset"] == "dso"]),
        ("Korus (lossless TIF)", [r for r in rows if r["dataset"] == "korus"]),
        ("Coverage (lossless TIF)", [r for r in rows if r["dataset"] == "coverage"]),
        ("AutoSplice (OOD JPG)", [r for r in rows if r["split"] == "eval_autosplice"]),
        ("SID-P1 ALL (149)", [r for r in rows if r["split"] == "eval_sid_p1"]),
        ("SID-P1 patched-37", [r for r in rows if r["split"] == "eval_sid_p1" and r["crop_source"] == "rgb_box_patched"]),
    ]
    out = {}
    s_means, sym_means = [], []
    print(f"{'Group':24s} | {'N':>3s} | {'z_single mean (AU/TP) AUC':>30s} | {'z_sym mean (AU/TP) AUC':>30s} | {'NP++_sym AUC':>12s}")
    for name, sub in groups:
        if not sub:
            continue
        y = np.asarray([int(r["gt_fake"]) for r in sub])
        z1 = np.asarray([r["z_single"] for r in sub])
        zs = np.asarray([r["z_sym"] for r in sub])
        a1 = safe_auc(y, z1)
        as_ = safe_auc(y, zs)
        au1 = z1[y == 0].mean() if (y == 0).any() else float("nan")
        tp1 = z1[y == 1].mean() if (y == 1).any() else float("nan")
        aus = zs[y == 0].mean() if (y == 0).any() else float("nan")
        tps = zs[y == 1].mean() if (y == 1).any() else float("nan")
        np_sub = [r for r in sub if r.get("z_np_sym") is not None]
        np_auc = safe_auc(np.asarray([int(r["gt_fake"]) for r in np_sub]), np.asarray([r["z_np_sym"] for r in np_sub])) if np_sub else None
        if name not in ("SID-P1 patched-37",):
            s_means.append(float(z1.mean()))
            sym_means.append(float(zs.mean()))
        out[name] = {
            "n": len(sub),
            "single_mean": round(float(z1.mean()), 3), "single_au": round(float(au1), 3), "single_tp": round(float(tp1), 3),
            "single_auc": round(a1, 4) if a1 is not None else None,
            "sym_mean": round(float(zs.mean()), 3), "sym_au": round(float(aus), 3), "sym_tp": round(float(tps), 3),
            "sym_auc": round(as_, 4) if as_ is not None else None,
            "np_sym_auc": round(np_auc, 4) if np_auc is not None else None,
        }
        np_s = f"{np_auc:.4f}" if np_auc is not None else "    -   "
        a1_s = f"{a1:.4f}" if a1 is not None else "  -   "
        as_s = f"{as_:.4f}" if as_ is not None else "  -   "
        print(f"{name:24s} | {len(sub):3d} | {z1.mean():+6.2f} ({au1:+5.2f}/{tp1:+5.2f}) {a1_s} | {zs.mean():+6.2f} ({aus:+5.2f}/{tps:+5.2f}) {as_s} | {np_s:>12s}")
    std1 = float(np.std(s_means))
    std2 = float(np.std(sym_means))
    red = 100.0 * (1.0 - std2 / max(std1, 1e-6))
    print(f"  >> Cross-domain std(z_mean): z_single={std1:.3f} -> z_sym={std2:.3f} (reduction = {red:+.1f}%)")
    out["cross_domain_std_single"] = round(std1, 4)
    out["cross_domain_std_sym"] = round(std2, 4)
    out["std_reduction_pct"] = round(red, 2)
    return out


def summarize_scores(tag: str, scores: np.ndarray, items: List[Dict[str, Any]]) -> Dict[str, Any]:
    y = np.asarray([int(x["gt_fake"]) for x in items])
    rp = np.asarray([bool(x["rp"]) for x in items])
    b = np.asarray([float(x["b"]) for x in items])
    sp = np.asarray([x["split"] for x in items])
    ds = np.asarray([x["dataset"] for x in items])
    csrc = np.asarray([x["crop_source"] for x in items])

    slices = {
        "GRIP_all": (sp == "eval_grip"),
        "GRIP_rp1": (sp == "eval_grip") & rp,
        "GRIP_rp0": (sp == "eval_grip") & (~rp),
        "AS_all": (sp == "eval_autosplice"),
        "AS_rp1": (sp == "eval_autosplice") & rp,
        "AS_rp0_lo": (sp == "eval_autosplice") & (~rp) & (b <= 0.45),
        "AS_rp0_hi": (sp == "eval_autosplice") & (~rp) & (b > 0.45),
        "C7_rp1": (sp == "eval_classic7") & rp,
        "C7_rp0_lo": (sp == "eval_classic7") & (~rp) & (b <= 0.45),
        "C7_rp0_hi": (sp == "eval_classic7") & (~rp) & (b > 0.45),
        "DSO_rp0": (sp == "eval_classic7") & (ds == "dso") & (~rp),
        "Korus_rp0": (sp == "eval_classic7") & (ds == "korus") & (~rp),
        "P1_all": (sp == "eval_sid_p1"),
        "P1_pat37": (sp == "eval_sid_p1") & (csrc == "rgb_box_patched"),
        "P1_rp0_lo": (sp == "eval_sid_p1") & (~rp) & (b <= 0.45),
        "P2_all": (sp == "eval_sid_p2"),
    }
    res = {}
    means = []
    for k, m in slices.items():
        if m.sum() < 2:
            res[k] = None
            continue
        a = safe_auc(y[m], scores[m])
        res[k] = round(a, 4) if a is not None else None
        if k in ("GRIP_all", "AS_all", "C7_rp1", "P1_all", "P2_all"):
            means.append(float(scores[m].mean()))
    res["z_spread_std"] = round(float(np.std(means)), 3)
    res["P1_pat37_tp_mean"] = round(float(scores[slices["P1_pat37"] & (y == 1)].mean()), 3) if (slices["P1_pat37"] & (y == 1)).any() else None
    res["P1_pat37_au_mean"] = round(float(scores[slices["P1_pat37"] & (y == 0)].mean()), 3) if (slices["P1_pat37"] & (y == 0)).any() else None
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--probe-root", default="/root/autodl-tmp/dr_foagent_clean/step4_arbiter/v4_probe")
    args = ap.parse_args()
    pr = Path(args.probe_root)
    fd = pr / "features"

    pkg = json.loads((pr / "v4_probe_manifest.json").read_text(encoding="utf-8"))
    items = pkg["dis_items"]
    n = len(items)
    keys = [x["key"] for x in items]

    phys_npz = np.load(fd / "phys_internals.npz", allow_pickle=True)
    assert list(phys_npz["keys"]) == keys
    phys_vec = np.nan_to_num(phys_npz["phys_vec"].astype(np.float32), nan=0.0, posinf=5.0, neginf=-5.0)
    c_sus = phys_npz["c_sus"].astype(np.float32)
    c_ref = phys_npz["c_ref"].astype(np.float32)

    q4 = np.load(fd / "vlm_embed_qwen4b.npz", allow_pickle=True)
    md = np.load(fd / "vlm_embed_md200.npz", allow_pickle=True)
    assert list(q4["keys"]) == keys and list(md["keys"]) == keys

    report: Dict[str, Any] = {"manifest_sha256_16": pkg["manifest_sha256_16"]}

    # P1 Report
    if (fd / "p1_srcv_zeroshot.json").is_file():
        report["P1_zeroshot_srcv"] = analyze_p1(fd / "p1_srcv_zeroshot.json")

    # Training slice (STRICTLY fit_clean ONLY!)
    fit_mask = np.asarray([x["split"] == "fit_clean" for x in items])
    fit_items = [x for x in items if x["split"] == "fit_clean"]
    y_all = np.asarray([int(x["gt_fake"]) for x in items])
    y_tr = y_all[fit_mask]
    w_tr = balanced_weights(fit_items)
    z_sum_all = np.asarray([float(x["z_sum"]) for x in items])
    rp_all = np.asarray([bool(x["rp"]) for x in items])

    # Role-interaction helper: also test role-specific models vs unified model
    def fit_unified(X: np.ndarray, C: float = 0.05, pca_dim: Optional[int] = 128) -> np.ndarray:
        return fit_and_score_logreg(X[fit_mask], y_tr, w_tr, X, C=C, pca_dim=pca_dim)

    def fit_role_split(X: np.ndarray, C: float = 0.05, pca_dim: Optional[int] = 128) -> np.ndarray:
        sc = np.zeros(n, dtype=np.float64)
        for rpv in (True, False):
            m_tr = fit_mask & (rp_all == rpv)
            m_ev = (rp_all == rpv)
            # Re-balance within role
            sub_items = [items[i] for i in range(n) if m_tr[i]]
            w_sub = np.ones(len(sub_items), dtype=np.float64)
            ds_l = sorted(set(x["dataset"] for x in sub_items))
            for _ in range(15):
                for ds in ds_l:
                    for g in (False, True):
                        mm = np.array([x["dataset"] == ds and x["gt_fake"] == g for x in sub_items])
                        if mm.any():
                            w_sub[mm] *= (len(sub_items) / (2.0 * len(ds_l))) / w_sub[mm].sum()
            sc[m_ev] = fit_and_score_logreg(X[m_tr], y_all[m_tr], w_sub, X[m_ev], C=C, pca_dim=pca_dim)
        return sc

    # Build candidate feature matrices
    cmnext_diff = build_vis_repr(c_sus, c_ref, "diff_abs")
    cands: Dict[str, Tuple[str, np.ndarray, float, Optional[int]]] = {
        "0_upstream_z_sum": ("raw", z_sum_all, 0.0, None),
        # P2: Visual Backbone & SRCV Diff PK
        "P2_q4_ViT_single": ("uni", build_vis_repr(q4["v_sus"], q4["v_ref"], "single"), 0.02, 128),
        "P2_q4_ViT_diffAbs": ("uni", build_vis_repr(q4["v_sus"], q4["v_ref"], "diff_abs"), 0.02, 128),
        "P2_q4_LLM_single": ("uni", build_vis_repr(q4["h_sus"], q4["h_ref"], "single"), 0.02, 128),
        "P2_q4_LLM_diffAbs": ("uni", build_vis_repr(q4["h_sus"], q4["h_ref"], "diff_abs"), 0.02, 128),
        "P2_q4_LLM_fullSRCV": ("uni", build_vis_repr(q4["h_sus"], q4["h_ref"], "full_srcv"), 0.01, 160),
        "P2_md200_ViT_single": ("uni", build_vis_repr(md["v_sus"], md["v_ref"], "single"), 0.02, 128),
        "P2_md200_ViT_diffAbs": ("uni", build_vis_repr(md["v_sus"], md["v_ref"], "diff_abs"), 0.02, 128),
        "P2_md200_LLM_single": ("uni", build_vis_repr(md["h_sus"], md["h_ref"], "single"), 0.02, 128),
        "P2_md200_LLM_diffAbs": ("uni", build_vis_repr(md["h_sus"], md["h_ref"], "diff_abs"), 0.02, 128),
        "P2_md200_LLM_fullSRCV": ("uni", build_vis_repr(md["h_sus"], md["h_ref"], "full_srcv"), 0.01, 160),
        # P3: Native Physical Modalities (conf + anom_logit + NP++ + Bayar + SRM + CMNeXt-s4)
        "P3_phys36_stats": ("uni", phys_vec, 0.05, None),
        "P3_phys36_roleSplit": ("role", phys_vec, 0.05, None),
        "P3_cmnext_s4_diffAbs": ("uni", cmnext_diff, 0.02, 96),
        "P3_physAll_uni": ("uni", np.concatenate([phys_vec, cmnext_diff], axis=1), 0.02, 96),
        "P3_physAll_roleSplit": ("role", np.concatenate([phys_vec, cmnext_diff], axis=1), 0.02, 96),
        # P4: Twin-Diff Dual-Stream (Visual SRCV + Native Physical Contrast)
        "P4_TwinDiff_q4LLM_phys_uni": ("uni", np.concatenate([build_vis_repr(q4["h_sus"], q4["h_ref"], "diff_abs"), phys_vec], axis=1), 0.01, 128),
        "P4_TwinDiff_q4LLM_phys_role": ("role", np.concatenate([build_vis_repr(q4["h_sus"], q4["h_ref"], "diff_abs"), phys_vec], axis=1), 0.01, 128),
        "P4_TwinDiff_q4Full_physAll_uni": ("uni", np.concatenate([build_vis_repr(q4["h_sus"], q4["h_ref"], "full_srcv"), phys_vec, cmnext_diff], axis=1), 0.01, 160),
        "P4_TwinDiff_md200LLM_phys_uni": ("uni", np.concatenate([build_vis_repr(md["h_sus"], md["h_ref"], "diff_abs"), phys_vec], axis=1), 0.01, 128),
        "P4_TwinDiff_md200Full_physAll": ("uni", np.concatenate([build_vis_repr(md["h_sus"], md["h_ref"], "full_srcv"), phys_vec, cmnext_diff], axis=1), 0.01, 160),
        "P4_TwinDiff_dualVLM_physAll": ("uni", np.concatenate([
            build_vis_repr(q4["h_sus"], q4["h_ref"], "diff_abs"),
            build_vis_repr(md["h_sus"], md["h_ref"], "diff_abs"),
            phys_vec, cmnext_diff,
        ], axis=1), 0.008, 160),
    }

    all_scores: Dict[str, np.ndarray] = {}
    probe_tbl: Dict[str, Dict[str, Any]] = {}
    print("\n================ [P2 & P3] FROZEN VISUAL BACKBONE + NATIVE PHYSICAL CONTRAST PROBES ================")
    hdr = f"{'Model':30s} | {'GRIP':>6s} | {'AS_r1':>6s} | {'AS_r0L':>6s} | {'C7_r1':>6s} | {'C7_r0L':>6s} | {'C7_r0H':>6s} | {'DSO_r0':>6s} | {'P1_all':>6s} | {'P1_p37':>6s} | {'p37_TP':>6s} | {'P2_all':>6s} | {'zSpd':>5s}"
    print(hdr)
    for cname, (kind, X, C_val, pdim) in cands.items():
        if kind == "raw":
            sc = X
        elif kind == "uni":
            sc = fit_unified(X, C=C_val, pca_dim=pdim)
        else:
            sc = fit_role_split(X, C=C_val, pca_dim=pdim)
        all_scores[cname] = sc
        st = summarize_scores(cname, sc, items)
        probe_tbl[cname] = st
        def f4(v): return f"{v:6.4f}" if v is not None else "   -  "
        def f2(v): return f"{v:+6.2f}" if v is not None else "   -  "
        print(
            f"{cname:30s} | {f4(st['GRIP_all'])} | {f4(st['AS_rp1'])} | {f4(st['AS_rp0_lo'])} | "
            f"{f4(st['C7_rp1'])} | {f4(st['C7_rp0_lo'])} | {f4(st['C7_rp0_hi'])} | {f4(st['DSO_rp0'])} | "
            f"{f4(st['P1_all'])} | {f4(st['P1_pat37'])} | {f2(st['P1_pat37_tp_mean'])} | {f4(st['P2_all'])} | {st['z_spread_std']:5.2f}"
        )
    report["P2_P3_probe_table"] = probe_tbl

    # P4 End-to-End Full Suite Verification (Select TOP candidates ONLY by GRIP + AutoSplice external validation!)
    ext_ranked = []
    for cname, st in probe_tbl.items():
        if cname == "0_upstream_z_sum":
            continue
        g_auc = st["GRIP_all"] or 0.5
        a_auc = st["AS_all"] or 0.5
        ext_ranked.append((0.5 * g_auc + 0.5 * a_auc, cname, g_auc, a_auc))
    ext_ranked.sort(reverse=True)
    top_names = [x[1] for x in ext_ranked[:6]]
    print("\n[P4] Top-6 candidates selected STRICTLY by External Validation (0.5*GRIP + 0.5*AutoSplice):")
    for sc_ext, cname, g_a, a_a in ext_ranked[:6]:
        print(f"  {cname:32s}: ext_avg={sc_ext:.4f} (GRIP={g_a:.4f}, AutoSplice={a_a:.4f})")

    all_rows_by = pkg["all_rows_by_suite"]
    p4_results: Dict[str, Any] = {}
    base_res = {sn: eval_suite_end2end(rows, {}, sn, None) for sn, rows in all_rows_by.items()}
    base_f9 = (4148 * base_res["eval_classic7"]["w_acc"] + 1440 * 0.6933 + 20000 * base_res["eval_sid_p1"]["w_acc"]) / 25588.0
    p4_results["0_cbcbc_baseline"] = {**base_res, "full9_p1_est": round(base_f9, 4)}

    barf_configs = [
        ("barf_b4.5_d0.50", dict(delta_max=0.50, temp=3.5, kappa=0.8, alpha0=1.0, beta=4.5, rp0_confirm_only=False)),
        ("barf_b4.5_confOnly", dict(delta_max=0.50, temp=3.5, kappa=0.8, alpha0=1.0, beta=4.5, rp0_confirm_only=True)),
        ("barf_rp1Only_d0.50", dict(delta_max=0.50, temp=3.5, kappa=0.8, alpha0=0.0, beta=4.5, rp0_confirm_only=False)),
        ("barf_b2.0_d0.50", dict(delta_max=0.50, temp=3.5, kappa=0.8, alpha0=1.0, beta=2.0, rp0_confirm_only=False)),
    ]

    print("\n================ [P4] TWIN-DIFF + BARF END-TO-END FULL-SUITE SCORECARD ================")
    print(f"{'Candidate + BARF':44s} | {'GRIP':>6s} | {'C7':>6s} | {'NC1':>6s} | {'C6_AUC':>6s} | {'FPR':>5s} | {'DSO':>5s} | {'ITW':>5s} | {'AS_ACC/AUC':>13s} | {'P1_ACC/AUC':>13s} | {'P2_ACC/AUC':>13s} | {'Full9':>6s}")

    def print_row(label, rdict):
        gr = rdict["eval_grip"]
        c7 = rdict["eval_classic7"]
        as_m = rdict["eval_autosplice"]
        p1 = rdict["eval_sid_p1"]
        p2 = rdict["eval_sid_p2"]
        f9 = rdict["full9_p1_est"]
        print(
            f"{label:44s} | {gr['w_acc']*100:5.2f}% | {c7['w_acc']*100:5.2f}% | {c7['nc1_acc']*100:5.2f}% | "
            f"{c7['macro_auroc']:6.4f} | {c7['macro_fpr']*100:4.1f}% | "
            f"{c7['per_ds']['dso']['acc']*100:4.1f}% | {c7['per_ds']['in_the_wild']['acc']*100:4.1f}% | "
            f"{as_m['w_acc']*100:5.2f}%/{as_m['macro_auroc']:.4f} | "
            f"{p1['w_acc']*100:5.2f}%/{p1['macro_auroc']:.4f} | "
            f"{p2['w_acc']*100:5.2f}%/{p2['macro_auroc']:.4f} | {f9*100:5.2f}%"
        )

    print_row("0_cbcbc_baseline", p4_results["0_cbcbc_baseline"])

    for cname in top_names:
        sc = all_scores[cname]
        # Scale score cleanly by fit_clean std (ZERO test-set stats!) so T=3.5 operates in calibrated range
        fit_std = float(np.std(sc[fit_mask])) + 1e-6
        sc_cal = sc * (2.0 / fit_std)
        smap = {k: float(v) for k, v in zip(keys, sc_cal)}
        for bname, bkw in barf_configs:
            label = f"{cname[:25]}+{bname}"
            res = {sn: eval_suite_end2end(rows, smap, sn, bkw) for sn, rows in all_rows_by.items()}
            f9 = (4148 * res["eval_classic7"]["w_acc"] + 1440 * 0.6933 + 20000 * res["eval_sid_p1"]["w_acc"]) / 25588.0
            res["full9_p1_est"] = round(f9, 4)
            p4_results[label] = res
            print_row(label, res)

    report["P4_end2end"] = p4_results
    out_p = pr / "stage1_probe_report.json"
    out_p.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\n[SAVED] {out_p}", flush=True)


if __name__ == "__main__":
    main()

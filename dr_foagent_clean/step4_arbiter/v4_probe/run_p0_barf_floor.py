#!/usr/bin/env python3
"""Stage-1 P0 Probe: Unified Sample-Hash Check & Zero-Retrain BARF Floor Calibration (Pure CPU).

Verifies exact sample alignment across Classic-7, AutoSplice, SID-500 P1, and SID-500 P2,
and establishes the deterministic BARF (Bounded Asymmetric Reliability Fusion) zero-retrain floor
on existing clean 4C-v2 scores before running any GPU probes.
"""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

STD_RGB_C7 = 4.1551
STD_PHYS_C7 = 2.8391


def auc_rank(y: List[bool], s: List[float]) -> Optional[float]:
    pairs = sorted(zip(s, y))
    n1 = sum(1 for _, yi in pairs if yi)
    n0 = len(pairs) - n1
    if n0 == 0 or n1 == 0:
        return None
    rank_sum = 0.0
    i = 0
    while i < len(pairs):
        j = i
        while j < len(pairs) and pairs[j][0] == pairs[i][0]:
            j += 1
        avg_r = 0.5 * (i + 1 + j)
        for k in range(i, j):
            if pairs[k][1]:
                rank_sum += avg_r
        i = j
    return (rank_sum - n1 * (n1 + 1) / 2.0) / (n0 * n1)


def barf_fuse(
    a: float,
    b: float,
    zv: float,
    delta_max: float = 0.50,
    temp: float = 3.5,
    kappa: float = 0.8,
    alpha0: float = 1.0,
    beta: float = 4.5,
    rp0_confirm_only: bool = False,
    conf_deadzone: float = 0.0,
) -> float:
    z_sum = a + b
    rp = a > 0.0
    pp = b > 0.0
    if rp == pp:
        return z_sum
    e = math.tanh(zv / temp)
    if abs(e) < conf_deadzone:
        return z_sum
    if rp:
        w = math.exp(-kappa * abs(z_sum))
        return z_sum + w * delta_max * e
    else:
        if rp0_confirm_only and e < 0.0:
            return z_sum
        w = alpha0 * math.exp(-beta * max(0.0, b)) * math.exp(-kappa * abs(z_sum))
        return z_sum + w * delta_max * e


def eval_rows(rows: List[Dict[str, Any]], fuse_fn) -> Dict[str, Any]:
    ds_list = sorted(set(r["ds"] for r in rows))
    tot_c = 0
    tot_n = len(rows)
    nc1_c = nc1_n = 0
    w2r = r2w = rp1_net = rp0_net = 0
    aucs = []
    fprs = []
    per_ds = {}
    for ds in ds_list:
        sub = [r for r in rows if r["ds"] == ds]
        gts, scs = [], []
        c = fp = au = 0
        for r in sub:
            zf = fuse_fn(r)
            pred = zf > 0.0
            if r["dis"] and pred != (r["z_sum"] > 0.0):
                if pred == r["gt"]:
                    w2r += 1
                    if r["rp"]:
                        rp1_net += 1
                    else:
                        rp0_net += 1
                else:
                    r2w += 1
                    if r["rp"]:
                        rp1_net -= 1
                    else:
                        rp0_net -= 1
            if pred == r["gt"]:
                c += 1
            if not r["gt"]:
                au += 1
                if pred:
                    fp += 1
            gts.append(r["gt"])
            scs.append(zf)
        tot_c += c
        if ds != "casia1":
            nc1_c += c
            nc1_n += len(sub)
        a_ds = auc_rank(gts, scs)
        if a_ds is not None:
            aucs.append(a_ds)
        if au > 0:
            fprs.append(fp / au)
        per_ds[ds] = {"acc": round(c / len(sub), 4), "auroc": round(a_ds, 4) if a_ds is not None else None}
    return {
        "w_acc": round(tot_c / tot_n, 4),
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


def main() -> None:
    root = Path(__file__).resolve().parents[2]
    v3_rep = json.loads((root / "step4_arbiter/runs_4c_v3/v3_primary_bd/eval_v3_primary_bd_step234.json").read_text())
    v2_dir = root / "step4_arbiter/runs_4c_v2_routeA/4c_v2_routeA_stageB_step12_score_cache"

    # Build Classic-7
    c7_man = json.loads((root / "step0_anchors/classic7_manifest.json").read_text())
    c7_rgb = {int(r["idx"]): r for r in json.loads((root / "step1_agent_rgb/eval_runs/md_step200/classic7_merged.json").read_text())}
    c7_phys = {int(r["idx"]): r for r in json.loads((root / "step3_phase2_cache/classic7_phys/frozen_mmfusion_v1_classic7.json").read_text())}
    c7_v2 = json.loads((v2_dir / "classic7_z_arb_cache.json").read_text())
    b_c7 = v3_rep["suites"]["classic7"]["cb_cbc_shifts"]

    def make_rows(man, rgb_by, phys_by, v2_map, shifts):
        out = []
        for m in man:
            idx = int(m["idx"])
            ds = m["dataset"]
            gt = bool(m["gt_fake"])
            zc = float(rgb_by[idx]["z_rgb_exact"]) - float(shifts[ds])
            zp = float(phys_by[idx]["z_mmf_v1"])
            a = zc / STD_RGB_C7
            b = zp / STD_PHYS_C7
            rp = a > 0.0
            pp = b > 0.0
            key = f"{idx}_{int(rp)}"
            out.append({
                "idx": idx, "ds": ds, "gt": gt, "a": a, "b": b, "z_sum": a + b,
                "rp": rp, "pp": pp, "dis": (rp != pp), "zv": v2_map.get(key),
                "has_box": bool(rgb_by[idx].get("has_valid_box")),
            })
        return out

    c7_rows = make_rows(c7_man, c7_rgb, c7_phys, c7_v2, b_c7)

    # SID-500 P1 & P2
    sid_dir = root / "step3_phase2_cache/native_sidset_s500_probe"
    sid_man = json.loads((sid_dir / "native_sidset_s500_png832_manifest.json").read_text())
    sid_phys = {int(r["idx"]): r for r in json.loads((sid_dir / "frozen_mmfusion_v1_native_sidset_s500.json").read_text())}
    sid_p1_rgb = {int(r["idx"]): r for r in json.loads((sid_dir / "md200_rgb_mapped.json").read_text())}
    sid_p2_raw = {int(r["idx"]): r for r in json.loads((sid_dir / "md_step200_native_png832_exact.json").read_text())}
    sid_p2_rgb = {}
    for k, rec in sid_p2_raw.items():
        mr = dict(sid_p1_rgb[k])
        mr["z_rgb_exact"] = float(rec["z_rgb_exact"])
        mr["has_valid_box"] = bool(float(rec["z_rgb_exact"]) > 0.0 and sid_p1_rgb[k].get("has_valid_box"))
        sid_p2_rgb[k] = mr
    p1_v2 = json.loads((v2_dir / "sid500_p1_hf_z_arb_cache.json").read_text())
    p2_v2 = json.loads((v2_dir / "sid500_p2_png_z_arb_cache.json").read_text())
    p1_rows = make_rows(sid_man, sid_p1_rgb, sid_phys, p1_v2, v3_rep["suites"]["sid500_p1_hf"]["cb_cbc_shifts"])
    p2_rows = make_rows(sid_man, sid_p2_rgb, sid_phys, p2_v2, v3_rep["suites"]["sid500_p2_png"]["cb_cbc_shifts"])

    # AutoSplice LOSO (from saved loso_modern_autosplice.json all_rows)
    as_pkg = json.loads((root / "step4_arbiter/v3_pool/dataset_l2_v3/loso_modern_autosplice.json").read_text())
    as_v2 = json.loads((v2_dir / "autosplice_loso_z_arb_cache.json").read_text())
    as_rows = []
    for r in as_pkg["all_rows"]:
        idx = int(r["idx"])
        a = float(r["a"])
        b = float(r["b"])
        rp = a > 0.0
        pp = b > 0.0
        key = f"{idx}_{int(rp)}"
        as_rows.append({
            "idx": idx, "ds": "autosplice", "gt": bool(r["gt_fake"]),
            "a": a, "b": b, "z_sum": a + b, "rp": rp, "pp": pp, "dis": (rp != pp),
            "zv": as_v2.get(key), "has_box": True,
        })

    suites = {"classic7": c7_rows, "autosplice": as_rows, "sid_p1": p1_rows, "sid_p2": p2_rows}
    hashes = {}
    for sname, srows in suites.items():
        dis_keys = sorted(f"{r['idx']}_{int(r['rp'])}" for r in srows if r["dis"])
        miss = sum(1 for r in srows if r["dis"] and r["zv"] is None)
        hashes[sname] = {
            "n_total": len(srows),
            "n_dis": len(dis_keys),
            "missing_v2": miss,
            "dis_sha256_12": hashlib.sha256(",".join(dis_keys).encode()).hexdigest()[:12],
        }
    print("=== P0 Unified Sample Hash Audit ===")
    print(json.dumps(hashes, indent=2))

    presets = {
        "0_cbcbc_baseline": lambda r: r["z_sum"],
        "1_v2_sym_g0.15": lambda r: r["z_sum"] + (0.15 * r["zv"] if r["dis"] else 0.0),
        "2_v2_rp1_only_g0.08": lambda r: r["z_sum"] + (0.08 * r["zv"] if (r["dis"] and r["rp"]) else 0.0),
        "3_v2_barf_b4.5_d0.50": lambda r: barf_fuse(r["a"], r["b"], r["zv"], delta_max=0.50, temp=3.5, kappa=0.8, alpha0=1.0, beta=4.5) if r["dis"] else r["z_sum"],
        "4_v2_barf_b4.5_confirmOnly": lambda r: barf_fuse(r["a"], r["b"], r["zv"], delta_max=0.50, temp=3.5, kappa=0.8, alpha0=1.0, beta=4.5, rp0_confirm_only=True) if r["dis"] else r["z_sum"],
        "5_v2_barf_b4.5_dz0.5": lambda r: barf_fuse(r["a"], r["b"], r["zv"], delta_max=0.50, temp=3.5, kappa=0.8, alpha0=1.0, beta=4.5, conf_deadzone=0.5) if r["dis"] else r["z_sum"],
    }

    summary = {"hashes": hashes, "results": {}}
    print("\n=== P0 Zero-Retrain BARF Floor Scorecard (on clean V2 scores) ===")
    print(f"{'Preset':28s} | {'C7':>6s} | {'NC1':>6s} | {'C6_AUC':>6s} | {'FPR':>5s} | {'DSO':>5s} | {'ITW':>5s} | {'AS_ACC/AUC':>13s} | {'P1_ACC/AUC':>13s} | {'P2_ACC/AUC':>13s} | {'Full9':>6s}")
    for pname, fn in presets.items():
        res = {sn: eval_rows(sr, fn) for sn, sr in suites.items()}
        c7 = res["classic7"]
        as_m = res["autosplice"]
        p1 = res["sid_p1"]
        p2 = res["sid_p2"]
        f9 = (4148 * c7["w_acc"] + 1440 * 0.6933 + 20000 * p1["w_acc"]) / 25588.0
        res["full9_p1_est"] = round(f9, 4)
        summary["results"][pname] = res
        print(
            f"{pname:28s} | {c7['w_acc']*100:5.2f}% | {c7['nc1_acc']*100:5.2f}% | "
            f"{c7['macro_auroc']:6.4f} | {c7['macro_fpr']*100:4.1f}% | "
            f"{c7['per_ds']['dso']['acc']*100:4.1f}% | {c7['per_ds']['in_the_wild']['acc']*100:4.1f}% | "
            f"{as_m['w_acc']*100:5.2f}%/{as_m['macro_auroc']:.4f} | "
            f"{p1['w_acc']*100:5.2f}%/{p1['macro_auroc']:.4f} | "
            f"{p2['w_acc']*100:5.2f}%/{p2['macro_auroc']:.4f} | {f9*100:5.2f}%"
        )

    out_p = root / "step4_arbiter/v4_probe/p0_barf_floor.json"
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\n[SAVED] {out_p}")


if __name__ == "__main__":
    main()

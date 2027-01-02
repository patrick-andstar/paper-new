#!/usr/bin/env python3
"""Step 3A (1-min Pure CPU): Audit specnet_p0_2_scores.json high-confidence gating & MMFv1 tile aggregation (max vs top2_mean)."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Dict, List

import numpy as np
from sklearn.metrics import roc_auc_score

CLEAN_ROOT = Path("/root/autodl-tmp/dr_foagent_clean")
OUT_DIR = CLEAN_ROOT / "step5_v6_native_spectral/step3_phys_probe"
sys.path.insert(0, str(CLEAN_ROOT / "common"))
from metrics_and_io import save_json  # noqa: E402


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print("================ [STEP 3A - PURE CPU] SpecNet P0-2 High-Conf Gate & MMFv1 Tile Agg Audit ================", flush=True)

    # 1. Audit MMFv1 tiled_flag & max vs top2_mean on Classic-7 (Korus/DSO) & SID-500 & GRIP
    c7_phys = json.loads((CLEAN_ROOT / "step3_phase2_cache/classic7_phys/frozen_mmfusion_v1_classic7.json").read_text())
    sid_phys = json.loads((CLEAN_ROOT / "step3_phase2_cache/native_sidset_s500_probe/frozen_mmfusion_v1_native_sidset_s500.json").read_text())
    grip_phys = json.loads((CLEAN_ROOT / "step4_arbiter/v4_probe/grip_phys/frozen_mmfusion_v1_grip_cmfd.json").read_text())

    tile_audit = {}
    for name, rows in [
        ("c7_dso", [r for r in c7_phys if r["dataset"] == "dso"]),
        ("c7_korus", [r for r in c7_phys if r["dataset"] == "korus"]),
        ("c7_all", c7_phys),
        ("sid500", sid_phys),
        ("grip", grip_phys),
    ]:
        n_tiled = sum(1 for r in rows if r.get("tiled_flag"))
        y = [int(bool(r["gt_fake"])) for r in rows]
        z_max = [float(r.get("z_tile_max", r["z_mmf_v1"])) for r in rows]
        z_top2 = [float(r.get("z_tile_top2", r["z_mmf_v1"])) for r in rows]
        auc_max = float(roc_auc_score(y, z_max)) if len(set(y)) > 1 else None
        auc_top2 = float(roc_auc_score(y, z_top2)) if len(set(y)) > 1 else None
        acc_max = float(np.mean([(z > 0) == bool(g) for z, g in zip(z_max, y)]))
        acc_top2 = float(np.mean([(z > 0) == bool(g) for z, g in zip(z_top2, y)]))
        tile_audit[name] = {
            "n": len(rows), "n_tiled": n_tiled,
            "acc_max": round(acc_max, 4), "acc_top2": round(acc_top2, 4),
            "auc_max": round(auc_max, 4) if auc_max is not None else None,
            "auc_top2": round(auc_top2, 4) if auc_top2 is not None else None,
        }
        print(f"  [MMFv1 Tile] {name:10s}: n={len(rows):4d} tiled={n_tiled:3d} | max={acc_max*100:.2f}%/{auc_max} vs top2={acc_top2*100:.2f}%/{auc_top2}", flush=True)

    # 2. Audit high-confidence gating on existing specnet_p0_2_scores.json
    sp_scores = json.loads((CLEAN_ROOT / "step5_v6_native_spectral/stage0_probes/specnet_p0_2_scores.json").read_text())
    pool_v3 = CLEAN_ROOT / "step4_arbiter/l2_v2_clean_pool_v3"
    as_man = [r for r in json.loads((pool_v3 / "l2_v2_pool_manifest.json").read_text()) if r["dataset"] == "autosplice"]
    as_phys = {int(r["idx"]): r for r in json.loads((pool_v3 / "phys_cache/frozen_mmfusion_v1_l2v2_v3_full.json").read_text())}
    c7_by = {int(r["idx"]): r for r in c7_phys}
    grip_by = {int(r["idx"]): r for r in grip_phys}

    suites = {
        "autosplice": [(int(r["idx"]), int(bool(r["gt_fake"])), float(as_phys[int(r["idx"])]["z_mmf_v1"])) for r in as_man],
        "cocoglide": [(int(r["idx"]), int(bool(r["gt_fake"])), float(r["z_mmf_v1"])) for r in c7_phys if r["dataset"] == "cocoglide"],
        "korus": [(int(r["idx"]), int(bool(r["gt_fake"])), float(r["z_mmf_v1"])) for r in c7_phys if r["dataset"] == "korus"],
        "dso": [(int(r["idx"]), int(bool(r["gt_fake"])), float(r["z_mmf_v1"])) for r in c7_phys if r["dataset"] == "dso"],
        "sid500_rejpg95": [(int(r["idx"]), int(bool(r["gt_fake"])), float(r["z_mmf_v1"])) for r in sid_phys],
        "grip": [(int(r["idx"]), int(bool(r["gt_fake"])), float(r["z_mmf_v1"])) for r in grip_phys],
    }

    std_mmf = 2.8391
    z_as_sp = np.asarray([float(sp_scores["autosplice"][str(i)]) for i, _, _ in suites["autosplice"]], dtype=np.float64)
    med_as = float(np.median(z_as_sp))
    std_as = float(np.std(z_as_sp)) + 1e-6

    gate_audit = {}
    for tau in (0.0, 0.75, 1.0, 1.5):
        row = {}
        for sn, items in suites.items():
            ys = np.asarray([g for _, g, _ in items], dtype=int)
            ms = np.asarray([m for _, _, m in items], dtype=np.float64)
            zs = np.asarray([float(sp_scores[sn][str(i)]) for i, _, _ in items], dtype=np.float64)
            zh = (zs - med_as) / std_as
            # High-confidence deadzone gating
            eff = np.where(np.abs(zh) >= tau, np.sign(zh) * (np.abs(zh) - tau), 0.0)
            auc_m = float(roc_auc_score(ys, ms))
            auc_f = float(roc_auc_score(ys, ms / std_mmf + 0.25 * eff))
            row[sn] = {"mmf": round(auc_m, 4), "fused": round(auc_f, 4), "dauc": round(auc_f - auc_m, 4)}
        gate_audit[f"tau_{tau:.2f}"] = row
        print(
            f"  [SpecNet P0-2 Gate tau={tau:.2f}] "
            + " | ".join(f"{k}:{v['dauc']:+.4f}" for k, v in row.items()),
            flush=True,
        )

    save_json(OUT_DIR / "step3a_cpu_audit.json", {"tile_audit": tile_audit, "specnet_p0_2_gate_audit": gate_audit})
    print(f"[SAVED] {OUT_DIR / 'step3a_cpu_audit.json'}", flush=True)


if __name__ == "__main__":
    main()

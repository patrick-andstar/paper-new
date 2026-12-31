#!/usr/bin/env python3
"""Build 100% real-disagreement, 2x2 winner-balanced 832x832x3 SFT train/val set for Step 4C (L2 Arbiter).

Reuses the exact rendering & desensitized prompt functions from `run_arbiter_vlm.py` so train & eval
are 100% pixel-identical and token-identical.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np

CLEAN_ROOT = Path("/root/autodl-tmp/dr_foagent_clean")
STEP4_ROOT = CLEAN_ROOT / "step4_arbiter"
sys.path.insert(0, str(STEP4_ROOT))
sys.path.insert(0, str(CLEAN_ROOT / "common"))

from run_arbiter_vlm import (  # noqa: E402
    ARBITER_SYSTEM_PROMPT,
    build_desensitized_user_prompt,
    compute_crop_and_delta_mode,
    render_3views,
)


def quadrant_label(gt_fake: bool, rgb_pred: bool, phys_pred: bool) -> str:
    if rgb_pred == phys_pred:
        return "Q1" if (rgb_pred == gt_fake) else "Q4"
    # Disagreement:
    # Q2 = Phys wins, RGB wrong; Q3 = RGB wins, Phys wrong
    if phys_pred == gt_fake:
        return "Q2-FP" if (not gt_fake) else "Q2-FN"
    return "Q3-FP" if (not gt_fake) else "Q3-FN"


def domain_balanced_take(items: List[Dict[str, Any]], k: int, rng: random.Random) -> List[Dict[str, Any]]:
    """Round-robin sample across datasets inside a quadrant bucket so no single source dominates."""
    by_ds: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for it in items:
        by_ds[it["dataset"]].append(it)
    for v in by_ds.values():
        rng.shuffle(v)
    ds_keys = sorted(by_ds.keys())
    out: List[Dict[str, Any]] = []
    ptrs = {d: 0 for d in ds_keys}
    while len(out) < k:
        progressed = False
        for d in ds_keys:
            if ptrs[d] < len(by_ds[d]) and len(out) < k:
                out.append(by_ds[d][ptrs[d]])
                ptrs[d] += 1
                progressed = True
        if not progressed:
            break
    return out


def render_and_build_record(args_tup: Tuple[Dict[str, Any], Path, int]) -> Dict[str, Any]:
    it, img_dir, canvas_size = args_tup
    uid = it["uid"]
    vg, vl, vh = render_3views(
        native_path=it["native_path"],
        pm832_lb_path=it["pm832_lb_path"],
        crop_xyxy=it["crop_xyxy"],
        canvas_size=canvas_size,
    )
    pg = img_dir / f"{uid}_g.png"
    pl = img_dir / f"{uid}_l.png"
    ph = img_dir / f"{uid}_h.png"
    if not pg.is_file():
        vg.save(pg, format="PNG")
    if not pl.is_file():
        vl.save(pl, format="PNG")
    if not ph.is_file():
        vh.save(ph, format="PNG")

    ans = "<answer>fake</answer>" if it["gt_fake"] else "<answer>real</answer>"
    sft_rec = {
        "messages": [
            {"role": "system", "content": ARBITER_SYSTEM_PROMPT},
            {"role": "user", "content": "<image><image><image>" + it["user_prompt"]},
            {"role": "assistant", "content": ans},
        ],
        "images": [str(pg), str(pl), str(ph)],
    }
    meta_rec = {
        "idx": it["idx"],
        "uid": uid,
        "dataset": it["dataset"],
        "quadrant": it["quadrant"],
        "gt_fake": it["gt_fake"],
        "rgb_pred": it["rgb_pred"],
        "phys_pred": it["phys_pred"],
        "a": round(it["a"], 5),
        "b": round(it["b"], 5),
        "m_max": round(it["m_max"], 5),
        "area_gt05": round(it["area_gt05"], 5),
        "delta": None if it["delta"] is None else round(it["delta"], 5),
        "crop_source": it["crop_source"],
        "crop_xyxy": it["crop_xyxy"],
        "native_path": it["native_path"],
        "pm832_lb_path": it["pm832_lb_path"],
        "view_paths": [str(pg), str(pl), str(ph)],
        "user_prompt": it["user_prompt"],
    }
    return {"sft": sft_rec, "meta": meta_rec}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default=str(STEP4_ROOT / "l2_clean_pool" / "l2_pool_manifest.json"))
    ap.add_argument("--rgb-json", required=True)
    ap.add_argument("--phys-json", required=True)
    ap.add_argument("--out-dir", default=str(STEP4_ROOT / "l2_sft_data_832"))
    ap.add_argument("--canvas-size", type=int, choices=[832, 512], default=832)
    ap.add_argument("--max-per-quad", type=int, default=400)
    ap.add_argument("--val-ratio", type=float, default=0.15)
    ap.add_argument("--std-rgb", type=float, default=0.0, help="0 => unsupervised std of L2 pool itself (zero test-set contact)")
    ap.add_argument("--std-phys", type=float, default=0.0)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--workers", type=int, default=16)
    args = ap.parse_args()

    rng = random.Random(args.seed)
    manifest = json.loads(Path(args.manifest).read_text(encoding="utf-8"))
    rgb_recs = {r["idx"]: r for r in json.loads(Path(args.rgb_json).read_text(encoding="utf-8"))}
    phys_recs = {r["idx"]: r for r in json.loads(Path(args.phys_json).read_text(encoding="utf-8"))}

    zr_all = np.asarray([float(rgb_recs[m["idx"]]["z_rgb_exact"]) for m in manifest], dtype=np.float64)
    zp_all = np.asarray([float(phys_recs[m["idx"]]["z_mmf_v1"]) for m in manifest], dtype=np.float64)
    std_rgb = float(args.std_rgb) if args.std_rgb > 0 else float(np.std(zr_all))
    std_phys = float(args.std_phys) if args.std_phys > 0 else float(np.std(zp_all))
    print(f"[L2 Pool] N={len(manifest)} unsupervised std_rgb={std_rgb:.4f}, std_phys={std_phys:.4f}", flush=True)

    # Audit full pool quadrants per dataset
    quad_counts = Counter()
    buckets: Dict[str, List[Dict[str, Any]]] = defaultdict(list)

    for m in manifest:
        idx = m["idx"]
        rr, pr = rgb_recs[idx], phys_recs[idx]
        zr = float(rr["z_rgb_exact"])
        zp = float(pr["z_mmf_v1"])
        rp, pp = (zr > 0.0), (zp > 0.0)
        q = quadrant_label(bool(m["gt_fake"]), rp, pp)
        quad_counts[(m["dataset"], q)] += 1
        if q in ("Q1", "Q4"):
            continue
        a = zr / std_rgb
        b = zp / std_phys
        crop_xyxy, crop_src, delta = compute_crop_and_delta_mode(rp, rr, pr, int(m["orig_w"]), int(m["orig_h"]))
        prompt = build_desensitized_user_prompt(
            rgb_pred=rp,
            a_tilde=a,
            b_tilde=b,
            m_max=float(pr["m_max"]),
            area_gt05=float(pr["area_gt05"]),
            delta=delta,
            crop_source=crop_src,
        )
        buckets[q].append(
            {
                "idx": idx,
                "uid": m["uid"],
                "dataset": m["dataset"],
                "quadrant": q,
                "gt_fake": bool(m["gt_fake"]),
                "rgb_pred": rp,
                "phys_pred": pp,
                "a": a,
                "b": b,
                "m_max": float(pr["m_max"]),
                "area_gt05": float(pr["area_gt05"]),
                "delta": delta,
                "crop_source": crop_src,
                "crop_xyxy": crop_xyxy,
                "native_path": m["native_path"],
                "pm832_lb_path": pr["pm832_lb_path"],
                "user_prompt": prompt,
            }
        )

    print("\n=== RAW L2 POOL QUADRANT BREAKDOWN ===")
    ds_list = sorted(set(m["dataset"] for m in manifest))
    for ds in ds_list:
        row_s = " ".join(f"{q}={quad_counts[(ds, q)]:4d}" for q in ("Q1", "Q2-FP", "Q2-FN", "Q3-FP", "Q3-FN", "Q4"))
        print(f"  {ds:18s}: {row_s}")

    raw_q_lens = {q: len(buckets[q]) for q in ("Q2-FP", "Q2-FN", "Q3-FP", "Q3-FN")}
    print(f"\n[Disagreements Available] {raw_q_lens} (total={sum(raw_q_lens.values())})", flush=True)

    # Strict 2x2 winner-balanced quota: min across the 4 disagreement quadrants, capped by max_per_quad
    k_per_quad = min(args.max_per_quad, min(raw_q_lens.values()))
    assert k_per_quad >= 50, f"Too few disagreements in bottleneck quadrant: {raw_q_lens}"
    print(f"[Balanced 2x2 Selection] k_per_quad={k_per_quad} -> total={k_per_quad * 4} (25% each, 0% Q1/Q4)", flush=True)

    selected: List[Dict[str, Any]] = []
    for q in ("Q2-FP", "Q2-FN", "Q3-FP", "Q3-FN"):
        picked = domain_balanced_take(buckets[q], k_per_quad, rng)
        selected.extend(picked)

    # Stratified 85/15 split by (quadrant, dataset)
    by_strata: Dict[Tuple[str, str], List[Dict[str, Any]]] = defaultdict(list)
    for it in selected:
        by_strata[(it["quadrant"], it["dataset"])].append(it)

    train_items: List[Dict[str, Any]] = []
    val_items: List[Dict[str, Any]] = []
    for key in sorted(by_strata.keys()):
        grp = by_strata[key]
        rng.shuffle(grp)
        n_val = max(1, int(round(len(grp) * args.val_ratio))) if len(grp) >= 5 else 0
        val_items.extend(grp[:n_val])
        train_items.extend(grp[n_val:])

    rng.shuffle(train_items)
    rng.shuffle(val_items)

    out_dir = Path(args.out_dir)
    img_dir = out_dir / f"views_{args.canvas_size}"
    img_dir.mkdir(parents=True, exist_ok=True)

    print(f"[RENDER] Rendering {len(train_items)} train + {len(val_items)} val 3-view PNGs ({args.canvas_size}x3)...", flush=True)
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        train_built = list(ex.map(render_and_build_record, [(it, img_dir, args.canvas_size) for it in train_items]))
        val_built = list(ex.map(render_and_build_record, [(it, img_dir, args.canvas_size) for it in val_items]))

    train_jsonl = out_dir / "train_l2.jsonl"
    val_jsonl = out_dir / "val_l2.jsonl"
    with train_jsonl.open("w", encoding="utf-8") as f:
        for r in train_built:
            f.write(json.dumps(r["sft"], ensure_ascii=False) + "\n")
    with val_jsonl.open("w", encoding="utf-8") as f:
        for r in val_built:
            f.write(json.dumps(r["sft"], ensure_ascii=False) + "\n")

    (out_dir / "train_l2_meta.json").write_text(
        json.dumps([r["meta"] for r in train_built], indent=2, ensure_ascii=False), encoding="utf-8"
    )
    (out_dir / "val_l2_meta.json").write_text(
        json.dumps([r["meta"] for r in val_built], indent=2, ensure_ascii=False), encoding="utf-8"
    )

    summary = {
        "canvas_size": args.canvas_size,
        "std_rgb": round(std_rgb, 4),
        "std_phys": round(std_phys, 4),
        "raw_disagreements": raw_q_lens,
        "k_per_quad": k_per_quad,
        "n_train": len(train_built),
        "n_val": len(val_built),
        "train_by_quad": dict(Counter(r["meta"]["quadrant"] for r in train_built)),
        "val_by_quad": dict(Counter(r["meta"]["quadrant"] for r in val_built)),
        "train_by_ds": dict(Counter(r["meta"]["dataset"] for r in train_built)),
        "val_by_ds": dict(Counter(r["meta"]["dataset"] for r in val_built)),
        "train_by_crop_src": dict(Counter(r["meta"]["crop_source"] for r in train_built)),
    }
    (out_dir / "l2_sft_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print("\n=== L2 SFT DATASET READY ===")
    print(json.dumps(summary, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()

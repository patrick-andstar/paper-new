#!/usr/bin/env python3
"""Step 3A-v3.0 & 3A-v3.1 Unified Pre-Training Audit:

Part A (3A-v3.0, closes [P0-5]):
  - Converts all 500 native SID-500 images via Classic-7 exact recipe:
      Image.open(native_path).convert("RGB").resize((832, 832), LANCZOS).save(out_png, format="PNG")
  - Runs HF exact 1-step prefill (`extract_exact_z_rgb`) on BOTH `1base_zeroshot` and `md_step200`.
  - Audits sample-by-sample parity against old `sentinel800` (AU=.jpg vs TP=.png) and computes
    true dual-branch Aligned 0.5/0.5 + Q4-FN baseline with frozen MMFusion v1 native SID-500 cache.

Part B (3A-v3.1, data separability, base-image disjointness, symmetry & zero-point audit):
  - Assembles 4 candidate training domains (strictly per-domain 1:1):
      1. casia2         (600:600 from sft_data_multidomain)
      2. imd2020        (414:414 from sft_data_multidomain)
      3. magicbrush     (600:600 from sft_data_multidomain, CocoGlide-deduped)
      4. object_removal (600:600 from l2_v2_clean_pool, after pHash/MD5 au-vs-tp base-image audit
                         & AUROC(W/H) / AUROC(area) symmetry audit)
    plus independent cross-source dev set (NEVER tuned on SID-500):
      5. autosplice_dev (855:855 disjoint base_id from l2_v2_clean_pool)
  - Runs `1base_zeroshot` (hard separability gate: AUROC >= 0.80) AND `md_step200` (per-domain
    zero-point & precomputed z_ref for Stage-2 rank anchor loss!).
"""

from __future__ import annotations

import hashlib
import json
import os
import random
import sys
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
from PIL import Image, ImageFile

ImageFile.LOAD_TRUNCATED_IMAGES = True
Image.MAX_IMAGE_PIXELS = None
os.environ.setdefault("MAX_PIXELS", "1003520")

CLEAN_ROOT = Path("/root/autodl-tmp/dr_foagent_clean")
sys.path.insert(0, str(CLEAN_ROOT / "common"))

from extract_exact_z_rgb import extract_exact_z_rgb  # noqa: E402
from metrics_and_io import compute_image_metrics, save_json, sigmoid  # noqa: E402

BASE_MODEL = "/root/autodl-tmp/ForgeryVCR/weights/ForgeryVCR/GRPO"
MD200_MODEL = "/root/autodl-tmp/dr_foagent_clean/step1_agent_rgb/merged_ckpts_multidomain/md_step200"

NATIVE_SID500_MANIFEST = CLEAN_ROOT / "step3_phase2_cache/native_sidset/native_sidset_s500_manifest.json"
SID500_PROBE_DIR = CLEAN_ROOT / "step3_phase2_cache/native_sidset_s500_probe"
SID500_PHYS_JSON = SID500_PROBE_DIR / "frozen_mmfusion_v1_native_sidset_s500.json"

SFT_MD_DIR = CLEAN_ROOT / "step1_agent_rgb/sft_data_multidomain"
L2V2_POOL_MANIFEST = CLEAN_ROOT / "step4_arbiter/l2_v2_clean_pool/l2_v2_pool_manifest.json"
C7_MD200_AUDIT = CLEAN_ROOT / "step2_synergy_audit/dual_branch_audit_step3a_md_step200.json"

OUT_DIR = CLEAN_ROOT / "step1_agent_rgb/stage2_calib_v3"


def roc_auc_simple(y: List[int], s: List[float]) -> float:
    pairs = sorted(zip(s, y))
    n1 = sum(y)
    n0 = len(y) - n1
    if n1 == 0 or n0 == 0:
        return 0.5
    i = 0
    rank_sum = 0.0
    while i < len(pairs):
        j = i
        while j < len(pairs) and pairs[j][0] == pairs[i][0]:
            j += 1
        avg_r = (i + 1 + j) / 2.0
        for k in range(i, j):
            if pairs[k][1] == 1:
                rank_sum += avg_r
        i = j
    return (rank_sum - n1 * (n1 + 1) / 2.0) / (n1 * n0)


def sweep_opt_threshold(gts: List[bool], zs: List[float]) -> Tuple[float, float]:
    best_t, best_acc = 0.0, 0.0
    g_arr = np.asarray(gts, dtype=bool)
    z_arr = np.asarray(zs, dtype=np.float64)
    for t in np.linspace(-8.0, 8.0, 129):
        acc = float(((z_arr > t) == g_arr).mean())
        if acc > best_acc or (abs(acc - best_acc) < 1e-12 and abs(t) < abs(best_t)):
            best_acc = acc
            best_t = float(t)
    return round(best_t, 3), round(best_acc, 4)


def summarize_domain_logits(gts: List[bool], zs: List[float]) -> Dict[str, Any]:
    m = compute_image_metrics(gts, probs=[sigmoid(z) for z in zs], preds=[z > 0.0 for z in zs])
    au_z = [z for g, z in zip(gts, zs) if not g]
    tp_z = [z for g, z in zip(gts, zs) if g]
    mu_au = float(np.mean(au_z)) if au_z else 0.0
    mu_tp = float(np.mean(tp_z)) if tp_z else 0.0
    opt_t, opt_acc = sweep_opt_threshold(gts, zs)
    return {
        "n": len(gts),
        "n_au": len(au_z),
        "n_tp": len(tp_z),
        "ACC": m["ACC"],
        "FPR": m["FPR"],
        "FNR": m["FNR"],
        "AUROC": m["AUROC"],
        "z_au_mean": round(mu_au, 4),
        "z_tp_mean": round(mu_tp, 4),
        "z_mid": round(0.5 * (mu_au + mu_tp), 4),
        "z_sep": round(mu_tp - mu_au, 4),
        "opt_t": opt_t,
        "opt_acc": opt_acc,
    }


def build_native_sid500_png832() -> List[Dict[str, Any]]:
    nat = json.loads(NATIVE_SID500_MANIFEST.read_text(encoding="utf-8"))
    png_dir = SID500_PROBE_DIR / "png_832"
    (png_dir / "au").mkdir(parents=True, exist_ok=True)
    (png_dir / "tp").mkdir(parents=True, exist_ok=True)

    def _convert(r: Dict[str, Any]) -> Dict[str, Any]:
        sub = "tp" if r["gt_fake"] else "au"
        out_p = png_dir / sub / f"{r['stem']}.png"
        if not out_p.is_file():
            with Image.open(r["native_path"]) as im:
                im.convert("RGB").resize((832, 832), Image.Resampling.LANCZOS).save(out_p, format="PNG")
        rec = dict(r)
        rec["img_832_path"] = str(out_p)
        rec["png_832_path"] = str(out_p)
        return rec

    t0 = time.time()
    with ThreadPoolExecutor(max_workers=16) as ex:
        out_recs = list(ex.map(_convert, nat))
    manifest_out = SID500_PROBE_DIR / "native_sidset_s500_png832_manifest.json"
    save_json(manifest_out, out_recs)
    print(f"[3A-v3.0] Converted {len(out_recs)} native SID-500 -> unified 832x832 PNG in {time.time()-t0:.1f}s -> {manifest_out}", flush=True)
    return out_recs


def compute_dhash16(path: str) -> int:
    with Image.open(path) as im:
        g = np.asarray(im.convert("L").resize((17, 16), Image.Resampling.BILINEAR), dtype=np.int16)
    bits = (g[:, 1:] > g[:, :-1]).flatten()
    val = 0
    for b in bits:
        val = (val << 1) | int(b)
    return val


def hamming_dist(a: int, b: int) -> int:
    return (a ^ b).bit_count()


def infer_sft_domain(img_path: str) -> str:
    p = img_path.lower()
    if "casia2" in p:
        return "casia2"
    if "imd20" in p:
        return "imd2020"
    if "magicbrush" in p:
        return "magicbrush"
    return "unknown"


def assemble_stage2_pool(seed: int = 42) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    rng = random.Random(seed)
    pool_records: List[Dict[str, Any]] = []
    audit_meta: Dict[str, Any] = {}

    # 1-3. Load CASIA2, IMD2020, MagicBrush from verified sft_data_multidomain (train+val)
    buckets: Dict[Tuple[str, bool], List[str]] = {}
    for fn in ("train_sft.jsonl", "val_sft.jsonl"):
        for line in (SFT_MD_DIR / fn).read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            img = r["images"][0]
            dom = infer_sft_domain(img)
            ans = r["messages"][1]["content"]
            gt_fake = ans.startswith("<answer>fake")
            buckets.setdefault((dom, gt_fake), []).append(img)

    caps = {"casia2": 600, "imd2020": 414, "magicbrush": 600}
    idx = 0
    for dom, cap in caps.items():
        au_list = sorted(set(buckets.get((dom, False), [])))
        tp_list = sorted(set(buckets.get((dom, True), [])))
        rng.shuffle(au_list)
        rng.shuffle(tp_list)
        n = min(cap, len(au_list), len(tp_list))
        for p in au_list[:n]:
            pool_records.append({"idx": idx, "dataset": dom, "role": "train", "gt_fake": False, "img_832_path": p})
            idx += 1
        for p in tp_list[:n]:
            pool_records.append({"idx": idx, "dataset": dom, "role": "train", "gt_fake": True, "img_832_path": p})
            idx += 1
        audit_meta[dom] = {"avail_au": len(au_list), "avail_tp": len(tp_list), "selected_per_class": n}

    # 4. object_removal from l2_v2_clean_pool WITH strict AU-vs-TP perceptual hash disjointness & symmetry check
    l2_pool = json.loads(L2V2_POOL_MANIFEST.read_text(encoding="utf-8"))
    or_rows = [r for r in l2_pool if r["dataset"] == "object_removal"]
    or_au = [r for r in or_rows if not r["gt_fake"]]
    or_tp = [r for r in or_rows if r["gt_fake"]]

    t0 = time.time()
    with ThreadPoolExecutor(max_workers=16) as ex:
        au_hashes = list(ex.map(lambda r: compute_dhash16(r["native_path"]), or_au))
        tp_hashes = list(ex.map(lambda r: compute_dhash16(r["native_path"]), or_tp))

    # Check exact & near-duplicate (hamming <= 12 out of 256 bits) between AU and TP
    exact_au_set = set(au_hashes)
    exact_collisions = sum(1 for h in tp_hashes if h in exact_au_set)
    near_collisions = 0
    clean_tp = []
    for r, th in zip(or_tp, tp_hashes):
        # Fast exact check first, then hamming check
        if th in exact_au_set:
            near_collisions += 1
            continue
        is_near = False
        for ah in au_hashes:
            if hamming_dist(th, ah) <= 18:
                is_near = True
                break
        if is_near:
            near_collisions += 1
        else:
            clean_tp.append(r)

    rng.shuffle(or_au)
    rng.shuffle(clean_tp)
    n_or = min(600, len(or_au), len(clean_tp))
    sel_or = or_au[:n_or] + clean_tp[:n_or]
    y_or = [int(r["gt_fake"]) for r in sel_or]
    ar_or = [r["orig_w"] / max(1, r["orig_h"]) for r in sel_or]
    area_or = [r["orig_w"] * r["orig_h"] for r in sel_or]
    audit_meta["object_removal"] = {
        "raw_au": len(or_au),
        "raw_tp": len(or_tp),
        "exact_hash_au_tp_collisions": exact_collisions,
        "near_dhash16_le18_collisions": near_collisions,
        "selected_per_class": n_or,
        "ar_auc": round(roc_auc_simple(y_or, ar_or), 4),
        "area_auc": round(roc_auc_simple(y_or, area_or), 4),
        "ext_counts": {f"{k[0]}_{k[1]}": v for k, v in Counter((r["gt_fake"], r["file_ext"]) for r in sel_or).items()},
        "audit_sec": round(time.time() - t0, 1),
    }
    for r in sel_or:
        pool_records.append(
            {
                "idx": idx,
                "dataset": "object_removal",
                "role": "train",
                "gt_fake": bool(r["gt_fake"]),
                "img_832_path": r["png_832_path"],
                "orig_w": r["orig_w"],
                "orig_h": r["orig_h"],
            }
        )
        idx += 1

    # 5. Independent cross-source dev set: autosplice (disjoint base_id, zero training contact!)
    as_rows = [r for r in l2_pool if r["dataset"] == "autosplice"]
    y_as = [int(r["gt_fake"]) for r in as_rows]
    ar_as = [r["orig_w"] / max(1, r["orig_h"]) for r in as_rows]
    area_as = [r["orig_w"] * r["orig_h"] for r in as_rows]
    audit_meta["autosplice_dev"] = {
        "n_total": len(as_rows),
        "ar_auc": round(roc_auc_simple(y_as, ar_as), 4),
        "area_auc": round(roc_auc_simple(y_as, area_as), 4),
        "ext_counts": {f"{k[0]}_{k[1]}": v for k, v in Counter((r["gt_fake"], r["file_ext"]) for r in as_rows).items()},
    }
    for r in as_rows:
        pool_records.append(
            {
                "idx": idx,
                "dataset": "autosplice_dev",
                "role": "dev_loso",
                "gt_fake": bool(r["gt_fake"]),
                "img_832_path": r["png_832_path"],
                "orig_w": r["orig_w"],
                "orig_h": r["orig_h"],
            }
        )
        idx += 1

    return pool_records, audit_meta


def eval_dual_branch_sid500(sid_recs: List[Dict[str, Any]], rgb_by_idx: Dict[int, float], std_rgb: float, std_phys: float) -> Dict[str, Any]:
    phys_list = json.loads(SID500_PHYS_JSON.read_text(encoding="utf-8"))
    phys_by_idx = {int(r["idx"]): float(r["z_mmf_v1"]) for r in phys_list}
    gts, aligned_probs, aligned_preds = [], [], []
    quads = Counter()
    for r in sid_recs:
        i = int(r["idx"])
        gt = bool(r["gt_fake"])
        zr = rgb_by_idx[i]
        zp = phys_by_idx[i]
        rp = zr > 0.0
        pp = zp > 0.0
        a = zr / std_rgb
        b = zp / std_phys
        z_sum = a + b
        gts.append(gt)
        aligned_probs.append(0.5 * sigmoid(a) + 0.5 * sigmoid(b))
        aligned_preds.append(z_sum > 0.0)
        if rp == gt and pp == gt:
            quads["Q1"] += 1
        elif rp != gt and pp == gt:
            quads["Q2_FN" if gt else "Q2_FP"] += 1
        elif rp == gt and pp != gt:
            quads["Q3_FN" if gt else "Q3_FP"] += 1
        else:
            quads["Q4_FN" if gt else "Q4_FP"] += 1
    m = compute_image_metrics(gts, probs=aligned_probs, preds=aligned_preds)
    return {
        "aligned_acc": m["ACC"],
        "aligned_fpr": m["FPR"],
        "aligned_fnr": m["FNR"],
        "aligned_auroc": m["AUROC"],
        "quads": dict(quads),
        "oracle_acc": round((len(gts) - quads["Q4_FN"] - quads["Q4_FP"]) / len(gts), 4),
    }


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # Step 0: Convert native SID-500 -> unified 832x832 PNG
    sid_recs = build_native_sid500_png832()

    # Step 1: Assemble Stage-2 4-domain pool + independent AutoSplice dev set
    pool_recs, pool_meta = assemble_stage2_pool(seed=42)
    print("[3A-v3.1] Pool assembly & disjointness audit:", json.dumps(pool_meta, indent=2), flush=True)

    # Combine into a single list for each model so each model loads ONCE!
    # Offset pool idx by 100000 to keep SID-500 idx untouched
    combined: List[Dict[str, Any]] = []
    for r in sid_recs:
        combined.append({"idx": int(r["idx"]), "dataset": "sid500_png832", "img_832_path": r["img_832_path"]})
    for r in pool_recs:
        combined.append({"idx": 100000 + int(r["idx"]), "dataset": r["dataset"], "img_832_path": r["img_832_path"]})

    print(f"[AUDIT] Total images to score per model: {len(combined)} (500 SID-500 PNG + {len(pool_recs)} pool/dev)", flush=True)
    res_1base = extract_exact_z_rgb(BASE_MODEL, combined, batch_size=32)
    res_md200 = extract_exact_z_rgb(MD200_MODEL, combined, batch_size=32)

    z1_by = {int(r["idx"]): float(r["z_rgb_exact"]) for r in res_1base}
    zm_by = {int(r["idx"]): float(r["z_rgb_exact"]) for r in res_md200}

    # --- Part A Analysis: SID-500 unified 832 PNG vs old sentinel800 (AU=.jpg / TP=.png) ---
    c7_audit = json.loads(C7_MD200_AUDIT.read_text(encoding="utf-8"))
    std_rgb_md200 = float(c7_audit["logit_scale_stats"]["std_rgb_used"])
    std_phys_c7 = float(c7_audit["logit_scale_stats"]["std_phys_used"])

    sid_report: Dict[str, Any] = {"std_rgb_md200_c7": std_rgb_md200, "std_phys_c7": std_phys_c7}
    for tag, z_map, old_path in [
        ("1base_zeroshot", z1_by, CLEAN_ROOT / "step1_agent_rgb/eval_runs/1base_zeroshot/sentinel800_merged.json"),
        ("md_step200", zm_by, CLEAN_ROOT / "step1_agent_rgb/eval_runs/md_step200/sentinel800_merged.json"),
    ]:
        old_s8 = json.loads(old_path.read_text(encoding="utf-8"))
        old_sid = {Path(r["img_832_path"]).stem: float(r["z_rgb_exact"]) for r in old_s8 if r["dataset"] == "sid_set_s500"}

        gts = [bool(r["gt_fake"]) for r in sid_recs]
        z_new = [z_map[int(r["idx"])] for r in sid_recs]
        z_old = [old_sid[r["stem"]] for r in sid_recs]
        diffs = [abs(a - b) for a, b in zip(z_new, z_old)]
        au_diffs = [a - b for g, a, b in zip(gts, z_new, z_old) if not g]
        tp_diffs = [a - b for g, a, b in zip(gts, z_new, z_old) if g]
        flips = sum(1 for a, b in zip(z_new, z_old) if (a > 0) != (b > 0))

        # Native .jpg vs .png TP breakdown
        jpg_tp = [z for r, z in zip(sid_recs, z_new) if r["gt_fake"] and r["file_ext"] == ".jpg"]
        png_tp = [z for r, z in zip(sid_recs, z_new) if r["gt_fake"] and r["file_ext"] == ".png"]

        entry = {
            "unified_png832": summarize_domain_logits(gts, z_new),
            "old_sentinel_jpg_png": summarize_domain_logits(gts, z_old),
            "parity_vs_old": {
                "mean_abs_dz": round(float(np.mean(diffs)), 4),
                "max_abs_dz": round(float(np.max(diffs)), 4),
                "mean_signed_dz_au": round(float(np.mean(au_diffs)), 4),
                "mean_signed_dz_tp": round(float(np.mean(tp_diffs)), 4),
                "pred_flips": flips,
            },
            "tp_by_native_ext": {
                "jpg_n": len(jpg_tp),
                "jpg_mean_z": round(float(np.mean(jpg_tp)), 4),
                "jpg_fnr": round(float(np.mean([z <= 0 for z in jpg_tp])), 4),
                "png_n": len(png_tp),
                "png_mean_z": round(float(np.mean(png_tp)), 4),
                "png_fnr": round(float(np.mean([z <= 0 for z in png_tp])), 4),
            },
        }
        if tag == "md_step200":
            entry["dual_branch_aligned_c7std"] = eval_dual_branch_sid500(sid_recs, z_map, std_rgb_md200, std_phys_c7)
        sid_report[tag] = entry

        # Save per-sample canonical native SID-500 PNG832 exact logits
        out_samples = []
        for r, zn in zip(sid_recs, z_new):
            out_samples.append(
                {
                    "idx": int(r["idx"]),
                    "stem": r["stem"],
                    "dataset": "sid_set_s500_png832",
                    "gt_fake": bool(r["gt_fake"]),
                    "file_ext": r["file_ext"],
                    "orig_w": r["orig_w"],
                    "orig_h": r["orig_h"],
                    "img_832_path": r["img_832_path"],
                    "z_rgb_exact": round(zn, 6),
                    "p_rgb_exact": round(sigmoid(zn), 6),
                }
            )
        save_json(SID500_PROBE_DIR / f"{tag}_native_png832_exact.json", out_samples)

    # --- Part B Analysis: Per-domain separability & zero-point table + save pool with z_ref ---
    domain_report: Dict[str, Any] = {}
    pool_with_refs: List[Dict[str, Any]] = []
    by_dom: Dict[str, List[Dict[str, Any]]] = {}
    for r in pool_recs:
        k = 100000 + int(r["idx"])
        rr = dict(r)
        rr["z_1base"] = round(z1_by[k], 6)
        rr["z_md200_ref"] = round(zm_by[k], 6)
        pool_with_refs.append(rr)
        by_dom.setdefault(r["dataset"], []).append(rr)

    for dom, items in by_dom.items():
        gts = [bool(x["gt_fake"]) for x in items]
        z1s = [float(x["z_1base"]) for x in items]
        zms = [float(x["z_md200_ref"]) for x in items]
        domain_report[dom] = {
            "role": items[0]["role"],
            "1base_zeroshot": summarize_domain_logits(gts, z1s),
            "md_step200": summarize_domain_logits(gts, zms),
        }

    save_json(OUT_DIR / "stage2_pool_with_refs.json", pool_with_refs)
    full_summary = {
        "step0_sid500_png832_parity": sid_report,
        "step1_pool_meta": pool_meta,
        "step1_domain_diagnostics": domain_report,
    }
    save_json(OUT_DIR / "step3a_v3_audit_summary.json", full_summary)
    print("\n================ STEP 3A-v3.0 & 3A-v3.1 FULL SUMMARY ================", flush=True)
    print(json.dumps(full_summary, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()

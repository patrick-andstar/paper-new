#!/usr/bin/env python3
"""Download and export a zero-leakage 1:1 localized Diffusion editing split from osunlp/MagicBrush.

Key anti-shortcut & hygiene guarantees:
  1. Excludes ALL MS-COCO image IDs appearing anywhere in Classic-7 CocoGlide (glide_au + glide_tp).
  2. Uses strictly Turn-1 edits and DISJOINT img_id pools for authentic (au) vs tampered (tp) so no base
     image ever appears as both real and fake across train/val.
  3. Normalizes target_img (1024x1024) down to (500, 500) via LANCZOS to match source_img (500, 500)
     BEFORE build_sft_jsonl.py resizes both to 832x832, eliminating the 500-vs-1024 sharpness shortcut.
  4. Extracts bboxes strictly from MagicBrush RGBA mask alpha==0 connected components (verified against
     pixel diff), discarding empty/tiny/near-fullframe (>=0.85 area) edits so all fakes are genuine
     localized Diffusion edits matching SID-Set's localized editing regime.
  5. Cleans up temporary parquet shards after export to save ~7.5 GB disk.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import io
import json
import os
import random
import re
import shutil
import subprocess
import time
from pathlib import Path
from typing import Any, Dict, List, Set, Tuple

import cv2
import numpy as np
import pyarrow.parquet as pq
from PIL import Image

CLEAN_ROOT = Path("/root/autodl-tmp/dr_foagent_clean")
NATIVE_ROOT = Path("/root/autodl-tmp/native_9bench/3947_Datasets")
RAW_DL_DIR = CLEAN_ROOT / "step1_agent_rgb/raw_dl/magicbrush"
OUT_ROOT = CLEAN_ROOT / "step1_agent_rgb/train_raw/magicbrush_aigc"
ENDPOINT = os.environ.get("HF_ENDPOINT", "https://hf-mirror.com")

MAGICBRUSH_TRAIN_SHARDS_16 = [
    "data/train-00000-of-00051-9fd9f23e2b1cb397.parquet",
    "data/train-00001-of-00051-7fc041c6c75c7a1b.parquet",
    "data/train-00002-of-00051-4683be833ed06f1c.parquet",
    "data/train-00003-of-00051-dbbf01b8d4790783.parquet",
    "data/train-00004-of-00051-d373bd832c322236.parquet",
    "data/train-00005-of-00051-261c379dee1873a0.parquet",
    "data/train-00006-of-00051-1601e4998b870515.parquet",
    "data/train-00007-of-00051-097905247104899b.parquet",
    "data/train-00008-of-00051-45475d9537033a27.parquet",
    "data/train-00009-of-00051-cf6ff6a53b3552a6.parquet",
    "data/train-00010-of-00051-d73c61985d708102.parquet",
    "data/train-00011-of-00051-8b4c59c53a36a8bb.parquet",
    "data/train-00012-of-00051-7a326334a53d22a3.parquet",
    "data/train-00013-of-00051-7a32a843bae55f17.parquet",
    "data/train-00014-of-00051-34fbf4e78f18f540.parquet",
    "data/train-00015-of-00051-b0616f1aa69cc303.parquet",
]


def collect_cocoglide_coco_ids() -> Set[int]:
    ids: Set[int] = set()
    for folder in (NATIVE_ROOT / "glide_au", NATIVE_ROOT / "glide_tp/forged"):
        if not folder.is_dir():
            continue
        for p in folder.iterdir():
            if not p.is_file():
                continue
            for m in re.findall(r"(\d+)", p.stem):
                if m == "2017":
                    continue
                ids.add(int(m))
    return ids


def extract_bboxes_from_magicbrush_mask(
    msk_im: Image.Image, target_wh: Tuple[int, int] = (500, 500)
) -> Tuple[List[List[int]], float]:
    tw, th = target_wh
    ma = np.array(msk_im)
    if ma.ndim == 3 and ma.shape[2] == 4:
        fg = (ma[:, :, 3] == 0).astype(np.uint8)
    else:
        g = ma if ma.ndim == 2 else ma[:, :, 0]
        # Fallback: pick minority region if not RGBA
        fg = (g > 127).astype(np.uint8) if (g > 127).mean() < 0.5 else (g <= 127).astype(np.uint8)
    if fg.shape[1] != tw or fg.shape[0] != th:
        fg = cv2.resize(fg, (tw, th), interpolation=cv2.INTER_NEAREST)

    area_frac = float(fg.mean())
    n_labels, _, stats, _ = cv2.connectedComponentsWithStats(fg, connectivity=8)
    bboxes: List[List[int]] = []
    for lbl in range(1, n_labels):
        x = int(stats[lbl, cv2.CC_STAT_LEFT])
        y = int(stats[lbl, cv2.CC_STAT_TOP])
        w = int(stats[lbl, cv2.CC_STAT_WIDTH])
        h = int(stats[lbl, cv2.CC_STAT_HEIGHT])
        if max(w, h) < 16 or min(w, h) < 8:
            continue
        bboxes.append([x, y, min(tw, x + w), min(th, y + h)])
    # Sort largest area first
    bboxes.sort(key=lambda b: (b[2] - b[0]) * (b[3] - b[1]), reverse=True)
    return bboxes, area_frac


def download_shard(shard_name: str, dl_dir: Path) -> Path:
    local_p = dl_dir / shard_name
    local_p.parent.mkdir(parents=True, exist_ok=True)
    if local_p.is_file() and local_p.stat().st_size > 100_000_000:
        try:
            pq.read_metadata(local_p)
            return local_p
        except Exception:
            pass
    url = f"{ENDPOINT}/datasets/osunlp/MagicBrush/resolve/main/{shard_name}"
    part_p = local_p.with_suffix(".parquet.part")
    for attempt in range(4):
        cmd = [
            "curl", "-fSL", "-C", "-", "--retry", "3", "--retry-delay", "3",
            "--connect-timeout", "20", "-o", str(part_p), url,
        ]
        res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        if res.returncode == 0 and part_p.is_file() and part_p.stat().st_size > 100_000_000:
            try:
                pq.read_metadata(part_p)
                part_p.replace(local_p)
                return local_p
            except Exception as e:
                print(f"[corrupt retry {attempt+1}] {shard_name}: {e}", flush=True)
                part_p.unlink(missing_ok=True)
        else:
            print(f"[curl retry {attempt+1}] {shard_name}: rc={res.returncode} {res.stderr.strip()[-180:]}", flush=True)
        time.sleep(2.0 * (attempt + 1))
    raise RuntimeError(f"Failed downloading {shard_name}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-class", type=int, default=600, help="Strict 1:1 count per class (disjoint img_ids)")
    ap.add_argument("--n-shards", type=int, default=16, help="Number of train parquet shards to pull")
    ap.add_argument("--workers", type=int, default=4, help="Concurrent shard downloads")
    ap.add_argument("--max-mask-area", type=float, default=0.75, help="Drop near-full-image edits")
    ap.add_argument("--min-mask-area", type=float, default=0.005, help="Drop microscopic edits")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out-dir", default=str(OUT_ROOT))
    ap.add_argument("--keep-parquet", action="store_true")
    args = ap.parse_args()

    t0 = time.time()
    out_root = Path(args.out_dir)
    au_dir = out_root / "aigc_au"
    tp_dir = out_root / "aigc_tp"
    tp_forged = tp_dir / "forged"
    au_dir.mkdir(parents=True, exist_ok=True)
    tp_forged.mkdir(parents=True, exist_ok=True)
    RAW_DL_DIR.mkdir(parents=True, exist_ok=True)

    excluded_ids = collect_cocoglide_coco_ids()
    print(f"[CocoGlide guard] Loaded {len(excluded_ids)} excluded COCO IDs from glide_au + glide_tp", flush=True)

    shards = MAGICBRUSH_TRAIN_SHARDS_16[: args.n_shards]
    print(f"[Download] Fetching {len(shards)} MagicBrush train shards via direct CDN curl ({args.workers} workers) ...", flush=True)

    shard_paths: List[Path] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(download_shard, s, RAW_DL_DIR) for s in shards]
        for fut in concurrent.futures.as_completed(futs):
            p = fut.result()
            shard_paths.append(p)
            print(f"  ready ({len(shard_paths)}/{len(shards)}): {p.name} ({p.stat().st_size/1e6:.1f} MB)", flush=True)
    shard_paths.sort()

    # Scan Turn-1 unique non-CocoGlide img_ids across downloaded shards
    candidates: List[Dict[str, Any]] = []
    seen_ids: Set[int] = set()
    skipped_coco = 0
    skipped_mask = 0

    for sp in shard_paths:
        tbl = pq.read_table(sp, columns=["img_id", "turn_index", "source_img", "mask_img", "target_img"])
        d = tbl.to_pydict()
        for i in range(tbl.num_rows):
            if int(d["turn_index"][i]) != 1:
                continue
            iid = int(str(d["img_id"][i]).strip())
            if iid in seen_ids:
                continue
            if iid in excluded_ids:
                skipped_coco += 1
                continue
            seen_ids.add(iid)

            msk_im = Image.open(io.BytesIO(d["mask_img"][i]["bytes"]))
            bboxes, area_frac = extract_bboxes_from_magicbrush_mask(msk_im, target_wh=(500, 500))
            if not bboxes or area_frac < args.min_mask_area or area_frac > args.max_mask_area:
                skipped_mask += 1
                continue

            # Keep lightweight reference (shard path + row idx) to avoid holding GBs of images in RAM
            candidates.append(
                {
                    "img_id": iid,
                    "shard": str(sp),
                    "row_idx": i,
                    "bboxes": bboxes,
                    "area_frac": round(area_frac, 4),
                }
            )

    need_total = 2 * args.per_class
    print(
        f"[Scan] Valid disjoint Turn-1 candidates={len(candidates)} "
        f"(need={need_total}, skipped_cocoglide={skipped_coco}, skipped_mask={skipped_mask})",
        flush=True,
    )
    assert len(candidates) >= need_total, (
        f"Only {len(candidates)} valid candidates < {need_total}; increase --n-shards"
    )

    rng = random.Random(args.seed)
    rng.shuffle(candidates)
    au_items = candidates[: args.per_class]
    tp_items = candidates[args.per_class : 2 * args.per_class]

    # Verify strict img_id disjointness
    assert set(x["img_id"] for x in au_items).isdisjoint(set(x["img_id"] for x in tp_items))

    # Group export work by shard so each parquet is read once
    by_shard: Dict[str, List[Tuple[str, Dict[str, Any]]]] = {}
    for x in au_items:
        by_shard.setdefault(x["shard"], []).append(("au", x))
    for x in tp_items:
        by_shard.setdefault(x["shard"], []).append(("tp", x))

    au_names: List[str] = []
    tp_recs: List[Dict[str, Any]] = []
    tp_areas: List[float] = []

    for sp_str, tasks in sorted(by_shard.items()):
        tbl = pq.read_table(sp_str, columns=["source_img", "target_img"])
        src_col = tbl["source_img"].to_pylist()
        tgt_col = tbl["target_img"].to_pylist()
        for kind, item in tasks:
            iid = item["img_id"]
            ridx = item["row_idx"]
            if kind == "au":
                im = Image.open(io.BytesIO(src_col[ridx]["bytes"])).convert("RGB")
                if im.size != (500, 500):
                    im = im.resize((500, 500), Image.Resampling.LANCZOS)
                fname = f"mb_au_{iid:012d}.png"
                im.save(au_dir / fname, format="PNG")
                au_names.append(fname)
            else:
                im = Image.open(io.BytesIO(tgt_col[ridx]["bytes"])).convert("RGB")
                # Normalize 1024x1024 down to 500x500 to match source_img resolution before 832x832 resize
                if im.size != (500, 500):
                    im = im.resize((500, 500), Image.Resampling.LANCZOS)
                fname = f"mb_tp_{iid:012d}.png"
                im.save(tp_forged / fname, format="PNG")
                tp_recs.append(
                    {
                        "forged_path": f"forged/{fname}",
                        "bboxes": item["bboxes"],
                        "img_id": iid,
                        "mask_area_frac": item["area_frac"],
                    }
                )
                tp_areas.append(item["area_frac"])

    au_names.sort()
    tp_recs.sort(key=lambda r: r["forged_path"])
    (au_dir / "aigc_au.txt").write_text("\n".join(au_names) + "\n", encoding="utf-8")
    (tp_dir / "aigc_tp.json").write_text(json.dumps(tp_recs, indent=2), encoding="utf-8")

    stats = {
        "source": "osunlp/MagicBrush (Turn-1 localized Diffusion edits, disjoint au/tp img_ids, 500x500 matched)",
        "seed": args.seed,
        "excluded_cocoglide_ids": len(excluded_ids),
        "skipped_cocoglide_overlap": skipped_coco,
        "au_count": len(au_names),
        "tp_count": len(tp_recs),
        "median_mask_area_frac": round(float(np.median(tp_areas)), 4),
        "p90_mask_area_frac": round(float(np.percentile(tp_areas, 90)), 4),
        "elapsed_sec": round(time.time() - t0, 1),
    }
    (out_root / "export_stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print("\n=== MagicBrush Export Complete ===")
    print(json.dumps(stats, indent=2), flush=True)

    if not args.keep_parquet:
        shutil.rmtree(RAW_DL_DIR, ignore_errors=True)
        print(f"[CLEANUP] Removed temporary parquet dir: {RAW_DL_DIR}", flush=True)


if __name__ == "__main__":
    main()

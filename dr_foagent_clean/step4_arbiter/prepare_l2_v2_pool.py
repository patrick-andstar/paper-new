#!/usr/bin/env python3
"""Prepare clean, verified multi-domain pool for Step 4C-v2 (L2 Pure-Visual 832 Arbiter).

Strict domain isolation (P0-2 finalized):
  - Excludes ALL MMFusion v1 5 pretrain sets (CASIA2, IMD2020, FR, TampCOCO, compRAISE)
  - Excludes ALL 9-bench test sets (Classic-7 + NIST16 + SID-Set)
  - Excludes ALL Step 3A-v1 / 3A-v2 Agent-RGB sources (MagicBrush, DIV2K/Unsplash SDXL-1024)
  - Drops noisy ultraedit_reg and broken third-party KhangTruong bundles

Four verified clean sources (all symmetric in format & resolution per source, disjoint base images):
  TRAIN SOURCES (3):
    1. lorenzo_splicing : reused from existing verified l2_clean_pool (1,268:1,268 pure natural JPG splicing)
    2. object_removal   : gokaygokay/object_removal s00..s05 (strictly disjoint pairs, mask 1%-45%, .png/.png)
    3. inpaint_coco     : phiyodr/InpaintCOCO s00..s02 (strictly disjoint pairs, mask 1%-45%, .png/.png)
  HELD-OUT LOSO CROSS-SOURCE VALIDATION SET (1, zero training contact):
    4. autosplice       : reused from existing verified l2_clean_pool (855:855 disjoint base_id DALL-E 2 edits)

Exports unified manifest `l2_v2_pool_manifest.json` + incremental manifest `l2_v2_new_only_manifest.json`
(so frozen MMFusion v1 only needs to run on the 2 newly added sources, reusing existing MMFv1 cache for
lorenzo_splicing + autosplice!).
"""

from __future__ import annotations

import argparse
import io
import json
import random
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pyarrow.parquet as pq
from PIL import Image, ImageFile

ImageFile.LOAD_TRUNCATED_IMAGES = True
Image.MAX_IMAGE_PIXELS = None

CLEAN_ROOT = Path("/root/autodl-tmp/dr_foagent_clean")
OLD_POOL_MANIFEST = CLEAN_ROOT / "step4_arbiter" / "l2_clean_pool" / "l2_pool_manifest.json"
DEFAULT_DL = CLEAN_ROOT / "step4_arbiter" / "l2_v2_probe_dl"
DEFAULT_OUT = CLEAN_ROOT / "step4_arbiter" / "l2_v2_clean_pool"


def detect_ext(raw: bytes) -> str:
    if raw[:3] == b"\xff\xd8\xff":
        return ".jpg"
    if raw[:8] == b"\x89PNG\r\n\x1a\n":
        return ".png"
    if raw[:4] == b"RIFF" and raw[8:12] == b"WEBP":
        return ".webp"
    return ".png"


def export_new_item(task: Tuple[str, str, bool, bytes, Path, Path]) -> Dict[str, Any]:
    uid, dataset, gt_fake, raw_bytes, native_dir, png832_dir = task
    ext = detect_ext(raw_bytes)
    native_path = native_dir / f"{uid}{ext}"
    png832_path = png832_dir / f"{uid}.png"
    if not native_path.is_file():
        native_path.write_bytes(raw_bytes)
    with Image.open(io.BytesIO(raw_bytes)) as im:
        im_rgb = im.convert("RGB")
        orig_w, orig_h = im_rgb.size
        if not png832_path.is_file():
            im_rgb.resize((832, 832), Image.Resampling.LANCZOS).save(png832_path, format="PNG")
    return {
        "uid": uid,
        "dataset": dataset,
        "gt_fake": bool(gt_fake),
        "native_path": str(native_path),
        "img_832_path": str(png832_path),
        "png_832_path": str(png832_path),
        "orig_w": int(orig_w),
        "orig_h": int(orig_h),
        "file_ext": ext,
        "reused_old_idx": None,
    }


def ensure_reused_png832(row: Dict[str, Any], png832_dir: Path) -> Dict[str, Any]:
    uid = row["uid"]
    out_p = png832_dir / f"{uid}.png"
    if not out_p.is_file():
        with Image.open(row["native_path"]) as im:
            im.convert("RGB").resize((832, 832), Image.Resampling.LANCZOS).save(out_p, format="PNG")
    return {
        "uid": uid,
        "dataset": row["dataset"],
        "gt_fake": bool(row["gt_fake"]),
        "native_path": row["native_path"],
        "img_832_path": str(out_p),
        "png_832_path": str(out_p),
        "orig_w": int(row["orig_w"]),
        "orig_h": int(row["orig_h"]),
        "file_ext": row["file_ext"],
        "reused_old_idx": int(row["idx"]),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--old-pool-manifest", default=str(OLD_POOL_MANIFEST))
    ap.add_argument("--dl-dir", default=str(DEFAULT_DL))
    ap.add_argument("--out-dir", default=str(DEFAULT_OUT))
    ap.add_argument("--max-objrem-per-class", type=int, default=1400)
    ap.add_argument("--max-inpcoco-per-class", type=int, default=550)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--workers", type=int, default=16)
    args = ap.parse_args()

    rng = random.Random(args.seed)
    dl_dir = Path(args.dl_dir)
    out_dir = Path(args.out_dir)
    native_root = out_dir / "native"
    png832_root = out_dir / "png_832"
    for ds in ("lorenzo_splicing", "autosplice", "object_removal", "inpaint_coco"):
        (png832_root / ds).mkdir(parents=True, exist_ok=True)
    for ds in ("object_removal", "inpaint_coco"):
        (native_root / ds).mkdir(parents=True, exist_ok=True)

    # 1. Reuse verified lorenzo_splicing (train) + autosplice (LOSO val) from old clean pool
    old_rows = json.loads(Path(args.old_pool_manifest).read_text(encoding="utf-8"))
    reused_src = [r for r in old_rows if r["dataset"] in ("lorenzo_splicing", "autosplice")]
    print(f"[REUSE] Regenerating temp 832x PNGs for {len(reused_src)} lorenzo_splicing + autosplice images...", flush=True)
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        reused_rows = list(ex.map(lambda r: ensure_reused_png832(r, png832_root / r["dataset"]), reused_src))

    new_tasks: List[Tuple[str, str, bool, bytes, Path, Path]] = []

    # 2. gokaygokay/object_removal (strictly disjoint row split between au & tp, mask 1%-45%)
    or_au: List[Tuple[str, bytes]] = []
    or_tp: List[Tuple[str, bytes]] = []
    for sh_i, fp in enumerate(sorted(dl_dir.glob("obj_removal_s*.parquet"))):
        t = pq.read_table(fp, columns=["image", "mask", "removed_images"])
        ims = t["image"].to_pylist()
        mks = t["mask"].to_pylist()
        rms = t["removed_images"].to_pylist()
        for row_i, (im1, mk, im2) in enumerate(zip(ims, mks, rms)):
            if im1 is None or mk is None or im2 is None:
                continue
            b1 = im1["bytes"] if isinstance(im1, dict) else im1
            b2 = im2["bytes"] if isinstance(im2, dict) else im2
            mb = mk["bytes"] if isinstance(mk, dict) else mk
            if detect_ext(b1) != detect_ext(b2):
                continue
            m_arr = np.asarray(Image.open(io.BytesIO(mb)).convert("L"))
            frac = float((m_arr > 127).mean())
            if not (0.01 <= frac <= 0.45):
                continue
            if (row_i % 2) == 0:
                or_au.append((f"or_au_s{sh_i}_{row_i:04d}", b1))
            else:
                or_tp.append((f"or_tp_s{sh_i}_{row_i:04d}", b2))
    rng.shuffle(or_au)
    rng.shuffle(or_tp)
    n_or = min(args.max_objrem_per_class, len(or_au), len(or_tp))
    print(f"[object_removal] disjoint clean au={len(or_au)}, tp={len(or_tp)} -> keeping {n_or}:{n_or}", flush=True)
    for uid, b in or_au[:n_or]:
        new_tasks.append((uid, "object_removal", False, b, native_root / "object_removal", png832_root / "object_removal"))
    for uid, b in or_tp[:n_or]:
        new_tasks.append((uid, "object_removal", True, b, native_root / "object_removal", png832_root / "object_removal"))

    # 3. phiyodr/InpaintCOCO (strictly disjoint row split between au & tp, mask 1%-45%)
    ic_au: List[Tuple[str, bytes]] = []
    ic_tp: List[Tuple[str, bytes]] = []
    for sh_i, fp in enumerate(sorted(dl_dir.glob("inpaintcoco_s*.parquet"))):
        t = pq.read_table(fp, columns=["coco_image", "inpaint_image", "mask"])
        ims = t["coco_image"].to_pylist()
        tps = t["inpaint_image"].to_pylist()
        mks = t["mask"].to_pylist()
        for row_i, (im1, im2, mk) in enumerate(zip(ims, tps, mks)):
            if im1 is None or im2 is None or mk is None:
                continue
            b1 = im1["bytes"] if isinstance(im1, dict) else im1
            b2 = im2["bytes"] if isinstance(im2, dict) else im2
            mb = mk["bytes"] if isinstance(mk, dict) else mk
            if detect_ext(b1) != detect_ext(b2):
                continue
            m_arr = np.asarray(Image.open(io.BytesIO(mb)).convert("L"))
            frac = float((m_arr > 127).mean())
            if not (0.01 <= frac <= 0.45):
                continue
            if (row_i % 2) == 0:
                ic_au.append((f"ic_au_s{sh_i}_{row_i:04d}", b1))
            else:
                ic_tp.append((f"ic_tp_s{sh_i}_{row_i:04d}", b2))
    rng.shuffle(ic_au)
    rng.shuffle(ic_tp)
    n_ic = min(args.max_inpcoco_per_class, len(ic_au), len(ic_tp))
    print(f"[inpaint_coco] disjoint clean au={len(ic_au)}, tp={len(ic_tp)} -> keeping {n_ic}:{n_ic}", flush=True)
    for uid, b in ic_au[:n_ic]:
        new_tasks.append((uid, "inpaint_coco", False, b, native_root / "inpaint_coco", png832_root / "inpaint_coco"))
    for uid, b in ic_tp[:n_ic]:
        new_tasks.append((uid, "inpaint_coco", True, b, native_root / "inpaint_coco", png832_root / "inpaint_coco"))

    print(f"[EXPORT NEW] Exporting {len(new_tasks)} new images with {args.workers} threads...", flush=True)
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        new_rows = list(ex.map(export_new_item, new_tasks))

    # Write incremental manifest for new-only MMFusion v1 caching
    for i, r in enumerate(new_rows):
        r["idx"] = i
    new_only_path = out_dir / "l2_v2_new_only_manifest.json"
    new_only_path.write_text(json.dumps(new_rows, indent=2, ensure_ascii=False), encoding="utf-8")

    # Write unified full manifest (reused + new)
    full_rows = []
    for i, r in enumerate(reused_rows + new_rows):
        rc = dict(r)
        rc["new_only_idx"] = None if rc["reused_old_idx"] is not None else int(r["idx"])
        rc["idx"] = i
        full_rows.append(rc)

    full_path = out_dir / "l2_v2_pool_manifest.json"
    full_path.write_text(json.dumps(full_rows, indent=2, ensure_ascii=False), encoding="utf-8")

    by_ds = Counter((r["dataset"], r["gt_fake"], r["file_ext"]) for r in full_rows)
    print(f"[DONE] Full pool={len(full_rows)} -> {full_path} (new_only={len(new_rows)} -> {new_only_path})", flush=True)
    for k, v in sorted(by_ds.items()):
        print(f"  {k}: {v}", flush=True)


if __name__ == "__main__":
    main()

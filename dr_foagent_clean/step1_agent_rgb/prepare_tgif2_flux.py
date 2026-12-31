#!/usr/bin/env python3
"""Extract clean, disjoint TGIF2_flux1dev (WIFS 2024 / JIS 2026, -sp authentic background) for Step 3A-v2.

Reads downloaded KhangTruong/Tampered-Images-Combined-Dataset-2 parquet shards (shards 41..51),
strictly filters dataset == 'TGIF2_flux1dev', excludes all CocoGlide COCO IDs, enforces strictly
disjoint COCO base_id between authentic (au) and tampered (tp) pools, extracts tight bounding boxes
from official binary masks (filtering mask area fraction to [0.01, 0.45]), and exports in the exact
directory format expected by build_sft_jsonl.py.
"""

from __future__ import annotations

import argparse
import io
import json
import random
import re
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import cv2
import numpy as np
import pyarrow.parquet as pq
from PIL import Image, ImageDraw, ImageFile

ImageFile.LOAD_TRUNCATED_IMAGES = True
Image.MAX_IMAGE_PIXELS = None

CLEAN_ROOT = Path("/root/autodl-tmp/dr_foagent_clean")
CLASSIC7_MANIFEST = CLEAN_ROOT / "step0_anchors" / "classic7_manifest.json"
DEFAULT_DL = CLEAN_ROOT / "step1_agent_rgb" / "sft_data_multidomain_v2" / "dl_tgif2"
DEFAULT_OUT = CLEAN_ROOT / "step1_agent_rgb" / "sft_data_multidomain_v2" / "tgif2_flux_raw"


def load_cocoglide_ids(manifest_path: Path) -> Set[str]:
    ids: Set[str] = set()
    if not manifest_path.is_file():
        return ids
    for r in json.loads(manifest_path.read_text(encoding="utf-8")):
        if r.get("dataset") != "cocoglide":
            continue
        stem = Path(r["native_path"]).stem
        for m in re.findall(r"\d{4,12}", stem):
            ids.add(str(int(m)))
    return ids


def extract_coco_id(sample_id: str) -> Optional[str]:
    # Examples: tgif_real_516316, tgif_flux1dev_516316_0
    m = re.search(r"tgif_(?:real|flux1dev)_(\d+)", str(sample_id))
    if not m:
        return None
    return str(int(m.group(1)))


def detect_ext(raw: bytes) -> str:
    if raw[:3] == b"\xff\xd8\xff":
        return ".jpg"
    if raw[:8] == b"\x89PNG\r\n\x1a\n":
        return ".png"
    if raw[:4] == b"RIFF" and raw[8:12] == b"WEBP":
        return ".webp"
    return ".png"


def mask_bytes_to_bboxes(mask_bytes: bytes, img_w: int, img_h: int) -> Tuple[List[List[int]], float]:
    m_im = Image.open(io.BytesIO(mask_bytes)).convert("L")
    if m_im.size != (img_w, img_h):
        m_im = m_im.resize((img_w, img_h), Image.Resampling.NEAREST)
    m_bin = (np.asarray(m_im, dtype=np.uint8) > 127).astype(np.uint8)
    frac = float(m_bin.mean())
    if frac <= 0.0:
        return [], 0.0

    # Connected components to produce tight localized boxes; ignore tiny noise specks
    n_labels, _, stats, _ = cv2.connectedComponentsWithStats(m_bin, connectivity=8)
    boxes: List[List[int]] = []
    min_comp_area = max(36, int(0.001 * img_w * img_h))
    for lbl in range(1, n_labels):
        x, y, w, h, area = [int(v) for v in stats[lbl]]
        if area < min_comp_area or w < 8 or h < 8:
            continue
        boxes.append([x, y, x + w, y + h])

    if not boxes:
        ys, xs = np.where(m_bin > 0)
        if len(xs) > 0:
            boxes = [[int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1]]

    # Sort by area desc and keep top 3 components to avoid noisy fragmentation
    boxes.sort(key=lambda b: (b[2] - b[0]) * (b[3] - b[1]), reverse=True)
    return boxes[:3], frac


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dl-dir", default=str(DEFAULT_DL))
    ap.add_argument("--out-dir", default=str(DEFAULT_OUT))
    ap.add_argument("--classic7-manifest", default=str(CLASSIC7_MANIFEST))
    ap.add_argument("--min-mask-frac", type=float, default=0.01)
    ap.add_argument("--max-mask-frac", type=float, default=0.45)
    ap.add_argument("--max-per-class", type=int, default=800)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    rng = random.Random(args.seed)
    cg_ids = load_cocoglide_ids(Path(args.classic7_manifest))
    print(f"[TGIF2] Loaded {len(cg_ids)} CocoGlide COCO IDs for strict exclusion", flush=True)

    au_by_base: Dict[str, Tuple[str, bytes, int, int]] = {}
    tp_by_base: Dict[str, Tuple[str, bytes, List[List[int]], int, int, float]] = {}

    skipped_cg = 0
    skipped_mask = 0
    n_tgif_rows = 0

    for fp in sorted(Path(args.dl_dir).glob("*.parquet")):
        t = pq.read_table(fp, columns=["id", "image", "mask", "label_text", "dataset", "method"])
        ds_col = t["dataset"].to_pylist()
        if "TGIF2_flux1dev" not in set(ds_col):
            continue
        ids = t["id"].to_pylist()
        imgs = t["image"].to_pylist()
        msks = t["mask"].to_pylist()
        lbls = t["label_text"].to_pylist()
        for sid, im, mk, lbl, ds in zip(ids, imgs, msks, lbls, ds_col):
            if ds != "TGIF2_flux1dev" or im is None:
                continue
            n_tgif_rows += 1
            cid = extract_coco_id(sid)
            if cid is None:
                continue
            if cid in cg_ids:
                skipped_cg += 1
                continue
            raw_b = im["bytes"] if isinstance(im, dict) else im
            if not raw_b:
                continue
            with Image.open(io.BytesIO(raw_b)) as pil_im:
                w, h = pil_im.size
            if lbl == "real":
                if cid not in au_by_base:
                    au_by_base[cid] = (str(sid), raw_b, w, h)
            elif lbl == "fake":
                if mk is None:
                    continue
                mk_b = mk["bytes"] if isinstance(mk, dict) else mk
                boxes, frac = mask_bytes_to_bboxes(mk_b, w, h)
                if not boxes or not (args.min_mask_frac <= frac <= args.max_mask_frac):
                    skipped_mask += 1
                    continue
                # Keep one clean edit per base COCO ID
                if cid not in tp_by_base:
                    tp_by_base[cid] = (str(sid), raw_b, boxes, w, h, frac)

    # Strictly disjoint base COCO IDs between au and tp!
    common_bases = sorted(set(au_by_base.keys()) & set(tp_by_base.keys()))
    rng.shuffle(common_bases)
    half = min(args.max_per_class, len(common_bases) // 2)
    au_cids = common_bases[:half]
    tp_cids = common_bases[half : 2 * half]
    assert set(au_cids).isdisjoint(set(tp_cids))

    print(
        f"[TGIF2] scanned={n_tgif_rows}, skipped_cocoglide={skipped_cg}, skipped_mask={skipped_mask}, "
        f"common_clean_bases={len(common_bases)} -> disjoint export {half}:{half}",
        flush=True,
    )

    out_dir = Path(args.out_dir)
    au_dir = out_dir / "tgif2_au"
    tp_dir = out_dir / "tgif2_tp"
    vis_dir = out_dir / "verify_vis"
    au_dir.mkdir(parents=True, exist_ok=True)
    tp_dir.mkdir(parents=True, exist_ok=True)
    vis_dir.mkdir(parents=True, exist_ok=True)

    au_lines: List[str] = []
    au_exts = Counter()
    for cid in au_cids:
        sid, raw_b, w, h = au_by_base[cid]
        ext = detect_ext(raw_b)
        au_exts[ext] += 1
        fname = f"tgif2_au_{cid}{ext}"
        (au_dir / fname).write_bytes(raw_b)
        au_lines.append(fname)
    (au_dir / "tgif2_au.txt").write_text("\n".join(au_lines) + "\n", encoding="utf-8")

    tp_recs: List[Dict[str, Any]] = []
    tp_exts = Counter()
    mask_fracs: List[float] = []
    for k, cid in enumerate(tp_cids):
        sid, raw_b, boxes, w, h, frac = tp_by_base[cid]
        ext = detect_ext(raw_b)
        tp_exts[ext] += 1
        mask_fracs.append(frac)
        fname = f"tgif2_tp_{cid}{ext}"
        out_p = tp_dir / fname
        out_p.write_bytes(raw_b)
        tp_recs.append(
            {
                "forged_path": fname,
                "bboxes": boxes,
                "coco_id": cid,
                "orig_w": w,
                "orig_h": h,
                "mask_frac": round(frac, 4),
            }
        )
        if k < 8:
            with Image.open(out_p) as im:
                vis = im.convert("RGB")
                dr = ImageDraw.Draw(vis)
                for b in boxes:
                    dr.rectangle(b, outline=(255, 0, 0), width=3)
                vis.save(vis_dir / f"vis_{k:02d}_{cid}.png")

    (tp_dir / "tgif2_tp.json").write_text(json.dumps(tp_recs, indent=2, ensure_ascii=False), encoding="utf-8")

    stats = {
        "n_au": len(au_lines),
        "n_tp": len(tp_recs),
        "skipped_cocoglide": skipped_cg,
        "skipped_mask": skipped_mask,
        "au_exts": dict(au_exts),
        "tp_exts": dict(tp_exts),
        "mask_frac_median": round(float(np.median(mask_fracs)), 4) if mask_fracs else 0.0,
        "mask_frac_min": round(float(min(mask_fracs)), 4) if mask_fracs else 0.0,
        "mask_frac_max": round(float(max(mask_fracs)), 4) if mask_fracs else 0.0,
        "au_dir": str(au_dir),
        "tp_dir": str(tp_dir),
    }
    (out_dir / "tgif2_export_stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print("[TGIF2 DONE]", json.dumps(stats, indent=2), flush=True)


if __name__ == "__main__":
    main()

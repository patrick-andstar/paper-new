#!/usr/bin/env python3
"""Prepare a clean, zero-2nd-order-leakage multi-domain image pool for Step 4C (L2 Arbiter).

Strictly excludes:
  - MMFusion v1 pretraining 5 datasets (CASIA2, IMD2020, FantasticReality, TampCOCO, compRAISE)
  - All 9-bench test sets (Classic-7 + NIST16 + SID-Set)
  - Step 3A Agent-RGB training source (MagicBrush)

Combines 3 clean, verified OOD sources (all symmetric in format & resolution per source):
  1. lorenzo_splicing: lorenzo-morelli/image-splicing-deepfake-mix (splicing/paste + authentic natural JPGs; deepfake/face-gen filtered out)
  2. autosplice:       howlyu/autosplice_vlm (VisualNews natural PNGs + DALL-E2 local edits; strict disjoint base_id between au & tp)
  3. ultraedit_reg:    BleachNick/UltraEdit_Region_Based_100k (512x512 natural JPGs + local region edits with mask area in [0.01, 0.50]; strict disjoint pair_id between au & tp)

Exports native images (preserving raw original bytes) + temporary 832x832 PNG copies for frozen Agent-RGB,
writes `l2_pool_manifest.json` matching Classic-7 manifest schema so Step 0C & Step 1 eval scripts run unmodified.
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
DEFAULT_DL = CLEAN_ROOT / "step4_arbiter" / "l2_probe_dl"
DEFAULT_OUT = CLEAN_ROOT / "step4_arbiter" / "l2_clean_pool"


def classify_lorenzo_caption(c: str) -> str:
    cl = (c or "").lower()
    # Filter out whole-image deepfake / synthetic face generation so this source stays pure natural-image splicing
    if any(w in cl for w in ["deepfake", "face swap", "ai-generated", "synthetically generated", "entire image is fake"]):
        return "drop"
    au_kw = [
        "genuine", "authentic", "unaltered", "unedited", "untouched", "unmodified",
        "no evidence of", "no signs of", "no manipulation", "free of any",
        "original and", "not been", "completely real", "no tampering", "appears real",
    ]
    tp_kw = [
        "splic", "fake", "tamper", "improperly", "artificially", "copied and pasted",
        "inserted", "stitched", "forged", "manipulat", "alter", "edit",
        "introduced from another source", "pasted", "added", "integrated",
    ]
    if any(k in cl for k in au_kw) and not any(
        k in cl for k in ["splic", "improperly", "artificially", "stitched", "copied and pasted", "fake", "introduced from another source"]
    ):
        return "au"
    if any(k in cl for k in tp_kw):
        return "tp"
    return "drop"


def detect_ext(raw: bytes) -> str:
    if raw[:3] == b"\xff\xd8\xff":
        return ".jpg"
    if raw[:8] == b"\x89PNG\r\n\x1a\n":
        return ".png"
    if raw[:4] == b"RIFF" and raw[8:12] == b"WEBP":
        return ".webp"
    return ".png"


def export_item(task: Tuple[str, str, bool, bytes, Path, Path]) -> Dict[str, Any]:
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
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dl-dir", default=str(DEFAULT_DL))
    ap.add_argument("--out-dir", default=str(DEFAULT_OUT))
    ap.add_argument("--max-lorenzo-per-class", type=int, default=1800)
    ap.add_argument("--max-autosplice-per-class", type=int, default=855)
    ap.add_argument("--max-ultraedit-per-class", type=int, default=1100)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--workers", type=int, default=16)
    args = ap.parse_args()

    rng = random.Random(args.seed)
    dl_dir = Path(args.dl_dir)
    out_dir = Path(args.out_dir)
    native_root = out_dir / "native"
    png832_root = out_dir / "png_832"
    for ds in ("lorenzo_splicing", "autosplice", "ultraedit_reg"):
        (native_root / ds).mkdir(parents=True, exist_ok=True)
        (png832_root / ds).mkdir(parents=True, exist_ok=True)

    tasks: List[Tuple[str, str, bool, bytes, Path, Path]] = []

    # 1. Lorenzo-Splicing (pure JPG natural splicing + authentic)
    lor_au: List[bytes] = []
    lor_tp: List[bytes] = []
    lor_files = sorted(dl_dir.glob("lorenzo_*.parquet"))
    for fp in lor_files:
        t = pq.read_table(fp, columns=["image", "caption"])
        caps = t["caption"].to_pylist()
        imgs = t["image"].to_pylist()
        for c, im in zip(caps, imgs):
            lbl = classify_lorenzo_caption(c)
            if lbl == "drop" or im is None:
                continue
            b = im["bytes"] if isinstance(im, dict) else im
            if not b or detect_ext(b) != ".jpg":
                continue
            if lbl == "au":
                lor_au.append(b)
            else:
                lor_tp.append(b)
    rng.shuffle(lor_au)
    rng.shuffle(lor_tp)
    n_lor = min(args.max_lorenzo_per_class, len(lor_au), len(lor_tp))
    print(f"[Lorenzo] available au={len(lor_au)}, tp={len(lor_tp)} -> keeping {n_lor}:{n_lor}", flush=True)
    for k, b in enumerate(lor_au[:n_lor]):
        tasks.append((f"lor_au_{k:05d}", "lorenzo_splicing", False, b, native_root / "lorenzo_splicing", png832_root / "lorenzo_splicing"))
    for k, b in enumerate(lor_tp[:n_lor]):
        tasks.append((f"lor_tp_{k:05d}", "lorenzo_splicing", True, b, native_root / "lorenzo_splicing", png832_root / "lorenzo_splicing"))

    # 2. AutoSplice (strictly disjoint base_id between au & tp -> zero same-source leakage!)
    as_au_by_base: Dict[str, bytes] = {}
    as_tp_by_base: Dict[str, bytes] = {}
    for fp in sorted(dl_dir.glob("autosplice_*.parquet")):
        t = pq.read_table(fp, columns=["image", "image_id"])
        for iid, im in zip(t["image_id"].to_pylist(), t["image"].to_pylist()):
            if im is None:
                continue
            b = im["bytes"] if isinstance(im, dict) else im
            s = str(iid)
            base = s.split("_")[0].split(".")[0]
            if "_" in s:
                if base not in as_tp_by_base:
                    as_tp_by_base[base] = b
            else:
                if base not in as_au_by_base:
                    as_au_by_base[base] = b
    all_bases = sorted(set(as_au_by_base.keys()) & set(as_tp_by_base.keys()))
    rng.shuffle(all_bases)
    half = min(args.max_autosplice_per_class, len(all_bases) // 2)
    au_bases = all_bases[:half]
    tp_bases = all_bases[half : 2 * half]
    assert set(au_bases).isdisjoint(set(tp_bases))
    print(f"[AutoSplice] disjoint paired bases={len(all_bases)} -> keeping {half}:{half} (strictly disjoint base_id)", flush=True)
    for k, base in enumerate(au_bases):
        tasks.append((f"as_au_{base}", "autosplice", False, as_au_by_base[base], native_root / "autosplice", png832_root / "autosplice"))
    for k, base in enumerate(tp_bases):
        tasks.append((f"as_tp_{base}", "autosplice", True, as_tp_by_base[base], native_root / "autosplice", png832_root / "autosplice"))

    # 3. UltraEdit Region-Based (strictly disjoint pair index, local mask area in [0.01, 0.50], symmetric 512x512 JPG)
    ue_au: List[Tuple[str, bytes]] = []
    ue_tp: List[Tuple[str, bytes]] = []
    for sh_i, fp in enumerate(sorted(dl_dir.glob("ultraedit_*.parquet"))):
        t = pq.read_table(fp, columns=["idx", "source_image", "edited_image", "mask_image"])
        idxs = t["idx"].to_pylist()
        srcs = t["source_image"].to_pylist()
        edts = t["edited_image"].to_pylist()
        msks = t["mask_image"].to_pylist()
        for row_i, (rid, sim, eim, mim) in enumerate(zip(idxs, srcs, edts, msks)):
            if sim is None or eim is None or mim is None:
                continue
            sb = sim["bytes"] if isinstance(sim, dict) else sim
            eb = eim["bytes"] if isinstance(eim, dict) else eim
            mb = mim["bytes"] if isinstance(mim, dict) else mim
            if detect_ext(sb) != ".jpg" or detect_ext(eb) != ".jpg":
                continue
            # Check local edit mask fraction on candidate edits (and keep symmetric filtering on source)
            m_arr = np.asarray(Image.open(io.BytesIO(mb)).convert("L"))
            frac = float((m_arr > 127).mean())
            if not (0.01 <= frac <= 0.50):
                continue
            if (row_i % 2) == 0:
                ue_au.append((f"ue_au_s{sh_i}_{rid}", sb))
            else:
                ue_tp.append((f"ue_tp_s{sh_i}_{rid}", eb))
    rng.shuffle(ue_au)
    rng.shuffle(ue_tp)
    n_ue = min(args.max_ultraedit_per_class, len(ue_au), len(ue_tp))
    print(f"[UltraEdit-Reg] local(1%-50%) disjoint au={len(ue_au)}, tp={len(ue_tp)} -> keeping {n_ue}:{n_ue}", flush=True)
    for uid, b in ue_au[:n_ue]:
        tasks.append((uid, "ultraedit_reg", False, b, native_root / "ultraedit_reg", png832_root / "ultraedit_reg"))
    for uid, b in ue_tp[:n_ue]:
        tasks.append((uid, "ultraedit_reg", True, b, native_root / "ultraedit_reg", png832_root / "ultraedit_reg"))

    print(f"[EXPORT] Exporting {len(tasks)} images with {args.workers} threads...", flush=True)
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        rows = list(ex.map(export_item, tasks))

    for i, r in enumerate(rows):
        r["idx"] = i

    manifest_path = out_dir / "l2_pool_manifest.json"
    manifest_path.write_text(json.dumps(rows, indent=2, ensure_ascii=False), encoding="utf-8")

    # Summary stats
    by_ds = Counter((r["dataset"], r["gt_fake"], r["file_ext"]) for r in rows)
    print(f"[DONE] Wrote {len(rows)} entries -> {manifest_path}", flush=True)
    for k, v in sorted(by_ds.items()):
        print(f"  {k}: {v}", flush=True)


if __name__ == "__main__":
    main()

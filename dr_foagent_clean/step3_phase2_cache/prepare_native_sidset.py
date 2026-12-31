#!/usr/bin/env python3
"""Stream-download native-resolution SID-Set (20,000 images: label=0 authentic + label=2 tampered)
from saberzl/SID_Set validation split (34 shards), preserving raw original image bytes bit-for-bit
for native-resolution MMFusion v1 and deleting each parquet shard immediately after extraction.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import io
import json
import os
import subprocess
import time
from pathlib import Path
from typing import Any, Dict, List, Set

import pyarrow.parquet as pq
from PIL import Image

CLEAN_ROOT = Path("/root/autodl-tmp/dr_foagent_clean")
OUT_ROOT = CLEAN_ROOT / "step3_phase2_cache/native_sidset"
TMP_DL = OUT_ROOT / "_tmp_parquet"
SENTINEL_MANIFEST = CLEAN_ROOT / "step0_anchors/sentinel800_manifest.json"
ENDPOINT = os.environ.get("HF_ENDPOINT", "https://hf-mirror.com")


def detect_ext(raw: bytes) -> str:
    if raw[:3] == b"\xff\xd8\xff":
        return ".jpg"
    if raw[:8] == b"\x89PNG\r\n\x1a\n":
        return ".png"
    if raw[:4] == b"RIFF" and raw[8:12] == b"WEBP":
        return ".webp"
    if raw[:4] in (b"II*\x00", b"MM\x00*"):
        return ".tif"
    return ".png"


def load_sentinel_sid_stems() -> Set[str]:
    if not SENTINEL_MANIFEST.is_file():
        return set()
    recs = json.loads(SENTINEL_MANIFEST.read_text(encoding="utf-8"))
    return {r["stem"] for r in recs if r["dataset"] == "sid_set_s500"}


def process_shard(shard_idx: int, total_shards: int, au_dir: Path, tp_dir: Path, sentinel_stems: Set[str]) -> List[Dict[str, Any]]:
    shard_done_json = OUT_ROOT / "_shard_meta" / f"shard_{shard_idx:02d}.json"
    if shard_done_json.is_file():
        return json.loads(shard_done_json.read_text(encoding="utf-8"))

    fname = f"data/validation-{shard_idx:05d}-of-{total_shards:05d}.parquet"
    url = f"{ENDPOINT}/datasets/saberzl/SID_Set/resolve/main/{fname}"
    local_p = TMP_DL / f"val_{shard_idx:02d}.parquet"
    part_p = TMP_DL / f"val_{shard_idx:02d}.parquet.part"
    TMP_DL.mkdir(parents=True, exist_ok=True)

    for attempt in range(4):
        cmd = [
            "curl", "-fSL", "-C", "-", "--retry", "3", "--retry-delay", "3",
            "--connect-timeout", "20", "-o", str(part_p), url,
        ]
        res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        if res.returncode == 0 and part_p.is_file() and part_p.stat().st_size > 10_000_000:
            try:
                pq.read_metadata(part_p)
                part_p.replace(local_p)
                break
            except Exception as e:
                print(f"[shard {shard_idx:02d} corrupt retry {attempt+1}] {e}", flush=True)
                part_p.unlink(missing_ok=True)
        else:
            print(f"[shard {shard_idx:02d} curl retry {attempt+1}] rc={res.returncode} {res.stderr.strip()[-150:]}", flush=True)
        time.sleep(2.0 * (attempt + 1))
    else:
        raise RuntimeError(f"Failed to download shard {shard_idx:02d}")

    tbl = pq.read_table(local_p, columns=["img_id", "image", "width", "height", "label"])
    img_ids = tbl["img_id"].to_pylist()
    images = tbl["image"].to_pylist()
    widths = tbl["width"].to_pylist()
    heights = tbl["height"].to_pylist()
    labels = tbl["label"].to_pylist()

    recs: List[Dict[str, Any]] = []
    for iid, im_obj, w, h, lbl in zip(img_ids, images, widths, heights, labels):
        lbl_i = int(lbl)
        if lbl_i not in (0, 2):
            continue  # Exclude label=1 (full_synthetic); ForgeryVCR evaluates label=0 (AU) + label=2 (TP)
        gt_fake = lbl_i == 2
        raw = im_obj["bytes"]
        ext = detect_ext(raw)
        stem = str(iid).strip()
        dst_dir = tp_dir if gt_fake else au_dir
        out_p = dst_dir / f"{stem}{ext}"
        if not out_p.is_file():
            out_p.write_bytes(raw)
        if not w or not h:
            with Image.open(io.BytesIO(raw)) as im:
                w, h = im.size
        recs.append(
            {
                "dataset": "sid_set",
                "official_ds_key": "SID_Set_tp" if gt_fake else "SID_Set_au",
                "gt_fake": gt_fake,
                "native_path": str(out_p),
                "stem": stem,
                "file_ext": ext,
                "orig_w": int(w),
                "orig_h": int(h),
                "pixel_area": int(w) * int(h),
                "in_sentinel800": stem in sentinel_stems,
            }
        )

    # Immediately delete parquet shard to keep peak disk near zero
    local_p.unlink(missing_ok=True)
    shard_done_json.parent.mkdir(parents=True, exist_ok=True)
    shard_done_json.write_text(json.dumps(recs, indent=1), encoding="utf-8")
    print(f"[shard {shard_idx:02d}/{total_shards}] extracted={len(recs)} (au={sum(1 for r in recs if not r['gt_fake'])}, tp={sum(1 for r in recs if r['gt_fake'])}) & cleaned parquet", flush=True)
    return recs


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--total-shards", type=int, default=34)
    ap.add_argument("--workers", type=int, default=3)
    args = ap.parse_args()

    t0 = time.time()
    au_dir = OUT_ROOT / "SID_Set_au"
    tp_dir = OUT_ROOT / "SID_Set_tp"
    au_dir.mkdir(parents=True, exist_ok=True)
    tp_dir.mkdir(parents=True, exist_ok=True)

    sentinel_stems = load_sentinel_sid_stems()
    print(f"[SID-Set Native] Starting stream export of {args.total_shards} validation shards (sentinel stems={len(sentinel_stems)}) ...", flush=True)

    all_recs: List[Dict[str, Any]] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(process_shard, i, args.total_shards, au_dir, tp_dir, sentinel_stems) for i in range(args.total_shards)]
        for fut in concurrent.futures.as_completed(futs):
            all_recs.extend(fut.result())

    # Deterministic order: authentic then tampered, sorted by stem
    all_recs.sort(key=lambda r: (int(r["gt_fake"]), r["stem"]))
    for idx, r in enumerate(all_recs):
        r["idx"] = idx

    n_au = sum(1 for r in all_recs if not r["gt_fake"])
    n_tp = sum(1 for r in all_recs if r["gt_fake"])
    n_sent_hit = sum(1 for r in all_recs if r["in_sentinel800"])
    manifest_p = OUT_ROOT / "native_sidset_manifest.json"
    manifest_p.write_text(json.dumps(all_recs, indent=1), encoding="utf-8")

    stats = {
        "total_n": len(all_recs),
        "au_n": n_au,
        "tp_n": n_tp,
        "sentinel800_overlap_found": n_sent_hit,
        "strictly_unseen_n": len(all_recs) - n_sent_hit,
        "elapsed_sec": round(time.time() - t0, 1),
    }
    (OUT_ROOT / "export_stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print("\n=== Native SID-Set Export Complete ===")
    print(json.dumps(stats, indent=2), flush=True)


if __name__ == "__main__":
    main()

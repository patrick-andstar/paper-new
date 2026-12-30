#!/usr/bin/env python3
"""Build Classic-7 (4,148) + Sentinel-800 (800) manifests and official 832x PNG caches."""

from __future__ import annotations

import argparse
import concurrent.futures
import io
import json
import random
import struct
import time
import urllib.request
import zlib
from pathlib import Path
from typing import Any, Dict, List, Tuple

from PIL import Image, ImageFile
from tqdm import tqdm

ImageFile.LOAD_TRUNCATED_IMAGES = True
Image.MAX_IMAGE_PIXELS = None

CLEAN_ROOT = Path("/root/autodl-tmp/dr_foagent_clean")
STEP0_ROOT = CLEAN_ROOT / "step0_anchors"
NATIVE_ROOT = Path("/root/autodl-tmp/native_9bench")
CACHE_832_ROOT = STEP0_ROOT / "cache_832"
TOOL_MAPS_ROOT = STEP0_ROOT / "tool_maps"
SENTINEL_832_ROOT = STEP0_ROOT / "sentinel800_832"

IMG_EXTS = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp", ".webp"}

# Strict official Classic-7 spec: (dataset, official_ds_key, src_dir, gt_fake, expected_n)
CLASSIC7_SPEC = [
    ("casia1",      "casia1_tp",      NATIVE_ROOT / "3947_Datasets/casia1_tp/forged",   True,  920),
    ("casia1",      "casia1_au",      NATIVE_ROOT / "3947_Datasets/casia1_au",          False, 800),
    ("coverage",    "coverage_tp",    NATIVE_ROOT / "3947_Datasets/coverage_tp/forged", True,  100),
    ("coverage",    "coverage_au",    NATIVE_ROOT / "3947_Datasets/coverage_au",        False, 100),
    ("cocoglide",   "glide_tp",       NATIVE_ROOT / "3947_Datasets/glide_tp/forged",    True,  512),
    ("cocoglide",   "glide_au",       NATIVE_ROOT / "3947_Datasets/glide_au",           False, 512),
    ("columbia",    "columbia_tp",    NATIVE_ROOT / "3947_Datasets/columbia_tp/forged", True,  180),
    ("columbia",    "columbia_au",    NATIVE_ROOT / "3947_Datasets/columbia_au",        False, 183),
    ("dso",         "dso_tp",         NATIVE_ROOT / "3947_Datasets/dso_tp/forged",      True,  100),
    ("dso",         "dso_au",         NATIVE_ROOT / "3947_Datasets/dso_au",             False, 100),
    ("korus",       "korus_tp",       NATIVE_ROOT / "3947_Datasets/korus_tp/forged",    True,  220),
    ("korus",       "korus_au",       NATIVE_ROOT / "3947_Datasets/korus_au",           False, 220),
    ("in_the_wild", "in_the_wild_tp", NATIVE_ROOT / "in_the_wild/label_in_wild/images", True,  201),
]

HF_MIRROR_BASE = "https://hf-mirror.com/datasets/ForgeryVCR-Team/ForgeryVCR/resolve/main/datasets/test"
SENTINEL_SPEC = [
    ("nist16_s300",  "NIST16_tp",  f"{HF_MIRROR_BASE}/NIST16_tp.zip",  True,  150),
    ("nist16_s300",  "NIST16_au",  f"{HF_MIRROR_BASE}/NIST16_au.zip",  False, 150),
    ("sid_set_s500", "SID_Set_tp", f"{HF_MIRROR_BASE}/SID_Set_tp.zip", True,  250),
    ("sid_set_s500", "SID_Set_au", f"{HF_MIRROR_BASE}/SID_Set_au.zip", False, 250),
]


def list_images(folder: Path) -> List[Path]:
    assert folder.is_dir(), f"Missing directory: {folder}"
    files = sorted(
        p for p in folder.iterdir()
        if p.is_file() and not p.name.startswith(".") and p.suffix.lower() in IMG_EXTS
    )
    stems = [p.stem for p in files]
    assert len(stems) == len(set(stems)), f"Duplicate stems in {folder}"
    return files


def probe_image_size(path_str: str) -> Tuple[int, int]:
    with Image.open(path_str) as im:
        return im.size


def resize_to_832_png(task: Tuple[str, str]) -> Tuple[int, int]:
    src_str, dst_str = task
    dst = Path(dst_str)
    with Image.open(src_str) as im:
        orig_w, orig_h = im.size
        if not dst.is_file():
            dst.parent.mkdir(parents=True, exist_ok=True)
            im_rgb = im.convert("RGB")
            im_832 = im_rgb.resize((832, 832), Image.Resampling.LANCZOS)
            tmp = dst.with_suffix(".tmp.png")
            im_832.save(tmp, format="PNG")
            tmp.replace(dst)
    return orig_w, orig_h


def build_classic7(verify_only: bool, workers: int) -> List[Dict[str, Any]]:
    t0 = time.time()
    records: List[Dict[str, Any]] = []
    resize_tasks: List[Tuple[str, str]] = []
    per_key_rel_lines: Dict[str, List[str]] = {}

    idx = 0
    for ds_name, off_key, src_dir, gt_fake, expected_n in CLASSIC7_SPEC:
        files = list_images(src_dir)
        assert len(files) == expected_n, f"{off_key}: expected {expected_n}, found {len(files)}"
        rel_lines = []
        for p in files:
            rel_img = f"forged/{p.stem}.png" if gt_fake else f"{p.stem}.png"
            out_png = CACHE_832_ROOT / off_key / rel_img
            rel_lines.append(rel_img)
            records.append(
                {
                    "idx": idx,
                    "dataset": ds_name,
                    "official_ds_key": off_key,
                    "gt_fake": gt_fake,
                    "native_path": str(p),
                    "img_832_path": str(out_png),
                    "rel_832_path": f"{off_key}/{rel_img}",
                    "stem": p.stem,
                    "file_ext": p.suffix.lower(),
                }
            )
            resize_tasks.append((str(p), str(out_png)))
            idx += 1
        per_key_rel_lines[off_key] = rel_lines

    assert len(records) == 4148, f"Expected 4148 total Classic-7 samples, got {len(records)}"

    if verify_only:
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
            sizes = list(
                tqdm(
                    ex.map(probe_image_size, [r["native_path"] for r in records]),
                    total=len(records),
                    desc="Verify Classic-7",
                )
            )
    else:
        with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as ex:
            sizes = list(
                tqdm(
                    ex.map(resize_to_832_png, resize_tasks, chunksize=16),
                    total=len(resize_tasks),
                    desc="Build 832x PNG",
                )
            )

    for rec, (w, h) in zip(records, sizes):
        rec["orig_w"] = int(w)
        rec["orig_h"] = int(h)
        rec["pixel_area"] = int(w * h)

    by_ds: Dict[str, List[Dict[str, Any]]] = {}
    for r in records:
        by_ds.setdefault(r["dataset"], []).append(r)

    print(f"\n[Classic-7 Verified] total={len(records)} elapsed={time.time()-t0:.1f}s")
    for ds_name, items in by_ds.items():
        n_tp = sum(1 for x in items if x["gt_fake"])
        n_au = len(items) - n_tp
        max_item = max(items, key=lambda x: x["pixel_area"])
        print(
            f"  {ds_name:12s}: n={len(items):4d} (tp={n_tp:3d}, au={n_au:3d}) "
            f"max_res={max_item['orig_w']}x{max_item['orig_h']}"
        )

    if verify_only:
        return records

    for off_key, lines in per_key_rel_lines.items():
        ds_dir = CACHE_832_ROOT / off_key
        ds_dir.mkdir(parents=True, exist_ok=True)
        (ds_dir / f"{off_key}.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")

    STEP0_ROOT.mkdir(parents=True, exist_ok=True)
    (STEP0_ROOT / "classic7_manifest.json").write_text(
        json.dumps(records, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    eval_dataset = []
    tool_indices = {"ELA": [], "NPP": [], "FFT": []}
    for r in records:
        eval_dataset.append(
            {
                "idx": r["idx"],
                "images": [r["img_832_path"]],
                "dataset": r["official_ds_key"],
                "canonical_dataset": r["dataset"],
                "is_tampered": r["gt_fake"],
            }
        )
        for tool in ("ELA", "NPP", "FFT"):
            tpath = TOOL_MAPS_ROOT / r["official_ds_key"] / tool / f"{r['stem']}_{tool}.png"
            tool_indices[tool].append(
                {
                    "image_path": r["img_832_path"],
                    "tool_map_path": str(tpath),
                }
            )

    (CACHE_832_ROOT / "eval_dataset.json").write_text(json.dumps(eval_dataset, indent=2), encoding="utf-8")
    for tool, items in tool_indices.items():
        (CACHE_832_ROOT / f"tool_maps_{tool}.json").write_text(json.dumps(items, indent=2), encoding="utf-8")

    print(f"[DONE] Wrote {STEP0_ROOT / 'classic7_manifest.json'} and official 832x manifests.")
    return records


def _http_range(url: str, start: int, end: int, retries: int = 4) -> bytes:
    last_err = None
    for attempt in range(retries):
        req = urllib.request.Request(url, headers={"Range": f"bytes={start}-{end}", "User-Agent": "Mozilla/5.0"})
        try:
            with urllib.request.urlopen(req, timeout=60) as resp:
                return resp.read()
        except Exception as e:
            last_err = e
            time.sleep(1.5 * (attempt + 1))
    raise RuntimeError(f"Range fetch failed {url} [{start}-{end}]: {last_err}")


def _http_size(url: str) -> int:
    req = urllib.request.Request(url, headers={"Range": "bytes=0-0", "User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=30) as resp:
        cr = resp.headers.get("Content-Range", "")
        if "/" in cr:
            return int(cr.split("/")[-1])
        cl = resp.headers.get("Content-Length")
        if cl:
            return int(cl)
    raise RuntimeError(f"Cannot determine remote size for {url}")


def _read_remote_zip_cd(url: str) -> List[Dict[str, Any]]:
    size = _http_size(url)
    tail_len = min(size, 131072)
    tail = _http_range(url, size - tail_len, size - 1)
    eocd_pos = tail.rfind(b"PK\x05\x06")
    assert eocd_pos != -1, f"EOCD not found in {url}"
    cd_size, cd_offset = struct.unpack_from("<II", tail, eocd_pos + 12)

    if cd_size == 0xFFFFFFFF or cd_offset == 0xFFFFFFFF:
        loc_pos = tail.rfind(b"PK\x06\x07", 0, eocd_pos)
        assert loc_pos != -1, "ZIP64 locator not found"
        z64_off = struct.unpack_from("<Q", tail, loc_pos + 8)[0]
        z64 = _http_range(url, z64_off, z64_off + 55)
        assert z64[:4] == b"PK\x06\x06", "Bad ZIP64 EOCD"
        cd_size, cd_offset = struct.unpack_from("<QQ", z64, 40)

    cd = _http_range(url, cd_offset, cd_offset + cd_size - 1)
    entries = []
    pos = 0
    while pos < len(cd):
        if cd[pos : pos + 4] != b"PK\x01\x02":
            break
        method = struct.unpack_from("<H", cd, pos + 10)[0]
        comp_sz, uncomp_sz = struct.unpack_from("<II", cd, pos + 20)
        fn_len, ex_len, cm_len = struct.unpack_from("<HHH", cd, pos + 28)
        loc_off = struct.unpack_from("<I", cd, pos + 42)[0]
        name = cd[pos + 46 : pos + 46 + fn_len].decode("utf-8", errors="replace")
        extra = cd[pos + 46 + fn_len : pos + 46 + fn_len + ex_len]
        if comp_sz == 0xFFFFFFFF or uncomp_sz == 0xFFFFFFFF or loc_off == 0xFFFFFFFF:
            ep = 0
            while ep + 4 <= len(extra):
                eid, esz = struct.unpack_from("<HH", extra, ep)
                ep += 4
                if eid == 1:
                    off_in = ep
                    if uncomp_sz == 0xFFFFFFFF:
                        uncomp_sz = struct.unpack_from("<Q", extra, off_in)[0]
                        off_in += 8
                    if comp_sz == 0xFFFFFFFF:
                        comp_sz = struct.unpack_from("<Q", extra, off_in)[0]
                        off_in += 8
                    if loc_off == 0xFFFFFFFF:
                        loc_off = struct.unpack_from("<Q", extra, off_in)[0]
                    break
                ep += esz
        entries.append(
            {
                "name": name,
                "method": method,
                "comp_sz": comp_sz,
                "uncomp_sz": uncomp_sz,
                "loc_off": loc_off,
            }
        )
        pos += 46 + fn_len + ex_len + cm_len
    return entries


def _fetch_zip_member(task: Tuple[str, Dict[str, Any], str]) -> Tuple[int, int]:
    url, entry, dst_str = task
    dst = Path(dst_str)
    if dst.is_file():
        with Image.open(dst) as im:
            return im.size
    loc_off = entry["loc_off"]
    buf = _http_range(url, loc_off, loc_off + 30 + entry["comp_sz"] + 1024)
    assert buf[:4] == b"PK\x03\x04", f"Bad local header for {entry['name']}"
    fn_len, ex_len = struct.unpack_from("<HH", buf, 26)
    data_start = 30 + fn_len + ex_len
    comp_data = buf[data_start : data_start + entry["comp_sz"]]
    if entry["method"] == 0:
        raw = comp_data
    elif entry["method"] == 8:
        raw = zlib.decompress(comp_data, -15)
    else:
        raise RuntimeError(f"Unsupported zip method {entry['method']}")
    dst.parent.mkdir(parents=True, exist_ok=True)
    with Image.open(io.BytesIO(raw)) as im:
        w, h = im.size
    tmp = dst.with_suffix(".tmp" + dst.suffix)
    tmp.write_bytes(raw)
    tmp.replace(dst)
    return w, h


def build_sentinel800(seed: int = 42, workers: int = 12) -> List[Dict[str, Any]]:
    t0 = time.time()
    rng = random.Random(seed)
    records: List[Dict[str, Any]] = []
    idx = 0

    for ds_name, off_key, url, gt_fake, sample_n in SENTINEL_SPEC:
        print(f"[Sentinel-800] Reading remote CD: {off_key} ...", flush=True)
        entries = _read_remote_zip_cd(url)
        img_entries = []
        for e in entries:
            nm = e["name"]
            if nm.endswith("/"):
                continue
            ext = Path(nm).suffix.lower()
            if ext not in IMG_EXTS:
                continue
            low = nm.lower()
            if gt_fake:
                if "/forged/" not in low:
                    continue
            else:
                if "/gt/" in low or "/mask" in low:
                    continue
            img_entries.append(e)
        img_entries.sort(key=lambda x: x["name"])
        assert len(img_entries) >= sample_n, f"{off_key}: only {len(img_entries)} candidates < {sample_n}"
        chosen = rng.sample(img_entries, sample_n)
        chosen.sort(key=lambda x: x["name"])

        tasks = []
        part_recs = []
        for e in chosen:
            fname = Path(e["name"]).name
            out_path = SENTINEL_832_ROOT / off_key / fname
            tasks.append((url, e, str(out_path)))
            part_recs.append(
                {
                    "idx": idx,
                    "dataset": ds_name,
                    "official_ds_key": off_key,
                    "gt_fake": gt_fake,
                    "native_path": str(out_path),
                    "img_832_path": str(out_path),
                    "source_zip_member": e["name"],
                    "source_note": "hf_official_832x_range_sample",
                    "stem": Path(fname).stem,
                    "file_ext": Path(fname).suffix.lower(),
                }
            )
            idx += 1

        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
            sizes = list(tqdm(ex.map(_fetch_zip_member, tasks), total=len(tasks), desc=f"Fetch {off_key}"))
        for rec, (w, h) in zip(part_recs, sizes):
            rec["orig_w"] = int(w)
            rec["orig_h"] = int(h)
            rec["pixel_area"] = int(w * h)
        records.extend(part_recs)

    assert len(records) == 800, f"Expected 800 Sentinel samples, got {len(records)}"
    (STEP0_ROOT / "sentinel800_manifest.json").write_text(
        json.dumps(records, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(
        f"[DONE] Sentinel-800 ready ({len(records)} samples) in {time.time()-t0:.1f}s -> "
        f"{STEP0_ROOT / 'sentinel800_manifest.json'}"
    )
    return records


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--verify-only", action="store_true")
    ap.add_argument("--build-sentinel", action="store_true")
    ap.add_argument("--sentinel-only", action="store_true")
    ap.add_argument("--workers", type=int, default=16)
    args = ap.parse_args()

    if not args.sentinel_only:
        build_classic7(verify_only=args.verify_only, workers=args.workers)
    if args.build_sentinel or args.sentinel_only:
        build_sentinel800(seed=42, workers=12)


if __name__ == "__main__":
    main()

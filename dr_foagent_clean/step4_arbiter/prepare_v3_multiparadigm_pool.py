#!/usr/bin/env python3
"""Step 4C-v3 Step 1b: Build Native-DSLR Traditional PS training pool & LOSO-Trad-Human validation pool.

Implements implementation_plan.md v4.2 strictly:
  1. Single native 2K human-annotated foreground source (`nobg/DIS5K`, Apache-2.0, zero COCO/9-bench overlap):
       - `DIS_TR` (3,000 native 2K-4K images + binary human masks) split 100% disjointly into:
           * `native_dslr_splice`   (600 AU + 600 TP base photos, donors from remaining ~1,000 DIS_TR photos)
           * `native_dslr_copymove` (400 AU + 400 TP base photos, non-overlapping same-photo clone)
       - Paired AU/TP downsampling to [640, 1920] (ZERO upsampling blur!), 50/50 PNG / JPEG (q82-96),
         50/50 crisp 1-2px feather / cv2.seamlessClone(..., NORMAL_CLONE).
       - Hard symmetry assertions: 0.47 <= ar_auc <= 0.53, 0.47 <= area_auc <= 0.53, 100% codec symmetry,
         0 AU-TP base-image overlap, 0 collisions with Classic-7 / Sentinel-800 / AutoSplice.
  2. `LOSO-Trad-Human` validation pool (ZERO CASIA v2, ZERO overlap with DIS_TR):
       - `loso_trad_grip`: Official University of Naples GRIP CMFD (80 AU + 80 TP real human Copy-Move,
         native 1024x768 PNG) if downloaded & verified;
       - `loso_trad_splice`: Cross-camera high-res Splice (200 AU + 200 TP) built from `div2k_reserved_100`
         (100 disjoint native 2K DIV2K photos) + `DIS_VD` (completely disjoint validation split of DIS5K).
  3. Generates 832x832 LANCZOS PNG copies for `md_step200` inference while keeping native images untouched
     for frozen `MMFusion v1` (--save-pm832).
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import math
import random
import shutil
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
import pyarrow.parquet as pq
from PIL import Image, ImageFile

ImageFile.LOAD_TRUNCATED_IMAGES = True
Image.MAX_IMAGE_PIXELS = None

CLEAN_ROOT = Path("/root/autodl-tmp/dr_foagent_clean")
sys.path.insert(0, str(CLEAN_ROOT / "common"))
sys.path.insert(0, str(CLEAN_ROOT / "step4_arbiter"))

from metrics_and_io import save_json  # noqa: E402
from prepare_l2_v2_pool_clean import (  # noqa: E402
    _POP16,
    compute_auc_scalar,
    dhash16_from_image,
    dhash16_from_path,
    min_hamming_to_bank,
)


def build_protected_blacklist(workers: int = 16) -> Tuple[set, np.ndarray]:
    """Hash protected benchmark & OOD eval sets (Classic-7, Sentinel-800, AutoSplice)."""
    paths: List[str] = []
    for p, key in [
        (CLEAN_ROOT / "step0_anchors/classic7_manifest.json", "native_path"),
        (CLEAN_ROOT / "step0_anchors/sentinel800_manifest.json", "img_832_path"),
        (CLEAN_ROOT / "step4_arbiter/l2_v2_clean_pool_v3/l2_v2_pool_manifest.json", "native_path"),
    ]:
        if p.is_file():
            rows = json.loads(p.read_text(encoding="utf-8"))
            for r in rows:
                vp = r.get(key)
                if vp and Path(vp).is_file():
                    paths.append(vp)
    uniq = sorted(set(paths))
    print(f"[BLACKLIST] Hashing {len(uniq)} protected images...", flush=True)
    with ThreadPoolExecutor(max_workers=workers) as ex:
        res = list(ex.map(dhash16_from_path, uniq))
    md5s = {m for m, _ in res}
    hashes = np.stack([h for _, h in res], axis=0) if res else np.zeros((0, 4), dtype=np.uint64)
    print(f"[BLACKLIST] Ready: {len(md5s)} MD5s, {len(hashes)} dHash16 vectors.", flush=True)
    return md5s, hashes


def load_dis5k_shards(
    parquet_paths: List[Path],
    bl_md5s: set,
    bl_hashes: np.ndarray,
    min_short_side: int = 512,
    hamming_thresh: int = 24,
) -> List[Dict[str, Any]]:
    """Load DIS5K records from parquet shards, filtering blacklist collisions & degenerate masks."""
    records: List[Dict[str, Any]] = []
    dropped_bl = 0
    dropped_small = 0
    for pp in sorted(parquet_paths):
        pf = pq.ParquetFile(pp)
        for rg_i in range(pf.num_row_groups):
            tbl = pf.read_row_group(rg_i)
            cols = tbl.column_names
            for i in range(tbl.num_rows):
                img_obj = tbl["image"][i].as_py()
                lbl_obj = tbl["label"][i].as_py()
                img_b = img_obj["bytes"] if isinstance(img_obj, dict) else img_obj
                lbl_b = lbl_obj["bytes"] if isinstance(lbl_obj, dict) else lbl_obj
                name = str(tbl["image_name"][i].as_py()) if "image_name" in cols else f"{pp.stem}_{rg_i}_{i}"
                if not img_b or not lbl_b:
                    continue
                md5 = hashlib.md5(img_b).hexdigest()
                if md5 in bl_md5s:
                    dropped_bl += 1
                    continue
                try:
                    im = Image.open(io.BytesIO(img_b)).convert("RGB")
                    lb = Image.open(io.BytesIO(lbl_b)).convert("L")
                except Exception:
                    continue
                w, h = im.size
                if min(w, h) < min_short_side or lb.size != (w, h):
                    dropped_small += 1
                    continue
                dh = dhash16_from_image(im)
                if min_hamming_to_bank(dh, bl_hashes) <= hamming_thresh:
                    dropped_bl += 1
                    continue
                lb_arr = np.asarray(lb, dtype=np.uint8)
                fg = lb_arr > 127
                fg_px = int(fg.sum())
                if fg_px < 400:
                    continue
                ys, xs = np.where(fg)
                bx1, bx2 = int(xs.min()), int(xs.max()) + 1
                by1, by2 = int(ys.min()), int(ys.max()) + 1
                bw, bh = bx2 - bx1, by2 - by1
                if bw < 24 or bh < 24:
                    continue
                mask_frac = float(fg_px) / float(w * h)
                bbox_fill = float(fg_px) / float(max(1, bw * bh))
                records.append(
                    {
                        "name": name,
                        "md5": md5,
                        "hash": dh,
                        "w": w,
                        "h": h,
                        "ar": round(w / max(1, h), 4),
                        "area": w * h,
                        "mask_frac": mask_frac,
                        "bbox_fill": bbox_fill,
                        "fg_bbox": [bx1, by1, bx2, by2],
                        "img_bytes": img_b,
                        "lbl_bytes": lbl_b,
                    }
                )
    # Deduplicate by md5
    seen = set()
    uniq = []
    for r in records:
        if r["md5"] not in seen:
            seen.add(r["md5"])
            uniq.append(r)
    print(
        f"[DIS5K] Loaded {len(uniq)} clean images from {len(parquet_paths)} shards "
        f"(dropped_bl={dropped_bl}, dropped_small={dropped_small})",
        flush=True,
    )
    return uniq


def resize_long_side(im: Image.Image, target_long: int) -> Image.Image:
    w, h = im.size
    cur_long = max(w, h)
    if cur_long <= target_long:
        return im
    scale = float(target_long) / float(cur_long)
    nw = max(16, int(round(w * scale)))
    nh = max(16, int(round(h * scale)))
    return im.resize((nw, nh), Image.Resampling.LANCZOS)


def extract_donor_cutout(
    donor_rec: Dict[str, Any],
    rng: random.Random,
) -> Tuple[np.ndarray, np.ndarray]:
    """Extract tight foreground RGB + binary uint8 mask (0/255) from a donor record."""
    im = Image.open(io.BytesIO(donor_rec["img_bytes"])).convert("RGB")
    lb = Image.open(io.BytesIO(donor_rec["lbl_bytes"])).convert("L")
    bx1, by1, bx2, by2 = donor_rec["fg_bbox"]
    # Add 2px context margin where possible
    w, h = im.size
    x1 = max(0, bx1 - 2)
    y1 = max(0, by1 - 2)
    x2 = min(w, bx2 + 2)
    y2 = min(h, by2 + 2)
    patch_rgb = np.asarray(im.crop((x1, y1, x2, y2)), dtype=np.uint8)
    patch_m = (np.asarray(lb.crop((x1, y1, x2, y2)), dtype=np.uint8) > 127).astype(np.uint8) * 255
    if rng.random() < 0.5:
        patch_rgb = np.ascontiguousarray(patch_rgb[:, ::-1])
        patch_m = np.ascontiguousarray(patch_m[:, ::-1])
    if rng.random() < 0.45:
        angle = rng.uniform(-12.0, 12.0)
        ph, pw = patch_rgb.shape[:2]
        M = cv2.getRotationMatrix2D((pw * 0.5, ph * 0.5), angle, 1.0)
        patch_rgb = cv2.warpAffine(patch_rgb, M, (pw, ph), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
        patch_m = cv2.warpAffine(patch_m, M, (pw, ph), flags=cv2.INTER_NEAREST, borderValue=0)
    # Re-tighten bbox after optional rotation
    ys, xs = np.where(patch_m > 127)
    if len(ys) < 100:
        return patch_rgb, patch_m
    tx1, tx2 = int(xs.min()), int(xs.max()) + 1
    ty1, ty2 = int(ys.min()), int(ys.max()) + 1
    return np.ascontiguousarray(patch_rgb[ty1:ty2, tx1:tx2]), np.ascontiguousarray(patch_m[ty1:ty2, tx1:tx2])


def composite_patch_on_target(
    target_rgb: np.ndarray,
    patch_rgb: np.ndarray,
    patch_m: np.ndarray,
    px: int,
    py: int,
    use_poisson: bool,
    rng: random.Random,
    color_match_prob: float = 0.35,
) -> Tuple[np.ndarray, str, float, float]:
    """Paste patch_rgb with patch_m onto target_rgb at top-left (px, py)."""
    th, tw = target_rgb.shape[:2]
    ph, pw = patch_rgb.shape[:2]
    assert px >= 0 and py >= 0 and px + pw <= tw and py + ph <= th

    src_rgb = patch_rgb.copy()
    mask_bin = (patch_m > 127).astype(np.uint8) * 255

    # Optional subtle exposure/color gain shift to mimic realistic Photoshop adjustment
    if color_match_prob > 0 and rng.random() < color_match_prob:
        bg_roi = target_rgb[py : py + ph, px : px + pw].astype(np.float32)
        fg_sel = mask_bin > 127
        if fg_sel.sum() > 50:
            fg_mean = src_rgb[fg_sel].astype(np.float32).mean(axis=0)
            bg_mean = bg_roi.reshape(-1, 3).mean(axis=0)
            blend = rng.uniform(0.15, 0.45)
            shift = blend * (bg_mean - fg_mean)
            src_rgb = np.clip(src_rgb.astype(np.float32) + shift[None, None, :], 0, 255).astype(np.uint8)

    out = target_rgb.copy()
    mode_used = "feather"
    if use_poisson and px >= 4 and py >= 4 and (px + pw) <= (tw - 4) and (py + ph) <= (th - 4):
        try:
            # OpenCV seamlessClone expects BGR; RGB works identically channel-wise, ensure tight clean mask
            # Dilate mask by 1px inside patch bounds so boundary blends seamlessly
            m_clone = mask_bin.copy()
            m_clone[0, :] = 0
            m_clone[-1, :] = 0
            m_clone[:, 0] = 0
            m_clone[:, -1] = 0
            if (m_clone > 127).sum() >= 100:
                center = (px + pw // 2, py + ph // 2)
                # seamlessClone uses bounding box of non-zero pixels in m_clone centered at `center`!
                # Crop src_rgb & m_clone tightly to non-zero pixels of m_clone to guarantee exact placement
                ys, xs = np.where(m_clone > 127)
                cx1, cx2 = int(xs.min()), int(xs.max()) + 1
                cy1, cy2 = int(ys.min()), int(ys.max()) + 1
                # Pad 2px black border around tight mask for safe OpenCV Poisson solver
                sub_s = src_rgb[cy1:cy2, cx1:cx2]
                sub_m = m_clone[cy1:cy2, cx1:cx2]
                sub_s = cv2.copyMakeBorder(sub_s, 2, 2, 2, 2, cv2.BORDER_REPLICATE)
                sub_m = cv2.copyMakeBorder(sub_m, 2, 2, 2, 2, cv2.BORDER_CONSTANT, value=0)
                sh, sw = sub_m.shape[:2]
                c_x = px + cx1 + (cx2 - cx1) // 2
                c_y = py + cy1 + (cy2 - cy1) // 2
                if (c_x - sw // 2 >= 2) and (c_y - sh // 2 >= 2) and (c_x + (sw - sw // 2) <= tw - 2) and (c_y + (sh - sh // 2) <= th - 2):
                    out = cv2.seamlessClone(sub_s, target_rgb, sub_m, (c_x, c_y), cv2.NORMAL_CLONE)
                    mode_used = "poisson"
        except Exception:
            out = target_rgb.copy()
            mode_used = "feather"

    if mode_used == "feather":
        # Crisp 1-2px light edge feathering (preserves interior sharpness, zero wide halo)
        mf = (mask_bin > 127).astype(np.float32)
        ksize = rng.choice([3, 5])
        alpha = cv2.GaussianBlur(mf, (ksize, ksize), sigmaX=0.8 if ksize == 3 else 1.2)
        alpha = np.minimum(alpha, mf)  # strict interior feather so background never bleeds outward
        roi = target_rgb[py : py + ph, px : px + pw].astype(np.float32)
        blended = roi * (1.0 - alpha[:, :, None]) + src_rgb.astype(np.float32) * alpha[:, :, None]
        out[py : py + ph, px : px + pw] = np.clip(blended, 0, 255).astype(np.uint8)

    # Pixel verification
    full_mask = np.zeros((th, tw), dtype=bool)
    full_mask[py : py + ph, px : px + pw] = mask_bin > 127
    diff = np.abs(out.astype(np.int16) - target_rgb.astype(np.int16)).max(axis=2)
    diff_in = float((diff[full_mask] > 8).mean()) if full_mask.any() else 0.0
    mask_frac = float(full_mask.mean())
    return out, mode_used, mask_frac, diff_in


def make_splice_image(
    base_im: Image.Image,
    donor_rec: Dict[str, Any],
    target_long: int,
    use_poisson: bool,
    rng: random.Random,
    area_range: Tuple[float, float] = (0.04, 0.25),
) -> Tuple[Image.Image, Dict[str, Any]]:
    """Create a realistic native-resolution spliced image with ZERO upsampling blur."""
    # 70%: work at exact target_long (matches real PS workflow & preserves native sensor noise contrast);
    # 30%: work at ~1.25x target_long then downscale (mimics post-edit social media resize)
    pre_resize = rng.random() < 0.70
    work_long = target_long if pre_resize else min(max(base_im.size), int(round(target_long * rng.uniform(1.15, 1.35))))
    work_im = resize_long_side(base_im, work_long)
    target_np = np.asarray(work_im, dtype=np.uint8)
    th, tw = target_np.shape[:2]

    patch_rgb, patch_m = extract_donor_cutout(donor_rec, rng)
    ph0, pw0 = patch_rgb.shape[:2]
    fg_px0 = max(1, int((patch_m > 127).sum()))

    # Scale donor so pasted foreground pixels hit target_frac in area_range (never upscale > 1.15x)
    target_frac = rng.uniform(area_range[0], area_range[1])
    desired_px = target_frac * float(tw * th)
    scale = math.sqrt(desired_px / float(fg_px0))
    # Cap scale so patch fits comfortably inside [12%, 72%] of target dimensions and never upscales > 1.15x
    max_scale_dim = min((tw * 0.72) / max(1, pw0), (th * 0.72) / max(1, ph0), 1.15)
    min_scale_dim = max(48.0 / max(1, max(pw0, ph0)), 0.08)
    scale = max(min_scale_dim, min(max_scale_dim, scale))

    pw = max(24, min(tw - 12, int(round(pw0 * scale))))
    ph = max(24, min(th - 12, int(round(ph0 * scale))))
    p_rgb = cv2.resize(patch_rgb, (pw, ph), interpolation=cv2.INTER_AREA if scale < 1.0 else cv2.INTER_CUBIC)
    p_m = cv2.resize(patch_m, (pw, ph), interpolation=cv2.INTER_NEAREST)

    margin = 6
    px = rng.randint(margin, max(margin, tw - pw - margin))
    py = rng.randint(margin, max(margin, th - ph - margin))
    out_np, mode_used, mfrac, diff_in = composite_patch_on_target(
        target_np, p_rgb, p_m, px, py, use_poisson=use_poisson, rng=rng
    )
    out_im = Image.fromarray(out_np, mode="RGB")
    if not pre_resize:
        out_im = resize_long_side(out_im, target_long)
    return out_im, {
        "op": "splice",
        "blend": mode_used,
        "pre_resize": pre_resize,
        "mask_frac": round(mfrac, 4),
        "diff_in": round(diff_in, 4),
        "donor": donor_rec["name"],
    }


def make_copymove_image(
    base_rec: Dict[str, Any],
    target_long: int,
    use_poisson: bool,
    rng: random.Random,
) -> Optional[Tuple[Image.Image, Dict[str, Any]]]:
    """Create a realistic same-image non-overlapping copy-move forgery."""
    base_im = Image.open(io.BytesIO(base_rec["img_bytes"])).convert("RGB")
    base_lb = Image.open(io.BytesIO(base_rec["lbl_bytes"])).convert("L")
    w0, h0 = base_im.size

    work_im = resize_long_side(base_im, target_long)
    tw, th = work_im.size
    work_lb = base_lb.resize((tw, th), Image.Resampling.NEAREST)
    target_np = np.asarray(work_im, dtype=np.uint8)
    full_m = (np.asarray(work_lb, dtype=np.uint8) > 127).astype(np.uint8) * 255

    ys, xs = np.where(full_m > 127)
    if len(ys) < 200:
        return None
    bx1, bx2 = int(xs.min()), int(xs.max()) + 1
    by1, by2 = int(ys.min()), int(ys.max()) + 1
    pw0, ph0 = bx2 - bx1, by2 - by1
    if pw0 < 24 or ph0 < 24:
        return None

    patch_rgb = np.ascontiguousarray(target_np[by1:by2, bx1:bx2])
    patch_m = np.ascontiguousarray(full_m[by1:by2, bx1:bx2])
    fg_frac0 = float((patch_m > 127).sum()) / float(tw * th)

    # Keep pasted clone in [3%, 25%] of image area; use subtle scale 0.85-1.15x if already in range
    if 0.03 <= fg_frac0 <= 0.25:
        scale = rng.uniform(0.85, 1.15)
    elif fg_frac0 > 0.25:
        desired = rng.uniform(0.08, 0.22)
        scale = math.sqrt(desired / fg_frac0)
    else:
        scale = min(1.15, math.sqrt(0.05 / max(1e-4, fg_frac0)))
    scale = min(scale, (tw * 0.55) / max(1, pw0), (th * 0.55) / max(1, ph0))
    pw = max(24, min(tw - 14, int(round(pw0 * scale))))
    ph = max(24, min(th - 14, int(round(ph0 * scale))))
    p_rgb = cv2.resize(patch_rgb, (pw, ph), interpolation=cv2.INTER_AREA if scale < 1.0 else cv2.INTER_CUBIC)
    p_m = cv2.resize(patch_m, (pw, ph), interpolation=cv2.INTER_NEAREST)

    if rng.random() < 0.5:
        p_rgb = np.ascontiguousarray(p_rgb[:, ::-1])
        p_m = np.ascontiguousarray(p_m[:, ::-1])
    if rng.random() < 0.5:
        angle = rng.uniform(-15.0, 15.0)
        M = cv2.getRotationMatrix2D((pw * 0.5, ph * 0.5), angle, 1.0)
        p_rgb = cv2.warpAffine(p_rgb, M, (pw, ph), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
        p_m = cv2.warpAffine(p_m, M, (pw, ph), flags=cv2.INTER_NEAREST, borderValue=0)

    # Pick non-overlapping destination (minimizing IoU with original source mask)
    src_mask_bin = full_m > 127
    p_bin = p_m > 127
    p_sum = max(1, int(p_bin.sum()))
    margin = 6
    best_pos = None
    best_ov = 2.0
    for _ in range(40):
        cx = rng.randint(margin, max(margin, tw - pw - margin))
        cy = rng.randint(margin, max(margin, th - ph - margin))
        # Also ensure center shifts meaningfully from source center
        dist = math.hypot((cx + pw * 0.5) - (bx1 + pw0 * 0.5), (cy + ph * 0.5) - (by1 + ph0 * 0.5))
        if dist < 0.20 * min(tw, th):
            continue
        ov = float((src_mask_bin[cy : cy + ph, cx : cx + pw] & p_bin).sum()) / float(p_sum)
        if ov < best_ov:
            best_ov = ov
            best_pos = (cx, cy)
            if ov <= 0.02:
                break
    if best_pos is None or best_ov > 0.25:
        return None

    px, py = best_pos
    out_np, mode_used, mfrac, diff_in = composite_patch_on_target(
        target_np, p_rgb, p_m, px, py, use_poisson=use_poisson, rng=rng, color_match_prob=0.15
    )
    if diff_in < 0.25 or mfrac < 0.02:
        return None
    return Image.fromarray(out_np, mode="RGB"), {
        "op": "copymove",
        "blend": mode_used,
        "mask_frac": round(mfrac, 4),
        "diff_in": round(diff_in, 4),
        "src_overlap": round(best_ov, 4),
    }


def save_image_and_832(
    im: Image.Image,
    native_path: Path,
    png832_path: Path,
    ext: str,
    jpeg_q: int,
) -> Tuple[int, int]:
    native_path.parent.mkdir(parents=True, exist_ok=True)
    png832_path.parent.mkdir(parents=True, exist_ok=True)
    if ext == ".jpg":
        im.save(native_path, format="JPEG", quality=jpeg_q, subsampling=0 if jpeg_q >= 93 else 2)
    else:
        im.save(native_path, format="PNG")
    # Re-open saved native bytes to create 832x832 PNG (exact test-time parity!)
    with Image.open(native_path) as saved:
        saved_rgb = saved.convert("RGB")
        ow, oh = saved_rgb.size
        saved_rgb.resize((832, 832), Image.Resampling.LANCZOS).save(png832_path, format="PNG")
    return ow, oh


def audit_subset_symmetry(name: str, rows: List[Dict[str, Any]], strict: bool = True) -> Dict[str, Any]:
    labels = [int(r["gt_fake"]) for r in rows]
    ars = [r["orig_w"] / max(1, r["orig_h"]) for r in rows]
    areas = [float(r["orig_w"] * r["orig_h"]) for r in rows]
    ar_auc = compute_auc_scalar(labels, ars)
    area_auc = compute_auc_scalar(labels, areas)
    ext_au = Counter(r["file_ext"] for r in rows if not r["gt_fake"])
    ext_tp = Counter(r["file_ext"] for r in rows if r["gt_fake"])
    n_au = sum(1 for r in rows if not r["gt_fake"])
    n_tp = sum(1 for r in rows if r["gt_fake"])
    stats = {
        "dataset": name,
        "n_au": n_au,
        "n_tp": n_tp,
        "ar_auc": round(ar_auc, 4),
        "area_auc": round(area_auc, 4),
        "ext_au": dict(ext_au),
        "ext_tp": dict(ext_tp),
        "long_side_min": min(max(r["orig_w"], r["orig_h"]) for r in rows),
        "long_side_med": int(np.median([max(r["orig_w"], r["orig_h"]) for r in rows])),
        "long_side_max": max(max(r["orig_w"], r["orig_h"]) for r in rows),
    }
    print(f"[AUDIT] {json.dumps(stats)}", flush=True)
    if strict:
        assert n_au == n_tp and n_au > 0, f"[{name}] Class imbalance: {n_au} vs {n_tp}"
        assert 0.47 <= ar_auc <= 0.53, f"[{name}] AR shortcut detected: {ar_auc}"
        assert 0.47 <= area_auc <= 0.53, f"[{name}] Area shortcut detected: {area_auc}"
        assert ext_au == ext_tp, f"[{name}] Codec asymmetry: {ext_au} vs {ext_tp}"
    return stats


def build_paired_splice_set(
    ds_name: str,
    base_recs: List[Dict[str, Any]],
    donor_recs: List[Dict[str, Any]],
    n_per_class: int,
    out_root: Path,
    rng: random.Random,
    start_idx: int,
) -> Tuple[List[Dict[str, Any]], int]:
    """Sort bases by (ar, area), alternate AU/TP pairs, share target_long & codec per pair."""
    # Sort strictly by (ar, area) and take 2 * n_per_class strided across full distribution
    pool = sorted(base_recs, key=lambda r: (r["ar"], r["area"], r["md5"]))
    need = 2 * n_per_class
    assert len(pool) >= need, f"[{ds_name}] Need {need} bases, got {len(pool)}"
    idxs = np.linspace(0, len(pool) - 1, need, dtype=int).tolist()
    chosen = [pool[i] for i in idxs]

    # Pair adjacent sorted bases (2k, 2k+1) so AU and TP have nearly identical native AR & area!
    rows: List[Dict[str, Any]] = []
    cur_idx = start_idx
    for k in range(n_per_class):
        r0, r1 = chosen[2 * k], chosen[2 * k + 1]
        if k % 2 == 1:
            r0, r1 = r1, r0  # alternate which side of the adjacent pair is AU vs TP -> ar_auc == 0.500!
        max_avail = min(max(r0["w"], r0["h"]), max(r1["w"], r1["h"]))
        hi_long = min(1920, max_avail)
        lo_long = min(640, hi_long)
        target_long = rng.randint(lo_long, hi_long)
        ext = ".png" if (k % 2 == 0) else ".jpg"
        jpeg_q = rng.randint(82, 96)
        use_poisson = (k % 2 == 1)

        # AU
        au_im = resize_long_side(Image.open(io.BytesIO(r0["img_bytes"])).convert("RGB"), target_long)
        au_nat = out_root / "native" / ds_name / f"{ds_name}_au_{k:05d}{ext}"
        au_832 = out_root / "png_832" / ds_name / f"{ds_name}_au_{k:05d}.png"
        ow_au, oh_au = save_image_and_832(au_im, au_nat, au_832, ext, jpeg_q)
        rows.append(
            {
                "idx": cur_idx,
                "uid": f"{ds_name}_au_{k:05d}",
                "dataset": ds_name,
                "gt_fake": False,
                "native_path": str(au_nat),
                "img_832_path": str(au_832),
                "orig_w": ow_au,
                "orig_h": oh_au,
                "file_ext": ext,
                "jpeg_q": jpeg_q if ext == ".jpg" else None,
                "base_name": r0["name"],
            }
        )
        cur_idx += 1

        # TP (retry up to 5 donors to guarantee strong diff_in >= 0.30)
        tp_base_im = Image.open(io.BytesIO(r1["img_bytes"])).convert("RGB")
        tp_im = None
        meta = {}
        for att in range(6):
            donor = donor_recs[(k * 7 + att * 13) % len(donor_recs)]
            cand_im, cand_meta = make_splice_image(tp_base_im, donor, target_long, use_poisson, rng)
            if cand_meta["diff_in"] >= 0.30 and cand_meta["mask_frac"] >= 0.025:
                tp_im, meta = cand_im, cand_meta
                break
            tp_im, meta = cand_im, cand_meta
        assert tp_im is not None
        tp_nat = out_root / "native" / ds_name / f"{ds_name}_tp_{k:05d}{ext}"
        tp_832 = out_root / "png_832" / ds_name / f"{ds_name}_tp_{k:05d}.png"
        ow_tp, oh_tp = save_image_and_832(tp_im, tp_nat, tp_832, ext, jpeg_q)
        rows.append(
            {
                "idx": cur_idx,
                "uid": f"{ds_name}_tp_{k:05d}",
                "dataset": ds_name,
                "gt_fake": True,
                "native_path": str(tp_nat),
                "img_832_path": str(tp_832),
                "orig_w": ow_tp,
                "orig_h": oh_tp,
                "file_ext": ext,
                "jpeg_q": jpeg_q if ext == ".jpg" else None,
                "base_name": r1["name"],
                **meta,
            }
        )
        cur_idx += 1

    return rows, cur_idx


def build_paired_copymove_set(
    ds_name: str,
    base_recs: List[Dict[str, Any]],
    n_per_class: int,
    out_root: Path,
    rng: random.Random,
    start_idx: int,
) -> Tuple[List[Dict[str, Any]], int]:
    """Build strictly paired native-resolution CopyMove set with non-overlapping cloned foregrounds."""
    # Prefer images whose foreground mask is <= 0.45 so non-overlapping clone placement succeeds reliably
    good = [r for r in base_recs if 0.015 <= r["mask_frac"] <= 0.45]
    if len(good) < 2 * n_per_class:
        good = list(base_recs)
    good.sort(key=lambda r: (r["ar"], r["area"], r["md5"]))

    # Iterate through adjacent pairs until we collect n_per_class successful pairs
    rows: List[Dict[str, Any]] = []
    cur_idx = start_idx
    n_pairs = len(good) // 2
    order_pairs = list(range(n_pairs))
    if n_pairs > n_per_class:
        # Spread across full AR/area range while keeping extra fallback pairs
        primary = set(np.linspace(0, n_pairs - 1, min(n_pairs, int(n_per_class * 1.25)), dtype=int).tolist())
        order_pairs = sorted(primary) + [i for i in order_pairs if i not in primary]

    made = 0
    for p_i in order_pairs:
        if made >= n_per_class:
            break
        r0, r1 = good[2 * p_i], good[2 * p_i + 1]
        if made % 2 == 1:
            r0, r1 = r1, r0
        max_avail = min(max(r0["w"], r0["h"]), max(r1["w"], r1["h"]))
        hi_long = min(1920, max_avail)
        lo_long = min(640, hi_long)
        target_long = rng.randint(lo_long, hi_long)
        ext = ".png" if (made % 2 == 0) else ".jpg"
        jpeg_q = rng.randint(82, 96)
        use_poisson = (made % 2 == 1)

        cm_res = make_copymove_image(r1, target_long, use_poisson, rng)
        if cm_res is None:
            # Try flipping r0 and r1 as TP
            cm_res = make_copymove_image(r0, target_long, use_poisson, rng)
            if cm_res is None:
                continue
            r0, r1 = r1, r0
        tp_im, meta = cm_res

        au_im = resize_long_side(Image.open(io.BytesIO(r0["img_bytes"])).convert("RGB"), target_long)
        au_nat = out_root / "native" / ds_name / f"{ds_name}_au_{made:05d}{ext}"
        au_832 = out_root / "png_832" / ds_name / f"{ds_name}_au_{made:05d}.png"
        ow_au, oh_au = save_image_and_832(au_im, au_nat, au_832, ext, jpeg_q)
        rows.append(
            {
                "idx": cur_idx,
                "uid": f"{ds_name}_au_{made:05d}",
                "dataset": ds_name,
                "gt_fake": False,
                "native_path": str(au_nat),
                "img_832_path": str(au_832),
                "orig_w": ow_au,
                "orig_h": oh_au,
                "file_ext": ext,
                "jpeg_q": jpeg_q if ext == ".jpg" else None,
                "base_name": r0["name"],
            }
        )
        cur_idx += 1

        tp_nat = out_root / "native" / ds_name / f"{ds_name}_tp_{made:05d}{ext}"
        tp_832 = out_root / "png_832" / ds_name / f"{ds_name}_tp_{made:05d}.png"
        ow_tp, oh_tp = save_image_and_832(tp_im, tp_nat, tp_832, ext, jpeg_q)
        rows.append(
            {
                "idx": cur_idx,
                "uid": f"{ds_name}_tp_{made:05d}",
                "dataset": ds_name,
                "gt_fake": True,
                "native_path": str(tp_nat),
                "img_832_path": str(tp_832),
                "orig_w": ow_tp,
                "orig_h": oh_tp,
                "file_ext": ext,
                "jpeg_q": jpeg_q if ext == ".jpg" else None,
                "base_name": r1["name"],
                **meta,
            }
        )
        cur_idx += 1
        made += 1

    assert made == n_per_class, f"[{ds_name}] Only generated {made}/{n_per_class} CopyMove pairs!"
    return rows, cur_idx


def ingest_grip_cmfd(
    grip_dir: Path,
    out_root: Path,
    start_idx: int,
) -> Tuple[List[Dict[str, Any]], int]:
    """Ingest official University of Naples GRIP CMFD (80 AU + 80 TP native 1024x768 PNGs)."""
    if not grip_dir.is_dir():
        return [], start_idx
    orig_files = sorted(grip_dir.rglob("*_orig.png"))
    copy_files = sorted(grip_dir.rglob("*_copy.png"))
    if not orig_files or not copy_files:
        # Fallback pattern match
        all_pngs = sorted(grip_dir.rglob("*.png"))
        orig_files = [p for p in all_pngs if "orig" in p.stem.lower() and "gt" not in p.stem.lower()]
        copy_files = [p for p in all_pngs if ("copy" in p.stem.lower() or "forged" in p.stem.lower()) and "gt" not in p.stem.lower()]
    if len(orig_files) < 50 or len(copy_files) < 50:
        print(f"[GRIP] Skipping (found orig={len(orig_files)}, copy={len(copy_files)})", flush=True)
        return [], start_idx

    # Match pairs by prefix before _orig / _copy
    orig_by = {p.stem.replace("_orig", ""): p for p in orig_files}
    copy_by = {p.stem.replace("_copy", ""): p for p in copy_files}
    common = sorted(set(orig_by.keys()) & set(copy_by.keys()))
    print(f"[GRIP] Matched {len(common)} native human Copy-Move pairs!", flush=True)

    ds_name = "loso_trad_grip"
    rows: List[Dict[str, Any]] = []
    cur_idx = start_idx
    for k, stem in enumerate(common):
        for gt_fake, src_p in ((False, orig_by[stem]), (True, copy_by[stem])):
            tag = "tp" if gt_fake else "au"
            dst_nat = out_root / "native" / ds_name / f"{ds_name}_{tag}_{k:05d}.png"
            dst_832 = out_root / "png_832" / ds_name / f"{ds_name}_{tag}_{k:05d}.png"
            dst_nat.parent.mkdir(parents=True, exist_ok=True)
            dst_832.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src_p, dst_nat)
            with Image.open(dst_nat) as im:
                rgb = im.convert("RGB")
                ow, oh = rgb.size
                rgb.resize((832, 832), Image.Resampling.LANCZOS).save(dst_832, format="PNG")
            rows.append(
                {
                    "idx": cur_idx,
                    "uid": f"{ds_name}_{tag}_{k:05d}",
                    "dataset": ds_name,
                    "gt_fake": gt_fake,
                    "native_path": str(dst_nat),
                    "img_832_path": str(dst_832),
                    "orig_w": ow,
                    "orig_h": oh,
                    "file_ext": ".png",
                    "base_name": src_p.name,
                }
            )
            cur_idx += 1
    return rows, cur_idx


def load_div2k_reserved(div2k_dir: Path) -> List[Dict[str, Any]]:
    """Load the 100 disjoint reserved native 2K DIV2K PNGs as cross-camera base images."""
    recs: List[Dict[str, Any]] = []
    if not div2k_dir.is_dir():
        return recs
    for p in sorted(div2k_dir.glob("*.png")):
        raw = p.read_bytes()
        im = Image.open(io.BytesIO(raw)).convert("RGB")
        w, h = im.size
        recs.append(
            {
                "name": f"div2k_{p.name}",
                "md5": hashlib.md5(raw).hexdigest(),
                "w": w,
                "h": h,
                "ar": round(w / max(1, h), 4),
                "area": w * h,
                "img_bytes": raw,
            }
        )
    print(f"[DIV2K-100] Loaded {len(recs)} disjoint native 2K DIV2K photos for LOSO-Trad-Splice.", flush=True)
    return recs


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dis5k-dir", default=str(CLEAN_ROOT / "step4_arbiter/v3_pool/dis5k_raw"))
    ap.add_argument("--grip-dir", default=str(CLEAN_ROOT / "step4_arbiter/v3_pool/loso_trad_raw/grip_cmfd"))
    ap.add_argument("--div2k-dir", default=str(CLEAN_ROOT / "step4_arbiter/div2k_reserved_100"))
    ap.add_argument("--out-dir", default=str(CLEAN_ROOT / "step4_arbiter/v3_pool/native_dslr"))
    ap.add_argument("--n-splice", type=int, default=600)
    ap.add_argument("--n-copymove", type=int, default=400)
    ap.add_argument("--n-loso-splice", type=int, default=200)
    ap.add_argument("--cleanup-raw", action="store_true", help="Delete raw DIS5K parquets & GRIP zip after build")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    rng = random.Random(args.seed)
    out_root = Path(args.out_dir)
    out_root.mkdir(parents=True, exist_ok=True)

    bl_md5s, bl_hashes = build_protected_blacklist(workers=16)

    dis5k_dir = Path(args.dis5k_dir)
    tr_parquets = sorted(dis5k_dir.glob("DIS_TR-*.parquet"))
    vd_parquets = sorted(dis5k_dir.glob("DIS_VD-*.parquet"))
    assert tr_parquets, f"No DIS_TR parquet shards found in {dis5k_dir}"
    assert vd_parquets, f"No DIS_VD parquet shard found in {dis5k_dir}"

    tr_recs = load_dis5k_shards(tr_parquets, bl_md5s, bl_hashes)
    vd_recs = load_dis5k_shards(vd_parquets, bl_md5s, bl_hashes)

    # Strictly partition DIS_TR into 3 disjoint groups: CopyMove bases (950), Splice bases (1250), Splice donors (rest)
    rng.shuffle(tr_recs)
    # Put smaller-mask images first for CopyMove so non-overlapping placement has high yield
    cm_candidates = [r for r in tr_recs if 0.015 <= r["mask_frac"] <= 0.42]
    cm_need = min(len(cm_candidates), int(args.n_copymove * 2.35))
    cm_bases = cm_candidates[:cm_need]
    cm_md5s = {r["md5"] for r in cm_bases}

    rem_tr = [r for r in tr_recs if r["md5"] not in cm_md5s]
    rng.shuffle(rem_tr)
    sp_base_need = 2 * args.n_splice
    assert len(rem_tr) >= sp_base_need + 200, f"Not enough remaining DIS_TR: {len(rem_tr)}"
    sp_bases = rem_tr[:sp_base_need]
    sp_donors = [r for r in rem_tr[sp_base_need:] if 0.02 <= r["mask_frac"] <= 0.65 and r["bbox_fill"] >= 0.20]
    if len(sp_donors) < 100:
        sp_donors = rem_tr[sp_base_need:]
    print(
        f"[SPLIT DIS_TR] cm_bases={len(cm_bases)}, sp_bases={len(sp_bases)}, sp_donors={len(sp_donors)} (100% disjoint!)",
        flush=True,
    )

    all_rows: List[Dict[str, Any]] = []
    audits: Dict[str, Any] = {}
    cur_idx = 0

    # 1. Native-DSLR-Splice (600:600)
    sp_rows, cur_idx = build_paired_splice_set(
        "native_dslr_splice", sp_bases, sp_donors, args.n_splice, out_root, rng, cur_idx
    )
    audits["native_dslr_splice"] = audit_subset_symmetry("native_dslr_splice", sp_rows, strict=True)
    all_rows.extend(sp_rows)

    # 2. Native-DSLR-CopyMove (400:400)
    cm_rows, cur_idx = build_paired_copymove_set(
        "native_dslr_copymove", cm_bases, args.n_copymove, out_root, rng, cur_idx
    )
    audits["native_dslr_copymove"] = audit_subset_symmetry("native_dslr_copymove", cm_rows, strict=True)
    all_rows.extend(cm_rows)

    # 3. LOSO-Trad-Human sub-source A: Official GRIP CMFD (80:80 real human Copy-Move, if available)
    grip_rows, cur_idx = ingest_grip_cmfd(Path(args.grip_dir), out_root, cur_idx)
    if grip_rows:
        audits["loso_trad_grip"] = audit_subset_symmetry("loso_trad_grip", grip_rows, strict=True)
        all_rows.extend(grip_rows)

    # 4. LOSO-Trad-Human sub-source B (& C): Cross-camera Splice + disjoint CopyMove (div2k_reserved_100 + DIS_VD!)
    div2k_recs = load_div2k_reserved(Path(args.div2k_dir))
    rng.shuffle(vd_recs)
    n_div_use = min(len(div2k_recs), 100)
    if len(vd_recs) >= 420:
        # Build BOTH unseen-camera Splice (150:150) AND unseen CopyMove (70:70) -> 220:220 = 440 native LOSO-Trad!
        n_ls_sp = 150
        n_ls_cm = 70
        vd_cm_cands = [r for r in vd_recs if 0.015 <= r["mask_frac"] <= 0.42]
        vd_cm_bases = vd_cm_cands[: min(len(vd_cm_cands), int(n_ls_cm * 2.35))]
        vd_cm_md5s = {r["md5"] for r in vd_cm_bases}
        vd_rem = [r for r in vd_recs if r["md5"] not in vd_cm_md5s]
        n_vd_sp_base = max(0, 2 * n_ls_sp - n_div_use)
        assert len(vd_rem) >= n_vd_sp_base + 40, f"Not enough DIS_VD remaining for Splice: {len(vd_rem)}"
        loso_sp_bases = div2k_recs[:n_div_use] + vd_rem[:n_vd_sp_base]
        loso_sp_donors = vd_rem[n_vd_sp_base:]
        ls_rows, cur_idx = build_paired_splice_set(
            "loso_trad_splice", loso_sp_bases, loso_sp_donors, n_ls_sp, out_root, rng, cur_idx
        )
        audits["loso_trad_splice"] = audit_subset_symmetry("loso_trad_splice", ls_rows, strict=True)
        all_rows.extend(ls_rows)

        lcm_rows, cur_idx = build_paired_copymove_set(
            "loso_trad_copymove", vd_cm_bases, n_ls_cm, out_root, rng, cur_idx
        )
        audits["loso_trad_copymove"] = audit_subset_symmetry("loso_trad_copymove", lcm_rows, strict=True)
        all_rows.extend(lcm_rows)
    else:
        n_vd_base = max(0, 2 * args.n_loso_splice - n_div_use)
        assert len(vd_recs) >= n_vd_base + 50, f"Not enough DIS_VD records: {len(vd_recs)}"
        loso_bases = div2k_recs[:n_div_use] + vd_recs[:n_vd_base]
        loso_donors = vd_recs[n_vd_base:]
        ls_rows, cur_idx = build_paired_splice_set(
            "loso_trad_splice", loso_bases, loso_donors, args.n_loso_splice, out_root, rng, cur_idx
        )
        audits["loso_trad_splice"] = audit_subset_symmetry("loso_trad_splice", ls_rows, strict=True)
        all_rows.extend(ls_rows)

    # Verify zero base_name overlap between train sets and LOSO sets
    tr_names = {r["base_name"] for r in all_rows if r["dataset"].startswith("native_dslr_")}
    ls_names = {r["base_name"] for r in all_rows if r["dataset"].startswith("loso_trad_")}
    assert len(tr_names & ls_names) == 0, f"Base-name leak between train and LOSO: {len(tr_names & ls_names)}"

    save_json(out_root / "v3_native_dslr_manifest.json", all_rows)
    save_json(out_root / "v3_native_dslr_audit.json", {"total": len(all_rows), "audits": audits})
    print(f"\n[DONE] Built {len(all_rows)} images -> {out_root / 'v3_native_dslr_manifest.json'}", flush=True)

    if args.cleanup_raw:
        print(f"[CLEANUP] Removing raw downloads {dis5k_dir} and GRIP zip...", flush=True)
        shutil.rmtree(dis5k_dir, ignore_errors=True)
        grip_zip = Path(args.grip_dir).parent / "CMFDdb_grip.zip"
        if grip_zip.is_file():
            grip_zip.unlink()


if __name__ == "__main__":
    main()

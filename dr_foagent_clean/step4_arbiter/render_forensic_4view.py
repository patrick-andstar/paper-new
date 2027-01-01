#!/usr/bin/env python3
"""Forensic-Align 4-View renderer & 1-bit role-conditioned prompt builder for Agent-Arbiter v3 (4C-v3).

Shared 100% identically between training, LOSO validation, and end-to-end inference.

Views (locked 512/832/832/512 = 1,864 visual tokens; configurable global_size / local_size):
  - View 1 (Global RGB): Direct LANCZOS resize to (global_size, global_size), ZERO letterbox gray bars.
  - View 2 (Local 1:1 RGB): Strict square crop in native pixels around suspected region
      (expand_factor=1.7 leaving ~65% surrounding context ring, zero gray bars, safe reflect padding if needed),
      resized to (local_size, local_size).
  - View 3 (Local Pixel-Aligned Physical Contour Twin): Exact sub-pixel registered physical map cropped from
      the identical native square window as View 2 (reversing legacy pm832_lb letterbox margins cleanly),
      rendered as View 2 RGB + ultra-light tint (pm>=0.30, max_alpha=0.25) + 2px cyan contour (pm=0.50)
      + 1px yellow core contour (pm=0.75).
  - View 4 (Global Physical Heatmap): Direct resize of unletterboxed physical map to (global_size, global_size)
      over grayscale View 1 (max_alpha=0.45) + 2px cyan box marking exact View 2/3 crop window.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFile

ImageFile.LOAD_TRUNCATED_IMAGES = True
Image.MAX_IMAGE_PIXELS = None

CLEAN_ROOT = Path("/root/autodl-tmp/dr_foagent_clean")
sys.path.insert(0, str(CLEAN_ROOT / "common"))
sys.path.insert(0, str(CLEAN_ROOT / "step2_synergy_audit"))
sys.path.insert(0, str(CLEAN_ROOT / "step4_arbiter"))

V3_SYSTEM_PROMPT = (
    "You are a forensic image verification arbiter inspecting four aligned visual views to resolve a "
    "disagreement between a semantic RGB detector and a physical noise-residual detector. "
    "Focus strictly on pixel-level manipulation seams, noise consistency, and alignment between "
    "physical contour lines and object boundaries."
)


def build_v3_role_prompt(rgb_pred: bool) -> str:
    """1-bit conflict-role prompt with ZERO upstream scalar, file extension, or resolution leakage."""
    base = (
        "View 1: global image.\n"
        "View 2: high-resolution local crop around the suspected region.\n"
        "View 3: pixel-aligned local physical anomaly contours (cyan=0.50, yellow=0.75) overlaid on View 2.\n"
        "View 4: global physical heatmap with the cropped region outlined in cyan.\n\n"
    )
    if rgb_pred:
        role = (
            "Conflict role: the semantic RGB branch flags this region as forged while the physical branch "
            "predicts authentic. Verify whether true semantic, geometric, lighting, or pixel-level tampering "
            "exists inside the suspected region compared to its surrounding background.\n\n"
        )
    else:
        role = (
            "Conflict role: the physical noise-residual branch flags this region as forged while the semantic "
            "RGB branch predicts authentic. Verify whether the cyan/yellow physical contours in View 3 tightly "
            "align with a true manipulated object boundary or seam, rather than benign natural texture "
            "(foliage, text, brick, fabric, sharp edges) or uniform camera noise.\n\n"
        )
    return base + role + "Answer strictly <answer>real</answer> or <answer>fake</answer>."


def letterbox_params_832(w: int, h: int, target: int = 832) -> Tuple[float, int, int, int, int]:
    scale = min(target / float(w), target / float(h))
    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))
    pad_x = (target - new_w) // 2
    pad_y = (target - new_h) // 2
    return scale, new_w, new_h, pad_x, pad_y


def unletterbox_pm832(pm832_lb_path: str, orig_w: int, orig_h: int) -> np.ndarray:
    """Reverse exact 832x832 letterbox padding from pm832_lb PNG -> float32 [0, 1] active region."""
    pm_u8 = cv2.imread(pm832_lb_path, cv2.IMREAD_GRAYSCALE)
    if pm_u8 is None:
        raise FileNotFoundError(f"Missing pm832_lb PNG: {pm832_lb_path}")
    target = pm_u8.shape[0]
    assert pm_u8.shape[0] == pm_u8.shape[1], f"Expected square pm832_lb, got {pm_u8.shape}"
    _, new_w, new_h, pad_x, pad_y = letterbox_params_832(orig_w, orig_h, target=target)
    y2 = min(target, pad_y + new_h)
    x2 = min(target, pad_x + new_w)
    pm_valid = pm_u8[pad_y:y2, pad_x:x2].astype(np.float32) / 255.0
    if pm_valid.size == 0:
        raise ValueError(f"Empty unletterboxed pm for ({orig_w},{orig_h}) from {pm832_lb_path}")
    return pm_valid


def compute_square_crop_window(
    raw_box_xyxy: Sequence[float],
    orig_w: int,
    orig_h: int,
    expand_factor: float = 1.7,
    local_size: int = 832,
    max_upscale: float = 2.5,
    scale_jitter: float = 1.0,
) -> List[int]:
    """Return strict square crop window [x1, y1, x2, y2] in native pixel coordinates.

    Guarantees:
      - Exact 1:1 square aspect ratio (x2 - x1 == y2 - y1 == S)
      - Keeps 100% real native pixels with ZERO padding whenever S <= min(orig_w, orig_h)
      - Never clips a large wide/tall target when max(bw, bh) > min(orig_w, orig_h) (uses reflect padding only then)
      - Zero letterbox gray bars under all aspect ratios.
    """
    bx1, by1, bx2, by2 = [float(v) for v in raw_box_xyxy]
    bx1, bx2 = max(0.0, min(orig_w, min(bx1, bx2))), max(0.0, min(orig_w, max(bx1, bx2)))
    by1, by2 = max(0.0, min(orig_h, min(by1, by2))), max(0.0, min(orig_h, max(by1, by2)))
    bw = max(1.0, bx2 - bx1)
    bh = max(1.0, by2 - by1)
    cx = 0.5 * (bx1 + bx2)
    cy = 0.5 * (by1 + by2)

    min_dim = float(min(orig_w, orig_h))
    max_dim = float(max(orig_w, orig_h))
    min_side = max(192.0, float(math.ceil(local_size / max_upscale)))
    desired = max(max(bw, bh) * expand_factor * scale_jitter, min_side)

    if max(bw, bh) <= min_dim:
        # Clamp inside min(W, H) so we stay 100% inside authentic pixels with zero synthetic border seams
        S = int(round(min(desired, min_dim)))
        S = max(16, min(S, int(min_dim)))
        x1 = int(round(cx - 0.5 * S))
        y1 = int(round(cy - 0.5 * S))
        x1 = max(0, min(orig_w - S, x1))
        y1 = max(0, min(orig_h - S, y1))
        return [x1, y1, x1 + S, y1 + S]
    else:
        # Rare case where the target bbox spans wider than the image's short side: allow reflect pad on short axis
        S = int(round(min(desired, max_dim)))
        S = max(16, min(S, int(max_dim)))
        x1 = int(round(cx - 0.5 * S))
        y1 = int(round(cy - 0.5 * S))
        if S <= orig_w:
            x1 = max(0, min(orig_w - S, x1))
        else:
            x1 = (orig_w - S) // 2
        if S <= orig_h:
            y1 = max(0, min(orig_h - S, y1))
        else:
            y1 = (orig_h - S) // 2
        return [x1, y1, x1 + S, y1 + S]


def pick_largest_valid_rgb_box_native(
    pred_boxes: Optional[List[List[float]]],
    orig_w: int,
    orig_h: int,
) -> Optional[List[float]]:
    best_box = None
    best_area = 0.0
    for b in pred_boxes or []:
        if not isinstance(b, (list, tuple)) or len(b) != 4:
            continue
        x1, y1, x2, y2 = [float(v) for v in b]
        x1, x2 = max(0.0, min(1000.0, min(x1, x2))), max(0.0, min(1000.0, max(x1, x2)))
        y1, y2 = max(0.0, min(1000.0, min(y1, y2))), max(0.0, min(1000.0, max(y1, y2)))
        if x2 <= x1 or y2 <= y1:
            continue
        area = ((x2 - x1) * (y2 - y1)) / (1000.0 * 1000.0)
        if area >= 0.95:
            continue
        if area > best_area:
            best_area = area
            best_box = [
                x1 / 1000.0 * orig_w,
                y1 / 1000.0 * orig_h,
                x2 / 1000.0 * orig_w,
                y2 / 1000.0 * orig_h,
            ]
    return best_box


def compute_v3_crop_box(
    rgb_pred: bool,
    rgb_rec: Dict[str, Any],
    phys_rec: Dict[str, Any],
    orig_w: int,
    orig_h: int,
    patched_boxes: Optional[List[List[float]]] = None,
    local_size: int = 832,
    scale_jitter: float = 1.0,
) -> Tuple[List[int], str]:
    """Select strict square native crop box for 4C-v3.

    Priority when rgb_pred=True:
      1. Native md_step200 valid non-fullframe box
      2. CB-CBC conditional patched box (eliminates center70 blind spot!)
      3. Physical peak_roi fallback
      4. Centered 70% square fallback
    Priority when rgb_pred=False:
      1. Physical peak_roi_xyxy (m_max >= 0.20, peak_area < 0.85)
      2. Centered 70% square fallback
    """
    if rgb_pred:
        raw_box = pick_largest_valid_rgb_box_native(rgb_rec.get("pred_boxes"), orig_w, orig_h)
        if raw_box is not None:
            return compute_square_crop_window(
                raw_box, orig_w, orig_h, expand_factor=1.7, local_size=local_size, scale_jitter=scale_jitter
            ), "rgb_box"
        if patched_boxes:
            raw_box = pick_largest_valid_rgb_box_native(patched_boxes, orig_w, orig_h)
            if raw_box is not None:
                return compute_square_crop_window(
                    raw_box, orig_w, orig_h, expand_factor=1.7, local_size=local_size, scale_jitter=scale_jitter
                ), "rgb_box_patched"

    peak_roi = phys_rec.get("peak_roi_xyxy")
    peak_area = float(phys_rec.get("peak_roi_area_frac") or 0.0)
    m_max = float(phys_rec.get("m_max") or 0.0)
    if peak_roi is not None and m_max >= 0.20 and peak_area < 0.85:
        return compute_square_crop_window(
            peak_roi, orig_w, orig_h, expand_factor=1.75, local_size=local_size, scale_jitter=scale_jitter
        ), "phys_peak"

    # Centered 70% square fallback
    s_fb = int(round(0.70 * min(orig_w, orig_h)))
    s_fb = max(16, min(s_fb, min(orig_w, orig_h)))
    cx1 = (orig_w - s_fb) // 2
    cy1 = (orig_h - s_fb) // 2
    return [cx1, cy1, cx1 + s_fb, cy1 + s_fb], "center70"


def _safe_reflect_pad(arr: np.ndarray, top: int, bottom: int, left: int, right: int) -> np.ndarray:
    """Safely pad HxW or HxWxC array with BORDER_REFLECT_101 (never fails even if pad >= dim)."""
    out = arr
    t, b, l, r = top, bottom, left, right
    while t > 0 or b > 0 or l > 0 or r > 0:
        h, w = out.shape[:2]
        if h <= 1 or w <= 1:
            out = cv2.copyMakeBorder(out, t, b, l, r, cv2.BORDER_REPLICATE)
            break
        st = min(t, h - 1)
        sb = min(b, h - 1)
        sl = min(l, w - 1)
        sr = min(r, w - 1)
        out = cv2.copyMakeBorder(out, st, sb, sl, sr, cv2.BORDER_REFLECT_101)
        t -= st
        b -= sb
        l -= sl
        r -= sr
    return out


def crop_square_with_reflect(arr: np.ndarray, crop_xyxy: Sequence[int]) -> np.ndarray:
    """Crop [x1, y1, x2, y2] from HxW or HxWxC array using zero-gray reflect padding if out-of-bounds."""
    h, w = arr.shape[:2]
    x1, y1, x2, y2 = [int(v) for v in crop_xyxy]
    top = max(0, -y1)
    left = max(0, -x1)
    bottom = max(0, y2 - h)
    right = max(0, x2 - w)
    if top == 0 and bottom == 0 and left == 0 and right == 0:
        return arr[y1:y2, x1:x2]
    padded = _safe_reflect_pad(arr, top, bottom, left, right)
    return padded[y1 + top : y2 + top, x1 + left : x2 + left]


def render_forensic_4view(
    native_path: str,
    pm832_lb_path: str,
    crop_xyxy: Sequence[int],
    global_size: int = 512,
    local_size: int = 832,
) -> Tuple[Image.Image, Image.Image, Image.Image, Image.Image]:
    """Render (View1_GlobalRGB, View2_LocalRGB, View3_LocalContourTwin, View4_GlobalHeat).

    Zero letterbox gray bars across all four views. View 2 and View 3 share exact pixel registration.
    """
    with Image.open(native_path) as im:
        im_rgb = im.convert("RGB")
        orig_w, orig_h = im_rgb.size
        # View 1: Global RGB (direct resize, zero gray bars)
        view1 = im_rgb.resize((global_size, global_size), Image.Resampling.LANCZOS)
        rgb_np = np.asarray(im_rgb, dtype=np.uint8)

    # View 2: Strict 1:1 native square crop -> local_size x local_size
    x1, y1, x2, y2 = [int(v) for v in crop_xyxy]
    S = x2 - x1
    assert S == (y2 - y1) and S > 0, f"Expected strict square crop, got {crop_xyxy}"
    local_rgb_native = crop_square_with_reflect(rgb_np, crop_xyxy)
    view2_pil = Image.fromarray(local_rgb_native, mode="RGB").resize(
        (local_size, local_size), Image.Resampling.LANCZOS
    )
    view2_np = np.asarray(view2_pil, dtype=np.uint8)

    # Unletterbox physical heatmap -> exact sub-pixel affine crop into (local_size, local_size)
    pm_valid = unletterbox_pm832(pm832_lb_path, orig_w, orig_h)
    pm_h, pm_w = pm_valid.shape[:2]

    # Exact center-aligned inverse affine mapping from View 3 pixel (i, j) to pm_valid (u, v)
    ax = (float(S) / float(local_size)) * (float(pm_w) / float(orig_w))
    bx = (float(x1) + 0.5 * float(S) / float(local_size)) * (float(pm_w) / float(orig_w)) - 0.5
    ay = (float(S) / float(local_size)) * (float(pm_h) / float(orig_h))
    by = (float(y1) + 0.5 * float(S) / float(local_size)) * (float(pm_h) / float(orig_h)) - 0.5
    M_inv = np.array([[ax, 0.0, bx], [0.0, ay, by]], dtype=np.float32)

    border_mode = cv2.BORDER_REFLECT_101 if (pm_h > 1 and pm_w > 1) else cv2.BORDER_REPLICATE
    pm_local = cv2.warpAffine(
        pm_valid,
        M_inv,
        (local_size, local_size),
        flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
        borderMode=border_mode,
    )
    pm_local = np.clip(pm_local, 0.0, 1.0)

    # View 3: View 2 RGB + ultra-light tint (pm>=0.30, max_alpha=0.25) + sharp cyan(0.50) & yellow(0.75) contours
    t_loc = np.clip((pm_local - 0.30) / 0.70, 0.0, 1.0)
    alpha_loc = np.where(pm_local < 0.30, 0.0, t_loc * 0.25)[:, :, None]
    ov_r = np.full_like(pm_local, 255.0)
    ov_g = 140.0 * (1.0 - t_loc)
    ov_b = np.zeros_like(pm_local)
    ov_loc = np.stack([ov_r, ov_g, ov_b], axis=-1)
    v3_np = np.clip(view2_np.astype(np.float32) * (1.0 - alpha_loc) + ov_loc * alpha_loc, 0, 255).astype(np.uint8)

    # Draw 2px cyan contours at pm >= 0.50 and 1px yellow core contours at pm >= 0.75
    mask50 = (pm_local >= 0.50).astype(np.uint8)
    cnts50, _ = cv2.findContours(mask50, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
    if cnts50:
        cv2.drawContours(v3_np, cnts50, -1, (0, 255, 255), thickness=2, lineType=cv2.LINE_AA)

    mask75 = (pm_local >= 0.75).astype(np.uint8)
    cnts75, _ = cv2.findContours(mask75, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
    if cnts75:
        cv2.drawContours(v3_np, cnts75, -1, (255, 255, 0), thickness=1, lineType=cv2.LINE_AA)
    view3_pil = Image.fromarray(v3_np, mode="RGB")

    # View 4: Global physical heatmap (zero gray bars) over grayscale View 1 + 2px cyan crop box
    pm_glob = cv2.resize(pm_valid, (global_size, global_size), interpolation=cv2.INTER_LINEAR)
    t_glob = np.clip((pm_glob - 0.20) / 0.80, 0.0, 1.0)
    alpha_glob = np.where(pm_glob < 0.20, 0.0, t_glob * 0.45)[:, :, None]
    gray_v1 = np.asarray(view1.convert("L").convert("RGB"), dtype=np.float32)
    ov_gr = np.full_like(pm_glob, 255.0)
    ov_gg = 165.0 * (1.0 - t_glob)
    ov_gb = np.zeros_like(pm_glob)
    ov_glob = np.stack([ov_gr, ov_gg, ov_gb], axis=-1)
    v4_np = np.clip(gray_v1 * (1.0 - alpha_glob) + ov_glob * alpha_glob, 0, 255).astype(np.uint8)
    view4_pil = Image.fromarray(v4_np, mode="RGB")

    # Map clamped crop box into View 4 coordinates [0, global_size)
    cx1_c = max(0.0, min(float(orig_w), float(x1)))
    cy1_c = max(0.0, min(float(orig_h), float(y1)))
    cx2_c = max(0.0, min(float(orig_w), float(x2)))
    cy2_c = max(0.0, min(float(orig_h), float(y2)))
    gx1 = max(0, min(global_size - 1, int(round(cx1_c / float(orig_w) * global_size))))
    gy1 = max(0, min(global_size - 1, int(round(cy1_c / float(orig_h) * global_size))))
    gx2 = max(gx1 + 1, min(global_size - 1, int(round(cx2_c / float(orig_w) * global_size))))
    gy2 = max(gy1 + 1, min(global_size - 1, int(round(cy2_c / float(orig_h) * global_size))))
    draw4 = ImageDraw.Draw(view4_pil)
    draw4.rectangle([gx1, gy1, gx2, gy2], outline=(0, 255, 255), width=2)

    return view1, view2_pil, view3_pil, view4_pil


def verify_pixel_alignment(
    native_path: str,
    pm832_lb_path: str,
    crop_xyxy: Sequence[int],
    local_size: int = 832,
) -> Dict[str, float]:
    """Quantify exact registration between View 2 and View 3 by checking RGB-to-RGB warped identity."""
    with Image.open(native_path) as im:
        im_rgb = im.convert("RGB")
        orig_w, orig_h = im_rgb.size
        rgb_np = np.asarray(im_rgb, dtype=np.uint8)

    # Simulate exact letterbox->unletterbox pipeline on a synthetic coordinate ramp (x, y)
    _, new_w, new_h, pad_x, pad_y = letterbox_params_832(orig_w, orig_h, 832)
    gx_ref = np.linspace(0.0, float(orig_w - 1), orig_w, dtype=np.float32)[None, :].repeat(orig_h, axis=0)
    gy_ref = np.linspace(0.0, float(orig_h - 1), orig_h, dtype=np.float32)[:, None].repeat(orig_w, axis=1)

    # Exact native crop of coordinate ramps (ground truth View 2 coordinate grid)
    gx_crop = cv2.resize(
        crop_square_with_reflect(gx_ref, crop_xyxy), (local_size, local_size), interpolation=cv2.INTER_LINEAR
    )
    gy_crop = cv2.resize(
        crop_square_with_reflect(gy_ref, crop_xyxy), (local_size, local_size), interpolation=cv2.INTER_LINEAR
    )

    # Downsampled active region (same as pm832_lb unletterboxed) -> warpAffine (same as View 3)
    gx_lb = cv2.resize(gx_ref, (new_w, new_h), interpolation=cv2.INTER_AREA)
    gy_lb = cv2.resize(gy_ref, (new_w, new_h), interpolation=cv2.INTER_AREA)

    x1, y1, x2, y2 = [int(v) for v in crop_xyxy]
    S = x2 - x1
    ax = (float(S) / float(local_size)) * (float(new_w) / float(orig_w))
    bx = (float(x1) + 0.5 * float(S) / float(local_size)) * (float(new_w) / float(orig_w)) - 0.5
    ay = (float(S) / float(local_size)) * (float(new_h) / float(orig_h))
    by = (float(y1) + 0.5 * float(S) / float(local_size)) * (float(new_h) / float(orig_h)) - 0.5
    M_inv = np.array([[ax, 0.0, bx], [0.0, ay, by]], dtype=np.float32)

    gx_w = cv2.warpAffine(gx_lb, M_inv, (local_size, local_size), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REFLECT_101)
    gy_w = cv2.warpAffine(gy_lb, M_inv, (local_size, local_size), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REFLECT_101)

    # Measure interior alignment error in View 3 pixels (exclude 4px border reflection edge)
    scale_to_v3 = float(local_size) / float(S)
    err_x = np.abs(gx_w[8:-8, 8:-8] - gx_crop[8:-8, 8:-8]) * scale_to_v3
    err_y = np.abs(gy_w[8:-8, 8:-8] - gy_crop[8:-8, 8:-8]) * scale_to_v3
    err_euc = np.sqrt(err_x ** 2 + err_y ** 2)
    return {
        "mean_err_v3_px": round(float(err_euc.mean()), 4),
        "p99_err_v3_px": round(float(np.percentile(err_euc, 99)), 4),
        "max_err_v3_px": round(float(err_euc.max()), 4),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--verify-grid", type=int, default=20)
    ap.add_argument("--global-size", type=int, default=512)
    ap.add_argument("--local-size", type=int, default=832)
    ap.add_argument("--out-dir", default=str(CLEAN_ROOT / "step4_arbiter/v3_step0_verify_grid"))
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    c7_man = json.loads((CLEAN_ROOT / "step0_anchors/classic7_manifest.json").read_text())
    c7_rgb = {int(r["idx"]): r for r in json.loads((CLEAN_ROOT / "step1_agent_rgb/eval_runs/md_step200/classic7_merged.json").read_text())}
    c7_phys = {int(r["idx"]): r for r in json.loads((CLEAN_ROOT / "step3_phase2_cache/classic7_phys/frozen_mmfusion_v1_classic7.json").read_text())}

    sid_dir = CLEAN_ROOT / "step3_phase2_cache/native_sidset_s500_probe"
    sid_man = json.loads((sid_dir / "native_sidset_s500_png832_manifest.json").read_text())
    sid_rgb = {int(r["idx"]): r for r in json.loads((sid_dir / "md200_rgb_mapped.json").read_text())}
    sid_phys = {int(r["idx"]): r for r in json.loads((sid_dir / "frozen_mmfusion_v1_native_sidset_s500.json").read_text())}

    # Pick stratified disagreements across all 7 Classic-7 datasets + SID-500 (covering both rp=1 and rp=0)
    picks = []
    by_ds: Dict[str, List[Tuple[dict, dict, dict]]] = {}
    for m in c7_man:
        idx = int(m["idx"])
        rr, pr = c7_rgb[idx], c7_phys[idx]
        rp = float(rr["z_rgb_exact"]) > 0.0
        pp = float(pr["z_mmf_v1"]) > 0.0
        if rp != pp:
            by_ds.setdefault(m["dataset"], []).append((m, rr, pr))
    for m in sid_man:
        idx = int(m["idx"])
        rr, pr = sid_rgb[idx], sid_phys[idx]
        rp = float(rr["z_rgb_exact"]) > 0.0
        pp = float(pr["z_mmf_v1"]) > 0.0
        if rp != pp:
            by_ds.setdefault("sid500", []).append((m, rr, pr))

    target_ds = ["dso", "korus", "casia1", "coverage", "cocoglide", "columbia", "in_the_wild", "sid500"]
    for ds in target_ds:
        pool = by_ds.get(ds, [])
        rp1 = [x for x in pool if float(x[1]["z_rgb_exact"]) > 0.0]
        rp0 = [x for x in pool if float(x[1]["z_rgb_exact"]) <= 0.0]
        if rp1:
            picks.append((ds, rp1[0]))
        if rp0:
            picks.append((ds, rp0[0]))
        if len(rp1) > 1 and ds in ("dso", "korus", "cocoglide", "sid500"):
            picks.append((ds, rp1[1]))
    picks = picks[: args.verify_grid]

    report_rows = []
    max_all_err = 0.0
    for k, (ds, (m, rr, pr)) in enumerate(picks):
        rp = float(rr["z_rgb_exact"]) > 0.0
        with Image.open(m["native_path"]) as im:
            ow, oh = im.size
        crop_xyxy, csrc = compute_v3_crop_box(rp, rr, pr, ow, oh, local_size=args.local_size)
        v1, v2, v3, v4 = render_forensic_4view(
            m["native_path"], pr["pm832_lb_path"], crop_xyxy, global_size=args.global_size, local_size=args.local_size
        )
        align = verify_pixel_alignment(m["native_path"], pr["pm832_lb_path"], crop_xyxy, local_size=args.local_size)
        max_all_err = max(max_all_err, align["p99_err_v3_px"])

        # Check zero uniform gray border rows/cols in View 1
        v1_arr = np.asarray(v1, dtype=np.int16)
        top_gray = bool(np.all(np.abs(v1_arr[0] - 128) == 0))
        left_gray = bool(np.all(np.abs(v1_arr[:, 0] - 128) == 0))

        # Save 2x2 contact sheet (scaled to 416x416 each for fast inspection)
        ts = 416
        sheet = Image.new("RGB", (ts * 2, ts * 2), (0, 0, 0))
        sheet.paste(v1.resize((ts, ts), Image.Resampling.LANCZOS), (0, 0))
        sheet.paste(v2.resize((ts, ts), Image.Resampling.LANCZOS), (ts, 0))
        sheet.paste(v3.resize((ts, ts), Image.Resampling.LANCZOS), (0, ts))
        sheet.paste(v4.resize((ts, ts), Image.Resampling.LANCZOS), (ts, ts))
        out_png = out_dir / f"{k:02d}_{ds}_idx{m['idx']}_gt{int(m['gt_fake'])}_rp{int(rp)}_{csrc}.jpg"
        sheet.save(out_png, quality=92)

        report_rows.append(
            {
                "k": k,
                "dataset": ds,
                "idx": int(m["idx"]),
                "orig_wh": [ow, oh],
                "gt_fake": bool(m["gt_fake"]),
                "rp": rp,
                "crop_source": csrc,
                "crop_xyxy": crop_xyxy,
                "view_sizes": [list(v1.size), list(v2.size), list(v3.size), list(v4.size)],
                "top_or_left_gray_bar": top_gray or left_gray,
                **align,
            }
        )

    summary = {
        "n_checked": len(report_rows),
        "global_size": args.global_size,
        "local_size": args.local_size,
        "max_p99_err_v3_px": round(max_all_err, 4),
        "any_gray_bar": any(r["top_or_left_gray_bar"] for r in report_rows),
        "rows": report_rows,
    }
    (out_dir / "verify_4view_report.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(
        f"[4-VIEW VERIFY DONE] n={len(report_rows)} sizes=({args.global_size},{args.local_size}) "
        f"max_p99_err={max_all_err:.4f}px any_gray_bar={summary['any_gray_bar']} -> {out_dir}"
    )


if __name__ == "__main__":
    main()

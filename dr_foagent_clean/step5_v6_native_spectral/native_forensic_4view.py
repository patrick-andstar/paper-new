#!/usr/bin/env python3
"""DR-FoAgent v6.1 Shared Native-Forensic-4View Renderer, Allowlist Guard & Equal-Area Helper.

SINGLE SOURCE OF TRUTH imported identically by training, probe racing, ablation, and final eval:
  - View 1 (Global RGB):
      * Small images (max(W, H) <= 512): ZERO upsampling (keep native size).
      * Large images (max(W, H) > 512): No-upscale aspect-preserving equal-area resize targeting 768^2 (~576 tok)
        on 32px Qwen3-VL patch grid (AR error < 5%).
  - View 2 (Native Local Focused Square RGB -> fixed 576x576, 324 tok):
      * Strict square crop in native pixels around suspected box:
        S_crop = clip(round(1.55 * max(bw, bh)), min(minWH, max(128, round(0.22 * minWH))), minWH)
      * Origin (x1, y1) floored to 8px multiples (JPEG 8x8 DCT alignment), strictly inside [0, W] x [0, H] (ZERO gray bars).
      * Always resized to fixed 576x576 -> guarantees 100% bit-identical image_grid_thw across SID-500 AU/TP!
  - View 3 (Native Local Spectral / ELA Signed Bi-directional Map + 2px White pm=0.50 Contour -> fixed 576x576, 324 tok):
      * Computed FIRST on the UNRESIZED native square crop [x1:x1+S, y1:y1+S]:
          R = gradient-decorrelated log1p(|KV_5x5|)    (NO blur(15) that flattens smooth diffusion patches!)
          G = gradient-decorrelated native ELA-q90
          B = local 2D-FFT HF energy ratio (ps=16, stride=8, 0.18 <= rad <= 0.50)
      * Signed bi-directional per-window median-centered normalization (median -> 128, scale = max(p95-med, med-p5, 1e-3)).
      * Resized to 576x576 and overlaid with exact sub-pixel-aligned 2px pure-white (255,255,255) pm=0.50 contours.
  - View 4 (Global Color Physical Heatmap -> no-upscale equal-area 512^2, ~256 tok):
      * Full-color RGB base (same no-upscale equal-area rule targeting 512^2, so <=512 stays native e.g. 256x256=64 tok)
        + P8 zero-tint Orange->Red overlay ONLY where pm >= 0.20 + 2px cyan crop box.
  - Explicit processor lock: min_pixels=65536, max_pixels=1003520.
"""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import cv2
import numpy as np
from PIL import Image, ImageFile

ImageFile.LOAD_TRUNCATED_IMAGES = True
Image.MAX_IMAGE_PIXELS = None

MIN_PIXELS_LOCK = 65536
MAX_PIXELS_LOCK = 1003520

CLEAN_ROOT = Path("/root/autodl-tmp/dr_foagent_clean")

KV_KERNEL = np.array(
    [
        [-1, 2, -2, 2, -1],
        [2, -6, 8, -6, 2],
        [-2, 8, -12, 8, -2],
        [2, -6, 8, -6, 2],
        [-1, 2, -2, 2, -1],
    ],
    dtype=np.float32,
) / 12.0

V6_SYSTEM_PROMPT = "You are a helpful assistant in natural image tampering detection."

V6_NEUTRAL_4VIEW_USER_PROMPT = (
    "Inspect four views of the same image for tampering: "
    "(1) global RGB image, "
    "(2) high-resolution native local crop around the suspected region, "
    "(3) native local spectral/residual contrast map of the exact same crop "
    "(R=high-pass residual, G=ELA-q90, B=local 2D-FFT high-frequency; median-centered at gray 128, "
    "with pure white contour lines marking physical anomaly >= 0.50), and "
    "(4) global physical anomaly heatmap (orange-red overlay for anomaly >= 0.20, cyan box marking the local crop). "
    "Focus strictly on genuine semantic, geometric, lighting, boundary, or local noise/spectral inconsistencies "
    "between the suspected region and its surrounding context. "
    "Answer strictly <answer>real</answer> or <answer>fake</answer>."
)

V6_NEUTRAL_3VIEW_USER_PROMPT = (
    "Inspect three views of the same image for tampering: "
    "(1) global RGB image, "
    "(2) high-resolution native local crop around the suspected region, and "
    "(3) global physical anomaly heatmap (orange-red overlay for anomaly >= 0.20, cyan box marking the local crop). "
    "Focus strictly on genuine semantic, geometric, lighting, boundary, or local visual inconsistencies "
    "between the suspected region and its surrounding context. "
    "Answer strictly <answer>real</answer> or <answer>fake</answer>."
)

_S500_ALLOW_CACHE: Optional[set[str]] = None


def get_allowed_sid500_paths(clean_root: Path = CLEAN_ROOT) -> set[str]:
    global _S500_ALLOW_CACHE
    if _S500_ALLOW_CACHE is None:
        man_p = clean_root / "step3_phase2_cache/native_sidset_s500_probe/native_sidset_s500_png832_manifest.json"
        if not man_p.is_file():
            raise FileNotFoundError(f"Missing SID-500 allowlist manifest: {man_p}")
        _S500_ALLOW_CACHE = {
            str(Path(r["native_path"]).resolve()) for r in json.loads(man_p.read_text(encoding="utf-8"))
        }
        assert len(_S500_ALLOW_CACHE) == 500, f"Expected 500 SID-500 allowlist paths, got {len(_S500_ALLOW_CACHE)}"
    return _S500_ALLOW_CACHE


def assert_blind_allowlist(paths: Iterable[str], clean_root: Path = CLEAN_ROOT) -> None:
    """Hard guardrail: forbid ANY access to the 20,640 untouched blind NIST16 / SID-Set images."""
    allow_sid500 = get_allowed_sid500_paths(clean_root)
    for raw_p in paths:
        rp = str(Path(raw_p).resolve())
        if "nist16_raw" in rp or "NIST16_au" in rp or "NIST16_tp" in rp:
            raise RuntimeError(f"BLIND TEST VIOLATION (NIST16 untouched): {rp}")
        if ("native_sidset/" in rp or "SID_Set_au" in rp or "SID_Set_tp" in rp) and rp not in allow_sid500:
            raise RuntimeError(f"BLIND TEST VIOLATION (SID-Set untouched): {rp}")


def lock_processor_pixels(processor: Any) -> None:
    """Explicitly lock & assert Qwen3-VL min_pixels=65536 and max_pixels=1003520."""
    os.environ["MIN_PIXELS"] = str(MIN_PIXELS_LOCK)
    os.environ["MAX_PIXELS"] = str(MAX_PIXELS_LOCK)
    ip = getattr(processor, "image_processor", None)
    if ip is None:
        raise RuntimeError("Processor missing image_processor attribute")
    ip.min_pixels = MIN_PIXELS_LOCK
    ip.max_pixels = MAX_PIXELS_LOCK
    if hasattr(ip, "size") and isinstance(ip.size, dict):
        if "shortest_edge" in ip.size:
            ip.size["shortest_edge"] = MIN_PIXELS_LOCK
        if "longest_edge" in ip.size:
            ip.size["longest_edge"] = MAX_PIXELS_LOCK
    assert int(ip.min_pixels) == MIN_PIXELS_LOCK, f"min_pixels mismatch: {ip.min_pixels}"
    assert int(ip.max_pixels) == MAX_PIXELS_LOCK, f"max_pixels mismatch: {ip.max_pixels}"


def build_v6_prompt_text(processor: Any, n_views: int = 4, custom_user_prompt: Optional[str] = None) -> str:
    assert n_views in (3, 4), f"Unsupported n_views={n_views}"
    user_text = custom_user_prompt or (V6_NEUTRAL_4VIEW_USER_PROMPT if n_views == 4 else V6_NEUTRAL_3VIEW_USER_PROMPT)
    content = [{"type": "image"} for _ in range(n_views)] + [{"type": "text", "text": user_text}]
    msgs = [
        {"role": "system", "content": V6_SYSTEM_PROMPT},
        {"role": "user", "content": content},
    ]
    return processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True) + "<answer>"


def letterbox_params_832(w: int, h: int, target: int = 832) -> Tuple[float, int, int, int, int]:
    scale = min(target / float(w), target / float(h))
    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))
    pad_x = (target - new_w) // 2
    pad_y = (target - new_h) // 2
    return scale, new_w, new_h, pad_x, pad_y


def unletterbox_pm832(pm832_lb_path: str, orig_w: int, orig_h: int) -> np.ndarray:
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


def load_pm_valid(
    pm832_lb_path: str,
    orig_w: int,
    orig_h: int,
    pm_native_path: Optional[str] = None,
) -> np.ndarray:
    """Unified physical heatmap loader.

    If a native-resolution uint8 grayscale PNG exists (>832px images), loads it directly
    (asserting exact shape == (orig_h, orig_w)) and NEVER passes it through unletterbox_pm832().
    Otherwise falls back cleanly to unletterbox_pm832().
    """
    if pm_native_path and Path(pm_native_path).is_file():
        pm_u8 = cv2.imread(pm_native_path, cv2.IMREAD_GRAYSCALE)
        if pm_u8 is not None:
            assert pm_u8.shape == (orig_h, orig_w), (
                f"Native pm shape mismatch: got {pm_u8.shape}, expected ({orig_h}, {orig_w}) for {pm_native_path}"
            )
            return pm_u8.astype(np.float32) / 255.0
    return unletterbox_pm832(pm832_lb_path, orig_w, orig_h)


def compute_equal_area_size(
    orig_w: int,
    orig_h: int,
    target_side: int = 768,
    small_thresh: int = 512,
    stride: int = 32,
    max_ar_err: float = 0.05,
) -> Tuple[int, int]:
    """No-upscale aspect-preserving equal-area sizing on Qwen3-VL's 32px grid.

    Rules:
      - If max(orig_w, orig_h) <= small_thresh: ZERO upsampling -> return (orig_w, orig_h).
      - If orig_w * orig_h <= target_side^2: ZERO upsampling -> return (orig_w, orig_h).
      - Otherwise: search multiples of 32 within +-2*32 of ideal (sqrt(A*ar), sqrt(A/ar)),
        strictly enforcing nw <= orig_w and nh <= orig_h (zero upscaling), minimizing
        token error |(nw*nh)/1024 - (target_side^2)/1024| subject to relative AR error < max_ar_err.
    """
    if max(orig_w, orig_h) <= small_thresh:
        return int(orig_w), int(orig_h)
    target_area = float(target_side * target_side)
    if float(orig_w * orig_h) <= target_area:
        return int(orig_w), int(orig_h)

    ar = float(orig_w) / float(orig_h)
    ideal_w = math.sqrt(target_area * ar)
    ideal_h = math.sqrt(target_area / ar)
    base_gw = max(1, int(round(ideal_w / stride)))
    base_gh = max(1, int(round(ideal_h / stride)))
    target_tok = target_area / float(stride * stride)

    max_gw = max(1, orig_w // stride)
    max_gh = max(1, orig_h // stride)

    cands_strict: List[Tuple[float, float, int, int]] = []
    cands_any: List[Tuple[float, float, int, int]] = []
    for dw in range(-2, 3):
        gw = base_gw + dw
        if gw < 1 or gw > max_gw:
            continue
        for dh in range(-2, 3):
            gh = base_gh + dh
            if gh < 1 or gh > max_gh:
                continue
            nw, nh = gw * stride, gh * stride
            ar_c = float(nw) / float(nh)
            ar_err = abs(ar_c / ar - 1.0)
            tok_err = abs(float(gw * gh) - target_tok)
            item = (tok_err, ar_err, nw, nh)
            cands_any.append(item)
            if ar_err < max_ar_err:
                cands_strict.append(item)

    if cands_strict:
        cands_strict.sort(key=lambda t: (t[0], t[1]))
        return cands_strict[0][2], cands_strict[0][3]
    if cands_any:
        cands_any.sort(key=lambda t: (t[1], t[0]))
        return cands_any[0][2], cands_any[0][3]

    # Fallback (extreme aspect ratio): uniform scale down without upscaling
    scale = math.sqrt(target_area / float(orig_w * orig_h))
    nw = max(stride, min(orig_w, int(round((orig_w * scale) / stride)) * stride))
    nh = max(stride, min(orig_h, int(round((orig_h * scale) / stride)) * stride))
    return nw, nh


def resize_equal_area_no_upscale(
    im_rgb: Image.Image,
    target_side: int = 768,
    small_thresh: int = 512,
) -> Image.Image:
    w, h = im_rgb.size
    nw, nh = compute_equal_area_size(w, h, target_side=target_side, small_thresh=small_thresh)
    if (nw, nh) == (w, h):
        return im_rgb.copy()
    return im_rgb.resize((nw, nh), Image.Resampling.LANCZOS)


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


def select_raw_box_v6(
    rgb_pred: bool,
    rgb_rec: Dict[str, Any],
    phys_rec: Dict[str, Any],
    orig_w: int,
    orig_h: int,
    patched_boxes: Optional[List[List[float]]] = None,
    refine_large_rgb_box: bool = False,
    large_area_thresh: float = 0.60,
) -> Tuple[Optional[List[float]], str]:
    """Select native pixel raw box for View 2/3 cropping.

    V1 (refine_large_rgb_box=False): exact P8 priority (rgb_box -> rgb_box_patched -> phys_peak -> center70).
    V2 (refine_large_rgb_box=True): ONLY when RGB predicted box area > 60% (no background ring left) OR
       no RGB box exists, refine with phys peak_roi (if m_max >= 0.20 & peak_area < 0.60). NEVER overrides
       normal RGB boxes (area <= 60%)!
    """
    raw_box: Optional[List[float]] = None
    src = "center70"
    if rgb_pred:
        rb = pick_largest_valid_rgb_box_native(rgb_rec.get("pred_boxes"), orig_w, orig_h)
        if rb is not None:
            raw_box, src = rb, "rgb_box"
        elif patched_boxes:
            pb = pick_largest_valid_rgb_box_native(patched_boxes, orig_w, orig_h)
            if pb is not None:
                raw_box, src = pb, "rgb_box_patched"

    if raw_box is not None and refine_large_rgb_box:
        area_frac = ((raw_box[2] - raw_box[0]) * (raw_box[3] - raw_box[1])) / max(1.0, float(orig_w * orig_h))
        if area_frac > large_area_thresh:
            peak_roi = phys_rec.get("peak_roi_xyxy")
            peak_area = float(phys_rec.get("peak_roi_area_frac") or 0.0)
            m_max = float(phys_rec.get("m_max") or 0.0)
            if peak_roi is not None and m_max >= 0.20 and peak_area < large_area_thresh:
                return [float(v) for v in peak_roi], "phys_peak_refined_large_rgb"

    if raw_box is not None:
        return raw_box, src

    peak_roi = phys_rec.get("peak_roi_xyxy")
    peak_area = float(phys_rec.get("peak_roi_area_frac") or 0.0)
    m_max = float(phys_rec.get("m_max") or 0.0)
    if peak_roi is not None and m_max >= 0.20 and peak_area < 0.85:
        return [float(v) for v in peak_roi], "phys_peak"
    return None, "center70"


def compute_native_square_crop_v6(
    raw_box: Optional[Sequence[float]],
    orig_w: int,
    orig_h: int,
    expand_factor: float = 1.55,
    min_side_abs: float = 128.0,
    min_side_frac: float = 0.22,
    align_px: int = 8,
) -> List[int]:
    """Box-adaptive strict square native crop with 8px origin alignment & zero gray bars.

    Formula:
      S_crop = clip(round(1.55 * max(bw, bh)), min(minWH, max(128, round(0.22 * minWH))), minWH)
      x1 = floor(clamp(round(cx - S/2), 0, orig_w - S) / 8) * 8
      y1 = floor(clamp(round(cy - S/2), 0, orig_h - S) / 8) * 8
    """
    min_dim = min(int(orig_w), int(orig_h))
    low_side = min(min_dim, max(int(round(min_side_abs)), int(round(min_side_frac * float(min_dim)))))
    if raw_box is None or len(raw_box) != 4:
        side = max(min(min_dim, 16), min(min_dim, max(low_side, int(round(0.70 * min_dim)))))
        x1_raw = (orig_w - side) // 2
        y1_raw = (orig_h - side) // 2
    else:
        bx1, by1, bx2, by2 = [float(v) for v in raw_box]
        bx1, bx2 = max(0.0, min(orig_w, min(bx1, bx2))), max(0.0, min(orig_w, max(bx1, bx2)))
        by1, by2 = max(0.0, min(orig_h, min(by1, by2))), max(0.0, min(orig_h, max(by1, by2)))
        bw = max(1.0, bx2 - bx1)
        bh = max(1.0, by2 - by1)
        cx = 0.5 * (bx1 + bx2)
        cy = 0.5 * (by1 + by2)
        side = int(round(max(bw, bh) * expand_factor))
        side = max(low_side, min(min_dim, side))
        side = max(min(min_dim, 16), side)
        x1_raw = max(0, min(orig_w - side, int(round(cx - 0.5 * side))))
        y1_raw = max(0, min(orig_h - side, int(round(cy - 0.5 * side))))

    if align_px > 1:
        x1 = (x1_raw // align_px) * align_px
        y1 = (y1_raw // align_px) * align_px
    else:
        x1, y1 = x1_raw, y1_raw
    x1 = max(0, min(orig_w - side, x1))
    y1 = max(0, min(orig_h - side, y1))
    return [int(x1), int(y1), int(x1 + side), int(y1 + side)]


def _decorrelate_against_grad(feat: np.ndarray, grad: np.ndarray) -> np.ndarray:
    g_flat = grad.reshape(-1)
    f_flat = feat.reshape(-1)
    g_m = float(g_flat.mean())
    f_m = float(f_flat.mean())
    dg = g_flat - g_m
    denom = float(np.dot(dg, dg)) + 1e-6
    slope = float(np.dot(dg, f_flat - f_m)) / denom
    return (feat - (slope * (grad - g_m) + f_m)).astype(np.float32)


def _compute_local_fft_hf_ps16(gray: np.ndarray, ps: int = 16, stride: int = 8) -> np.ndarray:
    """Fast vectorized local 2D-FFT HF energy ratio (ps=16, stride=8, 0.18 <= rad <= 0.50)."""
    h, w = gray.shape
    if h < ps or w < ps:
        ph, pw = max(0, ps - h), max(0, ps - w)
        gray_p = np.pad(gray, ((0, ph), (0, pw)), mode="reflect")
    else:
        gray_p = gray
    hp, wp = gray_p.shape
    ys = list(range(0, max(1, hp - ps + 1), stride))
    xs = list(range(0, max(1, wp - ps + 1), stride))
    if ys[-1] + ps < hp:
        ys.append(hp - ps)
    if xs[-1] + ps < wp:
        xs.append(wp - ps)

    # Vectorized extraction via advanced indexing
    yy = np.asarray(ys, dtype=np.int32)[:, None, None, None] + np.arange(ps, dtype=np.int32)[None, None, :, None]
    xx = np.asarray(xs, dtype=np.int32)[None, :, None, None] + np.arange(ps, dtype=np.int32)[None, None, None, :]
    patches = gray_p[yy, xx]  # (ny, nx, ps, ps)
    win = np.outer(np.hanning(ps), np.hanning(ps)).astype(np.float32)
    patches = (patches - patches.mean(axis=(-2, -1), keepdims=True)) * win

    spec = np.abs(np.fft.rfft2(patches, axes=(-2, -1))) ** 2
    fy = np.fft.fftfreq(ps)[:, None]
    fx = np.fft.rfftfreq(ps)[None, :]
    rad = np.sqrt(fy * fy + fx * fx)
    hf_mask = (rad >= 0.18) & (rad <= 0.50)
    tot_mask = rad >= 0.04
    hf_e = spec[:, :, hf_mask].sum(axis=-1)
    tot_e = spec[:, :, tot_mask].sum(axis=-1) + 1e-6
    grid_map = np.log1p(hf_e / tot_e).astype(np.float32)
    return cv2.resize(grid_map, (w, h), interpolation=cv2.INTER_LINEAR).astype(np.float32)


def _signed_bidirectional_u8(arr: np.ndarray) -> np.ndarray:
    """Signed bi-directional per-window median-centered normalization (median -> 128)."""
    med = float(np.median(arr))
    p5, p95 = np.percentile(arr, [5.0, 95.0])
    scale = max(float(p95) - med, med - float(p5), 1e-3)
    v = np.clip((arr - med) / scale, -1.0, 1.0)
    return np.clip(np.round((v + 1.0) * 127.5), 0, 255).astype(np.uint8)


def compute_view3_spectral_rgb_native(crop_rgb_u8: np.ndarray) -> np.ndarray:
    """Compute signed bi-directional [R=KV_dec, G=ELA_dec, B=FFT_HF] on UNRESIZED native crop."""
    gray = cv2.cvtColor(crop_rgb_u8, cv2.COLOR_RGB2GRAY).astype(np.float32)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    grad = np.log1p(np.sqrt(gx * gx + gy * gy))

    # R: Gradient-decorrelated KV 5x5 high-pass residual (NO blur(15)!)
    kv = np.log1p(np.abs(cv2.filter2D(gray, cv2.CV_32F, KV_KERNEL)))
    r_dec = _decorrelate_against_grad(kv, grad)

    # G: Gradient-decorrelated native JPEG q=90 ELA
    bgr = cv2.cvtColor(crop_rgb_u8, cv2.COLOR_RGB2BGR)
    ok, buf = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
    re_bgr = cv2.imdecode(buf, cv2.IMREAD_COLOR) if ok else bgr
    ela = np.log1p(np.mean(np.abs(bgr.astype(np.float32) - re_bgr.astype(np.float32)), axis=-1))
    g_dec = _decorrelate_against_grad(ela, grad)

    # B: Local 2D-FFT HF energy ratio (ps=16, stride=8, 0.18<=rad<=0.50)
    b_fft = _compute_local_fft_hf_ps16(gray, ps=16, stride=8)

    r_u8 = _signed_bidirectional_u8(r_dec)
    g_u8 = _signed_bidirectional_u8(g_dec)
    b_u8 = _signed_bidirectional_u8(b_fft)
    return np.stack([r_u8, g_u8, b_u8], axis=-1)


def warp_pm_to_local_canvas(
    pm_valid: np.ndarray,
    crop_xyxy: Sequence[int],
    orig_w: int,
    orig_h: int,
    local_size: int = 576,
) -> np.ndarray:
    """Exact center-aligned sub-pixel affine crop of pm_valid onto (local_size, local_size)."""
    x1, y1, x2, y2 = [int(v) for v in crop_xyxy]
    S = x2 - x1
    assert S == (y2 - y1) and S > 0, f"Expected strict square crop, got {crop_xyxy}"
    pm_h, pm_w = pm_valid.shape[:2]

    sx = float(pm_w) / float(orig_w)
    sy = float(pm_h) / float(orig_h)
    ax = (float(S) / float(local_size)) * sx
    ay = (float(S) / float(local_size)) * sy
    bx = (float(x1) + 0.5 * float(S) / float(local_size)) * sx - 0.5
    by = (float(y1) + 0.5 * float(S) / float(local_size)) * sy - 0.5

    M_inv = np.array([[ax, 0.0, bx], [0.0, ay, by]], dtype=np.float32)
    return cv2.warpAffine(
        pm_valid.astype(np.float32),
        M_inv,
        (local_size, local_size),
        flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
        borderMode=cv2.BORDER_REFLECT_101,
    )


def render_native_forensic_views(
    native_path: str,
    pm832_lb_path: str,
    crop_xyxy: Sequence[int],
    orig_w: int,
    orig_h: int,
    pm_native_path: Optional[str] = None,
    view1_target_side: int = 768,
    local_size: int = 576,
    view4_target_side: int = 512,
    drop_view3: bool = False,
    override_rgb_pil: Optional[Image.Image] = None,
    pm_valid_override: Optional[np.ndarray] = None,
    extra_spec_contour_map: Optional[np.ndarray] = None,
) -> List[Image.Image]:
    """Render Native-Forensic-4View (or 3-View when drop_view3=True).

    Returns:
      - 4-View: [View1_GlobalRGB, View2_LocalRGB_576, View3_LocalSpectralContour_576, View4_GlobalColorHeat]
      - 3-View: [View1_GlobalRGB, View2_LocalRGB_576, View4_GlobalColorHeat]
    """
    if override_rgb_pil is not None:
        im_rgb = override_rgb_pil.convert("RGB")
        w, h = im_rgb.size
    else:
        with Image.open(native_path) as im:
            im_rgb = im.convert("RGB")
            w, h = im_rgb.size
    assert w == int(orig_w) and h == int(orig_h), f"Image size mismatch ({w},{h}) vs ({orig_w},{orig_h}) for {native_path}"

    # View 1: Global RGB (<=512 zero upsampling; >512 no-upscale equal-area target_side^2)
    v1 = resize_equal_area_no_upscale(im_rgb, target_side=view1_target_side, small_thresh=512)

    # View 2: Native local square crop -> fixed local_size x local_size (576x576)
    x1, y1, x2, y2 = [int(v) for v in crop_xyxy]
    S = x2 - x1
    assert S == (y2 - y1) and S > 0, f"Expected square crop, got {crop_xyxy}"
    assert 0 <= x1 and 0 <= y1 and x2 <= w and y2 <= h, f"Crop {crop_xyxy} out of bounds ({w},{h})"
    crop_pil = im_rgb.crop((x1, y1, x2, y2))
    v2 = crop_pil.resize((local_size, local_size), Image.Resampling.LANCZOS)

    # Load unified physical heatmap (native uint8 PNG for >832px else unletterbox pm832_lb)
    if pm_valid_override is not None:
        pm_valid = pm_valid_override.astype(np.float32)
    else:
        pm_valid = load_pm_valid(pm832_lb_path, orig_w, orig_h, pm_native_path=pm_native_path)

    # View 3: Native local spectral/ELA pseudocolor + 2px pure-white pm=0.50 contour -> fixed 576x576
    v3: Optional[Image.Image] = None
    if not drop_view3:
        crop_np = np.asarray(crop_pil, dtype=np.uint8)
        spec_native = compute_view3_spectral_rgb_native(crop_np)
        interp = cv2.INTER_AREA if S > local_size else cv2.INTER_LINEAR
        v3_arr = cv2.resize(spec_native, (local_size, local_size), interpolation=interp)

        pm_local = warp_pm_to_local_canvas(pm_valid, crop_xyxy, orig_w, orig_h, local_size=local_size)
        bw50 = (pm_local >= 0.50).astype(np.uint8)
        contours, _ = cv2.findContours(bw50, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
        if contours:
            cv2.drawContours(v3_arr, contours, -1, (255, 255, 255), thickness=2, lineType=cv2.LINE_AA)

        if extra_spec_contour_map is not None:
            sp_local = warp_pm_to_local_canvas(extra_spec_contour_map, crop_xyxy, orig_w, orig_h, local_size=local_size)
            bw_sp = (sp_local >= 0.50).astype(np.uint8)
            sp_cnts, _ = cv2.findContours(bw_sp, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
            if sp_cnts:
                cv2.drawContours(v3_arr, sp_cnts, -1, (255, 255, 0), thickness=1, lineType=cv2.LINE_AA)
        v3 = Image.fromarray(v3_arr, mode="RGB")

    # View 4: Global color RGB heatmap (P8 color RGB base + pm>=0.20 orange->red zero-tint + 2px cyan crop box)
    v4_base = resize_equal_area_no_upscale(im_rgb, target_side=view4_target_side, small_thresh=512)
    v4_w, v4_h = v4_base.size
    pm_v4 = cv2.resize(pm_valid, (v4_w, v4_h), interpolation=cv2.INTER_AREA if (v4_w < pm_valid.shape[1]) else cv2.INTER_LINEAR).astype(np.float32)
    t = np.clip((pm_v4 - 0.20) / 0.80, 0.0, 1.0)
    alpha = np.where(pm_v4 < 0.20, 0.0, t * 0.50)[:, :, None]
    ov_r = np.full_like(pm_v4, 255.0)
    ov_g = 165.0 * (1.0 - t)
    ov_b = np.zeros_like(pm_v4)
    overlay = np.stack([ov_r, ov_g, ov_b], axis=-1)

    base_arr = np.asarray(v4_base, dtype=np.float32)
    v4_arr = np.clip(base_arr * (1.0 - alpha) + overlay * alpha, 0, 255).astype(np.uint8)

    bx1 = max(0, min(v4_w - 1, int(round(x1 * v4_w / float(orig_w)))))
    by1 = max(0, min(v4_h - 1, int(round(y1 * v4_h / float(orig_h)))))
    bx2 = max(bx1 + 1, min(v4_w - 1, int(round(x2 * v4_w / float(orig_w)))))
    by2 = max(by1 + 1, min(v4_h - 1, int(round(y2 * v4_h / float(orig_h)))))
    cv2.rectangle(v4_arr, (bx1, by1), (bx2, by2), (0, 255, 255), 2)
    v4 = Image.fromarray(v4_arr, mode="RGB")

    if drop_view3:
        return [v1, v2, v4]
    assert v3 is not None
    return [v1, v2, v3, v4]

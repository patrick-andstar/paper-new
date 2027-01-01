#!/usr/bin/env python3
"""Step 4B/4C: 3-View VLM Agent-Arbiter inference & fusion evaluator (832x832 primary / 512x512 fallback).

Implements the exact finalized Phase 2 Agent-Arbiter protocol:
  - Routing: strictly true dual-branch disagreements D (pred_rgb != pred_phys); consistent Q1/Q4 bypass unchanged.
  - 3-View visual evidence (uniform letterbox, zero upsampling blur):
      View 1 (G): Pure global image (no box overlay)
      View 2 (L): Pure native-res bidirectional ROI crop (RGB max valid non-fullframe box x1.5, OR
                  native physical connected-energy top-1 peak_roi_xyxy x1.75 when boxless/RGB=REAL with delta=NA)
      View 3 (H): Physical heatmap overlay rendered from native-downsampled 832x832 lossless PNG
                  (pm < 0.20 fully transparent, >=0.20 progressive orange-red max_alpha=0.50) +
                  2px cyan box marking exact clamped crop_xyxy of View 2 (L).
  - Desensitized prompt: zero file_ext / resolution / dataset_name / Q-label; 6 endogenous fields only.
  - Zero-fallback HF 1-step prefill appended with '<answer>' (sdpa + logits_to_keep=1 + prefetch).
  - Simultaneously reports Residual Logit Arbitration (primary, z_aligned = a + b) and Hard Override + guard band.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import queue
import sys
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFile
from tqdm import tqdm

ImageFile.LOAD_TRUNCATED_IMAGES = True
Image.MAX_IMAGE_PIXELS = None

CLEAN_ROOT = Path("/root/autodl-tmp/dr_foagent_clean")
STEP0_ROOT = CLEAN_ROOT / "step0_anchors"
STEP4_ROOT = CLEAN_ROOT / "step4_arbiter"

sys.path.insert(0, str(CLEAN_ROOT / "common"))
sys.path.insert(0, str(CLEAN_ROOT / "step2_synergy_audit"))

from audit_dual_branch_quadrants import (  # noqa: E402
    DIFFUSION_DATASETS,
    PAPER_C7_WACC,
    TRADITIONAL_6,
    compute_box_pm_contrast,
)
from metrics_and_io import (  # noqa: E402
    CLASSIC6_BAL,
    CLASSIC7,
    NON_CASIA1_6,
    aggregate_suite,
    compute_image_metrics,
    save_json,
    sigmoid,
)

ARBITER_SYSTEM_PROMPT = (
    "You are a forensic image verification arbiter resolving disagreements between a semantic RGB detector "
    "and a native-resolution physical noise-residual detector. Inspect all three views carefully and answer "
    "strictly with <answer>real</answer> or <answer>fake</answer>."
)

NATIVE_AGENT_RGB_SYSTEM_PROMPT = "You are a helpful assistant in natural image tampering detection."
NATIVE_AGENT_RGB_USER_PROMPT = (
    "Classify this image as real or fake. If it is fake, provide the bounding boxes for the altered areas."
)


def letterbox_params(w: int, h: int, target: int) -> Tuple[float, int, int, int, int]:
    scale = min(target / float(w), target / float(h))
    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))
    pad_x = (target - new_w) // 2
    pad_y = (target - new_h) // 2
    return scale, new_w, new_h, pad_x, pad_y


def letterbox_rgb(im: Image.Image, target: int, fill: Tuple[int, int, int] = (128, 128, 128)) -> Tuple[Image.Image, Tuple[float, int, int, int, int]]:
    w, h = im.size
    params = letterbox_params(w, h, target)
    _, new_w, new_h, pad_x, pad_y = params
    resized = im.resize((new_w, new_h), Image.Resampling.LANCZOS)
    canvas = Image.new("RGB", (target, target), fill)
    canvas.paste(resized, (pad_x, pad_y))
    return canvas, params


def expand_and_clamp_box(
    box_xyxy: Sequence[float],
    orig_w: int,
    orig_h: int,
    expand_factor: float,
) -> List[int]:
    x1, y1, x2, y2 = [float(v) for v in box_xyxy]
    x1, x2 = max(0.0, min(orig_w, min(x1, x2))), max(0.0, min(orig_w, max(x1, x2)))
    y1, y2 = max(0.0, min(orig_h, min(y1, y2))), max(0.0, min(orig_h, max(y1, y2)))
    bw = max(1.0, x2 - x1)
    bh = max(1.0, y2 - y1)
    cx = 0.5 * (x1 + x2)
    cy = 0.5 * (y1 + y2)
    min_side = max(128.0, 0.20 * min(float(orig_w), float(orig_h)))
    nw = min(float(orig_w), max(bw * expand_factor, min_side))
    nh = min(float(orig_h), max(bh * expand_factor, min_side))

    nx1 = cx - 0.5 * nw
    ny1 = cy - 0.5 * nh
    nx2 = cx + 0.5 * nw
    ny2 = cy + 0.5 * nh
    if nx1 < 0:
        nx2 = min(float(orig_w), nx2 - nx1)
        nx1 = 0.0
    if ny1 < 0:
        ny2 = min(float(orig_h), ny2 - ny1)
        ny1 = 0.0
    if nx2 > orig_w:
        nx1 = max(0.0, nx1 - (nx2 - orig_w))
        nx2 = float(orig_w)
    if ny2 > orig_h:
        ny1 = max(0.0, ny1 - (ny2 - orig_h))
        ny2 = float(orig_h)

    ix1 = max(0, min(orig_w - 1, int(round(nx1))))
    iy1 = max(0, min(orig_h - 1, int(round(ny1))))
    ix2 = max(ix1 + 1, min(orig_w, int(round(nx2))))
    iy2 = max(iy1 + 1, min(orig_h, int(round(ny2))))
    return [ix1, iy1, ix2, iy2]


def pick_largest_valid_rgb_box_native(
    pred_boxes: List[List[float]], orig_w: int, orig_h: int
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
        if area > best_area:
            best_area = area
            best_box = [
                x1 / 1000.0 * orig_w,
                y1 / 1000.0 * orig_h,
                x2 / 1000.0 * orig_w,
                y2 / 1000.0 * orig_h,
            ]
    return best_box


def compute_crop_and_delta_mode(
    rgb_pred: bool,
    rgb_rec: Dict[str, Any],
    phys_rec: Dict[str, Any],
    orig_w: int,
    orig_h: int,
) -> Tuple[List[int], str, Optional[float]]:
    """Return (crop_xyxy_native, crop_source, delta_or_None)."""
    eff_boxes = (rgb_rec.get("pred_boxes") or []) if rgb_pred else []
    box_info = compute_box_pm_contrast(eff_boxes, phys_rec["pm128_path"])

    if rgb_pred and box_info["has_valid_box"] and (not box_info["is_fullframe_box"]):
        raw_box = pick_largest_valid_rgb_box_native(eff_boxes, orig_w, orig_h)
        if raw_box is not None:
            crop_xyxy = expand_and_clamp_box(raw_box, orig_w, orig_h, expand_factor=1.5)
            return crop_xyxy, "rgb_box", box_info["box_contrast"]

    # Bidirectional physical fallback: RGB=REAL (Q2-FN/Q3-FP) or rare boxless/fullframe RGB=FAKE
    # Force delta=None (NA) to avoid hot-spot self-correlation!
    peak_roi = phys_rec.get("peak_roi_xyxy")
    peak_area = float(phys_rec.get("peak_roi_area_frac") or 0.0)
    m_max = float(phys_rec.get("m_max") or 0.0)
    if peak_roi is not None and m_max >= 0.25 and peak_area < 0.85:
        crop_xyxy = expand_and_clamp_box(peak_roi, orig_w, orig_h, expand_factor=1.75)
        return crop_xyxy, "phys_peak", None

    # Flat/near-fullframe fallback: centered 70% window
    cx1 = int(round(0.15 * orig_w))
    cy1 = int(round(0.15 * orig_h))
    cx2 = max(cx1 + 1, int(round(0.85 * orig_w)))
    cy2 = max(cy1 + 1, int(round(0.85 * orig_h)))
    return [cx1, cy1, cx2, cy2], "center70", None


def render_3views(
    native_path: str,
    pm832_lb_path: str,
    crop_xyxy: Sequence[int],
    canvas_size: int = 832,
) -> Tuple[Image.Image, Image.Image, Image.Image]:
    """Render (View1_G, View2_L, View3_H) all at (canvas_size, canvas_size)."""
    with Image.open(native_path) as im:
        im_rgb = im.convert("RGB")
        orig_w, orig_h = im_rgb.size

        # View 1 (G): Pure global letterboxed view
        view_g, (scale, _, _, pad_x, pad_y) = letterbox_rgb(im_rgb, canvas_size)

        # View 2 (L): Pure native-res crop, letterboxed cleanly
        cx1, cy1, cx2, cy2 = [int(v) for v in crop_xyxy]
        crop_im = im_rgb.crop((cx1, cy1, cx2, cy2))
        view_l, _ = letterbox_rgb(crop_im, canvas_size)

    # View 3 (H): Physical heatmap overlay from native-downsampled 832x832 lossless PNG + 2px cyan crop_xyxy box
    pm_u8 = cv2.imread(pm832_lb_path, cv2.IMREAD_GRAYSCALE)
    if pm_u8 is None:
        raise FileNotFoundError(f"Missing pm832_lb PNG: {pm832_lb_path}")
    if pm_u8.shape[0] != canvas_size or pm_u8.shape[1] != canvas_size:
        pm_u8 = cv2.resize(pm_u8, (canvas_size, canvas_size), interpolation=cv2.INTER_AREA)

    pm_f = pm_u8.astype(np.float32) / 255.0
    t = np.clip((pm_f - 0.20) / 0.80, 0.0, 1.0)
    alpha = np.where(pm_f < 0.20, 0.0, t * 0.50)[:, :, None]

    # Progressive orange -> red color map (zero tint where pm < 0.20, including letterbox gray margins)
    ov_r = np.full_like(pm_f, 255.0)
    ov_g = 165.0 * (1.0 - t)
    ov_b = np.zeros_like(pm_f)
    overlay = np.stack([ov_r, ov_g, ov_b], axis=-1)

    base_arr = np.asarray(view_g, dtype=np.float32)
    blended = np.clip(base_arr * (1.0 - alpha) + overlay * alpha, 0, 255).astype(np.uint8)
    view_h = Image.fromarray(blended, mode="RGB")

    # Draw 2px cyan box of exact clamped crop_xyxy mapped through identical letterbox transform
    lx1 = max(0, min(canvas_size - 1, int(round(cx1 * scale + pad_x))))
    ly1 = max(0, min(canvas_size - 1, int(round(cy1 * scale + pad_y))))
    lx2 = max(lx1 + 1, min(canvas_size - 1, int(round(cx2 * scale + pad_x))))
    ly2 = max(ly1 + 1, min(canvas_size - 1, int(round(cy2 * scale + pad_y))))
    draw = ImageDraw.Draw(view_h)
    draw.rectangle([lx1, ly1, lx2, ly2], outline=(0, 255, 255), width=2)

    return view_g, view_l, view_h


def build_pure_visual_3view_prompt() -> str:
    """Pure 3-view prompt with ZERO upstream scalar or conflict-direction leakage."""
    return (
        "Image 1 (Global): Full image.\n"
        "Image 2 (Local Crop): High-resolution crop of the most suspicious local region (marked by the cyan box in Image 3).\n"
        "Image 3 (Physical Heatmap Overlay): Noise-residual anomaly intensity (orange/red = stronger anomaly) with the cyan crop box.\n\n"
        "Verification guide:\n"
        "1. Distinguish false physical peaks on natural high-frequency textures (foliage, text, brick, fabric, sharp edges) from true splicing/copy-move boundary or noise inconsistencies inside the crop.\n"
        "2. For localized generative/diffusion edits, physical signals may be weak; check the crop closely for subtle lighting, geometry, texture, or blending artifacts.\n"
        "3. For small localized manipulations, verify whether the highlighted region corresponds to an actual pasted, removed, or altered object boundary.\n\n"
        "Based strictly on the visual evidence across all three views, is this image real or fake? "
        "Output strictly <answer>real</answer> or <answer>fake</answer>."
    )


def build_desensitized_user_prompt(
    rgb_pred: bool,
    a_tilde: float,
    b_tilde: float,
    m_max: float,
    area_gt05: float,
    delta: Optional[float],
    crop_source: str,
) -> str:
    conflict = "RGB=FAKE vs Phys=REAL" if rgb_pred else "RGB=REAL vs Phys=FAKE"
    a_c = max(-6.0, min(6.0, float(a_tilde)))
    b_c = max(-6.0, min(6.0, float(b_tilde)))
    delta_s = "NA" if delta is None else f"{delta:+.3f}"
    roi_desc = {
        "rgb_box": "the semantic RGB detector's proposed tampered region",
        "phys_peak": "the physical detector's highest-energy anomaly peak",
        "center70": "the central 70% region (no localized box/peak)",
    }[crop_source]
    return (
        "Image 1 (Global): Full image.\n"
        f"Image 2 (Local Crop): High-resolution crop around {roi_desc} (marked by the cyan box in Image 3).\n"
        "Image 3 (Physical Heatmap Overlay): Noise-residual anomaly intensity (orange/red = stronger anomaly) with the cyan crop box.\n\n"
        "Detector signals (scale-aligned logits, positive = FAKE, negative = REAL):\n"
        f"- Conflict: {conflict}\n"
        f"- Semantic RGB score (a): {a_c:+.2f}\n"
        f"- Physical noise score (b): {b_c:+.2f}\n"
        f"- Physical peak max (m_max): {m_max:.3f}\n"
        f"- Physical high-anomaly area (area_gt05): {area_gt05:.4f}\n"
        f"- Box-vs-background physical contrast (delta): {delta_s}\n\n"
        "Verification guide:\n"
        "1. Distinguish false physical peaks on natural high-frequency textures (foliage, text, brick, fabric, sharp edges) from true splicing/copy-move boundary or noise inconsistencies inside the crop.\n"
        "2. For localized generative/diffusion edits, physical signals may be weak; check the crop closely for subtle lighting, geometry, texture, or blending artifacts.\n"
        "3. For small localized manipulations missed globally by RGB, verify whether the physical peak aligns with an actual pasted/altered object boundary.\n\n"
        "Based on all visual evidence and signals, is this image real or fake? "
        "Output strictly <answer>real</answer> or <answer>fake</answer>."
    )


def render_local_crop_only(native_path: str, crop_xyxy: Sequence[int], canvas_size: int = 832) -> Image.Image:
    with Image.open(native_path) as im:
        im_rgb = im.convert("RGB")
        cx1, cy1, cx2, cy2 = [int(v) for v in crop_xyxy]
        crop_im = im_rgb.crop((cx1, cy1, cx2, cy2))
        view_l, _ = letterbox_rgb(crop_im, canvas_size)
    return view_l


def eval_full_flow(
    all_rows: List[Dict[str, Any]],
    scores: np.ndarray,
    preds: np.ndarray,
    ds_order: List[str],
) -> Dict[str, Any]:
    by_ds: Dict[str, List[int]] = {}
    for i, r in enumerate(all_rows):
        by_ds.setdefault(r["dataset"], []).append(i)
    per_ds: Dict[str, Dict[str, Any]] = {}
    for ds in ds_order:
        idxs = by_ds.get(ds, [])
        if not idxs:
            continue
        gts = [all_rows[i]["gt_fake"] for i in idxs]
        per_ds[ds] = compute_image_metrics(gts, probs=scores[idxs].tolist(), preds=preds[idxs].tolist())
    all_agg = aggregate_suite(per_ds, ds_order)
    bal_ds = [d for d in ds_order if d in per_ds and per_ds[d].get("FPR") is not None]
    all_bal = aggregate_suite(per_ds, bal_ds)
    c7 = aggregate_suite(per_ds, CLASSIC7)
    nc1 = aggregate_suite(per_ds, NON_CASIA1_6)
    c6 = aggregate_suite(per_ds, CLASSIC6_BAL)
    t6 = aggregate_suite(per_ds, TRADITIONAL_6)
    cg = per_ds.get("cocoglide", {})
    dis_idxs = [i for i, r in enumerate(all_rows) if r["is_disagreement"]]
    dis_acc = float(np.mean([bool(preds[i]) == all_rows[i]["gt_fake"] for i in dis_idxs])) if dis_idxs else 0.0
    w2r = sum(1 for i in dis_idxs if (all_rows[i]["aligned_pred"] != all_rows[i]["gt_fake"]) and (bool(preds[i]) == all_rows[i]["gt_fake"]))
    r2w = sum(1 for i in dis_idxs if (all_rows[i]["aligned_pred"] == all_rows[i]["gt_fake"]) and (bool(preds[i]) != all_rows[i]["gt_fake"]))
    return {
        "all_w_acc": all_agg.get("W_ACC"),
        "all_macro_fpr": all_bal.get("Macro_FPR"),
        "all_macro_auroc": all_bal.get("Macro_AUROC"),
        "c7_w_acc": c7.get("W_ACC"),
        "nc1_w_acc": nc1.get("W_ACC"),
        "c6_macro_fpr": c6.get("Macro_FPR"),
        "c6_macro_auroc": c6.get("Macro_AUROC"),
        "trad6_w_acc": t6.get("W_ACC"),
        "cocoglide_acc": cg.get("ACC"),
        "cocoglide_fpr": cg.get("FPR"),
        "cocoglide_fnr": cg.get("FNR"),
        "disagreement_acc": round(dis_acc, 4),
        "wrong_to_right": int(w2r),
        "right_to_wrong": int(r2w),
        "net_flips": int(w2r - r2w),
        "per_dataset": per_ds,
    }


def run_hf_arbiter_prefill(
    model_path: str,
    dis_items: List[Dict[str, Any]],
    canvas_size: int,
    batch_size: int,
    adapter_path: str = "",
    verify_batch_n: int = 0,
    prompt_mode: str = "pure_visual_3view",
) -> List[Dict[str, Any]]:
    max_px = 1003520 if canvas_size >= 800 else 262144
    os.environ["MAX_PIXELS"] = str(max_px)
    is_single_local = prompt_mode == "single_view_local_native"

    from transformers import AutoProcessor

    try:
        from transformers import AutoModelForImageTextToText as AutoVLMModel
    except ImportError:
        from transformers import AutoModelForVision2Seq as AutoVLMModel

    t0 = time.time()
    processor = AutoProcessor.from_pretrained(model_path, trust_remote_code=True)
    if hasattr(processor, "image_processor"):
        processor.image_processor.max_pixels = max_px
    processor.tokenizer.padding_side = "left"
    if processor.tokenizer.pad_token_id is None:
        processor.tokenizer.pad_token = processor.tokenizer.eos_token

    fake_ids = processor.tokenizer.encode("fake", add_special_tokens=False)
    real_ids = processor.tokenizer.encode("real", add_special_tokens=False)
    assert len(fake_ids) == 1 and len(real_ids) == 1
    fake_id, real_id = fake_ids[0], real_ids[0]

    n_views = 1 if is_single_local else 3
    print(
        f"[Arbiter HF] model={model_path} adapter={adapter_path or 'NONE'} mode={prompt_mode} "
        f"canvas={canvas_size}x{canvas_size}x{n_views} MAX_PIXELS={max_px} n_dis={len(dis_items)} "
        f"bs={batch_size} fake_id={fake_id} real_id={real_id}",
        flush=True,
    )

    model = AutoVLMModel.from_pretrained(
        model_path,
        torch_dtype=torch.bfloat16,
        attn_implementation="sdpa",
        device_map="auto",
        trust_remote_code=True,
    )
    if adapter_path:
        from peft import PeftModel

        # Keep live fp32 PEFT adapter under bf16 autocast to match train-time LOSO eval bit-for-bit
        # and prevent bf16 merge truncation of small LoRA deltas ([M1-P0-2] lesson).
        model = PeftModel.from_pretrained(model, adapter_path)
    model.eval()

    def _build_prompt(user_text: str) -> str:
        if is_single_local:
            msgs = [
                {"role": "system", "content": NATIVE_AGENT_RGB_SYSTEM_PROMPT},
                {
                    "role": "user",
                    "content": [
                        {"type": "image"},
                        {"type": "text", "text": user_text},
                    ],
                },
            ]
        else:
            msgs = [
                {"role": "system", "content": ARBITER_SYSTEM_PROMPT},
                {
                    "role": "user",
                    "content": [
                        {"type": "image"},
                        {"type": "image"},
                        {"type": "image"},
                        {"type": "text", "text": user_text},
                    ],
                },
            ]
        return processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True) + "<answer>"

    def _score_batch(batch: List[Dict[str, Any]]) -> Tuple[np.ndarray, np.ndarray, np.ndarray, List[str]]:
        texts: List[str] = []
        images: List[Image.Image] = []
        for item in batch:
            if is_single_local:
                vl = render_local_crop_only(item["native_path"], item["crop_xyxy"], canvas_size=canvas_size)
                texts.append(_build_prompt(item["user_prompt"]))
                images.append(vl)
            else:
                vg, vl, vh = render_3views(item["native_path"], item["pm832_lb_path"], item["crop_xyxy"], canvas_size=canvas_size)
                texts.append(_build_prompt(item["user_prompt"]))
                images.extend([vg, vl, vh])
        inputs = processor(text=texts, images=images, padding=True, return_tensors="pt")
        inputs = inputs.to(model.device, non_blocking=True)
        with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            outputs = model(**inputs, use_cache=False, logits_to_keep=1)
            last_logits = outputs.logits[:, -1, :].float()
        lf = last_logits[:, fake_id].cpu().numpy()
        lr = last_logits[:, real_id].cpu().numpy()
        top1_ids = torch.argmax(last_logits, dim=-1).cpu().tolist()
        top1_toks = [processor.tokenizer.decode([tid]) for tid in top1_ids]
        return lf, lr, np.asarray(top1_ids, dtype=np.int64), top1_toks

    # Optional bs>1 vs bs=1 numerical consistency check (plan Section 3.3)
    if verify_batch_n > 0 and batch_size > 1 and len(dis_items) >= 2:
        check_items = dis_items[: min(verify_batch_n, len(dis_items))]
        z_bs1 = []
        for x in check_items:
            lf1, lr1, _, _ = _score_batch([x])
            z_bs1.append(float(lf1[0] - lr1[0]))
        z_bsn = []
        for s in range(0, len(check_items), batch_size):
            lfn, lrn, _, _ = _score_batch(check_items[s : s + batch_size])
            z_bsn.extend((lfn - lrn).tolist())
        diffs = [abs(a - b) for a, b in zip(z_bs1, z_bsn)]
        flips = sum(1 for a, b in zip(z_bs1, z_bsn) if (a > 0) != (b > 0))
        print(
            f"[BATCH CONSISTENCY] n={len(check_items)} bs={batch_size} vs bs=1: "
            f"max_abs_diff={max(diffs):.5f}, mean_abs_diff={float(np.mean(diffs)):.5f}, sign_flips={flips}/{len(check_items)}",
            flush=True,
        )

    # Background prefetch producer overlapping 3-view rendering + CPU tokenization with GPU prefill
    prefetch_q: "queue.Queue[Optional[Tuple[List[Dict[str, Any]], Any, Optional[BaseException]]]]" = queue.Queue(maxsize=2)
    stop_evt = threading.Event()

    def _producer() -> None:
        try:
            for start in range(0, len(dis_items), batch_size):
                if stop_evt.is_set():
                    break
                batch = dis_items[start : start + batch_size]
                texts: List[str] = []
                images: List[Image.Image] = []
                for item in batch:
                    if is_single_local:
                        vl = render_local_crop_only(item["native_path"], item["crop_xyxy"], canvas_size=canvas_size)
                        texts.append(_build_prompt(item["user_prompt"]))
                        images.append(vl)
                    else:
                        vg, vl, vh = render_3views(item["native_path"], item["pm832_lb_path"], item["crop_xyxy"], canvas_size=canvas_size)
                        texts.append(_build_prompt(item["user_prompt"]))
                        images.extend([vg, vl, vh])
                inputs = processor(text=texts, images=images, padding=True, return_tensors="pt")
                prefetch_q.put((batch, inputs, None))
        except BaseException as exc:  # noqa: BLE001
            prefetch_q.put(([], None, exc))
        finally:
            prefetch_q.put(None)

    prod = threading.Thread(target=_producer, daemon=True)
    prod.start()

    results: List[Dict[str, Any]] = []
    top1_hits = 0
    top1_counter: Dict[str, int] = {}
    n_batches = (len(dis_items) + batch_size - 1) // batch_size

    torch.cuda.reset_peak_memory_stats()
    try:
        with tqdm(total=n_batches, desc=f"Arbiter {canvas_size}x3") as pbar:
            while True:
                pkt = prefetch_q.get()
                if pkt is None:
                    break
                batch, inputs, err = pkt
                if err is not None:
                    raise err
                inputs = inputs.to(model.device, non_blocking=True)
                with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    outputs = model(**inputs, use_cache=False, logits_to_keep=1)
                    last_logits = outputs.logits[:, -1, :].float()
                for i, item in enumerate(batch):
                    lf = float(last_logits[i, fake_id].item())
                    lr = float(last_logits[i, real_id].item())
                    z_arb = lf - lr
                    tid = int(torch.argmax(last_logits[i]).item())
                    tok = processor.tokenizer.decode([tid])
                    is_hit = tid in (fake_id, real_id)
                    top1_hits += int(is_hit)
                    top1_counter[tok] = top1_counter.get(tok, 0) + 1
                    results.append(
                        {
                            "idx": item["idx"],
                            "dataset": item["dataset"],
                            "gt_fake": item["gt_fake"],
                            "crop_source": item["crop_source"],
                            "crop_xyxy": item["crop_xyxy"],
                            "delta": item["delta"],
                            "z_arb": round(z_arb, 6),
                            "p_arb": round(sigmoid(z_arb), 6),
                            "logit_fake": round(lf, 6),
                            "logit_real": round(lr, 6),
                            "top1_token": tok,
                            "top1_is_real_or_fake": is_hit,
                        }
                    )
                pbar.update(1)
    finally:
        stop_evt.set()
        prod.join(timeout=5.0)
        peak_gb = torch.cuda.max_memory_allocated() / (1024 ** 3)
        del model
        torch.cuda.empty_cache()

    top_toks = sorted(top1_counter.items(), key=lambda kv: kv[1], reverse=True)[:8]
    print(
        f"[Arbiter HF DONE] n={len(results)} wall={time.time()-t0:.1f}s peak_alloc={peak_gb:.2f}GiB "
        f"top1_real_or_fake={top1_hits}/{len(results)} ({top1_hits/max(1,len(results))*100:.2f}%) "
        f"top_tokens={top_toks}",
        flush=True,
    )
    return results


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-path", required=True)
    ap.add_argument("--adapter-path", default="")
    ap.add_argument("--rgb-json", required=True)
    ap.add_argument("--phys-json", required=True)
    ap.add_argument("--manifest", default=str(STEP0_ROOT / "classic7_manifest.json"))
    ap.add_argument("--tag", required=True)
    ap.add_argument(
        "--prompt-mode",
        choices=["pure_visual_3view", "single_view_local_native", "legacy_6scalar"],
        default="pure_visual_3view",
    )
    ap.add_argument("--canvas-size", type=int, choices=[832, 512], default=832)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--std-rgb", type=float, default=0.0)
    ap.add_argument("--std-phys", type=float, default=0.0)
    ap.add_argument("--verify-batch-n", type=int, default=50)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out-dir", default=str(STEP4_ROOT / "runs"))
    args = ap.parse_args()

    rgb_recs = {r["idx"]: r for r in json.loads(Path(args.rgb_json).read_text(encoding="utf-8"))}
    phys_recs = {r["idx"]: r for r in json.loads(Path(args.phys_json).read_text(encoding="utf-8"))}
    manifest = json.loads(Path(args.manifest).read_text(encoding="utf-8"))
    ds_order = list(dict.fromkeys(r["dataset"] for r in manifest))

    zr_all = np.asarray([float(rgb_recs[m["idx"]]["z_rgb_exact"]) for m in manifest], dtype=np.float64)
    zp_all = np.asarray([float(phys_recs[m["idx"]]["z_mmf_v1"]) for m in manifest], dtype=np.float64)
    std_rgb = float(args.std_rgb) if args.std_rgb > 0 else float(np.std(zr_all))
    std_phys = float(args.std_phys) if args.std_phys > 0 else float(np.std(zp_all))

    all_rows: List[Dict[str, Any]] = []
    dis_items: List[Dict[str, Any]] = []
    for m in manifest:
        idx = m["idx"]
        rr, pr = rgb_recs[idx], phys_recs[idx]
        zr = float(rr["z_rgb_exact"])
        zp = float(pr["z_mmf_v1"])
        a = zr / std_rgb
        b = zp / std_phys
        z_sum = a + b
        rp = zr > 0.0
        pp = zp > 0.0
        is_dis = rp != pp
        all_rows.append(
            {
                "idx": idx,
                "dataset": m["dataset"],
                "gt_fake": bool(m["gt_fake"]),
                "is_disagreement": is_dis,
                "a": a,
                "b": b,
                "z_sum": z_sum,
                "aligned_score": float(0.5 * sigmoid(a) + 0.5 * sigmoid(b)),
                "aligned_pred": bool(z_sum > 0.0),
            }
        )
        if is_dis:
            crop_xyxy, crop_source, delta = compute_crop_and_delta_mode(rp, rr, pr, int(m["orig_w"]), int(m["orig_h"]))
            if args.prompt_mode == "pure_visual_3view":
                prompt = build_pure_visual_3view_prompt()
            elif args.prompt_mode == "single_view_local_native":
                prompt = NATIVE_AGENT_RGB_USER_PROMPT
            else:
                prompt = build_desensitized_user_prompt(
                    rgb_pred=rp,
                    a_tilde=a,
                    b_tilde=b,
                    m_max=float(pr["m_max"]),
                    area_gt05=float(pr["area_gt05"]),
                    delta=delta,
                    crop_source=crop_source,
                )
            dis_items.append(
                {
                    "idx": idx,
                    "dataset": m["dataset"],
                    "gt_fake": bool(m["gt_fake"]),
                    "native_path": m["native_path"],
                    "pm832_lb_path": pr["pm832_lb_path"],
                    "crop_xyxy": crop_xyxy,
                    "crop_source": crop_source,
                    "delta": delta,
                    "user_prompt": prompt,
                }
            )

    if args.limit > 0:
        dis_items = dis_items[: args.limit]

    out_dir = Path(args.out_dir) / f"{args.tag}_c{args.canvas_size}"
    out_dir.mkdir(parents=True, exist_ok=True)
    preds_path = out_dir / "arbiter_disagreement_preds.json"

    if preds_path.is_file() and args.limit == 0:
        arb_preds = json.loads(preds_path.read_text(encoding="utf-8"))
        print(f"[CACHE] Reusing {len(arb_preds)} arbiter predictions from {preds_path}", flush=True)
    else:
        arb_preds = run_hf_arbiter_prefill(
            model_path=args.model_path,
            dis_items=dis_items,
            canvas_size=args.canvas_size,
            batch_size=args.batch_size,
            adapter_path=args.adapter_path,
            verify_batch_n=args.verify_batch_n,
            prompt_mode=args.prompt_mode,
        )
        save_json(preds_path, arb_preds)

    if args.limit > 0:
        print(f"[LIMIT={args.limit}] Saved partial arbiter outputs -> {preds_path}", flush=True)
        return

    arb_by = {r["idx"]: r for r in arb_preds}
    dis_rows = [r for r in all_rows if r["is_disagreement"]]
    z_arb_arr = np.asarray([arb_by[r["idx"]]["z_arb"] for r in dis_rows], dtype=np.float64)
    b_unif = float(np.mean(z_arb_arr))
    s_arb = max(1e-6, float(np.std(z_arb_arr)))

    # Conditional AUROC / ACC on Aligned-WRONG vs Aligned-RIGHT (red-team core diagnostic)
    dis_gts = [r["gt_fake"] for r in dis_rows]
    dis_m = compute_image_metrics(dis_gts, probs=[sigmoid(z) for z in z_arb_arr.tolist()], preds=(z_arb_arr > 0).tolist())

    wrong_mask = [r["aligned_pred"] != r["gt_fake"] for r in dis_rows]
    right_mask = [r["aligned_pred"] == r["gt_fake"] for r in dis_rows]
    w_gts = [r["gt_fake"] for r, m in zip(dis_rows, wrong_mask) if m]
    w_zs = [arb_by[r["idx"]]["z_arb"] for r, m in zip(dis_rows, wrong_mask) if m]
    r_gts = [r["gt_fake"] for r, m in zip(dis_rows, right_mask) if m]
    r_zs = [arb_by[r["idx"]]["z_arb"] for r, m in zip(dis_rows, right_mask) if m]
    wrong_m = compute_image_metrics(w_gts, probs=[sigmoid(z) for z in w_zs], preds=[z > 0 for z in w_zs]) if w_gts else {}
    right_m = compute_image_metrics(r_gts, probs=[sigmoid(z) for z in r_zs], preds=[z > 0 for z in r_zs]) if r_gts else {}

    # [P0-EVAL-1 FIX] Unified logit-scale probability sigmoid(z_sum) so agreement & disagreement scores share one monotonic scale
    z_sum_arr = np.asarray([r["z_sum"] for r in all_rows], dtype=np.float64)
    base_scores = np.asarray([sigmoid(float(z)) for z in z_sum_arr], dtype=np.float64)
    base_preds = np.asarray([r["aligned_pred"] for r in all_rows], dtype=bool)

    summary_rows: Dict[str, Any] = {
        "Aligned_0.5_0.5 (Baseline)": eval_full_flow(all_rows, base_scores, base_preds, ds_order),
    }

    # Hard Override (raw z_arb > 0, and unsupervised-centered z_arb - mean > 0) + Guard Band |z_sum| < 1.2
    for label, bias, guard in [
        ("Hard Override (raw z_arb > 0)", 0.0, None),
        ("Hard Override (raw + guard |z_sum|<1.2)", 0.0, 1.2),
        ("Hard Override (mean-centered)", b_unif, None),
        ("Hard Override (mean-centered + guard |z_sum|<1.2)", b_unif, 1.2),
    ]:
        sc = base_scores.copy()
        pr = base_preds.copy()
        for i, r in enumerate(all_rows):
            if not r["is_disagreement"]:
                continue
            if guard is not None and abs(z_sum_arr[i]) >= guard:
                continue
            za = arb_by[r["idx"]]["z_arb"] - bias
            sc[i] = sigmoid(za)
            pr[i] = za > 0.0
        summary_rows[label] = eval_full_flow(all_rows, sc, pr, ds_order)

    # Direct Isomorphic Residual (P0-3: zero b/sigma post-processing): z_final = z_sum + gamma * z_arb
    for gamma in (0.15, 0.3, 0.5, 0.8):
        sc = base_scores.copy()
        pr = base_preds.copy()
        for i, r in enumerate(all_rows):
            if not r["is_disagreement"]:
                continue
            zf = z_sum_arr[i] + gamma * arb_by[r["idx"]]["z_arb"]
            sc[i] = sigmoid(zf)
            pr[i] = zf > 0.0
        summary_rows[f"DirectRes (z_sum + {gamma}*z_arb)"] = eval_full_flow(all_rows, sc, pr, ds_order)

    # Standardized Residual Logit Arbitration: z_final = z_sum + gamma * (z_arb - b) / std(z_arb)
    for b_tag, bias in [("raw_b0", 0.0), ("centered_bmean", b_unif)]:
        for gamma in (0.3, 0.5, 0.8, 1.0, 1.5):
            sc = base_scores.copy()
            pr = base_preds.copy()
            for i, r in enumerate(all_rows):
                if not r["is_disagreement"]:
                    continue
                zf = z_sum_arr[i] + gamma * (arb_by[r["idx"]]["z_arb"] - bias) / s_arb
                sc[i] = sigmoid(zf)
                pr[i] = zf > 0.0
            summary_rows[f"Residual ({b_tag}, gamma={gamma})"] = eval_full_flow(all_rows, sc, pr, ds_order)

    report = {
        "tag": args.tag,
        "prompt_mode": args.prompt_mode,
        "canvas_size": args.canvas_size,
        "model_path": args.model_path,
        "adapter_path": args.adapter_path,
        "std_rgb": round(std_rgb, 4),
        "std_phys": round(std_phys, 4),
        "n_total": len(all_rows),
        "n_disagreements": len(arb_preds),
        "z_arb_stats": {
            "mean": round(b_unif, 4),
            "std": round(s_arb, 4),
            "disagreement_raw_acc": dis_m["ACC"],
            "disagreement_auroc": dis_m["AUROC"],
            "disagreement_fpr": dis_m["FPR"],
            "disagreement_fnr": dis_m["FNR"],
            "aligned_wrong_n": len(w_gts),
            "aligned_wrong_auroc": wrong_m.get("AUROC"),
            "aligned_wrong_raw_acc": wrong_m.get("ACC"),
            "aligned_right_n": len(r_gts),
            "aligned_right_auroc": right_m.get("AUROC"),
            "aligned_right_raw_acc": right_m.get("ACC"),
        },
        "methods": summary_rows,
    }
    save_json(out_dir / "arbiter_summary.json", report)

    base_acc = summary_rows["Aligned_0.5_0.5 (Baseline)"]["all_w_acc"]
    lines = [
        f"# Agent-Arbiter Eval [{args.tag}] (`{args.prompt_mode}`, `{args.canvas_size}`, N={len(all_rows)}, D={len(arb_preds)})",
        "",
        f"- `z_arb` on D: mean={b_unif:+.3f}, std={s_arb:.3f}, raw ACC={dis_m['ACC']*100:.2f}%, **AUROC={dis_m['AUROC']:.4f}** (FPR={dis_m['FPR']*100:.2f}%, FNR={dis_m['FNR']*100:.2f}%)",
        f"- **Aligned-WRONG (n={len(w_gts)})**: AUROC={wrong_m.get('AUROC')}, raw ACC={(wrong_m.get('ACC') or 0)*100:.2f}% | **Aligned-RIGHT (n={len(r_gts)})**: AUROC={right_m.get('AUROC')}, raw ACC={(right_m.get('ACC') or 0)*100:.2f}%",
        "",
        "| Method | Suite W_ACC | vs Aligned | Net Flips (W2R/R2W) | Non-CASIA1 W_ACC | C6 Macro FPR | C6 AUROC | Trad-6 W_ACC | CocoGlide ACC | DisACC |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for name, m in summary_rows.items():
        cg = f"{m['cocoglide_acc']*100:.2f}%" if m.get("cocoglide_acc") is not None else "-"
        nc1_s = f"{m['nc1_w_acc']*100:.2f}%" if m.get("nc1_w_acc") is not None else "-"
        fpr_s = f"{m['c6_macro_fpr']*100:.2f}%" if m.get("c6_macro_fpr") is not None else "-"
        auc_s = f"{m['c6_macro_auroc']:.4f}" if m.get("c6_macro_auroc") is not None else "-"
        t6_s = f"{m['trad6_w_acc']*100:.2f}%" if m.get("trad6_w_acc") is not None else "-"
        flips_s = f"{m['net_flips']:+d} ({m['wrong_to_right']}/{m['right_to_wrong']})"
        lines.append(
            f"| {name} | **{m['all_w_acc']*100:.2f}%** | {(m['all_w_acc']-base_acc)*100:+.2f}% | "
            f"{flips_s} | {nc1_s} | {fpr_s} | {auc_s} | {t6_s} | {cg} | {m['disagreement_acc']*100:.2f}% |"
        )
    md = "\n".join(lines) + "\n"
    (out_dir / "arbiter_summary.md").write_text(md, encoding="utf-8")
    print("\n" + md, flush=True)


if __name__ == "__main__":
    main()

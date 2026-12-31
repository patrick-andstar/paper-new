#!/usr/bin/env python3
"""Frozen official MMFusion v1 native-resolution evaluation (Phase 1 & Phase 2 unified).

Features:
  - Exact e012 native-resolution inference with zero resizing and 1024x1024 tiling fallback (>3.52 MP).
  - Supports --tile-agg {max, top2_mean} and logs per-tile dets for large-image stress tests (e.g. NIST16 12-24MP).
  - Computes spatial stats AND native-resolution top-1 connected-component integrated-energy ROI (peak_roi_xyxy)
    BEFORE any downsampling.
  - Saves both:
      1) pm128 (.npy, 128x128 warped) for backward-compatible box_contrast in audit_dual_branch_quadrants.py
      2) pm832_lb (.png, 832x832 letterboxed uint8 lossless PNG) for 1:1 zero-upsampling View 3 (H) overlay
         rendering in Agent-Arbiter (supports both 832x832 primary and 512x512 downscaled fallback).
  - Supports custom --manifest / --suite-tag for full 9-bench (NIST16 + SID-Set) and Classic-7 cache refresh.
"""

from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch
import torch.nn.functional as F
import torchvision.transforms.functional as TF
from PIL import Image, ImageFile
from tqdm import tqdm

ImageFile.LOAD_TRUNCATED_IMAGES = True
Image.MAX_IMAGE_PIXELS = None

CLEAN_ROOT = Path("/root/autodl-tmp/dr_foagent_clean")
STEP0_ROOT = CLEAN_ROOT / "step0_anchors"
MMF_ROOT = Path("/root/autodl-tmp/mmfusion_expert/MMFusion-IML")
MMF_V1_CKPT = Path("/root/autodl-tmp/mmfusion_expert/ckpt/early_fusion_detection.pth")
E012_SUMMARY_PATH = Path("/root/autodl-tmp/e012_9bench/e012_phys_summary.json")

sys.path.insert(0, str(CLEAN_ROOT / "common"))
sys.path.insert(0, str(MMF_ROOT))

from configs.cmnext_init_cfg import _C as mmf_cfg, update_config  # noqa: E402
from metrics_and_io import (  # noqa: E402
    CLASSIC7,
    SENTINEL800,
    aggregate_suite,
    compute_image_metrics,
    format_metrics_table,
    save_json,
    sigmoid,
)
from models.cmnext_conf import CMNeXtWithConf  # noqa: E402
from models.modal_extract import ModalitiesExtractor  # noqa: E402


def load_mmf_v1(device: str = "cuda"):
    cfg = update_config(mmf_cfg.clone(), str(MMF_ROOT / "experiments/ec_example_phase2.yaml"))
    cfg.defrost()
    cfg.MODEL.PRETRAINED = ""
    cfg.MODEL.NP_WEIGHTS = ""
    cfg.freeze()
    modal_extractor = ModalitiesExtractor(cfg.MODEL.MODALS[1:], None)
    model = CMNeXtWithConf(cfg.MODEL)
    ckpt = torch.load(str(MMF_V1_CKPT), map_location="cpu", weights_only=False)
    model.load_state_dict(ckpt["state_dict"], strict=True)
    modal_extractor.load_state_dict(ckpt["extractor_state_dict"], strict=True)
    modal_extractor.to(device).eval()
    model.to(device).eval()
    return modal_extractor, model


def letterbox_params(w: int, h: int, target: int = 832) -> Tuple[float, int, int, int, int]:
    scale = min(target / float(w), target / float(h))
    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))
    pad_x = (target - new_w) // 2
    pad_y = (target - new_h) // 2
    return scale, new_w, new_h, pad_x, pad_y


def save_letterbox_pm832_png(pm: np.ndarray, dst: Path, target: int = 832) -> None:
    """Save native probability map [0,1] into an aspect-ratio-preserving letterboxed 832x832 uint8 PNG."""
    h0, w0 = pm.shape[:2]
    _, new_w, new_h, pad_x, pad_y = letterbox_params(w0, h0, target=target)
    interp = cv2.INTER_AREA if (new_w < w0 or new_h < h0) else cv2.INTER_LINEAR
    resized = cv2.resize(pm, (new_w, new_h), interpolation=interp)
    u8 = np.clip(np.round(resized * 255.0), 0, 255).astype(np.uint8)
    canvas = np.zeros((target, target), dtype=np.uint8)
    canvas[pad_y : pad_y + new_h, pad_x : pad_x + new_w] = u8
    dst.parent.mkdir(parents=True, exist_ok=True)
    ok = cv2.imwrite(str(dst), canvas, [cv2.IMWRITE_PNG_COMPRESSION, 6])
    if not ok:
        raise RuntimeError(f"Failed to write pm832 PNG: {dst}")


def compute_peak_roi_xyxy(pm: np.ndarray) -> Dict[str, Any]:
    """Native-resolution 8-connected integrated-energy top-1 physical peak ROI (plan Section 3.2)."""
    h0, w0 = pm.shape[:2]
    ms = cv2.GaussianBlur(pm.astype(np.float32), (3, 3), 0)
    ms_max = float(ms.max())
    if ms_max < 0.25:
        return {
            "peak_roi_xyxy": None,
            "peak_roi_area_frac": 0.0,
            "peak_roi_energy": 0.0,
        }
    thr = max(0.50, 0.60 * ms_max)
    bw = (ms >= thr).astype(np.uint8)
    n_labels, labels, stats, _ = cv2.connectedComponentsWithStats(bw, connectivity=8)
    if n_labels <= 1:
        return {
            "peak_roi_xyxy": None,
            "peak_roi_area_frac": 0.0,
            "peak_roi_energy": 0.0,
        }
    energies = np.bincount(labels.ravel(), weights=ms.ravel(), minlength=n_labels)[1:]
    best_idx = int(np.argmax(energies))
    best_lbl = best_idx + 1
    x1 = int(stats[best_lbl, cv2.CC_STAT_LEFT])
    y1 = int(stats[best_lbl, cv2.CC_STAT_TOP])
    bw_w = int(stats[best_lbl, cv2.CC_STAT_WIDTH])
    bw_h = int(stats[best_lbl, cv2.CC_STAT_HEIGHT])
    x2 = min(w0, x1 + bw_w)
    y2 = min(h0, y1 + bw_h)
    area_frac = float((bw_w * bw_h) / max(1, w0 * h0))
    return {
        "peak_roi_xyxy": [x1, y1, x2, y2],
        "peak_roi_area_frac": round(area_frac, 5),
        "peak_roi_energy": round(float(energies[best_idx]), 3),
    }


def aggregate_tile_dets(tile_dets: List[float], mode: str = "max") -> float:
    if not tile_dets:
        return 0.0
    if mode == "top2_mean" and len(tile_dets) >= 2:
        s = sorted(tile_dets, reverse=True)
        return float(0.5 * (s[0] + s[1]))
    return float(max(tile_dets))


@torch.no_grad()
def _run_mmf_tensor(modal_extractor, model, im_rgb: Image.Image, device: str = "cuda") -> Tuple[np.ndarray, float, bool]:
    w0, h0 = im_rgb.size
    pad_w = (32 - w0 % 32) % 32
    pad_h = (32 - h0 % 32) % 32
    t = TF.to_tensor(im_rgb).unsqueeze(0).to(device)
    if pad_w or pad_h:
        t = F.pad(t, (0, pad_w, 0, pad_h), mode="reflect")
    use_amp = (w0 * h0) > (1800 * 1800)
    with torch.amp.autocast("cuda", enabled=use_amp, dtype=torch.float16):
        modals = modal_extractor(t)
        tn = TF.normalize(t, mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        anom, _, det = model([tn] + modals)
    pm = F.softmax(anom.float(), dim=1)[0, 1, :h0, :w0].cpu().numpy().astype(np.float32)
    det_raw = float(det.float().squeeze().item())
    return pm, det_raw, use_amp


@torch.no_grad()
def run_mmf_native(
    modal_extractor,
    model,
    img_path: str,
    device: str = "cuda",
    tile_agg: str = "max",
) -> Tuple[np.ndarray, float, float, bool, bool, List[float]]:
    """Exact e012 native-resolution inference with zero resizing and lossless 1024x1024 tiling fallback."""
    im_rgb = Image.open(img_path).convert("RGB")
    w0, h0 = im_rgb.size
    if w0 * h0 <= 2200 * 1600:
        try:
            pm, det_raw, use_amp = _run_mmf_tensor(modal_extractor, model, im_rgb, device)
            return pm, det_raw, float(sigmoid(det_raw)), use_amp, False, []
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()

    tile = 1024
    stride = 768
    xs = list(range(0, max(1, w0 - tile + 1), stride))
    ys = list(range(0, max(1, h0 - tile + 1), stride))
    if xs[-1] + tile < w0:
        xs.append(max(0, w0 - tile))
    if ys[-1] + tile < h0:
        ys.append(max(0, h0 - tile))
    acc_pm = np.zeros((h0, w0), dtype=np.float32)
    cnt_pm = np.zeros((h0, w0), dtype=np.float32)
    tile_dets: List[float] = []
    for y in ys:
        y2 = min(h0, y + tile)
        for x in xs:
            x2 = min(w0, x + tile)
            crop = im_rgb.crop((x, y, x2, y2))
            pm_t, det_t, _ = _run_mmf_tensor(modal_extractor, model, crop, device)
            acc_pm[y:y2, x:x2] += pm_t
            cnt_pm[y:y2, x:x2] += 1.0
            tile_dets.append(round(float(det_t), 5))
    pm = acc_pm / np.maximum(cnt_pm, 1.0)
    det_raw = aggregate_tile_dets(tile_dets, mode=tile_agg)
    return pm, det_raw, float(sigmoid(det_raw)), True, True, tile_dets


def compute_native_spatial_stats(pm: np.ndarray) -> Dict[str, float]:
    m_max = float(pm.max())
    m_p95 = float(np.percentile(pm, 95))
    m_mean = float(pm.mean())
    m_med = float(np.median(pm))
    area_gt05 = float((pm >= 0.5).mean())
    peak_to_noise = float(m_max / max(m_med, 1e-4))
    return {
        "m_max": round(m_max, 5),
        "m_p95": round(m_p95, 5),
        "m_mean": round(m_mean, 5),
        "area_gt05": round(area_gt05, 5),
        "peak_to_noise": round(peak_to_noise, 4),
    }


def smoke_largest(
    modal_extractor,
    model,
    manifest: List[Dict[str, Any]],
    k: int,
    authentic_only: bool = False,
) -> None:
    pool = [r for r in manifest if not r["gt_fake"]] if authentic_only else manifest
    top_k = sorted(pool, key=lambda r: r["pixel_area"], reverse=True)[:k]
    label = "authentic-only" if authentic_only else "all"
    print(f"\n[SMOKE] Top-{len(top_k)} largest native images ({label}) peak VRAM & tile-agg stress test:", flush=True)
    peak_alloc_max = 0.0
    peak_res_max = 0.0
    tiled_cnt = 0
    fp_max, fp_top2, n_au = 0, 0, 0
    for rank, rec in enumerate(top_k, 1):
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        t0 = time.time()
        pm, z_max, _, use_amp, tiled, tile_dets = run_mmf_native(modal_extractor, model, rec["native_path"], tile_agg="max")
        z_top2 = aggregate_tile_dets(tile_dets, mode="top2_mean") if tiled else z_max
        roi = compute_peak_roi_xyxy(pm)
        dt = time.time() - t0
        alloc_mb = torch.cuda.max_memory_allocated() / (1024 ** 2)
        res_mb = torch.cuda.max_memory_reserved() / (1024 ** 2)
        peak_alloc_max = max(peak_alloc_max, alloc_mb)
        peak_res_max = max(peak_res_max, res_mb)
        tiled_cnt += int(tiled)
        if not rec["gt_fake"]:
            n_au += 1
            fp_max += int(z_max > 0.0)
            fp_top2 += int(z_top2 > 0.0)
        print(
            f"  #{rank:02d} {rec['dataset']:11s} gt={int(rec['gt_fake'])} {rec['orig_w']:4d}x{rec['orig_h']:4d} "
            f"({rec['pixel_area']/1e6:5.2f}MP) tiles={len(tile_dets):2d} "
            f"z_max={z_max:+.3f} z_top2={z_top2:+.3f} roi={roi['peak_roi_xyxy']} "
            f"alloc={alloc_mb:7.1f}MB t={dt:.2f}s",
            flush=True,
        )
    print(
        f"[SMOKE PASS] 0 OOM! max_alloc={peak_alloc_max:.1f} MB, max_reserved={peak_res_max:.1f} MB, "
        f"tiled={tiled_cnt}/{len(top_k)} | AU FP: max={fp_max}/{n_au}, top2_mean={fp_top2}/{n_au}",
        flush=True,
    )


def eval_manifest(
    modal_extractor,
    model,
    manifest: List[Dict[str, Any]],
    suite_tag: str,
    ds_order: List[str],
    pm128_root: Path,
    pm832_root: Optional[Path],
    per_ds_dir: Path,
    tile_agg: str = "max",
    force_rerun: bool = False,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    per_ds_dir.mkdir(parents=True, exist_ok=True)
    pm128_root.mkdir(parents=True, exist_ok=True)
    if pm832_root is not None:
        pm832_root.mkdir(parents=True, exist_ok=True)

    grouped: Dict[str, List[Dict[str, Any]]] = {}
    for rec in manifest:
        grouped.setdefault(rec["dataset"], []).append(rec)

    all_preds: List[Dict[str, Any]] = []
    per_ds_metrics: Dict[str, Dict[str, Any]] = {}
    total_tiled = 0

    for ds in ds_order:
        if ds not in grouped:
            continue
        ds_out = per_ds_dir / f"{suite_tag}_{ds}.json"
        if ds_out.is_file() and not force_rerun:
            ds_recs = json.loads(ds_out.read_text(encoding="utf-8"))
            print(f"[CACHE] {suite_tag}/{ds}: loaded {len(ds_recs)} cached predictions", flush=True)
        else:
            items = grouped[ds]
            ds_pm128_dir = pm128_root / ds
            ds_pm128_dir.mkdir(parents=True, exist_ok=True)
            ds_pm832_dir = (pm832_root / ds) if pm832_root is not None else None
            if ds_pm832_dir is not None:
                ds_pm832_dir.mkdir(parents=True, exist_ok=True)

            ds_recs = []
            t0 = time.time()
            torch.cuda.reset_peak_memory_stats()
            for rec in tqdm(items, desc=f"MMFv1 {ds}"):
                pm, z_raw, p_raw, use_amp, tiled, tile_dets = run_mmf_native(
                    modal_extractor, model, rec["native_path"], tile_agg=tile_agg
                )
                stats = compute_native_spatial_stats(pm)
                roi = compute_peak_roi_xyxy(pm)

                # 1. Backward-compatible 128x128 warped .npy for audit box_contrast
                pm128 = np.clip(
                    np.round(cv2.resize(pm, (128, 128), interpolation=cv2.INTER_AREA) * 255.0), 0, 255
                ).astype(np.uint8)
                pm128_path = ds_pm128_dir / f"{rec['idx']:06d}.npy"
                np.save(pm128_path, pm128)

                # 2. Native-downsampled 832x832 letterboxed lossless PNG for zero-upsampling View 3 (H)
                pm832_path_str: Optional[str] = None
                if ds_pm832_dir is not None:
                    pm832_path = ds_pm832_dir / f"{rec['idx']:06d}.png"
                    save_letterbox_pm832_png(pm, pm832_path, target=832)
                    pm832_path_str = str(pm832_path)

                row_obj: Dict[str, Any] = {
                    "idx": rec["idx"],
                    "dataset": ds,
                    "gt_fake": bool(rec["gt_fake"]),
                    "native_path": rec["native_path"],
                    "orig_w": rec["orig_w"],
                    "orig_h": rec["orig_h"],
                    "z_mmf_v1": round(z_raw, 6),
                    "p_mmf_v1": round(p_raw, 6),
                    "pred_fake": bool(p_raw >= 0.5),
                    "use_amp": bool(use_amp),
                    "tiled_flag": bool(tiled),
                    "tile_agg": tile_agg,
                    "n_tiles": len(tile_dets) if tiled else 1,
                    "pm128_path": str(pm128_path),
                    **stats,
                    **roi,
                }
                if pm832_path_str is not None:
                    row_obj["pm832_lb_path"] = pm832_path_str
                if tiled:
                    row_obj["z_tile_max"] = round(float(max(tile_dets)), 6)
                    row_obj["z_tile_top2"] = round(aggregate_tile_dets(tile_dets, "top2_mean"), 6)
                ds_recs.append(row_obj)
            wall = time.time() - t0
            peak_mb = torch.cuda.max_memory_allocated() / (1024 ** 2)
            print(f"[DONE] {suite_tag}/{ds}: n={len(ds_recs)} wall={wall:.1f}s peak_alloc={peak_mb:.1f}MB", flush=True)
            save_json(ds_out, ds_recs)

        total_tiled += sum(1 for r in ds_recs if r.get("tiled_flag"))
        all_preds.extend(ds_recs)
        per_ds_metrics[ds] = compute_image_metrics(
            [r["gt_fake"] for r in ds_recs],
            probs=[r["p_mmf_v1"] for r in ds_recs],
        )

    all_preds.sort(key=lambda r: r["idx"])
    summary = {
        "suite": suite_tag,
        "tile_agg": tile_agg,
        "total_n": len(all_preds),
        "total_tiled": total_tiled,
        "per_dataset": per_ds_metrics,
        "weighted": aggregate_suite(per_ds_metrics, ds_order),
    }
    return all_preds, summary


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default="", help="Optional custom manifest JSON (defaults to Classic-7 + Sentinel-800)")
    ap.add_argument("--suite-tag", default="classic7")
    ap.add_argument("--out-dir", default=str(STEP0_ROOT))
    ap.add_argument("--tile-agg", choices=["max", "top2_mean"], default="max")
    ap.add_argument("--smoke-largest", type=int, default=0)
    ap.add_argument("--smoke-authentic-only", action="store_true")
    ap.add_argument("--skip-sentinel", action="store_true")
    ap.add_argument("--save-pm832", action="store_true", help="Save 832x832 letterboxed lossless PNG heatmaps")
    ap.add_argument("--force-rerun", action="store_true")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    manifest_path = Path(args.manifest) if args.manifest else (STEP0_ROOT / "classic7_manifest.json")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    ds_order = list(dict.fromkeys(r["dataset"] for r in manifest))
    if not args.manifest:
        ds_order = CLASSIC7

    print(f"[MMFv1] Loading frozen early_fusion_detection.pth (tile_agg={args.tile_agg}) ...", flush=True)
    modal_extractor, model = load_mmf_v1("cuda")

    if args.smoke_largest > 0:
        smoke_largest(modal_extractor, model, manifest, args.smoke_largest, authentic_only=args.smoke_authentic_only)
        return

    pm832_root = (out_dir / f"mmf_v1_pm832_lb_{args.suite_tag}") if args.save_pm832 else None
    preds, summary = eval_manifest(
        modal_extractor,
        model,
        manifest,
        suite_tag=args.suite_tag,
        ds_order=ds_order,
        pm128_root=out_dir / f"mmf_v1_pm128_{args.suite_tag}" if args.manifest else (STEP0_ROOT / "mmf_v1_pm128"),
        pm832_root=pm832_root,
        per_ds_dir=out_dir / "mmf_v1_per_ds",
        tile_agg=args.tile_agg,
        force_rerun=args.force_rerun,
    )
    save_json(out_dir / f"frozen_mmfusion_v1_{args.suite_tag}.json", preds)
    save_json(out_dir / f"frozen_mmfusion_v1_{args.suite_tag}_summary.json", summary)

    e012_ref = None
    if args.suite_tag == "classic7" and E012_SUMMARY_PATH.is_file():
        raw_e012 = json.loads(E012_SUMMARY_PATH.read_text(encoding="utf-8"))
        e012_ref = {d: raw_e012[d]["mmf_v1"] for d in CLASSIC7 if d in raw_e012 and "mmf_v1" in raw_e012[d]}

    print(
        "\n" + format_metrics_table(f"Frozen MMFusion v1 ({args.suite_tag})", summary["per_dataset"], ds_order, ref_table=e012_ref),
        flush=True,
    )

    if not args.manifest and not args.skip_sentinel:
        s800_path = STEP0_ROOT / "sentinel800_manifest.json"
        if s800_path.is_file():
            s800_manifest = json.loads(s800_path.read_text(encoding="utf-8"))
            s800_preds, s800_summary = eval_manifest(
                modal_extractor,
                model,
                s800_manifest,
                suite_tag="sentinel800",
                ds_order=SENTINEL800,
                pm128_root=STEP0_ROOT / "mmf_v1_pm128_sentinel",
                pm832_root=None,
                per_ds_dir=STEP0_ROOT / "mmf_v1_per_ds",
                tile_agg=args.tile_agg,
                force_rerun=args.force_rerun,
            )
            s800_summary["note"] = "Sentinel-800 samples are HF official 832x PNGs (reference thermometer only)."
            save_json(STEP0_ROOT / "frozen_mmfusion_v1_sentinel800.json", s800_preds)
            save_json(STEP0_ROOT / "frozen_mmfusion_v1_sentinel800_summary.json", s800_summary)
            print("\n" + format_metrics_table("Frozen MMFusion v1 (Sentinel-800, 832x reference)", s800_summary["per_dataset"], SENTINEL800), flush=True)

    del model, modal_extractor
    gc.collect()
    torch.cuda.empty_cache()


if __name__ == "__main__":
    main()

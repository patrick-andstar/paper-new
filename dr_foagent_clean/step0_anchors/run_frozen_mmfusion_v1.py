#!/usr/bin/env python3
"""Frozen official MMFusion v1 native-resolution evaluation (aligned with historical e012)."""

from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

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
def run_mmf_native(modal_extractor, model, img_path: str, device: str = "cuda") -> Tuple[np.ndarray, float, float, bool, bool]:
    """Exact e012 native-resolution inference with zero resizing and lossless 1024x1024 tiling fallback."""
    im_rgb = Image.open(img_path).convert("RGB")
    w0, h0 = im_rgb.size
    if w0 * h0 <= 2200 * 1600:
        try:
            pm, det_raw, use_amp = _run_mmf_tensor(modal_extractor, model, im_rgb, device)
            return pm, det_raw, float(sigmoid(det_raw)), use_amp, False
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
    tile_dets = []
    for y in ys:
        y2 = min(h0, y + tile)
        for x in xs:
            x2 = min(w0, x + tile)
            crop = im_rgb.crop((x, y, x2, y2))
            pm_t, det_t, _ = _run_mmf_tensor(modal_extractor, model, crop, device)
            acc_pm[y:y2, x:x2] += pm_t
            cnt_pm[y:y2, x:x2] += 1.0
            tile_dets.append(det_t)
    pm = acc_pm / np.maximum(cnt_pm, 1.0)
    det_raw = float(max(tile_dets))
    return pm, det_raw, float(sigmoid(det_raw)), True, True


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


def smoke_largest(modal_extractor, model, manifest: List[Dict[str, Any]], k: int) -> None:
    top_k = sorted(manifest, key=lambda r: r["pixel_area"], reverse=True)[:k]
    print(f"\n[SMOKE] Top-{len(top_k)} largest native images peak VRAM stress test:", flush=True)
    peak_alloc_max = 0.0
    peak_res_max = 0.0
    tiled_cnt = 0
    for rank, rec in enumerate(top_k, 1):
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        t0 = time.time()
        pm, z, p, use_amp, tiled = run_mmf_native(modal_extractor, model, rec["native_path"])
        dt = time.time() - t0
        alloc_mb = torch.cuda.max_memory_allocated() / (1024 ** 2)
        res_mb = torch.cuda.max_memory_reserved() / (1024 ** 2)
        peak_alloc_max = max(peak_alloc_max, alloc_mb)
        peak_res_max = max(peak_res_max, res_mb)
        tiled_cnt += int(tiled)
        print(
            f"  #{rank:02d} {rec['dataset']:11s} {rec['orig_w']:4d}x{rec['orig_h']:4d} "
            f"({rec['pixel_area']/1e6:.2f}MP) amp={int(use_amp)} tiled={int(tiled)} "
            f"z={z:+.3f} alloc={alloc_mb:7.1f}MB res={res_mb:7.1f}MB t={dt:.2f}s",
            flush=True,
        )
    print(
        f"[SMOKE PASS] 0 OOM! max_alloc={peak_alloc_max:.1f} MB, max_reserved={peak_res_max:.1f} MB, "
        f"tiled={tiled_cnt}/{len(top_k)}",
        flush=True,
    )


def eval_manifest(
    modal_extractor,
    model,
    manifest: List[Dict[str, Any]],
    suite_tag: str,
    ds_order: List[str],
    pm128_root: Path,
    per_ds_dir: Path,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    per_ds_dir.mkdir(parents=True, exist_ok=True)
    pm128_root.mkdir(parents=True, exist_ok=True)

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
        if ds_out.is_file():
            ds_recs = json.loads(ds_out.read_text(encoding="utf-8"))
            print(f"[CACHE] {suite_tag}/{ds}: loaded {len(ds_recs)} cached predictions", flush=True)
        else:
            items = grouped[ds]
            ds_pm_dir = pm128_root / ds
            ds_pm_dir.mkdir(parents=True, exist_ok=True)
            ds_recs = []
            t0 = time.time()
            torch.cuda.reset_peak_memory_stats()
            for rec in tqdm(items, desc=f"MMFv1 {ds}"):
                pm, z_raw, p_raw, use_amp, tiled = run_mmf_native(modal_extractor, model, rec["native_path"])
                stats = compute_native_spatial_stats(pm)
                # Downsample AFTER native-res stats
                pm128 = np.clip(np.round(cv2.resize(pm, (128, 128), interpolation=cv2.INTER_AREA) * 255.0), 0, 255).astype(np.uint8)
                pm128_path = ds_pm_dir / f"{rec['idx']:05d}.npy"
                np.save(pm128_path, pm128)
                ds_recs.append(
                    {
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
                        "pm128_path": str(pm128_path),
                        **stats,
                    }
                )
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
        "total_n": len(all_preds),
        "total_tiled": total_tiled,
        "per_dataset": per_ds_metrics,
        "weighted": aggregate_suite(per_ds_metrics, ds_order),
    }
    return all_preds, summary


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke-largest", type=int, default=0)
    ap.add_argument("--skip-sentinel", action="store_true")
    args = ap.parse_args()

    c7_path = STEP0_ROOT / "classic7_manifest.json"
    c7_manifest = json.loads(c7_path.read_text(encoding="utf-8"))

    print("[MMFv1] Loading frozen early_fusion_detection.pth ...", flush=True)
    modal_extractor, model = load_mmf_v1("cuda")

    if args.smoke_largest > 0:
        smoke_largest(modal_extractor, model, c7_manifest, args.smoke_largest)
        return

    c7_preds, c7_summary = eval_manifest(
        modal_extractor,
        model,
        c7_manifest,
        suite_tag="classic7",
        ds_order=CLASSIC7,
        pm128_root=STEP0_ROOT / "mmf_v1_pm128",
        per_ds_dir=STEP0_ROOT / "mmf_v1_per_ds",
    )
    save_json(STEP0_ROOT / "frozen_mmfusion_v1_classic7.json", c7_preds)
    save_json(STEP0_ROOT / "frozen_mmfusion_v1_classic7_summary.json", c7_summary)

    # Reconcile against historical e012_phys_summary.json
    e012_ref = None
    if E012_SUMMARY_PATH.is_file():
        raw_e012 = json.loads(E012_SUMMARY_PATH.read_text(encoding="utf-8"))
        e012_ref = {d: raw_e012[d]["mmf_v1"] for d in CLASSIC7 if d in raw_e012 and "mmf_v1" in raw_e012[d]}

    print("\n" + format_metrics_table("Frozen MMFusion v1 (Classic-7 vs historical e012)", c7_summary["per_dataset"], CLASSIC7, ref_table=e012_ref), flush=True)

    s800_path = STEP0_ROOT / "sentinel800_manifest.json"
    if not args.skip_sentinel and s800_path.is_file():
        s800_manifest = json.loads(s800_path.read_text(encoding="utf-8"))
        s800_preds, s800_summary = eval_manifest(
            modal_extractor,
            model,
            s800_manifest,
            suite_tag="sentinel800",
            ds_order=SENTINEL800,
            pm128_root=STEP0_ROOT / "mmf_v1_pm128_sentinel",
            per_ds_dir=STEP0_ROOT / "mmf_v1_per_ds",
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

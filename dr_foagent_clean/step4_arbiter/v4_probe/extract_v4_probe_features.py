#!/usr/bin/env python3
"""Stage-1 Fast GPU Feature & Probe Extractor (P1 + P2 + P3 in ~12-15 min total on RTX 4090D).

Stages (run individually or all together via --stages phys,p1,vlm_4b,vlm_md200):
  1) phys (~2.5 min): Frozen native-res MMFusion v1 forward (unique images only!) extracting:
       - Previously discarded full-res reliability map `conf` & unsaturated `anom_logit`
       - Native Noiseprint++ (1ch), Bayar (3ch), SRM (3ch) ROI-vs-CleanRef contrastive stats (36-d)
       - Native CMNeXt stage-4 4-modal deep feature ROI-vs-CleanRef pooled embeddings (512-d each)
  2) p1 (~4 min): Zero-shot Qwen3-VL-4B-Instruct SRCV dual-order antisymmetric debiasing probe:
       - Compares single-patch z_single vs paired dual-order z_fwd=f(sus,ref), z_rev=f(ref,sus),
         z_sym=0.5*(z_fwd-z_rev) on GRIP + AutoSplice-100 + DSO-57 + Korus-48 + Coverage-24 + SID-P1-149
       - Also tests 4-view RGB+Noiseprint++ zero-shot on GRIP + DSO-57 for rp=0 signal check.
  3) vlm_4b (~3.5 min): Frozen Qwen3-VL-4B-Instruct (ViT-Aligner pool + LLM last-token) on P_sus & P_ref
  4) vlm_md200 (~3.5 min): Frozen md_step200 (4B) (ViT-Aligner pool + LLM last-token) on P_sus & P_ref

All outputs are saved as compact .npz / .json under v4_probe/features/ so P2/P3/P4 run in <5 sec on CPU.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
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
os.environ["MAX_PIXELS"] = "1003520"

CLEAN_ROOT = Path("/root/autodl-tmp/dr_foagent_clean")
MMF_ROOT = Path("/root/autodl-tmp/mmfusion_expert/MMFusion-IML")
MMF_V1_CKPT = Path("/root/autodl-tmp/mmfusion_expert/ckpt/early_fusion_detection.pth")
PROBE_ROOT = CLEAN_ROOT / "step4_arbiter/v4_probe"

sys.path.insert(0, str(CLEAN_ROOT / "common"))
sys.path.insert(0, str(CLEAN_ROOT / "step4_arbiter"))
sys.path.insert(0, str(MMF_ROOT))

from metrics_and_io import save_json  # noqa: E402


def crop_patch_pil(native_path: str, xyxy: List[int], out_size: int = 512) -> Image.Image:
    im = Image.open(native_path).convert("RGB")
    rgb = np.asarray(im, dtype=np.uint8)
    h, w = rgb.shape[:2]
    x1, y1, x2, y2 = [int(v) for v in xyxy]
    pl, pt = max(0, -x1), max(0, -y1)
    pr, pb = max(0, x2 - w), max(0, y2 - h)
    if pl or pt or pr or pb:
        rgb = cv2.copyMakeBorder(rgb, pt, pb, pl, pr, cv2.BORDER_REFLECT_101)
        x1 += pl; x2 += pl; y1 += pt; y2 += pt
    sub = rgb[y1:y2, x1:x2]
    if sub.size == 0:
        return Image.new("RGB", (out_size, out_size), (0, 0, 0))
    return Image.fromarray(sub, mode="RGB").resize((out_size, out_size), Image.Resampling.LANCZOS)


def crop_float_map(arr: np.ndarray, xyxy: List[int], out_size: int = 512) -> np.ndarray:
    """Crop a 2D float map with identical native square coordinates and reflect padding if needed."""
    h, w = arr.shape[:2]
    x1, y1, x2, y2 = [int(v) for v in xyxy]
    pl = max(0, -x1)
    pt = max(0, -y1)
    pr = max(0, x2 - w)
    pb = max(0, y2 - h)
    if pl or pt or pr or pb:
        arr = cv2.copyMakeBorder(arr, pt, pb, pl, pr, cv2.BORDER_REFLECT_101)
        x1 += pl
        x2 += pl
        y1 += pt
        y2 += pt
    sub = arr[y1:y2, x1:x2]
    if sub.size == 0:
        return np.zeros((out_size, out_size), dtype=np.float32)
    interp = cv2.INTER_AREA if (sub.shape[0] > out_size or sub.shape[1] > out_size) else cv2.INTER_LINEAR
    return cv2.resize(sub.astype(np.float32), (out_size, out_size), interpolation=interp)


def normalize_np_to_rgb_pil(np_map: np.ndarray, global_mean: float, global_std: float, xyxy: List[int], out_size: int = 512) -> Image.Image:
    """Render Noiseprint++ crop with WHOLE-IMAGE fixed normalization scale so sus & ref share identical units."""
    sub = crop_float_map(np_map, xyxy, out_size=out_size)
    z = (sub - global_mean) / max(global_std, 1e-5)
    u8 = np.clip(np.round((z / 3.0 * 0.5 + 0.5) * 255.0), 0, 255).astype(np.uint8)
    rgb = np.stack([u8, u8, u8], axis=-1)
    return Image.fromarray(rgb, mode="RGB")


def _safe_slice(arr: np.ndarray, xyxy: List[int], w: int, h: int) -> np.ndarray:
    x1 = max(0, min(w - 1, int(xyxy[0])))
    y1 = max(0, min(h - 1, int(xyxy[1])))
    x2 = max(x1 + 1, min(w, int(xyxy[2])))
    y2 = max(y1 + 1, min(h, int(xyxy[3])))
    return arr[..., y1:y2, x1:x2]


def _hist_l1(a: np.ndarray, b: np.ndarray, lo: float, hi: float, bins: int = 16) -> float:
    ha, _ = np.histogram(a, bins=bins, range=(lo, hi), density=False)
    hb, _ = np.histogram(b, bins=bins, range=(lo, hi), density=False)
    ha = ha.astype(np.float64) / max(1.0, float(ha.sum()))
    hb = hb.astype(np.float64) / max(1.0, float(hb.sum()))
    return float(np.abs(ha - hb).sum())


def _grad_mag_mean(arr2d: np.ndarray) -> float:
    if arr2d.shape[0] < 3 or arr2d.shape[1] < 3:
        return 0.0
    gx = np.abs(arr2d[:, 1:] - arr2d[:, :-1]).mean()
    gy = np.abs(arr2d[1:, :] - arr2d[:-1, :]).mean()
    return float(gx + gy)


def compute_native_phys_contrast_vector(
    anom_logit: np.ndarray,  # (H, W)
    pm: np.ndarray,          # (H, W)
    conf_prob: np.ndarray,   # (H, W)
    conf_logit: np.ndarray,  # (H, W)
    np_map: np.ndarray,      # (H, W)
    bayar_mag: np.ndarray,   # (H, W)
    srm_mag: np.ndarray,     # (H, W)
    sus_xyxy: List[int],
    ref_xyxy: List[int],
) -> np.ndarray:
    """Compute 36-d native-resolution self-referential physical contrast vector (ZERO labels, ZERO resolution shortcuts)."""
    h, w = pm.shape[:2]

    # Inner core (center 50% of sus_xyxy) vs outer ring (remaining 75% of sus_xyxy) for seam contrast
    sx1, sy1, sx2, sy2 = [int(v) for v in sus_xyxy]
    scx, scy = 0.5 * (sx1 + sx2), 0.5 * (sy1 + sy2)
    s_half = max(4.0, 0.25 * (sx2 - sx1))
    core_xyxy = [int(round(scx - s_half)), int(round(scy - s_half)), int(round(scx + s_half)), int(round(scy + s_half))]

    al_sus = _safe_slice(anom_logit, sus_xyxy, w, h)
    al_core = _safe_slice(anom_logit, core_xyxy, w, h)
    al_ref = _safe_slice(anom_logit, ref_xyxy, w, h)
    al_med = float(np.median(anom_logit))
    al_mad = float(np.median(np.abs(anom_logit - al_med))) + 1e-4

    pm_sus = _safe_slice(pm, sus_xyxy, w, h)
    pm_core = _safe_slice(pm, core_xyxy, w, h)
    pm_ref = _safe_slice(pm, ref_xyxy, w, h)

    cf_sus = _safe_slice(conf_prob, sus_xyxy, w, h)
    cf_core = _safe_slice(conf_prob, core_xyxy, w, h)
    cf_ref = _safe_slice(conf_prob, ref_xyxy, w, h)
    cl_sus = _safe_slice(conf_logit, sus_xyxy, w, h)
    cl_ref = _safe_slice(conf_logit, ref_xyxy, w, h)

    # Confidence-weighted anomaly (exact core mechanism of CMNeXtWithConf!)
    wpm_sus = float((pm_sus * cf_sus).sum() / max(float(cf_sus.sum()), 1e-5))
    wpm_core = float((pm_core * cf_core).sum() / max(float(cf_core.sum()), 1e-5))
    wpm_ref = float((pm_ref * cf_ref).sum() / max(float(cf_ref.sum()), 1e-5))
    wal_sus = float((al_sus * cf_sus).sum() / max(float(cf_sus.sum()), 1e-5))
    wal_ref = float((al_ref * cf_ref).sum() / max(float(cf_ref.sum()), 1e-5))

    # Noiseprint++ ROI vs Clean-Ref contrast
    np_gmean = float(np_map.mean())
    np_gstd = float(np_map.std()) + 1e-5
    np_sus = (_safe_slice(np_map, sus_xyxy, w, h) - np_gmean) / np_gstd
    np_core = (_safe_slice(np_map, core_xyxy, w, h) - np_gmean) / np_gstd
    np_ref = (_safe_slice(np_map, ref_xyxy, w, h) - np_gmean) / np_gstd
    np_sus_std = float(np_sus.std()) + 1e-5
    np_core_std = float(np_core.std()) + 1e-5
    np_ref_std = float(np_ref.std()) + 1e-5
    np_l1 = _hist_l1(np_sus, np_ref, -3.0, 3.0, bins=16)
    np_core_l1 = _hist_l1(np_core, np_ref, -3.0, 3.0, bins=16)
    np_g_ratio = math.log((_grad_mag_mean(np_sus) + 1e-5) / (_grad_mag_mean(np_ref) + 1e-5))

    # Bayar & SRM magnitude ROI vs Clean-Ref contrast
    by_sus = _safe_slice(bayar_mag, sus_xyxy, w, h)
    by_ref = _safe_slice(bayar_mag, ref_xyxy, w, h)
    sr_sus = _safe_slice(srm_mag, sus_xyxy, w, h)
    sr_ref = _safe_slice(srm_mag, ref_xyxy, w, h)
    by_gstd = float(bayar_mag.std()) + 1e-5
    sr_gstd = float(srm_mag.std()) + 1e-5

    feats = [
        # 0..7: Unsaturated anom_logit contrast (8)
        float(al_sus.mean()),
        float(al_ref.mean()),
        float(al_sus.mean() - al_ref.mean()),
        float(al_core.mean() - al_ref.mean()),
        float(al_core.mean() - al_sus.mean()),  # core vs ring contrast
        float(np.percentile(al_sus, 95) - np.percentile(al_ref, 95)),
        float((al_sus.mean() - al_med) / al_mad),
        float((np.percentile(al_sus, 95) - al_med) / al_mad),
        # 8..13: Probability map contrast (6)
        float(pm_sus.mean()),
        float(pm_ref.mean()),
        float(pm_sus.mean() - pm_ref.mean()),
        float(pm_core.mean() - pm_ref.mean()),
        float(np.percentile(pm_sus, 95) - np.percentile(pm_ref, 95)),
        float((pm_sus >= 0.5).mean() - (pm_ref >= 0.5).mean()),
        # 14..23: Previously discarded `conf` reliability map & conf-weighted anomaly (10)
        float(cf_sus.mean()),
        float(cf_ref.mean()),
        float(cf_sus.mean() - cf_ref.mean()),
        float(cf_core.mean() - cf_ref.mean()),
        float(cl_sus.mean() - cl_ref.mean()),
        float(np.percentile(cf_sus, 10)),  # low-confidence floor inside ROI (flags texture traps!)
        wpm_sus,
        wpm_sus - wpm_ref,
        wpm_core - wpm_ref,
        wal_sus - wal_ref,
        # 24..30: Noiseprint++ self-referential contrast (7)
        float(np_sus.mean() - np_ref.mean()),
        float(abs(np_sus.mean() - np_ref.mean())),
        math.log(np_sus_std / np_ref_std),
        abs(math.log(np_sus_std / np_ref_std)),
        abs(math.log(np_core_std / np_ref_std)),
        np_l1,
        np_core_l1,
        # 31..35: Noiseprint++ grad + Bayar + SRM contrast (5)
        np_g_ratio,
        float((by_sus.mean() - by_ref.mean()) / by_gstd),
        math.log((float(by_sus.std()) + 1e-5) / (float(by_ref.std()) + 1e-5)),
        float((sr_sus.mean() - sr_ref.mean()) / sr_gstd),
        math.log((float(sr_sus.std()) + 1e-5) / (float(sr_ref.std()) + 1e-5)),
    ]
    return np.asarray(feats, dtype=np.float32)


PHYS_FEAT_NAMES = [
    "al_sus_mean", "al_ref_mean", "al_diff", "al_core_ref_diff", "al_core_ring_diff",
    "al_p95_diff", "al_sus_mad_z", "al_p95_mad_z",
    "pm_sus_mean", "pm_ref_mean", "pm_diff", "pm_core_ref_diff", "pm_p95_diff", "pm_area05_diff",
    "cf_sus_mean", "cf_ref_mean", "cf_diff", "cf_core_ref_diff", "cl_diff", "cf_sus_p10",
    "wpm_sus", "wpm_diff", "wpm_core_ref_diff", "wal_diff",
    "np_mean_diff", "np_abs_mean_diff", "np_log_std_ratio", "np_abs_log_std_ratio",
    "np_core_abs_log_std_ratio", "np_hist_l1", "np_core_hist_l1",
    "np_grad_log_ratio", "by_mean_diff_z", "by_log_std_ratio", "sr_mean_diff_z", "sr_log_std_ratio",
]


@torch.no_grad()
def _run_mmf_single_pass(modal_extractor, model, im_rgb: Image.Image, device: str = "cuda"):
    w0, h0 = im_rgb.size
    pad_w = (32 - w0 % 32) % 32
    pad_h = (32 - h0 % 32) % 32
    t = TF.to_tensor(im_rgb).unsqueeze(0).to(device)
    if pad_w or pad_h:
        t = F.pad(t, (0, pad_w, 0, pad_h), mode="reflect")
    use_amp = (w0 * h0) > (1500 * 1500)
    with torch.amp.autocast("cuda", enabled=use_amp, dtype=torch.float16):
        modals = modal_extractor(t)
        tn = TF.normalize(t, mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        y = model.backbone([tn] + modals)
        out = model.decode_head(y)
        out = F.interpolate(out, size=t.shape[2:], mode="bilinear", align_corners=False)
        conf = model.conf_head(y)
        conf = F.interpolate(conf, size=t.shape[2:], mode="bilinear", align_corners=False)

    out_f = out.float()[0, :, :h0, :w0]
    anom_logit = (out_f[1] - out_f[0]).cpu().numpy().astype(np.float32)
    pm = F.softmax(out_f, dim=0)[1].cpu().numpy().astype(np.float32)
    conf_logit = conf.float()[0, 0, :h0, :w0].cpu().numpy().astype(np.float32)
    conf_prob = torch.sigmoid(conf.float()[0, 0, :h0, :w0]).cpu().numpy().astype(np.float32)
    np_map = modals[0].float()[0, 0, :h0, :w0].cpu().numpy().astype(np.float32)
    bayar_mag = modals[1].float()[0, :, :h0, :w0].abs().mean(dim=0).cpu().numpy().astype(np.float32)
    srm_mag = modals[2].float()[0, :, :h0, :w0].abs().mean(dim=0).cpu().numpy().astype(np.float32)
    feat_s4 = y[-1].float()[0].cpu().numpy().astype(np.float32)
    return anom_logit, pm, conf_prob, conf_logit, np_map, bayar_mag, srm_mag, feat_s4


@torch.no_grad()
def run_mmf_full_internals(modal_extractor, model, im_rgb: Image.Image, device: str = "cuda"):
    """Native-resolution MMFusion v1 internals with exact 1024x1024 lossless tiling fallback (ZERO OOM)."""
    w0, h0 = im_rgb.size
    if w0 * h0 <= 2000 * 1500:
        try:
            return _run_mmf_single_pass(modal_extractor, model, im_rgb, device)
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()

    tile, stride = 1024, 768
    xs = list(range(0, max(1, w0 - tile + 1), stride))
    ys = list(range(0, max(1, h0 - tile + 1), stride))
    if xs[-1] + tile < w0:
        xs.append(max(0, w0 - tile))
    if ys[-1] + tile < h0:
        ys.append(max(0, h0 - tile))

    acc_al = np.zeros((h0, w0), dtype=np.float32)
    acc_pm = np.zeros((h0, w0), dtype=np.float32)
    acc_cp = np.zeros((h0, w0), dtype=np.float32)
    acc_cl = np.zeros((h0, w0), dtype=np.float32)
    acc_np = np.zeros((h0, w0), dtype=np.float32)
    acc_by = np.zeros((h0, w0), dtype=np.float32)
    acc_sr = np.zeros((h0, w0), dtype=np.float32)
    cnt = np.zeros((h0, w0), dtype=np.float32)

    hf_tot = max(1, h0 // 32)
    wf_tot = max(1, w0 // 32)
    acc_f4 = np.zeros((512, hf_tot, wf_tot), dtype=np.float32)
    cnt_f4 = np.zeros((1, hf_tot, wf_tot), dtype=np.float32)

    for y in ys:
        y2 = min(h0, y + tile)
        for x in xs:
            x2 = min(w0, x + tile)
            crop = im_rgb.crop((x, y, x2, y2))
            al, pm, cp, cl, npm, by, sr, fs4 = _run_mmf_single_pass(modal_extractor, model, crop, device)
            acc_al[y:y2, x:x2] += al
            acc_pm[y:y2, x:x2] += pm
            acc_cp[y:y2, x:x2] += cp
            acc_cl[y:y2, x:x2] += cl
            acc_np[y:y2, x:x2] += npm
            acc_by[y:y2, x:x2] += by
            acc_sr[y:y2, x:x2] += sr
            cnt[y:y2, x:x2] += 1.0

            fx1 = max(0, min(wf_tot - 1, int(round(x * wf_tot / float(w0)))))
            fy1 = max(0, min(hf_tot - 1, int(round(y * hf_tot / float(h0)))))
            fx2 = max(fx1 + 1, min(wf_tot, int(round(x2 * wf_tot / float(w0)))))
            fy2 = max(fy1 + 1, min(hf_tot, int(round(y2 * hf_tot / float(h0)))))
            ft = torch.from_numpy(fs4).unsqueeze(0)
            ft_r = F.interpolate(ft, size=(fy2 - fy1, fx2 - fx1), mode="bilinear", align_corners=False)[0].numpy()
            acc_f4[:, fy1:fy2, fx1:fx2] += ft_r
            cnt_f4[:, fy1:fy2, fx1:fx2] += 1.0

    inv = 1.0 / np.maximum(cnt, 1.0)
    feat_s4 = acc_f4 / np.maximum(cnt_f4, 1.0)
    return (
        acc_al * inv, acc_pm * inv, acc_cp * inv, acc_cl * inv,
        acc_np * inv, acc_by * inv, acc_sr * inv, feat_s4.astype(np.float32),
    )


def pool_feat_map(feat: np.ndarray, xyxy: List[int], orig_w: int, orig_h: int) -> np.ndarray:
    """Pool (C, Hf, Wf) deep feature map inside native pixel box xyxy."""
    _, hf, wf = feat.shape
    x1 = max(0, min(wf - 1, int(math.floor(max(0, xyxy[0]) * wf / float(orig_w)))))
    y1 = max(0, min(hf - 1, int(math.floor(max(0, xyxy[1]) * hf / float(orig_h)))))
    x2 = max(x1 + 1, min(wf, int(math.ceil(min(orig_w, xyxy[2]) * wf / float(orig_w)))))
    y2 = max(y1 + 1, min(hf, int(math.ceil(min(orig_h, xyxy[3]) * hf / float(orig_h)))))
    return feat[:, y1:y2, x1:x2].mean(axis=(1, 2)).astype(np.float32)


def run_stage_phys(items: List[Dict[str, Any]], feat_dir: Path) -> None:
    from configs.cmnext_init_cfg import _C as mmf_cfg, update_config
    from models.cmnext_conf import CMNeXtWithConf
    from models.modal_extract import ModalitiesExtractor

    t0 = time.time()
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
    modal_extractor.cuda().eval()
    model.cuda().eval()

    # Group items by unique native_path so shared images (e.g. SID-P1 & SID-P2) run only ONCE!
    by_path: Dict[str, List[int]] = {}
    for i, it in enumerate(items):
        by_path.setdefault(it["native_path"], []).append(i)

    n = len(items)
    phys_vec = np.zeros((n, len(PHYS_FEAT_NAMES)), dtype=np.float32)
    c_sus = np.zeros((n, 512), dtype=np.float16)
    c_ref = np.zeros((n, 512), dtype=np.float16)
    # Also save compact Noiseprint++ uint8 thumbnails (256x256) ONLY for GRIP + DSO so P1 can test visual NP++
    np_vis_dir = feat_dir / "np_vis_p1"
    np_vis_dir.mkdir(parents=True, exist_ok=True)
    p1_np_targets = {"eval_grip"}

    for p_str, idxs in tqdm(by_path.items(), desc="Stage-Phys (native MMFv1 internals)"):
        im_rgb = Image.open(p_str).convert("RGB")
        ow, oh = im_rgb.size
        al, pm, cfp, cfl, npm, by, sr, fs4 = run_mmf_full_internals(modal_extractor, model, im_rgb)
        np_gm, np_gs = float(npm.mean()), float(npm.std()) + 1e-5
        for idx_i in idxs:
            it = items[idx_i]
            phys_vec[idx_i] = compute_native_phys_contrast_vector(
                al, pm, cfp, cfl, npm, by, sr, it["sus_xyxy"], it["ref_xyxy"]
            )
            c_sus[idx_i] = pool_feat_map(fs4, it["sus_xyxy"], ow, oh).astype(np.float16)
            c_ref[idx_i] = pool_feat_map(fs4, it["ref_xyxy"], ow, oh).astype(np.float16)
            if it["split"] in p1_np_targets or (it["split"] == "eval_classic7" and it["dataset"] == "dso"):
                safe_k = it["key"].replace(":", "_")
                normalize_np_to_rgb_pil(npm, np_gm, np_gs, it["sus_xyxy"], out_size=512).save(np_vis_dir / f"{safe_k}_sus.png")
                normalize_np_to_rgb_pil(npm, np_gm, np_gs, it["ref_xyxy"], out_size=512).save(np_vis_dir / f"{safe_k}_ref.png")

    np.savez_compressed(
        feat_dir / "phys_internals.npz",
        keys=np.asarray([it["key"] for it in items]),
        phys_vec=phys_vec,
        c_sus=c_sus,
        c_ref=c_ref,
        feat_names=np.asarray(PHYS_FEAT_NAMES),
    )
    print(f"[STAGE-PHYS DONE] n={n} (unique_imgs={len(by_path)}) in {time.time()-t0:.1f}s -> {feat_dir / 'phys_internals.npz'}", flush=True)
    del modal_extractor, model
    gc.collect()
    torch.cuda.empty_cache()


def _load_vlm(model_path: str):
    from transformers import AutoProcessor
    try:
        from transformers import AutoModelForImageTextToText as AutoVLMModel
    except ImportError:
        from transformers import AutoModelForVision2Seq as AutoVLMModel

    processor = AutoProcessor.from_pretrained(model_path, trust_remote_code=True)
    if hasattr(processor, "image_processor"):
        processor.image_processor.max_pixels = 1003520
    processor.tokenizer.padding_side = "left"
    if processor.tokenizer.pad_token_id is None:
        processor.tokenizer.pad_token = processor.tokenizer.eos_token

    model = AutoVLMModel.from_pretrained(
        model_path,
        torch_dtype=torch.bfloat16,
        attn_implementation="sdpa",
        device_map="cuda",
        trust_remote_code=True,
    )
    model.eval()
    tok = processor.tokenizer
    fake_ids = tok.encode("fake", add_special_tokens=False)
    real_ids = tok.encode("real", add_special_tokens=False)
    assert len(fake_ids) == 1 and len(real_ids) == 1
    return model, processor, fake_ids[0], real_ids[0]


def _build_chat_prompt(processor, n_images: int, system_txt: str, user_txt: str) -> str:
    content = [{"type": "image"} for _ in range(n_images)] + [{"type": "text", "text": user_txt}]
    msgs = [
        {"role": "system", "content": system_txt},
        {"role": "user", "content": content},
    ]
    return processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True) + "<answer>"


@torch.no_grad()
def run_stage_p1(items: List[Dict[str, Any]], feat_dir: Path, model_path: str) -> None:
    """P1 Zero-Shot SRCV Dual-Order Antisymmetric Debiasing Probe (~4 min)."""
    t0 = time.time()
    # Select representative zero-shot subset: ALL GRIP, ALL DSO (57), Korus (48), Coverage (24), AutoSplice (100), ALL SID-P1 (149)
    rng = np.random.default_rng(20270101)
    p1_items: List[Dict[str, Any]] = []
    for sp, ds_filter, cap in [
        ("eval_grip", None, 9999),
        ("eval_classic7", "dso", 9999),
        ("eval_classic7", "korus", 48),
        ("eval_classic7", "coverage", 24),
        ("eval_autosplice", None, 100),
        ("eval_sid_p1", None, 9999),
    ]:
        sub = [it for it in items if it["split"] == sp and (ds_filter is None or it["dataset"] == ds_filter)]
        if len(sub) > cap:
            # Stratified by (rp, gt)
            picked = []
            for rp_v in (True, False):
                for gt_v in (True, False):
                    cell = [x for x in sub if x["rp"] == rp_v and x["gt_fake"] == gt_v]
                    k = max(1, int(round(cap * len(cell) / len(sub))))
                    if len(cell) > k:
                        sel = rng.choice(len(cell), size=k, replace=False)
                        cell = [cell[int(i)] for i in sorted(sel)]
                    picked.extend(cell)
            sub = picked[:cap]
        p1_items.extend(sub)

    print(f"[STAGE-P1] Running zero-shot SRCV dual-order probe on {len(p1_items)} items...", flush=True)
    model, processor, fake_id, real_id = _load_vlm(model_path)

    sys_txt = "You are a forensic image analyst detecting local image manipulation."
    p_single = _build_chat_prompt(
        processor, 1, sys_txt,
        "Inspect this local crop for manipulation artifacts or unnatural seams. Answer strictly <answer>real</answer> or <answer>fake</answer>."
    )
    p_pair = _build_chat_prompt(
        processor, 2, sys_txt,
        "Image 1 is Region A and Image 2 is Region B cropped at identical scale from the SAME photograph. "
        "Decide whether Region A is locally manipulated/inconsistent compared to Region B (answer fake if Region A is the tampered one, real otherwise). "
        "Answer strictly <answer>real</answer> or <answer>fake</answer>."
    )
    p_pair_np = _build_chat_prompt(
        processor, 4, sys_txt,
        "Images 1 and 2 are RGB crops of Region A and Region B from the SAME photograph. "
        "Images 3 and 4 are their pixel-aligned Noiseprint++ camera noise-fingerprint maps normalized on the identical scale. "
        "Decide whether Region A shows a manipulation/noise-fingerprint anomaly absent in Region B (answer fake if Region A is tampered, real otherwise). "
        "Answer strictly <answer>real</answer> or <answer>fake</answer>."
    )

    def score_batch(prompts: List[str], img_lists: List[List[Image.Image]]) -> List[float]:
        inp = processor(text=prompts, images=img_lists, padding=True, return_tensors="pt").to("cuda")
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out = model(**inp, use_cache=False)
            logits = out.logits[:, -1, :].float()
        z = (logits[:, fake_id] - logits[:, real_id]).cpu().tolist()
        return [float(v) for v in z]

    np_vis_dir = feat_dir / "np_vis_p1"
    results = []
    bs = 4
    for i in tqdm(range(0, len(p1_items), bs), desc="P1 Zero-Shot SRCV"):
        chunk = p1_items[i : i + bs]
        sus_imgs = [crop_patch_pil(it["native_path"], it["sus_xyxy"], 512) for it in chunk]
        ref_imgs = [crop_patch_pil(it["native_path"], it["ref_xyxy"], 512) for it in chunk]

        zs_single = score_batch([p_single] * len(chunk), [[im] for im in sus_imgs])
        zs_fwd = score_batch([p_pair] * len(chunk), [[a, b] for a, b in zip(sus_imgs, ref_imgs)])
        zs_rev = score_batch([p_pair] * len(chunk), [[b, a] for a, b in zip(sus_imgs, ref_imgs)])

        for it, z1, zf, zr in zip(chunk, zs_single, zs_fwd, zs_rev):
            rec = {
                "key": it["key"],
                "split": it["split"],
                "dataset": it["dataset"],
                "gt_fake": it["gt_fake"],
                "rp": it["rp"],
                "b": it["b"],
                "z_sum": it["z_sum"],
                "crop_source": it["crop_source"],
                "z_single": round(z1, 5),
                "z_fwd": round(zf, 5),
                "z_rev": round(zr, 5),
                "z_sym": round(0.5 * (zf - zr), 5),
                "z_np_sym": None,
            }
            # Also test 4-view RGB + Noiseprint++ on GRIP and DSO!
            safe_k = it["key"].replace(":", "_")
            np_s_p = np_vis_dir / f"{safe_k}_sus.png"
            np_r_p = np_vis_dir / f"{safe_k}_ref.png"
            if np_s_p.is_file() and np_r_p.is_file():
                s_im = crop_patch_pil(it["native_path"], it["sus_xyxy"], 512)
                r_im = crop_patch_pil(it["native_path"], it["ref_xyxy"], 512)
                ns_im = Image.open(np_s_p).convert("RGB")
                nr_im = Image.open(np_r_p).convert("RGB")
                znp_f = score_batch([p_pair_np], [[s_im, r_im, ns_im, nr_im]])[0]
                znp_r = score_batch([p_pair_np], [[r_im, s_im, nr_im, ns_im]])[0]
                rec["z_np_fwd"] = round(znp_f, 5)
                rec["z_np_rev"] = round(znp_r, 5)
                rec["z_np_sym"] = round(0.5 * (znp_f - znp_r), 5)
            results.append(rec)

    save_json(feat_dir / "p1_srcv_zeroshot.json", results)
    print(f"[STAGE-P1 DONE] n={len(results)} in {time.time()-t0:.1f}s -> {feat_dir / 'p1_srcv_zeroshot.json'}", flush=True)
    del model, processor
    gc.collect()
    torch.cuda.empty_cache()


@torch.no_grad()
def run_stage_vlm_embed(items: List[Dict[str, Any]], feat_dir: Path, model_path: str, tag: str) -> None:
    """Extract frozen VLM visual-merger & LLM embeddings for P_sus and P_ref (~3.5 min per 4B model)."""
    t0 = time.time()
    model, processor, fake_id, real_id = _load_vlm(model_path)
    inner_model = model.model  # Qwen3VLModel
    lm_head = model.lm_head

    # Minimal neutral forensic prompt for single-patch encoding
    p_patch = _build_chat_prompt(
        processor, 1,
        "You are a forensic image analyst.",
        "Inspect this image region for tampering artifacts, noise inconsistency, or unnatural texture. Answer <answer>real</answer> or <answer>fake</answer>."
    )

    n = len(items)
    h_sus = np.zeros((n, 2560), dtype=np.float16)
    h_ref = np.zeros((n, 2560), dtype=np.float16)
    v_sus = np.zeros((n, 2560), dtype=np.float16)
    v_ref = np.zeros((n, 2560), dtype=np.float16)
    z_sus = np.zeros((n,), dtype=np.float32)
    z_ref = np.zeros((n,), dtype=np.float32)

    def encode_patches(pil_list: List[Image.Image]) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        inp = processor(text=[p_patch] * len(pil_list), images=[[im] for im in pil_list], padding=True, return_tensors="pt").to("cuda")
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            # 1) Direct ViT + Merger visual pooled embedding
            pv = inp["pixel_values"]
            grid = inp["image_grid_thw"]
            vis_out = inner_model.visual(pv, grid_thw=grid)
            vis_tokens = vis_out[0] if isinstance(vis_out, tuple) else vis_out
            # Split vis_tokens evenly across batch (all patches are 512x512 -> identical token count!)
            b_sz = len(pil_list)
            toks_per_img = vis_tokens.shape[0] // b_sz
            v_pool = vis_tokens.view(b_sz, toks_per_img, -1).float().mean(dim=1)

            # 2) Full LLM last-token embedding + direct fake-real logit
            out = inner_model(**inp, use_cache=False)
            h_last = out.last_hidden_state[:, -1, :]
            logits = lm_head(h_last).float()
            z_fr = logits[:, fake_id] - logits[:, real_id]
        return (
            h_last.float().cpu().numpy().astype(np.float16),
            v_pool.cpu().numpy().astype(np.float16),
            z_fr.cpu().numpy().astype(np.float32),
        )

    bs = 8
    for i in tqdm(range(0, n, bs), desc=f"VLM-Embed [{tag}]"):
        chunk = items[i : i + bs]
        sus_ims = [crop_patch_pil(it["native_path"], it["sus_xyxy"], 512) for it in chunk]
        ref_ims = [crop_patch_pil(it["native_path"], it["ref_xyxy"], 512) for it in chunk]
        hs, vs, zs = encode_patches(sus_ims)
        hr, vr, zr = encode_patches(ref_ims)
        h_sus[i : i + len(chunk)] = hs
        v_sus[i : i + len(chunk)] = vs
        z_sus[i : i + len(chunk)] = zs
        h_ref[i : i + len(chunk)] = hr
        v_ref[i : i + len(chunk)] = vr
        z_ref[i : i + len(chunk)] = zr

    out_p = feat_dir / f"vlm_embed_{tag}.npz"
    np.savez_compressed(
        out_p,
        keys=np.asarray([it["key"] for it in items]),
        h_sus=h_sus,
        h_ref=h_ref,
        v_sus=v_sus,
        v_ref=v_ref,
        z_sus=z_sus,
        z_ref=z_ref,
    )
    print(f"[STAGE-VLM-{tag} DONE] n={n} in {time.time()-t0:.1f}s -> {out_p}", flush=True)
    del model, processor
    gc.collect()
    torch.cuda.empty_cache()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default=str(PROBE_ROOT / "v4_probe_manifest.json"))
    ap.add_argument("--feat-dir", default=str(PROBE_ROOT / "features"))
    ap.add_argument("--stages", default="phys,p1,vlm_4b,vlm_md200")
    args = ap.parse_args()

    pkg = json.loads(Path(args.manifest).read_text(encoding="utf-8"))
    items = pkg["dis_items"]
    feat_dir = Path(args.feat_dir)
    feat_dir.mkdir(parents=True, exist_ok=True)
    stages = [s.strip() for s in args.stages.split(",") if s.strip()]

    if "phys" in stages:
        run_stage_phys(items, feat_dir)
    if "p1" in stages:
        run_stage_p1(items, feat_dir, str(CLEAN_ROOT / "models/Qwen3-VL-4B-Instruct"))
    if "vlm_4b" in stages:
        run_stage_vlm_embed(items, feat_dir, str(CLEAN_ROOT / "models/Qwen3-VL-4B-Instruct"), "qwen4b")
    if "vlm_md200" in stages:
        run_stage_vlm_embed(items, feat_dir, str(CLEAN_ROOT / "step1_agent_rgb/merged_ckpts_multidomain/md_step200"), "md200")


if __name__ == "__main__":
    main()

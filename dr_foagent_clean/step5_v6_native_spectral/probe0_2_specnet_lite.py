#!/usr/bin/env python3
"""DR-FoAgent v6.0 Stage 0 Probe P0-2 (~15 min GPU): SpecNet-Lite (~4.5M, 100% From Scratch, ZERO External Weights).

Trains a pure-physics native-pixel local spectral/residual FFC network (`SpecNet-Lite`) on AutoDL's existing
5,446 100% native non-832 clean images (ZERO OpenSDI, ZERO 832-resized CASIA2/IMD2020, ZERO eval overlap):
  - native_dslr_splice (1,200) + native_dslr_copymove (800) = 2,000 [excludes loso_trad_*]
  - hd_png_inpaint_1024 (800, 400 TP w/ GT bbox)
  - magicbrush_aigc (1,200, 600 TP w/ GT bbox)
  - inpaint_coco (824) + object_removal (622) = 1,446 [excludes autosplice]
  Total: 5,446 images (2,723 AU + 2,723 TP)

Anti-shortcut architecture:
  1. Pure-physics 4-ch native pixel extractor (KV-Z, Patch 2D-FFT HF ratio, gradient-decorrelated ELA-q90, log|grad|)
     + 50% paired random JPEG recompression (q in [75, 98]) during training.
  2. Per-image spatial median centering after stages 1-3 (eliminates global codec/smoothness shortcuts).
  3. Top-2% Spatial LogSumExp pooling over 1/4-res dense anomaly map M_spec (eliminates global pooling dilution).

Go / No-Go Gate (streamlined v6.0, 2 clean rules):
  - Rule 1: MMFusion v1 + beta * SpecNet achieves delta_AUROC >= +0.015 on AutoSplice AND (CocoGlide OR SID-P2)
  - Rule 2: No significant degradation (> -0.5% ACC / -0.005 AUROC) on DSO / Korus / GRIP.
"""

from __future__ import annotations

import io
import json
import math
import os
import random
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image, ImageFile
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

ImageFile.LOAD_TRUNCATED_IMAGES = True
Image.MAX_IMAGE_PIXELS = None
cv2.setNumThreads(1)
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"


def _worker_init_fn(worker_id: int) -> None:
    cv2.setNumThreads(1)
    seed = 42 + worker_id
    random.seed(seed)
    np.random.seed(seed)

CLEAN_ROOT = Path("/root/autodl-tmp/dr_foagent_clean")
OUT_DIR = CLEAN_ROOT / "step5_v6_native_spectral/stage0_probes"
sys.path.insert(0, str(CLEAN_ROOT / "common"))
from metrics_and_io import save_json  # noqa: E402

KV_KERNEL = np.array([
    [-1,  2, -2,  2, -1],
    [ 2, -6,  8, -6,  2],
    [-2,  8, -12, 8, -2],
    [ 2, -6,  8, -6,  2],
    [-1,  2, -2,  2, -1],
], dtype=np.float32) / 12.0


def safe_auc(y: List[int], s: List[float]) -> Optional[float]:
    if len(y) < 2 or len(set(y)) < 2:
        return None
    return float(roc_auc_score(y, s))


def robust_z_2d(arr: np.ndarray, clip: float = 6.0) -> np.ndarray:
    med = float(np.median(arr))
    mad = float(np.median(np.abs(arr - med))) * 1.4826
    z = (arr - med) / (mad + 1e-3)
    return np.clip(z, -clip, clip).astype(np.float32)


def compute_patch_fft_hf_map(gray_f: np.ndarray) -> np.ndarray:
    """Fast vectorized native local patch 2D-FFT high-frequency energy ratio map."""
    h, w = gray_f.shape
    ps = 32 if min(h, w) <= 512 else 64
    stride = ps // 2
    if h < ps or w < ps:
        ph, pw = max(0, ps - h), max(0, ps - w)
        gray_p = np.pad(gray_f, ((0, ph), (0, pw)), mode="reflect")
    else:
        gray_p = gray_f
    hp, wp = gray_p.shape
    ny = max(1, (hp - ps) // stride + 1)
    nx = max(1, (wp - ps) // stride + 1)
    ys = np.linspace(0, hp - ps, ny).astype(int)
    xs = np.linspace(0, wp - ps, nx).astype(int)

    # Extract patches into (ny, nx, ps, ps)
    win = np.outer(np.hanning(ps), np.hanning(ps)).astype(np.float32)
    patches = np.empty((ny, nx, ps, ps), dtype=np.float32)
    for iy, y in enumerate(ys):
        for ix, x in enumerate(xs):
            p = gray_p[y : y + ps, x : x + ps]
            patches[iy, ix] = (p - p.mean()) * win

    spec = np.abs(np.fft.rfft2(patches, axes=(-2, -1))) ** 2
    fy = np.fft.fftfreq(ps)[:, None]
    fx = np.fft.rfftfreq(ps)[None, :]
    rad = np.sqrt(fy ** 2 + fx ** 2)
    hf_mask = (rad >= 0.18) & (rad <= 0.50)
    tot_mask = rad >= 0.04
    hf_e = spec[:, :, hf_mask].sum(axis=-1)
    tot_e = spec[:, :, tot_mask].sum(axis=-1) + 1e-6
    grid_map = np.log1p(hf_e / tot_e).astype(np.float32)
    up = cv2.resize(grid_map, (w, h), interpolation=cv2.INTER_LINEAR)
    return robust_z_2d(up)


def extract_4ch_native_features(rgb: np.ndarray, do_rand_jpeg: bool = False, force_jpeg_q: Optional[int] = None) -> np.ndarray:
    """Compute pure-physics 4-channel native spatial/spectral features on UNRESIZED native RGB uint8 array.
      Ch0: KV 5x5 high-pass residual minus local texture baseline (per-image median/MAD z)
      Ch1: Local patch 2D-FFT HF ratio map (per-image median/MAD z)
      Ch2: Native JPEG q=90 ELA decorrelated against local gradient (per-image median/MAD z)
      Ch3: Log local gradient magnitude (per-image median/MAD z)
    """
    if force_jpeg_q is not None:
        ok, buf = cv2.imencode(".jpg", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), [int(cv2.IMWRITE_JPEG_QUALITY), int(force_jpeg_q)])
        if ok:
            rgb = cv2.cvtColor(cv2.imdecode(buf, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
    elif do_rand_jpeg and random.random() < 0.5:
        q = random.randint(75, 98)
        ok, buf = cv2.imencode(".jpg", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), [int(cv2.IMWRITE_JPEG_QUALITY), q])
        if ok:
            rgb = cv2.cvtColor(cv2.imdecode(buf, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)

    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
    # Ch3: Local gradient magnitude
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    grad = np.log1p(np.sqrt(gx * gx + gy * gy))

    # Ch0: KV high-pass residual minus local 15x15 smooth baseline
    kv = np.log1p(np.abs(cv2.filter2D(gray, cv2.CV_32F, KV_KERNEL)))
    kv_base = cv2.blur(kv, (15, 15))
    ch0 = robust_z_2d(kv - 0.5 * kv_base)

    # Ch1: Local patch 2D-FFT HF energy ratio
    ch1 = compute_patch_fft_hf_map(gray)

    # Ch2: Native JPEG q=90 ELA decorrelated against local gradient
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    ok, buf = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
    re_bgr = cv2.imdecode(buf, cv2.IMREAD_COLOR) if ok else bgr
    ela = np.log1p(np.mean(np.abs(bgr.astype(np.float32) - re_bgr.astype(np.float32)), axis=-1))
    # Linear regression decorrelation vs gradient per-image (eliminates texture + global codec offset!)
    g_flat = grad.reshape(-1)
    e_flat = ela.reshape(-1)
    g_m = float(g_flat.mean())
    e_m = float(e_flat.mean())
    dg = g_flat - g_m
    denom = float(np.dot(dg, dg)) + 1e-6
    slope = float(np.dot(dg, e_flat - e_m)) / denom
    ela_dec = ela - (slope * (grad - g_m) + e_m)
    ch2 = robust_z_2d(ela_dec)

    ch3 = robust_z_2d(grad)
    return np.stack([ch0, ch1, ch2, ch3], axis=0)


class NativeSpectralDataset(Dataset):
    def __init__(self, items: List[Dict[str, Any]], crop_size: int = 384, train: bool = True):
        self.items = items
        self.crop_size = crop_size
        self.train = train

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int):
        it = self.items[idx]
        with Image.open(it["path"]) as im:
            rgb = np.asarray(im.convert("RGB"), dtype=np.uint8)
        h, w = rgb.shape[:2]
        cs = self.crop_size

        # Take native 1:1 crop of size cs x cs BEFORE feature extraction (zero upsampling, reflect pad only if < cs!)
        bboxes = it.get("bboxes")
        has_box = bool(it["gt_fake"]) and bool(bboxes)
        if h < cs or w < cs:
            ph, pw = max(0, cs - h), max(0, cs - w)
            rgb_p = cv2.copyMakeBorder(rgb, 0, ph, 0, pw, cv2.BORDER_REFLECT_101)
            hp, wp = rgb_p.shape[:2]
        else:
            rgb_p, hp, wp = rgb, h, w

        if has_box and random.random() < 0.75:
            bx1, by1, bx2, by2 = random.choice(bboxes)
            cx = int(0.5 * (bx1 + bx2) + random.uniform(-0.25, 0.25) * cs)
            cy = int(0.5 * (by1 + by2) + random.uniform(-0.25, 0.25) * cs)
            x1 = max(0, min(wp - cs, cx - cs // 2))
            y1 = max(0, min(hp - cs, cy - cs // 2))
        else:
            x1 = random.randint(0, max(0, wp - cs))
            y1 = random.randint(0, max(0, hp - cs))

        crop_rgb = rgb_p[y1 : y1 + cs, x1 : x1 + cs]

        # Build pixel GT mask for bbox-supervised samples (and all-zero mask for AU!)
        mask_mode = 0  # 0=img-only TP, 1=AU (all-zero mask), 2=TP w/ valid bbox inside crop
        gt_mask = np.zeros((cs, cs), dtype=np.float32)
        if not it["gt_fake"]:
            mask_mode = 1
        elif has_box:
            for bx1, by1, bx2, by2 in bboxes:
                ix1 = max(0, min(cs, int(round(bx1)) - x1))
                iy1 = max(0, min(cs, int(round(by1)) - y1))
                ix2 = max(0, min(cs, int(round(bx2)) - x1))
                iy2 = max(0, min(cs, int(round(by2)) - y1))
                if ix2 > ix1 + 4 and iy2 > iy1 + 4:
                    gt_mask[iy1:iy2, ix1:ix2] = 1.0
            if gt_mask.sum() >= 64:
                mask_mode = 2

        if self.train and random.random() < 0.5:
            crop_rgb = np.ascontiguousarray(crop_rgb[:, ::-1])
            gt_mask = np.ascontiguousarray(gt_mask[:, ::-1])
        if self.train and random.random() < 0.5:
            crop_rgb = np.ascontiguousarray(crop_rgb[::-1, :])
            gt_mask = np.ascontiguousarray(gt_mask[::-1, :])

        feats = extract_4ch_native_features(crop_rgb, do_rand_jpeg=self.train)
        # Downsample gt_mask to 1/4 res (96x96) matching M_spec output
        gt_m4 = cv2.resize(gt_mask, (cs // 4, cs // 4), interpolation=cv2.INTER_AREA)
        return (
            torch.from_numpy(feats),
            torch.tensor(1.0 if it["gt_fake"] else 0.0, dtype=torch.float32),
            torch.from_numpy((gt_m4 > 0.25).astype(np.float32)),
            torch.tensor(mask_mode, dtype=torch.long),
            torch.tensor(float(it["weight"]), dtype=torch.float32),
        )


class SpectralTransform(nn.Module):
    """Lightweight Fast Fourier Convolution (FFC) spectral branch (strictly fp32 inside rfft2)."""
    def __init__(self, ch: int):
        super().__init__()
        self.conv_f = nn.Sequential(
            nn.Conv2d(ch * 2, ch * 2, kernel_size=1, bias=False),
            nn.BatchNorm2d(ch * 2),
            nn.GELU(),
            nn.Conv2d(ch * 2, ch * 2, kernel_size=1, bias=False),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_dtype = x.dtype
        with torch.amp.autocast("cuda", enabled=False):
            xf = x.float()
            h, w = xf.shape[-2:]
            ffted = torch.fft.rfft2(xf, norm="ortho")
            cat = torch.cat([ffted.real, ffted.imag], dim=1)
            out = self.conv_f(cat).float()
            c = xf.shape[1]
            out_c = torch.complex(out[:, :c], out[:, c:])
            inv = torch.fft.irfft2(out_c, s=(h, w), norm="ortho")
        return inv.to(orig_dtype)


class FFCResBlock(nn.Module):
    def __init__(self, ch: int):
        super().__init__()
        half = ch // 2
        self.half = half
        self.local = nn.Sequential(
            nn.Conv2d(half, half, 3, padding=1, bias=False),
            nn.BatchNorm2d(half),
            nn.GELU(),
            nn.Conv2d(half, half, 3, padding=1, bias=False),
            nn.BatchNorm2d(half),
        )
        self.spec = SpectralTransform(ch - half)
        self.fuse = nn.Sequential(
            nn.Conv2d(ch, ch, 1, bias=False),
            nn.BatchNorm2d(ch),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xl, xs = x[:, : self.half], x[:, self.half :]
        yl = self.local(xl)
        ys = self.spec(xs)
        return F.gelu(x + self.fuse(torch.cat([yl, ys], dim=1)))


def spatial_median_center(x: torch.Tensor) -> torch.Tensor:
    """Per-image spatial median centering: mathematically eliminates global image-level shortcuts."""
    b, c, h, w = x.shape
    med = x.view(b, c, -1).median(dim=-1).values.view(b, c, 1, 1)
    return x - med


class SpecNetLite(nn.Module):
    """~4.5M-parameter 100% from-scratch local spectral/residual FFC network with Top-2% LogSumExp pooling."""
    def __init__(self, in_ch: int = 4):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(in_ch, 48, 3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(48),
            nn.GELU(),
            nn.Conv2d(48, 64, 3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.GELU(),
        )
        self.s1 = nn.Sequential(FFCResBlock(64), FFCResBlock(64))
        self.down2 = nn.Sequential(
            nn.Conv2d(64, 128, 3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.GELU(),
        )
        self.s2 = nn.Sequential(FFCResBlock(128), FFCResBlock(128))
        self.down3 = nn.Sequential(
            nn.Conv2d(128, 192, 3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(192),
            nn.GELU(),
        )
        self.s3 = nn.Sequential(FFCResBlock(192), FFCResBlock(192))

        # Lightweight FPN fusion back to 1/4 resolution for fine small-area tampering!
        self.lat3 = nn.Conv2d(192, 96, 1)
        self.lat2 = nn.Conv2d(128, 96, 1)
        self.lat1 = nn.Conv2d(64, 96, 1)
        self.head = nn.Sequential(
            nn.Conv2d(96, 64, 3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.GELU(),
            nn.Conv2d(64, 1, 1),
        )
        # Learnable global bias initialized at 0
        self.pool_bias = nn.Parameter(torch.zeros(1))

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        f1 = spatial_median_center(self.s1(self.stem(x)))
        f2 = spatial_median_center(self.s2(self.down2(f1)))
        f3 = spatial_median_center(self.s3(self.down3(f2)))

        p2 = self.lat2(f2) + F.interpolate(self.lat3(f3), size=f2.shape[-2:], mode="bilinear", align_corners=False)
        p1 = self.lat1(f1) + F.interpolate(p2, size=f1.shape[-2:], mode="bilinear", align_corners=False)
        m_logit = self.head(p1).squeeze(1)  # (B, H/4, W/4)

        # Top-2% Spatial LogSumExp pooling (anti-dilution for 0.2%-5% tiny edits!)
        b = m_logit.shape[0]
        flat = m_logit.view(b, -1).float()
        k = max(8, int(round(0.02 * flat.shape[1])))
        topk_vals = torch.topk(flat, k=k, dim=1).values
        z_img = torch.logsumexp(topk_vals, dim=1) - math.log(float(k)) + self.pool_bias.float()
        return z_img, m_logit


def build_clean_native_train_pool() -> List[Dict[str, Any]]:
    items: List[Dict[str, Any]] = []
    # 1. native_dslr (2,000, strictly excluding loso_trad_*)
    dslr = json.loads((CLEAN_ROOT / "step4_arbiter/v3_pool/native_dslr/v3_native_dslr_manifest.json").read_text())
    for r in dslr:
        if r["dataset"] in ("native_dslr_splice", "native_dslr_copymove"):
            items.append({"dataset": "native_dslr", "gt_fake": bool(r["gt_fake"]), "path": r["native_path"], "bboxes": None})

    # 2. hd_png_inpaint_1024 (800, 400 TP w/ GT bboxes)
    hd_dir = CLEAN_ROOT / "step1_agent_rgb/stage2_calib_v3/hd_png_inpaint_1024"
    hd_meta = {Path(m["forged_path"]).name: m["bboxes"] for m in json.loads((hd_dir / "hd_tp_meta.json").read_text())}
    for r in json.loads((hd_dir / "hd_png_manifest.json").read_text()):
        bb = hd_meta.get(Path(r["native_path"]).name) if r["gt_fake"] else None
        items.append({"dataset": "hd_png_inpaint", "gt_fake": bool(r["gt_fake"]), "path": r["native_path"], "bboxes": bb})

    # 3. magicbrush_aigc (1,200, 600 TP w/ GT bboxes)
    mb_dir = CLEAN_ROOT / "step1_agent_rgb/train_raw/magicbrush_aigc"
    for p in sorted((mb_dir / "aigc_au").rglob("*.png")):
        items.append({"dataset": "magicbrush", "gt_fake": False, "path": str(p), "bboxes": None})
    for m in json.loads((mb_dir / "aigc_tp/aigc_tp.json").read_text()):
        items.append({"dataset": "magicbrush", "gt_fake": True, "path": str(mb_dir / "aigc_tp" / m["forged_path"]), "bboxes": m.get("bboxes")})

    # 4. inpaint_coco (824) + object_removal (622) [strictly excluding autosplice]
    l2p = json.loads((CLEAN_ROOT / "step4_arbiter/l2_v2_clean_pool_v3/l2_v2_pool_manifest.json").read_text())
    for r in l2p:
        if r["dataset"] in ("inpaint_coco", "object_removal"):
            items.append({"dataset": r["dataset"], "gt_fake": bool(r["gt_fake"]), "path": r["native_path"], "bboxes": None})

    # Balance source weights equally so every domain contributes equally
    missing = [x["path"] for x in items if not Path(x["path"]).exists()]
    assert not missing, f"Missing {len(missing)} native train files, e.g. {missing[:3]}"
    ds_list = sorted(set(x["dataset"] for x in items))
    n_tot = len(items)
    for ds in ds_list:
        for g in (False, True):
            sub = [x for x in items if x["dataset"] == ds and x["gt_fake"] == g]
            w = (n_tot / (2.0 * len(ds_list))) / max(1, len(sub))
            for x in sub:
                x["weight"] = float(w)
    return items


class NativeEvalFeatureDataset(Dataset):
    """Multi-worker CPU native feature extractor for fast full-resolution evaluation."""
    def __init__(self, rows: List[Dict[str, Any]], force_jpeg_q: Optional[int] = None):
        self.rows = rows
        self.force_jpeg_q = force_jpeg_q

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int):
        r = self.rows[idx]
        with Image.open(r["native_path"]) as im:
            rgb = np.asarray(im.convert("RGB"), dtype=np.uint8)
        h, w = rgb.shape[:2]
        tensors = []
        if max(h, w) <= 1280:
            feats = extract_4ch_native_features(rgb, do_rand_jpeg=False, force_jpeg_q=self.force_jpeg_q)
            ph = (16 - h % 16) % 16
            pw = (16 - w % 16) % 16
            if ph or pw:
                feats = np.pad(feats, ((0, 0), (0, ph), (0, pw)), mode="reflect")
            tensors.append(torch.from_numpy(feats))
        else:
            tile, stride = 1024, 768
            ys = list(range(0, max(1, h - tile + 1), stride))
            xs = list(range(0, max(1, w - tile + 1), stride))
            if ys[-1] + tile < h: ys.append(max(0, h - tile))
            if xs[-1] + tile < w: xs.append(max(0, w - tile))
            for y in ys:
                for x0 in xs:
                    sub = rgb[y : min(h, y + tile), x0 : min(w, x0 + tile)]
                    feats = extract_4ch_native_features(sub, do_rand_jpeg=False, force_jpeg_q=self.force_jpeg_q)
                    sh, sw = sub.shape[:2]
                    ph, pw = (16 - sh % 16) % 16, (16 - sw % 16) % 16
                    if ph or pw:
                        feats = np.pad(feats, ((0, 0), (0, ph), (0, pw)), mode="reflect")
                    tensors.append(torch.from_numpy(feats))
        return tensors, int(bool(r["gt_fake"])), float(r["z_mmf"]), int(r["idx"])


def _eval_collate(batch):
    return batch[0]


@torch.no_grad()
def eval_full_native_suite(
    model: nn.Module,
    rows: List[Dict[str, Any]],
    desc: str,
    force_jpeg_q: Optional[int] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, List[int]]:
    """Evaluate SpecNet-Lite on full native images (zero resizing, 1024-tile only if >1280px)."""
    model.eval()
    eval_ds = NativeEvalFeatureDataset(rows, force_jpeg_q=force_jpeg_q)
    eval_dl = DataLoader(eval_ds, batch_size=1, shuffle=False, num_workers=8, collate_fn=_eval_collate, worker_init_fn=_worker_init_fn)
    zs, gts, z_mmf, idxs = [], [], [], []
    for tensors, gt, zm, idx in tqdm(eval_dl, desc=desc, leave=False):
        if len(tensors) == 1:
            x = tensors[0].unsqueeze(0).to("cuda", non_blocking=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                z, _ = model(x)
            zv = float(z[0].item())
        else:
            tz = []
            for t in tensors:
                xt = t.unsqueeze(0).to("cuda", non_blocking=True)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    z, _ = model(xt)
                tz.append(float(z[0].item()))
            tz.sort(reverse=True)
            zv = float(np.mean(tz[: min(2, len(tz))]))
        zs.append(zv)
        gts.append(gt)
        z_mmf.append(zm)
        idxs.append(idx)
    return np.asarray(zs, dtype=np.float64), np.asarray(gts, dtype=int), np.asarray(z_mmf, dtype=np.float64), idxs


def main() -> None:
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(42)
    np.random.seed(42)
    random.seed(42)

    train_items = build_clean_native_train_pool()
    n_au = sum(not x["gt_fake"] for x in train_items)
    n_tp = sum(x["gt_fake"] for x in train_items)
    n_bb = sum(bool(x["bboxes"]) for x in train_items)
    print(f"[P0-2 POOL] 100% Native non-832 train pool: n={len(train_items)} (AU={n_au}, TP={n_tp}, TP_with_bbox={n_bb})", flush=True)

    model = SpecNetLite(in_ch=4).to("cuda")
    n_params = sum(p.numel() for p in model.parameters())
    print(f"[P0-2 MODEL] SpecNet-Lite from-scratch params = {n_params/1e6:.2f}M (ZERO external pretrained weights)", flush=True)

    ds = NativeSpectralDataset(train_items, crop_size=384, train=True)
    dl = DataLoader(ds, batch_size=16, shuffle=True, num_workers=10, pin_memory=True, drop_last=True, persistent_workers=True, worker_init_fn=_worker_init_fn)

    epochs = 15
    opt = torch.optim.AdamW(model.parameters(), lr=6e-4, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs * len(dl), eta_min=3e-5)

    for ep in range(1, epochs + 1):
        model.train()
        ep_loss = 0.0
        n_b = 0
        for feats, y, gt_m, m_mode, w in dl:
            feats = feats.to("cuda", non_blocking=True)
            y = y.to("cuda", non_blocking=True)
            gt_m = gt_m.to("cuda", non_blocking=True)
            m_mode = m_mode.to("cuda", non_blocking=True)
            w = w.to("cuda", non_blocking=True)

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                z_img, m_logit = model(feats)
            l_img = (F.binary_cross_entropy_with_logits(z_img, y, reduction="none") * w).mean()
            # Spatial mask supervision on AU (mode==1 -> all 0) & TP w/ valid bbox (mode==2)
            sup_m = (m_mode == 1) | (m_mode == 2)
            if sup_m.any():
                ml = m_logit[sup_m].float()
                gm = gt_m[sup_m].float()
                # Upweight positive pixels inside small masks (pos_weight=4.0)
                l_pix = F.binary_cross_entropy_with_logits(ml, gm, pos_weight=torch.tensor(4.0, device="cuda"))
            else:
                l_pix = torch.tensor(0.0, device="cuda")
            loss = l_img + 0.5 * l_pix
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            sched.step()
            ep_loss += float(loss.item())
            n_b += 1
        if ep in (1, 5, 10, 15):
            print(f"  [Epoch {ep:2d}/{epochs}] loss={ep_loss/max(1,n_b):.4f} elapsed={time.time()-t0:.1f}s", flush=True)

    torch.save(model.state_dict(), OUT_DIR / "specnet_lite_p0_2_ep15.pt")

    # Build clean OOD eval suites (strictly allowed dev sets, ZERO blind contact)
    c7_man = {int(r["idx"]): r for r in json.loads((CLEAN_ROOT / "step0_anchors/classic7_manifest.json").read_text())}
    c7_phys = {int(r["idx"]): r for r in json.loads((CLEAN_ROOT / "step3_phase2_cache/classic7_phys/frozen_mmfusion_v1_classic7.json").read_text())}
    pool_v3 = CLEAN_ROOT / "step4_arbiter/l2_v2_clean_pool_v3"
    as_man = [r for r in json.loads((pool_v3 / "l2_v2_pool_manifest.json").read_text()) if r["dataset"] == "autosplice"]
    as_phys = {int(r["idx"]): r for r in json.loads((pool_v3 / "phys_cache/frozen_mmfusion_v1_l2v2_v3_full.json").read_text())}
    sid_phys_list = json.loads((CLEAN_ROOT / "step3_phase2_cache/native_sidset_s500_probe/frozen_mmfusion_v1_native_sidset_s500.json").read_text())
    grip_man = json.loads((CLEAN_ROOT / "step4_arbiter/v4_probe/grip_manifest.json").read_text())
    grip_phys = {int(r["idx"]): r for r in json.loads((CLEAN_ROOT / "step4_arbiter/v4_probe/grip_phys/frozen_mmfusion_v1_grip_cmfd.json").read_text())}

    suites = {
        "autosplice": [{"idx": int(r["idx"]), "native_path": r["native_path"], "gt_fake": r["gt_fake"], "z_mmf": as_phys[int(r["idx"])]["z_mmf_v1"]} for r in as_man],
        "cocoglide":  [{"idx": int(r["idx"]), "native_path": r["native_path"], "gt_fake": r["gt_fake"], "z_mmf": c7_phys[int(r["idx"])]["z_mmf_v1"]} for r in c7_man.values() if r["dataset"] == "cocoglide"],
        "korus":      [{"idx": int(r["idx"]), "native_path": r["native_path"], "gt_fake": r["gt_fake"], "z_mmf": c7_phys[int(r["idx"])]["z_mmf_v1"]} for r in c7_man.values() if r["dataset"] == "korus"],
        "dso":        [{"idx": int(r["idx"]), "native_path": r["native_path"], "gt_fake": r["gt_fake"], "z_mmf": c7_phys[int(r["idx"])]["z_mmf_v1"]} for r in c7_man.values() if r["dataset"] == "dso"],
        "sid500_nat": [{"idx": int(r["idx"]), "native_path": r["native_path"], "gt_fake": r["gt_fake"], "z_mmf": r["z_mmf_v1"]} for r in sid_phys_list],
        "grip":       [{"idx": int(r["idx"]), "native_path": r["native_path"], "gt_fake": r["gt_fake"], "z_mmf": grip_phys[int(r["idx"])]["z_mmf_v1"]} for r in grip_man],
    }

    print("\n================ [P0-2 SpecNet-Lite] OOD FUSION SCORECARD ================", flush=True)
    raw_eval: Dict[str, Tuple[np.ndarray, np.ndarray, np.ndarray, List[int]]] = {}
    for sn, rows in suites.items():
        raw_eval[sn] = eval_full_native_suite(model, rows, f"Eval SpecNet {sn} ({len(rows)})")
    # Also evaluate SID-500 with uniform rejpg95 (codec-symmetry stress test!)
    raw_eval["sid500_rejpg95"] = eval_full_native_suite(model, suites["sid500_nat"], "Eval SpecNet sid500_rejpg95 (500)", force_jpeg_q=95)

    z_as, y_as, m_as, _ = raw_eval["autosplice"]
    std_spec = float(np.std(z_as)) + 1e-6
    std_mmf = 2.8391
    best_beta, best_as_auc = 0.0, float(roc_auc_score(y_as, m_as))
    for beta in (0.15, 0.25, 0.35, 0.50, 0.70):
        auc_b = float(roc_auc_score(y_as, m_as / std_mmf + beta * (z_as / std_spec)))
        if auc_b > best_as_auc:
            best_as_auc = auc_b
            best_beta = beta
    print(f"[AutoSplice Locked Fusion] std_spec={std_spec:.4f}, best_beta={best_beta:.2f} (AS MMF_AUC={roc_auc_score(y_as, m_as):.4f} -> Fused={best_as_auc:.4f})", flush=True)

    rep: Dict[str, Any] = {"wall_sec": round(time.time() - t0, 1), "n_params": n_params, "std_spec_as": round(std_spec, 4), "locked_beta": best_beta, "suites": {}}
    per_sample_scores: Dict[str, Dict[str, float]] = {}
    print(f"{'Suite':15s} | {'n':>4s} | {'Spec_AUC':>8s} | {'MMF_AUC':>7s} | {'Fused_AUC':>9s} | {'dAUC':>7s} | {'rho_res':>7s} | {'z_mean(AU/TP)':>18s}")
    for sn, (zs, ys, ms, idxs) in raw_eval.items():
        per_sample_scores[sn] = {str(i): round(float(v), 5) for i, v in zip(idxs, zs)}
        auc_s = float(roc_auc_score(ys, zs))
        auc_m = float(roc_auc_score(ys, ms))
        fused = ms / std_mmf + best_beta * (zs / std_spec)
        auc_f = float(roc_auc_score(ys, fused))
        r0 = float(np.corrcoef(zs[ys == 0], ms[ys == 0])[0, 1]) if (ys == 0).sum() > 2 else 0.0
        r1 = float(np.corrcoef(zs[ys == 1], ms[ys == 1])[0, 1]) if (ys == 1).sum() > 2 else 0.0
        rho_res = 0.5 * (r0 + r1)
        rep["suites"][sn] = {
            "n": len(ys),
            "spec_auc": round(auc_s, 4),
            "mmf_auc": round(auc_m, 4),
            "fused_auc": round(auc_f, 4),
            "delta_auc": round(auc_f - auc_m, 4),
            "rho_res": round(rho_res, 4),
            "z_mean": round(float(zs.mean()), 3),
            "z_au": round(float(zs[ys == 0].mean()), 3),
            "z_tp": round(float(zs[ys == 1].mean()), 3),
        }
        print(
            f"{sn:15s} | {len(ys):4d} | {auc_s:8.4f} | {auc_m:7.4f} | {auc_f:9.4f} | {auc_f - auc_m:+7.4f} | {rho_res:+7.3f} | "
            f"{zs.mean():+5.2f}({zs[ys==0].mean():+5.2f}/{zs[ys==1].mean():+5.2f})",
            flush=True,
        )

    save_json(OUT_DIR / "specnet_p0_2_scores.json", per_sample_scores)

    # Check streamlined v6.0 2-rule Go/No-Go gate
    as_d = rep["suites"]["autosplice"]["delta_auc"]
    cg_d = rep["suites"]["cocoglide"]["delta_auc"]
    s2_d = rep["suites"]["sid500_rejpg95"]["delta_auc"]
    dso_d = rep["suites"]["dso"]["delta_auc"]
    kor_d = rep["suites"]["korus"]["delta_auc"]
    grip_d = rep["suites"]["grip"]["delta_auc"]
    gate_go = (as_d >= 0.015) and ((cg_d >= 0.015) or (s2_d >= 0.015)) and (min(dso_d, kor_d, grip_d) >= -0.005)
    rep["gate_go"] = bool(gate_go)
    print(f"\n[P0-2 GATE VERDICT] {'GO (Promote SpecNet-Lite to Stage 1!)' if gate_go else 'NO-GO (Keep MMFv1 scalar clean; use View 3 spectral map in Arbiter v6.0 only!)'}", flush=True)
    save_json(OUT_DIR / "probe0_2_specnet_report.json", rep)
    print(f"[SAVED] {OUT_DIR / 'probe0_2_specnet_report.json'} in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()

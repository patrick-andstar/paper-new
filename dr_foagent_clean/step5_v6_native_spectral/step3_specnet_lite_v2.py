#!/usr/bin/env python3
"""Step 3B (P2 ~10-12 min GPU): Clean SpecNet-Lite v2 (15 ep) Probe.

Two surgical fixes vs Stage 0 SpecNet-Lite v1:
  1. COMPLETELY EXCLUDES `native_dslr` poison source (no .jpg + OpenCV Poisson artifacts!).
     Trains ONLY on 100% clean native PNG sources:
       - hd_png_inpaint_1024 (800, 400 TP w/ GT bbox)
       - magicbrush_aigc (1,200, 600 TP w/ GT bbox)
       - inpaint_coco (824)
       - object_removal (622)
     Total: 3,446 pure native PNG images (1,723 AU + 1,723 TP).
  2. Multi-scale 256px small-image training + cleaner native features:
     - 30% of training samples are paired-downsampled to max_side=256 (matching CocoGlide 256 regime)
       and cropped/trained at crop_size=256 (ZERO reflect padding on CocoGlide 256!), 70% native 1:1 256x256 crops.
     - Removes KV blur(15) (replaces with gradient-decorrelated KV), keeps ps=16 stride=8 local 2D-FFT HF.

Hard 2-Rule Go / No-Go Gate (must pass BOTH; otherwise immediately discard and NEVER pollute z_phys or View 3):
  - Rule 1: AutoSplice AND (CocoGlide OR SID-P2 rejpg95) fused dAUROC >= +0.015
  - Rule 2: DSO, Korus, GRIP fused dAUROC >= -0.005
"""

from __future__ import annotations

import gc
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

CLEAN_ROOT = Path("/root/autodl-tmp/dr_foagent_clean")
OUT_DIR = CLEAN_ROOT / "step5_v6_native_spectral/step3_phys_probe"
sys.path.insert(0, str(CLEAN_ROOT / "common"))
sys.path.insert(0, str(CLEAN_ROOT / "step5_v6_native_spectral"))

from metrics_and_io import save_json  # noqa: E402
from native_forensic_4view import (  # noqa: E402
    KV_KERNEL,
    _compute_local_fft_hf_ps16,
    _decorrelate_against_grad,
    assert_blind_allowlist,
)
from probe0_2_specnet_lite import SpecNetLite, robust_z_2d  # noqa: E402


def _worker_init_fn(worker_id: int) -> None:
    cv2.setNumThreads(1)
    seed = 1042 + worker_id
    random.seed(seed)
    np.random.seed(seed)


def extract_4ch_v2_features(rgb: np.ndarray, do_rand_jpeg: bool = False, force_jpeg_q: Optional[int] = None) -> np.ndarray:
    """Clean 4-ch native spectral features (NO KV blur(15), ps=16 stride=8 FFT)."""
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
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    grad = np.log1p(np.sqrt(gx * gx + gy * gy))

    kv = np.log1p(np.abs(cv2.filter2D(gray, cv2.CV_32F, KV_KERNEL)))
    ch0 = robust_z_2d(_decorrelate_against_grad(kv, grad))

    ch1 = robust_z_2d(_compute_local_fft_hf_ps16(gray, ps=16, stride=8))

    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    ok, buf = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
    re_bgr = cv2.imdecode(buf, cv2.IMREAD_COLOR) if ok else bgr
    ela = np.log1p(np.mean(np.abs(bgr.astype(np.float32) - re_bgr.astype(np.float32)), axis=-1))
    ch2 = robust_z_2d(_decorrelate_against_grad(ela, grad))

    ch3 = robust_z_2d(grad)
    return np.stack([ch0, ch1, ch2, ch3], axis=0)


class CleanPNGMultiScaleDataset(Dataset):
    def __init__(self, items: List[Dict[str, Any]], crop_size: int = 256, small_prob: float = 0.30, train: bool = True):
        self.items = items
        self.crop_size = crop_size
        self.small_prob = small_prob
        self.train = train

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int):
        it = self.items[idx]
        with Image.open(it["path"]) as im:
            im_rgb = im.convert("RGB")
            w, h = im_rgb.size
            bboxes = it.get("bboxes")
            # 30% small-image 256px multiscale downsampling (matches CocoGlide 256!)
            if self.train and random.random() < self.small_prob and max(w, h) > 256:
                scale = 256.0 / float(max(w, h))
                nw = max(self.crop_size, int(round(w * scale))) if min(w, h) * scale >= 200 else max(128, int(round(w * scale)))
                nh = max(self.crop_size, int(round(h * scale))) if min(w, h) * scale >= 200 else max(128, int(round(h * scale)))
                # Preserve exact aspect ratio at max_side=256 (or 256x256 for square)
                nw = max(128, int(round(w * scale)))
                nh = max(128, int(round(h * scale)))
                sx, sy = nw / float(w), nh / float(h)
                im_rgb = im_rgb.resize((nw, nh), Image.Resampling.LANCZOS)
                if bboxes:
                    bboxes = [[b[0] * sx, b[1] * sy, b[2] * sx, b[3] * sy] for b in bboxes]
            rgb = np.asarray(im_rgb, dtype=np.uint8)

        h, w = rgb.shape[:2]
        cs = self.crop_size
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
        mask_mode = 0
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
            if gt_mask.sum() >= 32:
                mask_mode = 2

        if self.train and random.random() < 0.5:
            crop_rgb = np.ascontiguousarray(crop_rgb[:, ::-1])
            gt_mask = np.ascontiguousarray(gt_mask[:, ::-1])
        if self.train and random.random() < 0.5:
            crop_rgb = np.ascontiguousarray(crop_rgb[::-1, :])
            gt_mask = np.ascontiguousarray(gt_mask[::-1, :])

        feats = extract_4ch_v2_features(crop_rgb, do_rand_jpeg=self.train)
        gt_m4 = cv2.resize(gt_mask, (cs // 4, cs // 4), interpolation=cv2.INTER_AREA)
        return (
            torch.from_numpy(feats),
            torch.tensor(1.0 if it["gt_fake"] else 0.0, dtype=torch.float32),
            torch.from_numpy((gt_m4 > 0.25).astype(np.float32)),
            torch.tensor(mask_mode, dtype=torch.long),
            torch.tensor(float(it["weight"]), dtype=torch.float32),
        )


def build_pure_png_train_pool() -> List[Dict[str, Any]]:
    """Strictly pure native PNG pool — ZERO native_dslr (.jpg/Poisson poison)."""
    items: List[Dict[str, Any]] = []
    # 1. hd_png_inpaint_1024 (800)
    hd_dir = CLEAN_ROOT / "step1_agent_rgb/stage2_calib_v3/hd_png_inpaint_1024"
    hd_meta = {Path(m["forged_path"]).name: m["bboxes"] for m in json.loads((hd_dir / "hd_tp_meta.json").read_text())}
    for r in json.loads((hd_dir / "hd_png_manifest.json").read_text()):
        bb = hd_meta.get(Path(r["native_path"]).name) if r["gt_fake"] else None
        items.append({"dataset": "hd_png_inpaint", "gt_fake": bool(r["gt_fake"]), "path": r["native_path"], "bboxes": bb})

    # 2. magicbrush_aigc (1,200)
    mb_dir = CLEAN_ROOT / "step1_agent_rgb/train_raw/magicbrush_aigc"
    for p in sorted((mb_dir / "aigc_au").rglob("*.png")):
        items.append({"dataset": "magicbrush", "gt_fake": False, "path": str(p), "bboxes": None})
    for m in json.loads((mb_dir / "aigc_tp/aigc_tp.json").read_text()):
        items.append({"dataset": "magicbrush", "gt_fake": True, "path": str(mb_dir / "aigc_tp" / m["forged_path"]), "bboxes": m.get("bboxes")})

    # 3. inpaint_coco (824) + object_removal (622) [excludes autosplice]
    l2p = json.loads((CLEAN_ROOT / "step4_arbiter/l2_v2_clean_pool_v3/l2_v2_pool_manifest.json").read_text())
    for r in l2p:
        if r["dataset"] in ("inpaint_coco", "object_removal"):
            items.append({"dataset": r["dataset"], "gt_fake": bool(r["gt_fake"]), "path": r["native_path"], "bboxes": None})

    assert all(Path(x["path"]).is_file() and Path(x["path"]).suffix.lower() == ".png" for x in items), "Expected 100% pure PNG pool!"
    ds_list = sorted(set(x["dataset"] for x in items))
    n_tot = len(items)
    for ds in ds_list:
        for g in (False, True):
            sub = [x for x in items if x["dataset"] == ds and x["gt_fake"] == g]
            w = (n_tot / (2.0 * len(ds_list))) / max(1, len(sub))
            for x in sub:
                x["weight"] = float(w)
    return items


class EvalV2Dataset(Dataset):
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
            feats = extract_4ch_v2_features(rgb, do_rand_jpeg=False, force_jpeg_q=self.force_jpeg_q)
            ph, pw = (16 - h % 16) % 16, (16 - w % 16) % 16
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
                    feats = extract_4ch_v2_features(sub, do_rand_jpeg=False, force_jpeg_q=self.force_jpeg_q)
                    sh, sw = sub.shape[:2]
                    ph, pw = (16 - sh % 16) % 16, (16 - sw % 16) % 16
                    if ph or pw:
                        feats = np.pad(feats, ((0, 0), (0, ph), (0, pw)), mode="reflect")
                    tensors.append(torch.from_numpy(feats))
        return tensors, int(bool(r["gt_fake"])), float(r["z_mmf"]), int(r["idx"])


def _eval_collate(batch):
    return batch[0]


@torch.no_grad()
def eval_suite_v2(model: nn.Module, rows: List[Dict[str, Any]], desc: str, force_jpeg_q: Optional[int] = None):
    model.eval()
    dl = DataLoader(EvalV2Dataset(rows, force_jpeg_q=force_jpeg_q), batch_size=1, shuffle=False, num_workers=8, collate_fn=_eval_collate, worker_init_fn=_worker_init_fn)
    zs, gts, z_mmf, idxs = [], [], [], []
    for tensors, gt, zm, idx in tqdm(dl, desc=desc, leave=False):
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
        zs.append(zv); gts.append(gt); z_mmf.append(zm); idxs.append(idx)
    return np.asarray(zs, dtype=np.float64), np.asarray(gts, dtype=int), np.asarray(z_mmf, dtype=np.float64), idxs


def main() -> None:
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(42)
    np.random.seed(42)
    random.seed(42)

    train_items = build_pure_png_train_pool()
    print(f"[STEP 3B SpecNet-Lite v2] Pure PNG train pool n={len(train_items)} (ZERO native_dslr), crop=256 (30% 256px multiscale)", flush=True)

    model = SpecNetLite(in_ch=4).to("cuda")
    ds = CleanPNGMultiScaleDataset(train_items, crop_size=256, small_prob=0.30, train=True)
    dl = DataLoader(ds, batch_size=24, shuffle=True, num_workers=10, pin_memory=True, drop_last=True, persistent_workers=True, worker_init_fn=_worker_init_fn)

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
            sup_m = (m_mode == 1) | (m_mode == 2)
            l_pix = F.binary_cross_entropy_with_logits(m_logit[sup_m].float(), gt_m[sup_m].float(), pos_weight=torch.tensor(4.0, device="cuda")) if sup_m.any() else torch.tensor(0.0, device="cuda")
            loss = l_img + 0.5 * l_pix
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            sched.step()
            ep_loss += float(loss.item())
            n_b += 1
        if ep in (1, 5, 10, 15):
            print(f"  [Epoch {ep:2d}/{epochs}] loss={ep_loss/max(1,n_b):.4f} elapsed={time.time()-t0:.1f}s", flush=True)

    # Evaluate on strictly allowed dev suites
    c7_man = {int(r["idx"]): r for r in json.loads((CLEAN_ROOT / "step0_anchors/classic7_manifest.json").read_text())}
    c7_phys = {int(r["idx"]): r for r in json.loads((CLEAN_ROOT / "step3_phase2_cache/classic7_phys/frozen_mmfusion_v1_classic7.json").read_text())}
    pool_v3 = CLEAN_ROOT / "step4_arbiter/l2_v2_clean_pool_v3"
    as_man = [r for r in json.loads((pool_v3 / "l2_v2_pool_manifest.json").read_text()) if r["dataset"] == "autosplice"]
    as_phys = {int(r["idx"]): r for r in json.loads((pool_v3 / "phys_cache/frozen_mmfusion_v1_l2v2_v3_full.json").read_text())}
    sid_phys = json.loads((CLEAN_ROOT / "step3_phase2_cache/native_sidset_s500_probe/frozen_mmfusion_v1_native_sidset_s500.json").read_text())
    grip_man = json.loads((CLEAN_ROOT / "step4_arbiter/v4_probe/grip_manifest.json").read_text())
    grip_phys = {int(r["idx"]): r for r in json.loads((CLEAN_ROOT / "step4_arbiter/v4_probe/grip_phys/frozen_mmfusion_v1_grip_cmfd.json").read_text())}

    suites = {
        "autosplice": [{"idx": int(r["idx"]), "native_path": r["native_path"], "gt_fake": r["gt_fake"], "z_mmf": as_phys[int(r["idx"])]["z_mmf_v1"]} for r in as_man],
        "cocoglide":  [{"idx": int(r["idx"]), "native_path": r["native_path"], "gt_fake": r["gt_fake"], "z_mmf": c7_phys[int(r["idx"])]["z_mmf_v1"]} for r in c7_man.values() if r["dataset"] == "cocoglide"],
        "korus":      [{"idx": int(r["idx"]), "native_path": r["native_path"], "gt_fake": r["gt_fake"], "z_mmf": c7_phys[int(r["idx"])]["z_mmf_v1"]} for r in c7_man.values() if r["dataset"] == "korus"],
        "dso":        [{"idx": int(r["idx"]), "native_path": r["native_path"], "gt_fake": r["gt_fake"], "z_mmf": c7_phys[int(r["idx"])]["z_mmf_v1"]} for r in c7_man.values() if r["dataset"] == "dso"],
        "sid500_nat": [{"idx": int(r["idx"]), "native_path": r["native_path"], "gt_fake": r["gt_fake"], "z_mmf": r["z_mmf_v1"]} for r in sid_phys],
        "grip":       [{"idx": int(r["idx"]), "native_path": r["native_path"], "gt_fake": r["gt_fake"], "z_mmf": grip_phys[int(r["idx"])]["z_mmf_v1"]} for r in grip_man],
    }
    assert_blind_allowlist([r["native_path"] for rows in suites.values() for r in rows])

    raw_eval = {}
    for sn, rows in suites.items():
        raw_eval[sn] = eval_suite_v2(model, rows, f"Eval SpecNet-v2 {sn} ({len(rows)})")
    raw_eval["sid500_rejpg95"] = eval_suite_v2(model, suites["sid500_nat"], "Eval SpecNet-v2 sid500_rejpg95 (500)", force_jpeg_q=95)

    z_as, y_as, m_as, _ = raw_eval["autosplice"]
    std_spec = float(np.std(z_as)) + 1e-6
    std_mmf = 2.8391
    best_beta, best_as_auc = 0.0, float(roc_auc_score(y_as, m_as))
    for beta in (0.15, 0.25, 0.35, 0.50, 0.70):
        auc_b = float(roc_auc_score(y_as, m_as / std_mmf + beta * (z_as / std_spec)))
        if auc_b > best_as_auc:
            best_as_auc = auc_b
            best_beta = beta

    rep: Dict[str, Any] = {"wall_sec": round(time.time() - t0, 1), "std_spec_as": round(std_spec, 4), "locked_beta": best_beta, "suites": {}}
    print(f"\n================ [STEP 3B SpecNet-Lite v2] SCORECARD (beta={best_beta:.2f}) ================")
    print(f"{'Suite':15s} | {'n':>4s} | {'Spec_AUC':>8s} | {'MMF_AUC':>7s} | {'Fused_AUC':>9s} | {'dAUC':>7s}")
    for sn, (zs, ys, ms, _) in raw_eval.items():
        auc_s = float(roc_auc_score(ys, zs))
        auc_m = float(roc_auc_score(ys, ms))
        auc_f = float(roc_auc_score(ys, ms / std_mmf + best_beta * (zs / std_spec)))
        rep["suites"][sn] = {"n": len(ys), "spec_auc": round(auc_s, 4), "mmf_auc": round(auc_m, 4), "fused_auc": round(auc_f, 4), "delta_auc": round(auc_f - auc_m, 4)}
        print(f"{sn:15s} | {len(ys):4d} | {auc_s:8.4f} | {auc_m:7.4f} | {auc_f:9.4f} | {auc_f - auc_m:+7.4f}", flush=True)

    as_d = rep["suites"]["autosplice"]["delta_auc"]
    cg_d = rep["suites"]["cocoglide"]["delta_auc"]
    s2_d = rep["suites"]["sid500_rejpg95"]["delta_auc"]
    dso_d = rep["suites"]["dso"]["delta_auc"]
    kor_d = rep["suites"]["korus"]["delta_auc"]
    grip_d = rep["suites"]["grip"]["delta_auc"]
    gate_go = (as_d >= 0.015) and ((cg_d >= 0.015) or (s2_d >= 0.015)) and (min(dso_d, kor_d, grip_d) >= -0.005)
    rep["gate_go"] = bool(gate_go)

    if gate_go:
        torch.save(model.state_dict(), OUT_DIR / "specnet_lite_v2_ep15.pt")
        print("[STEP 3B VERDICT] GO -> Saved specnet_lite_v2_ep15.pt for V3 testing!", flush=True)
    else:
        print("[STEP 3B VERDICT] NO-GO -> Discarding SpecNet-Lite v2 cleanly (ZERO pollution of z_phys or View 3)!", flush=True)

    save_json(OUT_DIR / "step3b_specnet_v2_report.json", rep)
    del model
    gc.collect()
    torch.cuda.empty_cache()
    print(f"[SAVED] {OUT_DIR / 'step3b_specnet_v2_report.json'} in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()

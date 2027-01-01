#!/usr/bin/env python3
"""P8 (4C-v2.6 Formal Candidate): Clean Zero-GrayBar Color-3View 832 + 100% PNG 3-Source + 2-Epoch StageA/B + CG-BARF.

Combines EVERY proven winning mechanism from 4C-v2 and P7 while eliminating ALL root causes of P7's underperformance
on DSO/Korus/AutoSplice:
  1. Restores 4C-v2's crisp Color-RGB + zero-tint Orange->Red (pm>=0.20) View 3 WITHOUT letterbox gray bars
     (fixes P7's Grayscale+JET washout that dropped DSO correlation to 0.409 & DSO r0 AUC from 0.875 to 0.540!).
  2. Restores 4C-v2's focused close-up View 2 via strict square crop (`expand=1.55`, `min_side=max(192, 0.22*min(W,H))`,
     clamped `<= min(W,H)`) -> exact 1:1 native aspect ratio, ZERO gray bars, 100% identical train/eval crop geometry!
  3. Keeps P7's 100% PNG 3-source pool (`inpaint_coco 512px + object_removal 640px + hd_png_inpaint 1024px`, n=814),
     neutral prompt (ZERO 1-bit Simpson inversion), CB-CBC patched boxes, and fp32-safe Aligner promotion (`max|dz|=0`).
  4. Trains for 4C-v2's full 2.0-epoch convergence (Stage A 102 steps Direct BCE + Stage B 24 steps BARF Joint),
     selecting the single winning checkpoint STRICTLY on external AutoSplice-200 LOSO (zero dev-set peeking on C7/SID!).
  5. Reloads the winning checkpoint from disk, verifies fp32 reload parity & bs=4 vs bs=1 parity, runs the SID-P2
     gray-bar shortcut audit (`|corr_au| <= 0.15`), and scores all 5 full suites (2,018 disagreements).
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import random
import shutil
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageFile
from sklearn.metrics import roc_auc_score
from tqdm import tqdm

ImageFile.LOAD_TRUNCATED_IMAGES = True
Image.MAX_IMAGE_PIXELS = None
os.environ["MAX_PIXELS"] = "1003520"

CLEAN_ROOT = Path("/root/autodl-tmp/dr_foagent_clean")
PROBE_ROOT = CLEAN_ROOT / "step4_arbiter/v4_probe"
sys.path.insert(0, str(CLEAN_ROOT / "common"))
sys.path.insert(0, str(CLEAN_ROOT / "step4_arbiter"))

from eval_routeA_end2end import build_prompt_text  # noqa: E402
from metrics_and_io import save_json  # noqa: E402
from render_forensic_4view import pick_largest_valid_rgb_box_native, unletterbox_pm832  # noqa: E402


def safe_auc(y: List[int], s: List[float]) -> Optional[float]:
    if len(y) < 2 or len(set(y)) < 2:
        return None
    return float(roc_auc_score(y, s))


def pearson_corr(x: List[float], y: List[float]) -> Optional[float]:
    if len(x) < 3:
        return None
    xa, ya = np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64)
    if float(xa.std()) < 1e-12 or float(ya.std()) < 1e-12:
        return None
    return round(float(np.corrcoef(xa, ya)[0, 1]), 4)


def compute_focused_square_crop(
    raw_box: Optional[Sequence[float]],
    orig_w: int,
    orig_h: int,
    expand_factor: float = 1.55,
    min_side_abs: float = 192.0,
    min_side_frac: float = 0.22,
) -> List[int]:
    """Strict square native crop clamped inside [0, orig_w] x [0, orig_h] (zero gray bars, zero distortion)."""
    min_dim = min(orig_w, orig_h)
    if raw_box is None or len(raw_box) != 4:
        side = max(16, min(min_dim, int(round(0.70 * min_dim))))
        x1 = (orig_w - side) // 2
        y1 = (orig_h - side) // 2
        return [x1, y1, x1 + side, y1 + side]

    bx1, by1, bx2, by2 = [float(v) for v in raw_box]
    bx1, bx2 = max(0.0, min(orig_w, min(bx1, bx2))), max(0.0, min(orig_w, max(bx1, bx2)))
    by1, by2 = max(0.0, min(orig_h, min(by1, by2))), max(0.0, min(orig_h, max(by1, by2)))
    bw = max(1.0, bx2 - bx1)
    bh = max(1.0, by2 - by1)
    cx = 0.5 * (bx1 + bx2)
    cy = 0.5 * (by1 + by2)

    min_side = max(min_side_abs, min_side_frac * float(min_dim))
    side_f = max(max(bw, bh) * expand_factor, min_side)
    side = max(16, min(min_dim, int(round(side_f))))

    x1 = int(round(cx - 0.5 * side))
    y1 = int(round(cy - 0.5 * side))
    x1 = max(0, min(orig_w - side, x1))
    y1 = max(0, min(orig_h - side, y1))
    return [x1, y1, x1 + side, y1 + side]


def select_raw_box_eval(
    rgb_pred: bool,
    rgb_rec: Dict[str, Any],
    phys_rec: Dict[str, Any],
    orig_w: int,
    orig_h: int,
    patched_boxes: Optional[List[List[float]]] = None,
) -> Tuple[Optional[List[float]], str]:
    if rgb_pred:
        raw_box = pick_largest_valid_rgb_box_native(rgb_rec.get("pred_boxes"), orig_w, orig_h)
        if raw_box is not None:
            return raw_box, "rgb_box"
        if patched_boxes:
            raw_box = pick_largest_valid_rgb_box_native(patched_boxes, orig_w, orig_h)
            if raw_box is not None:
                return raw_box, "rgb_box_patched"

    peak_roi = phys_rec.get("peak_roi_xyxy")
    peak_area = float(phys_rec.get("peak_roi_area_frac") or 0.0)
    m_max = float(phys_rec.get("m_max") or 0.0)
    if peak_roi is not None and m_max >= 0.20 and peak_area < 0.85:
        return [float(v) for v in peak_roi], "phys_peak"
    return None, "center70"


def render_clean_3view_color_nogray(
    native_path: str,
    pm832_lb_path: str,
    crop_xyxy: Sequence[int],
    orig_w: int,
    orig_h: int,
    canvas_size: int = 832,
) -> List[Image.Image]:
    """Zero-gray-bar Color 3-View combining 4C-v2's crisp zero-tint View 3 with P7's zero-gray-bar layout:
      V1 (Global RGB): Direct resize to canvas_size x canvas_size (ZERO gray bars)
      V2 (Local 1:1 RGB): Focused native square crop resized to canvas_size x canvas_size (ZERO gray bars, 1:1 AR)
      V3 (Color Global Heatmap): Full-color V1 + zero-tint Orange->Red overlay ONLY where pm >= 0.20 + 2px cyan crop box
    """
    with Image.open(native_path) as im:
        im_rgb = im.convert("RGB")
        w, h = im_rgb.size
        v1 = im_rgb.resize((canvas_size, canvas_size), Image.Resampling.LANCZOS)

        x1, y1, x2, y2 = [int(v) for v in crop_xyxy]
        x1, y1 = max(0, min(w - 1, x1)), max(0, min(h - 1, y1))
        x2, y2 = max(x1 + 1, min(w, x2)), max(y1 + 1, min(h, y2))
        v2 = im_rgb.crop((x1, y1, x2, y2)).resize((canvas_size, canvas_size), Image.Resampling.LANCZOS)

    # V3: Unletterboxed pm directly resized to canvas_size over full-color V1 with 4C-v2 exact zero-tint Orange->Red
    pm_valid = unletterbox_pm832(pm832_lb_path, orig_w, orig_h)
    pm_f = cv2.resize(pm_valid, (canvas_size, canvas_size), interpolation=cv2.INTER_LINEAR).astype(np.float32)
    t = np.clip((pm_f - 0.20) / 0.80, 0.0, 1.0)
    alpha = np.where(pm_f < 0.20, 0.0, t * 0.50)[:, :, None]

    ov_r = np.full_like(pm_f, 255.0)
    ov_g = 165.0 * (1.0 - t)
    ov_b = np.zeros_like(pm_f)
    overlay = np.stack([ov_r, ov_g, ov_b], axis=-1)

    base_arr = np.asarray(v1, dtype=np.float32)
    v3_arr = np.clip(base_arr * (1.0 - alpha) + overlay * alpha, 0, 255).astype(np.uint8)

    bx1 = max(0, min(canvas_size - 1, int(round(x1 * canvas_size / float(orig_w)))))
    by1 = max(0, min(canvas_size - 1, int(round(y1 * canvas_size / float(orig_h)))))
    bx2 = max(bx1 + 1, min(canvas_size - 1, int(round(x2 * canvas_size / float(orig_w)))))
    by2 = max(by1 + 1, min(canvas_size - 1, int(round(y2 * canvas_size / float(orig_h)))))
    cv2.rectangle(v3_arr, (bx1, by1), (bx2, by2), (0, 255, 255), 2)
    return [v1, v2, Image.fromarray(v3_arr, mode="RGB")]


def barf_fuse_torch(
    a: float, b: float, zv: torch.Tensor,
    delta_max: float = 0.65, temp: float = 2.5, kappa: float = 0.6, beta: float = 1.5,
) -> torch.Tensor:
    z_sum = a + b
    rp = a > 0.0
    e = torch.tanh(zv / temp)
    w = math.exp(-kappa * abs(z_sum)) if rp else math.exp(-beta * max(0.0, b)) * math.exp(-kappa * abs(z_sum))
    return z_sum + w * delta_max * e


def make_fusion_fn(
    mode: str = "baseline",
    dz: float = 1.2,
    delta_max: float = 0.65,
    temp: float = 2.5,
    kappa: float = 0.6,
    beta: float = 1.5,
    g: float = 0.20,
    confirm_only: bool = False,
    rp1_only: bool = False,
    b_cut: Optional[float] = None,
    min_abs_z_sum: float = 0.03,
):
    def f(a: float, b: float, zv: float) -> float:
        zs = a + b
        rp = a > 0.0
        pp = b > 0.0
        if mode == "baseline" or rp == pp or abs(zs) < min_abs_z_sum:
            return zs
        if mode == "hard_cgbarf":
            if abs(zv) < dz:
                return zs
            e = math.tanh(zv / temp)
            if rp:
                return zs + math.exp(-kappa * abs(zs)) * delta_max * e
            if rp1_only or (confirm_only and e < 0.0):
                return zs
            if b_cut is not None and b > b_cut and e < 0.0:
                return zs
            return zs + math.exp(-beta * max(0.0, b)) * math.exp(-kappa * abs(zs)) * delta_max * e
        elif mode == "soft_lin_barf":
            ze = math.copysign(max(0.0, abs(zv) - dz), zv)
            if rp:
                return zs + g * ze
            if rp1_only or (confirm_only and ze < 0.0):
                return zs
            if b_cut is not None and b > b_cut and ze < 0.0:
                return zs
            w = math.exp(-beta * max(0.0, b)) if ze < 0.0 else 1.0
            return zs + w * g * ze
        elif mode == "soft_tan_barf":
            ze = math.copysign(max(0.0, abs(zv) - dz), zv)
            e = math.tanh((g * ze) / delta_max)
            if rp:
                return zs + math.exp(-kappa * abs(zs)) * delta_max * e
            if rp1_only or (confirm_only and ze < 0.0):
                return zs
            if b_cut is not None and b > b_cut and ze < 0.0:
                return zs
            w = math.exp(-beta * max(0.0, b)) if ze < 0.0 else 1.0
            return zs + w * math.exp(-kappa * abs(zs)) * delta_max * e
        raise ValueError(f"Unknown mode {mode}")
    return f


def eval_suite(all_rows: List[Dict[str, Any]], split_name: str, smap: Dict[str, float], fuse_fn) -> Dict[str, Any]:
    ds_list = sorted(set(r["dataset"] for r in all_rows))
    tot_c = nc1_c = nc1_n = 0
    w2r = r2w = rp1_net = rp0_net = 0
    aucs, fprs = [], []
    per_ds = {}
    for ds in ds_list:
        sub = [r for r in all_rows if r["dataset"] == ds]
        gts, scs = [], []
        c = fp = au = 0
        for r in sub:
            zf = float(r["z_sum"])
            if r["dis"]:
                k = f"{split_name}:{r['idx']}_{int(r['rp'])}"
                if k in smap:
                    zf = fuse_fn(float(r["a"]), float(r["b"]), float(smap[k]))
                    if (zf > 0) != (float(r["z_sum"]) > 0):
                        if (zf > 0) == bool(r["gt_fake"]):
                            w2r += 1
                            rp1_net += 1 if r["rp"] else 0
                            rp0_net += 0 if r["rp"] else 1
                        else:
                            r2w += 1
                            rp1_net -= 1 if r["rp"] else 0
                            rp0_net -= 0 if r["rp"] else 1
            pred = zf > 0
            if pred == bool(r["gt_fake"]):
                c += 1
            if not bool(r["gt_fake"]):
                au += 1
                if pred:
                    fp += 1
            gts.append(int(bool(r["gt_fake"])))
            scs.append(zf)
        tot_c += c
        if ds != "casia1":
            nc1_c += c
            nc1_n += len(sub)
        a_ds = safe_auc(gts, scs)
        if a_ds is not None:
            aucs.append(a_ds)
        if au > 0:
            fprs.append(fp / au)
        per_ds[ds] = {"acc": round(c / len(sub), 4), "auroc": round(a_ds, 4) if a_ds is not None else None}
    return {
        "w_acc": round(tot_c / len(all_rows), 4),
        "nc1_acc": round(nc1_c / nc1_n, 4) if nc1_n else None,
        "macro_auroc": round(sum(aucs) / len(aucs), 4) if aucs else None,
        "macro_fpr": round(sum(fprs) / len(fprs), 4) if fprs else None,
        "net": w2r - r2w, "w2r": w2r, "r2w": r2w, "rp1_net": rp1_net, "rp0_net": rp0_net, "per_ds": per_ds,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stageA-steps", type=int, default=102)
    ap.add_argument("--stageB-steps", type=int, default=24)
    ap.add_argument("--grad-accum", type=int, default=16)
    ap.add_argument("--lr-llm-a", type=float, default=2.0e-5)
    ap.add_argument("--lr-vis-a", type=float, default=1.0e-5)
    ap.add_argument("--lr-llm-b", type=float, default=1.0e-5)
    ap.add_argument("--lr-vis-b", type=float, default=5.0e-6)
    ap.add_argument("--weight-decay", type=float, default=0.05)
    ap.add_argument("--out-dir", default=str(PROBE_ROOT / "p8_v26_color3view_2ep"))
    args = ap.parse_args()

    t0 = time.time()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(42)
    np.random.seed(42)
    random.seed(42)

    # 1. Load 100% PNG 3-source clean pool (ZERO native_dslr OpenCV Poisson, ZERO jpg/png shortcut)
    tr_v3 = json.loads((CLEAN_ROOT / "step4_arbiter/v3_pool/dataset_l2_v3/train_l2_v3.json").read_text())
    train_items = [dict(r) for r in tr_v3 if r["dataset"] in ("inpaint_coco", "object_removal", "hd_png_inpaint")]
    assert all(Path(r["native_path"]).suffix.lower() == ".png" for r in train_items), "Expected 100% PNG pool!"

    # Recompute focused square crops on train_items so train & eval crop geometry match 100% identically
    for r in train_items:
        r["crop_v26"] = compute_focused_square_crop(r.get("raw_box_xyxy"), int(r["orig_w"]), int(r["orig_h"]))
    tr_sides = [r["crop_v26"][2] - r["crop_v26"][0] for r in train_items]

    # Balanced source x class x quad weights (capped <= 2.5)
    n_tr = len(train_items)
    w_tr = np.ones(n_tr, dtype=np.float64)
    ds_list = sorted(set(r["dataset"] for r in train_items))
    for _ in range(25):
        for ds in ds_list:
            for g in (False, True):
                m = np.array([r["dataset"] == ds and bool(r["gt_fake"]) == g for r in train_items])
                if m.any():
                    w_tr[m] *= (n_tr / (2.0 * len(ds_list))) / w_tr[m].sum()
        for q in ("Q2_FP", "Q2_FN", "Q3_FP", "Q3_FN"):
            m = np.array([r["quad"] == q for r in train_items])
            if m.any():
                w_tr[m] *= (n_tr / 4.0) / w_tr[m].sum()
        w_tr = np.clip(w_tr, 0.25, 2.5)
    for g in (False, True):
        m = np.array([bool(r["gt_fake"]) == g for r in train_items])
        w_tr[m] *= (n_tr / 2.0) / w_tr[m].sum()

    print(
        f"[P8 POOL] 100% PNG 3-source pool: n={n_tr} ({ {ds: sum(r['dataset']==ds for r in train_items) for ds in ds_list} }), "
        f"focused crop side med={np.median(tr_sides):.0f} (p10={np.percentile(tr_sides,10):.0f}, p90={np.percentile(tr_sides,90):.0f})",
        flush=True,
    )

    # 2. Load v4_probe_manifest & compute identical focused square crop boxes for all 2,018 eval items
    pkg = json.loads((PROBE_ROOT / "v4_probe_manifest.json").read_text())
    eval_items = [dict(x) for x in pkg["dis_items"] if x["split"] != "fit_clean"]

    patch_dir = CLEAN_ROOT / "step4_arbiter/v3_cbcbc_patched_boxes"
    c7_rgb = {int(r["idx"]): r for r in json.loads((CLEAN_ROOT / "step1_agent_rgb/eval_runs/md_step200/classic7_merged.json").read_text())}
    c7_phys = {int(r["idx"]): r for r in json.loads((CLEAN_ROOT / "step3_phase2_cache/classic7_phys/frozen_mmfusion_v1_classic7.json").read_text())}
    c7_pat = json.loads((patch_dir / "classic7_patched_boxes.json").read_text())

    pool_v3 = CLEAN_ROOT / "step4_arbiter/l2_v2_clean_pool_v3"
    as_rgb = {int(r["idx"]): r for r in json.loads((pool_v3 / "rgb_cache_md200/l2v2_v3_pool_merged.json").read_text())}
    as_phys = {int(r["idx"]): r for r in json.loads((pool_v3 / "phys_cache/frozen_mmfusion_v1_l2v2_v3_full.json").read_text())}
    as_pat = json.loads((patch_dir / "autosplice_loso_patched_boxes.json").read_text())

    sid_dir = CLEAN_ROOT / "step3_phase2_cache/native_sidset_s500_probe"
    sid_phys = {int(r["idx"]): r for r in json.loads((sid_dir / "frozen_mmfusion_v1_native_sidset_s500.json").read_text())}
    sid_p1_rgb = {int(r["idx"]): r for r in json.loads((sid_dir / "md200_rgb_mapped.json").read_text())}
    sid_p2_raw = {int(r["idx"]): r for r in json.loads((sid_dir / "md_step200_native_png832_exact.json").read_text())}
    sid_p2_rgb = {}
    for k, rec in sid_p2_raw.items():
        mr = dict(sid_p1_rgb[k])
        mr["z_rgb_exact"] = float(rec["z_rgb_exact"])
        mr["pred_fake"] = bool(float(rec["z_rgb_exact"]) > 0.0)
        if not mr["pred_fake"]:
            mr["pred_boxes"] = []
            mr["has_valid_box"] = False
        sid_p2_rgb[k] = mr
    p1_pat = json.loads((patch_dir / "sid500_p1_hf_patched_boxes.json").read_text())
    p2_pat = json.loads((patch_dir / "sid500_p2_png_patched_boxes.json").read_text())
    grip_rgb = {int(r["idx"]): r for r in json.loads((PROBE_ROOT / "grip_rgb/grip_cmfd_merged.json").read_text())}
    grip_phys = {int(r["idx"]): r for r in json.loads((PROBE_ROOT / "grip_phys/frozen_mmfusion_v1_grip_cmfd.json").read_text())}

    for it in eval_items:
        sp, idx, rp = it["split"], int(it["idx"]), bool(it["rp"])
        if sp == "eval_classic7":
            rr, pr, pat = c7_rgb[idx], c7_phys[idx], c7_pat
        elif sp == "eval_autosplice":
            rr, pr, pat = as_rgb[idx], as_phys[idx], as_pat
        elif sp == "eval_sid_p1":
            rr, pr, pat = sid_p1_rgb[idx], sid_phys[idx], p1_pat
        elif sp == "eval_sid_p2":
            rr, pr, pat = sid_p2_rgb[idx], sid_phys[idx], p2_pat
        else:
            rr, pr, pat = grip_rgb[idx], grip_phys[idx], {}
        p_rec = pat.get(str(idx), {})
        p_boxes = p_rec.get("pred_boxes") if p_rec.get("has_valid_nonfull_box") else None
        raw_box, _ = select_raw_box_eval(rp, rr, pr, int(it["orig_w"]), int(it["orig_h"]), patched_boxes=p_boxes)
        it["crop_v26"] = compute_focused_square_crop(raw_box, int(it["orig_w"]), int(it["orig_h"]))

    # Stratified external AutoSplice-200 LOSO monitor (STRICTLY zero Classic-7 / SID-500 peeking!)
    as_all = [x for x in eval_items if x["split"] == "eval_autosplice"]
    rng_np = np.random.default_rng(20270102)
    as_mon: List[Dict[str, Any]] = []
    for rp_v in (False, True):
        for gt_v in (False, True):
            sub = [x for x in as_all if bool(x["rp"]) == rp_v and bool(x["gt_fake"]) == gt_v]
            k_take = min(len(sub), int(round(200.0 * len(sub) / len(as_all))))
            idxs = sorted(rng_np.choice(len(sub), size=k_take, replace=False).tolist())
            as_mon.extend([sub[i] for i in idxs])
    print(f"[P8 MONITOR] Stratified AutoSplice LOSO monitor: n={len(as_mon)} (AU={sum(not x['gt_fake'] for x in as_mon)}, TP={sum(x['gt_fake'] for x in as_mon)})", flush=True)

    # 3. Load Qwen3-VL-4B-Instruct with fp32-safe Aligner promotion BEFORE PEFT wrapping
    from peft import LoraConfig, PeftModel, get_peft_model
    from transformers import AutoProcessor
    try:
        from transformers import AutoModelForImageTextToText as AutoVLMModel
    except ImportError:
        from transformers import AutoModelForVision2Seq as AutoVLMModel

    model_path = str(CLEAN_ROOT / "models/Qwen3-VL-4B-Instruct")
    processor = AutoProcessor.from_pretrained(model_path, trust_remote_code=True)
    if hasattr(processor, "image_processor"):
        processor.image_processor.max_pixels = 1003520
    processor.tokenizer.padding_side = "left"
    if processor.tokenizer.pad_token_id is None:
        processor.tokenizer.pad_token = processor.tokenizer.eos_token
    fake_id = processor.tokenizer.encode("fake", add_special_tokens=False)[0]
    real_id = processor.tokenizer.encode("real", add_special_tokens=False)[0]
    prompt_text = build_prompt_text(processor)

    def load_base_fp32_aligner():
        b = AutoVLMModel.from_pretrained(
            model_path, torch_dtype=torch.bfloat16, attn_implementation="sdpa", device_map="cuda", trust_remote_code=True
        )
        vis = b.model.visual
        vis.merger.float()
        mts = ["merger"]
        if hasattr(vis, "deepstack_merger_list"):
            for i_m, m in enumerate(vis.deepstack_merger_list):
                m.float()
                mts.append(f"deepstack_merger_list.{i_m}")
        return b, mts

    base, modules_to_save = load_base_fp32_aligner()
    n_blocks = len(base.model.visual.blocks)
    top_ids = "|".join(str(i) for i in range(max(0, n_blocks - 2), n_blocks))
    llm_regex = r"model\.language_model\.layers\.\d+\.(self_attn\.(q_proj|k_proj|v_proj|o_proj)|mlp\.(gate_proj|up_proj|down_proj))$"
    vit_regex = rf"model\.visual\.blocks\.({top_ids})\.(attn\.(qkv|proj)|mlp\.linear_fc[12])$"
    lcfg = LoraConfig(
        r=16, lora_alpha=32, lora_dropout=0.05, bias="none",
        target_modules=f"({llm_regex})|({vit_regex})",
        modules_to_save=modules_to_save,
    )
    model = get_peft_model(base, lcfg)
    model.enable_input_require_grads()
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    def split_params(mdl):
        lp, vp = [], []
        for n, p in mdl.named_parameters():
            if p.requires_grad:
                p.data = p.data.float()
                if "merger" in n or "visual" in n:
                    vp.append(p)
                else:
                    lp.append(p)
        return lp, vp

    @torch.no_grad()
    def score_items(mdl, sub_items: List[Dict[str, Any]], desc: str, bs: int = 4) -> Dict[str, float]:
        mdl.eval()
        smap = {}
        with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            for st in tqdm(range(0, len(sub_items), bs), desc=desc, leave=False):
                chunk = sub_items[st : st + bs]
                imgs = []
                for it in chunk:
                    imgs.extend(render_clean_3view_color_nogray(
                        it["native_path"], it["pm832_lb_path"], it["crop_v26"], int(it["orig_w"]), int(it["orig_h"]), 832
                    ))
                inp = processor(text=[prompt_text] * len(chunk), images=imgs, padding=True, return_tensors="pt").to("cuda", non_blocking=True)
                last = mdl(**inp, use_cache=False, logits_to_keep=1).logits[:, -1, :].float()
                zs = (last[:, fake_id] - last[:, real_id]).cpu().tolist()
                for it, z in zip(chunk, zs):
                    smap[it["key"]] = float(z)
        mdl.train()
        return smap

    def summarize_as_monitor(smap: Dict[str, float]) -> Dict[str, Any]:
        ys = [int(x["gt_fake"]) for x in as_mon]
        zs = [smap[x["key"]] for x in as_mon]
        ya, za = np.asarray(ys), np.asarray(zs)
        aw_y, aw_z = [], []
        for x in as_mon:
            zsum = float(x["a"]) + float(x["b"])
            if (zsum > 0.0) != bool(x["gt_fake"]):
                aw_y.append(int(x["gt_fake"]))
                aw_z.append(smap[x["key"]])
        dis_auc = safe_auc(ys, zs) or 0.0
        aw_auc = safe_auc(aw_y, aw_z) or 0.0
        score = 0.5 * dis_auc + 0.5 * aw_auc
        return {
            "dis_auc": round(dis_auc, 4),
            "aw_auc": round(aw_auc, 4),
            "sel_score": round(score, 4),
            "z_mean": round(float(za.mean()), 3),
            "z_au": round(float(za[ya == 0].mean()), 3),
            "z_tp": round(float(za[ya == 1].mean()), 3),
            "z_std": round(float(za.std()), 3),
        }

    def build_stratified_order(n_steps: int, seed_offset: int) -> List[int]:
        rng = random.Random(42 + seed_offset)
        cells = {(ds, g): [] for ds in ds_list for g in (False, True)}
        for i, r in enumerate(train_items):
            cells[(r["dataset"], bool(r["gt_fake"]))].append(i)
        for k in cells:
            rng.shuffle(cells[k])
        ptrs = {k: 0 for k in cells}
        order = []
        cell_keys = sorted(cells.keys())
        need = n_steps * args.grad_accum
        while len(order) < need:
            for k in cell_keys:
                lst = cells[k]
                if ptrs[k] >= len(lst):
                    rng.shuffle(lst)
                    ptrs[k] = 0
                order.append(lst[ptrs[k]])
                ptrs[k] += 1
                if len(order) >= need:
                    break
        return order

    def forward_train_one(mdl, r: Dict[str, Any]) -> torch.Tensor:
        imgs = render_clean_3view_color_nogray(
            r["native_path"], r["pm832_lb_path"], r["crop_v26"], int(r["orig_w"]), int(r["orig_h"]), 832
        )
        inp = processor(text=[prompt_text], images=[imgs], padding=True, return_tensors="pt").to("cuda", non_blocking=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            logits = mdl(**inp, use_cache=False, logits_to_keep=1).logits[:, -1, :].float()
        return logits[0, fake_id] - logits[0, real_id]

    # ================== STAGE A: Direct BCE (2.0 Epochs = 102 steps) ==================
    llm_params, vis_params = split_params(model)
    opt_a = torch.optim.AdamW([
        {"params": llm_params, "lr": args.lr_llm_a, "weight_decay": args.weight_decay},
        {"params": vis_params, "lr": args.lr_vis_a, "weight_decay": args.weight_decay},
    ], betas=(0.9, 0.95))
    order_a = build_stratified_order(args.stageA_steps, seed_offset=0)
    eval_points_a = {51, 76, args.stageA_steps}
    stage_a_hist = []

    model.train()
    opt_a.zero_grad(set_to_none=True)
    step = 0
    win_loss, win_z = 0.0, []
    for pos, tidx in enumerate(tqdm(order_a, desc=f"P8 Stage A Direct ({args.stageA_steps} steps)")):
        r = train_items[tidx]
        w_i = float(w_tr[tidx])
        y_t = torch.tensor(1.0 if r["gt_fake"] else 0.0, device="cuda", dtype=torch.float32)
        zv = forward_train_one(model, r)
        loss = (w_i * F.binary_cross_entropy_with_logits(zv, y_t)) / float(args.grad_accum)
        loss.backward()
        win_loss += float(loss.item())
        win_z.append(float(zv.detach().item()))

        if (pos + 1) % args.grad_accum == 0:
            step += 1
            if step <= 8:
                sc = step / 8.0
            else:
                prog = (step - 8) / max(1, args.stageA_steps - 8)
                sc = 0.15 + 0.85 * 0.5 * (1.0 + math.cos(math.pi * prog))
            opt_a.param_groups[0]["lr"] = args.lr_llm_a * sc
            opt_a.param_groups[1]["lr"] = args.lr_vis_a * sc
            torch.nn.utils.clip_grad_norm_(llm_params + vis_params, 1.0)
            opt_a.step()
            opt_a.zero_grad(set_to_none=True)
            if step % 17 == 0 or step in eval_points_a:
                pk = torch.cuda.max_memory_allocated() / (1024 ** 3)
                print(f"  [Stage A step {step:3d}/{args.stageA_steps}] loss={win_loss:.4f} z_mean={np.mean(win_z):+.3f} z_std={np.std(win_z):.3f} peak={pk:.2f}GiB", flush=True)
            win_loss, win_z = 0.0, []

            if step in eval_points_a:
                ckpt_p = out_dir / f"stageA_step{step}"
                model.save_pretrained(str(ckpt_p))
                smap_m = score_items(model, as_mon, f"AS-200 StageA-{step}", bs=4)
                st = summarize_as_monitor(smap_m)
                st["tag"] = f"stageA_step{step}"
                st["ckpt"] = str(ckpt_p)
                st["smap_mon_4"] = {as_mon[i]["key"]: smap_m[as_mon[i]["key"]] for i in range(4)}
                stage_a_hist.append(st)
                print(f"  [LOSO AS-200] {st['tag']}: dis_AUC={st['dis_auc']:.4f} aw_AUC={st['aw_auc']:.4f} sel={st['sel_score']:.4f} z={st['z_mean']:+.2f}({st['z_au']:+.2f}/{st['z_tp']:+.2f}) std={st['z_std']:.2f}", flush=True)

    best_a = max(stage_a_hist, key=lambda x: x["sel_score"])
    print(f"[STAGE A WINNER] {best_a['tag']} (sel={best_a['sel_score']:.4f}, dis_AUC={best_a['dis_auc']:.4f}, aw_AUC={best_a['aw_auc']:.4f})", flush=True)
    # Clean non-best Stage-A checkpoints to keep disk lean
    for st in stage_a_hist:
        if st["tag"] != best_a["tag"]:
            shutil.rmtree(st["ckpt"], ignore_errors=True)

    del model, base, opt_a
    gc.collect()
    torch.cuda.empty_cache()

    # ================== STAGE B: BARF Joint Fine-Tuning from Best Stage-A (24 steps) ==================
    base_b, _ = load_base_fp32_aligner()
    model_b = PeftModel.from_pretrained(base_b, best_a["ckpt"], is_trainable=True)
    model_b.enable_input_require_grads()
    model_b.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    llm_b, vis_b = split_params(model_b)
    assert len(llm_b) > 0 and len(vis_b) > 0, f"Stage B trainable params missing: llm={len(llm_b)}, vis={len(vis_b)}"
    print(f"[STAGE B PARAMS] llm_tensors={len(llm_b)} ({sum(p.numel() for p in llm_b)/1e6:.2f}M) vis_tensors={len(vis_b)} ({sum(p.numel() for p in vis_b)/1e6:.2f}M)", flush=True)
    opt_b = torch.optim.AdamW([
        {"params": llm_b, "lr": args.lr_llm_b, "weight_decay": args.weight_decay},
        {"params": vis_b, "lr": args.lr_vis_b, "weight_decay": args.weight_decay},
    ], betas=(0.9, 0.95))

    order_b = build_stratified_order(args.stageB_steps, seed_offset=100)
    eval_points_b = {12, args.stageB_steps}
    stage_b_hist = []

    model_b.train()
    opt_b.zero_grad(set_to_none=True)
    step_b = 0
    win_loss, win_z = 0.0, []
    for pos, tidx in enumerate(tqdm(order_b, desc=f"P8 Stage B BARF Joint ({args.stageB_steps} steps)")):
        r = train_items[tidx]
        w_i = float(w_tr[tidx])
        y_t = torch.tensor(1.0 if r["gt_fake"] else 0.0, device="cuda", dtype=torch.float32)
        zv = forward_train_one(model_b, r)
        l_dir = F.binary_cross_entropy_with_logits(zv, y_t)
        z_fin = barf_fuse_torch(float(r["a"]), float(r["b"]), zv, delta_max=0.65, temp=2.5, kappa=0.6, beta=1.5)
        l_res = F.binary_cross_entropy_with_logits(z_fin, y_t)
        l_mag = 0.015 * (F.relu(zv.abs() - 4.0) ** 2)
        loss = (w_i * (l_dir + 0.5 * l_res + l_mag)) / float(args.grad_accum)
        loss.backward()
        win_loss += float(loss.item())
        win_z.append(float(zv.detach().item()))

        if (pos + 1) % args.grad_accum == 0:
            step_b += 1
            if step_b <= 4:
                sc = step_b / 4.0
            else:
                prog = (step_b - 4) / max(1, args.stageB_steps - 4)
                sc = 0.20 + 0.80 * 0.5 * (1.0 + math.cos(math.pi * prog))
            opt_b.param_groups[0]["lr"] = args.lr_llm_b * sc
            opt_b.param_groups[1]["lr"] = args.lr_vis_b * sc
            torch.nn.utils.clip_grad_norm_(llm_b + vis_b, 1.0)
            opt_b.step()
            opt_b.zero_grad(set_to_none=True)
            if step_b in eval_points_b:
                print(f"  [Stage B step {step_b:2d}/{args.stageB_steps}] loss={win_loss:.4f} z_mean={np.mean(win_z):+.3f} z_std={np.std(win_z):.3f}", flush=True)
                ckpt_p = out_dir / f"stageB_step{step_b}"
                model_b.save_pretrained(str(ckpt_p))
                smap_m = score_items(model_b, as_mon, f"AS-200 StageB-{step_b}", bs=4)
                st = summarize_as_monitor(smap_m)
                st["tag"] = f"stageB_step{step_b}"
                st["ckpt"] = str(ckpt_p)
                st["smap_mon_4"] = {as_mon[i]["key"]: smap_m[as_mon[i]["key"]] for i in range(4)}
                stage_b_hist.append(st)
                print(f"  [LOSO AS-200] {st['tag']}: dis_AUC={st['dis_auc']:.4f} aw_AUC={st['aw_auc']:.4f} sel={st['sel_score']:.4f} z={st['z_mean']:+.2f}({st['z_au']:+.2f}/{st['z_tp']:+.2f}) std={st['z_std']:.2f}", flush=True)
            win_loss, win_z = 0.0, []

    all_cands = [best_a] + stage_b_hist
    winner = max(all_cands, key=lambda x: x["sel_score"])
    print(f"\n[OVERALL LOSO WINNER] {winner['tag']} (sel={winner['sel_score']:.4f}, dis_AUC={winner['dis_auc']:.4f}, aw_AUC={winner['aw_auc']:.4f})", flush=True)

    # Save reference 4-sample pre-reload scores if winner is best_a
    ref_4 = winner.get("smap_mon_4")
    del model_b, base_b, opt_b
    gc.collect()
    torch.cuda.empty_cache()

    # Clean non-winner checkpoints except keeping best_a if winner is stageB (total <= 2 ckpts ~0.9GB)
    for st in stage_b_hist:
        if st["tag"] != winner["tag"]:
            shutil.rmtree(st["ckpt"], ignore_errors=True)

    # ================== RELOAD WINNER + PARITY CHECK + FULL 5-SUITE SCORECARD ==================
    base_e, _ = load_base_fp32_aligner()
    model_e = PeftModel.from_pretrained(base_e, winner["ckpt"]).eval()

    # Verify bs=4 vs bs=1 parity AND reload parity on 4 samples!
    chk4 = as_mon[:4]
    z_bs4 = score_items(model_e, chk4, "Parity bs=4", bs=4)
    z_bs1 = score_items(model_e, chk4, "Parity bs=1", bs=1)
    bs_diff = max(abs(z_bs4[x["key"]] - z_bs1[x["key"]]) for x in chk4)
    rel_diff = max(abs(z_bs4[x["key"]] - ref_4[x["key"]]) for x in chk4) if ref_4 else None
    print(f"[PARITY CHECK] bs4_vs_bs1 max|dz| = {bs_diff:.6f} | fp32_reload max|dz| = {rel_diff}", flush=True)

    # Score ALL 2,018 disagreements across all 5 suites using deterministic bs=1 (zero bf16 left-pad drift)
    z_map = score_items(model_e, eval_items, f"Full 5-Suite Scoring ({winner['tag']}, bs=1)", bs=1)

    print(f"\n================ [P8 4C-v2.6 {winner['tag']}] FULL DISAGREEMENT DIAGNOSTICS ================")
    diag = {}
    for label, sub in [
        ("Classic-7 ALL (1080)", [x for x in eval_items if x["split"] == "eval_classic7"]),
        ("Classic-7 rp=1 (721)", [x for x in eval_items if x["split"] == "eval_classic7" and x["rp"]]),
        ("Classic-7 rp=0 (359)", [x for x in eval_items if x["split"] == "eval_classic7" and not x["rp"]]),
        ("  DSO (57)", [x for x in eval_items if x["dataset"] == "dso"]),
        ("  DSO rp=0 (47)", [x for x in eval_items if x["dataset"] == "dso" and not x["rp"]]),
        ("  Korus (148)", [x for x in eval_items if x["dataset"] == "korus"]),
        ("  CocoGlide (443)", [x for x in eval_items if x["dataset"] == "cocoglide"]),
        ("  Coverage (68)", [x for x in eval_items if x["dataset"] == "coverage"]),
        ("  CASIA1 (284)", [x for x in eval_items if x["dataset"] == "casia1"]),
        ("AutoSplice ALL (581)", [x for x in eval_items if x["split"] == "eval_autosplice"]),
        ("SID-P1 ALL (149)", [x for x in eval_items if x["split"] == "eval_sid_p1"]),
        ("SID-P1 rp=1 (94)", [x for x in eval_items if x["split"] == "eval_sid_p1" and x["rp"]]),
        ("SID-P1 rp=0 (55)", [x for x in eval_items if x["split"] == "eval_sid_p1" and not x["rp"]]),
        ("SID-P2 ALL (168)", [x for x in eval_items if x["split"] == "eval_sid_p2"]),
        ("GRIP ALL (40)", [x for x in eval_items if x["split"] == "eval_grip"]),
    ]:
        y = [int(x["gt_fake"]) for x in sub]
        zs = [z_map[x["key"]] for x in sub]
        ya, za = np.asarray(y), np.asarray(zs)
        auc = safe_auc(y, zs)
        au_m = float(za[ya == 0].mean()) if (ya == 0).any() else float("nan")
        tp_m = float(za[ya == 1].mean()) if (ya == 1).any() else float("nan")
        diag[label.strip()] = {"n": len(sub), "mean": round(float(za.mean()), 3), "au": round(au_m, 3), "tp": round(tp_m, 3), "std": round(float(za.std()), 3), "auc": round(auc, 4) if auc is not None else None}
        print(f"  {label:22s}: mean={za.mean():+.2f} (AU={au_m:+.2f}/TP={tp_m:+.2f}) std={za.std():.2f} AUC={auc if auc is not None else float('nan'):.4f}")

    # Gray-bar shortcut audit on SID-P2 AU!
    p2_au_la, p2_au_z = [], []
    for it in eval_items:
        if it["split"] == "eval_sid_p2" and not it["gt_fake"]:
            p2_au_la.append(math.log10(max(1.0, float(it["orig_w"] * it["orig_h"]))))
            p2_au_z.append(z_map[it["key"]])
    corr_au = pearson_corr(p2_au_la, p2_au_z)
    print(f"\n[GRAY-BAR SHORTCUT AUDIT] SID-P2 corr(z_arb, log_area | AU) = {corr_au} (req |corr| <= 0.15)")

    all_rows_by = pkg["all_rows_by_suite"]
    presets = [
        ("0_cbcbc_baseline",             dict(mode="baseline")),
        ("1_hard_dz1.2_b1.5_d0.65",      dict(mode="hard_cgbarf", dz=1.2, delta_max=0.65, temp=2.5, kappa=0.6, beta=1.5)),
        ("2_hard_dz1.2_b1.0_d0.65",      dict(mode="hard_cgbarf", dz=1.2, delta_max=0.65, temp=2.5, kappa=0.6, beta=1.0)),
        ("3_hard_dz1.5_b1.5_d0.65",      dict(mode="hard_cgbarf", dz=1.5, delta_max=0.65, temp=2.5, kappa=0.6, beta=1.5)),
        ("4_hard_dz1.2_b1.5_confOnly",   dict(mode="hard_cgbarf", dz=1.2, delta_max=0.65, temp=2.5, kappa=0.6, beta=1.5, confirm_only=True)),
        ("5_soft_lin_dz0.0_g0.12_b2.5",  dict(mode="soft_lin_barf", dz=0.0, g=0.12, beta=2.5)),
        ("6_soft_lin_dz0.0_g0.15_b2.5",  dict(mode="soft_lin_barf", dz=0.0, g=0.15, beta=2.5)),
        ("7_soft_lin_dz0.5_g0.18_bc045", dict(mode="soft_lin_barf", dz=0.5, g=0.18, beta=1.5, b_cut=0.45)),
        ("8_soft_lin_dz0.8_g0.22_bc045", dict(mode="soft_lin_barf", dz=0.8, g=0.22, beta=1.5, b_cut=0.45)),
        ("9_soft_lin_dz1.0_g0.28_bc045", dict(mode="soft_lin_barf", dz=1.0, g=0.28, beta=1.0, b_cut=0.45)),
        ("10_soft_tan_dz0.8_g0.35_bc45", dict(mode="soft_tan_barf", dz=0.8, g=0.35, delta_max=0.65, kappa=0.6, beta=1.5, b_cut=0.45)),
        ("11_soft_lin_dz0.0_g0.12_rp1",  dict(mode="soft_lin_barf", dz=0.0, g=0.12, rp1_only=True)),
    ]

    full_e2e = {}
    print(f"\n================ [P8 4C-v2.6 {winner['tag']}] FULL 5-SUITE SCORECARD ================")
    print(f"{'Preset':30s} | {'GRIP':>6s} | {'C7':>6s} | {'NC1':>6s} | {'C6_AUC':>6s} | {'FPR':>5s} | {'DSO':>5s} | {'ITW':>5s} | {'AS_ACC/AUC':>13s} | {'P1_ACC/AUC':>13s} | {'P2_ACC/AUC':>13s} | {'Full9':>6s}")
    for pname, kw in presets:
        fn = make_fusion_fn(**kw)
        res = {sn: eval_suite(rows, sn, z_map, fn) for sn, rows in all_rows_by.items()}
        f9 = (4148 * res["eval_classic7"]["w_acc"] + 1440 * 0.6933 + 20000 * res["eval_sid_p1"]["w_acc"]) / 25588.0
        res["full9_p1_est"] = round(f9, 4)
        full_e2e[pname] = res
        gr, c7, am, p1, p2 = res["eval_grip"], res["eval_classic7"], res["eval_autosplice"], res["eval_sid_p1"], res["eval_sid_p2"]
        print(
            f"{pname:30s} | {gr['w_acc']*100:5.2f}% | {c7['w_acc']*100:5.2f}% | {c7['nc1_acc']*100:5.2f}% | "
            f"{c7['macro_auroc']:6.4f} | {c7['macro_fpr']*100:4.1f}% | "
            f"{c7['per_ds']['dso']['acc']*100:4.1f}% | {c7['per_ds']['in_the_wild']['acc']*100:4.1f}% | "
            f"{am['w_acc']*100:5.2f}%/{am['macro_auroc']:.4f} | "
            f"{p1['w_acc']*100:5.2f}%/{p1['macro_auroc']:.4f} | "
            f"{p2['w_acc']*100:5.2f}%/{p2['macro_auroc']:.4f} | {f9*100:5.2f}%"
        )

    save_json(out_dir / "p8_v26_full5_scorecard.json", {
        "wall_sec": round(time.time() - t0, 1),
        "winner": {k: v for k, v in winner.items() if k != "smap_mon_4"},
        "stage_a_hist": [{k: v for k, v in x.items() if k != "smap_mon_4"} for x in stage_a_hist],
        "stage_b_hist": [{k: v for k, v in x.items() if k != "smap_mon_4"} for x in stage_b_hist],
        "parity": {"bs4_vs_bs1_max_dz": round(bs_diff, 6), "fp32_reload_max_dz": round(rel_diff, 6) if rel_diff is not None else None},
        "sid_p2_corr_au": corr_au,
        "diagnostics": diag,
        "full_e2e": full_e2e,
        "z_map": {k: round(v, 5) for k, v in z_map.items()},
    })
    print(f"[SAVED] {out_dir / 'p8_v26_full5_scorecard.json'} in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()

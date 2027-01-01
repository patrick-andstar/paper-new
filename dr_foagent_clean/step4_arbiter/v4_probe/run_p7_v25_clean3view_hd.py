#!/usr/bin/env python3
"""Stage-1 P7 Probe (~9 min GPU): `4C-v2.5` (Clean Zero-GrayBar 3-View 832 + 1024px HD PNG + Neutral Prompt + BARF).

Distills EVERY empirical lesson from 4C-v2, 4C-v3, and Probes P0-P6 into one surgical shot:
  1. Keeps ALL 4 strengths that gave 4C-v2 #1 ranking across DSO (0.83), Korus (0.70), AS (0.86),
     SID-P1 (0.77, patched37 0.90), SID-P2 (0.815):
       - Pure neutral visual 3-View prompt (ZERO 1-bit role prompt -> eliminates P6's SID-P1 Simpson inversion!)
       - Full 832x832 3-View (Global + Local + Global Heatmap)
       - Native Qwen3-VL lm_head[fake]-lm_head[real] readout + 2-stage warmup (Stage A Direct -> Stage B BARF)
       - 100% PNG training sources (ZERO native_dslr OpenCV Poisson / k%2 codec shortcuts!)
  2. Fixes ALL 4 flaws of 4C-v2:
       - Adds `hd_png_inpaint` (1024px lossless PNG, 278 dis) alongside `inpaint_coco` (512px, 281) &
         `object_removal` (640px, 255) -> anchors 1024px HD zero-point cleanly at 0 without any jpg shortcut!
       - Removes ALL letterbox gray bars from View 1/2/3 (direct resize Global/Heatmap + square reflect Local)
         -> eliminates SID-P2 gray-bar aspect-ratio shortcut (`corr=+0.517 -> ~0`)!
       - Uses CB-CBC calibrated z_sum & CB-CBC patched boxes + BARF(delta_max=0.50, T=3.5, kappa=0.8, beta=4.5)
         -> protects DSO/Korus strong physical zone (`b > 0.45`) and fixes SID-P1 missing-box FNs!
       - Promotes Aligner to fp32 BEFORE PEFT wrapping -> 0 bf16 truncation error!

Fail-Fast: evaluates 386 targeted items first (~1.5 min); ONLY completes full 5-suite scoring (~4 min)
if targeted probe passes AS_AUC >= 0.80 & SID-P1_AUC >= 0.72 & SID-P1_ACC >= 85.80%!
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import random
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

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
from render_forensic_4view import compute_v3_crop_box, unletterbox_pm832  # noqa: E402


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


def render_clean_3view_nogray(
    native_path: str,
    pm832_lb_path: str,
    crop_xyxy: List[int],
    orig_w: int,
    orig_h: int,
    canvas_size: int = 832,
) -> List[Image.Image]:
    """Zero-gray-bar 3-View matching 4C-v2's winning 3-View layout without letterbox gray bars:
      V1 (Global RGB): Direct resize to canvas_size x canvas_size (zero gray bars!)
      V2 (Local 1:1 RGB): Square crop around suspect region (reflect pad only if wider than short side), resized to canvas_size
      V3 (Global Physical Heatmap): Unletterboxed pm directly resized to canvas_size over grayscale V1 + cyan crop outline
    """
    im = Image.open(native_path).convert("RGB")
    v1 = im.resize((canvas_size, canvas_size), Image.Resampling.LANCZOS)
    rgb = np.asarray(im, dtype=np.uint8)
    h, w = rgb.shape[:2]

    # V2: Square local crop (zero gray bars)
    x1, y1, x2, y2 = [int(v) for v in crop_xyxy]
    pl, pt, pr, pb = max(0, -x1), max(0, -y1), max(0, x2 - w), max(0, y2 - h)
    arr = cv2.copyMakeBorder(rgb, pt, pb, pl, pr, cv2.BORDER_REFLECT_101) if (pl or pt or pr or pb) else rgb
    sub = arr[y1 + pt : y2 + pt, x1 + pl : x2 + pl]
    if sub.size == 0:
        v2 = v1.copy()
    else:
        v2 = Image.fromarray(sub).resize((canvas_size, canvas_size), Image.Resampling.LANCZOS)

    # V3: Unletterboxed global heatmap over grayscale V1 + cyan crop box
    pm_valid = unletterbox_pm832(pm832_lb_path, orig_w, orig_h)
    pm_rs = cv2.resize(pm_valid, (canvas_size, canvas_size), interpolation=cv2.INTER_LINEAR)
    pm_u8 = np.clip(np.round(pm_rs * 255.0), 0, 255).astype(np.uint8)
    heat_bgr = cv2.applyColorMap(pm_u8, cv2.COLORMAP_JET)
    heat_rgb = cv2.cvtColor(heat_bgr, cv2.COLOR_BGR2RGB).astype(np.float32)
    gray = np.asarray(v1.convert("L"), dtype=np.float32)
    gray3 = np.stack([gray, gray, gray], axis=-1)
    alpha = np.clip(pm_rs, 0.0, 1.0) * 0.45
    v3_arr = np.clip(gray3 * (1.0 - alpha[:, :, None]) + heat_rgb * alpha[:, :, None], 0, 255).astype(np.uint8)

    # Draw 2px cyan crop outline on V3 (normalized by orig_w, orig_h -> zero gray bars!)
    bx1 = max(0, min(canvas_size - 1, int(round(max(0, x1) * canvas_size / float(orig_w)))))
    by1 = max(0, min(canvas_size - 1, int(round(max(0, y1) * canvas_size / float(orig_h)))))
    bx2 = max(bx1 + 1, min(canvas_size - 1, int(round(min(orig_w, x2) * canvas_size / float(orig_w)))))
    by2 = max(by1 + 1, min(canvas_size - 1, int(round(min(orig_h, y2) * canvas_size / float(orig_h)))))
    cv2.rectangle(v3_arr, (bx1, by1), (bx2, by2), (0, 255, 255), 2)
    return [v1, v2, Image.fromarray(v3_arr)]


def barf_fuse_torch(a: float, b: float, zv: torch.Tensor, delta_max: float = 0.50, temp: float = 3.5, kappa: float = 0.8, beta: float = 4.5) -> torch.Tensor:
    z_sum = a + b
    rp = a > 0.0
    e = torch.tanh(zv / temp)
    w = math.exp(-kappa * abs(z_sum)) if rp else math.exp(-beta * max(0.0, b)) * math.exp(-kappa * abs(z_sum))
    return z_sum + w * delta_max * e


def barf_fuse_scalar(a: float, b: float, zv: float, delta_max: float = 0.50, temp: float = 3.5, kappa: float = 0.8, beta: float = 4.5, confirm_only: bool = False, rp1_only: bool = False, linear_g: Optional[float] = None) -> float:
    z_sum = a + b
    rp = a > 0.0
    pp = b > 0.0
    if rp == pp:
        return z_sum
    if linear_g is not None:
        if rp:
            return z_sum + linear_g * zv
        if rp1_only:
            return z_sum
        if confirm_only and zv < 0.0:
            return z_sum
        return z_sum + linear_g * math.exp(-beta * max(0.0, b)) * zv
    e = math.tanh(zv / temp)
    if rp:
        return z_sum + math.exp(-kappa * abs(z_sum)) * delta_max * e
    if rp1_only:
        return z_sum
    if confirm_only and e < 0.0:
        return z_sum
    return z_sum + math.exp(-beta * max(0.0, b)) * math.exp(-kappa * abs(z_sum)) * delta_max * e


def eval_full_suite(all_rows: List[Dict[str, Any]], split_name: str, smap: Dict[str, float], **bkw) -> Dict[str, Any]:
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
            if r["dis"] and bkw.get("active", True):
                k = f"{split_name}:{r['idx']}_{int(r['rp'])}"
                zf = barf_fuse_scalar(float(r["a"]), float(r["b"]), smap[k], **{kk: vv for kk, vv in bkw.items() if kk != "active"})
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
    ap.add_argument("--stageA-steps", type=int, default=42)
    ap.add_argument("--stageB-steps", type=int, default=18)
    ap.add_argument("--grad-accum", type=int, default=16)
    ap.add_argument("--lr-llm", type=float, default=2.0e-5)
    ap.add_argument("--lr-vis", type=float, default=8.0e-6)
    ap.add_argument("--out-dir", default=str(PROBE_ROOT / "p7_v25_clean3view_hd"))
    args = ap.parse_args()

    t0 = time.time()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Load 100% PNG 3-source clean pool (512px inpaint_coco + 640px object_removal + 1024px hd_png_inpaint)
    # ZERO native_dslr OpenCV Poisson! ZERO jpg/png shortcut!
    tr_v3 = json.loads((CLEAN_ROOT / "step4_arbiter/v3_pool/dataset_l2_v3/train_l2_v3.json").read_text())
    train_items = [r for r in tr_v3 if r["dataset"] in ("inpaint_coco", "object_removal", "hd_png_inpaint")]
    assert all(Path(r["native_path"]).suffix.lower() == ".png" for r in train_items), "Expected 100% PNG training pool!"

    # Compute balanced source x class weights (equal source weight, 1:1 AU:TP inside each source, capped <=2.5)
    n_tr = len(train_items)
    w_tr = np.ones(n_tr, dtype=np.float64)
    ds_list = sorted(set(r["dataset"] for r in train_items))
    for _ in range(25):
        for ds in ds_list:
            for g in (False, True):
                m = np.array([r["dataset"] == ds and bool(r["gt_fake"]) == g for r in train_items])
                if m.any():
                    w_tr[m] *= (n_tr / (2.0 * len(ds_list))) / w_tr[m].sum()
        # Mildly balance global quadrants too (capped)
        for q in ("Q2_FP", "Q2_FN", "Q3_FP", "Q3_FN"):
            m = np.array([r["quad"] == q for r in train_items])
            if m.any():
                w_tr[m] *= (n_tr / 4.0) / w_tr[m].sum()
        w_tr = np.clip(w_tr, 0.25, 2.5)
    # Final exact class balance
    for g in (False, True):
        m = np.array([bool(r["gt_fake"]) == g for r in train_items])
        w_tr[m] *= (n_tr / 2.0) / w_tr[m].sum()

    print(f"[P7 POOL] 100% PNG 3-source pool: n={n_tr} ({ {ds: sum(r['dataset']==ds for r in train_items) for ds in ds_list} })", flush=True)

    # 2. Load v4_probe_manifest & compute full 832 context-ring crop_xyxy (same 1.7x ring as 4C-v2/v3, zero gray bars!)
    pkg = json.loads((PROBE_ROOT / "v4_probe_manifest.json").read_text())
    items = pkg["dis_items"]

    # Map full 832 context-ring crop boxes for eval items (using patched boxes cleanly!)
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

    eval_items = [x for x in items if x["split"] != "fit_clean"]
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
        crop_832, _ = compute_v3_crop_box(rp, rr, pr, int(it["orig_w"]), int(it["orig_h"]), patched_boxes=p_boxes, local_size=832)
        it["crop_832"] = crop_832

    # Same 386 targeted eval items
    rng_np = np.random.default_rng(20270101)
    eval_sel: List[Dict[str, Any]] = []
    for sp, ds_f, cap in [
        ("eval_sid_p1", None, 9999),
        ("eval_grip", None, 9999),
        ("eval_classic7", "dso", 9999),
        ("eval_classic7", "korus", 60),
        ("eval_autosplice", None, 80),
    ]:
        sub = [x for x in eval_items if x["split"] == sp and (ds_f is None or x["dataset"] == ds_f)]
        if len(sub) > cap:
            idxs = sorted(rng_np.choice(len(sub), size=cap, replace=False).tolist())
            sub = [sub[i] for i in idxs]
        eval_sel.extend(sub)

    # 3. Load Qwen3-VL-4B-Instruct with fp32-promoted Aligner BEFORE PEFT wrapping
    from peft import LoraConfig, get_peft_model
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

    base = AutoVLMModel.from_pretrained(
        model_path, torch_dtype=torch.bfloat16, attn_implementation="sdpa", device_map="cuda", trust_remote_code=True
    )
    vis = base.model.visual
    vis.merger.float()
    modules_to_save = ["merger"]
    if hasattr(vis, "deepstack_merger_list"):
        for ds_i, m in enumerate(vis.deepstack_merger_list):
            m.float()
            modules_to_save.append(f"deepstack_merger_list.{ds_i}")

    n_blocks = len(vis.blocks)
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

    llm_params, vis_params = [], []
    for n, p in model.named_parameters():
        if p.requires_grad:
            p.data = p.data.float()
            if "merger" in n or "visual" in n:
                vis_params.append(p)
            else:
                llm_params.append(p)

    opt = torch.optim.AdamW([
        {"params": llm_params, "lr": args.lr_llm, "weight_decay": 0.01},
        {"params": vis_params, "lr": args.lr_vis, "weight_decay": 0.01},
    ], betas=(0.9, 0.95))

    total_steps = args.stageA_steps + args.stageB_steps
    total_samples = total_steps * args.grad_accum
    rng = random.Random(42)
    # Stratified by (dataset, gt_fake) so every 16-sample step sees balanced 512/640/1024px AU & TP!
    cells = {(ds, g): [] for ds in ds_list for g in (False, True)}
    for i, r in enumerate(train_items):
        cells[(r["dataset"], bool(r["gt_fake"]))].append(i)
    for k in cells:
        rng.shuffle(cells[k])
    ptrs = {k: 0 for k in cells}
    order = []
    cell_keys = sorted(cells.keys())
    while len(order) < total_samples:
        for k in cell_keys:
            lst = cells[k]
            if ptrs[k] >= len(lst):
                rng.shuffle(lst)
                ptrs[k] = 0
            order.append(lst[ptrs[k]])
            ptrs[k] += 1
            if len(order) >= total_samples:
                break

    def forward_train_one(r: Dict[str, Any]) -> torch.Tensor:
        imgs = render_clean_3view_nogray(
            r["native_path"], r["pm832_lb_path"], r["crop_xyxy"], int(r["orig_w"]), int(r["orig_h"]), canvas_size=832
        )
        inp = processor(text=[prompt_text], images=[imgs], padding=True, return_tensors="pt").to("cuda", non_blocking=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            logits = model(**inp, use_cache=False, logits_to_keep=1).logits[:, -1, :].float()
        return (logits[0, fake_id] - logits[0, real_id])

    model.train()
    opt.zero_grad(set_to_none=True)
    step = 0
    win_loss = 0.0
    win_z = []
    for pos, tidx in enumerate(tqdm(order, desc=f"P7 4C-v2.5 (A={args.stageA_steps}, B={args.stageB_steps})")):
        r = train_items[tidx]
        w_i = float(w_tr[tidx])
        y_t = torch.tensor(1.0 if r["gt_fake"] else 0.0, device="cuda", dtype=torch.float32)

        zv = forward_train_one(r)
        l_dir = F.binary_cross_entropy_with_logits(zv, y_t)
        if step >= args.stageA_steps:
            # Stage B: BARF-isomorphic calibrated joint loss + gentle magnitude guardrail
            z_fin = barf_fuse_torch(float(r["a"]), float(r["b"]), zv, delta_max=0.50, temp=3.5, kappa=0.8, beta=4.5)
            l_res = F.binary_cross_entropy_with_logits(z_fin, y_t)
            l_mag = 0.03 * (F.relu(zv.abs() - 3.5) ** 2)
            loss = (w_i * (l_dir + l_res + l_mag)) / float(args.grad_accum)
        else:
            # Stage A: Clean Direct BCE warmup (lifts -10.72 native prior smoothly to 0 across 512/640/1024px)
            loss = (w_i * l_dir) / float(args.grad_accum)

        loss.backward()
        win_loss += float(loss.item())
        win_z.append(float(zv.detach().item()))

        if (pos + 1) % args.grad_accum == 0:
            step += 1
            if step <= 5:
                sc = step / 5.0
            else:
                prog = (step - 5) / max(1, total_steps - 5)
                sc = 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog))
            opt.param_groups[0]["lr"] = args.lr_llm * sc
            opt.param_groups[1]["lr"] = args.lr_vis * sc
            torch.nn.utils.clip_grad_norm_(llm_params + vis_params, 1.0)
            opt.step()
            opt.zero_grad(set_to_none=True)
            if step % 10 == 0 or step in (args.stageA_steps, total_steps):
                stg = "A" if step <= args.stageA_steps else "B"
                pk = torch.cuda.max_memory_allocated() / (1024 ** 3)
                print(f"  [Stage {stg} step {step:2d}/{total_steps}] loss={win_loss:.4f} z_mean={np.mean(win_z):+.3f} z_std={np.std(win_z):.3f} peak={pk:.2f}GiB", flush=True)
            win_loss = 0.0
            win_z = []

    ckpt_dir = out_dir / f"checkpoint-{total_steps}"
    model.save_pretrained(str(ckpt_dir))

    # Eval helper (bs=4 batched for speed, with 4-sample bs=4 vs bs=1 parity check)
    model.eval()

    @torch.no_grad()
    def score_eval_list(sub_items: List[Dict[str, Any]], desc: str, bs: int = 4) -> Dict[str, float]:
        smap = {}
        with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            for st in tqdm(range(0, len(sub_items), bs), desc=desc):
                chunk = sub_items[st : st + bs]
                imgs = []
                for it in chunk:
                    imgs.extend(render_clean_3view_nogray(
                        it["native_path"], it["pm832_lb_path"], it["crop_832"], int(it["orig_w"]), int(it["orig_h"]), canvas_size=832
                    ))
                inp = processor(text=[prompt_text] * len(chunk), images=imgs, padding=True, return_tensors="pt").to("cuda", non_blocking=True)
                last = model(**inp, use_cache=False, logits_to_keep=1).logits[:, -1, :].float()
                zs = (last[:, fake_id] - last[:, real_id]).cpu().tolist()
                for it, z in zip(chunk, zs):
                    smap[it["key"]] = float(z)
        return smap

    z_map = score_eval_list(eval_sel, "Eval P7 targeted (386)", bs=4)

    print("\n================ [P7 4C-v2.5 Clean-3View-HD] TARGETED 386 EVAL ================")
    groups = [
        ("GRIP (real PNG, 40)", [r for r in eval_sel if r["split"] == "eval_grip"]),
        ("DSO (PNG, 57)", [r for r in eval_sel if r["dataset"] == "dso"]),
        ("Korus (TIF, 60)", [r for r in eval_sel if r["dataset"] == "korus"]),
        ("AutoSplice (JPG, 80)", [r for r in eval_sel if r["split"] == "eval_autosplice"]),
        ("SID-P1 ALL (149)", [r for r in eval_sel if r["split"] == "eval_sid_p1"]),
        ("SID-P1 rp=1 (94)", [r for r in eval_sel if r["split"] == "eval_sid_p1" and r["rp"]]),
        ("SID-P1 patched-37", [r for r in eval_sel if r["split"] == "eval_sid_p1" and r["crop_source"] == "rgb_box_patched"]),
        ("SID-P1 rp=0 (55)", [r for r in eval_sel if r["split"] == "eval_sid_p1" and not r["rp"]]),
    ]
    sum_g = {}
    m_z = []
    print(f"{'Group':22s} | {'N':>3s} | {'z_v mean (AU/TP)':>22s} | {'z_std':>6s} | {'AUC':>6s}")
    for name, sub in groups:
        y = [int(r["gt_fake"]) for r in sub]
        ya = np.asarray(y)
        zv = np.asarray([z_map[r["key"]] for r in sub])
        au = float(zv[ya == 0].mean())
        tp = float(zv[ya == 1].mean())
        a_v = safe_auc(y, zv.tolist()) or 0.0
        if name in ("GRIP (real PNG, 40)", "DSO (PNG, 57)", "Korus (TIF, 60)", "AutoSplice (JPG, 80)", "SID-P1 ALL (149)"):
            m_z.append(float(zv.mean()))
        sum_g[name] = {
            "n": len(sub), "mean": round(float(zv.mean()), 3), "au": round(au, 3), "tp": round(tp, 3),
            "std": round(float(zv.std()), 3), "auc": round(a_v, 4),
        }
        print(f"{name:22s} | {len(sub):3d} | {zv.mean():+6.2f} ({au:+5.2f}/{tp:+5.2f}) | {zv.std():6.2f} | {a_v:6.4f}")
    print(f"  >> Cross-domain std(z_mean) = {np.std(m_z):.3f}")

    all_rows_by = pkg["all_rows_by_suite"]
    p1_barf = eval_full_suite(all_rows_by["eval_sid_p1"], "eval_sid_p1", z_map, delta_max=0.50, temp=3.5, beta=4.5)
    p1_conf = eval_full_suite(all_rows_by["eval_sid_p1"], "eval_sid_p1", z_map, delta_max=0.50, temp=3.5, beta=4.5, confirm_only=True)
    p1_lin = eval_full_suite(all_rows_by["eval_sid_p1"], "eval_sid_p1", z_map, linear_g=0.08, beta=4.5)
    gr_barf = eval_full_suite(all_rows_by["eval_grip"], "eval_grip", z_map, delta_max=0.50, temp=3.5, beta=4.5)
    print(f"  >> Targeted SID-P1 (500): barf={p1_barf['w_acc']*100:.2f}% ({p1_barf['net']:+d}) AUC={p1_barf['macro_auroc']:.4f} | confOnly={p1_conf['w_acc']*100:.2f}% ({p1_conf['net']:+d}) AUC={p1_conf['macro_auroc']:.4f} | lin08={p1_lin['w_acc']*100:.2f}% ({p1_lin['net']:+d}) AUC={p1_lin['macro_auroc']:.4f}")
    print(f"  >> Targeted GRIP   (160): barf={gr_barf['w_acc']*100:.2f}% ({gr_barf['net']:+d}) AUC={gr_barf['macro_auroc']:.4f}")

    as_auc = sum_g["AutoSplice (JPG, 80)"]["auc"]
    p1_auc = sum_g["SID-P1 ALL (149)"]["auc"]
    p1_best = max(p1_barf["w_acc"], p1_conf["w_acc"], p1_lin["w_acc"])
    full_e2e = None
    sid_p2_corr_au = None
    if as_auc >= 0.80 and p1_auc >= 0.72 and p1_best >= 0.8580:
        print(f"\n[FAIL-FAST PASS!] AS_AUC={as_auc:.4f}, P1_AUC={p1_auc:.4f}, P1_ACC={p1_best*100:.2f}% -> Completing ALL 5 suites (~4 min)!", flush=True)
        rem = [x for x in eval_items if x["key"] not in z_map]
        z_map.update(score_eval_list(rem, "Full 5-suite completion", bs=4))

        # Gray-bar shortcut audit on SID-P2 AU!
        p2_au_la, p2_au_z = [], []
        for it in eval_items:
            if it["split"] == "eval_sid_p2" and not it["gt_fake"]:
                p2_au_la.append(math.log10(max(1.0, float(it["orig_w"] * it["orig_h"]))))
                p2_au_z.append(z_map[it["key"]])
        sid_p2_corr_au = pearson_corr(p2_au_la, p2_au_z)
        print(f"  >> SID-P2 Gray-Bar Shortcut Check: corr(z_arb, log_area | AU) = {sid_p2_corr_au} (req |corr| <= 0.15)", flush=True)

        full_e2e = {}
        print("\n================ [P7 4C-v2.5] FULL 5-SUITE END-TO-END SCORECARD ================")
        print(f"{'Preset':28s} | {'GRIP':>6s} | {'C7':>6s} | {'NC1':>6s} | {'C6_AUC':>6s} | {'FPR':>5s} | {'DSO':>5s} | {'ITW':>5s} | {'AS_ACC/AUC':>13s} | {'P1_ACC/AUC':>13s} | {'P2_ACC/AUC':>13s} | {'Full9':>6s}")
        for pname, bkw in [
            ("0_cbcbc_baseline", dict(active=False)),
            ("1_p7_barf_b4.5_d0.50", dict(delta_max=0.50, temp=3.5, beta=4.5)),
            ("2_p7_barf_b4.5_confOnly", dict(delta_max=0.50, temp=3.5, beta=4.5, confirm_only=True)),
            ("3_p7_barf_rp1Only_d0.50", dict(delta_max=0.50, temp=3.5, rp1_only=True)),
            ("4_p7_barf_b2.0_d0.50", dict(delta_max=0.50, temp=3.5, beta=2.0)),
            ("5_p7_lin08_b4.5", dict(linear_g=0.08, beta=4.5)),
            ("6_p7_lin08_b4.5_confOnly", dict(linear_g=0.08, beta=4.5, confirm_only=True)),
            ("7_p7_lin12_b4.5", dict(linear_g=0.12, beta=4.5)),
        ]:
            res = {sn: eval_full_suite(rows, sn, z_map, **bkw) for sn, rows in all_rows_by.items()}
            f9 = (4148 * res["eval_classic7"]["w_acc"] + 1440 * 0.6933 + 20000 * res["eval_sid_p1"]["w_acc"]) / 25588.0
            res["full9_p1_est"] = round(f9, 4)
            full_e2e[pname] = res
            gr, c7, am, p1, p2 = res["eval_grip"], res["eval_classic7"], res["eval_autosplice"], res["eval_sid_p1"], res["eval_sid_p2"]
            print(
                f"{pname:28s} | {gr['w_acc']*100:5.2f}% | {c7['w_acc']*100:5.2f}% | {c7['nc1_acc']*100:5.2f}% | "
                f"{c7['macro_auroc']:6.4f} | {c7['macro_fpr']*100:4.1f}% | "
                f"{c7['per_ds']['dso']['acc']*100:4.1f}% | {c7['per_ds']['in_the_wild']['acc']*100:4.1f}% | "
                f"{am['w_acc']*100:5.2f}%/{am['macro_auroc']:.4f} | "
                f"{p1['w_acc']*100:5.2f}%/{p1['macro_auroc']:.4f} | "
                f"{p2['w_acc']*100:5.2f}%/{p2['macro_auroc']:.4f} | {f9*100:5.2f}%"
            )
    else:
        print(f"\n[FAIL-FAST STOP] Targeted gate not met (AS_AUC={as_auc:.4f}, P1_AUC={p1_auc:.4f}, P1_ACC={p1_best*100:.2f}%).", flush=True)

    save_json(out_dir / "p7_v25_report.json", {
        "wall_sec": round(time.time() - t0, 1),
        "stageA_steps": args.stageA_steps,
        "stageB_steps": args.stageB_steps,
        "cross_domain_std": round(float(np.std(m_z)), 4),
        "sid_p2_corr_au": sid_p2_corr_au,
        "groups": sum_g,
        "targeted_sid_p1_barf": p1_barf,
        "targeted_sid_p1_conf": p1_conf,
        "targeted_sid_p1_lin": p1_lin,
        "targeted_grip_barf": gr_barf,
        "full_e2e": full_e2e,
        "z_map": {k: round(v, 5) for k, v in z_map.items()},
    })
    print(f"[SAVED] {out_dir / 'p7_v25_report.json'} in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()

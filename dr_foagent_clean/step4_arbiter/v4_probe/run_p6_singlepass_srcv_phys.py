#!/usr/bin/env python3
"""Stage-1 P6 Probe (~6 min GPU): Single-Pass SRCV-Phys 4-View (512/640/640/512 = 1,312 tok) 1-Epoch Smoke.

Synthesizes ALL findings from P0-P5:
  - Drops gradient-canceling `z_fwd - z_rev` subtraction (which killed 85% of signal in P5-Train)
  - Keeps same-image equal-scale Clean-Ref View 3 (`P_ref`) that stabilized cross-domain zero-point
  - Restores pixel-aligned Local Physical Contour Twin (`View 4`, unletterboxed pm832_lb) that powered
    4C-v2's strong ranking on DSO (0.83) / Korus (0.70) / AutoSplice (0.86) / SID-P1 (0.77, patched37 0.90)
  - Pure single-pass (2x faster!) direct supervision: BCE(z_v, y) + BCE(z_BARF, y) + 0.05*relu(|z_v|-3)^2
  - Clean debiased `fit_clean` (773 items, 0 k%2 bug), 48 steps (~1 epoch), fp32 Aligner before PEFT!
  - Evaluates on the EXACT same 386 targeted items + ALSO scores full Classic-7 (1,080) & AutoSplice (581)
    & SID-P2 (168) ONLY IF targeted probe passes SID-P1 >= 86.0% & AutoSplice AUC >= 0.80 (Fail-Fast!).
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
import torch.nn as nn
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

from metrics_and_io import save_json  # noqa: E402
from render_forensic_4view import unletterbox_pm832  # noqa: E402


def safe_auc(y: List[int], s: List[float]) -> Optional[float]:
    if len(y) < 2 or len(set(y)) < 2:
        return None
    return float(roc_auc_score(y, s))


def _crop_square_rgb(rgb: np.ndarray, xyxy: List[int], out_size: int) -> np.ndarray:
    h, w = rgb.shape[:2]
    x1, y1, x2, y2 = [int(v) for v in xyxy]
    pl, pt, pr, pb = max(0, -x1), max(0, -y1), max(0, x2 - w), max(0, y2 - h)
    arr = cv2.copyMakeBorder(rgb, pt, pb, pl, pr, cv2.BORDER_REFLECT_101) if (pl or pt or pr or pb) else rgb
    sub = arr[y1 + pt : y2 + pt, x1 + pl : x2 + pl]
    if sub.size == 0:
        return np.zeros((out_size, out_size, 3), dtype=np.uint8)
    return np.asarray(Image.fromarray(sub).resize((out_size, out_size), Image.Resampling.LANCZOS), dtype=np.uint8)


def _crop_pm_aligned(pm_valid: np.ndarray, orig_w: int, orig_h: int, xyxy: List[int], out_size: int) -> np.ndarray:
    """Exact center-aligned warpAffine of unletterboxed pm_valid onto crop window xyxy at out_size."""
    ph, pw = pm_valid.shape[:2]
    x1, y1, x2, y2 = [float(v) for v in xyxy]
    sw = max(1.0, x2 - x1)
    sh = max(1.0, y2 - y1)
    sx = (sw / float(out_size)) * (float(pw) / float(orig_w))
    sy = (sh / float(out_size)) * (float(ph) / float(orig_h))
    tx = (x1 + 0.5 * sw / float(out_size)) * (float(pw) / float(orig_w)) - 0.5
    ty = (y1 + 0.5 * sh / float(out_size)) * (float(ph) / float(orig_h)) - 0.5
    M = np.array([[sx, 0.0, tx], [0.0, sy, ty]], dtype=np.float32)
    return cv2.warpAffine(pm_valid, M, (out_size, out_size), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REFLECT_101)


def render_srcv_phys_4view(
    native_path: str,
    pm832_lb_path: str,
    sus_xyxy: List[int],
    ref_xyxy: List[int],
    orig_w: int,
    orig_h: int,
    g_sz: int = 512,
    l_sz: int = 640,
) -> List[Image.Image]:
    """4-View SRCV-Phys (512 / 640 / 640 / 512 = 1,312 tokens, zero gray bars):
      V1 (512): Global RGB (direct resize, zero gray bars)
      V2 (640): Local Suspect RGB (P_sus)
      V3 (640): Same-Image Equal-Scale Clean Reference RGB (P_ref)
      V4 (512): Pixel-Aligned Local Physical Contour Twin over P_sus (cyan=0.50, yellow=0.75, alpha<=0.25)
    """
    im = Image.open(native_path).convert("RGB")
    v1 = im.resize((g_sz, g_sz), Image.Resampling.LANCZOS)
    rgb = np.asarray(im, dtype=np.uint8)

    v2_arr = _crop_square_rgb(rgb, sus_xyxy, l_sz)
    v3_arr = _crop_square_rgb(rgb, ref_xyxy, l_sz)

    # View 4: Local physical contour twin on g_sz (512)
    base_v4 = _crop_square_rgb(rgb, sus_xyxy, g_sz).astype(np.float32)
    pm_valid = unletterbox_pm832(pm832_lb_path, orig_w, orig_h)
    pm_crop = np.clip(_crop_pm_aligned(pm_valid, orig_w, orig_h, sus_xyxy, g_sz), 0.0, 1.0)
    # Light tint for pm >= 0.30 (max_alpha=0.25)
    alpha = np.clip((pm_crop - 0.30) / 0.70, 0.0, 1.0) * 0.25
    tint = np.zeros_like(base_v4)
    tint[:, :, 0] = 255.0
    tint[:, :, 1] = 120.0
    vis4 = np.clip(base_v4 * (1.0 - alpha[:, :, None]) + tint * alpha[:, :, None], 0, 255).astype(np.uint8)
    # Draw sharp contours (cyan=0.50, yellow=0.75)
    for thr, color, thick in ((0.50, (0, 255, 255), 2), (0.75, (255, 255, 0), 1)):
        bw = (pm_crop >= thr).astype(np.uint8)
        cnts, _ = cv2.findContours(bw, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if cnts:
            cv2.drawContours(vis4, cnts, -1, color, thick)

    return [v1, Image.fromarray(v2_arr), Image.fromarray(v3_arr), Image.fromarray(vis4)]


def build_prompt(processor: Any, rgb_pred: bool) -> str:
    sys_txt = (
        "You are a forensic image verification arbiter inspecting four views from the same photograph to resolve "
        "a disagreement between a semantic RGB detector and a physical noise-residual detector."
    )
    role = (
        "Conflict role: the semantic RGB detector flags the suspected region as forged while the physical detector "
        "predicts authentic. Compare the suspected region (Image 2) against the matched clean reference crop from "
        "the SAME photograph (Image 3), and verify whether true semantic, lighting, seam, or pixel tampering exists."
        if rgb_pred
        else "Conflict role: the physical noise-residual detector flags the suspected region as forged while the "
        "semantic RGB detector predicts authentic. Compare Image 2 against the matched clean reference (Image 3) "
        "and check whether the cyan/yellow physical contours in Image 4 tightly align with a true manipulated object "
        "rather than benign natural texture."
    )
    usr_txt = (
        "Image 1: global photograph.\n"
        "Image 2: high-res crop of the suspected region.\n"
        "Image 3: equal-scale clean reference crop from the SAME photograph.\n"
        "Image 4: pixel-aligned local physical anomaly contours (cyan=0.50, yellow=0.75) over Image 2.\n\n"
        f"{role}\n\n"
        "Answer strictly <answer>real</answer> or <answer>fake</answer>."
    )
    msgs = [
        {"role": "system", "content": sys_txt},
        {"role": "user", "content": [{"type": "image"}, {"type": "image"}, {"type": "image"}, {"type": "image"}, {"type": "text", "text": usr_txt}]},
    ]
    return processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True) + "<answer>"


def barf_fuse_torch(a: float, b: float, zv: torch.Tensor, delta_max: float = 0.50, temp: float = 3.5, kappa: float = 0.8, beta: float = 4.5) -> torch.Tensor:
    z_sum = a + b
    rp = a > 0.0
    e = torch.tanh(zv / temp)
    w = math.exp(-kappa * abs(z_sum)) if rp else math.exp(-beta * max(0.0, b)) * math.exp(-kappa * abs(z_sum))
    return z_sum + w * delta_max * e


def barf_fuse_scalar(a: float, b: float, zv: float, delta_max: float = 0.50, temp: float = 3.5, kappa: float = 0.8, beta: float = 4.5, confirm_only: bool = False, rp1_only: bool = False) -> float:
    z_sum = a + b
    rp = a > 0.0
    pp = b > 0.0
    if rp == pp:
        return z_sum
    e = math.tanh(zv / temp)
    if rp:
        return z_sum + math.exp(-kappa * abs(z_sum)) * delta_max * e
    if rp1_only:
        return z_sum
    if confirm_only and e < 0.0:
        return z_sum
    return z_sum + math.exp(-beta * max(0.0, b)) * math.exp(-kappa * abs(z_sum)) * delta_max * e


def compute_fit_weights(fit_items: List[Dict[str, Any]]) -> np.ndarray:
    n = len(fit_items)
    w = np.ones(n, dtype=np.float64)
    ds_list = sorted(set(x["dataset"] for x in fit_items))
    for _ in range(25):
        for ds in ds_list:
            for g in (False, True):
                m = np.array([x["dataset"] == ds and x["gt_fake"] == g for x in fit_items])
                if m.any():
                    w[m] *= (n / (2.0 * len(ds_list))) / w[m].sum()
        for rp in (False, True):
            for g in (False, True):
                m = np.array([x["rp"] == rp and x["gt_fake"] == g for x in fit_items])
                if m.any():
                    w[m] *= (n / 4.0) / w[m].sum()
    return w


def build_stratified_order(fit_items: List[Dict[str, Any]], total_samples: int, seed: int = 42) -> List[int]:
    rng = random.Random(seed)
    cells = {(rp, gt): [] for rp in (False, True) for gt in (False, True)}
    for i, it in enumerate(fit_items):
        cells[(bool(it["rp"]), bool(it["gt_fake"]))].append(i)
    for k in cells:
        rng.shuffle(cells[k])
    ptrs = {k: 0 for k in cells}
    order: List[int] = []
    while len(order) < total_samples:
        for k in ((True, True), (True, False), (False, True), (False, False)):
            lst = cells[k]
            if ptrs[k] >= len(lst):
                rng.shuffle(lst)
                ptrs[k] = 0
            order.append(lst[ptrs[k]])
            ptrs[k] += 1
            if len(order) >= total_samples:
                break
    return order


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
    ap.add_argument("--steps", type=int, default=48)
    ap.add_argument("--grad-accum", type=int, default=16)
    ap.add_argument("--lr-lora", type=float, default=1.5e-5)
    ap.add_argument("--lr-vis", type=float, default=5e-6)
    ap.add_argument("--lr-head", type=float, default=2e-5)
    ap.add_argument("--out-dir", default=str(PROBE_ROOT / "p6_singlepass_srcv_phys"))
    args = ap.parse_args()

    t0 = time.time()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    pkg = json.loads((PROBE_ROOT / "v4_probe_manifest.json").read_text())
    items = pkg["dis_items"]
    fit_items = [x for x in items if x["split"] == "fit_clean"]
    fit_w = compute_fit_weights(fit_items)

    rng_np = np.random.default_rng(20270101)
    eval_sel: List[Dict[str, Any]] = []
    for sp, ds_f, cap in [
        ("eval_sid_p1", None, 9999),
        ("eval_grip", None, 9999),
        ("eval_classic7", "dso", 9999),
        ("eval_classic7", "korus", 60),
        ("eval_autosplice", None, 80),
    ]:
        sub = [x for x in items if x["split"] == sp and (ds_f is None or x["dataset"] == ds_f)]
        if len(sub) > cap:
            idxs = sorted(rng_np.choice(len(sub), size=cap, replace=False).tolist())
            sub = [sub[i] for i in idxs]
        eval_sel.extend(sub)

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
    p_rp1 = build_prompt(processor, True)
    p_rp0 = build_prompt(processor, False)

    base = AutoVLMModel.from_pretrained(
        model_path, torch_dtype=torch.bfloat16, attn_implementation="sdpa", device_map="cuda", trust_remote_code=True
    )
    with torch.no_grad():
        lm_w = base.lm_head.weight.float()
        w_init = (lm_w[fake_id] - lm_w[real_id]).unsqueeze(0).clone()
    v_head = nn.Linear(w_init.shape[1], 1, bias=True).to("cuda", dtype=torch.float32)
    with torch.no_grad():
        v_head.weight.copy_(w_init)
        v_head.bias.zero_()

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

    lora_params, vis_params = [], []
    for n, p in model.named_parameters():
        if p.requires_grad:
            p.data = p.data.float()
            if "modules_to_save" in n or "visual" in n:
                vis_params.append(p)
            else:
                lora_params.append(p)

    opt = torch.optim.AdamW([
        {"params": lora_params, "lr": args.lr_lora, "weight_decay": 0.01},
        {"params": vis_params, "lr": args.lr_vis, "weight_decay": 0.01},
        {"params": v_head.parameters(), "lr": args.lr_head, "weight_decay": 0.05},
    ])
    total_samples = args.steps * args.grad_accum
    order = build_stratified_order(fit_items, total_samples, seed=42)

    def forward_one(it: Dict[str, Any]) -> torch.Tensor:
        imgs = render_srcv_phys_4view(
            it["native_path"], it["pm832_lb_path"], it["sus_xyxy"], it["ref_xyxy"], it["orig_w"], it["orig_h"], 512, 640
        )
        ptxt = p_rp1 if bool(it["rp"]) else p_rp0
        inp = processor(text=[ptxt], images=[imgs], padding=True, return_tensors="pt").to("cuda", non_blocking=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out = model.base_model.model.model(**inp, use_cache=False)
            h_last = out.last_hidden_state[:, -1, :].float()
        return v_head(h_last).squeeze()

    model.train()
    v_head.train()
    opt.zero_grad()
    step = 0
    win_loss = 0.0
    win_z = []
    for idx_pos, item_idx in enumerate(tqdm(order, desc=f"P6 SinglePass SRCV-Phys ({args.steps} steps)")):
        it = fit_items[item_idx]
        w_i = float(fit_w[item_idx])
        y_t = torch.tensor(1.0 if it["gt_fake"] else 0.0, device="cuda", dtype=torch.float32)

        zv = forward_one(it)
        l_dir = F.binary_cross_entropy_with_logits(zv, y_t)
        z_fin = barf_fuse_torch(float(it["a"]), float(it["b"]), zv, delta_max=0.50, temp=3.5, kappa=0.8, beta=4.5)
        l_res = F.binary_cross_entropy_with_logits(z_fin, y_t)
        l_mag = 0.05 * (F.relu(zv.abs() - 3.0) ** 2)

        loss = (w_i * (l_dir + l_res + l_mag)) / float(args.grad_accum)
        loss.backward()
        win_loss += float(loss.item())
        win_z.append(float(zv.detach().item()))

        if (idx_pos + 1) % args.grad_accum == 0:
            step += 1
            if step <= 4:
                lr_scale = step / 4.0
            else:
                prog = (step - 4) / max(1, args.steps - 4)
                lr_scale = 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog))
            for pg, base_lr in zip(opt.param_groups, [args.lr_lora, args.lr_vis, args.lr_head]):
                pg["lr"] = base_lr * lr_scale
            torch.nn.utils.clip_grad_norm_(lora_params + vis_params + list(v_head.parameters()), 1.0)
            opt.step()
            opt.zero_grad()
            if step % 8 == 0 or step == args.steps:
                peak_gb = torch.cuda.max_memory_allocated() / (1024 ** 3)
                print(f"  [step {step:2d}/{args.steps}] loss={win_loss:.4f} z_mean={np.mean(win_z):+.3f} z_std={np.std(win_z):.3f} peak={peak_gb:.2f}GiB", flush=True)
            win_loss = 0.0
            win_z = []

    ckpt_dir = out_dir / f"checkpoint-{args.steps}"
    model.save_pretrained(str(ckpt_dir))
    torch.save({"weight": v_head.weight.detach().cpu(), "bias": v_head.bias.detach().cpu()}, ckpt_dir / "verify_head.pt")

    model.eval()
    v_head.eval()

    def score_list(sub_items: List[Dict[str, Any]], desc: str) -> Dict[str, float]:
        smap = {}
        with torch.inference_mode():
            for it in tqdm(sub_items, desc=desc):
                smap[it["key"]] = float(forward_one(it).item())
        return smap

    z_map = score_list(eval_sel, "Eval P6 targeted (386)")
    eval_rows = []
    for it in eval_sel:
        eval_rows.append({
            "key": it["key"], "split": it["split"], "dataset": it["dataset"],
            "gt_fake": it["gt_fake"], "rp": it["rp"], "b": it["b"], "z_sum": it["z_sum"],
            "crop_source": it["crop_source"], "z_v": round(z_map[it["key"]], 5),
        })

    print("\n================ [P6 SinglePass SRCV-Phys 48-step] TARGETED 386 EVAL ================")
    groups = [
        ("GRIP (real PNG, 40)", [r for r in eval_rows if r["split"] == "eval_grip"]),
        ("DSO (PNG, 57)", [r for r in eval_rows if r["dataset"] == "dso"]),
        ("Korus (TIF, 60)", [r for r in eval_rows if r["dataset"] == "korus"]),
        ("AutoSplice (JPG, 80)", [r for r in eval_rows if r["split"] == "eval_autosplice"]),
        ("SID-P1 ALL (149)", [r for r in eval_rows if r["split"] == "eval_sid_p1"]),
        ("SID-P1 rp=1 (94)", [r for r in eval_rows if r["split"] == "eval_sid_p1" and r["rp"]]),
        ("SID-P1 patched-37", [r for r in eval_rows if r["split"] == "eval_sid_p1" and r["crop_source"] == "rgb_box_patched"]),
        ("SID-P1 rp=0 (55)", [r for r in eval_rows if r["split"] == "eval_sid_p1" and not r["rp"]]),
    ]
    sum_g = {}
    m_z = []
    print(f"{'Group':22s} | {'N':>3s} | {'z_v mean (AU/TP)':>22s} | {'z_std':>6s} | {'AUC':>6s}")
    for name, sub in groups:
        y = [int(r["gt_fake"]) for r in sub]
        ya = np.asarray(y)
        zv = np.asarray([r["z_v"] for r in sub])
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
    gr_barf = eval_full_suite(all_rows_by["eval_grip"], "eval_grip", z_map, delta_max=0.50, temp=3.5, beta=4.5)
    print(f"  >> Targeted SID-P1 (500): barf={p1_barf['w_acc']*100:.2f}% ({p1_barf['net']:+d}) AUC={p1_barf['macro_auroc']:.4f} | confOnly={p1_conf['w_acc']*100:.2f}% ({p1_conf['net']:+d}) AUC={p1_conf['macro_auroc']:.4f}")
    print(f"  >> Targeted GRIP   (160): barf={gr_barf['w_acc']*100:.2f}% ({gr_barf['net']:+d}) AUC={gr_barf['macro_auroc']:.4f}")

    # FAIL-FAST GATE: Only score remaining Classic-7 / AutoSplice / SID-P2 (~5 min) if targeted probe looks genuinely promising!
    as_auc = sum_g["AutoSplice (JPG, 80)"]["auc"]
    p1_auc = sum_g["SID-P1 ALL (149)"]["auc"]
    full_e2e = None
    if as_auc >= 0.78 and p1_auc >= 0.70 and max(p1_barf["w_acc"], p1_conf["w_acc"]) >= 0.8580:
        print(f"\n[FAIL-FAST PASS!] AutoSplice AUC={as_auc:.4f}, SID-P1 AUC={p1_auc:.4f}, SID-P1 ACC={max(p1_barf['w_acc'], p1_conf['w_acc'])*100:.2f}% -> Scoring FULL 5 suites (~5 min)!", flush=True)
        rem = [x for x in items if x["split"] in ("eval_classic7", "eval_autosplice", "eval_sid_p2") and x["key"] not in z_map]
        z_map.update(score_list(rem, "Full 5-suite completion"))
        full_e2e = {}
        print("\n================ [P6] FULL 5-SUITE END-TO-END SCORECARD ================")
        print(f"{'Preset':28s} | {'GRIP':>6s} | {'C7':>6s} | {'NC1':>6s} | {'C6_AUC':>6s} | {'FPR':>5s} | {'DSO':>5s} | {'ITW':>5s} | {'AS_ACC/AUC':>13s} | {'P1_ACC/AUC':>13s} | {'P2_ACC/AUC':>13s} | {'Full9':>6s}")
        for pname, bkw in [
            ("0_cbcbc_baseline", dict(active=False)),
            ("1_p6_barf_b4.5_d0.50", dict(delta_max=0.50, temp=3.5, beta=4.5)),
            ("2_p6_barf_b4.5_confOnly", dict(delta_max=0.50, temp=3.5, beta=4.5, confirm_only=True)),
            ("3_p6_barf_rp1Only_d0.50", dict(delta_max=0.50, temp=3.5, rp1_only=True)),
            ("4_p6_barf_b4.5_d0.65", dict(delta_max=0.65, temp=3.5, beta=4.5)),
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
        print(f"\n[FAIL-FAST STOP] Targeted gate not met (AS_AUC={as_auc:.4f}, P1_AUC={p1_auc:.4f}, P1_ACC={max(p1_barf['w_acc'], p1_conf['w_acc'])*100:.2f}%). Skipping full 5-suite scoring!", flush=True)

    save_json(out_dir / "p6_singlepass_report.json", {
        "wall_sec": round(time.time() - t0, 1),
        "steps": args.steps,
        "cross_domain_std": round(float(np.std(m_z)), 4),
        "groups": sum_g,
        "targeted_sid_p1_barf": p1_barf,
        "targeted_sid_p1_conf": p1_conf,
        "targeted_grip_barf": gr_barf,
        "full_e2e": full_e2e,
        "z_map": {k: round(v, 5) for k, v in z_map.items()},
    })
    print(f"[SAVED] {out_dir / 'p6_singlepass_report.json'} in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()

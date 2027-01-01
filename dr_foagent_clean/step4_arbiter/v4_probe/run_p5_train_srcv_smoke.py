#!/usr/bin/env python3
"""Stage-1 P5-Train Probe (~7 min GPU, 35-step SRCV Dual-Order Antisymmetric VLM Smoke).

Cleanly tests end-to-end fine-tuning of Qwen3-VL-4B-Instruct on:
  - 3-View SRCV input (View 1: 512x512 global RGB zero gray-bars; View 2: 640x640 Region A; View 3: 640x640 Region B)
    Total 1,056 visual tokens -> ~13 GiB peak VRAM, ~2x faster than v3!
  - True dual-order antisymmetric readout: z_sym = 0.5 * (f(Global, Sus, Ref) - f(Global, Ref, Sus))
  - Exact BARF-isomorphic loss (delta_max=0.50, T=3.5, kappa=0.8, beta=4.5), tau0=1.0, NO EMA lag,
    v_head lr=2e-5 wd=0.05, magnitude cap relu(|z_sym|-3.0)^2, fp32-promoted Aligner before PEFT!
  - Trained ONLY on debiased `fit_clean` (773 items, 0 k%2 codec shortcut, 0 leakage into Classic-7/SID/AS/GRIP).
  - Evaluates immediately on the EXACT same 386 targeted items as P5-Zero (ALL SID-P1 149, ALL GRIP 40,
    ALL DSO 57, Korus 60, AutoSplice 80) + reload fp32 parity check.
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
from typing import Any, Dict, List, Optional, Tuple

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

from metrics_and_io import save_json  # noqa: E402


def safe_auc(y: List[int], s: List[float]) -> Optional[float]:
    if len(y) < 2 or len(set(y)) < 2:
        return None
    return float(roc_auc_score(y, s))


def render_srcv_3view(native_path: str, box_a: List[int], box_b: List[int], g_sz: int = 512, l_sz: int = 640) -> List[Image.Image]:
    im = Image.open(native_path).convert("RGB")
    v1 = im.resize((g_sz, g_sz), Image.Resampling.LANCZOS)
    rgb = np.asarray(im, dtype=np.uint8)
    h, w = rgb.shape[:2]

    def crop_one(xyxy: List[int]) -> Image.Image:
        x1, y1, x2, y2 = [int(v) for v in xyxy]
        pl, pt, pr, pb = max(0, -x1), max(0, -y1), max(0, x2 - w), max(0, y2 - h)
        arr = cv2.copyMakeBorder(rgb, pt, pb, pl, pr, cv2.BORDER_REFLECT_101) if (pl or pt or pr or pb) else rgb
        sub = arr[y1 + pt : y2 + pt, x1 + pl : x2 + pl]
        if sub.size == 0:
            return Image.new("RGB", (l_sz, l_sz), (0, 0, 0))
        return Image.fromarray(sub, mode="RGB").resize((l_sz, l_sz), Image.Resampling.LANCZOS)

    return [v1, crop_one(box_a), crop_one(box_b)]


def build_srcv_prompt(processor: Any, rgb_pred: bool) -> str:
    sys_txt = (
        "You are a forensic image verification arbiter comparing two equal-scale regions from the same photograph "
        "to resolve a disagreement between a semantic detector and a physical noise-residual detector."
    )
    role = (
        "The semantic detector flags a forgery while the physical detector predicts authentic."
        if rgb_pred
        else "The physical noise detector flags an anomaly while the semantic detector predicts authentic."
    )
    usr_txt = (
        "Image 1: global photograph.\n"
        "Image 2: Region A (high-res crop).\n"
        "Image 3: Region B (equal-scale reference crop from the SAME photograph).\n\n"
        f"Conflict role: {role}\n"
        "Compare Region A against Region B from the same camera/file. Decide whether Region A shows local "
        "manipulation, splicing seam, AI inpainting, or unnatural inconsistency absent in Region B "
        "(answer fake if Region A is the manipulated region, real otherwise).\n"
        "Answer strictly <answer>real</answer> or <answer>fake</answer>."
    )
    msgs = [
        {"role": "system", "content": sys_txt},
        {"role": "user", "content": [{"type": "image"}, {"type": "image"}, {"type": "image"}, {"type": "text", "text": usr_txt}]},
    ]
    return processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True) + "<answer>"


def barf_fuse_torch(a: float, b: float, z_sym: torch.Tensor, delta_max: float = 0.50, temp: float = 3.5, kappa: float = 0.8, beta: float = 4.5) -> torch.Tensor:
    z_sum = a + b
    rp = a > 0.0
    e = torch.tanh(z_sym / temp)
    if rp:
        w = math.exp(-kappa * abs(z_sum))
    else:
        w = math.exp(-beta * max(0.0, b)) * math.exp(-kappa * abs(z_sum))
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
    keys_cycle = [(True, True), (True, False), (False, True), (False, False)]
    while len(order) < total_samples:
        for k in keys_cycle:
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
    gts, scs = [], []
    c = w2r = r2w = fp = au = 0
    for r in all_rows:
        zf = float(r["z_sum"])
        if r["dis"] and bkw.get("active", True):
            k = f"{split_name}:{r['idx']}_{int(r['rp'])}"
            zf = barf_fuse_scalar(float(r["a"]), float(r["b"]), smap[k], **bkw)
            if (zf > 0) != (float(r["z_sum"]) > 0):
                if (zf > 0) == bool(r["gt_fake"]):
                    w2r += 1
                else:
                    r2w += 1
        pred = zf > 0
        if pred == bool(r["gt_fake"]):
            c += 1
        if not bool(r["gt_fake"]):
            au += 1
            if pred:
                fp += 1
        gts.append(int(bool(r["gt_fake"])))
        scs.append(zf)
    return {
        "acc": round(c / len(all_rows), 4),
        "auroc": round(safe_auc(gts, scs) or 0.0, 4),
        "fpr": round(fp / max(1, au), 4),
        "net": w2r - r2w,
        "w2r": w2r,
        "r2w": r2w,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=35)
    ap.add_argument("--grad-accum", type=int, default=16)
    ap.add_argument("--lr-lora", type=float, default=1.5e-5)
    ap.add_argument("--lr-vis", type=float, default=5e-6)
    ap.add_argument("--lr-head", type=float, default=2e-5)
    ap.add_argument("--out-dir", default=str(PROBE_ROOT / "p5_train_srcv_smoke"))
    args = ap.parse_args()

    t0 = time.time()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    pkg = json.loads((PROBE_ROOT / "v4_probe_manifest.json").read_text())
    items = pkg["dis_items"]
    fit_items = [x for x in items if x["split"] == "fit_clean"]
    fit_w = compute_fit_weights(fit_items)

    # Same 386 targeted eval items as P5-Zero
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
    p_rp1 = build_srcv_prompt(processor, True)
    p_rp0 = build_srcv_prompt(processor, False)

    base = AutoVLMModel.from_pretrained(
        model_path, torch_dtype=torch.bfloat16, attn_implementation="sdpa", device_map="cuda", trust_remote_code=True
    )
    # Zero-bias verify head initialized from lm_head[fake] - lm_head[real]
    with torch.no_grad():
        lm_w = base.lm_head.weight.float()
        w_init = (lm_w[fake_id] - lm_w[real_id]).unsqueeze(0).clone()
    v_head = nn.Linear(w_init.shape[1], 1, bias=True).to("cuda", dtype=torch.float32)
    with torch.no_grad():
        v_head.weight.copy_(w_init)
        v_head.bias.zero_()

    # Promote Aligner to fp32 BEFORE PEFT wrapping (permanent fix against bf16 underflow/truncation!)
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
    print(f"[P5-TRAIN] Trainable: lora={sum(p.numel() for p in lora_params)/1e6:.2f}M, vis_aligner={sum(p.numel() for p in vis_params)/1e6:.2f}M, head={sum(p.numel() for p in v_head.parameters())}", flush=True)

    opt = torch.optim.AdamW([
        {"params": lora_params, "lr": args.lr_lora, "weight_decay": 0.01},
        {"params": vis_params, "lr": args.lr_vis, "weight_decay": 0.01},
        {"params": v_head.parameters(), "lr": args.lr_head, "weight_decay": 0.05},
    ])
    total_samples = args.steps * args.grad_accum
    order = build_stratified_order(fit_items, total_samples, seed=42)

    def forward_single(imgs: List[Image.Image], rp: bool) -> torch.Tensor:
        ptxt = p_rp1 if rp else p_rp0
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
    for idx_pos, item_idx in enumerate(tqdm(order, desc=f"P5-Train SRCV ({args.steps} steps)")):
        it = fit_items[item_idx]
        w_i = float(fit_w[item_idx])
        y_t = torch.tensor(1.0 if it["gt_fake"] else 0.0, device="cuda", dtype=torch.float32)
        rp = bool(it["rp"])

        # Forward (Global, Sus, Ref) and (Global, Ref, Sus)
        im_fwd = render_srcv_3view(it["native_path"], it["sus_xyxy"], it["ref_xyxy"], 512, 640)
        im_rev = [im_fwd[0], im_fwd[2], im_fwd[1]]
        z_fwd = forward_single(im_fwd, rp)
        z_rev = forward_single(im_rev, rp)
        z_sym = 0.5 * (z_fwd - z_rev)

        # Isomorphic 3-term loss (tau0=1.0, BARF, magnitude cap + authentic antisymmetry)
        l_dir = F.binary_cross_entropy_with_logits(z_sym, y_t)
        z_fin = barf_fuse_torch(float(it["a"]), float(it["b"]), z_sym, delta_max=0.50, temp=3.5, kappa=0.8, beta=4.5)
        l_res = F.binary_cross_entropy_with_logits(z_fin, y_t)
        l_mag = 0.05 * (F.relu(z_sym.abs() - 3.0) ** 2)
        l_anti = 0.05 * (1.0 - y_t) * ((z_fwd + z_rev) ** 2)

        loss = (w_i * (l_dir + l_res + l_mag + l_anti)) / float(args.grad_accum)
        loss.backward()
        win_loss += float(loss.item())
        win_z.append(float(z_sym.detach().item()))

        if (idx_pos + 1) % args.grad_accum == 0:
            step += 1
            # Linear warmup 4 steps then cosine decay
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
            if step % 5 == 0 or step == args.steps:
                peak_gb = torch.cuda.max_memory_allocated() / (1024 ** 3)
                print(f"  [step {step:2d}/{args.steps}] loss={win_loss:.4f} z_sym_mean={np.mean(win_z):+.3f} z_sym_std={np.std(win_z):.3f} peak={peak_gb:.2f}GiB", flush=True)
            win_loss = 0.0
            win_z = []

    # Save checkpoint cleanly
    ckpt_dir = out_dir / f"checkpoint-{args.steps}"
    model.save_pretrained(str(ckpt_dir))
    torch.save({"weight": v_head.weight.detach().cpu(), "bias": v_head.bias.detach().cpu()}, ckpt_dir / "verify_head.pt")

    # Evaluate on exact 386 targeted items (both fwd and dual-order sym)
    model.eval()
    v_head.eval()
    eval_rows = []
    with torch.inference_mode():
        for it in tqdm(eval_sel, desc="Eval P5-Train (386 dual-order)"):
            im_fwd = render_srcv_3view(it["native_path"], it["sus_xyxy"], it["ref_xyxy"], 512, 640)
            im_rev = [im_fwd[0], im_fwd[2], im_fwd[1]]
            zf = float(forward_single(im_fwd, bool(it["rp"])).item())
            zr = float(forward_single(im_rev, bool(it["rp"])).item())
            eval_rows.append({
                "key": it["key"], "split": it["split"], "dataset": it["dataset"],
                "gt_fake": it["gt_fake"], "rp": it["rp"], "b": it["b"], "z_sum": it["z_sum"],
                "crop_source": it["crop_source"],
                "z_fwd": round(zf, 5), "z_rev": round(zr, 5), "z_sym": round(0.5 * (zf - zr), 5),
            })

    print("\n================ [P5-Train 35-step] SRCV DUAL-ORDER EVAL (386 TARGETED ITEMS) ================")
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
    print(f"{'Group':22s} | {'N':>3s} | {'z_fwd mean (AU/TP) AUC':>29s} | {'z_sym mean (AU/TP) AUC':>29s} | {'z_sym_std':>9s}")
    m_sym = []
    sum_g = {}
    for name, sub in groups:
        y = [int(r["gt_fake"]) for r in sub]
        ya = np.asarray(y)
        zf = np.asarray([r["z_fwd"] for r in sub])
        zs = np.asarray([r["z_sym"] for r in sub])
        af, as_ = safe_auc(y, zf.tolist()), safe_auc(y, zs.tolist())
        auf, tpf = zf[ya == 0].mean(), zf[ya == 1].mean()
        aus, tps = zs[ya == 0].mean(), zs[ya == 1].mean()
        if name in ("GRIP (real PNG, 40)", "DSO (PNG, 57)", "Korus (TIF, 60)", "AutoSplice (JPG, 80)", "SID-P1 ALL (149)"):
            m_sym.append(float(zs.mean()))
        sum_g[name] = {
            "n": len(sub),
            "z_fwd_mean": round(float(zf.mean()), 3), "z_fwd_auc": round(af or 0.0, 4),
            "z_sym_mean": round(float(zs.mean()), 3), "z_sym_au": round(float(aus), 3), "z_sym_tp": round(float(tps), 3),
            "z_sym_std": round(float(zs.std()), 3), "z_sym_auc": round(as_ or 0.0, 4),
        }
        print(f"{name:22s} | {len(sub):3d} | {zf.mean():+6.2f} ({auf:+5.2f}/{tpf:+5.2f}) {af:.4f} | {zs.mean():+6.2f} ({aus:+5.2f}/{tps:+5.2f}) {as_:.4f} | {zs.std():9.3f}")
    print(f"  >> Cross-domain std(z_sym_mean) = {np.std(m_sym):.3f}")

    smap_sym = {r["key"]: r["z_sym"] for r in eval_rows}
    all_rows_by = pkg["all_rows_by_suite"]
    print("\n================ [P5-Train] EXACT FULL-SUITE SID-P1 (500) & GRIP (160) END-TO-END ================")
    e2e = {}
    for label, bkw in [
        ("0_cbcbc_baseline", dict(active=False)),
        ("1_p5train_sym + barf(b4.5, d0.50)", dict(delta_max=0.50, temp=3.5, beta=4.5)),
        ("2_p5train_sym + barf(b4.5, confOnly)", dict(delta_max=0.50, temp=3.5, beta=4.5, confirm_only=True)),
        ("3_p5train_sym + rp1Only(d0.50)", dict(delta_max=0.50, temp=3.5, rp1_only=True)),
        ("4_p5train_sym + barf(b4.5, d0.40, T2.5)", dict(delta_max=0.40, temp=2.5, beta=4.5)),
    ]:
        p1m = eval_full_suite(all_rows_by["eval_sid_p1"], "eval_sid_p1", smap_sym, **bkw)
        grm = eval_full_suite(all_rows_by["eval_grip"], "eval_grip", smap_sym, **bkw)
        e2e[label] = {"sid_p1": p1m, "grip": grm}
        print(f"{label:42s} | SID-P1: ACC={p1m['acc']*100:5.2f}% ({p1m['net']:+d}: +{p1m['w2r']}/-{p1m['r2w']}) AUC={p1m['auroc']:.4f} FPR={p1m['fpr']*100:4.1f}% | GRIP: ACC={grm['acc']*100:5.2f}% ({grm['net']:+d}) AUC={grm['auroc']:.4f}")

    # Reload fp32 parity check on first 4 samples!
    ref4 = [r["z_sym"] for r in eval_rows[:4]]
    del model, base, opt
    gc.collect()
    torch.cuda.empty_cache()

    from peft import PeftModel
    base2 = AutoVLMModel.from_pretrained(model_path, torch_dtype=torch.bfloat16, attn_implementation="sdpa", device_map="cuda", trust_remote_code=True)
    base2.model.visual.merger.float()
    if hasattr(base2.model.visual, "deepstack_merger_list"):
        for m in base2.model.visual.deepstack_merger_list:
            m.float()
    model2 = PeftModel.from_pretrained(base2, str(ckpt_dir)).eval()
    vh2_ckpt = torch.load(ckpt_dir / "verify_head.pt", map_location="cuda")
    v_head2 = nn.Linear(vh2_ckpt["weight"].shape[1], 1, bias=True).to("cuda", dtype=torch.float32)
    with torch.no_grad():
        v_head2.weight.copy_(vh2_ckpt["weight"].to("cuda", dtype=torch.float32))
        v_head2.bias.copy_(vh2_ckpt["bias"].to("cuda", dtype=torch.float32))
    v_head2.eval()
    rel4 = []
    with torch.inference_mode():
        for it in eval_sel[:4]:
            im_fwd = render_srcv_3view(it["native_path"], it["sus_xyxy"], it["ref_xyxy"], 512, 640)
            im_rev = [im_fwd[0], im_fwd[2], im_fwd[1]]
            ptxt = p_rp1 if bool(it["rp"]) else p_rp0
            def _f2(imgs):
                inp = processor(text=[ptxt], images=[imgs], padding=True, return_tensors="pt").to("cuda")
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    h = model2.base_model.model.model(**inp, use_cache=False).last_hidden_state[:, -1, :].float()
                return float(v_head2(h).squeeze().item())
            rel4.append(0.5 * (_f2(im_fwd) - _f2(im_rev)))
    max_dz = max(abs(a - b) for a, b in zip(ref4, rel4))
    print(f"[FP32 RELOAD PARITY CHECK] 4-sample max|dz| = {max_dz:.6f} (PASS < 1e-3: {max_dz < 1e-3})", flush=True)

    save_json(out_dir / "p5_train_srcv_smoke.json", {
        "wall_sec": round(time.time() - t0, 1),
        "steps": args.steps,
        "reload_max_dz": round(max_dz, 6),
        "cross_domain_std_sym": round(float(np.std(m_sym)), 4),
        "groups": sum_g,
        "end2end": e2e,
        "rows": eval_rows,
    })
    print(f"[SAVED] {out_dir / 'p5_train_srcv_smoke.json'} in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()

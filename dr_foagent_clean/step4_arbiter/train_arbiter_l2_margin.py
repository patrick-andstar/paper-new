#!/usr/bin/env python3
"""Step 4C-v2: Native PyTorch 1-step margin/BCE trainer for pure-visual 832x832x3 Agent-Arbiter.

Key design (P0-3 finalized):
  1. Pure-visual 3-View 832x832x3 input (zero upstream scalar/conflict text leakage),
     sharing exact render_3views() and build_pure_visual_3view_prompt() with inference.
  2. Single-step prefill appended with '<answer>' (use_cache=False, logits_to_keep=1),
     directly reading z_arb = float32(logit('fake') - logit('real')).
  3. 100% train-inference isomorphic loss:
       - direct: w_i * BCEWithLogits(z_arb, y_i)
       - joint:  w_i * [BCEWithLogits(z_arb, y_i)
                        + lambda_res * m_dis_i * BCEWithLogits(z_sum_i + gamma * z_arb, y_i)]
     where m_dis_i = 1 ONLY for true disagreements (non-disagreement hard cases force m_dis = 0),
     and ZERO drifting frozen b_fixed / sigma_fixed constants.
  4. Selective visual unfreezing saved inside a single standard PEFT checkpoint:
       - LLM linear layers: LoRA (r=16, alpha=32)
       - ViT top-N blocks (default blocks 22-23 of 0..23): LoRA (r=16, alpha=32)
       - Aligner (merger + deepstack_merger_list): full fine-tuning via modules_to_save
     Differential AdamW learning rates: lr_llm vs lr_vis, cosine schedule with 10% min LR.
  5. Built-in LOSO cross-source evaluation panel tracking:
       (a) Aligned-WRONG conditional AUROC & ACC
       (b) wrong->right rescues, right->wrong hurts, net flips
       (c) Full-flow W_ACC & AUROC delta vs Aligned
       (d) Per-quadrant ACC & follow_RGB collapse guard (>75% warn, >80% early-stop).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm

os.environ["MAX_PIXELS"] = "1003520"

CLEAN_ROOT = Path("/root/autodl-tmp/dr_foagent_clean")
sys.path.insert(0, str(CLEAN_ROOT / "common"))
sys.path.insert(0, str(CLEAN_ROOT / "step4_arbiter"))

from metrics_and_io import compute_image_metrics, save_json, sigmoid  # noqa: E402
from run_arbiter_vlm import (  # noqa: E402
    ARBITER_SYSTEM_PROMPT,
    build_pure_visual_3view_prompt,
    render_3views,
)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def build_prompt_text(processor: Any) -> str:
    msgs = [
        {"role": "system", "content": ARBITER_SYSTEM_PROMPT},
        {
            "role": "user",
            "content": [
                {"type": "image"},
                {"type": "image"},
                {"type": "image"},
                {"type": "text", "text": build_pure_visual_3view_prompt()},
            ],
        },
    ]
    return processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True) + "<answer>"


def encode_single_item(processor: Any, prompt_text: str, item: Dict[str, Any], canvas_size: int = 832) -> Dict[str, torch.Tensor]:
    vg, vl, vh = render_3views(item["native_path"], item["pm832_lb_path"], item["crop_xyxy"], canvas_size=canvas_size)
    inputs = processor(text=[prompt_text], images=[vg, vl, vh], padding=True, return_tensors="pt")
    return inputs


def evaluate_loso(
    model: Any,
    processor: Any,
    prompt_text: str,
    loso_payload: Dict[str, Any],
    fake_id: int,
    real_id: int,
    gamma: float,
    canvas_size: int = 832,
    eval_batch_size: int = 4,
) -> Dict[str, Any]:
    """Evaluate current arbiter on held-out LOSO cross-source dataset (full flow + Aligned-WRONG panel)."""
    model.eval()
    all_rows = loso_payload["all_rows"]
    dis_items = loso_payload["dis_items"]

    z_by_idx: Dict[int, float] = {}
    with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
        for start in range(0, len(dis_items), eval_batch_size):
            batch = dis_items[start : start + eval_batch_size]
            texts = [prompt_text] * len(batch)
            images = []
            for it in batch:
                vg, vl, vh = render_3views(it["native_path"], it["pm832_lb_path"], it["crop_xyxy"], canvas_size=canvas_size)
                images.extend([vg, vl, vh])
            inputs = processor(text=texts, images=images, padding=True, return_tensors="pt")
            inputs = inputs.to(model.device, non_blocking=True)
            out = model(**inputs, use_cache=False, logits_to_keep=1)
            last_logits = out.logits[:, -1, :].float()
            zs = (last_logits[:, fake_id] - last_logits[:, real_id]).cpu().tolist()
            for it, z in zip(batch, zs):
                z_by_idx[int(it["idx"])] = float(z)

    dis_rows = [r for r in all_rows if r["is_disagreement"]]
    z_arr = np.asarray([z_by_idx[int(r["idx"])] for r in dis_rows], dtype=np.float64)
    gts_dis = [bool(r["gt_fake"]) for r in dis_rows]
    dis_m = compute_image_metrics(gts_dis, probs=[sigmoid(z) for z in z_arr.tolist()], preds=(z_arr > 0).tolist())

    # Conditional Aligned-WRONG & Aligned-RIGHT
    w_gts, w_zs, r_gts, r_zs = [], [], [], []
    quad_hits: Dict[str, List[int]] = {}
    follow_rgb_cnt = 0
    for r, z in zip(dis_rows, z_arr.tolist()):
        pred_f = z > 0.0
        if pred_f == bool(r["rgb_pred"]):
            follow_rgb_cnt += 1
        quad_hits.setdefault(r["quad"], []).append(int(pred_f == bool(r["gt_fake"])))
        if bool(r["aligned_pred"]) != bool(r["gt_fake"]):
            w_gts.append(bool(r["gt_fake"]))
            w_zs.append(z)
        else:
            r_gts.append(bool(r["gt_fake"]))
            r_zs.append(z)

    wrong_m = compute_image_metrics(w_gts, probs=[sigmoid(z) for z in w_zs], preds=[z > 0 for z in w_zs]) if w_gts else {}
    right_m = compute_image_metrics(r_gts, probs=[sigmoid(z) for z in r_zs], preds=[z > 0 for z in r_zs]) if r_gts else {}
    follow_rgb_rate = follow_rgb_cnt / max(1, len(dis_rows))

    # Full-flow baseline vs Direct Isomorphic Residual (z_sum + gamma * z_arb) — unified sigmoid(z) scale ([P0-EVAL-1 FIX])
    all_gts = [bool(r["gt_fake"]) for r in all_rows]
    base_probs = [sigmoid(float(r["z_sum"])) for r in all_rows]
    base_preds = [bool(r["aligned_pred"]) for r in all_rows]
    base_m = compute_image_metrics(all_gts, probs=base_probs, preds=base_preds)

    iso_gammas = sorted(set([0.15, 0.3, 0.5, 0.8, round(gamma, 3)]))
    fusion_table: Dict[str, Dict[str, Any]] = {}
    for g in iso_gammas:
        probs_f, preds_f = [], []
        w2r = r2w = 0
        for r in all_rows:
            if not r["is_disagreement"]:
                probs_f.append(sigmoid(float(r["z_sum"])))
                preds_f.append(bool(r["aligned_pred"]))
            else:
                zf = float(r["z_sum"]) + g * z_by_idx[int(r["idx"])]
                pf = zf > 0.0
                probs_f.append(sigmoid(zf))
                preds_f.append(pf)
                if bool(r["aligned_pred"]) != bool(r["gt_fake"]) and pf == bool(r["gt_fake"]):
                    w2r += 1
                elif bool(r["aligned_pred"]) == bool(r["gt_fake"]) and pf != bool(r["gt_fake"]):
                    r2w += 1
        fm = compute_image_metrics(all_gts, probs=probs_f, preds=preds_f)
        fusion_table[f"iso_g{g}"] = {
            "ACC": fm["ACC"],
            "delta_ACC": round(fm["ACC"] - base_m["ACC"], 4),
            "AUROC": fm["AUROC"],
            "delta_AUROC": round((fm["AUROC"] or 0.0) - (base_m["AUROC"] or 0.0), 4),
            "FPR": fm["FPR"],
            "w2r": w2r,
            "r2w": r2w,
            "net_flips": w2r - r2w,
        }

    # Also report centered-std residual at gamma=0.5 for diagnostic comparison (useful at step 0)
    z_mean = float(np.mean(z_arr))
    z_std = max(1e-6, float(np.std(z_arr)))
    probs_c, preds_c = [], []
    w2r_c = r2w_c = 0
    for r in all_rows:
        if not r["is_disagreement"]:
            probs_c.append(sigmoid(float(r["z_sum"])))
            preds_c.append(bool(r["aligned_pred"]))
        else:
            zf = float(r["z_sum"]) + 0.5 * (z_by_idx[int(r["idx"])] - z_mean) / z_std
            pf = zf > 0.0
            probs_c.append(sigmoid(zf))
            preds_c.append(pf)
            if bool(r["aligned_pred"]) != bool(r["gt_fake"]) and pf == bool(r["gt_fake"]):
                w2r_c += 1
            elif bool(r["aligned_pred"]) == bool(r["gt_fake"]) and pf != bool(r["gt_fake"]):
                r2w_c += 1
    cm = compute_image_metrics(all_gts, probs=probs_c, preds=preds_c)
    fusion_table["centered_g0.5"] = {
        "ACC": cm["ACC"],
        "delta_ACC": round(cm["ACC"] - base_m["ACC"], 4),
        "AUROC": cm["AUROC"],
        "delta_AUROC": round((cm["AUROC"] or 0.0) - (base_m["AUROC"] or 0.0), 4),
        "FPR": cm["FPR"],
        "w2r": w2r_c,
        "r2w": r2w_c,
        "net_flips": w2r_c - r2w_c,
    }

    model.train()
    return {
        "n_all": len(all_rows),
        "n_dis": len(dis_rows),
        "base_aligned": {"ACC": base_m["ACC"], "AUROC": base_m["AUROC"], "FPR": base_m["FPR"]},
        "z_mean": round(z_mean, 4),
        "z_std": round(z_std, 4),
        "dis_auroc": dis_m["AUROC"],
        "dis_raw_acc": dis_m["ACC"],
        "dis_fpr": dis_m["FPR"],
        "aligned_wrong_n": len(w_gts),
        "aligned_wrong_auroc": wrong_m.get("AUROC"),
        "aligned_wrong_acc": wrong_m.get("ACC"),
        "aligned_right_n": len(r_gts),
        "aligned_right_auroc": right_m.get("AUROC"),
        "follow_rgb_rate": round(follow_rgb_rate, 4),
        "quad_acc": {k: round(float(np.mean(v)), 4) for k, v in sorted(quad_hits.items())},
        "fusion": fusion_table,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-path", default=str(CLEAN_ROOT / "models" / "Qwen3-VL-4B-Instruct"))
    ap.add_argument("--init-adapter", default="", help="Optional PEFT adapter dir to warm-start from (e.g. direct -> joint)")
    ap.add_argument("--train-json", required=True, help="JSON list of pure-visual training items")
    ap.add_argument("--loso-val-json", required=True, help="JSON dict with all_rows + dis_items for held-out LOSO source")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--loss-mode", choices=["direct", "joint"], default="direct")
    ap.add_argument("--lambda-res", type=float, default=0.5, help="Weight on isomorphic residual BCE when loss-mode=joint")
    ap.add_argument("--gamma", type=float, default=0.5, help="Isomorphic residual coefficient gamma in z_sum + gamma * z_arb")
    ap.add_argument("--unfreeze-mode", choices=["llm_aligner_vit2", "llm_aligner"], default="llm_aligner_vit2")
    ap.add_argument("--vit-top-layers", type=int, default=2, help="Number of top ViT blocks (out of 24) to attach LoRA")
    ap.add_argument("--lora-rank", type=int, default=16)
    ap.add_argument("--lora-alpha", type=int, default=32)
    ap.add_argument("--lr-llm", type=float, default=2e-5)
    ap.add_argument("--lr-vis", type=float, default=8e-6)
    ap.add_argument("--weight-decay", type=float, default=0.05)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--grad-accum", type=int, default=16)
    ap.add_argument("--warmup-ratio", type=float, default=0.08)
    ap.add_argument("--max-grad-norm", type=float, default=1.0)
    ap.add_argument("--eval-steps", type=int, default=60)
    ap.add_argument("--smoke-steps", type=int, default=0, help="If >0, run N optimizer steps smoke test and exit with VRAM/grad report")
    ap.add_argument("--canvas-size", type=int, default=832)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    set_seed(args.seed)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    save_json(out_dir / "train_args.json", vars(args))

    train_items: List[Dict[str, Any]] = json.loads(Path(args.train_json).read_text(encoding="utf-8"))
    loso_payload: Dict[str, Any] = json.loads(Path(args.loso_val_json).read_text(encoding="utf-8"))
    print(
        f"[INIT] train_n={len(train_items)} (dis={sum(int(x.get('is_disagreement', False)) for x in train_items)}), "
        f"loso_all={len(loso_payload['all_rows'])}, loso_dis={len(loso_payload['dis_items'])}",
        flush=True,
    )

    from peft import LoraConfig, get_peft_model
    from transformers import AutoProcessor

    try:
        from transformers import AutoModelForImageTextToText as AutoVLMModel
    except ImportError:
        from transformers import AutoModelForVision2Seq as AutoVLMModel

    processor = AutoProcessor.from_pretrained(args.model_path, trust_remote_code=True)
    if hasattr(processor, "image_processor"):
        processor.image_processor.max_pixels = 1003520
    processor.tokenizer.padding_side = "left"
    if processor.tokenizer.pad_token_id is None:
        processor.tokenizer.pad_token = processor.tokenizer.eos_token

    fake_ids = processor.tokenizer.encode("fake", add_special_tokens=False)
    real_ids = processor.tokenizer.encode("real", add_special_tokens=False)
    assert len(fake_ids) == 1 and len(real_ids) == 1
    fake_id, real_id = fake_ids[0], real_ids[0]
    prompt_text = build_prompt_text(processor)

    base_model = AutoVLMModel.from_pretrained(
        args.model_path,
        torch_dtype=torch.bfloat16,
        attn_implementation="sdpa",
        device_map="cuda",
        trust_remote_code=True,
    )
    base_model.config.use_cache = False

    # Construct exact target regex for LLM + optional ViT top-k blocks (Qwen3-VL-4B has blocks 0..23)
    llm_regex = r"model\.language_model\.layers\.\d+\.(self_attn\.(q|k|v|o)_proj|mlp\.(gate|up|down)_proj)$"
    if args.unfreeze_mode == "llm_aligner_vit2" and args.vit_top_layers > 0:
        n_blocks = len(base_model.model.visual.blocks)
        top_ids = "|".join(str(i) for i in range(max(0, n_blocks - args.vit_top_layers), n_blocks))
        vit_regex = rf"model\.visual\.blocks\.({top_ids})\.(attn\.(qkv|proj)|mlp\.linear_fc[12])$"
        target_regex = f"({llm_regex})|({vit_regex})"
    else:
        target_regex = llm_regex

    # Full unfreeze of Aligner (merger + each child of Qwen3-VL multi-scale deepstack_merger_list)
    modules_to_save = ["merger"]
    if hasattr(base_model.model.visual, "deepstack_merger_list"):
        for ds_i in range(len(base_model.model.visual.deepstack_merger_list)):
            modules_to_save.append(f"deepstack_merger_list.{ds_i}")

    if args.init_adapter:
        from peft import PeftModel
        print(f"[INIT-ADAPTER] Loading warm-start PEFT adapter from {args.init_adapter} (is_trainable=True)", flush=True)
        model = PeftModel.from_pretrained(base_model, args.init_adapter, is_trainable=True)
    else:
        lora_cfg = LoraConfig(
            r=args.lora_rank,
            lora_alpha=args.lora_alpha,
            lora_dropout=0.05,
            bias="none",
            target_modules=target_regex,
            modules_to_save=modules_to_save,
        )
        model = get_peft_model(base_model, lora_cfg)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()

    # Split trainable parameters into 3 monitored groups (LLM_LoRA, ViT_LoRA, Aligner_Full)
    # Promote ALL trainable weights to fp32 master weights to prevent bf16 ULP freeze (same root cause as [M1-P0-1])!
    llm_params, vit_params, aligner_params = [], [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        p.data = p.data.float()
        if "merger" in name:
            aligner_params.append(p)
        elif "visual.blocks" in name:
            vit_params.append(p)
        else:
            llm_params.append(p)

    n_llm = sum(p.numel() for p in llm_params)
    n_vit = sum(p.numel() for p in vit_params)
    n_aln = sum(p.numel() for p in aligner_params)
    n_tot = sum(p.numel() for p in model.parameters())
    assert all(p.dtype == torch.float32 for p in llm_params + vit_params + aligner_params), "Trainable params must be fp32!"
    print(
        f"[PARAMS-FP32] trainable={(n_llm+n_vit+n_aln)/1e6:.2f}M / {n_tot/1e6:.1f}M "
        f"(LLM_LoRA_fp32={n_llm/1e6:.2f}M, ViT_Top_LoRA_fp32={n_vit/1e6:.2f}M, Aligner_Full_fp32={n_aln/1e6:.2f}M)",
        flush=True,
    )
    assert n_llm > 0 and n_aln > 0, "Expected non-empty LLM_LoRA and Aligner trainable params!"
    if args.unfreeze_mode == "llm_aligner_vit2":
        assert n_vit > 0, "Expected non-empty ViT top-block LoRA params!"

    aln_init_snaps = [p.detach().clone() for p in aligner_params] if args.smoke_steps > 0 else []
    vit_init_snaps = [p.detach().clone() for p in vit_params] if args.smoke_steps > 0 else []

    param_groups = [
        {"params": llm_params, "lr": args.lr_llm, "weight_decay": args.weight_decay, "name": "llm"},
        {"params": vit_params + aligner_params, "lr": args.lr_vis, "weight_decay": args.weight_decay, "name": "vis"},
    ]
    optimizer = torch.optim.AdamW(param_groups, betas=(0.9, 0.95))

    steps_per_epoch = max(1, math.ceil(len(train_items) / args.grad_accum))
    total_opt_steps = args.smoke_steps if args.smoke_steps > 0 else steps_per_epoch * args.epochs
    warmup_steps = max(1, int(round(total_opt_steps * args.warmup_ratio)))

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        progress = min(1.0, float(step - warmup_steps) / float(max(1, total_opt_steps - warmup_steps)))
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * progress))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    # Built-in eval_batch_size=4 vs bs=1 numerical parity check (fixes [P1-2])
    dis_check = loso_payload["dis_items"][:4]
    if len(dis_check) >= 2:
        model.eval()
        with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            imgs4 = []
            for it in dis_check:
                vg, vl, vh = render_3views(it["native_path"], it["pm832_lb_path"], it["crop_xyxy"], canvas_size=args.canvas_size)
                imgs4.extend([vg, vl, vh])
            in4 = processor(text=[prompt_text] * len(dis_check), images=imgs4, padding=True, return_tensors="pt").to(model.device)
            l4 = model(**in4, use_cache=False, logits_to_keep=1).logits[:, -1, :].float()
            z4 = (l4[:, fake_id] - l4[:, real_id]).cpu().tolist()
            z1 = []
            for it in dis_check:
                in1 = encode_single_item(processor, prompt_text, it, canvas_size=args.canvas_size).to(model.device)
                l1 = model(**in1, use_cache=False, logits_to_keep=1).logits[:, -1, :].float()
                z1.append(float((l1[0, fake_id] - l1[0, real_id]).item()))
        max_bs_diff = max(abs(a - b) for a, b in zip(z4, z1))
        print(f"[PARITY CHECK] eval bs={len(dis_check)} vs bs=1 max|dz| = {max_bs_diff:.5f}", flush=True)
        eval_bs_safe = 4 if max_bs_diff < 0.25 else 1
        if eval_bs_safe == 1:
            print("[PARITY WARN] Left-padding drift detected; falling back to eval_batch_size=1 for exact eval!", flush=True)
    else:
        eval_bs_safe = 1

    history: List[Dict[str, Any]] = []
    if args.smoke_steps == 0:
        print("[EVAL Step 0] Zero-Shot LOSO baseline...", flush=True)
        ev0 = evaluate_loso(model, processor, prompt_text, loso_payload, fake_id, real_id, args.gamma, args.canvas_size, eval_batch_size=eval_bs_safe)
        ev0["step"] = 0
        history.append(ev0)
        print(
            f"  [LOSO step=0] dis_AUC={ev0['dis_auroc']:.4f} WRONG_AUC={ev0['aligned_wrong_auroc']} "
            f"z_mean={ev0['z_mean']:+.2f} follow_RGB={ev0['follow_rgb_rate']*100:.1f}% "
            f"iso_g{args.gamma}_dACC={ev0['fusion'][f'iso_g{round(args.gamma,3)}']['delta_ACC']*100:+.2f}% "
            f"centered_dACC={ev0['fusion']['centered_g0.5']['delta_ACC']*100:+.2f}%",
            flush=True,
        )

    best_score = -1e9
    best_step = 0
    opt_step = 0
    early_stopped = False
    model.train()
    optimizer.zero_grad(set_to_none=True)
    torch.cuda.reset_peak_memory_stats()
    t_start = time.time()

    def _group_grad_norm(ps: List[torch.nn.Parameter]) -> float:
        s = 0.0
        for p in ps:
            if p.grad is not None:
                s += float(p.grad.detach().float().pow(2).sum().item())
        return math.sqrt(s)

    n_epochs_run = 1 if args.smoke_steps > 0 else args.epochs
    for ep in range(n_epochs_run):
        if early_stopped:
            break
        rng = random.Random(args.seed + ep)
        order = list(train_items)
        rng.shuffle(order)

        accum_loss = 0.0
        accum_direct = 0.0
        accum_res = 0.0
        accum_cnt = 0

        pbar = tqdm(order, desc=f"Epoch {ep+1}/{n_epochs_run}")
        for idx_in_ep, item in enumerate(pbar):
            # Exact window divisor for final residual batch (fixes [P1-2])
            if accum_cnt == 0:
                rem_in_ep = len(order) - idx_in_ep
                cur_window = min(args.grad_accum, rem_in_ep)
            inputs = encode_single_item(processor, prompt_text, item, canvas_size=args.canvas_size)
            inputs = inputs.to(model.device, non_blocking=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                out = model(**inputs, use_cache=False, logits_to_keep=1)
                last_logits = out.logits[:, -1, :].float()
            z_arb = last_logits[:, fake_id] - last_logits[:, real_id]

            y = torch.tensor([1.0 if item["gt_fake"] else 0.0], device=z_arb.device, dtype=torch.float32)
            w = float(item.get("sample_weight", 1.0))
            loss_direct = F.binary_cross_entropy_with_logits(z_arb, y)

            is_dis = bool(item.get("is_disagreement", False))
            if args.loss_mode == "joint" and is_dis:
                z_sum = torch.tensor([float(item["z_sum"])], device=z_arb.device, dtype=torch.float32)
                loss_res = F.binary_cross_entropy_with_logits(z_sum + args.gamma * z_arb, y)
                loss = w * (loss_direct + args.lambda_res * loss_res)
                accum_res += float(loss_res.detach().item())
            else:
                loss = w * loss_direct

            (loss / float(cur_window)).backward()
            accum_loss += float(loss.detach().item())
            accum_direct += float(loss_direct.detach().item())
            accum_cnt += 1

            is_step_boundary = (accum_cnt == args.grad_accum) or (idx_in_ep == len(order) - 1)
            if is_step_boundary:
                g_llm = _group_grad_norm(llm_params)
                g_vit = _group_grad_norm(vit_params)
                g_aln = _group_grad_norm(aligner_params)
                torch.nn.utils.clip_grad_norm_(
                    [p for p in model.parameters() if p.requires_grad], args.max_grad_norm
                )
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                opt_step += 1

                avg_l = accum_loss / max(1, accum_cnt)
                avg_d = accum_direct / max(1, accum_cnt)
                avg_r = accum_res / max(1, accum_cnt)
                peak_gb = torch.cuda.max_memory_allocated() / (1024 ** 3)

                if args.smoke_steps > 0 or opt_step % 10 == 0 or opt_step == 1:
                    print(
                        f"[step {opt_step:04d}/{total_opt_steps}] loss={avg_l:.4f} (dir={avg_d:.4f}, res={avg_r:.4f}) "
                        f"lr_llm={scheduler.get_last_lr()[0]:.2e} lr_vis={scheduler.get_last_lr()[1]:.2e} "
                        f"grad(llm/vit/aln)={g_llm:.3f}/{g_vit:.3f}/{g_aln:.3f} peak={peak_gb:.2f}GiB",
                        flush=True,
                    )

                accum_loss = accum_direct = accum_res = 0.0
                accum_cnt = 0

                if args.smoke_steps > 0 and opt_step >= args.smoke_steps:
                    aln_changed = sum(int((p.detach() != p0).sum().item()) for p, p0 in zip(aligner_params, aln_init_snaps))
                    aln_total = sum(p.numel() for p in aligner_params)
                    aln_pct = 100.0 * aln_changed / max(1, aln_total)
                    vit_changed = sum(int((p.detach() != p0).sum().item()) for p, p0 in zip(vit_params, vit_init_snaps))
                    vit_total = sum(p.numel() for p in vit_params)
                    vit_pct = 100.0 * vit_changed / max(1, vit_total) if vit_total else 0.0
                    print(
                        f"[SMOKE PASS] {opt_step} steps finished in {time.time()-t_start:.1f}s, "
                        f"peak_VRAM={peak_gb:.2f}GiB (budget<=21.5GiB), "
                        f"grad_nonzero: llm={g_llm>0}, vit={g_vit>0}, aln={g_aln>0}, "
                        f"aligner_updated={aln_changed}/{aln_total} ({aln_pct:.2f}%), "
                        f"vit_updated={vit_changed}/{vit_total} ({vit_pct:.2f}%)",
                        flush=True,
                    )
                    assert aln_pct > 90.0, f"Aligner weights appear frozen ({aln_pct:.2f}% updated)!"
                    return

                need_eval = (opt_step % args.eval_steps == 0) or (idx_in_ep == len(order) - 1)
                if need_eval:
                    ckpt_dir = out_dir / f"checkpoint-{opt_step}"
                    model.save_pretrained(str(ckpt_dir))
                    ev = evaluate_loso(
                        model, processor, prompt_text, loso_payload, fake_id, real_id, args.gamma, args.canvas_size, eval_batch_size=eval_bs_safe
                    )
                    ev["step"] = opt_step
                    ev["epoch"] = round(ep + (idx_in_ep + 1) / len(order), 3)
                    ev["train_loss"] = round(avg_l, 4)
                    history.append(ev)
                    save_json(out_dir / "loso_monitor_history.json", history)

                    iso_key = f"iso_g{round(args.gamma, 3)}"
                    iso_m = ev["fusion"][iso_key]
                    w_auc = ev["aligned_wrong_auroc"] or 0.0
                    print(
                        f"  [LOSO step={opt_step}] dis_AUC={ev['dis_auroc']:.4f} WRONG_AUC={w_auc:.4f} "
                        f"z_mean={ev['z_mean']:+.2f} z_std={ev['z_std']:.2f} "
                        f"follow_RGB={ev['follow_rgb_rate']*100:.1f}% quad={ev['quad_acc']} | "
                        f"{iso_key}: ACC={iso_m['ACC']*100:.2f}% ({iso_m['delta_ACC']*100:+.2f}%, "
                        f"flips={iso_m['net_flips']:+d} [{iso_m['w2r']}/{iso_m['r2w']}], "
                        f"dAUC={iso_m['delta_AUROC']:+.4f})",
                        flush=True,
                    )

                    # Selection score prioritizes Aligned-WRONG AUROC + isomorphic full-flow net gain
                    sel_score = w_auc + 2.0 * float(iso_m["delta_ACC"])
                    if ev["follow_rgb_rate"] <= 0.78 and sel_score > best_score:
                        best_score = sel_score
                        best_step = opt_step
                        save_json(out_dir / "best_loso_meta.json", {"best_step": best_step, "eval": ev})

                    if ev["follow_rgb_rate"] > 0.75:
                        print(f"  [WARN] follow_RGB={ev['follow_rgb_rate']*100:.1f}% > 75%!", flush=True)
                    if ev["follow_rgb_rate"] > 0.80:
                        print(f"  [EARLY STOP] follow_RGB={ev['follow_rgb_rate']*100:.1f}% > 80% collapse guard triggered!", flush=True)
                        early_stopped = True
                        break

    print(
        f"[TRAIN DONE] wall={time.time()-t_start:.1f}s opt_steps={opt_step} best_loso_step={best_step} "
        f"peak_VRAM={torch.cuda.max_memory_allocated()/(1024**3):.2f}GiB",
        flush=True,
    )


if __name__ == "__main__":
    main()

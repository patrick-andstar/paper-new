#!/usr/bin/env python3
"""Step 4C-v3 Step 2: Native PyTorch 1-step trainer for Agent-Arbiter v3 (Forensic-Align 4-View 512/832).

Implements implementation_plan.md v4.2 strictly:
  - Architecture: Qwen3-VL-4B-Instruct + Forensic-Align 4-View (512/832/832/512, 1,864 vis tokens)
    + 1-bit conflict-role prompt + zero-bias linear verification head (`verify_head.pt`, init w_fake-w_real, b=0)
    directly on inner transformer last hidden state (skips 152k vocab projection -> ~13 GiB VRAM).
  - Selective fp32-master-weight unfreezing under bf16 autocast:
      * LLM LoRA (r=16, alpha=32, lr=1.5e-5)
      * ViT top-2 blocks (22-23) LoRA (r=16, alpha=32, lr=6e-6)
      * Aligner full (merger + deepstack_merger_list via modules_to_save, lr=6e-6)
      * Zero-bias verification head (2,561 params, lr=5e-5)
  - Clean 3-term 1-pass anti-drift loss (bs=1, grad_accum=16, stratified balanced windows):
      L_i = w_i * [ BCE(z_v / tau0, y) + lambda_res * BCE(z_final, y) + 2 * lambda_bias * z_ema_det * z_v ]
    Supports:
      * `--fusion-mode bounded_decay` (V3-Primary): z_final = z_sum + g_max * exp(-kappa * |z_sum|) * tanh(z_v / T)
      * `--fusion-mode trust_route` (post-gate paper ablation): z_final = z_sum + lambda_rt * tanh(z_v / T) * |a - b|
  - Dual independent LOSO evaluation every 35 steps at exact bs=1 (`AutoSplice` + `LOSO-Trad-Human`).
    NEVER touches Classic-7, SID-500, or the 20,640 blind test images!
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
import torch.nn as nn
import torch.nn.functional as F
from tqdm import tqdm

os.environ["MAX_PIXELS"] = "1003520"

CLEAN_ROOT = Path("/root/autodl-tmp/dr_foagent_clean")
sys.path.insert(0, str(CLEAN_ROOT / "common"))
sys.path.insert(0, str(CLEAN_ROOT / "step4_arbiter"))

from metrics_and_io import compute_image_metrics, save_json, sigmoid  # noqa: E402
from render_forensic_4view import (  # noqa: E402
    V3_SYSTEM_PROMPT,
    build_v3_role_prompt,
    compute_square_crop_window,
    render_forensic_4view,
)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def build_4view_prompt_str(processor: Any, rgb_pred: bool) -> str:
    msgs = [
        {"role": "system", "content": V3_SYSTEM_PROMPT},
        {
            "role": "user",
            "content": [
                {"type": "image"},
                {"type": "image"},
                {"type": "image"},
                {"type": "image"},
                {"type": "text", "text": build_v3_role_prompt(rgb_pred)},
            ],
        },
    ]
    return processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True) + "<answer>"


def build_stratified_epoch_order(items: List[Dict[str, Any]], rng: random.Random) -> List[Dict[str, Any]]:
    """Build an epoch permutation visiting every item once while balancing (paradigm, quad) inside every 16-item window."""
    buckets: Dict[Tuple[str, str], List[Dict[str, Any]]] = {}
    for it in items:
        key = (str(it.get("paradigm", "all")), str(it["quad"]))
        buckets.setdefault(key, []).append(it)
    tagged: List[Tuple[float, Dict[str, Any]]] = []
    for k, lst in sorted(buckets.items()):
        sub = list(lst)
        rng.shuffle(sub)
        m = len(sub)
        phase = rng.random() / max(1, m)
        for i, it in enumerate(sub):
            pos = (float(i) + 0.5) / float(m) + (phase - 0.5 / float(m)) * 0.4
            tagged.append((pos, it))
    tagged.sort(key=lambda x: x[0])
    return [it for _, it in tagged]


def fuse_logit_scalar(
    z_sum: float,
    a: float,
    b: float,
    z_v: float,
    fusion_mode: str,
    g_max: float,
    kappa: float,
    t_tanh: float,
    lambda_rt: float,
) -> float:
    th = math.tanh(z_v / t_tanh)
    if fusion_mode == "trust_route":
        return z_sum + lambda_rt * th * abs(a - b)
    return z_sum + g_max * math.exp(-kappa * abs(z_sum)) * th


def forward_z_v_single(
    model: Any,
    v_head: nn.Linear,
    processor: Any,
    prompt_rp1: str,
    prompt_rp0: str,
    item: Dict[str, Any],
    global_size: int,
    local_size: int,
    jitter_rng: Optional[random.Random] = None,
) -> torch.Tensor:
    crop_xyxy = item["crop_xyxy"]
    if jitter_rng is not None and item.get("raw_box_xyxy") is not None:
        j_scale = jitter_rng.uniform(0.75, 1.25)
        exp_f = 1.7 if bool(item["rgb_pred"]) else 1.75
        crop_xyxy = compute_square_crop_window(
            item["raw_box_xyxy"],
            int(item["orig_w"]),
            int(item["orig_h"]),
            expand_factor=exp_f,
            local_size=local_size,
            scale_jitter=j_scale,
        )
    imgs = list(
        render_forensic_4view(
            item["native_path"],
            item["pm832_lb_path"],
            crop_xyxy,
            global_size=global_size,
            local_size=local_size,
        )
    )
    ptxt = prompt_rp1 if bool(item["rgb_pred"]) else prompt_rp0
    inputs = processor(text=[ptxt], images=[imgs], padding=True, return_tensors="pt").to(
        model.device, non_blocking=True
    )
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        base_inner = model.base_model.model.model
        outputs = base_inner(**inputs, use_cache=False)
        h_last = outputs.last_hidden_state[:, -1, :].float()
    return v_head(h_last).squeeze(-1)


def evaluate_loso_suite(
    suite_name: str,
    model: Any,
    v_head: nn.Linear,
    processor: Any,
    prompt_rp1: str,
    prompt_rp0: str,
    loso_payload: Dict[str, Any],
    fusion_mode: str,
    g_max: float,
    kappa: float,
    t_tanh: float,
    lambda_rt: float,
    global_size: int = 512,
    local_size: int = 832,
) -> Dict[str, Any]:
    """Exact bs=1 evaluation on a held-out LOSO suite with unified logit-scale AUROC."""
    model.eval()
    v_head.eval()
    all_rows = loso_payload["all_rows"]
    dis_items = loso_payload["dis_items"]

    z_by_idx: Dict[int, float] = {}
    with torch.inference_mode():
        for it in tqdm(dis_items, desc=f"LOSO {suite_name} (bs=1)", leave=False):
            zv = forward_z_v_single(
                model, v_head, processor, prompt_rp1, prompt_rp0, it, global_size, local_size, jitter_rng=None
            )
            z_by_idx[int(it["idx"])] = float(zv.item())

    dis_rows = [r for r in all_rows if r["is_disagreement"]]
    z_arr = np.asarray([z_by_idx[int(r["idx"])] for r in dis_rows], dtype=np.float64)
    gts_dis = [bool(r["gt_fake"]) for r in dis_rows]
    dis_m = compute_image_metrics(gts_dis, probs=[sigmoid(z) for z in z_arr.tolist()], preds=(z_arr > 0).tolist())

    rp1_gts, rp1_zs, rp0_gts, rp0_zs = [], [], [], []
    w_gts, w_zs = [], []
    quad_hits: Dict[str, List[int]] = {}
    follow_rgb_cnt = 0
    for r, z in zip(dis_rows, z_arr.tolist()):
        gt = bool(r["gt_fake"])
        rp = bool(r["rgb_pred"])
        pred_f = z > 0.0
        if pred_f == rp:
            follow_rgb_cnt += 1
        quad_hits.setdefault(r["quad"], []).append(int(pred_f == gt))
        if rp:
            rp1_gts.append(gt)
            rp1_zs.append(z)
        else:
            rp0_gts.append(gt)
            rp0_zs.append(z)
        if bool(r["aligned_pred"]) != gt:
            w_gts.append(gt)
            w_zs.append(z)

    def _safe_auc(gs: List[bool], zs: List[float]) -> Optional[float]:
        if len(set(gs)) < 2:
            return None
        return compute_image_metrics(gs, probs=[sigmoid(z) for z in zs])["AUROC"]

    # Base unified-logit metrics
    all_gts = [bool(r["gt_fake"]) for r in all_rows]
    base_probs = [sigmoid(float(r["z_sum"])) for r in all_rows]
    base_preds = [bool(r["aligned_pred"]) for r in all_rows]
    base_m = compute_image_metrics(all_gts, probs=base_probs, preds=base_preds)

    # Evaluate primary training-isomorphic preset + at most 2 neighbor presets (plan v4.2: 3 presets max)
    if fusion_mode == "trust_route":
        presets = [
            (f"rt_{lambda_rt}", g_max, kappa, lambda_rt),
            ("rt_0.65", g_max, kappa, 0.65),
            ("rt_1.0", g_max, kappa, 1.0),
        ]
    else:
        presets = [
            (f"bd_g{g_max}_k{kappa}", g_max, kappa, lambda_rt),
            ("bd_g0.8_k0.5", 0.8, 0.5, lambda_rt),
            ("bd_g1.2_k0.4", 1.2, 0.4, lambda_rt),
        ]
    seen_p = set()
    uniq_presets = []
    for p in presets:
        if p[0] not in seen_p:
            seen_p.add(p[0])
            uniq_presets.append(p)

    fusion_table: Dict[str, Any] = {}
    for pname, pg, pk, prt in uniq_presets:
        probs_f, preds_f = [], []
        w2r = r2w = rp1_w2r = rp1_r2w = rp0_w2r = rp0_r2w = 0
        for r in all_rows:
            gt = bool(r["gt_fake"])
            if not r["is_disagreement"]:
                probs_f.append(sigmoid(float(r["z_sum"])))
                preds_f.append(bool(r["aligned_pred"]))
            else:
                zf = fuse_logit_scalar(
                    float(r["z_sum"]), float(r["a"]), float(r["b"]), z_by_idx[int(r["idx"])],
                    fusion_mode, pg, pk, t_tanh, prt
                )
                pf = zf > 0.0
                probs_f.append(sigmoid(zf))
                preds_f.append(pf)
                if bool(r["aligned_pred"]) != gt and pf == gt:
                    w2r += 1
                    if r["rgb_pred"]:
                        rp1_w2r += 1
                    else:
                        rp0_w2r += 1
                elif bool(r["aligned_pred"]) == gt and pf != gt:
                    r2w += 1
                    if r["rgb_pred"]:
                        rp1_r2w += 1
                    else:
                        rp0_r2w += 1
        fm = compute_image_metrics(all_gts, probs=probs_f, preds=preds_f)
        fusion_table[pname] = {
            "ACC": fm["ACC"],
            "delta_ACC": round(fm["ACC"] - base_m["ACC"], 4),
            "AUROC": fm["AUROC"],
            "delta_AUROC": round((fm["AUROC"] or 0.0) - (base_m["AUROC"] or 0.0), 4),
            "FPR": fm["FPR"],
            "w2r": w2r,
            "r2w": r2w,
            "net_flips": w2r - r2w,
            "rp1_net": rp1_w2r - rp1_r2w,
            "rp0_net": rp0_w2r - rp0_r2w,
        }

    # Sub-dataset breakdown if multi-subsource (e.g. loso_trad_grip vs loso_trad_splice)
    sub_ds = sorted({r["dataset"] for r in all_rows})
    per_sub: Dict[str, Any] = {}
    if len(sub_ds) > 1:
        primary_key = uniq_presets[0][0]
        for ds in sub_ds:
            s_rows = [r for r in all_rows if r["dataset"] == ds]
            s_gts = [bool(r["gt_fake"]) for r in s_rows]
            sb_p = [sigmoid(float(r["z_sum"])) for r in s_rows]
            sb_pr = [bool(r["aligned_pred"]) for r in s_rows]
            sb_m = compute_image_metrics(s_gts, probs=sb_p, preds=sb_pr)
            sf_p, sf_pr = [], []
            for r in s_rows:
                if not r["is_disagreement"]:
                    sf_p.append(sigmoid(float(r["z_sum"])))
                    sf_pr.append(bool(r["aligned_pred"]))
                else:
                    zf = fuse_logit_scalar(
                        float(r["z_sum"]), float(r["a"]), float(r["b"]), z_by_idx[int(r["idx"])],
                        fusion_mode, g_max, kappa, t_tanh, lambda_rt
                    )
                    sf_p.append(sigmoid(zf))
                    sf_pr.append(zf > 0.0)
            sf_m = compute_image_metrics(s_gts, probs=sf_p, preds=sf_pr)
            s_dis = [r for r in s_rows if r["is_disagreement"]]
            per_sub[ds] = {
                "n": len(s_rows),
                "n_dis": len(s_dis),
                "base_ACC": sb_m["ACC"],
                "base_AUROC": sb_m["AUROC"],
                "arb_ACC": sf_m["ACC"],
                "arb_AUROC": sf_m["AUROC"],
                "dACC": round(sf_m["ACC"] - sb_m["ACC"], 4),
                "dAUROC": round((sf_m["AUROC"] or 0.0) - (sb_m["AUROC"] or 0.0), 4),
                "dis_AUROC": _safe_auc([bool(r["gt_fake"]) for r in s_dis], [z_by_idx[int(r["idx"])] for r in s_dis]),
            }

    model.train()
    v_head.train()
    return {
        "suite": suite_name,
        "primary_key": uniq_presets[0][0],
        "n_all": len(all_rows),
        "n_dis": len(dis_rows),
        "base_aligned": {"ACC": base_m["ACC"], "AUROC": base_m["AUROC"], "FPR": base_m["FPR"]},
        "z_mean": round(float(np.mean(z_arr)), 4),
        "z_std": round(float(np.std(z_arr)), 4),
        "dis_auroc": dis_m["AUROC"],
        "dis_acc": dis_m["ACC"],
        "rp1_auroc": _safe_auc(rp1_gts, rp1_zs),
        "rp0_auroc": _safe_auc(rp0_gts, rp0_zs),
        "aligned_wrong_n": len(w_gts),
        "aligned_wrong_auroc": _safe_auc(w_gts, w_zs),
        "follow_rgb_rate": round(follow_rgb_cnt / max(1, len(dis_rows)), 4),
        "quad_acc": {k: round(float(np.mean(v)), 4) for k, v in sorted(quad_hits.items())},
        "fusion": fusion_table,
        "per_subsource": per_sub,
    }


def save_v3_checkpoint(ckpt_dir: Path, model: Any, v_head: nn.Linear, meta: Dict[str, Any]) -> None:
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(ckpt_dir))
    torch.save(
        {"weight": v_head.weight.detach().cpu().float(), "bias": v_head.bias.detach().cpu().float()},
        ckpt_dir / "verify_head.pt",
    )
    save_json(ckpt_dir / "v3_meta.json", meta)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-path", default=str(CLEAN_ROOT / "models/Qwen3-VL-4B-Instruct"))
    ap.add_argument("--train-json", default=str(CLEAN_ROOT / "step4_arbiter/v3_pool/dataset_l2_v3/train_l2_v3.json"))
    ap.add_argument("--loso-modern-json", default=str(CLEAN_ROOT / "step4_arbiter/v3_pool/dataset_l2_v3/loso_modern_autosplice.json"))
    ap.add_argument("--loso-trad-json", default=str(CLEAN_ROOT / "step4_arbiter/v3_pool/dataset_l2_v3/loso_trad_human.json"))
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--fusion-mode", choices=["bounded_decay", "trust_route"], default="bounded_decay")
    ap.add_argument("--global-size", type=int, default=512)
    ap.add_argument("--local-size", type=int, default=832)
    ap.add_argument("--tau0", type=float, default=1.5)
    ap.add_argument("--lambda-res", type=float, default=1.0)
    ap.add_argument("--g-max", type=float, default=1.0)
    ap.add_argument("--kappa", type=float, default=0.5)
    ap.add_argument("--t-tanh", type=float, default=2.5)
    ap.add_argument("--lambda-rt", type=float, default=0.85)
    ap.add_argument("--lambda-bias", type=float, default=0.05)
    ap.add_argument("--vit-top-layers", type=int, default=2)
    ap.add_argument("--lora-rank", type=int, default=16)
    ap.add_argument("--lora-alpha", type=int, default=32)
    ap.add_argument("--lr-llm", type=float, default=1.5e-5)
    ap.add_argument("--lr-vis", type=float, default=6e-6)
    ap.add_argument("--lr-head", type=float, default=5e-5)
    ap.add_argument("--weight-decay", type=float, default=0.05)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--grad-accum", type=int, default=16)
    ap.add_argument("--warmup-ratio", type=float, default=0.05)
    ap.add_argument("--max-grad-norm", type=float, default=1.0)
    ap.add_argument("--eval-steps", type=int, default=35)
    ap.add_argument("--smoke-steps", type=int, default=0)
    ap.add_argument("--no-crop-jitter", action="store_true")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    set_seed(args.seed)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    save_json(out_dir / "train_args.json", vars(args))

    train_items: List[Dict[str, Any]] = json.loads(Path(args.train_json).read_text(encoding="utf-8"))
    loso_modern: Dict[str, Any] = json.loads(Path(args.loso_modern_json).read_text(encoding="utf-8"))
    loso_trad: Dict[str, Any] = json.loads(Path(args.loso_trad_json).read_text(encoding="utf-8"))
    print(
        f"[INIT V3] mode={args.fusion_mode} views=({args.global_size},{args.local_size}) "
        f"train={len(train_items)} | loso_modern={len(loso_modern['dis_items'])}/{len(loso_modern['all_rows'])} | "
        f"loso_trad={len(loso_trad['dis_items'])}/{len(loso_trad['all_rows'])}",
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

    fake_id = processor.tokenizer.encode("fake", add_special_tokens=False)[0]
    real_id = processor.tokenizer.encode("real", add_special_tokens=False)[0]
    prompt_rp1 = build_4view_prompt_str(processor, True)
    prompt_rp0 = build_4view_prompt_str(processor, False)

    base = AutoVLMModel.from_pretrained(
        args.model_path,
        torch_dtype=torch.bfloat16,
        attn_implementation="sdpa",
        device_map="cuda",
        trust_remote_code=True,
    )
    base.config.use_cache = False

    # Zero-bias linear verification head initialized from LM head (w_fake - w_real, b = 0)
    lm_w = base.get_output_embeddings().weight.detach().float()
    h_dim = int(lm_w.shape[1])
    v_head = nn.Linear(h_dim, 1, bias=True).to("cuda", dtype=torch.float32)
    with torch.no_grad():
        v_head.weight.copy_((lm_w[fake_id] - lm_w[real_id]).unsqueeze(0))
        v_head.bias.zero_()

    llm_regex = r"model\.language_model\.layers\.\d+\.(self_attn\.(q|k|v|o)_proj|mlp\.(gate|up|down)_proj)$"
    n_blocks = len(base.model.visual.blocks)
    top_ids = "|".join(str(i) for i in range(max(0, n_blocks - args.vit_top_layers), n_blocks))
    vit_regex = rf"model\.visual\.blocks\.({top_ids})\.(attn\.(qkv|proj)|mlp\.linear_fc[12])$"
    modules_to_save = ["merger"]
    if hasattr(base.model.visual, "deepstack_merger_list"):
        for ds_i in range(len(base.model.visual.deepstack_merger_list)):
            modules_to_save.append(f"deepstack_merger_list.{ds_i}")

    lora_cfg = LoraConfig(
        r=args.lora_rank,
        lora_alpha=args.lora_alpha,
        lora_dropout=0.05,
        bias="none",
        target_modules=f"({llm_regex})|({vit_regex})",
        modules_to_save=modules_to_save,
    )
    model = get_peft_model(base, lora_cfg)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()

    # Promote ALL trainable weights to fp32 master weights (zero bf16 ULP freeze!)
    llm_params, vit_params, aln_params = [], [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        p.data = p.data.float()
        if "merger" in name:
            aln_params.append(p)
        elif "visual.blocks" in name:
            vit_params.append(p)
        else:
            llm_params.append(p)

    head_params = list(v_head.parameters())
    all_trainable = llm_params + vit_params + aln_params + head_params
    assert all(p.dtype == torch.float32 for p in all_trainable)
    print(
        f"[PARAMS-FP32] LLM={sum(p.numel() for p in llm_params)/1e6:.2f}M, "
        f"ViT2={sum(p.numel() for p in vit_params)/1e6:.2f}M, "
        f"Aligner={sum(p.numel() for p in aln_params)/1e6:.2f}M, Head={sum(p.numel() for p in head_params)}",
        flush=True,
    )
    aln_init_snaps = [p.detach().clone() for p in aln_params] if args.smoke_steps > 0 else []
    vit_init_snaps = [p.detach().clone() for p in vit_params] if args.smoke_steps > 0 else []
    head_init_snaps = [p.detach().clone() for p in head_params] if args.smoke_steps > 0 else []

    optimizer = torch.optim.AdamW(
        [
            {"params": llm_params, "lr": args.lr_llm, "weight_decay": args.weight_decay, "name": "llm"},
            {"params": vit_params + aln_params, "lr": args.lr_vis, "weight_decay": args.weight_decay, "name": "vis"},
            {"params": head_params, "lr": args.lr_head, "weight_decay": 0.0, "name": "head"},
        ],
        betas=(0.9, 0.95),
    )

    steps_per_epoch = max(1, math.ceil(len(train_items) / args.grad_accum))
    total_opt_steps = args.smoke_steps if args.smoke_steps > 0 else steps_per_epoch * args.epochs
    warmup_steps = max(1, int(round(total_opt_steps * args.warmup_ratio)))

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        prog = min(1.0, float(step - warmup_steps) / float(max(1, total_opt_steps - warmup_steps)))
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    def _run_dual_loso(step_num: int, ep_frac: float, tr_loss: float) -> Dict[str, Any]:
        ev_m = evaluate_loso_suite(
            "AutoSplice", model, v_head, processor, prompt_rp1, prompt_rp0, loso_modern,
            args.fusion_mode, args.g_max, args.kappa, args.t_tanh, args.lambda_rt, args.global_size, args.local_size,
        )
        ev_t = evaluate_loso_suite(
            "LOSO-Trad", model, v_head, processor, prompt_rp1, prompt_rp0, loso_trad,
            args.fusion_mode, args.g_max, args.kappa, args.t_tanh, args.lambda_rt, args.global_size, args.local_size,
        )
        pk_m = ev_m["primary_key"]
        pk_t = ev_t["primary_key"]
        fm, ft = ev_m["fusion"][pk_m], ev_t["fusion"][pk_t]
        joint_dauc = 0.5 * float(fm["delta_AUROC"]) + 0.5 * float(ft["delta_AUROC"])
        joint_dacc = 0.5 * float(fm["delta_ACC"]) + 0.5 * float(ft["delta_ACC"])
        # Primary selection score: joint unified-logit dAUROC (tie-broken with dACC & rp0_AUROC)
        sel_score = joint_dauc + 0.25 * joint_dacc + 0.02 * float(ev_t["rp0_auroc"] or 0.5)
        rec = {
            "step": step_num,
            "epoch": round(ep_frac, 3),
            "train_loss": round(tr_loss, 4),
            "joint_dAUROC": round(joint_dauc, 5),
            "joint_dACC": round(joint_dacc, 5),
            "sel_score": round(sel_score, 5),
            "loso_modern": ev_m,
            "loso_trad": ev_t,
        }
        print(
            f"  [DUAL-LOSO step={step_num:03d}] "
            f"Modern(AutoSplice): dis={ev_m['dis_auroc']:.4f} rp1/0={ev_m['rp1_auroc']:.3f}/{ev_m['rp0_auroc']:.3f} "
            f"dACC={fm['delta_ACC']*100:+.2f}% dAUC={fm['delta_AUROC']:+.4f} flips={fm['net_flips']:+d}({fm['rp1_net']:+d}/{fm['rp0_net']:+d}) "
            f"z={ev_m['z_mean']:+.2f} fRGB={ev_m['follow_rgb_rate']*100:.1f}%\n"
            f"                       "
            f"Trad(LOSO-Human)  : dis={ev_t['dis_auroc']:.4f} rp1/0={ev_t['rp1_auroc']:.3f}/{ev_t['rp0_auroc']:.3f} "
            f"dACC={ft['delta_ACC']*100:+.2f}% dAUC={ft['delta_AUROC']:+.4f} flips={ft['net_flips']:+d}({ft['rp1_net']:+d}/{ft['rp0_net']:+d}) "
            f"z={ev_t['z_mean']:+.2f} fRGB={ev_t['follow_rgb_rate']*100:.1f}% | joint_dAUC={joint_dauc:+.4f}",
            flush=True,
        )
        return rec

    history: List[Dict[str, Any]] = []
    best_score = -1e9
    best_step = 0

    if args.smoke_steps == 0:
        print("[EVAL Step 0] Zero-Shot Dual LOSO baseline (zero-bias v_head)...", flush=True)
        ev0 = _run_dual_loso(0, 0.0, 0.0)
        history.append(ev0)
        save_json(out_dir / "dual_loso_history.json", history)

    opt_step = 0
    z_ema = 0.0
    model.train()
    v_head.train()
    optimizer.zero_grad(set_to_none=True)
    torch.cuda.reset_peak_memory_stats()
    t_start = time.time()

    def _gnorm(ps: List[torch.nn.Parameter]) -> float:
        s = sum(float(p.grad.detach().float().pow(2).sum().item()) for p in ps if p.grad is not None)
        return math.sqrt(s)

    n_epochs_run = 1 if args.smoke_steps > 0 else args.epochs
    for ep in range(n_epochs_run):
        rng = random.Random(args.seed + ep * 101)
        order = build_stratified_epoch_order(train_items, rng)
        jitter_rng = None if args.no_crop_jitter else random.Random(args.seed + 777 + ep * 31)

        accum_loss = accum_dir = accum_res = 0.0
        accum_z_wsum = accum_wsum = 0.0
        accum_cnt = 0

        pbar = tqdm(order, desc=f"V3 Epoch {ep+1}/{n_epochs_run}")
        for idx_in_ep, item in enumerate(pbar):
            if accum_cnt == 0:
                cur_window = min(args.grad_accum, len(order) - idx_in_ep)

            z_v = forward_z_v_single(
                model, v_head, processor, prompt_rp1, prompt_rp0, item, args.global_size, args.local_size, jitter_rng=jitter_rng
            )
            y = torch.tensor([1.0 if item["gt_fake"] else 0.0], device=z_v.device, dtype=torch.float32)
            z_sum = torch.tensor([float(item["z_sum"])], device=z_v.device, dtype=torch.float32)
            w = float(item.get("sample_weight", 1.0))

            loss_dir = F.binary_cross_entropy_with_logits(z_v / args.tau0, y)
            th = torch.tanh(z_v / args.t_tanh)
            if args.fusion_mode == "trust_route":
                ab_diff = torch.tensor([abs(float(item["a"]) - float(item["b"]))], device=z_v.device, dtype=torch.float32)
                z_fin = z_sum + args.lambda_rt * th * ab_diff
            else:
                z_fin = z_sum + args.g_max * torch.exp(-args.kappa * z_sum.abs()) * th
            loss_res = F.binary_cross_entropy_with_logits(z_fin, y)

            # 1-pass zero-extra-VRAM EMA zero-centering regularizer: d/dz [lambda_bias * z_mean^2] = 2 * lambda_bias * z_ema * z
            loss_bias = 2.0 * args.lambda_bias * float(z_ema) * z_v.squeeze(0)
            loss = w * (loss_dir + args.lambda_res * loss_res + loss_bias)
            (loss / float(cur_window)).backward()

            accum_loss += float(loss.detach().item())
            accum_dir += float(loss_dir.detach().item())
            accum_res += float(loss_res.detach().item())
            accum_z_wsum += w * float(z_v.detach().item())
            accum_wsum += w
            accum_cnt += 1

            is_step_boundary = (accum_cnt == args.grad_accum) or (idx_in_ep == len(order) - 1)
            if is_step_boundary:
                g_llm = _gnorm(llm_params)
                g_vit = _gnorm(vit_params)
                g_aln = _gnorm(aln_params)
                g_hd = _gnorm(head_params)
                torch.nn.utils.clip_grad_norm_(all_trainable, args.max_grad_norm)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                opt_step += 1

                # Update detached EMA mean of z_v across balanced windows
                z_win_mean = accum_z_wsum / max(1e-6, accum_wsum)
                z_ema = 0.9 * z_ema + 0.1 * z_win_mean

                avg_l = accum_loss / max(1, accum_cnt)
                avg_d = accum_dir / max(1, accum_cnt)
                avg_r = accum_res / max(1, accum_cnt)
                peak_gb = torch.cuda.max_memory_allocated() / (1024 ** 3)

                if args.smoke_steps > 0 or opt_step % 10 == 0 or opt_step == 1:
                    print(
                        f"[step {opt_step:04d}/{total_opt_steps}] loss={avg_l:.4f} (dir={avg_d:.4f}, res={avg_r:.4f}) "
                        f"z_win={z_win_mean:+.3f} z_ema={z_ema:+.3f} b_head={float(v_head.bias.item()):+.4f} "
                        f"grad(llm/vit/aln/hd)={g_llm:.2f}/{g_vit:.2f}/{g_aln:.2f}/{g_hd:.2f} peak={peak_gb:.2f}GiB",
                        flush=True,
                    )

                accum_loss = accum_dir = accum_res = 0.0
                accum_z_wsum = accum_wsum = 0.0
                accum_cnt = 0

                if args.smoke_steps > 0 and opt_step >= args.smoke_steps:
                    aln_chg = sum(int((p.detach() != p0).sum().item()) for p, p0 in zip(aln_params, aln_init_snaps))
                    aln_tot = sum(p.numel() for p in aln_params)
                    vit_chg = sum(int((p.detach() != p0).sum().item()) for p, p0 in zip(vit_params, vit_init_snaps))
                    vit_tot = sum(p.numel() for p in vit_params)
                    hd_chg = sum(int((p.detach() != p0).sum().item()) for p, p0 in zip(head_params, head_init_snaps))
                    hd_tot = sum(p.numel() for p in head_params)
                    print(
                        f"[V3 SMOKE PASS] {opt_step} steps in {time.time()-t_start:.1f}s | peak_VRAM={peak_gb:.2f} GiB | "
                        f"Aligner={aln_chg}/{aln_tot} ({100*aln_chg/max(1,aln_tot):.2f}%) | "
                        f"ViT2={vit_chg}/{vit_tot} ({100*vit_chg/max(1,vit_tot):.2f}%) | "
                        f"Head={hd_chg}/{hd_tot} ({100*hd_chg/max(1,hd_tot):.2f}%)",
                        flush=True,
                    )
                    assert aln_chg / max(1, aln_tot) > 0.90, "Aligner weights appear frozen!"
                    assert vit_chg / max(1, vit_tot) > 0.50, "ViT top-2 LoRA weights appear frozen!"
                    assert hd_chg == hd_tot, "v_head did not update!"
                    return

                need_eval = (opt_step % args.eval_steps == 0) or (idx_in_ep == len(order) - 1)
                if need_eval:
                    ckpt_dir = out_dir / f"checkpoint-{opt_step}"
                    save_v3_checkpoint(
                        ckpt_dir,
                        model,
                        v_head,
                        {
                            "step": opt_step,
                            "fusion_mode": args.fusion_mode,
                            "global_size": args.global_size,
                            "local_size": args.local_size,
                            "g_max": args.g_max,
                            "kappa": args.kappa,
                            "t_tanh": args.t_tanh,
                            "lambda_rt": args.lambda_rt,
                        },
                    )
                    ev = _run_dual_loso(opt_step, ep + (idx_in_ep + 1) / len(order), avg_l)
                    history.append(ev)
                    save_json(out_dir / "dual_loso_history.json", history)

                    f_ok = (
                        ev["loso_modern"]["follow_rgb_rate"] <= 0.78
                        and ev["loso_trad"]["follow_rgb_rate"] <= 0.78
                        and abs(ev["loso_modern"]["z_mean"]) <= 1.5
                        and abs(ev["loso_trad"]["z_mean"]) <= 1.5
                    )
                    if f_ok and ev["sel_score"] > best_score:
                        best_score = ev["sel_score"]
                        best_step = opt_step
                        save_json(out_dir / "best_loso_meta.json", {"best_step": best_step, "eval": ev})
                        print(f"  [NEW BEST DUAL-LOSO] step={best_step} sel_score={best_score:+.5f}", flush=True)

    # Fallback if strict guard rejected all steps: pick max sel_score among non-step-0 entries
    if best_step == 0 and len(history) > 1:
        best_ev = max(history[1:], key=lambda x: x["sel_score"])
        best_step = best_ev["step"]
        save_json(out_dir / "best_loso_meta.json", {"best_step": best_step, "eval": best_ev, "fallback_unfiltered": True})

    print(
        f"[V3 TRAIN DONE] wall={time.time()-t_start:.1f}s opt_steps={opt_step} best_loso_step={best_step} "
        f"peak_VRAM={torch.cuda.max_memory_allocated()/(1024**3):.2f}GiB",
        flush=True,
    )


if __name__ == "__main__":
    main()

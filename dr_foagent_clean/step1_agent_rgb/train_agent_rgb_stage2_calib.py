#!/usr/bin/env python3
"""Step 3A-v3.2 (Run2 - P0 Rework): Stage-2 Pure Decision-Token Midpoint-Zero Calibration.

Fixes all 3 true P0 bugs diagnosed in Milestone 1 Audit #1 (Neon + Astra):
  [M1-P0-1] Pure bf16 AdamW ULP freeze on Aligner (>92% weights frozen):
            -> ALL trainable parameters (Aligner + upper LLM LoRA) promoted to float32 master weights,
               with forward passes under `torch.amp.autocast("cuda", dtype=torch.bfloat16)`.
            -> Smoke test hard-asserts >90% of Aligner weights actually changed after 5 steps!
  [M1-P0-2] bf16 merge_and_unload() silent truncation (~27-30% delta lost):
            -> CPU float32 base merge_and_unload() -> cast bf16 save, verifying ALL 4 mergers
               (merger + deepstack_merger_list.{0,1,2}) L2 diffs > 0, plus 16-sample GPU parity check
               between live PeftModel and reloaded merged bf16 checkpoint.
  [M1-P0-3] Scale-compression shortcut (raw BCE + K=4 quadratic midpoint variance bias + 3-vs-1 tug-of-war):
            -> Temperature-safe BCE (T_bce=2.0)
            -> Zero-variance-bias lagged-EMA Soft-FPR/FNR balance term (T_bal=1.5, lambda_bal=8.0, beta=0.75)
            -> Strong shift-invariant centered rank+scale anchor (lambda_rank=0.50)
            -> Sign-balanced domain weights (casia2:0.75, imd2020:0.75, magicbrush:0.75, hd_png_inpaint:1.75)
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
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

os.environ["MAX_PIXELS"] = "1003520"

CLEAN_ROOT = Path("/root/autodl-tmp/dr_foagent_clean")
sys.path.insert(0, str(CLEAN_ROOT / "common"))

from extract_exact_z_rgb import DEFAULT_SYSTEM_PROMPT, DEFAULT_USER_PROMPT  # noqa: E402
from metrics_and_io import compute_image_metrics, save_json, sigmoid  # noqa: E402

DEFAULT_MODEL = str(CLEAN_ROOT / "step1_agent_rgb/merged_ckpts_multidomain/md_step200")
DEFAULT_POOL = str(CLEAN_ROOT / "step1_agent_rgb/stage2_calib_v3/stage2_pool_v3_final.json")


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def parse_domain_weights(spec: str, domains: List[str]) -> Dict[str, float]:
    raw: Dict[str, float] = {d: 1.0 for d in domains}
    if spec.strip():
        for part in spec.split(","):
            if ":" in part:
                k, v = part.split(":", 1)
                k = k.strip()
                if k in raw:
                    raw[k] = float(v.strip())
    tot = sum(raw.values())
    assert tot > 0.0
    return {k: v / tot for k, v in raw.items()}


def build_prompt_text(processor: Any) -> str:
    msgs = [
        {"role": "system", "content": DEFAULT_SYSTEM_PROMPT},
        {
            "role": "user",
            "content": [
                {"type": "image"},
                {"type": "text", "text": DEFAULT_USER_PROMPT},
            ],
        },
    ]
    return processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True) + "<answer>"


def load_batch_inputs(processor: Any, prompt_text: str, items: List[Dict[str, Any]]) -> Dict[str, torch.Tensor]:
    images = []
    for it in items:
        with Image.open(it["img_832_path"]) as im:
            images.append(im.convert("RGB"))
    texts = [prompt_text] * len(items)
    return processor(text=texts, images=images, padding=True, return_tensors="pt")


def compute_macro_loss_v2(
    z_vec: torch.Tensor,
    items: List[Dict[str, Any]],
    domains: List[str],
    dom_weights: Dict[str, float],
    ema_e: Dict[str, float],
    t_bce: float,
    t_bal: float,
    lambda_bal: float,
    lambda_rank: float,
    alpha_rank: float,
) -> Tuple[torch.Tensor, Dict[str, float], Dict[str, float]]:
    """Compute temperature-safe BCE + lagged-EMA Soft-FPR/FNR balance + shift-invariant rank/scale anchor."""
    y_all = torch.tensor([1.0 if it["gt_fake"] else 0.0 for it in items], device=z_vec.device, dtype=torch.float32)
    z_ref_all = torch.tensor([float(it["z_md200_ref"]) for it in items], device=z_vec.device, dtype=torch.float32)

    total_bce = z_vec.new_tensor(0.0)
    total_bal = z_vec.new_tensor(0.0)
    total_rank = z_vec.new_tensor(0.0)
    cur_r_by_dom: Dict[str, float] = {}

    for d in domains:
        idxs = [i for i, it in enumerate(items) if it["dataset"] == d]
        if not idxs:
            continue
        wd = float(dom_weights[d])
        idx_t = torch.tensor(idxs, device=z_vec.device, dtype=torch.long)
        zd = z_vec.index_select(0, idx_t)
        yd = y_all.index_select(0, idx_t)
        zrd = z_ref_all.index_select(0, idx_t)

        # 1. Temperature-safe BCE (prevents raw BCE scale crushing on confident logits)
        bce_d = F.binary_cross_entropy_with_logits(zd / float(t_bce), yd)

        # 2. Lagged-EMA Soft-FPR/FNR balance (zero K-sample variance shrinkage bias!)
        au_mask = yd < 0.5
        tp_mask = yd > 0.5
        if au_mask.any() and tp_mask.any():
            r_d = torch.sigmoid(zd[au_mask] / float(t_bal)).mean() + torch.sigmoid(zd[tp_mask] / float(t_bal)).mean() - 1.0
            cur_r_by_dom[d] = float(r_d.detach().item())
            # Linear surrogate whose gradient is 2 * ema_e[d] * d(r_d)/dz (strictly lagged!)
            bal_d = 2.0 * float(ema_e[d]) * r_d
        else:
            bal_d = z_vec.new_tensor(0.0)

        # 3. Shift-invariant centered rank + scale preservation anchor
        zd_c = zd - zd.mean()
        zrd_c = zrd - zrd.mean()
        rank_d = F.mse_loss(zd_c, float(alpha_rank) * zrd_c)

        total_bce = total_bce + wd * bce_d
        total_bal = total_bal + wd * bal_d
        total_rank = total_rank + wd * rank_d

    loss = total_bce + float(lambda_bal) * total_bal + float(lambda_rank) * total_rank
    return (
        loss,
        {
            "loss": float(loss.detach().item()),
            "bce": float(total_bce.detach().item()),
            "bal": float(total_bal.detach().item()),
            "rank": float(total_rank.detach().item()),
        },
        cur_r_by_dom,
    )


def evaluate_groups(
    model: Any,
    processor: Any,
    prompt_text: str,
    groups: Dict[str, List[Dict[str, Any]]],
    fake_id: int,
    real_id: int,
    eval_bs: int = 16,
) -> Dict[str, Any]:
    model.eval()
    out_metrics: Dict[str, Any] = {}
    with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
        for name, items in groups.items():
            zs: List[float] = []
            for start in range(0, len(items), eval_bs):
                batch = items[start : start + eval_bs]
                inputs = load_batch_inputs(processor, prompt_text, batch).to(model.device, non_blocking=True)
                out = model(**inputs, use_cache=False, logits_to_keep=1)
                last = out.logits[:, -1, :].float()
                zs.extend((last[:, fake_id] - last[:, real_id]).cpu().tolist())
            gts = [bool(x["gt_fake"]) for x in items]
            m = compute_image_metrics(gts, probs=[sigmoid(z) for z in zs], preds=[z > 0.0 for z in zs])
            au_z = [z for g, z in zip(gts, zs) if not g]
            tp_z = [z for g, z in zip(gts, zs) if g]
            mu_au = float(np.mean(au_z)) if au_z else 0.0
            mu_tp = float(np.mean(tp_z)) if tp_z else 0.0
            out_metrics[name] = {
                "n": len(items),
                "ACC": m["ACC"],
                "FPR": m["FPR"],
                "FNR": m["FNR"],
                "AUROC": m["AUROC"],
                "z_au": round(mu_au, 3),
                "z_tp": round(mu_tp, 3),
                "z_mid": round(0.5 * (mu_au + mu_tp), 3),
                "z_sep": round(mu_tp - mu_au, 3),
            }
    model.train()
    return out_metrics


def export_merged_checkpoint(
    base_model_path: str,
    adapter_dir: str,
    out_dir: str,
    verify_pool_json: str = "",
) -> None:
    """Merge PEFT LoRA + modules_to_save in CPU float32 -> save bf16, checking ALL 4 mergers + 16-sample GPU parity."""
    from peft import PeftModel
    from transformers import AutoProcessor

    try:
        from transformers import AutoModelForImageTextToText as AutoVLMModel
    except ImportError:
        from transformers import AutoModelForVision2Seq as AutoVLMModel

    print(f"[EXPORT-FP32] Merging base={base_model_path} + adapter={adapter_dir} -> {out_dir}", flush=True)
    processor = AutoProcessor.from_pretrained(base_model_path, trust_remote_code=True)
    if hasattr(processor, "image_processor"):
        processor.image_processor.max_pixels = 1003520
    processor.tokenizer.padding_side = "left"
    if processor.tokenizer.pad_token_id is None:
        processor.tokenizer.pad_token = processor.tokenizer.eos_token

    # Merge strictly in float32 on CPU to prevent bf16 ULP truncation during LoRA addition ([M1-P0-2])
    base_fp32 = AutoVLMModel.from_pretrained(
        base_model_path,
        torch_dtype=torch.float32,
        attn_implementation="sdpa",
        device_map="cpu",
        trust_remote_code=True,
    )
    before_snaps: Dict[str, torch.Tensor] = {
        "merger": base_fp32.model.visual.merger.linear_fc2.weight.detach().float().clone()
    }
    if hasattr(base_fp32.model.visual, "deepstack_merger_list"):
        for i in range(len(base_fp32.model.visual.deepstack_merger_list)):
            before_snaps[f"deepstack_{i}"] = base_fp32.model.visual.deepstack_merger_list[i].linear_fc2.weight.detach().float().clone()

    peft_m = PeftModel.from_pretrained(base_fp32, adapter_dir)
    merged = peft_m.merge_and_unload()

    after_snaps: Dict[str, torch.Tensor] = {
        "merger": merged.model.visual.merger.linear_fc2.weight.detach().float()
    }
    if hasattr(merged.model.visual, "deepstack_merger_list"):
        for i in range(len(merged.model.visual.deepstack_merger_list)):
            after_snaps[f"deepstack_{i}"] = merged.model.visual.deepstack_merger_list[i].linear_fc2.weight.detach().float()

    merger_diffs = {k: round(float((after_snaps[k] - before_snaps[k]).norm().item()), 6) for k in before_snaps}
    print(f"[EXPORT-FP32] All merger L2 diffs after merge_and_unload: {merger_diffs}", flush=True)
    for k, dn in merger_diffs.items():
        assert dn > 0.0, f"Merger {k} appears unchanged after merge_and_unload!"

    out_p = Path(out_dir)
    out_p.mkdir(parents=True, exist_ok=True)
    merged = merged.to(torch.bfloat16)
    merged.save_pretrained(str(out_p), safe_serialization=True)
    processor.save_pretrained(str(out_p))
    for extra in ("generation_config.json", "chat_template.json"):
        src = Path(base_model_path) / extra
        if src.is_file() and not (out_p / extra).is_file():
            (out_p / extra).write_bytes(src.read_bytes())

    del merged, peft_m, base_fp32

    # 16-sample live PeftModel vs reloaded merged bf16 parity guard ([M1-P0-2])
    parity_info: Dict[str, Any] = {"merger_diffs": merger_diffs}
    if verify_pool_json and Path(verify_pool_json).is_file() and torch.cuda.is_available():
        pool = json.loads(Path(verify_pool_json).read_text(encoding="utf-8"))
        dev_au = [r for r in pool if r.get("role") == "dev_loso" and not r["gt_fake"]][:8]
        dev_tp = [r for r in pool if r.get("role") == "dev_loso" and r["gt_fake"]][:8]
        sample16 = dev_au + dev_tp
        if len(sample16) >= 8:
            prompt_text = build_prompt_text(processor)
            fake_id = processor.tokenizer.encode("fake", add_special_tokens=False)[0]
            real_id = processor.tokenizer.encode("real", add_special_tokens=False)[0]

            # 1) Live PEFT model (bf16 base + fp32 adapter under autocast)
            m_base = AutoVLMModel.from_pretrained(
                base_model_path, torch_dtype=torch.bfloat16, attn_implementation="sdpa", device_map="cuda", trust_remote_code=True
            )
            m_peft = PeftModel.from_pretrained(m_base, adapter_dir)
            m_peft.eval()
            z_peft = []
            with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                for st in range(0, len(sample16), 8):
                    inp = load_batch_inputs(processor, prompt_text, sample16[st : st + 8]).to("cuda")
                    last = m_peft(**inp, use_cache=False, logits_to_keep=1).logits[:, -1, :].float()
                    z_peft.extend((last[:, fake_id] - last[:, real_id]).cpu().tolist())
            del m_peft, m_base
            torch.cuda.empty_cache()

            # 2) Reloaded merged bf16 model
            m_mrg = AutoVLMModel.from_pretrained(
                str(out_p), torch_dtype=torch.bfloat16, attn_implementation="sdpa", device_map="cuda", trust_remote_code=True
            )
            m_mrg.eval()
            z_mrg = []
            with torch.inference_mode():
                for st in range(0, len(sample16), 8):
                    inp = load_batch_inputs(processor, prompt_text, sample16[st : st + 8]).to("cuda")
                    last = m_mrg(**inp, use_cache=False, logits_to_keep=1).logits[:, -1, :].float()
                    z_mrg.extend((last[:, fake_id] - last[:, real_id]).cpu().tolist())
            del m_mrg
            torch.cuda.empty_cache()

            dzs = [a - b for a, b in zip(z_mrg, z_peft)]
            max_abs = float(max(abs(x) for x in dzs))
            mean_abs = float(np.mean([abs(x) for x in dzs]))
            mean_signed = float(np.mean(dzs))
            parity_info["parity_16"] = {
                "n": len(sample16),
                "max_abs_dz": round(max_abs, 5),
                "mean_abs_dz": round(mean_abs, 5),
                "mean_signed_dz": round(mean_signed, 5),
                "pass_strict_008": bool(max_abs < 0.08 and abs(mean_signed) < 0.03),
            }
            print(f"[EXPORT PARITY 16] {json.dumps(parity_info['parity_16'])}", flush=True)

    save_json(out_p / "merge_parity_check.json", parity_info)
    print(f"[EXPORT DONE] Standalone merged checkpoint written to {out_p}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-path", default=DEFAULT_MODEL)
    ap.add_argument("--pool-json", default=DEFAULT_POOL)
    ap.add_argument("--train-domains", default="casia2,imd2020,magicbrush,hd_png_inpaint")
    ap.add_argument("--domain-weights", default="casia2:0.75,imd2020:0.75,magicbrush:0.75,hd_png_inpaint:1.75")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--val-ratio", type=float, default=0.10)
    ap.add_argument("--per-dom-k", type=int, default=6, help="K AU + K TP per domain per macro-batch")
    ap.add_argument("--micro-bs", type=int, default=2)
    ap.add_argument("--pass1-bs", type=int, default=8)
    ap.add_argument("--steps", type=int, default=80)
    ap.add_argument("--eval-steps", type=int, default=20)
    ap.add_argument("--warmup-steps", type=int, default=8)
    ap.add_argument("--t-bce", type=float, default=2.0)
    ap.add_argument("--t-bal", type=float, default=1.5)
    ap.add_argument("--lambda-bal", type=float, default=8.0)
    ap.add_argument("--ema-beta", type=float, default=0.75)
    ap.add_argument("--lambda-rank", type=float, default=0.50)
    ap.add_argument("--alpha-rank", type=float, default=1.0)
    ap.add_argument("--lora-rank", type=int, default=16)
    ap.add_argument("--lora-alpha", type=int, default=32)
    ap.add_argument("--llm-top-layers", type=int, default=12)
    ap.add_argument("--lr-llm", type=float, default=3e-5)
    ap.add_argument("--lr-aligner", type=float, default=2e-5)
    ap.add_argument("--weight-decay", type=float, default=0.05)
    ap.add_argument("--max-grad-norm", type=float, default=1.0)
    ap.add_argument("--smoke-steps", type=int, default=0)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--export-adapter", default="")
    args = ap.parse_args()

    if args.export_adapter:
        export_merged_checkpoint(args.model_path, args.export_adapter, args.out_dir, verify_pool_json=args.pool_json)
        return

    set_seed(args.seed)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    save_json(out_dir / "train_args.json", vars(args))

    domains = [d.strip() for d in args.train_domains.split(",") if d.strip()]
    dom_weights = parse_domain_weights(args.domain_weights, domains)
    pool = json.loads(Path(args.pool_json).read_text(encoding="utf-8"))

    rng = random.Random(args.seed)
    train_buckets: Dict[Tuple[str, bool], List[Dict[str, Any]]] = {}
    eval_groups: Dict[str, List[Dict[str, Any]]] = {}

    for d in domains:
        for gt in (False, True):
            sub = [r for r in pool if r["dataset"] == d and bool(r["gt_fake"]) == gt]
            assert len(sub) >= 20, f"Domain {d} gt={gt} has too few samples: {len(sub)}"
            rng.shuffle(sub)
            n_val = max(10, int(round(len(sub) * args.val_ratio)))
            eval_groups.setdefault(f"val_{d}", []).extend(sub[:n_val])
            train_buckets[(d, gt)] = sub[n_val:]

    dev_loso = [r for r in pool if r["role"] == "dev_loso"]
    if dev_loso:
        eval_groups["dev_autosplice_loso"] = dev_loso

    # Exact step-0 initialization of lagged EMA Soft-FPR/FNR residual from frozen md_step200 z_ref on train split
    ema_e: Dict[str, float] = {}
    for d in domains:
        au_refs = [float(x["z_md200_ref"]) for x in train_buckets[(d, False)]]
        tp_refs = [float(x["z_md200_ref"]) for x in train_buckets[(d, True)]]
        r0 = float(np.mean([sigmoid(z / args.t_bal) for z in au_refs])) + float(np.mean([sigmoid(z / args.t_bal) for z in tp_refs])) - 1.0
        ema_e[d] = r0

    print(
        f"[INIT-RUN2] domains={domains} dom_weights={ {k: round(v, 4) for k, v in dom_weights.items()} } "
        f"init_ema_e={ {k: round(v, 4) for k, v in ema_e.items()} } "
        f"per_dom_k={args.per_dom_k} (macro_bs={len(domains)*2*args.per_dom_k})",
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

    n_llm_layers = len(base_model.model.language_model.layers)
    if args.llm_top_layers > 0 and args.llm_top_layers < n_llm_layers:
        layer_ids = "|".join(str(i) for i in range(n_llm_layers - args.llm_top_layers, n_llm_layers))
        llm_regex = rf"model\.language_model\.layers\.({layer_ids})\.(self_attn\.(q|k|v|o)_proj|mlp\.(gate|up|down)_proj)$"
    else:
        llm_regex = r"model\.language_model\.layers\.\d+\.(self_attn\.(q|k|v|o)_proj|mlp\.(gate|up|down)_proj)$"

    modules_to_save = ["merger"]
    if hasattr(base_model.model.visual, "deepstack_merger_list"):
        for ds_i in range(len(base_model.model.visual.deepstack_merger_list)):
            modules_to_save.append(f"deepstack_merger_list.{ds_i}")

    lora_cfg = LoraConfig(
        r=args.lora_rank,
        lora_alpha=args.lora_alpha,
        lora_dropout=0.0,
        bias="none",
        target_modules=llm_regex,
        modules_to_save=modules_to_save,
    )
    model = get_peft_model(base_model, lora_cfg)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()

    llm_params, aligner_params = [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        # [M1-P0-1] Promote ALL trainable parameters to float32 master weights to eliminate bf16 ULP freeze!
        p.data = p.data.float()
        if "merger" in name:
            aligner_params.append(p)
        else:
            llm_params.append(p)

    n_llm = sum(p.numel() for p in llm_params)
    n_aln = sum(p.numel() for p in aligner_params)
    n_tot = sum(p.numel() for p in model.parameters())
    assert all(p.dtype == torch.float32 for p in llm_params + aligner_params), "Trainable params must be fp32!"
    print(
        f"[PARAMS-FP32] n_llm_layers={n_llm_layers} trainable={(n_llm+n_aln)/1e6:.2f}M / {n_tot/1e6:.1f}M "
        f"(LLM_LoRA_fp32={n_llm/1e6:.2f}M, Aligner_Full_fp32={n_aln/1e6:.2f}M, ViT=FROZEN)",
        flush=True,
    )

    aligner_init_snaps = [p.detach().clone() for p in aligner_params] if args.smoke_steps > 0 else []

    optimizer = torch.optim.AdamW(
        [
            {"params": llm_params, "lr": args.lr_llm, "weight_decay": args.weight_decay, "name": "llm"},
            {"params": aligner_params, "lr": args.lr_aligner, "weight_decay": args.weight_decay, "name": "aligner"},
        ],
        betas=(0.9, 0.95),
    )

    total_steps = args.smoke_steps if args.smoke_steps > 0 else args.steps
    warmup_steps = min(args.warmup_steps, max(1, total_steps // 4))

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        prog = min(1.0, float(step - warmup_steps) / float(max(1, total_steps - warmup_steps)))
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    # Built-in bs=4 vs bs=1 numerical parity check
    sample4 = [
        train_buckets[(domains[0], False)][0],
        train_buckets[(domains[0], True)][0],
        train_buckets[(domains[-1], False)][0],
        train_buckets[(domains[-1], True)][0],
    ]
    model.eval()
    with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
        in4 = load_batch_inputs(processor, prompt_text, sample4).to(model.device)
        assert bool((in4["attention_mask"] == 1).all()), "Unexpected padding in fixed-832 batch!"
        l4 = model(**in4, use_cache=False, logits_to_keep=1).logits[:, -1, :].float()
        z4 = (l4[:, fake_id] - l4[:, real_id]).cpu().tolist()
        z1 = []
        for s in sample4:
            in1 = load_batch_inputs(processor, prompt_text, [s]).to(model.device)
            l1 = model(**in1, use_cache=False, logits_to_keep=1).logits[:, -1, :].float()
            z1.append(float((l1[0, fake_id] - l1[0, real_id]).item()))
    max_bs_diff = max(abs(a - b) for a, b in zip(z4, z1))
    print(f"[PARITY CHECK] bs=4 vs bs=1 max|dz| = {max_bs_diff:.5f} (zero-padding asserted)", flush=True)
    assert max_bs_diff < 0.20, f"Batch parity error too large: {max_bs_diff}"

    history: List[Dict[str, Any]] = []
    if args.smoke_steps == 0:
        ev0 = evaluate_groups(model, processor, prompt_text, eval_groups, fake_id, real_id)
        ev0["step"] = 0
        ev0["ema_e"] = {k: round(v, 4) for k, v in ema_e.items()}
        history.append(ev0)
        print("[EVAL step=0]", json.dumps(ev0, ensure_ascii=False), flush=True)

    bucket_iters: Dict[Tuple[str, bool], List[Dict[str, Any]]] = {}
    bucket_pos: Dict[Tuple[str, bool], int] = {}
    for key, arr in train_buckets.items():
        cp = list(arr)
        rng.shuffle(cp)
        bucket_iters[key] = cp
        bucket_pos[key] = 0

    def draw_k(d: str, gt: bool, k: int) -> List[Dict[str, Any]]:
        key = (d, gt)
        out = []
        while len(out) < k:
            pos = bucket_pos[key]
            arr = bucket_iters[key]
            if pos >= len(arr):
                rng.shuffle(arr)
                bucket_pos[key] = 0
                pos = 0
            take = min(k - len(out), len(arr) - pos)
            out.extend(arr[pos : pos + take])
            bucket_pos[key] = pos + take
        return out

    def _grad_norm(ps: List[torch.nn.Parameter]) -> float:
        s = 0.0
        for p in ps:
            if p.grad is not None:
                s += float(p.grad.detach().float().pow(2).sum().item())
        return math.sqrt(s)

    torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    model.train()

    for step in range(1, total_steps + 1):
        macro_items: List[Dict[str, Any]] = []
        for d in domains:
            macro_items.extend(draw_k(d, False, args.per_dom_k))
            macro_items.extend(draw_k(d, True, args.per_dom_k))

        # PASS 1 (no_grad, autocast bf16): exact macro-batch logits & exact analytical scalar dL/dz_i
        model.eval()
        z_pass1: List[float] = []
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            for st in range(0, len(macro_items), args.pass1_bs):
                mb = macro_items[st : st + args.pass1_bs]
                inputs = load_batch_inputs(processor, prompt_text, mb).to(model.device, non_blocking=True)
                out = model(**inputs, use_cache=False, logits_to_keep=1)
                last = out.logits[:, -1, :].float()
                z_pass1.extend((last[:, fake_id] - last[:, real_id]).cpu().tolist())

        z_leaf = torch.tensor(z_pass1, device="cuda", dtype=torch.float32, requires_grad=True)
        loss_val, stats, cur_r_by_dom = compute_macro_loss_v2(
            z_leaf,
            macro_items,
            domains,
            dom_weights,
            ema_e,
            args.t_bce,
            args.t_bal,
            args.lambda_bal,
            args.lambda_rank,
            args.alpha_rank,
        )
        loss_val.backward()
        grad_z = z_leaf.grad.detach().clone()

        # Strictly lagged EMA update AFTER computing gradients with historical ema_e!
        for d, r_cur in cur_r_by_dom.items():
            ema_e[d] = args.ema_beta * ema_e[d] + (1.0 - args.ema_beta) * r_cur

        # PASS 2 (train, autocast bf16): exact chain-rule micro-batch gradient accumulation into fp32 master params
        model.train()
        optimizer.zero_grad(set_to_none=True)
        max_pass_diff = 0.0
        for st in range(0, len(macro_items), args.micro_bs):
            mb = macro_items[st : st + args.micro_bs]
            gz = grad_z[st : st + len(mb)]
            inputs = load_batch_inputs(processor, prompt_text, mb).to(model.device, non_blocking=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                out = model(**inputs, use_cache=False, logits_to_keep=1)
                last = out.logits[:, -1, :].float()
                z_mb = last[:, fake_id] - last[:, real_id]
                surrogate = (z_mb * gz).sum()
            with torch.no_grad():
                p1_mb = z_leaf.detach()[st : st + len(mb)]
                max_pass_diff = max(max_pass_diff, float((z_mb.detach() - p1_mb).abs().max().item()))
            surrogate.backward()

        g_llm = _grad_norm(llm_params)
        g_aln = _grad_norm(aligner_params)
        torch.nn.utils.clip_grad_norm_(llm_params + aligner_params, args.max_grad_norm)
        optimizer.step()
        scheduler.step()
        optimizer.zero_grad(set_to_none=True)

        peak_gb = torch.cuda.max_memory_allocated() / (1024 ** 3)
        if args.smoke_steps > 0 or step % 10 == 0 or step == 1:
            ema_s = ",".join(f"{d[:3]}:{ema_e[d]:+.2f}" for d in domains)
            print(
                f"[step {step:03d}/{total_steps}] loss={stats['loss']:.4f} "
                f"(bce={stats['bce']:.4f}, bal={stats['bal']:+.4f}, rank={stats['rank']:.4f}) "
                f"ema=[{ema_s}] lr(llm/aln)={scheduler.get_last_lr()[0]:.2e}/{scheduler.get_last_lr()[1]:.2e} "
                f"grad(llm/aln)={g_llm:.2f}/{g_aln:.2f} pass_diff={max_pass_diff:.4f} peak={peak_gb:.2f}GiB",
                flush=True,
            )

        if args.smoke_steps == 0 and (step % args.eval_steps == 0 or step == total_steps):
            ckpt_dir = out_dir / f"checkpoint-{step}"
            model.save_pretrained(str(ckpt_dir))
            ev = evaluate_groups(model, processor, prompt_text, eval_groups, fake_id, real_id)
            ev["step"] = step
            ev["train_stats"] = stats
            ev["ema_e"] = {k: round(v, 4) for k, v in ema_e.items()}
            history.append(ev)
            save_json(out_dir / "dev_monitor_history.json", history)
            parts = []
            for k, v in ev.items():
                if isinstance(v, dict) and "ACC" in v:
                    parts.append(
                        f"{k}:ACC={v['ACC']*100:.1f}%/AUC={v['AUROC']:.3f}/mid={v['z_mid']:+.2f}/sep={v['z_sep']:.2f}"
                    )
            print(f"  [EVAL step={step:03d}] " + " | ".join(parts), flush=True)

    if args.smoke_steps > 0:
        changed = sum(int((p.detach() - p0).abs().gt(0).sum().item()) for p, p0 in zip(aligner_params, aligner_init_snaps))
        tot_aln = sum(p.numel() for p in aligner_params)
        frac_chg = changed / max(1, tot_aln)
        print(
            f"[SMOKE FP32 PASS] Aligner non-zero updated weights = {changed}/{tot_aln} ({frac_chg*100:.2f}% > 90% required), "
            f"peak_VRAM={torch.cuda.max_memory_allocated()/(1024**3):.2f}GiB",
            flush=True,
        )
        assert frac_chg > 0.90, f"Aligner ULP freeze still occurring: only {frac_chg*100:.2f}% updated!"

    print(
        f"[DONE] steps={total_steps} wall={time.time()-t0:.1f}s "
        f"peak_VRAM={torch.cuda.max_memory_allocated()/(1024**3):.2f}GiB -> {out_dir}",
        flush=True,
    )


if __name__ == "__main__":
    main()

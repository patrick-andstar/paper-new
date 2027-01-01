#!/usr/bin/env python3
"""Step 0 Resolution & Architecture Probe on RTX 4090D 24GB.

Empirically compares:
  - 4-View 832x832 x 4  (2,704 visual tokens)
  - 4-View 512/832/832/512 (1,864 visual tokens)
  - 4-View 512/768/768/512 (1,664 visual tokens)
  - Legacy 3-View 832x832 x 3 (2,028 visual tokens, reference)

Part A: Exact 4C-v3 trainable VRAM & speed smoke (3 full forward+backward+AdamW steps with fp32 master
        weights, LLM LoRA r=16, ViT top-2 blocks LoRA, Aligner full modules_to_save, zero-bias linear head,
        gradient_checkpointing, bf16 autocast, bs=1).
Part B: Zero-shot forensic discrimination probe on 200 stratified Classic-7 CB-CBC disagreements
        (balanced across rp=1/rp=0 and all 7 datasets, using patched boxes for CB-CBC flipped positives),
        measuring exact dis_AUROC, rp=1/rp=0 AUROC, Trad-6/CocoGlide AUROC, WRONG_AUROC, latency, and VRAM.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from tqdm import tqdm
from transformers import AutoProcessor

try:
    from transformers import AutoModelForImageTextToText as AutoVLMModel
except ImportError:
    from transformers import AutoModelForVision2Seq as AutoVLMModel

os.environ.setdefault("MAX_PIXELS", "1003520")

CLEAN_ROOT = Path("/root/autodl-tmp/dr_foagent_clean")
sys.path.insert(0, str(CLEAN_ROOT / "common"))
sys.path.insert(0, str(CLEAN_ROOT / "step2_synergy_audit"))
sys.path.insert(0, str(CLEAN_ROOT / "step4_arbiter"))

from eval_unsupervised_calibration import estimate_b_cb_cbc  # noqa: E402
from metrics_and_io import compute_image_metrics, save_json, sigmoid  # noqa: E402
from render_forensic_4view import (  # noqa: E402
    V3_SYSTEM_PROMPT,
    build_v3_role_prompt,
    compute_v3_crop_box,
    render_forensic_4view,
)
from run_arbiter_vlm import (  # noqa: E402
    ARBITER_SYSTEM_PROMPT,
    build_pure_visual_3view_prompt,
    compute_crop_and_delta_mode,
    render_3views,
)

STD_RGB_C7 = 4.1551
STD_PHYS_C7 = 2.8391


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


def build_3view_prompt_str(processor: Any) -> str:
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


def load_stratified_c7_probe_samples(
    n_target: int = 200,
    patched_boxes_path: Path | None = None,
) -> List[Dict[str, Any]]:
    c7_man = json.loads((CLEAN_ROOT / "step0_anchors/classic7_manifest.json").read_text())
    c7_rgb = {int(r["idx"]): r for r in json.loads((CLEAN_ROOT / "step1_agent_rgb/eval_runs/md_step200/classic7_merged.json").read_text())}
    c7_phys = {int(r["idx"]): r for r in json.loads((CLEAN_ROOT / "step3_phase2_cache/classic7_phys/frozen_mmfusion_v1_classic7.json").read_text())}
    patched = json.loads(patched_boxes_path.read_text()) if (patched_boxes_path and patched_boxes_path.exists()) else {}

    by_ds: Dict[str, List[Dict[str, Any]]] = {}
    for m in c7_man:
        by_ds.setdefault(m["dataset"], []).append(m)

    dis_by_ds: Dict[str, List[Dict[str, Any]]] = {}
    for ds, rows in by_ds.items():
        zr = np.asarray([float(c7_rgb[int(m["idx"])]["z_rgb_exact"]) for m in rows], dtype=np.float64)
        zp = np.asarray([float(c7_phys[int(m["idx"])]["z_mmf_v1"]) for m in rows], dtype=np.float64)
        b_hat, _ = estimate_b_cb_cbc(zr, zp, d_min=2.0, use_bayes=False)
        for m in rows:
            idx = int(m["idx"])
            rr, pr = c7_rgb[idx], c7_phys[idx]
            a = (float(rr["z_rgb_exact"]) - b_hat) / STD_RGB_C7
            b = float(pr["z_mmf_v1"]) / STD_PHYS_C7
            rp = a > 0.0
            pp = b > 0.0
            if rp == pp:
                continue
            z_sum = a + b
            aligned_pred = z_sum > 0.0
            gt = bool(m["gt_fake"])
            p_rec = patched.get(str(idx), {})
            dis_by_ds.setdefault(ds, []).append(
                {
                    "idx": idx,
                    "dataset": ds,
                    "native_path": m["native_path"],
                    "pm832_lb_path": pr["pm832_lb_path"],
                    "gt_fake": gt,
                    "rp": rp,
                    "pp": pp,
                    "z_sum": z_sum,
                    "aligned_wrong": (aligned_pred != gt),
                    "rgb_rec": rr,
                    "phys_rec": pr,
                    "patched_boxes": p_rec.get("pred_boxes") if p_rec.get("has_valid_nonfull_box") else None,
                }
            )

    # Deterministic stratified selection balancing datasets, rp=1/rp=0, and gt=1/gt=0
    rng = np.random.default_rng(42)
    selected: List[Dict[str, Any]] = []
    ds_quotas = {
        "casia1": 44,
        "cocoglide": 48,
        "korus": 32,
        "dso": 26,
        "coverage": 24,
        "columbia": 14,
        "in_the_wild": 12,
    }
    for ds, quota in ds_quotas.items():
        pool = dis_by_ds.get(ds, [])
        buckets = {}
        for item in pool:
            key = (int(item["rp"]), int(item["gt_fake"]))
            buckets.setdefault(key, []).append(item)
        for b_list in buckets.values():
            rng.shuffle(b_list)
        # Round-robin across (rp, gt) buckets
        picked = []
        keys = sorted(buckets.keys())
        pos = {k: 0 for k in keys}
        while len(picked) < min(quota, len(pool)):
            progressed = False
            for k in keys:
                if len(picked) >= min(quota, len(pool)):
                    break
                if pos[k] < len(buckets[k]):
                    picked.append(buckets[k][pos[k]])
                    pos[k] += 1
                    progressed = True
            if not progressed:
                break
        selected.extend(picked)

    return selected[:n_target]


def run_train_vram_probe(
    model_path: str,
    sample_items: List[Dict[str, Any]],
    configs: List[Tuple[str, int, int]],
) -> Dict[str, Any]:
    """Run exact 3-step fp32-master-weight training VRAM & throughput probe for each resolution."""
    from peft import LoraConfig, get_peft_model

    processor = AutoProcessor.from_pretrained(model_path, trust_remote_code=True)
    if hasattr(processor, "image_processor"):
        processor.image_processor.max_pixels = 1003520
    processor.tokenizer.padding_side = "left"
    if processor.tokenizer.pad_token_id is None:
        processor.tokenizer.pad_token = processor.tokenizer.eos_token

    fake_id = processor.tokenizer.encode("fake", add_special_tokens=False)[0]
    real_id = processor.tokenizer.encode("real", add_special_tokens=False)[0]
    p_rp1 = build_4view_prompt_str(processor, True)
    p_rp0 = build_4view_prompt_str(processor, False)

    out: Dict[str, Any] = {}
    for cfg_name, g_sz, l_sz in configs:
        print(f"\n[TRAIN-VRAM-PROBE] Testing {cfg_name} (global={g_sz}, local={l_sz})...", flush=True)
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

        try:
            base = AutoVLMModel.from_pretrained(
                model_path,
                torch_dtype=torch.bfloat16,
                attn_implementation="sdpa",
                device_map="cuda",
                trust_remote_code=True,
            )
            base.config.use_cache = False
            llm_regex = r"model\.language_model\.layers\.\d+\.(self_attn\.(q|k|v|o)_proj|mlp\.(gate|up|down)_proj)$"
            n_blocks = len(base.model.visual.blocks)
            top_ids = "|".join(str(i) for i in range(max(0, n_blocks - 2), n_blocks))
            vit_regex = rf"model\.visual\.blocks\.({top_ids})\.(attn\.(qkv|proj)|mlp\.linear_fc[12])$"
            modules_to_save = ["merger"]
            if hasattr(base.model.visual, "deepstack_merger_list"):
                for ds_i in range(len(base.model.visual.deepstack_merger_list)):
                    modules_to_save.append(f"deepstack_merger_list.{ds_i}")

            lora_cfg = LoraConfig(
                r=16,
                lora_alpha=32,
                lora_dropout=0.05,
                bias="none",
                target_modules=f"({llm_regex})|({vit_regex})",
                modules_to_save=modules_to_save,
            )
            model = get_peft_model(base, lora_cfg)
            model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
            model.enable_input_require_grads()

            # Zero-bias linear verification head initialized from LM head (w_fake - w_real, b=0)
            lm_w = model.get_output_embeddings().weight.detach().float()
            h_dim = lm_w.shape[1]
            v_head = nn.Linear(h_dim, 1, bias=True).to("cuda", dtype=torch.float32)
            with torch.no_grad():
                v_head.weight.copy_((lm_w[fake_id] - lm_w[real_id]).unsqueeze(0))
                v_head.bias.zero_()

            aln_params, other_params = [], []
            for name, p in model.named_parameters():
                if not p.requires_grad:
                    continue
                p.data = p.data.float()
                if "merger" in name:
                    aln_params.append(p)
                else:
                    other_params.append(p)
            aln_init = [p.detach().clone() for p in aln_params]
            opt = torch.optim.AdamW(
                [
                    {"params": other_params, "lr": 1.5e-5},
                    {"params": aln_params, "lr": 6e-6},
                    {"params": list(v_head.parameters()), "lr": 5e-5},
                ],
                betas=(0.9, 0.95),
            )

            model.train()
            t_start = time.time()
            seq_lens = []
            for step_i in range(3):
                it = sample_items[step_i]
                with Image.open(it["native_path"]) as im:
                    ow, oh = im.size
                crop_xyxy, _ = compute_v3_crop_box(
                    it["rp"], it["rgb_rec"], it["phys_rec"], ow, oh, patched_boxes=it["patched_boxes"], local_size=l_sz
                )
                imgs = list(render_forensic_4view(it["native_path"], it["pm832_lb_path"], crop_xyxy, g_sz, l_sz))
                ptxt = p_rp1 if it["rp"] else p_rp0
                inputs = processor(text=[ptxt], images=[imgs], return_tensors="pt", padding=True).to("cuda")
                seq_lens.append(int(inputs["input_ids"].shape[1]))

                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    # Call inner transformer directly to get final hidden state without 152k vocab projection!
                    base_inner = model.base_model.model.model
                    outputs = base_inner(**inputs, use_cache=False)
                    h_last = outputs.last_hidden_state[:, -1, :].float()
                z_v = v_head(h_last).squeeze(-1)
                y = torch.tensor([1.0 if it["gt_fake"] else 0.0], device="cuda", dtype=torch.float32)
                z_sum = torch.tensor([float(it["z_sum"])], device="cuda", dtype=torch.float32)
                loss_dir = F.binary_cross_entropy_with_logits(z_v / 1.5, y)
                z_fin = z_sum + 0.6 * torch.exp(-1.0 * z_sum.abs()) * torch.tanh(z_v / 2.5)
                loss_res = F.binary_cross_entropy_with_logits(z_fin, y)
                loss = loss_dir + loss_res
                loss.backward()
                torch.nn.utils.clip_grad_norm_(other_params + aln_params + list(v_head.parameters()), 1.0)
                opt.step()

            torch.cuda.synchronize()
            elapsed = time.time() - t_start
            peak_gb = torch.cuda.max_memory_allocated() / (1024 ** 3)
            # Check Aligner fp32 update ratio
            tot_n = sum(p.numel() for p in aln_params)
            chg_n = sum(int((p.detach() != p0).sum().item()) for p, p0 in zip(aln_params, aln_init))
            aln_pct = 100.0 * chg_n / max(1, tot_n)

            out[cfg_name] = {
                "oom": False,
                "global_size": g_sz,
                "local_size": l_sz,
                "seq_len": seq_lens[0],
                "peak_vram_gib": round(peak_gb, 2),
                "sec_per_sample": round(elapsed / 3.0, 3),
                "est_212_steps_hours": round((elapsed / 3.0) * 16 * 212 / 3600.0, 2),
                "aligner_updated_pct": round(aln_pct, 2),
            }
            print(
                f"  [OK] {cfg_name}: seq_len={seq_lens[0]}, peak_VRAM={peak_gb:.2f} GiB, "
                f"sec/sample={elapsed/3.0:.3f}s, est_2ep(1700x2)={(elapsed/3.0)*3400/3600:.2f}h, "
                f"Aligner_updated={aln_pct:.2f}%",
                flush=True,
            )
            del model, base, v_head, opt, aln_init
        except torch.cuda.OutOfMemoryError as e:
            out[cfg_name] = {"oom": True, "error": str(e)}
            print(f"  [OOM] {cfg_name}: {e}", flush=True)
        gc.collect()
        torch.cuda.empty_cache()

    return out


def run_zeroshot_quality_probe(
    model_path: str,
    probe_items: List[Dict[str, Any]],
) -> Dict[str, Any]:
    """Zero-shot forensic discrimination probe on identical 200 stratified Classic-7 disagreements."""
    print(f"\n[ZEROSHOT-PROBE] Evaluating {len(probe_items)} stratified Classic-7 disagreements...", flush=True)
    gc.collect()
    torch.cuda.empty_cache()

    processor = AutoProcessor.from_pretrained(model_path, trust_remote_code=True)
    if hasattr(processor, "image_processor"):
        processor.image_processor.max_pixels = 1003520
    processor.tokenizer.padding_side = "left"
    if processor.tokenizer.pad_token_id is None:
        processor.tokenizer.pad_token = processor.tokenizer.eos_token

    fake_id = processor.tokenizer.encode("fake", add_special_tokens=False)[0]
    real_id = processor.tokenizer.encode("real", add_special_tokens=False)[0]
    p4_rp1 = build_4view_prompt_str(processor, True)
    p4_rp0 = build_4view_prompt_str(processor, False)
    p3 = build_3view_prompt_str(processor)

    model = AutoVLMModel.from_pretrained(
        model_path,
        torch_dtype=torch.bfloat16,
        attn_implementation="sdpa",
        device_map="cuda",
        trust_remote_code=True,
    )
    model.eval()

    modes = [
        ("4view_832x4", "4view", 832, 832),
        ("4view_512_832", "4view", 512, 832),
        ("4view_512_768", "4view", 512, 768),
        ("legacy_3view_832", "3view", 832, 832),
    ]

    results: Dict[str, Any] = {}
    for mname, kind, g_sz, l_sz in modes:
        torch.cuda.reset_peak_memory_stats()
        t0 = time.time()
        zs: List[float] = []
        with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            for it in tqdm(probe_items, desc=f"Probe {mname}"):
                with Image.open(it["native_path"]) as im:
                    ow, oh = im.size
                if kind == "4view":
                    crop_xyxy, _ = compute_v3_crop_box(
                        it["rp"], it["rgb_rec"], it["phys_rec"], ow, oh, patched_boxes=it["patched_boxes"], local_size=l_sz
                    )
                    imgs = list(render_forensic_4view(it["native_path"], it["pm832_lb_path"], crop_xyxy, g_sz, l_sz))
                    ptxt = p4_rp1 if it["rp"] else p4_rp0
                else:
                    crop_xyxy, _, _ = compute_crop_and_delta_mode(it["rp"], it["rgb_rec"], it["phys_rec"], ow, oh)
                    imgs = list(render_3views(it["native_path"], it["pm832_lb_path"], crop_xyxy, canvas_size=832))
                    ptxt = p3
                inputs = processor(text=[ptxt], images=[imgs], return_tensors="pt", padding=True).to("cuda")
                out = model(**inputs, use_cache=False, logits_to_keep=1)
                logits = out.logits[0, -1, :]
                z = float(logits[fake_id].float().item() - logits[real_id].float().item())
                zs.append(z)
        torch.cuda.synchronize()
        elapsed = time.time() - t0
        peak_gb = torch.cuda.max_memory_allocated() / (1024 ** 3)

        def _auc(idxs: List[int]) -> float | None:
            gts = [probe_items[i]["gt_fake"] for i in idxs]
            if len(set(gts)) < 2:
                return None
            probs = [sigmoid(zs[i]) for i in idxs]
            return compute_image_metrics(gts, probs=probs)["AUROC"]

        all_i = list(range(len(probe_items)))
        rp1_i = [i for i in all_i if probe_items[i]["rp"]]
        rp0_i = [i for i in all_i if not probe_items[i]["rp"]]
        trad_i = [i for i in all_i if probe_items[i]["dataset"] != "cocoglide"]
        coco_i = [i for i in all_i if probe_items[i]["dataset"] == "cocoglide"]
        wr_i = [i for i in all_i if probe_items[i]["aligned_wrong"]]

        row = {
            "n": len(probe_items),
            "dis_AUROC": _auc(all_i),
            "rp1_AUROC": _auc(rp1_i),
            "rp0_AUROC": _auc(rp0_i),
            "trad6_AUROC": _auc(trad_i),
            "cocoglide_AUROC": _auc(coco_i),
            "wrong_AUROC": _auc(wr_i),
            "z_mean": round(float(np.mean(zs)), 3),
            "z_std": round(float(np.std(zs)), 3),
            "sec_per_img": round(elapsed / len(probe_items), 3),
            "peak_infer_vram_gib": round(peak_gb, 2),
        }
        results[mname] = row
        print(
            f"  [{mname:18s}] dis_AUC={row['dis_AUROC']:.4f} | rp1={row['rp1_AUROC']:.4f} rp0={row['rp0_AUROC']:.4f} | "
            f"Trad6={row['trad6_AUROC']:.4f} Coco={row['cocoglide_AUROC']:.4f} WR={row['wrong_AUROC']:.4f} | "
            f"{row['sec_per_img']:.3f}s/img VRAM={row['peak_infer_vram_gib']:.2f}GiB",
            flush=True,
        )

    del model
    gc.collect()
    torch.cuda.empty_cache()
    return results


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-path", default=str(CLEAN_ROOT / "models/Qwen3-VL-4B-Instruct"))
    ap.add_argument("--patched-boxes", default=str(CLEAN_ROOT / "step4_arbiter/v3_cbcbc_patched_boxes/classic7_patched_boxes.json"))
    ap.add_argument("--probe-n", type=int, default=200)
    ap.add_argument("--out-json", default=str(CLEAN_ROOT / "step4_arbiter/v3_step0_resolution_probe.json"))
    args = ap.parse_args()

    probe_items = load_stratified_c7_probe_samples(args.probe_n, Path(args.patched_boxes))
    print(
        f"[INIT] Loaded {len(probe_items)} stratified Classic-7 disagreements "
        f"(rp1={sum(x['rp'] for x in probe_items)}, rp0={sum(not x['rp'] for x in probe_items)}, "
        f"wrong={sum(x['aligned_wrong'] for x in probe_items)})",
        flush=True,
    )

    train_configs = [
        ("4view_832x4", 832, 832),
        ("4view_512_832", 512, 832),
        ("4view_512_768", 512, 768),
    ]
    train_probe = run_train_vram_probe(args.model_path, probe_items[:5], train_configs)
    zs_probe = run_zeroshot_quality_probe(args.model_path, probe_items)

    report = {
        "probe_n": len(probe_items),
        "train_vram_probe": train_probe,
        "zeroshot_quality_probe": zs_probe,
    }
    save_json(args.out_json, report)
    print(f"\n[SAVED] {args.out_json}", flush=True)


if __name__ == "__main__":
    main()

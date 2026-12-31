#!/usr/bin/env python3
"""Early-stopping & one-sided-follow diagnostic on the held-out L2 disagreement validation set.

Scores zero-shot vanilla base + all saved LoRA checkpoints (`checkpoint-*`) on `val_l2_meta.json`
using identical HF 1-step prefill (`logits_to_keep=1`), reporting:
  - val_ACC, val_AUROC, val_FPR, val_FNR, mean(z_arb)
  - follow_rgb_rate & follow_phys_rate (anti-E018-E023 warning if > 80%)
  - per-quadrant accuracy (Q2-FP, Q2-FN, Q3-FP, Q3-FN)
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch
from PIL import Image

CLEAN_ROOT = Path("/root/autodl-tmp/dr_foagent_clean")
STEP4_ROOT = CLEAN_ROOT / "step4_arbiter"
sys.path.insert(0, str(STEP4_ROOT))
sys.path.insert(0, str(CLEAN_ROOT / "common"))

from metrics_and_io import compute_image_metrics, save_json, sigmoid  # noqa: E402
from run_arbiter_vlm import ARBITER_SYSTEM_PROMPT  # noqa: E402


def eval_one(
    base_model_path: str,
    adapter_path: str,
    val_meta: List[Dict[str, Any]],
    canvas_size: int,
    batch_size: int,
) -> Dict[str, Any]:
    max_px = 1003520 if canvas_size >= 800 else 262144
    os.environ["MAX_PIXELS"] = str(max_px)

    from transformers import AutoProcessor

    try:
        from transformers import AutoModelForImageTextToText as AutoVLMModel
    except ImportError:
        from transformers import AutoModelForVision2Seq as AutoVLMModel

    t0 = time.time()
    processor = AutoProcessor.from_pretrained(base_model_path, trust_remote_code=True)
    if hasattr(processor, "image_processor"):
        processor.image_processor.max_pixels = max_px
    processor.tokenizer.padding_side = "left"
    if processor.tokenizer.pad_token_id is None:
        processor.tokenizer.pad_token = processor.tokenizer.eos_token
    fake_id = processor.tokenizer.encode("fake", add_special_tokens=False)[0]
    real_id = processor.tokenizer.encode("real", add_special_tokens=False)[0]

    model = AutoVLMModel.from_pretrained(
        base_model_path,
        torch_dtype=torch.bfloat16,
        attn_implementation="sdpa",
        device_map="auto",
        trust_remote_code=True,
    )
    if adapter_path:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, adapter_path)
        model = model.merge_and_unload()
    model.eval()

    def _build_prompt(user_text: str) -> str:
        msgs = [
            {"role": "system", "content": ARBITER_SYSTEM_PROMPT},
            {
                "role": "user",
                "content": [
                    {"type": "image"},
                    {"type": "image"},
                    {"type": "image"},
                    {"type": "text", "text": user_text},
                ],
            },
        ]
        return processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True) + "<answer>"

    z_list: List[float] = []
    top1_ok = 0
    for s in range(0, len(val_meta), batch_size):
        batch = val_meta[s : s + batch_size]
        texts, imgs = [], []
        for it in batch:
            texts.append(_build_prompt(it["user_prompt"]))
            for vp in it["view_paths"]:
                with Image.open(vp) as im:
                    imgs.append(im.convert("RGB"))
        inputs = processor(text=texts, images=imgs, padding=True, return_tensors="pt").to(model.device)
        with torch.inference_mode():
            logits = model(**inputs, use_cache=False, logits_to_keep=1).logits[:, -1, :].float()
        for i in range(len(batch)):
            lf = float(logits[i, fake_id].item())
            lr = float(logits[i, real_id].item())
            z_list.append(lf - lr)
            tid = int(torch.argmax(logits[i]).item())
            top1_ok += int(tid in (fake_id, real_id))

    del model
    torch.cuda.empty_cache()

    zs = np.asarray(z_list, dtype=np.float64)
    preds = zs > 0.0
    gts = [bool(it["gt_fake"]) for it in val_meta]
    m = compute_image_metrics(gts, probs=[sigmoid(z) for z in zs.tolist()], preds=preds.tolist())

    follow_rgb = float(np.mean([bool(preds[i]) == bool(val_meta[i]["rgb_pred"]) for i in range(len(val_meta))]))
    follow_phys = 1.0 - follow_rgb
    by_quad: Dict[str, float] = {}
    for q in ("Q2-FP", "Q2-FN", "Q3-FP", "Q3-FN"):
        q_idxs = [i for i, it in enumerate(val_meta) if it["quadrant"] == q]
        by_quad[q] = round(float(np.mean([bool(preds[i]) == gts[i] for i in q_idxs])), 4) if q_idxs else 0.0

    # Also compute mean-centered accuracy to separate bias from visual discrimination
    zc = zs - float(np.mean(zs))
    mc = compute_image_metrics(gts, probs=[sigmoid(z) for z in zc.tolist()], preds=(zc > 0.0).tolist())

    return {
        "adapter": adapter_path or "ZERO_SHOT",
        "wall_s": round(time.time() - t0, 1),
        "n_val": len(val_meta),
        "top1_valid_rate": round(top1_ok / max(1, len(val_meta)), 4),
        "z_mean": round(float(np.mean(zs)), 4),
        "z_std": round(float(np.std(zs)), 4),
        "val_ACC": m["ACC"],
        "val_AUROC": m["AUROC"],
        "val_FPR": m["FPR"],
        "val_FNR": m["FNR"],
        "centered_ACC": mc["ACC"],
        "centered_FPR": mc["FPR"],
        "follow_rgb_rate": round(follow_rgb, 4),
        "follow_phys_rate": round(follow_phys, 4),
        "one_sided_alert": bool(max(follow_rgb, follow_phys) > 0.80),
        "by_quad": by_quad,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-path", default=str(CLEAN_ROOT / "models" / "Qwen3-VL-4B-Instruct"))
    ap.add_argument("--val-meta", required=True)
    ap.add_argument("--ckpt-root", required=True, help="Version dir containing checkpoint-* folders")
    ap.add_argument("--canvas-size", type=int, choices=[832, 512], default=832)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--out-json", required=True)
    args = ap.parse_args()

    val_meta = json.loads(Path(args.val_meta).read_text(encoding="utf-8"))
    ckpt_root = Path(args.ckpt_root)
    ckpts = sorted(
        [p for p in ckpt_root.glob("checkpoint-*") if p.is_dir()],
        key=lambda p: int(p.name.split("-")[-1]),
    )
    print(f"[L2 Val Monitor] N_val={len(val_meta)} ckpts={[p.name for p in ckpts]}", flush=True)

    rows = [eval_one(args.model_path, "", val_meta, args.canvas_size, args.batch_size)]
    for ck in ckpts:
        rows.append(eval_one(args.model_path, str(ck), val_meta, args.canvas_size, args.batch_size))

    save_json(Path(args.out_json), rows)

    print("\n| Checkpoint | val_ACC | val_AUROC | val_FPR | val_FNR | z_mean | follow_RGB | follow_Phys | Q2-FP | Q2-FN | Q3-FP | Q3-FN | Alert |")
    print("| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |")
    for r in rows:
        name = Path(r["adapter"]).name if r["adapter"] != "ZERO_SHOT" else "ZERO_SHOT"
        q = r["by_quad"]
        alert = "WARN>80%" if r["one_sided_alert"] else "OK"
        print(
            f"| {name:14s} | {r['val_ACC']*100:6.2f}% | {r['val_AUROC']:.4f} | {r['val_FPR']*100:6.2f}% | "
            f"{r['val_FNR']*100:6.2f}% | {r['z_mean']:+6.2f} | {r['follow_rgb_rate']*100:6.2f}% | "
            f"{r['follow_phys_rate']*100:6.2f}% | {q['Q2-FP']*100:5.1f}% | {q['Q2-FN']*100:5.1f}% | "
            f"{q['Q3-FP']*100:5.1f}% | {q['Q3-FN']*100:5.1f}% | {alert} |"
        )


if __name__ == "__main__":
    main()

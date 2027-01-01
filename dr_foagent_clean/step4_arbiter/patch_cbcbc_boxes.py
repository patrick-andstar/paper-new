#!/usr/bin/env python3
"""Step 0 (10-second patch): Conditional box extraction for CB-CBC flipped-positive samples.

When CB-CBC shifts z_rgb > b_hat for samples where original z_rgb <= 0, md_step200 originally predicted
<answer>real</answer> and emitted no bounding boxes, causing 4C-v2 to fall back to center70 (WR_AUC=0.2188).
This script runs a single forced-prefix HF greedy pass (`<answer>fake, `) with frozen md_step200 ONLY on
those flipped-positive disagreement samples to recover valid semantic localization boxes.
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
from extract_exact_z_rgb import DEFAULT_SYSTEM_PROMPT, DEFAULT_USER_PROMPT  # noqa: E402
from metrics_and_io import parse_forgeryvcr_response, save_json  # noqa: E402
from render_forensic_4view import pick_largest_valid_rgb_box_native  # noqa: E402


def collect_flipped_positive_targets(
    suite_name: str,
    manifest: List[Dict[str, Any]],
    rgb_map: Dict[int, Dict[str, Any]],
    phys_map: Dict[int, Dict[str, Any]],
    d_min: float = 2.0,
) -> List[Dict[str, Any]]:
    by_ds: Dict[str, List[Dict[str, Any]]] = {}
    for m in manifest:
        by_ds.setdefault(m["dataset"], []).append(m)

    targets: List[Dict[str, Any]] = []
    for ds, rows in by_ds.items():
        zr = np.asarray([float(rgb_map[int(m["idx"])]["z_rgb_exact"]) for m in rows], dtype=np.float64)
        zp = np.asarray([float(phys_map[int(m["idx"])]["z_mmf_v1"]) for m in rows], dtype=np.float64)
        b_hat, _ = estimate_b_cb_cbc(zr, zp, d_min=d_min, use_bayes=False)
        for m in rows:
            idx = int(m["idx"])
            rr = rgb_map[idx]
            pr = phys_map[idx]
            z_r = float(rr["z_rgb_exact"])
            z_p = float(pr["z_mmf_v1"])
            rp_cal = (z_r - b_hat) > 0.0
            pp = z_p > 0.0
            has_orig_box = pick_largest_valid_rgb_box_native(rr.get("pred_boxes"), 1000, 1000) is not None
            # Need conditional box ONLY if CB-CBC predicts fake, disagrees with phys, and lacks valid orig box
            if rp_cal and (rp_cal != pp) and (not has_orig_box):
                img_832 = m.get("img_832_path") or m.get("png_832_path") or m["native_path"]
                targets.append(
                    {
                        "suite": suite_name,
                        "dataset": ds,
                        "idx": idx,
                        "img_832_path": img_832,
                        "native_path": m["native_path"],
                        "z_rgb_exact": z_r,
                        "b_hat": float(b_hat),
                    }
                )
    return targets


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--model-path",
        default=str(CLEAN_ROOT / "step1_agent_rgb/merged_ckpts_multidomain/md_step200"),
    )
    ap.add_argument("--out-dir", default=str(CLEAN_ROOT / "step4_arbiter/v3_cbcbc_patched_boxes"))
    ap.add_argument("--d-min", type=float, default=2.0)
    ap.add_argument("--max-new-tokens", type=int, default=48)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    # 1. Classic-7
    c7_man = json.loads((CLEAN_ROOT / "step0_anchors/classic7_manifest.json").read_text())
    c7_rgb = {int(r["idx"]): r for r in json.loads((CLEAN_ROOT / "step1_agent_rgb/eval_runs/md_step200/classic7_merged.json").read_text())}
    c7_phys = {int(r["idx"]): r for r in json.loads((CLEAN_ROOT / "step3_phase2_cache/classic7_phys/frozen_mmfusion_v1_classic7.json").read_text())}

    # 2. SID-500 P1 & P2
    sid_dir = CLEAN_ROOT / "step3_phase2_cache/native_sidset_s500_probe"
    sid_man = json.loads((sid_dir / "native_sidset_s500_png832_manifest.json").read_text())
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

    # 3. AutoSplice LOSO
    pool_dir = CLEAN_ROOT / "step4_arbiter/l2_v2_clean_pool_v3"
    as_man = [r for r in json.loads((pool_dir / "l2_v2_pool_manifest.json").read_text()) if r["dataset"] == "autosplice"]
    as_rgb = {int(r["idx"]): r for r in json.loads((pool_dir / "rgb_cache_md200/l2v2_v3_pool_merged.json").read_text())}
    as_phys = {int(r["idx"]): r for r in json.loads((pool_dir / "phys_cache/frozen_mmfusion_v1_l2v2_v3_full.json").read_text())}

    suites = {
        "classic7": collect_flipped_positive_targets("classic7", c7_man, c7_rgb, c7_phys, d_min=args.d_min),
        "sid500_p1_hf": collect_flipped_positive_targets("sid500_p1_hf", sid_man, sid_p1_rgb, sid_phys, d_min=args.d_min),
        "sid500_p2_png": collect_flipped_positive_targets("sid500_p2_png", sid_man, sid_p2_rgb, sid_phys, d_min=args.d_min),
        "autosplice_loso": collect_flipped_positive_targets("autosplice_loso", as_man, as_rgb, as_phys, d_min=args.d_min),
    }

    # Deduplicate by (img_832_path) to run each unique image once
    unique_imgs: Dict[str, Dict[str, Any]] = {}
    for sname, items in suites.items():
        print(f"[COLLECT] {sname}: {len(items)} CB-CBC flipped-positive boxless disagreements", flush=True)
        for it in items:
            unique_imgs.setdefault(it["img_832_path"], it)

    print(f"[PATCH] Total unique images to generate forced boxes: {len(unique_imgs)}", flush=True)
    processor = AutoProcessor.from_pretrained(args.model_path, trust_remote_code=True)
    if hasattr(processor, "image_processor"):
        processor.image_processor.max_pixels = 1003520
    processor.tokenizer.padding_side = "left"
    if processor.tokenizer.pad_token_id is None:
        processor.tokenizer.pad_token = processor.tokenizer.eos_token

    forced_prefix = "<answer>fake, "
    msgs = [
        {"role": "system", "content": DEFAULT_SYSTEM_PROMPT},
        {
            "role": "user",
            "content": [{"type": "image"}, {"type": "text", "text": DEFAULT_USER_PROMPT}],
        },
    ]
    prompt_str = processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True) + forced_prefix

    model = AutoVLMModel.from_pretrained(
        args.model_path,
        torch_dtype=torch.bfloat16,
        attn_implementation="sdpa",
        device_map="cuda",
        trust_remote_code=True,
    )
    model.eval()

    box_by_path: Dict[str, Dict[str, Any]] = {}
    paths = list(unique_imgs.keys())
    t_gen = time.time()
    with torch.inference_mode():
        for p in tqdm(paths, desc="Patching CB-CBC boxes (bs=1)"):
            with Image.open(p) as im:
                rgb_im = im.convert("RGB")
                if rgb_im.size != (832, 832):
                    rgb_im = rgb_im.resize((832, 832), Image.Resampling.LANCZOS)
            inputs = processor(text=[prompt_str], images=[rgb_im], return_tensors="pt", padding=True).to("cuda")
            in_len = inputs["input_ids"].shape[1]
            out_ids = model.generate(
                **inputs,
                do_sample=False,
                max_new_tokens=args.max_new_tokens,
                pad_token_id=processor.tokenizer.pad_token_id,
                eos_token_id=processor.tokenizer.eos_token_id,
            )
            gen_txt = processor.tokenizer.decode(out_ids[0][in_len:], skip_special_tokens=False)
            # Clean trailing im_end/endoftext while keeping <|box_start|>/<|box_end|>
            if "</answer>" in gen_txt:
                gen_txt = gen_txt.split("</answer>")[0] + "</answer>"
            else:
                gen_txt = gen_txt.split("<|im_end|>")[0] + "</answer>"
            full_txt = forced_prefix + gen_txt
            parsed = parse_forgeryvcr_response(full_txt)
            valid_box = pick_largest_valid_rgb_box_native(parsed["pred_boxes"], 1000, 1000)
            box_by_path[p] = {
                "raw_output": full_txt,
                "pred_boxes": parsed["pred_boxes"],
                "has_valid_nonfull_box": valid_box is not None,
            }

    gen_sec = time.time() - t_gen
    summary: Dict[str, Any] = {
        "wall_sec": round(time.time() - t0, 2),
        "gen_sec": round(gen_sec, 2),
        "n_unique": len(paths),
        "suites": {},
    }
    for sname, items in suites.items():
        per_idx: Dict[str, Any] = {}
        n_valid = 0
        for it in items:
            res = box_by_path[it["img_832_path"]]
            if res["has_valid_nonfull_box"]:
                n_valid += 1
            per_idx[str(it["idx"])] = {
                "dataset": it["dataset"],
                "pred_boxes": res["pred_boxes"],
                "has_valid_nonfull_box": res["has_valid_nonfull_box"],
                "raw_output": res["raw_output"],
            }
        save_json(out_dir / f"{sname}_patched_boxes.json", per_idx)
        rate = n_valid / max(1, len(items))
        summary["suites"][sname] = {"n_targets": len(items), "n_valid_nonfull": n_valid, "recovery_rate": round(rate, 4)}
        print(f"[PATCH SUMMARY] {sname:16s}: recovered {n_valid}/{len(items)} ({rate*100:.2f}%) valid non-fullframe boxes", flush=True)

    save_json(out_dir / "patch_summary.json", summary)
    print(f"[DONE] Saved patched boxes to {out_dir} (gen_sec={gen_sec:.1f}s)", flush=True)


if __name__ == "__main__":
    main()

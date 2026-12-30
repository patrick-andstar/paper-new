#!/usr/bin/env python3
"""Official full multi-turn ForgeryVCR/GRPO anchor evaluation on Classic-7 (T=1.0, seed=42)."""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch
from PIL import Image, ImageFile
from tqdm import tqdm

ImageFile.LOAD_TRUNCATED_IMAGES = True
Image.MAX_IMAGE_PIXELS = None

CLEAN_ROOT = Path("/root/autodl-tmp/dr_foagent_clean")
STEP0_ROOT = CLEAN_ROOT / "step0_anchors"
CACHE_832_ROOT = STEP0_ROOT / "cache_832"
FORGERYVCR_ROOT = Path("/root/autodl-tmp/ForgeryVCR")
MODEL_PATH = str(FORGERYVCR_ROOT / "weights" / "ForgeryVCR" / "GRPO")

sys.path.insert(0, str(CLEAN_ROOT / "common"))
sys.path.insert(0, str(FORGERYVCR_ROOT / "eval"))

import config_inference as cfg  # noqa: E402
from inference import ToolMapLoader, check_answer_pair, run_batch_agent_inference  # noqa: E402
from metrics_and_io import (  # noqa: E402
    CLASSIC7,
    FORGERYVCR_TABLE1,
    NON_CASIA1_6,
    aggregate_suite,
    compute_image_metrics,
    format_metrics_table,
    parse_forgeryvcr_response,
    save_json,
)


def summarize_sample(raw_res: Dict[str, Any]) -> Dict[str, Any]:
    msgs = raw_res.get("messages", [])
    assistant_msgs = [m for m in msgs if m.get("role") == "assistant"]
    tool_msgs = [m for m in msgs if m.get("role") == "tool_response"]
    final_text = assistant_msgs[-1].get("content", "") if assistant_msgs else ""
    parsed = parse_forgeryvcr_response(final_text)
    tools_called = [m.get("tool_name", "unknown") for m in tool_msgs if m.get("tool_name")]
    tool_errors = [m.get("error") for m in tool_msgs if m.get("error")]
    return {
        "idx": raw_res["idx"],
        "dataset": raw_res["canonical_dataset"],
        "official_ds_key": raw_res["dataset"],
        "gt_fake": bool(raw_res["is_tampered"]),
        "img_832_path": raw_res["images"][0],
        "pred_fake": parsed["pred_fake"],
        "pred_boxes": parsed["pred_boxes"],
        "format_valid": parsed["format_valid"],
        "has_answer_pair": bool(check_answer_pair(final_text)),
        "num_turns": len(assistant_msgs),
        "tools_called": tools_called,
        "tool_errors": tool_errors,
        "inference_error": raw_res.get("inference_error"),
        "final_assistant_text": final_text,
        "messages": msgs,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--gpu-mem-util", type=float, default=0.85)
    ap.add_argument("--limit", type=int, default=0, help="Stratified smoke test limit across Classic-7")
    args = ap.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    eval_dataset_path = CACHE_832_ROOT / "eval_dataset.json"
    all_items: List[Dict[str, Any]] = json.loads(eval_dataset_path.read_text(encoding="utf-8"))

    # Deterministic prompt assignment exactly mirroring official inference.py
    prompt_rng = random.Random(args.seed)
    for item in all_items:
        item["_eval_user_prompt"] = prompt_rng.choice(cfg.USER_PROMPTS)

    if args.limit > 0:
        # Stratified sample across Classic-7 datasets
        by_ds: Dict[str, List[Dict[str, Any]]] = {}
        for it in all_items:
            by_ds.setdefault(it["canonical_dataset"], []).append(it)
        chosen: List[Dict[str, Any]] = []
        per_ds_k = max(2, args.limit // len(CLASSIC7))
        for ds in CLASSIC7:
            pool = by_ds.get(ds, [])
            tp = [x for x in pool if x["is_tampered"]]
            au = [x for x in pool if not x["is_tampered"]]
            take = tp[: max(1, per_ds_k // 2)] + au[: max(1, per_ds_k - max(1, per_ds_k // 2))]
            chosen.extend(take)
        all_items = chosen[: args.limit]
        print(f"[SMOKE] Selected {len(all_items)} stratified samples across Classic-7.", flush=True)

    tool_json_paths = {
        "ELA": [str(CACHE_832_ROOT / "tool_maps_ELA.json")],
        "NPP": [str(CACHE_832_ROOT / "tool_maps_NPP.json")],
        "FFT": [str(CACHE_832_ROOT / "tool_maps_FFT.json")],
    }
    tool_map_loader = ToolMapLoader(tool_json_paths)
    tools = json.loads(cfg.TOOLS_JSON_STRING)

    per_ds_dir = STEP0_ROOT / ("official_fvcr_smoke" if args.limit > 0 else "official_fvcr_per_ds")
    per_ds_dir.mkdir(parents=True, exist_ok=True)

    # Group items by canonical dataset for resumable per-dataset execution
    grouped: Dict[str, List[Dict[str, Any]]] = {}
    for it in all_items:
        grouped.setdefault(it["canonical_dataset"], []).append(it)

    need_run = [
        ds for ds in CLASSIC7
        if ds in grouped and (args.limit > 0 or not (per_ds_dir / f"{ds}.json").is_file())
    ]

    engine = None
    request_config = None
    if need_run:
        from swift.llm import RequestConfig, VllmEngine
        from swift.plugin import agent_templates

        print(f"[ForgeryVCR] Loading VllmEngine ({MODEL_PATH}), gpu_mem_util={args.gpu_mem_util}...", flush=True)
        engine = VllmEngine(
            model_id_or_path=MODEL_PATH,
            tensor_parallel_size=1,
            max_model_len=8192,
            gpu_memory_utilization=args.gpu_mem_util,
            limit_mm_per_prompt={"image": 5},
            seed=args.seed,
        )
        if hasattr(engine.default_template, "agent_template"):
            engine.default_template.agent_template = agent_templates["hermes"]()
        request_config = RequestConfig(
            max_tokens=3072,
            temperature=1.0,
            stop=[],
            seed=args.seed,
        )
        print("[ForgeryVCR] Engine Ready (official protocol: T=1.0, seed=42, 4 tools).", flush=True)

    all_preds: List[Dict[str, Any]] = []
    per_ds_metrics: Dict[str, Dict[str, Any]] = {}
    tool_counter: Counter = Counter()
    total_tool_errors = 0
    total_inf_errors = 0

    for ds in CLASSIC7:
        if ds not in grouped:
            continue
        ds_file = per_ds_dir / f"{ds}.json"
        if args.limit == 0 and ds_file.is_file():
            ds_recs = json.loads(ds_file.read_text(encoding="utf-8"))
            print(f"[CACHE] official ForgeryVCR/{ds}: loaded {len(ds_recs)} samples", flush=True)
        else:
            items = grouped[ds]
            t0 = time.time()
            ds_recs = []
            for start in tqdm(range(0, len(items), args.batch_size), desc=f"FVCR {ds}"):
                batch = items[start : start + args.batch_size]
                batch_raw = run_batch_agent_inference(engine, batch, request_config, tools, tool_map_loader)
                for r in batch_raw:
                    ds_recs.append(summarize_sample(r))
            dt = time.time() - t0
            print(f"[DONE] official ForgeryVCR/{ds}: n={len(ds_recs)} wall={dt:.1f}s", flush=True)
            save_json(ds_file, ds_recs)

        for r in ds_recs:
            for t in r.get("tools_called", []):
                tool_counter[t] += 1
            total_tool_errors += len(r.get("tool_errors", []))
            if r.get("inference_error"):
                total_inf_errors += 1

        all_preds.extend(ds_recs)
        per_ds_metrics[ds] = compute_image_metrics(
            [r["gt_fake"] for r in ds_recs],
            preds=[r["pred_fake"] for r in ds_recs],
        )

    all_preds.sort(key=lambda r: r["idx"])
    fmt_rate = sum(1 for r in all_preds if r["format_valid"]) / max(1, len(all_preds))
    avg_turns = float(np.mean([r["num_turns"] for r in all_preds])) if all_preds else 0.0

    summary = {
        "protocol": {"temperature": 1.0, "seed": args.seed, "max_tokens": 3072, "max_turns": 5},
        "is_smoke": args.limit > 0,
        "total_n": len(all_preds),
        "format_valid_rate": round(fmt_rate, 4),
        "avg_turns": round(avg_turns, 3),
        "tools_called_counts": dict(tool_counter),
        "total_tool_errors": total_tool_errors,
        "total_inference_errors": total_inf_errors,
        "per_dataset": per_ds_metrics,
        "classic7_weighted": aggregate_suite(per_ds_metrics, CLASSIC7),
        "non_casia1_6": aggregate_suite(per_ds_metrics, NON_CASIA1_6),
    }

    if args.limit == 0:
        save_json(STEP0_ROOT / "official_forgeryvcr_classic7.json", all_preds)
        save_json(STEP0_ROOT / "official_forgeryvcr_summary.json", summary)
    else:
        save_json(STEP0_ROOT / "official_forgeryvcr_smoke_summary.json", summary)

    print("\n" + format_metrics_table(
        "Official ForgeryVCR/GRPO (T=1.0, seed=42 vs Paper Table 1)",
        per_ds_metrics,
        CLASSIC7,
        ref_table=FORGERYVCR_TABLE1,
    ), flush=True)
    print(
        f"\n[Diagnostics] format_valid={fmt_rate*100:.2f}%, avg_turns={avg_turns:.2f}, "
        f"tools={dict(tool_counter)}, tool_errors={total_tool_errors}, inf_errors={total_inf_errors}",
        flush=True,
    )


if __name__ == "__main__":
    main()

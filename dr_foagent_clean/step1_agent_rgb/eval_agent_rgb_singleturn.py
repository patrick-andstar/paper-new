#!/usr/bin/env python3
"""Single-turn no-tool Agent-RGB evaluator (vLLM stop=</answer> + HF exact z_rgb primary).

Reused identically for Step 1-Base (Zero-Shot GRPO) and Step 1C (LoRA merged checkpoints).
Runs vLLM and HF stages in isolated subprocesses so 24GB VRAM is 100% freed between stages.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np

os.environ.setdefault("MAX_PIXELS", "1003520")

CLEAN_ROOT = Path("/root/autodl-tmp/dr_foagent_clean")
STEP0_ROOT = CLEAN_ROOT / "step0_anchors"
STEP1_ROOT = CLEAN_ROOT / "step1_agent_rgb"
PYTHON_BIN = "/root/autodl-tmp/envs/forgeryvcr/bin/python"

sys.path.insert(0, str(CLEAN_ROOT / "common"))

from extract_exact_z_rgb import DEFAULT_SYSTEM_PROMPT, DEFAULT_USER_PROMPT, extract_exact_z_rgb  # noqa: E402
from metrics_and_io import (  # noqa: E402
    CLASSIC6_BAL,
    CLASSIC7,
    FORGERYVCR_TABLE1,
    NON_CASIA1_6,
    SENTINEL800,
    aggregate_suite,
    compute_image_metrics,
    format_metrics_table,
    parse_forgeryvcr_response,
    save_json,
)


def select_records(manifest_path: Path, limit: int, ds_order: List[str]) -> List[Dict[str, Any]]:
    recs = json.loads(manifest_path.read_text(encoding="utf-8"))
    if limit <= 0 or limit >= len(recs):
        return recs
    by_ds: Dict[str, List[Dict[str, Any]]] = {}
    for r in recs:
        by_ds.setdefault(r["dataset"], []).append(r)
    per_ds = max(2, limit // max(1, len(ds_order)))
    out: List[Dict[str, Any]] = []
    for ds in ds_order:
        pool = by_ds.get(ds, [])
        tp = [x for x in pool if x["gt_fake"]]
        au = [x for x in pool if not x["gt_fake"]]
        k_tp = max(1, per_ds // 2) if tp else 0
        k_au = per_ds - k_tp if au else 0
        if not au:
            k_tp = min(len(tp), per_ds)
        out.extend(tp[:k_tp] + au[:k_au])
    return sorted(out[:limit], key=lambda r: r["idx"])


def compute_box_union_frac(pred_boxes: List[List[float]], grid: int = 128) -> Tuple[bool, float]:
    """Compute valid-box flag and union area fraction in Qwen [0, 1000] normalized space."""
    if not pred_boxes:
        return False, 0.0
    mask = np.zeros((grid, grid), dtype=bool)
    valid_any = False
    for b in pred_boxes:
        if not isinstance(b, (list, tuple)) or len(b) != 4:
            continue
        x1, y1, x2, y2 = [float(v) for v in b]
        x1, x2 = max(0.0, min(1000.0, min(x1, x2))), max(0.0, min(1000.0, max(x1, x2)))
        y1, y2 = max(0.0, min(1000.0, min(y1, y2))), max(0.0, min(1000.0, max(y1, y2)))
        if x2 <= x1 or y2 <= y1:
            continue
        valid_any = True
        gx1 = max(0, min(grid - 1, int(np.floor(x1 / 1000.0 * grid))))
        gy1 = max(0, min(grid - 1, int(np.floor(y1 / 1000.0 * grid))))
        gx2 = max(gx1 + 1, min(grid, int(np.ceil(x2 / 1000.0 * grid))))
        gy2 = max(gy1 + 1, min(grid, int(np.ceil(y2 / 1000.0 * grid))))
        mask[gy1:gy2, gx1:gx2] = True
    if not valid_any:
        return False, 0.0
    return True, float(mask.mean())


def run_stage_vllm(
    model_path: str,
    records: List[Dict[str, Any]],
    out_path: Path,
    batch_size: int,
    gpu_mem_util: float,
) -> None:
    from swift.llm import InferRequest, RequestConfig, VllmEngine
    from tqdm import tqdm

    t0 = time.time()
    print(
        f"[stage-vllm] Loading VllmEngine: {model_path} "
        f"(n={len(records)}, MAX_PIXELS={os.environ.get('MAX_PIXELS')}, stop=['</answer>'])",
        flush=True,
    )
    engine = VllmEngine(
        model_id_or_path=model_path,
        tensor_parallel_size=1,
        max_model_len=4096,
        gpu_memory_utilization=gpu_mem_util,
        limit_mm_per_prompt={"image": 1},
        seed=42,
    )

    # Ensure stop string '</answer>' is kept in output so strict XML parser sees closing tag
    orig_prepare = engine._prepare_generation_config

    def _prepare_with_include_stop(rc: RequestConfig):
        sp = orig_prepare(rc)
        if rc.stop and "</answer>" in rc.stop and hasattr(sp, "include_stop_str_in_output"):
            sp.include_stop_str_in_output = True
        return sp

    engine._prepare_generation_config = _prepare_with_include_stop
    req_cfg = RequestConfig(max_tokens=256, temperature=0.0, stop=["</answer>"], seed=42)

    results: List[Dict[str, Any]] = []
    for start in tqdm(range(0, len(records), batch_size), desc="vLLM single-turn"):
        batch = records[start : start + batch_size]
        reqs = [
            InferRequest(
                messages=[
                    {"role": "system", "content": DEFAULT_SYSTEM_PROMPT},
                    {"role": "user", "content": f"<image>{DEFAULT_USER_PROMPT}"},
                ],
                images=[r["img_832_path"]],
            )
            for r in batch
        ]
        resps = engine.infer(reqs, req_cfg)
        for r, resp in zip(batch, resps):
            choice = resp.choices[0] if resp and resp.choices else None
            txt = (choice.message.content or "") if choice else ""
            finish_reason = getattr(choice, "finish_reason", None) if choice else None
            parsed = parse_forgeryvcr_response(txt)
            has_valid_box, box_area_frac = compute_box_union_frac(parsed["pred_boxes"])
            results.append(
                {
                    "idx": r["idx"],
                    "dataset": r["dataset"],
                    "gt_fake": bool(r["gt_fake"]),
                    "img_832_path": r["img_832_path"],
                    "raw_output": txt,
                    "finish_reason": finish_reason,
                    "vllm_pred_fake": parsed["pred_fake"],
                    "pred_boxes": parsed["pred_boxes"],
                    "has_valid_box": has_valid_box,
                    "box_area_frac": round(box_area_frac, 4),
                    "is_fullframe_box": bool(has_valid_box and box_area_frac >= 0.95),
                    "format_valid": parsed["format_valid"],
                    "tool_call_leak": parsed["tool_call_leak"],
                }
            )
    save_json(out_path, results)
    len_trunc = sum(1 for x in results if x["finish_reason"] == "length")
    print(
        f"[stage-vllm] Done {len(results)} samples in {time.time()-t0:.1f}s "
        f"(finish_length={len_trunc}) -> {out_path}",
        flush=True,
    )


def run_stage_hf(
    model_path: str,
    records: List[Dict[str, Any]],
    out_path: Path,
    batch_size: int,
) -> None:
    res = extract_exact_z_rgb(
        model_path=model_path,
        records=records,
        system_prompt=DEFAULT_SYSTEM_PROMPT,
        user_prompt=DEFAULT_USER_PROMPT,
        batch_size=batch_size,
    )
    save_json(out_path, res)


def summarize_box_stats(items: List[Dict[str, Any]]) -> Dict[str, Any]:
    pred_fakes = [x for x in items if x["pred_fake"]]
    vllm_fakes = [x for x in items if x["vllm_pred_fake"]]
    boxed = [x for x in items if x["has_valid_box"]]
    boxed_pred_fake = [x for x in pred_fakes if x["has_valid_box"]]
    boxed_vllm_fake = [x for x in vllm_fakes if x.get("vllm_has_valid_box", x["has_valid_box"])]
    fullframe_boxed = [x for x in boxed if x["is_fullframe_box"]]
    ghost_cleared = [x for x in items if x.get("ghost_box_cleared")]
    hf_fake_missing = [x for x in pred_fakes if not x["has_valid_box"]]
    return {
        "n_pred_fake": len(pred_fakes),
        "n_vllm_fake": len(vllm_fakes),
        "n_boxed": len(boxed),
        "valid_box_rate_on_pred_fake": round(len(boxed_pred_fake) / len(pred_fakes), 4) if pred_fakes else None,
        "valid_box_rate_on_vllm_fake": round(len(boxed_vllm_fake) / len(vllm_fakes), 4) if vllm_fakes else None,
        "ghost_box_cleared_count": len(ghost_cleared),
        "hf_fake_missing_box_count": len(hf_fake_missing),
        "fullframe_box_count": len(fullframe_boxed),
        "fullframe_box_rate_on_boxed": round(len(fullframe_boxed) / len(boxed), 4) if boxed else 0.0,
    }


def merge_and_summarize(
    suite_name: str,
    ds_order: List[str],
    vllm_path: Path,
    hf_path: Path,
    merged_out: Path,
    summary_out: Path,
    tag: str,
    model_path: str,
) -> Dict[str, Any]:
    vllm_recs = json.loads(vllm_path.read_text(encoding="utf-8"))
    hf_recs = json.loads(hf_path.read_text(encoding="utf-8"))
    assert len(vllm_recs) == len(hf_recs), f"Length mismatch: vllm={len(vllm_recs)} vs hf={len(hf_recs)}"

    hf_by_idx = {r["idx"]: r for r in hf_recs}
    merged: List[Dict[str, Any]] = []
    agrees = 0
    for vr in vllm_recs:
        idx = vr["idx"]
        assert idx in hf_by_idx, f"Missing idx {idx} in HF outputs"
        hr = hf_by_idx[idx]
        assert hr["dataset"] == vr["dataset"]
        hf_pred = bool(hr["z_rgb_exact"] > 0.0)
        agree = hf_pred == bool(vr["vllm_pred_fake"])
        agrees += int(agree)
        vllm_boxes = vr["pred_boxes"]
        vllm_has_valid_box = vr.get("has_valid_box")
        vllm_box_area_frac = vr.get("box_area_frac")
        if vllm_has_valid_box is None or vllm_box_area_frac is None:
            vllm_has_valid_box, vllm_box_area_frac = compute_box_union_frac(vllm_boxes)
        vllm_has_valid_box = bool(vllm_has_valid_box)
        vllm_box_area_frac = float(vllm_box_area_frac)

        # Primary judge is HF exact z_rgb > 0: clear vLLM ghost boxes when HF predicts real
        ghost_box_cleared = (not hf_pred) and vllm_has_valid_box
        if hf_pred:
            eff_boxes = vllm_boxes
            eff_has_valid_box = vllm_has_valid_box
            eff_box_area_frac = vllm_box_area_frac
            eff_is_fullframe = bool(eff_has_valid_box and eff_box_area_frac >= 0.95)
        else:
            eff_boxes = []
            eff_has_valid_box = False
            eff_box_area_frac = 0.0
            eff_is_fullframe = False

        merged.append(
            {
                "idx": idx,
                "dataset": vr["dataset"],
                "gt_fake": bool(vr["gt_fake"]),
                "img_832_path": vr["img_832_path"],
                "raw_output": vr["raw_output"],
                "finish_reason": vr.get("finish_reason"),
                "vllm_pred_fake": bool(vr["vllm_pred_fake"]),
                "hf_pred_fake": hf_pred,
                # Primary classification is locked to training-aligned HF exact z_rgb > 0
                "pred_fake": hf_pred,
                "hf_vllm_agree": agree,
                "vllm_pred_boxes": vllm_boxes,
                "vllm_has_valid_box": vllm_has_valid_box,
                "ghost_box_cleared": ghost_box_cleared,
                "hf_fake_missing_box": bool(hf_pred and not eff_has_valid_box),
                "pred_boxes": eff_boxes,
                "has_valid_box": eff_has_valid_box,
                "box_area_frac": round(eff_box_area_frac, 4),
                "is_fullframe_box": eff_is_fullframe,
                "format_valid": bool(vr["format_valid"]),
                "tool_call_leak": bool(vr["tool_call_leak"]),
                "z_rgb_exact": hr["z_rgb_exact"],
                "p_rgb_exact": hr["p_rgb_exact"],
                "logit_fake": hr["logit_fake"],
                "logit_real": hr["logit_real"],
                "top1_token": hr["top1_token"],
                "top1_is_real_or_fake": bool(hr["top1_is_real_or_fake"]),
            }
        )

    agree_rate = agrees / max(1, len(merged))
    decision_source = "hf_exact_z_rgb"

    merged.sort(key=lambda r: r["idx"])
    save_json(merged_out, merged)

    by_ds: Dict[str, List[Dict[str, Any]]] = {}
    for r in merged:
        by_ds.setdefault(r["dataset"], []).append(r)

    per_ds_primary: Dict[str, Dict[str, Any]] = {}
    per_ds_vllm: Dict[str, Dict[str, Any]] = {}
    per_ds_agree: Dict[str, float] = {}
    per_ds_box: Dict[str, Dict[str, Any]] = {}

    for ds in ds_order:
        if ds not in by_ds:
            continue
        items = by_ds[ds]
        gts = [x["gt_fake"] for x in items]
        probs = [x["p_rgb_exact"] for x in items]
        per_ds_primary[ds] = compute_image_metrics(gts, probs=probs, preds=[x["pred_fake"] for x in items])
        per_ds_vllm[ds] = compute_image_metrics(gts, probs=probs, preds=[x["vllm_pred_fake"] for x in items])
        per_ds_agree[ds] = round(sum(1 for x in items if x["hf_vllm_agree"]) / len(items), 4)
        per_ds_box[ds] = summarize_box_stats(items)

    fmt_rate = sum(1 for r in merged if r["format_valid"]) / max(1, len(merged))
    leak_rate = sum(1 for r in merged if r["tool_call_leak"]) / max(1, len(merged))
    top1_rate = sum(1 for r in merged if r["top1_is_real_or_fake"]) / max(1, len(merged))
    trunc_rate = sum(1 for r in merged if r.get("finish_reason") == "length") / max(1, len(merged))

    summary: Dict[str, Any] = {
        "tag": tag,
        "suite": suite_name,
        "model_path": model_path,
        "total_n": len(merged),
        "decision_source": decision_source,
        "hf_vllm_agree_rate": round(agree_rate, 4),
        "per_dataset_agree_rate": per_ds_agree,
        "format_valid_rate": round(fmt_rate, 4),
        "tool_call_leak_rate": round(leak_rate, 4),
        "vllm_finish_length_rate": round(trunc_rate, 4),
        "exact_z_rgb_fallback_rate": 0.0,
        "top1_is_real_or_fake_rate": round(top1_rate, 4),
        "bbox_stats_overall": summarize_box_stats(merged),
        "bbox_stats_per_dataset": per_ds_box,
        "per_dataset": per_ds_primary,
        "per_dataset_vllm": per_ds_vllm,
        "weighted": aggregate_suite(per_ds_primary, ds_order),
        "weighted_vllm": aggregate_suite(per_ds_vllm, ds_order),
    }
    if suite_name == "classic7":
        summary["non_casia1_6"] = aggregate_suite(per_ds_primary, NON_CASIA1_6)
        summary["non_casia1_6_vllm"] = aggregate_suite(per_ds_vllm, NON_CASIA1_6)
        summary["classic6_bal"] = aggregate_suite(per_ds_primary, CLASSIC6_BAL)

    save_json(summary_out, summary)
    return summary


def run_isolated_subprocess(cmd: List[str]) -> None:
    env = os.environ.copy()
    env["MAX_PIXELS"] = "1003520"
    env["PATH"] = "/root/autodl-tmp/envs/forgeryvcr/bin:/usr/local/cuda/bin:" + env.get("PATH", "")
    res = subprocess.run(cmd, env=env)
    if res.returncode != 0:
        raise RuntimeError(f"Subprocess failed (exit={res.returncode}): {' '.join(cmd)}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-path", required=True)
    ap.add_argument("--tag", required=True, help="e.g. 1base_zeroshot, lora_step100, lora_final")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--manifest", default="", help="Optional custom manifest JSON (e.g. full NIST16/SID-Set)")
    ap.add_argument("--suite-name", default="", help="Suite name for --manifest (defaults to manifest stem)")
    ap.add_argument("--out-dir", default="", help="Optional output directory override")
    ap.add_argument("--skip-sentinel", action="store_true")
    ap.add_argument("--batch-size-vllm", type=int, default=64)
    ap.add_argument("--batch-size-hf", type=int, default=32)
    ap.add_argument("--gpu-mem-util", type=float, default=0.85)
    ap.add_argument("--worker-stage", choices=["none", "vllm", "hf"], default="none")
    ap.add_argument("--worker-manifest", default="")
    ap.add_argument("--worker-out", default="")
    ap.add_argument("--worker-suite", default="classic7")
    args = ap.parse_args()

    if args.worker_stage != "none":
        mpath = Path(args.worker_manifest)
        if args.worker_suite == "classic7":
            ds_order = CLASSIC7
        elif args.worker_suite == "sentinel800":
            ds_order = SENTINEL800
        else:
            raw_m = json.loads(mpath.read_text(encoding="utf-8"))
            ds_order = list(dict.fromkeys(r["dataset"] for r in raw_m))
        recs = select_records(mpath, args.limit, ds_order)
        if args.worker_stage == "vllm":
            run_stage_vllm(args.model_path, recs, Path(args.worker_out), args.batch_size_vllm, args.gpu_mem_util)
        else:
            run_stage_hf(args.model_path, recs, Path(args.worker_out), args.batch_size_hf)
        return

    out_dir = (
        Path(args.out_dir)
        if args.out_dir
        else (STEP1_ROOT / "eval_runs" / (f"{args.tag}_smoke{args.limit}" if args.limit > 0 else args.tag))
    )
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.manifest:
        mpath = Path(args.manifest)
        sname = args.suite_name or mpath.stem
        raw_m = json.loads(mpath.read_text(encoding="utf-8"))
        ds_order = list(dict.fromkeys(r["dataset"] for r in raw_m))
        suites = [(sname, mpath, ds_order)]
    else:
        suites = [("classic7", STEP0_ROOT / "classic7_manifest.json", CLASSIC7)]
        s8_manifest = STEP0_ROOT / "sentinel800_manifest.json"
        if not args.skip_sentinel and s8_manifest.is_file():
            suites.append(("sentinel800", s8_manifest, SENTINEL800))

    for sname, mpath, ds_order in suites:
        vllm_out = out_dir / f"{sname}_vllm.json"
        hf_out = out_dir / f"{sname}_hf_exact.json"
        merged_out = out_dir / f"{sname}_merged.json"
        summary_out = out_dir / f"{sname}_summary.json"

        if not vllm_out.is_file() or args.limit > 0:
            run_isolated_subprocess(
                [
                    PYTHON_BIN,
                    str(Path(__file__).resolve()),
                    "--model-path", args.model_path,
                    "--tag", args.tag,
                    "--limit", str(args.limit),
                    "--batch-size-vllm", str(args.batch_size_vllm),
                    "--gpu-mem-util", str(args.gpu_mem_util),
                    "--worker-stage", "vllm",
                    "--worker-suite", sname,
                    "--worker-manifest", str(mpath),
                    "--worker-out", str(vllm_out),
                ]
            )
        else:
            print(f"[CACHE] Reusing {vllm_out}", flush=True)

        if not hf_out.is_file() or args.limit > 0:
            run_isolated_subprocess(
                [
                    PYTHON_BIN,
                    str(Path(__file__).resolve()),
                    "--model-path", args.model_path,
                    "--tag", args.tag,
                    "--limit", str(args.limit),
                    "--batch-size-hf", str(args.batch_size_hf),
                    "--worker-stage", "hf",
                    "--worker-suite", sname,
                    "--worker-manifest", str(mpath),
                    "--worker-out", str(hf_out),
                ]
            )
        else:
            print(f"[CACHE] Reusing {hf_out}", flush=True)

        summary = merge_and_summarize(
            sname, ds_order, vllm_out, hf_out, merged_out, summary_out, args.tag, args.model_path
        )

        ref_tbl = FORGERYVCR_TABLE1 if sname == "classic7" else None
        print(
            "\n" + format_metrics_table(
                f"Agent-RGB [{args.tag}] - {sname} (primary={summary['decision_source']})",
                summary["per_dataset"],
                ds_order,
                ref_table=ref_tbl,
            ),
            flush=True,
        )
        bs = summary["bbox_stats_overall"]
        vbr_p = f"{bs['valid_box_rate_on_pred_fake']*100:.2f}%" if bs["valid_box_rate_on_pred_fake"] is not None else "-"
        vbr_v = f"{bs['valid_box_rate_on_vllm_fake']*100:.2f}%" if bs["valid_box_rate_on_vllm_fake"] is not None else "-"
        print(
            f"[{args.tag}/{sname}] format_valid={summary['format_valid_rate']*100:.2f}%, "
            f"tool_call_leak={summary['tool_call_leak_rate']*100:.2f}%, "
            f"finish_length={summary['vllm_finish_length_rate']*100:.2f}%, "
            f"hf_vllm_agree={summary['hf_vllm_agree_rate']*100:.2f}%, "
            f"top1_real_or_fake={summary['top1_is_real_or_fake_rate']*100:.2f}%, fallback=0.00%\n"
            f"[{args.tag}/{sname} boxes] valid_box(on_hf_pred_fake, N={bs['n_pred_fake']})={vbr_p}, "
            f"valid_box(on_vllm_fake, N={bs['n_vllm_fake']})={vbr_v}, "
            f"ghost_box_cleared={bs['ghost_box_cleared_count']}, "
            f"hf_fake_missing_box={bs['hf_fake_missing_box_count']}, "
            f"fullframe_box(>=0.95)={bs['fullframe_box_count']}/{bs['n_boxed']} ({bs['fullframe_box_rate_on_boxed']*100:.2f}%)",
            flush=True,
        )
        if sname == "classic7":
            nc = summary["non_casia1_6"]
            c6 = summary["classic6_bal"]
            print(
                f"[{args.tag}/Non-CASIA1 6-bench] W_ACC={nc['W_ACC']*100:.2f}%, "
                f"Macro_ACC={nc['Macro_ACC']*100:.2f}%, W_F1={nc['W_F1']*100:.2f}%, "
                f"Macro_AUROC={nc['Macro_AUROC']:.4f} | Classic-6 Macro FPR={c6['Macro_FPR']*100:.2f}% | "
                f"HF-exact W_ACC={summary['weighted']['W_ACC']*100:.2f}% vs "
                f"vLLM W_ACC={summary['weighted_vllm']['W_ACC']*100:.2f}%",
                flush=True,
            )


if __name__ == "__main__":
    main()

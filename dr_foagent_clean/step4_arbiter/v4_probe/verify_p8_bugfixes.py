#!/usr/bin/env python3
"""Fast (~30s) verification of the 3 surgical bug fixes on locked P8 (4C-v2.6 stageB_step12):
  Bug #1: CB-CBC v2 skew-symmetry guard (d_min=2.3, pi_min_thresh=0.35) + unified logit AUROC
  Bug #2: CG-BARF tie-zone guard (min_abs_z_sum=0.03) fixing ITW micro-tie flips
  Bug #3: Deterministic bs=1 inference parity check + scoring the 32 newly exposed CB-CBC v2 disagreements
          on CocoGlide (14) and Korus (18) without retraining or touching the 20,640 blind test set.
"""

from __future__ import annotations

import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import torch
from sklearn.metrics import roc_auc_score

os.environ["MAX_PIXELS"] = "1003520"

CLEAN_ROOT = Path("/root/autodl-tmp/dr_foagent_clean")
PROBE_ROOT = CLEAN_ROOT / "step4_arbiter/v4_probe"
sys.path.insert(0, str(CLEAN_ROOT / "common"))
sys.path.insert(0, str(CLEAN_ROOT / "step2_synergy_audit"))
sys.path.insert(0, str(CLEAN_ROOT / "step4_arbiter"))
sys.path.insert(0, str(PROBE_ROOT))

from eval_routeA_end2end import build_prompt_text  # noqa: E402
from eval_unsupervised_calibration import estimate_b_cb_cbc  # noqa: E402
from metrics_and_io import save_json  # noqa: E402
from run_p8_v26_color3view_2ep import (  # noqa: E402
    compute_focused_square_crop,
    render_clean_3view_color_nogray,
    select_raw_box_eval,
)

STD_RGB_C7 = 4.1551
STD_PHYS_C7 = 2.8391


def safe_auc(y: List[int], s: List[float]) -> Optional[float]:
    if len(y) < 2 or len(set(y)) < 2:
        return None
    return float(roc_auc_score(y, s))


def eval_rows(rows: List[Dict[str, Any]], smap: Dict[str, float], sn: str, sigma_as: float,
              active: bool = True, tau_sig: float = 1.0, dmax: float = 0.65,
              temp_sig: float = 1.25, kappa: float = 0.6, beta: float = 2.0,
              min_abs_z_sum: float = 0.0) -> Dict[str, Any]:
    ds_list = sorted(set(r["dataset"] for r in rows))
    tot_c = nc1_c = nc1_n = 0
    w2r = r2w = 0
    aucs, fprs, per_ds = [], [], {}
    for ds in ds_list:
        sub = [r for r in rows if r["dataset"] == ds]
        gts, scs = [], []
        c = fp = au = 0
        for r in sub:
            a, b = float(r["a"]), float(r["b"])
            zs = a + b
            zf = zs
            if active and r["dis"]:
                k = f"{sn}:{r['idx']}_{int(r['rp'])}"
                zh = float(smap[k]) / sigma_as
                if abs(zh) >= tau_sig and abs(zs) >= min_abs_z_sum:
                    e = math.tanh(zh / temp_sig)
                    rp = a > 0.0
                    w = math.exp(-kappa * abs(zs)) if rp else (math.exp(-beta * max(0.0, b)) if zh < 0 else 1.0) * math.exp(-kappa * abs(zs))
                    zf = zs + w * dmax * e
                if (zf > 0) != (zs > 0):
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
        tot_c += c
        if ds != "casia1":
            nc1_c += c
            nc1_n += len(sub)
        ad = safe_auc(gts, scs)
        if ad is not None:
            aucs.append(ad)
        if au > 0:
            fprs.append(fp / au)
        per_ds[ds] = {"acc": round(c / len(sub), 4), "auroc": round(ad, 4) if ad is not None else None}
    return {
        "w_acc": round(tot_c / len(rows), 4),
        "nc1_acc": round(nc1_c / nc1_n, 4) if nc1_n else None,
        "macro_auroc": round(sum(aucs) / len(aucs), 4) if aucs else None,
        "macro_fpr": round(sum(fprs) / len(fprs), 4) if fprs else None,
        "net": w2r - r2w, "w2r": w2r, "r2w": r2w, "per_ds": per_ds,
    }


def main() -> None:
    t0 = time.time()
    pkg = json.loads((PROBE_ROOT / "v4_probe_manifest.json").read_text())
    p8_dir = PROBE_ROOT / "p8_v26_color3view_2ep"
    p8_rep = json.loads((p8_dir / "p8_v26_full5_scorecard.json").read_text())
    z_map = dict(p8_rep["z_map"])
    all_rows_v1 = pkg["all_rows_by_suite"]

    # Build Classic-7 rows under CB-CBC v2 (only CocoGlide & Korus change b_hat -> 0.0)
    c7_man = {int(r["idx"]): r for r in json.loads((CLEAN_ROOT / "step0_anchors/classic7_manifest.json").read_text())}
    c7_rgb = {int(r["idx"]): r for r in json.loads((CLEAN_ROOT / "step1_agent_rgb/eval_runs/md_step200/classic7_merged.json").read_text())}
    c7_phys = {int(r["idx"]): r for r in json.loads((CLEAN_ROOT / "step3_phase2_cache/classic7_phys/frozen_mmfusion_v1_classic7.json").read_text())}
    c7_pat = json.loads((CLEAN_ROOT / "step4_arbiter/v3_cbcbc_patched_boxes/classic7_patched_boxes.json").read_text())

    # Compute exact CB-CBC v2 shifts per Classic-7 dataset
    b_v2_by_ds: Dict[str, float] = {}
    for ds in sorted(set(r["dataset"] for r in c7_rgb.values())):
        sub = [r for r in c7_rgb.values() if r["dataset"] == ds]
        zr = np.asarray([float(r["z_rgb_exact"]) for r in sub], dtype=np.float64)
        zp = np.asarray([float(c7_phys[int(r["idx"])]["z_mmf_v1"]) for r in sub], dtype=np.float64)
        b_hat, info = estimate_b_cb_cbc(zr, zp, d_min=2.3, pi_min_thresh=0.35, use_bayes=False)
        b_v2_by_ds[ds] = float(b_hat)
        print(f"  [CB-CBC v2] {ds:12s}: b_hat={b_hat:+.4f} ({info['mode']})", flush=True)

    c7_rows_v2 = []
    missing_items = []
    for r in all_rows_v1["eval_classic7"]:
        idx = int(r["idx"])
        ds = r["dataset"]
        rr = c7_rgb[idx]
        pr = c7_phys[idx]
        b_hat = b_v2_by_ds[ds]
        a = (float(rr["z_rgb_exact"]) - b_hat) / STD_RGB_C7
        b = float(pr["z_mmf_v1"]) / STD_PHYS_C7
        rp = a > 0.0
        pp = b > 0.0
        dis = (rp != pp)
        nr = dict(r)
        nr["a"] = a
        nr["b"] = b
        nr["z_sum"] = a + b
        nr["rp"] = rp
        nr["pp"] = pp
        nr["dis"] = dis
        c7_rows_v2.append(nr)
        if dis:
            k = f"eval_classic7:{idx}_{int(rp)}"
            if k not in z_map:
                mrec = c7_man[idx]
                ow, oh = int(mrec["orig_w"]), int(mrec["orig_h"])
                p_rec = c7_pat.get(str(idx), {})
                p_boxes = p_rec.get("pred_boxes") if p_rec.get("has_valid_nonfull_box") else None
                raw_box, _ = select_raw_box_eval(rp, rr, pr, ow, oh, patched_boxes=p_boxes)
                crop_v26 = compute_focused_square_crop(raw_box, ow, oh)
                missing_items.append({
                    "key": k, "idx": idx, "dataset": ds, "rp": rp,
                    "native_path": mrec["native_path"],
                    "pm832_lb_path": pr["pm832_lb_path"],
                    "orig_w": ow, "orig_h": oh, "crop_v26": crop_v26,
                })

    print(f"[BUGFIX VERIFY] Newly exposed CB-CBC v2 disagreements to score (bs=1): {len(missing_items)}", flush=True)

    # Load saved P8 stageB_step12 with fp32-safe Aligner promotion & score ONLY missing_items in deterministic bs=1!
    from peft import PeftModel
    from transformers import AutoProcessor
    try:
        from transformers import AutoModelForImageTextToText as AutoVLMModel
    except ImportError:
        from transformers import AutoModelForVision2Seq as AutoVLMModel

    model_path = str(CLEAN_ROOT / "models/Qwen3-VL-4B-Instruct")
    ckpt_dir = p8_dir / "stageB_step12"
    processor = AutoProcessor.from_pretrained(model_path, trust_remote_code=True)
    if hasattr(processor, "image_processor"):
        processor.image_processor.max_pixels = 1003520
    processor.tokenizer.padding_side = "left"
    if processor.tokenizer.pad_token_id is None:
        processor.tokenizer.pad_token = processor.tokenizer.eos_token
    fake_id = processor.tokenizer.encode("fake", add_special_tokens=False)[0]
    real_id = processor.tokenizer.encode("real", add_special_tokens=False)[0]
    prompt_text = build_prompt_text(processor)

    base = AutoVLMModel.from_pretrained(
        model_path, torch_dtype=torch.bfloat16, attn_implementation="sdpa", device_map="cuda", trust_remote_code=True
    )
    base.model.visual.merger.float()
    if hasattr(base.model.visual, "deepstack_merger_list"):
        for m in base.model.visual.deepstack_merger_list:
            m.float()
    model = PeftModel.from_pretrained(base, str(ckpt_dir)).eval()

    @torch.no_grad()
    def score_one(it: Dict[str, Any]) -> float:
        imgs = render_clean_3view_color_nogray(
            it["native_path"], it["pm832_lb_path"], it["crop_v26"], it["orig_w"], it["orig_h"], 832
        )
        inp = processor(text=[prompt_text], images=[imgs], padding=True, return_tensors="pt").to("cuda", non_blocking=True)
        with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            last = model(**inp, use_cache=False, logits_to_keep=1).logits[:, -1, :].float()
        return float((last[0, fake_id] - last[0, real_id]).item())

    # 1. Score the newly exposed CB-CBC v2 disagreements with deterministic bs=1
    new_scores = {}
    for it in missing_items:
        z = score_one(it)
        z_map[it["key"]] = z
        new_scores[it["key"]] = round(z, 5)

    # 2. Determinism check: re-score first 4 items in bs=1 twice -> expect 0.000000
    det_diffs = [abs(score_one(it) - new_scores[it["key"]]) for it in missing_items[:4]]
    print(f"[BS=1 DETERMINISM CHECK] 4-sample repeat max|dz| = {max(det_diffs) if det_diffs else 0.0:.6f}", flush=True)

    sigma_as = float(np.std([float(z_map[x["key"]]) for x in pkg["dis_items"] if x["split"] == "eval_autosplice"]))
    all_rows_v2 = dict(all_rows_v1)
    all_rows_v2["eval_classic7"] = c7_rows_v2

    configs = [
        ("0_cbcbc_v1_baseline",      all_rows_v1, dict(active=False)),
        ("1_cbcbc_v2_baseline",      all_rows_v2, dict(active=False)),
        ("2_p8_v1_old_1sig",         all_rows_v1, dict(active=True, tau_sig=1.0, dmax=0.65, beta=2.0, min_abs_z_sum=0.0)),
        ("3_p8_v2_fixed_1sig_m003",  all_rows_v2, dict(active=True, tau_sig=1.0, dmax=0.65, beta=2.0, min_abs_z_sum=0.03)),
        ("4_p8_v2_fixed_1.05s_d055", all_rows_v2, dict(active=True, tau_sig=1.05, dmax=0.55, beta=1.5, min_abs_z_sum=0.03)),
    ]

    print(f"\n================ [BEFORE vs AFTER 3 SMALL BUG FIXES] (sigma_AS={sigma_as:.4f}) ================")
    print(f"{'Config':26s} | {'GRIP':>6s} | {'C7':>6s} | {'NC1':>6s} | {'C6_AUC':>6s} | {'FPR':>5s} | {'CG':>6s} | {'KOR':>6s} | {'DSO':>5s} | {'ITW':>6s} | {'AS_ACC/AUC':>13s} | {'P1_ACC/AUC':>13s} | {'P2_ACC/AUC':>13s} | {'Full9':>6s}")
    out_summary = {}
    for name, suites, kw in configs:
        res = {sn: eval_rows(rows, z_map, sn, sigma_as, **kw) for sn, rows in suites.items()}
        f9 = (4148 * res["eval_classic7"]["w_acc"] + 1440 * 0.6933 + 20000 * res["eval_sid_p1"]["w_acc"]) / 25588.0
        res["full9_p1_est"] = round(f9, 4)
        out_summary[name] = res
        gr, c7, am, p1, p2 = res["eval_grip"], res["eval_classic7"], res["eval_autosplice"], res["eval_sid_p1"], res["eval_sid_p2"]
        print(
            f"{name:26s} | {gr['w_acc']*100:5.2f}% | {c7['w_acc']*100:5.2f}% | {c7['nc1_acc']*100:5.2f}% | "
            f"{c7['macro_auroc']:6.4f} | {c7['macro_fpr']*100:4.1f}% | "
            f"{c7['per_ds']['cocoglide']['acc']*100:5.2f}% | {c7['per_ds']['korus']['acc']*100:5.2f}% | "
            f"{c7['per_ds']['dso']['acc']*100:4.1f}% | {c7['per_ds']['in_the_wild']['acc']*100:5.2f}% | "
            f"{am['w_acc']*100:5.2f}%/{am['macro_auroc']:.4f} | "
            f"{p1['w_acc']*100:5.2f}%/{p1['macro_auroc']:.4f} | "
            f"{p2['w_acc']*100:5.2f}%/{p2['macro_auroc']:.4f} | {f9*100:5.2f}%"
        )

    save_json(p8_dir / "p8_bugfix_verify.json", {
        "wall_sec": round(time.time() - t0, 1),
        "cb_cbc_v2_shifts": b_v2_by_ds,
        "newly_scored_n": len(new_scores),
        "bs1_repeat_max_dz": max(det_diffs) if det_diffs else 0.0,
        "summary": out_summary,
        "new_scores": new_scores,
    })
    print(f"[SAVED] {p8_dir / 'p8_bugfix_verify.json'} in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()

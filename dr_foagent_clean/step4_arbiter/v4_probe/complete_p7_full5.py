#!/usr/bin/env python3
"""Complete full 5-suite scoring (~5 min) for saved P7 (4C-v2.5) checkpoint-60 with fp32-safe Aligner reload.

Reuses the 386 already-scored items from p7_v25_report.json, scores the remaining 1,632 items
(Classic-7, AutoSplice, SID-P2), runs the SID-P2 gray-bar shortcut audit, and evaluates
Confidence-Gated BARF (selective abstention |z_v| >= dz) across ALL 5 suites & 6 hard gates.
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
from tqdm import tqdm

os.environ["MAX_PIXELS"] = "1003520"

CLEAN_ROOT = Path("/root/autodl-tmp/dr_foagent_clean")
PROBE_ROOT = CLEAN_ROOT / "step4_arbiter/v4_probe"
sys.path.insert(0, str(CLEAN_ROOT / "common"))
sys.path.insert(0, str(CLEAN_ROOT / "step4_arbiter"))
sys.path.insert(0, str(PROBE_ROOT))

from eval_routeA_end2end import build_prompt_text  # noqa: E402
from metrics_and_io import save_json  # noqa: E402
from render_forensic_4view import compute_v3_crop_box  # noqa: E402
from run_p7_v25_clean3view_hd import pearson_corr, render_clean_3view_nogray, safe_auc  # noqa: E402


def cg_barf_scalar(
    a: float, b: float, zv: float,
    dz: float = 1.2, delta_max: float = 0.65, temp: float = 2.5,
    kappa: float = 0.6, beta: float = 1.5, confirm_only: bool = False, rp1_only: bool = False,
) -> float:
    z_sum = a + b
    rp = a > 0.0
    pp = b > 0.0
    if rp == pp or abs(zv) < dz:
        return z_sum
    e = math.tanh(zv / temp)
    if rp:
        return z_sum + math.exp(-kappa * abs(z_sum)) * delta_max * e
    if rp1_only:
        return z_sum
    if confirm_only and e < 0.0:
        return z_sum
    return z_sum + math.exp(-beta * max(0.0, b)) * math.exp(-kappa * abs(z_sum)) * delta_max * e


def eval_suite(all_rows: List[Dict[str, Any]], split_name: str, smap: Dict[str, float], **kw) -> Dict[str, Any]:
    ds_list = sorted(set(r["dataset"] for r in all_rows))
    tot_c = nc1_c = nc1_n = 0
    w2r = r2w = rp1_net = rp0_net = 0
    aucs, fprs = [], []
    per_ds = {}
    for ds in ds_list:
        sub = [r for r in all_rows if r["dataset"] == ds]
        gts, scs = [], []
        c = fp = au = 0
        for r in sub:
            zf = float(r["z_sum"])
            if r["dis"] and kw.get("active", True):
                k = f"{split_name}:{r['idx']}_{int(r['rp'])}"
                zf = cg_barf_scalar(float(r["a"]), float(r["b"]), smap[k], **{kk: vv for kk, vv in kw.items() if kk != "active"})
                if (zf > 0) != (float(r["z_sum"]) > 0):
                    if (zf > 0) == bool(r["gt_fake"]):
                        w2r += 1
                        rp1_net += 1 if r["rp"] else 0
                        rp0_net += 0 if r["rp"] else 1
                    else:
                        r2w += 1
                        rp1_net -= 1 if r["rp"] else 0
                        rp0_net -= 0 if r["rp"] else 1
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
        a_ds = safe_auc(gts, scs)
        if a_ds is not None:
            aucs.append(a_ds)
        if au > 0:
            fprs.append(fp / au)
        per_ds[ds] = {"acc": round(c / len(sub), 4), "auroc": round(a_ds, 4) if a_ds is not None else None}
    return {
        "w_acc": round(tot_c / len(all_rows), 4),
        "nc1_acc": round(nc1_c / nc1_n, 4) if nc1_n else None,
        "macro_auroc": round(sum(aucs) / len(aucs), 4) if aucs else None,
        "macro_fpr": round(sum(fprs) / len(fprs), 4) if fprs else None,
        "net": w2r - r2w, "w2r": w2r, "r2w": r2w, "rp1_net": rp1_net, "rp0_net": rp0_net, "per_ds": per_ds,
    }


def main() -> None:
    t0 = time.time()
    p7_dir = PROBE_ROOT / "p7_v25_clean3view_hd"
    ckpt_dir = p7_dir / "checkpoint-60"
    rep = json.loads((p7_dir / "p7_v25_report.json").read_text())
    z_map: Dict[str, float] = dict(rep["z_map"])

    pkg = json.loads((PROBE_ROOT / "v4_probe_manifest.json").read_text())
    eval_items = [x for x in pkg["dis_items"] if x["split"] != "fit_clean"]

    # Map full 832 context-ring crop boxes identically to run_p7
    patch_dir = CLEAN_ROOT / "step4_arbiter/v3_cbcbc_patched_boxes"
    c7_rgb = {int(r["idx"]): r for r in json.loads((CLEAN_ROOT / "step1_agent_rgb/eval_runs/md_step200/classic7_merged.json").read_text())}
    c7_phys = {int(r["idx"]): r for r in json.loads((CLEAN_ROOT / "step3_phase2_cache/classic7_phys/frozen_mmfusion_v1_classic7.json").read_text())}
    c7_pat = json.loads((patch_dir / "classic7_patched_boxes.json").read_text())

    pool_v3 = CLEAN_ROOT / "step4_arbiter/l2_v2_clean_pool_v3"
    as_rgb = {int(r["idx"]): r for r in json.loads((pool_v3 / "rgb_cache_md200/l2v2_v3_pool_merged.json").read_text())}
    as_phys = {int(r["idx"]): r for r in json.loads((pool_v3 / "phys_cache/frozen_mmfusion_v1_l2v2_v3_full.json").read_text())}
    as_pat = json.loads((patch_dir / "autosplice_loso_patched_boxes.json").read_text())

    sid_dir = CLEAN_ROOT / "step3_phase2_cache/native_sidset_s500_probe"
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
    p1_pat = json.loads((patch_dir / "sid500_p1_hf_patched_boxes.json").read_text())
    p2_pat = json.loads((patch_dir / "sid500_p2_png_patched_boxes.json").read_text())
    grip_rgb = {int(r["idx"]): r for r in json.loads((PROBE_ROOT / "grip_rgb/grip_cmfd_merged.json").read_text())}
    grip_phys = {int(r["idx"]): r for r in json.loads((PROBE_ROOT / "grip_phys/frozen_mmfusion_v1_grip_cmfd.json").read_text())}

    for it in eval_items:
        sp, idx, rp = it["split"], int(it["idx"]), bool(it["rp"])
        if sp == "eval_classic7":
            rr, pr, pat = c7_rgb[idx], c7_phys[idx], c7_pat
        elif sp == "eval_autosplice":
            rr, pr, pat = as_rgb[idx], as_phys[idx], as_pat
        elif sp == "eval_sid_p1":
            rr, pr, pat = sid_p1_rgb[idx], sid_phys[idx], p1_pat
        elif sp == "eval_sid_p2":
            rr, pr, pat = sid_p2_rgb[idx], sid_phys[idx], p2_pat
        else:
            rr, pr, pat = grip_rgb[idx], grip_phys[idx], {}
        p_rec = pat.get(str(idx), {})
        p_boxes = p_rec.get("pred_boxes") if p_rec.get("has_valid_nonfull_box") else None
        it["crop_832"], _ = compute_v3_crop_box(rp, rr, pr, int(it["orig_w"]), int(it["orig_h"]), patched_boxes=p_boxes, local_size=832)

    rem = [x for x in eval_items if x["key"] not in z_map]
    print(f"[P7 FULL5] Reusing {len(z_map)} cached scores, scoring {len(rem)} remaining items...", flush=True)

    if rem:
        from peft import PeftModel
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
        prompt_text = build_prompt_text(processor)

        base = AutoVLMModel.from_pretrained(
            model_path, torch_dtype=torch.bfloat16, attn_implementation="sdpa", device_map="cuda", trust_remote_code=True
        )
        # FP32-safe Aligner promotion BEFORE PeftModel.from_pretrained!
        base.model.visual.merger.float()
        if hasattr(base.model.visual, "deepstack_merger_list"):
            for m in base.model.visual.deepstack_merger_list:
                m.float()
        model = PeftModel.from_pretrained(base, str(ckpt_dir)).eval()

        # Quick 4-sample reload parity check against cached P7 scores!
        chk4 = [x for x in eval_items if x["key"] in z_map][:4]
        with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            imgs4 = []
            for it in chk4:
                imgs4.extend(render_clean_3view_nogray(it["native_path"], it["pm832_lb_path"], it["crop_832"], int(it["orig_w"]), int(it["orig_h"]), 832))
            in4 = processor(text=[prompt_text] * 4, images=imgs4, padding=True, return_tensors="pt").to("cuda")
            l4 = model(**in4, use_cache=False, logits_to_keep=1).logits[:, -1, :].float()
            z4 = (l4[:, fake_id] - l4[:, real_id]).cpu().tolist()
        max_dz = max(abs(a - z_map[it["key"]]) for a, it in zip(z4, chk4))
        print(f"[FP32 RELOAD PARITY] 4-sample max|dz| = {max_dz:.6f}", flush=True)

        bs = 4
        with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            for st in tqdm(range(0, len(rem), bs), desc="P7 Full 5-Suite Scoring"):
                chunk = rem[st : st + bs]
                imgs = []
                for it in chunk:
                    imgs.extend(render_clean_3view_nogray(it["native_path"], it["pm832_lb_path"], it["crop_832"], int(it["orig_w"]), int(it["orig_h"]), 832))
                inp = processor(text=[prompt_text] * len(chunk), images=imgs, padding=True, return_tensors="pt").to("cuda", non_blocking=True)
                last = model(**inp, use_cache=False, logits_to_keep=1).logits[:, -1, :].float()
                zs = (last[:, fake_id] - last[:, real_id]).cpu().tolist()
                for it, z in zip(chunk, zs):
                    z_map[it["key"]] = float(z)

    # Disagreement ranking diagnostics across ALL 5 suites!
    print("\n================ [P7 4C-v2.5] FULL DISAGREEMENT RANKING DIAGNOSTICS ================")
    for label, sub in [
        ("Classic-7 ALL (1080)", [x for x in eval_items if x["split"] == "eval_classic7"]),
        ("Classic-7 rp=1 (721)", [x for x in eval_items if x["split"] == "eval_classic7" and x["rp"]]),
        ("Classic-7 rp=0 (359)", [x for x in eval_items if x["split"] == "eval_classic7" and not x["rp"]]),
        ("AutoSplice ALL (581)", [x for x in eval_items if x["split"] == "eval_autosplice"]),
        ("SID-P1 ALL (149)", [x for x in eval_items if x["split"] == "eval_sid_p1"]),
        ("SID-P2 ALL (168)", [x for x in eval_items if x["split"] == "eval_sid_p2"]),
        ("GRIP ALL (40)", [x for x in eval_items if x["split"] == "eval_grip"]),
    ]:
        y = [int(x["gt_fake"]) for x in sub]
        zs = [z_map[x["key"]] for x in sub]
        ya, za = np.asarray(y), np.asarray(zs)
        print(f"  {label:22s}: mean={za.mean():+.2f} (AU={za[ya==0].mean():+.2f}/TP={za[ya==1].mean():+.2f}) std={za.std():.2f} AUC={safe_auc(y, zs):.4f}")

    # Gray-bar shortcut audit on SID-P2 AU!
    p2_au_la, p2_au_z = [], []
    for it in eval_items:
        if it["split"] == "eval_sid_p2" and not it["gt_fake"]:
            p2_au_la.append(math.log10(max(1.0, float(it["orig_w"] * it["orig_h"]))))
            p2_au_z.append(z_map[it["key"]])
    corr_au = pearson_corr(p2_au_la, p2_au_z)
    print(f"\n[GRAY-BAR SHORTCUT AUDIT] SID-P2 corr(z_arb, log_area | AU) = {corr_au} (req |corr| <= 0.15)")

    all_rows_by = pkg["all_rows_by_suite"]
    presets = [
        ("0_cbcbc_baseline", dict(active=False)),
        ("1_cgbarf_dz1.2_b1.5_d0.65", dict(dz=1.2, delta_max=0.65, temp=2.5, kappa=0.6, beta=1.5)),
        ("2_cgbarf_dz1.2_b1.0_d0.65", dict(dz=1.2, delta_max=0.65, temp=2.5, kappa=0.6, beta=1.0)),
        ("3_cgbarf_dz1.2_b2.5_d0.65", dict(dz=1.2, delta_max=0.65, temp=2.5, kappa=0.6, beta=2.5)),
        ("4_cgbarf_dz1.5_b1.5_d0.65", dict(dz=1.5, delta_max=0.65, temp=2.5, kappa=0.6, beta=1.5)),
        ("5_cgbarf_dz1.2_b1.5_confOnly", dict(dz=1.2, delta_max=0.65, temp=2.5, kappa=0.6, beta=1.5, confirm_only=True)),
        ("6_cgbarf_dz1.2_rp1Only_d0.65", dict(dz=1.2, delta_max=0.65, temp=2.5, kappa=0.6, rp1_only=True)),
        ("7_cgbarf_dz0.0_b1.5_d0.65", dict(dz=0.0, delta_max=0.65, temp=2.5, kappa=0.6, beta=1.5)),
        ("8_cgbarf_dz1.2_b1.5_d0.85", dict(dz=1.2, delta_max=0.85, temp=2.5, kappa=0.6, beta=1.5)),
    ]

    full_e2e = {}
    print("\n================ [P7 4C-v2.5] FULL 5-SUITE CONFIDENCE-GATED BARF SCORECARD ================")
    print(f"{'Preset':30s} | {'GRIP':>6s} | {'C7':>6s} | {'NC1':>6s} | {'C6_AUC':>6s} | {'FPR':>5s} | {'DSO':>5s} | {'ITW':>5s} | {'AS_ACC/AUC':>13s} | {'P1_ACC/AUC':>13s} | {'P2_ACC/AUC':>13s} | {'Full9':>6s}")
    for pname, kw in presets:
        res = {sn: eval_suite(rows, sn, z_map, **kw) for sn, rows in all_rows_by.items()}
        f9 = (4148 * res["eval_classic7"]["w_acc"] + 1440 * 0.6933 + 20000 * res["eval_sid_p1"]["w_acc"]) / 25588.0
        res["full9_p1_est"] = round(f9, 4)
        full_e2e[pname] = res
        gr, c7, am, p1, p2 = res["eval_grip"], res["eval_classic7"], res["eval_autosplice"], res["eval_sid_p1"], res["eval_sid_p2"]
        print(
            f"{pname:30s} | {gr['w_acc']*100:5.2f}% | {c7['w_acc']*100:5.2f}% | {c7['nc1_acc']*100:5.2f}% | "
            f"{c7['macro_auroc']:6.4f} | {c7['macro_fpr']*100:4.1f}% | "
            f"{c7['per_ds']['dso']['acc']*100:4.1f}% | {c7['per_ds']['in_the_wild']['acc']*100:4.1f}% | "
            f"{am['w_acc']*100:5.2f}%/{am['macro_auroc']:.4f} | "
            f"{p1['w_acc']*100:5.2f}%/{p1['macro_auroc']:.4f} | "
            f"{p2['w_acc']*100:5.2f}%/{p2['macro_auroc']:.4f} | {f9*100:5.2f}%"
        )

    save_json(p7_dir / "p7_full5_scorecard.json", {
        "wall_sec": round(time.time() - t0, 1),
        "sid_p2_corr_au": corr_au,
        "full_e2e": full_e2e,
        "z_map": {k: round(v, 5) for k, v in z_map.items()},
    })
    print(f"[SAVED] {p7_dir / 'p7_full5_scorecard.json'} in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()

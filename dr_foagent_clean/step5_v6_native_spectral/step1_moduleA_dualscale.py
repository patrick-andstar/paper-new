#!/usr/bin/env python3
"""Step 1 (P1): Module A — Zero-Training Paired Dual-Scale Upstream Probe (md_step200 native/equal-area 832^2).

Runs frozen `md_step200` 1-step prefill on all allowed dev suites (Classic-7 4,148 + AutoSplice 1,710 +
SID-500 500 + GRIP 160 = 6,518 images; STRICTLY zero blind-test contact) using no-upscale equal-area 832^2
(<=512px kept native with zero upsampling; >512px aspect-preserving ~676 tok on 32px grid).

Applies label-free paired median anchoring per dataset:
    delta_scale = median_i(z_nat_i - z_832_i)
    z_ds_i = 0.5 * z_832_i + 0.5 * (z_nat_i - delta_scale)
followed by CB-CBC v2 (d_min=2.3, pi_min_thresh=0.35), then evaluates:
  1. Upstream-only (Orig vs Module A)
  2. Module A + locked P8 (4C-v2.6 stageB_step12, scoring newly exposed disagreements in deterministic bs=1)
     vs v5.1 locked baseline (Orig + P8).

Activation Gate for Module A:
  - AutoSplice dAUC >= -0.002 (vs v5.1 0.9131)
  - Classic-7 W_ACC >= 87.45%
  - No > 0.5% drop on DSO (vs 95.00%), ITW (vs 95.02%), or SID-P1 (vs 86.00%).
"""

from __future__ import annotations

import gc
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
from PIL import Image, ImageFile
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

ImageFile.LOAD_TRUNCATED_IMAGES = True
Image.MAX_IMAGE_PIXELS = None
os.environ["MIN_PIXELS"] = "65536"
os.environ["MAX_PIXELS"] = "1003520"

CLEAN_ROOT = Path("/root/autodl-tmp/dr_foagent_clean")
PROBE_ROOT = CLEAN_ROOT / "step4_arbiter/v4_probe"
OUT_DIR = CLEAN_ROOT / "step5_v6_native_spectral/step1_moduleA"

sys.path.insert(0, str(CLEAN_ROOT / "common"))
sys.path.insert(0, str(CLEAN_ROOT / "step1_agent_rgb"))
sys.path.insert(0, str(CLEAN_ROOT / "step2_synergy_audit"))
sys.path.insert(0, str(CLEAN_ROOT / "step4_arbiter"))
sys.path.insert(0, str(PROBE_ROOT))
sys.path.insert(0, str(CLEAN_ROOT / "step5_v6_native_spectral"))

from eval_routeA_end2end import build_prompt_text  # noqa: E402
from eval_unsupervised_calibration import estimate_b_cb_cbc  # noqa: E402
from extract_exact_z_rgb import DEFAULT_SYSTEM_PROMPT, DEFAULT_USER_PROMPT  # noqa: E402
from metrics_and_io import save_json  # noqa: E402
from native_forensic_4view import (  # noqa: E402
    assert_blind_allowlist,
    lock_processor_pixels,
    resize_equal_area_no_upscale,
)
from run_p8_v26_color3view_2ep import (  # noqa: E402
    compute_focused_square_crop,
    render_clean_3view_color_nogray,
    select_raw_box_eval,
)

STD_RGB_C7 = 4.1551
STD_PHYS_C7 = 2.8391
NIST16_FIXED_ACC = 0.6900  # Locked from P0-0 empirical measurement (69.00%)


def safe_auc(y: List[int], s: List[float]) -> Optional[float]:
    if len(y) < 2 or len(set(y)) < 2:
        return None
    return float(roc_auc_score(y, s))


class NativeResizeDataset(Dataset):
    def __init__(self, jobs: List[Tuple[str, str]]):
        self.jobs = jobs  # list of (key, native_path)

    def __len__(self) -> int:
        return len(self.jobs)

    def __getitem__(self, idx: int):
        k, p = self.jobs[idx]
        with Image.open(p) as im:
            im_r = resize_equal_area_no_upscale(im.convert("RGB"), target_side=832, small_thresh=512)
        return k, im_r


def _collate_single(batch):
    return batch[0]


def eval_rows_cgbarf(
    rows: List[Dict[str, Any]],
    smap: Dict[str, float],
    sn: str,
    sigma_as: float,
    active: bool = True,
    tau_sig: float = 1.0,
    dmax: float = 0.65,
    temp_sig: float = 1.25,
    kappa: float = 0.6,
    beta: float = 2.0,
    min_abs_z_sum: float = 0.03,
) -> Dict[str, Any]:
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
        per_ds[ds] = {
            "acc": round(c / len(sub), 4),
            "auroc": round(ad, 4) if ad is not None else None,
            "fpr": round(fp / au, 4) if au > 0 else None,
        }
    return {
        "w_acc": round(tot_c / len(rows), 4),
        "nc1_acc": round(nc1_c / nc1_n, 4) if nc1_n else None,
        "macro_auroc": round(sum(aucs) / len(aucs), 4) if aucs else None,
        "macro_fpr": round(sum(fprs) / len(fprs), 4) if fprs else None,
        "net": w2r - r2w,
        "w2r": w2r,
        "r2w": r2w,
        "per_ds": per_ds,
    }


def main() -> None:
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print("================ [STEP 1] Module A: Paired Dual-Scale md_step200 + Locked P8 ================", flush=True)

    # 1. Load all allowed dev manifests & caches
    c7_man = sorted(json.loads((CLEAN_ROOT / "step0_anchors/classic7_manifest.json").read_text()), key=lambda x: int(x["idx"]))
    c7_rgb = {int(r["idx"]): r for r in json.loads((CLEAN_ROOT / "step1_agent_rgb/eval_runs/md_step200/classic7_merged.json").read_text())}
    c7_phys = {int(r["idx"]): r for r in json.loads((CLEAN_ROOT / "step3_phase2_cache/classic7_phys/frozen_mmfusion_v1_classic7.json").read_text())}
    c7_pat = json.loads((CLEAN_ROOT / "step4_arbiter/v3_cbcbc_patched_boxes/classic7_patched_boxes.json").read_text())

    pool_v3 = CLEAN_ROOT / "step4_arbiter/l2_v2_clean_pool_v3"
    as_man = sorted([r for r in json.loads((pool_v3 / "l2_v2_pool_manifest.json").read_text()) if r["dataset"] == "autosplice"], key=lambda x: int(x["idx"]))
    as_rgb = {int(r["idx"]): r for r in json.loads((pool_v3 / "rgb_cache_md200/l2v2_v3_pool_merged.json").read_text())}
    as_phys = {int(r["idx"]): r for r in json.loads((pool_v3 / "phys_cache/frozen_mmfusion_v1_l2v2_v3_full.json").read_text())}
    as_pat = json.loads((CLEAN_ROOT / "step4_arbiter/v3_cbcbc_patched_boxes/autosplice_loso_patched_boxes.json").read_text())

    sid_dir = CLEAN_ROOT / "step3_phase2_cache/native_sidset_s500_probe"
    sid_man = sorted(json.loads((sid_dir / "frozen_mmfusion_v1_native_sidset_s500.json").read_text()), key=lambda x: int(x["idx"]))
    sid_phys = {int(r["idx"]): r for r in sid_man}
    sid_p1_rgb = {int(r["idx"]): r for r in json.loads((sid_dir / "md200_rgb_mapped.json").read_text())}
    sid_p2_raw = {int(r["idx"]): r for r in json.loads((sid_dir / "md_step200_native_png832_exact.json").read_text())}
    sid_p2_rgb = {}
    for k_idx, rec in sid_p2_raw.items():
        mr = dict(sid_p1_rgb[k_idx])
        mr["z_rgb_exact"] = float(rec["z_rgb_exact"])
        mr["pred_fake"] = bool(float(rec["z_rgb_exact"]) > 0.0)
        if not mr["pred_fake"]:
            mr["pred_boxes"] = []
            mr["has_valid_box"] = False
        sid_p2_rgb[k_idx] = mr
    p1_pat = json.loads((CLEAN_ROOT / "step4_arbiter/v3_cbcbc_patched_boxes/sid500_p1_hf_patched_boxes.json").read_text())
    p2_pat = json.loads((CLEAN_ROOT / "step4_arbiter/v3_cbcbc_patched_boxes/sid500_p2_png_patched_boxes.json").read_text())

    grip_man = sorted(json.loads((PROBE_ROOT / "grip_manifest.json").read_text()), key=lambda x: int(x["idx"]))
    grip_rgb = {int(r["idx"]): r for r in json.loads((PROBE_ROOT / "grip_rgb/grip_cmfd_merged.json").read_text())}
    grip_phys = {int(r["idx"]): r for r in json.loads((PROBE_ROOT / "grip_phys/frozen_mmfusion_v1_grip_cmfd.json").read_text())}

    # Collect unique (key, native_path) jobs and enforce blind allowlist
    jobs: List[Tuple[str, str]] = []
    for r in c7_man:
        jobs.append((f"c7:{int(r['idx'])}", r["native_path"]))
    for r in as_man:
        jobs.append((f"as:{int(r['idx'])}", r["native_path"]))
    for r in sid_man:
        jobs.append((f"sid:{int(r['idx'])}", r["native_path"]))
    for r in grip_man:
        jobs.append((f"grip:{int(r['idx'])}", r["native_path"]))

    assert_blind_allowlist([p for _, p in jobs])
    print(f"[ALLOWLIST OK] Verified {len(jobs)} allowed dev images (ZERO blind contact).", flush=True)

    # 2. Run (or load cached) frozen md_step200 native/equal-area 832^2 prefill
    znat_cache_path = OUT_DIR / "md200_znat_ea832.json"
    if znat_cache_path.is_file():
        z_nat_map: Dict[str, float] = json.loads(znat_cache_path.read_text())
        print(f"[CACHE] Loaded {len(z_nat_map)} cached z_nat scores from {znat_cache_path}", flush=True)
    else:
        from transformers import AutoProcessor
        try:
            from transformers import AutoModelForImageTextToText as AutoVLMModel
        except ImportError:
            from transformers import AutoModelForVision2Seq as AutoVLMModel

        model_path = str(CLEAN_ROOT / "step1_agent_rgb/merged_ckpts_multidomain/md_step200")
        processor = AutoProcessor.from_pretrained(model_path, trust_remote_code=True)
        lock_processor_pixels(processor)
        processor.tokenizer.padding_side = "left"
        if processor.tokenizer.pad_token_id is None:
            processor.tokenizer.pad_token = processor.tokenizer.eos_token
        fake_id = processor.tokenizer.encode("fake", add_special_tokens=False)[0]
        real_id = processor.tokenizer.encode("real", add_special_tokens=False)[0]

        msgs = [
            {"role": "system", "content": DEFAULT_SYSTEM_PROMPT},
            {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": DEFAULT_USER_PROMPT}]},
        ]
        prompt_text = processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True) + "<answer>"

        model = AutoVLMModel.from_pretrained(
            model_path, torch_dtype=torch.bfloat16, attn_implementation="sdpa", device_map="cuda", trust_remote_code=True
        ).eval()

        ds_jobs = NativeResizeDataset(jobs)
        dl = DataLoader(ds_jobs, batch_size=1, shuffle=False, num_workers=6, collate_fn=_collate_single, prefetch_factor=4)
        z_nat_map = {}
        with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            for k, im_r in tqdm(dl, desc="Module A md200 ea832 prefill (6518)"):
                inp = processor(text=[prompt_text], images=[im_r], padding=True, return_tensors="pt").to("cuda", non_blocking=True)
                last = model(**inp, use_cache=False, logits_to_keep=1).logits[:, -1, :].float()
                z_nat_map[k] = round(float((last[0, fake_id] - last[0, real_id]).item()), 6)

        save_json(znat_cache_path, z_nat_map)
        del model, processor
        gc.collect()
        torch.cuda.empty_cache()
        print(f"[SAVED] {znat_cache_path} ({len(z_nat_map)} scores, elapsed={time.time()-t0:.1f}s)", flush=True)

    # 3. Build dual-scale anchored rows & CB-CBC v2 shifts per suite/dataset
    def build_suite_rows(
        split_name: str,
        key_prefix: str,
        man: List[Dict[str, Any]],
        rgb_by: Dict[int, Dict[str, Any]],
        phys_by: Dict[int, Dict[str, Any]],
        use_module_a: bool,
    ) -> Tuple[List[Dict[str, Any]], Dict[str, Dict[str, Any]]]:
        by_ds: Dict[str, List[Dict[str, Any]]] = {}
        for m in man:
            by_ds.setdefault(m["dataset"], []).append(m)

        ds_meta: Dict[str, Dict[str, Any]] = {}
        rows_out: List[Dict[str, Any]] = []
        for ds, sub in sorted(by_ds.items()):
            z832 = np.asarray([float(rgb_by[int(m["idx"])]["z_rgb_exact"]) for m in sub], dtype=np.float64)
            znat = np.asarray([float(z_nat_map[f"{key_prefix}:{int(m['idx'])}"]) for m in sub], dtype=np.float64)
            zp = np.asarray([float(phys_by[int(m["idx"])]["z_mmf_v1"]) for m in sub], dtype=np.float64)

            if use_module_a:
                delta_scale = float(np.median(znat - z832))
                z_use = 0.5 * z832 + 0.5 * (znat - delta_scale)
            else:
                delta_scale = 0.0
                z_use = z832

            b_hat, cb_info = estimate_b_cb_cbc(z_use, zp, d_min=2.3, pi_min_thresh=0.35, use_bayes=False)
            ds_meta[ds] = {
                "n": len(sub),
                "delta_scale": round(delta_scale, 4),
                "b_hat": round(float(b_hat), 4),
                "cb_mode": cb_info["mode"],
                "z_use_std": round(float(z_use.std()), 4),
            }
            for m, zv, zpv in zip(sub, z_use, zp):
                a = float(zv - b_hat) / STD_RGB_C7
                b = float(zpv) / STD_PHYS_C7
                rp, pp = (a > 0.0), (b > 0.0)
                rows_out.append({
                    "idx": int(m["idx"]),
                    "dataset": ds,
                    "gt_fake": bool(m["gt_fake"]),
                    "a": round(a, 5),
                    "b": round(b, 5),
                    "z_sum": round(a + b, 5),
                    "rp": rp,
                    "pp": pp,
                    "dis": (rp != pp),
                })
        rows_out.sort(key=lambda x: x["idx"])
        return rows_out, ds_meta

    suites_cfg = [
        ("eval_grip", "grip", grip_man, grip_rgb, grip_phys, {}),
        ("eval_autosplice", "as", as_man, as_rgb, as_phys, as_pat),
        ("eval_classic7", "c7", c7_man, c7_rgb, c7_phys, c7_pat),
        ("eval_sid_p1", "sid", sid_man, sid_p1_rgb, sid_phys, p1_pat),
        ("eval_sid_p2", "sid", sid_man, sid_p2_rgb, sid_phys, p2_pat),
    ]

    orig_suites: Dict[str, List[Dict[str, Any]]] = {}
    moda_suites: Dict[str, List[Dict[str, Any]]] = {}
    moda_meta: Dict[str, Any] = {}
    for sn, kp, man, rby, pby, _ in suites_cfg:
        orig_suites[sn], _ = build_suite_rows(sn, kp, man, rby, pby, use_module_a=False)
        moda_suites[sn], moda_meta[sn] = build_suite_rows(sn, kp, man, rby, pby, use_module_a=True)

    print("\n[MODULE A ANCHORING & CB-CBC v2 STATS]")
    for sn, dm in moda_meta.items():
        for ds, st in dm.items():
            print(f"  {sn:16s} | {ds:12s}: delta_scale={st['delta_scale']:+.4f} b_hat={st['b_hat']:+.4f} ({st['cb_mode']}) std={st['z_use_std']:.3f}", flush=True)

    # 4. Load existing locked P8 scores & score ONLY newly exposed Module A disagreements in deterministic bs=1
    p8_dir = PROBE_ROOT / "p8_v26_color3view_2ep"
    p8_z_map: Dict[str, float] = dict(json.loads((p8_dir / "p8_v26_full5_scorecard.json").read_text())["z_map"])
    p8_z_map.update(json.loads((p8_dir / "p8_bugfix_verify.json").read_text())["new_scores"])
    new_p8_cache_path = OUT_DIR / "moduleA_p8_new_scores.json"
    if new_p8_cache_path.is_file():
        p8_z_map.update(json.loads(new_p8_cache_path.read_text()))

    man_by_sn = {sn: {int(m["idx"]): m for m in man} for sn, _, man, _, _, _ in suites_cfg}
    rgb_by_sn = {sn: rby for sn, _, _, rby, _, _ in suites_cfg}
    phys_by_sn = {sn: pby for sn, _, _, _, pby, _ in suites_cfg}
    pat_by_sn = {sn: pat for sn, _, _, _, _, pat in suites_cfg}

    missing_items: List[Dict[str, Any]] = []
    seen_missing = set()
    for sn, rows in moda_suites.items():
        for r in rows:
            if not r["dis"]:
                continue
            k = f"{sn}:{r['idx']}_{int(r['rp'])}"
            if k not in p8_z_map and k not in seen_missing:
                seen_missing.add(k)
                idx = int(r["idx"])
                m = man_by_sn[sn][idx]
                rr = rgb_by_sn[sn][idx]
                pr = phys_by_sn[sn][idx]
                p_rec = pat_by_sn[sn].get(str(idx), {})
                p_boxes = p_rec.get("pred_boxes") if p_rec.get("has_valid_nonfull_box") else None
                ow, oh = int(m["orig_w"]), int(m["orig_h"])
                raw_box, _ = select_raw_box_eval(bool(r["rp"]), rr, pr, ow, oh, patched_boxes=p_boxes)
                crop_v26 = compute_focused_square_crop(raw_box, ow, oh)
                missing_items.append({
                    "key": k, "idx": idx, "split": sn, "rp": bool(r["rp"]),
                    "native_path": m["native_path"], "pm832_lb_path": pr["pm832_lb_path"],
                    "orig_w": ow, "orig_h": oh, "crop_v26": crop_v26,
                })

    print(f"\n[P8 DELTA SCORING] Newly exposed Module A disagreements to score (bs=1): {len(missing_items)}", flush=True)
    if missing_items:
        from peft import PeftModel
        from transformers import AutoProcessor
        try:
            from transformers import AutoModelForImageTextToText as AutoVLMModel
        except ImportError:
            from transformers import AutoModelForVision2Seq as AutoVLMModel

        model_path = str(CLEAN_ROOT / "models/Qwen3-VL-4B-Instruct")
        ckpt_dir = p8_dir / "stageB_step12"
        processor = AutoProcessor.from_pretrained(model_path, trust_remote_code=True)
        lock_processor_pixels(processor)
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
            for m_layer in base.model.visual.deepstack_merger_list:
                m_layer.float()
        model = PeftModel.from_pretrained(base, str(ckpt_dir)).eval()

        new_scores: Dict[str, float] = {}
        with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            for it in tqdm(missing_items, desc="Module A -> P8 delta bs=1"):
                imgs = render_clean_3view_color_nogray(
                    it["native_path"], it["pm832_lb_path"], it["crop_v26"], it["orig_w"], it["orig_h"], 832
                )
                inp = processor(text=[prompt_text], images=[imgs], padding=True, return_tensors="pt").to("cuda", non_blocking=True)
                last = model(**inp, use_cache=False, logits_to_keep=1).logits[:, -1, :].float()
                zv = round(float((last[0, fake_id] - last[0, real_id]).item()), 5)
                p8_z_map[it["key"]] = zv
                new_scores[it["key"]] = zv

        if new_p8_cache_path.is_file():
            prev = json.loads(new_p8_cache_path.read_text())
            prev.update(new_scores)
            new_scores = prev
        save_json(new_p8_cache_path, new_scores)
        del model, base, processor
        gc.collect()
        torch.cuda.empty_cache()

    # 5. Compute sigma_AS for Orig and Module A (strictly on external AutoSplice)
    sigma_as_orig = float(np.std([float(p8_z_map[f"eval_autosplice:{r['idx']}_{int(r['rp'])}"]) for r in orig_suites["eval_autosplice"] if r["dis"]]))
    sigma_as_moda = float(np.std([float(p8_z_map[f"eval_autosplice:{r['idx']}_{int(r['rp'])}"]) for r in moda_suites["eval_autosplice"] if r["dis"]]))

    configs = [
        ("0_orig_cbcbc_v2_only", orig_suites, sigma_as_orig, False),
        ("1_modA_cbcbc_v2_only", moda_suites, sigma_as_moda, False),
        ("2_v51_orig_plus_P8",   orig_suites, sigma_as_orig, True),
        ("3_modA_plus_P8",       moda_suites, sigma_as_moda, True),
    ]

    print(f"\n================ [STEP 1 SCORECARD: Module A vs v5.1] (sigma_AS orig={sigma_as_orig:.4f}, modA={sigma_as_moda:.4f}) ================")
    print(f"{'Config':22s} | {'GRIP':>6s} | {'C7':>6s} | {'NC1':>6s} | {'C6_AUC':>6s} | {'FPR':>5s} | {'CG':>6s} | {'KOR':>6s} | {'DSO':>5s} | {'ITW':>6s} | {'AS_ACC/AUC':>13s} | {'P1_ACC/AUC':>13s} | {'P2_ACC/AUC':>13s} | {'Full9':>6s}")
    summary: Dict[str, Any] = {}
    for name, suites_dict, sig_as, use_arb in configs:
        res = {sn: eval_rows_cgbarf(rows, p8_z_map, sn, sig_as, active=use_arb) for sn, rows in suites_dict.items()}
        f9 = (4148 * res["eval_classic7"]["w_acc"] + 1440 * NIST16_FIXED_ACC + 20000 * res["eval_sid_p1"]["w_acc"]) / 25588.0
        res["full9_p1_est"] = round(f9, 4)
        summary[name] = res
        gr, c7, am, p1, p2 = res["eval_grip"], res["eval_classic7"], res["eval_autosplice"], res["eval_sid_p1"], res["eval_sid_p2"]
        print(
            f"{name:22s} | {gr['w_acc']*100:5.2f}% | {c7['w_acc']*100:5.2f}% | {c7['nc1_acc']*100:5.2f}% | "
            f"{c7['macro_auroc']:6.4f} | {c7['macro_fpr']*100:4.1f}% | "
            f"{c7['per_ds']['cocoglide']['acc']*100:5.2f}% | {c7['per_ds']['korus']['acc']*100:5.2f}% | "
            f"{c7['per_ds']['dso']['acc']*100:4.1f}% | {c7['per_ds']['in_the_wild']['acc']*100:5.2f}% | "
            f"{am['w_acc']*100:5.2f}%/{am['macro_auroc']:.4f} | "
            f"{p1['w_acc']*100:5.2f}%/{p1['macro_auroc']:.4f} | "
            f"{p2['w_acc']*100:5.2f}%/{p2['macro_auroc']:.4f} | {f9*100:5.2f}%",
            flush=True,
        )

    # Check Module A ON/OFF gate
    v51 = summary["2_v51_orig_plus_P8"]
    ma = summary["3_modA_plus_P8"]
    as_dauc = ma["eval_autosplice"]["macro_auroc"] - v51["eval_autosplice"]["macro_auroc"]
    c7_acc = ma["eval_classic7"]["w_acc"]
    dso_drop = v51["eval_classic7"]["per_ds"]["dso"]["acc"] - ma["eval_classic7"]["per_ds"]["dso"]["acc"]
    itw_drop = v51["eval_classic7"]["per_ds"]["in_the_wild"]["acc"] - ma["eval_classic7"]["per_ds"]["in_the_wild"]["acc"]
    p1_drop = v51["eval_sid_p1"]["w_acc"] - ma["eval_sid_p1"]["w_acc"]

    gate_checks = {
        "as_dauc_ge_-0.002": {"val": round(as_dauc, 4), "pass": as_dauc >= -0.002},
        "c7_ge_0.8745": {"val": round(c7_acc, 4), "pass": c7_acc >= 0.8745},
        "dso_drop_le_0.005": {"val": round(dso_drop, 4), "pass": dso_drop <= 0.005 + 1e-9},
        "itw_drop_le_0.005": {"val": round(itw_drop, 4), "pass": itw_drop <= 0.005 + 1e-9},
        "sid_p1_drop_le_0.005": {"val": round(p1_drop, 4), "pass": p1_drop <= 0.005 + 1e-9},
    }
    module_a_on = all(v["pass"] for v in gate_checks.values())
    print(f"\n[MODULE A VERDICT] {'ON (Activated!)' if module_a_on else 'OFF (Fallback to clean original upstream!)'} | checks={gate_checks}", flush=True)

    # Also compute Q4-FN diagnostic on Classic-7 for Step 5 trigger reference
    def q4_counts(rows):
        q4_fn = sum(1 for r in rows if (not r["rp"]) and (not r["pp"]) and r["gt_fake"])
        q4_fp = sum(1 for r in rows if r["rp"] and r["pp"] and (not r["gt_fake"]))
        return {"q4_fn": q4_fn, "q4_fp": q4_fp, "q4_tot": q4_fn + q4_fp}

    q4_diag = {
        "orig_c7": q4_counts(orig_suites["eval_classic7"]),
        "modA_c7": q4_counts(moda_suites["eval_classic7"]),
        "orig_sid_p1": q4_counts(orig_suites["eval_sid_p1"]),
        "modA_sid_p1": q4_counts(moda_suites["eval_sid_p1"]),
    }
    print(f"[Q4 DIAGNOSTIC] {q4_diag}", flush=True)

    save_json(OUT_DIR / "step1_moduleA_report.json", {
        "wall_sec": round(time.time() - t0, 1),
        "module_a_on": bool(module_a_on),
        "gate_checks": gate_checks,
        "q4_diag": q4_diag,
        "sigma_as_orig": round(sigma_as_orig, 5),
        "sigma_as_moda": round(sigma_as_moda, 5),
        "moda_meta": moda_meta,
        "summary": summary,
    })
    save_json(OUT_DIR / "moduleA_all_rows_by_suite.json", moda_suites)
    save_json(OUT_DIR / "orig_v2_all_rows_by_suite.json", orig_suites)
    print(f"[SAVED] {OUT_DIR / 'step1_moduleA_report.json'} in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()

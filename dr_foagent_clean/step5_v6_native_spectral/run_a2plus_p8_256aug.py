#!/usr/bin/env python3
"""DR-FoAgent A2+ Pre-Registered Single-Shot Run (~45-50 min GPU):
  - Architecture: 100% IDENTICAL to locked v5.1 (P8 fixed 832x832 zero-gray-bar Color 3-View,
    pure 814 PNG 3-source pool, neutral prompt, fp32 Aligner, Qwen3-VL-4B-Instruct, 0 eval-time changes).
  - Single controlled training change: synchronized 256px low-res degradation augmentation
    (Stage A 102 steps p256=0.25 + Stage B 24 steps p256=0.15 anti-forgetting) to eliminate P8's
    empirically diagnosed -0.64 logit negative bias on 256px upsampled diffusion images (CocoGlide).
  - Selection: strictly external AutoSplice-200 orig + AutoSplice-200@256 in deterministic bs=1
    (0.7 * sel_orig + 0.3 * sel_256; ZERO Classic-7 / SID-500 / blind-set peeking).
  - Verification: fp32 reload parity, bs=1 determinism, full 5-suite evaluation under frozen
    1-sigma CG-BARF (sigma_AS recomputed once on external AutoSplice, min_abs_z_sum=0.03, NIST16=69.00%),
    and full re-run of BOTH counterfactual audits (SID-P2 |corr_au|<=0.15 & SID-P1 50-AU rect->sq).
  - STRICT ZERO CONTACT with the 20,640 untouched blind test images.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import random
import shutil
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageFile
from sklearn.metrics import roc_auc_score
from tqdm import tqdm

ImageFile.LOAD_TRUNCATED_IMAGES = True
Image.MAX_IMAGE_PIXELS = None
os.environ["MIN_PIXELS"] = "65536"
os.environ["MAX_PIXELS"] = "1003520"

CLEAN_ROOT = Path("/root/autodl-tmp/dr_foagent_clean")
PROBE_ROOT = CLEAN_ROOT / "step4_arbiter/v4_probe"
V6_ROOT = CLEAN_ROOT / "step5_v6_native_spectral"

sys.path.insert(0, str(CLEAN_ROOT / "common"))
sys.path.insert(0, str(CLEAN_ROOT / "step4_arbiter"))
sys.path.insert(0, str(PROBE_ROOT))
sys.path.insert(0, str(V6_ROOT))

from eval_routeA_end2end import build_prompt_text  # noqa: E402
from metrics_and_io import save_json  # noqa: E402
from native_forensic_4view import assert_blind_allowlist, lock_processor_pixels  # noqa: E402
from render_forensic_4view import unletterbox_pm832  # noqa: E402
from run_p8_v26_color3view_2ep import (  # noqa: E402
    barf_fuse_torch,
    compute_focused_square_crop,
    render_clean_3view_color_nogray,
    select_raw_box_eval,
)
from step1_moduleA_dualscale import NIST16_FIXED_ACC, eval_rows_cgbarf  # noqa: E402
from step7b_v51_cf_control import render_p8_from_pil_and_pm  # noqa: E402


def safe_auc(y: List[int], s: List[float]) -> Optional[float]:
    if len(y) < 2 or len(set(y)) < 2:
        return None
    return float(roc_auc_score(y, s))


def pearson_corr(x: List[float], y: List[float]) -> Optional[float]:
    if len(x) < 3:
        return None
    xa, ya = np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64)
    if float(xa.std()) < 1e-12 or float(ya.std()) < 1e-12:
        return None
    return round(float(np.corrcoef(xa, ya)[0, 1]), 4)


def render_p8_color3view_with_256aug(
    native_path: str,
    pm832_lb_path: str,
    raw_box: Optional[Sequence[float]],
    orig_w: int,
    orig_h: int,
    degrade_256: bool = False,
    canvas_size: int = 832,
) -> List[Image.Image]:
    """Fixed 832x832 zero-gray-bar Color 3-View with optional synchronized 256px low-res degradation.
    When degrade_256=False, this is bit-identical to locked v5.1 `render_clean_3view_color_nogray`.
    """
    if not degrade_256 or max(orig_w, orig_h) <= 256:
        crop = compute_focused_square_crop(raw_box, orig_w, orig_h)
        return render_clean_3view_color_nogray(native_path, pm832_lb_path, crop, orig_w, orig_h, canvas_size)

    scale = 256.0 / float(max(orig_w, orig_h))
    nw = max(32, int(round(orig_w * scale)))
    nh = max(32, int(round(orig_h * scale)))

    with Image.open(native_path) as im:
        im_rgb = im.convert("RGB")
        im_low = im_rgb.resize((nw, nh), Image.Resampling.BILINEAR)

    box_low: Optional[List[float]] = None
    if raw_box is not None and len(raw_box) == 4:
        sx = nw / float(orig_w)
        sy = nh / float(orig_h)
        box_low = [
            float(raw_box[0]) * sx,
            float(raw_box[1]) * sy,
            float(raw_box[2]) * sx,
            float(raw_box[3]) * sy,
        ]
    crop_low = compute_focused_square_crop(box_low, nw, nh)

    pm_valid = unletterbox_pm832(pm832_lb_path, orig_w, orig_h)
    pm_low = cv2.resize(pm_valid, (nw, nh), interpolation=cv2.INTER_AREA).astype(np.float32)
    return render_p8_from_pil_and_pm(im_low, pm_low, crop_low, canvas_size=canvas_size)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stageA-steps", type=int, default=102)
    ap.add_argument("--stageB-steps", type=int, default=24)
    ap.add_argument("--p256-a", type=float, default=0.25)
    ap.add_argument("--p256-b", type=float, default=0.15)
    ap.add_argument("--grad-accum", type=int, default=16)
    ap.add_argument("--lr-llm-a", type=float, default=2.0e-5)
    ap.add_argument("--lr-vis-a", type=float, default=1.0e-5)
    ap.add_argument("--lr-llm-b", type=float, default=1.0e-5)
    ap.add_argument("--lr-vis-b", type=float, default=5.0e-6)
    ap.add_argument("--weight-decay", type=float, default=0.05)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out-dir", default=str(V6_ROOT / "a2plus_p8_256aug"))
    args = ap.parse_args()

    t0 = time.time()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)

    # 1. Load 100% PNG 3-source clean pool (EXACT same 814 pool & balancing as locked v5.1 P8)
    tr_v3 = json.loads((CLEAN_ROOT / "step4_arbiter/v3_pool/dataset_l2_v3/train_l2_v3.json").read_text())
    train_items = [dict(r) for r in tr_v3 if r["dataset"] in ("inpaint_coco", "object_removal", "hd_png_inpaint")]
    assert len(train_items) == 814, f"Expected 814 clean PNG train items, got {len(train_items)}"
    assert all(Path(r["native_path"]).suffix.lower() == ".png" for r in train_items), "Expected 100% PNG pool!"
    assert_blind_allowlist([r["native_path"] for r in train_items])

    n_tr = len(train_items)
    w_tr = np.ones(n_tr, dtype=np.float64)
    ds_list = sorted(set(r["dataset"] for r in train_items))
    for _ in range(25):
        for ds in ds_list:
            for g in (False, True):
                m = np.array([r["dataset"] == ds and bool(r["gt_fake"]) == g for r in train_items])
                if m.any():
                    w_tr[m] *= (n_tr / (2.0 * len(ds_list))) / w_tr[m].sum()
        for q in ("Q2_FP", "Q2_FN", "Q3_FP", "Q3_FN"):
            m = np.array([r["quad"] == q for r in train_items])
            if m.any():
                w_tr[m] *= (n_tr / 4.0) / w_tr[m].sum()
        w_tr = np.clip(w_tr, 0.25, 2.5)
    for g in (False, True):
        m = np.array([bool(r["gt_fake"]) == g for r in train_items])
        w_tr[m] *= (n_tr / 2.0) / w_tr[m].sum()

    # Quick parity unit test: verify degrade_256=False is bit-identical to locked P8 renderer!
    for r_chk in train_items[:4]:
        ow, oh = int(r_chk["orig_w"]), int(r_chk["orig_h"])
        v_ref = render_clean_3view_color_nogray(
            r_chk["native_path"], r_chk["pm832_lb_path"],
            compute_focused_square_crop(r_chk.get("raw_box_xyxy"), ow, oh), ow, oh, 832,
        )
        v_new = render_p8_color3view_with_256aug(
            r_chk["native_path"], r_chk["pm832_lb_path"], r_chk.get("raw_box_xyxy"), ow, oh, degrade_256=False, canvas_size=832
        )
        for a_im, b_im in zip(v_ref, v_new):
            assert np.array_equal(np.asarray(a_im), np.asarray(b_im)), "Parity mismatch on degrade_256=False!"
        v_256 = render_p8_color3view_with_256aug(
            r_chk["native_path"], r_chk["pm832_lb_path"], r_chk.get("raw_box_xyxy"), ow, oh, degrade_256=True, canvas_size=832
        )
        assert all(im.size == (832, 832) for im in v_256), "Expected 832x832 on degrade_256=True!"
    print(f"[A2+ UNIT TEST PASS] 814 PNG pool verified, degrade_256=False bit-identical to P8, p256_A={args.p256_a}, p256_B={args.p256_b}", flush=True)

    # 2. Load EXACT v5.1 orig CB-CBC v2 suites (matches step7_final_ablation_report.json bit-for-bit!)
    orig_suites = json.loads((V6_ROOT / "step1_moduleA/orig_v2_all_rows_by_suite.json").read_text())

    c7_man = {int(r["idx"]): r for r in json.loads((CLEAN_ROOT / "step0_anchors/classic7_manifest.json").read_text())}
    c7_rgb = {int(r["idx"]): r for r in json.loads((CLEAN_ROOT / "step1_agent_rgb/eval_runs/md_step200/classic7_merged.json").read_text())}
    c7_phys = {int(r["idx"]): r for r in json.loads((CLEAN_ROOT / "step3_phase2_cache/classic7_phys/frozen_mmfusion_v1_classic7.json").read_text())}
    c7_pat = json.loads((CLEAN_ROOT / "step4_arbiter/v3_cbcbc_patched_boxes/classic7_patched_boxes.json").read_text())

    pool_v3 = CLEAN_ROOT / "step4_arbiter/l2_v2_clean_pool_v3"
    as_man = {int(r["idx"]): r for r in json.loads((pool_v3 / "l2_v2_pool_manifest.json").read_text()) if r["dataset"] == "autosplice"}
    as_rgb = {int(r["idx"]): r for r in json.loads((pool_v3 / "rgb_cache_md200/l2v2_v3_pool_merged.json").read_text())}
    as_phys = {int(r["idx"]): r for r in json.loads((pool_v3 / "phys_cache/frozen_mmfusion_v1_l2v2_v3_full.json").read_text())}
    as_pat = json.loads((CLEAN_ROOT / "step4_arbiter/v3_cbcbc_patched_boxes/autosplice_loso_patched_boxes.json").read_text())

    sid_dir = CLEAN_ROOT / "step3_phase2_cache/native_sidset_s500_probe"
    sid_man = {int(r["idx"]): r for r in json.loads((sid_dir / "frozen_mmfusion_v1_native_sidset_s500.json").read_text())}
    sid_phys = sid_man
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

    grip_man = {int(r["idx"]): r for r in json.loads((PROBE_ROOT / "grip_manifest.json").read_text())}
    grip_rgb = {int(r["idx"]): r for r in json.loads((PROBE_ROOT / "grip_rgb/grip_cmfd_merged.json").read_text())}
    grip_phys = {int(r["idx"]): r for r in json.loads((PROBE_ROOT / "grip_phys/frozen_mmfusion_v1_grip_cmfd.json").read_text())}

    lookup = {
        "eval_classic7": (c7_man, c7_rgb, c7_phys, c7_pat),
        "eval_autosplice": (as_man, as_rgb, as_phys, as_pat),
        "eval_sid_p1": (sid_man, sid_p1_rgb, sid_phys, p1_pat),
        "eval_sid_p2": (sid_man, sid_p2_rgb, sid_phys, p2_pat),
        "eval_grip": (grip_man, grip_rgb, grip_phys, {}),
    }

    eval_items: List[Dict[str, Any]] = []
    for sn, rows in orig_suites.items():
        man, rby, pby, pat = lookup[sn]
        for r in rows:
            if not r["dis"]:
                continue
            idx = int(r["idx"])
            m, rr, pr = man[idx], rby[idx], pby[idx]
            ow, oh = int(m["orig_w"]), int(m["orig_h"])
            p_rec = pat.get(str(idx), {})
            p_boxes = p_rec.get("pred_boxes") if p_rec.get("has_valid_nonfull_box") else None
            raw_box, bsrc = select_raw_box_eval(bool(r["rp"]), rr, pr, ow, oh, patched_boxes=p_boxes)
            eval_items.append({
                "key": f"{sn}:{idx}_{int(r['rp'])}",
                "split": sn, "dataset": r["dataset"], "idx": idx,
                "rp": bool(r["rp"]), "gt_fake": bool(r["gt_fake"]),
                "a": float(r["a"]), "b": float(r["b"]),
                "native_path": m["native_path"], "pm832_lb_path": pr["pm832_lb_path"],
                "orig_w": ow, "orig_h": oh, "raw_box": raw_box, "box_src": bsrc,
            })
    assert_blind_allowlist([x["native_path"] for x in eval_items])
    print(f"[EVAL ITEMS] {len(eval_items)} orig CB-CBC v2 disagreements loaded across 5 allowed suites (ZERO blind contact).", flush=True)

    # Stratified external AutoSplice-200 LOSO monitor (EXACT same seed 20270102 as P8 & v6!)
    as_all = [x for x in eval_items if x["split"] == "eval_autosplice"]
    rng_np = np.random.default_rng(20270102)
    as_mon: List[Dict[str, Any]] = []
    for rp_v in (False, True):
        for gt_v in (False, True):
            sub = [x for x in as_all if bool(x["rp"]) == rp_v and bool(x["gt_fake"]) == gt_v]
            k_take = min(len(sub), int(round(200.0 * len(sub) / len(as_all))))
            idxs = sorted(rng_np.choice(len(sub), size=k_take, replace=False).tolist())
            as_mon.extend([sub[i] for i in idxs])
    print(f"[EXTERNAL MONITOR] Stratified AutoSplice-200 LOSO (orig + @256, deterministic bs=1): n={len(as_mon)}", flush=True)

    # 3. Load Qwen3-VL-4B-Instruct with fp32-safe Aligner promotion BEFORE PEFT wrapping
    from peft import LoraConfig, PeftModel, get_peft_model
    from transformers import AutoProcessor
    try:
        from transformers import AutoModelForImageTextToText as AutoVLMModel
    except ImportError:
        from transformers import AutoModelForVision2Seq as AutoVLMModel

    model_path = str(CLEAN_ROOT / "models/Qwen3-VL-4B-Instruct")
    processor = AutoProcessor.from_pretrained(model_path, trust_remote_code=True)
    lock_processor_pixels(processor)
    processor.tokenizer.padding_side = "left"
    if processor.tokenizer.pad_token_id is None:
        processor.tokenizer.pad_token = processor.tokenizer.eos_token
    fake_id = processor.tokenizer.encode("fake", add_special_tokens=False)[0]
    real_id = processor.tokenizer.encode("real", add_special_tokens=False)[0]
    prompt_text = build_prompt_text(processor)

    def load_base_fp32_aligner():
        b = AutoVLMModel.from_pretrained(
            model_path, torch_dtype=torch.bfloat16, attn_implementation="sdpa", device_map="cuda", trust_remote_code=True
        )
        vis = b.model.visual
        vis.merger.float()
        mts = ["merger"]
        if hasattr(vis, "deepstack_merger_list"):
            for i_m, m_l in enumerate(vis.deepstack_merger_list):
                m_l.float()
                mts.append(f"deepstack_merger_list.{i_m}")
        return b, mts

    def split_params(mdl):
        lp, vp = [], []
        for n, p in mdl.named_parameters():
            if p.requires_grad:
                p.data = p.data.float()
                if "merger" in n or "visual" in n:
                    vp.append(p)
                else:
                    lp.append(p)
        return lp, vp

    @torch.no_grad()
    def score_views_bs1(mdl, views: List[Image.Image]) -> float:
        inp = processor(text=[prompt_text], images=[views], padding=True, return_tensors="pt").to("cuda", non_blocking=True)
        with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            last = mdl(**inp, use_cache=False, logits_to_keep=1).logits[:, -1, :].float()
        return float((last[0, fake_id] - last[0, real_id]).item())

    @torch.no_grad()
    def eval_as_monitor_bs1(mdl, tag: str) -> Dict[str, Any]:
        mdl.eval()
        s_orig, s_256 = {}, {}
        for it in tqdm(as_mon, desc=f"AS-200 orig bs=1 ({tag})", leave=False):
            v_o = render_p8_color3view_with_256aug(
                it["native_path"], it["pm832_lb_path"], it["raw_box"], it["orig_w"], it["orig_h"], degrade_256=False
            )
            s_orig[it["key"]] = score_views_bs1(mdl, v_o)
        for it in tqdm(as_mon, desc=f"AS-200 @256 bs=1 ({tag})", leave=False):
            v_s = render_p8_color3view_with_256aug(
                it["native_path"], it["pm832_lb_path"], it["raw_box"], it["orig_w"], it["orig_h"], degrade_256=True
            )
            s_256[it["key"]] = score_views_bs1(mdl, v_s)
        mdl.train()

        def _summ(smap):
            ys = [int(x["gt_fake"]) for x in as_mon]
            zs = [smap[x["key"]] for x in as_mon]
            ya, za = np.asarray(ys), np.asarray(zs)
            aw_y, aw_z = [], []
            for x in as_mon:
                if ((x["a"] + x["b"]) > 0.0) != bool(x["gt_fake"]):
                    aw_y.append(int(x["gt_fake"]))
                    aw_z.append(smap[x["key"]])
            da = safe_auc(ys, zs) or 0.0
            aa = safe_auc(aw_y, aw_z) or 0.0
            return {
                "dis_auc": round(da, 4),
                "aw_auc": round(aa, 4),
                "sel": round(0.5 * da + 0.5 * aa, 4),
                "z_mean": round(float(za.mean()), 3),
                "z_au": round(float(za[ya == 0].mean()), 3),
                "z_tp": round(float(za[ya == 1].mean()), 3),
                "z_std": round(float(za.std()), 3),
            }

        mo = _summ(s_orig)
        m2 = _summ(s_256)
        race = round(0.7 * mo["sel"] + 0.3 * m2["sel"], 4)
        return {
            "tag": tag,
            "race_score": race,
            "orig": mo,
            "at256": m2,
            "ref4_orig": {as_mon[i]["key"]: s_orig[as_mon[i]["key"]] for i in range(4)},
        }

    def build_stratified_order(n_steps: int, seed_offset: int) -> List[int]:
        rng = random.Random(args.seed + seed_offset)
        cells = {(ds, g): [] for ds in ds_list for g in (False, True)}
        for i, r in enumerate(train_items):
            cells[(r["dataset"], bool(r["gt_fake"]))].append(i)
        for k in cells:
            rng.shuffle(cells[k])
        ptrs = {k: 0 for k in cells}
        order = []
        cell_keys = sorted(cells.keys())
        need = n_steps * args.grad_accum
        while len(order) < need:
            for k in cell_keys:
                lst = cells[k]
                if ptrs[k] >= len(lst):
                    rng.shuffle(lst)
                    ptrs[k] = 0
                order.append(lst[ptrs[k]])
                ptrs[k] += 1
                if len(order) >= need:
                    break
        return order

    def forward_train_one(mdl, r: Dict[str, Any], degrade_256: bool) -> torch.Tensor:
        imgs = render_p8_color3view_with_256aug(
            r["native_path"], r["pm832_lb_path"], r.get("raw_box_xyxy"),
            int(r["orig_w"]), int(r["orig_h"]), degrade_256=degrade_256, canvas_size=832,
        )
        inp = processor(text=[prompt_text], images=[imgs], padding=True, return_tensors="pt").to("cuda", non_blocking=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            logits = mdl(**inp, use_cache=False, logits_to_keep=1).logits[:, -1, :].float()
        return logits[0, fake_id] - logits[0, real_id]

    # ================== STAGE A: Direct BCE (102 steps, p256=0.25) ==================
    base, modules_to_save = load_base_fp32_aligner()
    n_blocks = len(base.model.visual.blocks)
    top_ids = "|".join(str(i) for i in range(max(0, n_blocks - 2), n_blocks))
    llm_regex = r"model\.language_model\.layers\.\d+\.(self_attn\.(q_proj|k_proj|v_proj|o_proj)|mlp\.(gate_proj|up_proj|down_proj))$"
    vit_regex = rf"model\.visual\.blocks\.({top_ids})\.(attn\.(qkv|proj)|mlp\.linear_fc[12])$"
    lcfg = LoraConfig(
        r=16, lora_alpha=32, lora_dropout=0.05, bias="none",
        target_modules=f"({llm_regex})|({vit_regex})",
        modules_to_save=modules_to_save,
    )
    model = get_peft_model(base, lcfg)
    model.enable_input_require_grads()
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    llm_params, vis_params = split_params(model)
    opt_a = torch.optim.AdamW([
        {"params": llm_params, "lr": args.lr_llm_a, "weight_decay": args.weight_decay},
        {"params": vis_params, "lr": args.lr_vis_a, "weight_decay": args.weight_decay},
    ], betas=(0.9, 0.95))

    order_a = build_stratified_order(args.stageA_steps, seed_offset=0)
    aug_rng_a = random.Random(args.seed + 1001)
    n_256_a = 0
    stage_a_hist = []

    model.train()
    opt_a.zero_grad(set_to_none=True)
    step = 0
    win_loss, win_z = 0.0, []
    for pos, tidx in enumerate(tqdm(order_a, desc=f"A2+ Stage A Direct ({args.stageA_steps} steps, p256={args.p256_a})")):
        r = train_items[tidx]
        w_i = float(w_tr[tidx])
        do_256 = aug_rng_a.random() < args.p256_a
        if do_256:
            n_256_a += 1
        y_t = torch.tensor(1.0 if r["gt_fake"] else 0.0, device="cuda", dtype=torch.float32)
        zv = forward_train_one(model, r, degrade_256=do_256)
        loss = (w_i * F.binary_cross_entropy_with_logits(zv, y_t)) / float(args.grad_accum)
        if not torch.isfinite(loss):
            raise RuntimeError(f"Non-finite loss at Stage A pos={pos}!")
        loss.backward()
        win_loss += float(loss.item())
        win_z.append(float(zv.detach().item()))

        if (pos + 1) % args.grad_accum == 0:
            step += 1
            if step <= 8:
                sc = step / 8.0
            else:
                prog = (step - 8) / max(1, args.stageA_steps - 8)
                sc = 0.15 + 0.85 * 0.5 * (1.0 + math.cos(math.pi * prog))
            opt_a.param_groups[0]["lr"] = args.lr_llm_a * sc
            opt_a.param_groups[1]["lr"] = args.lr_vis_a * sc
            torch.nn.utils.clip_grad_norm_(llm_params + vis_params, 1.0)
            opt_a.step()
            opt_a.zero_grad(set_to_none=True)
            if step % 17 == 0 or step == args.stageA_steps:
                pk = torch.cuda.max_memory_allocated() / (1024 ** 3)
                print(
                    f"  [Stage A step {step:3d}/{args.stageA_steps}] loss={win_loss:.4f} "
                    f"z_mean={np.mean(win_z):+.3f} z_std={np.std(win_z):.3f} n_256={n_256_a}/{pos+1} peak={pk:.2f}GiB",
                    flush=True,
                )
            win_loss, win_z = 0.0, []

            if step == args.stageA_steps:
                ckpt_p = out_dir / f"stageA_step{step}"
                model.save_pretrained(str(ckpt_p))
                st = eval_as_monitor_bs1(model, f"stageA_step{step}")
                st["ckpt"] = str(ckpt_p)
                stage_a_hist.append(st)
                print(
                    f"  [LOSO AS-200 bs=1] {st['tag']}: RACE={st['race_score']:.4f} | "
                    f"orig={st['orig']['sel']:.4f}(dis={st['orig']['dis_auc']:.4f},aw={st['orig']['aw_auc']:.4f},z={st['orig']['z_mean']:+.2f}) | "
                    f"@256={st['at256']['sel']:.4f}(dis={st['at256']['dis_auc']:.4f},aw={st['at256']['aw_auc']:.4f},z={st['at256']['z_mean']:+.2f})",
                    flush=True,
                )

    best_a = stage_a_hist[-1]
    del model, base, opt_a
    gc.collect()
    torch.cuda.empty_cache()

    if best_a["orig"]["sel"] < 0.810:
        print(f"[EARLY STOP COLLAPSE] Stage A-102 orig sel={best_a['orig']['sel']:.4f} < 0.810 -> Abort and keep locked v5.1!", flush=True)
        shutil.rmtree(best_a["ckpt"], ignore_errors=True)
        save_json(out_dir / "a2plus_report.json", {"verdict": "EARLY_STOP_KEEP_V51", "stage_a_hist": [{k: v for k, v in x.items() if k != "ref4_orig"} for x in stage_a_hist]})
        return

    # ================== STAGE B: BARF Joint (24 steps, p256=0.15 anti-forgetting) ==================
    base_b, _ = load_base_fp32_aligner()
    model_b = PeftModel.from_pretrained(base_b, best_a["ckpt"], is_trainable=True)
    model_b.enable_input_require_grads()
    model_b.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    llm_b, vis_b = split_params(model_b)
    assert len(llm_b) > 0 and len(vis_b) > 0
    opt_b = torch.optim.AdamW([
        {"params": llm_b, "lr": args.lr_llm_b, "weight_decay": args.weight_decay},
        {"params": vis_b, "lr": args.lr_vis_b, "weight_decay": args.weight_decay},
    ], betas=(0.9, 0.95))

    order_b = build_stratified_order(args.stageB_steps, seed_offset=100)
    aug_rng_b = random.Random(args.seed + 2002)
    eval_points_b = {12, args.stageB_steps}
    n_256_b = 0
    stage_b_hist = []

    model_b.train()
    opt_b.zero_grad(set_to_none=True)
    step_b = 0
    win_loss, win_z = 0.0, []
    for pos, tidx in enumerate(tqdm(order_b, desc=f"A2+ Stage B BARF Joint ({args.stageB_steps} steps, p256={args.p256_b})")):
        r = train_items[tidx]
        w_i = float(w_tr[tidx])
        do_256 = aug_rng_b.random() < args.p256_b
        if do_256:
            n_256_b += 1
        y_t = torch.tensor(1.0 if r["gt_fake"] else 0.0, device="cuda", dtype=torch.float32)
        zv = forward_train_one(model_b, r, degrade_256=do_256)
        l_dir = F.binary_cross_entropy_with_logits(zv, y_t)
        z_fin = barf_fuse_torch(float(r["a"]), float(r["b"]), zv, delta_max=0.65, temp=2.5, kappa=0.6, beta=1.5)
        l_res = F.binary_cross_entropy_with_logits(z_fin, y_t)
        l_mag = 0.015 * (F.relu(zv.abs() - 4.0) ** 2)
        loss = (w_i * (l_dir + 0.5 * l_res + l_mag)) / float(args.grad_accum)
        if not torch.isfinite(loss):
            raise RuntimeError(f"Non-finite loss at Stage B pos={pos}!")
        loss.backward()
        win_loss += float(loss.item())
        win_z.append(float(zv.detach().item()))

        if (pos + 1) % args.grad_accum == 0:
            step_b += 1
            if step_b <= 4:
                sc = step_b / 4.0
            else:
                prog = (step_b - 4) / max(1, args.stageB_steps - 4)
                sc = 0.20 + 0.80 * 0.5 * (1.0 + math.cos(math.pi * prog))
            opt_b.param_groups[0]["lr"] = args.lr_llm_b * sc
            opt_b.param_groups[1]["lr"] = args.lr_vis_b * sc
            torch.nn.utils.clip_grad_norm_(llm_b + vis_b, 1.0)
            opt_b.step()
            opt_b.zero_grad(set_to_none=True)
            if step_b in eval_points_b:
                print(
                    f"  [Stage B step {step_b:2d}/{args.stageB_steps}] loss={win_loss:.4f} "
                    f"z_mean={np.mean(win_z):+.3f} z_std={np.std(win_z):.3f} n_256={n_256_b}/{pos+1}",
                    flush=True,
                )
                ckpt_p = out_dir / f"stageB_step{step_b}"
                model_b.save_pretrained(str(ckpt_p))
                st = eval_as_monitor_bs1(model_b, f"stageB_step{step_b}")
                st["ckpt"] = str(ckpt_p)
                stage_b_hist.append(st)
                print(
                    f"  [LOSO AS-200 bs=1] {st['tag']}: RACE={st['race_score']:.4f} | "
                    f"orig={st['orig']['sel']:.4f}(dis={st['orig']['dis_auc']:.4f},aw={st['orig']['aw_auc']:.4f},z={st['orig']['z_mean']:+.2f}) | "
                    f"@256={st['at256']['sel']:.4f}(dis={st['at256']['dis_auc']:.4f},aw={st['at256']['aw_auc']:.4f},z={st['at256']['z_mean']:+.2f})",
                    flush=True,
                )
            win_loss, win_z = 0.0, []

    all_cands = [best_a] + stage_b_hist
    winner = max(all_cands, key=lambda x: x["race_score"])
    print(f"\n[A2+ EXTERNAL LOSO WINNER] {winner['tag']} (RACE={winner['race_score']:.4f}, orig={winner['orig']['sel']:.4f}, @256={winner['at256']['sel']:.4f})", flush=True)

    ref4 = winner["ref4_orig"]
    del model_b, base_b, opt_b
    gc.collect()
    torch.cuda.empty_cache()

    # Delete non-winner checkpoints immediately to keep disk lean
    for st in all_cands:
        if st["tag"] != winner["tag"]:
            shutil.rmtree(st["ckpt"], ignore_errors=True)

    # ================== RELOAD WINNER + PARITY + FULL 5-SUITE bs=1 EVAL + DUAL CF ==================
    base_e, _ = load_base_fp32_aligner()
    model_e = PeftModel.from_pretrained(base_e, winner["ckpt"]).eval()

    # Reload parity & bs=1 determinism check on 4 items
    rel_diffs, det_diffs = [], []
    for it in as_mon[:4]:
        v_o = render_p8_color3view_with_256aug(
            it["native_path"], it["pm832_lb_path"], it["raw_box"], it["orig_w"], it["orig_h"], degrade_256=False
        )
        z1 = score_views_bs1(model_e, v_o)
        z2 = score_views_bs1(model_e, v_o)
        rel_diffs.append(abs(z1 - ref4[it["key"]]))
        det_diffs.append(abs(z1 - z2))
    print(f"[PARITY CHECK] fp32_reload max|dz| = {max(rel_diffs):.6f} | bs=1 repeat max|dz| = {max(det_diffs):.6f}", flush=True)
    assert max(rel_diffs) < 1e-4, f"fp32 reload parity failed: {max(rel_diffs)}"

    # Score ALL 1,935 orig CB-CBC v2 disagreements across all 5 suites (eval path 100% identical to v5.1!)
    z_map_raw: Dict[str, float] = {}
    z_map: Dict[str, float] = {}
    for it in tqdm(eval_items, desc=f"A2+ Full 5-Suite bs=1 ({winner['tag']}, n={len(eval_items)})"):
        v_o = render_p8_color3view_with_256aug(
            it["native_path"], it["pm832_lb_path"], it["raw_box"], it["orig_w"], it["orig_h"], degrade_256=False
        )
        zv = score_views_bs1(model_e, v_o)
        z_map_raw[it["key"]] = zv
        z_map[it["key"]] = round(zv, 5)

    # Counterfactual 1: SID-P1 50 Native Rectangular AU Rect->Sq (exact same 50 images as step7b_v51_cf_control.py!)
    rect_au_50 = sorted(
        [r for r in sid_man.values() if (not r["gt_fake"]) and int(r["orig_w"]) != int(r["orig_h"])],
        key=lambda x: int(x["idx"]),
    )[:50]
    assert len(rect_au_50) == 50
    assert_blind_allowlist([r["native_path"] for r in rect_au_50])

    cf_z_rect, cf_z_sq = [], []
    for r in tqdm(rect_au_50, desc="A2+ SID-P1 50-AU Rect->Sq CF"):
        ow, oh = int(r["orig_w"]), int(r["orig_h"])
        pm_valid = unletterbox_pm832(r["pm832_lb_path"], ow, oh)
        pm_full = cv2.resize(pm_valid, (ow, oh), interpolation=cv2.INTER_LINEAR)
        s_sq = min(ow, oh)
        ox, oy = (ow - s_sq) // 2, (oh - s_sq) // 2
        crop_s = max(128, int(round(0.50 * s_sq)))
        cx1 = max(ox, min(ox + s_sq - crop_s, ((ox + (s_sq - crop_s) // 2) // 8) * 8))
        cy1 = max(oy, min(oy + s_sq - crop_s, ((oy + (s_sq - crop_s) // 2) // 8) * 8))
        crop_rect = [cx1, cy1, cx1 + crop_s, cy1 + crop_s]
        crop_sq = [cx1 - ox, cy1 - oy, cx1 - ox + crop_s, cy1 - oy + crop_s]
        with Image.open(r["native_path"]) as im_raw:
            im_rect = im_raw.convert("RGB")
            im_sq = im_rect.crop((ox, oy, ox + s_sq, oy + s_sq))
        pm_sq = pm_full[oy : oy + s_sq, ox : ox + s_sq]
        cf_z_rect.append(score_views_bs1(model_e, render_p8_from_pil_and_pm(im_rect, pm_full, crop_rect, 832)))
        cf_z_sq.append(score_views_bs1(model_e, render_p8_from_pil_and_pm(im_sq, pm_sq, crop_sq, 832)))

    del model_e, base_e, processor
    gc.collect()
    torch.cuda.empty_cache()

    cf_mean_diff = float(np.mean(np.asarray(cf_z_sq) - np.asarray(cf_z_rect)))
    cf_auc = safe_auc([0] * 50 + [1] * 50, cf_z_rect + cf_z_sq) or 0.5
    cf_p1_pass = (abs(cf_mean_diff) <= 0.25) and (abs(cf_auc - 0.50) <= 0.06)

    # Counterfactual 2: SID-P2 AU log_area correlation
    p2_la, p2_z = [], []
    for r in orig_suites["eval_sid_p2"]:
        if r["dis"] and not r["gt_fake"]:
            m = sid_man[int(r["idx"])]
            p2_la.append(math.log10(max(1.0, float(int(m["orig_w"]) * int(m["orig_h"])))))
            p2_z.append(z_map_raw[f"eval_sid_p2:{r['idx']}_{int(r['rp'])}"])
    corr_au_p2 = pearson_corr(p2_la, p2_z)
    cf_p2_pass = (corr_au_p2 is not None) and (abs(corr_au_p2) <= 0.15)
    both_cf_pass = cf_p1_pass and cf_p2_pass

    print(
        f"\n[A2+ DUAL COUNTERFACTUALS] "
        f"SID-P2 corr_au={corr_au_p2} ({'PASS' if cf_p2_pass else 'FAIL'}) | "
        f"SID-P1 50-AU rect->sq: mean={cf_mean_diff:+.4f}, AUC={cf_auc:.4f} ({'PASS' if cf_p1_pass else 'FAIL'})",
        flush=True,
    )

    # Disagreement diagnostics (especially CocoGlide bias check!)
    diag = {}
    for label, sn, filt in [
        ("Classic-7 ALL", "eval_classic7", lambda r: True),
        ("Classic-7 rp=1", "eval_classic7", lambda r: r["rp"]),
        ("Classic-7 rp=0", "eval_classic7", lambda r: not r["rp"]),
        ("  CocoGlide (376)", "eval_classic7", lambda r: r["dataset"] == "cocoglide"),
        ("  DSO", "eval_classic7", lambda r: r["dataset"] == "dso"),
        ("  Korus", "eval_classic7", lambda r: r["dataset"] == "korus"),
        ("  Coverage", "eval_classic7", lambda r: r["dataset"] == "coverage"),
        ("  CASIA1", "eval_classic7", lambda r: r["dataset"] == "casia1"),
        ("  ITW", "eval_classic7", lambda r: r["dataset"] == "in_the_wild"),
        ("AutoSplice ALL (581)", "eval_autosplice", lambda r: True),
        ("SID-P1 ALL (149)", "eval_sid_p1", lambda r: True),
        ("SID-P2 ALL (168)", "eval_sid_p2", lambda r: True),
        ("GRIP ALL (40)", "eval_grip", lambda r: True),
    ]:
        sub = [r for r in orig_suites[sn] if r["dis"] and filt(r)]
        y = [int(bool(r["gt_fake"])) for r in sub]
        zs = [z_map_raw[f"{sn}:{r['idx']}_{int(r['rp'])}"] for r in sub]
        ya, za = np.asarray(y), np.asarray(zs)
        auc = safe_auc(y, zs)
        au_m = float(za[ya == 0].mean()) if (ya == 0).any() else float("nan")
        tp_m = float(za[ya == 1].mean()) if (ya == 1).any() else float("nan")
        diag[label.strip()] = {
            "n": len(sub), "auc": round(auc, 4) if auc is not None else None,
            "mean": round(float(za.mean()), 3), "au": round(au_m, 3) if not math.isnan(au_m) else None,
            "tp": round(tp_m, 3) if not math.isnan(tp_m) else None, "std": round(float(za.std()), 3),
        }
        print(f"  [DisDiag {label:20s}] n={len(sub):4d} AUC={auc if auc else float('nan'):.4f} mean={za.mean():+.2f}(AU={au_m:+.2f}/TP={tp_m:+.2f}) std={za.std():.2f}", flush=True)

    # Full 5-suite scorecard under frozen 1-sigma CG-BARF vs locked v5.1
    p8_dir = PROBE_ROOT / "p8_v26_color3view_2ep"
    p8_z_map = dict(json.loads((p8_dir / "p8_v26_full5_scorecard.json").read_text())["z_map"])
    p8_z_map.update(json.loads((p8_dir / "p8_bugfix_verify.json").read_text())["new_scores"])
    sig_p8 = float(np.std([float(p8_z_map[f"eval_autosplice:{r['idx']}_{int(r['rp'])}"]) for r in orig_suites["eval_autosplice"] if r["dis"]]))
    sig_a2 = float(np.std([float(z_map_raw[f"eval_autosplice:{r['idx']}_{int(r['rp'])}"]) for r in orig_suites["eval_autosplice"] if r["dis"]]))

    def _eval_full(smap, sig):
        res = {sn: eval_rows_cgbarf(rows, smap, sn, sig, active=True, min_abs_z_sum=0.03) for sn, rows in orig_suites.items()}
        f9 = (4148 * res["eval_classic7"]["w_acc"] + 1440 * NIST16_FIXED_ACC + 20000 * res["eval_sid_p1"]["w_acc"]) / 25588.0
        res["full9_p1_est"] = round(f9, 4)
        res["sigma_as"] = round(sig, 5)
        return res

    res_v51 = _eval_full(p8_z_map, sig_p8)
    res_a2 = _eval_full(z_map_raw, sig_a2)

    # Exact counts on CocoGlide (n=1024) and ITW (n=201)
    cg_correct_a2 = int(round(res_a2["eval_classic7"]["per_ds"]["cocoglide"]["acc"] * 1024))
    itw_correct_a2 = int(round(res_a2["eval_classic7"]["per_ds"]["in_the_wild"]["acc"] * 201))
    cg_correct_v51 = int(round(res_v51["eval_classic7"]["per_ds"]["cocoglide"]["acc"] * 1024))
    itw_correct_v51 = int(round(res_v51["eval_classic7"]["per_ds"]["in_the_wild"]["acc"] * 201))

    print(f"\n================ [A2+ vs LOCKED v5.1 FULL 5-SUITE SCORECARD] (sigma_AS: v5.1={sig_p8:.4f}, A2+={sig_a2:.4f}) ================")
    print(f"{'Model':18s} | {'GRIP':>6s} | {'C7':>6s} | {'NC1':>6s} | {'C6_AUC':>6s} | {'FPR':>5s} | {'CAS1':>6s} | {'COV':>6s} | {'COL':>6s} | {'CG(n)':>11s} | {'KOR':>6s} | {'DSO':>5s} | {'ITW(n)':>11s} | {'AS_ACC/AUC':>13s} | {'P1_ACC/AUC':>13s} | {'P2_ACC/AUC':>13s} | {'Full9':>6s}")
    for lbl, r, cgn, itwn in (("v5.1_locked_P8", res_v51, cg_correct_v51, itw_correct_v51), ("A2+_p8_256aug", res_a2, cg_correct_a2, itw_correct_a2)):
        gr, c7, am, p1, p2 = r["eval_grip"], r["eval_classic7"], r["eval_autosplice"], r["eval_sid_p1"], r["eval_sid_p2"]
        pd = c7["per_ds"]
        print(
            f"{lbl:18s} | {gr['w_acc']*100:5.2f}% | {c7['w_acc']*100:5.2f}% | {c7['nc1_acc']*100:5.2f}% | "
            f"{c7['macro_auroc']:6.4f} | {c7['macro_fpr']*100:4.1f}% | "
            f"{pd['casia1']['acc']*100:5.2f}% | {pd['coverage']['acc']*100:5.2f}% | {pd['columbia']['acc']*100:5.2f}% | "
            f"{pd['cocoglide']['acc']*100:5.2f}%({cgn:3d}) | {pd['korus']['acc']*100:5.2f}% | {pd['dso']['acc']*100:4.1f}% | "
            f"{pd['in_the_wild']['acc']*100:5.2f}%({itwn:3d}) | "
            f"{am['w_acc']*100:5.2f}%/{am['macro_auroc']:.4f} | {p1['w_acc']*100:5.2f}%/{p1['macro_auroc']:.4f} | "
            f"{p2['w_acc']*100:5.2f}%/{p2['macro_auroc']:.4f} | {r['full9_p1_est']*100:5.2f}%",
            flush=True,
        )

    # Pre-registered replacement checks (Neon Section 4)
    c7 = res_a2["eval_classic7"]
    pd = c7["per_ds"]
    p1 = res_a2["eval_sid_p1"]
    checks = {
        "cocoglide_ge_804_of_1024": cg_correct_a2 >= 804,
        "casia1_gt_fvcr_91.80": pd["casia1"]["acc"] > 0.9180,
        "coverage_gt_fvcr_78.00": pd["coverage"]["acc"] > 0.7800,
        "korus_gt_fvcr_69.09": pd["korus"]["acc"] > 0.6909,
        "dso_gt_fvcr_85.50": pd["dso"]["acc"] > 0.8550,
        "columbia_gt_fvcr_89.53": pd["columbia"]["acc"] > 0.8953,
        "itw_ge_191_of_201": itw_correct_a2 >= 191,
        "sid_p1_ge_86.00": p1["w_acc"] >= 0.8600 - 1e-9,
        "classic7_ge_87.20": c7["w_acc"] >= 0.8720 - 1e-9,
        "c6_auroc_ge_0.9145": c7["macro_auroc"] >= 0.9145 - 1e-9,
        "c6_fpr_le_11.0": c7["macro_fpr"] <= 0.1100 + 1e-9,
        "both_counterfactuals_pass": bool(both_cf_pass),
    }
    all_pass = all(checks.values())
    verdict = "PROMOTE_A2PLUS_8_OF_9_CHAMPION" if all_pass else "KEEP_V51_BASELINE"
    failed = [k for k, ok in checks.items() if not ok]
    print(f"\n[A2+ FINAL VERDICT] {verdict} (failed={failed})", flush=True)

    # Clean candidate adapter if NOT promoted (preserve report JSON for paper ablation)
    if not all_pass:
        shutil.rmtree(winner["ckpt"], ignore_errors=True)
        print(f"[CLEANUP] Removed non-promoted adapter {winner['ckpt']} (v5.1 stays locked).", flush=True)

    save_json(out_dir / "a2plus_report.json", {
        "wall_sec": round(time.time() - t0, 1),
        "verdict": verdict,
        "all_pass": bool(all_pass),
        "checks": checks,
        "failed_checks": failed,
        "args": vars(args),
        "winner": {k: v for k, v in winner.items() if k != "ref4_orig"},
        "stage_a_hist": [{k: v for k, v in x.items() if k != "ref4_orig"} for x in stage_a_hist],
        "stage_b_hist": [{k: v for k, v in x.items() if k != "ref4_orig"} for x in stage_b_hist],
        "parity": {"fp32_reload_max_dz": round(max(rel_diffs), 6), "bs1_repeat_max_dz": round(max(det_diffs), 6)},
        "counterfactuals": {
            "sid_p2_corr_au": corr_au_p2, "sid_p2_pass": bool(cf_p2_pass),
            "sid_p1_50au_rect_to_sq_mean_diff": round(cf_mean_diff, 5),
            "sid_p1_50au_rect_to_sq_auc": round(cf_auc, 5),
            "sid_p1_cf_pass": bool(cf_p1_pass),
        },
        "diagnostics": diag,
        "v51_scorecard": res_v51,
        "a2plus_scorecard": res_a2,
        "exact_counts": {"v51_cg": cg_correct_v51, "a2_cg": cg_correct_a2, "v51_itw": itw_correct_v51, "a2_itw": itw_correct_a2},
        "z_map": z_map,
    })
    print(f"[SAVED] {out_dir / 'a2plus_report.json'} in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()

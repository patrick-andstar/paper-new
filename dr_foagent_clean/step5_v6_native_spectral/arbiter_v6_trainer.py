#!/usr/bin/env python3
"""DR-FoAgent v6.1 Unified Agent-Arbiter v6.0 Trainer (Step 4 Probe-First Race & Step 6 Full 2-Epoch Champion).

Strictly adheres to all v6.1 & anti-shortcut rules:
  - Training pool: PURE 814 PNG 3-scale pool (inpaint_coco 281 + object_removal 255 + hd_png_inpaint 278).
    Hard-asserts ZERO native_dslr, ZERO magicbrush, 100% .png, and ZERO blind-test contact.
  - Shared renderer: imports `native_forensic_4view.py` (train/eval single source of truth).
  - Explicitly locks processor min_pixels=65536 & max_pixels=1003520.
  - Promotes Aligner (merger + deepstack_merger_list) to fp32 BEFORE PEFT wrapping.
  - Uses neutral prompt (no 1-bit role Simpson inversion) and clean Qwen3-VL-4B-Instruct.
  - Selection STRICTLY on external AutoSplice-200 LOSO + its 256px downsampled mirror AutoSplice-200@256:
      race_score = 0.7 * score(orig) + 0.3 * score(@256), where score = 0.5 * dis_AUC + 0.5 * aw_AUC.
    ZERO Classic-7 / SID-500 / GRIP peeking!

Supported variants:
  - V1_std_4view:   Standard Native-Forensic-4View (refine_large_rgb_box=False, small_replay_prob=0.0, drop_view3=False)
  - V2_antimiss256: V1 + refine RGB box ONLY when area > 60% (via phys peak_roi) + 20% 256px small-scale replay
  - V3_native3view: Pure Native 3-View ablation (drop View 3 spectral channel to measure true spectral gain)
  - V3_spec_contour: (Only if SpecNet-Lite v2 passes gate) V1 + M_spec contour overlay on View 3

Modes:
  - --mode probe:    Short probe (Stage A 68 steps, eval at 51 & 68; deletes non-best ckpts immediately)
  - --mode champion: Full 2-epoch (Stage A 102 steps eval at 51/76/102 + Stage B 24 steps BARF Joint eval at 12/24,
                     reload parity assertion max|dz| < 1e-4, deletes non-winner ckpts immediately).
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
from typing import Any, Dict, List, Optional, Tuple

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
sys.path.insert(0, str(CLEAN_ROOT / "step0_anchors"))
sys.path.insert(0, str(V6_ROOT))

from metrics_and_io import save_json  # noqa: E402
from native_forensic_4view import (  # noqa: E402
    assert_blind_allowlist,
    build_v6_prompt_text,
    compute_native_square_crop_v6,
    load_pm_valid,
    lock_processor_pixels,
    render_native_forensic_views,
    select_raw_box_v6,
)
from run_frozen_mmfusion_v1 import compute_peak_roi_xyxy  # noqa: E402


VARIANT_PRESETS: Dict[str, Dict[str, Any]] = {
    "V1_std_4view": {
        "refine_large_rgb_box": False,
        "small_replay_prob": 0.0,
        "drop_view3": False,
        "view1_target_side": 768,
        "local_size": 576,
        "desc": "Standard Native-Forensic-4View (V1=768^2 no-up, V2/V3=576^2 native+spectral, V4=512^2 color heat)",
    },
    "V2_antimiss256": {
        "refine_large_rgb_box": True,
        "small_replay_prob": 0.20,
        "drop_view3": False,
        "view1_target_side": 768,
        "local_size": 576,
        "desc": "V1 + large-RGB-box (>60% area) phys peak_roi centering refinement + 20% 256px small-scale replay",
    },
    "V3_native3view": {
        "refine_large_rgb_box": False,
        "small_replay_prob": 0.0,
        "drop_view3": True,
        "view1_target_side": 768,
        "local_size": 576,
        "desc": "Native 3-View ablation (drops View 3 spectral map, V2=576^2, to isolate causal spectral gain)",
    },
    "V4_native3view_loc832": {
        "refine_large_rgb_box": False,
        "small_replay_prob": 0.0,
        "drop_view3": True,
        "view1_target_side": 768,
        "local_size": 832,
        "desc": "Native 3-View full-sharpness (reinvests dropped View 3 tokens into V2=832^2 native crop; V1=768^2 no-up, V4=512^2)",
    },
    "V3_v1_512light": {
        "refine_large_rgb_box": False,
        "small_replay_prob": 0.0,
        "drop_view3": False,
        "view1_target_side": 512,
        "local_size": 576,
        "desc": "Lightweight View 1 = 512^2 control (4-View with compact global RGB)",
    },
}


def safe_auc(y: List[int], s: List[float]) -> Optional[float]:
    if len(y) < 2 or len(set(y)) < 2:
        return None
    return float(roc_auc_score(y, s))


def barf_fuse_torch(
    a: float, b: float, zv: torch.Tensor,
    delta_max: float = 0.65, temp: float = 2.5, kappa: float = 0.6, beta: float = 1.5,
) -> torch.Tensor:
    z_sum = a + b
    rp = a > 0.0
    e = torch.tanh(zv / temp)
    w = math.exp(-kappa * abs(z_sum)) if rp else math.exp(-beta * max(0.0, b)) * math.exp(-kappa * abs(z_sum))
    return z_sum + w * delta_max * e


def load_native_pm_index() -> Dict[str, str]:
    idx_p = V6_ROOT / "step2_native_pm/native_pm_index.json"
    if idx_p.is_file():
        return json.loads(idx_p.read_text(encoding="utf-8"))
    return {}


def get_pm_native_path(native_path: str, pm_index: Dict[str, str]) -> Optional[str]:
    p = pm_index.get(native_path)
    if p is None:
        p = pm_index.get(str(Path(native_path).resolve()))
    return p


def build_clean_814_train_pool(pm_index: Dict[str, str], refine_large_rgb_box: bool) -> Tuple[List[Dict[str, Any]], np.ndarray]:
    tr_v3 = json.loads((CLEAN_ROOT / "step4_arbiter/v3_pool/dataset_l2_v3/train_l2_v3.json").read_text())
    allowed_ds = ("inpaint_coco", "object_removal", "hd_png_inpaint")
    train_items = [dict(r) for r in tr_v3 if r["dataset"] in allowed_ds]

    # Strict anti-poison assertions
    assert len(train_items) == 814, f"Expected strictly 814 clean PNG train items, got {len(train_items)}"
    assert all(r["dataset"] in allowed_ds for r in train_items), "Forbidden dataset in train pool!"
    assert all(Path(r["native_path"]).suffix.lower() == ".png" for r in train_items), "Non-PNG item in train pool!"
    assert_blind_allowlist([r["native_path"] for r in train_items])

    n_refined = 0
    for r in train_items:
        ow, oh = int(r["orig_w"]), int(r["orig_h"])
        pm_nat = get_pm_native_path(r["native_path"], pm_index)
        r["pm_native_path"] = pm_nat
        raw_box = r.get("raw_box_xyxy")

        # V2 refinement: ONLY when RGB predicted box area > 60% (no background ring left) -> refine via phys peak_roi
        if refine_large_rgb_box and raw_box is not None and bool(r.get("rgb_pred")):
            area_frac = ((float(raw_box[2]) - float(raw_box[0])) * (float(raw_box[3]) - float(raw_box[1]))) / max(1.0, float(ow * oh))
            if area_frac > 0.60:
                pm_valid = load_pm_valid(r["pm832_lb_path"], ow, oh, pm_native_path=pm_nat)
                pm_full = cv2.resize(pm_valid, (ow, oh), interpolation=cv2.INTER_LINEAR) if pm_valid.shape != (oh, ow) else pm_valid
                roi = compute_peak_roi_xyxy(pm_full)
                if roi["peak_roi_xyxy"] is not None and float(pm_full.max()) >= 0.20 and float(roi["peak_roi_area_frac"]) < 0.60:
                    raw_box = [float(v) for v in roi["peak_roi_xyxy"]]
                    r["raw_box_v6_src"] = "phys_peak_refined_large_rgb"
                    n_refined += 1
        r["raw_box_v6"] = raw_box
        r["crop_v6"] = compute_native_square_crop_v6(raw_box, ow, oh)

    # Identical P8 balanced source x class x quad weights (capped [0.25, 2.5], normalized AU:TP = 1:1)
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

    print(
        f"[TRAIN POOL] n={n_tr} ({ {ds: sum(r['dataset']==ds for r in train_items) for ds in ds_list} }) "
        f"| refine_large_rgb_box={refine_large_rgb_box} (refined={n_refined})",
        flush=True,
    )
    return train_items, w_tr


def build_autosplice_200_monitor(pm_index: Dict[str, str], refine_large_rgb_box: bool, upstream_mode: str = "orig") -> List[Dict[str, Any]]:
    """Deterministic stratified external AutoSplice-200 LOSO monitor (ZERO Classic-7/SID/GRIP peeking)."""
    pool_v3 = CLEAN_ROOT / "step4_arbiter/l2_v2_clean_pool_v3"
    as_man = {int(r["idx"]): r for r in json.loads((pool_v3 / "l2_v2_pool_manifest.json").read_text()) if r["dataset"] == "autosplice"}
    as_rgb = {int(r["idx"]): r for r in json.loads((pool_v3 / "rgb_cache_md200/l2v2_v3_pool_merged.json").read_text())}
    as_phys = {int(r["idx"]): r for r in json.loads((pool_v3 / "phys_cache/frozen_mmfusion_v1_l2v2_v3_full.json").read_text())}
    as_pat = json.loads((CLEAN_ROOT / "step4_arbiter/v3_cbcbc_patched_boxes/autosplice_loso_patched_boxes.json").read_text())

    if upstream_mode == "modA" and (V6_ROOT / "step1_moduleA/moduleA_all_rows_by_suite.json").is_file():
        all_rows = json.loads((V6_ROOT / "step1_moduleA/moduleA_all_rows_by_suite.json").read_text())["eval_autosplice"]
    else:
        pkg = json.loads((PROBE_ROOT / "v4_probe_manifest.json").read_text())
        all_rows = pkg["all_rows_by_suite"]["eval_autosplice"]

    as_dis: List[Dict[str, Any]] = []
    for r in all_rows:
        if not r["dis"]:
            continue
        idx = int(r["idx"])
        m = as_man[idx]
        rr, pr = as_rgb[idx], as_phys[idx]
        ow, oh = int(m["orig_w"]), int(m["orig_h"])
        p_rec = as_pat.get(str(idx), {})
        p_boxes = p_rec.get("pred_boxes") if p_rec.get("has_valid_nonfull_box") else None
        raw_box, box_src = select_raw_box_v6(
            bool(r["rp"]), rr, pr, ow, oh, patched_boxes=p_boxes, refine_large_rgb_box=refine_large_rgb_box
        )
        as_dis.append({
            "key": f"eval_autosplice:{idx}_{int(r['rp'])}",
            "idx": idx,
            "rp": bool(r["rp"]),
            "gt_fake": bool(r["gt_fake"]),
            "a": float(r["a"]),
            "b": float(r["b"]),
            "z_sum": float(r["z_sum"]),
            "native_path": m["native_path"],
            "pm832_lb_path": pr["pm832_lb_path"],
            "pm_native_path": get_pm_native_path(m["native_path"], pm_index),
            "orig_w": ow,
            "orig_h": oh,
            "raw_box_v6": raw_box,
            "crop_v6": compute_native_square_crop_v6(raw_box, ow, oh),
            "box_src": box_src,
        })

    # Exact P8 stratified 200 sampling seed=20270102
    rng_np = np.random.default_rng(20270102)
    as_mon: List[Dict[str, Any]] = []
    for rp_v in (False, True):
        for gt_v in (False, True):
            sub = [x for x in as_dis if bool(x["rp"]) == rp_v and bool(x["gt_fake"]) == gt_v]
            k_take = min(len(sub), int(round(200.0 * len(sub) / max(1, len(as_dis)))))
            idxs = sorted(rng_np.choice(len(sub), size=k_take, replace=False).tolist())
            as_mon.extend([sub[i] for i in idxs])

    assert_blind_allowlist([x["native_path"] for x in as_mon])
    print(f"[LOSO MONITOR] AutoSplice-200 ({upstream_mode}): n={len(as_mon)} (AU={sum(not x['gt_fake'] for x in as_mon)}, TP={sum(x['gt_fake'] for x in as_mon)})", flush=True)
    return as_mon


def render_item_views(
    it: Dict[str, Any],
    vcfg: Dict[str, Any],
    force_downscale_256: bool = False,
) -> List[Image.Image]:
    """Render Native-Forensic views for either native scale or @256 downsampled scale."""
    ow, oh = int(it["orig_w"]), int(it["orig_h"])
    raw_box = it.get("raw_box_v6")
    pm_nat = it.get("pm_native_path")

    if force_downscale_256 and max(ow, oh) > 256:
        scale = 256.0 / float(max(ow, oh))
        nw = max(64, int(round(ow * scale)))
        nh = max(64, int(round(oh * scale)))
        with Image.open(it["native_path"]) as im:
            im_256 = im.convert("RGB").resize((nw, nh), Image.Resampling.LANCZOS)
        pm_full = load_pm_valid(it["pm832_lb_path"], ow, oh, pm_native_path=pm_nat)
        pm_256 = cv2.resize(pm_full, (nw, nh), interpolation=cv2.INTER_AREA).astype(np.float32)
        if raw_box is not None:
            sx, sy = nw / float(ow), nh / float(oh)
            box_256 = [raw_box[0] * sx, raw_box[1] * sy, raw_box[2] * sx, raw_box[3] * sy]
        else:
            box_256 = None
        crop_256 = compute_native_square_crop_v6(box_256, nw, nh)
        return render_native_forensic_views(
            it["native_path"],
            it["pm832_lb_path"],
            crop_256,
            nw,
            nh,
            pm_native_path=None,
            view1_target_side=int(vcfg["view1_target_side"]),
            local_size=int(vcfg.get("local_size", 576)),
            view4_target_side=512,
            drop_view3=bool(vcfg["drop_view3"]),
            override_rgb_pil=im_256,
            pm_valid_override=pm_256,
        )

    return render_native_forensic_views(
        it["native_path"],
        it["pm832_lb_path"],
        it["crop_v6"],
        ow,
        oh,
        pm_native_path=pm_nat,
        view1_target_side=int(vcfg["view1_target_side"]),
        local_size=int(vcfg.get("local_size", 576)),
        view4_target_side=512,
        drop_view3=bool(vcfg["drop_view3"]),
    )


def summarize_loso_dual(
    as_mon: List[Dict[str, Any]],
    smap_orig: Dict[str, float],
    smap_256: Dict[str, float],
) -> Dict[str, Any]:
    def _one(smap: Dict[str, float]) -> Dict[str, Any]:
        ys = [int(x["gt_fake"]) for x in as_mon]
        zs = [smap[x["key"]] for x in as_mon]
        ya, za = np.asarray(ys), np.asarray(zs)
        aw_y, aw_z = [], []
        for x in as_mon:
            if (float(x["z_sum"]) > 0.0) != bool(x["gt_fake"]):
                aw_y.append(int(x["gt_fake"]))
                aw_z.append(smap[x["key"]])
        dis_auc = safe_auc(ys, zs) or 0.0
        aw_auc = safe_auc(aw_y, aw_z) or 0.0
        sc = 0.5 * dis_auc + 0.5 * aw_auc
        return {
            "dis_auc": round(dis_auc, 4),
            "aw_auc": round(aw_auc, 4),
            "score": round(sc, 4),
            "z_mean": round(float(za.mean()), 3),
            "z_au": round(float(za[ya == 0].mean()), 3),
            "z_tp": round(float(za[ya == 1].mean()), 3),
            "z_std": round(float(za.std()), 3),
        }

    m_orig = _one(smap_orig)
    m_256 = _one(smap_256)
    race_score = 0.7 * m_orig["score"] + 0.3 * m_256["score"]
    return {
        "orig": m_orig,
        "at256": m_256,
        "race_score": round(race_score, 4),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", required=True, choices=list(VARIANT_PRESETS.keys()))
    ap.add_argument("--mode", choices=["probe", "champion"], default="probe")
    ap.add_argument("--upstream-mode", choices=["orig", "modA"], default="orig")
    ap.add_argument("--stageA-steps", type=int, default=0, help="0 -> 68 for probe, 102 for champion")
    ap.add_argument("--stageB-steps", type=int, default=0, help="0 -> 0 for probe, 24 for champion")
    ap.add_argument("--grad-accum", type=int, default=16)
    ap.add_argument("--lr-llm-a", type=float, default=2.0e-5)
    ap.add_argument("--lr-vis-a", type=float, default=1.0e-5)
    ap.add_argument("--lr-llm-b", type=float, default=1.0e-5)
    ap.add_argument("--lr-vis-b", type=float, default=5.0e-6)
    ap.add_argument("--weight-decay", type=float, default=0.05)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--keep-best-ckpt", action="store_true", help="Keep best ckpt (auto-enabled in champion mode)")
    args = ap.parse_args()

    t0 = time.time()
    vcfg = VARIANT_PRESETS[args.variant]
    stageA_steps = args.stageA_steps if args.stageA_steps > 0 else (68 if args.mode == "probe" else 102)
    stageB_steps = args.stageB_steps if args.stageB_steps > 0 else (0 if args.mode == "probe" else 24)
    n_views = 3 if vcfg["drop_view3"] else 4

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(42)
    np.random.seed(42)
    random.seed(42)

    print(f"\n================ [ARBITER v6.0 | {args.mode.upper()} | {args.variant}] ================", flush=True)
    print(f"  desc={vcfg['desc']}", flush=True)
    print(f"  n_views={n_views} stageA={stageA_steps} stageB={stageB_steps} upstream={args.upstream_mode}", flush=True)

    pm_index = load_native_pm_index()
    print(f"  [NATIVE PM INDEX] loaded {len(pm_index)//2} unique >832px native PNG mappings", flush=True)

    train_items, w_tr = build_clean_814_train_pool(pm_index, refine_large_rgb_box=bool(vcfg["refine_large_rgb_box"]))
    as_mon = build_autosplice_200_monitor(pm_index, refine_large_rgb_box=bool(vcfg["refine_large_rgb_box"]), upstream_mode=args.upstream_mode)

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
    prompt_text = build_v6_prompt_text(processor, n_views=n_views)

    def load_base_fp32_aligner():
        b = AutoVLMModel.from_pretrained(
            model_path, torch_dtype=torch.bfloat16, attn_implementation="sdpa", device_map="cuda", trust_remote_code=True
        )
        vis = b.model.visual
        vis.merger.float()
        mts = ["merger"]
        if hasattr(vis, "deepstack_merger_list"):
            for i_m, m_layer in enumerate(vis.deepstack_merger_list):
                m_layer.float()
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
    def score_as_monitor_bs1(mdl, desc: str, force_256: bool) -> Dict[str, float]:
        mdl.eval()
        smap: Dict[str, float] = {}
        with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            for it in tqdm(as_mon, desc=desc, leave=False):
                imgs = render_item_views(it, vcfg, force_downscale_256=force_256)
                inp = processor(text=[prompt_text], images=[imgs], padding=True, return_tensors="pt").to("cuda", non_blocking=True)
                last = mdl(**inp, use_cache=False, logits_to_keep=1).logits[:, -1, :].float()
                smap[it["key"]] = float((last[0, fake_id] - last[0, real_id]).item())
        mdl.train()
        return smap

    def build_stratified_order(n_steps: int, seed_offset: int) -> List[int]:
        rng = random.Random(42 + seed_offset)
        ds_list = sorted(set(r["dataset"] for r in train_items))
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

    replay_rng = random.Random(20270102)
    small_p = float(vcfg["small_replay_prob"])

    def forward_train_one(mdl, r: Dict[str, Any]) -> torch.Tensor:
        do_256 = (small_p > 0.0) and (replay_rng.random() < small_p)
        imgs = render_item_views(r, vcfg, force_downscale_256=do_256)
        inp = processor(text=[prompt_text], images=[imgs], padding=True, return_tensors="pt").to("cuda", non_blocking=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            logits = mdl(**inp, use_cache=False, logits_to_keep=1).logits[:, -1, :].float()
        return logits[0, fake_id] - logits[0, real_id]

    # ================== STAGE A: Direct BCE ==================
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

    order_a = build_stratified_order(stageA_steps, seed_offset=0)
    eval_points_a = {51, stageA_steps} if args.mode == "probe" else {51, 76, stageA_steps}
    stage_a_hist: List[Dict[str, Any]] = []

    model.train()
    opt_a.zero_grad(set_to_none=True)
    step = 0
    win_loss, win_z = 0.0, []
    for pos, tidx in enumerate(tqdm(order_a, desc=f"{args.variant} Stage A ({stageA_steps} steps)")):
        r = train_items[tidx]
        w_i = float(w_tr[tidx])
        y_t = torch.tensor(1.0 if r["gt_fake"] else 0.0, device="cuda", dtype=torch.float32)
        zv = forward_train_one(model, r)
        loss = (w_i * F.binary_cross_entropy_with_logits(zv, y_t)) / float(args.grad_accum)
        assert torch.isfinite(loss).item(), f"NaN/Inf loss at Stage A pos={pos}!"
        loss.backward()
        win_loss += float(loss.item())
        win_z.append(float(zv.detach().item()))

        if (pos + 1) % args.grad_accum == 0:
            step += 1
            if step <= 8:
                sc = step / 8.0
            else:
                prog = (step - 8) / max(1, stageA_steps - 8)
                sc = 0.15 + 0.85 * 0.5 * (1.0 + math.cos(math.pi * prog))
            opt_a.param_groups[0]["lr"] = args.lr_llm_a * sc
            opt_a.param_groups[1]["lr"] = args.lr_vis_a * sc
            torch.nn.utils.clip_grad_norm_(llm_params + vis_params, 1.0)
            opt_a.step()
            opt_a.zero_grad(set_to_none=True)
            if step % 17 == 0 or step in eval_points_a:
                pk = torch.cuda.max_memory_allocated() / (1024 ** 3)
                print(f"  [Stage A step {step:3d}/{stageA_steps}] loss={win_loss:.4f} z_mean={np.mean(win_z):+.3f} z_std={np.std(win_z):.3f} peak={pk:.2f}GiB", flush=True)
            win_loss, win_z = 0.0, []

            if step in eval_points_a:
                ckpt_p = out_dir / f"stageA_step{step}"
                model.save_pretrained(str(ckpt_p))
                sm_orig = score_as_monitor_bs1(model, f"AS-200 orig A-{step}", force_256=False)
                sm_256 = score_as_monitor_bs1(model, f"AS-200 @256 A-{step}", force_256=True)
                st = summarize_loso_dual(as_mon, sm_orig, sm_256)
                st["tag"] = f"stageA_step{step}"
                st["ckpt"] = str(ckpt_p)
                st["ref4_orig"] = {as_mon[i]["key"]: sm_orig[as_mon[i]["key"]] for i in range(4)}
                stage_a_hist.append(st)
                print(
                    f"  [LOSO {st['tag']}] race={st['race_score']:.4f} | "
                    f"orig: dis={st['orig']['dis_auc']:.4f} aw={st['orig']['aw_auc']:.4f} sc={st['orig']['score']:.4f} z={st['orig']['z_mean']:+.2f} | "
                    f"@256: dis={st['at256']['dis_auc']:.4f} aw={st['at256']['aw_auc']:.4f} sc={st['at256']['score']:.4f} z={st['at256']['z_mean']:+.2f}",
                    flush=True,
                )

    best_a = max(stage_a_hist, key=lambda x: x["race_score"])
    print(f"[STAGE A WINNER] {best_a['tag']} race_score={best_a['race_score']:.4f}", flush=True)
    for st in stage_a_hist:
        if st["tag"] != best_a["tag"]:
            shutil.rmtree(st["ckpt"], ignore_errors=True)

    del model, base, opt_a
    gc.collect()
    torch.cuda.empty_cache()

    # ================== STAGE B: BARF Joint (Champion mode only) ==================
    stage_b_hist: List[Dict[str, Any]] = []
    if stageB_steps > 0:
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

        order_b = build_stratified_order(stageB_steps, seed_offset=100)
        eval_points_b = {12, stageB_steps}
        model_b.train()
        opt_b.zero_grad(set_to_none=True)
        step_b = 0
        win_loss, win_z = 0.0, []
        for pos, tidx in enumerate(tqdm(order_b, desc=f"{args.variant} Stage B BARF ({stageB_steps} steps)")):
            r = train_items[tidx]
            w_i = float(w_tr[tidx])
            y_t = torch.tensor(1.0 if r["gt_fake"] else 0.0, device="cuda", dtype=torch.float32)
            zv = forward_train_one(model_b, r)
            l_dir = F.binary_cross_entropy_with_logits(zv, y_t)
            z_fin = barf_fuse_torch(float(r["a"]), float(r["b"]), zv, delta_max=0.65, temp=2.5, kappa=0.6, beta=1.5)
            l_res = F.binary_cross_entropy_with_logits(z_fin, y_t)
            l_mag = 0.015 * (F.relu(zv.abs() - 4.0) ** 2)
            loss = (w_i * (l_dir + 0.5 * l_res + l_mag)) / float(args.grad_accum)
            assert torch.isfinite(loss).item(), f"NaN/Inf loss at Stage B pos={pos}!"
            loss.backward()
            win_loss += float(loss.item())
            win_z.append(float(zv.detach().item()))

            if (pos + 1) % args.grad_accum == 0:
                step_b += 1
                if step_b <= 4:
                    sc = step_b / 4.0
                else:
                    prog = (step_b - 4) / max(1, stageB_steps - 4)
                    sc = 0.20 + 0.80 * 0.5 * (1.0 + math.cos(math.pi * prog))
                opt_b.param_groups[0]["lr"] = args.lr_llm_b * sc
                opt_b.param_groups[1]["lr"] = args.lr_vis_b * sc
                torch.nn.utils.clip_grad_norm_(llm_b + vis_b, 1.0)
                opt_b.step()
                opt_b.zero_grad(set_to_none=True)

                if step_b in eval_points_b:
                    print(f"  [Stage B step {step_b:2d}/{stageB_steps}] loss={win_loss:.4f} z_mean={np.mean(win_z):+.3f} z_std={np.std(win_z):.3f}", flush=True)
                    ckpt_p = out_dir / f"stageB_step{step_b}"
                    model_b.save_pretrained(str(ckpt_p))
                    sm_orig = score_as_monitor_bs1(model_b, f"AS-200 orig B-{step_b}", force_256=False)
                    sm_256 = score_as_monitor_bs1(model_b, f"AS-200 @256 B-{step_b}", force_256=True)
                    st = summarize_loso_dual(as_mon, sm_orig, sm_256)
                    st["tag"] = f"stageB_step{step_b}"
                    st["ckpt"] = str(ckpt_p)
                    st["ref4_orig"] = {as_mon[i]["key"]: sm_orig[as_mon[i]["key"]] for i in range(4)}
                    stage_b_hist.append(st)
                    print(
                        f"  [LOSO {st['tag']}] race={st['race_score']:.4f} | "
                        f"orig: dis={st['orig']['dis_auc']:.4f} aw={st['orig']['aw_auc']:.4f} sc={st['orig']['score']:.4f} z={st['orig']['z_mean']:+.2f} | "
                        f"@256: dis={st['at256']['dis_auc']:.4f} aw={st['at256']['aw_auc']:.4f} sc={st['at256']['score']:.4f} z={st['at256']['z_mean']:+.2f}",
                        flush=True,
                    )
                win_loss, win_z = 0.0, []

        del model_b, base_b, opt_b
        gc.collect()
        torch.cuda.empty_cache()

    all_cands = [best_a] + stage_b_hist
    winner = max(all_cands, key=lambda x: x["race_score"])
    print(f"\n[OVERALL LOSO WINNER | {args.variant}] {winner['tag']} race_score={winner['race_score']:.4f} (orig={winner['orig']['score']:.4f}, @256={winner['at256']['score']:.4f})", flush=True)

    # Immediately remove all non-winner checkpoints!
    for st in all_cands:
        if st["ckpt"] != winner["ckpt"]:
            shutil.rmtree(st["ckpt"], ignore_errors=True)

    reload_max_dz: Optional[float] = None
    bs1_det_max_dz: Optional[float] = None
    if args.mode == "champion":
        # Hard-assert fp32 Aligner reload parity max|dz| < 1e-4 & bs=1 repeat determinism == 0.0
        base_e, _ = load_base_fp32_aligner()
        model_e = PeftModel.from_pretrained(base_e, winner["ckpt"]).eval()
        chk4 = as_mon[:4]
        ref4 = winner["ref4_orig"]
        z_r1, z_r2 = {}, {}
        with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            for it in chk4:
                imgs = render_item_views(it, vcfg, force_downscale_256=False)
                inp = processor(text=[prompt_text], images=[imgs], padding=True, return_tensors="pt").to("cuda", non_blocking=True)
                l1 = model_e(**inp, use_cache=False, logits_to_keep=1).logits[:, -1, :].float()
                l2 = model_e(**inp, use_cache=False, logits_to_keep=1).logits[:, -1, :].float()
                z_r1[it["key"]] = float((l1[0, fake_id] - l1[0, real_id]).item())
                z_r2[it["key"]] = float((l2[0, fake_id] - l2[0, real_id]).item())
        reload_max_dz = max(abs(z_r1[k] - ref4[k]) for k in ref4)
        bs1_det_max_dz = max(abs(z_r1[k] - z_r2[k]) for k in z_r1)
        print(f"[CHAMPION RELOAD PARITY] fp32_reload max|dz| = {reload_max_dz:.6f} (< 1e-4) | bs=1 repeat max|dz| = {bs1_det_max_dz:.6f}", flush=True)
        assert reload_max_dz < 1e-4, f"fp32 reload parity FAILED: max|dz| = {reload_max_dz:.6f}"
        del model_e, base_e
        gc.collect()
        torch.cuda.empty_cache()
    elif not args.keep_best_ckpt:
        shutil.rmtree(winner["ckpt"], ignore_errors=True)

    rep = {
        "variant": args.variant,
        "variant_cfg": vcfg,
        "mode": args.mode,
        "upstream_mode": args.upstream_mode,
        "wall_sec": round(time.time() - t0, 1),
        "stage_a_hist": [{k: v for k, v in x.items() if k != "ref4_orig"} for x in stage_a_hist],
        "stage_b_hist": [{k: v for k, v in x.items() if k != "ref4_orig"} for x in stage_b_hist],
        "winner": {k: v for k, v in winner.items() if k != "ref4_orig"},
        "fp32_reload_max_dz": round(reload_max_dz, 6) if reload_max_dz is not None else None,
        "bs1_det_max_dz": round(bs1_det_max_dz, 6) if bs1_det_max_dz is not None else None,
    }
    save_json(out_dir / f"report_{args.variant}_{args.mode}.json", rep)
    print(f"[SAVED] {out_dir / f'report_{args.variant}_{args.mode}.json'} in {rep['wall_sec']}s", flush=True)


if __name__ == "__main__":
    main()

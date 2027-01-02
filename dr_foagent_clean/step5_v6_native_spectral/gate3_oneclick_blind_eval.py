#!/usr/bin/env python3
"""DR-FoAgent Gate 3 (20,640 Untouched Blind Test) One-Click Production Script + Classic-7 Top-10 Dry-Run.

SAFETY LOCKS (STRICT):
  - Default mode is `--dry-run-c7-10`: ONLY touches the first 10 allowed Classic-7 images!
    NEVER reads, lists, stats, or accesses ANY NIST16 or SID-Set blind file or manifest.
  - Full Gate 3 execution (`--execute-full-blind`) requires BOTH `--execute-full-blind` AND
    `--i-confirm-unlock-gate3-blind-20640` after explicit human approval.
  - Disk-safe, resumable 4-stage pipeline for full Gate 3 (peak extra disk ~18 GB on 43 GB free -> >=23 GB free):
      Stage A : Frozen MMFusion v1 native inference (NIST16 top-20 AU stress test + full NIST16 1,440 & SID-Set 20,000)
      Stage B : Streaming 832x832 LANCZOS cache + locked `md_step200` single-turn eval:
                - NIST16 (1,440): reuses existing 832x832 PNG `img_832_path` (0 GB extra!)
                - SID-Set P1 (20,000, byte-identical to HF ForgeryVCR test zip: AU=JPEG q95, TP=PNG)
                - SID-Set P2 (20,000, clean symmetric PNG): reuses P1's 10,000 TP results & runs 10,000 AU PNG only!
                - Immediately deletes temporary 832 image caches after Stage C1 box patching completes (~18 GB freed!)
      Stage C : CB-CBC v2 (`d_min=2.3, pi_min_thresh=0.35`) + conditional 1-pass box patching for flipped rp=True
      Stage D : Deterministic `bs=1` champion Arbiter (`v5.1` P8 locked, SHA256-verified) + frozen 1-sigma CG-BARF
                (`min_abs_z_sum=0.03`) with exact crop-key deduplication across P1/P2 + full paper Table 1
                (9 columns F1/ACC/AUROC/FPR/FNR + Full-9 P1/P2 + Blind-20,640 + 2x2 ablation + std sensitivity).
"""

from __future__ import annotations

import argparse
import concurrent.futures
import gc
import hashlib
import json
import math
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
from PIL import Image, ImageFile
from sklearn.metrics import f1_score, roc_auc_score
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
sys.path.insert(0, str(CLEAN_ROOT / "step1_agent_rgb"))
sys.path.insert(0, str(CLEAN_ROOT / "step2_synergy_audit"))
sys.path.insert(0, str(CLEAN_ROOT / "step4_arbiter"))
sys.path.insert(0, str(PROBE_ROOT))
sys.path.insert(0, str(V6_ROOT))

from eval_routeA_end2end import build_prompt_text as build_p8_prompt_text  # noqa: E402
from eval_unsupervised_calibration import estimate_b_cb_cbc  # noqa: E402
from extract_exact_z_rgb import DEFAULT_SYSTEM_PROMPT, DEFAULT_USER_PROMPT  # noqa: E402
from metrics_and_io import save_json  # noqa: E402
from native_forensic_4view import (  # noqa: E402
    assert_blind_allowlist,
    build_v6_prompt_text,
    compute_native_square_crop_v6,
    lock_processor_pixels,
    render_native_forensic_views,
    select_raw_box_v6,
)
from render_forensic_4view import pick_largest_valid_rgb_box_native  # noqa: E402
from run_p8_v26_color3view_2ep import (  # noqa: E402
    compute_focused_square_crop,
    render_clean_3view_color_nogray,
    select_raw_box_eval,
)

STD_RGB_C7 = 4.1551
STD_PHYS_C7 = 2.8391
FORGERYVCR_FULL9_ACC = 0.8237
FORGERYVCR_FULL9_F1 = 0.7985
V51_P8_ADAPTER_SHA256 = "e1ab56a157c81f5bb5f3e4b812f60176f67ff5a5288ce80cc6e39c8c4f2da6b7"


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def safe_auc(y: List[int], s: List[float]) -> Optional[float]:
    if len(y) < 2 or len(set(y)) < 2:
        return None
    return float(roc_auc_score(y, s))


def compute_cls_metrics(gts: List[int], scores: List[float]) -> Dict[str, Any]:
    ya = np.asarray(gts, dtype=np.int64)
    sa = np.asarray(scores, dtype=np.float64)
    pa = (sa > 0.0).astype(np.int64)
    n = int(len(ya))
    acc = float(np.mean(pa == ya)) if n > 0 else 0.0
    f1 = float(f1_score(ya, pa, zero_division=0)) if n > 0 else 0.0
    auc = safe_auc(gts, scores)
    au_m = ya == 0
    tp_m = ya == 1
    fpr = float(np.mean(pa[au_m] == 1)) if au_m.any() else None
    fnr = float(np.mean(pa[tp_m] == 0)) if tp_m.any() else None
    return {
        "n": n,
        "acc": round(acc, 4),
        "f1": round(f1, 4),
        "auroc": round(auc, 4) if auc is not None else None,
        "fpr": round(fpr, 4) if fpr is not None else None,
        "fnr": round(fnr, 4) if fnr is not None else None,
        "n_correct": int((pa == ya).sum()),
    }


def cg_barf_1sig(
    a: float, b: float, zv: float, sigma_as: float,
    tau_sig: float = 1.0, dmax: float = 0.65, temp_sig: float = 1.25,
    kappa: float = 0.6, beta: float = 2.0, min_abs_z_sum: float = 0.03,
) -> float:
    zs = a + b
    rp, pp = (a > 0.0), (b > 0.0)
    if rp == pp or abs(zs) < min_abs_z_sum:
        return zs
    zh = zv / max(1e-6, sigma_as)
    if abs(zh) < tau_sig:
        return zs
    e = math.tanh(zh / temp_sig)
    w = math.exp(-kappa * abs(zs)) if rp else (math.exp(-beta * max(0.0, b)) if zh < 0 else 1.0) * math.exp(-kappa * abs(zs))
    return zs + w * dmax * e


def resolve_champion_config(champion: str, custom_ckpt: str = "", custom_sigma: float = 0.0) -> Dict[str, Any]:
    if champion == "v51":
        adapter_dir = Path(custom_ckpt or str(PROBE_ROOT / "p8_v26_color3view_2ep/stageB_step12"))
        st_file = adapter_dir / "adapter_model.safetensors"
        assert st_file.is_file(), f"Missing v5.1 P8 adapter_model.safetensors: {st_file}"
        got_sha = sha256_file(st_file)
        assert got_sha == V51_P8_ADAPTER_SHA256, f"v5.1 P8 SHA256 mismatch: {got_sha} != {V51_P8_ADAPTER_SHA256}"
        return {
            "champion": "v51",
            "adapter_dir": str(adapter_dir),
            "adapter_sha256": got_sha,
            "sigma_as": custom_sigma if custom_sigma > 0 else 2.8118,
            "renderer": "p8_color_3view_832",
        }
    if champion == "v60":
        step7_rep = V6_ROOT / "step7_final_eval/step7_final_ablation_report.json"
        ckpt = custom_ckpt
        sig = custom_sigma
        if (not ckpt or sig <= 0) and step7_rep.is_file():
            d = json.loads(step7_rep.read_text(encoding="utf-8"))
            ckpt = ckpt or d["ckpt"]
            sig = sig if sig > 0 else float(d["ablation_matrix"]["4_orig_plus_ArbV6"]["sigma_as"])
        assert ckpt and Path(ckpt).is_dir(), f"Missing v60 champion adapter dir: {ckpt}"
        assert sig > 0, f"Invalid v60 sigma_as: {sig}"
        return {
            "champion": "v60",
            "adapter_dir": ckpt,
            "sigma_as": sig,
            "renderer": "v3_native_3view_576",
        }
    raise ValueError(f"Unsupported champion={champion}")


def load_champion_arbiter(cfg: Dict[str, Any]):
    from peft import PeftModel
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
    prompt_text = build_p8_prompt_text(processor) if cfg["champion"] == "v51" else build_v6_prompt_text(processor, n_views=3)

    base = AutoVLMModel.from_pretrained(
        model_path, torch_dtype=torch.bfloat16, attn_implementation="sdpa", device_map="cuda", trust_remote_code=True
    )
    base.model.visual.merger.float()
    if hasattr(base.model.visual, "deepstack_merger_list"):
        for m_layer in base.model.visual.deepstack_merger_list:
            m_layer.float()
    model = PeftModel.from_pretrained(base, cfg["adapter_dir"]).eval()
    return model, processor, prompt_text, fake_id, real_id


def _save_one_832(task: Tuple[str, str, bool]) -> None:
    src_p, dst_p, use_jpg = task
    if os.path.isfile(dst_p):
        return
    with Image.open(src_p) as im:
        im832 = im.convert("RGB").resize((832, 832), Image.Resampling.LANCZOS)
        if use_jpg:
            im832.save(dst_p, format="JPEG", quality=95)
        else:
            im832.save(dst_p, format="PNG")


def build_832_subset(
    recs: List[Dict[str, Any]],
    out_dir: Path,
    use_jpg: bool,
    desc: str,
    workers: int = 16,
) -> List[Dict[str, Any]]:
    """Multi-threaded 832x832 LANCZOS cache builder (JPEG q95 = byte-identical to HF SID_Set_au)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    ext = ".jpg" if use_jpg else ".png"
    tasks: List[Tuple[str, str, bool]] = []
    out_recs: List[Dict[str, Any]] = []
    for r in recs:
        nr = dict(r)
        idx = int(nr["idx"])
        dst_p = str(out_dir / f"{idx:06d}{ext}")
        nr["img_832_path"] = dst_p
        out_recs.append(nr)
        if not os.path.isfile(dst_p):
            tasks.append((nr["native_path"], dst_p, use_jpg))
    if tasks:
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
            list(tqdm(ex.map(_save_one_832, tasks), total=len(tasks), desc=desc))
    return out_recs


def parse_boxes_from_text(text: str) -> List[List[float]]:
    """Parse Qwen3-VL <|box_start|>(x1,y1),(x2,y2)<|box_end|> or (x1,y1),(x2,y2) coordinate pairs."""
    boxes: List[List[float]] = []
    for m in re.finditer(r"\(\s*(\d+(?:\.\d+)?)\s*,\s*(\d+(?:\.\d+)?)\s*\)\s*,\s*\(\s*(\d+(?:\.\d+)?)\s*,\s*(\d+(?:\.\d+)?)\s*\)", text):
        x1, y1, x2, y2 = [float(m.group(i)) for i in range(1, 5)]
        if x2 > x1 and y2 > y1:
            boxes.append([x1, y1, x2, y2])
    return boxes


def patch_flipped_boxes_1pass(
    items_need_box: List[Dict[str, Any]],
    out_cache: Path,
) -> Dict[str, Any]:
    """Stage C1: Conditional 1-pass box patch using locked md_step200 for CB-CBC-flipped rp=True items lacking RGB box."""
    if out_cache.is_file():
        return json.loads(out_cache.read_text(encoding="utf-8"))
    patched: Dict[str, Any] = {}
    if not items_need_box:
        save_json(out_cache, patched)
        return patched

    from transformers import AutoProcessor
    try:
        from transformers import AutoModelForImageTextToText as AutoVLMModel
    except ImportError:
        from transformers import AutoModelForVision2Seq as AutoVLMModel

    model_path = str(CLEAN_ROOT / "step1_agent_rgb/merged_ckpts_multidomain/md_step200")
    processor = AutoProcessor.from_pretrained(model_path, trust_remote_code=True)
    lock_processor_pixels(processor)
    msgs = [
        {"role": "system", "content": DEFAULT_SYSTEM_PROMPT},
        {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": DEFAULT_USER_PROMPT}]},
    ]
    prefix = processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True) + "<answer>fake, "
    model = AutoVLMModel.from_pretrained(
        model_path, torch_dtype=torch.bfloat16, attn_implementation="sdpa", device_map="cuda", trust_remote_code=True
    ).eval()

    with torch.inference_mode():
        for it in tqdm(items_need_box, desc=f"Stage C1 1-pass box patch ({len(items_need_box)})"):
            with Image.open(it["img_832_path"]) as im:
                im_rgb = im.convert("RGB")
            inp = processor(text=[prefix], images=[im_rgb], padding=True, return_tensors="pt").to("cuda")
            gen = model.generate(**inp, max_new_tokens=48, do_sample=False)
            sfx = processor.tokenizer.decode(gen[0, inp["input_ids"].shape[1] :], skip_special_tokens=False)
            boxes = parse_boxes_from_text(sfx)
            valid = pick_largest_valid_rgb_box_native(boxes, int(it["orig_w"]), int(it["orig_h"])) is not None
            patched[str(it["idx"])] = {"pred_boxes": boxes, "has_valid_nonfull_box": bool(valid)}

    del model, processor
    gc.collect()
    torch.cuda.empty_cache()
    save_json(out_cache, patched)
    return patched


def compute_locked_classic7_full_table(cfg: Dict[str, Any]) -> Dict[str, Any]:
    """Recompute exact Classic-7 (4,148) per-dataset F1/ACC/AUROC/FPR/FNR for locked v5.1."""
    orig_suites = json.loads((V6_ROOT / "step1_moduleA/orig_v2_all_rows_by_suite.json").read_text(encoding="utf-8"))
    c7_rows = orig_suites["eval_classic7"]
    p8_dir = PROBE_ROOT / "p8_v26_color3view_2ep"
    p8_z_map = dict(json.loads((p8_dir / "p8_v26_full5_scorecard.json").read_text(encoding="utf-8"))["z_map"])
    p8_z_map.update(json.loads((p8_dir / "p8_bugfix_verify.json").read_text(encoding="utf-8"))["new_scores"])
    sig = cfg["sigma_as"]

    ds_order = ["casia1", "coverage", "cocoglide", "korus", "dso", "columbia", "in_the_wild"]
    per_ds_full: Dict[str, Any] = {}
    per_ds_cbcbc: Dict[str, Any] = {}
    for ds in ds_order:
        sub = [r for r in c7_rows if r["dataset"] == ds]
        gts = [int(bool(r["gt_fake"])) for r in sub]
        sc_cb = [float(r["z_sum"]) for r in sub]
        sc_full = []
        for r in sub:
            if r["dis"]:
                k = f"eval_classic7:{r['idx']}_{int(r['rp'])}"
                sc_full.append(cg_barf_1sig(float(r["a"]), float(r["b"]), float(p8_z_map[k]), sigma_as=sig, min_abs_z_sum=0.03))
            else:
                sc_full.append(float(r["z_sum"]))
        per_ds_cbcbc[ds] = compute_cls_metrics(gts, sc_cb)
        per_ds_full[ds] = compute_cls_metrics(gts, sc_full)

    tot_n = sum(per_ds_full[d]["n"] for d in ds_order)
    w_acc = sum(per_ds_full[d]["n"] * per_ds_full[d]["acc"] for d in ds_order) / tot_n
    w_f1 = sum(per_ds_full[d]["n"] * per_ds_full[d]["f1"] for d in ds_order) / tot_n
    nc1 = [d for d in ds_order if d != "casia1"]
    nc1_n = sum(per_ds_full[d]["n"] for d in nc1)
    nc1_acc = sum(per_ds_full[d]["n"] * per_ds_full[d]["acc"] for d in nc1) / nc1_n
    c6 = [d for d in ds_order if d != "in_the_wild"]
    c6_auc = sum(per_ds_full[d]["auroc"] for d in c6) / len(c6)
    c6_fpr = sum(per_ds_full[d]["fpr"] for d in c6) / len(c6)
    return {
        "n": tot_n,
        "w_acc": round(w_acc, 4),
        "w_f1": round(w_f1, 4),
        "nc1_acc": round(nc1_acc, 4),
        "c6_macro_auroc": round(c6_auc, 4),
        "c6_macro_fpr": round(c6_fpr, 4),
        "per_ds_cbcbc": per_ds_cbcbc,
        "per_ds_full": per_ds_full,
    }


def run_dry_run_classic7_top10(cfg: Dict[str, Any], out_dir: Path) -> None:
    """Dry-run end-to-end verification STRICTLY on the first 10 allowed Classic-7 images (ZERO blind contact!)."""
    t0 = time.time()
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"================ [GATE 3 DRY-RUN: Classic-7 Top-10 ONLY | champion={cfg['champion']}] ================", flush=True)
    c7_man = sorted(json.loads((CLEAN_ROOT / "step0_anchors/classic7_manifest.json").read_text()), key=lambda x: int(x["idx"]))[:10]
    assert len(c7_man) == 10
    assert_blind_allowlist([r["native_path"] for r in c7_man])

    c7_rgb = {int(r["idx"]): r for r in json.loads((CLEAN_ROOT / "step1_agent_rgb/eval_runs/md_step200/classic7_merged.json").read_text())}
    c7_phys = {int(r["idx"]): r for r in json.loads((CLEAN_ROOT / "step3_phase2_cache/classic7_phys/frozen_mmfusion_v1_classic7.json").read_text())}
    c7_pat = json.loads((CLEAN_ROOT / "step4_arbiter/v3_cbcbc_patched_boxes/classic7_patched_boxes.json").read_text())

    zr_all = np.asarray([float(c7_rgb[int(r["idx"])]["z_rgb_exact"]) for r in c7_man], dtype=np.float64)
    zp_all = np.asarray([float(c7_phys[int(r["idx"])]["z_mmf_v1"]) for r in c7_man], dtype=np.float64)
    b_hat, cb_info = estimate_b_cb_cbc(zr_all, zp_all, d_min=2.3, pi_min_thresh=0.35, use_bayes=False)

    model, processor, prompt_text, fake_id, real_id = load_champion_arbiter(cfg)
    results = []
    with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
        for r in c7_man:
            idx = int(r["idx"])
            ow, oh = int(r["orig_w"]), int(r["orig_h"])
            rr, pr = c7_rgb[idx], c7_phys[idx]
            a = (float(rr["z_rgb_exact"]) - b_hat) / STD_RGB_C7
            b = float(pr["z_mmf_v1"]) / STD_PHYS_C7
            rp = a > 0.0
            p_rec = c7_pat.get(str(idx), {})
            p_boxes = p_rec.get("pred_boxes") if p_rec.get("has_valid_nonfull_box") else None
            rb, _ = select_raw_box_eval(rp, rr, pr, ow, oh, patched_boxes=p_boxes)
            crop = compute_focused_square_crop(rb, ow, oh)
            views = render_clean_3view_color_nogray(r["native_path"], pr["pm832_lb_path"], crop, ow, oh, 832)
            inp = processor(text=[prompt_text], images=[views], padding=True, return_tensors="pt").to("cuda", non_blocking=True)
            last = model(**inp, use_cache=False, logits_to_keep=1).logits[:, -1, :].float()
            zv = float((last[0, fake_id] - last[0, real_id]).item())
            zf = cg_barf_1sig(a, b, zv, sigma_as=cfg["sigma_as"], min_abs_z_sum=0.03)
            results.append({"idx": idx, "gt_fake": bool(r["gt_fake"]), "a": round(a, 4), "b": round(b, 4), "zv": round(zv, 4), "zf": round(zf, 4)})

    del model, processor
    gc.collect()
    torch.cuda.empty_cache()

    rep = {
        "mode": "dry_run_c7_top10",
        "blind_images_touched": 0,
        "champion_cfg": cfg,
        "cb_cbc_v2_dry_b_hat": round(float(b_hat), 4),
        "cb_cbc_mode": cb_info["mode"],
        "n_tested": len(results),
        "wall_sec": round(time.time() - t0, 2),
        "samples": results,
    }
    save_json(out_dir / "gate3_dry_run_c7_top10.json", rep)
    print(f"[DRY-RUN PASS] Tested {len(results)} allowed Classic-7 images in {rep['wall_sec']}s (0 blind images touched, SHA256 verified)!", flush=True)


def run_full_gate3_blind(cfg: Dict[str, Any], out_dir: Path, tile_agg: str) -> None:
    """One-shot Gate 3 full 25,588 (incl. 20,640 blind) pipeline — ONLY executed after explicit human approval."""
    t0 = time.time()
    out_dir.mkdir(parents=True, exist_ok=True)
    nist_man_raw = CLEAN_ROOT / "step3_phase2_cache/nist16_raw/nist16_manifest.json"
    sid_man_raw = CLEAN_ROOT / "step3_phase2_cache/native_sidset/native_sidset_manifest.json"
    assert nist_man_raw.is_file() and sid_man_raw.is_file(), "Missing NIST16 or SID-Set manifests!"

    nist_raw_list = json.loads(nist_man_raw.read_text(encoding="utf-8"))
    sid_raw_list = json.loads(sid_man_raw.read_text(encoding="utf-8"))
    assert len(nist_raw_list) == 1440, f"Expected 1440 NIST16, got {len(nist_raw_list)}"
    assert len(sid_raw_list) == 20000, f"Expected 20000 SID-Set, got {len(sid_raw_list)}"
    assert sum(1 for r in nist_raw_list if not r.get("in_sentinel800")) == 1140
    assert sum(1 for r in sid_raw_list if not r.get("in_sentinel800")) == 19500
    print(f"================ [GATE 3 FULL BLIND START] champion={cfg['champion']} (SHA256={cfg.get('adapter_sha256','')[:12]}) | tile_agg={tile_agg} ================", flush=True)

    py = "/root/autodl-tmp/envs/forgeryvcr/bin/python"
    phys_dir = out_dir / "phys_full"
    rgb_dir = out_dir / "rgb_full"
    cache832_dir = out_dir / "cache_832"
    patch_dir = out_dir / "cbcbc_patched_boxes"
    for d in (phys_dir, rgb_dir, cache832_dir, patch_dir):
        d.mkdir(parents=True, exist_ok=True)

    # ================== STAGE A: Frozen MMFusion v1 (resumable) ==================
    nist_phys_json = phys_dir / "nist16_full/frozen_mmfusion_v1_nist16_full.json"
    sid_phys_json = phys_dir / "sidset_full/frozen_mmfusion_v1_sidset_full.json"

    if not nist_phys_json.is_file():
        print("\n--- [Stage A0] NIST16 Top-20 Authentic Tile-Agg Stress Check ---", flush=True)
        subprocess.run([
            py, str(CLEAN_ROOT / "step0_anchors/run_frozen_mmfusion_v1.py"),
            "--manifest", str(nist_man_raw), "--suite-tag", "nist16_full",
            "--out-dir", str(phys_dir / "nist16_full"), "--smoke-largest", "20", "--smoke-authentic-only",
        ], check=True)
        print("\n--- [Stage A1] Frozen MMFusion v1 on NIST16 Full (1,440) ---", flush=True)
        subprocess.run([
            py, str(CLEAN_ROOT / "step0_anchors/run_frozen_mmfusion_v1.py"),
            "--manifest", str(nist_man_raw), "--suite-tag", "nist16_full",
            "--out-dir", str(phys_dir / "nist16_full"), "--tile-agg", tile_agg, "--save-pm832",
        ], check=True)
    else:
        print(f"[CACHE] Reusing {nist_phys_json}", flush=True)

    if not sid_phys_json.is_file():
        print("\n--- [Stage A2] Frozen MMFusion v1 on Native SID-Set Full (20,000) ---", flush=True)
        subprocess.run([
            py, str(CLEAN_ROOT / "step0_anchors/run_frozen_mmfusion_v1.py"),
            "--manifest", str(sid_man_raw), "--suite-tag", "sidset_full",
            "--out-dir", str(phys_dir / "sidset_full"), "--tile-agg", tile_agg, "--save-pm832",
        ], check=True)
    else:
        print(f"[CACHE] Reusing {sid_phys_json}", flush=True)

    # ================== STAGE B + C1 (Disk-safe streaming 832 cache, max +18 GB peak!) ==================
    md200_path = str(CLEAN_ROOT / "step1_agent_rgb/merged_ckpts_multidomain/md_step200")

    def prep_cbcbc_and_patch(
        sname: str,
        man: List[Dict[str, Any]],
        phys_json: Path,
        rgb_json: Path,
    ) -> Tuple[List[Dict[str, Any]], Dict[int, Any], Dict[int, Any], float, Dict[str, Any], List[Any], Dict[str, Any]]:
        phys_by = {int(r["idx"]): r for r in json.loads(phys_json.read_text(encoding="utf-8"))}
        rgb_by = {int(r["idx"]): r for r in json.loads(rgb_json.read_text(encoding="utf-8"))}
        zr = np.asarray([float(rgb_by[int(m["idx"])]["z_rgb_exact"]) for m in man], dtype=np.float64)
        zp = np.asarray([float(phys_by[int(m["idx"])]["z_mmf_v1"]) for m in man], dtype=np.float64)
        b_hat, cb_info = estimate_b_cb_cbc(zr, zp, d_min=2.3, pi_min_thresh=0.35, use_bayes=False)
        need_patch, dis_list = [], []
        for m in man:
            idx = int(m["idx"])
            rr, pr = rgb_by[idx], phys_by[idx]
            a = (float(rr["z_rgb_exact"]) - b_hat) / STD_RGB_C7
            b = float(pr["z_mmf_v1"]) / STD_PHYS_C7
            rp, pp = (a > 0.0), (b > 0.0)
            if rp != pp:
                dis_list.append((m, rr, pr, a, b, rp))
                if rp and pick_largest_valid_rgb_box_native(rr.get("pred_boxes"), int(m["orig_w"]), int(m["orig_h"])) is None:
                    need_patch.append(m)
        print(f"[Stage C {sname}] b_hat={b_hat:+.4f} ({cb_info['mode']}), n_dis={len(dis_list)}, need_1pass_box_patch={len(need_patch)}", flush=True)
        patched = patch_flipped_boxes_1pass(need_patch, patch_dir / f"{sname}_patched.json")
        return man, phys_by, rgb_by, float(b_hat), cb_info, dis_list, patched

    # ---- B1 + C1: NIST16 Full (1,440) — reuses existing 832x832 PNG `img_832_path` (0 GB extra!) ----
    nist_rgb_json = rgb_dir / "nist16_full/nist16_full_merged.json"
    if not nist_rgb_json.is_file():
        print("\n--- [Stage B1] Locked md_step200 on NIST16 Full (1,440) ---", flush=True)
        subprocess.run([
            py, str(CLEAN_ROOT / "step1_agent_rgb/eval_agent_rgb_singleturn.py"),
            "--model-path", md200_path, "--tag", "md_step200_gate3_nist16_full",
            "--manifest", str(nist_man_raw), "--suite-name", "nist16_full",
            "--out-dir", str(rgb_dir / "nist16_full"),
        ], check=True)
    else:
        print(f"[CACHE] Reusing {nist_rgb_json}", flush=True)
    prepped_nist = prep_cbcbc_and_patch("nist16_full", nist_raw_list, nist_phys_json, nist_rgb_json)

    # ---- B2 + C1: SID-Set P1 Official HF Protocol (AU=JPEG q95, TP=PNG, byte-identical to HF zip!) ----
    sid_au_raw = [r for r in sid_raw_list if not bool(r["gt_fake"])]
    sid_tp_raw = [r for r in sid_raw_list if bool(r["gt_fake"])]
    assert len(sid_au_raw) == 10000 and len(sid_tp_raw) == 10000

    sid_p1_m832 = cache832_dir / "sid_p1_hf_832_manifest.json"
    sid_p1_rgb_json = rgb_dir / "sidset_p1_hf/sidset_p1_hf_merged.json"
    sid_p1_patch_json = patch_dir / "sidset_p1_hf_patched.json"
    sid_p2_m832 = cache832_dir / "sid_p2_png_832_manifest.json"
    sid_p2_rgb_json = rgb_dir / "sidset_p2_png/sidset_p2_png_merged.json"
    sid_p2_patch_json = patch_dir / "sidset_p2_png_patched.json"

    tp_png_dir = cache832_dir / "sid_tp_png"
    p1_au_jpg_dir = cache832_dir / "sid_p1_au_jpg95"
    p2_au_png_dir = cache832_dir / "sid_p2_au_png"

    # Build P1 cache only if P1 RGB or P1 patch is not done yet
    if not (sid_p1_rgb_json.is_file() and sid_p1_patch_json.is_file()):
        print("\n--- [Stage B2a] Building 832x832 cache for SID-Set P1 (AU=JPG95, TP=PNG) ---", flush=True)
        p1_au_recs = build_832_subset(sid_au_raw, p1_au_jpg_dir, use_jpg=True, desc="Cache832 SID P1 AU JPG95 (10k)")
        p1_tp_recs = build_832_subset(sid_tp_raw, tp_png_dir, use_jpg=False, desc="Cache832 SID TP PNG (10k)")
        p1_all = sorted(p1_au_recs + p1_tp_recs, key=lambda x: int(x["idx"]))
        save_json(sid_p1_m832, p1_all)
    else:
        p1_all = json.loads(sid_p1_m832.read_text(encoding="utf-8"))

    if not sid_p1_rgb_json.is_file():
        print("\n--- [Stage B2b] Locked md_step200 on SID-Set P1 Official HF (20,000) ---", flush=True)
        subprocess.run([
            py, str(CLEAN_ROOT / "step1_agent_rgb/eval_agent_rgb_singleturn.py"),
            "--model-path", md200_path, "--tag", "md_step200_gate3_sidset_p1_hf",
            "--manifest", str(sid_p1_m832), "--suite-name", "sidset_p1_hf",
            "--out-dir", str(rgb_dir / "sidset_p1_hf"),
        ], check=True)
    else:
        print(f"[CACHE] Reusing {sid_p1_rgb_json}", flush=True)

    prepped_sid_p1 = prep_cbcbc_and_patch("sidset_p1_hf", p1_all, sid_phys_json, sid_p1_rgb_json)
    # Free temporary 10k AU JPG95 immediately (~2 GB reclaimed)
    if p1_au_jpg_dir.exists():
        shutil.rmtree(p1_au_jpg_dir, ignore_errors=True)
        print("[DISK CLEANUP] Removed temporary sid_p1_au_jpg95/.", flush=True)

    # ---- B3 + C1: SID-Set P2 Symmetric PNG (reuses P1's 10,000 TP PNG results! Saves ~35 min & ~10 GB!) ----
    sid_p2_au_m832 = cache832_dir / "sid_p2_au_only_832_manifest.json"
    sid_p2_au_rgb_json = rgb_dir / "sidset_p2_au_only/sidset_p2_au_only_merged.json"

    if not (sid_p2_rgb_json.is_file() and sid_p2_patch_json.is_file()):
        print("\n--- [Stage B3a] Building 832x832 PNG cache for SID-Set P2 AU (10,000) + reusing 10k TP PNG ---", flush=True)
        p2_au_recs = build_832_subset(sid_au_raw, p2_au_png_dir, use_jpg=False, desc="Cache832 SID P2 AU PNG (10k)")
        p2_tp_recs = build_832_subset(sid_tp_raw, tp_png_dir, use_jpg=False, desc="Verify Cache832 SID TP PNG (10k)")
        p2_all = sorted(p2_au_recs + p2_tp_recs, key=lambda x: int(x["idx"]))
        save_json(sid_p2_au_m832, sorted(p2_au_recs, key=lambda x: int(x["idx"])))
        save_json(sid_p2_m832, p2_all)
    else:
        p2_all = json.loads(sid_p2_m832.read_text(encoding="utf-8"))

    if not sid_p2_rgb_json.is_file():
        if not sid_p2_au_rgb_json.is_file():
            print("\n--- [Stage B3b] Locked md_step200 on SID-Set P2 AU PNG Only (10,000; TP reused from P1) ---", flush=True)
            subprocess.run([
                py, str(CLEAN_ROOT / "step1_agent_rgb/eval_agent_rgb_singleturn.py"),
                "--model-path", md200_path, "--tag", "md_step200_gate3_sidset_p2_au",
                "--manifest", str(sid_p2_au_m832), "--suite-name", "sidset_p2_au_only",
                "--out-dir", str(rgb_dir / "sidset_p2_au_only"),
            ], check=True)
        # Merge 10k P2 AU PNG + 10k P1 TP PNG (exact same TP images & bytes!)
        au_recs_rgb = json.loads(sid_p2_au_rgb_json.read_text(encoding="utf-8"))
        p1_all_rgb = json.loads(sid_p1_rgb_json.read_text(encoding="utf-8"))
        tp_recs_rgb = [r for r in p1_all_rgb if bool(r["gt_fake"])]
        assert len(au_recs_rgb) == 10000 and len(tp_recs_rgb) == 10000
        merged_p2 = sorted(au_recs_rgb + tp_recs_rgb, key=lambda x: int(x["idx"]))
        (rgb_dir / "sidset_p2_png").mkdir(parents=True, exist_ok=True)
        save_json(sid_p2_rgb_json, merged_p2)
        print(f"[MERGED SID-P2 RGB] Combined 10,000 P2 AU PNG + 10,000 P1 TP PNG -> {len(merged_p2)} records.", flush=True)
    else:
        print(f"[CACHE] Reusing {sid_p2_rgb_json}", flush=True)

    prepped_sid_p2 = prep_cbcbc_and_patch("sidset_p2_png", p2_all, sid_phys_json, sid_p2_rgb_json)

    # Stage D reads ONLY native_path + pm832_lb_path -> reclaim ALL ~18 GB temporary 832 image caches now!
    for tmp_d in (p2_au_png_dir, tp_png_dir, p1_au_jpg_dir):
        if tmp_d.exists():
            shutil.rmtree(tmp_d, ignore_errors=True)
    print("[DISK CLEANUP] Freed all temporary 832 image caches (~18 GB reclaimed before Stage D).", flush=True)

    prepped = {
        "nist16_full": prepped_nist,
        "sidset_p1_hf": prepped_sid_p1,
        "sidset_p2_png": prepped_sid_p2,
    }

    # ================== STAGE D: Deterministic bs=1 Champion Arbiter + Complete 3-Way Scorecard ==================
    model, processor, prompt_text, fake_id, real_id = load_champion_arbiter(cfg)
    # Exact lossless deduplication across SID-P1 and SID-P2 whenever (native_path, pm832_lb_path, crop) are identical!
    exact_view_cache: Dict[str, float] = {}

    def eval_one_blind_suite(sname: str) -> Dict[str, Any]:
        man, phys_by, rgb_by, b_hat, cb_info, dis_list, patched = prepped[sname]
        arb_cache_p = out_dir / f"arbiter_scores_{sname}.json"
        if arb_cache_p.is_file():
            z_arb = {int(k): float(v) for k, v in json.loads(arb_cache_p.read_text(encoding="utf-8")).items()}
            print(f"[CACHE] Reusing {arb_cache_p} ({len(z_arb)} scores)", flush=True)
        else:
            z_arb = {}
            reused = 0
            with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                for m, rr, pr, a, b, rp in tqdm(dis_list, desc=f"Stage D {sname} Arbiter bs=1 ({len(dis_list)})"):
                    idx = int(m["idx"])
                    ow, oh = int(m["orig_w"]), int(m["orig_h"])
                    p_rec = patched.get(str(idx), {})
                    p_boxes = p_rec.get("pred_boxes") if p_rec.get("has_valid_nonfull_box") else None
                    rb, _ = select_raw_box_eval(rp, rr, pr, ow, oh, patched_boxes=p_boxes)
                    crop = compute_focused_square_crop(rb, ow, oh)
                    ckey = f"{m['native_path']}|{pr['pm832_lb_path']}|{crop[0]},{crop[1]},{crop[2]},{crop[3]}"
                    if ckey in exact_view_cache:
                        z_arb[idx] = exact_view_cache[ckey]
                        reused += 1
                    else:
                        views = render_clean_3view_color_nogray(m["native_path"], pr["pm832_lb_path"], crop, ow, oh, 832)
                        inp = processor(text=[prompt_text], images=[views], padding=True, return_tensors="pt").to("cuda", non_blocking=True)
                        last = model(**inp, use_cache=False, logits_to_keep=1).logits[:, -1, :].float()
                        zv = float((last[0, fake_id] - last[0, real_id]).item())
                        exact_view_cache[ckey] = zv
                        z_arb[idx] = zv
            save_json(arb_cache_p, {str(k): round(v, 6) for k, v in z_arb.items()})
            print(f"[Stage D {sname}] Scored {len(dis_list)} disagreements (exact crop cache hits={reused})", flush=True)

        def score_subset(sub_man: List[Dict[str, Any]], std_r: float, std_p: float, mode: str) -> Dict[str, Any]:
            gts, scs = [], []
            w2r = r2w = 0
            for m in sub_man:
                idx = int(m["idx"])
                zr_v = float(rgb_by[idx]["z_rgb_exact"])
                zp_v = float(phys_by[idx]["z_mmf_v1"])
                if mode == "rgb_solo":
                    zf = zr_v
                elif mode == "phys_solo":
                    zf = zp_v
                else:
                    a = (zr_v - b_hat) / std_r
                    b = zp_v / std_p
                    zs = a + b
                    if mode == "champion" and idx in z_arb:
                        zf = cg_barf_1sig(a, b, z_arb[idx], sigma_as=cfg["sigma_as"], min_abs_z_sum=0.03)
                        if (zf > 0.0) != (zs > 0.0):
                            if (zf > 0.0) == bool(m["gt_fake"]):
                                w2r += 1
                            else:
                                r2w += 1
                    else:
                        zf = zs
                gts.append(int(bool(m["gt_fake"])))
                scs.append(zf)
            res = compute_cls_metrics(gts, scs)
            if mode == "champion":
                res["arb_w2r"] = w2r
                res["arb_r2w"] = r2w
                res["arb_net"] = w2r - r2w
            return res

        unseen_man = [m for m in man if not bool(m.get("in_sentinel800", False))]
        sent_man = [m for m in man if bool(m.get("in_sentinel800", False))]
        # Compute unsupervised per-suite std for sensitivity check
        emp_std_r = float(np.std([float(rgb_by[int(m["idx"])]["z_rgb_exact"]) for m in man]))
        emp_std_p = float(np.std([float(phys_by[int(m["idx"])]["z_mmf_v1"]) for m in man]))

        return {
            "b_hat": round(float(b_hat), 4),
            "cb_mode": cb_info["mode"],
            "n_dis": len(dis_list),
            "full_rgb_solo": score_subset(man, STD_RGB_C7, STD_PHYS_C7, "rgb_solo"),
            "full_phys_solo": score_subset(man, STD_RGB_C7, STD_PHYS_C7, "phys_solo"),
            "full_cbcbc": score_subset(man, STD_RGB_C7, STD_PHYS_C7, "cbcbc"),
            "full_champion": score_subset(man, STD_RGB_C7, STD_PHYS_C7, "champion"),
            "blind_unseen_cbcbc": score_subset(unseen_man, STD_RGB_C7, STD_PHYS_C7, "cbcbc"),
            "blind_unseen_champion": score_subset(unseen_man, STD_RGB_C7, STD_PHYS_C7, "champion"),
            "sentinel_subset_champion": score_subset(sent_man, STD_RGB_C7, STD_PHYS_C7, "champion"),
            "raw_std_1_1_champion": score_subset(man, 1.0, 1.0, "champion"),
            "emp_suite_std_champion": score_subset(man, emp_std_r, emp_std_p, "champion"),
            "emp_std_rgb": round(emp_std_r, 4),
            "emp_std_phys": round(emp_std_p, 4),
        }

    res_nist = eval_one_blind_suite("nist16_full")
    res_sid_p1 = eval_one_blind_suite("sidset_p1_hf")
    res_sid_p2 = eval_one_blind_suite("sidset_p2_png")

    del model, processor
    gc.collect()
    torch.cuda.empty_cache()

    assert res_nist["full_champion"]["n"] == 1440 and res_nist["blind_unseen_champion"]["n"] == 1140
    assert res_sid_p1["full_champion"]["n"] == 20000 and res_sid_p1["blind_unseen_champion"]["n"] == 19500

    # Assemble Full 9-Dataset Weighted ACC & Weighted F1 (matching ForgeryVCR Table 1 exact weights!)
    c7_tbl = compute_locked_classic7_full_table(cfg)
    assert c7_tbl["n"] == 4148

    def weighted_9(nist_m: Dict[str, Any], sid_m: Dict[str, Any], use_cbcbc_c7: bool = False) -> Dict[str, Any]:
        c7_ds = c7_tbl["per_ds_cbcbc"] if use_cbcbc_c7 else c7_tbl["per_ds_full"]
        cols = [(c7_ds[d]["n"], c7_ds[d]["acc"], c7_ds[d]["f1"]) for d in c7_ds] + [
            (nist_m["n"], nist_m["acc"], nist_m["f1"]),
            (sid_m["n"], sid_m["acc"], sid_m["f1"]),
        ]
        tot = sum(x[0] for x in cols)
        assert tot == 25588, f"Expected 25588 total Full-9 images, got {tot}"
        wa = sum(x[0] * x[1] for x in cols) / tot
        wf = sum(x[0] * x[2] for x in cols) / tot
        return {"n": tot, "w_acc": round(wa, 4), "w_f1": round(wf, 4)}

    full9_p1_champ = weighted_9(res_nist["full_champion"], res_sid_p1["full_champion"], use_cbcbc_c7=False)
    full9_p1_cbcbc = weighted_9(res_nist["full_cbcbc"], res_sid_p1["full_cbcbc"], use_cbcbc_c7=True)
    full9_p2_champ = weighted_9(res_nist["full_champion"], res_sid_p2["full_champion"], use_cbcbc_c7=False)
    full9_p2_cbcbc = weighted_9(res_nist["full_cbcbc"], res_sid_p2["full_cbcbc"], use_cbcbc_c7=True)

    b_n = res_nist["blind_unseen_champion"]["n"] + res_sid_p1["blind_unseen_champion"]["n"]
    assert b_n == 20640
    blind_p1_acc = (res_nist["blind_unseen_champion"]["n"] * res_nist["blind_unseen_champion"]["acc"] + res_sid_p1["blind_unseen_champion"]["n"] * res_sid_p1["blind_unseen_champion"]["acc"]) / b_n
    blind_p1_f1 = (res_nist["blind_unseen_champion"]["n"] * res_nist["blind_unseen_champion"]["f1"] + res_sid_p1["blind_unseen_champion"]["n"] * res_sid_p1["blind_unseen_champion"]["f1"]) / b_n
    blind_p2_acc = (res_nist["blind_unseen_champion"]["n"] * res_nist["blind_unseen_champion"]["acc"] + res_sid_p2["blind_unseen_champion"]["n"] * res_sid_p2["blind_unseen_champion"]["acc"]) / b_n
    blind_p2_f1 = (res_nist["blind_unseen_champion"]["n"] * res_nist["blind_unseen_champion"]["f1"] + res_sid_p2["blind_unseen_champion"]["n"] * res_sid_p2["blind_unseen_champion"]["f1"]) / b_n

    final_report = {
        "wall_sec": round(time.time() - t0, 1),
        "champion_cfg": cfg,
        "tile_agg": tile_agg,
        "classic7_dev_4148": c7_tbl,
        "nist16_full_1440": res_nist,
        "sidset_p1_hf_20000": res_sid_p1,
        "sidset_p2_png_20000": res_sid_p2,
        "full9_p1_champion": full9_p1_champ,
        "full9_p1_cbcbc_only": full9_p1_cbcbc,
        "full9_p2_champion": full9_p2_champ,
        "full9_p2_cbcbc_only": full9_p2_cbcbc,
        "vs_forgeryvcr_table1": {
            "fvcr_w_acc": FORGERYVCR_FULL9_ACC,
            "fvcr_w_f1": FORGERYVCR_FULL9_F1,
            "delta_p1_w_acc": round(full9_p1_champ["w_acc"] - FORGERYVCR_FULL9_ACC, 4),
            "delta_p1_w_f1": round(full9_p1_champ["w_f1"] - FORGERYVCR_FULL9_F1, 4),
        },
        "blind_20640_strictly_unseen": {
            "n": b_n,
            "p1_w_acc": round(blind_p1_acc, 4),
            "p1_w_f1": round(blind_p1_f1, 4),
            "p2_w_acc": round(blind_p2_acc, 4),
            "p2_w_f1": round(blind_p2_f1, 4),
        },
    }
    save_json(out_dir / "gate3_final_blind_report.json", final_report)

    print("\n================ [GATE 3 FINAL FULL-9 PAPER TABLE (v5.1 LOCKED)] ================", flush=True)
    for d in ["casia1", "coverage", "cocoglide", "korus", "dso", "columbia", "in_the_wild"]:
        m = c7_tbl["per_ds_full"][d]
        print(f"  {d:14s} (n={m['n']:5d}): F1={m['f1']:.4f} | ACC={m['acc']*100:6.2f}% | AUC={m['auroc']} | FPR={m['fpr']}", flush=True)
    for lbl, m in [
        ("NIST16 Full", res_nist["full_champion"]),
        ("NIST16 Unseen", res_nist["blind_unseen_champion"]),
        ("SID-Set P1", res_sid_p1["full_champion"]),
        ("SID-P1 Unseen", res_sid_p1["blind_unseen_champion"]),
        ("SID-Set P2", res_sid_p2["full_champion"]),
        ("SID-P2 Unseen", res_sid_p2["blind_unseen_champion"]),
    ]:
        print(
            f"  {lbl:14s} (n={m['n']:5d}): F1={m['f1']:.4f} | ACC={m['acc']*100:6.2f}% | AUC={m['auroc']:.4f} | "
            f"FPR={m['fpr']*100:5.2f}% | FNR={m['fnr']*100:5.2f}% | arb_net={m.get('arb_net',0):+d} (+{m.get('arb_w2r',0)}/-{m.get('arb_r2w',0)})",
            flush=True,
        )
    print(
        f"\n[SUMMARY] Classic-7 (4,148): ACC={c7_tbl['w_acc']*100:.2f}% F1={c7_tbl['w_f1']:.4f}\n"
        f"          Full-9 P1 (25,588): ACC={full9_p1_champ['w_acc']*100:.2f}% (vs 82.37%: {(full9_p1_champ['w_acc']-FORGERYVCR_FULL9_ACC)*100:+.2f}%) | "
        f"F1={full9_p1_champ['w_f1']:.4f} (vs 0.7985: {full9_p1_champ['w_f1']-FORGERYVCR_FULL9_F1:+.4f})\n"
        f"          Full-9 P2 (25,588): ACC={full9_p2_champ['w_acc']*100:.2f}% | F1={full9_p2_champ['w_f1']:.4f}\n"
        f"          Blind-20,640 P1   : ACC={blind_p1_acc*100:.2f}% | F1={blind_p1_f1:.4f} (P2: ACC={blind_p2_acc*100:.2f}% | F1={blind_p2_f1:.4f})\n"
        f"[SAVED] {out_dir / 'gate3_final_blind_report.json'} in {final_report['wall_sec']}s",
        flush=True,
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--champion", choices=["v51", "v60"], default="v51")
    ap.add_argument("--adapter-dir", default="")
    ap.add_argument("--sigma-as", type=float, default=0.0)
    ap.add_argument("--tile-agg", choices=["max", "top2_mean"], default="top2_mean")
    ap.add_argument("--out-dir", default=str(V6_ROOT / "gate3_ready"))
    ap.add_argument("--dry-run-c7-10", action="store_true", help="Safe dry-run on Classic-7 first 10 images ONLY")
    ap.add_argument("--execute-full-blind", action="store_true", help="Run full 20,640 blind evaluation")
    ap.add_argument("--i-confirm-unlock-gate3-blind-20640", action="store_true", help="Explicit human unlock flag")
    args = ap.parse_args()

    cfg = resolve_champion_config(args.champion, custom_ckpt=args.adapter_dir, custom_sigma=args.sigma_as)
    out_dir = Path(args.out_dir)

    if args.execute_full_blind:
        if not args.i_confirm_unlock_gate3_blind_20640:
            raise RuntimeError(
                "REFUSED: Gate 3 blind evaluation is LOCKED! Pass BOTH --execute-full-blind AND "
                "--i-confirm-unlock-gate3-blind-20640 ONLY after human approval."
            )
        run_full_gate3_blind(cfg, out_dir, tile_agg=args.tile_agg)
    else:
        run_dry_run_classic7_top10(cfg, out_dir)


if __name__ == "__main__":
    main()

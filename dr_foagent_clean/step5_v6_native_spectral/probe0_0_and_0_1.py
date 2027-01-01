#!/usr/bin/env python3
"""DR-FoAgent v6.0 Stage 0 Probes P0-0 & P0-1 (~12 min GPU total, strictly read-only on locked weights):
  P0-0 (~3 min): Run frozen MMFusion v1 (pm832_lb + peak_roi) & locked P8 (4C-v2.6 stageB_step12, bs=1)
                 on the 300 allowed sentinel `nist16_s300` images (HARD ASSERT len==300; ZERO contact with
                 the 1,140 untouched blind NIST16 images!).
  P0-1 (~8 min): Zero-shot native-scale vs locked 832x832 probe of `md_step200` on:
                 - CocoGlide (1,024): native 256x256 zero-upsampling vs 832x832
                 - Korus (440): aspect-preserving bounded native (1312x736) vs 832x832
                 - DSO (200): aspect-preserving bounded native (1152x864) vs 832x832
                 - SID-500 P2 AR Counterfactual (100 rectangular AU): equal-area bounded (~256 tok)
                   rect vs center-cropped square -> measure built-in M-RoPE aspect-ratio bias!
"""

from __future__ import annotations

import gc
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import torch
from PIL import Image, ImageFile
from sklearn.metrics import f1_score, roc_auc_score
from tqdm import tqdm

ImageFile.LOAD_TRUNCATED_IMAGES = True
Image.MAX_IMAGE_PIXELS = None
os.environ["MAX_PIXELS"] = "1003520"

CLEAN_ROOT = Path("/root/autodl-tmp/dr_foagent_clean")
OUT_DIR = CLEAN_ROOT / "step5_v6_native_spectral/stage0_probes"
sys.path.insert(0, str(CLEAN_ROOT / "common"))
sys.path.insert(0, str(CLEAN_ROOT / "step0_anchors"))
sys.path.insert(0, str(CLEAN_ROOT / "step1_agent_rgb"))
sys.path.insert(0, str(CLEAN_ROOT / "step2_synergy_audit"))
sys.path.insert(0, str(CLEAN_ROOT / "step4_arbiter"))
sys.path.insert(0, str(CLEAN_ROOT / "step4_arbiter/v4_probe"))

from eval_routeA_end2end import build_prompt_text  # noqa: E402
from eval_unsupervised_calibration import estimate_b_cb_cbc  # noqa: E402
from extract_exact_z_rgb import DEFAULT_SYSTEM_PROMPT, DEFAULT_USER_PROMPT  # noqa: E402
from metrics_and_io import save_json  # noqa: E402
from run_frozen_mmfusion_v1 import (  # noqa: E402
    compute_peak_roi_xyxy,
    load_mmf_v1,
    run_mmf_native,
    save_letterbox_pm832_png,
)
from run_p8_v26_color3view_2ep import (  # noqa: E402
    compute_focused_square_crop,
    render_clean_3view_color_nogray,
    select_raw_box_eval,
)

STD_RGB_C7 = 4.1551
STD_PHYS_C7 = 2.8391
SIGMA_AS_P8 = 2.8118  # Frozen external AutoSplice LOSO std of P8 stageB_step12


def safe_auc(y: List[int], s: List[float]) -> Optional[float]:
    if len(y) < 2 or len(set(y)) < 2:
        return None
    return float(roc_auc_score(y, s))


def cls_metrics(gts: List[bool], scores: List[float]) -> Dict[str, Any]:
    ya = np.asarray([int(g) for g in gts], dtype=int)
    sa = np.asarray(scores, dtype=np.float64)
    pred = (sa > 0.0).astype(int)
    acc = float(np.mean(pred == ya))
    f1 = float(f1_score(ya, pred, zero_division=0))
    auc = safe_auc(ya.tolist(), sa.tolist())
    au_m = ya == 0
    tp_m = ya == 1
    fpr = float(np.mean(pred[au_m] == 1)) if au_m.any() else None
    fnr = float(np.mean(pred[tp_m] == 0)) if tp_m.any() else None
    return {
        "acc": round(acc, 4),
        "f1": round(f1, 4),
        "auroc": round(auc, 4) if auc is not None else None,
        "fpr": round(fpr, 4) if fpr is not None else None,
        "fnr": round(fnr, 4) if fnr is not None else None,
        "z_mean": round(float(sa.mean()), 3),
        "z_au": round(float(sa[au_m].mean()), 3) if au_m.any() else None,
        "z_tp": round(float(sa[tp_m].mean()), 3) if tp_m.any() else None,
    }


def cg_barf_1sig(a: float, b: float, zv: float, tau_sig: float = 1.0, dmax: float = 0.65,
                 temp_sig: float = 1.25, kappa: float = 0.6, beta: float = 2.0,
                 min_abs_z_sum: float = 0.03) -> float:
    zs = a + b
    rp = a > 0.0
    pp = b > 0.0
    if rp == pp or abs(zs) < min_abs_z_sum:
        return zs
    zh = zv / SIGMA_AS_P8
    if abs(zh) < tau_sig:
        return zs
    e = math.tanh(zh / temp_sig)
    w = math.exp(-kappa * abs(zs)) if rp else (math.exp(-beta * max(0.0, b)) if zh < 0 else 1.0) * math.exp(-kappa * abs(zs))
    return zs + w * dmax * e


def run_p0_0_nist16() -> Dict[str, Any]:
    t0 = time.time()
    print("\n================ [P0-0] NIST16-s300 (300 allowed sentinel) + P8 Arbiter ================", flush=True)
    s_man = [r for r in json.loads((CLEAN_ROOT / "step0_anchors/sentinel800_manifest.json").read_text()) if r.get("dataset") == "nist16_s300"]
    assert len(s_man) == 300, f"Expected strictly 300 sentinel nist16_s300 items, got {len(s_man)}"
    s_rgb = {int(r["idx"]): r for r in json.loads((CLEAN_ROOT / "step1_agent_rgb/eval_runs/md_step200/sentinel800_merged.json").read_text()) if r.get("dataset") == "nist16_s300"}
    s_phy_old = {int(r["idx"]): r for r in json.loads((CLEAN_ROOT / "step0_anchors/frozen_mmfusion_v1_sentinel800.json").read_text()) if r.get("dataset") == "nist16_s300"}

    # 1. Run frozen MMFusion v1 on the 300 sentinel images to get exact pm832_lb + peak_roi_xyxy
    pm_dir = OUT_DIR / "nist16_s300_pm832"
    pm_dir.mkdir(parents=True, exist_ok=True)
    modal_extractor, mmf_model = load_mmf_v1("cuda")
    phys_new: Dict[int, Dict[str, Any]] = {}
    max_z_diff = 0.0
    for r in tqdm(s_man, desc="P0-0 MMFv1 nist16_s300 (300)"):
        idx = int(r["idx"])
        pm, det_raw, _, _, _, _ = run_mmf_native(modal_extractor, mmf_model, r["native_path"], device="cuda")
        pm_path = pm_dir / f"{idx:06d}.png"
        save_letterbox_pm832_png(pm, pm_path, target=832)
        roi = compute_peak_roi_xyxy(pm)
        old_z = float(s_phy_old[idx]["z_mmf_v1"])
        max_z_diff = max(max_z_diff, abs(det_raw - old_z))
        phys_new[idx] = {
            "idx": idx,
            "z_mmf_v1": float(det_raw),
            "m_max": float(pm.max()),
            "pm832_lb_path": str(pm_path),
            **roi,
        }
    print(f"[P0-0 MMFv1 PARITY] 300-sample max|dz_mmf| vs cached sentinel800 = {max_z_diff:.6f}", flush=True)
    del modal_extractor, mmf_model
    gc.collect()
    torch.cuda.empty_cache()

    # 2. Compute CB-CBC v2 (b_hat=0.0) & CB-CBC v1 (b_hat=-0.697) disagreements
    zr_arr = np.asarray([float(s_rgb[int(r["idx"])]["z_rgb_exact"]) for r in s_man], dtype=np.float64)
    zp_arr = np.asarray([float(phys_new[int(r["idx"])]["z_mmf_v1"]) for r in s_man], dtype=np.float64)
    b_v2, info_v2 = estimate_b_cb_cbc(zr_arr, zp_arr, d_min=2.3, pi_min_thresh=0.35, use_bayes=False)
    b_v1, info_v1 = estimate_b_cb_cbc(zr_arr, zp_arr, d_min=2.0, pi_min_thresh=0.08, use_bayes=False)
    print(f"[P0-0 CB-CBC] v2: b_hat={b_v2:+.4f} ({info_v2['mode']}) | v1: b_hat={b_v1:+.4f} ({info_v1['mode']})", flush=True)

    # Collect union of disagreements to score on P8 stageB_step12 in deterministic bs=1
    to_score: Dict[str, Dict[str, Any]] = {}
    for b_val in (b_v2, b_v1):
        for r in s_man:
            idx = int(r["idx"])
            a = (float(s_rgb[idx]["z_rgb_exact"]) - b_val) / STD_RGB_C7
            b = float(phys_new[idx]["z_mmf_v1"]) / STD_PHYS_C7
            rp, pp = (a > 0.0), (b > 0.0)
            if rp != pp:
                k = f"{idx}_{int(rp)}"
                if k not in to_score:
                    ow, oh = int(r["orig_w"]), int(r["orig_h"])
                    raw_box, csrc = select_raw_box_eval(rp, s_rgb[idx], phys_new[idx], ow, oh, patched_boxes=None)
                    crop = compute_focused_square_crop(raw_box, ow, oh)
                    to_score[k] = {
                        "key": k, "idx": idx, "rp": rp, "gt_fake": bool(r["gt_fake"]),
                        "native_path": r["native_path"], "pm832_lb_path": phys_new[idx]["pm832_lb_path"],
                        "orig_w": ow, "orig_h": oh, "crop_v26": crop, "crop_src": csrc,
                    }
    print(f"[P0-0 ARBITER] Scoring {len(to_score)} unique union disagreements on locked P8 stageB_step12 (bs=1)...", flush=True)

    from peft import PeftModel
    from transformers import AutoProcessor
    try:
        from transformers import AutoModelForImageTextToText as AutoVLMModel
    except ImportError:
        from transformers import AutoModelForVision2Seq as AutoVLMModel

    model_path = str(CLEAN_ROOT / "models/Qwen3-VL-4B-Instruct")
    ckpt_dir = CLEAN_ROOT / "step4_arbiter/v4_probe/p8_v26_color3view_2ep/stageB_step12"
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

    z_arb: Dict[str, float] = {}
    with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
        for k, it in tqdm(to_score.items(), desc="P0-0 P8 Arbiter (bs=1)"):
            imgs = render_clean_3view_color_nogray(
                it["native_path"], it["pm832_lb_path"], it["crop_v26"], it["orig_w"], it["orig_h"], 832
            )
            inp = processor(text=[prompt_text], images=[imgs], padding=True, return_tensors="pt").to("cuda", non_blocking=True)
            last = model(**inp, use_cache=False, logits_to_keep=1).logits[:, -1, :].float()
            z_arb[k] = float((last[0, fake_id] - last[0, real_id]).item())

    del model, base
    gc.collect()
    torch.cuda.empty_cache()

    # Evaluate across CB-CBC v2 and v1
    gts = [bool(r["gt_fake"]) for r in s_man]
    out: Dict[str, Any] = {"wall_sec": round(time.time() - t0, 1), "mmf_max_dz": round(max_z_diff, 6), "modes": {}}
    for tag, b_val in (("cbcbc_v2_b0", b_v2), ("cbcbc_v1_b-0.70", b_v1)):
        dis_y, dis_z, r1_y, r1_z, r0_y, r0_z = [], [], [], [], [], []
        s_base, s_1sig, s_05sig = [], [], []
        w2r_1 = r2w_1 = 0
        for r in s_man:
            idx = int(r["idx"])
            a = (float(s_rgb[idx]["z_rgb_exact"]) - b_val) / STD_RGB_C7
            b = float(phys_new[idx]["z_mmf_v1"]) / STD_PHYS_C7
            zs = a + b
            rp, pp = (a > 0.0), (b > 0.0)
            s_base.append(zs)
            if rp != pp:
                zv = z_arb[f"{idx}_{int(rp)}"]
                dis_y.append(int(bool(r["gt_fake"])))
                dis_z.append(zv)
                if rp:
                    r1_y.append(int(bool(r["gt_fake"]))); r1_z.append(zv)
                else:
                    r0_y.append(int(bool(r["gt_fake"]))); r0_z.append(zv)
                z1 = cg_barf_1sig(a, b, zv, tau_sig=1.0, dmax=0.65, beta=2.0, min_abs_z_sum=0.03)
                z05 = cg_barf_1sig(a, b, zv, tau_sig=0.5, dmax=0.65, beta=2.0, min_abs_z_sum=0.03)
                if (z1 > 0) != (zs > 0):
                    if (z1 > 0) == bool(r["gt_fake"]): w2r_1 += 1
                    else: r2w_1 += 1
            else:
                z1 = z05 = zs
            s_1sig.append(z1)
            s_05sig.append(z05)

        m_base = cls_metrics(gts, s_base)
        m_1sig = cls_metrics(gts, s_1sig)
        m_05sig = cls_metrics(gts, s_05sig)
        da = safe_auc(dis_y, dis_z)
        d1 = safe_auc(r1_y, r1_z)
        d0 = safe_auc(r0_y, r0_z)
        out["modes"][tag] = {
            "b_hat": round(b_val, 4),
            "n_dis": len(dis_y),
            "dis_auroc": round(da, 4) if da else None,
            "rp1_auroc": round(d1, 4) if d1 else None,
            "rp0_auroc": round(d0, 4) if d0 else None,
            "dis_z_mean": round(float(np.mean(dis_z)), 3),
            "base": m_base,
            "p8_locked_1sig": {**m_1sig, "w2r": w2r_1, "r2w": r2w_1, "net": w2r_1 - r2w_1},
            "p8_diag_05sig": m_05sig,
        }
        print(
            f"  [{tag:16s}] n_dis={len(dis_y):3d} dis_AUC={da:.4f} (r1={d1:.4f}, r0={d0:.4f}, z_mean={np.mean(dis_z):+.2f}) | "
            f"Base={m_base['acc']*100:.2f}% (F1={m_base['f1']:.4f} AUC={m_base['auroc']:.4f}) -> "
            f"P8_1sig={m_1sig['acc']*100:.2f}% (F1={m_1sig['f1']:.4f} AUC={m_1sig['auroc']:.4f}, net={w2r_1-r2w_1:+d} [+{w2r_1}/-{r2w_1}]) | "
            f"P8_05sig={m_05sig['acc']*100:.2f}%",
            flush=True,
        )
    out["z_arb"] = {k: round(v, 5) for k, v in z_arb.items()}
    return out


def resize_equal_area_ar(im: Image.Image, target_area: float = 512.0 * 512.0) -> Image.Image:
    w, h = im.size
    if max(w, h) <= 512:
        return im
    nw = max(32, int(round(math.sqrt(target_area * (w / float(h))) / 32.0)) * 32)
    nh = max(32, int(round(math.sqrt(target_area * (h / float(w))) / 32.0)) * 32)
    return im.resize((nw, nh), Image.Resampling.LANCZOS)


def run_p0_1_md200_native() -> Dict[str, Any]:
    t0 = time.time()
    print("\n================ [P0-1] md_step200 Zero-Shot Native Scale vs Locked 832x832 ================", flush=True)
    from transformers import AutoProcessor
    try:
        from transformers import AutoModelForImageTextToText as AutoVLMModel
    except ImportError:
        from transformers import AutoModelForVision2Seq as AutoVLMModel

    model_path = str(CLEAN_ROOT / "step1_agent_rgb/merged_ckpts_multidomain/md_step200")
    processor = AutoProcessor.from_pretrained(model_path, trust_remote_code=True)
    if hasattr(processor, "image_processor"):
        processor.image_processor.min_pixels = 65536
        processor.image_processor.max_pixels = 1003520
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

    @torch.no_grad()
    def score_pil(im: Image.Image) -> tuple[float, int]:
        inp = processor(text=[prompt_text], images=[im], padding=True, return_tensors="pt").to("cuda", non_blocking=True)
        grid = inp.get("image_grid_thw")
        n_tok = int(grid[0, 1].item() * grid[0, 2].item() // 4) if grid is not None else -1
        with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            last = model(**inp, use_cache=False, logits_to_keep=1).logits[:, -1, :].float()
        return float((last[0, fake_id] - last[0, real_id]).item()), n_tok

    c7_man = {int(r["idx"]): r for r in json.loads((CLEAN_ROOT / "step0_anchors/classic7_manifest.json").read_text())}
    c7_rgb832 = {int(r["idx"]): r for r in json.loads((CLEAN_ROOT / "step1_agent_rgb/eval_runs/md_step200/classic7_merged.json").read_text())}
    c7_phys = {int(r["idx"]): r for r in json.loads((CLEAN_ROOT / "step3_phase2_cache/classic7_phys/frozen_mmfusion_v1_classic7.json").read_text())}

    # 4-sample 832 exact parity check
    chk_idxs = [r["idx"] for r in c7_man.values() if r["dataset"] == "cocoglide"][:4]
    diffs = []
    for idx in chk_idxs:
        im832 = Image.open(c7_man[idx]["img_832_path"]).convert("RGB")
        z, _ = score_pil(im832)
        diffs.append(abs(z - float(c7_rgb832[idx]["z_rgb_exact"])))
    print(f"[P0-1 PARITY 832] 4-sample max|dz| vs classic7_merged.json = {max(diffs):.6f}", flush=True)

    out: Dict[str, Any] = {"parity_832_max_dz": round(max(diffs), 6), "datasets": {}}
    for ds in ("cocoglide", "korus", "dso"):
        rows = [r for r in c7_man.values() if r["dataset"] == ds]
        rows.sort(key=lambda x: int(x["idx"]))
        gts = [bool(r["gt_fake"]) for r in rows]
        z832 = [float(c7_rgb832[int(r["idx"])]["z_rgb_exact"]) for r in rows]
        zp = [float(c7_phys[int(r["idx"])]["z_mmf_v1"]) for r in rows]
        znat, toks = [], []
        for r in tqdm(rows, desc=f"P0-1 md200 native {ds} ({len(rows)})"):
            im = Image.open(r["native_path"]).convert("RGB")
            z, nt = score_pil(im)
            znat.append(z)
            toks.append(nt)

        zr832_arr = np.asarray(z832, dtype=np.float64)
        zrnat_arr = np.asarray(znat, dtype=np.float64)
        zp_arr = np.asarray(zp, dtype=np.float64)
        b832, _ = estimate_b_cb_cbc(zr832_arr, zp_arr, d_min=2.3, pi_min_thresh=0.35, use_bayes=False)
        bnat, info_nat = estimate_b_cb_cbc(zrnat_arr, zp_arr, d_min=2.3, pi_min_thresh=0.35, use_bayes=False)
        dual832 = ((zr832_arr - b832) / STD_RGB_C7 + zp_arr / STD_PHYS_C7).tolist()
        dualnat = ((zrnat_arr - bnat) / STD_RGB_C7 + zp_arr / STD_PHYS_C7).tolist()

        m_solo_832 = cls_metrics(gts, z832)
        m_solo_nat = cls_metrics(gts, znat)
        m_dual_832 = cls_metrics(gts, dual832)
        m_dual_nat = cls_metrics(gts, dualnat)
        corr_832_nat = float(np.corrcoef(zr832_arr, zrnat_arr)[0, 1])

        out["datasets"][ds] = {
            "n": len(rows),
            "tok_med": int(np.median(toks)),
            "corr_832_vs_nat": round(corr_832_nat, 4),
            "solo_832": m_solo_832,
            "solo_native": m_solo_nat,
            "dual_cbcbc_v2_832": {"b_hat": round(b832, 4), **m_dual_832},
            "dual_cbcbc_v2_native": {"b_hat": round(bnat, 4), "mode": info_nat["mode"], **m_dual_nat},
        }
        print(
            f"  [{ds:10s}] tok={int(np.median(toks)):3d} corr={corr_832_nat:.3f} | "
            f"Solo: 832={m_solo_832['acc']*100:.2f}%/{m_solo_832['auroc']:.4f} (FPR={m_solo_832['fpr']*100:.1f}%) -> "
            f"Native={m_solo_nat['acc']*100:.2f}%/{m_solo_nat['auroc']:.4f} (FPR={m_solo_nat['fpr']*100:.1f}%, z={m_solo_nat['z_mean']:+.2f}) | "
            f"Dual(v2): 832={m_dual_832['acc']*100:.2f}%/{m_dual_832['auroc']:.4f} -> Native={m_dual_nat['acc']*100:.2f}%/{m_dual_nat['auroc']:.4f}",
            flush=True,
        )

    # SID-500 P2 AR Counterfactual on 100 rectangular AU images (equal-area ~256 tok rect vs center square)
    sid_man = json.loads((CLEAN_ROOT / "step3_phase2_cache/native_sidset_s500_probe/frozen_mmfusion_v1_native_sidset_s500.json").read_text())
    rect_au = [r for r in sid_man if (not r["gt_fake"]) and int(r["orig_w"]) != int(r["orig_h"])][:100]
    z_rect, z_sq, tok_rect, tok_sq = [], [], [], []
    for r in tqdm(rect_au, desc="P0-1 SID-P2 AR Counterfactual (100 AU)"):
        im = Image.open(r["native_path"]).convert("RGB")
        w, h = im.size
        s = min(w, h)
        x1, y1 = (w - s) // 2, (h - s) // 2
        im_sq = im.crop((x1, y1, x1 + s, y1 + s))
        zr, tr = score_pil(resize_equal_area_ar(im, 512.0 * 512.0))
        zs, ts = score_pil(resize_equal_area_ar(im_sq, 512.0 * 512.0))
        z_rect.append(zr); z_sq.append(zs)
        tok_rect.append(tr); tok_sq.append(ts)
    dz_cf = np.abs(np.asarray(z_sq) - np.asarray(z_rect))
    auc_cf = safe_auc([0] * len(z_rect) + [1] * len(z_sq), z_rect + z_sq)
    out["sid_ar_counterfactual"] = {
        "n_au": len(rect_au),
        "tok_rect_med": int(np.median(tok_rect)),
        "tok_sq_med": int(np.median(tok_sq)),
        "z_rect_mean": round(float(np.mean(z_rect)), 3),
        "z_sq_mean": round(float(np.mean(z_sq)), 3),
        "mean_abs_dz": round(float(dz_cf.mean()), 4),
        "auc_sq_vs_rect": round(auc_cf, 4) if auc_cf is not None else None,
    }
    print(
        f"  [SID-P2 AR CF (100 AU, ~256 tok)] tok rect={int(np.median(tok_rect))} vs sq={int(np.median(tok_sq))} | "
        f"z rect={np.mean(z_rect):+.2f} vs sq={np.mean(z_sq):+.2f} | mean|dz|={dz_cf.mean():.3f} | AUC(sq vs rect)={auc_cf:.4f}",
        flush=True,
    )
    out["wall_sec"] = round(time.time() - t0, 1)
    del model
    gc.collect()
    torch.cuda.empty_cache()
    return out


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    res_p00 = run_p0_0_nist16()
    res_p01 = run_p0_1_md200_native()
    save_json(OUT_DIR / "probe0_0_and_0_1_report.json", {"p0_0_nist16": res_p00, "p0_1_md200_native": res_p01})
    print(f"\n[SAVED] {OUT_DIR / 'probe0_0_and_0_1_report.json'}", flush=True)


if __name__ == "__main__":
    main()

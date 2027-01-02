#!/usr/bin/env python3
"""30-second read-only counterfactual parity check: run the exact same SID-P1 50-AU rect->sq counterfactual on locked v5.1 (P8)."""

from __future__ import annotations

import gc
import json
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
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


def render_p8_from_pil_and_pm(im_rgb: Image.Image, pm_full: np.ndarray, crop_xyxy, canvas_size: int = 832):
    w, h = im_rgb.size
    v1 = im_rgb.resize((canvas_size, canvas_size), Image.Resampling.LANCZOS)
    x1, y1, x2, y2 = [int(v) for v in crop_xyxy]
    v2 = im_rgb.crop((x1, y1, x2, y2)).resize((canvas_size, canvas_size), Image.Resampling.LANCZOS)

    pm_f = cv2.resize(pm_full, (canvas_size, canvas_size), interpolation=cv2.INTER_LINEAR).astype(np.float32)
    t = np.clip((pm_f - 0.20) / 0.80, 0.0, 1.0)
    alpha = np.where(pm_f < 0.20, 0.0, t * 0.50)[:, :, None]
    overlay = np.stack([np.full_like(pm_f, 255.0), 165.0 * (1.0 - t), np.zeros_like(pm_f)], axis=-1)
    v3_arr = np.clip(np.asarray(v1, dtype=np.float32) * (1.0 - alpha) + overlay * alpha, 0, 255).astype(np.uint8)
    bx1 = max(0, min(canvas_size - 1, int(round(x1 * canvas_size / float(w)))))
    by1 = max(0, min(canvas_size - 1, int(round(y1 * canvas_size / float(h)))))
    bx2 = max(bx1 + 1, min(canvas_size - 1, int(round(x2 * canvas_size / float(w)))))
    by2 = max(by1 + 1, min(canvas_size - 1, int(round(y2 * canvas_size / float(h)))))
    cv2.rectangle(v3_arr, (bx1, by1), (bx2, by2), (0, 255, 255), 2)
    return [v1, v2, Image.fromarray(v3_arr, mode="RGB")]


def main() -> None:
    t0 = time.time()
    sid_dir = CLEAN_ROOT / "step3_phase2_cache/native_sidset_s500_probe"
    sid_man = {int(r["idx"]): r for r in json.loads((sid_dir / "frozen_mmfusion_v1_native_sidset_s500.json").read_text())}
    rect_au_50 = sorted([r for r in sid_man.values() if (not r["gt_fake"]) and int(r["orig_w"]) != int(r["orig_h"])], key=lambda x: int(x["idx"]))[:50]
    assert len(rect_au_50) == 50
    assert_blind_allowlist([r["native_path"] for r in rect_au_50])

    from peft import PeftModel
    from transformers import AutoProcessor
    try:
        from transformers import AutoModelForImageTextToText as AutoVLMModel
    except ImportError:
        from transformers import AutoModelForVision2Seq as AutoVLMModel

    model_path = str(CLEAN_ROOT / "models/Qwen3-VL-4B-Instruct")
    ckpt = str(PROBE_ROOT / "p8_v26_color3view_2ep/stageB_step12")
    processor = AutoProcessor.from_pretrained(model_path, trust_remote_code=True)
    lock_processor_pixels(processor)
    processor.tokenizer.padding_side = "left"
    if processor.tokenizer.pad_token_id is None:
        processor.tokenizer.pad_token = processor.tokenizer.eos_token
    fake_id = processor.tokenizer.encode("fake", add_special_tokens=False)[0]
    real_id = processor.tokenizer.encode("real", add_special_tokens=False)[0]
    prompt_text = build_prompt_text(processor)

    base = AutoVLMModel.from_pretrained(model_path, torch_dtype=torch.bfloat16, attn_implementation="sdpa", device_map="cuda", trust_remote_code=True)
    base.model.visual.merger.float()
    if hasattr(base.model.visual, "deepstack_merger_list"):
        for m_layer in base.model.visual.deepstack_merger_list:
            m_layer.float()
    model = PeftModel.from_pretrained(base, ckpt).eval()

    @torch.no_grad()
    def score_views(views):
        inp = processor(text=[prompt_text], images=[views], padding=True, return_tensors="pt").to("cuda", non_blocking=True)
        with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            last = model(**inp, use_cache=False, logits_to_keep=1).logits[:, -1, :].float()
        return float((last[0, fake_id] - last[0, real_id]).item())

    z_rect, z_sq = [], []
    for r in tqdm(rect_au_50, desc="Locked v5.1 (P8) SID-P1 50-AU Rect->Sq CF"):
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
        z_rect.append(score_views(render_p8_from_pil_and_pm(im_rect, pm_full, crop_rect, 832)))
        z_sq.append(score_views(render_p8_from_pil_and_pm(im_sq, pm_sq, crop_sq, 832)))

    del model, base, processor
    gc.collect()
    torch.cuda.empty_cache()

    mean_diff = float(np.mean(np.asarray(z_sq) - np.asarray(z_rect)))
    auc = float(roc_auc_score([0] * 50 + [1] * 50, z_rect + z_sq))
    passed = (abs(mean_diff) <= 0.25) and (abs(auc - 0.50) <= 0.06)
    rep = {
        "model": "v51_p8_stageB_step12",
        "n_au": 50,
        "z_rect_mean": round(float(np.mean(z_rect)), 4),
        "z_sq_mean": round(float(np.mean(z_sq)), 4),
        "mean_diff_sq_minus_rect": round(mean_diff, 5),
        "auc_sq_vs_rect": round(auc, 5),
        "pass": bool(passed),
        "wall_sec": round(time.time() - t0, 1),
    }
    out_p = V6_ROOT / "step7_final_eval/v51_p8_sid_p1_cf_report.json"
    save_json(out_p, rep)
    print(f"[v5.1 P8 CF] mean(z_sq-z_rect)={mean_diff:+.4f}, AUC={auc:.4f}, pass={passed} ({rep['wall_sec']}s)", flush=True)


if __name__ == "__main__":
    main()

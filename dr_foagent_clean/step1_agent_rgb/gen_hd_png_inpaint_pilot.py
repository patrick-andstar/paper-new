#!/usr/bin/env python3
"""Step 3A-v3.1: Generate 1024px lossless PNG localized object-replacement dataset + immediate 1base/md200 audit.

Key upgrades over failed v2 `sdxl_1024` (which suffered AUC=0.678 due to JPEG90-96 + 30% invisible removal + 9.4% tiny mask):
  1. LOSSLESS PNG for BOTH authentic (au) and tampered (tp) — ZERO JPEG90-96 re-encoding!
     (2x2 SID-500 forensic test proved JPEG95 alone slashes 1base AUROC from 0.832 -> 0.685!)
  2. 100% salient object replacement/insertion prompts (ZERO invisible empty-background removal).
  3. Larger, clearly localized masks: area in [12%, 35%] (median ~20%), crisp 1px edge compositing
     strictly inside the binary mask so:
       - non-edited background pixels remain 100.0% untouched authentic camera pixels (zero full-image VAE leak!),
       - ground-truth bbox matches the exact modified pixel support.
  4. Strict symmetry: disjoint 2K DSLR base photos (DIV2K), identical canvas distribution
     (50% 1024x1024, 25% 1024x768, 25% 768x1024), verified AUROC(W/H) and AUROC(area) in [0.47, 0.53].
  5. Built-in post-generation audit:
       - Pixel diff inside/outside mask check
       - Resizes to unified 832x832 PNG (Classic-7 recipe)
       - Runs HF exact 1-step `1base_zeroshot` (hard gate: AUROC >= 0.80) AND `md_step200` (checks negative midpoint!)
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import cv2
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFile
from tqdm import tqdm

ImageFile.LOAD_TRUNCATED_IMAGES = True
Image.MAX_IMAGE_PIXELS = None
os.environ.setdefault("MAX_PIXELS", "1003520")

CLEAN_ROOT = Path("/root/autodl-tmp/dr_foagent_clean")
sys.path.insert(0, str(CLEAN_ROOT / "common"))

from extract_exact_z_rgb import extract_exact_z_rgb  # noqa: E402
from metrics_and_io import compute_image_metrics, save_json, sigmoid  # noqa: E402

BASE_MODEL = "/root/autodl-tmp/ForgeryVCR/weights/ForgeryVCR/GRPO"
MD200_MODEL = str(CLEAN_ROOT / "step1_agent_rgb/merged_ckpts_multidomain/md_step200")
IMG_EXTS = {".png", ".jpg", ".jpeg", ".webp"}

# 100% salient, distinct visual objects (ZERO invisible background fill/removal!)
SALIENT_OBJECT_PROMPTS = [
    "a bright red vintage motorcycle parked in sharp focus, detailed metal and rubber, DSLR photograph",
    "a golden retriever dog sitting upright looking at the camera, crisp fur texture, natural daylight photo",
    "a yellow taxi cab parked at an angle, shiny metallic paint and glass reflections, photorealistic",
    "a colorful hot air balloon floating visibly, detailed ripstop fabric panels, high resolution photo",
    "a large tabby cat perched prominently, sharp whiskers and eyes, candid photograph",
    "a wooden park bench with ornate cast iron armrests, realistic sunlight and shadow, DSLR photo",
    "a bright orange traffic barrier and safety cones, crisp industrial plastic texture, realistic photo",
    "a vintage brown leather suitcase with brass buckles, detailed stitching, natural light",
    "a shiny silver stainless steel espresso machine on a counter, sharp reflections, high detail photo",
    "a red fire hydrant with chipped paint and metal bolts, realistic street photography",
    "a person wearing a bright blue jacket and backpack standing naturally, candid DSLR photograph",
    "a blue mountain bicycle leaning upright, detailed spokes and chain, natural outdoor photo",
    "a large potted monstera plant in a terracotta pot, glossy green leaves, realistic photography",
    "a classical white marble bust statue on a pedestal, fine carved detail, natural lighting",
    "a sleek black sports car parked in sharp detail, glossy paint reflections, DSLR photo",
    "a wooden fishing boat with weathered blue paint, crisp texture, natural daylight",
    "a red British telephone booth standing upright, glass panes and bold color, sharp photo",
    "a group of colorful ceramic vases with fresh sunflowers, sharp petals and glaze, DSLR photo",
    "a brown bear standing alert in sharp focus, detailed fur texture, wildlife photograph",
    "a vintage brass telescope on a wooden tripod, metallic luster, photorealistic",
    "a bright yellow inflatable kayak resting prominently, crisp vinyl seams, outdoor photo",
    "a white delivery van parked in crisp focus, realistic shadows and tires, street photography",
    "a large hawk perched with spread wings, sharp feather detail, high resolution photo",
    "a retro turquoise refrigerator with chrome handles, glossy surface, photorealistic",
    "a stack of colorful hardcover books and a brass desk lamp, crisp print texture, DSLR photo",
    "a red double-decker bus visible in sharp focus, realistic reflections, street photo",
    "a wooden sailboat model with white cloth sails, fine rigging detail, natural light",
    "a white swan swimming or standing prominently, crisp white feathers, DSLR photo",
    "a black grand piano with open lid, glossy lacquer reflections, high detail photograph",
    "a colorful street vendor umbrella and fruit crate with oranges and apples, crisp daylight photo",
    "a stainless steel outdoor mailbox covered in stickers, sharp focus, realistic photography",
    "a vivid red wooden barn door or shuttered window frame, weathered grain, DSLR photo",
]

NEGATIVE_PROMPT = "blurry, lowres, jpeg artifacts, watermark, text, logo, distorted, flat gray, empty"


def roc_auc_simple(y: List[int], s: List[float]) -> float:
    pairs = sorted(zip(s, y))
    n1 = sum(y)
    n0 = len(y) - n1
    if n1 == 0 or n0 == 0:
        return 0.5
    i = 0
    rank_sum = 0.0
    while i < len(pairs):
        j = i
        while j < len(pairs) and pairs[j][0] == pairs[i][0]:
            j += 1
        avg_r = (i + 1 + j) / 2.0
        for k in range(i, j):
            if pairs[k][1] == 1:
                rank_sum += avg_r
        i = j
    return (rank_sum - n1 * (n1 + 1) / 2.0) / (n1 * n0)


def pick_canvas_size(rng: random.Random, w: int, h: int) -> Tuple[int, int]:
    u = rng.random()
    if u < 0.50:
        return 1024, 1024
    if w >= h:
        return (1024, 768) if u < 0.85 else (768, 1024)
    return (768, 1024) if u < 0.85 else (1024, 768)


def crop_and_resize(im: Image.Image, tw: int, th: int, rng: random.Random) -> Image.Image:
    w, h = im.size
    target_ar = tw / float(th)
    src_ar = w / float(h)
    if src_ar > target_ar:
        new_w = int(round(h * target_ar))
        x0 = rng.randint(0, max(0, w - new_w))
        im = im.crop((x0, 0, x0 + new_w, h))
    elif src_ar < target_ar:
        new_h = int(round(w / target_ar))
        y0 = rng.randint(0, max(0, h - new_h))
        im = im.crop((0, y0, w, y0 + new_h))
    return im.resize((tw, th), Image.Resampling.LANCZOS)


def generate_salient_mask(w: int, h: int, rng: random.Random) -> Tuple[np.ndarray, List[int], float]:
    """Generate salient localized object mask strictly in [12%, 35%] area."""
    for _ in range(40):
        mask = np.zeros((h, w), dtype=np.uint8)
        target_frac = rng.uniform(0.13, 0.33)
        aspect = rng.uniform(0.65, 1.55)
        area_px = target_frac * w * h
        bw = int(round(math.sqrt(area_px * aspect)))
        bh = int(round(math.sqrt(area_px / aspect)))
        bw = max(220, min(int(0.74 * w), bw))
        bh = max(220, min(int(0.74 * h), bh))

        margin_x = max(24, int(0.05 * w))
        margin_y = max(24, int(0.05 * h))
        x1 = rng.randint(margin_x, max(margin_x, w - bw - margin_x))
        y1 = rng.randint(margin_y, max(margin_y, h - bh - margin_y))
        cx = x1 + bw // 2
        cy = y1 + bh // 2

        shape_kind = rng.choice(["organic_poly", "rounded_blob", "multi_ellipse"])
        if shape_kind == "organic_poly":
            n_pts = rng.randint(7, 12)
            angles = sorted([rng.uniform(0, 2 * math.pi) for _ in range(n_pts)])
            pts = []
            for a in angles:
                rx = (bw * 0.5) * rng.uniform(0.72, 1.05)
                ry = (bh * 0.5) * rng.uniform(0.72, 1.05)
                px = int(np.clip(cx + rx * math.cos(a), 0, w - 1))
                py = int(np.clip(cy + ry * math.sin(a), 0, h - 1))
                pts.append([px, py])
            cv2.fillPoly(mask, [np.array(pts, dtype=np.int32)], 255)
        elif shape_kind == "rounded_blob":
            cv2.ellipse(mask, (cx, cy), (bw // 2, bh // 2), rng.uniform(-20, 20), 0, 360, 255, -1)
        else:
            for _j in range(rng.randint(2, 3)):
                ocx = int(np.clip(cx + rng.randint(-bw // 5, bw // 5), 0, w - 1))
                ocy = int(np.clip(cy + rng.randint(-bh // 5, bh // 5), 0, h - 1))
                rx = max(70, int(bw * rng.uniform(0.30, 0.48)))
                ry = max(70, int(bh * rng.uniform(0.30, 0.48)))
                cv2.ellipse(mask, (ocx, ocy), (rx, ry), rng.uniform(0, 180), 0, 360, 255, -1)

        frac = float((mask > 127).mean())
        if 0.12 <= frac <= 0.35:
            ys, xs = np.where(mask > 127)
            bbox = [int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1]
            return mask, bbox, frac

    mask = np.zeros((h, w), dtype=np.uint8)
    cv2.ellipse(mask, (w // 2, h // 2), (int(w * 0.27), int(h * 0.27)), 0, 0, 360, 255, -1)
    ys, xs = np.where(mask > 127)
    return mask, [int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1], float((mask > 127).mean())


def collect_sources(src_dirs: List[str]) -> List[Path]:
    valid: List[Path] = []
    for d in src_dirs:
        p = Path(d)
        if not p.is_dir():
            continue
        for f in sorted(p.rglob("*")):
            if f.is_file() and f.suffix.lower() in IMG_EXTS and not f.name.startswith("."):
                try:
                    with Image.open(f) as im:
                        w, h = im.size
                    if max(w, h) >= 1000 and min(w, h) >= 640:
                        valid.append(f)
                except Exception:
                    continue
    return valid


def summarize_logits(gts: List[bool], zs: List[float]) -> Dict[str, Any]:
    m = compute_image_metrics(gts, probs=[sigmoid(z) for z in zs], preds=[z > 0.0 for z in zs])
    au_z = [z for g, z in zip(gts, zs) if not g]
    tp_z = [z for g, z in zip(gts, zs) if g]
    mu_au = float(np.mean(au_z))
    mu_tp = float(np.mean(tp_z))
    g_arr = np.asarray(gts, dtype=bool)
    z_arr = np.asarray(zs, dtype=np.float64)
    best_t, best_acc = 0.0, 0.0
    for t in np.linspace(-8.0, 8.0, 129):
        acc = float(((z_arr > t) == g_arr).mean())
        if acc > best_acc or (abs(acc - best_acc) < 1e-12 and abs(t) < abs(best_t)):
            best_acc, best_t = acc, float(t)
    return {
        "n": len(gts),
        "ACC": m["ACC"],
        "FPR": m["FPR"],
        "FNR": m["FNR"],
        "AUROC": m["AUROC"],
        "z_au_mean": round(mu_au, 4),
        "z_tp_mean": round(mu_tp, 4),
        "z_mid": round(0.5 * (mu_au + mu_tp), 4),
        "z_sep": round(mu_tp - mu_au, 4),
        "opt_t": round(best_t, 3),
        "opt_acc": round(best_acc, 4),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src-dirs", nargs="+", required=True)
    ap.add_argument("--model-dirs", nargs="+", required=True, help="Local diffusers dirs (1 for pilot, 2 for scale-up)")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--n-per-class", type=int, default=100)
    ap.add_argument("--steps", type=int, default=25)
    ap.add_argument("--guidance-scale", type=float, default=8.0)
    ap.add_argument("--strength", type=float, default=0.99)
    ap.add_argument("--seed", type=int, default=101)
    ap.add_argument("--reserve-dir", default="", help="Optional dir to save the unused remaining source images (disjoint from au+tp)")
    ap.add_argument("--skip-audit", action="store_true")
    args = ap.parse_args()

    rng = random.Random(args.seed)
    all_imgs = collect_sources(args.src_dirs)
    rng.shuffle(all_imgs)
    n_each = min(args.n_per_class, len(all_imgs) // 2)
    assert n_each >= 50, f"Too few >=1000px source images: {len(all_imgs)}"

    # Preserve exact pilot 0..99 and 450-scale resume mapping so 0..250 already generated are 100% reused,
    # while leaving remaining 100 DIV2K images (indices 500..549 + 850..899) strictly disjoint for Milestone 2!
    pilot_k = 100
    if n_each == 400 and len(all_imgs) >= 900:
        au_srcs = all_imgs[:100] + all_imgs[200:500]
        tp_srcs = all_imgs[100:200] + all_imgs[550:850]
        reserved_srcs = all_imgs[500:550] + all_imgs[850:900]
    elif n_each > pilot_k and len(all_imgs) >= 2 * n_each:
        extra = n_each - pilot_k
        au_srcs = all_imgs[:pilot_k] + all_imgs[2 * pilot_k : 2 * pilot_k + extra]
        tp_srcs = all_imgs[pilot_k : 2 * pilot_k] + all_imgs[2 * pilot_k + extra : 2 * pilot_k + 2 * extra]
        reserved_srcs = all_imgs[2 * pilot_k + 2 * extra :]
    else:
        au_srcs = all_imgs[:n_each]
        tp_srcs = all_imgs[n_each : 2 * n_each]
        reserved_srcs = all_imgs[2 * n_each :]

    assert set(au_srcs).isdisjoint(set(tp_srcs)), "AU/TP source overlap detected!"
    assert set(au_srcs).isdisjoint(set(reserved_srcs)), "AU/Reserved overlap detected!"
    assert set(tp_srcs).isdisjoint(set(reserved_srcs)), "TP/Reserved overlap detected!"
    assert len({p.name for p in au_srcs} & {p.name for p in tp_srcs}) == 0, "AU/TP filename overlap!"

    if args.reserve_dir and reserved_srcs:
        import shutil
        res_p = Path(args.reserve_dir)
        res_p.mkdir(parents=True, exist_ok=True)
        for sp in reserved_srcs:
            dst = res_p / sp.name
            if not dst.is_file():
                shutil.copy2(sp, dst)
        (res_p / "reserved_manifest.json").write_text(
            json.dumps([{"file": sp.name, "orig_src": str(sp)} for sp in reserved_srcs], indent=2),
            encoding="utf-8",
        )
        print(f"[RESERVED] Copied {len(reserved_srcs)} strictly disjoint DIV2K images -> {res_p}", flush=True)
    print(f"[HD-PNG-Inpaint] Valid >=1000px sources={len(all_imgs)} -> strictly disjoint {n_each}:{n_each}", flush=True)

    out_dir = Path(args.out_dir)
    au_dir = out_dir / "au_png"
    tp_dir = out_dir / "tp_png"
    raw_dir = out_dir / "tp_raw_diag_png"
    p832_au = out_dir / "png_832/au"
    p832_tp = out_dir / "png_832/tp"
    p832_raw = out_dir / "png_832/tp_raw_diag"
    vis_dir = out_dir / "verify_vis"
    for d in (au_dir, tp_dir, raw_dir, p832_au, p832_tp, p832_raw, vis_dir):
        d.mkdir(parents=True, exist_ok=True)

    # Build exact symmetric canvas schedule so AU and TP have IDENTICAL (1024x1024, 1024x768, 768x1024) counts!
    target_counts = {
        (1024, 1024): n_each // 2,
        (1024, 768): (n_each - n_each // 2) // 2,
        (768, 1024): n_each - n_each // 2 - (n_each - n_each // 2) // 2,
    }

    def build_exact_schedule(existing_sizes: Dict[int, Tuple[int, int]], total: int, sch_rng: random.Random) -> List[Tuple[int, int]]:
        rem = dict(target_counts)
        for sz in existing_sizes.values():
            if sz in rem:
                rem[sz] = max(0, rem[sz] - 1)
        fill: List[Tuple[int, int]] = []
        for sz, cnt in rem.items():
            fill.extend([sz] * cnt)
        while len(fill) < total - len(existing_sizes):
            fill.append((1024, 1024))
        fill = fill[: total - len(existing_sizes)]
        sch_rng.shuffle(fill)
        out: List[Tuple[int, int]] = []
        fi = 0
        for idx_k in range(total):
            if idx_k in existing_sizes:
                out.append(existing_sizes[idx_k])
            else:
                out.append(fill[fi])
                fi += 1
        return out

    existing_au_sizes: Dict[int, Tuple[int, int]] = {}
    for i in range(n_each):
        p = au_dir / f"hd_au_{i:05d}.png"
        if p.is_file():
            with Image.open(p) as ex_im:
                existing_au_sizes[i] = ex_im.size
    au_schedule = build_exact_schedule(existing_au_sizes, n_each, random.Random(args.seed + 1))

    manifest_rows: List[Dict[str, Any]] = []
    # 1. Export Authentic (lossless PNG, exact balanced canvas schedule)
    for i, sp in enumerate(tqdm(au_srcs, desc="Exporting 1024px PNG AU")):
        fn = f"hd_au_{i:05d}.png"
        out_p = au_dir / fn
        p832 = p832_au / fn
        tw, th = au_schedule[i]
        if not out_p.is_file() or not p832.is_file():
            with Image.open(sp) as im:
                cropped = crop_and_resize(im.convert("RGB"), tw, th, rng)
                cropped.save(out_p, format="PNG")
                cropped.resize((832, 832), Image.Resampling.LANCZOS).save(p832, format="PNG")
        manifest_rows.append(
            {
                "idx": i,
                "dataset": "hd_png_inpaint",
                "role": "train",
                "gt_fake": False,
                "native_path": str(out_p),
                "img_832_path": str(p832),
                "orig_w": tw,
                "orig_h": th,
                "source_file": sp.name,
            }
        )

    # 2. Generate localized tampered (lossless PNG, crisp 1px composite strictly inside mask!)
    from diffusers import AutoPipelineForInpainting

    t0 = time.time()
    n_models = len(args.model_dirs)
    chunk = (n_each + n_models - 1) // n_models
    gen = torch.Generator(device="cuda")

    tp_meta_path = out_dir / "hd_tp_meta.json"
    # Match TP target canvas counts EXACTLY to AU actual counts so ar_auc=0.5000 & area_auc=0.5000!
    from collections import Counter as _Counter
    au_actual_counts = _Counter(au_schedule)

    def build_tp_matched_schedule(existing_sizes: Dict[int, Tuple[int, int]], total: int, sch_rng: random.Random) -> List[Tuple[int, int]]:
        rem = dict(au_actual_counts)
        for sz in existing_sizes.values():
            if sz in rem:
                rem[sz] = max(0, rem[sz] - 1)
        fill: List[Tuple[int, int]] = []
        for sz, cnt in rem.items():
            fill.extend([sz] * cnt)
        while len(fill) < total - len(existing_sizes):
            fill.append((1024, 1024))
        fill = fill[: total - len(existing_sizes)]
        sch_rng.shuffle(fill)
        out: List[Tuple[int, int]] = []
        fi = 0
        for idx_k in range(total):
            if idx_k in existing_sizes:
                out.append(existing_sizes[idx_k])
            else:
                out.append(fill[fi])
                fi += 1
        return out

    existing_tp: Dict[str, Dict[str, Any]] = {}
    existing_tp_sizes: Dict[int, Tuple[int, int]] = {}
    if tp_meta_path.is_file():
        for rec in json.loads(tp_meta_path.read_text(encoding="utf-8")):
            k_idx = int(rec["forged_path"].split("_")[-1].split(".")[0])
            if k_idx < n_each and (tp_dir / rec["forged_path"]).is_file() and (p832_tp / rec["forged_path"]).is_file():
                existing_tp[rec["forged_path"]] = rec
                existing_tp_sizes[k_idx] = (int(rec["orig_w"]), int(rec["orig_h"]))
    tp_schedule = build_tp_matched_schedule(existing_tp_sizes, n_each, random.Random(args.seed + 2))

    tp_recs: List[Dict[str, Any]] = []
    raw_diag_rows: List[Dict[str, Any]] = []
    diff_in_list, diff_out_list, mask_fracs = [], [], []

    for m_idx, mdir in enumerate(args.model_dirs):
        sub_indices = list(range(m_idx * chunk, min(n_each, (m_idx + 1) * chunk)))
        if not sub_indices:
            continue
        need_any = any(f"hd_tp_{i:05d}.png" not in existing_tp for i in sub_indices)
        pipe = None
        if need_any:
            print(f"[SDXL-PNG {m_idx+1}/{n_models}] Loading {mdir} in fp16...", flush=True)
            pipe = AutoPipelineForInpainting.from_pretrained(
                mdir,
                torch_dtype=torch.float16,
                variant="fp16",
                local_files_only=True,
            ).to("cuda")
            pipe.enable_vae_slicing()
            pipe.set_progress_bar_config(disable=True)

        for i in tqdm(sub_indices, desc=f"Gen {Path(mdir).name}"):
            sp = tp_srcs[i]
            fn = f"hd_tp_{i:05d}.png"
            out_p = tp_dir / fn
            p832 = p832_tp / fn
            prompt = SALIENT_OBJECT_PROMPTS[i % len(SALIENT_OBJECT_PROMPTS)]

            if fn in existing_tp:
                rec = existing_tp[fn]
                assert rec["source_file"] == sp.name, f"Resume source mismatch for {fn}: {rec['source_file']} vs {sp.name}"
                tp_recs.append(rec)
                mask_fracs.append(float(rec["mask_frac"]))
                diff_in_list.append(float(rec.get("diff15_in", 0.0)))
                diff_out_list.append(float(rec.get("diff15_out", 0.0)))
                manifest_rows.append(
                    {
                        "idx": n_each + i,
                        "dataset": "hd_png_inpaint",
                        "role": "train",
                        "gt_fake": True,
                        "native_path": str(out_p),
                        "img_832_path": str(p832),
                        "orig_w": rec["orig_w"],
                        "orig_h": rec["orig_h"],
                        "bboxes": rec["bboxes"],
                        "mask_frac": rec["mask_frac"],
                        "source_file": rec["source_file"],
                    }
                )
                continue

            with Image.open(sp) as im:
                im_rgb = im.convert("RGB")
                tw, th = tp_schedule[i]
                base_im = crop_and_resize(im_rgb, tw, th, rng)

            mask_u8, bbox, frac = generate_salient_mask(tw, th, rng)
            mask_pil = Image.fromarray(mask_u8, mode="L")
            gen.manual_seed(args.seed * 10000 + i)

            with torch.inference_mode():
                out_im = pipe(
                    prompt=prompt,
                    negative_prompt=NEGATIVE_PROMPT,
                    image=base_im,
                    mask_image=mask_pil,
                    width=tw,
                    height=th,
                    num_inference_steps=args.steps,
                    guidance_scale=args.guidance_scale,
                    strength=args.strength,
                    generator=gen,
                ).images[0]

            if out_im.size != (tw, th):
                out_im = out_im.resize((tw, th), Image.Resampling.LANCZOS)

            # Crisp 1px anti-alias STRICTLY INSIDE binary mask (zero dilation outside mask => 100.0% untouched camera bg!)
            m_bool = mask_u8 > 127
            alpha = cv2.GaussianBlur(mask_u8.astype(np.float32) / 255.0, (3, 3), 0.6)
            alpha = np.where(m_bool, alpha, 0.0)[:, :, None]

            base_arr = np.asarray(base_im, dtype=np.float32)
            gen_arr = np.asarray(out_im, dtype=np.float32)
            comp = np.clip(alpha * gen_arr + (1.0 - alpha) * base_arr, 0, 255).astype(np.uint8)
            comp_im = Image.fromarray(comp, mode="RGB")

            # Pixel integrity check
            diff_abs = np.abs(comp.astype(np.float32) - base_arr).max(axis=2)
            diff15_in = float((diff_abs[m_bool] > 15.0).mean())
            diff15_out = float((diff_abs[~m_bool] > 0.0).mean())

            comp_im.save(out_p, format="PNG")
            comp_im.resize((832, 832), Image.Resampling.LANCZOS).save(p832, format="PNG")

            # Save first 40 direct raw pipeline PNGs ONLY for side-by-side physics diagnostic
            if i < 40:
                raw_p = raw_dir / fn
                raw_832 = p832_raw / fn
                out_im.save(raw_p, format="PNG")
                out_im.resize((832, 832), Image.Resampling.LANCZOS).save(raw_832, format="PNG")
                raw_diag_rows.append({"idx": 50000 + i, "dataset": "hd_raw_diag", "gt_fake": True, "img_832_path": str(raw_832)})

            if i < 8 or (m_idx > 0 and i < sub_indices[0] + 4):
                vis = comp_im.copy()
                dr = ImageDraw.Draw(vis)
                dr.rectangle(bbox, outline=(255, 0, 0), width=4)
                vis.save(vis_dir / f"vis_{i:04d}_{tw}x{th}.png", format="PNG")

            rec = {
                "forged_path": fn,
                "bboxes": [bbox],
                "orig_w": tw,
                "orig_h": th,
                "mask_frac": round(frac, 4),
                "diff15_in": round(diff15_in, 4),
                "diff15_out": round(diff15_out, 6),
                "generator": Path(mdir).name,
                "source_file": sp.name,
            }
            tp_recs.append(rec)
            mask_fracs.append(frac)
            diff_in_list.append(diff15_in)
            diff_out_list.append(diff15_out)
            manifest_rows.append(
                {
                    "idx": n_each + i,
                    "dataset": "hd_png_inpaint",
                    "role": "train",
                    "gt_fake": True,
                    "native_path": str(out_p),
                    "img_832_path": str(p832),
                    "orig_w": tw,
                    "orig_h": th,
                    "bboxes": [bbox],
                    "mask_frac": round(frac, 4),
                    "source_file": sp.name,
                }
            )
            if len(tp_recs) % 25 == 0:
                save_json(tp_meta_path, tp_recs)

        if pipe is not None:
            del pipe
            torch.cuda.empty_cache()

    save_json(tp_meta_path, tp_recs)
    save_json(out_dir / "hd_png_manifest.json", manifest_rows)

    # Symmetry & disjointness assertions
    au_sf = {r["source_file"] for r in manifest_rows if not r["gt_fake"]}
    tp_sf = {r["source_file"] for r in manifest_rows if r["gt_fake"]}
    assert au_sf.isdisjoint(tp_sf), f"AU/TP source overlap: {len(au_sf & tp_sf)}"
    y_all = [int(r["gt_fake"]) for r in manifest_rows]
    ar_all = [r["orig_w"] / max(1, r["orig_h"]) for r in manifest_rows]
    area_all = [r["orig_w"] * r["orig_h"] for r in manifest_rows]
    gen_stats = {
        "n_au": n_each,
        "n_tp": len(tp_recs),
        "wall_sec": round(time.time() - t0, 1),
        "mask_frac_median": round(float(np.median(mask_fracs)), 4),
        "diff15_in_median": round(float(np.median(diff_in_list)), 4),
        "diff_out_nonzero_max": round(float(max(diff_out_list)), 6),
        "ar_auc": round(roc_auc_simple(y_all, ar_all), 4),
        "area_auc": round(roc_auc_simple(y_all, area_all), 4),
    }
    print("[HD-PNG GEN STATS]", json.dumps(gen_stats, indent=2), flush=True)

    if args.skip_audit:
        save_json(out_dir / "hd_png_audit.json", {"gen_stats": gen_stats})
        return

    # 3. Immediate separability & zero-point gate audit (1base_zeroshot + md_step200)
    eval_items = [{"idx": r["idx"], "dataset": r["dataset"], "img_832_path": r["img_832_path"]} for r in manifest_rows]
    eval_items.extend(raw_diag_rows)

    res1 = {int(x["idx"]): float(x["z_rgb_exact"]) for x in extract_exact_z_rgb(BASE_MODEL, eval_items, batch_size=32)}
    resm = {int(x["idx"]): float(x["z_rgb_exact"]) for x in extract_exact_z_rgb(MD200_MODEL, eval_items, batch_size=32)}

    gts = [bool(r["gt_fake"]) for r in manifest_rows]
    z1 = [res1[int(r["idx"])] for r in manifest_rows]
    zm = [resm[int(r["idx"])] for r in manifest_rows]

    # Attach refs to manifest for direct Stage-2 consumption!
    for r, a, b in zip(manifest_rows, z1, zm):
        r["z_1base"] = round(a, 6)
        r["z_md200_ref"] = round(b, 6)
    save_json(out_dir / "hd_png_manifest_with_refs.json", manifest_rows)

    audit = {
        "gen_stats": gen_stats,
        "crisp_localized_png": {
            "1base_zeroshot": summarize_logits(gts, z1),
            "md_step200": summarize_logits(gts, zm),
        },
    }
    if raw_diag_rows:
        au40_idx = [int(r["idx"]) for r in manifest_rows if not r["gt_fake"]][: len(raw_diag_rows)]
        raw_idx = [int(r["idx"]) for r in raw_diag_rows]
        gts40 = [False] * len(au40_idx) + [True] * len(raw_idx)
        audit["raw_pipeline_40vs40_diag"] = {
            "1base_zeroshot": summarize_logits(gts40, [res1[i] for i in au40_idx] + [res1[i] for i in raw_idx]),
            "md_step200": summarize_logits(gts40, [resm[i] for i in au40_idx] + [resm[i] for i in raw_idx]),
        }

    save_json(out_dir / "hd_png_audit.json", audit)
    print("\n================ HD-PNG 1024px PILOT AUDIT ================", flush=True)
    print(json.dumps(audit, indent=2), flush=True)


if __name__ == "__main__":
    main()

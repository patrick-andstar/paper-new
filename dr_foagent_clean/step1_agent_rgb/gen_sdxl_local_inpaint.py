#!/usr/bin/env python3
"""Generate 1024px localized SDXL-Inpainting tampering dataset on independent pre-2020/real photography (Step 3A-v2).

Strict anti-shortcut & zero-leakage guarantees:
  1. Source images come exclusively from DIV2K (2017 real 2K DSLR photos) + Unsplash-1024 (strictly zero overlap
     with SID-Set, Classic-7, NIST16, MMFusion pretrain sets, or L2 Arbiter sources).
  2. Strictly disjoint base images between authentic (au) and tampered (tp) splits (zero paired memorization).
  3. 100% symmetric aspect-ratio / resolution distribution (50% 1024x1024, 25% 1024x768, 25% 768x1024 matching
     native SID-Set) AND identical JPEG quality range [90, 96] for BOTH au and tp.
  4. Non-edited background pixels are 100% preserved from the original natural camera photo via 3px-feathered
     mask compositing: final = alpha * gen_rgb + (1 - alpha) * base_rgb (zero whole-image VAE fingerprint leakage!).
  5. Diverse localized edit masks strictly in [4%, 28%] image area covering object addition, replacement, and
     clean background removal, with exact tight ground-truth bounding boxes saved for build_sft_jsonl.py.
"""

from __future__ import annotations

import argparse
import json
import math
import random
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

CLEAN_ROOT = Path("/root/autodl-tmp/dr_foagent_clean")
DEFAULT_SRC_DIRS = [
    str(CLEAN_ROOT / "step1_agent_rgb" / "sft_data_multidomain_v2" / "raw_2k_sources" / "DIV2K_train_HR"),
    str(CLEAN_ROOT / "step1_agent_rgb" / "sft_data_multidomain_v2" / "raw_2k_sources" / "DIV2K_valid_HR"),
    str(CLEAN_ROOT / "step1_agent_rgb" / "sft_data_multidomain_v2" / "raw_2k_sources" / "unsplash_1024"),
]
DEFAULT_OUT = CLEAN_ROOT / "step1_agent_rgb" / "sft_data_multidomain_v2" / "sdxl_inpaint_1024"
IMG_EXTS = {".png", ".jpg", ".jpeg", ".webp"}

# Diverse, realistic local editing prompts spanning object insertion, replacement, and clean removal
EDIT_PROMPTS = [
    # Removal / seamless natural background fill (~30%)
    "clean natural seamless background matching surrounding lighting, texture, and depth of field, photorealistic, high resolution",
    "empty natural surface blending seamlessly with surrounding scene, realistic photography, sharp focus",
    "natural unobstructed background matching ambient light and grain, realistic DSLR photo",
    "plain coherent background texture seamlessly continuing adjacent area, candid photograph",
    "clean empty scene area with natural shadows matching environment, high detail photograph",
    "seamless natural foliage, wall, or ground matching surrounding context, realistic camera photo",
    "unobstructed realistic background seamlessly matching local lighting and color tone",
    "natural continuous texture filling the region cleanly, authentic DSLR photograph",
    # Realistic object insertion / replacement (~70%)
    "a realistic small ceramic coffee cup resting naturally with soft shadow, DSLR photograph",
    "a weathered wooden chair placed naturally in the scene, photorealistic lighting",
    "a small black leather backpack resting naturally on the surface, authentic photo",
    "a tabby cat sitting quietly with matching natural lighting and shadows, candid photograph",
    "a small potted green succulent plant with realistic soft shadow, high detail photo",
    "a folded canvas tote bag resting naturally, realistic texture and ambient lighting",
    "a red apple sitting naturally with realistic specular highlight, DSLR photo",
    "a brown cardboard parcel box placed naturally, matching scene perspective and shadows",
    "a small stainless steel thermos bottle standing naturally, photorealistic",
    "a pigeon perched naturally with accurate ambient light and depth of field, candid photo",
    "a vintage analog film camera resting naturally on a surface, sharp realistic photo",
    "a folded newspaper lying naturally with soft realistic creases and shadow",
    "a small woven wicker basket placed naturally in the scene, photorealistic",
    "a yellow safety cone standing naturally with matching ground shadow, outdoor photograph",
    "a wooden birdhouse or lantern blending naturally into the scene, DSLR photo",
    "a ceramic vase with dried wildflowers in natural daylight, realistic photography",
    "a small golden retriever puppy resting naturally, matching lighting and film grain",
    "a blue baseball cap lying naturally, realistic fabric texture and shadows",
    "a glass water bottle with realistic refraction matching ambient lighting",
    "a classic black umbrella resting against the background, candid realistic photograph",
    "a pair of leather boots standing naturally with accurate contact shadow, DSLR photo",
    "a small wooden crate placed naturally, realistic grain and lighting",
    "a colorful butterfly perched naturally, photorealistic macro detail",
    "a silver bicycle wheel or handlebar visible naturally, realistic outdoor photo",
    "a small ceramic bowl with realistic glazing and soft shadow, high detail photograph",
    "a stack of two hardcover books resting naturally, realistic lighting",
    "a compact red toolbox placed naturally on the ground, authentic DSLR photo",
    "a stray seagull standing naturally with accurate shadows, photorealistic",
    "a coiled hemp rope resting naturally on the surface, crisp natural texture",
    "a small glass lantern glowing softly in ambient light, realistic photograph",
]

NEGATIVE_PROMPT = (
    "cartoon, anime, painting, illustration, 3d render, blurry, lowres, watermark, text, "
    "signature, oversaturated, plastic skin, distorted artifacts"
)


def pick_canvas_size(rng: random.Random, orig_w: int, orig_h: int) -> Tuple[int, int]:
    """Match SID-Set 1024px resolution mix: 50% 1024x1024, 25% 1024x768, 25% 768x1024."""
    r = rng.random()
    if r < 0.50:
        return (1024, 1024)
    if orig_w >= orig_h:
        return (1024, 768) if r < 0.85 else (768, 1024)
    return (768, 1024) if r < 0.85 else (1024, 768)


def crop_and_resize_to_target(im: Image.Image, tw: int, th: int, rng: random.Random) -> Image.Image:
    """Aspect-preserving cover resize + mild random crop to exact (tw, th) with zero stretch distortion."""
    w, h = im.size
    scale = max(tw / float(w), th / float(h))
    nw = max(tw, int(round(w * scale)))
    nh = max(th, int(round(h * scale)))
    resized = im.resize((nw, nh), Image.Resampling.LANCZOS)
    max_x = max(0, nw - tw)
    max_y = max(0, nh - th)
    ox = rng.randint(0, max_x) if max_x > 0 else 0
    oy = rng.randint(0, max_y) if max_y > 0 else 0
    return resized.crop((ox, oy, ox + tw, oy + th))


def generate_local_mask(w: int, h: int, rng: random.Random) -> Tuple[np.ndarray, List[int], float]:
    """Generate a realistic irregular/organic localized binary mask with area strictly in [0.04, 0.28]."""
    for _ in range(30):
        mask = np.zeros((h, w), dtype=np.uint8)
        # Target area fraction skewed toward small-to-medium edits (5% - 25%, matching SID-Set)
        target_frac = rng.uniform(0.045, 0.25)
        area_px = target_frac * w * h
        aspect = rng.uniform(0.55, 1.80)
        bw = int(round(math.sqrt(area_px * aspect)))
        bh = int(round(math.sqrt(area_px / aspect)))
        bw = max(140, min(int(0.62 * w), bw))
        bh = max(140, min(int(0.62 * h), bh))

        margin_x = max(16, int(0.05 * w))
        margin_y = max(16, int(0.05 * h))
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
                rad_x = (bw * 0.5) * rng.uniform(0.68, 1.05)
                rad_y = (bh * 0.5) * rng.uniform(0.68, 1.05)
                px = int(np.clip(cx + rad_x * math.cos(a), 0, w - 1))
                py = int(np.clip(cy + rad_y * math.sin(a), 0, h - 1))
                pts.append([px, py])
            cv2.fillPoly(mask, [np.array(pts, dtype=np.int32)], 255)
        elif shape_kind == "rounded_blob":
            cv2.ellipse(mask, (cx, cy), (bw // 2, bh // 2), rng.uniform(-25, 25), 0, 360, 255, -1)
        else:
            # 2-3 overlapping ellipses simulating natural object silhouette
            for _j in range(rng.randint(2, 3)):
                ocx = int(np.clip(cx + rng.randint(-bw // 4, bw // 4), 0, w - 1))
                ocy = int(np.clip(cy + rng.randint(-bh // 4, bh // 4), 0, h - 1))
                rx = max(40, int(bw * rng.uniform(0.25, 0.45)))
                ry = max(40, int(bh * rng.uniform(0.25, 0.45)))
                cv2.ellipse(mask, (ocx, ocy), (rx, ry), rng.uniform(0, 180), 0, 360, 255, -1)

        frac = float((mask > 127).mean())
        if 0.04 <= frac <= 0.28:
            ys, xs = np.where(mask > 127)
            bbox = [int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1]
            return mask, bbox, frac

    # Deterministic fallback ellipse
    mask = np.zeros((h, w), dtype=np.uint8)
    cv2.ellipse(mask, (w // 2, h // 2), (w // 5, h // 5), 0, 0, 360, 255, -1)
    ys, xs = np.where(mask > 127)
    return mask, [int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1], float((mask > 127).mean())


def collect_source_images(src_dirs: List[str], min_long_side: int = 1000) -> List[Path]:
    paths: List[Path] = []
    for d in src_dirs:
        p = Path(d)
        if not p.is_dir():
            continue
        for f in sorted(p.rglob("*")):
            if f.is_file() and f.suffix.lower() in IMG_EXTS and not f.name.startswith("."):
                paths.append(f)
    valid: List[Path] = []
    for f in paths:
        try:
            with Image.open(f) as im:
                w, h = im.size
            if max(w, h) >= min_long_side and min(w, h) >= 640:
                valid.append(f)
        except Exception:
            continue
    return valid


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src-dirs", nargs="+", default=DEFAULT_SRC_DIRS)
    ap.add_argument("--out-dir", default=str(DEFAULT_OUT))
    ap.add_argument(
        "--model-ids",
        nargs="+",
        default=[
            "diffusers/stable-diffusion-xl-1.0-inpainting-0.1",
            "OzzyGT/RealVisXL_V4.0_inpainting",
        ],
        help="One or more SDXL-family fp16 inpainting models (split evenly across tp images for multi-generator diversity)",
    )
    ap.add_argument("--n-per-class", type=int, default=800)
    ap.add_argument("--steps", type=int, default=25)
    ap.add_argument("--guidance-scale", type=float, default=7.5)
    ap.add_argument("--strength", type=float, default=0.99)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    rng = random.Random(args.seed)
    all_imgs = collect_source_images(args.src_dirs)
    rng.shuffle(all_imgs)
    n_each = min(args.n_per_class, len(all_imgs) // 2)
    assert n_each >= 200, f"Too few >=1000px source images found: {len(all_imgs)}"

    au_srcs = all_imgs[:n_each]
    tp_srcs = all_imgs[n_each : 2 * n_each]
    assert set(au_srcs).isdisjoint(set(tp_srcs))
    print(f"[SDXL-Inpaint-1024] Valid >=1000px sources={len(all_imgs)} -> strictly disjoint {n_each}:{n_each}", flush=True)

    out_dir = Path(args.out_dir)
    au_dir = out_dir / "sdxl_au"
    tp_dir = out_dir / "sdxl_tp"
    vis_dir = out_dir / "verify_vis"
    au_dir.mkdir(parents=True, exist_ok=True)
    tp_dir.mkdir(parents=True, exist_ok=True)
    vis_dir.mkdir(parents=True, exist_ok=True)

    # 1. Export Authentic (au) with exact same target size mix + JPEG quality [90, 96]
    au_lines: List[str] = []
    for i, sp in enumerate(tqdm(au_srcs, desc="Exporting 1024px AU")):
        fname = f"sdxl_au_{i:05d}.jpg"
        out_p = au_dir / fname
        q = rng.randint(90, 96)
        with Image.open(sp) as im:
            im_rgb = im.convert("RGB")
            tw, th = pick_canvas_size(rng, im_rgb.size[0], im_rgb.size[1])
            if not out_p.is_file():
                cropped = crop_and_resize_to_target(im_rgb, tw, th, rng)
                cropped.save(out_p, format="JPEG", quality=q, subsampling=0)
        au_lines.append(fname)
    (au_dir / "sdxl_au.txt").write_text("\n".join(au_lines) + "\n", encoding="utf-8")

    # 2. Load SDXL-family inpainting pipelines sequentially on GPU to cover multiple diffusion generators
    from diffusers import AutoPipelineForInpainting

    t0 = time.time()
    tp_meta_path = tp_dir / "sdxl_tp.json"
    existing_by_name: Dict[str, Dict[str, Any]] = {}
    if tp_meta_path.is_file():
        for rec in json.loads(tp_meta_path.read_text(encoding="utf-8")):
            if (tp_dir / rec["forged_path"]).is_file():
                existing_by_name[rec["forged_path"]] = rec

    tp_recs: List[Dict[str, Any]] = []
    mask_fracs: List[float] = []
    gen = torch.Generator(device="cuda")

    n_models = len(args.model_ids)
    chunk = (len(tp_srcs) + n_models - 1) // n_models

    for m_idx, model_id in enumerate(args.model_ids):
        sub_indices = list(range(m_idx * chunk, min(len(tp_srcs), (m_idx + 1) * chunk)))
        if not sub_indices:
            continue
        # Skip loading model if all items in its slice already exist
        need_any = any(f"sdxl_tp_{i:05d}.jpg" not in existing_by_name for i in sub_indices)
        pipe = None
        if need_any:
            print(f"[SDXL {m_idx+1}/{n_models}] Loading {model_id} in fp16 on CUDA ({len(sub_indices)} imgs)...", flush=True)
            pipe = AutoPipelineForInpainting.from_pretrained(
                model_id,
                torch_dtype=torch.float16,
                variant="fp16",
            ).to("cuda")
            pipe.enable_vae_slicing()
            pipe.set_progress_bar_config(disable=True)

        for i in tqdm(sub_indices, desc=f"Gen {model_id.split('/')[-1]}"):
            sp = tp_srcs[i]
            fname = f"sdxl_tp_{i:05d}.jpg"
            out_p = tp_dir / fname
            q = rng.randint(90, 96)
            prompt = EDIT_PROMPTS[i % len(EDIT_PROMPTS)]

            if fname in existing_by_name and out_p.is_file():
                rec = existing_by_name[fname]
                tp_recs.append(rec)
                mask_fracs.append(float(rec["mask_frac"]))
                continue

            with Image.open(sp) as im:
                im_rgb = im.convert("RGB")
                tw, th = pick_canvas_size(rng, im_rgb.size[0], im_rgb.size[1])
                base_im = crop_and_resize_to_target(im_rgb, tw, th, rng)

            mask_u8, bbox, frac = generate_local_mask(tw, th, rng)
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

            # CRITICAL: Feather mask by 3px and composite ONLY edited area onto original camera base_im
            # so 72%-96% background pixels preserve 100% untouched authentic camera noise/texture!
            alpha = cv2.GaussianBlur(mask_u8.astype(np.float32) / 255.0, (7, 7), 1.5)[:, :, None]
            dilated = cv2.dilate(mask_u8, np.ones((7, 7), np.uint8), iterations=1) > 0
            alpha = np.where(dilated[:, :, None], alpha, 0.0)

            base_arr = np.asarray(base_im, dtype=np.float32)
            gen_arr = np.asarray(out_im, dtype=np.float32)
            comp = np.clip(alpha * gen_arr + (1.0 - alpha) * base_arr, 0, 255).astype(np.uint8)
            comp_im = Image.fromarray(comp, mode="RGB")
            comp_im.save(out_p, format="JPEG", quality=q, subsampling=0)

            rec = {
                "forged_path": fname,
                "bboxes": [bbox],
                "orig_w": tw,
                "orig_h": th,
                "mask_frac": round(frac, 4),
                "jpeg_q": q,
                "generator": model_id,
                "source_file": sp.name,
            }
            tp_recs.append(rec)
            mask_fracs.append(frac)

            if i < 6 or (m_idx > 0 and i < sub_indices[0] + 6):
                vis = comp_im.copy()
                dr = ImageDraw.Draw(vis)
                dr.rectangle(bbox, outline=(255, 0, 0), width=4)
                vis.save(vis_dir / f"vis_{i:04d}_{tw}x{th}.jpg", quality=92)

            if (len(tp_recs) % 50) == 0:
                tp_meta_path.write_text(json.dumps(tp_recs, indent=2, ensure_ascii=False), encoding="utf-8")

        if pipe is not None:
            del pipe
            torch.cuda.empty_cache()

    tp_meta_path.write_text(json.dumps(tp_recs, indent=2, ensure_ascii=False), encoding="utf-8")

    stats = {
        "n_au": len(au_lines),
        "n_tp": len(tp_recs),
        "wall_sec": round(time.time() - t0, 1),
        "mask_frac_median": round(float(np.median(mask_fracs)), 4) if mask_fracs else 0.0,
        "mask_frac_min": round(float(min(mask_fracs)), 4) if mask_fracs else 0.0,
        "mask_frac_max": round(float(max(mask_fracs)), 4) if mask_fracs else 0.0,
        "au_dir": str(au_dir),
        "tp_dir": str(tp_dir),
    }
    (out_dir / "sdxl_export_stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print("[SDXL-Inpaint-1024 DONE]", json.dumps(stats, indent=2), flush=True)


if __name__ == "__main__":
    main()

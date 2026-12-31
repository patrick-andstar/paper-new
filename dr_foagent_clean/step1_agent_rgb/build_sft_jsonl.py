#!/usr/bin/env python3
"""Build strict per-domain 1:1 single-turn SFT dataset (CASIA v2 + IMD2020 + optional FR / AIGC switches).

Follows official ForgeryVCR experts/build_qa_dataset.py ms-swift native <bbox> + objects protocol.
Enforces strict 1:1 real/fake balance INSIDE every individual domain (no cross-domain balancing).
No SHA-256 dedup, no fragile source-group regex splitting.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

os.environ.setdefault("MAX_PIXELS", "1003520")

from PIL import Image, ImageDraw

CLEAN_ROOT = Path("/root/autodl-tmp/dr_foagent_clean")
STEP1_ROOT = CLEAN_ROOT / "step1_agent_rgb"
CASIA2_ROOT = STEP1_ROOT / "train_raw"
IMD20_ROOT = Path("/root/autodl-tmp/phys_train/raw")
SFT_DATA_DIR = STEP1_ROOT / "sft_data"
RESIZED_DIR = STEP1_ROOT / "resized_832_aux"

DEFAULT_SYSTEM_PROMPT = "You are a helpful assistant in natural image tampering detection."
DEFAULT_USER_PROMPT = (
    "Classify this image as real or fake. If it is fake, provide the bounding boxes for the altered areas."
)
IMG_EXTS = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp", ".webp"}


def ensure_832_and_scale_boxes(
    img_path: Path,
    bboxes: List[List[float]],
    domain: str,
    gt_fake: bool,
) -> Optional[Tuple[str, List[List[int]], int, int]]:
    if not img_path.is_file():
        return None
    with Image.open(img_path) as im:
        w, h = im.size
        if w == 832 and h == 832:
            final_path = str(img_path)
            sx, sy = 1.0, 1.0
        else:
            path_hash = hashlib.md5(str(img_path.resolve()).encode("utf-8")).hexdigest()[:8]
            out_p = RESIZED_DIR / domain / ("tp" if gt_fake else "au") / f"{img_path.stem}_{path_hash}.png"
            if not out_p.is_file():
                out_p.parent.mkdir(parents=True, exist_ok=True)
                im.convert("RGB").resize((832, 832), Image.Resampling.LANCZOS).save(out_p, format="PNG")
            final_path = str(out_p)
            sx, sy = 832.0 / float(w), 832.0 / float(h)

    if not gt_fake:
        return final_path, [], w, h

    clean_boxes: List[List[int]] = []
    for box in bboxes:
        if not isinstance(box, (list, tuple)) or len(box) != 4:
            continue
        x1, y1, x2, y2 = [float(v) for v in box]
        if sx != 1.0 or sy != 1.0:
            x1, x2 = x1 * sx, x2 * sx
            y1, y2 = y1 * sy, y2 * sy
        ix1 = max(0, min(832, int(round(min(x1, x2)))))
        iy1 = max(0, min(832, int(round(min(y1, y2)))))
        ix2 = max(0, min(832, int(round(max(x1, x2)))))
        iy2 = max(0, min(832, int(round(max(y1, y2)))))
        if ix2 > ix1 and iy2 > iy1:
            clean_boxes.append([ix1, iy1, ix2, iy2])

    if not clean_boxes:
        return None
    return final_path, clean_boxes, w, h


def load_domain_authentic(au_dir: Path, txt_name: str, domain: str) -> List[Dict[str, Any]]:
    txt = au_dir / txt_name
    if txt.is_file():
        rel_list = [l.split(",", 1)[0].strip() for l in txt.read_text(encoding="utf-8").splitlines() if l.strip()]
        paths = [au_dir / r for r in rel_list]
    else:
        paths = sorted(p for p in au_dir.iterdir() if p.is_file() and p.suffix.lower() in IMG_EXTS)

    out: List[Dict[str, Any]] = []
    bad = 0
    for p in paths:
        res = ensure_832_and_scale_boxes(p, [], domain, gt_fake=False)
        if res is None:
            bad += 1
            continue
        final_p, _, w, h = res
        out.append({"domain": domain, "gt_fake": False, "img_path": final_p, "bboxes": [], "orig_w": w, "orig_h": h})
    print(f"[load {domain}_au] loaded={len(out)}, skipped_missing={bad}", flush=True)
    return out


def load_domain_tampered(
    tp_dir: Path, json_name: str, domain: str, min_box_side: int
) -> List[Dict[str, Any]]:
    jp = tp_dir / json_name
    assert jp.is_file(), f"Missing tampered JSON: {jp}"
    recs = json.loads(jp.read_text(encoding="utf-8"))

    out: List[Dict[str, Any]] = []
    bad_empty = 0
    filtered_tiny = 0
    fullframe_cnt = 0

    for r in recs:
        fp = Path(r["forged_path"])
        if not fp.is_absolute():
            fp = tp_dir / fp
        res = ensure_832_and_scale_boxes(fp, r.get("bboxes", []), domain, gt_fake=True)
        if res is None:
            bad_empty += 1
            continue
        final_p, boxes, w, h = res
        if min_box_side > 0:
            # Plan v2: filter fake images where max(w, h) < min_box_side across all boxes
            max_side = max(max(b[2] - b[0], b[3] - b[1]) for b in boxes)
            if max_side < min_box_side:
                filtered_tiny += 1
                continue
        max_box_area_frac = max(((b[2] - b[0]) * (b[3] - b[1])) / (832.0 * 832.0) for b in boxes)
        if max_box_area_frac >= 0.95:
            fullframe_cnt += 1
        out.append({"domain": domain, "gt_fake": True, "img_path": final_p, "bboxes": boxes, "orig_w": w, "orig_h": h})

    ff_rate = fullframe_cnt / max(1, len(out))
    print(
        f"[load {domain}_tp] raw={len(recs)}, kept={len(out)}, bad_empty={bad_empty}, "
        f"filtered_tiny(max(w,h)<{min_box_side})={filtered_tiny}, "
        f"fullframe_box(>=0.95)={fullframe_cnt}/{len(out)} ({ff_rate*100:.2f}%)",
        flush=True,
    )
    if len(out) > 0 and ff_rate > 0.20:
        print(
            f"[WARN {domain}_tp] High full-frame box ratio ({ff_rate*100:.1f}%): ensure this domain is "
            f"localized editing/inpainting (NOT full-image synthesis with dummy full-frame boxes).",
            flush=True,
        )
    return out


def to_swift_record(item: Dict[str, Any]) -> Dict[str, Any]:
    if not item["gt_fake"]:
        return {
            "messages": [
                {"role": "user", "content": f"<image>{DEFAULT_USER_PROMPT}"},
                {"role": "assistant", "content": "<answer>real</answer>"},
            ],
            "images": [item["img_path"]],
            "domain": item["domain"],
            "gt_fake": False,
        }
    boxes = item["bboxes"]
    bbox_tokens = "<bbox>" * len(boxes)
    return {
        "messages": [
            {"role": "user", "content": f"<image>{DEFAULT_USER_PROMPT}"},
            {"role": "assistant", "content": f"<answer>fake, {bbox_tokens}</answer>"},
        ],
        "images": [item["img_path"]],
        "objects": {"bbox": boxes},
        "domain": item["domain"],
        "gt_fake": True,
    }


def stratified_split(
    items: List[Dict[str, Any]], val_ratio: float, seed: int
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    rng = random.Random(seed)
    buckets: Dict[Tuple[str, bool], List[Dict[str, Any]]] = {}
    for x in items:
        buckets.setdefault((x["domain"], x["gt_fake"]), []).append(x)

    train_list: List[Dict[str, Any]] = []
    val_list: List[Dict[str, Any]] = []
    for key in sorted(buckets.keys()):
        grp = list(buckets[key])
        rng.shuffle(grp)
        n_val = max(1, int(round(len(grp) * val_ratio)))
        val_list.extend(grp[:n_val])
        train_list.extend(grp[n_val:])

    rng.shuffle(train_list)
    rng.shuffle(val_list)
    return train_list, val_list


def resolve_domain_subdirs(root: Path, au_candidates: Tuple[str, ...], tp_candidates: Tuple[str, ...]) -> Tuple[Path, str, Path, str]:
    au_dir = None
    for cand in au_candidates:
        if (root / cand).is_dir():
            au_dir = root / cand
            break
    assert au_dir is not None, f"Could not find authentic subdir under {root} (tried {au_candidates})"
    txt_files = sorted(au_dir.glob("*.txt"))
    au_txt = txt_files[0].name if txt_files else "__none__.txt"

    tp_dir = None
    for cand in tp_candidates:
        if (root / cand).is_dir():
            tp_dir = root / cand
            break
    assert tp_dir is not None, f"Could not find tampered subdir under {root} (tried {tp_candidates})"
    json_files = sorted(tp_dir.glob("*.json"))
    assert json_files, f"No bbox JSON found under {tp_dir}"
    tp_json = json_files[0].name
    return au_dir, au_txt, tp_dir, tp_json


def verify_template_and_vis(train_recs: List[Dict[str, Any]], vis_dir: Path, n_check: int = 30) -> None:
    sys.path.insert(0, "/root/autodl-tmp/ForgeryVCR/eval")
    from evaluate import parse_model_response_strict
    from swift.llm import get_model_tokenizer, get_template

    model_path = "/root/autodl-tmp/ForgeryVCR/weights/ForgeryVCR/GRPO"
    _, processor = get_model_tokenizer(model_path, load_model=False)
    template = get_template("qwen3_vl", processor, default_system=DEFAULT_SYSTEM_PROMPT)
    template.set_mode("train")

    fake_recs = [r for r in train_recs if r["gt_fake"]]
    real_recs = [r for r in train_recs if not r["gt_fake"]]
    check_set = fake_recs[:n_check] + real_recs[: min(10, len(real_recs))]

    max_len = 0
    vis_dir.mkdir(parents=True, exist_ok=True)
    vis_saved = 0

    for idx, rec in enumerate(check_set):
        enc = template.encode(rec)
        seq_len = len(enc["input_ids"])
        max_len = max(max_len, seq_len)
        assert seq_len <= 1536, f"Sample exceeds max_length=1536: len={seq_len}"
        valid_ids = [t for t in enc["labels"] if t != -100]
        dec = processor.tokenizer.decode(valid_ids, skip_special_tokens=False)
        pred_fake, parsed_boxes = parse_model_response_strict(dec)
        assert pred_fake == rec["gt_fake"], f"Roundtrip label mismatch: {dec}"
        if rec["gt_fake"]:
            gt_boxes = rec["objects"]["bbox"]
            expected_n = len(gt_boxes)
            assert len(parsed_boxes) == expected_n, f"Box count mismatch: {len(parsed_boxes)} != {expected_n} ({dec})"
            # Numeric coordinate roundtrip assertion (allow <= 2px rounding from [0,1000] <-> 832 quantization)
            for gb, pb in zip(gt_boxes, parsed_boxes):
                pb832 = [int(round(c * 832.0 / 1000.0)) for c in pb]
                max_err = max(abs(a - b) for a, b in zip(gb, pb832))
                assert max_err <= 2, f"Bbox coord roundtrip drift > 2px: gt={gb}, backproj={pb832}, raw1000={pb}"
            if vis_saved < 10:
                im = Image.open(rec["images"][0]).convert("RGB")
                draw = ImageDraw.Draw(im)
                for b in gt_boxes:
                    draw.rectangle(b, outline=(255, 0, 0), width=3)
                for b in parsed_boxes:
                    # Overlay qwen1000 back-projected to 832 in green to confirm exact overlap
                    b832 = [int(round(c * 832.0 / 1000.0)) for c in b]
                    draw.rectangle(b832, outline=(0, 255, 0), width=2)
                im.save(vis_dir / f"check_{vis_saved:02d}_{rec['domain']}.png")
                vis_saved += 1

    print(
        f"[VERIFY PASS] Checked {len(check_set)} samples via ms-swift qwen3_vl template: "
        f"100% roundtrip match, max_seq_len={max_len} (<=1536), saved {vis_saved} visual checks -> {vis_dir}",
        flush=True,
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--val-ratio", type=float, default=0.05)
    ap.add_argument("--min-box-side", type=int, default=32, help="Filter fake images whose max(w,h) < side; 0 disables")
    ap.add_argument(
        "--casia2-per-class",
        type=int,
        default=1000,
        help="Cap CASIA2 per-class samples (au & tp each) to control old-domain ratio; <=0 uses all CASIA2 tp",
    )
    ap.add_argument("--fr-dir", default="", help="Optional FantasticReality dir (enforces strict FR 1:1 internally)")
    ap.add_argument(
        "--fr-per-class",
        type=int,
        default=1000,
        help="Per-class cap for FR (au & tp each, strict 1:1) when --fr-dir is enabled; <=0 uses all min(au, tp)",
    )
    ap.add_argument(
        "--fr-tp-cap",
        type=int,
        default=-1,
        help="Deprecated alias for --fr-per-class (kept for CLI backward compatibility)",
    )
    ap.add_argument(
        "--aigc-dir",
        default="",
        help=(
            "Optional zero-leakage localized Diffusion editing/inpainting dataset dir "
            "(au/tp subdirs with per-image bbox JSON, strict 1:1 internally; NOT full-image synthesis)"
        ),
    )
    ap.add_argument("--aigc-name", default="aigc", help="Domain label for --aigc-dir samples")
    ap.add_argument(
        "--aigc-per-class",
        type=int,
        default=600,
        help="Per-class cap for AIGC (au & tp each, strict 1:1) when --aigc-dir is enabled; <=0 uses all min(au, tp)",
    )
    ap.add_argument(
        "--extra-domain",
        action="append",
        default=[],
        help=(
            "Repeatable extra localized domain in format 'name:root_dir:per_class' "
            "(strict 1:1 internally; counted as modern AIGC/Diffusion domain)"
        ),
    )
    ap.add_argument(
        "--out-dir",
        default=str(SFT_DATA_DIR),
        help="Output directory for JSONL & stats (use a fresh dir for Phase 2 multi-domain SFT to preserve Phase 1)",
    )
    ap.add_argument("--verify-only", action="store_true")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    rng = random.Random(args.seed)

    # 1. Load CASIA v2 (strict 1:1 with old-domain cap)
    c2_au = load_domain_authentic(CASIA2_ROOT / "casia2_au", "casia2_au.txt", "casia2")
    c2_tp = load_domain_tampered(CASIA2_ROOT / "casia2_tp", "casia2_tp.json", "casia2", args.min_box_side)
    n_c2_max = min(len(c2_au), len(c2_tp))
    n_c2 = min(n_c2_max, args.casia2_per_class) if args.casia2_per_class > 0 else n_c2_max
    c2_au_bal = rng.sample(c2_au, n_c2)
    c2_tp_bal = rng.sample(c2_tp, n_c2)

    # 2. Load IMD2020 (ALWAYS strict 1:1 internally; never cross-filled by another domain)
    imd_au = load_domain_authentic(IMD20_ROOT / "imd20_au", "imd20_au.txt", "imd2020")
    imd_tp = load_domain_tampered(IMD20_ROOT / "imd20_tp", "imd20_tp.json", "imd2020", args.min_box_side)
    n_imd = min(len(imd_au), len(imd_tp))
    imd_au_bal = rng.sample(imd_au, n_imd)
    imd_tp_bal = rng.sample(imd_tp, n_imd)

    selected: List[Dict[str, Any]] = []
    selected.extend(c2_au_bal + c2_tp_bal + imd_au_bal + imd_tp_bal)
    old_n = 2 * n_c2
    modern_ps_n = 2 * n_imd
    aigc_n = 0

    # 3. Optional FantasticReality (strict 1:1 internally)
    if args.fr_dir:
        fr_root = Path(args.fr_dir)
        fr_au_dir, fr_au_txt, fr_tp_dir, fr_tp_json = resolve_domain_subdirs(
            fr_root, ("fr_au", "au", "authentic"), ("fr_tp", "tp", "tampered")
        )
        fr_au = load_domain_authentic(fr_au_dir, fr_au_txt, "fantastic_reality")
        fr_tp = load_domain_tampered(fr_tp_dir, fr_tp_json, "fantastic_reality", args.min_box_side)
        fr_cap = args.fr_tp_cap if args.fr_tp_cap >= 0 else args.fr_per_class
        n_fr_max = min(len(fr_au), len(fr_tp))
        n_fr = min(n_fr_max, fr_cap) if fr_cap > 0 else n_fr_max
        fr_au_bal = rng.sample(fr_au, n_fr)
        fr_tp_bal = rng.sample(fr_tp, n_fr)
        selected.extend(fr_au_bal + fr_tp_bal)
        modern_ps_n += 2 * n_fr

    # 4. Optional zero-leakage modern AIGC/Diffusion domain (strict 1:1 internally)
    if args.aigc_dir:
        aigc_root = Path(args.aigc_dir)
        a_au_dir, a_au_txt, a_tp_dir, a_tp_json = resolve_domain_subdirs(
            aigc_root,
            (f"{args.aigc_name}_au", "aigc_au", "au", "authentic", "real"),
            (f"{args.aigc_name}_tp", "aigc_tp", "tp", "tampered", "fake"),
        )
        a_au = load_domain_authentic(a_au_dir, a_au_txt, args.aigc_name)
        a_tp = load_domain_tampered(a_tp_dir, a_tp_json, args.aigc_name, args.min_box_side)
        n_a_max = min(len(a_au), len(a_tp))
        n_a = min(n_a_max, args.aigc_per_class) if args.aigc_per_class > 0 else n_a_max
        a_au_bal = rng.sample(a_au, n_a)
        a_tp_bal = rng.sample(a_tp, n_a)
        selected.extend(a_au_bal + a_tp_bal)
        aigc_n += 2 * n_a

    # 5. Optional repeatable extra localized modern domains (each strict 1:1 internally)
    extra_names: List[str] = []
    for spec in args.extra_domain or []:
        parts = spec.split(":")
        assert len(parts) == 3, f"Invalid --extra-domain spec (expected name:root_dir:per_class): {spec}"
        ex_name, ex_root_s, ex_cap_s = parts[0].strip(), parts[1].strip(), int(parts[2].strip())
        ex_root = Path(ex_root_s)
        ex_au_dir, ex_au_txt, ex_tp_dir, ex_tp_json = resolve_domain_subdirs(
            ex_root,
            (f"{ex_name}_au", "sdxl_au", "realvis_au", "tgif2_au", "aigc_au", "au", "authentic", "real"),
            (f"{ex_name}_tp", "sdxl_tp", "realvis_tp", "tgif2_tp", "aigc_tp", "tp", "tampered", "fake"),
        )
        ex_au = load_domain_authentic(ex_au_dir, ex_au_txt, ex_name)
        ex_tp = load_domain_tampered(ex_tp_dir, ex_tp_json, ex_name, args.min_box_side)
        n_ex_max = min(len(ex_au), len(ex_tp))
        n_ex = min(n_ex_max, ex_cap_s) if ex_cap_s > 0 else n_ex_max
        selected.extend(rng.sample(ex_au, n_ex) + rng.sample(ex_tp, n_ex))
        aigc_n += 2 * n_ex
        extra_names.append(ex_name)

    modern_n = modern_ps_n + aigc_n

    # Hard guard: verify strict 1:1 balance inside EVERY domain before stratified split
    def _counts(lst: List[Dict[str, Any]]) -> Dict[str, Dict[str, int]]:
        d: Dict[str, Dict[str, int]] = {}
        for x in lst:
            k = x["domain"]
            d.setdefault(k, {"au": 0, "tp": 0})
            d[k]["tp" if x["gt_fake"] else "au"] += 1
        return d

    pre_split_counts = _counts(selected)
    for dom, c in pre_split_counts.items():
        assert c["au"] == c["tp"], f"Per-domain 1:1 balance violated for '{dom}': {c}"

    train_raw, val_raw = stratified_split(selected, args.val_ratio, args.seed)
    train_swift = [to_swift_record(x) for x in train_raw]
    val_swift = [to_swift_record(x) for x in val_raw]

    stats = {
        "seed": args.seed,
        "min_box_side": args.min_box_side,
        "casia2_per_class": n_c2,
        "fr_enabled": bool(args.fr_dir),
        "aigc_enabled": bool(args.aigc_dir or extra_names),
        "aigc_name": args.aigc_name if args.aigc_dir else (",".join(extra_names) if extra_names else None),
        "extra_domains": extra_names,
        "old_domain_n": old_n,
        "modern_ps_n": modern_ps_n,
        "aigc_n": aigc_n,
        "modern_domain_n": modern_n,
        "old_to_modern_ratio": round(old_n / max(1, modern_n), 3),
        "total_selected": len(selected),
        "pre_split_breakdown": pre_split_counts,
        "train_n": len(train_swift),
        "val_n": len(val_swift),
        "train_breakdown": _counts(train_swift),
        "val_breakdown": _counts(val_swift),
    }
    print("\n=== SFT Dataset Summary ===")
    print(json.dumps(stats, indent=2))

    # Verify ms-swift template encoding & bbox roundtrip (incl. numeric coords)
    verify_template_and_vis(train_swift, out_dir / "bbox_sanity_vis", n_check=30)

    if args.verify_only:
        print("[VERIFY-ONLY] Skipped writing JSONL.")
        return

    out_dir.mkdir(parents=True, exist_ok=True)
    # Strip helper keys before saving ms-swift JSONL
    def _write_jsonl(path: Path, recs: List[Dict[str, Any]]) -> None:
        with path.open("w", encoding="utf-8") as f:
            for r in recs:
                clean = {k: v for k, v in r.items() if k in ("messages", "images", "objects")}
                f.write(json.dumps(clean, ensure_ascii=False) + "\n")

    _write_jsonl(out_dir / "train_sft.jsonl", train_swift)
    _write_jsonl(out_dir / "val_sft.jsonl", val_swift)
    (out_dir / "sft_build_stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print(f"[DONE] Wrote train_sft.jsonl ({len(train_swift)}) and val_sft.jsonl ({len(val_swift)}) -> {out_dir}")


if __name__ == "__main__":
    main()

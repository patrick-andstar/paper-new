#!/usr/bin/env python3
"""Stage-1 P5-Zero Probe (~2.5 min GPU, ZERO retraining):
Tests clean 4C-v2 (stageB_joint/checkpoint-12, with FIXED fp32 Aligner loading!) using:
  1) z_sus: 4C-v2 with CB-CBC patched compact suspect box P_sus
  2) z_ref: SAME 4C-v2 with View 2 replaced by SAME-IMAGE clean reference P_ref (Global & Heatmap identical!)
  3) z_rel = z_sus - z_ref: Within-image self-referential difference (exact algebraic cancellation of global
     domain/codec/gray-bar bias!).

Evaluates on 386 targeted items (ALL SID-P1 149 [incl. all 37 patched], ALL GRIP 40, ALL DSO 57,
Korus 60, AutoSplice 80) and computes EXACT full-suite SID-P1 (500) & GRIP (160) end-to-end ACC/AUROC.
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

from eval_routeA_end2end import build_prompt_text  # noqa: E402
from metrics_and_io import save_json  # noqa: E402
from run_arbiter_vlm import render_3views  # noqa: E402


def safe_auc(y: List[int], s: List[float]) -> Optional[float]:
    if len(y) < 2 or len(set(y)) < 2:
        return None
    return float(roc_auc_score(y, s))


def barf_fuse(a: float, b: float, zv: float, delta_max: float = 0.50, temp: float = 3.5, kappa: float = 0.8, beta: float = 4.5, confirm_only: bool = False, rp1_only: bool = False) -> float:
    z_sum = a + b
    rp = a > 0.0
    pp = b > 0.0
    if rp == pp:
        return z_sum
    e = math.tanh(zv / temp)
    if rp:
        return z_sum + math.exp(-kappa * abs(z_sum)) * delta_max * e
    if rp1_only:
        return z_sum
    if confirm_only and e < 0.0:
        return z_sum
    return z_sum + math.exp(-beta * max(0.0, b)) * math.exp(-kappa * abs(z_sum)) * delta_max * e


def load_v2_fp32_safe(model_path: str, adapter_path: str):
    from peft import PeftModel
    from transformers import AutoProcessor
    try:
        from transformers import AutoModelForImageTextToText as AutoVLMModel
    except ImportError:
        from transformers import AutoModelForVision2Seq as AutoVLMModel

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
    # FIX bf16 Aligner truncation bug: promote visual merger & deepstack to fp32 BEFORE PeftModel wraps them!
    vis = getattr(getattr(base, "model", base), "visual", None)
    if vis is not None:
        if hasattr(vis, "merger"):
            vis.merger.float()
        if hasattr(vis, "deepstack_merger_list"):
            for m in vis.deepstack_merger_list:
                m.float()
    model = PeftModel.from_pretrained(base, adapter_path)
    for n, p in model.named_parameters():
        if "lora_" in n or "modules_to_save" in n:
            assert p.dtype == torch.float32 or "lora_" in n, f"Unexpected dtype {p.dtype} on {n}"
            p.data = p.data.float()
    model.eval()
    print("[LOAD] 4C-v2 loaded with fp32-safe Aligner (bf16 truncation bug fixed!)", flush=True)
    return model, processor, prompt_text, fake_id, real_id


@torch.no_grad()
def score_boxes(model, processor, prompt_text: str, fake_id: int, real_id: int, items: List[Dict[str, Any]], box_key: str, bs: int = 4) -> List[float]:
    out = []
    with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
        for i in tqdm(range(0, len(items), bs), desc=f"4C-v2 [{box_key}]"):
            chunk = items[i : i + bs]
            imgs = []
            for it in chunk:
                imgs.extend(render_3views(it["native_path"], it["pm832_lb_path"], it[box_key], canvas_size=832))
            inp = processor(text=[prompt_text] * len(chunk), images=imgs, padding=True, return_tensors="pt").to("cuda", non_blocking=True)
            last = model(**inp, use_cache=False, logits_to_keep=1).logits[:, -1, :].float()
            zs = (last[:, fake_id] - last[:, real_id]).cpu().tolist()
            out.extend([float(v) for v in zs])
    return out


def eval_full_suite(all_rows: List[Dict[str, Any]], split_name: str, smap: Dict[str, float], **bkw) -> Dict[str, Any]:
    gts, scs = [], []
    c = w2r = r2w = fp = au = 0
    for r in all_rows:
        zf = float(r["z_sum"])
        if r["dis"] and bkw.get("active", True):
            k = f"{split_name}:{r['idx']}_{int(r['rp'])}"
            zf = barf_fuse(
                float(r["a"]), float(r["b"]), smap[k],
                delta_max=bkw.get("delta_max", 0.50),
                temp=bkw.get("temp", 3.5),
                kappa=bkw.get("kappa", 0.8),
                beta=bkw.get("beta", 4.5),
                confirm_only=bkw.get("confirm_only", False),
                rp1_only=bkw.get("rp1_only", False),
            )
            if (zf > 0) != (float(r["z_sum"]) > 0):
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
    return {
        "acc": round(c / len(all_rows), 4),
        "auroc": round(safe_auc(gts, scs) or 0.0, 4),
        "fpr": round(fp / max(1, au), 4),
        "net": w2r - r2w,
        "w2r": w2r,
        "r2w": r2w,
    }


def main() -> None:
    t0 = time.time()
    pkg = json.loads((PROBE_ROOT / "v4_probe_manifest.json").read_text())
    items = pkg["dis_items"]

    # Select 386 targeted items: ALL SID-P1 (149), ALL GRIP (40), ALL DSO (57), Korus (60), AutoSplice (80)
    rng = np.random.default_rng(20270101)
    sel: List[Dict[str, Any]] = []
    for sp, ds_f, cap in [
        ("eval_sid_p1", None, 9999),
        ("eval_grip", None, 9999),
        ("eval_classic7", "dso", 9999),
        ("eval_classic7", "korus", 60),
        ("eval_autosplice", None, 80),
    ]:
        sub = [x for x in items if x["split"] == sp and (ds_f is None or x["dataset"] == ds_f)]
        if len(sub) > cap:
            idxs = sorted(rng.choice(len(sub), size=cap, replace=False).tolist())
            sub = [sub[i] for i in idxs]
        sel.extend(sub)

    model, proc, ptxt, fid, rid = load_v2_fp32_safe(
        str(CLEAN_ROOT / "models/Qwen3-VL-4B-Instruct"),
        str(CLEAN_ROOT / "step4_arbiter/runs_4c_v2_routeA/stageB_joint/checkpoint-12"),
    )

    zs_sus = score_boxes(model, proc, ptxt, fid, rid, sel, "sus_xyxy", bs=4)
    zs_ref = score_boxes(model, proc, ptxt, fid, rid, sel, "ref_xyxy", bs=4)

    rows = []
    for it, zs, zr in zip(sel, zs_sus, zs_ref):
        rows.append({
            "key": it["key"],
            "split": it["split"],
            "dataset": it["dataset"],
            "gt_fake": it["gt_fake"],
            "rp": it["rp"],
            "b": it["b"],
            "z_sum": it["z_sum"],
            "crop_source": it["crop_source"],
            "ref_iou": it["ref_meta"]["ref_iou"],
            "z_sus": round(zs, 5),
            "z_ref": round(zr, 5),
            "z_rel": round(zs - zr, 5),
        })

    print("\n================ [P5-Zero] 4C-v2 (Patched Box) vs Self-Ref (z_sus - z_ref) ================")
    groups = [
        ("GRIP (real PNG, 40)", [r for r in rows if r["split"] == "eval_grip"]),
        ("DSO (PNG, 57)", [r for r in rows if r["dataset"] == "dso"]),
        ("Korus (TIF, 60)", [r for r in rows if r["dataset"] == "korus"]),
        ("AutoSplice (JPG, 80)", [r for r in rows if r["split"] == "eval_autosplice"]),
        ("SID-P1 ALL (149)", [r for r in rows if r["split"] == "eval_sid_p1"]),
        ("SID-P1 rp=1 (94)", [r for r in rows if r["split"] == "eval_sid_p1" and r["rp"]]),
        ("SID-P1 patched-37", [r for r in rows if r["split"] == "eval_sid_p1" and r["crop_source"] == "rgb_box_patched"]),
        ("SID-P1 rp=0 (55)", [r for r in rows if r["split"] == "eval_sid_p1" and not r["rp"]]),
    ]
    print(f"{'Group':22s} | {'N':>3s} | {'z_sus mean (AU/TP) AUC':>29s} | {'z_rel mean (AU/TP) AUC':>29s} | {'z_ref_mean':>10s}")
    m_sus, m_rel = [], []
    summary_g = {}
    for name, sub in groups:
        y = [int(r["gt_fake"]) for r in sub]
        zs = np.asarray([r["z_sus"] for r in sub])
        zr = np.asarray([r["z_ref"] for r in sub])
        zl = np.asarray([r["z_rel"] for r in sub])
        y_arr = np.asarray(y)
        aus, tps = zs[y_arr == 0].mean(), zs[y_arr == 1].mean()
        aul, tpl = zl[y_arr == 0].mean(), zl[y_arr == 1].mean()
        as1, al1 = safe_auc(y, zs.tolist()), safe_auc(y, zl.tolist())
        if name in ("GRIP (real PNG, 40)", "DSO (PNG, 57)", "Korus (TIF, 60)", "AutoSplice (JPG, 80)", "SID-P1 ALL (149)"):
            m_sus.append(float(zs.mean()))
            m_rel.append(float(zl.mean()))
        summary_g[name] = {
            "n": len(sub),
            "z_sus_mean": round(float(zs.mean()), 3), "z_sus_au": round(float(aus), 3), "z_sus_tp": round(float(tps), 3), "z_sus_auc": round(as1 or 0.0, 4),
            "z_rel_mean": round(float(zl.mean()), 3), "z_rel_au": round(float(aul), 3), "z_rel_tp": round(float(tpl), 3), "z_rel_auc": round(al1 or 0.0, 4),
            "z_ref_mean": round(float(zr.mean()), 3),
        }
        print(f"{name:22s} | {len(sub):3d} | {zs.mean():+6.2f} ({aus:+5.2f}/{tps:+5.2f}) {as1:.4f} | {zl.mean():+6.2f} ({aul:+5.2f}/{tpl:+5.2f}) {al1:.4f} | {zr.mean():+10.2f}")

    s1, s2 = float(np.std(m_sus)), float(np.std(m_rel))
    print(f"  >> Cross-domain std(z_mean): z_sus={s1:.3f} -> z_rel={s2:.3f} (reduction={100*(1-s2/max(s1,1e-6)):+.1f}%)")

    # Exact full-suite evaluation on SID-P1 (500) and GRIP (160)
    smap_sus = {r["key"]: r["z_sus"] for r in rows}
    smap_rel = {r["key"]: r["z_rel"] for r in rows}
    smap_hyb = {r["key"]: 0.5 * r["z_sus"] + 0.5 * r["z_rel"] for r in rows}

    print("\n================ [P5-Zero] EXACT FULL-SUITE SID-P1 (500) & GRIP (160) END-TO-END ================")
    all_rows_by = pkg["all_rows_by_suite"]
    e2e = {}
    for label, smap, bkw in [
        ("0_cbcbc_baseline", {}, dict(active=False)),
        ("1_v2_patched_sus + barf(b4.5)", smap_sus, dict(delta_max=0.50, temp=3.5, beta=4.5)),
        ("2_v2_patched_sus + barf(confOnly)", smap_sus, dict(delta_max=0.50, temp=3.5, beta=4.5, confirm_only=True)),
        ("3_v2_selfref(sus-ref) + barf(b4.5)", smap_rel, dict(delta_max=0.50, temp=2.0, beta=4.5)),
        ("4_v2_selfref(sus-ref) + barf(confOnly)", smap_rel, dict(delta_max=0.50, temp=2.0, beta=4.5, confirm_only=True)),
        ("5_v2_selfref(sus-ref) + rp1Only", smap_rel, dict(delta_max=0.50, temp=2.0, rp1_only=True)),
        ("6_v2_hybrid(0.5sus+0.5rel) + barf", smap_hyb, dict(delta_max=0.50, temp=3.0, beta=4.5)),
    ]:
        p1m = eval_full_suite(all_rows_by["eval_sid_p1"], "eval_sid_p1", smap, **bkw)
        grm = eval_full_suite(all_rows_by["eval_grip"], "eval_grip", smap, **bkw)
        e2e[label] = {"sid_p1": p1m, "grip": grm}
        print(f"{label:42s} | SID-P1: ACC={p1m['acc']*100:5.2f}% ({p1m['net']:+d}: +{p1m['w2r']}/-{p1m['r2w']}) AUC={p1m['auroc']:.4f} FPR={p1m['fpr']*100:4.1f}% | GRIP: ACC={grm['acc']*100:5.2f}% ({grm['net']:+d}) AUC={grm['auroc']:.4f}")

    save_json(PROBE_ROOT / "p5_zero_v2_selfref.json", {
        "wall_sec": round(time.time() - t0, 1),
        "std_sus": round(s1, 4),
        "std_rel": round(s2, 4),
        "groups": summary_g,
        "end2end": e2e,
        "rows": rows,
    })
    print(f"[SAVED] {PROBE_ROOT / 'p5_zero_v2_selfref.json'} in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()

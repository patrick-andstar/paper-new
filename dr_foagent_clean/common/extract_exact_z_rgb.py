#!/usr/bin/env python3
"""Exact 0-fallback z_rgb extraction via 1-step HF prefill appended with '<answer>'.

Accelerated with:
  - attn_implementation="sdpa" (matches training kernel, uses PyTorch 2.11 built-in Flash/MemEff SDPA)
  - logits_to_keep=1 (avoids projecting 725 unused prefix positions over 152k vocab; mathematically identical)
  - Background prefetch queue overlapping PNG decode + processor() on CPU with GPU prefill
"""

from __future__ import annotations

import argparse
import json
import os
import queue
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

os.environ.setdefault("MAX_PIXELS", "1003520")

import torch
from PIL import Image
from tqdm import tqdm
from transformers import AutoProcessor

try:
    from transformers import AutoModelForImageTextToText as AutoVLMModel
except ImportError:
    from transformers import AutoModelForVision2Seq as AutoVLMModel

DEFAULT_SYSTEM_PROMPT = "You are a helpful assistant in natural image tampering detection."
DEFAULT_USER_PROMPT = (
    "Classify this image as real or fake. If it is fake, provide the bounding boxes for the altered areas."
)


def extract_exact_z_rgb(
    model_path: str,
    records: Sequence[Dict[str, Any]],
    system_prompt: str = DEFAULT_SYSTEM_PROMPT,
    user_prompt: str = DEFAULT_USER_PROMPT,
    batch_size: int = 32,
) -> List[Dict[str, Any]]:
    t0 = time.time()
    processor = AutoProcessor.from_pretrained(model_path, trust_remote_code=True)
    processor.tokenizer.padding_side = "left"
    if processor.tokenizer.pad_token_id is None:
        processor.tokenizer.pad_token = processor.tokenizer.eos_token

    fake_ids = processor.tokenizer.encode("fake", add_special_tokens=False)
    real_ids = processor.tokenizer.encode("real", add_special_tokens=False)
    assert len(fake_ids) == 1 and len(real_ids) == 1, f"Non-single token ids: fake={fake_ids}, real={real_ids}"
    fake_id, real_id = fake_ids[0], real_ids[0]

    # Single fixed prompt template reused across all samples
    msgs = [
        {"role": "system", "content": system_prompt},
        {
            "role": "user",
            "content": [
                {"type": "image"},
                {"type": "text", "text": user_prompt},
            ],
        },
    ]
    prompt_str = processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True) + "<answer>"

    print(
        f"[exact_z_rgb] model={model_path} fake_id={fake_id} real_id={real_id} "
        f"n={len(records)} bs={batch_size} attn=sdpa logits_to_keep=1",
        flush=True,
    )

    model = AutoVLMModel.from_pretrained(
        model_path,
        torch_dtype=torch.bfloat16,
        attn_implementation="sdpa",
        device_map="auto",
        trust_remote_code=True,
    )
    model.eval()

    # Overlap CPU image loading + processor tensorization with GPU forward
    prefetch_q: "queue.Queue[Optional[Tuple[List[Dict[str, Any]], Any, Optional[BaseException]]]]" = queue.Queue(maxsize=3)
    stop_evt = threading.Event()

    def _producer() -> None:
        try:
            for start in range(0, len(records), batch_size):
                if stop_evt.is_set():
                    break
                batch = list(records[start : start + batch_size])
                images = []
                for rec in batch:
                    with Image.open(rec["img_832_path"]) as im:
                        images.append(im.convert("RGB"))
                texts = [prompt_str] * len(batch)
                inputs = processor(
                    text=texts,
                    images=images,
                    padding=True,
                    return_tensors="pt",
                )
                prefetch_q.put((batch, inputs, None))
        except BaseException as exc:  # noqa: BLE001
            prefetch_q.put(([], None, exc))
        finally:
            prefetch_q.put(None)

    prod_thread = threading.Thread(target=_producer, daemon=True)
    prod_thread.start()

    results: List[Dict[str, Any]] = []
    top1_hits = 0
    n_batches = (len(records) + batch_size - 1) // batch_size

    try:
        with tqdm(total=n_batches, desc="HF exact z_rgb") as pbar:
            while True:
                item = prefetch_q.get()
                if item is None:
                    break
                batch, inputs, err = item
                if err is not None:
                    raise err
                inputs = inputs.to(model.device, non_blocking=True)
                with torch.inference_mode():
                    outputs = model(**inputs, use_cache=False, logits_to_keep=1)
                    last_logits = outputs.logits[:, -1, :].float()

                for i, rec in enumerate(batch):
                    l_fake = float(last_logits[i, fake_id].item())
                    l_real = float(last_logits[i, real_id].item())
                    z_rgb = l_fake - l_real
                    p_rgb = float(torch.sigmoid(torch.tensor(z_rgb)).item())
                    top1_id = int(torch.argmax(last_logits[i]).item())
                    is_hit = top1_id in (fake_id, real_id)
                    if is_hit:
                        top1_hits += 1
                    results.append(
                        {
                            "idx": rec["idx"],
                            "dataset": rec["dataset"],
                            "z_rgb_exact": round(z_rgb, 6),
                            "p_rgb_exact": round(p_rgb, 6),
                            "logit_fake": round(l_fake, 6),
                            "logit_real": round(l_real, 6),
                            "top1_token": processor.tokenizer.decode([top1_id]),
                            "top1_is_real_or_fake": is_hit,
                        }
                    )
                pbar.update(1)
    finally:
        stop_evt.set()
        prod_thread.join(timeout=5.0)
        del model
        torch.cuda.empty_cache()

    dt = time.time() - t0
    print(
        f"[exact_z_rgb] Done {len(results)} samples in {dt:.1f}s "
        f"(top1_is_real_or_fake={top1_hits}/{len(results)} = {top1_hits/max(1,len(results))*100:.2f}%, fallback=0)",
        flush=True,
    )
    return results


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_path", required=True)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--batch_size", type=int, default=32)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    recs = json.loads(Path(args.manifest).read_text(encoding="utf-8"))
    if args.limit > 0:
        recs = recs[: args.limit]
    out = extract_exact_z_rgb(args.model_path, recs, batch_size=args.batch_size)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()

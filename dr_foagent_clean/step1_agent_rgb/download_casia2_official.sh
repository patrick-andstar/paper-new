#!/usr/bin/env bash
set -euo pipefail

export HF_ENDPOINT=https://hf-mirror.com
export HF_HOME=/root/autodl-tmp/hf-cache
PY=/root/autodl-tmp/envs/forgeryvcr/bin/python

ROOT=/root/autodl-tmp/dr_foagent_clean/step1_agent_rgb
RAW_DL="${ROOT}/raw_dl"
TRAIN_RAW="${ROOT}/train_raw"

mkdir -p "${RAW_DL}/datasets/train/sft" "${TRAIN_RAW}"

if [[ -f "${TRAIN_RAW}/casia2_au/casia2_au.txt" && -f "${TRAIN_RAW}/casia2_tp/casia2_tp.txt" ]]; then
    echo "[SKIP] CASIA v2 already extracted at ${TRAIN_RAW}"
else
    echo "=== Fast multi-connection download of official CASIA v2 from hf-mirror.com ==="
    "${PY}" - << 'EOF'
import concurrent.futures
import os
import time
import urllib.request
from pathlib import Path

BASE_URL = "https://hf-mirror.com/datasets/ForgeryVCR-Team/ForgeryVCR/resolve/main/datasets/train/sft"
OUT_DIR = Path("/root/autodl-tmp/dr_foagent_clean/step1_agent_rgb/raw_dl/datasets/train/sft")
OUT_DIR.mkdir(parents=True, exist_ok=True)
CHUNK_SIZE = 16 * 1024 * 1024  # 16 MiB per range request
WORKERS = 8


def get_remote_info(url: str):
    req = urllib.request.Request(url, method="HEAD", headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=30) as resp:
        final_url = resp.geturl()
        length = int(resp.headers.get("Content-Length", "0"))
        accept_ranges = resp.headers.get("Accept-Ranges", "")
        return final_url, length, accept_ranges


def download_chunk(url: str, start: int, end: int, part_path: Path):
    expected = end - start + 1
    if part_path.is_file() and part_path.stat().st_size == expected:
        return expected
    for attempt in range(6):
        try:
            req = urllib.request.Request(
                url,
                headers={"Range": f"bytes={start}-{end}", "User-Agent": "Mozilla/5.0"},
            )
            with urllib.request.urlopen(req, timeout=60) as resp:
                data = resp.read()
            if len(data) != expected:
                raise IOError(f"Short read {len(data)} != {expected}")
            tmp = part_path.with_suffix(".tmp")
            tmp.write_bytes(data)
            tmp.replace(part_path)
            return expected
        except Exception as e:
            if attempt == 5:
                raise
            time.sleep(1.5 * (attempt + 1))
    return 0


def fast_download(fname: str):
    url = f"{BASE_URL}/{fname}"
    dest = OUT_DIR / fname
    final_url, total_size, accept_ranges = get_remote_info(url)
    assert total_size > 0, f"Could not determine size for {url}"
    if dest.is_file() and dest.stat().st_size == total_size:
        print(f"[CACHE] {fname} already complete ({total_size/1e9:.2f} GB)", flush=True)
        return

    print(f"[DL] {fname}: {total_size/1e9:.2f} GB (ranges={accept_ranges}, workers={WORKERS})", flush=True)
    part_dir = OUT_DIR / f".parts_{fname}"
    part_dir.mkdir(parents=True, exist_ok=True)

    ranges = []
    idx = 0
    pos = 0
    while pos < total_size:
        end = min(total_size - 1, pos + CHUNK_SIZE - 1)
        ranges.append((idx, pos, end, part_dir / f"part_{idx:05d}"))
        pos = end + 1
        idx += 1

    t0 = time.time()
    done_bytes = 0
    last_print = 0.0
    with concurrent.futures.ThreadPoolExecutor(max_workers=WORKERS) as ex:
        futs = {ex.submit(download_chunk, final_url, s, e, p): (i, s, e) for i, s, e, p in ranges}
        for fut in concurrent.futures.as_completed(futs):
            done_bytes += fut.result()
            now = time.time()
            if now - last_print >= 5.0 or done_bytes == total_size:
                speed = done_bytes / max(0.1, now - t0) / (1024 * 1024)
                print(
                    f"  {fname}: {done_bytes/1e9:.2f}/{total_size/1e9:.2f} GB "
                    f"({done_bytes*100/total_size:.1f}%, {speed:.1f} MB/s)",
                    flush=True,
                )
                last_print = now

    tmp_dest = dest.with_suffix(".zip.assembling")
    with tmp_dest.open("wb") as out_f:
        for _, _, _, p in ranges:
            out_f.write(p.read_bytes())
    assert tmp_dest.stat().st_size == total_size, "Assembled size mismatch"
    tmp_dest.replace(dest)
    for _, _, _, p in ranges:
        p.unlink(missing_ok=True)
    part_dir.rmdir()
    print(f"[DONE] {fname} assembled in {time.time()-t0:.1f}s -> {dest}", flush=True)


for fn in ["casia2_au.zip", "casia2_tp.zip"]:
    fast_download(fn)
EOF

    echo "=== Extracting and verifying official CASIA v2 archives ==="
    "${PY}" - << 'EOF'
import json, zipfile
from pathlib import Path
from PIL import Image

raw_dl = Path("/root/autodl-tmp/dr_foagent_clean/step1_agent_rgb/raw_dl/datasets/train/sft")
train_raw = Path("/root/autodl-tmp/dr_foagent_clean/step1_agent_rgb/train_raw")

for zname, expected_dir in [("casia2_au.zip", "casia2_au"), ("casia2_tp.zip", "casia2_tp")]:
    zp = raw_dl / zname
    assert zp.is_file(), f"Missing zip: {zp}"
    with zipfile.ZipFile(zp) as zf:
        top_names = {n.split("/", 1)[0] for n in zf.namelist() if n.strip()}
        if top_names == {expected_dir}:
            dest = train_raw
        else:
            dest = train_raw / expected_dir
            dest.mkdir(parents=True, exist_ok=True)
        print(f"Extracting {zname} -> {dest} (top_dirs={top_names}) ...", flush=True)
        zf.extractall(dest)

au_txt = train_raw / "casia2_au" / "casia2_au.txt"
tp_txt = train_raw / "casia2_tp" / "casia2_tp.txt"
tp_json = train_raw / "casia2_tp" / "casia2_tp.json"
assert au_txt.is_file() and tp_txt.is_file() and tp_json.is_file(), "Missing expected CASIA2 metadata files!"

au_lines = [l.strip() for l in au_txt.read_text(encoding="utf-8").splitlines() if l.strip()]
tp_lines = [l.strip() for l in tp_txt.read_text(encoding="utf-8").splitlines() if l.strip()]
tp_recs = json.loads(tp_json.read_text(encoding="utf-8"))

print(f"[CHECK] casia2_au.txt lines = {len(au_lines)} (expected 7491)")
print(f"[CHECK] casia2_tp.txt lines = {len(tp_lines)} (expected 5123), json len = {len(tp_recs)}")
assert len(au_lines) == 7491, f"Unexpected casia2_au count: {len(au_lines)}"
assert len(tp_lines) == 5123, f"Unexpected casia2_tp count: {len(tp_lines)}"

au_s0 = train_raw / "casia2_au" / au_lines[0].split(",")[0].strip()
tp_s0 = train_raw / "casia2_tp" / tp_recs[0]["forged_path"]
print("[CHECK] sample sizes:", Image.open(au_s0).size, Image.open(tp_s0).size)
assert Image.open(au_s0).size == (832, 832), f"Unexpected au size: {Image.open(au_s0).size}"
assert Image.open(tp_s0).size == (832, 832), f"Unexpected tp size: {Image.open(tp_s0).size}"
print("[PASS] Official CASIA v2 verified!")
EOF

    echo "=== Deleting downloaded zips to reclaim ~10GB ==="
    rm -rf "${RAW_DL}"
fi

du -sh "${TRAIN_RAW}/casia2_au" "${TRAIN_RAW}/casia2_tp"
df -h /root/autodl-tmp

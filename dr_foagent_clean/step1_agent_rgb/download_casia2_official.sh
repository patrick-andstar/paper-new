#!/usr/bin/env bash
set -euo pipefail

export HF_ENDPOINT=https://hf-mirror.com
export HF_HOME=/root/autodl-tmp/hf-cache
PY=/root/autodl-tmp/envs/forgeryvcr/bin/python
HF_CLI=/root/autodl-tmp/envs/forgeryvcr/bin/huggingface-cli

ROOT=/root/autodl-tmp/dr_foagent_clean/step1_agent_rgb
RAW_DL="${ROOT}/raw_dl"
TRAIN_RAW="${ROOT}/train_raw"

mkdir -p "${RAW_DL}" "${TRAIN_RAW}"

if [[ -f "${TRAIN_RAW}/casia2_au/casia2_au.txt" && -f "${TRAIN_RAW}/casia2_tp/casia2_tp.txt" ]]; then
    echo "[SKIP] CASIA v2 already extracted at ${TRAIN_RAW}"
else
    echo "=== Downloading official CASIA v2 from hf-mirror.com ==="
    "${HF_CLI}" download \
        --repo-type dataset ForgeryVCR-Team/ForgeryVCR \
        datasets/train/sft/casia2_au.zip datasets/train/sft/casia2_tp.zip \
        --local-dir "${RAW_DL}"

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

# Sample size check (verify 832x832)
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

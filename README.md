# DR-FoAgent Clean Branch (`paper-new`)

Phase 1 clean-branch reconstruction of **DR-FoAgent** (Dual-Resolution Forensic Agent: Semantic RGB VLM branch + Native-Resolution Frozen Physical Branch + Downstream VLM Arbiter).

## Repository Layout

- `implementation_plan.md`: Phase 1 clean-branch execution plan (Step 0 -> Step 1-Base -> Step 1-Probe -> Step 1A/1B/1C -> Step 2).
- `笔记.md`: Practical engineering, fine-tuning, and paper experiment notes.
- `dr_foagent_clean/`: Complete reproducible scripts, dataset manifests, training metadata/logs, per-sample evaluation outputs, summaries, and synergy audit reports synced from AutoDL (excluding large binary weights, images, and heatmaps).
  - `common/`: Unified evaluation metrics (`metrics_and_io.py`) and 0-fallback exact logit extraction (`extract_exact_z_rgb.py`, optimized with `sdpa` + `logits_to_keep=1`).
  - `step0_anchors/`: Classic-7 (4,148) & Sentinel-800 (800) manifests, official ForgeryVCR/GRPO multi-turn anchor (`official_forgeryvcr_classic7.json`), and frozen native-resolution MMFusion v1 anchor (`frozen_mmfusion_v1_classic7.json`, `frozen_mmfusion_v1_sentinel800.json`).
  - `step1_agent_rgb/`: Official CASIA v2 downloader, SFT dataset builder & stats (`sft_data/sft_build_stats.json`), LoRA training logs/configs (`ckpt_lora/.../{args.json,logging.jsonl,checkpoint-*/adapter_config.json}`), single-turn evaluator, and full evaluation outputs for `1base_zeroshot`, `lora_step50`, `lora_step100`, and `lora_step168`.
  - `step2_synergy_audit/`: Dual-branch quadrant & rule-fusion audit script (`audit_dual_branch_quadrants.py`) and audit reports for `1probe_zeroshot`, `step2_lora_step50`, and `step2_lora_step168`.

## Phase 1 Complete Results Snapshot (Classic-7, N=4,148)

### 1. Single-Branch & Official Anchors

| System / Checkpoint | Classic-7 W_ACC | Non-CASIA1 W_ACC | Classic-6 Macro FPR | Classic-6 Macro AUROC | Format / ValidBox | Sentinel SID-Set ACC (AUROC) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| ForgeryVCR Paper Table 1 (`vLLM 0.12.1.dev`) | **85.05%** | 80.27% | - | - | - | 82.24% (full 20k) |
| Official ForgeryVCR/GRPO (`vllm==0.23.0`, Step 0B) | 81.77% | 75.58% | 25.40% | - | 99.93% / - | - |
| Frozen MMFusion v1 Native-Res (Step 0C) | 79.77% | 75.87% | **13.86%** | 0.8799 | - | - (832x excluded) |
| `1-Base` Zero-Shot Single-Turn RGB | 78.64% | 71.95% | 39.20% | 0.8599 | 2.70% / 85.26% | 83.80% (0.9240) |
| **`lora_step50`** (`CASIA2 1k:1k + IMD 414:414`) | **82.54%** | **76.89%** | **18.14%** | **0.8617** | **100.0% / 99.43%** | 75.80% (**0.9318**) |
| `lora_step100` | 81.70% | 75.33% | 25.10% | 0.8601 | 99.98% / 99.31% | 78.00% (**0.9324**) |
| `lora_step168` (1 epoch final) | 82.11% | 75.90% | 21.96% | 0.8606 | 99.98% / 99.41% | 76.80% (**0.9344**) |

### 2. Step 2 Dual-Branch Zero-Training Fusion & Oracle (`Agent-RGB` + Frozen `MMFusion v1`)

| Pair & Zero-Label Rule | Classic-7 W_ACC | Non-CASIA1 W_ACC | Classic-6 Macro FPR | Classic-6 Macro AUROC | Trad-6 W_ACC | CocoGlide ACC | vs Paper 85.05% |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `1-Probe` (`1-Base` + Phys) Aligned 0.5/0.5 | 83.08% | 77.63% | 30.37% | 0.9065 | 86.33% | 73.14% | -1.97% |
| **`Step 2 (lora_step50)`** Raw Score Avg 0.5/0.5 | 85.17% | 79.90% | 15.49% | 0.9067 | 87.93% | 76.76% | +0.12% |
| **`Step 2 (lora_step50)`** Aligned Score Avg 0.5/0.5 | **85.85%** | **81.01%** | **13.96%** | **0.9097** | 88.83% | 76.76% | **+0.80%** |
| **`Step 2 (lora_step168)`** Aligned Score Avg 0.5/0.5 | **86.07%** | **81.22%** | 16.74% | **0.9101** | **89.15%** | 76.66% | **+1.02%** |
| **`Step 2 (lora_step50)` Post-hoc Oracle** | **93.39%** | **91.39%** | - | - | **94.62%** | **89.65%** | **+8.34%** |
| **`Step 2 (lora_step168)` Post-hoc Oracle** | **93.73%** | **91.85%** | - | - | **94.78%** | **90.53%** | **+8.68%** |

## Key Finding for Next Stage (`Agent-Arbiter`)

After single-turn calibration (`lora_step50`), on flat-heatmap conflict samples (`m_max < 0.25` or `in_box - out_box <= 0.00`), `Trad-6 Q2-FP` (authentic images falsely flagged by RGB) and `CocoGlide Q3-FN` (Diffusion forgeries missed by frozen physical branch) are an exact **~50/50 coin flip** (`Phys win rate = 48.54% ~ 51.65%`). This provides direct empirical motivation for a multimodal VLM **`Agent-Arbiter`** that inspects the image, RGB crop, and physical heatmap to capture the `+7.5%` headroom toward the `93.4% ~ 93.7%` Oracle.

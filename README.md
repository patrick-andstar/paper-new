# DR-FoAgent Clean Branch (`paper-new`)

Phase 1 clean-branch reconstruction of **DR-FoAgent** (Dual-Resolution Forensic Agent: Semantic RGB VLM branch + Native-Resolution Frozen Physical Branch + Downstream VLM Arbiter).

## Repository Layout

- `implementation_plan.md`: Phase 1 clean-branch execution plan (Step 0 -> Step 1-Base -> Step 1-Probe -> Step 1A/1B/1C -> Step 2).
- `笔记.md`: Practical engineering, fine-tuning, and paper experiment notes.
- `dr_foagent_clean/`: Complete reproducible scripts, dataset manifests, per-sample evaluation outputs, summaries, and synergy audit reports synced from AutoDL (excluding large binary weights, images, and heatmaps).
  - `common/`: Unified evaluation metrics (`metrics_and_io.py`) and 0-fallback exact logit extraction (`extract_exact_z_rgb.py`).
  - `step0_anchors/`: Classic-7 (4,148) & Sentinel-800 (800) manifests, official ForgeryVCR/GRPO multi-turn anchor (`official_forgeryvcr_classic7.json`), and frozen native-resolution MMFusion v1 anchor (`frozen_mmfusion_v1_classic7.json`, `frozen_mmfusion_v1_sentinel800.json`).
  - `step1_agent_rgb/`: Official CASIA v2 downloader, SFT dataset builder, ms-swift LoRA scripts, single-turn evaluator, and full Zero-Shot `1base_zeroshot` results (`eval_runs/1base_zeroshot/`).
  - `step2_synergy_audit/`: Dual-branch quadrant & rule-fusion audit script (`audit_dual_branch_quadrants.py`) and pre-training `1probe_zeroshot` report (`dual_branch_audit_1probe_zeroshot.md`, `.json`).

## Current Phase 1 Results Snapshot (Classic-7, N=4,148)

| System / Baseline | Classic-7 W_ACC | Non-CASIA1 W_ACC | Classic-6 Macro FPR | Classic-6 Macro AUROC | CocoGlide ACC | Notes |
| :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| ForgeryVCR Paper Table 1 (`vLLM 0.12.1.dev`) | **85.05%** | 80.27% | - | - | 78.42% | Target published reference |
| Official ForgeryVCR/GRPO (`vllm==0.23.0`, Step 0B) | 81.77% | 75.58% | 25.40% | - | 72.36% | Matches author Issue #2 (`81.80%`) |
| Frozen MMFusion v1 Native-Res (Step 0C) | 79.77% | 75.87% | **13.86%** | 0.8799 | 68.46% | 0 OOM, exact match to `e012` |
| `1-Base` Zero-Shot Single-Turn RGB (Step 1-Base) | 78.64% | 71.95% | 39.20% | 0.8599 | 67.77% | `mean z_rgb = +4.96`, `SID-Set 83.80% (AUROC 0.9240)` |
| `1-Probe` Raw Score Avg (0.5/0.5) | 80.42% | 73.93% | 36.71% | 0.8968 | 69.53% | Unaligned scale (`std` ratio `3.18x`) |
| `1-Probe` Logit-Aligned Score Avg (0.5/0.5) | **83.08%** | 77.63% | 30.37% | 0.9065 | 73.14% | Zero-label std normalization |
| `1-Probe` Logit-Aligned Sum (0.3 RGB / 0.7 Phys) | **84.52%** | 79.53% | 24.45% | **0.9107** | 74.90% | Zero-training fusion |
| **`1-Probe` Post-hoc Oracle Upper Bound** | **94.38%** | **92.55%** | - | - | **92.68%** | `+9.33%` headroom over Paper Table 1 |

## Next Milestone

- Step 1A/1B/1C: Lightweight domain-balanced single-turn LoRA alignment (`CASIA2 1,000:1,000 + IMD2020 414:414`) to recenter the `+4.96` fake-bias intercept, restore `<answer>` formatting (`>= 99.5%`), and raise valid fake-bbox recall (`>= 98%`) without forgetting `SID-Set` or `Non-CASIA1`.

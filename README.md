# DR-FoAgent Clean Branch (`paper-new`)

Phase 1 clean-branch reconstruction of **DR-FoAgent** (Dual-Resolution Forensic Agent: Semantic RGB VLM branch + Native-Resolution Frozen Physical Branch + Downstream VLM Arbiter).

## Repository Layout

- `implementation_plan.md`: Complete Phase 1 clean-branch execution record (Step 0 -> Step 2) and finalized Phase 2 plan (Step 3A/3B upstream P0-1 & 9-bench native caching + Step 4A/4B/4C vanilla 4B `Agent-Arbiter` & Gate 3 blind evaluation).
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

> Notes on Table 1:
> - `ValidBox` denominator is **HF-predicted fake samples (`n_pred_fake`)**, not total GT fakes; downstream fusion clears ghost boxes when `hf_pred_fake == False`.
> - **Gate 1 Status (Conditional Pass)**: Single-branch `Classic-6 Macro FPR` (`18.14% / 25.10% / 21.96%`) exceeded the original `<= 15.0%` gate and dropped to `13.96%` after dual-branch fusion (`lora_step50` + frozen `MMFusion v1`).
> - **Known P0-1 Blocker for Phase 2**: Pure traditional-PS SFT shifted `SID-Set` logits negative (`FNR` rose from `24.4%` to `41.2%–44.0%`, while `AUROC` improved from `0.9240` to `0.9318–0.9344`). All existing Phase 1 checkpoints (`step50/100/168`) are preserved read-only; Phase 2 will run a separate multi-domain balanced small-sample SFT (adding a small 1:1 zero-leakage public AIGC split) to realign the PS and AIGC zero-points before full 9-bench evaluation.

### 2. Step 2 Dual-Branch Zero-Training Fusion & Oracle (`Agent-RGB` + Frozen `MMFusion v1`)

| Pair & Zero-Label Rule | Classic-7 W_ACC | Non-CASIA1 W_ACC | Classic-6 Macro FPR | Classic-6 Macro AUROC | Trad-6 W_ACC | CocoGlide ACC | vs Paper 85.05% |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `1-Probe` (`1-Base` + Phys) Aligned 0.5/0.5 | 83.08% | 77.63% | 30.37% | 0.9065 | 86.33% | 73.14% | -1.97% |
| **`Step 2 (lora_step50)`** Raw Score Avg 0.5/0.5 | 85.17% | 79.90% | 15.49% | 0.9067 | 87.93% | 76.76% | +0.12% |
| **`Step 2 (lora_step50)`** Aligned Score Avg 0.5/0.5 | **85.85%** | **81.01%** | **13.96%** | **0.9097** | 88.83% | 76.76% | **+0.80%** |
| **`Step 2 (lora_step168)`** Aligned Score Avg 0.5/0.5 | **86.07%** | **81.22%** | 16.74% | **0.9101** | **89.15%** | 76.66% | **+1.02%** |
| **`Step 2 (lora_step50)` Post-hoc Oracle** | **93.39%** | **91.39%** | - | - | **94.62%** | **89.65%** | **+8.34%** |
| **`Step 2 (lora_step168)` Post-hoc Oracle** | **93.73%** | **91.85%** | - | - | **94.78%** | **90.53%** | **+8.68%** |

> Notes on Table 2:
> - Equal-weight `Aligned Score Avg (0.5/0.5)`, `Aligned Max-Confidence`, `Aligned Prob Sum (0.5/0.5)`, and `Aligned Logit Sum (0.5/0.5)` have mathematically identical binary decisions (`sigma(-x) = 1 - sigma(x)`); paper ablation keeps only `Raw Score Avg` and `Aligned Score Avg` as non-redundant representatives.
> - Phase 1 `Aligned` numbers use label-free unsupervised `std` over Classic-7 (`Raw 85.17%` has no scaling dependency); Phase 2 reports sensitivity across `Raw / Classic-7 / Full-9` `std` presets without introducing an extra external calibration split `C`.

## Key Finding & Phase 2 Architecture Direction (`Agent-Arbiter`)

Post-audit sample-level breakdown of Step 2 (`lora_step50`, 1,015 disagreements) corrects the initial flat-heatmap narrative:
- Truly flat-heatmap conflicts (`m_max < 0.25`) account for only **91 samples (9.0%)**, of which **82.4% (75/91)** are internal `CocoGlide` real-vs-fake conflicts (`Trad-6 Q2-FP` has only 9 samples, all already solved by `Aligned 0.5/0.5`).
- Instead, **78.8% (800/1,015)** of all disagreements exhibit strong local physical peaks (`m_max >= 0.75`), and **80.2% (251/313)** of the remaining headroom toward the `93.39%` Oracle (`+7.55%`) lies in four high-peak / low-box-contrast conflict regimes: `Trad6_Q2_FP (81)`, `CocoGlide_Q2_FP (62)`, `Trad6_Q2_FN (61)`, and `CocoGlide_Q3_FN (47)`.
- **Phase 2 `Agent-Arbiter` Finalized Baseline (Neon + Astra merged, zero over-defense)**:
  - **Base & Routing**: Strictly vanilla **`Qwen3-VL-4B-Instruct`** (no upstream adapters, no 8B, no GRPO arbiter ablation), routed cleanly on all true dual-branch disagreements `D (r != p)` (~24.5% on Classic-7; consistent `Q1/Q4` bypass directly, no complex gray-zone routing).
  - **3-View Protocol (Dual-Tier: `832×832 × 3` primary / `512×512 × 3` fallback)**: Uniform letterboxed global view `G`, native-res bidirectional ROI crop `L` (RGB max valid box ×1.5 or native physical-heatmap top-1 connected-energy peak ×1.75 for boxless Q2-FN with `delta=NA`), and thresholded-alpha physical overlay `H` rendered directly from native-downsampled `832×832` lossless PNG heatmaps (zero upsampling blur, cyan clamped `crop_xyxy` box on `H` only). Test `832×832 × 3` (`2,028` visual tokens, base-aligned) first on L1 and 10-step L2 VRAM smoke; fall back to `512×512 × 3` (`768` visual tokens) if 24GB VRAM or speed/gain is unfavorable.
  - **Zero-Fallback Scoring & Residual Fusion**: Desensitized prompt (strictly banning `file_ext / resolution / dataset_name`) + HF 1-step prefill (`logits_to_keep=1`) exact `z_arb`; simultaneously evaluate **Residual Logit Arbitration** (`z_aligned + gamma * z_arb_norm` with `z_aligned = z_rgb/std_rgb + z_phys/std_phys`, primary) and **Hard Override** (ablation).
  - **3-Stage Gate (No Blind SFT)**: `L0` scalar-only meta-classifier (Classic-7 5-fold/LODO LR + shallow GBDT) -> `L1` Zero-Shot vanilla 4B 3-view (lock zero-shot directly if beating `Aligned` & `L0` by `>= +1.0%` without FPR regression) -> conditional `L2` lightweight LoRA SFT (`bs=1, grad_accum=16, lr=1e-5, 1 epoch`) using 100% real 2×2 winner-balanced disagreements from HF-accessible clean sources (strictly excluding `MMFusion`'s 5 training sets: `CASIA2 / IMD2020 / FantasticReality / TampCOCO / compRAISE`, 9-bench test sets, and P0-1 sources).
  - **Gate 3 Delivery**: Use label-free `std` scaling (with `Raw / Classic-7 / Full-9` appendix sensitivity table, no separate external calibration split `C`) and run one-shot blind evaluation on all 25,588 images (reporting Classic-7, Full 9-bench, and strictly unseen 20,640-image `NIST16 + SID-Set` subset).

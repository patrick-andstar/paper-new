# Dual-Branch Synergy Audit [step3a_md_step100]

## 0. Logit Distribution & Scale Diagnostics (Classic-7, n=4,148, zero label use)
- Active scale source: `unsupervised_eval_set_exploratory` (`std_rgb_used=3.2791`, `std_phys_used=2.8391`, ratio=**1.16x**)
- Observed eval `z_rgb`: mean=0.719, **std=3.279**, median(|z|)=2.625, p90(|z|)=5.375, extreme(`p<0.01 or p>0.99`)=16.97%
- Observed eval `z_phys`: mean=1.145, **std=2.839**, median(|z|)=1.180, p90(|z|)=5.935, extreme(`p<0.01 or p>0.99`)=16.01%
- Observed eval scale ratio `std(z_rgb) / std(z_phys)` = **1.16x** (ghost boxes ignored on HF-real rows: `0`)

## 1. Quadrant Breakdown (Default Threshold z>0) & Post-hoc Oracle vs Paper Table 1

| Dataset | N | RGB ACC | Phys ACC | Q1 (Both OK) | Q2-FP (Phys saves AU) | Q2-FN (Phys catches TP) | Q3-FP (RGB saves AU) | Q3-FN (RGB catches TP) | Q4 (FP/FN) | Oracle ACC | vs Paper |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| casia1 | 1720 | 90.87% | 85.29% | 1366 | 57 | 44 | 88 | 109 | 56 (6/50) | **96.74%** | +4.94% |
| coverage | 200 | 71.00% | 77.50% | 113 | 35 | 7 | 7 | 22 | 16 (11/5) | **92.00%** | +14.00% |
| cocoglide | 1024 | 72.95% | 68.46% | 522 | 145 | 34 | 39 | 186 | 98 (25/73) | **90.43%** | +12.01% |
| columbia | 363 | 90.63% | 92.29% | 308 | 27 | 0 | 20 | 1 | 7 (7/0) | **98.07%** | +8.54% |
| dso | 200 | 79.00% | 88.50% | 137 | 5 | 35 | 17 | 4 | 2 (1/1) | **99.00%** | +13.50% |
| korus | 440 | 65.23% | 71.59% | 230 | 40 | 45 | 16 | 41 | 68 (2/66) | **84.55%** | +15.46% |
| in_the_wild | 201 | 91.54% | 79.10% | 149 | 0 | 10 | 0 | 35 | 7 (0/7) | **96.52%** | +1.99% |
| **Classic-7 Total** | 4148 | 82.21% | 79.77% | 2825 | 309 | 175 | 187 | 398 | 254 (52/202) | **93.88%** | **+8.83%** |
| **Non-CASIA1 (6-bench)** | 2428 | 76.07% | 75.86% | 1459 | 252 | 131 | 99 | 289 | 198 (46/152) | **91.85%** | **+11.58%** |
| **Traditional-6 (excl. CocoGlide)** | 3124 | 85.24% | 83.48% | 2303 | 164 | 141 | 148 | 212 | 156 (27/129) | **95.01%** | - |
| **Diffusion-1 (CocoGlide)** | 1024 | 72.95% | 68.46% | 522 | 145 | 34 | 39 | 186 | 98 (25/73) | **90.43%** | **+12.01%** |

> Note: `in_the_wild` has 0 authentic images (`n_tp=201`) and is excluded from Macro FPR. Recall: RGB=91.54%, Phys=79.10%.

## 2. Zero-Label Rule Fusion Baselines (Deduplicated: Raw vs Logit Scale-Aligned)

> Note: Equal-weight `Score Avg (0.5/0.5)`, `Max-Confidence`, `Prob Sum (0.5/0.5)`, and `Logit Sum (0.5/0.5)` produce mathematically identical binary decisions (`sigma(-x) = 1 - sigma(x)`); redundant rows are merged.

| Method | Classic-7 W_ACC | Non-CASIA1 W_ACC | Classic-6 Macro FPR | Classic-6 Macro AUROC | Trad-6 W_ACC | CocoGlide ACC (FPR / FNR) | vs Official 81.77% | vs Paper 85.05% |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| RGB Solo (exact z_rgb > 0) | **82.21%** | 76.07% | 21.79% | 0.8624 | 85.24% | 72.95% (33.20% / 20.90%) | +0.44% | -2.84% |
| Phys Solo (MMFusion v1 z_phys > 0) | **79.77%** | 75.87% | 13.86% | 0.8799 | 83.48% | 68.46% (12.50% / 50.59%) | -2.00% | -5.28% |
| Raw Score Avg (0.5/0.5) | **85.73%** | 80.64% | 17.36% | 0.9103 | 88.70% | 76.66% (22.85% / 23.83%) | +3.96% | +0.68% |
| Aligned Score Avg (0.5/0.5, eq. Max-Conf/Logit 0.5) | **86.11%** | 81.22% | 16.34% | 0.9113 | 89.12% | 76.95% (21.68% / 24.41%) | +4.34% | +1.06% |
| Aligned Logit Sum (w_rgb=0.3, w_phys=0.7) | **85.08%** | 80.56% | 13.92% | 0.9120 | 88.73% | 73.93% (17.58% / 34.57%) | +3.31% | +0.03% |
| Aligned Logit Sum (w_rgb=0.7, w_phys=0.3) | **84.59%** | 78.87% | 19.20% | 0.8975 | 87.51% | 75.68% (27.15% / 21.48%) | +2.82% | -0.46% |
| **Post-hoc Oracle Upper Bound** | **93.88%** | 91.85% | - | - | 95.01% | 90.43% | +12.11% | **+8.83%** |

## 3. Diffusion vs Traditional PS Divergence Slice

> Strictly excludes `file_ext / is_jpeg`, native resolution, and `dataset_name` from Arbiter-facing features (`Columbia` and `SID-Set` have 180-degree opposite extension-label bindings).

| Slice | N | med z_rgb | med z_phys | med |dp_tilde| | med m_max | med peak/noise | ValidBox% | NonFullBox (N) | med in_box | med out_box | **med (in-out)** |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Trad6_Q2_FP (AU: RGB wrong, Phys right) | 164 | 1.00 | -0.63 | 0.145 | 0.935 | 315.6 | 94.51% | 143 (87.20%) | 0.036 | 0.015 | **0.008** |
| CocoGlide_Q3_FN (TP: RGB right, Phys misses Diffusion) | 186 | 1.88 | -0.72 | 0.212 | 0.762 | 368.3 | 99.46% | 176 (94.62%) | 0.042 | 0.006 | **0.022** |
| Trad6_Q3_FN (TP: RGB right, Phys misses PS) | 212 | 2.25 | -0.43 | 0.207 | 0.983 | 500.0 | 99.06% | 198 (93.40%) | 0.144 | 0.016 | **0.085** |
| CocoGlide_Q2_FP (AU: RGB wrong, Phys right) | 145 | 1.12 | -1.03 | 0.185 | 0.565 | 479.2 | 98.62% | 138 (95.17%) | 0.015 | 0.003 | **0.006** |
| Trad6_Q2_FN (TP: RGB misses, Phys right) | 141 | -1.38 | 2.25 | 0.301 | 1.000 | 500.0 | 0.00% | 0 (0.00%) | - | - | **-** |
| CocoGlide_Q2_FN (TP: RGB misses, Phys right) | 34 | -1.19 | 1.86 | 0.262 | 0.999 | 427.4 | 0.00% | 0 (0.00%) | - | - | **-** |
| Trad6_Q3_FP (AU: RGB right, Phys wrong) | 148 | -2.75 | 0.49 | 0.249 | 0.999 | 500.0 | 0.00% | 0 (0.00%) | - | - | **-** |
| CocoGlide_Q3_FP (AU: RGB right, Phys wrong) | 39 | -2.00 | 0.74 | 0.216 | 0.998 | 500.0 | 0.00% | 0 (0.00%) | - | - | **-** |

## 4. Endogenous Feature Disagreement Analysis (All Classic-7 Q2 vs Q3, Leakage-Free Features Only)

### By Aligned Confidence Gap |p_rgb_tilde - p_phys_tilde|
| Bucket | Disagreements (N) | Q2-FP | Q2-FN | Q3-FP | Q3-FN | Phys Win Rate (Q2/(Q2+Q3)) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| < 0.25 | 686 | 256 | 66 | 101 | 263 | **46.94%** |
| 0.25 - 0.50 | 373 | 53 | 101 | 84 | 135 | **41.29%** |
| >= 0.50 | 10 | 0 | 8 | 2 | 0 | **80.00%** |

### By Physical Heatmap m_max
| Bucket | Disagreements (N) | Q2-FP | Q2-FN | Q3-FP | Q3-FN | Phys Win Rate (Q2/(Q2+Q3)) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| flat (< 0.25) | 106 | 58 | 0 | 0 | 48 | **54.72%** |
| mid (0.25 - 0.75) | 148 | 76 | 0 | 0 | 72 | **51.35%** |
| strong (>= 0.75) | 815 | 175 | 175 | 187 | 278 | **42.94%** |

### By Physical Peak-to-Noise Ratio
| Bucket | Disagreements (N) | Q2-FP | Q2-FN | Q3-FP | Q3-FN | Phys Win Rate (Q2/(Q2+Q3)) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| < 5 | 51 | 4 | 10 | 29 | 8 | **27.45%** |
| 5 - 20 | 84 | 33 | 6 | 13 | 32 | **46.43%** |
| >= 20 | 934 | 272 | 159 | 145 | 358 | **46.15%** |

### By Spatial Box Contrast (in_box_mean - out_box_mean, valid non-fullframe boxes only)
| Bucket | Disagreements (N) | Q2-FP | Q2-FN | Q3-FP | Q3-FN | Phys Win Rate (Q2/(Q2+Q3)) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| <= 0.00 (no phys inside box) | 190 | 100 | 0 | 0 | 90 | **52.63%** |
| 0.00 - 0.15 (weak) | 282 | 124 | 0 | 0 | 158 | **43.97%** |
| >= 0.15 (strong overlap) | 183 | 57 | 0 | 0 | 126 | **31.15%** |

## 5. Residual Error Battlefield after Aligned 0.5/0.5 (N=322 solvable errors -> +7.76% to Oracle)

| Slice | Total Disagreements | Solved by Aligned 0.5/0.5 | **Residual Errors (Arbiter Target)** | Share of Residual | flat (<0.25) | mid (0.25-0.75) | **strong (>=0.75)** |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Trad6_Q2_FP | 164 | 68 (41.46%) | **96** | 29.81% | 1 | 17 | **78** |
| CocoGlide_Q2_FP | 145 | 70 (48.28%) | **75** | 23.29% | 10 | 25 | **40** |
| Trad6_Q2_FN | 141 | 95 (67.38%) | **46** | 14.29% | 0 | 0 | **46** |
| CocoGlide_Q3_FN | 186 | 145 (77.96%) | **41** | 12.73% | 19 | 15 | **7** |
| Trad6_Q3_FP | 148 | 125 (84.46%) | **23** | 7.14% | 0 | 0 | **23** |
| Trad6_Q3_FN | 212 | 193 (91.04%) | **19** | 5.90% | 1 | 5 | **13** |
| CocoGlide_Q2_FN | 34 | 23 (67.65%) | **11** | 3.42% | 0 | 0 | **11** |
| CocoGlide_Q3_FP | 39 | 28 (71.79%) | **11** | 3.42% | 0 | 0 | **11** |
| **Total (All Disagreements)** | 1069 | 747 (69.88%) | **322** | 100.00% | 31 | 62 | **229** |

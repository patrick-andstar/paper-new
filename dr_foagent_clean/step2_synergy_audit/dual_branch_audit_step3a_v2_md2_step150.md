# Dual-Branch Synergy Audit [step3a_v2_md2_step150]

## 0. Logit Distribution & Scale Diagnostics (Classic-7, n=4,148, zero label use)
- Active scale source: `unsupervised_eval_set_exploratory` (`std_rgb_used=3.6046`, `std_phys_used=2.8391`, ratio=**1.27x**)
- Observed eval `z_rgb`: mean=1.729, **std=3.605**, median(|z|)=2.250, p90(|z|)=7.250, extreme(`p<0.01 or p>0.99`)=25.65%
- Observed eval `z_phys`: mean=1.145, **std=2.839**, median(|z|)=1.180, p90(|z|)=5.935, extreme(`p<0.01 or p>0.99`)=16.01%
- Observed eval scale ratio `std(z_rgb) / std(z_phys)` = **1.27x** (ghost boxes ignored on HF-real rows: `0`)

## 1. Quadrant Breakdown (Default Threshold z>0) & Post-hoc Oracle vs Paper Table 1

| Dataset | N | RGB ACC | Phys ACC | Q1 (Both OK) | Q2-FP (Phys saves AU) | Q2-FN (Phys catches TP) | Q3-FP (RGB saves AU) | Q3-FN (RGB catches TP) | Q4 (FP/FN) | Oracle ACC | vs Paper |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| casia1 | 1720 | 90.87% | 85.29% | 1362 | 73 | 32 | 84 | 117 | 52 (10/42) | **96.98%** | +5.18% |
| coverage | 200 | 65.50% | 77.50% | 101 | 49 | 5 | 7 | 23 | 15 (11/4) | **92.50%** | +14.50% |
| cocoglide | 1024 | 72.27% | 68.46% | 496 | 178 | 27 | 37 | 207 | 79 (27/52) | **92.29%** | +13.87% |
| columbia | 363 | 87.05% | 92.29% | 298 | 37 | 0 | 17 | 1 | 10 (10/0) | **97.25%** | +7.72% |
| dso | 200 | 79.00% | 88.50% | 138 | 6 | 33 | 16 | 4 | 3 (2/1) | **98.50%** | +13.00% |
| korus | 440 | 64.09% | 71.59% | 224 | 52 | 39 | 14 | 44 | 67 (4/63) | **84.77%** | +15.68% |
| in_the_wild | 201 | 93.53% | 79.10% | 152 | 0 | 7 | 0 | 36 | 6 (0/6) | **97.01%** | +2.48% |
| **Classic-7 Total** | 4148 | 81.44% | 79.77% | 2771 | 395 | 143 | 175 | 432 | 232 (64/168) | **94.41%** | **+9.36%** |
| **Non-CASIA1 (6-bench)** | 2428 | 74.75% | 75.86% | 1409 | 322 | 111 | 91 | 315 | 180 (54/126) | **92.59%** | **+12.32%** |
| **Traditional-6 (excl. CocoGlide)** | 3124 | 84.44% | 83.48% | 2275 | 217 | 116 | 138 | 225 | 153 (37/116) | **95.10%** | - |
| **Diffusion-1 (CocoGlide)** | 1024 | 72.27% | 68.46% | 496 | 178 | 27 | 37 | 207 | 79 (27/52) | **92.29%** | **+13.87%** |

> Note: `in_the_wild` has 0 authentic images (`n_tp=201`) and is excluded from Macro FPR. Recall: RGB=93.53%, Phys=79.10%.

## 2. Zero-Label Rule Fusion Baselines (Deduplicated: Raw vs Logit Scale-Aligned)

> Note: Equal-weight `Score Avg (0.5/0.5)`, `Max-Confidence`, `Prob Sum (0.5/0.5)`, and `Logit Sum (0.5/0.5)` produce mathematically identical binary decisions (`sigma(-x) = 1 - sigma(x)`); redundant rows are merged.

| Method | Classic-7 W_ACC | Non-CASIA1 W_ACC | Classic-6 Macro FPR | Classic-6 Macro AUROC | Trad-6 W_ACC | CocoGlide ACC (FPR / FNR) | vs Official 81.77% | vs Paper 85.05% |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| RGB Solo (exact z_rgb > 0) | **81.44%** | 74.75% | 28.26% | 0.8640 | 84.44% | 72.27% (40.04% / 15.43%) | -0.33% | -3.61% |
| Phys Solo (MMFusion v1 z_phys > 0) | **79.77%** | 75.87% | 13.86% | 0.8799 | 83.48% | 68.46% (12.50% / 50.59%) | -2.00% | -5.28% |
| Raw Score Avg (0.5/0.5) | **85.25%** | 80.07% | 22.76% | 0.9105 | 88.32% | 75.88% (28.52% / 19.73%) | +3.48% | +0.20% |
| Aligned Score Avg (0.5/0.5, eq. Max-Conf/Logit 0.5) | **85.42%** | 80.40% | 21.35% | 0.9135 | 88.64% | 75.59% (26.95% / 21.88%) | +3.65% | +0.37% |
| Aligned Logit Sum (w_rgb=0.3, w_phys=0.7) | **84.91%** | 80.11% | 17.58% | 0.9122 | 88.45% | 74.12% (20.70% / 31.05%) | +3.14% | -0.14% |
| Aligned Logit Sum (w_rgb=0.7, w_phys=0.3) | **84.28%** | 78.50% | 24.84% | 0.9023 | 87.35% | 74.90% (33.59% / 16.60%) | +2.51% | -0.77% |
| **Post-hoc Oracle Upper Bound** | **94.41%** | 92.59% | - | - | 95.10% | 92.29% | +12.64% | **+9.36%** |

## 3. Diffusion vs Traditional PS Divergence Slice

> Strictly excludes `file_ext / is_jpeg`, native resolution, and `dataset_name` from Arbiter-facing features (`Columbia` and `SID-Set` have 180-degree opposite extension-label bindings).

| Slice | N | med z_rgb | med z_phys | med |dp_tilde| | med m_max | med peak/noise | ValidBox% | NonFullBox (N) | med in_box | med out_box | **med (in-out)** |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Trad6_Q2_FP (AU: RGB wrong, Phys right) | 217 | 1.12 | -0.65 | 0.151 | 0.935 | 319.5 | 97.70% | 203 (93.55%) | 0.026 | 0.013 | **0.006** |
| CocoGlide_Q3_FN (TP: RGB right, Phys misses Diffusion) | 207 | 2.25 | -0.74 | 0.231 | 0.714 | 433.8 | 100.00% | 202 (97.58%) | 0.039 | 0.006 | **0.020** |
| Trad6_Q3_FN (TP: RGB right, Phys misses PS) | 225 | 2.88 | -0.44 | 0.234 | 0.983 | 500.0 | 99.11% | 216 (96.00%) | 0.144 | 0.017 | **0.093** |
| CocoGlide_Q2_FP (AU: RGB wrong, Phys right) | 178 | 1.25 | -1.07 | 0.188 | 0.549 | 500.0 | 98.31% | 172 (96.63%) | 0.012 | 0.003 | **0.003** |
| Trad6_Q2_FN (TP: RGB misses, Phys right) | 116 | -0.88 | 2.44 | 0.279 | 1.000 | 500.0 | 0.00% | 0 (0.00%) | - | - | **-** |
| CocoGlide_Q2_FN (TP: RGB misses, Phys right) | 27 | -0.75 | 1.93 | 0.214 | 0.999 | 500.0 | 0.00% | 0 (0.00%) | - | - | **-** |
| Trad6_Q3_FP (AU: RGB right, Phys wrong) | 138 | -1.88 | 0.50 | 0.176 | 0.999 | 500.0 | 0.00% | 0 (0.00%) | - | - | **-** |
| CocoGlide_Q3_FP (AU: RGB right, Phys wrong) | 37 | -1.25 | 0.87 | 0.157 | 0.998 | 500.0 | 0.00% | 0 (0.00%) | - | - | **-** |

## 4. Endogenous Feature Disagreement Analysis (All Classic-7 Q2 vs Q3, Leakage-Free Features Only)

### By Aligned Confidence Gap |p_rgb_tilde - p_phys_tilde|
| Bucket | Disagreements (N) | Q2-FP | Q2-FN | Q3-FP | Q3-FN | Phys Win Rate (Q2/(Q2+Q3)) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| < 0.25 | 784 | 322 | 69 | 139 | 254 | **49.87%** |
| 0.25 - 0.50 | 358 | 72 | 72 | 36 | 178 | **40.22%** |
| >= 0.50 | 3 | 1 | 2 | 0 | 0 | **100.00%** |

### By Physical Heatmap m_max
| Bucket | Disagreements (N) | Q2-FP | Q2-FN | Q3-FP | Q3-FN | Phys Win Rate (Q2/(Q2+Q3)) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| flat (< 0.25) | 132 | 77 | 0 | 0 | 55 | **58.33%** |
| mid (0.25 - 0.75) | 173 | 91 | 0 | 0 | 82 | **52.60%** |
| strong (>= 0.75) | 840 | 227 | 143 | 175 | 295 | **44.05%** |

### By Physical Peak-to-Noise Ratio
| Bucket | Disagreements (N) | Q2-FP | Q2-FN | Q3-FP | Q3-FN | Phys Win Rate (Q2/(Q2+Q3)) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| < 5 | 48 | 5 | 6 | 29 | 8 | **22.92%** |
| 5 - 20 | 94 | 42 | 4 | 12 | 36 | **48.94%** |
| >= 20 | 1003 | 348 | 133 | 134 | 388 | **47.96%** |

### By Spatial Box Contrast (in_box_mean - out_box_mean, valid non-fullframe boxes only)
| Bucket | Disagreements (N) | Q2-FP | Q2-FN | Q3-FP | Q3-FN | Phys Win Rate (Q2/(Q2+Q3)) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| <= 0.00 (no phys inside box) | 249 | 144 | 0 | 0 | 105 | **57.83%** |
| 0.00 - 0.15 (weak) | 339 | 163 | 0 | 0 | 176 | **48.08%** |
| >= 0.15 (strong overlap) | 205 | 68 | 0 | 0 | 137 | **33.17%** |

## 5. Residual Error Battlefield after Aligned 0.5/0.5 (N=373 solvable errors -> +8.99% to Oracle)

| Slice | Total Disagreements | Solved by Aligned 0.5/0.5 | **Residual Errors (Arbiter Target)** | Share of Residual | flat (<0.25) | mid (0.25-0.75) | **strong (>=0.75)** |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Trad6_Q2_FP | 217 | 91 (41.94%) | **126** | 33.78% | 4 | 20 | **102** |
| CocoGlide_Q2_FP | 178 | 87 (48.88%) | **91** | 24.40% | 13 | 27 | **51** |
| CocoGlide_Q3_FN | 207 | 155 (74.88%) | **52** | 13.94% | 24 | 20 | **8** |
| Trad6_Q3_FP | 138 | 99 (71.74%) | **39** | 10.46% | 0 | 0 | **39** |
| CocoGlide_Q3_FP | 37 | 17 (45.95%) | **20** | 5.36% | 0 | 0 | **20** |
| Trad6_Q3_FN | 225 | 206 (91.56%) | **19** | 5.09% | 2 | 2 | **15** |
| Trad6_Q2_FN | 116 | 98 (84.48%) | **18** | 4.83% | 0 | 0 | **18** |
| CocoGlide_Q2_FN | 27 | 19 (70.37%) | **8** | 2.14% | 0 | 0 | **8** |
| **Total (All Disagreements)** | 1145 | 772 (67.42%) | **373** | 100.00% | 43 | 69 | **261** |

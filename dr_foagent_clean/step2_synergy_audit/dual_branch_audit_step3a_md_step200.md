# Dual-Branch Synergy Audit [step3a_md_step200]

## 0. Logit Distribution & Scale Diagnostics (Classic-7, n=4,148, zero label use)
- Active scale source: `unsupervised_eval_set_exploratory` (`std_rgb_used=4.1551`, `std_phys_used=2.8391`, ratio=**1.46x**)
- Observed eval `z_rgb`: mean=0.515, **std=4.155**, median(|z|)=3.500, p90(|z|)=6.500, extreme(`p<0.01 or p>0.99`)=32.45%
- Observed eval `z_phys`: mean=1.145, **std=2.839**, median(|z|)=1.180, p90(|z|)=5.935, extreme(`p<0.01 or p>0.99`)=16.01%
- Observed eval scale ratio `std(z_rgb) / std(z_phys)` = **1.46x** (ghost boxes ignored on HF-real rows: `0`)

## 1. Quadrant Breakdown (Default Threshold z>0) & Post-hoc Oracle vs Paper Table 1

| Dataset | N | RGB ACC | Phys ACC | Q1 (Both OK) | Q2-FP (Phys saves AU) | Q2-FN (Phys catches TP) | Q3-FP (RGB saves AU) | Q3-FN (RGB catches TP) | Q4 (FP/FN) | Oracle ACC | vs Paper |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| casia1 | 1720 | 91.16% | 85.29% | 1377 | 41 | 49 | 89 | 102 | 62 (5/57) | **96.40%** | +4.60% |
| coverage | 200 | 70.50% | 77.50% | 114 | 31 | 10 | 7 | 20 | 18 (11/7) | **91.00%** | +13.00% |
| cocoglide | 1024 | 73.73% | 68.46% | 540 | 122 | 39 | 44 | 171 | 108 (20/88) | **89.45%** | +11.03% |
| columbia | 363 | 91.74% | 92.29% | 312 | 23 | 0 | 20 | 1 | 7 (7/0) | **98.07%** | +8.54% |
| dso | 200 | 78.50% | 88.50% | 135 | 3 | 39 | 18 | 4 | 1 (0/1) | **99.50%** | +14.00% |
| korus | 440 | 66.59% | 71.59% | 238 | 32 | 45 | 17 | 38 | 70 (1/69) | **84.09%** | +15.00% |
| in_the_wild | 201 | 90.55% | 79.10% | 147 | 0 | 12 | 0 | 35 | 7 (0/7) | **96.52%** | +1.99% |
| **Classic-7 Total** | 4148 | 82.67% | 79.77% | 2863 | 252 | 194 | 195 | 371 | 273 (44/229) | **93.42%** | **+8.37%** |
| **Non-CASIA1 (6-bench)** | 2428 | 76.65% | 75.86% | 1486 | 211 | 145 | 106 | 269 | 211 (39/172) | **91.31%** | **+11.04%** |
| **Traditional-6 (excl. CocoGlide)** | 3124 | 85.60% | 83.48% | 2323 | 130 | 155 | 151 | 200 | 165 (24/141) | **94.72%** | - |
| **Diffusion-1 (CocoGlide)** | 1024 | 73.73% | 68.46% | 540 | 122 | 39 | 44 | 171 | 108 (20/88) | **89.45%** | **+11.03%** |

> Note: `in_the_wild` has 0 authentic images (`n_tp=201`) and is excluded from Macro FPR. Recall: RGB=90.55%, Phys=79.10%.

## 2. Zero-Label Rule Fusion Baselines (Deduplicated: Raw vs Logit Scale-Aligned)

> Note: Equal-weight `Score Avg (0.5/0.5)`, `Max-Confidence`, `Prob Sum (0.5/0.5)`, and `Logit Sum (0.5/0.5)` produce mathematically identical binary decisions (`sigma(-x) = 1 - sigma(x)`); redundant rows are merged.

| Method | Classic-7 W_ACC | Non-CASIA1 W_ACC | Classic-6 Macro FPR | Classic-6 Macro AUROC | Trad-6 W_ACC | CocoGlide ACC (FPR / FNR) | vs Official 81.77% | vs Paper 85.05% |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| RGB Solo (exact z_rgb > 0) | **82.67%** | 76.65% | 18.31% | 0.8639 | 85.59% | 73.73% (27.73% / 24.80%) | +0.90% | -2.38% |
| Phys Solo (MMFusion v1 z_phys > 0) | **79.77%** | 75.87% | 13.86% | 0.8799 | 83.48% | 68.46% (12.50% / 50.59%) | -2.00% | -5.28% |
| Raw Score Avg (0.5/0.5) | **85.39%** | 80.27% | 15.53% | 0.9096 | 88.19% | 76.86% (19.14% / 27.15%) | +3.62% | +0.34% |
| Aligned Score Avg (0.5/0.5, eq. Max-Conf/Logit 0.5) | **86.02%** | 81.22% | 13.98% | 0.9122 | 88.99% | 76.95% (17.77% / 28.32%) | +4.25% | +0.97% |
| Aligned Logit Sum (w_rgb=0.3, w_phys=0.7) | **84.98%** | 80.48% | 12.22% | 0.9126 | 88.70% | 73.63% (15.23% / 37.50%) | +3.21% | -0.07% |
| Aligned Logit Sum (w_rgb=0.7, w_phys=0.3) | **84.84%** | 79.37% | 16.57% | 0.8987 | 87.65% | 76.27% (22.66% / 24.80%) | +3.07% | -0.21% |
| **Post-hoc Oracle Upper Bound** | **93.42%** | 91.31% | - | - | 94.72% | 89.45% | +11.65% | **+8.37%** |

## 3. Diffusion vs Traditional PS Divergence Slice

> Strictly excludes `file_ext / is_jpeg`, native resolution, and `dataset_name` from Arbiter-facing features (`Columbia` and `SID-Set` have 180-degree opposite extension-label bindings).

| Slice | N | med z_rgb | med z_phys | med |dp_tilde| | med m_max | med peak/noise | ValidBox% | NonFullBox (N) | med in_box | med out_box | **med (in-out)** |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Trad6_Q2_FP (AU: RGB wrong, Phys right) | 130 | 1.50 | -0.61 | 0.134 | 0.930 | 317.0 | 96.15% | 120 (92.31%) | 0.034 | 0.016 | **0.007** |
| CocoGlide_Q3_FN (TP: RGB right, Phys misses Diffusion) | 171 | 2.12 | -0.72 | 0.198 | 0.782 | 328.8 | 99.42% | 165 (96.49%) | 0.044 | 0.006 | **0.023** |
| Trad6_Q3_FN (TP: RGB right, Phys misses PS) | 200 | 2.50 | -0.45 | 0.194 | 0.984 | 500.0 | 99.50% | 190 (95.00%) | 0.144 | 0.015 | **0.085** |
| CocoGlide_Q2_FP (AU: RGB wrong, Phys right) | 122 | 1.25 | -1.05 | 0.176 | 0.567 | 452.4 | 97.54% | 116 (95.08%) | 0.017 | 0.003 | **0.008** |
| Trad6_Q2_FN (TP: RGB misses, Phys right) | 155 | -1.75 | 2.34 | 0.321 | 1.000 | 500.0 | 0.00% | 0 (0.00%) | - | - | **-** |
| CocoGlide_Q2_FN (TP: RGB misses, Phys right) | 39 | -1.62 | 1.78 | 0.263 | 0.999 | 500.0 | 0.00% | 0 (0.00%) | - | - | **-** |
| Trad6_Q3_FP (AU: RGB right, Phys wrong) | 151 | -3.88 | 0.49 | 0.260 | 0.999 | 500.0 | 0.00% | 0 (0.00%) | - | - | **-** |
| CocoGlide_Q3_FP (AU: RGB right, Phys wrong) | 44 | -2.44 | 0.71 | 0.228 | 0.998 | 500.0 | 0.00% | 0 (0.00%) | - | - | **-** |

## 4. Endogenous Feature Disagreement Analysis (All Classic-7 Q2 vs Q3, Leakage-Free Features Only)

### By Aligned Confidence Gap |p_rgb_tilde - p_phys_tilde|
| Bucket | Disagreements (N) | Q2-FP | Q2-FN | Q3-FP | Q3-FN | Phys Win Rate (Q2/(Q2+Q3)) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| < 0.25 | 647 | 210 | 72 | 97 | 268 | **43.59%** |
| 0.25 - 0.50 | 351 | 42 | 111 | 95 | 103 | **43.59%** |
| >= 0.50 | 14 | 0 | 11 | 3 | 0 | **78.57%** |

### By Physical Heatmap m_max
| Bucket | Disagreements (N) | Q2-FP | Q2-FN | Q3-FP | Q3-FN | Phys Win Rate (Q2/(Q2+Q3)) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| flat (< 0.25) | 91 | 47 | 0 | 0 | 44 | **51.65%** |
| mid (0.25 - 0.75) | 128 | 63 | 0 | 0 | 65 | **49.22%** |
| strong (>= 0.75) | 793 | 142 | 194 | 195 | 262 | **42.37%** |

### By Physical Peak-to-Noise Ratio
| Bucket | Disagreements (N) | Q2-FP | Q2-FN | Q3-FP | Q3-FN | Phys Win Rate (Q2/(Q2+Q3)) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| < 5 | 53 | 4 | 13 | 30 | 6 | **32.08%** |
| 5 - 20 | 78 | 27 | 9 | 13 | 29 | **46.15%** |
| >= 20 | 881 | 221 | 172 | 152 | 336 | **44.61%** |

### By Spatial Box Contrast (in_box_mean - out_box_mean, valid non-fullframe boxes only)
| Bucket | Disagreements (N) | Q2-FP | Q2-FN | Q3-FP | Q3-FN | Phys Win Rate (Q2/(Q2+Q3)) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| <= 0.00 (no phys inside box) | 172 | 86 | 0 | 0 | 86 | **50.00%** |
| 0.00 - 0.15 (weak) | 253 | 102 | 0 | 0 | 151 | **40.32%** |
| >= 0.15 (strong overlap) | 166 | 48 | 0 | 0 | 118 | **28.92%** |

## 5. Residual Error Battlefield after Aligned 0.5/0.5 (N=307 solvable errors -> +7.40% to Oracle)

| Slice | Total Disagreements | Solved by Aligned 0.5/0.5 | **Residual Errors (Arbiter Target)** | Share of Residual | flat (<0.25) | mid (0.25-0.75) | **strong (>=0.75)** |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Trad6_Q2_FP | 130 | 47 (36.15%) | **83** | 27.04% | 0 | 12 | **71** |
| CocoGlide_Q2_FP | 122 | 64 (52.46%) | **58** | 18.89% | 7 | 21 | **30** |
| Trad6_Q2_FN | 155 | 100 (64.52%) | **55** | 17.92% | 0 | 0 | **55** |
| CocoGlide_Q3_FN | 171 | 127 (74.27%) | **44** | 14.33% | 19 | 14 | **11** |
| Trad6_Q3_FN | 200 | 178 (89.00%) | **22** | 7.17% | 1 | 4 | **17** |
| Trad6_Q3_FP | 151 | 132 (87.42%) | **19** | 6.19% | 0 | 0 | **19** |
| CocoGlide_Q2_FN | 39 | 26 (66.67%) | **13** | 4.23% | 0 | 0 | **13** |
| CocoGlide_Q3_FP | 44 | 31 (70.45%) | **13** | 4.23% | 0 | 0 | **13** |
| **Total (All Disagreements)** | 1012 | 705 (69.66%) | **307** | 100.00% | 27 | 51 | **229** |

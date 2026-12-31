# Dual-Branch Synergy Audit [step3a_v2_md2_step50]

## 0. Logit Distribution & Scale Diagnostics (Classic-7, n=4,148, zero label use)
- Active scale source: `unsupervised_eval_set_exploratory` (`std_rgb_used=3.5862`, `std_phys_used=2.8391`, ratio=**1.26x**)
- Observed eval `z_rgb`: mean=1.809, **std=3.586**, median(|z|)=2.375, p90(|z|)=7.250, extreme(`p<0.01 or p>0.99`)=26.76%
- Observed eval `z_phys`: mean=1.145, **std=2.839**, median(|z|)=1.180, p90(|z|)=5.935, extreme(`p<0.01 or p>0.99`)=16.01%
- Observed eval scale ratio `std(z_rgb) / std(z_phys)` = **1.26x** (ghost boxes ignored on HF-real rows: `0`)

## 1. Quadrant Breakdown (Default Threshold z>0) & Post-hoc Oracle vs Paper Table 1

| Dataset | N | RGB ACC | Phys ACC | Q1 (Both OK) | Q2-FP (Phys saves AU) | Q2-FN (Phys catches TP) | Q3-FP (RGB saves AU) | Q3-FN (RGB catches TP) | Q4 (FP/FN) | Oracle ACC | vs Paper |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| casia1 | 1720 | 90.23% | 85.29% | 1355 | 83 | 29 | 82 | 115 | 56 (12/44) | **96.74%** | +4.94% |
| coverage | 200 | 66.00% | 77.50% | 103 | 47 | 5 | 6 | 23 | 16 (12/4) | **92.00%** | +14.00% |
| cocoglide | 1024 | 70.90% | 68.46% | 483 | 190 | 28 | 36 | 207 | 80 (28/52) | **92.19%** | +13.77% |
| columbia | 363 | 88.15% | 92.29% | 302 | 33 | 0 | 17 | 1 | 10 (10/0) | **97.25%** | +7.72% |
| dso | 200 | 80.00% | 88.50% | 140 | 7 | 30 | 16 | 4 | 3 (2/1) | **98.50%** | +13.00% |
| korus | 440 | 65.23% | 71.59% | 229 | 46 | 40 | 14 | 44 | 67 (4/63) | **84.77%** | +15.68% |
| in_the_wild | 201 | 94.03% | 79.10% | 153 | 0 | 6 | 0 | 36 | 6 (0/6) | **97.01%** | +2.48% |
| **Classic-7 Total** | 4148 | 81.15% | 79.77% | 2765 | 406 | 138 | 171 | 430 | 238 (68/170) | **94.26%** | **+9.21%** |
| **Non-CASIA1 (6-bench)** | 2428 | 74.71% | 75.86% | 1410 | 323 | 109 | 89 | 315 | 182 (56/126) | **92.50%** | **+12.23%** |
| **Traditional-6 (excl. CocoGlide)** | 3124 | 84.51% | 83.48% | 2282 | 216 | 110 | 135 | 223 | 158 (40/118) | **94.94%** | - |
| **Diffusion-1 (CocoGlide)** | 1024 | 70.90% | 68.46% | 483 | 190 | 28 | 36 | 207 | 80 (28/52) | **92.19%** | **+13.77%** |

> Note: `in_the_wild` has 0 authentic images (`n_tp=201`) and is excluded from Macro FPR. Recall: RGB=94.03%, Phys=79.10%.

## 2. Zero-Label Rule Fusion Baselines (Deduplicated: Raw vs Logit Scale-Aligned)

> Note: Equal-weight `Score Avg (0.5/0.5)`, `Max-Confidence`, `Prob Sum (0.5/0.5)`, and `Logit Sum (0.5/0.5)` produce mathematically identical binary decisions (`sigma(-x) = 1 - sigma(x)`); redundant rows are merged.

| Method | Classic-7 W_ACC | Non-CASIA1 W_ACC | Classic-6 Macro FPR | Classic-6 Macro AUROC | Trad-6 W_ACC | CocoGlide ACC (FPR / FNR) | vs Official 81.77% | vs Paper 85.05% |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| RGB Solo (exact z_rgb > 0) | **81.15%** | 74.71% | 28.11% | 0.8630 | 84.51% | 70.90% (42.58% / 15.62%) | -0.62% | -3.90% |
| Phys Solo (MMFusion v1 z_phys > 0) | **79.77%** | 75.87% | 13.86% | 0.8799 | 83.48% | 68.46% (12.50% / 50.59%) | -2.00% | -5.28% |
| Raw Score Avg (0.5/0.5) | **84.88%** | 79.82% | 22.88% | 0.9087 | 88.09% | 75.10% (30.86% / 18.95%) | +3.11% | -0.17% |
| Aligned Score Avg (0.5/0.5, eq. Max-Conf/Logit 0.5) | **85.08%** | 80.27% | 21.94% | 0.9112 | 88.19% | 75.59% (27.93% / 20.90%) | +3.31% | +0.03% |
| Aligned Logit Sum (w_rgb=0.3, w_phys=0.7) | **85.01%** | 80.52% | 17.80% | 0.9113 | 88.45% | 74.51% (21.48% / 29.49%) | +3.24% | -0.04% |
| Aligned Logit Sum (w_rgb=0.7, w_phys=0.3) | **83.75%** | 78.21% | 25.28% | 0.8991 | 86.84% | 74.32% (35.94% / 15.43%) | +1.98% | -1.30% |
| **Post-hoc Oracle Upper Bound** | **94.26%** | 92.50% | - | - | 94.94% | 92.19% | +12.49% | **+9.21%** |

## 3. Diffusion vs Traditional PS Divergence Slice

> Strictly excludes `file_ext / is_jpeg`, native resolution, and `dataset_name` from Arbiter-facing features (`Columbia` and `SID-Set` have 180-degree opposite extension-label bindings).

| Slice | N | med z_rgb | med z_phys | med |dp_tilde| | med m_max | med peak/noise | ValidBox% | NonFullBox (N) | med in_box | med out_box | **med (in-out)** |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Trad6_Q2_FP (AU: RGB wrong, Phys right) | 216 | 1.38 | -0.64 | 0.160 | 0.933 | 329.7 | 97.22% | 188 (87.04%) | 0.030 | 0.013 | **0.006** |
| CocoGlide_Q3_FN (TP: RGB right, Phys misses Diffusion) | 207 | 2.38 | -0.75 | 0.241 | 0.713 | 412.9 | 100.00% | 196 (94.69%) | 0.039 | 0.006 | **0.019** |
| Trad6_Q3_FN (TP: RGB right, Phys misses PS) | 223 | 3.00 | -0.44 | 0.243 | 0.983 | 500.0 | 99.55% | 209 (93.72%) | 0.129 | 0.015 | **0.062** |
| CocoGlide_Q2_FP (AU: RGB wrong, Phys right) | 190 | 1.31 | -1.12 | 0.195 | 0.519 | 471.1 | 97.89% | 181 (95.26%) | 0.013 | 0.003 | **0.004** |
| Trad6_Q2_FN (TP: RGB misses, Phys right) | 110 | -1.00 | 2.42 | 0.282 | 1.000 | 500.0 | 0.00% | 0 (0.00%) | - | - | **-** |
| CocoGlide_Q2_FN (TP: RGB misses, Phys right) | 28 | -0.62 | 1.95 | 0.213 | 0.999 | 427.4 | 0.00% | 0 (0.00%) | - | - | **-** |
| Trad6_Q3_FP (AU: RGB right, Phys wrong) | 135 | -1.88 | 0.49 | 0.175 | 0.999 | 500.0 | 0.00% | 0 (0.00%) | - | - | **-** |
| CocoGlide_Q3_FP (AU: RGB right, Phys wrong) | 36 | -1.38 | 0.80 | 0.163 | 0.998 | 500.0 | 0.00% | 0 (0.00%) | - | - | **-** |

## 4. Endogenous Feature Disagreement Analysis (All Classic-7 Q2 vs Q3, Leakage-Free Features Only)

### By Aligned Confidence Gap |p_rgb_tilde - p_phys_tilde|
| Bucket | Disagreements (N) | Q2-FP | Q2-FN | Q3-FP | Q3-FN | Phys Win Rate (Q2/(Q2+Q3)) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| < 0.25 | 753 | 315 | 65 | 140 | 233 | **50.46%** |
| 0.25 - 0.50 | 388 | 90 | 70 | 31 | 197 | **41.24%** |
| >= 0.50 | 4 | 1 | 3 | 0 | 0 | **100.00%** |

### By Physical Heatmap m_max
| Bucket | Disagreements (N) | Q2-FP | Q2-FN | Q3-FP | Q3-FN | Phys Win Rate (Q2/(Q2+Q3)) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| flat (< 0.25) | 144 | 87 | 0 | 0 | 57 | **60.42%** |
| mid (0.25 - 0.75) | 176 | 94 | 0 | 0 | 82 | **53.41%** |
| strong (>= 0.75) | 825 | 225 | 138 | 171 | 291 | **44.00%** |

### By Physical Peak-to-Noise Ratio
| Bucket | Disagreements (N) | Q2-FP | Q2-FN | Q3-FP | Q3-FN | Phys Win Rate (Q2/(Q2+Q3)) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| < 5 | 49 | 6 | 7 | 28 | 8 | **26.53%** |
| 5 - 20 | 94 | 43 | 4 | 12 | 35 | **50.00%** |
| >= 20 | 1002 | 357 | 127 | 131 | 387 | **48.30%** |

### By Spatial Box Contrast (in_box_mean - out_box_mean, valid non-fullframe boxes only)
| Bucket | Disagreements (N) | Q2-FP | Q2-FN | Q3-FP | Q3-FN | Phys Win Rate (Q2/(Q2+Q3)) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| <= 0.00 (no phys inside box) | 240 | 141 | 0 | 0 | 99 | **58.75%** |
| 0.00 - 0.15 (weak) | 339 | 162 | 0 | 0 | 177 | **47.79%** |
| >= 0.15 (strong overlap) | 195 | 66 | 0 | 0 | 129 | **33.85%** |

## 5. Residual Error Battlefield after Aligned 0.5/0.5 (N=381 solvable errors -> +9.19% to Oracle)

| Slice | Total Disagreements | Solved by Aligned 0.5/0.5 | **Residual Errors (Arbiter Target)** | Share of Residual | flat (<0.25) | mid (0.25-0.75) | **strong (>=0.75)** |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Trad6_Q2_FP | 216 | 79 (36.57%) | **137** | 35.96% | 4 | 22 | **111** |
| CocoGlide_Q2_FP | 190 | 96 (50.53%) | **94** | 24.67% | 15 | 28 | **51** |
| CocoGlide_Q3_FN | 207 | 160 (77.29%) | **47** | 12.34% | 25 | 16 | **6** |
| Trad6_Q3_FP | 135 | 100 (74.07%) | **35** | 9.19% | 0 | 0 | **35** |
| Trad6_Q2_FN | 110 | 88 (80.00%) | **22** | 5.77% | 0 | 0 | **22** |
| CocoGlide_Q3_FP | 36 | 15 (41.67%) | **21** | 5.51% | 0 | 0 | **21** |
| Trad6_Q3_FN | 223 | 206 (92.38%) | **17** | 4.46% | 2 | 4 | **11** |
| CocoGlide_Q2_FN | 28 | 20 (71.43%) | **8** | 2.10% | 0 | 0 | **8** |
| **Total (All Disagreements)** | 1145 | 764 (66.72%) | **381** | 100.00% | 46 | 70 | **265** |

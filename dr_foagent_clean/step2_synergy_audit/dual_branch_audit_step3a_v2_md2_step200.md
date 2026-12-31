# Dual-Branch Synergy Audit [step3a_v2_md2_step200]

## 0. Logit Distribution & Scale Diagnostics (Classic-7, n=4,148, zero label use)
- Active scale source: `unsupervised_eval_set_exploratory` (`std_rgb_used=3.3890`, `std_phys_used=2.8391`, ratio=**1.19x**)
- Observed eval `z_rgb`: mean=1.260, **std=3.389**, median(|z|)=2.250, p90(|z|)=6.500, extreme(`p<0.01 or p>0.99`)=21.22%
- Observed eval `z_phys`: mean=1.145, **std=2.839**, median(|z|)=1.180, p90(|z|)=5.935, extreme(`p<0.01 or p>0.99`)=16.01%
- Observed eval scale ratio `std(z_rgb) / std(z_phys)` = **1.19x** (ghost boxes ignored on HF-real rows: `0`)

## 1. Quadrant Breakdown (Default Threshold z>0) & Post-hoc Oracle vs Paper Table 1

| Dataset | N | RGB ACC | Phys ACC | Q1 (Both OK) | Q2-FP (Phys saves AU) | Q2-FN (Phys catches TP) | Q3-FP (RGB saves AU) | Q3-FN (RGB catches TP) | Q4 (FP/FN) | Oracle ACC | vs Paper |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| casia1 | 1720 | 91.80% | 85.29% | 1378 | 51 | 38 | 89 | 112 | 52 (5/47) | **96.98%** | +5.18% |
| coverage | 200 | 69.50% | 77.50% | 109 | 39 | 7 | 7 | 23 | 15 (11/4) | **92.50%** | +14.50% |
| cocoglide | 1024 | 73.54% | 68.46% | 524 | 144 | 33 | 39 | 190 | 94 (25/69) | **90.82%** | +12.40% |
| columbia | 363 | 89.81% | 92.29% | 305 | 30 | 0 | 20 | 1 | 7 (7/0) | **98.07%** | +8.54% |
| dso | 200 | 78.50% | 88.50% | 137 | 5 | 35 | 16 | 4 | 3 (2/1) | **98.50%** | +13.00% |
| korus | 440 | 65.45% | 71.59% | 231 | 42 | 42 | 15 | 42 | 68 (3/65) | **84.55%** | +15.46% |
| in_the_wild | 201 | 92.54% | 79.10% | 151 | 0 | 8 | 0 | 35 | 7 (0/7) | **96.52%** | +1.99% |
| **Classic-7 Total** | 4148 | 82.64% | 79.77% | 2835 | 311 | 163 | 186 | 407 | 246 (53/193) | **94.07%** | **+9.02%** |
| **Non-CASIA1 (6-bench)** | 2428 | 76.15% | 75.86% | 1457 | 260 | 125 | 97 | 295 | 194 (48/146) | **92.01%** | **+11.74%** |
| **Traditional-6 (excl. CocoGlide)** | 3124 | 85.63% | 83.48% | 2311 | 167 | 130 | 147 | 217 | 152 (28/124) | **95.13%** | - |
| **Diffusion-1 (CocoGlide)** | 1024 | 73.54% | 68.46% | 524 | 144 | 33 | 39 | 190 | 94 (25/69) | **90.82%** | **+12.40%** |

> Note: `in_the_wild` has 0 authentic images (`n_tp=201`) and is excluded from Macro FPR. Recall: RGB=92.54%, Phys=79.10%.

## 2. Zero-Label Rule Fusion Baselines (Deduplicated: Raw vs Logit Scale-Aligned)

> Note: Equal-weight `Score Avg (0.5/0.5)`, `Max-Confidence`, `Prob Sum (0.5/0.5)`, and `Logit Sum (0.5/0.5)` produce mathematically identical binary decisions (`sigma(-x) = 1 - sigma(x)`); redundant rows are merged.

| Method | Classic-7 W_ACC | Non-CASIA1 W_ACC | Classic-6 Macro FPR | Classic-6 Macro AUROC | Trad-6 W_ACC | CocoGlide ACC (FPR / FNR) | vs Official 81.77% | vs Paper 85.05% |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| RGB Solo (exact z_rgb > 0) | **82.64%** | 76.16% | 22.95% | 0.8651 | 85.63% | 73.54% (33.01% / 19.92%) | +0.87% | -2.41% |
| Phys Solo (MMFusion v1 z_phys > 0) | **79.77%** | 75.87% | 13.86% | 0.8799 | 83.48% | 68.46% (12.50% / 50.59%) | -2.00% | -5.28% |
| Raw Score Avg (0.5/0.5) | **85.92%** | 80.97% | 18.50% | 0.9121 | 88.99% | 76.56% (23.05% / 23.83%) | +4.15% | +0.87% |
| Aligned Score Avg (0.5/0.5, eq. Max-Conf/Logit 0.5) | **86.26%** | 81.63% | 17.32% | 0.9145 | 89.50% | 76.37% (22.27% / 25.00%) | +4.49% | +1.21% |
| Aligned Logit Sum (w_rgb=0.3, w_phys=0.7) | **85.18%** | 80.56% | 15.10% | 0.9126 | 88.80% | 74.12% (17.77% / 33.98%) | +3.41% | +0.13% |
| Aligned Logit Sum (w_rgb=0.7, w_phys=0.3) | **85.13%** | 79.61% | 20.03% | 0.9038 | 87.97% | 76.46% (26.37% / 20.70%) | +3.36% | +0.08% |
| **Post-hoc Oracle Upper Bound** | **94.07%** | 92.01% | - | - | 95.13% | 90.82% | +12.30% | **+9.02%** |

## 3. Diffusion vs Traditional PS Divergence Slice

> Strictly excludes `file_ext / is_jpeg`, native resolution, and `dataset_name` from Arbiter-facing features (`Columbia` and `SID-Set` have 180-degree opposite extension-label bindings).

| Slice | N | med z_rgb | med z_phys | med |dp_tilde| | med m_max | med peak/noise | ValidBox% | NonFullBox (N) | med in_box | med out_box | **med (in-out)** |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Trad6_Q2_FP (AU: RGB wrong, Phys right) | 167 | 1.25 | -0.64 | 0.146 | 0.948 | 364.0 | 97.60% | 160 (95.81%) | 0.024 | 0.014 | **0.005** |
| CocoGlide_Q3_FN (TP: RGB right, Phys misses Diffusion) | 190 | 1.88 | -0.72 | 0.213 | 0.773 | 379.0 | 98.95% | 185 (97.37%) | 0.045 | 0.006 | **0.023** |
| Trad6_Q3_FN (TP: RGB right, Phys misses PS) | 217 | 2.38 | -0.45 | 0.213 | 0.983 | 500.0 | 100.00% | 209 (96.31%) | 0.140 | 0.017 | **0.080** |
| CocoGlide_Q2_FP (AU: RGB wrong, Phys right) | 144 | 1.00 | -1.07 | 0.182 | 0.549 | 444.3 | 97.92% | 139 (96.53%) | 0.013 | 0.003 | **0.005** |
| Trad6_Q2_FN (TP: RGB misses, Phys right) | 130 | -1.12 | 2.38 | 0.290 | 1.000 | 500.0 | 0.00% | 0 (0.00%) | - | - | **-** |
| CocoGlide_Q2_FN (TP: RGB misses, Phys right) | 33 | -1.00 | 1.93 | 0.240 | 0.999 | 500.0 | 0.00% | 0 (0.00%) | - | - | **-** |
| Trad6_Q3_FP (AU: RGB right, Phys wrong) | 147 | -2.00 | 0.49 | 0.191 | 0.999 | 500.0 | 0.00% | 0 (0.00%) | - | - | **-** |
| CocoGlide_Q3_FP (AU: RGB right, Phys wrong) | 39 | -1.62 | 0.87 | 0.181 | 0.998 | 500.0 | 0.00% | 0 (0.00%) | - | - | **-** |

## 4. Endogenous Feature Disagreement Analysis (All Classic-7 Q2 vs Q3, Leakage-Free Features Only)

### By Aligned Confidence Gap |p_rgb_tilde - p_phys_tilde|
| Bucket | Disagreements (N) | Q2-FP | Q2-FN | Q3-FP | Q3-FN | Phys Win Rate (Q2/(Q2+Q3)) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| < 0.25 | 730 | 256 | 73 | 138 | 263 | **45.07%** |
| 0.25 - 0.50 | 332 | 54 | 87 | 47 | 144 | **42.47%** |
| >= 0.50 | 5 | 1 | 3 | 1 | 0 | **80.00%** |

### By Physical Heatmap m_max
| Bucket | Disagreements (N) | Q2-FP | Q2-FN | Q3-FP | Q3-FN | Phys Win Rate (Q2/(Q2+Q3)) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| flat (< 0.25) | 106 | 57 | 0 | 0 | 49 | **53.77%** |
| mid (0.25 - 0.75) | 150 | 75 | 0 | 0 | 75 | **50.00%** |
| strong (>= 0.75) | 811 | 179 | 163 | 186 | 283 | **42.17%** |

### By Physical Peak-to-Noise Ratio
| Bucket | Disagreements (N) | Q2-FP | Q2-FN | Q3-FP | Q3-FN | Phys Win Rate (Q2/(Q2+Q3)) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| < 5 | 50 | 4 | 9 | 29 | 8 | **26.00%** |
| 5 - 20 | 82 | 31 | 6 | 12 | 33 | **45.12%** |
| >= 20 | 935 | 276 | 148 | 145 | 366 | **45.35%** |

### By Spatial Box Contrast (in_box_mean - out_box_mean, valid non-fullframe boxes only)
| Bucket | Disagreements (N) | Q2-FP | Q2-FN | Q3-FP | Q3-FN | Phys Win Rate (Q2/(Q2+Q3)) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| <= 0.00 (no phys inside box) | 212 | 115 | 0 | 0 | 97 | **54.25%** |
| 0.00 - 0.15 (weak) | 293 | 129 | 0 | 0 | 164 | **44.03%** |
| >= 0.15 (strong overlap) | 188 | 55 | 0 | 0 | 133 | **29.26%** |

## 5. Residual Error Battlefield after Aligned 0.5/0.5 (N=324 solvable errors -> +7.81% to Oracle)

| Slice | Total Disagreements | Solved by Aligned 0.5/0.5 | **Residual Errors (Arbiter Target)** | Share of Residual | flat (<0.25) | mid (0.25-0.75) | **strong (>=0.75)** |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Trad6_Q2_FP | 167 | 66 (39.52%) | **101** | 31.17% | 1 | 20 | **80** |
| CocoGlide_Q2_FP | 144 | 72 (50.00%) | **72** | 22.22% | 9 | 25 | **38** |
| CocoGlide_Q3_FN | 190 | 140 (73.68%) | **50** | 15.43% | 21 | 18 | **11** |
| Trad6_Q3_FP | 147 | 118 (80.27%) | **29** | 8.95% | 0 | 0 | **29** |
| Trad6_Q2_FN | 130 | 107 (82.31%) | **23** | 7.10% | 0 | 0 | **23** |
| Trad6_Q3_FN | 217 | 194 (89.40%) | **23** | 7.10% | 2 | 6 | **15** |
| CocoGlide_Q3_FP | 39 | 22 (56.41%) | **17** | 5.25% | 0 | 0 | **17** |
| CocoGlide_Q2_FN | 33 | 24 (72.73%) | **9** | 2.78% | 0 | 0 | **9** |
| **Total (All Disagreements)** | 1067 | 743 (69.63%) | **324** | 100.00% | 33 | 69 | **222** |

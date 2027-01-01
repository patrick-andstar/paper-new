# Dual-Branch Synergy Audit [step3a_v3_stage2_v3_run1_step90]

## 0. Logit Distribution & Scale Diagnostics (Classic-7, n=4,148, zero label use)
- Active scale source: `unsupervised_eval_set_exploratory` (`std_rgb_used=3.0469`, `std_phys_used=2.8391`, ratio=**1.07x**)
- Observed eval `z_rgb`: mean=0.307, **std=3.047**, median(|z|)=2.625, p90(|z|)=4.750, extreme(`p<0.01 or p>0.99`)=12.34%
- Observed eval `z_phys`: mean=1.145, **std=2.839**, median(|z|)=1.180, p90(|z|)=5.935, extreme(`p<0.01 or p>0.99`)=16.01%
- Observed eval scale ratio `std(z_rgb) / std(z_phys)` = **1.07x** (ghost boxes ignored on HF-real rows: `0`)

## 1. Quadrant Breakdown (Default Threshold z>0) & Post-hoc Oracle vs Paper Table 1

| Dataset | N | RGB ACC | Phys ACC | Q1 (Both OK) | Q2-FP (Phys saves AU) | Q2-FN (Phys catches TP) | Q3-FP (RGB saves AU) | Q3-FN (RGB catches TP) | Q4 (FP/FN) | Oracle ACC | vs Paper |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| casia1 | 1720 | 91.10% | 85.29% | 1376 | 41 | 50 | 89 | 102 | 62 (5/57) | **96.40%** | +4.60% |
| coverage | 200 | 71.00% | 77.50% | 115 | 30 | 10 | 7 | 20 | 18 (11/7) | **91.00%** | +13.00% |
| cocoglide | 1024 | 73.83% | 68.46% | 542 | 119 | 40 | 43 | 171 | 109 (21/88) | **89.36%** | +10.94% |
| columbia | 363 | 91.74% | 92.29% | 312 | 23 | 0 | 20 | 1 | 7 (7/0) | **98.07%** | +8.54% |
| dso | 200 | 78.00% | 88.50% | 134 | 3 | 40 | 18 | 4 | 1 (0/1) | **99.50%** | +14.00% |
| korus | 440 | 66.82% | 71.59% | 238 | 32 | 45 | 17 | 39 | 69 (1/68) | **84.32%** | +15.23% |
| in_the_wild | 201 | 90.05% | 79.10% | 146 | 0 | 13 | 0 | 35 | 7 (0/7) | **96.52%** | +1.99% |
| **Classic-7 Total** | 4148 | 82.67% | 79.77% | 2863 | 248 | 198 | 194 | 372 | 273 (45/228) | **93.42%** | **+8.37%** |
| **Non-CASIA1 (6-bench)** | 2428 | 76.69% | 75.86% | 1487 | 207 | 148 | 105 | 270 | 211 (40/171) | **91.31%** | **+11.04%** |
| **Traditional-6 (excl. CocoGlide)** | 3124 | 85.56% | 83.48% | 2321 | 129 | 158 | 151 | 201 | 164 (24/140) | **94.75%** | - |
| **Diffusion-1 (CocoGlide)** | 1024 | 73.83% | 68.46% | 542 | 119 | 40 | 43 | 171 | 109 (21/88) | **89.36%** | **+10.94%** |

> Note: `in_the_wild` has 0 authentic images (`n_tp=201`) and is excluded from Macro FPR. Recall: RGB=90.05%, Phys=79.10%.

## 2. Zero-Label Rule Fusion Baselines (Deduplicated: Raw vs Logit Scale-Aligned)

> Note: Equal-weight `Score Avg (0.5/0.5)`, `Max-Confidence`, `Prob Sum (0.5/0.5)`, and `Logit Sum (0.5/0.5)` produce mathematically identical binary decisions (`sigma(-x) = 1 - sigma(x)`); redundant rows are merged.

| Method | Classic-7 W_ACC | Non-CASIA1 W_ACC | Classic-6 Macro FPR | Classic-6 Macro AUROC | Trad-6 W_ACC | CocoGlide ACC (FPR / FNR) | vs Official 81.77% | vs Paper 85.05% |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| RGB Solo (exact z_rgb > 0) | **82.67%** | 76.69% | 18.08% | 0.8637 | 85.56% | 73.83% (27.34% / 25.00%) | +0.90% | -2.38% |
| Phys Solo (MMFusion v1 z_phys > 0) | **79.77%** | 75.87% | 13.86% | 0.8799 | 83.48% | 68.46% (12.50% / 50.59%) | -2.00% | -5.28% |
| Raw Score Avg (0.5/0.5) | **85.94%** | 81.14% | 14.22% | 0.9115 | 88.76% | 77.34% (17.97% / 27.34%) | +4.17% | +0.89% |
| Aligned Score Avg (0.5/0.5, eq. Max-Conf/Logit 0.5) | **85.95%** | 81.10% | 14.14% | 0.9125 | 88.83% | 77.15% (17.58% / 28.12%) | +4.18% | +0.90% |
| Aligned Logit Sum (w_rgb=0.3, w_phys=0.7) | **85.15%** | 80.68% | 12.03% | 0.9127 | 88.83% | 73.93% (15.04% / 37.11%) | +3.38% | +0.10% |
| Aligned Logit Sum (w_rgb=0.7, w_phys=0.3) | **84.69%** | 79.20% | 16.42% | 0.8990 | 87.48% | 76.17% (21.88% / 25.78%) | +2.92% | -0.36% |
| **Post-hoc Oracle Upper Bound** | **93.42%** | 91.31% | - | - | 94.75% | 89.36% | +11.65% | **+8.37%** |

## 3. Diffusion vs Traditional PS Divergence Slice

> Strictly excludes `file_ext / is_jpeg`, native resolution, and `dataset_name` from Arbiter-facing features (`Columbia` and `SID-Set` have 180-degree opposite extension-label bindings).

| Slice | N | med z_rgb | med z_phys | med |dp_tilde| | med m_max | med peak/noise | ValidBox% | NonFullBox (N) | med in_box | med out_box | **med (in-out)** |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Trad6_Q2_FP (AU: RGB wrong, Phys right) | 129 | 1.00 | -0.61 | 0.138 | 0.927 | 311.7 | 96.90% | 121 (93.80%) | 0.033 | 0.015 | **0.006** |
| CocoGlide_Q3_FN (TP: RGB right, Phys misses Diffusion) | 171 | 1.62 | -0.73 | 0.195 | 0.764 | 328.8 | 99.42% | 165 (96.49%) | 0.044 | 0.007 | **0.023** |
| Trad6_Q3_FN (TP: RGB right, Phys misses PS) | 201 | 1.88 | -0.46 | 0.195 | 0.984 | 500.0 | 100.00% | 191 (95.02%) | 0.147 | 0.015 | **0.091** |
| CocoGlide_Q2_FP (AU: RGB wrong, Phys right) | 119 | 0.88 | -1.07 | 0.178 | 0.568 | 479.2 | 98.32% | 113 (94.96%) | 0.019 | 0.004 | **0.010** |
| Trad6_Q2_FN (TP: RGB misses, Phys right) | 158 | -1.38 | 2.34 | 0.325 | 1.000 | 500.0 | 0.00% | 0 (0.00%) | - | - | **-** |
| CocoGlide_Q2_FN (TP: RGB misses, Phys right) | 40 | -1.19 | 1.86 | 0.269 | 0.999 | 427.4 | 0.00% | 0 (0.00%) | - | - | **-** |
| Trad6_Q3_FP (AU: RGB right, Phys wrong) | 151 | -2.88 | 0.49 | 0.267 | 0.999 | 500.0 | 0.00% | 0 (0.00%) | - | - | **-** |
| CocoGlide_Q3_FP (AU: RGB right, Phys wrong) | 43 | -1.88 | 0.74 | 0.239 | 0.998 | 500.0 | 0.00% | 0 (0.00%) | - | - | **-** |

## 4. Endogenous Feature Disagreement Analysis (All Classic-7 Q2 vs Q3, Leakage-Free Features Only)

### By Aligned Confidence Gap |p_rgb_tilde - p_phys_tilde|
| Bucket | Disagreements (N) | Q2-FP | Q2-FN | Q3-FP | Q3-FN | Phys Win Rate (Q2/(Q2+Q3)) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| < 0.25 | 644 | 208 | 71 | 91 | 274 | **43.32%** |
| 0.25 - 0.50 | 353 | 40 | 115 | 100 | 98 | **43.91%** |
| >= 0.50 | 15 | 0 | 12 | 3 | 0 | **80.00%** |

### By Physical Heatmap m_max
| Bucket | Disagreements (N) | Q2-FP | Q2-FN | Q3-FP | Q3-FN | Phys Win Rate (Q2/(Q2+Q3)) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| flat (< 0.25) | 90 | 45 | 0 | 0 | 45 | **50.00%** |
| mid (0.25 - 0.75) | 129 | 63 | 0 | 0 | 66 | **48.84%** |
| strong (>= 0.75) | 793 | 140 | 198 | 194 | 261 | **42.62%** |

### By Physical Peak-to-Noise Ratio
| Bucket | Disagreements (N) | Q2-FP | Q2-FN | Q3-FP | Q3-FN | Phys Win Rate (Q2/(Q2+Q3)) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| < 5 | 54 | 4 | 14 | 30 | 6 | **33.33%** |
| 5 - 20 | 77 | 26 | 9 | 13 | 29 | **45.45%** |
| >= 20 | 881 | 218 | 175 | 151 | 337 | **44.61%** |

### By Spatial Box Contrast (in_box_mean - out_box_mean, valid non-fullframe boxes only)
| Bucket | Disagreements (N) | Q2-FP | Q2-FN | Q3-FP | Q3-FN | Phys Win Rate (Q2/(Q2+Q3)) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| <= 0.00 (no phys inside box) | 171 | 85 | 0 | 0 | 86 | **49.71%** |
| 0.00 - 0.15 (weak) | 253 | 102 | 0 | 0 | 151 | **40.32%** |
| >= 0.15 (strong overlap) | 166 | 47 | 0 | 0 | 119 | **28.31%** |

## 5. Residual Error Battlefield after Aligned 0.5/0.5 (N=310 solvable errors -> +7.47% to Oracle)

| Slice | Total Disagreements | Solved by Aligned 0.5/0.5 | **Residual Errors (Arbiter Target)** | Share of Residual | flat (<0.25) | mid (0.25-0.75) | **strong (>=0.75)** |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Trad6_Q2_FP | 129 | 44 (34.11%) | **85** | 27.42% | 0 | 13 | **72** |
| CocoGlide_Q2_FP | 119 | 60 (50.42%) | **59** | 19.03% | 6 | 22 | **31** |
| Trad6_Q2_FN | 158 | 100 (63.29%) | **58** | 18.71% | 0 | 0 | **58** |
| CocoGlide_Q3_FN | 171 | 129 (75.44%) | **42** | 13.55% | 20 | 14 | **8** |
| Trad6_Q3_FN | 201 | 178 (88.56%) | **23** | 7.42% | 1 | 5 | **17** |
| Trad6_Q3_FP | 151 | 132 (87.42%) | **19** | 6.13% | 0 | 0 | **19** |
| CocoGlide_Q2_FN | 40 | 26 (65.00%) | **14** | 4.52% | 0 | 0 | **14** |
| CocoGlide_Q3_FP | 43 | 33 (76.74%) | **10** | 3.23% | 0 | 0 | **10** |
| **Total (All Disagreements)** | 1012 | 702 (69.37%) | **310** | 100.00% | 27 | 54 | **229** |

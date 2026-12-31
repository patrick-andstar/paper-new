# Dual-Branch Synergy Audit [step3a_md_step240]

## 0. Logit Distribution & Scale Diagnostics (Classic-7, n=4,148, zero label use)
- Active scale source: `unsupervised_eval_set_exploratory` (`std_rgb_used=4.1582`, `std_phys_used=2.8391`, ratio=**1.46x**)
- Observed eval `z_rgb`: mean=0.524, **std=4.158**, median(|z|)=3.500, p90(|z|)=6.500, extreme(`p<0.01 or p>0.99`)=32.43%
- Observed eval `z_phys`: mean=1.145, **std=2.839**, median(|z|)=1.180, p90(|z|)=5.935, extreme(`p<0.01 or p>0.99`)=16.01%
- Observed eval scale ratio `std(z_rgb) / std(z_phys)` = **1.46x** (ghost boxes ignored on HF-real rows: `0`)

## 1. Quadrant Breakdown (Default Threshold z>0) & Post-hoc Oracle vs Paper Table 1

| Dataset | N | RGB ACC | Phys ACC | Q1 (Both OK) | Q2-FP (Phys saves AU) | Q2-FN (Phys catches TP) | Q3-FP (RGB saves AU) | Q3-FN (RGB catches TP) | Q4 (FP/FN) | Oracle ACC | vs Paper |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| casia1 | 1720 | 91.10% | 85.29% | 1376 | 41 | 50 | 89 | 102 | 62 (5/57) | **96.40%** | +4.60% |
| coverage | 200 | 71.00% | 77.50% | 114 | 31 | 10 | 7 | 21 | 17 (11/6) | **91.50%** | +13.50% |
| cocoglide | 1024 | 73.63% | 68.46% | 541 | 121 | 39 | 43 | 170 | 110 (21/89) | **89.26%** | +10.84% |
| columbia | 363 | 92.01% | 92.29% | 313 | 22 | 0 | 20 | 1 | 7 (7/0) | **98.07%** | +8.54% |
| dso | 200 | 78.00% | 88.50% | 134 | 4 | 39 | 18 | 4 | 1 (0/1) | **99.50%** | +14.00% |
| korus | 440 | 66.59% | 71.59% | 238 | 32 | 45 | 16 | 39 | 70 (2/68) | **84.09%** | +15.00% |
| in_the_wild | 201 | 90.55% | 79.10% | 147 | 0 | 12 | 0 | 35 | 7 (0/7) | **96.52%** | +1.99% |
| **Classic-7 Total** | 4148 | 82.64% | 79.77% | 2863 | 251 | 195 | 193 | 372 | 274 (46/228) | **93.39%** | **+8.34%** |
| **Non-CASIA1 (6-bench)** | 2428 | 76.65% | 75.86% | 1487 | 210 | 145 | 104 | 270 | 212 (41/171) | **91.27%** | **+11.00%** |
| **Traditional-6 (excl. CocoGlide)** | 3124 | 85.60% | 83.48% | 2322 | 130 | 156 | 150 | 202 | 164 (25/139) | **94.75%** | - |
| **Diffusion-1 (CocoGlide)** | 1024 | 73.63% | 68.46% | 541 | 121 | 39 | 43 | 170 | 110 (21/89) | **89.26%** | **+10.84%** |

> Note: `in_the_wild` has 0 authentic images (`n_tp=201`) and is excluded from Macro FPR. Recall: RGB=90.55%, Phys=79.10%.

## 2. Zero-Label Rule Fusion Baselines (Deduplicated: Raw vs Logit Scale-Aligned)

> Note: Equal-weight `Score Avg (0.5/0.5)`, `Max-Confidence`, `Prob Sum (0.5/0.5)`, and `Logit Sum (0.5/0.5)` produce mathematically identical binary decisions (`sigma(-x) = 1 - sigma(x)`); redundant rows are merged.

| Method | Classic-7 W_ACC | Non-CASIA1 W_ACC | Classic-6 Macro FPR | Classic-6 Macro AUROC | Trad-6 W_ACC | CocoGlide ACC (FPR / FNR) | vs Official 81.77% | vs Paper 85.05% |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| RGB Solo (exact z_rgb > 0) | **82.64%** | 76.65% | 18.46% | 0.8645 | 85.59% | 73.63% (27.73% / 25.00%) | +0.87% | -2.41% |
| Phys Solo (MMFusion v1 z_phys > 0) | **79.77%** | 75.87% | 13.86% | 0.8799 | 83.48% | 68.46% (12.50% / 50.59%) | -2.00% | -5.28% |
| Raw Score Avg (0.5/0.5) | **85.42%** | 80.31% | 15.75% | 0.9097 | 88.25% | 76.76% (19.14% / 27.34%) | +3.65% | +0.37% |
| Aligned Score Avg (0.5/0.5, eq. Max-Conf/Logit 0.5) | **85.99%** | 81.26% | 14.29% | 0.9126 | 88.92% | 77.05% (17.38% / 28.52%) | +4.22% | +0.94% |
| Aligned Logit Sum (w_rgb=0.3, w_phys=0.7) | **85.03%** | 80.56% | 12.15% | 0.9127 | 88.73% | 73.73% (15.23% / 37.30%) | +3.26% | -0.02% |
| Aligned Logit Sum (w_rgb=0.7, w_phys=0.3) | **84.74%** | 79.33% | 16.74% | 0.8991 | 87.48% | 76.37% (22.66% / 24.61%) | +2.97% | -0.31% |
| **Post-hoc Oracle Upper Bound** | **93.39%** | 91.27% | - | - | 94.75% | 89.26% | +11.62% | **+8.34%** |

## 3. Diffusion vs Traditional PS Divergence Slice

> Strictly excludes `file_ext / is_jpeg`, native resolution, and `dataset_name` from Arbiter-facing features (`Columbia` and `SID-Set` have 180-degree opposite extension-label bindings).

| Slice | N | med z_rgb | med z_phys | med |dp_tilde| | med m_max | med peak/noise | ValidBox% | NonFullBox (N) | med in_box | med out_box | **med (in-out)** |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Trad6_Q2_FP (AU: RGB wrong, Phys right) | 130 | 1.50 | -0.61 | 0.137 | 0.930 | 324.6 | 96.92% | 121 (93.08%) | 0.033 | 0.016 | **0.008** |
| CocoGlide_Q3_FN (TP: RGB right, Phys misses Diffusion) | 170 | 2.12 | -0.72 | 0.199 | 0.773 | 326.4 | 100.00% | 165 (97.06%) | 0.044 | 0.007 | **0.023** |
| Trad6_Q3_FN (TP: RGB right, Phys misses PS) | 202 | 2.50 | -0.45 | 0.196 | 0.984 | 500.0 | 99.50% | 191 (94.55%) | 0.134 | 0.015 | **0.081** |
| CocoGlide_Q2_FP (AU: RGB wrong, Phys right) | 121 | 1.25 | -1.03 | 0.179 | 0.568 | 425.7 | 98.35% | 116 (95.87%) | 0.017 | 0.003 | **0.008** |
| Trad6_Q2_FN (TP: RGB misses, Phys right) | 156 | -1.88 | 2.35 | 0.321 | 1.000 | 500.0 | 0.00% | 0 (0.00%) | - | - | **-** |
| CocoGlide_Q2_FN (TP: RGB misses, Phys right) | 39 | -1.50 | 1.93 | 0.263 | 0.999 | 500.0 | 0.00% | 0 (0.00%) | - | - | **-** |
| Trad6_Q3_FP (AU: RGB right, Phys wrong) | 150 | -3.88 | 0.49 | 0.261 | 0.999 | 500.0 | 0.00% | 0 (0.00%) | - | - | **-** |
| CocoGlide_Q3_FP (AU: RGB right, Phys wrong) | 43 | -2.50 | 0.74 | 0.233 | 0.998 | 500.0 | 0.00% | 0 (0.00%) | - | - | **-** |

## 4. Endogenous Feature Disagreement Analysis (All Classic-7 Q2 vs Q3, Leakage-Free Features Only)

### By Aligned Confidence Gap |p_rgb_tilde - p_phys_tilde|
| Bucket | Disagreements (N) | Q2-FP | Q2-FN | Q3-FP | Q3-FN | Phys Win Rate (Q2/(Q2+Q3)) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| < 0.25 | 646 | 209 | 72 | 97 | 268 | **43.50%** |
| 0.25 - 0.50 | 352 | 42 | 113 | 93 | 104 | **44.03%** |
| >= 0.50 | 13 | 0 | 10 | 3 | 0 | **76.92%** |

### By Physical Heatmap m_max
| Bucket | Disagreements (N) | Q2-FP | Q2-FN | Q3-FP | Q3-FN | Phys Win Rate (Q2/(Q2+Q3)) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| flat (< 0.25) | 90 | 46 | 0 | 0 | 44 | **51.11%** |
| mid (0.25 - 0.75) | 129 | 63 | 0 | 0 | 66 | **48.84%** |
| strong (>= 0.75) | 792 | 142 | 195 | 193 | 262 | **42.55%** |

### By Physical Peak-to-Noise Ratio
| Bucket | Disagreements (N) | Q2-FP | Q2-FN | Q3-FP | Q3-FN | Phys Win Rate (Q2/(Q2+Q3)) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| < 5 | 54 | 4 | 14 | 30 | 6 | **33.33%** |
| 5 - 20 | 77 | 27 | 8 | 13 | 29 | **45.45%** |
| >= 20 | 880 | 220 | 173 | 150 | 337 | **44.66%** |

### By Spatial Box Contrast (in_box_mean - out_box_mean, valid non-fullframe boxes only)
| Bucket | Disagreements (N) | Q2-FP | Q2-FN | Q3-FP | Q3-FN | Phys Win Rate (Q2/(Q2+Q3)) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| <= 0.00 (no phys inside box) | 173 | 85 | 0 | 0 | 88 | **49.13%** |
| 0.00 - 0.15 (weak) | 255 | 104 | 0 | 0 | 151 | **40.78%** |
| >= 0.15 (strong overlap) | 165 | 48 | 0 | 0 | 117 | **29.09%** |

## 5. Residual Error Battlefield after Aligned 0.5/0.5 (N=307 solvable errors -> +7.40% to Oracle)

| Slice | Total Disagreements | Solved by Aligned 0.5/0.5 | **Residual Errors (Arbiter Target)** | Share of Residual | flat (<0.25) | mid (0.25-0.75) | **strong (>=0.75)** |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Trad6_Q2_FP | 130 | 45 (34.62%) | **85** | 27.69% | 0 | 13 | **72** |
| CocoGlide_Q2_FP | 121 | 66 (54.55%) | **55** | 17.92% | 6 | 20 | **29** |
| Trad6_Q2_FN | 156 | 101 (64.74%) | **55** | 17.92% | 0 | 0 | **55** |
| CocoGlide_Q3_FN | 170 | 126 (74.12%) | **44** | 14.33% | 19 | 14 | **11** |
| Trad6_Q3_FN | 202 | 180 (89.11%) | **22** | 7.17% | 1 | 5 | **16** |
| Trad6_Q3_FP | 150 | 130 (86.67%) | **20** | 6.51% | 0 | 0 | **20** |
| CocoGlide_Q2_FN | 39 | 26 (66.67%) | **13** | 4.23% | 0 | 0 | **13** |
| CocoGlide_Q3_FP | 43 | 30 (69.77%) | **13** | 4.23% | 0 | 0 | **13** |
| **Total (All Disagreements)** | 1011 | 704 (69.63%) | **307** | 100.00% | 26 | 52 | **229** |

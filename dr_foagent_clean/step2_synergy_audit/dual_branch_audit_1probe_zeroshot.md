# Dual-Branch Synergy Audit [1probe_zeroshot]

## 0. Logit Distribution & Overconfidence Diagnostics (Classic-7, n=4,148, zero label use)
- `z_rgb`: mean=4.964, **std=9.030**, median(|z|)=8.000, p90(|z|)=16.625, extreme(`p<0.01 or p>0.99`)=71.75%
- `z_phys`: mean=1.145, **std=2.839**, median(|z|)=1.180, p90(|z|)=5.935, extreme(`p<0.01 or p>0.99`)=16.01%
- Scale ratio `std(z_rgb) / std(z_phys)` = **3.18x**

## 1. Quadrant Breakdown (Default Threshold z>0) & Post-hoc Oracle vs Paper Table 1 (85.05%)

| Dataset | N | RGB ACC | Phys ACC | Q1 (Both OK) | Q2-FP (Phys saves AU) | Q2-FN (Phys catches TP) | Q3-FP (RGB saves AU) | Q3-FN (RGB catches TP) | Q4 (FP/FN) | Oracle ACC | vs Paper |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| casia1 | 1720 | 88.08% | 85.29% | 1314 | 137 | 16 | 72 | 129 | 52 (22/30) | **96.98%** | +5.18% |
| coverage | 200 | 57.00% | 77.50% | 87 | 67 | 1 | 3 | 24 | 18 (15/3) | **91.00%** | +13.00% |
| cocoglide | 1024 | 67.77% | 68.46% | 446 | 239 | 16 | 27 | 221 | 75 (37/38) | **92.68%** | +14.26% |
| columbia | 363 | 82.92% | 92.29% | 287 | 48 | 0 | 13 | 1 | 14 (14/0) | **96.14%** | +6.61% |
| dso | 200 | 79.50% | 88.50% | 141 | 12 | 24 | 14 | 4 | 5 (4/1) | **97.50%** | +12.00% |
| korus | 440 | 65.23% | 71.59% | 227 | 57 | 31 | 10 | 50 | 65 (8/57) | **85.23%** | +16.14% |
| in_the_wild | 201 | 95.52% | 79.10% | 154 | 0 | 5 | 0 | 38 | 4 (0/4) | **98.01%** | +3.48% |
| **Classic-7 Total** | 4148 | 78.64% | 79.77% | 2656 | 560 | 93 | 139 | 467 | 233 (100/133) | **94.38%** | **+9.33%** |
| **Non-CASIA1 (6-bench)** | 2428 | 71.95% | 75.86% | 1342 | 423 | 77 | 67 | 338 | 181 (78/103) | **92.55%** | **+12.28%** |
| **Traditional-6 (excl. CocoGlide)** | 3124 | 82.20% | 83.48% | 2210 | 321 | 77 | 112 | 246 | 158 (63/95) | **94.94%** | - |
| **Diffusion-1 (CocoGlide)** | 1024 | 67.77% | 68.46% | 446 | 239 | 16 | 27 | 221 | 75 (37/38) | **92.68%** | **+14.26%** |

> Note: `in_the_wild` has 0 authentic images (`n_tp=201`) and is excluded from `Classic-6 Macro FPR`. Recall: RGB=95.52%, Phys=79.10%.

## 2. Zero-Label Rule Fusion Baselines (Raw vs Logit Scale-Aligned)

| Method | Classic-7 W_ACC | Non-CASIA1 W_ACC | Classic-6 Macro FPR | Classic-6 Macro AUROC | Trad-6 W_ACC | CocoGlide ACC (FPR / FNR) | vs Official 81.77% | vs Paper 85.05% |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| RGB Solo (exact z_rgb > 0) | **78.64%** | 71.95% | 39.20% | 0.8599 | 82.20% | 67.77% (53.91% / 10.55%) | -3.13% | -6.41% |
| Phys Solo (MMFusion v1 z_phys > 0) | **79.77%** | 75.87% | 13.86% | 0.8799 | 83.48% | 68.46% (12.50% / 50.59%) | -2.00% | -5.28% |
| Raw Score Avg (0.5/0.5) | **80.42%** | 73.93% | 36.71% | 0.8968 | 83.99% | 69.53% (50.39% / 10.55%) | -1.35% | -4.63% |
| Raw Max-Confidence | **80.42%** | 73.93% | 36.71% | 0.8659 | 83.99% | 69.53% (50.39% / 10.55%) | -1.35% | -4.63% |
| Aligned Score Avg (std-norm prob 0.5/0.5) | **83.08%** | 77.63% | 30.37% | 0.9065 | 86.33% | 73.14% (39.26% / 14.45%) | +1.31% | -1.97% |
| Aligned Max-Confidence (std-norm) | **83.08%** | 77.63% | 30.37% | 0.8908 | 86.33% | 73.14% (39.26% / 14.45%) | +1.31% | -1.97% |
| Aligned Prob Sum (w_rgb=0.3, w_phys=0.7) | **84.35%** | 79.45% | 23.99% | 0.9104 | 87.61% | 74.41% (27.15% / 24.02%) | +2.58% | -0.70% |
| Aligned Logit Sum (w_rgb=0.3, w_phys=0.7) | **84.52%** | 79.53% | 24.45% | 0.9107 | 87.68% | 74.90% (27.93% / 22.27%) | +2.75% | -0.53% |
| Aligned Prob Sum (w_rgb=0.5, w_phys=0.5) | **83.08%** | 77.63% | 30.37% | 0.9065 | 86.33% | 73.14% (39.26% / 14.45%) | +1.31% | -1.97% |
| Aligned Logit Sum (w_rgb=0.5, w_phys=0.5) | **83.08%** | 77.63% | 30.37% | 0.9059 | 86.33% | 73.14% (39.26% / 14.45%) | +1.31% | -1.97% |
| Aligned Prob Sum (w_rgb=0.7, w_phys=0.3) | **80.91%** | 74.67% | 35.78% | 0.8915 | 84.35% | 70.41% (48.44% / 10.74%) | -0.86% | -4.14% |
| Aligned Logit Sum (w_rgb=0.7, w_phys=0.3) | **81.00%** | 74.83% | 35.59% | 0.8909 | 84.38% | 70.70% (47.85% / 10.74%) | -0.77% | -4.05% |
| **Post-hoc Oracle Upper Bound** | **94.38%** | 92.55% | - | - | 94.94% | 92.68% | +12.61% | **+9.33%** |

## 3. CocoGlide (Native Diffusion) vs Traditional PS Divergence Slice

Core Arbiter design test: compare **`Trad-6 Q2-FP`** (authentic image falsely flagged by RGB, flat physical map) side-by-side against **`CocoGlide Q3-FN`** (Diffusion forgery caught by RGB, flat physical map).

| Slice | N | JPEG% | >=1MP% | med z_rgb | med z_phys | med |dp_tilde| | med m_max | med peak/noise | ValidBox% | NonFullBox (N) | med in_box | med out_box | **med (in-out)** |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Trad6_Q2_FP (AU: RGB wrong, Phys right) | 321 | 42.68% | 21.50% | 3.75 | -0.68 | 0.178 | 0.925 | 323.5 | 74.77% | 215 (66.98%) | 0.017 | 0.011 | **0.004** |
| CocoGlide_Q3_FN (TP: RGB right, Phys misses Diffusion) | 221 | 0.00% | 0.00% | 8.50 | -0.75 | 0.300 | 0.713 | 433.8 | 90.50% | 194 (87.78%) | 0.036 | 0.006 | **0.018** |
| Trad6_Q3_FN (TP: RGB right, Phys misses PS) | 246 | 68.29% | 36.99% | 9.94 | -0.46 | 0.292 | 0.981 | 500.0 | 78.05% | 181 (73.58%) | 0.132 | 0.011 | **0.068** |
| CocoGlide_Q2_FP (AU: RGB wrong, Phys right) | 239 | 0.00% | 0.00% | 4.88 | -1.10 | 0.233 | 0.503 | 354.4 | 89.12% | 209 (87.45%) | 0.012 | 0.004 | **0.003** |
| Trad6_Q2_FN (TP: RGB misses, Phys right) | 77 | 27.27% | 77.92% | -3.62 | 2.36 | 0.295 | 1.000 | 500.0 | 5.19% | 3 (3.90%) | 0.904 | 0.099 | **0.539** |
| CocoGlide_Q2_FN (TP: RGB misses, Phys right) | 16 | 0.00% | 0.00% | -2.81 | 1.28 | 0.230 | 1.000 | 500.0 | 12.50% | 2 (12.50%) | 0.440 | 0.130 | **0.310** |
| Trad6_Q3_FP (AU: RGB right, Phys wrong) | 112 | 64.29% | 21.43% | -6.31 | 0.47 | 0.217 | 0.998 | 500.0 | 2.68% | 2 (1.79%) | 0.532 | 0.054 | **0.478** |
| CocoGlide_Q3_FP (AU: RGB right, Phys wrong) | 27 | 0.00% | 0.00% | -3.88 | 0.87 | 0.171 | 0.997 | 500.0 | 7.41% | 2 (7.41%) | 0.080 | 0.022 | **0.058** |

## 4. Endogenous Feature Disagreement Analysis (All Classic-7 Q2 vs Q3, No Dataset Name)

### By File Format (JPEG vs Lossless)
| Bucket | Disagreements (N) | Q2-FP | Q2-FN | Q3-FP | Q3-FN | Phys Win Rate (Q2/(Q2+Q3)) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| JPEG (.jpg/.jpeg) | 398 | 137 | 21 | 72 | 168 | **39.70%** |
| Lossless (.png/.tif/.bmp) | 861 | 423 | 72 | 67 | 299 | **57.49%** |

### By Native Resolution (Pixel Area)
| Bucket | Disagreements (N) | Q2-FP | Q2-FN | Q3-FP | Q3-FN | Phys Win Rate (Q2/(Q2+Q3)) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| < 0.3 MP | 952 | 443 | 33 | 102 | 374 | **50.00%** |
| 0.3 - 1.0 MP | 63 | 48 | 0 | 13 | 2 | **76.19%** |
| >= 1.0 MP | 244 | 69 | 60 | 24 | 91 | **52.87%** |

### By Aligned Confidence Gap |p_rgb_tilde - p_phys_tilde|
| Bucket | Disagreements (N) | Q2-FP | Q2-FN | Q3-FP | Q3-FN | Phys Win Rate (Q2/(Q2+Q3)) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| < 0.25 | 673 | 373 | 37 | 93 | 170 | **60.92%** |
| 0.25 - 0.50 | 579 | 185 | 52 | 45 | 297 | **40.93%** |
| >= 0.50 | 7 | 2 | 4 | 1 | 0 | **85.71%** |

### By Physical Heatmap m_max
| Bucket | Disagreements (N) | Q2-FP | Q2-FN | Q3-FP | Q3-FN | Phys Win Rate (Q2/(Q2+Q3)) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| flat (< 0.25) | 177 | 113 | 0 | 0 | 64 | **63.84%** |
| mid (0.25 - 0.75) | 230 | 142 | 0 | 0 | 88 | **61.74%** |
| strong (>= 0.75) | 852 | 305 | 93 | 139 | 315 | **46.71%** |

### By Physical Peak-to-Noise Ratio
| Bucket | Disagreements (N) | Q2-FP | Q2-FN | Q3-FP | Q3-FN | Phys Win Rate (Q2/(Q2+Q3)) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| < 5 | 48 | 10 | 5 | 25 | 8 | **31.25%** |
| 5 - 20 | 105 | 54 | 4 | 10 | 37 | **55.24%** |
| >= 20 | 1106 | 496 | 84 | 104 | 422 | **52.44%** |

### By Spatial Box Contrast (in_box_mean - out_box_mean, valid non-fullframe boxes only)
| Bucket | Disagreements (N) | Q2-FP | Q2-FN | Q3-FP | Q3-FN | Phys Win Rate (Q2/(Q2+Q3)) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| <= 0.00 (no phys inside box) | 252 | 166 | 0 | 1 | 85 | **65.87%** |
| 0.00 - 0.15 (weak) | 367 | 193 | 0 | 0 | 174 | **52.59%** |
| >= 0.15 (strong overlap) | 189 | 65 | 5 | 3 | 116 | **37.04%** |

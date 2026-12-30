# Dual-Branch Synergy Audit [step2_lora_step50]

## 0. Logit Distribution & Overconfidence Diagnostics (Classic-7, n=4,148, zero label use)
- `z_rgb`: mean=0.405, **std=5.191**, median(|z|)=4.625, p90(|z|)=7.875, extreme(`p<0.01 or p>0.99`)=50.82%
- `z_phys`: mean=1.145, **std=2.839**, median(|z|)=1.180, p90(|z|)=5.935, extreme(`p<0.01 or p>0.99`)=16.01%
- Scale ratio `std(z_rgb) / std(z_phys)` = **1.83x**

## 1. Quadrant Breakdown (Default Threshold z>0) & Post-hoc Oracle vs Paper Table 1 (85.05%)

| Dataset | N | RGB ACC | Phys ACC | Q1 (Both OK) | Q2-FP (Phys saves AU) | Q2-FN (Phys catches TP) | Q3-FP (RGB saves AU) | Q3-FN (RGB catches TP) | Q4 (FP/FN) | Oracle ACC | vs Paper |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| casia1 | 1720 | 90.52% | 85.29% | 1369 | 38 | 60 | 89 | 99 | 65 (5/60) | **96.22%** | +4.42% |
| coverage | 200 | 72.50% | 77.50% | 117 | 29 | 9 | 7 | 21 | 17 (11/6) | **91.50%** | +13.50% |
| cocoglide | 1024 | 73.83% | 68.46% | 539 | 120 | 42 | 43 | 174 | 106 (21/85) | **89.65%** | +11.23% |
| columbia | 363 | 91.46% | 92.29% | 311 | 24 | 0 | 20 | 1 | 7 (7/0) | **98.07%** | +8.54% |
| dso | 200 | 79.00% | 88.50% | 137 | 3 | 37 | 17 | 4 | 2 (1/1) | **99.00%** | +13.50% |
| korus | 440 | 66.36% | 71.59% | 237 | 32 | 46 | 17 | 38 | 70 (1/69) | **84.09%** | +15.00% |
| in_the_wild | 201 | 91.54% | 79.10% | 149 | 0 | 10 | 0 | 35 | 7 (0/7) | **96.52%** | +1.99% |
| **Classic-7 Total** | 4148 | 82.55% | 79.77% | 2859 | 246 | 204 | 193 | 372 | 274 (46/228) | **93.39%** | **+8.34%** |
| **Non-CASIA1 (6-bench)** | 2428 | 76.89% | 75.86% | 1490 | 208 | 144 | 104 | 273 | 209 (41/168) | **91.39%** | **+11.12%** |
| **Traditional-6 (excl. CocoGlide)** | 3124 | 85.40% | 83.48% | 2320 | 126 | 162 | 150 | 198 | 168 (25/143) | **94.62%** | - |
| **Diffusion-1 (CocoGlide)** | 1024 | 73.83% | 68.46% | 539 | 120 | 42 | 43 | 174 | 106 (21/85) | **89.65%** | **+11.23%** |

> Note: `in_the_wild` has 0 authentic images (`n_tp=201`) and is excluded from `Classic-6 Macro FPR`. Recall: RGB=91.54%, Phys=79.10%.

## 2. Zero-Label Rule Fusion Baselines (Raw vs Logit Scale-Aligned)

| Method | Classic-7 W_ACC | Non-CASIA1 W_ACC | Classic-6 Macro FPR | Classic-6 Macro AUROC | Trad-6 W_ACC | CocoGlide ACC (FPR / FNR) | vs Official 81.77% | vs Paper 85.05% |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| RGB Solo (exact z_rgb > 0) | **82.54%** | 76.89% | 18.14% | 0.8617 | 85.40% | 73.83% (27.54% / 24.80%) | +0.77% | -2.51% |
| Phys Solo (MMFusion v1 z_phys > 0) | **79.77%** | 75.87% | 13.86% | 0.8799 | 83.48% | 68.46% (12.50% / 50.59%) | -2.00% | -5.28% |
| Raw Score Avg (0.5/0.5) | **85.17%** | 79.90% | 15.49% | 0.9067 | 87.93% | 76.76% (20.12% / 26.37%) | +3.40% | +0.12% |
| Raw Max-Confidence | **85.17%** | 79.90% | 15.49% | 0.8751 | 87.93% | 76.76% (20.12% / 26.37%) | +3.40% | +0.12% |
| Aligned Score Avg (std-norm prob 0.5/0.5) | **85.85%** | 81.01% | 13.96% | 0.9097 | 88.83% | 76.76% (17.97% / 28.52%) | +4.08% | +0.80% |
| Aligned Max-Confidence (std-norm) | **85.85%** | 81.01% | 13.96% | 0.8890 | 88.83% | 76.76% (17.97% / 28.52%) | +4.08% | +0.80% |
| Aligned Prob Sum (w_rgb=0.3, w_phys=0.7) | **84.88%** | 80.60% | 11.86% | 0.9114 | 88.64% | 73.44% (16.21% / 36.91%) | +3.11% | -0.17% |
| Aligned Logit Sum (w_rgb=0.3, w_phys=0.7) | **85.00%** | 80.68% | 11.88% | 0.9114 | 88.79% | 73.44% (16.41% / 36.72%) | +3.23% | -0.05% |
| Aligned Prob Sum (w_rgb=0.5, w_phys=0.5) | **85.85%** | 81.01% | 13.96% | 0.9097 | 88.83% | 76.76% (17.97% / 28.52%) | +4.08% | +0.80% |
| Aligned Logit Sum (w_rgb=0.5, w_phys=0.5) | **85.85%** | 81.01% | 13.96% | 0.9093 | 88.83% | 76.76% (17.97% / 28.52%) | +4.08% | +0.80% |
| Aligned Prob Sum (w_rgb=0.7, w_phys=0.3) | **84.62%** | 79.36% | 15.97% | 0.8957 | 87.26% | 76.56% (21.68% / 25.20%) | +2.85% | -0.43% |
| Aligned Logit Sum (w_rgb=0.7, w_phys=0.3) | **84.81%** | 79.57% | 15.87% | 0.8953 | 87.48% | 76.66% (21.68% / 25.00%) | +3.04% | -0.24% |
| **Post-hoc Oracle Upper Bound** | **93.39%** | 91.39% | - | - | 94.62% | 89.65% | +11.62% | **+8.34%** |

## 3. CocoGlide (Native Diffusion) vs Traditional PS Divergence Slice

Core Arbiter design test: compare **`Trad-6 Q2-FP`** (authentic image falsely flagged by RGB, flat physical map) side-by-side against **`CocoGlide Q3-FN`** (Diffusion forgery caught by RGB, flat physical map).

| Slice | N | JPEG% | >=1MP% | med z_rgb | med z_phys | med |dp_tilde| | med m_max | med peak/noise | ValidBox% | NonFullBox (N) | med in_box | med out_box | **med (in-out)** |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Trad6_Q2_FP (AU: RGB wrong, Phys right) | 126 | 30.16% | 27.78% | 1.81 | -0.61 | 0.144 | 0.928 | 256.3 | 98.41% | 121 (96.03%) | 0.045 | 0.017 | **0.014** |
| CocoGlide_Q3_FN (TP: RGB right, Phys misses Diffusion) | 174 | 0.00% | 0.00% | 2.62 | -0.72 | 0.195 | 0.794 | 379.0 | 99.43% | 169 (97.13%) | 0.044 | 0.007 | **0.022** |
| Trad6_Q3_FN (TP: RGB right, Phys misses PS) | 198 | 68.18% | 38.38% | 3.00 | -0.45 | 0.190 | 0.984 | 500.0 | 100.00% | 191 (96.46%) | 0.149 | 0.015 | **0.113** |
| CocoGlide_Q2_FP (AU: RGB wrong, Phys right) | 120 | 0.00% | 0.00% | 1.69 | -1.05 | 0.184 | 0.574 | 411.9 | 95.83% | 115 (95.83%) | 0.017 | 0.004 | **0.010** |
| Trad6_Q2_FN (TP: RGB misses, Phys right) | 162 | 43.21% | 56.79% | -2.62 | 2.25 | 0.331 | 1.000 | 500.0 | 0.62% | 1 (0.62%) | 0.000 | 0.001 | **-0.001** |
| CocoGlide_Q2_FN (TP: RGB misses, Phys right) | 42 | 0.00% | 0.00% | -2.06 | 1.62 | 0.255 | 0.999 | 338.9 | 4.76% | 2 (4.76%) | 0.470 | 0.429 | **0.041** |
| Trad6_Q3_FP (AU: RGB right, Phys wrong) | 150 | 59.33% | 22.67% | -5.19 | 0.49 | 0.275 | 0.999 | 500.0 | 0.67% | 1 (0.67%) | 0.000 | 0.006 | **-0.006** |
| CocoGlide_Q3_FP (AU: RGB right, Phys wrong) | 43 | 0.00% | 0.00% | -3.50 | 0.68 | 0.237 | 0.998 | 500.0 | 2.33% | 1 (2.33%) | 0.000 | 0.019 | **-0.019** |

## 4. Endogenous Feature Disagreement Analysis (All Classic-7 Q2 vs Q3, No Dataset Name)

### By File Format (JPEG vs Lossless)
| Bucket | Disagreements (N) | Q2-FP | Q2-FN | Q3-FP | Q3-FN | Phys Win Rate (Q2/(Q2+Q3)) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| JPEG (.jpg/.jpeg) | 332 | 38 | 70 | 89 | 135 | **32.53%** |
| Lossless (.png/.tif/.bmp) | 683 | 208 | 134 | 104 | 237 | **50.07%** |

### By Native Resolution (Pixel Area)
| Bucket | Disagreements (N) | Q2-FP | Q2-FN | Q3-FP | Q3-FN | Phys Win Rate (Q2/(Q2+Q3)) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| < 0.3 MP | 730 | 187 | 111 | 138 | 294 | **40.82%** |
| 0.3 - 1.0 MP | 48 | 24 | 1 | 21 | 2 | **52.08%** |
| >= 1.0 MP | 237 | 35 | 92 | 34 | 76 | **53.59%** |

### By Aligned Confidence Gap |p_rgb_tilde - p_phys_tilde|
| Bucket | Disagreements (N) | Q2-FP | Q2-FN | Q3-FP | Q3-FN | Phys Win Rate (Q2/(Q2+Q3)) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| < 0.25 | 628 | 201 | 74 | 87 | 266 | **43.79%** |
| 0.25 - 0.50 | 369 | 45 | 115 | 103 | 106 | **43.36%** |
| >= 0.50 | 18 | 0 | 15 | 3 | 0 | **83.33%** |

### By Physical Heatmap m_max
| Bucket | Disagreements (N) | Q2-FP | Q2-FN | Q3-FP | Q3-FN | Phys Win Rate (Q2/(Q2+Q3)) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| flat (< 0.25) | 91 | 47 | 0 | 0 | 44 | **51.65%** |
| mid (0.25 - 0.75) | 124 | 60 | 0 | 0 | 64 | **48.39%** |
| strong (>= 0.75) | 800 | 139 | 204 | 193 | 264 | **42.88%** |

### By Physical Peak-to-Noise Ratio
| Bucket | Disagreements (N) | Q2-FP | Q2-FN | Q3-FP | Q3-FN | Phys Win Rate (Q2/(Q2+Q3)) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| < 5 | 55 | 4 | 16 | 29 | 6 | **36.36%** |
| 5 - 20 | 79 | 26 | 11 | 13 | 29 | **46.84%** |
| >= 20 | 881 | 216 | 177 | 151 | 337 | **44.61%** |

### By Spatial Box Contrast (in_box_mean - out_box_mean, valid non-fullframe boxes only)
| Bucket | Disagreements (N) | Q2-FP | Q2-FN | Q3-FP | Q3-FN | Phys Win Rate (Q2/(Q2+Q3)) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| <= 0.00 (no phys inside box) | 171 | 81 | 2 | 2 | 86 | **48.54%** |
| 0.00 - 0.15 (weak) | 258 | 108 | 0 | 0 | 150 | **41.86%** |
| >= 0.15 (strong overlap) | 172 | 47 | 1 | 0 | 124 | **27.91%** |

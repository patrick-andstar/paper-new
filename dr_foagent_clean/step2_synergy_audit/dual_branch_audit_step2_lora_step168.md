# Dual-Branch Synergy Audit [step2_lora_step168]

## 0. Logit Distribution & Overconfidence Diagnostics (Classic-7, n=4,148, zero label use)
- `z_rgb`: mean=0.882, **std=3.974**, median(|z|)=3.125, p90(|z|)=6.750, extreme(`p<0.01 or p>0.99`)=28.83%
- `z_phys`: mean=1.145, **std=2.839**, median(|z|)=1.180, p90(|z|)=5.935, extreme(`p<0.01 or p>0.99`)=16.01%
- Scale ratio `std(z_rgb) / std(z_phys)` = **1.40x**

## 1. Quadrant Breakdown (Default Threshold z>0) & Post-hoc Oracle vs Paper Table 1 (85.05%)

| Dataset | N | RGB ACC | Phys ACC | Q1 (Both OK) | Q2-FP (Phys saves AU) | Q2-FN (Phys catches TP) | Q3-FP (RGB saves AU) | Q3-FN (RGB catches TP) | Q4 (FP/FN) | Oracle ACC | vs Paper |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| casia1 | 1720 | 90.87% | 85.29% | 1372 | 45 | 50 | 89 | 102 | 62 (5/57) | **96.40%** | +4.60% |
| coverage | 200 | 68.50% | 77.50% | 109 | 38 | 8 | 7 | 21 | 17 (11/6) | **91.50%** | +13.50% |
| cocoglide | 1024 | 72.85% | 68.46% | 520 | 147 | 34 | 40 | 186 | 97 (24/73) | **90.53%** | +12.11% |
| columbia | 363 | 90.91% | 92.29% | 309 | 26 | 0 | 20 | 1 | 7 (7/0) | **98.07%** | +8.54% |
| dso | 200 | 79.00% | 88.50% | 137 | 5 | 35 | 17 | 4 | 2 (1/1) | **99.00%** | +13.50% |
| korus | 440 | 65.45% | 71.59% | 231 | 40 | 44 | 16 | 41 | 68 (2/66) | **84.55%** | +15.46% |
| in_the_wild | 201 | 91.54% | 79.10% | 149 | 0 | 10 | 0 | 35 | 7 (0/7) | **96.52%** | +1.99% |
| **Classic-7 Total** | 4148 | 82.11% | 79.77% | 2827 | 301 | 181 | 189 | 390 | 260 (50/210) | **93.73%** | **+8.68%** |
| **Non-CASIA1 (6-bench)** | 2428 | 75.91% | 75.86% | 1455 | 256 | 131 | 100 | 288 | 198 (45/153) | **91.85%** | **+11.58%** |
| **Traditional-6 (excl. CocoGlide)** | 3124 | 85.15% | 83.48% | 2307 | 154 | 147 | 149 | 204 | 163 (26/137) | **94.78%** | - |
| **Diffusion-1 (CocoGlide)** | 1024 | 72.85% | 68.46% | 520 | 147 | 34 | 40 | 186 | 97 (24/73) | **90.53%** | **+12.11%** |

> Note: `in_the_wild` has 0 authentic images (`n_tp=201`) and is excluded from `Classic-6 Macro FPR`. Recall: RGB=91.54%, Phys=79.10%.

## 2. Zero-Label Rule Fusion Baselines (Raw vs Logit Scale-Aligned)

| Method | Classic-7 W_ACC | Non-CASIA1 W_ACC | Classic-6 Macro FPR | Classic-6 Macro AUROC | Trad-6 W_ACC | CocoGlide ACC (FPR / FNR) | vs Official 81.77% | vs Paper 85.05% |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| RGB Solo (exact z_rgb > 0) | **82.11%** | 75.90% | 21.96% | 0.8606 | 85.15% | 72.85% (33.40% / 20.90%) | +0.34% | -2.94% |
| Phys Solo (MMFusion v1 z_phys > 0) | **79.77%** | 75.87% | 13.86% | 0.8799 | 83.48% | 68.46% (12.50% / 50.59%) | -2.00% | -5.28% |
| Raw Score Avg (0.5/0.5) | **85.46%** | 80.52% | 17.70% | 0.9073 | 88.19% | 77.15% (23.05% / 22.66%) | +3.69% | +0.41% |
| Raw Max-Confidence | **85.46%** | 80.52% | 17.70% | 0.8851 | 88.19% | 77.15% (23.05% / 22.66%) | +3.69% | +0.41% |
| Aligned Score Avg (std-norm prob 0.5/0.5) | **86.07%** | 81.22% | 16.74% | 0.9101 | 89.15% | 76.66% (22.27% / 24.41%) | +4.30% | +1.02% |
| Aligned Max-Confidence (std-norm) | **86.07%** | 81.22% | 16.74% | 0.8958 | 89.15% | 76.66% (22.27% / 24.41%) | +4.30% | +1.02% |
| Aligned Prob Sum (w_rgb=0.3, w_phys=0.7) | **84.76%** | 80.39% | 14.27% | 0.9110 | 88.38% | 73.73% (16.80% / 35.74%) | +2.99% | -0.29% |
| Aligned Logit Sum (w_rgb=0.3, w_phys=0.7) | **84.74%** | 80.27% | 14.71% | 0.9112 | 88.32% | 73.83% (17.58% / 34.77%) | +2.97% | -0.31% |
| Aligned Prob Sum (w_rgb=0.5, w_phys=0.5) | **86.07%** | 81.22% | 16.74% | 0.9101 | 89.15% | 76.66% (22.27% / 24.41%) | +4.30% | +1.02% |
| Aligned Logit Sum (w_rgb=0.5, w_phys=0.5) | **86.07%** | 81.22% | 16.74% | 0.9102 | 89.15% | 76.66% (22.27% / 24.41%) | +4.30% | +1.02% |
| Aligned Prob Sum (w_rgb=0.7, w_phys=0.3) | **84.43%** | 78.54% | 18.99% | 0.8965 | 87.48% | 75.10% (27.34% / 22.46%) | +2.66% | -0.62% |
| Aligned Logit Sum (w_rgb=0.7, w_phys=0.3) | **84.47%** | 78.62% | 19.19% | 0.8964 | 87.55% | 75.10% (27.54% / 22.27%) | +2.70% | -0.58% |
| **Post-hoc Oracle Upper Bound** | **93.73%** | 91.85% | - | - | 94.78% | 90.53% | +11.96% | **+8.68%** |

## 3. CocoGlide (Native Diffusion) vs Traditional PS Divergence Slice

Core Arbiter design test: compare **`Trad-6 Q2-FP`** (authentic image falsely flagged by RGB, flat physical map) side-by-side against **`CocoGlide Q3-FN`** (Diffusion forgery caught by RGB, flat physical map).

| Slice | N | JPEG% | >=1MP% | med z_rgb | med z_phys | med |dp_tilde| | med m_max | med peak/noise | ValidBox% | NonFullBox (N) | med in_box | med out_box | **med (in-out)** |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Trad6_Q2_FP (AU: RGB wrong, Phys right) | 154 | 29.22% | 29.22% | 1.44 | -0.61 | 0.151 | 0.939 | 298.3 | 94.81% | 139 (90.26%) | 0.033 | 0.016 | **0.005** |
| CocoGlide_Q3_FN (TP: RGB right, Phys misses Diffusion) | 186 | 0.00% | 0.00% | 2.25 | -0.73 | 0.207 | 0.773 | 400.4 | 100.00% | 182 (97.85%) | 0.038 | 0.007 | **0.017** |
| Trad6_Q3_FN (TP: RGB right, Phys misses PS) | 204 | 67.65% | 38.73% | 2.69 | -0.45 | 0.206 | 0.984 | 500.0 | 100.00% | 197 (96.57%) | 0.147 | 0.015 | **0.091** |
| CocoGlide_Q2_FP (AU: RGB wrong, Phys right) | 147 | 0.00% | 0.00% | 1.25 | -1.07 | 0.191 | 0.534 | 441.8 | 97.96% | 142 (96.60%) | 0.013 | 0.003 | **0.005** |
| Trad6_Q2_FN (TP: RGB misses, Phys right) | 147 | 40.82% | 59.86% | -1.62 | 2.25 | 0.304 | 1.000 | 500.0 | 2.04% | 3 (2.04%) | 0.458 | 0.009 | **0.413** |
| CocoGlide_Q2_FN (TP: RGB misses, Phys right) | 34 | 0.00% | 0.00% | -1.44 | 1.35 | 0.235 | 0.999 | 427.4 | 0.00% | 0 (0.00%) | - | - | **-** |
| Trad6_Q3_FP (AU: RGB right, Phys wrong) | 149 | 59.73% | 22.15% | -3.38 | 0.49 | 0.240 | 0.999 | 500.0 | 0.00% | 0 (0.00%) | - | - | **-** |
| CocoGlide_Q3_FP (AU: RGB right, Phys wrong) | 40 | 0.00% | 0.00% | -2.06 | 0.80 | 0.216 | 0.998 | 500.0 | 2.50% | 1 (2.50%) | 0.247 | 0.001 | **0.246** |

## 4. Endogenous Feature Disagreement Analysis (All Classic-7 Q2 vs Q3, No Dataset Name)

### By File Format (JPEG vs Lossless)
| Bucket | Disagreements (N) | Q2-FP | Q2-FN | Q3-FP | Q3-FN | Phys Win Rate (Q2/(Q2+Q3)) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| JPEG (.jpg/.jpeg) | 332 | 45 | 60 | 89 | 138 | **31.63%** |
| Lossless (.png/.tif/.bmp) | 729 | 256 | 121 | 100 | 252 | **51.71%** |

### By Native Resolution (Pixel Area)
| Bucket | Disagreements (N) | Q2-FP | Q2-FN | Q3-FP | Q3-FN | Phys Win Rate (Q2/(Q2+Q3)) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| < 0.3 MP | 766 | 230 | 92 | 135 | 309 | **42.04%** |
| 0.3 - 1.0 MP | 50 | 26 | 1 | 21 | 2 | **54.00%** |
| >= 1.0 MP | 245 | 45 | 88 | 33 | 79 | **54.29%** |

### By Aligned Confidence Gap |p_rgb_tilde - p_phys_tilde|
| Bucket | Disagreements (N) | Q2-FP | Q2-FN | Q3-FP | Q3-FN | Phys Win Rate (Q2/(Q2+Q3)) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| < 0.25 | 688 | 247 | 71 | 109 | 261 | **46.22%** |
| 0.25 - 0.50 | 365 | 54 | 104 | 78 | 129 | **43.29%** |
| >= 0.50 | 8 | 0 | 6 | 2 | 0 | **75.00%** |

### By Physical Heatmap m_max
| Bucket | Disagreements (N) | Q2-FP | Q2-FN | Q3-FP | Q3-FN | Phys Win Rate (Q2/(Q2+Q3)) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| flat (< 0.25) | 110 | 61 | 0 | 0 | 49 | **55.45%** |
| mid (0.25 - 0.75) | 139 | 70 | 0 | 0 | 69 | **50.36%** |
| strong (>= 0.75) | 812 | 170 | 181 | 189 | 272 | **43.23%** |

### By Physical Peak-to-Noise Ratio
| Bucket | Disagreements (N) | Q2-FP | Q2-FN | Q3-FP | Q3-FN | Phys Win Rate (Q2/(Q2+Q3)) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| < 5 | 53 | 5 | 13 | 29 | 6 | **33.96%** |
| 5 - 20 | 83 | 32 | 7 | 13 | 31 | **46.99%** |
| >= 20 | 925 | 264 | 161 | 147 | 353 | **45.95%** |

### By Spatial Box Contrast (in_box_mean - out_box_mean, valid non-fullframe boxes only)
| Bucket | Disagreements (N) | Q2-FP | Q2-FN | Q3-FP | Q3-FN | Phys Win Rate (Q2/(Q2+Q3)) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| <= 0.00 (no phys inside box) | 210 | 112 | 0 | 0 | 98 | **53.33%** |
| 0.00 - 0.15 (weak) | 271 | 114 | 1 | 0 | 156 | **42.44%** |
| >= 0.15 (strong overlap) | 183 | 55 | 2 | 1 | 125 | **31.15%** |

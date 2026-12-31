# Agent-Arbiter Eval [probeA_qwen4b_purevis3_sid500] (`pure_visual_3view`, `832`, N=500, D=157)

- `z_arb` on D: mean=-9.525, std=5.560, raw ACC=42.04%, **AUROC=0.6943** (FPR=0.00%, FNR=91.92%)
- **Aligned-WRONG (n=47)**: AUROC=0.5473, raw ACC=21.28% | **Aligned-RIGHT (n=110)**: AUROC=0.7361, raw ACC=50.91%

| Method | Suite W_ACC | vs Aligned | Net Flips (W2R/R2W) | Non-CASIA1 W_ACC | C6 Macro FPR | C6 AUROC | Trad-6 W_ACC | CocoGlide ACC | DisACC |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Aligned_0.5_0.5 (Baseline) | **77.80%** | +0.00% | +0 (0/0) | - | - | - | - | - | 70.06% |
| Hard Override (raw z_arb > 0) | **69.00%** | -8.80% | -44 (10/54) | - | - | - | - | - | 42.04% |
| Hard Override (raw + guard |z_sum|<1.2) | **69.60%** | -8.20% | -41 (10/51) | - | - | - | - | - | 43.95% |
| Hard Override (mean-centered) | **74.80%** | -3.00% | -15 (25/40) | - | - | - | - | - | 60.51% |
| Hard Override (mean-centered + guard |z_sum|<1.2) | **75.00%** | -2.80% | -14 (24/38) | - | - | - | - | - | 61.15% |
| DirectRes (z_sum + 0.15*z_arb) | **70.60%** | -7.20% | -36 (10/46) | - | - | - | - | - | 47.13% |
| DirectRes (z_sum + 0.3*z_arb) | **70.20%** | -7.60% | -38 (10/48) | - | - | - | - | - | 45.86% |
| DirectRes (z_sum + 0.5*z_arb) | **69.80%** | -8.00% | -40 (10/50) | - | - | - | - | - | 44.59% |
| DirectRes (z_sum + 0.8*z_arb) | **69.60%** | -8.20% | -41 (10/51) | - | - | - | - | - | 43.95% |
| Residual (raw_b0, gamma=0.3) | **74.20%** | -3.60% | -18 (9/27) | - | - | - | - | - | 58.60% |
| Residual (raw_b0, gamma=0.5) | **72.40%** | -5.40% | -27 (9/36) | - | - | - | - | - | 52.87% |
| Residual (raw_b0, gamma=0.8) | **70.60%** | -7.20% | -36 (10/46) | - | - | - | - | - | 47.13% |
| Residual (raw_b0, gamma=1.0) | **70.60%** | -7.20% | -36 (10/46) | - | - | - | - | - | 47.13% |
| Residual (raw_b0, gamma=1.5) | **70.20%** | -7.60% | -38 (10/48) | - | - | - | - | - | 45.86% |
| Residual (centered_bmean, gamma=0.3) | **77.60%** | -0.20% | -1 (7/8) | - | - | - | - | - | 69.43% |
| Residual (centered_bmean, gamma=0.5) | **77.40%** | -0.40% | -2 (13/15) | - | - | - | - | - | 68.79% |
| Residual (centered_bmean, gamma=0.8) | **76.80%** | -1.00% | -5 (17/22) | - | - | - | - | - | 66.88% |
| Residual (centered_bmean, gamma=1.0) | **77.00%** | -0.80% | -4 (18/22) | - | - | - | - | - | 67.52% |
| Residual (centered_bmean, gamma=1.5) | **76.20%** | -1.60% | -8 (18/26) | - | - | - | - | - | 64.97% |

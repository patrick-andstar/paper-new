# Agent-Arbiter Eval [probeB1_grpo_local1_native_sid500] (`single_view_local_native`, `832`, N=500, D=157)

- `z_arb` on D: mean=+5.590, std=5.084, raw ACC=69.43%, **AUROC=0.6436** (FPR=70.69%, FNR=7.07%)
- **Aligned-WRONG (n=47)**: AUROC=0.1797, raw ACC=63.83% | **Aligned-RIGHT (n=110)**: AUROC=0.7917, raw ACC=71.82%

| Method | Suite W_ACC | vs Aligned | Net Flips (W2R/R2W) | Non-CASIA1 W_ACC | C6 Macro FPR | C6 AUROC | Trad-6 W_ACC | CocoGlide ACC | DisACC |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Aligned_0.5_0.5 (Baseline) | **77.80%** | +0.00% | +0 (0/0) | - | - | - | - | - | 70.06% |
| Hard Override (raw z_arb > 0) | **77.60%** | -0.20% | -1 (30/31) | - | - | - | - | - | 69.43% |
| Hard Override (raw + guard |z_sum|<1.2) | **79.20%** | +1.40% | +7 (29/22) | - | - | - | - | - | 74.52% |
| Hard Override (mean-centered) | **74.40%** | -3.40% | -17 (14/31) | - | - | - | - | - | 59.24% |
| Hard Override (mean-centered + guard |z_sum|<1.2) | **75.20%** | -2.60% | -13 (14/27) | - | - | - | - | - | 61.78% |
| DirectRes (z_sum + 0.15*z_arb) | **79.40%** | +1.60% | +8 (22/14) | - | - | - | - | - | 75.16% |
| DirectRes (z_sum + 0.3*z_arb) | **78.40%** | +0.60% | +3 (26/23) | - | - | - | - | - | 71.97% |
| DirectRes (z_sum + 0.5*z_arb) | **77.80%** | +0.00% | +0 (27/27) | - | - | - | - | - | 70.06% |
| DirectRes (z_sum + 0.8*z_arb) | **78.00%** | +0.20% | +1 (29/28) | - | - | - | - | - | 70.70% |
| Residual (raw_b0, gamma=0.3) | **79.60%** | +1.80% | +9 (14/5) | - | - | - | - | - | 75.80% |
| Residual (raw_b0, gamma=0.5) | **79.80%** | +2.00% | +10 (18/8) | - | - | - | - | - | 76.43% |
| Residual (raw_b0, gamma=0.8) | **79.40%** | +1.60% | +8 (22/14) | - | - | - | - | - | 75.16% |
| Residual (raw_b0, gamma=1.0) | **79.00%** | +1.20% | +6 (24/18) | - | - | - | - | - | 73.89% |
| Residual (raw_b0, gamma=1.5) | **78.40%** | +0.60% | +3 (26/23) | - | - | - | - | - | 71.97% |
| Residual (centered_bmean, gamma=0.3) | **77.60%** | -0.20% | -1 (5/6) | - | - | - | - | - | 69.43% |
| Residual (centered_bmean, gamma=0.5) | **77.20%** | -0.60% | -3 (8/11) | - | - | - | - | - | 68.15% |
| Residual (centered_bmean, gamma=0.8) | **76.60%** | -1.20% | -6 (9/15) | - | - | - | - | - | 66.24% |
| Residual (centered_bmean, gamma=1.0) | **76.60%** | -1.20% | -6 (10/16) | - | - | - | - | - | 66.24% |
| Residual (centered_bmean, gamma=1.5) | **76.00%** | -1.80% | -9 (10/19) | - | - | - | - | - | 64.33% |

# Agent-Arbiter Eval [probeB2_grpo_purevis3_sid500] (`pure_visual_3view`, `832`, N=500, D=157)

- `z_arb` on D: mean=+1.495, std=5.358, raw ACC=60.51%, **AUROC=0.6617** (FPR=44.83%, FNR=36.36%)
- **Aligned-WRONG (n=47)**: AUROC=0.0959, raw ACC=19.15% | **Aligned-RIGHT (n=110)**: AUROC=0.8763, raw ACC=78.18%

| Method | Suite W_ACC | vs Aligned | Net Flips (W2R/R2W) | Non-CASIA1 W_ACC | C6 Macro FPR | C6 AUROC | Trad-6 W_ACC | CocoGlide ACC | DisACC |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Aligned_0.5_0.5 (Baseline) | **77.80%** | +0.00% | +0 (0/0) | - | - | - | - | - | 70.06% |
| Hard Override (raw z_arb > 0) | **74.80%** | -3.00% | -15 (9/24) | - | - | - | - | - | 60.51% |
| Hard Override (raw + guard |z_sum|<1.2) | **75.60%** | -2.20% | -11 (9/20) | - | - | - | - | - | 63.06% |
| Hard Override (mean-centered) | **73.80%** | -4.00% | -20 (5/25) | - | - | - | - | - | 57.32% |
| Hard Override (mean-centered + guard |z_sum|<1.2) | **74.60%** | -3.20% | -16 (5/21) | - | - | - | - | - | 59.87% |
| DirectRes (z_sum + 0.15*z_arb) | **76.60%** | -1.20% | -6 (4/10) | - | - | - | - | - | 66.24% |
| DirectRes (z_sum + 0.3*z_arb) | **75.40%** | -2.40% | -12 (4/16) | - | - | - | - | - | 62.42% |
| DirectRes (z_sum + 0.5*z_arb) | **75.40%** | -2.40% | -12 (6/18) | - | - | - | - | - | 62.42% |
| DirectRes (z_sum + 0.8*z_arb) | **75.20%** | -2.60% | -13 (8/21) | - | - | - | - | - | 61.78% |
| Residual (raw_b0, gamma=0.3) | **76.80%** | -1.00% | -5 (3/8) | - | - | - | - | - | 66.88% |
| Residual (raw_b0, gamma=0.5) | **76.80%** | -1.00% | -5 (3/8) | - | - | - | - | - | 66.88% |
| Residual (raw_b0, gamma=0.8) | **76.60%** | -1.20% | -6 (4/10) | - | - | - | - | - | 66.24% |
| Residual (raw_b0, gamma=1.0) | **76.40%** | -1.40% | -7 (4/11) | - | - | - | - | - | 65.61% |
| Residual (raw_b0, gamma=1.5) | **75.40%** | -2.40% | -12 (4/16) | - | - | - | - | - | 62.42% |
| Residual (centered_bmean, gamma=0.3) | **77.40%** | -0.40% | -2 (3/5) | - | - | - | - | - | 68.79% |
| Residual (centered_bmean, gamma=0.5) | **76.80%** | -1.00% | -5 (4/9) | - | - | - | - | - | 66.88% |
| Residual (centered_bmean, gamma=0.8) | **76.80%** | -1.00% | -5 (4/9) | - | - | - | - | - | 66.88% |
| Residual (centered_bmean, gamma=1.0) | **76.40%** | -1.40% | -7 (4/11) | - | - | - | - | - | 65.61% |
| Residual (centered_bmean, gamma=1.5) | **76.00%** | -1.80% | -9 (4/13) | - | - | - | - | - | 64.33% |

# Agent-Arbiter Eval [l1_zeroshot_md200_sid500] (`832x832 x 3`, N=500, D=157)

- `z_arb` on D: mean=-1.719, std=4.527, raw ACC=61.15%, **AUROC=0.7643** (FPR=18.97%, FNR=50.51%)

| Method | Suite W_ACC | vs Aligned | Classic-7 W_ACC | Non-CASIA1 W_ACC | C6 Macro FPR | C6 AUROC | Trad-6 W_ACC | CocoGlide ACC (FPR/FNR) | Disagreement ACC |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Aligned_0.5_0.5 (Baseline) | **77.80%** | +0.00% | - | - | - | - | - | - | 70.06% |
| Hard Override (raw z_arb > 0) | **75.00%** | -2.80% | - | - | - | - | - | - | 61.15% |
| Hard Override (raw + guard |z_sum|<1.2) | **75.00%** | -2.80% | - | - | - | - | - | - | 61.15% |
| Hard Override (mean-centered) | **76.60%** | -1.20% | - | - | - | - | - | - | 66.24% |
| Hard Override (mean-centered + guard |z_sum|<1.2) | **76.60%** | -1.20% | - | - | - | - | - | - | 66.24% |
| Residual (raw_b0, gamma=0.3) | **77.20%** | -0.60% | - | - | - | - | - | - | 68.15% |
| Residual (raw_b0, gamma=0.5) | **77.20%** | -0.60% | - | - | - | - | - | - | 68.15% |
| Residual (raw_b0, gamma=0.8) | **76.80%** | -1.00% | - | - | - | - | - | - | 66.88% |
| Residual (raw_b0, gamma=1.0) | **76.40%** | -1.40% | - | - | - | - | - | - | 65.61% |
| Residual (raw_b0, gamma=1.5) | **75.80%** | -2.00% | - | - | - | - | - | - | 63.69% |
| Residual (centered_bmean, gamma=0.3) | **77.60%** | -0.20% | - | - | - | - | - | - | 69.43% |
| Residual (centered_bmean, gamma=0.5) | **77.80%** | +0.00% | - | - | - | - | - | - | 70.06% |
| Residual (centered_bmean, gamma=0.8) | **76.60%** | -1.20% | - | - | - | - | - | - | 66.24% |
| Residual (centered_bmean, gamma=1.0) | **76.40%** | -1.40% | - | - | - | - | - | - | 65.61% |
| Residual (centered_bmean, gamma=1.5) | **76.60%** | -1.20% | - | - | - | - | - | - | 66.24% |

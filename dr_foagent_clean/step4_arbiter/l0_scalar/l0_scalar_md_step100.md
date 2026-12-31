# Step 4A (L0) Scalar-Only Arbiter Baseline [md_step100] (N=4,148, Routed D=1069)

> Strictly endogenous features only (no file_ext, no resolution, no dataset_name). Consistent Q1/Q4 bypass unchanged.

| Model | Classic-7 W_ACC | vs Aligned | vs Paper 85.05% | Non-CASIA1 W_ACC | C6 Macro FPR | C6 AUROC | Trad-6 W_ACC | CocoGlide ACC (FPR/FNR) | Disagreement ACC |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Aligned_0.5_0.5 (Baseline) | **86.11%** | +0.00% | +1.06% | 81.22% | 16.34% | 0.9113 | 89.12% | 76.95% (21.68%/24.41%) | 69.88% |
| 5Fold | L2_LogReg (C=1.0) | **85.71%** | -0.40% | +0.66% | 81.01% | 13.87% | 0.8943 | 88.96% | 75.78% (18.75%/29.69%) | 68.29% |
| 5Fold | L2_LogReg_Bal (C=0.5) | **85.66%** | -0.45% | +0.61% | 81.01% | 12.56% | 0.8912 | 88.99% | 75.49% (17.97%/31.05%) | 68.10% |
| 5Fold | Shallow_GBDT (depth=2, n=50) | **86.06%** | -0.05% | +1.01% | 81.55% | 14.88% | 0.8876 | 89.15% | 76.66% (19.53%/27.15%) | 69.69% |
| LODO  | L2_LogReg (C=1.0) | **85.15%** | -0.96% | +0.10% | 80.15% | 14.25% | 0.8849 | 88.48% | 75.00% (17.77%/32.23%) | 66.14% |
| LODO  | L2_LogReg_Bal (C=0.5) | **85.30%** | -0.81% | +0.25% | 80.31% | 12.15% | 0.8825 | 88.70% | 74.90% (16.41%/33.79%) | 66.70% |
| LODO  | Shallow_GBDT (depth=2, n=50) | **85.73%** | -0.38% | +0.68% | 80.81% | 14.87% | 0.8750 | 88.76% | 76.46% (18.36%/28.71%) | 68.38% |

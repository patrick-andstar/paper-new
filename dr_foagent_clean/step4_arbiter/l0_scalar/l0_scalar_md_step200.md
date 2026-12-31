# Step 4A (L0) Scalar-Only Arbiter Baseline [md_step200] (N=4,148, Routed D=1012)

> Strictly endogenous features only (no file_ext, no resolution, no dataset_name). Consistent Q1/Q4 bypass unchanged.

| Model | Classic-7 W_ACC | vs Aligned | vs Paper 85.05% | Non-CASIA1 W_ACC | C6 Macro FPR | C6 AUROC | Trad-6 W_ACC | CocoGlide ACC (FPR/FNR) | Disagreement ACC |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Aligned_0.5_0.5 (Baseline) | **86.02%** | +0.00% | +0.97% | 81.22% | 13.98% | 0.9122 | 88.99% | 76.95% (17.77%/28.32%) | 69.66% |
| 5Fold | L2_LogReg (C=1.0) | **85.83%** | -0.19% | +0.78% | 81.26% | 13.92% | 0.8917 | 88.86% | 76.56% (17.58%/29.30%) | 68.87% |
| 5Fold | L2_LogReg_Bal (C=0.5) | **85.75%** | -0.27% | +0.70% | 81.26% | 10.83% | 0.8881 | 89.02% | 75.78% (15.62%/32.81%) | 68.58% |
| 5Fold | Shallow_GBDT (depth=2, n=50) | **85.56%** | -0.46% | +0.51% | 80.85% | 15.82% | 0.8911 | 88.64% | 76.17% (19.34%/28.32%) | 67.79% |
| LODO  | L2_LogReg (C=1.0) | **85.32%** | -0.70% | +0.27% | 80.44% | 14.06% | 0.8846 | 88.51% | 75.59% (16.99%/31.84%) | 66.80% |
| LODO  | L2_LogReg_Bal (C=0.5) | **85.15%** | -0.87% | +0.10% | 80.31% | 11.22% | 0.8807 | 88.51% | 74.90% (15.04%/35.16%) | 66.11% |
| LODO  | Shallow_GBDT (depth=2, n=50) | **85.27%** | -0.75% | +0.22% | 80.35% | 15.06% | 0.8803 | 88.22% | 76.27% (17.58%/29.88%) | 66.60% |

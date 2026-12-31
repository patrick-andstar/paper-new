# Step 4A (L0) Scalar-Only Arbiter Baseline [md_step240] (N=4,148, Routed D=1011)

> Strictly endogenous features only (no file_ext, no resolution, no dataset_name). Consistent Q1/Q4 bypass unchanged.

| Model | Classic-7 W_ACC | vs Aligned | vs Paper 85.05% | Non-CASIA1 W_ACC | C6 Macro FPR | C6 AUROC | Trad-6 W_ACC | CocoGlide ACC (FPR/FNR) | Disagreement ACC |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Aligned_0.5_0.5 (Baseline) | **85.99%** | +0.00% | +0.94% | 81.26% | 14.29% | 0.9126 | 88.92% | 77.05% (17.38%/28.52%) | 69.63% |
| 5Fold | L2_LogReg (C=1.0) | **85.75%** | -0.24% | +0.70% | 81.22% | 14.17% | 0.8938 | 88.86% | 76.27% (18.16%/29.30%) | 68.64% |
| 5Fold | L2_LogReg_Bal (C=0.5) | **85.80%** | -0.19% | +0.75% | 81.18% | 11.17% | 0.8901 | 89.15% | 75.59% (16.60%/32.23%) | 68.84% |
| 5Fold | Shallow_GBDT (depth=2, n=50) | **85.75%** | -0.24% | +0.70% | 81.01% | 15.68% | 0.8913 | 88.83% | 76.37% (19.73%/27.54%) | 68.64% |
| LODO  | L2_LogReg (C=1.0) | **85.10%** | -0.89% | +0.05% | 80.11% | 14.29% | 0.8851 | 88.38% | 75.10% (17.97%/31.84%) | 65.97% |
| LODO  | L2_LogReg_Bal (C=0.5) | **84.98%** | -1.01% | -0.07% | 80.11% | 11.40% | 0.8797 | 88.35% | 74.71% (15.62%/34.96%) | 65.48% |
| LODO  | Shallow_GBDT (depth=2, n=50) | **85.34%** | -0.65% | +0.29% | 80.77% | 15.36% | 0.8780 | 88.28% | 76.37% (18.16%/29.10%) | 66.96% |

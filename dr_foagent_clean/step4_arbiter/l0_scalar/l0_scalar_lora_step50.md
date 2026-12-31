# Step 4A (L0) Scalar-Only Arbiter Baseline [lora_step50] (N=4,148, Routed D=1015)

> Strictly endogenous features only (no file_ext, no resolution, no dataset_name). Consistent Q1/Q4 bypass unchanged.

| Model | Classic-7 W_ACC | vs Aligned | vs Paper 85.05% | Non-CASIA1 W_ACC | C6 Macro FPR | C6 AUROC | Trad-6 W_ACC | CocoGlide ACC (FPR/FNR) | Disagreement ACC |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Aligned_0.5_0.5 (Baseline) | **85.85%** | +0.00% | +0.80% | 81.01% | 13.96% | 0.9097 | 88.83% | 76.76% (17.97%/28.52%) | 69.16% |
| 5Fold | L2_LogReg (C=1.0) | **85.75%** | -0.10% | +0.70% | 81.26% | 14.34% | 0.8929 | 89.11% | 75.49% (20.31%/28.71%) | 68.77% |
| 5Fold | L2_LogReg_Bal (C=0.5) | **85.51%** | -0.34% | +0.46% | 80.93% | 11.42% | 0.8905 | 88.93% | 75.10% (16.80%/33.01%) | 67.78% |
| 5Fold | Shallow_GBDT (depth=2, n=50) | **85.97%** | +0.12% | +0.92% | 81.55% | 14.85% | 0.8913 | 89.12% | 76.37% (20.51%/26.76%) | 69.66% |
| LODO  | L2_LogReg (C=1.0) | **85.12%** | -0.73% | +0.07% | 80.44% | 14.24% | 0.8845 | 88.44% | 75.00% (18.36%/31.64%) | 66.21% |
| LODO  | L2_LogReg_Bal (C=0.5) | **84.79%** | -1.06% | -0.26% | 80.03% | 11.68% | 0.8810 | 88.09% | 74.71% (15.43%/35.16%) | 64.83% |
| LODO  | Shallow_GBDT (depth=2, n=50) | **85.34%** | -0.51% | +0.29% | 80.56% | 15.48% | 0.8832 | 88.47% | 75.78% (20.31%/28.12%) | 67.09% |

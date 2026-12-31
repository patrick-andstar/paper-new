# Step 4A (L0) Scalar-Only Arbiter Baseline [lora_step168] (N=4,148, Routed D=1061)

> Strictly endogenous features only (no file_ext, no resolution, no dataset_name). Consistent Q1/Q4 bypass unchanged.

| Model | Classic-7 W_ACC | vs Aligned | vs Paper 85.05% | Non-CASIA1 W_ACC | C6 Macro FPR | C6 AUROC | Trad-6 W_ACC | CocoGlide ACC (FPR/FNR) | Disagreement ACC |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Aligned_0.5_0.5 (Baseline) | **86.07%** | +0.00% | +1.02% | 81.22% | 16.74% | 0.9101 | 89.15% | 76.66% (22.27%/24.41%) | 70.03% |
| 5Fold | L2_LogReg (C=1.0) | **85.73%** | -0.34% | +0.68% | 81.30% | 14.15% | 0.8924 | 89.09% | 75.49% (20.51%/28.52%) | 68.71% |
| 5Fold | L2_LogReg_Bal (C=0.5) | **85.56%** | -0.51% | +0.51% | 80.93% | 12.66% | 0.8905 | 89.02% | 75.00% (18.16%/31.84%) | 68.05% |
| 5Fold | Shallow_GBDT (depth=2, n=50) | **85.80%** | -0.27% | +0.75% | 80.89% | 16.44% | 0.8888 | 89.11% | 75.68% (22.07%/26.56%) | 68.99% |
| LODO  | L2_LogReg (C=1.0) | **85.01%** | -1.06% | -0.04% | 80.27% | 14.45% | 0.8838 | 88.45% | 74.51% (19.14%/31.84%) | 65.88% |
| LODO  | L2_LogReg_Bal (C=0.5) | **85.03%** | -1.04% | -0.02% | 80.19% | 12.87% | 0.8832 | 88.38% | 74.80% (16.99%/33.40%) | 65.98% |
| LODO  | Shallow_GBDT (depth=2, n=50) | **85.51%** | -0.56% | +0.46% | 80.52% | 16.20% | 0.8775 | 88.89% | 75.20% (20.51%/29.10%) | 67.86% |

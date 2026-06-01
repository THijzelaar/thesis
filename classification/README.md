# Chapter 4 — Classification

Healthy vs leukemia classification at ROI level.

## Core

| Script | Status | Purpose |
|---|---|---|
| `cell_classification.py` | core | Logistic Regression + XGBoost with Leave-One-Patient-Pair-Out CV. |
| `feature_importance.py` | core | Multi-method feature importance: PCA, RF Gini, XGBoost gain, LASSO, permutation, ANOVA F. |

## Optional / Expanded

| Script | Status | Purpose |
|---|---|---|
| `comprehensive_feature_importance_analysis.py` | optional | Broader feature-importance sweep; reference/expanded version of the core analysis. |
| `patient_pair_classification.py` | optional | Patient-pair classification helper for pairwise comparisons. |
| `run_multireceptor_comparison.py` | optional | Batch comparison across receptors and class splits. |

## Notes

* `pval` feature is excluded from classification unless a script explicitly says otherwise.
* Scripts marked optional are kept for reference and extended runs, not because they are part of the minimal chapter story.

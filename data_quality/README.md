# Chapter 8 — Data Quality & Robustness

## Core

| Script | Status | Purpose |
|---|---|---|
| `photon_count.py` | core | Photon count vs fingerprint correlations; UMAP coloured by photon count. |
| `pval_threshold.py` | core | High-pval vs low-pval track comparison and re-classification. |
| `dataset_composition.py` | core | Per-receptor / per-patient counts after every filter stage. |

## Optional / Diagnostic

| Script | Status | Purpose |
|---|---|---|
| `plot_pval_metric_multi_panel.py` | optional | Multi-panel p-value metric summary plots. |
| `plot_pval_vs_tracklength.py` | optional | Track-length dependence of p-value metrics. |
| `pval_threshold_track_analysis.py` | optional | Track-level threshold analysis for p-value filtering. |
| `subdiffusive_median_photon_hypothesis.py` | optional | Hypothesis check around subdiffusive tracks and photon counts. |

## Generated Output

* `figures/` is generated output and should not be committed.

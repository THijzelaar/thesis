# Chapter 3 — Exploratory Data Analysis

First look at fingerprint landscape.

## Core

| Script | Status | Purpose |
|---|---|---|
| `multi_level_umap.py` | core | UMAP at track / cell / patient level, HDBSCAN clustering, seed robustness, per-metric colour maps. |
| `dendrogram_analysis.py` | core | Ward-linkage hierarchical clustering of patient-median fingerprints + heatmap. |
| `cellline_patient_comparison.py` | core | Cell-line overlay on patient UMAP with confidence ellipses. |

## Optional / Extended

| Script | Status | Purpose |
|---|---|---|
| `evaluate_clustering.py` | optional | Cluster-quality and stability checks. |
| `pleural_multi_level_umap.py` | optional | Pleural sample variant of the UMAP workflow. |
| `plot_umap_cell_level.py` | optional | Standalone cell-level UMAP plotting helper. |
| `plot_umap_multi_panel.py` | optional | Multi-panel UMAP figure helper. |

## Notes

* Core scripts are the default chapter entry points.
* Optional scripts are kept for comparison, figure variants, or dataset-specific runs.

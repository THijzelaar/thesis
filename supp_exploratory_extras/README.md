# Supplementary — Exploratory Extras

Non-core exploratory analyses kept for completeness. Some scripts run their
pipeline at module level (no `main()` guard) and should be treated as direct
entry points rather than import-safe helpers.

## Core / Kept for Reference

| Script | Status | Purpose |
|---|---|---|
| `diffusion_histograms.py` | reference | Per-state diffusion speed histograms. |
| `compare_treated_untreated.py` | reference | Consolidated A vs B panels across receptors. |
| `pval_per_cell.py` | reference | Per-ROI pval distribution diagnostics. |
| `receptor_cluster.py` | reference | Per-receptor patient UMAP clustering. Writes many figures. |
| `cross_receptor_cluster.py` | reference | Cross-receptor cluster-membership comparison. |
| `multireceptor_stitched.py` | reference | Example stitched multi-receptor figures. |
| `flt_expanded.py` | reference | FLT analysis including patients normally excluded. Depends on sibling `receptor_cluster.py`. |

## Legacy Folder

* `umap_extras/` holds legacy exploratory UMAP experiments.
* It is not part of the default thesis runner.

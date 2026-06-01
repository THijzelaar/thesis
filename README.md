# Thesis Analysis Codebase

Condensed, chapter-structured version of the thesis analysis pipeline.

This folder publishes the thesis analysis scripts in chapter form. Legacy
source folders such as `analysis/`, `hmm/`, `umap_analysis/`, `processing/`,
`Segmentation/`, `visualization/`, and `paper/` are kept as reference where
present, but the thesis tree is the curated entry point for GitHub review.

## Layout

```
thesis/
  README.md                 <- this file
  THESIS_OUTLINE.md         <- narrative chapter outline (ported from cleaned version)
  METHODS.md                <- method-by-method reference (expanded from paper/METHODS_DOCUMENTATION.md)
  AUDIT.md                  <- paper audit + parity notes
  SOURCE_MAP.md             <- each script -> its original source file
  config.json               <- local paths (gitignored; copy from example)
  config.example.json       <- template
  run_all.py                <- ordered runner per chapter

  utils/                    <- shared library (self-contained; no cross-imports)
    __init__.py               flat re-exports + utf-8 stdout guard
    config.py                 JSON-backed path loader
    constants.py              FP_NAMES, patient groups, spatial params
    color_config.py           patient / state / diffusion colour maps
    data_loader.py            raw tracking + fingerprint loaders (superset)
    visualization.py          shared plot helpers + style setup
    statistics.py             wasserstein / Mann-Whitney / KS / effect sizes
    dr_clustering.py          deterministic UMAP / t-SNE with NaN sanitization
    track_processing.py       track-split helpers
    io_helpers.py             ensure_dir, savefig_consistent, SVG auto-rasterize

  preprocessing/       Chapter 2 - raw data -> DeepSPT fingerprints
  exploratory/         Chapter 3 - UMAP, dendrogram, cell-line overlay
  classification/      Chapter 4 - LOPOCV classification + feature importance
  hmm/                 Chapter 5 - HMM training / states / validation / viz
  clinical/            Chapter 6 - treatment + mutation effects
  spatial/             Chapter 7 - edge vs centre, hotspots, pleural depth
  data_quality/        Chapter 8 - photon, p-value threshold, dataset composition
  supp_track_examples/   Supplementary - individual track examples, MSD fits
  supp_exploratory_extras/ Supplementary exploratory analyses
```

## Setup

1. Copy `config.example.json` to `config.json` and edit the paths to match
  your machine.  Keep `config.json` local; do not commit it. The required keys:

   | key                      | meaning                                             |
   |--------------------------|-----------------------------------------------------|
   | `results_base`           | per-receptor fingerprint root (default = leukemia split) |
   | `data_input`             | raw tracking CSV root                               |
   | `deepspt_models`         | DeepSPT trained-HMM folder                          |
   | `cellline_results`       | cell-line split fingerprint root                    |
   | `leukemia_split_results` | leukemia split fingerprint root (usually = results_base) |
   | `pleural_analysis_results` | pleural analysis root                             |
   | `thesis_outputs`         | root for **all** figure / CSV outputs               |

   Any path can be overridden with an environment variable `THESIS_<KEY>`,
   e.g. `THESIS_RESULTS_BASE=D:\alt\path`.

2. Activate the `deepspt_gui` conda environment (or any env with
   `numpy pandas matplotlib seaborn scikit-learn scipy tqdm umap-learn
   hdbscan xgboost pomegranate networkx`).

3. Verify:

   ```bash
   python -m utils.config
   ```

   Prints every resolved path and `(OK)` / `(MISSING)` markers.

## Running

`run_all.py` runs a curated default set, not every script in the tree.
Heavy, legacy, or duplicate scripts are intentionally left out of the default
runner until they are cleaned up or explicitly re-enabled.

Everything in default order:

```bash
python run_all.py
```

A single chapter:

```bash
python run_all.py --chapter exploratory
```

One script:

```bash
python run_all.py --only multi_level_umap.py
```

List without executing:

```bash
python run_all.py --list
```

Results are appended to `run_log.txt`, which stays local and ignored.

## Coding conventions

* All imports go through `from utils import ...`.  Chapter scripts start with

  ```python
  import sys
  from pathlib import Path
  sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
  from utils import ...
  ```

* All figure writes use `utils.io_helpers.savefig_consistent`, which saves
  SVG + PNG at 300 DPI and auto-rasterizes dense scatter collections so the
  SVGs stay small.

* All file I/O opens with `encoding='utf-8'`; no bare `open(path, 'w')`.

* Random seed 42 throughout (UMAP, classifiers, HDBSCAN deterministic setup).

## Relation to `paper/` and `cleaned version/`

* `paper/` is the polished paper-scope subset where present.  Some thesis
  scripts were copied from there, others were condensed from sibling originals.
  See `SOURCE_MAP.md` and `AUDIT.md` for provenance and diff notes.

* `cleaned version/` is the older consolidation attempt.  It is left in
  place as an archive; nothing here depends on it.  Its useful helpers
  (`io_helpers.py`, `dr_clustering.py`, `track_processing.py`,
  `statistics.py`, superset `data_loader.py`) were absorbed into
  `thesis/utils/` so the two trees never have to be kept in sync.

* `visual_report_generator.py` is a standalone helper for concise visual
  reports.  It does not depend on the default runner.

## Generated / Local Files

Do not commit these paths:

* `thesis/config.json`
* `thesis/run_log.txt`
* `thesis/__pycache__/`
* `thesis/transition_analysis/`
* `thesis/data_quality/figures/`

* Sibling originals under `analysis/`, `hmm/`, `umap_analysis/`,
  `processing/`, `Segmentation/`, `visualization/` are the source of truth
  for figure *content*.  `SOURCE_MAP.md` lists, per thesis script, which
  original it came from and which sys.path edits were applied.

## Known residual issues

See `AUDIT.md`.  Short version:

* A handful of supplementary scripts (`pval_per_cell.py`,
  `compare_treated_untreated.py`) run their entire pipeline at module level
  instead of inside a `main()` guard.  They still work when invoked with
  `python <file>`, but cannot be safely `import`-tested.  Condensing them is
  tracked as a future clean-up.

* `plot_msd_fits.py` needs the repo-level `DeepSPT/` folder on
  `sys.path`; the script adds it automatically, but the module will raise
  at runtime if DeepSPT is missing.

## Validation Status

* Default runner target syntax: 25 scripts, 0 syntax failures.
* Full-tree syntax check still finds legacy failures outside default runner.
* Broad legacy repair is deferred; only publish-safe cleanup is in scope here.

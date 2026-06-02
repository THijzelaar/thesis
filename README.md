# Thesis Analysis Codebase

A compact, chapter-structured codebase used for the analyses in the accompanying
thesis. The scripts implement a DeepSPT-based fingerprinting pipeline for
single-particle tracking data and downstream analyses: embedding and clustering
(UMAP, dendrogram), classifier experiments (LOPOCV and feature importance),
hidden Markov model (HMM) training and validation, clinical comparisons, and
spatial / data-quality investigations. The repository produces the figures and
CSV outputs used in the thesis; it is designed for reproducible, chapter-by-
chapter execution rather than as a general-purpose toolkit.


## Layout

```
thesis/
  README.md                 <- this file
  config.json               <- local paths (gitignored; copy from example)
  config.example.json       <- template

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

How to use

- Edit `config.json` (copy from `config.example.json`) to point to your local
  data and results directories.
- Place the original `DeepSPT` repository folder in this project root so
  scripts that import `DeepSPT` on `sys.path` run correctly (see "DeepSPT
  dependency" below).
- Run the curated thesis pipeline with:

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

2. Activate the `deepspt_gui` conda environment 

3. Verify:

   ```bash
   python -m utils.config
   ```

DeepSPT dependency

- Download the original DeepSPT repository from GitHub(https://github.com/JKaestelHansen/DeepSPT (no model weights) or https://erda.ku.dk/archives/4c5adaaacc5c867f6450bcf89ec55a45/published-archive.html (including models)) and place the top-level `DeepSPT` folder in this project root (i.e. alongside this `README.md`).
- Do NOT copy individual files into other locations — several thesis scripts expect the full `DeepSPT/` package to be available on `sys.path` at runtime. Placing the `DeepSPT` folder here makes it importable by the thesis scripts that require it (for example, `plot_msd_fits.py`).

Quick install notes (Python, Conda and build tools for C++ need to be installed beforehand)

- Create the conda environment from the provided `environment.yml`:

```bash
conda env create -f environment.yml -n deepspt_gui
conda activate deepspt_gui
```

- Then install the pip requirements from `requirements.txt`:

```bash
python -m pip install -r requirements.txt
```

- After environment setup and placing the `DeepSPT` folder in the project root, verify configuration:

```bash
python -m utils.config
```

This project uses `THESIS_<KEY>` environment variables to override paths in `config.json` (for example `THESIS_RESULTS_BASE`).

   Prints every resolved path and `(OK)` / `(MISSING)` markers.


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

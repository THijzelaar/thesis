#!/usr/bin/env python3
"""
MSD Analysis — Cell-Level and File-Level
==========================================

Computes Mean Squared Displacement (MSD) at two levels:

1. **File-level MSD** (from ``analysis/plot_msd_fits.py``):
   - Per-ROI file: all individual track MSDs in colour + file mean + power-law fit
   - Grid overview of all files (5×5 panels)
   - Combined plot: healthy vs non-healthy averaged MSD curves
   - CSV summary of fitted parameters and chi-squared p-values

2. **Cell-level MSD** (from ``analysis/cell_level_msd_fits.py``):
   - Groups tracks within each ROI → computes cell-level mean MSD
   - Fits power-law: MSD ~ A * t^alpha
   - Extracts alpha (anomalous exponent), D (diffusion constant), pval (chi² fit)
   - Violin plots of these metrics grouped by patient type

Output:
   SVG figures saved in ``results/msd_analysis/``

Usage::

    python msd_analysis.py
"""

import re
import sys
import importlib
import importlib.util
import warnings
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
from scipy.stats import linregress

warnings.filterwarnings('ignore')

# ---------------------------------------------------------------------------
# Path setup
# ---------------------------------------------------------------------------
_HERE = Path(__file__).resolve().parent
_RESULTS_ROOT = _HERE.parent
_REPO_ROOT = _RESULTS_ROOT.parent

for _p in (_REPO_ROOT, _RESULTS_ROOT):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from utils import (
    setup_plot_style,
    FONT_SIZES,
    DEFAULT_SAVE_DPI,
    get_patient_color,
    get_patient_colormap,
    sort_patients_by_config_order,
    UNTREATED_PATIENTS,
    TREATED_PATIENTS,
    HEALTHY_SAMPLES,
    data_input,
    output_msd,
    load_raw_tracking_data,
    NM_TO_UM,
    FRAME_RATE_HZ,
)

# Try to import DeepSPT MSD tools
_deepspt_path = _REPO_ROOT / 'DeepSPT'
if str(_deepspt_path) not in sys.path:
    sys.path.insert(0, str(_deepspt_path))
HAS_DEEPSPT = importlib.util.find_spec("deepspt_src.Fingerprint_functions") is not None
if HAS_DEEPSPT:
    _ff_mod = importlib.import_module("deepspt_src.Fingerprint_functions")
    Scalings = _ff_mod.Scalings
    ds_msd = _ff_mod.msd
else:
    Scalings = None
    ds_msd = None

# Constants
DT = 1.0 / FRAME_RATE_HZ
MSD_FRAC = 0.4  # Fraction of track length to use for MSD computation


# ============================================================================
# MSD COMPUTATION
# ============================================================================

def compute_msd(coords: np.ndarray, frac: float = MSD_FRAC) -> Tuple[np.ndarray, np.ndarray]:
    """Compute ensemble-averaged MSD from 2D coordinate array.

    Parameters
    ----------
    coords : np.ndarray, shape (N, 2)
        Track x/y coordinates in µm.
    frac : float
        Fraction of track length to compute MSD over.

    Returns
    -------
    lags : np.ndarray  – lag times in seconds
    msd  : np.ndarray  – mean-squared displacement in µm²
    """
    n = len(coords)
    max_lag = max(2, int(n * frac))
    msds = []
    for lag in range(1, max_lag + 1):
        disp = coords[lag:] - coords[:-lag]
        msds.append(np.mean((disp ** 2).sum(axis=1)))
    lags = np.arange(1, max_lag + 1) * DT
    return lags, np.array(msds)


def fit_power_law(lags: np.ndarray, msd_vals: np.ndarray
                  ) -> Tuple[float, float, float]:
    """Fit MSD ~ 4*D*t^alpha using log-log linear regression.

    Returns (alpha, D, r²).
    """
    valid = (lags > 0) & (msd_vals > 0)
    if valid.sum() < 2:
        return np.nan, np.nan, np.nan
    log_t = np.log(lags[valid])
    log_msd = np.log(msd_vals[valid])
    slope, intercept, r, *_ = linregress(log_t, log_msd)
    alpha = slope
    D = np.exp(intercept) / 4.0
    return float(alpha), float(D), float(r ** 2)


def compute_file_msd(csv_path: Path, frac: float = MSD_FRAC
                     ) -> Optional[Dict]:
    """Compute per-track and file-mean MSDs for a single CSV file."""
    try:
        df = load_raw_tracking_data(csv_path)
        if df.empty:
            return None
    except Exception:
        return None

    track_msds = []
    for _, g in df.groupby('particle'):
        coords = g[['x', 'y']].to_numpy(float)
        if len(coords) < 4:
            continue
        lags, msd = compute_msd(coords, frac)
        if len(msd) > 0:
            track_msds.append((lags, msd))

    if not track_msds:
        return None

    # File-mean MSD: average over common lags
    min_len = min(len(m[0]) for m in track_msds)
    mean_lags = track_msds[0][0][:min_len]
    mean_msd = np.mean([m[1][:min_len] for m in track_msds], axis=0)
    alpha, D, r2 = fit_power_law(mean_lags, mean_msd)

    return {
        'csv_path': csv_path,
        'track_msds': track_msds,
        'mean_lags': mean_lags,
        'mean_msd': mean_msd,
        'alpha': alpha,
        'D': D,
        'r2': r2,
        'n_tracks': len(track_msds),
    }


# ============================================================================
# CELL-LEVEL MSD FITTING
# ============================================================================

def _extract_patient_type(path_str: str) -> str:
    """Heuristic patient-type extraction from file path."""
    lower = path_str.lower()
    if any(h in lower for h in ['healthy', '_h_', '-h-', '/h/', 'patient_h']):
        return 'Healthy'
    if 'treated' in lower or '_b_' in lower or '/3b/' in lower or '/4b/' in lower:
        return 'Treated'
    return 'Untreated'


def _extract_patient_id(path_str: str) -> str:
    """Extract patient ID (e.g. '2A') from path string."""
    m = re.search(r'[Pp]atient\s*(\d+\s*[A-Za-z]?)', path_str)
    return m.group(1).strip().upper() if m else 'Unknown'


def compute_cell_level_fits(data_root: Path, receptor: str = 'FLT',
                            frac: float = MSD_FRAC) -> pd.DataFrame:
    """Compute cell-level (ROI-level) MSD fits across all patients.

    For each ROI file: compute mean MSD of all tracks, then fit power-law.

    Returns
    -------
    pd.DataFrame with columns: patient, patient_type, receptor, roi,
        alpha, D, r2, n_tracks
    """
    records = []
    pattern = sorted(data_root.glob(f"Leukemia/**/{receptor}/ROIspotsred_*_split.csv"))
    pattern += sorted(data_root.glob(f"Leukemia/**/{receptor}/ROIspotsred_*.csv"))

    seen = set()
    for csv_path in pattern:
        if csv_path in seen:
            continue
        seen.add(csv_path)

        path_str = str(csv_path)
        patient_id = _extract_patient_id(path_str)
        patient_type = _extract_patient_type(path_str)

        result = compute_file_msd(csv_path, frac)
        if result is None:
            continue

        records.append({
            'patient': patient_id,
            'patient_type': patient_type,
            'receptor': receptor,
            'roi': csv_path.stem,
            'alpha': result['alpha'],
            'D': result['D'],
            'r2': result['r2'],
            'n_tracks': result['n_tracks'],
        })

    return pd.DataFrame(records)


# ============================================================================
# PLOTTING
# ============================================================================

def _clean_ax(ax: plt.Axes) -> None:
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.spines['left'].set_linewidth(1.5)
    ax.spines['bottom'].set_linewidth(1.5)
    ax.tick_params(labelsize=FONT_SIZES['tick'])


def plot_file_msd(result: Dict, out_path: Path) -> None:
    """Plot per-file: individual track MSDs + file mean + power-law fit."""
    fig, ax = plt.subplots(figsize=(8, 6))

    # Individual tracks (thin, semi-transparent)
    colors = plt.cm.viridis(np.linspace(0.2, 0.9, len(result['track_msds'])))
    for (lags, msd), c in zip(result['track_msds'], colors):
        ax.loglog(lags, msd, color=c, lw=0.5, alpha=0.4, rasterized=True)

    # File mean
    ax.loglog(result['mean_lags'], result['mean_msd'],
              color='black', lw=2.5, label='File mean MSD')

    # Power-law fit overlay
    alpha, D = result['alpha'], result['D']
    if np.isfinite(alpha) and np.isfinite(D):
        t_fit = result['mean_lags']
        msd_fit = 4 * D * t_fit ** alpha
        ax.loglog(t_fit, msd_fit, 'r--', lw=2,
                  label=f'Fit: α={alpha:.2f}, D={D:.4f} µm²/s')

    ax.set_xlabel('Lag time (s)', fontsize=FONT_SIZES['label'])
    ax.set_ylabel('MSD (µm²)', fontsize=FONT_SIZES['label'])
    ax.set_title(result['csv_path'].stem, fontsize=FONT_SIZES['subtitle'],
                 fontweight='bold')
    ax.legend(fontsize=FONT_SIZES['legend'])
    _clean_ax(ax)

    fig.savefig(out_path, format='svg', dpi=DEFAULT_SAVE_DPI, bbox_inches='tight')
    plt.close(fig)
    print(f"  ✓ {out_path.name}")


def plot_msd_grid(file_results: List[Dict], out_path: Path,
                  ncols: int = 5, title: str = "MSD Grid") -> None:
    """5×N grid of per-file MSD plots."""
    n = len(file_results)
    if n == 0:
        return
    nrows = int(np.ceil(n / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(4 * ncols, 3.5 * nrows))
    axes = np.array(axes).flatten()

    for i, result in enumerate(file_results):
        ax = axes[i]
        for lags, msd in result['track_msds']:
            ax.loglog(lags, msd, 'b', lw=0.4, alpha=0.3, rasterized=True)
        ax.loglog(result['mean_lags'], result['mean_msd'], 'k', lw=1.8)
        alpha, D = result['alpha'], result['D']
        if np.isfinite(alpha) and np.isfinite(D):
            msd_fit = 4 * D * result['mean_lags'] ** alpha
            ax.loglog(result['mean_lags'], msd_fit, 'r--', lw=1.5)
        ax.set_title(result['csv_path'].stem[:20], fontsize=FONT_SIZES['annotation'])
        ax.set_xlabel('t (s)', fontsize=FONT_SIZES['annotation'])
        ax.set_ylabel('MSD (µm²)', fontsize=FONT_SIZES['annotation'])
        ax.tick_params(labelsize=5)
        _clean_ax(ax)

    for j in range(i + 1, len(axes)):
        axes[j].set_visible(False)

    fig.suptitle(title, fontsize=FONT_SIZES['title'], fontweight='bold')
    plt.tight_layout()
    fig.savefig(out_path, format='svg', dpi=DEFAULT_SAVE_DPI, bbox_inches='tight')
    plt.close(fig)
    print(f"✓ Grid saved: {out_path.name}")


def plot_grouped_msd(file_results: List[Dict], out_path: Path) -> None:
    """Overlay averaged MSD for healthy vs non-healthy files."""
    groups = {'Healthy': [], 'Other': []}
    for r in file_results:
        key = 'Healthy' if _extract_patient_type(str(r['csv_path'])) == 'Healthy' else 'Other'
        groups[key].append(r)

    fig, ax = plt.subplots(figsize=(8, 6))
    palette = {'Healthy': '#2ecc71', 'Other': '#e74c3c'}
    for grp_name, results in groups.items():
        if not results:
            continue
        # Align to common minimum lag length
        min_len = min(len(r['mean_lags']) for r in results)
        lags = results[0]['mean_lags'][:min_len]
        mean_msd = np.mean([r['mean_msd'][:min_len] for r in results], axis=0)
        ax.loglog(lags, mean_msd, color=palette[grp_name], lw=2.5,
                  label=f'{grp_name} (n={len(results)})')

    ax.set_xlabel('Lag time (s)', fontsize=FONT_SIZES['label'])
    ax.set_ylabel('MSD (µm²)', fontsize=FONT_SIZES['label'])
    ax.set_title('MSD — Healthy vs Other', fontsize=FONT_SIZES['title'], fontweight='bold')
    ax.legend(fontsize=FONT_SIZES['legend'])
    _clean_ax(ax)

    fig.savefig(out_path, format='svg', dpi=DEFAULT_SAVE_DPI, bbox_inches='tight')
    plt.close(fig)
    print(f"✓ Saved: {out_path.name}")


def plot_cell_level_violin(df_fits: pd.DataFrame, receptor_name: str,
                           out_dir: Path) -> None:
    """Violin plots of alpha, D, pval grouped by patient_type."""
    metrics = [('alpha', 'Anomalous exponent α'),
               ('D',     'Diffusion constant D (µm²/s)'),
               ('r2',    'Fit R²')]

    patient_order = sort_patients_by_config_order(df_fits['patient'].unique())
    palette = {pt: get_patient_color(pt) for pt in patient_order}

    for col, ylabel in metrics:
        if col not in df_fits.columns:
            continue

        sub = df_fits[['patient_type', 'patient', col]].dropna()
        if sub.empty:
            continue

        fig, ax = plt.subplots(figsize=(10, 6))
        types = sorted(sub['patient_type'].unique())
        type_palette = {'Healthy': '#2ecc71', 'Treated': '#e67e22', 'Untreated': '#3498db'}
        sns.violinplot(data=sub, x='patient_type', y=col,
                       order=types,
                       palette={t: type_palette.get(t, '#888') for t in types},
                       inner='quartile', cut=0, ax=ax)
        sns.stripplot(data=sub, x='patient_type', y=col,
                      order=types, hue='patient',
                      palette={p: get_patient_color(p) for p in sub['patient'].unique()},
                      size=4, alpha=0.7, jitter=True, dodge=False, ax=ax)

        # Move legend outside
        handles, labels = ax.get_legend_handles_labels()
        if labels:
            ax.legend(handles=handles, labels=labels, title='Patient',
                      bbox_to_anchor=(1.02, 1), loc='upper left',
                      fontsize=FONT_SIZES['legend'], title_fontsize=FONT_SIZES['legend'])

        ax.set_xlabel('Patient type', fontsize=FONT_SIZES['label'])
        ax.set_ylabel(ylabel, fontsize=FONT_SIZES['label'])
        ax.set_title(f'{receptor_name} — {ylabel} (cell-level MSD fit)',
                     fontsize=FONT_SIZES['subtitle'], fontweight='bold')
        _clean_ax(ax)

        safe = re.sub(r'[^0-9A-Za-z_]', '_', col)
        out_path = out_dir / f'cell_level_{safe}_violin.svg'
        fig.savefig(out_path, format='svg', dpi=DEFAULT_SAVE_DPI, bbox_inches='tight')
        plt.close(fig)
        print(f"  ✓ {out_path.name}")


def plot_cell_level_combined(df_fits: pd.DataFrame, receptor_name: str,
                             out_path: Path) -> None:
    """Three-panel combined violin: alpha | D | r² by patient type."""
    metrics = [('alpha', 'α'), ('D', 'D (µm²/s)'), ('r2', 'Fit R²')]
    types = sorted(df_fits['patient_type'].unique())
    type_palette = {'Healthy': '#2ecc71', 'Treated': '#e67e22', 'Untreated': '#3498db'}

    fig, axes = plt.subplots(1, 3, figsize=(16, 6))
    for ax, (col, ylabel) in zip(axes, metrics):
        if col not in df_fits.columns:
            ax.set_visible(False)
            continue
        sub = df_fits[['patient_type', 'patient', col]].dropna()
        sns.violinplot(data=sub, x='patient_type', y=col, order=types,
                       palette={t: type_palette.get(t, '#888') for t in types},
                       inner='quartile', cut=0, ax=ax)
        sns.stripplot(data=sub, x='patient_type', y=col, order=types,
                      hue='patient',
                      palette={p: get_patient_color(p) for p in sub['patient'].unique()},
                      size=3, alpha=0.7, jitter=True, dodge=False, ax=ax)
        handles, labels = ax.get_legend_handles_labels()
        if labels:
            ax.get_legend().remove()
        ax.set_ylabel(ylabel, fontsize=FONT_SIZES['label'])
        ax.set_xlabel('Patient type', fontsize=FONT_SIZES['label'])
        ax.set_title(ylabel, fontsize=FONT_SIZES['subtitle'])
        _clean_ax(ax)

    fig.suptitle(f'{receptor_name} — Cell-level MSD Fits',
                 fontsize=FONT_SIZES['title'], fontweight='bold')
    plt.tight_layout()
    fig.savefig(out_path, format='svg', dpi=DEFAULT_SAVE_DPI, bbox_inches='tight')
    plt.close(fig)
    print(f"✓ Saved: {out_path.name}")


# ============================================================================
# MAIN
# ============================================================================

def main() -> None:
    setup_plot_style('paper')

    print("\n" + "=" * 60)
    print("MSD ANALYSIS")
    print("=" * 60)

    try:
        data_root = data_input()
    except Exception as exc:
        print(f"[ERROR] Could not resolve data_input: {exc}")
        return

    try:
        out_dir = output_msd() / "msd_analysis"
    except Exception:
        out_dir = _HERE / "output" / "msd_analysis"
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"Data root : {data_root}")
    print(f"Output    : {out_dir}\n")

    receptor = "FLT"

    # ─── 1. FILE-LEVEL MSD ───────────────────────────────────────────────────
    print("Computing file-level MSD ...")
    file_pattern = sorted(data_root.glob(f"Leukemia/**/{receptor}/ROIspotsred_*_split.csv"))
    file_results = []
    for csv_path in file_pattern:
        print(f"  {csv_path.name} ...", end=" ", flush=True)
        r = compute_file_msd(csv_path)
        if r:
            file_results.append(r)
            print(f"OK ({r['n_tracks']} tracks)")
        else:
            print("SKIP")

    if file_results:
        # Grid overview
        plot_msd_grid(file_results, out_dir / "msd_grid_all.svg",
                      title=f"MSD Grid — {receptor}")

        # Grouped: healthy vs other
        plot_grouped_msd(file_results, out_dir / "msd_healthy_vs_other.svg")

        # Summary CSV
        rows = [{'file': r['csv_path'].name, 'alpha': r['alpha'],
                 'D': r['D'], 'r2': r['r2'], 'n_tracks': r['n_tracks']}
                for r in file_results]
        pd.DataFrame(rows).to_csv(out_dir / "msd_summary.csv", index=False)
        print(f"\nSummary CSV saved: msd_summary.csv")

    # ─── 2. CELL-LEVEL MSD ───────────────────────────────────────────────────
    print("\nComputing cell-level MSD fits ...")
    df_fits = compute_cell_level_fits(data_root, receptor)

    if not df_fits.empty:
        print(f"  {len(df_fits)} ROI-level fits computed")
        df_fits.to_csv(out_dir / "cell_level_fits.csv", index=False)
        plot_cell_level_violin(df_fits, receptor, out_dir)
        plot_cell_level_combined(df_fits, receptor, out_dir / "cell_level_combined.svg")
    else:
        print("  [SKIP] No cell-level fits computed")

    print("\nDone.")


if __name__ == '__main__':
    main()
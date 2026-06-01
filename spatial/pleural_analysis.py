#!/usr/bin/env python3
"""
Pleural Samples — Comprehensive Analysis
=========================================

Loads pre-computed DeepSPT fingerprint features for pleural samples and performs:
  1. Feature distribution histograms across all metrics
  2. PCA with explained-variance plot + biplot
  3. UMAP coloured by sample/patient
  4. HDBSCAN clustering on UMAP embedding
  5. Stacked bar: cluster composition per sample

Source:
  ``analysis/pleural_comprehensive_analysis.py``

Usage::

    python pleural_analysis.py
"""

import re
import sys
import warnings
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import HDBSCAN
from umap import UMAP
from thesis.utils.visualization import setup_plot_style, FONT_SIZES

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
    FP_NAMES,
    get_patient_color,
    sort_patients_by_config_order,
    data_input,
    output_pleural_analysis,
)

# ============================================================================
# DATA LOADING
# ============================================================================

def load_pleural_fingerprints(data_root: Path,
                               file_pattern: str = "*all_tracks_features.csv"
                               ) -> pd.DataFrame:
    """Load DeepSPT fingerprint CSVs for all pleural samples.

    Searches ``data_root/Pleural Samples/**/`` for CSV files matching
    *file_pattern*.
    """
    pleural_base = data_root / "Pleural Samples"
    if not pleural_base.exists():
        print(f"[WARN] Pleural Samples folder not found: {pleural_base}")
        return pd.DataFrame()

    records = []
    csv_files = sorted(pleural_base.glob(f"**/{file_pattern}"))
    print(f"Found {len(csv_files)} pleural CSV files")

    for f in csv_files:
        try:
            df = pd.read_csv(f)
        except Exception as e:
            print(f"  [WARN] {f.name}: {e}")
            continue

        available = [c for c in FP_NAMES if c in df.columns]
        if not available:
            continue

        sub = df[available].copy().apply(pd.to_numeric, errors='coerce')

        # Extract sample name from directory structure
        relative = f.relative_to(pleural_base)
        sample_name = relative.parts[0] if len(relative.parts) > 1 else f.stem

        sub['sample'] = sample_name
        sub['source_file'] = f.name
        records.append(sub)

    if not records:
        return pd.DataFrame()

    combined = pd.concat(records, ignore_index=True)
    print(f"Loaded {len(combined):,} tracks from {combined['sample'].nunique()} samples")
    return combined


def aggregate_per_roi(df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate track-level features to ROI (source_file) level."""
    feature_cols = [c for c in FP_NAMES if c in df.columns]
    group_key = 'source_file' if 'source_file' in df.columns else 'sample'

    rows = []
    for roi_name, g in df.groupby(group_key):
        row = {'roi': roi_name, 'sample': g['sample'].iloc[0],
               'n_tracks': len(g)}
        for col in feature_cols:
            vals = g[col].dropna()
            if len(vals) == 0:
                continue
            row[f'{col}_mean'] = vals.mean()
            row[f'{col}_median'] = vals.median()
            row[f'{col}_std'] = vals.std()
        rows.append(row)
    return pd.DataFrame(rows)


# ============================================================================
# PLOTTING HELPERS
# ============================================================================

def _clean_ax(ax: plt.Axes) -> None:
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.spines['left'].set_linewidth(1.5)
    ax.spines['bottom'].set_linewidth(1.5)
    ax.tick_params(labelsize=FONT_SIZES['tick'])


def _style_umap_ax(ax: plt.Axes, title: str = "") -> None:
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_aspect('equal', adjustable='datalim')
    for spine in ax.spines.values():
        spine.set_linewidth(2)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    if title:
        ax.set_title(title, fontsize=FONT_SIZES['subtitle'], fontweight='bold')


# ============================================================================
# ANALYSIS FUNCTIONS
# ============================================================================

def plot_feature_histograms(df: pd.DataFrame, out_dir: Path,
                             cols_per_plot: int = 20) -> None:
    """Batch histogram plots of all feature distributions, one SVG per batch."""
    feature_cols = [c for c in FP_NAMES if c in df.columns]
    n_batches = int(np.ceil(len(feature_cols) / cols_per_plot))

    for batch in range(n_batches):
        batch_cols = feature_cols[batch * cols_per_plot:(batch + 1) * cols_per_plot]
        n = len(batch_cols)
        ncols = 5
        nrows = int(np.ceil(n / ncols))

        fig, axes = plt.subplots(nrows, ncols, figsize=(5 * ncols, 4 * nrows))
        axes = np.array(axes).flatten()

        for i, col in enumerate(batch_cols):
            ax = axes[i]
            vals = df[col].dropna()
            if vals.empty:
                ax.set_visible(False)
                continue
            ax.hist(vals, bins=50, color='#4878d0', alpha=0.75, edgecolor='none',
                    density=True)
            ax.set_title(col, fontsize=FONT_SIZES['annotation'])
            ax.tick_params(labelsize=5)
            _clean_ax(ax)

        for j in range(i + 1, len(axes)):
            axes[j].set_visible(False)

        fig.suptitle(f'Feature Distributions — batch {batch + 1}/{n_batches}',
                     fontsize=FONT_SIZES['subtitle'], fontweight='bold')
        plt.tight_layout()

        out = out_dir / f'feature_histograms_batch{batch + 1}.svg'
        fig.savefig(out, format='svg', dpi=DEFAULT_SAVE_DPI, bbox_inches='tight')
        plt.close(fig)
        print(f"  ✓ {out.name}")


def plot_pca(df: pd.DataFrame, out_dir: Path) -> None:
    """PCA: explained variance + sample scatter coloured by patient."""
    feature_cols = [c for c in FP_NAMES if c in df.columns]
    X = df[feature_cols].dropna()
    if len(X) < 4:
        print("  [SKIP] Not enough data for PCA")
        return

    samples = df.loc[X.index, 'sample'].astype(str)
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    n_comp = min(10, X_scaled.shape[1], X_scaled.shape[0])
    pca = PCA(n_components=n_comp)
    X_pca = pca.fit_transform(X_scaled)

    unique_samples = sort_patients_by_config_order(samples.unique())
    color_map = {s: get_patient_color(s) for s in unique_samples}

    # 1. Explained variance
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    ev = pca.explained_variance_ratio_
    axes[0].bar(np.arange(1, n_comp + 1), ev * 100, color='#4878d0', alpha=0.85,
                edgecolor='white')
    axes[0].plot(np.arange(1, n_comp + 1), np.cumsum(ev) * 100, 'k-o', lw=2, ms=5,
                 label='Cumulative')
    axes[0].set_xlabel('Principal Component', fontsize=FONT_SIZES['label'])
    axes[0].set_ylabel('Explained Variance (%)', fontsize=FONT_SIZES['label'])
    axes[0].set_title('PCA — Explained Variance', fontsize=FONT_SIZES['subtitle'],
                      fontweight='bold')
    axes[0].legend(fontsize=FONT_SIZES['legend'])
    _clean_ax(axes[0])

    # 2. PC1 vs PC2 coloured by sample
    for s in unique_samples:
        mask = samples == s
        axes[1].scatter(X_pca[mask, 0], X_pca[mask, 1],
                        color=color_map[s], label=s, s=10, alpha=0.6,
                        rasterized=True)
    axes[1].set_xlabel(f'PC1 ({ev[0]:.1%})', fontsize=FONT_SIZES['label'])
    axes[1].set_ylabel(f'PC2 ({ev[1]:.1%})', fontsize=FONT_SIZES['label'])
    axes[1].set_title('PCA — PC1 vs PC2', fontsize=FONT_SIZES['subtitle'],
                      fontweight='bold')
    _clean_ax(axes[1])
    handles = [mpatches.Patch(color=color_map[s], label=s) for s in unique_samples]
    axes[1].legend(handles=handles, bbox_to_anchor=(1.02, 1), loc='upper left',
                   fontsize=FONT_SIZES['legend'])

    plt.tight_layout()
    out = out_dir / 'pca_analysis.svg'
    fig.savefig(out, format='svg', dpi=DEFAULT_SAVE_DPI, bbox_inches='tight')
    plt.close(fig)
    print(f"  ✓ {out.name}")


def plot_umap_by_sample(df: pd.DataFrame, out_dir: Path,
                         n_neighbors: int = 15, min_dist: float = 0.1,
                         random_state: int = 42) -> Tuple[np.ndarray, pd.DataFrame]:
    """UMAP coloured by sample + HDBSCAN clustering."""
    feature_cols = [c for c in FP_NAMES if c in df.columns]
    X = df[feature_cols].dropna()
    if len(X) < 10:
        print("  [SKIP] Not enough data for UMAP")
        return np.array([]), pd.DataFrame()

    meta = df.loc[X.index, ['sample']].copy().reset_index(drop=True)
    X_clean = X.reset_index(drop=True)

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_clean)

    reducer = UMAP(n_neighbors=n_neighbors, min_dist=min_dist,
                   n_components=2, random_state=random_state)
    X_umap = reducer.fit_transform(X_scaled)

    unique_samples = sort_patients_by_config_order(meta['sample'].unique())
    color_map = {s: get_patient_color(s) for s in unique_samples}

    # 1. Sample-coloured scatter
    fig, ax = plt.subplots(figsize=(10, 8))
    for s in unique_samples:
        mask = meta['sample'] == s
        ax.scatter(X_umap[mask, 0], X_umap[mask, 1],
                   color=color_map[s], label=s, s=8, alpha=0.6, rasterized=True)
    _style_umap_ax(ax, 'UMAP — Pleural Samples (by sample)')
    handles = [mpatches.Patch(color=color_map[s], label=s) for s in unique_samples]
    ax.legend(handles=handles, bbox_to_anchor=(1.02, 1), loc='upper left',
              fontsize=FONT_SIZES['legend'])
    plt.tight_layout()
    out = out_dir / 'umap_by_sample.svg'
    fig.savefig(out, format='svg', dpi=DEFAULT_SAVE_DPI, bbox_inches='tight')
    plt.close(fig)
    print(f"  ✓ {out.name}")

    # 2. HDBSCAN clustering
    hdb = HDBSCAN(min_cluster_size=max(15, len(X_umap) // 50))
    cluster_labels = hdb.fit_predict(X_umap)
    meta['cluster'] = cluster_labels

    unique_clusters = sorted(set(cluster_labels))
    n_clusters = sum(c >= 0 for c in unique_clusters)
    noise_frac = (cluster_labels == -1).mean()
    print(f"  HDBSCAN: {n_clusters} clusters, {noise_frac:.1%} noise")

    cmap = plt.cm.tab20(np.linspace(0, 1, max(1, n_clusters)))
    cluster_colors = {c: ('gray' if c < 0 else cmap[i % len(cmap)])
                      for i, c in enumerate(unique_clusters)}

    fig, ax = plt.subplots(figsize=(10, 8))
    for c in unique_clusters:
        mask = cluster_labels == c
        label = 'Noise' if c < 0 else f'Cluster {c}'
        ax.scatter(X_umap[mask, 0], X_umap[mask, 1],
                   color=cluster_colors[c], label=label, s=8, alpha=0.6,
                   rasterized=True)
    _style_umap_ax(ax, f'UMAP — HDBSCAN Clusters ({n_clusters} clusters)')
    ax.legend(bbox_to_anchor=(1.02, 1), loc='upper left',
              fontsize=FONT_SIZES['legend'])
    plt.tight_layout()
    out = out_dir / 'umap_hdbscan_clusters.svg'
    fig.savefig(out, format='svg', dpi=DEFAULT_SAVE_DPI, bbox_inches='tight')
    plt.close(fig)
    print(f"  ✓ {out.name}")

    return X_umap, meta


def plot_cluster_composition(meta: pd.DataFrame, out_dir: Path) -> None:
    """Stacked bar: cluster composition per sample (same analysis as original)."""
    if meta.empty or 'cluster' not in meta.columns:
        return

    # Cross-tab: rows=sample, cols=cluster
    ct = pd.crosstab(meta['sample'], meta['cluster'])
    ct_pct = ct.div(ct.sum(axis=1), axis=0) * 100

    unique_clusters = sorted(ct_pct.columns)
    n_clusters = len(unique_clusters)
    cmap = plt.cm.tab20(np.linspace(0, 1, n_clusters))
    col_colors = [('gray' if c < 0 else cmap[i]) for i, c in enumerate(unique_clusters)]
    col_names = ['Noise' if c < 0 else f'Cluster {c}' for c in unique_clusters]
    ct_pct.columns = col_names

    # Reorder samples
    ordered = [s for s in sort_patients_by_config_order(ct_pct.index)
               if s in ct_pct.index]
    ct_pct = ct_pct.loc[ordered]

    fig, ax = plt.subplots(figsize=(max(8, len(ordered) * 0.7 + 2), 6))
    bottoms = np.zeros(len(ct_pct))
    for col, color, name in zip(ct_pct.columns, col_colors, col_names):
        vals = ct_pct[col].values
        ax.bar(range(len(ct_pct)), vals, bottom=bottoms,
               color=color, label=name, edgecolor='white', linewidth=0.5)
        bottoms += vals

    ax.set_xticks(range(len(ct_pct)))
    ax.set_xticklabels(ct_pct.index, rotation=45, ha='right',
                       fontsize=FONT_SIZES['tick'])
    ax.set_ylim(0, 100)
    ax.set_yticks(range(0, 110, 10))
    ax.set_ylabel('Cluster composition (%)', fontsize=FONT_SIZES['label'])
    ax.set_xlabel('Sample', fontsize=FONT_SIZES['label'])
    ax.set_title('HDBSCAN Cluster Composition per Sample',
                 fontsize=FONT_SIZES['subtitle'], fontweight='bold')
    ax.legend(bbox_to_anchor=(1.02, 1), loc='upper left',
              fontsize=FONT_SIZES['legend'])
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.spines['left'].set_linewidth(1.5)
    ax.spines['bottom'].set_linewidth(1.5)

    plt.tight_layout()
    out = out_dir / 'cluster_composition_stacked.svg'
    fig.savefig(out, format='svg', dpi=DEFAULT_SAVE_DPI, bbox_inches='tight')
    plt.close(fig)
    print(f"  ✓ {out.name}")


# ============================================================================
# MAIN
# ============================================================================

def main() -> None:
    setup_plot_style('paper')

    print("\n" + "=" * 60)
    print("PLEURAL SAMPLES COMPREHENSIVE ANALYSIS")
    print("=" * 60)

    try:
        data_root = data_input()
    except Exception as exc:
        print(f"[ERROR] Could not resolve data_input: {exc}")
        return

    try:
        out_dir = output_pleural_analysis()
    except Exception:
        out_dir = _HERE / "output" / "pleural_analysis"
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"Data root : {data_root}")
    print(f"Output    : {out_dir}\n")

    # ─── 1. Load data ─────────────────────────────────────────────────────────
    print("1. Loading pleural fingerprint data ...")
    df = load_pleural_fingerprints(data_root)
    if df.empty:
        print("[ERROR] No pleural data found.")
        return

    # ─── 2. Feature histograms ────────────────────────────────────────────────
    print("\n2. Plotting feature distributions ...")
    plot_feature_histograms(df, out_dir)

    # ─── 3. PCA ───────────────────────────────────────────────────────────────
    print("\n3. PCA ...")
    plot_pca(df, out_dir)

    # ─── 4. UMAP + clustering ─────────────────────────────────────────────────
    print("\n4. UMAP + HDBSCAN clustering ...")
    X_umap, meta = plot_umap_by_sample(df, out_dir)

    # ─── 5. Cluster composition stacked bar ───────────────────────────────────
    if not meta.empty:
        print("\n5. Cluster composition ...")
        plot_cluster_composition(meta, out_dir)

    # ─── 6. ROI-level aggregate analysis ─────────────────────────────────────
    print("\n6. ROI-level aggregate analysis ...")
    df_roi = aggregate_per_roi(df)
    print(f"   {len(df_roi)} ROIs across {df_roi['sample'].nunique()} samples")
    df_roi.to_csv(out_dir / "roi_level_summary.csv", index=False)

    print("\nDone.")


if __name__ == '__main__':
    main()
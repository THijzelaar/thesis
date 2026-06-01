"""
Dendrogram / Hierarchical-Clustering Heatmap Analysis
=====================================================
Ward-linkage dendrograms with heatmaps of DeepSPT fingerprint features per patient.

Two modes of combined receptor analysis:
1. Per-receptor: Each receptor analyzed separately (patients features)
2. Combined: All receptors together with receptor-prefixed features 
   (patients [receptor_feature] columns)

IMPORTANT - P-VALUE (pval) FEATURE:
====================================
The 'pval' feature from DeepSPT represents the p-value from MSD fitting
(goodness-of-fit test). This feature appears highly predictive of health 
status but should be further investigated to determine whether it represents 
a usable biological signal or a technical artifact.

DECISION FRAMEWORK:
- RUN_ANALYSIS_A_H_NO_PVAL = True (DEFAULT)
    Excludes pval; pending further investigation of its nature
  
- RUN_ANALYSIS_A_H_ONLY with include_pval=True
    Includes pval metric for comparison

See PVAL_ANALYSIS.md for ongoing investigation.

Usage::

    python dendrogram_analysis.py
"""

import sys
import warnings
from pathlib import Path
from typing import List, Optional

import numpy as np
import pandas as pd
import re
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from utils import (
    FP_NAMES, RECEPTORS, ALL_PATIENTS,
    UNTREATED_PATIENTS, HEALTHY_SAMPLES,
    setup_plot_style,
    get_patient_color,
    FONT_SIZES, DEFAULT_SAVE_DPI,
    load_track_fingerprints,
    results_base, output_dendrograms,
)
from matplotlib.patches import Patch

warnings.filterwarnings('ignore')

# ============================================================================
# PATHS  (automatically resolved from config.yaml or environment)
# ============================================================================
BASE_RESULTS = results_base()
OUTPUT_BASE  = output_dendrograms()

# ============================================================================
# CONFIGURATION
# ============================================================================

# Which analysis modes to run
RUN_ANALYSIS_A_H_ONLY    = False     # Paper default
RUN_ANALYSIS_A_H_NO_PVAL = True
RUN_STANDARD_ANALYSIS    = False     # All patients
RUN_ANALYSIS_NO_PVAL     = False

# Aggregation: 'mean', 'median', 'std', 'mean_median', 'mean_median_std'
AGGREGATION_MODE = 'median'

# Linkage
LINKAGE_METHOD = 'ward'
LINKAGE_METRIC = 'euclidean'


# ============================================================================
# HELPERS
# ============================================================================

def filter_patients_A_H_only(patient_ids: List[str]) -> List[str]:
    """Keep only untreated (A) and healthy (H) patients."""
    return [p for p in patient_ids
            if p.upper() in UNTREATED_PATIENTS or p.upper() in HEALTHY_SAMPLES]


def remove_zero_variance_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Remove columns with zero or near-zero variance (after scaling)."""
    variances = df.var()
    zero_var_cols = variances[variances < 1e-10].index.tolist()
    if zero_var_cols:
        print(f"    Removed {len(zero_var_cols)} zero-variance columns")
    return df.drop(columns=zero_var_cols)


# ============================================================================
# DATA PREPARATION
# ============================================================================

def load_and_prepare_track_data(
    analysis_folder: Path,
    patients_to_include: Optional[List[str]] = None,
) -> pd.DataFrame:
    """Load fingerprint data from *analysis_folder* and return a combined DF.

    NaN/Inf rows are removed by the shared ``load_track_fingerprints`` loader.
    If *patients_to_include* is given, only those patient IDs are kept.
    """
    return load_track_fingerprints(
        analysis_folder,
        include_patients=patients_to_include,
    )


def create_patient_metric_matrix(
    track_df: pd.DataFrame,
    aggregation: str = 'mean_median',
    include_pval: bool = True,
) -> pd.DataFrame:
    """Aggregate per patient; columns = fingerprint features stat(s).

    Parameters
    ----------
    aggregation : str
        One of 'mean', 'median', 'std', 'mean_median', 'mean_median_std'.
    include_pval : bool
        If False, drop any columns whose name contains 'pval' (case-insensitive).
    """
    feat = [c for c in FP_NAMES if c in track_df.columns]

    stat_funcs = {
        'mean': ['mean'], 'median': ['median'], 'std': ['std'],
        'mean_median': ['mean', 'median'],
        'mean_median_std': ['mean', 'median', 'std'],
    }[aggregation]

    agg_dict = {c: stat_funcs for c in feat}
    agg_df = track_df.groupby('patient_id').agg(agg_dict)
    agg_df.columns = ['_'.join(col) for col in agg_df.columns]
    agg_df = agg_df.reset_index().set_index('patient_id')

    if not include_pval:
        agg_df = agg_df[[c for c in agg_df.columns if 'pval' not in c.lower()]]

    return agg_df


# ============================================================================
# PLOTTING
# ============================================================================

def create_dendrogram_heatmap(
    matrix: pd.DataFrame,
    receptor: str,
    title_suffix: str,
    save_path: Path,
):
    """Ward-linkage dendrogram + heatmap (no mutation coloring)."""
    # Remove zero-variance columns first
    matrix = remove_zero_variance_columns(matrix)
    
    if matrix.empty or matrix.shape[1] == 0:
        print(f"  WARNING: No valid features remaining after variance filter")
        return
    
    # Standardise features for heatmap
    scaler = StandardScaler()
    scaled = pd.DataFrame(
        scaler.fit_transform(matrix),
        index=matrix.index, columns=matrix.columns,
    )

    # Add patient-row colors using the thesis patient palette
    patient_ids = list(scaled.index.astype(str))
    try:
        row_colors = [get_patient_color(pid) for pid in patient_ids]
    except Exception:
        row_colors = None

    # Prepare display column names: remove trailing '_median' from metrics,
    # convert underscores to spaces and capitalize first letter for readability.
    plot_df = scaled.copy()
    disp_cols = []
    # Strip common statistic suffixes (mean, median, std, mean_median, mean_median_std)
    stat_suffix_re = re.compile(r'_(mean|median|std|mean_median|mean_median_std)$', flags=re.I)
    for c in plot_df.columns:
        base = stat_suffix_re.sub('', c)
        disp = base.replace('_', ' ').strip().capitalize()
        disp_cols.append(disp)
    plot_df.columns = disp_cols

    g = sns.clustermap(
        plot_df, method=LINKAGE_METHOD, metric=LINKAGE_METRIC,
        col_cluster=True,
        figsize=(7, 7),
        cmap='RdBu_r', center=0, linewidths=0.5,
        linecolor='gray',
        cbar_pos=None,
    )

    g.ax_heatmap.set_xlabel('Features', fontsize=FONT_SIZES['label'])
    g.ax_heatmap.set_ylabel('Patients', fontsize=FONT_SIZES['label'])

    # Apply fontsize settings to tick labels and colorbar
    try:
        g.ax_heatmap.tick_params(axis='x', labelsize=FONT_SIZES.get('xtick', FONT_SIZES['label']))
        g.ax_heatmap.tick_params(axis='y', labelsize=FONT_SIZES.get('ytick', FONT_SIZES['label']))
    except Exception:
        pass

    try:
        if hasattr(g, 'cax') and g.cax is not None:
            g.cax.tick_params(labelsize=FONT_SIZES.get('xtick', FONT_SIZES['label']))
            # If colorbar has a label, set its fontsize
            if getattr(g.cax, 'yaxis', None) and getattr(g.cax.yaxis, 'label', None):
                g.cax.yaxis.label.set_size(FONT_SIZES.get('label', FONT_SIZES['xtick']))
    except Exception:
        pass

    # Remove figure-level title as requested and tighten layout
    g.fig.subplots_adjust(top=0.95)

    save_path.parent.mkdir(parents=True, exist_ok=True)
    g.savefig(save_path, dpi=DEFAULT_SAVE_DPI, bbox_inches='tight')
    plt.close('all')
    print(f"  Saved {save_path.name}")


# ============================================================================
# PER-RECEPTOR RUNNER
# ============================================================================

def run_dendrogram_analysis(
    receptor: str,
    patients: Optional[List[str]] = None,
    include_pval: bool = True,
    label: str = '',
):
    """Run dendrogram + heatmap for a single receptor."""
    analysis_folder = BASE_RESULTS / receptor
    tag = f"_{label}" if label else ""
    out = OUTPUT_BASE / receptor
    out.mkdir(parents=True, exist_ok=True)

    print(f"\n-- {receptor} dendrogram{tag} --")
    track_df = load_and_prepare_track_data(analysis_folder, patients)
    if track_df.empty:
        print("  No data")
        return

    matrix = create_patient_metric_matrix(
        track_df, aggregation=AGGREGATION_MODE, include_pval=include_pval,
    )
    if matrix.empty:
        print("  Empty matrix")
        return

    metric_label = AGGREGATION_MODE.replace('_', ' ')
    metric_label = metric_label[:1].upper() + metric_label[1:]
    title_suffix = f"({metric_label})"
    if not include_pval:
        title_suffix += " no-pval"
    if label:
        title_suffix += f" [{label}]"

    create_dendrogram_heatmap(
        matrix, receptor, title_suffix,
        save_path=out / f"dendrogram{tag}_{AGGREGATION_MODE}.svg",
    )


def run_combined_dendrogram_analysis(
    patients: Optional[List[str]] = None,
    include_pval: bool = True,
    label: str = '',
):
    """Combine all receptors into one matrix with receptor-prefixed features.
    
    Creates a matrix where each patient has columns like:
    FLT_Alpha_median, FLT_D_median, ..., TIM_Alpha_median, TIM_D_median, ...
    
    This preserves receptor-specific information instead of averaging across receptors.
    """
    tag = f"_{label}" if label else ""
    out = OUTPUT_BASE / "combined"
    out.mkdir(parents=True, exist_ok=True)

    print(f"\n-- Combined dendrogram{tag} --")
    
    # Load and aggregate per receptor, then merge by patient
    receptor_matrices = {}
    for rec in RECEPTORS:
        folder = BASE_RESULTS / rec
        try:
            df = load_and_prepare_track_data(folder, patients)
        except (FileNotFoundError, ValueError):
            continue
        if df.empty:
            continue
        
        # Create per-receptor aggregation
        matrix = create_patient_metric_matrix(
            df, aggregation=AGGREGATION_MODE, include_pval=include_pval,
        )
        if matrix.empty:
            continue
            
        # Prefix columns with receptor name
        matrix.columns = [f"{rec}_{col}" for col in matrix.columns]
        receptor_matrices[rec] = matrix
        print(f"    {rec}: {len(matrix)} patients, {matrix.shape[1]} features")

    if not receptor_matrices:
        print("  No data for any receptor")
        return
    
    # Merge all receptor matrices by patient ID (outer join to keep all patients)
    combined = None
    for rec, matrix in receptor_matrices.items():
        if combined is None:
            combined = matrix
        else:
            combined = combined.join(matrix, how='outer')
    
    if combined is None or combined.empty:
        print("  Empty combined matrix")
        return
    
    # Handle patients that don't have data for all receptors
    # Fill NaN with column median (more robust than mean for outliers)
    n_missing = combined.isna().sum().sum()
    if n_missing > 0:
        print(f"    Filling {n_missing} missing values with column median")
        combined = combined.fillna(combined.median())
    
    # Drop any remaining columns with all NaN
    combined = combined.dropna(axis=1, how='all')
    
    print(f"  Combined: {len(combined)} patients, {combined.shape[1]} features")

    metric_label = AGGREGATION_MODE.replace('_', ' ')
    metric_label = metric_label[:1].upper() + metric_label[1:]
    title_suffix = f"(all receptors, {metric_label})"
    if not include_pval:
        title_suffix += " no-pval"
    if label:
        title_suffix += f" [{label}]"

    create_dendrogram_heatmap(
        combined, "All Receptors", title_suffix,
        save_path=out / f"dendrogram_combined{tag}_{AGGREGATION_MODE}.svg",
    )


# ============================================================================
# MAIN
# ============================================================================

if __name__ == '__main__':
    setup_plot_style('paper')

    if RUN_ANALYSIS_A_H_ONLY:
        pts = filter_patients_A_H_only(ALL_PATIENTS)
        for rec in RECEPTORS:
            run_dendrogram_analysis(rec, patients=pts, include_pval=True, label='A_H')
        run_combined_dendrogram_analysis(patients=pts, include_pval=True, label='A_H')

    if RUN_ANALYSIS_A_H_NO_PVAL:
        pts = filter_patients_A_H_only(ALL_PATIENTS)
        for rec in RECEPTORS:
            run_dendrogram_analysis(rec, patients=pts, include_pval=False, label='A_H_nopval')
        run_combined_dendrogram_analysis(patients=pts, include_pval=False, label='A_H_nopval')

    if RUN_STANDARD_ANALYSIS:
        for rec in RECEPTORS:
            run_dendrogram_analysis(rec, patients=None, include_pval=True, label='all')
        run_combined_dendrogram_analysis(patients=None, include_pval=True, label='all')

    if RUN_ANALYSIS_NO_PVAL:
        for rec in RECEPTORS:
            run_dendrogram_analysis(rec, patients=None, include_pval=False, label='all_nopval')
        run_combined_dendrogram_analysis(patients=None, include_pval=False, label='all_nopval')

    print("\n[OK] Dendrogram analysis complete.")


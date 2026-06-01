"""
Cell-Line vs Patient UMAP Comparison
======================================
Creates UMAP plots comparing cell lines with untreated patients.
Uses tight-fitting ellipses around cell line and patient clusters.

Usage::

    python cellline_patient_comparison.py
"""

import sys
import warnings
from pathlib import Path
from typing import List, Optional

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
import umap

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from utils import (
    FP_NAMES, RECEPTORS,
    TREATED_PATIENTS, HEALTHY_SAMPLES, UNTREATED_PATIENTS,
    setup_plot_style, FONT_SIZES, DEFAULT_SAVE_DPI,
    load_track_fingerprints,
    results_base, cellline_results, output_cellline_comp,
)

warnings.filterwarnings('ignore')

# ============================================================================
# PATHS
# ============================================================================
PATIENT_RESULTS = results_base()
CELL_LINE_RESULTS = cellline_results()
OUTPUT_BASE = output_cellline_comp()

# ============================================================================
# CONFIG
# ============================================================================
CELL_LINES = ['HL60', 'Jurkat', 'KG1', 'THP1']
EXCLUDE_PATIENTS = list(TREATED_PATIENTS) + list(HEALTHY_SAMPLES)
UMAP_SEED = 42
N_NEIGHBORS = 50
MIN_DIST = 0.05


# ============================================================================
# DATA LOADING
# ============================================================================

def filter_constant_features(X_scaled: np.ndarray, feat_cols: list) -> tuple:
    """Remove features with zero variance (constant values across all samples).
    
    Parameters:
    -----------
    X_scaled : np.ndarray
        Scaled feature matrix
    feat_cols : list
        Original feature column names
        
    Returns:
    --------
    tuple : (X_filtered, filtered_cols) - filtered feature matrix and column names
    """
    # Compute variance for each feature
    variances = np.var(X_scaled, axis=0)
    
    # Identify non-constant features (variance > 0)
    non_const_mask = variances > 1e-10
    
    n_const = (~non_const_mask).sum()
    if n_const > 0:
        print(f"    Removing {n_const} constant-variance features")
        const_names = [feat_cols[i] for i, const in enumerate(~non_const_mask) if const]
        if const_names:
            print(f"      Features removed: {const_names[:5]}{'...' if len(const_names) > 5 else ''}")
    
    X_filtered = X_scaled[:, non_const_mask]
    filtered_cols = [feat_cols[i] for i, keep in enumerate(non_const_mask) if keep]
    
    return X_filtered, filtered_cols


def _load_cell_level_data(folder: Path, label_col: str, labels: List[str],
                          exclude: Optional[List[str]] = None) -> pd.DataFrame:
    """Load fingerprint CSVs via shared loader, compute mean/median/std per ROI (cell)."""
    try:
        tracks = load_track_fingerprints(
            folder,
            include_patients=labels,
            exclude_patients=exclude,
            label_col=label_col,
        )
    except (FileNotFoundError, ValueError):
        return pd.DataFrame()

    feat = [c for c in FP_NAMES if c in tracks.columns]
    if not feat:
        return pd.DataFrame()

    # Aggregate per ROI (cell) with mean, median, and std
    rows = []
    for (pid, roi), grp in tracks.groupby([label_col, 'roi_name']):
        row = {label_col: pid, 'roi': roi, 'n_tracks': len(grp)}
        
        # Calculate mean, median, std for each feature
        for col in feat:
            clean_values = grp[col].dropna()
            clean_values = clean_values[np.isfinite(clean_values)]
            
            if len(clean_values) > 0:
                row[f'{col}_mean'] = np.mean(clean_values)
                row[f'{col}_median'] = np.median(clean_values)
                row[f'{col}_std'] = np.std(clean_values)
            else:
                row[f'{col}_mean'] = np.nan
                row[f'{col}_median'] = np.nan
                row[f'{col}_std'] = np.nan
        
        rows.append(row)
    
    return pd.DataFrame(rows) if rows else pd.DataFrame()


# ============================================================================
# MAIN
# ============================================================================

def run_comparison():
    setup_plot_style('paper')

    patient_labels = list(UNTREATED_PATIENTS)

    for receptor in RECEPTORS:
        print(f"\n{'='*60}")
        print(f"  {receptor}")
        print(f"{'='*60}")
        out_dir = OUTPUT_BASE / receptor
        out_dir.mkdir(parents=True, exist_ok=True)

        # Patient cell-level data
        print(f"  Loading patients from: {PATIENT_RESULTS / receptor}")
        pat_df = _load_cell_level_data(
            PATIENT_RESULTS / receptor, 'group', patient_labels, exclude=EXCLUDE_PATIENTS,
        )
        print(f"  Loaded {len(pat_df)} patient ROIs")
        
        # Cell-line cell-level data
        cl_path = CELL_LINE_RESULTS / receptor
        print(f"  Loading cell lines from: {cl_path}")
        cl_df = _load_cell_level_data(
            cl_path if cl_path.exists() else CELL_LINE_RESULTS, 'group', CELL_LINES,
        )
        print(f"  Loaded {len(cl_df)} cell line ROIs")

        if pat_df.empty and cl_df.empty:
            print("  WARNING: No data for either patients or cell lines")
            continue

        combined = pd.concat([pat_df, cl_df], ignore_index=True)
        
        # Get all feature columns (mean, median, std variants)
        all_cols = [c for c in combined.columns 
                   if any(c.endswith(suffix) for suffix in ['_mean', '_median', '_std'])]
        
        # Filter to valid features (70% non-NaN and not all zeros)
        feat = []
        for col in all_cols:
            if col in combined.columns:
                col_data = combined[col]
                if pd.api.types.is_numeric_dtype(col_data):
                    # Check 70% non-NaN and at least some non-zero values
                    if col_data.notna().sum() / len(col_data) >= 0.7:
                        if not np.allclose(col_data.dropna().values, 0):
                            feat.append(col)
        
        print(f"  Using {len(feat)} valid features ({len(all_cols)} total)")

        # Drop rows with any remaining NaN/Inf after aggregation
        valid = np.isfinite(combined[feat].values).all(axis=1)
        n_dropped = (~valid).sum()
        if n_dropped > 0:
            print(f"  Dropped {n_dropped} ROIs with NaN/Inf after aggregation")
        combined = combined[valid].reset_index(drop=True)
        if combined.empty:
            print("  WARNING: No valid data after filtering")
            continue

        X = combined[feat].values

        scaler = StandardScaler()
        X_s = scaler.fit_transform(X)
        
        # Filter out constant-variance features before UMAP
        X_s_filtered, feat_filtered = filter_constant_features(X_s, feat)
        print(f"  After constant-feature filtering: {X_s_filtered.shape[1]} features")

        print(f"  Computing UMAP (n_neighbors={N_NEIGHBORS}, min_dist={MIN_DIST})...")
        reducer = umap.UMAP(n_neighbors=N_NEIGHBORS, min_dist=MIN_DIST,
                            n_components=2, random_state=UMAP_SEED, n_jobs=-1)
        emb = reducer.fit_transform(X_s_filtered)
        
        groups = combined['group'].values

        # – – Plot – –
        fig, ax = plt.subplots(figsize=(10, 10))  # Square figure
        
        # Define colors (from color_config: 2A for patients, 3A for cell lines)
        patient_color = '#E2BB60'   # Gold (2A)
        cellline_color = '#C2B2D6'  # Light purple (3A)
        
        # Create masks
        cellline_mask = np.isin(groups, [c.upper() for c in CELL_LINES])
        patient_mask = ~cellline_mask
        
        # Remove outliers for visualization (IQR-based on combined embedding)
        # This focuses the plot on the main clusters
        def remove_outliers_iqr(emb_data, mask, iqr_factor=1.5):
            """Remove outliers using IQR method on UMAP coordinates."""
            if not mask.any():
                return mask
            
            points = emb_data[mask]
            q1 = np.percentile(points, 25, axis=0)
            q3 = np.percentile(points, 75, axis=0)
            iqr = q3 - q1
            
            lower = q1 - iqr_factor * iqr
            upper = q3 + iqr_factor * iqr
            
            # Find which original indices are inliers
            inlier_local = np.all((points >= lower) & (points <= upper), axis=1)
            
            # Map back to original mask
            new_mask = mask.copy()
            original_indices = np.where(mask)[0]
            outlier_indices = original_indices[~inlier_local]
            new_mask[outlier_indices] = False
            
            return new_mask
        
        # Apply outlier removal to patients only (cell lines are typically well-clustered)
        patient_mask_clean = remove_outliers_iqr(emb, patient_mask, iqr_factor=1.5)
        n_outliers = patient_mask.sum() - patient_mask_clean.sum()
        if n_outliers > 0:
            print(f"  Removed {n_outliers} patient outliers for visualization")
        
        # Plot patients (cleaned)
        if patient_mask_clean.any():
            ax.scatter(emb[patient_mask_clean, 0], emb[patient_mask_clean, 1], 
                       c=patient_color, label='Patients',
                       s=80, alpha=0.7, marker='o', edgecolors='black', linewidth=0.5,
                       rasterized=True, zorder=3)
        
        # Plot cell lines
        if cellline_mask.any():
            ax.scatter(emb[cellline_mask, 0], emb[cellline_mask, 1], 
                       c=cellline_color, label='Cell Lines',
                       s=100, alpha=0.8, marker='D', edgecolors='black', linewidth=0.7,
                       rasterized=True, zorder=3)

        # Format plot - minimal: only UMAP 1 and UMAP 2 labels
        ax.set_xlabel('UMAP 1', fontsize=FONT_SIZES['label'], fontweight='bold')
        ax.set_ylabel('UMAP 2', fontsize=FONT_SIZES['label'], fontweight='bold')
        
        # Remove ticks and spines for clean look
        ax.set_xticks([])
        ax.set_yticks([])
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        ax.spines['left'].set_linewidth(1.5)
        ax.spines['bottom'].set_linewidth(1.5)
        
        # Ensure perfectly square axes with equal data range
        ax.set_aspect('equal', adjustable='box')
        ax.set_box_aspect(1)  # Force plot area to be square (1:1 pixel ratio)
        
        # Legend
        ax.legend(fontsize=FONT_SIZES['label'], loc='best', framealpha=0.95)
        
        plt.tight_layout()
        fig.savefig(out_dir / f"cellline_patient_umap_{receptor}.svg",
                    dpi=DEFAULT_SAVE_DPI, bbox_inches='tight')
        plt.close(fig)
        print(f"  OK: Saved {receptor}")

    print(f"\n{'='*60}")
    print(f"OK: Cell-line comparison complete -> {OUTPUT_BASE}")
    print(f"{'='*60}")


if __name__ == '__main__':
    run_comparison()

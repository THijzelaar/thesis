"""
Cell-Level Specialized UMAP Analysis
====================================

Creates specialized UMAP visualizations for cell-level data:
1. Untreated patients only (A patients)
2. Treated patients only (B patients)
3. Treated & Untreated patients combined (A and B together)
4. Treatment pairs (3A/B, 4A/B, 9A/B)
5. Cell lines vs all patients (untreated & treated with cell line zones marked)
6. Healthy vs directly paired untreated patients (2A/2H, 5A/5H, etc.)

Uses the same multi-level UMAP framework but focuses on cell-level aggregated data.
"""

import os
import re
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from utils import setup_plot_style
setup_plot_style('paper')
import seaborn as sns
from pathlib import Path
from sklearn.preprocessing import StandardScaler, RobustScaler
from sklearn.cluster import HDBSCAN
from scipy.spatial import distance
import umap
import sys

sys.path.append("../utils")
from color_config import get_patient_colormap, get_state_color, sort_patients_by_config_order
from data_loader import load_fingerprints_from_folder

# Import constants from utils.constants for consistency
from constants import (
from thesis.utils.visualization import setup_plot_style, FONT_SIZES
    FP_NAMES, TREATMENT_PAIRS, RECEPTORS, 
    TREATED_PATIENTS, UNTREATED_PATIENTS, HEALTHY_SAMPLES, ALL_PATIENTS, PATIENT_MUTATIONS
)

warnings.filterwarnings('ignore')
setup_plot_style('paper')

# ============================================================================
# CONFIGURATION
# ============================================================================

# Cell lines
CELL_LINES = ['HL60', 'Jurkat', 'KG1', 'THP1']

# Per-metric UMAP visualization (can be expensive with many metrics)
SAVE_PER_METRIC_UMAPS = False  # Set to True to save individual UMAPs colored by each metric


def load_cell_level_data(analysis_folder):
    """
    Load cell-level aggregated data from raw fingerprints in receptor folder structure.
    
    Fingerprints are located at:
    {analysis_folder}/{Patient_ID}/ROI*/ROI*_all_tracks_features.csv
    
    Parameters:
    -----------
    analysis_folder : str or Path
        Path to receptor folder containing patient subfolders
        
    Returns:
    --------
    pd.DataFrame : Cell-level data with patient_id column
    """
    analysis_path = Path(analysis_folder)
    
    print(f"Loading fingerprints from: {analysis_path}")
    
    # Load all fingerprints recursively from the receptor folder
    df = load_fingerprints_from_folder(analysis_path, recursive=True)
    
    if df is None or len(df) == 0:
        raise ValueError(f"No fingerprint data found in {analysis_path}")
    
    # Extract patient_id from source_path (which contains the parent directory of the file)
    # source_path format: .../Patient 1A/ROIspotsred_1_split or .../HL60/ROIspotsred_1_split
    if 'patient_id' not in df.columns:
        def extract_patient_id(source_path):
            """
            Extract patient ID from path. Matches format used in treatment_comparison_analysis.py
            Handles:
            - "Patient 1A" -> "1A"
            - "Patient 10B" -> "10B"
            - "Patient 2H" -> "2H" (healthy samples)
            - "HL60" -> "HL60"
            """
            path_parts = str(source_path).replace('\\', '/').split('/')
            
            # First priority: "Patient" folders containing a patient ID (1A, 2A, 3B, 2H, etc)
            for i, part in enumerate(reversed(path_parts)):
                if 'Patient' in part:
                    # Extract the patient ID from the part after "Patient"
                    # Handles both "Patient 1A", "Patient_1A", "Patient 2H" formats
                    match = re.search(r'(\d+[ABH])', part)
                    if match:
                        return match.group(1)
                    # Fallback: just clean "Patient" from the name
                    return part.replace('Patient', '').strip()
            
            # Second priority: cell line names (cell line data)
            for cell_line in CELL_LINES:
                for part in reversed(path_parts):
                    if cell_line.lower() in part.lower():
                        return cell_line
            
            # Fallback: return last meaningful path part
            if len(path_parts) >= 3:
                return path_parts[-3]
            return 'Unknown'
        
        # Try to extract from source_path column if it exists (matches multi-level UMAP and treatment_comparison_analysis)
        if 'source_path' in df.columns:
            df['patient_id'] = df['source_path'].apply(extract_patient_id)
            print(f"  ✓ Extracted patient_ids from source_path")
        elif 'file_path' in df.columns:
            df['patient_id'] = df['file_path'].apply(extract_patient_id)
            print(f"  ✓ Extracted patient_ids from file_path")
        else:
            # Create placeholder patient_id column
            df['patient_id'] = 'Unknown'
            print(f"  ⚠️  Warning: Could not extract patient_id from path")
    
    print(f"✓ Loaded fingerprints: {len(df)} tracks from {df['patient_id'].nunique()} unique patients")
    print(f"  Patients found: {sorted(df['patient_id'].unique())}")
    
    # Debug: Check if healthy samples are present
    healthy_in_data = [pid for pid in df['patient_id'].unique() if 'H' in str(pid)]
    if healthy_in_data:
        print(f"  ✓ Healthy samples detected: {sorted(healthy_in_data)}")
    
    return df


def compute_cell_level_umap(df, feature_cols=None, n_neighbors=50, min_dist=0.05, random_state=42, scaling_method='standard'):
    """
    Compute UMAP coordinates for cell-level data with proper preprocessing.
    Matches multi-level UMAP preprocessing exactly.
    
    Importantly: Scaling and zero-column removal are done on THIS specific dataset,
    not globally. This ensures optimal preprocessing for each UMAP comparison.
    
    Parameters:
    -----------
    df : pd.DataFrame
        Cell-level fingerprint data with aggregated features (_mean, _median, _std suffixes)
    feature_cols : list, optional
        List of feature columns to use. If None, uses _mean columns
    n_neighbors : int
        UMAP n_neighbors parameter
    min_dist : float
        UMAP min_dist parameter
    random_state : int
        Random seed
    scaling_method : str
        Scaling method: 'standard', 'quantile', or 'robust'
        
    Returns:
    --------
    tuple : (X_umap, df_clean, scaler, X_scaled) - UMAP coords, cleaned df, scaler, scaled features
    """
    df_copy = df.copy()
    
    if feature_cols is None:
        # For cell-level data with _mean, _median, _std, use ALL aggregated features (matching multi_level_umap_analysis)
        feature_cols = [col for col in df_copy.columns 
                       if any(col.endswith(suffix) for suffix in ['_mean', '_median', '_std'])]
    
    print(f"Computing UMAP on {len(feature_cols)} features using {len(df_copy)} cells...")
    
    # Filter to valid features with 70% non-NaN values (matching multi-level UMAP)
    valid_features = []
    for col in feature_cols:
        if col in df_copy.columns:
            col_data = df_copy[col]
            if pd.api.types.is_numeric_dtype(col_data):
                # Keep features with at least 70% non-NaN values
                if col_data.notna().sum() / len(col_data) >= 0.7:
                    valid_features.append(col)
    
    print(f"Using {len(valid_features)} valid features (70% non-NaN threshold)")
    
    # Extract features
    X = df_copy[valid_features].copy()
    
    # Step 1: Replace infinity with NaN FIRST (from multi_level_umap_analysis)
    X = X.replace([np.inf, -np.inf], np.nan)
    
    # Step 2: Handle NaN values - fill with median per column (matching multi_level_umap_analysis)
    for col in X.columns:
        n_nan = X[col].isna().sum()
        if n_nan > 0:
            X[col] = X[col].fillna(X[col].median())
    
    X_clean = X.select_dtypes(include=[np.number])
    
    # Step 4: Remove rows with any remaining non-finite values
    initial_rows = len(X_clean)
    row_finite_mask = np.isfinite(X_clean).all(axis=1)
    X_clean = X_clean.loc[row_finite_mask, :]
    removed_rows = initial_rows - len(X_clean)
    if removed_rows > 0:
        print(f"  Removed {removed_rows} rows with non-finite values")
    
    # Step 5: Remove columns with any remaining non-finite values
    finite_mask = np.isfinite(X_clean).all(axis=0)
    removed_cols = list(X_clean.columns[~finite_mask])
    if len(removed_cols) > 0:
        print(f"  Removed {len(removed_cols)} columns with non-finite values")
    X_clean = X_clean.loc[:, finite_mask]
    
    # Step 6: Remove zero-variance columns (from multi_level_umap_analysis)
    print(f"Removing zero-variance columns...")
    non_zero_var_mask = X_clean.var(numeric_only=True) > 1e-10
    zero_var_cols = list(X_clean.columns[~non_zero_var_mask])
    if len(zero_var_cols) > 0:
        print(f"  Removed {len(zero_var_cols)} zero-variance columns")
    X_clean = X_clean.loc[:, non_zero_var_mask]
    
    # Update df_clean to match X_clean rows
    df_clean = df_copy.loc[X_clean.index].copy()
    
    print(f"Data shape after cleaning: {X_clean.shape}")
    
    # Apply selected scaling method (matching multi-level UMAP)
    if scaling_method == 'standard':
        print("Using StandardScaler (z-score normalization)")
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X_clean)
    elif scaling_method == 'quantile':
        print("Using QuantileTransformer (uniform distribution)")
        from sklearn.preprocessing import QuantileTransformer
        scaler = QuantileTransformer(output_distribution='uniform', random_state=42)
        X_scaled = scaler.fit_transform(X_clean)
    elif scaling_method == 'robust':
        print("Using RobustScaler (less sensitive to outliers - uses IQR)")
        from sklearn.preprocessing import RobustScaler
        scaler = RobustScaler()
        X_scaled = scaler.fit_transform(X_clean)
    else:
        raise ValueError(f"Unknown scaling_method: {scaling_method}")
    
    # Ensure X_scaled is a numpy array
    if not isinstance(X_scaled, np.ndarray):
        X_scaled = X_scaled.values
    
    print(f"  ✓ Data prepared: {X_scaled.shape[0]} samples, {X_scaled.shape[1]} features")
    
    # Debug: Check scaled data
    print(f"\n  Scaled Data Debug (before UMAP):")
    print(f"    Shape: {X_scaled.shape}")
    print(f"    Dtype: {X_scaled.dtype}")
    print(f"    Finite values: {np.sum(np.isfinite(X_scaled))}/{np.prod(X_scaled.shape)}")
    print(f"    Range: [{X_scaled.min():.4f}, {X_scaled.max():.4f}]")
    print(f"    Mean: {X_scaled.mean():.4f}, Std: {X_scaled.std():.4f}")
    print(f"    First row: {X_scaled[0, :3] if X_scaled.shape[1] >= 3 else X_scaled[0, :]}")
    print(f"    Last row: {X_scaled[-1, :3] if X_scaled.shape[1] >= 3 else X_scaled[-1, :]}")
    
    # Compute UMAP
    print(f"\n  Computing UMAP (n_neighbors={n_neighbors}, min_dist={min_dist}, low_memory=False)...")
    umap_reducer = umap.UMAP(
        n_neighbors=n_neighbors,
        min_dist=min_dist,
        n_components=2,
        random_state=random_state,
        metric='euclidean',
        low_memory=False,
        verbose=False,
        n_jobs=-1
    )
    X_umap = umap_reducer.fit_transform(X_scaled)
    
    print(f"  ✓ UMAP computed")
    
    # Debug: Check UMAP output
    print(f"\n  UMAP Output Debug:")
    print(f"    Shape: {X_umap.shape}")
    print(f"    Data type: {X_umap.dtype}")
    print(f"    Finite values: {np.sum(np.isfinite(X_umap))}/{np.prod(X_umap.shape)}")
    if np.prod(X_umap.shape) > 0:
        print(f"    UMAP 1 range: [{X_umap[:, 0].min():.4f}, {X_umap[:, 0].max():.4f}]")
        print(f"    UMAP 2 range: [{X_umap[:, 1].min():.4f}, {X_umap[:, 1].max():.4f}]")
        print(f"    UMAP 1 std: {X_umap[:, 0].std():.4f}")
        print(f"    UMAP 2 std: {X_umap[:, 1].std():.4f}")
        unique_vals_1 = len(np.unique(np.round(X_umap[:, 0], 6)))
        unique_vals_2 = len(np.unique(np.round(X_umap[:, 1], 6)))
        print(f"    Unique UMAP 1 values: {unique_vals_1}")
        print(f"    Unique UMAP 2 values: {unique_vals_2}")
    
    return X_umap, df_clean, scaler, X_scaled


def create_cell_level_data(df):
    """
    Aggregate track-level data to cell level with mean, median, and std statistics.
    Matches the multi-level UMAP preprocessing exactly.
    
    Parameters:
    -----------
    df : pd.DataFrame
        Track-level fingerprint data with 'cell_id' and 'patient_id' columns
        
    Returns:
    --------
    pd.DataFrame : Cell-level aggregated data with _mean, _median, _std suffixes
    """
    # Extract cell_id and cell_name from source_path if not already present
    if 'cell_id' not in df.columns:
        def extract_cell_id(source_path):
            # source_path format: .../Patient 1A/ROIspotsred_1_split or .../HL60/ROIspotsred_1_split
            # We want to extract "ROIspotsred_1_split" as the cell/ROI identifier
            path_parts = str(source_path).replace('\\', '/').split('/')
            for part in reversed(path_parts):
                if 'ROI' in part or 'roi' in part.lower():
                    return part.strip()
            return 'Unknown'
        
        if 'source_path' in df.columns:
            df['cell_id'] = df['source_path'].apply(extract_cell_id)
        else:
            # Fallback: use row index if no source_path
            df['cell_id'] = df.index
    
    # Add cell_name column if not present (matches multi_level_umap_analysis approach)
    if 'cell_name' not in df.columns:
        if 'source_path' in df.columns:
            def extract_cell_name(source_path):
                # Extract the file name without the '_all_tracks_features.csv' suffix
                path_parts = str(source_path).replace('\\', '/').split('/')
                # Get the last part and remove known suffixes
                name = path_parts[-1] if path_parts else 'Unknown'
                name = name.replace('_all_tracks_features.csv', '').replace('_all_tracks_features', '').replace('_features.csv', '')
                return name if name else 'Unknown'
            
            df['cell_name'] = df['source_path'].apply(extract_cell_name)
        else:
            df['cell_name'] = df['cell_id']
    
    print(f"Aggregating {len(df)} tracks to cell level...")
    
    feature_cols = [col for col in FP_NAMES if col in df.columns]
    
    print(f"Aggregating {len(feature_cols)} features for {df['patient_id'].nunique()} patients")
    
    # Group by patient and cell (ROI) and calculate statistics
    cell_data = []
    
    for (patient_id, cell_id), group in df.groupby(['patient_id', 'cell_id']):
        cell_stats = {
            'patient_id': patient_id,
            'cell_id': cell_id,
            'cell_name': group['cell_name'].iloc[0] if 'cell_name' in group.columns and len(group) > 0 else cell_id,
            'n_tracks': len(group)
        }
        
        # Calculate mean, median, std for each feature
        for col in feature_cols:
            clean_values = group[col].dropna()
            clean_values = clean_values[np.isfinite(clean_values)]
            
            if len(clean_values) > 0:
                cell_stats[f'{col}_mean'] = float(clean_values.mean())
                cell_stats[f'{col}_median'] = float(clean_values.median())
                cell_stats[f'{col}_std'] = float(clean_values.std()) if len(clean_values) > 1 else 0.0
            else:
                cell_stats[f'{col}_mean'] = np.nan
                cell_stats[f'{col}_median'] = np.nan
                cell_stats[f'{col}_std'] = np.nan
        
        cell_data.append(cell_stats)
    
    df_cells = pd.DataFrame(cell_data)
    
    # Remove all-zero columns
    print("Checking for all-zero columns in cell-level data...")
    aggregated_cols = [col for col in df_cells.columns if any(col.endswith(suffix) for suffix in ['_mean', '_median', '_std'])]
    
    non_zero_cols = []
    for col in aggregated_cols:
        col_data = df_cells[col].values
        if np.any(col_data != 0):
            non_zero_cols.append(col)
        else:
            print(f"  Removing all-zero column: {col}")
    
    # Keep metadata columns and non-zero aggregated columns
    metadata_cols = ['patient_id', 'cell_id', 'cell_name', 'n_tracks']
    cols_to_keep = [col for col in metadata_cols if col in df_cells.columns] + non_zero_cols
    df_cells = df_cells[cols_to_keep]
    
    print(f"✓ Created cell-level data: {len(df_cells)} cells from {df_cells['patient_id'].nunique()} patients")
    print(f"  Kept {len(non_zero_cols)} non-zero aggregated features")
    
    return df_cells


def create_umap_plot_with_zones(X_umap, df, title, output_file, 
                                patient_ids=None, cellline_ids=None,
                                highlight_pairs=None, zone_type=None):
    """
    Create UMAP plot with optional zone circles around cell lines and patients.
    
    Parameters:
    -----------
    X_umap : np.ndarray
        UMAP coordinates (n_samples, 2)
    df : pd.DataFrame
        DataFrame with cell data and 'patient_id' column
    title : str
        Plot title
    output_file : Path
        Output file path
    patient_ids : list, optional
        List of patient IDs to include
    cellline_ids : list, optional
        List of cell line IDs to include (not used for this, but kept for compatibility)
    highlight_pairs : list, optional
        List of (untreated, treated) patient pairs to highlight
    zone_type : str, optional
        'patient_zones', 'cellline_zones', or 'mixed' for different zone styles
    """
    
    fig, ax = plt.subplots(figsize=(12, 10))
    
    # Filter data if patient_ids specified
    if patient_ids is not None:
        mask = df['patient_id'].isin(patient_ids)
        X_plot = X_umap[mask]
        df_plot = df[mask].copy()
    else:
        X_plot = X_umap
        df_plot = df.copy()
    
    # Get unique patients in plot
    unique_patients = sorted(df_plot['patient_id'].unique())
    
    # Use proper patient ordering from constants (not alphabetical string sort)
    unique_patients = sort_patients_by_config_order(unique_patients)
    
    # Create color map
    color_map = get_patient_colormap(unique_patients)
    
    # Plot each patient's cells
    for patient_id in unique_patients:
        patient_mask = df_plot['patient_id'] == patient_id
        color = color_map[patient_id]
        
        # Determine marker style
        if patient_id.endswith('A'):
            marker = 'o'  # Circle for untreated
        elif patient_id.endswith('B'):
            marker = 's'  # Square for treated
        elif patient_id.endswith('H'):
            marker = '^'  # Triangle for healthy
        else:
            marker = '^'  # Triangle for cell lines
        
        ax.scatter(
            X_plot[patient_mask, 0],
            X_plot[patient_mask, 1],
            c=[color],
            label=f"{patient_id}",
            alpha=0.7,
            s=80,
            marker=marker,
            edgecolors='black',
            linewidth=0.5,
            rasterized=True
        )
    
    # Add zone circles if requested
    if zone_type == 'patient_zones':
        _add_patient_zones(X_plot, df_plot, ax)
    elif zone_type == 'cellline_zones':
        _add_cellline_zones(X_plot, df_plot, ax)
    elif zone_type == 'mixed':
        # For mixed mode with both patients and cell lines, use best-fit ellipses
        if 'cell_line' in str(output_file).lower() or any(df_plot['patient_id'].isin(CELL_LINES)):
            _add_patient_cellline_ellipses(X_plot, df_plot, ax)
        else:
            _add_patient_zones(X_plot, df_plot, ax)
            _add_cellline_zones(X_plot, df_plot, ax)
    
    ax.set_title(title, fontsize=FONT_SIZES['annotation'], fontweight='bold')
    ax.set_xlabel('UMAP 1', fontsize=FONT_SIZES['label'], fontweight='bold')
    ax.set_ylabel('UMAP 2', fontsize=FONT_SIZES['label'], fontweight='bold')
    ax.set_aspect('equal', adjustable='datalim')
    ax.set_xticks([])
    ax.set_yticks([])
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.spines['left'].set_linewidth(1.5)
    ax.spines['bottom'].set_linewidth(1.5)
    
    ax.legend(fontsize=FONT_SIZES['tick'], loc='best', framealpha=0.9, ncol=2)
    ax.grid(True, alpha=0.2, linestyle='--')
    
    plt.tight_layout()
    plt.savefig(output_file, format='svg', dpi=300, bbox_inches='tight')
    plt.close()


def create_per_metric_umap_plots(X_umap, df, output_dir, analysis_name):
    """
    Create individual UMAP plots colored by each metric value.
    Shows how individual features influence the UMAP layout.
    
    Parameters:
    -----------
    X_umap : np.ndarray
        UMAP coordinates (n_samples, 2)
    df : pd.DataFrame
        DataFrame with cell data and feature columns
    output_dir : Path
        Output directory for per-metric plots
    analysis_name : str
        Name of the analysis (for subdirectory naming)
    """
    if not SAVE_PER_METRIC_UMAPS:
        return
    
    output_dir = Path(output_dir)
    per_metric_dir = output_dir / 'per_metric_umaps'
    per_metric_dir.mkdir(parents=True, exist_ok=True)
    
    # Get all feature columns (_mean, _median, _std)
    feature_cols = [col for col in df.columns 
                   if any(col.endswith(suffix) for suffix in ['_mean', '_median', '_std'])]
    
    print(f"\n  Creating {len(feature_cols)} per-metric UMAP visualizations...")
    
    for feature_col in feature_cols:
        # Skip if column not in data or all NaN
        if feature_col not in df.columns or df[feature_col].isna().all():
            continue
        
        # Get values without normalization - use actual metric values
        values = df[feature_col].fillna(df[feature_col].median())
        
        fig, ax = plt.subplots(figsize=(10, 10))
        
        scatter = ax.scatter(
            X_umap[:, 0],
            X_umap[:, 1],
            c=values,  # Use actual values, not normalized
            cmap='viridis',
            alpha=0.7,
            s=60,
            edgecolors='black',
            linewidth=0.5,
            rasterized=True
        )
        
        # Add colorbar
        cbar = plt.colorbar(scatter, ax=ax, label='Metric Value')
        
        ax.set_title(f'{analysis_name} - {feature_col}', fontsize=FONT_SIZES['subtitle'], fontweight='bold')
        ax.set_xlabel('UMAP 1', fontsize=FONT_SIZES['label'], fontweight='bold')
        ax.set_ylabel('UMAP 2', fontsize=FONT_SIZES['label'], fontweight='bold')
        ax.set_aspect('equal', adjustable='datalim')
        ax.set_xticks([])
        ax.set_yticks([])
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        ax.spines['left'].set_linewidth(1.5)
        ax.spines['bottom'].set_linewidth(1.5)
        ax.grid(True, alpha=0.2, linestyle='--')
        
        plt.tight_layout()
        
        # Save file
        safe_feature_name = feature_col.replace('/', '_').replace('\\', '_').replace(' ', '_')
        output_file = per_metric_dir / f'{safe_feature_name}.svg'
        plt.savefig(output_file, format='svg', dpi=300, bbox_inches='tight')
        plt.close()
    
    if SAVE_PER_METRIC_UMAPS:
        print(f"  ✓ Saved {len(feature_cols)} per-metric UMAP plots to {per_metric_dir}")


def create_mutation_burden_plot(X_umap, df, output_dir, analysis_name):
    """
    Create a mutation burden UMAP plot showing mutation count per patient as a heatmap.
    Uses viridis colormap to visualize mutation burden across UMAP space.
    
    Each cell is colored by the mutation burden of its patient.
    Higher mutation counts = brighter colors in viridis (yellow), 
    Lower mutation counts = darker colors (purple).
    
    Parameters:
    -----------
    X_umap : np.ndarray
        UMAP coordinates of shape (n_cells, 2)
    df : pd.DataFrame
        DataFrame with 'patient_id' column for each cell
    output_dir : Path
        Output directory for the plot
    analysis_name : str
        Name of the analysis (for plot title)
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Map mutation count to each cell based on patient_id
    df_copy = df.copy()
    
    # Get mutation counts from PATIENT_MUTATIONS dictionary
    mutation_counts = []
    for patient_id in df_copy['patient_id']:
        # Get mutation info, default to empty list if not found
        mut_info = PATIENT_MUTATIONS.get(patient_id, [])
        
        # Handle both list of mutations and numeric counts
        if isinstance(mut_info, list):
            # If it's a list, count the number of mutations
            mut_count = len(mut_info)
        elif isinstance(mut_info, (int, float)):
            # If it's already numeric, use it directly
            mut_count = mut_info
        else:
            # Default to 0 for unknown types
            mut_count = 0
        
        mutation_counts.append(mut_count)
    
    df_copy['mutation_count'] = mutation_counts
    
    # Create the UMAP plot with viridis heatmap
    fig, ax = plt.subplots(figsize=(12, 10))
    
    # Plot cells with mutation count as color
    scatter = ax.scatter(
        X_umap[:, 0],
        X_umap[:, 1],
        c=df_copy['mutation_count'].values,
        cmap='viridis',
        s=80,
        alpha=0.7,
        edgecolors='black',
        linewidth=0.5,
        rasterized=True
    )
    
    # Add colorbar
    cbar = plt.colorbar(scatter, ax=ax, label='Mutation Count')
    cbar.ax.set_ylabel('Mutation Count', fontsize=FONT_SIZES['label'], fontweight='bold')
    
    ax.set_title(f'{analysis_name} - Mutation Burden', fontsize=FONT_SIZES['annotation'], fontweight='bold')
    ax.set_xlabel('UMAP 1', fontsize=FONT_SIZES['label'], fontweight='bold')
    ax.set_ylabel('UMAP 2', fontsize=FONT_SIZES['label'], fontweight='bold')
    ax.set_aspect('equal', adjustable='datalim')
    ax.set_xticks([])
    ax.set_yticks([])
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.spines['left'].set_linewidth(1.5)
    ax.spines['bottom'].set_linewidth(1.5)
    ax.grid(True, alpha=0.2, linestyle='--')
    
    plt.tight_layout()
    
    # Save plot
    output_file = output_dir / 'mutation_burden_umap.svg'
    plt.savefig(output_file, format='svg', dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"✓ Saved mutation burden UMAP: {output_file.name}")


def _add_patient_zones(X_plot, df_plot, ax):
    """Add dashed circles around patient groups."""
    from matplotlib.patches import Circle
    
    unique_patients = df_plot['patient_id'].unique()
    
    for patient_id in unique_patients:
        patient_mask = df_plot['patient_id'] == patient_id
        patient_points = X_plot[patient_mask]
        
        if len(patient_points) > 0:
            # Calculate convex hull and center
            center = patient_points.mean(axis=0)
            distances = np.sqrt((patient_points - center).sum(axis=1)**2).mean()
            radius = distances * 1.5  # Add 50% margin
            
            # Draw dashed circle
            circle = Circle(center, radius, fill=False, edgecolor='gray', 
                          linestyle='--', linewidth=1.5, alpha=0.5)
            ax.add_patch(circle)


def _fit_ellipse_to_points(points):
    """
    Fit a best-fit ellipse to a set of 2D points with robust outlier handling.
    Uses median-based centering and trimmed covariance to minimize influence of outliers
    (e.g., cell line cells drifting to patient region or vice versa).
    
    Parameters:
    -----------
    points : np.ndarray
        Array of shape (n_points, 2) containing 2D points
        
    Returns:
    --------
    tuple : (center, width, height, angle) for the ellipse
    """
    from matplotlib.patches import Ellipse
    
    if len(points) < 3:
        # Not enough points to fit an ellipse, return minimum bounding box
        x_min, y_min = points.min(axis=0)
        x_max, y_max = points.max(axis=0)
        center = ((x_min + x_max) / 2, (y_min + y_max) / 2)
        width = x_max - x_min
        height = y_max - y_min
        return center, width, height, 0
    
    # ROBUST CENTERING: Use median instead of mean
    # Median is more resistant to outliers
    median_x = np.median(points[:, 0])
    median_y = np.median(points[:, 1])
    
    # Center the points relative to median
    centered = points - [median_x, median_y]
    
    # OUTLIER TRIMMING: Remove points beyond 3 MAD (Median Absolute Deviation)
    # This removes extreme outliers while preserving the core distribution
    mad_x = np.median(np.abs(centered[:, 0]))
    mad_y = np.median(np.abs(centered[:, 1]))
    
    # Avoid division by zero
    if mad_x == 0:
        mad_x = 1e-6
    if mad_y == 0:
        mad_y = 1e-6
    
    # Keep points within 3 MAD (approximately 99.7% of normally distributed data)
    inlier_mask = (
        (np.abs(centered[:, 0]) <= 3 * mad_x) & 
        (np.abs(centered[:, 1]) <= 3 * mad_y)
    )
    
    # Use inliers if we have at least 3 points, otherwise use all points
    if np.sum(inlier_mask) >= 3:
        centered_filtered = centered[inlier_mask]
        n_removed = len(centered) - np.sum(inlier_mask)
        if n_removed > 0:
            pass  # Silently remove outliers
    else:
        centered_filtered = centered
    
    # Calculate covariance matrix on (possibly filtered) data
    cov = np.cov(centered_filtered.T)
    
    # Handle edge case of singular covariance matrix
    if np.isscalar(cov) or cov.shape != (2, 2):
        cov = np.eye(2)
    
    # Calculate eigenvalues and eigenvectors
    eigenvalues, eigenvectors = np.linalg.eig(cov)
    
    # Ensure eigenvalues are positive (handle numerical issues)
    eigenvalues = np.abs(eigenvalues)
    
    # Sort by eigenvalue (largest first)
    idx = eigenvalues.argsort()[::-1]
    eigenvalues = eigenvalues[idx]
    eigenvectors = eigenvectors[:, idx]
    
    # Width and height of ellipse (using 2.8 for looser fit that encompasses all points)
    # Account for filtered data - if we removed outliers, adjust slightly
    confidence_factor = 2.8
    if np.sum(inlier_mask) < len(centered):
        # We removed some outliers, increase ellipse size slightly to account for removed points
        confidence_factor *= 1.2
    
    # Add additional padding to ensure all points are encompassed
    confidence_factor *= 1.15
    
    width = 2 * confidence_factor * np.sqrt(max(eigenvalues[0], 1e-6))
    height = 2 * confidence_factor * np.sqrt(max(eigenvalues[1], 1e-6))
    
    # Angle of ellipse
    angle = np.degrees(np.arctan2(eigenvectors[1, 0], eigenvectors[0, 0]))
    
    return (median_x, median_y), width, height, angle


def _add_patient_cellline_ellipses(X_plot, df_plot, ax):
    """
    Add best-fit ellipses around patient and cell line groups.
    One blue ellipse for all patients, one red for all cell lines.
    
    Parameters:
    -----------
    X_plot : np.ndarray
        UMAP coordinates of shape (n_cells, 2)
    df_plot : pd.DataFrame
        DataFrame with 'patient_id' column
    ax : matplotlib.axes.Axes
        Axes to plot on
    """
    from matplotlib.patches import Ellipse
    
    # Identify patient and cell line points
    cellline_mask = df_plot['patient_id'].isin(CELL_LINES)
    patient_mask = ~cellline_mask
    
    patient_points = X_plot[patient_mask]
    cellline_points = X_plot[cellline_mask]
    
    # Fit ellipses
    if len(patient_points) > 0:
        center_p, width_p, height_p, angle_p = _fit_ellipse_to_points(patient_points)
        ellipse_p = Ellipse(
            center_p, width_p, height_p, angle=angle_p,
            fill=False, edgecolor='blue', linewidth=2.5, alpha=0.7, linestyle='-'
        )
        ax.add_patch(ellipse_p)
        
        # Add label "Patients"
        label_x = center_p[0]
        label_y = center_p[1] + height_p / 2 + 0.5
        ax.text(label_x, label_y, 'Patients', 
               fontsize=FONT_SIZES['label'], fontweight='bold', color='blue', alpha=0.8,
               ha='center', bbox=dict(boxstyle='round,pad=0.3', facecolor='white', alpha=0.7))
    
    if len(cellline_points) > 0:
        center_c, width_c, height_c, angle_c = _fit_ellipse_to_points(cellline_points)
        ellipse_c = Ellipse(
            center_c, width_c, height_c, angle=angle_c,
            fill=False, edgecolor='red', linewidth=2.5, alpha=0.7, linestyle='-'
        )
        ax.add_patch(ellipse_c)
        
        # Add label "Cell lines"
        label_x = center_c[0]
        label_y = center_c[1] + height_c / 2 + 0.5
        ax.text(label_x, label_y, 'Cell lines', 
               fontsize=FONT_SIZES['label'], fontweight='bold', color='red', alpha=0.8,
               ha='center', bbox=dict(boxstyle='round,pad=0.3', facecolor='white', alpha=0.7))


def _add_cellline_zones(X_plot, df_plot, ax):
    """Add dotted rectangles around cell line groups."""
    from matplotlib.patches import Rectangle
    
    cellline_patients = [pid for pid in df_plot['patient_id'].unique() 
                        if pid in CELL_LINES]
    
    if cellline_patients:
        cellline_mask = df_plot['patient_id'].isin(cellline_patients)
        cellline_points = X_plot[cellline_mask]
        
        if len(cellline_points) > 0:
            # Calculate bounding box
            x_min, y_min = cellline_points.min(axis=0)
            x_max, y_max = cellline_points.max(axis=0)
            
            # Add margin
            margin = (x_max - x_min) * 0.1
            x_min -= margin
            x_max += margin
            y_min -= margin
            y_max += margin
            
            # Draw dotted rectangle
            rect = Rectangle((x_min, y_min), x_max - x_min, y_max - y_min,
                           fill=False, edgecolor='red', linestyle=':', 
                           linewidth=2, alpha=0.7)
            ax.add_patch(rect)
            
            # Add label
            ax.text(x_min, y_max + (y_max - y_min) * 0.05, 'CELL LINE ZONE',
                   fontsize=FONT_SIZES['tick'], fontweight='bold', color='red', alpha=0.7)


def create_untreated_only_umap(df, output_dir):
    """Create UMAP plot for untreated (A) patients only."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    print("\n" + "="*80)
    print("UNTREATED PATIENTS ONLY (A PATIENTS)")
    print("="*80)
    
    # Filter to A patients only
    a_patients = [pid for pid in df['patient_id'].unique() if pid.endswith('A')]
    df_a = df[df['patient_id'].isin(a_patients)].copy()
    
    print(f"Patients: {sorted(a_patients)}")
    print(f"Cells: {len(df_a)}")
    
    if len(df_a) > 0:
        # Recompute UMAP for untreated-only data
        print("Computing UMAP for untreated patients...")
        # Use adaptive n_neighbors based on data size (matching multi_level_umap_analysis)
        n_neighbors_adaptive = min(50, max(15, len(df_a) // 10))
        X_umap, df_a_clean, scaler, X_scaled = compute_cell_level_umap(df_a, n_neighbors=n_neighbors_adaptive)
        df_a = df_a_clean.copy()
        df_a['umap_1'] = X_umap[:, 0]
        df_a['umap_2'] = X_umap[:, 1]
        
        # Extract UMAP coordinates
        X_umap = df_a[['umap_1', 'umap_2']].values
        
        create_umap_plot_with_zones(
            X_umap, df_a,
            'Untreated Patients (A) - Cell Level UMAP',
            output_dir / 'untreated_patients_umap.svg',
            patient_ids=a_patients,
            zone_type=None  # No zones for patient-only plots
        )
        print(f"✓ Saved: untreated_patients_umap.svg")
        
        # Create per-metric UMAP plots if enabled
        create_per_metric_umap_plots(X_umap, df_a, output_dir, "Untreated Patients")
        
        # Create mutation burden plot
        create_mutation_burden_plot(X_umap, df_a, output_dir, "Untreated Patients")
    else:
        print("✗ No A patients found in data")


def create_treated_only_umap(df, output_dir):
    """Create UMAP plot for treated (B) patients only."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    print("\n" + "="*80)
    print("TREATED PATIENTS ONLY (B PATIENTS)")
    print("="*80)
    
    # Filter to B patients only
    b_patients = [pid for pid in df['patient_id'].unique() if pid.endswith('B')]
    df_b = df[df['patient_id'].isin(b_patients)].copy()
    
    print(f"Patients: {sorted(b_patients)}")
    print(f"Cells: {len(df_b)}")
    
    if len(df_b) > 0:
        # Recompute UMAP for treated-only data
        print("Computing UMAP for treated patients...")
        # Use adaptive n_neighbors based on data size (matching multi_level_umap_analysis)
        n_neighbors_adaptive = min(50, max(15, len(df_b) // 10))
        X_umap, df_b_clean, scaler, X_scaled = compute_cell_level_umap(df_b, n_neighbors=n_neighbors_adaptive)
        df_b = df_b_clean.copy()
        df_b['umap_1'] = X_umap[:, 0]
        df_b['umap_2'] = X_umap[:, 1]
        
        # Extract UMAP coordinates
        X_umap = df_b[['umap_1', 'umap_2']].values
        
        create_umap_plot_with_zones(
            X_umap, df_b,
            'Treated Patients (B) - Cell Level UMAP',
            output_dir / 'treated_patients_umap.svg',
            patient_ids=b_patients,
            zone_type=None  # No zones for patient-only plots
        )
        print(f"✓ Saved: treated_patients_umap.svg")
        
        # Create per-metric UMAP plots if enabled
        create_per_metric_umap_plots(X_umap, df_b, output_dir, "Treated Patients")
        
        # Create mutation burden plot
        create_mutation_burden_plot(X_umap, df_b, output_dir, "Treated Patients")
    else:
        print("✗ No B patients found in data")


def create_treated_and_untreated_combined_umap(df, output_dir):
    """Create UMAP plot with both treated (B) and untreated (A) patients combined."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    print("\n" + "="*80)
    print("TREATED & UNTREATED PATIENTS COMBINED")
    print("="*80)
    
    # Filter to A and B patients only
    ab_patients = [pid for pid in df['patient_id'].unique() if pid.endswith('A') or pid.endswith('B')]
    df_ab = df[df['patient_id'].isin(ab_patients)].copy()
    
    a_patients = [pid for pid in ab_patients if pid.endswith('A')]
    b_patients = [pid for pid in ab_patients if pid.endswith('B')]
    
    print(f"Untreated (A) patients: {sorted(a_patients)}")
    print(f"Treated (B) patients: {sorted(b_patients)}")
    print(f"Total cells: {len(df_ab)}")
    
    if len(df_ab) > 0:
        # Recompute UMAP for combined data
        print("Computing UMAP for treated & untreated combined...")
        # Use adaptive n_neighbors based on data size (matching multi_level_umap_analysis)
        n_neighbors_adaptive = min(50, max(15, len(df_ab) // 10))
        X_umap, df_ab_clean, scaler, X_scaled = compute_cell_level_umap(df_ab, n_neighbors=n_neighbors_adaptive)
        df_ab = df_ab_clean.copy()
        df_ab['umap_1'] = X_umap[:, 0]
        df_ab['umap_2'] = X_umap[:, 1]
        
        # Extract UMAP coordinates
        X_umap = df_ab[['umap_1', 'umap_2']].values
        
        create_umap_plot_with_zones(
            X_umap, df_ab,
            'Treated & Untreated Patients Combined - Cell Level UMAP',
            output_dir / 'treated_and_untreated_combined_umap.svg',
            patient_ids=ab_patients,
            zone_type=None  # No zones for patient-only plots
        )
        print(f"✓ Saved: treated_and_untreated_combined_umap.svg")
        
        # Create per-metric UMAP plots if enabled
        create_per_metric_umap_plots(X_umap, df_ab, output_dir, "Treated & Untreated Combined")
        
        # Create mutation burden plot
        create_mutation_burden_plot(X_umap, df_ab, output_dir, "Treated & Untreated Combined")
    else:
        print("✗ No A or B patients found in data")


def create_treatment_pairs_umap(df, output_dir):
    """Create UMAP plots for treatment pairs (3A/B, 4A/B, 9A/B)."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    print("\n" + "="*80)
    print("TREATMENT PAIRS (UNTREATED/TREATED)")
    print("="*80)
    
    for untreated, treated in TREATMENT_PAIRS.items():
        if untreated not in df['patient_id'].values or treated not in df['patient_id'].values:
            print(f"⊘ Pair {untreated}/{treated}: Not found in data")
            continue
        
        df_pair = df[df['patient_id'].isin([untreated, treated])].copy()
        
        print(f"\n{untreated} (Untreated) / {treated} (Treated)")
        print(f"  {untreated}: {len(df_pair[df_pair['patient_id'] == untreated])} cells")
        print(f"  {treated}: {len(df_pair[df_pair['patient_id'] == treated])} cells")
        
        if len(df_pair) > 0:
            # Recompute UMAP for this treatment pair
            print(f"Computing UMAP for pair {untreated}/{treated}...")
            # Use adaptive n_neighbors based on data size (matching multi_level_umap_analysis)
            n_neighbors_adaptive = min(50, max(15, len(df_pair) // 10))
            X_umap, df_pair_clean, scaler, X_scaled = compute_cell_level_umap(df_pair, n_neighbors=n_neighbors_adaptive)
            df_pair = df_pair_clean.copy()
            df_pair['umap_1'] = X_umap[:, 0]
            df_pair['umap_2'] = X_umap[:, 1]
            
            # Extract UMAP coordinates
            X_umap = df_pair[['umap_1', 'umap_2']].values
            
            create_umap_plot_with_zones(
                X_umap, df_pair,
                f'Treatment Pair: {untreated} vs {treated}',
                output_dir / f'treatment_pair_{untreated}_{treated}_umap.svg',
                patient_ids=[untreated, treated],
                zone_type=None  # No zones for patient-only plots
            )
            print(f"  ✓ Saved: treatment_pair_{untreated}_{treated}_umap.svg")
            
            # Create per-metric UMAP plots if enabled
            create_per_metric_umap_plots(X_umap, df_pair, output_dir, f"Treatment Pair {untreated}/{treated}")


def create_all_treatment_pairs_combined_umap(df, output_dir):
    """Create a combined UMAP plot with all treatment pairs together."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    print("\n" + "="*80)
    print("ALL TREATMENT PAIRS COMBINED")
    print("="*80)
    
    # Collect all patients from treatment pairs
    all_pair_patients = []
    for untreated, treated in TREATMENT_PAIRS.items():
        all_pair_patients.extend([untreated, treated])
    
    # Filter data to include only patients in treatment pairs
    df_pairs = df[df['patient_id'].isin(all_pair_patients)].copy()
    
    print(f"Patients in pairs: {sorted(set(all_pair_patients))}")
    print(f"Total cells: {len(df_pairs)}")
    
    if len(df_pairs) > 0:
        # Recompute UMAP for all treatment pairs combined
        print("Computing UMAP for all treatment pairs combined...")
        # Use adaptive n_neighbors based on data size (matching multi_level_umap_analysis)
        n_neighbors_adaptive = min(50, max(15, len(df_pairs) // 10))
        X_umap, df_pairs_clean, scaler, X_scaled = compute_cell_level_umap(df_pairs, n_neighbors=n_neighbors_adaptive)
        df_pairs = df_pairs_clean.copy()
        df_pairs['umap_1'] = X_umap[:, 0]
        df_pairs['umap_2'] = X_umap[:, 1]
        
        # Extract UMAP coordinates
        X_umap = df_pairs[['umap_1', 'umap_2']].values
        
        create_umap_plot_with_zones(
            X_umap, df_pairs,
            'All Treatment Pairs Combined - Cell Level UMAP',
            output_dir / 'all_treatment_pairs_combined_umap.svg',
            patient_ids=all_pair_patients,
            zone_type=None  # No zones for patient-only plots
        )
        print(f"✓ Saved: all_treatment_pairs_combined_umap.svg")
        
        # Create per-metric UMAP plots if enabled
        create_per_metric_umap_plots(X_umap, df_pairs, output_dir, "All Treatment Pairs Combined")
    else:
        print("✗ No treatment pair data found in data")


def create_healthy_vs_untreated_comparison(df_patients, output_dir):
    """
    Create a single UMAP plot comparing all healthy samples with their directly paired untreated patients.
    All pairs are preprocessed together and plotted on a single UMAP.
    Pairs included: 2A/2H, 5A/5H, 6A/6H, 7A/7H
    
    Parameters:
    -----------
    df_patients : pd.DataFrame
        Combined cell-level data (includes both patients and healthy samples)
    output_dir : Path
        Output directory for plots
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    print("\n" + "="*80)
    print("HEALTHY SAMPLES vs PAIRED UNTREATED PATIENTS (ALL PAIRS COMBINED)")
    print("="*80)
    
    # Define direct patient-healthy pairs (only these specific pairs)
    patient_healthy_pairs = [
        ('2A', '2H'),
        ('5A', '5H'),
        ('6A', '6H'),
        ('7A', '7H')
    ]
    
    # Filter to only available pairs
    all_unique_patients = sorted(df_patients['patient_id'].unique())
    available_pairs = []
    pair_patients_list = []
    
    for patient_a, patient_h in patient_healthy_pairs:
        if patient_a in all_unique_patients and patient_h in all_unique_patients:
            available_pairs.append((patient_a, patient_h))
            pair_patients_list.extend([patient_a, patient_h])
    
    print(f"Available direct pairs: {available_pairs}")
    
    if not available_pairs:
        print("✗ No direct patient-healthy pairs found in data")
        return
    
    # Gather all pairs together and preprocess once
    df_all_pairs = df_patients[df_patients['patient_id'].isin(pair_patients_list)].copy()
    
    print(f"Total patients in pairs: {pair_patients_list}")
    print(f"Total cells: {len(df_all_pairs)}")
    
    if len(df_all_pairs) > 0:
        # Compute single UMAP for all pairs combined
        print(f"Computing single UMAP for all pairs combined...")
        # Use adaptive n_neighbors based on data size (matching multi_level_umap_analysis)
        n_neighbors_adaptive = min(50, max(15, len(df_all_pairs) // 10))
        X_umap, df_all_pairs_clean, scaler, X_scaled = compute_cell_level_umap(df_all_pairs, n_neighbors=n_neighbors_adaptive)
        df_all_pairs = df_all_pairs_clean.copy()
        df_all_pairs['umap_1'] = X_umap[:, 0]
        df_all_pairs['umap_2'] = X_umap[:, 1]
        
        # Extract UMAP coordinates
        X_umap = df_all_pairs[['umap_1', 'umap_2']].values
        
        create_umap_plot_with_zones(
            X_umap, df_all_pairs,
            'Healthy Samples vs Untreated Patients (All Pairs) - Cell Level UMAP',
            output_dir / 'healthy_vs_untreated_all_pairs_umap.svg',
            patient_ids=pair_patients_list,
            zone_type=None  # No zones for this comparison
        )
        print(f"✓ Saved: healthy_vs_untreated_all_pairs_umap.svg")
        
        # Create per-metric UMAP plots if enabled
        create_per_metric_umap_plots(X_umap, df_all_pairs, output_dir, "Healthy vs Untreated (All Pairs)")
        
        # Create mutation burden plot
        create_mutation_burden_plot(X_umap, df_all_pairs, output_dir, "Healthy vs Untreated")
    
    print("\n" + "="*80)


def create_cellline_vs_patient_comparison(df_patients, df_celllines, output_dir):
    """
    Create UMAP plot comparing cell lines with untreated and treated patients.
    Uses dotted zones to mark cell line and patient zones.
    
    Parameters:
    -----------
    df_patients : pd.DataFrame
        Patient cell-level data with UMAP coordinates
    df_celllines : pd.DataFrame
        Cell line cell-level data with UMAP coordinates
    output_dir : Path
        Output directory for plots
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    print("\n" + "="*80)
    print("CELL LINES vs PATIENTS (UNTREATED & TREATED)")
    print("="*80)
    
    # Filter to A and B patients (untreated and treated)
    ab_patients = [pid for pid in df_patients['patient_id'].unique() if pid.endswith('A') or pid.endswith('B')]
    df_patients_filtered = df_patients[df_patients['patient_id'].isin(ab_patients)].copy()
    
    print(f"Patients (A & B): {len(df_patients_filtered)} cells from {len(ab_patients)} patients")
    print(f"Cell lines: {len(df_celllines)} cells from {df_celllines['patient_id'].nunique()} cell lines")
    
    # Combine data
    df_combined = pd.concat([df_patients_filtered, df_celllines], ignore_index=True)
    
    print(f"Combined: {len(df_combined)} total cells")
    
    if len(df_combined) > 0:
        # Extract UMAP coordinates
        X_umap = df_combined[['umap_1', 'umap_2']].values
        
        create_umap_plot_with_zones(
            X_umap, df_combined,
            'Cell Lines vs Patients (Untreated & Treated) - Cell Level UMAP',
            output_dir / 'cellline_vs_patients_umap.svg',
            patient_ids=None,  # Show all
            zone_type='mixed'  # Show both patient and cell line zones
        )
        print(f"✓ Saved: cellline_vs_patients_umap.svg")
        
        # Create per-metric UMAP plots if enabled
        create_per_metric_umap_plots(X_umap, df_combined, output_dir, "Cell Lines vs Patients")
        
        # Create mutation burden plot
        create_mutation_burden_plot(X_umap, df_combined, output_dir, "Cell Lines vs Patients")
    else:
        print("✗ No data to plot")


def run_cell_level_specialized_analysis(
    cell_level_analysis_path,
    cellline_analysis_path,
    output_base_dir=None,
    create_untreated_only=True,
    create_treated_only=True,
    create_treatment_pairs=True,
    create_healthy_comparison=True,
    create_cellline_comparison=True
):
    """
    Run all specialized cell-level UMAP analyses.
    
    Parameters:
    -----------
    cell_level_analysis_path : str or Path
        Path to cell-level UMAP analysis results folder
    cellline_analysis_path : str or Path
        Path to cell line UMAP analysis results folder
    output_base_dir : str or Path, optional
        Base output directory. If None, uses cell_level_analysis_path parent
    create_untreated_only : bool
        Create UMAP for untreated (A) patients only
    create_treated_only : bool
        Create UMAP for treated (B) patients only
    create_treatment_pairs : bool
        Create UMAPs for treatment pairs
    create_healthy_comparison : bool
        Create comparison between healthy samples and untreated patients
    create_cellline_comparison : bool
        Create comparison with cell lines
    """
    
    print("\n" + "="*100)
    print("CELL-LEVEL SPECIALIZED UMAP ANALYSIS")
    print("="*100)
    
    cell_level_path = Path(cell_level_analysis_path)
    cellline_path = Path(cellline_analysis_path)
    
    if output_base_dir is None:
        output_base_dir = cell_level_path.parent / "specialized_cell_umaps"
    
    output_base_dir = Path(output_base_dir)
    output_base_dir.mkdir(parents=True, exist_ok=True)
    
    print(f"\nCell level analysis path: {cell_level_path}")
    print(f"Cell line analysis path: {cellline_path}")
    print(f"Output directory: {output_base_dir}\n")
    
    # Load cell-level data
    try:
        df = load_cell_level_data(cell_level_path)
    except Exception as e:
        print(f"✗ Error loading cell-level data: {e}")
        return False
    
    # Create specialized UMAPs
    if create_untreated_only:
        create_untreated_only_umap(df, output_base_dir / "untreated_patients")
    
    if create_treated_only:
        create_treated_only_umap(df, output_base_dir / "treated_patients")
    
    if create_treatment_pairs:
        create_treatment_pairs_umap(df, output_base_dir / "treatment_pairs")
    
    # Only create healthy comparison if healthy samples exist in the data
    if create_healthy_comparison:
        has_healthy = any(pid.endswith('H') for pid in df['patient_id'].unique())
        if has_healthy:
            create_healthy_vs_untreated_comparison(df, output_base_dir / "healthy_comparison")
        else:
            print("\n⚠️  No healthy samples (H) found in data - skipping healthy comparison")
    
    if create_cellline_comparison:
        create_cellline_vs_untreated_umap(
            cell_level_path, 
            cellline_path,
            output_base_dir / "cellline_comparison"
        )
    
    print("\n" + "="*100)
    print("CELL-LEVEL SPECIALIZED ANALYSIS COMPLETE")
    print("="*100)
    print(f"Results saved to: {output_base_dir}\n")
    
    return True


if __name__ == "__main__":
    # Configuration for multi-receptor analysis
    
    # Base paths - fingerprints are in Leukemia_split/{RECEPTOR}/{PATIENT}/ROI*/...
    LEUKEMIA_BASE_PATH = r"C:\Users\20203080\OneDrive - TU Eindhoven\Documents\Uni\Thesis\Results\Leukemia_split"
    CELLLINE_BASE_PATH = r"C:\Users\20203080\OneDrive - TU Eindhoven\Documents\Uni\Thesis\Results\cell_lines_split"
    OUTPUT_BASE_PATH = Path(LEUKEMIA_BASE_PATH) / "leukemia_analysis" / "specialized_cell_umaps_by_receptor"
    
    print("\n" + "="*120)
    print("RUNNING CELL-LEVEL SPECIALIZED UMAP ANALYSIS FOR ALL RECEPTORS")
    print("="*120)
    
    # Process each receptor
    for receptor in RECEPTORS:
        print(f"\n{'='*120}")
        print(f"PROCESSING RECEPTOR: {receptor}")
        print(f"{'='*120}")
        
        # Receptor-specific paths for raw fingerprints
        leukemia_receptor_path = Path(LEUKEMIA_BASE_PATH) / receptor
        cellline_receptor_path = Path(CELLLINE_BASE_PATH) / receptor
        
        # Output directory for this receptor
        receptor_output_dir = OUTPUT_BASE_PATH / receptor
        
        print(f"\nReceptor paths:")
        print(f"  Leukemia fingerprints: {leukemia_receptor_path}")
        print(f"  Cell line fingerprints: {cellline_receptor_path}")
        print(f"  Output directory: {receptor_output_dir}\n")
        
        # Check if paths exist
        if not leukemia_receptor_path.exists():
            print(f"✗ Leukemia receptor path not found: {leukemia_receptor_path}")
            continue
        
        if not cellline_receptor_path.exists():
            print(f"✗ Cell line receptor path not found: {cellline_receptor_path}")
            continue
        
        try:
            # Load fingerprints
            print("\nLoading leukemia fingerprints...")
            df_leukemia = load_cell_level_data(str(leukemia_receptor_path))
            
            # Create cell-level aggregation
            print("Creating cell-level aggregation...")
            df_cells = create_cell_level_data(df_leukemia)
            
            print("Note: UMAP will be computed separately for each analysis to ensure optimal coordinates")
            
            # Run specialized analyses
            print("Running specialized analyses...")
            
            # Untreated only
            create_untreated_only_umap(df_cells, receptor_output_dir / "untreated_patients")
            
            # Treated only
            create_treated_only_umap(df_cells, receptor_output_dir / "treated_patients")
            
            # Treated and untreated combined
            create_treated_and_untreated_combined_umap(df_cells, receptor_output_dir / "treated_and_untreated_combined")
            
            # Treatment pairs
            create_treatment_pairs_umap(df_cells, receptor_output_dir / "treatment_pairs")
            
            # All treatment pairs combined
            create_all_treatment_pairs_combined_umap(df_cells, receptor_output_dir / "treatment_pairs")
            
            # Healthy vs untreated comparison
            if HEALTHY_SAMPLES:
                create_healthy_vs_untreated_comparison(df_cells, receptor_output_dir / "healthy_comparison")
            
            # Cell line comparison - CRITICAL: Combine data BEFORE UMAP to use same scaler/normalization
            print("\nLoading cell line fingerprints...")
            df_celllines = load_cell_level_data(str(cellline_receptor_path))
            print("Creating cell-level aggregation for cell lines...")
            df_celllines_cells = create_cell_level_data(df_celllines)
            
            # IMPORTANT: Combine patient and cell line data BEFORE computing UMAP
            # This ensures they're on the same scale and normalized together
            print("Combining patient and cell line data for shared UMAP...")
            df_combined_raw = pd.concat([df_cells, df_celllines_cells], ignore_index=True)
            
            print("Computing shared UMAP for patients and cell lines...")
            # Use adaptive n_neighbors based on data size (matching multi_level_umap_analysis)
            n_neighbors_adaptive = min(50, max(15, len(df_combined_raw) // 10))
            X_umap_combined, df_combined_clean, scaler_combined, X_scaled_combined = compute_cell_level_umap(df_combined_raw, n_neighbors=n_neighbors_adaptive)
            df_combined_final = df_combined_clean.copy()
            df_combined_final['umap_1'] = X_umap_combined[:, 0]
            df_combined_final['umap_2'] = X_umap_combined[:, 1]
            
            # Now split back into patients and cell lines for the comparison plot
            # They will use the SAME UMAP coordinates
            df_patients_combined = df_combined_final[~df_combined_final['patient_id'].isin(CELL_LINES)].copy()
            df_celllines_combined = df_combined_final[df_combined_final['patient_id'].isin(CELL_LINES)].copy()
            
            print(f"  Patients in combined UMAP: {len(df_patients_combined)} cells")
            print(f"  Cell lines in combined UMAP: {len(df_celllines_combined)} cells")
            
            # Create comparison plot using the shared UMAP
            create_cellline_vs_patient_comparison(df_patients_combined, df_celllines_combined, receptor_output_dir / "cellline_comparison")
            
            print(f"✓ {receptor} receptor analysis completed successfully")
            
        except Exception as e:
            print(f"✗ {receptor} receptor analysis failed: {e}")
            import traceback
            traceback.print_exc()
    
    print("\n" + "="*120)
    print("ALL RECEPTOR ANALYSES COMPLETE")
    print("="*120)
    print(f"\nAll results saved to: {OUTPUT_BASE_PATH}\n")
"""
Confinement Ratio UMAP Analysis
================================

UMAP clustering using all DeepSPT features including confinement ratio.
Saves figures to paper folder.

Confinement ratio is calculated as:
- Net displacement / total path length
- Higher values = more directed/ballistic motion
- Lower values = more confined/tortuous motion
"""

import sys
import os
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
from sklearn.preprocessing import StandardScaler, QuantileTransformer, RobustScaler
from scipy import stats
import umap

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

# Import from utils
from utils import (
    FP_NAMES,
    PATIENT_MUTATIONS,
    load_fingerprints_from_folder,
    setup_plot_style
)
from utils.color_config import (
from thesis.utils.visualization import setup_plot_style, FONT_SIZES
    get_patient_color, 
    get_patient_colormap,
    sort_patients_by_config_order,
    PATIENT_COLORS
)

warnings.filterwarnings('ignore')
setup_plot_style('paper')


def load_cell_level_data(analysis_folder, filter_patient_suffix=None):
    """
    Load and aggregate cell-level (ROI) data from fingerprint CSV files.
    
    Process:
    1. Load all tracks ONCE
    2. Extract patient ID from source path
    3. Aggregate tracks to ROI level WITHIN each patient
       (group by patient_id + source_file to ensure uniqueness)
    4. Compute mean, median, std for each feature per ROI
    
    Parameters:
    -----------
    analysis_folder : str or Path
        Path to the analysis folder containing feature CSV files
        
    Returns:
    --------
    tuple : (df_roi_agg, df_tracks_all)
        - df_roi_agg: ROI-level data with aggregated features
        - df_tracks_all: Track-level data with patient IDs (for histograms)
    """
    print("\n" + "="*80)
    print("LOADING AND AGGREGATING ROI-LEVEL DATA FOR CONFINEMENT ANALYSIS")
    print("="*80)
    
    analysis_path = Path(analysis_folder)
    if not analysis_path.exists():
        raise FileNotFoundError(f"Analysis folder does not exist: {analysis_folder}")
    
    # Load fingerprints from all folders - ONLY ONCE
    print(f"Loading fingerprints from: {analysis_path}")
    
    try:
        df_tracks = load_fingerprints_from_folder(analysis_path, recursive=True)
    except Exception as e:
        print(f"Error loading fingerprints: {e}")
        raise
    
    print(f"✓ Loaded {len(df_tracks):,} tracks from {len(df_tracks['source_path'].unique())} files")
    
    # Extract patient ID from source path
    def extract_patient_id(source_path):
        if pd.isna(source_path):
            return 'Unknown'
        
        # Convert to string and normalize
        path_str = str(source_path)
        
        # Level 1: Check each path component directly against PATIENT_COLORS
        parts = Path(path_str).parts
        for part in parts:
            if part in PATIENT_COLORS:
                return part
        
        # Level 2: Look for "Patient XY" pattern in path components
        # This handles "Patient 9B", "Patient 10A", etc.
        for part in parts:
            if part.startswith('Patient '):
                patient_id = part.replace('Patient ', '').strip()
                if patient_id in PATIENT_COLORS:
                    return patient_id
        
        # Level 3: Case-insensitive search in path components
        path_str_upper = str(source_path).upper()
        for patient in PATIENT_COLORS.keys():
            patient_upper = patient.upper()
            if patient_upper in path_str_upper:
                return patient
        
        return 'Unknown'
    
    if 'source_path' in df_tracks.columns:
        df_tracks['patient_id'] = df_tracks['source_path'].apply(extract_patient_id)
    else:
        print("Warning: Could not extract patient IDs from source_path column")
        df_tracks['patient_id'] = 'Unknown'
    
    # Optionally filter for patients with a specific suffix (e.g., 'A')
    if filter_patient_suffix is not None:
        mask_suffix = df_tracks['patient_id'].apply(lambda x: isinstance(x, str) and x.endswith(str(filter_patient_suffix)))
        df_tracks = df_tracks[mask_suffix].copy()

    # Keep a copy of all tracks for histogram/KDE plots (after removing Unknown)
    df_tracks_all = df_tracks[df_tracks['patient_id'] != 'Unknown'].copy()
    print(f"✓ Extracted patient IDs: {len(df_tracks_all):,} tracks ({df_tracks_all['patient_id'].nunique()} patients)")
    
    # Remove Unknown patients from aggregation
    df_tracks_for_agg = df_tracks[df_tracks['patient_id'] != 'Unknown'].copy()
    
    # Get feature columns
    feature_cols = [col for col in FP_NAMES if col in df_tracks_for_agg.columns]
    
    # Aggregate to ROI level WITHIN each patient
    # Group by (patient_id, source_file) to ensure ROI uniqueness across patients
    print("\nAggregating tracks to ROI level (grouping by patient_id + source_file)...")
    
    agg_dict = {col: ['mean', 'median', 'std'] for col in feature_cols}
    
    df_roi_agg = df_tracks_for_agg.groupby(['patient_id', 'source_file']).agg(agg_dict)
    
    # Flatten column names to format: feature_mean, feature_median, feature_std
    df_roi_agg.columns = ['_'.join(col).strip() for col in df_roi_agg.columns.values]
    df_roi_agg = df_roi_agg.reset_index()
    
    print(f"✓ Aggregated to {len(df_roi_agg):,} ROIs with {len(df_roi_agg.columns)} columns")
    print(f"  Patients: {df_roi_agg['patient_id'].nunique()}")
    print(f"  ROIs per patient: {df_roi_agg.groupby('patient_id').size().to_dict()}")
    print(f"  Aggregated features: {len(feature_cols)} (mean, median, std each)")
    print(f"  Confinement ratio columns: {[c for c in df_roi_agg.columns if 'confinement' in c.lower()]}")
    
    return df_roi_agg, df_tracks_all


def compute_umap_embedding(df, feature_cols, n_neighbors=50, min_dist=0.05, random_state=42, scaling_method='standard'):
    """
    Compute UMAP embedding with robust data cleaning and multiple scaling options.
    
    Uses ONLY mean, median, and std aggregations of fingerprint metrics.
    
    Parameters:
    -----------
    df : pd.DataFrame
        Cell-level data
    feature_cols : list
        List of feature columns to use (should be mean/median/std aggregated columns)
    n_neighbors : int
        UMAP parameter
    min_dist : float
        UMAP parameter
    random_state : int
        Random seed
    scaling_method : str
        Scaling method: 'standard', 'quantile', 'robust', or 'custom'
        - 'standard': StandardScaler (z-score normalization)
        - 'quantile': QuantileTransformer (uniform distribution)
        - 'robust': RobustScaler (less sensitive to outliers)
        - 'custom': Mix of standard and pre-scaled features
        
    Returns:
    --------
    tuple : (X_umap, df_clean)
    """
    print(f"\n  Computing UMAP with {len(feature_cols)} features (mean/median/std aggregations only)...")
    
    # Filter to only mean, median, std columns
    valid_features = []
    for col in feature_cols:
        if col in df.columns:
            col_data = df[col]
            if pd.api.types.is_numeric_dtype(col_data):
                # Keep features with at least 70% non-NaN values
                if col_data.notna().sum() / len(col_data) >= 0.7:
                    # Only include if it's a mean, median, or std aggregation
                    if col.endswith('_mean') or col.endswith('_median') or col.endswith('_std'):
                        valid_features.append(col)
    
    print(f"  Using {len(valid_features)} features (mean/median/std only)")
    
    # Prepare data
    X = df[valid_features].copy()
    
    # Fill NaN values with column medians and handle infinite values
    X_filled = X.fillna(X.median())
    
    # Replace infinite values with finite values
    X_filled = X_filled.replace([np.inf, -np.inf], np.nan)
    X_filled = X_filled.fillna(X_filled.median())
    
    # Final check: ensure all values are finite
    X_clean = X_filled.select_dtypes(include=[np.number])
    
    # Remove any columns that still have non-finite values
    finite_mask = np.isfinite(X_clean).all(axis=0)
    X_clean = X_clean.loc[:, finite_mask]
    
    # Remove any rows that still have non-finite values
    row_finite_mask = np.isfinite(X_clean).all(axis=1)
    X_clean = X_clean.loc[row_finite_mask, :]
    df_clean = df.loc[X_clean.index].copy()
    
    print(f"  Data shape after cleaning: {X_clean.shape}")
    
    # Verify data is completely clean
    if not np.isfinite(X_clean).all().all():
        print("  WARNING: Non-finite values detected after cleaning!")
        # Additional cleanup
        X_clean = X_clean.replace([np.inf, -np.inf], np.nan).fillna(0)
        print("  Applied additional cleanup - replaced remaining non-finite values with 0")
    
    # Apply selected scaling method
    if scaling_method == 'standard':
        print("  Using StandardScaler (z-score normalization)")
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X_clean)
    elif scaling_method == 'quantile':
        print("  Using QuantileTransformer (uniform distribution)")
        scaler = QuantileTransformer(output_distribution='uniform', random_state=42)
        X_scaled = scaler.fit_transform(X_clean)
    elif scaling_method == 'robust':
        print("  Using RobustScaler (less sensitive to outliers - uses IQR)")
        scaler = RobustScaler()
        X_scaled = scaler.fit_transform(X_clean)
    elif scaling_method == 'custom':
        print("  Using custom scaling (skip features already in [0,1] range)")
        # Define features that are already in [0,1] range and should not be scaled
        skip_features = []
        for col in X_clean.columns:
            if col.startswith('perc_') or col.startswith('Fraction') or col == 'num_changepoints':
                # Check if values are actually in [0,1] range
                col_min, col_max = X_clean[col].min(), X_clean[col].max()
                if 0 <= col_min and col_max <= 1:
                    skip_features.append(col)
        
        print(f"  Skipping scaling for {len(skip_features)} features: {skip_features}")
        
        # Apply StandardScaler only to features not in skip_features
        X_scaled = X_clean.copy()
        scaler = StandardScaler()
        scale_features = [col for col in X_clean.columns if col not in skip_features]
        if scale_features:
            X_scaled[scale_features] = scaler.fit_transform(X_clean[scale_features])
        else:
            # If no features to scale, just convert to numpy array
            X_scaled = X_clean.values
            scaler = None
    else:
        raise ValueError(f"Unknown scaling_method: {scaling_method}. Choose 'standard', 'quantile', 'robust', or 'custom'")
    
    # Ensure X_scaled is a numpy array
    if not isinstance(X_scaled, np.ndarray):
        X_scaled = X_scaled.values
    
    # Remove all-zero columns after scaling
    # Check which columns are all zeros
    zero_cols = np.all(X_scaled == 0, axis=0)
    n_zero_cols = np.sum(zero_cols)
    
    if n_zero_cols > 0:
        print(f"  Removing {n_zero_cols} all-zero columns after scaling...")
        zero_col_names = [X_clean.columns[i] for i in range(len(X_clean.columns)) if zero_cols[i]]
        print(f"  All-zero columns: {zero_col_names}")
        
        # Keep only non-zero columns
        X_scaled = X_scaled[:, ~zero_cols]
        X_clean = X_clean.loc[:, ~zero_cols]
        
        print(f"  Data shape after removing zero columns: {X_scaled.shape}")
    else:
        print(f"  [OK] No all-zero columns detected after scaling")
    
    # Final verification that scaled data is finite
    if not np.isfinite(X_scaled).all():
        print("  WARNING: Non-finite values in scaled data!")
        X_scaled = np.nan_to_num(X_scaled, nan=0.0, posinf=0.0, neginf=0.0)
        print("  Applied np.nan_to_num to ensure finite values")
    
    # Compute UMAP
    print(f"  Computing UMAP (n_neighbors={n_neighbors}, min_dist={min_dist})...")
    umap_reducer = umap.UMAP(
        n_neighbors=n_neighbors,
        min_dist=min_dist,
        n_components=2,
        random_state=random_state,
        metric='euclidean',
        verbose=False
    )
    X_umap = umap_reducer.fit_transform(X_scaled)
    
    print(f"  ✓ UMAP computed")
    
    return X_umap, df_clean
    

def create_umap_plots(X_umap, df, df_tracks=None, output_dir=None, highlight_patients=None):
    """
    Create UMAP visualization plots colored by patient and mutations.
    Creates 5 main figures: patient, mutations, confinement, histogram, and KDE.
    
    Parameters:
    -----------
    X_umap : np.ndarray
        UMAP coordinates (n_samples, 2)
    df : pd.DataFrame
        Data with patient_id column (ROI-level for UMAP coloring)
    df_tracks : pd.DataFrame, optional
        Track-level data for histogram and KDE plots.
        If None, will use ROI-level data.
    output_dir : str or Path, optional
        Output directory. Defaults to paper figures folder.
    """
    if output_dir is None:
        output_dir = Path(r"C:\Users\20203080\OneDrive - TU Eindhoven\Documents\Uni\Thesis\Results\Paper_Figures\Paper_UMAPs")
    else:
        output_dir = Path(output_dir)
    
    output_dir.mkdir(parents=True, exist_ok=True)
    
    print("\n" + "="*80)
    print("CREATING UMAP PLOTS")
    print("="*80)
    
    # Get sorted unique patients
    unique_patients = sort_patients_by_config_order(df['patient_id'].unique())
    color_map = get_patient_colormap(unique_patients)

    # If highlight_patients provided, convert to lowercase set for case-insensitive lookup
    highlight_set = None
    if highlight_patients is not None:
        # accept list or single string
        if isinstance(highlight_patients, str):
            highlight_list = [highlight_patients]
        else:
            highlight_list = list(highlight_patients)
        # normalize to lowercase strings for robust matching
        highlight_set = set([str(x).lower() for x in highlight_list if x is not None])
    
    # ========================================================================
    # Plot 1: UMAP colored by patient
    # ========================================================================
    print("\n  Creating UMAP plot colored by patient...")
    fig, ax = plt.subplots(figsize=(12, 10))
    
    for patient_id in unique_patients:
        mask = df['patient_id'] == patient_id
        # If highlighting is enabled, draw non-highlighted patients in gray with reduced alpha
        if highlight_set is not None and str(patient_id).lower() not in highlight_set:
                ax.scatter(
                    X_umap[mask, 0],
                    X_umap[mask, 1],
                    c='lightgray',
                    label='_nolegend_',
                    alpha=0.25,
                    s=60,
                    edgecolors='none',
                    rasterized=True,
                    zorder=1
                )
        else:
            ax.scatter(
                X_umap[mask, 0],
                X_umap[mask, 1],
                c=[color_map[patient_id]],
                label=patient_id,
                alpha=0.9,
                s=100,
                edgecolors='black',
                linewidth=0.5,
                rasterized=True,
                zorder=2
            )
    
    ax.set_xlabel('UMAP 1', fontsize=FONT_SIZES['subtitle'], fontweight='bold')
    ax.set_ylabel('UMAP 2', fontsize=FONT_SIZES['subtitle'], fontweight='bold')
    ax.set_title('UMAP colored by patient', fontsize=FONT_SIZES['annotation'], fontweight='bold')
    ax.legend(bbox_to_anchor=(1.05, 1), loc='upper left', fontsize=FONT_SIZES['tick'], framealpha=0.95)
    ax.set_aspect('equal', adjustable='datalim')
    ax.grid(False)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    
    plt.tight_layout()
    plt.savefig(output_dir / '1_umap_by_patient.svg', format='svg', bbox_inches='tight', dpi=300)
    print(f"  ✓ Saved: 1_umap_by_patient.svg")
    plt.close()
    
    # ========================================================================
    # Plot 2: UMAP colored by mutation burden
    # ========================================================================
    print("  Creating UMAP plot colored by mutation burden...")
    fig, ax = plt.subplots(figsize=(12, 10))
    
    # Calculate mutation burden for each patient
    mutation_burden = np.zeros(len(df))
    for idx, patient_id in enumerate(df['patient_id']):
        if patient_id in PATIENT_MUTATIONS:
            # Count mutations (filter out 'Normal')
            mutations = [m for m in PATIENT_MUTATIONS[patient_id] if m != 'Normal']
            mutation_burden[idx] = len(mutations)
        else:
            mutation_burden[idx] = 0
    
    scatter = ax.scatter(
        X_umap[:, 0],
        X_umap[:, 1],
        c=mutation_burden,
        cmap='viridis',
        alpha=0.7,
        s=80,
        edgecolors='black',
        linewidth=0.5,
        vmin=0,
        vmax=max(5, mutation_burden.max()),
        rasterized=True
    )
    
    ax.set_xlabel('UMAP 1', fontsize=FONT_SIZES['subtitle'], fontweight='bold')
    ax.set_ylabel('UMAP 2', fontsize=FONT_SIZES['subtitle'], fontweight='bold')
    ax.set_title('Mutation Burden', fontsize=FONT_SIZES['annotation'], fontweight='bold')
    ax.set_aspect('equal', adjustable='datalim')
    ax.grid(False)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    
    cbar = plt.colorbar(scatter, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label('Number of Mutations', fontsize=FONT_SIZES['label'], fontweight='bold')
    
    plt.tight_layout()
    plt.savefig(output_dir / '2_umap_by_mutations.svg', format='svg', bbox_inches='tight', dpi=300)
    print(f"  ✓ Saved: 2_umap_by_mutations.svg")
    plt.close()
    
    # ========================================================================
    # Plot 3: UMAP colored by confinement ratio (if available)
    # ========================================================================
    # Look for confinement_ratio_mean (aggregated) or confinement_ratio (raw)
    confinement_col = 'confinement_ratio_mean' if 'confinement_ratio_mean' in df.columns else 'confinement_ratio'
    
    if confinement_col in df.columns:
        print(f"  Creating UMAP plot colored by {confinement_col}...")
        fig, ax = plt.subplots(figsize=(12, 10))
        
        confinement_values = df[confinement_col].values
        
        scatter = ax.scatter(
            X_umap[:, 0],
            X_umap[:, 1],
            c=confinement_values,
            cmap='viridis',
            alpha=0.7,
            s=80,
            edgecolors='black',
            linewidth=0.5,
            rasterized=True
        )
        
        ax.set_xlabel('UMAP 1', fontsize=FONT_SIZES['subtitle'], fontweight='bold')
        ax.set_ylabel('UMAP 2', fontsize=FONT_SIZES['subtitle'], fontweight='bold')
        ax.set_title('Confinement Ratio', fontsize=FONT_SIZES['annotation'], fontweight='bold')
        ax.set_aspect('equal', adjustable='datalim')
        ax.grid(False)
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        
        cbar = plt.colorbar(scatter, ax=ax, fraction=0.046, pad=0.04)
        cbar.set_label('Confinement Ratio', fontsize=FONT_SIZES['label'], fontweight='bold')
        
        plt.tight_layout()
        plt.savefig(output_dir / '3_umap_by_confinement.svg', format='svg', bbox_inches='tight', dpi=300)
        print(f"  ✓ Saved: 3_umap_by_confinement.svg")
        plt.close()
        
        # ====================================================================
        # Plot 4: Histogram of confinement ratio (per patient, normalized)
        # ====================================================================
        print("  Creating histogram of confinement ratio...")
        fig, ax = plt.subplots(figsize=(10, 6))
        
        # Get sorted unique patients
        unique_patients = sort_patients_by_config_order(df['patient_id'].unique())
        color_map = get_patient_colormap(unique_patients)
        
        # Use track-level data if available, otherwise use ROI-level
        df_hist = df_tracks if df_tracks is not None else df
        confinement_col_hist = 'confinement_ratio' if df_tracks is not None else confinement_col
        
        # Check if the confinement column exists in the histogram data
        if confinement_col_hist not in df_hist.columns:
            confinement_col_hist = 'confinement_ratio_mean' if 'confinement_ratio_mean' in df_hist.columns else confinement_col
        
        for patient_id in unique_patients:
            patient_conf = df_hist[df_hist['patient_id'] == patient_id][confinement_col_hist].values
            # Clean data: remove NaN and Inf values
            patient_conf_clean = patient_conf[np.isfinite(patient_conf)]
            
            if len(patient_conf_clean) > 0:
                # Per-patient normalization: each patient's max bar height = 1
                counts, _ = np.histogram(patient_conf_clean, bins=30)
                if counts.max() > 0:
                    normalized_counts = counts / counts.max()
                    bin_edges = np.linspace(patient_conf_clean.min(), patient_conf_clean.max(), 31)
                    ax.bar(bin_edges[:-1], normalized_counts, width=np.diff(bin_edges), 
                           alpha=0.6, label=patient_id, color=color_map[patient_id], edgecolor='black')
        
        ax.set_xlabel('Confinement Ratio', fontsize=FONT_SIZES['label'], fontweight='bold')
        ax.set_ylabel('Normalized Frequency', fontsize=FONT_SIZES['label'], fontweight='bold')
        ax.set_title('Distribution of Confinement Ratio by Patient', fontsize=FONT_SIZES['subtitle'], fontweight='bold')
        ax.grid(True, alpha=0.3, axis='y')
        ax.legend(fontsize=FONT_SIZES['annotation'], loc='upper right', framealpha=0.95)
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        
        plt.tight_layout()
        plt.savefig(output_dir / '4_histogram_confinement.svg', format='svg', bbox_inches='tight', dpi=300)
        print(f"  ✓ Saved: 4_histogram_confinement.svg")
        plt.close()
    
    print(f"\n✓ All plots saved to: {output_dir}")


# ============================================================================
# GLOBAL VARIABLES FOR INTERACTIVE USE
# ============================================================================
# These will be populated during execution and can be reused across cells
# Using a module-level dictionary that persists across cell executions
# IMPORTANT: Only initialize if not already initialized (preserves cache on re-run)
if '_globals' not in globals():
    _globals = {
        'df': None,
        'df_tracks': None,
        'df_clean': None,
        'X_umap': None,
        'mean_cols': None,
        'output_dir': None,
        'analysis_folder': None,
    }

# Keep reference at module level for persistence
_INTERACTIVE_CACHE = _globals


def get_cached_data():
    """
    Get the cached data dictionary. Use this to access stored data.
    
    Returns:
    --------
    dict : The global cache dictionary with all stored data
    """
    global _globals
    return _globals


def clear_cache():
    """Clear all cached data."""
    global _globals
    _globals['df'] = None
    _globals['df_tracks'] = None
    _globals['df_clean'] = None
    _globals['X_umap'] = None
    _globals['mean_cols'] = None
    _globals['output_dir'] = None
    _globals['analysis_folder'] = None
    print("Cache cleared.")


def print_cache_status():
    """Print the current status of cached data."""
    print("\n" + "="*80)
    print("CACHE STATUS")
    print("="*80)
    if _globals['df'] is not None:
        print(f"✓ ROI-level data: {len(_globals['df']):,} ROIs with {_globals['df'].shape[1]} columns")
    else:
        print("✗ ROI-level data: Not loaded")
    
    if _globals['df_tracks'] is not None:
        print(f"✓ Track-level data: Loaded")
    else:
        print("✗ Track-level data: Not loaded")
    
    if _globals['X_umap'] is not None:
        print(f"✓ UMAP embedding: Computed ({_globals['X_umap'].shape[0]} points)")
    else:
        print("✗ UMAP embedding: Not computed")
    
    if _globals['df_clean'] is not None:
        print(f"✓ Cleaned data: {len(_globals['df_clean']):,} ROIs")
    else:
        print("✗ Cleaned data: Not available")
    
    if _globals['mean_cols'] is not None:
        print(f"✓ Features: {len(_globals['mean_cols'])} mean-aggregated features")
    else:
        print("✗ Features: Not extracted")
    
    if _globals['output_dir'] is not None:
        print(f"✓ Output directory: {_globals['output_dir']}")
    else:
        print("✗ Output directory: Not set")
    print("="*80)


def load_data_interactive(analysis_folder, output_dir=None, force_reload=False, filter_patient_suffix=None):
    """
    Load data for interactive use. Checks if data is already loaded to avoid reloading.
    Stores data in global cache for reuse across cells.
    
    Parameters:
    -----------
    analysis_folder : str or Path
        Path to analysis folder
    output_dir : str or Path, optional
        Output directory for plots
    force_reload : bool
        If True, reload data even if already loaded
        
    Returns:
    --------
    dict : Contains 'df', 'df_tracks', 'mean_cols', 'output_dir'
    """
    global _globals
    
    if output_dir is None:
        output_dir = Path(r"C:\Users\20203080\OneDrive - TU Eindhoven\Documents\Uni\Thesis\Results\Paper_Figures\Paper_UMAPs")
    else:
        output_dir = Path(output_dir)
    
    # Check if data is already loaded and user doesn't want to force reload
    if not force_reload and _globals['df'] is not None and _globals['df_tracks'] is not None:
        print("\n" + "="*80)
        print("DATA ALREADY LOADED - SKIPPING LOADING STEP")
        print("="*80)
        print(f"✓ ROI-level data: {len(_globals['df']):,} ROIs")
        print(f"✓ Track-level data: {len(_globals['df_tracks']):,} tracks")
        print(f"\nTo force reload, call: load_data_interactive(ANALYSIS_FOLDER, force_reload=True)")
        print(f"To view cache status, call: print_cache_status()")
        return _globals
    
    print("\n" + "="*80)
    print("LOADING DATA FOR CONFINEMENT RATIO UMAP ANALYSIS")
    print("="*80)
    print(f"Analysis folder: {analysis_folder}")
    
    # Load and aggregate data to ROI level (also returns track-level data)
    df, df_tracks = load_cell_level_data(analysis_folder, filter_patient_suffix=filter_patient_suffix)
    
    # Extract mean, median, AND std feature columns for UMAP (not just mean)
    mean_cols = [col for col in df.columns if col.endswith('_mean')]
    median_cols = [col for col in df.columns if col.endswith('_median')]
    std_cols = [col for col in df.columns if col.endswith('_std')]
    
    feature_cols_for_umap = mean_cols + median_cols + std_cols
    print(f"\nUsing {len(mean_cols)} mean + {len(median_cols)} median + {len(std_cols)} std features for UMAP")
    print(f"Total: {len(feature_cols_for_umap)} mean/median/std aggregated features")
    
    # Remove all-zero columns BEFORE UMAP
    print("\nChecking for all-zero columns...")
    non_zero_cols = []
    for col in feature_cols_for_umap:
        col_data = df[col].values
        # Check if column has any non-zero values
        if np.any(col_data != 0):
            non_zero_cols.append(col)
        else:
            print(f"  Removing all-zero column: {col}")
    
    feature_cols_for_umap = non_zero_cols
    print(f"✓ Kept {len(feature_cols_for_umap)} non-zero features for UMAP")
    
    # Store in globals - IMPORTANT: Update the global dictionary
    _globals['df'] = df
    _globals['df_tracks'] = df_tracks
    _globals['mean_cols'] = feature_cols_for_umap
    _globals['output_dir'] = output_dir
    _globals['analysis_folder'] = analysis_folder
    
    print(f"\n✓ Data cached in global storage for reuse across cells")
    print(f"To view cache status, call: print_cache_status()")
    
    return _globals


def compute_embedding_interactive(n_neighbors=50, min_dist=0.05, random_state=42, scaling_method='standard'):
    """
    Compute UMAP embedding using loaded data. Stores result in global cache.
    
    Parameters:
    -----------
    n_neighbors : int
        UMAP parameter
    min_dist : float
        UMAP parameter
    random_state : int
        Random seed
    scaling_method : str
        Scaling method: 'standard', 'quantile', 'robust', or 'custom'
    """
    global _globals
    
    if _globals['df'] is None or _globals['mean_cols'] is None:
        raise ValueError("Data not loaded. Call load_data_interactive() first.")
    
    print("\n" + "="*80)
    print("COMPUTING UMAP EMBEDDING")
    print("="*80)
    
    X_umap, df_clean = compute_umap_embedding(
        _globals['df'], 
        _globals['mean_cols'],
        n_neighbors=n_neighbors, 
        min_dist=min_dist, 
        random_state=random_state,
        scaling_method=scaling_method
    )
    
    # Store in globals - IMPORTANT: Update the global dictionary
    _globals['X_umap'] = X_umap
    _globals['df_clean'] = df_clean
    
    print(f"\n✓ Embedding cached for reuse")
    print(f"To view cache status, call: print_cache_status()")
    
    return X_umap, df_clean


def create_plots_interactive(highlight_patients=None):
    """
    Create all plots using loaded data and computed embeddings.
    """
    global _globals
    
    if _globals['X_umap'] is None or _globals['df_clean'] is None:
        raise ValueError("UMAP embedding not computed. Call compute_embedding_interactive() first.")
    
    create_umap_plots(
        _globals['X_umap'],
        _globals['df_clean'],
        df_tracks=_globals['df_tracks'],
        output_dir=_globals['output_dir'],
        highlight_patients=highlight_patients
    )


def run_full_analysis_interactive(analysis_folder, output_dir=None, force_reload=False, 
                                   n_neighbors=50, min_dist=0.05, random_state=42, scaling_method='standard',
                                   highlight_patients=None, filter_patient_suffix=None):
    """
    Run the complete analysis pipeline interactively.
    
    Parameters:
    -----------
    analysis_folder : str or Path
        Path to analysis folder
    output_dir : str or Path, optional
        Output directory for plots
    force_reload : bool
        If True, reload data even if already loaded
    n_neighbors : int
        UMAP parameter
    min_dist : float
        UMAP parameter
    random_state : int
        Random seed
    scaling_method : str
        Scaling method: 'standard', 'quantile', 'robust', or 'custom'
    """
    global _globals
    
    # Load data (optionally filter patients by suffix)
    load_data_interactive(analysis_folder, output_dir=output_dir, force_reload=force_reload, filter_patient_suffix=filter_patient_suffix)
    
    # Compute embedding
    compute_embedding_interactive(n_neighbors=n_neighbors, min_dist=min_dist, random_state=random_state,
                                  scaling_method=scaling_method)
    
    # Create plots
    create_plots_interactive(highlight_patients=highlight_patients)
    
    print("\n" + "="*80)
    print("ANALYSIS COMPLETE!")
    print("="*80)
    print(f"To view cache status, call: print_cache_status()")
    print(f"To clear cache, call: clear_cache()")


if __name__ == "__main__":
    # Configuration
    ANALYSIS_FOLDER = r"C:\Users\20203080\OneDrive - TU Eindhoven\Documents\Uni\Thesis\Results\Leukemia_split\FLT"
    OUTPUT_DIR = r"C:\Users\20203080\OneDrive - TU Eindhoven\Documents\Uni\Thesis\Results\Paper_Figures\Paper_UMAPs"
    
    # Patients to highlight (case-insensitive). Edit this list to choose which patients are colored.
    # Example: highlight Patient "2A", "8A", and "11A" or None to color all patients
    HIGHLIGHT_PATIENTS = None #['2a', '8a', '11a']

    # Run full analysis with highlighted patients, filtering for Patient *A only
    run_full_analysis_interactive(ANALYSIS_FOLDER, OUTPUT_DIR, highlight_patients=HIGHLIGHT_PATIENTS, filter_patient_suffix='A')
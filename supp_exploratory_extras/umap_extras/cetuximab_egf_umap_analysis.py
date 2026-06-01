from thesis.utils.visualization import setup_plot_style, FONT_SIZES
"""
UMAP Analysis for Cetuximab/EGF Experiments - Receptor-Antibody Aggregation Study
Analyzes fingerprint data from Cetuximab_EGF_Experiments folder structure.

BIOLOGICAL CONTEXT:
-------------------
This analysis aims to identify receptor-antibody aggregates in the C1 channel.
Cetuximab (bivalent antibody) can bind to two EGFR receptors simultaneously, creating
clusters/aggregates of receptors linked by antibodies. These aggregates:
  - Show up as single tracks with SLOWED diffusion (lower D, higher confinement)
  - Are concentration-dependent (more antibody = more aggregates)
  - Should be MORE PREVALENT in C1 (antibody-labeled) vs C0 (control)
  
Expected Aggregate Signatures:
  - Lower diffusion coefficient (D)
  - Higher trappedness
  - Higher confinement ratio
  - More confined diffusion (perc_CD)
  - Lower step lengths (avgSL, minSL)
  - Potentially higher photon counts (multiple receptors in one spot)

Creates:
1. Track-level UMAPs colored by experiment condition (different molarities get different colors)
2. Track-level UMAPs colored by channel (ROI_C0 vs ROI_C1)
3. Per-metric track-level UMAPs
4. Cell-level aggregations (mean, median, std per CSV file)
5. Experiment-level aggregations (mean, median, std per experiment condition)
6. **Aggregate signature analysis** - identifies metrics that distinguish aggregates
7. **Per-channel clustering** - identifies aggregate-enriched clusters in C1

Data structure:
Z:\9 - Receptor mobility perturbations\Paper\DeepSPT_Results\Cetuximab_EGF_Experiments\
  ├── NCIH1975\
  │   ├── NCIH1975_Cetuximab_0001nM_EGF_025nM\
  │   │   ├── ROI_C0_*.csv
  │   │   └── ROI_C1_*.csv
  │   ├── NCIH1975_Cetuximab_001nM_EGF_025nM\
  │   └── ...
  └── ...
"""

import sys
import gc
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from utils import setup_plot_style
setup_plot_style('paper')
import matplotlib.patches as mpatches
from matplotlib.colors import ListedColormap
import warnings

# Import UMAP and related tools
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import HDBSCAN
from umap import UMAP
from sklearn.metrics import pairwise_distances

# Set style
warnings.filterwarnings('ignore')
setup_plot_style('paper')

# ============================================================================
# CONFIGURATION
# ============================================================================

# Feature names from DeepSPT fingerprint data
FP_NAMES = np.array(['Alpha', 'D', 'extra', 'pval', 'Efficiency', 'logEfficiency', 'FractalDim',
                    'Gaussianity', 'Kurtosis', 'MSDratio',
                    'Trappedness', 't0', 't1', 't2', 't3', 'lifetime',
                    'avgSL', 'avgMSD', 'AvgDP', 'corrDP',
                    'signDP', 'minSL', 'maxSL',
                    'BroadnessSL', 'CoV', 'FractionSlow',
                    'FractionFast', 'Volume', 'perc_ND', 'perc_DM',
                    'perc_CD', 'perc_SD', 'num_changepoints', 'inst_msd_D',
                    'meanSequence', 'medianSequence', 'maxSequence',
                    'minSequence', 'stdSequence', 'simSeq', 'confinement_ratio', 'median_photon_count'])

# Color palettes for experiment conditions
# Will be dynamically generated based on unique conditions found
EXPERIMENT_COLORS = {}

CHANNEL_COLORS = {
    'C0': '#1f77b4',  # Blue for C0
    'C1': '#ff7f0e'   # Orange for C1
}


def extract_experiment_condition(folder_name):
    """
    Extract experiment condition from folder name.
    Handles different naming patterns:
    - A431: 'A431_Cetuximab_0001nM_EGF_025nM_Experiment' -> 'Cetuximab_0001nM_EGF_025nM'
    - HCC827: 'Cetuximab_001nM_EGF_025nM' -> 'Cetuximab_001nM_EGF_025nM' (already correct)
    
    Parameters:
    -----------
    folder_name : str
        Folder name
        
    Returns:
    --------
    str : Experiment condition (e.g., 'Cetuximab_0001nM_EGF_025nM')
    """
    # If folder starts with 'Cetuximab', it's already the condition (HCC827 format)
    if folder_name.startswith('Cetuximab_'):
        return folder_name
    
    # Otherwise, remove cell line prefix and _Experiment suffix (A431 format)
    # Remove trailing '_Experiment' if present
    cleaned = folder_name.rstrip('_Experiment')
    if cleaned.endswith('_Experiment'):
        cleaned = cleaned[:-len('_Experiment')]
    
    # Remove cell line prefix (first part before first underscore)
    parts = cleaned.split('_')
    if len(parts) > 1:
        return '_'.join(parts[1:])
    
    return folder_name


def extract_channel_from_filename(filename):
    """
    Extract channel from ROI filename.
    E.g., 'ROI_C0_001.csv' -> 'C0'
    
    Parameters:
    -----------
    filename : str
        Filename
        
    Returns:
    --------
    str : Channel ('C0' or 'C1')
    """
    if 'C0' in filename:
        return 'C0'
    elif 'C1' in filename:
        return 'C1'
    return 'Unknown'


def extract_concentration_from_condition(condition_str):
    """
    Extract Cetuximab concentration value from experiment condition string.
    E.g., 'Cetuximab_0001nM_EGF_025nM' -> (0.001, 'Cetuximab')
    E.g., 'Cetuximab_1nM_EGF_025nM' -> (1.0, 'Cetuximab')
    E.g., 'Cetuximab_0nM_EGF_025nM' -> (0.0, 'Cetuximab')
    
    The concentration encoding uses the number of digits to indicate the scale:
    - 0 = 0 nM (special case)
    - 0001 (4 digits) = 0.001 nM (numeric_val / 10^(digits-1) = 1 / 1000)
    - 001 (3 digits) = 0.01 nM (1 / 100)
    - 01 (2 digits) = 0.1 nM (1 / 10)
    - 1 (1 digit) = 1 nM
    - 10 (2 digits) = 10 nM
    - 100 (3 digits) = 100 nM
    
    Rule: For values with leading zeros (starts with 0):
          concentration = numeric_value / 10^(num_digits - 1)
          For values without leading zeros: concentration = numeric_value
    
    Parameters:
    -----------
    condition_str : str
        Experiment condition string (e.g., 'Cetuximab_0001nM_EGF_025nM')
        
    Returns:
    --------
    tuple : (concentration_value, drug_name)
        concentration_value : float - concentration in nM
        drug_name : str - name of the drug (e.g., 'Cetuximab')
    """
    # Find the drug name and concentration
    parts = condition_str.split('_')
    
    drug_name = parts[0] if len(parts) > 0 else 'Unknown'
    
    # Find the concentration part (ends with 'nM')
    concentration = float('inf')  # Default for sorting (put unknowns at the end)
    
    for part in parts[1:]:
        if part.endswith('nM'):
            # Remove 'nM' and extract the numeric part
            numeric_str = part[:-2]  # Remove 'nM'
            
            if numeric_str.isdigit() or numeric_str == '0':
                numeric_val = int(numeric_str)
                
                # Special case: zero is always zero
                if numeric_val == 0:
                    concentration = 0.0
                else:
                    num_digits = len(numeric_str)
                    
                    # Check if this has leading zeros (starts with 0)
                    if numeric_str[0] == '0' and num_digits > 1:
                        # Has leading zeros: divide by 10^(digits-1)
                        # E.g., "0001" (4 digits) -> 1 / 1000 = 0.001
                        divisor = 10 ** (num_digits - 1)
                        concentration = numeric_val / divisor
                    else:
                        # No leading zeros: direct numeric conversion
                        # E.g., "1" = 1, "10" = 10, "100" = 100
                        concentration = float(numeric_val)
                
                break
    
    return (concentration, drug_name)


def sort_experiments_by_concentration(experiment_conditions):
    """
    Sort experiment conditions by Cetuximab concentration (lowest to highest).
    
    Parameters:
    -----------
    experiment_conditions : list or array
        List of experiment condition strings
        
    Returns:
    --------
    list : Sorted experiment conditions
    """
    # Create list of (condition, concentration, drug_name) tuples
    conditions_with_conc = []
    for condition in experiment_conditions:
        conc, drug = extract_concentration_from_condition(condition)
        conditions_with_conc.append((condition, conc, drug))
    
    # Sort by concentration (ascending), then by drug name for ties
    conditions_with_conc.sort(key=lambda x: (x[1], x[2]))
    
    # Return just the condition strings
    return [c[0] for c in conditions_with_conc]


def load_fingerprint_data(csv_file):
    """
    Load fingerprint data from CSV file.
    
    Parameters:
    -----------
    csv_file : Path
        Path to CSV file
        
    Returns:
    --------
    pd.DataFrame : Loaded fingerprint data with added metadata columns
    """
    df = pd.read_csv(csv_file)
    
    # Add metadata
    df['source_file'] = csv_file.name
    df['cell_id'] = csv_file.stem  # Filename without extension
    df['channel'] = extract_channel_from_filename(csv_file.name)
    
    return df


def load_all_tracks_data(base_folder, cell_line=None):
    """
    Load all track-level data from fingerprint CSVs in Cetuximab_EGF_Experiments structure.
    
    Parameters:
    -----------
    base_folder : Path
        Base folder (e.g., Z:\9 - Receptor mobility perturbations\Paper\DeepSPT_Results\Cetuximab_EGF_Experiments)
    cell_line : str, optional
        Cell line to process (e.g., 'NCIH1975'). If None, auto-detect from folder structure.
        
    Returns:
    --------
    tuple : (pd.DataFrame, list, str) - Track-level data, feature columns, cell_line name
    """
    base_path = Path(base_folder)
    
    # Auto-detect cell line if not specified
    if cell_line is None:
        # Find the first folder that doesn't look like an output folder
        potential_cell_lines = [d for d in base_path.glob('*') 
                               if d.is_dir() and not d.name.startswith('UMAP') and not d.name.startswith('.')]
        if not potential_cell_lines:
            raise FileNotFoundError(f"No cell line folders found in {base_path}")
        cell_line = potential_cell_lines[0].name
        print(f"Auto-detected cell line: {cell_line}")
    
    cell_line_path = base_path / cell_line
    
    if not cell_line_path.exists():
        raise FileNotFoundError(f"Cell line path not found: {cell_line_path}")
    
    print(f"\n{'='*80}")
    print(f"LOADING TRACK-LEVEL DATA FROM CETUXIMAB/EGF EXPERIMENTS")
    print(f"{'='*80}")
    print(f"Cell line: {cell_line}")
    print(f"Base path: {cell_line_path}")
    
    # Find all experiment condition folders
    # Handle different naming patterns:
    # - Pattern 1: {CELLLINE}_Cetuximab_... (e.g., NCIH1975_Cetuximab_...)
    # - Pattern 2: {CELLLINE}_Cetuximab_..._Experiment (e.g., A431_Cetuximab_..._Experiment)
    # - Pattern 3: Cetuximab_... (no cell line prefix, e.g., HCC827)
    
    all_dirs = [d for d in cell_line_path.glob('*') if d.is_dir()]
    experiment_folders = []
    
    # Try Pattern 1 & 2: Folders starting with cell line name
    for d in all_dirs:
        if d.name.startswith(f'{cell_line}_'):
            experiment_folders.append(d)
    
    # If no folders match Pattern 1/2, try Pattern 3: Folders starting with Cetuximab (no cell line prefix)
    if not experiment_folders:
        for d in all_dirs:
            if d.name.startswith('Cetuximab_'):
                experiment_folders.append(d)
    
    # Sort experiment folders by concentration (lowest to highest)
    experiment_conditions = [extract_experiment_condition(d.name) for d in experiment_folders]
    sorted_conditions = sort_experiments_by_concentration(experiment_conditions)
    
    # Reorder experiment_folders to match sorted conditions
    condition_to_folder = {extract_experiment_condition(d.name): d for d in experiment_folders}
    experiment_folders = [condition_to_folder[cond] for cond in sorted_conditions]
    
    if not experiment_folders:
        raise FileNotFoundError(f"No experiment folders found in {cell_line_path}. Expected patterns: '{cell_line}_*' or 'Cetuximab_*'")
    
    print(f"Found {len(experiment_folders)} experiment conditions:")
    for exp_folder in experiment_folders:
        exp_condition = extract_experiment_condition(exp_folder.name)
        print(f"  - {exp_condition}")
    
    # Load fingerprint files from each experiment
    all_dfs = []
    
    for exp_folder in experiment_folders:
        exp_condition = extract_experiment_condition(exp_folder.name)
        
        # Find all ROI_C*.csv files
        csv_files = sorted(exp_folder.glob('**/ROI_C*.csv'))
        
        if not csv_files:
            print(f"  Warning: No CSV files found in {exp_folder.name}")
            continue
        
        print(f"\nLoading {exp_condition}: {len(csv_files)} CSV files")
        
        for csv_file in csv_files:
            try:
                df = load_fingerprint_data(csv_file)
                df['experiment_condition'] = exp_condition
                df['cell_line'] = cell_line
                all_dfs.append(df)
            except Exception as e:
                print(f"  Error loading {csv_file.name}: {e}")
                continue
    
    # Combine all data
    if not all_dfs:
        raise ValueError("No fingerprint data loaded!")
    
    df_tracks = pd.concat(all_dfs, ignore_index=True)
    
    # Filter to only FP_NAMES columns (plus metadata)
    feature_cols = [col for col in FP_NAMES if col in df_tracks.columns]
    metadata_cols = ['experiment_condition', 'cell_line', 'cell_id', 'channel', 'source_file']
    cols_to_keep = metadata_cols + feature_cols
    
    df_tracks = df_tracks[cols_to_keep]
    
    # Calculate actual number of unique cells (accounting for C0 and C1 being same cell, different channels)
    # Extract base cell name without the channel suffix
    df_tracks['cell_base_name'] = df_tracks['cell_id'].str.replace('_C0', '').str.replace('_C1', '')
    n_unique_base_cells = df_tracks['cell_base_name'].nunique()
    
    print(f"\nLoaded track-level data:")
    print(f"  Total tracks: {len(df_tracks)}")
    print(f"  Unique experiments: {df_tracks['experiment_condition'].nunique()}")
    print(f"  Unique cells (C0 and C1 are same cell): {n_unique_base_cells}")
    print(f"  Cell-channel combinations: {df_tracks['cell_id'].nunique()}")
    print(f"  Channels: {sorted(df_tracks['channel'].unique())}")
    print(f"  Features: {len(feature_cols)}")
    
    # ========================================================================
    # DATA CLEANING
    # ========================================================================
    print(f"\n{'='*80}")
    print(f"DATA CLEANING")
    print(f"{'='*80}")
    
    initial_rows = len(df_tracks)
    
    # 1. Remove rows with NaN values in feature columns
    print(f"\n1. Removing rows with NaN values in feature columns...")
    df_tracks = df_tracks.dropna(subset=feature_cols)
    rows_removed_nan = initial_rows - len(df_tracks)
    print(f"   Removed {rows_removed_nan} rows with NaN values")
    print(f"   Remaining rows: {len(df_tracks)}")
    
    # 2. Remove feature columns with exactly zero variance (all same value)
    print(f"\n2. Removing columns with zero variance...")
    feature_cols_before = len(feature_cols)
    
    zero_var_cols = []
    for col in feature_cols:
        if df_tracks[col].std() == 0:
            zero_var_cols.append(col)
    
    if zero_var_cols:
        print(f"   Found {len(zero_var_cols)} columns with zero variance:")
        for col in zero_var_cols:
            print(f"     - {col} (value: {df_tracks[col].iloc[0]})")
        feature_cols = [col for col in feature_cols if col not in zero_var_cols]
        df_tracks = df_tracks.drop(columns=zero_var_cols)
        print(f"   Removed {len(zero_var_cols)} zero-variance columns")
    else:
        print(f"   No zero-variance columns found")
    
    print(f"   Feature columns after cleaning: {len(feature_cols)} (was {feature_cols_before})")
    
    print(f"\nData cleaning summary:")
    print(f"  Initial rows: {initial_rows}")
    print(f"  Final rows: {len(df_tracks)}")
    print(f"  Rows removed: {rows_removed_nan}")
    print(f"  Final features: {len(feature_cols)}")
    print(f"{'='*80}\n")
    
    return df_tracks, feature_cols, cell_line


def compute_umap(df, feature_cols, n_neighbors=15, min_dist=0.1, random_state=42, level='track'):
    """
    Compute UMAP embedding with data cleaning (similar to multi_level_umap_analysis.py).
    
    Parameters:
    -----------
    df : pd.DataFrame
        Data to compute UMAP for
    feature_cols : list
        Feature column names
    n_neighbors : int
        UMAP n_neighbors parameter
    min_dist : float
        UMAP min_dist parameter
    random_state : int
        Random seed
    level : str
        Analysis level ('track', 'cell', 'experiment')
        
    Returns:
    --------
    tuple : (X_umap, df_clean, X_scaled, used_feature_cols)
    """
    print(f"\n  Computing UMAP with {len(feature_cols)} features...")
    
    # Filter to valid features with 70% non-NaN values (or lower for small datasets)
    min_non_nan_pct = 0.7 if len(df) > 100 else 0.5  # Be more lenient for small datasets
    valid_features = []
    for col in feature_cols:
        non_nan_count = df[col].notna().sum()
        non_nan_pct = non_nan_count / len(df)
        if non_nan_pct >= min_non_nan_pct:
            valid_features.append(col)
    
    print(f"  Using {len(valid_features)} valid features ({min_non_nan_pct*100:.0f}% non-NaN threshold)")
    
    if len(valid_features) == 0:
        raise ValueError(f"No valid features found! All features have <{min_non_nan_pct*100:.0f}% non-NaN values")
    
    # Extract features
    X = df[valid_features].copy()
    
    # Step 1: Replace infinity with NaN
    X = X.replace([np.inf, -np.inf], np.nan)
    
    # Step 2: Fill NaN with median per column
    for col in X.columns:
        if X[col].isna().any():
            median_val = X[col].median()
            if pd.isna(median_val):
                # If median is NaN, use mean or 0
                median_val = X[col].mean() if not pd.isna(X[col].mean()) else 0
            X[col].fillna(median_val, inplace=True)
    
    X_clean = X.select_dtypes(include=[np.number])
    
    # Step 3: Remove rows with non-finite values
    initial_rows = len(X_clean)
    row_finite_mask = np.isfinite(X_clean).all(axis=1)
    X_clean = X_clean.loc[row_finite_mask, :]
    removed_rows = initial_rows - len(X_clean)
    if removed_rows > 0:
        print(f"  Removed {removed_rows} rows with non-finite values")
    
    if len(X_clean) == 0:
        raise ValueError("All rows were removed during cleaning!")
    
    # Step 4: Remove columns with non-finite values
    finite_mask = np.isfinite(X_clean).all(axis=0)
    removed_cols = list(X_clean.columns[~finite_mask])
    if removed_cols:
        print(f"  Removed {len(removed_cols)} columns with non-finite values")
    X_clean = X_clean.loc[:, finite_mask]
    
    if X_clean.shape[1] == 0:
        raise ValueError("All features were removed during cleaning!")
    
    # Step 5: Remove zero-variance columns (more lenient threshold for small datasets)
    variance_threshold = 1e-10 if len(df) > 100 else 1e-12
    non_zero_var_mask = X_clean.var(numeric_only=True) > variance_threshold
    X_clean = X_clean.loc[:, non_zero_var_mask]
    
    if X_clean.shape[1] == 0:
        # If all columns have zero variance, just use the first column
        print(f"  Warning: All features have zero variance, using original features as-is")
        X_clean = X.select_dtypes(include=[np.number]).copy()
    
    # Create clean dataframe
    df_clean = df.loc[X_clean.index].copy()
    
    print(f"  Data shape after cleaning: {X_clean.shape}")
    
    # Apply standard scaling
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_clean)
    X_scaled = np.asarray(X_scaled, dtype=np.float32)
    
    print(f"  Scaled data: {X_scaled.shape}")
    
    # Compute UMAP
    # n_neighbors must be less than n_samples
    n_samples = X_scaled.shape[0]
    n_neighbors_adjusted = min(n_neighbors, max(2, n_samples - 1))
    
    print(f"  Computing UMAP (n_neighbors={n_neighbors_adjusted}, min_dist={min_dist})...")
    umap = UMAP(
        n_neighbors=n_neighbors_adjusted,
        min_dist=min_dist,
        n_components=2,
        random_state=random_state,
        verbose=0
    )
    X_umap = umap.fit_transform(X_scaled)
    
    print(f"  UMAP computed: {X_umap.shape}")
    print(f"    Range: [{X_umap.min():.2f}, {X_umap.max():.2f}]")
    
    return X_umap, df_clean, X_scaled, list(X_clean.columns)


def create_experiment_colormap(df_tracks):
    """
    Create a colormap for experiment conditions.
    Assigns unique colors to each unique experiment condition.
    
    Parameters:
    -----------
    df_tracks : pd.DataFrame
        Track-level data with 'experiment_condition' column
        
    Returns:
    --------
    dict : Mapping of experiment condition -> color
    """
    unique_conditions = sort_experiments_by_concentration(df_tracks['experiment_condition'].unique())
    
    # Use a good color palette
    n_conditions = len(unique_conditions)
    if n_conditions <= 10:
        colors = plt.cm.tab10(np.linspace(0, 1, n_conditions))
    else:
        colors = plt.cm.tab20(np.linspace(0, 1, min(n_conditions, 20)))
    
    color_map = {}
    for condition, color in zip(unique_conditions, colors):
        color_map[condition] = color
    
    return color_map


def create_track_level_umap_plots(X_umap, df_clean, output_dir, feature_cols=None, generate_per_metric_umaps=True):
    """
    Create multiple track-level UMAP visualizations:
    1. Colored by experiment condition
    2. Colored by channel (C0 vs C1)
    3. Per-metric colored plots
    
    Parameters:
    -----------
    X_umap : np.ndarray
        UMAP coordinates
    df_clean : pd.DataFrame
        Clean dataframe with metadata
    output_dir : Path
        Output directory
    feature_cols : list
        List of feature columns for per-metric plots
    generate_per_metric_umaps : bool, default True
        If False, skip creating per-metric UMAP plots (useful to speed up runs).
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    print(f"\n{'='*80}")
    print(f"CREATING TRACK-LEVEL UMAP PLOTS")
    print(f"{'='*80}")
    
    # ========================================================================
    # 1. COLORED BY EXPERIMENT CONDITION
    # ========================================================================
    print(f"\n1. Creating UMAP colored by experiment condition...")
    
    condition_colors = create_experiment_colormap(df_clean)
    
    fig, ax = plt.subplots(figsize=(14, 12))
    
    # Plot each condition with its own color
    for condition in sorted(condition_colors.keys()):
        mask = df_clean['experiment_condition'] == condition
        ax.scatter(
            X_umap[mask, 0],
            X_umap[mask, 1],
            c=[condition_colors[condition]],
            label=condition,
            alpha=0.6,
            s=20,
            edgecolors='none',
            rasterized=True
        )
    
    ax.set_xlabel('UMAP 1', fontsize=FONT_SIZES['subtitle'], fontweight='bold')
    ax.set_ylabel('UMAP 2', fontsize=FONT_SIZES['subtitle'], fontweight='bold')
    ax.set_title('Track Level UMAP - Colored by Experiment Condition', fontsize=FONT_SIZES['annotation'], fontweight='bold')
    ax.set_aspect('equal', adjustable='datalim')
    ax.legend(fontsize=FONT_SIZES['tick'], loc='best', framealpha=0.9)
    ax.grid(False)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    
    plt.tight_layout()
    plt.savefig(output_dir / 'track_level_umap_by_condition.png', dpi=150, bbox_inches='tight')
    print(f"  Saved: track_level_umap_by_condition.png")
    plt.close()
    
    # ========================================================================
    # 2. COLORED BY CHANNEL (C0 vs C1)
    # ========================================================================
    if 'channel' in df_clean.columns:
        print(f"\n2. Creating UMAP colored by channel...")
        
        fig, ax = plt.subplots(figsize=(14, 12))
        
        # Plot C0
        c0_mask = df_clean['channel'] == 'C0'
        if c0_mask.any():
            ax.scatter(
                X_umap[c0_mask, 0],
                X_umap[c0_mask, 1],
                c=CHANNEL_COLORS['C0'],
                label='ROI_C0',
                alpha=0.6,
                s=20,
                edgecolors='none',
                rasterized=True
            )
        
        # Plot C1
        c1_mask = df_clean['channel'] == 'C1'
        if c1_mask.any():
            ax.scatter(
                X_umap[c1_mask, 0],
                X_umap[c1_mask, 1],
                c=CHANNEL_COLORS['C1'],
                label='ROI_C1',
                alpha=0.6,
                s=20,
                edgecolors='none',
                rasterized=True
            )
        
        ax.set_xlabel('UMAP 1', fontsize=FONT_SIZES['subtitle'], fontweight='bold')
        ax.set_ylabel('UMAP 2', fontsize=FONT_SIZES['subtitle'], fontweight='bold')
        ax.set_title('Track Level UMAP - Colored by Channel', fontsize=FONT_SIZES['annotation'], fontweight='bold')
        ax.set_aspect('equal', adjustable='datalim')
        ax.legend(fontsize=FONT_SIZES['label'], loc='best', framealpha=0.9)
        ax.grid(False)
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        
        plt.tight_layout()
        plt.savefig(output_dir / 'track_level_umap_by_channel.png', dpi=150, bbox_inches='tight')
        print(f"  Saved: track_level_umap_by_channel.png")
        plt.close()
    else:
        print(f"\n2. Skipping UMAP colored by channel (no channel info in data)")
    
    # ========================================================================
    # 3. PER-METRIC COLORED UMAPS
    # ========================================================================
    if feature_cols is None:
        feature_cols = []

    if generate_per_metric_umaps and len(feature_cols) > 0:
        print(f"\n3. Creating per-metric UMAPs ({len(feature_cols)} plots)...")

        per_metric_dir = output_dir / 'per_metric_umaps'
        per_metric_dir.mkdir(parents=True, exist_ok=True)

        # Create individual plot for each metric
        for idx, metric in enumerate(feature_cols, 1):
            if metric not in df_clean.columns:
                continue
            
            fig, ax = plt.subplots(figsize=(12, 10))
            
            # Get values for this metric
            values = df_clean[metric].values
            
            # Create scatter plot with values as colors
            scatter = ax.scatter(
                X_umap[:, 0],
                X_umap[:, 1],
                c=values,
                cmap='viridis',
                alpha=0.7,
                s=30,
                edgecolors='none',
                rasterized=True
            )
            
            ax.set_xlabel('UMAP 1', fontsize=FONT_SIZES['label'], fontweight='bold')
            ax.set_ylabel('UMAP 2', fontsize=FONT_SIZES['label'], fontweight='bold')
            ax.set_title(f'Track Level UMAP - {metric}', fontsize=FONT_SIZES['subtitle'], fontweight='bold')
            ax.set_aspect('equal', adjustable='datalim')
            ax.grid(False)
            ax.spines['top'].set_visible(False)
            ax.spines['right'].set_visible(False)
            
            # Add colorbar
            cbar = plt.colorbar(scatter, ax=ax)
            cbar.set_label(metric, fontsize=FONT_SIZES['tick'])
            
            plt.tight_layout()
            plt.savefig(per_metric_dir / f'{idx:02d}_{metric}.png', dpi=150, bbox_inches='tight')
            plt.close()
        
        print(f"  Saved {min(20, len(feature_cols))} per-metric UMAPs in per_metric_umaps/")
    else:
        if not generate_per_metric_umaps:
            print(f"\n3. Skipping per-metric UMAPs (generate_per_metric_umaps=False)")
        else:
            print(f"\n3. No per-metric features provided; skipping per-metric UMAPs")


def aggregate_to_cell_level(df_tracks, feature_cols):
    """
    Aggregate track-level data to cell level (each CSV file is a cell).
    Computes mean, median, and std for each feature.
    
    Parameters:
    -----------
    df_tracks : pd.DataFrame
        Track-level data
    feature_cols : list
        Feature column names
        
    Returns:
    --------
    pd.DataFrame : Cell-level aggregated data
    """
    print(f"\n{'='*80}")
    print(f"AGGREGATING TO CELL LEVEL")
    print(f"{'='*80}")
    
    groupby_cols = ['experiment_condition', 'cell_id', 'channel']
    
    aggregations = {}
    for col in feature_cols:
        aggregations[col] = ['mean', 'median', 'std']
    
    df_cell = df_tracks.groupby(groupby_cols)[feature_cols].agg(aggregations).reset_index()
    
    # Flatten column names
    df_cell.columns = ['_'.join(col).strip('_') if col[1] else col[0] for col in df_cell.columns.values]
    
    # Add metadata
    df_cell['n_tracks'] = df_tracks.groupby(groupby_cols).size().values
    
    print(f"Cell-level data:")
    print(f"  Cells: {len(df_cell)}")
    print(f"  Experiment conditions: {df_cell['experiment_condition'].nunique()}")
    print(f"  Channels: {df_cell['channel'].nunique()}")
    print(f"  Features: {len(feature_cols)} (with mean, median, std)")
    
    return df_cell


def aggregate_to_experiment_level(df_tracks, feature_cols):
    """
    Aggregate track-level data to experiment level.
    Computes mean, median, and std for each feature per experiment condition.
    
    Parameters:
    -----------
    df_tracks : pd.DataFrame
        Track-level data
    feature_cols : list
        Feature column names
        
    Returns:
    --------
    pd.DataFrame : Experiment-level aggregated data
    """
    print(f"\n{'='*80}")
    print(f"AGGREGATING TO EXPERIMENT LEVEL")
    print(f"{'='*80}")
    
    groupby_cols = ['experiment_condition']
    
    aggregations = {}
    for col in feature_cols:
        aggregations[col] = ['mean', 'median', 'std']
    
    df_exp = df_tracks.groupby(groupby_cols)[feature_cols].agg(aggregations).reset_index()
    
    # Flatten column names
    df_exp.columns = ['_'.join(col).strip('_') if col[1] else col[0] for col in df_exp.columns.values]
    
    # Add metadata
    df_exp['n_cells'] = df_tracks.groupby(groupby_cols)['cell_id'].nunique().values
    df_exp['n_tracks'] = df_tracks.groupby(groupby_cols).size().values
    
    print(f"Experiment-level data:")
    print(f"  Experiments: {len(df_exp)}")
    print(f"  Features: {len(feature_cols)} (with mean, median, std)")
    
    return df_exp


def run_cetuximab_egf_analysis(base_folder, output_dir, cell_line=None):
    """
    Run complete UMAP analysis for Cetuximab/EGF experiments.
    
    Parameters:
    -----------
    base_folder : str or Path
        Base folder path (Z:\9 - Receptor mobility perturbations\Paper\DeepSPT_Results\Cetuximab_EGF_Experiments)
    output_dir : str or Path
        Output base directory - will create subdirectories per cell line
    cell_line : str, optional
        Cell line to analyze. If None, auto-detect from folder structure.
    """
    base_path = Path(base_folder)
    output_base = Path(output_dir)
    
    print("\n" + "="*80)
    print("CETUXIMAB/EGF UMAP ANALYSIS")
    print("="*80)
    print(f"Base folder: {base_path}")
    print(f"Output base directory: {output_base}")
    
    # ========================================================================
    # 1. LOAD TRACK-LEVEL DATA
    # ========================================================================
    df_tracks, feature_cols, detected_cell_line = load_all_tracks_data(base_path, cell_line=cell_line)
    
    # Create output directory per cell line
    output_path = output_base / detected_cell_line
    output_path.mkdir(parents=True, exist_ok=True)
    
    print(f"Cell line: {detected_cell_line}")
    print(f"Output folder: {output_path}")
    
    # ========================================================================
    # 2. COMPUTE TRACK-LEVEL UMAP
    # ========================================================================
    print(f"\n{'='*80}")
    print(f"TRACK-LEVEL UMAP")
    print(f"{'='*80}")
    
    X_umap_track, df_tracks_clean, X_scaled_track, used_feature_cols = compute_umap(
        df_tracks,
        feature_cols,
        n_neighbors=5,
        min_dist=0.05,
        random_state=42,
        level='track'
    )
    
    # ========================================================================
    # 3. CREATE TRACK-LEVEL PLOTS
    # ========================================================================
    track_output_dir = output_path / 'track_level'
    create_track_level_umap_plots(X_umap_track, df_tracks_clean, track_output_dir, used_feature_cols, generate_per_metric_umaps=False)
    
    # Create behavior analysis folder under track_level
    behavior_output_dir = track_output_dir / 'behavior_analysis'
    
    # Save track-level UMAP data
    df_tracks_with_umap = pd.DataFrame({
        'cell_id': df_tracks_clean['cell_id'],
        'experiment_condition': df_tracks_clean['experiment_condition'],
        'channel': df_tracks_clean['channel'],
        'umap_1': X_umap_track[:, 0],
        'umap_2': X_umap_track[:, 1]
    })
    df_tracks_with_umap.to_csv(output_path / 'track_level_data_with_umap.csv', index=False)
    print(f"\nSaved: track_level_data_with_umap.csv")
    
    # ========================================================================
    # 4. AGGREGATE TO CELL LEVEL
    # ========================================================================
    df_cells = aggregate_to_cell_level(df_tracks, feature_cols)
    
    # Get cell-level feature columns (with _mean, _median, _std suffixes)
    cell_feature_cols = [col for col in df_cells.columns
                        if any(col.endswith(suffix) for suffix in ['_mean', '_median', '_std'])]
    
    # Compute UMAP at cell level
    print(f"\n{'='*80}")
    print(f"CELL-LEVEL UMAP")
    print(f"{'='*80}")
    
    X_umap_cell, df_cells_clean, X_scaled_cell, used_cell_feature_cols = compute_umap(
        df_cells,
        cell_feature_cols,
        n_neighbors=5,
        min_dist=0.05,
        random_state=42,
        level='cell'
    )
    
    # Create cell-level plots
    cell_output_dir = output_path / 'cell_level'
    create_track_level_umap_plots(X_umap_cell, df_cells_clean, cell_output_dir, used_cell_feature_cols, generate_per_metric_umaps=False)
    
    # Save cell-level UMAP data
    df_cells_with_umap = pd.DataFrame({
        'cell_id': df_cells_clean['cell_id'],
        'experiment_condition': df_cells_clean['experiment_condition'],
        'channel': df_cells_clean['channel'],
        'n_tracks': df_cells_clean['n_tracks'],
        'umap_1': X_umap_cell[:, 0],
        'umap_2': X_umap_cell[:, 1]
    })
    df_cells_with_umap.to_csv(output_path / 'cell_level_data_with_umap.csv', index=False)
    print(f"\nSaved: cell_level_data_with_umap.csv")
    
    # Save aggregated cell-level data
    df_cells.to_csv(output_path / 'cell_level_aggregated.csv', index=False)
    print(f"Saved: cell_level_aggregated.csv")
    
    # ========================================================================
    # 5. AGGREGATE TO EXPERIMENT LEVEL
    # ========================================================================
    df_experiments = aggregate_to_experiment_level(df_tracks, feature_cols)
    
    # Get experiment-level feature columns (with _mean, _median, _std suffixes)
    exp_feature_cols = [col for col in df_experiments.columns
                        if any(col.endswith(suffix) for suffix in ['_mean', '_median', '_std'])]
    
    # Compute UMAP at experiment level
    print(f"\n{'='*80}")
    print(f"EXPERIMENT-LEVEL UMAP")
    print(f"{'='*80}")
    
    if len(df_experiments) > 1:
        X_umap_exp, df_exp_clean, X_scaled_exp, used_exp_feature_cols = compute_umap(
            df_experiments,
            exp_feature_cols,
            n_neighbors=min(3, len(df_experiments) - 1),
            min_dist=0.3,
            random_state=42,
            level='experiment'
        )
        
        # Create experiment-level plots
        exp_output_dir = output_path / 'experiment_level'
        create_track_level_umap_plots(X_umap_exp, df_exp_clean, exp_output_dir, used_exp_feature_cols, generate_per_metric_umaps=False)
        
        # Save experiment-level UMAP data
        df_exp_with_umap = pd.DataFrame({
            'experiment_condition': df_exp_clean['experiment_condition'],
            'n_cells': df_exp_clean['n_cells'],
            'n_tracks': df_exp_clean['n_tracks'],
            'umap_1': X_umap_exp[:, 0],
            'umap_2': X_umap_exp[:, 1]
        })
        df_exp_with_umap.to_csv(output_path / 'experiment_level_data_with_umap.csv', index=False)
        print(f"\nSaved: experiment_level_data_with_umap.csv")
    else:
        print(f"Only {len(df_experiments)} experiment condition(s) - skipping experiment-level UMAP")
    
    # Save aggregated experiment-level data
    df_experiments.to_csv(output_path / 'experiment_level_aggregated.csv', index=False)
    print(f"Saved: experiment_level_aggregated.csv")
    
    # ========================================================================
    # 6. SUMMARY
    # ========================================================================
    print(f"\n{'='*80}")
    print(f"ANALYSIS COMPLETE!")
    print(f"{'='*80}")
    print(f"\nOutput directory: {output_path}")
    print(f"\nGenerated files:")
    print(f"  Track level:")
    print(f"    - track_level/track_level_umap_by_condition.png")
    print(f"    - track_level/track_level_umap_by_channel.png")
    print(f"    - track_level/per_metric_umaps/ (20 individual metric plots)")
    print(f"    - track_level_data_with_umap.csv")
    print(f"\n  Cell level:")
    print(f"    - cell_level/cell_level_umap_by_condition.png")
    print(f"    - cell_level/cell_level_umap_by_channel.png")
    print(f"    - cell_level/per_metric_umaps/ (20 individual metric plots)")
    print(f"    - cell_level_data_with_umap.csv")
    print(f"    - cell_level_aggregated.csv ({len(df_cells)} cells)")
    print(f"\n  Experiment level:")
    print(f"    - experiment_level/experiment_level_umap_by_condition.png (if >= 2 experiments)")
    print(f"    - experiment_level/experiment_level_umap_by_channel.png (if >= 2 experiments)")
    print(f"    - experiment_level/per_metric_umaps/ (if >= 2 experiments)")
    print(f"    - experiment_level_data_with_umap.csv")
    print(f"    - experiment_level_aggregated.csv ({len(df_experiments)} experiment conditions)")


def create_behavior_percentage_barplots(df_tracks, output_dir):
    """
    Create barplots showing percentage of tracks with high diffusive behavior.
    
    Generates:
    1. Separate barplots for each channel (C0 and C1) showing 2 bars per experiment:
       - Tracks with perc_CD >= 0.95 (Confined Diffusive)
       - Tracks with perc_SD >= 0.95 (Subdiffusive)
    2. Combined comparison plot (C0 vs C1 side-by-side)
    
    Parameters:
    -----------
    df_tracks : pd.DataFrame
        Track-level data with perc_SD and perc_CD columns
    output_dir : Path
        Output directory for saving plots
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    print(f"\n{'='*80}")
    print(f"CREATING BEHAVIOR PERCENTAGE BARPLOTS")
    print(f"Showing percentage of tracks with perc_CD >= 0.95 or perc_SD >= 0.95")
    print(f"{'='*80}")
    
    # Get unique experiments and channels
    experiments = sort_experiments_by_concentration(df_tracks['experiment_condition'].unique())
    channels = sorted(df_tracks['channel'].unique())
    
    print(f"Experiments: {experiments}")
    print(f"Channels: {channels}")
    
    # Color scheme for diffusive types
    color_cd = '#2ecc71'  # Green for Confined Diffusive
    color_sd = '#e74c3c'  # Red for Subdiffusive
    
    # ========================================================================
    # 1. INDIVIDUAL CHANNEL PLOTS - TWO BARS PER EXPERIMENT
    # ========================================================================
    print(f"\n1. Creating barplots for individual channels (CD vs SD)...")
    
    # For each channel, create a plot
    for channel in channels:
        fig, ax = plt.subplots(figsize=(16, 8))
        
        # Filter data for this channel
        df_channel = df_tracks[df_tracks['channel'] == channel].copy()
        
        # Calculate percentage of tracks with high CD and high SD for each experiment
        data_cd = []
        data_sd = []
        
        for exp in experiments:
            df_exp = df_channel[df_channel['experiment_condition'] == exp]
            if len(df_exp) > 0:
                # Count tracks with perc_CD >= 0.95
                high_cd = (df_exp['perc_CD'] >= 0.95).sum()
                pct_cd = (high_cd / len(df_exp)) * 100
                
                # Count tracks with perc_SD >= 0.95
                high_sd = (df_exp['perc_SD'] >= 0.95).sum()
                pct_sd = (high_sd / len(df_exp)) * 100
                
                data_cd.append({'exp': exp, 'pct': pct_cd, 'count': high_cd, 'total': len(df_exp)})
                data_sd.append({'exp': exp, 'pct': pct_sd, 'count': high_sd, 'total': len(df_exp)})
        
        # Extract data for plotting
        exp_names = [d['exp'] for d in data_cd]
        pcts_cd = [d['pct'] for d in data_cd]
        pcts_sd = [d['pct'] for d in data_sd]
        
        # Create bar plot with 2 bars per experiment
        x_pos = np.arange(len(exp_names))
        width = 0.35
        
        bars_cd = ax.bar(x_pos - width/2, pcts_cd, width, label='perc_CD ≥ 0.95 (Confined Diffusive)', 
                         color=color_cd, alpha=0.8, edgecolor='black', linewidth=1.5)
        bars_sd = ax.bar(x_pos + width/2, pcts_sd, width, label='perc_SD ≥ 0.95 (Subdiffusive)', 
                         color=color_sd, alpha=0.8, edgecolor='black', linewidth=1.5)
        
        # Customize plot
        ax.set_xlabel('Experiment Condition', fontsize=FONT_SIZES['subtitle'], fontweight='bold')
        ax.set_ylabel('Percentage of Tracks (%)', fontsize=FONT_SIZES['subtitle'], fontweight='bold')
        ax.set_title(f'Diffusive Behavior Distribution - Channel {channel}', 
                    fontsize=FONT_SIZES['annotation'], fontweight='bold')
        ax.set_xticks(x_pos)
        ax.set_xticklabels(exp_names, rotation=45, ha='right', fontsize=FONT_SIZES['label'])
        ax.legend(fontsize=FONT_SIZES['label'], loc='best', framealpha=0.95)
        ax.grid(axis='y', alpha=0.3, linestyle='--')
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        
        # Add value labels on bars
        for bar, data in zip(bars_cd, data_cd):
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height,
                   f'{height:.1f}%\n({data["count"]}/{data["total"]})',
                   ha='center', va='bottom', fontsize=FONT_SIZES['annotation'], fontweight='bold')
        
        for bar, data in zip(bars_sd, data_sd):
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height,
                   f'{height:.1f}%\n({data["count"]}/{data["total"]})',
                   ha='center', va='bottom', fontsize=FONT_SIZES['annotation'], fontweight='bold')
        
        plt.tight_layout()
        plt.savefig(output_dir / f'behavior_high_both_channel_{channel}.png', 
                   dpi=300, bbox_inches='tight')
        print(f"  Saved: behavior_high_both_channel_{channel}.png")
        plt.close()
    
    # ========================================================================
    # 2. COMBINED COMPARISON (C0 vs C1)
    # ========================================================================
    print(f"\n2. Creating combined comparison plot (C0 vs C1)...")
    
    fig, ax = plt.subplots(figsize=(18, 8))
    
    x_pos = np.arange(len(experiments))
    width = 0.2  # Smaller width for 4 bars per experiment group (2 diffusion types × 2 channels)
    
    # Data for all combinations
    data_c0_cd = []
    data_c0_sd = []
    data_c1_cd = []
    data_c1_sd = []
    
    for exp in experiments:
        # C0 data
        df_c0 = df_tracks[(df_tracks['channel'] == 'C0') & (df_tracks['experiment_condition'] == exp)]
        if len(df_c0) > 0:
            pct_c0_cd = ((df_c0['perc_CD'] >= 0.95).sum() / len(df_c0)) * 100
            pct_c0_sd = ((df_c0['perc_SD'] >= 0.95).sum() / len(df_c0)) * 100
        else:
            pct_c0_cd = 0
            pct_c0_sd = 0
        
        # C1 data
        df_c1 = df_tracks[(df_tracks['channel'] == 'C1') & (df_tracks['experiment_condition'] == exp)]
        if len(df_c1) > 0:
            pct_c1_cd = ((df_c1['perc_CD'] >= 0.95).sum() / len(df_c1)) * 100
            pct_c1_sd = ((df_c1['perc_SD'] >= 0.95).sum() / len(df_c1)) * 100
        else:
            pct_c1_cd = 0
            pct_c1_sd = 0
        
        data_c0_cd.append(pct_c0_cd)
        data_c0_sd.append(pct_c0_sd)
        data_c1_cd.append(pct_c1_cd)
        data_c1_sd.append(pct_c1_sd)
    
    # Create grouped bars (4 bars per experiment)
    bars1 = ax.bar(x_pos - 1.5*width, data_c0_cd, width, label='C0 - Confined Diffusive', 
                   color=color_cd, alpha=0.8, edgecolor='black', linewidth=1.2)
    bars2 = ax.bar(x_pos - 0.5*width, data_c0_sd, width, label='C0 - Subdiffusive', 
                   color=color_sd, alpha=0.8, edgecolor='black', linewidth=1.2)
    bars3 = ax.bar(x_pos + 0.5*width, data_c1_cd, width, label='C1 - Confined Diffusive', 
                   color=color_cd, alpha=0.5, edgecolor='black', linewidth=1.2, hatch='//')
    bars4 = ax.bar(x_pos + 1.5*width, data_c1_sd, width, label='C1 - Subdiffusive', 
                   color=color_sd, alpha=0.5, edgecolor='black', linewidth=1.2, hatch='//')
    
    # Customize plot
    ax.set_xlabel('Experiment Condition', fontsize=FONT_SIZES['subtitle'], fontweight='bold')
    ax.set_ylabel('Percentage of Tracks (%)', fontsize=FONT_SIZES['subtitle'], fontweight='bold')
    ax.set_title('Diffusive Behavior Distribution - C0 vs C1 Comparison', 
                fontsize=FONT_SIZES['annotation'], fontweight='bold')
    ax.set_xticks(x_pos)
    ax.set_xticklabels(experiments, rotation=45, ha='right', fontsize=FONT_SIZES['label'])
    ax.legend(fontsize=FONT_SIZES['label'], loc='best', framealpha=0.95, ncol=2)
    ax.grid(axis='y', alpha=0.3, linestyle='--')
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    

    plt.tight_layout()
    plt.savefig(output_dir / f'behavior_high_both_comparison_c0_vs_c1.png', 
               dpi=300, bbox_inches='tight')
    print(f"  Saved: behavior_high_both_comparison_c0_vs_c1.png")
    plt.close()
    
    # ========================================================================
    # 3. PRINT SUMMARY TABLE
    # ========================================================================
    print(f"\n{'='*80}")
    print(f"SUMMARY: Percentage of Tracks with High Diffusive Behavior")
    print(f"{'='*80}")
    
    for channel in channels:
        print(f"\nChannel {channel}:")
        print(f"{'Experiment':<50} {'CD ≥ 0.95':<20} {'SD ≥ 0.95':<20}")
        print(f"{'-'*90}")
        
        df_channel = df_tracks[df_tracks['channel'] == channel]
        for exp in experiments:
            df_exp = df_channel[df_channel['experiment_condition'] == exp]
            if len(df_exp) > 0:
                pct_cd = ((df_exp['perc_CD'] >= 0.95).sum() / len(df_exp)) * 100
                pct_sd = ((df_exp['perc_SD'] >= 0.95).sum() / len(df_exp)) * 100
                count_cd = (df_exp['perc_CD'] >= 0.95).sum()
                count_sd = (df_exp['perc_SD'] >= 0.95).sum()
                print(f"{exp:<50} {pct_cd:>6.1f}% ({count_cd:>3}/{len(df_exp):<3}) {pct_sd:>6.1f}% ({count_sd:>3}/{len(df_exp):<3})")
    
    print(f"\n{'='*80}")
    print(f"BEHAVIOR PLOTS COMPLETE!")
    print(f"{'='*80}")
    print(f"\nOutput directory: {output_dir}")
    print(f"\nGenerated plots:")
    for channel in channels:
        print(f"  - behavior_high_both_channel_{channel}.png")
    print(f"  - behavior_high_both_comparison_c0_vs_c1.png")


def create_diffusive_type_histograms(df_tracks, output_dir):
    """
    Create histograms and distribution plots for diffusive type metrics (perc_ND, perc_DM, perc_CD, perc_SD)
    showing differences between channels by experiment condition.
    
    The goal is to show that one channel has more freely diffusing behavior (higher perc_ND)
    while the other channel has more confined/subdiffusive behavior (higher perc_CD/perc_SD),
    with the relationship depending on the concentration of the experiment.
    
    Generates per-experiment plots with histograms for each channel showing all 4 diffusion types.
    
    Parameters:
    -----------
    df_tracks : pd.DataFrame
        Track-level data with perc_ND, perc_DM, perc_CD, perc_SD columns
    output_dir : Path
        Output directory for saving plots
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    print(f"\n{'='*80}")
    print(f"CREATING DIFFUSIVE TYPE DISTRIBUTION HISTOGRAMS")
    print(f"{'='*80}")
    print(f"Analyzing diffusion types (ND, DM, CD, SD) per channel per experiment")
    
    # Diffusion type metrics
    diffusion_metrics = ['perc_ND', 'perc_DM', 'perc_CD', 'perc_SD']
    metric_names = {
        'perc_ND': 'Normal Diffusion (ND)',
        'perc_DM': 'Directed Motion (DM)',
        'perc_CD': 'Confined Diffusion (CD)',
        'perc_SD': 'Subdiffusion (SD)'
    }
    
    # Colors for diffusion types
    metric_colors = {
        'perc_ND': '#2ecc71',  # Green - freely diffusing
        'perc_DM': '#3498db',  # Blue - directed motion
        'perc_CD': '#f39c12',  # Orange - confined
        'perc_SD': '#e74c3c'   # Red - subdiffusive (slowest)
    }
    
    # Check if all metrics exist
    missing_metrics = [m for m in diffusion_metrics if m not in df_tracks.columns]
    if missing_metrics:
        print(f"WARNING: Missing metrics {missing_metrics}, skipping diffusive type analysis")
        return
    
    # Get unique experiments and channels
    experiments = sort_experiments_by_concentration(df_tracks['experiment_condition'].unique())
    channels = sorted(df_tracks['channel'].unique())
    
    print(f"\nExperiments ({len(experiments)}): {experiments}")
    print(f"Channels ({len(channels)}): {channels}")
    
    # ========================================================================
    # 1. PER-EXPERIMENT COMPARISON PLOTS (histograms side-by-side)
    # ========================================================================
    print(f"\n1. Creating per-experiment comparison plots...")
    
    for exp_idx, exp in enumerate(experiments, 1):
        print(f"   Processing experiment {exp_idx}/{len(experiments)}: {exp}")
        
        df_exp = df_tracks[df_tracks['experiment_condition'] == exp]
        
        # Create figure with 4 subplots (one per channel pair, showing all 4 diffusion types)
        if len(channels) == 2:
            fig, axes = plt.subplots(2, 2, figsize=(16, 12))
            axes = axes.flatten()
        else:
            fig, axes = plt.subplots(1, len(channels), figsize=(8*len(channels), 6))
            if len(channels) == 1:
                axes = [axes]
        
        # For each channel, create a comparison visualization
        for ch_idx, channel in enumerate(channels):
            ax = axes[ch_idx]
            df_channel = df_exp[df_exp['channel'] == channel]
            
            # Check if this is C1 at 0 concentration with no data
            is_c1_zero_conc = (channel == 'C1' and 
                               '0nM_' in exp and 
                               len(df_channel) == 0)
            
            if len(df_channel) == 0 and not is_c1_zero_conc:
                ax.text(0.5, 0.5, f'No data for {channel}', 
                       ha='center', va='center', fontsize=FONT_SIZES['label'], transform=ax.transAxes)
                ax.set_title(f'Channel {channel}', fontsize=FONT_SIZES['tick'], fontweight='bold')
                ax.axis('off')
                continue
            
            # Prepare data for stacked histogram or side-by-side bars
            # Create bins for histogram
            bins = np.linspace(0, 1, 21)  # 20 bins from 0 to 1
            
            # Create bar plot showing average percentage of each diffusion type
            avg_values = []
            std_values = []
            for metric in diffusion_metrics:
                avg_values.append(df_channel[metric].mean())
                std_values.append(df_channel[metric].std())
            
            x_pos = np.arange(len(diffusion_metrics))
            width = 0.6
            
            bars = ax.bar(x_pos, avg_values, width, 
                         color=[metric_colors[m] for m in diffusion_metrics],
                         alpha=0.8, edgecolor='black', linewidth=1.5)
            
            # Customize
            ax.set_ylabel('Percentage (%)', fontsize=FONT_SIZES['label'], fontweight='bold')
            ax.set_xlabel('Diffusion Type', fontsize=FONT_SIZES['label'], fontweight='bold')
            n_tracks = len(df_channel)
            ax.set_title(f'Channel {channel} - {exp}\n(n={n_tracks} tracks)', 
                        fontsize=FONT_SIZES['tick'], fontweight='bold')
            ax.set_xticks(x_pos)
            ax.set_xticklabels(['ND', 'DM', 'CD', 'SD'], fontsize=FONT_SIZES['label'], fontweight='bold')
            
            # Set y-axis limits safely (handle case where all values are 0 or NaN)
            max_val = np.nanmax(avg_values) if np.any(np.isfinite(avg_values)) else 0.1
            if max_val <= 0 or not np.isfinite(max_val):
                max_val = 0.1
            ax.set_ylim(0, max_val * 1.2)
            
            ax.grid(axis='y', alpha=0.3, linestyle='--')
            ax.spines['top'].set_visible(False)
            ax.spines['right'].set_visible(False)
            
            # Add value labels on bars
            for bar, val, std in zip(bars, avg_values, std_values):
                height = bar.get_height()
                ax.text(bar.get_x() + bar.get_width()/2., height,
                       f'{val:.1f}%\n±{std:.1f}%',
                       ha='center', va='bottom', fontsize=FONT_SIZES['annotation'], fontweight='bold')
        
        # Hide unused subplots if channels < subplots
        for idx in range(len(channels), len(axes)):
            axes[idx].axis('off')
        
        plt.suptitle(f'Diffusion Type Distribution - {exp}', fontsize=FONT_SIZES['annotation'], fontweight='bold', y=0.995)
        plt.tight_layout()
        plt.savefig(output_dir / f'diffusion_types_{exp_idx:02d}_{exp}.png', 
                   dpi=300, bbox_inches='tight')
        print(f"     Saved: diffusion_types_{exp_idx:02d}_{exp}.png")
        plt.close()
    
    # ========================================================================
    # 2. DISTRIBUTION HISTOGRAMS PER EXPERIMENT (one metric at a time, overlaid)
    # ========================================================================
    print(f"\n2. Creating overlaid normalized distribution histograms per metric per experiment...")
    
    for exp_idx, exp in enumerate(experiments, 1):
        df_exp = df_tracks[df_tracks['experiment_condition'] == exp]
        
        # Create a figure for each metric showing overlaid distribution for all channels
        for metric in diffusion_metrics:
            fig, ax = plt.subplots(figsize=(12, 6))
            
            # Colors for channels
            channel_colors = {'C0': '#1f77b4', 'C1': '#ff7f0e'}  # Blue for C0, Orange for C1
            
            # Plot overlaid histograms for all channels
            for channel in channels:
                df_channel = df_exp[df_exp['channel'] == channel]
                
                if len(df_channel) == 0:
                    continue
                
                # Get data
                data = df_channel[metric].values
                data_clean = data[np.isfinite(data)]
                
                if len(data_clean) == 0:
                    continue
                
                # Create histogram with density normalization (normalized to max = 1)
                counts, bins_edges = np.histogram(data_clean, bins=20, density=False)
                
                # Normalize counts to max = 1
                max_count = np.max(counts)
                normalized_counts = counts / max_count if max_count > 0 else counts
                
                # Calculate bin centers for plotting
                bin_centers = (bins_edges[:-1] + bins_edges[1:]) / 2
                bin_width = bins_edges[1] - bins_edges[0]
                
                # Plot as step histogram
                ax.step(bin_centers, normalized_counts, where='mid', linewidth=2.5, 
                       label=f'Channel {channel} (n={len(df_channel)})',
                       color=channel_colors.get(channel, '#666666'), alpha=0.7)
                ax.fill_between(bin_centers, normalized_counts, step='mid', 
                               color=channel_colors.get(channel, '#666666'), alpha=0.2)
                
                # Add statistics
                mean_val = np.nanmean(data)
                median_val = np.nanmedian(data)
                std_val = np.nanstd(data)
                
                ax.axvline(mean_val, color=channel_colors.get(channel, '#666666'), 
                          linestyle='--', linewidth=2, alpha=0.7)
            
            # Customize plot
            ax.set_xlabel(metric, fontsize=FONT_SIZES['tick'], fontweight='bold')
            ax.set_ylabel('Normalized Frequency (max=1)', fontsize=FONT_SIZES['tick'], fontweight='bold')
            ax.set_title(f'{metric_names[metric]} Distribution - {exp}', 
                        fontsize=FONT_SIZES['subtitle'], fontweight='bold')
            ax.legend(fontsize=FONT_SIZES['label'], loc='best', framealpha=0.95)
            ax.grid(axis='y', alpha=0.3, linestyle='--')
            ax.spines['top'].set_visible(False)
            ax.spines['right'].set_visible(False)
            ax.set_ylim(0, 1.1)
            
            plt.tight_layout()
            
            # Safe filename
            safe_exp_name = exp.replace('/', '_').replace('\\', '_').replace(':', '_')
            plt.savefig(output_dir / f'histogram_{metric}_{exp_idx:02d}_{safe_exp_name}.png', 
                       dpi=300, bbox_inches='tight')
            plt.close()
    
    print(f"     Saved {len(experiments) * len(diffusion_metrics)} overlaid histograms")

    
    # ========================================================================
    # 3. BOX PLOT COMPARISON (all channels, one metric at a time)
    # ========================================================================
    print(f"\n3. Creating box plot comparisons across all experiments...")
    
    for metric in diffusion_metrics:
        fig, ax = plt.subplots(figsize=(16, 8))
        
        # Prepare data for box plot
        data_to_plot = []
        positions = []
        colors = []
        labels = []
        
        pos = 0
        for exp_idx, exp in enumerate(experiments):
            df_exp = df_tracks[df_tracks['experiment_condition'] == exp]
            
            for ch_idx, channel in enumerate(channels):
                df_channel = df_exp[df_exp['channel'] == channel]
                
                if len(df_channel) > 0:
                    data = df_channel[metric].values
                    data_clean = data[np.isfinite(data)]
                    
                    if len(data_clean) > 0:
                        data_to_plot.append(data_clean)
                        positions.append(pos)
                        colors.append(CHANNEL_COLORS[channel])
                        labels.append(f'{exp}\n{channel}')
                        pos += 1
            
            # Add space between experiment groups
            pos += 0.5
        
        # Create box plot
        bp = ax.boxplot(data_to_plot, positions=positions, widths=0.6,
                       patch_artist=True, showmeans=True,
                       meanprops=dict(marker='D', markerfacecolor='red', markersize=8, markeredgecolor='darkred'))
        
        # Color the boxes
        for patch, color in zip(bp['boxes'], colors):
            patch.set_facecolor(color)
            patch.set_alpha(0.7)
            patch.set_edgecolor('black')
            patch.set_linewidth(1.5)
        
        # Format other elements
        for whisker in bp['whiskers']:
            whisker.set(linewidth=1.5, color='black')
        for cap in bp['caps']:
            cap.set(linewidth=1.5, color='black')
        for median in bp['medians']:
            median.set(linewidth=2, color='darkblue')
        
        ax.set_ylabel(metric, fontsize=FONT_SIZES['tick'], fontweight='bold')
        ax.set_title(f'{metric_names[metric]} Across All Experiments', fontsize=FONT_SIZES['tick'], fontweight='bold')
        ax.set_xticks(positions)
        ax.set_xticklabels(labels, rotation=45, ha='right', fontsize=FONT_SIZES['annotation'])
        ax.grid(axis='y', alpha=0.3, linestyle='--')
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        
        # Add legend for colors
        from matplotlib.patches import Patch
        legend_elements = [
            Patch(facecolor=CHANNEL_COLORS['C0'], alpha=0.7, edgecolor='black', label='Channel C0'),
            Patch(facecolor=CHANNEL_COLORS['C1'], alpha=0.7, edgecolor='black', label='Channel C1')
        ]
        ax.legend(handles=legend_elements, fontsize=FONT_SIZES['label'], loc='best', framealpha=0.95)
        
        plt.tight_layout()
        plt.savefig(output_dir / f'boxplot_{metric}_comparison.png', dpi=300, bbox_inches='tight')
        print(f"   Saved: boxplot_{metric}_comparison.png")
        plt.close()
    
    # ========================================================================
    # 4. SUMMARY STATISTICS TABLE
    # ========================================================================
    print(f"\n{'='*80}")
    print(f"SUMMARY: DIFFUSION TYPE STATISTICS")
    print(f"{'='*80}")
    
    summary_data = []
    
    for exp in experiments:
        df_exp = df_tracks[df_tracks['experiment_condition'] == exp]
        
        print(f"\n{exp}")
        print(f"{'Metric':<20} {'C0 Mean':<15} {'C0 Std':<15} {'C1 Mean':<15} {'C1 Std':<15} {'Δ Mean (C1-C0)':<15}")
        print(f"{'-'*80}")
        
        for metric in diffusion_metrics:
            c0_data = df_exp[df_exp['channel'] == 'C0'][metric]
            c1_data = df_exp[df_exp['channel'] == 'C1'][metric]
            
            c0_mean = c0_data.mean()
            c0_std = c0_data.std()
            c1_mean = c1_data.mean()
            c1_std = c1_data.std()
            delta = c1_mean - c0_mean
            
            print(f"{metric:<20} {c0_mean:>6.3f}±{c0_std:>5.3f}  {c1_mean:>6.3f}±{c1_std:>5.3f}  {delta:>+6.3f}")
            
            summary_data.append({
                'experiment': exp,
                'metric': metric,
                'c0_mean': c0_mean,
                'c0_std': c0_std,
                'c1_mean': c1_mean,
                'c1_std': c1_std,
                'delta': delta
            })
    
    # Save summary table
    df_summary = pd.DataFrame(summary_data)
    summary_csv = output_dir / 'diffusion_types_summary.csv'
    df_summary.to_csv(summary_csv, index=False)
    print(f"\nSaved: diffusion_types_summary.csv")
    
    print(f"\n{'='*80}")
    print(f"DIFFUSIVE TYPE HISTOGRAMS COMPLETE!")
    print(f"{'='*80}")
    print(f"\nOutput directory: {output_dir}")
    print(f"\nGenerated files:")
    print(f"  - Per-experiment comparisons: diffusion_types_*.png ({len(experiments)} files)")
    print(f"  - Distribution histograms: histogram_*.png ({len(experiments) * len(diffusion_metrics)} files)")
    print(f"  - Box plot comparisons: boxplot_*.png ({len(diffusion_metrics)} files)")
    print(f"  - Summary statistics: diffusion_types_summary.csv")


def analyze_metric_differences(df_tracks, feature_cols, output_dir):
    """
    Analyze which metrics differ the most between experiments.
    Analysis is performed PER CHANNEL since C0 and C1 measure different things.
    
    Computes:
    1. Effect size (Cohen's d) for each metric between consecutive concentrations
    2. Variance explained (eta-squared) for each metric across all experiments
    3. Statistical significance (ANOVA p-values)
    4. Generates plots showing top differentiating metrics
    5. Creates summary CSV with rankings
    
    Parameters:
    -----------
    df_tracks : pd.DataFrame
        Track-level data with 'experiment_condition' and 'channel' columns
    feature_cols : list
        Feature column names to analyze
    output_dir : Path
        Output directory for saving results
    """
    from scipy import stats
    
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    print(f"\n{'='*80}")
    print(f"ANALYZING METRIC DIFFERENCES BETWEEN EXPERIMENTS (PER CHANNEL)")
    print(f"{'='*80}")
    
    # Get sorted experiments by concentration
    experiments = sort_experiments_by_concentration(df_tracks['experiment_condition'].unique())
    
    print(f"Comparing {len(experiments)} experiments:")
    for exp in experiments:
        print(f"  - {exp}")
    
    # Get unique channels
    channels = sorted(df_tracks['channel'].unique())
    print(f"\nAnalyzing {len(channels)} channel(s): {channels}")
    
    # ========================================================================
    # ANALYZE EACH CHANNEL SEPARATELY
    # ========================================================================
    
    for channel in channels:
        print(f"\n{'='*80}")
        print(f"CHANNEL {channel} ANALYSIS")
        print(f"{'='*80}")
        
        # Create channel-specific output directory
        channel_output_dir = output_dir / f'channel_{channel}'
        channel_output_dir.mkdir(parents=True, exist_ok=True)
        
        # Filter data for this channel
        df_channel = df_tracks[df_tracks['channel'] == channel].copy()
        
        print(f"Channel {channel} data: {len(df_channel)} tracks")
        
        # ====================================================================
        # 1. CALCULATE EFFECT SIZES AND VARIANCE EXPLAINED
        # ====================================================================
        print(f"\n1. Computing effect sizes and variance explained for each metric...")
        
        metric_stats = []
        
        for metric in feature_cols:
            if metric not in df_channel.columns:
                continue
            
            # Get data for each experiment
            experiment_data = []
            for exp in experiments:
                data = df_channel[df_channel['experiment_condition'] == exp][metric].values
                data_clean = data[np.isfinite(data)]
                if len(data_clean) > 0:
                    experiment_data.append(data_clean)
                else:
                    experiment_data.append(np.array([]))
            
            # Skip metrics with insufficient data
            if len([d for d in experiment_data if len(d) > 0]) < 2:
                continue
            
            # Calculate variance explained (eta-squared) using ANOVA
            try:
                # ANOVA
                f_stat, p_value = stats.f_oneway(*[d for d in experiment_data if len(d) > 0])
                
                # Calculate eta-squared (effect size)
                all_data = np.concatenate(experiment_data)
                grand_mean = np.mean(all_data)
                
                # Between-group variance
                ss_between = 0
                for data in experiment_data:
                    if len(data) > 0:
                        ss_between += len(data) * (np.mean(data) - grand_mean) ** 2
                
                # Total variance
                ss_total = np.sum((all_data - grand_mean) ** 2)
                
                eta_squared = ss_between / ss_total if ss_total > 0 else 0
                
                # Calculate Cohen's d between first and last experiment
                first_exp_data = experiment_data[0]
                last_exp_data = experiment_data[-1]
                
                if len(first_exp_data) > 0 and len(last_exp_data) > 0:
                    mean_diff = np.mean(last_exp_data) - np.mean(first_exp_data)
                    pooled_std = np.sqrt(
                        (np.std(first_exp_data) ** 2 + np.std(last_exp_data) ** 2) / 2
                    )
                    cohen_d = mean_diff / pooled_std if pooled_std > 0 else 0
                else:
                    cohen_d = 0
                
                metric_stats.append({
                    'metric': metric,
                    'eta_squared': eta_squared,
                    'f_statistic': f_stat,
                    'p_value': p_value,
                    'cohen_d': abs(cohen_d),
                    'mean_diff_low_to_high': mean_diff if len(first_exp_data) > 0 and len(last_exp_data) > 0 else np.nan
                })
            
            except Exception as e:
                print(f"  Warning: Could not compute stats for {metric}: {e}")
                continue
        
        # Sort by effect size (eta-squared)
        df_stats = pd.DataFrame(metric_stats)
        df_stats = df_stats.sort_values('eta_squared', ascending=False)
        
        print(f"Computed statistics for {len(df_stats)} metrics")
        
        # ====================================================================
        # 2. IDENTIFY TOP DIFFERENTIATING METRICS
        # ====================================================================
        print(f"\n2. Top 20 metrics with highest variance explained (eta-squared):")
        cohens_d_label = "Cohen's d"
        print(f"{'Rank':<5} {'Metric':<30} {'η²':<10} {cohens_d_label:<10} {'p-value':<12} {'Diff (Low→High)':<15}")
        print(f"{'-'*82}")
        
        top_metrics = df_stats.head(20)
        for rank, (idx, row) in enumerate(top_metrics.iterrows(), 1):
            sig = '***' if row['p_value'] < 0.001 else '**' if row['p_value'] < 0.01 else '*' if row['p_value'] < 0.05 else 'ns'
            print(f"{rank:<5} {row['metric']:<30} {row['eta_squared']:>8.4f}  {row['cohen_d']:>8.4f}  {row['p_value']:>10.2e}{sig:<2} {row['mean_diff_low_to_high']:>14.4f}")
        
        # ====================================================================
        # 3. VISUALIZE TOP METRICS
        # ====================================================================
        print(f"\n3. Creating visualization of top metrics...")
        
        # Plot 1: Bar chart of eta-squared for top 15 metrics
        fig, ax = plt.subplots(figsize=(14, 8))
        
        top_15 = df_stats.head(15)
        colors = plt.cm.RdYlGn(np.linspace(0.3, 0.9, len(top_15)))
        
        bars = ax.barh(range(len(top_15)), top_15['eta_squared'].values, color=colors, edgecolor='black', linewidth=1.5)
        
        ax.set_yticks(range(len(top_15)))
        ax.set_yticklabels(top_15['metric'].values, fontsize=FONT_SIZES['label'])
        ax.set_xlabel('Variance Explained (η²)', fontsize=FONT_SIZES['tick'], fontweight='bold')
        ax.set_title(f'Top 15 Metrics Differentiating Experiments - Channel {channel}\n(Ranked by Effect Size)', fontsize=FONT_SIZES['tick'], fontweight='bold')
        ax.invert_yaxis()
        ax.grid(axis='x', alpha=0.3, linestyle='--')
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        
        # Add value labels
        for i, (bar, val) in enumerate(zip(bars, top_15['eta_squared'].values)):
            ax.text(val, i, f' {val:.4f}', va='center', fontweight='bold', fontsize=FONT_SIZES['tick'])
        
        plt.tight_layout()
        plt.savefig(channel_output_dir / 'top_metrics_eta_squared.png', dpi=300, bbox_inches='tight')
        print(f"  Saved: channel_{channel}/top_metrics_eta_squared.png")
        plt.close()
        
        # Plot 2: Distribution of top 6 metrics across experiments
        fig, axes = plt.subplots(2, 3, figsize=(18, 10))
        axes = axes.flatten()
        
        top_6_metrics = df_stats.head(6)['metric'].values
        
        for ax_idx, metric in enumerate(top_6_metrics):
            ax = axes[ax_idx]
            
            # Create box plot for this metric
            data_by_exp = []
            exp_labels = []
            
            for exp in experiments:
                data = df_channel[df_channel['experiment_condition'] == exp][metric].values
                data_clean = data[np.isfinite(data)]
                if len(data_clean) > 0:
                    data_by_exp.append(data_clean)
                    exp_labels.append(exp)
            
            if len(data_by_exp) > 0:
                bp = ax.boxplot(data_by_exp, labels=exp_labels, patch_artist=True, showmeans=True,
                              meanprops=dict(marker='D', markerfacecolor='red', markersize=6, markeredgecolor='darkred'))
                
                # Color the boxes
                for patch in bp['boxes']:
                    patch.set_facecolor('#3498db')
                    patch.set_alpha(0.7)
                
                ax.set_xlabel('Experiment Condition', fontsize=FONT_SIZES['label'], fontweight='bold')
                ax.set_ylabel(metric, fontsize=FONT_SIZES['label'], fontweight='bold')
                ax.set_title(f'{metric}\n(η² = {df_stats[df_stats["metric"] == metric]["eta_squared"].values[0]:.4f})',
                            fontsize=FONT_SIZES['label'], fontweight='bold')
                ax.tick_params(axis='x', rotation=45)
                ax.grid(axis='y', alpha=0.3, linestyle='--')
                ax.spines['top'].set_visible(False)
                ax.spines['right'].set_visible(False)
        
        plt.suptitle(f'Distribution of Top 6 Differentiating Metrics Across Experiments - Channel {channel}', 
                    fontsize=FONT_SIZES['subtitle'], fontweight='bold', y=0.995)
        plt.tight_layout()
        plt.savefig(channel_output_dir / 'top_metrics_distributions.png', dpi=300, bbox_inches='tight')
        print(f"  Saved: channel_{channel}/top_metrics_distributions.png")
        plt.close()
        
        # Plot 3: Volcano plot (eta-squared vs Cohen's d)
        fig, ax = plt.subplots(figsize=(12, 8))
        
        # Color points by significance
        colors_volcano = ['red' if p < 0.05 else 'gray' for p in df_stats['p_value']]
        sizes = [100 if p < 0.05 else 50 for p in df_stats['p_value']]
        
        scatter = ax.scatter(df_stats['cohen_d'], df_stats['eta_squared'], 
                            c=colors_volcano, s=sizes, alpha=0.6, edgecolors='black', linewidth=0.5)
        
        # Add labels for top metrics
        for idx, row in df_stats.head(10).iterrows():
            ax.annotate(row['metric'], (row['cohen_d'], row['eta_squared']),
                       fontsize=FONT_SIZES['annotation'], alpha=0.7, xytext=(5, 5), textcoords='offset points')
        
        ax.set_xlabel("Cohen's d (Effect Size)", fontsize=FONT_SIZES['tick'], fontweight='bold')
        ax.set_ylabel('Variance Explained (η²)', fontsize=FONT_SIZES['tick'], fontweight='bold')
        ax.set_title(f'Metric Differentiation Analysis - Channel {channel}\n(Red = p < 0.05, Larger points = significant)', 
                    fontsize=FONT_SIZES['subtitle'], fontweight='bold')
        ax.grid(alpha=0.3, linestyle='--')
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        
        plt.tight_layout()
        plt.savefig(channel_output_dir / 'metric_volcano_plot.png', dpi=300, bbox_inches='tight')
        print(f"  Saved: channel_{channel}/metric_volcano_plot.png")
        plt.close()
        
        # ====================================================================
        # 4. SAVE SUMMARY TO CSV
        # ====================================================================
        df_stats_save = df_stats.copy()
        df_stats_save['p_value'] = df_stats_save['p_value'].apply(lambda x: f'{x:.2e}')
        df_stats_save = df_stats_save.round(6)
        
        summary_csv = channel_output_dir / 'metric_differences_analysis.csv'
        df_stats_save.to_csv(summary_csv, index=False)
        print(f"\n  Saved full analysis: channel_{channel}/metric_differences_analysis.csv")
        
        # ====================================================================
        # CHANNEL SUMMARY
        # ====================================================================
        print(f"\n{'='*80}")
        print(f"CHANNEL {channel} ANALYSIS COMPLETE!")
        print(f"{'='*80}")
        print(f"\nKey Findings:")
        print(f"  Top differentiating metric: {df_stats.iloc[0]['metric']} (η² = {df_stats.iloc[0]['eta_squared']:.4f})")
        print(f"  Number of significant metrics (p < 0.05): {(df_stats['p_value'] < 0.05).sum()}")
        print(f"  Number of metrics with η² > 0.1: {(df_stats['eta_squared'] > 0.1).sum()}")
        print(f"\nOutput directory: {channel_output_dir}")
        print(f"Files saved:")
        print(f"  - top_metrics_eta_squared.png")
        print(f"  - top_metrics_distributions.png")
        print(f"  - metric_volcano_plot.png")
        print(f"  - metric_differences_analysis.csv")
        print(f"{'='*80}\n")


def analyze_concentration_trends(df_tracks, feature_cols, output_dir):
    """
    Analyze which metrics increase or decrease with Cetuximab concentration.
    Analysis is done PER CHANNEL since C0 and C1 measure different things.
    
    Parameters:
    -----------
    df_tracks : pd.DataFrame
        Tracks data with columns: experiment_condition, channel, and feature columns
    feature_cols : list
        List of feature column names to analyze
    output_dir : Path or str
        Output directory for results
    """
    from pathlib import Path
    from scipy.stats import spearmanr, pearsonr
    import numpy as np
    
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    print(f"\n{'='*80}")
    print(f"CONCENTRATION TREND ANALYSIS (PER CHANNEL)")
    print(f"{'='*80}")
    
    # Extract concentration values for each experiment
    experiment_conditions = df_tracks['experiment_condition'].unique()
    
    conc_mapping = {}
    for cond in experiment_conditions:
        conc, drug = extract_concentration_from_condition(cond)
        conc_mapping[cond] = conc
    
    # Create concentration column
    df_analysis = df_tracks.copy()
    df_analysis['concentration'] = df_analysis['experiment_condition'].map(conc_mapping)
    
    # Filter out unknown concentrations (inf values)
    df_analysis = df_analysis[df_analysis['concentration'] != float('inf')]
    
    # Get unique channels
    channels = sorted(df_analysis['channel'].unique())
    
    all_trends = {}
    
    # ========================================================================
    # ANALYZE PER CHANNEL
    # ========================================================================
    for channel in channels:
        print(f"\n1. Analyzing concentration trends for {channel}...")
        
        df_channel = df_analysis[df_analysis['channel'] == channel]
        
        correlation_stats = []
        
        for metric in feature_cols:
            # Skip if metric not in data
            if metric not in df_channel.columns:
                continue
            
            # Get valid data (remove NaN)
            valid_mask = df_channel[metric].notna() & df_channel['concentration'].notna()
            if valid_mask.sum() < 10:  # Need at least 10 points for correlation
                continue
            
            conc_vals = df_channel.loc[valid_mask, 'concentration'].values
            metric_vals = df_channel.loc[valid_mask, metric].values
            
            # Additional check: remove any remaining inf or nan values
            valid_finite_mask = np.isfinite(conc_vals) & np.isfinite(metric_vals)
            if valid_finite_mask.sum() < 10:
                continue
            
            conc_vals = conc_vals[valid_finite_mask]
            metric_vals = metric_vals[valid_finite_mask]
            
            # Convert concentration to log scale for correlation analysis
            log_conc_vals = np.log10(conc_vals)
            
            # Calculate Pearson correlation (for linear trend with log-concentration)
            try:
                pearson_r, pearson_p = pearsonr(log_conc_vals, metric_vals)
            except (ValueError, FloatingPointError):
                # Skip metrics that can't be correlated (e.g., constant values)
                continue
            
            # Calculate Spearman correlation (for monotonic trend, more robust)
            try:
                spearman_r, spearman_p = spearmanr(log_conc_vals, metric_vals)
            except (ValueError, FloatingPointError):
                # Skip metrics that can't be correlated
                continue
            
            # Calculate mean values per concentration
            concentration_means = {}
            for conc in sorted(df_channel['concentration'].unique()):
                conc_data = df_channel[df_channel['concentration'] == conc][metric]
                if len(conc_data) > 0:
                    concentration_means[conc] = conc_data.mean()
            
            # Determine trend direction
            if len(concentration_means) >= 2:
                concs = sorted(concentration_means.keys())
                values = [concentration_means[c] for c in concs]
                trend_direction = "Increasing" if values[-1] > values[0] else "Decreasing"
            else:
                trend_direction = "Unknown"
            
            correlation_stats.append({
                'metric': metric,
                'channel': channel,
                'pearson_r': pearson_r,
                'pearson_p': pearson_p,
                'spearman_r': spearman_r,
                'spearman_p': spearman_p,
                'trend': trend_direction,
                'min_value': df_channel[metric].min(),
                'max_value': df_channel[metric].max(),
                'n_samples': valid_mask.sum()
            })
        
        # Check if we have any valid correlations
        if not correlation_stats:
            print(f"  WARNING: No valid correlations found for channel {channel}")
            continue
        
        df_trends_channel = pd.DataFrame(correlation_stats)
        
        # Sort by absolute Spearman correlation (more robust for non-linear relationships)
        df_trends_channel['abs_spearman_r'] = df_trends_channel['spearman_r'].abs()
        df_trends_channel = df_trends_channel.sort_values('abs_spearman_r', ascending=False)
        
        all_trends[channel] = df_trends_channel
        
        # Print key findings for this channel
        print(f"\n2. Key Findings for {channel}:")
        print(f"\n  INCREASING WITH CONCENTRATION (top 10):")
        print(f"  {'-'*76}")
        
        increasing = df_trends_channel[(df_trends_channel['trend'] == 'Increasing') & (df_trends_channel['spearman_p'] < 0.05)]
        if len(increasing) > 0:
            for idx, row in increasing.head(10).iterrows():
                print(f"    {row['metric']:40} | ρ = {row['spearman_r']:7.4f} | p = {row['spearman_p']:.2e}")
        else:
            print(f"    No significant increasing trends found (p < 0.05)")
        
        print(f"\n  DECREASING WITH CONCENTRATION (top 10):")
        print(f"  {'-'*76}")
        
        decreasing = df_trends_channel[(df_trends_channel['trend'] == 'Decreasing') & (df_trends_channel['spearman_p'] < 0.05)]
        if len(decreasing) > 0:
            for idx, row in decreasing.head(10).iterrows():
                print(f"    {row['metric']:40} | ρ = {row['spearman_r']:7.4f} | p = {row['spearman_p']:.2e}")
        else:
            print(f"    No significant decreasing trends found (p < 0.05)")
    
    # ========================================================================
    # VISUALIZATION PER CHANNEL
    # ========================================================================
    print(f"\n3. Creating visualizations per channel...")
    
    # Plot 1: Correlation strength heatmap for each channel
    for channel in channels:
        # Skip if no valid correlations for this channel
        if channel not in all_trends:
            print(f"  Skipping {channel} (no valid correlations)")
            continue
        
        df_trends = all_trends[channel]
        
        fig, axes = plt.subplots(1, 2, figsize=(16, 10))
        
        # Sort metrics by increasing trend correlation
        df_increasing = df_trends[df_trends['trend'] == 'Increasing'].head(15)
        df_decreasing = df_trends[df_trends['trend'] == 'Decreasing'].head(15)
        
        # Plot increasing metrics
        if len(df_increasing) > 0:
            ax = axes[0]
            colors_inc = ['green' if p < 0.05 else 'lightgreen' for p in df_increasing['spearman_p']]
            bars = ax.barh(range(len(df_increasing)), df_increasing['spearman_r'].values, color=colors_inc, edgecolor='black', linewidth=0.5)
            ax.set_yticks(range(len(df_increasing)))
            ax.set_yticklabels(df_increasing['metric'].values, fontsize=FONT_SIZES['tick'])
            ax.set_xlabel('Spearman Correlation (ρ)', fontsize=FONT_SIZES['label'], fontweight='bold')
            ax.set_title(f'{channel}: Metrics INCREASING with Concentration\n(Dark green = p < 0.05)', fontsize=FONT_SIZES['tick'], fontweight='bold')
            ax.axvline(x=0, color='black', linestyle='-', linewidth=0.8)
            ax.grid(alpha=0.3, linestyle='--', axis='x')
            ax.spines['top'].set_visible(False)
            ax.spines['right'].set_visible(False)
        else:
            axes[0].text(0.5, 0.5, f'No significant increasing trends\nin {channel}', ha='center', va='center', fontsize=FONT_SIZES['subtitle'])
            axes[0].set_xlim(0, 1)
            axes[0].set_ylim(0, 1)
        
        # Plot decreasing metrics
        if len(df_decreasing) > 0:
            ax = axes[1]
            colors_dec = ['red' if p < 0.05 else 'lightcoral' for p in df_decreasing['spearman_p']]
            bars = ax.barh(range(len(df_decreasing)), df_decreasing['spearman_r'].values, color=colors_dec, edgecolor='black', linewidth=0.5)
            ax.set_yticks(range(len(df_decreasing)))
            ax.set_yticklabels(df_decreasing['metric'].values, fontsize=FONT_SIZES['tick'])
            ax.set_xlabel('Spearman Correlation (ρ)', fontsize=FONT_SIZES['label'], fontweight='bold')
            ax.set_title(f'{channel}: Metrics DECREASING with Concentration\n(Dark red = p < 0.05)', fontsize=FONT_SIZES['tick'], fontweight='bold')
            ax.axvline(x=0, color='black', linestyle='-', linewidth=0.8)
            ax.grid(alpha=0.3, linestyle='--', axis='x')
            ax.spines['top'].set_visible(False)
            ax.spines['right'].set_visible(False)
        else:
            axes[1].text(0.5, 0.5, f'No significant decreasing trends\nin {channel}', ha='center', va='center', fontsize=FONT_SIZES['subtitle'])
            axes[1].set_xlim(0, 1)
            axes[1].set_ylim(0, 1)
        
        plt.suptitle(f'Concentration-Dependent Metric Trends - {channel}', fontsize=FONT_SIZES['tick'], fontweight='bold', y=0.995)
        plt.tight_layout()
        plt.savefig(output_dir / f'concentration_trends_correlation_{channel}.png', dpi=300, bbox_inches='tight')
        print(f"  Saved: concentration_trends_correlation_{channel}.png")
        plt.close()
    
    # Plot 2: Line plots for top increasing and decreasing metrics per channel
    for channel in channels:
        # Skip if no valid correlations for this channel
        if channel not in all_trends:
            print(f"  Skipping detailed plots for {channel} (no valid correlations)")
            continue
            
        df_channel = df_analysis[df_analysis['channel'] == channel]
        df_trends = all_trends[channel]
        
        top_increasing = df_trends[(df_trends['trend'] == 'Increasing') & (df_trends['spearman_p'] < 0.05)].head(3)
        top_decreasing = df_trends[(df_trends['trend'] == 'Decreasing') & (df_trends['spearman_p'] < 0.05)].head(3)
        
        n_increasing = len(top_increasing)
        n_decreasing = len(top_decreasing)
        n_total = max(n_increasing, n_decreasing)
        
        if n_total > 0:
            fig, axes = plt.subplots(2, n_total, figsize=(15, 10))
            if n_total == 1:
                axes = axes.reshape(2, 1)
            
            # Plot top increasing metrics
            for idx, (_, row) in enumerate(top_increasing.iterrows()):
                ax = axes[0, idx]
                metric = row['metric']
                
                # Group by concentration and plot mean ± std
                concentrations = []
                means = []
                stds = []
                
                for conc in sorted(df_channel['concentration'].unique()):
                    conc_data = df_channel[df_channel['concentration'] == conc][metric].dropna()
                    if len(conc_data) > 0:
                        concentrations.append(conc)
                        means.append(conc_data.mean())
                        stds.append(conc_data.std())
                    elif conc == 0.0 and channel == 'C1':
                        # For C1 at 0 concentration (no signal), use 0
                        concentrations.append(conc)
                        means.append(0.0)
                        stds.append(0.0)
                
                ax.plot(concentrations, means, 'o-', linewidth=2, markersize=8, color='green', alpha=0.7)
                ax.set_xlabel('Cetuximab Concentration (nM)', fontsize=FONT_SIZES['label'], fontweight='bold')
                ax.set_ylabel('Mean Value', fontsize=FONT_SIZES['label'], fontweight='bold')
                ax.set_title(f'{metric}\n(ρ = {row["spearman_r"]:.3f}, p = {row["spearman_p"]:.2e})', fontsize=FONT_SIZES['label'], fontweight='bold')
                ax.grid(alpha=0.3, linestyle='--')
                ax.spines['top'].set_visible(False)
                ax.spines['right'].set_visible(False)
            
            # Hide unused increasing subplots
            for idx in range(n_increasing, n_total):
                axes[0, idx].axis('off')
            
            # Plot top decreasing metrics
            for idx, (_, row) in enumerate(top_decreasing.iterrows()):
                ax = axes[1, idx]
                metric = row['metric']
                
                # Group by concentration and plot mean ± std
                concentrations = []
                means = []
                stds = []
                
                for conc in sorted(df_channel['concentration'].unique()):
                    conc_data = df_channel[df_channel['concentration'] == conc][metric].dropna()
                    if len(conc_data) > 0:
                        concentrations.append(conc)
                        means.append(conc_data.mean())
                        stds.append(conc_data.std())
                    elif conc == 0.0 and channel == 'C1':
                        # For C1 at 0 concentration (no signal), use 0
                        concentrations.append(conc)
                        means.append(0.0)
                        stds.append(0.0)
                
                ax.plot(concentrations, means, 'o-', linewidth=2, markersize=8, color='red', alpha=0.7)
                ax.set_xlabel('Cetuximab Concentration (nM)', fontsize=FONT_SIZES['label'], fontweight='bold')
                ax.set_ylabel('Mean Value', fontsize=FONT_SIZES['label'], fontweight='bold')
                ax.set_title(f'{metric}\n(ρ = {row["spearman_r"]:.3f}, p = {row["spearman_p"]:.2e})', fontsize=FONT_SIZES['label'], fontweight='bold')
                ax.grid(alpha=0.3, linestyle='--')
                ax.spines['top'].set_visible(False)
                ax.spines['right'].set_visible(False)
            
            # Hide unused decreasing subplots
            for idx in range(n_decreasing, n_total):
                axes[1, idx].axis('off')
            
            plt.suptitle(f'Top Concentration-Dependent Metrics - {channel}', fontsize=FONT_SIZES['subtitle'], fontweight='bold', y=0.995)
            plt.tight_layout()
            plt.savefig(output_dir / f'concentration_trends_detailed_{channel}.png', dpi=300, bbox_inches='tight')
            print(f"  Saved: concentration_trends_detailed_{channel}.png")
            plt.close()
    
    # ========================================================================
    # CREATE DETAILED LINE PLOTS IN SUBFOLDERS
    # ========================================================================
    print(f"\n3.5 Creating detailed metric trend line plots in subfolders...")
    
    for channel in channels:
        # Skip if no valid correlations for this channel
        if channel not in all_trends:
            print(f"  Skipping detailed line plots for {channel} (no valid correlations)")
            continue
            
        df_channel = df_analysis[df_analysis['channel'] == channel]
        df_trends = all_trends[channel]
        
        # Create subfolders for increasing and decreasing metrics
        increasing_metrics = df_trends[(df_trends['trend'] == 'Increasing') & (df_trends['spearman_p'] < 0.05)]
        decreasing_metrics = df_trends[(df_trends['trend'] == 'Decreasing') & (df_trends['spearman_p'] < 0.05)]
        
        if len(increasing_metrics) > 0:
            increasing_dir = output_dir / f'{channel}_increasing_metrics'
            increasing_dir.mkdir(parents=True, exist_ok=True)
            
            for idx, (_, row) in enumerate(increasing_metrics.iterrows(), 1):
                metric = row['metric']
                
                fig, ax = plt.subplots(figsize=(12, 7))
                
                # Group by concentration and plot mean ± std
                concentrations = []
                means = []
                stds = []
                
                for conc in sorted(df_channel['concentration'].unique()):
                    conc_data = df_channel[df_channel['concentration'] == conc][metric].dropna()
                    if len(conc_data) > 0:
                        concentrations.append(conc)
                        means.append(conc_data.mean())
                        stds.append(conc_data.std())
                    elif conc == 0.0 and channel == 'C1':
                        concentrations.append(conc)
                        means.append(0.0)
                        stds.append(0.0)
                
                ax.plot(concentrations, means, 'o-', linewidth=3, markersize=10, 
                           color='#2ecc71', alpha=0.8, label=metric)
                ax.set_xlabel('Cetuximab Concentration (nM)', fontsize=FONT_SIZES['tick'], fontweight='bold')
                ax.set_ylabel('Mean Value', fontsize=FONT_SIZES['tick'], fontweight='bold')
                ax.set_xscale('log')
                ax.set_title(f'{metric} - {channel}\n(Increasing with Concentration, ρ = {row["spearman_r"]:.3f}, p = {row["spearman_p"]:.2e})', 
                           fontsize=FONT_SIZES['subtitle'], fontweight='bold')
                ax.grid(alpha=0.3, linestyle='--')
                ax.spines['top'].set_visible(False)
                ax.spines['right'].set_visible(False)
                
                plt.tight_layout()
                plt.savefig(increasing_dir / f'{idx:02d}_{metric}_trend.png', dpi=300, bbox_inches='tight')
                plt.close()
            
            print(f"  Saved {len(increasing_metrics)} increasing metric plots for {channel} in {channel}_increasing_metrics/")
        
        if len(decreasing_metrics) > 0:
            decreasing_dir = output_dir / f'{channel}_decreasing_metrics'
            decreasing_dir.mkdir(parents=True, exist_ok=True)
            
            for idx, (_, row) in enumerate(decreasing_metrics.iterrows(), 1):
                metric = row['metric']
                
                fig, ax = plt.subplots(figsize=(12, 7))
                
                # Group by concentration and plot mean ± std
                concentrations = []
                means = []
                stds = []
                
                for conc in sorted(df_channel['concentration'].unique()):
                    conc_data = df_channel[df_channel['concentration'] == conc][metric].dropna()
                    if len(conc_data) > 0:
                        concentrations.append(conc)
                        means.append(conc_data.mean())
                        stds.append(conc_data.std())
                    elif conc == 0.0 and channel == 'C1':
                        concentrations.append(conc)
                        means.append(0.0)
                        stds.append(0.0)
                
                ax.plot(concentrations, means, 'o-', linewidth=3, markersize=10,
                           color='#e74c3c', alpha=0.8, label=metric)
                ax.set_xlabel('Cetuximab Concentration (nM)', fontsize=FONT_SIZES['tick'], fontweight='bold')
                ax.set_ylabel('Mean Value', fontsize=FONT_SIZES['tick'], fontweight='bold')
                ax.set_xscale('log')
                ax.set_title(f'{metric} - {channel}\n(Decreasing with Concentration, ρ = {row["spearman_r"]:.3f}, p = {row["spearman_p"]:.2e})',
                           fontsize=FONT_SIZES['subtitle'], fontweight='bold')
                ax.grid(alpha=0.3, linestyle='--')
                ax.spines['top'].set_visible(False)
                ax.spines['right'].set_visible(False)
                
                plt.tight_layout()
                plt.savefig(decreasing_dir / f'{idx:02d}_{metric}_trend.png', dpi=300, bbox_inches='tight')
                plt.close()
            
            print(f"  Saved {len(decreasing_metrics)} decreasing metric plots for {channel} in {channel}_decreasing_metrics/")
    
    # ========================================================================
    # SAVE RESULTS TO CSV
    # ========================================================================
    print(f"\n4. Saving analysis results to CSV...")
    
    # Combine all channel results into one CSV
    all_results = []
    for channel in channels:
        # Skip if no valid correlations for this channel
        if channel not in all_trends:
            print(f"  Skipping CSV for {channel} (no valid correlations)")
            continue
            
        df_trends = all_trends[channel]
        df_trends_save = df_trends.copy()
        df_trends_save['pearson_p'] = df_trends_save['pearson_p'].apply(lambda x: f'{x:.2e}')
        df_trends_save['spearman_p'] = df_trends_save['spearman_p'].apply(lambda x: f'{x:.2e}')
        df_trends_save = df_trends_save.round(6)
        all_results.append(df_trends_save)
        
        # Save individual channel CSV
        channel_csv = output_dir / f'concentration_trends_{channel}.csv'
        df_trends_save.to_csv(channel_csv, index=False)
        print(f"  Saved: concentration_trends_{channel}.csv")
    
    # Combine all results (only if we have any)
    if all_results:
        df_combined = pd.concat(all_results, ignore_index=True)
        combined_csv = output_dir / 'concentration_trends_all_channels.csv'
        df_combined.to_csv(combined_csv, index=False)
        print(f"  Saved: concentration_trends_all_channels.csv")
    else:
        print(f"  No results to save (no valid correlations found for any channel)")
    
    # ========================================================================
    # SUMMARY
    # ========================================================================
    print(f"\n{'='*80}")
    print(f"CONCENTRATION TREND ANALYSIS COMPLETE!")
    print(f"{'='*80}")
    
    print(f"\nKey Findings Per Channel:")
    for channel in channels:
        # Skip if no valid correlations for this channel
        if channel not in all_trends:
            print(f"\n  {channel}: No valid correlations found")
            continue
            
        df_trends = all_trends[channel]
        n_sig_increasing = len(df_trends[(df_trends['trend'] == 'Increasing') & (df_trends['spearman_p'] < 0.05)])
        n_sig_decreasing = len(df_trends[(df_trends['trend'] == 'Decreasing') & (df_trends['spearman_p'] < 0.05)])
        print(f"\n  {channel}:")
        print(f"    Metrics increasing with concentration (p < 0.05): {n_sig_increasing}")
        print(f"    Metrics decreasing with concentration (p < 0.05): {n_sig_decreasing}")
        print(f"    Total metrics analyzed: {len(df_trends)}")
    
    print(f"\nOutput directory: {output_dir}")
    print(f"Files saved:")
    for channel in channels:
        if channel in all_trends:
            print(f"  - concentration_trends_correlation_{channel}.png")
            print(f"  - concentration_trends_detailed_{channel}.png")
            print(f"  - concentration_trends_{channel}.csv")
    if all_results:
        print(f"  - concentration_trends_all_channels.csv (combined)")
    print(f"{'='*80}")


def plot_umap_by_clusters(X_umap, cluster_labels, output_dir, title_prefix='Track Level'):
    """
    Create a UMAP scatter plot colored by cluster assignments.
    
    Parameters:
    -----------
    X_umap : np.ndarray
        UMAP coordinates (n_samples x 2)
    cluster_labels : np.ndarray
        Cluster assignments from HDBSCAN (-1 for noise)
    output_dir : Path or str
        Output directory for the plot
    title_prefix : str
        Prefix for the plot title
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    print(f"\nCreating UMAP plot colored by clusters...")
    
    # Create figure
    fig, ax = plt.subplots(figsize=(14, 12))
    
    # Get unique clusters (excluding noise)
    unique_clusters = sorted([c for c in np.unique(cluster_labels) if c != -1])
    n_clusters = len(unique_clusters)
    
    # Use consistent colormap for all clustering plots (tab20)
    if n_clusters > 0:
        cmap = plt.cm.get_cmap('tab20')
        colors = [cmap(i % 20) for i in range(n_clusters)]
    
    # Plot noise points first (in light gray)
    noise_mask = cluster_labels == -1
    if noise_mask.sum() > 0:
        ax.scatter(
            X_umap[noise_mask, 0],
            X_umap[noise_mask, 1],
            c='lightgray',
            alpha=0.3,
            s=20,
            edgecolors='none',
            label='Noise',
            rasterized=True
        )
    
    # Plot each cluster with different color
    for cluster_id in unique_clusters:
        cluster_mask = cluster_labels == cluster_id
        ax.scatter(
            X_umap[cluster_mask, 0],
            X_umap[cluster_mask, 1],
            c=[colors[unique_clusters.index(cluster_id)]],
            alpha=0.7,
            s=30,
            edgecolors='none',
            label=f'Cluster {cluster_id}',
            rasterized=True
        )
    
    ax.set_xlabel('UMAP 1', fontsize=FONT_SIZES['label'], fontweight='bold')
    ax.set_ylabel('UMAP 2', fontsize=FONT_SIZES['label'], fontweight='bold')
    ax.set_title(f'{title_prefix} UMAP - Colored by HDBSCAN Clusters', fontsize=FONT_SIZES['subtitle'], fontweight='bold')
    ax.set_aspect('equal', adjustable='datalim')
    ax.grid(False)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    
    # Add legend
    if n_clusters > 0 and n_clusters <= 15:
        # Only show legend if reasonable number of clusters
        ax.legend(loc='best', fontsize=FONT_SIZES['annotation'], framealpha=0.9)
    
    plt.tight_layout()
    output_file = output_dir / 'umap_colored_by_clusters.png'
    plt.savefig(output_file, dpi=150, bbox_inches='tight')
    print(f"  Saved: umap_colored_by_clusters.png")
    plt.close()
    
    # Also create a version with continuous coloring for better visualization
    fig, ax = plt.subplots(figsize=(14, 12))
    
    # Create scatter plot with cluster ID as continuous color (using consistent tab20 colormap)
    scatter = ax.scatter(
        X_umap[:, 0],
        X_umap[:, 1],
        c=cluster_labels,
        cmap='tab20',
        alpha=0.7,
        s=30,
        edgecolors='none',
        rasterized=True
    )
    
    ax.set_xlabel('UMAP 1', fontsize=FONT_SIZES['label'], fontweight='bold')
    ax.set_ylabel('UMAP 2', fontsize=FONT_SIZES['label'], fontweight='bold')
    ax.set_title(f'{title_prefix} UMAP - Cluster Colormap', fontsize=FONT_SIZES['subtitle'], fontweight='bold')
    ax.set_aspect('equal', adjustable='datalim')
    ax.grid(False)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    
    # Add colorbar
    cbar = plt.colorbar(scatter, ax=ax)
    cbar.set_label('Cluster ID (-1 = Noise)', fontsize=FONT_SIZES['tick'])
    
    plt.tight_layout()
    output_file = output_dir / 'umap_colored_by_clusters_colormap.png'
    plt.savefig(output_file, dpi=150, bbox_inches='tight')
    print(f"  Saved: umap_colored_by_clusters_colormap.png")
    plt.close()
    
    print(f"  Total clusters: {n_clusters}")
    print(f"  Noise points: {noise_mask.sum()}")
    

def analyze_aggregate_signatures(df_tracks, feature_cols, output_dir):
    """
    Identify metrics that distinguish receptor-antibody aggregates from normal tracks.
    
    BIOLOGICAL HYPOTHESIS:
    ----------------------
    Cetuximab (bivalent antibody) can crosslink EGFR receptors, creating aggregates.
    These aggregates should show:
      - SLOWED diffusion (lower D, avgSL)
      - INCREASED confinement (higher Trappedness, confinement_ratio, perc_CD)
      - CONCENTRATED signal (higher median_photon_count)
      - DIFFERENT in C1 (antibody-labeled) vs C0 (control)
      - MORE PREVALENT at higher antibody concentrations
    
    Analysis Strategy:
    ------------------
    1. Compare C1 vs C0 metrics at each concentration (aggregate signature)
    2. Identify metrics that change with concentration in C1 but not C0
    3. Rank metrics by their ability to distinguish aggregate-like behavior
    4. Generate aggregate probability scores for each track
    
    Parameters:
    -----------
    df_tracks : pd.DataFrame
        Track-level data with 'channel', 'experiment_condition' columns
    feature_cols : list
        Feature column names to analyze
    output_dir : Path
        Output directory for saving results
    """
    from scipy import stats
    
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    print(f"\n{'='*80}")
    print(f"AGGREGATE SIGNATURE ANALYSIS")
    print(f"Identifying metrics that distinguish receptor-antibody aggregates")
    print(f"{'='*80}")
    
    # Get sorted experiments by concentration
    experiments = sort_experiments_by_concentration(df_tracks['experiment_condition'].unique())
    
    # Extract concentration mapping
    conc_mapping = {}
    for cond in experiments:
        conc, _ = extract_concentration_from_condition(cond)
        conc_mapping[cond] = conc
    
    df_tracks['concentration'] = df_tracks['experiment_condition'].map(conc_mapping)
    
    # ========================================================================
    # EXPECTED AGGREGATE METRICS
    # ========================================================================
    # Define expected changes for aggregates (slower, more confined)
    aggregate_expectations = {
        # SLOWED DIFFUSION
        'D': 'decrease',  # Lower diffusion coefficient
        'avgSL': 'decrease',  # Lower step lengths
        'minSL': 'decrease',  # Lower minimum step length
        'maxSL': 'decrease',  # Lower maximum step length
        'avgMSD': 'decrease',  # Lower MSD
        'Efficiency': 'decrease',  # Lower search efficiency
        'inst_msd_D': 'decrease',  # Lower instantaneous diffusion
        
        # INCREASED CONFINEMENT
        'Trappedness': 'increase',  # More trapped
        'confinement_ratio': 'increase',  # More confined
        'perc_CD': 'increase',  # More confined diffusion
        'perc_SD': 'increase',  # More subdiffusion
        'Alpha': 'decrease',  # Lower anomalous exponent (subdiffusive)
        
        # REDUCED FREE DIFFUSION
        'perc_ND': 'decrease',  # Less normal diffusion
        'FractionFast': 'decrease',  # Less fast fraction
        'FractionSlow': 'increase',  # More slow fraction
        
        # POTENTIAL BRIGHTNESS CHANGES
        'median_photon_count': 'increase',  # Potentially brighter (multiple receptors)
        
        # SPATIAL PROPERTIES
        'FractalDim': 'decrease',  # Less space-filling
        'Volume': 'decrease',  # Smaller explored volume
    }
    
    print(f"\nExpected aggregate signatures ({len(aggregate_expectations)} metrics):")
    for metric, direction in aggregate_expectations.items():
        arrow = '↓' if direction == 'decrease' else '↑'
        print(f"  {arrow} {metric}")
    
    # ========================================================================
    # 1. C1 vs C0 COMPARISON AT EACH CONCENTRATION
    # ========================================================================
    print(f"\n{'='*80}")
    print(f"1. CHANNEL COMPARISON (C1 vs C0) - Aggregate Signature")
    print(f"{'='*80}")
    
    channel_comparison_results = []
    
    for exp in experiments:
        conc = conc_mapping[exp]
        
        print(f"\nConcentration: {conc:.4g} nM ({exp})")
        
        df_exp = df_tracks[df_tracks['experiment_condition'] == exp]
        df_c0 = df_exp[df_exp['channel'] == 'C0']
        df_c1 = df_exp[df_exp['channel'] == 'C1']
        
        print(f"  C0 tracks: {len(df_c0)}, C1 tracks: {len(df_c1)}")
        
        for metric in feature_cols:
            if metric not in df_exp.columns:
                continue
            
            c0_data = df_c0[metric].dropna()
            c1_data = df_c1[metric].dropna()
            
            if len(c0_data) < 10 or len(c1_data) < 10:
                continue
            
            # Statistical test (Mann-Whitney U - nonparametric)
            try:
                stat, pval = stats.mannwhitneyu(c0_data, c1_data, alternative='two-sided')
                
                # Effect size (Cohen's d)
                mean_diff = c1_data.mean() - c0_data.mean()
                pooled_std = np.sqrt((c0_data.std()**2 + c1_data.std()**2) / 2)
                cohen_d = mean_diff / pooled_std if pooled_std > 0 else 0
                
                # Determine if this matches aggregate expectation
                expected_direction = aggregate_expectations.get(metric, None)
                matches_expectation = False
                if expected_direction == 'decrease' and cohen_d < 0:
                    matches_expectation = True
                elif expected_direction == 'increase' and cohen_d > 0:
                    matches_expectation = True
                
                channel_comparison_results.append({
                    'concentration': conc,
                    'experiment': exp,
                    'metric': metric,
                    'C0_mean': c0_data.mean(),
                    'C1_mean': c1_data.mean(),
                    'mean_diff_C1_C0': mean_diff,
                    'cohen_d': cohen_d,
                    'p_value': pval,
                    'significant': pval < 0.05,
                    'expected_direction': expected_direction,
                    'matches_expectation': matches_expectation
                })
            except:
                continue
    
    df_channel_comp = pd.DataFrame(channel_comparison_results)
    
    # Save results
    df_channel_comp.to_csv(output_dir / 'channel_comparison_all_concentrations.csv', index=False)
    print(f"\nSaved: channel_comparison_all_concentrations.csv")
    
    # ========================================================================
    # 2. IDENTIFY TOP AGGREGATE-DISCRIMINATING METRICS
    # ========================================================================
    print(f"\n{'='*80}")
    print(f"2. TOP AGGREGATE-DISCRIMINATING METRICS")
    print(f"{'='*80}")
    
    # Group by metric and calculate aggregate scores
    metric_aggregate_scores = []
    
    for metric in df_channel_comp['metric'].unique():
        df_metric = df_channel_comp[df_channel_comp['metric'] == metric]
        
        # Count how many concentrations show significant C1 vs C0 difference
        n_significant = df_metric['significant'].sum()
        
        # Count how many match aggregate expectation
        n_matching = df_metric['matches_expectation'].sum()
        
        # Average effect size (Cohen's d)
        avg_cohen_d = df_metric['cohen_d'].abs().mean()
        
        # Average p-value (lower is better)
        avg_pval = df_metric['p_value'].mean()
        
        # Consistency score: how consistent is the direction across concentrations?
        direction_consistency = df_metric['cohen_d'].apply(lambda x: 1 if x > 0 else -1).std()
        direction_consistency = 1 - (direction_consistency / np.sqrt(2))  # Normalize to 0-1
        
        # Aggregate discrimination score (higher = better aggregate marker)
        aggregate_score = (
            (n_matching / len(df_metric)) * 0.4 +  # 40%: matches expectation
            (n_significant / len(df_metric)) * 0.3 +  # 30%: statistically significant
            (avg_cohen_d / 2) * 0.2 +  # 20%: large effect size (capped at 2)
            direction_consistency * 0.1  # 10%: consistent direction
        )
        
        metric_aggregate_scores.append({
            'metric': metric,
            'aggregate_score': aggregate_score,
            'n_concentrations_tested': len(df_metric),
            'n_significant': n_significant,
            'n_matching_expectation': n_matching,
            'avg_cohen_d': avg_cohen_d,
            'avg_p_value': avg_pval,
            'direction_consistency': direction_consistency,
            'expected_direction': aggregate_expectations.get(metric, 'unknown')
        })
    
    df_aggregate_scores = pd.DataFrame(metric_aggregate_scores)
    df_aggregate_scores = df_aggregate_scores.sort_values('aggregate_score', ascending=False)
    
    # Save aggregate scores
    df_aggregate_scores.to_csv(output_dir / 'aggregate_signature_metrics_ranked.csv', index=False)
    print(f"\nSaved: aggregate_signature_metrics_ranked.csv")
    
    # Print top 20 aggregate markers
    print(f"\nTop 20 Aggregate-Discriminating Metrics:")
    print(f"{'Rank':<5} {'Metric':<25} {'Score':<8} {'Sig/Total':<10} {'Match/Total':<12} {'Avg |d|':<10} {'Direction':<10}")
    print(f"{'-'*90}")
    
    for rank, (idx, row) in enumerate(df_aggregate_scores.head(20).iterrows(), 1):
        arrow = '↑' if row['expected_direction'] == 'increase' else '↓' if row['expected_direction'] == 'decrease' else '-'
        print(f"{rank:<5} {row['metric']:<25} {row['aggregate_score']:>6.3f}  "
              f"{int(row['n_significant'])}/{int(row['n_concentrations_tested']):<9} "
              f"{int(row['n_matching_expectation'])}/{int(row['n_concentrations_tested']):<11} "
              f"{row['avg_cohen_d']:>8.3f}  {arrow} {row['expected_direction']:<10}")
    
    # ========================================================================
    # 3. VISUALIZE AGGREGATE SIGNATURES
    # ========================================================================
    print(f"\n3. Creating aggregate signature visualizations...")
    
    # Plot 1: Aggregate score ranking
    fig, ax = plt.subplots(figsize=(14, 10))
    
    top_20_metrics = df_aggregate_scores.head(20)
    colors = plt.cm.RdYlGn(np.linspace(0.3, 0.9, len(top_20_metrics)))
    
    bars = ax.barh(range(len(top_20_metrics)), top_20_metrics['aggregate_score'].values, 
                   color=colors, edgecolor='black', linewidth=1.5)
    
    ax.set_yticks(range(len(top_20_metrics)))
    ax.set_yticklabels(top_20_metrics['metric'].values, fontsize=FONT_SIZES['label'])
    ax.set_xlabel('Aggregate Discrimination Score', fontsize=FONT_SIZES['tick'], fontweight='bold')
    ax.set_title('Top 20 Metrics for Identifying Receptor-Antibody Aggregates\n' +
                '(C1 vs C0 comparison + concentration dependency)', 
                fontsize=FONT_SIZES['tick'], fontweight='bold')
    ax.invert_yaxis()
    ax.grid(axis='x', alpha=0.3, linestyle='--')
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    
    # Add value labels
    for i, (bar, val) in enumerate(zip(bars, top_20_metrics['aggregate_score'].values)):
        ax.text(val, i, f' {val:.3f}', va='center', fontweight='bold', fontsize=FONT_SIZES['tick'])
    
    plt.tight_layout()
    plt.savefig(output_dir / 'top_aggregate_signature_metrics.png', dpi=300, bbox_inches='tight')
    print(f"  Saved: top_aggregate_signature_metrics.png")
    plt.close()
    
    # Plot 2: Heatmap of C1 vs C0 differences across concentrations for top metrics
    top_10_for_heatmap = df_aggregate_scores.head(10)['metric'].values
    
    fig, ax = plt.subplots(figsize=(14, 8))
    
    # Create heatmap data (rows = metrics, columns = concentrations)
    heatmap_data = []
    metric_labels = []
    conc_labels = []
    
    for metric in top_10_for_heatmap:
        df_metric = df_channel_comp[df_channel_comp['metric'] == metric].sort_values('concentration')
        cohen_d_values = []
        
        if len(conc_labels) == 0:
            conc_labels = [f'{c:.4g}' for c in df_metric['concentration'].values]
        
        for _, row in df_metric.iterrows():
            cohen_d_values.append(row['cohen_d'])
        
        heatmap_data.append(cohen_d_values)
        metric_labels.append(metric)
    
    heatmap_array = np.array(heatmap_data)
    
    im = ax.imshow(heatmap_array, cmap='RdBu_r', aspect='auto', vmin=-2, vmax=2)
    
    ax.set_xticks(np.arange(len(conc_labels)))
    ax.set_yticks(np.arange(len(metric_labels)))
    ax.set_xticklabels(conc_labels, fontsize=FONT_SIZES['label'])
    ax.set_yticklabels(metric_labels, fontsize=FONT_SIZES['label'])
    ax.set_xlabel('Cetuximab Concentration (nM)', fontsize=FONT_SIZES['tick'], fontweight='bold')
    ax.set_ylabel('Metric', fontsize=FONT_SIZES['tick'], fontweight='bold')
    ax.set_title("C1 vs C0 Effect Sizes (Cohen's d) Across Concentrations\n" +
                "Red = Higher in C1 (potential aggregates), Blue = Higher in C0",
                fontsize=FONT_SIZES['subtitle'], fontweight='bold')
    
    # Add colorbar
    cbar = plt.colorbar(im, ax=ax)
    cbar.set_label("Cohen's d (C1 - C0)", fontsize=FONT_SIZES['label'], fontweight='bold')
    
    # Add significance markers
    for i, metric in enumerate(metric_labels):
        df_metric = df_channel_comp[df_channel_comp['metric'] == metric].sort_values('concentration')
        for j, (_, row) in enumerate(df_metric.iterrows()):
            if row['significant']:
                ax.text(j, i, '*', ha='center', va='center', color='white', 
                       fontsize=FONT_SIZES['annotation'], fontweight='bold')
    
    plt.tight_layout()
    plt.savefig(output_dir / 'aggregate_signature_heatmap.png', dpi=300, bbox_inches='tight')
    print(f"  Saved: aggregate_signature_heatmap.png")
    plt.close()
    
    # ========================================================================
    # SUMMARY
    # ========================================================================
    print(f"\n{'='*80}")
    print(f"AGGREGATE SIGNATURE ANALYSIS COMPLETE!")
    print(f"{'='*80}")
    print(f"\nKey Findings:")
    print(f"  Top aggregate marker: {df_aggregate_scores.iloc[0]['metric']} "
          f"(score = {df_aggregate_scores.iloc[0]['aggregate_score']:.3f})")
    print(f"  Number of metrics with score > 0.5: "
          f"{(df_aggregate_scores['aggregate_score'] > 0.5).sum()}")
    print(f"  Number of metrics matching expectations: "
          f"{(df_aggregate_scores['n_matching_expectation'] > 0).sum()}")
    print(f"\nOutput directory: {output_dir}")
    print(f"Files saved:")
    print(f"  - aggregate_signature_metrics_ranked.csv")
    print(f"  - channel_comparison_all_concentrations.csv")
    print(f"  - top_aggregate_signature_metrics.png")
    print(f"  - aggregate_signature_heatmap.png")
    print(f"{'='*80}\n")


def calculate_track_aggregate_probability(df_tracks, feature_cols, output_dir):
    """
    Calculate aggregate probability scores for individual tracks based on multiple features.
    
    BIOLOGICAL RATIONALE:
    ---------------------
    Receptor-antibody aggregates are expected to have a COMBINATION of characteristics:
    
    1. **SLOWER DIFFUSION** (subdiffusive/confined behavior):
       - Lower D (diffusion coefficient)
       - Lower avgSL, minSL, maxSL (step lengths)
       - Lower Alpha (anomalous exponent < 1)
       - Higher perc_CD (confined diffusion) or perc_SD (subdiffusion)
       - Lower perc_ND (normal diffusion)
    
    2. **HIGHER CONFINEMENT**:
       - Higher Trappedness
       - Higher confinement_ratio
       - Lower Efficiency (search efficiency)
    
    3. **HMM STATES** (lower mobility states):
       - Higher t0, t1 (immobile/slow states)
       - Lower t2, t3 (fast states)
    
    4. **PHOTON COUNT** (potentially brighter - multiple receptors):
       - Higher median_photon_count
    
    5. **SPATIAL PROPERTIES**:
       - Lower Volume (smaller explored volume)
       - Lower FractalDim (less space-filling)
    
    Strategy:
    ---------
    - Z-score normalize each feature (within channel and concentration)
    - Compute weighted aggregate score based on feature contributions
    - Identify "high-probability aggregate tracks" (top percentile)
    - Compare C1 vs C0 aggregate prevalence
    
    Parameters:
    -----------
    df_tracks : pd.DataFrame
        Track-level data with all features
    feature_cols : list
        Feature column names
    output_dir : Path
        Output directory for results
        
    Returns:
    --------
    pd.DataFrame : df_tracks with added 'aggregate_probability' column
    """
    from scipy import stats as scipy_stats
    
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    print(f"\n{'='*80}")
    print(f"CALCULATING INDIVIDUAL TRACK AGGREGATE PROBABILITIES")
    print(f"{'='*80}")
    
    # ========================================================================
    # DEFINE AGGREGATE FEATURE WEIGHTS
    # ========================================================================
    # Weights determine relative importance (sum to 1.0)
    aggregate_features = {
        # DIFFUSION FEATURES (40% total weight)
        'D': {'weight': 0.10, 'direction': 'lower'},  # Primary marker
        'avgSL': {'weight': 0.05, 'direction': 'lower'},
        'Alpha': {'weight': 0.08, 'direction': 'lower'},  # Subdiffusive
        'perc_CD': {'weight': 0.07, 'direction': 'higher'},  # Confined
        'perc_SD': {'weight': 0.05, 'direction': 'higher'},  # Subdiffusive
        'perc_ND': {'weight': 0.05, 'direction': 'lower'},  # Less normal diffusion
        
        # CONFINEMENT FEATURES (30% total weight)
        'Trappedness': {'weight': 0.10, 'direction': 'higher'},
        'confinement_ratio': {'weight': 0.10, 'direction': 'higher'},
        'Efficiency': {'weight': 0.05, 'direction': 'lower'},
        'Volume': {'weight': 0.05, 'direction': 'lower'},
        
        # HMM STATES (20% total weight)
        't0': {'weight': 0.08, 'direction': 'higher'},  # Immobile state
        't1': {'weight': 0.06, 'direction': 'higher'},  # Slow state
        't2': {'weight': 0.03, 'direction': 'lower'},   # Fast state
        't3': {'weight': 0.03, 'direction': 'lower'},   # Very fast state
        
        # PHOTON COUNT (10% total weight)
        'median_photon_count': {'weight': 0.10, 'direction': 'higher'},
    }
    
    total_weight = sum([v['weight'] for v in aggregate_features.values()])
    print(f"\nAggregate scoring uses {len(aggregate_features)} features (total weight: {total_weight:.2f})")
    
    # Display feature weights
    print(f"\nFeature weights (sorted by importance):")
    sorted_features = sorted(aggregate_features.items(), key=lambda x: x[1]['weight'], reverse=True)
    for feature, info in sorted_features:
        direction = '↑' if info['direction'] == 'higher' else '↓'
        print(f"  {feature:<25} {direction} weight={info['weight']:.3f}")
    
    # ========================================================================
    # CALCULATE Z-SCORES PER CHANNEL AND CONCENTRATION
    # ========================================================================
    print(f"\n1. Calculating Z-scores (normalized per channel and concentration)...")
    
    df_tracks_copy = df_tracks.copy()
    
    # Add aggregate probability columns
    df_tracks_copy['aggregate_score'] = 0.0
    df_tracks_copy['aggregate_probability'] = 0.0
    
    # Calculate z-scores for each feature, grouped by channel and experiment
    for channel in df_tracks_copy['channel'].unique():
        for exp in df_tracks_copy['experiment_condition'].unique():
            mask = (df_tracks_copy['channel'] == channel) & (df_tracks_copy['experiment_condition'] == exp)
            
            if mask.sum() < 10:
                continue
            
            for feature, info in aggregate_features.items():
                if feature not in df_tracks_copy.columns:
                    continue
                
                # Get data for this channel/experiment
                data = df_tracks_copy.loc[mask, feature].values
                
                # Remove inf/nan
                valid_mask = np.isfinite(data)
                if valid_mask.sum() < 10:
                    continue
                
                # Calculate z-scores
                mean_val = np.mean(data[valid_mask])
                std_val = np.std(data[valid_mask])
                
                if std_val == 0:
                    continue
                
                z_scores = (data - mean_val) / std_val
                
                # Flip sign if we want lower values (so high z-score = aggregate-like)
                if info['direction'] == 'lower':
                    z_scores = -z_scores
                
                # Clip extreme z-scores to [-5, 5] to avoid outlier dominance
                z_scores = np.clip(z_scores, -5, 5)
                
                # Add weighted contribution to aggregate score
                weighted_score = z_scores * info['weight']
                df_tracks_copy.loc[mask, 'aggregate_score'] += weighted_score
    
    # ========================================================================
    # CONVERT SCORES TO PROBABILITIES (0-1 scale)
    # ========================================================================
    print(f"\n2. Converting scores to probabilities...")
    
    # Use sigmoid function to map scores to 0-1 range
    # Scores typically range from -2 to +2 (weighted z-scores)
    # Sigmoid will map: score=0 -> 0.5, score=+2 -> ~0.88, score=-2 -> ~0.12
    df_tracks_copy['aggregate_probability'] = 1 / (1 + np.exp(-df_tracks_copy['aggregate_score']))
    
    print(f"\nAggregate probability statistics:")
    print(f"  Mean: {df_tracks_copy['aggregate_probability'].mean():.3f}")
    print(f"  Median: {df_tracks_copy['aggregate_probability'].median():.3f}")
    print(f"  Std: {df_tracks_copy['aggregate_probability'].std():.3f}")
    print(f"  Range: [{df_tracks_copy['aggregate_probability'].min():.3f}, {df_tracks_copy['aggregate_probability'].max():.3f}]")
    
    # ========================================================================
    # 3. IDENTIFY HIGH-PROBABILITY AGGREGATE TRACKS
    # ========================================================================
    print(f"\n3. Identifying high-probability aggregate tracks...")
    
    # Define thresholds
    high_threshold = 0.75  # Top ~25% might be aggregates
    very_high_threshold = 0.90  # Top ~10% are likely aggregates
    
    df_tracks_copy['is_potential_aggregate'] = df_tracks_copy['aggregate_probability'] > high_threshold
    df_tracks_copy['is_likely_aggregate'] = df_tracks_copy['aggregate_probability'] > very_high_threshold
    
    n_potential = df_tracks_copy['is_potential_aggregate'].sum()
    n_likely = df_tracks_copy['is_likely_aggregate'].sum()
    
    print(f"  Potential aggregates (p > {high_threshold}): {n_potential} ({n_potential/len(df_tracks_copy)*100:.1f}%)")
    print(f"  Likely aggregates (p > {very_high_threshold}): {n_likely} ({n_likely/len(df_tracks_copy)*100:.1f}%)")
    
    # ========================================================================
    # 4. COMPARE C1 vs C0 AGGREGATE PREVALENCE
    # ========================================================================
    print(f"\n4. Comparing aggregate prevalence between channels...")
    
    # Get sorted experiments
    experiments = sort_experiments_by_concentration(df_tracks_copy['experiment_condition'].unique())
    conc_mapping = {}
    for cond in experiments:
        conc, _ = extract_concentration_from_condition(cond)
        conc_mapping[cond] = conc
    
    df_tracks_copy['concentration'] = df_tracks_copy['experiment_condition'].map(conc_mapping)
    
    comparison_data = []
    
    for exp in experiments:
        conc = conc_mapping[exp]
        
        for channel in ['C0', 'C1']:
            mask = (df_tracks_copy['experiment_condition'] == exp) & (df_tracks_copy['channel'] == channel)
            
            if mask.sum() < 10:
                continue
            
            n_total = mask.sum()
            n_potential = (df_tracks_copy.loc[mask, 'is_potential_aggregate']).sum()
            n_likely = (df_tracks_copy.loc[mask, 'is_likely_aggregate']).sum()
            mean_prob = df_tracks_copy.loc[mask, 'aggregate_probability'].mean()
            
            comparison_data.append({
                'experiment': exp,
                'concentration': conc,
                'channel': channel,
                'n_tracks': n_total,
                'n_potential_aggregates': n_potential,
                'pct_potential_aggregates': (n_potential / n_total) * 100,
                'n_likely_aggregates': n_likely,
                'pct_likely_aggregates': (n_likely / n_total) * 100,
                'mean_aggregate_probability': mean_prob
            })
    
    df_comparison = pd.DataFrame(comparison_data)
    
    # Save comparison
    df_comparison.to_csv(output_dir / 'aggregate_prevalence_by_channel_concentration.csv', index=False)
    print(f"  Saved: aggregate_prevalence_by_channel_concentration.csv")
    
    # ========================================================================
    # 5. VISUALIZATIONS
    # ========================================================================
    print(f"\n5. Creating visualizations...")
    
    # Plot 1: Aggregate probability distributions by channel
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    
    for ax_idx, channel in enumerate(['C0', 'C1']):
        ax = axes[ax_idx]
        
        df_channel = df_tracks_copy[df_tracks_copy['channel'] == channel]
        
        ax.hist(df_channel['aggregate_probability'], bins=50, alpha=0.7, 
               color='#3498db' if channel == 'C0' else '#e74c3c', edgecolor='black', linewidth=1.2)
        
        # Add threshold lines
        ax.axvline(high_threshold, color='orange', linestyle='--', linewidth=2, label=f'Potential (>{high_threshold})')
        ax.axvline(very_high_threshold, color='red', linestyle='--', linewidth=2, label=f'Likely (>{very_high_threshold})')
        
        ax.set_xlabel('Aggregate Probability', fontsize=FONT_SIZES['tick'], fontweight='bold')
        ax.set_ylabel('Number of Tracks', fontsize=FONT_SIZES['tick'], fontweight='bold')
        ax.set_title(f'Channel {channel} - Aggregate Probability Distribution\n' +
                    f'Mean = {df_channel["aggregate_probability"].mean():.3f}',
                    fontsize=FONT_SIZES['subtitle'], fontweight='bold')
        ax.legend(fontsize=FONT_SIZES['label'])
        ax.grid(alpha=0.3, linestyle='--')
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
    
    plt.tight_layout()
    plt.savefig(output_dir / 'aggregate_probability_distributions.png', dpi=300, bbox_inches='tight')
    print(f"  Saved: aggregate_probability_distributions.png")
    plt.close()
    
    # Plot 2: Aggregate prevalence vs concentration (C0 vs C1)
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    
    # Plot potential aggregates
    ax = axes[0]
    for channel in ['C0', 'C1']:
        df_ch = df_comparison[df_comparison['channel'] == channel].sort_values('concentration')
        color = '#1f77b4' if channel == 'C0' else '#ff7f0e'
        ax.plot(df_ch['concentration'], df_ch['pct_potential_aggregates'],
               marker='o', linewidth=2.5, markersize=10, label=channel, color=color)
    
    ax.set_xlabel('Cetuximab Concentration (nM)', fontsize=FONT_SIZES['tick'], fontweight='bold')
    ax.set_ylabel('% Potential Aggregates (p > 0.75)', fontsize=FONT_SIZES['tick'], fontweight='bold')
    ax.set_title('Potential Aggregate Prevalence vs Concentration', fontsize=FONT_SIZES['subtitle'], fontweight='bold')
    ax.set_xscale('log')
    ax.legend(fontsize=FONT_SIZES['label'])
    ax.grid(alpha=0.3, linestyle='--')
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    
    # Plot likely aggregates
    ax = axes[1]
    for channel in ['C0', 'C1']:
        df_ch = df_comparison[df_comparison['channel'] == channel].sort_values('concentration')
        color = '#1f77b4' if channel == 'C0' else '#ff7f0e'
        ax.plot(df_ch['concentration'], df_ch['pct_likely_aggregates'],
               marker='o', linewidth=2.5, markersize=10, label=channel, color=color)
    
    ax.set_xlabel('Cetuximab Concentration (nM)', fontsize=FONT_SIZES['tick'], fontweight='bold')
    ax.set_ylabel('% Likely Aggregates (p > 0.90)', fontsize=FONT_SIZES['tick'], fontweight='bold')
    ax.set_title('Likely Aggregate Prevalence vs Concentration', fontsize=FONT_SIZES['subtitle'], fontweight='bold')
    ax.set_xscale('log')
    ax.legend(fontsize=FONT_SIZES['label'])
    ax.grid(alpha=0.3, linestyle='--')
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    
    plt.tight_layout()
    plt.savefig(output_dir / 'aggregate_prevalence_vs_concentration.png', dpi=300, bbox_inches='tight')
    print(f"  Saved: aggregate_prevalence_vs_concentration.png")
    plt.close()
    
    # Plot 3: Mean aggregate probability by concentration
    fig, ax = plt.subplots(figsize=(12, 7))
    
    for channel in ['C0', 'C1']:
        df_ch = df_comparison[df_comparison['channel'] == channel].sort_values('concentration')
        color = '#1f77b4' if channel == 'C0' else '#ff7f0e'
        ax.plot(df_ch['concentration'], df_ch['mean_aggregate_probability'],
               marker='o', linewidth=3, markersize=12, label=channel, color=color)
    
    ax.set_xlabel('Cetuximab Concentration (nM)', fontsize=FONT_SIZES['tick'], fontweight='bold')
    ax.set_ylabel('Mean Aggregate Probability', fontsize=FONT_SIZES['tick'], fontweight='bold')
    ax.set_title('Mean Aggregate Probability vs Concentration\n(C1 vs C0 Comparison)', 
                fontsize=FONT_SIZES['tick'], fontweight='bold')
    ax.set_xscale('log')
    ax.legend(fontsize=FONT_SIZES['tick'], loc='best')
    ax.grid(alpha=0.3, linestyle='--')
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    
    plt.tight_layout()
    plt.savefig(output_dir / 'mean_aggregate_probability_vs_concentration.png', dpi=300, bbox_inches='tight')
    print(f"  Saved: mean_aggregate_probability_vs_concentration.png")
    plt.close()
    
    # ========================================================================
    # 6. SAVE ANNOTATED TRACK DATA
    # ========================================================================
    print(f"\n6. Saving annotated track data...")
    
    # Save full dataset with aggregate probabilities
    output_cols = ['cell_id', 'channel', 'experiment_condition', 'concentration',
                   'aggregate_score', 'aggregate_probability', 
                   'is_potential_aggregate', 'is_likely_aggregate'] + feature_cols
    
    output_cols = [col for col in output_cols if col in df_tracks_copy.columns]
    
    df_tracks_copy[output_cols].to_csv(output_dir / 'tracks_with_aggregate_probabilities.csv', index=False)
    print(f"  Saved: tracks_with_aggregate_probabilities.csv ({len(df_tracks_copy)} tracks)")
    
    # Save high-probability aggregate tracks separately
    df_high_prob = df_tracks_copy[df_tracks_copy['is_likely_aggregate']].copy()
    df_high_prob[output_cols].to_csv(output_dir / 'likely_aggregate_tracks_only.csv', index=False)
    print(f"  Saved: likely_aggregate_tracks_only.csv ({len(df_high_prob)} tracks)")
    
    # ========================================================================
    # SUMMARY
    # ========================================================================
    print(f"\n{'='*80}")
    print(f"TRACK AGGREGATE PROBABILITY ANALYSIS COMPLETE!")
    print(f"{'='*80}")
    print(f"\nKey Findings:")
    print(f"  Total tracks analyzed: {len(df_tracks_copy)}")
    print(f"  Potential aggregates (p > 0.75): {n_potential} ({n_potential/len(df_tracks_copy)*100:.1f}%)")
    print(f"  Likely aggregates (p > 0.90): {n_likely} ({n_likely/len(df_tracks_copy)*100:.1f}%)")
    
    # Compare C1 vs C0 at highest concentration
    highest_conc_exp = experiments[-1]
    highest_conc = conc_mapping[highest_conc_exp]
    
    c1_high_conc = df_comparison[(df_comparison['experiment'] == highest_conc_exp) & 
                                 (df_comparison['channel'] == 'C1')]
    c0_high_conc = df_comparison[(df_comparison['experiment'] == highest_conc_exp) & 
                                 (df_comparison['channel'] == 'C0')]
    
    if len(c1_high_conc) > 0 and len(c0_high_conc) > 0:
        c1_pct = c1_high_conc['pct_likely_aggregates'].values[0]
        c0_pct = c0_high_conc['pct_likely_aggregates'].values[0]
        print(f"\n  At highest concentration ({highest_conc:.4g} nM):")
        print(f"    C1 likely aggregates: {c1_pct:.1f}%")
        print(f"    C0 likely aggregates: {c0_pct:.1f}%")
        print(f"    Fold enrichment (C1/C0): {c1_pct/c0_pct:.2f}x" if c0_pct > 0 else "    C0 has no aggregates!")
    
    print(f"\nOutput directory: {output_dir}")
    print(f"Files saved:")
    print(f"  - tracks_with_aggregate_probabilities.csv (all tracks)")
    print(f"  - likely_aggregate_tracks_only.csv (high probability tracks)")
    print(f"  - aggregate_prevalence_by_channel_concentration.csv")
    print(f"  - aggregate_probability_distributions.png")
    print(f"  - aggregate_prevalence_vs_concentration.png")
    print(f"  - mean_aggregate_probability_vs_concentration.png")
    print(f"{'='*80}\n")
    
    return df_tracks_copy


def perform_hdbscan_clustering(X_scaled, df_tracks, output_dir, X_umap=None, min_cluster_size=None, min_samples=None, level='track', channel=None):
    """
    Perform HDBSCAN clustering on track-level data and analyze cluster composition
    across different concentrations.
    
    **BIOLOGICAL CONTEXT (Receptor-Antibody Aggregates):**
    ------------------------------------------------------
    In the C1 channel, clusters with slow diffusion and high confinement may represent
    receptor-antibody aggregates (multiple EGFR receptors crosslinked by bivalent
    Cetuximab antibodies). These "aggregate clusters" are expected to:
      - Increase in prevalence with antibody concentration
      - Show lower D, higher trappedness, more confined diffusion
      - Be MORE COMMON in C1 than C0
    
    Creates visualizations showing how the relative abundance of each cluster
    changes with increasing Cetuximab concentration.
    
    Parameters:
    -----------
    X_scaled : np.ndarray
        Scaled feature data (n_tracks x n_features)
    df_tracks : pd.DataFrame
        Track-level data with experiment_condition and channel columns (single channel only)
    output_dir : Path or str
        Output directory for results
    X_umap : np.ndarray, optional
        UMAP coordinates (n_tracks x 2) for visualization. If provided, creates UMAP colored by clusters.
    min_cluster_size : int, optional
        Minimum cluster size for HDBSCAN. If None, auto-determined based on level and data size.
        Track level: max(50, int(n_samples * 0.01))  [1% of data]
        Cell level: max(20, int(n_samples * 0.10))   [10% of data]
        Patient level: max(20, int(n_samples * 0.025)) [2.5% of data]
    min_samples : int, optional
        Minimum samples in neighborhood for HDBSCAN. If None, defaults to 1.
    level : str
        Level of analysis ('track', 'cell', or 'patient') - determines parameter tuning
    channel : str, optional
        Channel identifier (e.g., 'C0' or 'C1') for labeling outputs. If None, tries to infer from df_tracks.
    """
    from scipy.stats import spearmanr
    
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Infer channel if not provided
    if channel is None and 'channel' in df_tracks.columns:
        unique_channels = df_tracks['channel'].unique()
        if len(unique_channels) == 1:
            channel = unique_channels[0]
        else:
            channel = "Multiple"
    elif channel is None:
        channel = "Unknown"
    
    print(f"\n{'='*80}")
    print(f"HDBSCAN CLUSTERING ANALYSIS - Channel {channel}")
    print(f"{'='*80}")
    
    # Auto-determine parameters based on analysis level
    n_samples_data = len(X_scaled)
    if min_cluster_size is None:
        if level == 'track':
            # Track level: ~5% of data (matches receptor_cluster_analysis.py approach)
            min_cluster_size = max(50, int(n_samples_data * 0.0025))
            if min_samples is None:
                min_samples = 2
        elif level == 'cell':
            # Cell/ROI level: ~10% of data (medium granularity)
            min_cluster_size = max(20, int(n_samples_data * 0.10))
            if min_samples is None:
                min_samples = 2
        else:  # 'patient' or other
            # Patient level: ~2.5% of data (coarser clustering)
            min_cluster_size = max(20, int(n_samples_data * 0.10))
            if min_samples is None:
                min_samples = 2
    else:
        # If explicitly provided, use provided value
        if min_samples is None:
            min_samples = 2
    
    # Perform HDBSCAN clustering
    print(f"\nPerforming HDBSCAN clustering...")
    print(f"  Data size: {n_samples_data} samples")
    print(f"  Analysis level: {level}")
    print(f"  min_cluster_size: {min_cluster_size} ({min_cluster_size/n_samples_data*100:.2f}% of data)")
    print(f"  min_samples: {min_samples}")
    print(f"  metric: euclidean")
    print(f"  cluster_selection_method: eom")
    
    clusterer = HDBSCAN(
        min_cluster_size=min_cluster_size,
        min_samples=min_samples,
        metric='euclidean',
        cluster_selection_method='eom',
        allow_single_cluster=False
    )
    cluster_labels = clusterer.fit_predict(X_scaled)
    
    # Create UMAP visualization colored by clusters (if UMAP coordinates provided)
    if X_umap is not None:
        plot_umap_by_clusters(X_umap, cluster_labels, output_dir)
    
    # Add cluster labels to dataframe
    df_analysis = df_tracks.copy()
    df_analysis['cluster'] = cluster_labels
    
    # Get unique clusters (excluding noise label -1)
    unique_clusters = sorted([c for c in np.unique(cluster_labels) if c != -1])
    n_clusters = len(unique_clusters)
    n_noise = (cluster_labels == -1).sum()
    
    print(f"Clustering Results:")
    print(f"  Number of clusters: {n_clusters}")
    print(f"  Noise points (label=-1): {n_noise} ({n_noise/len(df_tracks)*100:.1f}%)")
    print(f"  Total points clustered: {len(df_tracks) - n_noise}")
    
    # Extract concentration values
    conc_mapping = {}
    for cond in df_tracks['experiment_condition'].unique():
        conc, _ = extract_concentration_from_condition(cond)
        conc_mapping[cond] = conc
    
    df_analysis['concentration'] = df_analysis['experiment_condition'].map(conc_mapping)
    
    # Filter out noise and unknown concentrations
    df_analysis = df_analysis[(df_analysis['cluster'] != -1) & (df_analysis['concentration'] != float('inf'))].copy()
    
    # ========================================================================
    # 1. CLUSTER SIZE DISTRIBUTION ACROSS CONCENTRATIONS
    # ========================================================================
    print(f"\n1. Analyzing cluster composition across concentrations...")
    
    # Get sorted experiments by concentration
    experiments = sort_experiments_by_concentration(df_tracks['experiment_condition'].unique())
    concentrations = sorted(set([conc_mapping.get(e, float('inf')) for e in experiments if conc_mapping.get(e) != float('inf')]))
    
    # For each experiment, calculate cluster composition
    cluster_composition = []
    
    for exp in experiments:
        conc = conc_mapping.get(exp)
        if conc == float('inf'):
            continue
        
        df_exp = df_analysis[df_analysis['experiment_condition'] == exp]
        if len(df_exp) == 0:
            continue
        
        # Count tracks in each cluster for this experiment
        cluster_counts = df_exp['cluster'].value_counts().sort_index()
        total_tracks = len(df_exp)
        
        for cluster_id in unique_clusters:
            count = cluster_counts.get(cluster_id, 0)
            pct = (count / total_tracks) * 100 if total_tracks > 0 else 0
            cluster_composition.append({
                'experiment': exp,
                'concentration': conc,
                'cluster': cluster_id,
                'track_count': count,
                'percentage': pct
            })
    
    df_composition = pd.DataFrame(cluster_composition)
    composition_csv = output_dir / 'cluster_composition_by_concentration.csv'
    df_composition.to_csv(composition_csv, index=False)
    print(f"  Saved: cluster_composition_by_concentration.csv")
    
    # ========================================================================
    # 2. VISUALIZATION: CLUSTER ABUNDANCE BY CONCENTRATION
    # ========================================================================
    print(f"\n2. Creating cluster abundance plots...")
    
    # Stacked bar chart showing cluster percentages by concentration
    fig, ax = plt.subplots(figsize=(14, 8))
    
    x_pos = np.arange(len(concentrations))
    width = 0.6
    
    # Use consistent color palette for clusters (tab20)
    cmap = plt.cm.get_cmap('tab20')
    colors = [cmap(i % 20) for i in range(max(n_clusters, 10))]
    
    bottom = np.zeros(len(concentrations))
    
    for cluster_id in unique_clusters:
        cluster_data = df_composition[df_composition['cluster'] == cluster_id]
        percentages = []
        
        for conc in concentrations:
            data_for_conc = cluster_data[cluster_data['concentration'] == conc]
            if len(data_for_conc) > 0:
                percentages.append(data_for_conc['percentage'].values[0])
            else:
                percentages.append(0)
        
        ax.bar(x_pos, percentages, width, label=f'Cluster {cluster_id}', 
               bottom=bottom, color=colors[cluster_id % len(colors)], edgecolor='black', linewidth=0.5)
        bottom += np.array(percentages)
    
    ax.set_xlabel('Cetuximab Concentration (nM)', fontsize=FONT_SIZES['tick'], fontweight='bold')
    ax.set_ylabel('Percentage of Tracks (%)', fontsize=FONT_SIZES['tick'], fontweight='bold')
    ax.set_title(f'HDBSCAN Cluster Composition by Concentration - Channel {channel}', fontsize=FONT_SIZES['tick'], fontweight='bold')
    ax.set_xticks(x_pos)
    ax.set_xticklabels([f'{c:.4g}' for c in concentrations], fontsize=FONT_SIZES['label'])
    ax.set_ylim(0, 100)
    ax.legend(fontsize=FONT_SIZES['tick'], loc='upper left', bbox_to_anchor=(1, 1), ncol=1)
    ax.grid(axis='y', alpha=0.3, linestyle='--')
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    
    plt.tight_layout()
    plt.savefig(output_dir / 'cluster_abundance_stacked_bars.png', dpi=300, bbox_inches='tight')
    print(f"  Saved: cluster_abundance_stacked_bars.png")
    plt.close()
    
    # ========================================================================
    # 3. LINE PLOTS: INDIVIDUAL CLUSTER TRENDS
    # ========================================================================
    print(f"\n3. Creating individual cluster trend lines...")
    
    fig, ax = plt.subplots(figsize=(14, 8))
    
    # Use consistent color palette for clusters (tab20)
    cmap = plt.cm.get_cmap('tab20')
    colors_line = [cmap(i % 20) for i in range(max(n_clusters, 10))]
    
    # Handle log scale with concentration 0 separately
    # We'll plot concentration 0 at a special position and use log scale for others
    has_zero_conc = 0 in concentrations
    
    if has_zero_conc:
        # Separate zero from non-zero concentrations
        nonzero_concentrations = [c for c in concentrations if c > 0]
        
        for cluster_id in unique_clusters:
            cluster_data = df_composition[df_composition['cluster'] == cluster_id]
            cluster_data_sorted = cluster_data.sort_values('concentration')
            
            # Separate zero and non-zero data
            zero_data = cluster_data_sorted[cluster_data_sorted['concentration'] == 0]
            nonzero_data = cluster_data_sorted[cluster_data_sorted['concentration'] > 0]
            
            color = colors_line[cluster_id % len(colors_line)]
            
            # Plot zero concentration separately at x=0.0001 (visually separated)
            if len(zero_data) > 0:
                ax.plot([0.0001], zero_data['percentage'].values,
                       marker='s', markersize=10, label=f'Cluster {cluster_id}',
                       color=color, linestyle='none', markeredgecolor='black', markeredgewidth=1.5)
            
            # Plot non-zero concentrations with line
            if len(nonzero_data) > 0:
                # Don't add label if already added for zero point
                label = None if len(zero_data) > 0 else f'Cluster {cluster_id}'
                ax.plot(nonzero_data['concentration'], nonzero_data['percentage'],
                       marker='o', linewidth=2.5, markersize=8, label=label,
                       color=color)
    else:
        # No zero concentration, plot normally
        for cluster_id in unique_clusters:
            cluster_data = df_composition[df_composition['cluster'] == cluster_id]
            cluster_data_sorted = cluster_data.sort_values('concentration')
            
            ax.plot(cluster_data_sorted['concentration'], cluster_data_sorted['percentage'],
                   marker='o', linewidth=2.5, markersize=8, label=f'Cluster {cluster_id}',
                   color=colors_line[cluster_id % len(colors_line)])
    
    ax.set_xlabel('Cetuximab Concentration (nM)', fontsize=FONT_SIZES['tick'], fontweight='bold')
    ax.set_ylabel('Percentage of Tracks (%)', fontsize=FONT_SIZES['tick'], fontweight='bold')
    ax.set_title(f'HDBSCAN Cluster Trends Across Concentrations - Channel {channel}\n(Log Scale)', fontsize=FONT_SIZES['tick'], fontweight='bold')
    ax.set_xscale('log')
    
    # Set appropriate x-axis ticks
    if has_zero_conc:
        # Include the special position for zero and non-zero concentrations
        all_x_positions = [0.0001] + nonzero_concentrations
        ax.set_xticks(all_x_positions)
        ax.set_xticklabels(['0'] + [f'{c:.4g}' for c in nonzero_concentrations], fontsize=FONT_SIZES['label'])
    else:
        ax.set_xticks(concentrations)
        ax.set_xticklabels([f'{c:.4g}' for c in concentrations], fontsize=FONT_SIZES['label'])
    ax.legend(fontsize=FONT_SIZES['label'], loc='best', ncol=2)
    ax.grid(alpha=0.3, linestyle='--')
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    
    plt.tight_layout()
    plt.savefig(output_dir / 'cluster_trends_line_plots.png', dpi=300, bbox_inches='tight')
    print(f"  Saved: cluster_trends_line_plots.png")
    plt.close()
    
    # ========================================================================
    # 4. CORRELATION ANALYSIS: CLUSTER SIZE VS CONCENTRATION
    # ========================================================================
    print(f"\n4. Computing cluster size vs concentration correlations (using log-concentration)...")
    
    correlation_results = []
    
    for cluster_id in unique_clusters:
        cluster_data = df_composition[df_composition['cluster'] == cluster_id]
        
        if len(cluster_data) < 3:
            continue
        
        conc_vals = cluster_data['concentration'].values
        pct_vals = cluster_data['percentage'].values
        
        # Filter out zero concentrations (log(0) = -inf) and any inf/nan values
        valid_mask = (conc_vals > 0) & np.isfinite(conc_vals) & np.isfinite(pct_vals)
        
        if valid_mask.sum() < 3:
            # Not enough valid data points for correlation
            continue
        
        conc_vals_valid = conc_vals[valid_mask]
        pct_vals_valid = pct_vals[valid_mask]
        
        # Convert concentration to log scale
        log_conc_vals = np.log10(conc_vals_valid)
        
        # Verify no inf/nan after log transform
        if not (np.isfinite(log_conc_vals).all() and np.isfinite(pct_vals_valid).all()):
            continue
        
        # Spearman correlation (with log-concentration)
        corr_spearman, pval_spearman = spearmanr(log_conc_vals, pct_vals_valid)
        
        # Pearson correlation (with log-concentration)
        from scipy.stats import pearsonr
        corr_pearson, pval_pearson = pearsonr(log_conc_vals, pct_vals_valid)
        
        # Determine trend
        trend = 'Increasing' if corr_spearman > 0 else 'Decreasing'
        
        correlation_results.append({
            'cluster': cluster_id,
            'spearman_r': corr_spearman,
            'spearman_p': pval_spearman,
            'pearson_r': corr_pearson,
            'pearson_p': pval_pearson,
            'trend': trend,
            'significant': pval_spearman < 0.05,
            'n_points': len(log_conc_vals)
        })
    
    df_correlations = pd.DataFrame(correlation_results)
    df_correlations = df_correlations.sort_values('spearman_r', ascending=False)
    
    corr_csv = output_dir / 'cluster_concentration_correlations.csv'
    df_correlations.to_csv(corr_csv, index=False)
    print(f"  Saved: cluster_concentration_correlations.csv")
    
    # ========================================================================
    # 5. SUMMARY TABLE
    # ========================================================================
    print(f"\n{'='*80}")
    print(f"CLUSTER-CONCENTRATION CORRELATION SUMMARY")
    print(f"{'='*80}")
    
    if len(df_correlations) > 0:
        print(f"{'Cluster':<10} {'Trend':<15} {'Spearman r':<15} {'p-value':<12} {'N points':<10} {'Significant':<12}")
        print(f"{'-'*74}")
        
        for idx, row in df_correlations.iterrows():
            print(f"{int(row['cluster']):<10} {row['trend']:<15} {row['spearman_r']:>14.4f} {row['spearman_p']:>11.2e} {int(row['n_points']):<10} {'Yes' if row['significant'] else 'No':<12}")
    else:
        print("  No clusters with sufficient data for correlation analysis (need ≥3 valid concentration points)")
    
    print(f"\n{'='*80}")
    print(f"HDBSCAN CLUSTERING ANALYSIS COMPLETE!")
    print(f"{'='*80}")
    print(f"\nKey Findings:")
    
    if len(df_correlations) > 0:
        n_sig_clusters = df_correlations['significant'].sum()
        print(f"  Number of clusters with concentration-dependent composition: {n_sig_clusters} out of {len(df_correlations)} analyzed")
        
        if n_sig_clusters > 0:
            increasing_clusters = df_correlations[(df_correlations['trend'] == 'Increasing') & (df_correlations['significant'])]['cluster'].tolist()
            decreasing_clusters = df_correlations[(df_correlations['trend'] == 'Decreasing') & (df_correlations['significant'])]['cluster'].tolist()
            
            if increasing_clusters:
                print(f"  Clusters increasing with concentration: {increasing_clusters}")
            if decreasing_clusters:
                print(f"  Clusters decreasing with concentration: {decreasing_clusters}")
    else:
        print(f"  No correlation analysis possible (insufficient valid concentration data)")
    
    print(f"  Total clusters found: {n_clusters}")
    print(f"  Noise points: {n_noise} ({n_noise/(n_noise + len(df_analysis))*100:.1f}%)")
    
    print(f"\nOutput directory: {output_dir}")
    print(f"Files saved:")
    print(f"  - cluster_composition_by_concentration.csv")
    print(f"  - cluster_concentration_correlations.csv")
    print(f"  - cluster_abundance_stacked_bars.png")
    print(f"  - cluster_trends_line_plots.png")


def analyze_aggregate_manifold_structure(df_tracks, output_dir, umap_params_list=None):
    """
    Analyze potential "stringy" aggregate structures in UMAP space.
    
    **HYPOTHESIS:**
    ---------------
    Aggregates of varying sizes (1, 2, 3+ receptors) form a continuous manifold
    rather than discrete clusters. This appears as a "stringy" structure in UMAP
    because mobility changes gradually with aggregate size.
    
    **ANALYSIS APPROACH:**
    ----------------------
    1. Test multiple UMAP hyperparameters (n_neighbors, min_dist, spread)
    2. Identify linear/curved structures using density gradients
    3. Analyze feature gradients along the manifold
    4. Color by concentration, diffusion type, and aggregate probability
    5. Quantify "stringiness" using local density and curvature
    
    Parameters:
    -----------
    df_tracks : pd.DataFrame
        Track-level data with aggregate features
    output_dir : Path
        Output directory
    umap_params_list : list of dict, optional
        List of UMAP parameter combinations to test. If None, uses defaults.
        Example: [{'n_neighbors': 5, 'min_dist': 0.01, 'spread': 1.0},
                  {'n_neighbors': 15, 'min_dist': 0.1, 'spread': 2.0}]
    """
    from sklearn.preprocessing import StandardScaler
    from sklearn.neighbors import NearestNeighbors
    from scipy.spatial.distance import pdist, squareform
    from scipy.stats import gaussian_kde
    import umap
    
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    print(f"\n{'='*80}")
    print(f"AGGREGATE MANIFOLD STRUCTURE ANALYSIS")
    print(f"Identifying stringy/continuous structures from varying aggregate sizes")
    print(f"{'='*80}")
    
    # Default parameter grid if not specified
    if umap_params_list is None:
        umap_params_list = [
            # Low spread = tighter, more discrete clusters
            {'n_neighbors': 5, 'min_dist': 0.01, 'spread': 0.5, 'name': 'tight'},
            # Default spread = balanced
            {'n_neighbors': 5, 'min_dist': 0.01, 'spread': 1.0, 'name': 'default'},
            # High spread = more continuous, reveals manifolds
            {'n_neighbors': 5, 'min_dist': 0.01, 'spread': 2.0, 'name': 'spread'},
            # Higher n_neighbors = more global structure
            {'n_neighbors': 15, 'min_dist': 0.1, 'spread': 1.0, 'name': 'global'},
        ]
    
    # 15 aggregate features
    aggregate_features = [
        'D', 'avgSL', 'Alpha', 'perc_CD', 'perc_SD', 'perc_ND',
        'Trappedness', 'confinement_ratio', 'Efficiency', 'Volume',
        't0', 't1', 't2', 't3',
        'median_photon_count'
    ]
    
    available_features = [f for f in aggregate_features if f in df_tracks.columns]
    print(f"\nUsing {len(available_features)} aggregate features")
    
    # Get channels
    channels = sorted(df_tracks['channel'].unique())
    
    # Process each channel separately
    for channel in channels:
        print(f"\n{'='*80}")
        print(f"ANALYZING CHANNEL: {channel}")
        print(f"{'='*80}")
        
        df_channel = df_tracks[df_tracks['channel'] == channel].copy()
        
        # Add concentration column
        df_channel['concentration'] = df_channel['experiment_condition'].apply(
            lambda x: extract_concentration_from_condition(x)[0]
        )
        
        # Clean data
        df_clean = df_channel.dropna(subset=available_features).copy()
        X = df_clean[available_features].values
        
        # Remove inf
        inf_mask = ~np.isfinite(X).all(axis=1)
        if inf_mask.any():
            df_clean = df_clean[~inf_mask].copy()
            X = df_clean[available_features].values
        
        if len(df_clean) == 0:
            print(f"No valid data for {channel}")
            continue
        
        # Standardize
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)
        
        print(f"Channel {channel}: {len(df_clean):,} tracks")
        
        # Test different UMAP parameters
        for param_idx, params in enumerate(umap_params_list, 1):
            param_name = params.get('name', f'config_{param_idx}')
            print(f"\n{'='*60}")
            print(f"Testing UMAP config: {param_name}")
            print(f"  n_neighbors={params['n_neighbors']}, min_dist={params['min_dist']}, spread={params['spread']}")
            print(f"{'='*60}")
            
            # Compute UMAP
            reducer = umap.UMAP(
                n_neighbors=params['n_neighbors'],
                min_dist=params['min_dist'],
                spread=params.get('spread', 1.0),
                n_components=2,
                metric='euclidean',
                random_state=42,
                n_jobs=-1
            )
            X_umap = reducer.fit_transform(X_scaled)
            
            df_result = df_clean.copy()
            df_result['umap_1'] = X_umap[:, 0]
            df_result['umap_2'] = X_umap[:, 1]
            
            # ================================================================
            # COMPUTE LOCAL DENSITY (for identifying stringy structures)
            # ================================================================
            print("\nComputing local density...")
            # Use k-nearest neighbors in UMAP space
            nbrs = NearestNeighbors(n_neighbors=20, algorithm='ball_tree').fit(X_umap)
            distances, indices = nbrs.kneighbors(X_umap)
            
            # Local density = inverse of mean distance to k nearest neighbors
            df_result['local_density'] = 1.0 / (distances[:, 1:].mean(axis=1) + 1e-10)
            
            # ================================================================
            # COMPUTE LOCAL CURVATURE (for identifying linear vs curved structures)
            # ================================================================
            print("Computing local curvature...")
            curvatures = []
            for i in range(len(X_umap)):
                # Get 10 nearest neighbors
                nn_indices = indices[i, 1:11]
                nn_points = X_umap[nn_indices]
                
                # Fit line using PCA
                from sklearn.decomposition import PCA
                pca = PCA(n_components=2)
                pca.fit(nn_points)
                
                # Curvature = ratio of 2nd to 1st principal component variance
                # High curvature = curved structure, Low curvature = linear structure
                if pca.explained_variance_[0] > 1e-10:
                    curvature = pca.explained_variance_[1] / pca.explained_variance_[0]
                else:
                    curvature = 0.0
                curvatures.append(curvature)
            
            df_result['local_curvature'] = curvatures
            
            # ================================================================
            # CREATE VISUALIZATIONS
            # ================================================================
            channel_dir = output_dir / channel / param_name
            channel_dir.mkdir(parents=True, exist_ok=True)
            
            # Get unified concentration colors
            all_concentrations = sorted(df_result['concentration'].unique())
            conc_to_color = {conc: idx for idx, conc in enumerate(all_concentrations)}
            
            # Create multi-panel figure
            fig, axes = plt.subplots(2, 3, figsize=(24, 16))
            
            # 1. Colored by concentration
            ax = axes[0, 0]
            for conc in all_concentrations:
                mask = df_result['concentration'] == conc
                color_idx = conc_to_color[conc]
                label = f'{conc:.4g} nM' if conc > 0 else '0 nM'
                ax.scatter(df_result.loc[mask, 'umap_1'], df_result.loc[mask, 'umap_2'],
                          c=[plt.cm.tab20(color_idx % 20)], s=10, alpha=0.6, label=label)
            ax.set_title(f'By Concentration\n{channel} - {param_name}', fontsize=FONT_SIZES['subtitle'], fontweight='bold')
            ax.set_xlabel('UMAP 1', fontsize=FONT_SIZES['label'])
            ax.set_ylabel('UMAP 2', fontsize=FONT_SIZES['label'])
            ax.legend(loc='best', fontsize=FONT_SIZES['annotation'])
            ax.grid(True, alpha=0.3)
            
            # 2. Colored by diffusion type (if available)
            ax = axes[0, 1]
            if 'perc_ND' in df_result.columns and 'perc_DM' in df_result.columns and 'perc_CD' in df_result.columns and 'perc_SD' in df_result.columns:
                # Determine dominant diffusion type
                diffusion_cols = ['perc_ND', 'perc_DM', 'perc_CD', 'perc_SD']
                df_result['dominant_diffusion'] = df_result[diffusion_cols].idxmax(axis=1)
                
                diffusion_colors = {'perc_ND': 'blue', 'perc_DM': 'green', 
                                   'perc_CD': 'orange', 'perc_SD': 'red'}
                diffusion_labels = {'perc_ND': 'Normal', 'perc_DM': 'Directed', 
                                   'perc_CD': 'Confined', 'perc_SD': 'Subdiffusive'}
                
                for dtype, color in diffusion_colors.items():
                    mask = df_result['dominant_diffusion'] == dtype
                    if mask.any():
                        ax.scatter(df_result.loc[mask, 'umap_1'], df_result.loc[mask, 'umap_2'],
                                 c=color, s=10, alpha=0.6, label=diffusion_labels[dtype])
            ax.set_title(f'By Dominant Diffusion Type\n{channel} - {param_name}', fontsize=FONT_SIZES['subtitle'], fontweight='bold')
            ax.set_xlabel('UMAP 1', fontsize=FONT_SIZES['label'])
            ax.set_ylabel('UMAP 2', fontsize=FONT_SIZES['label'])
            ax.legend(loc='best', fontsize=FONT_SIZES['annotation'])
            ax.grid(True, alpha=0.3)
            
            # 3. Colored by aggregate probability (if available)
            ax = axes[0, 2]
            if 'aggregate_probability' in df_result.columns:
                scatter = ax.scatter(df_result['umap_1'], df_result['umap_2'],
                                   c=df_result['aggregate_probability'],
                                   s=10, alpha=0.6, cmap='RdYlBu_r', vmin=0, vmax=1)
                plt.colorbar(scatter, ax=ax, label='Aggregate Probability')
            ax.set_title(f'By Aggregate Probability\n{channel} - {param_name}', fontsize=FONT_SIZES['subtitle'], fontweight='bold')
            ax.set_xlabel('UMAP 1', fontsize=FONT_SIZES['label'])
            ax.set_ylabel('UMAP 2', fontsize=FONT_SIZES['label'])
            ax.grid(True, alpha=0.3)
            
            # 4. Colored by local density
            ax = axes[1, 0]
            scatter = ax.scatter(df_result['umap_1'], df_result['umap_2'],
                               c=df_result['local_density'],
                               s=10, alpha=0.6, cmap='viridis')
            plt.colorbar(scatter, ax=ax, label='Local Density')
            ax.set_title(f'Local Density\n(High = Dense clusters, Low = Sparse/stringy)', 
                        fontsize=FONT_SIZES['subtitle'], fontweight='bold')
            ax.set_xlabel('UMAP 1', fontsize=FONT_SIZES['label'])
            ax.set_ylabel('UMAP 2', fontsize=FONT_SIZES['label'])
            ax.grid(True, alpha=0.3)
            
            # 5. Colored by local curvature
            ax = axes[1, 1]
            scatter = ax.scatter(df_result['umap_1'], df_result['umap_2'],
                               c=df_result['local_curvature'],
                               s=10, alpha=0.6, cmap='plasma')
            plt.colorbar(scatter, ax=ax, label='Local Curvature')
            ax.set_title(f'Local Curvature\n(High = Curved, Low = Linear/stringy)', 
                        fontsize=FONT_SIZES['subtitle'], fontweight='bold')
            ax.set_xlabel('UMAP 1', fontsize=FONT_SIZES['label'])
            ax.set_ylabel('UMAP 2', fontsize=FONT_SIZES['label'])
            ax.grid(True, alpha=0.3)
            
            # 6. Colored by diffusion coefficient D
            ax = axes[1, 2]
            if 'D' in df_result.columns:
                scatter = ax.scatter(df_result['umap_1'], df_result['umap_2'],
                                   c=df_result['D'],
                                   s=10, alpha=0.6, cmap='coolwarm')
                plt.colorbar(scatter, ax=ax, label='D (µm²/s)')
            ax.set_title(f'By Diffusion Coefficient\n{channel} - {param_name}', fontsize=FONT_SIZES['subtitle'], fontweight='bold')
            ax.set_xlabel('UMAP 1', fontsize=FONT_SIZES['label'])
            ax.set_ylabel('UMAP 2', fontsize=FONT_SIZES['label'])
            ax.grid(True, alpha=0.3)
            
            plt.tight_layout()
            plt.savefig(channel_dir / f'manifold_analysis_{param_name}.png', dpi=300, bbox_inches='tight')
            plt.close()
            
            # Save data
            df_result.to_csv(channel_dir / f'manifold_data_{param_name}.csv', index=False)
            
            # ================================================================
            # QUANTIFY STRINGINESS
            # ================================================================
            print(f"\nStringiness metrics for {channel} - {param_name}:")
            print(f"  Mean local density: {df_result['local_density'].mean():.4f}")
            print(f"  Std local density: {df_result['local_density'].std():.4f}")
            print(f"  Mean local curvature: {df_result['local_curvature'].mean():.4f}")
            print(f"  Std local curvature: {df_result['local_curvature'].std():.4f}")
            
            # Identify potential "string" regions (low curvature, moderate density)
            stringy_mask = (df_result['local_curvature'] < df_result['local_curvature'].quantile(0.25)) & \
                          (df_result['local_density'] > df_result['local_density'].quantile(0.25))
            n_stringy = stringy_mask.sum()
            print(f"  Potential 'stringy' tracks: {n_stringy} ({100*n_stringy/len(df_result):.1f}%)")
            
            if n_stringy > 0:
                print(f"    Mean concentration in stringy region: {df_result.loc[stringy_mask, 'concentration'].mean():.4g} nM")
                if 'aggregate_probability' in df_result.columns:
                    print(f"    Mean aggregate prob in stringy region: {df_result.loc[stringy_mask, 'aggregate_probability'].mean():.4f}")
    
    print(f"\n{'='*80}")
    print(f"MANIFOLD ANALYSIS COMPLETE")
    print(f"{'='*80}")
    print(f"\nOutput directory: {output_dir}")
    print(f"\nInterpretation Guide:")
    print(f"  - LOW CURVATURE + MODERATE DENSITY = Linear/stringy structures (aggregate manifold)")
    print(f"  - HIGH DENSITY + LOW CURVATURE = Dense linear clusters")
    print(f"  - HIGH CURVATURE = Curved/blob-like clusters")
    print(f"  - Spread parameter: Higher spread (2.0) reveals continuous manifolds better")
    print(f"  - If stringy structures are enriched at high concentrations → aggregate manifold!")


def perform_aggregate_focused_umap(df_tracks, output_dir, generate_per_metric_plots=True):
    """
    Perform UMAP analysis using ONLY the 15 metrics used for aggregate probability scoring.
    
    **IMPORTANT: ANALYZES EACH CHANNEL SEPARATELY**
    ------------------------------------------------
    C0 and C1 are fundamentally different (control vs antibody-labeled), so they must be
    analyzed in separate UMAP spaces. This allows each channel to reveal its own distinct
    behavioral patterns without being constrained by the other channel's data distribution.
    
    **RATIONALE:**
    --------------
    The aggregate probability is normally distributed because it's a weighted average
    of many features. However, using ONLY the aggregate-relevant features for UMAP
    may expose distinct behavioral clusters that are masked when using all 41 features.
    
    This focused UMAP might reveal:
      - A distinct "aggregate cluster" in C1 (high in slow/confined tracks)
      - Clearer separation between diffusive behaviors
      - Concentration-dependent cluster evolution
      - Cell line-specific aggregate patterns
    
    **15 AGGREGATE FEATURES:**
    -------------------------
    Diffusion (6): D, avgSL, Alpha, perc_CD, perc_SD, perc_ND
    Confinement (4): Trappedness, confinement_ratio, Efficiency, Volume
    HMM States (4): t0, t1, t2, t3
    Photon Count (1): median_photon_count
    
    Parameters:
    -----------
    df_tracks : pd.DataFrame
        Track-level data with all features
    output_dir : Path
        Output directory for results
    generate_per_metric_plots : bool, default True
        Whether to generate individual UMAP plots colored by each of the 15 aggregate features
    """
    from sklearn.preprocessing import StandardScaler
    from sklearn.decomposition import PCA
    from sklearn.cluster import HDBSCAN
    import umap
    
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    print(f"\n{'='*80}")
    print(f"AGGREGATE-FOCUSED UMAP ANALYSIS (15 Features)")
    print(f"PER-CHANNEL ANALYSIS (C0 and C1 analyzed separately)")
    print(f"{'='*80}")
    
    # ========================================================================
    # DEFINE 15 AGGREGATE FEATURES (same as in probability calculation)
    # ========================================================================
    aggregate_feature_names = [
        # Diffusion (6 features)
        'D', 'avgSL', 'Alpha', 'perc_CD', 'perc_SD', 'perc_ND',
        # Confinement (4 features)
        'Trappedness', 'confinement_ratio', 'Efficiency', 'Volume',
        # HMM States (4 features)
        't0', 't1', 't2', 't3',
        # Photon Count (1 feature)
        'median_photon_count'
    ]
    
    # Check which features are available
    available_features = [f for f in aggregate_feature_names if f in df_tracks.columns]
    missing_features = [f for f in aggregate_feature_names if f not in df_tracks.columns]
    
    if missing_features:
        print(f"WARNING: Missing features: {missing_features}")
    
    print(f"Using {len(available_features)}/15 aggregate-relevant features:")
    for i, feat in enumerate(available_features, 1):
        print(f"  {i:2d}. {feat}")
    
    # Get unique channels
    channels = sorted(df_tracks['channel'].unique())
    print(f"\nChannels found: {channels}")
    print(f"{'='*80}")
    
    # Store results for each channel
    all_channel_data = []
    
    # ========================================================================
    # PROCESS EACH CHANNEL SEPARATELY
    # ========================================================================
    for channel in channels:
        print(f"\n{'='*80}")
        print(f"PROCESSING CHANNEL: {channel}")
        print(f"{'='*80}")
        
        # Filter to this channel only
        df_channel = df_tracks[df_tracks['channel'] == channel].copy()
        print(f"Channel {channel} tracks: {len(df_channel):,}")
        
        # ====================================================================
        # PREPARE DATA FOR THIS CHANNEL
        # ====================================================================
        df_clean = df_channel.dropna(subset=available_features).copy()
        print(f"After removing NaN: {len(df_clean):,} tracks")
        
        # Extract features
        X = df_clean[available_features].values
        
        # Check for and handle infinite values
        inf_mask = ~np.isfinite(X).all(axis=1)
        n_inf = inf_mask.sum()
        if n_inf > 0:
            print(f"WARNING: Found {n_inf} tracks with infinite values. Removing them.")
            df_clean = df_clean[~inf_mask].copy()
            X = df_clean[available_features].values
            print(f"After removing infinite values: {len(df_clean):,} tracks")
        
        if len(df_clean) == 0:
            print(f"ERROR: No valid data remaining for channel {channel}!")
            continue
        
        # Replace any remaining inf with nan and check again
        X = np.where(np.isfinite(X), X, np.nan)
        
        # Check for columns with all NaN or zero variance
        col_has_variance = np.nanstd(X, axis=0) > 0
        channel_available_features = available_features.copy()
        if not col_has_variance.all():
            problematic_cols = [channel_available_features[i] for i, has_var in enumerate(col_has_variance) if not has_var]
            print(f"WARNING: Features with no variance in {channel}: {problematic_cols}")
            # Remove these features
            valid_feature_indices = np.where(col_has_variance)[0]
            channel_available_features = [channel_available_features[i] for i in valid_feature_indices]
            X = X[:, valid_feature_indices]
            print(f"Using {len(channel_available_features)} features with valid variance")
        
        # Final NaN check after inf replacement
        nan_mask = np.isnan(X).any(axis=1)
        if nan_mask.any():
            print(f"WARNING: Found {nan_mask.sum()} tracks with NaN after processing. Removing them.")
            df_clean = df_clean[~nan_mask].copy()
            X = df_clean[channel_available_features].values
            print(f"Final data for {channel}: {len(df_clean):,} tracks")
        
        # Standardize features (per channel)
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)
        
        # ====================================================================
        # COMPUTE UMAP (2D) - SEPARATE FOR THIS CHANNEL
        # ====================================================================
        print(f"\nComputing UMAP embedding for {channel}...")
        reducer = umap.UMAP(
            n_neighbors=5,        # Lower = more local structure, tighter clusters
            min_dist=0.01,        # Lower = points pack more tightly
            n_components=2,
            metric='euclidean',
            random_state=42,
            n_jobs=-1
        )
        X_umap = reducer.fit_transform(X_scaled)
        
        df_clean[f'umap_1'] = X_umap[:, 0]
        df_clean[f'umap_2'] = X_umap[:, 1]
        
        print(f"  UMAP 1 range: [{X_umap[:, 0].min():.2f}, {X_umap[:, 0].max():.2f}]")
        print(f"  UMAP 2 range: [{X_umap[:, 1].min():.2f}, {X_umap[:, 1].max():.2f}]")
        
        # ====================================================================
        # PERFORM HDBSCAN CLUSTERING - SEPARATE FOR THIS CHANNEL
        # ====================================================================
        print(f"\nPerforming HDBSCAN clustering for {channel}...")
        clusterer = HDBSCAN(
            min_cluster_size=max(50, int(len(df_clean) * 0.05)),
            min_samples=2,
            metric='euclidean',
            cluster_selection_method='eom'
        )
        cluster_labels = clusterer.fit_predict(X_scaled)
        df_clean[f'cluster'] = cluster_labels
        
        n_clusters = len([c for c in np.unique(cluster_labels) if c != -1])
        n_noise = np.sum(cluster_labels == -1)
        print(f"  Found {n_clusters} clusters in {channel}")
        print(f"  Noise points: {n_noise:,} ({100*n_noise/len(df_clean):.1f}%)")
        
        # Store this channel's data
        all_channel_data.append(df_clean)
    
    # Combine all channels
    if not all_channel_data:
        print("ERROR: No valid channel data!")
        return pd.DataFrame()
    
    df_all_channels = pd.concat(all_channel_data, ignore_index=True)
    print(f"\n{'='*80}")
    print(f"COMBINED RESULTS: {len(df_all_channels):,} tracks across {len(channels)} channels")
    print(f"{'='*80}")
    
    # ========================================================================
    # VISUALIZATIONS (Each channel has its own UMAP space)
    # ========================================================================
    print("\nCreating visualizations...")
    
    # Define colormap
    cmap = plt.cm.tab20
    
    # ------------------------------------------------------------------------
    # 1. UMAP colored by CLUSTER (per channel, side-by-side)
    # ------------------------------------------------------------------------
    fig, axes = plt.subplots(1, len(channels), figsize=(10*len(channels), 8))
    if len(channels) == 1:
        axes = [axes]
    
    for ax, channel in zip(axes, channels):
        df_channel = df_all_channels[df_all_channels['channel'] == channel]
        
        # Plot noise points first (gray)
        noise_mask = df_channel['cluster'] == -1
        if noise_mask.any():
            ax.scatter(df_channel.loc[noise_mask, 'umap_1'], 
                      df_channel.loc[noise_mask, 'umap_2'],
                      c='lightgray', s=1, alpha=0.3, label='Noise')
        
        # Plot clusters
        clusters = sorted([c for c in df_channel['cluster'].unique() if c != -1])
        for cluster_id in clusters:
            mask = df_channel['cluster'] == cluster_id
            n_points = mask.sum()
            ax.scatter(df_channel.loc[mask, 'umap_1'],
                      df_channel.loc[mask, 'umap_2'],
                      c=[cmap(cluster_id % 20)], s=5, alpha=0.6,
                      label=f'C{cluster_id} (n={n_points:,})')
        
        ax.set_xlabel('UMAP 1', fontsize=FONT_SIZES['label'])
        ax.set_ylabel('UMAP 2', fontsize=FONT_SIZES['label'])
        ax.set_title(f'Aggregate-Focused UMAP\n{channel} Channel (Clusters)', fontsize=FONT_SIZES['subtitle'], fontweight='bold')
        ax.legend(bbox_to_anchor=(1.05, 1), loc='upper left', fontsize=FONT_SIZES['annotation'], markerscale=2)
        ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(output_dir / 'aggregate_focused_umap_clusters.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    # ------------------------------------------------------------------------
    # 2. UMAP colored by CONCENTRATION (per channel)
    # ------------------------------------------------------------------------
    # 2. UMAP colored by CONCENTRATION (per channel, side-by-side)
    # ------------------------------------------------------------------------
    # First, extract ALL concentrations across ALL channels to create unified color mapping
    df_all_channels_copy = df_all_channels.copy()
    df_all_channels_copy['concentration'] = df_all_channels_copy['experiment_condition'].apply(
        lambda x: extract_concentration_from_condition(x)[0]
    )
    all_concentrations = sorted(df_all_channels_copy['concentration'].unique())
    
    # Create unified concentration-to-color mapping
    conc_to_color_idx = {conc: idx for idx, conc in enumerate(all_concentrations)}
    
    print(f"\nUnified concentration color mapping across all channels:")
    for conc, idx in conc_to_color_idx.items():
        print(f"  {conc:.4g} nM -> color index {idx}")
    
    fig, axes = plt.subplots(1, len(channels), figsize=(10*len(channels), 8))
    if len(channels) == 1:
        axes = [axes]
    
    for ax, channel in zip(axes, channels):
        df_channel = df_all_channels_copy[df_all_channels_copy['channel'] == channel]
        
        # Get concentrations present in this channel
        concentrations_in_channel = sorted(df_channel['concentration'].unique())
        
        for conc in concentrations_in_channel:
            mask = df_channel['concentration'] == conc
            n_points = mask.sum()
            
            # Use unified color index across all channels
            color_idx = conc_to_color_idx[conc]
            
            # Handle concentration 0 separately for display
            if conc == 0:
                label = f'0 nM (n={n_points:,})'
            else:
                label = f'{conc:.4g} nM (n={n_points:,})'
            
            ax.scatter(df_channel.loc[mask, 'umap_1'],
                      df_channel.loc[mask, 'umap_2'],
                      c=[cmap(color_idx % 20)], s=5, alpha=0.6,
                      label=label)
        
        ax.set_xlabel('UMAP 1', fontsize=FONT_SIZES['label'], fontweight='bold')
        ax.set_ylabel('UMAP 2', fontsize=FONT_SIZES['label'], fontweight='bold')
        ax.set_title(f'{channel} Channel\nAggregate-Focused UMAP (by Concentration)\n[Separate UMAP space per channel]', 
                    fontsize=FONT_SIZES['tick'], fontweight='bold')
        ax.legend(bbox_to_anchor=(1.05, 1), loc='upper left', fontsize=FONT_SIZES['annotation'], markerscale=2)
        ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(output_dir / 'aggregate_focused_umap_concentration.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    # ------------------------------------------------------------------------
    # 3. UMAP colored by AGGREGATE PROBABILITY (if available, per channel)
    # ------------------------------------------------------------------------
    if 'aggregate_probability' in df_all_channels.columns:
        fig, axes = plt.subplots(1, len(channels), figsize=(10*len(channels), 8))
        if len(channels) == 1:
            axes = [axes]
        
        for ax, channel in zip(axes, channels):
            df_channel = df_all_channels[df_all_channels['channel'] == channel]
            
            scatter = ax.scatter(df_channel['umap_1'],
                               df_channel['umap_2'],
                               c=df_channel['aggregate_probability'],
                               s=5, alpha=0.6,
                               cmap='RdYlBu_r', vmin=0, vmax=1)
            
            ax.set_xlabel('UMAP 1', fontsize=FONT_SIZES['label'], fontweight='bold')
            ax.set_ylabel('UMAP 2', fontsize=FONT_SIZES['label'], fontweight='bold')
            ax.set_title(f'{channel} Channel\nAggregate-Focused UMAP (by Probability)\n[Separate UMAP space per channel]', 
                        fontsize=FONT_SIZES['tick'], fontweight='bold')
            ax.grid(True, alpha=0.3)
            
            cbar = plt.colorbar(scatter, ax=ax)
            cbar.set_label('Aggregate Probability', fontsize=FONT_SIZES['tick'])
        
        plt.tight_layout()
        plt.savefig(output_dir / 'aggregate_focused_umap_probability.png', dpi=300, bbox_inches='tight')
        plt.close()
    
    # ------------------------------------------------------------------------
    # 4. CLUSTER CHARACTERIZATION (mean feature values per cluster per channel)
    # ------------------------------------------------------------------------
    print("\nCharacterizing clusters per channel...")
    cluster_stats = []
    
    for channel in channels:
        df_channel = df_all_channels[df_all_channels['channel'] == channel]
        clusters = sorted([c for c in df_channel['cluster'].unique() if c != -1])
        
        # Get features available for this channel
        channel_features = [f for f in available_features if f in df_channel.columns]
        
        for cluster_id in clusters:
            mask = df_channel['cluster'] == cluster_id
            cluster_data = df_channel.loc[mask, channel_features]
            
            stats_dict = {
                'channel': channel,
                'cluster': cluster_id,
                'n_tracks': mask.sum()
            }
            
            # Add mean values for each feature
            for feat in channel_features:
                stats_dict[f'mean_{feat}'] = cluster_data[feat].mean()
            
            # Add aggregate probability if available
            if 'aggregate_probability' in df_channel.columns:
                stats_dict['mean_aggregate_probability'] = df_channel.loc[mask, 'aggregate_probability'].mean()
            
            cluster_stats.append(stats_dict)
    
    df_cluster_stats = pd.DataFrame(cluster_stats)
    df_cluster_stats.to_csv(output_dir / 'aggregate_focused_cluster_characterization.csv', index=False)
    
    print(f"\nCluster Characterization:")
    print(df_cluster_stats[['channel', 'cluster', 'n_tracks', 'mean_D', 'mean_Trappedness', 
                            'mean_t0'] + (['mean_aggregate_probability'] if 'aggregate_probability' in df_clean.columns else [])].to_string(index=False))
    
    # ------------------------------------------------------------------------
    # 5. FEATURE IMPORTANCE (PCA loadings on aggregate features)
    # ------------------------------------------------------------------------
    print("\nComputing feature importance...")
    pca = PCA(n_components=2)
    pca.fit(X_scaled)
    
    loadings = pd.DataFrame(
        pca.components_.T,
        columns=['PC1', 'PC2'],
        index=available_features
    )
    loadings['abs_PC1'] = np.abs(loadings['PC1'])
    loadings['abs_PC2'] = np.abs(loadings['PC2'])
    loadings = loadings.sort_values('abs_PC1', ascending=False)
    
    loadings.to_csv(output_dir / 'aggregate_focused_feature_loadings.csv')
    
    print("\nTop 10 features by PC1 loading:")
    print(loadings[['PC1', 'PC2']].head(10).to_string())
    
    # Save processed data
    df_clean.to_csv(output_dir / 'aggregate_focused_umap_data.csv', index=False)
    
    print(f"\n{'='*80}")
    print(f"AGGREGATE-FOCUSED UMAP COMPLETE")
    print(f"{'='*80}")
    print(f"\nOutput directory: {output_dir}")
    print(f"Files saved:")
    print(f"  - aggregate_focused_umap_clusters.png (UMAP colored by cluster ID)")
    print(f"  - aggregate_focused_umap_concentration.png (UMAP colored by concentration)")
    if 'aggregate_probability' in df_clean.columns:
        print(f"  - aggregate_focused_umap_probability.png (UMAP colored by aggregate prob)")
    print(f"  - aggregate_focused_cluster_characterization.csv (mean feature values per cluster)")
    print(f"  - aggregate_focused_feature_loadings.csv (PCA feature importance)")
    
    print(f"\nCluster Characterization (per channel, separate UMAP spaces):")
    print(df_cluster_stats[['channel', 'cluster', 'n_tracks'] + 
                          ([f'mean_{f}' for f in available_features[:3]] if len(available_features) >= 3 else []) +
                          (['mean_aggregate_probability'] if 'aggregate_probability' in df_all_channels.columns else [])].to_string(index=False))
    
    # ------------------------------------------------------------------------
    # 5. PCA FEATURE IMPORTANCE (per channel)
    # ------------------------------------------------------------------------
    print("\nComputing feature importance (PCA) per channel...")
    
    for channel in channels:
        print(f"\n  Channel {channel}:")
        df_channel = df_all_channels[df_all_channels['channel'] == channel]
        
        # Get features for this channel
        channel_features = [f for f in available_features if f in df_channel.columns]
        
        if len(df_channel) < 2 or len(channel_features) == 0:
            print(f"    Insufficient data for PCA")
            continue
        
        # Prepare data
        X_channel = df_channel[channel_features].values
        X_channel_clean = X_channel[np.isfinite(X_channel).all(axis=1)]
        
        if len(X_channel_clean) < 2:
            print(f"    Insufficient finite data for PCA")
            continue
        
        scaler_pca = StandardScaler()
        X_channel_scaled = scaler_pca.fit_transform(X_channel_clean)
        
        pca = PCA(n_components=min(2, len(channel_features)))
        pca.fit(X_channel_scaled)
        
        loadings = pd.DataFrame(
            pca.components_.T,
            columns=[f'PC{i+1}' for i in range(pca.n_components_)],
            index=channel_features
        )
        loadings['abs_PC1'] = np.abs(loadings['PC1'])
        loadings_sorted = loadings.sort_values('abs_PC1', ascending=False)
        
        loadings_sorted.to_csv(output_dir / f'aggregate_focused_feature_loadings_{channel}.csv')
        
        print(f"    Top 5 features by PC1 loading:")
        print(loadings_sorted[['PC1']].head(5).to_string())
    
    # ------------------------------------------------------------------------
    # 6. PER-METRIC UMAP VISUALIZATIONS (optional)
    # ------------------------------------------------------------------------
    if generate_per_metric_plots:
        print("\n" + "="*80)
        print("GENERATING PER-METRIC UMAP PLOTS")
        print("="*80)
        print("Creating individual UMAP plots colored by each of the 15 aggregate features...")
        print("(Uses the same UMAP coordinates calculated above, just recolored by each metric)")
        
        # Get the 15 aggregate features
        aggregate_feature_names = [
            'D', 'avgSL', 'Alpha', 'perc_CD', 'perc_SD', 'perc_ND', 'perc_DM'
            'Trappedness', 'confinement_ratio', 'Efficiency', 'Volume',
            't0', 't1', 't2', 't3',
            'median_photon_count'
        ]
        
        # Filter to available features
        available_metrics = [f for f in aggregate_feature_names if f in df_all_channels.columns]
        
        per_metric_dir = output_dir / 'per_metric_umaps'
        per_metric_dir.mkdir(parents=True, exist_ok=True)
        
        for metric_idx, metric in enumerate(available_metrics, 1):
            print(f"  [{metric_idx}/{len(available_metrics)}] Creating UMAP for {metric}...")
            
            fig, axes = plt.subplots(1, len(channels), figsize=(10*len(channels), 8))
            if len(channels) == 1:
                axes = [axes]
            
            for ax, channel in zip(axes, channels):
                df_ch = df_all_channels[df_all_channels['channel'] == channel]
                
                if len(df_ch) == 0 or metric not in df_ch.columns:
                    ax.text(0.5, 0.5, 'No data', ha='center', va='center',
                           transform=ax.transAxes, fontsize=FONT_SIZES['annotation'])
                    ax.set_title(f'{channel} Channel', fontsize=FONT_SIZES['subtitle'], fontweight='bold')
                    continue
                
                # Get metric values
                metric_vals = df_ch[metric].values
                
                # Remove inf/nan for visualization
                finite_mask = np.isfinite(metric_vals)
                df_plot = df_ch[finite_mask].copy()
                metric_vals_clean = metric_vals[finite_mask]
                
                if len(df_plot) == 0:
                    ax.text(0.5, 0.5, 'No finite data', ha='center', va='center',
                           transform=ax.transAxes, fontsize=FONT_SIZES['annotation'])
                    ax.set_title(f'{channel} Channel', fontsize=FONT_SIZES['subtitle'], fontweight='bold')
                    continue
                
                # Create scatter plot (using pre-calculated UMAP coordinates)
                scatter = ax.scatter(df_plot['umap_1'], df_plot['umap_2'],
                                   c=metric_vals_clean,
                                   s=15, alpha=0.7,
                                   cmap='viridis',
                                   edgecolors='white', linewidths=0.2)
                
                ax.set_xlabel('UMAP 1', fontsize=FONT_SIZES['label'], fontweight='bold')
                ax.set_ylabel('UMAP 2', fontsize=FONT_SIZES['label'], fontweight='bold')
                ax.set_title(f'{channel} Channel\n{metric}', fontsize=FONT_SIZES['tick'], fontweight='bold')
                ax.grid(True, alpha=0.3)
                ax.set_facecolor('#f8f8f8')
                
                # Add colorbar
                cbar = plt.colorbar(scatter, ax=ax, fraction=0.046, pad=0.04)
                cbar.set_label(metric, fontsize=FONT_SIZES['tick'], fontweight='bold')
                cbar.ax.tick_params(labelsize=9)
            
            plt.tight_layout()
            plt.savefig(per_metric_dir / f'umap_by_{metric}.png', dpi=300, bbox_inches='tight')
            plt.close()
        
        print(f"\n  ✓ Saved {len(available_metrics)} per-metric UMAP plots to: {per_metric_dir}")
    
    # Save processed data
    df_all_channels.to_csv(output_dir / 'aggregate_focused_umap_data.csv', index=False)
    
    print(f"\n{'='*80}")
    print(f"AGGREGATE-FOCUSED UMAP COMPLETE (PER-CHANNEL ANALYSIS)")
    print(f"{'='*80}")
    print(f"\n✓ KEY POINT: Each channel (C0 and C1) has its OWN UMAP embedding space")
    print(f"  This allows each channel to reveal its distinct behavioral patterns")
    print(f"  without being constrained by the other channel's distribution.")
    print(f"\nOutput directory: {output_dir}")
    print(f"Files saved:")
    print(f"  - aggregate_focused_umap_clusters.png (UMAP colored by cluster ID, per channel)")
    print(f"  - aggregate_focused_umap_concentration.png (UMAP colored by concentration, per channel)")
    if 'aggregate_probability' in df_all_channels.columns:
        print(f"  - aggregate_focused_umap_probability.png (UMAP colored by aggregate prob, per channel)")
    print(f"  - aggregate_focused_cluster_characterization.csv (mean feature values per cluster per channel)")
    for channel in channels:
        print(f"  - aggregate_focused_feature_loadings_{channel}.csv (PCA feature importance for {channel})")
    print(f"  - aggregate_focused_umap_data.csv (all tracks with UMAP coordinates and clusters)")
    if generate_per_metric_plots:
        print(f"  - per_metric_umaps/ (15 UMAP plots, each colored by a different aggregate feature)")
    print(f"{'='*80}\n")
    
    return df_all_channels


if __name__ == '__main__':
    # ========================================================================
    # ANALYSIS TOGGLE FLAGS - Enable/Disable specific analyses
    # ========================================================================
    RUN_BASIC_UMAP = False                    # Basic track/cell/experiment level UMAPs
    RUN_BEHAVIOR_ANALYSIS = False             # Behavior percentage barplots
    RUN_DIFFUSION_HISTOGRAMS = False          # Diffusive type distribution histograms
    RUN_METRIC_DIFFERENCES = False            # Metric differences between experiments
    RUN_CONCENTRATION_TRENDS = False          # Concentration trend analysis
    RUN_AGGREGATE_SIGNATURES = True           # Aggregate signature analysis (C1 vs C0)
    RUN_AGGREGATE_PROBABILITY = True          # Track-level aggregate probability scoring
    RUN_AGGREGATE_FOCUSED_UMAP = True         # UMAP using only 15 aggregate features
    RUN_MANIFOLD_ANALYSIS = True              # NEW! Analyze stringy aggregate manifolds with different UMAP params
    GENERATE_PER_METRIC_UMAPS = True          # Generate individual per-metric UMAP plots
    
    print("\n" + "="*80)
    print("CETUXIMAB/EGF ANALYSIS - CONFIGURATION")
    print("="*80)
    print("Enabled Analyses:")
    if RUN_BASIC_UMAP:
        print("  ✓ Basic UMAP Analysis")
    if RUN_BEHAVIOR_ANALYSIS:
        print("  ✓ Behavior Percentage Analysis")
    if RUN_DIFFUSION_HISTOGRAMS:
        print("  ✓ Diffusive Type Histograms")
    if RUN_METRIC_DIFFERENCES:
        print("  ✓ Metric Differences Analysis")
    if RUN_CONCENTRATION_TRENDS:
        print("  ✓ Concentration Trend Analysis")
    if RUN_AGGREGATE_SIGNATURES:
        print("  ✓ Aggregate Signature Analysis")
    if RUN_AGGREGATE_PROBABILITY:
        print("  ✓ Aggregate Probability Scoring")
    if RUN_AGGREGATE_FOCUSED_UMAP:
        print("  ✓ Aggregate-Focused UMAP (15 features)")
        if GENERATE_PER_METRIC_UMAPS:
            print("    ✓ Per-Metric UMAP Plots")
    if RUN_MANIFOLD_ANALYSIS:
        print("  ✓ Manifold Structure Analysis (stringy aggregates)")
    print("="*80 + "\n")
    
    # Configure paths
    base_folder = r'Z:\9 - Receptor mobility perturbations\Paper\DeepSPT_Results\Cetuximab_EGF_Experiments'
    output_dir = r'C:\Users\20203080\OneDrive - TU Eindhoven\Documents\Uni\Thesis\Results\Cetuximab_EGF_UMAP_Analysis'
    
    # Auto-detect all cell lines
    base_path = Path(base_folder)
    cell_line_folders = sorted([d for d in base_path.glob('*') 
                               if d.is_dir() and not d.name.startswith('UMAP') and not d.name.startswith('.')])
    
    if not cell_line_folders:
        print("ERROR: No cell line folders found!")
        sys.exit(1)
    
    cell_lines = [d.name for d in cell_line_folders]
    
    print(f"\n{'='*80}")
    print(f"PROCESSING ALL CELL LINES")
    print(f"{'='*80}")
    print(f"Found {len(cell_lines)} cell line(s): {', '.join(cell_lines)}")
    print(f"{'='*80}\n")
    
    # Process each cell line
    for idx, cell_line in enumerate(cell_lines, 1):
        print(f"\n{'#'*80}")
        print(f"# CELL LINE {idx}/{len(cell_lines)}: {cell_line}")
        print(f"{'#'*80}\n")
        
        try:
            # Load data once for all analyses
            df_tracks, feature_cols, detected_cell_line = load_all_tracks_data(base_folder, cell_line=cell_line)
            
            # ================================================================
            # 1. BASIC UMAP ANALYSIS (Track/Cell/Experiment level)
            # ================================================================
            if RUN_BASIC_UMAP:
                print("\n" + "="*80)
                print("RUNNING: Basic UMAP Analysis")
                print("="*80)
                run_cetuximab_egf_analysis(base_folder, output_dir, cell_line=cell_line)
            else:
                print("\n[SKIPPED] Basic UMAP Analysis")
            
            # ================================================================
            # 2. BEHAVIOR PERCENTAGE ANALYSIS
            # ================================================================
            if RUN_BEHAVIOR_ANALYSIS:
                print("\n" + "="*80)
                print("RUNNING: Behavior Percentage Analysis")
                print("="*80)
                behavior_output_dir = Path(output_dir) / cell_line / 'track_level' / 'behavior_analysis'
                create_behavior_percentage_barplots(df_tracks, behavior_output_dir)
            else:
                print("\n[SKIPPED] Behavior Percentage Analysis")
            
            # ================================================================
            # 3. DIFFUSIVE TYPE HISTOGRAMS
            # ================================================================
            if RUN_DIFFUSION_HISTOGRAMS:
                print("\n" + "="*80)
                print("RUNNING: Diffusive Type Distribution Analysis")
                print("="*80)
                diffusion_output_dir = Path(output_dir) / cell_line / 'track_level' / 'diffusion_analysis'
                create_diffusive_type_histograms(df_tracks, diffusion_output_dir)
            else:
                print("\n[SKIPPED] Diffusive Type Distribution Analysis")
            
            # ================================================================
            # 4. METRIC DIFFERENCES ANALYSIS
            # ================================================================
            if RUN_METRIC_DIFFERENCES:
                print("\n" + "="*80)
                print("RUNNING: Metric Differences Analysis")
                print("="*80)
                metric_analysis_dir = Path(output_dir) / cell_line / 'track_level' / 'metric_analysis'
                analyze_metric_differences(df_tracks, feature_cols, metric_analysis_dir)
            else:
                print("\n[SKIPPED] Metric Differences Analysis")
            
            # ================================================================
            # 5. CONCENTRATION TRENDS ANALYSIS
            # ================================================================
            if RUN_CONCENTRATION_TRENDS:
                print("\n" + "="*80)
                print("RUNNING: Concentration Trend Analysis")
                print("="*80)
                trends_analysis_dir = Path(output_dir) / cell_line / 'track_level' / 'concentration_trends'
                analyze_concentration_trends(df_tracks, feature_cols, trends_analysis_dir)
            else:
                print("\n[SKIPPED] Concentration Trend Analysis")
            
            # ================================================================
            # 6. AGGREGATE SIGNATURE ANALYSIS (Main Analysis)
            # ================================================================
            if RUN_AGGREGATE_SIGNATURES:
                print("\n" + "="*80)
                print("RUNNING: Aggregate Signature Analysis")
                print("="*80)
                aggregate_analysis_dir = Path(output_dir) / cell_line / 'track_level' / 'aggregate_analysis'
                analyze_aggregate_signatures(df_tracks, feature_cols, aggregate_analysis_dir)
            else:
                print("\n[SKIPPED] Aggregate Signature Analysis")
            
            # ================================================================
            # 7. AGGREGATE PROBABILITY SCORING
            # ================================================================
            if RUN_AGGREGATE_PROBABILITY:
                print("\n" + "="*80)
                print("RUNNING: Track-Level Aggregate Probability Analysis")
                print("="*80)
                aggregate_analysis_dir = Path(output_dir) / cell_line / 'track_level' / 'aggregate_analysis'
                df_tracks_with_prob = calculate_track_aggregate_probability(df_tracks, feature_cols, aggregate_analysis_dir)
            else:
                print("\n[SKIPPED] Track-Level Aggregate Probability Analysis")
                df_tracks_with_prob = df_tracks.copy()
            
            # ================================================================
            # 8. AGGREGATE-FOCUSED UMAP (15 features only)
            # ================================================================
            if RUN_AGGREGATE_FOCUSED_UMAP:
                print("\n" + "="*80)
                print("RUNNING: Aggregate-Focused UMAP Analysis (15 features only)")
                print("="*80)
                aggregate_focused_umap_dir = Path(output_dir) / cell_line / 'track_level' / 'aggregate_focused_umap'
                df_aggregate_umap = perform_aggregate_focused_umap(
                    df_tracks_with_prob, 
                    aggregate_focused_umap_dir,
                    generate_per_metric_plots=GENERATE_PER_METRIC_UMAPS
                )
            else:
                print("\n[SKIPPED] Aggregate-Focused UMAP Analysis")
                df_aggregate_umap = df_tracks_with_prob.copy()
            
            # ================================================================
            # 9. MANIFOLD STRUCTURE ANALYSIS (NEW! - Stringy aggregates)
            # ================================================================
            if RUN_MANIFOLD_ANALYSIS:
                print("\n" + "="*80)
                print("RUNNING: Manifold Structure Analysis (Stringy Aggregates)")
                print("="*80)
                manifold_analysis_dir = Path(output_dir) / cell_line / 'track_level' / 'manifold_analysis'
                
                # Test different UMAP hyperparameters to reveal manifold structures
                umap_configs = [
                    {'n_neighbors': 5, 'min_dist': 0.01, 'spread': 0.5, 'name': 'tight_clusters'},
                    {'n_neighbors': 5, 'min_dist': 0.01, 'spread': 1.0, 'name': 'default'},
                    {'n_neighbors': 5, 'min_dist': 0.01, 'spread': 2.0, 'name': 'reveal_manifolds'},
                    {'n_neighbors': 15, 'min_dist': 0.1, 'spread': 1.5, 'name': 'global_structure'},
                ]
                
                analyze_aggregate_manifold_structure(
                    df_aggregate_umap,
                    manifold_analysis_dir,
                    umap_params_list=umap_configs
                )
            else:
                print("\n[SKIPPED] Manifold Structure Analysis")
            
            # ================================================================
            # ================================================================
            # 10. ENHANCED UMAP VISUALIZATIONS (if aggregate-focused UMAP was run)
            # ================================================================
            if RUN_AGGREGATE_FOCUSED_UMAP and 'umap_1' in df_aggregate_umap.columns and 'umap_2' in df_aggregate_umap.columns:
                print("\n\nCreating enhanced UMAP visualizations...")
                umap_viz_dir = Path(output_dir) / cell_line / 'track_level' / 'umap_visualizations'
                umap_viz_dir.mkdir(parents=True, exist_ok=True)
                
                # Create comprehensive UMAP plot (clusters + aggregate probability)
                channels = sorted(df_aggregate_umap['channel'].unique())
                fig, axes = plt.subplots(2, len(channels), figsize=(10*len(channels), 16))
                if len(channels) == 1:
                    axes = axes.reshape(-1, 1)
                
                for col_idx, channel in enumerate(channels):
                    df_channel = df_aggregate_umap[df_aggregate_umap['channel'] == channel]
                    
                    # Top row: Colored by cluster
                    ax = axes[0, col_idx]
                    noise_mask = df_channel['cluster'] == -1
                    
                    # Plot noise
                    if noise_mask.any():
                        ax.scatter(df_channel.loc[noise_mask, 'umap_1'], 
                                  df_channel.loc[noise_mask, 'umap_2'],
                                  c='lightgray', s=10, alpha=0.3, label='Noise', edgecolors='none')
                    
                    # Plot clusters
                    clusters = sorted([c for c in df_channel['cluster'].unique() if c != -1])
                    cmap_tab20 = plt.cm.tab20
                    for cluster_id in clusters:
                        mask = df_channel['cluster'] == cluster_id
                        n_points = mask.sum()
                        
                        # Calculate mean aggregate probability for this cluster
                        if 'aggregate_probability' in df_channel.columns:
                            mean_prob = df_channel.loc[mask, 'aggregate_probability'].mean()
                            label = f'C{cluster_id} (n={n_points:,}, p̄={mean_prob:.3f})'
                        else:
                            label = f'C{cluster_id} (n={n_points:,})'
                        
                        ax.scatter(df_channel.loc[mask, 'umap_1'],
                                  df_channel.loc[mask, 'umap_2'],
                                  c=[cmap_tab20(cluster_id % 20)], s=15, alpha=0.7,
                                  label=label, edgecolors='white', linewidths=0.3)
                    
                    ax.set_xlabel('UMAP 1', fontsize=FONT_SIZES['tick'], fontweight='bold')
                    ax.set_ylabel('UMAP 2', fontsize=FONT_SIZES['tick'], fontweight='bold')
                    ax.set_title(f'{channel} Channel\nClusters (with mean aggregate probability)', 
                                fontsize=FONT_SIZES['subtitle'], fontweight='bold')
                    ax.legend(bbox_to_anchor=(1.05, 1), loc='upper left', fontsize=FONT_SIZES['annotation'], markerscale=1.5)
                    ax.grid(True, alpha=0.3)
                    ax.set_facecolor('#f8f8f8')
                    
                    # Bottom row: Colored by aggregate probability (continuous)
                    ax = axes[1, col_idx]
                    if 'aggregate_probability' in df_channel.columns:
                        scatter = ax.scatter(df_channel['umap_1'],
                                           df_channel['umap_2'],
                                           c=df_channel['aggregate_probability'],
                                           s=15, alpha=0.7,
                                           cmap='RdYlBu_r', vmin=0, vmax=1,
                                           edgecolors='white', linewidths=0.2)
                        
                        ax.set_xlabel('UMAP 1', fontsize=FONT_SIZES['tick'], fontweight='bold')
                        ax.set_ylabel('UMAP 2', fontsize=FONT_SIZES['tick'], fontweight='bold')
                        ax.set_title(f'{channel} Channel\nAggregate Probability (Continuous)', 
                                    fontsize=FONT_SIZES['subtitle'], fontweight='bold')
                        ax.grid(True, alpha=0.3)
                        ax.set_facecolor('#f8f8f8')
                        
                        # Add colorbar
                        cbar = plt.colorbar(scatter, ax=ax, fraction=0.046, pad=0.04)
                        cbar.set_label('Aggregate Probability', fontsize=FONT_SIZES['label'], fontweight='bold')
                        cbar.ax.tick_params(labelsize=10)
                        
                        # Add threshold lines
                        ax.text(0.02, 0.98, 'High-probability aggregates:\np > 0.75 (potential)\np > 0.90 (likely)',
                               transform=ax.transAxes, fontsize=FONT_SIZES['tick'],
                               verticalalignment='top',
                               bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
                
                plt.tight_layout()
                plt.savefig(umap_viz_dir / 'aggregate_focused_umap_comprehensive.png', dpi=300, bbox_inches='tight')
                print(f"  Saved: aggregate_focused_umap_comprehensive.png")
                plt.close()
                
                # Create separate plot for each concentration (faceted by channel)
                print("  Creating concentration-specific UMAP plots...")
                df_aggregate_umap['concentration'] = df_aggregate_umap['experiment_condition'].apply(
                    lambda x: extract_concentration_from_condition(x)[0]
                )
                concentrations = sorted(df_aggregate_umap['concentration'].unique())
                
                for conc in concentrations:
                    df_conc = df_aggregate_umap[df_aggregate_umap['concentration'] == conc]
                    
                    fig, axes = plt.subplots(1, len(channels), figsize=(10*len(channels), 8))
                    if len(channels) == 1:
                        axes = [axes]
                    
                    for ax, channel in zip(axes, channels):
                        df_ch = df_conc[df_conc['channel'] == channel]
                        
                        if len(df_ch) == 0:
                            ax.text(0.5, 0.5, 'No data', ha='center', va='center', 
                                   transform=ax.transAxes, fontsize=FONT_SIZES['annotation'])
                            ax.set_title(f'{channel} Channel\nConcentration: {conc:.4g} nM', 
                                        fontsize=FONT_SIZES['subtitle'], fontweight='bold')
                            continue
                        
                        if 'aggregate_probability' in df_ch.columns:
                            scatter = ax.scatter(df_ch['umap_1'], df_ch['umap_2'],
                                               c=df_ch['aggregate_probability'],
                                               s=20, alpha=0.7,
                                               cmap='RdYlBu_r', vmin=0, vmax=1,
                                               edgecolors='white', linewidths=0.3)
                            
                            cbar = plt.colorbar(scatter, ax=ax)
                            cbar.set_label('Aggregate Probability', fontsize=FONT_SIZES['tick'])
                        else:
                            ax.scatter(df_ch['umap_1'], df_ch['umap_2'],
                                      s=20, alpha=0.7, c='steelblue',
                                      edgecolors='white', linewidths=0.3)
                        
                        ax.set_xlabel('UMAP 1', fontsize=FONT_SIZES['label'], fontweight='bold')
                        ax.set_ylabel('UMAP 2', fontsize=FONT_SIZES['label'], fontweight='bold')
                        ax.set_title(f'{channel} Channel\nConcentration: {conc:.4g} nM (n={len(df_ch):,})', 
                                    fontsize=FONT_SIZES['tick'], fontweight='bold')
                        ax.grid(True, alpha=0.3)
                        ax.set_facecolor('#f8f8f8')
                    
                    plt.tight_layout()
                    conc_label = '0' if conc == 0 else f'{conc:.4g}'
                    plt.savefig(umap_viz_dir / f'umap_concentration_{conc_label}nM.png', dpi=300, bbox_inches='tight')
                    plt.close()
                
                print(f"  Saved {len(concentrations)} concentration-specific UMAP plots")
                print(f"  All plots saved to: {umap_viz_dir}")
          
            print(f"\n✓ Successfully completed analysis for {cell_line}")
            
        except Exception as e:
            print(f"\n✗ ERROR processing {cell_line}: {e}")
            import traceback
            traceback.print_exc()
            continue
    
    print(f"\n{'='*80}")
    print(f"ALL CELL LINES PROCESSED")
    print(f"{'='*80}")
    print(f"\nOutput directory: {output_dir}")
    print(f"Check the following subdirectories for results:")
    for cell_line in cell_lines:
        print(f"  - {cell_line}/")
        print(f"      └── track_level/")
        print(f"          ├── behavior_analysis/")
        print(f"          ├── diffusion_analysis/")
        print(f"          ├── metric_analysis/ (per channel: channel_C0/, channel_C1/)")
        print(f"          ├── concentration_trends/ (per channel)")
        print(f"          ├── aggregate_analysis/")
        print(f"          │   ├── aggregate_signature_metrics_ranked.csv")
        print(f"          │   ├── tracks_with_aggregate_probabilities.csv  ← Individual track scores!")
        print(f"          │   ├── likely_aggregate_tracks_only.csv  ← High-probability aggregates")
        print(f"          │   └── aggregate_prevalence_vs_concentration.png")
        print(f"          ├── aggregate_focused_umap/  ← UMAP with 15 aggregate features only")
        print(f"          │   ├── aggregate_focused_umap_clusters.png")
        print(f"          │   ├── aggregate_focused_umap_concentration.png")
        print(f"          │   ├── aggregate_focused_umap_probability.png")
        print(f"          │   ├── aggregate_focused_cluster_characterization.csv")
        print(f"          │   └── aggregate_focused_umap_data.csv")
        print(f"          ├── umap_visualizations/  ← NEW! Enhanced combined plots")
        print(f"          │   ├── aggregate_focused_umap_comprehensive.png  ← Main plot (clusters + prob)")
        print(f"          │   └── umap_concentration_*nM.png  ← One plot per concentration")
        print(f"          └── clustering_analysis/ (per channel: channel_C0/, channel_C1/)")
    print(f"{'='*80}\n")
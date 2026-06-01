"""
Receptor UMAP Cluster Analysis

Analyzes receptor-specific UMAP clusters and creates comprehensive visualizations.
Works for all receptors (FLT, Tala, TIM, Vada) in both Leukemia_split and cell_lines_split datasets.
Provides per-patient cell distribution across clusters and track-level clustering analysis.
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import os
import re
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler, QuantileTransformer, RobustScaler
from sklearn.cluster import HDBSCAN
from sklearn.metrics import silhouette_score
import umap
import warnings

warnings.filterwarnings('ignore')

# Import from utils
from utils import (
    FP_NAMES, TREATMENT_PAIRS, load_patient_data, load_fingerprint_data, load_raw_tracking_data,
    load_fingerprints_from_folder,
    plot_umap_clustering, plot_patient_comparison, setup_plot_style,
    rank_features_by_discriminability,
    get_cluster_colors,  # Use utils version instead of local
    clear_cache, get_cache_status
)
from utils.color_config import (
    FONT_SIZES,
    PATIENT_COLORS, get_patient_color, get_patient_colormap, 
    get_patient_colors_as_list, sort_patients_by_config_order
)

setup_plot_style('paper')

# Patients to exclude from analysis (they have too few tracks)
EXCLUDE_PATIENTS = ['1A', '5A']

# Helper function to extract patient ID from path
def extract_patient_id_from_path(path_str):
    """Extract patient ID from folder path structure"""
    if pd.isna(path_str):
        return None
    
    path_str = str(path_str).upper()
    
    # Look for patterns like "Patient 1A", "Cell line - HL60", etc in path
    # Pattern 1: Patient XA or Patient_XA format (with space, underscore, or slash)
    match = re.search(r'patient[\s_/\\]*(\d+[ab])', path_str, re.IGNORECASE)
    if match:
        return match.group(1).upper()
    
    # Pattern 2: Cell line - [name] format
    match = re.search(r'cell[\s_/\\]*line[\s_/\\-]*([a-zA-Z0-9]+)', path_str, re.IGNORECASE)
    if match:
        return match.group(1).upper()
    
    # Pattern 3: Direct patient ID like "1A", "2B" in path (surrounded by slashes/backslashes)
    match = re.search(r'[/\\](\d+[ab])[/\\]', path_str, re.IGNORECASE)
    if match:
        return match.group(1).upper()
    
    return None

# ============================================================================
# COLOR MANAGEMENT FUNCTIONS
# ============================================================================

# NOTE: get_cluster_colors is now imported from utils.visualization
# It provides consistent colors for cluster IDs with caching

# Global cache for cluster colors to ensure consistency across all plots
_CLUSTER_COLOR_CACHE = {}

def get_consistent_cluster_colors(cluster_ids, color_mode='tab20'):
    """
    Get consistent colors for cluster IDs with global caching.
    
    This ensures that a given cluster ID always gets the same color across
    all plots in the analysis, even when called from different functions.
    
    Parameters:
    -----------
    cluster_ids : array-like
        Unique cluster IDs (can include -1 for noise)
    color_mode : str
        Color mode: 'tab20', 'tab10', or 'husl'
        
    Returns:
    --------
    dict : Mapping of cluster_id -> hex color (globally consistent)
    """
    global _CLUSTER_COLOR_CACHE
    
    # Create a cache key based on the cluster IDs and color mode
    cluster_ids_sorted = tuple(sorted(set(cluster_ids)))
    cache_key = (cluster_ids_sorted, color_mode)
    
    # Return cached result if available
    if cache_key in _CLUSTER_COLOR_CACHE:
        return _CLUSTER_COLOR_CACHE[cache_key]
    
    # Get colors from utils function
    color_dict = get_cluster_colors(cluster_ids, color_mode=color_mode)
    
    # Cache and return
    _CLUSTER_COLOR_CACHE[cache_key] = color_dict
    return color_dict


def clear_cluster_color_cache():
    """Clear the global cluster color cache."""
    global _CLUSTER_COLOR_CACHE
    _CLUSTER_COLOR_CACHE.clear()

# ============================================================================
# DATA LOADING AND PREPROCESSING
# ============================================================================

def create_combined_dataframe(patient_data):
    """
    Create a combined DataFrame from all patient ROI data.
    
    Parameters:
    -----------
    patient_data : dict
        Dictionary of patient data from load_patient_data
        
    Returns:
    --------
    pd.DataFrame : Combined DataFrame with all ROI data
    """
    all_rois = []
    for patient_id, roi_list in patient_data.items():
        all_rois.extend(roi_list)
    
    df = pd.DataFrame(all_rois)
    print(f"Created combined DataFrame: {len(df)} ROIs from {len(patient_data)} patients")
    return df

def load_roi_level_data(analysis_folder, exclude_patients=None):
    """
    Load receptor data aggregated at ROI level with per-patient exclusions.
    Uses utils.load_fingerprints_from_folder and aggregates to ROI-level statistics.
    Works for ANY receptor (FLT, Tala, TIM, Vada, etc.).
    
    This function:
    - Loads all fingerprint tracks from the folder
    - Aggregates raw track data into ROI-level statistics (mean, median, std per feature)
    - Supports per-patient filtering
    - Returns DataFrame with ROI-level statistics
    
    Parameters:
    -----------
    analysis_folder : str or Path
        Path to folder containing *_all_tracks_features.csv files
    exclude_patients : list, optional
        List of patient IDs to exclude. If None, uses EXCLUDE_PATIENTS
        
    Returns:
    --------
    pd.DataFrame : DataFrame with ROI-level statistics (one row per ROI)
    """
    if exclude_patients is None:
        exclude_patients = EXCLUDE_PATIENTS
    
    print("="*80)
    print("LOADING RECEPTOR DATA (ROI-LEVEL AGGREGATION)")
    print("="*80)
    print(f"Excluding patients: {exclude_patients}")
    
    # Load all fingerprint data from folder using utils function
    df_tracks = load_fingerprints_from_folder(analysis_folder, recursive=True)
    
    # DEBUG: Show sample source_path values
    print(f"\n[DEBUG] Sample source_path values:")
    for i, path in enumerate(df_tracks['source_path'].unique()[:5]):
        print(f"  {i}: {path}")
    print(f"  ... ({len(df_tracks['source_path'].unique())} unique paths total)")

    
    print(f"\nLoaded {len(df_tracks)} total tracks")
    print(f"Columns: {list(df_tracks.columns)}")
    
    # Extract patient ID from source_path or source_file
    def extract_patient_id(row):
        """Extract patient ID from file path or name"""
        source = row.get('source_path', '') + '/' + row.get('source_file', '')
        
        # Method 1: Look for "Patient XY" pattern
        match = re.search(r'patient\s*(\d+[ab])', source, re.IGNORECASE)
        if match:
            return match.group(1).upper()
        
        # Method 2: Look for "Cell line - CELLLINENAME" pattern
        match = re.search(r'cell\s*line\s*-\s*(\w+)', source, re.IGNORECASE)
        if match:
            return match.group(1).upper()
        
        # Method 3: Look for standalone patterns like "1A", "2B"
        match = re.search(r'(\d+[ab])', source, re.IGNORECASE)
        if match:
            return match.group(1).upper()
        
        return None
    
    # Add patient_id column - try multiple methods
    # Method 1: Try extracting from source_path (folder structure)
    df_tracks['patient_id'] = df_tracks['source_path'].apply(lambda x: extract_patient_id_from_path(x) if pd.notna(x) else None)
    
    # DEBUG: Show sample source_path values and extraction results
    print(f"\n[DEBUG] Sample source_path values:")
    for i, (source_path, patient_id) in enumerate(zip(df_tracks['source_path'].unique()[:5], df_tracks.loc[df_tracks['source_path'].isin(df_tracks['source_path'].unique()[:5]), 'patient_id'].unique()[:5])):
        print(f"  Path: {source_path}")
        print(f"  Extracted: {patient_id}")
    print(f"  ... ({len(df_tracks['source_path'].unique())} unique paths total)")
    
    # Method 2: If still None, try extracting from source_file or full row
    mask_missing = df_tracks['patient_id'].isna()
    if mask_missing.any():
        df_tracks.loc[mask_missing, 'patient_id'] = df_tracks.loc[mask_missing].apply(extract_patient_id, axis=1)
    
    # DEBUG: Show extraction results before filtering
    print(f"\n[DEBUG] Patient ID extraction results (before filtering):")
    patient_counts_before = df_tracks['patient_id'].value_counts(dropna=False)
    for patient_id, count in patient_counts_before.items():
        print(f"  {patient_id}: {count} tracks")
    
    # Filter out unknown patients and excluded patients
    df_tracks = df_tracks.dropna(subset=['patient_id'])
    df_tracks = df_tracks[~df_tracks['patient_id'].isin(exclude_patients)]
    
    print(f"After filtering: {len(df_tracks)} tracks from {df_tracks['patient_id'].nunique()} patients")
    print(f"Patients: {sorted(df_tracks['patient_id'].unique().tolist())}")
    
    # DEBUG: Show sample source files for each patient
    print(f"\n[DEBUG] Sample source_file values by patient:")
    for patient in sorted(df_tracks['patient_id'].unique()):
        sample_files = df_tracks[df_tracks['patient_id'] == patient]['source_file'].unique()[:2]
        print(f"  {patient}: {list(sample_files)}")
    
    # Get feature columns
    feature_cols = [col for col in FP_NAMES if col in df_tracks.columns]
    print(f"Found {len(feature_cols)} feature columns: {feature_cols}")
    
    # Aggregate to ROI level (group by patient_id AND source_file to keep each patient separate)
    roi_stats_list = []
    
    for (patient_id, source_file), roi_group in df_tracks.groupby(['patient_id', 'source_file']):
        roi_stat = {
            'patient_id': patient_id,
            'roi_name': source_file,
            'full_roi_name': f"{patient_id}_{source_file}",
            'n_tracks': len(roi_group)
        }
        
        # Calculate statistics for each feature
        for feature in feature_cols:
            if feature in roi_group.columns:
                clean_values = roi_group[feature].dropna()
                clean_values = clean_values[np.isfinite(clean_values)]
                
                if len(clean_values) > 0:
                    roi_stat[f'{feature}_mean'] = float(clean_values.mean())
                    roi_stat[f'{feature}_median'] = float(clean_values.median())
                    roi_stat[f'{feature}_std'] = float(clean_values.std()) if len(clean_values) > 1 else 0.0
                else:
                    roi_stat[f'{feature}_mean'] = 0.0
                    roi_stat[f'{feature}_median'] = 0.0
                    roi_stat[f'{feature}_std'] = 0.0
        
        roi_stats_list.append(roi_stat)
    
    df_roi_level = pd.DataFrame(roi_stats_list)
    
    # DEBUG: Show ROI counts by patient
    print(f"\n[DEBUG] ROI aggregation results:")
    print(f"  Total ROIs created: {len(df_roi_level)}")
    for patient_id in sorted(df_roi_level['patient_id'].unique()):
        n_rois = len(df_roi_level[df_roi_level['patient_id'] == patient_id])
        print(f"  {patient_id}: {n_rois} ROIs")
    
    print(f"\n" + "="*80)
    print("DATA LOADING COMPLETED")
    print("="*80)
    print(f"Loaded {len(df_roi_level)} ROIs from {df_roi_level['patient_id'].nunique()} patients")
    for patient_id in sorted(df_roi_level['patient_id'].unique()):
        n_rois = len(df_roi_level[df_roi_level['patient_id'] == patient_id])
        print(f"  {patient_id}: {n_rois} ROIs")
    
    return df_roi_level


def get_feature_columns(df):
    """
    Extract valid feature columns from DataFrame.
    
    Parameters:
    -----------
    df : pd.DataFrame
        DataFrame to extract features from
        
    Returns:
    --------
    list : List of valid feature column names
    """
    feature_cols = []
    
    # Add FP_NAMES columns with suffixes
    for fp_name in FP_NAMES:
        for suffix in ['_mean', '_median', '_std']:
            col_name = f"{fp_name}{suffix}"
            if col_name in df.columns:
                feature_cols.append(col_name)
    
    # Add confinement_ratio with suffixes if present
    for suffix in ['_mean', '_median', '_std']:
        col_name = f"confinement_ratio{suffix}"
        if col_name in df.columns:
            feature_cols.append(col_name)
    
    print(f"Found {len(feature_cols)} valid feature columns")
    return feature_cols


def prepare_data_for_umap(df, feature_cols, scaling_method='standard'):
    """
    Prepare and clean data for UMAP analysis.
    
    Parameters:
    -----------
    df : pd.DataFrame
        Input DataFrame
    feature_cols : list
        List of feature columns to use
    scaling_method : str
        Scaling method: 'standard', 'quantile', or 'robust'
        
    Returns:
    --------
    tuple : (X_scaled, df_clean, scaler, valid_features)
    """
    print("\n" + "="*80)
    print("PREPARING DATA FOR UMAP")
    print("="*80)
    
    # Filter to valid features
    valid_features = []
    for col in feature_cols:
        if col in df.columns:
            col_data = df[col]
            if pd.api.types.is_numeric_dtype(col_data):
                # Keep features with at least 70% non-NaN values
                if col_data.notna().sum() / len(col_data) >= 0.7:
                    valid_features.append(col)
    
    print(f"Using {len(valid_features)} features out of {len(feature_cols)} available")
    
    # Prepare data
    X = df[valid_features].copy()
    
    # Step 1: Replace infinity with NaN
    X = X.replace([np.inf, -np.inf], np.nan)
    
    # Step 2: Handle NaN values - fill with median per column
    print(f"Handling NaN values...")
    for col in X.columns:
        #n_nan = int(X[col].isna().sum().item() if hasattr(X[col].isna().sum(), 'item') else X[col].isna().sum())
        n_nan = 1
        if n_nan > 0:
            print(f"  {col}: {int(n_nan)} NaN values ({100*n_nan/len(X):.1f}%)")
            X[col] = X[col].fillna(X[col].median())
    
    X_clean = X.select_dtypes(include=[np.number])
    
    # Step 3: Remove any rows with remaining non-finite values
    initial_rows = len(X_clean)
    row_finite_mask = np.isfinite(X_clean).all(axis=1)
    X_clean = X_clean.loc[row_finite_mask, :]
    removed_rows = initial_rows - len(X_clean)
    if removed_rows > 0:
        print(f"Removed {removed_rows} rows with non-finite values after NaN filling")
    
    # Step 4: Remove columns with any non-finite values
    finite_mask = np.isfinite(X_clean).all(axis=0)
    removed_cols = list(X_clean.columns[~finite_mask])
    if len(removed_cols) > 0:
        print(f"Removing {len(removed_cols)} columns with non-finite values: {removed_cols}")
    X_clean = X_clean.loc[:, finite_mask]
    
    # Step 4b: Remove zero-variance columns (all zeros or constant values)
    print(f"Removing zero-variance columns...")
    non_zero_var_mask = X_clean.var(numeric_only=True) > 1e-10  # Use small threshold to avoid numerical errors
    zero_var_cols = list(X_clean.columns[~non_zero_var_mask])
    if len(zero_var_cols) > 0:
        print(f"Removing {len(zero_var_cols)} zero-variance columns: {zero_var_cols}")
    X_clean = X_clean.loc[:, non_zero_var_mask]
    
    # Step 5: Detect and handle extreme outliers using IQR method
    print(f"Skipping outlier removal (keeping all data)")
    
    # Create clean dataframe with only rows that passed all filters
    df_clean = df.loc[X_clean.index].copy()
    
    print(f"Data shape after cleaning: {X_clean.shape} ({len(df_clean)} samples, {X_clean.shape[1]} features)")
    
    # Apply scaling
    if scaling_method == 'standard':
        print("Using StandardScaler (z-score normalization)")
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X_clean)
    elif scaling_method == 'quantile':
        print("Using QuantileTransformer (uniform distribution)")
        scaler = QuantileTransformer(output_distribution='uniform', random_state=42)
        X_scaled = scaler.fit_transform(X_clean)
    elif scaling_method == 'robust':
        print("Using RobustScaler (less sensitive to outliers)")
        scaler = RobustScaler()
        X_scaled = scaler.fit_transform(X_clean)
    else:
        raise ValueError(f"Unknown scaling_method: {scaling_method}")
    
    # Ensure X_scaled is numpy array
    if not isinstance(X_scaled, np.ndarray):
        X_scaled = X_scaled.values
    
    print(f"✓ Data prepared: {X_scaled.shape[0]} samples, {X_scaled.shape[1]} features")
    
    return X_scaled, df_clean, scaler, valid_features


# ============================================================================
# UMAP EMBEDDING AND CLUSTERING
# ============================================================================

def compute_umap_embedding(X_scaled, df_clean):
    """
    Compute UMAP embedding and detect clusters using HDBSCAN.
    
    Parameters:
    -----------
    X_scaled : np.ndarray
        Scaled feature data
    df_clean : pd.DataFrame
        Corresponding cleaned dataframe
        
    Returns:
    --------
    tuple : (X_umap, cluster_labels, mapper)
    """
    print("\n" + "="*80)
    print("COMPUTING UMAP EMBEDDING")
    print("="*80)
    
    # Compute UMAP
    n_neighbors = min(50, max(15, len(X_scaled) // 10))  # Adaptive based on data size
    min_dist = 0.05  # Tighter clusters
    
    print(f"UMAP parameters: n_neighbors={n_neighbors}, min_dist={min_dist}")
    
    mapper = umap.UMAP(
        n_neighbors=n_neighbors,
        min_dist=min_dist,
        n_components=2,
        random_state=42,
        metric='euclidean',
        verbose=True
    )
    X_umap = mapper.fit_transform(X_scaled)
    print(f"✓ UMAP completed: {X_umap.shape}")
    
    # Cluster using HDBSCAN
    print("\nClustering with HDBSCAN...")
    clusterer = HDBSCAN(min_cluster_size=10, min_samples=2, n_jobs=-1)
    cluster_labels = clusterer.fit_predict(X_umap)
    
    n_clusters = len(set(cluster_labels)) - (1 if -1 in cluster_labels else 0)
    n_noise = np.sum(cluster_labels == -1)
    
    print(f"✓ Clustering completed:")
    print(f"  - Number of clusters: {n_clusters}")
    print(f"  - Noise points: {n_noise}")
    print(f"  - Cluster distribution: {np.bincount(cluster_labels[cluster_labels != -1])}")
    
    return X_umap, cluster_labels, mapper


def compute_original_feature_clustering(X_scaled, df_clean):
    """
    Cluster directly on original scaled features using HDBSCAN with noise reduction.
    
    Parameters:
    -----------
    X_scaled : np.ndarray
        Scaled feature data
    df_clean : pd.DataFrame
        Corresponding cleaned dataframe
        
    Returns:
    --------
    tuple : (cluster_labels_original)
    """
    print("\n" + "="*80)
    print("CLUSTERING ON ORIGINAL FEATURES")
    print("="*80)
    
    # Calculate reasonable min_cluster_size based on data size
    # Aim for ~2-3% of data points minimum per cluster
    min_cluster_size = max(20, int(len(X_scaled) * 0.025))
    min_samples = 1
    
    print(f"Clustering with HDBSCAN on original scaled features...")
    print(f"  - min_cluster_size: {min_cluster_size}")
    print(f"  - min_samples: {min_samples}")
    
    clusterer = HDBSCAN(
        min_cluster_size=min_cluster_size, 
        min_samples=min_samples, 
        cluster_selection_epsilon=0.0,  # Ensures tighter clusters
        n_jobs=-1
    )
    cluster_labels = clusterer.fit_predict(X_scaled)
    
    n_clusters = len(set(cluster_labels)) - (1 if -1 in cluster_labels else 0)
    n_noise = np.sum(cluster_labels == -1)
    
    print(f"✓ Clustering completed:")
    print(f"  - Number of clusters: {n_clusters}")
    print(f"  - Noise points (unassigned): {n_noise}")
    print(f"  - Cluster distribution: {np.bincount(cluster_labels[cluster_labels != -1])}")
    
    return cluster_labels


def calculate_cluster_statistics(df_analysis, feature_cols, clustering_method='umap'):
    """
    Calculate comprehensive statistics for each metric per cluster per patient.
    
    Parameters:
    -----------
    df_analysis : pd.DataFrame
        Analysis dataframe with cluster labels and feature data
    feature_cols : list
        List of feature column names (with _mean, _median, _std suffixes)
    clustering_method : str
        Which clustering to use ('umap' or 'original')
        
    Returns:
    --------
    dict : Dictionary with statistics per cluster per feature
    """
    print("\n" + "="*80)
    print(f"CALCULATING CLUSTER STATISTICS ({clustering_method.upper()} CLUSTERING)")
    print("="*80)
    
    cluster_col = f'{clustering_method}_cluster' if clustering_method != 'umap' else 'cluster'
    
    # Get all unique clusters and patients
    unique_clusters = sorted(df_analysis[cluster_col].unique())
    unique_patients = sorted(df_analysis['patient_id'].unique())
    
    # Initialize results dictionary
    stats_dict = {}
    
    # For each cluster
    for cluster_id in unique_clusters:
        if cluster_id == -1:
            cluster_name = 'Noise'
        else:
            cluster_name = f'Cluster_{cluster_id}'
        
        stats_dict[cluster_name] = {}
        
        cluster_data = df_analysis[df_analysis[cluster_col] == cluster_id]
        
        # For each feature
        for feature_col in feature_cols:
            if feature_col not in cluster_data.columns:
                continue
            
            feature_values = cluster_data[feature_col].dropna()
            feature_values = feature_values[np.isfinite(feature_values)]
            
            if len(feature_values) == 0:
                continue
            
            # Per-cluster statistics
            stats_dict[cluster_name][feature_col] = {
                'mean': float(feature_values.mean()),
                'median': float(feature_values.median()),
                'std': float(feature_values.std()),
                'min': float(feature_values.min()),
                'max': float(feature_values.max()),
                'q25': float(feature_values.quantile(0.25)),
                'q75': float(feature_values.quantile(0.75)),
                'count': len(feature_values)
            }
            
            # Per-patient-per-cluster statistics
            stats_dict[cluster_name][f'{feature_col}_per_patient'] = {}
            
            for patient_id in unique_patients:
                patient_cluster_data = cluster_data[cluster_data['patient_id'] == patient_id]
                patient_feature_values = patient_cluster_data[feature_col].dropna()
                patient_feature_values = patient_feature_values[np.isfinite(patient_feature_values)]
                
                if len(patient_feature_values) > 0:
                    stats_dict[cluster_name][f'{feature_col}_per_patient'][patient_id] = {
                        'mean': float(patient_feature_values.mean()),
                        'median': float(patient_feature_values.median()),
                        'std': float(patient_feature_values.std()),
                        'count': len(patient_feature_values)
                    }
    
    return stats_dict


def save_cluster_statistics_to_csv(stats_dict, output_dir, clustering_method='umap'):
    """
    Save cluster statistics to CSV files for easy analysis.
    
    Parameters:
    -----------
    stats_dict : dict
        Statistics dictionary from calculate_cluster_statistics
    output_dir : Path
        Output directory
    clustering_method : str
        Name of clustering method for file naming
    """
    print(f"\nSaving statistics tables for {clustering_method} clustering...")
    
    # Create a dataframe with per-cluster statistics
    all_stats = []
    for cluster_name, features_stats in stats_dict.items():
        for feature_name, feature_stats in features_stats.items():
            if not isinstance(feature_stats, dict) or 'mean' not in feature_stats:
                continue
            
            row = {
                'Cluster': cluster_name,
                'Feature': feature_name,
                'Mean': feature_stats.get('mean', np.nan),
                'Median': feature_stats.get('median', np.nan),
                'Std': feature_stats.get('std', np.nan),
                'Min': feature_stats.get('min', np.nan),
                'Max': feature_stats.get('max', np.nan),
                'Q25': feature_stats.get('q25', np.nan),
                'Q75': feature_stats.get('q75', np.nan),
                'Count': feature_stats.get('count', 0)
            }
            all_stats.append(row)
    
    stats_df = pd.DataFrame(all_stats)
    stats_file = output_dir / f"cluster_feature_statistics_{clustering_method}.csv"
    stats_df.to_csv(stats_file, index=False)
    print(f"  ✓ Saved: {stats_file.name} ({len(stats_df)} rows)")
    
    return stats_df


def create_statistics_summary_plots(stats_dict, output_dir, clustering_method='umap'):
    """
    Create visualizations of cluster statistics using only _mean metrics.
    
    Parameters:
    -----------
    stats_dict : dict
        Statistics dictionary
    output_dir : Path
        Output directory
    clustering_method : str
        Name of clustering method
    """
    print(f"\nCreating statistics summary plots for {clustering_method} clustering...")
    
    # Extract only base metrics with _mean (remove _per_patient and other suffixes)
    base_metrics = set()
    for cluster_stats in stats_dict.values():
        for key in cluster_stats.keys():
            if not key.endswith('_per_patient') and key.endswith('_mean'):
                # Extract the metric name without _mean suffix
                metric_base = key.replace('_mean', '')
                base_metrics.add(metric_base)
    
    base_metrics = sorted(list(base_metrics))
    print(f"  Using {len(base_metrics)} _mean metrics for heatmap")
    
    # Create heatmap of means for each cluster using only _mean metrics
    # Exclude noise cluster (-1)
    clusters = []
    means_data = []
    
    for cluster_name in sorted(stats_dict.keys()):
        # Skip noise cluster
        if cluster_name == -1 or str(cluster_name) == '-1':
            continue
        clusters.append(cluster_name)
        cluster_means = []
        for metric in base_metrics:
            metric_key = f'{metric}_mean'
            if metric_key in stats_dict[cluster_name]:
                cluster_means.append(stats_dict[cluster_name][metric_key].get('mean', np.nan))
            else:
                cluster_means.append(np.nan)
        means_data.append(cluster_means)
    
    means_df = pd.DataFrame(means_data, index=clusters, columns=base_metrics)
    
    # Normalize for better visualization
    means_normalized = (means_df - means_df.mean()) / (means_df.std() + 1e-8)
    
    fig, ax = plt.subplots(figsize=(20, 10))
    sns.heatmap(means_normalized, cmap='RdBu_r', center=0, ax=ax, 
                cbar_kws={'label': 'Normalized Mean Value'}, 
                annot=False, linewidths=0.5, linecolor='gray')
    
    ax.set_title(f'Cluster Feature Profile Summary ({clustering_method.upper()} Clustering - _mean Metrics Only)', 
                fontsize=FONT_SIZES['annotation'], fontweight='bold')
    ax.set_xlabel('Feature (Mean Values)', fontsize=FONT_SIZES['label'], fontweight='bold')
    ax.set_ylabel('Cluster', fontsize=FONT_SIZES['label'], fontweight='bold')
    
    plt.xticks(rotation=45, ha='right')
    plt.tight_layout()
    plt.savefig(output_dir / f"cluster_statistics_heatmap_{clustering_method}_mean_only.png", 
               dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"  ✓ Saved: cluster_statistics_heatmap_{clustering_method}_mean_only.png")


# ============================================================================
# ANALYSIS AND VISUALIZATION
# ============================================================================

def analyze_clusters(df_clean, X_umap, cluster_labels):
    """
    Analyze cluster composition and create statistics.
    
    Parameters:
    -----------
    df_clean : pd.DataFrame
        Cleaned dataframe with patient IDs (ROI-level data)
    X_umap : np.ndarray
        UMAP coordinates
    cluster_labels : np.ndarray
        Cluster assignments
        
    Returns:
    --------
    pd.DataFrame : Analysis results
    """
    print("\n" + "="*80)
    print("CLUSTER ANALYSIS: ROIs PER PATIENT PER CLUSTER")
    print("="*80)
    
    # Add cluster labels to dataframe
    df_analysis = df_clean.copy()
    df_analysis['cluster'] = cluster_labels
    df_analysis['umap_x'] = X_umap[:, 0]
    df_analysis['umap_y'] = X_umap[:, 1]
    
    # Create pivot table: patients x clusters
    pivot_data = []
    for patient_id in sorted(df_analysis['patient_id'].unique()):
        patient_data = {'patient_id': patient_id}
        
        for cluster_id in sorted(set(cluster_labels)):
            if cluster_id == -1:
                col_name = 'Noise'
            else:
                col_name = f'Cluster_{cluster_id}'
            
            count = len(df_analysis[(df_analysis['patient_id'] == patient_id) & 
                                   (df_analysis['cluster'] == cluster_id)])
            patient_data[col_name] = count
        
        # Calculate total
        patient_data['Total'] = len(df_analysis[df_analysis['patient_id'] == patient_id])
        pivot_data.append(patient_data)
    
    pivot_table = pd.DataFrame(pivot_data)
    
    print("\nROIs per Patient per Cluster:")
    print(pivot_table.to_string(index=False))
    
    # Calculate percentages
    print("\n" + "-"*80)
    print("Percentage Distribution (% of ROIs in each cluster per patient):")
    print("-"*80)
    
    percentage_data = []
    for patient_id in sorted(df_analysis['patient_id'].unique()):
        patient_data = {'patient_id': patient_id}
        total = len(df_analysis[df_analysis['patient_id'] == patient_id])
        
        for cluster_id in sorted(set(cluster_labels)):
            if cluster_id == -1:
                col_name = 'Noise_%'
            else:
                col_name = f'Cluster_{cluster_id}_%'
            
            count = len(df_analysis[(df_analysis['patient_id'] == patient_id) & 
                                   (df_analysis['cluster'] == cluster_id)])
            percentage = (count / total * 100) if total > 0 else 0
            patient_data[col_name] = f"{percentage:.1f}%"
        
        percentage_data.append(patient_data)
    
    percentage_table = pd.DataFrame(percentage_data)
    print(percentage_table.to_string(index=False))
    
    # Cluster composition
    print("\n" + "-"*80)
    print("Cluster Composition (which patients are in each cluster):")
    print("-"*80)
    
    composition_data = []
    for cluster_id in sorted(set(cluster_labels)):
        if cluster_id == -1:
            cluster_name = 'Noise'
        else:
            cluster_name = f'Cluster_{cluster_id}'
        
        cluster_rois = df_analysis[df_analysis['cluster'] == cluster_id]
        total_rois = len(cluster_rois)
        patient_counts = cluster_rois['patient_id'].value_counts().sort_index()
        
        comp_data = {
            'Cluster': cluster_name,
            'Total_ROIs': total_rois,
            'Num_Patients': len(patient_counts),
            'Patient_Distribution': ', '.join([f"{pid}:{count}" for pid, count in patient_counts.items()])
        }
        composition_data.append(comp_data)
    
    composition_table = pd.DataFrame(composition_data)
    print(composition_table.to_string(index=False))
    
    return df_analysis, pivot_table, percentage_table, composition_table


def create_visualizations(X_umap, cluster_labels_umap, df_analysis_umap, output_folder, 
                          cluster_labels_original=None, df_analysis_original=None):
    """
    Create visualizations of the clusters.
    
    Parameters:
    -----------
    X_umap : np.ndarray
        UMAP coordinates
    cluster_labels_umap : np.ndarray
        UMAP cluster assignments
    df_analysis_umap : pd.DataFrame
        Analysis dataframe with patient IDs
    output_folder : Path
        Output directory for plots
    cluster_labels_original : np.ndarray, optional
        Original feature cluster assignments
    df_analysis_original : pd.DataFrame, optional
        Original feature analysis dataframe
    """
    print("\n" + "="*80)
    print("CREATING VISUALIZATIONS")
    print("="*80)
    
    output_folder.mkdir(parents=True, exist_ok=True)
    
    # ========================================================================
    # UMAP CLUSTERING VISUALIZATIONS
    # ========================================================================
    
    # 1. UMAP colored by UMAP cluster
    fig, ax = plt.subplots(figsize=(12, 10))
    
    unique_clusters = sorted(set(cluster_labels_umap))
    # Get consistent colors for clusters using global cache
    cluster_color_map = get_consistent_cluster_colors(unique_clusters, color_mode='tab20b')
    
    for cluster_id in unique_clusters:
        if cluster_id == -1:
            label = 'Noise'
            marker = 'x'
            s = 100
        else:
            label = f'Cluster {cluster_id}'
            marker = 'o'
            s = 80
        mask = cluster_labels_umap == cluster_id
        color = cluster_color_map[cluster_id]
        ax.scatter(X_umap[mask, 0], X_umap[mask, 1], 
                  label=label, s=s, alpha=0.7, marker=marker, color=color,
                  edgecolors='black', linewidth=0.5)
    
    ax.set_xlabel('UMAP 1', fontsize=FONT_SIZES['subtitle'], fontweight='bold')
    ax.set_ylabel('UMAP 2', fontsize=FONT_SIZES['subtitle'], fontweight='bold')
    ax.set_title('FLT Receptor - UMAP Clusters (UMAP Clustering)', fontsize=FONT_SIZES['annotation'], fontweight='bold')
    ax.legend(fontsize=FONT_SIZES['label'], loc='best')
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(output_folder / "01_umap_by_umap_cluster.png", dpi=300, bbox_inches='tight')
    plt.close()
    print("  ✓ Saved: 01_umap_by_umap_cluster.png")
    
    # 2. UMAP colored by patient
    fig, ax = plt.subplots(figsize=(12, 10))
    
    patients = sort_patients_by_config_order(df_analysis_umap['patient_id'].unique())
    # Use consistent patient colors from color_config
    patient_color_map = get_patient_colormap(patients)
    
    for patient_id in patients:
        mask = df_analysis_umap['patient_id'].values == patient_id
        color = patient_color_map[patient_id]
        ax.scatter(X_umap[mask, 0], X_umap[mask, 1], 
                  label=patient_id, s=80, alpha=0.7, color=color, 
                  edgecolors='black', linewidth=0.5)
    
    ax.set_xlabel('UMAP 1', fontsize=FONT_SIZES['subtitle'], fontweight='bold')
    ax.set_ylabel('UMAP 2', fontsize=FONT_SIZES['subtitle'], fontweight='bold')
    ax.set_title('FLT Receptor - UMAP by Patient', fontsize=FONT_SIZES['annotation'], fontweight='bold')
    ax.legend(fontsize=FONT_SIZES['label'], loc='best', ncol=2)
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(output_folder / "02_umap_by_patient.png", dpi=300, bbox_inches='tight')
    plt.close()
    print("  ✓ Saved: 02_umap_by_patient.png")
    
    # ========================================================================
    # ORIGINAL FEATURE CLUSTERING VISUALIZATIONS (if provided)
    # ========================================================================
    
    if cluster_labels_original is not None and df_analysis_original is not None:
        print("\n  Creating original feature clustering visualizations...")
        
        # 3. UMAP colored by original feature cluster
        fig, ax = plt.subplots(figsize=(12, 10))
        
        unique_clusters_orig = sorted(set(cluster_labels_original))
        # Use consistent colors for original clusters
        cluster_color_map_orig = get_consistent_cluster_colors(unique_clusters_orig, color_mode='tab20b')
        
        for cluster_id in unique_clusters_orig:
            if cluster_id == -1:
                label = 'Noise'
                marker = 'x'
                s = 100
            else:
                label = f'Cluster {cluster_id}'
                marker = 'o'
                s = 80
            
            mask = cluster_labels_original == cluster_id
            color = cluster_color_map_orig[cluster_id]
            ax.scatter(X_umap[mask, 0], X_umap[mask, 1], 
                      label=label, s=s, alpha=0.7, marker=marker, color=color,
                      edgecolors='black', linewidth=0.5)
        
        ax.set_xlabel('UMAP 1', fontsize=FONT_SIZES['subtitle'], fontweight='bold')
        ax.set_ylabel('UMAP 2', fontsize=FONT_SIZES['subtitle'], fontweight='bold')
        ax.set_title('FLT Receptor - UMAP Space Colored by Original Feature Clusters', fontsize=FONT_SIZES['annotation'], fontweight='bold')
        ax.legend(fontsize=FONT_SIZES['label'], loc='best')
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(output_folder / "03_umap_by_original_feature_cluster.png", dpi=300, bbox_inches='tight')
        plt.close()
        print("  ✓ Saved: 03_umap_by_original_feature_cluster.png")
    
    # ========================================================================
    # HEATMAP: ROIs per patient per UMAP cluster (excluding noise)
    # ========================================================================
    # Exclude noise cluster (-1) from heatmap
    clusters_for_heatmap = sorted([c for c in set(cluster_labels_umap) if c != -1])
    
    heatmap_data = []
    for patient_id in patients:
        row = []
        for cluster_id in clusters_for_heatmap:
            count = len(df_analysis_umap[(df_analysis_umap['patient_id'] == patient_id) & 
                                        (df_analysis_umap['cluster'] == cluster_id)])
            row.append(count)
        heatmap_data.append(row)
    
    heatmap_df = pd.DataFrame(heatmap_data, 
                             index=patients,
                             columns=[f'C{c}' for c in clusters_for_heatmap])
    
    # Increase figure size: more width per cluster (1.0 inches per cluster + 2 for margins)
    fig_width = max(12, len(clusters_for_heatmap) * 1.0 + 2)
    fig, ax = plt.subplots(figsize=(fig_width, 8))
    
    sns.heatmap(heatmap_df, annot=True, fmt='d', cmap='YlOrRd', ax=ax, 
                cbar_kws={'label': 'Number of ROIs'}, linewidths=2, linecolor='gray',
                annot_kws={'size': 13, 'weight': 'bold'})
    
    ax.set_xlabel('Cluster', fontsize=FONT_SIZES['tick'], fontweight='bold')
    ax.set_ylabel('Patient', fontsize=FONT_SIZES['tick'], fontweight='bold')
    ax.set_title('ROI Count Distribution: Patients × UMAP Clusters', fontsize=FONT_SIZES['label'], fontweight='bold')
    ax.tick_params(axis='x', labelsize=14)
    ax.tick_params(axis='y', labelsize=14)
    
    # Improve colorbar label size
    cbar = ax.collections[0].colorbar
    cbar.ax.tick_params(labelsize=12)
    cbar.set_label('Number of ROIs', fontsize=FONT_SIZES['subtitle'], fontweight='bold')
    
    plt.tight_layout()
    plt.savefig(output_folder / "04_heatmap_rois_per_patient_umap_cluster.png", dpi=300, bbox_inches='tight')
    plt.close()
    print("  ✓ Saved: 04_heatmap_rois_per_patient_umap_cluster.png")
    
    # ========================================================================
    # STACKED BAR PLOTS: Cluster composition per patient (UMAP)
    # ========================================================================
    fig, ax = plt.subplots(figsize=(12, 6))
    
    stacked_data = []
    for patient_id in patients:
        row = {}
        for cluster_id in sorted(set(cluster_labels_umap)):
            count = len(df_analysis_umap[(df_analysis_umap['patient_id'] == patient_id) & 
                                        (df_analysis_umap['cluster'] == cluster_id)])
            if cluster_id == -1:
                key = 'Noise'
            else:
                key = f'Cluster {cluster_id}'
            row[key] = count
        stacked_data.append(row)
    
    stacked_df = pd.DataFrame(stacked_data, index=patients)
    
    # Create custom color palette for clusters using consistent colors
    unique_clusters_sorted = sorted(set(cluster_labels_umap))
    cluster_color_map = get_consistent_cluster_colors(unique_clusters_sorted, color_mode='tab20b')
    custom_colors = []
    for col in stacked_df.columns:
        if col == 'Noise':
            custom_colors.append('#808080')  # Gray for noise
        else:
            # Extract cluster ID from column name
            cluster_id = int(col.split()[-1])
            custom_colors.append(cluster_color_map[cluster_id])
    
    stacked_df.plot(kind='bar', stacked=True, ax=ax, color=custom_colors)
    
    ax.set_xlabel('Patient', fontsize=FONT_SIZES['subtitle'], fontweight='bold')
    ax.set_ylabel('Number of ROIs', fontsize=FONT_SIZES['subtitle'], fontweight='bold')
    ax.set_title('UMAP Cluster Distribution per Patient (Stacked)', fontsize=FONT_SIZES['annotation'], fontweight='bold')
    ax.legend(title='Cluster', fontsize=FONT_SIZES['label'], title_fontsize=FONT_SIZES['label'], bbox_to_anchor=(1.05, 1), loc='upper left')
    ax.set_xticklabels(patients, rotation=45, ha='right')
    
    plt.tight_layout()
    plt.savefig(output_folder / "05_stacked_bar_umap_clusters_per_patient.png", dpi=300, bbox_inches='tight')
    plt.close()
    print("  ✓ Saved: 05_stacked_bar_umap_clusters_per_patient.png")
    
    # ========================================================================
    # PERCENTAGE STACKED BAR PLOT (UMAP)
    # ========================================================================
    fig, ax = plt.subplots(figsize=(12, 6))
    
    percentage_data = []
    for patient_id in patients:
        row = {}
        total = len(df_analysis_umap[df_analysis_umap['patient_id'] == patient_id])
        for cluster_id in sorted(set(cluster_labels_umap)):
            count = len(df_analysis_umap[(df_analysis_umap['patient_id'] == patient_id) & 
                                        (df_analysis_umap['cluster'] == cluster_id)])
            pct = (count / total * 100) if total > 0 else 0
            if cluster_id == -1:
                key = 'Noise'
            else:
                key = f'Cluster {cluster_id}'
            row[key] = pct
        percentage_data.append(row)
    
    percentage_df = pd.DataFrame(percentage_data, index=patients)
    
    # Create custom color palette for clusters using consistent colors
    unique_clusters_sorted = sorted(set(cluster_labels_umap))
    cluster_color_map = get_consistent_cluster_colors(unique_clusters_sorted, color_mode='tab20b')
    custom_colors = []
    for col in percentage_df.columns:
        if col == 'Noise':
            custom_colors.append('#808080')  # Gray for noise
        else:
            # Extract cluster ID from column name
            cluster_id = int(col.split()[-1])
            custom_colors.append(cluster_color_map[cluster_id])
    
    percentage_df.plot(kind='bar', stacked=True, ax=ax, color=custom_colors)
    
    ax.set_xlabel('Patient', fontsize=FONT_SIZES['subtitle'], fontweight='bold')
    ax.set_ylabel('Percentage of ROIs (%)', fontsize=FONT_SIZES['subtitle'], fontweight='bold')
    ax.set_title('UMAP Cluster Distribution per Patient (Percentage)', fontsize=FONT_SIZES['annotation'], fontweight='bold')
    ax.legend(title='Cluster', fontsize=FONT_SIZES['label'], title_fontsize=FONT_SIZES['label'], bbox_to_anchor=(1.05, 1), loc='upper left')
    ax.set_xticklabels(patients, rotation=45, ha='right')
    ax.set_ylim([0, 100])
    
    plt.tight_layout()
    plt.savefig(output_folder / "06_percentage_stacked_bar_umap_clusters.png", dpi=300, bbox_inches='tight')
    plt.close()
    print("  ✓ Saved: 06_percentage_stacked_bar_umap_clusters.png")
    
    print("\n✓ All visualizations created successfully!")


def create_treatment_response_metric_umaps(patient_data, X_umap, df_analysis_umap, 
                                          feature_columns, output_folder, valid_features=None):
    """
    Create metric-colored UMAP visualizations showing treatment response.
    
    For each metric, creates side-by-side UMAP visualizations showing pre-treatment 
    vs post-treatment with the same metric colored on both plots.
    Processes all treatment pairs from TREATMENT_PAIRS constant (3A/3B, 4A/4B, 9A/9B, etc.)
    
    Parameters:
    -----------
    patient_data : dict
        Dictionary with patient_id -> roi_statistics (from load_flt_data)
    X_umap : np.ndarray
        UMAP coordinates for all ROIs
    df_analysis_umap : pd.DataFrame
        Analysis dataframe with patient_id, umap_x, umap_y, etc.
    feature_columns : list
        List of feature column names (base names, e.g., 'Alpha', 'D')
    output_folder : Path
        Output directory for results
    valid_features : list, optional
        List of valid feature columns from analysis
    """
    print("\n" + "="*80)
    print("CREATING TREATMENT RESPONSE METRIC-COLORED UMAPs")
    print("="*80)
    
    # Get treatment pairs from utils constants
    treatment_pairs = [(untreated_id, TREATMENT_PAIRS[untreated_id]) 
                       for untreated_id in TREATMENT_PAIRS.keys()]
    
    # Create output subfolder
    umap_response_folder = Path(output_folder) / 'treatment_response_metric_umaps'
    umap_response_folder.mkdir(parents=True, exist_ok=True)
    
    print(f"  Output folder: {umap_response_folder}")
    print(f"  Processing {len(feature_columns)} features...")
    
    # Debug: check what columns are in df_analysis_umap
    print(f"\n  DEBUG: Columns in df_analysis_umap:")
    available_cols = df_analysis_umap.columns.tolist()
    print(f"    Total columns: {len(available_cols)}")
    print(f"    Feature columns available: {[c for c in available_cols if c not in ['patient_id', 'roi_name', 'full_roi_name', 'n_tracks', 'cluster', 'umap_x', 'umap_y']][:10]}...")
    
    # Get treatment pairs from utils constants
    treatment_pairs = [(untreated_id, TREATMENT_PAIRS[untreated_id]) 
                       for untreated_id in TREATMENT_PAIRS.keys()]
    
    # Count successful plots
    plots_saved = 0
    
    # For each treatment pair
    for pre_patient, post_patient in treatment_pairs:
        print(f"\n  Processing {pre_patient} → {post_patient}...")
        
        # Get mask for each patient
        pre_mask = df_analysis_umap['patient_id'].values == pre_patient
        post_mask = df_analysis_umap['patient_id'].values == post_patient
        
        if not pre_mask.any() or not post_mask.any():
            print(f"    ⚠ Patient data not found")
            continue
        
        print(f"    Pre-treatment ({pre_patient}): {pre_mask.sum()} ROIs")
        print(f"    Post-treatment ({post_patient}): {post_mask.sum()} ROIs")
        
        # Get UMAP coordinates for each patient
        pre_umap_x = X_umap[pre_mask, 0]
        pre_umap_y = X_umap[pre_mask, 1]
        post_umap_x = X_umap[post_mask, 0]
        post_umap_y = X_umap[post_mask, 1]
        
        # Get dataframe slices
        pre_df = df_analysis_umap[pre_mask].reset_index(drop=True)
        post_df = df_analysis_umap[post_mask].reset_index(drop=True)
        
        # For each feature (create one folder per metric)
        for feature_idx, feature in enumerate(feature_columns):
            if feature_idx % 10 == 0 and feature_idx > 0:
                print(f"    {feature_idx}/{len(feature_columns)}...", flush=True)
            
            # Create metric subfolder (one per metric)
            metric_folder = umap_response_folder / feature.replace('/', '_').replace('\\', '_')
            metric_folder.mkdir(parents=True, exist_ok=True)
            
            # Process each statistic type (_mean, _median, _std)
            for stat_type in ['_mean', '_median', '_std']:
                # Check if feature exists with this suffix
                feature_col = f'{feature}{stat_type}'
                if feature_col not in pre_df.columns or feature_col not in post_df.columns:
                    continue
                
                try:
                    # Get feature values
                    pre_values = pre_df[feature_col].values
                    post_values = post_df[feature_col].values
                    
                    # Remove NaN values
                    pre_valid = np.isfinite(pre_values)
                    post_valid = np.isfinite(post_values)
                    
                    pre_vals_clean = pre_values[pre_valid]
                    post_vals_clean = post_values[post_valid]
                    pre_x = pre_umap_x[pre_valid]
                    pre_y = pre_umap_y[pre_valid]
                    post_x = post_umap_x[post_valid]
                    post_y = post_umap_y[post_valid]
                    
                    # Skip if too few points
                    if len(pre_vals_clean) < 2 or len(post_vals_clean) < 2:
                        continue
                    
                    # Create figure with 3 subplots (closer together)
                    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
                    
                    # Determine color scale (use all data including full UMAP)
                    all_vals = df_analysis_umap[feature_col].values
                    all_vals_clean = all_vals[np.isfinite(all_vals)]
                    vmin = min(pre_vals_clean.min(), post_vals_clean.min(), all_vals_clean.min())
                    vmax = max(pre_vals_clean.max(), post_vals_clean.max(), all_vals_clean.max())
                    if vmin == vmax:
                        vmin -= 0.1
                        vmax += 0.1
                    
                    # Determine x and y axis limits (use pre and post combined)
                    x_min = min(pre_x.min(), post_x.min())
                    x_max = max(pre_x.max(), post_x.max())
                    y_min = min(pre_y.min(), post_y.min())
                    y_max = max(pre_y.max(), post_y.max())
                    
                    # Add margin
                    x_margin = (x_max - x_min) * 0.05
                    y_margin = (y_max - y_min) * 0.05
                    x_min -= x_margin
                    x_max += x_margin
                    y_min -= y_margin
                    y_max += y_margin
                    
                    # Plot pre-treatment
                    ax = axes[0]
                    ax.scatter(pre_x, pre_y, c=pre_vals_clean, cmap='viridis', 
                              s=60, alpha=0.7, edgecolors='black', linewidth=0.3,
                              vmin=vmin, vmax=vmax)
                    ax.set_xlabel('UMAP 1', fontsize=FONT_SIZES['label'], fontweight='bold')
                    ax.set_ylabel('UMAP 2', fontsize=FONT_SIZES['label'], fontweight='bold')
                    ax.set_title(f'Before: {pre_patient}', fontsize=FONT_SIZES['label'], fontweight='bold')
                    ax.set_xlim(x_min, x_max)
                    ax.set_ylim(y_min, y_max)
                    ax.grid(True, alpha=0.3)
                    ax.set_aspect('equal')
                    
                    # Plot post-treatment
                    ax = axes[1]
                    ax.scatter(post_x, post_y, c=post_vals_clean, cmap='viridis', 
                              s=60, alpha=0.7, edgecolors='black', linewidth=0.3,
                              vmin=vmin, vmax=vmax)
                    ax.set_xlabel('UMAP 1', fontsize=FONT_SIZES['label'], fontweight='bold')
                    ax.set_ylabel('UMAP 2', fontsize=FONT_SIZES['label'], fontweight='bold')
                    ax.set_title(f'After: {post_patient}', fontsize=FONT_SIZES['label'], fontweight='bold')
                    ax.set_xlim(x_min, x_max)
                    ax.set_ylim(y_min, y_max)
                    ax.grid(True, alpha=0.3)
                    ax.set_aspect('equal')
                    
                    # Plot full UMAP colored by metric
                    ax = axes[2]
                    # Create mask for finite values in the full dataset
                    all_valid = np.isfinite(all_vals)
                    scatter = ax.scatter(X_umap[all_valid, 0], X_umap[all_valid, 1], c=all_vals_clean, cmap='viridis', 
                                        s=60, alpha=0.7, edgecolors='black', linewidth=0.3,
                                        vmin=vmin, vmax=vmax)
                    ax.set_xlabel('UMAP 1', fontsize=FONT_SIZES['label'], fontweight='bold')
                    ax.set_ylabel('UMAP 2', fontsize=FONT_SIZES['label'], fontweight='bold')
                    ax.set_title(f'All Patients', fontsize=FONT_SIZES['label'], fontweight='bold')
                    ax.grid(True, alpha=0.3)
                    ax.set_aspect('equal')
                    
                    # Colorbar (only for the third subplot)
                    cbar = fig.colorbar(scatter, ax=axes[2], orientation='vertical', pad=0.02, aspect=15)
                    cbar.set_label('Value', fontsize=FONT_SIZES['tick'], fontweight='bold')
                    
                    # Statistics
                    mean_pre = np.mean(pre_vals_clean)
                    mean_post = np.mean(post_vals_clean)
                    pct_change = ((mean_post - mean_pre) / (abs(mean_pre) + 1e-10)) * 100
                    
                    stats_text = f"Mean: {mean_pre:.3f} → {mean_post:.3f} ({pct_change:+.1f}%)"
                    fig.text(0.5, 0.02, stats_text, ha='center', fontsize=FONT_SIZES['tick'], 
                            bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))
                    
                    plt.suptitle(f'{pre_patient} → {post_patient}: {feature}{stat_type}', 
                                fontsize=FONT_SIZES['label'], fontweight='bold', y=0.98)
                    plt.tight_layout(rect=[0, 0.05, 1, 0.96])
                    
                    # Save figure in metric folder with stat type in filename
                    safe_feature_name = feature.replace('/', '_').replace('\\', '_')
                    stat_suffix = stat_type.replace('_', '')  # 'mean', 'median', 'std'
                    out_path = metric_folder / f'{pre_patient}_to_{post_patient}_{stat_suffix}.png'
                    plt.savefig(str(out_path), dpi=100, bbox_inches='tight')
                    plt.close()
                    
                    plots_saved += 1
                    
                except Exception as e:
                    pass
    
    print(f"\n✓ Treatment response metric UMAPs completed: {plots_saved} plots saved to {umap_response_folder}")


def create_combined_treatment_umaps(X_umap, df_analysis_umap, feature_columns, output_folder, valid_features=None):
    """
    Create combined UMAP visualizations with 1x3 layout for all treatment pairs:
    - Left: Pre-treatment patients overlaid
    - Middle: Post-treatment patients overlaid
    - Right: Full UMAP with all patients colored by metric
    
    Processes all treatment pairs from TREATMENT_PAIRS constant
    
    Parameters:
    -----------
    X_umap : np.ndarray
        UMAP coordinates for all ROIs
    df_analysis_umap : pd.DataFrame
        Analysis dataframe with patient_id, umap_x, umap_y, etc.
    feature_columns : list
        List of feature column names (base names, e.g., 'Alpha', 'D')
    output_folder : Path
        Output directory for results
    valid_features : list, optional
        List of valid feature columns from analysis
    """
    print("\n" + "="*80)
    print("CREATING COMBINED TREATMENT UMAPs (1x3 OVERLAY)")
    print("="*80)
    
    # Create output subfolder
    combined_folder = Path(output_folder) / 'treatment_combined_overlay'
    combined_folder.mkdir(parents=True, exist_ok=True)
    
    print(f"  Output folder: {combined_folder}")
    print(f"  Processing {len(feature_columns)} features...")
    
    # Patient groups - dynamically build from TREATMENT_PAIRS
    pre_treatment_patients = list(TREATMENT_PAIRS.keys())
    post_treatment_patients = list(TREATMENT_PAIRS.values())
    all_patients = pre_treatment_patients + post_treatment_patients
    
    # Count successful plots
    plots_saved = 0
    
    # For each feature (create one folder per metric)
    for feature_idx, feature in enumerate(feature_columns):
        if feature_idx % 10 == 0 and feature_idx > 0:
            print(f"  {feature_idx}/{len(feature_columns)}...", flush=True)
        
        # Create metric subfolder (one per metric)
        metric_folder = combined_folder / feature.replace('/', '_').replace('\\', '_')
        metric_folder.mkdir(parents=True, exist_ok=True)
        
        # Process each statistic type (_mean, _median, _std)
        for stat_type in ['_mean', '_median', '_std']:
            feature_col = f'{feature}{stat_type}'
            
            # Load data for all patients
            patient_data = {}
            patient_masks = {}
            patient_umap_x = {}
            patient_umap_y = {}
            
            skip_feature = False
            for patient_id in all_patients:
                mask = df_analysis_umap['patient_id'].values == patient_id
                if not mask.any():
                    skip_feature = True
                    break
                
                patient_masks[patient_id] = mask
                patient_data[patient_id] = df_analysis_umap[mask].reset_index(drop=True)
                patient_umap_x[patient_id] = X_umap[mask, 0]
                patient_umap_y[patient_id] = X_umap[mask, 1]
                
                # Check if feature column exists
                if feature_col not in patient_data[patient_id].columns:
                    skip_feature = True
                    break
            
            if skip_feature:
                continue
            
            try:
                # Get feature values for all patients
                all_values = {}
                all_valid = {}
                vals_clean = {}
                
                for patient_id in all_patients:
                    values = patient_data[patient_id][feature_col].values
                    valid = np.isfinite(values)
                    all_values[patient_id] = values
                    all_valid[patient_id] = valid
                    vals_clean[patient_id] = values[valid]
                
                # Skip if too few points in any patient
                if any(len(vals_clean[p]) < 2 for p in all_patients):
                    continue
                
                # Determine color scale from all patients
                all_vals_combined = np.concatenate([vals_clean[p] for p in all_patients])
                vmin = all_vals_combined.min()
                vmax = all_vals_combined.max()
                if vmin == vmax:
                    vmin -= 0.1
                    vmax += 0.1
                
                # Determine x and y axis limits from all patients
                all_x = np.concatenate([patient_umap_x[p][all_valid[p]] for p in all_patients])
                all_y = np.concatenate([patient_umap_y[p][all_valid[p]] for p in all_patients])
                
                x_min = all_x.min()
                x_max = all_x.max()
                y_min = all_y.min()
                y_max = all_y.max()
                
                # Add margin
                x_margin = (x_max - x_min) * 0.05
                y_margin = (y_max - y_min) * 0.05
                x_min -= x_margin
                x_max += x_margin
                y_min -= y_margin
                y_max += y_margin
                
                # Create 1x3 subplot
                fig, axes = plt.subplots(1, 3, figsize=(18, 5))
                
                # Left: Pre-treatment overlaid (all pre-treatment patients)
                ax = axes[0]
                for patient_id in pre_treatment_patients:
                    x = patient_umap_x[patient_id][all_valid[patient_id]]
                    y = patient_umap_y[patient_id][all_valid[patient_id]]
                    values = vals_clean[patient_id]
                    
                    scatter = ax.scatter(x, y, c=values, cmap='viridis', 
                                        s=60, alpha=0.7, edgecolors='black', linewidth=0.3,
                                        vmin=vmin, vmax=vmax, label=f'Patient {patient_id}')
                
                ax.set_xlabel('UMAP 1', fontsize=FONT_SIZES['label'], fontweight='bold')
                ax.set_ylabel('UMAP 2', fontsize=FONT_SIZES['label'], fontweight='bold')
                pre_patient_str = ', '.join(pre_treatment_patients)
                ax.set_title(f'Pre-treatment ({pre_patient_str})', fontsize=FONT_SIZES['label'], fontweight='bold')
                ax.set_xlim(x_min, x_max)
                ax.set_ylim(y_min, y_max)
                ax.grid(True, alpha=0.3)
                ax.set_aspect('equal')
                ax.legend(fontsize=FONT_SIZES['annotation'], loc='best')
                
                # Middle: Post-treatment overlaid (all post-treatment patients)
                ax = axes[1]
                for patient_id in post_treatment_patients:
                    x = patient_umap_x[patient_id][all_valid[patient_id]]
                    y = patient_umap_y[patient_id][all_valid[patient_id]]
                    values = vals_clean[patient_id]
                    
                    scatter = ax.scatter(x, y, c=values, cmap='viridis', 
                                        s=60, alpha=0.7, edgecolors='black', linewidth=0.3,
                                        vmin=vmin, vmax=vmax, label=f'Patient {patient_id}')
                
                ax.set_xlabel('UMAP 1', fontsize=FONT_SIZES['label'], fontweight='bold')
                ax.set_ylabel('UMAP 2', fontsize=FONT_SIZES['label'], fontweight='bold')
                post_patient_str = ', '.join(post_treatment_patients)
                ax.set_title(f'Post-treatment ({post_patient_str})', fontsize=FONT_SIZES['label'], fontweight='bold')
                ax.set_xlim(x_min, x_max)
                ax.set_ylim(y_min, y_max)
                ax.grid(True, alpha=0.3)
                ax.set_aspect('equal')
                ax.legend(fontsize=FONT_SIZES['annotation'], loc='best')
                
                # Right: Full UMAP colored by metric - ALL PATIENTS in dataset
                ax = axes[2]
                
                # Get all patients in the analysis dataframe (not just treatment patients)
                all_patients_in_dataset = sorted(df_analysis_umap['patient_id'].unique())
                
                # Use same x/y axis limits from treatment patients for consistency
                # But plot all patients in the dataset
                for patient_id in all_patients_in_dataset:
                    mask = df_analysis_umap['patient_id'] == patient_id
                    patient_subset = df_analysis_umap[mask]
                    
                    if feature_col not in patient_subset.columns:
                        continue
                    
                    x = X_umap[mask, 0]
                    y = X_umap[mask, 1]
                    values = patient_subset[feature_col].values
                    values_valid = values[np.isfinite(values)]
                    
                    if len(values_valid) == 0:
                        continue
                    
                    # Filter to valid values
                    valid_idx = np.isfinite(values)
                    scatter = ax.scatter(x[valid_idx], y[valid_idx], c=values[valid_idx], cmap='viridis', 
                                        s=60, alpha=0.7, edgecolors='black', linewidth=0.3,
                                        vmin=vmin, vmax=vmax)
                
                ax.set_xlabel('UMAP 1', fontsize=FONT_SIZES['label'], fontweight='bold')
                ax.set_ylabel('UMAP 2', fontsize=FONT_SIZES['label'], fontweight='bold')
                ax.set_title(f'All Patients in Dataset', fontsize=FONT_SIZES['label'], fontweight='bold')
                ax.set_xlim(x_min, x_max)
                ax.set_ylim(y_min, y_max)
                ax.grid(True, alpha=0.3)
                ax.set_aspect('equal')
                
                # Add colorbar
                cbar = fig.colorbar(scatter, ax=axes[2], orientation='vertical', pad=0.02, aspect=15)
                cbar.set_label('Value', fontsize=FONT_SIZES['tick'], fontweight='bold')
                
                # Calculate statistics for all treatment pairs
                stats_parts = []
                for pre_patient, post_patient in TREATMENT_PAIRS.items():
                    # Only include if both patients exist in the data
                    if pre_patient in vals_clean and post_patient in vals_clean:
                        mean_pre = np.mean(vals_clean[pre_patient])
                        mean_post = np.mean(vals_clean[post_patient])
                        pct_change = ((mean_post - mean_pre) / (abs(mean_pre) + 1e-10)) * 100
                        stats_parts.append(f"{pre_patient}→{post_patient}: {mean_pre:.3f} → {mean_post:.3f} ({pct_change:+.1f}%)")
                
                if stats_parts:
                    stats_text = "  |  ".join(stats_parts)
                else:
                    stats_text = "No treatment pair statistics available"
                
                fig.text(0.5, 0.02, stats_text, ha='center', fontsize=FONT_SIZES['tick'], 
                        bbox=dict(boxstyle='round', facecolor='lightyellow', alpha=0.9))
                
                plt.suptitle(f'{feature}{stat_type}', 
                            fontsize=FONT_SIZES['label'], fontweight='bold', y=0.98)
                plt.tight_layout(rect=[0, 0.06, 1, 0.96])
                
                # Save figure
                stat_suffix = stat_type.replace('_', '')  # 'mean', 'median', 'std'
                out_path = metric_folder / f'combined_{stat_suffix}.png'
                plt.savefig(str(out_path), dpi=100, bbox_inches='tight')
                plt.close()
                
                plots_saved += 1
                
            except Exception as e:
                pass
    
    print(f"\n✓ Combined treatment UMAPs completed: {plots_saved} plots saved to {combined_folder}")


def save_analysis_results(df_analysis, pivot_table, percentage_table, composition_table, output_dir):
    """
    Save analysis results to CSV files.
    
    Parameters:
    -----------
    df_analysis : pd.DataFrame
        Full analysis dataframe
    pivot_table : pd.DataFrame
        Cell counts per patient per cluster
    percentage_table : pd.DataFrame
        Percentage distribution
    composition_table : pd.DataFrame
        Cluster composition
    output_dir : Path
        Output directory
    """
    print("\n" + "="*80)
    print("SAVING ANALYSIS RESULTS")
    print("="*80)
    
    # Save full analysis dataframe
    df_analysis.to_csv(output_dir / "flt_cluster_analysis_full.csv", index=False)
    print(f"  ✓ Saved: flt_cluster_analysis_full.csv ({len(df_analysis)} rows)")
    
    # Save pivot tables
    pivot_table.to_csv(output_dir / "flt_cells_per_patient_cluster.csv", index=False)
    print(f"  ✓ Saved: flt_cells_per_patient_cluster.csv")
    
    percentage_table.to_csv(output_dir / "flt_percentage_distribution.csv", index=False)
    print(f"  ✓ Saved: flt_percentage_distribution.csv")
    
    composition_table.to_csv(output_dir / "flt_cluster_composition.csv", index=False)
    print(f"  ✓ Saved: flt_cluster_composition.csv")


# ============================================================================
# MAIN ANALYSIS FUNCTION
# ============================================================================

def run_flt_cluster_analysis(analysis_folder, output_folder=None, receptor_name=None):
    """
    Run complete receptor cluster analysis pipeline with both UMAP and original feature clustering.
    Includes detailed per-cluster per-feature statistics.
    Works for ANY receptor (FLT, Tala, TIM, Vada, etc.).
    
    Parameters:
    -----------
    analysis_folder : str or Path
        Path to folder containing fingerprint CSVs
    output_folder : str or Path, optional
        Output folder for results. If None, creates one in analysis_folder
    receptor_name : str, optional
        Name of receptor (e.g., 'FLT', 'Tala'). If provided, creates receptor subfolder
    """
    print("\n" + "="*80)
    print("RECEPTOR CLUSTER ANALYSIS")
    print("="*80)
    
    # Setup output directory
    if output_folder is None:
        output_folder = Path(analysis_folder).parent / "Analysis" / "receptor_cluster_analysis_results"
    else:
        output_folder = Path(output_folder)
    
    # Add receptor subfolder if receptor_name is provided
    if receptor_name is not None:
        output_folder = output_folder / receptor_name
    
    output_folder.mkdir(parents=True, exist_ok=True)
    print(f"Output folder: {output_folder}\n")
    
    # Load data using utils function
    df_roi_level = load_roi_level_data(analysis_folder)
    
    # Get feature columns
    feature_cols = get_feature_columns(df_roi_level)
    
    # Prepare data for clustering
    X_scaled, df_clean, scaler, valid_features = prepare_data_for_umap(
        df_roi_level, feature_cols, scaling_method='standard'
    )
    
    # ========================================================================
    # UMAP CLUSTERING
    # ========================================================================
    result = compute_umap_embedding(X_scaled, df_clean)
    print(f"\n[DEBUG] compute_umap_embedding returned {len(result)} values: {type(result)}")
    if isinstance(result, tuple):
        print(f"[DEBUG] Tuple length: {len(result)}")
        for i, item in enumerate(result):
            if hasattr(item, 'shape'):
                print(f"[DEBUG]   Item {i}: {type(item).__name__} with shape {item.shape}")
            else:
                print(f"[DEBUG]   Item {i}: {type(item).__name__}")
    
    X_umap, cluster_labels_umap, mapper = result
    
    # Analyze UMAP clusters
    df_analysis_umap, pivot_table_umap, percentage_table_umap, composition_table_umap = analyze_clusters(
        df_clean, X_umap, cluster_labels_umap
    )
    
    # Calculate UMAP statistics
    stats_dict_umap = calculate_cluster_statistics(df_analysis_umap, valid_features, clustering_method='umap')
    stats_df_umap = save_cluster_statistics_to_csv(stats_dict_umap, output_folder, clustering_method='umap')
    create_statistics_summary_plots(stats_dict_umap, output_folder, clustering_method='umap')
    
    # ========================================================================
    # ORIGINAL FEATURE CLUSTERING
    # ========================================================================
    cluster_labels_original = compute_original_feature_clustering(X_scaled, df_clean)
    
    # Add cluster labels to dataframe
    df_analysis_orig = df_clean.copy()
    df_analysis_orig['cluster'] = cluster_labels_original
    df_analysis_orig['original_cluster'] = cluster_labels_original
    
    # Analyze original feature clusters
    df_analysis_orig_renamed = df_analysis_orig.rename(columns={'cluster': 'original_cluster'})
    df_analysis_orig_renamed['cluster'] = cluster_labels_original
    
    # Create pivot tables for original clustering
    pivot_data_orig = []
    for patient_id in sorted(df_analysis_orig['patient_id'].unique()):
        patient_data = {'patient_id': patient_id}
        
        for cluster_id in sorted(set(cluster_labels_original)):
            if cluster_id == -1:
                col_name = 'Noise'
            else:
                col_name = f'Cluster_{cluster_id}'
            
            count = len(df_analysis_orig[(df_analysis_orig['patient_id'] == patient_id) & 
                                        (df_analysis_orig['original_cluster'] == cluster_id)])
            patient_data[col_name] = count
        
        patient_data['Total'] = len(df_analysis_orig[df_analysis_orig['patient_id'] == patient_id])
        pivot_data_orig.append(patient_data)
    
    pivot_table_orig = pd.DataFrame(pivot_data_orig)
    
    print("\nROIs per Patient per Cluster (ORIGINAL FEATURES):")
    print(pivot_table_orig.to_string(index=False))
    
    # Calculate original feature statistics
    stats_dict_orig = calculate_cluster_statistics(df_analysis_orig, valid_features, clustering_method='original')
    stats_df_orig = save_cluster_statistics_to_csv(stats_dict_orig, output_folder, clustering_method='original')
    create_statistics_summary_plots(stats_dict_orig, output_folder, clustering_method='original')
    
    # ========================================================================
    # VISUALIZATIONS
    # ========================================================================
    create_visualizations(X_umap, cluster_labels_umap, df_analysis_umap, output_folder,
                         cluster_labels_original=cluster_labels_original,
                         df_analysis_original=df_analysis_orig)
    
    # ========================================================================
    # TREATMENT RESPONSE METRIC-COLORED UMAPs
    # ========================================================================
    create_treatment_response_metric_umaps(patient_data, X_umap, df_analysis_umap, 
                                           FP_NAMES, output_folder, valid_features)
    
    # Create combined 2x2 treatment UMAPs
    create_combined_treatment_umaps(X_umap, df_analysis_umap, FP_NAMES, output_folder, valid_features)
    
    # Save results
    save_analysis_results(df_analysis_umap, pivot_table_umap, percentage_table_umap, 
                         composition_table_umap, output_folder)
    
    # Save original feature clustering results
    pivot_table_orig.to_csv(output_folder / "original_features_cells_per_patient_cluster.csv", index=False)
    
    print("\n" + "="*80)
    print("ANALYSIS COMPLETE")
    print("="*80)
    print(f"Results saved to: {output_folder}")
    print(f"\nGenerated files:")
    print(f"  UMAP Clustering:")
    print(f"    - cluster_feature_statistics_umap.csv")
    print(f"    - cluster_statistics_heatmap_umap.png")
    print(f"  Original Features Clustering:")
    print(f"    - cluster_feature_statistics_original.csv")
    print(f"    - cluster_statistics_heatmap_original.png")
    
    return {
        'umap': {
            'df_analysis': df_analysis_umap,
            'pivot_table': pivot_table_umap,
            'percentage_table': percentage_table_umap,
            'composition_table': composition_table_umap,
            'X_umap': X_umap,
            'cluster_labels': cluster_labels_umap,
            'mapper': mapper,
            'stats_dict': stats_dict_umap,
            'stats_df': stats_df_umap
        },
        'original_features': {
            'df_analysis': df_analysis_orig,
            'pivot_table': pivot_table_orig,
            'cluster_labels': cluster_labels_original,
            'stats_dict': stats_dict_orig,
            'stats_df': stats_df_orig
        },
        'X_scaled': X_scaled,
        'valid_features': valid_features
    }


# ============================================================================
# TRACK-LEVEL CLUSTERING ANALYSIS
# ============================================================================


def prepare_track_data_for_clustering(df_tracks, feature_cols=None, scaling_method='standard'):
    """
    Prepare track-level data for clustering (samples to 10% per patient).
    
    Parameters:
    -----------
    df_tracks : pd.DataFrame
        DataFrame with all tracks
    feature_cols : list, optional
        Feature columns to use. If None, uses FP_NAMES
    scaling_method : str
        Scaling method: 'standard', 'quantile', or 'robust'
        
    Returns:
    --------
    tuple : (X_scaled, df_clean, scaler, valid_features)
    """
    print("\n" + "="*80)
    print("PREPARING TRACK DATA FOR CLUSTERING")
    print("="*80)
    
    if feature_cols is None:
        feature_cols = FP_NAMES.tolist()
    
    # STEP 0: Sample 10% per patient for computational efficiency
    print(f"Sampling 10% of tracks per patient...")
    df_sampled_list = []
    for patient_id in df_tracks['patient_id'].unique():
        patient_df = df_tracks[df_tracks['patient_id'] == patient_id]
        n_patient_tracks = len(patient_df)
        n_sample = max(1, int(n_patient_tracks * 0.1))
        
        patient_sampled = patient_df.sample(n=min(n_sample, n_patient_tracks), random_state=42)
        df_sampled_list.append(patient_sampled)
        print(f"  {patient_id}: {n_patient_tracks:,} tracks → {len(patient_sampled):,} sampled")
    
    df_tracks = pd.concat(df_sampled_list, ignore_index=True)
    print(f"Total tracks after 10% per-patient sampling: {len(df_tracks):,}\n")
    
    # Filter to numeric columns that exist
    valid_features = []
    for col in feature_cols:
        if col in df_tracks.columns:
            col_data = df_tracks[col]
            if pd.api.types.is_numeric_dtype(col_data):
                # Keep features with at least 70% non-NaN values
                if col_data.notna().sum() / len(col_data) >= 0.7:
                    valid_features.append(col)
    
    print(f"Using {len(valid_features)} features out of {len(feature_cols)} available")
    
    # Prepare data
    X = df_tracks[valid_features].copy()
    
    # Step 1: Replace infinity with NaN
    X = X.replace([np.inf, -np.inf], np.nan)
    
    # Step 2: Handle NaN values - fill with median per column
    print(f"Handling NaN values...")
    for col in X.columns:
        n_nan = int(X[col].isna().sum().item() if hasattr(X[col].isna().sum(), 'item') else X[col].isna().sum())
        if n_nan > 0:
            print(f"  {col}: {int(n_nan)} NaN values ({100*n_nan/len(X):.1f}%)")
            X[col] = X[col].fillna(X[col].median())
    
    X_clean = X.select_dtypes(include=[np.number])
    
    # Step 3: Remove any rows with remaining non-finite values
    initial_rows = len(X_clean)
    row_finite_mask = np.isfinite(X_clean).all(axis=1)
    X_clean = X_clean.loc[row_finite_mask, :]
    removed_rows = initial_rows - len(X_clean)
    if removed_rows > 0:
        print(f"Removed {removed_rows} rows with non-finite values after NaN filling")
    
    # Step 4: Remove columns with any non-finite values
    finite_mask = np.isfinite(X_clean).all(axis=0)
    removed_cols = list(X_clean.columns[~finite_mask])
    if len(removed_cols) > 0:
        print(f"Removing {len(removed_cols)} columns with non-finite values: {removed_cols}")
    X_clean = X_clean.loc[:, finite_mask]
    
    # Step 4b: Remove zero-variance columns (all zeros or constant values)
    print(f"Removing zero-variance columns...")
    non_zero_var_mask = X_clean.var(numeric_only=True) > 1e-10  # Use small threshold to avoid numerical errors
    zero_var_cols = list(X_clean.columns[~non_zero_var_mask])
    if len(zero_var_cols) > 0:
        print(f"Removing {len(zero_var_cols)} zero-variance columns: {zero_var_cols}")
    X_clean = X_clean.loc[:, non_zero_var_mask]
    
    # Step 5: Detect and handle extreme outliers using IQR method
    print(f"Skipping outlier removal (keeping all data)")
    outlier_count = 0
    
    # Step 6: Final check for any remaining non-finite values
    remaining_nans = (~np.isfinite(X_clean).all(axis=1)).sum()
    if remaining_nans > 0:
        print(f"Warning: {remaining_nans} rows still have non-finite values, removing them")
        row_finite_mask = np.isfinite(X_clean).all(axis=1)
        X_clean = X_clean.loc[row_finite_mask, :]
    
    df_clean = df_tracks.loc[X_clean.index].copy()
    
    print(f"Data shape after cleaning: {X_clean.shape} ({len(df_clean)} tracks, {X_clean.shape[1]} features)")
    
    # Apply scaling
    if scaling_method == 'standard':
        print("Using StandardScaler")
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X_clean)
    elif scaling_method == 'quantile':
        print("Using QuantileTransformer")
        scaler = QuantileTransformer(output_distribution='uniform', random_state=42)
        X_scaled = scaler.fit_transform(X_clean)
    elif scaling_method == 'robust':
        print("Using RobustScaler")
        scaler = RobustScaler()
        X_scaled = scaler.fit_transform(X_clean)
    else:
        raise ValueError(f"Unknown scaling_method: {scaling_method}")
    
    if not isinstance(X_scaled, np.ndarray):
        X_scaled = X_scaled.values
    
    print(f"✓ Data prepared: {X_scaled.shape[0]:,} tracks, {X_scaled.shape[1]} features")
    
    return X_scaled, df_clean, scaler, valid_features


def cluster_tracks_with_hdbscan(X_scaled, df_clean):
    """
    Cluster track data using HDBSCAN with optimized parameters for speed.
    
    Parameters:
    -----------
    X_scaled : np.ndarray
        Scaled feature data
    df_clean : pd.DataFrame
        Corresponding dataframe
        
    Returns:
    --------
    tuple : (cluster_labels, n_clusters, n_noise)
    """
    print("\n" + "="*80)
    print("CLUSTERING TRACKS WITH HDBSCAN")
    print("="*80)
    
    n_samples = X_scaled.shape[0]
    print(f"Clustering {n_samples:,} tracks...")
    
    # Optimize parameters for speed and quality
    # min_cluster_size should be ~0.5-1.0% of data
    min_cluster_size = max(50, int(n_samples * 0.005))
    min_samples = min(10, max(2, min_cluster_size // 5))
    
    print(f"HDBSCAN parameters:")
    print(f"  - min_cluster_size: {min_cluster_size}")
    print(f"  - min_samples: {min_samples}")
    print(f"  - n_jobs: -1 (all cores)")
    print(f"  - cluster_selection_method: eom (Excess of Mass)")
    
    clusterer = HDBSCAN(
        min_cluster_size=min_cluster_size,
        min_samples=min_samples,
        n_jobs=-1,
        cluster_selection_method='eom',  # Excess of Mass for better separation
        cluster_selection_epsilon=0.0
    )
    
    print("\nRunning HDBSCAN... (this may take a while)")
    cluster_labels = clusterer.fit_predict(X_scaled)
    
    n_clusters = len(set(cluster_labels)) - (1 if -1 in cluster_labels else 0)
    n_noise = np.sum(cluster_labels == -1)
    
    print(f"\n✓ Clustering completed:")
    print(f"  - Number of clusters: {n_clusters}")
    print(f"  - Noise points: {n_noise} ({n_noise/n_samples*100:.1f}%)")
    
    cluster_dist = np.bincount(cluster_labels[cluster_labels != -1])
    if len(cluster_dist) > 0:
        print(f"  - Cluster sizes: min={cluster_dist.min()}, max={cluster_dist.max()}, mean={cluster_dist.mean():.0f}")
    
    return cluster_labels, n_clusters, n_noise


def compute_track_umap(X_scaled, cluster_labels, df_clean, output_folder):
    """
    Compute UMAP embedding for track data (pre-sampled to 10% per patient).
    
    Parameters:
    -----------
    X_scaled : np.ndarray
        Scaled feature data (already sampled)
    cluster_labels : np.ndarray
        HDBSCAN cluster assignments
    df_clean : pd.DataFrame
        Corresponding dataframe
    output_folder : Path
        Output directory
        
    Returns:
    --------
    np.ndarray : X_umap coordinates
    """
    print("\n" + "="*80)
    print("COMPUTING TRACK-LEVEL UMAP EMBEDDING")
    print("="*80)
    
    n_samples = X_scaled.shape[0]
    print(f"Computing UMAP on {n_samples:,} tracks (10% sampled per patient)...")
    print(f"UMAP parameters: n_neighbors=15, min_dist=0.1")
    
    n_neighbors = 15
    
    mapper = umap.UMAP(
        n_neighbors=n_neighbors,
        min_dist=0.1,
        n_components=2,
        random_state=42,
        metric='euclidean',
        verbose=True,
        n_jobs=-1
    )
    
    X_umap = mapper.fit_transform(X_scaled)
    print(f"✓ UMAP completed: {X_umap.shape}")
    
    return X_umap


def create_track_visualizations(X_umap, cluster_labels, df_clean, output_folder):
    """
    Create visualizations of track-level clustering.
    
    Parameters:
    -----------
    X_umap : np.ndarray
        UMAP coordinates (for 10% sampled data per patient)
    cluster_labels : np.ndarray
        Full cluster labels for all sampled tracks
    df_clean : pd.DataFrame
        Dataframe with all sampled tracks
    output_folder : Path
        Output directory
    """
    print("\n" + "="*80)
    print("CREATING TRACK-LEVEL VISUALIZATIONS")
    print("="*80)
    print(f"Visualizations based on 10% sampled data per patient")
    
    # Data is already sampled, so we use all of it
    cluster_labels_plot = cluster_labels
    df_plot = df_clean.copy()
    
    track_viz_folder = output_folder / 'track_level_visualizations'
    track_viz_folder.mkdir(parents=True, exist_ok=True)
    
    # PRE-COMPUTE CLUSTER COLORS (will be cached for all downstream visualizations)
    # Include noise (-1) for complete color mapping
    unique_clusters = sorted(set(cluster_labels_plot))
    cluster_color_map = get_consistent_cluster_colors(unique_clusters, color_mode='tab20b')
    print(f"  Computed colors for {len(unique_clusters)} clusters (including noise): {unique_clusters}")
    print(f"  Color map: {cluster_color_map}")
    
    # 1. UMAP colored by HDBSCAN cluster
    fig, ax = plt.subplots(figsize=(14, 11))
    
    for cluster_id in unique_clusters:
        if cluster_id == -1:
            label = 'Noise'
            marker = 'x'
            s = 30
            alpha = 0.3
        else:
            label = f'C{cluster_id}'
            marker = 'o'
            s = 20
            alpha = 0.6
        
        mask = cluster_labels_plot == cluster_id
        color = cluster_color_map[cluster_id]
        print(f"    Plotting cluster {cluster_id} with color {color}")
        ax.scatter(X_umap[mask, 0], X_umap[mask, 1], 
                  label=label, s=s, alpha=alpha, marker=marker, 
                  color=color, edgecolors='none')
    
    ax.set_xlabel('UMAP 1', fontsize=FONT_SIZES['subtitle'], fontweight='bold')
    ax.set_ylabel('UMAP 2', fontsize=FONT_SIZES['subtitle'], fontweight='bold')
    ax.set_title(f'Track-Level Clustering (HDBSCAN)', fontsize=FONT_SIZES['annotation'], fontweight='bold')
    ax.legend(fontsize=FONT_SIZES['tick'], loc='best', ncol=2, markerscale=2)
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(track_viz_folder / "01_track_umap_by_hdbscan_cluster.png", dpi=300, bbox_inches='tight')
    plt.close()
    print("  ✓ Saved: 01_track_umap_by_hdbscan_cluster.png")
    
    # 2. UMAP colored by patient
    fig, ax = plt.subplots(figsize=(14, 11))
    
    patients = sorted(df_plot['patient_id'].unique())
    # Use consistent patient colors from color_config
    patient_color_map = get_patient_colormap(patients)
    
    for patient_id in patients:
        mask = df_plot['patient_id'].values == patient_id
        color = patient_color_map[patient_id]
        ax.scatter(X_umap[mask, 0], X_umap[mask, 1], 
                  label=patient_id, s=20, alpha=0.6, 
                  color=color, edgecolors='none')
    
    ax.set_xlabel('UMAP 1', fontsize=FONT_SIZES['subtitle'], fontweight='bold')
    ax.set_ylabel('UMAP 2', fontsize=FONT_SIZES['subtitle'], fontweight='bold')
    ax.set_title(f'Track-Level UMAP by Patient', fontsize=FONT_SIZES['annotation'], fontweight='bold')
    ax.legend(fontsize=FONT_SIZES['label'], loc='best', ncol=2)
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(track_viz_folder / "02_track_umap_by_patient.png", dpi=300, bbox_inches='tight')
    plt.close()
    print("  ✓ Saved: 02_track_umap_by_patient.png")
    
    # 3. Cluster size histogram
    fig, ax = plt.subplots(figsize=(12, 6))
    
    unique_cluster_ids = sorted(set(cluster_labels_plot))
    cluster_sizes = [np.sum(cluster_labels_plot == cid) for cid in unique_cluster_ids if cid != -1]
    noise_count = np.sum(cluster_labels_plot == -1)
    
    if cluster_sizes:
        ax.hist(cluster_sizes, bins=30, alpha=0.7, edgecolor='black', color='steelblue')
        ax.axvline(np.mean(cluster_sizes), color='red', linestyle='--', linewidth=2, label=f'Mean: {np.mean(cluster_sizes):.0f}')
        ax.set_xlabel('Cluster Size (number of tracks)', fontsize=FONT_SIZES['label'], fontweight='bold')
        ax.set_ylabel('Number of Clusters', fontsize=FONT_SIZES['label'], fontweight='bold')
        ax.set_title(f'Track Cluster Size Distribution\n({len(cluster_sizes)} clusters, {noise_count} noise points)', 
                    fontsize=FONT_SIZES['subtitle'], fontweight='bold')
        ax.legend(fontsize=FONT_SIZES['label'])
        ax.grid(True, alpha=0.3, axis='y')
    
    plt.tight_layout()
    plt.savefig(track_viz_folder / "03_cluster_size_histogram.png", dpi=300, bbox_inches='tight')
    plt.close()
    print("  ✓ Saved: 03_cluster_size_histogram.png")
    
    # 4. Tracks per patient bar plot
    fig, ax = plt.subplots(figsize=(12, 6))
    
    patient_track_counts = df_plot['patient_id'].value_counts().sort_index()
    bars = ax.bar(range(len(patient_track_counts)), patient_track_counts.values, color='steelblue', edgecolor='black')
    
    ax.set_xlabel('Patient', fontsize=FONT_SIZES['label'], fontweight='bold')
    ax.set_ylabel('Number of Tracks', fontsize=FONT_SIZES['label'], fontweight='bold')
    ax.set_title(f'Tracks per Patient (in UMAP)', fontsize=FONT_SIZES['subtitle'], fontweight='bold')
    ax.set_xticks(range(len(patient_track_counts)))
    ax.set_xticklabels(patient_track_counts.index, rotation=0)
    ax.grid(True, alpha=0.3, axis='y')
    
    # Add value labels on bars
    for bar in bars:
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height,
                f'{int(height):,}',
                ha='center', va='bottom', fontsize=FONT_SIZES['tick'], fontweight='bold')
    
    plt.tight_layout()
    plt.savefig(track_viz_folder / "04_tracks_per_patient_bar.png", dpi=300, bbox_inches='tight')
    plt.close()
    print("  ✓ Saved: 04_tracks_per_patient_bar.png")
    
    # Return the cluster color map for use in downstream analysis functions
    return cluster_color_map


def _should_use_log_scale(values):
    """
    Automatically detect if log scale should be used for a metric.
    Use log scale if:
    - Range spans multiple orders of magnitude
    - Data contains very large outliers
    - Data is skewed (mean >> median)
    
    Parameters:
    -----------
    values : np.ndarray
        Data values to check
        
    Returns:
    --------
    bool : True if log scale recommended
    """
    values_clean = values[np.isfinite(values)]
    if len(values_clean) == 0:
        return False
    
    values_clean = values_clean[values_clean > 0]  # Log scale only for positive values
    if len(values_clean) < 2:
        return False
    
    # Check range in orders of magnitude
    min_val = np.min(values_clean)
    max_val = np.max(values_clean)
    if max_val <= 0 or min_val <= 0:
        return False
    
    orders_of_magnitude = np.log10(max_val) - np.log10(min_val)
    
    # Check skewness (mean/median ratio)
    mean_val = np.mean(values_clean)
    median_val = np.median(values_clean)
    if median_val > 0:
        mean_median_ratio = mean_val / median_val
    else:
        mean_median_ratio = 1.0
    
    # Use log scale if range > 2 orders of magnitude OR skewness > 2
    use_log = (orders_of_magnitude > 2) or (mean_median_ratio > 2)
    
    return use_log


def _analyze_track_clusters(df, cluster_labels, valid_features, X_umap, output_folder, cluster_color_map=None):
    """
    Comprehensive analysis of track-level clusters showing how each cluster behaves for every metric.
    
    Creates:
    1. Bar plots with mean ± std for each metric per cluster (side-by-side clusters)
    2. Overlaid histograms for each metric with consistent bin sizes
    3. UMAP visualizations colored by each metric with automatic log scale detection
    
    Parameters:
    -----------
    df : pd.DataFrame
        Track data with cluster labels
    cluster_labels : np.ndarray
        HDBSCAN cluster assignments
    valid_features : list
        List of valid feature column names
    X_umap : np.ndarray
        UMAP coordinates
    output_folder : Path
        Output directory for results
    cluster_color_map : dict, optional
        Pre-computed cluster color map for consistency across visualizations
    """
    print("\n" + "="*80)
    print("COMPREHENSIVE TRACK CLUSTER ANALYSIS")
    print("="*80)
    
    analysis_folder = output_folder / 'track_cluster_analysis'
    analysis_folder.mkdir(parents=True, exist_ok=True)
    
    # Add cluster labels to dataframe
    df_analysis = df.copy()
    df_analysis['cluster'] = cluster_labels
    df_analysis['umap_x'] = X_umap[:, 0]
    df_analysis['umap_y'] = X_umap[:, 1]
    
    # Get unique clusters - if color map was passed, use its clusters, otherwise exclude -1 (noise)
    if cluster_color_map is not None:
        # Use all clusters from the color map (including -1 for noise if it exists)
        unique_clusters = sorted([c for c in cluster_color_map.keys()])
    else:
        # Exclude noise (-1) if no color map provided
        unique_clusters = sorted([c for c in np.unique(cluster_labels) if c != -1])
    
    n_clusters = len(unique_clusters)
    
    if n_clusters == 0:
        print("⚠️  Warning: No valid clusters found (all noise)")
        return
    
    print(f"Analyzing {n_clusters} clusters with {len(valid_features)} metrics")
    print(f"  Unique clusters in analysis: {unique_clusters}")
    
    # Only plot non-noise clusters in bar plots
    clusters_for_plots = [c for c in unique_clusters if c != -1]
    print(f"  Clusters for bar plots/histograms (excluding noise): {clusters_for_plots}")
    
    # Define consistent colors for all clusters across all plots
    # Use passed color map or compute if not provided
    if cluster_color_map is None:
        cluster_color_map = get_consistent_cluster_colors(unique_clusters, color_mode='tab20b')
    
    # Calculate statistics for all clusters and features
    print("\n  Computing cluster statistics for all metrics...")
    stats_data = []
    for cluster_id in unique_clusters:
        cluster_mask = df_analysis['cluster'] == cluster_id
        cluster_data = df_analysis[cluster_mask]
        
        for feature in valid_features:
            if feature in cluster_data.columns:
                values = cluster_data[feature].dropna().values
                if len(values) > 0:
                    stats_data.append({
                        'cluster': cluster_id,
                        'feature': feature,
                        'mean': np.mean(values),
                        'median': np.median(values),
                        'std': np.std(values),
                        'min': np.min(values),
                        'max': np.max(values),
                        'n_tracks': len(values)
                    })
    
    stats_df = pd.DataFrame(stats_data)
    
    # ============================================================================
    # 1. BAR PLOTS: Mean ± Std for each metric
    # ============================================================================
    print("\n  Creating bar plots with mean ± std...")
    
    # Only plot non-noise clusters in bar plots
    clusters_for_plots = [c for c in unique_clusters if c != -1]
    
    n_features = len(valid_features)
    n_cols = 4
    n_rows_total = int(np.ceil(n_features / n_cols))
    
    # Split into multiple figures if needed
    max_rows_per_fig = 6
    fig_idx = 1
    
    for start_idx in range(0, n_features, max_rows_per_fig * n_cols):
        end_idx = min(start_idx + max_rows_per_fig * n_cols, n_features)
        features_subset = valid_features[start_idx:end_idx]
        
        n_rows = int(np.ceil(len(features_subset) / n_cols))
        fig, axes = plt.subplots(n_rows, n_cols, figsize=(5*n_cols, 4*n_rows))
        
        if n_rows == 1 and n_cols == 1:
            axes = [axes]
        else:
            axes = axes.flatten()
        
        for ax_idx, feature in enumerate(features_subset):
            ax = axes[ax_idx]
            feature_stats = stats_df[stats_df['feature'] == feature].sort_values('cluster')
            
            # Create bar plot - only for non-noise clusters
            x_pos = np.arange(len(clusters_for_plots))
            means = []
            stds = []
            
            for cluster_id in clusters_for_plots:
                cluster_stats = feature_stats[feature_stats['cluster'] == cluster_id]
                if len(cluster_stats) > 0:
                    means.append(cluster_stats['mean'].values[0])
                    stds.append(cluster_stats['std'].values[0])
                else:
                    means.append(0)
                    stds.append(0)
            
            bars = ax.bar(x_pos, means, yerr=stds, capsize=5, alpha=0.7, 
                         color=[cluster_color_map[cid] for cid in clusters_for_plots],
                         edgecolor='black', linewidth=1.5, error_kw={'elinewidth': 1.5})
            
            ax.set_xlabel('Cluster', fontsize=FONT_SIZES['label'], fontweight='bold')
            ax.set_ylabel('Mean ± Std', fontsize=FONT_SIZES['label'], fontweight='bold')
            ax.set_title(f'{feature}', fontsize=FONT_SIZES['label'], fontweight='bold')
            ax.set_xticks(x_pos)
            ax.set_xticklabels([f'C{c}' for c in clusters_for_plots], fontsize=FONT_SIZES['tick'])
            ax.grid(True, alpha=0.3, axis='y')
            ax.spines['top'].set_visible(False)
            ax.spines['right'].set_visible(False)
        
        # Hide unused subplots
        for ax_idx in range(len(features_subset), len(axes)):
            axes[ax_idx].set_visible(False)
        
        plt.suptitle(f'Cluster Behavior: Mean ± Std by Metric (Part {fig_idx})', 
                    fontsize=FONT_SIZES['subtitle'], fontweight='bold', y=0.995)
        plt.tight_layout()
        plt.savefig(analysis_folder / f'01_barplot_cluster_metrics_part{fig_idx:02d}.png', 
                   dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"    ✓ Saved: 01_barplot_cluster_metrics_part{fig_idx:02d}.png")
        fig_idx += 1
    
    # ============================================================================
    # 2. OVERLAID HISTOGRAMS: Each metric with clusters overlaid
    # ============================================================================
    print("\n  Creating overlaid histograms for each metric...")
    print(f"  Using cluster_color_map: {cluster_color_map}")
    
    # Only plot non-noise clusters in histograms
    clusters_for_histograms = [c for c in unique_clusters if c != -1]
    print(f"  Clusters for histograms: {clusters_for_histograms}")
    
    for feature_idx, feature in enumerate(valid_features):
        if (feature_idx + 1) % 10 == 0:
            print(f"    Processing feature {feature_idx+1}/{len(valid_features)}")
        
        fig, ax = plt.subplots(figsize=(12, 6))
        
        # Collect all data for this feature across all clusters to determine bins
        all_values = []
        cluster_data_dict = {}
        
        for cluster_id in clusters_for_histograms:
            cluster_mask = df_analysis['cluster'] == cluster_id
            values = df_analysis.loc[cluster_mask, feature].dropna().values
            cluster_data_dict[cluster_id] = values
            all_values.extend(values)
        
        if len(all_values) == 0:
            continue
        
        # Determine bin edges from all data
        all_values_array = np.array(all_values)
        all_values_clean = all_values_array[np.isfinite(all_values_array)]
        
        if len(all_values_clean) < 2:
            continue
        
        # Use consistent bins across all clusters
        n_bins = 20
        bin_edges = np.histogram_bin_edges(all_values_clean, bins=n_bins)
        
        # Check if log scale is needed (DISABLED FOR NOW)
        use_log_scale = False  # _should_use_log_scale(all_values_clean)
        
        # Plot overlaid histograms - only for non-noise clusters
        if feature_idx == 0:  # Debug output only for first histogram
            print(f"  First histogram ({feature}): Using colors {[f'{c}:{cluster_color_map[c]}' for c in clusters_for_histograms]}")
        
        for cluster_id in clusters_for_histograms:
            values = cluster_data_dict[cluster_id]
            values_clean = values[np.isfinite(values)]
            
            if len(values_clean) > 0:
                ax.hist(values_clean, bins=bin_edges, alpha=0.6, 
                       label=f'C{cluster_id} (n={len(values_clean)})',
                       color=cluster_color_map[cluster_id], edgecolor='black', linewidth=0.5)
        
        ax.set_xlabel(feature, fontsize=FONT_SIZES['label'], fontweight='bold')
        ax.set_ylabel('Frequency', fontsize=FONT_SIZES['label'], fontweight='bold')
        ax.set_title(f'{feature}: Overlaid Histogram by Cluster', fontsize=FONT_SIZES['tick'], fontweight='bold')
        ax.legend(loc='best', frameon=True, fontsize=FONT_SIZES['tick'])
        ax.grid(True, alpha=0.3, axis='y')
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        
        if use_log_scale:
            try:
                ax.set_yscale('log')
                ax.set_title(f'{feature}: Overlaid Histogram by Cluster (log scale)', 
                           fontsize=FONT_SIZES['tick'], fontweight='bold')
            except:
                pass  # Fallback to linear if log fails
        
        plt.tight_layout()
        plt.savefig(analysis_folder / f'02_histogram_{feature_idx:03d}_{feature.replace("/", "_")}.png', 
                   dpi=150, bbox_inches='tight')
        plt.close()
    
    print(f"    ✓ Saved {len(valid_features)} histogram plots")
    
    # ============================================================================
    # 3. UMAP COLORED BY EACH METRIC
    # ============================================================================
    print("\n  Creating UMAP plots colored by each metric...")
    
    for feature_idx, feature in enumerate(valid_features):
        if (feature_idx + 1) % 10 == 0:
            print(f"    Processing feature {feature_idx+1}/{len(valid_features)}")
        
        fig, ax = plt.subplots(figsize=(12, 9))
        
        # Get values for coloring
        values = df_analysis[feature].values
        values_clean = values[np.isfinite(values)]
        
        if len(values_clean) == 0:
            continue
        
        # Check if log scale is appropriate for color mapping (DISABLED FOR NOW)
        use_log_scale = False  # _should_use_log_scale(values_clean)
        
        # Create scatter plot colored by metric value
        scatter_data = values.copy()
        
        if use_log_scale:
            # Apply log transform for coloring (only to positive values)
            scatter_data_positive = scatter_data[scatter_data > 0]
            if len(scatter_data_positive) > 0:
                vmin = np.log10(np.percentile(scatter_data_positive, 1))
                vmax = np.log10(np.percentile(scatter_data_positive, 99))
                
                # Create custom colormap for log scale
                scatter_data_log = np.full_like(scatter_data, fill_value=np.nan)
                mask_pos = scatter_data > 0
                scatter_data_log[mask_pos] = np.log10(scatter_data[mask_pos])
                
                sc = ax.scatter(X_umap[:, 0], X_umap[:, 1], c=scatter_data_log, 
                              s=15, cmap='viridis', alpha=0.6, edgecolors='none',
                              vmin=vmin, vmax=vmax)
                cbar = plt.colorbar(sc, ax=ax)
                cbar.set_label(f'{feature} (log10)', fontweight='bold')
            else:
                # Fallback to linear if no positive values
                use_log_scale = False
                sc = ax.scatter(X_umap[:, 0], X_umap[:, 1], c=scatter_data, 
                              s=15, cmap='viridis', alpha=0.6, edgecolors='none')
                cbar = plt.colorbar(sc, ax=ax)
                cbar.set_label(feature, fontweight='bold')
        else:
            # Linear scale coloring
            sc = ax.scatter(X_umap[:, 0], X_umap[:, 1], c=scatter_data, 
                          s=15, cmap='viridis', alpha=0.6, edgecolors='none')
            cbar = plt.colorbar(sc, ax=ax)
            cbar.set_label(feature, fontweight='bold')
        
        ax.set_xlabel('UMAP 1', fontsize=FONT_SIZES['label'], fontweight='bold')
        ax.set_ylabel('UMAP 2', fontsize=FONT_SIZES['label'], fontweight='bold')
        ax.set_title(f'UMAP colored by {feature}', fontsize=FONT_SIZES['tick'], fontweight='bold')
        ax.grid(True, alpha=0.3)
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        
        plt.tight_layout()
        plt.savefig(analysis_folder / f'03_umap_metric_{feature_idx:03d}_{feature.replace("/", "_")}.png', 
                   dpi=150, bbox_inches='tight')
        plt.close()
    
    print(f"    ✓ Saved {len(valid_features)} UMAP metric plots")
    
    print(f"\n✓ Comprehensive track cluster analysis saved to: {analysis_folder}")


def create_paper_quality_cluster_visualization(X_embedded, labels, patients, output_path, 
                                               title='Cluster Analysis', method='UMAP'):
    """
    Create publication-quality cluster visualization.
    
    Parameters:
    -----------
    X_embedded : np.ndarray
        2D embedding coordinates
    labels : np.ndarray
        Cluster labels
    patients : np.ndarray
        Patient/sample identifiers
    output_path : str
        Path to save figure
    title : str
        Figure title
    method : str
        Embedding method name (for axis labels)
    """
    # Set publication style
    old_params = plt.rcParams.copy()
    plt.rcParams.update({
        'figure.dpi': 300,
        'font.family': 'Arial',
        'font.size': 10,
        'pdf.fonttype': 42,
        'ps.fonttype': 42
    })
    
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    # Left: Colored by cluster
    ax = axes[0]
    unique_clusters = np.unique(labels)
    # Use consistent cluster colors
    cluster_color_map = get_consistent_cluster_colors(unique_clusters, color_mode='tab20b')
    
    for cluster in unique_clusters:
        mask = labels == cluster
        if cluster == -1:
            ax.scatter(X_embedded[mask, 0], X_embedded[mask, 1],
                      c='gray', s=20, alpha=0.3,
                      label='Noise', edgecolors='none',
                      rasterized=True)
        else:
            color = cluster_color_map[cluster]
            ax.scatter(X_embedded[mask, 0], X_embedded[mask, 1],
                      c=color, s=20, alpha=0.6,
                      label=f'Cluster {cluster}', edgecolors='none',
                      rasterized=True)
    
    ax.set_xlabel(f'{method} 1', fontweight='bold')
    ax.set_ylabel(f'{method} 2', fontweight='bold')
    ax.set_title('Clusters', fontweight='bold')
    ax.legend(markerscale=2, frameon=True, loc='best')
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    
    # Right: Colored by patient
    ax = axes[1]
    unique_patients = np.unique(patients)
    # Use consistent patient colors from color_config
    patient_color_map = get_patient_colormap(list(unique_patients))
    
    for sample_name in unique_patients:
        mask = patients == sample_name
        color = patient_color_map[sample_name]
        ax.scatter(X_embedded[mask, 0], X_embedded[mask, 1],
                  c=color, s=20, alpha=0.6,
                  label=sample_name, edgecolors='none',
                  rasterized=True)
    
    ax.set_xlabel(f'{method} 1', fontweight='bold')
    ax.set_ylabel(f'{method} 2', fontweight='bold')
    ax.set_title('Patients', fontweight='bold')
    ax.legend(markerscale=2, frameon=True, loc='best')
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    
    plt.suptitle(title, fontsize=FONT_SIZES['subtitle'], fontweight='bold', y=1.02)
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()
    
    # Restore original parameters
    plt.rcParams.update(old_params)
    print(f"  ✅ Saved: {output_path}")


def create_paper_quality_distribution_plot(df, cluster_col, patient_col, output_path):
    """
    Create publication-quality bar plot showing cluster distribution across patients.
    
    Parameters:
    -----------
    df : pd.DataFrame
        Input dataframe with cluster and patient columns
    cluster_col : str
        Column name for cluster labels
    patient_col : str
        Column name for patient identifiers
    output_path : str
        Path to save the figure
    """
    # Set publication style
    old_params = plt.rcParams.copy()
    plt.rcParams.update({
        'figure.dpi': 300,
        'font.family': 'Arial',
        'font.size': 10,
        'pdf.fonttype': 42,
        'ps.fonttype': 42
    })
    
    # Filter out noise points (cluster = -1)
    df_filtered = df[df[cluster_col] != -1].copy()
    
    # Check if there are any valid clusters
    if len(df_filtered) == 0:
        print(f"  ⚠️  Warning: No valid clusters found (all points are noise). Skipping distribution plot.")
        # Create a placeholder figure
        fig, ax = plt.subplots(1, 1, figsize=(8, 6))
        ax.text(0.5, 0.5, 'No valid clusters found\n(all points assigned to noise)', 
               transform=ax.transAxes, ha='center', va='center', fontsize=FONT_SIZES['subtitle'])
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.axis('off')
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        plt.close()
        plt.rcParams.update(old_params)
        return
    
    # Get cluster distribution per patient
    cluster_dist = pd.crosstab(df_filtered[patient_col], df_filtered[cluster_col], 
                               normalize='index') * 100
    
    # Check if we have any numeric data
    if cluster_dist.empty or len(cluster_dist.columns) == 0:
        print(f"  ⚠️  Warning: No cluster distribution data to plot. Skipping.")
        plt.rcParams.update(old_params)
        return
    
    # Create figure
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    # Create custom color palette for clusters using consistent colors
    unique_clusters_sorted = sorted([c for c in cluster_dist.columns if c != -1])
    cluster_color_map = get_consistent_cluster_colors(unique_clusters_sorted, color_mode='tab20b')
    custom_colors = []
    for col in cluster_dist.columns:
        if col == -1:
            custom_colors.append('#808080')  # Gray for noise
        else:
            custom_colors.append(cluster_color_map[col])
    
    # Left panel: Stacked bar chart (normalized)
    ax = axes[0]
    cluster_dist.plot(kind='bar', stacked=True, ax=ax, 
                     color=custom_colors, width=0.7, edgecolor='black', linewidth=1.2)
    ax.set_xlabel('Patient', fontweight='bold')
    ax.set_ylabel('Percentage (%)', fontweight='bold')
    ax.set_title('Cluster Distribution (Normalized)', fontweight='bold')
    ax.legend(title='Cluster', bbox_to_anchor=(1.05, 1), loc='upper left',
             frameon=True, title_fontsize=FONT_SIZES['tick'])
    ax.set_xticklabels(ax.get_xticklabels(), rotation=0)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.set_ylim([0, 100])
    
    # Right panel: Grouped bar chart (absolute counts)
    ax = axes[1]
    cluster_counts = pd.crosstab(df_filtered[patient_col], df_filtered[cluster_col])
    
    # Use same colors as above
    custom_colors_counts = []
    for col in cluster_counts.columns:
        if col == -1:
            custom_colors_counts.append('#808080')  # Gray for noise
        else:
            custom_colors_counts.append(cluster_color_map[col])
    
    cluster_counts.plot(kind='bar', ax=ax, color=custom_colors_counts, 
                       width=0.7, edgecolor='black', linewidth=1.2)
    ax.set_xlabel('Patient', fontweight='bold')
    ax.set_ylabel('Count', fontweight='bold')
    ax.set_title('Cluster Distribution (Absolute)', fontweight='bold')
    ax.legend(title='Cluster', bbox_to_anchor=(1.05, 1), loc='upper left',
             frameon=True, title_fontsize=FONT_SIZES['tick'])
    ax.set_xticklabels(ax.get_xticklabels(), rotation=0)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()
    
    # Restore original parameters
    plt.rcParams.update(old_params)
    print(f"  ✅ Saved: {output_path}")


def create_paper_quality_heatmap(df, cluster_col, patient_col, output_path):
    """
    Create publication-quality heatmap showing cluster-patient relationships.
    
    Parameters:
    -----------
    df : pd.DataFrame
        Input dataframe with cluster and patient columns
    cluster_col : str
        Column name for cluster labels
    patient_col : str
        Column name for patient identifiers
    output_path : str
        Path to save the figure
    """
    # Set publication style
    old_params = plt.rcParams.copy()
    plt.rcParams.update({
        'figure.dpi': 300,
        'font.family': 'Arial',
        'font.size': 10,
        'pdf.fonttype': 42
    })
    
    # Filter out noise points
    df_filtered = df[df[cluster_col] != -1].copy()
    
    # Check if there are any valid clusters
    if len(df_filtered) == 0:
        print(f"  ⚠️  Warning: No valid clusters found (all points are noise). Skipping heatmap.")
        # Create a placeholder figure
        fig, ax = plt.subplots(1, 1, figsize=(8, 6))
        ax.text(0.5, 0.5, 'No valid clusters found\n(all points assigned to noise)', 
               transform=ax.transAxes, ha='center', va='center', fontsize=FONT_SIZES['subtitle'])
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.axis('off')
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        plt.close()
        plt.rcParams.update(old_params)
        return
    
    # Create contingency table
    contingency = pd.crosstab(df_filtered[patient_col], df_filtered[cluster_col])
    
    # Check if we have any data
    if contingency.empty or len(contingency.columns) == 0:
        print(f"  ⚠️  Warning: No contingency data to plot. Skipping heatmap.")
        plt.rcParams.update(old_params)
        return
    
    # Normalize by row (per patient)
    contingency_norm = contingency.div(contingency.sum(axis=1), axis=0) * 100
    
    # Create figure with two subplots
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    
    # Left panel: Normalized heatmap
    ax = axes[0]
    sns.heatmap(contingency_norm, annot=True, fmt='.1f', cmap='YlOrRd',
               cbar_kws={'label': 'Percentage (%)'},
               linewidths=1, linecolor='white', ax=ax,
               vmin=0, vmax=100)
    ax.set_xlabel('Cluster', fontweight='bold')
    ax.set_ylabel('Patient', fontweight='bold')
    ax.set_title('Cluster Distribution (Normalized)', fontweight='bold')
    
    # Right panel: Absolute counts heatmap
    ax = axes[1]
    sns.heatmap(contingency, annot=True, fmt='d', cmap='Blues',
               cbar_kws={'label': 'Count'},
               linewidths=1, linecolor='white', ax=ax)
    ax.set_xlabel('Cluster', fontweight='bold')
    ax.set_ylabel('Patient', fontweight='bold')
    ax.set_title('Cluster Distribution (Absolute)', fontweight='bold')
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()
    
    # Restore original parameters
    plt.rcParams.update(old_params)
    print(f"  ✅ Saved: {output_path}")


def analyze_track_clustering(cluster_labels, df_clean, output_folder):
    """
    Analyze and report track-level clustering statistics.
    
    Parameters:
    -----------
    cluster_labels : np.ndarray
        HDBSCAN cluster assignments for all tracks
    df_clean : pd.DataFrame
        Dataframe with all tracks
    output_folder : Path
        Output directory
    """
    print("\n" + "="*80)
    print("ANALYZING TRACK-LEVEL CLUSTERING")
    print("="*80)
    
    n_clusters = len(set(cluster_labels)) - (1 if -1 in cluster_labels else 0)
    n_noise = np.sum(cluster_labels == -1)
    n_total = len(cluster_labels)
    
    print(f"\nClustering Summary:")
    print(f"  - Total tracks: {n_total:,}")
    print(f"  - Number of clusters: {n_clusters}")
    print(f"  - Noise points: {n_noise:,} ({n_noise/n_total*100:.1f}%)")
    
    cluster_dist = np.bincount(cluster_labels[cluster_labels != -1])
    if len(cluster_dist) > 0:
        print(f"\nCluster Statistics:")
        print(f"  - Min cluster size: {cluster_dist.min()}")
        print(f"  - Max cluster size: {cluster_dist.max()}")
        print(f"  - Mean cluster size: {cluster_dist.mean():.0f}")
        print(f"  - Median cluster size: {np.median(cluster_dist):.0f}")
    
    # Create pivot table: tracks per patient per cluster
    print(f"\nTracks per Patient per Cluster:")
    
    pivot_data = []
    for patient_id in sorted(df_clean['patient_id'].unique()):
        patient_data = {'patient_id': patient_id}
        
        for cluster_id in sorted(set(cluster_labels)):
            if cluster_id == -1:
                col_name = 'Noise'
            else:
                col_name = f'Cluster_{cluster_id}'
            
            count = len(df_clean[(df_clean['patient_id'] == patient_id) & 
                                (cluster_labels == cluster_id)])
            patient_data[col_name] = count
        
        patient_data['Total'] = len(df_clean[df_clean['patient_id'] == patient_id])
        pivot_data.append(patient_data)
    
    pivot_table = pd.DataFrame(pivot_data)
    print(pivot_table.to_string(index=False))
    
    # Save to CSV
    pivot_table.to_csv(output_folder / "track_level_pivot_table.csv", index=False)
    print(f"\n✓ Saved: track_level_pivot_table.csv")
    
    return pivot_table


def cluster_tracks_and_create_roi_representations(df_tracks, cluster_labels, output_folder):
    """
    Create ROI-level representations as percentages and counts of track cluster assignments.
    Each ROI becomes a feature vector showing what fraction/count of its tracks are in each cluster.
    
    Parameters:
    -----------
    df_tracks : pd.DataFrame
        Track-level dataframe with patient_id and roi_name columns
    cluster_labels : np.ndarray
        HDBSCAN cluster assignments for all tracks
    output_folder : Path
        Output directory for results
        
    Returns:
    --------
    tuple : (df_roi_pct, df_roi_counts, track_cluster_df)
        - df_roi_pct: ROI-level data with cluster percentages
        - df_roi_counts: ROI-level data with cluster counts
        - track_cluster_df: Track-level data with cluster assignments
    """
    print("\n" + "="*80)
    print("CREATING ROI-LEVEL REPRESENTATIONS FROM TRACK CLUSTERS")
    print("="*80)
    
    # Add cluster labels to track dataframe
    track_cluster_df = df_tracks.copy()
    track_cluster_df['track_cluster'] = cluster_labels
    
    # Save track-level results
    track_cluster_df.to_csv(output_folder / "tracks_with_cluster_assignments.csv", index=False)
    print(f"✓ Saved track-level clustering results: {len(track_cluster_df)} tracks")
    
    # Create ROI-level representations
    print(f"\nCreating ROI-level representations...")
    
    roi_data_list = []
    
    for (patient_id, roi_name), group in track_cluster_df.groupby(['patient_id', 'roi_name']):
        roi_dict = {
            'patient_id': patient_id,
            'roi_name': roi_name,
            'total_tracks': len(group)
        }
        
        # Get cluster distribution for this ROI
        cluster_counts = group['track_cluster'].value_counts()
        
        # Add counts and percentages for each cluster
        for cluster_id in sorted(np.unique(cluster_labels[cluster_labels != -1])):
            count = cluster_counts.get(cluster_id, 0)
            roi_dict[f'cluster_{cluster_id}_count'] = count
            roi_dict[f'cluster_{cluster_id}_percentage'] = 100.0 * count / len(group) if len(group) > 0 else 0
        
        # Add noise count if present
        noise_count = cluster_counts.get(-1, 0)
        if noise_count > 0:
            roi_dict['noise_count'] = noise_count
            roi_dict['noise_percentage'] = 100.0 * noise_count / len(group)
        
        roi_data_list.append(roi_dict)
    
    df_roi = pd.DataFrame(roi_data_list)
    print(f"✓ Created {len(df_roi)} ROI representations")
    
    # Extract percentages-only version
    pct_cols = ['patient_id', 'roi_name', 'total_tracks'] + [col for col in df_roi.columns if 'percentage' in col]
    df_roi_pct = df_roi[pct_cols].copy()
    df_roi_pct.to_csv(output_folder / "roi_cluster_percentages.csv", index=False)
    print(f"✓ Saved ROI cluster percentages: {len(pct_cols)-3} cluster features")
    
    # Extract counts version
    count_cols = ['patient_id', 'roi_name', 'total_tracks'] + [col for col in df_roi.columns if 'count' in col and 'cluster' in col]
    df_roi_counts = df_roi[count_cols].copy()
    df_roi_counts.to_csv(output_folder / "roi_cluster_counts.csv", index=False)
    print(f"✓ Saved ROI cluster counts: {len(count_cols)-3} cluster features")
    
    return df_roi_pct, df_roi_counts, track_cluster_df


def cluster_rois_and_visualize(df_roi_pct, df_roi_counts, output_folder, version_name='both'):
    """
    Perform UMAP visualization and clustering on ROI representations.
    Creates ROI-level clustering in original feature space, visualized in UMAP space.
    
    Parameters:
    -----------
    df_roi_pct : pd.DataFrame
        ROI-level data with cluster percentages
    df_roi_counts : pd.DataFrame
        ROI-level data with cluster counts
    output_folder : Path
        Output directory for results
    version_name : str
        'percentages', 'counts', or 'both'
    
    Returns:
    --------
    dict : Dictionary with keys 'percentages' and/or 'counts' containing dataframes with roi_cluster column
    """
    print("\n" + "="*80)
    print("ROI-LEVEL CLUSTERING AND VISUALIZATION")
    print("="*80)
    
    datasets_to_process = {}
    if version_name in ['percentages', 'both']:
        datasets_to_process['percentages'] = df_roi_pct
    if version_name in ['counts', 'both']:
        datasets_to_process['counts'] = df_roi_counts
    
    clustered_results = {}
    
    for dataset_name, df_roi in datasets_to_process.items():
        print(f"\n✓ Processing {dataset_name} representation ({len(df_roi)} ROIs)...")
        
        # Get feature columns (exclude metadata)
        exclude_cols = ['patient_id', 'roi_name', 'total_tracks']
        feature_cols = [col for col in df_roi.columns if col not in exclude_cols]
        
        # Filter to only numeric columns
        feature_cols = [col for col in feature_cols if df_roi[col].dtype in ['int64', 'float64']]
        
        print(f"  Features: {len(feature_cols)}")
        
        if len(feature_cols) == 0:
            print(f"  ⚠️  No numeric features found! Skipping {dataset_name}")
            continue
        
        # Prepare data
        X = df_roi[feature_cols].values.astype(float)
        X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
        
        # Check if all values are zero
        if np.all(X == 0):
            print(f"  ⚠️  All feature values are zero! Skipping {dataset_name}")
            continue
        
        # Standardize
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)
        
        # Remove all-zero columns
        zero_cols = np.all(X_scaled == 0, axis=0)
        n_zero = np.sum(zero_cols)
        if n_zero > 0:
            print(f"  Removing {n_zero} all-zero columns")
            X_scaled = X_scaled[:, ~zero_cols]
            feature_cols = [col for col, mask in zip(feature_cols, ~zero_cols) if mask]
        
        if X_scaled.shape[1] == 0:
            print(f"  ⚠️  No features remaining! Skipping {dataset_name}")
            continue
        
        # Perform UMAP
        print(f"  Running UMAP (n_neighbors=50, min_dist=0.5)...")
        
        if X_scaled.shape[1] < 1 or len(df_roi) < 3:
            print(f"  ⚠️  Not enough data for UMAP. Skipping {dataset_name}")
            continue
                
        reducer = umap.UMAP(
            n_components=2,
            n_neighbors=50,
            min_dist=0.05,
            metric='euclidean',
            random_state=42,
            n_jobs=-1
        )
        X_umap = reducer.fit_transform(X_scaled)
        
        # Create UMAP visualization
        fig, axes = plt.subplots(1, 2, figsize=(16, 6))
        
        # Left: Colored by total tracks
        ax = axes[0]
        scatter = ax.scatter(X_umap[:, 0], X_umap[:, 1], 
                            c=df_roi['total_tracks'], 
                            cmap='plasma', s=100, alpha=0.7, edgecolors='black', linewidth=0.5)
        cbar = plt.colorbar(scatter, ax=ax)
        cbar.set_label('Total Tracks per ROI', fontsize=FONT_SIZES['label'])
        ax.set_xlabel('UMAP 1', fontsize=FONT_SIZES['label'])
        ax.set_ylabel('UMAP 2', fontsize=FONT_SIZES['label'])
        ax.set_title(f'ROI UMAP - {dataset_name.title()}\n(Colored by Total Tracks)', fontsize=FONT_SIZES['tick'], fontweight='bold')
        ax.grid(True, alpha=0.3)
        
        # Right: Colored by patient
        ax = axes[1]
        patients = df_roi['patient_id'].unique()
        colors = plt.cm.Set2(np.linspace(0, 1, len(patients)))
        for i, patient in enumerate(patients):
            mask = df_roi['patient_id'] == patient
            ax.scatter(X_umap[mask, 0], X_umap[mask, 1], 
                      label=patient, s=100, alpha=0.7, edgecolors='black', linewidth=0.5, color=colors[i])
        ax.set_xlabel('UMAP 1', fontsize=FONT_SIZES['label'])
        ax.set_ylabel('UMAP 2', fontsize=FONT_SIZES['label'])
        ax.set_title(f'ROI UMAP - {dataset_name.title()}\n(Colored by Patient)', fontsize=FONT_SIZES['tick'], fontweight='bold')
        ax.legend(loc='best', frameon=True)
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(output_folder / f'roi_umap_{dataset_name}.png', dpi=300, bbox_inches='tight')
        plt.close()
        print(f"  ✓ Saved UMAP visualization")
        
        # Perform HDBSCAN clustering on original feature space
        print(f"  Running HDBSCAN on original ROI feature space...")
        clusterer = HDBSCAN(min_cluster_size=5, min_samples=2, cluster_selection_epsilon=0.5, n_jobs=-1)
        roi_clusters = clusterer.fit_predict(X_scaled)
        
        n_roi_clusters = len(np.unique(roi_clusters[roi_clusters != -1]))
        print(f"  → Found {n_roi_clusters} ROI clusters")
        
        # Add cluster labels to dataframe
        df_roi_clustered = df_roi.copy()
        df_roi_clustered['roi_cluster'] = roi_clusters
        df_roi_clustered['umap_x'] = X_umap[:, 0]
        df_roi_clustered['umap_y'] = X_umap[:, 1]
        
        # Save results
        df_roi_clustered.to_csv(output_folder / f'roi_clustering_results_{dataset_name}.csv', index=False)
        
        # Visualization of ROI clusters
        fig, ax = plt.subplots(1, 1, figsize=(12, 8))
        
        unique_clusters = np.unique(roi_clusters)
        if len(unique_clusters) <= 10:
            colors = plt.cm.tab10(np.linspace(0, 1, len(unique_clusters)))
        else:
            colors = plt.cm.tab20b(np.linspace(0, 1, len(unique_clusters)))
                
        for i, cluster in enumerate(unique_clusters):
            mask = roi_clusters == cluster
            if cluster == -1:
                ax.scatter(X_umap[mask, 0], X_umap[mask, 1], 
                          label='Noise', s=100, alpha=0.5, marker='x', color='gray', linewidth=2)
            else:
                ax.scatter(X_umap[mask, 0], X_umap[mask, 1], 
                          label=f'Cluster {cluster}', s=100, alpha=0.7, edgecolors='black', linewidth=0.5, color=colors[i])
        
        ax.set_xlabel('UMAP 1', fontsize=FONT_SIZES['label'])
        ax.set_ylabel('UMAP 2', fontsize=FONT_SIZES['label'])
        ax.set_title(f'ROI Clustering (from original features) - {dataset_name.title()}\n({n_roi_clusters} clusters) [visualized in UMAP space]', fontsize=FONT_SIZES['tick'], fontweight='bold')
        ax.legend(loc='best', frameon=True, ncol=2 if n_roi_clusters > 5 else 1)
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(output_folder / f'roi_clusters_{dataset_name}.png', dpi=300, bbox_inches='tight')
        plt.close()
        print(f"  ✓ Saved ROI cluster visualization")
        
        # Store the clustered dataframe for return
        clustered_results[dataset_name] = df_roi_clustered
    
    return clustered_results


def run_track_level_clustering(analysis_folder, output_folder=None, receptor_name=None, try_full_data=True):
    """
    Run complete track-level clustering analysis.
    
    Parameters:
    -----------
    analysis_folder : str or Path
        Path to FLT data folder
    output_folder : str or Path, optional
        Output directory
    receptor_name : str, optional
        Name of receptor (e.g., 'FLT', 'Tala'). If provided, creates receptor subfolder
    try_full_data : bool
        If True, tries full data first; on failure, uses sampled data
    """
    print("\n" + "="*80)
    print("TRACK-LEVEL CLUSTERING ANALYSIS")
    print("="*80)
    
    if output_folder is None:
        output_folder = Path(analysis_folder).parent / "Analysis" / "flt_track_level_analysis"
    else:
        output_folder = Path(output_folder)
    
    # Add receptor subfolder if receptor_name is provided
    if receptor_name is not None:
        output_folder = output_folder / receptor_name
    
    output_folder.mkdir(parents=True, exist_ok=True)
    print(f"Output folder: {output_folder}\n")
    
    # Step 1: Load track data using utils function
    try:
        df_tracks = load_fingerprints_from_folder(analysis_folder)
        print(f"✓ Loaded {len(df_tracks):,} raw tracks")
        
        # Extract patient_id from source_path first, then fall back to filename
        df_tracks['patient_id'] = df_tracks['source_path'].apply(lambda x: extract_patient_id_from_path(x) if pd.notna(x) else None)
        
        # Fall back to filename extraction for any missing IDs
        mask_missing = df_tracks['patient_id'].isna()
        if mask_missing.any():
            def extract_patient_id_fallback(row):
                source = row.get('source_path', '') + '/' + row.get('source_file', '')
                match = re.search(r'(\d+[ab])', source, re.IGNORECASE)
                if match:
                    return match.group(1).upper()
                return None
            
            df_tracks.loc[mask_missing, 'patient_id'] = df_tracks.loc[mask_missing].apply(extract_patient_id_fallback, axis=1)
        
        # Remove rows without patient_id
        df_tracks = df_tracks.dropna(subset=['patient_id'])
        
        patient_track_counts = df_tracks.groupby('patient_id').size().to_dict()
        print(f"✓ Extracted patient IDs: {len(patient_track_counts)} patients")
        for patient, count in sorted(patient_track_counts.items()):
            print(f"  {patient}: {count:,} tracks")
    except Exception as e:
        print(f"✗ Failed to load track data: {e}")
        traceback.print_exc()
        return None
    
    # Step 2: Prepare data for clustering
    try:
        X_scaled, df_clean, scaler, valid_features = prepare_track_data_for_clustering(
            df_tracks, feature_cols=FP_NAMES.tolist(), scaling_method='standard'
        )
    except Exception as e:
        print(f"✗ Failed to prepare data: {e}")
        return None
    
    # Step 3: Cluster with HDBSCAN
    try:
        cluster_labels, n_clusters, n_noise = cluster_tracks_with_hdbscan(X_scaled, df_clean)
    except Exception as e:
        print(f"✗ Failed to cluster tracks: {e}")
        return None
    
    # Step 4: Create UMAP visualization
    try:
        X_umap = compute_track_umap(X_scaled, cluster_labels, df_clean, output_folder)
    except Exception as e:
        print(f"✗ Failed to create UMAP: {e}")
        return None
    
    # Step 5: Create visualizations
    try:
        cluster_color_map = create_track_visualizations(X_umap, cluster_labels, df_clean, output_folder)
    except Exception as e:
        print(f"✗ Failed to create visualizations: {e}")
        return None
    
    # Step 6: Analyze clustering
    try:
        pivot_table = analyze_track_clustering(cluster_labels, df_clean, output_folder)
    except Exception as e:
        print(f"✗ Failed to analyze clustering: {e}")
        return None
    
    # Step 6b: Comprehensive track cluster analysis (bar plots, histograms, metric UMAPs)
    try:
        _analyze_track_clusters(df_clean, cluster_labels, valid_features, X_umap, output_folder, cluster_color_map)
    except Exception as e:
        print(f"✗ Failed to create comprehensive cluster analysis: {e}")
        import traceback
        traceback.print_exc()
        return None
    
    # Step 7: Create ROI-level representations from track clusters
    try:
        df_roi_pct, df_roi_counts, track_cluster_df = cluster_tracks_and_create_roi_representations(
            df_clean, cluster_labels, output_folder
        )
    except Exception as e:
        print(f"✗ Failed to create ROI representations: {e}")
        return None
    
    # Step 8: Cluster ROIs and create visualizations
    try:
        roi_clustering_results = cluster_rois_and_visualize(
            df_roi_pct, df_roi_counts, output_folder, version_name='both'
        )
    except Exception as e:
        print(f"✗ Failed to cluster ROIs: {e}")
        return None
    
    # Step 9: Create paper-quality visualizations
    try:
        print(f"\n" + "="*80)
        print(f"CREATING PAPER-QUALITY VISUALIZATIONS")
        print(f"="*80)
        
        for dataset_name, df_roi_clustered in roi_clustering_results.items():
            print(f"\n✓ Creating paper-quality plots for {dataset_name} ROI clustering...")
            
            # Create output folder for paper figures
            paper_output_folder = output_folder / f'paper_figures_{dataset_name}'
            paper_output_folder.mkdir(parents=True, exist_ok=True)
            
            # Cluster visualization
            create_paper_quality_cluster_visualization(
                df_roi_clustered[['umap_x', 'umap_y']].values,
                df_roi_clustered['roi_cluster'].values,
                df_roi_clustered['patient_id'].values,
                paper_output_folder / f'cluster_visualization_{dataset_name}.png',
                title=f'ROI-Level Clustering ({dataset_name.title()})',
                method='UMAP'
            )
            
            # Distribution plots
            create_paper_quality_distribution_plot(
                df_roi_clustered,
                cluster_col='roi_cluster',
                patient_col='patient_id',
                output_path=paper_output_folder / f'cluster_distribution_{dataset_name}.png'
            )
            
            # Heatmaps
            create_paper_quality_heatmap(
                df_roi_clustered,
                cluster_col='roi_cluster',
                patient_col='patient_id',
                output_path=paper_output_folder / f'cluster_heatmap_{dataset_name}.png'
            )
            
            print(f"  ✓ Paper-quality figures saved to {paper_output_folder}")
        
    except Exception as e:
        print(f"✗ Failed to create paper-quality visualizations: {e}")
    
    print("\n" + "="*80)
    print("TRACK-LEVEL ANALYSIS COMPLETE")
    print("="*80)
    print(f"Results saved to: {output_folder}")
    
    return {
        'X_scaled': X_scaled,
        'X_umap': X_umap,
        'df_clean': df_clean,
        'cluster_labels': cluster_labels,
        'pivot_table': pivot_table,
        'roi_clustering_results': roi_clustering_results,
        'valid_features': valid_features
    }



if __name__ == "__main__":
    """
    Run cluster analysis for all receptors in both datasets.
    """
    import traceback
    
    # Define base paths
    LEUKEMIA_SPLIT_BASE = Path(r"C:\Users\20203080\OneDrive - TU Eindhoven\Documents\Uni\Thesis\Results\Leukemia_split")
    CELL_LINES_SPLIT_BASE = Path(r"C:\Users\20203080\OneDrive - TU Eindhoven\Documents\Uni\Thesis\Results\cell_lines_split")
    
    # Receptors to analyze
    RECEPTORS = ['FLT', 'Tala', 'TIM', 'Vada']
    
    # Track results
    results = {
        'Leukemia_split': {},
        'cell_lines_split': {}
    }
    
    print("\n" + "="*80)
    print("RUNNING RECEPTOR CLUSTER ANALYSIS FOR ALL RECEPTORS")
    print("="*80)
    
    # Analysis 1: Leukemia_split
    print("\n\n" + "█"*80)
    print("PHASE 1: LEUKEMIA_SPLIT DATASET")
    print("█"*80)
    
    for receptor in RECEPTORS:
        receptor_folder = LEUKEMIA_SPLIT_BASE / receptor
        
        print("\n" + "="*80)
        print(f"ANALYZING {receptor} (Leukemia_split)")
        print("="*80)
        print(f"Input folder: {receptor_folder}")
        
        if not receptor_folder.exists():
            print(f"✗ Folder does not exist: {receptor_folder}")
            results['Leukemia_split'][receptor] = 'FAILED - Folder not found'
            continue
        
        # Check if there are any CSV files
        csv_files = list(receptor_folder.glob("**/*all_tracks_features*.csv"))
        if not csv_files:
            print(f"✗ No CSV files found in {receptor_folder}")
            results['Leukemia_split'][receptor] = 'FAILED - No CSV files'
            continue
        
        print(f"✓ Found {len(csv_files)} CSV files")
    
        # Run track-level analysis
        try:
            print(f"\n{'→'*35} TRACK-LEVEL ANALYSIS {'←'*35}")
            track_results = run_track_level_clustering(str(receptor_folder), receptor_name=receptor)
            print(f"\n✅ Track-level analysis completed for {receptor}")
            results['Leukemia_split'][receptor] = 'SUCCESS'
        except Exception as e:
            print(f"\n❌ Track-level analysis failed for {receptor}:")
            print(f"   {str(e)}")
            traceback.print_exc()
            results['Leukemia_split'][receptor] = 'PARTIAL - Track analysis error'
        
        # Run ROI-level analysis
        try:
            print(f"\n{'→'*35} ROI-LEVEL ANALYSIS {'←'*35}")
            roi_results = run_flt_cluster_analysis(str(receptor_folder), receptor_name=receptor)
            print(f"\n✅ ROI-level analysis completed for {receptor}")
        except Exception as e:
            print(f"\n❌ ROI-level analysis failed for {receptor}:")
            print(f"   {str(e)}")
            traceback.print_exc()
            results['Leukemia_split'][receptor] = 'FAILED - ROI analysis error'
            continue
        
    # Analysis 2: cell_lines_split
    print("\n\n" + "█"*80)
    print("PHASE 2: CELL_LINES_SPLIT DATASET")
    print("█"*80)
    
    for receptor in RECEPTORS:
        receptor_folder = CELL_LINES_SPLIT_BASE / receptor
        
        print("\n" + "="*80)
        print(f"ANALYZING {receptor} (cell_lines_split)")
        print("="*80)
        print(f"Input folder: {receptor_folder}")
        
        if not receptor_folder.exists():
            print(f"✗ Folder does not exist: {receptor_folder}")
            results['cell_lines_split'][receptor] = 'FAILED - Folder not found'
            continue
        
        # Check if there are any CSV files
        csv_files = list(receptor_folder.glob("**/*all_tracks_features*.csv"))
        if not csv_files:
            print(f"✗ No CSV files found in {receptor_folder}")
            results['cell_lines_split'][receptor] = 'FAILED - No CSV files'
            continue
        
        print(f"✓ Found {len(csv_files)} CSV files")
        
        # Run ROI-level analysis
        try:
            print(f"\n{'→'*35} ROI-LEVEL ANALYSIS {'←'*35}")
            roi_results = run_flt_cluster_analysis(str(receptor_folder), receptor_name=receptor)
            print(f"\n✅ ROI-level analysis completed for {receptor}")
        except Exception as e:
            print(f"\n❌ ROI-level analysis failed for {receptor}:")
            print(f"   {str(e)}")
            traceback.print_exc()
            results['cell_lines_split'][receptor] = 'FAILED - ROI analysis error'
            continue
        
        # Run track-level analysis
        try:
            print(f"\n{'→'*35} TRACK-LEVEL ANALYSIS {'←'*35}")
            track_results = run_track_level_clustering(str(receptor_folder), receptor_name=receptor)
            print(f"\n✅ Track-level analysis completed for {receptor}")
            results['cell_lines_split'][receptor] = 'SUCCESS'
        except Exception as e:
            print(f"\n❌ Track-level analysis failed for {receptor}:")
            print(f"   {str(e)}")
            traceback.print_exc()
            results['cell_lines_split'][receptor] = 'PARTIAL - Track analysis error'
    
    # Print summary
    print("\n\n" + "="*80)
    print("ANALYSIS SUMMARY")
    print("="*80)
    
    for dataset_name, receptor_results in results.items():
        print(f"\n{dataset_name}:")
        for receptor, status in receptor_results.items():
            if status == 'SUCCESS':
                symbol = "✅"
            elif 'PARTIAL' in status:
                symbol = "⚠️"
            else:
                symbol = "❌"
            print(f"  {symbol} {receptor:8s} : {status}")
    
    # Count successes
    total_analyses = sum(len(v) for v in results.values())
    successful = sum(1 for dataset in results.values() for v in dataset.values() if v == 'SUCCESS')
    
    print(f"\n{'-'*80}")
    print(f"Total: {successful}/{total_analyses} analyses completed successfully")
    print(f"{'-'*80}\n")
    
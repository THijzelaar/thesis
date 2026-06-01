"""
Comprehensive Feature Importance Analysis for Single Particle Tracking
========================================================================

Multi-level, multi-method feature importance analysis optimized for SPT data.

Analyzes feature importance at three hierarchical levels:
1. TRACK-LEVEL: Individual trajectory features
2. ROI-LEVEL (Cell): Aggregated statistics per region of interest
3. PATIENT-LEVEL: Patient-averaged features

Uses multiple complementary methods:
- PCA (unsupervised): Variance-based importance via loading matrices
- Random Forest: Gini impurity-based importance
- XGBoost: Gain-based importance with tree boosting
- LASSO (L1): Sparse linear model coefficients
- Permutation Importance: Model-agnostic direct impact measurement
- ANOVA F-statistics: Univariate statistical relationship

Focus: Untreated patients only (A suffix) for cleaner biological signal

References:
- PCA for SPT: Spatial variance in trajectory features
- Tree methods: Capture non-linear feature interactions
- Permutation: Gold standard for interpretability (Breiman, 2001)
- Standardization: Critical for PCA and regularized methods

Output:
- Feature importance rankings per method and level
- Cross-method consensus rankings
- Cross-receptor comparison heatmaps
- Visualization of top features across all methods
"""

import sys
import warnings
import traceback
from pathlib import Path
from typing import Dict, List, Tuple, Optional
import numpy as np
from thesis.utils.visualization import setup_plot_style, FONT_SIZES
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from scipy.cluster import hierarchy

# Machine learning imports
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.cluster import HDBSCAN
from umap import UMAP
from scipy.stats import mannwhitneyu, kruskal

# Import constants
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from utils.constants import FP_NAMES
from utils import results_base, output_feature_importance, setup_plot_style, DEFAULT_SAVE_DPI, FONT_SIZES

warnings.filterwarnings('ignore')
setup_plot_style('paper')
sns.set_palette("husl")

# ============================================================================
# CONFIGURATION
# ============================================================================

RANDOM_SEED = 42
np.random.seed(RANDOM_SEED)

# Analysis settings
FOCUS_PATIENT_TYPE = 'A'  # Untreated patients only
MIN_TRACKS_PER_ROI = 10  # Minimum tracks for ROI aggregation
MIN_ROIS_PER_PATIENT = 3  # Minimum ROIs for patient aggregation

# Feature importance settings
N_TOP_FEATURES = 20  # Top N features to display
PCA_N_COMPONENTS = 10  # Number of PCs to analyze
N_BIPLOT_FEATURES = 10  # Top N features to show in PCA biplot

# UMAP and clustering settings (following multi_level_umap_analysis.py)
UMAP_N_NEIGHBORS = 15
UMAP_MIN_DIST = 0.1
HDBSCAN_MIN_CLUSTER_SIZE_PERCENT = 0.02  # 2% of data (adaptive)
HDBSCAN_MIN_SAMPLES = 5

# Visualization
FIGSIZE_SINGLE = (12, 8)
FIGSIZE_COMPARISON = (16, 10)
DPI = DEFAULT_SAVE_DPI


# ============================================================================
# DATA LOADING FUNCTIONS
# ============================================================================

def load_untreated_patients_data(base_folder: Path, receptor: str) -> Tuple[pd.DataFrame, List[str]]:
    """
    Load track-level data for untreated patients (A suffix) only.
    Uses the same loading logic as patient_pair_classification.py.
    
    Parameters:
    -----------
    base_folder : Path
        Base folder for Leukemia_split data
    receptor : str
        Receptor name (e.g., 'FLT', 'TIM')
        
    Returns:
    --------
    tuple : (df_tracks, feature_cols) - Track data and feature column names
    """
    receptor_path = base_folder / receptor  # FIXED: Remove Path() wrapper
    
    if not receptor_path.exists():
        raise FileNotFoundError(f"Receptor folder not found: {receptor_path}")
    
    print(f"\n{'='*80}")
    print(f"Loading UNTREATED patients (suffix A) for {receptor}")
    print(f"{'='*80}")
    
    # Find all patient folders
    patient_folders = sorted([d for d in receptor_path.glob('Patient *') if d.is_dir()])
    
    if not patient_folders:
        raise FileNotFoundError(f"No patient folders found in {receptor_path}")
    
    # Filter to only 'A' suffix patients (untreated)
    untreated_folders = []
    for folder in patient_folders:
        patient_name = folder.name  # e.g., "Patient 2A"
        parts = patient_name.split()
        if len(parts) == 2 and parts[1].endswith('A'):
            untreated_folders.append(folder)
    
    if not untreated_folders:
        raise FileNotFoundError(f"No untreated patient folders (suffix A) found in {receptor_path}")
    
    print(f"  Found {len(untreated_folders)} untreated patient(s):")
    for folder in untreated_folders:
        print(f"    - {folder.name}")
    
    all_dfs = []
    
    for patient_path in untreated_folders:
        patient_name = patient_path.name
        patient_num = patient_name.split()[1][:-1]  # Extract number without 'A'
        
        # Find all ROI folders
        roi_folders = sorted([d for d in patient_path.glob('ROIspotsred_*_split') if d.is_dir()])
        
        if not roi_folders:
            print(f"  WARNING: No ROI folders in {patient_name}")
            continue
        
        print(f"  {patient_name}: {len(roi_folders)} ROI folders")
        
        # Load tracks from each ROI
        for roi_folder in roi_folders:
            csv_files = list(roi_folder.glob('*_all_tracks_features.csv'))
            
            if not csv_files:
                continue
            
            csv_file = csv_files[0]
            
            try:
                df = pd.read_csv(csv_file)
                df['patient'] = patient_name
                df['patient_num'] = patient_num
                df['patient_type'] = 'A'  # Untreated
                df['roi_name'] = roi_folder.name
                df['roi_id'] = f"{patient_num}_A_{roi_folder.name}"
                df['source_file'] = csv_file.name
                all_dfs.append(df)
            except Exception as e:
                print(f"    Error loading {csv_file.name}: {e}")
    
    if not all_dfs:
        raise ValueError(f"No track data loaded for {receptor}!")
    
    df_tracks = pd.concat(all_dfs, ignore_index=True)
    
    # Filter to FP_NAMES features
    feature_cols = [col for col in FP_NAMES if col in df_tracks.columns]
    
    print(f"\n  Cleaning data...")
    print(f"    Initial tracks: {len(df_tracks)}")
    
    # Convert to numeric and remove invalid values
    for col in feature_cols:
        df_tracks[col] = pd.to_numeric(df_tracks[col], errors='coerce')
        df_tracks[col] = df_tracks[col].replace([np.inf, -np.inf], np.nan)
    
    # Remove tracks with NaN or Inf in any feature column
    n_before = len(df_tracks)
    df_tracks = df_tracks.dropna(subset=feature_cols)
    n_removed = n_before - len(df_tracks)
    
    if n_removed > 0:
        print(f"    Removed {n_removed} tracks with NaN/Inf values ({n_removed/n_before*100:.1f}%)")
    
    print(f"\n  ✓ Loaded {len(df_tracks)} tracks (after filtering)")
    print(f"    Features: {len(feature_cols)}")
    print(f"    Unique patients: {df_tracks['patient'].nunique()}")
    print(f"    Unique ROIs: {df_tracks['roi_id'].nunique()}")
    
    return df_tracks, feature_cols


def aggregate_to_roi_level(df_tracks: pd.DataFrame, feature_cols: List[str]) -> Tuple[pd.DataFrame, List[str]]:
    """
    Aggregate track-level data to ROI (cell) level using mean, median, std.
    Filters ROIs with too few tracks.
    """
    print(f"\n  Aggregating to ROI level...")
    print(f"    Input: {len(df_tracks)} tracks from {df_tracks['roi_id'].nunique()} ROIs")
    
    roi_groups = df_tracks.groupby('roi_id')
    aggregated_data = []
    n_filtered = 0
    
    for roi_id, group_df in roi_groups:
        n_tracks = len(group_df)
        
        if n_tracks < MIN_TRACKS_PER_ROI:
            n_filtered += 1
            continue
        
        roi_data = {
            'roi_id': roi_id,
            'patient': group_df['patient'].iloc[0],
            'patient_num': group_df['patient_num'].iloc[0],
            'n_tracks': n_tracks
        }
        
        # Aggregate each feature
        for feat in feature_cols:
            if feat in group_df.columns:
                roi_data[f'{feat}_mean'] = group_df[feat].mean()
                roi_data[f'{feat}_median'] = group_df[feat].median()
                roi_data[f'{feat}_std'] = group_df[feat].std() if len(group_df) > 1 else 0.0
        
        aggregated_data.append(roi_data)
    
    df_roi = pd.DataFrame(aggregated_data)
    
    # New feature columns
    roi_feature_cols = []
    for feat in feature_cols:
        roi_feature_cols.extend([f'{feat}_mean', f'{feat}_median', f'{feat}_std'])
    
    if n_filtered > 0:
        print(f"    Filtered {n_filtered} ROIs with < {MIN_TRACKS_PER_ROI} tracks")
    
    print(f"    Output: {len(df_roi)} ROIs")
    print(f"    Features: {len(roi_feature_cols)} (mean, median, std per original feature)")
    
    return df_roi, roi_feature_cols


def aggregate_to_patient_level(df_roi: pd.DataFrame, roi_feature_cols: List[str]) -> Tuple[pd.DataFrame, List[str]]:
    """
    Aggregate ROI-level data to patient level.
    """
    print(f"\n  Aggregating to PATIENT level...")
    print(f"    Input: {len(df_roi)} ROIs from {df_roi['patient'].nunique()} patients")
    
    patient_groups = df_roi.groupby('patient')
    aggregated_data = []
    n_filtered = 0
    
    for patient, group_df in patient_groups:
        n_rois = len(group_df)
        
        if n_rois < MIN_ROIS_PER_PATIENT:
            n_filtered += 1
            continue
        
        patient_data = {
            'patient': patient,
            'patient_num': group_df['patient_num'].iloc[0],
            'n_rois': n_rois,
            'n_tracks_total': group_df['n_tracks'].sum() if 'n_tracks' in group_df.columns else 0
        }
        
        # Aggregate each ROI-level feature
        for feat in roi_feature_cols:
            if feat in group_df.columns:
                patient_data[f'{feat}_patient_mean'] = group_df[feat].mean()
                patient_data[f'{feat}_patient_std'] = group_df[feat].std() if len(group_df) > 1 else 0.0
        
        aggregated_data.append(patient_data)
    
    df_patient = pd.DataFrame(aggregated_data)
    
    # New feature columns
    patient_feature_cols = []
    for feat in roi_feature_cols:
        patient_feature_cols.extend([f'{feat}_patient_mean', f'{feat}_patient_std'])
    
    if n_filtered > 0:
        print(f"    Filtered {n_filtered} patients with < {MIN_ROIS_PER_PATIENT} ROIs")
    
    print(f"    Output: {len(df_patient)} patients")
    print(f"    Features: {len(patient_feature_cols)}")
    
    return df_patient, patient_feature_cols


# ============================================================================
# FEATURE IMPORTANCE METHODS
# ============================================================================

def compute_pca_importance(X: np.ndarray, feature_names: List[str], 
                          n_components: int = PCA_N_COMPONENTS) -> pd.DataFrame:
    """
    Compute feature importance via PCA loadings.
    
    For each feature, compute the weighted contribution across top PCs,
    weighted by variance explained.
    """
    print(f"\n  Computing PCA importance (top {n_components} components)...")
    
    # Standardize (critical for PCA)
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    # Fit PCA
    pca = PCA(n_components=n_components, random_state=RANDOM_SEED)
    pca.fit(X_scaled)
    
    # Get loadings (components_ is eigenvectors)
    loadings = pca.components_.T  # Shape: (n_features, n_components)
    
    # Compute weighted importance: sum of |loading| * variance_explained
    variance_explained = pca.explained_variance_ratio_
    
    importance_scores = np.zeros(len(feature_names))
    for i in range(n_components):
        importance_scores += np.abs(loadings[:, i]) * variance_explained[i]
    
    # Normalize to sum to 1
    importance_scores = importance_scores / importance_scores.sum()
    
    df_importance = pd.DataFrame({
        'feature': feature_names,
        'importance': importance_scores,
        'method': 'PCA'
    }).sort_values('importance', ascending=False)
    
    print(f"    Variance explained by top {n_components} PCs: {variance_explained.sum():.3f}")
    
    return df_importance, pca, scaler, X_scaled


def compute_umap_embedding(X: np.ndarray, feature_names: List[str],
                           n_neighbors: int = UMAP_N_NEIGHBORS,
                           min_dist: float = UMAP_MIN_DIST) -> Tuple[np.ndarray, np.ndarray]:
    """
    Compute UMAP embedding following multi_level_umap_analysis.py logic.
    Includes robust data cleaning matching multi_level_umap_analysis.py.
    
    Returns:
    --------
    tuple : (X_umap, X_scaled) - UMAP coordinates and scaled features
    """
    print(f"\n  Computing UMAP embedding (n_neighbors={n_neighbors}, min_dist={min_dist})...")
    
    # Step 1: Replace infinity with NaN (from multi_level_umap_analysis.py)
    X_clean = np.where(np.isinf(X), np.nan, X)
    
    # Step 2: Handle NaN values - fill with median per column
    for col_idx in range(X_clean.shape[1]):
        col_data = X_clean[:, col_idx]
        if np.any(np.isnan(col_data)):
            median_val = np.nanmedian(col_data)
            if not np.isnan(median_val):
                X_clean[:, col_idx] = np.where(np.isnan(col_data), median_val, col_data)
    
    # Step 3: Remove rows with remaining non-finite values
    initial_rows = len(X_clean)
    row_finite_mask = np.isfinite(X_clean).all(axis=1)
    X_clean = X_clean[row_finite_mask, :]
    removed_rows = initial_rows - len(X_clean)
    if removed_rows > 0:
        print(f"    Removed {removed_rows} rows with non-finite values")
    
    # Step 4: Remove columns with any non-finite values
    col_finite_mask = np.isfinite(X_clean).all(axis=0)
    removed_cols = np.sum(~col_finite_mask)
    if removed_cols > 0:
        print(f"    Removed {removed_cols} columns with non-finite values")
    X_clean = X_clean[:, col_finite_mask]
    
    # Step 5: Remove zero-variance columns
    col_var = np.var(X_clean, axis=0)
    non_zero_var_mask = col_var > 0
    X_clean = X_clean[:, non_zero_var_mask]
    
    print(f"    Data shape after cleaning: {X_clean.shape}")
    
    # Standardize (following multi_level_umap_analysis.py)
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_clean)
    
    print(f"    Scaled data range: [{X_scaled.min():.4f}, {X_scaled.max():.4f}]")
    print(f"    Mean: {X_scaled.mean():.4f}, Std: {X_scaled.std():.4f}")
    
    # Compute UMAP (CPU-only, sklearn-based, following multi_level_umap_analysis.py)
    umap = UMAP(
        n_neighbors=n_neighbors,
        min_dist=min_dist,
        n_components=2,
        random_state=RANDOM_SEED,
        n_jobs=-1
    )
    X_umap = umap.fit_transform(X_scaled)
    
    print(f"    UMAP shape: {X_umap.shape}")
    print(f"    UMAP range: X=[{X_umap[:, 0].min():.2f}, {X_umap[:, 0].max():.2f}], Y=[{X_umap[:, 1].min():.2f}, {X_umap[:, 1].max():.2f}]")
    
    return X_umap, X_scaled


def perform_hdbscan_clustering(X_umap: np.ndarray, n_samples: int) -> np.ndarray:
    """
    Perform HDBSCAN clustering on UMAP coordinates.
    Uses sklearn.cluster.HDBSCAN (not hdbscan library).
    Follows multi_level_umap_analysis.py parameter logic.
    
    Parameters:
    -----------
    X_umap : np.ndarray
        UMAP coordinates (n_samples x 2)
    n_samples : int
        Number of samples (for adaptive parameter setting)
        
    Returns:
    --------
    np.ndarray : Cluster labels (-1 for noise)
    """
    print(f"\n  Performing HDBSCAN clustering on UMAP coordinates...")
    
    # Adaptive min_cluster_size (following multi_level_umap_analysis.py)
    min_cluster_size = max(int(n_samples * HDBSCAN_MIN_CLUSTER_SIZE_PERCENT), 5)
    min_samples = HDBSCAN_MIN_SAMPLES
    
    print(f"    min_cluster_size: {min_cluster_size} ({min_cluster_size/n_samples*100:.1f}% of data)")
    print(f"    min_samples: {min_samples}")
    
    # Use sklearn's HDBSCAN
    clusterer = HDBSCAN(
        min_cluster_size=min_cluster_size,
        min_samples=min_samples,
        metric='euclidean',
        cluster_selection_method='eom'
    )
    
    cluster_labels = clusterer.fit_predict(X_umap)
    
    # Count clusters
    n_clusters = len(set(cluster_labels)) - (1 if -1 in cluster_labels else 0)
    n_noise = np.sum(cluster_labels == -1)
    
    print(f"    Clusters found: {n_clusters}")
    print(f"    Noise points: {n_noise} ({n_noise/n_samples*100:.1f}%)")
    
    # Cluster sizes
    for cluster_id in sorted(set(cluster_labels)):
        n_in_cluster = np.sum(cluster_labels == cluster_id)
        label = "Noise" if cluster_id == -1 else f"Cluster {cluster_id}"
        print(f"      {label}: {n_in_cluster} points ({n_in_cluster/n_samples*100:.1f}%)")
    
    return cluster_labels


def compute_differential_features(X: np.ndarray, feature_names: List[str],
                                  cluster_labels: np.ndarray) -> pd.DataFrame:
    """
    Compute feature importance based on differences between clusters.
    Uses Kruskal-Wallis H-test for comparing multiple clusters.
    
    For each feature, test if it differs significantly across clusters.
    Features with largest differences are most important for separating clusters.
    
    Parameters:
    -----------
    X : np.ndarray
        Feature matrix
    feature_names : list
        Feature names
    cluster_labels : np.ndarray
        Cluster assignments
        
    Returns:
    --------
    pd.DataFrame : Feature importance based on cluster differentiation
    """
    print(f"\n  Computing differential feature importance (Kruskal-Wallis test)...")
    
    # Get non-noise clusters
    unique_clusters = [c for c in set(cluster_labels) if c != -1]
    n_clusters = len(unique_clusters)
    
    if n_clusters < 2:
        print(f"    WARNING: Only {n_clusters} cluster(s) found, skipping differential analysis")
        return pd.DataFrame({'feature': feature_names, 'importance': 0.0, 'method': 'Differential'})
    
    print(f"    Comparing {n_clusters} clusters across {len(feature_names)} features...")
    
    # For each feature, compute Kruskal-Wallis H-statistic
    h_statistics = []
    p_values = []
    effect_sizes = []
    
    for i, feature in enumerate(feature_names):
        feature_values = X[:, i]
        
        # Split by cluster (excluding noise)
        groups = [feature_values[cluster_labels == c] for c in unique_clusters]
        
        # Kruskal-Wallis test
        try:
            h_stat, p_val = kruskal(*groups)
            
            # Compute effect size (eta-squared approximation for Kruskal-Wallis)
            # eta² ≈ (H - k + 1) / (n - k) where k=num_groups, n=total_samples
            n_total = np.sum([len(g) for g in groups])
            eta_squared = (h_stat - n_clusters + 1) / (n_total - n_clusters) if n_total > n_clusters else 0
            eta_squared = max(0, min(1, eta_squared))  # Clamp to [0, 1]
            
            h_statistics.append(h_stat)
            p_values.append(p_val)
            effect_sizes.append(eta_squared)
        except Exception as e:
            h_statistics.append(0)
            p_values.append(1.0)
            effect_sizes.append(0)
    
    # Normalize H-statistics to importance scores
    h_statistics = np.array(h_statistics)
    if h_statistics.sum() > 0:
        importance_scores = h_statistics / h_statistics.sum()
    else:
        importance_scores = h_statistics
    
    df_importance = pd.DataFrame({
        'feature': feature_names,
        'importance': importance_scores,
        'h_statistic': h_statistics,
        'p_value': p_values,
        'effect_size': effect_sizes,
        'method': 'Differential'
    }).sort_values('importance', ascending=False)
    
    # Show top features
    print(f"    Top 10 differential features:")
    for i, row in df_importance.head(10).iterrows():
        sig = "***" if row['p_value'] < 0.001 else ("**" if row['p_value'] < 0.01 else ("*" if row['p_value'] < 0.05 else ""))
        print(f"      {row['feature']:<30s} H={row['h_statistic']:>7.2f} {sig:>3s} (effect size={row['effect_size']:.3f})")
    
    return df_importance


def compute_all_importance_methods(X: np.ndarray, feature_names: List[str]) -> Dict[str, pd.DataFrame]:
    """
    Compute feature importance using:
    1. PCA (unsupervised variance-based)
    2. UMAP + Clustering + Differential Analysis
    
    Parameters:
    -----------
    X : array-like
        Feature matrix
    feature_names : list
        Feature names
    
    Returns:
    --------
    dict : Method name -> DataFrame with importance scores
          Also returns 'pca_model', 'umap_coords', 'cluster_labels' for visualization
    """
    results = {}
    
    # Method 1: PCA (always computed)
    pca_importance, pca_model, pca_scaler, X_scaled = compute_pca_importance(X, feature_names)
    results['PCA'] = pca_importance
    results['pca_model'] = pca_model
    results['pca_scaler'] = pca_scaler
    results['X_scaled'] = X_scaled
    
    # Method 2: UMAP + Clustering + Differential
    X_umap, X_umap_scaled = compute_umap_embedding(X, feature_names)
    results['umap_coords'] = X_umap
    results['X_umap_scaled'] = X_umap_scaled
    
    # Cluster on UMAP coordinates
    cluster_labels = perform_hdbscan_clustering(X_umap, n_samples=len(X))
    results['cluster_labels'] = cluster_labels
    
    # Compute differential feature importance
    differential_importance = compute_differential_features(X, feature_names, cluster_labels)
    results['Differential'] = differential_importance
    
    return results


# ============================================================================
# ANALYSIS FUNCTIONS
# ============================================================================

def analyze_single_level(df: pd.DataFrame, feature_cols: List[str], 
                        level_name: str, receptor: str) -> Dict:
    """
    Run all feature importance methods for a single hierarchical level.
    No longer requires y labels - uses unsupervised methods only.
    """
    print(f"\n{'='*80}")
    print(f"ANALYZING {level_name.upper()} LEVEL - {receptor}")
    print(f"{'='*80}")
    print(f"  Samples: {len(df)}, Features: {len(feature_cols)}")
    
    # Prepare feature matrix
    X = df[feature_cols].values
    
    # Check for issues
    if np.any(np.isnan(X)) or np.any(np.isinf(X)):
        print("  WARNING: NaN or Inf values detected, removing...")
        valid_mask = ~(np.isnan(X).any(axis=1) | np.isinf(X).any(axis=1))
        X = X[valid_mask]
        df = df.loc[df.index[valid_mask]].copy()
        print(f"    Remaining samples: {len(X)}")
    
    # Compute all importance methods (now returns dict with extra info)
    results = compute_all_importance_methods(X, feature_cols)
    
    return results


def create_consensus_ranking(importance_results: Dict[str, pd.DataFrame], 
                            top_n: int = N_TOP_FEATURES) -> pd.DataFrame:
    """
    Create consensus ranking across all methods using rank aggregation.
    """
    print(f"\n  Computing consensus ranking (Borda count method)...")
    
    # For each method, assign ranks (1 = most important)
    all_features = importance_results[list(importance_results.keys())[0]]['feature'].values
    rank_matrix = pd.DataFrame(index=all_features)
    
    for method, df_imp in importance_results.items():
        # Assign ranks (1-indexed, lower is better)
        ranks = pd.Series(range(1, len(df_imp) + 1), index=df_imp['feature'].values)
        rank_matrix[method] = ranks
    
    # Compute average rank (lower is better)
    rank_matrix['mean_rank'] = rank_matrix.mean(axis=1)
    rank_matrix['std_rank'] = rank_matrix.std(axis=1)
    
    # Sort by mean rank
    consensus = rank_matrix.sort_values('mean_rank').reset_index()
    consensus.columns = ['feature', *importance_results.keys(), 'mean_rank', 'std_rank']
    
    print(f"    Top {min(top_n, len(consensus))} consensus features:")
    for i, row in consensus.head(top_n).iterrows():
        print(f"      {i+1}. {row['feature']:<30s} (mean rank: {row['mean_rank']:.1f})")
    
    return consensus


# ============================================================================
# VISUALIZATION FUNCTIONS
# ============================================================================

def plot_pca_biplot(pca_model, X_scaled: np.ndarray, feature_names: List[str],
                   level_name: str, receptor: str, output_dir: Path,
                   top_n: int = 10):
    """
    Create PCA biplot showing first 2 components with top N features projected.
    
    Parameters:
    -----------
    pca_model : PCA object
        Fitted PCA model
    X_scaled : np.ndarray
        Scaled feature matrix used for PCA
    feature_names : list
        Names of all features
    level_name, receptor, output_dir : metadata for saving
    top_n : int
        Number of top features to show as vectors (default 10)
    """
    print(f"\n  Creating PCA biplot...")
    
    # Get PC scores for samples
    pc_scores = pca_model.transform(X_scaled)
    
    # Get loadings (feature contributions to PCs)
    loadings = pca_model.components_.T  # shape: (n_features, n_components)
    
    # Find top N features by their contribution to PC1 and PC2
    # Use L2 norm of (PC1_loading, PC2_loading) as importance
    loading_magnitudes = np.sqrt(loadings[:, 0]**2 + loadings[:, 1]**2)
    top_indices = np.argsort(loading_magnitudes)[-top_n:]
    
    # Create figure
    fig, ax = plt.subplots(figsize=(12, 10))
    
    # Plot samples as scatter
    ax.scatter(pc_scores[:, 0], pc_scores[:, 1], 
              alpha=0.3, s=20, c='gray', label='Samples')
    
    # Plot feature vectors with better scaling
    # Determine appropriate scale factor based on data spread and loading magnitudes
    data_range = np.array([
        np.abs(pc_scores[:, 0]).max() - np.abs(pc_scores[:, 0]).min(),
        np.abs(pc_scores[:, 1]).max() - np.abs(pc_scores[:, 1]).min()
    ])
    
    # Get max absolute loading for top features
    top_loadings = loadings[top_indices, :2]
    max_loading_magnitude = np.max(np.abs(top_loadings))
    
    # Scale arrows to be roughly 30-40% of the data range
    # This prevents arrows from dominating the plot
    if max_loading_magnitude > 0:
        scale_factor = 0.35 * np.mean(data_range) / max_loading_magnitude
    else:
        scale_factor = 1.0
    
    colors = plt.cm.tab10(np.linspace(0, 1, top_n))
    
    for idx, color in zip(top_indices, colors):
        feat_name = feature_names[idx]
        # Scale loading vectors proportionally
        x_arrow = loadings[idx, 0] * scale_factor
        y_arrow = loadings[idx, 1] * scale_factor
        
        # Draw arrow with adaptive head size
        head_width = 0.02 * np.mean(data_range)
        head_length = 0.03 * np.mean(data_range)
        
        ax.arrow(0, 0, x_arrow, y_arrow, 
                head_width=head_width, head_length=head_length,
                fc=color, ec=color, alpha=0.8, linewidth=2)
        
        # Add label at arrow tip (slightly further out)
        ax.text(x_arrow * 1.15, y_arrow * 1.15, feat_name,
               fontsize=FONT_SIZES['tick'], ha='center', va='center',
               bbox=dict(boxstyle='round,pad=0.3', facecolor='white', 
                        edgecolor=color, alpha=0.8))
    
    # Labels and title
    var_exp = pca_model.explained_variance_ratio_
    ax.set_xlabel(f'PC1 ({var_exp[0]*100:.1f}% variance)', fontsize=FONT_SIZES['label'])
    ax.set_ylabel(f'PC2 ({var_exp[1]*100:.1f}% variance)', fontsize=FONT_SIZES['label'])
    ax.set_title(f'PCA Biplot - {level_name} Level ({receptor})\n'
                f'Top {top_n} Contributing Features', fontsize=FONT_SIZES['subtitle'], fontweight='bold')
    ax.axhline(0, color='k', linestyle='--', linewidth=0.5, alpha=0.3)
    ax.axvline(0, color='k', linestyle='--', linewidth=0.5, alpha=0.3)
    ax.grid(True, alpha=0.2)
    ax.legend()
    
    plt.tight_layout()
    
    # Save
    save_path = output_dir / f"pca_biplot_{level_name.lower()}_{receptor}.png"
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"    Saved to: {save_path}")


def plot_importance_comparison(importance_results: Dict[str, pd.DataFrame],
                              level_name: str, receptor: str,
                              output_dir: Path, top_n: int = N_TOP_FEATURES):
    """
    Plot feature importance comparison for PCA and Differential methods.
    """
    fig, axes = plt.subplots(1, 2, figsize=(14, 8))
    
    methods_to_plot = ['PCA', 'Differential']
    
    for idx, method in enumerate(methods_to_plot):
        if method not in importance_results:
            continue
            
        ax = axes[idx]
        df_imp = importance_results[method]
        
        # Get top N features
        df_top = df_imp.head(top_n).copy()
        df_top = df_top.iloc[::-1]  # Reverse for bottom-to-top
        
        # Plot horizontal bar
        colors = plt.cm.viridis(np.linspace(0.3, 0.9, len(df_top)))
        ax.barh(range(len(df_top)), df_top['importance'].values, color=colors)
        ax.set_yticks(range(len(df_top)))
        ax.set_yticklabels(df_top['feature'].values, fontsize=FONT_SIZES['tick'])
        ax.set_xlabel('Importance', fontsize=FONT_SIZES['label'])
        ax.set_title(f'{method}', fontsize=FONT_SIZES['subtitle'], fontweight='bold')
        ax.grid(axis='x', alpha=0.3)
    
    fig.suptitle(f'Feature Importance - {level_name} Level - {receptor}',
                fontsize=FONT_SIZES['subtitle'], fontweight='bold', y=0.98)
    plt.tight_layout()
    
    output_file = output_dir / f'{receptor}_{level_name}_importance_comparison.png'
    plt.savefig(output_file, dpi=DPI, bbox_inches='tight')
    plt.close()
    
    print(f"    Saved: {output_file.name}")


def plot_consensus_heatmap(importance_results: Dict[str, pd.DataFrame],
                          level_name: str, receptor: str,
                          output_dir: Path, top_n: int = N_TOP_FEATURES):
    """
    Plot heatmap showing feature ranks across all methods.
    """
    # Get consensus ranking
    consensus = create_consensus_ranking(importance_results, top_n)
    
    # Get top features by consensus
    top_features = consensus.head(top_n)['feature'].values
    
    # Build rank matrix for top features
    rank_matrix = []
    method_names = [m for m in importance_results.keys()]
    
    for feat in top_features:
        ranks = []
        for method in method_names:
            df_imp = importance_results[method]
            rank = df_imp[df_imp['feature'] == feat].index[0] + 1 if feat in df_imp['feature'].values else len(df_imp)
            ranks.append(rank)
        rank_matrix.append(ranks)
    
    rank_matrix = np.array(rank_matrix)
    
    # Plot heatmap
    fig, ax = plt.subplots(figsize=(10, max(8, top_n * 0.4)))
    
    # Use reversed colormap (lower rank = darker color = more important)
    sns.heatmap(rank_matrix, annot=True, fmt='.0f', cmap='RdYlGn_r',
                xticklabels=method_names, yticklabels=top_features,
                cbar_kws={'label': 'Rank (lower = more important)'},
                ax=ax, vmin=1, vmax=len(consensus))
    
    ax.set_title(f'Feature Rank Consensus Heatmap - {level_name} Level - {receptor}',
                fontsize=FONT_SIZES['subtitle'], fontweight='bold', pad=20)
    ax.set_xlabel('Method', fontsize=FONT_SIZES['label'])
    ax.set_ylabel('Feature', fontsize=FONT_SIZES['label'])
    
    plt.tight_layout()
    
    output_file = output_dir / f'{receptor}_{level_name}_rank_heatmap.png'
    plt.savefig(output_file, dpi=DPI, bbox_inches='tight')
    plt.close()
    
    print(f"    Saved: {output_file.name}")


def plot_cross_receptor_comparison(all_results: Dict[str, Dict[str, Dict[str, pd.DataFrame]]],
                                  level_name: str, method: str,
                                  output_dir: Path, top_n: int = N_TOP_FEATURES):
    """
    Plot cross-receptor comparison for a specific level and method.
    """
    receptors = list(all_results.keys())
    
    # Collect top features from each receptor
    all_top_features = set()
    for receptor in receptors:
        if level_name in all_results[receptor] and method in all_results[receptor][level_name]:
            df_imp = all_results[receptor][level_name][method]
            all_top_features.update(df_imp.head(top_n)['feature'].values)
    
    all_top_features = sorted(all_top_features)
    
    if not all_top_features:
        print(f"  No data for {method} at {level_name} level")
        return
    
    # Build importance matrix: features x receptors
    importance_matrix = np.zeros((len(all_top_features), len(receptors)))
    
    for j, receptor in enumerate(receptors):
        if level_name in all_results[receptor] and method in all_results[receptor][level_name]:
            df_imp = all_results[receptor][level_name][method]
            for i, feat in enumerate(all_top_features):
                if feat in df_imp['feature'].values:
                    importance_matrix[i, j] = df_imp[df_imp['feature'] == feat]['importance'].values[0]
    
    # Plot clustered heatmap
    fig, ax = plt.subplots(figsize=(12, max(10, len(all_top_features) * 0.3)))
    
    sns.heatmap(importance_matrix, annot=False, cmap='YlOrRd',
                xticklabels=receptors, yticklabels=all_top_features,
                cbar_kws={'label': 'Importance Score'},
                ax=ax)
    
    ax.set_title(f'Cross-Receptor Feature Importance - {level_name} Level - {method}',
                fontsize=FONT_SIZES['subtitle'], fontweight='bold', pad=20)
    ax.set_xlabel('Receptor', fontsize=FONT_SIZES['label'])
    ax.set_ylabel('Feature', fontsize=FONT_SIZES['label'])
    
    plt.tight_layout()
    
    output_file = output_dir / f'cross_receptor_{level_name}_{method}.png'
    plt.savefig(output_file, dpi=DPI, bbox_inches='tight')
    plt.close()
    
    print(f"  Saved cross-receptor comparison: {output_file.name}")


def plot_cluster_feature_differences(X: np.ndarray, feature_names: List[str],
                                     cluster_labels: np.ndarray, level_name: str,
                                     receptor: str, output_dir: Path):
    """
    Create visualizations showing feature differences between clusters.
    Now shows ALL features, not just top N.
    
    1. Violin plots for all differential features (sorted by importance)
    2. Heatmap of mean feature values per cluster (all features)
    3. Box plots for all features
    
    Parameters:
    -----------
    X : np.ndarray
        Feature matrix (original scale, not UMAP coordinates)
    feature_names : list
        Feature names
    cluster_labels : np.ndarray
        Cluster assignments
    level_name, receptor, output_dir : metadata
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    print(f"\n  Creating cluster difference visualizations (ALL {len(feature_names)} features)...")
    
    # Get non-noise clusters
    unique_clusters = sorted([c for c in set(cluster_labels) if c != -1])
    n_clusters = len(unique_clusters)
    
    if n_clusters < 2:
        print(f"    Skipping (only {n_clusters} cluster)")
        return
    
    # Compute differential importance to rank ALL features
    from scipy.stats import kruskal
    h_statistics = []
    for i in range(X.shape[1]):
        groups = [X[cluster_labels == c, i] for c in unique_clusters]
        try:
            h_stat, _ = kruskal(*groups)
            h_statistics.append(h_stat)
        except:
            h_statistics.append(0)
    
    # Sort ALL features by differential importance (most important first)
    sorted_indices = np.argsort(h_statistics)[::-1]
    sorted_features = [feature_names[i] for i in sorted_indices]
    n_features = len(feature_names)
    
    print(f"    Visualizing all {n_features} features sorted by differential importance...")
    
    # ========================================================================
    # 1. VIOLIN PLOTS - Show distributions per cluster (ALL FEATURES)
    # ========================================================================
    n_cols = 3  # Use 3 columns for better layout with many features
    n_rows = (n_features + n_cols - 1) // n_cols  # Ceiling division
    
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(18, n_rows * 2.5))
    axes = axes.flatten()
    
    # Generate colors for clusters
    if n_clusters <= 10:
        colors = plt.cm.tab10(range(n_clusters))
    else:
        colors = plt.cm.tab20(range(n_clusters))
    
    for plot_idx, feat_idx in enumerate(sorted_indices):
        ax = axes[plot_idx]
        feat_name = feature_names[feat_idx]
        
        # Prepare data for violin plot
        data_for_violin = []
        positions = []
        cluster_colors = []
        
        for cluster_idx, cluster_id in enumerate(unique_clusters):
            mask = cluster_labels == cluster_id
            data_for_violin.append(X[mask, feat_idx])
            positions.append(cluster_idx)
            cluster_colors.append(colors[cluster_idx])
        
        # Create violin plot
        parts = ax.violinplot(data_for_violin, positions=positions, 
                             widths=0.7, showmeans=True, showextrema=True)
        
        # Color the violins
        for pc, color in zip(parts['bodies'], cluster_colors):
            pc.set_facecolor(color)
            pc.set_alpha(0.7)
        
        # Formatting - smaller fonts for many subplots
        ax.set_xticks(positions)
            ax.set_xticklabels([f'C{c}' for c in unique_clusters], fontsize=FONT_SIZES['annotation'])
            ax.set_xlabel('Cluster', fontsize=FONT_SIZES['tick'])
            ax.set_ylabel('Value', fontsize=FONT_SIZES['tick'])
            ax.set_title(feat_name, fontsize=FONT_SIZES['tick'], fontweight='bold')
        ax.grid(axis='y', alpha=0.3)
        ax.tick_params(labelsize=7)
    
    # Hide unused subplots
    for idx in range(n_features, len(axes)):
        axes[idx].axis('off')
    
    fig.suptitle(f'All {n_features} Features by Differential Importance - {level_name} Level - {receptor}',
                fontsize=FONT_SIZES['title'], fontweight='bold', y=0.998)
    plt.tight_layout()
    
    violin_file = output_dir / f'{receptor}_{level_name}_cluster_violin_plots_all.png'
    plt.savefig(violin_file, dpi=DPI, bbox_inches='tight')
    plt.close()
    print(f"    Saved violin plots: {violin_file.name}")
    
    # ========================================================================
    # 2. HEATMAP - Mean values per cluster (ALL FEATURES)
    # ========================================================================
    
    print(f"    Creating feature heatmap for all {n_features} features...")
    
    # Compute mean feature values for each cluster (all features)
    cluster_means = np.zeros((n_clusters, n_features))
    for cluster_idx, cluster_id in enumerate(unique_clusters):
        mask = cluster_labels == cluster_id
        for feat_idx in range(n_features):
            cluster_means[cluster_idx, feat_idx] = np.mean(X[mask, feat_idx])
    
    # Reorder features by differential importance (H-statistic)
    cluster_means_sorted = cluster_means[:, sorted_indices]
    sorted_feature_names = [feature_names[i] for i in sorted_indices]
    
    # Normalize each feature (row) to [0, 1] for better visualization
    cluster_means_norm = np.zeros_like(cluster_means_sorted)
    for feat_idx in range(n_features):
        feat_min = cluster_means_sorted[:, feat_idx].min()
        feat_max = cluster_means_sorted[:, feat_idx].max()
        if feat_max > feat_min:
            cluster_means_norm[:, feat_idx] = (cluster_means_sorted[:, feat_idx] - feat_min) / (feat_max - feat_min)
        else:
            cluster_means_norm[:, feat_idx] = 0.5
    
    # Plot heatmap with adaptive height for all features
    fig, ax = plt.subplots(figsize=(12, max(16, n_features * 0.4)))
    
    sns.heatmap(cluster_means_norm.T, annot=False, cmap='RdYlBu_r',
                xticklabels=[f'Cluster {c}' for c in unique_clusters],
                yticklabels=sorted_feature_names,
                cbar_kws={'label': 'Normalized Mean Value'},
                ax=ax, vmin=0, vmax=1)
    
    ax.set_title(f'All {n_features} Features - Cluster Profiles - {level_name} Level - {receptor}',
                fontsize=FONT_SIZES['label'], fontweight='bold', pad=20)
    ax.set_xlabel('Cluster', fontsize=FONT_SIZES['tick'])
    ax.set_ylabel('Feature (sorted by differential importance)', fontsize=FONT_SIZES['tick'])
    ax.tick_params(axis='both', labelsize=8)
    
    plt.tight_layout()
    
    heatmap_file = output_dir / f'{receptor}_{level_name}_cluster_feature_heatmap_all.png'
    plt.savefig(heatmap_file, dpi=DPI, bbox_inches='tight')
    plt.close()
    print(f"    Saved feature heatmap: {heatmap_file.name}")
    
    # ========================================================================
    # 3. BOX PLOTS - Alternative view showing median and quartiles
    # ========================================================================
    
    # ========================================================================
    # 3. BOX PLOTS - Alternative view showing median and quartiles (ALL FEATURES)
    # ========================================================================
    
    print(f"    Creating box plots for all {n_features} features...")
    
    # Use 3-column layout for box plots
    n_cols_box = 3
    n_rows_box = (n_features + n_cols_box - 1) // n_cols_box
    
    fig, axes = plt.subplots(n_rows_box, n_cols_box, figsize=(18, n_rows_box * 2.5))
    axes = axes.flatten()
    
    for plot_idx, feat_idx in enumerate(sorted_indices):
        ax = axes[plot_idx]
        feat_name = feature_names[feat_idx]
        
        # Prepare data for box plot
        data_for_box = []
        positions = []
        
        for cluster_idx, cluster_id in enumerate(unique_clusters):
            mask = cluster_labels == cluster_id
            data_for_box.append(X[mask, feat_idx])
            positions.append(cluster_idx)
        
        # Create box plot
        bp = ax.boxplot(data_for_box, positions=positions, widths=0.6,
                       patch_artist=True, showfliers=False)
        
        # Color the boxes
        for patch, color in zip(bp['boxes'], cluster_colors):
            patch.set_facecolor(color)
            patch.set_alpha(0.7)
        
        # Formatting with smaller fonts for many subplots
        ax.set_xticks(positions)
        ax.set_xticklabels([f'C{c}' for c in unique_clusters], fontsize=FONT_SIZES['annotation'])
        ax.set_xlabel('Cluster', fontsize=FONT_SIZES['annotation'])
        ax.set_ylabel('Value', fontsize=FONT_SIZES['annotation'])
        ax.set_title(feat_name, fontsize=FONT_SIZES['annotation'], fontweight='bold')
        ax.tick_params(axis='y', labelsize=7)
        ax.grid(axis='y', alpha=0.3)
    
    # Hide unused subplots
    for idx in range(n_features, len(axes)):
        axes[idx].axis('off')
    
    fig.suptitle(f'All {n_features} Features by Differential Importance - {level_name} Level - {receptor}',
                fontsize=FONT_SIZES['subtitle'], fontweight='bold', y=0.998)
    plt.tight_layout()
    
    box_file = output_dir / f'{receptor}_{level_name}_cluster_box_plots_all.png'
    plt.savefig(box_file, dpi=DPI, bbox_inches='tight')
    plt.close()
    print(f"    Saved box plots: {box_file.name}")


# ============================================================================
# MAIN ANALYSIS PIPELINE
# ============================================================================

def analyze_receptor_all_levels(base_folder: Path, receptor: str, 
                                output_dir: Path) -> Dict[str, Dict[str, pd.DataFrame]]:
    """
    Run complete multi-level feature importance analysis for one receptor.
    """
    print(f"\n{'#'*100}")
    print(f"# RECEPTOR: {receptor} - COMPREHENSIVE FEATURE IMPORTANCE ANALYSIS")
    print(f"{'#'*100}")
    
    # Load data
    df_tracks, feature_cols = load_untreated_patients_data(base_folder, receptor)
    
    results_all_levels = {}
    
    # ========================================================================
    # LEVEL 1: TRACK-LEVEL (PCA ONLY - NO UMAP CLUSTERING)
    # ========================================================================
    print(f"\n{'='*80}")
    print(f"LEVEL 1: TRACK-LEVEL ANALYSIS (PCA ONLY)")
    print(f"{'='*80}")
    
    # For track level: only compute PCA, skip UMAP clustering
    results_track = {}
    
    # Prepare feature matrix
    X_track = df_tracks[feature_cols].values
    if np.any(np.isnan(X_track)) or np.any(np.isinf(X_track)):
        print("  WARNING: NaN or Inf values detected, removing...")
        valid_mask = ~(np.isnan(X_track).any(axis=1) | np.isinf(X_track).any(axis=1))
        X_track = X_track[valid_mask]
        df_tracks = df_tracks.loc[df_tracks.index[valid_mask]].copy()
        print(f"    Remaining samples: {len(X_track)}")
    
    # Only compute PCA for track level
    pca_importance, pca_model, pca_scaler, X_scaled = compute_pca_importance(X_track, feature_cols)
    results_track['PCA'] = pca_importance
    results_track['pca_model'] = pca_model
    results_track['X_scaled'] = X_scaled
    
    # Extract importance results for visualization (only PCA)
    importance_results_track = {'PCA': pca_importance}
    results_all_levels['track'] = importance_results_track
    
    # Visualizations
    receptor_output = output_dir / receptor
    receptor_output.mkdir(parents=True, exist_ok=True)
    
    # PCA biplot
    plot_pca_biplot(pca_model, X_scaled, feature_cols, 'Track', receptor, receptor_output)
    
    # Only show PCA importance (no comparison needed for single method)
    print(f"\n  Top 10 Track-level features (PCA):")
    for i, row in pca_importance.head(10).iterrows():
        print(f"    {i+1}. {row['feature']:<30s} ({row['importance']:.4f})")
    
    # ========================================================================
    # LEVEL 2: ROI-LEVEL (CELL-LEVEL - WITH UMAP CLUSTERING)
    # ========================================================================
    print(f"\n{'='*80}")
    print(f"LEVEL 2: ROI-LEVEL ANALYSIS (WITH UMAP CLUSTERING)")
    print(f"{'='*80}")
    
    df_roi, roi_feature_cols = aggregate_to_roi_level(df_tracks, feature_cols)
    
    if len(df_roi) > 10:  # Need enough samples
        results_roi = analyze_single_level(df_roi, roi_feature_cols, 'roi', receptor)
        
        importance_results_roi = {k: v for k, v in results_roi.items() 
                                 if isinstance(v, pd.DataFrame)}
        results_all_levels['roi'] = importance_results_roi
        
        # PCA biplot
        if 'pca_model' in results_roi and 'X_scaled' in results_roi:
            plot_pca_biplot(results_roi['pca_model'], results_roi['X_scaled'],
                           roi_feature_cols, 'ROI', receptor, receptor_output)
        
        plot_importance_comparison(importance_results_roi, 'ROI', receptor, receptor_output)
        if len(importance_results_roi) > 1:
            plot_consensus_heatmap(importance_results_roi, 'ROI', receptor, receptor_output)
        
        # Save UMAP coordinates and cluster labels to CSV
        if 'umap_coords' in results_roi and 'cluster_labels' in results_roi:
            print(f"\n  Saving UMAP results...")
            
            # Create DataFrame with UMAP coordinates and cluster labels
            umap_results_df = pd.DataFrame({
                'roi_id': df_roi['roi_id'].values,
                'patient': df_roi['patient'].values,
                'umap_1': results_roi['umap_coords'][:, 0],
                'umap_2': results_roi['umap_coords'][:, 1],
                'cluster': results_roi['cluster_labels']
            })
            
            # Save to CSV
            umap_csv = receptor_output / f'{receptor}_ROI_umap_coordinates.csv'
            umap_results_df.to_csv(umap_csv, index=False)
            print(f"    Saved UMAP coordinates: {umap_csv.name}")
            
            # Create UMAP scatter plot colored by clusters
            fig, ax = plt.subplots(figsize=(12, 10))
            
            # Get unique clusters
            unique_clusters = sorted(set(results_roi['cluster_labels']))
            n_clusters = len([c for c in unique_clusters if c != -1])
            
            # Use colors for clusters
            from matplotlib.colors import ListedColormap
            if n_clusters <= 10:
                colors = plt.cm.tab10(range(n_clusters + 1))
            else:
                colors = plt.cm.tab20(range(n_clusters + 1))
            
            # Plot each cluster
            for cluster_id in unique_clusters:
                mask = results_roi['cluster_labels'] == cluster_id
                label = 'Noise' if cluster_id == -1 else f'Cluster {cluster_id}'
                color = 'gray' if cluster_id == -1 else colors[cluster_id]
                alpha = 0.3 if cluster_id == -1 else 0.7
                
                ax.scatter(
                    results_roi['umap_coords'][mask, 0],
                    results_roi['umap_coords'][mask, 1],
                    c=[color],
                    label=label,
                    alpha=alpha,
                    s=30,
                    edgecolors='none'
                )
            
            ax.set_xlabel('UMAP 1', fontsize=FONT_SIZES['label'], fontweight='bold')
            ax.set_ylabel('UMAP 2', fontsize=FONT_SIZES['label'], fontweight='bold')
            ax.set_title(f'UMAP - ROI Level - {receptor}\n{n_clusters} Clusters', 
                        fontsize=FONT_SIZES['subtitle'], fontweight='bold')
            ax.legend(loc='best', framealpha=0.9)
            ax.grid(True, alpha=0.3)
            
            plt.tight_layout()
            umap_plot = receptor_output / f'{receptor}_ROI_umap_clusters.png'
            plt.savefig(umap_plot, dpi=300, bbox_inches='tight')
            plt.close()
            print(f"    Saved UMAP plot: {umap_plot.name}")
            
            # Create cluster difference visualizations
            # Need to get the original feature matrix (before UMAP cleaning)
            X_roi = df_roi[roi_feature_cols].values
            
            # Remove rows that were filtered during UMAP computation
            # (match the cleaning done in compute_umap_embedding)
            valid_mask = ~(np.isnan(X_roi).any(axis=1) | np.isinf(X_roi).any(axis=1))
            X_roi_clean = X_roi[valid_mask]
            
            # The cluster labels should match the cleaned data
            if len(X_roi_clean) == len(results_roi['cluster_labels']):
                plot_cluster_feature_differences(
                    X_roi_clean, 
                    roi_feature_cols,
                    results_roi['cluster_labels'],
                    'ROI',
                    receptor,
                    receptor_output
                )
            else:
                print(f"    WARNING: Data size mismatch, skipping cluster difference plots")
    else:
        print(f"  ⚠ Not enough ROIs ({len(df_roi)}) for analysis")
    
    # ========================================================================
    # LEVEL 3: PATIENT-LEVEL (PCA ONLY - NO UMAP CLUSTERING)
    # ========================================================================
    print(f"\n{'='*80}")
    print(f"LEVEL 3: PATIENT-LEVEL ANALYSIS (PCA ONLY)")
    print(f"{'='*80}")
    
    df_patient, patient_feature_cols = aggregate_to_patient_level(df_roi, roi_feature_cols)
    
    if len(df_patient) >= 3:  # Need minimum patients
        # For patient level: only compute PCA, skip UMAP clustering (too few samples)
        results_patient = {}
        
        # Prepare feature matrix
        X_patient = df_patient[patient_feature_cols].values
        if np.any(np.isnan(X_patient)) or np.any(np.isinf(X_patient)):
            print("  WARNING: NaN or Inf values detected, removing...")
            valid_mask = ~(np.isnan(X_patient).any(axis=1) | np.isinf(X_patient).any(axis=1))
            X_patient = X_patient[valid_mask]
            df_patient = df_patient.loc[df_patient.index[valid_mask]].copy()
            print(f"    Remaining samples: {len(X_patient)}")
        
        # Only compute PCA for patient level
        pca_importance, pca_model, pca_scaler, X_scaled = compute_pca_importance(X_patient, patient_feature_cols)
        results_patient['PCA'] = pca_importance
        results_patient['pca_model'] = pca_model
        results_patient['X_scaled'] = X_scaled
        
        # Extract importance results for visualization (only PCA)
        importance_results_patient = {'PCA': pca_importance}
        results_all_levels['patient'] = importance_results_patient
        
        # PCA biplot
        plot_pca_biplot(pca_model, X_scaled, patient_feature_cols, 'Patient', receptor, receptor_output)
        
        # Only show PCA importance
        print(f"\n  Top 10 Patient-level features (PCA):")
        for i, row in pca_importance.head(10).iterrows():
            print(f"    {i+1}. {row['feature']:<30s} ({row['importance']:.4f})")
    else:
        print(f"  ⚠ Not enough patients ({len(df_patient)}) for analysis")
    
    # Save results to CSV
    for level_name, level_results in results_all_levels.items():
        for method_name, df_imp in level_results.items():
            csv_file = receptor_output / f'{receptor}_{level_name}_{method_name}_importance.csv'
            df_imp.to_csv(csv_file, index=False)
    
    print(f"\n✓ Completed analysis for {receptor}")
    print(f"  Output directory: {receptor_output}")
    
    return results_all_levels


def main():
    """Main execution function."""
    # Configuration
    base_folder = results_base()
    output_dir = output_feature_importance() / "comprehensive"
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Receptors to analyze
    receptors = ['FLT', 'TIM', 'Tala', 'Vada']
    
    print(f"\n{'#'*100}")
    print(f"# COMPREHENSIVE FEATURE IMPORTANCE ANALYSIS")
    print(f"# Focus: UNTREATED PATIENTS ONLY (suffix A)")
    print(f"# Receptors: {', '.join(receptors)}")
    print(f"# Methods: PCA, UMAP+Clustering+Differential Analysis")
    print(f"# Levels: Track, ROI (Cell), Patient")
    print(f"{'#'*100}")
    
    # Store all results for cross-receptor comparison
    all_results = {}
    
    # Analyze each receptor
    for receptor in receptors:
        try:
            results = analyze_receptor_all_levels(base_folder, receptor, output_dir)
            all_results[receptor] = results
        except Exception as e:
            print(f"\n✗ ERROR analyzing {receptor}: {e}")
            traceback.print_exc()
            continue
    
    # ========================================================================
    # CROSS-RECEPTOR COMPARISONS
    # ========================================================================
    if len(all_results) > 1:
        print(f"\n{'='*100}")
        print(f"GENERATING CROSS-RECEPTOR COMPARISONS")
        print(f"{'='*100}")
        
        comparison_dir = output_dir / 'cross_receptor_comparisons'
        comparison_dir.mkdir(exist_ok=True)
        
        # For each level and method, create cross-receptor comparison
        levels = ['track', 'roi', 'patient']
        methods = ['PCA', 'Differential']  # Only 2 methods now
        
        for level in levels:
            for method in methods:
                try:
                    plot_cross_receptor_comparison(all_results, level, method, comparison_dir)
                except Exception as e:
                    print(f"  Could not create {level}-{method} comparison: {e}")
    
    print(f"\n{'='*100}")
    print(f"ANALYSIS COMPLETE")
    print(f"{'='*100}")
    print(f"Output directory: {output_dir}")
    print(f"\nGenerated:")
    print(f"  - Per-receptor feature importance rankings (CSV)")
    print(f"  - PCA biplots showing top 10 features (PNG)")
    print(f"  - Method comparison plots (PCA vs Differential) (PNG)")
    print(f"  - Consensus ranking heatmaps (PNG)")
    print(f"  - Cross-receptor comparison heatmaps (PNG)")
    print(f"  - UMAP coordinates and cluster assignments (CSV)")
    print(f"  - UMAP cluster scatter plots (PNG)")
    print(f"  - Cluster feature difference visualizations:")
    print(f"      * Violin plots showing distributions per cluster")
    print(f"      * Box plots showing medians and quartiles")
    print(f"      * Heatmaps showing normalized mean values per cluster")
    print(f"{'='*100}\n")


if __name__ == '__main__':
    main()
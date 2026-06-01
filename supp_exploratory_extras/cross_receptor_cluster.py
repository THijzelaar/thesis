"""
Cross-Receptor Cluster Differential Analysis with UMAP Visualization
====================================================================

This script:
1. Loads pre-computed UMAP embeddings and cluster labels from comprehensive analysis
2. Loads ROI-level aggregated data (untreated patients only)
3. Colors the UMAP by different metrics to show cluster patterns
4. Identifies metrics with strongest cluster differentiation
5. Analyzes consistency across receptors

Key change: Uses existing UMAP/clustering results instead of recomputing them.

Selection criteria for best metrics:
- Most differential between clusters (high H-statistic)
- Can optionally filter by consistency across receptors
- Excludes _std metrics (focuses on mean/median)

Author: Analysis Pipeline
Date: 2026-02-12
"""

import sys
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from typing import Dict, List, Tuple, Optional
import warnings
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import HDBSCAN
from umap import UMAP
from scipy.stats import kruskal

# Import constants and styling
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from utils.constants import FP_NAMES
from utils import setup_plot_style
from utils.config import leukemia_split_results, get_output_path
from utils import FONT_SIZES

warnings.filterwarnings('ignore')
setup_plot_style('paper')  # Use professional paper style

# ============================================================================
# CONFIGURATION
# ============================================================================

# UMAP and clustering settings (matching confinement analysis)
UMAP_N_NEIGHBORS = 50
UMAP_MIN_DIST = 0.05
HDBSCAN_MIN_CLUSTER_SIZE_PERCENT = 0.02  # 2% of data points
HDBSCAN_MIN_SAMPLES = 5

RECEPTORS = ['FLT', 'TIM', 'Tala', 'Vada']
RANDOM_SEED = 42
DPI = 300

# Analysis settings
TOP_N_METRICS_PER_RECEPTOR = 50  # Number of top metrics per receptor to consider
TOP_N_CONSENSUS = 20  # Number of consensus metrics to visualize
EXCLUDE_STD = True  # Exclude _std metrics
MIN_RECEPTOR_APPEARANCES = 2  # Metric must appear in at least N receptors


# ============================================================================
# DATA LOADING
# ============================================================================

def load_untreated_patients_data(base_folder: Path, receptor: str) -> Tuple[pd.DataFrame, List[str]]:
    """
    Load track-level data for untreated patients (A suffix) only.
    Excludes B and H patients.
    Matches the structure from comprehensive_feature_importance_analysis.py.
    """
    print(f"\n  Loading {receptor} data (untreated patients only)...")
    
    receptor_folder = base_folder / receptor
    if not receptor_folder.exists():
        print(f"    WARNING: Receptor folder not found: {receptor_folder}")
        return pd.DataFrame(), []
    
    # Find all patient folders
    patient_folders = sorted([d for d in receptor_folder.glob('Patient *') if d.is_dir()])
    
    # Filter to only 'A' suffix patients (untreated)
    untreated_folders = []
    for folder in patient_folders:
        patient_name = folder.name  # e.g., "Patient 2A"
        parts = patient_name.split()
        if len(parts) == 2 and parts[1].endswith('A'):
            untreated_folders.append(folder)
    
    if not untreated_folders:
        print(f"    WARNING: No untreated patients found for {receptor}")
        return pd.DataFrame(), []
    
    print(f"    Found {len(untreated_folders)} untreated patients: {', '.join([f.name for f in untreated_folders])}")
    
    all_tracks = []
    
    for patient_folder in untreated_folders:
        patient_name = patient_folder.name
        patient_num = patient_name.split()[1][:-1]  # Extract number without 'A'
        
        # Find all ROI folders
        roi_folders = sorted([d for d in patient_folder.glob('ROIspotsred_*_split') if d.is_dir()])
        
        if not roi_folders:
            print(f"    WARNING: No ROI folders in {patient_name}")
            continue
        
        # Load tracks from each ROI
        for roi_folder in roi_folders:
            csv_files = list(roi_folder.glob('*_all_tracks_features.csv'))
            
            if not csv_files:
                continue
            
            csv_file = csv_files[0]
            
            try:
                df = pd.read_csv(csv_file)
                df['patient_id'] = patient_name
                df['patient_num'] = patient_num
                df['roi_id'] = f"{patient_num}_A_{roi_folder.name}"
                all_tracks.append(df)
            except Exception as e:
                print(f"    WARNING: Could not load {csv_file.name}: {e}")
    
    if not all_tracks:
        print(f"    No data loaded for {receptor}")
        return pd.DataFrame(), []
    
    df_all = pd.concat(all_tracks, ignore_index=True)
    
    # Filter to feature columns
    available_features = [f for f in FP_NAMES if f in df_all.columns]
    
    if not available_features:
        print(f"    WARNING: No matching features found in data!")
        print(f"    Available columns: {list(df_all.columns)[:10]}...")
        return pd.DataFrame(), []
    
    metadata_cols = ['patient_id', 'roi_id']
    df_filtered = df_all[metadata_cols + available_features].copy()
    
    # Convert to numeric and remove NaN/Inf
    for col in available_features:
        df_filtered[col] = pd.to_numeric(df_filtered[col], errors='coerce')
        df_filtered[col] = df_filtered[col].replace([np.inf, -np.inf], np.nan)
    
    n_before = len(df_filtered)
    df_filtered = df_filtered.dropna(subset=available_features)
    n_after = len(df_filtered)
    
    print(f"    Tracks: {n_after} (removed {n_before - n_after} with NaN/Inf)")
    print(f"    Features: {len(available_features)}")
    print(f"    ROIs: {df_filtered['roi_id'].nunique()}")
    
    return df_filtered, available_features


def aggregate_to_roi_level(df_tracks: pd.DataFrame, feature_cols: List[str]) -> Tuple[pd.DataFrame, List[str]]:
    """
    Aggregate track-level data to ROI (cell) level.
    Returns aggregated DataFrame and list of aggregated feature names.
    """
    print(f"  Aggregating to ROI level...")
    
    # Compute aggregations
    agg_data = {'patient_id': [], 'roi_id': []}
    
    for (patient_id, roi_id), group in df_tracks.groupby(['patient_id', 'roi_id']):
        agg_data['patient_id'].append(patient_id)
        agg_data['roi_id'].append(roi_id)
        
        for feat in feature_cols:
            if f'{feat}_mean' not in agg_data:
                agg_data[f'{feat}_mean'] = []
                agg_data[f'{feat}_median'] = []
                agg_data[f'{feat}_std'] = []
            
            agg_data[f'{feat}_mean'].append(group[feat].mean())
            agg_data[f'{feat}_median'].append(group[feat].median())
            agg_data[f'{feat}_std'].append(group[feat].std())
    
    df_roi = pd.DataFrame(agg_data)
    
    # Get aggregated feature names
    agg_feature_cols = [col for col in df_roi.columns if col not in ['patient_id', 'roi_id']]
    
    # Remove rows with NaN/Inf
    n_before = len(df_roi)
    df_roi = df_roi.replace([np.inf, -np.inf], np.nan)
    df_roi = df_roi.dropna()
    n_after = len(df_roi)
    
    print(f"    ROIs: {n_after} (removed {n_before - n_after} with NaN/Inf)")
    print(f"    Aggregated features: {len(agg_feature_cols)}")
    
    return df_roi, agg_feature_cols


# ============================================================================
# COMPUTE UMAP AND CLUSTERING
# ============================================================================

def compute_umap_and_clusters(df_roi: pd.DataFrame, 
                              feature_cols: List[str]) -> Tuple[np.ndarray, np.ndarray]:
    """
    Compute UMAP embedding and HDBSCAN clustering with exact settings from confinement analysis.
    
    Preprocessing:
    1. Handle inf/NaN values
    2. Remove zero-variance features
    3. Standard scaling
    
    UMAP settings: n_neighbors=50, min_dist=0.05, random_state=42
    HDBSCAN: min_cluster_size=2% of data, min_samples=5
    
    Returns:
    - embedding: UMAP coordinates (N, 2)
    - cluster_labels: HDBSCAN cluster assignments
    """
    print(f"  Computing UMAP and clustering with confinement analysis settings...")
    print(f"    UMAP: n_neighbors={UMAP_N_NEIGHBORS}, min_dist={UMAP_MIN_DIST}")
    print(f"    HDBSCAN: min_cluster_size={HDBSCAN_MIN_CLUSTER_SIZE_PERCENT*100:.1f}%, min_samples={HDBSCAN_MIN_SAMPLES}")
    
    # Extract feature matrix
    X = df_roi[feature_cols].values
    n_samples = X.shape[0]
    
    print(f"    Input shape: {X.shape} ({n_samples} ROIs, {len(feature_cols)} features)")
    
    # ========================================================================
    # PREPROCESSING (matching confinement analysis)
    # ========================================================================
    
    # 1. Replace inf with NaN
    X = np.where(np.isinf(X), np.nan, X)
    
    # 2. Impute NaN with median (per feature)
    from sklearn.impute import SimpleImputer
    imputer = SimpleImputer(strategy='median')
    X = imputer.fit_transform(X)
    
    # 3. Remove zero-variance features
    feature_std = np.std(X, axis=0)
    valid_features = feature_std > 0
    X = X[:, valid_features]
    n_removed = len(feature_cols) - X.shape[1]
    
    print(f"    Removed {n_removed} zero-variance features → {X.shape[1]} features remaining")
    
    # 4. Standard scaling
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    print(f"    Preprocessed shape: {X_scaled.shape}")
    
    # ========================================================================
    # UMAP EMBEDDING
    # ========================================================================
    
    print(f"    Computing UMAP...")
    umap_model = UMAP(
        n_neighbors=UMAP_N_NEIGHBORS,
        min_dist=UMAP_MIN_DIST,
        n_components=2,
        random_state=RANDOM_SEED,
        metric='euclidean'
    )
    
    embedding = umap_model.fit_transform(X_scaled)
    
    print(f"    UMAP embedding: {embedding.shape}")
    
    # ========================================================================
    # HDBSCAN CLUSTERING ON UMAP COORDINATES
    # ========================================================================
    
    print(f"    Clustering on UMAP coordinates...")
    min_cluster_size = max(int(n_samples * HDBSCAN_MIN_CLUSTER_SIZE_PERCENT), 2)
    
    hdbscan_model = HDBSCAN(
        min_cluster_size=min_cluster_size,
        min_samples=HDBSCAN_MIN_SAMPLES,
        metric='euclidean'
    )
    
    cluster_labels = hdbscan_model.fit_predict(embedding)  # Cluster on UMAP coordinates
    
    n_clusters = len(set(cluster_labels)) - (1 if -1 in cluster_labels else 0)
    n_noise = (cluster_labels == -1).sum()
    
    print(f"    Clusters found: {n_clusters} (noise: {n_noise}/{n_samples})")
    
    return embedding, cluster_labels


# ============================================================================
# DIFFERENTIAL ANALYSIS
# ============================================================================

def compute_metric_differential_importance(df_roi: pd.DataFrame, 
                                          feature_cols: List[str],
                                          cluster_labels: np.ndarray) -> pd.DataFrame:
    """
    Compute how differential each metric is across clusters using Kruskal-Wallis.
    This identifies which metrics best separate the clusters.
    """
    print(f"  Computing differential importance for {len(feature_cols)} metrics...")
    
    unique_clusters = [c for c in set(cluster_labels) if c != -1]
    n_clusters = len(unique_clusters)
    
    if n_clusters < 2:
        print(f"    WARNING: Only {n_clusters} cluster(s), skipping differential analysis")
        return pd.DataFrame({'metric': feature_cols, 'h_statistic': 0.0, 'p_value': 1.0})
    
    results = []
    
    for metric in feature_cols:
        metric_values = df_roi[metric].values
        
        # Split by cluster (exclude noise)
        groups = [metric_values[cluster_labels == c] for c in unique_clusters]
        
        try:
            h_stat, p_val = kruskal(*groups)
            
            # Effect size (eta-squared approximation)
            n_total = sum(len(g) for g in groups)
            eta_squared = (h_stat - n_clusters + 1) / (n_total - n_clusters) if n_total > n_clusters else 0
            eta_squared = max(0, min(1, eta_squared))
            
        except Exception as e:
            h_stat, p_val, eta_squared = 0, 1.0, 0
        
        results.append({
            'metric': metric,
            'h_statistic': h_stat,
            'p_value': p_val,
            'effect_size': eta_squared
        })
    
    df_results = pd.DataFrame(results)
    df_results = df_results.sort_values('h_statistic', ascending=False)
    
    print(f"    Computed differential importance for all metrics")
    print(f"    Top metric: {df_results.iloc[0]['metric']} (H={df_results.iloc[0]['h_statistic']:.2f})")
    
    return df_results


# ============================================================================
# VISUALIZATION
# ============================================================================

def plot_single_receptor_single_metric(embedding: np.ndarray,
                                        df_roi: pd.DataFrame,
                                        metric: str,
                                        receptor: str,
                                        output_file: Path):
    """
    Plot a single UMAP for one receptor colored by one metric.
    Saves as individual SVG file with professional paper-quality styling.
    
    Parameters:
    -----------
    embedding : np.ndarray
        UMAP coordinates (N, 2)
    df_roi : pd.DataFrame
        ROI-level data
    metric : str
        Metric to visualize
    receptor : str
        Receptor name
    output_file : Path
        Output file path
    """
    if metric not in df_roi.columns:
        print(f"    WARNING: {metric} not in {receptor} data, skipping...")
        return False
    
    metric_values = df_roi[metric].values
    
    # Create figure with same size as confinement analysis
    fig, ax = plt.subplots(figsize=(12, 10))
    
    # Create scatter plot with exact same styling as confinement analysis
    scatter = ax.scatter(
        embedding[:, 0], embedding[:, 1],
        c=metric_values,
        cmap='viridis',
        alpha=0.7,
        s=80,  # Same size as confinement analysis
        edgecolors='black',
        linewidth=0.5,
        rasterized=True
    )
    
    # Styling - exact match to confinement analysis
    ax.set_xlabel('UMAP 1', fontsize=FONT_SIZES['subtitle'], fontweight='bold')
    ax.set_ylabel('UMAP 2', fontsize=FONT_SIZES['subtitle'], fontweight='bold')
    ax.set_title(f'{receptor}', fontsize=FONT_SIZES['annotation'], fontweight='bold')
    ax.set_aspect('equal', adjustable='datalim')
    ax.grid(False)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    
    # Colorbar with exact same styling as confinement analysis
    cbar = plt.colorbar(scatter, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label(metric, fontsize=FONT_SIZES['label'], fontweight='bold')
    
    plt.tight_layout()
    
    # Save as SVG with same settings
    plt.savefig(output_file, format='svg', bbox_inches='tight', dpi=300)
    plt.close()
    
    return True


def create_per_receptor_top_metrics_plots(all_embeddings: Dict[str, np.ndarray],
                                           all_df_roi: Dict[str, pd.DataFrame],
                                           all_receptor_results: Dict[str, pd.DataFrame],
                                           output_dir: Path,
                                           n_top_per_receptor: int = 8):
    """
    Create visualizations showing the most striking cluster differences for each receptor.
    For each receptor, plot the top N metrics that best differentiate its clusters.
    
    Creates one subfolder per receptor with individual SVGs for each top metric.
    
    Parameters:
    -----------
    all_embeddings : dict
        Dictionary mapping receptor -> UMAP embedding
    all_df_roi : dict
        Dictionary mapping receptor -> ROI dataframe
    all_receptor_results : dict
        Dictionary mapping receptor -> differential importance results
    output_dir : Path
        Output directory
    n_top_per_receptor : int
        Number of top metrics to visualize per receptor (default: 8)
    """
    print(f"\n  Creating per-receptor top differential metric plots...")
    print(f"  Each receptor gets its own folder with {n_top_per_receptor} SVGs (most striking cluster differences)")
    print()
    
    # Create main output directory
    per_receptor_dir = output_dir / 'per_receptor_top_metrics'
    per_receptor_dir.mkdir(parents=True, exist_ok=True)
    
    # Process each receptor
    for receptor in RECEPTORS:
        if receptor not in all_embeddings or receptor not in all_df_roi or receptor not in all_receptor_results:
            print(f"  {receptor}: No data available, skipping...")
            continue
        
        print(f"\n  {receptor}:")
        
        embedding = all_embeddings[receptor]
        df_roi = all_df_roi[receptor]
        df_results = all_receptor_results[receptor]
        
        # Get top N metrics for this receptor
        top_metrics_receptor = df_results.head(n_top_per_receptor)['metric'].tolist()
        
        # Create receptor subfolder
        receptor_folder = per_receptor_dir / receptor
        receptor_folder.mkdir(exist_ok=True)
        
        print(f"    Top {len(top_metrics_receptor)} most differential metrics:")
        
        # Plot each metric
        n_plotted = 0
        for rank, metric in enumerate(top_metrics_receptor, 1):
            if metric not in df_roi.columns:
                print(f"      {rank}. {metric:<45} ✗ Not available")
                continue
            
            # Get H-statistic and p-value
            metric_info = df_results[df_results['metric'] == metric].iloc[0]
            h_stat = metric_info['h_statistic']
            p_val = metric_info['p_value']
            
            # Create filename
            safe_metric_name = metric.replace('/', '_').replace(' ', '_').replace(':', '_').replace('(', '').replace(')', '')
            output_file = receptor_folder / f'{rank:02d}_{safe_metric_name}.svg'
            
            # Plot
            success = plot_single_receptor_single_metric(
                embedding, df_roi, metric, receptor, output_file
            )
            
            if success:
                n_plotted += 1
                print(f"      {rank}. {metric:<45} H={h_stat:>7.2f}  p={p_val:.4f}  ✓")
        
        print(f"    ✓ Saved {n_plotted}/{len(top_metrics_receptor)} plots to: {receptor_folder}")
    
    print(f"\n  ✓ Completed per-receptor visualizations: {per_receptor_dir}")


def create_metric_folders_with_receptor_plots(all_embeddings: Dict[str, np.ndarray],
                                               all_df_roi: Dict[str, pd.DataFrame],
                                               top_metrics: List[str],
                                               output_dir: Path):
    """
    Create folders for each metric, with 4 SVGs (one per receptor) inside.
    All receptors in a folder are colored by the same metric.
    
    Folder structure:
    metric_01_[metric_name]/
        FLT.svg
        TIM.svg
        Tala.svg
        Vada.svg
    metric_02_[metric_name]/
        ...
    """
    print(f"\n  Creating metric folders with receptor plots...")
    print(f"  Each folder contains 4 SVGs (one per receptor), all colored by the same metric")
    
    # Create main output directory
    metric_folders_dir = output_dir / 'metric_folders'
    metric_folders_dir.mkdir(parents=True, exist_ok=True)
    
    # Process each metric
    for metric_idx, metric in enumerate(top_metrics, 1):
        # Create safe folder name
        safe_metric_name = metric.replace('/', '_').replace(' ', '_').replace(':', '_').replace('(', '').replace(')', '')
        folder_name = f'metric_{metric_idx:02d}_{safe_metric_name}'
        metric_folder = metric_folders_dir / folder_name
        metric_folder.mkdir(exist_ok=True)
        
        print(f"\n  Metric {metric_idx}/{len(top_metrics)}: {metric}")
        print(f"    Folder: {folder_name}")
        
        # Plot each receptor
        n_plotted = 0
        for receptor in RECEPTORS:
            if receptor not in all_embeddings or receptor not in all_df_roi:
                print(f"      {receptor}: No data available")
                continue
            
            embedding = all_embeddings[receptor]
            df_roi = all_df_roi[receptor]
            
            output_file = metric_folder / f'{receptor}.svg'
            
            success = plot_single_receptor_single_metric(
                embedding, df_roi, metric, receptor, output_file
            )
            
            if success:
                n_plotted += 1
                print(f"      {receptor}: ✓ Saved")
            else:
                print(f"      {receptor}: ✗ Metric not available")
        
        print(f"    Created {n_plotted}/{len(RECEPTORS)} plots")
    
    print(f"\n  Completed! All metric folders saved to: {metric_folders_dir}")


def create_combined_top_metrics_figure(all_embeddings: Dict[str, np.ndarray],
                                       all_df_roi: Dict[str, pd.DataFrame],
                                       all_cluster_labels: Dict[str, np.ndarray],
                                       top_metrics: List[str],
                                       output_dir: Path,
                                       n_metrics_to_show: int = 4):
    """
    Create a combined figure showing the top N most differential metrics across all receptors.
    Each row = one metric, each column = one receptor.
    Professional paper-quality figure in SVG format.
    
    Parameters:
    -----------
    all_embeddings : dict
        Dictionary mapping receptor -> UMAP embedding
    all_df_roi : dict
        Dictionary mapping receptor -> ROI dataframe
    all_cluster_labels : dict
        Dictionary mapping receptor -> cluster labels
    top_metrics : list
        List of top differential metrics (sorted by importance)
    output_dir : Path
        Output directory
    n_metrics_to_show : int
        Number of top metrics to show (default: 4)
    """
    print(f"\n  Creating combined figure for top {n_metrics_to_show} metrics across all receptors...")
    
    n_metrics = min(n_metrics_to_show, len(top_metrics))
    n_receptors = len(RECEPTORS)
    
    # Create figure with subplots
    fig, axes = plt.subplots(n_metrics, n_receptors, 
                             figsize=(5 * n_receptors, 5 * n_metrics))
    
    # Ensure axes is 2D
    if n_metrics == 1:
        axes = axes.reshape(1, -1)
    if n_receptors == 1:
        axes = axes.reshape(-1, 1)
    
    # Plot each metric across all receptors
    for metric_idx, metric in enumerate(top_metrics[:n_metrics]):
        for receptor_idx, receptor in enumerate(RECEPTORS):
            ax = axes[metric_idx, receptor_idx]
            
            if receptor not in all_df_roi or receptor not in all_embeddings:
                ax.axis('off')
                ax.text(0.5, 0.5, f'{receptor}\nNo data', 
                       ha='center', va='center', fontsize=FONT_SIZES['label'])
                continue
            
            embedding = all_embeddings[receptor]
            df_roi = all_df_roi[receptor]
            cluster_labels = all_cluster_labels[receptor]
            
            # Check if metric exists in this receptor's data
            if metric not in df_roi.columns:
                ax.axis('off')
                ax.text(0.5, 0.5, f'{receptor}\n{metric}\nNot available', 
                       ha='center', va='center', fontsize=FONT_SIZES['tick'])
                continue
            
            metric_values = df_roi[metric].values
            
            # Create scatter plot
            scatter = ax.scatter(
                embedding[:, 0], embedding[:, 1],
                c=metric_values,
                cmap='viridis',
                s=60,
                alpha=0.7,
                edgecolors='black',
                linewidth=0.3,
                rasterized=True
            )
            
            # Styling
            ax.set_xlabel('UMAP 1', fontsize=FONT_SIZES['tick'], fontweight='bold')
            ax.set_ylabel('UMAP 2', fontsize=FONT_SIZES['tick'], fontweight='bold')
            ax.set_aspect('equal', adjustable='datalim')
            ax.grid(False)
            ax.spines['top'].set_visible(False)
            ax.spines['right'].set_visible(False)
            
            # Title: receptor name for top row, empty for others
            if metric_idx == 0:
                ax.set_title(receptor, fontsize=FONT_SIZES['subtitle'], fontweight='bold', pad=10)
            
            # Y-axis label: metric name for leftmost column
            if receptor_idx == 0:
                # Shorten metric name if too long
                metric_short = metric if len(metric) < 30 else metric[:27] + '...'
                ax.text(-0.15, 0.5, metric_short, 
                       transform=ax.transAxes,
                       rotation=90, va='center', ha='right',
                       fontsize=FONT_SIZES['label'], fontweight='bold')
            
            # Add colorbar for rightmost column
            if receptor_idx == n_receptors - 1:
                cbar = plt.colorbar(scatter, ax=ax, fraction=0.046, pad=0.04)
                cbar.ax.tick_params(labelsize=8)
    
    # Overall title
    fig.suptitle(f'Top {n_metrics} Most Differential Metrics Across Receptors\n(Untreated Patients Only)',
                fontsize=FONT_SIZES['tick'], fontweight='bold', y=0.995)
    
    plt.tight_layout()
    
    # Save as SVG
    output_file = output_dir / f'combined_top_{n_metrics}_metrics_all_receptors.svg'
    plt.savefig(output_file, format='svg', bbox_inches='tight', dpi=300)
    plt.close()
    
    print(f"    Saved combined figure: {output_file}")


# ============================================================================
# METRIC SELECTION
# ============================================================================

def select_top_metrics_cross_receptor_consensus(all_receptor_results: Dict[str, pd.DataFrame],
                                                top_n_per_receptor: int = 50,
                                                top_n_consensus: int = 20,
                                                exclude_std: bool = True,
                                                min_appearances: int = 2) -> Tuple[List[str], pd.DataFrame]:
    """
    Find metrics that consistently differentiate clusters across receptors.
    
    Strategy:
    1. For each receptor, rank ALL metrics by H-statistic (cluster differentiation)
    2. Take top N metrics from each receptor
    3. Find metrics that appear in top N for multiple receptors
    4. Rank by: appearances, then average rank, then average H-statistic
    
    Parameters:
    -----------
    all_receptor_results : dict
        Dictionary mapping receptor -> DataFrame with differential importance results
    top_n_per_receptor : int
        Number of top metrics to consider from each receptor
    top_n_consensus : int
        Number of final consensus metrics to return
    exclude_std : bool
        Whether to exclude _std metrics
    min_appearances : int
        Minimum number of receptors a metric must appear in
    
    Returns:
    --------
    top_consensus_metrics : list
        List of top consensus metric names
    df_consensus : DataFrame
        Full ranking with statistics
    """
    print(f"\n{'='*80}")
    print(f"CROSS-RECEPTOR CONSENSUS ANALYSIS")
    print(f"{'='*80}\n")
    print(f"Strategy: Find metrics that consistently differentiate clusters")
    print(f"  - Consider top {top_n_per_receptor} metrics per receptor")
    print(f"  - Require appearance in ≥{min_appearances} receptors")
    print(f"  - Select top {top_n_consensus} consensus metrics")
    print()
    
    # Step 1: Get top N metrics per receptor
    receptor_top_metrics = {}
    
    print("Step 1: Identifying top metrics per receptor")
    print("-" * 60)
    
    for receptor, df_results in all_receptor_results.items():
        # Filter out _std if requested
        if exclude_std:
            df_filtered = df_results[~df_results['metric'].str.endswith('_std')].copy()
        else:
            df_filtered = df_results.copy()
        
        # Get top N
        top_metrics = df_filtered.head(top_n_per_receptor)
        receptor_top_metrics[receptor] = top_metrics
        
        print(f"\n{receptor}: Top {len(top_metrics)} metrics by cluster differentiation (H-statistic)")
        for idx, (_, row) in enumerate(top_metrics.head(10).iterrows(), 1):
            print(f"  {idx:2d}. {row['metric']:<45} H={row['h_statistic']:>7.2f}  p={row['p_value']:.4f}")
    
    print()
    
    # Step 2: Count appearances and compute statistics
    print("\nStep 2: Computing cross-receptor statistics")
    print("-" * 60)
    
    metric_stats = {}
    
    for receptor, df_top in receptor_top_metrics.items():
        for rank, (_, row) in enumerate(df_top.iterrows(), 1):
            metric = row['metric']
            h_stat = row['h_statistic']
            p_val = row['p_value']
            
            if metric not in metric_stats:
                metric_stats[metric] = {
                    'appearances': 0,
                    'ranks': [],
                    'h_statistics': [],
                    'p_values': [],
                    'receptors': []
                }
            
            metric_stats[metric]['appearances'] += 1
            metric_stats[metric]['ranks'].append(rank)
            metric_stats[metric]['h_statistics'].append(h_stat)
            metric_stats[metric]['p_values'].append(p_val)
            metric_stats[metric]['receptors'].append(receptor)
    
    # Step 3: Create ranking dataframe
    consensus_data = []
    
    for metric, stats in metric_stats.items():
        # Only include metrics that appear in minimum number of receptors
        if stats['appearances'] >= min_appearances:
            consensus_data.append({
                'metric': metric,
                'appearances': stats['appearances'],
                'avg_rank': np.mean(stats['ranks']),
                'median_rank': np.median(stats['ranks']),
                'best_rank': np.min(stats['ranks']),
                'avg_h_statistic': np.mean(stats['h_statistics']),
                'max_h_statistic': np.max(stats['h_statistics']),
                'avg_p_value': np.mean(stats['p_values']),
                'receptors': ', '.join(stats['receptors'])
            })
    
    df_consensus = pd.DataFrame(consensus_data)
    
    if len(df_consensus) == 0:
        print(f"\nWARNING: No metrics found appearing in ≥{min_appearances} receptors!")
        print(f"Lowering requirement to 1 receptor...")
        min_appearances = 1
        
        consensus_data = []
        for metric, stats in metric_stats.items():
            consensus_data.append({
                'metric': metric,
                'appearances': stats['appearances'],
                'avg_rank': np.mean(stats['ranks']),
                'median_rank': np.median(stats['ranks']),
                'best_rank': np.min(stats['ranks']),
                'avg_h_statistic': np.mean(stats['h_statistics']),
                'max_h_statistic': np.max(stats['h_statistics']),
                'avg_p_value': np.mean(stats['p_values']),
                'receptors': ', '.join(stats['receptors'])
            })
        df_consensus = pd.DataFrame(consensus_data)
    
    # Sort by: appearances (descending), then avg_rank (ascending), then avg_h_statistic (descending)
    df_consensus = df_consensus.sort_values(
        by=['appearances', 'avg_rank', 'avg_h_statistic'],
        ascending=[False, True, False]
    )
    
    # Step 4: Select top consensus metrics
    top_consensus_metrics = df_consensus.head(top_n_consensus)['metric'].tolist()
    
    print(f"\nFound {len(df_consensus)} metrics appearing in ≥{min_appearances} receptors")
    print()
    print("=" * 80)
    print(f"TOP {top_n_consensus} CONSENSUS METRICS")
    print("=" * 80)
    print()
    
    for idx, (_, row) in enumerate(df_consensus.head(top_n_consensus).iterrows(), 1):
        print(f"{idx:2d}. {row['metric']:<45}")
        print(f"    Appears in: {int(row['appearances'])}/{len(RECEPTORS)} receptors ({row['receptors']})")
        print(f"    Avg rank: {row['avg_rank']:>5.1f}  Best rank: {int(row['best_rank']):>3}")
        print(f"    Avg H: {row['avg_h_statistic']:>6.2f}  Max H: {row['max_h_statistic']:>6.2f}")
        print()
    
    return top_consensus_metrics, df_consensus


# ============================================================================
# CROSS-RECEPTOR ANALYSIS
# ============================================================================

def create_cross_receptor_heatmap(all_receptor_results: Dict[str, pd.DataFrame],
                                  top_metrics: List[str],
                                  output_dir: Path):
    """
    Create heatmap showing H-statistics for top metrics across receptors.
    """
    print(f"  Creating cross-receptor comparison heatmap...")
    
    # Build matrix
    matrix_data = []
    for metric in top_metrics:
        row = {'Metric': metric}
        for receptor in RECEPTORS:
            df = all_receptor_results[receptor]
            h_val = df[df['metric'] == metric]['h_statistic'].values
            row[receptor] = h_val[0] if len(h_val) > 0 else 0
        matrix_data.append(row)
    
    df_matrix = pd.DataFrame(matrix_data)
    df_matrix = df_matrix.set_index('Metric')
    
    # Plot
    fig, ax = plt.subplots(figsize=(10, max(8, len(top_metrics) * 0.4)))
    
    sns.heatmap(df_matrix, annot=True, fmt='.1f', cmap='YlOrRd',
                cbar_kws={'label': 'H-statistic (cluster differentiation)'},
                ax=ax, vmin=0)
    
    ax.set_title(f'Top {len(top_metrics)} Metrics - Cluster Differentiation Across Receptors\n'
                 f'(Untreated patients only)',
                fontsize=FONT_SIZES['tick'], fontweight='bold', pad=20)
    ax.set_xlabel('Receptor', fontsize=FONT_SIZES['label'])
    ax.set_ylabel('Metric', fontsize=FONT_SIZES['label'])
    
    plt.tight_layout()
    
    output_file = output_dir / 'cross_receptor_heatmap.png'
    plt.savefig(output_file, dpi=DPI, bbox_inches='tight')
    plt.close()
    
    print(f"    Saved heatmap: {output_file}")
    
    # Save CSV
    csv_file = output_dir / 'cross_receptor_metrics.csv'
    df_matrix.to_csv(csv_file)
    print(f"    Saved data: {csv_file}")


def create_summary_report(all_receptor_results: Dict[str, pd.DataFrame],
                         top_metrics: List[str],
                         df_consensus: pd.DataFrame,
                         output_dir: Path):
    """
    Create text summary of the analysis.
    """
    report_lines = []
    report_lines.append("=" * 80)
    report_lines.append("CROSS-RECEPTOR CLUSTER DIFFERENTIAL ANALYSIS")
    report_lines.append("=" * 80)
    report_lines.append("")
    report_lines.append(f"Selection method: Cross-receptor consensus")
    report_lines.append(f"Receptors analyzed: {', '.join(RECEPTORS)}")
    report_lines.append(f"Data: Untreated patients only (A suffix)")
    report_lines.append(f"Top consensus metrics selected: {len(top_metrics)}")
    report_lines.append("")
    
    report_lines.append("=" * 80)
    report_lines.append(f"TOP {len(top_metrics)} CONSENSUS METRICS")
    report_lines.append("=" * 80)
    report_lines.append("")
    report_lines.append("These metrics consistently rank highly across all receptors.")
    report_lines.append("")
    
    for idx, (_, row) in enumerate(df_consensus.head(len(top_metrics)).iterrows(), 1):
        metric = row['metric']
        report_lines.append(f"{idx}. {metric}")
        report_lines.append(f"   Appears in: {int(row['appearances'])}/{len(RECEPTORS)} receptors")
        report_lines.append(f"   Average rank: {row['avg_rank']:.1f}")
        report_lines.append(f"   Average H-statistic: {row['avg_h_statistic']:.2f}")
        report_lines.append(f"   Receptors: {row['receptors']}")
        report_lines.append("-" * 60)
        
        for receptor in RECEPTORS:
            df = all_receptor_results[receptor]
            row_receptor = df[df['metric'] == metric]
            if not row_receptor.empty:
                h = row_receptor.iloc[0]['h_statistic']
                p = row_receptor.iloc[0]['p_value']
                rank = row_receptor.index[0] + 1
                report_lines.append(f"  {receptor:<10} Rank: {rank:>3}  H={h:>7.2f}  p={p:.4f}")
            else:
                report_lines.append(f"  {receptor:<10} Not in top metrics")
        
        report_lines.append("")
    
    report_lines.append("=" * 80)
    report_lines.append("PER-RECEPTOR SUMMARY")
    report_lines.append("=" * 80)
    report_lines.append("")
    
    for receptor in RECEPTORS:
        df = all_receptor_results[receptor]
        report_lines.append(f"{receptor}:")
        report_lines.append(f"  Total metrics: {len(df)}")
        report_lines.append(f"  Significant (p<0.05): {(df['p_value'] < 0.05).sum()}")
        top = df.iloc[0]
        report_lines.append(f"  Top metric: {top['metric']} (H={top['h_statistic']:.2f})")
        report_lines.append("")
    
    # Save
    report_file = output_dir / 'analysis_summary.txt'
    with open(report_file, 'w') as f:
        f.write('\n'.join(report_lines))
    
    print(f"  Saved summary: {report_file}")
    
    # Also print
    print("\n" + "\n".join(report_lines))


# ============================================================================
# MAIN PIPELINE
# ============================================================================

def main():
    """
    Main analysis pipeline with fresh UMAP computation and clustering.
    """
    # Setup paths
    data_dir = leukemia_split_results()
    output_dir = get_output_path('cross_receptor_analysis')
    output_dir.mkdir(parents=True, exist_ok=True)
    
    print("=" * 80)
    print("CROSS-RECEPTOR CLUSTER DIFFERENTIAL ANALYSIS WITH UMAP")
    print("=" * 80)
    print(f"\nData directory: {data_dir}")
    print(f"Output directory: {output_dir}")
    print(f"UMAP settings: n_neighbors={UMAP_N_NEIGHBORS}, min_dist={UMAP_MIN_DIST}")
    print(f"HDBSCAN: min_cluster_size={HDBSCAN_MIN_CLUSTER_SIZE_PERCENT*100:.1f}%, min_samples={HDBSCAN_MIN_SAMPLES}")
    print(f"Selection method: Cross-receptor consensus")
    print(f"Top N per receptor: {TOP_N_METRICS_PER_RECEPTOR}")
    print(f"Top consensus metrics: {TOP_N_CONSENSUS}")
    print(f"Exclude _std: {EXCLUDE_STD}")
    print()
    
    # ========================================================================
    # PHASE 1: DATA LOADING AND CLUSTER ANALYSIS (NO PLOTTING YET)
    # ========================================================================
    
    all_receptor_results = {}
    all_embeddings = {}
    all_df_roi = {}
    all_cluster_labels = {}
    
    print("\n" + "=" * 80)
    print("PHASE 1: ANALYZING CLUSTER DIFFERENTIATION PER RECEPTOR")
    print("=" * 80)
    print("Finding metrics that best differentiate clusters within each receptor...")
    print()
    
    # Process each receptor
    for receptor in RECEPTORS:
        print("\n" + "-" * 80)
        print(f"ANALYZING: {receptor}")
        print("-" * 80)
        
        # Load data
        df_tracks, feature_cols = load_untreated_patients_data(data_dir, receptor)
        if df_tracks.empty:
            print(f"  WARNING: No data for {receptor}, skipping...")
            continue
        
        # Aggregate to ROI level
        df_roi, agg_feature_cols = aggregate_to_roi_level(df_tracks, feature_cols)
        if df_roi.empty:
            print(f"  WARNING: No ROI data for {receptor}, skipping...")
            continue
        
        # Compute UMAP and clustering
        embedding, cluster_labels = compute_umap_and_clusters(df_roi, agg_feature_cols)
        
        # Compute differential importance for ALL metrics
        print(f"  Computing cluster differentiation for all metrics...")
        df_differential = compute_metric_differential_importance(df_roi, agg_feature_cols, cluster_labels)
        
        # Store results
        all_receptor_results[receptor] = df_differential
        all_embeddings[receptor] = embedding
        all_df_roi[receptor] = df_roi
        all_cluster_labels[receptor] = cluster_labels
        
        # Save per-receptor results
        receptor_dir = output_dir / receptor
        receptor_dir.mkdir(exist_ok=True)
        
        csv_file = receptor_dir / f'{receptor}_metric_differential_importance.csv'
        df_differential.to_csv(csv_file, index=False)
        print(f"  ✓ Saved differential importance: {csv_file}")
        
        # Save UMAP coordinates and cluster labels
        df_umap_save = pd.DataFrame({
            'roi_id': df_roi['roi_id'].values,
            'patient': df_roi['patient_id'].values,
            'umap_1': embedding[:, 0],
            'umap_2': embedding[:, 1],
            'cluster': cluster_labels
        })
        umap_file = receptor_dir / f'{receptor}_ROI_umap_coordinates.csv'
        df_umap_save.to_csv(umap_file, index=False)
        print(f"  ✓ Saved UMAP coordinates: {umap_file}")
        
        print(f"  ✓ Analysis complete for {receptor}")
    
    
    # ========================================================================
    # PHASE 2: CROSS-RECEPTOR CONSENSUS ANALYSIS
    # ========================================================================
    
    print("\n" + "=" * 80)
    print("PHASE 2: IDENTIFYING CONSENSUS METRICS ACROSS RECEPTORS")
    print("=" * 80)
    
    top_metrics, df_consensus = select_top_metrics_cross_receptor_consensus(
        all_receptor_results,
        top_n_per_receptor=TOP_N_METRICS_PER_RECEPTOR,
        top_n_consensus=TOP_N_CONSENSUS,
        exclude_std=EXCLUDE_STD,
        min_appearances=MIN_RECEPTOR_APPEARANCES
    )
    
    # Save consensus rankings
    consensus_file = output_dir / 'consensus_metrics_ranking.csv'
    df_consensus.to_csv(consensus_file, index=False)
    print(f"\n✓ Saved consensus rankings: {consensus_file}")
    
    # ========================================================================
    # PHASE 3: CREATE VISUALIZATIONS
    # ========================================================================
    
    print("\n" + "=" * 80)
    print("PHASE 3: CREATING UMAP VISUALIZATIONS")
    print("=" * 80)
    print(f"Creating {len(top_metrics)} metric folders, each with 4 receptor SVGs...")
    print()
    
    # Create metric folders with receptor plots (consensus metrics)
    create_metric_folders_with_receptor_plots(
        all_embeddings, all_df_roi, top_metrics, output_dir
    )
    
    # Create per-receptor top metrics plots (most striking differences per receptor)
    print("\n" + "-" * 80)
    print("CREATING PER-RECEPTOR TOP DIFFERENTIAL METRICS")
    print("-" * 80)
    create_per_receptor_top_metrics_plots(
        all_embeddings, all_df_roi, all_receptor_results, output_dir, n_top_per_receptor=8
    )
    
    # ========================================================================
    # PHASE 4: CREATE SUMMARY FIGURES AND REPORTS
    # ========================================================================
    
    print("\n" + "=" * 80)
    print("PHASE 4: CREATING SUMMARY FIGURES AND REPORTS")
    print("=" * 80)
    
    # Create cross-receptor comparison heatmap
    create_cross_receptor_heatmap(all_receptor_results, top_metrics, output_dir)
    
    # Create text summary report
    create_summary_report(all_receptor_results, top_metrics, df_consensus, output_dir)
    
    # Create combined multi-panel figure
    create_combined_top_metrics_figure(
        all_embeddings, all_df_roi, all_cluster_labels, 
        top_metrics, output_dir, n_metrics_to_show=4
    )
    
    
    print("\n" + "=" * 80)
    print("ANALYSIS COMPLETE!")
    print("=" * 80)
    print(f"\nAll results saved to: {output_dir}")
    print()
    print("=" * 80)
    print("OUTPUT SUMMARY")
    print("=" * 80)
    print(f"\n1. CONSENSUS METRICS (CROSS-RECEPTOR):")
    print(f"   ✓ {len(top_metrics)} consensus metrics identified across {len(RECEPTORS)} receptors")
    print(f"   ✓ consensus_metrics_ranking.csv - Full ranking with statistics")
    print(f"   ✓ cross_receptor_heatmap.png - H-statistic comparison")
    print(f"   ✓ analysis_summary.txt - Detailed text report")
    print()
    print(f"2. CONSENSUS METRIC VISUALIZATIONS:")
    print(f"   ✓ metric_folders/ - {len(top_metrics)} folders created")
    print(f"      Each folder contains 4 SVGs (one per receptor)")
    print(f"      All receptors in a folder are colored by the SAME metric")
    print()
    print(f"3. PER-RECEPTOR TOP METRICS (MOST STRIKING CLUSTER DIFFERENCES):")
    print(f"   ✓ per_receptor_top_metrics/ - Individual receptor folders")
    for receptor in RECEPTORS:
        if receptor in all_receptor_results:
            print(f"      {receptor}/ - Top 8 most differential metrics for this receptor")
    print()
    print(f"4. PER-RECEPTOR RAW DATA:")
    for receptor in RECEPTORS:
        if receptor in all_receptor_results:
            print(f"   ✓ {receptor}/ - Differential importance CSV + UMAP coordinates")
    print()
    print("=" * 80)
    print("\nFolder structure:")
    print(f"  {output_dir}/")
    print(f"    ├── metric_folders/ (consensus metrics)")
    print(f"    │   ├── metric_01_[name]/")
    print(f"    │   │   ├── FLT.svg")
    print(f"    │   │   ├── TIM.svg")
    print(f"    │   │   ├── Tala.svg")
    print(f"    │   │   └── Vada.svg")
    print(f"    │   └── ... ({len(top_metrics)} folders)")
    print(f"    ├── per_receptor_top_metrics/ (most striking per receptor)")
    print(f"    │   ├── FLT/")
    print(f"    │   │   ├── 01_[top_metric].svg")
    print(f"    │   │   ├── 02_[2nd_metric].svg")
    print(f"    │   │   └── ... (8 metrics)")
    print(f"    │   ├── TIM/ (8 metrics)")
    print(f"    │   ├── Tala/ (8 metrics)")
    print(f"    │   └── Vada/ (8 metrics)")
    print(f"    ├── consensus_metrics_ranking.csv")
    print(f"    ├── cross_receptor_heatmap.png")
    print(f"    ├── analysis_summary.txt")
    print(f"    └── [receptor]/ (raw data for each receptor)")
    print("=" * 80)


if __name__ == '__main__':
    main()

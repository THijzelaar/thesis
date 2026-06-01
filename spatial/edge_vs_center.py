#!/usr/bin/env python3
"""
Edge vs Center Fingerprint Metrics Analysis for Leukemia Cells
==============================================================

Analyzes fingerprint metrics at the edges versus center of leukemia cell ROIs.
For each ROI, finds the largest connected region of tracks and classifies them as:
- CENTER: Tracks within the central core region
- EDGE: Tracks at the periphery of the cell

Uses loose clustering to allow flexible region boundaries and compares fingerprint
metrics between the two regions to identify edge-specific behaviors.
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import os
import re
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from scipy.spatial import ConvexHull, distance_matrix, cKDTree
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import DBSCAN, KMeans
from sklearn.neighbors import NearestNeighbors
from scipy.stats import mannwhitneyu, ttest_ind, ks_2samp

# Import from utils
from utils import (
    FP_NAMES, load_patient_data, load_matched_track_fingerprint_data,
    plot_distribution_comparison, plot_patient_comparison, setup_plot_style,
    compare_distributions, rank_features_by_discriminability,
    load_raw_tracking_data, compute_track_centroids
)
from utils.color_config import get_patient_colormap, get_state_color
from thesis.utils.visualization import setup_plot_style, FONT_SIZES
from utils.config import output_edge_center, results_base, data_input

warnings.filterwarnings('ignore')
setup_plot_style('paper')

DEFAULT_ANALYSIS_FOLDER = str(results_base())
DEFAULT_RAW_DATA_FOLDER = str(data_input())
DEFAULT_EDGE_CENTER_OUTPUT = str(output_edge_center())

# NOTE: load_raw_tracking_data() and compute_track_centroids() are now imported from utils
# load_fingerprint_features() is custom for loading fingerprint CSV files

def load_fingerprint_features(fingerprint_csv_path):
    """
    Load fingerprint features from CSV file.
    
    Parameters:
    -----------
    fingerprint_csv_path : str or Path
        Path to fingerprint CSV file
        
    Returns:
    --------
    pd.DataFrame : DataFrame with fingerprint features
    """
    try:
        df = pd.read_csv(fingerprint_csv_path)
        return df
    except Exception as e:
        print(f"Error loading fingerprints: {e}")
        return None


def find_main_cluster_and_remove_noise(centroids_array, eps=2.0, min_samples=2):
    """
    Find the main cell cluster and identify noise using very loose DBSCAN clustering.
    
    Since ROI files already contain mostly tracks of interest with some isolated noise,
    we use loose clustering to:
    1. Find connected regions of tracks
    2. Identify the largest connected region as the main cell
    3. Mark isolated points as noise (label = -1)
    
    Parameters:
    -----------
    centroids_array : np.ndarray
        (N, 3) array of centroid positions
    eps : float
        Maximum distance between points to be in same cluster (in µm).
        Larger eps = looser clustering. Default 2.0 µm allows for sparse regions.
    min_samples : int
        Minimum points to form a cluster. Lower = more lenient (allows smaller groups)
        
    Returns:
    --------
    tuple : (cluster_labels, main_cluster_id, cluster_sizes, noise_mask)
        cluster_labels: Label for each point (-1 = noise, >=0 = cluster id)
        main_cluster_id: ID of the largest cluster
        cluster_sizes: Dict of cluster_id -> size
        noise_mask: Boolean mask of noise points
    """
    print(f"Clustering with eps={eps} µm, min_samples={min_samples}")
    
    clustering = DBSCAN(eps=eps, min_samples=min_samples).fit(centroids_array)
    labels = clustering.labels_
    
    # Find cluster sizes (excluding noise, label=-1)
    unique_labels = set(labels)
    has_noise = -1 in unique_labels
    if has_noise:
        unique_labels.remove(-1)
    
    cluster_sizes = {}
    for label in unique_labels:
        cluster_sizes[label] = np.sum(labels == label)
    
    if cluster_sizes:
        main_cluster_id = max(cluster_sizes, key=cluster_sizes.get)
        n_noise = np.sum(labels == -1)
        print(f"  Main cluster: {cluster_sizes[main_cluster_id]} tracks")
        print(f"  Noise points: {n_noise}")
        print(f"  Other clusters: {len(cluster_sizes) - 1}")
    else:
        # If no clusters found, treat all as one cluster
        main_cluster_id = 0
        labels = np.zeros(len(centroids_array), dtype=int)
        cluster_sizes[0] = len(centroids_array)
        print(f"  No clusters found - using all points as single cluster")
    
    noise_mask = labels == -1
    
    return labels, main_cluster_id, cluster_sizes, noise_mask


def classify_edge_vs_center_convex_hull(centroids_array, track_ids, main_cluster_id, labels, 
                                       edge_distance_threshold=0.5, show_hull=False, roi_name=''):
    """
    Classify tracks as EDGE or CENTER using convex hull with absolute distance threshold.
    
    The convex hull represents the boundary of the cell. Tracks within edge_distance_threshold
    from the hull boundary are classified as EDGE, others as CENTER.
    
    Parameters:
    -----------
    centroids_array : np.ndarray
        (N, 3) array of centroid positions
    track_ids : list or array
        Track IDs corresponding to centroids
    main_cluster_id : int
        ID of the main cluster
    labels : np.ndarray
        Cluster labels from DBSCAN
    edge_distance_threshold : float
        Absolute distance threshold in µm. Tracks within this distance from the hull
        boundary are classified as EDGE. Default: 0.5 µm
    show_hull : bool
        If True, visualize the convex hull
    roi_name : str
        ROI name for plot title (if show_hull=True)
        
    Returns:
    --------
    tuple : (edge_mask, center_mask, hull_object, distances_to_hull)
    """
    # Get mask for main cluster
    in_cluster = labels == main_cluster_id
    cluster_centroids = centroids_array[in_cluster]
    
    # Compute convex hull using 2D projection (XY plane)
    try:
        hull = ConvexHull(cluster_centroids[:, :2])
        # Get 2D coordinates of hull vertices only
        hull_vertices_2d = cluster_centroids[hull.vertices, :2]
        # Hull points are directly available from hull.points (the 2D input points)
        hull_points_2d = hull.points
    except Exception as e:
        print(f"  Warning: Could not compute convex hull: {e}")
        # Fallback to distance-based classification from cluster center
        cluster_center = cluster_centroids.mean(axis=0)
        distances = np.linalg.norm(cluster_centroids - cluster_center, axis=1)
        
        edge_mask = np.zeros(len(centroids_array), dtype=bool)
        center_mask = np.zeros(len(centroids_array), dtype=bool)
        edge_mask[in_cluster] = distances <= edge_distance_threshold
        center_mask[in_cluster] = distances > edge_distance_threshold
        
        return edge_mask, center_mask, None, distances
    
    # Compute distance from each point to the convex hull
    # For each point, find minimum distance to any vertex of the hull
    distances_to_hull = np.zeros(np.sum(in_cluster))
    
    for i, point in enumerate(cluster_centroids):
        # Distance to each vertex (2D only)
        vertex_distances = np.linalg.norm(hull_vertices_2d - point[:2], axis=1)
        min_vertex_dist = np.min(vertex_distances)
        
        # Minimum distance to hull boundary (using vertex distance as approximation)
        distances_to_hull[i] = min_vertex_dist
    
    # Classification using absolute distance threshold
    edge_mask = np.zeros(len(centroids_array), dtype=bool)
    center_mask = np.zeros(len(centroids_array), dtype=bool)
    
    edge_mask[in_cluster] = distances_to_hull <= edge_distance_threshold
    center_mask[in_cluster] = distances_to_hull > edge_distance_threshold
    
    n_edge = np.sum(edge_mask)
    n_center = np.sum(center_mask)
    print(f"  Edge tracks (within {edge_distance_threshold:.3f} µm): {n_edge}")
    print(f"  Center tracks (> {edge_distance_threshold:.3f} µm): {n_center}")
    
    # Optional visualization
    if show_hull:
        fig, ax = plt.subplots(figsize=(10, 10))
        
        # Plot all points
        ax.scatter(cluster_centroids[:, 0], cluster_centroids[:, 1], 
                  c='lightblue', s=30, alpha=0.5, label='All tracks')
        
        # Plot edge and center
        ax.scatter(centroids_array[edge_mask, 0], centroids_array[edge_mask, 1],
                  c='#FF6B6B', s=50, alpha=0.7, edgecolors='black', linewidth=0.5, 
                  label=f'Edge (within {edge_distance_threshold:.3f} µm, {n_edge} tracks)')
        ax.scatter(centroids_array[center_mask, 0], centroids_array[center_mask, 1],
                  c='#4ECDC4', s=50, alpha=0.7, edgecolors='black', linewidth=0.5, 
                  label=f'Center (> {edge_distance_threshold:.3f} µm, {n_center} tracks)')
        
        # Plot convex hull edges using hull.simplices and hull.points
        for simplex in hull.simplices:
            # simplex contains indices into hull.points (which is the 2D projection)
            ax.plot(hull_points_2d[simplex, 0], hull_points_2d[simplex, 1], 
                   'k-', linewidth=2, alpha=0.7)
        
        # Plot hull vertices
        ax.scatter(hull_vertices_2d[:, 0], hull_vertices_2d[:, 1],
                  c='black', s=100, marker='*', label='Hull vertices', zorder=5)
        
        # Draw offset hull (buffer zone around the entire perimeter)
        # Create an inward-offset polygon at edge_distance_threshold distance
        try:
            # Use shapely to create offset polygon (inward buffer)
            from shapely.geometry import Polygon
            from shapely.ops import unary_union
            
            hull_polygon = Polygon(hull_points_2d[hull.vertices])
            # Negative offset for inward buffer
            inset_polygon = hull_polygon.buffer(-edge_distance_threshold)
            
            if inset_polygon.is_empty:
                # If inset is empty, just draw circles at vertices as fallback
                for vertex in hull_vertices_2d:
                    circle = plt.Circle((vertex[0], vertex[1]), edge_distance_threshold, 
                                      color='orange', fill=False, linestyle='--', linewidth=1.5, 
                                      alpha=0.6)
                    ax.add_patch(circle)
            else:
                # Draw the inset polygon
                if inset_polygon.geom_type == 'Polygon':
                    x, y = inset_polygon.exterior.xy
                    ax.plot(x, y, 'o-', color='orange', linestyle='--', linewidth=1.5, alpha=0.6)
                elif inset_polygon.geom_type == 'MultiPolygon':
                    for poly in inset_polygon.geoms:
                        x, y = poly.exterior.xy
                        ax.plot(x, y, 'o-', color='orange', linestyle='--', linewidth=1.5, alpha=0.6)
        except ImportError:
            # Fallback if shapely not available: draw circles at vertices
            for vertex in hull_vertices_2d:
                circle = plt.Circle((vertex[0], vertex[1]), edge_distance_threshold, 
                                  color='orange', fill=False, linestyle='--', linewidth=1.5, 
                                  alpha=0.6)
                ax.add_patch(circle)
        
        # Add single legend entry for threshold
        ax.plot([], [], color='orange', linestyle='--', linewidth=1.5, alpha=0.6,
               label=f'Edge boundary ({edge_distance_threshold:.3f} µm inset)')
        
        ax.set_xlabel('X (µm)', fontweight='bold')
        ax.set_ylabel('Y (µm)', fontweight='bold')
        ax.set_title(f'Convex Hull Classification - {roi_name}', fontweight='bold')
        ax.legend(fontsize=FONT_SIZES['tick'])
        ax.grid(True, alpha=0.3)
        ax.set_aspect('equal')
        
        plt.tight_layout()
        plt.show()
        plt.close()
    
    return edge_mask, center_mask, hull, distances_to_hull


def analyze_edge_vs_center_metrics(fingerprints_df, track_ids, edge_mask, center_mask, feature_cols):
    """
    Compare fingerprint metrics between edge and center regions.
    
    Parameters:
    -----------
    fingerprints_df : pd.DataFrame
        Fingerprint features (indexed by track_id or has 'track_id' column)
    track_ids : list or array
        Track IDs corresponding to edge_mask and center_mask positions
    edge_mask : np.ndarray
        Boolean mask for edge tracks (length = len(track_ids))
    center_mask : np.ndarray
        Boolean mask for center tracks (length = len(track_ids))
    feature_cols : list
        Feature columns to analyze
        
    Returns:
    --------
    pd.DataFrame : Comparison statistics
    """
    results = []
    
    # Create a mapping from track_id to position in edge_mask/center_mask
    track_id_to_mask_idx = {tid: i for i, tid in enumerate(track_ids)}
    
    # Get fingerprint track IDs (assume they're in the index or 'track_id' column)
    if 'track_id' in fingerprints_df.columns:
        fp_track_ids = fingerprints_df['track_id'].values
    else:
        fp_track_ids = fingerprints_df.index.values
    
    # Create boolean arrays for fingerprints that match our masks
    edge_mask_fp = np.zeros(len(fingerprints_df), dtype=bool)
    center_mask_fp = np.zeros(len(fingerprints_df), dtype=bool)
    
    for i, tid in enumerate(fp_track_ids):
        if tid in track_id_to_mask_idx:
            mask_idx = track_id_to_mask_idx[tid]
            if edge_mask[mask_idx]:
                edge_mask_fp[i] = True
            elif center_mask[mask_idx]:
                center_mask_fp[i] = True
    
    for feature in feature_cols:
        if feature not in fingerprints_df.columns:
            continue
        
        center_values = fingerprints_df.loc[center_mask_fp, feature].values
        edge_values = fingerprints_df.loc[edge_mask_fp, feature].values
        
        # Skip if either region has fewer than 2 samples
        if len(center_values) < 2 or len(edge_values) < 2:
            continue
        
        center_values = center_values[~np.isnan(center_values)]
        edge_values = edge_values[~np.isnan(edge_values)]
        
        if len(center_values) < 2 or len(edge_values) < 2:
            continue
        
        # Statistical tests
        t_stat, t_pval = ttest_ind(center_values, edge_values)
        mw_stat, mw_pval = mannwhitneyu(center_values, edge_values)
        
        # Effect size (Cohen's d)
        n1, n2 = len(center_values), len(edge_values)
        var1, var2 = np.var(center_values, ddof=1), np.var(edge_values, ddof=1)
        pooled_std = np.sqrt(((n1 - 1) * var1 + (n2 - 1) * var2) / (n1 + n2 - 2))
        cohens_d = (np.mean(center_values) - np.mean(edge_values)) / (pooled_std + 1e-10)
        
        results.append({
            'feature': feature,
            'center_mean': np.mean(center_values),
            'center_std': np.std(center_values),
            'center_n': len(center_values),
            'edge_mean': np.mean(edge_values),
            'edge_std': np.std(edge_values),
            'edge_n': len(edge_values),
            'mean_difference': np.mean(center_values) - np.mean(edge_values),
            'percent_difference': 100 * (np.mean(edge_values) - np.mean(center_values)) / (np.mean(center_values) + 1e-10),
            't_statistic': t_stat,
            't_pvalue': t_pval,
            'mw_statistic': mw_stat,
            'mw_pvalue': mw_pval,
            'cohens_d': cohens_d
        })
    
    return pd.DataFrame(results)


def create_visualizations(centroids_array, track_ids, fingerprints_df, labels, main_cluster_id,
                         edge_mask, center_mask, distances, output_dir, roi_name):
    """
    Create visualizations of edge vs center regions and metrics.
    
    Parameters:
    -----------
    centroids_array : np.ndarray
        (N, 3) array of centroid positions
    track_ids : list or array
        Track IDs
    fingerprints_df : pd.DataFrame
        Fingerprint features
    labels : np.ndarray
        Cluster labels
    main_cluster_id : int
        ID of main cluster (largest cluster)
    edge_mask : np.ndarray
        Edge classification mask
    center_mask : np.ndarray
        Center classification mask
    distances : np.ndarray
        Distances from cluster center
    output_dir : str or Path
        Output directory
    roi_name : str
        Name of the ROI for the plot title
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    fig, axes = plt.subplots(2, 2, figsize=(14, 12))
    fig.suptitle(f'Edge vs Center Analysis - {roi_name}', fontsize=FONT_SIZES['annotation'], fontweight='bold')
    
    # Plot 1: XY projection with edge/center classification
    ax = axes[0, 0]
    in_main_cluster = labels == main_cluster_id
    
    # Plot noise
    noise_mask = labels == -1
    if np.any(noise_mask):
        ax.scatter(centroids_array[noise_mask, 0], centroids_array[noise_mask, 1],
                  c='red', s=30, alpha=0.5, marker='x', label=f'Noise ({np.sum(noise_mask)})', linewidth=2)
    
    # Plot edge and center
    ax.scatter(centroids_array[edge_mask, 0], centroids_array[edge_mask, 1],
              c='#FF6B6B', s=50, alpha=0.7, edgecolors='black', linewidth=0.5, 
              label=f'Edge ({np.sum(edge_mask)})')
    ax.scatter(centroids_array[center_mask, 0], centroids_array[center_mask, 1],
              c='#4ECDC4', s=50, alpha=0.7, edgecolors='black', linewidth=0.5, 
              label=f'Center ({np.sum(center_mask)})')
    
    ax.set_xlabel('X (µm)', fontweight='bold')
    ax.set_ylabel('Y (µm)', fontweight='bold')
    ax.set_title('XY Projection - Edge vs Center')
    ax.legend()
    ax.grid(True, alpha=0.3)
    ax.set_aspect('equal')
    
    # Plot 2: XY projection with distances (main cluster only)
    ax = axes[0, 1]
    in_main_cluster = labels == main_cluster_id
    scatter = ax.scatter(centroids_array[in_main_cluster, 0], centroids_array[in_main_cluster, 1],
                        c=distances, cmap='RdYlBu_r', s=50, alpha=0.7, edgecolors='black', linewidth=0.5)
    cbar = plt.colorbar(scatter, ax=ax)
    cbar.set_label('Distance from center (µm)', fontweight='bold')
    ax.set_xlabel('X (µm)', fontweight='bold')
    ax.set_ylabel('Y (µm)', fontweight='bold')
    ax.set_title('Distance from Cluster Center (Main Cluster Only)')
    ax.grid(True, alpha=0.3)
    ax.set_aspect('equal')
    
    # Plot 3: Feature comparison (top 6 features)
    ax = axes[1, 0]
    feature_cols = [f for f in FP_NAMES if f in fingerprints_df.columns]
    top_features = feature_cols[:6]
    
    center_means = []
    edge_means = []
    feature_labels = []
    
    for feature in top_features:
        if feature in fingerprints_df.columns:
            center_vals = fingerprints_df.loc[center_mask, feature].values
            edge_vals = fingerprints_df.loc[edge_mask, feature].values
            
            center_vals = center_vals[~np.isnan(center_vals)]
            edge_vals = edge_vals[~np.isnan(edge_vals)]
            
            if len(center_vals) > 0 and len(edge_vals) > 0:
                center_means.append(np.mean(center_vals))
                edge_means.append(np.mean(edge_vals))
                feature_labels.append(feature)
    
    x_pos = np.arange(len(feature_labels))
    width = 0.35
    
    ax.bar(x_pos - width/2, center_means, width, label='Center', color='#4ECDC4', alpha=0.8)
    ax.bar(x_pos + width/2, edge_means, width, label='Edge', color='#FF6B6B', alpha=0.8)
    
    ax.set_xlabel('Feature', fontweight='bold')
    ax.set_ylabel('Mean Value', fontweight='bold')
    ax.set_title('Feature Comparison (Top 6)')
    ax.set_xticks(x_pos)
    ax.set_xticklabels(feature_labels, rotation=45, ha='right')
    ax.legend()
    ax.grid(True, alpha=0.3, axis='y')
    
    # Plot 4: Sample sizes
    ax = axes[1, 1]
    n_center = np.sum(center_mask)
    n_edge = np.sum(edge_mask)
    
    bars = ax.bar(['Center', 'Edge'], [n_center, n_edge], color=['#4ECDC4', '#FF6B6B'], alpha=0.8)
    ax.set_ylabel('Number of Tracks', fontweight='bold')
    ax.set_title('Track Distribution')
    ax.grid(True, alpha=0.3, axis='y')
    
    # Add count labels on bars
    for bar in bars:
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height,
               f'{int(height)}',
               ha='center', va='bottom', fontweight='bold')
    
    plt.tight_layout()
    plt.savefig(output_dir / f'{roi_name}_edge_vs_center.png', dpi=150, bbox_inches='tight')
    plt.close()


def process_roi(fingerprint_csv_path, raw_data_root, output_dir, roi_counter=None, save_per_roi_plots=False):
    """
    Process a single ROI to compare edge vs center metrics using convex hull classification.
    
    Parameters:
    -----------
    fingerprint_csv_path : str or Path
        Path to fingerprint CSV file
    raw_data_root : str or Path
        Root directory for raw data
    output_dir : str or Path
        Output directory for results
    roi_counter : dict
        Dictionary with 'count' key to track number of ROIs processed. If None, no per-ROI visualizations.
    save_per_roi_plots : bool
        If True, save per-ROI visualization plots. Default: False
        
    Returns:
    --------
    pd.DataFrame : Comparison statistics
    """
    fingerprint_csv_path = Path(fingerprint_csv_path)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Extract ROI name and patient info
    relative_path = fingerprint_csv_path.relative_to(fingerprint_csv_path.parents[3])
    parts = list(relative_path.parts)
    
    roi_name = fingerprint_csv_path.stem.replace('_all_tracks_features', '')
    
    # Create unique ROI identifier: Patient/Receptor/ROI_name
    patient_folder = parts[1] if len(parts) > 1 else 'Unknown'  # e.g., "Patient 1A"
    receptor_folder = parts[2] if len(parts) > 2 else 'Unknown'  # e.g., "FLT"
    roi_id = f"{patient_folder}/{receptor_folder}/{roi_name}"
    
    # Find corresponding raw CSV file
    if 'leukemia' in str(fingerprint_csv_path).lower():
        patient_match = re.search(r'patient\s*(\d+[ab])', str(fingerprint_csv_path), re.IGNORECASE)
        if patient_match:
            patient_id = patient_match.group(1).upper()
        else:
            patient_id = parts[0] if len(parts) > 0 else 'Unknown'
        
        # Detect receptor type
        receptor = None
        for r in ['FLT', 'Tala', 'TIM', 'Vada']:
            if r.lower() in str(fingerprint_csv_path).lower():
                receptor = r
                break
        
        if receptor:
            raw_file = raw_data_root / 'Leukemia' / f'Patient {patient_id}' / receptor / f'{roi_name}.csv'
        else:
            print(f"Could not determine receptor type for {fingerprint_csv_path}")
            return None
    
    else:
        print(f"Unsupported dataset format: {fingerprint_csv_path}")
        return None
    
    if not raw_file.exists():
        print(f"Raw file not found: {raw_file}")
        return None
    
    print(f"\nProcessing ROI: {roi_name}")
    print(f"Raw file: {raw_file}")
    print(f"Fingerprint file: {fingerprint_csv_path}")
    
    # Load data
    raw_df = load_raw_tracking_data(raw_file)
    if raw_df is None or len(raw_df) == 0:
        print(f"Failed to load raw data")
        return None
    
    fingerprints_df = load_fingerprint_features(fingerprint_csv_path)
    if fingerprints_df is None or len(fingerprints_df) == 0:
        print(f"Failed to load fingerprints")
        return None
    
    # Compute centroids
    centroids = compute_track_centroids(raw_df)
    if len(centroids) == 0:
        print(f"No centroids computed")
        return None
    
    # Get track IDs in order
    track_ids = sorted(centroids.keys())
    centroids_array = np.array([centroids[tid] for tid in track_ids])
    
    print(f"Total tracks: {len(track_ids)}")
    print(f"Fingerprints available: {len(fingerprints_df)}")
    
    # Find main cluster and remove noise
    # Use loose clustering (eps=2.0 µm) to group all connected tracks
    # This naturally excludes isolated noise points
    labels, main_cluster_id, cluster_sizes, noise_mask = find_main_cluster_and_remove_noise(
        centroids_array, eps=2.0, min_samples=2
    )
    main_cluster_size = cluster_sizes.get(main_cluster_id, 0)
    print(f"Main cluster size: {main_cluster_size}")
    print(f"Noise points removed: {np.sum(noise_mask)}")
    
    if main_cluster_size < 5:
        print(f"Cluster too small for analysis (< 5 tracks)")
        return None
    
    # Classify edge vs center using convex hull
    # Show visualization for first 5 ROIs
    show_hull = (roi_counter is not None and roi_counter.get('count', 0) < 5)
    
    edge_mask, center_mask, hull, distances_to_hull = classify_edge_vs_center_convex_hull(
        centroids_array, track_ids, main_cluster_id, labels, 
        edge_distance_threshold=0.5, show_hull=show_hull, roi_name=roi_name
    )
    
    n_center = np.sum(center_mask)
    n_edge = np.sum(edge_mask)
    print(f"Center tracks: {n_center}")
    print(f"Edge tracks: {n_edge}")
    
    # Analyze metrics
    feature_cols = [f for f in FP_NAMES if f in fingerprints_df.columns]
    stats_df = analyze_edge_vs_center_metrics(fingerprints_df, track_ids, edge_mask, center_mask, feature_cols)
    
    if len(stats_df) > 0:
        stats_df['roi_id'] = roi_id
        stats_df['roi_name'] = roi_name
        stats_df['n_center'] = n_center
        stats_df['n_edge'] = n_edge
        
        # Create visualizations if requested
        if roi_counter is not None or save_per_roi_plots:
            create_visualizations(centroids_array, track_ids, fingerprints_df, labels, main_cluster_id,
                                edge_mask, center_mask, distances_to_hull, output_dir, roi_name)
    
    return stats_df


def run_leukemia_edge_center_analysis(
    analysis_folder=DEFAULT_ANALYSIS_FOLDER,
    raw_data_folder=DEFAULT_RAW_DATA_FOLDER,
    output_folder=DEFAULT_EDGE_CENTER_OUTPUT,
    show_per_roi_visualizations=False
):
    """
    Main function to run edge vs center analysis for all leukemia ROIs.
    
    Parameters:
    -----------
    analysis_folder : str or Path
        Results folder with fingerprint CSVs
    raw_data_folder : str or Path
        Raw data folder
    output_folder : str or Path
        Output folder for analysis results
    show_per_roi_visualizations : bool
        If True, show per-ROI visualizations (hull plots for first 5 ROIs). 
        If False, process silently. Default: False (focus on overall dataset statistics)
    """
    print("="*80)
    print("EDGE vs CENTER FINGERPRINT METRICS ANALYSIS - LEUKEMIA CELLS")
    print("="*80)
    
    if show_per_roi_visualizations:
        print("Mode: WITH per-ROI visualizations (first 5 ROI hull plots shown)")
    else:
        print("Mode: SILENT - processing for overall dataset statistics (no per-ROI visualizations)")
    print()
    analysis_path = Path(analysis_folder)
    raw_data_path = Path(raw_data_folder)
    output_path = Path(output_folder)
    output_path.mkdir(parents=True, exist_ok=True)
    
    # Find all leukemia fingerprint files
    fingerprint_files = list(analysis_path.glob("**/Leukemia_split/FLT/**/*all_tracks_features*.csv"))
    
    print(f"\nFound {len(fingerprint_files)} leukemia ROI files")
    
    if len(fingerprint_files) == 0:
        print("No leukemia fingerprint files found!")
        return
    
    # Process each ROI
    all_results = []
    roi_counter = {'count': 0}
    
    for i, fp_file in enumerate(fingerprint_files, 1):
        print(f"\n[{i}/{len(fingerprint_files)}] Processing {fp_file.name}")
        
        try:
            result = process_roi(fp_file, raw_data_path, output_path / "visualizations", 
                               roi_counter=roi_counter if show_per_roi_visualizations else None)
            if result is not None and len(result) > 0:
                all_results.append(result)
                if show_per_roi_visualizations:
                    roi_counter['count'] += 1
        except Exception as e:
            print(f"Error processing {fp_file}: {e}")
            import traceback
            traceback.print_exc()
    
    # Combine results
    if all_results:
        combined_results = pd.concat(all_results, ignore_index=True)
        
        # Save combined results
        output_csv = output_path / "edge_vs_center_all_rois.csv"
        combined_results.to_csv(output_csv, index=False)
        print(f"\nSaved combined results to: {output_csv}")
        
        # Create summary statistics
        print("\n" + "="*80)
        print("SUMMARY STATISTICS")
        print("="*80)
        
        # Features with most significant differences
        print("\nTop features with significant edge-center differences:")
        significant = combined_results[combined_results['mw_pvalue'] < 0.05].copy()
        significant = significant.sort_values('percent_difference', key=abs, ascending=False)
        
        print(f"\nTotal features analyzed: {len(combined_results)}")
        print(f"Significant differences (p < 0.05): {len(significant)}")
        
        if len(significant) > 0:
            print("\nTop 15 features with biggest differences:")
            for idx, row in significant.head(15).iterrows():
                print(f"  {row['feature']:20s}: {row['percent_difference']:7.2f}% "
                      f"(center={row['center_mean']:7.3f}, edge={row['edge_mean']:7.3f}, "
                      f"p={row['mw_pvalue']:.2e})")
    
    print("\n" + "="*80)
    print("ANALYSIS COMPLETE")
    print("="*80)


def analyze_database_wide_edge_center_differences(
    output_folder=DEFAULT_EDGE_CENTER_OUTPUT
):
    """
    Load combined results and analyze edge vs center differences across the entire database.
    Groups all tracks by edge/center classification and compares fingerprint distributions.
    
    Parameters:
    -----------
    output_folder : str or Path
        Folder containing the combined results CSV file
    """
    output_path = Path(output_folder)
    results_file = output_path / "edge_vs_center_all_rois.csv"
    
    if not results_file.exists():
        print(f"Results file not found: {results_file}")
        print("Please run the edge vs center analysis first.")
        return
    
    print("="*80)
    print("DATABASE-WIDE EDGE vs CENTER ANALYSIS")
    print("="*80)
    print(f"\nLoading results from: {results_file}")
    
    # Load the combined results
    results_df = pd.read_csv(results_file)
    
    # Check if roi_id column exists, if not create it from roi_name
    if 'roi_id' in results_df.columns:
        unique_rois = results_df['roi_id'].nunique()
        print(f"Loaded {len(results_df)} features from {unique_rois} unique ROIs")
    else:
        unique_rois = results_df['roi_name'].nunique()
        print(f"Loaded {len(results_df)} features from {unique_rois} ROIs")
    
    # Now we need to reload individual fingerprints to group them by edge/center
    analysis_folder = r"C:\Users\20203080\OneDrive - TU Eindhoven\Documents\Uni\Thesis\Results"
    raw_data_folder = r"D:\000 - Data Tijmen"
    
    analysis_path = Path(analysis_folder)
    raw_data_path = Path(raw_data_folder)
    
    # Find all leukemia fingerprint files
    fingerprint_files = list(analysis_path.glob("**/Leukemia_split/FLT/**/*all_tracks_features*.csv"))
    
    print(f"\nReloading {len(fingerprint_files)} leukemia ROI fingerprints...")
    
    # Collect all edge and center fingerprints
    all_edge_fingerprints = []
    all_center_fingerprints = []
    
    for i, fp_file in enumerate(fingerprint_files, 1):
        if i % 500 == 0:
            print(f"  Processed {i}/{len(fingerprint_files)}...")
        
        try:
            roi_name = fp_file.stem.replace('_all_tracks_features', '')
            
            # Create unique ROI identifier: Patient/Receptor/ROI_name
            relative_path = fp_file.relative_to(fp_file.parents[3])
            parts = list(relative_path.parts)
            # Fingerprint structure: Leukemia_split / FLT / Patient 1A / ROI_name
            # So parts = ['FLT', 'Patient 1A', 'ROI_subfolder', ...]
            receptor_folder = parts[0] if len(parts) > 0 else 'Unknown'  # e.g., "FLT"
            patient_folder = parts[1] if len(parts) > 1 else 'Unknown'  # e.g., "Patient 1A"
            roi_id = f"{patient_folder}/{receptor_folder}/{roi_name}"
            
            # Load fingerprints
            fingerprints_df = pd.read_csv(fp_file)
            
            # Load raw data - structure is: Leukemia / Patient 1A / FLT / ROI_name.csv
            # So we need to swap the order: parts[1] (patient) / parts[0] (receptor)
            raw_csv_path = raw_data_path / "Leukemia" / parts[1] / parts[0] / f"{roi_name}.csv"
            
            if not raw_csv_path.exists():
                continue
            
            raw_df = load_raw_tracking_data(raw_csv_path)
            
            # Compute centroids
            centroids = {}
            for _, row in raw_df.iterrows():
                tid = int(row['particle_id'])
                x, y, z = row['x'], row['y'], row['z']
                if tid not in centroids:
                    centroids[tid] = []
                centroids[tid].append([x, y, z])
            
            for tid in centroids:
                centroids[tid] = np.mean(centroids[tid], axis=0)
            
            track_ids = sorted(centroids.keys())
            centroids_array = np.array([centroids[tid] for tid in track_ids])
            
            # Find main cluster
            labels, main_cluster_id, _, _ = find_main_cluster_and_remove_noise(
                centroids_array, eps=2.0, min_samples=2
            )
            
            # Classify edge vs center
            edge_mask, center_mask, _, _ = classify_edge_vs_center_convex_hull(
                centroids_array, track_ids, main_cluster_id, labels, 
                edge_distance_threshold=0.5, show_hull=False, roi_name=roi_name
            )
            
            # Match fingerprints to edge/center classification
            # Check multiple possible track ID column names
            track_id_column = None
            if 'track_id' in fingerprints_df.columns:
                track_id_column = 'track_id'
            elif 'particle_id' in fingerprints_df.columns:
                track_id_column = 'particle_id'
            elif 'TrackID' in fingerprints_df.columns:
                track_id_column = 'TrackID'
            elif 'id' in fingerprints_df.columns:
                track_id_column = 'id'
            
            if track_id_column:
                fp_track_ids = fingerprints_df[track_id_column].values
                # Convert to integers
                try:
                    fp_track_ids = np.array([int(x) for x in fp_track_ids])
                except (ValueError, TypeError):
                    fp_track_ids = np.array(fp_track_ids)
            else:
                # Try using index
                fp_track_ids = fingerprints_df.index.values
                try:
                    fp_track_ids = np.array([int(x) for x in fp_track_ids])
                except (ValueError, TypeError):
                    pass
            
            track_id_to_mask_idx = {tid: idx for idx, tid in enumerate(track_ids)}
            
            # Debug: Print sample info for first few ROIs
            if i < 3:  # Print debug info for first 3 ROIs
                print(f"    DEBUG {roi_name}:")
                print(f"      Raw track_ids: {track_ids[:5]}, type: {type(track_ids[0])}")
                print(f"      FP track_ids: {fp_track_ids[:5]}, type: {type(fp_track_ids[0])}")
                print(f"      Fingerprints shape: {fingerprints_df.shape}")
                print(f"      Track ID column used: {track_id_column}")
                matches = sum(1 for tid in fp_track_ids if tid in track_id_to_mask_idx)
                print(f"      Matching track IDs: {matches}/{len(fp_track_ids)}")
            
            for idx, tid in enumerate(fp_track_ids):
                if tid in track_id_to_mask_idx:
                    mask_idx = track_id_to_mask_idx[tid]
                    row_data = fingerprints_df.iloc[idx].to_dict()
                    row_data['track_id'] = tid
                    row_data['roi_id'] = roi_id
                    row_data['roi_name'] = roi_name
                    
                    if edge_mask[mask_idx]:
                        row_data['region'] = 'edge'
                        all_edge_fingerprints.append(row_data)
                    elif center_mask[mask_idx]:
                        row_data['region'] = 'center'
                        all_center_fingerprints.append(row_data)
        
        except Exception as e:
            pass  # Skip ROIs with errors
    
    # Convert to dataframes
    edge_df = pd.DataFrame(all_edge_fingerprints)
    center_df = pd.DataFrame(all_center_fingerprints)
    
    print(f"\nTotal fingerprints:")
    print(f"  Edge: {len(edge_df)}")
    print(f"  Center: {len(center_df)}")
    
    if len(edge_df) < 2 or len(center_df) < 2:
        print("Not enough data for analysis")
        return
    
    # Get feature columns
    feature_cols = [f for f in FP_NAMES if f in edge_df.columns]
    
    # Perform statistical analysis across the entire database
    db_results = []
    
    print(f"\nAnalyzing {len(feature_cols)} features...")
    
    for feature in feature_cols:
        if feature not in edge_df.columns or feature not in center_df.columns:
            continue
        
        center_values = center_df[feature].dropna().values
        edge_values = edge_df[feature].dropna().values
        
        if len(center_values) < 2 or len(edge_values) < 2:
            continue
        
        # Statistical tests
        t_stat, t_pval = ttest_ind(center_values, edge_values)
        mw_stat, mw_pval = mannwhitneyu(center_values, edge_values)
        
        # Effect size (Cohen's d)
        n1, n2 = len(center_values), len(edge_values)
        var1, var2 = np.var(center_values, ddof=1), np.var(edge_values, ddof=1)
        pooled_std = np.sqrt(((n1 - 1) * var1 + (n2 - 1) * var2) / (n1 + n2 - 2))
        cohens_d = (np.mean(center_values) - np.mean(edge_values)) / (pooled_std + 1e-10)
        
        center_mean = np.mean(center_values)
        edge_mean = np.mean(edge_values)
        percent_diff = 100 * (edge_mean - center_mean) / (np.abs(center_mean) + 1e-10)
        
        db_results.append({
            'feature': feature,
            'center_mean': center_mean,
            'center_std': np.std(center_values),
            'center_n': n1,
            'edge_mean': edge_mean,
            'edge_std': np.std(edge_values),
            'edge_n': n2,
            'mean_difference': edge_mean - center_mean,
            'percent_difference': percent_diff,
            't_statistic': t_stat,
            't_pvalue': t_pval,
            'mw_statistic': mw_stat,
            'mw_pvalue': mw_pval,
            'cohens_d': cohens_d
        })
    
    db_results_df = pd.DataFrame(db_results)
    db_results_df = db_results_df.sort_values('mw_pvalue')
    
    # Save results
    output_file = output_path / "database_wide_edge_vs_center_analysis.csv"
    db_results_df.to_csv(output_file, index=False)
    print(f"\nResults saved to: {output_file}")
    
    # Print summary
    print("\n" + "="*80)
    print("DATABASE-WIDE STATISTICS")
    print("="*80)
    
    significant = db_results_df[db_results_df['mw_pvalue'] < 0.05].copy()
    print(f"\nTotal features analyzed: {len(db_results_df)}")
    print(f"Significant differences (p < 0.05): {len(significant)}")
    
    if len(significant) > 0:
        print("\n" + "-"*80)
        print("Top 20 features with biggest edge-center differences:")
        print("-"*80)
        significant_sorted = significant.sort_values('percent_difference', key=abs, ascending=False)
        for idx, row in significant_sorted.head(20).iterrows():
            direction = "↑ EDGE" if row['percent_difference'] > 0 else "↓ EDGE"
            print(f"  {row['feature']:20s} {direction:10s}: {row['percent_difference']:7.2f}% "
                  f"(center={row['center_mean']:8.3f}, edge={row['edge_mean']:8.3f}, "
                  f"p={row['mw_pvalue']:.2e}, d={row['cohens_d']:6.3f})")
    
    print("\n" + "="*80)
    print("DATABASE-WIDE ANALYSIS COMPLETE")
    print("="*80)


def create_separate_edge_center_barplots(output_folder="."):
    """
    Create clear, separate bar plots comparing top metrics for edge vs center regions.
    Each metric has a side-by-side comparison of center and edge values.
    
    Parameters:
    -----------
    output_folder : str or Path
        Folder containing edge_vs_center_all_rois.csv
    """
    output_path = Path(output_folder)
    results_file = output_path / "edge_vs_center_all_rois.csv"
    
    if not results_file.exists():
        print(f"Results file not found: {results_file}")
        return
    
    print("="*80)
    print("CREATING SEPARATE EDGE vs CENTER BAR PLOTS")
    print("="*80)
    
    df = pd.read_csv(results_file)
    
    # Group by feature to get aggregate statistics
    feature_stats = df.groupby('feature').agg({
        'center_mean': ['mean', 'std'],
        'edge_mean': ['mean', 'std'],
        'percent_difference': 'mean',
        'mw_pvalue': 'min',
        'cohens_d': 'mean'
    }).round(4)
    
    feature_stats.columns = ['_'.join(col).strip() for col in feature_stats.columns.values]
    feature_stats = feature_stats.reset_index()
    
    # Get top features by absolute percent difference
    feature_stats['abs_percent_diff'] = np.abs(feature_stats['percent_difference_mean'])
    top_features = feature_stats.nlargest(15, 'abs_percent_diff')
    
    # Create figure with two rows of subplots
    n_features = len(top_features)
    cols = 5
    rows = (n_features + cols - 1) // cols
    
    fig, axes = plt.subplots(rows, cols, figsize=(22, 4 * rows))
    axes = axes.flatten()
    
    for idx, (_, row) in enumerate(top_features.iterrows()):
        ax = axes[idx]
        feature = row['feature']
        center_mean = row['center_mean_mean']
        center_std = row['center_mean_std']
        edge_mean = row['edge_mean_mean']
        edge_std = row['edge_mean_std']
        pval = row['mw_pvalue_min']
        cohens_d = row['cohens_d_mean']
        
        # Create side-by-side bars
        x_pos = np.arange(2)
        means = [center_mean, edge_mean]
        stds = [center_std, edge_std]
        colors = ['#4ECDC4', '#FF6B6B']  # Cyan for center, Red for edge
        labels = ['CENTER', 'EDGE']
        
        bars = ax.bar(x_pos, means, yerr=stds, capsize=8, 
                      color=colors, alpha=0.8, edgecolor='black', linewidth=1.5, 
                      error_kw={'linewidth': 2, 'ecolor': 'black'})
        
        # Add value labels on bars
        for i, (mean, std) in enumerate(zip(means, stds)):
            ax.text(i, mean + std + 0.01 * np.max(means), f'{mean:.3f}',
                   ha='center', va='bottom', fontweight='bold', fontsize=FONT_SIZES['annotation'])
        
        # Determine if significant
        sig_text = "***" if pval < 0.001 else "**" if pval < 0.01 else "*" if pval < 0.05 else "ns"
        
        ax.set_ylabel('Mean Value', fontweight='bold', fontsize=FONT_SIZES['tick'])
        ax.set_title(f'{feature}\n{sig_text} (p={pval:.2e}, d={cohens_d:.3f})',
                    fontweight='bold', fontsize=FONT_SIZES['tick'])
        ax.set_xticks(x_pos)
        ax.set_xticklabels(labels, fontweight='bold')
        ax.grid(True, alpha=0.3, axis='y')
        ax.set_axisbelow(True)
    
    # Hide extra subplots
    for idx in range(n_features, len(axes)):
        axes[idx].set_visible(False)
    
    plt.suptitle('Top 15 Metrics: Center vs Edge Comparison (with error bars = std)', 
                 fontsize=FONT_SIZES['subtitle'], fontweight='bold', y=0.995)
    plt.tight_layout()
    
    output_figure = output_path / "edge_vs_center_barplots_separate.png"
    plt.savefig(output_figure, dpi=150, bbox_inches='tight')
    print(f"\nBar plots saved to: {output_figure}")
    plt.close()


def visualize_grouped_metrics_analysis(output_folder="."):
    """
    Load the combined results CSV and create comprehensive visualizations
    grouping metrics by feature name across all ROIs.
    
    Creates:
    - Histograms of mean differences by feature
    - Scatter plots of center vs edge means
    - Box plots of effect sizes (Cohen's d)
    - Violin plots of p-values
    - Feature ranking by significance
    
    Parameters:
    -----------
    output_folder : str or Path
        Folder containing edge_vs_center_all_rois.csv
    """
    output_path = Path(output_folder)
    results_file = output_path / "edge_vs_center_all_rois.csv"
    
    if not results_file.exists():
        print(f"Results file not found: {results_file}")
        print("Please run the edge vs center analysis first.")
        return
    
    print("="*80)
    print("GROUPED METRICS ANALYSIS")
    print("="*80)
    print(f"\nLoading results from: {results_file}")
    
    # Load results
    df = pd.read_csv(results_file)
    
    print(f"Loaded {len(df)} rows with features: {df['feature'].nunique()} unique")
    print(f"ROIs: {df['roi_id'].nunique() if 'roi_id' in df.columns else 'N/A'}")
    
    # Group by feature
    feature_stats = df.groupby('feature').agg({
        'mean_difference': ['mean', 'std', 'min', 'max', 'count'],
        'percent_difference': ['mean', 'std'],
        'cohens_d': ['mean', 'std', 'min', 'max'],
        'mw_pvalue': ['mean', 'median', 'min'],
        'center_mean': ['mean', 'std'],
        'edge_mean': ['mean', 'std'],
        'center_n': ['sum'],
        'edge_n': ['sum']
    }).round(4)
    
    # Flatten column names
    feature_stats.columns = ['_'.join(col).strip() for col in feature_stats.columns.values]
    feature_stats = feature_stats.reset_index()
    
    print(f"\nFeature statistics computed for {len(feature_stats)} unique features")
    
    # Create comprehensive visualization
    fig = plt.figure(figsize=(20, 14))
    gs = fig.add_gridspec(3, 3, hspace=0.35, wspace=0.3)
    
    # 1. Histogram of mean differences (with log scale if needed)
    ax1 = fig.add_subplot(gs[0, 0])
    mean_diff_clean = feature_stats['mean_difference_mean'].dropna()
    if len(mean_diff_clean) > 0:
        ax1.hist(mean_diff_clean, bins=20, alpha=0.7, color='steelblue', edgecolor='black')
    ax1.axvline(0, color='red', linestyle='--', linewidth=2, label='No difference')
    ax1.set_xlabel('Mean Difference (Edge - Center)', fontsize=FONT_SIZES['tick'], fontweight='bold')
    ax1.set_ylabel('Frequency', fontsize=FONT_SIZES['tick'], fontweight='bold')
    ax1.set_title('Distribution of Mean Differences\nAcross All Features', fontsize=FONT_SIZES['label'], fontweight='bold')
    ax1.legend()
    ax1.grid(alpha=0.3)
    
    # 2. Scatter: Center mean vs Edge mean (with robust plotting)
    ax2 = fig.add_subplot(gs[0, 1])
    scatter = ax2.scatter(feature_stats['center_mean_mean'], feature_stats['edge_mean_mean'], 
                s=100, alpha=0.6, c=feature_stats['cohens_d_mean'], cmap='RdBu_r', 
                edgecolors='black', linewidth=1)
    min_val = min(feature_stats['center_mean_mean'].min(), feature_stats['edge_mean_mean'].min())
    max_val = max(feature_stats['center_mean_mean'].max(), feature_stats['edge_mean_mean'].max())
    ax2.plot([min_val, max_val], [min_val, max_val], 'k--', alpha=0.3, label='No difference')
    ax2.set_xlabel('Center Mean', fontsize=FONT_SIZES['tick'], fontweight='bold')
    ax2.set_ylabel('Edge Mean', fontsize=FONT_SIZES['tick'], fontweight='bold')
    ax2.set_title('Center vs Edge Means\n(colored by Cohen\'s d)', fontsize=FONT_SIZES['label'], fontweight='bold')
    ax2.legend()
    ax2.grid(alpha=0.3)
    cbar = plt.colorbar(scatter, ax=ax2)
    cbar.set_label('Cohen\'s d', fontweight='bold')
    
    # 3. Distribution of Cohen's d with robust scaling
    ax3 = fig.add_subplot(gs[0, 2])
    cohens_d_vals = feature_stats['cohens_d_mean'].dropna()
    if len(cohens_d_vals) > 0 and np.isfinite(cohens_d_vals).any():
        # Use robust percentiles to set reasonable bins
        q1, q99 = np.nanpercentile(cohens_d_vals, [1, 99])
        if np.isfinite(q1) and np.isfinite(q99):
            bins = np.linspace(q1, q99, 20)
        else:
            bins = 20
        ax3.hist(cohens_d_vals, bins=bins, alpha=0.7, color='coral', edgecolor='black')
    ax3.axvline(0, color='black', linestyle='-', linewidth=1.5, label='No effect')
    ax3.axvline(0.2, color='green', linestyle='--', linewidth=1.5, label='Small effect')
    ax3.axvline(-0.2, color='green', linestyle='--', linewidth=1.5)
    ax3.set_xlabel('Cohen\'s d (Effect Size)', fontsize=FONT_SIZES['tick'], fontweight='bold')
    ax3.set_ylabel('Frequency', fontsize=FONT_SIZES['tick'], fontweight='bold')
    ax3.set_title('Distribution of Effect Sizes\n(Cohen\'s d)', fontsize=FONT_SIZES['label'], fontweight='bold')
    ax3.legend(fontsize=FONT_SIZES['annotation'])
    ax3.grid(alpha=0.3)
    
    # 4. Significance categories
    ax4 = fig.add_subplot(gs[1, 0])
    df['sig_category'] = pd.cut(df['mw_pvalue'], 
                                 bins=[0, 0.001, 0.01, 0.05, 1.0],
                                 labels=['p<0.001', '0.001≤p<0.01', '0.01≤p<0.05', 'p≥0.05'])
    sig_counts = df['sig_category'].value_counts().sort_index()
    colors_sig = ['green', 'orange', 'yellow', 'lightcoral']
    ax4.bar(range(len(sig_counts)), sig_counts.values, color=colors_sig[:len(sig_counts)], edgecolor='black')
    ax4.set_xticks(range(len(sig_counts)))
    ax4.set_xticklabels(sig_counts.index, rotation=45, ha='right')
    ax4.set_ylabel('Frequency', fontsize=FONT_SIZES['tick'], fontweight='bold')
    ax4.set_title('Statistical Significance Distribution\n(Mann-Whitney U p-values)', fontsize=FONT_SIZES['label'], fontweight='bold')
    ax4.grid(alpha=0.3, axis='y')
    
    # 5. Percent difference box plot (robust to outliers)
    ax5 = fig.add_subplot(gs[1, 1])
    percent_diff_significant = df[df['mw_pvalue'] < 0.05]['percent_difference']
    percent_diff_nonsig = df[df['mw_pvalue'] >= 0.05]['percent_difference']
    
    # Use logarithmic scale for better visualization of wide ranges
    bp = ax5.boxplot([percent_diff_significant, percent_diff_nonsig], 
                      positions=[0, 1], widths=0.6, patch_artist=True,
                      showfliers=True, showmeans=True)
    for patch, color in zip(bp['boxes'], ['lightblue', 'lightcoral']):
        patch.set_facecolor(color)
    
    ax5.set_xticks([0, 1])
    ax5.set_xticklabels(['Significant\n(p<0.05)', 'Not Significant\n(p≥0.05)'])
    ax5.set_ylabel('Percent Difference (%)', fontsize=FONT_SIZES['tick'], fontweight='bold')
    ax5.set_title('Percent Differences by Significance\n(Box plot shows quartiles)', fontsize=FONT_SIZES['label'], fontweight='bold')
    ax5.axhline(0, color='red', linestyle='--', linewidth=1, alpha=0.5)
    ax5.grid(alpha=0.3, axis='y')
    
    # 6. Top 20 features by percent difference (with error bars showing std)
    ax6 = fig.add_subplot(gs[1, 2])
    top_features = feature_stats[feature_stats['feature'] != 'Gaussianity'].nlargest(20, 'percent_difference_mean')
    colors = ['green' if x > 0 else 'red' for x in top_features['percent_difference_mean']]
    ax6.barh(range(len(top_features)), top_features['percent_difference_mean'], 
             color=colors, alpha=0.7, edgecolor='black')
    ax6.set_yticks(range(len(top_features)))
    ax6.set_yticklabels(top_features['feature'], fontsize=FONT_SIZES['annotation'])
    ax6.set_xlabel('Percent Difference (%)', fontsize=FONT_SIZES['tick'], fontweight='bold')
    ax6.set_title('Top 20 Features by Absolute\nPercent Difference (excluding Gaussianity)', fontsize=FONT_SIZES['label'], fontweight='bold')
    ax6.axvline(0, color='black', linewidth=1)
    ax6.grid(alpha=0.3, axis='x')
    
    # 7. Cohen's d by feature (top 20) with error bars
    ax7 = fig.add_subplot(gs[2, 0])
    top_cohens = feature_stats[feature_stats['feature'] != 'Gaussianity'].nlargest(20, 'cohens_d_mean')
    colors_cohens = ['blue' if x > 0 else 'orange' for x in top_cohens['cohens_d_mean']]
    ax7.barh(range(len(top_cohens)), top_cohens['cohens_d_mean'], 
             xerr=top_cohens['cohens_d_std'],
             color=colors_cohens, alpha=0.7, edgecolor='black', capsize=3)
    ax7.set_yticks(range(len(top_cohens)))
    ax7.set_yticklabels(top_cohens['feature'], fontsize=FONT_SIZES['annotation'])
    ax7.set_xlabel('Cohen\'s d ± std', fontsize=FONT_SIZES['tick'], fontweight='bold')
    ax7.set_title('Top 20 Features by Effect Size\n(Cohen\'s d ± std, excluding Gaussianity)', fontsize=FONT_SIZES['label'], fontweight='bold')
    ax7.axvline(0, color='black', linewidth=1)
    ax7.grid(alpha=0.3, axis='x')
    
    # 8. Volcano plot with robust scaling
    ax8 = fig.add_subplot(gs[2, 1])
    log_pvals = -np.log10(df['mw_pvalue'] + 1e-300)
    scatter = ax8.scatter(df['percent_difference'], log_pvals, 
                         c=np.abs(df['cohens_d']), s=50, alpha=0.5, 
                         cmap='viridis', edgecolors='black', linewidth=0.5)
    ax8.axhline(-np.log10(0.05), color='red', linestyle='--', linewidth=2, label='p=0.05')
    ax8.axvline(0, color='black', linestyle='-', linewidth=1, alpha=0.3)
    
    # Set limits to percentiles to handle outliers (with NaN checking)
    percent_diff_clean = df['percent_difference'].dropna()
    if len(percent_diff_clean) > 0 and np.isfinite(percent_diff_clean).any():
        x_max = np.nanpercentile(np.abs(percent_diff_clean), 99)
        if np.isfinite(x_max) and x_max > 0:
            ax8.set_xlim(-x_max*1.1, x_max*1.1)
    
    ax8.set_xlabel('Percent Difference (%)', fontsize=FONT_SIZES['tick'], fontweight='bold')
    ax8.set_ylabel('-log10(p-value)', fontsize=FONT_SIZES['tick'], fontweight='bold')
    ax8.set_title('Volcano Plot: Effect vs Significance\n(robust scaling)', fontsize=FONT_SIZES['label'], fontweight='bold')
    ax8.legend()
    ax8.grid(alpha=0.3)
    cbar = plt.colorbar(scatter, ax=ax8)
    cbar.set_label('|Cohen\'s d|', fontweight='bold')
    
    # 9. Log-scale distribution of p-values
    ax9 = fig.add_subplot(gs[2, 2])
    pvals = df['mw_pvalue'].values
    ax9.hist(-np.log10(pvals + 1e-300), bins=30, alpha=0.7, color='purple', edgecolor='black')
    ax9.axvline(-np.log10(0.05), color='red', linestyle='--', linewidth=2, label='p=0.05 threshold')
    ax9.axvline(-np.log10(0.01), color='orange', linestyle='--', linewidth=2, label='p=0.01 threshold')
    ax9.set_xlabel('-log10(p-value)', fontsize=FONT_SIZES['tick'], fontweight='bold')
    ax9.set_ylabel('Frequency', fontsize=FONT_SIZES['tick'], fontweight='bold')
    ax9.set_title('P-value Distribution\n(log scale)', fontsize=FONT_SIZES['label'], fontweight='bold')
    ax9.legend(fontsize=FONT_SIZES['annotation'])
    ax9.grid(alpha=0.3)
    
    plt.suptitle('Grouped Metrics Analysis: Edge vs Center Fingerprints', 
                 fontsize=FONT_SIZES['subtitle'], fontweight='bold', y=0.995)
    
    # Save figure
    output_figure = output_path / "grouped_metrics_analysis.png"
    plt.savefig(output_figure, dpi=150, bbox_inches='tight')
    print(f"\nVisualization saved to: {output_figure}")
    
    # Save detailed feature statistics
    output_stats = output_path / "feature_grouped_statistics.csv"
    feature_stats.to_csv(output_stats, index=False)
    print(f"Feature statistics saved to: {output_stats}")
    
    # Print summary statistics
    print("\n" + "="*80)
    print("SUMMARY STATISTICS")
    print("="*80)
    
    print(f"\nTotal measurements: {len(df)}")
    print(f"Unique features: {df['feature'].nunique()}")
    print(f"Unique ROIs: {df['roi_id'].nunique() if 'roi_id' in df.columns else 'N/A'}")
    
    significant_features = len(df[df['mw_pvalue'] < 0.05].groupby('feature'))
    print(f"\nFeatures with significant differences (p < 0.05): {significant_features}/{df['feature'].nunique()}")
    
    print("\n" + "-"*80)
    print("Top 15 Most Significant Features (sorted by p-value):")
    print("-"*80)
    top_sig = feature_stats.nsmallest(15, 'mw_pvalue_min')
    for idx, row in top_sig.iterrows():
        print(f"  {row['feature']:20s}: p={row['mw_pvalue_min']:.2e}, "
              f"d={row['cohens_d_mean']:6.3f}, "
              f"Δ%={row['percent_difference_mean']:7.2f}%")
    
    print("\n" + "-"*80)
    print("Features with Largest Effect Sizes (|Cohen's d|):")
    print("-"*80)
    feature_stats['cohens_d_abs_mean'] = np.abs(feature_stats['cohens_d_mean'])
    largest_effects = feature_stats.nlargest(15, 'cohens_d_abs_mean')
    for idx, row in largest_effects.iterrows():
        direction = "↑ EDGE" if row['cohens_d_mean'] > 0 else "↓ EDGE"
        print(f"  {row['feature']:20s} {direction:10s}: d={row['cohens_d_mean']:6.3f}, "
              f"p={row['mw_pvalue_mean']:.2e}, Δ%={row['percent_difference_mean']:7.2f}%")
    
    print("\n" + "="*80)
    print("ANALYSIS COMPLETE")
    print("="*80)
    
    plt.show()


def visualize_roi_distribution_by_metric(output_folder="."):
    """
    Create histograms showing the distribution of ROIs for each metric,
    separated by center and edge classifications.
    
    This shows how many ROIs have each metric classified as edge vs center,
    providing insight into the prevalence of edge-center differences.
    
    Parameters:
    -----------
    output_folder : str or Path
        Folder containing edge_vs_center_all_rois.csv
    """
    output_path = Path(output_folder)
    results_file = output_path / "edge_vs_center_all_rois.csv"
    
    if not results_file.exists():
        print(f"Results file not found: {results_file}")
        return
    
    print("="*80)
    print("ROI DISTRIBUTION BY METRIC")
    print("="*80)
    
    # Load results
    df = pd.read_csv(results_file)
    
    # Get unique features
    features = sorted(df['feature'].unique())
    n_features = len(features)
    
    print(f"\nAnalyzing distribution of {n_features} metrics across ROIs...")
    
    # Create subplots - arrange in a grid
    cols = 7
    rows = (n_features + cols - 1) // cols
    
    fig, axes = plt.subplots(rows, cols, figsize=(24, 3.5 * rows))
    axes = axes.flatten() if n_features > 1 else [axes]
    
    for idx, feature in enumerate(features):
        ax = axes[idx]
        
        # Get data for this feature
        feature_data = df[df['feature'] == feature].copy()
        
        # Count center vs edge ROIs
        # A ROI is classified as "edge" if it has any edge fingerprints for this metric
        # and "center" if it has center fingerprints
        roi_center_counts = feature_data.groupby('roi_id').size()
        
        # For simplicity, count how many ROIs have this metric
        n_rois = feature_data['roi_id'].nunique()
        
        # Get mean values for center and edge, removing NaN and infinite values
        center_vals = feature_data['center_mean'].dropna()
        center_vals = center_vals[np.isfinite(center_vals)]
        
        edge_vals = feature_data['edge_mean'].dropna()
        edge_vals = edge_vals[np.isfinite(edge_vals)]
        
        # Plot histograms only if we have valid data
        if len(center_vals) > 0 or len(edge_vals) > 0:
            if len(center_vals) > 0:
                ax.hist(center_vals, bins=15, alpha=0.6, label=f'Center (n={len(center_vals)})', 
                        color='blue', edgecolor='black', linewidth=0.5)
            if len(edge_vals) > 0:
                ax.hist(edge_vals, bins=15, alpha=0.6, label=f'Edge (n={len(edge_vals)})', 
                        color='red', edgecolor='black', linewidth=0.5)
        
        ax.set_title(f'{feature}\n(ROIs: {n_rois})', fontsize=FONT_SIZES['tick'], fontweight='bold')
        ax.set_xlabel('Mean Value', fontsize=FONT_SIZES['annotation'])
        ax.set_ylabel('Frequency', fontsize=FONT_SIZES['annotation'])
        ax.legend(fontsize=FONT_SIZES['annotation'])
        ax.grid(alpha=0.3)
        
        # Rotate x labels if needed
        ax.tick_params(axis='both', labelsize=8)
    
    # Hide extra subplots
    for idx in range(n_features, len(axes)):
        axes[idx].set_visible(False)
    
    plt.suptitle('Distribution of Metrics: Center vs Edge Across All ROIs', 
                 fontsize=FONT_SIZES['subtitle'], fontweight='bold', y=0.995)
    plt.tight_layout()
    
    # Save figure
    output_figure = output_path / "roi_distribution_by_metric.png"
    plt.savefig(output_figure, dpi=150, bbox_inches='tight')
    print(f"\nVisualization saved to: {output_figure}")
    
    # Print summary statistics
    print("\n" + "="*80)
    print("SUMMARY: ROI DISTRIBUTION BY METRIC")
    print("="*80)
    
    summary_stats = []
    for feature in features:
        feature_data = df[df['feature'] == feature]
        n_rois = feature_data['roi_id'].nunique()
        
        # Remove NaN and infinite values
        center_mean_vals = feature_data['center_mean'].dropna()
        center_mean_vals = center_mean_vals[np.isfinite(center_mean_vals)]
        
        edge_mean_vals = feature_data['edge_mean'].dropna()
        edge_mean_vals = edge_mean_vals[np.isfinite(edge_mean_vals)]
        
        n_center = len(center_mean_vals)
        n_edge = len(edge_mean_vals)
        center_mean = center_mean_vals.mean() if n_center > 0 else np.nan
        edge_mean = edge_mean_vals.mean() if n_edge > 0 else np.nan
        
        summary_stats.append({
            'feature': feature,
            'n_rois': n_rois,
            'n_center_measures': n_center,
            'n_edge_measures': n_edge,
            'center_mean': center_mean,
            'edge_mean': edge_mean
        })
    
    summary_df = pd.DataFrame(summary_stats)
    
    print(f"\nTotal metrics: {len(summary_df)}")
    print(f"\nMetrics with most ROI coverage:")
    print(summary_df.nlargest(10, 'n_rois')[['feature', 'n_rois', 'n_center_measures', 'n_edge_measures']].to_string(index=False))
    
    # Save summary
    summary_file = output_path / "roi_distribution_summary.csv"
    summary_df.to_csv(summary_file, index=False)
    print(f"\nSummary statistics saved to: {summary_file}")
    
    plt.show()


def create_comprehensive_comparison_figure(output_folder="."):
    """
    Create a single comprehensive figure with multiple clear comparisons between
    edge and center metrics, organized for easy interpretation.
    
    Parameters:
    -----------
    output_folder : str or Path
        Folder containing edge_vs_center_all_rois.csv
    """
    output_path = Path(output_folder)
    results_file = output_path / "edge_vs_center_all_rois.csv"
    
    if not results_file.exists():
        print(f"Results file not found: {results_file}")
        return
    
    print("="*80)
    print("CREATING COMPREHENSIVE EDGE vs CENTER COMPARISON FIGURE")
    print("="*80)
    
    df = pd.read_csv(results_file)
    
    # Group by feature
    feature_stats = df.groupby('feature').agg({
        'center_mean': ['mean', 'std'],
        'edge_mean': ['mean', 'std'],
        'percent_difference': 'mean',
        'mw_pvalue': 'min',
        'cohens_d': 'mean',
        'center_n': 'sum',
        'edge_n': 'sum'
    }).round(4)
    
    feature_stats.columns = ['_'.join(col).strip() for col in feature_stats.columns.values]
    feature_stats = feature_stats.reset_index()
    
    # Sort by absolute percent difference
    feature_stats['abs_percent_diff'] = np.abs(feature_stats['percent_difference_mean'])
    feature_stats = feature_stats.sort_values('abs_percent_diff', ascending=False)
    
    # Create large figure with multiple subplots
    fig = plt.figure(figsize=(24, 16))
    gs = fig.add_gridspec(3, 2, hspace=0.35, wspace=0.3)
    
    # 1. TOP LEFT: Large bar comparison of top 12 metrics
    ax1 = fig.add_subplot(gs[0:2, 0])
    top_12 = feature_stats.head(12)
    
    x_pos = np.arange(len(top_12))
    width = 0.35
    
    bars1 = ax1.bar(x_pos - width/2, top_12['center_mean_mean'], width, 
                    label='CENTER', color='#4ECDC4', alpha=0.85, 
                    edgecolor='black', linewidth=1.5, 
                    yerr=top_12['center_mean_std'], capsize=5, error_kw={'linewidth': 1.5})
    
    bars2 = ax1.bar(x_pos + width/2, top_12['edge_mean_mean'], width, 
                    label='EDGE', color='#FF6B6B', alpha=0.85, 
                    edgecolor='black', linewidth=1.5,
                    yerr=top_12['edge_mean_std'], capsize=5, error_kw={'linewidth': 1.5})
    
    ax1.set_ylabel('Mean Value ± Std', fontweight='bold', fontsize=FONT_SIZES['label'])
    ax1.set_xlabel('Metric', fontweight='bold', fontsize=FONT_SIZES['label'])
    ax1.set_title('Top 12 Metrics: Center vs Edge Values', fontweight='bold', fontsize=FONT_SIZES['tick'])
    ax1.set_xticks(x_pos)
    ax1.set_xticklabels(top_12['feature'], rotation=45, ha='right', fontsize=FONT_SIZES['tick'])
    ax1.legend(fontsize=FONT_SIZES['label'], loc='upper right')
    ax1.grid(True, alpha=0.3, axis='y')
    ax1.set_axisbelow(True)
    
    # Add significance stars
    for i, (idx, row) in enumerate(top_12.iterrows()):
        if row['mw_pvalue_min'] < 0.001:
            sig = "***"
        elif row['mw_pvalue_min'] < 0.01:
            sig = "**"
        elif row['mw_pvalue_min'] < 0.05:
            sig = "*"
        else:
            sig = "ns"
        
        y_pos = max(row['center_mean_mean'] + row['center_mean_std'],
                   row['edge_mean_mean'] + row['edge_mean_std']) * 1.1
        ax1.text(i, y_pos, sig, ha='center', va='bottom', fontweight='bold', fontsize=FONT_SIZES['label'])
    
    # 2. TOP RIGHT: Percent difference for top metrics
    ax2 = fig.add_subplot(gs[0, 1])
    top_10_diff = feature_stats.head(10)
    colors_diff = ['#FF6B6B' if x > 0 else '#4ECDC4' for x in top_10_diff['percent_difference_mean']]
    
    bars = ax2.barh(range(len(top_10_diff)), top_10_diff['percent_difference_mean'], 
                    color=colors_diff, alpha=0.85, edgecolor='black', linewidth=1.5)
    
    ax2.set_yticks(range(len(top_10_diff)))
    ax2.set_yticklabels(top_10_diff['feature'], fontsize=FONT_SIZES['tick'])
    ax2.set_xlabel('Percent Difference (%)', fontweight='bold', fontsize=FONT_SIZES['label'])
    ax2.set_title('Top 10 Metrics: Percent Difference\n(Red=Edge Higher, Cyan=Center Higher)', 
                  fontweight='bold', fontsize=FONT_SIZES['label'])
    ax2.axvline(0, color='black', linewidth=2)
    ax2.grid(True, alpha=0.3, axis='x')
    ax2.set_axisbelow(True)
    
    # Add percentage values on bars
    for i, (idx, row) in enumerate(top_10_diff.iterrows()):
        val = row['percent_difference_mean']
        x_pos_text = val + (3 if val > 0 else -3)
        ax2.text(x_pos_text, i, f'{val:.1f}%', va='center', 
                ha='left' if val > 0 else 'right', fontweight='bold', fontsize=FONT_SIZES['annotation'])
    
    # 3. MIDDLE RIGHT: Effect sizes (Cohen's d)
    ax3 = fig.add_subplot(gs[1, 1])
    top_10_d = feature_stats.head(10)
    colors_d = ['#FF6B6B' if x > 0 else '#4ECDC4' for x in top_10_d['cohens_d_mean']]
    
    bars = ax3.barh(range(len(top_10_d)), top_10_d['cohens_d_mean'], 
                    color=colors_d, alpha=0.85, edgecolor='black', linewidth=1.5)
    
    ax3.set_yticks(range(len(top_10_d)))
    ax3.set_yticklabels(top_10_d['feature'], fontsize=FONT_SIZES['tick'])
    ax3.set_xlabel('Cohen\'s d (Effect Size)', fontweight='bold', fontsize=FONT_SIZES['label'])
    ax3.set_title('Top 10 Metrics: Effect Sizes', fontweight='bold', fontsize=FONT_SIZES['label'])
    ax3.axvline(0, color='black', linewidth=2)
    ax3.axvline(0.2, color='green', linestyle='--', linewidth=1.5, alpha=0.7, label='Small effect')
    ax3.axvline(-0.2, color='green', linestyle='--', linewidth=1.5, alpha=0.7)
    ax3.grid(True, alpha=0.3, axis='x')
    ax3.set_axisbelow(True)
    ax3.legend(fontsize=FONT_SIZES['annotation'])
    
    # Add effect size values
    for i, (idx, row) in enumerate(top_10_d.iterrows()):
        val = row['cohens_d_mean']
        x_pos_text = val + (0.05 if val > 0 else -0.05)
        ax3.text(x_pos_text, i, f'{val:.3f}', va='center', 
                ha='left' if val > 0 else 'right', fontweight='bold', fontsize=FONT_SIZES['annotation'])
    
    # 4. BOTTOM: Summary statistics
    ax4 = fig.add_subplot(gs[2, :])
    ax4.axis('off')
    
    # Create summary text
    n_total = len(df)
    n_significant = len(df[df['mw_pvalue'] < 0.05])
    n_highly_sig = len(df[df['mw_pvalue'] < 0.01])
    n_very_highly_sig = len(df[df['mw_pvalue'] < 0.001])
    
    edge_higher = len(df[df['percent_difference'] > 0])
    center_higher = len(df[df['percent_difference'] < 0])
    
    summary_text = f"""
    ANALYSIS SUMMARY:
    
    Total Measurements: {n_total:,}  |  Unique Metrics: {df['feature'].nunique()}  |  Unique ROIs: {df['roi_id'].nunique() if 'roi_id' in df.columns else 'N/A'}
    
    SIGNIFICANCE DISTRIBUTION:
    • Significant (p < 0.05): {n_significant} ({100*n_significant/n_total:.1f}%)  |  Highly significant (p < 0.01): {n_highly_sig} ({100*n_highly_sig/n_total:.1f}%)  |  Very highly significant (p < 0.001): {n_very_highly_sig} ({100*n_very_highly_sig/n_total:.1f}%)
    
    DIRECTION OF DIFFERENCES:
    • EDGE Higher: {edge_higher} measurements ({100*edge_higher/n_total:.1f}%)  |  CENTER Higher: {center_higher} measurements ({100*center_higher/n_total:.1f}%)
    
    INTERPRETATION:
    Positive % difference = EDGE values are higher than CENTER values  |  Negative % difference = CENTER values are higher than EDGE values
    Positive d = EDGE tends to be higher (on average)  |  Negative d = CENTER tends to be higher (on average)
    """
    
    ax4.text(0.5, 0.5, summary_text, transform=ax4.transAxes, 
            fontsize=FONT_SIZES['label'], verticalalignment='center', horizontalalignment='center',
            bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5),
            family='monospace', fontweight='bold')
    
    plt.suptitle('Comprehensive Edge vs Center Fingerprint Metrics Comparison', 
                 fontsize=FONT_SIZES['annotation'], fontweight='bold', y=0.995)
    
    output_figure = output_path / "comprehensive_edge_vs_center_comparison.png"
    plt.savefig(output_figure, dpi=150, bbox_inches='tight')
    print(f"\nComprehensive comparison figure saved to: {output_figure}")
    plt.close()

def create_depth_vs_metrics_scatterplots(output_folder=".", raw_data_root="D:/000 - Data Tijmen"):
    """
    Create scatterplots showing the relationship between track depth and fingerprint metrics.
    
    Generates two versions:
    1. Absolute depth (in micrometers)
    2. Relative depth (normalized by the cell center's depth)
    
    One plot per metric with depth on x-axis and metric value on y-axis.
    
    Parameters:
    -----------
    output_folder : str or Path
        Folder containing edge_vs_center_all_rois.csv (to get processed ROI info)
    raw_data_root : str or Path
        Root directory containing raw tracking data (e.g., "D:/000 - Data Tijmen")
    """
    output_path = Path(output_folder)
    raw_data_root = Path(raw_data_root)
    
    print("\n" + "="*80)
    print("CREATING DEPTH vs METRICS SCATTERPLOTS")
    print("="*80)
    
    # We need to reconstruct the depth data from raw tracking files
    # Load all ROI results to determine which ROIs were processed
    results_file = output_path / "edge_vs_center_all_rois.csv"
    
    if not results_file.exists():
        print(f"Results file not found: {results_file}")
        print("Please run the main analysis first to generate edge_vs_center_all_rois.csv")
        return
    
    results_df = pd.read_csv(results_file)
    
    # Extract unique ROI paths from the results
    unique_roi_ids = results_df['roi_id'].unique() if 'roi_id' in results_df.columns else []
    
    if len(unique_roi_ids) == 0:
        print("No ROI data found in results file")
        return
    
    print(f"Processing {len(unique_roi_ids)} ROIs for depth analysis...")
    print(f"Raw data root: {raw_data_root}")
    
    # Collect data: depth vs metrics
    # Store parallel arrays for each metric: {metric_name: {'depths_abs': [...], 'depths_rel': [...], 'values': [...]}}
    all_metric_data = {fname: {'depths_abs': [], 'depths_rel': [], 'values': []} for fname in FP_NAMES}
    
    successful_rois = 0
    failed_rois = 0
    
    # Process each ROI
    for roi_id in unique_roi_ids:
        roi_parts = roi_id.split('/')
        if len(roi_parts) < 2:
            continue
        
        patient_folder = roi_parts[0]  # e.g., "Patient 1A"
        roi_name = roi_parts[-1]  # e.g., "ROIspotsred_1_split" (take the last part)
        
        # Find the receptor folder by searching the filesystem
        # The roi_id might be: "Patient 9A/ROIspotsred_98_split/ROIspotsred_98_split"
        # Or it might be: "Patient 9A/FLT/ROIspotsred_98_split"
        receptor_folder = None
        
        # Try to find the raw file by checking all receptor folders
        raw_file = None
        for receptor in ['FLT', 'Tala', 'TIM', 'Vada']:
            candidate_raw = raw_data_root / 'Leukemia' / patient_folder / receptor / f'{roi_name}.csv'
            if candidate_raw.exists():
                raw_file = candidate_raw
                receptor_folder = receptor
                break
        
        if raw_file is None:
            print(f"  ⚠ Raw file not found for {roi_id} (tried all receptors)")
            failed_rois += 1
            continue
        
        # Find fingerprint file - this should be in the Results folder
        # Try multiple patterns since we now know the receptor
        fp_file = None
        if receptor_folder:
            fp_search_patterns = [
                output_path.parent / f'Leukemia_split' / receptor_folder / patient_folder / roi_name / f'{roi_name}_all_tracks_features.csv',
                output_path.parent / f'leukemia_split' / receptor_folder / patient_folder / roi_name / f'{roi_name}_all_tracks_features.csv',
                output_path.parent / f'leukemia' / receptor_folder / patient_folder / roi_name / f'{roi_name}_all_tracks_features.csv',
            ]
            
            for pattern in fp_search_patterns:
                if pattern.exists():
                    fp_file = pattern
                    break
        
        if fp_file is None:
            print(f"  ⚠ Fingerprint file not found for {roi_id}")
            failed_rois += 1
            continue
        
        # Load data
        try:
            raw_df = load_raw_tracking_data(raw_file)
            fp_df = load_fingerprint_features(fp_file)
            
            if raw_df is None or fp_df is None or len(raw_df) == 0 or len(fp_df) == 0:
                print(f"  ⚠ Failed to load data for {roi_id}")
                failed_rois += 1
                continue
            
            # Compute track centroids from raw data
            centroids = {}
            for particle_id, group in raw_df.groupby('particle'):
                x_mean = group['x'].mean()
                y_mean = group['y'].mean()
                z_mean = group['z'].mean()  # This will be 0, but we need it for consistency
                centroids[particle_id] = np.array([x_mean, y_mean, z_mean])
            
            centroids_array = np.array([centroids[tid] for tid in sorted(centroids.keys())])
            track_ids = np.array(sorted(centroids.keys()))
            
            if len(track_ids) == 0:
                print(f"  ⚠ No track centroids for {roi_id}")
                failed_rois += 1
                continue
            
            # Classify tracks as edge vs center using convex hull
            try:
                hull = ConvexHull(centroids_array[:, :2])  # 2D convex hull (XY plane)
                hull_vertices_2d = centroids_array[hull.vertices, :2]
                
                # Calculate distance from each track centroid to the convex hull boundary
                depth_values = np.zeros(len(track_ids))
                
                for i, point in enumerate(centroids_array):
                    # Distance to each hull vertex
                    vertex_distances = np.linalg.norm(hull_vertices_2d - point[:2], axis=1)
                    depth_values[i] = np.min(vertex_distances)  # Depth = distance to nearest hull vertex
                
            except Exception as e:
                print(f"  ⚠ Could not compute convex hull for {roi_id}: {e}")
                failed_rois += 1
                continue
            
            # Create a mapping from track_id to depth value
            track_depth_map = {tid: depth_values[i] for i, tid in enumerate(track_ids)}
            
            # Calculate center depth (mean depth of all tracks)
            center_depth = np.mean(depth_values)
            
            # For each track in the fingerprints, get its depth and the metric values
            metrics_collected = 0
            
            # Determine which column has the track ID in fingerprints
            track_id_col = None
            if 'track_id' in fp_df.columns:
                track_id_col = 'track_id'
            elif 'Track ID' in fp_df.columns:
                track_id_col = 'Track ID'
            
            # Process each fingerprint row (one per track)
            for idx, row in fp_df.iterrows():
                # Get track ID from fingerprint row
                if track_id_col is not None:
                    tid = row[track_id_col]
                else:
                    # If no track ID column, assume fingerprint index matches track ID
                    tid = idx
                
                # Skip if this track doesn't have depth data
                if tid not in track_depth_map:
                    continue
                
                # Get depth (distance to convex hull) for this track
                z_abs = track_depth_map[tid]
                z_rel = z_abs - center_depth  # Relative to the mean depth
                
                # For each metric in this fingerprint row
                for metric_name in FP_NAMES:
                    if metric_name not in fp_df.columns:
                        continue
                    
                    # Get metric value from this row
                    metric_val = row[metric_name]
                    
                    if not np.isnan(metric_val) and np.isfinite(metric_val):
                        all_metric_data[metric_name]['depths_abs'].append(z_abs)
                        all_metric_data[metric_name]['depths_rel'].append(z_rel)
                        all_metric_data[metric_name]['values'].append(metric_val)
                        metrics_collected += 1
            
            print(f"  ✓ Processed {roi_id}: {len(track_ids)} tracks, {metrics_collected} metric pairs")
            successful_rois += 1
            
        except Exception as e:
            print(f"  ⚠ Error processing {roi_id}: {e}")
            failed_rois += 1
            continue
    
    # Check if we have any data
    total_pairs = sum(len(data['values']) for data in all_metric_data.values())
    if total_pairs == 0:
        print("No valid depth-metric pairs found!")
        return
    
    print(f"\nTotal depth-metric pairs collected: {total_pairs}")
    
    # Create scatterplots for each metric
    # Get only metrics that have data
    metrics_with_data = {name: data for name, data in all_metric_data.items() if len(data['values']) > 0}
    
    n_metrics = len(metrics_with_data)
    cols = 5
    rows = (n_metrics + cols - 1) // cols
    
    # ===== ABSOLUTE DEPTH PLOTS =====
    print(f"\nCreating {n_metrics} scatterplots for ABSOLUTE DEPTH...")
    
    fig, axes = plt.subplots(rows, cols, figsize=(24, 4.5 * rows))
    axes = axes.flatten()
    
    for idx, (metric_name, metric_data) in enumerate(sorted(metrics_with_data.items())):
        ax = axes[idx]
        
        # Get parallel arrays for this metric (already filtered during collection)
        valid_depths = np.array(metric_data['depths_abs'])
        valid_metrics = np.array(metric_data['values'])
        
        # Additional safety: remove any remaining NaN/Inf values
        mask = np.isfinite(valid_depths) & np.isfinite(valid_metrics)
        valid_depths = valid_depths[mask]
        valid_metrics = valid_metrics[mask]
        
        if len(valid_depths) < 5:
            ax.text(0.5, 0.5, f'Insufficient data (n={len(valid_depths)})',
                   transform=ax.transAxes, ha='center', va='center', fontsize=FONT_SIZES['tick'])
            ax.set_title(metric_name)
            continue
        
        # Create scatter plot with density coloring
        scatter = ax.scatter(valid_depths, valid_metrics, alpha=0.5, s=20, c=valid_depths, cmap='viridis')
        
        # Add trend line (with error handling)
        try:
            # Check for NaN/Inf in data
            if np.any(np.isnan(valid_depths)) or np.any(np.isnan(valid_metrics)) or \
               np.any(np.isinf(valid_depths)) or np.any(np.isinf(valid_metrics)):
                print(f"Warning: {metric_name} contains NaN/Inf values, skipping trend line")
            # Check for variance
            elif np.std(valid_depths) < 1e-10 or np.std(valid_metrics) < 1e-10:
                print(f"Warning: {metric_name} has no variance, skipping trend line")
            else:
                z = np.polyfit(valid_depths, valid_metrics, 1)
                p = np.poly1d(z)
                x_line = np.linspace(valid_depths.min(), valid_depths.max(), 100)
                ax.plot(x_line, p(x_line), "r-", linewidth=2, alpha=0.8, label=f'Trend')
        except np.linalg.LinAlgError as e:
            print(f"Warning: Could not fit trend line for {metric_name}: {e}")
        
        # Calculate correlation (with error handling)
        try:
            corr = np.corrcoef(valid_depths, valid_metrics)[0, 1]
        except Exception as e:
            print(f"Warning: Could not calculate correlation for {metric_name}: {e}")
            corr = np.nan
        
        ax.set_xlabel('Depth (µm)', fontweight='bold')
        ax.set_ylabel(metric_name, fontweight='bold')
        ax.set_title(f'{metric_name}\n(n={len(valid_depths)}, r={corr:.3f})', fontweight='bold')
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=FONT_SIZES['annotation'])
    
    # Hide unused subplots
    for idx in range(len(metrics_with_data), len(axes)):
        axes[idx].set_visible(False)
    
    plt.suptitle('Track Depth vs Fingerprint Metrics (Absolute Depth in µm)', 
                 fontsize=FONT_SIZES['annotation'], fontweight='bold', y=0.995)
    plt.tight_layout()
    
    output_figure = output_path / "depth_vs_metrics_absolute.png"
    plt.savefig(output_figure, dpi=150, bbox_inches='tight')
    print(f"Saved to: {output_figure}")
    plt.close()
    
    # ===== RELATIVE DEPTH PLOTS =====
    print(f"Creating {n_metrics} scatterplots for RELATIVE DEPTH...")
    
    fig, axes = plt.subplots(rows, cols, figsize=(24, 4.5 * rows))
    axes = axes.flatten()
    
    for idx, (metric_name, metric_data) in enumerate(sorted(metrics_with_data.items())):
        ax = axes[idx]
        
        # Get parallel arrays for this metric (already filtered during collection)
        valid_depths_rel = np.array(metric_data['depths_rel'])
        valid_metrics = np.array(metric_data['values'])
        
        # Additional safety: remove any remaining NaN/Inf values
        mask = np.isfinite(valid_depths_rel) & np.isfinite(valid_metrics)
        valid_depths_rel = valid_depths_rel[mask]
        valid_metrics = valid_metrics[mask]
        
        if len(valid_depths_rel) < 5:
            ax.text(0.5, 0.5, f'Insufficient data (n={len(valid_depths_rel)})',
                   transform=ax.transAxes, ha='center', va='center', fontsize=FONT_SIZES['tick'])
            ax.set_title(metric_name)
            continue
        
        # Create scatter plot with density coloring
        scatter = ax.scatter(valid_depths_rel, valid_metrics, alpha=0.5, s=20, 
                            c=valid_depths_rel, cmap='RdBu_r')
        
        # Add trend line (with error handling)
        try:
            # Check for NaN/Inf in data
            if np.any(np.isnan(valid_depths_rel)) or np.any(np.isnan(valid_metrics)) or \
               np.any(np.isinf(valid_depths_rel)) or np.any(np.isinf(valid_metrics)):
                print(f"Warning: {metric_name} contains NaN/Inf values, skipping trend line")
            # Check for variance
            elif np.std(valid_depths_rel) < 1e-10 or np.std(valid_metrics) < 1e-10:
                print(f"Warning: {metric_name} has no variance, skipping trend line")
            else:
                z = np.polyfit(valid_depths_rel, valid_metrics, 1)
                p = np.poly1d(z)
                x_line = np.linspace(valid_depths_rel.min(), valid_depths_rel.max(), 100)
                ax.plot(x_line, p(x_line), "g-", linewidth=2, alpha=0.8, label=f'Trend')
        except np.linalg.LinAlgError as e:
            print(f"Warning: Could not fit trend line for {metric_name}: {e}")
        
        # Calculate correlation (with error handling)
        try:
            corr = np.corrcoef(valid_depths_rel, valid_metrics)[0, 1]
        except Exception as e:
            print(f"Warning: Could not calculate correlation for {metric_name}: {e}")
            corr = np.nan
        
        ax.set_xlabel('Relative Depth (µm, 0 = cell center)', fontweight='bold')
        ax.set_ylabel(metric_name, fontweight='bold')
        ax.set_title(f'{metric_name}\n(n={len(valid_depths_rel)}, r={corr:.3f})', fontweight='bold')
        ax.grid(True, alpha=0.3)
        ax.axvline(0, color='black', linestyle='--', linewidth=1.5, alpha=0.5, label='Center')
        ax.legend(fontsize=FONT_SIZES['annotation'])
    
    # Hide unused subplots
    for idx in range(len(metrics_with_data), len(axes)):
        axes[idx].set_visible(False)
    
    plt.suptitle('Track Depth vs Fingerprint Metrics (Relative Depth, normalized to cell center)', 
                 fontsize=FONT_SIZES['annotation'], fontweight='bold', y=0.995)
    plt.tight_layout()
    
    output_figure = output_path / "depth_vs_metrics_relative.png"
    plt.savefig(output_figure, dpi=150, bbox_inches='tight')
    print(f"Saved to: {output_figure}")
    plt.close()
    
    # Print summary statistics
    print("\n" + "="*80)
    print("DEPTH vs METRICS ANALYSIS SUMMARY")
    print("="*80)
    print(f"Successful ROIs: {successful_rois}/{len(unique_roi_ids)}")
    print(f"Failed ROIs: {failed_rois}/{len(unique_roi_ids)}")
    total_pairs = sum(len(data['values']) for data in all_metric_data.values())
    print(f"Total depth-metric pairs: {total_pairs}")
    print(f"Metrics with data: {len(metrics_with_data)}")
    print(f"\nTwo visualizations created:")
    print(f"  1. Absolute depth (in µm): {output_path / 'depth_vs_metrics_absolute.png'}")
    print(f"  2. Relative depth (normalized by cell center): {output_path / 'depth_vs_metrics_relative.png'}")
    print("="*80)
    print("\nDepth vs metrics scatterplots complete!")

if __name__ == "__main__":
    # Toggle for database-wide analysis
    PERFORM_DATABASE_WIDE_ANALYSIS = False  # Set to True to analyze all data grouped
    PERFORM_VISUALIZATION = False  # Set to True to create grouped metrics visualizations
    PERFORM_SEPARATE_BARPLOTS = False  # Set to True for separate edge vs center bar plots
    PERFORM_COMPREHENSIVE_FIGURE = False  # Set to True for comprehensive comparison figure
    PERFORM_ROI_DISTRIBUTION = False  # Set to True to show ROI distribution histograms
    PERFORM_DEPTH_ANALYSIS = True  # Set to True to create depth vs metrics scatterplots
    
    # Run per-ROI analysis first
    #run_leukemia_edge_center_analysis(show_per_roi_visualizations=False)
    
    # Then perform database-wide analysis if enabled
    if PERFORM_DATABASE_WIDE_ANALYSIS:
        print("\n\n")
        analyze_database_wide_edge_center_differences()
    
    # Create separate bar plots if enabled
    if PERFORM_SEPARATE_BARPLOTS:
        print("\n\n")
        create_separate_edge_center_barplots(DEFAULT_EDGE_CENTER_OUTPUT)
    
    # Create comprehensive comparison figure if enabled
    if PERFORM_COMPREHENSIVE_FIGURE:
        print("\n\n")
        create_comprehensive_comparison_figure(DEFAULT_EDGE_CENTER_OUTPUT)
    
    # Create grouped metrics visualizations if enabled
    if PERFORM_VISUALIZATION:
        print("\n\n")
        visualize_grouped_metrics_analysis(DEFAULT_EDGE_CENTER_OUTPUT)
    
    # Create ROI distribution histograms if enabled
    if PERFORM_ROI_DISTRIBUTION:
        print("\n\n")
        visualize_roi_distribution_by_metric(DEFAULT_EDGE_CENTER_OUTPUT)
    
    # Create depth vs metrics scatterplots if enabled
    if PERFORM_DEPTH_ANALYSIS:
        print("\n\n")
        create_depth_vs_metrics_scatterplots(
            output_folder=DEFAULT_EDGE_CENTER_OUTPUT,
            raw_data_root=DEFAULT_RAW_DATA_FOLDER
        )

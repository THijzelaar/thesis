"""
Spatial Fingerprint Analysis

Relates fingerprint features to track positions within cells to identify:
- Hotspots: regions with high track density using kernel density estimation (KDE)
- Feature gradients: how fingerprint features vary spatially
- Sub-cellular localization: whether certain features cluster in specific regions
- Anomalous regions: areas with unusual feature signatures
- Diffusion type hotspots: spatial regions enriched for specific diffusion types
- Position-diffusion relationships: how cell location influences diffusion behavior

This script loads raw tracking data, fingerprint features, and DeepSPT diffusion type
predictions. It identifies spatial hotspots via KDE and analyzes their relationship
with both fingerprint metrics and diffusion types.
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
from scipy.spatial import distance_matrix, cKDTree
from scipy.stats import gaussian_kde
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import DBSCAN, KMeans
from sklearn.neighbors import NearestNeighbors
import pickle

try:
    import umap
from thesis.utils.visualization import setup_plot_style, FONT_SIZES
    UMAP_AVAILABLE = True
except ImportError:
    UMAP_AVAILABLE = False
    print("⚠ Warning: umap not installed. UMAP analysis will be skipped.")

# Import from utils
from utils import (
    FP_NAMES, load_patient_data, load_matched_track_fingerprint_data,
    plot_umap_feature, plot_spatial_tracks, plot_distribution_comparison, setup_plot_style,
    rank_features_by_discriminability, load_raw_tracking_data, compute_track_centroids
)
from utils.color_config import get_patient_colormap, get_state_color

warnings.filterwarnings('ignore')
setup_plot_style('paper')

# Analysis parameters
GRID_RESOLUTION = 10  # Number of grid cells per dimension for spatial binning
DENSITY_RADIUS = 1.0  # Radius (in µm) for density estimation around each point
N_SPATIAL_CLUSTERS = 5  # Number of spatial regions to identify
MIN_TRACKS_PER_REGION = 5  # Minimum tracks in a region for analysis

# Kernel Density Estimation (KDE) parameters
KDE_BANDWIDTH = 0.25  # Bandwidth for kernel density estimation (µm)
N_KDE_HOTSPOTS = 8  # Number of hotspots to identify from KDE peaks
KDE_CONTOUR_LEVELS = 10  # Number of contour levels for KDE visualization

# Diffusion type parameters
DIFFUSION_TYPES = {
    0: 'Normal',
    1: 'Directed',
    2: 'Confined',
    3: 'Subdiffusive'
}
DIFFUSION_TYPE_NAMES = {
    0: 'ND',  # Normal Diffusion
    1: 'DM',  # Directed Motion
    2: 'CD',  # Confined Diffusion
    3: 'SD'   # Subdiffusive
}
DIFFUSION_TYPE_COLORS = {
    0: '#1f77b4',  # Blue - Normal
    1: '#ff7f0e',  # Orange - Directed
    2: '#2ca02c',  # Green - Confined
    3: '#d62728'   # Red - Subdiffusive
}


# ============================================================================
# CORE FUNCTIONS
# ============================================================================

# NOTE: load_raw_tracking_data() and compute_track_centroids() are now imported from utils
# load_fingerprint_features() is custom for loading fingerprint CSV files (no utils equivalent)
# load_diffusion_predictions() is custom for this analysis

def load_fingerprint_features(fingerprint_csv_path):
    """
    Load fingerprint features from CSV file.
    
    Parameters:
    -----------
    fingerprint_csv_path : str or Path
        Path to CSV file with fingerprint features (output from DeepSPT)
        
    Returns:
    --------
    pd.DataFrame : DataFrame with features and track IDs
    """
    print(f"Loading fingerprint features from: {fingerprint_csv_path}")
    
    try:
        df = pd.read_csv(fingerprint_csv_path)
        
        # Expected columns: FP_NAMES
        feature_cols = [col for col in FP_NAMES if col in df.columns]
        
        if len(feature_cols) == 0:
            print("  ✗ No fingerprint features found in CSV")
            return None
        
        print(f"  ✓ Loaded fingerprints with {len(feature_cols)} features")
        print(f"  ✓ Total tracks: {len(df)}")
        
        return df
        
    except Exception as e:
        print(f"  ✗ Error loading fingerprints: {e}")
        return None


def load_diffusion_predictions(ensemble_pred_path):
    """
    Load DeepSPT ensemble predictions for diffusion types.
    
    Parameters:
    -----------
    ensemble_pred_path : str or Path
        Path to ensemble_pred.pkl file containing diffusion type predictions
        Expected format: list of arrays, one array per track with step-level predictions
        
    Returns:
    --------
    tuple : (diffusion_types, probabilities, track_ids)
        diffusion_types: list of arrays (one per track) with step-level predictions
        probabilities: list of arrays or single array with confidence scores
        track_ids: list or array of track IDs (if available)
    """
    print(f"Loading diffusion predictions from: {ensemble_pred_path}")
    
    try:
        with open(ensemble_pred_path, 'rb') as f:
            pred_data = pickle.load(f)
        
        # Handle different pickle formats
        if isinstance(pred_data, dict):
            # Dictionary format
            if 'predictions' in pred_data:
                diffusion_types = pred_data['predictions']
            elif 'preds' in pred_data:
                diffusion_types = pred_data['preds']
            else:
                diffusion_types = pred_data.get(list(pred_data.keys())[0])
                
            probabilities = pred_data.get('probabilities', pred_data.get('probs', None))
            track_ids = pred_data.get('track_ids', None)
        else:
            # Array or list format - use as-is (keeps track-by-track structure)
            diffusion_types = pred_data
            probabilities = None
            track_ids = None
        
        # Ensure it's a list of arrays (track-by-track format)
        if isinstance(diffusion_types, list):
            # Convert each element to int array
            diffusion_types = [np.asarray(d, dtype=int) for d in diffusion_types]
            num_tracks = len(diffusion_types)
            total_steps = sum(len(arr) for arr in diffusion_types)
        else:
            # Single array - wrap in list
            diffusion_types = [np.asarray(diffusion_types, dtype=int)]
            num_tracks = 1
            total_steps = len(diffusion_types[0])
        
        # Handle probabilities similarly
        if probabilities is not None and isinstance(probabilities, list):
            probabilities = [np.asarray(p, dtype=float) for p in probabilities]
        elif probabilities is not None:
            probabilities = [np.asarray(probabilities, dtype=float)]
        else:
            # Create default probabilities (all 1.0) for each track
            probabilities = [np.ones(len(arr), dtype=float) for arr in diffusion_types]
        
        # Validate diffusion types are in valid range
        all_types = np.concatenate(diffusion_types)
        if np.any(all_types < 0) or np.any(all_types > 3):
            print(f"  ⚠ Warning: Found diffusion types outside expected range [0-3]")
            print(f"    Min: {all_types.min()}, Max: {all_types.max()}")
        
        print(f"  ✓ Loaded predictions for {num_tracks} tracks with {total_steps} total steps")
        print(f"  ✓ Diffusion type distribution (across all steps):")
        for dtype_idx in sorted(DIFFUSION_TYPES.keys()):
            count = np.sum(all_types == dtype_idx)
            if count > 0:
                dtype_name = DIFFUSION_TYPES[dtype_idx]
                print(f"    - {dtype_name:20}: {count:4d} ({100*count/total_steps:.1f}%)")
        
        return diffusion_types, probabilities, track_ids
        
    except Exception as e:
        print(f"  ✗ Error loading diffusion predictions: {e}")
        import traceback
        traceback.print_exc()
        return None, None, None


def compute_spatial_density(positions, radius=DENSITY_RADIUS):
    """
    Compute local density for each point using kernel density estimation.
    
    Parameters:
    -----------
    positions : np.ndarray
        (N, 3) array of positions
    radius : float
        Radius for density estimation
        
    Returns:
    --------
    np.ndarray : Density values for each point
    """
    # Use simple density: number of neighbors within radius
    tree = cKDTree(positions)
    densities = tree.query_ball_point(positions, radius, workers=-1)
    densities = np.array([len(neighbors) for neighbors in densities])
    
    return densities


def compute_kde_density(positions_2d, bandwidth=KDE_BANDWIDTH):
    """
    Compute kernel density estimation for 2D positions (XY only).
    
    Parameters:
    -----------
    positions_2d : np.ndarray
        (N, 2) array of 2D positions [x, y]
    bandwidth : float
        Bandwidth for KDE kernel
        
    Returns:
    --------
    function : KDE density function that takes positions and returns density values
    """
    if len(positions_2d) < 2:
        return None
    
    # Transpose for scipy.stats.gaussian_kde (features x samples)
    kde = gaussian_kde(positions_2d.T, bw_method=bandwidth)
    return kde


def identify_kde_hotspots(centroids_array, n_hotspots=N_KDE_HOTSPOTS, bandwidth=KDE_BANDWIDTH):
    """
    Identify spatial hotspots using kernel density estimation.
    
    Parameters:
    -----------
    centroids_array : np.ndarray
        (N, 3) array of centroid positions
    n_hotspots : int
        Number of hotspots to identify
    bandwidth : float
        KDE bandwidth parameter
        
    Returns:
    --------
    dict : Hotspot information with positions, densities, and nearby track indices
    """
    print(f"\nIdentifying {n_hotspots} spatial hotspots using KDE...")
    
    # Use 2D positions (XY only)
    positions_2d = centroids_array[:, :2]
    
    # Compute KDE
    kde = compute_kde_density(positions_2d, bandwidth=bandwidth)
    if kde is None:
        print("  ✗ Cannot compute KDE with fewer than 2 points")
        return {}
    
    # Compute density at each point
    densities_kde = kde(positions_2d.T)
    
    # Find hotspot locations by identifying peaks in the density landscape
    # Use local maxima detection
    hotspots = {}
    
    # Strategy: Use DBSCAN on high-density regions, then find centroid of each cluster
    high_density_threshold = np.percentile(densities_kde, 70)  # Top 30% density
    high_density_indices = np.where(densities_kde >= high_density_threshold)[0]
    
    if len(high_density_indices) < 2:
        print("  ✗ Insufficient high-density points for hotspot detection")
        return {}
    
    # Cluster high-density points
    high_density_positions = positions_2d[high_density_indices]
    clustering = DBSCAN(eps=2*bandwidth, min_samples=3).fit(high_density_positions)
    labels = clustering.labels_
    
    # Get hotspot centers (centroids of clusters)
    n_clusters = len(set(labels)) - (1 if -1 in labels else 0)
    n_hotspots_found = n_clusters # min(n_clusters, n_hotspots)
    
    # Sort clusters by size and density
    cluster_info = []
    for cluster_id in set(labels):
        if cluster_id == -1:
            continue
        
        mask = labels == cluster_id
        cluster_points = high_density_positions[mask]
        cluster_global_indices = high_density_indices[mask]
        
        center = cluster_points.mean(axis=0)
        mean_density = densities_kde[cluster_global_indices].mean()
        
        cluster_info.append({
            'id': cluster_id,
            'center': center,
            'n_points': len(cluster_points),
            'mean_density': mean_density,
            'global_indices': cluster_global_indices
        })
    
    # Sort by mean density and take top n_hotspots
    cluster_info = sorted(cluster_info, key=lambda x: x['mean_density'], reverse=True)
    cluster_info = cluster_info[:n_hotspots_found]
    
    for idx, cluster in enumerate(cluster_info):
        center = cluster['center']
        
        # Find all tracks within a certain distance of this hotspot center
        distances = np.linalg.norm(positions_2d - center, axis=1)
        nearby_threshold = 2 * bandwidth
        nearby_mask = distances < nearby_threshold
        nearby_indices = np.where(nearby_mask)[0]
        
        hotspots[f'hotspot_{idx}'] = {
            'center_xy': center,
            'kde_density': cluster['mean_density'],
            'n_core_points': cluster['n_points'],
            'n_nearby_tracks': len(nearby_indices),
            'nearby_track_indices': nearby_indices,
            'radius': nearby_threshold
        }
    
    print(f"  ✓ Identified {len(hotspots)} hotspots")
    for hotspot_name, hotspot_data in hotspots.items():
        print(f"    - {hotspot_name}: center=({hotspot_data['center_xy'][0]:.2f}, {hotspot_data['center_xy'][1]:.2f}), "
              f"density={hotspot_data['kde_density']:.3f}, n_tracks={hotspot_data['n_nearby_tracks']}")
    
    return hotspots


def identify_diffusion_hotspots(centroids_array, diffusion_types, diffusion_type_idx=0, bandwidth=KDE_BANDWIDTH):
    """
    Identify hotspots enriched for a specific diffusion type using KDE.
    
    Parameters:
    -----------
    centroids_array : np.ndarray
        (N, 3) array of centroid positions
    diffusion_types : np.ndarray
        Array of diffusion type integers (0=Normal, 1=Directed, 2=Confined, 3=Subdiffusive)
    diffusion_type_idx : int
        Specific diffusion type index to find hotspots for (0, 1, 2, or 3)
    bandwidth : float
        KDE bandwidth parameter
        
    Returns:
    --------
    dict : Hotspot information for the specified diffusion type
    """
    # Filter to only tracks of the specified type
    mask = diffusion_types == diffusion_type_idx
    if np.sum(mask) < 5:
        print(f"  ✗ Insufficient {DIFFUSION_TYPES[diffusion_type_idx]} tracks for hotspot analysis ({np.sum(mask)} found)")
        return {}
    
    filtered_positions = centroids_array[mask, :2]
    filtered_indices = np.where(mask)[0]
    
    # Compute KDE for this subset
    kde = compute_kde_density(filtered_positions, bandwidth=bandwidth)
    if kde is None:
        return {}
    
    densities_kde = kde(filtered_positions.T)
    
    # Identify hotspots within this subset
    hotspots = {}
    
    # High density threshold for this subset
    high_density_threshold = np.percentile(densities_kde, 60)
    high_density_local_indices = np.where(densities_kde >= high_density_threshold)[0]
    
    if len(high_density_local_indices) < 3:
        return {}
    
    # Cluster
    high_density_positions = filtered_positions[high_density_local_indices]
    clustering = DBSCAN(eps=2*bandwidth, min_samples=2).fit(high_density_positions)
    labels = clustering.labels_
    
    # Extract hotspots
    for cluster_id in set(labels):
        if cluster_id == -1:
            continue
        
        mask_cluster = labels == cluster_id
        cluster_points = high_density_positions[mask_cluster]
        
        center = cluster_points.mean(axis=0)
        
        # Find nearby tracks within full dataset
        distances = np.linalg.norm(centroids_array[:, :2] - center, axis=1)
        nearby_threshold = 2 * bandwidth
        nearby_mask = distances < nearby_threshold
        nearby_indices = np.where(nearby_mask)[0]
        
        # Count how many of nearby tracks are this diffusion type
        nearby_types = diffusion_types[nearby_indices]
        type_count = np.sum(nearby_types == diffusion_type_idx)
        type_fraction = type_count / len(nearby_indices) if len(nearby_indices) > 0 else 0
        
        dtype_name = DIFFUSION_TYPE_NAMES[diffusion_type_idx]
        hotspots[f'{dtype_name}_hotspot_{cluster_id}'] = {
            'center_xy': center,
            'n_core_points': len(cluster_points),
            'n_nearby_total': len(nearby_indices),
            'n_nearby_type': type_count,
            'type_fraction': type_fraction,
            'nearby_track_indices': nearby_indices,
            'radius': nearby_threshold
        }
    
    return hotspots


def create_spatial_grid(tracks_dict, resolution=GRID_RESOLUTION):
    """
    Create spatial grid and assign tracks to grid cells.
    
    Parameters:
    -----------
    tracks_dict : dict
        Dictionary with track positions
    resolution : int
        Number of grid cells per dimension
        
    Returns:
    --------
    dict : grid_cell -> list of track_ids
    """
    # Get bounding box
    all_positions = np.vstack([positions for positions in tracks_dict.values()])
    mins = all_positions.min(axis=0)
    maxs = all_positions.max(axis=0)
    
    # Create grid
    grid = {}
    
    for track_id, positions in tracks_dict.items():
        # Get centroid
        centroid = np.mean(positions, axis=0)
        
        # Normalize to [0, resolution)
        normalized = ((centroid - mins) / (maxs - mins + 1e-10)) * resolution
        cell_coords = tuple(np.clip(normalized.astype(int), 0, resolution - 1))
        
        if cell_coords not in grid:
            grid[cell_coords] = []
        grid[cell_coords].append(track_id)
    
    print(f"Created spatial grid: {resolution}³ with {len(grid)} occupied cells")
    
    return grid, mins, maxs


def cluster_tracks_spatially(centroids_array, n_clusters=N_SPATIAL_CLUSTERS):
    """
    Cluster tracks based on spatial location using K-means.
    
    Parameters:
    -----------
    centroids_array : np.ndarray
        (N, 3) array of centroid positions
    n_clusters : int
        Number of spatial clusters
        
    Returns:
    --------
    tuple : (cluster_labels, cluster_centers)
    """
    print(f"Clustering tracks spatially into {n_clusters} regions...")
    
    kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
    labels = kmeans.fit_predict(centroids_array)
    
    print(f"  ✓ Cluster sizes: {np.bincount(labels)}")
    
    return labels, kmeans.cluster_centers_


def analyze_feature_by_position(tracks_dict, fingerprints_df, feature_cols):
    """
    Analyze how fingerprint features relate to track positions.
    
    Parameters:
    -----------
    tracks_dict : dict
        Track positions
    fingerprints_df : pd.DataFrame
        Fingerprint features
    feature_cols : list
        Column names of features to analyze
        
    Returns:
    --------
    dict : Analysis results with correlations and spatial patterns
    """
    print("\nAnalyzing spatial patterns in fingerprint features...")
    
    results = {}
    
    # Ensure we have matching tracks
    track_ids = list(tracks_dict.keys())
    
    # Get centroids
    centroids = compute_track_centroids(tracks_dict)
    centroids_array = np.array([centroids[tid] for tid in track_ids])
    
    # For each dimension (x, y, z)
    for dim_idx, dim_name in enumerate(['x', 'y', 'z']):
        dim_positions = centroids_array[:, dim_idx]
        
        # Correlate each feature with position
        results[dim_name] = {}
        
        for feature in feature_cols:
            if feature not in fingerprints_df.columns:
                continue
            
            feature_values = fingerprints_df[feature].values[:len(track_ids)]
            
            # Remove NaN values
            valid_mask = np.isfinite(feature_values) & np.isfinite(dim_positions)
            if np.sum(valid_mask) < 3:
                continue
            
            valid_features = feature_values[valid_mask]
            valid_positions = dim_positions[valid_mask]
            
            # Compute correlation
            corr, p_value = stats.spearmanr(valid_positions, valid_features)
            
            results[dim_name][feature] = {
                'correlation': corr,
                'p_value': p_value,
                'significant': p_value < 0.05
            }
    
    return results


def analyze_feature_by_position_matched(centroids_array, fingerprints_df, feature_cols):
    """
    Analyze how fingerprint features relate to track positions using matched data.
    
    This version works with pre-matched centroids array and fingerprints dataframe,
    ensuring they are already aligned by index (sorted track IDs).
    
    Parameters:
    -----------
    centroids_array : np.ndarray
        (N, 3) array of centroid positions [x, y, z]
    fingerprints_df : pd.DataFrame
        Fingerprint features (matched to centroids_array by index)
    feature_cols : list
        Column names of features to analyze
        
    Returns:
    --------
    dict : Analysis results with correlations for each dimension
    """
    print("\nAnalyzing spatial patterns in fingerprint features...")
    
    results = {}
    n_tracks = len(centroids_array)
    
    # For each dimension (x, y only - no z since not measured)
    dimensions = ['x', 'y'] if centroids_array.shape[1] >= 2 else ['x']
    for dim_idx, dim_name in enumerate(dimensions):
        dim_positions = centroids_array[:, dim_idx]
        
        # Correlate each feature with position
        results[dim_name] = {}
        
        for feature in feature_cols:
            if feature not in fingerprints_df.columns:
                continue
            
            feature_values = fingerprints_df[feature].values[:n_tracks]
            
            # Remove NaN values
            valid_mask = np.isfinite(feature_values) & np.isfinite(dim_positions)
            if np.sum(valid_mask) < 3:
                continue
            
            valid_features = feature_values[valid_mask]
            valid_positions = dim_positions[valid_mask]
            
            # Compute correlation
            corr, p_value = stats.spearmanr(valid_positions, valid_features)
            
            results[dim_name][feature] = {
                'correlation': corr,
                'p_value': p_value,
                'significant': p_value < 0.05
            }
    
    return results


def identify_hotspots(centroids_array, fingerprints_df, feature_cols, n_hotspots=5):
    """
    Identify spatial hotspots with unusual feature signatures.
    
    Parameters:
    -----------
    centroids_array : np.ndarray
        (N, 3) array of centroid positions
    fingerprints_df : pd.DataFrame
        Fingerprint features
    feature_cols : list
        Features to consider
    n_hotspots : int
        Number of hotspots to identify
        
    Returns:
    --------
    dict : Hotspot analysis results
    """
    print(f"\nIdentifying {n_hotspots} spatial hotspots...")
    
    # Compute local density
    densities = compute_spatial_density(centroids_array, radius=DENSITY_RADIUS)
    
    # Find regions with high density
    high_density_indices = np.argsort(densities)[-n_hotspots*5:]  # Get top 5x candidates
    
    hotspots = {}
    
    for i, idx in enumerate(high_density_indices[:n_hotspots]):
        position = centroids_array[idx]
        density = densities[idx]
        
        # Find all tracks near this position
        nearby_mask = distance_matrix([position], centroids_array)[0] < DENSITY_RADIUS
        nearby_indices = np.where(nearby_mask)[0]
        
        # Compute mean features in this hotspot
        hotspot_features = {}
        for feature in feature_cols:
            if feature in fingerprints_df.columns:
                nearby_values = fingerprints_df[feature].iloc[nearby_indices].dropna()
                if len(nearby_values) > 0:
                    hotspot_features[feature] = {
                        'mean': nearby_values.mean(),
                        'std': nearby_values.std(),
                        'n_tracks': len(nearby_values)
                    }
        
        hotspots[f'hotspot_{i}'] = {
            'position': position,
            'density': density,
            'n_nearby_tracks': len(nearby_indices),
            'features': hotspot_features
        }
    
    return hotspots


def create_step_level_diffusion_analysis(tracks_dict, step_diffusion_types, output_dir):
    """
    Analyze diffusion types at the individual step level using KDE density.
    OPTIMIZED: Disabled detailed per-cell visualizations. Use global analysis instead.
    
    Parameters:
    -----------
    tracks_dict : dict
        Dictionary with track positions (track_id -> array of [x, y, z] positions)
    step_diffusion_types : list of np.ndarray
        Per-step diffusion type predictions by track (list indexed by track order)
        Each element is an array of diffusion types for that track's steps
    output_dir : str or Path
        Output directory for results
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    print("\nCreating step-level diffusion analysis with KDE density...")
    print("  ⚠ OPTIMIZED: Detailed per-cell visualizations DISABLED. Use global_analysis output.")
    
    # Collect all step positions and their diffusion types
    all_positions = []
    all_diffusion_types = []
    
    # If step_diffusion_types is list of arrays (track-by-track), use indexed approach
    if isinstance(step_diffusion_types, list):
        track_list = list(tracks_dict.items())
        
        for track_idx, (track_id, positions) in enumerate(track_list):
            # Skip tracks with too few points
            if len(positions) < 2:
                continue
            
            # Get diffusion types for this track
            if track_idx < len(step_diffusion_types):
                track_types = step_diffusion_types[track_idx]
                if len(track_types) != len(positions):
                    print(f"  ⚠ Track {track_idx}: step count mismatch ({len(positions)} positions vs {len(track_types)} predictions)")
                    # Match them up - use minimum length
                    min_len = min(len(positions), len(track_types))
                    positions = positions[:min_len]
                    track_types = track_types[:min_len]
                
                # Add all steps from this track
                for pos, dtype in zip(positions, track_types):
                    all_positions.append(pos)
                    all_diffusion_types.append(int(dtype))
    else:
        # Fallback: flat array - iterate through tracks
        print("  → Using flat diffusion array format")
        step_counter = 0
        for track_id, positions in tracks_dict.items():
            if len(positions) < 2:
                continue
            for pos in positions:
                if step_counter < len(step_diffusion_types):
                    all_positions.append(pos)
                    all_diffusion_types.append(int(step_diffusion_types[step_counter]))
                    step_counter += 1
    
    if len(all_positions) == 0:
        print("  ✗ No positions found")
        return
    
    all_positions = np.array(all_positions)
    diffusion_types_steps = np.array(all_diffusion_types, dtype=int)
    
    print(f"  ✓ Analyzing {len(all_positions)} individual steps")
    
    # OPTIMIZED: Skip detailed visualization for memory efficiency
    import gc
    gc.collect()  # Clean up memory
    return

def create_diffusion_type_kde_hotspots(positions_2d, diffusion_types_steps, output_dir):
    """
    Identify KDE hotspots for each individual diffusion type.
    
    Parameters:
    -----------
    positions_2d : np.ndarray
        (N, 2) array of 2D positions [x, y]
    diffusion_types_steps : np.ndarray
        Array of diffusion type integers for each step
    output_dir : str or Path
        Output directory
        
    Returns:
    --------
    dict : hotspots_by_type with structure {dtype: {'hotspots': [...], 'densities': [...]}}
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    print("\nIdentifying KDE hotspots for each diffusion type...")
    
    hotspots_by_type = {}
    all_hotspots = []
    
    # For each diffusion type, find its hotspots
    for dtype in sorted(DIFFUSION_TYPES.keys()):
        mask = diffusion_types_steps == dtype
        if np.sum(mask) < 5:
            print(f"  ⚠ Insufficient {DIFFUSION_TYPES[dtype]} steps for hotspot detection")
            continue
        
        type_positions = positions_2d[mask]
        
        # Compute KDE for this type only
        kde = compute_kde_density(type_positions, bandwidth=KDE_BANDWIDTH)
        if kde is None:
            continue
        
        densities_type = kde(type_positions.T)
        
        # Find high-density regions
        high_density_threshold = np.percentile(densities_type, 70)
        high_density_indices = np.where(densities_type >= high_density_threshold)[0]
        
        if len(high_density_indices) < 3:
            continue
        
        # Cluster high-density points
        high_density_positions = type_positions[high_density_indices]
        clustering = DBSCAN(eps=2*KDE_BANDWIDTH, min_samples=2).fit(high_density_positions)
        labels = clustering.labels_
        
        # Extract hotspots for this type
        type_hotspots = []
        for cluster_id in set(labels):
            if cluster_id == -1:
                continue
            
            mask_cluster = labels == cluster_id
            cluster_points = high_density_positions[mask_cluster]
            cluster_indices = high_density_indices[mask_cluster]
            
            center = cluster_points.mean(axis=0)
            mean_density = densities_type[cluster_indices].mean()
            
            type_hotspots.append({
                'center': center,
                'density': mean_density,
                'n_steps': len(cluster_points),
                'global_indices': cluster_indices
            })
        
        hotspots_by_type[dtype] = {
            'hotspots': type_hotspots,
            'densities': densities_type,
            'positions': type_positions
        }
        
        print(f"  ✓ {DIFFUSION_TYPES[dtype]:20}: {len(type_hotspots)} hotspots identified")
        all_hotspots.extend([(dtype, h['center'], h['density']) for h in type_hotspots])
    
    # Create visualization showing hotspots for each diffusion type
    if hotspots_by_type:
        x_min, y_min = positions_2d.min(axis=0)
        x_max, y_max = positions_2d.max(axis=0)
        x_range = np.linspace(x_min - 1, x_max + 1, 100)
        y_range = np.linspace(y_min - 1, y_max + 1, 100)
        X, Y = np.meshgrid(x_range, y_range)
        
        fig, axes = plt.subplots(2, 2, figsize=(14, 12))
        axes = axes.flatten()
        
        for ax_idx, (dtype, type_data) in enumerate(sorted(hotspots_by_type.items())):
            ax = axes[ax_idx]
            
            type_positions = type_data['positions']
            densities_type = type_data['densities']
            type_hotspots = type_data['hotspots']
            
            # Compute KDE for background
            kde = compute_kde_density(type_positions, bandwidth=KDE_BANDWIDTH)
            positions_grid = np.vstack([X.ravel(), Y.ravel()])
            Z = kde(positions_grid).reshape(X.shape)
            
            # Plot density contours
            contours = ax.contourf(X, Y, Z, levels=10, cmap='viridis', alpha=0.6)
            ax.contour(X, Y, Z, levels=10, colors='black', alpha=0.1, linewidths=0.5)
            
            # Plot steps
            ax.scatter(type_positions[:, 0], type_positions[:, 1], 
                      c='white', s=5, alpha=0.3, edgecolors='none')
            
            # Plot hotspots as stars
            if type_hotspots:
                hotspot_centers = np.array([h['center'] for h in type_hotspots])
                hotspot_densities = np.array([h['density'] for h in type_hotspots])
                scatter = ax.scatter(hotspot_centers[:, 0], hotspot_centers[:, 1],
                                   c=hotspot_densities, s=500, marker='*',
                                   edgecolors='red', linewidth=2, cmap='hot',
                                   vmin=hotspot_densities.min(), vmax=hotspot_densities.max(),
                                   zorder=5)
                cbar = plt.colorbar(scatter, ax=ax)
                cbar.set_label('Density')
            
            ax.set_xlabel('X (µm)', fontweight='bold')
            ax.set_ylabel('Y (µm)', fontweight='bold')
            ax.set_title(f'{DIFFUSION_TYPES[dtype]} (dtype={dtype}) - {len(type_hotspots)} hotspots')
            ax.set_xlim(x_range.min(), x_range.max())
            ax.set_ylim(y_range.min(), y_range.max())
        
        plt.tight_layout()
        plt.savefig(output_dir / 'diffusion_type_kde_hotspots.png', dpi=100, bbox_inches='tight', format='png')
        plt.close()
        
        print(f"  ✓ Saved: diffusion_type_kde_hotspots.png")
    
    return hotspots_by_type, all_hotspots


def analyze_hotspots_vs_convex_hull(positions_2d, hotspots_data, output_dir):
    """
    Analyze how far hotspots are found inside the convex hull of the cell.
    
    Parameters:
    -----------
    positions_2d : np.ndarray
        (N, 2) array of all step positions
    hotspots_data : dict or list
        Hotspot information
    output_dir : str or Path
        Output directory
        
    Returns:
    --------
    dict : Analysis results with distances and depths
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    print("\nAnalyzing hotspot positions relative to convex hull...")
    
    try:
        from scipy.spatial import ConvexHull
    except ImportError:
        print("  ⚠ ConvexHull not available, skipping analysis")
        return {}
    
    # Compute convex hull of all positions
    if len(positions_2d) < 3:
        print("  ⚠ Insufficient positions for convex hull")
        return {}
    
    hull = ConvexHull(positions_2d)
    hull_vertices = positions_2d[hull.vertices]
    
    # Compute analysis results
    results = {
        'hull_area': hull.volume,  # In 2D, volume is area
        'hull_vertices': hull_vertices,
        'hotspot_penetration': {}
    }
    
    # Extract all hotspots (handle both dict and list formats)
    if isinstance(hotspots_data, dict):
        all_hotspots = []
        for dtype, data in hotspots_data.items():
            if 'hotspots' in data:
                for h in data['hotspots']:
                    all_hotspots.append({'center': h['center'], 'dtype': dtype, 'density': h['density']})
    else:
        all_hotspots = hotspots_data
    
    if len(all_hotspots) == 0:
        print("  ⚠ No hotspots to analyze")
        return results
    
    # For each hotspot, compute:
    # 1. Distance to nearest hull vertex
    # 2. Distance to nearest hull edge (this is the distance to boundary)
    # 3. Depth into cell (normalized distance to edge as fraction of average cell extent)
    
    # Calculate a reference depth (average distance from center of hull to boundary)
    hull_center = hull_vertices.mean(axis=0)
    # Reference depth: average distance from hull center to hull edges
    reference_depths = []
    for i in range(len(hull.vertices)):
        v1 = positions_2d[hull.vertices[i]]
        v2 = positions_2d[hull.vertices[(i + 1) % len(hull.vertices)]]
        t = max(0, min(1, np.dot(hull_center - v1, v2 - v1) / (np.dot(v2 - v1, v2 - v1) + 1e-10)))
        closest_point = v1 + t * (v2 - v1)
        ref_dist = np.linalg.norm(hull_center - closest_point)
        reference_depths.append(ref_dist)
    
    max_depth_reference = np.mean(reference_depths) if reference_depths else 1.0
    
    for idx, hotspot in enumerate(all_hotspots):
        center = hotspot['center']
        
        # Distance to nearest hull vertex
        dist_to_vertices = np.linalg.norm(hull_vertices - center, axis=1)
        min_dist_vertex = dist_to_vertices.min()
        
        # Distance to hull edges (simplified: distance to line segments)
        min_dist_edge = np.inf
        for i in range(len(hull.vertices)):
            v1 = positions_2d[hull.vertices[i]]
            v2 = positions_2d[hull.vertices[(i + 1) % len(hull.vertices)]]
            
            # Distance from point to line segment
            edge_vec = v2 - v1
            edge_len_sq = np.dot(edge_vec, edge_vec)
            if edge_len_sq < 1e-10:
                dist = np.linalg.norm(center - v1)
            else:
                t = max(0, min(1, np.dot(center - v1, edge_vec) / edge_len_sq))
                closest_point = v1 + t * edge_vec
                dist = np.linalg.norm(center - closest_point)
            min_dist_edge = min(min_dist_edge, dist)
        
        # Depth: normalized distance to edge
        # 0 = at boundary (min_dist_edge = 0), 1 = at approximate center
        depth = min(1.0, min_dist_edge / max_depth_reference) if max_depth_reference > 0 else 0
        
        results['hotspot_penetration'][f'hotspot_{idx}'] = {
            'dtype': hotspot.get('dtype', 'unknown'),
            'dtype_name': DIFFUSION_TYPES.get(hotspot.get('dtype', -1), 'Unknown'),
            'density': hotspot.get('density', 0),
            'dist_to_vertex': min_dist_vertex,
            'dist_to_edge': min_dist_edge,
            'depth': depth
        }
    
    print(f"  ✓ Analyzed {len(all_hotspots)} hotspots")
    print(f"    Hull area: {results['hull_area']:.2f} µm²")
    depths = [h['depth'] for h in results['hotspot_penetration'].values()]
    print(f"    Mean depth: {np.mean(depths):.3f}")
    print(f"    Depth range: {np.min(depths):.3f} - {np.max(depths):.3f}")
    
    # Create visualization
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    
    # Panel 1: Convex hull with hotspots
    ax = axes[0]
    
    # Plot convex hull
    hull_points = np.vstack([hull_vertices, hull_vertices[0]])
    ax.plot(hull_points[:, 0], hull_points[:, 1], 'b-', linewidth=2, label='Convex Hull')
    ax.fill(hull_vertices[:, 0], hull_vertices[:, 1], alpha=0.1, color='blue')
    
    # Plot all positions
    ax.scatter(positions_2d[:, 0], positions_2d[:, 1], c='gray', s=5, alpha=0.3, label='Steps')
    
    # Plot hotspots colored by depth, sized by density
    if all_hotspots:
        hotspot_centers = np.array([h['center'] for h in all_hotspots])
        hotspot_depths = np.array([results['hotspot_penetration'][f'hotspot_{i}']['depth'] 
                                  for i in range(len(all_hotspots))])
        hotspot_densities = np.array([results['hotspot_penetration'][f'hotspot_{i}']['density'] 
                                     for i in range(len(all_hotspots))])
        
        # Normalize sizes
        sizes = 100 + 400 * (hotspot_densities - hotspot_densities.min()) / (hotspot_densities.max() - hotspot_densities.min() + 1e-10)
        
        scatter = ax.scatter(hotspot_centers[:, 0], hotspot_centers[:, 1],
                           c=hotspot_depths, s=sizes, marker='*',
                           edgecolors='red', linewidth=2, cmap='RdYlGn_r',
                           vmin=0, vmax=1, zorder=5, label='Hotspots')
        cbar = plt.colorbar(scatter, ax=ax)
        cbar.set_label('Depth (0=boundary, 1=center)')
    
    ax.set_xlabel('X (µm)', fontweight='bold')
    ax.set_ylabel('Y (µm)', fontweight='bold')
    ax.set_title('Hotspot Penetration into Convex Hull')
    ax.legend()
    ax.axis('equal')
    
    # Panel 2: Statistics
    ax = axes[1]
    ax.axis('off')
    
    stats_text = "HOTSPOT-CONVEX HULL ANALYSIS\n" + "="*50 + "\n\n"
    stats_text += f"Hull area: {results['hull_area']:.2f} µm²\n"
    stats_text += f"Total hotspots: {len(all_hotspots)}\n\n"
    
    depths = [results['hotspot_penetration'][f'hotspot_{i}']['depth'] for i in range(len(all_hotspots))]
    if depths:
        stats_text += "Depth Statistics (0=boundary, 1=center):\n"
        stats_text += f"  Mean: {np.mean(depths):.3f}\n"
        stats_text += f"  Median: {np.median(depths):.3f}\n"
        stats_text += f"  Min: {np.min(depths):.3f}\n"
        stats_text += f"  Max: {np.max(depths):.3f}\n\n"
    
    distances = [results['hotspot_penetration'][f'hotspot_{i}']['dist_to_edge'] 
                for i in range(len(all_hotspots))]
    if distances:
        stats_text += "Distance to Hull Edge:\n"
        stats_text += f"  Mean: {np.mean(distances):.3f} µm\n"
        stats_text += f"  Median: {np.median(distances):.3f} µm\n"
        stats_text += f"  Min: {np.min(distances):.3f} µm\n"
        stats_text += f"  Max: {np.max(distances):.3f} µm\n\n"
    
    # Group by diffusion type
    stats_text += "By Diffusion Type:\n"
    stats_text += "-"*50 + "\n"
    for dtype_idx in sorted(DIFFUSION_TYPES.keys()):
        dtype_hotspots = [i for i in range(len(all_hotspots)) 
                         if results['hotspot_penetration'][f'hotspot_{i}'].get('dtype') == dtype_idx]
        if dtype_hotspots:
            dtype_depths = [results['hotspot_penetration'][f'hotspot_{i}']['depth'] for i in dtype_hotspots]
            dtype_densities = [results['hotspot_penetration'][f'hotspot_{i}']['density'] for i in dtype_hotspots]
            
            stats_text += f"  {DIFFUSION_TYPES[dtype_idx]:15} ({len(dtype_hotspots):2d}):\n"
            stats_text += f"    Depth: {np.mean(dtype_depths):.3f} ± {np.std(dtype_depths):.3f}\n"
            stats_text += f"    Density: {np.mean(dtype_densities):.4f}\n"
    
    ax.text(0.1, 0.95, stats_text, transform=ax.transAxes, fontsize=FONT_SIZES['tick'],
           verticalalignment='top', family='monospace',
           bbox=dict(boxstyle='round', facecolor='lightyellow', alpha=0.8))
    
    plt.tight_layout()
    plt.savefig(output_dir / 'hotspot_convex_hull_analysis.png', dpi=100, bbox_inches='tight', format='png')
    plt.close()
    
    print(f"  ✓ Saved: hotspot_convex_hull_analysis.png")
    
    return results


def create_hotspot_summary_statistics(all_cells_hotspots_data, output_dir, include_diffusion_analysis=False):
    """
    Create summary statistics of hotspots across all cells.
    OPTIMIZED: Disabled per-diffusion-type analysis by default. Only enable if needed.
    
    Parameters:
    -----------
    all_cells_hotspots_data : dict
        {cell_id: {'n_hotspots': int, 'densities': array, 'depths': array, 'patient': str}}
    output_dir : str or Path
        Output directory
    include_diffusion_analysis : bool
        Whether to include per-diffusion-type analysis (slower). Default=False for speed.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    print("\nCreating hotspot summary statistics across all cells...")
    print(f"  Per-diffusion analysis: {'enabled' if include_diffusion_analysis else 'DISABLED (use include_diffusion_analysis=True to enable)'}")
    
    if len(all_cells_hotspots_data) == 0:
        print("  ⚠ No hotspot data to summarize")
        return
    
    # Aggregate data
    cells_list = list(all_cells_hotspots_data.keys())
    n_hotspots_list = [all_cells_hotspots_data[cell].get('n_hotspots', 0) for cell in cells_list]
    
    # Collect all densities, depths, and diffusion types
    all_densities = []
    all_depths = []
    all_dtypes = []
    patient_ids = []
    
    # OPTIMIZED: Skip per-diffusion-type metrics (too memory intensive)
    for cell_id, cell_data in all_cells_hotspots_data.items():
        n_hotspots = cell_data.get('n_hotspots', 0)
        if 'densities' in cell_data and cell_data['densities'] is not None:
            all_densities.extend(cell_data['densities'])
        if 'depths' in cell_data and cell_data['depths'] is not None:
            all_depths.extend(cell_data['depths'])
        if 'dtypes' in cell_data and cell_data['dtypes'] is not None:
            all_dtypes.extend(cell_data['dtypes'])
        if 'patient' in cell_data and n_hotspots > 0:
            patient_ids.extend([cell_data['patient']] * n_hotspots)
    
    # Create simplified figure (2x3 grid instead of complex analysis)
    fig = plt.figure(figsize=(14, 8))
    gs = fig.add_gridspec(2, 3, hspace=0.3, wspace=0.3)
    
    # Panel 1: Histogram of hotspot counts per cell
    ax1 = fig.add_subplot(gs[0, 0])
    ax1.hist(n_hotspots_list, bins=max(3, len(set(n_hotspots_list))), 
            color='steelblue', edgecolor='black', alpha=0.7)
    ax1.set_xlabel('Number of Hotspots per Cell', fontweight='bold')
    ax1.set_ylabel('Cell Count', fontweight='bold')
    ax1.set_title('Distribution of Hotspot Counts')
    ax1.grid(True, alpha=0.3)
    
    # Panel 2: Histogram of hotspot densities
    ax2 = fig.add_subplot(gs[0, 1])
    if all_densities:
        ax2.hist(all_densities, bins=30, color='coral', edgecolor='black', alpha=0.7)
        ax2.set_xlabel('Hotspot Density (KDE)', fontweight='bold')
        ax2.set_ylabel('Count', fontweight='bold')
        ax2.set_title('Distribution of Hotspot Densities')
        ax2.grid(True, alpha=0.3)
    
    # Panel 3: Histogram of hotspot depths
    ax3 = fig.add_subplot(gs[0, 2])
    if all_depths:
        ax3.hist(all_depths, bins=30, color='lightgreen', edgecolor='black', alpha=0.7)
        ax3.set_xlabel('Depth (0=boundary, 1=center)', fontweight='bold')
        ax3.set_ylabel('Count', fontweight='bold')
        ax3.set_title('Distribution of Hotspot Penetration Depths')
        ax3.grid(True, alpha=0.3)
    
    # Panel 4: Hotspot count vs mean density per cell
    ax4 = fig.add_subplot(gs[1, 0])
    cell_mean_densities = []
    for cell_id, cell_data in all_cells_hotspots_data.items():
        if 'densities' in cell_data and len(cell_data['densities']) > 0:
            cell_mean_densities.append(np.mean(cell_data['densities']))
        else:
            cell_mean_densities.append(0)
    
    # Calculate correlation: hotspot count vs mean density
    if len(n_hotspots_list) > 2 and len(cell_mean_densities) > 2:
        from scipy.stats import pearsonr
        corr_count_density, pval_count_density = pearsonr(n_hotspots_list, cell_mean_densities)
    else:
        corr_count_density, pval_count_density = 0, 1
    
    scatter = ax4.scatter(n_hotspots_list, cell_mean_densities, s=100, alpha=0.6, 
                         edgecolors='black', linewidth=1, c='coral')
    
    # Add trend line if correlation is significant
    if pval_count_density < 0.05:
        z = np.polyfit(n_hotspots_list, cell_mean_densities, 1)
        p = np.poly1d(z)
        ax4.plot(sorted(n_hotspots_list), p(sorted(n_hotspots_list)), "r--", alpha=0.8, linewidth=2, label=f'r={corr_count_density:.2f}**')
        ax4.legend()
    
    ax4.set_xlabel('Number of Hotspots', fontweight='bold')
    ax4.set_ylabel('Mean Hotspot Density', fontweight='bold')
    ax4.set_title(f'Hotspot Count vs Mean Density (r={corr_count_density:.2f}, p={pval_count_density:.3f})')
    ax4.grid(True, alpha=0.3)
    
    # Panel 5: Hotspot count vs mean depth per cell
    ax5 = fig.add_subplot(gs[1, 1])
    cell_mean_depths = []
    for cell_id, cell_data in all_cells_hotspots_data.items():
        if 'depths' in cell_data and len(cell_data['depths']) > 0:
            cell_mean_depths.append(np.mean(cell_data['depths']))
        else:
            cell_mean_depths.append(0)
    
    # Calculate correlation: hotspot count vs mean depth
    if len(n_hotspots_list) > 2 and len(cell_mean_depths) > 2:
        from scipy.stats import pearsonr
        corr_count_depth, pval_count_depth = pearsonr(n_hotspots_list, cell_mean_depths)
    else:
        corr_count_depth, pval_count_depth = 0, 1
    
    scatter = ax5.scatter(n_hotspots_list, cell_mean_depths, s=100, alpha=0.6, 
                         edgecolors='black', linewidth=1, c='lightgreen')
    
    # Add trend line if correlation is significant
    if pval_count_depth < 0.05:
        z = np.polyfit(n_hotspots_list, cell_mean_depths, 1)
        p = np.poly1d(z)
        ax5.plot(sorted(n_hotspots_list), p(sorted(n_hotspots_list)), "r--", alpha=0.8, linewidth=2, label=f'r={corr_count_depth:.2f}**')
        ax5.legend()
    
    ax5.set_xlabel('Number of Hotspots', fontweight='bold')
    ax5.set_ylabel('Mean Hotspot Depth', fontweight='bold')
    ax5.set_title(f'Hotspot Count vs Mean Depth (r={corr_count_depth:.2f}, p={pval_count_depth:.3f})')
    ax5.grid(True, alpha=0.3)
    
    # Panel 6: Mean density vs mean depth per cell
    ax6_scatter = fig.add_subplot(gs[1, 2])
    
    # Calculate correlation: mean density vs mean depth
    if len(cell_mean_densities) > 2 and len(cell_mean_depths) > 2:
        from scipy.stats import pearsonr
        corr_density_depth, pval_density_depth = pearsonr(cell_mean_densities, cell_mean_depths)
    else:
        corr_density_depth, pval_density_depth = 0, 1
    
    scatter = ax6_scatter.scatter(cell_mean_densities, cell_mean_depths, s=100, alpha=0.6, 
                                 edgecolors='black', linewidth=1, c='mediumpurple')
    
    # Add trend line if correlation is significant
    if pval_density_depth < 0.05:
        z = np.polyfit(cell_mean_densities, cell_mean_depths, 1)
        p = np.poly1d(z)
        ax6_scatter.plot(sorted(cell_mean_densities), p(sorted(cell_mean_densities)), "r--", alpha=0.8, linewidth=2, label=f'r={corr_density_depth:.2f}**')
        ax6_scatter.legend()
    
    ax6_scatter.set_xlabel('Mean Hotspot Density', fontweight='bold')
    ax6_scatter.set_ylabel('Mean Hotspot Depth', fontweight='bold')
    ax6_scatter.set_title(f'Density vs Depth (r={corr_density_depth:.2f}, p={pval_density_depth:.3f})')
    ax6_scatter.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(output_dir / 'hotspot_summary_statistics.png', dpi=100, bbox_inches='tight', format='png')
    plt.close('all')
    import gc; gc.collect()
    
    print(f"  ✓ Saved: hotspot_summary_statistics.png")
    
    # Panel with summary statistics and correlations
    fig2, ax_stats = plt.subplots(figsize=(12, 10))
    ax_stats.axis('off')
    
    summary_text = "HOTSPOT SUMMARY STATISTICS & CORRELATIONS\n" + "="*60 + "\n\n"
    summary_text += f"Total cells analyzed: {len(cells_list)}\n"
    summary_text += f"Total hotspots: {sum(n_hotspots_list)}\n\n"
    
    summary_text += "METRICS PER CELL:\n"
    summary_text += "-"*60 + "\n"
    summary_text += "Hotspots per Cell:\n"
    summary_text += f"  Mean: {np.mean(n_hotspots_list):.2f}\n"
    summary_text += f"  Median: {np.median(n_hotspots_list):.0f}\n"
    summary_text += f"  Min: {np.min(n_hotspots_list)}\n"
    summary_text += f"  Max: {np.max(n_hotspots_list)}\n"
    summary_text += f"  Std: {np.std(n_hotspots_list):.2f}\n\n"
    
    if all_densities:
        summary_text += "Mean Densities per Cell:\n"
        summary_text += f"  Mean: {np.mean(cell_mean_densities):.4f}\n"
        summary_text += f"  Median: {np.median(cell_mean_densities):.4f}\n"
        summary_text += f"  Std: {np.std(cell_mean_densities):.4f}\n\n"
    
    if all_depths:
        summary_text += "Mean Depths per Cell:\n"
        summary_text += f"  Mean: {np.mean(cell_mean_depths):.3f}\n"
        summary_text += f"  Median: {np.median(cell_mean_depths):.3f}\n"
        summary_text += f"  Std: {np.std(cell_mean_depths):.3f}\n\n"
    
    summary_text += "CORRELATION ANALYSIS:\n"
    summary_text += "-"*60 + "\n"
    summary_text += f"1. Hotspot Count vs Mean Density:\n"
    summary_text += f"   r = {corr_count_density:7.3f}, p-value = {pval_count_density:.4f}\n"
    if pval_count_density < 0.05:
        summary_text += f"   *** SIGNIFICANT CORRELATION ***\n"
    summary_text += f"\n"
    
    summary_text += f"2. Hotspot Count vs Mean Depth:\n"
    summary_text += f"   r = {corr_count_depth:7.3f}, p-value = {pval_count_depth:.4f}\n"
    if pval_count_depth < 0.05:
        summary_text += f"   *** SIGNIFICANT CORRELATION ***\n"
    summary_text += f"\n"
    
    summary_text += f"3. Mean Density vs Mean Depth:\n"
    summary_text += f"   r = {corr_density_depth:7.3f}, p-value = {pval_density_depth:.4f}\n"
    if pval_density_depth < 0.05:
        summary_text += f"   *** SIGNIFICANT CORRELATION ***\n"
    summary_text += f"\n"
    
    summary_text += "INTERPRETATION:\n"
    summary_text += "-"*60 + "\n"
    if pval_count_density < 0.05:
        if corr_count_density > 0:
            summary_text += "• More hotspots → Higher density hotspots\n"
        else:
            summary_text += "• More hotspots → Lower density hotspots\n"
    else:
        summary_text += "• No significant relationship between hotspot count & density\n"
    
    if pval_count_depth < 0.05:
        if corr_count_depth > 0:
            summary_text += "• More hotspots → Deeper penetration into cell\n"
        else:
            summary_text += "• More hotspots → Closer to boundary\n"
    else:
        summary_text += "• No significant relationship between hotspot count & depth\n"
    
    if pval_density_depth < 0.05:
        if corr_density_depth > 0:
            summary_text += "• Higher density → Deeper in cell\n"
        else:
            summary_text += "• Higher density → Closer to boundary\n"
    else:
        summary_text += "• No significant relationship between density & depth\n"
    
    ax_stats.text(0.05, 0.95, summary_text, transform=ax_stats.transAxes, fontsize=FONT_SIZES['tick'],
                 verticalalignment='top', family='monospace',
                 bbox=dict(boxstyle='round', facecolor='lightyellow', alpha=0.8))
    
    plt.tight_layout()
    plt.savefig(output_dir / 'correlation_statistics.png', dpi=100, bbox_inches='tight', format='png')
    plt.close()
    
    print(f"  ✓ Saved: correlation_statistics.png")
    
    # ====================================================================
    # DIFFUSION TYPE ANALYSIS (OPTIONAL - DISABLED BY DEFAULT)
    # ====================================================================
    if not include_diffusion_analysis:
        print(f"  ⊘ Skipping per-diffusion-type analysis (disabled for speed)")
        print(f"    To enable: call with include_diffusion_analysis=True")
        import gc; gc.collect()
        return


def create_kde_hotspot_visualization(centroids_array, diffusion_types, kde_hotspots, 
                                     diffusion_hotspots_dict, fingerprints_df, output_dir):
    """
    Create comprehensive visualizations of KDE hotspots and diffusion type distributions.
    
    Parameters:
    -----------
    centroids_array : np.ndarray
        (N, 3) array of centroid positions
    diffusion_types : np.ndarray
        Array of diffusion type strings
    kde_hotspots : dict
        Global KDE hotspots
    diffusion_hotspots_dict : dict
        Hotspots per diffusion type {dtype: {hotspot_info}}
    fingerprints_df : pd.DataFrame
        Fingerprint features
    output_dir : str or Path
        Output directory
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    print("\nCreating KDE hotspot visualizations...")
    
    positions_2d = centroids_array[:, :2]
    
    # 1. KDE density landscape with hotspots overlaid
    fig, axes = plt.subplots(2, 2, figsize=(16, 14))
    
    # Panel 1: KDE density contours with all tracks
    ax = axes[0, 0]
    
    # Create KDE
    kde = compute_kde_density(positions_2d, bandwidth=KDE_BANDWIDTH)
    if kde is not None:
        # Create grid for contour plot
        x_min, y_min = positions_2d.min(axis=0)
        x_max, y_max = positions_2d.max(axis=0)
        
        x_range = np.linspace(x_min - 1, x_max + 1, 100)
        y_range = np.linspace(y_min - 1, y_max + 1, 100)
        X, Y = np.meshgrid(x_range, y_range)
        positions_grid = np.vstack([X.ravel(), Y.ravel()])
        Z = kde(positions_grid).reshape(X.shape)
        
        # Plot contours
        contours = ax.contourf(X, Y, Z, levels=KDE_CONTOUR_LEVELS, cmap='viridis', alpha=0.7)
        contour_lines = ax.contour(X, Y, Z, levels=KDE_CONTOUR_LEVELS, colors='black', alpha=0.3, linewidths=0.5)
        
        # Plot hotspot centers
        if kde_hotspots:
            hotspot_centers = np.array([hs['center_xy'] for hs in kde_hotspots.values()])
            hotspot_densities = np.array([hs['kde_density'] for hs in kde_hotspots.values()])
            scatter = ax.scatter(hotspot_centers[:, 0], hotspot_centers[:, 1], 
                               c=hotspot_densities, s=500, marker='*', 
                               edgecolors='red', linewidth=2, cmap='cool', 
                               label='KDE Hotspots', zorder=5)
            plt.colorbar(scatter, ax=ax, label='KDE Density')
        
        ax.scatter(positions_2d[:, 0], positions_2d[:, 1], c='white', s=20, alpha=0.3, edgecolors='black', linewidth=0.3)
        ax.set_xlabel('X (µm)', fontweight='bold')
        ax.set_ylabel('Y (µm)', fontweight='bold')
        ax.set_title('KDE Density Landscape with Hotspots')
        ax.legend()
    
    # Panel 2: Tracks colored by diffusion type
    ax = axes[0, 1]
    for dtype, color in DIFFUSION_TYPE_COLORS.items():
        mask = diffusion_types == dtype
        if np.sum(mask) > 0:
            ax.scatter(positions_2d[mask, 0], positions_2d[mask, 1], 
                      c=color, s=30, alpha=0.6, edgecolors='black', linewidth=0.3,
                      label=f"{DIFFUSION_TYPES[dtype]} ({np.sum(mask)})")
    
    # Overlay hotspot centers
    if kde_hotspots:
        hotspot_centers = np.array([hs['center_xy'] for hs in kde_hotspots.values()])
        ax.scatter(hotspot_centers[:, 0], hotspot_centers[:, 1], 
                  c='cyan', s=500, marker='*', edgecolors='black', linewidth=2, 
                  label='KDE Hotspots', zorder=5)
    
    ax.set_xlabel('X (µm)', fontweight='bold')
    ax.set_ylabel('Y (µm)', fontweight='bold')
    ax.set_title('Tracks Colored by Diffusion Type')
    ax.legend(fontsize=FONT_SIZES['annotation'], loc='best')
    
    # Panel 3: Diffusion type hotspots
    ax = axes[1, 0]


def create_diffusion_type_analysis_plots(centroids_array, diffusion_types, fingerprints_df, 
                                        feature_cols, output_dir):
    """
    Create analysis plots showing relationship between position, diffusion type, and features.
    
    Parameters:
    -----------
    centroids_array : np.ndarray
        (N, 3) array of centroid positions
    diffusion_types : np.ndarray
        Array of diffusion type strings
    fingerprints_df : pd.DataFrame
        Fingerprint features
    feature_cols : list
        Features to analyze
    output_dir : str or Path
        Output directory
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    print("\nCreating diffusion type analysis plots...")
    
    positions_2d = centroids_array[:, :2]
    
    # 1. Feature distributions by diffusion type
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    axes = axes.flatten()
    
    feature_cols_plot = feature_cols[:6]
    
    for ax_idx, feature in enumerate(feature_cols_plot):
        if feature not in fingerprints_df.columns:
            continue
        
        for dtype_idx in sorted(DIFFUSION_TYPES.keys()):
            mask = diffusion_types == dtype_idx
            if np.sum(mask) == 0:
                continue
            
            feature_values = fingerprints_df[feature].values
            valid_mask = np.isfinite(feature_values) & mask
            
            if np.sum(valid_mask) == 0:
                continue
            
            dtype_name = DIFFUSION_TYPES[dtype_idx]
            axes[ax_idx].hist(feature_values[valid_mask], bins=30, alpha=0.5, 
                            label=dtype_name, color=DIFFUSION_TYPE_COLORS[dtype_idx], edgecolor='black')
        
        axes[ax_idx].set_xlabel(feature, fontweight='bold')
        axes[ax_idx].set_ylabel('Count', fontweight='bold')
        axes[ax_idx].set_title(f'{feature} by Diffusion Type')
        axes[ax_idx].legend(fontsize=FONT_SIZES['annotation'])
        axes[ax_idx].grid(True, alpha=0.3)
    
    # Hide unused
    for ax_idx in range(len(feature_cols_plot), len(axes)):
        axes[ax_idx].set_visible(False)
    
    plt.tight_layout()
    plt.savefig(output_dir / 'feature_distributions_by_diffusion_type.png', dpi=100, bbox_inches='tight', format='png')
    plt.close()
    
    print(f"  ✓ Saved: feature_distributions_by_diffusion_type.png")
    
    # 2. Spatial patterns: Feature vs Position colored by diffusion type
    fig, axes = plt.subplots(2, 2, figsize=(14, 12))
    
    feature_pairs = [('D', 'Alpha'), ('avgSL', 'avgMSD'), ('Efficiency', 'Trappedness'), ('MSDratio', 'Gaussianity')]
    
    for idx, (feat1, feat2) in enumerate(feature_pairs):
        ax = axes.flatten()[idx]
        
        if feat1 not in fingerprints_df.columns or feat2 not in fingerprints_df.columns:
            ax.set_visible(False)
            continue
        
        for dtype_idx in sorted(DIFFUSION_TYPES.keys()):
            mask = diffusion_types == dtype_idx
            if np.sum(mask) == 0:
                continue
            
            feat1_vals = fingerprints_df[feat1].values
            feat2_vals = fingerprints_df[feat2].values
            
            valid_mask = np.isfinite(feat1_vals) & np.isfinite(feat2_vals) & mask
            
            if np.sum(valid_mask) == 0:
                continue
            
            dtype_name = DIFFUSION_TYPES[dtype_idx]
            ax.scatter(feat1_vals[valid_mask], feat2_vals[valid_mask], 
                      c=DIFFUSION_TYPE_COLORS[dtype_idx], alpha=0.5, s=30, 
                      label=dtype_name, edgecolors='black', linewidth=0.3)
        
        ax.set_xlabel(feat1, fontweight='bold')
        ax.set_ylabel(feat2, fontweight='bold')
        ax.set_title(f'{feat1} vs {feat2}')
        ax.legend(fontsize=FONT_SIZES['annotation'])
        ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(output_dir / 'feature_correlations_by_diffusion_type.png', dpi=100, bbox_inches='tight', format='png')
    plt.close()
    
    print(f"  ✓ Saved: feature_correlations_by_diffusion_type.png")
    
    # 3. X-Y position colored by feature, separated by diffusion type
    fig, axes = plt.subplots(2, 2, figsize=(14, 12))
    
    feature_to_plot = ['D', 'Alpha', 'Efficiency', 'avgSL']
    
    for idx, feature in enumerate(feature_to_plot):
        ax = axes.flatten()[idx]
        
        if feature not in fingerprints_df.columns:
            ax.set_visible(False)
            continue
        
        feature_values = fingerprints_df[feature].values
        valid_mask = np.isfinite(feature_values)
        
        scatter = ax.scatter(positions_2d[valid_mask, 0], positions_2d[valid_mask, 1], 
                            c=feature_values[valid_mask], cmap='viridis', s=50, alpha=0.6, 
                            edgecolors='black', linewidth=0.3)
        
        # Overlay diffusion type edges
        for dtype_idx in sorted(DIFFUSION_TYPES.keys()):
            mask = (diffusion_types == dtype_idx) & valid_mask
            if np.sum(mask) > 0:
                dtype_name = DIFFUSION_TYPES[dtype_idx]
                ax.scatter(positions_2d[mask, 0], positions_2d[mask, 1], 
                          s=50, edgecolors=DIFFUSION_TYPE_COLORS[dtype_idx], 
                          facecolors='none', linewidth=2, label=dtype_name)
        
        ax.set_xlabel('X (µm)', fontweight='bold')
        ax.set_ylabel('Y (µm)', fontweight='bold')
        ax.set_title(f'{feature} (edges colored by diffusion type)')
        cbar = plt.colorbar(scatter, ax=ax)
        cbar.set_label(feature)
        ax.legend(fontsize=FONT_SIZES['annotation'], loc='best')
    
    plt.tight_layout()
    plt.savefig(output_dir / 'spatial_features_by_diffusion_type.png', dpi=100, bbox_inches='tight', format='png')
    plt.close()
    
    print(f"  ✓ Saved: spatial_features_by_diffusion_type.png")


def create_spatial_heatmaps(tracks_dict, fingerprints_df, output_dir, feature_cols=None):
    """
    Create 2D heatmaps showing feature distribution in space.
    
    Parameters:
    -----------
    tracks_dict : dict
        Track positions
    fingerprints_df : pd.DataFrame
        Fingerprint features
    output_dir : str or Path
        Output directory
    feature_cols : list
        Features to plot
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    if feature_cols is None:
        feature_cols = [col for col in FP_NAMES if col in fingerprints_df.columns][:8]
    
    print(f"\nCreating spatial heatmaps for {len(feature_cols)} features...")
    
    # Get centroids
    centroids = compute_track_centroids(tracks_dict)
    track_ids = list(centroids.keys())
    centroids_array = np.array([centroids[tid] for tid in track_ids])
    
    # Create figure with subplots (xy, xz projections for each feature)
    for feature in feature_cols:
        if feature not in fingerprints_df.columns:
            continue
        
        feature_values = fingerprints_df[feature].values[:len(track_ids)]
        
        # Remove invalid values
        valid_mask = np.isfinite(feature_values)
        valid_values = feature_values[valid_mask]
        valid_positions = centroids_array[valid_mask]
        
        if len(valid_values) < 3:
            continue
        
        fig, axes = plt.subplots(1, 2, figsize=(14, 6))
        
        # XY projection
        scatter1 = axes[0].scatter(valid_positions[:, 0], valid_positions[:, 1], 
                                   c=valid_values, cmap='viridis', s=50, alpha=0.6, edgecolors='black', linewidth=0.5)
        axes[0].set_xlabel('X (µm)', fontweight='bold')
        axes[0].set_ylabel('Y (µm)', fontweight='bold')
        axes[0].set_title(f'{feature} - XY Projection')
        cbar1 = plt.colorbar(scatter1, ax=axes[0])
        cbar1.set_label(feature)
        
        # XZ projection
        scatter2 = axes[1].scatter(valid_positions[:, 0], valid_positions[:, 2], 
                                   c=valid_values, cmap='viridis', s=50, alpha=0.6, edgecolors='black', linewidth=0.5)
        axes[1].set_xlabel('X (µm)', fontweight='bold')
        axes[1].set_ylabel('Z (µm)', fontweight='bold')
        axes[1].set_title(f'{feature} - XZ Projection')
        cbar2 = plt.colorbar(scatter2, ax=axes[1])
        cbar2.set_label(feature)
        
        plt.tight_layout()
        plt.savefig(output_dir / f'{feature}_spatial_heatmap.png', format='png', dpi=100, bbox_inches='tight')
        plt.close()
        
        print(f"  ✓ Saved: {feature}_spatial_heatmap.png")


def create_spatial_cluster_analysis(tracks_dict, fingerprints_df, output_dir, feature_cols=None):
    """
    Create visualizations of spatially clustered regions and their feature signatures.
    
    Parameters:
    -----------
    tracks_dict : dict
        Track positions
    fingerprints_df : pd.DataFrame
        Fingerprint features
    output_dir : str or Path
        Output directory
    feature_cols : list
        Features to analyze
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    if feature_cols is None:
        feature_cols = [col for col in FP_NAMES if col in fingerprints_df.columns]
    
    print(f"\nCreating spatial cluster analysis...")
    
    # Get centroids and cluster
    centroids = compute_track_centroids(tracks_dict)
    track_ids = list(centroids.keys())
    centroids_array = np.array([centroids[tid] for tid in track_ids])
    
    cluster_labels, cluster_centers = cluster_tracks_spatially(centroids_array, N_SPATIAL_CLUSTERS)
    
    # Create visualization
    fig = plt.figure(figsize=(16, 10))
    
    # 3D scatter plot with cluster colors
    ax1 = fig.add_subplot(2, 2, 1, projection='3d')
    colors = plt.cm.tab10(cluster_labels)
    ax1.scatter(centroids_array[:, 0], centroids_array[:, 1], centroids_array[:, 2], 
               c=colors, s=30, alpha=0.6, edgecolors='black', linewidth=0.5)
    ax1.scatter(cluster_centers[:, 0], cluster_centers[:, 1], cluster_centers[:, 2], 
               c='red', s=200, marker='*', edgecolors='black', linewidth=2, label='Cluster centers')
    ax1.set_xlabel('X (µm)')
    ax1.set_ylabel('Y (µm)')
    ax1.set_zlabel('Z (µm)')
    ax1.set_title('3D Spatial Clustering')
    ax1.legend()
    
    # XY projection
    ax2 = fig.add_subplot(2, 2, 2)
    scatter = ax2.scatter(centroids_array[:, 0], centroids_array[:, 1], 
                          c=cluster_labels, cmap='tab10', s=30, alpha=0.6, edgecolors='black', linewidth=0.5)
    ax2.scatter(cluster_centers[:, 0], cluster_centers[:, 1], 
               c='red', s=200, marker='*', edgecolors='black', linewidth=2)
    ax2.set_xlabel('X (µm)', fontweight='bold')
    ax2.set_ylabel('Y (µm)', fontweight='bold')
    ax2.set_title('Clusters - XY Projection')
    plt.colorbar(scatter, ax=ax2, label='Cluster')
    
    # Feature comparison across clusters
    ax3 = fig.add_subplot(2, 2, 3)
    feature_to_plot = [col for col in feature_cols if col in fingerprints_df.columns][0] if feature_cols else None
    if feature_to_plot:
        feature_values = fingerprints_df[feature_to_plot].values[:len(track_ids)]
        valid_mask = np.isfinite(feature_values)
        scatter = ax3.scatter(centroids_array[valid_mask, 0], centroids_array[valid_mask, 1], 
                             c=feature_values[valid_mask], cmap='viridis', s=30, alpha=0.6, 
                             edgecolors='black', linewidth=0.5)
        ax3.set_xlabel('X (µm)', fontweight='bold')
        ax3.set_ylabel('Y (µm)', fontweight='bold')
        ax3.set_title(f'Feature: {feature_to_plot}')
        cbar = plt.colorbar(scatter, ax=ax3)
        cbar.set_label(feature_to_plot)
    
    # Density heatmap
    ax4 = fig.add_subplot(2, 2, 4)
    densities = compute_spatial_density(centroids_array, radius=DENSITY_RADIUS)
    scatter = ax4.scatter(centroids_array[:, 0], centroids_array[:, 1], 
                         c=densities, cmap='hot', s=30, alpha=0.6, edgecolors='black', linewidth=0.5)
    ax4.set_xlabel('X (µm)', fontweight='bold')
    ax4.set_ylabel('Y (µm)', fontweight='bold')
    ax4.set_title('Track Density')
    cbar = plt.colorbar(scatter, ax=ax4)
    cbar.set_label('Density')
    
    plt.tight_layout()
    plt.savefig(output_dir / 'spatial_cluster_analysis.png', format='png', dpi=100, bbox_inches='tight')
    plt.close()
    
    print(f"  ✓ Saved: spatial_cluster_analysis.png")


def create_global_density_heatmaps(centroids_array, fingerprints_df, feature_cols, output_dir):
    """
    Create 2D heatmaps showing feature density across entire cell (XY only, no Z).
    Features are normalized to [0, 1] for consistent visualization.
    
    Parameters:
    -----------
    centroids_array : np.ndarray
        (N, 3) array of centroid positions
    fingerprints_df : pd.DataFrame
        Fingerprint features
    feature_cols : list
        Features to plot
    output_dir : str or Path
        Output directory
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    print(f"\nCreating global density heatmaps for {len(feature_cols)} features...")
    
    # Select top 12 features for visualization
    features_to_plot = feature_cols[:12]
    
    # Create grid-based density heatmap
    fig, axes = plt.subplots(3, 4, figsize=(16, 12))
    axes = axes.flatten()
    
    for ax_idx, feature in enumerate(features_to_plot):
        if feature not in fingerprints_df.columns:
            axes[ax_idx].set_visible(False)
            continue
        
        feature_values = fingerprints_df[feature].values[:len(centroids_array)]
        valid_mask = np.isfinite(feature_values)
        
        if np.sum(valid_mask) < 3:
            axes[ax_idx].set_visible(False)
            continue
        
        valid_x = centroids_array[valid_mask, 0]
        valid_y = centroids_array[valid_mask, 1]
        valid_values = feature_values[valid_mask]
        
        # Normalize feature values to [0, 1] for consistent visualization
        if valid_values.max() - valid_values.min() > 1e-10:
            valid_values_norm = (valid_values - valid_values.min()) / (valid_values.max() - valid_values.min())
        else:
            valid_values_norm = valid_values
        
        # Create 2D density heatmap with normalized values
        scatter = axes[ax_idx].scatter(valid_x, valid_y, c=valid_values_norm, cmap='viridis', 
                                       s=50, alpha=0.6, edgecolors='black', linewidth=0.3, vmin=0, vmax=1)
        axes[ax_idx].set_xlabel('X (µm)', fontsize=FONT_SIZES['annotation'])
        axes[ax_idx].set_ylabel('Y (µm)', fontsize=FONT_SIZES['annotation'])
        axes[ax_idx].set_title(feature, fontsize=FONT_SIZES['tick'], fontweight='bold')
        cbar = plt.colorbar(scatter, ax=axes[ax_idx])
        cbar.set_label(f'{feature}\n(normalized)', fontsize=FONT_SIZES['annotation'])
    
    # Hide empty subplots
    for ax_idx in range(len(features_to_plot), len(axes)):
        axes[ax_idx].set_visible(False)
    
    plt.tight_layout()
    plt.savefig(output_dir / 'global_density_heatmaps.png', format='png', dpi=100, bbox_inches='tight')
    plt.close()
    
    print(f"  ✓ Saved: global_density_heatmaps.png")


def create_feature_distributions(fingerprints_df, feature_cols, output_dir):
    """
    Create normalized distribution histograms for all features across the dataset.
    Features are normalized to [0, 1] for consistent visualization.
    
    Parameters:
    -----------
    fingerprints_df : pd.DataFrame
        Fingerprint features
    feature_cols : list
        Features to analyze
    output_dir : str or Path
        Output directory
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    print(f"\nCreating feature distribution plots...")
    
    # Select top 12 features
    features_to_plot = feature_cols[:12]
    
    fig, axes = plt.subplots(3, 4, figsize=(16, 12))
    axes = axes.flatten()
    
    for ax_idx, feature in enumerate(features_to_plot):
        if feature not in fingerprints_df.columns:
            axes[ax_idx].set_visible(False)
            continue
        
        feature_values = fingerprints_df[feature].dropna()
        feature_values = feature_values[np.isfinite(feature_values)]
        
        if len(feature_values) < 3:
            axes[ax_idx].set_visible(False)
            continue
        
        # Normalize feature values to [0, 1] for consistent visualization
        if feature_values.max() - feature_values.min() > 1e-10:
            feature_values_norm = (feature_values - feature_values.min()) / (feature_values.max() - feature_values.min())
        else:
            feature_values_norm = feature_values
        
        axes[ax_idx].hist(feature_values_norm, bins=50, color='steelblue', alpha=0.7, edgecolor='black', linewidth=0.5)
        axes[ax_idx].set_xlabel(f'{feature}\n(normalized)', fontsize=FONT_SIZES['annotation'])
        axes[ax_idx].set_ylabel('Count', fontsize=FONT_SIZES['annotation'])
        axes[ax_idx].set_title(feature, fontsize=FONT_SIZES['tick'], fontweight='bold')
        axes[ax_idx].grid(True, alpha=0.3)
        
        # Add statistics on normalized data
        mean_val = feature_values_norm.mean()
        std_val = feature_values_norm.std()
        axes[ax_idx].axvline(mean_val, color='red', linestyle='--', linewidth=2, label=f'Mean: {mean_val:.2f}')
        axes[ax_idx].legend(fontsize=FONT_SIZES['annotation'])
    
    # Hide empty subplots
    for ax_idx in range(len(features_to_plot), len(axes)):
        axes[ax_idx].set_visible(False)
    
    plt.tight_layout()
    plt.savefig(output_dir / 'feature_distributions.png', format='png', dpi=100, bbox_inches='tight')
    plt.close()
    
    print(f"  ✓ Saved: feature_distributions.png")


def create_density_vs_features(centroids_array, fingerprints_df, feature_cols, output_dir, tracks_dict=None):
    """
    Create scatter plots showing relationship between KDE density (computed on steps) and fingerprint features.
    Each feature gets its own plot with KDE density on x-axis and feature value on y-axis.
    
    Parameters:
    -----------
    centroids_array : np.ndarray
        (N, 3) array of centroid positions (track centroids)
    fingerprints_df : pd.DataFrame
        Fingerprint features (one row per track)
    feature_cols : list
        Features to analyze
    output_dir : str or Path
        Output directory
    tracks_dict : dict, optional
        Dictionary mapping track_id to step positions for computing KDE density on steps.
        If provided, KDE density will be computed on individual steps.
        If None, will use simple neighbor count density on track centroids.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    print(f"\nAnalyzing relationship between density and features...")
    
    # Compute density: use KDE on steps if available, otherwise use neighbor count on centroids
    if tracks_dict is not None and len(tracks_dict) > 0:
        print(f"  Computing KDE density on {sum(len(pos) for pos in tracks_dict.values())} individual steps...")
        
        # Collect all step positions
        all_steps = []
        track_to_step_indices = {}  # Map from track index to step indices
        step_idx = 0
        
        for track_idx, (track_id, positions) in enumerate(sorted(tracks_dict.items())[:len(centroids_array)]):
            if len(positions) > 0:
                track_to_step_indices[track_idx] = list(range(step_idx, step_idx + len(positions)))
                all_steps.extend(positions)
                step_idx += len(positions)
        
        if len(all_steps) > 1:
            all_steps = np.array(all_steps)
            
            # Compute KDE density on 2D positions (XY only)
            positions_2d = all_steps[:, :2]
            kde = compute_kde_density(positions_2d, bandwidth=KDE_BANDWIDTH)
            
            if kde is not None:
                # Get KDE density at each step
                step_densities = kde(positions_2d.T)
                
                # Compute mean KDE density for each track
                densities = np.zeros(len(centroids_array))
                for track_idx, step_indices in track_to_step_indices.items():
                    if track_idx < len(densities):
                        track_step_densities = step_densities[step_indices]
                        densities[track_idx] = np.mean(track_step_densities)
                
                print(f"  ✓ KDE density computed on steps (mean density per track)")
                density_label = 'KDE Density (steps)'
            else:
                print(f"  ⚠ Could not compute KDE, falling back to neighbor count")
                densities = compute_spatial_density(centroids_array, radius=DENSITY_RADIUS)
                density_label = 'Local Density (neighbor count)'
        else:
            print(f"  ⚠ Insufficient steps for KDE, using neighbor count")
            densities = compute_spatial_density(centroids_array, radius=DENSITY_RADIUS)
            density_label = 'Local Density (neighbor count)'
    else:
        print(f"  Computing neighbor count density on {len(centroids_array)} track centroids...")
        densities = compute_spatial_density(centroids_array, radius=DENSITY_RADIUS)
        density_label = 'Local Density (neighbor count)'
    
    # Filter features that exist in the dataframe - LIMIT TO 8 MAX FOR OPTIMIZATION
    available_features = [f for f in feature_cols[:8] if f in fingerprints_df.columns]
    print(f"  Plotting {len(available_features)} features (limited to 8 for memory efficiency)...")

    if not available_features:
        print("  ⚠ No matching features found for density analysis")
        return
    
    # Calculate grid dimensions to fit all features
    n_features = len(available_features)
    n_cols = 4
    n_rows = int(np.ceil(n_features / n_cols))
    
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(14, 4*n_rows))
    axes = axes.flatten()
    
    density_feature_correlations = []
    
    for ax_idx, feature in enumerate(available_features):
        ax = axes[ax_idx]
        
        feature_values = fingerprints_df[feature].values[:len(centroids_array)]
        
        # Get valid data points
        valid_mask = np.isfinite(feature_values) & np.isfinite(densities)
        if np.sum(valid_mask) < 3:
            ax.set_visible(False)
            continue
        
        valid_densities = densities[valid_mask]
        valid_features = feature_values[valid_mask]
        
        # Create scatter plot
        scatter = ax.scatter(valid_densities, valid_features, s=30, alpha=0.6, 
                            edgecolors='black', linewidth=0.5, c=valid_features, 
                            cmap='viridis')
        
        # Add trend line
        if len(valid_densities) > 2:
            z = np.polyfit(valid_densities, valid_features, 1)
            p = np.poly1d(z)
            x_line = np.linspace(valid_densities.min(), valid_densities.max(), 50)
            ax.plot(x_line, p(x_line), "r--", linewidth=2, alpha=0.8)
        
        ax.set_xlabel(density_label, fontsize=FONT_SIZES['tick'], fontweight='bold')
        ax.set_ylabel(feature, fontsize=FONT_SIZES['tick'], fontweight='bold')
        ax.set_title(feature, fontsize=FONT_SIZES['label'], fontweight='bold')
        ax.grid(True, alpha=0.3)
        
        # Compute correlation
        corr, p_value = stats.spearmanr(valid_densities, valid_features)
        sig = "✓ *" if p_value < 0.05 else ""
        
        # Add correlation info as text box
        ax.text(0.98, 0.05, f'r={corr:.3f}\np={p_value:.2e}{sig}', 
                transform=ax.transAxes, fontsize=FONT_SIZES['annotation'], verticalalignment='bottom',
                horizontalalignment='right',
                bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))
        
        density_feature_correlations.append({
            'feature': feature,
            'correlation': corr,
            'p_value': p_value,
            'significant': p_value < 0.05
        })
    
    # Hide unused subplots
    for ax_idx in range(len(available_features), len(axes)):
        axes[ax_idx].set_visible(False)
    
    plt.tight_layout()
    plt.savefig(output_dir / 'density_vs_features_scatter.png', format='png', dpi=100, bbox_inches='tight')
    plt.close()
    
    print(f"  ✓ Saved: density_vs_features_scatter.png ({len(available_features)} features)")
    
    # Print correlation summary
    print(f"\n  Top Density-Feature Correlations:")
    print(f"  {'-'*60}")
    corr_sorted = sorted(density_feature_correlations, key=lambda x: abs(x['correlation']), reverse=True)
    for item in corr_sorted[:8]:  # Show top 8
        sig = "**" if item['significant'] else ""
        print(f"    {item['feature']:20s}: r={item['correlation']:7.3f}, p={item['p_value']:.2e} {sig}")
    
    return density_feature_correlations


def run_spatial_analysis(raw_csv_path, fingerprint_csv_path, output_dir, patient_id=''):
    """
    Main function to run complete spatial fingerprint analysis.
    
    IMPORTANT: Fingerprints only include tracks with >2 points. This function:
    1. Loads all raw tracks and filters to those with >2 points
    2. Sorts both raw and fingerprint data by track ID
    3. Matches them by index position (not by ID)
    
    Parameters:
    -----------
    raw_csv_path : str or Path
        Path to raw tracking data CSV
    fingerprint_csv_path : str or Path
        Path to fingerprint features CSV (only has tracks with >2 points)
    output_dir : str or Path
        Output directory for results
    patient_id : str
        Patient/sample identifier for logging
    """
    print("\n" + "="*80)
    print("SPATIAL FINGERPRINT ANALYSIS")
    print("="*80)
    print(f"Patient/Sample: {patient_id}")
    print(f"Raw data: {raw_csv_path}")
    print(f"Fingerprints: {fingerprint_csv_path}")
    print(f"Output: {output_dir}")
    
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    # Load data
    tracks_dict, track_metadata = load_raw_tracking_data(raw_csv_path)
    if tracks_dict is None:
        print("✗ Failed to load tracking data")
        return
    
    fingerprints_df = load_fingerprint_features(fingerprint_csv_path)
    if fingerprints_df is None:
        print("✗ Failed to load fingerprint features")
        return
    
    # ====================================================================
    # MATCH RAW TRACKS TO FINGERPRINTS
    # ====================================================================
    # Key insight: Fingerprints only have tracks with >2 points
    # Solution: Filter raw tracks to those with >2 points, sort by ID, match by index
    
    print(f"\nMatching raw tracks to fingerprints...")
    
    # Filter raw tracks to only those with >2 points
    filtered_tracks_dict = {tid: pos for tid, pos in tracks_dict.items() if len(pos) > 2}
    
    # Sort by track ID to ensure consistent ordering
    sorted_track_ids = sorted(filtered_tracks_dict.keys())
    filtered_tracks_dict = {tid: filtered_tracks_dict[tid] for tid in sorted_track_ids}
    
    print(f"  Raw tracks (all): {len(tracks_dict)}")
    print(f"  Raw tracks (>2 points): {len(filtered_tracks_dict)}")
    print(f"  Fingerprint tracks: {len(fingerprints_df)}")
    
    # Check if counts match
    if len(filtered_tracks_dict) != len(fingerprints_df):
        print(f"  ✗ WARNING: Track count mismatch!")
        print(f"    This may happen if fingerprints were filtered differently")
        print(f"    Using minimum of both: {min(len(filtered_tracks_dict), len(fingerprints_df))}")
        n_tracks = min(len(filtered_tracks_dict), len(fingerprints_df))
    else:
        n_tracks = len(filtered_tracks_dict)
        print(f"  ✓ Track counts match ({n_tracks})")
    
    # Create matched dataset by index position
    # Reorder fingerprints to match sorted track IDs if needed
    centroids_list = []
    for tid in sorted_track_ids[:n_tracks]:
        positions = filtered_tracks_dict[tid]
        centroid = np.mean(positions, axis=0)
        centroids_list.append(centroid)
    
    centroids_array = np.array(centroids_list)
    matched_fingerprints_df = fingerprints_df.iloc[:n_tracks].copy()
    track_ids = sorted_track_ids[:n_tracks]  # Store track IDs for later use
    
    # Verify alignment by logging a few examples
    print(f"  ✓ Matched {n_tracks} tracks with their fingerprints")
    
    # Get feature columns
    feature_cols = [col for col in FP_NAMES if col in matched_fingerprints_df.columns]
    print(f"\nAnalyzing {len(feature_cols)} fingerprint features")
    
    # ====================================================================
    # SPATIAL ANALYSIS
    # ====================================================================
    
    # Create spatial grid
    grid, mins, maxs = create_spatial_grid(filtered_tracks_dict, resolution=GRID_RESOLUTION)
    
    # Compute density
    densities = compute_spatial_density(centroids_array, radius=DENSITY_RADIUS)
    
    # Analyze feature-position correlations (XY only, no Z)
    correlation_results = analyze_feature_by_position_matched(centroids_array[:, :2], matched_fingerprints_df, feature_cols)
    
    # Identify hotspots
    hotspots = identify_hotspots(centroids_array, matched_fingerprints_df, feature_cols, n_hotspots=5)
    
    # Compute spatial clustering for later use
    cluster_labels, cluster_centers = cluster_tracks_spatially(centroids_array, N_SPATIAL_CLUSTERS)
    
    # ====================================================================
    # LOAD DIFFUSION TYPE PREDICTIONS
    # ====================================================================
    
    # Construct path to ensemble_pred.pkl (same directory as fingerprint CSV)
    fingerprint_dir = Path(fingerprint_csv_path).parent
    ensemble_pred_path = fingerprint_dir / 'ensemble_pred.pkl'
    
    diffusion_types = None
    diffusion_probs = None
    
    if ensemble_pred_path.exists():
        diffusion_types, diffusion_probs, _ = load_diffusion_predictions(ensemble_pred_path)
        
        # Note: diffusion_types is now a list of arrays (step-level predictions by track)
        # We don't convert it here - it's used as-is by the step-level analysis
    else:
        print(f"  ⚠ Diffusion prediction file not found: {ensemble_pred_path}")
        print("    Skipping diffusion type analysis")
    
    # ====================================================================
    # KDE HOTSPOT IDENTIFICATION (DISABLED FOR STEP-LEVEL ANALYSIS)
    # ====================================================================
    
    # Note: Hotspot identification is skipped when using step-level predictions
    # The step_level_diffusion_analysis handles clustering differently
    
    # ====================================================================
    # CREATE GLOBAL ANALYSIS VISUALIZATIONS
    # ====================================================================
    
    # Step-level diffusion analysis with KDE density (MAIN ANALYSIS)
    if diffusion_types is not None:
        # We have step-level predictions loaded
        try:
            # Collect all step positions for hotspot analysis
            all_positions = []
            all_diffusion_types = []
            track_list = list(filtered_tracks_dict.items())
            
            for track_idx, (track_id, positions) in enumerate(track_list):
                if len(positions) < 2:
                    continue
                
                if track_idx < len(diffusion_types):
                    track_types = diffusion_types[track_idx]
                    if len(track_types) != len(positions):
                        min_len = min(len(positions), len(track_types))
                        positions = positions[:min_len]
                        track_types = track_types[:min_len]
                    
                    for pos, dtype in zip(positions, track_types):
                        all_positions.append(pos)
                        all_diffusion_types.append(int(dtype))
            
            if len(all_positions) > 0:
                all_positions = np.array(all_positions)
                all_diffusion_types = np.array(all_diffusion_types, dtype=int)
                positions_2d = all_positions[:, :2]
                
                # DISABLED: Per-diffusion-type step-level analysis (uncomment to enable)
                # Uncomment the lines below if you want to analyze step-level diffusion types
                
                # # Create step-level analysis
                # create_step_level_diffusion_analysis(
                #     filtered_tracks_dict, 
                #     diffusion_types,  # Step-level predictions for tracks with 3+ steps
                #     output_path / 'step_level_analysis'
                # )
                # 
                # # NEW: Identify KDE hotspots for each diffusion type
                # hotspots_by_type, all_hotspots = create_diffusion_type_kde_hotspots(
                #     positions_2d, 
                #     all_diffusion_types,
                #     output_path / 'step_level_analysis'
                # )
                # 
                # # NEW: Analyze hotspot positions relative to convex hull
                # hull_analysis = analyze_hotspots_vs_convex_hull(
                #     positions_2d,
                #     hotspots_by_type,
                #     output_path / 'step_level_analysis'
                # )
            
        except Exception as e:
            print(f"  ⚠ Could not create step-level analysis: {e}")
            import traceback
            traceback.print_exc()
    else:
        print("  ⚠ Step-level predictions not available (per-diffusion analysis disabled)")
    
    # ====================================================================
    # DISABLED VISUALIZATIONS (for later)
    # ====================================================================
    # Uncomment below to enable additional analysis
    
    # # KDE hotspot visualizations (requires diffusion types)
    # if diffusion_types is not None:
    #     create_kde_hotspot_visualization(
    #         centroids_array, diffusion_types[:n_tracks] if len(diffusion_types) > n_tracks else diffusion_types, 
    #         kde_hotspots,
    #         diffusion_hotspots_dict, matched_fingerprints_df, 
    #         output_path / 'kde_hotspots'
    #     )
    #     
    #     # Diffusion type analysis plots
    #     create_diffusion_type_analysis_plots(
    #         centroids_array, diffusion_types[:n_tracks] if len(diffusion_types) > n_tracks else diffusion_types, 
    #         matched_fingerprints_df,
    #         feature_cols, output_path / 'diffusion_type_analysis'
    #     )
    # 
    # # Global density heatmaps (XY only)
    # create_global_density_heatmaps(centroids_array, matched_fingerprints_df, feature_cols, output_path / 'global_density')
    # 
    # # Feature distributions across entire dataset
    # create_feature_distributions(matched_fingerprints_df, feature_cols, output_path / 'distributions')
    
    # Density vs feature relationships (ENABLED - KDE density on steps vs fingerprint features)
    density_feature_corrs = create_density_vs_features(
        centroids_array, 
        matched_fingerprints_df, 
        feature_cols, 
        output_path / 'density_analysis',
        tracks_dict=filtered_tracks_dict  # Pass tracks to compute KDE density on steps
    )
    
    # # Original spatial heatmaps (for reference, XY only)
    # create_spatial_heatmaps(filtered_tracks_dict, matched_fingerprints_df, output_path / 'heatmaps', feature_cols[:12])
    # 
    # # Spatial cluster analysis
    # create_spatial_cluster_analysis(filtered_tracks_dict, matched_fingerprints_df, output_path / 'clusters', feature_cols)
    
    # ====================================================================
    # SAVE RESULTS
    # ====================================================================

    print(f"\nSaving analysis results...")
    
    # DISABLED: Save correlation results
    # correlation_df_list = []
    # for dimension, features in correlation_results.items():
    #     for feature, metrics in features.items():
    #         correlation_df_list.append({
    #             'dimension': dimension,
    #             'feature': feature,
    #             'correlation': metrics['correlation'],
    #             'p_value': metrics['p_value'],
    #             'significant': metrics['significant']
    #         })
    # 
    # if correlation_df_list:
    #     correlation_df = pd.DataFrame(correlation_df_list)
    #     correlation_df.to_csv(output_path / 'feature_position_correlations.csv', index=False)
    #     print(f"  ✓ Saved: feature_position_correlations.csv")
    #     
    #     # Print significant correlations
    #     sig_df = correlation_df[correlation_df['significant']].sort_values('p_value')
    #     if len(sig_df) > 0:
    #         print(f"\n  Significant correlations (p < 0.05): {len(sig_df)}")
    #         for _, row in sig_df.head(10).iterrows():
    #             print(f"    {row['feature']} vs {row['dimension']}: r={row['correlation']:.3f}, p={row['p_value']:.2e}")
    # 
    # # Save hotspot information
    # hotspot_summary = []
    # for hotspot_name, hotspot_data in hotspots.items():
    #     hotspot_summary.append({
    #         'hotspot': hotspot_name,
    #         'position_x': hotspot_data['position'][0],
    #         'position_y': hotspot_data['position'][1],
    #         'position_z': hotspot_data['position'][2],
    #         'density': hotspot_data['density'],
    #         'n_nearby_tracks': hotspot_data['n_nearby_tracks']
    #     })
    # 
    # if hotspot_summary:
    #     hotspot_df = pd.DataFrame(hotspot_summary)
    #     hotspot_df.to_csv(output_path / 'hotspot_summary.csv', index=False)
    #     print(f"  ✓ Saved: hotspot_summary.csv")
    # 
    # # Save track data with spatial information
    # track_data_with_spatial = []
    # for i, track_id in enumerate(track_ids):
    #     row_dict = {
    #         'track_id': track_id,
    #         'centroid_x': centroids_array[i, 0],
    #         'centroid_y': centroids_array[i, 1],
    #         'centroid_z': centroids_array[i, 2],
    #         'density': densities[i],
    #         'spatial_cluster': 'cluster_' + str(cluster_labels[i]) if 'cluster_labels' in locals() else None
    #     }
    #     
    #     # Add diffusion type if available
    #     if diffusion_types is not None and i < len(diffusion_types):
    #         row_dict['diffusion_type'] = diffusion_types[i]
    #         if diffusion_probs is not None and i < len(diffusion_probs):
    #             row_dict['diffusion_prob'] = diffusion_probs[i]
    #     
    #     track_data_with_spatial.append(row_dict)
    # 
    # track_spatial_df = pd.DataFrame(track_data_with_spatial)
    # track_spatial_df.to_csv(output_path / 'tracks_with_spatial_info.csv', index=False)
    # print(f"  ✓ Saved: tracks_with_spatial_info.csv")
    # 
    # # Save KDE hotspot information
    # if kde_hotspots:
    #     kde_hotspot_summary = []
    #     for hotspot_name, hotspot_data in kde_hotspots.items():
    #         kde_hotspot_summary.append({
    #             'hotspot_name': hotspot_name,
    #             'center_x': hotspot_data['center_xy'][0],
    #             'center_y': hotspot_data['center_xy'][1],
    #             'kde_density': hotspot_data['kde_density'],
    #             'n_core_points': hotspot_data['n_core_points'],
    #             'n_nearby_tracks': hotspot_data['n_nearby_tracks'],
    #             'radius': hotspot_data['radius']
    #         })
    #     
    #     kde_hotspot_df = pd.DataFrame(kde_hotspot_summary)
    #     kde_hotspot_df.to_csv(output_path / 'kde_hotspots_summary.csv', index=False)
    #     print(f"  ✓ Saved: kde_hotspots_summary.csv")
    # 
    # # Save diffusion type hotspot information
    # for dtype_idx, hotspots_type in diffusion_hotspots_dict.items():
    #     if hotspots_type:
    #         diffusion_hotspot_summary = []
    #         dtype_name = DIFFUSION_TYPE_NAMES[dtype_idx]
    #         for hotspot_name, hotspot_data in hotspots_type.items():
    #             diffusion_hotspot_summary.append({
    #                 'diffusion_type': DIFFUSION_TYPES[dtype_idx],
    #                 'diffusion_type_abbr': dtype_name,
    #                 'hotspot_name': hotspot_name,
    #                 'center_x': hotspot_data['center_xy'][0],
    #                 'center_y': hotspot_data['center_xy'][1],
    #                 'n_core_points': hotspot_data['n_core_points'],
    #                 'n_nearby_total': hotspot_data['n_nearby_total'],
    #                 'n_nearby_type': hotspot_data['n_nearby_type'],
    #                 'type_fraction': hotspot_data['type_fraction'],
    #                 'radius': hotspot_data['radius']
    #             })
    #         
    #         diffusion_hotspot_df = pd.DataFrame(diffusion_hotspot_summary)
    #         diffusion_hotspot_df.to_csv(output_path / f'{dtype_name}_hotspots_summary.csv', index=False)
    #         print(f"  ✓ Saved: {dtype_name}_hotspots_summary.csv")
    # 
    # # Create summary report
    # summary_text = f"""
    # SPATIAL FINGERPRINT ANALYSIS SUMMARY
    # {'='*80}
    # 
    # Sample: {patient_id}
    # Analysis Date: {pd.Timestamp.now()}
    # 
    # DATA SUMMARY
    # {'='*80}
    # Total tracks: {len(track_ids)}
    # Grid cells (occupied): {len(grid)}
    # Feature dimensions: {len(feature_cols)}
    # Spatial clusters: {N_SPATIAL_CLUSTERS}
    # KDE Hotspots identified: {len(kde_hotspots) if kde_hotspots else 0}
    # 
    # SPATIAL STATISTICS
    # {'='*80}
    # Centroid range (X): {centroids_array[:, 0].min():.2f} - {centroids_array[:, 0].max():.2f} µm
    # Centroid range (Y): {centroids_array[:, 1].min():.2f} - {centroids_array[:, 1].max():.2f} µm
    # Centroid range (Z): {centroids_array[:, 2].min():.2f} - {centroids_array[:, 2].max():.2f} µm
    # 
    # Density (tracks within {DENSITY_RADIUS} µm):
    #   Mean: {densities.mean():.2f}
    #   Std: {densities.std():.2f}
    #   Min: {densities.min():.0f}
    #   Max: {densities.max():.0f}
    # 
    # KDE BANDWIDTH: {KDE_BANDWIDTH} µm
    # """
    # 
    # # Add diffusion type information
    # if diffusion_types is not None:
    #     summary_text += f"\nDIFFUSION TYPE DISTRIBUTION\n{'='*80}\n"
    #     for dtype in sorted(DIFFUSION_TYPES.keys()):
    #         count = np.sum(diffusion_types == dtype)
    #         frac = 100 * count / len(diffusion_types)
    #         summary_text += f"{DIFFUSION_TYPES[dtype]:20} ({dtype}): {count:4d} ({frac:5.1f}%)\n"
    #     
    #     summary_text += f"\nDIFFUSION TYPE HOTSPOTS\n{'='*80}\n"
    #     for dtype_idx in sorted(DIFFUSION_TYPES.keys()):
    #         if dtype_idx in diffusion_hotspots_dict and diffusion_hotspots_dict[dtype_idx]:
    #             dtype_name = DIFFUSION_TYPES[dtype_idx]
    #             dtype_abbr = DIFFUSION_TYPE_NAMES[dtype_idx]
    #             summary_text += f"\n{dtype_name} ({dtype_abbr}) hotspots:\n"
    #             for hotspot_name, hotspot_data in diffusion_hotspots_dict[dtype_idx].items():
    #                 summary_text += f"  - {hotspot_name}:\n"
    #                 summary_text += f"      Center: ({hotspot_data['center_xy'][0]:.2f}, {hotspot_data['center_xy'][1]:.2f}) µm\n"
    #                 summary_text += f"      Type fraction: {hotspot_data['type_fraction']:.1%}\n"
    #                 summary_text += f"      Nearby tracks: {hotspot_data['n_nearby_total']} ({hotspot_data['n_nearby_type']} {dtype_name})\n"
    # 
    # summary_text += f"\nSIGNIFICANT FEATURE-POSITION CORRELATIONS (p < 0.05)\n{'='*80}\n"
    # 
    # if correlation_df_list:
    #     sig_df = pd.DataFrame(correlation_df_list)[pd.DataFrame(correlation_df_list)['significant']].sort_values('p_value')
    #     if len(sig_df) > 0:
    #         summary_text += f"Total significant: {len(sig_df)}\n\n"
    #         for _, row in sig_df.head(20).iterrows():
    #             summary_text += f"  {row['feature']:20} vs {row['dimension']:3}: r={row['correlation']:7.3f}, p={row['p_value']:.2e}\n"
    #     else:
    #         summary_text += "No significant correlations found.\n"
    # 
    # summary_text += f"\n{'='*80}\n"
    # 
    # with open(output_path / 'analysis_summary.txt', 'w') as f:
    #     f.write(summary_text)
    # 
    # print(f"  ✓ Saved: analysis_summary.txt")
    
    print("\n" + "="*80)
    print("STEP-LEVEL DIFFUSION ANALYSIS COMPLETE!")
    print("="*80)
    
    # Return None (function not used in simplified version)
    return None


def aggregate_patient_analysis(receptor, patient_id, fingerprint_root, raw_data_root, output_root):
    """
    Aggregate all cells from a specific patient and receptor, perform analysis.
    
    Parameters:
    -----------
    receptor : str
        Receptor name (e.g., 'FLT', 'Tala', 'TIM', 'Vada')
    patient_id : str
        Patient ID (e.g., 'Patient 1A')
    fingerprint_root : Path
        Root directory for fingerprint files
    raw_data_root : Path
        Root directory for raw tracking data
    output_root : Path
        Root directory for output
    """
    print(f"\n{'='*80}")
    print(f"PATIENT ANALYSIS: {patient_id} - {receptor}")
    print(f"{'='*80}")
    
    # Find all fingerprint files for this patient and receptor
    # Pattern: Receptor/Patient/CellName/CellName_all_tracks_features.csv (using recursive glob)
    patient_fingerprints = list(fingerprint_root.glob(f"{receptor}/{patient_id}/**/*_all_tracks_features.csv"))
    
    if len(patient_fingerprints) == 0:
        print(f"No fingerprint files found for {patient_id}/{receptor}")
        return None
    
    print(f"Found {len(patient_fingerprints)} cells for {patient_id}/{receptor}")
    print(f"Creating detailed per-cell visualizations for first 5 cells only")
    
    # Aggregate data from all cells of this patient
    all_centroids = []
    all_features = []
    all_metadata = []
    all_densities = []
    
    successful_cells = 0
    failed_cells = 0
    
    MAX_CELLS_PER_PATIENT = 5  # Limit detailed visualizations to first 5 cells
    
    for cell_idx, fingerprint_csv in enumerate(patient_fingerprints):
        # Extract cell name from directory (not filename)
        cell_dir = fingerprint_csv.parent.name
        
        # Build raw CSV path
        raw_csv = raw_data_root / patient_id / receptor / f"{cell_dir}.csv"
        
        if not raw_csv.exists():
            print(f"  ✗ Raw CSV not found: {raw_csv}")
            failed_cells += 1
            continue
        
        try:
            # Load data for THIS CELL
            raw_tracks, _ = load_raw_tracking_data(raw_csv)
            fingerprints_df = load_fingerprint_features(fingerprint_csv)
            
            if raw_tracks is None or fingerprints_df is None:
                failed_cells += 1
                continue
            
            # Get track IDs and filter to >2 points
            track_ids = sorted(raw_tracks.keys())
            valid_tracks = [tid for tid in track_ids if len(raw_tracks[tid]) > 2]
            
            if len(valid_tracks) == 0:
                print(f"  ✗ No valid tracks in {cell_dir}")
                failed_cells += 1
                continue
            
            # Compute spatial metrics FOR THIS CELL ONLY
            valid_tracks_dict = {tid: raw_tracks[tid] for tid in valid_tracks}
            centroids_dict = compute_track_centroids(valid_tracks_dict)
            centroids = np.array([centroids_dict[tid] for tid in valid_tracks])
            densities = compute_spatial_density(centroids, radius=DENSITY_RADIUS)
            
            # Get feature columns
            feature_cols = [f for f in FP_NAMES[:12] if f in fingerprints_df.columns]
            matched_fingerprints = fingerprints_df[feature_cols].iloc[:len(valid_tracks)].copy()
            
            # Analyze correlations WITHIN THIS CELL
            correlation_results = analyze_feature_by_position_matched(
                centroids, 
                matched_fingerprints, 
                feature_cols
            )
            
            # Store cell-level metrics (NOT aggregating tracks)
            cell_metrics = {
                'cell_name': cell_dir,
                'n_tracks': len(valid_tracks),
                'mean_density': densities.mean(),
                'std_density': densities.std(),
                'feature_stats': {},
                'correlations': correlation_results
            }
            
            # Collect feature statistics for this cell
            for feature in feature_cols:
                if feature in matched_fingerprints.columns:
                    values = matched_fingerprints[feature].dropna()
                    cell_metrics['feature_stats'][feature] = {
                        'mean': values.mean(),
                        'std': values.std(),
                        'median': values.median()
                    }
            
            all_densities.extend(densities.tolist())  # Collect for later stats only
            all_metadata.append(cell_metrics)  # Store cell-level metrics
            
            # CREATE PER-CELL VISUALIZATION (only for first 5 cells)
            if cell_idx < MAX_CELLS_PER_PATIENT:
                try:
                    print(f"    Creating per-cell visualization...", end=" ", flush=True)
                    
                    # Create per-cell output directory
                    per_cell_dir = output_root / receptor / patient_id / f"{cell_idx+1:02d}_{cell_dir}"
                    per_cell_dir.mkdir(parents=True, exist_ok=True)
                    
                    # Create visualization: density vs features for this cell
                    fig, axes = plt.subplots(3, 4, figsize=(16, 12))
                    axes = axes.flatten()
                    
                    feature_cols_plot = feature_cols[:12]
                    
                    for ax_idx, feature in enumerate(feature_cols_plot):
                        ax = axes[ax_idx]
                        
                        if feature in matched_fingerprints.columns:
                            feature_vals = matched_fingerprints[feature].values
                            
                            # Remove NaN
                            valid_mask = np.isfinite(feature_vals) & np.isfinite(densities)
                            if np.sum(valid_mask) > 2:
                                valid_densities = densities[valid_mask]
                                valid_feature_vals = feature_vals[valid_mask]
                                
                                # Scatter plot
                                ax.scatter(valid_densities, valid_feature_vals, s=50, alpha=0.6, 
                                          edgecolors='black', linewidth=0.5, c=valid_feature_vals, cmap='viridis')
                                
                                # Trend line
                                z = np.polyfit(valid_densities, valid_feature_vals, 1)
                                p = np.poly1d(z)
                                x_line = np.linspace(valid_densities.min(), valid_densities.max(), 50)
                                ax.plot(x_line, p(x_line), "r--", linewidth=2, alpha=0.8)
                                
                                # Correlation
                                corr, p_val = stats.spearmanr(valid_densities, valid_feature_vals)
                                sig = "*" if p_val < 0.05 else ""
                                
                                ax.set_xlabel('Local Density', fontsize=FONT_SIZES['tick'], fontweight='bold')
                                ax.set_ylabel(feature, fontsize=FONT_SIZES['tick'], fontweight='bold')
                                ax.set_title(f'{feature} (r={corr:.2f}{sig})', fontsize=FONT_SIZES['label'], fontweight='bold')
                                ax.grid(True, alpha=0.3)
                                
                                ax.text(0.98, 0.05, f'p={p_val:.2e}\nn={np.sum(valid_mask)}',
                                       transform=ax.transAxes, fontsize=FONT_SIZES['annotation'], verticalalignment='bottom',
                                       horizontalalignment='right',
                                       bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.7))
                        else:
                            ax.set_visible(False)
                    
                    # Hide unused
                    for ax_idx in range(len(feature_cols_plot), len(axes)):
                        axes[ax_idx].set_visible(False)
                    
                    plt.suptitle(f'{cell_dir} - Density vs Features\n({len(valid_tracks)} tracks)', 
                                fontsize=FONT_SIZES['subtitle'], fontweight='bold', y=0.995)
                    plt.tight_layout()
                    
                    plt.savefig(per_cell_dir / 'density_vs_features.png', format='png', dpi=100, bbox_inches='tight')
                    plt.close()
                    
                    # Save per-cell summary
                    per_cell_summary = f"""
PER-CELL ANALYSIS SUMMARY
{'='*80}
Cell: {cell_dir}
Patient: {patient_id}
Receptor: {receptor}
{'='*80}

TRACK STATISTICS
Tracks (>2 points): {len(valid_tracks)}
Mean density: {densities.mean():.2f} ± {densities.std():.2f}
Min density: {densities.min():.0f}
Max density: {densities.max():.0f}

FEATURE STATISTICS
"""
                    for feature in feature_cols_plot:
                        if feature in matched_fingerprints.columns:
                            vals = matched_fingerprints[feature].dropna().values
                            if len(vals) > 0:
                                per_cell_summary += f"{feature:20} Mean: {np.mean(vals):10.3f}, Std: {np.std(vals):10.3f}\n"
                    
                    with open(per_cell_dir / 'summary.txt', 'w') as f:
                        f.write(per_cell_summary)
                    
                    print("✓")
                    
                except Exception as e:
                    print(f"✗ ({str(e)[:40]})")
                
                # Clean up memory after per-cell visualization
                import gc
                gc.collect()
            
            successful_cells += 1
            vis_status = "[VIS]" if cell_idx < MAX_CELLS_PER_PATIENT else "[NO VIS]"
            print(f"  ✓ {vis_status} {cell_dir}: {len(valid_tracks)} tracks, density={densities.mean():.2f}±{densities.std():.2f}")
            
        except Exception as e:
            print(f"  ✗ Error processing {cell_dir}: {e}")
            failed_cells += 1
            continue
    
    if len(all_metadata) == 0:
        print(f"No valid cells found for {patient_id}/{receptor}")
        return None
    
    print(f"\nPatient-level aggregation:")
    print(f"  Successful cells: {successful_cells}")
    print(f"  Failed cells: {failed_cells}")
    print(f"  Total tracks (across all cells): {sum(m['n_tracks'] for m in all_metadata)}")
    
    
    # Create output directory
    output_dir = output_root / receptor / patient_id
    output_dir.mkdir(parents=True, exist_ok=True)
    
    print(f"\nSaving cell-level metrics...")
    
    # Create summary of cell metrics
    cell_summary_list = []
    for cell_metrics in all_metadata:
        cell_summary_list.append({
            'cell_name': cell_metrics['cell_name'],
            'n_tracks': cell_metrics['n_tracks'],
            'mean_density': cell_metrics['mean_density'],
            'std_density': cell_metrics['std_density']
        })
    
    cell_summary_df = pd.DataFrame(cell_summary_list)
    cell_summary_df.to_csv(output_dir / 'cell_metrics.csv', index=False)
    print(f"  ✓ Saved: cell_metrics.csv")
    
    # Aggregate feature statistics across cells
    feature_cols_check = list(all_metadata[0]['feature_stats'].keys()) if len(all_metadata) > 0 else []
    aggregated_feature_stats = []
    
    for feature in feature_cols_check:
        all_values = []
        for cell_metrics in all_metadata:
            if feature in cell_metrics['feature_stats']:
                all_values.append(cell_metrics['feature_stats'][feature]['mean'])
        
        if all_values:
            aggregated_feature_stats.append({
                'feature': feature,
                'mean_across_cells': np.mean(all_values),
                'std_across_cells': np.std(all_values),
                'n_cells': len(all_values)
            })
    
    feature_stats_df = pd.DataFrame(aggregated_feature_stats)
    feature_stats_df.to_csv(output_dir / 'feature_statistics.csv', index=False)
    print(f"  ✓ Saved: feature_statistics.csv")
    
    # Aggregate correlation patterns across cells
    correlation_summary = []
    for cell_metrics in all_metadata:
        cell_name = cell_metrics['cell_name']
        cell_corrs = cell_metrics['correlations']
        for dim_name, correlations in cell_corrs.items():
            for feature, metrics in correlations.items():
                correlation_summary.append({
                    'cell_name': cell_name,
                    'feature': feature,
                    'dimension': dim_name,
                    'correlation': metrics['correlation'],
                    'p_value': metrics['p_value'],
                    'significant': metrics['significant']
                })
    
    corr_df = pd.DataFrame(correlation_summary)
    corr_df.to_csv(output_dir / 'correlation_summary.csv', index=False)
    print(f"  ✓ Saved: correlation_summary.csv")
    
    # Create per-patient visualizations
    print(f"\nGenerating per-patient visualizations...")
    
    # 1. Cell density comparison
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    cell_names = [m['cell_name'] for m in all_metadata]
    densities_per_cell = [m['mean_density'] for m in all_metadata]
    
    axes[0].bar(range(len(cell_names)), densities_per_cell, color='steelblue', alpha=0.7, edgecolor='black')
    axes[0].set_xlabel('Cell', fontweight='bold')
    axes[0].set_ylabel('Mean Density', fontweight='bold')
    axes[0].set_title(f'{patient_id} - Track Density per Cell')
    axes[0].set_xticks(range(len(cell_names)))
    axes[0].set_xticklabels(cell_names, rotation=45, ha='right', fontsize=FONT_SIZES['annotation'])
    axes[0].grid(True, alpha=0.3, axis='y')
    
    # 2. Feature distributions across cells
    feature_means_per_cell = {}
    for feature in feature_cols_check:
        feature_means_per_cell[feature] = [
            all_metadata[i]['feature_stats'].get(feature, {}).get('mean', np.nan) 
            for i in range(len(all_metadata))
        ]
    
    # Plot top 3 features
    top_features = feature_cols_check[:3]
    for idx, feature in enumerate(top_features):
        axes[1].plot(range(len(cell_names)), feature_means_per_cell[feature], 
                    marker='o', label=feature, linewidth=2, alpha=0.7)
    
    axes[1].set_xlabel('Cell', fontweight='bold')
    axes[1].set_ylabel('Mean Feature Value', fontweight='bold')
    axes[1].set_title(f'{patient_id} - Feature Values per Cell')
    axes[1].set_xticks(range(len(cell_names)))
    axes[1].set_xticklabels(cell_names, rotation=45, ha='right', fontsize=FONT_SIZES['annotation'])
    axes[1].legend(fontsize=FONT_SIZES['annotation'])
    axes[1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(output_dir / 'patient_cell_metrics.png', dpi=100, bbox_inches='tight', format='png')
    plt.close()
    print(f"  ✓ Saved: patient_cell_metrics.png")
    
    # 3. Feature distribution heatmap across cells
    feature_matrix = np.array([
        [all_metadata[i]['feature_stats'].get(f, {}).get('mean', np.nan) for f in feature_cols_check]
        for i in range(len(all_metadata))
    ])
    
    fig, ax = plt.subplots(figsize=(10, 6))
    im = ax.imshow(feature_matrix.T, aspect='auto', cmap='RdYlBu_r', interpolation='nearest')
    ax.set_xticks(range(len(cell_names)))
    ax.set_xticklabels(cell_names, rotation=45, ha='right', fontsize=FONT_SIZES['annotation'])
    ax.set_yticks(range(len(feature_cols_check)))
    ax.set_yticklabels(feature_cols_check, fontsize=FONT_SIZES['annotation'])
    ax.set_xlabel('Cell', fontweight='bold')
    ax.set_ylabel('Feature', fontweight='bold')
    ax.set_title(f'{patient_id} - Feature Heatmap')
    cbar = plt.colorbar(im, ax=ax)
    cbar.set_label('Mean Value')
    plt.tight_layout()
    plt.savefig(output_dir / 'patient_feature_heatmap.png', dpi=100, bbox_inches='tight', format='png')
    plt.close()
    print(f"  ✓ Saved: patient_feature_heatmap.png")
    
    # 4. Correlation frequency heatmap (which features show spatial correlations)
    if len(corr_df) > 0:
        sig_corrs = corr_df[corr_df['significant']]
        
        # Create matrix of significant correlation frequency
        corr_matrix = np.zeros((len(feature_cols_check), 2))  # 2 dimensions: x, y
        dim_to_idx = {'x': 0, 'y': 1}
        
        for _, row in sig_corrs.iterrows():
            if row['feature'] in feature_cols_check:
                feat_idx = feature_cols_check.index(row['feature'])
                dim_idx = dim_to_idx.get(row['dimension'], 0)
                corr_matrix[feat_idx, dim_idx] += 1
        
        fig, ax = plt.subplots(figsize=(6, 8))
        im = ax.imshow(corr_matrix, aspect='auto', cmap='YlOrRd', interpolation='nearest')
        ax.set_xticks(range(2))
        ax.set_xticklabels(['X Position', 'Y Position'])
        ax.set_yticks(range(len(feature_cols_check)))
        ax.set_yticklabels(feature_cols_check, fontsize=FONT_SIZES['annotation'])
        ax.set_xlabel('Dimension', fontweight='bold')
        ax.set_ylabel('Feature', fontweight='bold')
        ax.set_title(f'{patient_id} - Significant Spatial Correlations')
        
        # Add text annotations
        for i in range(len(feature_cols_check)):
            for j in range(2):
                text = ax.text(j, i, int(corr_matrix[i, j]),
                             ha="center", va="center", color="black", fontsize=FONT_SIZES['tick'])
        
        cbar = plt.colorbar(im, ax=ax)
        cbar.set_label('Frequency')
        plt.tight_layout()
        plt.savefig(output_dir / 'patient_correlation_summary.png', dpi=100, bbox_inches='tight', format='png')
        plt.close()
        print(f"  ✓ Saved: patient_correlation_summary.png")
    
    # Create summary report
    summary_text = f"""
PATIENT SPATIAL FINGERPRINT ANALYSIS - {receptor.upper()}
{'='*80}

Patient: {patient_id}
Analysis Date: {pd.Timestamp.now()}

DATA SUMMARY
{'='*80}
Total cells analyzed: {len(all_metadata)}
Total tracks (across all cells): {sum(m['n_tracks'] for m in all_metadata)}
Feature dimensions: {len(feature_cols_check)}

CELL-LEVEL STATISTICS
{'='*80}
Mean density per cell: {np.mean(all_densities):.2f} ± {np.std(all_densities):.2f}
Min density: {np.min(all_densities):.0f}
Max density: {np.max(all_densities):.0f}

FEATURE STATISTICS (aggregated across cells)
{'='*80}
"""
    
    for _, row in feature_stats_df.iterrows():
        summary_text += f"{row['feature']:20} Mean: {row['mean_across_cells']:10.3f}, Std: {row['std_across_cells']:10.3f}\n"
    
    # Count significant correlations
    sig_corrs = corr_df[corr_df['significant']]
    summary_text += f"\nSIGNIFICANT FEATURE-POSITION CORRELATIONS (p < 0.05)\n"
    summary_text += f"{'='*80}\n"
    summary_text += f"Total significant correlations across cells: {len(sig_corrs)}\n"
    
    if len(sig_corrs) > 0:
        summary_text += "\nMost common significant correlations:\n"
        top_corrs = sig_corrs.groupby('feature').size().sort_values(ascending=False).head(10)
        for feature, count in top_corrs.items():
            summary_text += f"  {feature}: significant in {count} cells\n"
    
    summary_text += f"\n{'='*80}\n"
    
    with open(output_dir / 'analysis_summary.txt', 'w') as f:
        f.write(summary_text)
    
    print(f"  ✓ Saved: analysis_summary.txt")
    print(f"\nPatient analysis complete!")
    
    return {
        'patient_id': patient_id,
        'receptor': receptor,
        'n_cells': successful_cells,
        'n_tracks': sum(m['n_tracks'] for m in all_metadata),
        'cell_metrics': all_metadata,
        'output_dir': output_dir
    }


def create_umap_analysis(receptor, patient_data, output_root, max_points_per_umap=50000):
    """
    Create UMAP visualizations of fingerprint features and density metrics.
    
    Generates:
    1. UMAP on track-level density metrics colored by density
    2. Per-cell summary metrics (mean, median, std) and their UMAP
    3. UMAP directly on individual tracks (if memory permits, with sampling)
    
    Parameters:
    -----------
    receptor : str
        Receptor name
    patient_data : dict
        {patient_dir -> {'densities_kdtree': [], 'densities_kde': [], 'features': {}}}
    output_root : Path
        Root output directory
    max_points_per_umap : int
        Maximum points to include in UMAP (samples if exceeded)
    """
    if not UMAP_AVAILABLE:
        print("  ⚠ UMAP not available, skipping UMAP analysis")
        return
    
    print(f"\n{'='*80}")
    print(f"Creating UMAP analysis for {receptor}...")
    print(f"{'='*80}")
    
    output_dir = output_root / receptor / 'umap_analysis'
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # ========================================================================
    # 1. AGGREGATE DENSITY METRICS PER CELL
    # ========================================================================
    print(f"\nComputing per-cell metrics...")
    
    cell_metrics_list = []
    cell_labels = []
    
    for patient_dir, data in sorted(patient_data.items()):
        densities_kdtree = np.array(data['densities_kdtree'])
        densities_kde = np.array(data['densities_kde'])
        
        # Skip empty cells
        if len(densities_kdtree) == 0:
            continue
        
        # Compute statistics
        metrics_dict = {
            'patient': patient_dir,
            'n_tracks': len(densities_kdtree),
            # KDTree metrics
            'kdtree_mean': np.mean(densities_kdtree),
            'kdtree_median': np.median(densities_kdtree),
            'kdtree_std': np.std(densities_kdtree),
            # KDE metrics
            'kde_mean': np.mean(densities_kde),
            'kde_median': np.median(densities_kde),
            'kde_std': np.std(densities_kde),
        }
        
        # Add per-feature metrics (mean, median, std)
        for feature, values in data['features'].items():
            vals_array = np.array(values)
            valid_vals = vals_array[np.isfinite(vals_array)]
            
            if len(valid_vals) > 0:
                metrics_dict[f'{feature}_mean'] = np.mean(valid_vals)
                metrics_dict[f'{feature}_median'] = np.median(valid_vals)
                metrics_dict[f'{feature}_std'] = np.std(valid_vals)
        
        cell_metrics_list.append(metrics_dict)
        cell_labels.append(f"{patient_dir}")
    
    cell_metrics_df = pd.DataFrame(cell_metrics_list)
    print(f"  ✓ Computed metrics for {len(cell_metrics_df)} cells")
    
    # Save per-cell metrics
    cell_metrics_df.to_csv(output_dir / 'cell_metrics.csv', index=False)
    print(f"  ✓ Saved: cell_metrics.csv")
    
    # ========================================================================
    # 2. UMAP ON PER-CELL METRICS
    # ========================================================================
    print(f"\nCreating UMAP on per-cell metrics...")
    
    # Select numeric columns (skip patient, n_tracks)
    metric_cols = [col for col in cell_metrics_df.columns 
                  if col not in ['patient', 'n_tracks'] and cell_metrics_df[col].dtype in ['float64', 'int64']]
    
    if len(metric_cols) > 1:
        # Prepare data for UMAP
        X_metrics = cell_metrics_df[metric_cols].fillna(0).values
        
        # Standardize
        scaler = StandardScaler()
        X_metrics_scaled = scaler.fit_transform(X_metrics)
        
        # Compute UMAP
        print(f"    Computing UMAP on {X_metrics_scaled.shape[0]} cells x {X_metrics_scaled.shape[1]} metrics...")
        reducer = umap.UMAP(n_components=2, random_state=42, n_neighbors=min(15, len(cell_metrics_df)-1))
        umap_metrics = reducer.fit_transform(X_metrics_scaled)
        
        # Create visualization colored by density
        fig, axes = plt.subplots(1, 2, figsize=(14, 6))
        
        # Panel 1: UMAP colored by KDTree mean density
        scatter1 = axes[0].scatter(umap_metrics[:, 0], umap_metrics[:, 1],
                                  c=cell_metrics_df['kdtree_mean'].values,
                                  cmap='viridis', s=100, alpha=0.7, edgecolors='black', linewidth=1)
        axes[0].set_xlabel('UMAP 1', fontweight='bold')
        axes[0].set_ylabel('UMAP 2', fontweight='bold')
        axes[0].set_title('Per-Cell Metrics UMAP\n(colored by KDTree density)', fontweight='bold')
        cbar1 = plt.colorbar(scatter1, ax=axes[0])
        cbar1.set_label('Mean KDTree\nDensity')
        
        # Panel 2: UMAP colored by KDE mean density
        scatter2 = axes[1].scatter(umap_metrics[:, 0], umap_metrics[:, 1],
                                  c=cell_metrics_df['kde_mean'].values,
                                  cmap='plasma', s=100, alpha=0.7, edgecolors='black', linewidth=1)
        axes[1].set_xlabel('UMAP 1', fontweight='bold')
        axes[1].set_ylabel('UMAP 2', fontweight='bold')
        axes[1].set_title('Per-Cell Metrics UMAP\n(colored by KDE density)', fontweight='bold')
        cbar2 = plt.colorbar(scatter2, ax=axes[1])
        cbar2.set_label('Mean KDE\nDensity')
        
        # Add patient labels
        for idx, label in enumerate(cell_labels):
            axes[0].annotate(label, (umap_metrics[idx, 0], umap_metrics[idx, 1]),
                           fontsize=FONT_SIZES['annotation'], alpha=0.7, ha='center')
        
        plt.tight_layout()
        plt.savefig(output_dir / 'umap_per_cell_metrics.png', dpi=100, bbox_inches='tight', format='png')
        plt.close()
        
        print(f"  ✓ Saved: umap_per_cell_metrics.png")
    
    # ========================================================================
    # 3. AGGREGATE TRACK-LEVEL DATA AND CREATE UMAP
    # ========================================================================
    print(f"\nPreparing track-level data for UMAP...")
    
    all_densities_kdtree = []
    all_densities_kde = []
    all_features_list = []
    all_cells = []
    
    for patient_dir, data in sorted(patient_data.items()):
        densities_kdtree = np.array(data['densities_kdtree'])
        densities_kde = np.array(data['densities_kde'])
        
        if len(densities_kdtree) == 0:
            continue
        
        all_densities_kdtree.extend(densities_kdtree)
        all_densities_kde.extend(densities_kde)
        all_cells.extend([patient_dir] * len(densities_kdtree))
        
        # Collect features
        for feature, values in data['features'].items():
            if feature not in [f[0] for f in all_features_list]:
                all_features_list = [(f, []) for f in data['features'].keys()]
        
        for feature in data['features'].keys():
            values = np.array(data['features'][feature])
            # Pad to match length
            if len(values) < len(densities_kdtree):
                values = np.concatenate([values, [np.nan] * (len(densities_kdtree) - len(values))])
            elif len(values) > len(densities_kdtree):
                values = values[:len(densities_kdtree)]
            
            feature_dict_idx = next((i for i, (f, _) in enumerate(all_features_list) if f == feature), -1)
            if feature_dict_idx >= 0:
                all_features_list[feature_dict_idx][1].extend(values)
    
    all_densities_kdtree = np.array(all_densities_kdtree)
    all_densities_kde = np.array(all_densities_kde)
    all_cells = np.array(all_cells)
    
    print(f"  Total tracks collected: {len(all_densities_kdtree)}")
    
    # Build feature matrix
    feature_cols_track = []
    feature_data = []
    
    for feature, values in all_features_list:
        if len(values) > 0:
            values_array = np.array(values)
            valid_vals = values_array[np.isfinite(values_array)]
            if len(valid_vals) > len(values_array) * 0.1:  # At least 10% valid
                feature_cols_track.append(feature)
                feature_data.append(values_array)
    
    if len(feature_data) > 0:
        X_tracks = np.column_stack(feature_data)
        print(f"  Feature matrix shape: {X_tracks.shape} ({len(feature_cols_track)} features)")
        
        # Check if we need to sample
        if X_tracks.shape[0] > max_points_per_umap:
            print(f"  ⚠ Too many points ({X_tracks.shape[0]}), sampling to {max_points_per_umap}...")
            sample_indices = np.random.choice(X_tracks.shape[0], max_points_per_umap, replace=False)
            X_tracks = X_tracks[sample_indices]
            all_densities_kdtree = all_densities_kdtree[sample_indices]
            all_densities_kde = all_densities_kde[sample_indices]
            all_cells = all_cells[sample_indices]
        
        # Standardize
        print(f"  Standardizing and computing UMAP...")
        X_tracks_scaled = StandardScaler().fit_transform(X_tracks)
        
        # Compute UMAP with adjusted parameters for large datasets
        n_neighbors = min(15, max(3, X_tracks.shape[0] // 100))
        reducer = umap.UMAP(n_components=2, random_state=42, n_neighbors=n_neighbors, min_dist=0.1)
        umap_tracks = reducer.fit_transform(X_tracks_scaled)
        
        print(f"  ✓ UMAP computed")
        
        # Create visualizations
        fig, axes = plt.subplots(2, 2, figsize=(14, 12))
        
        # Panel 1: UMAP colored by KDTree density
        scatter1 = axes[0, 0].scatter(umap_tracks[:, 0], umap_tracks[:, 1],
                                     c=all_densities_kdtree, cmap='viridis', s=20, alpha=0.6, edgecolors='none')
        axes[0, 0].set_xlabel('UMAP 1', fontweight='bold')
        axes[0, 0].set_ylabel('UMAP 2', fontweight='bold')
        axes[0, 0].set_title('Track-Level UMAP\n(colored by KDTree density)', fontweight='bold')
        cbar1 = plt.colorbar(scatter1, ax=axes[0, 0])
        cbar1.set_label('KDTree Density')
        
        # Panel 2: UMAP colored by KDE density
        scatter2 = axes[0, 1].scatter(umap_tracks[:, 0], umap_tracks[:, 1],
                                     c=all_densities_kde, cmap='plasma', s=20, alpha=0.6, edgecolors='none')
        axes[0, 1].set_xlabel('UMAP 1', fontweight='bold')
        axes[0, 1].set_ylabel('UMAP 2', fontweight='bold')
        axes[0, 1].set_title('Track-Level UMAP\n(colored by KDE density)', fontweight='bold')
        cbar2 = plt.colorbar(scatter2, ax=axes[0, 1])
        cbar2.set_label('KDE Density')
        
        # Panel 3: UMAP colored by patient
        unique_patients = np.unique(all_cells)
        colors = plt.cm.tab20(np.linspace(0, 1, len(unique_patients)))
        patient_to_color = {p: colors[i] for i, p in enumerate(unique_patients)}
        
        for patient in unique_patients:
            mask = all_cells == patient
            axes[1, 0].scatter(umap_tracks[mask, 0], umap_tracks[mask, 1],
                             label=patient, s=20, alpha=0.6, edgecolors='none')
        
        axes[1, 0].set_xlabel('UMAP 1', fontweight='bold')
        axes[1, 0].set_ylabel('UMAP 2', fontweight='bold')
        axes[1, 0].set_title('Track-Level UMAP\n(colored by patient)', fontweight='bold')
        axes[1, 0].legend(fontsize=FONT_SIZES['annotation'], loc='best')
        
        # Panel 4: Feature importance (average absolute contribution)
        # For simplicity, show density statistics
        axes[1, 1].axis('off')
        
        stats_text = f"""TRACK-LEVEL UMAP STATISTICS
{'='*50}

Total tracks: {len(all_densities_kdtree):,}
Features used: {len(feature_cols_track)}
Patients: {len(unique_patients)}

KDTree Density:
  Mean: {np.mean(all_densities_kdtree):.2f}
  Median: {np.median(all_densities_kdtree):.2f}
  Std: {np.std(all_densities_kdtree):.2f}

KDE Density:
  Mean: {np.mean(all_densities_kde):.2f}
  Median: {np.median(all_densities_kde):.2f}
  Std: {np.std(all_densities_kde):.2f}

Features included:
"""
        for feat in feature_cols_track[:10]:
            stats_text += f"  • {feat}\n"
        if len(feature_cols_track) > 10:
            stats_text += f"  ... and {len(feature_cols_track)-10} more\n"
        
        axes[1, 1].text(0.05, 0.95, stats_text, transform=axes[1, 1].transAxes,
                       fontsize=FONT_SIZES['annotation'], verticalalignment='top', family='monospace',
                       bbox=dict(boxstyle='round', facecolor='lightyellow', alpha=0.8))
        
        plt.tight_layout()
        plt.savefig(output_dir / 'umap_track_level.png', dpi=100, bbox_inches='tight', format='png')
        plt.close()
        
        print(f"  ✓ Saved: umap_track_level.png")
        
        # Create density distribution comparison
        fig, axes = plt.subplots(1, 2, figsize=(12, 5))
        
        # KDTree density distribution
        axes[0].hist(all_densities_kdtree, bins=50, alpha=0.7, color='steelblue', edgecolor='black')
        axes[0].set_xlabel('KDTree Density', fontweight='bold')
        axes[0].set_ylabel('Count', fontweight='bold')
        axes[0].set_title('KDTree Density Distribution\n(across all tracks)', fontweight='bold')
        axes[0].grid(True, alpha=0.3)
        
        # KDE density distribution
        axes[1].hist(all_densities_kde, bins=50, alpha=0.7, color='coral', edgecolor='black')
        axes[1].set_xlabel('KDE Density', fontweight='bold')
        axes[1].set_ylabel('Count', fontweight='bold')
        axes[1].set_title('KDE Density Distribution\n(across all tracks)', fontweight='bold')
        axes[1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(output_dir / 'density_distributions.png', dpi=100, bbox_inches='tight', format='png')
        plt.close()
        
        print(f"  ✓ Saved: density_distributions.png")
    
    print(f"\n✓ UMAP analysis complete!")
    return output_dir


def create_global_density_vs_features_plots(receptor, patient_data, output_root):
    """
    Create global visualizations similar to per-patient figures, aggregating across all patients.
    
    Creates density vs features scatter plots for both KDTree and KDE methods,
    showing patterns across all cells combined.
    
    Parameters:
    -----------
    receptor : str
        Receptor name
    patient_data : dict
        {patient_dir -> {'densities_kdtree': [], 'densities_kde': [], 'features': {}}}
    output_root : Path
        Root output directory
    """
    print(f"\n{'='*80}")
    print(f"Creating global density vs features visualizations...")
    print(f"{'='*80}")
    
    output_dir = output_root / receptor / 'global_analysis'
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Aggregate data across ALL patients
    all_densities_kdtree = []
    all_densities_kde = []
    all_features = {}
    all_patients = []
    
    for patient_dir, data in patient_data.items():
        all_densities_kdtree.extend(data['densities_kdtree'])
        all_densities_kde.extend(data['densities_kde'])
        all_patients.extend([patient_dir] * len(data['densities_kdtree']))
        
        for feature, values in data['features'].items():
            if feature not in all_features:
                all_features[feature] = []
            all_features[feature].extend(values)
    
    all_densities_kdtree = np.array(all_densities_kdtree)
    all_densities_kde = np.array(all_densities_kde)
    all_patients = np.array(all_patients)
    
    # Get unique patients and assign colors
    unique_patients = sorted(set(patient_data.keys()))
    patient_colors = {p: plt.cm.tab10(i % 10) for i, p in enumerate(unique_patients)}
    patient_colors_array = np.array([patient_colors[p] for p in all_patients])
    
    # Filter features (remove all-zero or all-NaN)
    available_features = []
    for feature, values in all_features.items():
        vals_array = np.array(values)
        if len(vals_array) == 0 or np.all(np.isnan(vals_array)):
            continue
        finite_vals = vals_array[np.isfinite(vals_array)]
        if len(finite_vals) > 0 and np.std(finite_vals) > 0:
            available_features.append(feature)
    
    print(f"  Total tracks across all patients: {len(all_densities_kdtree)}")
    print(f"  Unique patients: {len(unique_patients)}")
    print(f"  Valid features: {len(available_features)}")
    
    # Create plots for BOTH methods
    for method_name, density_array in [('KDTree', all_densities_kdtree), ('KDE', all_densities_kde)]:
        print(f"\n  Creating {method_name} global plots ({len(available_features)} features)...")
        
        # Grid layout
        n_cols = 4
        n_rows = (len(available_features) + n_cols - 1) // n_cols
        
        fig, axes = plt.subplots(n_rows, n_cols, figsize=(16, 4*n_rows))
        if n_rows == 1:
            axes = axes.reshape(1, -1)
        axes = axes.flatten()
        
        correlations = []
        
        for ax_idx, feature in enumerate(available_features):
            ax = axes[ax_idx]
            
            # Ensure both arrays have the same length
            feature_values = np.array(all_features[feature])
            
            # Truncate to shorter length
            min_length = min(len(feature_values), len(density_array))
            feature_values = feature_values[:min_length]
            density_array_trimmed = density_array[:min_length]
            
            # Remove NaN values
            valid_mask = np.isfinite(feature_values) & np.isfinite(density_array_trimmed)
            if np.sum(valid_mask) < 2:
                ax.set_visible(False)
                continue
            
            valid_densities = density_array_trimmed[valid_mask]
            valid_features = feature_values[valid_mask]
            valid_patients = all_patients[:min_length][valid_mask]
            
            # Create scatter plot with patient colors
            for patient in unique_patients:
                patient_mask = valid_patients == patient
                ax.scatter(valid_densities[patient_mask], valid_features[patient_mask], 
                          s=30, alpha=0.5, label=patient, color=patient_colors[patient],
                          edgecolors='none')
            
            # Add trend line across all data
            if len(valid_densities) > 2:
                z = np.polyfit(valid_densities, valid_features, 1)
                p = np.poly1d(z)
                x_line = np.linspace(valid_densities.min(), valid_densities.max(), 50)
                ax.plot(x_line, p(x_line), "k--", linewidth=2, alpha=0.8, label='Trend')
            
            ax.set_xlabel(f'{method_name} Density', fontsize=FONT_SIZES['annotation'], fontweight='bold')
            ax.set_ylabel(feature, fontsize=FONT_SIZES['annotation'], fontweight='bold')
            ax.set_title(feature, fontsize=FONT_SIZES['tick'], fontweight='bold')
            ax.grid(True, alpha=0.2)
            
            # Compute correlation
            corr, p_value = stats.spearmanr(valid_densities, valid_features)
            sig = "*" if p_value < 0.05 else ""
            
            ax.text(0.98, 0.05, f'r={corr:.2f}{sig}\np={p_value:.2e}',
                   transform=ax.transAxes, fontsize=FONT_SIZES['annotation'], verticalalignment='bottom',
                   horizontalalignment='right',
                   bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.7))
            
            correlations.append({'feature': feature, 'correlation': corr, 'p_value': p_value, 'significant': p_value < 0.05})
        
        # Hide unused subplots
        for ax_idx in range(len(available_features), len(axes)):
            axes[ax_idx].set_visible(False)
        
        # Add legend (only on first visible axis)
        handles, labels = axes[0].get_legend_handles_labels()
        fig.legend(handles, labels, loc='upper center', ncol=min(len(unique_patients), 5), 
                  bbox_to_anchor=(0.5, -0.02), fontsize=FONT_SIZES['annotation'])
        
        plt.tight_layout(rect=[0, 0.03, 1, 1])
        plt.savefig(output_dir / f'global_density_vs_features_{method_name.lower()}.png', 
                   format='png', dpi=100, bbox_inches='tight')
        plt.close()
        
        print(f"    ✓ Saved: global_density_vs_features_{method_name.lower()}.png")
        
        # Save correlation summary
        corr_df = pd.DataFrame(correlations).sort_values('p_value')
        sig_corrs = corr_df[corr_df['significant']]
        
        summary_text = f"""
GLOBAL DENSITY VS FEATURES - {method_name.upper()}
{'='*80}
Receptor: {receptor}
Total tracks: {len(valid_densities)}
Patients: {', '.join(unique_patients)}
Features analyzed: {len(available_features)}

DENSITY STATISTICS
{'='*80}
Mean: {np.mean(density_array):.2f}
Std: {np.std(density_array):.2f}
Min: {np.min(density_array):.0f}
Max: {np.max(density_array):.0f}

FEATURE STATISTICS
{'='*80}
"""
        for feature in available_features:
            vals = np.array(all_features[feature])
            valid_vals = vals[np.isfinite(vals)]
            if len(valid_vals) > 0:
                summary_text += f"{feature:20} Mean: {np.mean(valid_vals):10.3f}, Std: {np.std(valid_vals):10.3f}\n"
        
        summary_text += f"\nSIGNIFICANT CORRELATIONS (p < 0.05)\n"
        summary_text += f"{'='*80}\n"
        summary_text += f"Total significant: {len(sig_corrs)}\n\n"
        
        for _, row in sig_corrs.head(20).iterrows():
            summary_text += f"{row['feature']:20} r={row['correlation']:7.3f}, p={row['p_value']:.2e}\n"
        
        with open(output_dir / f'summary_{method_name.lower()}.txt', 'w') as f:
            f.write(summary_text)
        
        print(f"    ✓ Saved: summary_{method_name.lower()}.txt")
    
    # Create comparison plot: KDTree vs KDE density correlation
    if len(all_densities_kdtree) > 10:
        print(f"\n  Creating KDTree vs KDE comparison...")
        fig, ax = plt.subplots(figsize=(10, 8))
        
        # Scatter plot with patient colors
        for patient in unique_patients:
            patient_mask = all_patients == patient
            ax.scatter(all_densities_kdtree[patient_mask], all_densities_kde[patient_mask],
                      s=30, alpha=0.5, label=patient, color=patient_colors[patient],
                      edgecolors='none')
        
        # Add diagonal line
        lims = [
            np.min([ax.get_xlim(), ax.get_ylim()]),
            np.max([ax.get_xlim(), ax.get_ylim()]),
        ]
        ax.plot(lims, lims, 'k--', alpha=0.3, zorder=0, linewidth=2, label='Perfect agreement')
        
        # Compute correlation
        corr, p_value = stats.spearmanr(all_densities_kdtree, all_densities_kde)
        
        ax.set_xlabel('KDTree Density', fontsize=FONT_SIZES['label'], fontweight='bold')
        ax.set_ylabel('KDE Density', fontsize=FONT_SIZES['label'], fontweight='bold')
        ax.set_title(f'Density Method Comparison (r={corr:.3f}, p={p_value:.2e})', fontsize=FONT_SIZES['tick'], fontweight='bold')
        ax.legend(loc='best', fontsize=FONT_SIZES['annotation'])
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(output_dir / 'density_method_comparison.png', format='png', dpi=100, bbox_inches='tight')
        plt.close()
        
        print(f"    ✓ Saved: density_method_comparison.png")
    
    print(f"\n  ✓ Global analysis complete!")
    return output_dir


def aggregate_receptor_analysis(receptor, fingerprint_root, raw_data_root, output_root):
    """
    Analyze each cell individually across all patients, then aggregate metrics globally.
    
    This computes per-cell metrics for each patient/cell combination, then aggregates
    for global patterns while preserving which patient each cell comes from.
    
    Parameters:
    -----------
    receptor : str
        Receptor name (e.g., 'FLT', 'Tala', 'TIM', 'Vada')
    fingerprint_root : Path
        Root directory for fingerprint files
    raw_data_root : Path
        Root directory for raw tracking data
    output_root : Path
        Root directory for output
    """
    print(f"\n{'='*80}")
    print(f"GLOBAL ANALYSIS FOR RECEPTOR: {receptor}")
    print(f"{'='*80}")
    
    # Find all fingerprint files for this receptor
    receptor_fingerprints = list(fingerprint_root.glob(f"{receptor}/**/*_all_tracks_features.csv"))
    
    if len(receptor_fingerprints) == 0:
        print(f"No fingerprint files found for receptor {receptor}")
        return None
    
    print(f"Found {len(receptor_fingerprints)} cells for {receptor}")
    
    # Analyze each cell and collect metrics
    all_cell_metrics = []  # Store cell-level metrics with patient info
    patient_density_summary = {}  # Track density per patient
    
    successful_files = 0
    failed_files = 0
    
    for fingerprint_csv in receptor_fingerprints:
        # Extract patient and cell from directory structure
        cell_dir = fingerprint_csv.parent.name
        patient_dir = fingerprint_csv.parent.parent.name
        
        patient_id = patient_dir
        
        # Build raw CSV path
        raw_csv = raw_data_root / patient_id / receptor / f"{cell_dir}.csv"
        
        if not raw_csv.exists():
            print(f"  ✗ Raw CSV not found: {raw_csv}")
            failed_files += 1
            continue
        
        try:
            # Load data for THIS CELL
            raw_tracks, _ = load_raw_tracking_data(raw_csv)
            fingerprints_df = load_fingerprint_features(fingerprint_csv)
            
            if raw_tracks is None or fingerprints_df is None:
                failed_files += 1
                continue
            
            # Get track IDs and filter to >2 points
            track_ids = sorted(raw_tracks.keys())
            valid_tracks = [tid for tid in track_ids if len(raw_tracks[tid]) > 2]
            
            if len(valid_tracks) == 0:
                print(f"  ✗ No valid tracks in {patient_id}/{cell_dir}")
                failed_files += 1
                continue
            
            # Compute spatial metrics FOR THIS CELL ONLY
            valid_tracks_dict = {tid: raw_tracks[tid] for tid in valid_tracks}
            centroids_dict = compute_track_centroids(valid_tracks_dict)
            centroids = np.array([centroids_dict[tid] for tid in valid_tracks])
            densities = compute_spatial_density(centroids, radius=DENSITY_RADIUS)
            
            # Get feature columns
            feature_cols = [f for f in FP_NAMES[:12] if f in fingerprints_df.columns]
            matched_fingerprints = fingerprints_df[feature_cols].iloc[:len(valid_tracks)].copy()
            
            # Analyze correlations WITHIN THIS CELL
            correlation_results = analyze_feature_by_position_matched(
                centroids, 
                matched_fingerprints, 
                feature_cols
            )
            
            # Store cell-level metrics
            cell_metrics = {
                'patient_id': patient_id,
                'cell_name': cell_dir,
                'n_tracks': len(valid_tracks),
                'mean_density': densities.mean(),
                'std_density': densities.std(),
                'feature_stats': {},
                'correlations': correlation_results
            }
            
            # Collect feature statistics for this cell
            for feature in feature_cols:
                if feature in matched_fingerprints.columns:
                    values = matched_fingerprints[feature].dropna()
                    cell_metrics['feature_stats'][feature] = {
                        'mean': values.mean(),
                        'std': values.std(),
                        'median': values.median()
                    }
            
            all_cell_metrics.append(cell_metrics)
            
            # Track density per patient
            if patient_id not in patient_density_summary:
                patient_density_summary[patient_id] = []
            patient_density_summary[patient_id].append(densities.mean())
            
            successful_files += 1
            print(f"  ✓ {patient_id}/{cell_dir}: {len(valid_tracks)} tracks, density={densities.mean():.2f}±{densities.std():.2f}")
            
        except Exception as e:
            print(f"  ✗ Error processing {patient_id}/{cell_dir}: {e}")
            failed_files += 1
            continue
    
    if len(all_cell_metrics) == 0:
        print(f"No valid data found for {receptor}")
        return None
    
    print(f"\nGlobal analysis for {receptor}:")
    print(f"  Total cells: {successful_files}")
    print(f"  Failed cells: {failed_files}")
    print(f"  Total tracks: {sum(m['n_tracks'] for m in all_cell_metrics)}")
    
    # Create output directory
    output_dir = output_root / receptor / "global_analysis"
    output_dir.mkdir(parents=True, exist_ok=True)
    
    print(f"\nSaving global metrics...")
    
    # 1. Save cell-level summary
    cell_summary_list = []
    for cell_metrics in all_cell_metrics:
        cell_summary_list.append({
            'patient_id': cell_metrics['patient_id'],
            'cell_name': cell_metrics['cell_name'],
            'n_tracks': cell_metrics['n_tracks'],
            'mean_density': cell_metrics['mean_density'],
            'std_density': cell_metrics['std_density']
        })
    
    cell_summary_df = pd.DataFrame(cell_summary_list)
    cell_summary_df.to_csv(output_dir / 'all_cells_metrics.csv', index=False)
    print(f"  ✓ Saved: all_cells_metrics.csv")
    
    # 2. Aggregate feature statistics across ALL cells
    if len(all_cell_metrics) > 0:
        feature_cols_check = list(all_cell_metrics[0]['feature_stats'].keys())
    else:
        feature_cols_check = []
    
    aggregated_feature_stats = []
    for feature in feature_cols_check:
        all_values = []
        for cell_metrics in all_cell_metrics:
            if feature in cell_metrics['feature_stats']:
                all_values.append(cell_metrics['feature_stats'][feature]['mean'])
        
        if all_values:
            aggregated_feature_stats.append({
                'feature': feature,
                'mean_across_all': np.mean(all_values),
                'std_across_all': np.std(all_values),
                'n_cells': len(all_values)
            })
    
    feature_stats_df = pd.DataFrame(aggregated_feature_stats)
    feature_stats_df.to_csv(output_dir / 'feature_statistics_global.csv', index=False)
    print(f"  ✓ Saved: feature_statistics_global.csv")
    
    # 3. Aggregate correlation patterns
    correlation_summary = []
    for cell_metrics in all_cell_metrics:
        cell_name = cell_metrics['cell_name']
        patient_id = cell_metrics['patient_id']
        cell_corrs = cell_metrics['correlations']
        for dim_name, correlations in cell_corrs.items():
            for feature, metrics in correlations.items():
                correlation_summary.append({
                    'patient_id': patient_id,
                    'cell_name': cell_name,
                    'feature': feature,
                    'dimension': dim_name,
                    'correlation': metrics['correlation'],
                    'p_value': metrics['p_value'],
                    'significant': metrics['significant']
                })
    
    corr_df = pd.DataFrame(correlation_summary)
    corr_df.to_csv(output_dir / 'correlation_summary_global.csv', index=False)
    print(f"  ✓ Saved: correlation_summary_global.csv")
    
    # Create global visualizations
    print(f"\nGenerating global visualizations...")
    
    # 1. Density comparison across patients
    patients = sorted(patient_density_summary.keys())
    fig, ax = plt.subplots(figsize=(10, 5))
    
    positions = []
    densities_all = []
    colors_all = []
    color_map = plt.cm.tab20(np.linspace(0, 1, len(patients)))
    
    for idx, patient in enumerate(patients):
        densities_patient = patient_density_summary[patient]
        densities_all.extend(densities_patient)
        positions.extend([idx] * len(densities_patient))
        colors_all.extend([color_map[idx]] * len(densities_patient))
    
    ax.scatter(positions, densities_all, c=colors_all, s=100, alpha=0.6, edgecolors='black', linewidth=0.5)
    ax.set_xticks(range(len(patients)))
    ax.set_xticklabels(patients, rotation=45, ha='right')
    ax.set_ylabel('Mean Density (per cell)', fontweight='bold')
    ax.set_xlabel('Patient', fontweight='bold')
    ax.set_title(f'{receptor} - Track Density Distribution Across Patients')
    ax.grid(True, alpha=0.3, axis='y')
    
    plt.tight_layout()
    plt.savefig(output_dir / 'global_density_by_patient.png', dpi=100, bbox_inches='tight', format='png')
    plt.close('all')
    import gc; gc.collect()
    print(f"  ✓ Saved: global_density_by_patient.png")
    
    # 2. Feature statistics box plot
    if len(feature_cols_check) > 0:
        fig, axes = plt.subplots(2, 3, figsize=(12, 8))
        axes = axes.flatten()
        
        for ax_idx, feature in enumerate(feature_cols_check[:6]):
            feature_data_by_patient = {patient: [] for patient in patients}
            
            for cell_metrics in all_cell_metrics:
                if feature in cell_metrics['feature_stats']:
                    feature_data_by_patient[cell_metrics['patient_id']].append(
                        cell_metrics['feature_stats'][feature]['mean']
                    )
            
            data_to_plot = [feature_data_by_patient[p] for p in patients]
            axes[ax_idx].boxplot(data_to_plot, labels=patients)
            axes[ax_idx].set_xticklabels(patients, rotation=45, ha='right', fontsize=FONT_SIZES['annotation'])
            axes[ax_idx].set_ylabel('Mean Value', fontweight='bold')
            axes[ax_idx].set_title(feature, fontweight='bold')
            axes[ax_idx].grid(True, alpha=0.3, axis='y')
        
        plt.tight_layout()
        plt.savefig(output_dir / 'global_feature_distributions.png', dpi=100, bbox_inches='tight', format='png')
        plt.close('all')
        import gc; gc.collect()
        print(f"  ✓ Saved: global_feature_distributions.png")
    
    # 3. Correlation frequency heatmap
    if len(corr_df) > 0:
        sig_corrs = corr_df[corr_df['significant']]
        
        # Count significant correlations per feature
        corr_counts = sig_corrs.groupby(['feature', 'dimension']).size().reset_index(name='count')
        
        # Create pivot table
        corr_pivot = corr_counts.pivot(index='feature', columns='dimension', values='count').fillna(0)
        
        if not corr_pivot.empty:
            fig, ax = plt.subplots(figsize=(8, 10))
            im = ax.imshow(corr_pivot.values, aspect='auto', cmap='YlOrRd', interpolation='nearest')
            ax.set_xticks(range(len(corr_pivot.columns)))
            ax.set_xticklabels(corr_pivot.columns)
            ax.set_yticks(range(len(corr_pivot.index)))
            ax.set_yticklabels(corr_pivot.index, fontsize=FONT_SIZES['annotation'])
            ax.set_xlabel('Dimension', fontweight='bold')
            ax.set_ylabel('Feature', fontweight='bold')
            ax.set_title(f'{receptor} - Significant Spatial Correlations (Global)')
            
            # Add text annotations
            for i in range(len(corr_pivot.index)):
                for j in range(len(corr_pivot.columns)):
                    text = ax.text(j, i, int(corr_pivot.values[i, j]),
                                 ha="center", va="center", color="black", fontsize=FONT_SIZES['label'], fontweight='bold')
            
            cbar = plt.colorbar(im, ax=ax)
            cbar.set_label('Frequency')
            plt.tight_layout()
            plt.savefig(output_dir / 'global_correlation_heatmap.png', dpi=100, bbox_inches='tight', format='png')
            plt.close()
            print(f"  ✓ Saved: global_correlation_heatmap.png")
    
    # 4. Global density vs features scatter plots (aggregate across all cells)
    print(f"\nCreating global density vs features scatter plots (all cells combined)...")
    
    # Collect all densities and features from all cells
    all_global_densities = []
    all_global_features = {feature: [] for feature in feature_cols_check}
    
    for cell_metrics in all_cell_metrics:
        n_tracks = cell_metrics['n_tracks']
        mean_density = cell_metrics['mean_density']
        
        # Add this cell's mean density repeated for each feature value
        for feature in feature_cols_check:
            if feature in cell_metrics['feature_stats']:
                feature_mean = cell_metrics['feature_stats'][feature]['mean']
                all_global_densities.append(mean_density)
                all_global_features[feature].append(feature_mean)
    
    # Create scatter plots if we have data
    if len(all_global_densities) > 0:
        # Filter features that have data
        available_features = [f for f in feature_cols_check if len(all_global_features[f]) > 0]
        
        # Calculate grid dimensions
        n_features = len(available_features)
        n_cols = 4
        n_rows = int(np.ceil(n_features / n_cols))
        
        fig, axes = plt.subplots(n_rows, n_cols, figsize=(18, 5*n_rows))
        if n_rows == 1:
            axes = axes.reshape(1, -1)
        axes = axes.flatten()
        
        for ax_idx, feature in enumerate(available_features):
            ax = axes[ax_idx]
            
            feature_values = np.array(all_global_features[feature])
            densities = np.array(all_global_densities[:len(feature_values)])
            
            # Remove NaN values
            valid_mask = np.isfinite(feature_values) & np.isfinite(densities)
            if np.sum(valid_mask) < 2:
                ax.set_visible(False)
                continue
            
            valid_densities = densities[valid_mask]
            valid_features = feature_values[valid_mask]
            
            # Create scatter plot
            scatter = ax.scatter(valid_densities, valid_features, s=30, alpha=0.5,
                               edgecolors='none', c=valid_features, cmap='viridis')
            
            # Add trend line
            if len(valid_densities) > 2:
                z = np.polyfit(valid_densities, valid_features, 1)
                p = np.poly1d(z)
                x_line = np.linspace(valid_densities.min(), valid_densities.max(), 100)
                ax.plot(x_line, p(x_line), "r--", linewidth=2, alpha=0.8, label='Trend line')
            
            ax.set_xlabel('Mean Cell Density', fontsize=FONT_SIZES['annotation'], fontweight='bold')
            ax.set_ylabel(feature, fontsize=FONT_SIZES['annotation'], fontweight='bold')
            ax.set_title(feature, fontsize=FONT_SIZES['tick'], fontweight='bold')
            ax.grid(True, alpha=0.2)
            
            # Compute correlation
            corr, p_value = stats.spearmanr(valid_densities, valid_features)
            sig = "✓*" if p_value < 0.05 else ""
            
            # Add correlation info as text box
            ax.text(0.98, 0.05, f'r={corr:.2f}\np={p_value:.2e}{sig}',
                   transform=ax.transAxes, fontsize=FONT_SIZES['annotation'], verticalalignment='bottom',
                   horizontalalignment='right',
               bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.7))        # Hide unused subplots
        for ax_idx in range(len(available_features), len(axes)):
            axes[ax_idx].set_visible(False)
        
        plt.tight_layout()
        plt.savefig(output_dir / 'global_density_vs_features_scatter.png', format='png', dpi=100, bbox_inches='tight')
        plt.close()
        
        print(f"  ✓ Saved: global_density_vs_features_scatter.png ({len(available_features)} features)")
        print(f"    Analysis across all {len(all_cell_metrics)} cells combined")
    
    # Create summary report
    summary_text = f"""
GLOBAL SPATIAL FINGERPRINT ANALYSIS - {receptor.upper()}
{'='*80}

Analysis Date: {pd.Timestamp.now()}

GLOBAL SUMMARY
{'='*80}
Total cells analyzed: {len(all_cell_metrics)}
Total patients: {len(patients)}
Total files processed: {successful_files + failed_files}
Successful: {successful_files}
Failed: {failed_files}
Feature dimensions: {len(feature_cols_check)}
Total tracks (across all cells): {sum(m['n_tracks'] for m in all_cell_metrics)}

PATIENTS: {', '.join(patients)}

DENSITY STATISTICS (across all cells)
{'='*80}
"""
    
    all_densities = [m['mean_density'] for m in all_cell_metrics]
    summary_text += f"Mean density: {np.mean(all_densities):.2f} ± {np.std(all_densities):.2f}\n"
    summary_text += f"Min density: {np.min(all_densities):.0f}\n"
    summary_text += f"Max density: {np.max(all_densities):.0f}\n"
    
    summary_text += f"\nDensity by patient:\n"
    for patient in patients:
        patient_densities = patient_density_summary[patient]
        summary_text += f"  {patient}: {np.mean(patient_densities):.2f} ± {np.std(patient_densities):.2f}\n"
    
    summary_text += f"\nFEATURE STATISTICS (aggregated across all cells)\n"
    summary_text += f"{'='*80}\n"
    
    for _, row in feature_stats_df.iterrows():
        summary_text += f"{row['feature']:20} Mean: {row['mean_across_all']:10.3f}, Std: {row['std_across_all']:10.3f}\n"
    
    # Count significant correlations
    sig_corrs = corr_df[corr_df['significant']]
    summary_text += f"\nSIGNIFICANT FEATURE-POSITION CORRELATIONS (p < 0.05)\n"
    summary_text += f"{'='*80}\n"
    summary_text += f"Total significant correlations: {len(sig_corrs)}\n"
    
    if len(sig_corrs) > 0:
        summary_text += "\nMost common significant correlations:\n"
        top_corrs = sig_corrs.groupby('feature').size().sort_values(ascending=False).head(10)
        for feature, count in top_corrs.items():
            summary_text += f"  {feature}: significant in {count} cells\n"
    
    summary_text += f"\n{'='*80}\n"
    
    with open(output_dir / 'analysis_summary.txt', 'w') as f:
        f.write(summary_text)
    
    print(f"  ✓ Saved: analysis_summary.txt")
    print(f"\nGlobal analysis complete for {receptor}!")
    
    return output_dir

if __name__ == "__main__":
    # Per-patient density vs features analysis with BOTH KDTree and KDE methods
    from utils.config import data_input, leukemia_split_results, output_spatial

    # Base directories
    RAW_DATA_ROOT = data_input() / 'Leukemia'
    FINGERPRINT_ROOT = leukemia_split_results()
    OUTPUT_ROOT = output_spatial() / 'global_only'

    # Create output directory
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    
    # Get first receptor from Leukemia_split root
    receptors = sorted([d.name for d in FINGERPRINT_ROOT.iterdir() if d.is_dir() and d.name not in ['Analysis']])
    if not receptors:
        print("✗ No receptors found in fingerprint root!")
        exit(1)
    
    first_receptor = receptors[0]
    
    print(f"\n{'='*80}")
    print(f"PER-PATIENT DENSITY VS FEATURES ANALYSIS (KDTREE + KDE)")
    print(f"{'='*80}")
    print(f"Processing receptor: {first_receptor}")
    print(f"Fingerprint root: {FINGERPRINT_ROOT}")
    print(f"Raw data root: {RAW_DATA_ROOT}")
    print(f"Output root: {OUTPUT_ROOT}")
    print(f"{'='*80}\n")
    
    try:
        # Find all fingerprint files for this receptor: FINGERPRINT_ROOT/RECEPTOR/**/*_all_tracks_features.csv
        receptor_fingerprints = list((FINGERPRINT_ROOT / first_receptor).glob("**/*_all_tracks_features.csv"))
        print(f"Found {len(receptor_fingerprints)} cells to analyze")
        
        if len(receptor_fingerprints) == 0:
            print("✗ No fingerprint files found!")
            print(f"  Searched: {FINGERPRINT_ROOT / first_receptor}")
            exit(1)
        
        # Group by patient
        patient_data = {}  # patient_dir -> {'positions_3d': [], 'densities_kdtree': [], 'features': {feature: []} }
        
        # Process each cell - ONLY collect density and features, no visualization
        for cell_idx, fingerprint_csv in enumerate(receptor_fingerprints, 1):
            try:
                # Extract patient and cell from path
                # Path structure: RECEPTOR/PATIENT/CELL/file.csv
                parts = fingerprint_csv.relative_to(FINGERPRINT_ROOT / first_receptor).parts
                patient_dir = parts[0]
                cell_dir = parts[1] if len(parts) > 2 else parts[0]
                
                # Build raw CSV path: RAW_DATA_ROOT/PATIENT/RECEPTOR/CELL.csv
                cell_basename = fingerprint_csv.stem.replace('_all_tracks_features', '')
                raw_csv = RAW_DATA_ROOT / patient_dir / first_receptor / f"{cell_basename}.csv"
                
                if not raw_csv.exists():
                    continue
                
                print(f"  [{cell_idx}/{len(receptor_fingerprints)}] {patient_dir}/{cell_dir}...", end=" ", flush=True)
                
                # Load data ONLY - no analysis
                raw_tracks, _ = load_raw_tracking_data(raw_csv)
                fingerprints_df = load_fingerprint_features(fingerprint_csv)
                
                if raw_tracks is None or fingerprints_df is None:
                    print("✗ (load failed)")
                    continue
                
                # Get track IDs and filter to >2 points
                track_ids = sorted(raw_tracks.keys())
                valid_tracks = [tid for tid in track_ids if len(raw_tracks[tid]) > 2]
                
                if len(valid_tracks) == 0:
                    print("✗ (no valid tracks)")
                    continue
                
                # Compute spatial metrics FOR THIS CELL ONLY
                valid_tracks_dict = {tid: raw_tracks[tid] for tid in valid_tracks}
                centroids_dict = compute_track_centroids(valid_tracks_dict)
                centroids = np.array([centroids_dict[tid] for tid in valid_tracks])
                
                # Compute BOTH density methods
                try:
                    densities_kdtree = compute_spatial_density(centroids, radius=DENSITY_RADIUS)
                    
                    # KDE: compute on 2D positions and evaluate
                    kde_func = compute_kde_density(centroids[:, :2], bandwidth=KDE_BANDWIDTH)
                    if kde_func is not None:
                        # Evaluate KDE at the positions
                        densities_kde_2d = kde_func(centroids[:, :2].T)
                    else:
                        densities_kde_2d = np.zeros(len(centroids))
                except Exception as kde_error:
                    print(f"\n    ⚠ KDE error: {kde_error}")
                    densities_kde_2d = np.zeros(len(centroids))
                
                # Get ALL feature columns from fingerprint file
                feature_cols = [f for f in fingerprints_df.columns if f != 'TrackID']
                matched_fingerprints = fingerprints_df[feature_cols].iloc[:len(valid_tracks)].copy()
                
                # Initialize patient data if needed
                if patient_dir not in patient_data:
                    patient_data[patient_dir] = {
                        'positions_3d': [],
                        'densities_kdtree': [],
                        'densities_kde': [],
                        'features': {}
                    }
                
                # Collect position and density data
                patient_data[patient_dir]['positions_3d'].extend(centroids.tolist())
                patient_data[patient_dir]['densities_kdtree'].extend(densities_kdtree.tolist())
                patient_data[patient_dir]['densities_kde'].extend(densities_kde_2d.tolist())
                
                # Collect feature data
                for feature in feature_cols:
                    if feature not in patient_data[patient_dir]['features']:
                        patient_data[patient_dir]['features'][feature] = []
                    values = matched_fingerprints[feature].dropna().tolist()
                    patient_data[patient_dir]['features'][feature].extend(values)
                
                print("✓")
                
                # Explicit cleanup
                del raw_tracks, fingerprints_df, valid_tracks_dict, centroids_dict, centroids
                del densities_kdtree, densities_kde_2d, matched_fingerprints
                import gc
                gc.collect()
                
            except Exception as e:
                print(f"✗ ({str(e)[:50]})")
                import gc
                gc.collect()
        
        print(f"\n✓ Successfully processed data from {len(patient_data)} patients")
        
        # Create per-patient plots for BOTH methods
        for method_name, density_key in [('KDTree', 'densities_kdtree'), ('KDE', 'densities_kde')]:
            print(f"\n{'='*60}")
            print(f"Creating {method_name} plots...")
            print(f"{'='*60}")
            
            for patient_idx, (patient_dir, data) in enumerate(sorted(patient_data.items()), 1):
                try:
                    densities_list = data[density_key]
                    features_dict = data['features']
                    
                    if len(densities_list) < 10:
                        print(f"  [{patient_idx}/{len(patient_data)}] {patient_dir}: ✗ (too few points: {len(densities_list)})")
                        continue
                    
                    # Filter out features that are all zeros or all NaN
                    available_features = []
                    for feature, values in features_dict.items():
                        vals_array = np.array(values)
                        # Skip if all NaN or no data
                        if len(vals_array) == 0:
                            continue
                        # Allow features with zeros, just skip if ALL are zero AND no NaN
                        if np.all(vals_array == 0) and np.all(~np.isnan(vals_array)):
                            continue
                        if np.all(np.isnan(vals_array)):
                            continue
                        # Skip only if literally no variation AND at least one finite value
                        finite_vals = vals_array[np.isfinite(vals_array)]
                        if len(finite_vals) > 0 and np.std(finite_vals) == 0:
                            continue
                        available_features.append(feature)
                    
                    if len(available_features) == 0:
                        # Debug: show why no features
                        sample_feature = list(features_dict.keys())[0] if features_dict else None
                        if sample_feature:
                            sample_vals = np.array(features_dict[sample_feature])
                            print(f"\n    Debug {method_name}: feature='{sample_feature}', n={len(sample_vals)}, min={np.nanmin(sample_vals):.6f}, max={np.nanmax(sample_vals):.6f}, mean={np.nanmean(sample_vals):.6f}")
                        print(f"  [{patient_idx}/{len(patient_data)}] {patient_dir} ({method_name}): ✗ (no valid features)")
                        continue
                    
                    # Use ALL features (dynamic grid sizing)
                    n_cols = 4
                    n_rows = (len(available_features) + n_cols - 1) // n_cols
                    
                    print(f"  [{patient_idx}/{len(patient_data)}] {patient_dir} ({method_name}): {len(available_features)} features...", end=" ", flush=True)
                    
                    fig, axes = plt.subplots(n_rows, n_cols, figsize=(16, 4*n_rows))
                    if n_rows == 1:
                        axes = axes.reshape(1, -1)
                    axes = axes.flatten()
                    
                    for ax_idx, feature in enumerate(available_features):
                        ax = axes[ax_idx]
                        
                        feature_values = np.array(features_dict[feature])
                        densities = np.array(densities_list[:len(feature_values)])
                        
                        # Remove NaN values
                        valid_mask = np.isfinite(feature_values) & np.isfinite(densities)
                        if np.sum(valid_mask) < 2:
                            ax.set_visible(False)
                            continue
                        
                        valid_densities = densities[valid_mask]
                        valid_features = feature_values[valid_mask]
                        
                        # Create scatter plot
                        ax.scatter(valid_densities, valid_features, s=30, alpha=0.5,
                                   edgecolors='none', c=valid_features, cmap='viridis')
                        
                        # Add trend line
                        if len(valid_densities) > 2:
                            z = np.polyfit(valid_densities, valid_features, 1)
                            p = np.poly1d(z)
                            x_line = np.linspace(valid_densities.min(), valid_densities.max(), 50)
                            ax.plot(x_line, p(x_line), "r--", linewidth=2, alpha=0.8)
                        
                        ax.set_xlabel(f'{method_name} Density', fontsize=FONT_SIZES['annotation'], fontweight='bold')
                        ax.set_ylabel(feature, fontsize=FONT_SIZES['annotation'], fontweight='bold')
                        ax.set_title(feature, fontsize=FONT_SIZES['tick'], fontweight='bold')
                        ax.grid(True, alpha=0.2)
                        
                        # Compute correlation
                        corr, p_value = stats.spearmanr(valid_densities, valid_features)
                        sig = "*" if p_value < 0.05 else ""
                        
                        ax.text(0.98, 0.05, f'r={corr:.2f}{sig}\np={p_value:.2e}',
                               transform=ax.transAxes, fontsize=FONT_SIZES['annotation'], verticalalignment='bottom',
                               horizontalalignment='right',
                               bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.7))
                    
                    # Hide unused subplots
                    for ax_idx in range(len(available_features), len(axes)):
                        axes[ax_idx].set_visible(False)
                    
                    plt.tight_layout()
                    
                    # Save per-patient plot
                    output_dir = OUTPUT_ROOT / first_receptor / patient_dir / method_name.lower()
                    output_dir.mkdir(parents=True, exist_ok=True)
                    
                    plt.savefig(output_dir / 'density_vs_features.png', format='png', dpi=100, bbox_inches='tight')
                    plt.close()
                    
                    print("✓")
                    
                    # Save summary text
                    summary_text = f"""
                        PATIENT ANALYSIS SUMMARY - {first_receptor.upper()}
                        Density Method: {method_name}
                        Patient: {patient_dir}
                        {'='*80}

                        Track-level points: {len(densities_list)}

                        DENSITY STATISTICS
                        {'='*80}
                        Mean: {np.mean(densities_list):.2f} ± {np.std(densities_list):.2f}
                        Min: {np.min(densities_list):.0f}
                        Max: {np.max(densities_list):.0f}

                        FEATURE SUMMARY
                        {'='*80}
                        """
                    for feature in available_features:
                        vals = np.array(features_dict[feature])
                        valid_vals = vals[np.isfinite(vals)]
                        if len(valid_vals) > 0:
                            summary_text += f"{feature:20} Mean: {np.mean(valid_vals):10.3f}, Std: {np.std(valid_vals):10.3f}\n"
                    
                    with open(output_dir / 'summary.txt', 'w') as f:
                        f.write(summary_text)
                    
                    import gc
                    gc.collect()
                    
                except Exception as e:
                    print(f"✗ ({str(e)[:40]})")
                    import gc
                    gc.collect()
        
        # Create UMAP analysis (with density coloring)
        create_umap_analysis(first_receptor, patient_data, OUTPUT_ROOT, max_points_per_umap=50000)
        
        # Create global visualizations across all patients
        create_global_density_vs_features_plots(first_receptor, patient_data, OUTPUT_ROOT)
        
        print(f"\n{'='*80}")
        print("ANALYSIS COMPLETE!")
        print(f"{'='*80}")
        print(f"Output structure:")
        print(f"  {OUTPUT_ROOT / first_receptor}/")
        print(f"    [PATIENT]/")
        print(f"      kdtree/")
        print(f"        density_vs_features.png")
        print(f"        summary.txt")
        print(f"      kde/")
        print(f"        density_vs_features.png")
        print(f"        summary.txt")
        print(f"    global_analysis/")
        print(f"      global_density_vs_features_kdtree.png")
        print(f"      global_density_vs_features_kde.png")
        print(f"      density_method_comparison.png")
        print(f"      summary_kdtree.txt")
        print(f"      summary_kde.txt")
        print(f"    umap_analysis/")
        print(f"      umap_per_cell_metrics.png")
        print(f"      umap_track_level.png")
        print(f"      density_distributions.png")
        print(f"      cell_metrics.csv")
        
    except Exception as e:
        print(f"\nERROR: {e}")
        import traceback
        traceback.print_exc()

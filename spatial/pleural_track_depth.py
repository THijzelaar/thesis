"""
Pleural Track Depth Analysis
=============================

Analyzes the depth of tracks within cell ROIs using binary masks from .mat files.
For each track, computes:
- Depth: Distance from track centroid to nearest cell boundary (in µm)
- Depth class: Classification as edge, intermediate, or deep based on depth quartiles
- Depth gradient: Change in depth moving towards cell center

This script:
1. Loads raw tracking data and computes track centroids
2. Loads binary cell masks from .mat files (1=inside, 0=outside)
3. Computes distance to nearest boundary for each track
4. Analyzes relationships between track depth and fingerprint features
5. Creates depth-based visualizations and statistical comparisons
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
from scipy import stats
from scipy.spatial import distance_matrix, cKDTree
from scipy.ndimage import distance_transform_edt
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
import scipy.io as sio

# Import from utils
from utils import (
from thesis.utils.visualization import setup_plot_style, FONT_SIZES
    FP_NAMES, load_patient_data, load_matched_track_fingerprint_data,
    plot_depth_analysis, plot_distribution_comparison, setup_plot_style,
    compare_distributions, rank_features_by_discriminability,
    load_raw_tracking_data, compute_track_centroids
)
from utils.color_config import get_patient_colormap, get_state_color

warnings.filterwarnings('ignore')
setup_plot_style('paper')

# Physical parameters (from microscopy setup)
PIXEL_SIZE = 0.117  # µm per pixel (approximate, adjust based on your microscopy)

# Depth classification thresholds (relative to max depth)
DEPTH_PERCENTILE_EDGES = [33, 67]  # Quartile boundaries for edge/intermediate/deep


# ============================================================================
# CORE FUNCTIONS
# ============================================================================

# NOTE: load_raw_tracking_data() and compute_track_centroids() are now imported from utils
# load_fingerprint_features() is custom for loading fingerprint CSV files
# load_cell_mask() is custom for this analysis (loads .mat binary masks)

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
    print(f"Loading fingerprint features from: {fingerprint_csv_path}")
    
    try:
        df = pd.read_csv(fingerprint_csv_path)
        print(f"  ✓ Loaded {len(df)} fingerprints with {len(df.columns)} features")
        
        # Check for track_id column
        if 'track_id' not in df.columns:
            if 'particle' in df.columns:
                df = df.rename(columns={'particle': 'track_id'})
            elif 'id' in df.columns:
                df = df.rename(columns={'id': 'track_id'})
            else:
                # If no track ID, use index
                df['track_id'] = df.index
        
        return df
        
    except Exception as e:
        print(f"  ERROR loading fingerprints: {e}")
        import traceback
        traceback.print_exc()
        return None


def load_cell_mask(mask_mat_path):
    """
    Load binary cell mask from .mat file.
    
    Parameters:
    -----------
    mask_mat_path : str or Path
        Path to .mat file containing binary mask
        Expected variable name: 'rme' (1=inside cell, 0=outside)
        
    Returns:
    --------
    np.ndarray : 2D binary mask (height, width)
    """
    print(f"Loading cell mask from: {mask_mat_path}")
    
    try:
        mat_data = sio.loadmat(str(mask_mat_path))
        
        # Find the mask variable (typically 'rme')
        mask = None
        for key in mat_data.keys():
            if not key.startswith('__'):
                potential_mask = mat_data[key]
                if isinstance(potential_mask, np.ndarray) and potential_mask.ndim == 2:
                    mask = potential_mask
                    print(f"  Found mask '{key}': shape={mask.shape}, dtype={mask.dtype}")
                    print(f"  Mask values: min={mask.min()}, max={mask.max()}")
                    break
        
        if mask is None:
            print(f"  ERROR: No 2D array found in {mask_mat_path}")
            return None
        
        # Convert to binary if needed
        mask = (mask > 0).astype(np.uint8)
        return mask
        
    except Exception as e:
        print(f"  ERROR loading mask: {e}")
        import traceback
        traceback.print_exc()
        return None


def compute_distance_to_boundary(mask, centroids_dict, pixel_size=PIXEL_SIZE):
    """
    Compute distance from each track centroid to the nearest cell boundary.
    
    The distance is computed using the Euclidean distance transform on the mask.
    Negative distances indicate positions outside the mask.
    
    Parameters:
    -----------
    mask : np.ndarray
        2D binary mask (1=inside, 0=outside)
    centroids_dict : dict
        Dictionary with track_id -> (x, y, z) centroid positions
        x, y are in µm, z is ignored for boundary distance
    pixel_size : float
        Pixel size in µm (for converting pixel distances to physical units)
        
    Returns:
    --------
    dict : track_id -> depth (distance to boundary in µm)
    """
    print(f"Computing distances to cell boundary...")
    
    # Compute signed distance transform
    # Positive inside mask, negative outside
    distance_transform = distance_transform_edt(mask)
    
    # Compute inverse distance for outside region
    inverse_mask = 1 - mask
    distance_transform_outside = distance_transform_edt(inverse_mask)
    
    # Combine: positive inside, negative outside
    signed_distance = np.where(mask > 0, distance_transform, -distance_transform_outside)
    
    # Convert to physical units (µm)
    signed_distance_physical = signed_distance * pixel_size
    
    print(f"  Distance range: [{signed_distance_physical.min():.3f}, {signed_distance_physical.max():.3f}] µm")
    
    # Map each centroid to nearest distance value
    depths = {}
    outside_count = 0
    
    for track_id, centroid in centroids_dict.items():
        x, y, z = centroid
        
        # Convert to pixel coordinates
        x_pix = int(np.round(x / pixel_size))
        y_pix = int(np.round(y / pixel_size))
        
        # Check bounds
        if 0 <= x_pix < mask.shape[1] and 0 <= y_pix < mask.shape[0]:
            depth = signed_distance_physical[y_pix, x_pix]
            depths[track_id] = depth
            
            if depth < 0:
                outside_count += 1
        else:
            # Outside image bounds
            depths[track_id] = np.nan
    
    print(f"  Assigned depths to {len(depths)} tracks")
    print(f"  Tracks outside cell mask: {outside_count}")
    
    return depths


def classify_depth_regions(depths_dict, percentile_boundaries=None):
    """
    Classify tracks into depth regions based on percentiles.
    
    Parameters:
    -----------
    depths_dict : dict
        Dictionary with track_id -> depth values
    percentile_boundaries : list, optional
        Percentile values for region boundaries (default: [33, 67])
        E.g., [33, 67] creates: edge (0-33%), intermediate (33-67%), deep (67-100%)
        
    Returns:
    --------
    tuple : (region_dict, thresholds)
        region_dict: dict with track_id -> region_name
        thresholds: dict with percentile information
    """
    if percentile_boundaries is None:
        percentile_boundaries = DEPTH_PERCENTILE_EDGES
    
    print(f"Classifying tracks into depth regions...")
    
    # Get valid depths
    valid_depths = np.array([d for d in depths_dict.values() if not np.isnan(d)])
    
    if len(valid_depths) == 0:
        print(f"  WARNING: No valid depths for classification")
        return {}, {}
    
    # Compute percentile thresholds (only for inside-cell tracks)
    inside_mask = valid_depths > 0
    inside_depths = valid_depths[inside_mask]
    
    if len(inside_depths) == 0:
        print(f"  WARNING: No tracks inside cell")
        return {}, {}
    
    thresholds = {}
    percentile_list = [0] + percentile_boundaries + [100]
    threshold_values = np.percentile(inside_depths, percentile_list)
    
    print(f"  Depth thresholds (µm): {threshold_values}")
    
    region_names = []
    for i in range(len(percentile_list) - 1):
        if i == 0:
            region_names.append('edge')
        elif i == len(percentile_list) - 2:
            region_names.append('deep')
        else:
            region_names.append('intermediate')
    
    thresholds = {
        'boundaries': percentile_boundaries,
        'threshold_values': threshold_values,
        'region_names': region_names
    }
    
    # Assign regions
    region_dict = {}
    for track_id, depth in depths_dict.items():
        if np.isnan(depth):
            region_dict[track_id] = 'outside'
        else:
            for i in range(len(threshold_values) - 1):
                if threshold_values[i] <= depth < threshold_values[i + 1]:
                    region_dict[track_id] = region_names[i]
                    break
            else:
                # Handle edge case for maximum value
                if depth >= threshold_values[-1]:
                    region_dict[track_id] = region_names[-1]
    
    # Print summary
    region_counts = {}
    for region in region_dict.values():
        region_counts[region] = region_counts.get(region, 0) + 1
    
    print(f"  Region assignment:")
    for region, count in sorted(region_counts.items()):
        print(f"    {region}: {count} tracks")
    
    return region_dict, thresholds


def analyze_depth_fingerprint_correlations(depths_dict, fingerprints_df, feature_cols):
    """
    Analyze correlations between depth and fingerprint features.
    
    Parameters:
    -----------
    depths_dict : dict
        Dictionary with track_id -> depth values
    fingerprints_df : pd.DataFrame
        Fingerprint features (must have track_id column or be indexed by track_id)
    feature_cols : list
        Feature columns to analyze
        
    Returns:
    --------
    pd.DataFrame : Correlation results
    """
    print(f"\nAnalyzing depth - fingerprint correlations...")
    
    results = []
    
    # Create mapping from fingerprint track IDs to depth values
    if 'track_id' in fingerprints_df.columns:
        fp_track_ids = fingerprints_df['track_id'].values
    else:
        fp_track_ids = fingerprints_df.index.values
    
    # Align depths with fingerprints
    depth_array = np.array([depths_dict.get(tid, np.nan) for tid in fp_track_ids])
    
    # Filter out NaN values
    valid_mask = np.isfinite(depth_array)
    
    if np.sum(valid_mask) < 3:
        print(f"  WARNING: Fewer than 3 valid depth measurements")
        return pd.DataFrame()
    
    valid_depth = depth_array[valid_mask]
    
    for feature in feature_cols:
        if feature not in fingerprints_df.columns:
            continue
        
        feature_values = fingerprints_df[feature].values[valid_mask]
        
        # Remove NaN/inf values
        feat_valid_mask = np.isfinite(feature_values)
        if np.sum(feat_valid_mask) < 3:
            continue
        
        feat_valid = feature_values[feat_valid_mask]
        depth_valid = valid_depth[feat_valid_mask]
        
        # Compute correlations
        spearman_corr, spearman_p = stats.spearmanr(depth_valid, feat_valid)
        pearson_corr, pearson_p = stats.pearsonr(depth_valid, feat_valid)
        
        results.append({
            'feature': feature,
            'spearman_r': spearman_corr,
            'spearman_p': spearman_p,
            'pearson_r': pearson_corr,
            'pearson_p': pearson_p,
            'n_valid': len(feat_valid),
            'significant': spearman_p < 0.05
        })
    
    results_df = pd.DataFrame(results)
    results_df = results_df.sort_values('spearman_p')
    
    print(f"  Analyzed {len(results_df)} features")
    print(f"  Significant correlations (p < 0.05): {np.sum(results_df['significant'])}")
    
    if len(results_df) > 0 and np.sum(results_df['significant']) > 0:
        print(f"\n  Top significant correlations:")
        for _, row in results_df[results_df['significant']].head(10).iterrows():
            print(f"    {row['feature']}: r={row['spearman_r']:.3f}, p={row['spearman_p']:.2e}")
    
    return results_df


def analyze_depth_region_differences(regions_dict, fingerprints_df, track_ids, feature_cols):
    """
    Compare fingerprint features between depth regions.
    
    Parameters:
    -----------
    regions_dict : dict
        Dictionary with track_id -> region_name
    fingerprints_df : pd.DataFrame
        Fingerprint features
    track_ids : list
        List of track IDs in order (from centroids_dict)
    feature_cols : list
        Features to compare
        
    Returns:
    --------
    pd.DataFrame : Comparison statistics
    """
    print(f"\nAnalyzing differences between depth regions...")
    
    # Get fingerprint track IDs - could be in 'track_id' column or index
    if 'track_id' in fingerprints_df.columns:
        fp_track_ids = fingerprints_df['track_id'].values
    else:
        fp_track_ids = fingerprints_df.index.values
    
    results = []
    
    # For each track, get its region and features
    track_regions = []
    track_features = {col: [] for col in feature_cols}
    
    for idx, fp_tid in enumerate(fp_track_ids):
        # Find the matching track in regions_dict
        # Try direct match first, then try finding by proximity or index
        region = None
        
        if fp_tid in regions_dict:
            region = regions_dict[fp_tid]
        elif idx < len(track_ids) and track_ids[idx] in regions_dict:
            region = regions_dict[track_ids[idx]]
        else:
            # Try to find a match - if track_id is an integer, it might match directly
            for tid, reg in regions_dict.items():
                if tid == fp_tid:
                    region = reg
                    break
        
        if region is None:
            continue
        
        track_regions.append(region)
        
        # Collect features for this track
        for col in feature_cols:
            if col in fingerprints_df.columns:
                track_features[col].append(fingerprints_df.iloc[idx][col])
            else:
                track_features[col].append(np.nan)
    
    if not track_regions:
        print(f"  WARNING: No tracks matched between regions and fingerprints")
        return pd.DataFrame()
    
    # Now compare features by region
    for feature in feature_cols:
        # Get data by region
        region_data = {}
        
        for region_name in ['edge', 'intermediate', 'deep', 'outside']:
            region_mask = np.array(track_regions) == region_name
            
            if np.sum(region_mask) > 0:
                feature_values = np.array(track_features[feature])[region_mask]
                valid_mask = np.isfinite(feature_values)
                
                if np.sum(valid_mask) > 0:
                    region_data[region_name] = feature_values[valid_mask]
        
        # Skip if we don't have enough regions
        if len(region_data) < 2:
            continue
        
        # Compare edge vs deep (if both exist)
        if 'edge' in region_data and 'deep' in region_data:
            edge_vals = region_data['edge']
            deep_vals = region_data['deep']
            
            if len(edge_vals) > 1 and len(deep_vals) > 1:
                try:
                    mw_stat, mw_p = stats.mannwhitneyu(edge_vals, deep_vals, alternative='two-sided')
                    cohens_d = (np.mean(edge_vals) - np.mean(deep_vals)) / np.sqrt((np.std(edge_vals)**2 + np.std(deep_vals)**2) / 2)
                    
                    results.append({
                        'feature': feature,
                        'edge_mean': np.mean(edge_vals),
                        'edge_std': np.std(edge_vals),
                        'edge_n': len(edge_vals),
                        'deep_mean': np.mean(deep_vals),
                        'deep_std': np.std(deep_vals),
                        'deep_n': len(deep_vals),
                        'mean_difference': np.mean(edge_vals) - np.mean(deep_vals),
                        'percent_difference': 100 * (np.mean(edge_vals) - np.mean(deep_vals)) / (np.mean(deep_vals) + 1e-6),
                        'mw_p': mw_p,
                        'cohens_d': cohens_d,
                        'significant': mw_p < 0.05
                    })
                except Exception as e:
                    print(f"    WARNING: Could not compare {feature}: {e}")
                    continue
    
    results_df = pd.DataFrame(results)
    
    if len(results_df) == 0:
        print(f"  No valid region comparisons found")
        return pd.DataFrame()
    
    results_df = results_df.sort_values('mw_p')
    
    print(f"  Compared {len(results_df)} features")
    print(f"  Significant differences (p < 0.05): {np.sum(results_df['significant'])}")
    
    return results_df


def create_depth_visualization(centroids_array, depths_array, regions_array, mask, output_dir, roi_name='ROI'):
    """
    Create visualization of track depth within the cell.
    
    Parameters:
    -----------
    centroids_array : np.ndarray
        (N, 3) array of centroid positions
    depths_array : np.ndarray
        (N,) array of depth values
    regions_array : np.ndarray
        (N,) array of region names
    mask : np.ndarray
        2D binary cell mask
    output_dir : str or Path
        Output directory
    roi_name : str
        ROI name for plot title
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    print(f"\nCreating depth visualization...")
    
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    
    # Plot 1: Mask with centroid coloring
    ax = axes[0]
    ax.imshow(mask, cmap='gray', alpha=0.5)
    
    # Remove NaN depths for visualization
    valid_mask = ~np.isnan(depths_array)
    valid_centroids = centroids_array[valid_mask]
    valid_depths = depths_array[valid_mask]
    
    if len(valid_depths) > 0:
        scatter = ax.scatter(valid_centroids[:, 0] / PIXEL_SIZE, valid_centroids[:, 1] / PIXEL_SIZE, 
                            c=valid_depths, cmap='RdYlGn', s=30, alpha=0.7, 
                            edgecolors='black', linewidth=0.5)
        cbar = plt.colorbar(scatter, ax=ax)
        cbar.set_label('Depth (µm)', fontweight='bold')
    
    ax.set_xlabel('X (pixels)', fontweight='bold')
    ax.set_ylabel('Y (pixels)', fontweight='bold')
    ax.set_title(f'{roi_name} - Track Depth Visualization', fontweight='bold')
    ax.set_aspect('equal')
    
    # Plot 2: Region distribution
    ax = axes[1]
    region_colors = {'edge': '#FF6B6B', 'intermediate': '#FFD93D', 'deep': '#6BCB77', 'outside': '#808080'}
    
    for region_name in ['edge', 'intermediate', 'deep', 'outside']:
        region_mask = regions_array == region_name
        if np.sum(region_mask) > 0:
            region_centroids = centroids_array[region_mask]
            ax.scatter(region_centroids[:, 0] / PIXEL_SIZE, region_centroids[:, 1] / PIXEL_SIZE,
                      label=f'{region_name} ({np.sum(region_mask)})',
                      color=region_colors.get(region_name, 'gray'), s=30, alpha=0.7,
                      edgecolors='black', linewidth=0.5)
    
    ax.set_xlabel('X (pixels)', fontweight='bold')
    ax.set_ylabel('Y (pixels)', fontweight='bold')
    ax.set_title(f'{roi_name} - Depth Region Classification', fontweight='bold')
    ax.legend(loc='best')
    ax.set_aspect('equal')
    
    plt.tight_layout()
    plt.savefig(output_dir / f'{roi_name}_depth_visualization.png', dpi=150, bbox_inches='tight')
    plt.close()
    
    print(f"  ✓ Saved: {roi_name}_depth_visualization.png")


def create_depth_distribution_plots(depths_array, regions_array, output_dir, roi_name='ROI'):
    """
    Create distribution plots for depth values.
    
    Parameters:
    -----------
    depths_array : np.ndarray
        (N,) array of depth values
    regions_array : np.ndarray
        (N,) array of region names
    output_dir : str or Path
        Output directory
    roi_name : str
        ROI name for plot title
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    print(f"Creating depth distribution plots...")
    
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    
    # Plot 1: Histogram of all depths
    ax = axes[0, 0]
    valid_depths = depths_array[~np.isnan(depths_array)]
    inside_depths = valid_depths[valid_depths > 0]
    
    if len(inside_depths) > 0:
        ax.hist(inside_depths, bins=30, color='steelblue', alpha=0.7, edgecolor='black')
        ax.axvline(np.mean(inside_depths), color='red', linestyle='--', linewidth=2, label=f'Mean: {np.mean(inside_depths):.2f} µm')
        ax.axvline(np.median(inside_depths), color='green', linestyle='--', linewidth=2, label=f'Median: {np.median(inside_depths):.2f} µm')
        ax.set_xlabel('Depth (µm)', fontweight='bold')
        ax.set_ylabel('Frequency', fontweight='bold')
        ax.set_title(f'{roi_name} - Depth Distribution (Inside Cell)', fontweight='bold')
        ax.legend()
        ax.grid(alpha=0.3, axis='y')
    
    # Plot 2: Box plot by region
    ax = axes[0, 1]
    region_data = {}
    for region_name in ['edge', 'intermediate', 'deep']:
        region_mask = regions_array == region_name
        if np.sum(region_mask) > 0:
            region_depths = depths_array[region_mask]
            region_depths = region_depths[~np.isnan(region_depths)]
            if len(region_depths) > 0:
                region_data[region_name] = region_depths
    
    if len(region_data) > 0:
        ax.boxplot(region_data.values(), labels=region_data.keys())
        ax.set_ylabel('Depth (µm)', fontweight='bold')
        ax.set_title(f'{roi_name} - Depth by Region', fontweight='bold')
        ax.grid(alpha=0.3, axis='y')
    
    # Plot 3: Violin plot by region
    ax = axes[1, 0]
    if len(region_data) > 0:
        parts = ax.violinplot(region_data.values(), positions=range(len(region_data)), showmeans=True, showmedians=True)
        ax.set_xticks(range(len(region_data)))
        ax.set_xticklabels(region_data.keys())
        ax.set_ylabel('Depth (µm)', fontweight='bold')
        ax.set_title(f'{roi_name} - Depth Distribution by Region', fontweight='bold')
        ax.grid(alpha=0.3, axis='y')
    
    # Plot 4: Cumulative distribution
    ax = axes[1, 1]
    if len(inside_depths) > 0:
        sorted_depths = np.sort(inside_depths)
        cumulative = np.arange(1, len(sorted_depths) + 1) / len(sorted_depths)
        ax.plot(sorted_depths, cumulative, linewidth=2, color='steelblue')
        ax.fill_between(sorted_depths, cumulative, alpha=0.3)
        ax.set_xlabel('Depth (µm)', fontweight='bold')
        ax.set_ylabel('Cumulative Probability', fontweight='bold')
        ax.set_title(f'{roi_name} - Cumulative Depth Distribution', fontweight='bold')
        ax.grid(alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(output_dir / f'{roi_name}_depth_distributions.png', dpi=150, bbox_inches='tight')
    plt.close()
    
    print(f"  ✓ Saved: {roi_name}_depth_distributions.png")


def create_depth_fingerprint_heatmap(depths_array, fingerprints_df, feature_cols, output_dir, roi_name='ROI'):
    """
    Create heatmap showing correlations between depth and features.
    
    Parameters:
    -----------
    depths_array : np.ndarray
        (N,) array of depth values
    fingerprints_df : pd.DataFrame
        Fingerprint features
    feature_cols : list
        Features to analyze
    output_dir : str or Path
        Output directory
    roi_name : str
        ROI name for plot title
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    print(f"Creating depth-feature correlation heatmap...")
    
    # Compute correlations for each feature
    correlations = []
    
    valid_mask = np.isfinite(depths_array)
    valid_depths = depths_array[valid_mask]
    
    for feature in feature_cols:
        if feature not in fingerprints_df.columns:
            continue
        
        feature_values = fingerprints_df[feature].values[valid_mask]
        feat_valid = np.isfinite(feature_values)
        
        if np.sum(feat_valid) > 2:
            corr, p_val = stats.spearmanr(valid_depths[feat_valid], feature_values[feat_valid])
            correlations.append([feature, corr, p_val])
    
    if len(correlations) == 0:
        print(f"  No valid correlations computed")
        return
    
    corr_df = pd.DataFrame(correlations, columns=['Feature', 'Correlation', 'P-value'])
    corr_df = corr_df.sort_values('Correlation', ascending=False)
    
    # Create heatmap
    fig, ax = plt.subplots(figsize=(10, 8))
    
    # Use colors to show correlation strength
    colors = plt.cm.RdBu_r(0.5 + 0.5 * np.clip(corr_df['Correlation'].values, -1, 1))
    bars = ax.barh(range(len(corr_df)), corr_df['Correlation'].values, color=colors, edgecolor='black')
    
    ax.set_yticks(range(len(corr_df)))
    ax.set_yticklabels(corr_df['Feature'].values, fontsize=FONT_SIZES['annotation'])
    ax.set_xlabel('Spearman Correlation', fontweight='bold', fontsize=FONT_SIZES['label'])
    ax.set_title(f'{roi_name} - Depth-Feature Correlations', fontweight='bold', fontsize=FONT_SIZES['label'])
    ax.axvline(0, color='black', linewidth=1)
    ax.grid(alpha=0.3, axis='x')
    
    # Add significance markers
    for i, (_, row) in enumerate(corr_df.iterrows()):
        sig_marker = '*' if row['P-value'] < 0.05 else ''
        ax.text(row['Correlation'] + 0.02, i, f"{row['Correlation']:.3f}{sig_marker}", 
               va='center', fontsize=FONT_SIZES['annotation'])
    
    plt.tight_layout()
    plt.savefig(output_dir / f'{roi_name}_depth_feature_correlations.png', dpi=150, bbox_inches='tight')
    plt.close()
    
    print(f"  ✓ Saved: {roi_name}_depth_feature_correlations.png")


def create_depth_metric_scatterplots(depths_array, fingerprints_df, feature_cols, output_dir, roi_name='ROI', use_relative_depth=False):
    """
    Create individual scatterplots comparing depth to each metric.
    
    Parameters:
    -----------
    depths_array : np.ndarray
        (N,) array of depth values in µm
    fingerprints_df : pd.DataFrame
        Fingerprint features
    feature_cols : list
        Features to plot against depth
    output_dir : str or Path
        Output directory
    roi_name : str
        ROI name for plot titles
    use_relative_depth : bool
        If True, normalize depth by max depth (0-1 scale).
        If False, use absolute depth in µm.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    print(f"Creating depth-metric scatterplots ({'relative' if use_relative_depth else 'absolute'} depth)...")
    
    # Get valid inside-cell depths (positive values only)
    valid_mask = np.isfinite(depths_array) & (depths_array > 0)
    valid_depths = depths_array[valid_mask]
    
    if len(valid_depths) < 3:
        print(f"  WARNING: Not enough valid depths for scatterplots")
        return
    
    # Normalize depth if requested
    if use_relative_depth:
        max_depth = np.max(valid_depths)
        plot_depths = valid_depths / max_depth
        depth_label = 'Relative Depth (normalized to max)'
        filename_suffix = '_relative'
    else:
        plot_depths = valid_depths
        depth_label = 'Absolute Depth (µm)'
        filename_suffix = '_absolute'
    
    # Get number of features to plot
    n_features = len(feature_cols)
    
    # Create grid of subplots (aim for roughly square grid)
    n_cols = 5
    n_rows = (n_features + n_cols - 1) // n_cols
    
    # Create figure with multiple subplots
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(24, 4 * n_rows))
    axes = axes.flatten()
    
    # Plot each feature against depth
    for idx, feature in enumerate(feature_cols):
        if feature not in fingerprints_df.columns:
            continue
        
        ax = axes[idx]
        
        # Get feature values for valid depth tracks
        feature_values = fingerprints_df[feature].values[valid_mask]
        
        # Remove NaN/inf values
        feat_valid = np.isfinite(feature_values)
        if np.sum(feat_valid) < 3:
            ax.text(0.5, 0.5, f'Insufficient data for {feature}', 
                   ha='center', va='center', transform=ax.transAxes)
            ax.set_title(feature, fontweight='bold', fontsize=FONT_SIZES['label'])
            continue
        
        plot_feature = feature_values[feat_valid]
        plot_depth = plot_depths[feat_valid]
        
        # Create scatterplot
        ax.scatter(plot_depth, plot_feature, alpha=0.5, s=30, color='steelblue', edgecolors='black', linewidth=0.3)
        
        # Add trend line
        z = np.polyfit(plot_depth, plot_feature, 1)
        p = np.poly1d(z)
        depth_sorted = np.sort(plot_depth)
        ax.plot(depth_sorted, p(depth_sorted), "r--", linewidth=2, label='Trend')
        
        # Compute correlation
        corr, p_val = stats.spearmanr(plot_depth, plot_feature)
        
        # Add statistics to plot
        stats_text = f'ρ={corr:.3f}\np={p_val:.2e}'
        if p_val < 0.05:
            stats_text += '\n*'
        ax.text(0.05, 0.95, stats_text, transform=ax.transAxes, 
               verticalalignment='top', fontsize=FONT_SIZES['annotation'], bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
        
        ax.set_xlabel(depth_label, fontweight='bold', fontsize=FONT_SIZES['tick'])
        ax.set_ylabel(feature, fontweight='bold', fontsize=FONT_SIZES['tick'])
        ax.set_title(f'{feature}', fontweight='bold', fontsize=FONT_SIZES['label'])
        ax.grid(True, alpha=0.3)
        ax.legend()
    
    # Hide unused subplots
    for idx in range(n_features, len(axes)):
        axes[idx].set_visible(False)
    
    plt.suptitle(f'{roi_name} - Depth vs Metric Scatterplots\n({depth_label})', 
                fontweight='bold', fontsize=FONT_SIZES['subtitle'], y=0.995)
    plt.tight_layout()
    
    output_file = output_dir / f'{roi_name}_depth_scatterplots{filename_suffix}.png'
    plt.savefig(output_file, dpi=150, bbox_inches='tight')
    plt.close()
    
    print(f"  ✓ Saved: {output_file.name}")


def process_roi(roi_folder, raw_file, fingerprint_file, output_dir, roi_name='ROI', mat_file_to_use=None):
    """
    Process a single ROI to compute track depth using cell mask.
    
    Parameters:
    -----------
    roi_folder : str or Path
        Folder containing the mask .mat file(s)
    raw_file : str or Path
        Path to raw tracking CSV
    fingerprint_file : str or Path
        Path to fingerprint CSV
    output_dir : str or Path
        Output directory
    roi_name : str
        ROI identifier
    mat_file_to_use : str or Path, optional
        Specific .mat file to use. If None, will search for roi_1_ext.mat
        
    Returns:
    --------
    dict : Results with keys 'depths', 'regions', 'correlations', 'differences'
    """
    print(f"\n{'='*80}")
    print(f"Processing ROI: {roi_name}")
    print(f"{'='*80}")
    
    roi_folder = Path(roi_folder)
    print(roi_folder)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Load cell mask
    if mat_file_to_use is not None:
        mask_file = mat_file_to_use
    else:
        # Default to roi_1_ext.mat
        mask_file = roi_folder / 'roi_1_ext.mat'
    
    if not mask_file.exists():
        print(f"ERROR: Mask file not found: {mask_file}")
        return None
    
    print(f"Loading mask from: {mask_file.name}")
    
    mask = load_cell_mask(mask_file)
    if mask is None:
        return None
    
    # Load raw tracking data
    raw_df = load_raw_tracking_data(raw_file)
    if raw_df is None or len(raw_df) == 0:
        print(f"ERROR: No raw tracking data")
        return None
    
    # Load fingerprint features
    fingerprints_df = load_fingerprint_features(fingerprint_file)
    if fingerprints_df is None or len(fingerprints_df) == 0:
        print(f"ERROR: No fingerprint data")
        return None
    
    # Compute track centroids
    centroids_dict = compute_track_centroids(raw_df)
    if len(centroids_dict) == 0:
        print(f"ERROR: No centroids computed")
        return None
    
    track_ids = sorted(centroids_dict.keys())
    centroids_array = np.array([centroids_dict[tid] for tid in track_ids])
    
    print(f"Total tracks: {len(track_ids)}")
    print(f"Fingerprints available: {len(fingerprints_df)}")
    
    # Compute depth for each track
    depths_dict = compute_distance_to_boundary(mask, centroids_dict, pixel_size=PIXEL_SIZE)
    depths_array = np.array([depths_dict[tid] for tid in track_ids])
    
    # Classify into depth regions
    regions_dict, thresholds = classify_depth_regions(depths_dict)
    regions_array = np.array([regions_dict.get(tid, 'unknown') for tid in track_ids])
    
    # Get feature columns
    feature_cols = [f for f in FP_NAMES if f in fingerprints_df.columns]
    
    # Analyze correlations
    corr_results = analyze_depth_fingerprint_correlations(depths_dict, fingerprints_df, feature_cols)
    
    # Analyze region differences
    region_results = analyze_depth_region_differences(regions_dict, fingerprints_df, track_ids, feature_cols)
    
    # Create visualizations
    create_depth_visualization(centroids_array, depths_array, regions_array, mask, output_dir, roi_name)
    create_depth_distribution_plots(depths_array, regions_array, output_dir, roi_name)
    create_depth_fingerprint_heatmap(depths_array, fingerprints_df, feature_cols, output_dir, roi_name)
    
    # Create scatterplots: absolute depth
    create_depth_metric_scatterplots(depths_array, fingerprints_df, feature_cols, output_dir, roi_name, use_relative_depth=False)
    
    # Create scatterplots: relative depth (normalized by max)
    create_depth_metric_scatterplots(depths_array, fingerprints_df, feature_cols, output_dir, roi_name, use_relative_depth=True)
    
    # Save results
    results = {
        'depths': depths_dict,
        'regions': regions_dict,
        'thresholds': thresholds,
        'correlations': corr_results,
        'differences': region_results,
        'centroids': centroids_dict,
        'n_tracks': len(track_ids),
        'mask_shape': mask.shape
    }
    
    return results


def create_global_correlations_heatmap(all_results, feature_cols, output_dir, title='Global Dataset'):
    """
    Create aggregate correlation heatmap across all ROIs.
    
    Parameters:
    -----------
    all_results : list
        List of result dicts from process_roi()
    feature_cols : list
        Feature column names
    output_dir : str or Path
        Output directory
    title : str
        Title for the analysis
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    print(f"\nCreating global correlation heatmap ({title})...")
    
    if not all_results:
        print(f"  No results to aggregate")
        return
    
    # Aggregate all correlations
    all_correlations = {}
    for result in all_results:
        if 'correlations' in result:
            for feature, metrics in result['correlations'].items():
                if feature not in all_correlations:
                    all_correlations[feature] = []
                all_correlations[feature].append(metrics['correlation'])
    
    # Compute mean correlations
    mean_correlations = {}
    for feature in all_correlations:
        valid_corrs = [c for c in all_correlations[feature] if not np.isnan(c)]
        if valid_corrs:
            mean_correlations[feature] = np.mean(valid_corrs)
    
    # Sort by absolute correlation
    sorted_features = sorted(mean_correlations.items(), key=lambda x: abs(x[1]), reverse=True)
    
    # Create bar plot
    fig, ax = plt.subplots(figsize=(12, 8))
    
    features = [f[0] for f in sorted_features]
    correlations = [f[1] for f in sorted_features]
    colors = ['green' if c > 0 else 'red' for c in correlations]
    
    ax.barh(features, correlations, color=colors, alpha=0.7, edgecolor='black')
    ax.axvline(0, color='black', linewidth=0.8)
    ax.set_xlabel('Mean Spearman Correlation with Depth', fontweight='bold', fontsize=FONT_SIZES['label'])
    ax.set_title(f'{title} - Depth Correlations Across All ROIs', fontweight='bold', fontsize=FONT_SIZES['subtitle'])
    ax.grid(alpha=0.3, axis='x')
    
    plt.tight_layout()
    plt.savefig(output_dir / f'global_correlations_heatmap.png', dpi=150, bbox_inches='tight')
    plt.close()
    
    print(f"  ✓ Saved: global_correlations_heatmap.png")
    
    # Save correlation data
    corr_df = pd.DataFrame({
        'feature': [f[0] for f in sorted_features],
        'mean_correlation': [f[1] for f in sorted_features],
        'abs_correlation': [abs(f[1]) for f in sorted_features]
    })
    corr_df.to_csv(output_dir / 'global_correlations.csv', index=False)
    print(f"  ✓ Saved: global_correlations.csv")


def create_global_depth_distribution(all_results, fingerprints_data, output_dir, title='Global Dataset'):
    """
    Create global depth distribution plots aggregating all ROIs.
    
    Parameters:
    -----------
    all_results : list
        List of result dicts from process_roi()
    fingerprints_data : dict
        Dict mapping sample/ROI to fingerprint DataFrames
    output_dir : str or Path
        Output directory
    title : str
        Title for the analysis
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    print(f"\nCreating global depth distributions ({title})...")
    
    if not all_results:
        print(f"  No results to aggregate")
        return
    
    # Aggregate depths and regions
    all_depths = []
    all_regions = []
    
    for result in all_results:
        if 'depths' in result:
            depths_dict = result['depths']
            for track_id, depth in depths_dict.items():
                all_depths.append(depth)
        
        if 'regions' in result:
            regions_dict = result['regions']
            for track_id, region in regions_dict.items():
                all_regions.append(region)
    
    all_depths = np.array(all_depths)
    all_regions = np.array(all_regions)
    
    print(f"  Aggregated {len(all_depths)} tracks across all ROIs")
    
    # Create figure with multiple panels
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    
    # Plot 1: Histogram of all depths
    ax = axes[0, 0]
    valid_depths = all_depths[~np.isnan(all_depths)]
    inside_depths = valid_depths[valid_depths > 0]
    
    if len(inside_depths) > 0:
        ax.hist(inside_depths, bins=50, color='steelblue', alpha=0.7, edgecolor='black')
        ax.axvline(np.mean(inside_depths), color='red', linestyle='--', linewidth=2, 
                   label=f'Mean: {np.mean(inside_depths):.2f} µm')
        ax.axvline(np.median(inside_depths), color='green', linestyle='--', linewidth=2, 
                   label=f'Median: {np.median(inside_depths):.2f} µm')
        ax.set_xlabel('Depth (µm)', fontweight='bold')
        ax.set_ylabel('Frequency', fontweight='bold')
        ax.set_title(f'{title} - Global Depth Distribution', fontweight='bold')
        ax.legend()
        ax.grid(alpha=0.3, axis='y')
    
    # Plot 2: Box plot by region
    ax = axes[0, 1]
    region_data = {}
    for region_name in ['edge', 'intermediate', 'deep']:
        region_mask = all_regions == region_name
        if np.sum(region_mask) > 0:
            region_depths = all_depths[region_mask]
            region_depths = region_depths[~np.isnan(region_depths)]
            if len(region_depths) > 0:
                region_data[region_name] = region_depths
    
    if len(region_data) > 0:
        ax.boxplot(region_data.values(), labels=region_data.keys())
        ax.set_ylabel('Depth (µm)', fontweight='bold')
        ax.set_title(f'{title} - Depth by Region', fontweight='bold')
        ax.grid(alpha=0.3, axis='y')
    
    # Plot 3: Region distribution (pie chart)
    ax = axes[1, 0]
    region_counts = {}
    for region_name in ['edge', 'intermediate', 'deep', 'outside']:
        count = np.sum(all_regions == region_name)
        if count > 0:
            region_counts[region_name] = count
    
    if region_counts:
        ax.pie(region_counts.values(), labels=region_counts.keys(), autopct='%1.1f%%', startangle=90)
        ax.set_title(f'{title} - Region Distribution', fontweight='bold')
    
    # Plot 4: Cumulative distribution
    ax = axes[1, 1]
    if len(inside_depths) > 0:
        sorted_depths = np.sort(inside_depths)
        cumulative = np.arange(1, len(sorted_depths) + 1) / len(sorted_depths)
        ax.plot(sorted_depths, cumulative, linewidth=2, color='steelblue')
        ax.fill_between(sorted_depths, cumulative, alpha=0.3)
        ax.set_xlabel('Depth (µm)', fontweight='bold')
        ax.set_ylabel('Cumulative Probability', fontweight='bold')
        ax.set_title(f'{title} - Cumulative Distribution', fontweight='bold')
        ax.grid(alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(output_dir / 'global_depth_distributions.png', dpi=150, bbox_inches='tight')
    plt.close()
    
    print(f"  ✓ Saved: global_depth_distributions.png")


def create_global_summary_statistics(all_results, results_root, output_dir, title='Global Dataset'):
    """
    Create summary statistics across all ROIs.
    
    Parameters:
    -----------
    all_results : list
        List of result dicts from process_roi()
    results_root : str or Path
        Root of results folder
    output_dir : str or Path
        Output directory
    title : str
        Title for the analysis
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    print(f"\nCreating global summary statistics ({title})...")
    
    # Aggregate statistics
    stats = {
        'total_rois': len(all_results),
        'total_tracks': 0,
        'mean_depth': [],
        'median_depth': [],
        'edge_count': 0,
        'intermediate_count': 0,
        'deep_count': 0,
        'outside_count': 0
    }
    
    for result in all_results:
        if 'n_tracks' in result:
            stats['total_tracks'] += result['n_tracks']
        
        if 'depths' in result:
            depths = np.array(list(result['depths'].values()))
            valid_depths = depths[~np.isnan(depths)]
            inside_depths = valid_depths[valid_depths > 0]
            if len(inside_depths) > 0:
                stats['mean_depth'].append(np.mean(inside_depths))
                stats['median_depth'].append(np.median(inside_depths))
        
        if 'regions' in result:
            regions = result['regions']
            for region in regions.values():
                if region == 'edge':
                    stats['edge_count'] += 1
                elif region == 'intermediate':
                    stats['intermediate_count'] += 1
                elif region == 'deep':
                    stats['deep_count'] += 1
                elif region == 'outside':
                    stats['outside_count'] += 1
    
    # Compute global statistics
    global_mean_depth = np.mean(stats['mean_depth']) if stats['mean_depth'] else 0
    global_median_depth = np.mean(stats['median_depth']) if stats['median_depth'] else 0
    
    # Create summary file
    summary_file = output_dir / 'global_summary_statistics.txt'
    with open(summary_file, 'w') as f:
        f.write(f"{title} - Global Summary Statistics\n")
        f.write("="*60 + "\n\n")
        f.write(f"Total ROIs processed: {stats['total_rois']}\n")
        f.write(f"Total tracks analyzed: {stats['total_tracks']}\n")
        if stats['total_tracks'] > 0:
            f.write(f"Average tracks per ROI: {stats['total_tracks'] / stats['total_rois']:.1f}\n\n")
        
        f.write("Depth Statistics:\n")
        f.write(f"  Global mean depth (across ROIs): {global_mean_depth:.2f} µm\n")
        f.write(f"  Global median depth (across ROIs): {global_median_depth:.2f} µm\n\n")
        
        f.write("Region Distribution:\n")
        total_classified = stats['edge_count'] + stats['intermediate_count'] + stats['deep_count']
        if total_classified > 0:
            f.write(f"  Edge tracks: {stats['edge_count']} ({100*stats['edge_count']/total_classified:.1f}%)\n")
            f.write(f"  Intermediate tracks: {stats['intermediate_count']} ({100*stats['intermediate_count']/total_classified:.1f}%)\n")
            f.write(f"  Deep tracks: {stats['deep_count']} ({100*stats['deep_count']/total_classified:.1f}%)\n")
        f.write(f"  Outside cell: {stats['outside_count']} ({100*stats['outside_count']/stats['total_tracks']:.1f}% of all)\n")
    
    print(f"  ✓ Saved: global_summary_statistics.txt")
    
    # Create summary DataFrame
    summary_df = pd.DataFrame({
        'metric': ['Total ROIs', 'Total Tracks', 'Mean Depth (µm)', 'Median Depth (µm)', 
                   'Edge Count', 'Intermediate Count', 'Deep Count', 'Outside Count'],
        'value': [stats['total_rois'], stats['total_tracks'], global_mean_depth, global_median_depth,
                  stats['edge_count'], stats['intermediate_count'], stats['deep_count'], stats['outside_count']]
    })
    summary_df.to_csv(output_dir / 'global_summary_statistics.csv', index=False)
    print(f"  ✓ Saved: global_summary_statistics.csv")


def run_pleural_depth_analysis(
    pleural_data_root=r"D:\000 - Data Tijmen\Pleural Samples",
    pleural_results_root=r"C:\Users\20203080\OneDrive - TU Eindhoven\Documents\Uni\Thesis\Results\Pleural Samples"
):
    """
    Main function to run track depth analysis for all pleural ROIs.
    
    File structure:
    - Raw files: D:\000 - Data Tijmen\Pleural Samples\Analysis\{sample}\ROI_C1_{N}.csv
    - Fingerprint files: C:\...\Results\Pleural Samples\Analysis\{sample}\ROI_C1_{N}\ROI_C1_{N}_all_tracks_features.csv
    - Masks: D:\000 - Data Tijmen\Pleural Samples\Analysis\{sample}\ROISet_tracks_{N}\roi_1_ext.mat
    - Output plots: C:\...\Results\Pleural Samples\Analysis\{sample}\ROI_C1_{N}\plots\
    
    Parameters:
    -----------
    pleural_data_root : str or Path
        Root folder for raw pleural sample data
    pleural_results_root : str or Path
        Root folder for processed pleural results (contains fingerprints)
    """
    print("="*80)
    print("PLEURAL TRACK DEPTH ANALYSIS")
    print("="*80)
    
    pleural_root = Path(pleural_data_root)
    if not pleural_root.exists():
        fallback_root = Path(__file__).resolve().parents[3] / "000 - Data Tijmen" / "Pleural Samples"
        if fallback_root.exists():
            print(f"Using fallback pleural data root: {fallback_root}")
            pleural_root = fallback_root
    results_root = Path(pleural_results_root)
    
    # Find all sample folders in Analysis directory
    analysis_path = pleural_root / "Analysis"
    if not analysis_path.exists():
        print(f"ERROR: Analysis directory not found: {analysis_path}")
        return
    sample_folders = sorted([f for f in analysis_path.iterdir() if f.is_dir()])
    
    print(f"\nFound {len(sample_folders)} sample folders")
    
    if len(sample_folders) == 0:
        print("ERROR: No sample folders found in Analysis directory")
        return
    
    # Process each ROI folder
    all_results = []
    processed_count = 0
    failed_count = 0
    
    # Global csv counter across all samples and all .mat files
    csv_num = 1
    
    for sample_folder in sample_folders:
        sample_name = sample_folder.name  # e.g., "20241018_Sample_3"
        print(f"\n{'='*80}")
        print(f"Processing sample: {sample_name}")
        print(f"{'='*80}")
        
        # Find all ROISet_tracks_* folders in this sample
        roi_folders_list = sorted([f for f in sample_folder.iterdir() 
                                   if f.is_dir() and f.name.startswith("ROISet_tracks_")])
        
        # Sort by numeric part of folder name
        def extract_folder_number(folder_path):
            folder_name = folder_path.name  # e.g., "ROISet_tracks_103"
            try:
                return int(folder_name.replace("ROISet_tracks_", ""))
            except ValueError:
                return float('inf')
        
        roi_folders = sorted(roi_folders_list, key=extract_folder_number)
        
        print(f"Found {len(roi_folders)} ROI folders in this sample")
        
        # Process each ROI folder in this sample
        for folder_idx, roi_folder in enumerate(roi_folders, start=1):
            roi_folder_name = roi_folder.name  # e.g., "ROISet_tracks_5"
            
            # Find all .mat files in this folder
            mat_files = sorted(roi_folder.glob("*.mat"))
            
            if not mat_files:
                print(f"\n  [{folder_idx}] {roi_folder_name}: WARNING - No .mat files found")
                continue
            
            print(f"\n  [{folder_idx}] {roi_folder_name}: Found {len(mat_files)} .mat file(s)")
            
            # Process each .mat file in this folder
            for mat_idx, mat_file in enumerate(mat_files, start=1):
                # For multiple .mat files, they are named roi_1_ext.mat, roi_2_ext.mat, etc.
                expected_mat_name = f"roi_{mat_idx}_ext.mat"
                
                # Construct paths using global csv_num counter
                raw_file = sample_folder / f"ROI_C1_{csv_num}.csv"
                fingerprint_folder = results_root / "Analysis" / sample_name / f"ROI_C1_{csv_num}"
                fingerprint_file = fingerprint_folder / f"ROI_C1_{csv_num}_all_tracks_features.csv"
                
                # Check if files exist
                if not raw_file.exists():
                    print(f"      [{csv_num}] WARNING: Raw file not found: {raw_file.name}")
                    csv_num += 1
                    failed_count += 1
                    continue
                
                if not fingerprint_file.exists():
                    print(f"      [{csv_num}] WARNING: Fingerprint file not found: {fingerprint_file.name}")
                    csv_num += 1
                    failed_count += 1
                    continue
                
                # Create output subfolder within the fingerprint folder: {fingerprint_folder}/plots/
                roi_output_dir = fingerprint_folder / "plots"
                
                print(f"      [{csv_num}] Processing ROI_C1_{csv_num} (mat: {expected_mat_name})")
                print(f"          Raw file: {raw_file.name}")
                print(f"          Fingerprint folder: {fingerprint_folder.name}")
                
                # Process the ROI
                roi_plot_name = f"ROI_C1_{csv_num}"
                result = process_roi(
                    roi_folder=roi_folder,
                    raw_file=raw_file,
                    fingerprint_file=fingerprint_file,
                    output_dir=roi_output_dir,
                    roi_name=roi_plot_name,
                    mat_file_to_use=mat_file
                )
                
                if result is not None:
                    all_results.append(result)
                    processed_count += 1
                    print(f"          ✓ Successfully processed")
                else:
                    failed_count += 1
                    print(f"          ✗ Processing failed")
                
                # Increment csv counter after each .mat file processed
                csv_num += 1
    
    # ============================================================================
    # GLOBAL ANALYSIS: Aggregate results across all ROIs
    # ============================================================================
    print("\n" + "="*80)
    print("GLOBAL ANALYSIS: Aggregating results across all ROIs")
    print("="*80)
    
    if all_results:
        # Create global output directory
        global_output_dir = results_root / "Analysis" / "GLOBAL_ANALYSIS"
        
        # Get feature columns for global analysis
        feature_cols = [f for f in FP_NAMES if f != 'median_photon_count']
        
        # Create global correlations heatmap
        create_global_correlations_heatmap(all_results, feature_cols, global_output_dir, 
                                           title='Global Pleural Dataset')
        
        # Create global depth distributions
        create_global_depth_distribution(all_results, {}, global_output_dir, 
                                        title='Global Pleural Dataset')
        
        # Create global summary statistics
        create_global_summary_statistics(all_results, results_root, global_output_dir,
                                        title='Global Pleural Dataset')
        
        print(f"\n  Global analysis saved to: {global_output_dir}")
    
    print("\n" + "="*80)
    print("ANALYSIS COMPLETE")
    print(f"Successfully processed: {processed_count} ROIs")
    print(f"Failed: {failed_count} ROIs")
    print(f"Per-ROI results saved to: {results_root}/Analysis/{{sample}}/ROI_C1_{{N}}/plots/")
    print(f"Global analysis saved to: {results_root}/Analysis/GLOBAL_ANALYSIS/")
    print("="*80)


if __name__ == "__main__":
    # Run analysis
    run_pleural_depth_analysis()

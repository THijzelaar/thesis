"""
Photon Count Analysis - Pleural Samples

Analyzes the relationship between photon counts (localization precision proxy) and
fingerprint features using UMAP visualization.

Photon count is column 7 in raw tracking CSV files and serves as a measure
of localization precision - higher photon counts indicate better localized positions.

This script:
1. Loads raw tracking data and extracts photon counts per track
2. Loads fingerprint features for each track
3. Creates UMAP visualization of fingerprints colored by photon counts
4. Analyzes photon count correlations with fingerprint features
5. Identifies fingerprint characteristics associated with high/low photon counts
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
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import DBSCAN, KMeans, HDBSCAN
from sklearn.neighbors import NearestNeighbors
import umap

# Import from utils
from utils import (
    FP_NAMES, load_patient_data, load_matched_track_fingerprint_data,
    plot_umap_feature, plot_distribution_comparison, setup_plot_style,
    rank_features_by_discriminability, compute_correlation_matrix,
    output_photon,
)
from utils.config import data_input_pleural, results_base_pleural
from utils.color_config import get_patient_colormap, get_state_color

warnings.filterwarnings('ignore')
setup_plot_style('paper')

# ============================================================================
# ANALYSIS PARAMETERS
# ============================================================================

# Analysis parameters
GRID_RESOLUTION = 10  # Number of grid cells per dimension for spatial binning
DENSITY_RADIUS = 1.0  # Radius (in µm) for density estimation around each point
N_SPATIAL_CLUSTERS = 5  # Number of spatial regions to identify
MIN_TRACKS_PER_REGION = 5  # Minimum tracks in a region for analysis


# ============================================================================
# CORE FUNCTIONS
# ============================================================================

def load_raw_tracking_data_with_photons(raw_csv_path):
    """
    Load raw tracking data with PHOTON COUNTS.
    
    NOTE: This is a CUSTOM variant that extracts photon count information.
    For standard data loading without photon counts, use utils.load_raw_tracking_data()
    
    Photon count is column 7 (index 7) in the CSV file.
    This custom loader is specifically designed for photon-based analysis workflows.
    
    Parameters:
    -----------
    raw_csv_path : str or Path
        Path to raw CSV file with tracking data (must include photon count column)
        
    Returns:
    --------
    tuple : (tracks_dict, photon_counts_dict, metadata)
        tracks_dict: dict with track_id as key, array of (x, y, z) positions as value
        photon_counts_dict: dict with track_id as key, array of photon counts as value
        metadata: dict with cell-level information
    """
    print(f"Loading raw tracking data with photon counts from: {raw_csv_path}")
    
    try:
        file_str = str(raw_csv_path).lower()
        
        # Check if the dataset is 'nanofitins'
        if 'nanofitins' in file_str:
            print("  Detected 'nanofitins' dataset. Adjusting column mapping...")
            x_col, y_col, particle_col = 4, 5, 2  # Python indices for x, y, particle
            frame_col = None  # Will create synthetic frame column

            # Load the CSV file
            df = pd.read_csv(raw_csv_path, header=None)
            print(f"  Successfully read CSV with {len(df)} rows")

            # Rename columns for processing
            df.rename(columns={
                x_col: 'x',
                y_col: 'y',
                particle_col: 'particle',
                7: 'photon_count'  # Column 7 is photon count
            }, inplace=True)

            # Create a synthetic frame column
            df['frame'] = df.groupby('particle').cumcount()
            print("  Synthetic 'frame' column created")

            df['x'] = df['x'] * 0.117  
            df['y'] = df['y'] * 0.117
            df['z'] = 0.0  # Add z coordinate (not present in nanofitins)
            
        # PLEURAL SAMPLES FORMAT
        elif 'pleural samples' in file_str:
            print("  Detected 'pleural samples' dataset. Adjusting column mapping...")
            x_col, y_col, particle_col = 4, 5, 2
            frame_col = 1
            
            # Load the CSV file
            df = pd.read_csv(raw_csv_path, header=None)
            print(f"  Successfully read CSV with {len(df)} rows")

            # Rename columns for processing
            df.rename(columns={
                x_col: 'x',
                y_col: 'y',
                particle_col: 'particle',
                frame_col: 'frame',
                7: 'photon_count'  # Column 7 is photon count
            }, inplace=True)

            df['x'] = df['x'] / 1000 
            df['y'] = df['y'] / 1000
            df['z'] = 0.0  # Add z coordinate
            
        # CELL LINES / LEUKEMIA FORMAT - Fixed 10-column format
        elif 'cell lines' in file_str or 'leukemia' in file_str:
            print("  Detected Cell Lines/Leukemia format (10 fixed columns)")
            # Set proper column names for Cell Lines/Leukemia files
            columns = ['Channel Index', 'Frame', 'Track ID', 'Steps', 'X (nm)', 'Y (nm)', 'Z (nm)', 
                      'Photon Count', 'Diffusion coeff. (um^2/s)', 'Total Displacement']
            df = pd.read_csv(raw_csv_path)
            df.columns = columns
            
            # Rename to standard names
            df = df.rename(columns={
                'X (nm)': 'x',
                'Y (nm)': 'y',
                'Z (nm)': 'z',
                'Track ID': 'particle',
                'Frame': 'frame',
                'Photon Count': 'photon_count'
            })
            
            # Convert nm to µm
            df['x'] = df['x'] / 1000.0
            df['y'] = df['y'] / 1000.0
            df['z'] = df['z'] / 1000.0
        
        # STANDARD FORMAT - Already has x, y, particle columns
        else:
            print("  Using standard format (auto-detect)")
            df = pd.read_csv(raw_csv_path)
            
            if 'X (nm)' in df.columns:
                # Tracking software format
                df = df.rename(columns={
                    'X (nm)': 'x',
                    'Y (nm)': 'y',
                    'Z (nm)': 'z' if 'Z (nm)' in df.columns else None,
                    'Track ID': 'particle',
                    'Frame': 'frame',
                    'Photon Count': 'photon_count'
                })
                # Convert nm to µm
                df['x'] = df['x'] / 1000.0
                df['y'] = df['y'] / 1000.0
                if 'z' in df.columns:
                    df['z'] = df['z'] / 1000.0
        
        # Validate required columns
        if 'x' not in df.columns or 'y' not in df.columns:
            print(f"  ✗ Error: Could not detect position columns (x, y)")
            print(f"    Available columns: {list(df.columns)}")
            return None, None, None, None
        
        if 'particle' not in df.columns:
            print(f"  ✗ Error: Could not detect particle/track ID column")
            print(f"    Available columns: {list(df.columns)}")
            return None, None, None, None
        
        if 'photon_count' not in df.columns:
            print(f"  ✗ Error: Could not detect photon count column")
            print(f"    Available columns: {list(df.columns)}")
            return None, None, None, None
        
        # Ensure z coordinate exists (add 0 if not present)
        if 'z' not in df.columns:
            df['z'] = 0.0
        
        # Ensure frame column exists
        if 'frame' not in df.columns:
            df['frame'] = df.groupby('particle').cumcount()
        
        # Sort by particle and frame
        df = df.sort_values(by=['particle', 'frame']).reset_index(drop=True)
        
        # Extract tracks, photon counts, and track lengths
        tracks_dict = {}
        photon_counts_dict = {}
        track_lengths_dict = {}
        
        for particle_id, group in df.groupby('particle'):
            positions = group[['x', 'y', 'z']].values.astype(float)
            photons = group['photon_count'].values.astype(float)
            # Keep all tracks (don't filter by length here - filtering happens later)
            tracks_dict[particle_id] = positions
            photon_counts_dict[particle_id] = photons
            track_lengths_dict[particle_id] = len(positions)  # Number of frames in track
        
        print(f"  ✓ Loaded {len(tracks_dict)} total tracks with photon counts")
        
        # Count tracks by length
        len_2 = sum(1 for pos in tracks_dict.values() if len(pos) == 2)
        len_3_plus = sum(1 for pos in tracks_dict.values() if len(pos) >= 3)
        print(f"    - With 2 points: {len_2}")
        print(f"    - With 3+ points: {len_3_plus}")
        
        # Photon statistics
        all_photons = np.concatenate([photon_counts_dict[tid] for tid in tracks_dict.keys()])
        print(f"  Photon count statistics:")
        print(f"    - Mean: {all_photons.mean():.1f}")
        print(f"    - Std: {all_photons.std():.1f}")
        print(f"    - Min: {all_photons.min():.0f}")
        print(f"    - Max: {all_photons.max():.0f}")
        
        # Track length statistics
        all_lengths = np.array(list(track_lengths_dict.values()))
        print(f"  Track length statistics:")
        print(f"    - Mean: {all_lengths.mean():.1f}")
        print(f"    - Std: {all_lengths.std():.1f}")
        print(f"    - Min: {all_lengths.min():.0f}")
        print(f"    - Max: {all_lengths.max():.0f}")
        
        metadata = {
            'n_frames': int(df['frame'].max() - df['frame'].min() + 1) if 'frame' in df.columns else 0,
            'n_particles': len(tracks_dict),
            'total_positions': len(df),
            'n_tracks_2pts': len_2,
            'n_tracks_3plus': len_3_plus,
            'photon_mean': all_photons.mean(),
            'photon_std': all_photons.std(),
            'photon_min': all_photons.min(),
            'photon_max': all_photons.max(),
            'length_mean': all_lengths.mean(),
            'length_std': all_lengths.std(),
            'length_min': all_lengths.min(),
            'length_max': all_lengths.max()
        }
        
        return tracks_dict, photon_counts_dict, track_lengths_dict, metadata
        
    except Exception as e:
        print(f"  ✗ Error loading tracking data: {e}")
        import traceback
        traceback.print_exc()
        return None, None, None, None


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
        print(f"  ✓ Loaded {len(df)} rows and {len(df.columns)} features")
        return df
        
    except Exception as e:
        print(f"  ✗ Error loading fingerprint features: {e}")
        return None


def compute_track_centroids(tracks_dict):
    """
    Compute centroid position for each track.
    
    Parameters:
    -----------
    tracks_dict : dict
        Dictionary with track positions
        
    Returns:
    --------
    dict : track_id -> centroid position (x, y, z)
    """
    centroids = {}
    for track_id, positions in tracks_dict.items():
        centroids[track_id] = np.mean(positions, axis=0)
    return centroids


def compute_mean_photon_count(photon_counts_dict, track_ids):
    """
    Compute mean photon count for each track.
    
    Parameters:
    -----------
    photon_counts_dict : dict
        Dictionary with photon count arrays per track
    track_ids : list
        List of track IDs to process
        
    Returns:
    --------
    np.ndarray : Mean photon count for each track
    """
    mean_photons = []
    for track_id in track_ids:
        if track_id in photon_counts_dict:
            photons = photon_counts_dict[track_id]
            mean_photons.append(np.mean(photons))
        else:
            mean_photons.append(np.nan)
    
    return np.array(mean_photons)


def compute_photon_statistics(photon_counts_dict, track_ids):
    """
    Compute multiple photon statistics for each track.
    
    Parameters:
    -----------
    photon_counts_dict : dict
        Dictionary with photon count arrays per track
    track_ids : list
        List of track IDs to process
        
    Returns:
    --------
    dict : Dictionary with arrays for each statistic
        - 'mean': mean photon count
        - 'max': maximum photon count
        - 'min': minimum photon count
        - 'std': standard deviation of photon counts
        - 'median': median photon count
    """
    stats = {
        'mean': [],
        'max': [],
        'min': [],
        'std': [],
        'median': []
    }
    
    for track_id in track_ids:
        if track_id in photon_counts_dict:
            photons = photon_counts_dict[track_id]
            if len(photons) > 0:
                stats['mean'].append(np.mean(photons))
                stats['max'].append(np.max(photons))
                stats['min'].append(np.min(photons))
                stats['std'].append(np.std(photons))
                stats['median'].append(np.median(photons))
            else:
                for key in stats:
                    stats[key].append(np.nan)
        else:
            for key in stats:
                stats[key].append(np.nan)
    
    # Convert to numpy arrays
    for key in stats:
        stats[key] = np.array(stats[key])
    
    return stats


def compute_track_length_statistics(track_lengths_dict, track_ids):
    """
    Compute track length statistics for each track.
    Track lengths are scalar values (number of frames), not arrays.
    
    Parameters:
    -----------
    track_lengths_dict : dict
        Dictionary with track length (scalar) per track
    track_ids : list
        List of track IDs to process
        
    Returns:
    --------
    dict : Dictionary with arrays for each statistic
        - 'length': the actual track length
        - 'length_squared': length squared (for variance-like measure)
    """
    lengths = []
    
    for track_id in track_ids:
        if track_id in track_lengths_dict:
            length = track_lengths_dict[track_id]
            lengths.append(length)
        else:
            lengths.append(np.nan)
    
    # For track length (scalar), we just return the length itself
    # We don't compute mean/max/min/std of a single value per track
    # Instead, we'll duplicate the length across the 5 statistics for consistency
    stats = {
        'mean': np.array(lengths),      # Length itself
        'max': np.array(lengths),       # Length itself (duplicated for visualization consistency)
        'min': np.array(lengths),       # Length itself (duplicated for visualization consistency)
        'std': np.full_like(np.array(lengths, dtype=float), np.nan),  # N/A for scalar
        'median': np.array(lengths)     # Length itself (duplicated for visualization consistency)
    }
    
    return stats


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


def analyze_photon_position_correlation(centroids_array, photon_counts_array):
    """
    Analyze how photon counts relate to track positions (XY only).
    
    Parameters:
    -----------
    centroids_array : np.ndarray
        (N, 3) array of centroid positions
    photon_counts_array : np.ndarray
        (N,) array of mean photon counts
        
    Returns:
    --------
    dict : Correlation results for x and y dimensions
    """
    print("\nAnalyzing photon count - position correlations...")
    
    results = {}
    n_tracks = len(centroids_array)
    
    # For each dimension (x, y only - no z since not measured)
    dimensions = ['x', 'y'] if centroids_array.shape[1] >= 2 else ['x']
    
    for dim_idx, dim_name in enumerate(dimensions):
        dim_positions = centroids_array[:, dim_idx]
        
        # Remove NaN values
        valid_mask = np.isfinite(photon_counts_array) & np.isfinite(dim_positions)
        if np.sum(valid_mask) < 3:
            results[dim_name] = None
            continue
        
        valid_photons = photon_counts_array[valid_mask]
        valid_positions = dim_positions[valid_mask]
        
        # Compute correlation
        corr, p_value = stats.spearmanr(valid_positions, valid_photons)
        
        results[dim_name] = {
            'correlation': corr,
            'p_value': p_value,
            'significant': p_value < 0.05,
            'n_valid': np.sum(valid_mask)
        }
        
        print(f"  {dim_name}: r={corr:.3f}, p={p_value:.2e}, significant={p_value < 0.05}")
    
    return results


def analyze_photon_density_correlation(centroids_array, photon_counts_array, radius=DENSITY_RADIUS):
    """
    Analyze relationship between photon counts and local track density.
    
    Parameters:
    -----------
    centroids_array : np.ndarray
        (N, 3) array of centroid positions
    photon_counts_array : np.ndarray
        (N,) array of mean photon counts
    radius : float
        Radius for density estimation
        
    Returns:
    --------
    dict : Correlation results
    """
    print("\nAnalyzing photon count - density correlation...")
    
    # Compute local density
    densities = compute_spatial_density(centroids_array, radius=radius)
    
    # Remove NaN values
    valid_mask = np.isfinite(photon_counts_array) & np.isfinite(densities)
    if np.sum(valid_mask) < 3:
        print("  Not enough valid data points")
        return None
    
    valid_photons = photon_counts_array[valid_mask]
    valid_densities = densities[valid_mask]
    
    # Compute correlation
    corr, p_value = stats.spearmanr(valid_densities, valid_photons)
    
    result = {
        'correlation': corr,
        'p_value': p_value,
        'significant': p_value < 0.05,
        'n_valid': np.sum(valid_mask)
    }
    
    print(f"  Density vs Photons: r={corr:.3f}, p={p_value:.2e}, significant={p_value < 0.05}")
    
    return result


def analyze_photon_fingerprint_correlations(photon_counts_array, fingerprints_df, feature_cols):
    """
    Analyze correlations between photon counts and fingerprint features.
    
    Parameters:
    -----------
    photon_counts_array : np.ndarray
        (N,) array of mean photon counts
    fingerprints_df : pd.DataFrame
        Fingerprint features
    feature_cols : list
        Feature columns to analyze
        
    Returns:
    --------
    dict : Correlation results for each feature
    """
    print("\nAnalyzing photon count - fingerprint feature correlations...")
    
    correlations = {}
    
    for feature in feature_cols:
        if feature not in fingerprints_df.columns:
            continue
        
        feature_values = fingerprints_df[feature].values[:len(photon_counts_array)]
        
        # Remove NaN values
        valid_mask = np.isfinite(feature_values) & np.isfinite(photon_counts_array)
        if np.sum(valid_mask) < 3:
            continue
        
        valid_features = feature_values[valid_mask]
        valid_photons = photon_counts_array[valid_mask]
        
        # Compute correlation
        corr, p_value = stats.spearmanr(valid_photons, valid_features)
        
        correlations[feature] = {
            'correlation': corr,
            'p_value': p_value,
            'significant': p_value < 0.05
        }
    
    # Print top correlations
    sorted_corrs = sorted(correlations.items(), key=lambda x: abs(x[1]['correlation']), reverse=True)
    print(f"  Top 10 correlations:")
    for feature, metrics in sorted_corrs[:10]:
        sig = "✓" if metrics['significant'] else ""
        print(f"    {feature:20} r={metrics['correlation']:7.3f}, p={metrics['p_value']:.2e} {sig}")
    
    return correlations


def create_photon_spatial_heatmap(centroids_array, photon_counts_array, output_dir):
    """
    Create 2D heatmap showing photon count distribution in space (XY only).
    
    Parameters:
    -----------
    centroids_array : np.ndarray
        (N, 3) array of centroid positions
    photon_counts_array : np.ndarray
        (N,) array of photon counts
    output_dir : str or Path
        Output directory
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    print(f"\nCreating photon count spatial heatmap...")
    
    # Remove invalid values
    valid_mask = np.isfinite(photon_counts_array)
    valid_photons = photon_counts_array[valid_mask]
    valid_positions = centroids_array[valid_mask]
    
    if len(valid_photons) < 3:
        print("  Not enough valid data points")
        return
    
    fig, ax = plt.subplots(figsize=(10, 8))
    
    scatter = ax.scatter(valid_positions[:, 0], valid_positions[:, 1], 
                        c=valid_photons, cmap='plasma', s=80, alpha=0.6, 
                        edgecolors='black', linewidth=0.5)
    ax.set_xlabel('X (µm)', fontweight='bold', fontsize=FONT_SIZES['label'])
    ax.set_ylabel('Y (µm)', fontweight='bold', fontsize=FONT_SIZES['label'])
    ax.set_title('Photon Count Spatial Distribution (XY)', fontweight='bold', fontsize=FONT_SIZES['subtitle'])
    cbar = plt.colorbar(scatter, ax=ax)
    cbar.set_label('Mean Photon Count', fontweight='bold')
    
    plt.tight_layout()
    plt.savefig(output_dir / 'photon_spatial_heatmap.png', dpi=150, bbox_inches='tight', format='png')
    plt.close()
    
    print(f"  ✓ Saved: photon_spatial_heatmap.png")


def create_photon_distributions_comparison(photon_counts_array, fingerprints_df, feature_cols, output_dir):
    """
    Create comparison plots of photon counts vs fingerprint features.
    
    Parameters:
    -----------
    photon_counts_array : np.ndarray
        (N,) array of photon counts
    fingerprints_df : pd.DataFrame
        Fingerprint features
    feature_cols : list
        Features to plot
    output_dir : str or Path
        Output directory
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    print(f"\nCreating photon count vs feature plots...")
    
    # Select top 12 features
    features_to_plot = feature_cols[:12]
    
    # Percentage features (perc_ND, perc_DM, perc_CD, perc_SD)
    perc_features = ['perc_ND', 'perc_DM', 'perc_CD', 'perc_SD']
    perc_to_plot = [f for f in perc_features if f in fingerprints_df.columns]
    
    # Create figure with 4 rows and 4 columns (first 3 rows for main features, last row for percentage features)
    fig, axes = plt.subplots(4, 4, figsize=(16, 16))
    axes = axes.flatten()
    
    # Plot main features (first 12 subplots)
    for ax_idx, feature in enumerate(features_to_plot):
        if feature not in fingerprints_df.columns:
            axes[ax_idx].set_visible(False)
            continue
        
        feature_values = fingerprints_df[feature].values[:len(photon_counts_array)]
        
        valid_mask = np.isfinite(feature_values) & np.isfinite(photon_counts_array)
        if np.sum(valid_mask) < 3:
            axes[ax_idx].set_visible(False)
            continue
        
        valid_photons = photon_counts_array[valid_mask]
        valid_features = feature_values[valid_mask]
        
        # Scatter plot
        axes[ax_idx].scatter(valid_photons, valid_features, alpha=0.5, s=30, 
                            edgecolors='black', linewidth=0.3)
        axes[ax_idx].set_xlabel('Photon Count', fontsize=FONT_SIZES['annotation'])
        axes[ax_idx].set_ylabel(feature, fontsize=FONT_SIZES['annotation'])
        axes[ax_idx].set_title(feature, fontsize=FONT_SIZES['tick'], fontweight='bold')
        axes[ax_idx].grid(True, alpha=0.3)
        
        # Compute correlation
        corr, p_value = stats.spearmanr(valid_photons, valid_features)
        sig = "✓" if p_value < 0.05 else ""
        axes[ax_idx].text(0.05, 0.95, f'r={corr:.3f}\np={p_value:.2e}{sig}', 
                         transform=axes[ax_idx].transAxes, fontsize=FONT_SIZES['annotation'], verticalalignment='top',
                         bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
    
    # Plot percentage features (row 4, subplots 13-16)
    perc_ax_start = 12
    for perc_idx, feature in enumerate(perc_to_plot):
        ax_idx = perc_ax_start + perc_idx
        
        if feature not in fingerprints_df.columns:
            axes[ax_idx].set_visible(False)
            continue
        
        feature_values = fingerprints_df[feature].values[:len(photon_counts_array)]
        
        valid_mask = np.isfinite(feature_values) & np.isfinite(photon_counts_array)
        if np.sum(valid_mask) < 3:
            axes[ax_idx].set_visible(False)
            continue
        
        valid_photons = photon_counts_array[valid_mask]
        valid_features = feature_values[valid_mask]
        
        # Scatter plot with different color for percentage features
        axes[ax_idx].scatter(valid_photons, valid_features, alpha=0.5, s=30, 
                            c='forestgreen', edgecolors='darkgreen', linewidth=0.3)
        axes[ax_idx].set_xlabel('Photon Count', fontsize=FONT_SIZES['annotation'])
        axes[ax_idx].set_ylabel(feature, fontsize=FONT_SIZES['annotation'])
        axes[ax_idx].set_title(feature, fontsize=FONT_SIZES['tick'], fontweight='bold', color='darkgreen')
        axes[ax_idx].grid(True, alpha=0.3)
        
        # Compute correlation
        corr, p_value = stats.spearmanr(valid_photons, valid_features)
        sig = "✓" if p_value < 0.05 else ""
        axes[ax_idx].text(0.05, 0.95, f'r={corr:.3f}\np={p_value:.2e}{sig}', 
                         transform=axes[ax_idx].transAxes, fontsize=FONT_SIZES['annotation'], verticalalignment='top',
                         bbox=dict(boxstyle='round', facecolor='lightgreen', alpha=0.5))
    
    # Hide empty subplots
    for ax_idx in range(perc_ax_start + len(perc_to_plot), len(axes)):
        axes[ax_idx].set_visible(False)
    
    plt.tight_layout()
    plt.savefig(output_dir / 'photon_vs_features.png', dpi=150, bbox_inches='tight', format='png')
    plt.close()
    
    print(f"  ✓ Saved: photon_vs_features.png (12 main features + {len(perc_to_plot)} percentage features)")


def create_photon_distribution_histogram(photon_counts_array, output_dir):
    """
    Create histogram of photon count distribution.
    
    Parameters:
    -----------
    photon_counts_array : np.ndarray
        (N,) array of photon counts
    output_dir : str or Path
        Output directory
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    print(f"\nCreating photon count distribution histogram...")
    
    valid_photons = photon_counts_array[np.isfinite(photon_counts_array)]
    
    if len(valid_photons) < 3:
        print("  Not enough valid data points")
        return
    
    fig, ax = plt.subplots(figsize=(12, 6))
    
    ax.hist(valid_photons, bins=50, color='steelblue', alpha=0.7, edgecolor='black', linewidth=0.5)
    ax.axvline(valid_photons.mean(), color='red', linestyle='--', linewidth=2, label=f'Mean: {valid_photons.mean():.1f}')
    ax.axvline(np.median(valid_photons), color='green', linestyle='--', linewidth=2, label=f'Median: {np.median(valid_photons):.1f}')
    ax.set_xlabel('Photon Count', fontweight='bold', fontsize=FONT_SIZES['label'])
    ax.set_ylabel('Frequency', fontweight='bold', fontsize=FONT_SIZES['label'])
    ax.set_title('Photon Count Distribution', fontweight='bold', fontsize=FONT_SIZES['subtitle'])
    ax.legend(fontsize=FONT_SIZES['label'])
    ax.grid(True, alpha=0.3, axis='y')
    
    plt.tight_layout()
    plt.savefig(output_dir / 'photon_distribution.png', dpi=150, bbox_inches='tight', format='png')
    plt.close()
    
    print(f"  ✓ Saved: photon_distribution.png")


def create_umap_photon_visualization(fingerprints_df, photon_counts_array, output_dir, patient_col=None):
    """
    Create UMAP visualization of fingerprints colored by photon counts.
    
    Parameters:
    -----------
    fingerprints_df : pd.DataFrame
        Dataframe with fingerprint features
    photon_counts_array : np.ndarray
        Array of photon counts for each track
    output_dir : Path or str
        Directory to save the visualization
    patient_col : str, optional
        If provided, show patient separation as well
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    print(f"\n  Creating UMAP visualization (n={len(fingerprints_df)} tracks)...")
    
    # Get feature columns - only use those in FP_NAMES
    feature_cols = [col for col in FP_NAMES if col in fingerprints_df.columns]
    
    if len(feature_cols) == 0:
        print(f"  ✗ No valid features from FP_NAMES found in fingerprints")
        return
    
    print(f"  Using {len(feature_cols)} features: {feature_cols}")
    X = fingerprints_df[feature_cols].values
    
    # Handle NaN and inf values
    X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
    
    # Standardize features
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    # Remove all-zero columns
    zero_cols = np.all(X_scaled == 0, axis=0)
    X_scaled = X_scaled[:, ~zero_cols]
    
    if X_scaled.shape[1] == 0:
        print(f"  ✗ No valid features found after preprocessing")
        return
    
    print(f"  Computing UMAP embedding on {X_scaled.shape[1]} features...")
    
    # Compute UMAP
    try:
        reducer = umap.UMAP(n_components=2, n_neighbors=15, min_dist=0.1, 
                           metric='euclidean', random_state=42, n_jobs=-1)
        X_umap = reducer.fit_transform(X_scaled)
    except Exception as e:
        print(f"  ✗ UMAP failed: {e}")
        return
    
    # Create figure with photon coloring
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    
    # Panel 1: UMAP colored by photon counts (log scale)
    ax = axes[0]
    # Use log scale for photon counts to better visualize spread
    photon_counts_log = np.log10(np.maximum(photon_counts_array, 1))  # Avoid log(0)
    scatter = ax.scatter(X_umap[:, 0], X_umap[:, 1], c=photon_counts_log, 
                        cmap='plasma', s=20, alpha=0.6, edgecolors='none')
    ax.set_xlabel('UMAP 1', fontsize=FONT_SIZES['label'], fontweight='bold')
    ax.set_ylabel('UMAP 2', fontsize=FONT_SIZES['label'], fontweight='bold')
    ax.set_title('Fingerprints colored by Photon Count (log10)', fontsize=FONT_SIZES['subtitle'], fontweight='bold')
    ax.grid(True, alpha=0.3)
    cbar = plt.colorbar(scatter, ax=ax)
    cbar.set_label('Log10(Photon Count)', fontsize=FONT_SIZES['label'])
    
    # Panel 2: UMAP colored by patient (if available)
    ax = axes[1]
    if patient_col is not None and patient_col in fingerprints_df.columns:
        patients = fingerprints_df[patient_col].values
        unique_patients = np.unique(patients)
        colors = plt.cm.tab10(np.linspace(0, 1, len(unique_patients)))
        
        for i, patient in enumerate(unique_patients):
            mask = patients == patient
            ax.scatter(X_umap[mask, 0], X_umap[mask, 1], c=[colors[i]], 
                      label=patient, s=20, alpha=0.6, edgecolors='none')
        
        ax.set_xlabel('UMAP 1', fontsize=FONT_SIZES['label'], fontweight='bold')
        ax.set_ylabel('UMAP 2', fontsize=FONT_SIZES['label'], fontweight='bold')
        ax.set_title('Fingerprints colored by Patient', fontsize=FONT_SIZES['subtitle'], fontweight='bold')
        ax.legend(fontsize=FONT_SIZES['tick'], loc='best')
        ax.grid(True, alpha=0.3)
    else:
        # If no patient info, show density
        from scipy.stats import gaussian_kde
        try:
            xy = np.vstack([X_umap[:, 0], X_umap[:, 1]])
            z = gaussian_kde(xy)(xy)
            scatter = ax.scatter(X_umap[:, 0], X_umap[:, 1], c=z, 
                                cmap='viridis', s=20, alpha=0.6, edgecolors='none')
            ax.set_xlabel('UMAP 1', fontsize=FONT_SIZES['label'], fontweight='bold')
            ax.set_ylabel('UMAP 2', fontsize=FONT_SIZES['label'], fontweight='bold')
            ax.set_title('Fingerprints colored by Density', fontsize=FONT_SIZES['subtitle'], fontweight='bold')
            ax.grid(True, alpha=0.3)
            cbar = plt.colorbar(scatter, ax=ax)
            cbar.set_label('Density', fontsize=FONT_SIZES['label'])
        except:
            ax.text(0.5, 0.5, 'No patient information available', 
                   ha='center', va='center', transform=ax.transAxes)
            ax.set_xlim(-1, 1)
            ax.set_ylim(-1, 1)
    
    plt.tight_layout()
    plt.savefig(output_dir / 'umap_photon_visualization.png', dpi=150, bbox_inches='tight')
    plt.close()
    
    print(f"  ✓ Saved: umap_photon_visualization.png")


def create_umap_photon_statistics_visualizations(fingerprints_df, photon_stats_dict, output_dir):
    """
    Create UMAP visualizations for all photon statistics (mean, max, min, std, median).
    
    Parameters:
    -----------
    fingerprints_df : pd.DataFrame
        Dataframe with fingerprint features
    photon_stats_dict : dict
        Dictionary with photon statistics arrays (from compute_photon_statistics)
    output_dir : Path or str
        Directory to save the visualizations
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    print(f"\n  Creating UMAP visualizations for photon statistics...")
    
    # Get feature columns - only use those in FP_NAMES
    feature_cols = [col for col in FP_NAMES if col in fingerprints_df.columns]
    
    if len(feature_cols) == 0:
        print(f"  ✗ No valid features from FP_NAMES found in fingerprints")
        return
    
    X = fingerprints_df[feature_cols].values
    
    # Handle NaN and inf values
    X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
    
    # Standardize features
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    # Remove all-zero columns
    zero_cols = np.all(X_scaled == 0, axis=0)
    X_scaled = X_scaled[:, ~zero_cols]
    
    if X_scaled.shape[1] == 0:
        print(f"  ✗ No valid features found after preprocessing")
        return
    
    print(f"  Computing UMAP embedding...")
    
    # Compute UMAP
    try:
        reducer = umap.UMAP(n_components=2, n_neighbors=15, min_dist=0.1, 
                           metric='euclidean', random_state=42, n_jobs=-1)
        X_umap = reducer.fit_transform(X_scaled)
    except Exception as e:
        print(f"  ✗ UMAP failed: {e}")
        return
    
    # Statistics to visualize
    stat_names = ['mean', 'max', 'min', 'std', 'median']
    cmaps = ['plasma', 'viridis', 'cool', 'hot', 'twilight']
    
    # Create 5 subplots (2 rows: 3 on top, 2 on bottom)
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    axes = axes.flatten()
    
    for idx, (stat_name, cmap) in enumerate(zip(stat_names, cmaps)):
        ax = axes[idx]
        
        if stat_name not in photon_stats_dict:
            print(f"  ✗ Statistic '{stat_name}' not found in photon_stats_dict")
            ax.text(0.5, 0.5, f'Statistic "{stat_name}" not available', 
                   ha='center', va='center', transform=ax.transAxes)
            continue
        
        stat_array = photon_stats_dict[stat_name]
        
        # Remove invalid values
        valid_mask = np.isfinite(stat_array)
        if np.sum(valid_mask) == 0:
            ax.text(0.5, 0.5, f'No valid data for "{stat_name}"', 
                   ha='center', va='center', transform=ax.transAxes)
            continue
        
        # Use log scale for better visualization
        stat_array_log = np.log10(np.maximum(stat_array[valid_mask], 1))
        
        scatter = ax.scatter(X_umap[valid_mask, 0], X_umap[valid_mask, 1], 
                            c=stat_array_log, cmap=cmap, s=30, alpha=0.6, edgecolors='none')
        
        ax.set_xlabel('UMAP 1', fontsize=FONT_SIZES['label'], fontweight='bold')
        ax.set_ylabel('UMAP 2', fontsize=FONT_SIZES['label'], fontweight='bold')
        ax.set_title(f'Photon {stat_name.capitalize()} (log10)', fontsize=FONT_SIZES['label'], fontweight='bold')
        ax.grid(True, alpha=0.3)
        
        cbar = plt.colorbar(scatter, ax=ax)
        cbar.set_label(f'Log10({stat_name})', fontsize=FONT_SIZES['tick'])
        
        # Print statistics for this measure
        print(f"    {stat_name:8}: mean={np.mean(stat_array[valid_mask]):.1f}, "
              f"std={np.std(stat_array[valid_mask]):.1f}, "
              f"min={np.min(stat_array[valid_mask]):.1f}, "
              f"max={np.max(stat_array[valid_mask]):.1f}")
    
    # Hide the last subplot (6th one) since we only have 5 statistics
    axes[5].set_visible(False)
    
    plt.tight_layout()
    plt.savefig(output_dir / 'umap_photon_statistics.png', dpi=150, bbox_inches='tight', format='png')
    plt.close()
    
    print(f"  ✓ Saved: umap_photon_statistics.png")


def create_umap_track_length_visualization(fingerprints_df, track_lengths_array, output_dir, patient_col=None):
    """
    Create UMAP visualization of fingerprints colored by track length.
    
    Parameters:
    -----------
    fingerprints_df : pd.DataFrame
        Dataframe with fingerprint features
    track_lengths_array : np.ndarray
        Array of track lengths for each track
    output_dir : Path or str
        Directory to save the visualization
    patient_col : str, optional
        If provided, show patient separation as well
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    print(f"\n  Creating UMAP visualization for track lengths (n={len(fingerprints_df)} tracks)...")
    
    # Get feature columns - only use those in FP_NAMES
    feature_cols = [col for col in FP_NAMES if col in fingerprints_df.columns]
    
    if len(feature_cols) == 0:
        print(f"  ✗ No valid features from FP_NAMES found in fingerprints")
        return
    
    X = fingerprints_df[feature_cols].values
    
    # Handle NaN and inf values
    X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
    
    # Standardize features
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    # Remove all-zero columns
    zero_cols = np.all(X_scaled == 0, axis=0)
    X_scaled = X_scaled[:, ~zero_cols]
    
    if X_scaled.shape[1] == 0:
        print(f"  ✗ No valid features found after preprocessing")
        return
    
    print(f"  Computing UMAP embedding...")
    
    # Compute UMAP
    try:
        reducer = umap.UMAP(n_components=2, n_neighbors=15, min_dist=0.1, 
                           metric='euclidean', random_state=42, n_jobs=-1)
        X_umap = reducer.fit_transform(X_scaled)
    except Exception as e:
        print(f"  ✗ UMAP failed: {e}")
        return
    
    # Create figure
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    
    # Panel 1: UMAP colored by track length (log scale)
    ax = axes[0]
    track_lengths_log = np.log10(np.maximum(track_lengths_array, 1))  # Avoid log(0)
    scatter = ax.scatter(X_umap[:, 0], X_umap[:, 1], c=track_lengths_log, 
                        cmap='viridis', s=20, alpha=0.6, edgecolors='none')
    ax.set_xlabel('UMAP 1', fontsize=FONT_SIZES['label'], fontweight='bold')
    ax.set_ylabel('UMAP 2', fontsize=FONT_SIZES['label'], fontweight='bold')
    ax.set_title('Fingerprints colored by Track Length (log10)', fontsize=FONT_SIZES['subtitle'], fontweight='bold')
    ax.grid(True, alpha=0.3)
    cbar = plt.colorbar(scatter, ax=ax)
    cbar.set_label('Log10(Track Length)', fontsize=FONT_SIZES['label'])
    
    # Panel 2: UMAP colored by patient (if available)
    ax = axes[1]
    if patient_col is not None and patient_col in fingerprints_df.columns:
        patients = fingerprints_df[patient_col].values
        unique_patients = np.unique(patients)
        colors = plt.cm.tab10(np.linspace(0, 1, len(unique_patients)))
        
        for i, patient in enumerate(unique_patients):
            mask = patients == patient
            ax.scatter(X_umap[mask, 0], X_umap[mask, 1], c=[colors[i]], 
                      label=patient, s=20, alpha=0.6, edgecolors='none')
        
        ax.set_xlabel('UMAP 1', fontsize=FONT_SIZES['label'], fontweight='bold')
        ax.set_ylabel('UMAP 2', fontsize=FONT_SIZES['label'], fontweight='bold')
        ax.set_title('Fingerprints colored by Patient', fontsize=FONT_SIZES['subtitle'], fontweight='bold')
        ax.legend(fontsize=FONT_SIZES['tick'], loc='best')
        ax.grid(True, alpha=0.3)
    else:
        # Show density
        from scipy.stats import gaussian_kde
        try:
            xy = np.vstack([X_umap[:, 0], X_umap[:, 1]])
            z = gaussian_kde(xy)(xy)
            scatter = ax.scatter(X_umap[:, 0], X_umap[:, 1], c=z, 
                                cmap='plasma', s=20, alpha=0.6, edgecolors='none')
            ax.set_xlabel('UMAP 1', fontsize=FONT_SIZES['label'], fontweight='bold')
            ax.set_ylabel('UMAP 2', fontsize=FONT_SIZES['label'], fontweight='bold')
            ax.set_title('Fingerprints colored by Density', fontsize=FONT_SIZES['subtitle'], fontweight='bold')
            ax.grid(True, alpha=0.3)
            cbar = plt.colorbar(scatter, ax=ax)
            cbar.set_label('Density', fontsize=FONT_SIZES['label'])
        except:
            ax.text(0.5, 0.5, 'No patient information available', 
                   ha='center', va='center', transform=ax.transAxes)
            ax.set_xlim(-1, 1)
            ax.set_ylim(-1, 1)
    
    plt.tight_layout()
    plt.savefig(output_dir / 'umap_track_length_visualization.png', dpi=150, bbox_inches='tight')
    plt.close()
    
    print(f"  ✓ Saved: umap_track_length_visualization.png")
    
    # Print statistics
    valid_mask = np.isfinite(track_lengths_array)
    if np.sum(valid_mask) > 0:
        valid_lengths = track_lengths_array[valid_mask]
        print(f"  Track length statistics:")
        print(f"    Mean: {np.mean(valid_lengths):.1f}")
        print(f"    Std: {np.std(valid_lengths):.1f}")
        print(f"    Min: {np.min(valid_lengths):.0f}")
        print(f"    Max: {np.max(valid_lengths):.0f}")


def create_umap_with_photon_features(fingerprints_df, photon_counts_array, output_dir, patient_col=None):
    """
    Create UMAP that includes photon counts as part of the feature space.
    
    Parameters:
    -----------
    fingerprints_df : pd.DataFrame
        Dataframe with fingerprint features
    photon_counts_array : np.ndarray
        Array of photon counts for each track
    output_dir : Path or str
        Directory to save the visualization
    patient_col : str, optional
        If provided, show patient separation as well
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    print(f"\n  Creating UMAP with photon counts as features (n={len(fingerprints_df)} tracks)...")
    
    # Get feature columns
    feature_cols = [col for col in FP_NAMES if col in fingerprints_df.columns]
    
    if len(feature_cols) == 0:
        print(f"  ✗ No valid features from FP_NAMES found")
        return
    
    # Get fingerprint data
    X = fingerprints_df[feature_cols].values
    X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
    
    # Normalize photon counts to similar scale as fingerprint features
    photon_norm = (photon_counts_array - np.nanmin(photon_counts_array)) / (np.nanmax(photon_counts_array) - np.nanmin(photon_counts_array) + 1e-6)
    photon_norm = np.nan_to_num(photon_norm, nan=0.0)
    
    # Combine features with normalized photon counts
    X_combined = np.column_stack([X, photon_norm])
    
    # Standardize all features
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_combined)
    
    # Remove all-zero columns
    zero_cols = np.all(X_scaled == 0, axis=0)
    X_scaled = X_scaled[:, ~zero_cols]
    
    if X_scaled.shape[1] == 0:
        print(f"  ✗ No valid features found after preprocessing")
        return
    
    print(f"  Computing UMAP embedding with {X_scaled.shape[1]} features (including photon counts)...")
    
    # Compute UMAP
    try:
        reducer = umap.UMAP(n_components=2, n_neighbors=15, min_dist=0.1, 
                           metric='euclidean', random_state=42, n_jobs=-1)
        X_umap = reducer.fit_transform(X_scaled)
    except Exception as e:
        print(f"  ✗ UMAP failed: {e}")
        return
    
    # Create visualization
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    
    # Panel 1: Colored by photon counts
    ax = axes[0]
    photon_counts_log = np.log10(np.maximum(photon_counts_array, 1))
    scatter = ax.scatter(X_umap[:, 0], X_umap[:, 1], c=photon_counts_log, 
                        cmap='plasma', s=20, alpha=0.6, edgecolors='none')
    ax.set_xlabel('UMAP 1', fontsize=FONT_SIZES['label'], fontweight='bold')
    ax.set_ylabel('UMAP 2', fontsize=FONT_SIZES['label'], fontweight='bold')
    ax.set_title('UMAP with Photon Counts as Features\nColored by Photon Count (log10)', fontsize=FONT_SIZES['subtitle'], fontweight='bold')
    ax.grid(True, alpha=0.3)
    cbar = plt.colorbar(scatter, ax=ax)
    cbar.set_label('Log10(Photon Count)', fontsize=FONT_SIZES['label'])
    
    # Panel 2: Colored by patient if available
    ax = axes[1]
    if patient_col is not None and patient_col in fingerprints_df.columns:
        patients = fingerprints_df[patient_col].values
        unique_patients = np.unique(patients)
        colors = plt.cm.tab10(np.linspace(0, 1, len(unique_patients)))
        
        for i, patient in enumerate(unique_patients):
            mask = patients == patient
            ax.scatter(X_umap[mask, 0], X_umap[mask, 1], c=[colors[i]], 
                      label=patient, s=20, alpha=0.6, edgecolors='none')
        
        ax.set_xlabel('UMAP 1', fontsize=FONT_SIZES['label'], fontweight='bold')
        ax.set_ylabel('UMAP 2', fontsize=FONT_SIZES['label'], fontweight='bold')
        ax.set_title('UMAP with Photon Counts as Features\nColored by Patient', fontsize=FONT_SIZES['subtitle'], fontweight='bold')
        ax.legend(fontsize=FONT_SIZES['tick'], loc='best')
        ax.grid(True, alpha=0.3)
    else:
        ax.text(0.5, 0.5, 'No patient information available', 
               ha='center', va='center', transform=ax.transAxes)
        ax.set_xlim(-1, 1)
        ax.set_ylim(-1, 1)
    
    plt.tight_layout()
    plt.savefig(output_dir / 'umap_with_photon_features.png', dpi=150, bbox_inches='tight', format='png')
    plt.close()
    
    print(f"  ✓ Saved: umap_with_photon_features.png")


def create_umap_with_track_length_features(fingerprints_df, track_lengths_array, output_dir, patient_col=None):
    """
    Create UMAP that includes track lengths as part of the feature space.
    
    Parameters:
    -----------
    fingerprints_df : pd.DataFrame
        Dataframe with fingerprint features
    track_lengths_array : np.ndarray
        Array of track lengths for each track
    output_dir : Path or str
        Directory to save the visualization
    patient_col : str, optional
        If provided, show patient separation as well
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    print(f"\n  Creating UMAP with track lengths as features (n={len(fingerprints_df)} tracks)...")
    
    # Get feature columns
    feature_cols = [col for col in FP_NAMES if col in fingerprints_df.columns]
    
    if len(feature_cols) == 0:
        print(f"  ✗ No valid features from FP_NAMES found")
        return
    
    # Get fingerprint data
    X = fingerprints_df[feature_cols].values
    X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
    
    # Normalize track lengths to similar scale
    track_length_norm = (track_lengths_array - np.nanmin(track_lengths_array)) / (np.nanmax(track_lengths_array) - np.nanmin(track_lengths_array) + 1e-6)
    track_length_norm = np.nan_to_num(track_length_norm, nan=0.0)
    
    # Combine features with normalized track lengths
    X_combined = np.column_stack([X, track_length_norm])
    
    # Standardize all features
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_combined)
    
    # Remove all-zero columns
    zero_cols = np.all(X_scaled == 0, axis=0)
    X_scaled = X_scaled[:, ~zero_cols]
    
    if X_scaled.shape[1] == 0:
        print(f"  ✗ No valid features found after preprocessing")
        return
    
    print(f"  Computing UMAP embedding with {X_scaled.shape[1]} features (including track lengths)...")
    
    # Compute UMAP
    try:
        reducer = umap.UMAP(n_components=2, n_neighbors=15, min_dist=0.1, 
                           metric='euclidean', random_state=42, n_jobs=-1)
        X_umap = reducer.fit_transform(X_scaled)
    except Exception as e:
        print(f"  ✗ UMAP failed: {e}")
        return
    
    # Create visualization
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    
    # Panel 1: Colored by track length
    ax = axes[0]
    track_length_log = np.log10(np.maximum(track_lengths_array, 1))
    scatter = ax.scatter(X_umap[:, 0], X_umap[:, 1], c=track_length_log, 
                        cmap='viridis', s=20, alpha=0.6, edgecolors='none')
    ax.set_xlabel('UMAP 1', fontsize=FONT_SIZES['label'], fontweight='bold')
    ax.set_ylabel('UMAP 2', fontsize=FONT_SIZES['label'], fontweight='bold')
    ax.set_title('UMAP with Track Lengths as Features\nColored by Track Length (log10)', fontsize=FONT_SIZES['subtitle'], fontweight='bold')
    ax.grid(True, alpha=0.3)
    cbar = plt.colorbar(scatter, ax=ax)
    cbar.set_label('Log10(Track Length)', fontsize=FONT_SIZES['label'])
    
    # Panel 2: Colored by patient if available
    ax = axes[1]
    if patient_col is not None and patient_col in fingerprints_df.columns:
        patients = fingerprints_df[patient_col].values
        unique_patients = np.unique(patients)
        colors = plt.cm.tab10(np.linspace(0, 1, len(unique_patients)))
        
        for i, patient in enumerate(unique_patients):
            mask = patients == patient
            ax.scatter(X_umap[mask, 0], X_umap[mask, 1], c=[colors[i]], 
                      label=patient, s=20, alpha=0.6, edgecolors='none')
        
        ax.set_xlabel('UMAP 1', fontsize=FONT_SIZES['label'], fontweight='bold')
        ax.set_ylabel('UMAP 2', fontsize=FONT_SIZES['label'], fontweight='bold')
        ax.set_title('UMAP with Track Lengths as Features\nColored by Patient', fontsize=FONT_SIZES['subtitle'], fontweight='bold')
        ax.legend(fontsize=FONT_SIZES['tick'], loc='best')
        ax.grid(True, alpha=0.3)
    else:
        ax.text(0.5, 0.5, 'No patient information available', 
               ha='center', va='center', transform=ax.transAxes)
        ax.set_xlim(-1, 1)
        ax.set_ylim(-1, 1)
    
    plt.tight_layout()
    plt.savefig(output_dir / 'umap_with_track_length_features.png', dpi=150, bbox_inches='tight', format='png')
    plt.close()
    
    print(f"  ✓ Saved: umap_with_track_length_features.png")


def create_umap_with_both_features(fingerprints_df, photon_counts_array, track_lengths_array, output_dir, patient_col=None):
    """
    Create UMAP that includes both photon counts AND track lengths as part of the feature space.
    
    Parameters:
    -----------
    fingerprints_df : pd.DataFrame
        Dataframe with fingerprint features
    photon_counts_array : np.ndarray
        Array of photon counts for each track
    track_lengths_array : np.ndarray
        Array of track lengths for each track
    output_dir : Path or str
        Directory to save the visualization
    patient_col : str, optional
        If provided, show patient separation as well
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    print(f"\n  Creating UMAP with both photon counts AND track lengths as features (n={len(fingerprints_df)} tracks)...")
    
    # Get feature columns
    feature_cols = [col for col in FP_NAMES if col in fingerprints_df.columns]
    
    if len(feature_cols) == 0:
        print(f"  ✗ No valid features from FP_NAMES found")
        return
    
    # Get fingerprint data
    X = fingerprints_df[feature_cols].values
    X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
    
    # Normalize photon counts and track lengths
    photon_norm = (photon_counts_array - np.nanmin(photon_counts_array)) / (np.nanmax(photon_counts_array) - np.nanmin(photon_counts_array) + 1e-6)
    photon_norm = np.nan_to_num(photon_norm, nan=0.0)
    
    track_length_norm = (track_lengths_array - np.nanmin(track_lengths_array)) / (np.nanmax(track_lengths_array) - np.nanmin(track_lengths_array) + 1e-6)
    track_length_norm = np.nan_to_num(track_length_norm, nan=0.0)
    
    # Combine all features: fingerprints + photon counts + track lengths
    X_combined = np.column_stack([X, photon_norm, track_length_norm])
    
    # Standardize all features
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_combined)
    
    # Remove all-zero columns
    zero_cols = np.all(X_scaled == 0, axis=0)
    X_scaled = X_scaled[:, ~zero_cols]
    
    if X_scaled.shape[1] == 0:
        print(f"  ✗ No valid features found after preprocessing")
        return
    
    print(f"  Computing UMAP embedding with {X_scaled.shape[1]} features (fingerprints + photon counts + track lengths)...")
    
    # Compute UMAP
    try:
        reducer = umap.UMAP(n_components=2, n_neighbors=15, min_dist=0.1, 
                           metric='euclidean', random_state=42, n_jobs=-1)
        X_umap = reducer.fit_transform(X_scaled)
    except Exception as e:
        print(f"  ✗ UMAP failed: {e}")
        return
    
    # Create visualization with 3 panels
    fig, axes = plt.subplots(1, 3, figsize=(20, 6))
    
    # Panel 1: Colored by photon counts
    ax = axes[0]
    photon_counts_log = np.log10(np.maximum(photon_counts_array, 1))
    scatter = ax.scatter(X_umap[:, 0], X_umap[:, 1], c=photon_counts_log, 
                        cmap='plasma', s=20, alpha=0.6, edgecolors='none')
    ax.set_xlabel('UMAP 1', fontsize=FONT_SIZES['label'], fontweight='bold')
    ax.set_ylabel('UMAP 2', fontsize=FONT_SIZES['label'], fontweight='bold')
    ax.set_title('Colored by Photon Count (log10)', fontsize=FONT_SIZES['tick'], fontweight='bold')
    ax.grid(True, alpha=0.3)
    cbar = plt.colorbar(scatter, ax=ax)
    cbar.set_label('Log10(Photon Count)', fontsize=FONT_SIZES['tick'])
    
    # Panel 2: Colored by track length
    ax = axes[1]
    track_length_log = np.log10(np.maximum(track_lengths_array, 1))
    scatter = ax.scatter(X_umap[:, 0], X_umap[:, 1], c=track_length_log, 
                        cmap='viridis', s=20, alpha=0.6, edgecolors='none')
    ax.set_xlabel('UMAP 1', fontsize=FONT_SIZES['label'], fontweight='bold')
    ax.set_ylabel('UMAP 2', fontsize=FONT_SIZES['label'], fontweight='bold')
    ax.set_title('Colored by Track Length (log10)', fontsize=FONT_SIZES['tick'], fontweight='bold')
    ax.grid(True, alpha=0.3)
    cbar = plt.colorbar(scatter, ax=ax)
    cbar.set_label('Log10(Track Length)', fontsize=FONT_SIZES['tick'])
    
    # Panel 3: Colored by patient if available
    ax = axes[2]
    if patient_col is not None and patient_col in fingerprints_df.columns:
        patients = fingerprints_df[patient_col].values
        unique_patients = np.unique(patients)
        colors = plt.cm.tab10(np.linspace(0, 1, len(unique_patients)))
        
        for i, patient in enumerate(unique_patients):
            mask = patients == patient
            ax.scatter(X_umap[mask, 0], X_umap[mask, 1], c=[colors[i]], 
                      label=patient, s=20, alpha=0.6, edgecolors='none')
        
        ax.set_xlabel('UMAP 1', fontsize=FONT_SIZES['label'], fontweight='bold')
        ax.set_ylabel('UMAP 2', fontsize=FONT_SIZES['label'], fontweight='bold')
        ax.set_title('Colored by Patient', fontsize=FONT_SIZES['tick'], fontweight='bold')
        ax.legend(fontsize=FONT_SIZES['annotation'], loc='best')
        ax.grid(True, alpha=0.3)
    else:
        ax.text(0.5, 0.5, 'No patient information', 
               ha='center', va='center', transform=ax.transAxes)
        ax.set_xlim(-1, 1)
        ax.set_ylim(-1, 1)
    
    fig.suptitle('UMAP with Both Photon Counts AND Track Lengths as Features', 
                 fontsize=FONT_SIZES['tick'], fontweight='bold', y=1.02)
    plt.tight_layout()
    plt.savefig(output_dir / 'umap_with_both_features.png', dpi=150, bbox_inches='tight', format='png')
    plt.close()
    
    print(f"  ✓ Saved: umap_with_both_features.png")


def perform_clustering_and_photon_analysis(fingerprints_df, photon_counts_array, output_dir, n_clusters=5):
    """
    Perform clustering on original fingerprint features and analyze photon counts by cluster.
    
    Parameters:
    -----------
    fingerprints_df : pd.DataFrame
        Dataframe with fingerprint features
    photon_counts_array : np.ndarray
        Array of photon counts for each track
    output_dir : Path or str
        Directory to save results
    n_clusters : int
        Number of clusters for K-means
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    print(f"\n{'='*80}")
    print(f"CLUSTERING ANALYSIS")
    print(f"{'='*80}")
    
    # Get feature columns - only use those in FP_NAMES
    feature_cols = [col for col in FP_NAMES if col in fingerprints_df.columns]
    
    if len(feature_cols) == 0:
        print(f"  ✗ No valid features from FP_NAMES found")
        return
    
    print(f"  Clustering on {len(feature_cols)} original features...")
    X = fingerprints_df[feature_cols].values
    
    # Handle NaN and inf values
    X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
    
    # Standardize features
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    # Remove all-zero columns
    zero_cols = np.all(X_scaled == 0, axis=0)
    X_scaled = X_scaled[:, ~zero_cols]
    
    if X_scaled.shape[1] == 0:
        print(f"  ✗ No valid features found after preprocessing")
        return
    
    print(f"  Using {X_scaled.shape[1]} features after preprocessing")
    
    # Perform HDBSCAN clustering
    print(f"  Performing HDBSCAN clustering (min_cluster_size=50, min_samples=5)...")
    clusterer = HDBSCAN(min_cluster_size=50, min_samples=5, n_jobs=-1)
    cluster_labels = clusterer.fit_predict(X_scaled)
    
    n_clusters = len(set(cluster_labels)) - (1 if -1 in cluster_labels else 0)
    n_noise = list(cluster_labels).count(-1)
    
    print(f"  Found {n_clusters} clusters and {n_noise} noise points")
    
    # Add cluster assignments to dataframe
    fingerprints_df['cluster'] = cluster_labels
    
    # Create consistent color map for all clusters (including noise)
    unique_clusters = sorted(np.unique(cluster_labels))
    n_unique = len(unique_clusters)
    # Use a colormap with enough distinct colors
    if n_unique <= 10:
        base_colors = plt.cm.tab10(np.linspace(0, 1, 10))
    elif n_unique <= 20:
        base_colors = plt.cm.tab20(np.linspace(0, 1, 20))
    else:
        base_colors = plt.cm.hsv(np.linspace(0, 1, n_unique))
    
    # Create color dictionary: cluster_id -> color
    cluster_color_map = {cluster_id: base_colors[i] for i, cluster_id in enumerate(unique_clusters)}
    # For noise points (-1), use gray
    if -1 in cluster_color_map:
        cluster_color_map[-1] = np.array([0.7, 0.7, 0.7, 1.0])  # Gray for noise
    
    # Create array of colors for each point
    point_colors = np.array([cluster_color_map[c] for c in cluster_labels])
    
    # Analyze photon counts by cluster
    print(f"\n  Cluster-wise Photon Count Statistics:")
    print(f"  {'Cluster':<10} {'N Tracks':<12} {'Mean Photons':<15} {'Std':<12} {'Median':<12}")
    print(f"  {'-'*60}")
    
    cluster_stats = []
    # Get all unique cluster labels (excluding -1 for noise, but we can include it if needed)
    unique_clusters = sorted([c for c in np.unique(cluster_labels) if c != -1])
    
    for cluster_id in unique_clusters:
        mask = cluster_labels == cluster_id
        n_tracks = np.sum(mask)
        cluster_photons = photon_counts_array[mask]
        
        mean_photon = np.mean(cluster_photons)
        std_photon = np.std(cluster_photons)
        median_photon = np.median(cluster_photons)
        
        print(f"  {cluster_id:<10} {n_tracks:<12} {mean_photon:<15.1f} {std_photon:<12.1f} {median_photon:<12.1f}")
        
        cluster_stats.append({
            'cluster': cluster_id,
            'n_tracks': n_tracks,
            'mean_photon': mean_photon,
            'std_photon': std_photon,
            'median_photon': median_photon,
            'min_photon': np.min(cluster_photons),
            'max_photon': np.max(cluster_photons)
        })
    
    # Also report noise points if any
    if -1 in cluster_labels:
        mask = cluster_labels == -1
        n_noise = np.sum(mask)
        noise_photons = photon_counts_array[mask]
        mean_photon = np.mean(noise_photons)
        std_photon = np.std(noise_photons)
        median_photon = np.median(noise_photons)
        print(f"  {'Noise':<10} {n_noise:<12} {mean_photon:<15.1f} {std_photon:<12.1f} {median_photon:<12.1f}")
        
        cluster_stats.append({
            'cluster': -1,
            'n_tracks': n_noise,
            'mean_photon': mean_photon,
            'std_photon': std_photon,
            'median_photon': median_photon,
            'min_photon': np.min(noise_photons),
            'max_photon': np.max(noise_photons)
        })
    
    # Save cluster statistics
    stats_df = pd.DataFrame(cluster_stats)
    stats_df.to_csv(output_dir / 'cluster_photon_statistics.csv', index=False)
    print(f"\n  ✓ Saved: cluster_photon_statistics.csv")
    
    # Create visualization: Photon counts by cluster using consistent colors
    fig, ax = plt.subplots(figsize=(12, 6))
    
    # Prepare data for boxplot - only for actual clusters, not noise
    cluster_list = sorted([c for c in np.unique(cluster_labels) if c != -1])
    data_by_cluster = [photon_counts_array[cluster_labels == i] for i in cluster_list]
    
    # Include noise if present
    if -1 in cluster_labels:
        data_by_cluster.append(photon_counts_array[cluster_labels == -1])
        all_clusters_for_plot = cluster_list + [-1]
        labels = [f'C{i}' for i in cluster_list] + ['Noise']
    else:
        all_clusters_for_plot = cluster_list
        labels = [f'C{i}' for i in cluster_list]
    
    bp = ax.boxplot(data_by_cluster, labels=labels, patch_artist=True, widths=0.6)
    
    # Color boxes by cluster using the consistent color map
    for patch, cluster_id in zip(bp['boxes'], all_clusters_for_plot):
        patch.set_facecolor(cluster_color_map[cluster_id])
        patch.set_alpha(0.7)
    
    ax.set_xlabel('Cluster', fontsize=FONT_SIZES['label'], fontweight='bold')
    ax.set_ylabel('Photon Count', fontsize=FONT_SIZES['label'], fontweight='bold')
    ax.set_title(f'Photon Count Distribution by HDBSCAN Cluster', fontsize=FONT_SIZES['subtitle'], fontweight='bold')
    ax.grid(True, alpha=0.3, axis='y')
    
    plt.tight_layout()
    plt.savefig(output_dir / 'cluster_photon_boxplot.png', dpi=150, bbox_inches='tight', format='png')
    plt.close()
    
    print(f"  ✓ Saved: cluster_photon_boxplot.png")
    
    # Create bar plot of MEDIAN photon counts (more appropriate for SPT data)
    fig, ax = plt.subplots(figsize=(12, 7))
    
    cluster_ids = stats_df['cluster'].values
    # Calculate median photon counts per cluster
    median_photons = []
    median_std = []
    cluster_list_ordered = []
    
    for cluster_id in cluster_ids:
        mask = cluster_labels == cluster_id
        cluster_photons = photon_counts_array[mask]
        median_photons.append(np.median(cluster_photons))
        # Use IQR as error bar for median
        q1 = np.percentile(cluster_photons, 25)
        q3 = np.percentile(cluster_photons, 75)
        median_std.append((q3 - q1) / 2)
        cluster_list_ordered.append(cluster_id)
    
    median_photons = np.array(median_photons)
    median_std = np.array(median_std)
    
    # Create custom labels and get colors from consistent map
    labels = [f'C{int(c)}' if c != -1 else 'Noise' for c in cluster_ids]
    bar_colors = [cluster_color_map[c] for c in cluster_ids]
    
    bars = ax.bar(range(len(cluster_ids)), median_photons, yerr=median_std, capsize=5, 
                   color=bar_colors, alpha=0.7, edgecolor='black', linewidth=1.5)
    
    ax.set_xlabel('Cluster', fontsize=FONT_SIZES['label'], fontweight='bold')
    ax.set_ylabel('Median Photon Count', fontsize=FONT_SIZES['label'], fontweight='bold')
    ax.set_title(f'Median Photon Count per HDBSCAN Cluster', fontsize=FONT_SIZES['subtitle'], fontweight='bold')
    ax.set_xticks(range(len(cluster_ids)))
    ax.set_xticklabels(labels)
    ax.grid(True, alpha=0.3, axis='y')
    
    # Add value labels on bars
    for i, (bar, med_val) in enumerate(zip(bars, median_photons)):
        ax.text(bar.get_x() + bar.get_width()/2, med_val + median_std[i] + 5,
               f'{med_val:.1f}', ha='center', va='bottom', fontweight='bold')
    
    # Statistical significance test - Kruskal-Wallis H-test with Dunn's post-hoc
    print(f"\n  {'='*80}")
    print(f"  STATISTICAL SIGNIFICANCE ANALYSIS - MEDIAN PHOTON COUNTS BY CLUSTER")
    print(f"  {'='*80}")
    print(f"  NOTE: Using median instead of mean (more appropriate for SPT data)")
    print(f"  Note: SPT photon counts typically follow Poisson-like distribution")
    print(f"  {'='*80}\n")
    
    # Prepare data for Kruskal-Wallis test (only for actual clusters, not noise)
    cluster_list = sorted([c for c in np.unique(cluster_labels) if c != -1])
    
    if len(cluster_list) > 1:
        from scipy import stats as sp_stats
        from itertools import combinations
        
        # Collect photon data for each cluster
        cluster_photon_data = []
        for cluster_id in cluster_list:
            mask = cluster_labels == cluster_id
            cluster_photons = photon_counts_array[mask]
            cluster_photon_data.append(cluster_photons)
        
        # STEP 1: Omnibus Test - Kruskal-Wallis H-test
        print(f"  STEP 1: OMNIBUS TEST - Kruskal-Wallis H-test")
        print(f"  {'-'*80}")
        h_statistic, p_value_kw = sp_stats.kruskal(*cluster_photon_data)
        
        print(f"  Null Hypothesis: All clusters have the same distribution of photon counts")
        print(f"  H-statistic: {h_statistic:.4f}")
        print(f"  p-value: {p_value_kw:.8f}")
        
        if p_value_kw < 0.001:
            significance = "*** HIGHLY SIGNIFICANT (p < 0.001)"
        elif p_value_kw < 0.01:
            significance = "** VERY SIGNIFICANT (p < 0.01)"
        elif p_value_kw < 0.05:
            significance = "* SIGNIFICANT (p < 0.05)"
        else:
            significance = "ns NOT SIGNIFICANT (p ≥ 0.05)"
        
        print(f"  Result: {significance}\n")
        
        if p_value_kw < 0.05:
            print(f"  STEP 2: POST-HOC TEST - Mann-Whitney U Tests (with Holm correction)")
            print(f"  {'-'*80}")
            print(f"  Since Kruskal-Wallis is significant, proceeding with pairwise comparisons\n")
            
            # Pairwise Mann-Whitney U tests with Holm correction (using only scipy)
            pairwise_results = {}
            pairwise_significant = 0
            p_values_list = []
            comparisons_list = []
            
            # Collect all pairwise comparisons and their p-values
            for i, (c1_idx, c2_idx) in enumerate(combinations(range(len(cluster_list)), 2)):
                c1 = cluster_list[c1_idx]
                c2 = cluster_list[c2_idx]
                data1 = cluster_photon_data[c1_idx]
                data2 = cluster_photon_data[c2_idx]
                
                u_stat, p_val = sp_stats.mannwhitneyu(data1, data2, alternative='two-sided')
                p_values_list.append(p_val)
                comparisons_list.append((c1_idx, c2_idx, c1, c2, u_stat))
            
            # Apply Holm correction (more powerful than Bonferroni)
            # Sort p-values in ascending order
            n_comp = len(p_values_list)
            sorted_indices = np.argsort(p_values_list)
            
            # Holm thresholds: α/(m), α/(m-1), α/(m-2), ... where m = number of comparisons
            holm_thresholds = 0.05 / np.arange(n_comp, 0, -1)
            
            print(f"  Mann-Whitney U Tests (Holm-corrected, α=0.05):")
            print(f"  {'-'*80}")
            
            # Track which clusters are significantly different
            cluster_significance_count = {}
            for idx in range(len(cluster_list)):
                cluster_significance_count[idx] = 0
            
            # Apply corrections and display results
            for rank, (orig_idx, threshold) in enumerate(zip(sorted_indices, holm_thresholds)):
                c1_idx, c2_idx, c1, c2, u_stat = comparisons_list[orig_idx]
                p_val = p_values_list[orig_idx]
                
                # Determine significance after Holm correction
                is_significant = p_val < threshold
                
                if is_significant:
                    pairwise_significant += 1
                    cluster_significance_count[c1_idx] += 1
                    cluster_significance_count[c2_idx] += 1
                
                # Determine significance level marker
                if p_val < 0.001:
                    sig_marker = "***"
                elif p_val < 0.01:
                    sig_marker = "**"
                elif p_val < 0.05:
                    sig_marker = "*"
                else:
                    sig_marker = "ns"
                
                pairwise_results[(c1_idx, c2_idx)] = (p_val, sig_marker, is_significant)
                
                median_c1 = np.median(cluster_photon_data[c1_idx])
                median_c2 = np.median(cluster_photon_data[c2_idx])
                higher = f'C{int(c1)}' if median_c1 > median_c2 else f'C{int(c2)}'
                
                holm_sig = "✓" if is_significant else ""
                print(f"  C{int(c1)} vs C{int(c2)}: U={u_stat:.1f}, p={p_val:.6f} (threshold={threshold:.6f}) {sig_marker} {holm_sig}  [{higher} higher]")
            
            print(f"\n  {pairwise_significant}/{len(pairwise_results)} pairwise comparisons are significant (Holm-corrected)")
            
            # Identify clusters that are significantly different from others
            print(f"\n  CLUSTER RANKING BY SIGNIFICANCE:")
            print(f"  {'-'*80}")
            for idx in range(len(cluster_list)):
                cluster_id = cluster_list[idx]
                sig_count = cluster_significance_count[idx]
                median_val = np.median(cluster_photon_data[idx])
                print(f"  C{int(cluster_id)}: significantly different from {sig_count} other cluster(s), median={median_val:.1f} photons")
                
        else:
            print(f"  Kruskal-Wallis test is NOT significant.")
            print(f"  No post-hoc testing needed - no significant differences detected between clusters.")
            pairwise_results = {}
    else:
        print(f"  Only one cluster found - cannot perform statistical comparison")
        pairwise_results = {}
    
    print(f"  {'='*80}\n")
    
    # Add significance brackets and markers to the plot
    if pairwise_results:
        print(f"  Adding significance markers to barplot...")
        y_max = max(median_photons + median_std) * 1.15
        y_base = y_max * 0.35  # Start position for first bracket (higher on plot)
        bracket_height = y_max * 0.04  # Height of each bracket
        bracket_spacing = y_max * 0.05  # Space between brackets
        
        # Sort comparisons by distance (larger gaps first) to place them lower
        sorted_comparisons = sorted(pairwise_results.items(), 
                                   key=lambda x: abs(x[0][1] - x[0][0]), 
                                   reverse=True)
        
        # Draw significance brackets between clusters with improved spacing
        for bracket_idx, ((c1_idx, c2_idx), (p_val, sig_marker, is_significant)) in enumerate(sorted_comparisons):
            if is_significant:  # Only show significant comparisons (after Holm correction)
                x1 = c1_idx
                x2 = c2_idx
                # Space brackets vertically with increasing height
                y = y_base + (bracket_idx * (bracket_height + bracket_spacing))
                
                # Draw bracket
                ax.plot([x1, x1, x2, x2], [y, y + bracket_height, y + bracket_height, y], 
                       'k-', linewidth=1.5)
                
                # Add significance marker centered above bracket
                x_mid = (x1 + x2) / 2
                ax.text(x_mid, y + bracket_height + bracket_spacing*0.3, sig_marker, 
                       ha='center', va='bottom', fontsize=FONT_SIZES['label'], fontweight='bold')
    
    # Increase figure top margin to accommodate significance brackets
    plt.subplots_adjust(top=0.92)
    
    plt.tight_layout()
    plt.savefig(output_dir / 'cluster_median_photon_barplot.svg', dpi=150, bbox_inches='tight', format='svg')
    plt.close()
    
    print(f"  ✓ Saved: cluster_median_photon_barplot.png")
    
    # Create scatter plot showing clusters in UMAP space
    print(f"\n  Creating UMAP visualization with cluster coloring...")
    
    feature_cols_umap = [col for col in FP_NAMES if col in fingerprints_df.columns]
    X_umap_features = fingerprints_df[feature_cols_umap].values
    X_umap_features = np.nan_to_num(X_umap_features, nan=0.0, posinf=0.0, neginf=0.0)
    X_umap_scaled = scaler.fit_transform(X_umap_features)
    X_umap_scaled = X_umap_scaled[:, ~zero_cols]
    
    try:
        reducer = umap.UMAP(n_components=2, n_neighbors=15, min_dist=0.1, 
                           metric='euclidean', random_state=42, n_jobs=-1)
        X_umap = reducer.fit_transform(X_umap_scaled)
        
        fig, axes = plt.subplots(1, 2, figsize=(16, 6))
        
        # Left: Clusters with consistent colors
        scatter = axes[0].scatter(X_umap[:, 0], X_umap[:, 1], c=point_colors, 
                                 s=30, alpha=0.6, edgecolors='black', linewidth=0.3)
        axes[0].set_xlabel('UMAP 1', fontsize=FONT_SIZES['label'], fontweight='bold')
        axes[0].set_ylabel('UMAP 2', fontsize=FONT_SIZES['label'], fontweight='bold')
        axes[0].set_title(f'HDBSCAN Clusters in UMAP Space', fontsize=FONT_SIZES['subtitle'], fontweight='bold')
        axes[0].grid(True, alpha=0.3)
        
        # Create custom legend for clusters
        from matplotlib.patches import Patch
        legend_elements = []
        for cluster_id in sorted(np.unique(cluster_labels)):
            label = f'C{cluster_id}' if cluster_id != -1 else 'Noise'
            legend_elements.append(Patch(facecolor=cluster_color_map[cluster_id], 
                                        edgecolor='black', label=label))
        axes[0].legend(handles=legend_elements, fontsize=FONT_SIZES['tick'], loc='best')
        
        # Right: Photon counts
        scatter = axes[1].scatter(X_umap[:, 0], X_umap[:, 1], c=photon_counts_array, 
                                 cmap='plasma', s=30, alpha=0.6, edgecolors='black', linewidth=0.3)
        axes[1].set_xlabel('UMAP 1', fontsize=FONT_SIZES['label'], fontweight='bold')
        axes[1].set_ylabel('UMAP 2', fontsize=FONT_SIZES['label'], fontweight='bold')
        axes[1].set_title(f'Photon Counts in UMAP Space', fontsize=FONT_SIZES['subtitle'], fontweight='bold')
        axes[1].grid(True, alpha=0.3)
        cbar = plt.colorbar(scatter, ax=axes[1])
        cbar.set_label('Photon Count', fontsize=FONT_SIZES['label'])
        
        plt.tight_layout()
        plt.savefig(output_dir / 'cluster_umap_visualization.png', dpi=150, bbox_inches='tight', format='png')
        plt.close()
        
        print(f"  ✓ Saved: cluster_umap_visualization.png")
        
        # Create enhanced standalone UMAP showing only clusters (larger, clearer)
        print(f"\n  Creating enhanced cluster UMAP visualization...")
        fig, ax = plt.subplots(figsize=(12, 10))
        
        # Plot all clusters with distinct colors
        scatter = ax.scatter(X_umap[:, 0], X_umap[:, 1], c=point_colors, 
                            s=60, alpha=0.7, edgecolors='black', linewidth=0.5)
        
        ax.set_xlabel('UMAP 1', fontsize=FONT_SIZES['subtitle'], fontweight='bold')
        ax.set_ylabel('UMAP 2', fontsize=FONT_SIZES['subtitle'], fontweight='bold')
        ax.set_title('HDBSCAN Cluster Detection - UMAP Projection', fontsize=FONT_SIZES['annotation'], fontweight='bold')
        ax.grid(True, alpha=0.3, linestyle='--')
        
        # Create custom legend for clusters
        from matplotlib.patches import Patch
        legend_elements = []
        for cluster_id in sorted(np.unique(cluster_labels)):
            label = f'Cluster {cluster_id}' if cluster_id != -1 else 'Noise Points'
            count = np.sum(cluster_labels == cluster_id)
            label_with_count = f'{label} (n={count})'
            legend_elements.append(Patch(facecolor=cluster_color_map[cluster_id], 
                                        edgecolor='black', linewidth=1.5, label=label_with_count))
        ax.legend(handles=legend_elements, fontsize=FONT_SIZES['label'], loc='best', framealpha=0.95, edgecolor='black')
        
        # Add text box with cluster statistics
        stats_text = f"Total Tracks: {len(cluster_labels):,}\n"
        stats_text += f"Number of Clusters: {n_clusters}\n"
        stats_text += f"Noise Points: {n_noise}"
        ax.text(0.02, 0.98, stats_text, transform=ax.transAxes, 
               fontsize=FONT_SIZES['label'], verticalalignment='top', fontfamily='monospace',
               bbox=dict(boxstyle='round', facecolor='white', alpha=0.8, edgecolor='black', linewidth=1.5))
        
        plt.tight_layout()
        plt.savefig(output_dir / 'cluster_umap_clusters_only.png', dpi=150, bbox_inches='tight', format='png')
        plt.close()
        
        print(f"  ✓ Saved: cluster_umap_clusters_only.png")
        
    except Exception as e:
        print(f"  ✗ UMAP visualization failed: {e}")
    
    print(f"\n✓ Clustering analysis complete")
    
    return fingerprints_df, stats_df


if __name__ == "__main__":
    # Photon Count Analysis for Pleural Samples
    # No receptors - analyze all fingerprints together with UMAP visualization
    
    # Base directories
    RAW_DATA_ROOT = data_input_pleural()
    if not RAW_DATA_ROOT.exists():
        fallback_raw = Path(__file__).resolve().parents[3] / "000 - Data Tijmen" / "Pleural Samples" / "Analysis"
        if fallback_raw.exists():
            RAW_DATA_ROOT = fallback_raw
    FINGERPRINT_ROOT = results_base_pleural()
    OUTPUT_ROOT = output_photon() / "photon_count_analysis_pleural"
    
    print("\n" + "="*80)
    print("PHOTON COUNT ANALYSIS - PLEURAL SAMPLES")
    print("="*80)
    print(f"Raw data root: {RAW_DATA_ROOT}")
    print(f"Fingerprint root: {FINGERPRINT_ROOT}")
    print(f"Output root: {OUTPUT_ROOT}")
    
    # Create output directory
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    
    # Find all fingerprint files
    fingerprint_files = sorted(FINGERPRINT_ROOT.glob("**/*_all_tracks_features.csv"))

    if len(fingerprint_files) == 0:
        print("  X No fingerprint files found!")
        sys.exit(1)
    
    print(f"\nFound {len(fingerprint_files)} fingerprint files")
    
    # Collect all data
    all_fingerprints = []
    all_photons = []
    all_patients = []
    all_cells = []
    metadata = []
    
    for fp_idx, fp_file in enumerate(fingerprint_files):
        print(f"\n[{fp_idx+1}/{len(fingerprint_files)}] Processing: {fp_file.name}")
        
        try:
            # Extract patient and cell information from path
            # Path structure: fingerprint_root/patient_id/roi_name/roi_name_all_tracks_features.csv
            parts = fp_file.relative_to(FINGERPRINT_ROOT).parts
            if len(parts) < 3:
                print(f"  X Unexpected path structure: {fp_file}")
                continue
            
            patient_id = parts[0]
            roi_name = parts[1]
            
            print(f"  Patient: {patient_id}, ROI: {roi_name}")
            
            # Load fingerprint features
            fp_df = load_fingerprint_features(fp_file)
            if fp_df is None or len(fp_df) == 0:
                print(f"  X Failed to load fingerprints")
                continue
            
            # Load raw tracking data with photons
            # Raw file has the same name as the fingerprint file (with _all_tracks_features.csv suffix)
            raw_csv = RAW_DATA_ROOT / patient_id / fp_file.name.replace('_all_tracks_features.csv', '.csv')
            if not raw_csv.exists():
                # Try alternative: maybe the raw file still has the full fingerprint name
                raw_csv = RAW_DATA_ROOT / patient_id / fp_file.name
                if not raw_csv.exists():
                    print(f"  X Raw file not found: {RAW_DATA_ROOT / patient_id / fp_file.name.replace('_all_tracks_features.csv', '.csv')}")
                    continue
            
            tracks_dict, photon_dict, length_dict, _ = load_raw_tracking_data_with_photons(raw_csv)
            if not tracks_dict or not photon_dict or not length_dict:
                print(f"  X Failed to load raw data")
                continue
            
            # Sort both fingerprint and raw data by track_id to match them
            # They may have different track_id numbers but should be in same order
            if 'particle' in fp_df.columns:
                fp_df_sorted = fp_df.sort_values('particle').reset_index(drop=True)
                track_ids_fp = fp_df_sorted['particle'].values
            else:
                fp_df_sorted = fp_df.reset_index(drop=True)
                track_ids_fp = np.arange(len(fp_df_sorted))
            
            # Sort raw tracks by track_id
            raw_track_ids = sorted(tracks_dict.keys())
            
            # Match them by position (same order assumption)
            photons = []
            photon_stats = {'max': [], 'min': [], 'std': [], 'median': []}
            track_lengths = []
            valid_indices = []
            
            for i, (fp_track_id, raw_track_id) in enumerate(zip(track_ids_fp, raw_track_ids)):
                if raw_track_id in photon_dict and len(photon_dict[raw_track_id]) > 0:
                    photon_array = photon_dict[raw_track_id]
                    mean_photon = np.mean(photon_array)
                    photons.append(mean_photon)
                    photon_stats['max'].append(np.max(photon_array))
                    photon_stats['min'].append(np.min(photon_array))
                    photon_stats['std'].append(np.std(photon_array))
                    photon_stats['median'].append(np.median(photon_array))
                    
                    # Get track length
                    if raw_track_id in length_dict:
                        track_lengths.append(length_dict[raw_track_id])
                    else:
                        track_lengths.append(np.nan)
                    
                    valid_indices.append(i)
            
            if len(photons) == 0:
                print(f"  X No valid photon data")
                continue
            
            # Filter fingerprints to only include tracks with valid photons
            fp_filtered = fp_df_sorted.iloc[valid_indices].reset_index(drop=True)
            photons = np.array(photons)
            
            print(f"  ✓ Loaded {len(photons)} tracks with photon data")
            print(f"    Mean photons: mean={np.mean(photons):.1f}, std={np.std(photons):.1f}")
            print(f"    Max photons:  mean={np.mean(photon_stats['max']):.1f}, std={np.std(photon_stats['max']):.1f}")
            print(f"    Min photons:  mean={np.mean(photon_stats['min']):.1f}, std={np.std(photon_stats['min']):.1f}")
            print(f"    Track lengths: mean={np.mean(track_lengths):.1f}, std={np.std(track_lengths):.1f}")
            
            # Collect data
            all_fingerprints.append(fp_filtered)
            all_photons.extend(photons)
            all_patients.extend([patient_id] * len(photons))
            all_cells.extend([roi_name] * len(photons))
            
            # Store photon stats in fingerprints dataframe
            fp_filtered['photon_mean'] = photons
            fp_filtered['photon_max'] = photon_stats['max']
            fp_filtered['photon_min'] = photon_stats['min']
            fp_filtered['photon_std'] = photon_stats['std']
            fp_filtered['photon_median'] = photon_stats['median']
            fp_filtered['track_length'] = track_lengths
            
            metadata.append({
                'patient_id': patient_id,
                'cell_name': roi_name,
                'n_tracks': len(photons),
                'mean_photon': np.mean(photons),
                'std_photon': np.std(photons),
                'median_photon': np.median(photons)
            })
        
        except Exception as e:
            print(f"  X Error: {e}")
            import traceback
            traceback.print_exc()
            continue
    
    if len(all_fingerprints) == 0:
        print("\nX No data collected!")
        sys.exit(1)
    
    # Combine all data
    print(f"\n{'='*80}")
    print(f"COMBINED DATA SUMMARY")
    print(f"{'='*80}")
    
    combined_fp = pd.concat(all_fingerprints, ignore_index=True)
    combined_photons = np.array(all_photons)
    combined_patients = np.array(all_patients)
    combined_cells = np.array(all_cells)
    
    print(f"Total tracks: {len(combined_fp)}")
    print(f"Total patients: {len(np.unique(combined_patients))}")
    print(f"Total cells: {len(np.unique(combined_cells))}")
    print(f"Photon count: mean={np.mean(combined_photons):.1f}, std={np.std(combined_photons):.1f}")
    print(f"Photon count: min={np.min(combined_photons):.0f}, max={np.max(combined_photons):.0f}")
    
    # Add patient and cell info to dataframe
    combined_fp['patient'] = combined_patients
    combined_fp['cell'] = combined_cells
    
    # Create UMAP visualization
    print(f"\n{'='*80}")
    print(f"CREATING VISUALIZATIONS")
    print(f"{'='*80}")
    
    create_umap_photon_visualization(combined_fp, combined_photons, OUTPUT_ROOT, patient_col='patient')
    
    # Create UMAP visualizations for all photon statistics (mean, max, min, std, median)
    print(f"\n  Creating UMAP visualizations for all photon statistics...")
    photon_stats_dict = {
        'mean': combined_fp['photon_mean'].values if 'photon_mean' in combined_fp.columns else combined_photons,
        'max': combined_fp['photon_max'].values if 'photon_max' in combined_fp.columns else np.full_like(combined_photons, np.nan),
        'min': combined_fp['photon_min'].values if 'photon_min' in combined_fp.columns else np.full_like(combined_photons, np.nan),
        'std': combined_fp['photon_std'].values if 'photon_std' in combined_fp.columns else np.full_like(combined_photons, np.nan),
        'median': combined_fp['photon_median'].values if 'photon_median' in combined_fp.columns else np.full_like(combined_photons, np.nan)
    }
    create_umap_photon_statistics_visualizations(combined_fp, photon_stats_dict, OUTPUT_ROOT)
    
    # Create UMAP visualization for track lengths
    if 'track_length' in combined_fp.columns:
        print(f"\n  Creating UMAP visualizations for track lengths...")
        combined_track_lengths = combined_fp['track_length'].values
        create_umap_track_length_visualization(combined_fp, combined_track_lengths, OUTPUT_ROOT, patient_col='patient')
    
    # Create UMAP with photon counts included as features
    print(f"\n  Creating UMAP with photon counts as features...")
    create_umap_with_photon_features(combined_fp, combined_photons, OUTPUT_ROOT, patient_col='patient')
    
    # Create UMAP with track lengths included as features
    if 'track_length' in combined_fp.columns:
        print(f"\n  Creating UMAP with track lengths as features...")
        create_umap_with_track_length_features(combined_fp, combined_track_lengths, OUTPUT_ROOT, patient_col='patient')
    
    # Create UMAP with BOTH photon counts AND track lengths included as features
    if 'track_length' in combined_fp.columns:
        print(f"\n  Creating UMAP with both photon counts AND track lengths as features...")
        create_umap_with_both_features(combined_fp, combined_photons, combined_track_lengths, OUTPUT_ROOT, patient_col='patient')
    
    # Perform clustering analysis
    perform_clustering_and_photon_analysis(combined_fp, combined_photons, OUTPUT_ROOT, n_clusters=5)
    
    # Analyze correlations with photon counts
    print(f"\nAnalyzing photon-fingerprint correlations...")
    feature_cols = [col for col in FP_NAMES if col in combined_fp.columns]
    
    if len(feature_cols) == 0:
        print(f"  ✗ No valid features from FP_NAMES found")
    else:
        print(f"  Analyzing {len(feature_cols)} features")
        corr_results = analyze_photon_fingerprint_correlations(combined_photons, combined_fp, feature_cols)
        if corr_results is not None:
            corr_results_list = [{'feature': f, **m} for f, m in corr_results.items()]
            corr_df = pd.DataFrame(corr_results_list)
            corr_df.to_csv(OUTPUT_ROOT / 'photon_feature_correlations.csv', index=False)
            print(f"  ✓ Saved: photon_feature_correlations.csv")
            
            print(f"\nTop 10 features correlated with photon count:")
            sig_corrs = corr_df[corr_df['significant'] == True]
            for _, row in sig_corrs.head(10).iterrows():
                print(f"  {row['feature']:20} r={row['correlation']:7.3f}, p={row['p_value']:.2e}")
    
    # Create histogram
    create_photon_distribution_histogram(combined_photons, OUTPUT_ROOT)
    
    # Create feature comparison plots
    create_photon_distributions_comparison(combined_photons, combined_fp, feature_cols, OUTPUT_ROOT)


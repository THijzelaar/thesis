#!/usr/bin/env python3
"""
Cell Line Step Length Analysis

Analyzes step lengths from Cell Lines and Leukemia CSV files to investigate potential noise.

This script analyzes both Cell lines/**/FLT/ROIspotsred_*.csv and 
Leukemia/**/FLT/ROIspotsred_*.csv files back-to-back to compare step length 
distributions and identify potential outliers or noise that might be affecting 
HMM model state 3.

Features:
- Load both Cell Lines and Leukemia CSV files with proper coordinate conversion
- Calculate step lengths (displacement magnitudes) for both datasets
- Create comprehensive histograms and statistics
- Direct comparison between datasets
- Identify potential outliers and noise in each dataset
- Compare with theoretical distributions
- Analyze per-file statistics to identify problematic files

Usage:
    python cell_line_steplength_analysis.py
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import re
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from tqdm import tqdm
from scipy import stats
from typing import List, Tuple, Dict
from multiprocessing import Pool, cpu_count
import warnings
warnings.filterwarnings('ignore')

# Import from utils
from utils import setup_plot_style, load_tracks_as_dict, detect_data_format

setup_plot_style('paper')


def process_csv_file_for_tracks(pth):
    """Process one CSV file and return list of track tuples with metadata.
    
    This function uses utils.data_loader.load_tracks_as_dict() to load raw tracking data,
    then enhances it with metadata (unique_id, cell_line_type, file_identifier).
    
    Returns:
        List of tuples: (coordinates, unique_id, cell_line_type, file_identifier)
    """
    file_tracks = []
    
    try:
        file_path = Path(pth).resolve()
        path_str = str(file_path).lower()
        
        print(f"Processing file: {pth}")
        
        # Determine cell line type from path
        cell_line_match = re.search(r'cell lines[/\\]([^/\\]+)[/\\]', path_str)
        if cell_line_match:
            cell_line_type = cell_line_match.group(1).title()
        elif 'pleural' in path_str:
            cell_line_type = "PleuralSamples"
        elif 'nanofitins' in path_str:
            cell_line_type = "Nanofitins"
        else:
            cell_line_type = "Unknown"
        
        # Auto-detect format using utils function
        format_type = detect_data_format(file_path)
        
        # Load tracks using utils function (returns dict: particle_id -> coordinates)
        tracks_dict = load_tracks_as_dict(file_path, format_type=format_type, min_track_length=3)
        
        if not tracks_dict:
            print(f"  ✗ No valid tracks found")
            return []
        
        # Create file identifier for unique track naming
        file_stem = file_path.stem
        for prefix in ['ROIspotsred_', 'ROI_C1_', 'ROIspots_']:
            file_stem = file_stem.replace(prefix, '')
        file_identifier = f"{cell_line_type}_{file_stem}"
        
        # Convert tracks dict to list of tuples with metadata
        for particle_id, coords in tracks_dict.items():
            unique_id = f"{file_identifier}_T{particle_id:06d}"
            # Extract x, y coordinates (drop z if present)
            coords_2d = coords[:, :2] if coords.shape[1] > 2 else coords
            file_tracks.append((coords_2d, unique_id, cell_line_type, file_identifier))
        
        print(f"  ✓ Extracted {len(file_tracks)} valid tracks from {file_path.name}")
        
    except Exception as e:
        print(f"  ✗ Error processing {pth}: {e}")
        return []

    return file_tracks


def calculate_step_lengths(tracks: List) -> Tuple[np.ndarray, List[Dict]]:
    """Calculate step lengths from tracks and return statistics.
    
    Args:
        tracks: List of track tuples: (coordinates, unique_id, cell_line, file_id)
        
    Returns:
        all_step_lengths: 1D array of all step lengths
        track_stats: List of dictionaries with per-track statistics
    """
    all_step_lengths = []
    track_stats = []
    
    for track_idx, track_data in enumerate(tracks):
        # Handle both old format (just coordinates) and new format (with metadata)
        if isinstance(track_data, tuple):
            track, unique_id, cell_line, file_id = track_data
        else:
            track = track_data
            unique_id = f"legacy_{track_idx:06d}"
            cell_line = "Unknown"
            file_id = "Unknown"
        
        if len(track) < 2:
            continue
            
        # Calculate displacements
        dx = np.diff(track[:, 0])  # x displacements
        dy = np.diff(track[:, 1])  # y displacements
        
        # Calculate step lengths (displacement magnitudes)
        step_lengths = np.sqrt(dx**2 + dy**2)
        
        if len(step_lengths) > 0:
            all_step_lengths.extend(step_lengths)
            
            # Calculate track statistics
            track_stat = {
                'track_idx': track_idx,
                'unique_id': unique_id,
                'cell_line': cell_line,
                'file_id': file_id,
                'n_steps': len(step_lengths),
                'mean_step': np.mean(step_lengths),
                'median_step': np.median(step_lengths),
                'std_step': np.std(step_lengths),
                'max_step': np.max(step_lengths),
                'min_step': np.min(step_lengths),
                'q95_step': np.percentile(step_lengths, 95),
                'q99_step': np.percentile(step_lengths, 99)
            }
            track_stats.append(track_stat)
    
    return np.array(all_step_lengths), track_stats


def calculate_squared_displacements(tracks: List) -> Tuple[np.ndarray, List[Dict]]:
    """Calculate squared displacements (used in HMM) from tracks.
    
    Args:
        tracks: List of track tuples: (coordinates, unique_id, cell_line, file_id)
        
    Returns:
        all_squared_displacements: 1D array of all squared displacements
        track_stats: List of dictionaries with per-track statistics
    """
    all_squared_displacements = []
    track_stats = []
    
    for track_idx, track_data in enumerate(tracks):
        # Handle both old format (just coordinates) and new format (with metadata)
        if isinstance(track_data, tuple):
            track, unique_id, cell_line, file_id = track_data
        else:
            track = track_data
            unique_id = f"legacy_{track_idx:06d}"
            cell_line = "Unknown"
            file_id = "Unknown"
        
        if len(track) < 2:
            continue
            
        # Calculate displacements
        dx = np.diff(track[:, 0])  # x displacements
        dy = np.diff(track[:, 1])  # y displacements
        
        # Calculate squared displacements (HMM input)
        squared_displacements = dx**2 + dy**2
        
        if len(squared_displacements) > 0:
            all_squared_displacements.extend(squared_displacements)
            
            # Calculate track statistics
            track_stat = {
                'track_idx': track_idx,
                'unique_id': unique_id,
                'cell_line': cell_line,
                'file_id': file_id,
                'n_steps': len(squared_displacements),
                'mean_sq_disp': np.mean(squared_displacements),
                'median_sq_disp': np.median(squared_displacements),
                'std_sq_disp': np.std(squared_displacements),
                'max_sq_disp': np.max(squared_displacements),
                'min_sq_disp': np.min(squared_displacements),
                'q95_sq_disp': np.percentile(squared_displacements, 95),
                'q99_sq_disp': np.percentile(squared_displacements, 99)
            }
            track_stats.append(track_stat)
    
    return np.array(all_squared_displacements), track_stats


def calculate_step_lengths_parallel(tracks: List[np.ndarray]) -> Tuple[np.ndarray, List[Dict]]:
    """Calculate step lengths from tracks using multiprocessing.
    
    Args:
        tracks: List of track arrays, each shape (N, 2) with x,y coordinates
        
    Returns:
        all_step_lengths: 1D array of all step lengths
        track_stats: List of dictionaries with per-track statistics
    """
    if len(tracks) < 1000:  # Use serial processing for small datasets
        return calculate_step_lengths(tracks)
    
    # Split tracks into chunks for parallel processing
    n_workers = min(8, cpu_count())
    chunk_size = max(1, len(tracks) // n_workers)
    track_chunks = [tracks[i:i + chunk_size] for i in range(0, len(tracks), chunk_size)]
    
    all_step_lengths = []
    all_track_stats = []
    
    with Pool(processes=n_workers) as pool:
        results = list(tqdm(
            pool.imap(calculate_step_lengths, track_chunks),
            total=len(track_chunks),
            desc="Calculating step lengths"
        ))
        
        # Combine results
        track_offset = 0
        for step_lengths, track_stats in results:
            all_step_lengths.extend(step_lengths)
            
            # Update track indices to maintain global indexing
            for stat in track_stats:
                stat['track_idx'] += track_offset
            all_track_stats.extend(track_stats)
            
            track_offset += len([chunk for chunk in track_chunks if chunk])
    
    return np.array(all_step_lengths), all_track_stats


def calculate_squared_displacements_parallel(tracks: List[np.ndarray]) -> Tuple[np.ndarray, List[Dict]]:
    """Calculate squared displacements from tracks using multiprocessing.
    
    Args:
        tracks: List of track arrays, each shape (N, 2) with x,y coordinates
        
    Returns:
        all_squared_displacements: 1D array of all squared displacements
        track_stats: List of dictionaries with per-track statistics
    """
    if len(tracks) < 1000:  # Use serial processing for small datasets
        return calculate_squared_displacements(tracks)
    
    # Split tracks into chunks for parallel processing
    n_workers = min(8, cpu_count())
    chunk_size = max(1, len(tracks) // n_workers)
    track_chunks = [tracks[i:i + chunk_size] for i in range(0, len(tracks), chunk_size)]
    
    all_squared_displacements = []
    all_track_stats = []
    
    with Pool(processes=n_workers) as pool:
        results = list(tqdm(
            pool.imap(calculate_squared_displacements, track_chunks),
            total=len(track_chunks),
            desc="Calculating squared displacements"
        ))
        
        # Combine results
        track_offset = 0
        for squared_displacements, track_stats in results:
            all_squared_displacements.extend(squared_displacements)
            
            # Update track indices to maintain global indexing
            for stat in track_stats:
                stat['track_idx'] += track_offset
            all_track_stats.extend(track_stats)
            
            track_offset += len([chunk for chunk in track_chunks if chunk])
    
    return np.array(all_squared_displacements), all_track_stats



def plot_step_length_analysis(step_lengths: np.ndarray, squared_displacements: np.ndarray, 
                             save_dir: Path, dataset_name: str = "Dataset") -> None:
    """Create comprehensive plots of step length and squared displacement distributions."""
    
    # Create figure with multiple subplots
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    
    # === Step Lengths Analysis ===
    
    # 1. Step length histogram (linear scale)
    axes[0, 0].hist(step_lengths, bins=100, alpha=0.7, density=True, color='skyblue', edgecolor='black')
    axes[0, 0].set_xlabel('Step Length (μm)')
    axes[0, 0].set_ylabel('Density')
    axes[0, 0].set_title(f'{dataset_name} - Step Length Distribution (Linear Scale)')
    axes[0, 0].grid(True, alpha=0.3)
    
    # Add statistics
    mean_step = np.mean(step_lengths)
    median_step = np.median(step_lengths)
    axes[0, 0].axvline(mean_step, color='red', linestyle='--', label=f'Mean: {mean_step:.4f} μm')
    axes[0, 0].axvline(median_step, color='orange', linestyle='--', label=f'Median: {median_step:.4f} μm')
    axes[0, 0].legend()
    
    # 2. Step length histogram (log scale)
    axes[0, 1].hist(step_lengths, bins=100, alpha=0.7, density=True, color='lightgreen', edgecolor='black')
    axes[0, 1].set_xlabel('Step Length (μm)')
    axes[0, 1].set_ylabel('Density')
    axes[0, 1].set_title(f'{dataset_name} - Step Length Distribution (Log Scale)')
    axes[0, 1].set_yscale('log')
    axes[0, 1].grid(True, alpha=0.3)
    
    # 3. Cumulative Distribution Function (CDF) for outlier detection
    sorted_steps = np.sort(step_lengths)
    cdf_y = np.arange(1, len(sorted_steps) + 1) / len(sorted_steps)
    
    axes[0, 2].plot(sorted_steps, cdf_y, 'b-', linewidth=2, label='Empirical CDF')
    
    # Add percentile markers
    percentiles = [90, 95, 99, 99.9]
    colors = ['orange', 'red', 'darkred', 'purple']
    for p, color in zip(percentiles, colors):
        threshold = np.percentile(step_lengths, p)
        axes[0, 2].axvline(threshold, color=color, linestyle='--', alpha=0.7,
                          label=f'{p}th %: {threshold:.4f} μm')
        axes[0, 2].axhline(p/100, color=color, linestyle=':', alpha=0.5)
    
    axes[0, 2].set_xlabel('Step Length (μm)')
    axes[0, 2].set_ylabel('Cumulative Probability')
    axes[0, 2].set_title(f'{dataset_name} - Step Length CDF - Outlier Thresholds')
    axes[0, 2].legend(fontsize=FONT_SIZES['annotation'])
    axes[0, 2].grid(True, alpha=0.3)
    axes[0, 2].set_xlim(0, np.percentile(step_lengths, 99.95))  # Focus on main distribution
    
    # === Squared Displacements Analysis ===
    
    # 4. Squared displacement histogram (linear scale)
    axes[1, 0].hist(squared_displacements, bins=100, alpha=0.7, density=True, 
                   color='plum', edgecolor='black')
    axes[1, 0].set_xlabel('Squared Displacement (μm²)')
    axes[1, 0].set_ylabel('Density')
    axes[1, 0].set_title(f'{dataset_name} - Squared Displacement Distribution (Linear Scale)')
    axes[1, 0].grid(True, alpha=0.3)
    
    # Add statistics
    mean_sq = np.mean(squared_displacements)
    median_sq = np.median(squared_displacements)
    axes[1, 0].axvline(mean_sq, color='red', linestyle='--', label=f'Mean: {mean_sq:.6f} μm²')
    axes[1, 0].axvline(median_sq, color='orange', linestyle='--', label=f'Median: {median_sq:.6f} μm²')
    axes[1, 0].legend()
    
    # 5. Squared displacement histogram (log scale)
    axes[1, 1].hist(squared_displacements, bins=100, alpha=0.7, density=True, 
                   color='lightsalmon', edgecolor='black')
    axes[1, 1].set_xlabel('Squared Displacement (μm²)')
    axes[1, 1].set_ylabel('Density')
    axes[1, 1].set_title(f'{dataset_name} - Squared Displacement Distribution (Log Scale)')
    axes[1, 1].set_yscale('log')
    axes[1, 1].grid(True, alpha=0.3)
    
    # 6. Theoretical fit comparison
    # Fit exponential distribution to squared displacements (expected for Brownian motion)
    # For 2D Brownian motion: p(r²) = (1/2σ²) * exp(-r²/2σ²)
    # where σ² = 2Dt (2D diffusion)
    
    scale_param = np.mean(squared_displacements)
    x_theory = np.linspace(0, np.percentile(squared_displacements, 99.5), 1000)
    y_theory = stats.expon.pdf(x_theory, scale=scale_param)
    
    axes[1, 2].hist(squared_displacements, bins=100, alpha=0.7, density=True, 
                   color='lightcyan', edgecolor='black', label='Data')
    axes[1, 2].plot(x_theory, y_theory, 'r-', linewidth=2, 
                   label=f'Exponential fit (λ={1/scale_param:.2f})')
    axes[1, 2].set_xlabel('Squared Displacement (μm²)')
    axes[1, 2].set_ylabel('Density')
    axes[1, 2].set_title(f'{dataset_name} - Theoretical Distribution Comparison')
    axes[1, 2].legend()
    axes[1, 2].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(save_dir / 'step_length_analysis.png', dpi=300, bbox_inches='tight')
    plt.show()


def identify_outlier_tracks(track_stats: List[Dict], threshold_percentile: float = 99) -> List[int]:
    """Identify tracks with unusually large step lengths that might be noise."""
    
    if not track_stats:
        return []
    
    # Get maximum step length for each track
    max_steps = [stat['max_step'] for stat in track_stats]
    
    # Find threshold
    threshold = np.percentile(max_steps, threshold_percentile)
    
    # Identify outlier tracks
    outlier_tracks = []
    for stat in track_stats:
        if stat['max_step'] > threshold:
            outlier_tracks.append(stat['track_idx'])
    
    return outlier_tracks


def analyze_per_file_statistics(csv_files: List[Path], save_dir: Path) -> None:
    """Analyze statistics for each CSV file separately to identify problematic files."""
    
    print("Analyzing per-file statistics...")
    
    # Use multiprocessing to analyze files in parallel
    n_workers = min(12, cpu_count())
    csv_paths = [str(p) for p in csv_files]  # Convert to strings for worker processes
    
    file_stats = []
    
    with Pool(processes=n_workers) as pool:
        # Process files in parallel
        results = list(tqdm(
            pool.imap(analyze_single_file, csv_paths), 
            total=len(csv_paths), 
            desc="Processing files"
        ))
        
        # Filter out None results and collect valid statistics
        file_stats = [result for result in results if result is not None]
    
    if not file_stats:
        print("No valid file statistics found!")
        return
    
    # Convert to DataFrame for analysis
    df_files = pd.DataFrame(file_stats)
    
    # Save statistics
    df_files.to_csv(save_dir / 'per_file_statistics.csv', index=False)
    print(f"Per-file statistics saved to {save_dir / 'per_file_statistics.csv'}")
    
    # Create plots
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    
    # Max step length per file
    axes[0, 0].hist(df_files['max_step'], bins=30, alpha=0.7, color='red')
    axes[0, 0].set_xlabel('Maximum Step Length (μm)')
    axes[0, 0].set_ylabel('Number of Files')
    axes[0, 0].set_title('Distribution of Maximum Step Lengths Across Files')
    axes[0, 0].grid(True, alpha=0.3)
    
    # 99th percentile step length per file
    axes[0, 1].hist(df_files['q99_step'], bins=30, alpha=0.7, color='orange')
    axes[0, 1].set_xlabel('99th Percentile Step Length (μm)')
    axes[0, 1].set_ylabel('Number of Files')
    axes[0, 1].set_title('Distribution of 99th Percentile Step Lengths')
    axes[0, 1].grid(True, alpha=0.3)
    
    # Mean step length per file
    axes[1, 0].hist(df_files['mean_step'], bins=30, alpha=0.7, color='blue')
    axes[1, 0].set_xlabel('Mean Step Length (μm)')
    axes[1, 0].set_ylabel('Number of Files')
    axes[1, 0].set_title('Distribution of Mean Step Lengths Across Files')
    axes[1, 0].grid(True, alpha=0.3)
    
    # Standard deviation per file
    axes[1, 1].hist(df_files['std_step'], bins=30, alpha=0.7, color='green')
    axes[1, 1].set_xlabel('Standard Deviation of Step Lengths (μm)')
    axes[1, 1].set_ylabel('Number of Files')
    axes[1, 1].set_title('Distribution of Step Length Standard Deviations')
    axes[1, 1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(save_dir / 'per_file_analysis.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    # Identify potentially problematic files
    q99_threshold = np.percentile(df_files['max_step'], 95)  # Files with very large max steps
    problematic_files = df_files[df_files['max_step'] > q99_threshold]
    
    print(f"\nPotentially problematic files (top 5% max step lengths):")
    print(f"Threshold: {q99_threshold:.4f} μm")
    print("-" * 80)
    for _, file_info in problematic_files.iterrows():
        print(f"File: {file_info['filename']}")
        print(f"  Max step: {file_info['max_step']:.4f} μm")
        print(f"  Mean step: {file_info['mean_step']:.4f} μm")
        print(f"  N tracks: {file_info['n_tracks']}")
        print(f"  N steps: {file_info['n_steps']}")
        print()


def analyze_single_file(csv_path_str: str) -> Dict:
    """Analyze a single CSV file and return statistics. Module-level function for multiprocessing."""
    from pathlib import Path as _Path
    import numpy as _np
    
    csv_path = _Path(csv_path_str)
    
    try:
        tracks = process_csv_file_for_tracks(csv_path)
        
        if not tracks:
            return None
            
        step_lengths, _ = calculate_step_lengths(tracks)
        squared_displacements, _ = calculate_squared_displacements(tracks)
        
        if len(step_lengths) == 0:
            return None
            
        file_stat = {
            'filename': csv_path.name,
            'filepath': str(csv_path),
            'n_tracks': len(tracks),
            'n_steps': len(step_lengths),
            'mean_step': _np.mean(step_lengths),
            'median_step': _np.median(step_lengths),
            'max_step': _np.max(step_lengths),
            'q99_step': _np.percentile(step_lengths, 99),
            'std_step': _np.std(step_lengths),
            'mean_sq_disp': _np.mean(squared_displacements),
            'max_sq_disp': _np.max(squared_displacements),
            'q99_sq_disp': _np.percentile(squared_displacements, 99)
        }
        return file_stat
        
    except Exception as e:
        print(f"Error analyzing {csv_path}: {e}")
        return None


def plot_outlier_tracks(all_tracks: List, outlier_track_indices: List[int], 
                       step_track_stats: List[Dict], save_dir: Path, n_plots: int = 12) -> None:
    """Plot tracks with outlier step lengths to visualize tracking issues.
    
    Args:
        all_tracks: List of track tuples: (coordinates, unique_id, cell_line, file_id)
        outlier_track_indices: Indices of tracks with outlier step lengths
        step_track_stats: Statistics for each track
        save_dir: Directory to save plots
        n_plots: Maximum number of outlier tracks to plot
    """
    if not outlier_track_indices:
        print("No outlier tracks to plot")
        return
    
    # Sort outlier tracks by maximum step length (worst first)
    outlier_stats = [(idx, step_track_stats[idx]) for idx in outlier_track_indices]
    outlier_stats.sort(key=lambda x: x[1]['max_step'], reverse=True)
    
    # Plot the worst outliers
    n_to_plot = min(n_plots, len(outlier_stats))
    
    # Create subplots
    fig_tracks, axes_tracks = plt.subplots(3, 4, figsize=(20, 15))
    axes_tracks = axes_tracks.flatten()
    
    print(f"Plotting {n_to_plot} worst outlier tracks...")
    
    for i in range(n_to_plot):
        track_idx, track_stat = outlier_stats[i]
        
        # Handle both old format and new format with metadata
        track_data = all_tracks[track_idx]
        if isinstance(track_data, tuple):
            track, unique_id, cell_line, file_id = track_data
            track_title = f'{unique_id}\n({cell_line})'
        else:
            track = track_data
            track_title = f'Track {track_idx}'
        
        ax = axes_tracks[i]
        
        # Plot the track
        ax.plot(track[:, 0], track[:, 1], 'b-', linewidth=1, alpha=0.7, label='Track')
        ax.plot(track[0, 0], track[0, 1], 'go', markersize=8, label='Start')
        ax.plot(track[-1, 0], track[-1, 1], 'ro', markersize=8, label='End')
        
        # Calculate step lengths and highlight the largest step
        dx = np.diff(track[:, 0])
        dy = np.diff(track[:, 1])
        step_lengths = np.sqrt(dx**2 + dy**2)
        
        if len(step_lengths) > 0:
            max_step_idx = np.argmax(step_lengths)
            
            # Highlight the largest step
            ax.plot([track[max_step_idx, 0], track[max_step_idx + 1, 0]], 
                   [track[max_step_idx, 1], track[max_step_idx + 1, 1]], 
                   'r-', linewidth=4, alpha=0.8, label=f'Max step: {step_lengths[max_step_idx]:.4f} μm')
        
        ax.set_xlabel('X (μm)')
        ax.set_ylabel('Y (μm)')
        ax.set_title(f'{track_title}\nMax: {track_stat["max_step"]:.4f} μm, '
                    f'Mean: {track_stat["mean_step"]:.4f} μm\nN steps: {track_stat["n_steps"]}', fontsize=FONT_SIZES['annotation'])
        ax.legend(fontsize=FONT_SIZES['annotation'])
        ax.grid(True, alpha=0.3)
        ax.set_aspect('equal')
    
    # Hide unused subplots
    for i in range(n_to_plot, len(axes_tracks)):
        axes_tracks[i].set_visible(False)
    
    plt.tight_layout()
    plt.savefig(save_dir / 'outlier_tracks_visualization.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    # Create a detailed plot of the worst track
    if outlier_stats:
        worst_track_idx, worst_track_stat = outlier_stats[0]
        worst_track_tuple = all_tracks[worst_track_idx]
        worst_track = worst_track_tuple[0]  # Extract coordinates from tuple
        
        fig_detail, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))
        
        # Plot 1: Track trajectory with step-by-step coloring
        dx = np.diff(worst_track[:, 0])
        dy = np.diff(worst_track[:, 1])
        step_lengths = np.sqrt(dx**2 + dy**2)
        
        # Color-code segments by step length
        for i in range(len(step_lengths)):
            color = plt.cm.viridis(step_lengths[i] / np.max(step_lengths))
            ax1.plot([worst_track[i, 0], worst_track[i + 1, 0]], 
                    [worst_track[i, 1], worst_track[i + 1, 1]], 
                    color=color, linewidth=3, alpha=0.8)
        
        ax1.plot(worst_track[0, 0], worst_track[0, 1], 'go', markersize=10, label='Start')
        ax1.plot(worst_track[-1, 0], worst_track[-1, 1], 'ro', markersize=10, label='End')
        
        ax1.set_xlabel('X (μm)')
        ax1.set_ylabel('Y (μm)')
        ax1.set_title(f'Worst Outlier Track {worst_track_idx}\nColor = Step Length')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        ax1.set_aspect('equal')
        
        # Add colorbar
        sm = plt.cm.ScalarMappable(cmap=plt.cm.viridis, 
                                  norm=plt.Normalize(vmin=0, vmax=np.max(step_lengths)))
        sm.set_array([])
        cbar = plt.colorbar(sm, ax=ax1)
        cbar.set_label('Step Length (μm)')
        
        # Plot 2: Step lengths over time
        ax2.plot(range(len(step_lengths)), step_lengths, 'b-o', markersize=4)
        ax2.set_xlabel('Step Number')
        ax2.set_ylabel('Step Length (μm)')
        ax2.set_title(f'Step Lengths Over Time\nMax: {np.max(step_lengths):.4f} μm')
        ax2.grid(True, alpha=0.3)
        
        # Highlight the maximum step
        max_step_idx = np.argmax(step_lengths)
        ax2.plot(max_step_idx, step_lengths[max_step_idx], 'ro', markersize=10, 
                label=f'Max step {max_step_idx}: {step_lengths[max_step_idx]:.4f} μm')
        ax2.legend()
        
        plt.tight_layout()
        plt.savefig(save_dir / 'worst_outlier_track_detailed.png', dpi=300, bbox_inches='tight')
        plt.show()


def plot_step_length_distributions_by_track_type(all_tracks: List[np.ndarray], 
                                                 outlier_track_indices: List[int], 
                                                 save_dir: Path) -> None:
    """Compare step length distributions between normal and outlier tracks."""
    
    # Separate tracks into normal and outlier groups
    normal_track_indices = [i for i in range(len(all_tracks)) if i not in outlier_track_indices]
    
    # Calculate step lengths for each group
    normal_step_lengths = []
    outlier_step_lengths = []
    
    for idx in normal_track_indices:
        track_tuple = all_tracks[idx]
        track = track_tuple[0] if isinstance(track_tuple, tuple) else track_tuple
        if len(track) >= 2:
            dx = np.diff(track[:, 0])
            dy = np.diff(track[:, 1])
            step_lengths = np.sqrt(dx**2 + dy**2)
            normal_step_lengths.extend(step_lengths)
    
    for idx in outlier_track_indices:
        track_tuple = all_tracks[idx]
        track = track_tuple[0] if isinstance(track_tuple, tuple) else track_tuple
        if len(track) >= 2:
            dx = np.diff(track[:, 0])
            dy = np.diff(track[:, 1])
            step_lengths = np.sqrt(dx**2 + dy**2)
            outlier_step_lengths.extend(step_lengths)
    
    normal_step_lengths = np.array(normal_step_lengths)
    outlier_step_lengths = np.array(outlier_step_lengths)
    
    # Create comparison plots
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    
    # Plot 1: Overlapping histograms
    axes[0, 0].hist(normal_step_lengths, bins=100, alpha=0.7, density=True, 
                   color='blue', label=f'Normal tracks (n={len(normal_track_indices)})')
    if len(outlier_step_lengths) > 0:
        axes[0, 0].hist(outlier_step_lengths, bins=100, alpha=0.7, density=True, 
                       color='red', label=f'Outlier tracks (n={len(outlier_track_indices)})')
    axes[0, 0].set_xlabel('Step Length (μm)')
    axes[0, 0].set_ylabel('Density')
    axes[0, 0].set_title('Step Length Distributions Comparison')
    axes[0, 0].legend()
    axes[0, 0].grid(True, alpha=0.3)
    axes[0, 0].set_xlim(0, np.percentile(np.concatenate([normal_step_lengths, outlier_step_lengths]), 99))
    
    # Plot 2: Log scale
    axes[0, 1].hist(normal_step_lengths, bins=100, alpha=0.7, density=True, 
                   color='blue', label='Normal tracks')
    if len(outlier_step_lengths) > 0:
        axes[0, 1].hist(outlier_step_lengths, bins=100, alpha=0.7, density=True, 
                       color='red', label='Outlier tracks')
    axes[0, 1].set_xlabel('Step Length (μm)')
    axes[0, 1].set_ylabel('Density')
    axes[0, 1].set_title('Step Length Distributions (Log Scale)')
    axes[0, 1].set_yscale('log')
    axes[0, 1].legend()
    axes[0, 1].grid(True, alpha=0.3)
    
    # Plot 3: Box plots
    box_data = [normal_step_lengths, outlier_step_lengths] if len(outlier_step_lengths) > 0 else [normal_step_lengths]
    box_labels = ['Normal', 'Outlier'] if len(outlier_step_lengths) > 0 else ['Normal']
    
    axes[1, 0].boxplot(box_data, labels=box_labels, patch_artist=True,
                      boxprops=dict(facecolor='lightblue'),
                      medianprops=dict(color='red', linewidth=2))
    axes[1, 0].set_ylabel('Step Length (μm)')
    axes[1, 0].set_title('Step Length Box Plots')
    axes[1, 0].grid(True, alpha=0.3)
    
    # Plot 4: CDFs
    normal_sorted = np.sort(normal_step_lengths)
    normal_cdf = np.arange(1, len(normal_sorted) + 1) / len(normal_sorted)
    axes[1, 1].plot(normal_sorted, normal_cdf, 'b-', linewidth=2, label='Normal tracks')
    
    if len(outlier_step_lengths) > 0:
        outlier_sorted = np.sort(outlier_step_lengths)
        outlier_cdf = np.arange(1, len(outlier_sorted) + 1) / len(outlier_sorted)
        axes[1, 1].plot(outlier_sorted, outlier_cdf, 'r-', linewidth=2, label='Outlier tracks')
    
    axes[1, 1].set_xlabel('Step Length (μm)')
    axes[1, 1].set_ylabel('Cumulative Probability')
    axes[1, 1].set_title('Cumulative Distribution Functions')
    axes[1, 1].legend()
    axes[1, 1].grid(True, alpha=0.3)
    axes[1, 1].set_xlim(0, np.percentile(np.concatenate([normal_step_lengths, outlier_step_lengths]), 99.5))
    
    plt.tight_layout()
    plt.savefig(save_dir / 'normal_vs_outlier_comparison.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    # Print statistics
    print(f"\nNORMAL vs OUTLIER TRACK COMPARISON:")
    print(f"Normal tracks ({len(normal_track_indices)} tracks):")
    print(f"  Mean step length: {np.mean(normal_step_lengths):.6f} μm")
    print(f"  Median step length: {np.median(normal_step_lengths):.6f} μm")
    print(f"  99th percentile: {np.percentile(normal_step_lengths, 99):.6f} μm")
    print(f"  Max step length: {np.max(normal_step_lengths):.6f} μm")
    
    if len(outlier_step_lengths) > 0:
        print(f"\nOutlier tracks ({len(outlier_track_indices)} tracks):")
        print(f"  Mean step length: {np.mean(outlier_step_lengths):.6f} μm")
        print(f"  Median step length: {np.median(outlier_step_lengths):.6f} μm")
        print(f"  99th percentile: {np.percentile(outlier_step_lengths, 99):.6f} μm")
        print(f"  Max step length: {np.max(outlier_step_lengths):.6f} μm")


def print_summary_statistics(step_lengths: np.ndarray, squared_displacements: np.ndarray, 
                            dataset_name: str = "Dataset") -> None:
    """Print comprehensive summary statistics."""
    
    print("\n" + "="*80)
    print(f"{dataset_name.upper()} STEP LENGTH ANALYSIS SUMMARY")
    print("="*80)
    
    print(f"\nTotal number of steps analyzed: {len(step_lengths):,}")
    print(f"Total number of squared displacements: {len(squared_displacements):,}")
    
    print(f"\nSTEP LENGTHS (μm):")
    print(f"  Mean:     {np.mean(step_lengths):.6f}")
    print(f"  Median:   {np.median(step_lengths):.6f}")
    print(f"  Std Dev:  {np.std(step_lengths):.6f}")
    print(f"  Min:      {np.min(step_lengths):.6f}")
    print(f"  Max:      {np.max(step_lengths):.6f}")
    print(f"  95th %:   {np.percentile(step_lengths, 95):.6f}")
    print(f"  99th %:   {np.percentile(step_lengths, 99):.6f}")
    print(f"  99.9th %: {np.percentile(step_lengths, 99.9):.6f}")
    
    print(f"\nSQUARED DISPLACEMENTS (μm²):")
    print(f"  Mean:     {np.mean(squared_displacements):.8f}")
    print(f"  Median:   {np.median(squared_displacements):.8f}")
    print(f"  Std Dev:  {np.std(squared_displacements):.8f}")
    print(f"  Min:      {np.min(squared_displacements):.8f}")
    print(f"  Max:      {np.max(squared_displacements):.8f}")
    print(f"  95th %:   {np.percentile(squared_displacements, 95):.8f}")
    print(f"  99th %:   {np.percentile(squared_displacements, 99):.8f}")
    print(f"  99.9th %: {np.percentile(squared_displacements, 99.9):.8f}")
    
    # Estimate diffusion coefficient from mean squared displacement
    # For 2D Brownian motion: <r²> = 4*D*Δt
    # Assuming Δt = 1/33.3 s (33.3 Hz frame rate)
    framerate_hz = 33.3
    dt = 1.0 / framerate_hz
    estimated_D = np.mean(squared_displacements) / (4 * dt)
    
    print(f"\nESTIMATED DIFFUSION COEFFICIENT (assuming {framerate_hz} Hz):")
    print(f"  D = <r²>/(4*Δt) = {estimated_D:.6f} μm²/s")
    
    # Check for potential outliers
    q99 = np.percentile(step_lengths, 99)
    outlier_count = np.sum(step_lengths > q99)
    outlier_percentage = 100 * outlier_count / len(step_lengths)
    
    print(f"\nOUTLIER ANALYSIS:")
    print(f"  Steps > 99th percentile: {outlier_count:,} ({outlier_percentage:.2f}%)")
    print(f"  99th percentile threshold: {q99:.6f} μm")
    
    if q99 > 10 * np.median(step_lengths):
        print(f"  WARNING: Large outliers detected! 99th percentile is {q99/np.median(step_lengths):.1f}x median")
        print(f"     This could indicate noise or tracking errors affecting HMM state 3")


def analyze_single_dataset(dataset_name: str, pattern: str, input_folder: Path, 
                          base_output_folder: Path) -> Dict:
    """Analyze a single dataset (Cell Lines or Leukemia) and return results.
    
    Args:
        dataset_name: Name of the dataset for display and folder naming
        pattern: Glob pattern to find CSV files
        input_folder: Base input folder path
        base_output_folder: Base output folder path
        
    Returns:
        Dictionary containing analysis results
    """
    import time
    
    print(f"\n{'='*80}")
    print(f"ANALYZING {dataset_name.upper()} DATASET")
    print(f"{'='*80}")
    
    # Create output folder for this dataset
    output_folder = base_output_folder / dataset_name.lower().replace(' ', '_')
    output_folder.mkdir(exist_ok=True)
    
    # Find CSV files
    csv_files = list(input_folder.glob(pattern))
    csv_files = [f for f in csv_files if 'Track_Info' not in f.name]
    
    # Exclude split files if this is not specifically looking for split files
    if "_split" not in pattern:
        csv_files = [f for f in csv_files if '_split' not in f.name]
    
    if not csv_files:
        print(f"No {dataset_name} CSV files found!")
        print(f"Looking for pattern: {pattern}")
        return {}
    
    print(f"Found {len(csv_files)} {dataset_name} CSV files")
    
    # Load all tracks
    print(f"\nLoading tracks from {dataset_name} CSV files...")
    n_workers = min(12, cpu_count())
    csv_paths = [str(p) for p in csv_files]
    print(csv_paths)
    load_start = time.time()
    with Pool(processes=n_workers) as pool:
        results = list(tqdm(
            pool.imap(process_csv_file_for_tracks, csv_paths), 
            total=len(csv_paths), 
            desc=f"Loading {dataset_name} files"
        ))
        
        all_tracks = []
        for file_tracks in results:
            if file_tracks:
                all_tracks.extend(file_tracks)
    
    load_time = time.time() - load_start
    
    if not all_tracks:
        print(f"No valid tracks found in {dataset_name}!")
        return {}
    
    print(f"Loaded {len(all_tracks)} tracks from {dataset_name} in {load_time:.2f} seconds")
    
    # Calculate step lengths and squared displacements
    print(f"\nCalculating step lengths and squared displacements for {dataset_name}...")
    calc_start = time.time()
    step_lengths, step_track_stats = calculate_step_lengths_parallel(all_tracks)
    squared_displacements, sq_track_stats = calculate_squared_displacements_parallel(all_tracks)
    calc_time = time.time() - calc_start
    
    if len(step_lengths) == 0:
        print(f"No valid step lengths calculated for {dataset_name}!")
        return {}
    
    print(f"Calculated {len(step_lengths)} step lengths for {dataset_name} in {calc_time:.2f} seconds")
    
    # Print summary statistics
    print_summary_statistics(step_lengths, squared_displacements, dataset_name)
    
    # Create visualizations
    print(f"\nCreating visualizations for {dataset_name}...")
    plot_step_length_analysis(step_lengths, squared_displacements, output_folder, dataset_name)
    
    # Analyze per-file statistics
    analyze_per_file_statistics(csv_files, output_folder)
    
    # Identify outlier tracks
    outlier_track_indices = identify_outlier_tracks(step_track_stats, threshold_percentile=99)
    
    if outlier_track_indices:
        print(f"\nFound {len(outlier_track_indices)} tracks with outlier step lengths in {dataset_name}")
        print("These tracks might be contributing to high values in HMM state 3")
        
        # Save outlier track information
        outlier_stats = [step_track_stats[i] for i in outlier_track_indices]
        df_outliers = pd.DataFrame(outlier_stats)
        df_outliers.to_csv(output_folder / 'outlier_tracks.csv', index=False)
        print(f"Outlier track details saved to {output_folder / 'outlier_tracks.csv'}")
        
        # Plot outlier tracks for visual inspection
        print(f"\nCreating outlier track visualizations for {dataset_name}...")
        plot_outlier_tracks(all_tracks, outlier_track_indices, step_track_stats, output_folder)
        
        # Compare normal vs outlier track distributions
        plot_step_length_distributions_by_track_type(all_tracks, outlier_track_indices, output_folder)
    else:
        print(f"\nNo outlier tracks found in {dataset_name} - step lengths appear well-behaved")
    
    # Save step length data for further analysis
    np.savetxt(output_folder / 'step_lengths.txt', step_lengths)
    np.savetxt(output_folder / 'squared_displacements.txt', squared_displacements)
    
    # Collect cell line information
    cell_lines_processed = set()
    if len(all_tracks) > 0 and isinstance(all_tracks[0], tuple):
        for track_data in all_tracks:
            _, unique_id, cell_line, file_id = track_data
            cell_lines_processed.add(cell_line)
    
    # Return results for comparison
    return {
        'dataset_name': dataset_name,
        'n_files': len(csv_files),
        'n_tracks': len(all_tracks),
        'n_steps': len(step_lengths),
        'cell_lines': sorted(list(cell_lines_processed)),
        'step_lengths': step_lengths,
        'squared_displacements': squared_displacements,
        'outlier_track_indices': outlier_track_indices,
        'mean_step': np.mean(step_lengths),
        'median_step': np.median(step_lengths),
        'q99_step': np.percentile(step_lengths, 99),
        'max_step': np.max(step_lengths),
        'load_time': load_time,
        'calc_time': calc_time,
        'output_folder': output_folder
    }


def create_comparison_plots(cell_lines_results: Dict, leukemia_results: Dict, 
                           base_output_folder: Path) -> None:
    """Create comparison plots between Cell Lines and Leukemia datasets."""
    
    if not cell_lines_results or not leukemia_results:
        print("Cannot create comparison - missing results from one or both datasets")
        return
    
    print(f"\n{'='*80}")
    print("CREATING DATASET COMPARISON PLOTS")
    print(f"{'='*80}")
    
    # Create comparison plots
    fig, axes = plt.subplots(2, 3, figsize=(20, 12))
    
    cell_steps = cell_lines_results['step_lengths']
    leuk_steps = leukemia_results['step_lengths']
    
    # Plot 1: Overlapping histograms (linear scale)
    axes[0, 0].hist(cell_steps, bins=100, alpha=0.6, density=True, color='blue', 
                   label=f'Cell Lines (n={len(cell_steps):,})')
    axes[0, 0].hist(leuk_steps, bins=100, alpha=0.6, density=True, color='red', 
                   label=f'Leukemia (n={len(leuk_steps):,})')
    axes[0, 0].set_xlabel('Step Length (μm)')
    axes[0, 0].set_ylabel('Density')
    axes[0, 0].set_title('Step Length Distributions - Dataset Comparison')
    axes[0, 0].legend()
    axes[0, 0].grid(True, alpha=0.3)
    axes[0, 0].set_xlim(0, np.percentile(np.concatenate([cell_steps, leuk_steps]), 99))
    
    # Plot 2: Log scale comparison
    axes[0, 1].hist(cell_steps, bins=100, alpha=0.6, density=True, color='blue', label='Cell Lines')
    axes[0, 1].hist(leuk_steps, bins=100, alpha=0.6, density=True, color='red', label='Leukemia')
    axes[0, 1].set_xlabel('Step Length (μm)')
    axes[0, 1].set_ylabel('Density')
    axes[0, 1].set_title('Step Length Distributions (Log Scale)')
    axes[0, 1].set_yscale('log')
    axes[0, 1].legend()
    axes[0, 1].grid(True, alpha=0.3)
    
    # Plot 3: CDF comparison
    cell_sorted = np.sort(cell_steps)
    cell_cdf = np.arange(1, len(cell_sorted) + 1) / len(cell_sorted)
    leuk_sorted = np.sort(leuk_steps)
    leuk_cdf = np.arange(1, len(leuk_sorted) + 1) / len(leuk_sorted)
    
    axes[0, 2].plot(cell_sorted, cell_cdf, 'b-', linewidth=2, label='Cell Lines')
    axes[0, 2].plot(leuk_sorted, leuk_cdf, 'r-', linewidth=2, label='Leukemia')
    axes[0, 2].set_xlabel('Step Length (μm)')
    axes[0, 2].set_ylabel('Cumulative Probability')
    axes[0, 2].set_title('Cumulative Distribution Comparison')
    axes[0, 2].legend()
    axes[0, 2].grid(True, alpha=0.3)
    axes[0, 2].set_xlim(0, np.percentile(np.concatenate([cell_steps, leuk_steps]), 99.5))
    
    # Plot 4: Box plot comparison
    axes[1, 0].boxplot([cell_steps, leuk_steps], 
                      labels=['Cell Lines', 'Leukemia'],
                      patch_artist=True,
                      boxprops=dict(facecolor='lightblue'),
                      medianprops=dict(color='red', linewidth=2))
    axes[1, 0].set_ylabel('Step Length (μm)')
    axes[1, 0].set_title('Step Length Box Plot Comparison')
    axes[1, 0].grid(True, alpha=0.3)
    
    # Plot 5: Percentile comparison
    percentiles = np.arange(90, 100, 0.5)
    cell_percentiles = [np.percentile(cell_steps, p) for p in percentiles]
    leuk_percentiles = [np.percentile(leuk_steps, p) for p in percentiles]
    
    axes[1, 1].plot(percentiles, cell_percentiles, 'b-o', linewidth=2, markersize=4, label='Cell Lines')
    axes[1, 1].plot(percentiles, leuk_percentiles, 'r-o', linewidth=2, markersize=4, label='Leukemia')
    axes[1, 1].set_xlabel('Percentile')
    axes[1, 1].set_ylabel('Step Length (μm)')
    axes[1, 1].set_title('High Percentile Comparison (90-99.5%)')
    axes[1, 1].legend()
    axes[1, 1].grid(True, alpha=0.3)
    
    # Plot 6: Summary statistics bar chart
    metrics = ['Mean', 'Median', '99th %ile', 'Max']
    cell_values = [cell_lines_results['mean_step'], cell_lines_results['median_step'], 
                   cell_lines_results['q99_step'], cell_lines_results['max_step']]
    leuk_values = [leukemia_results['mean_step'], leukemia_results['median_step'], 
                   leukemia_results['q99_step'], leukemia_results['max_step']]
    
    x = np.arange(len(metrics))
    width = 0.35
    
    axes[1, 2].bar(x - width/2, cell_values, width, label='Cell Lines', color='blue', alpha=0.7)
    axes[1, 2].bar(x + width/2, leuk_values, width, label='Leukemia', color='red', alpha=0.7)
    axes[1, 2].set_xlabel('Metric')
    axes[1, 2].set_ylabel('Step Length (μm)')
    axes[1, 2].set_title('Summary Statistics Comparison')
    axes[1, 2].set_xticks(x)
    axes[1, 2].set_xticklabels(metrics)
    axes[1, 2].legend()
    axes[1, 2].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(base_output_folder / 'dataset_comparison.png', dpi=300, bbox_inches='tight')
    plt.show()


def print_final_comparison(cell_lines_results: Dict, leukemia_results: Dict) -> None:
    """Print final comparison summary between datasets."""
    
    if not cell_lines_results or not leukemia_results:
        return
    
    print(f"\n{'='*80}")
    print("FINAL DATASET COMPARISON SUMMARY")
    print(f"{'='*80}")
    
    print(f"\nDATA VOLUME:")
    print(f"  Cell Lines: {cell_lines_results['n_files']} files, {cell_lines_results['n_tracks']} tracks, {cell_lines_results['n_steps']:,} steps")
    if cell_lines_results.get('cell_lines'):
        print(f"    Cell lines: {', '.join(cell_lines_results['cell_lines'])}")
    print(f"  Leukemia:   {leukemia_results['n_files']} files, {leukemia_results['n_tracks']} tracks, {leukemia_results['n_steps']:,} steps")
    if leukemia_results.get('cell_lines'):
        print(f"    Cell lines: {', '.join(leukemia_results['cell_lines'])}")
    
    print(f"\nSTEP LENGTH STATISTICS:")
    print(f"                    Cell Lines    Leukemia     Ratio (C/L)")
    print(f"  Mean (μm):        {cell_lines_results['mean_step']:.6f}   {leukemia_results['mean_step']:.6f}   {cell_lines_results['mean_step']/leukemia_results['mean_step']:.2f}")
    print(f"  Median (μm):      {cell_lines_results['median_step']:.6f}   {leukemia_results['median_step']:.6f}   {cell_lines_results['median_step']/leukemia_results['median_step']:.2f}")
    print(f"  99th %ile (μm):   {cell_lines_results['q99_step']:.6f}   {leukemia_results['q99_step']:.6f}   {cell_lines_results['q99_step']/leukemia_results['q99_step']:.2f}")
    print(f"  Max (μm):         {cell_lines_results['max_step']:.6f}   {leukemia_results['max_step']:.6f}   {cell_lines_results['max_step']/leukemia_results['max_step']:.2f}")
    
    print(f"\nOUTLIER ANALYSIS:")
    cell_outlier_pct = 100 * len(cell_lines_results['outlier_track_indices']) / cell_lines_results['n_tracks']
    leuk_outlier_pct = 100 * len(leukemia_results['outlier_track_indices']) / leukemia_results['n_tracks']
    print(f"  Cell Lines outlier tracks: {len(cell_lines_results['outlier_track_indices'])} ({cell_outlier_pct:.2f}%)")
    print(f"  Leukemia outlier tracks:   {len(leukemia_results['outlier_track_indices'])} ({leuk_outlier_pct:.2f}%)")
    
    print(f"\nPERFORMANCE:")
    print(f"  Cell Lines processing: {cell_lines_results['load_time']:.1f}s load + {cell_lines_results['calc_time']:.1f}s calc")
    print(f"  Leukemia processing:   {leukemia_results['load_time']:.1f}s load + {leukemia_results['calc_time']:.1f}s calc")
    
    # Interpretation
    print(f"\n{'='*80}")
    print("INTERPRETATION:")
    print(f"{'='*80}")
    
    ratio_99 = cell_lines_results['q99_step'] / leukemia_results['q99_step']
    ratio_max = cell_lines_results['max_step'] / leukemia_results['max_step']
    
    if ratio_99 > 2.0:
        print(" Cell Lines shows significantly higher 99th percentile step lengths")
        print("   This suggests Cell Lines may have more tracking noise or artifacts")
    elif ratio_99 > 1.5:
        print(" Cell Lines shows moderately higher 99th percentile step lengths")
        print("   Some difference in data quality or biological behavior")
    else:
        print(" Both datasets show similar 99th percentile step lengths")
        print("   Step length distributions appear comparable")
    
    if cell_outlier_pct > 2 * leuk_outlier_pct:
        print(" Cell Lines has significantly more outlier tracks")
        print("   Strong evidence for Cell Lines-specific issues affecting HMM state 3")
    elif cell_outlier_pct > 1.5 * leuk_outlier_pct:
        print(" Cell Lines has moderately more outlier tracks")
        print("   Some evidence for dataset-specific differences")
    else:
        print(" Both datasets have similar outlier track percentages")
        print("   Outlier behavior appears consistent across datasets")


def create_three_way_comparison_plots(cell_lines_results, cell_lines_split_results, leukemia_results, base_output_folder):
    """Create comprehensive comparison plots for three datasets: Cell Lines (original), Cell Lines (split), and Leukemia."""
    
    print("\nCreating three-way comparison plots...")
    
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    fig.suptitle('Three-Way Dataset Comparison: Cell Lines vs Cell Lines (Split) vs Leukemia', fontsize=FONT_SIZES['annotation'], fontweight='bold')
    
    # Dataset labels and colors
    datasets = [
        (cell_lines_results, 'Cell Lines (Original)', '#e74c3c'),
        (cell_lines_split_results, 'Cell Lines (Split)', '#3498db'), 
        (leukemia_results, 'Leukemia', '#2ecc71')
    ]
    
    # Plot 1: Step length histograms
    ax = axes[0, 0]
    for results, label, color in datasets:
        if results['step_lengths'] is not None and len(results['step_lengths']) > 0:
            ax.hist(results['step_lengths'], bins=100, alpha=0.6, label=label, color=color, density=True)
    ax.set_xlabel('Step Length (μm)')
    ax.set_ylabel('Density')
    ax.set_title('Step Length Distributions')
    ax.legend()
    ax.set_xlim(0, 1.0)  # Focus on reasonable range
    
    # Plot 2: Step length CDFs (for outlier detection)
    ax = axes[0, 1]
    for results, label, color in datasets:
        if results['step_lengths'] is not None and len(results['step_lengths']) > 0:
            sorted_steps = np.sort(results['step_lengths'])
            yvals = np.arange(1, len(sorted_steps) + 1) / len(sorted_steps)
            ax.plot(sorted_steps, yvals, label=label, color=color, linewidth=2)
    ax.set_xlabel('Step Length (μm)')
    ax.set_ylabel('Cumulative Probability')
    ax.set_title('Cumulative Distribution Functions')
    ax.legend()
    ax.set_xlim(0, 2.0)
    ax.grid(True, alpha=0.3)
    
    # Plot 3: Squared displacement histograms
    ax = axes[0, 2]
    for results, label, color in datasets:
        if results['squared_displacements'] is not None and len(results['squared_displacements']) > 0:
            ax.hist(results['squared_displacements'], bins=100, alpha=0.6, label=label, color=color, density=True)
    ax.set_xlabel('Squared Displacement (μm²)')
    ax.set_ylabel('Density')
    ax.set_title('Squared Displacement Distributions')
    ax.legend()
    ax.set_xlim(0, 2.0)  # Focus on reasonable range
    
    # Plot 4: Per-track statistics comparison
    ax = axes[1, 0]
    max_steps_data = []
    labels = []
    colors = []
    for results, label, color in datasets:
        if results['track_stats']:
            max_steps = [stat['max_step'] for stat in results['track_stats']]
            max_steps_data.append(max_steps)
            labels.append(label)
            colors.append(color)
    
    if max_steps_data:
        bp = ax.boxplot(max_steps_data, labels=labels, patch_artist=True)
        for patch, color in zip(bp['boxes'], colors):
            patch.set_facecolor(color)
            patch.set_alpha(0.6)
    ax.set_ylabel('Maximum Step Length per Track (μm)')
    ax.set_title('Per-Track Maximum Step Lengths')
    ax.tick_params(axis='x', rotation=45)
    
    # Plot 5: Statistics bar chart
    ax = axes[1, 1]
    x_pos = np.arange(len(datasets))
    metrics = ['mean_step', 'q95_step', 'q99_step', 'max_step']
    metric_labels = ['Mean', '95th %ile', '99th %ile', 'Maximum']
    
    bar_width = 0.2
    for i, metric in enumerate(metrics):
        values = [results[metric] for results, _, _ in datasets]
        ax.bar(x_pos + i*bar_width, values, bar_width, 
               label=metric_labels[i], alpha=0.8)
    
    ax.set_xlabel('Dataset')
    ax.set_ylabel('Step Length (μm)')
    ax.set_title('Key Statistics Comparison')
    ax.set_xticks(x_pos + bar_width * 1.5)
    ax.set_xticklabels([label for _, label, _ in datasets], rotation=45)
    ax.legend()
    
    # Plot 6: Outlier analysis
    ax = axes[1, 2]
    outlier_counts = []
    total_tracks = []
    for results, label, color in datasets:
        outlier_counts.append(len(results['outlier_track_indices']))
        total_tracks.append(results['n_tracks'])
    
    outlier_percentages = [100 * out / total for out, total in zip(outlier_counts, total_tracks)]
    bars = ax.bar(range(len(datasets)), outlier_percentages, 
                  color=[color for _, _, color in datasets], alpha=0.7)
    
    # Add count labels on bars
    for bar, count, total in zip(bars, outlier_counts, total_tracks):
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height + 0.1,
                f'{count}/{total}', ha='center', va='bottom', fontsize=FONT_SIZES['tick'])
    
    ax.set_xlabel('Dataset')
    ax.set_ylabel('Outlier Track Percentage (%)')
    ax.set_title('Outlier Track Analysis')
    ax.set_xticks(range(len(datasets)))
    ax.set_xticklabels([label for _, label, _ in datasets], rotation=45)
    
    plt.tight_layout()
    output_path = base_output_folder / 'three_way_comparison.png'
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"Three-way comparison plot saved to {output_path}")


def print_three_way_comparison(cell_lines_results, cell_lines_split_results, leukemia_results):
    """Print detailed three-way comparison statistics."""
    
    print(f"\n{'='*80}")
    print("THREE-WAY DATASET COMPARISON SUMMARY")
    print(f"{'='*80}")
    
    datasets = [
        (cell_lines_results, "Cell Lines (Original)"),
        (cell_lines_split_results, "Cell Lines (Split)"),
        (leukemia_results, "Leukemia")
    ]
    
    print(f"\nDATASET OVERVIEW:")
    for results, name in datasets:
        print(f"\n{name}:")
        print(f"  Files processed: {results['n_files']}")
        print(f"  Total tracks: {results['n_tracks']:,}")
        print(f"  Total steps: {results['n_steps']:,}")
        if results['n_steps'] > 0:
            print(f"  Steps per track: {results['n_steps'] / results['n_tracks']:.1f}")
    
    print(f"\nSTEP LENGTH STATISTICS:")
    print(f"{'Metric':<20} {'Original':<12} {'Split':<12} {'Leukemia':<12} {'Split vs Orig':<15}")
    print("-" * 75)
    
    metrics = [
        ('Mean (μm)', 'mean_step'),
        ('Median (μm)', 'median_step'), 
        ('Std Dev (μm)', 'std_step'),
        ('95th %ile (μm)', 'q95_step'),
        ('99th %ile (μm)', 'q99_step'),
        ('Maximum (μm)', 'max_step')
    ]
    
    for label, metric in metrics:
        orig_val = cell_lines_results[metric]
        split_val = cell_lines_split_results[metric]
        leuk_val = leukemia_results[metric]
        
        if orig_val > 0:
            improvement = ((orig_val - split_val) / orig_val) * 100
            improvement_str = f"{improvement:+.1f}%"
        else:
            improvement_str = "N/A"
        
        print(f"{label:<20} {orig_val:<12.4f} {split_val:<12.4f} {leuk_val:<12.4f} {improvement_str:<15}")
    
    print(f"\nOUTLIER ANALYSIS:")
    for results, name in datasets:
        outlier_pct = 100 * len(results['outlier_track_indices']) / results['n_tracks']
        print(f"  {name}: {len(results['outlier_track_indices'])} tracks ({outlier_pct:.2f}%)")
    
    # Calculate improvements from splitting
    orig_outliers = len(cell_lines_results['outlier_track_indices'])
    split_outliers = len(cell_lines_split_results['outlier_track_indices'])
    outlier_reduction = orig_outliers - split_outliers
    outlier_reduction_pct = (outlier_reduction / orig_outliers) * 100 if orig_outliers > 0 else 0
    
    print(f"\nSPLITTING EFFECTIVENESS:")
    print(f"  Outlier tracks reduced by: {outlier_reduction} ({outlier_reduction_pct:.1f}%)")
    
    orig_q99 = cell_lines_results['q99_step']
    split_q99 = cell_lines_split_results['q99_step']
    q99_improvement = ((orig_q99 - split_q99) / orig_q99) * 100 if orig_q99 > 0 else 0
    print(f"  99th percentile improved by: {q99_improvement:.1f}%")
    
    # Comparison with Leukemia
    print(f"\nCOMPARISON WITH LEUKEMIA:")
    leuk_q99 = leukemia_results['q99_step']
    orig_vs_leuk = orig_q99 / leuk_q99 if leuk_q99 > 0 else float('inf')
    split_vs_leuk = split_q99 / leuk_q99 if leuk_q99 > 0 else float('inf')
    
    print(f"  Original Cell Lines vs Leukemia (99th %ile ratio): {orig_vs_leuk:.2f}x")
    print(f"  Split Cell Lines vs Leukemia (99th %ile ratio): {split_vs_leuk:.2f}x")
    
    # Interpretation
    print(f"\n{'='*80}")
    print("INTERPRETATION:")
    print(f"{'='*80}")
    
    if q99_improvement > 20:
        print(" Track splitting showed significant improvement (>20% reduction in 99th percentile)")
        print("   The splitting successfully removed major outliers and noise")
    elif q99_improvement > 10:
        print(" Track splitting showed moderate improvement (10-20% reduction)")
        print("   Some benefit from splitting, but outliers may still remain")
    elif q99_improvement > 0:
        print(" Track splitting showed minimal improvement (<10% reduction)")
        print("   Limited benefit from splitting at this threshold")
    else:
        print(" Track splitting showed no improvement or made things worse")
        print("   The 0.4μm threshold may be too low, or other issues are present")
    
    if split_vs_leuk < 1.5:
        print(" Split Cell Lines now comparable to Leukemia dataset")
        print("   HMM state 3 issues should be significantly reduced")
    elif split_vs_leuk < 2.0:
        print(" Split Cell Lines closer to Leukemia but still elevated")
        print("   HMM state 3 should improve but may still show some issues")
    else:
        print(" Split Cell Lines still significantly different from Leukemia")
        print("   Additional cleaning or different thresholds may be needed")


def main():
    """Main analysis function for both Cell Lines and Leukemia datasets."""
    import time
    
    start_time = time.time()
    
    # Setup paths
    input_folder = Path(r'D:\000 - Data Tijmen')
    base_output_folder = Path(r'C:\Users\20203080\OneDrive - TU Eindhoven\Documents\Uni\Thesis\Results\comparative_analysis')
    base_output_folder.mkdir(exist_ok=True)
    
    print("COMPARATIVE STEP LENGTH ANALYSIS")
    print("="*50)
    print(f"Input folder: {input_folder}")
    print(f"Output folder: {base_output_folder}")
    print(f"Using multiprocessing with {min(12, cpu_count())} workers")
    
    
    # Analyze Cell Lines dataset (original)
    cell_lines_results = analyze_single_dataset(
        dataset_name="Cell Lines",
        pattern="Cell lines/**/FLT/ROIspotsred_*.csv",
        input_folder=input_folder,
        base_output_folder=base_output_folder
    )
    
    # Analyze Cell Lines dataset (original)
    cell_lines_results = analyze_single_dataset(
        dataset_name="Cell Lines Split",
        pattern="Cell lines/**/FLT/ROIspotsred_*_split.csv",
        input_folder=input_folder,
        base_output_folder=base_output_folder
    )
       
    # Analyze Leukemia dataset
    leukemia_results = analyze_single_dataset(
        dataset_name="Leukemia",
        pattern="Leukemia/**/FLT/ROIspotsred_*.csv",
        input_folder=input_folder,
        base_output_folder=base_output_folder
    )
    
    
    # Analyze Leukemia dataset
    leukemia_results = analyze_single_dataset(
        dataset_name="Leukemia split",
        pattern="Leukemia/**/FLT/ROIspotsred_*_split.csv",
        input_folder=input_folder,
        base_output_folder=base_output_folder
    )
    
    # Analyze Leukemia dataset
    leukemia_results = analyze_single_dataset(
        dataset_name="Leukemia TIM",
        pattern="Leukemia/**/Tim/ROIspotsred_*.csv",
        input_folder=input_folder,
        base_output_folder=base_output_folder
    )

    # Analyze Leukemia dataset
    leukemia_results = analyze_single_dataset(
        dataset_name="Leukemia Vada",
        pattern="Leukemia/**/Vada/ROIspotsred_*.csv",
        input_folder=input_folder,
        base_output_folder=base_output_folder
    )

    # Analyze Leukemia dataset
    leukemia_results = analyze_single_dataset(
        dataset_name="Leukemia Tala",
        pattern="Leukemia/**/Tala/ROIspotsred_*.csv",
        input_folder=input_folder,
        base_output_folder=base_output_folder
    )

    # Analyze Pleural Samples dataset
    pleural_samples_results = analyze_single_dataset(
        dataset_name="Pleural Samples",
        pattern="**/[Pp]leural [Ss]amples/**/**/ROI_C1_*.csv",
        input_folder=input_folder,
        base_output_folder=base_output_folder
    )

    # Create comparison plots
    if cell_lines_results and pleural_samples_results and leukemia_results:
        # Create three-way comparison plots
        create_three_way_comparison_plots(cell_lines_results, pleural_samples_results, leukemia_results, base_output_folder)
        print_three_way_comparison(cell_lines_results, pleural_samples_results, leukemia_results)
    elif cell_lines_results and leukemia_results:
        # Fallback to original two-way comparison if split files not found
        create_comparison_plots(cell_lines_results, leukemia_results, base_output_folder)
        print_final_comparison(cell_lines_results, leukemia_results)
    
    total_time = time.time() - start_time
    print(f"\nComplete analysis finished in {total_time:.2f} seconds!")
    print(f"Results saved to {base_output_folder}")
    
    print("\nRecommendations:")
    if pleural_samples_results:
        print("1. Compare original vs split Cell Lines to assess splitting effectiveness")
        print("2. Use split files for HMM training if they show significant improvement")
        print("3. Check three-way comparison plots to identify remaining issues")
        print("4. Consider adjusting split threshold if limited improvement observed")
        print("5. Re-train HMM model using split Cell Lines data and compare state 3 values")
    else:
        print("1. Run track splitting tool first: python split_cell_lines_tracks.py")
        print("2. Compare the dataset comparison plots to identify which dataset has more outliers")
        print("3. Check the per-file analysis for files with unusually large step lengths")
        print("4. Review outlier track visualizations to identify tracking artifacts")
        print("5. Consider filtering out outlier tracks or steps above reasonable thresholds")


if __name__ == '__main__':
    # Required for Windows multiprocessing
    import multiprocessing
    multiprocessing.freeze_support()
    main()

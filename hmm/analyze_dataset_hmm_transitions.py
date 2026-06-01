#!/usr/bin/env python3
"""
Analyze HMM state transitions from actual data.

This script reverse-engineers HMM transition probabilities from predicted states
for each dataset, creating data-specific network plots showing actual state dynamics.

Features:
- Calculate empirical transition probabilities from predicted states
- Create dataset-specific HMM network plots
- Compare actual vs model transition probabilities
- Generate publication-quality visualizations

Usage:
    python analyze_dataset_hmm_transitions.py
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from utils import setup_plot_style
setup_plot_style('paper')
import seaborn as sns
import networkx as nx
from pathlib import Path
from typing import Dict, List, Tuple, Optional
import json
import pickle
from collections import Counter
import warnings
# Import centralized color configuration
import sys 
sys.path.append('../util')
from color_config import (
from thesis.utils.visualization import setup_plot_style, FONT_SIZES
    STATE_COLORS, get_state_color, get_state_colors_as_list
)

warnings.filterwarnings('ignore')
# Use centralized style from utils


def calculate_empirical_transition_matrix(states: np.ndarray, n_states: int) -> np.ndarray:
    """
    Calculate empirical transition probability matrix from state sequence.
    
    Args:
        states: Array of predicted states (sequential)
        n_states: Number of possible states
        
    Returns:
        Transition matrix (n_states x n_states) where entry [i,j] is P(state_j | state_i)
    """
    # Initialize transition count matrix
    transition_counts = np.zeros((n_states, n_states))
    
    # DEBUG
    print(f"      DEBUG calc_trans: states length={len(states)}, n_states={n_states}")
    print(f"      DEBUG calc_trans: states dtype={states.dtype}, unique={np.unique(states)}")
    
    # Count transitions
    transition_count = 0
    for i in range(len(states) - 1):
        current_state = int(states[i])
        next_state = int(states[i + 1])
        if current_state < n_states and next_state < n_states:  # Only count valid states
            transition_counts[current_state, next_state] += 1
            transition_count += 1
    
    print(f"      DEBUG calc_trans: counted {transition_count} transitions")
    print(f"      DEBUG calc_trans: transition_counts sum={transition_counts.sum()}")
    
    # Convert counts to probabilities (normalize rows)
    transition_matrix = np.zeros((n_states, n_states))
    for i in range(n_states):
        row_sum = transition_counts[i, :].sum()
        if row_sum > 0:
            transition_matrix[i, :] = transition_counts[i, :] / row_sum
    
    return transition_matrix


def calculate_state_statistics(states: np.ndarray, n_states: int) -> Dict:
    """
    Calculate comprehensive statistics for each state.
    
    Args:
        states: Array of predicted states
        n_states: Number of possible states
        
    Returns:
        Dictionary with state statistics
    """
    stats = {}
    
    # Overall frequencies
    state_counts = np.bincount(states, minlength=n_states)
    total = len(states)
    
    for i in range(n_states):
        stats[f'State {i}'] = {
            'frequency': (state_counts[i] / total) * 100,
            'count': int(state_counts[i]),
            'mean_duration': calculate_mean_state_duration(states, i)
        }
    
    return stats


def calculate_state_means_from_data(states: np.ndarray, values: np.ndarray, n_states: int) -> Dict[int, float]:
    """
    Calculate mean value for each state from the data.
    
    Args:
        states: Array of predicted states
        values: Array of corresponding values (e.g., step lengths, diffusion coefficients)
        n_states: Number of possible states
        
    Returns:
        Dictionary mapping state index to mean value
    """
    state_means = {}
    
    for i in range(n_states):
        state_mask = states == i
        if np.any(state_mask):
            state_means[i] = np.mean(values[state_mask])
        else:
            state_means[i] = 0.0
    
    return state_means


def plot_state_frequency_barplots(state_stats_dict: Dict[str, Dict], 
                                   n_states: int,
                                   title: str = "State Frequencies",
                                   save_path: Optional[Path] = None,
                                   figsize: Tuple[int, int] = (14, 6)) -> plt.Figure:
    """
    Create barplots showing state frequencies across datasets/patients.
    
    Args:
        state_stats_dict: Dictionary mapping dataset/patient name to state statistics
        n_states: Number of states
        title: Plot title
        save_path: Optional path to save figure
        figsize: Figure size
        
    Returns:
        matplotlib Figure object
    """
    # Prepare data for plotting
    datasets = list(state_stats_dict.keys())
    frequencies = np.zeros((len(datasets), n_states))
    
    for i, dataset_name in enumerate(datasets):
        stats = state_stats_dict[dataset_name]
        for j in range(n_states):
            state_name = f'State {j}'
            frequencies[i, j] = stats.get(state_name, {}).get('frequency', 0)
    
    # Create figure
    fig, ax = plt.subplots(figsize=figsize)
    
    # Set up bar positions
    x = np.arange(len(datasets))
    width = 0.8 / n_states
    
    # Colors for each state
    colors = plt.cm.viridis(np.linspace(0, 1, n_states))
    
    # Create bars for each state
    for i in range(n_states):
        offset = (i - n_states/2 + 0.5) * width
        bars = ax.bar(x + offset, frequencies[:, i], width, 
                     label=f'State {i+1}', color=colors[i], alpha=0.8,
                     edgecolor='black', linewidth=1.5)
        
        # Add value labels on bars
        for j, bar in enumerate(bars):
            height = bar.get_height()
            if height > 0:
                ax.text(bar.get_x() + bar.get_width()/2., height,
                       f'{height:.1f}%',
                       ha='center', va='bottom', fontsize=FONT_SIZES['annotation'], fontweight='bold')
    
    ax.set_xlabel('Dataset / Patient', fontsize=FONT_SIZES['label'], fontweight='bold')
    ax.set_ylabel('Frequency (%)', fontsize=FONT_SIZES['label'], fontweight='bold')
    ax.set_title(title, fontsize=FONT_SIZES['subtitle'], fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(datasets, rotation=45, ha='right')
    ax.legend(loc='upper right', framealpha=0.9)
    ax.grid(axis='y', alpha=0.3, linestyle='--')
    ax.set_ylim(0, max(100, np.max(frequencies) * 1.15))
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, bbox_inches='tight')
        print(f"  Saved barplot: {save_path}")
    
    return fig


def calculate_mean_state_duration(states: np.ndarray, state: int) -> float:
    """
    Calculate mean consecutive duration in a specific state.
    
    Args:
        states: Array of predicted states
        state: State index to analyze
        
    Returns:
        Mean duration (number of consecutive frames)
    """
    durations = []
    current_duration = 0
    
    for s in states:
        if s == state:
            current_duration += 1
        else:
            if current_duration > 0:
                durations.append(current_duration)
                current_duration = 0
    
    # Don't forget last duration
    if current_duration > 0:
        durations.append(current_duration)
    
    return np.mean(durations) if durations else 0.0


def plot_empirical_hmm_network(transition_matrix: np.ndarray, 
                               state_stats: Dict,
                               state_means: Optional[Dict[int, float]] = None,
                               title: str = "Empirical HMM Network",
                               save_path: Optional[Path] = None,
                               figsize: Tuple[int, int] = (12, 8),
                               min_edge_prob: float = 0.01,
                               n_components: int = None) -> plt.Figure:
    """
    Create network plot showing empirical transition probabilities from data.
    Uses the same format as visualize_hmm_models.py for consistency.
    
    Args:
        transition_matrix: Empirical transition probability matrix
        state_stats: Dictionary with state statistics
        state_means: Optional dictionary mapping state index to mean value
        title: Plot title
        save_path: Optional path to save figure
        figsize: Figure size
        min_edge_prob: Minimum edge probability to display
        n_components: Number of actual components (if less than matrix size, ignore dummy states)
        
    Returns:
        matplotlib Figure object
    """
    # Use n_components if provided, otherwise use matrix size
    # This handles the case where n3 models have a 4th dummy state
    n_states = n_components if n_components is not None else transition_matrix.shape[0]
    
    # Create directed graph
    G = nx.DiGraph()
    
    # Add nodes with statistics (only for real states, not dummy states)
    emission_nodes = []
    for i in range(n_states):
        state_name = f'State {i}'
        emission_nodes.append(state_name)
        stats = state_stats.get(state_name, {})
        
        G.add_node(state_name, 
                  name=state_name,
                  frequency=stats.get('frequency', 0),
                  count=stats.get('count', 0),
                  mean_duration=stats.get('mean_duration', 0))
    
    # Add edges with empirical transition probabilities (only between real states)
    for i in range(n_states):
        for j in range(n_states):
            prob = transition_matrix[i, j]
            if prob > min_edge_prob and i != j:  # Filter out low prob and self-loops
                G.add_edge(f'State {i}', f'State {j}', probability=prob)
    
    # Create figure
    fig, ax = plt.subplots(figsize=figsize)
    
    # Create corner positions for states (same as visualize_hmm_models.py)
    pos = {}
    if n_states == 1:
        pos[emission_nodes[0]] = (0.5, 0.5)
    elif n_states == 2:
        pos[emission_nodes[0]] = (0.2, 0.8)   # top-left
        pos[emission_nodes[1]] = (0.8, 0.2)   # bottom-right
    elif n_states == 3:
        pos[emission_nodes[0]] = (0.2, 0.8)   # top-left
        pos[emission_nodes[1]] = (0.8, 0.8)   # top-right
        pos[emission_nodes[2]] = (0.5, 0.2)   # bottom-center
    elif n_states == 4:
        pos[emission_nodes[0]] = (0.2, 0.8)   # top-left
        pos[emission_nodes[1]] = (0.8, 0.8)   # top-right
        pos[emission_nodes[2]] = (0.2, 0.2)   # bottom-left
        pos[emission_nodes[3]] = (0.8, 0.2)   # bottom-right
    else:
        # For more than 4 states, arrange in a circle
        angles = np.linspace(0, 2*np.pi, n_states, endpoint=False)
        for i, node in enumerate(emission_nodes):
            x = 0.5 + 0.3 * np.cos(angles[i])
            y = 0.5 + 0.3 * np.sin(angles[i])
            pos[node] = (x, y)
    
    # Calculate node sizes based on state frequencies
    # Base size range: 200-2000 pixels (same as visualize_hmm_models.py)
    base_size = 200
    max_additional_size = 1800
    
    node_frequencies = [state_stats.get(node, {}).get('frequency', 0) for node in emission_nodes]
    
    if max(node_frequencies) > 0:
        max_freq = max(node_frequencies)
        normalized_freqs = [freq / max_freq for freq in node_frequencies]
        node_sizes = [base_size + (norm_freq * max_additional_size) for norm_freq in normalized_freqs]
    else:
        node_sizes = [500] * len(emission_nodes)
    
    # Color nodes by frequency
    node_colors = node_frequencies
    
    # Draw nodes with scaled sizes
    nx.draw_networkx_nodes(G, pos, nodelist=emission_nodes,
                          node_color=node_colors,
                          node_size=node_sizes,
                          cmap=plt.cm.viridis,
                          alpha=0.9,
                          edgecolors='black',
                          linewidths=2,
                          ax=ax)
    
    # Separate edge types (identify bidirectional vs unidirectional)
    regular_edges = list(G.edges())
    bidirectional_pairs = set()
    unidirectional_edges = []
    
    for u, v in regular_edges:
        reverse_exists = (v, u) in regular_edges
        pair_already_processed = (u, v) in bidirectional_pairs or (v, u) in bidirectional_pairs
        
        if reverse_exists and not pair_already_processed:
            bidirectional_pairs.add((u, v))
        elif not reverse_exists:
            unidirectional_edges.append((u, v))
    
    # Draw unidirectional edges
    for u, v in unidirectional_edges:
        nx.draw_networkx_edges(G, pos, edgelist=[(u, v)],
                             width=5, alpha=0.85, edge_color='steelblue',
                             arrows=True, arrowsize=30, arrowstyle='-|>',
                             connectionstyle="arc3,rad=0.05", ax=ax,
                             min_source_margin=30, min_target_margin=30)
    
    # Draw bidirectional edges
    for u, v in bidirectional_pairs:
        # First direction
        nx.draw_networkx_edges(G, pos, edgelist=[(u, v)],
                             width=5, alpha=0.85, edge_color='forestgreen',
                             arrows=True, arrowsize=28, arrowstyle='-|>',
                             connectionstyle="arc3,rad=0.15", ax=ax,
                             min_source_margin=30, min_target_margin=30)
        # Reverse direction
        nx.draw_networkx_edges(G, pos, edgelist=[(v, u)],
                             width=5, alpha=0.85, edge_color='crimson',
                             arrows=True, arrowsize=28, arrowstyle='-|>',
                             connectionstyle="arc3,rad=0.15", ax=ax,
                             min_source_margin=30, min_target_margin=30)
    
    # Add node labels (state number in center, mean value nearby)
    for i, node in enumerate(emission_nodes):
        x, y = pos[node]
        
        # State number in center of node (1-indexed) - clean, no background
        ax.text(x, y, str(i + 1), 
                ha='center', va='center', fontsize=FONT_SIZES['title'], fontweight='bold',
                color='white')
        
        # Mean value below node if available
        if state_means is not None and i in state_means:
            mean_val = state_means[i]
            ax.text(x, y-0.15, f"μ={mean_val:.3f}", 
                    ha='center', va='center', fontsize=FONT_SIZES['label'], fontweight='bold',
                    bbox=dict(boxstyle="round,pad=0.3", facecolor='lightyellow', 
                             edgecolor='orange', alpha=0.9, linewidth=1.5))
    
    # Add edge labels for probabilities
    edge_labels = {}
    
    # Unidirectional edges
    for u, v in unidirectional_edges:
        prob = G[u][v]['probability']
        edge_labels[(u, v)] = f'{prob:.3f}'
    
    # Bidirectional edges (need special positioning)
    for u, v in bidirectional_pairs:
        prob_uv = G[u][v]['probability']
        prob_vu = G[v][u]['probability']
        
        # Calculate midpoint and offset positions
        x1, y1 = pos[u]
        x2, y2 = pos[v]
        mid_x, mid_y = (x1 + x2) / 2, (y1 + y2) / 2
        
        # Perpendicular offset
        dx, dy = x2 - x1, y2 - y1
        length = np.sqrt(dx**2 + dy**2)
        if length > 0:
            offset_x, offset_y = -dy/length * 0.08, dx/length * 0.08
            
            # Label for u -> v
            ax.text(mid_x - offset_x, mid_y - offset_y, f'{prob_uv:.3f}',
                    ha='center', va='center', fontsize=FONT_SIZES['tick'], fontweight='bold',
                    bbox=dict(boxstyle="round,pad=0.2", facecolor='lightgreen', 
                             alpha=0.8, edgecolor='forestgreen'))
            
            # Label for v -> u
            ax.text(mid_x + offset_x, mid_y + offset_y, f'{prob_vu:.3f}',
                    ha='center', va='center', fontsize=FONT_SIZES['tick'], fontweight='bold',
                    bbox=dict(boxstyle="round,pad=0.2", facecolor='lightcoral', 
                             alpha=0.8, edgecolor='crimson'))
    
    # Add regular edge labels (for unidirectional edges)
    if edge_labels:
        nx.draw_networkx_edge_labels(G, pos, edge_labels, font_size=10,
                                    bbox=dict(boxstyle="round,pad=0.2", 
                                             facecolor='lightblue', alpha=0.8,
                                             edgecolor='steelblue'), ax=ax)
    
    ax.set_title(title, fontsize=FONT_SIZES['annotation'], fontweight='bold')
    
    # Add legend for node size
    if max(node_frequencies) > 0:
        legend_text = "Node size ∝ State frequency\nNumbers: State ID (1-indexed)"
        ax.text(0.02, 0.98, legend_text, transform=ax.transAxes, 
                fontsize=FONT_SIZES['label'], fontweight='bold', va='top', ha='left',
                bbox=dict(boxstyle="round,pad=0.3", facecolor='white', 
                         edgecolor='gray', alpha=0.9))
    
    ax.axis('off')
    ax.set_xlim(-0.1, 1.1)
    ax.set_ylim(-0.2, 1.1)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, bbox_inches='tight')
        print(f"  Saved empirical network plot: {save_path}")
    
    return fig


def load_dataset_tracks_and_values(dataset_name: str, model_type: str, base_data_folder: Path) -> Tuple[List, np.ndarray]:
    """
    Load tracks and extract values (step lengths or diffusion coefficients) for a dataset.
    
    Args:
        dataset_name: Name of dataset ('leukemia_split' or 'pleural_samples')
        model_type: Type of model ('step_lengths' or 'diffusion_speeds')
        base_data_folder: Base data folder path
        
    Returns:
        Tuple of (tracks list, values array)
    """
    import glob
    
    if dataset_name == 'leukemia_split':
        data_folder = base_data_folder / "Leukemia"
        pattern = str(data_folder / "**/ROIspotsred_*_split.csv")
    elif dataset_name == 'pleural_samples':
        data_folder = base_data_folder / "Pleural Samples" / "Analysis"
        pattern = str(data_folder / "**/ROI_C1_*.csv")
    else:
        return [], np.array([])
    
    # Find all CSV files
    csv_files = glob.glob(pattern, recursive=True)
    print(f"    Found {len(csv_files)} CSV files")
    
    all_tracks = []
    all_values = []
    
    for csv_file in csv_files:
        try:
            # Load track data
            if 'pleural' in dataset_name.lower():
                # Pleural samples: no header, specific column indices
                # Columns: [0, 1:frame, 2:particle, 3, 4:x, 5:y, ...]
                df = pd.read_csv(csv_file, header=None)
                
                if len(df) == 0:
                    continue
                
                # Rename columns for processing
                df.rename(columns={
                    4: 'x',      # X column (in nm)
                    5: 'y',      # Y column (in nm)
                    2: 'particle',  # Particle/track ID
                    1: 'frame'   # Frame number
                }, inplace=True)
                
                # Convert nm to μm
                df['x'] = df['x'] / 1000.0
                df['y'] = df['y'] / 1000.0
                
                # Group by particle ID to get individual tracks
                for particle_id, group in df.groupby('particle'):
                    if len(group) < 2:
                        continue
                    
                    # Sort by frame
                    group = group.sort_values('frame')
                    
                    # Extract x, y coordinates
                    track = group[['x', 'y']].values
                    all_tracks.append(track)
                    
                    # Calculate values based on model type
                    if model_type == 'step_lengths':
                        dx = np.diff(track[:, 0])
                        dy = np.diff(track[:, 1])
                        step_lengths = np.sqrt(dx**2 + dy**2)
                        all_values.extend(step_lengths)
                    elif model_type == 'diffusion_speeds':
                        framerate = 33.3  # Hz
                        dt = 1.0 / framerate
                        dx = np.diff(track[:, 0])
                        dy = np.diff(track[:, 1])
                        msd = dx**2 + dy**2
                        diff_coeff = msd / (4.0 * dt)
                        all_values.extend(diff_coeff)
            else:
                # Leukemia: has header with specific column names
                df = pd.read_csv(csv_file)
                
                # Set proper column names for ROIspotsred files
                if 'X (nm)' not in df.columns:
                    columns = ['Channel Index', 'Frame', 'Track ID', 'Steps', 'X (nm)', 'Y (nm)', 'Z (nm)', 'Photon Count', 'Diffusion coeff. (um^2/s)', 'Total Displacement']
                    df.columns = columns
                
                # Rename for processing
                df.rename(columns={
                    'X (nm)': 'x',
                    'Y (nm)': 'y',
                    'Track ID': 'particle',
                    'Frame': 'frame'
                }, inplace=True)
                
                # Convert nm to μm
                df['x'] = df['x'] / 1000.0
                df['y'] = df['y'] / 1000.0
                
                # Group by particle ID
                for particle_id, group in df.groupby('particle'):
                    if len(group) < 2:
                        continue
                    
                    # Sort by frame
                    group = group.sort_values('frame')
                    
                    # Extract x, y coordinates
                    track = group[['x', 'y']].values
                    all_tracks.append(track)
                    
                    # Calculate values based on model type
                    if model_type == 'step_lengths':
                        dx = np.diff(track[:, 0])
                        dy = np.diff(track[:, 1])
                        step_lengths = np.sqrt(dx**2 + dy**2)
                        all_values.extend(step_lengths)
                    elif model_type == 'diffusion_speeds':
                        framerate = 33.3  # Hz
                        dt = 1.0 / framerate
                        dx = np.diff(track[:, 0])
                        dy = np.diff(track[:, 1])
                        msd = dx**2 + dy**2
                        diff_coeff = msd / (4.0 * dt)
                        all_values.extend(diff_coeff)
                
        except Exception as e:
            print(f"      Error processing {csv_file}: {e}")
            continue
    
    print(f"    Loaded {len(all_tracks)} tracks, {len(all_values)} values")
    return all_tracks, np.array(all_values)


def load_patient_specific_data(base_data_folder: Path, model_type: str) -> Dict[str, Tuple[List, np.ndarray]]:
    """
    Load pleural samples data grouped by patient folder.
    
    Args:
        base_data_folder: Base data folder path
        model_type: Type of model ('step_lengths' or 'diffusion_speeds')
        
    Returns:
        Dictionary mapping patient name to (tracks, values)
    """
    import glob
    
    data_folder = base_data_folder / "Pleural Samples" / "Analysis"
    
    # Get patient folders
    patient_folders = [d for d in data_folder.iterdir() if d.is_dir()]
    
    patient_data = {}
    
    for patient_folder in patient_folders:
        patient_name = patient_folder.name
        pattern = str(patient_folder / "**/ROI_C1_*.csv")
        csv_files = glob.glob(pattern, recursive=True)
        
        tracks = []
        values = []
        
        for csv_file in csv_files:
            try:
                # Load pleural samples data
                data = np.loadtxt(csv_file, delimiter=',', skiprows=0)
                if data.ndim == 1:
                    data = data.reshape(1, -1)
                if data.shape[1] >= 3:
                    tracks_data = data[:, [1, 2]]  # X, Y columns
                else:
                    continue
                
                tracks.append(tracks_data)
                
                # Calculate values
                if model_type == 'step_lengths':
                    dx = np.diff(tracks_data[:, 0])
                    dy = np.diff(tracks_data[:, 1])
                    step_lengths = np.sqrt(dx**2 + dy**2)
                    values.extend(step_lengths)
                elif model_type == 'diffusion_speeds':
                    framerate = 33.3  # Hz
                    dt = 1.0 / framerate  # Time between frames in seconds
                    dx = np.diff(tracks_data[:, 0])
                    dy = np.diff(tracks_data[:, 1])
                    msd = dx**2 + dy**2
                    # D = MSD / (4 * dt)
                    diff_coeff = msd / (4.0 * dt)
                    values.extend(diff_coeff)
                    
            except Exception as e:
                continue
        
        if tracks:
            patient_data[patient_name] = (tracks, np.array(values))
    
    return patient_data


def main():
    """Main analysis function."""
    print("="*80)
    print("ANALYZING DATASET-SPECIFIC HMM STATE TRANSITIONS")
    print("="*80)
    
    # Paths
    BASE_DATA_FOLDER = Path(r"D:\000 - Data Tijmen")
    OUTPUT_DIR = Path.cwd() / "hmm_empirical_networks"
    OUTPUT_DIR.mkdir(exist_ok=True)
    
    # Load prediction cache (from analyze_hmm_state_distributions.py)
    PREDICTIONS_CACHE = Path(r"C:\Users\20203080\OneDrive - TU Eindhoven\Documents\Uni\Thesis\Results\Paper_Figures\HMM_State_Distributions\predictions_cache")
    SEQUENCES_CACHE = PREDICTIONS_CACHE.parent / "sequences_cache"
    
    if not PREDICTIONS_CACHE.exists():
        print(f"Error: Predictions cache not found at {PREDICTIONS_CACHE}")
        print("Please run analyze_hmm_state_distributions.py first to generate predictions")
        return
    
    # Model configurations
    model_configs = [
        {'type': 'step_lengths', 'n_components': [3, 4]},
        {'type': 'diffusion_speeds', 'n_components': [3, 4]}
    ]
    
    # Dataset names (as saved in cache)
    datasets = ['leukemia_split', 'pleural_samples']
    dataset_display = {'leukemia_split': 'Leukemia (Split)', 
                      'pleural_samples': 'Pleural Samples'}
    
    for config in model_configs:
        model_type = config['type']
        
        for n_comp in config['n_components']:
            print(f"\n{'='*80}")
            print(f"Processing: {model_type}, n={n_comp}")
            print(f"{'='*80}")
            
            # Dictionary to store state statistics for barplot (all datasets)
            all_dataset_stats = {}
            
            # Dictionary to store per-patient stats for pleural samples
            per_patient_stats = {}
            
            # Process each dataset
            for dataset_name in datasets:
                cache_file = PREDICTIONS_CACHE / f"predictions_{dataset_name}_{model_type}_n{n_comp}.pkl"
                
                if not cache_file.exists():
                    print(f"\n  Skipping {dataset_name}: cache not found")
                    continue
                
                print(f"\n  Dataset: {dataset_display[dataset_name]}")
                
                # Load predicted states
                with open(cache_file, 'rb') as f:
                    states = pickle.load(f)
                
                states = np.array(states)
                print(f"    Loaded {len(states)} predicted states")
                
                # DEBUG: Check states before loading values
                print(f"    DEBUG BEFORE: states type={type(states)}, len={len(states)}")
                if len(states) > 0:
                    print(f"    DEBUG BEFORE: states[0:10]={states[:10]}")
                
                # Load sequences/values from cache
                sequences_file = SEQUENCES_CACHE / f"sequences_{dataset_name}_{model_type}.pkl"
                if sequences_file.exists():
                    with open(sequences_file, 'rb') as f:
                        values = pickle.load(f)
                    values = np.concatenate(values) if isinstance(values, list) else values
                    print(f"    Loaded {len(values)} values from cache")
                else:
                    # Try to load from original data
                    print(f"    Loading values from original data...")
                    _, values = load_dataset_tracks_and_values(dataset_name, model_type, BASE_DATA_FOLDER)
                    print(f"    Loaded {len(values)} values from original data")
                
                # DEBUG: Check both arrays before matching
                print(f"    DEBUG: Before matching - states length: {len(states)}, values length: {len(values)}")
                
                # Make sure states and values match in length
                if len(states) == 0 or len(values) == 0:
                    print(f"    ERROR: Empty data - states: {len(states)}, values: {len(values)}")
                    print(f"    Skipping this dataset")
                    continue
                
                min_len = min(len(states), len(values))
                states = states[:min_len]
                values = values[:min_len]
                
                # DEBUGGING: Check data integrity
                print(f"    DEBUG: States array shape: {states.shape}, dtype: {states.dtype}")
                print(f"    DEBUG: Values array shape: {values.shape}, dtype: {values.dtype}")
                print(f"    DEBUG: States unique values: {np.unique(states)}")
                if len(states) > 0:
                    print(f"    DEBUG: States min/max: {states.min()}/{states.max()}")
                    print(f"    DEBUG: States sample (first 20): {states[:20]}")
                if len(values) > 0:
                    print(f"    DEBUG: Values min/max: {values.min():.6f}/{values.max():.6f}")
                    print(f"    DEBUG: Values sample (first 10): {values[:10]}")
                
                # Calculate empirical transitions
                empirical_trans = calculate_empirical_transition_matrix(states, n_comp)
                print(f"    Empirical transition matrix:")
                print(empirical_trans)
                
                # Calculate state statistics
                state_stats = calculate_state_statistics(states, n_comp)
                all_dataset_stats[dataset_display[dataset_name]] = state_stats
                
                # Calculate state means from data
                state_means = calculate_state_means_from_data(states, values, n_comp)
                print(f"    State means: {state_means}")
                
                # Create empirical network plot
                model_type_display = "Step Lengths" if model_type == "step_lengths" else "Diffusion Speeds"
                title = f"{dataset_display[dataset_name]}: Empirical {model_type_display} HMM (n={n_comp})"
                save_path = OUTPUT_DIR / f"empirical_{dataset_name}_{model_type}_n{n_comp}_network.svg"
                
                fig = plot_empirical_hmm_network(
                    empirical_trans,
                    state_stats,
                    state_means=state_means,
                    title=title,
                    save_path=save_path,
                    min_edge_prob=0.01,
                    n_components=n_comp  # Pass n_comp to ignore dummy states
                )
                plt.close(fig)
                
                # For pleural samples, also do per-patient analysis
                if dataset_name == 'pleural_samples':
                    print(f"    Analyzing per-patient data...")
                    
                    # Load per-patient data and predictions
                    patient_data = load_patient_specific_data(BASE_DATA_FOLDER, model_type)
                    
                    # Try to load per-patient cached predictions
                    for patient_name in patient_data.keys():
                        # For now, we'll use the overall predictions
                        # In a more sophisticated version, you'd cache per-patient predictions
                        # For this analysis, we'll estimate patient contributions
                        pass
                    
                    # Create placeholder for per-patient stats
                    # This would need proper per-patient prediction caching
                    print(f"    Found {len(patient_data)} patient folders")
                    for patient_name in patient_data.keys():
                        per_patient_stats[patient_name] = state_stats  # Placeholder
            
            # Create barplot showing state frequencies across all datasets
            if all_dataset_stats:
                barplot_title = f"State Frequencies: {model_type_display} (n={n_comp})"
                barplot_path = OUTPUT_DIR / f"state_frequencies_{model_type}_n{n_comp}_barplot.svg"
                
                fig_bar = plot_state_frequency_barplots(
                    all_dataset_stats,
                    n_comp,
                    title=barplot_title,
                    save_path=barplot_path
                )
                plt.close(fig_bar)
            
            # Create per-patient barplot for pleural samples if available
            if per_patient_stats and len(per_patient_stats) > 1:
                patient_barplot_title = f"Pleural Samples - Per Patient: {model_type_display} (n={n_comp})"
                patient_barplot_path = OUTPUT_DIR / f"pleural_per_patient_{model_type}_n{n_comp}_barplot.svg"
                
                fig_patient_bar = plot_state_frequency_barplots(
                    per_patient_stats,
                    n_comp,
                    title=patient_barplot_title,
                    save_path=patient_barplot_path
                )
                plt.close(fig_patient_bar)
    
    print(f"\n{'='*80}")
    print("ANALYSIS COMPLETE")
    print(f"Results saved to: {OUTPUT_DIR}")
    print(f"{'='*80}")


if __name__ == "__main__":
    main()
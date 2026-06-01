#!/usr/bin/env python3
"""
Generate paper-quality HMM figures with state distributions.

This script:
1. Uses Cell Lines Split HMM models as general models  
2. Predicts states for multiple datasets (Leukemia_split, Pleural Samples)
3. Creates bar plots showing state distributions for each dataset
4. Generates combined figures with HMM network (scaled nodes) and bar plots
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from utils import setup_plot_style
setup_plot_style('paper')
import seaborn as sns
from pathlib import Path
import pickle
import json
from typing import Dict, List, Tuple, Optional
import warnings
warnings.filterwarnings('ignore')
import sys
from pathlib import Path

# Add current dir (hmm/) and parent/utils to path
current_dir = Path(__file__).parent
utils_path = current_dir.parent / "utils"
hmm_path = current_dir

if str(hmm_path) not in sys.path:
    sys.path.insert(0, str(hmm_path))
if str(utils_path) not in sys.path:
    sys.path.insert(0, str(utils_path))

# Import centralized color configuration
try:
    from color_config import (
from thesis.utils.visualization import setup_plot_style, FONT_SIZES
        STATE_COLORS, get_state_color, get_state_colors_as_list,
        PATIENT_COLORS, get_patient_colors_as_list
    )
except ImportError as e:
    print(f"Warning: color_config not available: {e}")

# Import HMM visualization functions
try:
    from visualize_hmm_models import (
        plot_hmm_network, load_hmm_json, extract_model_info, 
        create_sorted_hmm_graph
    )
    HMM_VISUALIZATION_AVAILABLE = True
except ImportError:
    print("Warning: HMM visualization functions not available.")
    HMM_VISUALIZATION_AVAILABLE = False

# Import functions from analyze_hmm_state_distributions
try:
    from analyze_hmm_state_distributions import (
        process_csv_file_for_tracks,
        build_steplength_sequences_from_tracks,
        build_diffusion_sequences_from_tracks,
        load_hmm_model_json,
        GetStates,
        create_state_distribution_plot
    )
    HMM_ANALYSIS_AVAILABLE = True
except ImportError as e:
    print(f"Warning: analyze_hmm_state_distributions functions not available: {e}")
    HMM_ANALYSIS_AVAILABLE = False


def load_tracks_from_original_csvs(data_folder: Path, pattern: str = "**/*ROI*.csv") -> List:
    """
    Load tracks from original CSV files (not feature files).
    
    Args:
        data_folder: Path to folder containing original CSV track files
        pattern: Glob pattern to find CSV files
        
    Returns:
        List of track arrays
    """
    print(f"  Loading tracks from original CSV files in {data_folder}...")
    
    # Find CSV files matching the pattern
    csv_files = list(data_folder.glob(pattern))
    
    # Filter out feature files
    csv_files = [f for f in csv_files if 'features' not in f.name.lower() and 'track_info' not in f.name.lower()]
    
    if not csv_files:
        print(f"  No CSV files found matching pattern: {pattern}")
        return []
    
    print(f"  Found {len(csv_files)} CSV files")
    
    all_tracks = []
    for csv_file in csv_files:
        try:
            tracks = process_csv_file_for_tracks(str(csv_file))
            all_tracks.extend(tracks)
        except Exception as e:
            print(f"    Error processing {csv_file.name}: {e}")
    
    print(f"  Loaded {len(all_tracks)} tracks total")
    return all_tracks


def predict_states_for_dataset(tracks: List, model_path: Path, model_type: str, framerate: float = 33.3) -> List:
    """
    Predict HMM states for all tracks in a dataset.
    
    Args:
        tracks: List of track arrays (Nx2 coordinates)
        model_path: Path to HMM model JSON file
        model_type: Type of model ('step_lengths' or 'diffusion_speeds')
        framerate: Frame rate in Hz for diffusion calculations
        
    Returns:
        List of predicted states (flattened)
    """

    print(f"  Loading model: {model_path.name}")
    try:
        model = load_hmm_model_json(model_path)
    except Exception as e:
        print(f"    Error loading model: {e}")
        return []
    
    # Build sequences based on model type
    print(f"  Building {model_type} sequences from {len(tracks)} tracks...")
    if model_type == 'step_lengths':
        sequences = build_steplength_sequences_from_tracks(tracks)
    elif model_type == 'diffusion_speeds':
        sequences = build_diffusion_sequences_from_tracks(tracks, framerate)
    else:
        print(f"    Unknown model type: {model_type}")
        return []
    
    print(f"  Built {len(sequences)} sequences")
    
    # Predict states for each sequence
    print(f"  Predicting states...")
    all_states = []
    for sequence in sequences:
        if len(sequence) == 0:
            continue
        try:
            states, _ = GetStates(sequence, model)
            all_states.extend(states)
        except Exception as e:
            continue
    
    print(f"  Predicted {len(all_states)} states")
    return all_states


def calculate_state_frequencies(states: np.ndarray, n_states: int) -> Dict[str, float]:
    """
    Calculate state frequencies as percentages.
    
    Args:
        states: Array of predicted states
        n_states: Number of states in the model
        
    Returns:
        Dictionary mapping state names to frequencies (percentages)
    """
    if len(states) == 0:
        return {}
    
    state_counts = np.bincount(states, minlength=n_states)
    total = len(states)
    
    frequencies = {}
    for i in range(n_states):
        freq = (state_counts[i] / total) * 100
        frequencies[f'State {i}'] = freq
    
    return frequencies


def plot_state_distribution_bars(state_frequencies_dict: Dict[str, Dict[str, float]], 
                                 title: str = "State Distributions",
                                 save_path: Optional[Path] = None,
                                 figsize: Tuple[int, int] = (12, 6)) -> plt.Figure:
    """
    Create bar plots showing state distributions for multiple datasets.
    
    Args:
        state_frequencies_dict: Dict mapping dataset names to state frequencies
        title: Title for the plot
        save_path: Optional path to save the plot
        figsize: Figure size
        
    Returns:
        matplotlib Figure object
    """
    fig, ax = plt.subplots(figsize=figsize)
    
    # Prepare data for grouped bar plot
    datasets = list(state_frequencies_dict.keys())
    n_datasets = len(datasets)
    
    # Get state names from first dataset
    first_dataset = datasets[0]
    state_names = sorted(state_frequencies_dict[first_dataset].keys())
    n_states = len(state_names)
    
    # Set up bar positions
    x = np.arange(n_states)
    width = 0.8 / n_datasets if n_datasets > 1 else 0.6
    
    # Use custom patient colors for datasets (if available), otherwise use default colors
    colors = []
    for dataset in datasets:
        # Try to extract patient ID from dataset name
        from color_config import get_patient_color
        color = get_patient_color(dataset, default=None)
        if color is None:
            # Fallback to husl if patient not found
            colors = sns.color_palette("husl", n_datasets)
            break
        colors.append(color)
    
    # Plot bars for each dataset
    for i, dataset in enumerate(datasets):
        frequencies = [state_frequencies_dict[dataset].get(state, 0) for state in state_names]
        offset = (i - n_datasets/2 + 0.5) * width
        bars = ax.bar(x + offset, frequencies, width, label=dataset, 
                     color=colors[i], alpha=0.8, edgecolor='black', linewidth=1.5)
        
        # Add value labels on bars
        for bar in bars:
            height = bar.get_height()
            if height > 0:
                ax.text(bar.get_x() + bar.get_width()/2., height,
                       f'{height:.1f}%',
                       ha='center', va='bottom', fontsize=FONT_SIZES['label'], fontweight='bold')
    
    # Customize plot
    ax.set_xlabel('State', fontsize=FONT_SIZES['tick'], fontweight='bold')
    ax.set_ylabel('Frequency (%)', fontsize=FONT_SIZES['tick'], fontweight='bold')
    ax.set_title(title, fontsize=FONT_SIZES['label'], fontweight='bold', pad=20)
    ax.set_xticks(x)
    ax.set_xticklabels(state_names, fontsize=FONT_SIZES['annotation'])
    ax.legend(fontsize=FONT_SIZES['tick'], frameon=True, shadow=True)
    ax.grid(axis='y', alpha=0.3, linestyle='--')
    ax.set_ylim(0, max([max(freqs.values()) for freqs in state_frequencies_dict.values()]) * 1.15)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, bbox_inches='tight')
        print(f"  Saved bar plot: {save_path.name}")
    
    return fig


def create_combined_paper_figure(model_path: Path, 
                                 state_frequencies_dict: Dict[str, Dict[str, float]],
                                 model_type: str,
                                 n_components: int,
                                 save_path: Path):
    """
    Create a combined figure with HMM network and state distribution bars.
    
    Args:
        model_path: Path to HMM model JSON file
        state_frequencies_dict: Dict mapping dataset names to state frequencies
        model_type: Type of model ('step_lengths' or 'diffusion_speeds')
        n_components: Number of components in the model
        save_path: Path to save the combined figure
    """
    if not HMM_VISUALIZATION_AVAILABLE:
        print("  HMM visualization not available")
        return
    
    # Load model
    model_data = load_hmm_json(model_path)
    states, transitions, params = extract_model_info(model_data)
    G, sort_info = create_sorted_hmm_graph(states, transitions)
    
    # Create figure with subplots
    fig = plt.figure(figsize=(20, 10))
    gs = fig.add_gridspec(2, 2, height_ratios=[1, 1], width_ratios=[1.2, 1], 
                          hspace=0.3, wspace=0.3)
    
    # For each dataset, create a subplot with HMM network
    datasets = list(state_frequencies_dict.keys())
    
    for idx, dataset in enumerate(datasets[:2]):  # Show first 2 datasets
        ax = fig.add_subplot(gs[idx, 0])
        plt.sca(ax)
        
        # Get state frequencies for this dataset
        state_freqs = state_frequencies_dict[dataset]
        
        # Create HMM network with custom axes
        model_type_display = "Step Lengths" if model_type == 'step_lengths' else "Diffusion Speeds"
        title = f"{dataset}: {model_type_display} HMM (n={n_components})"
        
        # We need to manually draw the network on this axes
        # For now, create individual plots and combine later
        
    # Create bar plot on the right side (spanning both rows)
    ax_bars = fig.add_subplot(gs[:, 1])
    plt.sca(ax_bars)
    
    # Prepare data for grouped bar plot
    state_names = sorted(state_frequencies_dict[datasets[0]].keys())
    n_states = len(state_names)
    x = np.arange(n_states)
    width = 0.8 / len(datasets) if len(datasets) > 1 else 0.6
    colors = sns.color_palette("husl", len(datasets))
    
    # Plot bars
    for i, dataset in enumerate(datasets):
        frequencies = [state_frequencies_dict[dataset].get(state, 0) for state in state_names]
        offset = (i - len(datasets)/2 + 0.5) * width
        bars = ax_bars.bar(x + offset, frequencies, width, label=dataset, 
                          color=colors[i], alpha=0.8, edgecolor='black', linewidth=1.5)
        
        for bar in bars:
            height = bar.get_height()
            if height > 0:
                ax_bars.text(bar.get_x() + bar.get_width()/2., height,
                           f'{height:.1f}%',
                           ha='center', va='bottom', fontsize=FONT_SIZES['tick'], fontweight='bold')
    
    model_type_display = "Step Lengths" if model_type == 'step_lengths' else "Diffusion Speeds"
    ax_bars.set_xlabel('State', fontsize=FONT_SIZES['tick'], fontweight='bold')
    ax_bars.set_ylabel('Frequency (%)', fontsize=FONT_SIZES['tick'], fontweight='bold')
    ax_bars.set_title(f'State Distribution Comparison\n({model_type_display}, n={n_components})', 
                     fontsize=FONT_SIZES['label'], fontweight='bold', pad=20)
    ax_bars.set_xticks(x)
    ax_bars.set_xticklabels(state_names, fontsize=FONT_SIZES['annotation'])
    ax_bars.legend(fontsize=FONT_SIZES['annotation'], frameon=True, shadow=True)
    ax_bars.grid(axis='y', alpha=0.3, linestyle='--')
    
    plt.tight_layout()
    plt.savefig(save_path, bbox_inches='tight')
    plt.close()
    
    print(f"  Saved combined figure: {save_path.name}")


def main():
    """Main function to generate paper-quality HMM figures with state distributions."""
    
    if not HMM_ANALYSIS_AVAILABLE:
        print("ERROR: analyze_hmm_state_distributions functions not available!")
        return
    
    print("="*80)
    print("GENERATING PAPER-QUALITY HMM FIGURES WITH STATE DISTRIBUTIONS")
    print("Using Cell Lines Split models as general models")
    print("="*80)
    
    # Configuration
    BASE_DATA_FOLDER = Path(r"D:\000 - Data Tijmen")
    BASE_RESULTS_FOLDER = Path(r"C:\Users\20203080\OneDrive - TU Eindhoven\Documents\Uni\Thesis\Results")
    MODEL_DIR = Path(r"C:\Users\20203080\OneDrive - TU Eindhoven\Documents\Uni\Thesis\Scripts\DeepSPT\_Data\Simulated_diffusion_tracks")
    OUTPUT_DIR = BASE_RESULTS_FOLDER / "Paper_Figures" / "HMM_State_Distributions"
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    
    # Datasets to analyze (using Cell Lines Split model on all)
    # Use ORIGINAL data folders, not results folders
    datasets = [
        {
            'name': 'Leukemia (Split)',
            'data_folder': BASE_DATA_FOLDER / "Leukemia",
            'pattern': "**/ROIspotsred_*_split.csv"  # Original CSV files
        },
        {
            'name': 'Pleural Samples',
            'data_folder': BASE_DATA_FOLDER / "Pleural Samples" / "Analysis",
            'pattern': "**/ROI_C1_*.csv"  # Original CSV files - looks in the 4 patient folders
        }
    ]
    
    # Model configurations
    model_configs = [
        {'type': 'step_lengths', 'n_components': [3, 4]},
        {'type': 'diffusion_speeds', 'n_components': [3, 4]}
    ]
    
    framerate = 33.3  # Hz
    
    for config in model_configs:
        model_type = config['type']
        
        for n_comp in config['n_components']:
            print(f"\n{'='*80}")
            print(f"Processing: {model_type}, n={n_comp}")
            print(f"{'='*80}")
            
            # Cell Lines Split model (used as general model)
            # Try different naming conventions
            model_file = MODEL_DIR / f"hmm_leukemia_split_{model_type}_n{n_comp}.json"
            if not model_file.exists():
                model_file = MODEL_DIR / f"hmm_cell_lines_split_{model_type}_n{n_comp}.json"
            if not model_file.exists():
                print(f"  ⚠️  Model file not found")
                continue
            
            print(f"  Using model: {model_file.name}")
            
            # Store state predictions for all datasets
            dataset_states = {}
            state_frequencies_dict = {}
            
            # Process each dataset
            for dataset in datasets:
                dataset_name = dataset['name']
                data_folder = dataset['data_folder']
                pattern = dataset['pattern']
                
                print(f"\n  Dataset: {dataset_name}")
                print(f"  Data folder: {data_folder}")
                
                if not data_folder.exists():
                    print(f"    ⚠️  Data folder not found")
                    continue
                
                # Load tracks from original CSV files
                tracks = load_tracks_from_original_csvs(data_folder, pattern)
                
                if len(tracks) == 0:
                    print(f"    ⚠️  No tracks loaded")
                    continue
                
                # Predict states
                states = predict_states_for_dataset(tracks, model_file, model_type, framerate)
                
                if len(states) > 0:
                    dataset_states[dataset_name] = states
                    
                    # Calculate state frequencies
                    state_freqs = calculate_state_frequencies(np.array(states), n_comp)
                    state_frequencies_dict[dataset_name] = state_freqs
                    
                    print(f"    State frequencies:")
                    for state, freq in sorted(state_freqs.items()):
                        print(f"      {state}: {freq:.2f}%")
            
            # Generate visualizations if we have data
            if state_frequencies_dict:
                # 1. Create bar plot comparing state distributions
                bar_plot_path = OUTPUT_DIR / f"state_distributions_{model_type}_n{n_comp}_bars.svg"
                model_type_display = "Step Lengths" if model_type == 'step_lengths' else "Diffusion Speeds"
                title = f"HMM State Distributions: {model_type_display} (n={n_comp})"
                
                fig_bars = plot_state_distribution_bars(
                    state_frequencies_dict, 
                    title=title,
                    save_path=bar_plot_path,
                    figsize=(14, 7)
                )
                plt.close(fig_bars)
                
                # 2. Create individual HMM networks with scaled nodes for each dataset
                if HMM_VISUALIZATION_AVAILABLE:
                    model_data = load_hmm_json(model_file)
                    states_info, transitions, params = extract_model_info(model_data)
                    
                    for dataset_name, state_freqs in state_frequencies_dict.items():
                        G, sort_info = create_sorted_hmm_graph(states_info, transitions)
                        
                        safe_name = dataset_name.lower().replace(' ', '_').replace('(', '').replace(')', '')
                        network_path = OUTPUT_DIR / f"hmm_{safe_name}_{model_type}_n{n_comp}_network.svg"
                        
                        title = f"{dataset_name}: {model_type_display} HMM (n={n_comp})"
                        
                        fig_network = plot_hmm_network(
                            G, 
                            title=title, 
                            figsize=(16, 12),
                            save_path=network_path,
                            state_frequencies=state_freqs,
                            model_type=model_type
                        )
                        plt.close(fig_network)
    
    print(f"\n{'='*80}")
    print("PAPER FIGURES GENERATION COMPLETE")
    print(f"Figures saved to: {OUTPUT_DIR}")
    print(f"{'='*80}")


if __name__ == "__main__":
    main()
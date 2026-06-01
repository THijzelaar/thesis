#!/usr/bin/env python3
"""
Generate paper-quality HMM figures with state distributions.
Standalone version with all necessary functions included.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from utils import setup_plot_style
setup_plot_style('paper')
import seaborn as sns
from pathlib import Path
import pickle
import hashlib
import warnings
import sys
import re
sys.path.append("../utils")

# Import centralized color configuration
from color_config import (
    STATE_COLORS, get_state_color, get_state_colors_as_list,
    get_patient_color, PATIENT_COLORS
)

warnings.filterwarnings('ignore')

# Import HMM visualization functions
from visualize_hmm_models import (
    plot_hmm_network, load_hmm_json, extract_model_info, 
    create_sorted_hmm_graph
)

# Import pomegranate
from pomegranate import HiddenMarkovModel
from thesis.utils.visualization import setup_plot_style, FONT_SIZES


def natural_sort_key(patient_id):
    """
    Generate a sort key for natural sorting of patient IDs.
    Converts "1A", "2A", "10A" to sort correctly (1A, 2A, 10A).
    Also handles "Sample 1", "Sample 2", etc.
    """
    # Extract numeric and non-numeric parts
    parts = re.split(r'(\d+)', str(patient_id))
    # Convert numeric parts to integers, keep strings as-is
    return [int(p) if p.isdigit() else p.lower() for p in parts]


def process_csv_file_for_tracks(pth):
    """Process one CSV file and return list of track arrays."""
    import pandas as _pd
    from pathlib import Path as _Path

    file_tracks = []
    file_path = _Path(pth).resolve()
    try:
        if 'nanofitins' in str(file_path).lower():
            x_col, y_col, particle_col = 4, 5, 2
            df = _pd.read_csv(file_path, header=None)
            df.rename(columns={x_col: 'x', y_col: 'y', particle_col: 'particle'}, inplace=True)
            df['frame'] = df.groupby('particle').cumcount()
            df['x'] = df['x'] * 0.117
            df['y'] = df['y'] * 0.117
        elif 'pleural samples' in str(file_path).lower() or 'cell lines' in str(file_path).lower() or 'leukemia' in str(file_path).lower():
            x_col, y_col, particle_col = 'X (nm)', 'Y (nm)', 'Track ID'
            df = _pd.read_csv(file_path)
            if 'cell lines' in str(file_path).lower() or 'leukemia' in str(file_path).lower():
                columns = ['Channel Index', 'Frame', 'Track ID', 'Steps', 'X (nm)', 'Y (nm)', 'Z (nm)', 'Photon Count', 'Diffusion coeff. (um^2/s)', 'Total Displacement']
            else:
                columns = ['Channel Index', 'Frame', 'Track ID', 'Steps', 'X (nm)', 'Y (nm)', 'Z (nm)', 'Photon Count', 'Diffusion coeff. (um^2/s)', 'Total Displacement', 'Duration (us)']
            df.columns = columns
            df.rename(columns={x_col: 'x', y_col: 'y', particle_col: 'particle', 'Frame': 'frame'}, inplace=True)
            df['x'] = df['x'] / 1000
            df['y'] = df['y'] / 1000
        else:
            df = _pd.read_csv(file_path)
            if 'Track ID' in df.columns:
                df = df.rename(columns={'Track ID': 'particle'})
            if 'X (nm)' in df.columns and 'x' not in df.columns:
                df = df.rename(columns={'X (nm)': 'x', 'Y (nm)': 'y'})

        if 'frame' not in df.columns:
            group_col = 'particle' if 'particle' in df.columns else df.columns[0]
            df['frame'] = df.groupby(group_col).cumcount()

        if not {'particle', 'x', 'y'}.issubset(set(df.columns)):
            return []

        df = df.sort_values(by=['particle', 'frame']).reset_index(drop=True)
        for pid, g in df.groupby('particle'):
            coords = g[['x', 'y']].to_numpy(dtype=float)
            if coords.shape[0] >= 3:
                file_tracks.append(coords)
    except Exception as e:
        print(f"    Skipping {pth}: {e}")
    return file_tracks


def build_step_length_sequences(tracks):
    """Build sequences of step lengths from tracks."""
    sequences = []
    for track in tracks:
        if len(track) < 2:
            continue
        dx = np.diff(track[:, 0])
        dy = np.diff(track[:, 1])
        step_lengths = np.sqrt(dx**2 + dy**2)
        if len(step_lengths) > 0:
            sequences.append(step_lengths)
    return sequences


def build_diffusion_speed_sequences(tracks, framerate=33.3):
    """Build sequences of diffusion coefficients from tracks."""
    sequences = []
    time_per_frame = 1.0 / framerate
    
    for track in tracks:
        if len(track) < 2:
            continue
        dx = np.diff(track[:, 0])
        dy = np.diff(track[:, 1])
        squared_displacements = dx**2 + dy**2
        diffusion_coefficients = squared_displacements / (4.0 * time_per_frame)
        if len(diffusion_coefficients) > 0:
            sequences.append(diffusion_coefficients)
    return sequences


def GetStates(SL, model):
    """Predict the viterbi path for a series of steplengths based on a fitted HMM model."""
    SL_processed = []
    for i in range(len(SL)):
        if SL[i] == 0:
            SL_processed.append(1e-15)
        else:
            SL_processed.append(SL[i])
    
    states = model.predict(SL_processed, algorithm="viterbi")
    ms = [s.distribution.parameters[0] for s in model.states[:len(model.states)-2]]
    statemap = dict(zip(np.arange(len(ms))[np.argsort(ms)], np.arange(len(ms))))
    newstates = [statemap[s] for s in states[1:] if s in statemap]
    return newstates, model


def load_hmm_model_json(model_path):
    """Load HMM model from legacy JSON format."""
    with open(model_path, "r") as file:
        json_s = file.read()
    model = HiddenMarkovModel.from_json(json_s)
    return model


def get_cache_key(dataset_name, model_type, n_components):
    """Generate a cache key for predictions."""
    key_string = f"{dataset_name}_{model_type}_n{n_components}"
    # Use simple string instead of hash for readability
    safe_key = key_string.lower().replace(' ', '_').replace('(', '').replace(')', '')
    return safe_key


def save_predictions_to_cache(cache_dir, dataset_name, model_type, n_components, states):
    """Save predicted states to cache."""
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    
    cache_key = get_cache_key(dataset_name, model_type, n_components)
    cache_file = cache_dir / f"predictions_{cache_key}.pkl"
    
    with open(cache_file, 'wb') as f:
        pickle.dump(states, f)
    
    print(f"      Saved predictions to cache: {cache_file.name}")


def load_predictions_from_cache(cache_dir, dataset_name, model_type, n_components):
    """Load predicted states from cache if available."""
    cache_dir = Path(cache_dir)
    
    cache_key = get_cache_key(dataset_name, model_type, n_components)
    cache_file = cache_dir / f"predictions_{cache_key}.pkl"
    
    if cache_file.exists():
        try:
            with open(cache_file, 'rb') as f:
                states = pickle.load(f)
            print(f"    ✓ Loaded {len(states)} predictions from cache")
            return states
        except Exception as e:
            print(f"    ⚠️  Error loading cache: {e}")
            return None
    
    return None


def save_patient_predictions_to_cache(cache_dir, dataset_name, model_type, n_components, patient_states):
    """Save per-patient predicted states to cache."""
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    
    cache_key = get_cache_key(dataset_name, model_type, n_components)
    cache_file = cache_dir / f"predictions_per_patient_{cache_key}.pkl"
    
    with open(cache_file, 'wb') as f:
        pickle.dump(patient_states, f)
    
    print(f"    💾 Saved per-patient predictions to cache: {cache_file.name}")


def load_patient_predictions_from_cache(cache_dir, dataset_name, model_type, n_components):
    """Load per-patient predicted states from cache if available."""
    cache_dir = Path(cache_dir)
    
    cache_key = get_cache_key(dataset_name, model_type, n_components)
    cache_file = cache_dir / f"predictions_per_patient_{cache_key}.pkl"
    
    if cache_file.exists():
        try:
            with open(cache_file, 'rb') as f:
                patient_states = pickle.load(f)
            total_states = sum(len(states) for states in patient_states.values())
            print(f"    ✓ Loaded per-patient predictions from cache ({len(patient_states)} patients, {total_states} total states)")
            return patient_states
        except Exception as e:
            print(f"    ⚠️  Error loading patient cache: {e}")
            return None
    
    return None


def load_tracks_from_original_csvs(data_folder, pattern="**/*ROI*.csv"):
    """Load tracks from original CSV files."""
    print(f"  Loading tracks from {data_folder}...")
    
    csv_files = list(data_folder.glob(pattern))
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


def predict_states_for_dataset(tracks, model_path, model_type, framerate=33.3):
    """Predict HMM states for all tracks in a dataset."""
    print(f"  Loading model: {model_path.name}")
    try:
        model = load_hmm_model_json(model_path)
    except Exception as e:
        print(f"    Error loading model: {e}")
        return []
    
    print(f"  Building {model_type} sequences from {len(tracks)} tracks...")
    if model_type == 'step_lengths':
        sequences = build_step_length_sequences(tracks)
    elif model_type == 'diffusion_speeds':
        sequences = build_diffusion_speed_sequences(tracks, framerate)
    else:
        print(f"    Unknown model type: {model_type}")
        return []
    
    print(f"  Built {len(sequences)} sequences")
    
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


def calculate_state_frequencies(states, n_states):
    """Calculate state frequencies as percentages."""
    if len(states) == 0:
        return {}
    
    state_counts = np.bincount(states, minlength=n_states)
    total = len(states)
    
    frequencies = {}
    for i in range(n_states):
        freq = (state_counts[i] / total) * 100
        frequencies[f'State {i}'] = freq  # Use 0-based naming to match HMM graph nodes
    
    return frequencies


def plot_state_distribution_bars(state_frequencies_dict, title="State Distributions", 
                                 save_path=None, figsize=(12, 6)):
    """Create bar plots showing state distributions for multiple datasets."""
    fig, ax = plt.subplots(figsize=figsize)
    
    datasets = list(state_frequencies_dict.keys())
    n_datasets = len(datasets)
    
    first_dataset = datasets[0]
    state_names = sorted(state_frequencies_dict[first_dataset].keys())
    n_states = len(state_names)
    
    x = np.arange(n_states)
    width = 0.8 / n_datasets if n_datasets > 1 else 0.6
    
    colors = sns.color_palette("husl", n_datasets)
    
    for i, dataset in enumerate(datasets):
        frequencies = [state_frequencies_dict[dataset].get(state, 0) for state in state_names]
        offset = (i - n_datasets/2 + 0.5) * width
        bars = ax.bar(x + offset, frequencies, width, label=dataset, 
                     color=colors[i], alpha=0.8, edgecolor='black', linewidth=1.5)
        
        for bar in bars:
            height = bar.get_height()
            if height > 0:
                ax.text(bar.get_x() + bar.get_width()/2., height,
                       f'{height:.1f}%',
                       ha='center', va='bottom', fontsize=FONT_SIZES['annotation'], fontweight='bold')
    
    ax.set_xlabel('State', fontsize=FONT_SIZES['subtitle'], fontweight='bold')
    ax.set_ylabel('Frequency (%)', fontsize=FONT_SIZES['subtitle'], fontweight='bold')
    ax.set_title(title, fontsize=FONT_SIZES['annotation'], fontweight='bold', pad=20)
    ax.set_xticks(x)
    # Convert state names to 1-based for display (State 0 -> State 1, etc.)
    display_names = [f'State {int(s.split()[1]) + 1}' for s in state_names]
    ax.set_xticklabels(display_names, fontsize=FONT_SIZES['label'])
    ax.legend(fontsize=FONT_SIZES['label'], frameon=True, shadow=True, loc='best')
    ax.grid(axis='y', alpha=0.3, linestyle='--')
    ax.set_ylim(0, max([max(freqs.values()) for freqs in state_frequencies_dict.values()]) * 1.15)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, format='svg', bbox_inches='tight')
        print(f"  Saved bar plot: {save_path.name}")
    
    return fig


def plot_per_patient_distribution(patient_frequencies_dict, title="Per-Patient State Distributions",
                                  save_path=None, figsize=(16, 8)):
    """Create bar plot showing state distributions for each patient/sample individually."""
    fig, ax = plt.subplots(figsize=figsize)
    
    # Use natural sorting for patients
    patients = sorted(patient_frequencies_dict.keys(), key=natural_sort_key)
    n_patients = len(patients)
    
    # Get state names from first patient
    first_patient = patients[0]
    state_names = sorted(patient_frequencies_dict[first_patient].keys())
    n_states = len(state_names)
    
    # Set up grouped bar positions
    x = np.arange(n_patients)
    width = 0.8 / n_states if n_states > 1 else 0.6
    
    # Extract state numbers for color mapping (State 0, State 1, etc.)
    state_numbers = [int(state.split()[1]) for state in state_names]
    
    # Use state colors from color_config (0-based indexing)
    colors = [get_state_color(state_num, one_based=False) for state_num in state_numbers]
    
    # Plot bars for each state across all patients
    for state_idx, state_name in enumerate(state_names):
        frequencies = [patient_frequencies_dict[patient].get(state_name, 0) for patient in patients]
        offset = (state_idx - n_states/2 + 0.5) * width
        # Convert state name to 1-based for display (State 0 -> State 1, etc.)
        display_label = f'State {int(state_name.split()[1]) + 1}'
        bars = ax.bar(x + offset, frequencies, width, label=display_label, 
                     color=colors[state_idx], alpha=0.8, edgecolor='black', linewidth=1.5)
        
        # Add value labels on bars
        for bar in bars:
            height = bar.get_height()
            if height > 2:  # Only show label if bar is tall enough
                ax.text(bar.get_x() + bar.get_width()/2., height,
                       f'{height:.1f}',
                       ha='center', va='bottom', fontsize=FONT_SIZES['annotation'], fontweight='bold')
    
    ax.set_xlabel('Patient/Sample', fontsize=FONT_SIZES['subtitle'], fontweight='bold')
    ax.set_ylabel('Frequency (%)', fontsize=FONT_SIZES['subtitle'], fontweight='bold')
    ax.set_title(title, fontsize=FONT_SIZES['annotation'], fontweight='bold', pad=20)
    ax.set_xticks(x)
    ax.set_xticklabels(patients, fontsize=FONT_SIZES['label'], rotation=45, ha='right')
    ax.legend(fontsize=FONT_SIZES['label'], frameon=True, shadow=True, loc='best', ncol=n_states)
    ax.grid(axis='y', alpha=0.3, linestyle='--')
    ax.set_ylim(0, 100)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, format='svg', bbox_inches='tight')
        print(f"  Saved per-patient plot: {save_path.name}")
    
    return fig


def plot_stacked_state_distribution(patient_frequencies_dict, title="Stacked State Distributions",
                                    save_path=None, figsize=(14, 8), dataset_type="leukemia"):
    """
    Create stacked bar plot showing state distributions as percentages (0-100%) for each patient.
    Each bar represents one patient/sample, stacked with colored segments for each state.
    
    Parameters:
    -----------
    patient_frequencies_dict : dict
        Dictionary of {patient_id: {state_name: percentage}}
    title : str
        Plot title
    save_path : Path or None
        Where to save the figure
    figsize : tuple
        Figure size (width, height)
    dataset_type : str
        "leukemia" or "pleural" to determine patient color mapping
    """
    fig, ax = plt.subplots(figsize=figsize)
    
    # Use natural sorting for patients
    patients = sorted(patient_frequencies_dict.keys(), key=natural_sort_key)
    n_patients = len(patients)
    
    # Get state names from first patient and sort them
    first_patient = patients[0]
    state_names = sorted(patient_frequencies_dict[first_patient].keys())
    n_states = len(state_names)
    
    # Extract state numbers for color mapping (State 0, State 1, etc.)
    state_numbers = [int(state.split()[1]) for state in state_names]
    
    # Use state colors from color_config (0-based indexing)
    state_colors = [get_state_color(state_num, one_based=False) for state_num in state_numbers]
    
    # Get patient colors from color_config
    patient_colors_map = {}
    for patient in patients:
        # Extract the patient ID (e.g., "1A", "2A" from "Patient 1A")
        if dataset_type == "leukemia":
            patient_id = patient.replace("Patient ", "")
            patient_colors_map[patient] = get_patient_color(patient_id, default='#808080')
        else:  # pleural
            # For pleural, we don't have specific sample colors in PATIENT_COLORS
            # Use a default color scheme
            patient_colors_map[patient] = '#7E9FAA'  # Blue-gray default
    
    # Prepare data: each row = one patient, each column = one state
    data = np.zeros((n_patients, n_states))
    for i, patient in enumerate(patients):
        for j, state_name in enumerate(state_names):
            data[i, j] = patient_frequencies_dict[patient].get(state_name, 0)
    
    # Create stacked bars
    x = np.arange(n_patients)
    bar_width = 0.7
    
    # Plot stacked bars (each segment is a state)
    bottoms = np.zeros(n_patients)
    bars_list = []
    for j, state_name in enumerate(state_names):
        # Convert state name to 1-based for display (State 0 -> State 1, etc.)
        display_label = f'State {int(state_name.split()[1]) + 1}'
        bars = ax.bar(x, data[:, j], bar_width, bottom=bottoms, 
                     label=display_label, color=state_colors[j], 
                     edgecolor='white', linewidth=1.5, alpha=0.9)
        bars_list.append(bars)
        bottoms += data[:, j]
    
    # Use autoscale for tighter plot
    ax.autoscale(enable=True, axis='x', tight=True)
    
    # Customize plot
    ax.set_ylabel('State Composition (%)', fontsize=FONT_SIZES['subtitle'], fontweight='bold')
    ax.set_title(title, fontsize=FONT_SIZES['annotation'], fontweight='bold', pad=20)
    ax.set_xticks(x)
    # Remove "Patient" prefix from labels
    patient_labels = [p.replace("Patient ", "") for p in patients]
    ax.set_xticklabels(patient_labels, fontsize=FONT_SIZES['label'], rotation=45, ha='right')
    ax.set_ylim(0, 100)
    ax.set_yticks(np.arange(0, 101, 10))
    
    # Legend
    ax.legend(fontsize=FONT_SIZES['label'], frameon=True, shadow=True, loc='upper left', 
             bbox_to_anchor=(1.02, 1), ncol=1)
    
    # Grid
    ax.grid(axis='y', alpha=0.3, linestyle='--', zorder=0)
    ax.set_axisbelow(True)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, format='svg', bbox_inches='tight')
        print(f"  Saved stacked bar plot: {save_path.name}")
    
    return fig


def extract_patient_identifier(csv_path):
    """Extract patient/sample identifier from CSV file path."""
    path_str = str(csv_path)
    
    # For Pleural Samples - extract patient number and rename
    if 'pleural' in path_str.lower():
        # Look for patient folders like "Patient 1", "Patient 2", etc.
        import re
        match = re.search(r'Patient[_\s]+(\d+)', path_str, re.IGNORECASE)
        if match:
            patient_num = match.group(1)
            return f"Sample {patient_num}"
        # Fallback: try to find any number in the path
        match = re.search(r'(\d+)', csv_path.stem)
        if match:
            return f"Sample {match.group(1)}"
        return "Sample Unknown"
    
    # For Leukemia - extract patient identifier
    elif 'leukemia' in path_str.lower():
        # Look for patient folders like "Patient 1A", "Patient 2A", etc.
        import re
        match = re.search(r'Patient[_\s]+(\d+[A-Z]?)', path_str, re.IGNORECASE)
        if match:
            return f"Patient {match.group(1)}"
        return "Patient Unknown"
    
    return "Unknown"


def predict_states_per_patient(data_folder, pattern, model_path, model_type, framerate=33.3, exclude_patients=None):
    """Predict HMM states for each patient/sample separately."""
    if exclude_patients is None:
        exclude_patients = []
    
    print(f"  Loading CSV files from {data_folder}...")
    
    csv_files = list(data_folder.glob(pattern))
    csv_files = [f for f in csv_files if 'features' not in f.name.lower() and 'track_info' not in f.name.lower()]
    
    if not csv_files:
        print(f"  No CSV files found")
        return {}
    
    print(f"  Found {len(csv_files)} CSV files")
    
    # Load model once
    print(f"  Loading model: {model_path.name}")
    try:
        model = load_hmm_model_json(model_path)
    except Exception as e:
        print(f"    Error loading model: {e}")
        return {}
    
    # Group files by patient
    patient_files = {}
    for csv_file in csv_files:
        patient_id = extract_patient_identifier(csv_file)
        
        # Skip excluded patients
        if any(excluded in patient_id for excluded in exclude_patients):
            print(f"    Skipping excluded patient: {patient_id}")
            continue
        
        if patient_id not in patient_files:
            patient_files[patient_id] = []
        patient_files[patient_id].append(csv_file)
    
    print(f"  Identified {len(patient_files)} patients/samples (after exclusions)")
    
    # Predict states for each patient
    patient_states = {}
    for patient_id, files in sorted(patient_files.items(), key=lambda x: natural_sort_key(x[0])):
        print(f"    Processing {patient_id} ({len(files)} files)...")
        
        # Load tracks for this patient
        patient_tracks = []
        for csv_file in files:
            try:
                tracks = process_csv_file_for_tracks(str(csv_file))
                patient_tracks.extend(tracks)
            except Exception as e:
                continue
        
        if len(patient_tracks) == 0:
            print(f"      No tracks loaded for {patient_id}")
            continue
        
        # Build sequences
        if model_type == 'step_lengths':
            sequences = build_step_length_sequences(patient_tracks)
        elif model_type == 'diffusion_speeds':
            sequences = build_diffusion_speed_sequences(patient_tracks, framerate)
        else:
            continue
        
        # Predict states
        all_states = []
        for sequence in sequences:
            if len(sequence) == 0:
                continue
            try:
                states, _ = GetStates(sequence, model)
                all_states.extend(states)
            except:
                continue
        
        if len(all_states) > 0:
            patient_states[patient_id] = all_states
            print(f"      Predicted {len(all_states)} states for {patient_id}")
    
    return patient_states


def main():
    """Main function to generate paper-quality HMM figures with state distributions."""
    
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
    
    # Cache directory for predictions
    CACHE_DIR = OUTPUT_DIR / "predictions_cache"
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    
    # Datasets to analyze
    datasets = [
        {
            'name': 'Leukemia (Split)',
            'data_folder': BASE_DATA_FOLDER / "Leukemia",
            'pattern': "**/FLT/ROIspotsred_*_split.csv",
            'exclude_patients': ['2H', '5H', '6H', '7H']  # Exclude healthy samples
        },
        {
            'name': 'Pleural Samples',
            'data_folder': BASE_DATA_FOLDER / "Pleural Samples",
            'pattern': "**/Analysis/**/ROI_C1_*.csv",
            'exclude_patients': []  # No exclusions for pleural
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
            model_file = MODEL_DIR / f"hmm_cell_lines_split_{model_type}_n{n_comp}.json"
            
            if not model_file.exists():
                print(f"  ⚠️  Model file not found: {model_file.name}")
                continue
            
            print(f"  Using model: {model_file.name}")
            
            dataset_states = {}
            state_frequencies_dict = {}
            all_patient_states = {}  # Store per-patient states
            
            # Process each dataset
            for dataset in datasets:
                dataset_name = dataset['name']
                data_folder = dataset['data_folder']
                pattern = dataset['pattern']
                exclude_patients = dataset.get('exclude_patients', [])
                
                print(f"\n  Dataset: {dataset_name}")
                print(f"  Data folder: {data_folder}")
                if exclude_patients:
                    print(f"  Excluding patients: {', '.join(exclude_patients)}")
                
                if not data_folder.exists():
                    print(f"    ⚠️  Data folder not found")
                    continue
                
                # 1. Overall dataset analysis
                print(f"\n    === Overall Dataset Analysis ===")
                
                # Try to load from cache first
                cached_states = load_predictions_from_cache(CACHE_DIR, dataset_name, model_type, n_comp)
                #cached_states = None
                if cached_states is not None:
                    states = cached_states
                else:
                    # Load tracks and predict
                    tracks = load_tracks_from_original_csvs(data_folder, pattern)
                    
                    if len(tracks) == 0:
                        print(f"    ⚠️  No tracks loaded")
                        continue
                    
                    # Predict states for overall dataset
                    states = predict_states_for_dataset(tracks, model_file, model_type, framerate)
                    
                    # Save to cache
                    if len(states) > 0:
                        save_predictions_to_cache(CACHE_DIR, dataset_name, model_type, n_comp, states)
                
                if len(states) > 0:
                    dataset_states[dataset_name] = states
                    
                    # Calculate state frequencies
                    state_freqs = calculate_state_frequencies(np.array(states), n_comp)
                    state_frequencies_dict[dataset_name] = state_freqs
                    
                    print(f"    Overall state frequencies:")
                    for state, freq in sorted(state_freqs.items()):
                        print(f"      {state}: {freq:.2f}%")
                
                # 2. Per-patient analysis
                print(f"\n    === Per-Patient Analysis ===")
                
                # Try to load from cache first
                cached_patient_states = load_patient_predictions_from_cache(CACHE_DIR, dataset_name, model_type, n_comp)
                if cached_patient_states is not None:
                    patient_states = cached_patient_states
                else:
                    # Predict per-patient states with exclusions
                    patient_states = predict_states_per_patient(data_folder, pattern, model_file, model_type, framerate, exclude_patients)
                    
                    # Save to cache
                    if patient_states:
                        save_patient_predictions_to_cache(CACHE_DIR, dataset_name, model_type, n_comp, patient_states)
                
                if patient_states:
                    # Store with dataset prefix
                    for patient_id, states in patient_states.items():
                        full_key = f"{dataset_name}_{patient_id}"
                        all_patient_states[full_key] = states
                    
                    print(f"    Per-patient state frequencies:")
                    for patient_id in sorted(patient_states.keys(), key=natural_sort_key):
                        states = patient_states[patient_id]
                        state_freqs = calculate_state_frequencies(np.array(states), n_comp)
                        print(f"      {patient_id}:")
                        for state, freq in sorted(state_freqs.items()):
                            print(f"        {state}: {freq:.2f}%")
            
            # Generate visualizations if we have data
            if state_frequencies_dict:
                model_type_display = "Step Lengths" if model_type == 'step_lengths' else "Diffusion Speeds"
                
                # 1. Create bar plot comparing overall state distributions across datasets
                bar_plot_path = OUTPUT_DIR / f"state_distributions_{model_type}_n{n_comp}_overall.svg"
                title = f"HMM State Distributions (Overall): {model_type_display} (n={n_comp})"
                
                fig_bars = plot_state_distribution_bars(
                    state_frequencies_dict, 
                    title=title,
                    save_path=bar_plot_path,
                    figsize=(14, 7)
                )
                plt.close(fig_bars)
                
                # 2. Create per-patient bar plots for each dataset separately
                if all_patient_states:
                    # Group by dataset
                    for dataset in datasets:
                        dataset_name = dataset['name']
                        
                        # Extract patient states for this dataset
                        dataset_patient_freqs = {}
                        for full_key, states in all_patient_states.items():
                            if full_key.startswith(dataset_name + "_"):
                                patient_id = full_key.replace(dataset_name + "_", "")
                                state_freqs = calculate_state_frequencies(np.array(states), n_comp)
                                dataset_patient_freqs[patient_id] = state_freqs
                        
                        if dataset_patient_freqs:
                            safe_dataset_name = dataset_name.lower().replace(' ', '_').replace('(', '').replace(')', '')
                            per_patient_plot_path = OUTPUT_DIR / f"state_distributions_{model_type}_n{n_comp}_{safe_dataset_name}_per_patient.svg"
                            title = f"Per-Patient State Distributions: {dataset_name}\n{model_type_display} (n={n_comp})"
                            
                            fig_per_patient = plot_per_patient_distribution(
                                dataset_patient_freqs,
                                title=title,
                                save_path=per_patient_plot_path,
                                figsize=(16, 8)
                            )
                            plt.close(fig_per_patient)
                            
                            # Also create stacked bar plot
                            stacked_plot_path = OUTPUT_DIR / f"state_distributions_{model_type}_n{n_comp}_{safe_dataset_name}_stacked.svg"
                            title_stacked = f"State Composition"
                            
                            # Determine dataset type for color mapping
                            dataset_type = "leukemia" if "leukemia" in dataset_name.lower() else "pleural"
                            
                            fig_stacked = plot_stacked_state_distribution(
                                dataset_patient_freqs,
                                title=title_stacked,
                                save_path=stacked_plot_path,
                                figsize=(14, 8),
                                dataset_type=dataset_type
                            )
                            plt.close(fig_stacked)
                
                # 3. Create individual HMM networks with scaled nodes for each dataset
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
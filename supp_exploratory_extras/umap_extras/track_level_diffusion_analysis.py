"""
Track-Level Diffusion Type Analysis
Creates publication-quality visualizations of tracks classified by diffusion type.

This module handles:
1. Classification of tracks by dominant HMM state (diffusion type)
2. Loading ensemble predictions from pickle files
3. Creating visualizations with proper legends and paper-level quality

Diffusion types (from HMM states):
- 0: Normal Diffusion (ND) - typical random walk behavior
- 1: Directed Motion (DM) - active transport with net displacement
- 2: Confined Diffusion (CD) - motion restricted to a region
- 3: Slow Confined (SD) - slow diffusion in confined space
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from utils import setup_plot_style
setup_plot_style('paper')
import seaborn as sns
from pathlib import Path
import pickle
import sys
from utils.config import data_root
BASE_DATA_PATH = str(data_root())
import os
import traceback
import random
from thesis.utils.visualization import setup_plot_style, FONT_SIZES

# CRITICAL: Add utils to path AFTER standard library imports to avoid shadowing
# The utils/statistics.py file shadows Python's built-in statistics module used by seaborn
current_dir = Path(__file__).parent
utils_path = current_dir.parent / "utils"
hmm_path = current_dir.parent / "hmm"

if str(utils_path) not in sys.path:
    sys.path.insert(0, str(utils_path))
if str(hmm_path) not in sys.path:
    sys.path.insert(0, str(hmm_path))

# Try to import HMM functions
try:
    from hmm_paper_figures_standalone import GetStates, load_hmm_model_json
    HMM_AVAILABLE = True
except ImportError:
    HMM_AVAILABLE = False
    print("Warning: HMM functions not available")

try:
    from color_config import DIFFUSION_TYPE_COLORS, DIFFUSION_TYPE_NAMES
except ImportError:
    # Fallback for when module structure is not available
    DIFFUSION_TYPE_COLORS = {
        0: '#C2B2D6',  # Light purple - Normal Diffusion
        1: '#F4A6A3',  # Light coral - Directed Motion
        2: '#ABD2A9',  # Light green - Confined Diffusion
        3: '#D9E07A'   # Soft yellow - Subdiffusive
    }
    DIFFUSION_TYPE_NAMES = {
        0: 'Normal Diffusion (ND)',
        1: 'Directed Motion (DM)',
        2: 'Confined Diffusion (CD)',
        3: 'Subdiffusive (SD)'
    }

try:
    from data_loader import load_fingerprints_from_folder
except ImportError:
    # Fallback: define dummy function
    def load_fingerprints_from_folder(*args, **kwargs):
        raise ImportError("data_loader module not available")

try:
    from color_config import get_state_color, STATE_COLORS_1_BASED
except ImportError:
    # Fallback for get_state_color
    def get_state_color(state, one_based=False):
        """Get color for HMM state."""
        state_colors = {
            0: '#FF6B6B',  # Red - State 0
            1: '#4ECDC4',  # Teal - State 1
            2: '#45B7D1',  # Blue - State 2
            3: '#FFA07A',  # Light salmon - State 3
            4: '#98D8C8'   # Mint - State 4 (neutral)
        }
        if one_based and state > 0:
            state = state - 1
        return state_colors.get(state, '#808080')

# ============================================================================
# HMM MODEL UTILITIES
# ============================================================================

def load_hmm_model_json(model_path):
    """Load HMM model from JSON file (pomegranate format)."""
    import json
    try:
        from pomegranate import HiddenMarkovModel
        
        with open(model_path, 'r') as f:
            model_dict = json.load(f)
        
        # Reconstruct the model from dictionary
        model = HiddenMarkovModel.from_json(json.dumps(model_dict))
        return model
    except Exception as e:
        print(f"Warning: Could not load HMM model: {e}")
        return None

def predict_track_states(coords, model):
    """Predict HMM states for a single track using step lengths."""
    if model is None or len(coords) < 2:
        return None
    
    try:
        # Calculate step lengths
        dx = np.diff(coords[:, 0])
        dy = np.diff(coords[:, 1])
        step_lengths = np.sqrt(dx**2 + dy**2)
        
        # Reshape for model prediction (each step length as a sequence)
        sequence = [[s] for s in step_lengths]  # Shape: (n_steps, 1)
        
        # Predict states
        states, _ = model.predict(sequence, algorithm='viterbi')
        return states
    except Exception as e:
        print(f"Warning: Could not predict states: {e}")
        return None

def count_state_transitions(states):
    """Count number of state transitions in a sequence."""
    if states is None or len(states) < 2:
        return 0
    
    transitions = 0
    for i in range(1, len(states)):
        if states[i] != states[i-1]:
            transitions += 1
    
    return transitions

def classify_track_diffusion_type(coords, debug=False):
    """
    Classify a single track into diffusion type based on step length statistics.
    
    Diffusion types:
    - 0: Normal Diffusion (ND) - medium step lengths
    - 1: Directed Motion (DM) - consistent long steps
    - 2: Confined Diffusion (CD) - short steps with spatial bounds
    - 3: Subdiffusive (SD) - very short steps
    
    Parameters:
    -----------
    coords : np.ndarray
        Track coordinates, shape (n_points, 2)
    debug : bool
        If True, print debugging information
        
    Returns:
    --------
    int : Diffusion type (0-3)
    """
    if len(coords) < 3:
        return 0  # Default to normal diffusion
    
    # Calculate step lengths
    steps = np.diff(coords, axis=0)
    step_lengths = np.linalg.norm(steps, axis=1)
    
    mean_step = np.mean(step_lengths)
    std_step = np.std(step_lengths)
    cv = std_step / mean_step if mean_step > 0 else 0  # Coefficient of variation
    
    # Calculate spatial extent (confinement)
    spatial_range = np.max(coords, axis=0) - np.min(coords, axis=0)
    max_extent = np.max(spatial_range)
    total_distance = np.sum(step_lengths)
    confinement_ratio = max_extent / total_distance if total_distance > 0 else 0
    
    # Classification logic
    if mean_step < 0.1:  # Very short steps
        diffusion_type = 3  # Subdiffusive
    elif confinement_ratio > 0.3:  # High spatial confinement
        diffusion_type = 2  # Confined diffusion
    elif cv < 0.3 and mean_step > 0.15:  # Consistent long steps
        diffusion_type = 1  # Directed motion
    else:
        diffusion_type = 0  # Normal diffusion
    
    if debug:
        type_names = {0: 'ND', 1: 'DM', 2: 'CD', 3: 'SD'}
        print(f"      DEBUG track classification:")
        print(f"        - n_steps: {len(step_lengths)}")
        print(f"        - mean_step: {mean_step:.4f} µm")
        print(f"        - std_step: {std_step:.4f} µm")
        print(f"        - cv (coeff. var.): {cv:.4f}")
        print(f"        - max_extent: {max_extent:.4f} µm")
        print(f"        - total_distance: {total_distance:.4f} µm")
        print(f"        - confinement_ratio: {confinement_ratio:.4f}")
        print(f"        - result: Type {diffusion_type} ({type_names[diffusion_type]})")
    
    return diffusion_type

# ============================================================================
# DATA LOADING
# ============================================================================

def load_track_data_with_patient_id(analysis_folder):
    """
    Load track fingerprint data and extract patient IDs from source_path.
    
    Parameters:
    -----------
    analysis_folder : str or Path
        Path to receptor folder containing patient subfolders
        
    Returns:
    --------
    pd.DataFrame : Track data with patient_id column extracted from source_path
    """
    analysis_folder = Path(analysis_folder)
    print(f"Loading track data from {analysis_folder}...")
    
    # Load all fingerprints recursively
    df_tracks = load_fingerprints_from_folder(analysis_folder, recursive=True)
    
    if df_tracks is None or len(df_tracks) == 0:
        raise ValueError(f"No track data found in {analysis_folder}")
    
    # Extract patient_id from source_path
    if 'patient_id' not in df_tracks.columns:
        def extract_patient_id(source_path):
            # source_path format: .../Patient 1A/ROIspotsred_1_split
            path_parts = str(source_path).replace('\\', '/').split('/')
            for part in reversed(path_parts):  # Search from right to left
                if 'Patient' in part:
                    return part.strip()
            return 'Unknown'
        
        if 'source_path' in df_tracks.columns:
            df_tracks['patient_id'] = df_tracks['source_path'].apply(extract_patient_id)
        else:
            df_tracks['patient_id'] = 'Unknown'
    
    print(f"✓ Loaded {len(df_tracks)} tracks from {df_tracks['patient_id'].nunique()} patients")
    
    return df_tracks


# ============================================================================
# SIMPLE SAMPLE TRACKS VISUALIZATION (Standalone)
# ============================================================================

def select_diverse_tracks_per_file(df_fingerprints, ensemble_pred, valid_track_ids, 
                                   fp_names=None, n_tracks=5):
    """
    Select diverse tracks from a file based on their fingerprint features and diffusion types.
    
    Selects tracks representing:
    1. Most normal diffusing (state 0)
    2. Most directed motion (state 1)
    3. Most confined diffusion (state 2)
    4. Most subdiffusive (state 3)
    5. Track with most changepoints
    
    Parameters:
    -----------
    df_fingerprints : pd.DataFrame
        Fingerprint data for all tracks (with columns matching FP_NAMES)
    ensemble_pred : np.ndarray
        Ensemble predictions for tracks (array of state sequences or states)
    valid_track_ids : list
        List of track IDs that are valid (>= 3 points)
    fp_names : list, optional
        List of feature names. If None, uses hardcoded list.
    n_tracks : int
        Number of diverse tracks to select (default: 5)
    
    Returns:
    --------
    dict : Mapping of track index to (track_id, diffusion_type, selection_reason)
    """
    if fp_names is None:
        fp_names = [
            'Alpha', 'D', 'extra', 'pval', 'Efficiency', 'logEfficiency', 'FractalDim',
            'Gaussianity', 'Kurtosis', 'MSDratio', 'Trappedness',
            't0', 't1', 't2', 't3', 'lifetime', 'avgSL', 'avgMSD', 'AvgDP', 'corrDP',
            'signDP', 'minSL', 'maxSL', 'BroadnessSL', 'CoV', 'FractionSlow', 'FractionFast',
            'Volume', 'perc_ND', 'perc_DM', 'perc_CD', 'perc_SD', 'num_changepoints',
            'inst_msd_D', 'meanSequence', 'medianSequence', 'maxSequence', 'minSequence',
            'stdSequence', 'simSeq', 'confinement_ratio', 'median_photon_count'
        ]
    
    # Get diffusion type for each track (positional matching)
    track_diffusion = {}
    for position_idx, track_states in enumerate(ensemble_pred):
        if isinstance(track_states, (list, np.ndarray)):
            if len(track_states) > 0:
                dominant_state = int(np.bincount(track_states).argmax())
            else:
                dominant_state = 0
        else:
            dominant_state = int(track_states)
        
        track_diffusion[position_idx] = dominant_state
    
    # Get changepoints - MUST use column name from CSV directly (not index)
    # CSV has extra columns: track_id, track_length, mean_step_length, std_step_length, displacement
    # So we use column names from the dataframe, not index-based lookup
    
    # Select tracks
    selected = {}
    
    # 1. Track with MOST state 0 (Normal Diffusion) based on HMM predictions
    best_state0_idx = None
    best_state0_count = -1
    
    for position_idx, track_states in enumerate(ensemble_pred):
        if isinstance(track_states, (list, np.ndarray)) and len(track_states) > 3:
            track_states_array = np.array(track_states)
            count_0 = np.sum(track_states_array == 0)
            
            # Prioritize tracks with lots of state 0
            if count_0 > best_state0_count:
                best_state0_idx = position_idx
                best_state0_count = count_0
    
    if best_state0_idx is not None and best_state0_idx < len(valid_track_ids):
        selected[best_state0_idx] = (valid_track_ids[best_state0_idx], 0, 
                                   f'Most State 0 (ND): {best_state0_count}/{len(ensemble_pred[best_state0_idx])} frames')
    
    # 2. Track with MOST state 1 (Directed Motion) based on HMM predictions
    best_state1_idx = None
    best_state1_count = -1
    
    for position_idx, track_states in enumerate(ensemble_pred):
        if isinstance(track_states, (list, np.ndarray)) and len(track_states) > 3 and position_idx not in selected:
            track_states_array = np.array(track_states)
            count_1 = np.sum(track_states_array == 1)
            
            # Prioritize tracks with lots of state 1
            if count_1 > best_state1_count:
                best_state1_idx = position_idx
                best_state1_count = count_1
    
    if best_state1_idx is not None and best_state1_idx < len(valid_track_ids):
        selected[best_state1_idx] = (valid_track_ids[best_state1_idx], 1, 
                                   f'Most State 1 (DM): {best_state1_count}/{len(ensemble_pred[best_state1_idx])} frames')
    
    # 3. Most confined diffusion (state 2) - HMM based
    best_state2_idx = None
    best_state2_count = -1
    
    for position_idx, track_states in enumerate(ensemble_pred):
        if isinstance(track_states, (list, np.ndarray)) and len(track_states) > 3 and position_idx not in selected:
            track_states_array = np.array(track_states)
            count_2 = np.sum(track_states_array == 2)
            
            if count_2 > best_state2_count:
                best_state2_idx = position_idx
                best_state2_count = count_2
    
    if best_state2_idx is not None and best_state2_idx < len(valid_track_ids):
        selected[best_state2_idx] = (valid_track_ids[best_state2_idx], 2, 
                                   f'Most State 2 (CD): {best_state2_count}/{len(ensemble_pred[best_state2_idx])} frames')
    
    # 4. Most subdiffusive (state 3) - HMM based
    best_state3_idx = None
    best_state3_count = -1
    
    for position_idx, track_states in enumerate(ensemble_pred):
        if isinstance(track_states, (list, np.ndarray)) and len(track_states) > 3 and position_idx not in selected:
            track_states_array = np.array(track_states)
            count_3 = np.sum(track_states_array == 3)
            
            if count_3 > best_state3_count:
                best_state3_idx = position_idx
                best_state3_count = count_3
    
    if best_state3_idx is not None and best_state3_idx < len(valid_track_ids):
        selected[best_state3_idx] = (valid_track_ids[best_state3_idx], 3, 
                                   f'Most State 3 (SD): {best_state3_count}/{len(ensemble_pred[best_state3_idx])} frames')
    
    # 5. Track with highest purity of state 0 (most purely Normal Diffusion)
    best_pure_state0_idx = None
    best_pure_state0_purity = -1
    
    for position_idx, track_states in enumerate(ensemble_pred):
        if isinstance(track_states, (list, np.ndarray)) and len(track_states) > 5 and position_idx not in selected:
            track_states_array = np.array(track_states)
            count_0 = np.sum(track_states_array == 0)
            purity_0 = count_0 / len(track_states_array)
            
            # Only consider tracks that are >80% state 0
            if purity_0 > 0.8 and purity_0 > best_pure_state0_purity:
                best_pure_state0_idx = position_idx
                best_pure_state0_purity = purity_0
    
    if best_pure_state0_idx is not None and best_pure_state0_idx < len(valid_track_ids):
        count_0 = np.sum(np.array(ensemble_pred[best_pure_state0_idx]) == 0)
        selected[best_pure_state0_idx] = (valid_track_ids[best_pure_state0_idx], 0, 
                                         f'Pure State 0 (ND): {count_0}/{len(ensemble_pred[best_pure_state0_idx])} frames ({best_pure_state0_purity:.1%})')
    
    # 6. Most changepoints - use column name from CSV directly
    if 'num_changepoints' in df_fingerprints.columns and len(df_fingerprints) > 0:
        try:
            # Reset index to ensure positional indexing (0, 1, 2, ...)
            # This is critical because df_fingerprints may have non-consecutive indices
            cp_col = df_fingerprints['num_changepoints'].reset_index(drop=True)
            
            # Convert to int for comparison
            cp_col_int = pd.to_numeric(cp_col, errors='coerce').fillna(0).astype(int)
            
            # Get positional index of max (not dataframe index)
            max_cp_position = cp_col_int.idxmax()
            
            # Make sure this position is valid
            if max_cp_position < len(valid_track_ids) and max_cp_position not in selected:
                max_cp_val = int(cp_col_int[max_cp_position])
                state = track_diffusion.get(max_cp_position, 0)
                selected[max_cp_position] = (valid_track_ids[max_cp_position], state, f'Most Changepoints ({max_cp_val})')
        except Exception as e:
            pass
    
    return selected


def calculate_track_metrics(coords):
    """Calculate metrics to characterize track behavior."""
    if len(coords) < 2:
        return None
    
    # Calculate displacements
    dx = np.diff(coords[:, 0])
    dy = np.diff(coords[:, 1])
    step_lengths = np.sqrt(dx**2 + dy**2)
    
    # Track length (number of points)
    track_length = len(coords)
    
    # Total path length
    path_length = np.sum(step_lengths)
    
    # Net displacement (start to end)
    net_displacement = np.sqrt((coords[-1, 0] - coords[0, 0])**2 + 
                              (coords[-1, 1] - coords[0, 1])**2)
    
    # Confinement ratio (net displacement / path length)
    confinement_ratio = net_displacement / path_length if path_length > 0 else 0
    
    # Radius of gyration (measure of spatial extent)
    center = np.mean(coords, axis=0)
    rog = np.sqrt(np.mean(np.sum((coords - center)**2, axis=1)))
    
    # Mean step length
    mean_step = np.mean(step_lengths) if len(step_lengths) > 0 else 0
    
    return {
        'track_length': track_length,
        'path_length': path_length,
        'net_displacement': net_displacement,
        'confinement_ratio': confinement_ratio,
        'radius_of_gyration': rog,
        'mean_step_length': mean_step,
    }


def count_state_transitions(states):
    """Count number of state transitions in a sequence."""
    if states is None or len(states) < 2:
        return 0
    
    transitions = 0
    for i in range(1, len(states)):
        if states[i] != states[i-1]:
            transitions += 1
    
    return transitions


def find_interesting_spatial_areas(all_csv_files, ensemble_pred_folder, 
                                   nm_to_um_conversion=1000, grid_size=4.0, 
                                   max_files_to_scan=100):
    """
    Find the most interesting spatial areas across multiple files based on:
    - Track density in local regions
    - Diversity of diffusion types (states)
    - Diversity of track behaviors (lengths, directionalities)
    - Dynamic state transitions
    
    Returns list of areas sorted by interest score, each containing track data.
    """
    print(f"\nFinding interesting spatial areas across {min(max_files_to_scan, len(all_csv_files))} files...")
    
    # Handle optional ensemble_pred_folder
    if ensemble_pred_folder is not None:
        ensemble_pred_folder = Path(ensemble_pred_folder)
    
    all_interesting_areas = []
    
    for file_idx, csv_file in enumerate(all_csv_files[:max_files_to_scan]):
        try:
            print(f"  Scanning file {file_idx+1}: {csv_file.name}")
            
            # Load raw data
            df_raw = pd.read_csv(csv_file)
            
            # Get track column
            track_col = None
            if 'Track ID' in df_raw.columns:
                track_col = 'Track ID'
            elif 'particle' in df_raw.columns:
                track_col = 'particle'
            
            if not track_col:
                print(f"    ⚠ No track column found")
                continue
            
            # Get valid tracks
            sorted_df = df_raw.sort_values([track_col, 'Frame'])
            all_track_ids = sorted_df[track_col].unique()
            
            valid_tracks = []
            track_coords = {}
            for tid in all_track_ids:
                track_data = df_raw[df_raw[track_col] == tid]
                if len(track_data) >= 3:
                    # Get coordinates
                    if 'X (nm)' in track_data.columns and 'Y (nm)' in track_data.columns:
                        x = track_data['X (nm)'].values / nm_to_um_conversion
                        y = track_data['Y (nm)'].values / nm_to_um_conversion
                    elif 'x' in track_data.columns and 'y' in track_data.columns:
                        x = track_data['x'].values
                        y = track_data['y'].values
                        if x.max() > 100:
                            x = x / nm_to_um_conversion
                            y = y / nm_to_um_conversion
                    else:
                        continue
                    
                    coords = np.column_stack([x, y])
                    valid_tracks.append(tid)
                    track_coords[tid] = coords
            
            if len(valid_tracks) < 3:
                print(f"    ⚠ Not enough valid tracks ({len(valid_tracks)})")
                continue
            
            print(f"    Found {len(valid_tracks)} valid tracks")
            
            # Extract patient_id from file path
            path_parts = str(csv_file).replace('\\', '/').split('/')
            patient_id = 'Unknown'
            for i, part in enumerate(path_parts):
                if 'Patient' in part:
                    patient_id = part
                    break
            
            # Load ensemble predictions if available
            ensemble_preds = None
            if ensemble_pred_folder is not None:
                ensemble_pred_file = Path(ensemble_pred_folder) / "ensemble_pred.pkl"
                if ensemble_pred_file.exists():
                    import pickle
                    try:
                        with open(ensemble_pred_file, 'rb') as f:
                            ensemble_preds = pickle.load(f)
                        print(f"    Loaded {len(ensemble_preds)} ensemble predictions")
                    except Exception as e:
                        print(f"    ⚠ Could not load ensemble predictions: {e}")
                        ensemble_preds = None
            
            # Prepare track info - use ensemble predictions for diffusion types
            track_info_list = []
            
            # Try to load HMM model for state predictions
            hmm_model = None
            if HMM_AVAILABLE:
                hmm_paths = [
                    Path(__file__).parent.parent / "DeepSPT" / "_Data" / "Simulated_diffusion_tracks" / "hmm_cell_lines_split_step_lengths_n3.json",
                    Path(__file__).parent.parent / "DeepSPT" / "_Data" / "hmm_cell_lines_split_step_lengths_n3.json",
                ]
                for hmm_path in hmm_paths:
                    if hmm_path.exists():
                        try:
                            hmm_model = load_hmm_model_json(str(hmm_path))
                            print(f"    ✓ Loaded HMM model from {hmm_path}")
                            break
                        except Exception as e:
                            print(f"    ⚠ Could not load HMM model: {e}")
                            hmm_model = None
            
            for pred_idx, track_id in enumerate(valid_tracks):
                coords = track_coords[track_id]
                
                # Calculate step lengths to predict HMM states
                steps = np.diff(coords, axis=0)
                step_lengths = np.linalg.norm(steps, axis=1)
                
            
                states, _ = GetStates(step_lengths, hmm_model)
                states = np.array(states, dtype=int)
            
                
                metrics = calculate_track_metrics(coords)
                if metrics is None:
                    continue
                
                n_transitions = count_state_transitions(states)
                n_unique_states = len(set(states))
                
                # Get diffusion type from ensemble predictions or calculate on-the-fly
                if ensemble_preds is not None and pred_idx < len(ensemble_preds):
                    # Use the first prediction value as the diffusion type for this track
                    pred_array = ensemble_preds[pred_idx]
                    if len(pred_array) > 0:
                        diffusion_type = int(pred_array[0])  # Use first position's prediction
                    else:
                        diffusion_type = 0
                else:
                    # Fallback to on-the-fly calculation
                    diffusion_type = classify_track_diffusion_type(coords)
                    pred_array = None
                
                track_info_list.append({
                    'track_id': track_id,
                    'coords': coords,
                    'states': states,
                    'diffusion_type': diffusion_type,
                    'diffusion_type_array': pred_array,  # Store full step-level predictions for visualization
                    'metrics': metrics,
                    'n_transitions': n_transitions,
                    'n_unique_states': n_unique_states,
                    'patient_id': patient_id,
                    'source_file': str(csv_file)
                })
            
            if len(track_info_list) < 3:
                print(f"    ⚠ Not enough tracks with predictions")
                continue
            
            # Divide space into grid and find interesting cells
            all_coords = np.vstack([info['coords'] for info in track_info_list])
            x_min, x_max = all_coords[:, 0].min(), all_coords[:, 0].max()
            y_min, y_max = all_coords[:, 1].min(), all_coords[:, 1].max()
            
            x_bins = np.arange(x_min, x_max + grid_size, grid_size)
            y_bins = np.arange(y_min, y_max + grid_size, grid_size)
            
            # Score each grid cell
            for i in range(len(x_bins) - 1):
                for j in range(len(y_bins) - 1):
                    cell_x_min, cell_x_max = x_bins[i], x_bins[i+1]
                    cell_y_min, cell_y_max = y_bins[j], y_bins[j+1]
                    
                    # Find tracks in this cell
                    tracks_in_cell = []
                    for info in track_info_list:
                        coords = info['coords']
                        in_cell = ((coords[:, 0] >= cell_x_min) & (coords[:, 0] <= cell_x_max) &
                                  (coords[:, 1] >= cell_y_min) & (coords[:, 1] <= cell_y_max))
                        if np.any(in_cell):
                            tracks_in_cell.append(info)
                    
                    # Want 5-10 tracks per area for clean visualization
                    if len(tracks_in_cell) < 5 or len(tracks_in_cell) > 12:
                        continue
                    
                    # Calculate score
                    n_tracks = len(tracks_in_cell)
                    
                    # State diversity
                    all_states = []
                    state_counts = {0: 0, 1: 0, 2: 0, 3: 0}
                    for info in tracks_in_cell:
                        for state in info['states']:
                            all_states.append(int(state))
                            if int(state) in state_counts:
                                state_counts[int(state)] += 1
                    
                    n_unique_states = len(set(all_states))
                    # Prefer areas with mixed states (not all same type)
                    state_distribution_score = len([c for c in state_counts.values() if c > 0])
                    
                    # Length diversity
                    lengths = [info['metrics']['track_length'] for info in tracks_in_cell]
                    length_diversity = np.std(lengths) if len(lengths) > 1 else 0
                    
                    # Transition diversity
                    avg_transitions = np.mean([info['n_transitions'] for info in tracks_in_cell])
                    
                    # Composite score (prefer diverse states and behaviors)
                    score = (state_distribution_score * 5.0 +    # Most important: mixed states
                            n_unique_states * 2.0 +              # Unique states
                            length_diversity * 0.3 +             # Length variety
                            avg_transitions * 0.5)               # Dynamic behavior
                    
                    area_info = {
                        'tracks': tracks_in_cell,
                        'bounds': (cell_x_min, cell_x_max, cell_y_min, cell_y_max),
                        'score': score,
                        'n_tracks': n_tracks,
                        'state_distribution': state_distribution_score,
                        'unique_states': n_unique_states,
                        'file': csv_file.name
                    }
                    
                    all_interesting_areas.append(area_info)
        
        except Exception as e:
            print(f"    ⚠ Error processing file: {e}")
            continue
    
    # Sort by score
    all_interesting_areas.sort(key=lambda x: x['score'], reverse=True)
    
    print(f"\n✓ Found {len(all_interesting_areas)} interesting areas")

    return all_interesting_areas


def visualize_most_interesting_area(data_folder, output_dir, ensemble_pred_folder=None,
                                   hmm_model_path=None, nm_to_um_conversion=1000):
    """
    Visualize the most interesting spatial area with 3 different coloring schemes.
    
    Creates 3 square figures showing the most diverse and dynamic spatial region:
    1. Uniform color (no specific coloring)
    2. Colored by HMM state predictions (if model provided)
    3. Colored by diffusion type from ensemble predictions
    
    Parameters:
    -----------
    data_folder : str or Path
        Path to raw data folder containing patient subfolders with track CSV files
    output_dir : str or Path
        Output directory for plots
    ensemble_pred_folder : str or Path, optional
        Path to analysis folder with ensemble_pred.pkl files for diffusion type assignment
    hmm_model_path : str or Path, optional
        Path to HMM model JSON file for state prediction
    nm_to_um_conversion : float
        Conversion factor from nanometer to micrometer (default: 1000)
    """
    data_folder = Path(data_folder)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    print(f"\n" + "="*80)
    print("VISUALIZATION OF MOST INTERESTING SPATIAL AREA (3 PLOTS)")
    print("="*80)
    
    # Find all track files
    track_files = list(data_folder.glob("**/Patient*/**/*_split.csv"))
    if not track_files:
        track_files = list(data_folder.glob("**/*_split.csv"))
    
    if not track_files:
        print(f"✗ No track files found in {data_folder}")
        return
    
    print(f"Found {len(track_files)} total track files")
    
    # Filter out feature files
    track_files = [f for f in track_files if 'features' not in f.name.lower()]
    
    # Note: ensemble_pred_folder is optional; we'll predict HMM and diffusion types from step lengths
    ensemble_pred_folder = Path(ensemble_pred_folder) if ensemble_pred_folder else None
    
    # Load HMM model if provided
    hmm_model = None
    if hmm_model_path:
        try:
            hmm_model = load_hmm_model_json(hmm_model_path)
            if hmm_model is not None:
                print(f"✓ Loaded HMM model from {Path(hmm_model_path).name}")
        except Exception as e:
            print(f"⚠ Could not load HMM model: {e}")
    
    # Find interesting areas
    interesting_areas = find_interesting_spatial_areas(
        track_files, 
        ensemble_pred_folder,
        nm_to_um_conversion=nm_to_um_conversion,
        grid_size=1.5,
        max_files_to_scan=100
    )
    
    if not interesting_areas:
        print("✗ No interesting areas found")
        return
    
    # Get the top area
    best_area = interesting_areas[0]
    print(f"\n✓ Found best area with score {best_area['score']:.2f}")
    print(f"  File: {best_area['file']}")
    print(f"  Tracks in area: {best_area['n_tracks']}")
    print(f"  State distribution: {best_area['state_distribution']} different states")
    print(f"  Unique states across tracks: {best_area['unique_states']}")
    
    # Get tracks from this area
    tracks_to_plot = best_area['tracks']
    print(f"\n  Plotting {len(tracks_to_plot)} tracks from best area...")
    
    # Predict HMM states if model available
    if hmm_model is not None:
        for track_info in tracks_to_plot:
            if 'hmm_states' not in track_info:
                coords = track_info['coords']
                states = predict_track_states(coords, hmm_model)
                track_info['hmm_states'] = states if states is not None else []
    
    # Calculate square figure extent
    all_x_vals = []
    all_y_vals = []
    
    for track_info in tracks_to_plot:
        coords = track_info['coords']
        all_x_vals.extend(coords[:, 0])
        all_y_vals.extend(coords[:, 1])
    
    # Calculate bounds
    x_min, x_max = min(all_x_vals), max(all_x_vals)
    y_min, y_max = min(all_y_vals), max(all_y_vals)
    
    x_range = x_max - x_min if x_max > x_min else 1
    y_range = y_max - y_min if y_max > y_min else 1
    
    # Make square by using the larger range for both axes
    max_range = max(x_range, y_range)
    x_center = (x_min + x_max) / 2
    y_center = (y_min + y_max) / 2
    
    # Calculate half-width to make square with 10% padding
    half_width = max_range / 2.0 * 1.1
    
    print(f"  Spatial extent: X=[{x_min:.2f}, {x_max:.2f}], Y=[{y_min:.2f}, {y_max:.2f}] µm")
    print(f"  Square extent: X=[{x_center - half_width:.2f}, {x_center + half_width:.2f}], Y=[{y_center - half_width:.2f}, {y_center + half_width:.2f}] µm")
    print(f"  Square size: {2*half_width:.2f} x {2*half_width:.2f} µm")
    
    # ========================================================================
    # PLOT 1: UNIFORM COLOR (No specific coloring)
    # ========================================================================
    print("\n  Creating uniform color plot...")
    fig, ax = plt.subplots(figsize=(12, 12))
    uniform_color = get_state_color(4, one_based=True)  # Mint green
    
    for track_info in tracks_to_plot:
        coords = track_info['coords']
        ax.plot(coords[:, 0], coords[:, 1], color=uniform_color, alpha=0.85, linewidth=2.5, solid_capstyle='round')
    
    ax.set_xlim(x_center - half_width, x_center + half_width)
    ax.set_ylim(y_center - half_width, y_center + half_width)
    ax.set_aspect('equal', adjustable='box')
    ax.set_xticks([])
    ax.set_yticks([])
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.spines['left'].set_visible(False)
    ax.spines['bottom'].set_visible(False)
    ax.set_facecolor('white')
    fig.patch.set_facecolor('white')
    
    plt.tight_layout(pad=0)
    output_file_1 = output_dir / 'interesting_area_uniform_color.svg'
    plt.savefig(output_file_1, format='svg', dpi=300, bbox_inches='tight', pad_inches=0)
    plt.close()
    print(f"  ✓ Saved: {output_file_1.name}")
    
    # ========================================================================
    # PLOT 2: COLORED BY HMM STATE (if model available)
    # ========================================================================
    if hmm_model is not None and any('hmm_states' in t and len(t.get('hmm_states', [])) > 0 for t in tracks_to_plot):
        print("\n  Creating HMM state-colored plot...")
        fig, ax = plt.subplots(figsize=(12, 12))
        
        # HMM state colors
        hmm_colors = {
            0: get_state_color(1, one_based=True),
            1: get_state_color(2, one_based=True),
            2: get_state_color(3, one_based=True),
        }
        
        for track_info in tracks_to_plot:
            coords = track_info['coords']
            hmm_states = track_info.get('hmm_states', [])
            
            if len(hmm_states) == 0:
                # Fallback to uniform if no states
                ax.plot(coords[:, 0], coords[:, 1], color='#808080', alpha=0.85, linewidth=2.5, solid_capstyle='round')
            else:
                # Plot segments colored by HMM state
                for i in range(len(coords) - 1):
                    state = int(hmm_states[i]) if i < len(hmm_states) else 0
                    color = hmm_colors.get(state, '#808080')
                    ax.plot(coords[i:i+2, 0], coords[i:i+2, 1], 
                           color=color, alpha=0.85, linewidth=2.5, solid_capstyle='round')
        
        ax.set_xlim(x_center - half_width, x_center + half_width)
        ax.set_ylim(y_center - half_width, y_center + half_width)
        ax.set_aspect('equal', adjustable='box')
        ax.set_xticks([])
        ax.set_yticks([])
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        ax.spines['left'].set_visible(False)
        ax.spines['bottom'].set_visible(False)
        ax.set_facecolor('white')
        fig.patch.set_facecolor('white')
        
        # Add legend for HMM states
        legend_elements = []
        for state in sorted(hmm_colors.keys()):
            color = hmm_colors[state]
            legend_elements.append(plt.Line2D([0], [0], color=color, linewidth=4, label=f'State {state + 1}'))
        
        ax.legend(handles=legend_elements, loc='lower right', fontsize=FONT_SIZES['label'],
                 title='HMM State', title_fontsize=FONT_SIZES['tick'], frameon=True, framealpha=0.95)
        
        plt.tight_layout(pad=0)
        output_file_2 = output_dir / 'interesting_area_hmm_state_colored.svg'
        plt.savefig(output_file_2, format='svg', dpi=300, bbox_inches='tight', pad_inches=0)
        plt.close()
        print(f"  ✓ Saved: {output_file_2.name}")
    else:
        print("\n  ⚠ Skipping HMM state plot (no model or states available)")
    
    # ========================================================================
    # PLOT 3: COLORED BY DIFFUSION TYPE (from step length classification)
    # ========================================================================
    print("\n  Creating diffusion type-colored plot...")
    fig, ax = plt.subplots(figsize=(12, 12))
    
    # Diffusion type colors
    diffusion_colors = {
        0: DIFFUSION_TYPE_COLORS.get(0, '#C2B2D6'),
        1: DIFFUSION_TYPE_COLORS.get(1, '#F4A6A3'),
        2: DIFFUSION_TYPE_COLORS.get(2, '#ABD2A9'),
        3: DIFFUSION_TYPE_COLORS.get(3, '#D9E07A'),
    }
    
    # Plot each track with diffusion type coloring (solid line for each track)
    for track_info in tracks_to_plot:
        coords = track_info['coords']
        diffusion_type = track_info.get('diffusion_type', 0)
        color = diffusion_colors.get(diffusion_type, '#999999')
        
        # Plot full track in single diffusion type color
        ax.plot(coords[:, 0], coords[:, 1], 
               color=color, alpha=0.85, linewidth=2.5, solid_capstyle='round')
    
    # Set axis properties
    ax.set_xlim(x_center - half_width, x_center + half_width)
    ax.set_ylim(y_center - half_width, y_center + half_width)
    ax.set_aspect('equal', adjustable='box')
    
    # Clean up appearance (no axes, labels, ticks)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.spines['left'].set_visible(False)
    ax.spines['bottom'].set_visible(False)
    ax.set_facecolor('white')
    fig.patch.set_facecolor('white')
    
    # Add legend
    legend_elements = []
    for diff_type in sorted(diffusion_colors.keys()):
        color = diffusion_colors[diff_type]
        name = DIFFUSION_TYPE_NAMES.get(diff_type, f'Type {diff_type}')
        legend_elements.append(plt.Line2D([0], [0], color=color, linewidth=4, label=name))
    
    ax.legend(handles=legend_elements, loc='lower right', fontsize=FONT_SIZES['label'],
             title='Diffusion Type', title_fontsize=FONT_SIZES['tick'], frameon=True, 
             framealpha=0.95, shadow=False)
    
    plt.tight_layout(pad=0)
    
    # Save
    output_file_3 = output_dir / 'interesting_area_diffusion_type_colored.svg'
    plt.savefig(output_file_3, format='svg', dpi=300, bbox_inches='tight', pad_inches=0)
    plt.close()
    
    print(f"  ✓ Saved: {output_file_3.name}")
    print("="*80)


def visualize_sample_tracks_by_diffusion(data_folder, output_dir, n_samples=50, 
                                        nm_to_um_conversion=1000, ensemble_pred_folder=None):
    """
    Standalone function: Load random sample track files and visualize individual tracks colored by diffusion type.
    
    Searches across all patients in the data folder, loads random track files, and displays
    each individual track colored by its dominant HMM diffusion state.
    Converts coordinates from nanometer to micrometer.
    
    For each sampled file, selects up to 5 DIVERSE tracks based on:
    1. Most normal diffusing
    2. Most directed motion
    3. Most confined diffusion
    4. Most subdiffusive
    5. Track with most changepoints
    
    Parameters:
    -----------
    data_folder : str or Path
        Path to raw data folder containing patient subfolders with track CSV files
        Format: BASE_DATA_PATH (will search for all Patient */FLT subdirs)
    output_dir : str or Path
        Output directory for plots
    n_samples : int
        Number of random track files to sample across all patients (default: 10)
    nm_to_um_conversion : float
        Conversion factor from nanometer to micrometer (default: 1000)
    ensemble_pred_folder : str or Path, optional
        Path to analysis folder with ensemble_pred.pkl files for diffusion type assignment
        If not provided, will use random types
    
    Returns:
    --------
    pd.DataFrame : Combined data from sampled tracks
    
    Example:
    --------
    >>> visualize_sample_tracks_by_diffusion(
    ...     data_folder='BASE_DATA_PATH',
    ...     output_dir='C:/output',
    ...     ensemble_pred_folder='C:/Leukemia_split',
    ...     n_samples=10
    ... )
    """
    data_folder = Path(data_folder)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    print(f"\n" + "="*80)
    print("SAMPLE TRACKS VISUALIZATION BY DIFFUSION TYPE (Individual Tracks)")
    print("="*80)
    print(f"Loading from: {data_folder}")
    print(f"NOTE: Selecting DIVERSE tracks per file (ND, DM, CD, SD, most changepoints)")
    
    # Find all raw track CSV files recursively across all patients
    # Pattern: */Patient */FLT/*_split.csv
    track_files = list(data_folder.glob("**/Patient*/**/*_split.csv"))
    
    if not track_files:
        # Try alternative pattern without Patient restriction
        track_files = list(data_folder.glob("**/*_split.csv"))
    
    if not track_files:
        print(f"✗ Error: No track files (*_split.csv) found in {data_folder}")
        print(f"  Checked: {data_folder}")
        print(f"  Tried patterns: **/Patient*/**/*_split.csv and **/*_split.csv")
        return None
    
    print(f"Found {len(track_files)} total track files across all patients")
    
    # Randomly sample n_samples files
    sampled_files = random.sample(track_files, min(n_samples, len(track_files)))
    print(f"Randomly selected {len(sampled_files)} files for visualization")
    
    # Group by patient from path
    from collections import defaultdict
    patient_tracks = defaultdict(list)
    
    all_tracks_data = []
    
    # Load sampled files
    for track_file in sampled_files:
        try:
            # Extract patient ID from path: .../Patient 1A/...
            parts = str(track_file).replace('\\', '/').split('/')
            patient_id = 'Unknown'
            for part in reversed(parts):
                if 'Patient' in part:
                    patient_id = part
                    break
            
            # Load CSV
            df = pd.read_csv(track_file)
            
            # Convert coordinates from nm to µm
            if 'X (nm)' in df.columns and 'Y (nm)' in df.columns:
                df['x_um'] = df['X (nm)'] / nm_to_um_conversion
                df['y_um'] = df['Y (nm)'] / nm_to_um_conversion
            elif 'x' in df.columns and 'y' in df.columns:
                # Check if already in µm or nm
                if df['x'].max() > 100:  # Likely in nm
                    df['x_um'] = df['x'] / nm_to_um_conversion
                    df['y_um'] = df['y'] / nm_to_um_conversion
                else:
                    df['x_um'] = df['x']
                    df['y_um'] = df['y']
            else:
                print(f"  ⚠ Skipping {track_file.name}: No coordinate columns found")
                continue
            
            # Store track info
            if 'Track ID' in df.columns:
                n_tracks = df['Track ID'].nunique()
            elif 'particle' in df.columns:
                n_tracks = df['particle'].nunique()
            else:
                n_tracks = len(df)
            
            patient_tracks[patient_id].append({
                'file': track_file.name,
                'data': df,
                'n_tracks': n_tracks
            })
            
            all_tracks_data.append(df)
            
            print(f"  ✓ Loaded {track_file.name} ({n_tracks} tracks) from {patient_id}")
            
        except Exception as e:
            print(f"  ✗ Error loading {track_file.name}: {e}")
            continue
    
    if not all_tracks_data:
        print("✗ Error: No tracks could be loaded")
        return None
    
    # Combine all data
    combined_data = pd.concat(all_tracks_data, ignore_index=True)
    print(f"\n✓ Combined {len(combined_data)} data points from {len(sampled_files)} files")
    print(f"  Patients: {list(patient_tracks.keys())}")
    
    # ========== CREATE VISUALIZATION WITH DIVERSE TRACK SELECTION ==========
    
    # First pass: calculate global scale for all tracks (normalized to center)
    print("Calculating global scale from normalized tracks...")
    all_x_min, all_x_max = float('inf'), float('-inf')
    all_y_min, all_y_max = float('inf'), float('-inf')
    
    for file_idx, track_file in enumerate(sampled_files):
        try:
            df_track = pd.read_csv(track_file)
            
            # Get coordinates in µm
            if 'X (nm)' in df_track.columns and 'Y (nm)' in df_track.columns:
                x_vals = df_track['X (nm)'] / nm_to_um_conversion
                y_vals = df_track['Y (nm)'] / nm_to_um_conversion
            elif 'x' in df_track.columns and 'y' in df_track.columns:
                if df_track['x'].max() > 100:
                    x_vals = df_track['x'] / nm_to_um_conversion
                    y_vals = df_track['y'] / nm_to_um_conversion
                else:
                    x_vals = df_track['x']
                    y_vals = df_track['y']
            else:
                continue
            
            # Normalize to center (0, 0) - this is what will be plotted
            x_center = np.mean(x_vals)
            y_center = np.mean(y_vals)
            x_normalized = x_vals - x_center
            y_normalized = y_vals - y_center
            
            # Update global bounds based on normalized coordinates
            all_x_min = min(all_x_min, x_normalized.min())
            all_x_max = max(all_x_max, x_normalized.max())
            all_y_min = min(all_y_min, y_normalized.min())
            all_y_max = max(all_y_max, y_normalized.max())
        except:
            continue
    
    # Calculate symmetric scale around zero
    # Take the maximum absolute value from min and max to make a symmetric range
    x_range = all_x_max - all_x_min if all_x_max > all_x_min else 1
    y_range = all_y_max - all_y_min if all_y_max > all_y_min else 1
    
    # Divide range by 2 to get half-width from center
    x_half_width = x_range / 2.0
    y_half_width = y_range / 2.0
    
    # Add 10% padding to the half-widths
    x_half_width *= 1.1
    y_half_width *= 1.1
    
    # Create symmetric limits around zero
    global_x_lim = (-x_half_width, x_half_width)
    global_y_lim = (-y_half_width, y_half_width)
    
    print(f"Global scale (normalized): X=[{global_x_lim[0]:.3f}, {global_x_lim[1]:.3f}] µm, Y=[{global_y_lim[0]:.3f}, {global_y_lim[1]:.3f}] µm")
    
    # Create figure with multiple subplots per file (up to 5 tracks per file)
    # Each file may contribute 1-5 tracks depending on diversity
    max_plots = len(sampled_files) * 5  # Worst case: 5 tracks per file
    n_cols = 5
    n_rows = (max_plots + n_cols - 1) // n_cols
    
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(20, 4*n_rows))
    
    # Ensure axes is always a flat array
    if n_rows == 1 and n_cols == 1:
        axes = np.array([axes])  # Single subplot
    elif n_rows == 1 or n_cols == 1:
        axes = axes.flatten() if hasattr(axes, 'flatten') else np.array(axes)
    else:
        axes = axes.flatten()
    
    # Color palette for diffusion types
    diffusion_colors = {
        0: DIFFUSION_TYPE_COLORS.get(0, '#C2B2D6'),    # ND - purple
        1: DIFFUSION_TYPE_COLORS.get(1, '#F4A6A3'),    # DM - coral
        2: DIFFUSION_TYPE_COLORS.get(2, '#ABD2A9'),    # CD - green
        3: DIFFUSION_TYPE_COLORS.get(3, '#D9E07A'),    # SD - yellow
    }
    
    # Load ensemble predictions AND fingerprints for the sampled files
    file_data_cache = {}  # Cache: file_idx -> {pred, fingerprints, valid_tracks}
    
    if ensemble_pred_folder:
        ensemble_pred_folder = Path(ensemble_pred_folder)
        print(f"Loading ensemble predictions and fingerprints for sampled files...")
        
        for file_idx, track_file in enumerate(sampled_files):
            base_name = track_file.stem
            path_parts = str(track_file).replace('\\', '/').split('/')
            
            patient_id = 'Unknown'
            receptor = 'Unknown'
            
            # Extract receptor and patient from RAW FILE PATH
            # Pattern: .../data_folder/Patient X/receptor/ROIspotsred_N_split.csv
            for i, part in enumerate(path_parts):
                if 'Patient' in part:
                    patient_id = part
                    # Receptor is one level UP from the CSV file, one level DOWN from patient
                    if i + 1 < len(path_parts):
                        receptor = path_parts[i + 1]
                    break
            
            print(f"\n  File: {track_file.name}")
            print(f"    Raw path: {track_file}")
            print(f"    Patient: {patient_id}, Receptor: {receptor}")
            
            # CRITICAL: Construct prediction path using CORRECT STRUCTURE
            # Actual structure in results folder: 
            #   output_folder / receptor / patient_id / base_name / ensemble_pred.pkl
            # Example: C:\Results\Leukemia_split\FLT\Patient 1A\ROIspotsred_7_split\ensemble_pred.pkl
            pred_folder = ensemble_pred_folder / receptor / patient_id / base_name
            pred_file = pred_folder / 'ensemble_pred.pkl'
            
            print(f"    Prediction folder: {pred_folder}")
            print(f"    Prediction file: {pred_file}")
            print(f"    Exists: {pred_file.exists()}")
            
            # Fingerprints are CSV files in the same folder as predictions
            fp_file = pred_folder / f"{base_name}_all_tracks_features.csv"
            
            print(f"    Fingerprint file: {fp_file}")
            print(f"    Exists: {fp_file.exists()}")
            
            try:
                # Load predictions
                if pred_file.exists():
                    with open(pred_file, 'rb') as f:
                        ensemble_pred = pickle.load(f)
                else:
                    print(f"  ⚠ Predictions not found for {base_name}")
                    continue
                
                # Load fingerprints
                df_fingerprints = None
                if fp_file.exists():
                    try:
                        df_fingerprints = pd.read_csv(fp_file)
                        # CRITICAL: Reset index to ensure positional indexing (0, 1, 2, ...)
                        df_fingerprints = df_fingerprints.reset_index(drop=True)
                        print(f"  ✓ Loaded fingerprints from {fp_file.name}")
                    except Exception as e:
                        print(f"  ⚠ Could not load fingerprints from {fp_file}: {e}")
                
                # Load raw tracking data to get valid track IDs
                df_file = pd.read_csv(track_file)
                if 'Track ID' in df_file.columns:
                    track_col = 'Track ID'
                elif 'particle' in df_file.columns:
                    track_col = 'particle'
                else:
                    track_col = None
                
                # Get valid tracks - SAME FILTERING AS process_csv_files.py
                # CRITICAL: Must maintain exact same order as process_csv_files.py
                # 1. Sort by Track ID and Frame FIRST (to ensure deterministic order)
                # 2. Then extract unique track IDs in order
                # 3. Filter tracks with >= 3 points
                
                if track_col:
                    # Sort by Track ID to match process_csv_files.py behavior
                    df_sorted = df_file.sort_values(by=[track_col, 'Frame']).reset_index(drop=True)
                    
                    # Get unique track IDs in sorted order
                    unique_tracks_sorted = df_sorted[track_col].unique()
                    valid_tracks_ordered = []
                    track_lengths = {}
                    
                    # Filter valid tracks (minimum 3 points)
                    for track_id in unique_tracks_sorted:
                        track_len = len(df_sorted[df_sorted[track_col] == track_id])
                        track_lengths[track_id] = track_len
                        if track_len >= 3:
                            valid_tracks_ordered.append(track_id)
                else:
                    valid_tracks_ordered = [0]
                    track_lengths = {0: len(df_file)}
                
                # The predictions are already filtered in the pickle file
                # Just use the predictions as-is, and filter the track list to match
                n_pred = len(ensemble_pred) if isinstance(ensemble_pred, (list, np.ndarray)) else 1
                
                # If we have more tracks than predictions, trim the track list
                if len(valid_tracks_ordered) > n_pred:
                    print(f"  🔍 Tracks: {len(valid_tracks_ordered)} valid → trimming to {n_pred} (to match predictions)")
                    valid_tracks_ordered = valid_tracks_ordered[:n_pred]
                elif len(valid_tracks_ordered) < n_pred:
                    print(f"  ⚠️  Warning: {len(valid_tracks_ordered)} tracks but {n_pred} predictions")
                
                # VALIDATION: Check if predictions match tracks
                n_pred = len(ensemble_pred) if isinstance(ensemble_pred, (list, np.ndarray)) else 1
                n_valid_tracks = len(valid_tracks_ordered)
                
                print(f"  📊 {base_name}:")
                print(f"     Total predictions: {n_pred}, Valid tracks (≥3 pts): {n_valid_tracks}")
                
                if n_pred != n_valid_tracks:
                    print(f"     ✗ CRITICAL: Count mismatch ({n_pred} predictions vs {n_valid_tracks} tracks)")
                    print(f"     Skipping this file - cannot reliably match predictions to tracks")
                    continue  # Skip this file entirely
                
                # CRITICAL: Validate step count alignment
                print(f"     ⚠️  VALIDATING STEP COUNT ALIGNMENT...")
                step_mismatches = []
                
                for pos_idx, track_id in enumerate(valid_tracks_ordered):
                    if pos_idx >= len(ensemble_pred):
                        break
                    
                    pred = ensemble_pred[pos_idx]
                    pred_steps = len(pred) if isinstance(pred, (list, np.ndarray)) else 1
                    actual_steps = track_lengths.get(track_id, 0)
                    
                    if pred_steps != actual_steps:
                        step_mismatches.append((pos_idx, track_id, pred_steps, actual_steps))
                
                mismatch_pct = len(step_mismatches) / n_valid_tracks * 100 if n_valid_tracks > 0 else 0
                
                if mismatch_pct > 10:  # Allow 10% tolerance for rounding/edge cases
                    print(f"     ✗ CRITICAL: {mismatch_pct:.1f}% step count mismatches detected!")
                    print(f"     First 5 mismatches:")
                    for pos, track_id, pred_steps, actual_steps in step_mismatches[:5]:
                        print(f"        Position {pos}, Track {track_id}: Pred={pred_steps}, Actual={actual_steps}")
                    print(f"     ERROR: Predictions don't reliably match tracks!")
                    print(f"     This indicates predictions were created with different filtering/ordering.")
                    print(f"     SKIPPING: Cannot visualize without fixing prediction metadata.")
                    continue  # Skip this file - cannot trust the mapping!
                
                elif len(step_mismatches) > 0:
                    print(f"     ⚠️  WARNING: {mismatch_pct:.1f}% step count mismatches (within tolerance)")
                    print(f"     Using predictions with caution - results may be unreliable")
                else:
                    print(f"     ✓ Step count alignment VERIFIED - predictions match tracks reliably")
                
                # Cache data
                file_data_cache[file_idx] = {
                    'pred': ensemble_pred,
                    'fingerprints': df_fingerprints,
                    'valid_tracks': valid_tracks_ordered,
                    'patient_id': patient_id,
                    'receptor': receptor,
                    'base_name': base_name,
                    'track_col': track_col,
                    'raw_data': df_file,
                    'track_lengths': track_lengths
                }
                
            except Exception as e:
                print(f"  ✗ Error processing {base_name}: {e}")
                import traceback
                traceback.print_exc()
    
    # Now plot: for each sampled file, select and plot diverse tracks
    plot_idx = 0
    
    for file_idx, track_file in enumerate(sampled_files):
        if file_idx not in file_data_cache:
            print(f"  Skipping {track_file.stem} - no data cached")
            continue
        
        cache = file_data_cache[file_idx]
        ensemble_pred = cache['pred']
        df_fingerprints = cache['fingerprints']
        valid_tracks = cache['valid_tracks']
        patient_id = cache['patient_id']
        base_name = cache['base_name']
        track_col = cache['track_col']
        df_raw = cache['raw_data']
        
        # Safety check: if ensemble_pred is None, skip this file
        if ensemble_pred is None:
            print(f"  Skipping {base_name} - predictions were rejected during validation")
            continue
        
        # Select diverse tracks
        selected_tracks = {}
        if df_fingerprints is not None and len(df_fingerprints) > 0:
            try:
                selected_tracks = select_diverse_tracks_per_file(
                    df_fingerprints, ensemble_pred, valid_tracks, n_tracks=5
                )
            except Exception as e:
                print(f"  ⚠ Could not select diverse tracks for {base_name}: {e}")
                # Fall back: just select first track of each type
                selected_tracks = {}
        
        # If no diverse selection, fall back to plotting first valid track
        if not selected_tracks and valid_tracks:
            selected_tracks = {0: (valid_tracks[0], 0, 'First valid track')}
        
        # Plot selected tracks
        for track_pos, (track_id, diff_type, reason) in sorted(selected_tracks.items()):
            if plot_idx >= len(axes):
                break
            
            ax = axes[plot_idx]
            
            try:
                # VALIDATION: Verify track_pos is valid
                if track_pos >= len(valid_tracks):
                    ax.text(0.5, 0.5, f'Invalid track index: {track_pos}/{len(valid_tracks)}', 
                           ha='center', va='center', transform=ax.transAxes)
                    ax.set_title(f"{patient_id} - ERROR", fontsize=FONT_SIZES['tick'])
                    plot_idx += 1
                    continue
                
                # Get diffusion type from ensemble predictions if needed
                if isinstance(ensemble_pred, np.ndarray) and track_pos < len(ensemble_pred):
                    track_states = ensemble_pred[track_pos]
                    if isinstance(track_states, (list, np.ndarray)) and len(track_states) > 0:
                        diff_type = int(np.bincount(track_states).argmax())
                    else:
                        diff_type = int(track_states)
                elif isinstance(ensemble_pred, list) and track_pos < len(ensemble_pred):
                    track_states = ensemble_pred[track_pos]
                    if isinstance(track_states, (list, np.ndarray)) and len(track_states) > 0:
                        diff_type = int(np.bincount(track_states).argmax())
                    else:
                        diff_type = int(track_states)
                
                # Extract track data
                if track_col:
                    track_data = df_raw[df_raw[track_col] == track_id]
                else:
                    track_data = df_raw
                
                # VALIDATION: Check track length matches prediction
                actual_steps = len(track_data)
                if isinstance(ensemble_pred, (list, np.ndarray)) and track_pos < len(ensemble_pred):
                    pred = ensemble_pred[track_pos]
                    if isinstance(pred, (list, np.ndarray)):
                        pred_steps = len(pred)
                    else:
                        pred_steps = 1
                    
                    if pred_steps != actual_steps:
                        print(f"    ⚠️  {reason}: Pred has {pred_steps} steps, track has {actual_steps}")
                
                # Ensure coordinates are in µm
                if 'X (nm)' in track_data.columns and 'Y (nm)' in track_data.columns:
                    x = track_data['X (nm)'] / nm_to_um_conversion
                    y = track_data['Y (nm)'] / nm_to_um_conversion
                elif 'x' in track_data.columns and 'y' in track_data.columns:
                    if track_data['x'].max() > 100:
                        x = track_data['x'] / nm_to_um_conversion
                        y = track_data['y'] / nm_to_um_conversion
                    else:
                        x = track_data['x']
                        y = track_data['y']
                else:
                    ax.text(0.5, 0.5, 'No coordinates', ha='center', va='center', transform=ax.transAxes)
                    plot_idx += 1
                    continue

                
                # Normalize track to center at (0, 0)
                x_arr = np.array(x.values) if hasattr(x, 'values') else np.array(x)
                y_arr = np.array(y.values) if hasattr(y, 'values') else np.array(y)
                
                x_center = np.mean(x_arr)
                y_center = np.mean(y_arr)
                x_normalized = x_arr - x_center
                y_normalized = y_arr - y_center
                
                # Plot track - color each step by its individual HMM state prediction
                diff_name = DIFFUSION_TYPE_NAMES.get(diff_type, 'Unknown')
                
                # Get the state sequence for this track
                if isinstance(ensemble_pred, (list, np.ndarray)) and track_pos < len(ensemble_pred):
                    track_states = ensemble_pred[track_pos]
                    if not isinstance(track_states, (list, np.ndarray)):
                        track_states = [track_states]
                else:
                    track_states = [0] * len(x_normalized)
                
                # Plot each segment with color corresponding to its HMM state
                # Plot segments between consecutive points (using normalized coordinates)
                for i in range(len(x_normalized) - 1):
                    # Get HMM state for this step (use the state of the point we're moving FROM)
                    if i < len(track_states):
                        state = int(track_states[i])
                    else:
                        state = 0
                    
                    color = diffusion_colors.get(state, '#999999')
                    
                    # Plot segment using normalized coordinates
                    ax.plot(x_normalized[i:i+2], y_normalized[i:i+2], color=color, alpha=0.8, linewidth=2.5)
                
                # Plot points with black edges (using normalized coordinates)
                ax.scatter(x_normalized, y_normalized, c='black', s=30, marker='o', edgecolors='white', 
                          linewidth=0.5, zorder=5, alpha=0.8)
                
                # Set global scale and remove all decorations
                ax.set_xlim(global_x_lim)
                ax.set_ylim(global_y_lim)
                ax.set_aspect('equal', adjustable='box')
                
                # Remove axes, labels, title, grid
                ax.set_xticks([])
                ax.set_yticks([])
                ax.spines['top'].set_visible(False)
                ax.spines['right'].set_visible(False)
                ax.spines['left'].set_visible(False)
                ax.spines['bottom'].set_visible(False)
                ax.set_facecolor('white')
                
            except Exception as e:
                ax.set_facecolor('white')
                ax.set_xticks([])
                ax.set_yticks([])
                ax.spines['top'].set_visible(False)
                ax.spines['right'].set_visible(False)
                ax.spines['left'].set_visible(False)
                ax.spines['bottom'].set_visible(False)
            
            plot_idx += 1
    
    # Hide unused subplots
    for ax_idx in range(plot_idx, len(axes)):
        axes[ax_idx].axis('off')
        axes[ax_idx].set_facecolor('white')
    
    # Add single legend at the bottom of the figure
    legend_elements = []
    for diff_type in sorted(diffusion_colors.keys()):
        color = diffusion_colors[diff_type]
        name = DIFFUSION_TYPE_NAMES.get(diff_type, f'Type {diff_type}')
        legend_elements.append(plt.Line2D([0], [0], color=color, linewidth=4, label=name))
    
    fig.legend(handles=legend_elements, loc='lower center', fontsize=FONT_SIZES['label'], 
              title='Diffusion Type', title_fontsize=FONT_SIZES['label'], ncol=4, frameon=True,
              bbox_to_anchor=(0.5, -0.02), framealpha=0.95)
    
    plt.tight_layout(rect=[0, 0.05, 1, 1])
    
    # Save
    output_file = output_dir / 'sample_tracks_visualization.svg'
    plt.savefig(output_file, format='svg', dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"\n✓ Saved: {output_file}")
    print(f"✓ Plotted {plot_idx} diverse tracks from {len(sampled_files)} files")
    print("="*80)
    
    return None  # Combined data not used in this version

# ============================================================================
# DIFFUSION TYPE CLASSIFICATION
# ============================================================================

def classify_tracks_by_diffusion_type(ensemble_pred):
    """
    Classify tracks by their dominant diffusion type based on ensemble predictions.
    
    The dominant diffusion type is determined by the most frequently occurring HMM state
    in the track's prediction sequence.
    
    Parameters:
    -----------
    ensemble_pred : list
        List of state sequences (each element is array of states for a track).
        Each state sequence contains the HMM states for all time points in that track.
        
    Returns:
    --------
    np.ndarray : Dominant diffusion type (HMM state) for each track
    """
    diffusion_types = []
    
    for track_pred in ensemble_pred:
        if len(track_pred) == 0:
            diffusion_types.append(-1)  # Unknown/invalid
        else:
            # Get most common state in the track
            unique, counts = np.unique(track_pred, return_counts=True)
            dominant_state = unique[np.argmax(counts)]
            diffusion_types.append(int(dominant_state))
    
    return np.array(diffusion_types)


def load_ensemble_predictions_for_tracks(analysis_folder):
    """
    Load ensemble predictions from ensemble_pred.pkl files for all tracks.
    Maps predictions back to track indices, preserving order of tracks.
    
    Parameters:
    -----------
    analysis_folder : str or Path
        Path to analysis folder containing ROI subfolders with ensemble_pred.pkl files
        
    Returns:
    --------
    dict : Mapping of track indices to diffusion types (HMM states)
    
    Example:
    --------
    >>> track_diffusion_map = load_ensemble_predictions_for_tracks('/path/to/analysis')
    >>> # track_diffusion_map = {0: 0, 1: 1, 2: 0, ...}  # track index -> diffusion type
    """
    analysis_path = Path(analysis_folder)
    track_diffusion_map = {}
    track_idx = 0
    
    print(f"Loading ensemble predictions from {analysis_path}...")
    
    # Find all ensemble_pred.pkl files
    pred_files = list(sorted(analysis_path.glob("**/ensemble_pred.pkl")))
    
    if not pred_files:
        print(f"  Warning: No ensemble_pred.pkl files found in {analysis_path}")
        return track_diffusion_map
    
    print(f"Found {len(pred_files)} ensemble_pred.pkl files")
    
    for pred_file in pred_files:
        try:
            with open(pred_file, 'rb') as f:
                ensemble_pred = pickle.load(f)
            
            # Classify tracks
            diffusion_types = classify_tracks_by_diffusion_type(ensemble_pred)
            
            # Map to track indices
            for diff_type in diffusion_types:
                track_diffusion_map[track_idx] = diff_type
                track_idx += 1
            
            print(f"  ✓ Loaded {len(diffusion_types)} tracks from {pred_file.parent.name}/")
            
        except Exception as e:
            print(f"  Warning: Could not load {pred_file}: {e}")
            continue
    
    print(f"✓ Total tracks with diffusion type: {len(track_diffusion_map)}")
    
    return track_diffusion_map


# ============================================================================
# VISUALIZATION FUNCTIONS
# ============================================================================

def create_diffusion_type_distribution_plot(df_tracks, analysis_folder, output_dir):
    """
    Create publication-quality plot showing track distribution by diffusion type.
    
    Creates a 2x2 grid with one subplot per diffusion type, showing:
    - Number of tracks of that type per patient
    - Color-coded using semantic diffusion type colors
    - Proper legend and title
    
    Parameters:
    -----------
    df_tracks : pd.DataFrame
        Track-level data (must include patient_id metadata)
    analysis_folder : str or Path
        Path to analysis folder with ensemble_pred.pkl files
    output_dir : Path
        Output directory for plots
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    print(f"\n  Creating diffusion type distribution plot...")
    
    # Load ensemble predictions
    track_diffusion_map = load_ensemble_predictions_for_tracks(analysis_folder)
    
    if not track_diffusion_map:
        print(f"  Skipping - no predictions found")
        return
    
    # Add diffusion type to dataframe
    df_tracks_copy = df_tracks.copy()
    df_tracks_copy['track_idx'] = range(len(df_tracks_copy))
    df_tracks_copy['diffusion_type'] = df_tracks_copy['track_idx'].map(track_diffusion_map)
    
    # Filter out tracks without diffusion type info
    df_with_diffusion = df_tracks_copy[df_tracks_copy['diffusion_type'] != -1].copy()
    
    if len(df_with_diffusion) == 0:
        print(f"  Warning: No tracks with diffusion type information")
        return
    
    print(f"  {len(df_with_diffusion)}/{len(df_tracks_copy)} tracks have diffusion type")
    
    # Create figure with 2x2 grid (one per diffusion type)
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    axes_flat = axes.flatten()
    
    # Overall statistics
    total_tracks = len(df_with_diffusion)
    
    for diff_type in [0, 1, 2, 3]:
        ax = axes_flat[diff_type]
        
        # Get tracks of this type
        tracks_of_type = df_with_diffusion[df_with_diffusion['diffusion_type'] == diff_type]
        n_tracks = len(tracks_of_type)
        pct_tracks = n_tracks / total_tracks * 100 if total_tracks > 0 else 0
        
        # Count tracks by patient
        if n_tracks > 0:
            patient_counts = tracks_of_type['patient_id'].value_counts().sort_index()
            
            # Get color for this diffusion type
            diff_color = DIFFUSION_TYPE_COLORS[diff_type]
            
            # Create bar chart
            bars = ax.bar(range(len(patient_counts)), patient_counts.values, 
                          color=diff_color, alpha=0.8, edgecolor='black', linewidth=1.5)
            
            # Add value labels on bars
            for bar in bars:
                height = bar.get_height()
                ax.text(bar.get_x() + bar.get_width()/2., height,
                       f'{int(height)}',
                       ha='center', va='bottom', fontsize=FONT_SIZES['tick'], fontweight='bold')
            
            # Formatting
            ax.set_xticks(range(len(patient_counts)))
            ax.set_xticklabels(patient_counts.index, rotation=45, ha='right', fontsize=FONT_SIZES['label'])
            ax.set_ylabel('Number of Tracks', fontsize=FONT_SIZES['label'], fontweight='bold')
            ax.set_title(f'{DIFFUSION_TYPE_NAMES[diff_type]}\n({n_tracks} tracks, {pct_tracks:.1f}%)',
                        fontsize=FONT_SIZES['tick'], fontweight='bold', color=diff_color)
            ax.grid(True, alpha=0.3, linestyle='--', axis='y')
            ax.set_facecolor('#f9f9f9')
            
            # Set y-axis to start at 0
            ax.set_ylim(bottom=0)
        else:
            # Empty subplot
            ax.text(0.5, 0.5, f'{DIFFUSION_TYPE_NAMES[diff_type]}\n(0 tracks)', 
                   ha='center', va='center', transform=ax.transAxes, 
                   fontsize=FONT_SIZES['label'], fontweight='bold', color='gray')
            ax.set_xticks([])
            ax.set_yticks([])
            ax.spines['top'].set_visible(False)
            ax.spines['right'].set_visible(False)
            ax.spines['left'].set_visible(False)
            ax.spines['bottom'].set_visible(False)
    
    # Main title
    fig.suptitle('Track Distribution by Diffusion Type\n(Classification from HMM Ensemble Predictions)', 
                fontsize=FONT_SIZES['tick'], fontweight='bold', y=0.98)
    
    # Add overall statistics text box
    total_patients = df_with_diffusion['patient_id'].nunique()
    textstr = f'Total: {total_tracks} tracks\n{total_patients} patients'
    fig.text(0.98, 0.02, textstr, fontsize=FONT_SIZES['label'], ha='right', va='bottom',
            bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
    
    plt.tight_layout(rect=[0, 0.03, 1, 0.96])
    plt.savefig(output_dir / 'diffusion_type_distribution.svg', format='svg', dpi=300, bbox_inches='tight')
    plt.close()
    print(f"  ✓ Saved: diffusion_type_distribution.svg")


def create_diffusion_type_scatter_plots(df_tracks, analysis_folder, output_dir, n_samples=20):
    """
    Create scatter plot showing example tracks for each diffusion type in feature space.
    
    Visualizes tracks colored by diffusion type using D (diffusion coefficient) vs 
    Alpha (anomalous exponent) - the key parameters distinguishing diffusion types.
    
    Parameters:
    -----------
    df_tracks : pd.DataFrame
        Track-level data (must include D and Alpha columns)
    analysis_folder : str or Path
        Path to analysis folder with ensemble_pred.pkl files
    output_dir : Path
        Output directory for plots
    n_samples : int
        Number of example tracks to show per diffusion type
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    print(f"\n  Creating diffusion type scatter plot (D vs Alpha)...")
    
    # Load ensemble predictions
    track_diffusion_map = load_ensemble_predictions_for_tracks(analysis_folder)
    
    if not track_diffusion_map:
        print(f"  Skipping - no predictions found")
        return
    
    # Add diffusion type to dataframe
    df_tracks_copy = df_tracks.copy()
    df_tracks_copy['track_idx'] = range(len(df_tracks_copy))
    df_tracks_copy['diffusion_type'] = df_tracks_copy['track_idx'].map(track_diffusion_map)
    
    # Filter out tracks without diffusion type info
    df_with_diffusion = df_tracks_copy[df_tracks_copy['diffusion_type'] != -1].copy()
    
    if len(df_with_diffusion) == 0:
        print(f"  Warning: No tracks with diffusion type information")
        return
    
    # Check if required columns exist
    if 'D' not in df_with_diffusion.columns or 'Alpha' not in df_with_diffusion.columns:
        print(f"  Warning: D or Alpha columns not found, cannot create scatter plot")
        return
    
    # Create figure with 2x2 grid (one per diffusion type)
    fig, axes = plt.subplots(2, 2, figsize=(14, 12))
    axes_flat = axes.flatten()
    
    for diff_type in [0, 1, 2, 3]:
        ax = axes_flat[diff_type]
        
        # Get tracks of this type with valid D and Alpha values
        tracks_of_type = df_with_diffusion[
            (df_with_diffusion['diffusion_type'] == diff_type) &
            (df_with_diffusion['D'].notna()) &
            (df_with_diffusion['Alpha'].notna()) &
            (np.isfinite(df_with_diffusion['D'])) &
            (np.isfinite(df_with_diffusion['Alpha']))
        ]
        
        if len(tracks_of_type) > 0:
            # Sample up to n_samples tracks for visualization
            sample_size = min(n_samples, len(tracks_of_type))
            sample_tracks = tracks_of_type.sample(n=sample_size, random_state=42)
            
            # Get color for this diffusion type
            diff_color = DIFFUSION_TYPE_COLORS[diff_type]
            
            # Create scatter plot
            ax.scatter(sample_tracks['D'], sample_tracks['Alpha'], 
                      c=diff_color, s=100, alpha=0.7,
                      edgecolor='black', linewidth=1, marker='o')
            
            # Add individual track information
            ax.set_xlabel('D (Diffusion Coefficient) [μm²/s]', fontweight='bold', fontsize=FONT_SIZES['label'])
            ax.set_ylabel('α (Anomalous Exponent)', fontweight='bold', fontsize=FONT_SIZES['label'])
            ax.set_title(f'{DIFFUSION_TYPE_NAMES[diff_type]}\n({sample_size}/{len(tracks_of_type)} tracks shown)',
                        fontweight='bold', fontsize=FONT_SIZES['label'], color=diff_color)
            ax.grid(True, alpha=0.3, linestyle='--')
            ax.set_facecolor('#f9f9f9')
            
            # Add diffusion behavior annotation
            annotations = {
                0: "α ≈ 1, normal\nrandom walk",
                1: "α > 1, active\ntransport",
                2: "α < 1, restricted\nmotion",
                3: "α < 1, slow\nrandom walk"
            }
            ax.text(0.95, 0.05, annotations[diff_type],
                   transform=ax.transAxes, ha='right', va='bottom',
                   fontsize=FONT_SIZES['tick'], style='italic',
                   bbox=dict(boxstyle='round', facecolor='white', alpha=0.7))
        else:
            # Empty subplot
            ax.text(0.5, 0.5, f'{DIFFUSION_TYPE_NAMES[diff_type]}\n(no valid tracks)', 
                   ha='center', va='center', transform=ax.transAxes, 
                   fontsize=FONT_SIZES['label'], fontweight='bold', color='gray')
            ax.set_xticks([])
            ax.set_yticks([])
            ax.spines['top'].set_visible(False)
            ax.spines['right'].set_visible(False)
            ax.spines['left'].set_visible(False)
            ax.spines['bottom'].set_visible(False)
    
    # Main title with legend explaining diffusion types
    fig.suptitle('Track Examples by Diffusion Type in Feature Space\n(D vs Anomalous Exponent α)', 
                fontsize=FONT_SIZES['tick'], fontweight='bold', y=0.98)
    
    # Add legend explaining diffusion types
    legend_text = (
        "Diffusion Types (from HMM classification):\n"
        "• ND (Normal Diffusion): Random walk with α ≈ 1\n"
        "• DM (Directed Motion): Active transport with α > 1\n"
        "• CD (Confined Diffusion): Restricted to region with α < 1\n"
        "• SD (Slow Confined): Slow restricted motion"
    )
    fig.text(0.02, 0.02, legend_text, fontsize=FONT_SIZES['tick'], ha='left', va='bottom',
            bbox=dict(boxstyle='round', facecolor='lightyellow', alpha=0.7),
            family='monospace')
    
    plt.tight_layout(rect=[0, 0.1, 1, 0.96])
    plt.savefig(output_dir / 'diffusion_type_scatter_examples.svg', format='svg', dpi=300, bbox_inches='tight')
    plt.close()
    print(f"  ✓ Saved: diffusion_type_scatter_examples.svg")


def create_diffusion_type_legend_plot(output_dir):
    """
    Create a standalone legend figure explaining the diffusion types and their colors.
    Useful for publications as a supplementary figure.
    
    Parameters:
    -----------
    output_dir : Path
        Output directory for plots
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    print(f"\n  Creating diffusion type legend figure...")
    
    # Create figure
    fig, ax = plt.subplots(figsize=(10, 8))
    
    # Define diffusion type information
    descriptions = {
        0: {
            'name': 'Normal Diffusion (ND)',
            'symbol': 'α ≈ 1',
            'description': 'Random walk behavior\nNo net drift\nTypical for passive transport'
        },
        1: {
            'name': 'Directed Motion (DM)',
            'symbol': 'α > 1',
            'description': 'Active transport\nNet displacement over time\nMuscle contraction or active proteins'
        },
        2: {
            'name': 'Confined Diffusion (CD)',
            'symbol': 'α < 1',
            'description': 'Restricted motion\nTrapped in confined region\nCorralling by membrane'
        },
        3: {
            'name': 'Slow Confined (SD)',
            'symbol': 'α < 1',
            'description': 'Slow restricted motion\nReduced diffusion coefficient\nStrongly confined'
        }
    }
    
    # Create legend entries
    y_position = 0.9
    y_step = 0.22
    
    for diff_type in [0, 1, 2, 3]:
        color = DIFFUSION_TYPE_COLORS[diff_type]
        info = descriptions[diff_type]
        
        # Color box
        rect = plt.Rectangle((0.05, y_position - 0.08), 0.15, 0.15,
                            facecolor=color, edgecolor='black', linewidth=2,
                            transform=ax.transAxes)
        ax.add_patch(rect)
        
        # Name and symbol
        ax.text(0.25, y_position + 0.02, f"{info['name']} ({info['symbol']})",
               fontsize=FONT_SIZES['subtitle'], fontweight='bold', transform=ax.transAxes,
               va='top')
        
        # Description
        ax.text(0.25, y_position - 0.03, info['description'],
               fontsize=FONT_SIZES['label'], transform=ax.transAxes,
               va='top', style='italic', color='#333333')
        
        y_position -= y_step
    
    # Title and footer
    ax.text(0.5, 0.98, 'Diffusion Type Classification from HMM Analysis',
           fontsize=FONT_SIZES['annotation'], fontweight='bold', transform=ax.transAxes,
           ha='center', va='top')
    
    ax.text(0.5, 0.02, 'Classification based on the most frequent HMM state in each track',
           fontsize=FONT_SIZES['tick'], transform=ax.transAxes,
           ha='center', va='bottom', style='italic', color='gray')
    
    # Remove axes
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis('off')
    
    plt.tight_layout()
    plt.savefig(output_dir / 'diffusion_type_legend.svg', format='svg', dpi=300, bbox_inches='tight')
    plt.close()
    print(f"  ✓ Saved: diffusion_type_legend.svg")


def create_sample_tracks_plot(analysis_folder, output_dir, n_samples_per_patient=10):
    """
    Create a plot showing sample tracks colored by their diffusion type.
    
    Samples random tracks from each patient and plots them with colors
    corresponding to their diffusion type. Converts coordinates from nm to µm.
    
    Parameters:
    -----------
    analysis_folder : str or Path
        Path to analysis folder containing raw track CSV files and ensemble_pred.pkl files
    output_dir : str or Path
        Output directory for plots
    n_samples_per_patient : int
        Number of random tracks to sample per patient
    """
    analysis_folder = Path(analysis_folder)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    print(f"\nCreating sample tracks visualization...")
    
    # Load ensemble predictions to get diffusion types
    track_diffusion_map = load_ensemble_predictions_for_tracks(analysis_folder)
    
    if not track_diffusion_map:
        print("  ⚠ No diffusion type data available for sample tracks")
        return
    
    # Find all raw track CSV files
    track_files = sorted(analysis_folder.glob("**/ROI*_split.csv"))
    
    if not track_files:
        print(f"  ⚠ No raw track files found (looking for *_split.csv)")
        return
    
    print(f"Found {len(track_files)} track files")
    
    # Group files by patient
    from collections import defaultdict
    patient_files = defaultdict(list)
    
    for track_file in track_files:
        # Extract patient ID from path: .../Patient 1A/...
        parts = str(track_file).replace('\\', '/').split('/')
        patient_id = 'Unknown'
        for part in reversed(parts):
            if 'Patient' in part:
                patient_id = part
                break
        patient_files[patient_id].append(track_file)
    
    print(f"Found {len(patient_files)} unique patients")
    
    # Create figure with subplots for each patient
    n_patients = len(patient_files)
    n_cols = 3
    n_rows = (n_patients + n_cols - 1) // n_cols
    
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(18, 5*n_rows))
    axes = axes.flatten() if n_patients > 1 else [axes]
    
    NM_TO_UM = 1000  # Convert nanometers to micrometers
    track_idx = 0
    
    for ax_idx, (patient_id, files) in enumerate(sorted(patient_files.items())):
        ax = axes[ax_idx]
        ax.set_title(f"{patient_id}\n({n_samples_per_patient} sample tracks)", fontsize=FONT_SIZES['label'], fontweight='bold')
        
        sampled_tracks = []
        
        # Load and sample tracks
        for track_file in files:
            try:
                df_track = pd.read_csv(track_file)
                
                # Ensure we have x and y columns
                if 'X (nm)' in df_track.columns and 'Y (nm)' in df_track.columns:
                    # Convert from nm to µm
                    df_track['x_um'] = df_track['X (nm)'] / NM_TO_UM
                    df_track['y_um'] = df_track['Y (nm)'] / NM_TO_UM
                elif 'x' in df_track.columns and 'y' in df_track.columns:
                    # Already in µm or need conversion
                    if df_track['x'].max() > 100:  # Likely in nm
                        df_track['x_um'] = df_track['x'] / NM_TO_UM
                        df_track['y_um'] = df_track['y'] / NM_TO_UM
                    else:
                        df_track['x_um'] = df_track['x']
                        df_track['y_um'] = df_track['y']
                else:
                    continue
                
                # Get diffusion type from map
                if track_idx in track_diffusion_map:
                    diffusion_type = track_diffusion_map[track_idx]
                    sampled_tracks.append({
                        'x': df_track['x_um'].values,
                        'y': df_track['y_um'].values,
                        'diffusion_type': diffusion_type,
                        'file': track_file.name
                    })
                
                track_idx += 1
                
                if len(sampled_tracks) >= n_samples_per_patient:
                    break
                    
            except Exception as e:
                print(f"  ⚠ Error loading {track_file.name}: {e}")
                continue
        
        # Plot sampled tracks
        if sampled_tracks:
            # Randomly shuffle and select
            import random
            random.shuffle(sampled_tracks)
            sampled_tracks = sampled_tracks[:n_samples_per_patient]
            
            # Plot each track with its diffusion type color
            for track_data in sampled_tracks:
                x = track_data['x']
                y = track_data['y']
                diff_type = track_data['diffusion_type']
                
                color = DIFFUSION_TYPE_COLORS.get(diff_type, '#999999')
                ax.plot(x, y, color=color, alpha=0.9, linewidth=7, marker='o', markersize=2)
        
        # Format plot
        ax.set_xlabel('X (µm)', fontsize=FONT_SIZES['tick'])
        ax.set_ylabel('Y (µm)', fontsize=FONT_SIZES['tick'])
        ax.grid(True, alpha=0.3)
        ax.set_aspect('equal', adjustable='box')
        
        # Add legend for this subplot
        legend_elements = []
        for diff_type in sorted(DIFFUSION_TYPE_NAMES.keys()):
            color = DIFFUSION_TYPE_COLORS[diff_type]
            name = DIFFUSION_TYPE_NAMES[diff_type]
            legend_elements.append(plt.Line2D([0], [0], color=color, linewidth=2, label=name))
        
        if legend_elements and ax_idx == 0:
            ax.legend(handles=legend_elements, loc='upper right', fontsize=FONT_SIZES['annotation'])
    
    # Hide unused subplots
    for ax_idx in range(len(patient_files), len(axes)):
        axes[ax_idx].axis('off')
    
    plt.suptitle('Sample Tracks Colored by Diffusion Type', fontsize=FONT_SIZES['subtitle'], fontweight='bold', y=0.995)
    plt.tight_layout()
    
    output_file = output_dir / 'sample_tracks_by_diffusion_type.svg'
    plt.savefig(output_file, format='svg', dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"  ✓ Saved: sample_tracks_by_diffusion_type.svg")


# ============================================================================
# TRACK VISUALIZATION WITH HMM STATES
# ============================================================================

def plot_tracks_uniform_color(selected_tracks, output_path, uniform_color='#98D8C8'):
    """
    Plot tracks in original positions with a single uniform color.
    Useful for clean publication figures showing track morphology without state info.
    
    Parameters:
    -----------
    selected_tracks : list
        List of track dictionaries with 'coords' (numpy array of coordinates)
    output_path : Path
        Output file path for the figure
    uniform_color : str
        Hex color code for all tracks (default: mint green)
    """
    fig, ax = plt.subplots(figsize=(12, 12))
    
    # Plot all tracks with uniform color
    for track_info in selected_tracks:
        if isinstance(track_info, dict) and 'coords' in track_info:
            coords = track_info['coords']
        else:
            coords = track_info
        
        # Plot track as continuous line (no markers)
        ax.plot(coords[:, 0], coords[:, 1], '-', color=uniform_color, 
               linewidth=2.0, alpha=0.85, zorder=1)
    
    # Set aspect and clean up appearance
    ax.set_aspect('equal', adjustable='box')
    ax.axis('off')  # Turn off all axes, labels, ticks
    
    plt.tight_layout(pad=0)
    
    plt.savefig(output_path, dpi=300, bbox_inches='tight', pad_inches=0)
    plt.close()
    
    print(f"  ✓ Saved: {output_path.name} (uniform color)")


def plot_tracks_state_colored(selected_tracks, output_path, state_colors=None):
    """
    Plot tracks in original positions with segments colored by HMM state predictions.
    Shows the diffusion type state sequence for each track.
    
    Parameters:
    -----------
    selected_tracks : list
        List of track dictionaries with 'coords' and 'states' keys
    output_path : Path
        Output file path for the figure
    state_colors : dict, optional
        Mapping of state index to color. If None, uses default state colors.
    """
    if state_colors is None:
        # Default state colors (1-based indexing)
        state_colors = {
            0: get_state_color(1, one_based=True),  # State 1
            1: get_state_color(2, one_based=True),  # State 2
            2: get_state_color(3, one_based=True),  # State 3
        }
    
    fig, ax = plt.subplots(figsize=(12, 12))
    
    # Plot all tracks with state coloring
    for track_info in selected_tracks:
        if isinstance(track_info, dict):
            coords = track_info.get('coords')
            states = track_info.get('states')
        else:
            coords = track_info
            states = None
        
        if coords is None or len(coords) < 2:
            continue
        
        if states is None or len(states) == 0:
            # If no states, plot with default color
            ax.plot(coords[:, 0], coords[:, 1], '-', color='#808080', 
                   linewidth=2.0, alpha=0.6, zorder=1)
        else:
            # Plot segments colored by state
            for i in range(len(states)):
                state = states[i]
                color = state_colors.get(state, '#808080')
                
                # Plot segment between consecutive points
                if i < len(coords) - 1:
                    ax.plot(coords[i:i+2, 0], coords[i:i+2, 1], '-', 
                           color=color, linewidth=7.0, alpha=0.85, zorder=1)
    
    # Add legend for states
    from matplotlib.patches import Patch
    
    state_labels = {
        0: 'State 1',
        1: 'State 2', 
        2: 'State 3'
    }
    
    state_patches = [Patch(facecolor=state_colors.get(i, '#808080'), 
                          edgecolor='black', label=state_labels.get(i, f'State {i}'), alpha=0.9)
                    for i in sorted(state_colors.keys())]
    
    ax.legend(handles=state_patches, fontsize=FONT_SIZES['subtitle'], loc='upper right', 
             frameon=True, shadow=True, ncol=1)
    
    # Set aspect and clean up appearance
    ax.set_aspect('equal', adjustable='box')
    ax.axis('off')  # Turn off all axes except legend
    
    plt.tight_layout(pad=0)
    
    plt.savefig(output_path, dpi=300, bbox_inches='tight', pad_inches=0)
    plt.close()
    
    print(f"  ✓ Saved: {output_path.name} (state-colored)")


def visualize_tracks_with_hmm_states(track_coords_list, output_dir, hmm_model_path=None, 
                                     uniform_color='#98D8C8'):
    """
    Create both uniform-color and HMM state-colored visualizations of tracks.
    
    Parameters:
    -----------
    track_coords_list : list
        List of track coordinate arrays (each is (n_points, 2) numpy array)
    output_dir : Path
        Output directory for figures
    hmm_model_path : str or Path, optional
        Path to HMM model JSON file for state prediction
    uniform_color : str
        Hex color for uniform color plot (default: mint green)
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    print(f"\nCreating track visualizations with HMM states...")
    print(f"  Tracks: {len(track_coords_list)}")
    
    # Load HMM model if provided
    model = None
    if hmm_model_path:
        try:
            model = load_hmm_model_json(hmm_model_path)
            if model is not None:
                print(f"  ✓ Loaded HMM model from {Path(hmm_model_path).name}")
        except Exception as e:
            print(f"  ⚠ Could not load HMM model: {e}")
    
    # Prepare track data
    prepared_tracks = []
    for coords in track_coords_list:
        track_dict = {'coords': coords}
        
        # Predict states if model is available
        if model is not None:
            states = predict_track_states(coords, model)
            if states is not None:
                track_dict['states'] = states
        
        prepared_tracks.append(track_dict)
    
    # Create uniform color plot
    uniform_path = output_dir / 'tracks_uniform_color.svg'
    plot_tracks_uniform_color(prepared_tracks, uniform_path, uniform_color=uniform_color)
    
    # Create state-colored plot (if any tracks have states)
    if any('states' in t for t in prepared_tracks):
        state_path = output_dir / 'tracks_state_colored.svg'
        plot_tracks_state_colored(prepared_tracks, state_path)
    else:
        print("  ⚠ No HMM states available, skipping state-colored plot")
    
    print(f"✓ Track visualizations saved to {output_dir}")


# ============================================================================
# MAIN ENTRY POINT
# ============================================================================

def run_track_level_diffusion_analysis(df_tracks, analysis_folder, output_dir):
    """
    Main function to run complete track-level diffusion type analysis.
    
    Creates publication-quality visualizations including:
    1. Distribution plot showing tracks per diffusion type
    2. Scatter plot with example tracks in feature space
    3. Legend explaining diffusion types
    
    Parameters:
    -----------
    df_tracks : pd.DataFrame
        Track-level data with patient_id and feature columns (D, Alpha, etc.)
    analysis_folder : str or Path
        Path to analysis folder containing ensemble_pred.pkl files
    output_dir : str or Path
        Output directory for all plots
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    print(f"\n" + "="*80)
    print("TRACK-LEVEL DIFFUSION TYPE ANALYSIS")
    print("="*80)
    
    try:
        # Create distribution plot
        create_diffusion_type_distribution_plot(df_tracks, analysis_folder, output_dir)
        
        # Create scatter plot
        create_diffusion_type_scatter_plots(df_tracks, analysis_folder, output_dir)
        
        # Create legend
        create_diffusion_type_legend_plot(output_dir)
        
        # Create sample tracks visualization
        create_sample_tracks_plot(analysis_folder, output_dir, n_samples_per_patient=10)
        
        print(f"\n✓ Track-level diffusion type analysis complete")
        print(f"  Output saved to: {output_dir}")
        
    except Exception as e:
        print(f"\n✗ Error during diffusion analysis: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    # Standalone execution example
    import sys
from utils.config import data_root
BASE_DATA_PATH = str(data_root())
    from pathlib import Path
    
    # Set seed for reproducibility
    SEED = 42
    random.seed(SEED)
    np.random.seed(SEED)
    
    # Add utils to path for imports
    utils_path = str(Path(__file__).parent.parent / "utils")
    if utils_path not in sys.path:
        sys.path.insert(0, utils_path)
    
    # Data folders
    data_folder = r"BASE_DATA_PATH"  # Root folder - will search all Patient */FLT subdirs
    ensemble_pred_folder = r"C:\Users\20203080\OneDrive - TU Eindhoven\Documents\Uni\Thesis\Results\Leukemia_split"  # Root folder - will search all Patient */FLT subdirs
    output_dir = r"C:\Users\20203080\OneDrive - TU Eindhoven\Documents\Uni\Thesis\Results\Leukemia_split\leukemia_analysis\individual_tracks_diff"
    
    # OPTION 1: Process 5 random files and find most interesting area in each with 3 plots
    print("\n" + "="*80)
    print("FINDING INTERESTING AREAS IN 5 RANDOM FILES")
    print("="*80)
    
    from pathlib import Path
    import random
    
    data_folder_path = Path(data_folder)
    
    # Find all track files
    track_files = list(data_folder_path.glob("**/Patient*/**/*_split.csv"))
    if not track_files:
        track_files = list(data_folder_path.glob("**/*_split.csv"))
    
    # Filter out feature files and healthy samples
    track_files = [f for f in track_files if 'features' not in f.name.lower() and '_Healthy' not in f.name]
    
    if not track_files:
        print(f"✗ No track files found")
    else:
        print(f"Found {len(track_files)} total track files")
        
        # Randomly sample 50 files
        sampled_files = random.sample(track_files, min(50, len(track_files)))
        print(f"Processing {len(sampled_files)} randomly selected files to find top 10 most interesting areas...\n")
        
        # List to store all found areas
        all_areas = []
        
        for file_idx, csv_file in enumerate(sampled_files, 1):
            print(f"[{file_idx}/{len(sampled_files)}] Scanning {csv_file.name}...", end=" ")
            
            try:
                # Find interesting areas in just this file
                areas = find_interesting_spatial_areas(
                    [csv_file], 
                    ensemble_pred_folder,
                    nm_to_um_conversion=1000,
                    grid_size=1.5,
                    max_files_to_scan=1
                )
                
                if not areas:
                    print("✗ No areas found")
                    continue
                
                # Get the top area from this file
                best_area = areas[0]
                best_area['source_file'] = csv_file
                all_areas.append(best_area)
                print(f"✓ Score: {best_area['score']:.2f}")
                
            except Exception as e:
                print(f"✗ Error: {e}")
                continue
        
        print(f"\n{'='*80}")
        print(f"Found {len(all_areas)} interesting areas total")
        print(f"Selecting top 10 by score...\n")
        
        # Sort by score and get top 50
        all_areas.sort(key=lambda x: x['score'], reverse=True)
        top_areas = all_areas[:50]
        
        # Now create plots for the top 10 areas
        for rank, best_area in enumerate(top_areas, 1):
            csv_file = best_area['source_file']
            
            print(f"\n{'='*80}")
            print(f"TOP AREA {rank}/10: {csv_file.name}")
            print(f"{'='*80}")
            print(f"Score: {best_area['score']:.2f}")
            print(f"Tracks in area: {best_area['n_tracks']}")
            print(f"State distribution: {best_area['state_distribution']} different states")
            print(f"Unique states: {best_area['unique_states']}")
            
            # Create output subdirectory for this area
            file_output_dir = Path(output_dir) / f"top_area_{rank:02d}_{csv_file.stem}"
            file_output_dir.mkdir(parents=True, exist_ok=True)
            
            # Get tracks from this area
            tracks_to_plot = best_area['tracks']
            print(f"Plotting {len(tracks_to_plot)} tracks...")
            
            # Calculate square figure extent
            all_x_vals = []
            all_y_vals = []
            
            for track_info in tracks_to_plot:
                coords = track_info['coords']
                all_x_vals.extend(coords[:, 0])
                all_y_vals.extend(coords[:, 1])
            
            # Calculate bounds
            x_min, x_max = min(all_x_vals), max(all_x_vals)
            y_min, y_max = min(all_y_vals), max(all_y_vals)
            
            x_range = x_max - x_min if x_max > x_min else 1
            y_range = y_max - y_min if y_max > y_min else 1
            
            # Make square by using the larger range for both axes
            max_range = max(x_range, y_range)
            x_center = (x_min + x_max) / 2
            y_center = (y_min + y_max) / 2
            
            # Calculate half-width to make square with minimal padding
            half_width = max_range / 2.0 * 1.02
            
            print(f"Square extent: {2*half_width:.2f} x {2*half_width:.2f} µm")
            
            # ========================================================================
            # PLOT 1: UNIFORM COLOR
            # ========================================================================
            print(f"Creating Plot 1: Uniform color...")
            fig, ax = plt.subplots(figsize=(12, 12))
            uniform_color = get_state_color(4, one_based=True)  # Mint green
            
            for track_info in tracks_to_plot:
                coords = track_info['coords']
                ax.plot(coords[:, 0], coords[:, 1], color=uniform_color, alpha=0.85, linewidth=2.5, solid_capstyle='round')
            
            ax.set_xlim(x_center - half_width, x_center + half_width)
            ax.set_ylim(y_center - half_width, y_center + half_width)
            ax.set_aspect('equal', adjustable='box')
            ax.set_xticks([])
            ax.set_yticks([])
            ax.spines['top'].set_visible(False)
            ax.spines['right'].set_visible(False)
            ax.spines['left'].set_visible(False)
            ax.spines['bottom'].set_visible(False)
            ax.set_facecolor('white')
            fig.patch.set_facecolor('white')
            
            plt.tight_layout(pad=0)
            output_file_1 = file_output_dir / 'plot1_uniform_color.svg'
            plt.savefig(output_file_1, format='svg', dpi=300, bbox_inches='tight', pad_inches=0)
            plt.close()
            print(f"  ✓ Saved: {output_file_1.name}")
            
            # ========================================================================
            # PLOT 2: HMM STATE COLORED
            # ========================================================================
            print(f"Creating Plot 2: HMM state-colored...")
            fig, ax = plt.subplots(figsize=(12, 12))
            
            # HMM state colors
            hmm_colors = {
                0: get_state_color(1, one_based=True),
                1: get_state_color(2, one_based=True),
                2: get_state_color(3, one_based=True),
            }
            
            for track_info in tracks_to_plot:
                coords = track_info['coords']
                states = track_info.get('states', [])
                
                if len(states) == 0:
                    # Fallback to uniform if no states
                    ax.plot(coords[:, 0], coords[:, 1], color='#808080', alpha=0.85, linewidth=2.5, solid_capstyle='round')
                else:
                    # Plot segments colored by state
                    for i in range(len(coords) - 1):
                        state = int(states[i]) if i < len(states) else 0
                        color = hmm_colors.get(state, '#808080')
                        ax.plot(coords[i:i+2, 0], coords[i:i+2, 1], 
                               color=color, alpha=0.85, linewidth=2.5, solid_capstyle='round')
            
            ax.set_xlim(x_center - half_width, x_center + half_width)
            ax.set_ylim(y_center - half_width, y_center + half_width)
            ax.set_aspect('equal', adjustable='box')
            ax.set_xticks([])
            ax.set_yticks([])
            ax.spines['top'].set_visible(False)
            ax.spines['right'].set_visible(False)
            ax.spines['left'].set_visible(False)
            ax.spines['bottom'].set_visible(False)
            ax.set_facecolor('white')
            fig.patch.set_facecolor('white')
            
            # Add legend for HMM states
            legend_elements = []
            for state in sorted(hmm_colors.keys()):
                color = hmm_colors[state]
                legend_elements.append(plt.Line2D([0], [0], color=color, linewidth=4, label=f'State {state + 1}'))
            
            ax.legend(handles=legend_elements, loc='lower right', fontsize=FONT_SIZES['label'],
                     title='HMM State', title_fontsize=FONT_SIZES['tick'], frameon=True, framealpha=0.95)
            
            plt.tight_layout(pad=0)
            output_file_2 = file_output_dir / 'plot2_hmm_state_colored.svg'
            plt.savefig(output_file_2, format='svg', dpi=300, bbox_inches='tight', pad_inches=0)
            plt.close()
            print(f"  ✓ Saved: {output_file_2.name}")
            
            # ========================================================================
            # PLOT 3: DIFFUSION TYPE COLORED
            # ========================================================================
            print(f"Creating Plot 3: Diffusion type-colored...")
            fig, ax = plt.subplots(figsize=(12, 12))
            
            # Diffusion type colors
            diffusion_colors = {
                0: DIFFUSION_TYPE_COLORS.get(0, '#C2B2D6'),
                1: DIFFUSION_TYPE_COLORS.get(1, '#F4A6A3'),
                2: DIFFUSION_TYPE_COLORS.get(2, '#ABD2A9'),
                3: DIFFUSION_TYPE_COLORS.get(3, '#D9E07A'),
            }
            
            # Plot each track with diffusion type coloring (solid line for each track)
            for track_info in tracks_to_plot:
                coords = track_info['coords']
                diffusion_type = track_info.get('diffusion_type', 0)
                color = diffusion_colors.get(diffusion_type, '#999999')
                
                # Plot full track in single diffusion type color
                ax.plot(coords[:, 0], coords[:, 1], 
                       color=color, alpha=0.85, linewidth=2.5, solid_capstyle='round')
            
            # Set axis properties
            ax.set_xlim(x_center - half_width, x_center + half_width)
            ax.set_ylim(y_center - half_width, y_center + half_width)
            ax.set_aspect('equal', adjustable='box')
            
            # Clean up appearance
            ax.set_xticks([])
            ax.set_yticks([])
            ax.spines['top'].set_visible(False)
            ax.spines['right'].set_visible(False)
            ax.spines['left'].set_visible(False)
            ax.spines['bottom'].set_visible(False)
            ax.set_facecolor('white')
            fig.patch.set_facecolor('white')
            
            # Add legend
            legend_elements = []
            for diff_type in sorted(diffusion_colors.keys()):
                color = diffusion_colors[diff_type]
                name = DIFFUSION_TYPE_NAMES.get(diff_type, f'Type {diff_type}')
                legend_elements.append(plt.Line2D([0], [0], color=color, linewidth=4, label=name))
            
            ax.legend(handles=legend_elements, loc='lower right', fontsize=FONT_SIZES['label'],
                     title='Diffusion Type', title_fontsize=FONT_SIZES['tick'], frameon=True, 
                     framealpha=0.95, shadow=False)
            
            plt.tight_layout(pad=0)
            output_file_3 = file_output_dir / 'plot3_diffusion_type_colored.svg'
            plt.savefig(output_file_3, format='svg', dpi=300, bbox_inches='tight', pad_inches=0)
            plt.close()
            print(f"  ✓ Saved: {output_file_3.name}")
            
            print(f"✓ Top area {rank}/10 complete")
        
        print(f"\n{'='*80}")
        print(f"✓ COMPLETED: Found and visualized top 10 areas from {len(sampled_files)} files")
        print(f"  Output saved to: {output_dir}")
        print(f"{'='*80}")
    
    # OPTION 2: Simple sample tracks visualization (10 random files across all patients)
    # This is standalone and doesn't require fingerprint data
    # print("\nRunning simple sample tracks visualization...")
    # visualize_sample_tracks_by_diffusion(
    #     data_folder=data_folder,
    #     output_dir=output_dir,
    #     n_samples=10,
    #     ensemble_pred_folder=ensemble_pred_folder
    # )
    
    # OPTION 2: Full analysis with fingerprint features
    # Uncomment below to run the full track-level diffusion analysis
    """
    print("\nRunning full track-level diffusion analysis...")
    df_tracks = load_track_data_with_patient_id(analysis_folder)
    
    if df_tracks is None or len(df_tracks) == 0:
        print(f"Error: No track data found in {analysis_folder}")
        sys.exit(1)
    
    run_track_level_diffusion_analysis(df_tracks, analysis_folder, output_dir)
    """
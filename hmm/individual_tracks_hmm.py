"""
Individual Track Visualization
==============================
Generate visualizations of individual particle tracks with HMM state predictions.
Creates three figure types:
1. Tracks in uniform color (State 4 color)
2. Tracks colored by predicted HMM states (3-state model)
3. (Optional) Tracks colored by diffusion type

Shows diverse track characteristics: short vs long, confined vs directional,
and tracks with multiple state transitions.

Usage::

    python individual_track_visualization.py
"""

import sys
import warnings
from pathlib import Path
from typing import Dict, List, Optional, Tuple
from collections import defaultdict

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.lines import Line2D
from pomegranate import HiddenMarkovModel
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from utils import (
    RECEPTORS, setup_plot_style, DEFAULT_SAVE_DPI, FONT_SIZES,
    data_input, deepspt_models, output_individual_tracks,
)
from utils.color_config import get_state_colors_as_list, get_state_color, STATE_COLORS

warnings.filterwarnings('ignore')

# ============================================================================
# PATHS (automatically resolved from config.yaml or environment)
# ============================================================================
INPUT_FOLDER = data_input()
MODEL_FOLDER = deepspt_models()
OUTPUT_FOLDER = output_individual_tracks()

# ============================================================================
# CONFIGURATION
# ============================================================================
N_COMPONENTS = 3           # HMM states
MODEL_TYPE = 'step_lengths'
GRID_SIZE_UM = 5.0         # Grid cell size for area selection (Î¼m)
MIN_TRACKS = 5             # Minimum tracks in a grid cell
MAX_TRACKS = 15            # Maximum tracks for clean visualization
MIN_TRACK_LENGTH = 10      # Minimum points per track
TOP_FILES = 10             # Number of top-scoring files to visualize

# Leukemia receptor datasets (patterns relative to INPUT_FOLDER)
DATASETS = {
    'FLT': "Leukemia/**/FLT/ROIspotsred_*_split.csv",
    'TIM': "Leukemia/**/TIM/ROIspotsred_*_split.csv",
    'Tala': "Leukemia/**/Tala/ROIspotsred_*_split.csv",
    'Vada': "Leukemia/**/Vada/ROIspotsred_*_split.csv",
}


# ============================================================================
# MODEL / TRACK UTILITIES
# ============================================================================

def load_hmm_model_json(model_path: Path) -> HiddenMarkovModel:
    """Load a pomegranate HMM from a legacy JSON file."""
    with open(model_path, 'r') as fh:
        return HiddenMarkovModel.from_json(fh.read())


def get_states_viterbi(step_lengths: np.ndarray, model: HiddenMarkovModel) -> List[int]:
    """Predict sorted Viterbi states for a single sequence."""
    sl = [v if v != 0 else 1e-15 for v in step_lengths]
    raw = model.predict(sl, algorithm='viterbi')
    means = [s.distribution.parameters[0] for s in model.states[:-2]]
    state_map = dict(zip(np.argsort(means), np.arange(len(means))))
    return [state_map[s] for s in raw[1:] if s in state_map]


def process_csv_for_tracks(csv_path: str) -> List[Dict]:
    """
    Process one CSV file and return list of track dictionaries with metadata.

    Returns list of dicts with keys: 'track_id', 'coords', 'source_file'
    """
    file_path = Path(csv_path).resolve()
    tracks = []

    try:
        path_lower = str(file_path).lower()
        if 'leukemia' in path_lower or 'cell lines' in path_lower:
            cols = ['Channel Index', 'Frame', 'Track ID', 'Steps',
                    'X (nm)', 'Y (nm)', 'Z (nm)', 'Photon Count',
                    'Diffusion coeff. (um^2/s)', 'Total Displacement']
            df = pd.read_csv(file_path)
            df.columns = cols
            df = df.rename(columns={'X (nm)': 'x', 'Y (nm)': 'y',
                                    'Track ID': 'particle', 'Frame': 'frame'})
            df['x'] /= 1000  # nm to Î¼m
            df['y'] /= 1000
        else:
            df = pd.read_csv(file_path)
            remap = {}
            if 'Track ID' in df.columns:
                remap['Track ID'] = 'particle'
            if 'Frame' in df.columns:
                remap['Frame'] = 'frame'
            if 'X (nm)' in df.columns:
                remap.update({'X (nm)': 'x', 'Y (nm)': 'y'})
            df = df.rename(columns=remap)
            for c in ('x', 'y'):
                if c in df.columns and df[c].abs().max() > 1000:
                    df[c] /= 1000

        if 'frame' not in df.columns:
            df['frame'] = df.groupby('particle').cumcount()

        if not {'particle', 'x', 'y'}.issubset(df.columns):
            return []

        df = df.sort_values(['particle', 'frame']).reset_index(drop=True)
        for pid, g in df.groupby('particle'):
            coords = g[['x', 'y']].to_numpy(float)
            if coords.shape[0] >= 3:
                tracks.append({
                    'track_id': pid,
                    'coords': coords,
                    'source_file': str(file_path),
                })
    except Exception as e:
        print(f"  Warning: Skipping {csv_path}: {e}")

    return tracks


def calculate_track_metrics(coords: np.ndarray) -> Optional[Dict]:
    """Calculate metrics to characterize track behavior."""
    if len(coords) < 2:
        return None

    dx = np.diff(coords[:, 0])
    dy = np.diff(coords[:, 1])
    step_lengths = np.sqrt(dx**2 + dy**2)

    track_length = len(coords)
    path_length = np.sum(step_lengths)
    net_displacement = np.sqrt((coords[-1, 0] - coords[0, 0])**2 +
                               (coords[-1, 1] - coords[0, 1])**2)
    confinement_ratio = net_displacement / path_length if path_length > 0 else 0
    center = np.mean(coords, axis=0)
    rog = np.sqrt(np.mean(np.sum((coords - center)**2, axis=1)))
    mean_step = np.mean(step_lengths) if len(step_lengths) > 0 else 0

    return {
        'track_length': track_length,
        'path_length': path_length,
        'net_displacement': net_displacement,
        'confinement_ratio': confinement_ratio,
        'radius_of_gyration': rog,
        'mean_step_length': mean_step,
        'directionality': confinement_ratio,
    }


def predict_track_states(coords: np.ndarray, model: HiddenMarkovModel) -> Optional[List[int]]:
    """Predict HMM states for a single track."""
    if len(coords) < 2:
        return None
    dx = np.diff(coords[:, 0])
    dy = np.diff(coords[:, 1])
    step_lengths = np.sqrt(dx**2 + dy**2)
    try:
        return get_states_viterbi(step_lengths, model)
    except Exception:
        return None


def count_state_transitions(states: Optional[List[int]]) -> int:
    """Count number of state transitions in a sequence."""
    if states is None or len(states) < 2:
        return 0
    return sum(1 for i in range(1, len(states)) if states[i] != states[i - 1])


# ============================================================================
# AREA SELECTION
# ============================================================================

def find_interesting_area(
    tracks: List[Dict],
    model: HiddenMarkovModel,
    grid_size: float = GRID_SIZE_UM,
) -> Optional[Dict]:
    """
    Find the most interesting area by dividing space into grid cells
    and ranking them by track density and diversity.
    """
    all_track_info = []
    for idx, track_dict in enumerate(tracks):
        coords = track_dict['coords']
        if len(coords) < MIN_TRACK_LENGTH:
            continue
        metrics = calculate_track_metrics(coords)
        if metrics is None:
            continue
        states = predict_track_states(coords, model)
        if states is None or len(states) == 0:
            continue
        all_track_info.append({
            'index': idx,
            'track_id': track_dict['track_id'],
            'coords': coords,
            'source_file': track_dict['source_file'],
            'states': states,
            'metrics': metrics,
            'n_transitions': count_state_transitions(states),
            'n_unique_states': len(set(states)),
        })

    if not all_track_info:
        return None

    all_coords = np.vstack([info['coords'] for info in all_track_info])
    x_min, x_max = all_coords[:, 0].min(), all_coords[:, 0].max()
    y_min, y_max = all_coords[:, 1].min(), all_coords[:, 1].max()

    x_bins = np.arange(x_min, x_max + grid_size, grid_size)
    y_bins = np.arange(y_min, y_max + grid_size, grid_size)

    best_score = -1
    best_cell = None
    best_tracks = None

    for i in range(len(x_bins) - 1):
        for j in range(len(y_bins) - 1):
            cell_x_min, cell_x_max = x_bins[i], x_bins[i + 1]
            cell_y_min, cell_y_max = y_bins[j], y_bins[j + 1]

            tracks_in_cell = []
            for info in all_track_info:
                coords = info['coords']
                in_cell = ((coords[:, 0] >= cell_x_min) & (coords[:, 0] <= cell_x_max) &
                           (coords[:, 1] >= cell_y_min) & (coords[:, 1] <= cell_y_max))
                if np.any(in_cell):
                    tracks_in_cell.append(info)

            if len(tracks_in_cell) < MIN_TRACKS or len(tracks_in_cell) > MAX_TRACKS:
                continue

            lengths = [info['metrics']['track_length'] for info in tracks_in_cell]
            all_states = [s for info in tracks_in_cell for s in info['states']]

            length_diversity = np.std(lengths) if len(lengths) > 1 else 0
            state_diversity = len(set(all_states)) if all_states else 0
            avg_transitions = np.mean([info['n_transitions'] for info in tracks_in_cell])

            score = (len(tracks_in_cell) * 0.5 +
                     length_diversity * 0.8 +
                     state_diversity * 3.0 +
                     avg_transitions * 0.5)

            if score > best_score:
                best_score = score
                best_cell = (cell_x_min, cell_x_max, cell_y_min, cell_y_max)
                best_tracks = tracks_in_cell

    if best_tracks is None:
        return None

    return {
        'tracks': best_tracks,
        'area_bounds': best_cell,
        'score': best_score,
        'n_tracks': len(best_tracks),
    }


# ============================================================================
# PLOTTING
# ============================================================================

def plot_tracks_uniform_color(
    selected_tracks: List[Dict],
    save_path: Path,
    uniform_color: str,
):
    """Plot all tracks in uniform color (no axes, clean output)."""
    fig, ax = plt.subplots(figsize=(12, 12))

    for info in selected_tracks:
        coords = info['coords']
        ax.plot(coords[:, 0], coords[:, 1], '-',
                color=uniform_color, linewidth=2.0, alpha=0.8)

    ax.set_aspect('equal', adjustable='box')
    ax.axis('off')
    plt.tight_layout(pad=0)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=DEFAULT_SAVE_DPI, bbox_inches='tight', pad_inches=0)
    plt.close(fig)
    print(f"    Saved uniform color: {save_path.name}")


def plot_tracks_state_colored(
    selected_tracks: List[Dict],
    save_path: Path,
    n_components: int = N_COMPONENTS,
):
    """Plot tracks colored by predicted HMM states."""
    fig, ax = plt.subplots(figsize=(12, 12))

    for info in selected_tracks:
        coords = info['coords']
        states = info['states']
        for i, state in enumerate(states):
            color = get_state_color(state + 1, one_based=True)  # 1-based labels
            if i < len(coords) - 1:
                ax.plot(coords[i:i + 2, 0], coords[i:i + 2, 1], '-',
                        color=color, linewidth=2.0, alpha=0.9)

    # Legend
    patches = [Patch(facecolor=get_state_color(i + 1, one_based=True),
                     edgecolor='black', label=f'State {i + 1}', alpha=0.9)
               for i in range(n_components)]
    ax.legend(handles=patches, fontsize=FONT_SIZES['subtitle'], loc='upper right', frameon=True)

    ax.set_aspect('equal', adjustable='box')
    ax.axis('off')
    plt.tight_layout(pad=0)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=DEFAULT_SAVE_DPI, bbox_inches='tight', pad_inches=0)
    plt.close(fig)
    print(f"    Saved state-colored: {save_path.name}")


def save_track_summary(selected_tracks: List[Dict], save_path: Path):
    """Save a summary text file documenting which tracks were selected."""
    save_path.parent.mkdir(parents=True, exist_ok=True)
    with open(save_path, 'w') as f:
        f.write("=" * 80 + "\n")
        f.write("TRACK SELECTION SUMMARY\n")
        f.write("=" * 80 + "\n\n")
        f.write(f"Total tracks selected: {len(selected_tracks)}\n")
        f.write(f"Model: {MODEL_TYPE}, n={N_COMPONENTS}\n\n")

        lengths = [info['metrics']['track_length'] for info in selected_tracks]
        directionalities = [info['metrics']['directionality'] for info in selected_tracks]
        unique_states = [info['n_unique_states'] for info in selected_tracks]
        transitions = [info['n_transitions'] for info in selected_tracks]

        f.write(f"Track length: min={min(lengths)}, max={max(lengths)}, mean={np.mean(lengths):.1f}\n")
        f.write(f"Directionality: min={min(directionalities):.4f}, max={max(directionalities):.4f}\n")
        f.write(f"Unique states: min={min(unique_states)}, max={max(unique_states)}\n")
        f.write(f"State transitions: min={min(transitions)}, max={max(transitions)}\n")
        f.write("=" * 80 + "\n")
    print(f"    Saved summary: {save_path.name}")


# ============================================================================
# MAIN PIPELINE
# ============================================================================

def run_individual_track_visualization():
    """Generate individual track visualizations for each receptor."""
    OUTPUT_FOLDER.mkdir(parents=True, exist_ok=True)

    for receptor, pattern in DATASETS.items():
        print(f"\n{'=' * 60}")
        print(f"  {receptor} receptor")
        print(f"{'=' * 60}")

        # Load HMM model
        model_key = f"leukemia_{receptor.lower()}"
        model_path = MODEL_FOLDER / f"hmm_{model_key}_{MODEL_TYPE}_n{N_COMPONENTS}.json"
        if not model_path.exists():
            print(f"  WARNING: Model not found: {model_path.name}")
            continue
        model = load_hmm_model_json(model_path)
        uniform_color = get_state_color(4, one_based=True)  # State 4 color

        # Discover CSV files
        csv_files = sorted(INPUT_FOLDER.glob(pattern))
        csv_files = [f for f in csv_files if 'features' not in f.name.lower()]
        if not csv_files:
            print(f"  WARNING: No CSV files for pattern {pattern}")
            continue
        print(f"  Found {len(csv_files)} CSV files")

        # Rank files by most interesting area
        file_rankings = []
        for csv_file in tqdm(csv_files[:100], desc="Ranking files", leave=False):
            tracks = process_csv_for_tracks(str(csv_file))
            if not tracks:
                continue
            result = find_interesting_area(tracks, model, grid_size=GRID_SIZE_UM)
            if result is None:
                continue
            file_rankings.append({
                'file': csv_file,
                'score': result['score'],
                'n_tracks': result['n_tracks'],
                'result': result,
            })

        if not file_rankings:
            print("  WARNING: No interesting areas found")
            continue

        file_rankings.sort(key=lambda x: x['score'], reverse=True)

        # Visualize top files
        for file_idx, ranking in enumerate(file_rankings[:TOP_FILES], 1):
            csv_file = ranking['file']
            result = ranking['result']
            selected_tracks = result['tracks']

            safe_name = csv_file.stem.replace(' ', '_').replace('(', '').replace(')', '')
            file_out = OUTPUT_FOLDER / receptor / f"file_{file_idx}_{safe_name}"
            file_out.mkdir(parents=True, exist_ok=True)

            save_track_summary(selected_tracks, file_out / "track_summary.txt")
            plot_tracks_uniform_color(selected_tracks, file_out / "tracks_uniform.svg", uniform_color)
            plot_tracks_state_colored(selected_tracks, file_out / "tracks_state_colored.svg")

        del model
        print(f"  OK: {receptor} complete -> {OUTPUT_FOLDER / receptor}")

    print(f"\nOK: Individual track visualization complete -> {OUTPUT_FOLDER}")


# ============================================================================

if __name__ == '__main__':
    setup_plot_style('paper')
    run_individual_track_visualization()

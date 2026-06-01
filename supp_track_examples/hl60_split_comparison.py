#!/usr/bin/env python3
"""
HL60 Cell Line — Split vs Unsplit Comparison (Six-Panel)
=========================================================

Produces a 2×3 figure comparing HL60 data before and after track
splitting, with HMM state annotation for a representative track.

Layout:
-------
Row 1 - Unsplit data:
  1. Step-length histogram (ALL tracks in HL60 dataset, unsplit)
  2. Track 139467 trajectory, coloured by 4-state HMM
  3. 4-state HMM state-transition network (unsplit model)

Row 2 - Split data:
  4. Step-length histogram (ALL tracks in HL60 dataset, split)
  5. Track 139467 sub-tracks (both tracks shown in SAME field of view),
     coloured by 3-state HMM
  6. 3-state HMM state-transition network (split model)

Key improvements over original:
- State colors from utils/color_config.py
- Histograms show ALL tracks in the HL60 dataset (not just one ROI)
- X-axis auto-scales to data (not fixed at 5 microns)
- Split track visualization shows BOTH tracks in same field of view
- HMM state-transition networks for interpretability

Usage:
    python hl60_split_comparison.py
"""

import sys
import warnings
from pathlib import Path
from typing import List, Optional

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.gridspec as gridspec
import networkx as nx
from scipy import stats

warnings.filterwarnings('ignore')

# ---------------------------------------------------------------------------
# Path setup
# ---------------------------------------------------------------------------
_HERE = Path(__file__).resolve().parent
_RESULTS_ROOT = _HERE.parent
_REPO_ROOT = _RESULTS_ROOT.parent
for _p in (_REPO_ROOT, _RESULTS_ROOT):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

# Import utilities
from utils import (
    setup_plot_style,
    FONT_SIZES,
    DEFAULT_SAVE_DPI,
    get_state_color,
    STATE_COLORS,
    output_track_examples,
)
from utils.track_processing import split_track_by_bad_connections_array as shared_split_track_by_bad_connections_array

# Import config functions from local config module
import importlib.util
_config_spec = importlib.util.spec_from_file_location(
    "local_config", _RESULTS_ROOT / "utils" / "config.py"
)
_local_config = importlib.util.module_from_spec(_config_spec)
_config_spec.loader.exec_module(_local_config)

data_input = _local_config.data_input
deepspt_models = _local_config.deepspt_models
results_base = _local_config.results_base

from pomegranate import HiddenMarkovModel

# ============================================================================
# CONFIGURATION
# ============================================================================

TRACK_ID = 139467
ROI_NUMBER = 2

# HL60 directory structure
_HL60_DIR = Path("Cell lines") / "Cell line - HL60" / "FLT"

# HMM model filenames
MODEL_UNSPLIT_4 = "hmm_cell_lines_flt_step_lengths_n4.json"
MODEL_SPLIT_3 = "hmm_cell_lines_split_step_lengths_n3.json"
MODEL_SPLIT_4 = "hmm_cell_lines_split_step_lengths_n4.json"

N_UNSPLIT = 4
N_SPLIT = 3

# Histogram settings
HIST_BINS = 150  # Increased pixel resolution
HIST_MAX = 0.6   # Fixed max at 0.6 µm

# ============================================================================
# DATA LOADING
# ============================================================================

_COLS = ['Channel Index', 'Frame', 'Track ID', 'Steps',
         'X (nm)', 'Y (nm)', 'Z (nm)', 'Photon Count',
         'Diffusion coeff. (um^2/s)', 'Total Displacement']


def load_csv(csv_path: Path) -> pd.DataFrame:
    """Load HL60 tracking CSV with x/y in µm."""
    df = pd.read_csv(csv_path)
    if len(df.columns) == len(_COLS):
        df.columns = _COLS
    # Normalise column names
    if 'X (nm)' in df.columns:
        df = df.rename(columns={'X (nm)': 'x', 'Y (nm)': 'y',
                                'Track ID': 'particle', 'Frame': 'frame'})
    # Convert nm to µm if needed
    if df['x'].abs().max() > 1000:
        df['x'] /= 1000.0
        df['y'] /= 1000.0
    return df.sort_values(['particle', 'frame']).reset_index(drop=True)


def load_all_cell_line_tracks(data_root: Path, split: bool = False) -> pd.DataFrame:
    """Load ALL tracks from ALL cell line FLT CSVs for dataset-wide histogram.

    This shows the step-length anomaly is present across the entire cell line
    dataset, not just in HL60.
    """
    cell_lines_root = data_root / "Cell lines"
    if not cell_lines_root.exists():
        print(f"[WARN] Cell lines directory not found: {cell_lines_root}")
        return pd.DataFrame()

    pattern = "ROIspotsred_*_split.csv" if split else "ROIspotsred_*.csv"
    all_dfs = []
    for csv_path in sorted(cell_lines_root.glob(f"**/FLT/{pattern}")):
        if not split and '_split' in csv_path.name:
            continue
        try:
            df = load_csv(csv_path)
            df['roi'] = csv_path.stem
            all_dfs.append(df)
        except Exception as e:
            print(f"  [WARN] {csv_path.name}: {e}")

    if not all_dfs:
        return pd.DataFrame()

    combined = pd.concat(all_dfs, ignore_index=True)
    print(f"  {'Split' if split else 'Unsplit'}: {len(all_dfs)} files, "
          f"{combined['particle'].nunique()} tracks from all cell lines")
    return combined


def all_step_lengths(df: pd.DataFrame) -> np.ndarray:
    """Compute all step lengths (µm) across every track in df."""
    sl = []
    for _, g in df.groupby('particle'):
        c = g[['x', 'y']].to_numpy(float)
        if len(c) < 2:
            continue
        d = np.diff(c, axis=0)
        sl.extend(np.sqrt((d ** 2).sum(axis=1)).tolist())
    return np.array(sl)


def get_track(df: pd.DataFrame, tid: int) -> Optional[np.ndarray]:
    """Return (N, 2) coordinates for a single track, or None."""
    sub = df[df['particle'] == tid]
    return sub[['x', 'y']].to_numpy(float) if not sub.empty else None


def split_track_by_bad_connections(track_coords: np.ndarray, 
                                    threshold: float = 0.4) -> List[np.ndarray]:
    """Split a track wherever step length exceeds threshold (in µm)."""
    return shared_split_track_by_bad_connections_array(track_coords, threshold=threshold)


def reconnect_subtracks(sub_tracks: List[np.ndarray], 
                        threshold: float = 0.4) -> List[np.ndarray]:
    """Try to reconnect sub-tracks if their endpoints are within threshold.
    
    Uses temporal and spatial proximity to find best connections.
    Filters out tracks with ≤2 steps (≤3 points).
    """
    if len(sub_tracks) <= 1:
        return sub_tracks
    
    # Sort sub-tracks by first point spatial position (maintain some order)
    sub_tracks.sort(key=lambda track: (track[0, 0], track[0, 1]))
    
    connected_something = True
    iteration = 0
    
    while connected_something and len(sub_tracks) > 1:
        connected_something = False
        iteration += 1
        
        # Try to connect any pair of tracks (not just consecutive ones)
        best_connection = None
        best_distance = float('inf')
        
        for i in range(len(sub_tracks)):
            if connected_something:
                break
                
            for j in range(len(sub_tracks)):
                if i == j:
                    continue
                
                track1 = sub_tracks[i]
                track2 = sub_tracks[j]
                
                # Get endpoints
                last_point_1 = track1[-1]
                first_point_2 = track2[0]
                
                # Check spatial distance between endpoints
                dx = first_point_2[0] - last_point_1[0]
                dy = first_point_2[1] - last_point_1[1]
                distance = np.sqrt(dx**2 + dy**2)
                
                if distance <= threshold:
                    # Keep track of the best connection (smallest distance)
                    if distance < best_distance:
                        best_distance = distance
                        best_connection = (i, j, distance, track1, track2)
        
        # If we found a valid connection, make it
        if best_connection is not None:
            i, j, distance, track1, track2 = best_connection
            
            # Connect the tracks
            connected_track = np.vstack([track1, track2])
            
            # Remove the original tracks (remove higher index first to avoid index shifting)
            indices_to_remove = sorted([i, j], reverse=True)
            for idx in indices_to_remove:
                sub_tracks.pop(idx)
            
            # Add the connected track
            sub_tracks.append(connected_track)
            
            connected_something = True
        
        if iteration > 100:  # Safety check
            break
    
    # Filter out tracks with ≤2 steps (≤3 points)
    final_tracks = [track for track in sub_tracks if len(track) > 3]
    
    return final_tracks


# ============================================================================
# HMM UTILITIES
# ============================================================================

def load_hmm(folder: Path, *candidates: str):
    """Try loading each filename in candidates; return first success or None."""
    if folder is None:
        return None
    for name in candidates:
        path = folder / name
        if path.exists():
            try:
                with open(path) as fh:
                    return HiddenMarkovModel.from_json(fh.read())
            except Exception as exc:
                print(f"  [WARN] Could not load {name}: {exc}")
    print(f"  [WARN] None of the HMM candidates found: {candidates}")
    return None


def viterbi_decode(coords: np.ndarray, model) -> Optional[List[int]]:
    """Viterbi decoding on step lengths; states sorted by mean emission."""
    if model is None or len(coords) < 2:
        return None
    d = np.diff(coords, axis=0)
    sl = np.sqrt((d ** 2).sum(axis=1))
    sl = np.where(sl == 0, 1e-15, sl)
    try:
        raw = model.predict(sl.tolist(), algorithm='viterbi')
        means = [s.distribution.parameters[0]
                 for s in model.states[: len(model.states) - 2]]
        rank_of = {old: new for new, old in enumerate(np.argsort(means))}
        return [rank_of[s] for s in raw[1:] if s in rank_of]
    except Exception as exc:
        print(f"  [WARN] Viterbi failed: {exc}")
        return None


# ============================================================================
# PLOTTING HELPERS - using config colors
# ============================================================================

def get_state_color_0based(state_idx: int) -> str:
    """Return colour for state index (0-based) from config."""
    return get_state_color(state_idx, one_based=False)


def draw_histogram(ax, steps: np.ndarray, title: str) -> None:
    """
    Draw step-length histogram with fixed max at 0.6 µm.
    Normalized so density peak = 1.
    """
    # Filter valid steps
    valid = steps[steps > 0]
    if len(valid) == 0:
        return
    
    # Use fixed max of 0.6 µm
    hist_vals, bin_edges = np.histogram(valid, bins=HIST_BINS, range=(0, HIST_MAX))
    bin_width = bin_edges[1] - bin_edges[0]
    bin_centers = (bin_edges[:-1] + bin_edges[1:]) / 2
    
    # Normalize so peak = 1
    hist_normalized = hist_vals / (np.sum(hist_vals) * bin_width)
    peak_val = np.max(hist_normalized)
    hist_normalized = hist_normalized / peak_val
    
    ax.bar(bin_centers, hist_normalized, width=bin_width,
           color='#4878d0', alpha=0.75, edgecolor='none', label='Histogram')
    
    # KDE overlay, normalized to peak = 1
    try:
        kde = stats.gaussian_kde(valid[valid <= HIST_MAX])
        xs = np.linspace(0, HIST_MAX, 400)
        kde_vals = kde(xs)
        kde_peak = np.max(kde_vals)
        kde_normalized = kde_vals / kde_peak
        ax.plot(xs, kde_normalized, color='#2c4c9c', lw=2, label='KDE')
    except Exception:
        pass
    
    ax.set_xlabel('Step length (µm)', fontsize=FONT_SIZES['label'])
    ax.set_ylabel('Normalized density', fontsize=FONT_SIZES['label'])
    ax.tick_params(labelsize=FONT_SIZES['tick'])
    ax.set_xlim(0, HIST_MAX)
    ax.set_ylim(0, 1.0)
    
    # Adjust x-axis ticks to avoid overlap at 0.0
    xticks = ax.get_xticks()
    # Remove any duplicate 0.0 ticks and keep spacing
    unique_xticks = []
    for tick in xticks:
        if tick >= 0 and tick <= HIST_MAX:
            unique_xticks.append(tick)
    ax.set_xticks(unique_xticks)
    
    # Remove grid
    ax.grid(False)
    
    # Clean style - no grid
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.spines['left'].set_linewidth(1.5)
    ax.spines['bottom'].set_linewidth(1.5)


def draw_track_hmm(ax, tracks: List[np.ndarray], models,
                   n_states: int, title: str, show_both_in_same_fov: bool = True) -> None:
    """
    Draw one or more tracks coloured by HMM state.
    
    Key change: When show_both_in_same_fov=True, both tracks are shown in the
    same field of view but visually separated (offset) for clarity.
    """
    if not tracks:
        ax.text(0.5, 0.5, 'Track not found', ha='center', va='center',
                transform=ax.transAxes, fontsize=FONT_SIZES['label'])
        ax.set_title(title, fontsize=FONT_SIZES['subtitle'], fontweight='bold')
        return

    if isinstance(models, list):
        model_list = models
    else:
        model_list = [models] * len(tracks)

    # Calculate offsets for visual separation if multiple tracks
    if show_both_in_same_fov and len(tracks) > 1:
        # Calculate the bounding box of all tracks
        all_coords = np.vstack(tracks)
        x_range = all_coords[:, 0].max() - all_coords[:, 0].min()
        y_range = all_coords[:, 1].max() - all_coords[:, 1].min()
        
        # Add small horizontal offset between tracks for visual clarity
        # This keeps them in the same FOV but visually distinguishable
        x_offset = x_range * 0.1 if len(tracks) > 1 else 0
    else:
        x_offset = 0

    for track_idx, (coords, mdl) in enumerate(zip(tracks, model_list)):
        # Apply offset for visual separation
        offset = np.array([track_idx * x_offset, 0]) if len(tracks) > 1 else np.array([0, 0])
        coords_offset = coords + offset
        
        states = viterbi_decode(coords, mdl)
        if states is None:
            ax.plot(coords_offset[:, 0], coords_offset[:, 1], 
                    color='#999999', lw=1.2, alpha=0.7)
            continue
        
        n_steps = len(coords) - 1
        s = (states + [states[-1]] * n_steps)[:n_steps]
        
        for i in range(n_steps):
            ax.plot(coords_offset[i:i+2, 0], coords_offset[i:i+2, 1],
                    color=get_state_color_0based(s[i]), lw=1.8, alpha=0.9)
        
        # Start/end markers (no labels)
        ax.scatter(*coords_offset[0], color='green', s=40, zorder=5)
        ax.scatter(*coords_offset[-1], color='red', s=40, zorder=5)
        
   
    # Remove axis labels and ticks
    ax.set_xlabel('')
    ax.set_ylabel('')
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_aspect('equal', adjustable='datalim')
    
    # Auto-scale to data with tight margins
    if len(tracks) > 0 and all(len(t) > 0 for t in tracks):
        all_coords = np.vstack(tracks)
        x_min, y_min = all_coords.min(axis=0)
        x_max, y_max = all_coords.max(axis=0)
        margin = 0.05
        x_range = x_max - x_min
        y_range = y_max - y_min
        ax.set_xlim(x_min - margin * x_range, x_max + margin * x_range)
        ax.set_ylim(y_min - margin * y_range, y_max + margin * y_range)
    
    # Add scalebar (100 nm = 0.1 µm)
    xlim = ax.get_xlim()
    ylim = ax.get_ylim()
    scalebar_length = 0.1  # 100 nm in µm
    scalebar_x = xlim[0] + (xlim[1] - xlim[0]) * 0.05
    scalebar_y = ylim[0] + (ylim[1] - ylim[0]) * 0.05
    
    ax.plot([scalebar_x, scalebar_x + scalebar_length], [scalebar_y, scalebar_y], 
            'k-', lw=2, zorder=10)
    ax.text(scalebar_x + scalebar_length/2, scalebar_y - (ylim[1] - ylim[0]) * 0.03, 
            '100 nm', ha='center', va='top', fontsize=FONT_SIZES['label'], 
            bbox=dict(boxstyle='round,pad=0.3', facecolor='white', alpha=0.8, edgecolor='none'))
    
    # Remove grid
    ax.grid(False)
    
    # Clean style - no grid
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.spines['left'].set_visible(False)
    ax.spines['bottom'].set_visible(False)


def draw_hmm_network(ax, model, n_states: int, title: str) -> None:
    """Draw HMM state-transition network as a directed graph with bidirectional probabilities."""
    ax.axis('off')

    if model is None:
        return

    try:
        means = [s.distribution.parameters[0]
                 for s in model.states[: len(model.states) - 2]]
        order = np.argsort(means)
        rank_of = {old: new for new, old in enumerate(order)}

        dense = model.dense_transition_matrix()
        n_raw = len(model.states) - 2
        trans = np.zeros((n_states, n_states))
        for i in range(n_raw):
            for j in range(n_raw):
                ri, rj = rank_of.get(i), rank_of.get(j)
                if ri is not None and rj is not None:
                    trans[ri, rj] = dense[i, j]

        G = nx.DiGraph()
        G.add_nodes_from(range(n_states))
        for i in range(n_states):
            for j in range(n_states):
                # Skip self-loops (arrows pointing to the node itself)
                if i != j and trans[i, j] > 0.01:
                    G.add_edge(i, j, weight=trans[i, j])

        pos = nx.circular_layout(G)
        node_colors = [get_state_color_0based(i) for i in range(n_states)]
        # Increased node size to 8000
        nx.draw_networkx_nodes(G, pos, ax=ax, node_color=node_colors,
                               node_size=8000, alpha=0.9)
        
        # State names mapping: Slow, Middle, Fast, Anomalous
        state_names = {
            0: 'Slow',
            1: 'Middle',
            2: 'Fast',
            3: 'Anomalous'
        }
        
        # Labels: state name and mean value (multiple lines)
        # Mean values are in µm²/s (diffusion coefficients)
        labels = {}
        for i in range(n_states):
            name = state_names.get(i, f'S{i+1}')
            if i < len(means):
                mean_val = means[order[i]] if i < len(order) else 0
                labels[i] = f'{name}\n{mean_val:.3f}\nµm²/s'
            else:
                labels[i] = f'{name}'
        nx.draw_networkx_labels(G, pos, ax=ax, labels=labels, font_size=20, font_weight='bold')
        
        ew = nx.get_edge_attributes(G, 'weight')
        # Reduced edge curvature to 0.15 for tighter arrows
        # Use arrowstyle to make arrows shorter so they don't overlap nodes
        nx.draw_networkx_edges(
            G, pos, ax=ax,
            width=[26 * v for v in ew.values()],
            alpha=0.7,
            edge_color=[get_state_color_0based(u) for u, v in G.edges()],
            arrows=True, arrowsize=60,
            arrowstyle='-|>',  # Shorter arrow that doesn't penetrate nodes
            connectionstyle='arc3,rad=0.15',
            node_size=8000
        )
        
        # Show edge probability for each arrow (one number per edge)
        edge_labels = {}
        for (u, v), weight in ew.items():
            edge_labels[(u, v)] = f'{weight:.2f}'
        
        # Draw edge labels with custom positioning to avoid overlaps
        for (u, v), label in edge_labels.items():
            pos_u = pos[u]
            pos_v = pos[v]
            # Calculate midpoint
            mid_x = (pos_u[0] + pos_v[0]) / 2
            mid_y = (pos_u[1] + pos_v[1]) / 2
            
            # Offset perpendicular to edge for better visibility
            edge_vec = np.array([pos_v[0] - pos_u[0], pos_v[1] - pos_u[1]])
            edge_len = np.linalg.norm(edge_vec)
            if edge_len > 0:
                # Perpendicular vector
                perp = np.array([-edge_vec[1], edge_vec[0]]) / edge_len
                offset = perp * 0.15
            else:
                offset = np.array([0, 0])
            
            ax.text(mid_x + offset[0], mid_y + offset[1], label, 
                   ha='center', va='center', fontsize=FONT_SIZES['label'],
                   bbox=dict(boxstyle='round,pad=0.4', facecolor='white', 
                            alpha=0.9, edgecolor='none'))
    except Exception as exc:
        pass


# ============================================================================
# DATA PREPARATION
# ============================================================================

def prepare_data(data_root, model_folder):
    """
    Prepare all data needed for the six-panel figure.
    
    Returns dict with:
    - steps_u, steps_s: numpy arrays of all step lengths
    - track_u: unsplit track coordinates
    - split_subtracks: list of split track coordinates
    - model_u4, model_s3: HMM models
    """
    # Load ALL cell line tracks for dataset-wide histograms
    print("Loading ALL unsplit cell line tracks for histogram ...")
    df_u = load_all_cell_line_tracks(data_root, split=False)
    steps_u = all_step_lengths(df_u) if not df_u.empty else np.array([])

    # Load specific track from HL60 ROI 2 for visualisation
    csv_roi2 = data_root / _HL60_DIR / f"ROIspotsred_{ROI_NUMBER}.csv"
    if csv_roi2.exists():
        df_roi2 = load_csv(csv_roi2)
        track_u = get_track(df_roi2, TRACK_ID)
    else:
        track_u = None
        print(f"[WARN] ROI {ROI_NUMBER} CSV not found")

    if track_u is None:
        print(f"[ERROR] Track {TRACK_ID} not found")
        return None

    print(f"  Track {TRACK_ID}: {len(track_u)} points")
    print(f"  Total unsplit steps (all cell lines): {len(steps_u):,}")

    # Split the track by removing large steps (>0.4 µm)
    print(f"\nSplitting track {TRACK_ID} by bad connections (threshold: 0.4 µm)...")
    split_subtracks = split_track_by_bad_connections(track_u, threshold=0.4)
    print(f"  After splitting: {len(split_subtracks)} sub-tracks")
    
    # Try to reconnect sub-tracks
    split_subtracks = reconnect_subtracks(split_subtracks, threshold=0.4)
    print(f"  After reconnection & filtering (>3 points): {len(split_subtracks)} final tracks")
    for i, st in enumerate(split_subtracks):
        n_steps = len(st) - 1
        print(f"    Track {i+1}: {len(st)} points, {n_steps} steps")

    # Load ALL split cell line tracks from _split.csv files for dataset-wide histogram
    print(f"\nLoading ALL split cell line tracks for histogram ...")
    df_s = load_all_cell_line_tracks(data_root, split=True)
    steps_s = all_step_lengths(df_s) if not df_s.empty else np.array([])
    
    if len(steps_s) == 0:
        print(f"  [WARN] No split data found, using split sub-tracks from track {TRACK_ID}")
        split_steps_list = []
        for subtrack in split_subtracks:
            if len(subtrack) > 1:
                d = np.diff(subtrack, axis=0)
                split_steps_list.extend(np.sqrt((d ** 2).sum(axis=1)).tolist())
        steps_s = np.array(split_steps_list) if split_steps_list else steps_u

    print(f"  Total split steps (all cell lines): {len(steps_s):,}")

    # Load HMM models
    repo_model_folder = _REPO_ROOT / 'DeepSPT_GUI' / 'models' / 'hmm'
    mf = model_folder if model_folder and model_folder.exists() else repo_model_folder
    model_u4 = load_hmm(mf, MODEL_UNSPLIT_4, MODEL_SPLIT_4)
    model_s3 = load_hmm(mf, MODEL_SPLIT_3)

    return {
        'steps_u': steps_u,
        'steps_s': steps_s,
        'track_u': track_u,
        'split_subtracks': split_subtracks,
        'model_u4': model_u4,
        'model_s3': model_s3,
    }


def plot_figure(data, out_dir):
    """
    Create the six-panel figure from pre-prepared data.
    """
    steps_u = data['steps_u']
    steps_s = data['steps_s']
    track_u = data['track_u']
    split_subtracks = data['split_subtracks']
    model_u4 = data['model_u4']
    model_s3 = data['model_s3']

    # Build 2x3 figure (6 panels) with reduced vertical spacing
    fig = plt.figure(figsize=(42, 26))
    gs = gridspec.GridSpec(2, 3, figure=fig, hspace=0.25, wspace=0.40)

    ax1 = fig.add_subplot(gs[0, 0])
    ax2 = fig.add_subplot(gs[0, 1])
    ax3 = fig.add_subplot(gs[0, 2])
    ax4 = fig.add_subplot(gs[1, 0])
    ax5 = fig.add_subplot(gs[1, 1])
    ax6 = fig.add_subplot(gs[1, 2])

    # Panel 1 - Unsplit step-length histogram (ALL cell lines)
    draw_histogram(ax1, steps_u, '')

    # Panel 2 - Unsplit track with 4-state HMM colouring
    draw_track_hmm(ax2, [track_u], model_u4, N_UNSPLIT, '')

    # Panel 3 - 4-state HMM transition network (unsplit model)
    draw_hmm_network(ax3, model_u4, N_UNSPLIT, '')

    # Panel 4 - Split step-length histogram (ALL cell lines)
    draw_histogram(ax4, steps_s, '')

    # Panel 5 - Split sub-tracks in SAME field of view
    draw_track_hmm(ax5, split_subtracks, model_s3, N_SPLIT, '',
                   show_both_in_same_fov=True)

    # Panel 6 - 3-state HMM transition network (split model)
    draw_hmm_network(ax6, model_s3, N_SPLIT, '')

    # Remove suptitle
    fig.suptitle('')

    # Save as SVG with rasterization for dense elements
    out_path = out_dir / f'HL60_track{TRACK_ID}_split_comparison.svg'
    fig.savefig(out_path, format='svg', dpi=DEFAULT_SAVE_DPI, bbox_inches='tight')
    plt.close(fig)
    print(f"\nSaved: {out_path}")


# ============================================================================
# MAIN
# ============================================================================



if __name__ == '__main__':
    setup_plot_style('paper')

    # Resolve paths
    
    data_root = data_input()
    model_folder = deepspt_models()
    out_dir = output_track_examples() / "HL60_track_analysis"
 
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"Data root   : {data_root}")
    print(f"Models      : {model_folder}")
    print(f"Output      : {out_dir}")
    print()

    # Prepare all data
    if "data" not in locals() or data is None:
        data = prepare_data(data_root, model_folder)
    else:
        print("Data is already loaded.")

    # Create figure from prepared data
    plot_figure(data, out_dir)

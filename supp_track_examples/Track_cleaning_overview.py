#!/usr/bin/env python3
"""
HL60 Cell Line — Split vs Unsplit Comparison (Six-Panel)
=========================================================
Produces a 2×3 figure comparing HL60 ROI 2 data before and after track
splitting, with HMM state annotation for a representative track.

Layout
------
Row 1 — Unsplit data:
  1. Step-length histogram (all tracks in ROI 2, unsplit CSV)
  2. Track 139467 trajectory, coloured by 4-state HMM (unsplit model)
  3. 4-state HMM state-transition network (unsplit model)

Row 2 — Split data:
  4. Step-length histogram (all tracks in ROI 2, split CSV)
  5. Track 139467 sub-tracks, coloured by 3-state HMM (split model)
  6. 3-state HMM state-transition network (split model)

Data
----
Unsplit CSV : ``<data_input>/Cell lines/Cell line - HL60/FLT/ROIspotsred_2.csv``
Split CSV   : ``<data_input>/Cell lines/Cell line - HL60/FLT/ROIspotsred_2_split.csv``
Models      : resolved from ``deepspt_models`` path in config.yaml

Usage::

    python analyze_hl60_track_139467.py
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
from pomegranate import HiddenMarkovModel

warnings.filterwarnings('ignore')

# ---------------------------------------------------------------------------
# Path setup – self-contained thesis folder
# ---------------------------------------------------------------------------
_HERE   = Path(__file__).resolve().parent
_ROOT   = _HERE.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from utils import (
    setup_plot_style,
    FONT_SIZES,
    DEFAULT_SAVE_DPI,
    get_state_color,
)
from utils.config import data_input, deepspt_models, output_track_examples
from utils.track_processing import split_track_by_bad_connections_array as shared_split_track_by_bad_connections_array

# ============================================================================
# CONFIGURATION
# ============================================================================

TRACK_ID   = 139467
ROI_NUMBER = 2

# Paths inside data_input
_HL60_DIR = Path("Cell lines") / "Cell line - HL60" / "FLT"
CSV_UNSPLIT = _HL60_DIR / f"ROIspotsred_{ROI_NUMBER}.csv"
CSV_SPLIT   = _HL60_DIR / f"ROIspotsred_{ROI_NUMBER}_split.csv"

# HMM model filenames (inside deepspt_models folder)
# NOTE: adjust these names to match your actual saved model files.
# Prefer diffusion-speed-trained cell-line models; fall back to step-length models.
MODEL_CELLLINE_DIFFUSION_4 = "hmm_cell_lines_split_diffusion_speeds_n4.json"
MODEL_CELLLINE_DIFFUSION_3 = "hmm_cell_lines_split_diffusion_speeds_n3.json"
MODEL_UNSPLIT_4 = "hmm_cell_lines_flt_step_lengths_n4.json"   # legacy 4-state, unsplit
MODEL_SPLIT_3   = "hmm_cell_lines_split_step_lengths_n3.json" # 3-state, split
MODEL_SPLIT_4   = "hmm_cell_lines_split_step_lengths_n4.json" # 4-state fallback

N_UNSPLIT = 4  # states in unsplit model
N_SPLIT   = 3  # states in split model

# Histograms auto-scale to data (not fixed at 5µm)
HIST_BINS   = 60
HIST_MAX    = 0.6

# ============================================================================
# DATA LOADING
# ============================================================================

_COLS = ['Channel Index', 'Frame', 'Track ID', 'Steps',
         'X (nm)', 'Y (nm)', 'Z (nm)', 'Photon Count',
         'Diffusion coeff. (um^2/s)', 'Total Displacement']


def load_csv(csv_path: Path) -> pd.DataFrame:
    """Load HL60 tracking CSV → standardised DataFrame with x/y in µm."""
    df = pd.read_csv(csv_path)
    if len(df.columns) == len(_COLS):
        df.columns = _COLS
    # Normalise column names
    if 'X (nm)' in df.columns:
        df = df.rename(columns={'X (nm)': 'x', 'Y (nm)': 'y',
                                'Track ID': 'particle', 'Frame': 'frame'})
    if df['x'].abs().max() > 1000:
        df['x'] /= 1000.0
        df['y'] /= 1000.0
    return df.sort_values(['particle', 'frame']).reset_index(drop=True)


def load_all_cell_line_tracks(data_root: Path, split: bool = False) -> pd.DataFrame:
    """Load ALL step-length data from ALL cell line CSVs.

    The histogram is computed across the entire cell-line dataset so that
    the anomaly is visible beyond the HL60 cohort.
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
    print(f"  {'Split' if split else 'Unsplit'} – {len(all_dfs)} files, "
          f"{combined['particle'].nunique()} tracks from all cell lines")
    return combined


def all_step_lengths(df: pd.DataFrame) -> np.ndarray:
    """Compute all step lengths (µm) across every track in *df*."""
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


def find_split_subtracks(
    df_split: pd.DataFrame,
    original_coords: np.ndarray,
    padding_um: float = 0.5,
) -> List[np.ndarray]:
    """
    Find sub-tracks in *df_split* that lie within the bounding box of
    *original_coords* (extended by *padding_um*).  Returns a list of
    (N_i, 2) arrays, one per matching sub-track.
    """
    xmin, xmax = original_coords[:, 0].min(), original_coords[:, 0].max()
    ymin, ymax = original_coords[:, 1].min(), original_coords[:, 1].max()
    xmin -= padding_um; xmax += padding_um
    ymin -= padding_um; ymax += padding_um

    results = []
    for tid, g in df_split.groupby('particle'):
        c = g[['x', 'y']].to_numpy(float)
        # A sub-track qualifies if ALL its points lie within the bounding box
        if (np.all(c[:, 0] >= xmin) and np.all(c[:, 0] <= xmax) and
                np.all(c[:, 1] >= ymin) and np.all(c[:, 1] <= ymax)):
            results.append(c)
    return results


def split_track_by_bad_connections(track_coords: np.ndarray,
                                   threshold: float = 0.4) -> List[np.ndarray]:
    """Split a track wherever step length exceeds threshold (µm)."""
    return shared_split_track_by_bad_connections_array(track_coords, threshold=threshold)


def reconnect_subtracks(sub_tracks: List[np.ndarray],
                        threshold: float = 0.4) -> List[np.ndarray]:
    """Reconnect nearby sub-tracks and drop very short fragments."""
    if len(sub_tracks) <= 1:
        return sub_tracks

    sub_tracks = [t for t in sub_tracks if len(t) > 1]
    sub_tracks.sort(key=lambda track: (track[0, 0], track[0, 1]))

    connected_something = True
    iteration = 0
    while connected_something and len(sub_tracks) > 1:
        connected_something = False
        iteration += 1

        best_connection = None
        best_distance = float('inf')

        for i in range(len(sub_tracks)):
            for j in range(len(sub_tracks)):
                if i == j:
                    continue

                track1 = sub_tracks[i]
                track2 = sub_tracks[j]

                last_point_1 = track1[-1]
                first_point_2 = track2[0]

                dx = first_point_2[0] - last_point_1[0]
                dy = first_point_2[1] - last_point_1[1]
                distance = np.sqrt(dx**2 + dy**2)

                if distance <= threshold and distance < best_distance:
                    best_distance = distance
                    best_connection = (i, j, track1, track2)

        if best_connection is not None:
            i, j, track1, track2 = best_connection
            connected_track = np.vstack([track1, track2])

            for idx in sorted([i, j], reverse=True):
                sub_tracks.pop(idx)
            sub_tracks.append(connected_track)
            connected_something = True

        if iteration > 100:
            break

    return [track for track in sub_tracks if len(track) > 3]


def split_track_for_visualisation(track_coords: np.ndarray,
                                  threshold: float = 0.4) -> List[np.ndarray]:
    """Create split sub-tracks with a fallback that guarantees two visible tracks."""
    split_subtracks = split_track_by_bad_connections(track_coords, threshold=threshold)
    split_subtracks = reconnect_subtracks(split_subtracks, threshold=threshold)

    # If splitting did not produce multiple tracks, split at the largest jump for display.
    if len(split_subtracks) < 2 and len(track_coords) >= 6:
        d = np.diff(track_coords, axis=0)
        sl = np.sqrt((d ** 2).sum(axis=1))
        split_idx = int(np.argmax(sl)) + 1
        if 2 <= split_idx <= len(track_coords) - 2:
            fallback = [track_coords[:split_idx], track_coords[split_idx:]]
            split_subtracks = [t for t in fallback if len(t) > 3]

    return split_subtracks if split_subtracks else [track_coords]


# ============================================================================
# HMM UTILITIES
# ============================================================================

def load_hmm(folder: Path, *candidates: str):
    """Try loading each filename in *candidates*; return first success or None."""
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
    print(f"  [WARN] None of the HMM candidates found in {folder}: {candidates}")
    return None


def viterbi_decode(coords: np.ndarray, model) -> Optional[List[int]]:
    """Viterbi decoding on step lengths; states sorted by mean emission."""
    if model is None or len(coords) < 2:
        return None
    d   = np.diff(coords, axis=0)
    sl  = np.sqrt((d ** 2).sum(axis=1))
    sl  = np.where(sl == 0, 1e-15, sl)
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
# PLOTTING HELPERS
# ============================================================================

def _sc(state_idx: int) -> str:
    """Return colour string for state index (0-based) from config."""
    return get_state_color(state_idx, one_based=False)


def _draw_histogram(ax, steps: np.ndarray, title: str) -> None:
    """Draw step-length histogram with AUTO-SCALED x-axis."""
    valid = steps[steps > 0]
    if len(valid) == 0:
        ax.text(0.5, 0.5, 'No data', ha='center', va='center',
                transform=ax.transAxes, fontsize=FONT_SIZES['label'])
        return
    
    
    ax.hist(valid, bins=HIST_BINS, range=(0, HIST_MAX),
            density=True, color='#4878d0', alpha=0.75, edgecolor='none')
    try:
        kde = stats.gaussian_kde(valid[valid <= HIST_MAX])
        xs  = np.linspace(0, HIST_MAX, 400)
        ax.plot(xs, kde(xs), color='#2c4c9c', lw=2)
    except Exception:
        pass
    med = np.median(valid)
    ax.axvline(med, color='k', lw=1.2, ls='--',
               label=f'median = {med:.3f} µm')
    ax.set_xlabel('Step length (µm)', fontsize=FONT_SIZES['label'])
    ax.set_ylabel('Density',          fontsize=FONT_SIZES['label'])
    ax.set_title(title, fontsize=FONT_SIZES['subtitle'], fontweight='bold')
    ax.tick_params(labelsize=FONT_SIZES['tick'])
    ax.legend(fontsize=FONT_SIZES['legend'])
    ax.set_xlim(0, HIST_MAX)
    ax.grid(False)
    # Clean style
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.spines['left'].set_linewidth(1.5)
    ax.spines['bottom'].set_linewidth(1.5)


def _add_panel_label(ax, label: str) -> None:
    ax.text(0.0, 1.02, label, transform=ax.transAxes,
            ha='left', va='bottom', fontsize=FONT_SIZES['title'], fontweight='bold')


def _draw_track_hmm(ax, tracks: List[np.ndarray], models,
                    n_states: int, title: str, show_both_in_same_fov: bool = True) -> None:
    """Draw one or more tracks coloured by HMM state.
    
    When show_both_in_same_fov=True, multiple tracks are shown in the same
    field of view with a small offset for visual separation.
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
        all_coords = np.vstack(tracks)
        x_range = all_coords[:, 0].max() - all_coords[:, 0].min()
        x_offset = x_range * 0.1
    else:
        x_offset = 0

    for track_idx, (coords, mdl) in enumerate(zip(tracks, model_list)):
        # Apply offset for visual separation
        offset = np.array([track_idx * x_offset, 0]) if len(tracks) > 1 else np.array([0, 0])
        coords_offset = coords + offset
        
        states = viterbi_decode(coords, mdl)
        if states is None:
            ax.plot(coords_offset[:, 0], coords_offset[:, 1], color='#999999', lw=1.2, alpha=0.7)
            continue
        n_steps = len(coords) - 1
        s = (states + [states[-1]] * n_steps)[:n_steps]
        for i in range(n_steps):
            ax.plot(coords_offset[i:i+2, 0], coords_offset[i:i+2, 1],
                    color=_sc(s[i]), lw=1.8, alpha=0.9)
        ax.scatter(*coords_offset[0],  color='green', s=40, zorder=5)
        ax.scatter(*coords_offset[-1], color='red',   s=40, zorder=5)
        
    patches = [mpatches.Patch(color=_sc(i), label=f'State {i+1}')
               for i in range(n_states)]
    legend_fontsize = max(8, FONT_SIZES['legend'] - 2)
    ax.legend(handles=patches, fontsize=legend_fontsize, loc='best')
    ax.set_xlabel('')
    ax.set_ylabel('')
    ax.set_title(title,      fontsize=FONT_SIZES['subtitle'], fontweight='bold')
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_aspect('equal', adjustable='datalim')
    ax.grid(False)

    if len(tracks) > 0 and all(len(t) > 0 for t in tracks):
        all_coords = np.vstack(tracks)
        x_min, y_min = all_coords.min(axis=0)
        x_max, y_max = all_coords.max(axis=0)
        margin = 0.18
        x_range = max(x_max - x_min, 1e-9)
        y_range = max(y_max - y_min, 1e-9)
        ax.set_xlim(x_min - margin * x_range, x_max + margin * x_range)
        ax.set_ylim(y_min - margin * y_range, y_max + margin * y_range)

        # Add scalebar: 100 nm = 0.1 µm
        xlim = ax.get_xlim()
        ylim = ax.get_ylim()
        scalebar_length = 0.1
        scalebar_x = xlim[0] + (xlim[1] - xlim[0]) * 0.05
        scalebar_y = ylim[0] + (ylim[1] - ylim[0]) * 0.05
        ax.plot([scalebar_x, scalebar_x + scalebar_length], [scalebar_y, scalebar_y],
            'k-', lw=2, zorder=10)
        ax.text(scalebar_x + scalebar_length / 2,
            scalebar_y - (ylim[1] - ylim[0]) * 0.03,
            '100 nm',
            ha='center', va='top', fontsize=FONT_SIZES['label'],
            bbox=dict(boxstyle='round,pad=0.3', facecolor='white', alpha=0.8, edgecolor='none'))

    # Clean style
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.spines['left'].set_visible(False)
    ax.spines['bottom'].set_visible(False)


def _draw_hmm_network(ax, model, n_states: int, title: str) -> None:
    """Draw HMM state-transition network as a directed graph."""
    ax.set_title(title, fontsize=FONT_SIZES['subtitle'], fontweight='bold')
    ax.axis('off')

    if model is None:
        ax.text(0.5, 0.5, 'HMM unavailable', ha='center', va='center',
                transform=ax.transAxes, fontsize=FONT_SIZES['label'])
        return

    try:
        means = [s.distribution.parameters[0]
                 for s in model.states[: len(model.states) - 2]]
        order   = np.argsort(means)
        rank_of = {old: new for new, old in enumerate(order)}
        state_names = ['Slow', 'Interm.', 'Fast', 'Anomalous'][:n_states]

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
                if i != j and trans[i, j] > 0.03:
                    G.add_edge(i, j, weight=trans[i, j])

        pos = nx.circular_layout(G)
        node_colors = [_sc(i) for i in range(n_states)]
        NODE_SIZE = 2100
        nx.draw_networkx_nodes(G, pos, ax=ax, node_color=node_colors,
                               node_size=NODE_SIZE, alpha=0.95)
        # Show numeric diffusion value with units (micrometer squared per second)
        labels = {i: f'{state_names[i]}\n{means[order[i]]:.3f} µm^2/s' for i in range(n_states)}
        nx.draw_networkx_labels(
            G, pos, ax=ax, labels=labels,
            font_size=max(7, FONT_SIZES['annotation'] - 1),
            clip_on=False,
        )
        ew = nx.get_edge_attributes(G, 'weight')
        nx.draw_networkx_edges(
            G, pos, ax=ax,
            width=[12 * v for v in ew.values()],
            alpha=0.88,
            edge_color=[_sc(u) for u, v in G.edges()],
            arrows=True, arrowsize=24,
            arrowstyle='-|>',
            connectionstyle='arc3,rad=0.15',
            node_size=NODE_SIZE,
        )

        # Draw all edge labels so the transition probabilities are visible.
        for (u, v), weight in ew.items():
            pos_u = pos[u]
            pos_v = pos[v]
            mid_x = (pos_u[0] + pos_v[0]) / 2
            mid_y = (pos_u[1] + pos_v[1]) / 2

            edge_vec = np.array([pos_v[0] - pos_u[0], pos_v[1] - pos_u[1]])
            edge_len = np.linalg.norm(edge_vec)
            if edge_len > 0:
                perp = np.array([-edge_vec[1], edge_vec[0]]) / edge_len
                sign = 1 if (u + v) % 2 == 0 else -1
                offset = perp * 0.14 * sign
            else:
                offset = np.array([0.0, 0.0])

            ax.text(mid_x + offset[0], mid_y + offset[1], f'{weight:.2f}',
                ha='center', va='center', fontsize=max(5, FONT_SIZES['tick'] - 3),
                clip_on=False,
                bbox=dict(boxstyle='round,pad=0.20', facecolor='white',
                      alpha=0.9, edgecolor='none'))

        if len(pos) > 0:
            coords = np.array(list(pos.values()))
            x_min, y_min = coords.min(axis=0)
            x_max, y_max = coords.max(axis=0)
            pad = 0.58
            ax.set_xlim(x_min - pad, x_max + pad)
            ax.set_ylim(y_min - pad, y_max + pad)
            ax.set_aspect('equal', adjustable='box')

        ax.grid(False)
    except Exception as exc:
        ax.text(0.5, 0.5, f'Network error:\n{exc}', ha='center', va='center',
                transform=ax.transAxes, fontsize=FONT_SIZES['annotation'])


# ============================================================================
# MAIN
# ============================================================================

def main() -> None:
    setup_plot_style('paper')

    # --- Resolve paths ---
    try:
        data_root = data_input()
    except Exception as exc:
        print(f"[ERROR] Could not resolve data_input: {exc}")
        return

    try:
        model_folder = deepspt_models()
    except Exception as exc:
        print(f"[WARN] Could not resolve deepspt_models: {exc}")
        model_folder = None

    # Also try the in-repo model folder as a fallback
    repo_model_folder = _ROOT / 'DeepSPT_GUI' / 'models' / 'hmm'


    # Prefer the configured thesis outputs; fall back to an in-repo results/ tree.
    try:
        out_dir = output_track_examples() / "HL60_track_analysis"
    except Exception:
        try:
            # Try resolving via get_output_path as a secondary route.
            from utils.config import get_output_path
            out_dir = get_output_path('track_examples') / "HL60_track_analysis"
        except Exception:
            out_dir = _ROOT / "results" / "Track_Examples" / "HL60_track_analysis"

    out_dir.mkdir(parents=True, exist_ok=True)

    csv_unsplit = data_root / CSV_UNSPLIT
    print(f"Unsplit CSV : {csv_unsplit}  (exists: {csv_unsplit.exists()})")
    print(f"Split CSV   : {data_root / CSV_SPLIT}   (used for histogram when available)")
    print(f"Models      : {model_folder}")
    print(f"Output      : {out_dir}")
    print()

    # --- Load ALL cell line data for histogram (show anomaly is dataset-wide) ---
    print("Loading ALL unsplit cell line tracks for histogram …")
    df_all_u = load_all_cell_line_tracks(data_root, split=False)
    steps_u  = all_step_lengths(df_all_u) if not df_all_u.empty else np.array([])

    print("Loading ALL split cell line tracks for histogram …")
    df_all_s = load_all_cell_line_tracks(data_root, split=True)
    steps_s  = all_step_lengths(df_all_s) if not df_all_s.empty else np.array([])

    # --- Load specific HL60 ROI 2 for track visualisation ---
    if not csv_unsplit.exists():
        print(f"[ERROR] Unsplit CSV not found: {csv_unsplit}")
        return

    print(f"\nLoading HL60 ROI {ROI_NUMBER} for track visualisation …")
    df_u   = load_csv(csv_unsplit)
    track_u = get_track(df_u, TRACK_ID)

    if track_u is None:
        avail = sorted(df_u['particle'].unique())[:10]
        print(f"[ERROR] Track {TRACK_ID} not found. Available IDs (first 10): {avail}")
        return
    print(f"  Track {TRACK_ID}: {len(track_u)} points")

    # --- Split the selected track directly to guarantee both sub-tracks are shown ---
    split_subtracks = split_track_for_visualisation(track_u, threshold=0.4)
    print(f"  Split sub-tracks for track {TRACK_ID}: {len(split_subtracks)}")
    for idx, st in enumerate(split_subtracks, start=1):
        print(f"    Sub-track {idx}: {len(st)} points, {len(st) - 1} steps")

    if len(steps_s) == 0:
        print("  [WARN] No split dataset found for histogram; using unsplit step lengths.")
        steps_s = steps_u

    # --- Load HMM models ---
    def _try_folder(folder):
        if folder is None:
            return None
        return folder if Path(folder).exists() else None

    mf_u = _try_folder(model_folder) or repo_model_folder
    mf_s = _try_folder(model_folder) or repo_model_folder

    # Prefer the cell-line diffusion-speed models; fall back to split/unsplit step-length models.
    model_u4 = load_hmm(mf_u, MODEL_CELLLINE_DIFFUSION_4, MODEL_SPLIT_4, MODEL_UNSPLIT_4)
    model_s3 = load_hmm(mf_s, MODEL_CELLLINE_DIFFUSION_3, MODEL_SPLIT_3)

    # --- Build 6-panel figure ---
    fig = plt.figure(figsize=(24, 14))
    gs  = gridspec.GridSpec(2, 3, figure=fig, hspace=0.55, wspace=0.42)

    ax1 = fig.add_subplot(gs[0, 0])
    ax2 = fig.add_subplot(gs[0, 1])
    ax3 = fig.add_subplot(gs[0, 2])
    ax4 = fig.add_subplot(gs[1, 0])
    ax5 = fig.add_subplot(gs[1, 1])
    ax6 = fig.add_subplot(gs[1, 2])

    # Panel 1 – Unsplit step-length histogram (ALL cell lines)
    _draw_histogram(ax1, steps_u,
                    f'')
    _add_panel_label(ax1, 'A')

    # Panel 2 – Unsplit track, 4-state HMM colouring
    _draw_track_hmm(ax2, [track_u], model_u4, N_UNSPLIT,
                    f'')
    _add_panel_label(ax2, 'B')

    # Panel 3 – 4-state HMM transition network (unsplit model)
    _draw_hmm_network(ax3, model_u4, N_UNSPLIT,
                      '')
    _add_panel_label(ax3, 'C')

    # Panel 4 – Split step-length histogram (ALL cell lines)
    _draw_histogram(ax4, steps_s,
                    f'')
    _add_panel_label(ax4, 'D')

    # Panel 5 – Split sub-tracks, 3-state HMM colouring (show both in same FOV)
    _draw_track_hmm(ax5, split_subtracks, model_s3, N_SPLIT,
                    '',
                    show_both_in_same_fov=True)
    _add_panel_label(ax5, 'E')

    # Panel 6 – 3-state HMM transition network (split model)
    _draw_hmm_network(ax6, model_s3, N_SPLIT,
                      '')
    _add_panel_label(ax6, 'F')

    out_path = out_dir / f'HL60_roi{ROI_NUMBER}_track{TRACK_ID}_split_comparison.svg'
    fig.savefig(out_path, format='svg', dpi=DEFAULT_SAVE_DPI, bbox_inches='tight')
    plt.close(fig)
    print(f"\nSaved: {out_path}")


if __name__ == '__main__':
    main()

"""
HMM Model Training & Visualisation
====================================
Train Hidden-Markov Models (pomegranate) on step-length sequences from
tracking data, save models as JSON, and produce network-graph
visualisations of state transitions.

Usage::

    python hmm_training.py
"""

import re
import sys
import json
import pickle
import warnings
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import networkx as nx
import seaborn as sns
from tqdm import tqdm
from pomegranate import (
    HiddenMarkovModel, NormalDistribution,
    GeneralMixtureModel,
)

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from utils import setup_plot_style, DEFAULT_SAVE_DPI, FONT_SIZES
from utils.color_config import STATE_COLORS, get_state_color
from utils.config import data_input, deepspt_models, output_hmm_models_viz
from thesis.utils.visualization import setup_plot_style, FONT_SIZES

warnings.filterwarnings('ignore')

# ============================================================================
# PATHS  (automatically resolved from config.yaml or environment)
# ============================================================================
INPUT_FOLDER  = data_input()
MODEL_FOLDER  = deepspt_models()
VIZ_OUTPUT    = output_hmm_models_viz()

# ============================================================================
# DATASET CONFIGS
# ============================================================================
DATASETS = {
    'cell_lines_split_flt': {
        'pattern': "Cell lines/**/FLT/*_split.csv",
        'description': 'Cell Lines Split FLT receptor',
        'has_header': True,
    },
    'leukemia_flt': {
        'pattern': "Leukemia/**/FLT/ROIspotsred_*.csv",
        'description': 'Leukemia FLT receptor',
    },
}

COMPONENT_CONFIGS = [3, 4]
FRAMERATE_HZ = 33.3


# ============================================================================
# TRACK & SEQUENCE BUILDING  (mirrors hmm_state_distributions.py)
# ============================================================================

def process_csv_for_tracks(csv_path: str) -> list:
    """Return list of (N, 2) arrays from a single tracking CSV."""
    fp = Path(csv_path).resolve()
    tracks = []
    try:
        path_lower = str(fp).lower()
        if 'leukemia' in path_lower or 'cell lines' in path_lower:
            cols = ['Channel Index', 'Frame', 'Track ID', 'Steps',
                    'X (nm)', 'Y (nm)', 'Z (nm)', 'Photon Count',
                    'Diffusion coeff. (um^2/s)', 'Total Displacement']
            df = pd.read_csv(fp); df.columns = cols
            df = df.rename(columns={'X (nm)': 'x', 'Y (nm)': 'y',
                                    'Track ID': 'particle', 'Frame': 'frame'})
            df['x'] /= 1000; df['y'] /= 1000
        else:
            df = pd.read_csv(fp)
            remap = {}
            if 'Track ID' in df.columns: remap['Track ID'] = 'particle'
            if 'Frame' in df.columns: remap['Frame'] = 'frame'
            if 'X (nm)' in df.columns: remap.update({'X (nm)': 'x', 'Y (nm)': 'y'})
            df = df.rename(columns=remap)

        if 'frame' not in df.columns:
            df['frame'] = df.groupby('particle').cumcount()
        if not {'particle', 'x', 'y'}.issubset(df.columns):
            return []
        df = df.sort_values(['particle', 'frame']).reset_index(drop=True)
        for _, g in df.groupby('particle'):
            c = g[['x', 'y']].to_numpy(float)
            if c.shape[0] >= 3:
                tracks.append(c)
    except Exception:
        pass
    return tracks

# deepSPT uses step length HMMs, but in the paper we convert to diffusion speed
def build_step_length_sequences(tracks: list) -> list:
    seqs = []
    for t in tracks:
        d = np.diff(t, axis=0)
        sl = np.sqrt((d ** 2).sum(axis=1))
        if len(sl):
            seqs.append(sl.tolist())
    return seqs


# ============================================================================
# TRAINING
# ============================================================================

def train_hmm(sequences: list, n_components: int, name: str = 'hmm',
              random_state: int = 0) -> 'HiddenMarkovModel':
    """Fit a left-to-right HMM with *n_components* Gaussian states."""
    model = HiddenMarkovModel.from_samples(
        NormalDistribution, n_components=n_components,
        X=[np.array(s).reshape(-1, 1) for s in sequences],
        name=name, verbose=True,
        random_state=random_state,
        n_jobs=12,
        max_iterations=100,
    )
    model.bake()
    return model


def save_model_json(model, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, 'w') as fh:
        fh.write(model.to_json())
    print(f"  Saved model -> {path.name}")


# ============================================================================
# VISUALISATION
# ============================================================================

def load_hmm_json(path: Path):
    with open(path, 'r') as fh:
        return json.load(fh)


def extract_model_info(model_json: dict):
    """Parse pomegranate JSON into states and transitions (original format)."""
    states = []
    transitions = []

    # Extract emission states (exclude start/end)
    emission_states = [s for s in model_json['states'] if s['distribution'] is not None]

    for edge in model_json['edges']:
        from_idx, to_idx, prob, _, _ = edge
        from_name = model_json['states'][from_idx].get('name', '')
        to_name = model_json['states'][to_idx].get('name', '')

        if from_idx == model_json.get('start_index'):
            from_name = 'START'
        if from_idx == model_json.get('end_index'):
            from_name = 'END'
        if to_idx == model_json.get('start_index'):
            to_name = 'START'
        if to_idx == model_json.get('end_index'):
            to_name = 'END'

        if prob > 1e-6:
            transitions.append({
                'from': from_name, 'to': to_name, 'probability': prob,
            })

    for i, s in enumerate(emission_states):
        dist = s.get('distribution', {})
        if dist and dist.get('name') == 'NormalDistribution':
            mean, std = dist['parameters']
            states.append({
                'name': s['name'], 'index': i,
                'mean': mean, 'std': std, 'type': 'emission',
            })

    params = {'n_states': len(emission_states)}
    return states, transitions, params


def sort_states_by_mean(states, transitions):
    """Sort emission states ascending by mean -> s0=slowest.  Returns
    (sorted_states, updated_transitions) with names remapped to s0,s1,..."""
    emission = [s for s in states if s.get('type') == 'emission']
    others   = [s for s in states if s.get('type') != 'emission']
    if not emission:
        return states, transitions

    emission_sorted = sorted(emission, key=lambda x: x['mean'])

    old_to_new = {}
    for i, s in enumerate(emission_sorted):
        old_to_new[s['name']] = f"s{i}"
        s['original_name'] = s['name']
        s['name'] = f"s{i}"
        s['sorted_index'] = i

    updated = []
    for t in transitions:
        ut = t.copy()
        if t['from'] in old_to_new:
            ut['from'] = old_to_new[t['from']]
        if t['to'] in old_to_new:
            ut['to'] = old_to_new[t['to']]
        updated.append(ut)

    return emission_sorted + others, updated


def create_hmm_graph(states, transitions):
    """Build a directed graph containing only emission states."""
    G = nx.DiGraph()
    for s in states:
        if s.get('type') == 'emission':
            G.add_node(s['name'], **{k: v for k, v in s.items()})

    for t in transitions:
        if t['from'] in G.nodes() and t['to'] in G.nodes():
            G.add_edge(t['from'], t['to'], probability=t['probability'],
                       weight=t['probability'])
    return G


def load_state_frequencies(model_stem: str) -> Optional[Dict[str, float]]:
    """Try to load cached state predictions and compute frequencies."""
    # Try the predictions cache folder next to VIZ_OUTPUT
    cache_dirs = [
        VIZ_OUTPUT.parent / "predictions_cache",
        VIZ_OUTPUT / "predictions_cache",
        Path(__file__).parent.parent / "comparative_analysis" / "predictions_cache",
    ]
    # Derive identifiers from model stem, e.g. hmm_cell_lines_split_step_lengths_n3
    parts = model_stem.split('_')
    for cache_dir in cache_dirs:
        if not cache_dir.exists():
            continue
        # Try exact match first
        for pkl in cache_dir.glob("predictions_*.pkl"):
            try:
                with open(pkl, 'rb') as f:
                    preds = pickle.load(f)
                if preds is not None and len(preds) > 0:
                    # Parse n_components from model stem
                    n_comp = int(parts[-1].replace('n', ''))
                    counts = np.bincount(preds, minlength=n_comp)
                    total = len(preds)
                    freqs = {}
                    for i in range(n_comp):
                        freqs[f"s{i}"] = (counts[i] / total) * 100
                    return freqs
            except Exception:
                continue
    return None


def plot_hmm_network(
    G: nx.DiGraph,
    title: str,
    save_path: Path,
    state_frequencies: Optional[Dict[str, float]] = None,
    model_type: Optional[str] = None,
    node_size_scale: float = 1.0,
    font_size_scale: float = 1.0,
):
    """Draw the HMM network matching the original visualization style:
    - Corner-positioned states
    - Bidirectional edges (green/crimson), unidirectional (steelblue)
    - Filtered edges (>0.01 threshold, no self-loops)
    - State-frequency-based node sizing
    - Unit conversion (nmâ†’Âµm for step_lengths)
    - Coloured label boxes
    """
    setup_plot_style('paper')
    fig, ax = plt.subplots(figsize=(12, 8))

    emission_nodes = list(G.nodes())
    n = len(emission_nodes)
    if n == 0:
        ax.text(0.5, 0.5, "No emission states found", ha='center', va='center')
        ax.set_title(title, fontsize=FONT_SIZES['annotation'], fontweight='bold'); ax.axis('off')
        fig.savefig(save_path, dpi=DEFAULT_SAVE_DPI, bbox_inches='tight')
        plt.close(fig); return

    # ---------- corner layout ----------
    if n == 1:
        pos = {emission_nodes[0]: (0.5, 0.5)}
    elif n == 2:
        pos = {emission_nodes[0]: (0.2, 0.8), emission_nodes[1]: (0.8, 0.2)}
    elif n == 3:
        pos = {emission_nodes[0]: (0.2, 0.8), emission_nodes[1]: (0.8, 0.8),
               emission_nodes[2]: (0.5, 0.2)}
    elif n == 4:
        pos = {emission_nodes[0]: (0.2, 0.8), emission_nodes[1]: (0.8, 0.8),
               emission_nodes[2]: (0.2, 0.2), emission_nodes[3]: (0.8, 0.2)}
    else:
        angles = np.linspace(0, 2 * np.pi, n, endpoint=False)
        pos = {nd: (0.5 + 0.3 * np.cos(a), 0.5 + 0.3 * np.sin(a))
               for nd, a in zip(emission_nodes, angles)}

    # ---------- filter edges (>0.01, no self-loops) ----------
    filtered_edges = [(u, v) for u, v in G.edges()
                      if G[u][v]['probability'] > 0.01 and u != v]

    # ---------- node colours ----------
    node_colors = []
    for nd in emission_nodes:
        match = re.search(r'\d+', str(nd))
        idx = int(match.group()) if match else 0
        node_colors.append(get_state_color(idx))

    # ---------- node sizes (frequency-proportional) ----------
    base = 200 * node_size_scale
    extra = 1800 * node_size_scale
    node_freqs = []
    if state_frequencies:
        for nd in emission_nodes:
            f = state_frequencies.get(nd, 0)
            if f == 0 and nd.startswith('s') and nd[1:].isdigit():
                f = state_frequencies.get(f"State {nd[1:]}", 0)
            node_freqs.append(f)
        mx = max(node_freqs) if node_freqs else 0
        if mx > 0:
            node_sizes = [base + (fr / mx) * extra for fr in node_freqs]
        else:
            node_sizes = [500 * node_size_scale] * n
    else:
        node_sizes = [500 * node_size_scale] * n
        node_freqs = [0] * n

    nx.draw_networkx_nodes(G, pos, nodelist=emission_nodes,
                           node_color=node_colors, node_size=node_sizes,
                           alpha=0.9, ax=ax, edgecolors='black', linewidths=2)

    # ---------- separate bidirectional / unidirectional ----------
    edge_set = set(filtered_edges)
    bidir_pairs = set()
    unidir_edges = []
    for u, v in filtered_edges:
        if (v, u) in edge_set and (u, v) not in bidir_pairs and (v, u) not in bidir_pairs:
            bidir_pairs.add((u, v))
        elif (v, u) not in edge_set:
            unidir_edges.append((u, v))

    # unidirectional â†’ steelblue
    for u, v in unidir_edges:
        nx.draw_networkx_edges(G, pos, edgelist=[(u, v)], width=5, alpha=0.85,
                               edge_color='steelblue', arrows=True, arrowsize=30,
                               arrowstyle='-|>', connectionstyle='arc3,rad=0.05',
                               ax=ax, min_source_margin=30, min_target_margin=30)

    # bidirectional â†’ green (forward) + crimson (reverse)
    for u, v in bidir_pairs:
        nx.draw_networkx_edges(G, pos, edgelist=[(u, v)], width=5, alpha=0.85,
                               edge_color='forestgreen', arrows=True, arrowsize=28,
                               arrowstyle='-|>', connectionstyle='arc3,rad=0.15',
                               ax=ax, min_source_margin=30, min_target_margin=30)
        nx.draw_networkx_edges(G, pos, edgelist=[(v, u)], width=5, alpha=0.85,
                               edge_color='crimson', arrows=True, arrowsize=28,
                               arrowstyle='-|>', connectionstyle='arc3,rad=0.15',
                               ax=ax, min_source_margin=30, min_target_margin=30)

    # ---------- node labels ----------
    for i, nd in enumerate(emission_nodes):
        x, y = pos[nd]
        mean_val = G.nodes[nd]['mean']

        # Unit conversion
        if model_type == 'step_lengths':
            disp = mean_val / 1000.0; unit = "Î¼m"
        elif model_type == 'diffusion_speeds':
            disp = mean_val; unit = "Î¼mÂ²/s"
        else:
            disp = mean_val; unit = ""

        # State name below node
        ax.text(x, y - 0.13, f"{nd}", ha='center', va='center',
                fontsize=int(14 * font_size_scale), fontweight='bold',
                bbox=dict(boxstyle="round,pad=0.3", facecolor='white',
                          edgecolor='black', alpha=0.9))

        # Mean above node
        mtxt = f"Î¼={disp:.3f} {unit}" if unit else f"Î¼={disp:.3f}"
        ax.text(x, y + 0.13, mtxt, ha='center', va='center',
                fontsize=int(11 * font_size_scale), fontweight='bold',
                bbox=dict(boxstyle="round,pad=0.2", facecolor='lightyellow',
                          edgecolor='orange', alpha=0.9))

        # Frequency label
        if node_freqs[i] > 0:
            ax.text(x + 0.10, y, f"{node_freqs[i]:.1f}%", ha='center',
                    va='center', fontsize=int(10 * font_size_scale), fontweight='bold',
                    bbox=dict(boxstyle="round,pad=0.2", facecolor='lightblue',
                              edgecolor='blue', alpha=0.8))

    # ---------- edge labels ----------
    for u, v in unidir_edges:
        prob = G[u][v]['probability']
        x1, y1 = pos[u]; x2, y2 = pos[v]
        mx, my = (x1 + x2) / 2, (y1 + y2) / 2
        ax.text(mx, my, f"{prob:.3f}", ha='center', va='center',
                fontsize=int(10 * font_size_scale), fontweight='bold',
                bbox=dict(boxstyle="round,pad=0.2", facecolor='lightblue',
                          alpha=0.8, edgecolor='steelblue'))

    for u, v in bidir_pairs:
        x1, y1 = pos[u]; x2, y2 = pos[v]
        mx, my = (x1 + x2) / 2, (y1 + y2) / 2
        dx, dy = x2 - x1, y2 - y1
        length = np.sqrt(dx**2 + dy**2)
        if length > 0:
            ox, oy = -dy / length * 0.08, dx / length * 0.08
            ax.text(mx - ox, my - oy, f"{G[u][v]['probability']:.3f}",
                    ha='center', va='center', fontsize=int(10 * font_size_scale),
                    fontweight='bold',
                    bbox=dict(boxstyle="round,pad=0.2", facecolor='lightgreen',
                              alpha=0.8, edgecolor='forestgreen'))
            ax.text(mx + ox, my + oy, f"{G[v][u]['probability']:.3f}",
                    ha='center', va='center', fontsize=int(10 * font_size_scale),
                    fontweight='bold',
                    bbox=dict(boxstyle="round,pad=0.2", facecolor='lightcoral',
                              alpha=0.8, edgecolor='crimson'))

    if state_frequencies and max(node_freqs) > 0:
        ax.text(0.02, 0.98, "Node size âˆ State frequency",
                transform=ax.transAxes, fontsize=int(12 * font_size_scale),
                fontweight='bold', va='top', ha='left',
                bbox=dict(boxstyle="round,pad=0.3", facecolor='white',
                          edgecolor='gray', alpha=0.9))

    ax.set_title(title, fontsize=int(16 * font_size_scale), fontweight='bold')
    ax.axis('off')
    ax.set_xlim(-0.1, 1.1)
    ax.set_ylim(-0.1, 1.1)
    plt.tight_layout()
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=DEFAULT_SAVE_DPI, bbox_inches='tight')
    plt.close(fig)
    print(f"  Saved {save_path.name}")


def create_transition_heatmap(G: nx.DiGraph, title: str, save_path: Path):
    """Create a heatmap of the transition matrix from a graph."""
    emission_nodes = list(G.nodes())
    n = len(emission_nodes)
    if n == 0:
        return
    trans_matrix = np.zeros((n, n))
    for i, si in enumerate(emission_nodes):
        for j, sj in enumerate(emission_nodes):
            if G.has_edge(si, sj):
                trans_matrix[i, j] = G[si][sj]['probability']

    fig, ax = plt.subplots(figsize=(8, 6))
    im = ax.imshow(trans_matrix, cmap='Blues', aspect='equal')
    cbar = plt.colorbar(im, ax=ax)
    cbar.set_label('Transition Probability', rotation=270, labelpad=20)
    ax.set_xticks(range(n))
    ax.set_yticks(range(n))
    ax.set_xticklabels(emission_nodes)
    ax.set_yticklabels(emission_nodes)
    for i in range(n):
        for j in range(n):
            ax.text(j, i, f'{trans_matrix[i, j]:.3f}', ha='center', va='center',
                    color='black' if trans_matrix[i, j] < 0.5 else 'white')
    ax.set_title(title, fontsize=FONT_SIZES['subtitle'], fontweight='bold')
    ax.set_xlabel('To State')
    ax.set_ylabel('From State')
    plt.tight_layout()
    fig.savefig(save_path, dpi=DEFAULT_SAVE_DPI, bbox_inches='tight')
    plt.close(fig)
    print(f"  Saved {save_path.name}")


# ============================================================================
# PIPELINE
# ============================================================================

def visualise_existing_models():
    """Visualise all existing JSON models in MODEL_FOLDER."""
    VIZ_OUTPUT.mkdir(parents=True, exist_ok=True)
    json_files = sorted(MODEL_FOLDER.glob("hmm_*.json"))
    if not json_files:
        print("No HMM JSON models found")
        return

    for jf in json_files:
        print(f"\n  Processing {jf.name}")
        model_json = load_hmm_json(jf)
        states, transitions, params = extract_model_info(model_json)
        if not states:
            print("    WARNING: Could not extract states")
            continue

        sorted_states, sorted_trans = sort_states_by_mean(states, transitions)
        G = create_hmm_graph(sorted_states, sorted_trans)
        tag = jf.stem

        # Determine model_type from filename
        parts = tag.split('_')
        model_type = None
        if len(parts) >= 4:
            model_type = '_'.join(parts[2:-1])  # e.g. 'step_lengths'

        # Try to load state frequencies
        freqs = load_state_frequencies(tag)

        plot_hmm_network(G,
                         title=f"HMM: {tag}",
                         save_path=VIZ_OUTPUT / f"{tag}_network.svg",
                         state_frequencies=freqs,
                         model_type=model_type)
        create_transition_heatmap(G,
                                  title=f"Transition Matrix: {tag}",
                                  save_path=VIZ_OUTPUT / f"{tag}_transitions.svg")


def train_new_models():
    """Train HMM models for each dataset config (if not already saved)."""
    for ds_key, ds_cfg in DATASETS.items():
        print(f"\n{'='*60}")
        print(f"  Dataset: {ds_key}")
        print(f"{'='*60}")
        csv_files = sorted(INPUT_FOLDER.glob(ds_cfg['pattern']))
        # For cell_lines_split, keep only _split files; for leukemia, exclude them
        if '_split' in ds_key:
            csv_files = [f for f in csv_files if '_split' in f.name
                         and 'Track_Info' not in f.name]
        else:
            csv_files = [f for f in csv_files if 'Track_Info' not in f.name
                         and '_split' not in f.name]
        if not csv_files:
            print(f"  WARNING: No CSV files found for {ds_cfg['pattern']}")
            continue

        # Build step-length sequences
        all_tracks = []
        for f in tqdm(csv_files, desc="Loading tracks", leave=False):
            all_tracks.extend(process_csv_for_tracks(str(f)))
        seqs = build_step_length_sequences(all_tracks)
        print(f"  {len(seqs)} step-length sequences from {len(all_tracks)} tracks")

        for n_comp in COMPONENT_CONFIGS:
            model_path = MODEL_FOLDER / f"hmm_{ds_key}_step_lengths_n{n_comp}.json"
            if model_path.exists():
                print(f"  Model already exists: {model_path.name}")
                continue
            print(f"  Training n={n_comp}...")
            model = train_hmm(seqs, n_comp, name=f"{ds_key}_n{n_comp}")
            save_model_json(model, model_path)


# ============================================================================
# MAIN
# ============================================================================

if __name__ == '__main__':
    setup_plot_style('paper')
    # Uncomment to train new models:
    train_new_models()
    visualise_existing_models()
    print("\nOK: HMM training & visualisation complete.")

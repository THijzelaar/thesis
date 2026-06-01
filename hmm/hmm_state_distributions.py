"""
HMM State Distribution Analysis
=================================
Predict HMM diffusion states for Leukemia patient data using pre-trained
pomegranate HMM models, then produce per-patient barplots showing the
fraction of observations in each state.

Usage::

    python hmm_state_distributions.py
"""

import re
import sys
import warnings
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from tqdm import tqdm
from pomegranate import HiddenMarkovModel

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from utils import (
    RECEPTORS, setup_plot_style, DEFAULT_SAVE_DPI, FONT_SIZES,
    data_input, deepspt_models, output_hmm_state,
)
from utils.color_config import get_state_colors_as_list, STATE_COLORS

warnings.filterwarnings('ignore')

# ============================================================================
# PATHS  (automatically resolved from config.yaml or environment)
# ============================================================================
INPUT_FOLDER  = data_input()
MODEL_FOLDER  = deepspt_models()
OUTPUT_FOLDER = output_hmm_state()

# ============================================================================
# CONFIGURATION
# ============================================================================
MODEL_TYPES       = ['step_lengths']            # 'step_lengths' and/or 'diffusion_speeds'
COMPONENT_CONFIGS = [3, 4]                      # number of HMM states to compare
FRAMERATE_HZ      = 33.3

# Leukemia receptor datasets (patterns relative to INPUT_FOLDER)
DATASETS = {
    'FLT':  "Leukemia/**/FLT/ROIspotsred_*.csv",
    'TIM':  "Leukemia/**/TIM/ROIspotsred_*.csv",
    'Tala': "Leukemia/**/Tala/ROIspotsred_*.csv",
    'Vada': "Leukemia/**/Vada/ROIspotsred_*.csv",
}


# ============================================================================
# MODEL / SEQUENCE UTILITIES
# ============================================================================

def load_hmm_model_json(model_path):
    """Load a pomegranate HMM from a legacy JSON file."""
    with open(model_path, 'r') as fh:
        return HiddenMarkovModel.from_json(fh.read())


def get_states_viterbi(step_lengths, model):
    """Predict sorted Viterbi states for a single sequence."""
    sl = [v if v != 0 else 1e-15 for v in step_lengths]
    raw = model.predict(sl, algorithm='viterbi')
    means = [s.distribution.parameters[0] for s in model.states[:-2]]
    state_map = dict(zip(np.argsort(means), np.arange(len(means))))
    return [state_map[s] for s in raw[1:] if s in state_map]


def process_csv_for_tracks(csv_path: str) -> list:
    """Return list of (N, 2) numpy arrays from a single tracking CSV."""
    file_path = Path(csv_path).resolve()
    tracks = []
    path_lower = str(file_path).lower()
    
    try:
        if 'leukemia' in path_lower or 'cell lines' in path_lower:
            cols = ['Channel Index', 'Frame', 'Track ID', 'Steps',
                    'X (nm)', 'Y (nm)', 'Z (nm)', 'Photon Count',
                    'Diffusion coeff. (um^2/s)', 'Total Displacement']
            df = pd.read_csv(file_path)
            df.columns = cols
            df = df.rename(columns={'X (nm)': 'x', 'Y (nm)': 'y',
                                    'Track ID': 'particle', 'Frame': 'frame'})
            df['x'] /= 1000
            df['y'] /= 1000
        else:
            df = pd.read_csv(file_path)
            remap = {}
            if 'Track ID' in df.columns: remap['Track ID'] = 'particle'
            if 'Frame' in df.columns: remap['Frame'] = 'frame'
            if 'X (nm)' in df.columns: remap.update({'X (nm)': 'x', 'Y (nm)': 'y'})
            df = df.rename(columns=remap)
            for c in ('x', 'y'):
                if c in df.columns and df[c].abs().max() > 1000:
                    df[c] /= 1000

        if 'frame' not in df.columns:
            df['frame'] = df.groupby('particle').cumcount()
        if not {'particle', 'x', 'y'}.issubset(df.columns):
            return []
        df = df.sort_values(['particle', 'frame']).reset_index(drop=True)
        for _, g in df.groupby('particle'):
            coords = g[['x', 'y']].to_numpy(float)
            if coords.shape[0] >= 3:
                tracks.append(coords)
    except (pd.errors.EmptyDataError, pd.errors.ParserError) as e:
        print(f"  WARNING: Skipping unreadable/empty CSV: {file_path.name}")
        return []
    
    return tracks


def build_step_length_sequences(tracks: list) -> list:
    seqs = []
    for t in tracks:
        d = np.diff(t, axis=0)
        sl = np.sqrt((d ** 2).sum(axis=1))
        if len(sl):
            seqs.append(sl)
    return seqs


def build_diffusion_speed_sequences(tracks: list, framerate=33.3) -> list:
    dt = 1.0 / framerate
    seqs = []
    for t in tracks:
        d = np.diff(t, axis=0)
        sq = (d ** 2).sum(axis=1)
        D = sq / (4.0 * dt)
        if len(D):
            seqs.append(D)
    return seqs


def predict_all_states(sequences, model) -> list:
    """Predict states for every sequence; return flat list of state indices."""
    all_states = []
    for seq in sequences:
        if len(seq) == 0:
            continue
        try:
            states = get_states_viterbi(seq, model)
            all_states.extend(states)
        except Exception:
            continue
    return all_states


# ============================================================================
# PER-PATIENT BARPLOTS (paper figure)
# ============================================================================

def create_patient_state_barplot(
    distributions: Dict[str, np.ndarray],
    n_components: int,
    receptor: str,
    model_type: str,
    save_path: Path,
):
    """Stacked bar chart: each patient = one bar, coloured segments per state (0-100 %)."""
    patients = sorted(distributions.keys())
    n_patients = len(patients)
    if n_patients == 0:
        return

    state_colors = get_state_colors_as_list(n_components)

    fig, ax = plt.subplots(figsize=(max(10, n_patients * 1.2), 6))
    x = np.arange(n_patients)
    bar_width = 0.7

    bottoms = np.zeros(n_patients)
    for si in range(n_components):
        vals = np.array([distributions[p][si] * 100 for p in patients])
        ax.bar(x, vals, bar_width, bottom=bottoms,
               label=f'State {si + 1}',
               color=state_colors[si], edgecolor='white', linewidth=1.0, alpha=0.9)
        bottoms += vals

    ax.set_xticks(x)
    ax.set_xticklabels(patients, fontsize=FONT_SIZES['tick'], rotation=45, ha='right')
    ax.set_ylabel('State composition (%)', fontsize=FONT_SIZES['label'])
    ax.set_xlabel('Patient', fontsize=FONT_SIZES['label'])
    ax.set_title(f'{receptor}   HMM state composition ({model_type.replace("_", " ").title()}, '
                 f'n={n_components})', fontsize=FONT_SIZES['title'], fontweight='bold')
    ax.set_ylim(0, 100)
    ax.set_yticks(np.arange(0, 101, 10))
    ax.legend(fontsize=FONT_SIZES['legend'], bbox_to_anchor=(1.02, 1),
              loc='upper left', ncol=1)
    ax.grid(axis='y', alpha=0.3, linestyle='--', zorder=0)
    ax.set_axisbelow(True)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.spines['left'].set_linewidth(1.5)
    ax.spines['bottom'].set_linewidth(1.5)

    plt.tight_layout()
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=DEFAULT_SAVE_DPI, bbox_inches='tight')
    plt.close(fig)
    print(f"  Saved {save_path.name}")


# ============================================================================
# MAIN PIPELINE
# ============================================================================

def run_state_distribution_analysis():
    """For each receptor, load CSVs â†’ predict states â†’ barplot per patient."""
    OUTPUT_FOLDER.mkdir(parents=True, exist_ok=True)

    for receptor, pattern in DATASETS.items():
        print(f"\n{'='*60}")
        print(f"  {receptor} receptor")
        print(f"{'='*60}")

        # --- discover CSV files and group by patient ---
        csv_files = sorted(INPUT_FOLDER.glob(pattern))
        csv_files = [f for f in csv_files if 'Track_Info' not in f.name and '_split' not in f.name]
        if not csv_files:
            print(f"  WARNING: No CSV files for pattern {pattern}")
            continue

        patient_csvs: Dict[str, List[Path]] = {}
        for f in csv_files:
            m = re.search(r'(\d+[ABHabh])', str(f))
            if m:
                pid = m.group(1).upper()
                patient_csvs.setdefault(pid, []).append(f)

        print(f"  {len(csv_files)} files â†’ {len(patient_csvs)} patients")

        # --- per model type / n_components ---
        for model_type in MODEL_TYPES:
            for n_comp in COMPONENT_CONFIGS:
                # Receptor-specific model
                model_key = f"leukemia_{receptor.lower()}"
                model_path = MODEL_FOLDER / f"hmm_{model_key}_{model_type}_n{n_comp}.json"
                if not model_path.exists():
                    print(f"  WARNING: Model not found: {model_path.name}")
                    continue

                model = load_hmm_model_json(str(model_path))

                distributions: Dict[str, np.ndarray] = {}
                for pid, files in tqdm(patient_csvs.items(),
                                       desc=f"{receptor} {model_type} n={n_comp}",
                                       leave=False):
                    all_states = []
                    for f in files:
                        tracks = process_csv_for_tracks(str(f))
                        if not tracks:
                            continue
                        if model_type == 'step_lengths':
                            seqs = build_step_length_sequences(tracks)
                        else:
                            seqs = build_diffusion_speed_sequences(tracks, FRAMERATE_HZ)
                        all_states.extend(predict_all_states(seqs, model))

                    if all_states:
                        counts = np.bincount(all_states, minlength=n_comp)
                        distributions[pid] = counts / counts.sum()

                if distributions:
                    create_patient_state_barplot(
                        distributions, n_comp, receptor, model_type,
                        save_path=OUTPUT_FOLDER / receptor / f"state_barplot_{model_type}_n{n_comp}.svg",
                    )

                    # Save CSV summary
                    rows = [{'patient': p, **{f'state_{i}': d[i] for i in range(n_comp)}}
                            for p, d in distributions.items()]
                    pd.DataFrame(rows).to_csv(
                        OUTPUT_FOLDER / receptor / f"state_summary_{model_type}_n{n_comp}.csv",
                        index=False,
                    )

                del model

    print(f"\nOK: State distribution analysis complete -> {OUTPUT_FOLDER}")


# ============================================================================

if __name__ == '__main__':
    setup_plot_style('paper')
    run_state_distribution_analysis()

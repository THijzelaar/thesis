"""
HMM State Comparison Across Receptors
=======================================
Creates a single multi-panel bar chart comparing HMM state distributions
(t0 / t1 / t2) across all four receptors (FLT, Tala, TIM, Vada).

Reads the per-receptor summary CSVs produced by ``hmm_state_distributions.py``
and assembles them into one publication figure.

Usage::

    python hmm_state_comparison.py
"""

import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from utils import RECEPTORS, setup_plot_style, DEFAULT_SAVE_DPI, FONT_SIZES, output_hmm_state
from utils.color_config import get_state_colors_as_list

warnings.filterwarnings('ignore')

# ============================================================================
# PATHS  (automatically resolved from config.yaml or environment)
# ============================================================================
STATE_DIST_FOLDER = output_hmm_state()
OUTPUT_FILE       = STATE_DIST_FOLDER / "hmm_receptor_comparison.svg"

# ============================================================================
# CONFIG
# ============================================================================
MODEL_TYPE   = 'step_lengths'
N_COMPONENTS = 3


# ============================================================================
# MAIN
# ============================================================================

def create_receptor_comparison():
    setup_plot_style('paper')
    n_recs = len(RECEPTORS)
    fig, axes = plt.subplots(1, n_recs, figsize=(5 * n_recs, 5), sharey=True)

    state_colors = get_state_colors_as_list(N_COMPONENTS)

    for idx, receptor in enumerate(RECEPTORS):
        ax = axes[idx]
        csv_path = STATE_DIST_FOLDER / receptor / f"state_summary_{MODEL_TYPE}_n{N_COMPONENTS}.csv"

        if not csv_path.exists():
            ax.set_title(f"{receptor}\n(no data)", fontsize=FONT_SIZES['label'])
            continue

        df = pd.read_csv(csv_path)
        patients = df['patient'].values
        n_patients = len(patients)
        x = np.arange(n_patients)
        bar_width = 0.7

        # Stacked bars: one bar per patient, segments per state
        bottoms = np.zeros(n_patients)
        for si in range(N_COMPONENTS):
            vals = df[f'state_{si}'].values * 100
            ax.bar(x, vals, bar_width, bottom=bottoms,
                   label=f'State {si + 1}',
                   color=state_colors[si], edgecolor='white', linewidth=1.0, alpha=0.9)
            bottoms += vals

        ax.set_xticks(x)
        ax.set_xticklabels(patients, fontsize=FONT_SIZES['annotation'], rotation=45, ha='right')
        ax.set_title(receptor, fontsize=FONT_SIZES['subtitle'], fontweight='bold')
        ax.set_ylim(0, 100)
        ax.set_yticks(np.arange(0, 101, 10))
        ax.grid(axis='y', alpha=0.3, linestyle='--', zorder=0)
        ax.set_axisbelow(True)
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        ax.spines['left'].set_linewidth(1.5)
        ax.spines['bottom'].set_linewidth(1.5)
        if idx == 0:
            ax.set_ylabel('State composition (%)', fontsize=FONT_SIZES['label'])

    # Shared legend
    handles = [plt.Rectangle((0, 0), 1, 1, color=state_colors[i]) for i in range(N_COMPONENTS)]
    fig.legend(handles, [f'State {i + 1}' for i in range(N_COMPONENTS)],
               loc='lower center', ncol=N_COMPONENTS, fontsize=FONT_SIZES['tick'], framealpha=0.9)

    fig.suptitle(f'HMM State Composition Comparison ({MODEL_TYPE.replace("_"," ").title()}, '
                 f'n={N_COMPONENTS})', fontsize=FONT_SIZES['title'], fontweight='bold', y=1.02)

    plt.tight_layout(rect=[0, 0.06, 1, 0.98])
    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUTPUT_FILE, dpi=DEFAULT_SAVE_DPI, bbox_inches='tight')
    plt.close(fig)
    print(f"Saved {OUTPUT_FILE}")

    # Also write combined statistics table
    all_dfs = []
    for rec in RECEPTORS:
        p = STATE_DIST_FOLDER / rec / f"state_summary_{MODEL_TYPE}_n{N_COMPONENTS}.csv"
        if p.exists():
            tmp = pd.read_csv(p)
            tmp.insert(0, 'receptor', rec)
            all_dfs.append(tmp)
    if all_dfs:
        combined = pd.concat(all_dfs, ignore_index=True)
        out_csv = STATE_DIST_FOLDER / f"combined_summary_{MODEL_TYPE}_n{N_COMPONENTS}.csv"
        combined.to_csv(out_csv, index=False)
        print(f"Saved {out_csv}")


if __name__ == '__main__':
    create_receptor_comparison()

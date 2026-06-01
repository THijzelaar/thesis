#!/usr/bin/env python3
"""
HMM Validation Triptych
=======================

Creates a 2x2 thesis-style figure with:
1. Accuracy comparison for n=3 vs n=4 models
2. AIC comparison for n=3 vs n=4 models
3. Biological model placeholder panel (intentionally left blank for final model figure)
4. An intentionally open panel reserved for a biological model figure

This follows the thesis folder conventions and the paper-style plotting
used by the other HMM scripts.

Usage::

    python hmm_validation_triptych.py
    python hmm_validation_triptych.py --summary-csv path\to\model_comparison_summary.csv
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import re

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from utils import (
    RECEPTORS,
    RECEPTOR_DISPLAY_NAMES,
    setup_plot_style,
    DEFAULT_SAVE_DPI,
    FONT_SIZES,
    output_hmm_validation,
    output_hmm_state,
)
from utils.color_config import get_state_colors_as_list


# ============================================================================
# CONFIGURATION
# ============================================================================

DEFAULT_DATA = pd.DataFrame({
    'Receptor': ['FLT', 'TIM', 'Tala', 'Vada'],
    'n3_Accuracy': [91.85, 78.03, 76.14, 92.77],
    'n3_AIC': [-99125255.28, -26158830.59, -74423332.77, -28007412.17],
    'n4_Accuracy': [59.01, 68.87, 79.43, 70.99],
    'n4_AIC': [-79935548.36, -20729880.05, -60703673.38, -22809972.35],
})

OUTPUT_DIR = output_hmm_validation() / 'triptych'
OUTPUT_BASENAME = 'hmm_validation_triptych'
STATE_DIST_FOLDER = output_hmm_state()
STATE_MODEL_TYPE = 'step_lengths'
STATE_N_COMPONENTS = 3


# ============================================================================
# DATA LOADING
# ============================================================================

def load_comparison_data(summary_csv: Optional[Path] = None) -> pd.DataFrame:
    """Load comparison data or fall back to the thesis defaults."""
    if summary_csv is not None and summary_csv.exists():
        try:
            df = pd.read_csv(summary_csv)
        except Exception as exc:
            print(f"[WARN] Could not read {summary_csv}: {exc}")
        else:
            normalized = _normalize_summary_frame(df)
            if normalized is not None:
                print(f"Loaded comparison data from {summary_csv}")
                return normalized
            print(f"[WARN] {summary_csv} did not match the expected summary format")

    print("Using embedded thesis defaults for the HMM comparison panels")
    return DEFAULT_DATA.copy()


def _normalize_summary_frame(df: pd.DataFrame) -> Optional[pd.DataFrame]:
    """Normalize a comparison table into the wide format used by this script."""
    wide_columns = {'Receptor', 'n3_Accuracy', 'n3_AIC', 'n4_Accuracy', 'n4_AIC'}
    if wide_columns.issubset(df.columns):
        return df.loc[:, ['Receptor', 'n3_Accuracy', 'n3_AIC', 'n4_Accuracy', 'n4_AIC']].copy()

    required_long = {'n_components', 'accuracy_vs_ground_truth', 'aic'}
    if not required_long.issubset(df.columns):
        return None

    receptor_column = None
    for candidate in ('receptor', 'Receptor', 'model_type', 'model', 'name'):
        if candidate in df.columns:
            receptor_column = candidate
            break

    if receptor_column is None:
        return None

    rows = []
    grouped = df.groupby(receptor_column, dropna=False)
    for receptor, group in grouped:
        row = {'Receptor': str(receptor)}
        for n in (3, 4):
            subset = group[group['n_components'] == n]
            if subset.empty:
                row[f'n{n}_Accuracy'] = np.nan
                row[f'n{n}_AIC'] = np.nan
                continue
            first = subset.iloc[0]
            row[f'n{n}_Accuracy'] = float(first['accuracy_vs_ground_truth']) * 100.0
            row[f'n{n}_AIC'] = float(first['aic'])
        rows.append(row)

    if not rows:
        return None

    normalized = pd.DataFrame(rows)
    expected_order = ['Receptor', 'n3_Accuracy', 'n3_AIC', 'n4_Accuracy', 'n4_AIC']
    for col in expected_order:
        if col not in normalized.columns:
            normalized[col] = np.nan
    return normalized.loc[:, expected_order]


# ============================================================================
# PLOTTING HELPERS
# ============================================================================

def _style_panel(ax) -> None:
    ax.grid(axis='y', alpha=0.22, linestyle='--', linewidth=0.8)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.spines['left'].set_linewidth(1.4)
    ax.spines['bottom'].set_linewidth(1.4)


def _receptor_display_name(receptor: str) -> str:
    return RECEPTOR_DISPLAY_NAMES.get(receptor, receptor)


def load_state_summary(receptor: str = 'FLT') -> tuple[Optional[pd.DataFrame], Optional[str]]:
    """Load a per-patient state summary table from the thesis outputs folder."""
    candidates = []
    candidates.append(STATE_DIST_FOLDER / receptor / f'state_summary_{STATE_MODEL_TYPE}_n{STATE_N_COMPONENTS}.csv')
    for rec in RECEPTORS:
        if rec != receptor:
            candidates.append(STATE_DIST_FOLDER / rec / f'state_summary_{STATE_MODEL_TYPE}_n{STATE_N_COMPONENTS}.csv')
    candidates.extend(sorted(STATE_DIST_FOLDER.glob(f'*/state_summary_{STATE_MODEL_TYPE}_n{STATE_N_COMPONENTS}.csv')))

    seen = set()
    for csv_path in candidates:
        if csv_path in seen:
            continue
        seen.add(csv_path)
        if not csv_path.exists():
            continue
        try:
            df = pd.read_csv(csv_path)
        except Exception as exc:
            print(f'[WARN] Could not read {csv_path}: {exc}')
            continue

        receptor_name = csv_path.parent.name
        if 'patient' not in df.columns:
            continue
        state_cols = [c for c in df.columns if c.startswith('state_')]
        if not state_cols:
            continue
        return df, receptor_name

    return None, None


def draw_accuracy_panel(ax, df: pd.DataFrame) -> None:
    """Draw the accuracy comparison panel."""
    receptors = df['Receptor'].tolist()
    receptor_labels = [_receptor_display_name(receptor) for receptor in receptors]
    x = np.arange(len(receptors))
    width = 0.35

    color_n3 = '#1f77b4'
    color_n4 = '#ff7f0e'

    bars_n3 = ax.bar(x - width / 2, df['n3_Accuracy'], width,
                     label='3 states', color=color_n3, alpha=0.86,
                     edgecolor='black', linewidth=1.2)
    bars_n4 = ax.bar(x + width / 2, df['n4_Accuracy'], width,
                     label='4 states', color=color_n4, alpha=0.86,
                     edgecolor='black', linewidth=1.2)

    for bar in list(bars_n3) + list(bars_n4):
        height = bar.get_height()
        if pd.notna(height):
            ax.text(bar.get_x() + bar.get_width() / 2, height + 1.5,
                    f'{height:.1f}%', ha='center', va='bottom',
                    fontsize=FONT_SIZES['annotation'], fontweight='bold')

    ax.set_ylabel('Prediction accuracy (%)', fontsize=FONT_SIZES['label'], fontweight='bold')
    # Subtitle removed per request; panel title omitted to keep panels minimal.
    ax.set_xticks(x)
    ax.set_xticklabels(receptor_labels, fontsize=FONT_SIZES['tick'])
    ax.tick_params(axis='y', labelsize=FONT_SIZES['tick'])
    ax.set_ylim(0, 110)
    ax.legend(fontsize=FONT_SIZES['legend'], loc='lower right', framealpha=0.95)
    ax.axhline(y=50, color='gray', linestyle='--', alpha=0.22, linewidth=1.2)
    _style_panel(ax)


def draw_aic_panel(ax, df: pd.DataFrame) -> None:
    """Draw the AIC comparison panel."""
    receptors = df['Receptor'].tolist()
    receptor_labels = [_receptor_display_name(receptor) for receptor in receptors]
    x = np.arange(len(receptors))
    width = 0.35

    color_n3 = '#1f77b4'
    color_n4 = '#ff7f0e'

    ax.bar(x - width / 2, df['n3_AIC'], width,
           label='3 states', color=color_n3, alpha=0.86,
           edgecolor='black', linewidth=1.2)
    ax.bar(x + width / 2, df['n4_AIC'], width,
           label='4 states', color=color_n4, alpha=0.86,
           edgecolor='black', linewidth=1.2)

    ax.set_ylabel('AIC score', fontsize=FONT_SIZES['label'], fontweight='bold')
    # Subtitle removed per request; panel title omitted to keep panels minimal.
    ax.set_xticks(x)
    ax.set_xticklabels(receptor_labels, fontsize=FONT_SIZES['tick'])
    ax.tick_params(axis='y', labelsize=FONT_SIZES['tick'])
    ax.legend(fontsize=FONT_SIZES['legend'], loc='lower right', framealpha=0.95)

    offset_text = ax.yaxis.get_offset_text()
    offset_text.set_fontsize(FONT_SIZES['annotation'])
    offset_text.set_va('bottom')
    offset_text.set_position((0.0, 0.985))
    _style_panel(ax)


def draw_state_distribution_panel(ax, receptor: str = 'FLT') -> None:
    """Draw the stacked per-patient state composition plot from thesis outputs."""
    df, resolved_receptor = load_state_summary(receptor=receptor)
    if df is None or resolved_receptor is None:
        ax.text(0.5, 0.5, 'State distribution not available',
                transform=ax.transAxes, ha='center', va='center',
                fontsize=FONT_SIZES['label'])
        ax.set_title('Per-patient state composition', fontsize=FONT_SIZES['subtitle'], fontweight='bold', pad=14)
        _style_panel(ax)
        return

    state_cols = [c for c in df.columns if c.startswith('state_')]
    state_cols = sorted(state_cols, key=lambda name: int(name.split('_')[1]))
    state_colors = get_state_colors_as_list(len(state_cols))
    # Sort patients naturally: numeric part first, then letter (1A, 2A, 2B, 10A, ...)
    def _patient_sort_key(val: str):
        s = str(val)
        m = re.search(r"(\d+)\s*([A-Za-z]*)", s)
        if m:
            num = int(m.group(1))
            suffix = m.group(2) or ''
        else:
            # Fallback: place non-matching names at the end, keep original string as tiebreak
            num = 10**9
            suffix = s
        return (num, suffix, s)

    df_sorted = df.copy()
    df_sorted['patient_str'] = df_sorted['patient'].astype(str)
    df_sorted = df_sorted.sort_values(by='patient_str', key=lambda col: col.map(_patient_sort_key))

    patients = df_sorted['patient_str'].tolist()
    x = np.arange(len(patients))
    bottoms = np.zeros(len(patients))
    bar_width = 0.72

    for idx, state_col in enumerate(state_cols):
        values = pd.to_numeric(df_sorted[state_col], errors='coerce').fillna(0.0).to_numpy(dtype=float) * 100.0
        ax.bar(x, values, bar_width, bottom=bottoms,
               label=f'State {idx + 1}', color=state_colors[idx],
               edgecolor='white', linewidth=0.9, alpha=0.92)
        bottoms += values

    # Subtitle removed per request; panel title omitted to keep panels minimal.
    ax.set_ylabel('State composition (%)', fontsize=FONT_SIZES['label'], fontweight='bold')
    ax.set_xlabel('Patient', fontsize=FONT_SIZES['label'], fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(patients, fontsize=FONT_SIZES['annotation'], rotation=45, ha='right')
    ax.set_ylim(0, 100)
    ax.set_yticks(np.arange(0, 101, 20))
    ax.tick_params(axis='y', labelsize=FONT_SIZES['tick'])
    ax.legend(fontsize=FONT_SIZES['annotation'], loc='upper right', framealpha=0.95)
    _style_panel(ax)


def draw_placeholder_panel(ax) -> None:
    """Reserve the final panel for the biological model figure."""
    # Make placeholder fully white and unobtrusive
    ax.set_facecolor('white')
    ax.set_xticks([])
    ax.set_yticks([])
    # Hide spines for a clean white panel
    for spine in ax.spines.values():
        spine.set_visible(False)

        # Subtitle removed per request; primary label omitted.
    ax.text(0.5, 0.47, 'Reserved placeholder',
            transform=ax.transAxes, ha='center', va='center',
            fontsize=FONT_SIZES['label'], color='#666666')
    ax.text(0.5, 0.30, 'Insert your final model panel here',
            transform=ax.transAxes, ha='center', va='center',
            fontsize=FONT_SIZES['annotation'], color='#888888', style='italic')


def create_triptych_figure(df: pd.DataFrame, output_dir: Path) -> Path:
    """Create and save the 2x2 validation figure."""
    setup_plot_style('paper')
    output_dir.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(2, 2, figsize=(18, 7))
    axes = axes.flatten()

    draw_accuracy_panel(axes[0], df)
    draw_aic_panel(axes[1], df)
    # Place the biological-model placeholder in panel C (index 2)
    draw_placeholder_panel(axes[2])
    # Move the state-distribution to panel D (index 3)
    draw_state_distribution_panel(axes[3])

    # Main suptitle intentionally omitted; individual panels carry their own titles.

    for idx, ax in enumerate(axes):
        ax.text(0.0, 1.02, chr(ord('A') + idx), transform=ax.transAxes,
                ha='left', va='bottom', fontsize=FONT_SIZES['title'], fontweight='bold')

    plt.tight_layout(rect=[0, 0, 1, 0.96])

    png_path = output_dir / f'{OUTPUT_BASENAME}.png'
    svg_path = output_dir / f'{OUTPUT_BASENAME}.svg'
    fig.savefig(png_path, dpi=DEFAULT_SAVE_DPI, bbox_inches='tight')
    fig.savefig(svg_path, format='svg', bbox_inches='tight')
    plt.close(fig)

    print(f'Saved {png_path}')
    print(f'Saved {svg_path}')
    return svg_path


# ============================================================================
# MAIN
# ============================================================================

def main() -> None:
    parser = argparse.ArgumentParser(description='Create a 1x3 HMM validation triptych')
    parser.add_argument('--summary-csv', type=Path, default=None,
                        help='Optional summary CSV with accuracy and AIC data')
    parser.add_argument('--output-dir', type=Path, default=OUTPUT_DIR,
                        help='Directory for the generated figure')
    args, _ = parser.parse_known_args()

    print('=' * 80)
    print('HMM VALIDATION TRIPTYCH')
    print('=' * 80)
    print(f'Output directory: {args.output_dir}')

    df = load_comparison_data(args.summary_csv)
    print('\nComparison data:')
    print(df.to_string(index=False))

    create_triptych_figure(df, args.output_dir)


if __name__ == '__main__':
    main()
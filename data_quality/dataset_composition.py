#!/usr/bin/env python3
"""
Dataset Composition Overview — Leukemia Focus
=============================================
Creates publication-quality SVG figures for thesis:
  1. Leukemia dataset overview  — parallel stacked bars: cells | tracks per patient
  2. Data availability heatmaps — cells and tracks per patient × receptor
                                  with shared patient-type colour strip
  3. Pleural samples summary    — compact panel (for supplementary material)

Outputs are SVG (vector), suitable for direct inclusion in a LaTeX / Word thesis.
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from utils.config import leukemia_split_results, cellline_results

import numpy as np
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt
from utils import setup_plot_style, FONT_SIZES
setup_plot_style('paper')
import matplotlib.patches as mpatches
import matplotlib.ticker as mticker
from matplotlib.colors import LinearSegmentedColormap
import seaborn as sns
from typing import Dict, List
import re
import warnings
warnings.filterwarnings('ignore')

# Import constants
from utils.constants import (
    UNTREATED_PATIENTS, TREATED_PATIENTS, HEALTHY_SAMPLES,
    RECEPTORS, RECEPTOR_DISPLAY_NAMES, PATIENT_MUTATIONS, PATIENT_LEUKEMIA_SUBTYPES
)
from utils.config import output_dataset_composition

# Colour palette (colour-blind-friendly)
PALETTE = {
    'Untreated': '#2166AC',   # blue
    'Treated':   '#D6604D',   # red-orange
    'Healthy':   '#4DAC26',   # green
}
RECEPTOR_COLOURS = {
    'FLT':  '#4393C3',
    'Tala': '#F4A582',
    'TIM':  '#92C5DE',
    'Vada': '#D6604D',
}
def _receptor_display_name(receptor: str) -> str:
    return RECEPTOR_DISPLAY_NAMES.get(receptor, receptor)

# ── Patient ordering helper ───────────────────────────────────────────────────
def _patient_order(patient_ids):
    """Sort: Healthy → Untreated → Treated; then alphanumeric within group."""
    def _key(pid):
        if pid in HEALTHY_SAMPLES:
            g = 0
        elif pid in TREATED_PATIENTS:
            g = 2
        else:
            g = 1
        num = int(''.join(filter(str.isdigit, pid)) or 0)
        let = ''.join(filter(str.isalpha, pid))
        return (g, num, let)
    return sorted(patient_ids, key=_key)


def _patient_type(pid):
    if pid in HEALTHY_SAMPLES:
        return 'Healthy'
    if pid in TREATED_PATIENTS:
        return 'Treated'
    return 'Untreated'


def _is_pleural_data_folder(folder: Path) -> bool:
    if not folder.is_dir() or folder.name == 'GLOBAL_ANALYSIS':
        return False
    return any(
        f.is_file() and 'Track_Info' not in f.name
        for f in folder.rglob('ROI_C1_*.csv')
    )


def _is_leukemia_patient_folder(folder: Path) -> bool:
    if not folder.is_dir() or folder.name == 'Patient_vs_CellLine_Comparison':
        return False
    if not folder.name.startswith('Patient'):
        return False
    if any(folder.rglob('*_all_tracks_features.csv')):
        return True
    return any(
        f.is_file() and f.suffix == '.csv' and ('ROI' in f.name or 'split' in f.name)
        for f in folder.rglob('*.csv')
    )


def _is_cell_line_folder(folder: Path) -> bool:
    """Detect common cell-line folder names (e.g. 'Cell line - HL60', 'Cell_Lines')."""
    if not folder.is_dir():
        return False
    name = folder.name.replace('_', ' ').lower()
    if any(k in name for k in ('cell line', 'cellline', 'cell lines')):
        # verify it contains expected CSVs
        if any(folder.rglob('*_all_tracks_features.csv')):
            return True
        if any(f.is_file() and f.suffix == '.csv' and ('ROI' in f.name or 'split' in f.name)
               for f in folder.rglob('*.csv')):
            return True
    return False


# ── Shared helper: draw patient-type colour strip ─────────────────────────────
def _draw_type_strip(ax, patients, leukemia_data, show_patient_labels=True):
    """
    Fill ax with a vertical colour strip encoding patient type.
    Adds group labels to the left of the strip.
    """
    type_map  = {'Healthy': 0, 'Untreated': 1, 'Treated': 2}
    type_arr  = np.array([[type_map[leukemia_data[p]['type']]] for p in patients])
    cmap_strip = matplotlib.colors.ListedColormap(
        [PALETTE['Healthy'], PALETTE['Untreated'], PALETTE['Treated']])
    ax.imshow(type_arr, aspect='auto', cmap=cmap_strip,
              vmin=-0.5, vmax=2.5, interpolation='nearest')
    ax.set_xticks([])
    ax.set_yticks(range(len(patients)))
    if show_patient_labels:
        ax.set_yticklabels(patients, fontsize=FONT_SIZES['tick'])
    else:
        ax.set_yticklabels([])
    ax.tick_params(left=False, labelleft=show_patient_labels)
    ax.set_ylim(len(patients) - 0.5, -0.5)
    ax.margins(y=0)

    # Group labels to the left
    group_y = {}
    for i, pid in enumerate(patients):
        t = leukemia_data[pid]['type']
        group_y.setdefault(t, []).append(i)
    for t, ys in group_y.items():
        mid = np.mean(ys)
        ax.text(-0.6, mid, t, ha='right', va='center',
                fontsize=FONT_SIZES['label'], color=PALETTE[t], fontweight='bold',
                transform=ax.get_yaxis_transform())
    ax.spines[:].set_visible(False)


# ── Shared helper: stacked horizontal bar ────────────────────────────────────
def _stacked_barh(ax, patients, receptors, mat, xlabel, title,
                  unit_scale=1, show_yticks=True,
                  edgecolor='white', linewidth=0.4,
                  show_grid=True, antialiased=True):
    """
    Draw a stacked horizontal bar chart.
    mat:        numpy array (n_patients × n_receptors)
    unit_scale: divide values by this for display (e.g. 1000 → ×10³)
    """
    y_pos = np.arange(len(patients))
    left  = np.zeros(len(patients))
    for j, rec in enumerate(receptors):
        vals  = mat[:, j] / unit_scale
        color = RECEPTOR_COLOURS.get(rec, '#888888')
        ax.barh(y_pos, vals, left=left, color=color, label=rec,
            height=0.72, edgecolor=edgecolor, linewidth=linewidth,
            antialiased=antialiased)
        left += vals

    ax.set_xlabel(xlabel, fontsize=FONT_SIZES['label'])
    ax.invert_yaxis()
    ax.set_ylim(len(patients) - 0.5, -0.5)
    ax.margins(y=0)
    if show_grid:
        ax.grid(axis='x', alpha=0.25, linewidth=0.6)
    else:
        ax.grid(False)
    ax.set_axisbelow(True)
    ax.tick_params(axis='x', labelsize=FONT_SIZES['label'])
    if title:
        ax.text(0.0, 1.02, title, transform=ax.transAxes,
                ha='left', va='bottom', fontsize=FONT_SIZES['title'], fontweight='bold')

    if show_yticks:
        ax.set_yticks(y_pos)
        ax.set_yticklabels(patients, fontsize=FONT_SIZES['tick'])
    else:
        ax.set_yticks([])


# ============================================================================
# DATA LOADING
# ============================================================================

def count_pleural_data(analysis_folder: Path) -> Dict:
    print("\n" + "=" * 70)
    print("ANALYZING PLEURAL SAMPLES")
    print("=" * 70)
    sample_data = {}
    if not analysis_folder.exists():
        print(f"  ⚠  Folder not found: {analysis_folder}")
        return sample_data
    sample_folders = sorted(
        [d for d in analysis_folder.iterdir() if _is_pleural_data_folder(d)],
        key=lambda d: d.name,
    )
    print(f"\n  Found {len(sample_folders)} samples")
    for sf in sample_folders:
        name = sf.name
        csv_files = [f for f in sf.glob("**/ROI_C1_*.csv")
                     if 'Track_Info' not in f.name]
        n_cells, total_tracks, track_lengths = len(csv_files), 0, []
        for csv_file in csv_files:
            try:
                df = pd.read_csv(csv_file, header=None)
                if len(df) > 0 and 2 in df.columns:
                    pids = df[2].unique()
                    total_tracks += len(pids)
                    for pid in pids:
                        track_lengths.append(len(df[df[2] == pid]))
            except Exception:
                continue
        sample_data[name] = {
            'n_cells': n_cells, 'n_tracks': total_tracks,
            'track_lengths': track_lengths,
            'avg_tracks_per_cell': total_tracks / n_cells if n_cells else 0,
        }
        print(f"    {name}: {n_cells} cells, {total_tracks} tracks")
    return sample_data


def count_leukemia_data(base_folder: Path, receptors: List[str]) -> Dict:
    print("\n" + "=" * 70)
    print("ANALYZING LEUKEMIA SAMPLES")
    print("=" * 70)
    patient_data = {}
    if not base_folder.exists():
        print(f"  ⚠  Folder not found: {base_folder}")
        return patient_data
    for receptor in receptors:
        receptor_folder = base_folder / receptor
        if not receptor_folder.exists():
            continue
        print(f"\n  Receptor: {receptor}")
        patient_folders = [d for d in receptor_folder.iterdir()
                   if _is_leukemia_patient_folder(d) or _is_cell_line_folder(d)]
        for pf in patient_folders:
            name = pf.name
            # Normalize patient / cell-line identifier:
            # - For cell-line folders remove prefixes like "Cell line - "
            # - For patient folders remove the leading "Patient "
            if _is_cell_line_folder(pf):
                pid = re.sub(r'(?i)^\s*cell[\s_-]*line[\s_:-]*', '', name).strip()
            else:
                pid = name.replace('Patient ', '')
            if pid not in patient_data:
                patient_data[pid] = {
                    'type':      _patient_type(pid),
                    'mutations': PATIENT_MUTATIONS.get(pid, []),
                    'subtype':   PATIENT_LEUKEMIA_SUBTYPES.get(pid, 'Unknown'),
                    'receptors': {},
                }
            roi_folders = [d for d in pf.iterdir() if d.is_dir()]
            csv_files = []
            for rf in roi_folders:
                csv_files.extend(rf.glob("*_all_tracks_features.csv"))
            if not csv_files:
                csv_files = [f for f in pf.glob("**/*.csv")
                             if 'ROI' in f.name or 'split' in f.name]
            n_cells, total_tracks, track_lengths = len(csv_files), 0, []
            for csv_file in csv_files:
                try:
                    df = pd.read_csv(csv_file)
                    if 'Alpha' in df.columns or 'D' in df.columns:
                        total_tracks += len(df)
                    elif 'Track ID' in df.columns or 'particle' in df.columns:
                        col = 'Track ID' if 'Track ID' in df.columns else 'particle'
                        tids = df[col].unique()
                        total_tracks += len(tids)
                        for tid in tids:
                            track_lengths.append(len(df[df[col] == tid]))
                except Exception:
                    continue
            patient_data[pid]['receptors'][receptor] = {
                'n_cells': n_cells, 'n_tracks': total_tracks,
                'track_lengths': track_lengths,
                'avg_tracks_per_cell': total_tracks / n_cells if n_cells else 0,
            }
            print(f"    {pid}: {n_cells} cells, {total_tracks} tracks")
    return patient_data


# ============================================================================
# FIGURE 1 — Leukemia dataset overview
#   [type strip | (A) cells stacked bar | (B) tracks stacked bar]
#   Both panels share patient ordering and receptor colours.
# ============================================================================

def plot_leukemia_overview(leukemia_data: Dict, output_dir: Path):
    """
    Three-column figure:
      type strip | (A) cells per patient by receptor | (B) tracks per patient by receptor
    Patients sorted Healthy → Untreated → Treated.
    """
    if not leukemia_data:
        print("  ⚠  No leukemia data — skipping overview figure")
        return

    patients  = _patient_order(list(leukemia_data.keys()))
    receptors = RECEPTORS
    n_pat     = len(patients)

    # Build matrices (n_patients × n_receptors)
    cell_mat  = np.zeros((n_pat, len(receptors)))
    track_mat = np.zeros((n_pat, len(receptors)))
    for i, pid in enumerate(patients):
        for j, rec in enumerate(receptors):
            if rec in leukemia_data[pid]['receptors']:
                cell_mat[i, j]  = leukemia_data[pid]['receptors'][rec]['n_cells']
                track_mat[i, j] = leukemia_data[pid]['receptors'][rec]['n_tracks']

    # Auto-scale tracks axis
    max_tracks = track_mat.sum(axis=1).max()
    if max_tracks >= 5000:
        track_scale  = 1000
        track_xlabel = 'Number of tracks (×10³)'
    else:
        track_scale  = 1
        track_xlabel = 'Number of tracks'

    # ── layout ───────────────────────────────────────────────────────────────
    fig_h = max(5, 0.40 * n_pat + 1.8)
    fig = plt.figure(figsize=(11.5, fig_h))
    gs  = fig.add_gridspec(1, 3, width_ratios=[0.06, 1, 1], wspace=0.22)
    ax_strip  = fig.add_subplot(gs[0])
    ax_cells  = fig.add_subplot(gs[1])
    ax_tracks = fig.add_subplot(gs[2])

    # ── Patient-type strip ────────────────────────────────────────────────────
    _draw_type_strip(ax_strip, patients, leukemia_data, show_patient_labels=False)

    # ── Panel A: cells ────────────────────────────────────────────────────────
    _stacked_barh(ax_cells, patients, receptors, cell_mat,
                  xlabel='Number of cells',
                  title=None,
                  show_yticks=True,
                  edgecolor='none',
                  linewidth=0,
                  show_grid=False,
                  antialiased=False)
    ax_cells.text(0.0, 1.02, 'A', transform=ax_cells.transAxes,
                  ha='left', va='bottom', fontsize=FONT_SIZES['title'],
                  fontweight='bold')

    # ── Panel B: tracks ───────────────────────────────────────────────────────
    _stacked_barh(ax_tracks, patients, receptors, track_mat,
                  xlabel=track_xlabel,
                  title=None,
                  unit_scale=track_scale,
                  show_yticks=False)
    ax_tracks.text(0.0, 1.02, 'B', transform=ax_tracks.transAxes,
                   ha='left', va='bottom', fontsize=FONT_SIZES['title'],
                   fontweight='bold')

    # ── Shared legends ────────────────────────────────────────────────────────
    rec_handles  = [mpatches.Patch(color=RECEPTOR_COLOURS.get(r, '#888'),
                                   label=_receptor_display_name(r))
                    for r in receptors]

    ax_tracks.legend(handles=rec_handles,
                     loc='upper right',
                     fontsize=FONT_SIZES['legend'],
                     frameon=False,
                     borderaxespad=0.2,
                     handlelength=1.2,
                     labelspacing=0.3)

    out = output_dir / 'leukemia_overview.svg'
    fig.savefig(out, format='svg', bbox_inches='tight')
    print(f"✓  Saved: {out}")
    plt.close(fig)


# ============================================================================
# FIGURE 2 — Data availability heatmaps
#   [type strip | (A) cells heatmap | cb | (B) tracks heatmap | cb]
#   Cells: linear colour scale.  Tracks: log₁₀ colour scale.
# ============================================================================

def plot_leukemia_heatmap(leukemia_data: Dict, output_dir: Path):
    """
    Side-by-side heatmaps for cells (linear) and tracks (log₁₀).
    Shared patient-type colour strip on the left.
    """
    if not leukemia_data:
        print("  ⚠  No leukemia data — skipping heatmap")
        return

    patients  = _patient_order(list(leukemia_data.keys()))
    receptors = RECEPTORS
    n_pat     = len(patients)
    n_rec     = len(receptors)

    # Build matrices
    cell_mat  = np.zeros((n_pat, n_rec))
    track_mat = np.zeros((n_pat, n_rec))
    for i, pid in enumerate(patients):
        for j, rec in enumerate(receptors):
            if rec in leukemia_data[pid]['receptors']:
                cell_mat[i, j]  = leukemia_data[pid]['receptors'][rec]['n_cells']
                track_mat[i, j] = leukemia_data[pid]['receptors'][rec]['n_tracks']

    track_log = np.log10(track_mat + 1)

    cmap_cells  = LinearSegmentedColormap.from_list(
        'cells_hm',  ['#FFFFFF', '#FDD0A2', '#F16913', '#7F2704'])
    cmap_tracks = LinearSegmentedColormap.from_list(
        'tracks_hm', ['#FFFFFF', '#C6DBEF', '#2171B5', '#08306B'])

    # ── layout ───────────────────────────────────────────────────────────────
    fig_h = max(5, 0.40 * n_pat + 2.0)
    fig = plt.figure(figsize=(12, fig_h), constrained_layout=True)
    # [strip | cells_hm | cb_cells | tracks_hm | cb_tracks]
    gs = fig.add_gridspec(
        1, 5,
        width_ratios=[0.035, 1, 0.04, 1, 0.04],
        wspace=0.05,
    )
    ax_strip   = fig.add_subplot(gs[0])
    ax_cells   = fig.add_subplot(gs[1])
    ax_cb_cell = fig.add_subplot(gs[2])
    ax_tracks  = fig.add_subplot(gs[3])
    ax_cb_trk  = fig.add_subplot(gs[4])

    # ── Type strip ────────────────────────────────────────────────────────────
    _draw_type_strip(ax_strip, patients, leukemia_data)

    # ── Inner helper: render one heatmap + colorbar ───────────────────────────
    def _heatmap(ax, ax_cb, mat, display_mat, cmap, vmax, cb_label, is_log):
        im = ax.imshow(mat, aspect='auto', cmap=cmap,
                       interpolation='nearest', vmin=0, vmax=vmax)
        ax.set_xticks(range(n_rec))
        ax.set_xticklabels([_receptor_display_name(r) for r in receptors],
                   fontsize=FONT_SIZES['tick'], fontweight='bold')
        ax.set_yticks([])
        ax.set_xlabel('Receptor', fontsize=FONT_SIZES['label'])

        # Cell annotations
        for i in range(n_pat):
            for j in range(n_rec):
                raw = mat[i, j]
                if display_mat[i, j] == 0:
                    ax.text(j, i, '—', ha='center', va='center',
                            color='#BBBBBB', fontsize=FONT_SIZES['annotation'])
                else:
                    bg      = raw / vmax if vmax > 0 else 0
                    txt_col = 'white' if bg > 0.55 else '#222222'
                    val_str = f'{int(display_mat[i, j]):,}'
                    ax.text(j, i, val_str, ha='center', va='center',
                            fontsize=FONT_SIZES['annotation'], fontweight='bold', color=txt_col)

        # Minor grid between cells
        ax.set_xticks(np.arange(-0.5, n_rec, 1), minor=True)
        ax.set_yticks(np.arange(-0.5, n_pat, 1), minor=True)
        ax.grid(which='minor', color='white', linewidth=0.9)
        ax.tick_params(which='minor', bottom=False, left=False)
        ax.spines[:].set_visible(False)

        # Colorbar
        cb = plt.colorbar(im, cax=ax_cb)
        if is_log:
            tick_v = [t for t in range(7) if t <= vmax + 0.1]
            cb.set_ticks(tick_v)
            cb.set_ticklabels([f'$10^{{{t}}}$' for t in tick_v], fontsize=FONT_SIZES['tick'])
        else:
            cb.ax.tick_params(labelsize=FONT_SIZES['tick'])
        cb.set_label(cb_label, fontsize=FONT_SIZES['label'])

    # ── Panel A: cells (linear scale, annotated with cell counts) ─────────────
    _heatmap(ax_cells, ax_cb_cell,
             mat=cell_mat, display_mat=cell_mat,
             cmap=cmap_cells, vmax=cell_mat.max(),
             cb_label='Number of cells',
             is_log=False)

    # ── Panel B: tracks (log₁₀ colour, annotated with raw track counts) ───────
    _heatmap(ax_tracks, ax_cb_trk,
             mat=track_log, display_mat=track_mat,
             cmap=cmap_tracks, vmax=track_log.max(),
             cb_label='Number of tracks (log₁₀)',
             is_log=True)

    # ── Patient-type legend ───────────────────────────────────────────────────
    type_handles = [mpatches.Patch(color=PALETTE[t], label=t)
                    for t in ['Healthy', 'Untreated', 'Treated']]
    fig.legend(handles=type_handles,
               loc='upper center', ncol=3,
               bbox_to_anchor=(0.53, 1.01),
               fontsize=FONT_SIZES['legend'], frameon=False)

    out = output_dir / 'leukemia_heatmap.svg'
    fig.savefig(out, format='svg')
    print(f"✓  Saved: {out}")
    plt.close(fig)


# ============================================================================
# FIGURE 3 — Pleural samples (compact, for supplementary material)
# ============================================================================

def plot_pleural_supplementary(pleural_data: Dict, output_dir: Path):
    """
    Compact two-panel figure for supplementary:
      (A) Cells per sample  |  (B) Tracks per sample
    """
    if not pleural_data:
        print("  ⚠  No pleural data — skipping supplementary figure")
        return

    samples = sorted(pleural_data.keys())
    labels  = [f'Sample {i + 1}' for i, _ in enumerate(samples)]
    cells   = [pleural_data[s]['n_cells']  for s in samples]
    tracks  = [pleural_data[s]['n_tracks'] for s in samples]

    fig, axes = plt.subplots(1, 2, figsize=(9, 3.5), constrained_layout=True)

    BAR_COLOUR = '#4393C3'

    for ax, vals, xlabel, letter, title_text in [
        (axes[0], cells,  'Number of cells',  'A', None),
        (axes[1], tracks, 'Number of tracks', 'B', None),
    ]:
        bars = ax.barh(labels, vals, color=BAR_COLOUR, alpha=0.85,
                       edgecolor='white', linewidth=0.5)
        ax.set_yticks(range(len(labels)))
        ax.set_yticklabels(labels, fontsize=FONT_SIZES['tick'])
        for bar, v in zip(bars, vals):
            ax.text(v + max(vals) * 0.015, bar.get_y() + bar.get_height() / 2,
                f'{v:,}', va='center', fontsize=FONT_SIZES['annotation'])
        ax.set_xlabel(xlabel, fontsize=FONT_SIZES['label'])
        ax.set_xlim(right=max(vals) * 1.20)
        ax.tick_params(axis='y', labelsize=FONT_SIZES['tick'])
        ax.tick_params(axis='x', labelsize=FONT_SIZES['label'])
        ax.invert_yaxis()
        ax.grid(axis='x', alpha=0.25, linewidth=0.6)
        ax.set_axisbelow(True)
        ax.text(0.0, 1.02, letter, transform=ax.transAxes,
            ha='left', va='bottom', fontsize=FONT_SIZES['title'], fontweight='bold')

    plt.tight_layout()
    out = output_dir / 'pleural_supplementary.svg'
    fig.savefig(out, format='svg')
    print(f"✓  Saved: {out}")
    plt.close(fig)


def plot_cellline_supplementary(cellline_data: Dict, output_dir: Path):
    """
    Compact two-panel figure for cell lines (same layout as pleural supplementary):
      (A) Cells per cell line  |  (B) Tracks per cell line
    Expects `cellline_data` in the same format returned by `count_leukemia_data`.
    """
    if not cellline_data:
        print("  ⚠  No cell-line data — skipping cell-line supplementary figure")
        return

    samples = sorted(cellline_data.keys())
    labels = samples
    # Aggregate across receptors for each cell line
    cells = [sum(cellline_data[s]['receptors'][r]['n_cells']
                  for r in cellline_data[s]['receptors']) for s in samples]
    tracks = [sum(cellline_data[s]['receptors'][r]['n_tracks']
                   for r in cellline_data[s]['receptors']) for s in samples]

    fig, axes = plt.subplots(1, 2, figsize=(9, 3.5), constrained_layout=True)

    BAR_COLOUR = '#92C5DE'

    for ax, vals, xlabel, letter in [
        (axes[0], cells,  'Number of cells',  'A'),
        (axes[1], tracks, 'Number of tracks', 'B'),
    ]:
        bars = ax.barh(labels, vals, color=BAR_COLOUR, alpha=0.9,
                       edgecolor='white', linewidth=0.5)
        ax.set_yticks(range(len(labels)))
        ax.set_yticklabels(labels, fontsize=FONT_SIZES['tick'])
        for bar, v in zip(bars, vals):
            ax.text(v + max(vals) * 0.015 if max(vals) > 0 else v + 1,
                    bar.get_y() + bar.get_height() / 2,
                    f'{int(v):,}', va='center', fontsize=FONT_SIZES['annotation'])
        ax.set_xlabel(xlabel, fontsize=FONT_SIZES['label'])
        ax.set_xlim(right=max(vals) * 1.20 if max(vals) > 0 else 1)
        ax.tick_params(axis='y', labelsize=FONT_SIZES['tick'])
        ax.tick_params(axis='x', labelsize=FONT_SIZES['label'])
        ax.invert_yaxis()
        ax.grid(axis='x', alpha=0.25, linewidth=0.6)
        ax.set_axisbelow(True)
        ax.text(0.0, 1.02, letter, transform=ax.transAxes,
                ha='left', va='bottom', fontsize=FONT_SIZES['title'], fontweight='bold')

    out = output_dir / 'cellline_supplementary.svg'
    fig.savefig(out, format='svg')
    print(f"✓  Saved: {out}")
    plt.close(fig)


# ============================================================================
# MAIN
# ============================================================================

def main():
    print("\n" + "=" * 70)
    print("DATASET COMPOSITION ANALYSIS  —  Leukemia Focus")
    print("=" * 70)

    # ── Paths ─────────────────────────────────────────────────────────────────
    pleural_folder  = Path(r"C:\Users\20203080\OneDrive - TU Eindhoven\Documents\Uni\Thesis\Results\Pleural Samples\Analysis")
    leukemia_folder = Path(r"C:\Users\20203080\OneDrive - TU Eindhoven\Documents\Uni\Thesis\Results\Leukemia_split")

    if not pleural_folder.exists():
        pleural_folder  = Path(r"D:\000 - Data Tijmen\Pleural Samples\Analysis")
    if not leukemia_folder.exists():
        leukemia_folder = leukemia_split_results()

    output_dir = output_dataset_composition()
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"\n  Pleural : {pleural_folder}")
    print(f"  Leukemia: {leukemia_folder}")
    print(f"  Output  : {output_dir}\n")

    # ── Load ──────────────────────────────────────────────────────────────────
    pleural_data  = count_pleural_data(pleural_folder)
    leukemia_data = count_leukemia_data(leukemia_folder, RECEPTORS)

    # ── Figures ───────────────────────────────────────────────────────────────
    print("\n" + "=" * 70)
    print("CREATING FIGURES")
    print("=" * 70)

    plot_leukemia_overview(leukemia_data, output_dir)      # Fig 1
    plot_leukemia_heatmap(leukemia_data, output_dir)       # Fig 2
    plot_pleural_supplementary(pleural_data, output_dir)   # Supp

    # Try to detect a cell-line folder (common locations) and create a small supplementary
    # Prefer configured `cellline_results()` path, fall back to common candidate folders
    cellline_folder = None
    try:
        cfg_cellline = cellline_results()
        if cfg_cellline.exists():
            cellline_folder = cfg_cellline
    except Exception:
        cfg_cellline = None

    if cellline_folder is None:
        cellline_candidates = [
            pleural_folder.parent / 'Cell Lines',
            pleural_folder.parent / 'Cell_Lines',
            leukemia_folder.parent / 'Cell Lines',
            leukemia_folder.parent / 'Cell_Lines',
            leukemia_folder / 'Patient_vs_CellLine_Comparison',
        ]
        for cand in cellline_candidates:
            if cand.exists():
                cellline_folder = cand
                break

    if cellline_folder is not None:
        print(f"  Cell-line folder detected: {cellline_folder}")
        # Only use FLT receptor for cell-line supplementary counts
        cellline_data = count_leukemia_data(cellline_folder, ['FLT'])
        if cellline_data:
            plot_cellline_supplementary(cellline_data, output_dir)
        else:
            print("  No cell-line data found in detected folder — skipping cell-line figure")

    print("\n" + "=" * 70)
    print("✓  Done — all SVG figures written to:")
    print(f"   {output_dir}")
    print("=" * 70)


if __name__ == '__main__':
    main()

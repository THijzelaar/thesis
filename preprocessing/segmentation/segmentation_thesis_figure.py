#!/usr/bin/env python3
"""
Segmentation Thesis Figure
==========================

Create a thesis-style multi-panel figure for the Cellpose segmentation
evaluation:
  A. Dice histogram with sample count and mean Dice annotated
  B. Worst Dice example with image + mask overlay
  C. Best Dice example with image + mask overlay

The script runs Cellpose directly on all image/mask pairs using the manual
hyperparameter settings from ``manual_segmentation_tester.py`` and builds the
figure from that live segmentation run.

By default it looks in the thesis segmentation output folder and saves the
final figure there as SVG and PNG.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from thesis.utils.config import output_segmentation
from thesis.utils.visualization import setup_plot_style, FONT_SIZES
from thesis.preprocessing.segmentation.data_loader import LeukemiaFlDataset
from thesis.preprocessing.segmentation.metrics import SegmentationMetricsComputer
from cellpose import models


setup_plot_style('paper')


DEFAULT_DATA_ROOT = Path(r"D:\Leukemia FL Images")
DEFAULT_RESULTS_ROOT = output_segmentation()
DEFAULT_OUTPUT_NAME = "segmentation_thesis_figure"

MANUAL_SETTINGS = {
    "model_type": "cpsam",
    "use_gpu": True,
    "diameter": 175,
    "flow_threshold": -0.4,
    "cellprob_threshold": -5,
    "normalize": {
        "normalize": True,
        "lowhigh": None,
        "percentile": (10, 75),
        "sharpen_radius": 0,
        "smooth_radius": 0,
        "tile_norm_blocksize": 0,
        "tile_norm_smooth3D": 1,
        "norm3D": False,
        "invert": False,
    },
}


def _resolve_results_root() -> Path:
    fallback = Path(r"C:\Users\20203080\OneDrive - TU Eindhoven\Documents\Uni\Thesis\Results\Segmentation")
    if DEFAULT_RESULTS_ROOT.exists():
        return DEFAULT_RESULTS_ROOT
    if fallback.exists():
        return fallback
    return DEFAULT_RESULTS_ROOT


def _scale_image_for_cellpose(image: np.ndarray) -> np.ndarray:
    image = np.asarray(image)
    if image.ndim == 3:
        if image.shape[0] <= 4:
            image = image[image.shape[0] // 2]
        elif image.shape[-1] <= 4:
            image = image[..., 0]
        else:
            image = image[0]

    if image.ndim != 2:
        image = np.squeeze(image)
        if image.ndim != 2:
            raise ValueError(f'Expected a 2D image, got shape {image.shape}')

    if image.dtype != np.uint8:
        img_min = float(np.min(image))
        img_max = float(np.max(image))
        if img_max > img_min:
            image = ((image - img_min) / (img_max - img_min) * 255).astype(np.uint8)
        else:
            image = np.zeros_like(image, dtype=np.uint8)
    return image


def _normalize_for_display(image: np.ndarray) -> np.ndarray:
    image = np.asarray(image, dtype=np.float32)
    if image.ndim != 2:
        image = np.squeeze(image)
    if image.size == 0:
        return image

    lower = float(np.percentile(image, 1))
    upper = float(np.percentile(image, 99))
    if upper <= lower:
        lower = float(np.min(image))
        upper = float(np.max(image))

    if upper <= lower:
        return np.zeros_like(image, dtype=np.float32)

    scaled = (image - lower) / (upper - lower)
    return np.clip(scaled, 0.0, 1.0)


def _build_combined_dataset(data_root: Path, patients: list[str], random_seed: int):
    datasets = {}
    all_pairs = []

    for patient in patients:
        patient_folder = data_root / patient
        if not patient_folder.exists():
            print(f'  Warning: missing patient folder {patient_folder}')
            continue
        dataset = LeukemiaFlDataset(patient_folder, random_seed=random_seed)
        datasets[patient] = dataset
        all_pairs.extend(dataset.pairs)

    class _CombinedDataset:
        def __init__(self, datasets_map, pairs, seed):
            self.datasets_map = datasets_map
            self.pairs = pairs
            self.seed = seed

        def get_all_pairs(self):
            return self.pairs

        def get_val_pairs(self):
            return self.pairs

        def load_pair(self, pair):
            image_path = Path(pair['image'])
            patient_name = image_path.parent.name
            dataset = self.datasets_map.get(patient_name)
            if dataset is None:
                dataset = LeukemiaFlDataset(image_path.parent, random_seed=self.seed)
                self.datasets_map[patient_name] = dataset
            return dataset.load_pair(pair)

    return _CombinedDataset(datasets, all_pairs, random_seed)


def _run_direct_segmentation(
    data_root: Path,
    patients: list[str],
    random_seed: int,
    model_type: str,
    settings: dict,
):
    combined_dataset = _build_combined_dataset(data_root, patients, random_seed)
    all_pairs = combined_dataset.get_all_pairs()
    if not all_pairs:
        raise ValueError('No image/mask pairs found for direct segmentation')

    print(f'Running live segmentation on {len(all_pairs)} images...')
    model = models.CellposeModel(gpu=settings['use_gpu'], pretrained_model=model_type)

    rows = []
    for idx, pair in enumerate(all_pairs, start=1):
        image, gt_mask = combined_dataset.load_pair(pair)
        if image is None or gt_mask is None:
            print(f'  Skipping {pair.get("name", idx)}: could not load image or mask')
            continue

        image_2d = _scale_image_for_cellpose(image)
        pred_mask, _, _ = model.eval(
            image_2d,
            diameter=int(settings['diameter']),
            flow_threshold=settings['flow_threshold'],
            cellprob_threshold=int(settings['cellprob_threshold']),
            max_size_fraction=1.0,
            channels=[0, 0],
            channel_axis=None,
            normalize=settings['normalize'],
            tile_overlap=0.2,
            augment=True,
        )
        metrics = SegmentationMetricsComputer.compute_all_metrics(gt_mask, pred_mask)

        rows.append({
            'name': pair.get('name', f'Validation image {idx}'),
            'dice': float(metrics.dice_score),
            'iou': float(metrics.iou_score),
            'image': pair['image'].name if isinstance(pair.get('image'), Path) else pair.get('image'),
            'patient': Path(pair['image']).parent.name if pair.get('image') else '',
        })

        print(f'  [{idx}/{len(all_pairs)}] {rows[-1]["name"]}: Dice={metrics.dice_score:.4f}')

    if not rows:
        raise ValueError('Live segmentation produced no valid results')
    return rows


def _comparison_overlay(image: np.ndarray, gt_mask: np.ndarray, pred_mask: np.ndarray) -> np.ndarray:
    display_image = _normalize_for_display(image)
    base = np.stack([display_image, display_image, display_image], axis=-1).astype(np.float32)

    overlay = np.zeros_like(base)
    gt_bool = gt_mask > 0
    pred_bool = pred_mask > 0

    gt_only = gt_bool & ~pred_bool
    pred_only = pred_bool & ~gt_bool
    both = gt_bool & pred_bool

    overlay[gt_only, 1] = 1.0
    overlay[pred_only, 0] = 1.0
    overlay[both, 0:2] = 1.0

    return np.clip(0.85 * base + 0.35 * overlay, 0.0, 1.0)


def _plot_histogram(ax, dice_scores: np.ndarray, mean_dice: float) -> None:
    bins = min(14, max(6, int(np.sqrt(len(dice_scores))) + 1))
    ax.hist(dice_scores, bins=bins, color='#2166AC', edgecolor='white', linewidth=0.8, alpha=0.9)
    ax.axvline(mean_dice, color='#D6604D', linestyle='--', linewidth=2.2)
    ax.set_xlim(0, 1.0)
    ax.set_xlabel('Dice score', fontsize=FONT_SIZES['label'])
    ax.set_ylabel('Number of samples', fontsize=FONT_SIZES['label'])
    ax.set_title('A', loc='left', fontsize=FONT_SIZES['title'], fontweight='bold')
    ax.grid(axis='y', alpha=0.25)

    summary_text = f'n = {len(dice_scores)}\nmean Dice = {mean_dice:.4f}'
    ax.text(
        0.98,
        0.96,
        summary_text,
        transform=ax.transAxes,
        ha='right',
        va='top',
        fontsize=FONT_SIZES['annotation'],
        bbox=dict(boxstyle='round,pad=0.35', facecolor='white', edgecolor='none', alpha=0.82),
    )


def _plot_example(ax, image: np.ndarray, gt_mask: np.ndarray, pred_mask: np.ndarray,
                  label: str, name: str, dice: float) -> None:
    overlay = _comparison_overlay(image, gt_mask, pred_mask)
    ax.imshow(overlay)
    ax.text(0.0, 1.02, label, transform=ax.transAxes,
            ha='left', va='bottom', fontsize=FONT_SIZES['title'], fontweight='bold')
    ax.axis('off')


def create_segmentation_thesis_figure(results_root: Path,
                                      data_root: Path = DEFAULT_DATA_ROOT) -> Path:
    patients = ['Patient 5A', 'Patient 7A']
    random_seed = 42
    model_type = MANUAL_SETTINGS['model_type']

    print('Using manual hyperparameter settings:')
    print(f"  model_type: {model_type}")
    print(f"  diameter: {MANUAL_SETTINGS['diameter']}")
    print(f"  flow_threshold: {MANUAL_SETTINGS['flow_threshold']}")
    print(f"  cellprob_threshold: {MANUAL_SETTINGS['cellprob_threshold']}")

    rows = _run_direct_segmentation(
        data_root=data_root,
        patients=patients,
        random_seed=random_seed,
        model_type=model_type,
        settings=MANUAL_SETTINGS,
    )
    results_df = pd.DataFrame(rows)
    dice_column = 'dice'

    combined_dataset = _build_combined_dataset(data_root, patients, random_seed)
    all_pairs = combined_dataset.get_all_pairs()
    score_values = results_df[dice_column].astype(float).to_numpy()
    best_idx = int(np.nanargmax(score_values))
    worst_idx = int(np.nanargmin(score_values))

    example_rows = {
        'B': results_df.iloc[worst_idx],
        'C': results_df.iloc[best_idx],
    }

    example_data = {}
    for panel_label, row in example_rows.items():
        row_idx = int(row.name)
        if row_idx >= len(all_pairs):
            row_idx = int(np.clip(row_idx, 0, len(all_pairs) - 1))

        pair = all_pairs[row_idx]
        image, gt_mask = combined_dataset.load_pair(pair)
        if image is None or gt_mask is None:
            raise ValueError(f'Failed to load image pair at index {row_idx}')

        image_2d = _scale_image_for_cellpose(image)
        model = models.CellposeModel(gpu=MANUAL_SETTINGS['use_gpu'], pretrained_model=model_type)
        pred_mask, _, _ = model.eval(
            image_2d,
            diameter=int(MANUAL_SETTINGS['diameter']),
            flow_threshold=MANUAL_SETTINGS['flow_threshold'],
            cellprob_threshold=int(MANUAL_SETTINGS['cellprob_threshold']),
            max_size_fraction=1.0,
            channels=[0, 0],
            channel_axis=None,
            normalize=MANUAL_SETTINGS['normalize'],
            tile_overlap=0.2,
            augment=True,
        )

        example_data[panel_label] = {
            'image': image_2d,
            'gt_mask': gt_mask,
            'pred_mask': pred_mask,
            'dice': float(row[dice_column]),
        }

    fig = plt.figure(figsize=(16.5, 6.2))
    gs = fig.add_gridspec(1, 3, width_ratios=[0.9, 1.25, 1.25], wspace=0.18)

    ax_hist = fig.add_subplot(gs[0])
    ax_worst = fig.add_subplot(gs[1])
    ax_best = fig.add_subplot(gs[2])

    _plot_histogram(ax_hist, score_values, float(np.nanmean(score_values)))
    _plot_example(
        ax_worst,
        example_data['B']['image'],
        example_data['B']['gt_mask'],
        example_data['B']['pred_mask'],
        'B',
        '',
        example_data['B']['dice'],
    )
    _plot_example(
        ax_best,
        example_data['C']['image'],
        example_data['C']['gt_mask'],
        example_data['C']['pred_mask'],
        'C',
        '',
        example_data['C']['dice'],
    )

    legend_handles = [
        mpatches.Patch(color='#D6604D', label='Prediction only'),
        mpatches.Patch(color='#4DAC26', label='Ground truth only'),
        mpatches.Patch(color='#FEE08B', label='Overlap'),
    ]
    fig.legend(
        handles=legend_handles,
        loc='lower center',
        ncol=3,
        frameon=False,
        fontsize=FONT_SIZES['legend'],
        bbox_to_anchor=(0.56, -0.01),
    )

    fig.subplots_adjust(bottom=0.18, top=0.94)

    results_root.mkdir(parents=True, exist_ok=True)
    out_base = results_root / DEFAULT_OUTPUT_NAME
    svg_path = out_base.with_suffix('.svg')
    png_path = out_base.with_suffix('.png')

    fig.savefig(svg_path, format='svg', bbox_inches='tight')
    fig.savefig(png_path, dpi=300, bbox_inches='tight')
    plt.close(fig)

    print(f'Saved figure: {svg_path}')
    print(f'Saved figure: {png_path}')
    return svg_path


def main() -> None:
    print('=' * 70)
    print('SEGMENTATION THESIS FIGURE')
    print('=' * 70)

    results_root = _resolve_results_root()
    print(f'Results folder: {results_root}')
    print(f'Data folder   : {DEFAULT_DATA_ROOT}')

    create_segmentation_thesis_figure(results_root=results_root, data_root=DEFAULT_DATA_ROOT)


if __name__ == '__main__':
    main()
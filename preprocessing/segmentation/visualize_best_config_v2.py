#!/usr/bin/env python3
"""
Visualize segmentation using the best configuration found by
`hyperparameter_tuning_v2.py` (best_config_v2.json).

Creates PNG visualizations with: original image, GT overlay, predicted overlay,
and comparison (pred-only red, gt-only green, both yellow).

Usage: run from repository root or this file's folder. It expects the file
`best_config_v2.json` at the path saved by the tuning script. Adjust paths
below if needed.
"""

import json
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

# Use thesis package structure for imports so modules resolve when run as package
from thesis.preprocessing.segmentation.hyperparameter_tuning_v2 import HyperparameterConfig, CellposeSegmenter
from thesis.preprocessing.segmentation.data_loader import LeukemiaFlDataset
from thesis.preprocessing.segmentation.metrics import SegmentationMetricsComputer
from thesis.utils.visualization import setup_plot_style, FONT_SIZES

setup_plot_style('paper')


def load_best_config(path: Path) -> HyperparameterConfig:
    with open(path, 'r') as f:
        d = json.load(f)
    return HyperparameterConfig(
        diameter=d['diameter'],
        flow_threshold=d['flow_threshold'],
        cellprob_threshold=d['cellprob_threshold'],
        norm_percentile_low=d.get('norm_percentile_low', 1.0),
        norm_percentile_high=d.get('norm_percentile_high', 99.0)
    ), d


def ensure_2d_image(img: np.ndarray) -> np.ndarray:
    if img is None:
        return None
    if img.ndim == 2:
        return img
    # if 3D with Z first, take middle slice
    if img.ndim == 3:
        # Many images are (H, W, C) or (Z, H, W). Heuristic:
        if img.shape[0] < 10:
            # Z dimension small -> take middle z
            return img[img.shape[0] // 2]
        # else assume last dim is width or channels
        return img[:, :, 0]
    return img


def create_and_save_viz(image, gt_mask, pred_mask, metrics, out_path: Path, patient: str, idx: int):
    # make 2D
    image_2d = ensure_2d_image(image)
    if image_2d is None:
        return

    if image_2d.ndim == 2:
        image_rgb = np.stack([image_2d, image_2d, image_2d], axis=-1)
    else:
        image_rgb = image_2d

    if image_rgb.max() > 1:
        image_display = image_rgb.astype(np.float32) / 255.0
    else:
        image_display = image_rgb.astype(np.float32)

    alpha_overlay = 0.4

    fig, axes = plt.subplots(2, 2, figsize=(14, 12))
    fig.suptitle(
        f"{patient} - Image {idx}\n"
        f"Dice: {getattr(metrics, 'dice_score', np.nan):.4f} | IoU: {getattr(metrics, 'iou_score', np.nan):.4f}",
        fontsize=FONT_SIZES['subtitle'],
        fontweight='bold'
    )

    axes[0, 0].imshow(image_display, cmap='gray')
    axes[0, 0].set_title('Original Image', fontweight='bold')
    axes[0, 0].axis('off')

    # GT overlay
    axes[0, 1].imshow(image_display, cmap='gray')
    gt_mask_colored = np.zeros((*image_display.shape[:2], 3), dtype=np.float32)
    gt_bool = gt_mask > 0
    gt_mask_colored[gt_bool, 1] = 1.0
    axes[0, 1].imshow(gt_mask_colored, alpha=alpha_overlay)
    axes[0, 1].set_title('Ground Truth Mask Overlay', fontweight='bold')
    axes[0, 1].axis('off')

    # Pred overlay
    axes[1, 0].imshow(image_display, cmap='gray')
    pred_colored = np.zeros((*image_display.shape[:2], 3), dtype=np.float32)
    pred_bool = pred_mask > 0
    pred_colored[pred_bool, 0] = 1.0
    axes[1, 0].imshow(pred_colored, alpha=alpha_overlay)
    axes[1, 0].set_title('Predicted Mask Overlay', fontweight='bold')
    axes[1, 0].axis('off')

    # Comparison
    axes[1, 1].imshow(image_display, cmap='gray')
    comparison = np.zeros((*image_display.shape[:2], 3), dtype=np.float32)
    gt_only = gt_bool & ~pred_bool
    pred_only = pred_bool & ~gt_bool
    both = gt_bool & pred_bool
    comparison[gt_only, 1] = 1.0
    comparison[pred_only, 0] = 1.0
    comparison[both, 0:2] = 1.0
    axes[1, 1].imshow(comparison, alpha=alpha_overlay)

    red_patch = mpatches.Patch(color=[1, 0, 0, alpha_overlay], label='Pred only')
    green_patch = mpatches.Patch(color=[0, 1, 0, alpha_overlay], label='GT only')
    yellow_patch = mpatches.Patch(color=[1, 1, 0, alpha_overlay], label='Both')
    axes[1, 1].legend(handles=[red_patch, green_patch, yellow_patch], loc='upper right')
    axes[1, 1].set_title('Comparison (Red=Pred, Green=GT, Yellow=Both)', fontweight='bold')
    axes[1, 1].axis('off')

    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=150, bbox_inches='tight')
    plt.close()


def main():
    # Paths - default to thesis folder structure (override if needed)
    thesis_root = Path(__file__).resolve().parents[2]
    best_config_path = thesis_root / "Results" / "Segmentation" / "best_config_v2.json"
    # Dataset often resides outside the repo; keep local default but allow override
    data_root = Path(r"D:\Leukemia FL Images")
    output_dir = thesis_root / "Results" / "Segmentation" / "visualizations_v2"

    if not best_config_path.exists():
        print(f"Best config not found: {best_config_path}")
        return

    try:
        best_config, meta = load_best_config(best_config_path)
    except Exception as e:
        print(f"Could not read best config: {e}")
        return

    patients = meta.get('patients', ['Patient 5A', 'Patient 7A'])

    print(f"Loaded best config: {best_config}")

    # Initialize segmenter
    try:
        segmenter = CellposeSegmenter(model_type=meta.get('method', 'cpsam'), use_gpu=True)
    except Exception as e:
        print(f"Error initializing CellposeSegmenter: {e}\nEnsure 'cellpose' is installed and GPU is available if requested.")
        return

    # Load datasets
    patient_datasets = {}
    for p in patients:
        pfolder = data_root / p
        if not pfolder.exists():
            print(f"WARNING: patient folder not found: {pfolder}")
            continue
        try:
            ds = LeukemiaFlDataset(pfolder, random_seed=meta.get('seed', 42))
            patient_datasets[p] = ds
            print(f"Loaded dataset for {p} with {len(ds.get_val_pairs())} validation images")
        except Exception as e:
            print(f"Error loading dataset {p}: {e}")

    if not patient_datasets:
        print("No datasets loaded - aborting")
        return

    # Iterate val images and create visualizations (limit per patient)
    for patient, ds in patient_datasets.items():
        val_pairs = ds.get_val_pairs()
        max_viz = 5
        count = 0
        for idx, pair in enumerate(val_pairs):
            if count >= max_viz:
                break
            image, gt_mask = ds.load_pair(pair)
            if image is None or gt_mask is None:
                continue

            # scale
            im_min, im_max = image.min(), image.max()
            if im_max > im_min:
                image_scaled = ((image - im_min) / (im_max - im_min) * 255).astype(np.uint8)
            else:
                image_scaled = np.zeros_like(image, dtype=np.uint8)

            # run cellpose
            try:
                pred = segmenter.segment(
                    image_scaled,
                    best_config.diameter,
                    best_config.flow_threshold,
                    best_config.cellprob_threshold,
                    best_config.norm_percentile_low,
                    best_config.norm_percentile_high
                )
            except Exception as e:
                print(f"Segmentation failed for {patient} image {idx}: {e}")
                continue

            metrics = SegmentationMetricsComputer.compute_all_metrics(gt_mask, pred)

            out_name = f"{patient.replace(' ', '_')}_val_{idx:03d}_dice_{getattr(metrics, 'dice_score', 0):.4f}.png"
            out_path = output_dir / out_name
            create_and_save_viz(image_scaled, gt_mask, pred, metrics, out_path, patient, idx)
            print(f"Saved visualization: {out_path}")
            count += 1


if __name__ == '__main__':
    main()
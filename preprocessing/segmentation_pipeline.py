"""
Cellpose Segmentation Pipeline
================================
Grid-search optimal Cellpose hyperparameters on a training split,
then validate the best configuration on a held-out test set.

Usage::

    cd results/preprocessing
    python segmentation_pipeline.py
"""

import sys
import json
from pathlib import Path
from typing import Dict, List, Tuple
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.colors import ListedColormap
from scipy import ndimage
from tifffile import imread as tiff_imread
import numpy as np
import pandas as pd

# Use package-style imports to follow the thesis folder layout
from thesis.utils import setup_plot_style, FONT_SIZES, DEFAULT_SAVE_DPI, output_segmentation

try:
    from thesis.preprocessing.segmentation.data_loader import LeukemiaFlDataset
except Exception:
    LeukemiaFlDataset = None


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

DEFAULT_DATA_ROOT = Path(r"D:\Leukemia FL Images")
DEFAULT_PATIENTS = ["Patient 5A", "Patient 7A"]
DEFAULT_OUTPUT = Path("cellpose_results")

MODEL_TYPE = "cpsam"
USE_GPU = True
RANDOM_SEED = 42

# Adaptive search ranges - wider initial ranges for coarse-to-fine search
DIAMETER_RANGE_COARSE = (50, 300, 30)
FLOW_THRESHOLD_RANGE_COARSE = (0.1, 0.8, 0.15)
CELLPROB_THRESHOLD_RANGE_COARSE = (-2, 2, 1)

# Fine search ranges around best from coarse stage
DIAMETER_RANGE_FINE = None  # Set dynamically
FLOW_THRESHOLD_RANGE_FINE = None  # Set dynamically
CELLPROB_THRESHOLD_RANGE_FINE = None  # Set dynamically

CHANNEL_MODE = "left"
NUM_REFINEMENT_STAGES = 2


# ---------------------------------------------------------------------------
# Dataset helpers
# ---------------------------------------------------------------------------

def _load_pair_from_dataset(dataset, pair: Dict) -> Tuple[np.ndarray, np.ndarray]:
    """Load image and mask arrays for a dataset pair."""
    image, mask = dataset.load_pair(pair)
    return image, mask


def prepare_image_for_cellpose(image: np.ndarray) -> np.ndarray:
    """Convert a loaded image to a 2D grayscale array Cellpose can segment reliably."""
    image = np.asarray(image)

    if image.ndim == 2:
        return image

    if image.ndim == 3:
        shape_sorted = sorted(enumerate(image.shape), key=lambda x: x[1], reverse=True)
        spatial_dims = sorted([shape_sorted[0][0], shape_sorted[1][0]])

        if spatial_dims == [1, 2]:
            image = image[0, :, :]
        elif spatial_dims == [0, 1]:
            image = image[:, :, 0]
        else:
            image = image[0]

        return prepare_image_for_cellpose(image)

    # Fallback for higher-dimensional inputs.
    return prepare_image_for_cellpose(np.squeeze(image))


def discover_images(data_root: Path, patients: List[str],
                    channel_mode: str = "left") -> List[Tuple[np.ndarray, np.ndarray]]:
    """Load (image, mask) pairs from patient folders.

    Supports both:
    - the example ROISet-based layout used by Segmentation/data_loader.py
    - the older images/masks subfolder layout
    """
    pairs = []
    for patient in patients:
        patient_dir = data_root / patient
        if not patient_dir.exists():
            print(f"  Warning: {patient_dir} not found")
            continue

        if LeukemiaFlDataset is not None:
            try:
                dataset = LeukemiaFlDataset(patient_dir, random_seed=RANDOM_SEED)
                for pair in dataset.get_train_pairs() + dataset.get_val_pairs():
                    image, mask = _load_pair_from_dataset(dataset, pair)
                    if image is not None and mask is not None:
                        pairs.append((prepare_image_for_cellpose(image), mask))
        
            except Exception as exc:
                print(f"  Warning: ROISet loader failed for {patient_dir.name}: {exc}")

        img_dir = patient_dir / "images"
        mask_dir = patient_dir / "masks"
        if not img_dir.exists() or not mask_dir.exists():
            continue

        for img_path in sorted(img_dir.glob("*.tif")):
            mask_path = mask_dir / img_path.name
            if not mask_path.exists() or tiff_imread is None:
                continue
            try:
                image = tiff_imread(str(img_path))
                mask = tiff_imread(str(mask_path))
                pairs.append((prepare_image_for_cellpose(image), mask))
            except Exception as exc:
                print(f"  Warning: failed to load {img_path.name}: {exc}")
            
    return pairs


def train_val_split(pairs: List[Tuple], val_frac: float = 0.2,
                    seed: int = RANDOM_SEED) -> Tuple[List, List]:
    rng = np.random.RandomState(seed)
    idx = rng.permutation(len(pairs))
    n_val = max(1, int(len(pairs) * val_frac))
    val_idx = set(idx[:n_val])
    train = [p for i, p in enumerate(pairs) if i not in val_idx]
    val = [p for i, p in enumerate(pairs) if i in val_idx]
    return train, val


def save_split_images(pairs: List[Tuple], output_dir: Path) -> None:
    """Save left half of each image without modifying pixel values."""
    from tifffile import imwrite as tiff_imwrite
    
    split_dir = output_dir / "split_left_halves"
    split_dir.mkdir(parents=True, exist_ok=True)
    
    print(f"Saving left-half splits of {len(pairs)} images to {split_dir}...")
    
    for idx, (img, _) in enumerate(pairs):
        left_half = img
        
        # Save without modification (preserve pixel values as-is)
        filename = split_dir / f"split_left_{idx:04d}.tif"
        tiff_imwrite(str(filename), left_half)
        
        if (idx + 1) % max(1, len(pairs) // 5) == 0 or idx == len(pairs) - 1:
            print(f"  Saved {idx + 1}/{len(pairs)} left-half images")
    
    print(f"All left-half images saved to {split_dir}")


# ---------------------------------------------------------------------------
# Hyperparameter search (requires cellpose)
# ---------------------------------------------------------------------------

def build_param_grid(diameter_range: Tuple, flow_range: Tuple, 
                    cellprob_range: Tuple) -> List[Dict]:
    """Build parameter grid from ranges."""
    from itertools import product
    diameters = list(range(int(diameter_range[0]), int(diameter_range[1]) + 1, int(diameter_range[2])))
    flows = [round(x, 2) for x in np.arange(flow_range[0], flow_range[1] + 0.01, flow_range[2])]
    cellprobs = list(range(int(cellprob_range[0]), int(cellprob_range[1]) + 1, int(cellprob_range[2])))
    return [{"diameter": d, "flow_threshold": f, "cellprob_threshold": c, "max_size_fraction": 1.0}
            for d, f, c in product(diameters, flows, cellprobs)]


def get_refined_range(best_value: float, current_range: Tuple, refinement_factor: float = 0.5) -> Tuple:
    """Create a refined range around the best value with smaller step size."""
    min_val, max_val, step = current_range
    range_width = (max_val - min_val) * refinement_factor
    new_min = max(min_val, best_value - range_width / 2)
    new_max = min(max_val, best_value + range_width / 2)
    new_step = max(step * 0.25, (new_max - new_min) / 6)  # Smaller steps, but at least 6 points

    # Keep integer-valued ranges usable after refinement.
    if all(float(v).is_integer() for v in current_range):
        new_step = max(1, int(round(new_step)))

    return (new_min, new_max, new_step)


def visualize_grid_search_results(results_df: pd.DataFrame, output: Path, stage: int) -> None:
    """Create heatmaps and summary plots for grid search results."""
    output_dir = output / f"visualizations_stage_{stage}"
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Create a comprehensive figure
    fig = plt.figure(figsize=(16, 10))
    
    # Heatmap: Diameter vs Flow Threshold (averaged over cellprob)
    ax1 = plt.subplot(2, 3, 1)
    pivot_df = results_df.groupby(['diameter', 'flow_threshold'])['iou'].mean().unstack()
    im1 = ax1.imshow(pivot_df, aspect='auto', cmap='YlGn', interpolation='nearest')
    ax1.set_xlabel('Flow Threshold')
    ax1.set_ylabel('Diameter')
    ax1.set_title(f'Mean IoU: Diameter vs Flow Threshold (Stage {stage})')
    ax1.set_xticklabels([f'{x:.2f}' for x in pivot_df.columns], rotation=45)
    ax1.set_yticklabels([f'{int(x)}' for x in pivot_df.index])
    plt.colorbar(im1, ax=ax1)
    
    # Heatmap: Diameter vs Cellprob Threshold
    ax2 = plt.subplot(2, 3, 2)
    pivot_df2 = results_df.groupby(['diameter', 'cellprob_threshold'])['iou'].mean().unstack()
    im2 = ax2.imshow(pivot_df2, aspect='auto', cmap='YlGn', interpolation='nearest')
    ax2.set_xlabel('Cellprob Threshold')
    ax2.set_ylabel('Diameter')
    ax2.set_title(f'Mean IoU: Diameter vs Cellprob Threshold (Stage {stage})')
    ax2.set_xticklabels([f'{int(x)}' for x in pivot_df2.columns], rotation=45)
    ax2.set_yticklabels([f'{int(x)}' for x in pivot_df2.index])
    plt.colorbar(im2, ax=ax2)
    
    # Distribution of IoU scores
    ax3 = plt.subplot(2, 3, 3)
    ax3.hist(results_df['iou'], bins=30, color='steelblue', edgecolor='black', alpha=0.7)
    ax3.axvline(results_df['iou'].mean(), color='red', linestyle='--', linewidth=2, label=f'Mean: {results_df["iou"].mean():.4f}')
    ax3.axvline(results_df['iou'].max(), color='green', linestyle='--', linewidth=2, label=f'Max: {results_df["iou"].max():.4f}')
    ax3.set_xlabel('IoU Score')
    ax3.set_ylabel('Frequency')
    ax3.set_title(f'IoU Score Distribution (Stage {stage})')
    ax3.legend()
    
    # Top 10 configurations
    ax4 = plt.subplot(2, 3, 4)
    top_10 = results_df.nlargest(10, 'iou').reset_index(drop=True)
    y_pos = np.arange(len(top_10))
    colors = plt.cm.Greens(np.linspace(0.4, 0.9, len(top_10)))
    bars = ax4.barh(y_pos, top_10['iou'].values, color=colors)
    ax4.set_yticks(y_pos)
    ax4.set_yticklabels([f"D:{int(row['diameter'])} F:{row['flow_threshold']:.2f} C:{int(row['cellprob_threshold'])}" 
                         for _, row in top_10.iterrows()], fontsize=FONT_SIZES['annotation'])
    ax4.set_xlabel('IoU Score')
    ax4.set_title(f'Top 10 Configurations (Stage {stage})')
    ax4.invert_yaxis()
    for i, (bar, iou) in enumerate(zip(bars, top_10['iou'].values)):
        ax4.text(iou + 0.002, i, f'{iou:.4f}', va='center', fontsize=FONT_SIZES['annotation'])
    
    # Parameter importance: Flow Threshold effect
    ax5 = plt.subplot(2, 3, 5)
    flow_effect = results_df.groupby('flow_threshold')['iou'].agg(['mean', 'std'])
    ax5.errorbar(flow_effect.index, flow_effect['mean'], yerr=flow_effect['std'], 
                 marker='o', capsize=5, capthick=2, linewidth=2, markersize=8)
    ax5.set_xlabel('Flow Threshold')
    ax5.set_ylabel('Mean IoU (±std)')
    ax5.set_title(f'Flow Threshold Effect (Stage {stage})')
    ax5.grid(True, alpha=0.3)
    
    # Parameter importance: Diameter effect
    ax6 = plt.subplot(2, 3, 6)
    diam_effect = results_df.groupby('diameter')['iou'].agg(['mean', 'std'])
    ax6.errorbar(diam_effect.index, diam_effect['mean'], yerr=diam_effect['std'], 
                 marker='s', capsize=5, capthick=2, linewidth=2, markersize=8, color='orange')
    ax6.set_xlabel('Diameter')
    ax6.set_ylabel('Mean IoU (±std)')
    ax6.set_title(f'Diameter Effect (Stage {stage})')
    ax6.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(output_dir / 'grid_search_analysis.png', dpi=300, bbox_inches='tight')
    print(f"  Saved grid search visualization to {output_dir / 'grid_search_analysis.png'}")
    plt.close()


def save_segmentation_examples(val_pairs: List[Tuple], best_params: Dict, worst_params: Dict, 
                               output: Path, model) -> None:
    """Save best and worst segmentation examples."""
    examples_dir = output / "segmentation_examples"
    examples_dir.mkdir(parents=True, exist_ok=True)
    
    from cellpose import metrics as cp_metrics
    
    best_ious = []
    worst_ious = []
    
    for idx, (img, gt) in enumerate(val_pairs[:5]):  # Show first 5 examples
        
        # Get best prediction
        best_pred, _, _ = model.eval(
            img, diameter=int(best_params["diameter"]),
            flow_threshold=best_params["flow_threshold"],
            cellprob_threshold=int(best_params["cellprob_threshold"]),
            max_size_fraction=best_params["max_size_fraction"],
            channel_axis=None,
        )
        best_iou = cp_metrics.aggregated_jaccard_index([gt], [best_pred])
        best_ious.append(best_iou)
        
        # Get worst prediction
        worst_pred, _, _ = model.eval(
            img, diameter=int(worst_params["diameter"]),
            flow_threshold=worst_params["flow_threshold"],
            cellprob_threshold=int(worst_params["cellprob_threshold"]),
            max_size_fraction=worst_params["max_size_fraction"],
            channel_axis=None,
        )
        worst_iou = cp_metrics.aggregated_jaccard_index([gt], [worst_pred])
        worst_ious.append(worst_iou)
        
        # Create comparison figure
        fig, axes = plt.subplots(2, 3, figsize=(15, 10))
        fig.suptitle(f'Segmentation Example {idx + 1}', fontsize=FONT_SIZES['subtitle'], fontweight='bold')
        
        # Original image
        axes[0, 0].imshow(img, cmap='gray')
        axes[0, 0].set_title('Original Image')
        axes[0, 0].axis('off')
        
        # Ground truth
        axes[0, 1].imshow(gt, cmap='nipy_spectral')
        axes[0, 1].set_title('Ground Truth Mask')
        axes[0, 1].axis('off')
        
        # Best prediction
        axes[0, 2].imshow(best_pred, cmap='nipy_spectral')
        axes[0, 2].set_title(f'Best Prediction\nIoU: {best_iou:.4f}\nD:{int(best_params["diameter"])} F:{best_params["flow_threshold"]:.2f}')
        axes[0, 2].axis('off')
        
        # Ground truth overlay on image
        axes[1, 0].imshow(img, cmap='gray', alpha=0.7)
        axes[1, 0].contour(gt, colors='green', linewidths=2)
        axes[1, 0].set_title('Ground Truth Overlay')
        axes[1, 0].axis('off')
        
        # Best overlay on image
        axes[1, 1].imshow(img, cmap='gray', alpha=0.7)
        axes[1, 1].contour(best_pred, colors='blue', linewidths=2)
        axes[1, 1].set_title(f'Best Prediction Overlay\nIoU: {best_iou:.4f}')
        axes[1, 1].axis('off')
        
        # Worst overlay on image
        axes[1, 2].imshow(img, cmap='gray', alpha=0.7)
        axes[1, 2].contour(worst_pred, colors='red', linewidths=2)
        axes[1, 2].set_title(f'Worst Prediction Overlay\nIoU: {worst_iou:.4f}\nD:{int(worst_params["diameter"])} F:{worst_params["flow_threshold"]:.2f}')
        axes[1, 2].axis('off')
        
        plt.tight_layout()
        plt.savefig(examples_dir / f'example_{idx:02d}_comparison.png', dpi=300, bbox_inches='tight')
        print(f"  Saved example {idx + 1} comparison to {examples_dir / f'example_{idx:02d}_comparison.png'}")
        plt.close()
    
    # Summary statistics
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    
    examples_range = list(range(1, len(best_ious) + 1))
    axes[0].plot(examples_range, best_ious, 'g-o', label='Best Config', linewidth=2, markersize=8)
    axes[0].plot(examples_range, worst_ious, 'r-s', label='Worst Config', linewidth=2, markersize=8)
    axes[0].fill_between(examples_range, worst_ious, best_ious, alpha=0.2, color='gray')
    axes[0].set_xlabel('Example Image')
    axes[0].set_ylabel('IoU Score')
    axes[0].set_title('Best vs Worst Configuration Performance')
    axes[0].legend(fontsize=FONT_SIZES['label'])
    axes[0].grid(True, alpha=0.3)
    axes[0].set_ylim([0, 1])
    
    # Improvement
    improvement = np.array(best_ious) - np.array(worst_ious)
    colors = ['green' if x > 0 else 'red' for x in improvement]
    axes[1].bar(examples_range, improvement, color=colors, alpha=0.7, edgecolor='black')
    axes[1].axhline(0, color='black', linestyle='-', linewidth=0.8)
    axes[1].set_xlabel('Example Image')
    axes[1].set_ylabel('IoU Improvement (Best - Worst)')
    axes[1].set_title(f'Configuration Performance Difference\nAvg Improvement: {np.mean(improvement):.4f}')
    axes[1].grid(True, alpha=0.3, axis='y')
    
    plt.tight_layout()
    plt.savefig(examples_dir / 'examples_summary.png', dpi=300, bbox_inches='tight')
    print(f"  Saved examples summary to {examples_dir / 'examples_summary.png'}")
    plt.close()


def evaluate_config(model, images, masks, params: Dict) -> float:
    """Run cellpose with given params and return mean IoU."""
    from cellpose import metrics as cp_metrics
    ious = []
    for img, gt in zip(images, masks):
        pred, _, _ = model.eval(
            img, diameter=int(params["diameter"]),
            flow_threshold=params["flow_threshold"],
            cellprob_threshold=int(params["cellprob_threshold"]),
            max_size_fraction=params["max_size_fraction"],
            channel_axis=None,
        )
        iou = cp_metrics.aggregated_jaccard_index([gt], [pred])
        ious.append(iou)
    return float(np.mean(ious)) if ious else 0.0


def run_adaptive_grid_search(train_pairs: List[Tuple], output: Path) -> Tuple[Dict, Dict]:
    """Run multi-stage adaptive grid search: coarse search then refinement stages."""
    from cellpose import models
    
    model = models.CellposeModel(gpu=USE_GPU, pretrained_model=MODEL_TYPE)

    images = [p[0] for p in train_pairs]
    masks = [p[1] for p in train_pairs]

    all_results = []
    best_params = {}
    worst_params = {}
    best_score = -1
    worst_score = 2
    
    # Stage 1: Coarse search
    print(f"  Stage 1 (Coarse): Diameter {DIAMETER_RANGE_COARSE}, Flow {FLOW_THRESHOLD_RANGE_COARSE}, Cellprob {CELLPROB_THRESHOLD_RANGE_COARSE}")
    grid = build_param_grid(DIAMETER_RANGE_COARSE, FLOW_THRESHOLD_RANGE_COARSE, CELLPROB_THRESHOLD_RANGE_COARSE)
    print(f"    Testing {len(grid)} configurations...")
    
    for params in grid:
        score = evaluate_config(model, images, masks, params)
        all_results.append({**params, "iou": score, "stage": 1})
        if score > best_score:
            best_score = score
            best_params = params.copy()
        if score < worst_score:
            worst_score = score
            worst_params = params.copy()
    
    # Refinement stages
    diameter_range = DIAMETER_RANGE_COARSE
    flow_range = FLOW_THRESHOLD_RANGE_COARSE
    cellprob_range = CELLPROB_THRESHOLD_RANGE_COARSE
    
    for stage in range(2, NUM_REFINEMENT_STAGES + 1):
        # Refine around best configuration
        diameter_range = get_refined_range(best_params["diameter"], diameter_range)
        flow_range = get_refined_range(best_params["flow_threshold"], flow_range)
        cellprob_range = get_refined_range(best_params["cellprob_threshold"], cellprob_range)
        
        print(f"  Stage {stage} (Refinement): Diameter {diameter_range}, Flow {flow_range}, Cellprob {cellprob_range}")
        grid = build_param_grid(diameter_range, flow_range, cellprob_range)
        print(f"    Testing {len(grid)} configurations...")
        
        for params in grid:
            score = evaluate_config(model, images, masks, params)
            all_results.append({**params, "iou": score, "stage": stage})
            if score > best_score:
                best_score = score
                best_params = params.copy()
            if score < worst_score:
                worst_score = score
                worst_params = params.copy()
    
    # Save all results
    results_df = pd.DataFrame(all_results)
    results_df.to_csv(output / "grid_search_results_detailed.csv", index=False)
    
    # Visualize results for each stage
    for stage in range(1, NUM_REFINEMENT_STAGES + 1):
        stage_df = results_df[results_df['stage'] == stage]
        visualize_grid_search_results(stage_df, output, stage)
    
    # Summary statistics
    summary_stats = results_df.groupby('stage').agg({
        'iou': ['min', 'max', 'mean', 'std', 'count']
    }).round(4)
    print(f"\n  Search Statistics:\n{summary_stats}")
    summary_stats.to_csv(output / "search_statistics.csv")
    
    print(f"\n  Best IoU: {best_score:.4f}")
    print(f"  Best params: {best_params}")
    print(f"  Worst IoU: {worst_score:.4f}")
    print(f"  Worst params: {worst_params}")
    
    return best_params, worst_params


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------

def validate_best_config(val_pairs: List[Tuple], best_params: Dict, worst_params: Dict,
                         output: Path, model) -> float:
    from cellpose import metrics as cp_metrics

    ious = []
    for img, gt in val_pairs:
        pred, _, _ = model.eval(
            img, diameter=int(best_params["diameter"]),
            flow_threshold=best_params["flow_threshold"],
            cellprob_threshold=int(best_params["cellprob_threshold"]),
            max_size_fraction=best_params["max_size_fraction"],
            channel_axis=None,
        )
        iou = cp_metrics.aggregated_jaccard_index([gt], [pred])
        ious.append(iou)

    mean_iou = float(np.mean(ious)) if ious else 0.0
    pd.DataFrame({"iou": ious}).to_csv(output / "validation_ious.csv", index=False)
    print(f"  Validation IoU: {mean_iou:.4f} (n={len(ious)})")
    
    # Save segmentation examples
    print("\n  Generating segmentation examples...")
    save_segmentation_examples(val_pairs, best_params, worst_params, output, model)
    
    return mean_iou


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main(data_root: Path = DEFAULT_DATA_ROOT,
         patients: List[str] = None,
         output: Path = DEFAULT_OUTPUT):

    if patients is None:
        patients = DEFAULT_PATIENTS

    output.mkdir(parents=True, exist_ok=True)

    print("=" * 60)
    print("CELLPOSE SEGMENTATION PIPELINE - ADAPTIVE SEARCH")
    print("=" * 60)
    print(f"Patients: {patients}")
    print(f"Model:    {MODEL_TYPE}")
    print(f"Output:   {output}\n")

    pairs = discover_images(data_root, patients, CHANNEL_MODE)
    if not pairs:
        print("No image/mask pairs found.")
        return

    print(f"Found {len(pairs)} image/mask pairs")
    
    # Save left-half splits of all images
    print("\n" + "=" * 60)
    print("SAVING SPLIT IMAGES")
    print("=" * 60)
    save_split_images(pairs, output)
    
    train, val = train_val_split(pairs)
    
    # Quick test: use only 1 training image
    #train = train[:1]
    
    print(f"Train: {len(train)}, Validation: {len(val)}\n")

    print("=" * 60)
    print("ADAPTIVE HYPERPARAMETER SEARCH")
    print("=" * 60)
    best, worst = run_adaptive_grid_search(train, output)

    with open(output / "best_config.json", "w") as f:
        json.dump(best, f, indent=2)
    
    with open(output / "worst_config.json", "w") as f:
        json.dump(worst, f, indent=2)

    print("\n" + "=" * 60)
    print("VALIDATION")
    print("=" * 60)
    from cellpose import models
    model = models.CellposeModel(gpu=USE_GPU, pretrained_model=MODEL_TYPE)
    validate_best_config(val, best, worst, output, model)

    print(f"\nResults saved to {output}")


if __name__ == "__main__":
    # Lazy import for image reading (only needed at runtime)
    from matplotlib.pyplot import imread as plt_imread
    main()
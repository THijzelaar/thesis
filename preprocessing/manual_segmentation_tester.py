"""
Manual Segmentation Tester
==========================
Test custom Cellpose hyperparameters interactively without running full grid search.

Usage::

    python manual_segmentation_tester.py
    
Then adjust settings in the SETTINGS dict below and run again to see results.
"""

import sys
import json
import contextlib
import io
from pathlib import Path
from typing import List, Tuple
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from utils import setup_plot_style, DEFAULT_SAVE_DPI

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
try:
    from Segmentation.data_loader import LeukemiaFlDataset
except ImportError:
    LeukemiaFlDataset = None

from tifffile import imread as tiff_imread
from thesis.utils.visualization import setup_plot_style, FONT_SIZES


# ---------------------------------------------------------------------------
# SETTINGS - EDIT THESE TO TEST DIFFERENT CONFIGURATIONS
# ---------------------------------------------------------------------------

SETTINGS = {
    # Data
    "data_root": Path(r"D:\Leukemia FL Images"),
    "patients": ["Patient 5A", "Patient 7A"],
    "random_seed": 42,
    
    # Model
    "model_type": "nuclei",  # or "cyto", "cyto2", "nuclei"
    "use_gpu": True,
    
    # Segmentation parameters to test
    "diameter": 150,                  # Cell diameter in pixels (typical: 50-300)
    "flow_threshold": 0.8,            # Flow confidence threshold (typical: 0.1-0.8)
    "cellprob_threshold": -5,         # Cell probability threshold (typical: -2 to 2)

    # Normalization options passed directly to Cellpose.
    # Set "normalize" to False to disable normalization completely.
    "normalize": {
        "normalize": True,
        "lowhigh": None,
        "percentile": (10,99),
        "sharpen_radius": 0,
        "smooth_radius": 0,
        "tile_norm_blocksize": 0,
        "tile_norm_smooth3D": 1,
        "norm3D": False,
        "invert": False,
    },
    
    # Visualization
    "num_examples": 5,                # How many images to show results for
    "save_results": True,             # Save figures to disk
    "output_dir": Path("manual_segmentation_results"),
}


# ---------------------------------------------------------------------------
# Helpers (copied from segmentation_pipeline.py)
# ---------------------------------------------------------------------------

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

    return prepare_image_for_cellpose(np.squeeze(image))


def _load_pair_from_dataset(dataset, pair: dict) -> Tuple[np.ndarray, np.ndarray]:
    """Load image and mask arrays for a dataset pair."""
    image, mask = dataset.load_pair(pair)
    return image, mask


def _to_scalar_iou(value) -> float:
    """Convert Cellpose IoU output to a plain float for storage and formatting."""
    array_value = np.asarray(value)
    if array_value.size == 0:
        return 0.0
    if array_value.size == 1:
        return float(array_value.reshape(-1)[0])
    return float(array_value.mean())


def discover_images(data_root: Path, patients: List[str]) -> List[Tuple[np.ndarray, np.ndarray]]:
    """Load (image, mask) pairs from patient folders."""
    pairs = []
    for patient in patients:
        patient_dir = data_root / patient
        if not patient_dir.exists():
            print(f"  Warning: {patient_dir} not found")
            continue

        if LeukemiaFlDataset is not None:
            try:
                with contextlib.redirect_stdout(io.StringIO()):
                    dataset = LeukemiaFlDataset(patient_dir, random_seed=SETTINGS["random_seed"])
                for pair in dataset.pairs:
                    image, mask = _load_pair_from_dataset(dataset, pair)
                    if image is not None and mask is not None:
                        pairs.append((prepare_image_for_cellpose(image), mask))
                continue
            except Exception as exc:
                print(f"  Warning: ROISet loader failed for {patient_dir.name}: {exc}")

        img_dir = patient_dir / "images"
        mask_dir = patient_dir / "masks"
        if not img_dir.exists() or not mask_dir.exists():
            continue

        for img_path in sorted(img_dir.glob("*.tif")):
            mask_path = mask_dir / img_path.name
            if not mask_path.exists():
                continue
            try:
                image = tiff_imread(str(img_path))
                mask = tiff_imread(str(mask_path))
                pairs.append((prepare_image_for_cellpose(image), mask))
            except Exception as exc:
                print(f"  Warning: failed to load {img_path.name}: {exc}")
    
    return pairs





# ---------------------------------------------------------------------------
# Testing function
# ---------------------------------------------------------------------------

def test_configuration(val_pairs: List[Tuple], settings: dict) -> Tuple[float, dict]:
    """Test a single configuration and return mean IoU and results."""
    from cellpose import models, metrics as cp_metrics
    
    print(f"\nLoading model: {settings['model_type']}")
    model = models.CellposeModel(gpu=settings['use_gpu'], pretrained_model=settings['model_type'])
    
    params = {
        "diameter": settings["diameter"],
        "flow_threshold": settings["flow_threshold"],
        "cellprob_threshold": settings["cellprob_threshold"],
        "normalize": settings["normalize"],
    }
    
    print(f"Testing configuration:")
    for k, v in params.items():
        print(f"  {k}: {v}")
    
    ious = []
    predictions = []
    
    print(f"\nSegmenting {len(val_pairs)} images...")
    for i, (img, gt) in enumerate(val_pairs):
        if (i + 1) % max(1, len(val_pairs) // 4) == 0 or i == len(val_pairs) - 1:
            print(f"  Progress: {i+1}/{len(val_pairs)}")

        # Keep inference strictly 2D grayscale so Cellpose sees a single channel.
        img = prepare_image_for_cellpose(img)
        
        pred, flows, _ = model.eval(
            img,
            diameter=int(params["diameter"]),
            flow_threshold=params["flow_threshold"],
            cellprob_threshold=int(params["cellprob_threshold"]),
            max_size_fraction=1.0,
            channels=[0, 0],
            channel_axis=None,
            normalize=params["normalize"],
            tile_overlap=0.2,      
            augment=True  
        )

        flow_vis = None
        cellprob_map = None
        if isinstance(flows, (list, tuple)):
            if len(flows) > 0 and flows[0] is not None:
                flow_vis = np.asarray(flows[0])
            if len(flows) > 2 and flows[2] is not None:
                cellprob_map = np.asarray(flows[2])
        
        iou = _to_scalar_iou(cp_metrics.aggregated_jaccard_index([gt], [pred]))
        ious.append(iou)
        predictions.append((img, gt, pred, iou, flow_vis, cellprob_map))
    
    mean_iou = float(np.mean(ious)) if ious else 0.0
    
    results = {
        "mean_iou": mean_iou,
        "std_iou": float(np.std(ious)),
        "min_iou": float(np.min(ious)),
        "max_iou": float(np.max(ious)),
        "predictions": predictions,
        "all_ious": ious,
    }
    
    return mean_iou, results


def visualize_results(results: dict, settings: dict, output_dir: Path) -> None:
    """Create visualization of segmentation results."""
    output_dir.mkdir(parents=True, exist_ok=True)
    
    predictions = results["predictions"]
    num_show = min(settings["num_examples"], len(predictions))
    
    # Individual comparison figures
    for idx in range(num_show):
        img, gt, pred, iou, flow_vis, cellprob_map = predictions[idx]

        flow_display = None
        if flow_vis is not None:
            flow_display = np.asarray(flow_vis)
            if flow_display.ndim == 3 and flow_display.shape[0] in (2, 3) and flow_display.shape[-1] not in (2, 3):
                flow_display = np.moveaxis(flow_display, 0, -1)
            if flow_display.ndim == 3 and flow_display.shape[-1] > 3:
                flow_display = flow_display[..., :3]
            if flow_display.ndim == 3 and flow_display.shape[-1] == 2:
                flow_display = np.dstack([flow_display, np.zeros_like(flow_display[..., :1])])

        cellprob_display = None
        if cellprob_map is not None:
            cellprob_display = np.asarray(cellprob_map)
            if cellprob_display.ndim > 2:
                cellprob_display = np.squeeze(cellprob_display)
                if cellprob_display.ndim > 2:
                    cellprob_display = cellprob_display[0]
        
        fig, axes = plt.subplots(2, 4, figsize=(12, 6.8))
        fig.suptitle(f'Segmentation Result {idx + 1} (IoU: {iou:.4f})', 
                     fontsize=FONT_SIZES['label'], fontweight='bold')
        
        # Original image
        axes[0, 0].imshow(img, cmap='gray')
        axes[0, 0].set_title('Original Image')
        axes[0, 0].axis('off')
        
        # Ground truth
        axes[0, 1].imshow(gt, cmap='nipy_spectral')
        axes[0, 1].set_title('Ground Truth Mask')
        axes[0, 1].axis('off')
        
        # Prediction
        axes[0, 2].imshow(pred, cmap='nipy_spectral')
        axes[0, 2].set_title(f'Prediction\nIoU: {iou:.4f}')
        axes[0, 2].axis('off')

        # Flow visualization from Cellpose
        if flow_display is None:
            axes[0, 3].text(0.5, 0.5, 'No flow output', ha='center', va='center')
        elif flow_display.ndim == 2:
            axes[0, 3].imshow(flow_display, cmap='viridis')
        else:
            axes[0, 3].imshow(flow_display)
        axes[0, 3].set_title('Flow Field')
        axes[0, 3].axis('off')
        
        # Ground truth overlay
        axes[1, 0].imshow(img, cmap='gray', alpha=0.7)
        axes[1, 0].contour(gt, colors='green', linewidths=2)
        axes[1, 0].set_title('Ground Truth Overlay')
        axes[1, 0].axis('off')
        
        # Prediction overlay
        axes[1, 1].imshow(img, cmap='gray', alpha=0.7)
        axes[1, 1].contour(pred, colors='blue', linewidths=2)
        axes[1, 1].set_title('Prediction Overlay')
        axes[1, 1].axis('off')
        
        # Cell probability map from Cellpose
        if cellprob_display is None:
            axes[1, 2].text(0.5, 0.5, 'No cellprob output', ha='center', va='center')
        else:
            axes[1, 2].imshow(cellprob_display, cmap='coolwarm')
        axes[1, 2].set_title('Cell Probability')
        axes[1, 2].axis('off')

        # Difference map
        axes[1, 3].imshow(np.abs(gt.astype(float) - pred.astype(float)), cmap='RdYlGn_r')
        axes[1, 3].set_title('Prediction Error Map')
        axes[1, 3].axis('off')
        
        plt.tight_layout()
        fig_path = output_dir / f'result_{idx:02d}.png'
        plt.savefig(fig_path, dpi=150, bbox_inches='tight')
        print(f"  Saved: {fig_path}")
        plt.close()
    
    # Summary statistics figure (compact)
    fig, axes = plt.subplots(1, 2, figsize=(8, 3.2))
    
    # IoU distribution
    all_ious = results["all_ious"]
    axes[0].hist(all_ious, bins=14, color='steelblue', edgecolor='black', alpha=0.75)
    axes[0].axvline(results["mean_iou"], color='red', linestyle='--', linewidth=2, 
                    label=f'Mean: {results["mean_iou"]:.4f}')
    axes[0].axvline(results["max_iou"], color='green', linestyle='--', linewidth=2,
                    label=f'Max: {results["max_iou"]:.4f}')
    axes[0].set_xlabel('IoU')
    axes[0].set_ylabel('Count')
    axes[0].set_title('IoU Distribution', fontsize=FONT_SIZES['tick'])
    axes[0].legend(fontsize=FONT_SIZES['annotation'])
    axes[0].grid(True, alpha=0.3)
    
    # Summary table
    axes[1].axis('tight')
    axes[1].axis('off')
    
    summary_text = f"""
CONFIGURATION RESULTS

Diameter:              {settings['diameter']}
Flow Threshold:        {settings['flow_threshold']}
Cellprob Threshold:    {settings['cellprob_threshold']}

METRICS (n={len(all_ious)})
Mean IoU:              {results['mean_iou']:.4f}
Std Dev:               {results['std_iou']:.4f}
Min IoU:               {results['min_iou']:.4f}
Max IoU:               {results['max_iou']:.4f}
"""
    
    axes[1].text(0.04, 0.5, summary_text, fontsize=FONT_SIZES['annotation'], family='monospace',
                verticalalignment='center', bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
    
    plt.tight_layout()
    fig_path = output_dir / 'summary.png'
    plt.savefig(fig_path, dpi=150, bbox_inches='tight')
    print(f"  Saved: {fig_path}")
    plt.close()


def save_results_json(results: dict, settings: dict, output_dir: Path) -> None:
    """Save configuration and results to JSON."""
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Prepare data for JSON (predictions not serializable)
    results_json = {
        "configuration": {
            "diameter": settings["diameter"],
            "flow_threshold": settings["flow_threshold"],
            "cellprob_threshold": settings["cellprob_threshold"],
            "model_type": settings["model_type"],
        },
        "metrics": {
            "mean_iou": results["mean_iou"],
            "std_iou": results["std_iou"],
            "min_iou": results["min_iou"],
            "max_iou": results["max_iou"],
            "num_images": len(results["all_ious"]),
        },
        "individual_ious": results["all_ious"],
    }
    
    json_path = output_dir / "results.json"
    with open(json_path, "w") as f:
        json.dump(results_json, f, indent=2)
    print(f"  Saved: {json_path}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    """Main entry point."""
    print("=" * 70)
    print("MANUAL SEGMENTATION TESTER")
    print("=" * 70)
    print("\nEdit SETTINGS dict in this file to change parameters and re-run.\n")
    
    output_dir = SETTINGS["output_dir"]
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Load data
    print("Loading dataset...")
    pairs = discover_images(SETTINGS["data_root"], SETTINGS["patients"])
    if not pairs:
        print("ERROR: No image/mask pairs found!")
        return
    
    print(f"Found {len(pairs)} image/mask pairs\n")
    
    # Test configuration
    mean_iou, results = test_configuration(pairs, SETTINGS)
    
    print(f"\n{'=' * 70}")
    print("RESULTS")
    print("=" * 70)
    print(f"Mean IoU:    {results['mean_iou']:.4f}")
    print(f"Std Dev:     {results['std_iou']:.4f}")
    print(f"Min IoU:     {results['min_iou']:.4f}")
    print(f"Max IoU:     {results['max_iou']:.4f}")
    
    # Visualize and save
    if SETTINGS["save_results"]:
        print(f"\nSaving visualizations to {output_dir}...")
        visualize_results(results, SETTINGS, output_dir)
        save_results_json(results, SETTINGS, output_dir)
    
    print(f"\nDone! Results saved to {output_dir}")
    print("\nTo test different parameters:")
    print("  1. Edit the SETTINGS dict at the top of this file")
    print("  2. Run: python manual_segmentation_tester.py")
    print("  3. Results will be saved to the output directory")


if __name__ == "__main__":
    main()
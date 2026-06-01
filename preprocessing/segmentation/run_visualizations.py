#!/usr/bin/env python3
"""
Run visualizations on existing test results and segmentation outputs.
"""

import numpy as np
import pandas as pd
from pathlib import Path
import json
import matplotlib.pyplot as plt
from thesis.utils.visualization import setup_plot_style, FONT_SIZES
setup_plot_style('paper')
import matplotlib.patches as mpatches
from thesis.preprocessing.segmentation.data_loader import LeukemiaFlDataset
from thesis.preprocessing.segmentation.metrics import SegmentationMetricsComputer
from thesis.preprocessing.segmentation.hyperparameter_tuning_v2 import CellposeSegmenter, HyperparameterConfig

# Configuration
data_root = Path(r"D:\Leukemia FL Images")
patients = ["Patient 5A", "Patient 7A"]
output_dir = Path("./")
best_config_path = output_dir / 'best_config.json'

# Load best config
print("Loading best configuration...")
with open(best_config_path, 'r') as f:
    config_dict = json.load(f)

best_config = HyperparameterConfig(
    diameter=config_dict['diameter'],
    flow_threshold=config_dict['flow_threshold'],
    cellprob_threshold=config_dict['cellprob_threshold'],
    norm_percentile_low=config_dict['norm_percentile_low'],
    norm_percentile_high=config_dict['norm_percentile_high']
)

print(f"Best config: {best_config}")

# Initialize segmenter
print("Initializing Cellpose segmenter...")
segmenter = CellposeSegmenter(model_type='cpsam', use_gpu=True)

# Load datasets
print("\nLoading datasets...")
patient_datasets = {}
for patient_name in patients:
    patient_folder = data_root / patient_name
    if patient_folder.exists():
        try:
            dataset = LeukemiaFlDataset(patient_folder, random_seed=42)
            patient_datasets[patient_name] = dataset
            print(f"  ✓ Loaded {patient_name}")
        except Exception as e:
            print(f"  ✗ Error loading {patient_name}: {e}")
    else:
        print(f"  ✗ Patient folder not found: {patient_folder}")

if not patient_datasets:
    print("ERROR: No datasets loaded!")
    exit(1)

# Collect visualization data
print("\n" + "="*70)
print("GENERATING SEGMENTATION DATA FOR VISUALIZATIONS")
print("="*70)

test_visualizations = []

for patient_name, dataset in patient_datasets.items():
    test_pairs = dataset.get_val_pairs()
    
    print(f"\nPatient {patient_name}: {len(test_pairs)} test images")
    
    patient_viz_count = 0
    
    for i, pair in enumerate(test_pairs):
        try:
            image, gt_mask = dataset.load_pair(pair)
            if image is None or gt_mask is None:
                continue
            
            # Scale image to 0-255 range
            image_min = image.min()
            image_max = image.max()
            if image_max > image_min:
                image_scaled = ((image - image_min) / (image_max - image_min) * 255).astype(np.uint8)
            else:
                image_scaled = np.zeros_like(image, dtype=np.uint8)
            
            # Segment with best config (using scaled image)
            print(f"  Segmenting image {i+1}/{len(test_pairs)}...", end='', flush=True)
            pred_mask = segmenter.segment(
                image_scaled,
                best_config.diameter,
                best_config.flow_threshold,
                best_config.cellprob_threshold,
                best_config.norm_percentile_low,
                best_config.norm_percentile_high
            )
            print(" ✓")
            
            # Compute metrics
            metrics = SegmentationMetricsComputer.compute_all_metrics(gt_mask, pred_mask)
            
            # Store visualization data (keep first 3 examples per patient)
            if patient_viz_count < 3:
                test_visualizations.append({
                    'patient': patient_name,
                    'image_index': i,
                    'image': image_scaled,
                    'gt_mask': gt_mask,
                    'pred_mask': pred_mask,
                    'metrics': metrics
                })
                patient_viz_count += 1
        
        except Exception as e:
            print(f"  Error on image {i}: {e}")
            continue

print(f"\nCollected {len(test_visualizations)} images for visualization")

# Create visualizations
print("\n" + "="*70)
print("CREATING SEGMENTATION VISUALIZATIONS")
print("="*70)

viz_dir = output_dir / 'segmentation_visualizations'
viz_dir.mkdir(parents=True, exist_ok=True)

alpha_overlay = 0.4

for viz_idx, viz_data in enumerate(test_visualizations, 1):
    patient = viz_data['patient']
    image_idx = viz_data['image_index']
    image = viz_data['image']
    gt_mask = viz_data['gt_mask']
    pred_mask = viz_data['pred_mask']
    metrics = viz_data['metrics']
    
    # Handle image shape - extract 2D slice if needed
    if image.ndim > 2:
        if image.ndim == 3:
            mid_idx = image.shape[0] // 2
            image_2d = image[mid_idx, :, :]
        else:
            image_2d = image.reshape(image.shape[-2], image.shape[-1])
    else:
        image_2d = image
    
    # Convert to RGB
    if image_2d.ndim == 2:
        image_rgb = np.stack([image_2d, image_2d, image_2d], axis=-1)
    else:
        image_rgb = image_2d
    
    # Normalize to 0-1
    if image_rgb.max() > 1:
        image_display = image_rgb.astype(np.float32) / 255.0
    else:
        image_display = image_rgb.astype(np.float32)
    
    # Create figure
    fig, axes = plt.subplots(2, 2, figsize=(14, 12))
    fig.suptitle(
        f"{patient} - Image {image_idx}\n"
        f"Dice: {metrics.dice_score:.4f} | IoU: {metrics.iou_score:.4f} | F1: {metrics.f1_score:.4f}",
        fontsize=FONT_SIZES['subtitle'],
        fontweight='bold'
    )
    
    # 1. Original Image
    axes[0, 0].imshow(image_display, cmap='gray')
    axes[0, 0].set_title('Original Image', fontweight='bold')
    axes[0, 0].axis('off')
    
    # 2. GT Mask
    axes[0, 1].imshow(image_display, cmap='gray')
    gt_mask_colored = np.zeros((*image_2d.shape, 3), dtype=np.float32)
    gt_mask_bool = gt_mask > 0
    gt_mask_colored[gt_mask_bool, 0] = 1.0
    axes[0, 1].imshow(gt_mask_colored, alpha=alpha_overlay)
    axes[0, 1].set_title('Ground Truth Mask Overlay', fontweight='bold')
    axes[0, 1].axis('off')
    
    # 3. Predicted Mask
    axes[1, 0].imshow(image_display, cmap='gray')
    pred_mask_colored = np.zeros((*image_2d.shape, 3), dtype=np.float32)
    pred_mask_bool = pred_mask > 0
    pred_mask_colored[pred_mask_bool, 0] = 1.0
    axes[1, 0].imshow(pred_mask_colored, alpha=alpha_overlay)
    axes[1, 0].set_title('Predicted Mask Overlay', fontweight='bold')
    axes[1, 0].axis('off')
    
    # 4. Comparison
    axes[1, 1].imshow(image_display, cmap='gray')
    comparison = np.zeros((*image_2d.shape, 3), dtype=np.float32)
    
    gt_only = gt_mask_bool & ~pred_mask_bool
    pred_only = pred_mask_bool & ~gt_mask_bool
    both = gt_mask_bool & pred_mask_bool
    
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
    
    fig_path = viz_dir / f'{patient.replace(" ", "_")}_image_{image_idx:03d}_dice_{metrics.dice_score:.4f}.png'
    plt.savefig(fig_path, dpi=150, bbox_inches='tight')
    plt.close()
    
    print(f"  [{viz_idx}/{len(test_visualizations)}] ✓ Saved: {fig_path.name}")

print("\n" + "="*70)
print("VISUALIZATION COMPLETE")
print("="*70)
print(f"\nAll visualizations saved to: {viz_dir}")
print(f"Total visualizations created: {len(test_visualizations)}")
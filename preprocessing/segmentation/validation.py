#!/usr/bin/env python3
"""
Segmentation validation and visualization.

Evaluates Cellpose on the 20% validation set with given hyperparameters.
Generates comparison images showing:
1. Original image (correct channel only)
2. Ground truth segmentation overlayed
3. Model prediction overlayed

Creates test set examples for visual inspection.
"""

import numpy as np
from pathlib import Path
from typing import List, Dict, Optional, Tuple
import json
import warnings

warnings.filterwarnings("ignore")

try:
    from cellpose import models
    CELLPOSE_AVAILABLE = True
except ImportError:
    CELLPOSE_AVAILABLE = False

try:
    import tifffile as tiff
except ImportError:
    tiff = None

try:
    from PIL import Image
except ImportError:
    Image = None

from thesis.preprocessing.segmentation.data_loader import LeukemiaFlDataset
from thesis.preprocessing.segmentation.metrics import SegmentationMetricsComputer, SegmentationMetrics
from channel_selector import ChannelSelector


class SegmentationValidator:
    """Validate Cellpose segmentation on test set."""
    
    def __init__(self,
                 dataset: LeukemiaFlDataset,
                 model_type: str = 'cpsam',
                 use_gpu: bool = True,
                 channel_mode: str = 'left'):
        """
        Initialize validator.
        
        Parameters:
        -----------
        dataset : LeukemiaFlDataset
            Dataset with train/val split
        model_type : str
            Cellpose model type
        use_gpu : bool
            Use GPU acceleration
        channel_mode : str
            Which channel to use for display: 'left', 'right', or 'auto'
        """
        self.dataset = dataset
        self.model_type = model_type
        self.use_gpu = use_gpu
        self.channel_mode = channel_mode
        
        if not CELLPOSE_AVAILABLE:
            raise ImportError("Cellpose not installed")
        
        print(f"Loading Cellpose model '{model_type}' (GPU: {use_gpu})...")
        self.model = models.CellposeModel(gpu=use_gpu)
        print("Model loaded!")
        
        self.channel_selector = ChannelSelector()
        self.results = []
    
    def _extract_channel(self, image: np.ndarray) -> np.ndarray:
        """Extract correct channel from image."""
        # Convert to 2D if needed
        if image.ndim > 2:
            if image.ndim == 3:
                shape_sorted = sorted(enumerate(image.shape), key=lambda x: x[1], reverse=True)
                spatial_dims = sorted([shape_sorted[0][0], shape_sorted[1][0]])
                
                if spatial_dims == [1, 2]:
                    img_2d = image[0, :, :]
                elif spatial_dims == [0, 1]:
                    img_2d = image[:, :, 0]
                else:
                    img_2d = image[0]
            else:
                img_2d = image[0, 0]
        else:
            img_2d = image
        
        # Extract channel if needed
        left_ch, right_ch = self.channel_selector.extract_channels(img_2d)
        
        if right_ch is None:
            return left_ch
        
        if self.channel_mode == 'left':
            return left_ch
        elif self.channel_mode == 'right':
            return right_ch
        else:  # 'auto' - use left by default
            return left_ch
    
    def validate(self,
                diameter: float,
                flow_threshold: float,
                cellprob_threshold: float,
                output_folder: Optional[Path] = None) -> Tuple[pd.DataFrame, Dict]:
        """
        Validate on test set.
        
        Parameters:
        -----------
        diameter : float
            Cell diameter in pixels
        flow_threshold : float
            Flow error threshold
        cellprob_threshold : float
            Cell probability threshold
        output_folder : Path, optional
            Where to save visualization examples
            
        Returns:
        --------
        Tuple of:
            - results_df : DataFrame with per-image metrics
            - summary : Dictionary with aggregate metrics
        """
        val_pairs = self.dataset.get_val_pairs()
        print(f"\nValidating on {len(val_pairs)} test images...")
        print(f"Parameters: diameter={diameter}, flow_threshold={flow_threshold}, cellprob_threshold={cellprob_threshold}")
        print("="*60)
        
        if output_folder:
            output_folder = Path(output_folder)
            output_folder.mkdir(parents=True, exist_ok=True)
        
        all_metrics = []
        example_count = 0
        
        for i, pair in enumerate(val_pairs, 1):
            print(f"\n[{i}/{len(val_pairs)}] Processing {pair['name']}...")
            
            try:
                # Load
                image, gt_mask = self.dataset.load_pair(pair)
                if image is None:
                    print(f"  SKIP: Failed to load")
                    continue
                
                # Extract channel
                image_2d = self._extract_channel(image)
                
                # Segment
                print(f"  Segmenting...")
                pred_mask = self._segment_image(image_2d, diameter, flow_threshold, cellprob_threshold)
                
                # Compute metrics
                print(f"  Computing metrics...")
                metrics = SegmentationMetricsComputer.compute_all_metrics(gt_mask, pred_mask)
                
                result = {
                    'name': pair['name'],
                    'dice': metrics.dice_score,
                    'iou': metrics.iou_score,
                    'sensitivity': metrics.sensitivity,
                    'precision': metrics.precision,
                    'f1': metrics.f1_score,
                    'accuracy': metrics.accuracy,
                    'gt_cells': metrics.gt_cells,
                    'pred_cells': metrics.pred_cells,
                    'correct': metrics.correctly_detected,
                    'missed': metrics.missed_cells,
                    'extra': metrics.extra_cells,
                }
                
                all_metrics.append(result)
                
                print(f"  Dice: {metrics.dice_score:.4f}, IoU: {metrics.iou_score:.4f}")
                print(f"  Cells: GT={metrics.gt_cells}, Pred={metrics.pred_cells}, Correct={metrics.correctly_detected}")
                
                # Save visualization example (only for first 3 images)
                if example_count < 3 and output_folder:
                    example_count += 1
                    self._save_example_visualization(
                        image_2d, gt_mask, pred_mask, pair['name'], output_folder, metrics
                    )
                
            except Exception as e:
                print(f"  ERROR: {e}")
                import traceback
                traceback.print_exc()
                continue
        
        # Create summary
        import pandas as pd
        results_df = pd.DataFrame(all_metrics)
        
        if len(all_metrics) > 0:
            summary = {
                'n_images': len(all_metrics),
                'mean_dice': float(results_df['dice'].mean()),
                'std_dice': float(results_df['dice'].std()),
                'mean_iou': float(results_df['iou'].mean()),
                'std_iou': float(results_df['iou'].std()),
                'mean_sensitivity': float(results_df['sensitivity'].mean()),
                'mean_precision': float(results_df['precision'].mean()),
                'mean_f1': float(results_df['f1'].mean()),
                'mean_accuracy': float(results_df['accuracy'].mean()),
                'total_gt_cells': int(results_df['gt_cells'].sum()),
                'total_pred_cells': int(results_df['pred_cells'].sum()),
                'total_correct': int(results_df['correct'].sum()),
                'total_missed': int(results_df['missed'].sum()),
                'total_extra': int(results_df['extra'].sum()),
            }
        else:
            summary = {}
        
        return results_df, summary
    
    def _segment_image(self, 
                      image: np.ndarray,
                      diameter: float,
                      flow_threshold: float,
                      cellprob_threshold: float) -> np.ndarray:
        """Segment a 2D image with Cellpose."""
        # Normalize
        if image.dtype != np.uint8:
            img_min = np.percentile(image, 1)
            img_max = np.percentile(image, 99)
            image = ((image - img_min) / (img_max - img_min + 1e-8) * 255).astype(np.uint8)
        
        # Run Cellpose
        masks, flows, styles = self.model.eval(
            image,
            diameter=diameter,
            flow_threshold=flow_threshold,
            cellprob_threshold=cellprob_threshold
        )
        
        return masks.astype(np.uint32)
    
    def _save_example_visualization(self,
                                   image: np.ndarray,
                                   gt_mask: np.ndarray,
                                   pred_mask: np.ndarray,
                                   name: str,
                                   output_folder: Path,
                                   metrics: SegmentationMetrics):
        """
        Save a 3-panel visualization of an example.
        
        Panels (left to right):
        1. Original image (correct channel only)
        2. Ground truth segmentation overlayed
        3. Model prediction overlayed
        """
        if Image is None:
            print("  PIL not available - skipping visualization")
            return
        
        # Normalize image to 0-255
        if image.dtype != np.uint8:
            image_uint8 = ((image - image.min()) / (image.max() - image.min() + 1e-8) * 255).astype(np.uint8)
        else:
            image_uint8 = image
        
        # Convert grayscale to RGB
        if image.ndim == 2:
            image_rgb = np.stack([image_uint8] * 3, axis=2)
        else:
            image_rgb = image_uint8
        
        h, w = image_rgb.shape[:2]
        
        # Create overlays
        gt_overlay = self.channel_selector.overlay_mask_on_image(image_uint8, gt_mask, alpha=0.3)
        pred_overlay = self.channel_selector.overlay_mask_on_image(image_uint8, pred_mask, alpha=0.3)
        
        # Create composite: 3 panels side by side with spacing
        spacing = 10
        composite = np.ones((h, w*3 + spacing*2, 3), dtype=np.uint8) * 255
        
        composite[:, 0:w] = image_rgb
        composite[:, w+spacing:w*2+spacing] = gt_overlay
        composite[:, w*2+spacing*2:w*3+spacing*2] = pred_overlay
        
        # Save
        output_path = output_folder / f"{name}_validation.png"
        Image.fromarray(composite).save(str(output_path))
        
        print(f"  Saved example: {output_path.name}")
        print(f"    Dice: {metrics.dice_score:.4f}, IoU: {metrics.iou_score:.4f}")
        print(f"    Cells: GT={metrics.gt_cells}, Pred={metrics.pred_cells}, Correct={metrics.correctly_detected}")


def run_validation(dataset_folder: Path,
                  diameter: float,
                  flow_threshold: float,
                  cellprob_threshold: float,
                  output_folder: Optional[Path] = None,
                  channel_mode: str = 'left') -> Tuple:
    """
    Run full validation pipeline.
    
    Parameters:
    -----------
    dataset_folder : Path
        Path to dataset
    diameter : float
        Cell diameter in pixels
    flow_threshold : float
        Flow error threshold
    cellprob_threshold : float
        Cell probability threshold
    output_folder : Path, optional
        Where to save outputs
    channel_mode : str
        Which channel to use: 'left', 'right', or 'auto'
        
    Returns:
    --------
    Tuple of (results_df, summary)
    """
    print("Loading dataset...")
    dataset = SegmentationDataset(dataset_folder)
    dataset.print_statistics()
    
    print("\nInitializing validator...")
    validator = SegmentationValidator(dataset, channel_mode=channel_mode)
    
    print("\nRunning validation...")
    results_df, summary = validator.validate(
        diameter, flow_threshold, cellprob_threshold,
        output_folder
    )
    
    # Print summary
    print("\n" + "="*60)
    print("VALIDATION SUMMARY")
    print("="*60)
    if summary:
        print(f"Images tested: {summary['n_images']}")
        print(f"Mean Dice: {summary['mean_dice']:.4f} ± {summary['std_dice']:.4f}")
        print(f"Mean IoU: {summary['mean_iou']:.4f} ± {summary['std_iou']:.4f}")
        print(f"Mean F1: {summary['mean_f1']:.4f}")
        print(f"Mean Accuracy: {summary['mean_accuracy']:.4f}")
        print(f"\nCell Detection:")
        print(f"  Total GT cells: {summary['total_gt_cells']}")
        print(f"  Total predicted: {summary['total_pred_cells']}")
        print(f"  Correctly detected: {summary['total_correct']}")
        print(f"  Missed: {summary['total_missed']}")
        print(f"  Extra: {summary['total_extra']}")
    print("="*60 + "\n")
    
    return results_df, summary


if __name__ == "__main__":
    # Example usage
    dataset_folder = Path(r"D:\Leukemia FL Images\Patient 5A")
    output_folder = Path("segmentation_validation_examples")
    
    # Run validation with default parameters
    results_df, summary = run_validation(
        dataset_folder,
        diameter=100,
        flow_threshold=0.4,
        cellprob_threshold=0.0,
        output_folder=output_folder
    )
    
    print("\nPer-image results:")
    print(results_df.to_string())

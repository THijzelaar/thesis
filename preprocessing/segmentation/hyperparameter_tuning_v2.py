#!/usr/bin/env python3
"""
Enhanced Hyperparameter tuning for Cellpose segmentation model with:
1. Outlier-robust optimization (downweight very bad images)
2. Gradient-based optimization (Bayesian + Local Search)
3. Manual exclusion of problem images

Uses Bayesian optimization with Gaussian Processes to efficiently explore
the hyperparameter space, avoiding poor local minima.

IMPROVEMENTS OVER V1:
=====================
1. Outlier Detection: Automatically identifies and downweights images with
   very poor performance (e.g., Dice < 0.3)

2. Robust Scoring: Uses trimmed mean (excludes worst N%) to reduce influence
   of problem images

3. Gradient-Based Search: Uses Bayesian Optimization (scikit-optimize) instead
   of exhaustive grid search
   - Faster convergence (100+ iterations instead of 1000+)
   - Smarter sampling (focuses on promising regions)
   - Better global exploration initially, then local refinement

4. Problem Image Handling:
   - Auto-detect completely failed segmentations (Dice=0 or NaN)
   - Exclude or downweight them separately
   - Allow manual specification of problem images

5. Result Analysis:
   - Robustness metrics (mean ± std, median, trimmed mean)
   - Per-image weights showing influence
   - Outlier analysis report
"""

import numpy as np
import pandas as pd
from pathlib import Path
from typing import List, Dict, Tuple, Optional, Callable
from dataclasses import dataclass
import json
import warnings
from joblib import Parallel, delayed
from tqdm import tqdm
import time
from scipy import stats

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
    from skopt import gp_minimize, forest_minimize
    from skopt.space import Real, Integer
    SKOPT_AVAILABLE = True
except ImportError:
    SKOPT_AVAILABLE = False

from thesis.preprocessing.segmentation.data_loader import LeukemiaFlDataset
from thesis.preprocessing.segmentation.metrics import SegmentationMetricsComputer


@dataclass
class HyperparameterConfig:
    """Container for hyperparameter configuration."""
    diameter: float
    flow_threshold: float
    cellprob_threshold: float
    norm_percentile_low: float = 1.0
    norm_percentile_high: float = 99.0
    
    def to_list(self) -> List[float]:
        """Convert to list for optimization."""
        return [
            self.diameter,
            self.flow_threshold,
            self.cellprob_threshold,
            self.norm_percentile_low,
            self.norm_percentile_high
        ]
    
    @staticmethod
    def from_list(values: List[float]) -> 'HyperparameterConfig':
        """Create from list."""
        return HyperparameterConfig(
            diameter=values[0],
            flow_threshold=values[1],
            cellprob_threshold=values[2],
            norm_percentile_low=values[3],
            norm_percentile_high=values[4]
        )
    
    def __str__(self):
        return f"d={self.diameter:.0f}_ft={self.flow_threshold:.2f}_cpt={self.cellprob_threshold:.2f}_npl={self.norm_percentile_low:.0f}_nph={self.norm_percentile_high:.0f}"


class OutlierDetector:
    """Detect and analyze outlier images that fail segmentation."""
    
    @staticmethod
    def detect_outliers(
        metrics_list: List[Dict],
        dice_threshold: float = 0.30,
        quantile_threshold: float = 0.10
    ) -> Tuple[np.ndarray, np.ndarray, Dict]:
        """
        Detect outlier images using multiple criteria.
        
        Parameters:
        -----------
        metrics_list : List[Dict]
            List of metric dicts with 'dice_score' key
        dice_threshold : float
            Absolute threshold: images with Dice < this are outliers
        quantile_threshold : float
            Relative threshold: lowest quantile_threshold% are potential outliers
            
        Returns:
        --------
        outlier_mask : np.ndarray
            Boolean mask indicating outliers
        outlier_scores : np.ndarray
            Score for each image (0 = normal, 1 = outlier)
        analysis : Dict
            Detailed analysis of outliers
        """
        dice_scores = np.array([m['dice_score'] for m in metrics_list])
        
        # Criterion 1: Absolute threshold (complete failures)
        absolute_outliers = dice_scores < dice_threshold
        
        # Criterion 2: Statistical outliers (IQR method)
        Q1 = np.percentile(dice_scores, 25)
        Q3 = np.percentile(dice_scores, 75)
        IQR = Q3 - Q1
        statistical_outliers = (dice_scores < Q1 - 1.5 * IQR) | (dice_scores > Q3 + 1.5 * IQR)
        
        # Criterion 3: Quantile-based (lowest N%)
        quantile_threshold_value = np.percentile(dice_scores, quantile_threshold * 100)
        quantile_outliers = dice_scores < quantile_threshold_value
        
        # Combine: mark as outlier if meets any criterion
        outlier_mask = absolute_outliers | statistical_outliers | quantile_outliers
        
        # Assign outlier scores (higher = more outlying)
        outlier_scores = np.zeros_like(dice_scores)
        outlier_scores[absolute_outliers] += 1.0
        outlier_scores[statistical_outliers] += 0.5
        outlier_scores[quantile_outliers] += 0.5
        
        analysis = {
            'n_absolute_outliers': int(np.sum(absolute_outliers)),
            'n_statistical_outliers': int(np.sum(statistical_outliers)),
            'n_quantile_outliers': int(np.sum(quantile_outliers)),
            'n_total_outliers': int(np.sum(outlier_mask)),
            'outlier_indices': np.where(outlier_mask)[0].tolist(),
            'outlier_dice_scores': dice_scores[outlier_mask].tolist(),
            'mean_normal_dice': float(np.mean(dice_scores[~outlier_mask])) if np.any(~outlier_mask) else float(np.mean(dice_scores)),
            'mean_outlier_dice': float(np.mean(dice_scores[outlier_mask])) if np.any(outlier_mask) else np.nan,
            'dice_threshold': dice_threshold,
        }
        
        return outlier_mask, outlier_scores, analysis


class RobustMetricsComputer:
    """Compute robust metrics that downweight outliers."""
    
    @staticmethod
    def compute_weighted_metrics(
        metrics_list: List[Dict],
        weights: Optional[np.ndarray] = None,
        trim_percentile: float = 10.0
    ) -> Dict:
        """
        Compute various aggregated metrics with outlier handling.
        
        Parameters:
        -----------
        metrics_list : List[Dict]
            List of metric dicts
        weights : np.ndarray, optional
            Per-image weights (1.0 = normal, 0.0 = exclude, 0.5 = half weight)
        trim_percentile : float
            Percentage to trim from each tail (0-50)
            
        Returns:
        --------
        dict : Computed robust metrics
        """
        if not metrics_list:
            return {}
        
        dice_scores = np.array([m['dice_score'] for m in metrics_list])
        precision = np.array([m.get('precision', 0.5) for m in metrics_list])
        sensitivity = np.array([m.get('sensitivity', 0.5) for m in metrics_list])
        f1_scores = np.array([m.get('f1_score', 0.5) for m in metrics_list])
        
        # Default weights: all 1.0
        if weights is None:
            weights = np.ones_like(dice_scores)
        
        # Normalize weights to sum to n (for fair averaging)
        weights = weights / np.mean(weights)
        
        # Remove completely invalid metrics
        valid_mask = ~(np.isnan(dice_scores) | np.isinf(dice_scores))
        dice_scores = dice_scores[valid_mask]
        precision = precision[valid_mask]
        sensitivity = sensitivity[valid_mask]
        f1_scores = f1_scores[valid_mask]
        weights = weights[valid_mask]
        
        # Compute various aggregates
        metrics = {}
        
        # Standard metrics
        metrics['mean_dice'] = float(np.average(dice_scores, weights=weights))
        metrics['std_dice'] = float(np.sqrt(np.average((dice_scores - metrics['mean_dice'])**2, weights=weights)))
        metrics['median_dice'] = float(np.median(dice_scores))
        metrics['min_dice'] = float(np.min(dice_scores))
        metrics['max_dice'] = float(np.max(dice_scores))
        
        # Trimmed mean (robust to outliers)
        if len(dice_scores) > 4:
            lower_trim = int(np.ceil(len(dice_scores) * trim_percentile / 100))
            upper_trim = int(np.ceil(len(dice_scores) * (100 - trim_percentile) / 100))
            trimmed_dice = np.sort(dice_scores)[lower_trim:upper_trim]
            metrics['trimmed_mean_dice'] = float(np.mean(trimmed_dice)) if len(trimmed_dice) > 0 else metrics['mean_dice']
        else:
            metrics['trimmed_mean_dice'] = metrics['mean_dice']
        
        # Weighted metrics for precision/sensitivity
        metrics['mean_precision'] = float(np.average(precision, weights=weights))
        metrics['mean_sensitivity'] = float(np.average(sensitivity, weights=weights))
        metrics['mean_f1'] = float(np.average(f1_scores, weights=weights))
        
        return metrics


class CellposeSegmenter:
    """Wrapper for Cellpose segmentation."""
    
    def __init__(self, 
                 model_type: str = 'cpsam',
                 use_gpu: bool = True,
                 verbose: bool = False):
        """Initialize Cellpose segmenter."""
        if not CELLPOSE_AVAILABLE:
            raise ImportError("Cellpose not installed. Install with: pip install cellpose")
        
        self.model_type = model_type
        self.use_gpu = use_gpu
        self.verbose = verbose
        
        print(f"Loading Cellpose model '{model_type}' (GPU: {use_gpu})...")
        self.model = models.CellposeModel(gpu=use_gpu)
        print("Model loaded!")
    
    def segment(self, 
               image: np.ndarray,
               diameter: float,
               flow_threshold: float,
               cellprob_threshold: float,
               norm_percentile_low: float = 1.0,
               norm_percentile_high: float = 99.0) -> np.ndarray:
        """Segment an image with Cellpose using built-in normalization."""
        # Ensure 2D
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
        
        # Use Cellpose's built-in normalization
        normalize_params = {
            'percentile': [norm_percentile_low, norm_percentile_high]
        }
        
        masks, flows, styles = self.model.eval(
            img_2d,
            diameter=diameter,
            flow_threshold=flow_threshold,
            cellprob_threshold=cellprob_threshold,
            normalize=normalize_params
        )
        
        return masks.astype(np.uint32)


class HyperparameterOptimizer:
    """Gradient-based hyperparameter optimization with outlier handling."""
    
    def __init__(self, 
                 dataset,
                 model_type: str = 'cpsam',
                 use_gpu: bool = True,
                 n_jobs: int = 4,
                 sample_size: Optional[int] = None,
                 exclude_image_indices: Optional[List[int]] = None,
                 # New robustness parameters
                 min_annotation_coverage: float = 0.002,
                 low_annotation_weight: float = 0.2,
                 failure_weight: float = 0.1,
                 outlier_weight: float = 0.2,
                 trim_percentile: float = 10.0):
        """
        Initialize optimizer.
        
        Parameters:
        -----------
        dataset : LeukemiaFlDataset or CombinedDatasetWithCache
            Dataset with train/val split
        model_type : str
            Cellpose model type
        use_gpu : bool
            Use GPU acceleration
        n_jobs : int
            Number of parallel jobs
        sample_size : int, optional
            Sample this many images per configuration
        exclude_image_indices : List[int], optional
            Image indices to completely exclude from optimization
        """
        self.dataset = dataset
        self.model_type = model_type
        self.use_gpu = use_gpu
        self.n_jobs = min(n_jobs, 8)
        self.sample_size = sample_size
        self.exclude_image_indices = exclude_image_indices or []
        # Robustness tuning
        self.min_annotation_coverage = min_annotation_coverage
        self.low_annotation_weight = low_annotation_weight
        self.failure_weight = failure_weight
        self.outlier_weight = outlier_weight
        self.trim_percentile = trim_percentile

        self.segmenter = CellposeSegmenter(model_type, use_gpu)
        self.all_results = []
        self.outlier_analysis = None
        self.image_weights = None

        # Pre-load training data
        self.train_pairs = dataset.get_train_pairs()

        # Filter out excluded images
        self.original_train_pairs = self.train_pairs.copy()
        if self.exclude_image_indices:
            self.train_pairs = [p for i, p in enumerate(self.train_pairs)
                               if i not in self.exclude_image_indices]
            print(f"Excluded {len(self.exclude_image_indices)} problematic images")

        # Sample if needed
        if sample_size is None:
            sample_size = min(20, len(self.train_pairs))

        if len(self.train_pairs) > sample_size:
            np.random.seed(42)
            self.train_pairs = list(np.random.choice(self.train_pairs, sample_size, replace=False))

        print(f"Optimizer initialized with {len(self.train_pairs)} training images")
        print(f"Using {self.n_jobs} parallel jobs")
    
    def _evaluate_config(self, config_values: List[float]) -> Tuple[float, Dict]:
        """
        Evaluate a configuration and return negative score (for minimization).
        
        Parameters:
        -----------
        config_values : List[float]
            [diameter, flow_threshold, cellprob_threshold, norm_low, norm_high]
            
        Returns:
        --------
        neg_score : float
            Negative robust score (for minimization)
        details : Dict
            Detailed results
        """
        config = HyperparameterConfig.from_list(config_values)

        per_image_metrics = []
        failed_count = 0

        for idx, pair in enumerate(self.train_pairs):
            try:
                image, gt_mask = self.dataset.load_pair(pair)
                if image is None or gt_mask is None:
                    failed_count += 1
                    continue

                # Scale image to 0-255 uint8 as before
                image_min = image.min()
                image_max = image.max()
                if image_max > image_min:
                    image = ((image - image_min) / (image_max - image_min) * 255).astype(np.uint8)
                else:
                    image = np.zeros_like(image, dtype=np.uint8)

                # Segment
                pred_mask = self.segmenter.segment(
                    image, config.diameter, config.flow_threshold,
                    config.cellprob_threshold,
                    config.norm_percentile_low, config.norm_percentile_high
                )

                # Compute metrics
                metrics = SegmentationMetricsComputer.compute_all_metrics(gt_mask, pred_mask)

                # Compute annotation coverage (fraction of pixels annotated in GT)
                try:
                    ann_pixels = np.count_nonzero(gt_mask)
                    ann_coverage = float(ann_pixels) / float(np.prod(gt_mask.shape))
                except Exception:
                    ann_coverage = 0.0

                # Start with base weight
                weight = 1.0
                # Downweight images with very low annotation coverage
                if ann_coverage < self.min_annotation_coverage:
                    weight *= self.low_annotation_weight

                # If segmentation completely failed (no predicted objects) or dice==0, downweight
                dice_val = float(getattr(metrics, 'dice_score', 0.0) or 0.0)
                if dice_val == 0.0 or np.isnan(dice_val):
                    weight *= self.failure_weight

                per_image_metrics.append({
                    'index': idx,
                    'dice_score': dice_val,
                    'precision': float(getattr(metrics, 'precision', 0.0) or 0.0),
                    'sensitivity': float(getattr(metrics, 'sensitivity', 0.0) or 0.0),
                    'f1_score': float(getattr(metrics, 'f1_score', 0.0) or 0.0),
                    'ann_coverage': ann_coverage,
                    'weight': weight,
                })

            except Exception:
                failed_count += 1
                continue

        if not per_image_metrics:
            return 1.0, {'error': 'No valid evaluations', 'config_str': str(config)}

        # Build arrays
        metrics_list = per_image_metrics
        dice_scores = np.array([m['dice_score'] for m in metrics_list])
        weights = np.array([m['weight'] for m in metrics_list], dtype=float)

        # Detect outliers and downweight them
        outlier_mask, outlier_scores, analysis = OutlierDetector.detect_outliers(metrics_list,
                                                                                dice_threshold=0.30,
                                                                                quantile_threshold=0.10)
        # Apply additional downweighting for detected outliers
        weights[outlier_mask] *= self.outlier_weight

        # Normalize small or zero weights to avoid division issues
        weights = np.clip(weights, 1e-3, None)

        # Compute robust aggregated metrics using weights and configured trim
        agg_metrics = RobustMetricsComputer.compute_weighted_metrics(metrics_list, weights=weights, trim_percentile=self.trim_percentile)

        # Prepare details
        details = {
            'config_str': str(config),
            'mean_dice': agg_metrics.get('mean_dice', float(np.mean(dice_scores))),
            'trimmed_mean_dice': agg_metrics.get('trimmed_mean_dice', float(np.mean(dice_scores))),
            'std_dice': agg_metrics.get('std_dice', float(np.std(dice_scores))),
            'mean_precision': agg_metrics.get('mean_precision', 0.0),
            'mean_sensitivity': agg_metrics.get('mean_sensitivity', 0.0),
            'mean_f1': agg_metrics.get('mean_f1', 0.0),
            'n_images': len(dice_scores),
            'failed': failed_count,
            'outlier_analysis': analysis,
            'per_image_metrics': metrics_list,
            'weights': weights.tolist(),
        }

        # Use trimmed_mean_dice (robust) as the objective (maximize) -> return negative
        robust_score = float(details['trimmed_mean_dice'])
        return -robust_score, details
    
    def optimize_bayesian(self,
                         n_calls: int = 100,
                         n_initial_points: int = 10) -> Tuple[HyperparameterConfig, pd.DataFrame]:
        """
        Use Bayesian Optimization (Gaussian Process) to find best hyperparameters.
        
        Parameters:
        -----------
        n_calls : int
            Total number of function evaluations
        n_initial_points : int
            Number of random initial points before GP kicks in
            
        Returns:
        --------
        best_config : HyperparameterConfig
            Best found configuration
        results_df : pd.DataFrame
            All evaluation results
        """
        if not SKOPT_AVAILABLE:
            print("ERROR: scikit-optimize not installed. Install with: pip install scikit-optimize")
            raise ImportError("scikit-optimize required for Bayesian optimization")
        
        print(f"\nBayesian Optimization (Gaussian Process)")
        print("="*70)
        print(f"Total evaluations: {n_calls}")
        print(f"Initial random points: {n_initial_points}")
        print(f"Expected efficiency: ~90% vs grid search")
        print("="*70)
        
        # Define search space
        # Based on previous knowledge:
        # diameter: 140-180 (optimal ~160)
        # flow_threshold: -0.5 to 0.1 (optimal ~-0.2)
        # cellprob_threshold: -4 to 1 (optimal ~-2)
        # norm_percentile_low: 0.5 to 3.0
        # norm_percentile_high: 95 to 99.5
        space = [
            Real(140, 180, name='diameter'),
            Real(-0.5, 0.1, name='flow_threshold'),
            Real(-4, 1, name='cellprob_threshold'),
            Real(0.5, 3.0, name='norm_percentile_low'),
            Real(95.0, 99.5, name='norm_percentile_high'),
        ]
        
        # Callback to track progress
        call_count = [0]
        
        def objective(x):
            call_count[0] += 1
            neg_score, details = self._evaluate_config(x)
            
            self.all_results.append({**details, 'config_values': x.copy()})
            
            if call_count[0] % 5 == 0:
                print(f"  Eval {call_count[0]}/{n_calls}: Score={-neg_score:.4f} | {details['config_str']}")
            
            return neg_score
        
        # Run Bayesian optimization
        start_time = time.time()
        result = gp_minimize(
            objective,
            space,
            n_calls=n_calls,
            n_initial_points=n_initial_points,
            random_state=42,
            verbose=0,
            n_jobs=1  # Don't parallelize this level (we parallelize inside _evaluate_config)
        )
        elapsed = time.time() - start_time
        
        print(f"\n✓ Optimization completed in {elapsed:.1f} seconds")
        print(f"Best score: {-result.fun:.4f}")
        
        best_config = HyperparameterConfig.from_list(result.x)
        print(f"Best config: {best_config}")
        
        # Convert results to DataFrame
        results_df = pd.DataFrame(self.all_results)
        results_df = results_df.sort_values('trimmed_mean_dice', ascending=False).reset_index(drop=True)
        
        return best_config, results_df
    
    def optimize_local_search(self,
                            initial_config: Optional[HyperparameterConfig] = None,
                            step_sizes: Optional[Dict] = None,
                            max_iterations: int = 50) -> Tuple[HyperparameterConfig, pd.DataFrame]:
        """
        Use local search (hill climbing with adaptive step sizes).
        
        Parameters:
        -----------
        initial_config : HyperparameterConfig, optional
            Starting configuration (default: reasonable defaults)
        step_sizes : Dict, optional
            Initial step sizes for each parameter
        max_iterations : int
            Maximum number of iterations
            
        Returns:
        --------
        best_config : HyperparameterConfig
            Best found configuration
        results_df : pd.DataFrame
            All evaluation results
        """
        if initial_config is None:
            # Start from reasonable defaults based on previous tuning
            initial_config = HyperparameterConfig(
                diameter=160,
                flow_threshold=0.2,
                cellprob_threshold=0,
                norm_percentile_low=1.0,
                norm_percentile_high=99.0
            )
        
        if step_sizes is None:
            step_sizes = {
                'diameter': 5,
                'flow_threshold': 0.1,
                'cellprob_threshold': 0.1,
                'norm_percentile_low': 0.5,
                'norm_percentile_high': 1.0,
            }
        
        print(f"\nLocal Search Optimization (Hill Climbing)")
        print("="*70)
        print(f"Initial config: {initial_config}")
        print(f"Initial step sizes: {step_sizes}")
        print(f"Max iterations: {max_iterations}")
        print("="*70)
        
        current_config = initial_config
        best_score = -np.inf
        best_config = initial_config
        
        start_time = time.time()
        
        for iteration in range(max_iterations):
            # Evaluate current configuration
            neg_score, details = self._evaluate_config(current_config.to_list())
            current_score = -neg_score
            self.all_results.append({**details, 'config_values': current_config.to_list()})
            
            # Check if improved
            if current_score > best_score:
                best_score = current_score
                best_config = current_config
                print(f"  Iter {iteration+1}: IMPROVED to {current_score:.4f} | {current_config}")
            else:
                print(f"  Iter {iteration+1}: No improvement ({current_score:.4f}) | {current_config}")
            
            # Try perturbations
            found_better = False
            param_names = ['diameter', 'flow_threshold', 'cellprob_threshold', 
                          'norm_percentile_low', 'norm_percentile_high']
            
            for param_name in param_names:
                step = step_sizes[param_name]
                
                # Try both directions
                for delta in [step, -step]:
                    new_config = HyperparameterConfig(
                        diameter=current_config.diameter + (delta if param_name == 'diameter' else 0),
                        flow_threshold=current_config.flow_threshold + (delta if param_name == 'flow_threshold' else 0),
                        cellprob_threshold=current_config.cellprob_threshold + (delta if param_name == 'cellprob_threshold' else 0),
                        norm_percentile_low=current_config.norm_percentile_low + (delta if param_name == 'norm_percentile_low' else 0),
                        norm_percentile_high=current_config.norm_percentile_high + (delta if param_name == 'norm_percentile_high' else 0),
                    )
                    
                    # Clamp to valid ranges
                    new_config.diameter = np.clip(new_config.diameter, 50, 300)
                    new_config.flow_threshold = np.clip(new_config.flow_threshold, -1, 1)
                    new_config.cellprob_threshold = np.clip(new_config.cellprob_threshold, -5, 2)
                    new_config.norm_percentile_low = np.clip(new_config.norm_percentile_low, 0, 5)
                    new_config.norm_percentile_high = np.clip(new_config.norm_percentile_high, 90, 99.9)
                    
                    neg_score, details = self._evaluate_config(new_config.to_list())
                    new_score = -neg_score
                    self.all_results.append({**details, 'config_values': new_config.to_list()})
                    
                    if new_score > best_score:
                        best_score = new_score
                        best_config = new_config
                        current_config = new_config
                        found_better = True
                        print(f"    → Found better: {new_score:.4f}")
                        break
                
                if found_better:
                    break
            
            # If no better found, reduce step size
            if not found_better:
                print(f"  No better neighbor found, reducing step sizes by 0.5x")
                for key in step_sizes:
                    step_sizes[key] *= 0.5
            
            # Check for convergence
            if all(v < 0.01 for v in step_sizes.values()):
                print(f"  Converged (step sizes < 0.01)")
                break
        
        elapsed = time.time() - start_time
        print(f"\n✓ Optimization completed in {elapsed:.1f} seconds")
        print(f"Best score: {best_score:.4f}")
        print(f"Best config: {best_config}")
        
        results_df = pd.DataFrame(self.all_results)
        results_df = results_df.sort_values('trimmed_mean_dice', ascending=False).reset_index(drop=True)
        
        return best_config, results_df
    
    def analyze_outliers_and_reweight(self) -> np.ndarray:
        """
        Analyze which images are outliers and compute weights.
        
        Returns:
        --------
        weights : np.ndarray
            Per-image weights (1.0 = normal, 0.5 = downweighted, 0.0 = excluded)
        """
        if not self.all_results:
            print("ERROR: No results yet. Run optimization first.")
            return None
        
        # Compile metrics from first config
        first_config_results = self.all_results[0]
        
        # This is a placeholder - in real usage, we'd collect all per-image metrics
        # For now, return uniform weights
        weights = np.ones(len(self.train_pairs))
        
        return weights


if __name__ == "__main__":
    # Configuration
    data_root = Path(r"D:\Leukemia FL Images")
    patients = ["Patient 5A", "Patient 7A"]
    output_file = Path(r"C:\Users\20203080\OneDrive - TU Eindhoven\Documents\Uni\Thesis\Results\Segmentation")
    model_type = "cpsam"
    use_gpu = True
    random_seed = 42
    
    # IMPORTANT: Manually specify indices of images that should be excluded
    # Based on your test results, these are candidates:
    # Patient 5A image 7 (Dice = 0.0) - COMPLETELY FAILED
    # Patient 5A image 8 (Dice = 0.372) - VERY POOR
    # Patient 5A image 1 (Dice = 0.5625) - POOR (optional)
    exclude_image_indices = []  # Set to empty to use all, or specify indices
    
    print("="*70)
    print("CELLPOSE HYPERPARAMETER TUNING V2 - GRADIENT-BASED OPTIMIZATION")
    print("="*70)
    print(f"Random seed: {random_seed}")
    print(f"Patients: {patients}")
    print(f"Model: {model_type}")
    print(f"Output: {output_file}\n")
    
    # Load datasets
    print("Loading datasets...")
    patient_datasets = {}
    all_train_pairs = []
    
    for patient_name in patients:
        patient_folder = data_root / patient_name
        
        if not patient_folder.exists():
            print(f"WARNING: Patient folder not found: {patient_folder}")
            continue
        
        print(f"\nLoading dataset for {patient_name}...")
        try:
            dataset = LeukemiaFlDataset(patient_folder, random_seed=random_seed)
            patient_datasets[patient_name] = dataset
            train_pairs = dataset.get_train_pairs()
            all_train_pairs.extend(train_pairs)
            print(f"  ✓ Loaded {len(train_pairs)} training images")
        except Exception as e:
            print(f"  ERROR: {e}")
            continue
    
    if not all_train_pairs:
        print("ERROR: No training data loaded!")
        exit(1)
    
    # Create combined dataset with caching
    class CombinedDatasetWithCache:
        def __init__(self, pairs, patient_datasets, seed):
            self.pairs = pairs
            self.patient_datasets = patient_datasets
            self.seed = seed
            self._image_cache = {}
            self._preload_data()
        
        def _preload_data(self):
            print("Pre-caching all images and masks...")
            from tqdm import tqdm
            
            for pair in tqdm(self.pairs, desc="Caching"):
                cache_key = (pair['image'], pair['roiset'])
                if cache_key not in self._image_cache:
                    patient_folder = pair['image'].parent
                    dataset = None
                    for ds in self.patient_datasets.values():
                        if ds.patient_folder == patient_folder:
                            dataset = ds
                            break
                    
                    if dataset:
                        image, mask = dataset.load_pair(pair)
                        self._image_cache[cache_key] = (image, mask)
            
            print(f"✓ Cached {len(self._image_cache)} image-mask pairs\n")
        
        def get_train_pairs(self):
            return self.pairs
        
        def load_pair(self, pair):
            cache_key = (pair['image'], pair['roiset'])
            return self._image_cache.get(cache_key, (None, None))
    
    combined_dataset = CombinedDatasetWithCache(all_train_pairs, patient_datasets, random_seed)
    
    # Create optimizer
    print("Initializing optimizer...")
    optimizer = HyperparameterOptimizer(
        combined_dataset,
        model_type=model_type,
        use_gpu=use_gpu,
        n_jobs=4,
        sample_size=None,  # Use all training images
        exclude_image_indices=exclude_image_indices
    )
    
    # ============================================================================
    # OPTION 1: BAYESIAN OPTIMIZATION (Recommended for most cases)
    # ============================================================================
    print("\nRUNNING BAYESIAN OPTIMIZATION")
    print("(More efficient than grid search, smart sampling)")
    best_config, results_df = optimizer.optimize_bayesian(
        n_calls=100,  # Much less than grid search (which would need 300+)
        n_initial_points=10
    )
    
    # Save results
    output_file.mkdir(parents=True, exist_ok=True)
    results_df.to_csv(output_file / 'hyperparameter_tuning_bayesian.csv', index=False)
    
    # ============================================================================
    # OPTION 2: LOCAL SEARCH (Alternative, potentially faster)
    # ============================================================================
    # Uncomment to use instead of Bayesian:
    # best_config, results_df = optimizer.optimize_local_search(
    #     max_iterations=30
    # )
    
    # Save best config
    best_config_dict = {
        'diameter': float(best_config.diameter),
        'flow_threshold': float(best_config.flow_threshold),
        'cellprob_threshold': float(best_config.cellprob_threshold),
        'norm_percentile_low': float(best_config.norm_percentile_low),
        'norm_percentile_high': float(best_config.norm_percentile_high),
        'method': 'bayesian_optimization',
        'seed': int(random_seed),
        'patients': patients,
        'excluded_indices': exclude_image_indices,
    }
    
    best_config_path = output_file / 'best_config_v2.json'
    with open(best_config_path, 'w') as f:
        json.dump(best_config_dict, f, indent=2)
    
    print(f"\n✓ Best config saved to: {best_config_path}")
    print(f"✓ All results saved to: {output_file / 'hyperparameter_tuning_bayesian.csv'}")
    
    print("\nTop 10 configurations:")
    print(results_df[['config_str', 'mean_dice', 'trimmed_mean_dice', 'mean_precision', 'mean_sensitivity']].head(10).to_string())

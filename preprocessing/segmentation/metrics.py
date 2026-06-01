#!/usr/bin/env python3
"""
Segmentation metrics for Cellpose validation.

Computes per-cell metrics including:
- Dice score (per cell and overall)
- Intersection over Union (IoU)
- Sensitivity (recall) and Precision
- F1 score
- Cell detection statistics

IMPORTANT: Cell Matching Strategy
==================================
Ground truth masks and Cellpose predictions will have DIFFERENT cell labels:
- GT: Each cell labeled 1, 2, 3, ... (from separate .mat files)
- Cellpose: Each cell labeled 1, 2, 3, ... (from model output)

Cell matching is done via IoU (Intersection over Union) overlap:
1. For each GT cell, find the best matching predicted cell (max IoU)
2. If IoU >= threshold (default 0.1), consider it a correct detection
3. Unmatched GT cells are counted as missed
4. Unmatched predicted cells are counted as extra

This allows comparing cells even when their labels differ.
"""

import numpy as np
from typing import Dict, Tuple, List
from dataclasses import dataclass


@dataclass
class SegmentationMetrics:
    """Container for segmentation metrics."""
    dice_score: float
    iou_score: float
    sensitivity: float
    precision: float
    f1_score: float
    accuracy: float
    # Per-cell metrics
    dice_per_cell: List[float]
    iou_per_cell: List[float]
    # Detection stats
    gt_cells: int
    pred_cells: int
    correctly_detected: int
    missed_cells: int
    extra_cells: int
    # Cell statistics
    gt_cell_sizes: List[float]
    pred_cell_sizes: List[float]
    
    def print_summary(self):
        """Print a formatted summary of metrics."""
        print("\n" + "="*60)
        print("SEGMENTATION METRICS SUMMARY")
        print("="*60)
        print(f"Dice Score: {self.dice_score:.4f}")
        print(f"IoU Score: {self.iou_score:.4f}")
        print(f"Sensitivity: {self.sensitivity:.4f}")
        print(f"Precision: {self.precision:.4f}")
        print(f"F1 Score: {self.f1_score:.4f}")
        print(f"Accuracy: {self.accuracy:.4f}")
        print(f"\nCell Detection:")
        print(f"  Ground truth cells: {self.gt_cells}")
        print(f"  Predicted cells: {self.pred_cells}")
        print(f"  Correctly detected: {self.correctly_detected}")
        print(f"  Missed: {self.missed_cells}")
        print(f"  Extra: {self.extra_cells}")
        print(f"\nCell Sizes (pixels):")
        if self.gt_cell_sizes:
            print(f"  GT mean: {np.mean(self.gt_cell_sizes):.1f} ± {np.std(self.gt_cell_sizes):.1f}")
        if self.pred_cell_sizes:
            print(f"  Pred mean: {np.mean(self.pred_cell_sizes):.1f} ± {np.std(self.pred_cell_sizes):.1f}")
        print("="*60 + "\n")


class SegmentationMetricsComputer:
    """Compute segmentation metrics for instance segmentation masks."""
    
    @staticmethod
    def compute_dice_score(gt_mask: np.ndarray, pred_mask: np.ndarray) -> float:
        """
        Compute Dice coefficient (F1 score at pixel level).
        
        Dice = 2*|X∩Y| / (|X| + |Y|)
        
        Parameters:
        -----------
        gt_mask : np.ndarray
            Ground truth binary mask
        pred_mask : np.ndarray
            Predicted binary mask
            
        Returns:
        --------
        float : Dice score (0-1)
        """
        # Convert to binary
        gt_binary = gt_mask > 0
        pred_binary = pred_mask > 0
        
        intersection = np.sum(gt_binary & pred_binary)
        union = np.sum(gt_binary) + np.sum(pred_binary)
        
        if union == 0:
            return 1.0 if np.array_equal(gt_binary, pred_binary) else 0.0
        
        return 2.0 * intersection / union
    
    @staticmethod
    def compute_iou_score(gt_mask: np.ndarray, pred_mask: np.ndarray) -> float:
        """
        Compute Intersection over Union (Jaccard index).
        
        IoU = |X∩Y| / |X∪Y|
        
        Parameters:
        -----------
        gt_mask : np.ndarray
            Ground truth binary mask
        pred_mask : np.ndarray
            Predicted binary mask
            
        Returns:
        --------
        float : IoU score (0-1)
        """
        gt_binary = gt_mask > 0
        pred_binary = pred_mask > 0
        
        intersection = np.sum(gt_binary & pred_binary)
        union = np.sum(gt_binary | pred_binary)
        
        if union == 0:
            return 1.0 if np.array_equal(gt_binary, pred_binary) else 0.0
        
        return intersection / union
    
    @staticmethod
    def compute_sensitivity_precision_f1(gt_mask: np.ndarray, 
                                        pred_mask: np.ndarray) -> Tuple[float, float, float]:
        """
        Compute sensitivity (recall), precision, and F1 score at pixel level.
        
        Parameters:
        -----------
        gt_mask : np.ndarray
            Ground truth binary mask
        pred_mask : np.ndarray
            Predicted binary mask
            
        Returns:
        --------
        Tuple[float, float, float] : (sensitivity, precision, f1)
        """
        gt_binary = gt_mask > 0
        pred_binary = pred_mask > 0
        
        tp = np.sum(gt_binary & pred_binary)
        fp = np.sum(~gt_binary & pred_binary)
        fn = np.sum(gt_binary & ~pred_binary)
        tn = np.sum(~gt_binary & ~pred_binary)
        
        sensitivity = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        
        if sensitivity + precision == 0:
            f1 = 0.0
        else:
            f1 = 2 * (sensitivity * precision) / (sensitivity + precision)
        
        return sensitivity, precision, f1
    
    @staticmethod
    def compute_accuracy(gt_mask: np.ndarray, pred_mask: np.ndarray) -> float:
        """
        Compute pixel-wise accuracy.
        
        Parameters:
        -----------
        gt_mask : np.ndarray
            Ground truth mask
        pred_mask : np.ndarray
            Predicted mask
            
        Returns:
        --------
        float : Accuracy score (0-1)
        """
        gt_binary = gt_mask > 0
        pred_binary = pred_mask > 0
        
        correct = np.sum(gt_binary == pred_binary)
        total = gt_binary.size
        
        return correct / total if total > 0 else 0.0
    
    @staticmethod
    def match_cells_by_iou(gt_mask: np.ndarray, 
                          pred_mask: np.ndarray,
                          iou_threshold: float = 0.1) -> Tuple[List[Tuple[int, int]], List[int], List[int]]:
        """
        Match ground truth cells to predicted cells based on IoU overlap.
        
        Uses a greedy one-to-one matching strategy:
        - For each GT cell, the predicted cell with the MOST OVERLAP (highest IoU) is selected
        - Each predicted cell can only match to ONE GT cell
        - The match is only valid if IoU >= iou_threshold
        
        This ensures that when multiple predicted cells touch a GT cell, only the one with
        the most overlap is used for metrics calculation.
        
        Parameters:
        -----------
        gt_mask : np.ndarray
            Ground truth instance mask
        pred_mask : np.ndarray
            Predicted instance mask
        iou_threshold : float
            Minimum IoU for a match (default 0.1, very lenient)
            
        Returns:
        --------
        Tuple containing:
            - matches : List of (gt_id, pred_id) tuples
            - unmatched_gt : List of unmatched GT cell IDs
            - unmatched_pred : List of unmatched prediction cell IDs
        """
        gt_ids = np.unique(gt_mask)
        gt_ids = gt_ids[gt_ids > 0]  # Exclude background
        
        pred_ids = np.unique(pred_mask)
        pred_ids = pred_ids[pred_ids > 0]  # Exclude background
        
        # Build IoU matrix: gt_ids x pred_ids
        iou_matrix = np.zeros((len(gt_ids), len(pred_ids)))

        for i, gt_id in enumerate(gt_ids):
            gt_cell = gt_mask == gt_id
            for j, pred_id in enumerate(pred_ids):
                pred_cell = pred_mask == pred_id
                intersection = np.sum(gt_cell & pred_cell)
                union = np.sum(gt_cell | pred_cell)

                if union > 0:
                    iou = intersection / union
                    iou_matrix[i, j] = iou

        # Prefer optimal global one-to-one matching using Hungarian algorithm (maximize total IoU)
        # SciPy's linear_sum_assignment solves a minimization problem, so use cost = 1 - iou.
        matches = []
        matched_gt_idx = set()
        matched_pred_idx = set()

        try:
            # Import here to avoid hard dependency at module import time
            from scipy.optimize import linear_sum_assignment

            if iou_matrix.size > 0:
                # cost matrix: minimize total cost -> maximize IoU
                cost_matrix = 1.0 - iou_matrix

                # linear_sum_assignment works on rectangular matrices; it returns indices for assignment
                gt_ind, pred_ind = linear_sum_assignment(cost_matrix)

                # Filter assignments by valid ranges and IoU threshold
                for gi, pj in zip(gt_ind, pred_ind):
                    if gi < iou_matrix.shape[0] and pj < iou_matrix.shape[1]:
                        iou_val = iou_matrix[gi, pj]
                        if iou_val >= iou_threshold:
                            matches.append((gt_ids[gi], pred_ids[pj]))
                            matched_gt_idx.add(gi)
                            matched_pred_idx.add(pj)
        except Exception:
            # Fall back to previous greedy matching if SciPy not available or fails
            matches_list = []
            for i in range(len(gt_ids)):
                for j in range(len(pred_ids)):
                    if iou_matrix[i, j] > 0:
                        matches_list.append((i, j, iou_matrix[i, j]))

            matches_list.sort(key=lambda x: x[2], reverse=True)

            for gt_idx, pred_idx, iou in matches_list:
                if gt_idx not in matched_gt_idx and pred_idx not in matched_pred_idx:
                    if iou >= iou_threshold:
                        matches.append((gt_ids[gt_idx], pred_ids[pred_idx]))
                        matched_gt_idx.add(gt_idx)
                        matched_pred_idx.add(pred_idx)

        unmatched_gt = [gt_ids[i] for i in range(len(gt_ids)) if i not in matched_gt_idx]
        unmatched_pred = [pred_ids[j] for j in range(len(pred_ids)) if j not in matched_pred_idx]

        return matches, unmatched_gt, unmatched_pred
    
    @staticmethod
    def compute_per_cell_metrics(gt_mask: np.ndarray, 
                                pred_mask: np.ndarray) -> Tuple[List[float], List[float], Dict]:
        """
        Compute per-cell Dice and IoU scores.
        
        For each cell, compute metrics only on that cell's region.
        
        Parameters:
        -----------
        gt_mask : np.ndarray
            Ground truth instance mask
        pred_mask : np.ndarray
            Predicted instance mask
            
        Returns:
        --------
        Tuple containing:
            - dice_per_cell : List of Dice scores
            - iou_per_cell : List of IoU scores
            - stats : Dictionary with detection stats
        """
        # Match cells
        matches, unmatched_gt, unmatched_pred = SegmentationMetricsComputer.match_cells_by_iou(
            gt_mask, pred_mask
        )
        
        dice_scores = []
        iou_scores = []
        
        # Compute per-cell metrics for matched cells
        for gt_id, pred_id in matches:
            gt_cell = gt_mask == gt_id
            pred_cell = pred_mask == pred_id
            
            # Dice on cell region
            intersection = np.sum(gt_cell & pred_cell)
            union = np.sum(gt_cell) + np.sum(pred_cell)
            dice = 2.0 * intersection / union if union > 0 else 0.0
            dice_scores.append(dice)
            
            # IoU on cell region
            iou_union = np.sum(gt_cell | pred_cell)
            iou = intersection / iou_union if iou_union > 0 else 0.0
            iou_scores.append(iou)
        
        # For unmatched cells, Dice/IoU = 0
        dice_scores.extend([0.0] * len(unmatched_gt))
        iou_scores.extend([0.0] * len(unmatched_gt))
        
        stats = {
            'gt_cell_count': len(np.unique(gt_mask)) - 1,
            'pred_cell_count': len(np.unique(pred_mask)) - 1,
            'correct_detections': len(matches),
            'missed_cells': len(unmatched_gt),
            'extra_cells': len(unmatched_pred),
        }
        
        return dice_scores, iou_scores, stats
    
    @staticmethod
    def compute_cell_sizes(gt_mask: np.ndarray, 
                          pred_mask: np.ndarray) -> Tuple[List[float], List[float]]:
        """
        Compute cell sizes in both GT and predicted masks.
        
        Parameters:
        -----------
        gt_mask : np.ndarray
            Ground truth instance mask
        pred_mask : np.ndarray
            Predicted instance mask
            
        Returns:
        --------
        Tuple of:
            - gt_sizes : List of GT cell sizes in pixels
            - pred_sizes : List of predicted cell sizes in pixels
        """
        gt_sizes = []
        for cell_id in np.unique(gt_mask):
            if cell_id > 0:
                size = np.sum(gt_mask == cell_id)
                gt_sizes.append(size)
        
        pred_sizes = []
        for cell_id in np.unique(pred_mask):
            if cell_id > 0:
                size = np.sum(pred_mask == cell_id)
                pred_sizes.append(size)
        
        return gt_sizes, pred_sizes
    
    @staticmethod
    def compute_all_metrics(gt_mask: np.ndarray, 
                           pred_mask: np.ndarray) -> SegmentationMetrics:
        """
        Compute all segmentation metrics.
        
        Parameters:
        -----------
        gt_mask : np.ndarray
            Ground truth instance segmentation mask
        pred_mask : np.ndarray
            Predicted instance segmentation mask
            
        Returns:
        --------
        SegmentationMetrics : Object with all computed metrics
        """
        # Pixel-level metrics
        dice = SegmentationMetricsComputer.compute_dice_score(gt_mask, pred_mask)
        iou = SegmentationMetricsComputer.compute_iou_score(gt_mask, pred_mask)
        sensitivity, precision, f1 = SegmentationMetricsComputer.compute_sensitivity_precision_f1(
            gt_mask, pred_mask
        )
        accuracy = SegmentationMetricsComputer.compute_accuracy(gt_mask, pred_mask)
        
        # Per-cell metrics
        dice_per_cell, iou_per_cell, detection_stats = SegmentationMetricsComputer.compute_per_cell_metrics(
            gt_mask, pred_mask
        )
        
        # Cell sizes
        gt_sizes, pred_sizes = SegmentationMetricsComputer.compute_cell_sizes(gt_mask, pred_mask)
        
        return SegmentationMetrics(
            dice_score=dice,
            iou_score=iou,
            sensitivity=sensitivity,
            precision=precision,
            f1_score=f1,
            accuracy=accuracy,
            dice_per_cell=dice_per_cell,
            iou_per_cell=iou_per_cell,
            gt_cells=detection_stats['gt_cell_count'],
            pred_cells=detection_stats['pred_cell_count'],
            correctly_detected=detection_stats['correct_detections'],
            missed_cells=detection_stats['missed_cells'],
            extra_cells=detection_stats['extra_cells'],
            gt_cell_sizes=gt_sizes,
            pred_cell_sizes=pred_sizes,
        )


if __name__ == "__main__":
    # Example: create test masks and compute metrics
    print("Creating test masks...")
    
    # Create simple test GT mask with 3 cells
    gt_mask = np.zeros((100, 100), dtype=np.uint32)
    gt_mask[10:30, 10:30] = 1  # Cell 1
    gt_mask[40:60, 40:60] = 2  # Cell 2
    gt_mask[70:90, 70:90] = 3  # Cell 3
    
    # Create predicted mask with slight variations
    pred_mask = np.zeros((100, 100), dtype=np.uint32)
    pred_mask[10:32, 10:32] = 1  # Cell 1 (slightly larger)
    pred_mask[40:58, 40:58] = 2  # Cell 2 (slightly smaller)
    pred_mask[70:88, 70:88] = 3  # Cell 3 (correct)
    # Extra cell
    pred_mask[20:25, 60:65] = 4
    
    print("Computing metrics...")
    metrics = SegmentationMetricsComputer.compute_all_metrics(gt_mask, pred_mask)
    metrics.print_summary()

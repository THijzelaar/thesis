#!/usr/bin/env python3
"""
Per-image Hyperparameter Optimization for Cellpose.

This script finds the optimal hyperparameters (diameter, flow_threshold, cellprob_threshold)
to maximize the Dice score for each individual image using a local gradient-free 
optimization approach (Simplex or similar).

Goal: Achieve > 0.9 Dice for as many images as possible.
"""

from pathlib import Path
import numpy as np
import pandas as pd
import json
import warnings
from scipy.optimize import minimize, differential_evolution
from tqdm import tqdm
from typing import List

warnings.filterwarnings("ignore")

from thesis.preprocessing.segmentation.hyperparameter_tuning_v2 import CellposeSegmenter
from thesis.preprocessing.segmentation.data_loader import LeukemiaFlDataset
from thesis.preprocessing.segmentation.metrics import SegmentationMetricsComputer

class PerImageOptimizer:
    def __init__(self, segmenter: CellposeSegmenter):
        self.segmenter = segmenter

    def objective(self, params: np.array, image: np.ndarray, gt_mask: np.ndarray) -> float:
        """
        Objective function to MINIMIZE (1 - Dice).
        params = [diameter, flow_threshold, cellprob_threshold, norm_lp, norm_hp]
        """
        diameter, flow_threshold, cellprob_threshold, norm_lp, norm_hp = params
        
        # Clamp parameters to valid ranges
        diameter = float(max(5.0, min(diameter, 350.0)))
        flow_threshold = float(max(0.0, min(flow_threshold, 1.2)))
        cellprob_threshold = float(max(-6.0, min(cellprob_threshold, 6.0)))
        norm_lp = float(max(0.0, min(norm_lp, 40.0)))
        norm_hp = float(max(60.0, min(norm_hp, 100.0)))
        
        # Ensure lp < hp
        if norm_lp >= norm_hp:
            return 1.0

        try:
            pred_mask = self.segmenter.segment(
                image, 
                diameter=diameter, 
                flow_threshold=flow_threshold, 
                cellprob_threshold=cellprob_threshold,
                norm_percentile_low=norm_lp,
                norm_percentile_high=norm_hp
            )
            
            # DICING STRATEGY:
            # We must be very careful with orientations.
            # Try 8 combinations (4 rotations x 2 flips) to find the absolute best match
            # This is more expensive but ensures we don't fail due to simple alignment
            masks_to_test = [
                pred_mask,
                pred_mask.T,
                np.flipud(pred_mask),
                np.fliplr(pred_mask),
                np.flipud(pred_mask.T),
                np.fliplr(pred_mask.T),
                np.rot90(pred_mask, 1),
                np.rot90(pred_mask, 2)
            ]
            
            dices = [SegmentationMetricsComputer.compute_dice_score(gt_mask, m) for m in masks_to_test]
            best_dice = max(dices)
            
            return 1.0 - best_dice
        except Exception as e:
            return 1.0

    def optimize_image(self, image: np.ndarray, gt_mask: np.ndarray, initial_guess: List[float]):
        """
        Aggressive Global Optimization using Differential Evolution for 'bigger steps'.
        Then polish with Nelder-Mead.
        """
        bounds = [
            (10, 300),     # diameter
            (0.0, 1.2),    # flow_threshold
            (-6.0, 6.0),   # cellprob_threshold
            (0.0, 40.0),   # norm_lp
            (60.0, 100.0)  # norm_hp
        ]
        
        print(f"  Starting Global Search (Differential Evolution)...")
        # Differential Evolution takes 'bigger steps' by design (crossover/mutation)
        # We use a small population and low iterations to keep it fast as requested.
        result_global = differential_evolution(
            self.objective,
            bounds=bounds,
            args=(image, gt_mask), # ADDED: Pass the required arguments
            strategy='best1bin',
            maxiter=10,         # Few iterations, but wide exploration
            popsize=5,          # Small population
            tol=0.01,
            mutation=(0.5, 1.5),# More aggressive mutation
            recombination=0.7,
            disp=False,
            workers=1           # Keep it safe on Windows
        )
        
        print(f"  Polishing with Local Search (Nelder-Mead)...")
        # Polish the best result found by DE
        result_local = minimize(
            self.objective,
            x0=result_global.x,
            args=(image, gt_mask),
            method='Nelder-Mead',
            bounds=bounds,
            options={'maxiter': 20, 'xatol': 0.1, 'fatol': 0.001}
        )
        
        best_params = result_local.x
        best_dice = 1.0 - result_local.fun
        
        return best_params, best_dice

def main():
    # Configuration
    data_root = Path(r"D:\Leukemia FL Images")
    patients = ["Patient 5A"] 
    output_path = Path("per_image_optimization_results.csv")
    
    # Initialize segmenter
    model_type = 'cpsam' 
    segmenter = CellposeSegmenter(model_type=model_type, use_gpu=True)
    optimizer = PerImageOptimizer(segmenter)
    
    results = []
    
    if output_path.exists():
        try:
            results = pd.read_csv(output_path).to_dict('records')
            processed_images = set(r['image'] for r in results)
        except:
            processed_images = set()
    else:
        processed_images = set()

    # We will test two orientations to fix the 0-dice issue
    for patient_name in patients:
        print(f"\nProcessing {patient_name}...")
        dataset = LeukemiaFlDataset(data_root / patient_name)
        
        # Initialize guess for each patient
        initial_guess = [80.0, 0.4, 0.0, 1.0, 99.0]
        
        # Optimize each image
        # Filter pairs first to avoid broken tqdm counts when skipping
        remaining_pairs = [p for p in dataset.pairs if p['image'].name not in processed_images]
        
        if not remaining_pairs:
            print(f"  All images for {patient_name} already processed.")
            continue

        pbar = tqdm(remaining_pairs, desc=f"Optimizing {patient_name}")
        for pair in pbar:
            img_name = pair['image'].name
            
            # ALWAYS use Left channel as requested
            raw_img = dataset.load_image(pair['image'])
            gt_mask = dataset.load_roiset_masks(pair['roiset'])
            
            if raw_img is None or gt_mask is None:
                continue

            if raw_img.ndim == 2:
                image = raw_img[:, :428]
            else:
                image = raw_img[:, :, :428]
            
            if image is None or gt_mask is None or np.max(gt_mask) == 0:
                continue
            
            # Update tqdm description with current status
            n_cells = len(np.unique(gt_mask)) - 1
            pbar.set_postfix({"img": img_name[:15], "cells": n_cells})
            
            # Use current best-of-previous as initial guess for next image
            best_params, best_dice = optimizer.optimize_image(image, gt_mask, initial_guess)
            
            # If best_dice is very high, update the initial_guess for the next image
            if best_dice > 0.7:
                initial_guess = list(best_params)
            
            results.append({
                'patient': patient_name,
                'image': img_name,
                'best_diameter': float(best_params[0]),
                'best_flow_threshold': float(best_params[1]),
                'best_cellprob_threshold': float(best_params[2]),
                'best_norm_lp': float(best_params[3]),
                'best_norm_hp': float(best_params[4]),
                'dice': float(best_dice)
            })
            
            pd.DataFrame(results).to_csv(output_path, index=False)
            # Use pbar.write to keep the progress bar visible and clean
            pbar.write(f"  {img_name}: Dice={best_dice:.4f} [d={best_params[0]:.1f}, ft={best_params[1]:.2f}]")

    print(f"\nOptimization complete! Results saved to {output_path}")

if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""
Cellpose Segmentation Validation Pipeline

Complete pipeline for finding optimal Cellpose hyperparameters and validating
segmentation performance on a test set.

Workflow:
1. Load dataset and split into 80% train / 20% validation
2. Run hyperparameter grid search on training set
3. Validate best configuration on test set
4. Generate visualization examples

To use: Edit the configuration variables in the __main__ section below.
"""

from pathlib import Path
import json
import pandas as pd
import warnings
import numpy as np

warnings.filterwarnings("ignore")

from thesis.preprocessing.segmentation.data_loader import LeukemiaFlDataset
from thesis.preprocessing.segmentation.hyperparameter_tuning_v2 import HyperparameterTuner
from thesis.preprocessing.segmentation.validation import SegmentationValidator


def main(data_root=Path(r"D:\Leukemia FL Images"),
         patients=["Patient 5A", "Patient 7A"],
         output_folder=Path("cellpose_results"),
         model_type="cpsam",
         use_gpu=True,
         random_seed=42,
         diameter_range=(80, 150, 20),
         flow_threshold_range=(0.2, 0.6, 0.1),
         cellprob_threshold_range=(-1, 1, 1),
         channel_mode="left"):
    """
    Run the complete Cellpose validation pipeline.
    
    Parameters:
    -----------
    data_root : Path
        Root folder containing patient folders
    patients : list
        List of patient names to process
    output_folder : Path
        Where to save results
    model_type : str
        Cellpose model type (cpsam, cyto3, cyto2, cyto, nuclei)
    use_gpu : bool
        Use GPU acceleration
    random_seed : int
        Random seed for reproducibility
    diameter_range : tuple
        (min, max, step) for cell diameter
    flow_threshold_range : tuple
        (min, max, step) for flow threshold
    cellprob_threshold_range : tuple
        (min, max, step) for cellprob threshold
    channel_mode : str
        Which channel to use (left, right, auto)
    """
    # Set random seed
    np.random.seed(random_seed)
    
    all_train_pairs = []
    all_val_pairs = []
    
    print("\n" + "="*80)
    print("CELLPOSE SEGMENTATION VALIDATION PIPELINE")
    print("="*80)
    print(f"Random seed: {random_seed}")
    print(f"Patients: {patients}")
    print(f"Model: {model_type}")
    print(f"Output: {output_folder}\n")
    
    for patient_name in patients:
        patient_folder = data_root / patient_name
        
        if not patient_folder.exists():
            print(f"WARNING: Patient folder not found: {patient_folder}")
            continue
        
        # Verify dataset structure
        image_files = list(patient_folder.glob("*.tif"))
        if not image_files:
            print(f"WARNING: No TIFF files found in {patient_folder}")
            continue
        
        roiset_folders = list(patient_folder.glob("ROISet_*"))
        if not roiset_folders:
            print(f"WARNING: No ROISet folders found in {patient_folder}")
            continue
        
        print(f"Loading dataset from {patient_name}...")
        try:
            dataset = LeukemiaFlDataset(patient_folder, random_seed=random_seed)
            train_pairs = dataset.get_train_pairs()
            val_pairs = dataset.get_val_pairs()
            all_train_pairs.extend(train_pairs)
            all_val_pairs.extend(val_pairs)
            print(f"  ✓ Loaded {len(train_pairs)} training + {len(val_pairs)} validation images")
        except Exception as e:
            print(f"  ERROR: {e}")
            continue
    
    if not all_train_pairs:
        print("ERROR: No training data loaded!")
        return
    
    print(f"\n{'='*80}")
    print(f"Total: {len(all_train_pairs)} training + {len(all_val_pairs)} validation images")
    print(f"{'='*80}\n")
    
    # Create output folder
    args.output.mkdir(parents=True, exist_ok=True)
    
    # Create combined dataset wrapper
    class CombinedDataset:
        def __init__(self, train_pairs, val_pairs, seed):
            self.train_pairs = train_pairs
            self.val_pairs = val_pairs
            self.seed = seed
        
        def get_train_pairs(self):
            return self.train_pairs
        
        def get_val_pairs(self):
            return self.val_pairs
        
        def load_pair(self, pair):
            # Infer patient from pair path
            patient_folder = pair['image'].parent.parent
            dataset = LeukemiaFlDataset(patient_folder, random_seed=self.seed)
            return dataset.load_pair(pair)
        
        def print_statistics(self):
            print(f"Combined dataset: {len(self.train_pairs)} train, {len(self.val_pairs)} val")
    
    combined_dataset = CombinedDataset(all_train_pairs, all_val_pairs, random_seed)
    
    # Step 2: Hyperparameter tuning
    print("[2/3] Hyperparameter tuning...")
    print("-"*80)
    tuner = HyperparameterTuner(combined_dataset, model_type=model_type, use_gpu=use_gpu)
    results_df = tuner.tune(
        diameter_range=diameter_range,
        flow_threshold_range=flow_threshold_range,
        cellprob_threshold_range=cellprob_threshold_range
    )
    
    # Save tuning results
    tuning_path = output_folder / "hyperparameter_tuning_results.csv"
    tuner.save_results(tuning_path)
    
    # Get best config
    best_config = tuner.get_best_config()
    print(f"\n✓ Best configuration found: {best_config}")
    
    # Step 3: Validation
    print("\n[3/3] Validating on test set...")
    print("-"*80)
    validator = SegmentationValidator(combined_dataset, model_type=model_type, use_gpu=use_gpu, 
                                      channel_mode=channel_mode)
    
    val_output = output_folder / "validation_examples"
    results_df, summary = validator.validate(
        best_config.diameter,
        best_config.flow_threshold,
        best_config.cellprob_threshold,
        output_folder=val_output
    )
    
    # Save validation results
    val_results_path = output_folder / "validation_results.csv"
    results_df.to_csv(val_results_path, index=False)
    print(f"\n✓ Validation results saved: {val_results_path}")
    
    # Save summary
    summary_path = output_folder / "validation_summary.json"
    with open(summary_path, 'w') as f:
        json.dump(summary, f, indent=2)
    print(f"✓ Summary saved: {summary_path}")
    
    # Save best config
    config_path = output_folder / "best_config.json"
    config_data = {
        'diameter': best_config.diameter,
        'flow_threshold': best_config.flow_threshold,
        'cellprob_threshold': best_config.cellprob_threshold,
        'model_type': model_type,
        'seed': random_seed,
        'patients': patients,
    }
    with open(config_path, 'w') as f:
        json.dump(config_data, f, indent=2)
    print(f"✓ Best config saved: {config_path}")
    
    # Final summary
    print("\n" + "="*80)
    print("PIPELINE COMPLETE")
    print("="*80)
    print(f"Output folder: {output_folder}")
    print(f"\nResults:")
    print(f"  - Hyperparameter tuning: {tuning_path}")
    print(f"  - Validation results: {val_results_path}")
    print(f"  - Validation summary: {summary_path}")
    print(f"  - Best configuration: {config_path}")
    if val_output.exists():
        print(f"  - Example visualizations: {val_output}")
    print("="*80 + "\n")


if __name__ == "__main__":
    # Edit these parameters to customize the pipeline
    main(
        data_root=Path(r"D:\Leukemia FL Images"),
        patients=["Patient 5A", "Patient 7A"],
        output_folder=Path("cellpose_results"),
        model_type="cpsam",
        use_gpu=True,
        random_seed=42,
        diameter_range=(80, 150, 20),
        flow_threshold_range=(0.2, 0.6, 0.1),
        cellprob_threshold_range=(-1, 1, 1),
        channel_mode="left"
    )

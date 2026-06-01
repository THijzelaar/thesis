"""
Test script for Methods 4 & 5 (Correlation and Sensitivity Analysis)
Runs the full multi-level UMAP analysis pipeline on 10 test FILES (not all files from receptors).
Limits data loading to first 10 files to test quickly.
"""

import sys
import os
from pathlib import Path
import tempfile
import shutil

# Add parent directory to path FIRST, before any other imports
sys.path.insert(0, "/mnt/c/Users/20203080/OneDrive - TU Eindhoven/Documents/Uni/Thesis/Scripts")

from multi_level_umap_analysis import run_multi_level_umap_analysis, RANDOM_SEEDS

def create_limited_analysis_folder(source_receptor_path, max_files=10):
    """
    Create a temporary analysis folder with only the first 10 fingerprint files.
    This allows testing the full pipeline without loading all data.
    
    Parameters:
    -----------
    source_receptor_path : Path
        Path to the receptor folder with all files
    max_files : int
        Maximum number of files to copy (default 10)
    
    Returns:
    --------
    Path : Path to temporary folder with limited files
    """
    import glob
    
    # Create temporary directory
    temp_dir = Path(tempfile.mkdtemp(prefix="test_umap_limited_"))
    
    print(f"  Creating limited analysis folder with max {max_files} files...")
    print(f"  Temp directory: {temp_dir}")
    
    # Find all fingerprint files
    pattern = source_receptor_path / "**" / "*all_tracks_features*.csv"
    all_files = sorted(list(source_receptor_path.glob("**/*all_tracks_features*.csv")))
    
    # Exclude healthy files
    files_to_copy = [f for f in all_files if '_Healthy' not in str(f)][:max_files]
    
    print(f"  Found {len(all_files)} total files, copying {len(files_to_copy)} non-healthy files")
    
    # Copy selected files, preserving folder structure
    for file_path in files_to_copy:
        # Get relative path and recreate it in temp folder
        try:
            rel_path = file_path.relative_to(source_receptor_path)
            temp_file_path = temp_dir / rel_path
            temp_file_path.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(file_path, temp_file_path)
        except Exception as e:
            print(f"  Warning: Failed to copy {file_path}: {e}")
    
    print(f"  ✓ Created limited analysis folder with {len(files_to_copy)} files")
    return temp_dir

def cleanup_temp_folder(temp_dir):
    """Remove temporary analysis folder."""
    if temp_dir.exists():
        shutil.rmtree(temp_dir, ignore_errors=True)

def main():
    """Run test analysis on 10 files total (limited to quick testing)."""
    
    # Configuration
    BASE_RESULTS_DIR = "/mnt/c/Users/20203080/OneDrive - TU Eindhoven/Documents/Uni/Thesis/Results/Leukemia_split"
    TEST_OUTPUT_DIR = "/mnt/c/Users/20203080/OneDrive - TU Eindhoven/Documents/Uni/Thesis/Results/test_umap_methods_4_5"
    SAMPLE_FRACTION = 0.5  # Sample 50% for quick testing
    FILES_PER_RECEPTOR = 10  # Max 10 files per receptor folder
    MAX_RECEPTORS = 1  # Test with just 1 receptor (but with 10 files)
    
    # Get list of receptor folders
    base_path = Path(BASE_RESULTS_DIR)
    excluded_dirs = {'Analysis', 'Patient_vs_CellLine_Comparison', 'leukemia_analysis', 'multi_level_umap', 'test_umap_analysis_methods_4_5'}
    
    # Get receptor folders
    receptor_folders = [d for d in sorted(base_path.iterdir()) 
                       if d.is_dir() and d.name not in excluded_dirs]
    receptor_names = [d.name for d in receptor_folders]
    
    # Limit to first receptor with 10 files for testing
    receptor_names = receptor_names[:MAX_RECEPTORS]
    
    print("\n" + "="*80)
    print("TESTING METHODS 4 & 5: CORRELATION AND SENSITIVITY ANALYSIS")
    print("="*80)
    print(f"Base results directory: {BASE_RESULTS_DIR}")
    print(f"Test output directory: {TEST_OUTPUT_DIR}")
    print(f"Number of receptors to test: {len(receptor_names)}")
    print(f"Files per receptor: {FILES_PER_RECEPTOR} (for quick testing)")
    print(f"Receptors: {receptor_names}")
    print(f"Random seeds: {RANDOM_SEEDS[0]} (first seed only for quick testing)")
    print(f"Sample fraction: {SAMPLE_FRACTION*100:.1f}%")
    print("="*80 + "\n")
    
    # Create test output directory
    test_output_path = Path(TEST_OUTPUT_DIR)
    test_output_path.mkdir(parents=True, exist_ok=True)
    
    # Process each receptor
    successful_receptors = []
    failed_receptors = []
    temp_folders = []
    
    for idx, receptor_name in enumerate(receptor_names, 1):
        print(f"\n{'='*80}")
        print(f"[{idx}/{len(receptor_names)}] PROCESSING RECEPTOR: {receptor_name}")
        print(f"{'='*80}")
        
        receptor_path = base_path / receptor_name
        receptor_output_dir = test_output_path / receptor_name
        
        # Create limited analysis folder
        print(f"\nPreparing test data from: {receptor_path}")
        limited_analysis_folder = create_limited_analysis_folder(receptor_path, max_files=FILES_PER_RECEPTOR)
        temp_folders.append(limited_analysis_folder)
        
        print(f"Output directory: {receptor_output_dir}")
        
        try:
            # Run analysis with first seed only (for quick testing)
            test_seed = RANDOM_SEEDS[0]
            output_dir = receptor_output_dir / f"seed_{test_seed}"
            
            print(f"\nRunning analysis with seed: {test_seed}")
            run_multi_level_umap_analysis(
                str(limited_analysis_folder),  # Use limited folder instead of full receptor folder
                str(output_dir), 
                sample_fraction=SAMPLE_FRACTION,
                random_state=test_seed
            )
            
            successful_receptors.append(receptor_name)
            print(f"\n✓ Successfully completed {receptor_name}")
            
        except Exception as e:
            failed_receptors.append((receptor_name, str(e)))
            print(f"\n✗ Failed to process {receptor_name}")
            print(f"Error: {type(e).__name__}: {str(e)[:200]}")
            import traceback
            traceback.print_exc()
    
    # Summary
    print("\n" + "="*80)
    print("TEST PIPELINE SUMMARY")
    print("="*80)
    print(f"\nSuccessful receptors ({len(successful_receptors)}):")
    for receptor in successful_receptors:
        print(f"  ✓ {receptor}")
    
    if failed_receptors:
        print(f"\nFailed receptors ({len(failed_receptors)}):")
        for receptor, error in failed_receptors:
            print(f"  ✗ {receptor}")
            print(f"    Error: {error[:100]}")
    
    print(f"\nTest output directory: {test_output_path}")
    print(f"Results saved to: {test_output_path}")
    print("\n" + "="*80)
    print("Output includes (for each receptor):")
    print("  - track_level/")
    print("    - track_level_umap_colored.svg")
    print("    - track_level_umap_uncolored.svg")
    print("    - track_feature_umap_correlations.csv (METHOD 4)")
    print("    - track_correlation_heatmap.svg (METHOD 4)")
    print("    - track_feature_sensitivity.csv (METHOD 5)")
    print("    - track_sensitivity_analysis.svg (METHOD 5)")
    print("  - cell_level/")
    print("    - cell_level_umap_colored.svg")
    print("    - cell_level_umap_uncolored.svg")
    print("    - cell_feature_umap_correlations.csv (METHOD 4)")
    print("    - cell_correlation_heatmap.svg (METHOD 4)")
    print("    - cell_feature_sensitivity.csv (METHOD 5)")
    print("    - cell_sensitivity_analysis.svg (METHOD 5)")
    print("  - patient_level/")
    print("    - patient_level_umap_colored.svg")
    print("    - patient_level_umap_uncolored.svg")
    print("    - patient_feature_umap_correlations.csv (METHOD 4)")
    print("    - patient_correlation_heatmap.svg (METHOD 4)")
    print("    - patient_feature_sensitivity.csv (METHOD 5)")
    print("    - patient_sensitivity_analysis.svg (METHOD 5)")
    print("="*80)
    print("\nMETHOD 4 - Correlation Analysis:")
    print("  - Shows which features drive UMAP axes (horizontal and vertical)")
    print("  - Pearson correlation (linear relationship)")
    print("  - Spearman correlation (rank-based, more robust)")
    print("\nMETHOD 5 - Sensitivity Analysis:")
    print("  - Shows how much UMAP coordinates change when features are perturbed")
    print("  - Uses finite difference approximation of Jacobian")
    print("  - Identifies features with highest impact on UMAP layout")
    print("="*80 + "\n")
    
    # Cleanup temporary folders
    print("Cleaning up temporary folders...")
    for temp_folder in temp_folders:
        cleanup_temp_folder(temp_folder)
    print("✓ Cleanup complete")

if __name__ == "__main__":
    main()


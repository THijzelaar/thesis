"""
Run Multi-Receptor Patient Comparison Analysis

Compare FLT, Tala, TIM, and Vada receptors with track-level and ROI-level analysis
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

# Import from utils and analysis modules
from utils import RECEPTORS, TREATED_PATIENTS, UNTREATED_PATIENTS, TREATMENT_PAIRS, results_base, output_classification, setup_plot_style
from exploratory_analysis.compare_treated_vs_untreated import (
    load_all_flt_data, create_roi_level_dataframe,
    compare_track_level_distributions, compare_roi_level_distributions,
    calculate_per_patient_similarity_to_treated, create_comparison_visualizations,
    save_comparison_results, compare_all_patients_to_reference,
    create_combined_receptor_heatmap, create_receptor_comparison_plots,
    create_multireceptor_comparison_heatmaps
)
import pandas as pd
import numpy as np
import gc


def run_multireceptor_analysis(analysis_folder, output_folder=None, reference_patients=None):
    """
    Run multi-receptor patient comparison analysis with track-level analysis.
    
    Compares all patients to multiple reference patients (3B, 4B, combined treated, and 6A).
    Shows track-level Wasserstein distances for every receptor and every feature.
    
    OPTIMIZED: Loads all patient track data ONCE, then reuses for all receptors.
    
    Parameters:
    -----------
    analysis_folder : str or Path
        Path to parent folder containing FLT, Tala, TIM, Vada receptors
    output_folder : str or Path, optional
        Output folder for results
    reference_patients : list, optional
        List of reference patient IDs. Default: ['3B', '4B', 'treated_combined', '6A']
    """
    if reference_patients is None:
        reference_patients = ['3B', '4B', 'treated_combined', '6A']

    setup_plot_style('paper')
    
    print("\n" + "="*80)
    print("MULTI-RECEPTOR PATIENT COMPARISON ANALYSIS")
    print(f"Reference Patients: {reference_patients}")
    print("="*80)
    
    analysis_path = Path(analysis_folder)
    
    # Setup output directory
    if output_folder is None:
        output_folder = output_classification() / "multi_receptor_patient_comparison"
    else:
        output_folder = Path(output_folder)
    
    output_folder.mkdir(parents=True, exist_ok=True)
    print(f"Output folder: {output_folder}\n")
    
    # ========================================================================
    # LOAD ALL PATIENT DATA ONCE (per receptor)
    # ========================================================================
    # We'll load per receptor but keep patient data in memory for all analyses
    all_track_level_data = {}  # {receptor: {patient: track_data}}
    all_roi_data = {}          # {receptor: df_roi}
    
    for receptor in RECEPTORS:
        receptor_path = analysis_path / receptor
        
        if not receptor_path.exists():
            print(f"\n⚠ {receptor} folder not found at {receptor_path}, skipping")
            continue
        
        print(f"\nLoading {receptor} data...")
        try:
            patient_data_roi, track_level_data = load_all_flt_data(
                receptor_path,
                include_track_level=True,
                use_cache=True
            )
            all_track_level_data[receptor] = track_level_data
            all_roi_data[receptor] = create_roi_level_dataframe(patient_data_roi)
            print(f"  ✓ {receptor}: {len(all_roi_data[receptor])} ROI data points")
            del patient_data_roi  # Don't need this anymore
        except Exception as e:
            print(f"  ✗ Error loading {receptor}: {e}")
            continue
    
    print(f"\n✓ All receptor data loaded. Starting analysis...\n")
    
    # ========================================================================
    # ANALYZE EACH RECEPTOR (reusing loaded data)
    # ========================================================================
    all_results = {}
    
    for receptor in RECEPTORS:
        if receptor not in all_track_level_data:
            print(f"\n⚠ {receptor} not available (failed to load)")
            continue
        
        receptor_output = output_folder / receptor
        
        # Check if results already exist
        track_csv = receptor_output / "track_level_comparison.csv"
        roi_csv = receptor_output / "roi_level_comparison.csv"
        similarity_csv = receptor_output / "per_patient_similarity.csv"
        
        if track_csv.exists() and roi_csv.exists() and similarity_csv.exists():
            print(f"\n✓ {receptor} results already exist - loading from CSV")
            try:
                df_track_comparison = pd.read_csv(track_csv)
                df_roi_comparison = pd.read_csv(roi_csv)
                df_similarity = pd.read_csv(similarity_csv)
                
                track_level_data = all_track_level_data[receptor]
                df_roi = all_roi_data[receptor]
                
                all_results[receptor] = {
                    'track_comparison': df_track_comparison,
                    'roi_comparison': df_roi_comparison,
                    'similarity': df_similarity,
                    'track_data': track_level_data
                }
                continue  # Skip to next receptor
            except Exception as e:
                print(f"  ⚠ Could not load from CSV: {e}, recalculating...")
        
        print("\n" + "="*80)
        print(f"{receptor} RECEPTOR ANALYSIS")
        print("="*80)
        
        try:
            # Use preloaded data
            track_level_data = all_track_level_data[receptor]
            df_roi = all_roi_data[receptor]
            
            # ================================================================
            # Per-metric Wasserstein distances (Track-level)
            # ================================================================
            print(f"\nTrack-level analysis for {receptor}...")
            df_track_comparison = compare_track_level_distributions(track_level_data)
            
            # ================================================================
            # ROI-level analysis
            # ================================================================
            print(f"\nROI-level analysis for {receptor}...")
            df_roi_comparison = compare_roi_level_distributions(df_roi)
            
            # ================================================================
            # Per-patient similarity
            # ================================================================
            print(f"\nPer-patient similarity for {receptor}...")
            df_similarity = calculate_per_patient_similarity_to_treated(track_level_data, df_roi)
            
            # ================================================================
            # TRACK-LEVEL COMPARISONS TO ALL REFERENCE PATIENTS
            # ================================================================
            print(f"\n{'='*70}")
            print(f"TRACK-LEVEL COMPARISONS TO REFERENCE PATIENTS")
            print(f"{'='*70}")
            
            receptor_output = output_folder / receptor
            receptor_output.mkdir(parents=True, exist_ok=True)
            
            reference_comparison_results = {}
            
            for ref_patient in reference_patients:
                print(f"\n--- Comparing to reference: {ref_patient} ---")
                
                # Handle special case of "treated_combined"
                actual_ref_patient = ref_patient
                if ref_patient == 'treated_combined':
                    # Try to combine data from all treated patients in TREATMENT_PAIRS
                    all_treated_patients = list(TREATMENT_PAIRS.values())
                    available_treated = [p for p in all_treated_patients if p in track_level_data]
                    if len(available_treated) >= 2:
                        # Multiple available - use all of them
                        print(f"  ℹ Using {', '.join(available_treated)} as treated reference")
                    elif len(available_treated) == 1:
                        # Only one available - use that one
                        actual_ref_patient = available_treated[0]
                        print(f"  ⚠ Only {actual_ref_patient} available, using as treated reference instead of combined")
                    else:
                        # Neither available
                        all_treated_str = ', '.join(list(TREATMENT_PAIRS.values()))
                        print(f"  ⚠ Could not create treated reference - none of {all_treated_str} found in {receptor}")
                        continue
                else:
                    # Regular reference patient
                    if ref_patient not in track_level_data:
                        print(f"  ⚠ Reference patient {ref_patient} not found in {receptor}")
                        continue
                
                # Compare all patients to this reference
                df_ref_comparison = compare_all_patients_to_reference(
                    track_level_data, df_roi, 
                    actual_ref_patient, comparison_type='track'
                )
                
                if len(df_ref_comparison) > 0:
                    reference_comparison_results[ref_patient] = df_ref_comparison
                    
                    # Save reference comparison results
                    output_file = receptor_output / f"track_comparison_vs_{ref_patient}.csv"
                    df_ref_comparison.to_csv(output_file, index=False)
                    print(f"  ✓ Saved: {output_file.name}")
                else:
                    print(f"  ⚠ No comparison results for reference {ref_patient}")
            
            # ================================================================
            # Visualizations
            # ================================================================
            print(f"\nCreating visualizations for {receptor}...")
            create_comparison_visualizations(track_level_data, df_roi, df_track_comparison,
                                            df_roi_comparison, df_similarity, 
                                            receptor_output)
            
            # Save results
            save_comparison_results(df_track_comparison, df_roi_comparison, df_similarity,
                                   receptor_output)
            
            # Store for later use
            all_results[receptor] = {
                'track_comparison': df_track_comparison,
                'roi_comparison': df_roi_comparison,
                'similarity': df_similarity,
                'reference_comparisons': reference_comparison_results,
                'track_data': track_level_data
            }
            
            print(f"\n✓ {receptor} analysis complete")
            
            # Clean up comparison results (keep track_data for multireceptor plots)
            del df_track_comparison, df_roi_comparison, df_similarity, reference_comparison_results
            gc.collect()
            
        except Exception as e:
            print(f"\n✗ Error analyzing {receptor}: {e}")
            import traceback
            traceback.print_exc()
            continue
    
    # ========================================================================
    # Create Multi-Receptor Comparison Heatmaps (1 row × 4 columns)
    # ========================================================================
    print("\n" + "="*80)
    print("CREATING MULTI-RECEPTOR COMPARISON HEATMAPS")
    print("="*80)
    
    for ref_patient in reference_patients:
        print(f"\nGenerating subplots for reference: {ref_patient}")
        try:
            create_multireceptor_comparison_heatmaps(all_results, ref_patient, output_folder)
        except Exception as e:
            print(f"  ⚠ Could not create heatmap for {ref_patient}: {e}")
    
    # ========================================================================
    # Summary
    # ========================================================================
    print("\n" + "="*80)
    print("ANALYSIS COMPLETE")
    print("="*80)
    print(f"Results saved to: {output_folder}")
    print(f"\nGenerated files per receptor:")
    print(f"  - [FLT/Tala/TIM/Vada]/track_level_comparison.csv")
    print(f"  - [FLT/Tala/TIM/Vada]/roi_level_comparison.csv")
    print(f"  - [FLT/Tala/TIM/Vada]/per_patient_similarity.csv")
    print(f"  - [FLT/Tala/TIM/Vada]/track_comparison_vs_3B.csv")
    print(f"  - [FLT/Tala/TIM/Vada]/track_comparison_vs_4B.csv")
    print(f"  - [FLT/Tala/TIM/Vada]/track_comparison_vs_treated_combined.csv")
    print(f"  - [FLT/Tala/TIM/Vada]/track_comparison_vs_6A.csv")
    print(f"  - [FLT/Tala/TIM/Vada]/[7 visualization PNG files]")
    print(f"\nMulti-Receptor Comparison Plots:")
    for ref_patient in reference_patients:
        print(f"  - multireceptor_heatmaps_vs_{ref_patient}.png")
    print(f"\n✓ TRACK-LEVEL WASSERSTEIN DISTANCES: All patients vs. all references, all receptors")
    print(f"✓ Missing measurements handled: NaN for unavailable data")
    print(f"✓ Multi-receptor subplot heatmaps (1 row × 4 columns): All metrics vs. all patients")
    
    return all_results


if __name__ == "__main__":
    # Run multi-receptor analysis
    # This folder should contain: FLT/, Tala/, TIM/, Vada/ subfolders
    analysis_folder = results_base()
    
    print(f"\nAnalyzing receptors in: {analysis_folder}")
    print(f"Expected folders: FLT, Tala, TIM, Vada")
    
    results = run_multireceptor_analysis(
        analysis_folder,
        reference_patients=['3B', '4B', 'treated_combined', '6A']
    )

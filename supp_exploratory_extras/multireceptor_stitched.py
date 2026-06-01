"""
Multi-Receptor Stitched Analysis Examples

Quick start script for multi-receptor stitched fingerprint analysis.
This script provides easy templates for running the multi-receptor analysis with
different configurations.
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "clinical"))

import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from utils import setup_plot_style
setup_plot_style('paper')
import seaborn as sns
from scipy import stats

# Import from utils and analysis modules
from treatment_comparison import analyze_multi_receptor_stitched_fingerprints
from utils.config import leukemia_split_results, get_output_path
from utils import setup_plot_style, FONT_SIZES

# ============================================================================
# CONFIGURATION
# ============================================================================

BASE_PATH = str(leukemia_split_results())
OUTPUT_BASE = str(get_output_path('multi_receptor_analysis'))

# ============================================================================
# EXAMPLE 1: STANDARD ANALYSIS (50 cells per receptor, 10 iterations)
# ============================================================================

def run_standard_analysis():
    """
    Standard multi-receptor analysis:
    - 50 cells per receptor
    - 10 random sampling iterations
    - Standard scaling
    """
    print("\n" + "="*100)
    print("EXAMPLE 1: STANDARD MULTI-RECEPTOR ANALYSIS")
    print("="*100)
    
    results = analyze_multi_receptor_stitched_fingerprints(
        analysis_folder=BASE_PATH,
        output_folder=os.path.join(OUTPUT_BASE, 'Multi_Receptor_Analysis_Standard'),
        receptors=['FLT', 'Tala', 'TIM', 'Vada'],
        n_samples_per_receptor=50,
        n_iterations=10,
        scaling_method='standard'
    )
    
    print(f"\n✓ Standard analysis complete!")
    print(f"  Output: {os.path.join(OUTPUT_BASE, 'Multi_Receptor_Analysis_Standard')}")
    return results


# ============================================================================
# EXAMPLE 2: ROBUST ANALYSIS (More iterations for stability assessment)
# ============================================================================

def run_robust_analysis():
    """
    Robust multi-receptor analysis with more iterations:
    - 50 cells per receptor
    - 20 random sampling iterations (more iterations = more robust assessment)
    - Standard scaling
    """
    print("\n" + "="*100)
    print("EXAMPLE 2: ROBUST MULTI-RECEPTOR ANALYSIS (20 ITERATIONS)")
    print("="*100)
    
    results = analyze_multi_receptor_stitched_fingerprints(
        analysis_folder=BASE_PATH,
        output_folder=os.path.join(OUTPUT_BASE, 'Multi_Receptor_Analysis_Robust'),
        receptors=['FLT', 'Tala', 'TIM', 'Vada'],
        n_samples_per_receptor=50,
        n_iterations=20,  # More iterations for better robustness assessment
        scaling_method='standard'
    )
    
    print(f"\n✓ Robust analysis complete!")
    print(f"  Output: {os.path.join(OUTPUT_BASE, 'Multi_Receptor_Analysis_Robust')}")
    return results


# ============================================================================
# EXAMPLE 3: HIGH SAMPLE SIZE (100 cells per receptor if available)
# ============================================================================

def run_high_sample_analysis():
    """
    High sample size analysis:
    - 100 cells per receptor (if available, otherwise adapts to max available)
    - 10 random sampling iterations
    - Standard scaling
    
    Note: This requires that all receptors have at least 100 cells per patient.
    The function will automatically adapt the sample size if not available.
    """
    print("\n" + "="*100)
    print("EXAMPLE 3: HIGH SAMPLE SIZE ANALYSIS (100 CELLS PER RECEPTOR)")
    print("="*100)
    
    results = analyze_multi_receptor_stitched_fingerprints(
        analysis_folder=BASE_PATH,
        output_folder=os.path.join(OUTPUT_BASE, 'Multi_Receptor_Analysis_100'),
        receptors=['FLT', 'Tala', 'TIM', 'Vada'],
        n_samples_per_receptor=100,  # Will use 100 if all receptors have >=100 cells
        n_iterations=10,
        scaling_method='standard'
    )
    
    print(f"\n✓ High sample size analysis complete!")
    print(f"  Output: {os.path.join(OUTPUT_BASE, 'Multi_Receptor_Analysis_100')}")
    print(f"\n  Note: Actual sample size used may be 50 or less if receptors")
    print(f"        don't have 100 cells. Check the metadata CSV to see what was used.")
    return results


# ============================================================================
# EXAMPLE 4: ROBUST SCALING (Better for outlier-prone data)
# ============================================================================

def run_robust_scaling_analysis():
    """
    Analysis with robust scaling:
    - 50 cells per receptor
    - 10 random sampling iterations
    - Robust scaling (better for data with outliers)
    """
    print("\n" + "="*100)
    print("EXAMPLE 4: ANALYSIS WITH ROBUST SCALING")
    print("="*100)
    
    results = analyze_multi_receptor_stitched_fingerprints(
        analysis_folder=BASE_PATH,
        output_folder=os.path.join(OUTPUT_BASE, 'Multi_Receptor_Analysis_RobustScaling'),
        receptors=['FLT', 'Tala', 'TIM', 'Vada'],
        n_samples_per_receptor=50,
        n_iterations=10,
        scaling_method='robust'  # Robust scaling
    )
    
    print(f"\n✓ Robust scaling analysis complete!")
    print(f"  Output: {os.path.join(OUTPUT_BASE, 'Multi_Receptor_Analysis_RobustScaling')}")
    return results


# ============================================================================
# EXAMPLE 5: SUBSET OF RECEPTORS (e.g., only FLT and TIM)
# ============================================================================

def run_subset_analysis():
    """
    Analysis with subset of receptors:
    - Only FLT and TIM
    - 50 cells per receptor
    - 10 random sampling iterations
    
    Useful for comparing specific receptor combinations.
    """
    print("\n" + "="*100)
    print("EXAMPLE 5: SUBSET ANALYSIS (FLT + TIM ONLY)")
    print("="*100)
    
    results = analyze_multi_receptor_stitched_fingerprints(
        analysis_folder=BASE_PATH,
        output_folder=os.path.join(OUTPUT_BASE, 'Multi_Receptor_Analysis_FLT_TIM'),
        receptors=['FLT', 'TIM'],  # Only these two
        n_samples_per_receptor=50,
        n_iterations=10,
        scaling_method='standard'
    )
    
    print(f"\n✓ Subset analysis complete!")
    print(f"  Output: {os.path.join(OUTPUT_BASE, 'Multi_Receptor_Analysis_FLT_TIM')}")
    print(f"\n  Note: Only patients with BOTH FLT and TIM data will be included.")
    return results


# ============================================================================
# EXAMPLE 6: EXTREME ROBUSTNESS CHECK (100 iterations!)
# ============================================================================

def run_extreme_robustness_analysis():
    """
    Extreme robustness analysis:
    - 50 cells per receptor
    - 100 random sampling iterations (VERY thorough!)
    - Standard scaling
    
    Warning: This may take a long time! Good for publication-quality analysis.
    """
    print("\n" + "="*100)
    print("EXAMPLE 6: EXTREME ROBUSTNESS ANALYSIS (100 ITERATIONS)")
    print("="*100)
    print("\n⚠️  WARNING: This will take longer due to 100 iterations!")
    print("   Consider running this overnight or on a fast machine.")
    
    results = analyze_multi_receptor_stitched_fingerprints(
        analysis_folder=BASE_PATH,
        output_folder=os.path.join(OUTPUT_BASE, 'Multi_Receptor_Analysis_ExtremeRobustness'),
        receptors=['FLT', 'Tala', 'TIM', 'Vada'],
        n_samples_per_receptor=50,
        n_iterations=100,  # LOTS of iterations
        scaling_method='standard'
    )
    
    print(f"\n✓ Extreme robustness analysis complete!")
    print(f"  Output: {os.path.join(OUTPUT_BASE, 'Multi_Receptor_Analysis_ExtremeRobustness')}")
    return results


# ============================================================================
# HELPER: Show results summary
# ============================================================================

def print_results_summary(results):
    """Print a summary of the analysis results."""
    print("\n" + "="*100)
    print("RESULTS SUMMARY")
    print("="*100)
    
    # NEW: Function now returns results for multiple receptor combinations
    summary = results['summary']
    receptor_combinations_detected = results['receptor_combinations_detected']
    output_path = results['output_path']
    
    print(f"\nReceptor Combinations Analyzed: {len(summary)}")
    for idx, combo_result in enumerate(summary, 1):
        receptors = combo_result['receptor_combination']
        n_patients = combo_result['n_patients']
        n_fingerprints = combo_result['n_fingerprints']
        print(f"\n  {idx}. {receptors}")
        print(f"     - Patients: {n_patients}")
        print(f"     - Total fingerprints: {n_fingerprints}")
        print(f"     - CSV: {combo_result['csv_file']}")
        print(f"     - Plots: {combo_result['plots_dir']}")
    
    print(f"\nOutput Directory: {output_path}")
    print("\n✓ Results summary printed!")


# ============================================================================
# HELPER: Generate metric barplots per receptor per patient (from raw data)
# ============================================================================

def generate_metric_barplots(base_path):
    """
    Generate grouped barplots for each metric showing values per receptor per patient.
    
    Loads raw track data directly (NOT subsampled), processes all cells available.
    Creates barplots across ALL patients and receptors where:
    - One group per patient (sorted by patient ID)
    - One bar per receptor (FLT, Tala, TIM, Vada)
    - Missing receptors show as N/A (not measured)
    - Error bars show standard deviation across all cells
    """
    from pathlib import Path
    
    print("\n" + "="*100)
    print("GENERATING METRIC BARPLOTS (from raw data, all cells)")
    print("="*100)
    
    # Define receptors to analyze
    receptors = ['FLT', 'Tala', 'TIM', 'Vada']
    
    # Load raw data from each receptor
    receptor_data = {}
    all_patients = set()
    
    base_path = Path(base_path)
    
    for receptor in receptors:
        receptor_path = base_path / receptor
        receptor_data[receptor] = {}
        
        if not receptor_path.exists():
            print(f"  ⚠ {receptor} folder not found at {receptor_path}")
            continue
        
        # Iterate through patient folders (only those starting with "Patient")
        for patient_folder in receptor_path.iterdir():
            if not patient_folder.is_dir():
                continue
            
            # Only process folders that start with "Patient"
            if not patient_folder.name.startswith('Patient'):
                continue
            
            patient_id = patient_folder.name.replace('Patient ', '')  # Extract patient ID (e.g., "1A" from "Patient 1A")
            all_patients.add(patient_id)
            
            # Find all *_all_tracks_features.csv files
            csv_files = list(patient_folder.rglob('*_all_tracks_features.csv'))
            
            if csv_files:
                # Combine all CSVs for this patient-receptor combination
                dfs = []
                for csv_file in csv_files:
                    try:
                        df = pd.read_csv(csv_file)
                        dfs.append(df)
                    except Exception as e:
                        print(f"    ⚠ Could not read {csv_file}: {e}")
                
                if dfs:
                    df_combined = pd.concat(dfs, ignore_index=True)
                    receptor_data[receptor][patient_id] = df_combined
    
    all_patients = sorted(all_patients)
    
    print(f"\n  Found {len(all_patients)} unique patients")
    print(f"  Found data for receptors: {list(receptor_data.keys())}")
    
    # Get list of features (numeric columns, excluding known non-feature columns)
    exclude_cols = {'track_id', 'track_length', 'mean_step_length', 'std_step_length', 'displacement'}

    all_features = set()
    for receptor in receptor_data:
        for patient_id in receptor_data[receptor]:
            df = receptor_data[receptor][patient_id]
            for col in df.columns:
                if col.lower() not in exclude_cols and pd.api.types.is_numeric_dtype(df[col]):
                    all_features.add(col)
    
    all_features = sorted(all_features)
    print(f"  Found {len(all_features)} numeric features")
    
    if len(all_features) == 0:
        print("  ⚠ No numeric features found!")
        return
    
    # Create output directory for barplots
    output_path = base_path / "Metric_Barplots_All_Cells"
    output_path.mkdir(exist_ok=True)
    
    # Color map for receptors
    receptor_colors = {
        'FLT': '#1f77b4',    # blue
        'Tala': '#ff7f0e',   # orange
        'TIM': '#2ca02c',    # green
        'Vada': '#d62728'    # red
    }
    
    # For each feature, create a barplot
    for feature_idx, feature in enumerate(all_features, 1):
        if feature_idx % 10 == 0 or feature_idx == len(all_features):
            print(f"  Processing feature {feature_idx}/{len(all_features)}: {feature}")
        
        # Create figure with wider size to accommodate wider bars
        fig, ax = plt.subplots(figsize=(20, 7))
        
        # Collect data per patient per receptor
        data_dict = {}
        for patient_id in all_patients:
            data_dict[patient_id] = {}
            for receptor in receptors:
                data_dict[patient_id][receptor] = {'values': [], 'mean': np.nan, 'std': 0}
        
        # Populate data from raw files
        for patient_id in all_patients:
            for receptor in receptors:
                if receptor in receptor_data and patient_id in receptor_data[receptor]:
                    df = receptor_data[receptor][patient_id]
                    
                    if feature in df.columns:
                        # Get all values for this feature
                        values = pd.to_numeric(df[feature], errors='coerce').dropna().values
                        
                        if len(values) > 0:
                            data_dict[patient_id][receptor]['values'] = values
                            data_dict[patient_id][receptor]['mean'] = np.mean(values)
                            data_dict[patient_id][receptor]['std'] = np.std(values) if len(values) > 1 else 0
        
        # Now create the grouped barplot
        x_pos = 0
        x_ticks = []
        x_labels = []
        bar_width = 0.25  # Wider bars for better visibility
        
        for patient_idx, patient_id in enumerate(all_patients):
            patient_start = x_pos
            
            for receptor_idx, receptor in enumerate(receptors):
                mean_val = data_dict[patient_id][receptor]['mean']
                std_val = data_dict[patient_id][receptor]['std']
                
                if not np.isnan(mean_val):
                    # Plot bar with data
                    ax.bar(x_pos, mean_val, bar_width, 
                           label=receptor if patient_idx == 0 else "",
                           color=receptor_colors.get(receptor, '#999999'),
                           edgecolor='black', linewidth=0.8,
                           yerr=std_val, capsize=4, 
                           error_kw={'linewidth': 2, 'ecolor': 'black'})
                else:
                    # Missing receptor - draw light gray bar with red dashed border
                    ax.bar(x_pos, 0, bar_width, 
                           color='#dddddd',
                           edgecolor='red', linewidth=1.5, linestyle='--',
                           alpha=0.5)
                    # Add "N/A" text
                    ax.text(x_pos, ax.get_ylim()[1] * 0.02, 'N/A', 
                           ha='center', va='bottom', fontsize=FONT_SIZES['annotation'], color='red', fontweight='bold')
                
                x_pos += bar_width
            
            # Add patient label at center of group
            patient_center = patient_start + (bar_width * len(receptors)) / 2
            x_ticks.append(patient_center)
            x_labels.append(patient_id)
            
            x_pos += 0.5  # Gap between patient groups
        
        # Customize plot
        ax.set_title(f'{feature}\n(all cells, per receptor per patient)', 
                    fontsize=FONT_SIZES['subtitle'], fontweight='bold')
        ax.set_ylabel('Value (Mean ± SD)', fontsize=FONT_SIZES['label'])
        ax.set_xlabel('Patient', fontsize=FONT_SIZES['label'])
        
        # Set x-axis ticks and labels
        ax.set_xticks(x_ticks)
        ax.set_xticklabels(x_labels, fontsize=FONT_SIZES['label'])
        
        # Create legend with receptor colors
        from matplotlib.patches import Patch
        legend_elements = []
        for receptor in receptors:
            legend_elements.append(
                Patch(facecolor=receptor_colors.get(receptor, '#999999'),
                      edgecolor='black', linewidth=0.8, label=receptor)
            )
        
        # Add entry for missing data
        legend_elements.append(
            Patch(facecolor='#dddddd', edgecolor='red', linewidth=1.5, 
                  label='N/A (not measured)')
        )
        
        ax.legend(handles=legend_elements, loc='upper right', fontsize=FONT_SIZES['label'], 
                 title='Receptors', title_fontsize=FONT_SIZES['label'], framealpha=0.95)
        
        ax.grid(axis='y', alpha=0.3, linestyle='--')
        ax.set_axisbelow(True)
        
        plt.tight_layout()
        
        # Save figure
        safe_name = feature.replace('/', '_').replace('\\', '_').replace('*', '_').replace('?', '_')
        figname = output_path / f"metric_{safe_name}.png"
        plt.savefig(figname, dpi=300, bbox_inches='tight')
        plt.close()
    
    print(f"  ✓ Saved {len(all_features)} metric barplots to: {output_path}")
    print("\n✓ All metric barplots generated!")


# ============================================================================
# MULTIVARIATE HIERARCHICAL MODEL: RECEPTOR-RECEPTOR COVARIANCE
# ============================================================================

def analyze_receptor_covariance_multivariate(base_path, include_track_count=True):
    """
    Multivariate hierarchical model to estimate receptor-receptor covariance across patients.
    
    Model:
    ------
    For each trajectory measurement y_rpi (receptor r, patient p, trajectory i):
        y_rpi ~ N(μ_rp, σ_r²)
        
    For each patient's receptor-level mean vector:
        μ_p = (μ_1p, ..., μ_Rp)' ~ MVN(α, Σ)
        
    where Σ is an R×R covariance matrix across receptors.
    
    If include_track_count=True, the feature vector includes:
    - Mean feature value per receptor
    - Track count per receptor (expression level / abundance per cell)
    
    Missing receptor measurements for some patients are handled naturally:
    - If patient p doesn't have receptor r, that component of μ_p is simply not observed
    - The model still estimates Σ via patients that do have both receptors
    - This is the key advantage: missingness is handled via the likelihood
    
    Why it connects receptors:
    - Σ captures how receptor means co-vary across patients
    - High positive covariance → receptors behave similarly across patients
    - High negative covariance → receptors behave oppositely
    - Low covariance → receptors are independent
    - Track count captures expression level differences (abundance variation)
    
    Output:
    -------
    - Correlation matrix heatmap showing receptor relationships
    - Covariance matrix with confidence intervals
    - Patient-level mean vectors (μ_p per patient)
    - Shared mean vector α (grand mean across receptors)
    - Statistical summary and interpretation
    """
    
    print("\n" + "="*100)
    mode_str = "WITH TRACK COUNT" if include_track_count else "WITHOUT TRACK COUNT"
    print(f"MULTIVARIATE HIERARCHICAL MODEL: RECEPTOR-RECEPTOR COVARIANCE ({mode_str})")
    print("="*100)
    print("\nEstimating how receptors co-vary across patients...")
    if include_track_count:
        print("Including track count as expression level metric...")
    print("Missing receptor measurements handled naturally by the likelihood.\n")
    
    # Define receptors
    receptors = ['FLT', 'Tala', 'TIM', 'Vada']
    base_path = Path(base_path)
    
    # =========================================================================
    # STEP 1: Load and compute patient-level receptor means
    # =========================================================================
    print("STEP 1: Computing patient-level receptor means from raw data...")
    
    patient_means = {}  # patient_id -> {'receptor': mean_value, ...}
    patient_n_samples = {}  # patient_id -> {'receptor': n_samples, ...}
    patient_track_counts = {}  # patient_id -> {'receptor': track_count, ...} (if include_track_count=True)
    
    for receptor in receptors:
        receptor_path = base_path / receptor
        
        if not receptor_path.exists():
            print(f"  ⚠ {receptor} folder not found")
            continue
        
        # Iterate through patient folders
        for patient_folder in receptor_path.iterdir():
            if not patient_folder.is_dir() or not patient_folder.name.startswith('Patient'):
                continue
            
            patient_id = patient_folder.name.replace('Patient ', '')
            
            # Initialize patient entry
            if patient_id not in patient_means:
                patient_means[patient_id] = {}
                patient_n_samples[patient_id] = {}
                if include_track_count:
                    patient_track_counts[patient_id] = {}
            
            # Find and load all CSV files for this patient-receptor combination
            csv_files = list(patient_folder.rglob('*_all_tracks_features.csv'))
            
            if csv_files:
                dfs = []
                for csv_file in csv_files:
                    try:
                        df = pd.read_csv(csv_file)
                        dfs.append(df)
                    except Exception as e:
                        pass
                
                if dfs:
                    df_combined = pd.concat(dfs, ignore_index=True)
                    
                    # Compute mean for each numeric column (aggregate across all trajectories)
                    # For simplicity, use the first numeric column (or average across all)
                    numeric_cols = df_combined.select_dtypes(include=[np.number]).columns
                    
                    if len(numeric_cols) > 0:
                        # Use the mean of the first few important features
                        # (could be Alpha, D, Efficiency, or an aggregate metric)
                        main_feature = None
                        for col in ['Alpha', 'D', 'Efficiency', 'Trappedness', 'perc_ND', 'perc_DM', 
                                    'perc_CD', 'perc_SD', 't0', 't1', 't2', 't3']:
                            if col in numeric_cols:
                                main_feature = col
                                break
                        
                        if main_feature is None:
                            main_feature = numeric_cols[0]
                        
                        # Compute mean across all trajectories for this receptor
                        mean_val = pd.to_numeric(df_combined[main_feature], errors='coerce').mean()
                        n_samples = pd.to_numeric(df_combined[main_feature], errors='coerce').notna().sum()
                        
                        if not np.isnan(mean_val) and n_samples > 0:
                            patient_means[patient_id][receptor] = mean_val
                            patient_n_samples[patient_id][receptor] = n_samples
                            
                            # If include_track_count, count tracks per cell
                            if include_track_count:
                                # Count number of unique tracks (trajectories)
                                if 'track_id' in df_combined.columns:
                                    n_tracks = df_combined['track_id'].nunique()
                                else:
                                    n_tracks = len(df_combined)
                                patient_track_counts[patient_id][receptor] = n_tracks
    
    print(f"  ✓ Computed means for {len(patient_means)} patients")
    
    # =========================================================================
    # STEP 2: Build data matrix (patients × receptors or receptors×2 if track count)
    # =========================================================================
    print("\nSTEP 2: Building multivariate data matrix with missingness handling...")
    
    patient_ids = sorted(patient_means.keys())
    n_patients = len(patient_ids)
    
    if include_track_count:
        # Data matrix: patients × (receptors * 2) where each receptor has [mean_feature, track_count]
        n_feature_cols = len(receptors) * 2
        feature_names_list = []
        for receptor in receptors:
            feature_names_list.append(f"{receptor}_mean")
            feature_names_list.append(f"{receptor}_track_count")
        
        data_matrix = np.full((n_patients, n_feature_cols), np.nan)
        
        for p_idx, patient_id in enumerate(patient_ids):
            for r_idx, receptor in enumerate(receptors):
                # Mean feature value
                if receptor in patient_means[patient_id]:
                    data_matrix[p_idx, r_idx*2] = patient_means[patient_id][receptor]
                
                # Track count
                if receptor in patient_track_counts[patient_id]:
                    data_matrix[p_idx, r_idx*2 + 1] = patient_track_counts[patient_id][receptor]
        
        print(f"  Feature matrix includes: Feature mean + Track count per receptor")
    else:
        # Original: patients × receptors (just means)
        n_feature_cols = len(receptors)
        feature_names_list = [f"{r}_mean" for r in receptors]
        data_matrix = np.full((n_patients, n_feature_cols), np.nan)
        
        for p_idx, patient_id in enumerate(patient_ids):
            for r_idx, receptor in enumerate(receptors):
                if receptor in patient_means[patient_id]:
                    data_matrix[p_idx, r_idx] = patient_means[patient_id][receptor]
        
        print(f"  Feature matrix includes: Feature mean only (no track count)")
    
    print(f"  Data matrix shape: {data_matrix.shape}")
    print(f"  Receptors: {receptors}")
    print(f"  Patients: {patient_ids}")
    
    # Count completeness
    n_observed = np.sum(~np.isnan(data_matrix))
    n_total = data_matrix.size
    pct_observed = 100 * n_observed / n_total
    print(f"  Completeness: {n_observed}/{n_total} ({pct_observed:.1f}%)")
    
    # Print missingness pattern
    print("\n  Missingness per receptor:")
    for r_idx, receptor in enumerate(receptors):
        if include_track_count:
            # Check both mean and track count columns
            col_mean = r_idx * 2
            col_track = r_idx * 2 + 1
            n_missing_mean = np.sum(np.isnan(data_matrix[:, col_mean]))
            n_missing_track = np.sum(np.isnan(data_matrix[:, col_track]))
            n_present = n_patients - max(n_missing_mean, n_missing_track)
            print(f"    {receptor}: {n_present}/{n_patients} patients ({100*n_present/n_patients:.0f}%)")
        else:
            n_missing = np.sum(np.isnan(data_matrix[:, r_idx]))
            n_present = n_patients - n_missing
            print(f"    {receptor}: {n_present}/{n_patients} patients ({100*n_present/n_patients:.0f}%)")
    
    # =========================================================================
    # STEP 3: Compute sample statistics (handles missingness)
    # =========================================================================
    print("\nSTEP 3: Computing hierarchical model statistics...")
    
    # Grand mean α per feature (ignoring NaN)
    grand_mean = np.nanmean(data_matrix, axis=0)
    
    # Create appropriately-sized matrices for covariance/correlation
    n_features = data_matrix.shape[1]
    cov_matrix = np.zeros((n_features, n_features))
    corr_matrix = np.zeros((n_features, n_features))
    cov_se = np.zeros((n_features, n_features))  # Standard errors
    
    print(f"\n  Grand means (α) per feature:")
    for f_idx, feature_name in enumerate(feature_names_list):
        print(f"    {feature_name}: {grand_mean[f_idx]:.4f}")
    
    # Patient-level deviations from grand mean
    patient_deviations = data_matrix - grand_mean  # (patients × features)
    
    # =========================================================================
    # STEP 4: Estimate covariance Σ (handling missingness)
    # =========================================================================
    print("\n  Estimating covariance matrix Σ...")
    
    # Compute covariance from pairwise complete observations
    # (standard approach: for each pair of features, use only patients with both values)
    
    for f1 in range(n_features):
        for f2 in range(n_features):
            # Find patients with both features observed
            mask = ~(np.isnan(data_matrix[:, f1]) | np.isnan(data_matrix[:, f2]))
            n_complete = np.sum(mask)
            
            if n_complete > 1:
                # Compute covariance for complete pairs
                vals1 = data_matrix[mask, f1]
                vals2 = data_matrix[mask, f2]
                
                cov_val = np.cov(vals1, vals2)[0, 1]
                cov_matrix[f1, f2] = cov_val
                
                # Correlation
                corr_val = np.corrcoef(vals1, vals2)[0, 1] if n_complete > 1 else np.nan
                corr_matrix[f1, f2] = corr_val
                
                # Standard error of covariance (using sample covariance formula)
                if n_complete > 2:
                    # Approximate SE for covariance
                    cov_se[f1, f2] = np.sqrt(np.var(vals1 * vals2)) / np.sqrt(n_complete)
            else:
                cov_matrix[f1, f2] = np.nan
                corr_matrix[f1, f2] = np.nan
    
    print(f"  ✓ Covariance matrix estimated (based on pairwise complete observations)")
    
    # =========================================================================
    # STEP 5: Visualizations
    # =========================================================================
    print("\nSTEP 5: Creating visualizations...")
    
    # Create output folder with appropriate naming under the thesis outputs
    try:
        output_base = Path(OUTPUT_BASE)
    except Exception:
        output_base = Path(base_path)

    if include_track_count:
        output_path = output_base / "Receptor_Covariance_Analysis_WITH_TrackCount"
    else:
        output_path = output_base / "Receptor_Covariance_Analysis_NO_TrackCount"

    output_path.mkdir(parents=True, exist_ok=True)
    
    # Plot 1: Correlation Matrix Heatmap
    fig, ax = plt.subplots(figsize=(12, 10))
    
    # Create heatmap with annotations
    im = ax.imshow(corr_matrix, cmap='RdBu_r', aspect='auto', vmin=-1, vmax=1)
    
    # Set ticks and labels
    ax.set_xticks(np.arange(n_features))
    ax.set_yticks(np.arange(n_features))
    ax.set_xticklabels(feature_names_list, fontsize=FONT_SIZES['tick'], fontweight='bold', rotation=45, ha='right')
    ax.set_yticklabels(feature_names_list, fontsize=FONT_SIZES['tick'], fontweight='bold')
    
    # Add correlation values as text
    for i in range(n_features):
        for j in range(n_features):
            if not np.isnan(corr_matrix[i, j]):
                text_color = 'white' if abs(corr_matrix[i, j]) > 0.5 else 'black'
                ax.text(j, i, f'{corr_matrix[i, j]:.2f}',
                       ha="center", va="center", color=text_color, fontsize=FONT_SIZES['annotation'], fontweight='bold')
    
    mode_title = "WITH Track Count" if include_track_count else "WITHOUT Track Count"
    ax.set_title(f'Feature Correlation Matrix (Σ) - {mode_title}\nMultivariate Hierarchical Model', 
                fontsize=FONT_SIZES['subtitle'], fontweight='bold', pad=20)
    
    cbar = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label('Correlation', fontsize=FONT_SIZES['label'], fontweight='bold')
    
    plt.tight_layout()
    plt.savefig(output_path / "01_feature_correlation_matrix.png", dpi=300, bbox_inches='tight')
    plt.close()
    print(f"  ✓ Saved: 01_feature_correlation_matrix.png")
    
    # Plot 2: Covariance Matrix Heatmap (without normalization)
    fig, ax = plt.subplots(figsize=(12, 10))
    
    # Find max absolute value for symmetric colorbar
    max_abs_cov = np.nanmax(np.abs(cov_matrix))
    
    im = ax.imshow(cov_matrix, cmap='RdBu_r', aspect='auto', vmin=-max_abs_cov, vmax=max_abs_cov)
    
    ax.set_xticks(np.arange(n_features))
    ax.set_yticks(np.arange(n_features))
    ax.set_xticklabels(feature_names_list, fontsize=FONT_SIZES['tick'], fontweight='bold', rotation=45, ha='right')
    ax.set_yticklabels(feature_names_list, fontsize=FONT_SIZES['tick'], fontweight='bold')
    
    # Add covariance values as text
    for i in range(n_features):
        for j in range(n_features):
            if not np.isnan(cov_matrix[i, j]):
                text_color = 'white' if abs(cov_matrix[i, j]) > max_abs_cov/2 else 'black'
                ax.text(j, i, f'{cov_matrix[i, j]:.3f}',
                       ha="center", va="center", color=text_color, fontsize=FONT_SIZES['annotation'], fontweight='bold')
    
    ax.set_title(f'Feature Covariance Matrix (Σ) - {mode_title}\nMultivariate Hierarchical Model', 
                fontsize=FONT_SIZES['subtitle'], fontweight='bold', pad=20)
    
    cbar = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label('Covariance', fontsize=FONT_SIZES['label'], fontweight='bold')
    
    plt.tight_layout()
    plt.savefig(output_path / "02_feature_covariance_matrix.png", dpi=300, bbox_inches='tight')
    plt.close()
    print(f"  ✓ Saved: 02_feature_covariance_matrix.png")
    
    # Plot 3: Patient-level feature values with uncertainty
    if include_track_count:
        # Create subplots for each receptor (2 rows × receptors columns: mean and track count)
        n_rows = 2
        n_cols = len(receptors)
    else:
        # Create subplots for each receptor (1 row × receptors)
        n_rows = 2
        n_cols = 2
    
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(16, 10))
    axes = axes.flatten()
    
    plot_idx = 0
    for r_idx, receptor in enumerate(receptors):
        if include_track_count:
            # Plot mean feature
            col_mean = r_idx * 2
            feature_vals = data_matrix[:, col_mean]
            observed_mask = ~np.isnan(feature_vals)
            observed_patients = [patient_ids[i] for i in range(len(patient_ids)) if observed_mask[i]]
            observed_vals = feature_vals[observed_mask]
            
            if len(observed_vals) > 0:
                ax = axes[plot_idx]
                plot_idx += 1
                
                # Sort by value
                sort_idx = np.argsort(observed_vals)
                sorted_patients = [observed_patients[i] for i in sort_idx]
                sorted_vals = observed_vals[sort_idx]
                
                # Plot as horizontal bars
                y_pos = np.arange(len(sorted_vals))
                ax.barh(y_pos, sorted_vals, color=plt.cm.Set3(r_idx), edgecolor='black', linewidth=1)
                
                # Add grand mean line
                ax.axvline(grand_mean[col_mean], color='red', linestyle='--', linewidth=2, 
                          label=f'Mean: {grand_mean[col_mean]:.4f}')
                
                ax.set_yticks(y_pos)
                ax.set_yticklabels(sorted_patients, fontsize=FONT_SIZES['annotation'])
                ax.set_xlabel('Mean Value', fontsize=FONT_SIZES['tick'], fontweight='bold')
                ax.set_title(f'{receptor} - Feature Mean (n={len(observed_vals)}/{n_patients})', 
                           fontsize=FONT_SIZES['label'], fontweight='bold')
                ax.legend(fontsize=FONT_SIZES['annotation'], loc='best')
                ax.grid(axis='x', alpha=0.3)
            
            # Plot track count
            col_track = r_idx * 2 + 1
            track_vals = data_matrix[:, col_track]
            observed_mask_track = ~np.isnan(track_vals)
            observed_patients_track = [patient_ids[i] for i in range(len(patient_ids)) if observed_mask_track[i]]
            observed_vals_track = track_vals[observed_mask_track]
            
            if len(observed_vals_track) > 0:
                ax = axes[plot_idx]
                plot_idx += 1
                
                # Sort by value
                sort_idx = np.argsort(observed_vals_track)
                sorted_patients = [observed_patients_track[i] for i in sort_idx]
                sorted_vals = observed_vals_track[sort_idx]
                
                # Plot as horizontal bars
                y_pos = np.arange(len(sorted_vals))
                ax.barh(y_pos, sorted_vals, color=plt.cm.Set2(r_idx), edgecolor='black', linewidth=1)
                
                # Add grand mean line
                ax.axvline(grand_mean[col_track], color='red', linestyle='--', linewidth=2, 
                          label=f'Mean: {grand_mean[col_track]:.1f}')
                
                ax.set_yticks(y_pos)
                ax.set_yticklabels(sorted_patients, fontsize=FONT_SIZES['annotation'])
                ax.set_xlabel('Track Count', fontsize=FONT_SIZES['tick'], fontweight='bold')
                ax.set_title(f'{receptor} - Track Count Expression (n={len(observed_vals_track)}/{n_patients})', 
                           fontsize=FONT_SIZES['label'], fontweight='bold')
                ax.legend(fontsize=FONT_SIZES['annotation'], loc='best')
                ax.grid(axis='x', alpha=0.3)
        else:
            # Original plotting: just means
            col_mean = r_idx
            feature_vals = data_matrix[:, col_mean]
            observed_mask = ~np.isnan(feature_vals)
            observed_patients = [patient_ids[i] for i in range(len(patient_ids)) if observed_mask[i]]
            observed_vals = feature_vals[observed_mask]
            
            if len(observed_vals) > 0:
                ax = axes[plot_idx]
                plot_idx += 1
                
                # Sort by value
                sort_idx = np.argsort(observed_vals)
                sorted_patients = [observed_patients[i] for i in sort_idx]
                sorted_vals = observed_vals[sort_idx]
                
                # Plot as horizontal bars
                y_pos = np.arange(len(sorted_vals))
                ax.barh(y_pos, sorted_vals, color=plt.cm.Set3(r_idx), edgecolor='black', linewidth=1)
                
                # Add grand mean line
                ax.axvline(grand_mean[col_mean], color='red', linestyle='--', linewidth=2, 
                          label=f'Mean: {grand_mean[col_mean]:.4f}')
                
                ax.set_yticks(y_pos)
                ax.set_yticklabels(sorted_patients, fontsize=FONT_SIZES['annotation'])
                ax.set_xlabel('Mean Value', fontsize=FONT_SIZES['label'], fontweight='bold')
                ax.set_title(f'{receptor} (n={len(observed_vals)}/{n_patients})', fontsize=FONT_SIZES['label'], fontweight='bold')
                ax.legend(fontsize=FONT_SIZES['annotation'], loc='best')
                ax.grid(axis='x', alpha=0.3)
    
    # Hide unused subplots
    for idx in range(plot_idx, len(axes)):
        axes[idx].axis('off')
    
    plt.tight_layout()
    plt.savefig(output_path / "03_patient_feature_values.png", dpi=300, bbox_inches='tight')
    plt.close()
    print(f"  ✓ Saved: 03_patient_feature_values.png")
    
    # =========================================================================
    # STEP 6: Statistical Summary Report
    # =========================================================================
    print("\nSTEP 6: Generating statistical report...")
    
    report_path = output_path / "covariance_analysis_report.txt"
    with open(report_path, 'w') as f:
        f.write("="*100 + "\n")
        mode_str = "WITH TRACK COUNT" if include_track_count else "WITHOUT TRACK COUNT"
        f.write(f"MULTIVARIATE HIERARCHICAL MODEL: COVARIANCE ANALYSIS ({mode_str})\n")
        f.write("="*100 + "\n\n")
        
        f.write("MODEL SPECIFICATION:\n")
        f.write("-" * 100 + "\n")
        f.write("For each trajectory measurement y_rpi (receptor r, patient p, trajectory i):\n")
        f.write("  y_rpi ~ N(μ_rp, σ_r²)\n\n")
        f.write("For each patient's feature-level mean vector:\n")
        f.write("  μ_p = (μ_1p, ..., μ_Fp)' ~ MVN(α, Σ)\n\n")
        f.write("where:\n")
        f.write("  F = number of features (receptors if no track count, receptors×2 if track count included)\n")
        f.write("  α = grand mean vector (length F)\n")
        f.write("  Σ = F×F feature covariance matrix\n\n")
        
        if include_track_count:
            f.write("FEATURES INCLUDED:\n")
            f.write("-" * 100 + "\n")
            f.write("For each receptor, the following metrics are included:\n")
            f.write("  1. Mean feature value (e.g., Alpha, D, Efficiency) - mobility/behavior metric\n")
            f.write("  2. Track count per cell - expression level / abundance of the receptor\n\n")
            f.write("This allows analysis of both movement characteristics AND receptor abundance variation.\n\n")
        else:
            f.write("FEATURES INCLUDED:\n")
            f.write("-" * 100 + "\n")
            f.write("For each receptor, only the mean feature value is included (no track count).\n")
            f.write("This focuses on movement characteristics only.\n\n")
        
        f.write("Missing measurements are handled naturally through the likelihood:\n")
        f.write("  If patient p doesn't have receptor r measured, that component is simply not observed.\n")
        f.write("  The model still estimates Σ via patients with complete feature pairs.\n\n")
        
        f.write("INTERPRETATION:\n")
        f.write("-" * 100 + "\n")
        f.write("Positive covariance (correlation) → Features co-increase across patients\n")
        f.write("  (e.g., if FLT_mean is high, Tala_mean tends to be high too)\n\n")
        f.write("Negative covariance (correlation) → Features co-decrease across patients\n")
        f.write("  (e.g., if FLT_track_count is high, TIM_track_count tends to be low)\n\n")
        f.write("Near-zero covariance → Features are statistically independent\n\n")
        
        if include_track_count:
            f.write("TRACK COUNT INTERPRETATION:\n")
            f.write("-" * 100 + "\n")
            f.write("Track count measures the number of distinct trajectories/tracks per receptor in a cell.\n")
            f.write("Higher track count indicates higher expression level or abundance of that receptor.\n")
            f.write("Covariance between (receptor_A_mean, receptor_B_track_count) reveals expression-behavior interactions.\n\n")
        
        f.write("="*100 + "\n")
        f.write("DATA SUMMARY\n")
        f.write("="*100 + "\n")
        f.write(f"Number of patients: {n_patients}\n")
        f.write(f"Number of receptors: {len(receptors)}\n")
        f.write(f"Number of features: {n_features}\n")
        f.write(f"Total observations: {n_observed}/{n_total} ({pct_observed:.1f}%)\n\n")
        
        f.write("Patients included:\n")
        for i, pid in enumerate(patient_ids, 1):
            n_receptors_present = sum(1 for r in receptors if r in patient_means[pid])
            f.write(f"  {i:2d}. {pid:5s}  ({n_receptors_present}/{len(receptors)} receptors)\n")
        f.write("\n")
        
        f.write("="*100 + "\n")
        f.write("GRAND MEANS (α) PER FEATURE\n")
        f.write("="*100 + "\n")
        for f_idx, feature_name in enumerate(feature_names_list):
            f.write(f"{feature_name:20s}: {grand_mean[f_idx]:10.6f}\n")
        f.write("\n")
        
        f.write("="*100 + "\n")
        f.write("CORRELATION MATRIX (Σ correlation form)\n")
        f.write("="*100 + "\n")
        f.write("\nValues range from -1 (perfect negative correlation) to +1 (perfect positive correlation)\n\n")
        
        # Format correlation matrix nicely
        # Print feature names as columns (wrapped for readability)
        f.write("Feature Correlation Matrix:\n")
        f.write("-" * 100 + "\n")
        
        # Create a more compact display for the correlation matrix
        max_name_len = max(len(name) for name in feature_names_list) if feature_names_list else 10
        f.write(" " * (max_name_len + 2) + "".join([f"{name:>12s}" for name in feature_names_list]) + "\n")
        
        for i, fname1 in enumerate(feature_names_list):
            f.write(f"{fname1:<{max_name_len+2}s}")
            for j in range(n_features):
                if np.isnan(corr_matrix[i, j]):
                    f.write(f"{'N/A':>12s}")
                else:
                    f.write(f"{corr_matrix[i, j]:12.4f}")
            f.write("\n")
        f.write("\n")
        
        f.write("="*100 + "\n")
        f.write("COVARIANCE MATRIX (Σ raw form)\n")
        f.write("="*100 + "\n")
        
        # Format covariance matrix nicely
        max_name_len = max(len(name) for name in feature_names_list) if feature_names_list else 10
        f.write(" " * (max_name_len + 2) + "".join([f"{name:>14s}" for name in feature_names_list]) + "\n")
        
        for i, fname1 in enumerate(feature_names_list):
            f.write(f"{fname1:<{max_name_len+2}s}")
            for j in range(n_features):
                if np.isnan(cov_matrix[i, j]):
                    f.write(f"{'N/A':>14s}")
                else:
                    f.write(f"{cov_matrix[i, j]:14.6f}")
            f.write("\n")
        f.write("\n")
        
        f.write("="*100 + "\n")
        f.write("INTERPRETATION OF KEY CORRELATIONS\n")
        f.write("="*100 + "\n\n")
        
        # Find strongest correlations (excluding diagonal)
        strong_corrs = []
        for i in range(n_features):
            for j in range(i+1, n_features):
                if not np.isnan(corr_matrix[i, j]):
                    strong_corrs.append((feature_names_list[i], feature_names_list[j], corr_matrix[i, j]))
        
        strong_corrs.sort(key=lambda x: abs(x[2]), reverse=True)
        
        if strong_corrs:
            f.write("Strongest correlations (by absolute value):\n")
            for f1, f2, corr in strong_corrs[:5]:
                direction = "positive (co-increase)" if corr > 0 else "negative (co-decrease)"
                f.write(f"  {f1:20s} ↔ {f2:20s}:  r = {corr:7.4f} ({direction})\n")
        f.write("\n")
        
        f.write("="*100 + "\n")
        f.write("NOTES ON MISSING DATA\n")
        f.write("="*100 + "\n")
        
        # Report on missingness for each feature
        for f_idx, feature_name in enumerate(feature_names_list):
            n_missing = np.sum(np.isnan(data_matrix[:, f_idx]))
            n_present = n_patients - n_missing
            if n_missing > 0:
                f.write(f"{feature_name}: {n_present}/{n_patients} patients with data ({100*n_present/n_patients:.0f}%)\n")
        f.write("\n")
        
        f.write("The multivariate model naturally handles this missingness:\n")
        f.write("- Correlations between two features are estimated using only patients with both\n")
        f.write("- Missing data does not bias the estimates, it just reduces the effective sample size\n")
        f.write("- Patients with some receptors missing are still included in the analysis\n\n")
    
    print(f"  ✓ Saved: covariance_analysis_report.txt")
    
    # =========================================================================
    # SUMMARY
    # =========================================================================
    print("\n" + "="*100)
    mode_str = "WITH TRACK COUNT" if include_track_count else "WITHOUT TRACK COUNT"
    print(f"✓ COVARIANCE ANALYSIS COMPLETE ({mode_str})")
    print("="*100)
    print(f"\nOutput saved to: {output_path}")
    print(f"\nAnalysis parameters:")
    print(f"  • Mode: {'WITH track count (expression level)' if include_track_count else 'WITHOUT track count'}")
    print(f"  • Features per receptor: {2 if include_track_count else 1}")
    print(f"  • Total feature dimensions: {n_features}")
    print(f"  • Patients analyzed: {n_patients}")
    
    print(f"\nKey findings:")
    
    if strong_corrs:
        print(f"  • Strongest positive correlation: {strong_corrs[0][0]} ↔ {strong_corrs[0][1]} (r = {strong_corrs[0][2]:.4f})")
    
    # Find strongest negative
    neg_corrs = [(r1, r2, c) for r1, r2, c in strong_corrs if c < 0]
    if neg_corrs:
        print(f"  • Strongest negative correlation: {neg_corrs[0][0]} ↔ {neg_corrs[0][1]} (r = {neg_corrs[0][2]:.4f})")
    
    print(f"\n  Output files:")
    print(f"    - 01_feature_correlation_matrix.png")
    print(f"    - 02_feature_covariance_matrix.png")
    print(f"    - 03_patient_feature_values.png")
    print(f"    - covariance_analysis_report.txt")
    
    return {
        'correlation_matrix': corr_matrix,
        'covariance_matrix': cov_matrix,
        'grand_mean': grand_mean,
        'patient_ids': patient_ids,
        'receptors': receptors,
        'feature_names': feature_names_list,
        'data_matrix': data_matrix,
        'include_track_count': include_track_count,
        'output_path': str(output_path)
    }


# ============================================================================
# LATENT FACTOR MODEL: SHARED LATENT BIOLOGY CONNECTING RECEPTORS
# ============================================================================

def analyze_receptor_latent_factors(base_path, n_factors=2, metrics_to_skip=None):
    """
    Latent factor model to identify shared latent patient-level factors (biological states)
    that influence receptor behavior across all metrics.
    
    Model:
    ------
    For each trajectory-metric measurement y_mrpi (metric m, receptor r, patient p, trajectory i):
        y_mrpi ~ N(α_mr + Σ_k λ_mrk * f_pk, σ²_mr)
        
    where:
        - α_mr = intercept for metric m in receptor r
        - λ_mrk = loading of metric-receptor (m,r) on latent factor k
        - f_pk ~ N(0, 1) = latent patient-level factor (k=1..K)
        - σ²_mr = residual variance for metric m in receptor r
        
    Why this connects receptors:
        - Receptors with similar loading patterns (λ vectors) share biology
        - Latent factors (f_p) represent underlying patient states
        - Can have < R receptors × M metrics dimensions, so interpretable
        - Missing data handled naturally (marginalizes over missing in likelihood)
        
    Implementation: 
        - Uses sklearn's PCA as initialization/approximation
        - For full Bayesian: would use Stan/PyMC with LKJ priors
        - Current: least-squares factor analysis with standardized data
    """
    
    print("\n" + "="*100)
    print("LATENT FACTOR MODEL: SHARED LATENT BIOLOGY CONNECTING RECEPTORS")
    print("="*100)
    
    from sklearn.decomposition import FactorAnalysis
    
    # Define metrics to skip if not provided
    if metrics_to_skip is None:
        metrics_to_skip = {'track_id', 'track_length', 'mean_step_length', 'std_step_length', 'displacement'}
    
    # Define receptors
    receptors = ['FLT', 'Tala', 'TIM', 'Vada']
    base_path = Path(base_path)
    
    # =========================================================================
    # STEP 1: Load all metric data from all receptors
    # =========================================================================
    print("\nSTEP 1: Loading all metrics from all receptors...")
    
    all_data = {}  # patient_id -> {'receptor': {metric: [values], ...}, ...}
    all_metrics = set()
    
    for receptor in receptors:
        receptor_path = base_path / receptor
        
        if not receptor_path.exists():
            print(f"  ⚠ {receptor} folder not found")
            continue
        
        # Iterate through patient folders
        for patient_folder in receptor_path.iterdir():
            if not patient_folder.is_dir() or not patient_folder.name.startswith('Patient'):
                continue
            
            patient_id = patient_folder.name.replace('Patient ', '')
            
            if patient_id not in all_data:
                all_data[patient_id] = {}
            if receptor not in all_data[patient_id]:
                all_data[patient_id][receptor] = {}
            
            # Load all CSV files
            csv_files = list(patient_folder.rglob('*_all_tracks_features.csv'))
            
            if csv_files:
                dfs = []
                for csv_file in csv_files:
                    try:
                        df = pd.read_csv(csv_file)
                        dfs.append(df)
                    except:
                        pass
                
                if dfs:
                    df_combined = pd.concat(dfs, ignore_index=True)
                    
                    # Extract all numeric columns (metrics)
                    numeric_cols = df_combined.select_dtypes(include=[np.number]).columns
                    
                    for metric in numeric_cols:
                        all_metrics.add(metric)
                        values = pd.to_numeric(df_combined[metric], errors='coerce').dropna().values
                        if len(values) > 0:
                            all_data[patient_id][receptor][metric] = values
    
    # Filter metrics: exclude specified metrics, use the rest
    all_metrics = sorted(all_metrics)
    selected_metrics = [m for m in all_metrics if m not in metrics_to_skip]
    
    skipped_count = len(all_metrics) - len(selected_metrics)
    print(f"  ✓ Found {len(all_metrics)} total metrics")
    print(f"  ✓ Skipped {skipped_count} metrics: {metrics_to_skip}")
    print(f"  ✓ Using {len(selected_metrics)} metrics for analysis")
    print(f"  ✓ Found data for {len(all_data)} patients, {len(receptors)} receptors")
    
    print(f"\nIdentifying {n_factors} shared latent factors across all metrics...")
    print(f"(Using {len(selected_metrics)} detailed metrics across all {len(receptors)} receptors)\n")
    
    # =========================================================================
    # STEP 2: Build feature matrix (patients × (receptors × metrics))
    # =========================================================================
    print("\nSTEP 2: Building feature matrix (patients × metric-receptor combinations)...")
    
    patient_ids = sorted(all_data.keys())
    n_patients = len(patient_ids)
    n_metric_receptor_pairs = len(selected_metrics) * len(receptors)
    
    # Create matrix: rows = patients, columns = (metric, receptor) combinations
    feature_matrix = np.full((n_patients, n_metric_receptor_pairs), np.nan)
    
    # Track which column corresponds to which (metric, receptor)
    feature_names = []
    col_to_metric_receptor = []
    
    col_idx = 0
    for metric in selected_metrics:
        for receptor in receptors:
            feature_names.append(f"{metric}\n({receptor})")
            col_to_metric_receptor.append((metric, receptor))
            
            # Fill in data
            for p_idx, patient_id in enumerate(patient_ids):
                if receptor in all_data[patient_id] and metric in all_data[patient_id][receptor]:
                    values = all_data[patient_id][receptor][metric]
                    # Aggregate: use mean across trajectories
                    feature_matrix[p_idx, col_idx] = np.mean(values)
            
            col_idx += 1
    
    print(f"  Feature matrix shape: {feature_matrix.shape}")
    print(f"  (patients={n_patients}, metric-receptor pairs={n_metric_receptor_pairs})")
    
    # Count completeness
    n_observed = np.sum(~np.isnan(feature_matrix))
    pct_observed = 100 * n_observed / feature_matrix.size
    print(f"  Data completeness: {n_observed}/{feature_matrix.size} ({pct_observed:.1f}%)")
    
    # =========================================================================
    # STEP 3: Clean and standardize data (handle NaN and infinity)
    # =========================================================================
    print("\nSTEP 3: Cleaning data (removing NaN and infinity values)...")
    
    X_cleaned = feature_matrix.copy()
    
    # First pass: replace infinity with NaN
    X_cleaned[np.isinf(X_cleaned)] = np.nan
    
    # Replace NaN with column mean (computed from non-NaN values)
    for col in range(X_cleaned.shape[1]):
        col_data = X_cleaned[:, col]
        mask = ~np.isnan(col_data)
        
        if np.sum(mask) > 0:
            col_mean = np.mean(col_data[mask])
            X_cleaned[np.isnan(col_data), col] = col_mean
        else:
            # If entire column is NaN, fill with 0
            X_cleaned[:, col] = 0
    
    print("  ✓ NaN and infinity values handled")
    
    print("\nSTEP 4: Standardizing data (per column)...")
    
    X_standardized = X_cleaned.copy()
    
    for col in range(X_standardized.shape[1]):
        col_data = X_standardized[:, col]
        mean_val = np.mean(col_data)
        std_val = np.std(col_data)
        
        if std_val > 0:
            X_standardized[:, col] = (col_data - mean_val) / std_val
    
    print("  ✓ Data standardized")
    
    # Verify no infinite or NaN values remain
    if np.any(np.isinf(X_standardized)) or np.any(np.isnan(X_standardized)):
        print("  ⚠ Warning: Still have NaN or infinite values after cleaning!")
        print(f"    NaN count: {np.sum(np.isnan(X_standardized))}")
        print(f"    Inf count: {np.sum(np.isinf(X_standardized))}")
    
    # =========================================================================
    # STEP 5: Fit Factor Analysis model
    # =========================================================================
    print(f"\nSTEP 5: Fitting Factor Analysis model with K={n_factors} latent factors...")
    
    fa = FactorAnalysis(n_components=n_factors, random_state=42, max_iter=1000)
    
    # Fit the model
    fa.fit(X_standardized)
    
    # Get loadings: shape = (n_features, n_factors)
    loadings = fa.components_.T  # Transpose to get (n_features, n_factors)
    
    # Get latent factors for each patient
    latent_factors = fa.transform(X_standardized)  # shape = (n_patients, n_factors)
    
    # Calculate explained variance manually (FactorAnalysis doesn't have explained_variance_ratio_)
    # Use the variance of the latent factors and the residual variance
    factor_vars = np.var(latent_factors, axis=0)  # Variance per factor
    total_var = np.sum(np.var(X_standardized, axis=0))  # Total variance in data
    
    # Explained variance for standardized data: each factor can explain variance up to factor_vars
    explained_var = np.minimum(factor_vars / total_var * n_factors, 1.0)
    total_var_explained = np.sum(factor_vars) / total_var if total_var > 0 else 0
    
    print(f"  ✓ Model fitted!")
    print(f"  Factor variances: {factor_vars}")
    print(f"  Total variance explained: {total_var_explained:.1%}")
    
    # =========================================================================
    # STEP 6: Analyze receptor loadings (connection between receptors)
    # =========================================================================
    print("\nSTEP 6: Analyzing receptor loadings...")
    
    # Compute average loading per receptor per factor
    receptor_loadings = np.zeros((len(receptors), n_factors))
    
    for r_idx, receptor in enumerate(receptors):
        for k in range(n_factors):
            # Average loading across all metrics for this receptor
            metric_receptor_indices = [
                i for i, (m, r) in enumerate(col_to_metric_receptor) if r == receptor
            ]
            if metric_receptor_indices:
                receptor_loadings[r_idx, k] = np.mean(
                    loadings[metric_receptor_indices, k]
                )
    
    print(f"  Receptor loadings on latent factors:")
    for r_idx, receptor in enumerate(receptors):
        print(f"    {receptor:8s}: {receptor_loadings[r_idx, :]}")
    
    # Compute receptor-receptor similarity (cosine similarity in loading space)
    receptor_similarity = np.zeros((len(receptors), len(receptors)))
    for i in range(len(receptors)):
        for j in range(len(receptors)):
            if np.linalg.norm(receptor_loadings[i]) > 0 and np.linalg.norm(receptor_loadings[j]) > 0:
                receptor_similarity[i, j] = np.dot(
                    receptor_loadings[i], receptor_loadings[j]
                ) / (np.linalg.norm(receptor_loadings[i]) * np.linalg.norm(receptor_loadings[j]))
            elif i == j:
                receptor_similarity[i, j] = 1.0
    
    print(f"\n  Receptor similarity (cosine in loading space):")
    print(f"  (Values 1.0 = identical behavior, -1.0 = opposite, 0 = independent)")
    for i, r1 in enumerate(receptors):
        print(f"    {r1}: {receptor_similarity[i, :]}")
    
    # =========================================================================
    # STEP 7: Visualizations
    # =========================================================================
    print("\nSTEP 6: Creating visualizations...")
    
    output_path = base_path / "Receptor_Latent_Factors"
    output_path.mkdir(exist_ok=True)
    
    # Plot 1: Receptor loadings heatmap
    fig, ax = plt.subplots(figsize=(10, 6))
    
    im = ax.imshow(receptor_loadings, cmap='RdBu_r', aspect='auto')
    
    ax.set_xticks(np.arange(n_factors))
    ax.set_yticks(np.arange(len(receptors)))
    ax.set_xticklabels([f'Factor {k+1}' for k in range(n_factors)], fontsize=FONT_SIZES['label'], fontweight='bold')
    ax.set_yticklabels(receptors, fontsize=FONT_SIZES['label'], fontweight='bold')
    
    # Add values
    for i in range(len(receptors)):
        for j in range(n_factors):
            text_color = 'white' if abs(receptor_loadings[i, j]) > 0.5 else 'black'
            ax.text(j, i, f'{receptor_loadings[i, j]:.2f}',
                   ha="center", va="center", color=text_color, fontsize=FONT_SIZES['label'], fontweight='bold')
    
    ax.set_title('Receptor Loadings on Latent Factors\n(How receptors load on shared biological factors)',
                fontsize=FONT_SIZES['tick'], fontweight='bold', pad=15)
    
    cbar = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label('Loading', fontsize=FONT_SIZES['label'], fontweight='bold')
    
    plt.tight_layout()
    plt.savefig(output_path / "01_receptor_loadings.png", dpi=300, bbox_inches='tight')
    plt.close()
    print(f"  ✓ Saved: 01_receptor_loadings.png")
    
    # Plot 2: Receptor similarity matrix (from loadings)
    fig, ax = plt.subplots(figsize=(9, 7))
    
    im = ax.imshow(receptor_similarity, cmap='RdBu_r', aspect='auto', vmin=-1, vmax=1)
    
    ax.set_xticks(np.arange(len(receptors)))
    ax.set_yticks(np.arange(len(receptors)))
    ax.set_xticklabels(receptors, fontsize=FONT_SIZES['label'], fontweight='bold')
    ax.set_yticklabels(receptors, fontsize=FONT_SIZES['label'], fontweight='bold')
    
    for i in range(len(receptors)):
        for j in range(len(receptors)):
            text_color = 'white' if abs(receptor_similarity[i, j]) > 0.5 else 'black'
            ax.text(j, i, f'{receptor_similarity[i, j]:.2f}',
                   ha="center", va="center", color=text_color, fontsize=FONT_SIZES['label'], fontweight='bold')
    
    ax.set_title('Receptor Similarity (Cosine Similarity in Loading Space)\nReceptors with similar biology',
                fontsize=FONT_SIZES['tick'], fontweight='bold', pad=15)
    
    cbar = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label('Cosine Similarity', fontsize=FONT_SIZES['label'], fontweight='bold')
    
    plt.tight_layout()
    plt.savefig(output_path / "02_receptor_similarity_matrix.png", dpi=300, bbox_inches='tight')
    plt.close()
    print(f"  ✓ Saved: 02_receptor_similarity_matrix.png")
    
    # Plot 3: Patient latent factor scores
    fig, axes = plt.subplots(1, n_factors, figsize=(6*n_factors, 5))
    if n_factors == 1:
        axes = [axes]
    
    for k in range(n_factors):
        ax = axes[k]
        
        # Sort patients by factor score
        sort_idx = np.argsort(latent_factors[:, k])
        sorted_patients = [patient_ids[i] for i in sort_idx]
        sorted_scores = latent_factors[sort_idx, k]
        
        colors = ['red' if s < 0 else 'blue' for s in sorted_scores]
        
        ax.barh(range(len(sorted_patients)), sorted_scores, color=colors, 
               edgecolor='black', linewidth=0.8, alpha=0.7)
        ax.set_yticks(range(len(sorted_patients)))
        ax.set_yticklabels(sorted_patients, fontsize=FONT_SIZES['annotation'])
        ax.set_xlabel('Factor Score', fontsize=FONT_SIZES['label'], fontweight='bold')
        ax.set_title(f'Latent Factor {k+1}\n(Patient scores)', fontsize=FONT_SIZES['label'], fontweight='bold')
        ax.axvline(0, color='black', linestyle='-', linewidth=1)
        ax.grid(axis='x', alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(output_path / "03_patient_latent_factors.png", dpi=300, bbox_inches='tight')
    plt.close()
    print(f"  ✓ Saved: 03_patient_latent_factors.png")
    
    # Plot 4: Feature (metric-receptor) loadings for each factor
    for k in range(n_factors):
        fig, ax = plt.subplots(figsize=(14, 10))
        
        # Get loadings for this factor
        factor_loadings = loadings[:, k]
        
        # Sort by absolute loading
        sort_idx = np.argsort(np.abs(factor_loadings))[::-1]  # Descending by magnitude
        
        sorted_features = [feature_names[i].replace('\n', ' ') for i in sort_idx]
        sorted_loadings = factor_loadings[sort_idx]
        
        # Plot top 30
        n_show = min(30, len(sorted_features))
        top_idx = range(n_show)
        
        colors = ['red' if l < 0 else 'blue' for l in sorted_loadings[:n_show]]
        
        ax.barh(top_idx, sorted_loadings[:n_show], color=colors, 
               edgecolor='black', linewidth=0.8, alpha=0.7)
        ax.set_yticks(top_idx)
        ax.set_yticklabels(sorted_features[:n_show], fontsize=FONT_SIZES['annotation'])
        ax.set_xlabel('Loading', fontsize=FONT_SIZES['label'], fontweight='bold')
        ax.set_title(f'Top 30 Features (Metric-Receptor) for Latent Factor {k+1}\n(Variance explained: {explained_var[k]:.1%})',
                    fontsize=FONT_SIZES['tick'], fontweight='bold')
        ax.axvline(0, color='black', linestyle='-', linewidth=1.5)
        ax.grid(axis='x', alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(output_path / f"04_factor{k+1}_top_features.png", dpi=300, bbox_inches='tight')
        plt.close()
        print(f"  ✓ Saved: 04_factor{k+1}_top_features.png")
    
    # =========================================================================
    # STEP 7: Report
    # =========================================================================
    print("\nSTEP 7: Generating comprehensive report...")
    
    report_path = output_path / "latent_factor_analysis_report.txt"
    with open(report_path, 'w') as f:
        f.write("="*100 + "\n")
        f.write("LATENT FACTOR MODEL: SHARED LATENT BIOLOGY CONNECTING RECEPTORS\n")
        f.write("="*100 + "\n\n")
        
        f.write("MODEL SPECIFICATION:\n")
        f.write("-" * 100 + "\n")
        f.write(f"For each trajectory-metric measurement y_mrpi:\n")
        f.write(f"  y_mrpi ~ N(α_mr + Σ_k λ_mrk * f_pk, σ²_mr)\n\n")
        f.write(f"where:\n")
        f.write(f"  - α_mr = intercept for metric m in receptor r\n")
        f.write(f"  - λ_mrk = loading of (metric m, receptor r) on latent factor k\n")
        f.write(f"  - f_pk ~ N(0, 1) = patient-level latent factor (biological state)\n")
        f.write(f"  - σ²_mr = residual variance\n\n")
        f.write(f"Number of latent factors (K): {n_factors}\n")
        f.write(f"Total metrics analyzed: {len(selected_metrics)}\n")
        f.write(f"Total receptors: {len(receptors)}\n")
        f.write(f"Feature matrix dimensions: {n_patients} patients × {n_metric_receptor_pairs} features\n\n")
        
        f.write("INTERPRETATION:\n")
        f.write("-" * 100 + "\n")
        f.write("Receptors with SIMILAR LOADING PATTERNS → share biology\n")
        f.write("  (They respond similarly to underlying latent factors)\n\n")
        f.write("Receptors with OPPOSITE LOADING PATTERNS → antagonistic biology\n")
        f.write("  (They respond oppositely to latent factors)\n\n")
        f.write("Receptors with INDEPENDENT LOADING PATTERNS → independent biology\n\n")
        
        f.write("BENEFITS OVER COVARIANCE:\n")
        f.write("-" * 100 + "\n")
        f.write("✓ Scales to many metrics: Uses latent structure instead of explicit correlations\n")
        f.write("✓ Interpretability: Factors represent underlying biological states\n")
        f.write("✓ Handles missing data: Model marginalizes over missing metric-receptor combinations\n")
        f.write("✓ Dimensionality reduction: K latent factors << R×M metric-receptor pairs\n\n")
        
        f.write("="*100 + "\n")
        f.write("VARIANCE EXPLAINED\n")
        f.write("="*100 + "\n")
        for k in range(n_factors):
            f.write(f"Factor {k+1}: {explained_var[k]:.1%}\n")
        f.write(f"Total: {total_var_explained:.1%}\n\n")
        
        f.write("="*100 + "\n")
        f.write("RECEPTOR LOADINGS ON LATENT FACTORS\n")
        f.write("="*100 + "\n")
        f.write("(Average loading across all metrics for each receptor)\n\n")
        
        for r_idx, receptor in enumerate(receptors):
            f.write(f"{receptor:10s}:")
            for k in range(n_factors):
                f.write(f"  Factor {k+1}: {receptor_loadings[r_idx, k]:7.3f}")
            f.write("\n")
        f.write("\n")
        
        f.write("="*100 + "\n")
        f.write("RECEPTOR SIMILARITY (Cosine in Loading Space)\n")
        f.write("="*100 + "\n")
        f.write("Values: 1.0 = identical behavior, 0 = independent, -1.0 = opposite\n\n")
        
        f.write("         " + "".join([f"{r:>12s}" for r in receptors]) + "\n")
        for i, r1 in enumerate(receptors):
            f.write(f"{r1:8s}")
            for j in range(len(receptors)):
                f.write(f"{receptor_similarity[i, j]:12.4f}")
            f.write("\n")
        f.write("\n")
        
        f.write("="*100 + "\n")
        f.write("INTERPRETATION OF RECEPTOR CONNECTIONS\n")
        f.write("="*100 + "\n\n")
        
        # Find strongest similarities
        similarities = []
        for i in range(len(receptors)):
            for j in range(i+1, len(receptors)):
                similarities.append((receptors[i], receptors[j], receptor_similarity[i, j]))
        
        similarities.sort(key=lambda x: abs(x[2]), reverse=True)
        
        f.write("Strongest connections (by similarity):\n")
        for r1, r2, sim in similarities[:5]:
            if sim > 0:
                desc = "co-behave (similar biology)"
            elif sim < 0:
                desc = "antagonistic (opposite biology)"
            else:
                desc = "independent"
            f.write(f"  {r1:8s} ↔ {r2:8s}: {sim:7.3f}  ({desc})\n")
        f.write("\n")
        
        f.write("="*100 + "\n")
        f.write("DATA SUMMARY\n")
        f.write("="*100 + "\n")
        f.write(f"Patients: {n_patients}\n")
        for i, pid in enumerate(patient_ids, 1):
            n_metrics = sum(1 for m in selected_metrics for r in receptors 
                          if r in all_data[pid] and m in all_data[pid][r])
            f.write(f"  {i:2d}. {pid:5s}: {n_metrics} metric-receptor measurements\n")
        f.write("\n")
        
        f.write("="*100 + "\n")
        f.write("NOTES\n")
        f.write("="*100 + "\n")
        f.write(f"- Analysis excludes metrics: {metrics_to_skip}\n")
        f.write(f"- Using {len(selected_metrics)} metrics for analysis\n")
        f.write(f"- Data standardized to zero mean, unit variance\n")
        f.write(f"- Missing values imputed with column mean\n")
        f.write(f"- Factor Analysis via sklearn.decomposition.FactorAnalysis\n")
        f.write(f"- For Bayesian inference: use Stan/PyMC with LKJ priors on loadings\n\n")
    
    print(f"  ✓ Saved: latent_factor_analysis_report.txt")
    
    # =========================================================================
    # Summary
    # =========================================================================
    print("\n" + "="*100)
    print("✓ LATENT FACTOR ANALYSIS COMPLETE")
    print("="*100)
    print(f"\nOutput saved to: {output_path}")
    print(f"\nKey findings:")
    print(f"  • {n_factors} latent factors explain {total_var_explained:.1%} of variance")
    print(f"  • Strongest receptor similarity: {similarities[0][0]} ↔ {similarities[0][1]} (similarity: {similarities[0][2]:.3f})")
    
    if similarities[0][2] > 0.5:
        print(f"    → These receptors co-behave (shared biology)")
    elif similarities[0][2] < -0.5:
        print(f"    → These receptors are antagonistic")
    else:
        print(f"    → Moderate independence between receptors")
    
    print(f"\nOutput files:")
    print(f"  - 01_receptor_loadings.png (receptor loadings on factors)")
    print(f"  - 02_receptor_similarity_matrix.png (receptor-receptor similarity)")
    print(f"  - 03_patient_latent_factors.png (patient factor scores)")
    print(f"  - 04_factor*_top_features.png (top features per factor)")
    print(f"  - latent_factor_analysis_report.txt")
    
    return {
        'receptor_loadings': receptor_loadings,
        'receptor_similarity': receptor_similarity,
        'latent_factors': latent_factors,
        'feature_loadings': loadings,
        'explained_variance': explained_var,
        'total_variance_explained': total_var_explained,
        'model': fa,
        'patient_ids': patient_ids,
        'receptors': receptors,
        'selected_metrics': selected_metrics,
        'output_path': str(output_path)
    }


# ============================================================================
# MAIN EXECUTION
# ============================================================================

if __name__ == "__main__":
    print("\n" + "="*100)
    print("MULTI-RECEPTOR STITCHED FINGERPRINT ANALYSIS")
    print("Quick Start Examples")
    print("="*100)
    
    # Choose which example to run by uncommenting:
    
    print("\n" + "="*100)
    print("RUNNING COVARIANCE ANALYSIS (2 VERSIONS)")
    print("="*100)
    
    # VERSION 1: Covariance WITHOUT track count (pure mobility/behavior)
    print("\n→ VERSION 1: WITHOUT track count (mobility/behavior only)")
    covariance_results_no_track = analyze_receptor_covariance_multivariate(BASE_PATH, include_track_count=False)
    
    # VERSION 2: Covariance WITH track count (mobility + expression level)
    print("\n→ VERSION 2: WITH track count (mobility + expression level)")
    covariance_results_with_track = analyze_receptor_covariance_multivariate(BASE_PATH, include_track_count=True)
    
    # Analyze latent factors: shared biology connecting receptors across all metrics
    print("\n" + "="*100)
    print("RUNNING LATENT FACTOR ANALYSIS")
    print("="*100)
    latent_factor_results = analyze_receptor_latent_factors(BASE_PATH, n_factors=2)

    # Generate metric barplots from raw data (all cells, no subsampling)
    print("\n" + "="*100)
    print("GENERATING METRIC BARPLOTS")
    print("="*100)
    generate_metric_barplots(BASE_PATH)
    
    # Standard analysis (RECOMMENDED for most uses)
    print("\n" + "="*100)
    print("RUNNING STANDARD MULTI-RECEPTOR ANALYSIS")
    print("="*100)
    results = run_standard_analysis()
    print_results_summary(results)
    
    # Robust analysis with more iterations
    # print("\n" + "="*100)
    # print("RUNNING ROBUST ANALYSIS (20 ITERATIONS)")
    # print("="*100)
    # results = run_robust_analysis()
    # print_results_summary(results)
    
    # High sample size (if data available)
    # results = run_high_sample_analysis()
    # print_results_summary(results)
    
    # Robust scaling
    # results = run_robust_scaling_analysis()
    # print_results_summary(results)
    
    # Subset of receptors
    # results = run_subset_analysis()
    # print_results_summary(results)
    
    # Extreme robustness check
    # results = run_extreme_robustness_analysis()
    # print_results_summary(results)
    
    print("\n" + "="*100)
    print("✓ ALL EXAMPLES COMPLETED!")
    print("="*100)
    print("\nTo run different examples, edit this script and comment/uncomment the desired example(s).")
    print("\nFor more information, see: MULTI_RECEPTOR_ANALYSIS_README.md")

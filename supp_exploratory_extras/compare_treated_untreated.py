"""
Comparison of Treated vs Untreated Patients

Analyzes how untreated patients (1A-9A) relate to treated patients (3B, 4B).
Compares distributions at both track-level and ROI-level (cell/ROI level statistics).
Provides detailed similarity statistics using statistical tests and distributions.

IMPORTANT METHODOLOGY NOTES:
- Statistics (Wasserstein distance, KS tests) are computed on ORIGINAL UNSCALED data
  to measure real biological differences and maintain statistical validity.
- Heatmap visualizations use Z-SCORE SCALED data to ensure different features 
  (with different ranges) are displayed fairly and don't dominate the color scale.
- Multidimensional Wasserstein distance (N-D) measures the distance between entire 
  joint distributions across all features, providing a holistic similarity metric 
  that accounts for correlations between features.
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats as scipy_stats
from sklearn.preprocessing import StandardScaler
import warnings
import traceback
import re
import gc

warnings.filterwarnings('ignore')

from utils import (
    FP_NAMES, TREATED_PATIENTS, UNTREATED_PATIENTS, TREATMENT_PAIRS, RECEPTORS,
    EXCLUDE_FEATURES_FROM_PLOTS,
    load_patient_data, load_fingerprint_data, create_roi_level_dataframe,
    get_feature_columns_from_df,
    plot_distribution_comparison, plot_correlation_heatmap, setup_plot_style,
    compare_distributions, calculate_wasserstein_matrix,
    calculate_comprehensive_statistics
)
from utils.color_config import (
    PATIENT_COLORS, get_patient_color, get_patient_colormap, 
    get_patient_colors_as_list
)

setup_plot_style('paper')

# ============================================================================
# GLOBAL CACHE VARIABLES
# ============================================================================

_DATA_CACHE = {}  # Cache for ROI-level data
_TRACK_DATA_CACHE = {}  # Cache for track-level data (memory intensive, optional)

# ============================================================================
# DATA LOADING AND PREPROCESSING
# ============================================================================

def load_all_flt_data(analysis_folder, include_track_level=True, use_cache=False):
    """
    Load FLT receptor data from all patients (treated and untreated).
    Loads raw track-level data and calculates ROI-level statistics.
    
    MEMORY OPTIMIZATION: By default, track-level data is NOT cached in memory.
    Set use_cache=True only if you need to reuse the same data multiple times.
    
    Parameters:
    -----------
    analysis_folder : str or Path
        Path to the comparative_analysis/cell_lines_split/FLT folder
    include_track_level : bool
        If True, also returns track-level raw data for distribution analysis
    use_cache : bool
        If True, cache track-level data in memory. Default False for memory efficiency.
        
    Returns:
    --------
    tuple : (patient_data_roi_level, track_level_data)
        - patient_data_roi_level: dict with patient -> list of ROI statistics
        - track_level_data: dict with patient -> all raw track data (or None if not cached)
    """
    global _DATA_CACHE, _TRACK_DATA_CACHE
    
    cache_key = str(Path(analysis_folder).resolve())
    
    # Check for ROI-level data (always cached, lightweight)
    if cache_key in _DATA_CACHE:
        print("="*80)
        print("LOADING FLT RECEPTOR DATA (FROM CACHE)")
        print("="*80)
        patient_data = _DATA_CACHE[cache_key]
        print(f"Loaded {len(patient_data)} patients from cache:")
        for patient_id, roi_list in patient_data.items():
            print(f"  {patient_id}: {len(roi_list)} ROIs")
        
        track_data = _TRACK_DATA_CACHE.get(cache_key) if use_cache else None
        return patient_data, track_data
    
    print("="*80)
    print("LOADING FLT RECEPTOR DATA (ALL PATIENTS)")
    print("="*80)
    print(f"Treated patients: {TREATED_PATIENTS}")
    print(f"Untreated patients: {UNTREATED_PATIENTS}\n")
    
    analysis_path = Path(analysis_folder)
    if not analysis_path.exists():
        raise FileNotFoundError(f"Analysis folder not found: {analysis_folder}")
    
    # Search for all all_tracks_features.csv files
    csv_files = list(analysis_path.glob("**/*all_tracks_features*.csv"))
    
    if not csv_files:
        raise FileNotFoundError(f"No all_tracks_features*.csv files found in {analysis_folder}")
    
    print(f"Found {len(csv_files)} CSV files\n")
    
    patient_data_roi = {}
    track_level_data = {} if include_track_level and use_cache else None
    
    for csv_file in csv_files:
        try:
            import re
            relative_path = csv_file.relative_to(analysis_path)
            path_parts = list(relative_path.parts)
            
            # Extract patient ID from path
            patient_id = None
            
            for part in path_parts:
                patient_match = re.search(r'patient\s*(\d+[ab])', part, re.IGNORECASE)
                if patient_match:
                    patient_id = patient_match.group(1).upper()
                    break
                
                standalone_match = re.search(r'^(\d+[ab])$', part, re.IGNORECASE)
                if standalone_match:
                    patient_id = standalone_match.group(1).upper()
                    break
                
                embedded_match = re.search(r'(\d+[ab])', part, re.IGNORECASE)
                if embedded_match:
                    patient_id = embedded_match.group(1).upper()
                    break
            
            if not patient_id:
                print(f"  ⚠ Could not extract patient ID from: {relative_path}")
                continue
            
            # Determine treatment status
            if patient_id in TREATED_PATIENTS:
                treatment_status = "TREATED"
            elif patient_id in UNTREATED_PATIENTS:
                treatment_status = "UNTREATED"
            else:
                print(f"  ⚠ Unknown patient: {patient_id}, skipping")
                continue
            
            # Extract ROI name
            roi_name = csv_file.stem.replace('_all_tracks_features', '').replace('all_tracks_features', '')
            if not roi_name:
                roi_name = f"ROI_{csv_file.stem}"
            
            print(f"  ✓ Loading {patient_id} ({treatment_status}) / {roi_name}...")
            
            # Load the raw track data
            roi_data = pd.read_csv(csv_file)
            
            if len(roi_data) == 0:
                print(f"    ⚠ Empty file, skipping")
                continue
            
            print(f"    Loaded: {len(roi_data)} tracks, {roi_data.shape[1]} columns")
            
            # Extract feature columns
            feature_cols = [col for col in FP_NAMES if col in roi_data.columns]
            
            if not feature_cols:
                print(f"    ⚠ No FP_NAMES columns found")
                continue
            
            print(f"    ✓ Found {len(feature_cols)} feature columns")
            
            # ================================================================
            # TRACK-LEVEL DATA: Store raw track data (only if caching enabled)
            # ================================================================
            if include_track_level and use_cache:
                if patient_id not in track_level_data:
                    track_level_data[patient_id] = []
                
                # Store only feature columns, use optimal dtypes to save memory
                track_data_subset = roi_data[feature_cols].copy()
                # Convert to lower precision float32 to save memory (~50% reduction)
                for col in track_data_subset.columns:
                    if track_data_subset[col].dtype == 'float64':
                        track_data_subset[col] = track_data_subset[col].astype('float32')
                    elif track_data_subset[col].dtype == 'int64':
                        track_data_subset[col] = track_data_subset[col].astype('int32')
                
                track_data_subset['patient_id'] = patient_id
                track_data_subset['roi_name'] = roi_name
                track_data_subset['treatment'] = treatment_status
                
                track_level_data[patient_id].append(track_data_subset)
            
            # ================================================================
            # ROI-LEVEL DATA: Calculate statistics per ROI (always stored)
            # ================================================================
            roi_stats = {
                'patient_id': patient_id,
                'roi_name': roi_name,
                'full_roi_name': f"{patient_id}_{roi_name}",
                'treatment': treatment_status,
                'n_tracks': len(roi_data)
            }
            
            # Calculate mean, median, std for each feature
            for col in feature_cols:
                if roi_data[col].dtype in ['float64', 'int64', 'float32', 'int32']:
                    clean_values = roi_data[col].dropna()
                    clean_values = clean_values[np.isfinite(clean_values)]
                    
                    if len(clean_values) > 0:
                        roi_stats[f'{col}_mean'] = float(clean_values.mean())
                        roi_stats[f'{col}_median'] = float(clean_values.median())
                        roi_stats[f'{col}_std'] = float(clean_values.std()) if len(clean_values) > 1 else 0.0
                    else:
                        roi_stats[f'{col}_mean'] = 0.0
                        roi_stats[f'{col}_median'] = 0.0
                        roi_stats[f'{col}_std'] = 0.0
            
            # Store ROI statistics
            if patient_id not in patient_data_roi:
                patient_data_roi[patient_id] = []
            patient_data_roi[patient_id].append(roi_stats)
            
            # Explicitly delete roi_data to free memory immediately
            del roi_data
            
        except Exception as e:
            print(f"  ✗ Error processing {csv_file}: {e}")
            import traceback
            traceback.print_exc()
            continue
    
    if not patient_data_roi:
        raise ValueError("No patient data could be loaded")
    
    print(f"\n" + "="*80)
    print("DATA LOADING COMPLETED")
    print("="*80)
    print(f"Loaded {len(patient_data_roi)} patients:")
    for patient_id, roi_list in patient_data_roi.items():
        treatment = "TREATED" if patient_id in TREATED_PATIENTS else "UNTREATED"
        print(f"  {patient_id} ({treatment}): {len(roi_list)} ROIs")
    
    # Combine track-level data per patient (only if caching enabled)
    if include_track_level and use_cache:
        for patient_id in track_level_data:
            track_level_data[patient_id] = pd.concat(track_level_data[patient_id], ignore_index=True)
            print(f"  {patient_id}: {len(track_level_data[patient_id])} total tracks (cached)")
    
    # Cache only ROI-level data (lightweight)
    _DATA_CACHE[cache_key] = patient_data_roi
    
    # Cache track-level data only if enabled
    if use_cache and track_level_data is not None:
        _TRACK_DATA_CACHE[cache_key] = track_level_data
        print(f"\n✓ Data cached in memory for future use")
    else:
        print(f"\n✓ ROI-level data cached. Track-level data NOT cached to save memory.")
        print(f"  Tip: Set use_cache=True if you need to reuse the same data multiple times.")
    
    return patient_data_roi, track_level_data




# NOTE: create_roi_level_dataframe is now imported from utils.data_loader
# It creates a combined DataFrame from all ROI-level data


def get_feature_columns(df):
    """
    Extract valid feature columns from DataFrame.
    
    Parameters:
    -----------
    df : pd.DataFrame
        DataFrame to extract features from
        
    Returns:
    --------
    list : List of valid feature column names
    """
    feature_cols = []
    
    # Add FP_NAMES columns with suffixes
    for fp_name in FP_NAMES:
        for suffix in ['_mean', '_median', '_std']:
            col_name = f"{fp_name}{suffix}"
            if col_name in df.columns:
                # Only include if numeric
                if df[col_name].dtype in ['float64', 'float32', 'int64', 'int32']:
                    feature_cols.append(col_name)
    
    return feature_cols


def filter_features_for_plotting(feature_list):
    """
    Filter out features that should be excluded from plotting.
    
    Parameters:
    -----------
    feature_list : list
        List of feature names
        
    Returns:
    --------
    list : Filtered feature list
    """
    filtered = []
    for feature in feature_list:
        # Check if any excluded feature is in the feature name
        skip = False
        for excluded in EXCLUDE_FEATURES_FROM_PLOTS:
            if excluded in feature:
                skip = True
                break
        if not skip:
            filtered.append(feature)
    
    excluded_count = len(feature_list) - len(filtered)
    if excluded_count > 0:
        print(f"  Excluded {excluded_count} features from plotting: {[f for f in feature_list if any(e in f for e in EXCLUDE_FEATURES_FROM_PLOTS)]}")
    
    return filtered


def scale_heatmap_data(heatmap_data, method='zscore'):
    """
    Scale heatmap data to make different features comparable.
    This is ONLY for visualization - statistics use unscaled data.
    
    Parameters:
    -----------
    heatmap_data : np.ndarray or list of lists
        Raw heatmap data (patients x features)
    method : str
        'zscore' (default) or 'minmax'
        
    Returns:
    --------
    np.ndarray : Scaled heatmap data
    """
    # Handle ragged arrays by converting to float first
    try:
        data = np.array(heatmap_data, dtype=float)
    except (ValueError, TypeError):
        # If conversion fails, try with object dtype and convert to float
        data = np.array(heatmap_data, dtype=object)
        data = data.astype(float)
    
    # Handle empty or 1D data
    if data.size == 0:
        return data
    if data.ndim == 1:
        data = data.reshape(-1, 1)
    if data.shape[0] == 0 or data.shape[1] == 0:
        return data
    
    # Replace NaN with column median before scaling
    for col in range(data.shape[1]):
        col_data = data[:, col]
        if np.any(np.isnan(col_data)):
            median_val = np.nanmedian(col_data)
            data[np.isnan(col_data), col] = median_val
    
    if method == 'zscore':
        # Z-score normalization: (x - mean) / std
        mean = np.mean(data, axis=0)
        std = np.std(data, axis=0)
        std[std == 0] = 1  # Avoid division by zero
        scaled = (data - mean) / std
    else:  # minmax
        # Min-max scaling: (x - min) / (max - min)
        min_val = np.min(data, axis=0)
        max_val = np.max(data, axis=0)
        range_val = max_val - min_val
        range_val[range_val == 0] = 1  # Avoid division by zero
        scaled = (data - min_val) / range_val
    
    return scaled


# ============================================================================
# DISTRIBUTION COMPARISON ANALYSIS
# ============================================================================

def compare_track_level_distributions(track_level_data):
    """
    Compare track-level distributions between treated and untreated patients.
    
    Parameters:
    -----------
    track_level_data : dict or None
        Dictionary of track-level data per patient. If None, track-level data was not cached.
        
    Returns:
    --------
    pd.DataFrame : Comparison statistics. Empty DataFrame if track_level_data is None.
    """
    print("\n" + "="*80)
    print("TRACK-LEVEL DISTRIBUTION COMPARISON")
    print("="*80)
    
    # Handle case where track data is not cached
    if track_level_data is None:
        print("⚠ Track-level data not cached (use_cache=False). Skipping track-level analysis.")
        print("  Use load_all_flt_data(analysis_folder, use_cache=True) to enable track-level analysis.")
        return pd.DataFrame()
    
    # Combine treated and untreated data
    treated_tracks = []
    untreated_tracks = []
    
    for patient_id, track_df in track_level_data.items():
        if patient_id in TREATED_PATIENTS:
            treated_tracks.append(track_df)
        elif patient_id in UNTREATED_PATIENTS:
            untreated_tracks.append(track_df)
    
    df_treated = pd.concat(treated_tracks, ignore_index=True) if treated_tracks else pd.DataFrame()
    df_untreated = pd.concat(untreated_tracks, ignore_index=True) if untreated_tracks else pd.DataFrame()
    
    print(f"Treated tracks: {len(df_treated)} tracks from {len(TREATED_PATIENTS)} patients")
    print(f"Untreated tracks: {len(df_untreated)} tracks from {len(UNTREATED_PATIENTS)} patients")
    
    # Get feature columns
    feature_cols = [col for col in FP_NAMES if col in df_treated.columns]
    print(f"Comparing {len(feature_cols)} features")
    
    # Statistical tests comparing distributions
    comparison_results = []
    
    for idx, feature in enumerate(feature_cols):
        if idx % 5 == 0:
            print(f"  Processing feature {idx+1}/{len(feature_cols)}: {feature}...")
        
        treated_vals = df_treated[feature].dropna()
        treated_vals = treated_vals[np.isfinite(treated_vals)]
        
        untreated_vals = df_untreated[feature].dropna()
        untreated_vals = untreated_vals[np.isfinite(untreated_vals)]
        
        if len(treated_vals) == 0 or len(untreated_vals) == 0:
            continue
        
        # Calculate basic statistics
        treated_mean = treated_vals.mean()
        treated_std = treated_vals.std()
        untreated_mean = untreated_vals.mean()
        untreated_std = untreated_vals.std()
        
        # Perform statistical tests
        # 1. Mann-Whitney U test (non-parametric)
        statistic_mw, pvalue_mw = scipy_stats.mannwhitneyu(treated_vals, untreated_vals)
        
        # 2. Kolmogorov-Smirnov test (distribution similarity)
        statistic_ks, pvalue_ks = scipy_stats.ks_2samp(treated_vals, untreated_vals)
        
        # 3. Wasserstein distance (optimal transport distance between distributions)
        wasserstein_dist = scipy_stats.wasserstein_distance(treated_vals, untreated_vals)
        
        # 4. Effect size (Cohen's d)
        pooled_std = np.sqrt((treated_std**2 + untreated_std**2) / 2)
        cohens_d = (treated_mean - untreated_mean) / (pooled_std + 1e-10)
        
        result = {
            'Feature': feature,
            'Treated_Mean': treated_mean,
            'Treated_Std': treated_std,
            'Untreated_Mean': untreated_mean,
            'Untreated_Std': untreated_std,
            'Mean_Difference': treated_mean - untreated_mean,
            'Mean_Percent_Diff': ((treated_mean - untreated_mean) / (abs(untreated_mean) + 1e-10)) * 100,
            'Mann_Whitney_U_pvalue': pvalue_mw,
            'KS_Test_pvalue': pvalue_ks,
            'Wasserstein_Distance': wasserstein_dist,
            'Cohens_d': cohens_d,
            'Treated_N': len(treated_vals),
            'Untreated_N': len(untreated_vals)
        }
        comparison_results.append(result)
    
    df_comparison = pd.DataFrame(comparison_results)
    
    # Sort by Wasserstein distance (most different first)
    df_comparison = df_comparison.sort_values('Wasserstein_Distance', ascending=False)
    
    print("\n" + "-"*80)
    print("DISTRIBUTION STATISTICS (Track-Level)")
    print("-"*80)
    print(df_comparison[['Feature', 'Treated_Mean', 'Untreated_Mean', 'Mean_Percent_Diff', 
                         'Wasserstein_Distance', 'Cohens_d', 'KS_Test_pvalue']].to_string(index=False))
    
    return df_comparison


def compare_roi_level_distributions(df_roi):
    """
    Compare ROI-level distributions (mean, median, std statistics) 
    between treated and untreated patients.
    
    Parameters:
    -----------
    df_roi : pd.DataFrame
        ROI-level dataframe with patient and treatment info
        
    Returns:
    --------
    dict : Dictionary with comparison statistics
    """
    print("\n" + "="*80)
    print("ROI-LEVEL DISTRIBUTION COMPARISON")
    print("="*80)
    print("(Comparing mean, median, and std statistics per ROI)")
    
    df_treated = df_roi[df_roi['treatment'] == 'TREATED']
    df_untreated = df_roi[df_roi['treatment'] == 'UNTREATED']
    
    print(f"Treated ROIs: {len(df_treated)} ROIs")
    print(f"Untreated ROIs: {len(df_untreated)} ROIs")
    
    # Get feature columns with suffixes
    feature_cols = get_feature_columns(df_roi)
    
    if len(feature_cols) == 0:
        print("  ⚠ No numeric feature columns found!")
        return pd.DataFrame()
    
    # Statistical tests comparing ROI-level statistics
    comparison_results = []
    
    for feature_col in feature_cols:
        treated_vals = df_treated[feature_col].dropna()
        treated_vals = treated_vals[np.isfinite(treated_vals)]
        
        untreated_vals = df_untreated[feature_col].dropna()
        untreated_vals = untreated_vals[np.isfinite(untreated_vals)]
        
        if len(treated_vals) == 0 or len(untreated_vals) == 0:
            continue
        
        # Calculate statistics
        treated_mean = treated_vals.mean()
        treated_std = treated_vals.std()
        untreated_mean = untreated_vals.mean()
        untreated_std = untreated_vals.std()
        
        # Statistical tests
        statistic_mw, pvalue_mw = scipy_stats.mannwhitneyu(treated_vals, untreated_vals)
        statistic_ks, pvalue_ks = scipy_stats.ks_2samp(treated_vals, untreated_vals)
        wasserstein_dist = scipy_stats.wasserstein_distance(treated_vals, untreated_vals)
        
        pooled_std = np.sqrt((treated_std**2 + untreated_std**2) / 2)
        cohens_d = (treated_mean - untreated_mean) / (pooled_std + 1e-10)
        
        result = {
            'Feature': feature_col,
            'Treated_Mean': treated_mean,
            'Treated_Std': treated_std,
            'Untreated_Mean': untreated_mean,
            'Untreated_Std': untreated_std,
            'Mean_Difference': treated_mean - untreated_mean,
            'Mean_Percent_Diff': ((treated_mean - untreated_mean) / (abs(untreated_mean) + 1e-10)) * 100,
            'Mann_Whitney_U_pvalue': pvalue_mw,
            'KS_Test_pvalue': pvalue_ks,
            'Wasserstein_Distance': wasserstein_dist,
            'Cohens_d': cohens_d,
            'Treated_N': len(treated_vals),
            'Untreated_N': len(untreated_vals)
        }
        comparison_results.append(result)
    
    df_comparison = pd.DataFrame(comparison_results)
    df_comparison = df_comparison.sort_values('Wasserstein_Distance', ascending=False)
    
    print("\n" + "-"*80)
    print("DISTRIBUTION STATISTICS (ROI-Level)")
    print("-"*80)
    print(df_comparison[['Feature', 'Treated_Mean', 'Untreated_Mean', 'Mean_Percent_Diff', 
                         'Wasserstein_Distance', 'Cohens_d', 'KS_Test_pvalue']].to_string(index=False))
    
    return df_comparison


def calculate_per_patient_similarity_to_treated(track_level_data, df_roi):
    """
    Calculate how similar each patient is to the treated patient distribution.
    Uses both track-level and ROI-level comparisons.
    
    Parameters:
    -----------
    track_level_data : dict or None
        Track-level data per patient. If None, only ROI-level comparisons are performed.
    df_roi : pd.DataFrame
        ROI-level dataframe
        
    Returns:
    --------
    dict : Dictionary with similarity metrics per patient
    """
    print("\n" + "="*80)
    print("PER-PATIENT SIMILARITY ANALYSIS")
    print("="*80)
    print("Calculating how similar each patient is to the treated distribution")
    
    # Combine treated data
    treated_tracks = None
    df_treated_tracks = pd.DataFrame()
    
    if track_level_data is not None:
        treated_tracks = []
        for patient_id in TREATED_PATIENTS:
            if patient_id in track_level_data:
                treated_tracks.append(track_level_data[patient_id])
        df_treated_tracks = pd.concat(treated_tracks, ignore_index=True) if treated_tracks else pd.DataFrame()
    
    treated_roi = df_roi[df_roi['treatment'] == 'TREATED']
    
    feature_cols_track = [col for col in FP_NAMES if col in df_treated_tracks.columns] if len(df_treated_tracks) > 0 else []
    feature_cols_roi = get_feature_columns(df_roi)
    
    similarity_results = []
    
    for patient_id in UNTREATED_PATIENTS:
        print(f"\n  Analyzing {patient_id}...")
        
        # ================================================================
        # TRACK-LEVEL SIMILARITY
        # ================================================================
        if track_level_data is not None and patient_id in track_level_data:
            patient_tracks = track_level_data[patient_id]
            
            track_similarities = []
            for feature in feature_cols_track:
                treated_vals = df_treated_tracks[feature].dropna()
                treated_vals = treated_vals[np.isfinite(treated_vals)]
                
                patient_vals = patient_tracks[feature].dropna()
                patient_vals = patient_vals[np.isfinite(patient_vals)]
                
                if len(treated_vals) > 0 and len(patient_vals) > 0:
                    # Wasserstein distance (0 = identical, higher = more different)
                    wasserstein = scipy_stats.wasserstein_distance(treated_vals, patient_vals)
                    
                    # KS test p-value (higher = more similar)
                    ks_stat, ks_pval = scipy_stats.ks_2samp(treated_vals, patient_vals)
                    
                    # Effect size
                    pooled_std = np.sqrt((treated_vals.std()**2 + patient_vals.std()**2) / 2)
                    cohens_d = (treated_vals.mean() - patient_vals.mean()) / (pooled_std + 1e-10)
                    
                    track_similarities.append({
                        'feature': feature,
                        'wasserstein': wasserstein,
                        'ks_pval': ks_pval,
                        'cohens_d': cohens_d
                    })
            
            # Aggregate track-level metrics
            track_df = pd.DataFrame(track_similarities)
            track_mean_wasserstein = track_df['wasserstein'].mean() if len(track_df) > 0 else np.nan
            track_mean_ks_pval = track_df['ks_pval'].mean() if len(track_df) > 0 else np.nan
            track_mean_cohens_d = track_df['cohens_d'].abs().mean() if len(track_df) > 0 else np.nan
        else:
            track_mean_wasserstein = np.nan
            track_mean_ks_pval = np.nan
            track_mean_cohens_d = np.nan
        
        # ================================================================
        # ROI-LEVEL SIMILARITY
        # ================================================================
        patient_roi = df_roi[df_roi['patient_id'] == patient_id]
        
        roi_similarities = []
        for feature_col in feature_cols_roi:
            treated_vals = treated_roi[feature_col].dropna()
            treated_vals = treated_vals[np.isfinite(treated_vals)]
            
            patient_vals = patient_roi[feature_col].dropna()
            patient_vals = patient_vals[np.isfinite(patient_vals)]
            
            if len(treated_vals) > 0 and len(patient_vals) > 0:
                wasserstein = scipy_stats.wasserstein_distance(treated_vals, patient_vals)
                ks_stat, ks_pval = scipy_stats.ks_2samp(treated_vals, patient_vals)
                
                pooled_std = np.sqrt((treated_vals.std()**2 + patient_vals.std()**2) / 2)
                cohens_d = (treated_vals.mean() - patient_vals.mean()) / (pooled_std + 1e-10)
                
                roi_similarities.append({
                    'feature': feature_col,
                    'wasserstein': wasserstein,
                    'ks_pval': ks_pval,
                    'cohens_d': cohens_d
                })
        
        # Aggregate ROI-level metrics
        roi_df = pd.DataFrame(roi_similarities)
        roi_mean_wasserstein = roi_df['wasserstein'].mean() if len(roi_df) > 0 else np.nan
        roi_mean_ks_pval = roi_df['ks_pval'].mean() if len(roi_df) > 0 else np.nan
        roi_mean_cohens_d = roi_df['cohens_d'].abs().mean() if len(roi_df) > 0 else np.nan
        
        # Calculate composite similarity score (0-1, where 1 = identical)
        # Based on KS p-value and normalized Wasserstein distance
        track_similarity_score = track_mean_ks_pval if not np.isnan(track_mean_ks_pval) else 0
        roi_similarity_score = roi_mean_ks_pval if not np.isnan(roi_mean_ks_pval) else 0
        
        result = {
            'patient_id': patient_id,
            'track_level_mean_wasserstein': track_mean_wasserstein,
            'track_level_mean_ks_pval': track_mean_ks_pval,
            'track_level_mean_cohens_d_abs': track_mean_cohens_d,
            'track_level_similarity_score': track_similarity_score,
            'roi_level_mean_wasserstein': roi_mean_wasserstein,
            'roi_level_mean_ks_pval': roi_mean_ks_pval,
            'roi_level_mean_cohens_d_abs': roi_mean_cohens_d,
            'roi_level_similarity_score': roi_similarity_score,
            'n_tracks': len(track_level_data[patient_id]) if track_level_data is not None and patient_id in track_level_data else 0,
            'n_rois': len(patient_roi)
        }
        similarity_results.append(result)
        
        # Only print track info if it's available
        if not np.isnan(track_mean_wasserstein):
            print(f"    ✓ Track-level similarity: {track_similarity_score:.4f} (Wasserstein: {track_mean_wasserstein:.4f})")
        print(f"    ✓ ROI-level similarity: {roi_similarity_score:.4f} (Wasserstein: {roi_mean_wasserstein:.4f})")
    
    df_similarity = pd.DataFrame(similarity_results)
    
    # Sort by combined similarity (average of track and ROI level)
    df_similarity['combined_similarity'] = (
        df_similarity['track_level_similarity_score'] + 
        df_similarity['roi_level_similarity_score']
    ) / 2
    df_similarity = df_similarity.sort_values('combined_similarity', ascending=False)
    
    print("\n" + "-"*80)
    print("SIMILARITY SCORES SUMMARY")
    print("-"*80)
    print(df_similarity[['patient_id', 'track_level_similarity_score', 'roi_level_similarity_score', 
                        'combined_similarity', 'n_tracks', 'n_rois']].to_string(index=False))
    
    return df_similarity


# ============================================================================
# COMPREHENSIVE STATISTICAL ANALYSIS
# ============================================================================

# NOTE: calculate_comprehensive_statistics is now imported from utils.statistics
# It provides comprehensive statistical comparisons between two distributions


# ============================================================================
# PER-PATIENT COMPARISONS
# ============================================================================

def compare_patient_to_treated(track_level_data, df_roi, patient_id, treated_patient_id, 
                               comparison_type='track'):
    """
    Compare a single patient to a single treated patient.
    
    Parameters:
    -----------
    track_level_data : dict
        Track-level data per patient
    df_roi : pd.DataFrame
        ROI-level dataframe
    patient_id : str
        Patient to analyze
    treated_patient_id : str
        Treated patient to compare to
    comparison_type : str
        'track' or 'roi'
        
    Returns:
    --------
    pd.DataFrame : Comparison results
    """
    comparison_results = []
    
    if comparison_type == 'track':
        if patient_id not in track_level_data or treated_patient_id not in track_level_data:
            return pd.DataFrame()
        
        patient_data = track_level_data[patient_id]
        treated_data = track_level_data[treated_patient_id]
        
        feature_cols = [col for col in FP_NAMES if col in patient_data.columns]
        
        for feat_idx, feature in enumerate(feature_cols):
            if feat_idx % 10 == 0:
                print(f"      Feature {feat_idx+1}/{len(feature_cols)}: {feature}")
            
            patient_vals = patient_data[feature].dropna()
            patient_vals = patient_vals[np.isfinite(patient_vals)]
            
            treated_vals = treated_data[feature].dropna()
            treated_vals = treated_vals[np.isfinite(treated_vals)]
            
            if len(patient_vals) > 0 and len(treated_vals) > 0:
                # Get comprehensive statistics
                stats = calculate_comprehensive_statistics(treated_vals, patient_vals, 
                                                          treated_patient_id, patient_id)
                if stats:
                    result = {
                        'Feature': feature,
                        'n_treated': stats['n1'],
                        'n_untreated': stats['n2'],
                        'treated_mean': stats['mean1'],
                        'untreated_mean': stats['mean2'],
                        'mean_diff': stats['mean_diff'],
                        'mean_pct_diff': stats['mean_pct_diff'],
                        'cohens_d': stats['cohens_d'],
                        'hedges_g': stats['hedges_g'],
                        'cliffs_delta': stats['cliffs_delta'],
                        'wasserstein_distance': stats['wasserstein_distance'],
                        'ks_pvalue': stats['ks_pvalue'],
                        'mann_whitney_pvalue': stats['mann_whitney_pvalue'],
                        'welch_t_pvalue': stats['welch_t_pvalue'],
                        'effect_size': stats['effect_size_interpretation'],
                        'overlap_coefficient': stats['overlap_coefficient']
                    }
                    comparison_results.append(result)
    
    else:  # roi
        patient_roi = df_roi[df_roi['patient_id'] == patient_id]
        treated_roi = df_roi[df_roi['patient_id'] == treated_patient_id]
        
        feature_cols = get_feature_columns(df_roi)
        
        for feature_col in feature_cols:
            patient_vals = patient_roi[feature_col].dropna()
            patient_vals = patient_vals[np.isfinite(patient_vals)]
            
            treated_vals = treated_roi[feature_col].dropna()
            treated_vals = treated_vals[np.isfinite(treated_vals)]
            
            if len(patient_vals) > 0 and len(treated_vals) > 0:
                # Get comprehensive statistics
                stats = calculate_comprehensive_statistics(treated_vals, patient_vals, 
                                                          treated_patient_id, patient_id)
                if stats:
                    result = {
                        'Feature': feature_col,
                        'n_treated': stats['n1'],
                        'n_untreated': stats['n2'],
                        'treated_mean': stats['mean1'],
                        'untreated_mean': stats['mean2'],
                        'mean_diff': stats['mean_diff'],
                        'mean_pct_diff': stats['mean_pct_diff'],
                        'cohens_d': stats['cohens_d'],
                        'hedges_g': stats['hedges_g'],
                        'cliffs_delta': stats['cliffs_delta'],
                        'wasserstein_distance': stats['wasserstein_distance'],
                        'ks_pvalue': stats['ks_pvalue'],
                        'mann_whitney_pvalue': stats['mann_whitney_pvalue'],
                        'welch_t_pvalue': stats['welch_t_pvalue'],
                        'effect_size': stats['effect_size_interpretation'],
                        'overlap_coefficient': stats['overlap_coefficient']
                    }
                    comparison_results.append(result)
    
    return pd.DataFrame(comparison_results)


def compare_treated_to_each_other(track_level_data, df_roi, comparison_type='track'):
    """
    Compare treated patients to each other.
    
    Parameters:
    -----------
    track_level_data : dict
        Track-level data per patient
    df_roi : pd.DataFrame
        ROI-level dataframe
    comparison_type : str
        'track' or 'roi'
        
    Returns:
    --------
    pd.DataFrame : Comparison results
    """
    if len(TREATED_PATIENTS) < 2:
        print("  Not enough treated patients for comparison")
        return pd.DataFrame()
    
    print(f"\nComparing treated patients to each other ({comparison_type.upper()}-LEVEL)...")
    result_df = compare_patient_to_treated(track_level_data, df_roi, 
                                          TREATED_PATIENTS[1], TREATED_PATIENTS[0],
                                          comparison_type)
    print(f"  Found {len(result_df)} features with data")
    return result_df


def compare_all_patients_to_reference(track_level_data, df_roi, reference_patient_id, 
                                      comparison_type='roi'):
    """
    Compare all patients to a reference patient.
    
    Parameters:
    -----------
    track_level_data : dict or None
        Track-level data per patient
    df_roi : pd.DataFrame
        ROI-level dataframe
    reference_patient_id : str
        Patient ID to use as reference (e.g., '6A')
    comparison_type : str
        'track' or 'roi'
        
    Returns:
    --------
    pd.DataFrame : Comparison results with all patients vs reference
    """
    all_patients = TREATED_PATIENTS + UNTREATED_PATIENTS
    comparison_results = []
    
    reference_available = False
    if comparison_type == 'track':
        reference_available = track_level_data is not None and reference_patient_id in track_level_data
    else:
        reference_available = reference_patient_id in df_roi['patient_id'].values
    
    if not reference_available:
        print(f"  ⚠ Reference patient {reference_patient_id} not found in data")
        return pd.DataFrame()
    
    print(f"  Comparing all patients to {reference_patient_id} ({comparison_type.upper()}-LEVEL)...")
    
    for patient_idx, patient_id in enumerate(all_patients):
        if patient_id == reference_patient_id:
            continue  # Skip comparing patient to itself
        
        if patient_idx % 2 == 0:
            print(f"    Processing patient {patient_idx+1}/{len(all_patients)}: {patient_id}...")
        
        result_df = compare_patient_to_treated(track_level_data, df_roi, 
                                               patient_id, reference_patient_id,
                                               comparison_type)
        
        if len(result_df) > 0:
            # Add patient info and aggregate statistics
            patient_treatment = "TREATED" if patient_id in TREATED_PATIENTS else "UNTREATED"
            
            summary = {
                'patient_id': patient_id,
                'treatment': patient_treatment,
                'reference_patient': reference_patient_id,
                'n_features': len(result_df),
                'mean_wasserstein': result_df['wasserstein_distance'].mean(),
                'median_wasserstein': result_df['wasserstein_distance'].median(),
                'mean_cohens_d': result_df['cohens_d'].abs().mean(),
                'mean_ks_pvalue': result_df['ks_pvalue'].mean(),
                'significant_features_pct': (result_df['ks_pvalue'] < 0.05).sum() / len(result_df) * 100,
                'mean_effect_size': result_df['effect_size'].value_counts().index[0] if len(result_df) > 0 else 'unknown'
            }
            comparison_results.append(summary)
    
    df_all_vs_ref = pd.DataFrame(comparison_results)
    df_all_vs_ref = df_all_vs_ref.sort_values('mean_wasserstein')
    
    return df_all_vs_ref


def build_multireceptor_similarity_fingerprint(analysis_folder, reference_patient_id='6A'):
    """
    Build a comprehensive fingerprint comparing all patients to a reference patient
    across all available receptors.
    
    Parameters:
    -----------
    analysis_folder : str or Path
        Path to the comparative_analysis folder (parent of FLT, Tala, etc.)
    reference_patient_id : str
        Reference patient to compare all others to (default: '6A')
        
    Returns:
    --------
    tuple : (all_receptor_results dict, df_fingerprint)
        - all_receptor_results: Dictionary with results for each receptor
        - df_fingerprint: DataFrame with similarity fingerprint data
    """
    analysis_folder = Path(analysis_folder)
    # Navigate to cell_lines_split folder
    if analysis_folder.name == 'FLT':
        analysis_folder = analysis_folder.parent
    if analysis_folder.name != 'cell_lines_split':
        analysis_folder = analysis_folder / 'cell_lines_split'
    
    print("\n" + "="*80)
    print(f"BUILDING MULTI-RECEPTOR SIMILARITY FINGERPRINT")
    print(f"Reference patient: {reference_patient_id}")
    print("="*80)
    
    all_receptor_results = {}
    fingerprint_data = []
    
    for receptor in RECEPTORS:
        print(f"\nProcessing {receptor}...")
        
        receptor_path = analysis_folder / receptor
        
        if not receptor_path.exists():
            print(f"  ⚠ Receptor folder not found: {receptor_path}, skipping")
            all_receptor_results[receptor] = None
            continue
        
        try:
            # Load data for this receptor
            patient_data_roi, track_level_data = load_all_flt_data(
                receptor_path,
                include_track_level=False,  # Memory efficient
                use_cache=False
            )
            
            df_roi = create_roi_level_dataframe(patient_data_roi)
            
            # Compare all patients to reference
            roi_comparison = compare_all_patients_to_reference(
                track_level_data, 
                df_roi, 
                reference_patient_id,
                comparison_type='roi'
            )
            
            all_receptor_results[receptor] = {
                'comparison': roi_comparison,
                'df_roi': df_roi
            }
            
            print(f"  ✓ Loaded {len(df_roi)} ROIs for {receptor}")
            
            # Add to fingerprint data
            for _, row in roi_comparison.iterrows():
                fingerprint_data.append({
                    'receptor': receptor,
                    'patient_id': row['patient_id'],
                    'treatment': row['treatment'],
                    'reference_patient': reference_patient_id,
                    'mean_wasserstein': row['mean_wasserstein'],
                    'mean_cohens_d': row['mean_cohens_d'],
                    'similarity_score': 1.0 / (1.0 + row['mean_wasserstein'])  # Convert distance to similarity
                })
        
        except Exception as e:
            print(f"  ✗ Error processing {receptor}: {e}")
            all_receptor_results[receptor] = None
            continue
    
    df_fingerprint = pd.DataFrame(fingerprint_data)
    
    return all_receptor_results, df_fingerprint


def create_fingerprint_heatmap(df_fingerprint, output_folder, reference_patient_id='6A'):
    """
    Create a heatmap showing the similarity fingerprint across all receptors and patients.
    
    Parameters:
    -----------
    df_fingerprint : pd.DataFrame
        Fingerprint data with receptor, patient, and similarity metrics
    output_folder : Path
        Output directory
    reference_patient_id : str
        Name of reference patient
    """
    print(f"\nCreating multi-receptor similarity fingerprint heatmap...")
    
    # Check if fingerprint data is empty
    if df_fingerprint is None or len(df_fingerprint) == 0:
        print("  ⚠ No fingerprint data available. Skipping heatmap creation.")
        return None
    
    # Pivot data to create heatmap
    heatmap_data = df_fingerprint.pivot_table(
        values='similarity_score',
        index='patient_id',
        columns='receptor',
        aggfunc='mean'
    )
    
    # Sort by average similarity across all receptors
    heatmap_data['avg_similarity'] = heatmap_data.mean(axis=1)
    heatmap_data = heatmap_data.sort_values('avg_similarity', ascending=False)
    heatmap_data = heatmap_data.drop('avg_similarity', axis=1)
    
    # Create figure
    fig, ax = plt.subplots(figsize=(10, 12))
    
    # Create heatmap
    sns.heatmap(heatmap_data, 
                cmap='RdYlGn',  # Red = different, Green = similar
                center=0.5,
                ax=ax,
                cbar_kws={'label': 'Similarity Score (0=Different, 1=Identical)'},
                vmin=0, vmax=1,
                annot=True,
                fmt='.3f',
                linewidths=0.5)
    
    ax.set_title(f'Multi-Receptor Similarity Fingerprint\nAll Patients vs {reference_patient_id}\n(Green=Similar, Red=Different)', 
                fontsize=FONT_SIZES['subtitle'], fontweight='bold')
    ax.set_xlabel('Receptor', fontsize=FONT_SIZES['label'], fontweight='bold')
    ax.set_ylabel('Patient', fontsize=FONT_SIZES['label'], fontweight='bold')
    
    plt.tight_layout()
    plt.savefig(output_folder / "08_multireceptor_similarity_fingerprint.png", dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"  ✓ Saved: 08_multireceptor_similarity_fingerprint.png")
    
    return heatmap_data


def create_receptor_comparison_plots(df_fingerprint, output_folder, reference_patient_id='6A'):
    """
    Create comparison plots for each receptor.
    
    Parameters:
    -----------
    df_fingerprint : pd.DataFrame
        Fingerprint data
    output_folder : Path
        Output directory
    reference_patient_id : str
        Name of reference patient
    """
    print(f"\nCreating per-receptor comparison plots...")
    
    # Check if fingerprint data is empty
    if df_fingerprint is None or len(df_fingerprint) == 0:
        print("  ⚠ No fingerprint data available. Skipping receptor plots.")
        return
    
    receptors = df_fingerprint['receptor'].unique()
    
    for receptor in receptors:
        receptor_data = df_fingerprint[df_fingerprint['receptor'] == receptor].copy()
        receptor_data = receptor_data.sort_values('similarity_score', ascending=False)
        
        fig, ax = plt.subplots(figsize=(12, 8))
        
        # Color code by treatment
        colors = ['green' if treatment == 'TREATED' else 'blue' 
                 for treatment in receptor_data['treatment']]
        
        bars = ax.barh(receptor_data['patient_id'], 
                       receptor_data['similarity_score'],
                       color=colors, alpha=0.7)
        
        ax.set_xlabel('Similarity Score (0=Different, 1=Identical)', fontsize=FONT_SIZES['label'], fontweight='bold')
        ax.set_title(f'{receptor}: Patient Similarity to {reference_patient_id}\n(Green=Treated, Blue=Untreated)', 
                    fontsize=FONT_SIZES['subtitle'], fontweight='bold')
        ax.set_xlim([0, 1])
        ax.grid(True, alpha=0.3, axis='x')
        
        # Add value labels
        for i, (patient, score) in enumerate(zip(receptor_data['patient_id'], 
                                                  receptor_data['similarity_score'])):
            ax.text(score + 0.02, i, f'{score:.3f}', va='center', fontsize=FONT_SIZES['tick'], fontweight='bold')
        
        # Add legend
        from matplotlib.patches import Patch
        legend_elements = [Patch(facecolor='green', alpha=0.7, label='Treated'),
                          Patch(facecolor='blue', alpha=0.7, label='Untreated')]
        ax.legend(handles=legend_elements, fontsize=FONT_SIZES['label'], loc='lower right')
        
        plt.tight_layout()
        plt.savefig(output_folder / f"09_{receptor}_similarity_to_{reference_patient_id}.png", 
                   dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"  ✓ Saved: 09_{receptor}_similarity_to_{reference_patient_id}.png")


def save_fingerprint_results(df_fingerprint, all_receptor_results, output_folder, reference_patient_id='6A'):
    """
    Save fingerprint results to CSV files.
    
    Parameters:
    -----------
    df_fingerprint : pd.DataFrame
        Fingerprint data
    all_receptor_results : dict
        Results from all receptors
    output_folder : Path
        Output directory
    reference_patient_id : str
        Name of reference patient
    """
    print(f"\nSaving fingerprint results...")
    
    # Save main fingerprint if available
    if df_fingerprint is not None and len(df_fingerprint) > 0:
        df_fingerprint.to_csv(output_folder / f"multireceptor_fingerprint_vs_{reference_patient_id}.csv", index=False)
        print(f"  ✓ Saved: multireceptor_fingerprint_vs_{reference_patient_id}.csv")
    else:
        print(f"  ⚠ No fingerprint data to save")
    
    # Save per-receptor detailed comparisons
    for receptor, results in all_receptor_results.items():
        if results is not None and 'comparison' in results:
            results['comparison'].to_csv(
                output_folder / f"{receptor}_all_patients_vs_{reference_patient_id}.csv",
                index=False
            )
            print(f"  ✓ Saved: {receptor}_all_patients_vs_{reference_patient_id}.csv")


# ============================================================================
# TREATMENT RESPONSE VISUALIZATION
# ============================================================================

def create_treatment_response_spatial_plots(track_level_data, treatment_pairs=None, output_folder=None):
    """
    Create before/after spatial plots showing how metrics change due to treatment.
    
    For each treatment pair (e.g., 3A->3B, 4A->4B), creates a subfolder with plots
    showing all ROIs colored by metric value, with before and after side-by-side.
    
    Parameters:
    -----------
    track_level_data : dict
        Dictionary with patient_id -> track_data
    treatment_pairs : dict, optional
        Dictionary mapping pre-treatment patient to post-treatment patient
        Default: {'3A': '3B', '4A': '4B'}
    output_folder : Path, optional
        Output folder for results. Creates 'treatment_response' subfolder.
    """
    if treatment_pairs is None:
        treatment_pairs = TREATMENT_PAIRS  # {'3A': '3B', '4A': '4B'}
    
    if output_folder is None:
        output_folder = Path('.')
    
    output_folder = Path(output_folder)
    treatment_response_folder = output_folder / 'treatment_response'
    treatment_response_folder.mkdir(parents=True, exist_ok=True)
    
    print("\n" + "="*80)
    print("CREATING TREATMENT RESPONSE SPATIAL PLOTS")
    print("="*80)
    
    for pre_patient, post_patient in treatment_pairs.items():
        print(f"\nProcessing treatment pair: {pre_patient} → {post_patient}")
        
        # Check if data exists
        if pre_patient not in track_level_data or post_patient not in track_level_data:
            print(f"  ⚠ Skipping: Missing data for {pre_patient} or {post_patient}")
            continue
        
        pre_data = track_level_data[pre_patient]
        post_data = track_level_data[post_patient]
        
        # Get common feature columns
        feature_cols = [col for col in FP_NAMES if col in pre_data.columns and col in post_data.columns]
        
        if len(feature_cols) == 0:
            print(f"  ⚠ No common features found")
            continue
        
        # Create subfolder for this treatment pair
        pair_folder = treatment_response_folder / f"{pre_patient}_to_{post_patient}"
        pair_folder.mkdir(parents=True, exist_ok=True)
        
        print(f"  Processing {len(feature_cols)} features...")
        
        # Create plots for each feature
        for feature_idx, feature in enumerate(feature_cols):
            if (feature_idx + 1) % 10 == 0:
                print(f"    {feature_idx + 1}/{len(feature_cols)}...", end=" ", flush=True)
            
            try:
                # Get data for this feature
                pre_vals = pre_data[feature].dropna()
                pre_vals = pre_vals[np.isfinite(pre_vals)]
                
                post_vals = post_data[feature].dropna()
                post_vals = post_vals[np.isfinite(post_vals)]
                
                if len(pre_vals) < 3 or len(post_vals) < 3:
                    continue
                
                # Get positions (assume x, y columns exist)
                pre_x = pre_data['x'].dropna()
                pre_y = pre_data['y'].dropna()
                post_x = post_data['x'].dropna()
                post_y = post_data['y'].dropna()
                
                # Filter to match feature data length
                pre_x = pre_x.iloc[:len(pre_vals)]
                pre_y = pre_y.iloc[:len(pre_vals)]
                post_x = post_x.iloc[:len(post_vals)]
                post_y = post_y.iloc[:len(post_vals)]
                
                # Create figure with before/after side by side
                fig, axes = plt.subplots(1, 2, figsize=(14, 6))
                
                # Determine color scale (use combined min/max for fair comparison)
                vmin = min(pre_vals.min(), post_vals.min())
                vmax = max(pre_vals.max(), post_vals.max())
                
                # Pre-treatment plot
                ax = axes[0]
                scatter1 = ax.scatter(pre_x, pre_y, c=pre_vals, cmap='viridis', 
                                     s=50, alpha=0.6, edgecolors='black', linewidth=0.5,
                                     vmin=vmin, vmax=vmax)
                ax.set_xlabel('X (µm)', fontweight='bold')
                ax.set_ylabel('Y (µm)', fontweight='bold')
                ax.set_title(f'Before Treatment: {pre_patient}\n{feature}', fontweight='bold', fontsize=FONT_SIZES['label'])
                ax.set_aspect('equal')
                ax.grid(True, alpha=0.3)
                
                # Post-treatment plot
                ax = axes[1]
                scatter2 = ax.scatter(post_x, post_y, c=post_vals, cmap='viridis', 
                                     s=50, alpha=0.6, edgecolors='black', linewidth=0.5,
                                     vmin=vmin, vmax=vmax)
                ax.set_xlabel('X (µm)', fontweight='bold')
                ax.set_ylabel('Y (µm)', fontweight='bold')
                ax.set_title(f'After Treatment: {post_patient}\n{feature}', fontweight='bold', fontsize=FONT_SIZES['label'])
                ax.set_aspect('equal')
                ax.grid(True, alpha=0.3)
                
                # Single colorbar for both plots
                cbar = fig.colorbar(scatter2, ax=axes, orientation='horizontal', pad=0.1, aspect=40)
                cbar.set_label(f'{feature} Value', fontweight='bold')
                
                # Calculate statistics
                mean_pre = pre_vals.mean()
                mean_post = post_vals.mean()
                pct_change = ((mean_post - mean_pre) / (abs(mean_pre) + 1e-10)) * 100
                
                # Add statistics text
                stats_text = f"Mean: {mean_pre:.3f} → {mean_post:.3f}\nChange: {pct_change:+.1f}%"
                fig.text(0.5, 0.02, stats_text, ha='center', fontsize=FONT_SIZES['label'], 
                        bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))
                
                plt.suptitle(f'{pre_patient} → {post_patient}: Treatment Response', 
                            fontsize=FONT_SIZES['subtitle'], fontweight='bold', y=0.98)
                plt.tight_layout(rect=[0, 0.05, 1, 0.96])
                
                # Save figure with sanitized filename
                safe_feature_name = feature.replace('/', '_').replace('\\', '_')
                plt.savefig(pair_folder / f"{safe_feature_name}.png", dpi=100, bbox_inches='tight')
                plt.close()
                
            except Exception as e:
                pass
        
        print("✓")
        
        # Create summary statistics file
        summary_stats = []
        for feature in feature_cols:
            try:
                pre_vals = pre_data[feature].dropna()
                pre_vals = pre_vals[np.isfinite(pre_vals)]
                post_vals = post_data[feature].dropna()
                post_vals = post_vals[np.isfinite(post_vals)]
                
                if len(pre_vals) < 2 or len(post_vals) < 2:
                    continue
                
                mean_pre = pre_vals.mean()
                mean_post = post_vals.mean()
                std_pre = pre_vals.std()
                std_post = post_vals.std()
                
                # Statistical test
                t_stat, p_val = scipy_stats.ttest_ind(pre_vals, post_vals)
                
                pct_change = ((mean_post - mean_pre) / (abs(mean_pre) + 1e-10)) * 100
                
                summary_stats.append({
                    'Feature': feature,
                    'Pre_Mean': mean_pre,
                    'Pre_Std': std_pre,
                    'Post_Mean': mean_post,
                    'Post_Std': std_post,
                    'Mean_Change_Percent': pct_change,
                    'T_Test_pvalue': p_val,
                    'Significant': 'Yes' if p_val < 0.05 else 'No'
                })
            except:
                continue
        
        if summary_stats:
            df_summary = pd.DataFrame(summary_stats)
            df_summary = df_summary.sort_values('Mean_Change_Percent', ascending=False)
            df_summary.to_csv(pair_folder / 'treatment_response_statistics.csv', index=False)
            
            print(f"  ✓ Saved {len(summary_stats)} feature plots to {pair_folder.name}/")
    
    print(f"\n✓ Treatment response visualizations saved to: {treatment_response_folder}")


# ============================================================================
# VISUALIZATION
# ============================================================================

def create_comparison_visualizations(track_level_data, df_roi, df_track_comparison, 
                                    df_roi_comparison, df_similarity, output_folder):
    """
    Create comprehensive visualizations of the comparisons.
    
    Parameters:
    -----------
    track_level_data : dict or None
        Track-level data per patient. If None, track-level visualizations are skipped.
    df_roi : pd.DataFrame
        ROI-level dataframe
    df_track_comparison : pd.DataFrame
        Track-level comparison results (may be empty if track_level_data was None)
    df_roi_comparison : pd.DataFrame
        ROI-level comparison results
    df_similarity : pd.DataFrame
        Per-patient similarity scores
    output_folder : Path
        Output directory
    """
    print("\n" + "="*80)
    print("CREATING VISUALIZATIONS")
    print("="*80)
    
    output_folder.mkdir(parents=True, exist_ok=True)
    
    # ========================================================================
    # 1. VIOLIN PLOTS: Track-level distributions for top differing features
    # ========================================================================
    if track_level_data is not None and len(df_track_comparison) > 0:
        print("  Creating track-level distribution plots...")
        
        top_features = df_track_comparison.head(6)['Feature'].tolist()
        top_features = filter_features_for_plotting(top_features)
        
        fig, axes = plt.subplots(2, 3, figsize=(18, 10))
        axes = axes.flatten()
        
        treated_tracks = []
        untreated_tracks = []
        for patient_id, track_df in track_level_data.items():
            if patient_id in TREATED_PATIENTS:
                treated_tracks.append(track_df)
            elif patient_id in UNTREATED_PATIENTS:
                untreated_tracks.append(track_df)
        
        df_treated_all = pd.concat(treated_tracks, ignore_index=True) if treated_tracks else pd.DataFrame()
        df_untreated_all = pd.concat(untreated_tracks, ignore_index=True) if untreated_tracks else pd.DataFrame()
        
        for idx, feature in enumerate(top_features):
            ax = axes[idx]
            
            treated_vals = df_treated_all[feature].dropna()
            treated_vals = treated_vals[np.isfinite(treated_vals)]
            
            untreated_vals = df_untreated_all[feature].dropna()
            untreated_vals = untreated_vals[np.isfinite(untreated_vals)]
            
            if len(treated_vals) > 0 and len(untreated_vals) > 0:
                parts = ax.violinplot([treated_vals.values, untreated_vals.values], 
                                      positions=[1, 2], showmeans=True)
                ax.set_xticks([1, 2])
                ax.set_xticklabels(['Treated', 'Untreated'])
                ax.set_ylabel('Value', fontsize=FONT_SIZES['label'])
            ax.set_title(f'{feature}', fontsize=FONT_SIZES['label'], fontweight='bold')
            ax.grid(True, alpha=0.3)
    
        plt.suptitle('Track-Level Distribution Comparison (Top 6 Differing Features)', 
                     fontsize=FONT_SIZES['subtitle'], fontweight='bold')
        plt.tight_layout()
        plt.savefig(output_folder / "01_track_level_violin_plots.png", dpi=300, bbox_inches='tight')
        plt.close()
        print("    ✓ Saved: 01_track_level_violin_plots.png")
        
        # ========================================================================
        # 2. HEATMAP: Wasserstein distances for track-level features
        # ========================================================================
        print("  Creating heatmap of Wasserstein distances...")
        
        fig, ax = plt.subplots(figsize=(14, 6))
        
        heatmap_data_track = []
        features_display = df_track_comparison.head(30)['Feature'].tolist()
        features_display = filter_features_for_plotting(features_display)
        
        for patient_id in UNTREATED_PATIENTS:
            patient_wasserstein = []
            if patient_id in track_level_data:
                for feature in features_display:
                    treated_vals = df_treated_all[feature].dropna()
                    treated_vals = treated_vals[np.isfinite(treated_vals)]
                    
                    patient_vals = track_level_data[patient_id][feature].dropna()
                    patient_vals = patient_vals[np.isfinite(patient_vals)]
                    
                    if len(treated_vals) > 0 and len(patient_vals) > 0:
                        wasserstein = scipy_stats.wasserstein_distance(treated_vals, patient_vals)
                        patient_wasserstein.append(wasserstein)
                    else:
                        patient_wasserstein.append(np.nan)
            else:
                # Patient not in track data - fill with NaN for all features
                patient_wasserstein = [np.nan] * len(features_display)
            
            heatmap_data_track.append(patient_wasserstein)
        
        # Skip if no data was collected
        if len(heatmap_data_track) == 0:
            print("    ⚠ No track-level data collected - skipping heatmap")
        else:
            heatmap_df_track = pd.DataFrame(heatmap_data_track, 
                                           index=UNTREATED_PATIENTS, 
                                           columns=features_display)
            
            # Scale heatmap data for visualization (z-score normalization)
            heatmap_data_scaled = scale_heatmap_data(heatmap_data_track, method='zscore')
            heatmap_df_track_scaled = pd.DataFrame(heatmap_data_scaled, 
                                                  index=UNTREATED_PATIENTS, 
                                                  columns=features_display)
            
            sns.heatmap(heatmap_df_track_scaled, cmap='RdYlGn_r', center=0, ax=ax, 
                        cbar_kws={'label': 'Scaled Wasserstein Distance (z-score)'})
            ax.set_title('Track-Level: Wasserstein Distance from Treated Patients (Scaled)\n(Green=Similar to treated, Red=Different from treated)', 
                        fontsize=FONT_SIZES['subtitle'], fontweight='bold')
            ax.set_xlabel('Feature', fontsize=FONT_SIZES['label'])
            ax.set_ylabel('Untreated Patient', fontsize=FONT_SIZES['label'])
            plt.xticks(rotation=45, ha='right', fontsize=FONT_SIZES['annotation'])
            plt.tight_layout()
            plt.savefig(output_folder / "02_track_level_wasserstein_heatmap.png", dpi=300, bbox_inches='tight')
            plt.close()
            print("    ✓ Saved: 02_track_level_wasserstein_heatmap.png")
        print("    ✓ Saved: 02_track_level_wasserstein_heatmap.png (scaled with z-score)")
    else:
        print("  ⚠ Skipping track-level visualizations (track-level data not cached)")
    
    # ========================================================================
    # 3. ROI-LEVEL HEATMAP: Wasserstein distances
    # ========================================================================
    print("  Creating ROI-level heatmap...")
    
    fig, ax = plt.subplots(figsize=(14, 6))
    
    heatmap_data_roi = []
    feature_cols_roi = get_feature_columns(df_roi)
    features_roi_display = df_roi_comparison.head(30)['Feature'].tolist()
    features_roi_display = filter_features_for_plotting(features_roi_display)
    
    treated_roi = df_roi[df_roi['treatment'] == 'TREATED']
    
    for patient_id in UNTREATED_PATIENTS:
        patient_wasserstein = []
        patient_roi = df_roi[df_roi['patient_id'] == patient_id]
        
        for feature in features_roi_display:
            treated_vals = treated_roi[feature].dropna()
            treated_vals = treated_vals[np.isfinite(treated_vals)]
            
            patient_vals = patient_roi[feature].dropna()
            patient_vals = patient_vals[np.isfinite(patient_vals)]
            
            if len(treated_vals) > 0 and len(patient_vals) > 0:
                wasserstein = scipy_stats.wasserstein_distance(treated_vals, patient_vals)
                patient_wasserstein.append(wasserstein)
            else:
                patient_wasserstein.append(np.nan)
        
        heatmap_data_roi.append(patient_wasserstein)
    
    # Skip if no data was collected
    if len(heatmap_data_roi) == 0:
        print("    ⚠ No ROI-level data collected - skipping heatmap")
    else:
        heatmap_df_roi = pd.DataFrame(heatmap_data_roi, 
                                     index=UNTREATED_PATIENTS, 
                                     columns=features_roi_display)
        
        # Scale heatmap data for visualization (z-score normalization)
        heatmap_data_roi_scaled = scale_heatmap_data(heatmap_data_roi, method='zscore')
        heatmap_df_roi_scaled = pd.DataFrame(heatmap_data_roi_scaled, 
                                            index=UNTREATED_PATIENTS, 
                                            columns=features_roi_display)
        
        sns.heatmap(heatmap_df_roi_scaled, cmap='RdYlGn_r', center=0, ax=ax, 
                    cbar_kws={'label': 'Scaled Wasserstein Distance (z-score)'})
        ax.set_title('ROI-Level: Wasserstein Distance from Treated Patients (Scaled)\n(Green=Similar to treated, Red=Different from treated)', 
                    fontsize=FONT_SIZES['subtitle'], fontweight='bold')
        ax.set_xlabel('Feature (Mean/Median/Std)', fontsize=FONT_SIZES['label'])
        ax.set_ylabel('Untreated Patient', fontsize=FONT_SIZES['label'])
        plt.xticks(rotation=45, ha='right', fontsize=FONT_SIZES['annotation'])
        plt.tight_layout()
        plt.savefig(output_folder / "03_roi_level_wasserstein_heatmap.png", dpi=300, bbox_inches='tight')
        plt.close()
        print("    ✓ Saved: 03_roi_level_wasserstein_heatmap.png (scaled with z-score)")
    
    # ========================================================================
    # 4. SIMILARITY SCORES BAR PLOT
    # ========================================================================
    print("  Creating similarity scores plot...")
    
    fig, ax = plt.subplots(figsize=(12, 6))
    
    x = np.arange(len(df_similarity))
    width = 0.35
    
    ax.bar(x - width/2, df_similarity['track_level_similarity_score'], width, 
           label='Track-Level Similarity', alpha=0.8)
    ax.bar(x + width/2, df_similarity['roi_level_similarity_score'], width, 
           label='ROI-Level Similarity', alpha=0.8)
    
    ax.set_xlabel('Patient', fontsize=FONT_SIZES['label'], fontweight='bold')
    ax.set_ylabel('Similarity Score (p-value)', fontsize=FONT_SIZES['label'], fontweight='bold')
    ax.set_title('Patient Similarity to Treated Distribution\n(Higher = More Similar)', 
                fontsize=FONT_SIZES['subtitle'], fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(df_similarity['patient_id'], fontsize=FONT_SIZES['label'])
    ax.legend(fontsize=FONT_SIZES['label'])
    ax.grid(True, alpha=0.3, axis='y')
    ax.axhline(y=0.05, color='r', linestyle='--', alpha=0.5, label='p-value threshold (0.05)')
    
    plt.tight_layout()
    plt.savefig(output_folder / "04_similarity_scores_bar_plot.png", dpi=300, bbox_inches='tight')
    plt.close()
    print("    ✓ Saved: 04_similarity_scores_bar_plot.png")
    
    # ========================================================================
    # 5. COMBINED SIMILARITY RANKING
    # ========================================================================
    print("  Creating combined similarity ranking...")
    
    fig, ax = plt.subplots(figsize=(12, 6))
    
    colors = ['green' if score > 0.5 else 'orange' if score > 0.1 else 'red' 
              for score in df_similarity['combined_similarity']]
    
    bars = ax.barh(df_similarity['patient_id'], df_similarity['combined_similarity'], color=colors, alpha=0.8)
    ax.set_xlabel('Combined Similarity Score', fontsize=FONT_SIZES['label'], fontweight='bold')
    ax.set_title('Overall Patient Similarity to Treated Distribution\n(Green=Similar, Orange=Moderate, Red=Different)', 
                fontsize=FONT_SIZES['subtitle'], fontweight='bold')
    ax.set_xlim([0, 1])
    
    # Add value labels
    for i, (patient, score) in enumerate(zip(df_similarity['patient_id'], df_similarity['combined_similarity'])):
        ax.text(score + 0.02, i, f'{score:.3f}', va='center', fontsize=FONT_SIZES['tick'], fontweight='bold')
    
    plt.tight_layout()
    plt.savefig(output_folder / "05_combined_similarity_ranking.png", dpi=300, bbox_inches='tight')
    plt.close()
    print("    ✓ Saved: 05_combined_similarity_ranking.png")
    
    # ========================================================================
    # 6. INDIVIDUAL PATIENT VS EACH TREATED PATIENT
    # ========================================================================
    if track_level_data is not None:
        print("  Creating per-patient vs per-treated-patient heatmaps...")
        
        for treated_patient in TREATED_PATIENTS:
            if treated_patient not in track_level_data:
                print(f"  ⚠ Treated patient {treated_patient} not in track data - skipping")
                continue
            
            fig, ax = plt.subplots(figsize=(16, 8))
            
            heatmap_data = []
            feature_cols_track = [col for col in FP_NAMES if col in df_treated_all.columns]
            features_for_heatmap = filter_features_for_plotting(feature_cols_track)[:30]
            valid_untreated_patients = []
            
            for untreated_patient in UNTREATED_PATIENTS:
                patient_row = []
                
                if untreated_patient not in track_level_data:
                    # Patient not in track data - fill with NaN for all features
                    patient_row = [np.nan] * len(features_for_heatmap)
                else:
                    for feature in features_for_heatmap:
                        treated_vals = track_level_data[treated_patient][feature].dropna()
                        treated_vals = treated_vals[np.isfinite(treated_vals)]
                        
                        patient_vals = track_level_data[untreated_patient][feature].dropna()
                        patient_vals = patient_vals[np.isfinite(patient_vals)]
                        
                        if len(treated_vals) > 0 and len(patient_vals) > 0:
                            wasserstein = scipy_stats.wasserstein_distance(treated_vals, patient_vals)
                            patient_row.append(wasserstein)
                        else:
                            patient_row.append(np.nan)
                
                heatmap_data.append(patient_row)
                valid_untreated_patients.append(untreated_patient)
            
            # Skip if no data was collected
            if len(heatmap_data) == 0 or all(all(np.isnan(row)) for row in heatmap_data):
                print(f"    ⚠ No data for {treated_patient} - skipping heatmap")
                continue
            
            heatmap_df = pd.DataFrame(heatmap_data, 
                                     index=valid_untreated_patients, 
                                     columns=features_for_heatmap)
            
            # Scale heatmap data for visualization (z-score normalization)
            heatmap_data_scaled = scale_heatmap_data(heatmap_data, method='zscore')
            heatmap_df_scaled = pd.DataFrame(heatmap_data_scaled, 
                                            index=valid_untreated_patients, 
                                            columns=features_for_heatmap)
            
            sns.heatmap(heatmap_df_scaled, cmap='RdYlGn_r', center=0, ax=ax, 
                        cbar_kws={'label': 'Scaled Wasserstein Distance (z-score)'})
            ax.set_title(f'Track-Level: Untreated Patients vs {treated_patient} (Scaled)\n(Green=Similar, Red=Different)', 
                        fontsize=FONT_SIZES['subtitle'], fontweight='bold')
            ax.set_xlabel('Feature', fontsize=FONT_SIZES['label'])
            ax.set_ylabel('Untreated Patient', fontsize=FONT_SIZES['label'])
            plt.xticks(rotation=45, ha='right', fontsize=FONT_SIZES['annotation'])
            plt.tight_layout()
            plt.savefig(output_folder / f"06_track_level_vs_{treated_patient}.png", dpi=300, bbox_inches='tight')
            plt.close()
            print(f"    ✓ Saved: 06_track_level_vs_{treated_patient}.png (scaled with z-score)")
    else:
        print("  ⚠ Skipping per-patient heatmaps (track-level data not cached)")
    
    # ========================================================================
    # 7. TREATED PATIENTS COMPARISON
    # ========================================================================
    if len(TREATED_PATIENTS) >= 2 and track_level_data is not None:
        print("  Creating treated patients comparison plot...")
        
        fig, ax = plt.subplots(figsize=(14, 8))
        
        treated_comparison = compare_treated_to_each_other(track_level_data, df_roi, 'track')
        
        if len(treated_comparison) > 0:
            treated_comparison_filtered = treated_comparison[
                ~treated_comparison['Feature'].str.contains('|'.join(EXCLUDE_FEATURES_FROM_PLOTS))
            ].head(30)
            
            # Create bar plot showing Wasserstein distances between treated patients
            features_plot = treated_comparison_filtered['Feature'].tolist()
            wasserstein_vals = treated_comparison_filtered['wasserstein_distance'].tolist()
            ks_pvals = treated_comparison_filtered['ks_pvalue'].tolist()
            
            if len(features_plot) > 0:
                # Create color scale based on significance
                colors = ['red' if p < 0.05 else 'orange' if p < 0.1 else 'green' 
                         for p in ks_pvals]
                
                bars = ax.barh(range(len(features_plot)), wasserstein_vals, color=colors, alpha=0.8)
                ax.set_yticks(range(len(features_plot)))
                ax.set_yticklabels(features_plot, fontsize=FONT_SIZES['tick'])
                ax.set_xlabel('Wasserstein Distance', fontsize=FONT_SIZES['label'], fontweight='bold')
                ax.set_title(f'Track-Level: Treated Patients Comparison\n{TREATED_PATIENTS[0]} vs {TREATED_PATIENTS[1]}\n(Red=Significant p<0.05, Orange=p<0.1, Green=No significant difference)', 
                            fontsize=FONT_SIZES['subtitle'], fontweight='bold')
                ax.grid(True, alpha=0.3, axis='x')
                
                # Add value labels
                for i, (val, pval) in enumerate(zip(wasserstein_vals, ks_pvals)):
                    ax.text(val + 0.01, i, f'{val:.3f} (p={pval:.3f})', va='center', fontsize=FONT_SIZES['annotation'])
                
                plt.tight_layout()
                plt.savefig(output_folder / "07_treated_patients_comparison.png", dpi=300, bbox_inches='tight')
                plt.close()
                print("    ✓ Saved: 07_treated_patients_comparison.png")

    
    print("\n✓ All visualizations created!")


def save_comparison_results(df_track_comparison, df_roi_comparison, df_similarity, output_folder):
    """
    Save comparison results to CSV files.
    
    Parameters:
    -----------
    df_track_comparison : pd.DataFrame
        Track-level comparison results
    df_roi_comparison : pd.DataFrame
        ROI-level comparison results
    df_similarity : pd.DataFrame
        Per-patient similarity scores
    output_folder : Path
        Output directory
    """
    print("\n" + "="*80)
    print("SAVING RESULTS")
    print("="*80)
    
    # Save comparisons
    df_track_comparison.to_csv(output_folder / "track_level_comparison.csv", index=False)
    print(f"  ✓ Saved: track_level_comparison.csv ({len(df_track_comparison)} features)")
    
    df_roi_comparison.to_csv(output_folder / "roi_level_comparison.csv", index=False)
    print(f"  ✓ Saved: roi_level_comparison.csv ({len(df_roi_comparison)} features)")
    
    df_similarity.to_csv(output_folder / "per_patient_similarity.csv", index=False)
    print(f"  ✓ Saved: per_patient_similarity.csv ({len(df_similarity)} patients)")


# ============================================================================
# MAIN ANALYSIS FUNCTION
# ============================================================================

def run_treated_vs_untreated_analysis(analysis_folder, output_folder=None):
    """
    Run complete treated vs untreated patient comparison analysis.
    
    Parameters:
    -----------
    analysis_folder : str or Path
        Path to comparative_analysis/cell_lines_split/FLT folder
    output_folder : str or Path, optional
        Output folder for results
    """
    print("\n" + "="*80)
    print("TREATED VS UNTREATED PATIENT COMPARISON ANALYSIS")
    print("="*80)
    
    # Setup output directory
    if output_folder is None:
        output_folder = Path(analysis_folder).parent / "Analysis" / "treated_vs_untreated_analysis"
    else:
        output_folder = Path(output_folder)
    
    output_folder.mkdir(parents=True, exist_ok=True)
    print(f"Output folder: {output_folder}\n")
    
    # Load data
    print("Step 1: Loading data...")
    # use_cache=False (default) for memory efficiency - only cached ROI-level stats
    # Set use_cache=True if you need track-level analysis (uses more memory)
    patient_data_roi, track_level_data = load_all_flt_data(analysis_folder, include_track_level=True, use_cache=True)
    
    print("\nStep 2: Creating dataframes...")
    df_roi = create_roi_level_dataframe(patient_data_roi)
    
    print("\nStep 3: Track-level distribution comparison...")
    df_track_comparison = compare_track_level_distributions(track_level_data)
    
    print("\nStep 4: ROI-level distribution comparison...")
    df_roi_comparison = compare_roi_level_distributions(df_roi)
    
    print("\nStep 5: Per-patient similarity analysis...")
    df_similarity = calculate_per_patient_similarity_to_treated(track_level_data, df_roi)
    
    print("\nStep 6: Creating visualizations...")
    create_comparison_visualizations(track_level_data, df_roi, df_track_comparison, 
                                    df_roi_comparison, df_similarity, output_folder)
    
    print("\nStep 7: Saving results...")
    save_comparison_results(df_track_comparison, df_roi_comparison, df_similarity, output_folder)
    
    print("\n" + "="*80)
    print("ANALYSIS COMPLETE")
    print("="*80)
    print(f"Results saved to: {output_folder}")
    print(f"\nGenerated files:")
    print(f"  CSVs:")
    print(f"    - track_level_comparison.csv")
    print(f"    - roi_level_comparison.csv")
    print(f"    - per_patient_similarity.csv")
    print(f"  Visualizations:")
    print(f"    - 01_track_level_violin_plots.png (Top differing features)")
    print(f"    - 02_track_level_wasserstein_heatmap.png (All untreated vs treated)")
    print(f"    - 03_roi_level_wasserstein_heatmap.png (ROI-level distances)")
    print(f"    - 04_similarity_scores_bar_plot.png (Track vs ROI similarity)")
    print(f"    - 05_combined_similarity_ranking.png (Overall ranking)")
    print(f"    - 06_track_level_vs_[3B/4B].png (Each untreated vs each treated)")
    print(f"    - 07_treated_patients_comparison.png (3B vs 4B comparison)")
    
    return {
        'track_comparison': df_track_comparison,
        'roi_comparison': df_roi_comparison,
        'similarity': df_similarity,
        'roi_data': df_roi,
        'track_data': track_level_data
    }


def run_complete_analysis(analysis_folder, output_folder=None, reference_patient_id='6A'):
    """
    Run complete treated vs untreated patient comparison analysis with smart memory management.
    
    Memory optimizations:
    - Tracks loaded ONLY when needed for comparisons/visualizations
    - Data deleted immediately after use
    - ROI-level data always cached (lightweight)
    
    Parameters:
    -----------
    analysis_folder : str or Path
        Path to comparative_analysis/cell_lines_split folder (or any receptor subfolder)
    output_folder : str or Path, optional
        Output folder for results
    reference_patient_id : str
        Patient to use as reference for fingerprinting (default: '6A')
    """
    print("\n" + "="*80)
    print("COMPLETE TREATED VS UNTREATED PATIENT COMPARISON ANALYSIS")
    print(f"with Multi-Receptor Fingerprinting (Reference: {reference_patient_id})")
    print("="*80)
    
    # Determine analysis folder
    analysis_path = Path(analysis_folder)
    if analysis_path.name == 'FLT':
        flt_folder = analysis_path
        comparative_folder = analysis_path.parent
    else:
        flt_folder = analysis_path / 'FLT'
        comparative_folder = analysis_path
    
    # Setup output directory
    if output_folder is None:
        output_folder = comparative_folder / "Analysis" / "complete_analysis"
    else:
        output_folder = Path(output_folder)
    
    output_folder.mkdir(parents=True, exist_ok=True)
    print(f"Output folder: {output_folder}\n")

    
    # ========================================================================
    # PART 1: FLT Receptor Analysis (Treated vs Untreated)
    # ========================================================================
    print("\n" + "="*80)
    print("PART 1: FLT RECEPTOR - TREATED VS UNTREATED ANALYSIS")
    print("="*80)
    
    print("\nStep 1: Loading FLT data (including track-level)...")
    patient_data_roi, track_level_data = load_all_flt_data(
        flt_folder, 
        include_track_level=True,
        use_cache=True  # Cache since we'll use it multiple times
    )
    
    print("\nStep 2: Creating dataframes...")
    df_roi = create_roi_level_dataframe(patient_data_roi)
    print(f"  ✓ Loaded {len(df_roi)} ROI-level data points")
    
    print("\nStep 3: Track-level distribution comparison...")
    df_track_comparison = compare_track_level_distributions(track_level_data)
    
    print("\nStep 4: ROI-level distribution comparison...")
    df_roi_comparison = compare_roi_level_distributions(df_roi)
    
    print("\nStep 5: Per-patient similarity analysis...")
    df_similarity = calculate_per_patient_similarity_to_treated(track_level_data, df_roi)
    
    print("\nStep 6: Creating FLT visualizations (Treated vs Untreated)...")
    create_comparison_visualizations(track_level_data, df_roi, df_track_comparison, 
                                    df_roi_comparison, df_similarity, output_folder)
    
    print("\nStep 7: Creating treatment response spatial plots...")
    create_treatment_response_spatial_plots(track_level_data, treatment_pairs=TREATMENT_PAIRS, 
                                           output_folder=output_folder)
    
    # Save results immediately
    save_comparison_results(df_track_comparison, df_roi_comparison, df_similarity, output_folder)
    
    # Clean up large track data after visualizations
    del track_level_data
    gc.collect()
    
    # ========================================================================
    # PART 2: Individual Treated Patient Comparisons (3B vs All, 4B vs All) - FLT
    # ========================================================================
    print("\n" + "="*80)
    print("PART 2: INDIVIDUAL TREATED PATIENT COMPARISONS (FLT)")
    print("="*80)
    
    for treated_patient in TREATED_PATIENTS:
        print(f"\nAnalyzing {treated_patient} vs all other patients (FLT)...")
        
        # Load track data for this specific comparison
        _, track_level_data_tmp = load_all_flt_data(
            flt_folder, 
            include_track_level=True,
            use_cache=False  # Don't cache, load fresh then delete
        )
        
        df_treated_comparison = compare_all_patients_to_reference(
            track_level_data_tmp, 
            df_roi, 
            treated_patient,
            comparison_type='roi'
        )
        
        print("\n" + "-"*80)
        print(f"FLT: All patients vs {treated_patient}")
        print("-"*80)
        print(df_treated_comparison[['patient_id', 'treatment', 'mean_wasserstein', 
                                     'mean_cohens_d', 'significant_features_pct']].to_string(index=False))
        
        df_treated_comparison.to_csv(output_folder / f"FLT_all_patients_vs_{treated_patient}.csv", index=False)
        
        # Delete immediately
        del track_level_data_tmp, df_treated_comparison
        gc.collect()
    
    # ========================================================================
    # PART 3: Reference Patient Analysis (6A vs All across FLT)
    # ========================================================================
    print("\n" + "="*80)
    print(f"PART 3: REFERENCE PATIENT ANALYSIS - {reference_patient_id} vs ALL (FLT)")
    print("="*80)
    
    print(f"\nAnalyzing {reference_patient_id} vs all other patients (FLT)...")
    
    # Load track data fresh for this comparison
    _, track_level_data_tmp = load_all_flt_data(flt_folder, include_track_level=True, use_cache=False)
    
    df_6a_comparison = compare_all_patients_to_reference(
        track_level_data_tmp, 
        df_roi, 
        reference_patient_id,
        comparison_type='roi'
    )
    
    print("\n" + "-"*80)
    print(f"FLT: All patients vs {reference_patient_id}")
    print("-"*80)
    print(df_6a_comparison[['patient_id', 'treatment', 'mean_wasserstein', 
                            'mean_cohens_d', 'significant_features_pct']].to_string(index=False))
    
    df_6a_comparison.to_csv(output_folder / f"FLT_all_patients_vs_{reference_patient_id}.csv", index=False)
    
    # Delete immediately
    del track_level_data_tmp, df_6a_comparison
    gc.collect()
    
    # Clean up ROI data
    del patient_data_roi, df_roi
    gc.collect()
    
    # ========================================================================
    # PART 4: Multi-Receptor Fingerprinting - All Receptors Side by Side
    # ========================================================================
    print("\n" + "="*80)
    print("PART 4: MULTI-RECEPTOR FINGERPRINTING (ALL RECEPTORS)")
    print("="*80)
    
    print("\nStep 1: Creating fingerprint across all receptors...")
    fingerprint_data = []
    
    for receptor in RECEPTORS:
        receptor_path = comparative_folder / receptor
        
        if not receptor_path.exists():
            print(f"  ⚠ {receptor} folder not found, skipping")
            continue
        
        try:
            print(f"  Processing {receptor}...")
            # Load track-level data for this receptor
            patient_data_roi_rec, track_level_data_rec = load_all_flt_data(
                receptor_path,
                include_track_level=True,  # Track-level for fingerprinting
                use_cache=False
            )
            
            # Compare to reference patient using track-level data
            roi_comparison = compare_all_patients_to_reference(
                track_level_data_rec,
                pd.DataFrame(), 
                reference_patient_id,
                comparison_type='track'
            )
            
            for _, row in roi_comparison.iterrows():
                fingerprint_data.append({
                    'receptor': receptor,
                    'patient_id': row['patient_id'],
                    'treatment': row['treatment'],
                    'mean_wasserstein': row['mean_wasserstein'],
                    'mean_cohens_d': row['mean_cohens_d'],
                    'similarity_score': 1.0 / (1.0 + row['mean_wasserstein'])
                })
            
            print(f"    ✓ {receptor}: {len(roi_comparison)} comparisons completed")
            
            # Clean up immediately
            del patient_data_roi_rec, track_level_data_rec, roi_comparison
            gc.collect()
            
        except Exception as e:
            print(f"  ✗ Error loading {receptor}: {e}")
            continue
    
    df_fingerprint = pd.DataFrame(fingerprint_data)
    
    if len(df_fingerprint) > 0:
        print(f"\nStep 2: Created fingerprint with {len(df_fingerprint)} data points")
        
        # Save fingerprint
        df_fingerprint.to_csv(output_folder / f"multireceptor_fingerprint_vs_{reference_patient_id}.csv", index=False)
        
        # Create combined heatmap showing all receptors side by side
        print(f"Step 3: Creating combined multi-receptor heatmap...")
        create_combined_receptor_heatmap(df_fingerprint, output_folder, reference_patient_id)
        
        # Create per-receptor plots
        print(f"Step 4: Creating per-receptor comparison plots...")
        create_receptor_comparison_plots(df_fingerprint, output_folder, reference_patient_id)
    else:
        print(f"  ⚠ No fingerprint data created")
    
    print("\n" + "="*80)
    print("ANALYSIS COMPLETE")
    print("="*80)
    print(f"Results saved to: {output_folder}")
    print(f"\nGenerated files:")
    print(f"  Part 1 - FLT Treated vs Untreated:")
    print(f"    - track_level_comparison.csv")
    print(f"    - roi_level_comparison.csv")
    print(f"    - per_patient_similarity.csv")
    print(f"    - 01_track_level_violin_plots.png")
    print(f"    - 02_track_level_wasserstein_heatmap.png")
    print(f"    - 03_roi_level_wasserstein_heatmap.png")
    print(f"    - 04_similarity_scores_bar_plot.png")
    print(f"    - 05_combined_similarity_ranking.png")
    print(f"    - 06_[3B/4B]_track_level_comparison.png")
    print(f"    - 07_treated_patients_comparison.png")
    print(f"  Part 2 - Individual Treated Patients:")
    print(f"    - FLT_all_patients_vs_3B.csv")
    print(f"    - FLT_all_patients_vs_4B.csv")
    print(f"  Part 3 - Reference Patient ({reference_patient_id}):")
    print(f"    - FLT_all_patients_vs_{reference_patient_id}.csv")
    print(f"  Part 4 - Multi-Receptor Fingerprinting:")
    print(f"    - multireceptor_fingerprint_vs_{reference_patient_id}.csv")
    print(f"    - 08_combined_receptor_heatmap.png (all receptors side-by-side)")
    print(f"    - 09_[FLT/Tala/TIM/Vada]_comparison_bars.png")
    
    return {'fingerprint': df_fingerprint}


def create_roi_heatmap_visualization(df_roi, df_roi_comparison, output_folder, receptor_name):
    """
    Create a simple ROI-level heatmap for memory efficiency.
    
    Parameters:
    -----------
    df_roi : pd.DataFrame
        ROI-level data
    df_roi_comparison : pd.DataFrame or dict
        ROI-level comparison statistics
    output_folder : Path
        Output directory
    receptor_name : str
        Name of receptor (e.g., 'FLT')
    """
    if len(df_roi) == 0:
        return
    
    # Get only numeric feature columns (exclude patient/roi identifiers)
    feature_cols = [col for col in df_roi.columns 
                   if col not in ['patient_id', 'roi_name', 'full_roi_name', 'treatment', 'n_tracks']
                   and df_roi[col].dtype in ['float64', 'float32', 'int64', 'int32']]
    
    if len(feature_cols) == 0:
        print(f"  ⚠ No numeric feature columns found for {receptor_name}")
        return
    
    # Create heatmap of top differing features between treated and untreated
    treated_rois = df_roi[df_roi['treatment'] == 'TREATED']
    untreated_rois = df_roi[~df_roi['treatment'].isin(['TREATED'])]
    
    if len(treated_rois) == 0 or len(untreated_rois) == 0:
        print(f"  ⚠ Not enough samples for {receptor_name} comparison")
        return
    
    # Calculate mean for each feature
    treated_means = treated_rois[feature_cols].mean()
    untreated_means = untreated_rois[feature_cols].mean()
    
    # Calculate wasserstein distance for each feature
    wasserstein_distances = []
    for feature in feature_cols:
        try:
            treated_vals = treated_rois[feature].dropna()
            treated_vals = treated_vals[np.isfinite(treated_vals)]
            untreated_vals = untreated_rois[feature].dropna()
            untreated_vals = untreated_vals[np.isfinite(untreated_vals)]
            
            if len(treated_vals) > 0 and len(untreated_vals) > 0:
                dist = scipy_stats.wasserstein_distance(treated_vals.values, untreated_vals.values)
                wasserstein_distances.append((feature, dist))
        except:
            continue
    
    if len(wasserstein_distances) == 0:
        print(f"  ⚠ Could not calculate distances for {receptor_name}")
        return
    
    # Top 10 differing features
    wasserstein_distances.sort(key=lambda x: x[1], reverse=True)
    top_features = [f[0] for f in wasserstein_distances[:10]]
    
    # Create comparison heatmap
    fig, ax = plt.subplots(figsize=(12, 6))
    
    heatmap_data = pd.DataFrame({
        'Treated': treated_means[top_features],
        'Untreated': untreated_means[top_features]
    })
    
    # Z-score normalize for visualization
    heatmap_data_scaled = (heatmap_data - heatmap_data.mean()) / (heatmap_data.std() + 1e-10)
    
    sns.heatmap(heatmap_data_scaled.T, 
                cmap='RdBu_r',
                center=0,
                ax=ax,
                cbar_kws={'label': 'Z-Score'},
                annot=False,
                linewidths=0.5)
    
    ax.set_title(f'{receptor_name}: Top 10 Differentially Expressed Features\n(Treated vs Untreated)', 
                fontsize=FONT_SIZES['tick'], fontweight='bold')
    ax.set_xlabel('Feature', fontsize=FONT_SIZES['label'])
    ax.set_ylabel('Group', fontsize=FONT_SIZES['label'])
    
    plt.tight_layout()
    plt.savefig(output_folder / f"{receptor_name}_heatmap.png", dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"    ✓ Saved {receptor_name} heatmap")


def create_combined_receptor_wasserstein_heatmap(all_results, output_folder, analysis_type='track'):
    """
    Create a combined heatmap showing Wasserstein distances for all receptors side by side.
    Each subplot is a receptor's track-level or ROI-level metrics heatmap.
    
    Parameters:
    -----------
    all_results : dict
        Dictionary with receptor names as keys and dict with 'track_comparison' / 'roi_comparison' as values
    output_folder : Path
        Output directory  
    analysis_type : str
        'track' or 'roi' - which analysis level to display
    """
    print(f"  Creating combined {analysis_type.upper()}-level Wasserstein heatmap...")
    
    if analysis_type == 'track':
        comparison_key = 'track_comparison'
        title_suffix = 'Track-Level'
    else:
        comparison_key = 'roi_comparison'
        title_suffix = 'ROI-Level'
    
    receptors = sorted(all_results.keys())
    n_receptors = len(receptors)
    
    # Create subplots: 1 row x n_receptors columns
    fig, axes = plt.subplots(1, n_receptors, figsize=(5.5*n_receptors, 7))
    if n_receptors == 1:
        axes = [axes]
    
    vmin, vmax = 0, 0
    all_heatmaps = {}
    
    # First pass: collect all heatmap data and find min/max for consistent scaling
    for receptor in receptors:
        if comparison_key not in all_results[receptor]:
            continue
            
        df_comparison = all_results[receptor][comparison_key]
        
        if len(df_comparison) == 0:
            continue
        
        # For track-level, use Feature and Wasserstein_Distance columns
        # For ROI-level, use Feature and Wasserstein_Distance columns
        feature_col = 'Feature' if 'Feature' in df_comparison.columns else df_comparison.columns[0]
        distance_col = 'Wasserstein_Distance' if 'Wasserstein_Distance' in df_comparison.columns else None
        
        if distance_col is None:
            continue
        
        # Take top metrics by Wasserstein distance
        top_metrics = df_comparison.head(20)[feature_col].tolist()
        top_metrics = filter_features_for_plotting(top_metrics)
        
        # Build heatmap data (patients x metrics)
        heatmap_data = []
        
        if analysis_type == 'track':
            df_roi = all_results[receptor].get('similarity', pd.DataFrame())
            track_level_data = all_results[receptor].get('track_data')
            
            if track_level_data is None:
                continue
            
            treated_tracks = []
            for patient_id, track_df in track_level_data.items():
                if patient_id in TREATED_PATIENTS:
                    treated_tracks.append(track_df)
            
            df_treated_all = pd.concat(treated_tracks, ignore_index=True) if treated_tracks else pd.DataFrame()
            
            for patient_id in UNTREATED_PATIENTS:
                patient_wasserstein = []
                if patient_id in track_level_data:
                    for feature in top_metrics:
                        treated_vals = df_treated_all[feature].dropna()
                        treated_vals = treated_vals[np.isfinite(treated_vals)]
                        
                        patient_vals = track_level_data[patient_id][feature].dropna()
                        patient_vals = patient_vals[np.isfinite(patient_vals)]
                        
                        if len(treated_vals) > 0 and len(patient_vals) > 0:
                            wasserstein = scipy_stats.wasserstein_distance(treated_vals, patient_vals)
                            patient_wasserstein.append(wasserstein)
                        else:
                            patient_wasserstein.append(np.nan)
                heatmap_data.append(patient_wasserstein)
        else:
            # ROI-level
            df_roi = all_results[receptor].get('roi_dataframe', pd.DataFrame())
            
            if len(df_roi) == 0:
                continue
            
            treated_roi = df_roi[df_roi['treatment'] == 'TREATED']
            
            for patient_id in UNTREATED_PATIENTS:
                patient_wasserstein = []
                patient_roi = df_roi[df_roi['patient_id'] == patient_id]
                
                for feature in top_metrics:
                    treated_vals = treated_roi[feature].dropna()
                    treated_vals = treated_vals[np.isfinite(treated_vals)]
                    
                    patient_vals = patient_roi[feature].dropna()
                    patient_vals = patient_vals[np.isfinite(patient_vals)]
                    
                    if len(treated_vals) > 0 and len(patient_vals) > 0:
                        wasserstein = scipy_stats.wasserstein_distance(treated_vals, patient_vals)
                        patient_wasserstein.append(wasserstein)
                    else:
                        patient_wasserstein.append(np.nan)
                
                heatmap_data.append(patient_wasserstein)
        
        if len(heatmap_data) > 0:
            heatmap_df = pd.DataFrame(heatmap_data, 
                                     index=UNTREATED_PATIENTS, 
                                     columns=top_metrics)
            heatmap_data_scaled = scale_heatmap_data(heatmap_data, method='zscore')
            heatmap_df_scaled = pd.DataFrame(heatmap_data_scaled, 
                                            index=UNTREATED_PATIENTS, 
                                            columns=top_metrics)
            
            all_heatmaps[receptor] = heatmap_df_scaled
            
            vmin = min(vmin, np.nanmin(heatmap_data_scaled))
            vmax = max(vmax, np.nanmax(heatmap_data_scaled))
    
    # Second pass: create subplots with consistent scaling
    for idx, receptor in enumerate(receptors):
        ax = axes[idx]
        
        if receptor not in all_heatmaps:
            ax.text(0.5, 0.5, f'No {analysis_type} data', 
                   ha='center', va='center', fontsize=FONT_SIZES['tick'])
            ax.set_xticks([])
            ax.set_yticks([])
            continue
        
        heatmap_df_scaled = all_heatmaps[receptor]
        
        sns.heatmap(heatmap_df_scaled, 
                    cmap='RdYlGn_r',
                    center=0,
                    ax=ax,
                    cbar=False,
                    vmin=vmin,
                    vmax=vmax,
                    annot=False,
                    linewidths=0.5,
                    yticklabels=(idx == 0),
                    xticklabels=False)
        
        ax.set_title(f'{receptor}', fontsize=FONT_SIZES['label'], fontweight='bold', pad=10)
        ax.set_xlabel('')
        if idx == 0:
            ax.set_ylabel('Patient', fontsize=FONT_SIZES['label'], fontweight='bold')
        else:
            ax.set_ylabel('')
    
    # Add colorbar
    cbar_ax = fig.add_axes([0.92, 0.15, 0.02, 0.7])
    sm = plt.cm.ScalarMappable(cmap='RdYlGn_r', norm=plt.Normalize(vmin=vmin, vmax=vmax))
    sm.set_array([])
    cbar = fig.colorbar(sm, cax=cbar_ax)
    cbar.set_label('Scaled Wasserstein Distance (z-score)', fontsize=FONT_SIZES['tick'], fontweight='bold')
    
    fig.suptitle(f'Multi-Receptor Wasserstein Distance Comparison ({title_suffix})\n(Green=Similar to treated, Red=Different from treated)', 
                 fontsize=FONT_SIZES['subtitle'], fontweight='bold', y=0.99)
    
    plt.tight_layout(rect=[0, 0, 0.91, 0.98])
    plt.savefig(output_folder / f"09_combined_receptor_wasserstein_{analysis_type}_heatmap.png", dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"    ✓ Saved: 09_combined_receptor_wasserstein_{analysis_type}_heatmap.png")


def create_combined_receptor_heatmap(df_fingerprint, output_folder, reference_patient_id='6A'):
    """
    Create a combined heatmap showing all receptors side by side.
    Separate rows for ROI-level and Track-level analysis.
    
    Parameters:
    -----------
    df_fingerprint : pd.DataFrame
        Fingerprint data with all receptors (must include 'level' column)
    output_folder : Path
        Output directory
    reference_patient_id : str
        Reference patient name
    """
    print(f"  Creating combined heatmap with all receptors side-by-side...")
    
    if df_fingerprint is None or len(df_fingerprint) == 0:
        print("  ⚠ No fingerprint data")
        return
    
    receptors = sorted(df_fingerprint['receptor'].unique())
    n_receptors = len(receptors)
    
    # Check if we have both ROI and track level data
    levels = df_fingerprint['level'].unique() if 'level' in df_fingerprint.columns else ['roi']
    levels = sorted([l for l in levels if l in ['roi', 'track']])
    
    # Create subplots: rows=levels, cols=receptors with spacing
    fig, axes = plt.subplots(len(levels), n_receptors, figsize=(4.5*n_receptors, 6*len(levels)))
    
    # Handle single receptor case
    if n_receptors == 1 and len(levels) == 1:
        axes = [[axes]]
    elif n_receptors == 1:
        axes = [[ax] for ax in axes]
    elif len(levels) == 1:
        axes = [axes]
    
    all_patients = sorted(df_fingerprint['patient_id'].unique())
    
    for level_idx, level in enumerate(levels):
        level_data = df_fingerprint[df_fingerprint['level'] == level] if 'level' in df_fingerprint.columns else df_fingerprint
        
        for receptor_idx, receptor in enumerate(receptors):
            ax = axes[level_idx][receptor_idx]
            
            # Pivot data for this receptor and level
            receptor_level_data = level_data[level_data['receptor'] == receptor]
            
            if len(receptor_level_data) == 0:
                ax.text(0.5, 0.5, f'No {level.upper()} data', 
                       ha='center', va='center', fontsize=FONT_SIZES['tick'])
                ax.set_xticks([])
                ax.set_yticks([])
                continue
            
            heatmap_data = receptor_level_data.pivot_table(
                values='similarity_score',
                index='patient_id',
                columns='reference_patient' if 'reference_patient' in receptor_level_data.columns else None,
                aggfunc='mean'
            )
            
            # If no column pivot, use first column
            if heatmap_data.shape[1] > 1:
                heatmap_data = heatmap_data.iloc[:, 0].to_frame()
            elif heatmap_data.shape[1] == 1:
                heatmap_data = heatmap_data.iloc[:, [0]]
            else:
                heatmap_data = pd.DataFrame(receptor_level_data[['patient_id', 'similarity_score']].drop_duplicates().set_index('patient_id'))
            
            # Reindex to include all patients
            heatmap_data = heatmap_data.reindex(all_patients)
            
            # Sort by similarity (descending)
            if len(heatmap_data.columns) > 0:
                heatmap_data = heatmap_data.sort_values(by=heatmap_data.columns[0], ascending=False)
            
            # Create heatmap for this receptor and level
            sns.heatmap(heatmap_data, 
                        cmap='RdYlGn',
                        center=0.5,
                        ax=ax,
                        cbar=False,
                        vmin=0, vmax=1,
                        annot=True,
                        fmt='.3f',
                        linewidths=0.5,
                        yticklabels=(receptor_idx == 0),  # Only show y labels for first column
                        xticklabels=False)
            
            # Title for each receptor (only on first row)
            if level_idx == 0:
                ax.set_title(f'{receptor}', fontsize=FONT_SIZES['label'], fontweight='bold', pad=10)
            
            # Level label on the left
            if receptor_idx == 0:
                ax.set_ylabel(f'{level.upper()}-LEVEL\nPatient', fontsize=FONT_SIZES['label'], fontweight='bold')
            else:
                ax.set_ylabel('')
            
            ax.set_xlabel('')
    
    # Add a single colorbar at the right
    cbar_ax = fig.add_axes([0.92, 0.15, 0.02, 0.7])
    sm = plt.cm.ScalarMappable(cmap='RdYlGn', norm=plt.Normalize(vmin=0, vmax=1))
    sm.set_array([])
    cbar = fig.colorbar(sm, cax=cbar_ax)
    cbar.set_label('Similarity Score', fontsize=FONT_SIZES['label'], fontweight='bold')
    
    fig.suptitle(f'Multi-Receptor Similarity Fingerprint: All Patients vs {reference_patient_id}\n(ROI and Track-Level Comparison)', 
                 fontsize=FONT_SIZES['subtitle'], fontweight='bold', y=0.99)
    
    plt.tight_layout(rect=[0, 0, 0.91, 0.98])
    plt.savefig(output_folder / "08_combined_receptor_heatmap.png", dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"    ✓ Saved: 08_combined_receptor_heatmap.png")



def create_multireceptor_comparison_heatmaps(all_results, reference_patient, output_folder):
    """
    Create side-by-side heatmaps (1 row × 4 columns) showing track-level Wasserstein distances
    for all metrics and patients vs a reference, one subplot per receptor.
    
    Features:
    - All patients shown in all heatmaps (NaN for missing receptors)
    - Treated patients marked with 'B' suffix (3B, 4B)
    - Wasserstein distances normalized per metric per receptor (0-1 scale)
    - Wider figure to prevent squishing
    
    Parameters:
    -----------
    all_results : dict
        Dictionary with results for each receptor (from run_multireceptor_analysis)
        Structure: {receptor: {'track_data': track_data, 'reference_comparisons': {...}, ...}}
    reference_patient : str
        Reference patient ID (e.g., '3B', '4B', 'treated_combined', '6A')
    output_folder : Path or str
        Output directory for the figure
    """
    import matplotlib.pyplot as plt
    import matplotlib.gridspec as gridspec
    
    output_folder = Path(output_folder)
    output_folder.mkdir(parents=True, exist_ok=True)
    
    # Create figure with 1 row × 4 columns - MUCH WIDER with more height for readability
    fig = plt.figure(figsize=(80, 12))
    gs = gridspec.GridSpec(1, 4, figure=fig, hspace=0.3, wspace=0.08)
    
    all_patients = TREATED_PATIENTS + UNTREATED_PATIENTS
    
    # Collect metrics across all receptors
    all_metrics_set = set()
    heatmap_data_per_receptor = {}
    
    for receptor_idx, receptor in enumerate(RECEPTORS):
        if receptor not in all_results or all_results[receptor] is None:
            continue
        
        receptor_data = all_results[receptor]
        track_data = receptor_data.get('track_data', {})
        
        if not track_data or reference_patient not in track_data:
            print(f"  ⚠ {receptor}: Reference patient {reference_patient} not found")
            continue
        
        # Get reference data
        reference_track_data = track_data[reference_patient]
        
        # Collect all metrics from reference
        metrics = list(reference_track_data.keys()) if isinstance(reference_track_data, dict) else reference_track_data.columns.tolist()
        metrics = [m for m in metrics if m not in ['patient_id', 'roi_id', 'track_id']]
        all_metrics_set.update(metrics)
    
    # Use consistent metric list across receptors
    all_metrics = sorted(list(all_metrics_set))
    
    # Build data for each receptor
    normalization_factors = {}  # {receptor: {metric: (min, max)}} for normalization
    
    for receptor in RECEPTORS:
        if receptor not in all_results or all_results[receptor] is None:
            heatmap_data_per_receptor[receptor] = None
            continue
        
        receptor_data = all_results[receptor]
        track_data = receptor_data.get('track_data', {})
        
        if not track_data or reference_patient not in track_data:
            heatmap_data_per_receptor[receptor] = None
            continue
        
        # Get reference data
        reference_track_data = track_data[reference_patient]
        
        # Collect available metrics in this receptor
        receptor_metrics = list(reference_track_data.keys()) if isinstance(reference_track_data, dict) else reference_track_data.columns.tolist()
        receptor_metrics = [m for m in receptor_metrics if m not in ['patient_id', 'roi_id', 'track_id']]
        
        # Build heatmap data: rows = all_patients, columns = all_metrics
        # Initialize with NaN (for missing receptors)
        heatmap_data = np.full((len(all_patients), len(all_metrics)), np.nan)
        
        # First pass: calculate raw Wasserstein distances for normalization
        metric_min_max = {metric: (np.inf, -np.inf) for metric in all_metrics}
        
        for patient_idx, patient_id in enumerate(all_patients):
            if patient_id == reference_patient:
                continue  # Skip reference patient
            
            if patient_id not in track_data:
                continue  # Patient not available in this receptor
            
            patient_track_data = track_data[patient_id]
            
            for metric_idx, metric in enumerate(all_metrics):
                if metric not in receptor_metrics:
                    continue  # Metric not available in this receptor
                
                try:
                    # Get values for metric
                    if isinstance(reference_track_data, dict):
                        ref_vals = reference_track_data.get(metric, [])
                    else:
                        ref_vals = reference_track_data[metric].values
                    
                    if isinstance(patient_track_data, dict):
                        patient_vals = patient_track_data.get(metric, [])
                    else:
                        patient_vals = patient_track_data[metric].values
                    
                    # Clean data
                    ref_vals = np.array(ref_vals).flatten()
                    patient_vals = np.array(patient_vals).flatten()
                    ref_vals = ref_vals[np.isfinite(ref_vals)]
                    patient_vals = patient_vals[np.isfinite(patient_vals)]
                    
                    # Calculate Wasserstein distance
                    if len(ref_vals) > 0 and len(patient_vals) > 0:
                        wasserstein = scipy_stats.wasserstein_distance(ref_vals, patient_vals)
                        heatmap_data[patient_idx, metric_idx] = wasserstein
                        
                        # Track min/max for this metric
                        if wasserstein < metric_min_max[metric][0]:
                            metric_min_max[metric] = (wasserstein, metric_min_max[metric][1])
                        if wasserstein > metric_min_max[metric][1]:
                            metric_min_max[metric] = (metric_min_max[metric][0], wasserstein)
                
                except Exception as e:
                    pass  # Keep as NaN
        
        # Normalize per metric using Z-score (mean=0, std=1)
        # This makes the interpretation more logical: negative = more similar, positive = less similar
        for metric_idx, metric in enumerate(all_metrics):
            col_data = heatmap_data[:, metric_idx]
            col_data_valid = col_data[np.isfinite(col_data)]
            
            if len(col_data_valid) > 1:  # Need at least 2 values for std
                mean_val = np.mean(col_data_valid)
                std_val = np.std(col_data_valid)
                
                if std_val > 0:
                    # Z-score normalization: (x - mean) / std
                    valid_mask = np.isfinite(heatmap_data[:, metric_idx])
                    heatmap_data[valid_mask, metric_idx] = (heatmap_data[valid_mask, metric_idx] - mean_val) / std_val
        
        heatmap_data_per_receptor[receptor] = {
            'data': heatmap_data,
            'metrics': all_metrics
        }
    
    # Create subplots
    for receptor_idx, receptor in enumerate(RECEPTORS):
        ax = fig.add_subplot(gs[0, receptor_idx])
        
        if receptor not in heatmap_data_per_receptor or heatmap_data_per_receptor[receptor] is None:
            ax.text(0.5, 0.5, f'No data for\n{receptor}', ha='center', va='center',
                   transform=ax.transAxes, fontsize=FONT_SIZES['subtitle'], color='red')
            ax.set_title(f'{receptor}\nvs {reference_patient}', fontsize=FONT_SIZES['label'], fontweight='bold')
            continue
        
        data_dict = heatmap_data_per_receptor[receptor]
        heatmap_data = data_dict['data']
        metrics = data_dict['metrics']
        
        # Create heatmap with z-score normalized data
        # Green for below-average distances (more similar), Red for above-average distances (less similar)
        im = ax.imshow(heatmap_data, cmap='RdYlGn_r', aspect='auto', vmin=-2, vmax=2)
        
        # Set ticks and labels
        ax.set_xticks(np.arange(len(metrics)))
        ax.set_yticks(np.arange(len(all_patients)))
        ax.set_xticklabels(metrics, rotation=45, ha='right', fontsize=FONT_SIZES['annotation'])
        
        # Mark treated patients with asterisk
        patient_labels = []
        for p in all_patients:
            if p in TREATED_PATIENTS:  # Treated patients have 'B' suffix
                patient_labels.append(f'{p}*')
            else:
                patient_labels.append(p)
        
        ax.set_yticklabels(patient_labels, fontsize=FONT_SIZES['tick'])
        
        ax.set_title(f'{receptor}\nvs {reference_patient}', fontsize=FONT_SIZES['label'], fontweight='bold')
        ax.set_xlabel('Metrics', fontsize=FONT_SIZES['tick'])
        if receptor_idx == 0:
            ax.set_ylabel('Patients (* = treated)', fontsize=FONT_SIZES['tick'])
        
        # Add text annotations for normalized values
        for i in range(len(all_patients)):
            for j in range(len(metrics)):
                val = heatmap_data[i, j]
                if not np.isnan(val):
                    text = ax.text(j, i, f'{val:.2f}', ha="center", va="center", 
                                  color="black" if val < 0.5 else "white",
                                  fontsize=FONT_SIZES['annotation'])
    
    # Add colorbar
    cbar_ax = fig.add_axes([0.92, 0.15, 0.015, 0.7])
    cbar = fig.colorbar(im, cax=cbar_ax)
    cbar.set_label('Wasserstein Distance\n(Z-score normalized)\nNegative=More Similar', fontsize=FONT_SIZES['label'], fontweight='bold')
    
    fig.suptitle(f'Track-Level Wasserstein Distances: All Receptors vs {reference_patient}\n(Normalized per metric within each receptor, * = treated patients)', 
                 fontsize=FONT_SIZES['subtitle'], fontweight='bold', y=0.98)
    
    plt.savefig(output_folder / f"multireceptor_heatmaps_vs_{reference_patient}.png", 
                dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"  ✓ Saved: multireceptor_heatmaps_vs_{reference_patient}.png")



if __name__ == "__main__":
    # Set the analysis folder path
    analysis_folder = r"C:\Users\20203080\OneDrive - TU Eindhoven\Documents\Uni\Thesis\Results\Leukemia_split"
    
    # Run complete analysis with multi-receptor fingerprinting
    # Compare all patients to patient 6A across all receptors
    results = run_complete_analysis(analysis_folder, reference_patient_id='6A')


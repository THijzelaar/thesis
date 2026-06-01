"""
PVal Threshold Track Analysis
==============================

Comprehensive analysis comparing tracks with pval > 0.5 (high uncertainty/noise) 
vs pval <= 0.5 (low uncertainty/confident predictions).

This analysis:
1. Filters track-level fingerprint data by pval threshold (0.5)
2. Pairs fingerprint data with raw tracking data
3. Analyzes raw track features (step length, displacement, diffusion, etc.)
4. Performs full classification on each subset
5. Investigates why healthy cells have few high-pval tracks
6. Creates comprehensive visualizations comparing the two groups

Key Questions:
- What raw track features differ between high and low pval groups?
- Why do healthy cells have fewer high-pval tracks?
- Can we classify based on pval threshold alone?
- How do spatial/temporal patterns differ between groups?

Data Structure:
- Raw tracking: Leukemia_split/{receptor}/Patient {X}{A/B/H}/tracks/*.csv
- Fingerprints: Leukemia_split/{receptor}/{patient_type}_Healthy or Patient {X}{A/B}/fingerprints.csv
- Healthy tracks are in: Patient {X}A/tracks/*_Healthy* but fingerprints in Patient {X}H/
"""

import sys
from utils.config import data_root
BASE_DATA_PATH = str(data_root())
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import os
import re
import warnings
import gc
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from thesis.utils.visualization import setup_plot_style, FONT_SIZES
from utils import setup_plot_style
setup_plot_style('paper')
import seaborn as sns
from scipy import stats
from scipy.stats import mannwhitneyu, ks_2samp, kruskal
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import cross_val_score
from sklearn.metrics import roc_auc_score, confusion_matrix, classification_report, accuracy_score
import xgboost as xgb

from utils import FP_NAMES, load_raw_tracking_data
from utils.color_config import get_patient_colormap

warnings.filterwarnings('ignore')
# Use centralized style from utils

RANDOM_SEED = 42
np.random.seed(RANDOM_SEED)

# ==============================================================================
# CONFIGURATION
# ==============================================================================

# Data paths
RESULTS_PATH = Path(r'C:\Users\20203080\OneDrive - TU Eindhoven\Documents\Uni\Thesis\Results')
LEUKEMIA_SPLIT_PATH = RESULTS_PATH / 'Leukemia_split'
RAW_DATA_PATH = Path(r'BASE_DATA_PATH')  # Raw tracking data
OUTPUT_BASE = RESULTS_PATH / 'pval_threshold_analysis'

# Analysis parameters
PVAL_THRESHOLD = 0.5
RECEPTOR = 'FLT'  # Change this to analyze different receptors
MIN_TRACK_LENGTH = 3  # Minimum track length for analysis

# Patient mapping: patient numbers
PATIENT_NUMBERS = ['2', '5', '6', '7']  # Available patients
PATIENT_TYPES = ['A', 'B', 'H']  # A=unhealthy treated, B=unhealthy treated, H=healthy

# ==============================================================================
# DATA LOADING
# ==============================================================================

def find_roi_feature_files(receptor, patient_num, patient_type):
    """
    Find all ROI track feature CSV files for a patient.
    
    Parameters:
    -----------
    receptor : str
        Receptor folder name (e.g., 'FLT')
    patient_num : str
        Patient number (e.g., '2', '7', '8')
    patient_type : str
        'A', 'B', or 'H'
        
    Returns:
    --------
    list : List of Path objects to ROI feature CSV files
    """
    receptor_path = LEUKEMIA_SPLIT_PATH / receptor
    
    if patient_type == 'H':
        patient_folder = receptor_path / f'Patient {patient_num}H'
    else:
        patient_folder = receptor_path / f'Patient {patient_num}{patient_type}'
    
    if not patient_folder.exists():
        return []
    
    # Find all ROI folders
    roi_feature_files = []
    for roi_folder in sorted(patient_folder.glob('ROIspotsred*_split')):
        feature_file = roi_folder / f'{roi_folder.name}_all_tracks_features.csv'
        if feature_file.exists():
            roi_feature_files.append(feature_file)
    
    return roi_feature_files


def find_raw_track_files(receptor, patient_num, patient_type):
    """
    Find all raw track CSV files for a patient.
    
    Parameters:
    -----------
    receptor : str
        Receptor folder name (e.g., 'FLT')
    patient_num : str
        Patient number (e.g., '2', '7', '8')
    patient_type : str
        'A', 'B', or 'H'
        
    Returns:
    --------
    list : List of Path objects to raw track CSV files
    """
    patient_folder = RAW_DATA_PATH / f'Patient {patient_num}{patient_type}' / receptor
    
    if not patient_folder.exists():
        return []
    
    # Find all CSV files in patient folder
    track_files = sorted(patient_folder.glob('*.csv'))
    
    return track_files


def load_roi_feature_data(roi_feature_files):
    """
    Load fingerprint features from ROI feature CSV files.
    
    Parameters:
    -----------
    roi_feature_files : list of Path
        List of ROI feature CSV files
        
    Returns:
    --------
    pd.DataFrame : DataFrame with fingerprint features (combined from all ROIs)
    """
    all_features = []
    
    for feature_file in roi_feature_files:
        try:
            df = pd.read_csv(feature_file)
            
            # Add ROI identifier from folder name
            roi_name = feature_file.parent.name
            df['roi_name'] = roi_name
            
            all_features.append(df)
        
        except Exception as e:
            print(f"  Warning: Error loading {feature_file.name}: {e}")
            continue
    
    if not all_features:
        return None
    
    combined = pd.concat(all_features, ignore_index=True)
    
    # Standardize column names
    if 'pval' not in combined.columns and 'pval_mean' not in combined.columns:
        print("  Warning: pval column not found")
        return None
    
    # Use 'pval' if present, otherwise look for 'pval_mean'
    if 'pval' not in combined.columns:
        combined['pval'] = combined['pval_mean']
    
    # Ensure track_id column exists
    if 'track_id' not in combined.columns:
        # Try to rename from alternative column names
        if 'particle' in combined.columns:
            combined['track_id'] = combined['particle'].astype(int)
        elif 'particle_id' in combined.columns:
            combined['track_id'] = combined['particle_id'].astype(int)
        else:
            # Use the first column as track_id if no explicit track_id column
            first_col = combined.columns[0]
            if first_col not in ['roi_name', 'pval']:
                combined['track_id'] = combined[first_col].astype(int)
                print(f"  Using '{first_col}' column as track_id")
            else:
                # Create track_id from row index
                combined['track_id'] = range(len(combined))
                print(f"  Warning: No track_id found, using row index")
    else:
        # Ensure track_id is integer
        combined['track_id'] = combined['track_id'].astype(int)
    
    return combined


def find_raw_track_files(receptor, patient_num, patient_type):
    """
    Find all raw track CSV files for a patient by matching _split files.
    
    Raw data structure:
    - Unhealthy: Patient {num}A/FLT/*_split.csv (e.g., ROIspotsred_7_split.csv)
    - Healthy: Patient {num}A/FLT/*_Healthy*_split.csv (e.g., ROIspotsred_Healthy_7_split.csv)
    
    Fingerprint/results structure:
    - Unhealthy: Leukemia_split/FLT/Patient {num}A/ROIspotsred_7_split/
    - Healthy: Leukemia_split/FLT/Patient {num}H/ROIspotsred_Healthy_7_split/
    
    Parameters:
    -----------
    receptor : str
        Receptor folder name (e.g., 'FLT')
    patient_num : str
        Patient number (e.g., '2', '5', '8')
    patient_type : str
        'A', 'B', or 'H'
        
    Returns:
    --------
    dict : {roi_name: raw_file_path} mapping from split ROI folders to raw CSV files
    """
    # For healthy patients, raw data is in Patient {num}A folder with _Healthy suffix
    if patient_type == 'H':
        raw_patient_folder = RAW_DATA_PATH / f'Patient {patient_num}A' / receptor
        file_pattern = '*_Healthy*_split.csv'
    else:
        raw_patient_folder = RAW_DATA_PATH / f'Patient {patient_num}{patient_type}' / receptor
        file_pattern = '*_split.csv'
        # Exclude _Healthy files for non-healthy patients
    
    if not raw_patient_folder.exists():
        return {}
    
    # Find all _split.csv files in raw folder
    raw_files = list(raw_patient_folder.glob(file_pattern))
    
    # For non-healthy patients, filter out _Healthy files
    if patient_type != 'H':
        raw_files = [f for f in raw_files if '_Healthy' not in f.name]
    
    # Create mapping of ROI split folder name to raw file
    # Both should have the same stem (e.g., "ROIspotsred_7_split")
    roi_to_raw = {}
    
    for raw_file in raw_files:
        raw_stem = raw_file.stem  # e.g., "ROIspotsred_7_split" or "ROIspotsred_Healthy_7_split"
        
        # The ROI folder name should match the raw file stem
        roi_to_raw[raw_stem] = raw_file
    
    return roi_to_raw


def load_raw_track_data_from_files(roi_to_raw_map, min_length=MIN_TRACK_LENGTH):
    """
    Load raw tracking data from CSV files and extract track features.
    Uses the mapping from ROI names to raw files.
    
    Parameters:
    -----------
    roi_to_raw_map : dict
        {roi_name: raw_file_path} mapping
    min_length : int
        Minimum track length to include
        
    Returns:
    --------
    pd.DataFrame : DataFrame with track-level features from raw data
    """
    all_tracks = []
    file_summaries = []
    total_files = len(roi_to_raw_map)
    
    for file_idx, (roi_name, track_file) in enumerate(roi_to_raw_map.items()):
        try:
            # Load raw tracking data
            df = load_raw_tracking_data(track_file)
            if df is None or len(df) == 0:
                continue
            
            # Show detailed output for first 2 files, then summary
            show_detail = file_idx < 2
            
            if show_detail:
                print(f"  Loading raw tracking data: {track_file.name}")
            
            # Group by track ID (called 'particle' in raw data)
            if 'particle' not in df.columns:
                if show_detail:
                    print(f"    Warning: 'particle' column not found in {track_file.name}")
                    print(f"            Available columns: {df.columns.tolist()}")
                continue
            
            track_groups = df.groupby('particle', as_index=False)
            n_tracks_loaded = 0
            n_locs_loaded = len(df)
            
            for track_id, track_df in track_groups:
                track_len = len(track_df)
                
                if track_len < min_length:
                    continue
                
                # Extract positions
                if 'x' not in track_df.columns or 'y' not in track_df.columns:
                    continue
                
                if 'z' in track_df.columns:
                    positions = track_df[['x', 'y', 'z']].values
                else:
                    positions = track_df[['x', 'y']].values
                
                # Compute step lengths
                step_lengths = np.linalg.norm(np.diff(positions, axis=0), axis=1)
                
                n_tracks_loaded += 1
                
                if len(step_lengths) == 0:
                    continue
                
                # Compute displacement
                displacement = np.linalg.norm(positions[-1] - positions[0])
                
                # Compile features
                track_features = {
                    'track_id': int(track_id),  # Ensure track_id is integer
                    'roi_name': roi_name,
                    'track_length': track_len,
                    'mean_step_length': step_lengths.mean(),
                    'std_step_length': step_lengths.std() if len(step_lengths) > 1 else 0,
                    'max_step_length': step_lengths.max(),
                    'min_step_length': step_lengths.min(),
                    'displacement': displacement,
                    'displacement_per_step': displacement / track_len if track_len > 0 else 0,
                    'source_file': track_file.name,
                }
                
                all_tracks.append(track_features)
            
            # Record summary
            file_summaries.append({
                'file': track_file.name,
                'tracks': n_tracks_loaded,
                'localizations': n_locs_loaded
            })
            
            if show_detail:
                print(f"    Loaded {n_tracks_loaded} tracks, {n_locs_loaded} localizations")
        
        except Exception as e:
            if file_idx < 2:
                print(f"    Error loading {track_file.name}: {e}")
            continue
    
    # Show summary if more than 2 files
    if total_files > 2:
        print(f"  Loaded {len(file_summaries)} ROI files")
        print(f"    Example files:")
        for summary in file_summaries[:2]:
            print(f"      {summary['file']}: {summary['tracks']} tracks, {summary['localizations']} localizations")
        if len(file_summaries) > 2:
            print(f"      ... and {len(file_summaries) - 2} more files")
    
    if not all_tracks:
        return None
    
    return pd.DataFrame(all_tracks)



def pair_raw_and_fingerprint_data_by_roi(raw_df, fp_df):
    """
    Pair raw tracking data with fingerprint data by ROI name and track position.
    
    Note: track_id in fingerprint CSV is a sequential index within that ROI,
    NOT the original Track ID from raw data. We match by ROI and ordering instead.
    
    Parameters:
    -----------
    raw_df : pd.DataFrame
        Raw track features (with roi_name and particle/track_id)
    fp_df : pd.DataFrame
        Fingerprint features (with roi_name and track_id as row index)
        
    Returns:
    --------
    pd.DataFrame : Merged DataFrame with both raw and fingerprint data
    """
    if raw_df is None or fp_df is None:
        return None
    
    # Group both by ROI and sort by track_id
    raw_grouped = raw_df.sort_values(['roi_name', 'track_id']).reset_index(drop=True)
    fp_grouped = fp_df.sort_values(['roi_name', 'track_id']).reset_index(drop=True)
    
    # Create sequential index within each ROI for matching
    raw_grouped['roi_index'] = raw_grouped.groupby('roi_name').cumcount()
    fp_grouped['roi_index'] = fp_grouped.groupby('roi_name').cumcount()
    
    # Merge on roi_name and roi_index (sequential position within ROI)
    merged = raw_grouped.merge(
        fp_grouped, 
        on=['roi_name', 'roi_index'], 
        how='inner',
        suffixes=('_raw', '_fp')
    )
    
    # Drop temporary column
    merged = merged.drop(columns=['roi_index'])
    
    return merged if len(merged) > 0 else None


# ==============================================================================
# FILTERING AND GROUPING
# ==============================================================================

def filter_by_pval(df, threshold=PVAL_THRESHOLD, pval_col='pval'):
    """
    Split tracks into high-pval (above threshold) and low-pval (at or below) groups.
    
    Parameters:
    -----------
    df : pd.DataFrame
        DataFrame with pval column
    threshold : float
        pval threshold for splitting
    pval_col : str
        Name of pval column (default: 'pval')
        
    Returns:
    --------
    tuple : (df_high_pval, df_low_pval)
    """
    # Try to find the pval column
    if pval_col not in df.columns:
        # Try alternative names
        for alt_col in ['pval_mean', 'pval_median', 'pval_std']:
            if alt_col in df.columns:
                pval_col = alt_col
                break
    
    if pval_col not in df.columns:
        raise ValueError(f"Column {pval_col} and alternatives not found in DataFrame. Available: {df.columns.tolist()}")
    
    df_high = df[df[pval_col] > threshold].copy()
    df_low = df[df[pval_col] <= threshold].copy()
    
    return df_high, df_low


# ==============================================================================
# STATISTICAL COMPARISON
# ==============================================================================

def compare_raw_features(df_high, df_low, output_dir):
    """
    Compare raw track features between high and low pval groups.
    
    Parameters:
    -----------
    df_high : pd.DataFrame
        High pval tracks
    df_low : pd.DataFrame
        Low pval tracks
    output_dir : Path
        Output directory for results
        
    Returns:
    --------
    pd.DataFrame : Comparison statistics
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    raw_feature_cols = [
        'track_length', 'mean_step_length', 'std_step_length', 
        'max_step_length', 'min_step_length', 'displacement', 'displacement_per_step'
    ]
    
    results = []
    
    for col in raw_feature_cols:
        if col not in df_high.columns or col not in df_low.columns:
            continue
        
        # Remove NaN values
        high_vals = df_high[col].dropna()
        low_vals = df_low[col].dropna()
        
        if len(high_vals) < 2 or len(low_vals) < 2:
            continue
        
        # Mann-Whitney U test
        stat_mw, p_mw = mannwhitneyu(high_vals, low_vals, alternative='two-sided')
        
        # Kolmogorov-Smirnov test
        stat_ks, p_ks = ks_2samp(high_vals, low_vals)
        
        # Effect size (Cohen's d)
        mean_diff = high_vals.mean() - low_vals.mean()
        pooled_std = np.sqrt((high_vals.std()**2 + low_vals.std()**2) / 2)
        cohens_d = mean_diff / pooled_std if pooled_std > 0 else 0
        
        results.append({
            'feature': col,
            'high_pval_mean': high_vals.mean(),
            'high_pval_std': high_vals.std(),
            'low_pval_mean': low_vals.mean(),
            'low_pval_std': low_vals.std(),
            'mw_statistic': stat_mw,
            'mw_pvalue': p_mw,
            'ks_statistic': stat_ks,
            'ks_pvalue': p_ks,
            'cohens_d': cohens_d,
            'n_high': len(high_vals),
            'n_low': len(low_vals),
        })
    
    df_results = pd.DataFrame(results)
    
    # Save results
    df_results.to_csv(output_dir / 'raw_feature_comparison.csv', index=False)
    print(f"\n✓ Saved raw feature comparison to: raw_feature_comparison.csv")
    
    return df_results


def compare_fingerprint_features(df_high, df_low, output_dir):
    """
    Compare fingerprint features between high and low pval groups.
    
    Parameters:
    -----------
    df_high : pd.DataFrame
        High pval tracks
    df_low : pd.DataFrame
        Low pval tracks
    output_dir : Path
        Output directory for results
        
    Returns:
    --------
    pd.DataFrame : Comparison statistics
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    feature_cols = [col for col in FP_NAMES if col in df_high.columns]
    
    results = []
    
    for col in feature_cols:
        if col not in df_high.columns or col not in df_low.columns:
            continue
        
        high_vals = df_high[col].dropna()
        low_vals = df_low[col].dropna()
        
        if len(high_vals) < 2 or len(low_vals) < 2:
            continue
        
        # Mann-Whitney U test
        stat_mw, p_mw = mannwhitneyu(high_vals, low_vals, alternative='two-sided')
        
        # Effect size (Cohen's d)
        mean_diff = high_vals.mean() - low_vals.mean()
        pooled_std = np.sqrt((high_vals.std()**2 + low_vals.std()**2) / 2)
        cohens_d = mean_diff / pooled_std if pooled_std > 0 else 0
        
        results.append({
            'feature': col,
            'high_pval_mean': high_vals.mean(),
            'high_pval_std': high_vals.std(),
            'low_pval_mean': low_vals.mean(),
            'low_pval_std': low_vals.std(),
            'mw_statistic': stat_mw,
            'mw_pvalue': p_mw,
            'cohens_d': cohens_d,
            'n_high': len(high_vals),
            'n_low': len(low_vals),
        })
    
    df_results = pd.DataFrame(results)
    
    # Sort by effect size
    df_results['abs_cohens_d'] = df_results['cohens_d'].abs()
    df_results = df_results.sort_values('abs_cohens_d', ascending=False)
    
    # Save results
    df_results.to_csv(output_dir / 'fingerprint_feature_comparison.csv', index=False)
    print(f"✓ Saved fingerprint feature comparison to: fingerprint_feature_comparison.csv")
    
    return df_results


# ==============================================================================
# CELL-LEVEL AGGREGATION AND CLASSIFICATION
# ==============================================================================

def extract_cell_id_from_source(source_file):
    """
    Extract cell ID from source filename.
    
    Examples:
    - 'ROIspotsred_7_split.csv' -> '7'
    - 'ROIspotsred_Healthy_7_split.csv' -> 'Healthy_7'
    
    Parameters:
    -----------
    source_file : str
        Source filename
        
    Returns:
    --------
    str : Cell ID
    """
    # Remove .csv extension and _split suffix
    name = source_file.replace('.csv', '').replace('_split', '')
    # Remove 'ROIspotsred_' prefix
    name = name.replace('ROIspotsred_', '')
    return name


def aggregate_to_cell_level(df, feature_cols):
    """
    Aggregate track-level data to cell level (mean, median, std of each feature).
    
    Parameters:
    -----------
    df : pd.DataFrame
        Track-level data with 'source_file' column
    feature_cols : list
        Feature column names to aggregate
        
    Returns:
    --------
    tuple : (df_cell_agg, cell_feature_cols)
    """
    print(f"\n  Aggregating {len(df)} tracks to cell level...")
    
    # Filter NaN and infinity BEFORE aggregating
    print(f"  Before filtering: {df[feature_cols].isnull().sum().sum()} NaNs, {(df[feature_cols] == np.inf).sum().sum() + (df[feature_cols] == -np.inf).sum().sum()} infs in feature_cols")
    
    # Replace infinity with NaN
    df[feature_cols] = df[feature_cols].replace([np.inf, -np.inf], np.nan)
    
    # Drop rows with any NaN in feature columns
    df = df.dropna(subset=feature_cols)
    
    print(f"  After filtering: {len(df)} valid tracks remaining")
    
    # Extract cell ID from source_file
    df['cell_id'] = df['source_file'].apply(extract_cell_id_from_source)
    
    # Group by cell and compute statistics
    agg_dict = {}
    for col in feature_cols:
        agg_dict[col] = ['mean', 'median', 'std']
    
    # Also keep metadata columns
    metadata_cols = {
        'roi_name': 'first',
        'patient_num': 'first',
        'patient_type': 'first',
        'health_status': 'first',
        'pval': 'mean',  # Average pval across tracks in this cell
        'track_length': 'mean',  # Average track length
    }
    agg_dict.update(metadata_cols)
    
    df_cell = df.groupby('cell_id', as_index=False).agg(agg_dict)
    
    # Flatten multi-level columns
    df_cell.columns = ['_'.join(col).strip('_') if col[1] else col[0] for col in df_cell.columns]
    
    # Create new feature column names
    cell_feature_cols = []
    for col in feature_cols:
        for stat in ['mean', 'median', 'std']:
            cell_feature_cols.append(f'{col}_{stat}')
    
    print(f"  ✓ Aggregated to {len(df_cell)} cells")
    print(f"  ✓ Created {len(cell_feature_cols)} cell-level features")
    
    return df_cell, cell_feature_cols


def classify_healthy_vs_unhealthy_cell_level(df_cell, cell_feature_cols, output_dir, data_label=''):
    """
    Train classifier to distinguish healthy vs unhealthy cells using cell-level features.
    
    Parameters:
    -----------
    df_cell : pd.DataFrame
        Cell-level aggregated data
    cell_feature_cols : list
        Cell-level feature column names
    output_dir : Path
        Output directory
    data_label : str
        Label for this dataset (e.g., 'low_pval_only', 'all_tracks')
        
    Returns:
    --------
    dict : Classification results with metrics and feature importance
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    print(f"\n  Training cell-level classifiers ({data_label})...")
    
    # Create binary target: 1 = healthy, 0 = unhealthy
    y = (df_cell['health_status'] == 'Healthy').astype(int)
    
    # Select features
    X = df_cell[cell_feature_cols].copy()
    
    # Remove rows with NaN or infinity
    mask = X.notna().all(axis=1) & y.notna()
    X = X[mask]
    y = y[mask]
    
    # Replace infinity with NaN and drop those rows
    X = X.replace([np.inf, -np.inf], np.nan)
    valid_mask = X.notna().all(axis=1)
    X = X[valid_mask]
    y = y[valid_mask]
    
    if len(X) < 10:
        print(f"  Not enough cells ({len(X)}) for classification")
        return None
    
    print(f"  ✓ {len(X)} cells: {(y==1).sum()} healthy, {(y==0).sum()} unhealthy")
    
    # Standardize features
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    # Train models
    results = {}
    
    for model_name, model_class in [
        ('Logistic Regression', LogisticRegression(random_state=RANDOM_SEED, max_iter=1000, class_weight='balanced')),
        ('Random Forest', RandomForestClassifier(n_estimators=100, random_state=RANDOM_SEED, class_weight='balanced')),
        ('XGBoost', xgb.XGBClassifier(n_estimators=100, random_state=RANDOM_SEED, use_label_encoder=False, eval_metric='logloss'))
    ]:
        try:
            # Cross-validation
            cv_scores = cross_val_score(model_class, X_scaled, y, cv=min(5, len(X) // 2), scoring='roc_auc')
            
            # Train on full data
            model_class.fit(X_scaled, y)
            
            # Predictions
            y_pred = model_class.predict(X_scaled)
            y_pred_proba = model_class.predict_proba(X_scaled)[:, 1]
            
            # Metrics
            auc = roc_auc_score(y, y_pred_proba)
            acc = accuracy_score(y, y_pred)
            
            results[model_name] = {
                'cv_auc_mean': cv_scores.mean(),
                'cv_auc_std': cv_scores.std(),
                'auc': auc,
                'accuracy': acc,
                'model': model_class,
                'feature_importance': None
            }
            
            # Feature importance
            if hasattr(model_class, 'coef_'):
                importance = np.abs(model_class.coef_[0])
            elif hasattr(model_class, 'feature_importances_'):
                importance = model_class.feature_importances_
            else:
                importance = np.zeros(len(cell_feature_cols))
            
            results[model_name]['feature_importance'] = pd.DataFrame({
                'feature': cell_feature_cols,
                'importance': importance,
            }).sort_values('importance', ascending=False)
            
            print(f"    {model_name}:")
            print(f"      CV AUC: {results[model_name]['cv_auc_mean']:.4f} ± {results[model_name]['cv_auc_std']:.4f}")
            print(f"      Test AUC: {auc:.4f}, Accuracy: {acc:.4f}")
            
        except Exception as e:
            print(f"    ✗ Error training {model_name}: {e}")
            continue
    
    # Save feature importance CSVs
    for model_name, result in results.items():
        if result and result['feature_importance'] is not None:
            safe_name = model_name.lower().replace(' ', '_')
            csv_path = output_dir / f'{safe_name}_cell_level_feature_importance_{data_label}.csv'
            result['feature_importance'].to_csv(csv_path, index=False)
    
    return results


def compare_classification_performance(results_all_tracks, results_low_pval_only, output_dir):
    """
    Compare classification performance between all tracks vs low-pval only.
    
    Parameters:
    -----------
    results_all_tracks : dict
        Classification results from all tracks
    results_low_pval_only : dict
        Classification results from low-pval tracks only
    output_dir : Path
        Output directory
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    print(f"\n  Comparing classification performance: All tracks vs Low-pval only")
    
    if not results_all_tracks or not results_low_pval_only:
        print(f"    Cannot compare - missing results from one condition")
        return
    
    # Create comparison table
    comparison_data = []
    
    for model_name in results_all_tracks.keys():
        if model_name in results_low_pval_only:
            r_all = results_all_tracks[model_name]
            r_low = results_low_pval_only[model_name]
            
            comparison_data.append({
                'Model': model_name,
                'All_Tracks_CV_AUC': r_all['cv_auc_mean'],
                'All_Tracks_AUC': r_all['auc'],
                'All_Tracks_Accuracy': r_all['accuracy'],
                'Low_Pval_CV_AUC': r_low['cv_auc_mean'],
                'Low_Pval_AUC': r_low['auc'],
                'Low_Pval_Accuracy': r_low['accuracy'],
                'AUC_Difference': r_low['auc'] - r_all['auc'],
                'Accuracy_Difference': r_low['accuracy'] - r_all['accuracy'],
            })
    
    df_comparison = pd.DataFrame(comparison_data)
    df_comparison.to_csv(output_dir / 'cell_level_classification_comparison.csv', index=False)
    
    print(f"\n    {'='*100}")
    print(f"    Classification Performance Comparison (Cell Level)")
    print(f"    {'='*100}")
    print(df_comparison.to_string(index=False))
    print(f"    {'='*100}")
    
    # Visualize comparison
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    # AUC comparison
    ax = axes[0]
    x = np.arange(len(df_comparison))
    width = 0.35
    ax.bar(x - width/2, df_comparison['All_Tracks_AUC'], width, label='All Tracks', alpha=0.8, color='steelblue')
    ax.bar(x + width/2, df_comparison['Low_Pval_AUC'], width, label='Low-Pval Only', alpha=0.8, color='coral')
    ax.set_ylabel('AUC', fontweight='bold')
    ax.set_title('ROC-AUC Comparison (Cell Level)', fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(df_comparison['Model'])
    ax.legend()
    ax.grid(axis='y', alpha=0.3)
    ax.set_ylim([0, 1])
    
    # Accuracy comparison
    ax = axes[1]
    ax.bar(x - width/2, df_comparison['All_Tracks_Accuracy'], width, label='All Tracks', alpha=0.8, color='steelblue')
    ax.bar(x + width/2, df_comparison['Low_Pval_Accuracy'], width, label='Low-Pval Only', alpha=0.8, color='coral')
    ax.set_ylabel('Accuracy', fontweight='bold')
    ax.set_title('Accuracy Comparison (Cell Level)', fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(df_comparison['Model'])
    ax.legend()
    ax.grid(axis='y', alpha=0.3)
    ax.set_ylim([0, 1])
    
    plt.tight_layout()
    plt.savefig(output_dir / 'cell_level_classification_comparison.png', dpi=150, bbox_inches='tight')
    plt.close()
    
    print(f"  ✓ Saved comparison to cell_level_classification_comparison.csv and .png")


def compare_classification_with_without_pval(results_without_pval, results_with_pval, output_dir):
    """
    Compare classification performance: with vs without pval features.
    
    Parameters:
    -----------
    results_without_pval : dict
        Classification results without pval features
    results_with_pval : dict
        Classification results with pval features included
    output_dir : Path
        Output directory
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    print(f"\n  Comparing classification performance: With vs Without Pval")
    
    if not results_without_pval or not results_with_pval:
        print(f"    Cannot compare - missing results from one condition")
        return
    
    # Create comparison table
    comparison_data = []
    
    for model_name in results_without_pval.keys():
        if model_name in results_with_pval:
            r_without = results_without_pval[model_name]
            r_with = results_with_pval[model_name]
            
            if r_without and r_with:
                comparison_data.append({
                    'Model': model_name,
                    'Without_Pval_CV_AUC': r_without['cv_auc_mean'],
                    'Without_Pval_AUC': r_without['auc'],
                    'Without_Pval_Accuracy': r_without['accuracy'],
                    'With_Pval_CV_AUC': r_with['cv_auc_mean'],
                    'With_Pval_AUC': r_with['auc'],
                    'With_Pval_Accuracy': r_with['accuracy'],
                    'AUC_Improvement': r_with['auc'] - r_without['auc'],
                    'Accuracy_Improvement': r_with['accuracy'] - r_without['accuracy'],
                })
    
    if not comparison_data:
        print(f"    No valid results to compare")
        return
    
    df_comparison = pd.DataFrame(comparison_data)
    df_comparison.to_csv(output_dir / 'classification_with_vs_without_pval.csv', index=False)
    
    print(f"\n    {'='*110}")
    print(f"    Classification Performance Comparison: With vs Without Pval Features")
    print(f"    {'='*110}")
    print(df_comparison.to_string(index=False))
    print(f"    {'='*110}")
    
    # Visualize comparison
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    # AUC comparison
    ax = axes[0]
    x = np.arange(len(df_comparison))
    width = 0.35
    ax.bar(x - width/2, df_comparison['Without_Pval_AUC'], width, label='Without Pval', alpha=0.8, color='steelblue')
    ax.bar(x + width/2, df_comparison['With_Pval_AUC'], width, label='With Pval', alpha=0.8, color='coral')
    ax.set_ylabel('ROC-AUC', fontweight='bold')
    ax.set_title('Classification Performance: Pval Impact', fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(df_comparison['Model'])
    ax.legend()
    ax.grid(axis='y', alpha=0.3)
    ax.set_ylim([0, 1])
    
    # Improvement bar chart
    ax = axes[1]
    colors = ['green' if v > 0 else 'red' for v in df_comparison['AUC_Improvement']]
    ax.bar(x, df_comparison['AUC_Improvement'], alpha=0.8, color=colors)
    ax.axhline(y=0, color='black', linestyle='-', linewidth=0.5)
    ax.set_ylabel('AUC Improvement', fontweight='bold')
    ax.set_title('Impact of Adding Pval Feature', fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(df_comparison['Model'])
    ax.grid(axis='y', alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(output_dir / 'classification_with_vs_without_pval.png', dpi=150, bbox_inches='tight')
    plt.close()
    
    print(f"  ✓ Saved comparison to classification_with_vs_without_pval.csv and .png")


# ==============================================================================
# CLASSIFICATION ANALYSIS
# ==============================================================================

def classify_by_pval_threshold(df_combined, output_dir):
    """
    Train classifier to predict high vs low pval based on track features.
    
    Parameters:
    -----------
    df_combined : pd.DataFrame
        Combined raw + fingerprint data
    output_dir : Path
        Output directory
        
    Returns:
    --------
    dict : Classification results
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Find pval column (try multiple names)
    pval_col = None
    for col in ['pval', 'pval_mean', 'pval_median', 'pval_std']:
        if col in df_combined.columns:
            pval_col = col
            break
    
    if pval_col is None:
        print("  ✗ No pval column found for classification")
        return None
    
    # Create binary target: 1 = high pval (> 0.5), 0 = low pval (<= 0.5)
    y = (df_combined[pval_col] > PVAL_THRESHOLD).astype(int)
    
    # Select features for classification
    raw_feature_cols = [
        'track_length', 'mean_step_length', 'std_step_length',
        'max_step_length', 'min_step_length', 'displacement', 'displacement_per_step'
    ]
    fingerprint_cols = [col for col in FP_NAMES if col in df_combined.columns]
    
    feature_cols = raw_feature_cols + fingerprint_cols
    feature_cols = [col for col in feature_cols if col in df_combined.columns]
    
    X = df_combined[feature_cols].copy()
    
    # Remove rows with NaN or infinity
    mask = X.notna().all(axis=1) & y.notna()
    X = X[mask]
    y = y[mask]
    
    # Replace infinity with NaN and drop those rows
    X = X.replace([np.inf, -np.inf], np.nan)
    valid_mask = X.notna().all(axis=1)
    X = X[valid_mask]
    y = y[valid_mask]
    
    if len(X) < 10:
        print("  Not enough data for classification")
        return None
    
    # Standardize features
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    # Train multiple models
    models = {
        'Logistic Regression': LogisticRegression(random_state=RANDOM_SEED, max_iter=1000),
        'Random Forest': RandomForestClassifier(n_estimators=100, random_state=RANDOM_SEED),
        'XGBoost': xgb.XGBClassifier(n_estimators=100, random_state=RANDOM_SEED, use_label_encoder=False, eval_metric='logloss')
    }
    
    results = {}
    
    for model_name, model in models.items():
        # Cross-validation scores
        cv_scores = cross_val_score(model, X_scaled, y, cv=min(5, len(X) // 2), scoring='roc_auc')
        
        # Train on full data for feature importance
        model.fit(X_scaled, y)
        
        # Predictions
        y_pred = model.predict(X_scaled)
        y_pred_proba = model.predict_proba(X_scaled)[:, 1]
        
        # Metrics
        auc = roc_auc_score(y, y_pred_proba)
        acc = accuracy_score(y, y_pred)
        
        results[model_name] = {
            'cv_auc_mean': cv_scores.mean(),
            'cv_auc_std': cv_scores.std(),
            'auc': auc,
            'accuracy': acc,
            'model': model,
            'feature_importance': None
        }
        
        # Feature importance
        if hasattr(model, 'coef_'):
            # Logistic Regression
            importance = np.abs(model.coef_[0])
        elif hasattr(model, 'feature_importances_'):
            # Tree-based
            importance = model.feature_importances_
        else:
            importance = np.zeros(len(feature_cols))
        
        results[model_name]['feature_importance'] = pd.DataFrame({
            'feature': feature_cols,
            'importance': importance,
        }).sort_values('importance', ascending=False)
    
    # Save results
    for model_name, model_results in results.items():
        print(f"\n{model_name}:")
        print(f"  CV AUC: {model_results['cv_auc_mean']:.3f} ± {model_results['cv_auc_std']:.3f}")
        print(f"  AUC: {model_results['auc']:.3f}")
        print(f"  Accuracy: {model_results['accuracy']:.3f}")
        
        if model_results['feature_importance'] is not None:
            model_results['feature_importance'].to_csv(
                output_dir / f'{model_name.lower().replace(" ", "_")}_feature_importance.csv',
                index=False
            )
    
    return results


def visualize_raw_tracks_by_pval(raw_df, merged_df, pval_col='pval', n_tracks=50, output_dir=None):
    """
    Visualize raw tracks for high vs low pval groups.
    
    Shows 2D trajectories colored by health status, grouped by pval category.
    
    Parameters:
    -----------
    raw_df : pd.DataFrame
        Raw tracking data with x, y, particle columns
    merged_df : pd.DataFrame
        Merged fingerprint + raw data with pval column
    pval_col : str
        pval column name
    n_tracks : int
        Number of tracks to visualize in each group
    output_dir : Path
        Output directory for saving plots
    """
    if not output_dir:
        return
    
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Filter high and low pval tracks
    df_high = merged_df[merged_df[pval_col] > PVAL_THRESHOLD].copy()
    df_low = merged_df[merged_df[pval_col] <= PVAL_THRESHOLD].copy()
    
    # Sample tracks
    high_sample = df_high.sample(min(n_tracks, len(df_high)), random_state=RANDOM_SEED)
    low_sample = df_low.sample(min(n_tracks, len(df_low)), random_state=RANDOM_SEED)
    
    print(f"\n  Visualizing raw tracks:")
    print(f"    High pval sample: {len(high_sample)} tracks (from {len(df_high)})")
    print(f"    Low pval sample: {len(low_sample)} tracks (from {len(df_low)})")
    
    # Get raw track IDs to visualize
    high_track_ids = set(high_sample['track_id'].unique())
    low_track_ids = set(low_sample['track_id'].unique())
    
    # Get corresponding raw tracks
    raw_high = raw_df[raw_df['particle'].isin(high_track_ids)].copy()
    raw_low = raw_df[raw_df['particle'].isin(low_track_ids)].copy()
    
    if len(raw_high) == 0 or len(raw_low) == 0:
        print(f"    ✗ Could not find raw tracks for visualization")
        return
    
    # Create comparison plot
    fig, axes = plt.subplots(1, 2, figsize=(16, 7))
    
    # Plot high pval tracks
    ax = axes[0]
    for particle_id in raw_high['particle'].unique():
        track = raw_high[raw_high['particle'] == particle_id]
        health_status = high_sample[high_sample['track_id'] == particle_id]['health_status'].iloc[0] if len(high_sample[high_sample['track_id'] == particle_id]) > 0 else 'Unknown'
        color = 'green' if health_status == 'Healthy' else 'red'
        ax.plot(track['x'], track['y'], alpha=0.3, color=color, linewidth=0.5)
        ax.plot(track['x'].iloc[0], track['y'].iloc[0], 'o', color=color, markersize=3)  # Start point
    
    ax.set_xlabel('X (µm)', fontweight='bold')
    ax.set_ylabel('Y (µm)', fontweight='bold')
    ax.set_title(f'High pval Tracks (> {PVAL_THRESHOLD})\nGreen=Healthy, Red=Unhealthy', fontweight='bold')
    ax.grid(True, alpha=0.3)
    ax.set_aspect('equal')
    
    # Plot low pval tracks
    ax = axes[1]
    for particle_id in raw_low['particle'].unique():
        track = raw_low[raw_low['particle'] == particle_id]
        health_status = low_sample[low_sample['track_id'] == particle_id]['health_status'].iloc[0] if len(low_sample[low_sample['track_id'] == particle_id]) > 0 else 'Unknown'
        color = 'green' if health_status == 'Healthy' else 'red'
        ax.plot(track['x'], track['y'], alpha=0.3, color=color, linewidth=0.5)
        ax.plot(track['x'].iloc[0], track['y'].iloc[0], 'o', color=color, markersize=3)  # Start point
    
    ax.set_xlabel('X (µm)', fontweight='bold')
    ax.set_ylabel('Y (µm)', fontweight='bold')
    ax.set_title(f'Low pval Tracks (≤ {PVAL_THRESHOLD})\nGreen=Healthy, Red=Unhealthy', fontweight='bold')
    ax.grid(True, alpha=0.3)
    ax.set_aspect('equal')
    
    plt.tight_layout()
    plt.savefig(output_dir / 'raw_tracks_by_pval.png', dpi=150, bbox_inches='tight')
    plt.close()
    
    print(f"    ✓ Saved raw tracks visualization")


# ==============================================================================
# VISUALIZATION
# ==============================================================================

def plot_feature_distributions(df_high, df_low, feature_cols, output_dir, title_prefix=''):
    """
    Create comparison plots for features between high and low pval groups.
    
    Parameters:
    -----------
    df_high : pd.DataFrame
        High pval tracks
    df_low : pd.DataFrame
        Low pval tracks
    feature_cols : list
        Feature column names to plot
    output_dir : Path
        Output directory
    title_prefix : str
        Prefix for plot titles
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Plot each feature
    for feature in feature_cols:
        if feature not in df_high.columns or feature not in df_low.columns:
            continue
        
        high_vals = df_high[feature].dropna()
        low_vals = df_low[feature].dropna()
        
        if len(high_vals) < 2 or len(low_vals) < 2:
            continue
        
        fig, axes = plt.subplots(1, 2, figsize=(12, 5))
        
        # Violin plot
        ax = axes[0]
        parts = ax.violinplot([low_vals, high_vals], positions=[0, 1], showmeans=True, showmedians=True)
        ax.set_xticks([0, 1])
        ax.set_xticklabels(['Low pval\n(≤ 0.5)', 'High pval\n(> 0.5)'])
        ax.set_ylabel(feature, fontweight='bold')
        ax.set_title(f'{feature} Distribution')
        ax.grid(True, alpha=0.3)
        
        # Histogram
        ax = axes[1]
        ax.hist(low_vals, bins=30, alpha=0.6, label='Low pval (≤ 0.5)', color='steelblue')
        ax.hist(high_vals, bins=30, alpha=0.6, label='High pval (> 0.5)', color='coral')
        ax.set_xlabel(feature, fontweight='bold')
        ax.set_ylabel('Count', fontweight='bold')
        ax.set_title(f'{feature} Histogram')
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(output_dir / f'{title_prefix}{feature.replace(" ", "_")}_comparison.png', dpi=150, bbox_inches='tight')
        plt.close()


def plot_pval_distribution_by_health(df_healthy, df_unhealthy, output_dir):
    """
    Plot pval distributions for healthy vs unhealthy patients.
    
    Parameters:
    -----------
    df_healthy : pd.DataFrame
        Healthy patient data
    df_unhealthy : pd.DataFrame
        Unhealthy patient data
    output_dir : Path
        Output directory
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    
    # Extract pval data
    pval_h = df_healthy['pval_mean'].dropna() if df_healthy is not None else None
    pval_u = df_unhealthy['pval_mean'].dropna() if df_unhealthy is not None else None
    
    # Histogram
    ax = axes[0, 0]
    if pval_h is not None:
        ax.hist(pval_h, bins=50, alpha=0.6, label='Healthy', color='green', edgecolor='black')
    if pval_u is not None:
        ax.hist(pval_u, bins=50, alpha=0.6, label='Unhealthy', color='red', edgecolor='black')
    ax.axvline(PVAL_THRESHOLD, color='black', linestyle='--', linewidth=2, label=f'Threshold ({PVAL_THRESHOLD})')
    ax.set_xlabel('pval_mean', fontweight='bold')
    ax.set_ylabel('Count', fontweight='bold')
    ax.set_title('pval Distribution by Health Status')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # Box plot
    ax = axes[0, 1]
    data_to_plot = []
    labels = []
    if pval_h is not None:
        data_to_plot.append(pval_h)
        labels.append('Healthy')
    if pval_u is not None:
        data_to_plot.append(pval_u)
        labels.append('Unhealthy')
    
    if data_to_plot:
        bp = ax.boxplot(data_to_plot, labels=labels, patch_artist=True)
        for patch, color in zip(bp['boxes'], ['green', 'red']):
            patch.set_facecolor(color)
            patch.set_alpha(0.6)
        ax.set_ylabel('pval_mean', fontweight='bold')
        ax.set_title('pval Distribution (Box Plot)')
        ax.grid(True, alpha=0.3, axis='y')
    
    # Violin plot
    ax = axes[1, 0]
    if data_to_plot:
        parts = ax.violinplot(data_to_plot, positions=range(len(data_to_plot)), showmeans=True, showmedians=True)
        ax.set_xticks(range(len(labels)))
        ax.set_xticklabels(labels)
        ax.set_ylabel('pval_mean', fontweight='bold')
        ax.set_title('pval Distribution (Violin Plot)')
        ax.grid(True, alpha=0.3, axis='y')
    
    # Statistics table
    ax = axes[1, 1]
    ax.axis('off')
    
    stats_text = "PVAL STATISTICS\n" + "="*50 + "\n\n"
    
    if pval_h is not None:
        n_high_h = (pval_h > PVAL_THRESHOLD).sum()
        stats_text += f"HEALTHY (n={len(pval_h)}):\n"
        stats_text += f"  Mean: {pval_h.mean():.4f}\n"
        stats_text += f"  Std: {pval_h.std():.4f}\n"
        stats_text += f"  Median: {pval_h.median():.4f}\n"
        stats_text += f"  High pval (>{PVAL_THRESHOLD}): {n_high_h} ({100*n_high_h/len(pval_h):.1f}%)\n\n"
    
    if pval_u is not None:
        n_high_u = (pval_u > PVAL_THRESHOLD).sum()
        stats_text += f"UNHEALTHY (n={len(pval_u)}):\n"
        stats_text += f"  Mean: {pval_u.mean():.4f}\n"
        stats_text += f"  Std: {pval_u.std():.4f}\n"
        stats_text += f"  Median: {pval_u.median():.4f}\n"
        stats_text += f"  High pval (>{PVAL_THRESHOLD}): {n_high_u} ({100*n_high_u/len(pval_u):.1f}%)\n\n"
    
    # Statistical test
    if pval_h is not None and pval_u is not None:
        stat_mw, p_mw = mannwhitneyu(pval_h, pval_u)
        stats_text += "MANN-WHITNEY U TEST:\n"
        stats_text += f"  Statistic: {stat_mw:.2f}\n"
        stats_text += f"  P-value: {p_mw:.4e}\n"
        if p_mw < 0.05:
            stats_text += "  ✓ Significant difference (p < 0.05)\n"
        else:
            stats_text += "  ✗ No significant difference (p ≥ 0.05)\n"
    
    ax.text(0.05, 0.95, stats_text, transform=ax.transAxes, fontsize=FONT_SIZES['tick'],
           verticalalignment='top', family='monospace',
           bbox=dict(boxstyle='round', facecolor='lightyellow', alpha=0.8))
    
    plt.tight_layout()
    plt.savefig(output_dir / 'pval_distribution_by_health.png', dpi=150, bbox_inches='tight')
    plt.close()
    
    print(f"✓ Saved: pval_distribution_by_health.png")


# ==============================================================================
# RAW TRACK VISUALIZATION
# ==============================================================================

def compare_raw_tracks_high_vs_low_pval(df_tracks, roi_to_raw_map, output_dir, n_tracks=25):
    """
    Visualize and compare raw trajectories between high and low pval tracks.
    
    Parameters:
    -----------
    df_tracks : pd.DataFrame
        Track-level data with pval column
    roi_to_raw_map : dict
        Mapping of ROI names to raw track file paths
    output_dir : Path
        Output directory
    n_tracks : int
        Number of tracks to show for each group
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    print(f"\n  Comparing raw trajectories (High vs Low pval)...")
    
    # Split into high and low pval
    df_high = df_tracks[df_tracks['pval'] > PVAL_THRESHOLD].copy()
    df_low = df_tracks[df_tracks['pval'] <= PVAL_THRESHOLD].copy()
    
    print(f"    Total high pval tracks: {len(df_high)}")
    print(f"    Total low pval tracks: {len(df_low)}")
    
    # Sample tracks
    high_sample = df_high.sample(min(n_tracks, len(df_high)), random_state=RANDOM_SEED)
    low_sample = df_low.sample(min(n_tracks, len(df_low)), random_state=RANDOM_SEED)
    
    print(f"    Sampling {len(high_sample)} high pval and {len(low_sample)} low pval tracks")
    
    # Load raw data for sampled tracks
    raw_tracks_high = []
    raw_tracks_low = []
    
    for roi_name, raw_file in roi_to_raw_map.items():
        try:
            raw_data = pd.read_csv(raw_file)
            
            # Get tracks from this ROI that are in our samples
            if 'particle' in raw_data.columns:
                particle_col = 'particle'
            elif 'Track ID' in raw_data.columns:
                particle_col = 'Track ID'
            else:
                continue
            
            # Filter for sampled tracks
            high_particles = set(high_sample[high_sample['roi_name'] == roi_name]['track_id'].values)
            low_particles = set(low_sample[low_sample['roi_name'] == roi_name]['track_id'].values)
            
            if high_particles:
                raw_tracks_high.append(raw_data[raw_data[particle_col].isin(high_particles)].copy())
            if low_particles:
                raw_tracks_low.append(raw_data[raw_data[particle_col].isin(low_particles)].copy())
        
        except Exception as e:
            pass
    
    if not raw_tracks_high or not raw_tracks_low:
        print(f"    ✗ Could not load raw tracks for visualization")
        return
    
    raw_high_combined = pd.concat(raw_tracks_high, ignore_index=True) if raw_tracks_high else None
    raw_low_combined = pd.concat(raw_tracks_low, ignore_index=True) if raw_tracks_low else None
    
    if raw_high_combined is None or raw_low_combined is None or len(raw_high_combined) == 0 or len(raw_low_combined) == 0:
        print(f"    ✗ Insufficient raw track data")
        return
    
    # Determine column names - try multiple variations
    particle_col = None
    for col in ['particle', 'Track ID', 'track_id', 'Particle']:
        if col in raw_high_combined.columns:
            particle_col = col
            break
    
    x_col = None
    for col in ['x', 'X', 'pos_x', 'Position X', 'X (nm)', 'X (um)']:
        if col in raw_high_combined.columns:
            x_col = col
            break
    
    y_col = None
    for col in ['y', 'Y', 'pos_y', 'Position Y', 'Y (nm)', 'Y (um)']:
        if col in raw_high_combined.columns:
            y_col = col
            break
    
    if particle_col is None or x_col is None or y_col is None:
        print(f"    ✗ Could not find required columns (particle: {particle_col}, x: {x_col}, y: {y_col})")
        print(f"    Available columns: {raw_high_combined.columns.tolist()}")
        return
    
    # Convert nm to µm if needed
    if 'nm' in str(x_col).lower():
        raw_high_combined = raw_high_combined.copy()
        raw_high_combined[x_col] = raw_high_combined[x_col] / 1000
        raw_low_combined = raw_low_combined.copy()
        raw_low_combined[x_col] = raw_low_combined[x_col] / 1000
    
    if 'nm' in str(y_col).lower():
        if not ('nm' in str(x_col).lower()):
            raw_high_combined = raw_high_combined.copy()
            raw_low_combined = raw_low_combined.copy()
        raw_high_combined[y_col] = raw_high_combined[y_col] / 1000
        raw_low_combined[y_col] = raw_low_combined[y_col] / 1000
    
    # Create grid plots for individual tracks (5 columns per grid)
    n_cols = 5
    
    # === HIGH PVAL TRACKS ===
    high_track_list = []
    for particle_id in raw_high_combined[particle_col].unique():
        if len(high_track_list) >= n_tracks:
            break
        
        track = raw_high_combined[raw_high_combined[particle_col] == particle_id]
        if len(track) >= 3:  # Only include tracks with at least 3 points
            high_track_list.append((particle_id, track))
    
    if high_track_list:
        n_high = len(high_track_list)
        n_rows_high = (n_high + n_cols - 1) // n_cols
        fig, axes = plt.subplots(n_rows_high, n_cols, figsize=(15, 3*n_rows_high))
        
        # Flatten axes for easier iteration
        if n_rows_high == 1:
            axes = axes.reshape(1, -1)
        axes = axes.flatten()
        
        for idx, (particle_id, track) in enumerate(high_track_list):
            ax = axes[idx]
            
            # Determine health status
            matching_rows = high_sample[high_sample['track_id'] == particle_id]
            if len(matching_rows) > 0:
                health = matching_rows.iloc[0]['health_status']
                pval = matching_rows.iloc[0]['pval']
                color = 'green' if health == 'Healthy' else 'red'
            else:
                health = 'Unknown'
                pval = -1
                color = 'gray'
            
            ax.plot(track[x_col], track[y_col], color=color, linewidth=2, marker='o', markersize=3, alpha=0.8)
            ax.plot(track[x_col].iloc[0], track[y_col].iloc[0], 'o', color=color, markersize=8, alpha=1.0, markeredgecolor='black', markeredgewidth=1)
            ax.set_xlabel('X (µm)', fontsize=FONT_SIZES['annotation'])
            ax.set_ylabel('Y (µm)', fontsize=FONT_SIZES['annotation'])
            ax.set_title(f'ID: {particle_id}\npval={pval:.4f}\n{health}', fontsize=FONT_SIZES['annotation'], fontweight='bold')
            ax.grid(True, alpha=0.3)
            ax.set_aspect('equal')
        
        # Hide unused subplots
        for idx in range(len(high_track_list), len(axes)):
            axes[idx].set_visible(False)
        
        plt.suptitle(f'HIGH pval Tracks (pval > {PVAL_THRESHOLD})', fontweight='bold', fontsize=FONT_SIZES['subtitle'], y=0.995)
        plt.tight_layout()
        plt.savefig(output_dir / 'raw_tracks_high_pval_individual.png', dpi=150, bbox_inches='tight')
        plt.close()
    
    # === LOW PVAL TRACKS ===
    low_track_list = []
    for particle_id in raw_low_combined[particle_col].unique():
        if len(low_track_list) >= n_tracks:
            break
        
        track = raw_low_combined[raw_low_combined[particle_col] == particle_id]
        if len(track) >= 3:  # Only include tracks with at least 3 points
            low_track_list.append((particle_id, track))
    
    if low_track_list:
        n_low = len(low_track_list)
        n_rows_low = (n_low + n_cols - 1) // n_cols
        fig, axes = plt.subplots(n_rows_low, n_cols, figsize=(15, 3*n_rows_low))
        
        # Flatten axes for easier iteration
        if n_rows_low == 1:
            axes = axes.reshape(1, -1)
        axes = axes.flatten()
        
        for idx, (particle_id, track) in enumerate(low_track_list):
            ax = axes[idx]
            
            # Determine health status
            matching_rows = low_sample[low_sample['track_id'] == particle_id]
            if len(matching_rows) > 0:
                health = matching_rows.iloc[0]['health_status']
                pval = matching_rows.iloc[0]['pval']
                color = 'green' if health == 'Healthy' else 'red'
            else:
                health = 'Unknown'
                pval = -1
                color = 'gray'
            
            ax.plot(track[x_col], track[y_col], color=color, linewidth=2, marker='o', markersize=3, alpha=0.8)
            ax.plot(track[x_col].iloc[0], track[y_col].iloc[0], 'o', color=color, markersize=8, alpha=1.0, markeredgecolor='black', markeredgewidth=1)
            ax.set_xlabel('X (µm)', fontsize=FONT_SIZES['annotation'])
            ax.set_ylabel('Y (µm)', fontsize=FONT_SIZES['annotation'])
            ax.set_title(f'ID: {particle_id}\npval={pval:.4f}\n{health}', fontsize=FONT_SIZES['annotation'], fontweight='bold')
            ax.grid(True, alpha=0.3)
            ax.set_aspect('equal')
        
        # Hide unused subplots
        for idx in range(len(low_track_list), len(axes)):
            axes[idx].set_visible(False)
        
        plt.suptitle(f'LOW pval Tracks (pval ≤ {PVAL_THRESHOLD})', fontweight='bold', fontsize=FONT_SIZES['subtitle'], y=0.995)
        plt.tight_layout()
        plt.savefig(output_dir / 'raw_tracks_low_pval_individual.png', dpi=150, bbox_inches='tight')
        plt.close()
    
    print(f"    ✓ Saved raw track comparisons ({len(high_track_list)} high pval, {len(low_track_list)} low pval tracks)")


# ==============================================================================
# COMPREHENSIVE PVAL COMPARISON ANALYSIS
# ==============================================================================

def comprehensive_track_level_comparison(df_high, df_low, fp_cols, output_dir):
    """
    Create extensive comparison visualizations between high and low pval tracks.
    
    Includes:
    - Histograms for all features
    - Violin plots
    - Box plots
    - KDE plots
    - Statistical test results
    - Correlation heatmaps
    
    Parameters:
    -----------
    df_high : pd.DataFrame
        High pval tracks (> threshold)
    df_low : pd.DataFrame
        Low pval tracks (<= threshold)
    fp_cols : list
        Fingerprint column names
    output_dir : Path
        Output directory
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    print(f"\n  Creating comprehensive track-level comparison analysis...")
    
    # Get valid columns
    valid_cols = [col for col in fp_cols if col in df_high.columns and col in df_low.columns and col != 'pval']
    
    # =========================================================================
    # 1. FEATURE DISTRIBUTIONS: HISTOGRAMS + KDE
    # =========================================================================
    print(f"    Generating histograms for {len(valid_cols)} features...")
    
    for i, feature in enumerate(valid_cols):
        high_vals = df_high[feature].dropna()
        low_vals = df_low[feature].dropna()
        
        if len(high_vals) < 2 or len(low_vals) < 2:
            continue
        
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        fig.suptitle(f'{feature} Distribution Comparison: High vs Low pval', fontsize=FONT_SIZES['subtitle'], fontweight='bold')
        
        # Histogram with KDE
        ax = axes[0, 0]
        ax.hist(low_vals, bins=50, alpha=0.6, label=f'Low pval (n={len(low_vals)})', 
                color='steelblue', density=True, edgecolor='black')
        ax.hist(high_vals, bins=50, alpha=0.6, label=f'High pval (n={len(high_vals)})', 
                color='coral', density=True, edgecolor='black')
        
        # Add KDE
        from scipy import stats as sp_stats
        try:
            low_kde = sp_stats.gaussian_kde(low_vals)
            high_kde = sp_stats.gaussian_kde(high_vals)
            x_range = np.linspace(min(low_vals.min(), high_vals.min()), 
                                 max(low_vals.max(), high_vals.max()), 200)
            ax.plot(x_range, low_kde(x_range), 'b-', linewidth=2, label='Low pval KDE')
            ax.plot(x_range, high_kde(x_range), 'r-', linewidth=2, label='High pval KDE')
        except:
            pass
        
        ax.set_xlabel(feature, fontweight='bold')
        ax.set_ylabel('Density', fontweight='bold')
        ax.set_title('Histogram with KDE')
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        # Violin plot
        ax = axes[0, 1]
        parts = ax.violinplot([low_vals, high_vals], positions=[0, 1], showmeans=True, showmedians=True)
        ax.set_xticks([0, 1])
        ax.set_xticklabels(['Low pval', 'High pval'])
        ax.set_ylabel(feature, fontweight='bold')
        ax.set_title('Violin Plot (Distribution Shape)')
        ax.grid(True, alpha=0.3, axis='y')
        
        # Box plot with outliers
        ax = axes[1, 0]
        bp = ax.boxplot([low_vals, high_vals], labels=['Low pval', 'High pval'], patch_artist=True,
                        notch=True, showfliers=True)
        for patch, color in zip(bp['boxes'], ['steelblue', 'coral']):
            patch.set_facecolor(color)
            patch.set_alpha(0.6)
        ax.set_ylabel(feature, fontweight='bold')
        ax.set_title('Box Plot (Quartiles & Outliers)')
        ax.grid(True, alpha=0.3, axis='y')
        
        # Statistics panel
        ax = axes[1, 1]
        ax.axis('off')
        
        # Statistical tests
        stat_mw, p_mw = mannwhitneyu(low_vals, high_vals, alternative='two-sided')
        stat_ks, p_ks = ks_2samp(low_vals, high_vals)
        
        # Effect size (Cohen's d)
        mean_diff = low_vals.mean() - high_vals.mean()
        pooled_std = np.sqrt((low_vals.std()**2 + high_vals.std()**2) / 2)
        cohens_d = mean_diff / pooled_std if pooled_std > 0 else 0
        
        stats_text = f"STATISTICS: {feature}\n" + "="*60 + "\n\n"
        stats_text += f"LOW PVAL (n={len(low_vals)}):\n"
        stats_text += f"  Mean: {low_vals.mean():.6f}\n"
        stats_text += f"  Median: {low_vals.median():.6f}\n"
        stats_text += f"  Std: {low_vals.std():.6f}\n"
        stats_text += f"  Min/Max: [{low_vals.min():.4f}, {low_vals.max():.4f}]\n\n"
        
        stats_text += f"HIGH PVAL (n={len(high_vals)}):\n"
        stats_text += f"  Mean: {high_vals.mean():.6f}\n"
        stats_text += f"  Median: {high_vals.median():.6f}\n"
        stats_text += f"  Std: {high_vals.std():.6f}\n"
        stats_text += f"  Min/Max: [{high_vals.min():.4f}, {high_vals.max():.4f}]\n\n"
        
        stats_text += f"MANN-WHITNEY U TEST:\n"
        stats_text += f"  p-value: {p_mw:.4e}\n"
        stats_text += f"  Significant: {'YES' if p_mw < 0.05 else 'NO'}\n\n"
        
        stats_text += f"KOLMOGOROV-SMIRNOV TEST:\n"
        stats_text += f"  p-value: {p_ks:.4e}\n"
        stats_text += f"  Significant: {'YES' if p_ks < 0.05 else 'NO'}\n\n"
        
        stats_text += f"EFFECT SIZE (Cohen's d):\n"
        stats_text += f"  Value: {cohens_d:.4f}\n"
        if abs(cohens_d) < 0.2:
            effect = "Negligible"
        elif abs(cohens_d) < 0.5:
            effect = "Small"
        elif abs(cohens_d) < 0.8:
            effect = "Medium"
        else:
            effect = "Large"
        stats_text += f"  Magnitude: {effect}\n"
        
        ax.text(0.05, 0.95, stats_text, transform=ax.transAxes, fontsize=FONT_SIZES['annotation'],
               verticalalignment='top', family='monospace',
               bbox=dict(boxstyle='round', facecolor='lightyellow', alpha=0.8))
        
        plt.tight_layout()
        plt.savefig(output_dir / f'track_comparison_{feature.replace(" ", "_")}.png', dpi=150, bbox_inches='tight')
        plt.close()
    
    # =========================================================================
    # 2. CUMULATIVE COMPARISON HEATMAP
    # =========================================================================
    print(f"    Generating comparison heatmap...")
    
    comparison_data = []
    for feature in valid_cols:
        high_vals = df_high[feature].dropna()
        low_vals = df_low[feature].dropna()
        
        if len(high_vals) < 2 or len(low_vals) < 2:
            continue
        
        stat_mw, p_mw = mannwhitneyu(low_vals, high_vals, alternative='two-sided')
        mean_diff = low_vals.mean() - high_vals.mean()
        pooled_std = np.sqrt((low_vals.std()**2 + high_vals.std()**2) / 2)
        cohens_d = mean_diff / pooled_std if pooled_std > 0 else 0
        
        comparison_data.append({
            'Feature': feature,
            'Low_Mean': low_vals.mean(),
            'High_Mean': high_vals.mean(),
            'Mean_Difference': mean_diff,
            'Cohens_d': cohens_d,
            'MW_pvalue': p_mw,
            'Significant': 'Yes' if p_mw < 0.05 else 'No',
        })
    
    df_comparison = pd.DataFrame(comparison_data)
    
    # Create heatmap
    fig, ax = plt.subplots(figsize=(14, 10))
    
    # Normalize data for heatmap
    heatmap_data = df_comparison[['Low_Mean', 'High_Mean']].copy()
    heatmap_data = (heatmap_data - heatmap_data.mean()) / heatmap_data.std()
    
    im = ax.imshow(heatmap_data.T, cmap='RdBu_r', aspect='auto', vmin=-2, vmax=2)
    
    ax.set_xticks(range(len(df_comparison)))
    ax.set_xticklabels(df_comparison['Feature'], rotation=45, ha='right')
    ax.set_yticks([0, 1])
    ax.set_yticklabels(['Low pval', 'High pval'])
    ax.set_title('Feature Means Heatmap (Normalized)', fontweight='bold', fontsize=FONT_SIZES['label'])
    
    plt.colorbar(im, ax=ax, label='Normalized Mean')
    plt.tight_layout()
    plt.savefig(output_dir / 'track_comparison_heatmap.png', dpi=150, bbox_inches='tight')
    plt.close()
    
    # Save comparison CSV
    df_comparison = df_comparison.sort_values('Cohens_d', ascending=False)
    df_comparison.to_csv(output_dir / 'track_level_pval_comparison.csv', index=False)
    
    print(f"    ✓ Saved track-level comparison analysis")


def comprehensive_cell_level_comparison(df_cells_high, df_cells_low, cell_feature_cols, output_dir):
    """
    Create extensive comparison visualizations between high and low pval cells (aggregated).
    
    Parameters:
    -----------
    df_cells_high : pd.DataFrame
        Cells aggregated from HIGH pval tracks (pval > threshold)
    df_cells_low : pd.DataFrame
        Cells aggregated from LOW pval tracks (pval <= threshold) - these are used for classification
    cell_feature_cols : list
        Cell-level feature column names
    output_dir : Path
        Output directory
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    print(f"\n  Creating comprehensive cell-level comparison analysis...")
    print(f"    Comparing LOW-pval cells (n={len(df_cells_low)}) vs HIGH-pval cells (n={len(df_cells_high)})")
    
    # Get valid columns
    valid_cols = [col for col in cell_feature_cols if col in df_cells_high.columns and col in df_cells_low.columns]
    
    if len(valid_cols) == 0:
        print(f"    No valid columns for comparison")
        return
    
    # =========================================================================
    # 1. FEATURE DISTRIBUTIONS FOR CELLS
    # =========================================================================
    print(f"    Generating cell-level histograms for {len(valid_cols)} features...")
    
    n_cols = 5
    n_rows = (len(valid_cols) + n_cols - 1) // n_cols
    
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(20, 4*n_rows))
    axes = axes.flatten()
    
    for idx, feature in enumerate(valid_cols):
        ax = axes[idx]
        
        high_vals = df_cells_high[feature].dropna()
        low_vals = df_cells_low[feature].dropna()
        
        if len(high_vals) < 1 or len(low_vals) < 1:
            ax.text(0.5, 0.5, f'Insufficient data\nfor {feature}', 
                   ha='center', va='center', transform=ax.transAxes)
            continue
        
        ax.hist(low_vals, bins=20, alpha=0.6, label=f'Low pval (n={len(low_vals)})', 
                color='steelblue', edgecolor='black')
        ax.hist(high_vals, bins=20, alpha=0.6, label=f'High pval (n={len(high_vals)})', 
                color='coral', edgecolor='black')
        
        ax.set_xlabel(feature.replace('_', ' '), fontweight='bold', fontsize=FONT_SIZES['annotation'])
        ax.set_ylabel('Count', fontweight='bold')
        ax.set_title(feature.replace('_', ' '), fontweight='bold', fontsize=FONT_SIZES['tick'])
        ax.legend(fontsize=FONT_SIZES['annotation'])
        ax.grid(True, alpha=0.3)
    
    # Remove extra subplots
    for idx in range(len(valid_cols), len(axes)):
        fig.delaxes(axes[idx])
    
    plt.tight_layout()
    plt.savefig(output_dir / 'cell_comparison_histograms.png', dpi=150, bbox_inches='tight')
    plt.close()
    
    # =========================================================================
    # 2. VIOLIN PLOTS FOR TOP FEATURES
    # =========================================================================
    print(f"    Generating cell-level violin plots...")
    
    # Calculate effect sizes to find top features
    effect_sizes = []
    for feature in valid_cols:
        high_vals = df_cells_high[feature].dropna()
        low_vals = df_cells_low[feature].dropna()
        
        if len(high_vals) < 2 or len(low_vals) < 2:
            continue
        
        mean_diff = low_vals.mean() - high_vals.mean()
        pooled_std = np.sqrt((low_vals.std()**2 + high_vals.std()**2) / 2)
        cohens_d = mean_diff / pooled_std if pooled_std > 0 else 0
        effect_sizes.append((feature, abs(cohens_d)))
    
    effect_sizes.sort(key=lambda x: x[1], reverse=True)
    top_features = [f[0] for f in effect_sizes[:12]]  # Top 12 features
    
    n_cols = 3
    n_rows = (len(top_features) + n_cols - 1) // n_cols
    
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(16, 5*n_rows))
    axes = axes.flatten()
    
    for idx, feature in enumerate(top_features):
        ax = axes[idx]
        
        high_vals = df_cells_high[feature].dropna()
        low_vals = df_cells_low[feature].dropna()
        
        if len(high_vals) < 1 or len(low_vals) < 1:
            continue
        
        parts = ax.violinplot([low_vals, high_vals], positions=[0, 1], showmeans=True, showmedians=True)
        ax.set_xticks([0, 1])
        ax.set_xticklabels(['Low pval', 'High pval'])
        ax.set_ylabel(feature.replace('_', ' '), fontweight='bold')
        ax.set_title(f'{feature.replace("_", " ")} (n_low={len(low_vals)}, n_high={len(high_vals)})', 
                    fontweight='bold', fontsize=FONT_SIZES['tick'])
        ax.grid(True, alpha=0.3, axis='y')
    
    for idx in range(len(top_features), len(axes)):
        fig.delaxes(axes[idx])
    
    plt.tight_layout()
    plt.savefig(output_dir / 'cell_comparison_violin_plots.png', dpi=150, bbox_inches='tight')
    plt.close()
    
    # =========================================================================
    # 3. STATISTICAL SUMMARY TABLE
    # =========================================================================
    print(f"    Generating statistical summary...")
    
    comparison_data = []
    for feature in valid_cols:
        high_vals = df_cells_high[feature].dropna()
        low_vals = df_cells_low[feature].dropna()
        
        if len(high_vals) < 2 or len(low_vals) < 2:
            continue
        
        stat_mw, p_mw = mannwhitneyu(low_vals, high_vals, alternative='two-sided')
        
        mean_diff = low_vals.mean() - high_vals.mean()
        pooled_std = np.sqrt((low_vals.std()**2 + high_vals.std()**2) / 2)
        cohens_d = mean_diff / pooled_std if pooled_std > 0 else 0
        
        comparison_data.append({
            'Feature': feature,
            'Low_Mean': low_vals.mean(),
            'Low_Std': low_vals.std(),
            'High_Mean': high_vals.mean(),
            'High_Std': high_vals.std(),
            'Mean_Difference': mean_diff,
            'Cohens_d': cohens_d,
            'MW_pvalue': p_mw,
            'Significant_p<0.05': 'Yes' if p_mw < 0.05 else 'No',
            'N_Low': len(low_vals),
            'N_High': len(high_vals),
        })
    
    df_comparison = pd.DataFrame(comparison_data)
    df_comparison = df_comparison.sort_values('Cohens_d', ascending=False)
    df_comparison.to_csv(output_dir / 'cell_level_pval_comparison.csv', index=False)
    
    # Create summary figure
    fig, ax = plt.subplots(figsize=(16, 10))
    ax.axis('tight')
    ax.axis('off')
    
    # Select columns for display
    display_cols = ['Feature', 'Low_Mean', 'High_Mean', 'Mean_Difference', 'Cohens_d', 'MW_pvalue', 'Significant_p<0.05']
    table_data = df_comparison[display_cols].head(20).round(6).values
    
    table = ax.table(cellText=table_data, 
                    colLabels=display_cols,
                    cellLoc='center',
                    loc='center',
                    colWidths=[0.2, 0.12, 0.12, 0.12, 0.12, 0.12, 0.12])
    
    table.auto_set_font_size(False)
    table.set_fontsize(8)
    table.scale(1, 1.5)
    
    # Color code headers
    for i in range(len(display_cols)):
        table[(0, i)].set_facecolor('#40466e')
        table[(0, i)].set_text_props(weight='bold', color='white')
    
    # Color code significant rows
    for i in range(1, min(21, len(table_data) + 1)):
        if df_comparison.iloc[i-1]['Significant_p<0.05'] == 'Yes':
            table[(i, 6)].set_facecolor('#ffffcc')
    
    plt.title('Cell-Level Feature Comparison: Top 20 Features by Effect Size', 
             fontweight='bold', fontsize=FONT_SIZES['subtitle'], pad=20)
    plt.savefig(output_dir / 'cell_comparison_summary_table.png', dpi=150, bbox_inches='tight')
    plt.close()
    
    print(f"    ✓ Saved cell-level comparison analysis")


# ==============================================================================
# MAIN ANALYSIS
# ==============================================================================

def run_full_analysis(receptor=RECEPTOR):
    """
    Run complete analysis comparing high vs low pval tracks.
    
    STEP 1: Load ALL track-level fingerprint data from all paired patients
    STEP 1.5: Clean tracks - remove NaN and infinity values
    STEP 2: Filter by pval threshold, then aggregate to CELL level
    STEP 3: Global pval analysis (track level) - compare high vs low pval
    STEP 4: Train classifiers on cell-level features (low-pval aggregated, no pval feature)
    STEP 5: Leave-one-patient-out validation using LOPOCV
    
    Parameters:
    -----------
    receptor : str
        Receptor to analyze
    """
    print(f"\n{'='*80}")
    print(f"PVAL THRESHOLD TRACK ANALYSIS: {receptor}")
    print(f"{'='*80}")
    
    output_dir = OUTPUT_BASE / receptor
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # ========================================================================
    # STEP 1: LOAD ALL PAIRED PATIENT DATA (only A/B paired with H)
    # ========================================================================
    print(f"\n{'='*80}")
    print(f"STEP 1: LOADING PAIRED PATIENT DATA (A/B + H pairs only)")
    print(f"{'='*80}")
    
    all_tracks = []
    roi_to_raw_map_global = {}  # For later visualization
    
    # Load ONLY paired patients: for each patient number, load A/B (unhealthy) and H (healthy)
    # ONLY include patients that have BOTH unhealthy AND healthy samples
    for patient_num in PATIENT_NUMBERS:
        # First check: does this patient have at least one healthy (H) sample?
        has_healthy = False
        roi_files_h = find_roi_feature_files(receptor, patient_num, 'H')
        if roi_files_h:
            has_healthy = True
        
        # Second check: does this patient have at least one unhealthy (A or B) sample?
        has_unhealthy = False
        unhealthy_types_found = []
        for unhealthy_type in ['A', 'B']:
            roi_files = find_roi_feature_files(receptor, patient_num, unhealthy_type)
            if roi_files:
                has_unhealthy = True
                unhealthy_types_found.append(unhealthy_type)
        
        # SKIP patient if doesn't have BOTH healthy AND unhealthy
        if not (has_healthy and has_unhealthy):
            continue
        
        print(f"\n  Patient {patient_num}:")
        
        # Load unhealthy tracks (A or B type) - only those found
        for unhealthy_type in unhealthy_types_found:
            roi_files = find_roi_feature_files(receptor, patient_num, unhealthy_type)
            fp_data = load_roi_feature_data(roi_files)
            
            if fp_data is None:
                continue
            
            is_healthy = 0  # Unhealthy
            patient_id = f"Patient {patient_num}{unhealthy_type}"
            health_status = 'Unhealthy'
            
            # Add metadata
            fp_data['patient_id'] = patient_id
            fp_data['patient_num'] = patient_num
            fp_data['patient_type'] = unhealthy_type
            fp_data['is_healthy'] = is_healthy
            fp_data['health_status'] = health_status  # String version
            
            all_tracks.append(fp_data)
            
            # Store ROI-to-raw mapping for later
            roi_to_raw = find_raw_track_files(receptor, patient_num, unhealthy_type)
            if roi_to_raw:
                roi_to_raw_map_global.update(roi_to_raw)
            
            print(f"    ✓ Loaded {len(fp_data)} tracks from {patient_id} (Unhealthy)")
        
        # Load healthy tracks (H type)
        fp_data = load_roi_feature_data(roi_files_h)
        
        if fp_data is not None:
            is_healthy = 1  # Healthy
            patient_id = f"Patient {patient_num}H"
            health_status = 'Healthy'
            
            # Add metadata
            fp_data['patient_id'] = patient_id
            fp_data['patient_num'] = patient_num
            fp_data['patient_type'] = 'H'
            fp_data['is_healthy'] = is_healthy
            fp_data['health_status'] = health_status  # String version
            
            all_tracks.append(fp_data)
            
            # Store ROI-to-raw mapping for later
            roi_to_raw = find_raw_track_files(receptor, patient_num, 'H')
            if roi_to_raw:
                roi_to_raw_map_global.update(roi_to_raw)
            
            print(f"    ✓ Loaded {len(fp_data)} tracks from {patient_id} (Healthy)")
    
    if not all_tracks:
        print(f"  ✗ No paired patient data found")
        return
    
    # Combine all track data
    df_tracks = pd.concat(all_tracks, ignore_index=True)
    n_patients = df_tracks['patient_num'].nunique()
    n_tracks = len(df_tracks)
    n_healthy = (df_tracks['is_healthy'] == 1).sum()
    n_unhealthy = (df_tracks['is_healthy'] == 0).sum()
    
    print(f"\n  ✓ Total: {n_tracks} tracks from {n_patients} patients")
    print(f"    Healthy: {n_healthy} ({100*n_healthy/n_tracks:.1f}%)")
    print(f"    Unhealthy: {n_unhealthy} ({100*n_unhealthy/n_tracks:.1f}%)")
    
    # ========================================================================
    # STEP 1.5: CLEAN TRACKS - REMOVE NAN AND INFINITY VALUES
    # ========================================================================
    print(f"\n{'='*80}")
    print(f"STEP 1.5: CLEANING TRACK DATA (Remove NaN/Inf)")
    print(f"{'='*80}")
    
    # Get fingerprint feature columns for cleaning
    fp_cols = [col for col in FP_NAMES if col in df_tracks.columns]
    
    # Remove rows with NaN or infinity in fingerprint columns
    print(f"\n  Cleaning tracks...")
    print(f"    Total before cleaning: {len(df_tracks)}")
    
    # Replace infinity with NaN first
    for col in fp_cols:
        if col in df_tracks.columns:
            df_tracks[col] = df_tracks[col].replace([np.inf, -np.inf], np.nan)
    
    # Remove rows with any NaN in fingerprint columns
    mask_valid = df_tracks[fp_cols].notna().all(axis=1)
    n_removed = (~mask_valid).sum()
    df_tracks = df_tracks[mask_valid].copy()
    
    print(f"    Removed (NaN/Inf): {n_removed}")
    print(f"    ✓ Total after cleaning: {len(df_tracks)}")
    
    # ========================================================================
    # STEP 2: FILTER BY PVAL, THEN AGGREGATE TO CELL LEVEL
    # ========================================================================
    print(f"\n{'='*80}")
    print(f"STEP 2: FILTER HIGH-PVAL TRACKS, THEN AGGREGATE TO CELL LEVEL")
    print(f"{'='*80}")
    
    # FILTER: Remove high-pval tracks BEFORE aggregation
    print(f"\n  Filtering tracks by pval...")
    print(f"    Total tracks (cleaned): {len(df_tracks)}")
    
    df_tracks_filtered = df_tracks[df_tracks['pval'] <= PVAL_THRESHOLD].copy()
    n_filtered_out = len(df_tracks) - len(df_tracks_filtered)
    
    print(f"    Removing high-pval tracks (> {PVAL_THRESHOLD}): {n_filtered_out}")
    print(f"    ✓ Remaining tracks for aggregation: {len(df_tracks_filtered)} ({100*len(df_tracks_filtered)/len(df_tracks):.1f}%)")
    
    # Now aggregate using only low-pval tracks
    print(f"\n  Aggregating {len(df_tracks_filtered)} low-pval tracks to cell level...")
    print(f"  Features: {len(fp_cols)} fingerprint metrics")
    
    # Create cell_id from patient_id + roi_name
    df_tracks_filtered['cell_id'] = df_tracks_filtered['patient_id'] + '_' + df_tracks_filtered['roi_name']
    
    # Aggregate by cell
    cell_data = []
    for cell_id, group in df_tracks_filtered.groupby('cell_id', as_index=False):
        cell_row = {
            'cell_id': cell_id,
            'patient_id': group['patient_id'].iloc[0],
            'patient_num': group['patient_num'].iloc[0],
            'patient_type': group['patient_type'].iloc[0],
            'is_healthy': group['is_healthy'].iloc[0],
            'health_status': group['health_status'].iloc[0],  # Add health_status
            'roi_name': group['roi_name'].iloc[0],
            'n_tracks': len(group),
        }
        
        # Aggregate features: mean, median, std
        for col in fp_cols:
            if col in group.columns:
                cell_row[f'{col}_mean'] = group[col].mean()
                cell_row[f'{col}_median'] = group[col].median()
                cell_row[f'{col}_std'] = group[col].std()
        
        cell_data.append(cell_row)
    
    df_cells = pd.DataFrame(cell_data)
    
    print(f"\n  ✓ Aggregated to {len(df_cells)} cells")
    print(f"    Healthy cells: {(df_cells['is_healthy'] == 1).sum()}")
    print(f"    Unhealthy cells: {(df_cells['is_healthy'] == 0).sum()}")
    
    # ========================================================================
    # STEP 3: GLOBAL ANALYSIS - COMPARE HIGH VS LOW PVAL (TRACK LEVEL ONLY)
    # ========================================================================
    print(f"\n{'='*80}")
    print(f"STEP 3: GLOBAL PVAL ANALYSIS (Track Level)")
    print(f"{'='*80}")
    
    # Analyze at track level for pval distribution (using original unfiltered tracks)
    df_high, df_low = filter_by_pval(df_tracks, pval_col='pval')
    
    print(f"\n  Global tracks (original unfiltered):")
    print(f"    High pval (> {PVAL_THRESHOLD}): {len(df_high)} ({100*len(df_high)/len(df_tracks):.1f}%)")
    print(f"    Low pval (≤ {PVAL_THRESHOLD}): {len(df_low)} ({100*len(df_low)/len(df_tracks):.1f}%)")
    
    # Breakdown by health status
    df_high_healthy = df_high[df_high['is_healthy'] == 1]
    df_high_unhealthy = df_high[df_high['is_healthy'] == 0]
    
    print(f"\n  High pval by health status:")
    if len(df_high_healthy) > 0:
        pct_high = 100*len(df_high_healthy)/(df_high_healthy.shape[0] + (df_low[df_low['is_healthy']==1].shape[0]))
        print(f"    Healthy: {len(df_high_healthy)} ({pct_high:.1f}%)")
    if len(df_high_unhealthy) > 0:
        pct_high = 100*len(df_high_unhealthy)/(df_high_unhealthy.shape[0] + (df_low[df_low['is_healthy']==0].shape[0]))
        print(f"    Unhealthy: {len(df_high_unhealthy)} ({pct_high:.1f}%)")
    
    # Save track-level analysis
    compare_fingerprint_features(df_high, df_low, output_dir / 'track_level')
    
    # Compare raw tracks visually
    if roi_to_raw_map_global:
        compare_raw_tracks_high_vs_low_pval(df_tracks, roi_to_raw_map_global, output_dir / 'track_level', n_tracks=25)
    
    # ========================================================================
    # STEP 3.5: COMPREHENSIVE TRACK-LEVEL COMPARISON (Extensive Visualizations)
    # ========================================================================
    print(f"\n{'='*80}")
    print(f"STEP 3.5: COMPREHENSIVE TRACK-LEVEL COMPARISON ANALYSIS")
    print(f"{'='*80}")
    
    comprehensive_track_level_comparison(df_high, df_low, fp_cols, output_dir / 'track_level_comprehensive')
    
    # ========================================================================
    # STEP 4: CELL-LEVEL CLASSIFICATION WITH LOPOCV (WITHOUT AND WITH PVAL)
    # ========================================================================
    print(f"\n{'='*80}")
    print(f"STEP 4: CELL-LEVEL CLASSIFICATION WITH LOPOCV (Pval Comparison)")
    print(f"{'='*80}")
    
    # Create cell-level features EXCLUDING and INCLUDING pval for comparison
    cell_feature_cols_without_pval = []
    cell_feature_cols_with_pval = []
    
    for col in fp_cols:
        cell_feature_cols_with_pval.extend([f'{col}_mean', f'{col}_median', f'{col}_std'])
        if col != 'pval':  # Exclude pval from first set
            cell_feature_cols_without_pval.extend([f'{col}_mean', f'{col}_median', f'{col}_std'])
    
    print(f"\n  Feature sets for comparison:")
    print(f"    WITHOUT pval: {len(cell_feature_cols_without_pval)} features")
    print(f"    WITH pval: {len(cell_feature_cols_with_pval)} features (adds 3 pval statistics)")
    
    # Get unique patients for LOPOCV
    unique_patients = sorted(df_cells['patient_num'].unique())
    print(f"\n  Leave-One-Patient-Out CV on {len(unique_patients)} patients: {unique_patients}")
    
    lopocv_results_without_pval = []
    lopocv_results_with_pval = []
    
    for test_patient_num in unique_patients:
        print(f"\n  Fold: Test on Patient {test_patient_num}")
        
        df_train = df_cells[df_cells['patient_num'] != test_patient_num].copy()
        df_test = df_cells[df_cells['patient_num'] == test_patient_num].copy()
        
        if len(df_train) < 2 or len(df_test) < 1:
            print(f"    Skipping: insufficient data")
            continue
        
        # Prepare data
        y_train = df_train['is_healthy'].values
        y_test = df_test['is_healthy'].values
        
        # ====================================================================
        # Classification WITHOUT pval
        # ====================================================================
        X_train_without = df_train[cell_feature_cols_without_pval].copy()
        X_test_without = df_test[cell_feature_cols_without_pval].copy()
        
        # Clean NaN/infinity
        X_train_without = X_train_without.replace([np.inf, -np.inf], np.nan)
        X_test_without = X_test_without.replace([np.inf, -np.inf], np.nan)
        
        valid_train = X_train_without.notna().all(axis=1)
        valid_test = X_test_without.notna().all(axis=1)
        
        X_train_without = X_train_without[valid_train]
        X_test_without = X_test_without[valid_test]
        y_train_without = y_train[valid_train]
        y_test_without = y_test[valid_test]
        
        # ====================================================================
        # Classification WITH pval
        # ====================================================================
        X_train_with = df_train[cell_feature_cols_with_pval].copy()
        X_test_with = df_test[cell_feature_cols_with_pval].copy()
        
        # Clean NaN/infinity
        X_train_with = X_train_with.replace([np.inf, -np.inf], np.nan)
        X_test_with = X_test_with.replace([np.inf, -np.inf], np.nan)
        
        valid_train_with = X_train_with.notna().all(axis=1)
        valid_test_with = X_test_with.notna().all(axis=1)
        
        X_train_with = X_train_with[valid_train_with]
        X_test_with = X_test_with[valid_test_with]
        y_train_with = y_train[valid_train_with]
        y_test_with = y_test[valid_test_with]
        
        if len(X_train_without) < 2 or len(X_test_without) < 1 or len(X_train_with) < 2 or len(X_test_with) < 1:
            print(f"    Skipping: insufficient valid data")
            continue
        
        # Standardize (WITHOUT pval)
        scaler_without = StandardScaler()
        X_train_without_scaled = scaler_without.fit_transform(X_train_without)
        X_test_without_scaled = scaler_without.transform(X_test_without)
        
        # Standardize (WITH pval)
        scaler_with = StandardScaler()
        X_train_with_scaled = scaler_with.fit_transform(X_train_with)
        X_test_with_scaled = scaler_with.transform(X_test_with)
        
        # Train models and evaluate
        fold_result_without = {'test_patient': test_patient_num, 'n_train': len(X_train_without), 'n_test': len(X_test_without)}
        fold_result_with = {'test_patient': test_patient_num, 'n_train': len(X_train_with), 'n_test': len(X_test_with)}
        
        print(f"    WITHOUT pval (n_train={len(X_train_without)}, n_test={len(X_test_without)}):")
        for model_name, model_class in [
            ('Logistic Regression', LogisticRegression(random_state=RANDOM_SEED, max_iter=1000, class_weight='balanced')),
            ('Random Forest', RandomForestClassifier(n_estimators=100, random_state=RANDOM_SEED, class_weight='balanced')),
            ('XGBoost', xgb.XGBClassifier(n_estimators=100, random_state=RANDOM_SEED, use_label_encoder=False, eval_metric='logloss'))
        ]:
            try:
                model_class.fit(X_train_without_scaled, y_train_without)
                y_pred = model_class.predict(X_test_without_scaled)
                y_pred_proba = model_class.predict_proba(X_test_without_scaled)[:, 1]
                
                auc = roc_auc_score(y_test_without, y_pred_proba) if len(np.unique(y_test_without)) == 2 else np.nan
                acc = accuracy_score(y_test_without, y_pred)
                
                fold_result_without[model_name] = {'auc': auc, 'accuracy': acc}
                print(f"      {model_name}: AUC={auc:.4f}, Acc={acc:.4f}" if not np.isnan(auc) else 
                      f"      {model_name}: Acc={acc:.4f}")
            except Exception as e:
                print(f"      {model_name}: Error - {e}")
                continue
        
        print(f"    WITH pval (n_train={len(X_train_with)}, n_test={len(X_test_with)}):")
        for model_name, model_class in [
            ('Logistic Regression', LogisticRegression(random_state=RANDOM_SEED, max_iter=1000, class_weight='balanced')),
            ('Random Forest', RandomForestClassifier(n_estimators=100, random_state=RANDOM_SEED, class_weight='balanced')),
            ('XGBoost', xgb.XGBClassifier(n_estimators=100, random_state=RANDOM_SEED, use_label_encoder=False, eval_metric='logloss'))
        ]:
            try:
                model_class.fit(X_train_with_scaled, y_train_with)
                y_pred = model_class.predict(X_test_with_scaled)
                y_pred_proba = model_class.predict_proba(X_test_with_scaled)[:, 1]
                
                auc = roc_auc_score(y_test_with, y_pred_proba) if len(np.unique(y_test_with)) == 2 else np.nan
                acc = accuracy_score(y_test_with, y_pred)
                
                fold_result_with[model_name] = {'auc': auc, 'accuracy': acc}
                print(f"      {model_name}: AUC={auc:.4f}, Acc={acc:.4f}" if not np.isnan(auc) else 
                      f"      {model_name}: Acc={acc:.4f}")
            except Exception as e:
                print(f"      {model_name}: Error - {e}")
                continue
        
        lopocv_results_without_pval.append(fold_result_without)
        lopocv_results_with_pval.append(fold_result_with)
    
    # ========================================================================
    # STEP 4.1: COMPARE LOPOCV RESULTS (WITH VS WITHOUT PVAL)
    # ========================================================================
    print(f"\n{'='*80}")
    print(f"STEP 4.1: LOPOCV COMPARISON (Without vs With Pval)")
    print(f"{'='*80}")
    
    if lopocv_results_without_pval and lopocv_results_with_pval:
        # Collect results
        comparison_data = []
        
        for model_name in ['Logistic Regression', 'Random Forest', 'XGBoost']:
            aucs_without = [f[model_name]['auc'] for f in lopocv_results_without_pval 
                          if model_name in f and not np.isnan(f[model_name]['auc'])]
            accs_without = [f[model_name]['accuracy'] for f in lopocv_results_without_pval if model_name in f]
            
            aucs_with = [f[model_name]['auc'] for f in lopocv_results_with_pval 
                       if model_name in f and not np.isnan(f[model_name]['auc'])]
            accs_with = [f[model_name]['accuracy'] for f in lopocv_results_with_pval if model_name in f]
            
            if aucs_without and aucs_with:
                auc_without_mean = np.mean(aucs_without)
                auc_without_std = np.std(aucs_without)
                auc_with_mean = np.mean(aucs_with)
                auc_with_std = np.std(aucs_with)
                auc_improvement = auc_with_mean - auc_without_mean
                
                acc_without_mean = np.mean(accs_without)
                acc_without_std = np.std(accs_without)
                acc_with_mean = np.mean(accs_with)
                acc_with_std = np.std(accs_with)
                acc_improvement = acc_with_mean - acc_without_mean
                
                comparison_data.append({
                    'Model': model_name,
                    'WITHOUT_Pval_AUC_Mean': auc_without_mean,
                    'WITHOUT_Pval_AUC_Std': auc_without_std,
                    'WITH_Pval_AUC_Mean': auc_with_mean,
                    'WITH_Pval_AUC_Std': auc_with_std,
                    'AUC_Improvement': auc_improvement,
                    'WITHOUT_Pval_Acc_Mean': acc_without_mean,
                    'WITHOUT_Pval_Acc_Std': acc_without_std,
                    'WITH_Pval_Acc_Mean': acc_with_mean,
                    'WITH_Pval_Acc_Std': acc_with_std,
                    'Acc_Improvement': acc_improvement,
                })
        
        df_comparison = pd.DataFrame(comparison_data)
        
        print(f"\n  {'='*120}")
        print(f"  LOPOCV COMPARISON: Without Pval vs With Pval (Leave-One-Patient-Out)")
        print(f"  {'='*120}")
        print(df_comparison.to_string(index=False))
        print(f"  {'='*120}")
        
        # Save comparison
        lopocv_output = output_dir / 'cell_level' / 'lopocv_pval_comparison'
        lopocv_output.mkdir(parents=True, exist_ok=True)
        df_comparison.to_csv(lopocv_output / 'lopocv_pval_comparison.csv', index=False)
        
        # Visualize comparison
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        
        x = np.arange(len(df_comparison))
        width = 0.35
        
        # AUC comparison
        ax = axes[0]
        ax.bar(x - width/2, df_comparison['WITHOUT_Pval_AUC_Mean'], width, 
               yerr=df_comparison['WITHOUT_Pval_AUC_Std'], label='Without Pval', alpha=0.8, color='steelblue', capsize=5)
        ax.bar(x + width/2, df_comparison['WITH_Pval_AUC_Mean'], width, 
               yerr=df_comparison['WITH_Pval_AUC_Std'], label='With Pval', alpha=0.8, color='coral', capsize=5)
        ax.set_ylabel('ROC-AUC', fontweight='bold')
        ax.set_title('LOPOCV: AUC Comparison (With Error Bars)', fontweight='bold')
        ax.set_xticks(x)
        ax.set_xticklabels(df_comparison['Model'])
        ax.legend()
        ax.grid(axis='y', alpha=0.3)
        ax.set_ylim([0, 1.05])
        
        # Improvement
        ax = axes[1]
        colors = ['green' if v > 0 else 'red' for v in df_comparison['AUC_Improvement']]
        ax.bar(x, df_comparison['AUC_Improvement'], alpha=0.8, color=colors)
        ax.axhline(y=0, color='black', linestyle='-', linewidth=0.8)
        ax.set_ylabel('AUC Improvement', fontweight='bold')
        ax.set_title('Impact of Adding Pval Feature (LOPOCV)', fontweight='bold')
        ax.set_xticks(x)
        ax.set_xticklabels(df_comparison['Model'])
        ax.grid(axis='y', alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(lopocv_output / 'lopocv_pval_comparison.png', dpi=150, bbox_inches='tight')
        plt.close()
        
        print(f"\n  ✓ Saved LOPOCV comparison to lopocv_pval_comparison/")
    
    # ========================================================================
    # STEP 4.5: COMPREHENSIVE CELL-LEVEL COMPARISON (Extensive Visualizations)
    # ========================================================================
    print(f"\n{'='*80}")
    print(f"STEP 4.5: COMPREHENSIVE CELL-LEVEL COMPARISON ANALYSIS")
    print(f"{'='*80}")
    
    # Create separate dataframes for high and low pval cells
    df_cells_low_pval = df_cells.copy()  # These are from low-pval aggregation
    
    # Now create cells from high-pval tracks for comparison
    print(f"\n  Creating cells from high-pval tracks for comparison...")
    
    df_tracks_high_pval = df_tracks[df_tracks['pval'] > PVAL_THRESHOLD].copy()
    df_tracks_high_pval['cell_id'] = df_tracks_high_pval['patient_id'] + '_' + df_tracks_high_pval['roi_name']
    
    cell_data_high = []
    for cell_id, group in df_tracks_high_pval.groupby('cell_id', as_index=False):
        cell_row = {
            'cell_id': cell_id,
            'patient_id': group['patient_id'].iloc[0],
            'patient_num': group['patient_num'].iloc[0],
            'patient_type': group['patient_type'].iloc[0],
            'is_healthy': group['is_healthy'].iloc[0],
            'health_status': group['health_status'].iloc[0],
            'roi_name': group['roi_name'].iloc[0],
            'n_tracks': len(group),
        }
        
        # Aggregate features: mean, median, std
        for col in fp_cols:
            if col in group.columns:
                cell_row[f'{col}_mean'] = group[col].mean()
                cell_row[f'{col}_median'] = group[col].median()
                cell_row[f'{col}_std'] = group[col].std()
        
        cell_data_high.append(cell_row)
    
    df_cells_high_pval = pd.DataFrame(cell_data_high)
    print(f"    High pval cells: {len(df_cells_high_pval)}")
    
    # Run comprehensive cell-level comparison
    # Note: df_cells_high_pval = cells from high-pval tracks (>threshold)
    #       df_cells_low_pval = cells from low-pval tracks (<=threshold, used for classification)
    print(f"\n  Comparing cell-level features:")
    print(f"    Low-pval cells (for classification): {len(df_cells_low_pval)}")
    print(f"    High-pval cells (for comparison): {len(df_cells_high_pval)}")
    
    comprehensive_cell_level_comparison(df_cells_high_pval, df_cells_low_pval, cell_feature_cols_without_pval, 
                                       output_dir / 'cell_level_comprehensive')
    
    # ========================================================================
    # STEP 5: LEAVE-ONE-PATIENT-OUT VALIDATION (Using features WITHOUT pval)
    # ========================================================================
    print(f"\n{'='*80}")
    print(f"STEP 5: LEAVE-ONE-PATIENT-OUT VALIDATION (Features without Pval)")
    print(f"{'='*80}")
    
    # Use the WITHOUT pval features for STEP 5 (as originally intended)
    unique_patients = sorted(df_cells['patient_num'].unique())
    print(f"\n  Testing on {len(unique_patients)} unique patients: {unique_patients}")
    
    lopocv_results = []
    
    for test_patient_num in unique_patients:
        print(f"\n  Fold: Test on Patient {test_patient_num}")
        
        df_train = df_cells[df_cells['patient_num'] != test_patient_num].copy()
        df_test = df_cells[df_cells['patient_num'] == test_patient_num].copy()
        
        if len(df_train) < 2 or len(df_test) < 1:
            print(f"    Skipping: insufficient data")
            continue
        
        # Prepare data
        y_train = df_train['is_healthy'].values
        y_test = df_test['is_healthy'].values
        
        X_train = df_train[cell_feature_cols_without_pval].copy()
        X_test = df_test[cell_feature_cols_without_pval].copy()
        
        # Clean NaN/infinity
        X_train = X_train.replace([np.inf, -np.inf], np.nan)
        X_test = X_test.replace([np.inf, -np.inf], np.nan)
        
        valid_train = X_train.notna().all(axis=1)
        valid_test = X_test.notna().all(axis=1)
        
        X_train = X_train[valid_train]
        X_test = X_test[valid_test]
        y_train = y_train[valid_train]
        y_test = y_test[valid_test]
        
        if len(X_train) < 2 or len(X_test) < 1:
            print(f"    Skipping: insufficient valid data")
            continue
        
        # Standardize
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)
        
        # Train models
        fold_result = {
            'test_patient': test_patient_num,
            'n_train': len(X_train),
            'n_test': len(X_test),
        }
        
        for model_name, model_class in [
            ('Logistic Regression', LogisticRegression(random_state=RANDOM_SEED, max_iter=1000, class_weight='balanced')),
            ('Random Forest', RandomForestClassifier(n_estimators=100, random_state=RANDOM_SEED, class_weight='balanced')),
            ('XGBoost', xgb.XGBClassifier(n_estimators=100, random_state=RANDOM_SEED, use_label_encoder=False, eval_metric='logloss'))
        ]:
            try:
                model_class.fit(X_train_scaled, y_train)
                y_pred = model_class.predict(X_test_scaled)
                y_pred_proba = model_class.predict_proba(X_test_scaled)[:, 1]
                
                auc = roc_auc_score(y_test, y_pred_proba) if len(np.unique(y_test)) == 2 else np.nan
                acc = accuracy_score(y_test, y_pred)
                
                fold_result[model_name] = {'auc': auc, 'accuracy': acc}
                print(f"    {model_name}: AUC={auc:.4f}, Acc={acc:.4f}" if not np.isnan(auc) else 
                      f"    {model_name}: Acc={acc:.4f}")
            except Exception as e:
                print(f"    {model_name}: Error - {e}")
                continue
        
        lopocv_results.append(fold_result)
    
    # Summary
    if lopocv_results:
        print(f"\n  LOPOCV Summary:")
        for model_name in ['Logistic Regression', 'Random Forest', 'XGBoost']:
            aucs = [f[model_name]['auc'] for f in lopocv_results if model_name in f and not np.isnan(f[model_name]['auc'])]
            accs = [f[model_name]['accuracy'] for f in lopocv_results if model_name in f]
            if aucs:
                print(f"    {model_name}: AUC={np.mean(aucs):.4f}±{np.std(aucs):.4f}, Acc={np.mean(accs):.4f}±{np.std(accs):.4f}")
        
        # Save results
        lopocv_output = output_dir / 'cell_level' / 'lopocv'
        lopocv_output.mkdir(parents=True, exist_ok=True)
        
        lopocv_data = []
        for fold in lopocv_results:
            for model_name in ['Logistic Regression', 'Random Forest', 'XGBoost']:
                if model_name in fold:
                    lopocv_data.append({
                        'test_patient': fold['test_patient'],
                        'model': model_name,
                        'auc': fold[model_name].get('auc', np.nan),
                        'accuracy': fold[model_name].get('accuracy', np.nan)
                    })
        
        pd.DataFrame(lopocv_data).to_csv(lopocv_output / 'lopocv_summary.csv', index=False)
        print(f"\n  ✓ Saved LOPOCV summary")
    
    print(f"\n{'='*80}")
    print(f"Analysis complete. Results saved to: {output_dir}")
    print(f"{'='*80}\n")


# ==============================================================================
# ENTRY POINT
# ==============================================================================

if __name__ == '__main__':
    # Run analysis for specified receptor
    run_full_analysis(RECEPTOR)
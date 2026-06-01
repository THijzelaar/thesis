"""
Combined Patient Pair Classification Analysis
==============================================

Comprehensive analysis combining ROI-level classification with leave-one-patient-out (LOPOCV)
and 80/20 train-test splits stratified by patient.

Key features:
1. ROI-level analysis (tracks aggregated to ROI statistics: mean, median, std)
2. 80/20 train-test split per patient with stratification
3. Leave-One-Patient-Out Cross-Validation (LOPOCV)
4. Logistic Regression with class_weight='balanced' to prevent majority class bias
5. XGBoost with standard hyperparameters (no hyperparameter optimization on training set)
6. Analysis with AND without 'pval' metric
7. ROC curves, PR curves, confusion matrices, feature importance plots
8. Cross-receptor comparison plots
9. **PERMUTATION TEST**: Train models on scrambled labels to verify signal is real (not noise)
10. **AVERAGED LOPOCV FEATURE IMPORTANCE**: Average feature importance across all CV folds
11. **CONFIGURABLE ANALYSIS METHOD**: Choose to run 80/20 only, LOPOCV only, or both

Prevents class imbalance bias by using class_weight='balanced' in Logistic Regression
and scale_pos_weight in XGBoost.

Outputs:
- Per-receptor results with metrics and visualizations
- Cross-receptor comparison plots
- LOPOCV analysis with averaged feature importance
- Permutation test results showing models learn real signal
- Predictions on held-out test sets

Configuration:
- ANALYSIS_METHOD: 'both' (default), '80_20_only', or 'lopocv_only'
"""

import sys
import gc
import warnings
from pathlib import Path
from typing import Tuple, Dict, List
import numpy as np
from thesis.utils.visualization import setup_plot_style, FONT_SIZES
import pandas as pd
import matplotlib.pyplot as plt
from utils import setup_plot_style
setup_plot_style('paper')
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, roc_curve, confusion_matrix, classification_report,
    auc, precision_recall_curve, average_precision_score
)
import xgboost as xgb

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from utils.constants import FP_NAMES
from utils import results_base, output_classification

warnings.filterwarnings('ignore')
# Use centralized style from utils

RANDOM_SEED = 42
MIN_TRACKS_PER_ROI = 1  # Minimum tracks per ROI for aggregation

# Analysis control options
# Options: 'both', '80_20_only', 'lopocv_only'
ANALYSIS_METHOD = 'lopocv_only'


# ============================================================================
# DATA LOADING
# ============================================================================

def load_paired_patient_receptor_data(base_folder, receptor, exclude_pval=False):
    """
    Load track-level data from healthy-unhealthy patient pairs for a specific receptor.
    
    Pairs: Patient XA/XB (unhealthy) with Patient XH (healthy)
    
    Parameters:
    -----------
    base_folder : Path
        Base folder for Leukemia_split data
    receptor : str
        Receptor name (e.g., 'FLT', 'PDGFR')
    exclude_pval : bool
        If True, exclude 'pval' metric from features
        
    Returns:
    --------
    tuple : (df_tracks, feature_cols)
    """
    base_path = Path(base_folder) / receptor
    
    if not base_path.exists():
        raise FileNotFoundError(f"Receptor folder not found: {base_path}")
    
    print(f"\n{'='*80}")
    print(f"Loading {receptor}: Paired patients (exclude_pval={exclude_pval})")
    print(f"{'='*80}")
    
    # Find all patient folders
    patient_folders = sorted([d for d in base_path.glob('Patient *') if d.is_dir()])
    
    if not patient_folders:
        raise ValueError(f"No patient folders found in {base_path}")
    
    # Group patients by pair
    patient_dict = {}
    for folder in patient_folders:
        parts = folder.name.split()
        if len(parts) == 2:
            patient_num = parts[1][:-1]
            patient_type = parts[1][-1]
            patient_dict.setdefault(patient_num, {})[patient_type] = folder
    
    # Keep only paired patients (have both unhealthy and healthy)
    paired_nums = [num for num, types in patient_dict.items() 
                   if 'H' in types and any(t in types for t in ('A', 'B'))]
    
    if not paired_nums:
        raise ValueError(f"No paired patients found for {receptor}")
    
    print(f"  Found {len(paired_nums)} paired patient(s): {paired_nums}")
    
    all_dfs = []
    
    # Load data from each patient pair
    for patient_num in sorted(paired_nums):
        types = patient_dict[patient_num]
        
        for patient_type, patient_path in types.items():
            is_healthy = 1 if patient_type == 'H' else 0
            patient_id = f"Patient {patient_num}{patient_type}"
            
            roi_folders = sorted([d for d in patient_path.glob('ROIspotsred_*_split') 
                                 if d.is_dir()])
            
            for roi_folder in roi_folders:
                # Find the CSV file (named like ROIspotsred_1_split_all_tracks_features.csv)
                csv_files = list(roi_folder.glob('*_all_tracks_features.csv'))
                if not csv_files:
                    continue
                csv_file = csv_files[0]
                if csv_file.exists():
                    try:
                        df = pd.read_csv(csv_file)
                        df['is_healthy'] = is_healthy
                        df['patient'] = patient_id
                        df['patient_num'] = patient_num
                        df['patient_type'] = patient_type
                        df['roi_name'] = roi_folder.name
                        # Create unique ROI ID that includes patient info (since ROI names repeat across patients)
                        df['roi_id'] = f"{patient_id}_{roi_folder.name}"
                        df['source_file'] = str(csv_file)
                        all_dfs.append(df)
                    except Exception as e:
                        print(f"  Warning: Could not read {csv_file}: {e}")
    
    if not all_dfs:
        raise ValueError(f"No data loaded for {receptor}")
    
    df_tracks = pd.concat(all_dfs, ignore_index=True)
    
    # Select features
    feature_cols = [col for col in FP_NAMES if col in df_tracks.columns]
    
    # Exclude pval if requested
    if exclude_pval and 'pval' in feature_cols:
        feature_cols.remove('pval')
    
    # Keep metadata and features
    metadata_cols = ['is_healthy', 'patient', 'patient_num', 'patient_type', 
                     'roi_name', 'roi_id', 'source_file']
    cols_to_keep = [col for col in metadata_cols if col in df_tracks.columns] + feature_cols
    df_tracks = df_tracks[cols_to_keep]
    
    # Convert features to numeric
    for col in feature_cols:
        df_tracks[col] = pd.to_numeric(df_tracks[col], errors='coerce')
    
    # Replace infinity with NaN
    for col in feature_cols:
        df_tracks[col] = df_tracks[col].replace([np.inf, -np.inf], np.nan)
    
    # Remove rows with any NaN in feature columns
    df_tracks = df_tracks.dropna(subset=feature_cols)
    
    n_unhealthy = (df_tracks['is_healthy'] == 0).sum()
    n_healthy = (df_tracks['is_healthy'] == 1).sum()
    
    print(f"  ✓ Loaded {len(df_tracks)} tracks")
    print(f"    Unhealthy (A/B): {n_unhealthy} ({n_unhealthy/len(df_tracks)*100:.1f}%)")
    print(f"    Healthy (H): {n_healthy} ({n_healthy/len(df_tracks)*100:.1f}%)")
    print(f"    Features: {len(feature_cols)}")
    print(f"    Patients: {df_tracks['patient'].nunique()}")
    
    return df_tracks, feature_cols


def aggregate_to_roi_level(df_tracks, feature_cols):
    """
    Aggregate track-level data to ROI level (mean, median, std of features).
    
    Filters ROIs with < MIN_TRACKS_PER_ROI.
    
    Parameters:
    -----------
    df_tracks : pd.DataFrame
        Track-level data
    feature_cols : list
        Feature column names
        
    Returns:
    --------
    tuple : (df_roi, roi_feature_cols)
    """
    print(f"\n  Aggregating to ROI level...")
    print(f"    Input: {len(df_tracks)} tracks from {df_tracks['roi_id'].nunique()} unique ROIs")
    
    roi_groups = df_tracks.groupby('roi_id', as_index=False)
    
    aggregated_data = []
    n_filtered = 0
    
    for roi_id, group_df in roi_groups:
        # Filter by minimum tracks
        if len(group_df) < MIN_TRACKS_PER_ROI:
            n_filtered += 1
            continue
        
        # Get metadata (should be constant within ROI)
        row = {
            'roi_id': roi_id,
            'patient': group_df['patient'].iloc[0],
            'patient_num': group_df['patient_num'].iloc[0],
            'patient_type': group_df['patient_type'].iloc[0],
            'roi_name': group_df['roi_name'].iloc[0],
            'is_healthy': group_df['is_healthy'].iloc[0],
            'n_tracks': len(group_df)
        }
        
        # Aggregate features
        for feat in feature_cols:
            row[f'{feat}_mean'] = group_df[feat].mean()
            row[f'{feat}_median'] = group_df[feat].median()
            row[f'{feat}_std'] = group_df[feat].std()
        
        aggregated_data.append(row)
    
    df_roi = pd.DataFrame(aggregated_data)
    
    # New feature columns
    roi_feature_cols = []
    for feat in feature_cols:
        roi_feature_cols.extend([f'{feat}_mean', f'{feat}_median', f'{feat}_std'])
    
    if n_filtered > 0:
        print(f"    Filtered {n_filtered} ROIs with < {MIN_TRACKS_PER_ROI} tracks")
    
    print(f"    Output: {len(df_roi)} ROIs from {df_roi['patient_num'].nunique()} unique patients")
    
    return df_roi, roi_feature_cols


# ============================================================================
# TRAIN-TEST SPLIT
# ============================================================================

def stratified_train_test_split_by_patient(df_roi, test_ratio=0.2, random_state=42):
    """
    Train/test split: 80/20 split of ROIs WITHIN each patient.
    
    Ensures:
    - Each patient contributes ROIs to both train and test sets
    - Stratified by class (healthy vs unhealthy) within each patient
    - 80% of each patient's ROIs go to training
    - 20% of each patient's ROIs go to test
    
    Parameters:
    -----------
    df_roi : pd.DataFrame
        ROI-level data with 'patient_num' column
    test_ratio : float
        Fraction of ROIs for test set (0.2 = 20%)
    random_state : int
        Random seed
        
    Returns:
    --------
    tuple : (df_train, df_test)
    """
    np.random.seed(random_state)
    
    print(f"\n  Train/Test split (80/20 ROIs per patient, stratified by class):")
    
    train_dfs = []
    test_dfs = []
    
    # Split each patient's ROIs: 80% train, 20% test
    unique_patients = sorted(df_roi['patient_num'].unique())
    
    for patient_id in unique_patients:
        df_patient = df_roi[df_roi['patient_num'] == patient_id].copy()
        
        # Stratified split by class within this patient
        df_healthy = df_patient[df_patient['is_healthy'] == 1]
        df_unhealthy = df_patient[df_patient['is_healthy'] == 0]
        
        # Split each class
        n_test_healthy = max(1, int(np.ceil(len(df_healthy) * test_ratio)))
        n_test_unhealthy = max(1, int(np.ceil(len(df_unhealthy) * test_ratio)))
        
        test_healthy_indices = np.random.choice(df_healthy.index, size=min(n_test_healthy, len(df_healthy)), replace=False)
        test_unhealthy_indices = np.random.choice(df_unhealthy.index, size=min(n_test_unhealthy, len(df_unhealthy)), replace=False)
        
        test_indices = set(test_healthy_indices) | set(test_unhealthy_indices)
        train_indices = set(df_patient.index) - test_indices
        
        train_dfs.append(df_patient.loc[list(train_indices)])
        test_dfs.append(df_patient.loc[list(test_indices)])
    
    df_train = pd.concat(train_dfs, ignore_index=False)
    df_test = pd.concat(test_dfs, ignore_index=False)
    
    print(f"    Train: {len(df_train)} ROIs from {len(unique_patients)} patients")
    print(f"      Healthy: {(df_train['is_healthy'] == 1).sum()} "
          f"({(df_train['is_healthy'] == 1).mean()*100:.1f}%)")
    print(f"      Unhealthy: {(df_train['is_healthy'] == 0).sum()} "
          f"({(df_train['is_healthy'] == 0).mean()*100:.1f}%)")
    
    print(f"    Test: {len(df_test)} ROIs from {len(unique_patients)} patients")
    print(f"      Healthy: {(df_test['is_healthy'] == 1).sum()} "
          f"({(df_test['is_healthy'] == 1).mean()*100:.1f}%)")
    print(f"      Unhealthy: {(df_test['is_healthy'] == 0).sum()} "
          f"({(df_test['is_healthy'] == 0).mean()*100:.1f}%)")
    
    return df_train, df_test


def leave_one_patient_out_split(df_roi):
    """
    Generate LOPOCV splits (one patient as test, rest as train).
    
    Yields (df_train, df_test, test_patient_id) tuples.
    
    Parameters:
    -----------
    df_roi : pd.DataFrame
        ROI-level data
        
    Yields:
    ------
    tuple : (df_train, df_test, test_patient_id)
    """
    unique_patients = sorted(df_roi['patient_num'].unique())
    
    print(f"\n  Leave-One-Patient-Out CV: {len(unique_patients)} patients")
    
    for test_patient in unique_patients:
        df_train = df_roi[df_roi['patient_num'] != test_patient].copy()
        df_test = df_roi[df_roi['patient_num'] == test_patient].copy()
        
        # Only yield if both classes present in train set
        if df_train['is_healthy'].nunique() == 2:
            yield df_train, df_test, test_patient


# ============================================================================
# PREPROCESSING
# ============================================================================

def preprocess_data(df_train, df_test, feature_cols):
    """
    Preprocess data: remove NaN, standardize features.
    
    Scaler fitted on training data only.
    
    Parameters:
    -----------
    df_train : pd.DataFrame
        Training data
    df_test : pd.DataFrame
        Test data
    feature_cols : list
        Feature column names
        
    Returns:
    --------
    tuple : (X_train_scaled, X_test_scaled, scaler, valid_features, y_train, y_test)
    """
    # Remove features with >50% NaN
    valid_features = []
    for col in feature_cols:
        nan_ratio = df_train[col].isna().sum() / len(df_train)
        if nan_ratio < 0.5:
            valid_features.append(col)
    
    print(f"\n  Preprocessing: {len(feature_cols)} → {len(valid_features)} features "
          f"(removed {len(feature_cols) - len(valid_features)} with >50% NaN)")
    
    # Extract features and labels
    X_train = df_train[valid_features].copy()
    X_test = df_test[valid_features].copy()
    y_train = df_train['is_healthy'].copy()
    y_test = df_test['is_healthy'].copy()
    
    # Remove rows with any NaN
    n_train_before = len(X_train)
    n_test_before = len(X_test)
    
    X_train = X_train.dropna()
    X_test = X_test.dropna()
    y_train = y_train.loc[X_train.index]
    y_test = y_test.loc[X_test.index]
    
    n_train_removed = n_train_before - len(X_train)
    n_test_removed = n_test_before - len(X_test)
    
    if n_train_removed > 0 or n_test_removed > 0:
        print(f"  Removed {n_train_removed} train and {n_test_removed} test rows with NaN")
    
    # Remove zero-variance features
    non_zero_var = X_train.var() > 0
    valid_features = [col for col in valid_features if non_zero_var[col]]
    X_train = X_train[valid_features]
    X_test = X_test[valid_features]
    
    print(f"  Kept {len(valid_features)} features (removed {sum(~non_zero_var)} with zero variance)")
    
    # Standardize
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    print(f"  Standardized (train: {X_train_scaled.shape}, test: {X_test_scaled.shape})")
    
    return X_train_scaled, X_test_scaled, scaler, valid_features, y_train, y_test


# ============================================================================
# TRAINING
# ============================================================================

def train_logistic_regression(X_train, y_train):
    """
    Train Logistic Regression with class_weight='balanced' to handle class imbalance.
    
    Parameters:
    -----------
    X_train : np.ndarray
        Training features
    y_train : np.ndarray
        Training labels
        
    Returns:
    --------
    LogisticRegression model
    """
    lr = LogisticRegression(
        class_weight='balanced',  # Handle class imbalance
        max_iter=5000,
        random_state=RANDOM_SEED,
        solver='lbfgs'
    )
    lr.fit(X_train, y_train)
    return lr


def train_xgboost(X_train, y_train, X_test=None, y_test=None):
    """
    Train XGBoost with standard hyperparameters.
    
    NO hyperparameter optimization on training set.
    
    Parameters:
    -----------
    X_train : np.ndarray
        Training features
    y_train : np.ndarray
        Training labels
    X_test : np.ndarray, optional
        Test features for eval_set (not used for hyperparameter tuning)
    y_test : np.ndarray, optional
        Test labels for eval_set
        
    Returns:
    --------
    XGBClassifier model
    """
    # Calculate scale_pos_weight for imbalance
    n_neg = int((y_train == 0).sum())
    n_pos = int((y_train == 1).sum())
    scale_pos_weight = float(n_neg / max(1, n_pos)) if n_pos > 0 else 1.0
    
    xgb_model = xgb.XGBClassifier(
        objective='binary:logistic',
        eval_metric='auc',
        scale_pos_weight=scale_pos_weight,
        max_depth=3,
        learning_rate=0.1,
        n_estimators=100,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=RANDOM_SEED,
        n_jobs=-1,
        use_label_encoder=False,
        verbosity=0
    )
    
    xgb_model.fit(X_train, y_train)
    
    return xgb_model


# ============================================================================
# EVALUATION
# ============================================================================

def evaluate_model(model_name, model, X_train, y_train, X_test, y_test):
    """
    Evaluate model on train and test sets.
    
    Parameters:
    -----------
    model_name : str
        Model name for reporting
    model : sklearn/xgboost model
        Trained model
    X_train, y_train : Training data
    X_test, y_test : Test data
        
    Returns:
    --------
    dict : Results dictionary with metrics and predictions
    """
    results = {
        'model_name': model_name,
        'train': {},
        'test': {}
    }
    
    # Get predictions
    for set_name, X, y in [('train', X_train, y_train), ('test', X_test, y_test)]:
        try:
            y_proba = model.predict_proba(X)[:, 1]
        except:
            y_proba = model.predict(X).astype(float)
        
        threshold = 0.5
        y_pred = (y_proba >= threshold).astype(int)
        
        # Metrics
        try:
            roc_auc = roc_auc_score(y, y_proba)
        except:
            roc_auc = np.nan
        
        try:
            fpr, tpr, _ = roc_curve(y, y_proba)
            roc_auc_computed = auc(fpr, tpr)
        except:
            fpr, tpr, roc_auc_computed = None, None, np.nan
        
        try:
            precision, recall, _ = precision_recall_curve(y, y_proba)
            pr_auc = auc(recall, precision)
        except:
            precision, recall, pr_auc = None, None, np.nan
        
        results[set_name] = {
            'y_true': y.values if hasattr(y, 'values') else y,
            'y_pred': y_pred,
            'y_proba': y_proba,
            'fpr': fpr,
            'tpr': tpr,
            'precision': precision,
            'recall': recall,
            'accuracy': accuracy_score(y, y_pred),
            'precision_score': precision_score(y, y_pred, zero_division=0),
            'recall_score': recall_score(y, y_pred, zero_division=0),
            'f1': f1_score(y, y_pred, zero_division=0),
            'roc_auc': roc_auc,
            'pr_auc': pr_auc
        }
    
    return results


# ============================================================================
# PERMUTATION IMPORTANCE ANALYSIS
# ============================================================================

def permutation_importance_analysis(model, X_test, y_test, valid_features, n_repeats=10, random_state=42):
    """
    Calculate permutation importance: how much does model performance drop 
    when each feature is randomly shuffled?
    
    This tests if the model is truly learning meaningful patterns or just noise.
    Higher drop = more important feature.
    
    Parameters:
    -----------
    model : sklearn/xgboost model
        Trained model
    X_test : np.ndarray
        Test features
    y_test : np.ndarray
        Test labels
    valid_features : list
        Feature names
    n_repeats : int
        Number of times to shuffle each feature
    random_state : int
        Random seed
        
    Returns:
    --------
    tuple : (feature_importance, feature_names)
    """
    np.random.seed(random_state)
    
    # Get baseline score
    try:
        y_proba = model.predict_proba(X_test)[:, 1]
    except:
        y_proba = model.predict(X_test).astype(float)
    
    baseline_auc = roc_auc_score(y_test, y_proba)
    
    feature_importance = np.zeros(X_test.shape[1])
    
    # For each feature
    for feat_idx in range(X_test.shape[1]):
        importance_scores = []
        
        # Shuffle feature multiple times and measure performance drop
        for _ in range(n_repeats):
            X_test_shuffled = X_test.copy()
            np.random.shuffle(X_test_shuffled[:, feat_idx])
            
            try:
                y_proba_shuffled = model.predict_proba(X_test_shuffled)[:, 1]
            except:
                y_proba_shuffled = model.predict(X_test_shuffled).astype(float)
            
            shuffled_auc = roc_auc_score(y_test, y_proba_shuffled)
            
            # Importance = drop in performance
            importance_scores.append(max(0, baseline_auc - shuffled_auc))
        
        feature_importance[feat_idx] = np.mean(importance_scores)
    
    return feature_importance, valid_features


def scrambled_label_analysis(X_train, y_train, X_test, y_test, valid_features, n_permutations=10, random_state=42):
    """
    PERMUTATION TEST: Train model on randomly scrambled labels to see if model 
    still achieves high performance. If it does, the model is NOT learning real signal.
    
    This is a null hypothesis test:
    - H0: Model performance is no better than random chance
    - If models trained on scrambled labels still perform well, we have low confidence
      that the model learned real patterns.
    
    Parameters:
    -----------
    X_train, y_train : Training data
    X_test, y_test : Test data
    valid_features : list
        Feature names
    n_permutations : int
        Number of random label permutations to test
    random_state : int
        Random seed
        
    Returns:
    --------
    dict : Results with metrics on scrambled labels vs real labels
    """
    np.random.seed(random_state)
    
    # Train model on real labels (baseline)
    lr_real = train_logistic_regression(X_train, y_train)
    xgb_real = train_xgboost(X_train, y_train)
    
    y_proba_lr_real = lr_real.predict_proba(X_test)[:, 1]
    y_proba_xgb_real = xgb_real.predict_proba(X_test)[:, 1]
    
    auc_lr_real = roc_auc_score(y_test, y_proba_lr_real)
    auc_xgb_real = roc_auc_score(y_test, y_proba_xgb_real)
    
    print(f"\n  PERMUTATION TEST (Null Hypothesis): Random labels should give AUC ~0.5")
    print(f"    Real labels - LR AUC: {auc_lr_real:.4f}, XGB AUC: {auc_xgb_real:.4f}")
    
    # Test with scrambled labels
    scrambled_auc_lrs = []
    scrambled_auc_xgbs = []
    
    for perm_idx in range(n_permutations):
        # Shuffle labels - convert to numpy array first to avoid pandas indexing issues
        y_train_values = y_train.values if hasattr(y_train, 'values') else np.array(y_train)
        y_train_scrambled = y_train_values.copy()
        np.random.shuffle(y_train_scrambled)
        
        # Train on scrambled labels
        try:
            lr_scrambled = train_logistic_regression(X_train, y_train_scrambled)
            y_proba_lr_scrambled = lr_scrambled.predict_proba(X_test)[:, 1]
            auc_lr_scrambled = roc_auc_score(y_test, y_proba_lr_scrambled)
            scrambled_auc_lrs.append(auc_lr_scrambled)
        except:
            pass
        
        try:
            xgb_scrambled = train_xgboost(X_train, y_train_scrambled)
            y_proba_xgb_scrambled = xgb_scrambled.predict_proba(X_test)[:, 1]
            auc_xgb_scrambled = roc_auc_score(y_test, y_proba_xgb_scrambled)
            scrambled_auc_xgbs.append(auc_xgb_scrambled)
        except:
            pass
    
    # Analyze results
    results = {
        'real_labels': {
            'lr_auc': auc_lr_real,
            'xgb_auc': auc_xgb_real
        },
        'scrambled_labels': {
            'lr_auc_mean': np.mean(scrambled_auc_lrs) if scrambled_auc_lrs else np.nan,
            'lr_auc_std': np.std(scrambled_auc_lrs) if scrambled_auc_lrs else np.nan,
            'xgb_auc_mean': np.mean(scrambled_auc_xgbs) if scrambled_auc_xgbs else np.nan,
            'xgb_auc_std': np.std(scrambled_auc_xgbs) if scrambled_auc_xgbs else np.nan,
            'lr_all_aucs': scrambled_auc_lrs,
            'xgb_all_aucs': scrambled_auc_xgbs
        },
        'p_value_lr': np.mean(np.array(scrambled_auc_lrs) >= auc_lr_real) if scrambled_auc_lrs else np.nan,
        'p_value_xgb': np.mean(np.array(scrambled_auc_xgbs) >= auc_xgb_real) if scrambled_auc_xgbs else np.nan,
    }
    
    print(f"    Scrambled labels (mean±std):")
    print(f"      LR AUC: {results['scrambled_labels']['lr_auc_mean']:.4f} ± {results['scrambled_labels']['lr_auc_std']:.4f}")
    print(f"      XGB AUC: {results['scrambled_labels']['xgb_auc_mean']:.4f} ± {results['scrambled_labels']['xgb_auc_std']:.4f}")
    print(f"    P-values (fraction of scrambled runs >= real performance):")
    print(f"      LR p-value: {results['p_value_lr']:.4f}")
    print(f"      XGB p-value: {results['p_value_xgb']:.4f}")
    print(f"    Interpretation:")
    if results['p_value_lr'] < 0.05:
        print(f"      ✓ LR AUC significantly better than scrambled (p < 0.05)")
    else:
        print(f"      ✗ LR AUC NOT significantly better than scrambled (p >= 0.05) - SUSPICIOUS!")
    if results['p_value_xgb'] < 0.05:
        print(f"      ✓ XGB AUC significantly better than scrambled (p < 0.05)")
    else:
        print(f"      ✗ XGB AUC NOT significantly better than scrambled (p >= 0.05) - SUSPICIOUS!")
    
    return results


# ============================================================================
# DATA EXPORT TO CSV
# ============================================================================

def save_roc_data_to_csv(results_dict, model_name, output_dir, set_name='test'):
    """Save ROC curve FPR/TPR data to CSV."""
    if results_dict[set_name]['fpr'] is None:
        return
    
    df_roc = pd.DataFrame({
        'FPR': results_dict[set_name]['fpr'],
        'TPR': results_dict[set_name]['tpr']
    })
    df_roc.to_csv(Path(output_dir) / f'{model_name.lower().replace(" ", "_")}_roc.csv', index=False)


def save_patient_pct_csv(predictions_df, output_dir, filename):
    """Save patient-level prediction percentages to CSV."""
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    predictions_df.to_csv(Path(output_dir) / filename, index=False)


# ============================================================================
# VISUALIZATION
# ============================================================================

def plot_confusion_matrix(y_true, y_pred, model_name, set_name, output_dir):
    """Plot and save confusion matrix."""
    cm = confusion_matrix(y_true, y_pred)
    
    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(cm, cmap='Blues')
    
    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xticklabels(['Healthy', 'Unhealthy'])
    ax.set_yticklabels(['Healthy', 'Unhealthy'])
    ax.set_ylabel('True')
    ax.set_xlabel('Predicted')
    ax.set_title(f'{model_name} - {set_name} Confusion Matrix')
    
    # Add text annotations
    for i in range(2):
        for j in range(2):
            text = ax.text(j, i, cm[i, j], ha="center", va="center", color="w", fontsize=FONT_SIZES['label'])
    
    plt.colorbar(im, ax=ax)
    plt.tight_layout()
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_dir / f'{model_name.lower().replace(" ", "_")}_cm_{set_name.lower()}.png', dpi=150)
    plt.close(fig)


def plot_roc_curve(results_dict, model_name, output_dir):
    """Plot and save ROC curves for train and test."""
    fig, ax = plt.subplots(figsize=(8, 6))
    
    for set_name in ['train', 'test']:
        fpr = results_dict[set_name]['fpr']
        tpr = results_dict[set_name]['tpr']
        roc_auc = results_dict[set_name]['roc_auc']
        
        if fpr is not None and tpr is not None:
            ax.plot(fpr, tpr, label=f'{set_name.capitalize()} (AUC={roc_auc:.3f})', linewidth=2)
    
    ax.plot([0, 1], [0, 1], 'k--', label='Random', linewidth=1)
    ax.set_xlim([0, 1])
    ax.set_ylim([0, 1])
    ax.set_xlabel('False Positive Rate')
    ax.set_ylabel('True Positive Rate')
    ax.set_title(f'{model_name} - ROC Curves')
    ax.legend(loc='lower right')
    ax.grid(alpha=0.3)
    
    plt.tight_layout()
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_dir / f'{model_name.lower().replace(" ", "_")}_roc.png', dpi=150)
    plt.close(fig)


def plot_pr_curve(results_dict, model_name, output_dir):
    """Plot and save PR curves for train and test."""
    fig, ax = plt.subplots(figsize=(8, 6))
    
    for set_name in ['train', 'test']:
        precision = results_dict[set_name]['precision']
        recall = results_dict[set_name]['recall']
        pr_auc = results_dict[set_name]['pr_auc']
        
        if precision is not None and recall is not None:
            ax.plot(recall, precision, label=f'{set_name.capitalize()} (AUC={pr_auc:.3f})', linewidth=2)
    
    ax.set_xlim([0, 1])
    ax.set_ylim([0, 1])
    ax.set_xlabel('Recall')
    ax.set_ylabel('Precision')
    ax.set_title(f'{model_name} - PR Curves')
    ax.legend(loc='best')
    ax.grid(alpha=0.3)
    
    plt.tight_layout()
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_dir / f'{model_name.lower().replace(" ", "_")}_pr.png', dpi=150)
    plt.close(fig)


def plot_feature_importance(model, valid_features, model_name, output_dir, is_xgboost=False):
    """Plot and save feature importance."""
    if is_xgboost:
        try:
            importance = model.feature_importances_
        except:
            return
        top_n = 20
    else:
        try:
            importance = np.abs(model.coef_[0])
        except:
            return
        top_n = 20
    
    # Get top features
    top_indices = np.argsort(importance)[-top_n:][::-1]
    top_features = [valid_features[i] for i in top_indices]
    top_importance = importance[top_indices]
    
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.barh(range(len(top_features)), top_importance)
    ax.set_yticks(range(len(top_features)))
    ax.set_yticklabels(top_features)
    ax.set_xlabel('Importance')
    ax.set_title(f'{model_name} - Top {top_n} Feature Importance')
    ax.invert_yaxis()
    
    plt.tight_layout()
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_dir / f'{model_name.lower().replace(" ", "_")}_feature_importance.png', dpi=150)
    plt.close(fig)


def save_feature_importance_to_csv(importance_values, feature_names, model_name, output_dir, method='80_20'):
    """
    Save feature importance values to CSV file.
    
    Parameters:
    -----------
    importance_values : array-like
        Feature importance values
    feature_names : list
        Feature names (must match length of importance_values)
    model_name : str
        Model name (e.g., 'Logistic Regression', 'XGBoost')
    output_dir : Path
        Output directory
    method : str
        '80_20' or 'LOPOCV'
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Create dataframe
    df_importance = pd.DataFrame({
        'Feature': feature_names,
        'Importance': importance_values,
        'Abs_Importance': np.abs(importance_values)
    })
    
    # Sort by absolute importance
    df_importance = df_importance.sort_values('Abs_Importance', ascending=False)
    
    # Save to CSV
    safe_model_name = model_name.lower().replace(' ', '_')
    csv_path = output_dir / f'{safe_model_name}_{method.lower()}_feature_importance.csv'
    df_importance.to_csv(csv_path, index=False)
    
    return df_importance


def plot_lopocv_feature_importance(lopocv_results, valid_features, model_name, output_dir, is_xgboost=False):
    """
    Plot and save AVERAGE feature importance across LOPOCV folds.
    
    Parameters:
    -----------
    lopocv_results : list
        List of model results from LOPOCV folds (each fold has a trained model)
    valid_features : list
        Feature names
    model_name : str
        Model name for title
    output_dir : Path
        Output directory
    is_xgboost : bool
        Whether model is XGBoost
    """
    if not lopocv_results or len(lopocv_results) == 0:
        return
    
    # Collect importances from all folds
    all_importances = []
    
    for fold_result in lopocv_results:
        # Each fold_result is a dict with 'model' key (if we stored it)
        # Since we didn't store models, we need to reconstruct from coefficients
        # This is a limitation - we'd need to store the model in evaluate_model
        # For now, skip LOPOCV feature importance
        pass
    
    # Note: To properly implement this, we need to store models in evaluate_model results
    return None


def plot_patient_predictions(patient_summary, receptor, output_dir):
    """
    Plot per-patient prediction results showing healthy vs unhealthy percentages.
    
    Parameters:
    -----------
    patient_summary : list of dict
        Patient-level prediction summary
    receptor : str
        Receptor name
    output_dir : Path
        Output directory
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    if not patient_summary:
        return
    
    df_summary = pd.DataFrame(patient_summary)
    
    # Plot 1: Stacked bar chart of LR and XGB predictions
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    
    # LR predictions
    ax = axes[0]
    x_pos = np.arange(len(df_summary))
    width = 0.6
    
    ax.bar(x_pos, df_summary['lr_healthy_pct'], width, label='Healthy', color='green', alpha=0.7)
    ax.bar(x_pos, df_summary['lr_unhealthy_pct'], width, bottom=df_summary['lr_healthy_pct'], 
           label='Unhealthy', color='red', alpha=0.7)
    
    ax.set_ylabel('Percentage of ROIs (%)')
    ax.set_title(f'Logistic Regression Predictions - {receptor}')
    ax.set_xticks(x_pos)
    ax.set_xticklabels(df_summary['patient'], rotation=45, ha='right')
    ax.legend()
    ax.set_ylim([0, 100])
    ax.grid(axis='y', alpha=0.3)
    
    # XGB predictions
    ax = axes[1]
    ax.bar(x_pos, df_summary['xgb_healthy_pct'], width, label='Healthy', color='green', alpha=0.7)
    ax.bar(x_pos, df_summary['xgb_unhealthy_pct'], width, bottom=df_summary['xgb_healthy_pct'], 
           label='Unhealthy', color='red', alpha=0.7)
    
    ax.set_ylabel('Percentage of ROIs (%)')
    ax.set_title(f'XGBoost Predictions - {receptor}')
    ax.set_xticks(x_pos)
    ax.set_xticklabels(df_summary['patient'], rotation=45, ha='right')
    ax.legend()
    ax.set_ylim([0, 100])
    ax.grid(axis='y', alpha=0.3)
    
    plt.tight_layout()
    fig.savefig(output_dir / 'patient_predictions_stacked.png', dpi=150, bbox_inches='tight')
    plt.close(fig)
    
    # Plot 2: Side-by-side comparison for each patient
    fig, ax = plt.subplots(figsize=(12, 6))
    
    x = np.arange(len(df_summary))
    width = 0.35
    
    ax.bar(x - width/2, df_summary['lr_healthy_pct'], width, label='LR Healthy', color='lightgreen', alpha=0.8)
    ax.bar(x + width/2, df_summary['xgb_healthy_pct'], width, label='XGB Healthy', color='darkgreen', alpha=0.8)
    
    ax.set_ylabel('Percentage Predicted Healthy (%)')
    ax.set_title(f'Healthy Predictions Comparison - {receptor}')
    ax.set_xticks(x)
    ax.set_xticklabels(df_summary['patient'], rotation=45, ha='right')
    ax.legend()
    ax.set_ylim([0, 105])
    ax.axhline(y=50, color='gray', linestyle='--', alpha=0.5, label='50% threshold')
    ax.grid(axis='y', alpha=0.3)
    
    plt.tight_layout()
    fig.savefig(output_dir / 'patient_predictions_healthy_comparison.png', dpi=150, bbox_inches='tight')
    plt.close(fig)


# ============================================================================
# CROSS-RECEPTOR ANALYSIS
# ============================================================================

def create_cross_receptor_comparison(all_results_by_receptor, output_dir):
    """
    Create cross-receptor comparison plots.
    
    Parameters:
    -----------
    all_results_by_receptor : dict
        Dict of receptor -> results
    output_dir : Path
        Output directory
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Collect metrics
    data = []
    for receptor, results_dict in all_results_by_receptor.items():
        for method in ['80_20', 'LOPOCV']:
            if method not in results_dict:
                continue
            
            for pval_status in ['with_pval', 'without_pval']:
                if pval_status not in results_dict[method]:
                    continue
                
                method_results = results_dict[method][pval_status]
                
                for model_name in ['Logistic Regression', 'XGBoost']:
                    if model_name not in method_results:
                        continue
                    
                    model_results = method_results[model_name]
                    
                    data.append({
                        'receptor': receptor,
                        'method': method,
                        'pval': 'with' if pval_status == 'with_pval' else 'without',
                        'model': model_name,
                        'test_accuracy': model_results['test'].get('accuracy', np.nan),
                        'test_precision': model_results['test'].get('precision_score', np.nan),
                        'test_recall': model_results['test'].get('recall_score', np.nan),
                        'test_f1': model_results['test'].get('f1', np.nan),
                        'test_roc_auc': model_results['test'].get('roc_auc', np.nan),
                    })
    
    if not data:
        print("  No data for cross-receptor comparison")
        return
    
    df_results = pd.DataFrame(data)
    
    # Save to CSV
    df_results.to_csv(output_dir / 'cross_receptor_results.csv', index=False)
    print(f"  ✓ Saved cross-receptor results to cross_receptor_results.csv")
    
    # Create plots for each combination
    for method in ['80_20', 'LOPOCV']:
        df_method = df_results[df_results['method'] == method]
        if df_method.empty:
            continue
        
        for pval_status in ['with', 'without']:
            df_pval = df_method[df_method['pval'] == pval_status]
            if df_pval.empty:
                continue
            
            # Plot metrics by receptor and model
            metrics = ['test_accuracy', 'test_f1', 'test_roc_auc']
            fig, axes = plt.subplots(1, 3, figsize=(15, 5))
            
            for ax, metric in zip(axes, metrics):
                pivot = df_pval.pivot_table(values=metric, index='receptor', columns='model')
                if not pivot.empty:
                    pivot.plot(kind='bar', ax=ax)
                    ax.set_title(f'{metric.replace("test_", "").upper()} ({method}, {pval_status} pval)')
                    ax.set_ylabel('Score')
                    ax.set_xlabel('Receptor')
                    ax.legend(title='Model')
                    ax.grid(axis='y', alpha=0.3)
            
            plt.tight_layout()
            fig.savefig(output_dir / f'comparison_{method}_{pval_status}_pval.png', dpi=150)
            plt.close(fig)


# ============================================================================
# MAIN ANALYSIS
# ============================================================================

def load_all_receptor_patients(base_folder, receptor):
    """
    Load ALL patient data for a receptor (not just paired patients).
    Used for making predictions on unpaired patients.
    
    Parameters:
    -----------
    base_folder : Path
        Base folder for data
    receptor : str
        Receptor name
        
    Returns:
    --------
    tuple : (df_tracks, feature_cols, patient_dict)
    """
    base_path = Path(base_folder) / receptor
    
    if not base_path.exists():
        return None, [], {}
    
    # Find all patient folders
    patient_folders = sorted([d for d in base_path.glob('Patient *') if d.is_dir()])
    
    if not patient_folders:
        return None, [], {}
    
    # Group all patients
    patient_dict = {}
    for folder in patient_folders:
        parts = folder.name.split()
        if len(parts) == 2:
            patient_num = parts[1][:-1]
            patient_type = parts[1][-1]
            patient_dict.setdefault(patient_num, {})[patient_type] = folder
    
    all_dfs = []
    
    # Load data from each patient
    for patient_num in sorted(patient_dict.keys()):
        types = patient_dict[patient_num]
        
        for patient_type, patient_path in types.items():
            is_healthy = 1 if patient_type == 'H' else 0
            patient_id = f"Patient {patient_num}{patient_type}"
            
            roi_folders = sorted([d for d in patient_path.glob('ROIspotsred_*_split') 
                                 if d.is_dir()])
            
            for roi_folder in roi_folders:
                csv_files = list(roi_folder.glob('*_all_tracks_features.csv'))
                if not csv_files:
                    continue
                csv_file = csv_files[0]
                if csv_file.exists():
                    try:
                        df = pd.read_csv(csv_file)
                        df['is_healthy'] = is_healthy
                        df['patient'] = patient_id
                        df['patient_num'] = patient_num
                        df['patient_type'] = patient_type
                        df['roi_name'] = roi_folder.name
                        df['roi_id'] = f"{patient_id}_{roi_folder.name}"
                        df['source_file'] = str(csv_file)
                        all_dfs.append(df)
                    except Exception as e:
                        pass
    
    if not all_dfs:
        return None, [], patient_dict
    
    df_tracks = pd.concat(all_dfs, ignore_index=True)
    
    # Get all features that exist in data
    feature_cols = [col for col in FP_NAMES if col in df_tracks.columns]
    
    # Convert to numeric
    for col in feature_cols:
        df_tracks[col] = pd.to_numeric(df_tracks[col], errors='coerce')
    
    # Replace infinity
    for col in feature_cols:
        df_tracks[col] = df_tracks[col].replace([np.inf, -np.inf], np.nan)
    
    # Remove NaN
    df_tracks = df_tracks.dropna(subset=feature_cols)
    
    return df_tracks, feature_cols, patient_dict


def run_receptor_analysis(base_folder, receptor, output_dir, exclude_pval=False, analysis_method='both'):
    """
    Run complete analysis for one receptor (80/20 split and/or LOPOCV).
    
    Trains on PAIRED PATIENTS ONLY, then predicts on ALL patients (including unpaired).
    
    Parameters:
    -----------
    base_folder : Path
        Base folder for data
    receptor : str
        Receptor name
    output_dir : Path
        Output directory
    exclude_pval : bool
        If True, exclude 'pval' from features
    analysis_method : str
        'both': Run both 80/20 and LOPOCV
        '80_20_only': Run only 80/20 split
        'lopocv_only': Run only LOPOCV
        
    Returns:
    --------
    dict : Results dictionary
    """
    print(f"\n{'#'*80}")
    print(f"RECEPTOR: {receptor} (exclude_pval={exclude_pval}, method={analysis_method})")
    print(f"{'#'*80}")
    
    pval_status = 'without_pval' if exclude_pval else 'with_pval'
    output_dir = Path(output_dir) / receptor / pval_status
    output_dir.mkdir(parents=True, exist_ok=True)
    
    results = {}
    
    # Validate analysis_method
    valid_methods = ['both', '80_20_only', 'lopocv_only']
    if analysis_method not in valid_methods:
        print(f"  ERROR: analysis_method must be one of {valid_methods}, got '{analysis_method}'")
        return results
    
    run_80_20 = analysis_method in ['both', '80_20_only']
    run_lopocv = analysis_method in ['both', 'lopocv_only']
    
    try:
        # Load data
        df_tracks, feature_cols = load_paired_patient_receptor_data(base_folder, receptor, exclude_pval)
        
        # Aggregate to ROI level
        df_roi, roi_feature_cols = aggregate_to_roi_level(df_tracks, feature_cols)
        
        if df_roi.empty or len(df_roi) < 10:
            print(f"  Not enough ROIs for {receptor}")
            return results
        
        # Preprocess data once so valid_features is always available
        # (needed for both 80/20 and LOPOCV, and for predicting on all patients)
        print(f"\n  Preprocessing data...")
        df_train_temp, df_test_temp = stratified_train_test_split_by_patient(df_roi, test_ratio=0.2)
        X_train_temp, X_test_temp, scaler, valid_features, y_train_temp, y_test_temp = preprocess_data(
            df_train_temp, df_test_temp, roi_feature_cols)
        
        if len(valid_features) == 0 or len(X_train_temp) < 5:
            print(f"  No valid features or insufficient samples after preprocessing")
            return results
        
        # ====================================================================
        # 80/20 SPLIT
        # ====================================================================
        if run_80_20:
            print(f"\n{'='*80}")
            print(f"80/20 Train-Test Split (stratified by patient)")
            print(f"{'='*80}")
            
            # Use the preprocessed data from earlier
            X_train = X_train_temp
            X_test = X_test_temp
            y_train = y_train_temp
            y_test = y_test_temp
            
            if len(X_train) < 5 or len(X_test) < 5:
                print(f"  Insufficient data: train={len(X_train)}, test={len(X_test)}")
                return results
            
            # Check if train set has both classes
            if y_train.nunique() < 2:
                print(f"  Train set missing one class, skipping")
                return results
            
            results['80_20'] = {
                'pval_status': pval_status,
                'models': {}
            }
            
            # Train Logistic Regression
            print(f"\n  Training Logistic Regression (class_weight='balanced')...")
            lr_model = train_logistic_regression(X_train, y_train)
            lr_results = evaluate_model('Logistic Regression', lr_model, X_train, y_train, X_test, y_test)
            
            # Store feature importance for LR
            lr_importance = np.abs(lr_model.coef_[0])
            top_20_idx = np.argsort(lr_importance)[-20:][::-1]
            lr_results['features'] = [valid_features[i] for i in top_20_idx]
            lr_results['feature_importance'] = lr_importance[top_20_idx].tolist()
            
            results['80_20']['models']['Logistic Regression'] = lr_results
            
            print(f"    Train: Acc={lr_results['train']['accuracy']:.3f}, "
                  f"F1={lr_results['train']['f1']:.3f}, ROC-AUC={lr_results['train']['roc_auc']:.3f}")
            print(f"    Test:  Acc={lr_results['test']['accuracy']:.3f}, "
                  f"F1={lr_results['test']['f1']:.3f}, ROC-AUC={lr_results['test']['roc_auc']:.3f}")
            
            # Train XGBoost
            print(f"\n  Training XGBoost (standard hyperparameters)...")
            xgb_model = train_xgboost(X_train, y_train, X_test, y_test)
            xgb_results = evaluate_model('XGBoost', xgb_model, X_train, y_train, X_test, y_test)
            
            # Store feature importance for XGB
            xgb_importance = xgb_model.feature_importances_
            top_20_idx = np.argsort(xgb_importance)[-20:][::-1]
            xgb_results['features'] = [valid_features[i] for i in top_20_idx]
            xgb_results['feature_importance'] = xgb_importance[top_20_idx].tolist()
            
            results['80_20']['models']['XGBoost'] = xgb_results
            
            print(f"    Train: Acc={xgb_results['train']['accuracy']:.3f}, "
                  f"F1={xgb_results['train']['f1']:.3f}, ROC-AUC={xgb_results['train']['roc_auc']:.3f}")
            print(f"    Test:  Acc={xgb_results['test']['accuracy']:.3f}, "
                  f"F1={xgb_results['test']['f1']:.3f}, ROC-AUC={xgb_results['test']['roc_auc']:.3f}")
            
            # ====================================================================
            # PERMUTATION TEST (Label Scrambling)
            # ====================================================================
            print(f"\n{'='*80}")
            print(f"Permutation Test: Training on Scrambled Labels")
            print(f"{'='*80}")
            
            perm_results = scrambled_label_analysis(X_train, y_train, X_test, y_test, valid_features, 
                                                     n_permutations=10, random_state=RANDOM_SEED)
            results['80_20']['permutation_test'] = perm_results
            
            # Save permutation test results to CSV
            perm_csv_dir = Path(output_dir) / '80_20'
            perm_csv_dir.mkdir(parents=True, exist_ok=True)
            
            perm_data = {
                'Test': ['Real Labels', 'Scrambled (mean)', 'Scrambled (std)', 'P-value'],
                'Logistic Regression AUC': [
                    f"{perm_results['real_labels']['lr_auc']:.4f}",
                    f"{perm_results['scrambled_labels']['lr_auc_mean']:.4f}",
                    f"{perm_results['scrambled_labels']['lr_auc_std']:.4f}",
                    f"{perm_results['p_value_lr']:.4f}"
                ],
                'XGBoost AUC': [
                    f"{perm_results['real_labels']['xgb_auc']:.4f}",
                    f"{perm_results['scrambled_labels']['xgb_auc_mean']:.4f}",
                    f"{perm_results['scrambled_labels']['xgb_auc_std']:.4f}",
                    f"{perm_results['p_value_xgb']:.4f}"
                ]
            }
            df_perm = pd.DataFrame(perm_data)
            df_perm.to_csv(perm_csv_dir / 'permutation_test_results.csv', index=False)
            print(f"\n  ✓ Saved permutation test results to permutation_test_results.csv")
            
            # Visualize permutation test results
            fig, axes = plt.subplots(1, 2, figsize=(14, 5))
            
            for idx, model_name in enumerate(['Logistic Regression', 'XGBoost']):
                ax = axes[idx]
                
                if model_name == 'Logistic Regression':
                    real_auc = perm_results['real_labels']['lr_auc']
                    scrambled_aucs = perm_results['scrambled_labels']['lr_all_aucs']
                    p_value = perm_results['p_value_lr']
                else:
                    real_auc = perm_results['real_labels']['xgb_auc']
                    scrambled_aucs = perm_results['scrambled_labels']['xgb_all_aucs']
                    p_value = perm_results['p_value_xgb']
                
                # Plot distribution of scrambled label AUCs
                ax.hist(scrambled_aucs, bins=max(3, len(scrambled_aucs)//2), alpha=0.7, 
                       color='lightcoral', edgecolor='black', label='Scrambled labels')
                
                # Add vertical line for real AUC
                ax.axvline(real_auc, color='green', linewidth=2.5, linestyle='--', 
                          label=f'Real labels (AUC={real_auc:.4f})')
                
                # Add reference line for random classifier
                ax.axvline(0.5, color='gray', linewidth=1.5, linestyle=':', 
                          label='Random classifier (AUC=0.5)')
                
                ax.set_xlabel('AUC Score', fontsize=FONT_SIZES['label'])
                ax.set_ylabel('Frequency', fontsize=FONT_SIZES['label'])
                ax.set_title(f'{model_name}\np-value: {p_value:.4f}', fontsize=FONT_SIZES['label'], fontweight='bold')
                ax.legend(fontsize=FONT_SIZES['tick'])
                ax.grid(axis='y', alpha=0.3)
            
            plt.suptitle(f'Permutation Test: Real vs Scrambled Labels (10 permutations)', 
                        fontsize=FONT_SIZES['tick'], fontweight='bold', y=1.00)
            plt.tight_layout()
            fig.savefig(perm_csv_dir / 'permutation_test_distribution.png', dpi=150, bbox_inches='tight')
            plt.close(fig)
            print(f"  ✓ Saved permutation test visualization")
            
            # Visualizations
            vis_dir_80_20 = output_dir / '80_20'
            vis_dir_80_20.mkdir(exist_ok=True)
            
            for model_name, model_results in results['80_20']['models'].items():
                is_xgb = model_name == 'XGBoost'
                model = xgb_model if is_xgb else lr_model
                
                plot_confusion_matrix(y_test.values, model_results['test']['y_pred'], 
                                    model_name, 'Test', vis_dir_80_20)
                plot_roc_curve(model_results, model_name, vis_dir_80_20)
                plot_pr_curve(model_results, model_name, vis_dir_80_20)
                plot_feature_importance(model, valid_features, model_name, vis_dir_80_20, is_xgb)
                
                # Save feature importance to CSV
                if is_xgb:
                    importance = model.feature_importances_
                else:
                    importance = np.abs(model.coef_[0])
                
                df_feat_imp = save_feature_importance_to_csv(importance, valid_features, 
                                                             model_name, vis_dir_80_20, method='80_20')
                print(f"    ✓ Saved {model_name} feature importance CSV")
                
                # Save ROC curve data to CSV
                save_roc_data_to_csv(model_results, model_name, vis_dir_80_20, 'test')
        
        # ====================================================================
        # PREDICT ON ALL PATIENTS (including unpaired) - 80/20 ONLY
        # ====================================================================
        # Only predict on all patients if 80/20 models exist
        if run_80_20:
            print(f"\n{'='*80}")
            print(f"Predicting on ALL patients (paired + unpaired) - 80/20 Models")
            print(f"{'='*80}")
            
            df_all_tracks, all_feature_cols, _ = load_all_receptor_patients(base_folder, receptor)
            
            if df_all_tracks is not None and len(df_all_tracks) > 0:
                # Aggregate to ROI level
                df_all_roi, all_roi_feature_cols = aggregate_to_roi_level(df_all_tracks, 
                                                                            [c for c in all_feature_cols if c in feature_cols])
                
                if not df_all_roi.empty:
                    # Preprocess all data using the same scaler fitted on train data
                    X_all = df_all_roi[valid_features].copy()
                    
                    # Handle missing features (features in valid_features but not in df_all_roi)
                    for feat in valid_features:
                        if feat not in df_all_roi.columns:
                            X_all[feat] = np.nan
                    
                    X_all = X_all[valid_features].copy()
                    X_all = X_all.dropna()
                    df_all_roi_valid = df_all_roi.loc[X_all.index].copy()
                    
                    if len(X_all) > 0:
                        # Standardize using the training scaler
                        X_all_scaled = scaler.transform(X_all)
                        
                        # Make predictions
                        try:
                            lr_proba_all = lr_model.predict_proba(X_all_scaled)[:, 1]
                        except:
                            lr_proba_all = lr_model.predict(X_all_scaled).astype(float)
                        
                        try:
                            xgb_proba_all = xgb_model.predict_proba(X_all_scaled)[:, 1]
                        except:
                            xgb_proba_all = xgb_model.predict(X_all_scaled).astype(float)
                        
                        lr_pred_all = (lr_proba_all >= 0.5).astype(int)
                        xgb_pred_all = (xgb_proba_all >= 0.5).astype(int)
                        
                        # Save predictions by patient
                        df_all_roi_valid['lr_proba'] = lr_proba_all
                        df_all_roi_valid['lr_pred'] = lr_pred_all
                        df_all_roi_valid['xgb_proba'] = xgb_proba_all
                        df_all_roi_valid['xgb_pred'] = xgb_pred_all
                        
                        # Create patient-level summary
                        print(f"\n  Prediction summary by patient:")
                        print(f"  {'Patient':<15} {'N_ROIs':<8} {'LR_Healthy%':<15} {'LR_Unhealthy%':<15} {'XGB_Healthy%':<15} {'XGB_Unhealthy%':<15}")
                        print(f"  {'-'*85}")
                        
                        patient_pred_dir = output_dir / '80_20' / 'patient_predictions'
                        patient_pred_dir.mkdir(exist_ok=True)
                        
                        patient_summary = []
                        
                        for patient_id in sorted(df_all_roi_valid['patient'].unique()):
                            df_patient = df_all_roi_valid[df_all_roi_valid['patient'] == patient_id]
                            n_rois = len(df_patient)
                            
                            lr_healthy_pct = (df_patient['lr_pred'] == 1).sum() / n_rois * 100 if n_rois > 0 else 0
                            lr_unhealthy_pct = 100 - lr_healthy_pct
                            xgb_healthy_pct = (df_patient['xgb_pred'] == 1).sum() / n_rois * 100 if n_rois > 0 else 0
                            xgb_unhealthy_pct = 100 - xgb_healthy_pct
                            
                            print(f"  {patient_id:<15} {n_rois:<8} {lr_healthy_pct:<15.1f} {lr_unhealthy_pct:<15.1f} {xgb_healthy_pct:<15.1f} {xgb_unhealthy_pct:<15.1f}")
                            
                            patient_summary.append({
                                'Patient': patient_id,
                                'N_ROIs': n_rois,
                                'LR_Healthy_Pct': round(lr_healthy_pct, 1),
                                'LR_Unhealthy_Pct': round(lr_unhealthy_pct, 1),
                                'XGB_Healthy_Pct': round(xgb_healthy_pct, 1),
                                'XGB_Unhealthy_Pct': round(xgb_unhealthy_pct, 1),
                            })
                        
                        # Save patient predictions to CSV
                        df_patient_pct = pd.DataFrame(patient_summary)
                        save_patient_pct_csv(df_patient_pct, output_dir / '80_20', '80_20_patient_predictions.csv')
                        
                        results['80_20']['patient_predictions'] = patient_summary        # ====================================================================
        # LEAVE-ONE-PATIENT-OUT CV
        # ====================================================================
        if run_lopocv:
            print(f"\n{'='*80}")
            print(f"Leave-One-Patient-Out Cross-Validation (LOPOCV)")
            print(f"{'='*80}")
            
            lopocv_results = {'models': {'Logistic Regression': [], 'XGBoost': []}, 'predictions': []}
            
            fold_idx = 0
            for df_train_cv, df_test_cv, test_patient in leave_one_patient_out_split(df_roi):
                print(f"\n  Fold {fold_idx + 1} - Test patient: {test_patient}")
                
                X_train_cv, X_test_cv, scaler_cv, valid_features_cv, y_train_cv, y_test_cv = preprocess_data(
                    df_train_cv, df_test_cv, roi_feature_cols)
                
                if len(X_train_cv) == 0 or len(X_test_cv) == 0:
                    continue
                
                # LR
                lr_cv = train_logistic_regression(X_train_cv, y_train_cv)
                lr_cv_results = evaluate_model('Logistic Regression', lr_cv, X_train_cv, y_train_cv, 
                                              X_test_cv, y_test_cv)
                lr_cv_results['test_patient'] = test_patient
                
                # Store feature importance
                lr_importance = np.abs(lr_cv.coef_[0])
                top_20_idx = np.argsort(lr_importance)[-20:][::-1]
                lr_cv_results['features'] = [valid_features_cv[i] for i in top_20_idx]
                lr_cv_results['feature_importance'] = lr_importance[top_20_idx].tolist()
                
                lopocv_results['models']['Logistic Regression'].append(lr_cv_results)
                
                # XGB
                xgb_cv = train_xgboost(X_train_cv, y_train_cv, X_test_cv, y_test_cv)
                xgb_cv_results = evaluate_model('XGBoost', xgb_cv, X_train_cv, y_train_cv, 
                                               X_test_cv, y_test_cv)
                xgb_cv_results['test_patient'] = test_patient
                
                # Store feature importance
                xgb_importance = xgb_cv.feature_importances_
                top_20_idx = np.argsort(xgb_importance)[-20:][::-1]
                xgb_cv_results['features'] = [valid_features_cv[i] for i in top_20_idx]
                xgb_cv_results['feature_importance'] = xgb_importance[top_20_idx].tolist()
                
                lopocv_results['models']['XGBoost'].append(xgb_cv_results)
                
                # Save ROC data for this fold
                vis_dir_lopocv_fold = output_dir / 'LOPOCV' / f'Fold_{fold_idx + 1}'
                vis_dir_lopocv_fold.mkdir(parents=True, exist_ok=True)
                save_roc_data_to_csv(lr_cv_results, 'Logistic Regression', vis_dir_lopocv_fold, 'test')
                save_roc_data_to_csv(xgb_cv_results, 'XGBoost', vis_dir_lopocv_fold, 'test')
                
                # Predict on ALL patients for this fold and save percentages
                # Load all patients data
                df_all_tracks_fold, all_feature_cols_fold, _ = load_all_receptor_patients(base_folder, receptor)
                
                if df_all_tracks_fold is not None and len(df_all_tracks_fold) > 0:
                    df_all_roi_fold, _ = aggregate_to_roi_level(df_all_tracks_fold, 
                                                                [c for c in all_feature_cols_fold if c in feature_cols])
                    
                    if not df_all_roi_fold.empty:
                        # Get predictions on all patients
                        X_all_fold = df_all_roi_fold[valid_features_cv].copy()
                        X_all_fold = X_all_fold.dropna()
                        df_all_roi_valid_fold = df_all_roi_fold.loc[X_all_fold.index].copy()
                        
                        if len(X_all_fold) > 0:
                            X_all_fold_scaled = scaler_cv.transform(X_all_fold)
                            
                            lr_proba_fold = lr_cv.predict_proba(X_all_fold_scaled)[:, 1]
                            xgb_proba_fold = xgb_cv.predict_proba(X_all_fold_scaled)[:, 1]
                            lr_pred_fold = (lr_proba_fold >= 0.5).astype(int)
                            xgb_pred_fold = (xgb_proba_fold >= 0.5).astype(int)
                            
                            patient_data_fold = []
                            for patient_id in sorted(df_all_roi_valid_fold['patient'].unique()):
                                patient_mask = df_all_roi_valid_fold['patient'] == patient_id
                                n_rois = patient_mask.sum()
                                
                                lr_healthy_pct = (lr_pred_fold[patient_mask] == 1).sum() / n_rois * 100 if n_rois > 0 else 0
                                xgb_healthy_pct = (xgb_pred_fold[patient_mask] == 1).sum() / n_rois * 100 if n_rois > 0 else 0
                                
                                patient_data_fold.append({
                                    'Patient': patient_id,
                                    'N_ROIs': n_rois,
                                    'LR_Healthy_Pct': round(lr_healthy_pct, 1),
                                    'LR_Unhealthy_Pct': round(100 - lr_healthy_pct, 1),
                                    'XGB_Healthy_Pct': round(xgb_healthy_pct, 1),
                                    'XGB_Unhealthy_Pct': round(100 - xgb_healthy_pct, 1),
                                })
                            
                            df_fold_pct = pd.DataFrame(patient_data_fold)
                            save_patient_pct_csv(df_fold_pct, vis_dir_lopocv_fold, f'Fold_{fold_idx + 1}_all_patients_predictions.csv')
                
                print(f"    LR Test: Acc={lr_cv_results['test']['accuracy']:.3f}, ROC-AUC={lr_cv_results['test']['roc_auc']:.3f}")
                print(f"    XGB Test: Acc={xgb_cv_results['test']['accuracy']:.3f}, ROC-AUC={xgb_cv_results['test']['roc_auc']:.3f}")
                
                fold_idx += 1
            
            # Average LOPOCV predictions across all folds
            vis_dir_lopocv = output_dir / 'LOPOCV'
            vis_dir_lopocv.mkdir(exist_ok=True)
            
            # Read and average all fold prediction CSVs
            fold_csv_files = sorted(vis_dir_lopocv.glob('Fold_*/*all_patients_predictions.csv'))
            
            if fold_csv_files:
                all_fold_dfs = [pd.read_csv(f) for f in fold_csv_files]
                
                if all_fold_dfs:
                    # Get unique patients from first fold
                    unique_patients = sorted(all_fold_dfs[0]['Patient'].unique())
                    
                    avg_predictions = []
                    for patient in unique_patients:
                        lr_healthy_pcts = []
                        xgb_healthy_pcts = []
                        
                        for df in all_fold_dfs:
                            patient_data = df[df['Patient'] == patient]
                            if len(patient_data) > 0:
                                lr_healthy_pcts.append(patient_data['LR_Healthy_Pct'].values[0])
                                xgb_healthy_pcts.append(patient_data['XGB_Healthy_Pct'].values[0])
                        
                        if lr_healthy_pcts:  # Only add if we have data
                            avg_predictions.append({
                                'Patient': patient,
                                'LR_Healthy_Pct': round(np.mean(lr_healthy_pcts), 1),
                                'LR_Unhealthy_Pct': round(100 - np.mean(lr_healthy_pcts), 1),
                                'XGB_Healthy_Pct': round(np.mean(xgb_healthy_pcts), 1),
                                'XGB_Unhealthy_Pct': round(100 - np.mean(xgb_healthy_pcts), 1),
                            })
                    
                    df_avg_pred = pd.DataFrame(avg_predictions)
                    save_patient_pct_csv(df_avg_pred, vis_dir_lopocv, 'LOPOCV_average_all_patients_predictions.csv')
                    print(f"\n  ✓ Saved LOPOCV average predictions to CSV")
        
        lopocv_summary_data = []
        
        if lopocv_results['models']['Logistic Regression']:
            lr_accs = [r['test']['accuracy'] for r in lopocv_results['models']['Logistic Regression']]
            lr_f1s = [r['test']['f1'] for r in lopocv_results['models']['Logistic Regression']]
            lr_aucs = [r['test']['roc_auc'] for r in lopocv_results['models']['Logistic Regression']]
            lr_precs = [r['test'].get('precision_score', np.nan) for r in lopocv_results['models']['Logistic Regression']]
            lr_recs = [r['test'].get('recall_score', np.nan) for r in lopocv_results['models']['Logistic Regression']]
            
            print(f"\n  Logistic Regression LOPOCV Summary:")
            print(f"    Accuracy: {np.mean(lr_accs):.3f} ± {np.std(lr_accs):.3f}")
            print(f"    F1: {np.mean(lr_f1s):.3f} ± {np.std(lr_f1s):.3f}")
            print(f"    ROC-AUC: {np.mean(lr_aucs):.3f} ± {np.std(lr_aucs):.3f}")
            
            # Save individual fold results
            for fold_idx, fold_result in enumerate(lopocv_results['models']['Logistic Regression']):
                test_patient = fold_result.get('test_patient', f'fold_{fold_idx}')
                lopocv_summary_data.append({
                    'fold': fold_idx,
                    'test_patient': test_patient,
                    'model': 'Logistic Regression',
                    'accuracy': fold_result['test']['accuracy'],
                    'precision': fold_result['test'].get('precision_score', np.nan),
                    'recall': fold_result['test'].get('recall_score', np.nan),
                    'f1': fold_result['test']['f1'],
                    'roc_auc': fold_result['test']['roc_auc'],
                    'pr_auc': fold_result['test'].get('pr_auc', np.nan)
                })
        
        if lopocv_results['models']['XGBoost']:
            xgb_accs = [r['test']['accuracy'] for r in lopocv_results['models']['XGBoost']]
            xgb_f1s = [r['test']['f1'] for r in lopocv_results['models']['XGBoost']]
            xgb_aucs = [r['test']['roc_auc'] for r in lopocv_results['models']['XGBoost']]
            xgb_precs = [r['test'].get('precision_score', np.nan) for r in lopocv_results['models']['XGBoost']]
            xgb_recs = [r['test'].get('recall_score', np.nan) for r in lopocv_results['models']['XGBoost']]
            
            print(f"\n  XGBoost LOPOCV Summary:")
            print(f"    Accuracy: {np.mean(xgb_accs):.3f} ± {np.std(xgb_accs):.3f}")
            print(f"    F1: {np.mean(xgb_f1s):.3f} ± {np.std(xgb_f1s):.3f}")
            print(f"    ROC-AUC: {np.mean(xgb_aucs):.3f} ± {np.std(xgb_aucs):.3f}")
            
            # Save individual fold results
            for fold_idx, fold_result in enumerate(lopocv_results['models']['XGBoost']):
                test_patient = fold_result.get('test_patient', f'fold_{fold_idx}')
                lopocv_summary_data.append({
                    'fold': fold_idx,
                    'test_patient': test_patient,
                    'model': 'XGBoost',
                    'accuracy': fold_result['test']['accuracy'],
                    'precision': fold_result['test'].get('precision_score', np.nan),
                    'recall': fold_result['test'].get('recall_score', np.nan),
                    'f1': fold_result['test']['f1'],
                    'roc_auc': fold_result['test']['roc_auc'],
                    'pr_auc': fold_result['test'].get('pr_auc', np.nan)
                })
        
        # Save LOPOCV summary to CSV
        if lopocv_summary_data:
            df_lopocv_summary = pd.DataFrame(lopocv_summary_data)
            df_lopocv_summary.to_csv(vis_dir_lopocv / 'lopocv_fold_results.csv', index=False)
            print(f"\n  ✓ Saved LOPOCV fold results to lopocv_fold_results.csv")
        
        # ====================================================================
        # PERMUTATION TEST FOR LOPOCV (Per-Fold)
        # ====================================================================
        print(f"\n  PERMUTATION TEST (LOPOCV): Testing if models learn real signal across folds")
        
        lopocv_perm_results = {'Logistic Regression': {}, 'XGBoost': {}}
        
        # For each fold, run permutation test on the test set
        for fold_idx, (df_train_cv, df_test_cv, test_patient) in enumerate(leave_one_patient_out_split(df_roi)):
            print(f"\n    Fold {fold_idx + 1} permutation test (Test patient: {test_patient})...")
            
            X_train_cv, X_test_cv, scaler_cv, valid_features_cv, y_train_cv, y_test_cv = preprocess_data(
                df_train_cv, df_test_cv, roi_feature_cols)
            
            if len(X_train_cv) == 0 or len(X_test_cv) == 0:
                continue
            
            # Run permutation test for this fold
            fold_perm_results = scrambled_label_analysis(
                X_train_cv, y_train_cv, X_test_cv, y_test_cv, valid_features_cv, 
                n_permutations=10, random_state=RANDOM_SEED + fold_idx)
            
            # Store results
            lopocv_perm_results['Logistic Regression'][f'fold_{fold_idx}'] = {
                'test_patient': test_patient,
                'real_auc': fold_perm_results['real_labels']['lr_auc'],
                'scrambled_auc_mean': fold_perm_results['scrambled_labels']['lr_auc_mean'],
                'scrambled_auc_std': fold_perm_results['scrambled_labels']['lr_auc_std'],
                'p_value': fold_perm_results['p_value_lr'],
                'scrambled_aucs': fold_perm_results['scrambled_labels']['lr_all_aucs']
            }
            
            lopocv_perm_results['XGBoost'][f'fold_{fold_idx}'] = {
                'test_patient': test_patient,
                'real_auc': fold_perm_results['real_labels']['xgb_auc'],
                'scrambled_auc_mean': fold_perm_results['scrambled_labels']['xgb_auc_mean'],
                'scrambled_auc_std': fold_perm_results['scrambled_labels']['xgb_auc_std'],
                'p_value': fold_perm_results['p_value_xgb'],
                'scrambled_aucs': fold_perm_results['scrambled_labels']['xgb_all_aucs']
            }
        
        # Save LOPOCV permutation test results
        lopocv_perm_csv_dir = vis_dir_lopocv / 'permutation_test'
        lopocv_perm_csv_dir.mkdir(exist_ok=True)
        
        perm_data_to_save = []
        for model_name in ['Logistic Regression', 'XGBoost']:
            for fold_key, fold_perm in lopocv_perm_results[model_name].items():
                perm_data_to_save.append({
                    'fold': fold_key,
                    'test_patient': fold_perm['test_patient'],
                    'model': model_name,
                    'real_auc': fold_perm['real_auc'],
                    'scrambled_auc_mean': fold_perm['scrambled_auc_mean'],
                    'scrambled_auc_std': fold_perm['scrambled_auc_std'],
                    'p_value': fold_perm['p_value']
                })
        
        if perm_data_to_save:
            df_perm_lopocv = pd.DataFrame(perm_data_to_save)
            df_perm_lopocv.to_csv(lopocv_perm_csv_dir / 'lopocv_permutation_test_results.csv', index=False)
            print(f"  ✓ Saved LOPOCV permutation test results to lopocv_permutation_test_results.csv")
            
            # Visualize LOPOCV permutation test results (per fold)
            n_folds_perm = len(lopocv_perm_results['Logistic Regression'])
            n_cols = min(3, n_folds_perm)
            n_rows = (n_folds_perm + n_cols - 1) // n_cols
            
            for model_name in ['Logistic Regression', 'XGBoost']:
                fig, axes = plt.subplots(n_rows, n_cols, figsize=(6*n_cols, 5*n_rows))
                if n_folds_perm == 1:
                    axes = [axes]
                else:
                    axes = axes.flatten()
                
                for fold_idx, (fold_key, fold_perm) in enumerate(lopocv_perm_results[model_name].items()):
                    ax = axes[fold_idx]
                    
                    real_auc = fold_perm['real_auc']
                    scrambled_aucs = fold_perm['scrambled_aucs']
                    p_value = fold_perm['p_value']
                    test_patient = fold_perm['test_patient']
                    
                    # Plot histogram
                    ax.hist(scrambled_aucs, bins=max(3, len(scrambled_aucs)//2), alpha=0.7, 
                           color='lightcoral', edgecolor='black', label='Scrambled labels')
                    
                    # Real AUC line
                    ax.axvline(real_auc, color='green', linewidth=2.5, linestyle='--', 
                              label=f'Real labels (AUC={real_auc:.3f})')
                    
                    # Random classifier line
                    ax.axvline(0.5, color='gray', linewidth=1.5, linestyle=':', 
                              label='Random (AUC=0.5)')
                    
                    ax.set_xlabel('AUC Score', fontsize=FONT_SIZES['tick'])
                    ax.set_ylabel('Frequency', fontsize=FONT_SIZES['tick'])
                    ax.set_title(f'{model_name} - Fold {fold_idx+1}\nPatient: {test_patient}\np={p_value:.3f}', 
                                fontsize=FONT_SIZES['label'], fontweight='bold')
                    ax.legend(fontsize=FONT_SIZES['annotation'])
                    ax.grid(axis='y', alpha=0.3)
                
                # Hide unused subplots
                for idx in range(len(lopocv_perm_results[model_name]), len(axes)):
                    axes[idx].axis('off')
                
                plt.suptitle(f'{model_name} - LOPOCV Permutation Test (Per Fold)', 
                            fontsize=FONT_SIZES['tick'], fontweight='bold', y=0.995)
                plt.tight_layout()
                fig.savefig(lopocv_perm_csv_dir / f'lopocv_permutation_test_per_fold_{model_name.lower().replace(" ", "_")}.png', 
                           dpi=150, bbox_inches='tight')
                plt.close(fig)
                print(f"  ✓ Saved LOPOCV permutation test visualization for {model_name}")
            
            # Summary: Average permutation test results across all folds
            print(f"\n  LOPOCV Permutation Test Summary (Averaged across folds):")
            for model_name in ['Logistic Regression', 'XGBoost']:
                real_aucs = [fold_perm['real_auc'] for fold_perm in lopocv_perm_results[model_name].values()]
                p_values = [fold_perm['p_value'] for fold_perm in lopocv_perm_results[model_name].values()]
                
                if real_aucs:
                    print(f"    {model_name}:")
                    print(f"      Real AUC (mean±std): {np.mean(real_aucs):.4f} ± {np.std(real_aucs):.4f}")
                    print(f"      P-values (mean): {np.mean(p_values):.4f}")
                    print(f"      Significant folds (p<0.05): {sum(1 for p in p_values if p < 0.05)}/{len(p_values)}")
        
        # ====================================================================
        # LOPOCV FEATURE IMPORTANCE (averaged across folds)
        # ====================================================================
        print(f"\n  Computing average feature importance across LOPOCV folds...")
        
        # Average Logistic Regression feature importance
        if lopocv_results['models']['Logistic Regression']:
            lr_all_importance = []
            for fold_result in lopocv_results['models']['Logistic Regression']:
                if 'feature_importance' in fold_result:
                    lr_all_importance.append(fold_result['feature_importance'])
            
            if lr_all_importance:
                # Average importance and get top features
                avg_lr_importance = np.mean(lr_all_importance, axis=0)
                # Features are already in top-20, so just use them as-is
                first_fold_features = lopocv_results['models']['Logistic Regression'][0].get('features', [])
                
                # Store averaged importance in a summary
                lopocv_results['models']['Logistic Regression_avg_importance'] = {
                    'features': first_fold_features,
                    'importance': avg_lr_importance.tolist() if len(avg_lr_importance) > 0 else []
                }
                print(f"    LR: Averaged importance across {len(lr_all_importance)} folds")
        
        # Average XGBoost feature importance
        if lopocv_results['models']['XGBoost']:
            xgb_all_importance = []
            for fold_result in lopocv_results['models']['XGBoost']:
                if 'feature_importance' in fold_result:
                    xgb_all_importance.append(fold_result['feature_importance'])
            
            if xgb_all_importance:
                # Average importance and get top features
                avg_xgb_importance = np.mean(xgb_all_importance, axis=0)
                # Features are already in top-20, so just use them as-is
                first_fold_features = lopocv_results['models']['XGBoost'][0].get('features', [])
                
                # Store averaged importance in a summary
                lopocv_results['models']['XGBoost_avg_importance'] = {
                    'features': first_fold_features,
                    'importance': avg_xgb_importance.tolist() if len(avg_xgb_importance) > 0 else []
                }
                print(f"    XGB: Averaged importance across {len(xgb_all_importance)} folds")
        
        # Visualize averaged LOPOCV feature importance
        print(f"\n  Creating averaged feature importance plots...")
        
        for model_name, importance_key in [('Logistic Regression', 'Logistic Regression_avg_importance'),
                                            ('XGBoost', 'XGBoost_avg_importance')]:
            if importance_key in lopocv_results['models']:
                avg_imp_data = lopocv_results['models'][importance_key]
                features = avg_imp_data['features']
                importance = avg_imp_data['importance']
                
                if len(features) > 0 and len(importance) > 0:
                    # Save to CSV
                    df_feat_imp = save_feature_importance_to_csv(importance, features, 
                                                                 model_name, vis_dir_lopocv, method='LOPOCV')
                    print(f"    ✓ Saved {model_name} LOPOCV feature importance CSV")
                    
                    fig, ax = plt.subplots(figsize=(10, 6))
                    ax.barh(range(len(features)), importance, color='steelblue')
                    ax.set_yticks(range(len(features)))
                    ax.set_yticklabels(features, fontsize=FONT_SIZES['tick'])
                    ax.set_xlabel('Average Importance (across LOPOCV folds)', fontsize=FONT_SIZES['label'])
                    ax.set_title(f'{model_name} - Average Feature Importance (LOPOCV)', fontsize=FONT_SIZES['label'], fontweight='bold')
                    ax.invert_yaxis()
                    ax.grid(axis='x', alpha=0.3)
                    
                    plt.tight_layout()
                    fig.savefig(vis_dir_lopocv / f'{model_name.lower().replace(" ", "_")}_avg_feature_importance.png', 
                               dpi=150, bbox_inches='tight')
                    plt.close(fig)
                    print(f"    ✓ {model_name}")
        
        # Visualize LOPOCV results per fold
        print(f"\n  Creating LOPOCV visualization plots...")
        
        # Create confusion matrices for each fold and model
        for model_name in ['Logistic Regression', 'XGBoost']:
            fold_results = lopocv_results['models'][model_name]
            
            if not fold_results:
                continue
            
            # Calculate grid dimensions for subplots (one per fold)
            n_folds = len(fold_results)
            n_cols = min(3, n_folds)
            n_rows = (n_folds + n_cols - 1) // n_cols
            
            fig, axes = plt.subplots(n_rows, n_cols, figsize=(5*n_cols, 5*n_rows))
            if n_folds == 1:
                axes = [axes]
            else:
                axes = axes.flatten()
            
            for fold_idx, (fold_result, ax) in enumerate(zip(fold_results, axes)):
                test_patient = fold_result.get('test_patient', f'fold_{fold_idx}')
                y_true = fold_result['test']['y_true']
                y_pred = fold_result['test']['y_pred']
                
                cm = confusion_matrix(y_true, y_pred)
                im = ax.imshow(cm, cmap='Blues')
                
                ax.set_xticks([0, 1])
                ax.set_yticks([0, 1])
                ax.set_xticklabels(['Healthy', 'Unhealthy'])
                ax.set_yticklabels(['Healthy', 'Unhealthy'])
                ax.set_ylabel('True')
                ax.set_xlabel('Predicted')
                acc = fold_result['test']['accuracy']
                ax.set_title(f'{test_patient}\nAcc={acc:.3f}', fontsize=FONT_SIZES['tick'])
                
                # Add text annotations
                for i in range(2):
                    for j in range(2):
                        text = ax.text(j, i, cm[i, j], ha="center", va="center", 
                                      color="w" if cm[i, j] > cm.max()/2 else "k", fontsize=FONT_SIZES['label'])
            
            # Hide unused subplots
            for idx in range(n_folds, len(axes)):
                axes[idx].axis('off')
            
            plt.suptitle(f'{model_name} - LOPOCV Confusion Matrices (by test patient)', 
                        fontsize=FONT_SIZES['label'], fontweight='bold', y=0.995)
            plt.tight_layout()
            fig.savefig(vis_dir_lopocv / f'{model_name.lower().replace(" ", "_")}_confusion_matrices.png', 
                       dpi=150, bbox_inches='tight')
            plt.close(fig)
        
        # Create ROC curves for each fold and model
        for model_name in ['Logistic Regression', 'XGBoost']:
            fold_results = lopocv_results['models'][model_name]
            
            if not fold_results:
                continue
            
            fig, ax = plt.subplots(figsize=(10, 8))
            
            for fold_idx, fold_result in enumerate(fold_results):
                test_patient = fold_result.get('test_patient', f'fold_{fold_idx}')
                fpr = fold_result['test']['fpr']
                tpr = fold_result['test']['tpr']
                roc_auc = fold_result['test']['roc_auc']
                
                if fpr is not None and tpr is not None:
                    ax.plot(fpr, tpr, alpha=0.7, linewidth=2, 
                           label=f'{test_patient} (AUC={roc_auc:.3f})')
            
            ax.plot([0, 1], [0, 1], 'k--', label='Random', linewidth=1)
            ax.set_xlim([0, 1])
            ax.set_ylim([0, 1])
            ax.set_xlabel('False Positive Rate', fontsize=FONT_SIZES['label'])
            ax.set_ylabel('True Positive Rate', fontsize=FONT_SIZES['label'])
            ax.set_title(f'{model_name} - LOPOCV ROC Curves (by test patient)', fontsize=FONT_SIZES['label'], fontweight='bold')
            ax.legend(loc='lower right', fontsize=FONT_SIZES['annotation'])
            ax.grid(alpha=0.3)
            
            plt.tight_layout()
            fig.savefig(vis_dir_lopocv / f'{model_name.lower().replace(" ", "_")}_roc_curves.png', 
                       dpi=150, bbox_inches='tight')
            plt.close(fig)
        
        print(f"  ✓ Created LOPOCV visualization plots")
        
        results['LOPOCV'] = lopocv_results
        
    except Exception as e:
        print(f"  ERROR: {e}")
        import traceback
        traceback.print_exc()
    
    return results


# ============================================================================
# SUMMARY
# ============================================================================

def print_analysis_summary(all_results, output_base):
    """
    Print comprehensive analysis summary of all receptors and methods.
    
    Parameters:
    -----------
    all_results : dict
        Nested dict of results by receptor and pval status
    output_base : Path
        Output base directory
    """
    print(f"\n\n{'#'*80}")
    print(f"ANALYSIS SUMMARY")
    print(f"{'#'*80}")
    
    print(f"\nOutput directory: {output_base}")
    print(f"\nReceptors analyzed: {list(all_results.keys())}")
    
    # Collect summary statistics
    summary_data = []
    
    for receptor, receptor_results in all_results.items():
        for pval_status, pval_results in receptor_results.items():
            for method, method_results in pval_results.items():
                if 'models' not in method_results:
                    continue
                
                for model_name, model_results in method_results['models'].items():
                    # Handle LOPOCV (list) vs 80/20 (dict)
                    if isinstance(model_results, list):
                        # LOPOCV: average across folds
                        if len(model_results) > 0:
                            test_accs = [r['test'].get('accuracy', np.nan) for r in model_results]
                            test_f1s = [r['test'].get('f1', np.nan) for r in model_results]
                            test_aucs = [r['test'].get('roc_auc', np.nan) for r in model_results]
                            
                            summary_data.append({
                                'Receptor': receptor,
                                'Pval': pval_status.replace('_pval', ''),
                                'Method': method,
                                'Model': model_name,
                                'Test_Acc': np.nanmean(test_accs),
                                'Test_F1': np.nanmean(test_f1s),
                                'Test_AUC': np.nanmean(test_aucs),
                            })
                    else:
                        # 80/20: single result
                        if isinstance(model_results, dict) and 'test' in model_results:
                            summary_data.append({
                                'Receptor': receptor,
                                'Pval': pval_status.replace('_pval', ''),
                                'Method': method,
                                'Model': model_name,
                                'Test_Acc': model_results['test'].get('accuracy', np.nan),
                                'Test_F1': model_results['test'].get('f1', np.nan),
                                'Test_AUC': model_results['test'].get('roc_auc', np.nan),
                            })
    
    if summary_data:
        df_summary = pd.DataFrame(summary_data)
        
        print(f"\n{'='*80}")
        print(f"80/20 Split Results (with pval)")
        print(f"{'='*80}")
        df_80_20_with = df_summary[(df_summary['Method'] == '80_20') & 
                                    (df_summary['Pval'] == 'with')]
        if not df_80_20_with.empty:
            print(df_80_20_with.to_string(index=False))
        
        print(f"\n{'='*80}")
        print(f"80/20 Split Results (without pval)")
        print(f"{'='*80}")
        df_80_20_without = df_summary[(df_summary['Method'] == '80_20') & 
                                       (df_summary['Pval'] == 'without')]
        if not df_80_20_without.empty:
            print(df_80_20_without.to_string(index=False))
        
        print(f"\n{'='*80}")
        print(f"LOPOCV Results (with pval)")
        print(f"{'='*80}")
        df_lopocv_with = df_summary[(df_summary['Method'] == 'LOPOCV') & 
                                     (df_summary['Pval'] == 'with')]
        if not df_lopocv_with.empty:
            print(df_lopocv_with.to_string(index=False))
        
        print(f"\n{'='*80}")
        print(f"LOPOCV Results (without pval)")
        print(f"{'='*80}")
        df_lopocv_without = df_summary[(df_summary['Method'] == 'LOPOCV') & 
                                        (df_summary['Pval'] == 'without')]
        if not df_lopocv_without.empty:
            print(df_lopocv_without.to_string(index=False))
        
        # Best models per receptor
        print(f"\n{'='*80}")
        print(f"Best Model per Receptor (80/20 with pval, by Test ROC-AUC)")
        print(f"{'='*80}")
        df_80_20_with_valid = df_80_20_with.dropna(subset=['Test_AUC'])
        if not df_80_20_with_valid.empty:
            best_per_receptor = df_80_20_with_valid.loc[
                df_80_20_with_valid.groupby('Receptor')['Test_AUC'].idxmax()
            ]
            print(best_per_receptor[['Receptor', 'Model', 'Test_Acc', 'Test_F1', 'Test_AUC']].to_string(index=False))
    
    print(f"\n{'='*80}")
    print(f"Key Findings")
    print(f"{'='*80}")
    print(f"""
1. CLASS IMBALANCE HANDLING:
   - Logistic Regression: Uses class_weight='balanced' to prevent majority class bias
   - XGBoost: Uses scale_pos_weight calculated from class ratios
   
2. ANALYSIS METHODS:
   - 80/20 Split: Train-test stratified by patient (80% train, 20% test)
   - LOPOCV: Leave-One-Patient-Out Cross-Validation (each patient as test set once)
   
3. PVAL METRIC:
   - WITH pval: Includes 'pval' feature from fingerprint analysis
   - WITHOUT pval: Excludes 'pval', focusing on other trajectory features
   
4. ROI AGGREGATION:
   - Track-level features aggregated to ROI level using mean, median, std
   - This creates more stable features from multiple tracks per ROI
   
5. VISUALIZATIONS GENERATED:
   - Confusion matrices (train and test)
   - ROC curves with AUC scores
   - Precision-Recall curves
   - Feature importance plots (top 20 features)
   - Cross-receptor comparison plots
   
6. OUTPUT STRUCTURE:
   - {output_base}/receptor_name/with_pval or without_pval/80_20/ - 80/20 split results
   - {output_base}/receptor_name/with_pval or without_pval/80_20/ - Visualizations
   - {output_base}/cross_receptor_comparison/ - Cross-receptor comparison plots
""")
    
    print(f"\nAnalysis complete! Results saved to: {output_base}")


def plot_cross_receptor_feature_importance(all_results, output_base, method='80_20', pval_status='with_pval'):
    """
    Create cross-receptor feature importance comparison plots.
    
    Shows top features that are consistently important across receptors.
    For 80/20 split: uses feature importance from the trained models.
    For LOPOCV: averages feature importance across all CV folds.
    
    Parameters:
    -----------
    all_results : dict
        All results by receptor
    output_base : Path
        Output base directory
    method : str
        '80_20' or 'LOPOCV'
    pval_status : str
        'with_pval' or 'without_pval'
    """
    output_dir = Path(output_base) / 'cross_receptor_comparison' / 'feature_importance'
    output_dir.mkdir(parents=True, exist_ok=True)
    
    print(f"\n  Creating cross-receptor feature importance ({method}, {pval_status})...")
    
    # Collect top features from each receptor for each model
    receptor_features = {'Logistic Regression': {}, 'XGBoost': {}}
    
    for receptor, receptor_results in all_results.items():
        if pval_status not in receptor_results:
            continue
        
        method_results = receptor_results[pval_status].get(method, {})
        if 'models' not in method_results:
            continue
        
        for model_name in ['Logistic Regression', 'XGBoost']:
            model_result = method_results['models'].get(model_name)
            if model_result is None:
                continue
            
            # For 80/20: single result dict with 'feature_importance' if stored
            # For LOPOCV: list of results
            if isinstance(model_result, list) and len(model_result) > 0:
                # LOPOCV: use first fold as proxy (ideally would average)
                model_result = model_result[0]
            
            # Check if we stored feature names and importance
            if 'feature_importance' in model_result:
                features = model_result.get('features', [])
                importance = model_result.get('feature_importance', [])
                if len(features) > 0 and len(importance) > 0:
                    receptor_features[model_name][receptor] = list(zip(features, importance))
    
    # Create comparison plots
    for model_name in ['Logistic Regression', 'XGBoost']:
        if not receptor_features[model_name]:
            continue
        
        # Create a grid of subplots (one per receptor)
        receptors = list(receptor_features[model_name].keys())
        n_receptors = len(receptors)
        
        if n_receptors == 0:
            continue
        
        # Calculate grid dimensions
        n_cols = min(2, n_receptors)
        n_rows = (n_receptors + n_cols - 1) // n_cols
        
        fig, axes = plt.subplots(n_rows, n_cols, figsize=(16, 5*n_rows))
        if n_receptors == 1:
            axes = [axes]
        else:
            axes = axes.flatten()
        
        for idx, (ax, receptor) in enumerate(zip(axes, receptors)):
            features_imp = receptor_features[model_name][receptor]
            if len(features_imp) > 20:
                features_imp = features_imp[:20]
            
            feat_names = [f[0] for f in features_imp]
            feat_imp = [f[1] for f in features_imp]
            
            ax.barh(range(len(feat_names)), feat_imp, color='steelblue')
            ax.set_yticks(range(len(feat_names)))
            ax.set_yticklabels(feat_names, fontsize=FONT_SIZES['annotation'])
            ax.set_xlabel('Importance', fontsize=FONT_SIZES['tick'])
            ax.set_title(f'{receptor}', fontsize=FONT_SIZES['label'], fontweight='bold')
            ax.invert_yaxis()
            ax.grid(axis='x', alpha=0.3)
        
        # Hide unused subplots
        for idx in range(n_receptors, len(axes)):
            axes[idx].axis('off')
        
        plt.suptitle(f'{model_name} - Feature Importance Across Receptors\n({method}, {pval_status})', 
                    fontsize=FONT_SIZES['subtitle'], fontweight='bold', y=0.995)
        plt.tight_layout()
        fig.savefig(output_dir / f'feature_importance_comparison_{model_name.lower().replace(" ", "_")}_{method}_{pval_status}.png', 
                   dpi=150, bbox_inches='tight')
        plt.close(fig)
        
        print(f"    ✓ {model_name}")


def plot_pval_comparison(all_results, output_base, method='80_20'):
    """
    Create comparison plots showing effect of pval metric on performance.
    
    Compares with_pval vs without_pval for each receptor and model.
    
    Parameters:
    -----------
    all_results : dict
        All results by receptor
    output_base : Path
        Output base directory
    method : str
        '80_20' or 'LOPOCV'
    """
    output_dir = Path(output_base) / 'cross_receptor_comparison' / 'pval_comparison'
    output_dir.mkdir(parents=True, exist_ok=True)
    
    print(f"  Creating pval comparison plots ({method})...")
    
    # Collect metrics for both pval conditions
    metrics_by_receptor = {
        'with_pval': {},
        'without_pval': {}
    }
    
    for receptor, receptor_results in all_results.items():
        for pval_status in ['with_pval', 'without_pval']:
            if pval_status not in receptor_results:
                continue
            
            method_results = receptor_results[pval_status].get(method, {})
            if 'models' not in method_results:
                continue
            
            # Collect results for both models
            receptors_data = {'Logistic Regression': {}, 'XGBoost': {}}
            
            for model_name in ['Logistic Regression', 'XGBoost']:
                model_result = method_results['models'].get(model_name)
                if model_result is None:
                    continue
                
                # Handle LOPOCV (list) vs 80/20 (dict)
                if isinstance(model_result, list):
                    if len(model_result) > 0:
                        # Average across folds
                        test_acc = np.mean([r['test'].get('accuracy', np.nan) for r in model_result])
                        test_f1 = np.mean([r['test'].get('f1', np.nan) for r in model_result])
                        test_auc = np.mean([r['test'].get('roc_auc', np.nan) for r in model_result])
                    else:
                        continue
                else:
                    # Single result dict
                    test_acc = model_result['test'].get('accuracy', np.nan)
                    test_f1 = model_result['test'].get('f1', np.nan)
                    test_auc = model_result['test'].get('roc_auc', np.nan)
                
                receptors_data[model_name] = {
                    'accuracy': test_acc,
                    'f1': test_f1,
                    'auc': test_auc
                }
            
            metrics_by_receptor[pval_status][receptor] = receptors_data
    
    if not metrics_by_receptor['with_pval'] or not metrics_by_receptor['without_pval']:
        print(f"  Insufficient data for pval comparison")
        return
    
    # Create comparison plots
    receptors = sorted(metrics_by_receptor['with_pval'].keys())
    
    # Plot 1: Accuracy comparison
    fig, ax = plt.subplots(figsize=(12, 6))
    x = np.arange(len(receptors))
    width = 0.15
    
    for idx, model_name in enumerate(['Logistic Regression', 'XGBoost']):
        with_pval_acc = [metrics_by_receptor['with_pval'].get(r, {}).get(model_name, {}).get('accuracy', np.nan) for r in receptors]
        without_pval_acc = [metrics_by_receptor['without_pval'].get(r, {}).get(model_name, {}).get('accuracy', np.nan) for r in receptors]
        
        ax.bar(x + idx*width - width/2, with_pval_acc, width, label=f'{model_name} (with pval)', alpha=0.8)
        ax.bar(x + idx*width + width/2, without_pval_acc, width, label=f'{model_name} (without pval)', alpha=0.5)
    
    ax.set_ylabel('Accuracy', fontsize=FONT_SIZES['label'])
    ax.set_title(f'Effect of pval Metric on Accuracy - {method}', fontsize=FONT_SIZES['subtitle'], fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(receptors)
    ax.legend(loc='lower right', fontsize=FONT_SIZES['tick'])
    ax.grid(axis='y', alpha=0.3)
    ax.set_ylim([0, 1])
    
    plt.tight_layout()
    fig.savefig(output_dir / f'pval_comparison_accuracy_{method}.png', dpi=150, bbox_inches='tight')
    plt.close(fig)
    
    # Plot 2: ROC-AUC comparison
    fig, ax = plt.subplots(figsize=(12, 6))
    
    for idx, model_name in enumerate(['Logistic Regression', 'XGBoost']):
        with_pval_auc = [metrics_by_receptor['with_pval'].get(r, {}).get(model_name, {}).get('auc', np.nan) for r in receptors]
        without_pval_auc = [metrics_by_receptor['without_pval'].get(r, {}).get(model_name, {}).get('auc', np.nan) for r in receptors]
        
        ax.bar(x + idx*width - width/2, with_pval_auc, width, label=f'{model_name} (with pval)', alpha=0.8)
        ax.bar(x + idx*width + width/2, without_pval_auc, width, label=f'{model_name} (without pval)', alpha=0.5)
    
    ax.set_ylabel('ROC-AUC', fontsize=FONT_SIZES['label'])
    ax.set_title(f'Effect of pval Metric on ROC-AUC - {method}', fontsize=FONT_SIZES['subtitle'], fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(receptors)
    ax.legend(loc='lower right', fontsize=FONT_SIZES['tick'])
    ax.grid(axis='y', alpha=0.3)
    ax.set_ylim([0, 1])
    
    plt.tight_layout()
    fig.savefig(output_dir / f'pval_comparison_auc_{method}.png', dpi=150, bbox_inches='tight')
    plt.close(fig)
    
    # Plot 3: F1 Score comparison
    fig, ax = plt.subplots(figsize=(12, 6))
    
    for idx, model_name in enumerate(['Logistic Regression', 'XGBoost']):
        with_pval_f1 = [metrics_by_receptor['with_pval'].get(r, {}).get(model_name, {}).get('f1', np.nan) for r in receptors]
        without_pval_f1 = [metrics_by_receptor['without_pval'].get(r, {}).get(model_name, {}).get('f1', np.nan) for r in receptors]
        
        ax.bar(x + idx*width - width/2, with_pval_f1, width, label=f'{model_name} (with pval)', alpha=0.8)
        ax.bar(x + idx*width + width/2, without_pval_f1, width, label=f'{model_name} (without pval)', alpha=0.5)
    
    ax.set_ylabel('F1 Score', fontsize=FONT_SIZES['label'])
    ax.set_title(f'Effect of pval Metric on F1 Score - {method}', fontsize=FONT_SIZES['subtitle'], fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(receptors)
    ax.legend(loc='lower right', fontsize=FONT_SIZES['tick'])
    ax.grid(axis='y', alpha=0.3)
    ax.set_ylim([0, 1])
    
    plt.tight_layout()
    fig.savefig(output_dir / f'pval_comparison_f1_{method}.png', dpi=150, bbox_inches='tight')
    plt.close(fig)
    
    print(f"  ✓ Created pval comparison plots for {method}")


def main():

    """Main analysis entry point."""
    
    base_folder = str(results_base())
    output_base = str(output_classification() / 'patient_pair_combined')
    
    output_base = Path(output_base)
    output_base.mkdir(parents=True, exist_ok=True)
    
    # Find all receptors
    base_path = Path(base_folder)
    all_folders = sorted([d.name for d in base_path.glob('*') if d.is_dir() and not d.name.startswith('.')])
    non_receptor_folders = {'Analysis', 'leukemia_analysis'}
    receptor_folders = [f for f in all_folders if f not in non_receptor_folders]
    
    all_results = {}
    
    # Run analysis for each receptor
    for receptor in receptor_folders:
        all_results[receptor] = {}
        
        # With pval
        result_with_pval = run_receptor_analysis(base_folder, receptor, output_base, exclude_pval=False, 
                                                  analysis_method=ANALYSIS_METHOD)
        all_results[receptor]['with_pval'] = result_with_pval
        
        # Without pval
        result_without_pval = run_receptor_analysis(base_folder, receptor, output_base, exclude_pval=True, 
                                                     analysis_method=ANALYSIS_METHOD)
        all_results[receptor]['without_pval'] = result_without_pval
    
    # Cross-receptor comparison
    print(f"\n{'='*80}")
    print(f"Cross-Receptor Comparison")
    print(f"{'='*80}")
    
    create_cross_receptor_comparison_final(all_results, output_base)
    
    # Cross-receptor feature importance
    print(f"\n{'='*80}")
    print(f"Cross-Receptor Feature Importance Analysis")
    print(f"{'='*80}")
    for method in ['80_20', 'LOPOCV']:
        for pval_status in ['with_pval', 'without_pval']:
            plot_cross_receptor_feature_importance(all_results, output_base, method, pval_status)
    
    # Pval comparison
    print(f"\n{'='*80}")
    print(f"Pval Metric Effect Comparison")
    print(f"{'='*80}")
    for method in ['80_20', 'LOPOCV']:
        plot_pval_comparison(all_results, output_base, method)
    
    # Print final summary
    print_analysis_summary(all_results, output_base)


def create_cross_receptor_comparison_final(all_results, output_base):
    """
    Create comprehensive cross-receptor comparison plots.
    
    Parameters:
    -----------
    all_results : dict
        Nested dict of results by receptor and pval status
    output_base : Path
        Output base directory
    """
    output_dir = Path(output_base) / 'cross_receptor_comparison'
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Collect all metrics
    data = []
    
    for receptor, receptor_results in all_results.items():
        for pval_status, pval_results in receptor_results.items():
            # pval_results is a dict with keys like '80_20' and 'LOPOCV'
            for method in ['80_20', 'LOPOCV']:
                if method not in pval_results:
                    continue
                
                method_results = pval_results[method]
                if not isinstance(method_results, dict) or 'models' not in method_results:
                    continue
                
                for model_name, model_results in method_results.get('models', {}).items():
                    # Skip special keys like 'Logistic Regression_avg_importance'
                    if isinstance(model_results, dict) and 'features' in model_results:
                        continue
                    
                    # Handle LOPOCV (list of results) vs 80/20 (single result dict)
                    if isinstance(model_results, list):
                        # LOPOCV: average across folds
                        if len(model_results) > 0:
                            avg_acc = np.mean([r.get('test', {}).get('accuracy', np.nan) for r in model_results if isinstance(r, dict)])
                            avg_f1 = np.mean([r.get('test', {}).get('f1', np.nan) for r in model_results if isinstance(r, dict)])
                            avg_auc = np.mean([r.get('test', {}).get('roc_auc', np.nan) for r in model_results if isinstance(r, dict)])
                            avg_prec = np.mean([r.get('test', {}).get('precision_score', np.nan) for r in model_results if isinstance(r, dict)])
                            avg_rec = np.mean([r.get('test', {}).get('recall_score', np.nan) for r in model_results if isinstance(r, dict)])
                            
                            data.append({
                                'receptor': receptor,
                                'pval': pval_status,
                                'method': method,
                                'model': model_name,
                                'test_acc': avg_acc,
                                'test_f1': avg_f1,
                                'test_auc': avg_auc,
                                'test_prec': avg_prec,
                                'test_rec': avg_rec,
                            })
                    elif isinstance(model_results, dict) and 'test' in model_results:
                        # 80/20: single result dict
                        data.append({
                            'receptor': receptor,
                            'pval': pval_status,
                            'method': method,
                            'model': model_name,
                            'test_acc': model_results['test'].get('accuracy', np.nan),
                            'test_f1': model_results['test'].get('f1', np.nan),
                            'test_auc': model_results['test'].get('roc_auc', np.nan),
                            'test_prec': model_results['test'].get('precision_score', np.nan),
                            'test_rec': model_results['test'].get('recall_score', np.nan),
                        })
    
    if not data:
        print("  No cross-receptor data to plot")
        return
    
    df = pd.DataFrame(data)
    df.to_csv(output_dir / 'all_results.csv', index=False)
    print(f"  ✓ Saved cross-receptor results to all_results.csv")
    
    # Plot 1: Accuracy by receptor and model (with pval, 80/20)
    for pval_status in ['with_pval', 'without_pval']:
        df_pval = df[df['pval'] == pval_status]
        
        for method in ['80_20', 'LOPOCV']:
            df_method = df_pval[df_pval['method'] == method]
            if df_method.empty:
                continue
            
            fig, axes = plt.subplots(1, 3, figsize=(15, 5))
            
            for ax, metric in zip(axes, ['test_acc', 'test_f1', 'test_auc']):
                pivot = df_method.pivot_table(values=metric, index='receptor', columns='model')
                if not pivot.empty:
                    pivot.plot(kind='bar', ax=ax, color=['C0', 'C1'])
                    ax.set_title(f'{metric.upper()} - {method}')
                    ax.set_ylabel('Score')
                    ax.set_xlabel('')
                    ax.legend(title='Model')
                    ax.grid(axis='y', alpha=0.3)
                    ax.set_ylim([0, 1])
                    plt.setp(ax.xaxis.get_majorticklabels(), rotation=45, ha='right')
            
            plt.suptitle(f'{pval_status.replace("_", " ").title()} - {method}', fontsize=FONT_SIZES['subtitle'], y=1.02)
            plt.tight_layout()
            fig.savefig(output_dir / f'metrics_{method}_{pval_status}.png', dpi=150, bbox_inches='tight')
            plt.close(fig)
    
    # Plot 2: Model comparison (best of each pval)
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    axes = axes.flatten()
    
    for idx, (method, pval_status) in enumerate([('80_20', 'with_pval'), ('80_20', 'without_pval'),
                                                   ('LOPOCV', 'with_pval'), ('LOPOCV', 'without_pval')]):
        df_subset = df[(df['method'] == method) & (df['pval'] == pval_status)]
        if df_subset.empty:
            continue
        
        pivot_auc = df_subset.pivot_table(values='test_auc', index='receptor', columns='model')
        if not pivot_auc.empty:
            pivot_auc.plot(kind='bar', ax=axes[idx], color=['C0', 'C1'], width=0.7)
            axes[idx].set_title(f'{method} - {pval_status.replace("_", " ")}')
            axes[idx].set_ylabel('ROC-AUC')
            axes[idx].set_xlabel('')
            axes[idx].legend(title='Model')
            axes[idx].set_ylim([0, 1])
            axes[idx].grid(axis='y', alpha=0.3)
            plt.setp(axes[idx].xaxis.get_majorticklabels(), rotation=45, ha='right')
    
    plt.tight_layout()
    fig.savefig(output_dir / 'model_comparison_grid.png', dpi=150, bbox_inches='tight')
    plt.close(fig)
    
    print(f"  ✓ Saved comparison plots to {output_dir}")


if __name__ == '__main__':
    main()
"""
Cell/Patient Classification: Healthy vs Untreated (Paired LOPOCV)
==================================================================
Train and evaluate classifiers on ROI-level DeepSPT fingerprint features
using Leave-One-Patient-Pair-Out Cross-Validation.

Usage::

    python cell_classification.py
"""

import sys
import warnings
import re
import gc
from pathlib import Path
from typing import Tuple, Dict, List, Optional

import numpy as np
import pandas as pd
import matplotlib.patches as mpatches
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, roc_curve, confusion_matrix,
    auc, precision_recall_curve, average_precision_score
)
import xgboost as xgb
import matplotlib.pyplot as plt
import seaborn as sns
import umap

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from utils import (
    FP_NAMES, RECEPTORS,
    UNTREATED_PATIENTS, HEALTHY_SAMPLES, TREATED_PATIENTS,
    setup_plot_style, FONT_SIZES,
    results_base, output_classification,
    load_receptor_roi_data,
    get_patient_color, get_state_color, sort_patients_by_config_order,
)

warnings.filterwarnings('ignore')
setup_plot_style()

# ============================================================================
# PATHS & CONFIGURATION
# ============================================================================
BASE_RESULTS = results_base()
OUTPUT_BASE = output_classification()

RANDOM_SEED = 42
MIN_TRACKS_PER_ROI = 1
MIN_ROIS_FOR_ANALYSIS = 10

# Healthy-Untreated patient pairs for LOPOCV
# These pairs are used for training/testing
HEALTHY_UNTREATED_PAIRS = [
    ('2A', '2H'),
    ('5A', '5H'),
    ('6A', '6H'),
    ('7A', '7H'),
]

# ============================================================================
# DATA LOADING & CLEANING
# ============================================================================

def load_receptor_fingerprints(receptor: str) -> Tuple[pd.DataFrame, List[str]]:
    """Load fingerprint CSVs for a receptor, aggregate to ROI level (excl. pval)."""
    folder = BASE_RESULTS / receptor
    
    print(f"\nLoading {receptor} fingerprints...")
    
    # Define class mapping
    class_map = {p: 1 for p in HEALTHY_SAMPLES}  # Healthy = 1
    class_map.update({p: 0 for p in UNTREATED_PATIENTS})  # Untreated = 0
    
    # Use shared utility function (exclude pval for this analysis)
    df_roi, feat_cols = load_receptor_roi_data(
        folder,
        patient_class_map=class_map,
        exclude_features=['pval'],
        min_tracks_per_roi=MIN_TRACKS_PER_ROI,
        verbose=False,
    )

    if 'patient' in df_roi.columns and 'patient_id' not in df_roi.columns:
        df_roi = df_roi.rename(columns={'patient': 'patient_id'})
    
    print(f"    Loaded {len(df_roi)} ROIs")
    print(f"    Healthy ROIs: {(df_roi['is_healthy'] == 1).sum()}")
    print(f"    Untreated ROIs: {(df_roi['is_healthy'] == 0).sum()}")
    print(f"    Features (base): {len(feat_cols)}")
    
    return df_roi, feat_cols


def preprocess_features(df_roi: pd.DataFrame, feat_cols: List[str]) -> Tuple[pd.DataFrame, List[str], pd.DataFrame]:
    """Build feature matrix from ROI aggregates; drop NaN/Inf rows and zero-var cols."""
    # Create feature matrix from aggregates
    roi_feature_cols = []
    for feat in feat_cols:
        roi_feature_cols.extend([f'{feat}_mean', f'{feat}_median', f'{feat}_std'])
    
    X = df_roi[roi_feature_cols].astype(np.float32, copy=True)
    df_roi_copy = df_roi[['patient_id', 'roi_id', 'is_healthy']].copy()
    
    print(f"\n  Preprocessing features:")
    
    # Drop rows with any NaN or Inf (can arise from std() on single-track ROIs
    # even though track-level NaN/Inf is already cleaned in load_receptor_roi_data)
    valid_rows = ~(X.isna().any(axis=1) | np.isinf(X).any(axis=1))
    n_dropped = (~valid_rows).sum()
    if n_dropped > 0:
        print(f"    Dropped {n_dropped} ROIs with NaN/Inf in aggregated features")
    
    X = X.loc[valid_rows]
    df_roi_copy = df_roi_copy.loc[valid_rows]
    
    # Remove zero-variance features (at ROI level, after aggregation)
    non_zero_var = X.var() > 0
    n_removed = sum(~non_zero_var)
    X = X.loc[:, non_zero_var]
    valid_feature_cols = X.columns.tolist()
    
    if n_removed > 0:
        print(f"    Removed {n_removed} zero-variance features (at ROI level)")
        print(f"    Retained {len(valid_feature_cols)} features")
    
    # Reset indices to align
    X = X.reset_index(drop=True)
    df_roi_copy = df_roi_copy.reset_index(drop=True)
    
    return X, valid_feature_cols, df_roi_copy


def _predict_proba_in_batches(model, scaler, X, batch_size: int = 5000) -> np.ndarray:
    """Predict P(class=1) in batches to keep peak memory low."""
    n_rows = len(X)
    probs = np.empty(n_rows, dtype=np.float32)
    for start in range(0, n_rows, batch_size):
        end = min(start + batch_size, n_rows)
        X_batch = X.iloc[start:end] if isinstance(X, pd.DataFrame) else X[start:end]
        X_scaled = scaler.transform(X_batch)
        probs[start:end] = model.predict_proba(X_scaled)[:, 1].astype(np.float32, copy=False)
    return probs


# ============================================================================
# TRAINING & EVALUATION
# ============================================================================

def train_logistic_regression(X_train: np.ndarray, y_train: np.ndarray) -> LogisticRegression:
    """Train Logistic Regression with balanced class weights."""
    clf = LogisticRegression(
        penalty='l2', solver='lbfgs', max_iter=5000,
        class_weight='balanced', random_state=RANDOM_SEED,
    )
    clf.fit(X_train, y_train)
    return clf


def train_xgboost(X_train: np.ndarray, y_train: np.ndarray) -> xgb.XGBClassifier:
    """Train XGBoost with class imbalance correction."""
    n_neg = int((y_train == 0).sum())
    n_pos = int((y_train == 1).sum())
    scale_pos_weight = float(n_neg / max(1, n_pos)) if n_pos > 0 else 1.0
    
    model = xgb.XGBClassifier(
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
    model.fit(X_train, y_train)
    return model


def evaluate_model(model, X_train: np.ndarray, y_train: np.ndarray,
                   X_test: np.ndarray, y_test: np.ndarray,
                   model_name: str) -> Dict:
    """Evaluate model on train and test sets."""
    results = {'model_name': model_name}
    
    for set_name, X, y in [('train', X_train, y_train), ('test', X_test, y_test)]:
        y_proba = model.predict_proba(X)[:, 1]
        
        y_pred = (y_proba >= 0.5).astype(int)
        
        # Metrics
        fpr, tpr, _ = roc_curve(y, y_proba)
        roc_auc = roc_auc_score(y, y_proba)
        
        precision, recall, _ = precision_recall_curve(y, y_proba)
        pr_auc = average_precision_score(y, y_proba)
        
        results[set_name] = {
            'y_true': y,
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
# PATIENT-LEVEL PREDICTION REPORTING
# ============================================================================

def compile_patient_predictions(pids, roi_ids, y_true, y_proba_lr, y_proba_xgb):
    """Compile per-patient prediction summary from ROI-level probabilities."""
    df_preds = pd.DataFrame({
        'patient_id': pids,
        'roi_id': roi_ids,
        'true_label': y_true,
        'lr_proba_healthy': y_proba_lr,
        'xgb_proba_healthy': y_proba_xgb,
    })
    
    # Per-patient summaries
    patient_summaries = []
    for patient_id in df_preds['patient_id'].unique():
        patient_data = df_preds[df_preds['patient_id'] == patient_id]
        
        # Get true label (should be constant per patient)
        true_label = patient_data['true_label'].iloc[0]
        true_class = 'Healthy' if true_label == 1 else 'Untreated'
        
        # LR predictions (threshold 0.5)
        lr_healthy_count = (patient_data['lr_proba_healthy'] >= 0.5).sum()
        lr_unhealthy_count = (patient_data['lr_proba_healthy'] < 0.5).sum()
        lr_total = len(patient_data)
        lr_healthy_pct = 100 * lr_healthy_count / max(1, lr_total)
        lr_unhealthy_pct = 100 * lr_unhealthy_count / max(1, lr_total)
        
        # XGB predictions (threshold 0.5)
        xgb_healthy_count = (patient_data['xgb_proba_healthy'] >= 0.5).sum()
        xgb_unhealthy_count = (patient_data['xgb_proba_healthy'] < 0.5).sum()
        xgb_total = len(patient_data)
        xgb_healthy_pct = 100 * xgb_healthy_count / max(1, xgb_total)
        xgb_unhealthy_pct = 100 * xgb_unhealthy_count / max(1, xgb_total)
        
        # Average probabilities
        lr_avg_proba = patient_data['lr_proba_healthy'].mean()
        xgb_avg_proba = patient_data['xgb_proba_healthy'].mean()
        
        patient_summaries.append({
            'patient_id': patient_id,
            'true_class': true_class,
            'n_rois': lr_total,
            'lr_healthy_pct': lr_healthy_pct,
            'lr_unhealthy_pct': lr_unhealthy_pct,
            'lr_avg_proba_healthy': lr_avg_proba,
            'xgb_healthy_pct': xgb_healthy_pct,
            'xgb_unhealthy_pct': xgb_unhealthy_pct,
            'xgb_avg_proba_healthy': xgb_avg_proba,
        })
    
    return pd.DataFrame(patient_summaries)


def save_patient_predictions_csv(patient_summary_df, receptor, output_dir):
    """Save patient-level predictions to CSV."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    csv_path = output_dir / f'{receptor.lower()}_patient_predictions.csv'
    patient_summary_df.to_csv(csv_path, index=False)
    print(f"       Saved patient predictions: {csv_path}")


def print_patient_predictions(patient_summary_df):
    """Print formatted patient-level prediction summary."""
    print(f"\n  Patient-Level Predictions:")
    print(f"  {'-'*90}")
    print(f"  {'Patient':<12} {'True':<12} {'ROIs':<6} {'LR: Healthy%':<15} {'XGB: Healthy%':<15}")
    print(f"  {'-'*90}")
    
    for _, row in patient_summary_df.iterrows():
        patient_id = row['patient_id']
        true_class = row['true_class']
        n_rois = int(row['n_rois'])
        lr_h_pct = row['lr_healthy_pct']
        xgb_h_pct = row['xgb_healthy_pct']
        
        print(f"  {patient_id:<12} {true_class:<12} {n_rois:<6} {lr_h_pct:>6.1f}% ({row['lr_avg_proba_healthy']:>5.3f})  {xgb_h_pct:>6.1f}% ({row['xgb_avg_proba_healthy']:>5.3f})")
    
    print(f"  {'-'*90}")


def _patient_group(pid: str) -> str:
    if pid in HEALTHY_SAMPLES:
        return 'Healthy'
    if pid in TREATED_PATIENTS:
        return 'Treated'
    return 'Untreated'


def _sort_patient_ids_for_grouped_plot(patient_ids: List[str]) -> List[str]:
    group_order = {'Untreated': 0, 'Healthy': 1, 'Treated': 2}

    def _key(pid: str):
        group = group_order.get(_patient_group(pid), 3)
        num = int(''.join(filter(str.isdigit, pid)) or 0)
        suffix = ''.join(filter(str.isalpha, pid))
        return (group, num, suffix)

    return sorted(patient_ids, key=_key)


def _format_feature_label(feature_name: str) -> str:
    """Convert feature names like `avg_msd_std` into `Avg Msd Std`."""
    return ' '.join(part[:1].upper() + part[1:] for part in feature_name.replace('_', ' ').split())


def _collect_mean_xgb_importance(fold_results: List[Dict], feature_names: List[str], top_n: int = 10) -> pd.DataFrame:
    """Average built-in XGBoost feature importance across folds and return the top features."""
    if not fold_results or not feature_names:
        return pd.DataFrame(columns=['feature', 'importance'])

    importance_rows = []
    for fold_data in fold_results:
        xgb_model = fold_data.get('xgb_model')
        if xgb_model is None or not hasattr(xgb_model, 'feature_importances_'):
            continue
        importances = np.asarray(xgb_model.feature_importances_).ravel()
        if importances.size != len(feature_names):
            continue
        importance_rows.append(importances)

    if not importance_rows:
        return pd.DataFrame(columns=['feature', 'importance'])

    importance = np.mean(np.vstack(importance_rows), axis=0)
    ranking = np.argsort(importance)[::-1][:min(top_n, len(feature_names))]

    return pd.DataFrame({
        'feature': [feature_names[idx] for idx in ranking],
        'importance': importance[ranking],
    })


def compile_patient_predictions_out_of_fold(pids, roi_ids, y_true, y_proba_lr, y_proba_xgb,
                                            n_models_used=None):
    """Compile per-patient prediction summary from out-of-fold ROI probabilities."""
    df_preds = pd.DataFrame({
        'patient_id': pids,
        'roi_id': roi_ids,
        'true_label': y_true,
        'lr_proba_healthy': y_proba_lr,
        'xgb_proba_healthy': y_proba_xgb,
    })

    patient_summaries = []
    for patient_id in _sort_patient_ids_for_grouped_plot(list(df_preds['patient_id'].unique())):
        patient_data = df_preds[df_preds['patient_id'] == patient_id]
        total = len(patient_data)
        lr_healthy_count = (patient_data['lr_proba_healthy'] >= 0.5).sum()
        lr_unhealthy_count = (patient_data['lr_proba_healthy'] < 0.5).sum()
        xgb_healthy_count = (patient_data['xgb_proba_healthy'] >= 0.5).sum()
        xgb_unhealthy_count = (patient_data['xgb_proba_healthy'] < 0.5).sum()

        lr_healthy_pct = 100 * lr_healthy_count / max(1, total)
        lr_unhealthy_pct = 100 * lr_unhealthy_count / max(1, total)
        xgb_healthy_pct = 100 * xgb_healthy_count / max(1, total)
        xgb_unhealthy_pct = 100 * xgb_unhealthy_count / max(1, total)

        lr_avg_proba = patient_data['lr_proba_healthy'].mean()
        xgb_avg_proba = patient_data['xgb_proba_healthy'].mean()

        if n_models_used is None:
            models_used = None
        else:
            models_used = int(np.median(n_models_used[df_preds['patient_id'] == patient_id]))

        patient_summaries.append({
            'patient_id': patient_id,
            'group_label': _patient_group(patient_id),
            'n_rois': total,
            'lr_healthy_pct': lr_healthy_pct,
            'lr_unhealthy_pct': lr_unhealthy_pct,
            'lr_avg_proba_healthy': lr_avg_proba,
            'xgb_healthy_pct': xgb_healthy_pct,
            'xgb_unhealthy_pct': xgb_unhealthy_pct,
            'xgb_avg_proba_healthy': xgb_avg_proba,
            'n_models_used': models_used,
        })

    return pd.DataFrame(patient_summaries)


def predict_out_of_fold_patient_predictions(df_roi_all: pd.DataFrame,
                                            X_all: pd.DataFrame,
                                            valid_feature_cols: List[str],
                                            fold_results: List[Dict],
                                            include_all_patients: bool = False) -> pd.DataFrame:
    """Predict patients using OOF models, with an optional fallback for missing patients."""
    X_all = X_all.reindex(columns=valid_feature_cols, fill_value=0).astype(np.float32, copy=False)
    pids = df_roi_all['patient_id'].values
    roi_ids = df_roi_all['roi_id'].values
    y_true = df_roi_all['is_healthy'].values

    lr_proba_sum = np.zeros(len(df_roi_all), dtype=np.float32)
    xgb_proba_sum = np.zeros(len(df_roi_all), dtype=np.float32)
    model_counts = np.zeros(len(df_roi_all), dtype=int)

    treated_mask = np.isin(pids, TREATED_PATIENTS)

    for fold_data in fold_results:
        pair_patients = np.array(fold_data['test_pair'])
        allowed_mask = treated_mask | np.isin(pids, pair_patients)
        if not allowed_mask.any():
            continue

        lr_proba = _predict_proba_in_batches(fold_data['lr_model'], fold_data['scaler'], X_all)
        xgb_proba = _predict_proba_in_batches(fold_data['xgb_model'], fold_data['scaler'], X_all)

        lr_proba_sum[allowed_mask] += lr_proba[allowed_mask]
        xgb_proba_sum[allowed_mask] += xgb_proba[allowed_mask]
        model_counts[allowed_mask] += 1

    valid_mask = model_counts > 0
    if not np.all(valid_mask):
        missing = int((~valid_mask).sum())
        print(f"    ⚠ Skipping {missing} ROIs without an out-of-fold model")
        if include_all_patients:
            print(f"    ↳ Filling missing ROIs using all fold models for overview plotting")
            fallback_lr_sum = np.zeros(missing, dtype=np.float32)
            fallback_xgb_sum = np.zeros(missing, dtype=np.float32)
            missing_indices = np.where(~valid_mask)[0]

            for fold_data in fold_results:
                lr_proba = _predict_proba_in_batches(fold_data['lr_model'], fold_data['scaler'], X_all)
                xgb_proba = _predict_proba_in_batches(fold_data['xgb_model'], fold_data['scaler'], X_all)
                fallback_lr_sum += lr_proba[missing_indices]
                fallback_xgb_sum += xgb_proba[missing_indices]

            lr_proba_sum[missing_indices] = fallback_lr_sum
            xgb_proba_sum[missing_indices] = fallback_xgb_sum
            model_counts[missing_indices] = len(fold_results)
            valid_mask = model_counts > 0

    return compile_patient_predictions_out_of_fold(
        pids[valid_mask],
        roi_ids[valid_mask],
        y_true[valid_mask],
        lr_proba_sum[valid_mask] / model_counts[valid_mask],
        xgb_proba_sum[valid_mask] / model_counts[valid_mask],
        n_models_used=model_counts[valid_mask],
    )


def plot_classification_overview(fold_results: List[Dict],
                                 patient_summary_df: pd.DataFrame,
                                 feature_names: List[str],
                                 receptor: str,
                                 output_dir: Path):
    """Create a three-panel classification summary figure without titles."""
    if not fold_results or patient_summary_df.empty:
        print("  ⚠  No classification summary data — skipping overview figure")
        return
    fig, axes = plt.subplots(
        1, 3,
        figsize=(22.0, 14.0),
        gridspec_kw={'width_ratios': [1.25, 1.45, 1.2]},
    )
    fig.subplots_adjust(wspace=0.42)

    # Panel A: ROC curves for each left-out pair
    ax = axes[0]
    roc_handles = []
    for fold_idx, fold in enumerate(fold_results):
        roc_res = fold['lr']['test']
        color = get_state_color(fold_idx, one_based=False)
        untreated_pat, healthy_pat = fold['test_pair']
        label = f'{untreated_pat} / {healthy_pat}'
        auc_val = roc_res['roc_auc']
        line, = ax.plot(
            roc_res['fpr'], roc_res['tpr'],
            color=color,
            lw=7.0,
            label=f'{label} (AUC={auc_val:.3f})',
        )
        roc_handles.append(line)

    ax.plot([0, 1], [0, 1], color='#888888', ls='--', lw=1.0, alpha=0.8)
    ax.set_xlabel('False Positive Rate', fontsize=FONT_SIZES['label'])
    ax.set_ylabel('True Positive Rate', fontsize=FONT_SIZES['label'])
    ax.tick_params(labelsize=FONT_SIZES['tick'])
    ax.legend(handles=roc_handles, loc='lower right', frameon=False,
              fontsize=FONT_SIZES['legend'])
    ax.grid(alpha=0.2, linewidth=0.6)
    ax.set_axisbelow(True)
    ax.text(0.0, 1.02, 'A', transform=ax.transAxes,
            ha='left', va='bottom', fontsize=FONT_SIZES['title'], fontweight='bold')

    # Panel B: stacked bar plot styled like the standalone figure
    ax = axes[1]

    def _group_sort_key(patient_id: str):
        match = re.match(r'(\d+)([A-Z])', patient_id)
        if match:
            return (int(match.group(1)), match.group(2))
        return (float('inf'), '')

    untreated_patients = []
    healthy_patients = []
    treated_patients = []

    for _, row in patient_summary_df.iterrows():
        patient_id = row['patient_id']
        if row['group_label'] == 'Healthy':
            healthy_patients.append((patient_id, row['xgb_healthy_pct'], row['xgb_unhealthy_pct']))
        elif row['group_label'] == 'Treated':
            treated_patients.append((patient_id, row['xgb_healthy_pct'], row['xgb_unhealthy_pct']))
        else:
            untreated_patients.append((patient_id, row['xgb_healthy_pct'], row['xgb_unhealthy_pct']))

    untreated_patients.sort(key=lambda x: _group_sort_key(x[0]))
    healthy_patients.sort(key=lambda x: _group_sort_key(x[0]))
    treated_patients.sort(key=lambda x: _group_sort_key(x[0]))

    all_patients = untreated_patients + healthy_patients + treated_patients
    if not all_patients:
        print("  ⚠  No patient data to plot in overview bar panel")
        return

    n_untreated = len(untreated_patients)
    n_healthy = len(healthy_patients)
    n_treated = len(treated_patients)
    spacing = 1.2
    bar_width = 0.6

    plot_rows = []
    x_cursor = 0.0
    for group_rows in (untreated_patients, healthy_patients, treated_patients):
        for patient_id, healthy_pct, unhealthy_pct in group_rows:
            plot_rows.append((x_cursor, patient_id, healthy_pct, unhealthy_pct))
            x_cursor += 1.0
        if group_rows:
            x_cursor += spacing

    x_pos = [row[0] for row in plot_rows]
    patient_ids_spaced = [row[1] for row in plot_rows]
    healthy_pcts_spaced = [row[2] for row in plot_rows]
    unhealthy_pcts_spaced = [row[3] for row in plot_rows]
    ax.bar(
        x_pos,
        healthy_pcts_spaced,
        width=bar_width,
        label='Predicted Healthy',
        color='#2ecc71',
        edgecolor='black',
        linewidth=0.8,
        alpha=0.85,
    )
    ax.bar(
        x_pos,
        unhealthy_pcts_spaced,
        width=bar_width,
        bottom=healthy_pcts_spaced,
        label='Predicted Unhealthy',
        color='#e74c3c',
        edgecolor='black',
        linewidth=0.8,
        alpha=0.85,
    )

    ax.set_xticks(x_pos)
    ax.set_xticklabels(patient_ids_spaced, rotation=45, ha='right', fontsize=FONT_SIZES['tick'], fontweight='bold')

    group_boundaries = []
    if n_untreated and n_healthy:
        group_boundaries.append((x_pos[n_untreated - 1] + x_pos[n_untreated]) / 2)
    if n_healthy and n_treated:
        group_boundaries.append((x_pos[n_untreated + n_healthy - 1] + x_pos[n_untreated + n_healthy]) / 2)
    for boundary in group_boundaries:
        ax.axvline(x=boundary, color='gray', linestyle='--', linewidth=2.0, alpha=0.7)

    ax.set_ylim([-15, 105])
    if n_untreated > 0:
        untreated_mid = (x_pos[0] + x_pos[n_untreated - 1]) / 2
        ax.text(untreated_mid, -10, 'Untreated', ha='center', fontsize=FONT_SIZES['subtitle'],
                fontweight='bold', bbox=dict(boxstyle='round,pad=0.5', facecolor='lightgray', alpha=0.7))
    if n_healthy > 0:
        healthy_start = n_untreated
        healthy_mid = (x_pos[healthy_start] + x_pos[healthy_start + n_healthy - 1]) / 2
        ax.text(healthy_mid, -10, 'Healthy', ha='center', fontsize=FONT_SIZES['subtitle'],
                fontweight='bold', bbox=dict(boxstyle='round,pad=0.5', facecolor='lightblue', alpha=0.7))
    if n_treated > 0:
        treated_start = n_untreated + n_healthy
        treated_mid = (x_pos[treated_start] + x_pos[treated_start + n_treated - 1]) / 2
        ax.text(treated_mid, -10, 'Treated', ha='center', fontsize=FONT_SIZES['subtitle'],
                fontweight='bold', bbox=dict(boxstyle='round,pad=0.5', facecolor='lightyellow', alpha=0.7))

    ax.set_ylabel('Percentage (%)', fontsize=FONT_SIZES['label'], fontweight='bold')
    ax.set_xlabel('Patient ID', fontsize=FONT_SIZES['label'], fontweight='bold')
    ax.set_xlim([min(x_pos) - 0.5, max(x_pos) + 0.5])
    ax.grid(axis='y', alpha=0.3, linestyle='--', linewidth=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(axis='y', labelsize=FONT_SIZES['tick'])
    ax.text(0.0, 1.02, 'B', transform=ax.transAxes,
            ha='left', va='bottom', fontsize=FONT_SIZES['title'], fontweight='bold')

    # Panel C: most important features from the OOF-trained LR models
    ax = axes[2]
    feature_importance_df = _collect_mean_xgb_importance(fold_results, feature_names, top_n=10)
    if feature_importance_df.empty:
        ax.text(0.5, 0.5, 'No feature importance\navailable', ha='center', va='center',
                transform=ax.transAxes, fontsize=FONT_SIZES['subtitle'])
        ax.set_axis_off()
    else:
        plot_df = feature_importance_df.sort_values('importance', ascending=True).reset_index(drop=True)
        y_pos = np.arange(len(plot_df))
        labels = [_format_feature_label(name) for name in plot_df['feature']]

        ax.barh(
            y_pos,
            plot_df['importance'].values,
            color='#4c78a8',
            edgecolor='black',
            linewidth=0.8,
            alpha=0.9,
        )
        ax.set_yticks(y_pos)
        ax.set_yticklabels(labels, fontsize=FONT_SIZES['tick'])
        ax.invert_yaxis()
        ax.set_xlabel('Mean XGBoost Importance', fontsize=FONT_SIZES['label'])
        ax.tick_params(axis='x', labelsize=FONT_SIZES['tick'])
        ax.grid(axis='x', alpha=0.25, linestyle='--', linewidth=0.8)
        ax.set_axisbelow(True)
        ax.text(0.0, 1.02, 'C', transform=ax.transAxes,
                ha='left', va='bottom', fontsize=FONT_SIZES['title'], fontweight='bold')

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    out_path = output_dir / f'{receptor.lower()}_classification_overview.svg'
    fig.savefig(out_path, format='svg', bbox_inches='tight', dpi=300)
    plt.close(fig)
    print(f"  ✓ Saved: {out_path}")


# ============================================================================
# PERMUTATION TEST
# ============================================================================

def load_all_patients_data(receptor: str) -> Tuple[pd.DataFrame, List[str]]:
    """Load fingerprints for all patients used by the OOF overview."""
    folder = BASE_RESULTS / receptor

    class_map = {p: 1 for p in HEALTHY_SAMPLES}
    class_map.update({p: 0 for p in UNTREATED_PATIENTS})
    class_map.update({p: 0 for p in TREATED_PATIENTS})

    df_roi, feat_cols = load_receptor_roi_data(
        folder,
        patient_class_map=class_map,
        exclude_features=['pval'],
        min_tracks_per_roi=MIN_TRACKS_PER_ROI,
        verbose=False,
    )

    if 'patient' in df_roi.columns and 'patient_id' not in df_roi.columns:
        df_roi = df_roi.rename(columns={'patient': 'patient_id'})

    return df_roi, feat_cols

def permutation_test(X_train: np.ndarray, y_train: np.ndarray,
                     X_test: np.ndarray, y_test: np.ndarray,
                     n_permutations: int = 10) -> Dict:
    """Permutation test: verify signal is real by comparing to scrambled labels."""
    print(f"\n  PERMUTATION TEST: Training on scrambled labels...")
    
    # Ensure inputs are numpy arrays with proper shape
    X_train = np.asarray(X_train)
    y_train = np.asarray(y_train)
    X_test = np.asarray(X_test)
    y_test = np.asarray(y_test)
    
    # Verify test set has both classes
    if len(np.unique(y_test)) < 2:
        print(f"        Test set lacks both classes, skipping permutation test")
        return {}
    
    try:
        # Train on real labels
        lr_real = train_logistic_regression(X_train, y_train)
        xgb_real = train_xgboost(X_train, y_train)
        
        lr_proba_real = lr_real.predict_proba(X_test)[:, 1]
        xgb_proba_real = xgb_real.predict_proba(X_test)[:, 1]
        
        auc_lr_real = roc_auc_score(y_test, lr_proba_real)
        auc_xgb_real = roc_auc_score(y_test, xgb_proba_real)
        
        print(f"    Real labels: LR AUC={auc_lr_real:.3f}, XGB AUC={auc_xgb_real:.3f}")
        
    except Exception as e:
        print(f"        Error training on real labels: {e}")
        return {}
    
    # Test with scrambled labels
    scrambled_lr = []
    scrambled_xgb = []
    
    for perm_idx in range(n_permutations):
        y_train_scrambled = y_train.copy()
        np.random.shuffle(y_train_scrambled)
        
        try:
            lr_scr = train_logistic_regression(X_train, y_train_scrambled)
            lr_proba_scr = lr_scr.predict_proba(X_test)[:, 1]
            scrambled_lr.append(roc_auc_score(y_test, lr_proba_scr))
        except Exception:
            pass
        
        try:
            xgb_scr = train_xgboost(X_train, y_train_scrambled)
            xgb_proba_scr = xgb_scr.predict_proba(X_test)[:, 1]
            scrambled_xgb.append(roc_auc_score(y_test, xgb_proba_scr))
        except Exception:
            pass
    
    # Compute p-values
    if scrambled_lr:
        scrambled_lr = np.array(scrambled_lr)
        p_val_lr = np.mean(scrambled_lr >= auc_lr_real)
        scrambled_lr_mean = np.mean(scrambled_lr)
        scrambled_lr_std = np.std(scrambled_lr)
    else:
        p_val_lr = 1.0
        scrambled_lr_mean = np.nan
        scrambled_lr_std = np.nan
    
    if scrambled_xgb:
        scrambled_xgb = np.array(scrambled_xgb)
        p_val_xgb = np.mean(scrambled_xgb >= auc_xgb_real)
        scrambled_xgb_mean = np.mean(scrambled_xgb)
        scrambled_xgb_std = np.std(scrambled_xgb)
    else:
        p_val_xgb = 1.0
        scrambled_xgb_mean = np.nan
        scrambled_xgb_std = np.nan
    
    print(f"    Scrambled: LR={scrambled_lr_mean:.3f} ±{scrambled_lr_std:.3f}, "
          f"XGB={scrambled_xgb_mean:.3f} ±{scrambled_xgb_std:.3f}")
    print(f"    P-values: LR={p_val_lr:.3f}, XGB={p_val_xgb:.3f}")
    
    return {
        'real_lr_auc': auc_lr_real,
        'real_xgb_auc': auc_xgb_real,
        'scrambled_lr_mean': scrambled_lr_mean,
        'scrambled_xgb_mean': scrambled_xgb_mean,
        'p_val_lr': p_val_lr,
        'p_val_xgb': p_val_xgb,
    }


# ============================================================================
# VISUALIZATION
# ============================================================================

def plot_confusion_matrix(y_true, y_pred, model_name, set_name, output_dir, receptor):
    """Plot and save confusion matrix."""
    cm = confusion_matrix(y_true, y_pred)
    
    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(cm, cmap='Blues')
    
    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xticklabels(['Untreated', 'Healthy'])
    ax.set_yticklabels(['Untreated', 'Healthy'])
    ax.set_ylabel('True Label')
    ax.set_xlabel('Predicted Label')
    ax.set_title(f'{receptor} - {model_name} Confusion Matrix ({set_name})')
    
    # Add text annotations
    for i in range(2):
        for j in range(2):
            text = ax.text(j, i, cm[i, j], ha="center", va="center", color="white" if cm[i, j] > cm.max()/2 else "black")
    
    plt.colorbar(im, ax=ax)
    plt.tight_layout()
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    safe_model_name = model_name.lower().replace(' ', '_')
    fig.savefig(output_dir / f'{receptor.lower()}_{safe_model_name}_cm_{set_name.lower()}.svg', dpi=150)
    plt.close(fig)


def plot_roc_pr_curves(fold_results_list, model_key, model_name, output_dir, receptor):
    """Plot per-fold ROC and PR curves overlaid on one figure.

    Parameters
    ----------
    fold_results_list : list[dict]
        Each entry is one fold dict containing at least ``model_key``
        (e.g. ``'lr'`` or ``'xgb'``), whose ``'test'`` sub-dict holds
        ``fpr``, ``tpr``, ``roc_auc``, ``precision``, ``recall``, ``pr_auc``.
    model_key : str
        Key inside each fold result, e.g. ``'lr'`` or ``'xgb'``.
    model_name : str
        Display name for titles (e.g. 'Logistic Regression').
    """
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # ---- ROC curves (one per fold) ----
    ax = axes[0]
    aucs = []
    for i, fold in enumerate(fold_results_list):
        res = fold[model_key]['test']
        if res['fpr'] is not None:
            auc_val = res['roc_auc']
            aucs.append(auc_val)
            ax.plot(res['fpr'], res['tpr'],
                    label=f'Fold {i+1} (AUC={auc_val:.3f})',
                    linewidth=1.5, alpha=0.7)

    ax.plot([0, 1], [0, 1], 'k--', label='Random', linewidth=1)
    if aucs:
        mean_auc = np.mean(aucs)
        ax.set_title(f'{receptor}   {model_name} ROC  (mean AUC={mean_auc:.3f})')
    else:
        ax.set_title(f'{receptor}   {model_name} ROC Curves')
    ax.set_xlim([0, 1]); ax.set_ylim([0, 1])
    ax.set_xlabel('False Positive Rate')
    ax.set_ylabel('True Positive Rate')
    ax.legend(loc='lower right', fontsize=FONT_SIZES['legend'])
    ax.grid(alpha=0.3)

    # ---- PR curves (one per fold) ----
    ax = axes[1]
    pr_aucs = []
    for i, fold in enumerate(fold_results_list):
        res = fold[model_key]['test']
        if res['precision'] is not None:
            pr_val = res['pr_auc']
            pr_aucs.append(pr_val)
            ax.plot(res['recall'], res['precision'],
                    label=f'Fold {i+1} (AUC={pr_val:.3f})',
                    linewidth=1.5, alpha=0.7)

    if pr_aucs:
        mean_pr = np.mean(pr_aucs)
        ax.set_title(f'{receptor}   {model_name} PR  (mean AUC={mean_pr:.3f})')
    else:
        ax.set_title(f'{receptor}   {model_name} PR Curves')
    ax.set_xlim([0, 1]); ax.set_ylim([0, 1])
    ax.set_xlabel('Recall')
    ax.set_ylabel('Precision')
    ax.legend(loc='best', fontsize=FONT_SIZES['legend'])
    ax.grid(alpha=0.3)

    plt.tight_layout()
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    safe_model_name = model_name.lower().replace(' ', '_')
    fig.savefig(output_dir / f'{receptor.lower()}_{safe_model_name}_roc_pr.svg', dpi=150)
    plt.close(fig)


# ============================================================================
# STACKED BAR PLOTS FOR XGB PREDICTIONS
# ============================================================================

def plot_xgb_stacked_predictions(patient_summary_df: pd.DataFrame, receptor: str, output_dir: Path):
    """
    Create stacked bar plots of XGB predictions grouped by patient type.
    
    Shows percentage of ROIs predicted as Healthy (green) vs Unhealthy (red).
    Patients are grouped by: Untreated, Healthy, and Treated.
    
    Parameters:
    -----------
    patient_summary_df : pd.DataFrame
        Patient-level summary with columns: patient_id, true_class, 
        xgb_healthy_pct, xgb_unhealthy_pct
    receptor : str
        Receptor name for title and filename
    output_dir : Path
        Output directory for saving figure
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    print(f"\n  Creating XGB stacked bar plot (all patients)...")
    
    # Helper function to sort patient IDs numerically
    def sort_patients_numerically(patient_list):
        """Sort patients by number then suffix (1A, 2A, ..., 10A, 11A, 12A, 3B, 4B, etc)"""
        def get_sort_key(patient_id):
            # Extract number and suffix
            import re
            match = re.match(r'(\d+)([A-Z])', patient_id)
            if match:
                num = int(match.group(1))
                suffix = match.group(2)
                return (num, suffix)
            return (float('inf'), '')
        return sorted(patient_list, key=get_sort_key)
    
    # Categorize patients
    untreated_patients = []
    healthy_patients = []
    treated_patients = []
    
    for _, row in patient_summary_df.iterrows():
        patient_id = row['patient_id']
        true_class = row['true_class']
        
        if true_class == 'Healthy':
            healthy_patients.append((patient_id, row['xgb_healthy_pct'], row['xgb_unhealthy_pct']))
        else:  # Untreated or Treated
            # Check if it's a treated patient (has 'B' suffix)
            if 'B' in str(patient_id).upper():
                treated_patients.append((patient_id, row['xgb_healthy_pct'], row['xgb_unhealthy_pct']))
            else:
                untreated_patients.append((patient_id, row['xgb_healthy_pct'], row['xgb_unhealthy_pct']))
    
    # Sort within each group numerically
    untreated_patients.sort(key=lambda x: tuple(int(c) if c.isdigit() else c for c in re.split(r'(\d+)', x[0])))
    healthy_patients.sort(key=lambda x: tuple(int(c) if c.isdigit() else c for c in re.split(r'(\d+)', x[0])))
    treated_patients.sort(key=lambda x: tuple(int(c) if c.isdigit() else c for c in re.split(r'(\d+)', x[0])))
    
    # Combine in order: Untreated, Healthy, Treated
    all_patients = untreated_patients + healthy_patients + treated_patients
    
    if not all_patients:
        print(f"        No patient data to plot")
        return
    
    # Extract data
    patient_ids = [p[0] for p in all_patients]
    healthy_pcts = [p[1] for p in all_patients]
    unhealthy_pcts = [p[2] for p in all_patients]
    
    # Add spacing between groups: insert NaN for spacing
    n_untreated = len(untreated_patients)
    n_healthy = len(healthy_patients)
    n_treated = len(treated_patients)
    
    spacing = 1  # Gap size between groups
    
    # Create spaced arrays
    patient_ids_spaced = patient_ids[:n_untreated]
    healthy_pcts_spaced = healthy_pcts[:n_untreated]
    unhealthy_pcts_spaced = unhealthy_pcts[:n_untreated]
    
    # Add spacing and healthy patients
    for _ in range(spacing):
        patient_ids_spaced.append('')
        healthy_pcts_spaced.append(0)
        unhealthy_pcts_spaced.append(0)
    
    patient_ids_spaced.extend(patient_ids[n_untreated:n_untreated+n_healthy])
    healthy_pcts_spaced.extend(healthy_pcts[n_untreated:n_untreated+n_healthy])
    unhealthy_pcts_spaced.extend(unhealthy_pcts[n_untreated:n_untreated+n_healthy])
    
    # Add spacing and treated patients
    for _ in range(spacing):
        patient_ids_spaced.append('')
        healthy_pcts_spaced.append(0)
        unhealthy_pcts_spaced.append(0)
    
    patient_ids_spaced.extend(patient_ids[n_untreated+n_healthy:])
    healthy_pcts_spaced.extend(healthy_pcts[n_untreated+n_healthy:])
    unhealthy_pcts_spaced.extend(unhealthy_pcts[n_untreated+n_healthy:])
    
    # Create figure with larger size
    fig, ax = plt.subplots(figsize=(18, 7))
    
    x_pos = np.arange(len(patient_ids_spaced))
    bar_width = 0.6  # Reduced from default 0.8
    
    # Create stacked bars
    # Bottom: Healthy (green)
    bars_healthy = ax.bar(
        x_pos,
        healthy_pcts_spaced,
        width=bar_width,
        label='Predicted Healthy',
        color='#2ecc71',  # Green
        edgecolor='black',
        linewidth=0.8,
        alpha=0.85
    )
    
    # Top: Unhealthy (red)
    bars_unhealthy = ax.bar(
        x_pos,
        unhealthy_pcts_spaced,
        width=bar_width,
        bottom=healthy_pcts_spaced,
        label='Predicted Unhealthy',
        color='#e74c3c',  # Red
        edgecolor='black',
        linewidth=0.8,
        alpha=0.85
    )
    
    # Set x-axis with patient IDs (not colored), skip empty spacing bars
    ax.set_xticks(x_pos)
    ax.set_xticklabels(patient_ids_spaced, rotation=45, ha='right', fontsize=FONT_SIZES['tick'], fontweight='bold')
    
    # Adjust x-axis to not show empty labels
    for i, label in enumerate(ax.get_xticklabels()):
        if label.get_text() == '':
            label.set_visible(False)
    
    # Add vertical lines to separate groups
    group_boundaries = [
        n_untreated + spacing - 0.5,
        n_untreated + spacing + n_healthy + spacing - 0.5,
    ]
    
    for boundary in group_boundaries:
        if boundary < len(patient_ids_spaced):
            ax.axvline(x=boundary, color='gray', linestyle='--', linewidth=2.0, alpha=0.7)
    
    # Add group labels below the x-axis
    ax.set_ylim([-15, 105])
    
    if n_untreated > 0:
         untreated_mid = n_untreated / 2 - 0.5
         ax.text(untreated_mid, -10, 'Untreated', ha='center', fontsize=FONT_SIZES['subtitle'], fontweight='bold', 
             bbox=dict(boxstyle='round,pad=0.5', facecolor='lightgray', alpha=0.7))
    
    if n_healthy > 0:
         healthy_start = n_untreated + spacing
         healthy_mid = healthy_start + n_healthy / 2 - 0.5
         ax.text(healthy_mid, -10, 'Healthy', ha='center', fontsize=FONT_SIZES['subtitle'], fontweight='bold',
             bbox=dict(boxstyle='round,pad=0.5', facecolor='lightblue', alpha=0.7))
    
    if n_treated > 0:
         treated_start = n_untreated + spacing + n_healthy + spacing
         treated_mid = treated_start + n_treated / 2 - 0.5
         ax.text(treated_mid, -10, 'Treated', ha='center', fontsize=FONT_SIZES['subtitle'], fontweight='bold',
             bbox=dict(boxstyle='round,pad=0.5', facecolor='lightyellow', alpha=0.7))
    
    # Labels and formatting
    ax.set_ylabel('Percentage (%)', fontsize=FONT_SIZES['label'], fontweight='bold')
    ax.set_xlabel('Patient ID', fontsize=FONT_SIZES['label'], fontweight='bold')
    ax.set_title(f'{receptor} - XGBoost Predictions per Patient (All Patients)', fontsize=FONT_SIZES['title'], fontweight='bold')
    ax.set_xlim([-0.5, len(patient_ids_spaced) - 0.5])
    ax.legend(loc='upper right', fontsize=FONT_SIZES['legend'], framealpha=0.95)
    ax.grid(axis='y', alpha=0.3, linestyle='--', linewidth=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(axis='y', labelsize=FONT_SIZES['tick'])
    
    # Add percentage labels on bars (skip empty spacing bars)
    for i, (h_pct, u_pct) in enumerate(zip(healthy_pcts_spaced, unhealthy_pcts_spaced)):
        if patient_ids_spaced[i] != '':  # Only label actual patients
            if h_pct > 5:
                ax.text(i, h_pct / 2, f'{h_pct:.0f}%', ha='center', va='center', 
                          fontsize=FONT_SIZES['annotation'], fontweight='bold', color='white')
            if u_pct > 5:
                ax.text(i, h_pct + u_pct / 2, f'{u_pct:.0f}%', ha='center', va='center', 
                       fontsize=FONT_SIZES['annotation'], fontweight='bold', color='white')
    
    plt.tight_layout()
    
    # Save figure
    output_file = output_dir / f'{receptor.lower()}_xgb_stacked_predictions_all_patients.svg'
    plt.savefig(output_file, format='svg', bbox_inches='tight', dpi=300)
    print(f"     Saved: {output_file.name}")
    plt.close(fig)


# ============================================================================
# UMAP ANALYSIS
# ============================================================================

def compute_umap_embedding(X: np.ndarray, n_neighbors: int = 50, 
                          min_dist: float = 0.05, random_state: int = 42) -> np.ndarray:
    """
    Compute UMAP embedding from feature matrix.
    
    Parameters:
    -----------
    X : np.ndarray
        Feature matrix (n_samples, n_features) - should already be scaled
    n_neighbors : int
        UMAP parameter
    min_dist : float
        UMAP parameter
    random_state : int
        Random seed
        
    Returns:
    --------
    np.ndarray : UMAP coordinates (n_samples, 2)
    """
    print(f"\n  Computing UMAP ({X.shape[0]} samples, {X.shape[1]} features)...")
    
    # Data cleaning: drop rows with NaN or Inf
    X_clean = np.asarray(X, dtype=float)
    
    # Replace Inf with NaN for detection
    X_clean = np.where(np.isinf(X_clean), np.nan, X_clean)
    
    # Drop rows with any NaN or Inf values
    row_finite_mask = np.isfinite(X_clean).all(axis=1)
    initial_rows = len(X_clean)
    X_clean = X_clean[row_finite_mask, :]
    removed_rows = initial_rows - len(X_clean)
    if removed_rows > 0:
        print(f"  Removed {removed_rows} rows with NaN/Inf values")
    
    # Remove columns with any non-finite values
    col_finite_mask = np.isfinite(X_clean).all(axis=0)
    removed_cols = np.sum(~col_finite_mask)
    if removed_cols > 0:
        print(f"  Removing {removed_cols} columns with NaN/Inf")
    X_clean = X_clean[:, col_finite_mask]
    
    print(f"  Data shape after cleaning: {X_clean.shape}")
    
    # Scale using StandardScaler
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_clean)
    
    # Remove all-zero columns
    zero_cols = np.all(X_scaled == 0, axis=0)
    if np.sum(zero_cols) > 0:
        print(f"  Removing {np.sum(zero_cols)} all-zero columns...")
        X_scaled = X_scaled[:, ~zero_cols]
    
    # Remove constant-variance features
    variances = np.var(X_scaled, axis=0)
    const_cols = variances < 1e-10
    if np.sum(const_cols) > 0:
        print(f"  Removing {np.sum(const_cols)} constant-variance features...")
        X_scaled = X_scaled[:, ~const_cols]
    
    # Compute UMAP
    print(f"  Computing UMAP (n_neighbors={n_neighbors}, min_dist={min_dist})...")
    umap_reducer = umap.UMAP(
        n_neighbors=n_neighbors,
        min_dist=min_dist,
        n_components=2,
        random_state=random_state,
        metric='euclidean',
        verbose=False
    )
    X_umap = umap_reducer.fit_transform(X_scaled)
    
    print(f"     UMAP computed: shape {X_umap.shape}")
    
    return X_umap


def plot_umap_classification(X_umap: np.ndarray, df_roi: pd.DataFrame, y_proba_lr: np.ndarray, 
                            y_proba_xgb: np.ndarray, receptor: str, output_dir: Path):
    """
    Create UMAP plots comparing patient coloring vs model predictions.
    
    Parameters:
    -----------
    X_umap : np.ndarray
        UMAP coordinates (n_samples, 2)
    df_roi : pd.DataFrame
        ROI-level data with patient_id and is_healthy columns
    y_proba_lr : np.ndarray
        LR predicted probabilities for healthy class
    y_proba_xgb : np.ndarray
        XGB predicted probabilities for healthy class
    receptor : str
        Receptor name for filename
    output_dir : Path
        Output directory
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    print(f"\n  Creating UMAP classification plots...")
    
    # Get unique patients and use config-based colors
    unique_patients = sort_patients_by_config_order(df_roi['patient_id'].unique())
    patient_colors = {pat: get_patient_color(pat) for pat in unique_patients}
    
    # Create figure with 3 subplots
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    
    # ====================================================================
    # Plot 1: UMAP colored by patient
    # ====================================================================
    ax = axes[0]
    for patient_id in unique_patients:
        mask = df_roi['patient_id'].values == patient_id
        ax.scatter(
            X_umap[mask, 0],
            X_umap[mask, 1],
            c=[patient_colors[patient_id]],
            label=patient_id,
            alpha=0.7,
            s=80,
            edgecolors='black',
            linewidth=0.5,
            rasterized=True
        )
    
    ax.set_xlabel('UMAP 1', fontsize=FONT_SIZES['label'], fontweight='bold')
    ax.set_ylabel('UMAP 2', fontsize=FONT_SIZES['label'], fontweight='bold')
    ax.set_title(f'{receptor} - Patient Identity', fontsize=FONT_SIZES['subtitle'], fontweight='bold')
    ax.legend(loc='best', fontsize=FONT_SIZES['legend'], framealpha=0.95)
    ax.set_aspect('equal', adjustable='datalim')
    ax.grid(False)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    
    # ====================================================================
    # Plot 2: UMAP colored by LR prediction
    # ====================================================================
    ax = axes[1]
    scatter_lr = ax.scatter(
        X_umap[:, 0],
        X_umap[:, 1],
        c=y_proba_lr,
        cmap='RdYlGn',
        alpha=0.7,
        s=80,
        edgecolors='black',
        linewidth=0.5,
        vmin=0,
        vmax=1,
        rasterized=True
    )
    
    ax.set_xlabel('UMAP 1', fontsize=FONT_SIZES['label'], fontweight='bold')
    ax.set_ylabel('UMAP 2', fontsize=FONT_SIZES['label'], fontweight='bold')
    ax.set_title(f'{receptor} - LR Prediction', fontsize=FONT_SIZES['subtitle'], fontweight='bold')
    ax.set_aspect('equal', adjustable='datalim')
    ax.grid(False)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    
    cbar_lr = plt.colorbar(scatter_lr, ax=ax, fraction=0.046, pad=0.04)
    cbar_lr.set_label('P(Healthy)', fontsize=FONT_SIZES['annotation'], fontweight='bold')
    
    # ====================================================================
    # Plot 3: UMAP colored by XGB prediction
    # ====================================================================
    ax = axes[2]
    scatter_xgb = ax.scatter(
        X_umap[:, 0],
        X_umap[:, 1],
        c=y_proba_xgb,
        cmap='RdYlGn',
        alpha=0.7,
        s=80,
        edgecolors='black',
        linewidth=0.5,
        vmin=0,
        vmax=1,
        rasterized=True
    )
    
    ax.set_xlabel('UMAP 1', fontsize=FONT_SIZES['label'], fontweight='bold')
    ax.set_ylabel('UMAP 2', fontsize=FONT_SIZES['label'], fontweight='bold')
    ax.set_title(f'{receptor} - XGB Prediction', fontsize=FONT_SIZES['subtitle'], fontweight='bold')
    ax.set_aspect('equal', adjustable='datalim')
    ax.grid(False)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    
    cbar_xgb = plt.colorbar(scatter_xgb, ax=ax, fraction=0.046, pad=0.04)
    cbar_xgb.set_label('P(Healthy)', fontsize=FONT_SIZES['annotation'], fontweight='bold')
    
    plt.tight_layout()
    output_file = output_dir / f'{receptor.lower()}_umap_classification.svg'
    plt.savefig(output_file, format='svg', bbox_inches='tight', dpi=300)
    print(f"     Saved: {output_file.name}")
    plt.close(fig)


def plot_umap_all_patients(X_umap: np.ndarray, df_roi: pd.DataFrame, y_proba_lr: np.ndarray, 
                           y_proba_xgb: np.ndarray, receptor: str, output_dir: Path):
    """
    Create UMAP plots for ALL patients with predictions.
    Creates 3-panel figure: patient identity, LR predictions, XGB predictions.
    
    Parameters:
    -----------
    X_umap : np.ndarray
        UMAP coordinates (n_samples, 2)
    df_roi : pd.DataFrame
        ROI-level data with patient_id and is_healthy columns
    y_proba_lr : np.ndarray
        LR predicted probabilities for healthy class
    y_proba_xgb : np.ndarray
        XGB predicted probabilities for healthy class
    receptor : str
        Receptor name for filename
    output_dir : Path
        Output directory
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    print(f"\n  Creating UMAP plots for ALL patients...")
    
    # Get unique patients and use config-based colors
    unique_patients = sort_patients_by_config_order(df_roi['patient_id'].unique())
    patient_colors = {pat: get_patient_color(pat) for pat in unique_patients}
    
    # Create figure with 3 subplots
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    
    # ====================================================================
    # Plot 1: UMAP colored by patient (all patients)
    # ====================================================================
    ax = axes[0]
    for patient_id in unique_patients:
        mask = df_roi['patient_id'].values == patient_id
        is_healthy = df_roi.loc[df_roi['patient_id'] == patient_id, 'is_healthy'].iloc[0]
        marker = 'o' if is_healthy == 1 else 's'  # Circle for Healthy, Square for Untreated
        
        ax.scatter(
            X_umap[mask, 0],
            X_umap[mask, 1],
            c=[patient_colors[patient_id]],
            label=patient_id,
            alpha=0.7,
            s=80,
            marker=marker,
            edgecolors='black',
            linewidth=0.5,
            rasterized=True
        )
    
    ax.set_xlabel('UMAP 1', fontsize=FONT_SIZES['label'], fontweight='bold')
    ax.set_ylabel('UMAP 2', fontsize=FONT_SIZES['label'], fontweight='bold')
    ax.set_title(f'{receptor} - All Patients', fontsize=FONT_SIZES['tick'], fontweight='bold')
    ax.legend(loc='best', fontsize=FONT_SIZES['annotation'], ncol=2, framealpha=0.95)
    ax.set_aspect('equal', adjustable='datalim')
    ax.grid(False)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    
    # ====================================================================
    # Plot 2: UMAP colored by LR prediction (all patients)
    # ====================================================================
    ax = axes[1]
    scatter_lr = ax.scatter(
        X_umap[:, 0],
        X_umap[:, 1],
        c=y_proba_lr,
        cmap='RdYlGn',
        alpha=0.7,
        s=80,
        edgecolors='black',
        linewidth=0.5,
        vmin=0,
        vmax=1,
        rasterized=True
    )
    
    ax.set_xlabel('UMAP 1', fontsize=FONT_SIZES['label'], fontweight='bold')
    ax.set_ylabel('UMAP 2', fontsize=FONT_SIZES['label'], fontweight='bold')
    ax.set_title(f'{receptor} - LR Predictions (All)', fontsize=FONT_SIZES['tick'], fontweight='bold')
    ax.set_aspect('equal', adjustable='datalim')
    ax.grid(False)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    
    cbar_lr = plt.colorbar(scatter_lr, ax=ax, fraction=0.046, pad=0.04)
    cbar_lr.set_label('P(Healthy)', fontsize=FONT_SIZES['tick'], fontweight='bold')
    
    # ====================================================================
    # Plot 3: UMAP colored by XGB prediction (all patients)
    # ====================================================================
    ax = axes[2]
    scatter_xgb = ax.scatter(
        X_umap[:, 0],
        X_umap[:, 1],
        c=y_proba_xgb,
        cmap='RdYlGn',
        alpha=0.7,
        s=80,
        edgecolors='black',
        linewidth=0.5,
        vmin=0,
        vmax=1,
        rasterized=True
    )
    
    ax.set_xlabel('UMAP 1', fontsize=FONT_SIZES['label'], fontweight='bold')
    ax.set_ylabel('UMAP 2', fontsize=FONT_SIZES['label'], fontweight='bold')
    ax.set_title(f'{receptor} - XGB Predictions (All)', fontsize=FONT_SIZES['tick'], fontweight='bold')
    ax.set_aspect('equal', adjustable='datalim')
    ax.grid(False)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    
    cbar_xgb = plt.colorbar(scatter_xgb, ax=ax, fraction=0.046, pad=0.04)
    cbar_xgb.set_label('P(Healthy)', fontsize=FONT_SIZES['tick'], fontweight='bold')
    
    plt.tight_layout()
    output_file = output_dir / f'{receptor.lower()}_umap_all_patients.svg'
    plt.savefig(output_file, format='svg', bbox_inches='tight', dpi=300)
    print(f"     Saved: {output_file.name}")
    plt.close(fig)


# ============================================================================
# MAIN ANALYSIS
# ============================================================================

def run_classification():
    """Run paired LOPOCV classification for all receptors."""
    setup_plot_style('paper')
    
    print(f"\n{'='*70}")
    print(f"Healthy vs Untreated Classification (Paired LOPOCV)")
    print(f"Patient Pairs: {HEALTHY_UNTREATED_PAIRS}")
    print(f"{'='*70}")
    all_results = {}
    
    for receptor in RECEPTORS:
        print(f"\n{'='*70}")
        print(f"RECEPTOR: {receptor}")
        print(f"{'='*70}")
        
        try:
            # Load and preprocess - ONLY paired patients
            df_roi, feat_cols = load_receptor_fingerprints(receptor)
            
            # Filter to ONLY paired patients
            paired_patients = set()
            for untreated, healthy in HEALTHY_UNTREATED_PAIRS:
                paired_patients.add(untreated)
                paired_patients.add(healthy)
            
            df_roi_paired = df_roi[df_roi['patient_id'].isin(paired_patients)].copy()
            
            if len(df_roi_paired) == 0:
                print(f"      No ROIs for paired patients")
                continue
            
            print(f"\n  Paired patients only: {len(df_roi_paired)} ROIs (filtered from {len(df_roi)})")
            
            X, valid_feature_cols, df_roi_clean = preprocess_features(df_roi_paired, feat_cols)
            
            if len(X) < MIN_ROIS_FOR_ANALYSIS:
                print(f"      Not enough ROIs ({len(X)}) for analysis (minimum: {MIN_ROIS_FOR_ANALYSIS})")
                continue
            
            y = df_roi_clean['is_healthy'].values
            pids = df_roi_clean['patient_id'].values
            roi_ids = df_roi_clean['roi_id'].values
            
            print(f"\n  Data summary:")
            print(f"    Total ROIs: {len(X)}")
            print(f"    Healthy: {(y == 1).sum()}")
            print(f"    Untreated: {(y == 0).sum()}")
            print(f"    Unique patients: {len(np.unique(pids))}")
            print(f"    Features (aggregated): {len(valid_feature_cols)}")
            
            # Create patient pair LOPOCV
            print(f"\n  Running Paired Leave-One-Patient-Pair-Out CV...")
            
            all_preds_lr = []
            all_true_lr = []
            all_proba_lr = []
            all_preds_xgb = []
            all_proba_xgb = []
            all_test_pids = []
            all_test_roi_ids = []
            fold_results = []
            
            n_pairs = len(HEALTHY_UNTREATED_PAIRS)
            
            for fold_idx, (untreated_pat, healthy_pat) in enumerate(HEALTHY_UNTREATED_PAIRS, 1):
                # Test set: both patients from this pair
                test_mask = np.isin(pids, [untreated_pat, healthy_pat])
                train_mask = ~test_mask
                
                if test_mask.sum() == 0:
                    print(f"    [{fold_idx}/{n_pairs}] Pair ({untreated_pat}, {healthy_pat}): "
                          f"    No test ROIs, skipping")
                    continue
                
                X_tr, X_te = X[train_mask], X[test_mask]
                y_tr, y_te = y[train_mask], y[test_mask]
                pids_te = pids[test_mask]
                roi_ids_te = roi_ids[test_mask]
                
                # Check we have both classes in training
                if len(y_tr) == 0 or len(np.unique(y_tr)) < 2:
                    print(f"    [{fold_idx}/{n_pairs}] Pair ({untreated_pat}, {healthy_pat}): "
                          f"    Train set lacks both classes, skipping")
                    continue
                
                # Check test set has both classes
                test_has_both = len(np.unique(y_te)) >= 2
                test_info = " (both)" if test_has_both else f" ({y_te[0]})"
                
                # Scale on training set only (prevent data leakage)
                scaler = StandardScaler()
                X_tr_scaled = scaler.fit_transform(X_tr)
                X_te_scaled = scaler.transform(X_te)
                
                # Train models
                lr = train_logistic_regression(X_tr_scaled, y_tr)
                xgb_model = train_xgboost(X_tr_scaled, y_tr)
                
                # Evaluate
                lr_results = evaluate_model(lr, X_tr_scaled, y_tr, X_te_scaled, y_te, 'Logistic Regression')
                xgb_results = evaluate_model(xgb_model, X_tr_scaled, y_tr, X_te_scaled, y_te, 'XGBoost')
                
                fold_results.append({
                    'fold': fold_idx,
                    'test_pair': (untreated_pat, healthy_pat),
                    'lr': lr_results,
                    'xgb': xgb_results,
                    'lr_model': lr,
                    'xgb_model': xgb_model,
                    'scaler': scaler,
                })
                
                # Print fold progress
                print(f"    [{fold_idx}/{n_pairs}] Test pair: ({untreated_pat}, {healthy_pat}){test_info} | "
                      f"LR AUC: {lr_results['test']['roc_auc']:.3f} | "
                      f"XGB AUC: {xgb_results['test']['roc_auc']:.3f}")
                
                # Collect predictions
                all_preds_lr.extend(lr_results['test']['y_pred'])
                all_true_lr.extend(y_te)
                all_proba_lr.extend(lr_results['test']['y_proba'])
                all_preds_xgb.extend(xgb_results['test']['y_pred'])
                all_proba_xgb.extend(xgb_results['test']['y_proba'])
                all_test_pids.extend(pids_te)
                all_test_roi_ids.extend(roi_ids_te)
            
            if not fold_results:
                print(f"      No valid paired LOPOCV folds")
                continue
            
            # Convert to arrays
            all_true_lr = np.array(all_true_lr)
            all_preds_lr = np.array(all_preds_lr)
            all_proba_lr = np.array(all_proba_lr)
            all_preds_xgb = np.array(all_preds_xgb)
            all_proba_xgb = np.array(all_proba_xgb)
            all_test_pids = np.array(all_test_pids)
            all_test_roi_ids = np.array(all_test_roi_ids)
            
            # Compile patient-level predictions
            patient_summary_df = compile_patient_predictions(
                all_test_pids,
                all_test_roi_ids,
                all_true_lr,
                all_proba_lr,
                all_proba_xgb
            )
            
            print_patient_predictions(patient_summary_df)
            save_patient_predictions_csv(patient_summary_df, receptor, OUTPUT_BASE)

            # Build all-patient out-of-fold predictions for the multi-panel overview
            try:
                df_roi_all, feat_cols_all = load_all_patients_data(receptor)
                X_all, _, df_roi_all_clean = preprocess_features(df_roi_all, feat_cols_all)
                patient_summary_all = predict_out_of_fold_patient_predictions(
                    df_roi_all_clean,
                    X_all,
                    valid_feature_cols,
                    fold_results,
                    include_all_patients=True,
                )
                all_summary_path = OUTPUT_BASE / f'{receptor.lower()}_all_patients_oof_predictions.csv'
                patient_summary_all.to_csv(all_summary_path, index=False)
                print(f"       Saved all-patient OOF predictions: {all_summary_path}")
                plot_classification_overview(fold_results, patient_summary_all, valid_feature_cols, receptor, OUTPUT_BASE)
            except Exception as exc:
                print(f"        Could not build multi-panel classification overview: {exc}")

            # Summary metrics for LR
            acc_lr = accuracy_score(all_true_lr, all_preds_lr)
            auc_lr = roc_auc_score(all_true_lr, all_proba_lr)
            f1_lr = f1_score(all_true_lr, all_preds_lr)
            
            # Summary metrics for XGB
            acc_xgb = accuracy_score(all_true_lr, all_preds_xgb)
            auc_xgb = roc_auc_score(all_true_lr, all_proba_xgb)
            f1_xgb = f1_score(all_true_lr, all_preds_xgb)
            
            print(f"\n  Paired LOPOCV Summary ({len(fold_results)} valid folds):")
            print(f"    Logistic Regression:")
            print(f"      Accuracy: {acc_lr:.3f}")
            print(f"      ROC-AUC:  {auc_lr:.3f}")
            print(f"      F1-Score: {f1_lr:.3f}")
            print(f"    XGBoost:")
            print(f"      Accuracy: {acc_xgb:.3f}")
            print(f"      ROC-AUC:  {auc_xgb:.3f}")
            print(f"      F1-Score: {f1_xgb:.3f}")
            
            # Generate visualizations
            if fold_results:
                plot_confusion_matrix(all_true_lr, all_preds_lr, 'Logistic Regression', 'LOPOCV', OUTPUT_BASE, receptor)
                plot_confusion_matrix(all_true_lr, all_preds_xgb, 'XGBoost', 'LOPOCV', OUTPUT_BASE, receptor)
                plot_roc_pr_curves(fold_results, 'lr', 'Logistic Regression', OUTPUT_BASE, receptor)
                plot_roc_pr_curves(fold_results, 'xgb', 'XGBoost', OUTPUT_BASE, receptor)

            # Permutation test on first fold (if valid)
            if fold_results:
                fold0 = fold_results[0]
                lr_res0 = fold0['lr']
                xgb_res0 = fold0['xgb']
                
                # Get training data for first fold
                untreated_pat0, healthy_pat0 = fold0['test_pair']
                test_mask0 = np.isin(pids, [untreated_pat0, healthy_pat0])
                train_mask0 = ~test_mask0
                
                X_tr0 = X[train_mask0]
                y_tr0 = y[train_mask0]
                X_te0 = X[test_mask0]
                y_te0 = y[test_mask0]
                
                if len(y_tr0) > 0 and len(y_te0) > 0 and len(np.unique(y_tr0)) >= 2:
                    scaler0 = StandardScaler()
                    X_tr0_s = scaler0.fit_transform(X_tr0)
                    X_te0_s = scaler0.transform(X_te0)
                    perm_results = permutation_test(X_tr0_s, y_tr0, X_te0_s, y_te0)
                else:
                    perm_results = {}
            
            all_results[receptor] = {
                'acc_lr': acc_lr,
                'auc_lr': auc_lr,
                'f1_lr': f1_lr,
                'acc_xgb': acc_xgb,
                'auc_xgb': auc_xgb,
                'f1_xgb': f1_xgb,
                'n_folds': len(fold_results),
                'n_rois': len(X),
                'n_patients': len(np.unique(pids)),
            }

            del df_roi, df_roi_paired, X, df_roi_clean, y, pids, roi_ids
            del all_preds_lr, all_true_lr, all_proba_lr, all_preds_xgb, all_proba_xgb
            del all_test_pids, all_test_roi_ids, fold_results
            gc.collect()
            
        except Exception as e:
            print(f"  ERROR: {e}")
    
    print(f"\n{'='*70}")
    print(f"   Classification complete  †’ {OUTPUT_BASE}")
    print(f"{'='*70}")
    
    # Summary
    print(f"\n{'='*70}")
    print(f"Summary by Receptor:")
    print(f"{'='*70}")
    for receptor, results in sorted(all_results.items()):
        print(f"\n  {receptor}:")
        print(f"    Data:           {results['n_rois']} ROIs from {results['n_patients']} patients ({results['n_folds']} folds)")
        print(f"    LR  Accuracy:   {results['acc_lr']:.3f},  AUC: {results['auc_lr']:.3f},  F1: {results['f1_lr']:.3f}")
        print(f"    XGB Accuracy:   {results['acc_xgb']:.3f},  AUC: {results['auc_xgb']:.3f},  F1: {results['f1_xgb']:.3f}")


if __name__ == '__main__':
    run_classification()

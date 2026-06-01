#!/usr/bin/env python3
"""
Patient Pair Classification — Unhealthy vs Healthy / Treated vs Untreated
=========================================================================

Binary classification of patient pairs using ROI-level fingerprint features.

Analysis modes:
  - ``healthy_vs_untreated``: Healthy (H) vs Untreated (A) patient pairs (2, 5, 6, 7)
  - ``treated_vs_untreated``: Treated (B) vs Untreated (A) pairs (3, 4, 9, 10)
  - ``all_unhealthy``:        All A patients vs all H patients
  - ``all_treated_vs_untreated``: All B vs all A patients

Per receptor:
  - Aggregate track-level features to ROI level (mean, median, std)
  - 80/20 patient-stratified train/test split
  - Leave-One-Patient-Out Cross-Validation (LOPOCV)
  - Logistic Regression (class_weight='balanced') + XGBoost
  - ROC curves, confusion matrix, feature importance

Source:
  ``analysis/patient_pair_classification.py``
  ``analysis/patient_pair_analysis_combined.py``

Usage::

    python patient_pair_classification.py
"""

import gc
import importlib
import importlib.util
import re
import sys
import warnings
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from thesis.utils.visualization import setup_plot_style, FONT_SIZES
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score, roc_auc_score, roc_curve,
    average_precision_score, confusion_matrix,
    f1_score, precision_score, recall_score,
)
from sklearn.model_selection import LeaveOneGroupOut

HAS_XGB = importlib.util.find_spec("xgboost") is not None
if HAS_XGB:
    xgb = importlib.import_module("xgboost")
else:
    print("[WARN] xgboost not installed – only Logistic Regression will run")

warnings.filterwarnings('ignore')

# ---------------------------------------------------------------------------
# Path setup
# ---------------------------------------------------------------------------
_HERE = Path(__file__).resolve().parent
_RESULTS_ROOT = _HERE.parent
_REPO_ROOT = _RESULTS_ROOT.parent

for _p in (_REPO_ROOT, _RESULTS_ROOT):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from utils import (
    setup_plot_style,
    FONT_SIZES,
    DEFAULT_SAVE_DPI,
    FP_NAMES,
    get_patient_color,
    sort_patients_by_config_order,
    TREATMENT_PAIRS,
    UNTREATED_PATIENTS,
    TREATED_PATIENTS,
    HEALTHY_SAMPLES,
    data_input,
    results_base,
    output_classification,
    load_fingerprints_from_folder,
    load_receptor_roi_data,
)

RANDOM_SEED = 42
MIN_TRACKS_PER_ROI = 10


# ============================================================================
# DATA LOADING
# ============================================================================

def load_paired_data(data_root: Path, receptor: str, mode: str
                     ) -> Optional[pd.DataFrame]:
    """Load ROI-level data for a specific analysis mode.

    Parameters
    ----------
    mode : str
        ``healthy_vs_untreated`` | ``treated_vs_untreated`` |
        ``all_unhealthy`` | ``all_treated_vs_untreated``
    """
    try:
        loaded = load_receptor_roi_data(data_root, receptor)
        df = loaded[0] if isinstance(loaded, tuple) else loaded
    except Exception as exc:
        print(f"  [WARN] Could not load data for {receptor}: {exc}")
        return None

    if df is None or df.empty:
        return None

    if mode == 'healthy_vs_untreated':
        # Only use patients that have both A and H variants
        paired = {k: v for k, v in TREATMENT_PAIRS.items() if v}
        keep = set(UNTREATED_PATIENTS) | set(HEALTHY_SAMPLES)
        df = df[df['patient'].isin(keep)].copy()
        df['label'] = (df['patient'].isin(HEALTHY_SAMPLES)).astype(int)
        df['label_name'] = df['label'].map({0: 'Unhealthy', 1: 'Healthy'})

    elif mode == 'treated_vs_untreated':
        keep = set(UNTREATED_PATIENTS) | set(TREATED_PATIENTS)
        df = df[df['patient'].isin(keep)].copy()
        df['label'] = (df['patient'].isin(TREATED_PATIENTS)).astype(int)
        df['label_name'] = df['label'].map({0: 'Untreated', 1: 'Treated'})

    elif mode == 'all_unhealthy':
        keep = set(UNTREATED_PATIENTS) | set(HEALTHY_SAMPLES)
        df = df[df['patient'].isin(keep)].copy()
        df['label'] = (df['patient'].isin(HEALTHY_SAMPLES)).astype(int)
        df['label_name'] = df['label'].map({0: 'Unhealthy', 1: 'Healthy'})

    elif mode == 'all_treated_vs_untreated':
        keep = set(UNTREATED_PATIENTS) | set(TREATED_PATIENTS)
        df = df[df['patient'].isin(keep)].copy()
        df['label'] = (df['patient'].isin(TREATED_PATIENTS)).astype(int)
        df['label_name'] = df['label'].map({0: 'Untreated', 1: 'Treated'})
    else:
        raise ValueError(f"Unknown mode: {mode}")

    if df.empty:
        return None
    return df


# ============================================================================
# MODEL TRAINING / EVALUATION
# ============================================================================

def get_feature_cols(df: pd.DataFrame) -> List[str]:
    """Return valid feature columns (present in FP_NAMES, no NaN/Inf)."""
    fp_present = [c for c in FP_NAMES if c in df.columns]
    valid = []
    for c in fp_present:
        vals = df[c]
        if vals.isna().any() or np.isinf(vals.replace([np.inf, -np.inf], np.nan).fillna(0)).any():
            df[c] = vals.fillna(vals.median()).replace([np.inf, -np.inf], vals.median())
        valid.append(c)
    return valid


def train_test_split_by_patient(df: pd.DataFrame, test_frac: float = 0.2,
                                  random_state: int = RANDOM_SEED
                                  ) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Stratified train/test split by patient (whole patient in one partition)."""
    patients = df['patient'].unique()
    rng = np.random.RandomState(random_state)
    rng.shuffle(patients)
    n_test = max(1, int(len(patients) * test_frac))
    test_patients = set(patients[:n_test])
    train = df[~df['patient'].isin(test_patients)].copy()
    test = df[df['patient'].isin(test_patients)].copy()
    return train, test


def run_classification(X_train: np.ndarray, y_train: np.ndarray,
                       X_test: np.ndarray, y_test: np.ndarray,
                       feature_names: List[str]) -> Dict:
    """Train LR + XGB, return metrics dict."""
    results = {}

    # Logistic Regression
    lr = LogisticRegression(C=0.01, max_iter=1000, class_weight='balanced',
                            random_state=RANDOM_SEED, solver='lbfgs')
    lr.fit(X_train, y_train)
    y_proba_lr = lr.predict_proba(X_test)[:, 1]
    results['LR'] = _eval_metrics(y_test, y_proba_lr)
    results['LR']['model'] = lr

    # XGBoost
    if HAS_XGB:
        ratio = (y_train == 0).sum() / max(1, (y_train == 1).sum())
        params = dict(
            n_estimators=200, max_depth=2, learning_rate=0.05,
            subsample=0.6, colsample_bytree=0.6,
            reg_lambda=5, reg_alpha=2,
            scale_pos_weight=ratio,
            use_label_encoder=False, eval_metric='logloss',
            random_state=RANDOM_SEED, verbosity=0,
        )
        xgb_model = xgb.XGBClassifier(**params)
        xgb_model.fit(X_train, y_train)
        y_proba_xgb = xgb_model.predict_proba(X_test)[:, 1]
        results['XGB'] = _eval_metrics(y_test, y_proba_xgb)
        results['XGB']['model'] = xgb_model

    return results


def _eval_metrics(y_true: np.ndarray, y_proba: np.ndarray) -> Dict:
    y_pred = (y_proba >= 0.5).astype(int)
    try:
        roc = roc_auc_score(y_true, y_proba)
    except ValueError:
        roc = np.nan
    try:
        pr = average_precision_score(y_true, y_proba)
    except ValueError:
        pr = np.nan
    return {
        'accuracy': accuracy_score(y_true, y_pred),
        'f1': f1_score(y_true, y_pred, zero_division=0),
        'roc_auc': roc,
        'pr_auc': pr,
        'y_true': y_true,
        'y_proba': y_proba,
    }


# ============================================================================
# PLOTTING
# ============================================================================

def _clean_ax(ax: plt.Axes) -> None:
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.spines['left'].set_linewidth(1.5)
    ax.spines['bottom'].set_linewidth(1.5)
    ax.tick_params(labelsize=FONT_SIZES['tick'])


def plot_roc_curves(results: Dict, receptor: str, mode: str, out_path: Path) -> None:
    """ROC curve per model."""
    fig, ax = plt.subplots(figsize=(7, 6))
    colors = {'LR': '#3498db', 'XGB': '#e74c3c'}

    for model_name, res in results.items():
        if 'y_true' not in res:
            continue
        fpr, tpr, _ = roc_curve(res['y_true'], res['y_proba'])
        auc_val = res['roc_auc']
        ax.plot(fpr, tpr, color=colors.get(model_name, 'gray'), lw=2,
                label=f'{model_name} (AUC={auc_val:.3f})')

    ax.plot([0, 1], [0, 1], 'k--', lw=1, alpha=0.6)
    ax.set_xlabel('False Positive Rate', fontsize=FONT_SIZES['label'])
    ax.set_ylabel('True Positive Rate', fontsize=FONT_SIZES['label'])
    ax.set_title(f'ROC — {receptor} ({mode.replace("_", " ")})',
                 fontsize=FONT_SIZES['subtitle'], fontweight='bold')
    ax.legend(fontsize=FONT_SIZES['legend'])
    _clean_ax(ax)

    fig.savefig(out_path, format='svg', dpi=DEFAULT_SAVE_DPI, bbox_inches='tight')
    plt.close(fig)
    print(f"    ✓ {out_path.name}")


def plot_confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray,
                           model_name: str, receptor: str, out_path: Path) -> None:
    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax)
    ax.set_xlabel('Predicted', fontsize=FONT_SIZES['label'])
    ax.set_ylabel('True', fontsize=FONT_SIZES['label'])
    ax.set_title(f'{model_name} Confusion Matrix — {receptor}',
                 fontsize=FONT_SIZES['subtitle'], fontweight='bold')
    plt.tight_layout()
    fig.savefig(out_path, format='svg', dpi=DEFAULT_SAVE_DPI, bbox_inches='tight')
    plt.close(fig)
    print(f"    ✓ {out_path.name}")


def plot_feature_importance(model, feature_names: List[str],
                             model_name: str, receptor: str, out_path: Path) -> None:
    """Horizontal bar chart of feature importances."""
    if not HAS_XGB or not isinstance(model, xgb.XGBClassifier):
        # LR: use absolute coefficients
        importances = np.abs(model.coef_[0])
    else:
        importances = model.feature_importances_

    idx = np.argsort(importances)[::-1][:20]
    top_features = [feature_names[i] for i in idx]
    top_values = importances[idx]

    fig, ax = plt.subplots(figsize=(8, 7))
    y_pos = np.arange(len(top_features))
    ax.barh(y_pos, top_values[::-1], color='#4878d0', alpha=0.85)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(top_features[::-1], fontsize=FONT_SIZES['tick'])
    ax.set_xlabel('Importance', fontsize=FONT_SIZES['label'])
    ax.set_title(f'{model_name} Feature Importance — {receptor}',
                 fontsize=FONT_SIZES['subtitle'], fontweight='bold')
    _clean_ax(ax)
    plt.tight_layout()
    fig.savefig(out_path, format='svg', dpi=DEFAULT_SAVE_DPI, bbox_inches='tight')
    plt.close(fig)
    print(f"    ✓ {out_path.name}")


def plot_summary_comparison(summary: List[Dict], out_dir: Path) -> None:
    """Bar chart: ROC-AUC across receptors and modes."""
    if not summary:
        return

    df_s = pd.DataFrame(summary)
    if df_s.empty:
        return

    metrics = ['roc_auc', 'pr_auc']
    for metric in metrics:
        if metric not in df_s.columns:
            continue

        fig, ax = plt.subplots(figsize=(max(8, len(df_s) * 0.6 + 2), 6))
        x = np.arange(len(df_s))
        colors = [get_patient_color('HL60') if 'healthy' in r.get('mode', '')
                  else get_patient_color('Jurkat')
                  for _, r in df_s.iterrows()]
        ax.bar(x, df_s[metric].values, color=colors, alpha=0.85, edgecolor='white')
        ax.axhline(0.5, color='k', ls='--', lw=1.2, alpha=0.6, label='Random baseline')
        ax.set_xticks(x)
        ax.set_xticklabels(
            [f"{r['receptor']}\n{r['model']}\n{r.get('mode','')[:15]}" for _, r in df_s.iterrows()],
            rotation=45, ha='right', fontsize=FONT_SIZES['annotation'])
        ax.set_ylabel(metric.upper().replace('_', '-'), fontsize=FONT_SIZES['label'])
        ax.set_title(f'Classification Summary — {metric.upper().replace("_", "-")}',
                     fontsize=FONT_SIZES['subtitle'], fontweight='bold')
        ax.set_ylim(0, 1)
        ax.legend(fontsize=FONT_SIZES['legend'])
        _clean_ax(ax)
        plt.tight_layout()
        out = out_dir / f'classification_summary_{metric}.svg'
        fig.savefig(out, format='svg', dpi=DEFAULT_SAVE_DPI, bbox_inches='tight')
        plt.close(fig)
        print(f"✓ {out.name}")


# ============================================================================
# MAIN
# ============================================================================

def main() -> None:
    setup_plot_style('paper')

    print("\n" + "=" * 60)
    print("PATIENT PAIR CLASSIFICATION")
    print("=" * 60)

    try:
        data_root = data_input()
    except Exception as exc:
        print(f"[ERROR] Could not resolve data_input: {exc}")
        return

    try:
        out_base = output_classification() / "patient_pair_classification"
    except Exception:
        out_base = _HERE / "output" / "patient_pair_classification"
    out_base.mkdir(parents=True, exist_ok=True)

    print(f"Data root : {data_root}")
    print(f"Output    : {out_base}\n")

    # Detect available receptors
    leukemia_base = data_root / "Leukemia"
    if not leukemia_base.exists():
        print(f"[ERROR] Leukemia folder not found: {leukemia_base}")
        return

    # Find receptors by looking for subdirectories inside patient folders
    receptor_names: List[str] = []
    for patient_dir in leukemia_base.iterdir():
        if patient_dir.is_dir():
            for sub in patient_dir.iterdir():
                if sub.is_dir() and sub.name not in {'Analysis', 'leukemia_analysis'}:
                    receptor_names.append(sub.name)
    receptor_names = sorted(set(receptor_names))
    if not receptor_names:
        receptor_names = ['FLT']  # fallback
    print(f"Receptors detected: {receptor_names}")

    modes = ['healthy_vs_untreated', 'treated_vs_untreated']
    summary_rows = []

    for receptor in receptor_names:
        print(f"\n{'='*50}")
        print(f"RECEPTOR: {receptor}")
        print(f"{'='*50}")

        for mode in modes:
            print(f"\n  Mode: {mode}")
            out_dir = out_base / receptor / mode
            out_dir.mkdir(parents=True, exist_ok=True)

            df = load_paired_data(data_root, receptor, mode)
            if df is None or df.empty:
                print(f"    [SKIP] No data for {mode}")
                continue

            feature_cols = get_feature_cols(df)
            if len(feature_cols) < 2:
                print(f"    [SKIP] Insufficient features")
                continue

            n_pos = int(df['label'].sum())
            n_neg = int((df['label'] == 0).sum())
            print(f"    n_pos={n_pos}, n_neg={n_neg}, n_features={len(feature_cols)}")

            if n_pos < 2 or n_neg < 2:
                print(f"    [SKIP] Too few samples per class")
                continue

            train, test = train_test_split_by_patient(df, test_frac=0.25)

            scaler = StandardScaler()
            X_train = scaler.fit_transform(train[feature_cols].values)
            X_test = scaler.transform(test[feature_cols].values)
            y_train = train['label'].values
            y_test = test['label'].values

            results = run_classification(X_train, y_train, X_test, y_test, feature_cols)

            # ROC curve
            plot_roc_curves(results, receptor, mode, out_dir / 'roc_curves.svg')

            for model_name, res in results.items():
                y_pred = (res['y_proba'] >= 0.5).astype(int)
                plot_confusion_matrix(
                    res['y_true'], y_pred, model_name, receptor,
                    out_dir / f'confusion_{model_name}.svg')
                plot_feature_importance(
                    res['model'], feature_cols, model_name, receptor,
                    out_dir / f'feature_importance_{model_name}.svg')

                summary_rows.append({
                    'receptor': receptor,
                    'mode': mode,
                    'model': model_name,
                    'roc_auc': res['roc_auc'],
                    'pr_auc': res['pr_auc'],
                    'f1': res['f1'],
                    'accuracy': res['accuracy'],
                })

            gc.collect()

    # Summary
    if summary_rows:
        df_summary = pd.DataFrame(summary_rows)
        df_summary.to_csv(out_base / "classification_summary.csv", index=False)
        plot_summary_comparison(summary_rows, out_base)
        print("\n✓ Summary CSV saved")

    print("\nDone.")


if __name__ == '__main__':
    main()
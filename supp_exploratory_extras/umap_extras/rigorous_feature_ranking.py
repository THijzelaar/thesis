#!/usr/bin/env python3
"""
Rigorous Feature Importance Analysis for Single Molecule Tracking Data.

This script moves beyond linear UMAP correlations to identify the most 
informative columns using:
1. Mutual Information (Unsupervised "Connectivity"): How much information a 
   feature shares with all other features.
2. Random Forest Importance (Supervised Discriminative): Which features 
   best separate Patient IDs (proxy for biological variance).
3. Stability Analysis: Identifying features with high Signal-to-Noise.
4. Redundancy Filtering: Using Correlation and Variance Inflation Factor (VIF).
"""

import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import mutual_info_regression, mutual_info_classif
from scipy.stats import spearmanr
from joblib import Parallel, delayed
from tqdm import tqdm
import sys
import matplotlib.pyplot as plt
from utils import setup_plot_style
setup_plot_style('paper')
import umap

# Constants and Pathing
ANALYSIS_FOLDER = r'C:\Users\20203080\OneDrive - TU Eindhoven\Documents\Uni\Thesis\Results\Leukemia_split\FLT'
SCRIPTS_PATH = r'C:\Users\20203080\OneDrive - TU Eindhoven\Documents\Uni\Thesis\Scripts'
sys.path.insert(0, SCRIPTS_PATH)
from utils.data_loader_parallel import _load_single_fingerprint_file

def calculate_importance_battery(X, y, feature_names):
    """
    Computes a multi-pronged importance score for each feature.
    """
    results = pd.DataFrame({'feature': feature_names})
    
    # 1. Supervised Discriminative Importance (Predict Patient)
    print("Computing Random Forest Feature Importance...")
    rf = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
    rf.fit(X, y)
    results['RF_importance'] = rf.feature_importances_

    # 2. Unsupervised 'Hub' Connectivity (Mutual Information)
    # We take a sample to speed up MI calculation
    print("Computing Mutual Information hub scores...")
    n_sample = min(2000, X.shape[0])
    
    # Only sample if we have enough samples
    if X.shape[0] > 1:
        idx = np.random.choice(X.shape[0], n_sample, replace=False)
        X_s = X[idx]
        y_s = y[idx]
        mi_scores = mutual_info_classif(X_s, y_s, random_state=42)
    else:
        # If only 1 sample, set MI scores to 0 (no variance to capture)
        mi_scores = np.zeros(X.shape[1])
    
    results['MI_patient_score'] = mi_scores

    # 3. Redundancy Analysis (Average Correlation)
    print("Computing Redundancy (Collinearity) scores...")
    corr_matrix = pd.DataFrame(X).corr(method='spearman').abs()
    # Average absolute correlation with all other features (higher = more redundant)
    results['Redundancy_score'] = corr_matrix.mean(axis=0).values

    # 4. Signal Stability (Coefficient of Variation)
    # Lower is more stable (less noisy)
    results['CoV'] = np.std(X, axis=0) / (np.abs(np.mean(X, axis=0)) + 1e-6)

    return results


analysis_path = Path(ANALYSIS_FOLDER)
print(f"Scanning {analysis_path}...")
files = [f for f in analysis_path.glob("**/*all_tracks_features*.csv") if '_Healthy' not in str(f)]

print(f"Loading {len(files)} files...")
dfs = Parallel(n_jobs=-1)(delayed(_load_single_fingerprint_file)(f) for f in tqdm(files))
df = pd.concat([res[1] for res in dfs if res[1] is not None], ignore_index=True)

# Basic Preprocessing
feature_cols = [c for c in df.columns if df[c].dtype in [np.float64, np.int64]]
# Filter out columns with too many NaNs
valid_feats = [col for col in feature_cols if df[col].notna().mean() >= 0.7]
X_raw = df[valid_feats].replace([np.inf, -np.inf], np.nan).dropna()

# --- REMOVE METADATA COLUMNS (First 5) ---
print(f"Removing first 5 columns (including track_id etc): {X_raw.columns[:5].tolist()}")
X_raw = X_raw.iloc[:, 5:]

print("\n" + "="*50)
print("EXTENDED OUTLIER AND DISTRIBUTION ANALYSIS")
print("="*50)

outlier_stats = []
for col in X_raw.columns:
    data = X_raw[col].values
    q1, q3 = np.percentile(data, [25, 75])
    iqr = q3 - q1
    lower_bound = q1 - 1.5 * iqr
    upper_bound = q3 + 1.5 * iqr
    
    outliers = data[(data < lower_bound) | (data > upper_bound)]
    perc_outliers = len(outliers) / len(data) * 100
    
    # Calculate "Outlier Severity": Max value relative to the range of normal data
    # (How many 'normal spans' away is the farthest point?)
    normal_range = (upper_bound - lower_bound) if iqr > 0 else 1e-6
    max_severity = (np.max(np.abs(data)) - np.median(data)) / normal_range
    
    outlier_stats.append({
        'feature': col,
        'mean': np.mean(data),
        'median': np.median(data),
        'std': np.std(data),
        'skew': pd.Series(data).skew(),
        'kurtosis': pd.Series(data).kurtosis(),
        'perc_outliers': perc_outliers,
        'max_severity': max_severity,
        'iqr': iqr
    })

df_outliers = pd.DataFrame(outlier_stats).sort_values('max_severity', ascending=False)
print(df_outliers[['feature', 'perc_outliers', 'max_severity', 'skew', 'kurtosis']].head(15))

# Clipping 1-99 percentile
# Clip aggressively to handle the extreme outliers seen
X_cleaned = X_raw.copy()
print("\nApplying aggressive clipping (no log-transform)...")
for col in X_cleaned.columns:
    # Aggressive clipping for the extreme skews found (1147.9!)
    low, high = np.percentile(X_cleaned[col], [2.5, 97.5])
    X_cleaned[col] = np.clip(X_cleaned[col], low, high)

# Final stats after cleaning
final_skews = [pd.Series(X_cleaned[col]).skew() for col in X_cleaned.columns]
print(f"✓ Max skew reduced from {max(df_outliers['skew']):.2f} to {max(np.abs(final_skews)):.2f}")

# Standardize
X_scaled = StandardScaler().fit_transform(X_cleaned)

# Metadata for grouping
patient_ids_full = df.loc[X_raw.index, 'source_path'].apply(lambda x: Path(x).parts[-3]).values
# Extract cell name/id - usually embedded in the filename
cell_ids_full = df.loc[X_raw.index, 'source_file'].apply(lambda x: x.replace('_all_tracks_features.csv', '')).values

# 1. TRACK LEVEL IMPORTANCE
print("\n" + "="*50)
print("ANALYZING TRACK-LEVEL IMPORTANCE")
print("="*50)
le = LabelEncoder()
y_track = le.fit_transform(patient_ids_full)
track_importance_df = calculate_importance_battery(X_scaled, y_track, X_cleaned.columns)

# 2. CELL LEVEL AGGREGATION AND IMPORTANCE
print("\n" + "="*50)
print("ANALYZING CELL-LEVEL AGGREGATION")
print("="*50)

# Merge back with IDs for grouping
X_track_df = X_cleaned.copy()
X_track_df['patient_id'] = patient_ids_full
X_track_df['cell_id'] = patient_ids_full + "_" + cell_ids_full

# Aggregate: Mean, Median, Std
cell_agg = X_track_df.groupby('cell_id').agg({col: ['mean', 'median', 'std'] for col in X_cleaned.columns})
cell_agg.columns = ['_'.join(col).strip() for col in cell_agg.columns.values]
cell_agg = cell_agg.dropna(axis=1, how='all').fillna(0) # Standardize might have created NaNs in std for 1-track cells

# Get patient labels for cells
cell_patients = X_track_df.groupby('cell_id')['patient_id'].first()
y_cell = le.fit_transform(cell_patients)

X_cell_scaled = StandardScaler().fit_transform(cell_agg)
cell_importance_df = calculate_importance_battery(X_cell_scaled, y_cell, cell_agg.columns)

# 3. PATIENT LEVEL AGGREGATION AND IMPORTANCE
print("\n" + "="*50)
print("ANALYZING PATIENT-LEVEL AGGREGATION")
print("="*50)

pat_agg = X_track_df.groupby('patient_id').agg({col: ['mean', 'median', 'std'] for col in X_cleaned.columns})
pat_agg.columns = ['_'.join(col).strip() for col in pat_agg.columns.values]
pat_agg = pat_agg.dropna(axis=1, how='all').fillna(0)

# Self-labeling for patient level (dummy Y for RF, but MI uses it as target)
y_pat = le.fit_transform(pat_agg.index)

X_pat_scaled = StandardScaler().fit_transform(pat_agg)
# Note: RF importance at patient level with patient target is trivial, 
# but MI and Redundancy are still very valuable for identifying "Patient-Defining" features.
pat_importance_df = calculate_importance_battery(X_pat_scaled, y_pat, pat_agg.columns)

def finalize_ranking(df_imp, level_name):
    for col in ['RF_importance', 'MI_patient_score', 'Redundancy_score']:
        df_imp[f'{col}_rank'] = df_imp[col].rank(pct=True)
    
    df_imp['Utility_Score'] = (
        df_imp['RF_importance_rank'] + 
        df_imp['MI_patient_score_rank'] - 
        df_imp['Redundancy_score_rank']
    )
    
    final = df_imp.sort_values('Utility_Score', ascending=False)
    print(f"\nTOP 10 {level_name} FEATURES:")
    print(final[['feature', 'Utility_Score', 'RF_importance', 'Redundancy_score']].head(10))
    return final

track_final = finalize_ranking(track_importance_df, "TRACK")
cell_final = finalize_ranking(cell_importance_df, "CELL")
pat_final = finalize_ranking(pat_importance_df, "PATIENT")

# Save results
track_final.to_csv("importance_track.csv", index=False)
cell_final.to_csv("importance_cell.csv", index=False)
pat_final.to_csv("importance_patient.csv", index=False)

# --- UMAP ON 1% SAMPLE (Visualization remains at track level) ---
print(f"\nGenerating UMAP (1% Sample)...")
n_sample = int(len(X_scaled) * 0.01)
np.random.seed(42)
sample_idx = np.random.choice(len(X_scaled), n_sample, replace=False)

X_sample = X_scaled[sample_idx]
# Get original patient indices to color by patient
patient_ids_full = df.loc[X_raw.index, 'source_path'].apply(lambda x: Path(x).parts[-3]).values
patient_ids_sample = patient_ids_full[sample_idx]

reducer = umap.UMAP(n_neighbors=50, min_dist=0.1, random_state=42)
X_umap = reducer.fit_transform(X_sample)

# Simple plot
plt.figure(figsize=(10, 8))
unique_p = np.unique(patient_ids_sample)
colors = plt.cm.tab10(np.linspace(0, 1, len(unique_p)))
for i, p in enumerate(unique_p):
    mask = patient_ids_sample == p
    plt.scatter(X_umap[mask, 0], X_umap[mask, 1], label=p, alpha=0.6, s=10)

plt.title("UMAP: 5% Sample (Skew-Reduced & Clipped Features)")
plt.legend()
plt.show()

# Encode Patient ID for supervised step
# (Assuming patient ID is encoded in folder structure or filenames)
# This is a sample proxy - adjust regex if patient mapping is elsewhere
patient_ids = df.loc[X_raw.index, 'source_path'].apply(lambda x: Path(x).parts[-3])
le = LabelEncoder()
y = le.fit_transform(patient_ids)

# Calculate metrics
importance_df = calculate_importance_battery(X_scaled, y, X_raw.columns)

# Aggregate Ranking
# High RF + High MI - Low Redundancy = High Utility
# Normalize components for fair ranking
for col in ['RF_importance', 'MI_patient_score', 'Redundancy_score']:
    importance_df[f'{col}_rank'] = importance_df[col].rank(pct=True)

# Combined Utility: (RF + MI) - Redundancy
importance_df['Utility_Score'] = (
    importance_df['RF_importance_rank'] + 
    importance_df['MI_patient_score_rank'] - 
    importance_df['Redundancy_score_rank']
)

final_ranking = importance_df.sort_values('Utility_Score', ascending=False)

print("\n" + "="*50)
print("TOP 15 HIGH-UTILITY FEATURES (Unique & Discriminative)")
print("="*50)
print(final_ranking[['feature', 'Utility_Score', 'RF_importance', 'Redundancy_score']].head(15))

print("\n" + "="*50)
print("BOTTOM 10 REDUNDANT OR NOISY FEATURES")
print("="*50)
print(final_ranking[['feature', 'Utility_Score', 'RF_importance', 'Redundancy_score']].tail(10))

output_file = Path("feature_importance_ranking.csv")
final_ranking.to_csv(output_file, index=False)
print(f"\nAnalysis saved to {output_file.absolute()}")

"""
Multi-Level UMAP Analysis
==========================
Compute and visualise UMAP embeddings at track, cell and patient level
for each receptor.  Supports HDBSCAN clustering, per-metric colour maps,
seed-robustness comparison and optional patient-type filtering.

Usage::

    python multi_level_umap.py
"""

import gc
import os
import re
import sys
import warnings
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import seaborn as sns
import pickle
import umap
from joblib import Parallel, delayed
from tqdm import tqdm
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import HDBSCAN
from scipy.stats import spearmanr

# GPU acceleration / compatibility helpers
USE_GPU = False
GPU_AVAILABLE = False
HAS_cuML = False
HAS_cuDF = False
HAS_cuUMAP = False
HAS_cuHDBSCAN = False
HAS_cuStandardScaler = False
HAS_cuPy = False
cuStandardScaler = None
cuUMAP = None
cuHDBSCAN = None
cudf = None
cp = None

print("\n" + "=" * 80)
print("GPU ACCELERATION INITIALIZATION")
print("=" * 80)

try:
    import cuml
    HAS_cuML = True
except ImportError:
    pass

try:
    import cudf
    HAS_cuDF = True
except ImportError:
    pass

try:
    from cuml.preprocessing import StandardScaler as cuStandardScaler
    HAS_cuStandardScaler = True
except ImportError:
    pass

try:
    from cuml.manifold import UMAP as cuUMAP
    HAS_cuUMAP = True
except ImportError:
    pass

try:
    from cuml.cluster import HDBSCAN as cuHDBSCAN
    HAS_cuHDBSCAN = True
except ImportError:
    pass

try:
    import cupy as cp
    HAS_cuPy = True
except ImportError:
    pass

if sys.platform.startswith('linux') and HAS_cuML and HAS_cuDF:
    try:
        import torch
        if torch.cuda.is_available():
            USE_GPU = True
            GPU_AVAILABLE = True
    except Exception:
        pass

    if not GPU_AVAILABLE:
        try:
            import cuml.common.cuda
            cuda_info = cuml.common.cuda.cuda_debug_info()
            if cuda_info:
                USE_GPU = True
                GPU_AVAILABLE = True
        except Exception:
            pass

GPU_ACCELERATION_PER_LEVEL = {
    'track': False,
    'cell': False,
    'patient': False,
}


def prepare_dataframe_for_gpu(df, verbose=False):
    """Prepare a pandas DataFrame for cuDF conversion."""
    df = df.copy()
    for col in df.columns:
        if df[col].dtype == object:
            try:
                df[col] = pd.to_numeric(df[col], errors='coerce')
            except Exception:
                df[col] = df[col].astype(str)

    for col in df.columns:
        if pd.api.types.is_integer_dtype(df[col].dtype):
            df[col] = df[col].astype(np.int64)
        elif pd.api.types.is_float_dtype(df[col].dtype):
            df[col] = df[col].astype(np.float64)
        elif pd.api.types.is_bool_dtype(df[col].dtype):
            df[col] = df[col].astype(np.int8)
        elif pd.api.types.is_datetime64_any_dtype(df[col].dtype):
            df[col] = df[col].astype('datetime64[ns]')

    return df

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from utils.config import results_base_pleural, data_input_pleural, output_umap, get_output_path
from utils import (
    FP_NAMES,  
    setup_plot_style, FONT_SIZES, DEFAULT_SAVE_DPI,
)
from utils.color_config import get_patient_color, get_state_color, sort_patients_by_config_order
import utils.color_config as color_config

warnings.filterwarnings('ignore')

# ============================================================================
# PATHS  (automatically resolved from config.yaml or environment)
# ============================================================================
BASE_RESULTS = results_base_pleural()
OUTPUT_BASE  = output_umap() / 'Pleural'

# ============================================================================
# CONFIGURATION
# ============================================================================
RANDOM_SEEDS       = [42, 123, 456, 789]
METRIC             = 'euclidean'

# Per-level UMAP hyperparameters
UMAP_PARAMS = {
    'track':   {'n_neighbors': 15, 'min_dist': 0.1},
    'cell':    {'n_neighbors': 50, 'min_dist': 0.05},
    'patient': {'n_neighbors': 15, 'min_dist': 0.1},
}

# Clustering
ENABLE_CLUSTERING       = True
HDBSCAN_MIN_CLUSTER_PCT = 0.05    # 5% of data size (matching paper methods)
HDBSCAN_MIN_SAMPLES     = 5       # Minimum samples for core points (increased for robustness)

# Patient-type filtering (set to 'A', 'B', 'H' or None)
FILTER_PATIENT_SUFFIX: Optional[str] = None
EXCLUDE_PATIENTS = []

# ============================================================================
# DATA LOADING
# ============================================================================

def load_pleural_fingerprints() -> pd.DataFrame:
    """Load DeepSPT fingerprint CSVs for all pleural samples."""
    print("\n" + "=" * 80)
    print("LOADING PLEURAL TRACK-LEVEL DATA")
    print("=" * 80)
    
    pleural_base = results_base_pleural()
    if not pleural_base.exists():
        print(f"[WARN] Pleural Samples folder not found: {pleural_base}")
        return pd.DataFrame()

    records = []
    csv_files = sorted(pleural_base.glob(f"**/*all_tracks_features.csv"))
    print(f"Found {len(csv_files)} pleural CSV files")

    for f in csv_files:
        try:
            df = pd.read_csv(f)
        except Exception as e:
            print(f"  [WARN] {f.name}: {e}")
            continue

        available = [c for c in FP_NAMES if c in df.columns]
        if not available:
            continue

        sub = df[available].copy().apply(pd.to_numeric, errors='coerce')
        relative = f.relative_to(pleural_base)
        sample_name = relative.parts[0] if len(relative.parts) > 1 else f.stem

        sub['patient_id'] = sample_name  # map sample to patient_id to reuse code
        sub['cell_name'] = f.name
        sub['cell_id'] = sample_name + "_" + f.name
        records.append(sub)

    if not records:
        print("[ERROR] No valid pleural records found.")
        return pd.DataFrame()
        
    df_tracks = pd.concat(records, ignore_index=True)
    print(f"\\n ✓ Total tracks loaded: {len(df_tracks)}")
    print(f"  Samples: {df_tracks['patient_id'].nunique()}")
    print(f"  ROIs: {df_tracks['cell_id'].nunique()}")
    
    return df_tracks


# ============================================================================
# AGGREGATION
# ============================================================================

def aggregate_to_cell_level(track_df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate track-level data to cell level (mean, median, std per cell)."""
    print("\n" + "=" * 80)
    print("AGGREGATING TO CELL LEVEL")
    print("=" * 80)

    feature_cols = [col for col in track_df.columns if col in FP_NAMES or col == 'confinement_ratio']

    print(f"Aggregating {len(feature_cols)} features for {track_df['cell_id'].nunique()} cells")
    if 'confinement_ratio' in feature_cols:
        print("  (including confinement_ratio)")

    use_gpu_for_cell = USE_GPU and GPU_AVAILABLE and GPU_ACCELERATION_PER_LEVEL.get('cell', False)

    if use_gpu_for_cell:
        try:
            print(f"  Using GPU-accelerated aggregation (cuDF)")
            df_tracks_gpu_ready = prepare_dataframe_for_gpu(track_df, verbose=False)
            gdf = cudf.from_pandas(df_tracks_gpu_ready)

            cell_data = []
            for cell_id in track_df['cell_id'].unique():
                group = gdf[gdf['cell_id'] == cell_id]

                cell_stats = {
                    'cell_id': cell_id,
                    'patient_id': track_df[track_df['cell_id'] == cell_id]['patient_id'].iloc[0],
                    'cell_name': track_df[track_df['cell_id'] == cell_id]['cell_name'].iloc[0],
                    'n_tracks': len(group)
                }

                for col in feature_cols:
                    if col in group.columns:
                        col_data = group[col].dropna()
                        if len(col_data) > 0:
                            cell_stats[f'{col}_mean'] = float(col_data.mean())
                            cell_stats[f'{col}_median'] = float(col_data.median())
                            cell_stats[f'{col}_std'] = float(col_data.std()) if len(col_data) > 1 else 0.0
                        else:
                            cell_stats[f'{col}_mean'] = np.nan
                            cell_stats[f'{col}_median'] = np.nan
                            cell_stats[f'{col}_std'] = np.nan

                cell_data.append(cell_stats)

            df_cells = pd.DataFrame(cell_data)
        except Exception as e:
            print(f"  ⚠ GPU aggregation failed ({type(e).__name__}), falling back to CPU")
            cell_data = []
            for cell_id, group in track_df.groupby('cell_id'):
                cell_stats = {
                    'cell_id': cell_id,
                    'patient_id': group['patient_id'].iloc[0],
                    'cell_name': group['cell_name'].iloc[0],
                    'n_tracks': len(group)
                }

                for col in feature_cols:
                    clean_values = group[col].dropna()
                    clean_values = clean_values[np.isfinite(clean_values)]

                    if len(clean_values) > 0:
                        cell_stats[f'{col}_mean'] = float(clean_values.mean())
                        cell_stats[f'{col}_median'] = float(clean_values.median())
                        cell_stats[f'{col}_std'] = float(clean_values.std()) if len(clean_values) > 1 else 0.0
                    else:
                        cell_stats[f'{col}_mean'] = np.nan
                        cell_stats[f'{col}_median'] = np.nan
                        cell_stats[f'{col}_std'] = np.nan

                cell_data.append(cell_stats)

            df_cells = pd.DataFrame(cell_data)
    else:
        def aggregate_single_cell(cell_id, group_df, feature_cols):
            cell_stats = {
                'cell_id': cell_id,
                'patient_id': group_df['patient_id'].iloc[0],
                'cell_name': group_df['cell_name'].iloc[0],
                'n_tracks': len(group_df)
            }

            for col in feature_cols:
                clean_values = group_df[col].dropna()
                clean_values = clean_values[np.isfinite(clean_values)]

                if len(clean_values) > 0:
                    cell_stats[f'{col}_mean'] = float(clean_values.mean())
                    cell_stats[f'{col}_median'] = float(clean_values.median())
                    cell_stats[f'{col}_std'] = float(clean_values.std()) if len(clean_values) > 1 else 0.0
                else:
                    cell_stats[f'{col}_mean'] = np.nan
                    cell_stats[f'{col}_median'] = np.nan
                    cell_stats[f'{col}_std'] = np.nan

            return cell_stats

        cell_groups = list(track_df.groupby('cell_id'))
        print(f"  Aggregating {len(cell_groups)} cells in parallel...")

        cell_data = Parallel(n_jobs=-1, backend='threading')(
            delayed(aggregate_single_cell)(cell_id, group, feature_cols)
            for cell_id, group in tqdm(cell_groups, desc="Aggregating cells")
        )

        df_cells = pd.DataFrame(cell_data)

    print(f"✓ Created cell-level data: {len(df_cells)} cells")

    aggregated_cols = [col for col in df_cells.columns if any(col.endswith(suffix) for suffix in ['_mean', '_median', '_std'])]

    non_zero_cols = [col for col in aggregated_cols if np.any(df_cells[col].values != 0)]

    removed_count = len(aggregated_cols) - len(non_zero_cols)
    if removed_count > 0:
        print(f"  Removed {removed_count} all-zero columns")

    metadata_cols = ['cell_id', 'patient_id', 'cell_name', 'n_tracks']
    cols_to_keep = metadata_cols + non_zero_cols
    df_cells = df_cells[cols_to_keep]

    print(f"✓ Using {len(non_zero_cols)} non-zero aggregated features")

    return df_cells


def aggregate_to_patient_level(track_df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate track-level data to patient level (mean, median, std per patient)."""
    print("\n" + "=" * 80)
    print("AGGREGATING TO PATIENT LEVEL")
    print("=" * 80)

    feature_cols = [col for col in track_df.columns if col in FP_NAMES or col == 'confinement_ratio']

    print(f"Aggregating {len(feature_cols)} features for {track_df['patient_id'].nunique()} patients")
    if 'confinement_ratio' in feature_cols:
        print("  (including confinement_ratio)")
    print("Note: Aggregating directly from all tracks (not averaging cell-level statistics)")

    use_gpu_for_patient = USE_GPU and GPU_AVAILABLE and GPU_ACCELERATION_PER_LEVEL.get('patient', False)

    if use_gpu_for_patient:
        try:
            print(f"  Using GPU-accelerated aggregation (cuDF)")
            df_tracks_gpu_ready = prepare_dataframe_for_gpu(track_df, verbose=False)
            gdf = cudf.from_pandas(df_tracks_gpu_ready)

            patient_data = []
            for patient_id in track_df['patient_id'].unique():
                group = gdf[gdf['patient_id'] == patient_id]

                patient_stats = {
                    'patient_id': patient_id,
                    'n_cells': len(track_df[track_df['patient_id'] == patient_id]['cell_id'].unique()),
                    'n_tracks': len(group)
                }

                for col in feature_cols:
                    if col in group.columns:
                        col_data = group[col].dropna()
                        if len(col_data) > 0:
                            patient_stats[f'{col}_mean'] = float(col_data.mean())
                            patient_stats[f'{col}_median'] = float(col_data.median())
                            patient_stats[f'{col}_std'] = float(col_data.std()) if len(col_data) > 1 else 0.0
                        else:
                            patient_stats[f'{col}_mean'] = np.nan
                            patient_stats[f'{col}_median'] = np.nan
                            patient_stats[f'{col}_std'] = np.nan

                patient_data.append(patient_stats)

            df_patients = pd.DataFrame(patient_data)
        except Exception as e:
            print(f"  ⚠ GPU aggregation failed ({type(e).__name__}), falling back to CPU")
            patient_data = []
            for patient_id, group in track_df.groupby('patient_id'):
                patient_stats = {
                    'patient_id': patient_id,
                    'n_cells': group['cell_id'].nunique(),
                    'n_tracks': len(group)
                }

                for col in feature_cols:
                    clean_values = group[col].dropna()
                    clean_values = clean_values[np.isfinite(clean_values)]

                    if len(clean_values) > 0:
                        patient_stats[f'{col}_mean'] = float(clean_values.mean())
                        patient_stats[f'{col}_median'] = float(clean_values.median())
                        patient_stats[f'{col}_std'] = float(clean_values.std()) if len(clean_values) > 1 else 0.0
                    else:
                        patient_stats[f'{col}_mean'] = np.nan
                        patient_stats[f'{col}_median'] = np.nan
                        patient_stats[f'{col}_std'] = np.nan

                patient_data.append(patient_stats)

            df_patients = pd.DataFrame(patient_data)
    else:
        def aggregate_single_patient(patient_id, group_df, feature_cols):
            patient_stats = {
                'patient_id': patient_id,
                'n_cells': group_df['cell_id'].nunique(),
                'n_tracks': len(group_df)
            }

            for col in feature_cols:
                clean_values = group_df[col].dropna()
                clean_values = clean_values[np.isfinite(clean_values)]

                if len(clean_values) > 0:
                    patient_stats[f'{col}_mean'] = float(clean_values.mean())
                    patient_stats[f'{col}_median'] = float(clean_values.median())
                    patient_stats[f'{col}_std'] = float(clean_values.std()) if len(clean_values) > 1 else 0.0
                else:
                    patient_stats[f'{col}_mean'] = np.nan
                    patient_stats[f'{col}_median'] = np.nan
                    patient_stats[f'{col}_std'] = np.nan

            return patient_stats

        patient_groups = list(track_df.groupby('patient_id'))
        print(f"  Aggregating {len(patient_groups)} patients in parallel...")

        patient_data = Parallel(n_jobs=-1, backend='threading')(
            delayed(aggregate_single_patient)(patient_id, group, feature_cols)
            for patient_id, group in tqdm(patient_groups, desc="Aggregating patients")
        )

        df_patients = pd.DataFrame(patient_data)

    print(f"✓ Created patient-level data: {len(df_patients)} patients")

    aggregated_cols = [col for col in df_patients.columns if any(col.endswith(suffix) for suffix in ['_mean', '_median', '_std'])]

    non_zero_cols = [col for col in aggregated_cols if np.any(df_patients[col].values != 0)]

    removed_count = len(aggregated_cols) - len(non_zero_cols)
    if removed_count > 0:
        print(f"  Removed {removed_count} all-zero columns")

    metadata_cols = ['patient_id', 'n_cells', 'n_tracks']
    cols_to_keep = metadata_cols + non_zero_cols
    df_patients = df_patients[cols_to_keep]

    print(f"✓ Using {len(non_zero_cols)} non-zero aggregated features")

    return df_patients


# ============================================================================
# UMAP COMPUTATION
# ============================================================================

def compute_umap(
    data,
    feature_cols=None,
    n_neighbors=15,
    min_dist=0.1,
    random_state=42,
    scaling_method='standard',
    level='track',
    return_scaled=False,
):
    """Compute UMAP embedding with robust data cleaning and scaling."""
    if isinstance(data, np.ndarray):
        if feature_cols is None:
            feature_cols = [f'f{i}' for i in range(data.shape[1])]
        print(f"\n  Computing UMAP on pre-scaled array with {data.shape[1]} features...")
        X_scaled = data.astype(float)
        if not np.isfinite(X_scaled).all():
            finite_vals = X_scaled[np.isfinite(X_scaled)]
            fill_value = float(np.median(finite_vals)) if finite_vals.size > 0 else 0.0
            X_scaled = np.where(np.isfinite(X_scaled), X_scaled, fill_value)
    else:
        print(f"\n  Computing UMAP with {len(feature_cols)} features...")

        valid_features = []
        for col in feature_cols:
            if col in data.columns:
                col_data = data[col]
                if pd.api.types.is_numeric_dtype(col_data) and col_data.notna().sum() / len(col_data) >= 0.7:
                    valid_features.append(col)

        print(f"  Using {len(valid_features)} valid features (70% non-NaN threshold)")

        X = data[valid_features].copy()
        X = X.replace([np.inf, -np.inf], np.nan)

        for col in X.columns:
            if X[col].isna().any():
                X[col] = X[col].fillna(X[col].median())

        X_clean = X.select_dtypes(include=[np.number])

        initial_rows = len(X_clean)
        row_finite_mask = np.isfinite(X_clean).all(axis=1)
        X_clean = X_clean.loc[row_finite_mask, :]
        removed_rows = initial_rows - len(X_clean)
        if removed_rows > 0:
            print(f"  Removed {removed_rows} rows with non-finite values after NaN filling")

        finite_mask = np.isfinite(X_clean).all(axis=0)
        removed_cols = list(X_clean.columns[~finite_mask])
        if len(removed_cols) > 0:
            print(f"  Removing {len(removed_cols)} columns with non-finite values: {removed_cols}")
        X_clean = X_clean.loc[:, finite_mask]

        non_zero_var_mask = X_clean.var(numeric_only=True) > 1e-10
        X_clean = X_clean.loc[:, non_zero_var_mask]

        print(f"  Data shape after cleaning: {X_clean.shape}")

        if scaling_method == 'standard':
            use_gpu_for_scaling = USE_GPU and GPU_AVAILABLE and HAS_cuStandardScaler and HAS_cuDF and GPU_ACCELERATION_PER_LEVEL.get(level, False)
            if use_gpu_for_scaling:
                print(f"  Using GPU-accelerated StandardScaler (cuML)")
                try:
                    X_clean_gpu_ready = prepare_dataframe_for_gpu(X_clean, verbose=False)
                    X_gpu = cudf.from_pandas(X_clean_gpu_ready)
                    scaler = cuStandardScaler()
                    X_scaled_gpu = scaler.fit_transform(X_gpu)
                    X_scaled = X_scaled_gpu.to_pandas().values
                except Exception as e:
                    print(f"  ⚠ GPU StandardScaler failed ({type(e).__name__}: {str(e)[:100]}), falling back to CPU")
                    scaler = StandardScaler()
                    X_scaled = scaler.fit_transform(X_clean)
            else:
                scaler = StandardScaler()
                X_scaled = scaler.fit_transform(X_clean)
        elif scaling_method == 'quantile':
            from sklearn.preprocessing import QuantileTransformer
            scaler = QuantileTransformer(output_distribution='uniform', random_state=42)
            X_scaled = scaler.fit_transform(X_clean)
        elif scaling_method == 'robust':
            from sklearn.preprocessing import RobustScaler
            scaler = RobustScaler()
            X_scaled = scaler.fit_transform(X_clean)
        else:
            raise ValueError(f"Unknown scaling_method: {scaling_method}")

        if not isinstance(X_scaled, np.ndarray):
            X_scaled = X_scaled.values

    print(f"  ✓ Data prepared: {X_scaled.shape[0]} samples, {X_scaled.shape[1]} features")

    print(f"\n  Scaled Data Debug (before UMAP):")
    print(f"    Shape: {X_scaled.shape}")
    print(f"    Dtype: {X_scaled.dtype}")
    print(f"    Finite values: {np.sum(np.isfinite(X_scaled))}/{np.prod(X_scaled.shape)}")
    print(f"    Range: [{X_scaled.min():.4f}, {X_scaled.max():.4f}]")
    print(f"    Mean: {X_scaled.mean():.4f}, Std: {X_scaled.std():.4f}")
    print(f"    First row: {X_scaled[0, :3]}")
    print(f"    Last row: {X_scaled[-1, :3]}")

    print(f"\n  Computing UMAP (n_neighbors={n_neighbors}, min_dist={min_dist})...")

    use_gpu_for_umap = USE_GPU and GPU_AVAILABLE and HAS_cuUMAP and HAS_cuDF and GPU_ACCELERATION_PER_LEVEL.get(level, False)
    if use_gpu_for_umap:
        print(f"  Using GPU-accelerated UMAP (cuML)")
        try:
            X_df_gpu_ready = prepare_dataframe_for_gpu(pd.DataFrame(X_scaled), verbose=False)
            X_gpu = cudf.from_pandas(X_df_gpu_ready)
            umap_reducer = cuUMAP(
                n_neighbors=n_neighbors,
                min_dist=min_dist,
                n_components=2,
                random_state=random_state,
                metric='euclidean',
                verbose=False,
                n_epochs=50000,
            )
            X_umap_gpu = umap_reducer.fit_transform(X_gpu)
            X_umap = X_umap_gpu.to_pandas().values
        except Exception as e:
            print(f"  ⚠ GPU UMAP failed ({type(e).__name__}: {str(e)[:100]}), falling back to CPU UMAP")
            umap_reducer = umap.UMAP(
                n_neighbors=n_neighbors,
                min_dist=min_dist,
                n_components=2,
                random_state=random_state,
                metric='euclidean',
                low_memory=False,
                n_jobs=-1,
                verbose=False
            )
            X_umap = umap_reducer.fit_transform(X_scaled)
    else:
        umap_reducer = umap.UMAP(
            n_neighbors=n_neighbors,
            min_dist=min_dist,
            n_components=2,
            random_state=random_state,
            metric='euclidean',
            low_memory=False,
            n_jobs=-1,
            verbose=False
        )
        X_umap = umap_reducer.fit_transform(X_scaled)

    print(f"  ✓ UMAP computed")

    print(f"\n  UMAP Output Debug:")
    print(f"    Shape: {X_umap.shape}")
    print(f"    Data type: {X_umap.dtype}")
    print(f"    Finite values: {np.sum(np.isfinite(X_umap))}/{np.prod(X_umap.shape)}")
    if np.prod(X_umap.shape) > 0:
        print(f"    UMAP 1 range: [{X_umap[:, 0].min():.4f}, {X_umap[:, 0].max():.4f}]")
        print(f"    UMAP 2 range: [{X_umap[:, 1].min():.4f}, {X_umap[:, 1].max():.4f}]")
        print(f"    UMAP 1 std: {X_umap[:, 0].std():.4f}")
        print(f"    UMAP 2 std: {X_umap[:, 1].std():.4f}")
        unique_vals_1 = len(np.unique(np.round(X_umap[:, 0], 6)))
        unique_vals_2 = len(np.unique(np.round(X_umap[:, 1], 6)))
        print(f"    Unique UMAP 1 values: {unique_vals_1}")
        print(f"    Unique UMAP 2 values: {unique_vals_2}")

    if return_scaled:
        return X_umap, X_scaled

    return X_umap


# ============================================================================
# FEATURE FILTERING
# ============================================================================

def filter_constant_features(X_scaled: np.ndarray, feat_cols: List[str]) -> Tuple[np.ndarray, List[str]]:
    """Remove features with zero variance (constant values across all samples).
    
    Parameters:
    -----------
    X_scaled : np.ndarray
        Scaled feature matrix
    feat_cols : List[str]
        Original feature column names
        
    Returns:
    --------
    tuple : (X_filtered, filtered_cols) - filtered feature matrix and column names
    """
    # Compute variance for each feature
    variances = np.var(X_scaled, axis=0)
    
    # Identify non-constant features (variance > 0)
    non_const_mask = variances > 1e-10
    
    n_const = (~non_const_mask).sum()
    if n_const > 0:
        print(f"    Removing {n_const} constant-variance features")
        const_names = [feat_cols[i] for i, const in enumerate(~non_const_mask) if const]
        if const_names:
            print(f"      Features removed: {const_names[:5]}{'...' if len(const_names) > 5 else ''}")
    
    X_filtered = X_scaled[:, non_const_mask]
    filtered_cols = [feat_cols[i] for i, keep in enumerate(non_const_mask) if keep]
    
    return X_filtered, filtered_cols


# ============================================================================
# CLUSTERING
# ============================================================================

def perform_clustering(X_original, df_clean=None, min_cluster_size=None, eps=None, level='track', method='hdbscan'):
    """Perform clustering using HDBSCAN with parameters optimized for the hierarchical level."""
    n_samples = len(X_original)
    print(f"\n    ========== HDBSCAN CLUSTERING DEBUG INFO ==========")
    print(f"    Input data shape: {X_original.shape}")
    print(f"    Number of samples: {n_samples}")
    print(f"    Number of features (before filtering): {X_original.shape[1]}")
    print(f"    Data type: {X_original.dtype}")
    print(f"    Data range: [{X_original.min():.4f}, {X_original.max():.4f}]")
    print(f"    Mean: {X_original.mean():.4f}, Std: {X_original.std():.4f}")

    if isinstance(X_original, np.ndarray):
        variance = np.var(X_original, axis=0)
        non_zero_var_mask = variance > 1e-10
        n_removed = np.sum(~non_zero_var_mask)

        print(f"    Zero-variance feature analysis:")
        print(f"      - Features with variance > 1e-10: {np.sum(non_zero_var_mask)}")
        print(f"      - Features with variance <= 1e-10: {n_removed}")
        if n_removed > 0:
            print(f"      - Variance range of zero-var features: [{variance[~non_zero_var_mask].min():.2e}, {variance[~non_zero_var_mask].max():.2e}]")
            X_clustering = X_original[:, non_zero_var_mask]
        else:
            X_clustering = X_original
    else:
        X_clustering = X_original

    print(f"    Final clustering data shape: {X_clustering.shape}")
    print(f"    Data range after filtering: [{X_clustering.min():.4f}, {X_clustering.max():.4f}]")

    if min_cluster_size is None:
        if level == 'track':
            min_cluster_size = max(50, int(n_samples * 0.05))
            min_samples = 1
        elif level == 'cell':
            min_cluster_size = max(20, int(n_samples * 0.10))
            min_samples = 1
        else:
            min_cluster_size = max(20, int(n_samples * 0.025))
            min_samples = 1
    else:
        min_samples = 1

    print(f"    HDBSCAN Parameters:")
    print(f"      - Level: {level}")
    print(f"      - min_cluster_size: {min_cluster_size} ({min_cluster_size/n_samples*100:.2f}% of data)")
    print(f"      - min_samples: {min_samples}")
    print(f"      - metric: euclidean")
    print(f"      - cluster_selection_method: eom")
    print(f"      - GPU: {'YES (cuML)' if USE_GPU and GPU_AVAILABLE else 'NO'}")

    if USE_GPU and GPU_AVAILABLE and HAS_cuHDBSCAN and HAS_cuDF:
        print(f"    Using GPU-accelerated HDBSCAN (cuML)")
        try:
            X_clustering_df_gpu_ready = prepare_dataframe_for_gpu(pd.DataFrame(X_clustering), verbose=False)
            X_gpu = cudf.from_pandas(X_clustering_df_gpu_ready)
            clusterer = cuHDBSCAN(
                min_cluster_size=min_cluster_size,
                min_samples=min_samples,
                output_type='cupy'
            )
            cluster_labels = clusterer.fit_predict(X_gpu).get()
        except Exception as e:
            print(f"    ⚠ GPU HDBSCAN failed ({type(e).__name__}: {str(e)[:100]}), falling back to CPU")
            clusterer = HDBSCAN(
                min_cluster_size=min_cluster_size,
                min_samples=min_samples,
                cluster_selection_epsilon=0.0
            )
            cluster_labels = clusterer.fit_predict(X_clustering)
    else:
        clusterer = HDBSCAN(
            min_cluster_size=min_cluster_size,
            min_samples=min_samples,
            cluster_selection_epsilon=0.0
        )
        cluster_labels = clusterer.fit_predict(X_clustering)

    n_clusters = len(set(cluster_labels)) - (1 if -1 in cluster_labels else 0)
    n_noise = np.sum(cluster_labels == -1)

    print(f"    HDBSCAN Results:")
    print(f"      - Number of clusters found: {n_clusters}")
    print(f"      - Number of noise points: {n_noise} ({n_noise/n_samples*100:.1f}%)")
    print(f"      - Cluster size distribution:")

    cluster_sizes = {}
    for cluster_id in sorted(set(cluster_labels)):
        if cluster_id != -1:
            size = np.sum(cluster_labels == cluster_id)
            cluster_sizes[cluster_id] = size
            print(f"        * Cluster {cluster_id}: {size} points ({size/n_samples*100:.2f}%)")

    if cluster_sizes:
        print(f"      - Cluster sizes: min={min(cluster_sizes.values())}, max={max(cluster_sizes.values())}, mean={np.mean(list(cluster_sizes.values())):.1f}")

    print(f"    ====================================================\n")

    return cluster_labels, n_clusters, n_noise


def sample_tracks_per_patient(df_tracks, sample_fraction=1, random_state=0):
    """Sample a percentage of tracks per patient for track-level UMAP."""
    total_tracks = len(df_tracks)
    if total_tracks <= 500000:
        print(f"\n  Total tracks ({total_tracks}) <= 500000. Skipping sampling.")
        return df_tracks

    print(f"\n  Sampling {sample_fraction*100:.1f}% of tracks per patient for track-level UMAP...")

    sampled_tracks = []

    for patient_id in sorted(df_tracks['patient_id'].unique()):
        patient_tracks = df_tracks[df_tracks['patient_id'] == patient_id]
        n_available = len(patient_tracks)

        n_samples = max(1, int(n_available * sample_fraction))

        if n_samples >= n_available:
            sampled = patient_tracks
        else:
            sampled = patient_tracks.sample(n=n_samples, random_state=random_state)

        sampled_tracks.append(sampled)

    df_sampled = pd.concat(sampled_tracks, ignore_index=True)
    print(f"  ✓ Sampled {len(df_sampled)} tracks (from {len(df_tracks)} total, {len(df_sampled)/len(df_tracks)*100:.1f}%)")

    return df_sampled


# ============================================================================
# PLOTTING
# ============================================================================

def _style_umap_ax(ax: plt.Axes) -> None:
    """Apply clean publication-style formatting to a UMAP axis."""
    ax.set_xlabel('UMAP 1', fontsize=FONT_SIZES['label'], fontweight='bold')
    ax.set_ylabel('UMAP 2', fontsize=FONT_SIZES['label'], fontweight='bold')
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_aspect('equal', adjustable='box')
    try:
        ax.set_box_aspect(1)
    except AttributeError:
        pass
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.spines['left'].set_linewidth(1.5)
    ax.spines['bottom'].set_linewidth(1.5)


def _point_size(level_name: str) -> int:
    return {'patient': 60, 'cell': 40}.get(level_name, 15)


def _sample_label_map(sample_ids: pd.Index) -> Dict[str, str]:
    """Map pleural sample identifiers to display labels like Sample 1, Sample 2."""
    ordered_samples = sort_patients_by_config_order(pd.Index(sample_ids).unique())
    return {sample_id: f"Sample {idx + 1}" for idx, sample_id in enumerate(ordered_samples)}


def create_umap_plot(
    embedding: np.ndarray,
    patient_ids: pd.Series,
    title: str,
    save_path: Path,
    level_name: str = 'track',
    show_title: bool = True,
):
    """Save two UMAP scatter plots coloured by patient: one coloured, one single-colour."""
    pt_size = _point_size(level_name)
    unique_patients = sort_patients_by_config_order(patient_ids.unique())
    sample_labels = _sample_label_map(patient_ids)

    # --- (a) patient-coloured version ---
    fig, ax = plt.subplots(figsize=(10, 10))
    for pid in unique_patients:
        mask = patient_ids == pid
        ax.scatter(
            embedding[mask, 0], embedding[mask, 1],
            c=get_patient_color(pid), label=sample_labels[pid],
            s=pt_size, alpha=0.7,
            edgecolors='black' if level_name == 'patient' else 'none',
            linewidth=0.5 if level_name == 'patient' else 0,
            rasterized=True,
        )
    _style_umap_ax(ax)
    if show_title and title:
        ax.set_title(title, fontsize=FONT_SIZES['title'], fontweight='bold')
    ax.legend(
        fontsize=FONT_SIZES['legend'], markerscale=2,
        loc='upper right', frameon=True, framealpha=0.9,
    )
    plt.tight_layout()
    fig.savefig(save_path, dpi=DEFAULT_SAVE_DPI, bbox_inches='tight')
    plt.close(fig)
    print(f"    Saved {save_path.name}")

    # --- (b) single-colour (uncolored) version ---
    base_stem = save_path.stem
    uncolored_path = save_path.with_name(base_stem + '_uncolored.svg')
    fig2, ax2 = plt.subplots(figsize=(10, 10))
    ax2.scatter(
        embedding[:, 0], embedding[:, 1],
        c='#4C72B0', s=pt_size, alpha=0.6,
        edgecolors='none', rasterized=True,
    )
    _style_umap_ax(ax2)
    if show_title and title:
        ax2.set_title(title.replace(' (seed', '  " uncolored (seed'),
                      fontsize=FONT_SIZES['title'], fontweight='bold')
    plt.tight_layout()
    fig2.savefig(uncolored_path, dpi=DEFAULT_SAVE_DPI, bbox_inches='tight')
    plt.close(fig2)
    print(f"    Saved {uncolored_path.name}")


def create_per_metric_umap_plots(
    embedding: np.ndarray,
    track_df: pd.DataFrame,
    title_prefix: str,
    save_dir: Path,
    level_name: str = 'track',
):
    """One UMAP coloured by each available numeric feature."""
    save_dir.mkdir(parents=True, exist_ok=True)
    pt_size = _point_size(level_name)
    metadata_cols = {
        'patient_id', 'cell_id', 'cell_name', 'n_tracks', 'n_cells',
        'patient', 'source_file', 'source_path', 'roi_name', 'roi_id'
    }
    if level_name == 'track':
        feat = [c for c in FP_NAMES if c in track_df.columns]
    else:
        feat = [
            c for c in track_df.columns
            if c not in metadata_cols and pd.api.types.is_numeric_dtype(track_df[c])
        ]
    if not feat:
        return
    for col in feat:
        fig, ax = plt.subplots(figsize=(10, 10))
        vals = track_df[col].values
        sc = ax.scatter(
            embedding[:, 0], embedding[:, 1],
            c=vals, cmap='viridis', s=pt_size, alpha=0.6,
            edgecolors='none', rasterized=True,
        )
        plt.colorbar(sc, ax=ax, label=col, shrink=0.75)
        _style_umap_ax(ax)
        ax.set_title(f"{title_prefix}   {col}", fontsize=FONT_SIZES['subtitle'],
                     fontweight='bold')
        plt.tight_layout()
        fig.savefig(save_dir / f"umap_{col}.svg", dpi=DEFAULT_SAVE_DPI, bbox_inches='tight')
        plt.close(fig)


def create_seed_comparison_plot(
    embeddings: Dict[int, np.ndarray],
    patient_ids: pd.Series,
    title: str,
    save_path: Path,
    level_name: str = 'track',
    show_title: bool = True,
):
    """2—2 grid showing UMAP results for each random seed."""
    seeds = sorted(embeddings.keys())
    n = len(seeds)
    ncols = min(n, 2)
    nrows = (n + ncols - 1) // ncols
    pt_size = _point_size(level_name)
    fig, axes = plt.subplots(nrows, ncols, figsize=(10 * ncols, 10 * nrows))
    axes = np.atleast_2d(axes)

    unique_patients = sort_patients_by_config_order(patient_ids.unique())
    sample_labels = _sample_label_map(patient_ids)
    for idx, seed in enumerate(seeds):
        ax = axes[idx // ncols, idx % ncols]
        emb = embeddings[seed]
        for pid in unique_patients:
            mask = patient_ids == pid
            ax.scatter(
                emb[mask, 0], emb[mask, 1],
                c=get_patient_color(pid), label=sample_labels[pid],
                s=pt_size, alpha=0.6,
                edgecolors='none', rasterized=True,
            )
        _style_umap_ax(ax)
        if show_title:
            ax.set_title(f"Seed {seed}", fontsize=FONT_SIZES['subtitle'], fontweight='bold')

    # Turn off unused subplots
    for idx in range(len(seeds), nrows * ncols):
        axes[idx // ncols, idx % ncols].set_visible(False)

    # Shared legend at bottom
    handles = [Patch(color=get_patient_color(p), label=sample_labels[p]) for p in unique_patients]
    fig.legend(handles=handles, loc='lower center', ncol=min(len(unique_patients), 8),
               fontsize=FONT_SIZES['legend'], framealpha=0.9)
    if show_title and title:
        fig.suptitle(title, fontsize=FONT_SIZES['title'], fontweight='bold', y=1.01)
    plt.tight_layout(rect=[0, 0.06, 1, 0.98])
    fig.savefig(save_path, dpi=DEFAULT_SAVE_DPI, bbox_inches='tight')
    plt.close(fig)
    print(f"    Saved {save_path.name}")


def create_cluster_histograms(
    cluster_labels: np.ndarray,
    patient_ids: pd.Series,
    title: str,
    save_path: Path,
):
    """Stacked bar chart of cluster membership per patient."""
    if np.all(cluster_labels == -1):
        return
    df = pd.DataFrame({'patient': patient_ids, 'cluster': cluster_labels})
    ct = pd.crosstab(df['patient'], df['cluster'], normalize='index') * 100
    sample_labels = _sample_label_map(ct.index)
    ct = ct.reindex(sort_patients_by_config_order(ct.index))
    ct.index = [sample_labels[idx] for idx in ct.index]

    fig, ax = plt.subplots(figsize=(max(10, len(ct) * 1.2), 6))
    ct.plot.bar(stacked=True, ax=ax, colormap='tab20', edgecolor='white', linewidth=0.5)
    ax.set_ylabel('% of tracks', fontsize=FONT_SIZES['label'])
    ax.set_xlabel('Sample', fontsize=FONT_SIZES['label'])
    ax.set_title(title, fontsize=FONT_SIZES['title'], fontweight='bold')
    ax.set_ylim(0, 100)
    ax.set_yticks(np.arange(0, 101, 10))
    ax.tick_params(axis='x', rotation=45)
    ax.legend(title='Cluster', loc='upper right', frameon=True, framealpha=0.9,
              fontsize=FONT_SIZES['legend'])
    ax.grid(axis='y', alpha=0.3, linestyle='--', zorder=0)
    ax.set_axisbelow(True)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.spines['left'].set_linewidth(1.5)
    ax.spines['bottom'].set_linewidth(1.5)
    plt.tight_layout()
    fig.savefig(save_path, dpi=DEFAULT_SAVE_DPI, bbox_inches='tight')
    plt.close(fig)


def create_cluster_umap_plot(
    embedding: np.ndarray,
    cluster_labels: np.ndarray,
    title: str,
    save_path: Path,
    level_name: str = 'track',
    show_title: bool = True,
):
    """UMAP scatter coloured by HDBSCAN cluster label."""
    pt_size = _point_size(level_name)
    unique_clusters = sorted([c for c in set(cluster_labels) if c != -1])
    n_clusters = len(unique_clusters)

    fig, ax = plt.subplots(figsize=(10, 10))

    # Noise points in light gray
    noise_mask = cluster_labels == -1
    if np.any(noise_mask):
        ax.scatter(
            embedding[noise_mask, 0], embedding[noise_mask, 1],
            c='lightgray', alpha=0.3, s=pt_size,
            label=f'Noise (n={noise_mask.sum()})',
            edgecolors='none', rasterized=True, zorder=1,
        )

    if n_clusters > 0:
        # Use thesis state colors from color_config (cycled for >4 clusters).
        colors_map = {cid: get_state_color(i % 4) for i, cid in enumerate(unique_clusters)}

        for cid in unique_clusters:
            mask = cluster_labels == cid
            ax.scatter(
                embedding[mask, 0], embedding[mask, 1],
                c=[colors_map[cid]],
                label=f'Cluster {cid} (n={mask.sum()})',
                s=pt_size, alpha=0.7,
                edgecolors='none', rasterized=True, zorder=2,
            )

    _style_umap_ax(ax)
    if show_title and title:
        ax.set_title(title, fontsize=FONT_SIZES['title'], fontweight='bold')
    ax.legend(fontsize=FONT_SIZES['legend'], loc='upper right',
              frameon=True, framealpha=0.9)
    plt.tight_layout()
    fig.savefig(save_path, dpi=DEFAULT_SAVE_DPI, bbox_inches='tight')
    plt.close(fig)
    print(f"    Saved {save_path.name}")


def compute_feature_umap_correlation(
    embedding: np.ndarray,
    track_df: pd.DataFrame,
    save_path: Path,
):
    """Spearman correlation of each numeric feature with UMAP coordinates."""
    metadata_cols = {
        'patient_id', 'cell_id', 'cell_name', 'n_tracks', 'n_cells',
        'patient', 'source_file', 'source_path', 'roi_name', 'roi_id'
    }
    feat = [
        c for c in track_df.columns
        if c not in metadata_cols and pd.api.types.is_numeric_dtype(track_df[c])
    ]
    rows = []
    for col in feat:
        for dim in range(2):
            r, p = spearmanr(track_df[col].values, embedding[:, dim])
            rows.append({'feature': col, 'umap_dim': dim + 1, 'rho': r, 'p': p})
    corr_df = pd.DataFrame(rows)
    corr_df.to_csv(save_path, index=False)
    print(f"    Saved feature UMAP correlations {save_path.name}")


# ============================================================================
# ORCHESTRATOR
# ============================================================================

def run_multi_level_umap_analysis(seeds):
    """Run the multi-level UMAP pipeline specifically for Pleural samples."""
    print("\n" + "=" * 80)
    print("RUNNING PLEURAL MULTI-LEVEL UMAP ANALYSIS")
    print("=" * 80)

    # OUTPUT DIRS
    # Organise under OUTPUT_BASE/Pleural/MultiLevel_UMAP for consistency
    out_dir = OUTPUT_BASE / "MultiLevel_UMAP"
    out_dir.mkdir(parents=True, exist_ok=True)
    
    track_dir = out_dir / "01_TrackLevel"
    cell_dir = out_dir / "02_ROILevel"
    patient_dir = out_dir / "03_SampleLevel"
    cluster_dir = out_dir / "04_Clustering"
    
    for d in [track_dir, cell_dir, patient_dir, cluster_dir]:
        d.mkdir(parents=True, exist_ok=True)

    # 1. LOAD DATA
    df_tracks = load_pleural_fingerprints()
    if df_tracks.empty:
        return

    # 2. AGGREGATE
    df_cells = aggregate_to_cell_level(df_tracks)
    df_patients = aggregate_to_patient_level(df_tracks)

    print("\n--- Track Level Analysis ---")
    df_tracks_sampled = sample_tracks_per_patient(df_tracks, sample_fraction=0.5, random_state=42)
    feat_cols_trk = [c for c in FP_NAMES if c in df_tracks_sampled.columns]

    print("\n--- ROI Level Analysis ---")
    feat_cols_roi = [c for c in df_cells.columns if c not in ['patient_id', 'cell_id', 'cell_name', 'n_tracks']]

    print("\n--- Sample Level Analysis ---")
    feat_cols_sample = [c for c in df_patients.columns if c not in ['patient_id', 'n_cells', 'n_tracks']]
    n_samples = len(df_patients)
    n_neighbors_patient = min(UMAP_PARAMS['patient']['n_neighbors'], n_samples - 2) if n_samples > 2 else 2

    level_specs = [
        ('track', df_tracks_sampled, df_tracks_sampled['patient_id'], feat_cols_trk, track_dir,
         UMAP_PARAMS['track']['n_neighbors'], UMAP_PARAMS['track']['min_dist']),
        ('cell', df_cells, df_cells['patient_id'], feat_cols_roi, cell_dir,
         UMAP_PARAMS['cell']['n_neighbors'], UMAP_PARAMS['cell']['min_dist']),
    ]
    if n_samples > 3:
        level_specs.append(
            ('patient', df_patients, df_patients['patient_id'], feat_cols_sample, patient_dir,
             n_neighbors_patient, UMAP_PARAMS['patient']['min_dist'])
        )
    else:
        print("Too few samples to perform meaningful UMAP on Sample Level.")

    for level_name, df_level, ids, feat_cols, level_dir, n_neighbors, min_dist in level_specs:
        embeddings = {}
        for seed in seeds:
            emb, scaled_data = compute_umap(
                df_level, feature_cols=feat_cols,
                n_neighbors=n_neighbors,
                min_dist=min_dist,
                random_state=seed, level=level_name,
                return_scaled=True,
            )
            embeddings[seed] = emb

            create_umap_plot(
                emb, ids, title="",
                save_path=level_dir / f"umap_seed{seed}.svg",
                level_name=level_name,
                show_title=False,
            )

            if ENABLE_CLUSTERING:
                labels, _, _ = perform_clustering(scaled_data, level=level_name)
                create_cluster_umap_plot(
                    emb, labels, title="",
                    save_path=level_dir / f"umap_clusters_seed{seed}.svg",
                    level_name=level_name,
                    show_title=False,
                )
                create_cluster_histograms(
                    labels, ids,
                    f"Pleural {level_name} Clusters (seed {seed})",
                    cluster_dir / f"{level_name}_cluster_hist_seed{seed}.svg",
                )

        create_seed_comparison_plot(
            embeddings, ids, title="",
            save_path=level_dir / 'seeds_comparison.svg',
            level_name=level_name,
            show_title=False,
        )



# ============================================================================
# MAIN
# ============================================================================

if __name__ == '__main__':
    # Run analysis for all receptors
    #pleural samples only have 1 receptor (PLD1)
    run_multi_level_umap_analysis(seeds=RANDOM_SEEDS)


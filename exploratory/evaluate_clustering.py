#!/usr/bin/env python3
"""Evaluate clustering using the same HDBSCAN settings from plot_umap_multi_panel.py

This script:
- cleans numeric features similarly to the original script
- scales with StandardScaler
- clusters with HDBSCAN using the same min_cluster_size and min_samples logic
- computes silhouette score (excluding noise), Calinski-Harabasz and Davies-Bouldin

Usage:
    python evaluate_clustering.py --input path/to/features.csv

The input CSV should contain numeric feature columns (or you can pass a comma-separated
list with --features to restrict).
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import List

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    silhouette_score,
    calinski_harabasz_score,
    davies_bouldin_score,
)
import hdbscan

# Make project utils importable from the workspace root.
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from thesis.utils.config import leukemia_split_results
from thesis.utils.data_loader import load_track_fingerprints
from thesis.utils.constants import FP_NAMES, RECEPTORS, DEFAULT_RECEPTOR

# --- Hyperparameters / configuration (edit here) --------------------------------
# Data path is taken from thesis config via `leukemia_split_results()`.
USE_GPU = True
RECEPTOR = DEFAULT_RECEPTOR  # set to one of RECEPTORS or None to use the whole folder
EXCLUDE_NOISE = True
# Sampling to match `plot_umap_multi_panel.py` per-patient sampling
LEUKEMIA_SAMPLE_FRACTION = 0.15
SAMPLE_RANDOM_SEED = 42
# -------------------------------------------------------------------------------

# Optional GPU support (cuml / cupy)
HAS_cuML = False
HAS_cuDF = False
HAS_cuStandardScaler = False
HAS_cuHDBSCAN = False
HAS_cuPy = False
cuStandardScaler = None
cuHDBSCAN = None
cp = None

try:
    import cupy as cp  # type: ignore
    HAS_cuPy = True
except Exception:
    cp = None

try:
    import cudf  # type: ignore
    HAS_cuDF = True
except Exception:
    pass

try:
    import cuml  # type: ignore
    HAS_cuML = True
except Exception:
    pass

try:
    from cuml.preprocessing import StandardScaler as cuStandardScaler  # type: ignore
    HAS_cuStandardScaler = True
except Exception:
    cuStandardScaler = None

try:
    from cuml.cluster import HDBSCAN as cuHDBSCAN  # type: ignore
    HAS_cuHDBSCAN = True
except Exception:
    cuHDBSCAN = None


def _to_gpu_float32_array(array: np.ndarray):
    if not HAS_cuPy:
        raise RuntimeError("cupy is required for the GPU path")
    return cp.asarray(np.asarray(array, dtype=np.float32, order="C"))


def _gpu_array_to_numpy(array) -> np.ndarray:
    if HAS_cuPy and isinstance(array, cp.ndarray):
        return cp.asnumpy(array)
    if hasattr(array, "get"):
        return array.get()
    return np.asarray(array)

# Match constants from plot_umap_multi_panel.py
HDBSCAN_MIN_CLUSTER_PCT = 0.05
HDBSCAN_MIN_SAMPLES = 1
MIN_CLUSTER_SIZE_FLOOR = 50


def _valid_feature_columns(df: pd.DataFrame, candidate_columns: List[str]) -> List[str]:
    valid_features = []
    for col in candidate_columns:
        if col not in df.columns:
            continue
        series = df[col]
        if pd.api.types.is_numeric_dtype(series) and series.notna().sum() / max(len(series), 1) >= 0.7:
            valid_features.append(col)
    return valid_features


def sample_tracks_per_patient(
    df_tracks: pd.DataFrame,
    sample_fraction: float,
    random_state: int = SAMPLE_RANDOM_SEED,
) -> pd.DataFrame:
    """Sample the same fraction of tracks from each patient (preserve per-patient representation).

    Mirrors the behavior from `plot_umap_multi_panel.py` used for figure generation.
    """
    if df_tracks.empty or sample_fraction >= 1.0:
        return df_tracks

    if "patient_id" not in df_tracks.columns:
        return df_tracks

    sampled_tracks = []
    for _, patient_tracks in df_tracks.groupby("patient_id", sort=False):
        # Use frac sampling to keep per-patient fraction; pandas will handle small groups
        try:
            sampled = patient_tracks.sample(frac=sample_fraction, random_state=random_state)
        except ValueError:
            # if sampling fraction results in zero rows, fall back to at least one sample
            n = len(patient_tracks)
            k = max(1, int(np.floor(n * sample_fraction)))
            sampled = patient_tracks.sample(n=k, random_state=random_state) if k < n else patient_tracks
        sampled_tracks.append(sampled)

    sampled_df = pd.concat(sampled_tracks, ignore_index=True)
    return sampled_df


def _clean_and_scale(df: pd.DataFrame, feature_cols: List[str], use_gpu: bool = False):
    if not feature_cols:
        raise ValueError("No numeric feature columns available")

    valid_features = _valid_feature_columns(df, feature_cols)
    if not valid_features:
        raise ValueError("No valid features passed the 70% non-NaN threshold")

    X = df[valid_features].copy().replace([np.inf, -np.inf], np.nan)
    for col in X.columns:
        if X[col].isna().any():
            X[col] = X[col].fillna(X[col].median())

    X_clean = X.select_dtypes(include=[np.number])
    initial_rows = len(X_clean)
    row_finite_mask = np.isfinite(X_clean).all(axis=1)
    row_keep_index = X_clean.index[row_finite_mask]
    X_clean = X_clean.loc[row_finite_mask, :].reset_index(drop=True)
    clean_df = df.loc[row_keep_index].copy().reset_index(drop=True)

    finite_mask = np.isfinite(X_clean).all(axis=0)
    X_clean = X_clean.loc[:, finite_mask]

    constant_mask = X_clean.nunique(dropna=False) > 1
    X_clean = X_clean.loc[:, constant_mask]

    if X_clean.shape[1] == 0:
        raise ValueError("No variable feature columns remain after cleaning")

    X_np = X_clean.to_numpy(dtype=float, copy=True)

    # Optionally use GPU StandardScaler when requested and available
    if use_gpu and HAS_cuStandardScaler and HAS_cuPy:
        try:
            X_gpu = _to_gpu_float32_array(X_np)
            scaler = cuStandardScaler()
            X_scaled_gpu = scaler.fit_transform(X_gpu)
            X_scaled = _gpu_array_to_numpy(X_scaled_gpu)
        except Exception as exc:
            print(f"GPU StandardScaler failed ({type(exc).__name__}); falling back to CPU", file=sys.stderr)
            scaler = StandardScaler()
            X_scaled = scaler.fit_transform(X_np)
    else:
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X_np)

    # remove constant columns after scaling
    variances = np.var(X_scaled, axis=0)
    non_const_mask = variances > 1e-10
    X_filtered = X_scaled[:, non_const_mask]
    filtered_cols = [c for i, c in enumerate(list(X_clean.columns)) if non_const_mask[i]]

    return clean_df.reset_index(drop=True), X_filtered, filtered_cols


def perform_hdbscan(X: np.ndarray, min_cluster_pct: float = HDBSCAN_MIN_CLUSTER_PCT, min_samples: int = HDBSCAN_MIN_SAMPLES) -> np.ndarray:
    n_samples = len(X)
    min_cluster_size = max(MIN_CLUSTER_SIZE_FLOOR, int(n_samples * min_cluster_pct))

    # Try GPU HDBSCAN when available and X is not empty
    if HAS_cuHDBSCAN and HAS_cuPy:
        try:
            X_gpu = _to_gpu_float32_array(X)
            clusterer = cuHDBSCAN(
                min_cluster_size=min_cluster_size,
                min_samples=min_samples,
                output_type="cupy",
            )
            labels_gpu = clusterer.fit_predict(X_gpu)
            return _gpu_array_to_numpy(labels_gpu).astype(int)
        except Exception as exc:
            print(f"GPU HDBSCAN failed ({type(exc).__name__}); falling back to CPU", file=sys.stderr)

    clusterer = hdbscan.HDBSCAN(
        min_cluster_size=min_cluster_size,
        min_samples=min_samples,
        cluster_selection_epsilon=0.0,
        core_dist_n_jobs=-1,
    )
    labels = clusterer.fit_predict(X)
    return labels


def evaluate_labels(X: np.ndarray, labels: np.ndarray, exclude_noise: bool = True) -> dict:
    out = {}
    labels = np.asarray(labels)
    n_total = len(labels)
    n_noise = int((labels == -1).sum())
    out["n_total"] = n_total
    out["n_noise"] = n_noise
    out["noise_frac"] = n_noise / max(n_total, 1)

    mask = slice(None)
    if exclude_noise:
        mask = labels != -1

    labels_non_noise = labels[mask]
    X_non_noise = X[mask]

    unique_labels = set(labels_non_noise)
    n_clusters = len([l for l in unique_labels if l != -1])
    out["n_clusters"] = n_clusters

    if n_clusters >= 2 and len(X_non_noise) >= 2:
        try:
            out["silhouette"] = float(silhouette_score(X_non_noise, labels_non_noise))
        except Exception as exc:
            out["silhouette"] = None
            out["silhouette_error"] = str(exc)
        try:
            out["calinski_harabasz"] = float(calinski_harabasz_score(X_non_noise, labels_non_noise))
        except Exception:
            out["calinski_harabasz"] = None
        try:
            out["davies_bouldin"] = float(davies_bouldin_score(X_non_noise, labels_non_noise))
        except Exception:
            out["davies_bouldin"] = None
    else:
        out["silhouette"] = None
        out["calinski_harabasz"] = None
        out["davies_bouldin"] = None

    # per-cluster sizes (include noise as -1)
    import collections

    counts = collections.Counter(map(int, labels.tolist()))
    out["cluster_sizes"] = dict(counts)

    return out


def main():
    data_root = leukemia_split_results()
    if RECEPTOR:
        data_folder = data_root / RECEPTOR
    else:
        data_folder = data_root

    print(f"Data folder: {data_folder} (exists={data_folder.exists()})")

    # Load track-level fingerprints using project loader
    df = load_track_fingerprints(data_folder, drop_constant_feature_columns=False, verbose=True)
    if df.empty:
        print(f"No track fingerprint files found under {data_folder}")
        return 2

    # Sample per-patient like the multi-panel UMAP workflow to keep per-patient
    # representation balanced while reducing overall size for faster runs.
    try:
        df = sample_tracks_per_patient(df, LEUKEMIA_SAMPLE_FRACTION, random_state=SAMPLE_RANDOM_SEED)
        print(f"After per-patient sampling: {len(df)} tracks (fraction={LEUKEMIA_SAMPLE_FRACTION})")
    except Exception as exc:
        print(f"Per-patient sampling failed ({type(exc).__name__}); proceeding without sampling", file=sys.stderr)

    feat_cols = [c for c in FP_NAMES if c in df.columns]
    if not feat_cols:
        print("No fingerprint feature columns found in the loaded data")
        return 2

    use_gpu = bool(USE_GPU)
    print(f"GPU requested: {use_gpu}; cupy={HAS_cuPy}, cuML={HAS_cuML}, cuHDBSCAN={HAS_cuHDBSCAN}")

    clean_df, X_scaled, used_cols = _clean_and_scale(df, feat_cols, use_gpu=use_gpu)
    print(f"Using {len(used_cols)} features after cleaning: {used_cols[:10]}{'...' if len(used_cols)>10 else ''}")

    labels = perform_hdbscan(X_scaled)
    results = evaluate_labels(X_scaled, labels, exclude_noise=EXCLUDE_NOISE)

    print("Clustering evaluation:")
    for k, v in results.items():
        print(f"  {k}: {v}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())

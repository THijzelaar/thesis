#!/usr/bin/env python3
"""
Exploratory UMAP overviews for thesis figures.

Panels A-E show seed-42 clustered UMAPs for the leukemia receptors and the
pleural PLD1 sample. Panel F shows the FLT UMAP coloured by perc_CD using the
unscaled values. The leukemia inputs are downsampled to 15% of tracks per
patient before UMAP and clustering to keep the figure fast to regenerate.

The script caches the intermediate UMAP coordinates, cluster labels, and
perc_CD values so the final figure can be regenerated quickly without repeating
feature loading, scaling, UMAP, or clustering.

Usage::

    python plot_umap_multi_panel.py
"""

from __future__ import annotations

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
from matplotlib.colors import Normalize
from mpl_toolkits.axes_grid1.inset_locator import inset_axes
import hdbscan
try:
    import cupy as cp  # type: ignore
    HAS_cuPy = True
except Exception:
    cp = None
    HAS_cuPy = False
from sklearn.preprocessing import StandardScaler
import umap

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from utils import (
    FP_NAMES,
    RECEPTORS,
    RECEPTOR_DISPLAY_NAMES,
    UNTREATED_PATIENTS,
    TREATED_PATIENTS,
    HEALTHY_SAMPLES,
    get_patient_color,
    get_state_color,
    sort_patients_by_config_order,
    load_track_fingerprints,
    results_base,
    setup_plot_style,
    DEFAULT_SAVE_DPI,
    FONT_SIZES,
    savefig_consistent,
    rasterize_figure_collections,
    enable_svg_auto_rasterization,
    output_umap,
)
from utils.config import leukemia_split_results, results_base_pleural

warnings.filterwarnings("ignore")

# ---------------------------------------------------------------------------
# Optional GPU support
# ---------------------------------------------------------------------------
USE_GPU = False
GPU_AVAILABLE = False
HAS_cuML = False
HAS_cuDF = False
HAS_cuUMAP = False
HAS_cuHDBSCAN = False
HAS_cuStandardScaler = False
cuStandardScaler = None
cuUMAP = None
cuHDBSCAN = None
cudf = None

try:
    import cuml  # type: ignore
    HAS_cuML = True
except Exception:
    pass

try:
    import cudf  # type: ignore
    HAS_cuDF = True
except Exception:
    pass

try:
    from cuml.preprocessing import StandardScaler as cuStandardScaler  # type: ignore
    HAS_cuStandardScaler = True
except Exception:
    pass

try:
    from cuml.manifold import UMAP as cuUMAP  # type: ignore
    HAS_cuUMAP = True
except Exception:
    pass

try:
    from cuml.cluster import HDBSCAN as cuHDBSCAN  # type: ignore
    HAS_cuHDBSCAN = True
except Exception:
    pass

if HAS_cuML and HAS_cuDF:
    try:
        import torch

        if torch.cuda.is_available():
            USE_GPU = True
            GPU_AVAILABLE = True
    except Exception:
        pass

print(
    "[umap_multi_panel] Startup environment: "
    f"platform={sys.platform}, "
    f"wsl={bool(os.environ.get('WSL_DISTRO_NAME'))}, "
    f"USE_GPU={USE_GPU}, GPU_AVAILABLE={GPU_AVAILABLE}, "
    f"cuML={HAS_cuML}, cuDF={HAS_cuDF}, cuUMAP={HAS_cuUMAP}, "
    f"cuHDBSCAN={HAS_cuHDBSCAN}, cuStandardScaler={HAS_cuStandardScaler}",
    flush=True,
)

PANEL_SEED = 42
PLEURAL_DISPLAY_NAME = "PLD1"
OUTPUT_BASE = output_umap() / "Exploratory" / "MultiPanel_UMAP"
CACHE_DIR = OUTPUT_BASE / "cache"
OUTPUT_FILE = OUTPUT_BASE / "umap_multi_panel_seed42.svg"

UMAP_PARAMS = {
    "n_neighbors": 15,
    "min_dist": 0.1,
    "metric": "euclidean",
}

HDBSCAN_MIN_CLUSTER_PCT = 0.05
HDBSCAN_MIN_SAMPLES = 1
LEUKEMIA_SAMPLE_FRACTION = 0.15

FLT_METRIC_PANELS = [
    ("perc_ND", "Perc ND"),
    ("perc_DM", "Perc DM"),
    ("perc_CD", "Perc CD"),
    ("perc_SD", "Perc SD"),
]

LEUKEMIA_INCLUDE_PATIENTS = list(UNTREATED_PATIENTS) + list(TREATED_PATIENTS) + list(HEALTHY_SAMPLES)
UNTREATED_ONLY = list(UNTREATED_PATIENTS)


def log(message: str) -> None:
    print(f"[umap_multi_panel] {message}", flush=True)


def prepare_dataframe_for_gpu(df: pd.DataFrame) -> pd.DataFrame:
    """Prepare a pandas DataFrame for cuDF conversion."""
    df = df.copy()
    for col in df.columns:
        if df[col].dtype == object:
            try:
                df[col] = pd.to_numeric(df[col], errors="coerce")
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
            df[col] = df[col].astype("datetime64[ns]")

    return df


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


def _should_use_gpu_scaling() -> bool:
    """Keep the scaler on CPU in WSL, where cuML scaling has been unstable."""
    if os.environ.get("WSL_DISTRO_NAME"):
        return False
    return USE_GPU and GPU_AVAILABLE and HAS_cuStandardScaler and HAS_cuPy


def _should_use_gpu_umap() -> bool:
    """Keep UMAP on CPU in WSL, where cuML UMAP has been unstable."""
    if os.environ.get("WSL_DISTRO_NAME"):
        return False
    return USE_GPU and GPU_AVAILABLE and HAS_cuUMAP and HAS_cuPy


def _should_use_gpu_hdbscan() -> bool:
    """Prefer GPU clustering whenever cuML HDBSCAN is available."""
    return HAS_cuHDBSCAN and HAS_cuDF and HAS_cuPy


def filter_constant_features(X_scaled: np.ndarray, feat_cols: List[str]) -> Tuple[np.ndarray, List[str]]:
    """Remove features with zero variance after scaling."""
    variances = np.var(X_scaled, axis=0)
    non_const_mask = variances > 1e-10

    n_const = int((~non_const_mask).sum())
    if n_const > 0:
        const_names = [feat_cols[i] for i, keep in enumerate(non_const_mask) if not keep]
        log(f"Removing {n_const} constant-variance features")
        if const_names:
            log(f"  Examples removed: {const_names[:5]}{'...' if len(const_names) > 5 else ''}")

    X_filtered = X_scaled[:, non_const_mask]
    filtered_cols = [feat_cols[i] for i, keep in enumerate(non_const_mask) if keep]
    return X_filtered, filtered_cols


def sample_tracks_per_patient(
    df_tracks: pd.DataFrame,
    sample_fraction: float,
    random_state: int = PANEL_SEED,
) -> pd.DataFrame:
    """Sample the same fraction of tracks from each patient."""
    if df_tracks.empty or sample_fraction >= 1.0:
        return df_tracks

    if "patient_id" not in df_tracks.columns:
        raise ValueError("patient_id column is required for per-patient sampling")

    sampled_tracks = []
    for _, patient_tracks in df_tracks.groupby("patient_id", sort=False):
        n_available = len(patient_tracks)
        n_samples = max(1, int(n_available * sample_fraction))
        if n_samples >= n_available:
            sampled_tracks.append(patient_tracks)
        else:
            sampled_tracks.append(patient_tracks.sample(n=n_samples, random_state=random_state))

    sampled_df = pd.concat(sampled_tracks, ignore_index=True)
    log(
        f"Sampled {len(sampled_df)} of {len(df_tracks)} leukemia tracks "
        f"({len(sampled_df) / max(len(df_tracks), 1) * 100:.1f}%)"
    )
    return sampled_df


def load_leukemia_tracks(
    receptor: str,
    include_patients: Optional[List[str]] = None,
    exclude_patients: Optional[List[str]] = None,
) -> pd.DataFrame:
    base = leukemia_split_results()
    df = load_track_fingerprints(
        base / receptor,
        include_patients=include_patients or LEUKEMIA_INCLUDE_PATIENTS,
        exclude_patients=exclude_patients,
        drop_constant_feature_columns=False,
        verbose=False,
    )
    if df.empty:
        return df
    df = df.copy().reset_index(drop=True)
    if "perc_CD" not in df.columns and "perc_cd" in df.columns:
        df = df.rename(columns={"perc_cd": "perc_CD"})
    df = sample_tracks_per_patient(df, LEUKEMIA_SAMPLE_FRACTION, random_state=PANEL_SEED)
    return df


def load_pleural_tracks(sample_name: str = PLEURAL_DISPLAY_NAME) -> pd.DataFrame:
    base = results_base_pleural()
    if not base.exists():
        return pd.DataFrame()

    csv_files = sorted(base.glob("**/*all_tracks_features.csv"))
    if not csv_files:
        return pd.DataFrame()

    preferred = [f for f in csv_files if sample_name.upper() in str(f).upper()]
    if preferred:
        csv_files = preferred

    records = []
    for file_path in csv_files:
        try:
            df = pd.read_csv(file_path)
        except Exception as exc:
            log(f"Skipping {file_path.name}: {exc}")
            continue

        feature_cols = [c for c in FP_NAMES if c in df.columns]
        if not feature_cols:
            continue

        sub = df[feature_cols].copy().apply(pd.to_numeric, errors="coerce")
        relative = file_path.relative_to(base)
        inferred_sample = relative.parts[0] if len(relative.parts) > 1 else file_path.stem

        sub["patient_id"] = inferred_sample
        sub["cell_name"] = file_path.name
        sub["cell_id"] = f"{inferred_sample}_{file_path.name}"
        sub["roi_id"] = file_path.stem
        records.append(sub)

    if not records:
        return pd.DataFrame()

    df_tracks = pd.concat(records, ignore_index=True)
    return df_tracks.reset_index(drop=True)


def _valid_feature_columns(df: pd.DataFrame, candidate_columns: List[str]) -> List[str]:
    valid_features = []
    for col in candidate_columns:
        if col not in df.columns:
            continue
        series = df[col]
        if pd.api.types.is_numeric_dtype(series) and series.notna().sum() / max(len(series), 1) >= 0.7:
            valid_features.append(col)
    return valid_features


def _clean_and_scale_features(
    df: pd.DataFrame,
    feature_cols: List[str],
    level: str = "track",
) -> Tuple[pd.DataFrame, np.ndarray, List[str]]:
    """Clean, scale, and remove constant features from a track-level table."""
    if not feature_cols:
        raise ValueError("No numeric feature columns available")

    valid_features = _valid_feature_columns(df, feature_cols)
    if not valid_features:
        raise ValueError("No valid features passed the 70% non-NaN threshold")

    log(f"Using {len(valid_features)} valid features")
    X = df[valid_features].copy()
    X = X.replace([np.inf, -np.inf], np.nan)

    for col in X.columns:
        if X[col].isna().any():
            X[col] = X[col].fillna(X[col].median())

    X_clean = X.select_dtypes(include=[np.number])

    initial_rows = len(X_clean)
    row_finite_mask = np.isfinite(X_clean).all(axis=1)
    row_keep_index = X_clean.index[row_finite_mask]
    X_clean = X_clean.loc[row_finite_mask, :].reset_index(drop=True)
    clean_df = df.loc[row_keep_index].copy().reset_index(drop=True)

    removed_rows = initial_rows - len(X_clean)
    if removed_rows > 0:
        log(f"Removed {removed_rows} rows with non-finite values after NaN filling")

    finite_mask = np.isfinite(X_clean).all(axis=0)
    removed_cols = list(X_clean.columns[~finite_mask])
    if removed_cols:
        log(f"Removing {len(removed_cols)} columns with non-finite values")
    X_clean = X_clean.loc[:, finite_mask]

    constant_mask = X_clean.nunique(dropna=False) > 1
    constant_cols = list(X_clean.columns[~constant_mask])
    if constant_cols:
        log(f"Removing {len(constant_cols)} constant-valued features")
        if constant_cols:
            log(f"  Examples removed: {constant_cols[:5]}{'...' if len(constant_cols) > 5 else ''}")
    X_clean = X_clean.loc[:, constant_mask]

    if X_clean.shape[1] == 0:
        raise ValueError("No variable feature columns remain after cleaning")

    X_np = X_clean.to_numpy(dtype=float, copy=True)

    use_gpu_for_scaling = _should_use_gpu_scaling()
    if use_gpu_for_scaling:
        log("Using GPU-accelerated StandardScaler")
        try:
            X_gpu = _to_gpu_float32_array(X_np)
            scaler = cuStandardScaler()
            X_scaled_gpu = scaler.fit_transform(X_gpu)
            X_scaled = _gpu_array_to_numpy(X_scaled_gpu)
        except Exception as exc:
            log(f"GPU StandardScaler failed ({type(exc).__name__}); falling back to CPU")
            scaler = StandardScaler()
            X_scaled = scaler.fit_transform(X_np)
    else:
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X_np)

    if not isinstance(X_scaled, np.ndarray):
        X_scaled = np.asarray(X_scaled)

    filtered_cols = list(X_clean.columns)
    X_scaled, filtered_cols = filter_constant_features(X_scaled, filtered_cols)

    return clean_df.reset_index(drop=True), X_scaled, filtered_cols


def compute_umap_embedding(
    X_scaled: np.ndarray,
    random_state: int = PANEL_SEED,
    n_neighbors: Optional[int] = None,
    min_dist: Optional[float] = None,
) -> np.ndarray:
    use_gpu_for_umap = _should_use_gpu_umap()
    # Allow callers to override the global UMAP_PARAMS for specific levels
    n_n = n_neighbors if n_neighbors is not None else UMAP_PARAMS["n_neighbors"]
    m_d = min_dist if min_dist is not None else UMAP_PARAMS["min_dist"]
    if use_gpu_for_umap:
        log("Using GPU-accelerated UMAP")
        try:
            X_gpu = _to_gpu_float32_array(X_scaled)
            reducer = cuUMAP(
                n_neighbors=n_n,
                min_dist=m_d,
                n_components=2,
                random_state=random_state,
                metric=UMAP_PARAMS["metric"],
                verbose=False,
            )
            X_umap_gpu = reducer.fit_transform(X_gpu)
            return _gpu_array_to_numpy(X_umap_gpu)
        except Exception as exc:
            log(f"GPU UMAP failed ({type(exc).__name__}); falling back to CPU")

    reducer = umap.UMAP(
        n_neighbors=n_n,
        min_dist=m_d,
        n_components=2,
        random_state=random_state,
        metric=UMAP_PARAMS["metric"],
        low_memory=False,
        n_jobs=-1,
        verbose=False,
    )
    return reducer.fit_transform(X_scaled)


def perform_clustering(X_original: np.ndarray, level: str = "track") -> np.ndarray:
    n_samples = len(X_original)
    min_cluster_size = max(50, int(n_samples * HDBSCAN_MIN_CLUSTER_PCT))
    min_samples = HDBSCAN_MIN_SAMPLES

    log(
        f"Clustering {n_samples} samples with min_cluster_size={min_cluster_size}, "
        f"min_samples={min_samples}"
    )

    if _should_use_gpu_hdbscan():
        log("Using GPU-accelerated HDBSCAN")
        try:
            X_gpu = _to_gpu_float32_array(X_original)
            clusterer = cuHDBSCAN(
                min_cluster_size=min_cluster_size,
                min_samples=min_samples,
                output_type="cupy",
            )
            return _gpu_array_to_numpy(clusterer.fit_predict(X_gpu))
        except Exception as exc:
            log(f"GPU HDBSCAN failed ({type(exc).__name__}); falling back to CPU")

    clusterer = hdbscan.HDBSCAN(
        min_cluster_size=min_cluster_size,
        min_samples=min_samples,
        cluster_selection_epsilon=0.0,
        core_dist_n_jobs=-1,
    )
    return clusterer.fit_predict(X_original)
    


def _cache_path(name: str) -> Path:
    return CACHE_DIR / f"{name}.csv"


def _read_valid_cache(
    name: str,
    include_perc_cd: bool = False,
    extra_columns: Optional[List[str]] = None,
) -> Optional[pd.DataFrame]:
    cache_path = _cache_path(name)
    if not cache_path.exists():
        return None

    required_cols = {"umap_1", "umap_2", "cluster_label"}
    if include_perc_cd:
        required_cols.add("perc_cd")
    if extra_columns:
        required_cols.update(extra_columns)

    try:
        cached = pd.read_csv(cache_path)
    except Exception as exc:
        log(f"Cache read failed for {cache_path.name} ({exc}); rebuilding")
        return None

    if required_cols.issubset(cached.columns) and not cached.empty:
        log(f"Cache hit: {cache_path.name}")
        return cached

    log(f"Cache missing required columns; rebuilding {cache_path.name}")
    return None


def build_or_load_cache(
    name: str,
    df: pd.DataFrame,
    display_name: str,
    include_perc_cd: bool = False,
    extra_columns: Optional[List[str]] = None,
) -> pd.DataFrame:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache_path = _cache_path(name)

    log(f"Preparing cache for {name}")

    cached = _read_valid_cache(
        name,
        include_perc_cd=include_perc_cd,
        extra_columns=extra_columns,
    )
    if cached is not None:
        return cached

    if df.empty:
        raise ValueError(f"No data available to build cache for {name}")

    log(f"Cache miss: loading and cleaning {name}")
    feature_cols = [col for col in FP_NAMES if col in df.columns]
    clean_df, X_scaled, filtered_cols = _clean_and_scale_features(df, feature_cols)
    if clean_df.empty or len(X_scaled) == 0:
        raise ValueError(f"No usable rows after cleaning for {name}")

    log(f"Computing UMAP for {name} with {len(filtered_cols)} features")
    umap_coords = compute_umap_embedding(X_scaled, random_state=PANEL_SEED)
    log(f"UMAP complete for {name}; clustering seed {PANEL_SEED}")
    cluster_labels = perform_clustering(X_scaled, level="track")
    log(f"Clustering complete for {name}; writing cache")

    cache = pd.DataFrame({
        "display_name": display_name,
        "patient_id": clean_df["patient_id"] if "patient_id" in clean_df.columns else display_name,
        "roi_id": clean_df["roi_id"] if "roi_id" in clean_df.columns else np.arange(len(clean_df)),
        "umap_1": umap_coords[:, 0],
        "umap_2": umap_coords[:, 1],
        "cluster_label": cluster_labels,
        "feature_count": len(filtered_cols),
        "source_row": np.arange(len(clean_df)),
    })

    if include_perc_cd:
        if "perc_CD" not in clean_df.columns:
            raise ValueError(f"perc_CD column is required for {name}")
        cache["perc_cd"] = pd.to_numeric(clean_df["perc_CD"], errors="coerce")

    if extra_columns:
        for column_name in extra_columns:
            if column_name in cache.columns:
                continue
            if column_name in clean_df.columns:
                cache[column_name] = pd.to_numeric(clean_df[column_name], errors="coerce")

    cache.to_csv(cache_path, index=False)
    log(f"Wrote cache: {cache_path}")

    return cache


def build_or_load_cache_from_source(
    name: str,
    loader_fn,
    display_name: str,
    include_perc_cd: bool = False,
    extra_columns: Optional[List[str]] = None,
) -> pd.DataFrame:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)

    cached = _read_valid_cache(
        name,
        include_perc_cd=include_perc_cd,
        extra_columns=extra_columns,
    )
    if cached is not None:
        return cached

    df = loader_fn()
    if df.empty:
        raise ValueError(f"No data available to build cache for {name}")

    return build_or_load_cache(
        name,
        df,
        display_name,
        include_perc_cd=include_perc_cd,
        extra_columns=extra_columns,
    )


def _style_axes(ax: plt.Axes) -> None:
    ax.set_xlabel("UMAP 1", fontsize=FONT_SIZES["label"], fontweight="bold")
    ax.set_ylabel("UMAP 2", fontsize=FONT_SIZES["label"], fontweight="bold")
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_aspect("equal", adjustable="box")
    try:
        ax.set_box_aspect(1)
    except Exception:
        pass
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_linewidth(1.2)
    ax.spines["bottom"].set_linewidth(1.2)


def _style_axes(ax: plt.Axes) -> None:
    ax.set_xlabel("UMAP 1", fontsize=FONT_SIZES["label"], fontweight="bold")
    ax.set_ylabel("UMAP 2", fontsize=FONT_SIZES["label"], fontweight="bold")
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_aspect("equal", adjustable="box")
    try:
        ax.set_box_aspect(1)
    except Exception:
        pass
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_linewidth(1.2)
    ax.spines["bottom"].set_linewidth(1.2)


def _cluster_colors(cluster_labels: np.ndarray) -> Dict[int, str]:
    unique_clusters = sorted([int(c) for c in set(cluster_labels) if c != -1])
    return {cid: get_state_color(i % 4) for i, cid in enumerate(unique_clusters)}


def _plot_cluster_panel(
    ax: plt.Axes,
    cache: pd.DataFrame,
    title: str,
    panel_letter: str,
    sample_label: Optional[str] = None,
) -> None:
    x = cache["umap_1"].to_numpy()
    y = cache["umap_2"].to_numpy()
    labels = cache["cluster_label"].to_numpy()

    noise_mask = labels == -1
    if np.any(noise_mask):
        ax.scatter(
            x[noise_mask],
            y[noise_mask],
            c="lightgray",
            alpha=0.78,
            s=15,
            edgecolors="none",
            rasterized=True,
            label=f"Noise (n={int(noise_mask.sum())})",
        )

    cluster_color_map = _cluster_colors(labels)
    for cid, color in cluster_color_map.items():
        mask = labels == cid
        ax.scatter(
            x[mask],
            y[mask],
            c=[color],
            alpha=0.78,
            s=15,
            edgecolors="none",
            rasterized=True,
            label=f"Cluster {cid} (n={int(mask.sum())})",
        )

    _style_axes(ax)
    ax.set_title(title, fontsize=FONT_SIZES["subtitle"], fontweight="bold")
    ax.legend(
        fontsize=max(FONT_SIZES["legend"] - 1, 1),
        loc="upper right",
        frameon=True,
        framealpha=0.90,
        borderaxespad=0.3,
        labelspacing=0.3,
        markerscale=1.8,
    )
    ax.text(
        0.01,
        0.99,
        panel_letter,
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=FONT_SIZES["title"],
        fontweight="bold",
    )
    if sample_label:
        ax.text(
            0.02,
            0.03,
            sample_label,
            transform=ax.transAxes,
            ha="left",
            va="bottom",
            fontsize=FONT_SIZES["label"],
            fontweight="bold",
        )


def _plot_metric_panel(
    ax: plt.Axes,
    cache: pd.DataFrame,
    title: str,
    panel_letter: str,
    metric_column: str,
    colorbar_label: str,
) -> None:
    x = cache["umap_1"].to_numpy()
    y = cache["umap_2"].to_numpy()
    values = cache[metric_column].to_numpy()

    sc = ax.scatter(
        x,
        y,
        c=values,
        cmap="viridis",
        norm=Normalize(vmin=np.nanmin(values), vmax=np.nanmax(values)),
        s=15,
        alpha=0.78,
        edgecolors="none",
        rasterized=True,
    )
    _style_axes(ax)
    ax.set_title(title, fontsize=FONT_SIZES["subtitle"], fontweight="bold")
    ax.text(
        0.01,
        0.99,
        panel_letter,
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=FONT_SIZES["title"],
        fontweight="bold",
    )
    cax = inset_axes(ax, width="4%", height="45%", loc="lower right", borderpad=1.0)
    cbar = plt.colorbar(sc, cax=cax)
    cbar.set_label(colorbar_label, fontsize=FONT_SIZES["label"])
    cbar.ax.tick_params(labelsize=FONT_SIZES["tick"])


def _plot_perc_cd_panel(
    ax: plt.Axes,
    cache: pd.DataFrame,
    title: str,
    panel_letter: str,
) -> None:
    _plot_metric_panel(
        ax,
        cache,
        title,
        panel_letter,
        metric_column="perc_cd",
        colorbar_label="perc_CD",
    )


def plot_single_metric_figure(
    cache: pd.DataFrame,
    receptor_title: str,
    metric_column: str,
    metric_label: str,
    output_path: Path,
) -> None:
    fig, ax = plt.subplots(1, 1, figsize=(7.0, 6.0))
    _plot_metric_panel(
        ax,
        cache,
        title=f"{receptor_title} {metric_label}",
        panel_letter="A",
        metric_column=metric_column,
        colorbar_label=metric_label,
    )
    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    savefig_consistent(fig, output_path, dpi=DEFAULT_SAVE_DPI, tight=False, also_png=False)
    plt.close(fig)
    log(f"Wrote {output_path}")


def _save_figure(fig: plt.Figure, out: Path, name: str) -> None:
    out.mkdir(parents=True, exist_ok=True)
    svg_path = out / f"{name}.svg"

    if enable_svg_auto_rasterization:
        enable_svg_auto_rasterization(min_points=2000)
    if rasterize_figure_collections:
        rasterize_figure_collections(fig, min_points=2000)

    if savefig_consistent:
        savefig_consistent(fig, svg_path, dpi=DEFAULT_SAVE_DPI, tight=False, also_png=False)
    else:
        fig.savefig(svg_path, format="svg", dpi=DEFAULT_SAVE_DPI)

    log(f"Wrote {svg_path}")


def build_panel_caches() -> Dict[str, pd.DataFrame]:
    caches: Dict[str, pd.DataFrame] = {}

    log("Loading leukemia receptor inputs")
    leukemia_receptors = ["FLT", "Tala", "TIM", "Vada"]
    for receptor in leukemia_receptors:
        display_name = RECEPTOR_DISPLAY_NAMES.get(receptor, receptor)
        cache_name = (
            f"leukemia_{receptor}_seed{PANEL_SEED}_sample"
            f"{int(LEUKEMIA_SAMPLE_FRACTION * 100)}pct"
        )
        caches[cache_name] = build_or_load_cache_from_source(
            cache_name,
            lambda receptor=receptor: load_leukemia_tracks(receptor),
            display_name,
            include_perc_cd=(receptor == "FLT"),
            extra_columns=[column for column, _ in FLT_METRIC_PANELS] if receptor == "FLT" else None,
        )

    log("Loading pleural sample input")
    caches[f"pleural_{PLEURAL_DISPLAY_NAME}_seed{PANEL_SEED}"] = build_or_load_cache_from_source(
        f"pleural_{PLEURAL_DISPLAY_NAME}_seed{PANEL_SEED}",
        lambda: load_pleural_tracks(PLEURAL_DISPLAY_NAME),
        PLEURAL_DISPLAY_NAME,
    )

    return caches


def plot_multi_panel_figure(caches: Dict[str, pd.DataFrame]) -> None:
    log("Composing six-panel figure")
    fig, axes = plt.subplots(2, 3, figsize=(22.0, 14.0))
    axes = axes.ravel()

    panel_specs = [
        (
            "A",
            f"leukemia_FLT_seed{PANEL_SEED}_sample{int(LEUKEMIA_SAMPLE_FRACTION * 100)}pct",
            RECEPTOR_DISPLAY_NAMES.get("FLT", "FLT"),
            None,
            "cluster",
        ),
        (
            "B",
            f"leukemia_FLT_seed{PANEL_SEED}_sample{int(LEUKEMIA_SAMPLE_FRACTION * 100)}pct",
            f"{RECEPTOR_DISPLAY_NAMES.get('FLT', 'FLT')} Perc CD",
            None,
            "perc_cd",
        ),
        (
            "C",
            f"pleural_{PLEURAL_DISPLAY_NAME}_seed{PANEL_SEED}",
            PLEURAL_DISPLAY_NAME,
            PLEURAL_DISPLAY_NAME,
            "cluster",
        ),
        (
            "D",
            f"leukemia_Tala_seed{PANEL_SEED}_sample{int(LEUKEMIA_SAMPLE_FRACTION * 100)}pct",
            RECEPTOR_DISPLAY_NAMES.get("Tala", "Tala"),
            None,
            "cluster",
        ),
        (
            "E",
            f"leukemia_TIM_seed{PANEL_SEED}_sample{int(LEUKEMIA_SAMPLE_FRACTION * 100)}pct",
            RECEPTOR_DISPLAY_NAMES.get("TIM", "TIM"),
            None,
            "cluster",
        ),
        (
            "F",
            f"leukemia_Vada_seed{PANEL_SEED}_sample{int(LEUKEMIA_SAMPLE_FRACTION * 100)}pct",
            RECEPTOR_DISPLAY_NAMES.get("Vada", "Vada"),
            None,
            "cluster",
        ),
    ]

    for ax, (letter, cache_name, title, sample_label, plot_kind) in zip(axes, panel_specs):
        log(f"Rendering panel {letter}: {cache_name}")
        cache = caches[cache_name]
        if plot_kind == "perc_cd":
            _plot_perc_cd_panel(ax, cache, title, letter)
        else:
            _plot_cluster_panel(ax, cache, title, letter, sample_label=sample_label)

    plt.tight_layout()
    log("Saving final multi-panel figure")
    _save_figure(fig, OUTPUT_BASE, "umap_multi_panel_seed42")
    plt.close(fig)


def plot_flt_metric_figures(caches: Dict[str, pd.DataFrame]) -> None:
    cache_name = f"leukemia_FLT_seed{PANEL_SEED}_sample{int(LEUKEMIA_SAMPLE_FRACTION * 100)}pct"
    cache = caches[cache_name]
    receptor_title = RECEPTOR_DISPLAY_NAMES.get("FLT", "FLT")
    output_dir = OUTPUT_BASE / "FLT_metrics"

    for metric_column, metric_label in FLT_METRIC_PANELS:
        if metric_column not in cache.columns:
            log(f"Skipping {metric_column}: not present in cache")
            continue
        output_path = output_dir / f"flt_{metric_column}.svg"
        plot_single_metric_figure(
            cache,
            receptor_title,
            metric_column,
            metric_label,
            output_path,
        )


def main() -> None:
    setup_plot_style("paper")
    OUTPUT_BASE.mkdir(parents=True, exist_ok=True)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)

    log("Starting UMAP multi-panel build")
    log(f"Output directory: {OUTPUT_BASE}")
    log(f"Cache directory: {CACHE_DIR}")

    caches = build_panel_caches()
    plot_multi_panel_figure(caches)
    plot_flt_metric_figures(caches)

    log("Done")


if __name__ == "__main__":
    main()

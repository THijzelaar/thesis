#!/usr/bin/env python3
"""
Cell-level UMAP figures for FLT: patient-colored, changepoint-colored,
and patient-vs-cell-line comparison. This file contains the caching and
plotting logic previously embedded in plot_umap_multi_panel.py.

Usage::

    python plot_umap_cell_level.py
"""

from __future__ import annotations

import re
import sys
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from mpl_toolkits.axes_grid1.inset_locator import inset_axes

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from utils import (
    FP_NAMES,
    RECEPTOR_DISPLAY_NAMES,
    STATE_COLORS,
    UNTREATED_PATIENTS,
    get_patient_color,
    get_patient_mutations,
    load_track_fingerprints,
    leukemia_split_results,
    cellline_results,
    setup_plot_style,
    DEFAULT_SAVE_DPI,
    FONT_SIZES,
    savefig_consistent,
    rasterize_figure_collections,
    enable_svg_auto_rasterization,
    output_umap,
)

CELL_LEVEL_OUTPUT_BASE = output_umap() / "Exploratory" / "CellLevel_UMAP"
CELL_LEVEL_CACHE_DIR = CELL_LEVEL_OUTPUT_BASE / "cache"
CELL_LEVEL_CACHE_VERSION = "umap15_min0p1_square_v2"
CELL_LEVEL_UMAP_PARAMS = {
    "n_neighbors": 50,
    "min_dist": 0.05,
}

# Import shared helpers from the multi-panel module.
# When this file is executed directly, the sibling module is importable as a
# local module; when imported as part of the thesis package, use the package path.
try:
    from thesis.exploratory.plot_umap_multi_panel import (
        PANEL_SEED,
        _clean_and_scale_features,
        compute_umap_embedding,
        _style_axes,
        _save_figure,
    )
except ModuleNotFoundError:
    from plot_umap_multi_panel import (
        PANEL_SEED,
        _clean_and_scale_features,
        compute_umap_embedding,
        _style_axes,
        _save_figure,
    )


def log(message: str) -> None:
    print(f"[umap_cell_level] {message}", flush=True)


def _cell_cache_path(name: str) -> Path:
    return CELL_LEVEL_CACHE_DIR / f"{name}_{CELL_LEVEL_CACHE_VERSION}.csv"


def _cell_patient_sort_key(patient_id: str) -> tuple:
    match = re.match(r"^(\d+)([A-Za-z]*)$", str(patient_id))
    if match:
        return int(match.group(1)), match.group(2).upper()
    return 10**9, str(patient_id)


def _format_feature_label(feature_name: str) -> str:
    label = feature_name.replace("_", " ")
    return label[:1].upper() + label[1:] if label else label


def _style_cell_level_axes(ax: plt.Axes) -> None:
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


def _patient_mutation_count(patient_id: str) -> int:
    return len(get_patient_mutations(patient_id))


def _aggregate_tracks_to_cell_level(track_df: pd.DataFrame) -> pd.DataFrame:
    feature_cols = [col for col in FP_NAMES if col in track_df.columns]
    if not feature_cols:
        return pd.DataFrame()

    rows = []
    for (patient_id, roi_name), group in track_df.groupby(["patient_id", "roi_name"]):
        row = {
            "patient_id": patient_id,
            "roi_name": roi_name,
            "cell_id": f"{patient_id}_{roi_name}",
            "n_tracks": len(group),
        }
        if "sample_group" in group.columns:
            row["sample_group"] = group["sample_group"].iloc[0]

        for col in feature_cols:
            values = pd.to_numeric(group[col], errors="coerce").dropna()
            values = values[np.isfinite(values)]
            if len(values) > 0:
                row[f"{col}_mean"] = float(values.mean())
                row[f"{col}_median"] = float(values.median())
                row[f"{col}_std"] = float(values.std()) if len(values) > 1 else 0.0
            else:
                row[f"{col}_mean"] = np.nan
                row[f"{col}_median"] = np.nan
                row[f"{col}_std"] = np.nan

        if "num_changepoints_median" in row and "n_changepoints_median" not in row:
            row["n_changepoints_median"] = row["num_changepoints_median"]

        rows.append(row)

    return pd.DataFrame(rows) if rows else pd.DataFrame()


def _load_track_fingerprints_or_empty(
    folder: Path,
    include_patients: Optional[List[str]] = None,
) -> pd.DataFrame:
    try:
        return load_track_fingerprints(
            folder,
            include_patients=include_patients,
            drop_constant_feature_columns=False,
            verbose=False,
        )
    except (FileNotFoundError, ValueError):
        return pd.DataFrame()


def build_or_load_cell_cache(
    name: str,
    df: pd.DataFrame,
    feature_cols: List[str],
    keep_cols: Optional[List[str]] = None,
    raw_value_cols: Optional[List[str]] = None,
) -> pd.DataFrame:
    CELL_LEVEL_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache_path = _cell_cache_path(name)

    required_cols = {"umap_1", "umap_2"}
    if keep_cols:
        required_cols.update(keep_cols)
    if raw_value_cols:
        required_cols.update(raw_value_cols)

    if cache_path.exists():
        try:
            cached = pd.read_csv(cache_path)
            if required_cols.issubset(cached.columns) and not cached.empty:
                log(f"Cache hit: {cache_path.name}")
                return cached
            log(f"Cache missing required columns; rebuilding {cache_path.name}")
        except Exception as exc:
            log(f"Cache read failed for {cache_path.name} ({exc}); rebuilding")

    if df.empty:
        raise ValueError(f"No data available to build cache for {name}")

    log(f"Cache miss: loading and cleaning {name}")
    log(
        "Using cell-level UMAP parameters that match the shared multi-panel defaults: "
        f"n_neighbors={CELL_LEVEL_UMAP_PARAMS['n_neighbors']}, "
        f"min_dist={CELL_LEVEL_UMAP_PARAMS['min_dist']}"
    )
    clean_df, X_scaled, filtered_cols = _clean_and_scale_features(df, feature_cols)
    if clean_df.empty or len(X_scaled) == 0:
        raise ValueError(f"No usable rows after cleaning for {name}")

    log(f"Computing cell-level UMAP for {name} with {len(filtered_cols)} features")
    umap_coords = compute_umap_embedding(
        X_scaled,
        random_state=PANEL_SEED,
        n_neighbors=CELL_LEVEL_UMAP_PARAMS["n_neighbors"],
        min_dist=CELL_LEVEL_UMAP_PARAMS["min_dist"],
    )

    cache = clean_df.copy()
    if keep_cols:
        existing_keep_cols = [col for col in keep_cols if col in cache.columns]
        cache = cache[existing_keep_cols].copy()

    cache["umap_1"] = umap_coords[:, 0]
    cache["umap_2"] = umap_coords[:, 1]
    cache["feature_count"] = len(filtered_cols)
    cache["source_row"] = np.arange(len(cache))

    if raw_value_cols:
        for col in raw_value_cols:
            if col in clean_df.columns:
                cache[col] = pd.to_numeric(clean_df[col], errors="coerce")

    cache.to_csv(cache_path, index=False)
    log(f"Wrote cache: {cache_path}")

    return cache


def _load_flt_cell_level_patients() -> pd.DataFrame:
    log("Loading FLT patient cell-level data")
    tracks = _load_track_fingerprints_or_empty(
        leukemia_split_results() / "FLT",
        include_patients=UNTREATED_PATIENTS,
    )
    if tracks.empty:
        return pd.DataFrame()
    cells = _aggregate_tracks_to_cell_level(tracks)
    if "sample_group" not in cells.columns:
        cells["sample_group"] = "Patient"
    return cells


def _load_flt_cellline_comparison() -> pd.DataFrame:
    log("Loading FLT cell-line comparison data")
    patient_tracks = _load_track_fingerprints_or_empty(
        leukemia_split_results() / "FLT",
        include_patients=UNTREATED_PATIENTS,
    )
    if patient_tracks.empty:
        return pd.DataFrame()
    patient_tracks = patient_tracks.copy()
    patient_tracks["sample_group"] = "Patient"

    cellline_tracks = _load_track_fingerprints_or_empty(cellline_results() / "FLT")
    if not cellline_tracks.empty:
        cellline_tracks = cellline_tracks.copy()
        cellline_tracks["sample_group"] = "Cell line"

    combined = pd.concat([patient_tracks, cellline_tracks], ignore_index=True)
    if combined.empty:
        return pd.DataFrame()
    return _aggregate_tracks_to_cell_level(combined)


def _plot_patient_colored_cell_umap(ax: plt.Axes, cache: pd.DataFrame, title: str, panel_letter: str) -> None:
    unique_patients = sorted(cache["patient_id"].unique(), key=_cell_patient_sort_key)
    for patient_id in unique_patients:
        mask = cache["patient_id"] == patient_id
        ax.scatter(
            cache.loc[mask, "umap_1"],
            cache.loc[mask, "umap_2"],
            c=get_patient_color(patient_id),
            label=patient_id,
            s=45,
            alpha=0.72,
            edgecolors="none",
            rasterized=True,
        )

    _style_cell_level_axes(ax)
    # Place the legend at top-left but slightly below the panel letter annotation
    ax.legend(
        fontsize=FONT_SIZES["legend"] * 0.8,
        loc="upper left",
        bbox_to_anchor=(0.01, 0.92),
        frameon=True,
        framealpha=0.90,
        borderaxespad=0.3,
    )
    ax.text(0.01, 0.99, panel_letter, transform=ax.transAxes, ha="left", va="top",
            fontsize=FONT_SIZES["title"], fontweight="bold")


def _plot_feature_colored_cell_umap(ax: plt.Axes, cache: pd.DataFrame, feature_col: str, title: str, panel_letter: str) -> None:
    values = pd.to_numeric(cache[feature_col], errors="coerce")
    sc = ax.scatter(
        cache["umap_1"],
        cache["umap_2"],
        c=values,
        cmap="viridis",
        s=45,
        alpha=0.76,
        edgecolors="none",
        rasterized=True,
    )
    _style_cell_level_axes(ax)
    ax.text(0.01, 0.99, panel_letter, transform=ax.transAxes, ha="left", va="top",
            fontsize=FONT_SIZES["title"], fontweight="bold")
    label = _format_feature_label(feature_col)
    cax = inset_axes(ax, width="4%", height="45%", loc="lower right", borderpad=1.0)
    cbar = plt.colorbar(sc, cax=cax)
    cbar.set_label(label, fontsize=FONT_SIZES["label"])
    cbar.ax.tick_params(labelsize=FONT_SIZES["tick"])


def _plot_mutation_count_cell_umap(ax: plt.Axes, cache: pd.DataFrame, title: str, panel_letter: str) -> None:
    mutation_counts = cache["patient_id"].map(_patient_mutation_count)
    max_count = int(mutation_counts.max()) if not mutation_counts.empty else 0
    vmax = max(max_count, 1)

    sc = ax.scatter(
        cache["umap_1"],
        cache["umap_2"],
        c=mutation_counts,
        cmap="viridis",
        vmin=0,
        vmax=vmax,
        s=45,
        alpha=0.76,
        edgecolors="none",
        rasterized=True,
    )
    _style_cell_level_axes(ax)
    ax.text(0.01, 0.99, panel_letter, transform=ax.transAxes, ha="left", va="top",
            fontsize=FONT_SIZES["title"], fontweight="bold")
    cax = inset_axes(ax, width="4%", height="45%", loc="lower right", borderpad=1.0)
    cbar = plt.colorbar(sc, cax=cax)
    cbar.set_label("Mutation count", fontsize=FONT_SIZES["label"])
    cbar.ax.tick_params(labelsize=FONT_SIZES["tick"])


def _plot_cellline_comparison(ax: plt.Axes, cache: pd.DataFrame, title: str, panel_letter: str) -> None:
    patient_mask = cache["sample_group"] == "Patient"
    cellline_mask = cache["sample_group"] == "Cell line"
    leukemia_color = STATE_COLORS[2]
    cellline_color = STATE_COLORS[1]

    if np.any(patient_mask):
        ax.scatter(
            cache.loc[patient_mask, "umap_1"],
            cache.loc[patient_mask, "umap_2"],
            c=leukemia_color,
            label="Leukemia",
            s=80,
            alpha=0.72,
            marker="o",
            edgecolors="black",
            linewidth=0.5,
            rasterized=True,
        )

    if np.any(cellline_mask):
        ax.scatter(
            cache.loc[cellline_mask, "umap_1"],
            cache.loc[cellline_mask, "umap_2"],
            c=cellline_color,
            label="Cell lines",
            s=100,
            alpha=0.80,
            marker="D",
            edgecolors="black",
            linewidth=0.7,
            rasterized=True,
        )

    _style_cell_level_axes(ax)
    ax.legend(fontsize=FONT_SIZES["legend"], loc="best", frameon=True, framealpha=0.95)
    ax.text(0.01, 0.99, panel_letter, transform=ax.transAxes, ha="left", va="top",
            fontsize=FONT_SIZES["title"], fontweight="bold")


def build_cell_level_panel_caches() -> Dict[str, pd.DataFrame]:
    log("Building cell-level caches")
    caches: Dict[str, pd.DataFrame] = {}

    patient_cells = _load_flt_cell_level_patients()
    if patient_cells.empty:
        raise ValueError("No FLT patient cell-level data found")

    cell_feature_cols = [c for c in patient_cells.columns if c.endswith(("_mean", "_median", "_std")) or c == "n_changepoints_median"]
    if "n_changepoints_median" not in patient_cells.columns and "num_changepoints_median" in patient_cells.columns:
        patient_cells["n_changepoints_median"] = patient_cells["num_changepoints_median"]
        if "n_changepoints_median" not in cell_feature_cols:
            cell_feature_cols.append("n_changepoints_median")

    caches["flt_cell_patients_seed42"] = build_or_load_cell_cache(
        "flt_cell_patients_seed42",
        patient_cells,
        cell_feature_cols,
        keep_cols=["patient_id", "roi_name", "cell_id", "n_tracks", "n_changepoints_median"],
        raw_value_cols=["n_changepoints_median"],
    )

    comparison_cells = _load_flt_cellline_comparison()
    if comparison_cells.empty:
        raise ValueError("No FLT cell-line comparison data found")

    comparison_feature_cols = [c for c in comparison_cells.columns if c.endswith(("_mean", "_median", "_std")) or c == "n_changepoints_median"]
    if "n_changepoints_median" not in comparison_cells.columns and "num_changepoints_median" in comparison_cells.columns:
        comparison_cells["n_changepoints_median"] = comparison_cells["num_changepoints_median"]
        if "n_changepoints_median" not in comparison_feature_cols:
            comparison_feature_cols.append("n_changepoints_median")

    caches["flt_cellline_comparison_seed42"] = build_or_load_cell_cache(
        "flt_cellline_comparison_seed42",
        comparison_cells,
        comparison_feature_cols,
        keep_cols=["patient_id", "roi_name", "cell_id", "n_tracks", "sample_group"],
        raw_value_cols=None,
    )

    return caches


def plot_cell_level_panels(caches: Dict[str, pd.DataFrame]) -> None:
    log("Composing cell-level figure")
    fig = plt.figure(figsize=(7, 7))
    # Slightly larger spacing so legends and annotations don't overlap
    grid = fig.add_gridspec(2, 2, wspace=0.14, hspace=0.22)
    axes = [
        fig.add_subplot(grid[0, 0]),
        fig.add_subplot(grid[0, 1]),
        fig.add_subplot(grid[1, 0]),
        fig.add_subplot(grid[1, 1]),
    ]

    patient_cache = caches["flt_cell_patients_seed42"]
    comparison_cache = caches["flt_cellline_comparison_seed42"]

    _plot_patient_colored_cell_umap(
        axes[0],
        patient_cache,
        f"{RECEPTOR_DISPLAY_NAMES.get('FLT', 'FLT')} cell-level UMAP",
        "A",
    )
    _plot_feature_colored_cell_umap(
        axes[1],
        patient_cache,
        "n_changepoints_median",
        "Cell-level UMAP coloured by changepoints",
        "B",
    )
    _plot_mutation_count_cell_umap(
        axes[2],
        patient_cache,
        f"{RECEPTOR_DISPLAY_NAMES.get('FLT', 'FLT')} patient mutation count",
        "C",
    )
    _plot_cellline_comparison(
        axes[3],
        comparison_cache,
        f"{RECEPTOR_DISPLAY_NAMES.get('FLT', 'FLT')} patients vs cell lines",
        "D",
    )

    log("Saving cell-level figure")
    _save_figure(fig, CELL_LEVEL_OUTPUT_BASE, "umap_cell_level_seed42")
    plt.close(fig)


def main() -> None:
    setup_plot_style("paper")
    CELL_LEVEL_OUTPUT_BASE.mkdir(parents=True, exist_ok=True)
    CELL_LEVEL_CACHE_DIR.mkdir(parents=True, exist_ok=True)

    log(f"Starting cell-level UMAP build")
    log(f"Cell-level output directory: {CELL_LEVEL_OUTPUT_BASE}")
    log(f"Cell-level cache directory: {CELL_LEVEL_CACHE_DIR}")

    caches = build_cell_level_panel_caches()
    plot_cell_level_panels(caches)


if __name__ == "__main__":
    main()

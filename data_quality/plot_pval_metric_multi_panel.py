"""
Multi-panel p-value metric overview for the thesis scripts folder.

Panel A shows the mean p-value per patient, split into Healthy, Unhealthy,
and Treated groups, as a violin plot with patient-colored swarm points.
Panel B shows the healthy track-length vs p-value scatter.
Panel C shows the unhealthy track-length vs p-value scatter.

Usage::

    python plot_pval_metric_multi_panel.py
"""

import sys
import zlib
import warnings
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.lines import Line2D
import seaborn as sns

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from utils import (
    setup_plot_style,
    DEFAULT_SAVE_DPI,
    FONT_SIZES,
    load_track_fingerprints_columns,
    leukemia_split_results,
    output_pval_threshold,
    RECEPTORS,
    HEALTHY_SAMPLES,
    UNTREATED_PATIENTS,
    TREATED_PATIENTS,
    get_patient_color,
    sort_patients_by_config_order,
    savefig_consistent,
    rasterize_figure_collections,
    enable_svg_auto_rasterization,
)

warnings.filterwarnings("ignore")

# Default values - edit these to change behavior instead of using CLI.
DEFAULT_INPUT = None
DEFAULT_RECEPTOR = RECEPTORS[0] if RECEPTORS else None
DEFAULT_OUTDIR = output_pval_threshold() if output_pval_threshold else Path(__file__).resolve().parent / "figures"
DEFAULT_SUBDIR = "multi_panel"
RASTERIZE_ZORDER = 3
TRACK_COLUMNS = ["patient_id", "track_length", "pval"]
CELL_COLUMNS = ["patient_id", "roi_id", "track_length", "pval"]

GROUP_ORDER = ["Healthy", "Unhealthy", "Treated"]
GROUP_COLORS = {
    "Healthy": "#2ca02c",
    "Unhealthy": "#d62728",
    "Treated": "#ff7f0e",
}


def log(message: str) -> None:
    print(f"[pval_metric_multi_panel] {message}", flush=True)


def _save_figure(fig: plt.Figure, out: Path, name: str) -> None:
    out.mkdir(parents=True, exist_ok=True)
    svg_path = out / f"{name}.svg"

    if enable_svg_auto_rasterization:
        enable_svg_auto_rasterization(min_points=2000)
    if rasterize_figure_collections:
        rasterize_figure_collections(fig, min_points=2000)

    if savefig_consistent:
        savefig_consistent(fig, svg_path, dpi=DEFAULT_SAVE_DPI, tight=True, also_png=False)
    else:
        fig.savefig(svg_path, format="svg", dpi=DEFAULT_SAVE_DPI, bbox_inches="tight")

    log(f"Wrote {svg_path}")


def load_data_from_receptor(receptor: str) -> pd.DataFrame:
    base = leukemia_split_results()
    patients = list(UNTREATED_PATIENTS) + list(TREATED_PATIENTS) + list(HEALTHY_SAMPLES)
    return load_track_fingerprints_columns(
        base / receptor,
        columns=CELL_COLUMNS,
        include_patients=patients,
    )


def ensure_columns(df: pd.DataFrame) -> pd.DataFrame:
    if "track_length" not in df.columns:
        if "n_frames" in df.columns:
            df = df.rename(columns={"n_frames": "track_length"})
        else:
            raise ValueError("Input must contain 'track_length' or 'n_frames' column")
    if "pval" not in df.columns:
        raise ValueError("Input must contain 'pval' column")
    return df


def add_group_column(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    conditions = [
        df["patient_id"].isin(HEALTHY_SAMPLES),
        df["patient_id"].isin(TREATED_PATIENTS),
        df["patient_id"].isin(UNTREATED_PATIENTS),
    ]
    choices = ["Healthy", "Treated", "Unhealthy"]
    df["group_label"] = np.select(conditions, choices, default="Unknown")
    return df


def build_cell_mean_summary(df: pd.DataFrame) -> pd.DataFrame:
    cell_summary = (
        df[df["group_label"].isin(GROUP_ORDER)]
        .groupby(["patient_id", "roi_id", "group_label"], as_index=False)
        .agg(
            mean_pval=("pval", "mean"),
            n_tracks=("pval", "size"),
        )
    )
    cell_summary["patient_color"] = cell_summary["patient_id"].map(get_patient_color)
    # Create a stable, case-insensitive ordering using the configured patient order
    unique_pids = list(dict.fromkeys(cell_summary["patient_id"].tolist()))
    upper_to_original = {pid.upper(): pid for pid in unique_pids}
    ordered_upper = sort_patients_by_config_order(list(upper_to_original.keys()))
    order_map = {upper_to_original[up]: idx for idx, up in enumerate(ordered_upper) if up in upper_to_original}
    cell_summary["patient_order"] = cell_summary["patient_id"].map(lambda p: order_map.get(p, len(order_map)))
    return cell_summary.sort_values(["group_label", "patient_order", "patient_id", "roi_id"]).reset_index(drop=True)


def _centered_patient_offsets(n_patients: int, max_width: float = 0.3) -> np.ndarray:
    if n_patients <= 1:
        return np.array([0.0])
    return np.linspace(-max_width, max_width, n_patients)


def _plot_grouped_patient_points(ax: plt.Axes, df: pd.DataFrame, patient_order: List[str], patient_palette: Dict[str, str]) -> None:
    """Overlay grouped patient points on top of the violin plot."""
    # Ensure dot artists are rasterized to reduce SVG size
    ax.set_rasterization_zorder(RASTERIZE_ZORDER)
    before_collections = len(ax.collections)
    group_positions = {group: idx for idx, group in enumerate(GROUP_ORDER)}

    for group_label in GROUP_ORDER:
        group_df = df[df["group_label"] == group_label]
        if group_df.empty:
            continue

        group_patient_order = [patient_id for patient_id in patient_order if patient_id in set(group_df["patient_id"])]
        if not group_patient_order:
            continue

        patient_offsets = _centered_patient_offsets(len(group_patient_order))
        group_x = group_positions[group_label]

        for patient_offset, patient_id in zip(patient_offsets, group_patient_order):
            patient_df = group_df[group_df["patient_id"] == patient_id]
            if patient_df.empty:
                continue

            seed = zlib.crc32(f"{group_label}|{patient_id}".encode("utf-8"))
            rng = np.random.default_rng(seed)
            x_values = group_x + patient_offset + rng.uniform(-0.022, 0.022, size=len(patient_df))

            ax.scatter(
                x_values,
                patient_df["mean_pval"].to_numpy(),
                s=12,
                c=[patient_palette.get(patient_id, "#666666")],
                alpha=0.5,
                edgecolors="black",
                linewidths=0.1,
                rasterized=True,
                zorder=RASTERIZE_ZORDER - 0.1,
            )

    # Mark only the newly added collections (the point artists) as rasterized
    new_collections = ax.collections[before_collections:]
    for col in new_collections:
        try:
            col.set_rasterized(True)
            col.set_zorder(RASTERIZE_ZORDER - 0.1)
        except Exception:
            pass


def _plot_track_scatter(ax: plt.Axes, df: pd.DataFrame, color: str, title: str) -> None:
    ax.set_rasterization_zorder(RASTERIZE_ZORDER)
    sns.scatterplot(
        data=df,
        x="track_length",
        y="pval",
        color=color,
        s=10,
        alpha=0.35,
        edgecolor=None,
        rasterized=True,
        zorder=1,
        ax=ax,
    )
    ax.set_title(title, fontsize=FONT_SIZES["subtitle"], fontweight="bold")
    ax.set_xlabel("Track length", fontsize=FONT_SIZES["label"], fontweight="bold")
    ax.set_xlim(left=0)
    ax.set_ylim(0, 1)
    ax.tick_params(labelsize=FONT_SIZES["tick"])
    ax.grid(alpha=0.2, linestyle="--", linewidth=0.8)
    ax.set_axisbelow(True)


def plot_pval_metric_multi_panel(df: pd.DataFrame, out: Path, name: str) -> None:
    out.mkdir(parents=True, exist_ok=True)
    log(f"Saving figures to: {out}")

    df = df[["track_length", "pval", "patient_id", "roi_id"]].dropna()
    if df.empty:
        raise ValueError("No data to plot after dropping NaNs")

    df = add_group_column(df)
    cell_summary = build_cell_mean_summary(df)
    if cell_summary.empty:
        raise ValueError("No patient-level summary data available to plot")

    healthy = df[df["group_label"] == "Healthy"].copy()
    unhealthy = df[df["group_label"] == "Unhealthy"].copy()

    # Construct patient_order using the configured sort (case-insensitive),
    # but return IDs in the original case as present in the dataframe.
    unique_pids = list(dict.fromkeys(cell_summary["patient_id"].tolist()))
    upper_to_original = {pid.upper(): pid for pid in unique_pids}
    ordered_upper = sort_patients_by_config_order(list(upper_to_original.keys()))
    patient_order = [upper_to_original[u] for u in ordered_upper if u in upper_to_original]
    patient_palette = {pid: get_patient_color(pid) for pid in patient_order}

    fig, axes = plt.subplots(
        1,
        3,
        figsize=(22, 7),
        gridspec_kw={"width_ratios": [1.45, 1.0, 1.0]},
        sharey=False,
    )
    fig.subplots_adjust(wspace=0.48)

    # Panel A: mean p-value per patient, split by group.
    ax = axes[0]
    sns.violinplot(
        data=cell_summary,
        x="group_label",
        y="mean_pval",
        order=GROUP_ORDER,
        palette=GROUP_COLORS,
        cut=0,
        inner=None,
        linewidth=1.0,
        saturation=0.9,
        ax=ax,
    )
    _plot_grouped_patient_points(ax, cell_summary, patient_order, patient_palette)
    # Add a patient-colour legend to the left side of Panel A
    # Use visible marker sizes so legend dots match plotted points
    patient_handles = []
    for pid in patient_order:
        color = patient_palette.get(pid, "#666666")
        ln = Line2D([0], [0], marker='o', color='w', markerfacecolor=color,
                    markeredgecolor='black', markeredgewidth=0.2,
                    markersize=8, label=pid)
        patient_handles.append(ln)
    ax.legend(
        handles=patient_handles,
        fontsize=FONT_SIZES["legend"],
        loc="center left",
        bbox_to_anchor=(-0.18, 0.5),
        frameon=True,
        framealpha=0.95,
        ncol=1,
    )
    ax.set_xlabel("Group", fontsize=FONT_SIZES["label"], fontweight="bold")
    ax.set_ylabel("Mean p-val (per cell)", fontsize=FONT_SIZES["label"], fontweight="bold")
    ax.set_title("", fontsize=FONT_SIZES["subtitle"], fontweight="bold")
    ax.tick_params(labelsize=FONT_SIZES["tick"])
    ax.grid(axis="y", alpha=0.2, linestyle="--", linewidth=0.8)
    ax.set_axisbelow(True)
    ax.text(
        0.0,
        1.02,
        "A",
        transform=ax.transAxes,
        ha="left",
        va="bottom",
        fontsize=FONT_SIZES["title"],
        fontweight="bold",
    )

    # Panel B: healthy scatter.
    ax = axes[1]
    _plot_track_scatter(ax, healthy, GROUP_COLORS["Healthy"], "")
    ax.set_ylabel("P-value", fontsize=FONT_SIZES["label"], fontweight="bold")
    ax.text(
        0.0,
        1.02,
        "B",
        transform=ax.transAxes,
        ha="left",
        va="bottom",
        fontsize=FONT_SIZES["title"],
        fontweight="bold",
    )

    # Panel C: unhealthy scatter.
    ax = axes[2]
    _plot_track_scatter(ax, unhealthy, GROUP_COLORS["Unhealthy"], "")
    ax.set_ylabel("")
    ax.text(
        0.0,
        1.02,
        "C",
        transform=ax.transAxes,
        ha="left",
        va="bottom",
        fontsize=FONT_SIZES["title"],
        fontweight="bold",
    )

    plt.tight_layout()

    cell_summary_csv = out / f"{name}_cell_mean_pval.csv"
    cell_summary.to_csv(cell_summary_csv, index=False)
    log(f"Wrote {cell_summary_csv}")

    _save_figure(fig, out, name)
    plt.close(fig)


def run_receptor(receptor: str) -> None:
    setup_plot_style("paper")
    out = Path(DEFAULT_OUTDIR) / receptor / DEFAULT_SUBDIR
    out.mkdir(parents=True, exist_ok=True)

    log(f"Loading receptor data: {receptor}")
    df = load_data_from_receptor(receptor)
    if df.empty:
        log(f"{receptor}: no pval data")
        return

    df = ensure_columns(df)
    df = add_group_column(df)
    df = df[df["group_label"].isin(GROUP_ORDER)].copy()
    if df.empty:
        log(f"{receptor}: no Healthy/Unhealthy/Treated data")
        return

    name = f"{receptor.lower()}_pval_metric_multi_panel"
    plot_pval_metric_multi_panel(df, out, name)


def main() -> None:
    if DEFAULT_INPUT is not None:
        setup_plot_style("paper")
        df = pd.read_csv(DEFAULT_INPUT)
        df = ensure_columns(df)
        if "patient_id" not in df.columns:
            raise ValueError("Input CSV must contain 'patient_id' for the multi-panel plot")
        out = Path(DEFAULT_OUTDIR)
        if DEFAULT_SUBDIR:
            out = out / DEFAULT_SUBDIR
        out.mkdir(parents=True, exist_ok=True)
        name = Path(DEFAULT_INPUT).stem
        plot_pval_metric_multi_panel(add_group_column(df), out, f"{name}_pval_metric_multi_panel")
        return

    if not RECEPTORS:
        raise RuntimeError("No receptors available. Set DEFAULT_INPUT or check RECEPTORS.")

    for receptor in RECEPTORS:
        print(f"\n{'=' * 60}")
        print(f"P-value metric multi-panel - {receptor}")
        print(f"{'=' * 60}")
        run_receptor(receptor)


if __name__ == "__main__":
    main()
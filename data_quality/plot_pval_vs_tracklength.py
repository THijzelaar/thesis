"""
High-quality plots of p-value vs track length.
"""

from pathlib import Path
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Try importing plotting defaults from project utils if available
try:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from utils import (
        setup_plot_style,
        DEFAULT_SAVE_DPI,
        FONT_SIZES,
        load_track_fingerprints,
        leukemia_split_results,
        output_pval_threshold,
        RECEPTORS,
        HEALTHY_SAMPLES,
        savefig_consistent,
        rasterize_figure_collections,
        enable_svg_auto_rasterization,
    )
except Exception:
    setup_plot_style = None
    DEFAULT_SAVE_DPI = 300
    FONT_SIZES = {"title": 14, "label": 12, "tick": 10}
    RECEPTORS = None
    HEALTHY_SAMPLES = set()
    output_pval_threshold = None
    savefig_consistent = None
    rasterize_figure_collections = None
    enable_svg_auto_rasterization = None

# Default values — edit these to change behavior instead of using CLI
DEFAULT_INPUT = None
DEFAULT_RECEPTOR = RECEPTORS[0] if RECEPTORS else None
DEFAULT_OUTDIR = Path(__file__).resolve().parent / "figures"
DEFAULT_SUBDIR = ""
RASTERIZE_ZORDER = 3


def log(message: str) -> None:
    print(f"[pval_vs_tracklength] {message}", flush=True)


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


def _smooth_summary(summary: pd.DataFrame) -> pd.DataFrame:
    if summary.empty:
        return summary

    window = min(7, len(summary))
    if window < 3:
        return summary
    if window % 2 == 0:
        window -= 1

    smoothed = summary.copy()
    for col in ("median", "q1", "q3"):
        smoothed[col] = summary[col].rolling(
            window=window,
            center=True,
            min_periods=max(2, window // 2),
        ).mean()
    return smoothed


def load_data_from_receptor(receptor: str) -> pd.DataFrame:
    base = leukemia_split_results()
    return load_track_fingerprints(base / receptor)


def ensure_columns(df: pd.DataFrame) -> pd.DataFrame:
    if "track_length" not in df.columns:
        if "n_frames" in df.columns:
            df = df.rename(columns={"n_frames": "track_length"})
        else:
            raise ValueError("Input must contain 'track_length' column")
    if "pval" not in df.columns:
        raise ValueError("Input must contain 'pval' column")
    return df


def add_health_column(df: pd.DataFrame) -> pd.DataFrame:
    if "patient_id" not in df.columns:
        df = df.copy()
        df["health_status"] = "Unknown"
        return df

    df = df.copy()
    df["health_status"] = np.where(
        df["patient_id"].isin(HEALTHY_SAMPLES),
        "Healthy",
        "Unhealthy",
    )
    return df


def plot_pval_vs_length(df: pd.DataFrame, out: Path, name: str = "pval_vs_length") -> None:
    out.mkdir(parents=True, exist_ok=True)
    log(f"Saving figures to: {out}")

    df = df[["track_length", "pval"]].dropna()
    if df.empty:
        raise ValueError("No data to plot after dropping NaNs")

    if setup_plot_style:
        setup_plot_style('paper')
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.set_rasterization_zorder(RASTERIZE_ZORDER)

    max_points = 8000
    sample = df.sample(n=min(len(df), max_points), random_state=1)
    sns.scatterplot(
        x="track_length",
        y="pval",
        data=sample,
        s=6,
        alpha=0.2,
        edgecolor=None,
        ax=ax,
        color="#4c72b0",
        rasterized=True,
        zorder=1,
    )

    hb = ax.hexbin(
        df["track_length"],
        df["pval"],
        gridsize=55,
        cmap="Blues",
        mincnt=1,
        rasterized=True,
        zorder=1,
    )
    cb = fig.colorbar(hb, ax=ax)
    cb.set_label("Count")

    bins = pd.cut(df["track_length"], bins=50)
    grouped = df.groupby(bins, observed=True)
    summary = grouped.agg(
        track_length_mean=("track_length", "mean"),
        median=("pval", "median"),
        q1=("pval", lambda x: x.quantile(0.25)),
        q3=("pval", lambda x: x.quantile(0.75)),
    ).reset_index(drop=True)
    summary = summary.rename(columns={"track_length_mean": "track_length"})
    summary = summary.dropna().sort_values("track_length")
    smooth = _smooth_summary(summary)

    ax.plot(
        smooth["track_length"],
        smooth["median"],
        color="#d62728",
        lw=2,
        label="Binned median (smoothed)",
        zorder=3,
    )
    ax.fill_between(
        smooth["track_length"],
        smooth["q1"],
        smooth["q3"],
        color="#d62728",
        alpha=0.18,
        label="IQR (smoothed)",
        zorder=2,
    )

    ax.set_xlabel("Track length", fontsize=FONT_SIZES.get("label", 12))
    ax.set_ylabel("P-value", fontsize=FONT_SIZES.get("label", 12))
    ax.set_title("P-value vs Track Length", fontsize=FONT_SIZES.get("title", 14))
    ax.set_xlim(left=0)
    ax.set_ylim(0, 1)
    ax.legend()
    plt.tight_layout()

    _save_figure(fig, out, name)
    plt.close(fig)


def plot_health_scatter(df: pd.DataFrame, out: Path, name: str = "pval_vs_length_health") -> None:
    out.mkdir(parents=True, exist_ok=True)
    log(f"Saving health scatter to: {out}")

    df = df[["track_length", "pval", "health_status"]].dropna()
    df = df[df["health_status"].isin(["Healthy", "Unhealthy"])].copy()
    if df.empty:
        raise ValueError("No Healthy/Unhealthy data available to plot")

    healthy = df[df["health_status"] == "Healthy"]
    unhealthy = df[df["health_status"] == "Unhealthy"]

    fig, axes = plt.subplots(1, 2, figsize=(12, 6), sharex=True, sharey=True)
    panel_cfg = [
        (axes[0], healthy, "#2ca02c", "Healthy"),
        (axes[1], unhealthy, "#d62728", "Unhealthy"),
    ]

    for ax, sub, color, label in panel_cfg:
        ax.set_rasterization_zorder(RASTERIZE_ZORDER)
        sns.scatterplot(
            data=sub,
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
        ax.set_xlabel("Track length", fontsize=FONT_SIZES.get("label", 12))
        ax.set_xlim(left=0)
        ax.set_ylim(0, 1)

    axes[0].set_ylabel("P-value", fontsize=FONT_SIZES.get("label", 12))
    axes[1].set_ylabel("")
    # Intentionally no title, per request.
    plt.tight_layout()

    _save_figure(fig, out, name)
    plt.close(fig)

    # Write counts to CSV
    summary_data = {
        "health_status": ["Healthy", "Unhealthy"],
        "n_tracks": [len(healthy), len(unhealthy)],
    }
    summary_df = pd.DataFrame(summary_data)
    summary_csv = out / f"{name}_summary.csv"
    summary_df.to_csv(summary_csv, index=False)
    log(f"Wrote {summary_csv}")


def main() -> None:
    input_path = DEFAULT_INPUT
    receptor = DEFAULT_RECEPTOR
    out = DEFAULT_OUTDIR

    if setup_plot_style:
        try:
            setup_plot_style("paper")
        except Exception:
            pass

    if receptor:
        log(f"Loading receptor data: {receptor}")
        df = load_data_from_receptor(receptor)
    elif input_path:
        log(f"Loading input CSV: {input_path}")
        df = pd.read_csv(input_path)
    else:
        raise RuntimeError(
            "No default receptor or input set. Edit DEFAULT_RECEPTOR or DEFAULT_INPUT in the script."
        )

    df = ensure_columns(df)
    df = add_health_column(df)

    name = receptor or Path(input_path).stem
    if out is None:
        if output_pval_threshold is None:
            raise RuntimeError("Cannot resolve output folder because output_pval_threshold() is unavailable")
        out = output_pval_threshold()

    out = Path(out)
    if DEFAULT_SUBDIR:
        out = out / DEFAULT_SUBDIR
    out = out / name
    log(f"Resolved output root: {out}")

    plot_pval_vs_length(df, out, name)
    plot_health_scatter(df, out, f"{name}_health_scatter")


if __name__ == "__main__":
    main()

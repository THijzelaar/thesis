"""Standalone visual report helpers for cleaned patient-mutation analyses.

These functions are intentionally lightweight and safe defaults for environments
where the original visualization package is not part of the cleaned tree.
"""

from __future__ import annotations

from pathlib import Path
from typing import Iterable, List, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

try:
    from utils import setup_plot_style, DEFAULT_SAVE_DPI, savefig_consistent
except Exception:
    DEFAULT_SAVE_DPI = 300
    savefig_consistent = None
    def setup_plot_style(*args, **kwargs):
        return None

setup_plot_style('paper')


def _ensure_dir(path: Path | str) -> Path:
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p

def _save_figure(fig: plt.Figure, out_dir: Path | str, stem: str) -> Path:
    out = _ensure_dir(out_dir)
    svg_path = out / f"{stem}.svg"
    pdf_path = out / f"{stem}.pdf"

    if savefig_consistent:
        savefig_consistent(fig, svg_path, dpi=DEFAULT_SAVE_DPI, tight=True, also_png=True)
    else:
        fig.savefig(svg_path, format="svg", dpi=DEFAULT_SAVE_DPI, bbox_inches="tight")
        fig.savefig(svg_path.with_suffix(".png"), format="png", dpi=DEFAULT_SAVE_DPI, bbox_inches="tight")

    fig.savefig(pdf_path, format="pdf", dpi=DEFAULT_SAVE_DPI, bbox_inches="tight")
    plt.close(fig)
    return svg_path


def _resolve_patient_col(df: pd.DataFrame) -> str | None:
    if "patient_id" in df.columns:
        return "patient_id"
    if "patient" in df.columns:
        return "patient"
    return None


def _pick_metrics(df: pd.DataFrame, candidates: Iterable[Tuple[str, str, str]], max_items: int = 4) -> List[Tuple[str, str, str]]:
    picked: List[Tuple[str, str, str]] = []
    for col, title, xlabel in candidates:
        if col in df.columns:
            values = df[col].dropna()
            if len(values) > 0:
                picked.append((col, title, xlabel))
        if len(picked) >= max_items:
            break
    return picked


def create_plausibility_visual_report(df: pd.DataFrame, output_dir: str | Path = "."):
    candidates = [
        ("D_mean", "Diffusion coefficient", "D (um^2/s)"),
        ("avgSL_mean", "Average step length", "Step length (um)"),
        ("avgMSD_mean", "Average MSD", "MSD (um^2)"),
        ("n_tracks", "Tracks per ROI", "Count"),
        ("pval", "P-value", "P-value"),
        ("perc_CD_mean", "Confined fraction", "Fraction"),
        ("FractionSlow_mean", "Slow fraction", "Fraction"),
    ]
    metrics = _pick_metrics(df, candidates, max_items=4)

    if not metrics:
        fig, ax = plt.subplots(figsize=(6, 3))
        ax.text(0.5, 0.5, "No numeric columns available", ha="center", va="center")
        ax.axis("off")
        return _save_figure(fig, output_dir, "plausibility_report")

    rows = int(np.ceil(len(metrics) / 2))
    fig, axes = plt.subplots(rows, 2, figsize=(12, 4 * rows))
    axes = np.atleast_1d(axes).ravel()

    for ax, (col, title, xlabel) in zip(axes, metrics):
        values = df[col].dropna()
        sns.histplot(values, bins=40, kde=True, ax=ax, color="#4c72b0")
        ax.set_title(title)
        ax.set_xlabel(xlabel)
        ax.set_ylabel("Count")

    for ax in axes[len(metrics):]:
        ax.axis("off")

    fig.suptitle("Data plausibility summary", y=0.98)
    fig.tight_layout()
    return _save_figure(fig, output_dir, "plausibility_report")


def create_patient_analysis_visual(
    df: pd.DataFrame,
    patient_id,
    mutations=None,
    output_dir: str | Path = ".",
):
    id_col = _resolve_patient_col(df)
    if id_col is None:
        fig, ax = plt.subplots(figsize=(6, 3))
        ax.text(0.5, 0.5, "No patient_id column available", ha="center", va="center")
        ax.axis("off")
        return _save_figure(fig, output_dir, f"patient_{patient_id}_summary")

    patient_df = df[df[id_col] == patient_id]
    others_df = df[df[id_col] != patient_id]
    if patient_df.empty:
        fig, ax = plt.subplots(figsize=(6, 3))
        ax.text(0.5, 0.5, f"No data for patient {patient_id}", ha="center", va="center")
        ax.axis("off")
        return _save_figure(fig, output_dir, f"patient_{patient_id}_summary")

    candidates = [
        ("D_mean", "Diffusion coefficient", "D (um^2/s)"),
        ("avgSL_mean", "Average step length", "Step length (um)"),
        ("avgMSD_mean", "Average MSD", "MSD (um^2)"),
        ("n_tracks", "Tracks per ROI", "Count"),
        ("perc_CD_mean", "Confined fraction", "Fraction"),
        ("FractionSlow_mean", "Slow fraction", "Fraction"),
    ]
    metrics = _pick_metrics(df, candidates, max_items=4)

    if not metrics:
        fig, ax = plt.subplots(figsize=(6, 3))
        ax.text(0.5, 0.5, "No metrics available", ha="center", va="center")
        ax.axis("off")
        return _save_figure(fig, output_dir, f"patient_{patient_id}_summary")

    rows = int(np.ceil(len(metrics) / 2))
    fig, axes = plt.subplots(rows, 2, figsize=(12, 4 * rows))
    axes = np.atleast_1d(axes).ravel()

    for ax, (col, title, xlabel) in zip(axes, metrics):
        plot_df = pd.concat([
            patient_df[[col]].assign(group=f"Patient {patient_id}"),
            others_df[[col]].assign(group="Others"),
        ], ignore_index=True).dropna()
        sns.boxplot(data=plot_df, x="group", y=col, ax=ax, showfliers=False, palette=["#4c72b0", "#c44e52"])
        ax.set_title(title)
        ax.set_xlabel("")
        ax.set_ylabel(xlabel)

    for ax in axes[len(metrics):]:
        ax.axis("off")

    mutation_label = ", ".join(mutations) if mutations else "No mutations listed"
    fig.suptitle(f"Patient {patient_id} summary\n{mutation_label}", y=0.98)
    fig.tight_layout()
    return _save_figure(fig, output_dir, f"patient_{patient_id}_summary")


def create_mutation_comparison_visual(comparison_results: dict, output_dir: str | Path = "."):
    if not comparison_results:
        fig, ax = plt.subplots(figsize=(6, 3))
        ax.text(0.5, 0.5, "No mutation comparison data", ha="center", va="center")
        ax.axis("off")
        return _save_figure(fig, output_dir, "mutation_comparison_summary")

    priority_metrics = ["D_mean", "avgSL_mean", "perc_CD_mean", "FractionSlow_mean", "n_tracks"]
    mutations = list(comparison_results.keys())[:4]
    rows = int(np.ceil(len(mutations) / 2))
    fig, axes = plt.subplots(rows, 2, figsize=(12, 4 * rows))
    axes = np.atleast_1d(axes).ravel()

    for ax, mutation in zip(axes, mutations):
        data = comparison_results.get(mutation, {})
        metrics = data.get("metrics_comparison", {})
        if not metrics:
            ax.text(0.5, 0.5, f"No metrics for {mutation}", ha="center", va="center")
            ax.axis("off")
            continue

        metric = next((m for m in priority_metrics if m in metrics), next(iter(metrics.keys())))
        patient_values = metrics[metric].get("patient_values", {})
        if not patient_values:
            ax.text(0.5, 0.5, f"No values for {mutation}", ha="center", va="center")
            ax.axis("off")
            continue

        patients = list(patient_values.keys())
        means = [patient_values[p]["mean"] for p in patients]
        stds = [patient_values[p]["std"] for p in patients]
        x = np.arange(len(patients))
        ax.bar(x, means, yerr=stds, color="#4c72b0", alpha=0.8, capsize=4)
        ax.set_xticks(x)
        ax.set_xticklabels(patients, rotation=45, ha="right")
        ax.set_title(f"{mutation} – {metric}")
        ax.set_ylabel(metric)

    for ax in axes[len(mutations):]:
        ax.axis("off")

    fig.suptitle("Shared mutation comparison summary", y=0.98)
    fig.tight_layout()
    return _save_figure(fig, output_dir, "mutation_comparison_summary")

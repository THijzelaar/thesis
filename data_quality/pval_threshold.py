"""
P-value Threshold Track Analysis
=================================
Split tracks into high-pval (>0.5, high-confidence fits) and
low-pval (≤0.5, low-confidence fits) groups and compare their
raw-track and fingerprint properties. Assesses whether healthy
cells have fewer high-pval (high-confidence) tracks.

Usage::

    cd results/feature_analysis
    python pval_threshold.py
"""

import sys
import warnings
from pathlib import Path
from typing import List, Tuple

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import mannwhitneyu, chi2_contingency

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from utils import (
    FP_NAMES, RECEPTORS, UNTREATED_PATIENTS, HEALTHY_SAMPLES,
    setup_plot_style, FONT_SIZES, DEFAULT_SAVE_DPI,
    load_track_fingerprints,
    leukemia_split_results, output_pval_threshold,
)

warnings.filterwarnings("ignore")

BASE_RESULTS = leukemia_split_results()
OUTPUT_BASE = output_pval_threshold()

PVAL_THRESHOLD = 0.5


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def split_by_pval(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
    high = df[df["pval"] > PVAL_THRESHOLD]
    low = df[df["pval"] <= PVAL_THRESHOLD]
    return low, high


def fraction_high_pval_per_patient(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for pid in sorted(df["patient_id"].unique()):
        sub = df[df["patient_id"] == pid]
        n_high = (sub["pval"] > PVAL_THRESHOLD).sum()
        rows.append({
            "patient": pid,
            "n_tracks": len(sub),
            "n_high_pval": n_high,
            "frac_high": n_high / len(sub) if len(sub) > 0 else 0,
            "type": "Healthy" if pid in HEALTHY_SAMPLES else "Untreated",
        })
    return pd.DataFrame(rows)


def compare_groups(low: pd.DataFrame, high: pd.DataFrame,
                   feat_cols: List[str]) -> pd.DataFrame:
    rows = []
    for feat in feat_cols:
        a = low[feat].dropna()
        b = high[feat].dropna()
        if len(a) < 5 or len(b) < 5:
            continue
        u, pval = mannwhitneyu(a, b, alternative="two-sided")
        rows.append({
            "feature": feat,
            "median_low": a.median(),
            "median_high": b.median(),
            "U_stat": u,
            "pval": pval,
        })
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Plots
# ---------------------------------------------------------------------------

def plot_fraction_bar(frac_df: pd.DataFrame, receptor: str, out: Path) -> None:
    fig, ax = plt.subplots(figsize=(8, 4))
    palette = {"Healthy": "#2ca02c", "Untreated": "#d62728"}
    sns.barplot(data=frac_df, x="patient", y="frac_high", hue="type",
                palette=palette, dodge=False, ax=ax, edgecolor="black", linewidth=0.5)
    ax.set_ylabel("Fraction high-pval (high-confidence) tracks",
                  fontsize=FONT_SIZES["label"])
    ax.set_title(f"{receptor} – High-pval fraction per patient (high-confidence)",
                 fontsize=FONT_SIZES["title"])
    ax.tick_params(axis="x", rotation=45)
    plt.tight_layout()
    fig.savefig(out / f"{receptor}_pval_fractions.svg", format="svg", dpi=DEFAULT_SAVE_DPI)
    plt.close(fig)


def plot_group_comparison(comp: pd.DataFrame, receptor: str, out: Path) -> None:
    if comp.empty:
        return
    sig = comp[comp["pval"] < 0.05].sort_values("pval").head(15)
    if sig.empty:
        return

    fig, ax = plt.subplots(figsize=(7, 5))
    ax.barh(range(len(sig)), -np.log10(sig["pval"]),
            color="#4c72b0", edgecolor="black", lw=0.4)
    ax.set_yticks(range(len(sig)))
    ax.set_yticklabels(sig["feature"], fontsize=FONT_SIZES["tick"])
    ax.set_xlabel("-log10(p-value)", fontsize=FONT_SIZES["label"])
    ax.axvline(-np.log10(0.05), color="red", ls="--", lw=0.7)
    ax.set_title(f"{receptor} – Features differing by pval group",
                 fontsize=FONT_SIZES["title"])
    plt.tight_layout()
    fig.savefig(out / f"{receptor}_pval_group_features.svg", format="svg", dpi=DEFAULT_SAVE_DPI)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def run_receptor(receptor: str) -> None:
    setup_plot_style("paper")
    out = OUTPUT_BASE / receptor
    out.mkdir(parents=True, exist_ok=True)

    patients = list(UNTREATED_PATIENTS) + list(HEALTHY_SAMPLES)
    df = load_track_fingerprints(BASE_RESULTS / receptor, include_patients=patients)
    if df.empty or "pval" not in df.columns:
        print(f"  {receptor}: no pval data"); return

    feat = [c for c in FP_NAMES if c in df.columns and c != "pval"]
    low, high = split_by_pval(df)

    # Fraction per patient
    frac = fraction_high_pval_per_patient(df)
    frac.to_csv(out / "pval_fractions.csv", index=False)
    plot_fraction_bar(frac, receptor, out)

    # Feature comparison
    comp = compare_groups(low, high, feat)
    comp.to_csv(out / "pval_group_comparison.csv", index=False)
    plot_group_comparison(comp, receptor, out)

    sig = (comp["pval"] < 0.05).sum() if not comp.empty else 0
    print(f"  {receptor}: {len(low)} low-pval, {len(high)} high-pval tracks")
    print(f"  Significant features: {sig}/{len(comp)}")


def main():
    for receptor in RECEPTORS:
        print(f"\n{'='*60}")
        print(f"P-value threshold – {receptor}")
        print(f"{'='*60}")
        run_receptor(receptor)


if __name__ == "__main__":
    main()

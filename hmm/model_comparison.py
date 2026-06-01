"""
HMM Model Comparison (3-state vs 4-state)
===========================================
Compare HMM models with different numbers of states by measuring:
- Prediction accuracy (agreement between cell-line and receptor-specific models)
- AIC scores

Produces a publication-quality side-by-side barplot across receptors.

Usage::

    cd results/hmm
    python model_comparison.py
    python model_comparison.py --summary-csv /path/to/model_comparison_summary.csv
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from utils import (
from thesis.utils.visualization import setup_plot_style, FONT_SIZES
    RECEPTORS, setup_plot_style, FONT_SIZES, DEFAULT_SAVE_DPI,
    output_hmm_accuracy,
)

# Default cross-receptor evaluation data (Cell Lines FLT SPLIT vs Leukemia receptors)
DEFAULT_DATA = {
    "Receptor":      ["FLT",        "TIM",        "Tala",       "Vada"],
    "n3_Accuracy":   [91.85,        78.03,        76.14,        92.77],
    "n3_AIC":        [-99125255.28, -26158830.59, -74423332.77, -28007412.17],
    "n4_Accuracy":   [59.01,        68.87,        79.43,        70.99],
    "n4_AIC":        [-79935548.36, -20729880.05, -60703673.38, -22809972.35],
}


def load_data(summary_csv: Path = None) -> pd.DataFrame:
    """Load comparison data from CSV or use embedded defaults."""
    if summary_csv and summary_csv.exists():
        try:
            return pd.read_csv(summary_csv)
        except (pd.errors.EmptyDataError, pd.errors.ParserError):
            pass
    return pd.DataFrame(DEFAULT_DATA)


def plot_accuracy_aic(df: pd.DataFrame, out: Path) -> None:
    setup_plot_style("paper")

    receptors = df["Receptor"].tolist()
    x = np.arange(len(receptors))
    width = 0.35

    color_n3, color_n4 = "#1f77b4", "#ff7f0e"

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    # --- Accuracy ---
    b1 = ax1.bar(x - width / 2, df["n3_Accuracy"], width, label="3 states",
                 color=color_n3, alpha=0.85, edgecolor="black", linewidth=1.2)
    b2 = ax1.bar(x + width / 2, df["n4_Accuracy"], width, label="4 states",
                 color=color_n4, alpha=0.85, edgecolor="black", linewidth=1.2)
    for bar in b1:
        ax1.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 1,
                 f"{bar.get_height():.1f}%", ha="center", va="bottom", fontsize=FONT_SIZES['annotation'])
    for bar in b2:
        ax1.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 1,
                 f"{bar.get_height():.1f}%", ha="center", va="bottom", fontsize=FONT_SIZES['annotation'])

    ax1.set_ylabel("Prediction accuracy (%)", fontsize=FONT_SIZES["label"])
    ax1.set_title("Accuracy: Cell Lines FLT vs Leukemia receptors",
                  fontsize=FONT_SIZES["subtitle"])
    ax1.set_xticks(x)
    ax1.set_xticklabels(receptors, fontsize=FONT_SIZES["tick"])
    ax1.set_ylim(0, 110)
    ax1.legend(fontsize=FONT_SIZES["legend"])
    ax1.grid(axis="y", alpha=0.25, linestyle="--")

    # --- AIC ---
    ax2.bar(x - width / 2, df["n3_AIC"], width, label="3 states",
            color=color_n3, alpha=0.85, edgecolor="black", linewidth=1.2)
    ax2.bar(x + width / 2, df["n4_AIC"], width, label="4 states",
            color=color_n4, alpha=0.85, edgecolor="black", linewidth=1.2)
    ax2.set_ylabel("AIC score", fontsize=FONT_SIZES["label"])
    ax2.set_title("AIC comparison", fontsize=FONT_SIZES["subtitle"])
    ax2.set_xticks(x)
    ax2.set_xticklabels(receptors, fontsize=FONT_SIZES["tick"])
    ax2.legend(fontsize=FONT_SIZES["legend"])
    ax2.grid(axis="y", alpha=0.25, linestyle="--")

    fig.suptitle("Leukemia cross-receptor model comparison",
                 fontsize=FONT_SIZES["title"], y=1.02)
    plt.tight_layout()
    fig.savefig(out / "accuracy_aic_comparison.svg", dpi=DEFAULT_SAVE_DPI,
                bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="HMM model comparison plot")
    parser.add_argument("--summary-csv", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=None)
    args = parser.parse_args()

    out = args.output_dir or output_hmm_accuracy()
    out.mkdir(parents=True, exist_ok=True)

    print("=" * 60)
    print("HMM MODEL COMPARISON (3-state vs 4-state)")
    print("=" * 60)

    df = load_data(args.summary_csv)
    print(df.to_string(index=False))

    plot_accuracy_aic(df, out)
    print(f"\nPlots saved to {out}")


if __name__ == "__main__":
    main()
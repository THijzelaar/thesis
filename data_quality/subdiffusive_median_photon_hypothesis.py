#!/usr/bin/env python3
"""
Subdiffusive (>0.95) vs median_photon_count hypothesis test.

Hypothesis:
Tracks/fingerprints with strong subdiffusive behavior (subdiffusive > 0.95)
have higher median_photon_count, potentially consistent with brighter clustered
receptors (e.g., lipid-raft trapping).

Runs analysis for:
1) Leukemia pooled across all receptors
2) Leukemia per receptor
3) Pleural pooled
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from scipy.stats import mannwhitneyu

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from utils import RECEPTORS, results_base, output_photon, setup_plot_style, DEFAULT_SAVE_DPI
from utils.config import results_base_pleural

SUBDIFF_THRESHOLD = 0.95
SUBDIFF_CANDIDATES = [
    "perc_SD",
    "subdiffusive_fraction",
    "subdiffusive_probability",
    "subdiffusive_prob",
    "subdiffusive",
]
PHOTON_CANDIDATES = [
    "median_photon_count",
    "photon_median",
    "median_photon",
]


def _pick_column(columns: pd.Index, candidates: List[str]) -> Optional[str]:
    lower_map = {c.lower(): c for c in columns}
    for candidate in candidates:
        if candidate.lower() in lower_map:
            return lower_map[candidate.lower()]
    return None


def _load_fingerprint_bundle(root: Path, source: str, receptor: Optional[str] = None) -> pd.DataFrame:
    if receptor is None:
        base = root
    else:
        base = root / receptor

    if not base.exists():
        return pd.DataFrame()

    rows: List[pd.DataFrame] = []
    for fp in sorted(base.glob("**/*all_tracks_features.csv")):
        try:
            df = pd.read_csv(fp)
        except Exception:
            continue

        subdiff_col = _pick_column(df.columns, SUBDIFF_CANDIDATES)
        photon_col = _pick_column(df.columns, PHOTON_CANDIDATES)
        if subdiff_col is None or photon_col is None:
            continue

        rel = fp.relative_to(base)
        patient_id = rel.parts[0] if len(rel.parts) > 1 else "unknown"

        out = pd.DataFrame({
            "subdiffusive": pd.to_numeric(df[subdiff_col], errors="coerce"),
            "median_photon_count": pd.to_numeric(df[photon_col], errors="coerce"),
        })
        out["source"] = source
        out["receptor"] = receptor if receptor is not None else "PLD1"
        out["patient_id"] = patient_id
        rows.append(out)

    if not rows:
        return pd.DataFrame()

    bundle = pd.concat(rows, ignore_index=True)
    bundle = bundle.replace([np.inf, -np.inf], np.nan).dropna(subset=["subdiffusive", "median_photon_count"])
    return bundle


def _run_one_sided_test(df: pd.DataFrame, label: str) -> Dict[str, object]:
    high = df.loc[df["subdiffusive"] > SUBDIFF_THRESHOLD, "median_photon_count"].values
    low = df.loc[df["subdiffusive"] <= SUBDIFF_THRESHOLD, "median_photon_count"].values

    result = {
        "group": label,
        "n_total": int(len(df)),
        "n_high_subdiff": int(len(high)),
        "n_other": int(len(low)),
        "median_high_subdiff": float(np.median(high)) if len(high) else np.nan,
        "median_other": float(np.median(low)) if len(low) else np.nan,
        "mean_high_subdiff": float(np.mean(high)) if len(high) else np.nan,
        "mean_other": float(np.mean(low)) if len(low) else np.nan,
    }

    if len(high) >= 3 and len(low) >= 3:
        u_stat, p_greater = mannwhitneyu(high, low, alternative="greater")
        _, p_two_sided = mannwhitneyu(high, low, alternative="two-sided")
        result["mannwhitney_u"] = float(u_stat)
        result["p_one_sided_greater"] = float(p_greater)
        result["p_two_sided"] = float(p_two_sided)
        result["significant_one_sided_0_05"] = bool(p_greater < 0.05)
    else:
        result["mannwhitney_u"] = np.nan
        result["p_one_sided_greater"] = np.nan
        result["p_two_sided"] = np.nan
        result["significant_one_sided_0_05"] = False

    return result


def _save_group_plot(df: pd.DataFrame, out_file: Path, title: str) -> None:
    if df.empty:
        return

    plot_df = df.copy()
    plot_df["class"] = np.where(plot_df["subdiffusive"] > SUBDIFF_THRESHOLD, ">0.95 subdiffusive", "<=0.95")

    fig, ax = plt.subplots(figsize=(8, 6))
    bp = sns.boxplot(
        data=plot_df,
        x="class",
        y="median_photon_count",
        order=["<=0.95", ">0.95 subdiffusive"],
        ax=ax,
    )
    sp = sns.stripplot(
        data=plot_df.sample(min(len(plot_df), 8000), random_state=42),
        x="class",
        y="median_photon_count",
        order=["<=0.95", ">0.95 subdiffusive"],
        alpha=0.25,
        size=2,
        color="black",
        ax=ax,
    )

    # Rasterize the large scatter/strip layer to keep SVG file size small
    sp.set_rasterized(True)

    # Rasterize boxplot patch artists (helps when many elements exist)
    for artist in bp.artists:
        artist.set_rasterized(True)

    ax.set_xlabel("Subdiffusive class")
    ax.set_ylabel("median_photon_count")
    ax.set_title(title)
    plt.tight_layout()
    fig.savefig(out_file, dpi=DEFAULT_SAVE_DPI, bbox_inches="tight")
    plt.close(fig)


def main() -> int:
    setup_plot_style("paper")

    out_dir = output_photon() / "subdiffusive_median_photon_hypothesis"
    out_dir.mkdir(parents=True, exist_ok=True)

    leukemia_root = results_base()
    pleural_root = results_base_pleural()

    leukemia_frames: List[pd.DataFrame] = []
    receptor_results: List[Dict[str, object]] = []

    for receptor in RECEPTORS:
        df_r = _load_fingerprint_bundle(leukemia_root, source="Leukemia", receptor=receptor)
        if df_r.empty:
            continue
        leukemia_frames.append(df_r)
        receptor_results.append(_run_one_sided_test(df_r, f"Leukemia_{receptor}"))

    leukemia_all = pd.concat(leukemia_frames, ignore_index=True) if leukemia_frames else pd.DataFrame()
    pleural_all = _load_fingerprint_bundle(pleural_root, source="Pleural", receptor=None)

    summary_rows: List[Dict[str, object]] = []
    if not leukemia_all.empty:
        summary_rows.append(_run_one_sided_test(leukemia_all, "Leukemia_all_receptors"))
    summary_rows.extend(receptor_results)
    if not pleural_all.empty:
        summary_rows.append(_run_one_sided_test(pleural_all, "Pleural_all"))

    if not summary_rows:
        print("[ERROR] No valid data found with both subdiffusive and median_photon_count columns.")
        return 1

    summary_df = pd.DataFrame(summary_rows)
    summary_df.to_csv(out_dir / "subdiffusive_photon_hypothesis_summary.csv", index=False)

    if not leukemia_all.empty:
        _save_group_plot(
            leukemia_all,
            out_dir / "leukemia_all_subdiffusive_vs_photon.svg",
            "Leukemia: median_photon_count by subdiffusive class",
        )
    if not pleural_all.empty:
        _save_group_plot(
            pleural_all,
            out_dir / "pleural_subdiffusive_vs_photon.svg",
            "Pleural: median_photon_count by subdiffusive class",
        )

    print("\nSubdiffusive photon hypothesis summary")
    print("=" * 80)
    print(summary_df.to_string(index=False))
    print(f"\nSaved outputs in: {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""UMAP Track Selector
=====================

Loads combined track fingerprint data, computes a UMAP embedding, allows the
user to interactively select a rectangular region of the embedding, and runs
downstream analyses adapted from the pattern-based aggregate detection
pipeline. The pattern-based analyses are applied to the selected tracks (or
the full dataset) without any thresholding logic — the selection itself is
treated as the "positive" group and the rest as the reference.

Key changes made:
    - Integrates pattern-based analyses but adapted to operate on the selected
    tracks (no thresholding or p95/p99 logic in this file).
    - Adds an option to re-run analyses without recomputing UMAP (useful when
    tweaking downstream steps after an initial selection).

Usage: run as a script or import `UMAPTrackSelector` and call `run()` with
`recompute_umap=False` to skip UMAP recomputation.
"""

from pathlib import Path
from typing import Optional, Dict
import importlib.util
import sys
import numpy as np
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt
from utils import setup_plot_style
setup_plot_style('paper')
from matplotlib.widgets import RectangleSelector
from sklearn.preprocessing import StandardScaler
from umap import UMAP
from scipy import stats
import re
from thesis.utils.visualization import setup_plot_style, FONT_SIZES

# Use a GUI backend compatible with interactive pop-out windows when possible
try:
    matplotlib.use('TkAgg')
except Exception:
    # fallback to default if TkAgg not available in environment
    pass


def cohen_d(x, y):
    """Compute Cohen's d for two independent samples.

    Returns np.nan if either group is too small.
    """
    x = np.asarray(x)
    y = np.asarray(y)
    nx = len(x)
    ny = len(y)
    if nx < 2 or ny < 2:
        return np.nan
    dof = nx + ny - 2
    sx = x.std(ddof=1)
    sy = y.std(ddof=1)
    pooled_sd = np.sqrt(((nx - 1) * sx ** 2 + (ny - 1) * sy ** 2) / dof)
    if pooled_sd == 0:
        return 0.0
    return (x.mean() - y.mean()) / pooled_sd


class UMAPTrackSelector:
    def __init__(self, base_folder: str):
        self.base_folder = Path(base_folder)
        self.data: Optional[pd.DataFrame] = None
        self.umap_embedding: Optional[np.ndarray] = None
        self.selected_indices: Optional[np.ndarray] = None
        self.feature_cols = None
        self.fig = None
        self.ax = None
        # If True, try to reuse a saved selection CSV instead of interactive selection
        self.use_saved_selection = False
        # Default results folder
        self.default_results_root = Path(r"C:\Users\20203080\OneDrive - TU Eindhoven\Documents\Uni\Thesis\Results")

    def load_data(self):
        """Load all fingerprint / track data using the repository's loader.

        This tries to import `cetuximab_egf_umap_analysis.py` from the same
        folder as this file and call `load_all_tracks_data()` to obtain a
        concatenated DataFrame. If that loader is not present, the function
        will try to load any CSV files under the base folder as a fallback.
        """
        print("Loading data...")
        loader_path = Path(__file__).parent / 'cetuximab_egf_umap_analysis.py'
        df_all = None
        # Will be set if the project loader returns explicit feature column names
        loader_feature_cols = None
        if loader_path.exists():
            try:
                spec = importlib.util.spec_from_file_location('cetux_loader', str(loader_path))
                mod = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(mod)

                if hasattr(mod, 'load_all_tracks_data'):
                    # Try to load data for all detected cell line subfolders under base_folder
                    potential_cell_lines = [d.name for d in Path(self.base_folder).iterdir() if d.is_dir() and not d.name.startswith('.') and not d.name.startswith('UMAP')]
                    print(f'Detected cell line subfolders under base folder: {potential_cell_lines}')
                    if len(potential_cell_lines) == 1:
                        print('Warning: only one cell line folder detected - verify the base_folder path or folder naming if you expect more')
                    if not potential_cell_lines:
                        # Fall back to loader auto-detection
                        try:
                            result = mod.load_all_tracks_data(self.base_folder)
                            if isinstance(result, pd.DataFrame):
                                df_all = result
                                loader_feature_cols = None
                            elif isinstance(result, (tuple, list)) and len(result) >= 1 and isinstance(result[0], pd.DataFrame):
                                df_all = result[0]
                                loader_feature_cols = result[1] if len(result) > 1 else None
                            else:
                                print('Loader returned unexpected type during auto-detect; will fall back to CSV loader')
                                df_all = None
                        except Exception as e:
                            print(f'Loader auto-detect failed: {e}; falling back to CSV loader')
                    else:
                        dfs = []
                        loader_feats = []
                        for cl in sorted(potential_cell_lines):
                            try:
                                res = mod.load_all_tracks_data(self.base_folder, cell_line=cl)
                                if isinstance(res, pd.DataFrame):
                                    df_cl = res
                                    feats = None
                                elif isinstance(res, (tuple, list)) and len(res) >= 1 and isinstance(res[0], pd.DataFrame):
                                    df_cl = res[0]
                                    feats = res[1] if len(res) > 1 else None
                                else:
                                    print(f'  Skipping cell line {cl}: loader returned unexpected type')
                                    continue
                                dfs.append(df_cl)
                                if feats:
                                    loader_feats.append(tuple(feats))
                            except Exception as e:
                                print(f'  Warning: loader failed for cell line {cl}: {e}')
                                continue
                        if dfs:
                            df_all = pd.concat(dfs, ignore_index=True)
                            # If loader-provided feature lists were consistent, keep them
                            if loader_feats and all(x == loader_feats[0] for x in loader_feats):
                                loader_feature_cols = list(loader_feats[0])
                            else:
                                loader_feature_cols = None
                        else:
                            df_all = None
                else:
                    print('Loader found but does not expose load_all_tracks_data(); falling back to CSV loader')
            except Exception as e:
                print(f'Failed to import loader: {e}; falling back to CSV loader')

        if df_all is None:
            # Fallback: attempt to read CSV files found under base_folder
            csvs = list(self.base_folder.rglob('*.csv'))
            if not csvs:
                raise FileNotFoundError(f'No loader available and no CSV files found under {self.base_folder}')
            frames = []
            for p in sorted(csvs):
                try:
                    frames.append(pd.read_csv(p))
                except Exception:
                    continue
            if not frames:
                raise ValueError('Found CSV files but none could be read as dataframes')
            df_all = pd.concat(frames, ignore_index=True)

        # Determine feature columns: prefer loader-provided features if available
        if loader_feature_cols is not None:
            feature_candidates = [c for c in loader_feature_cols if c in df_all.columns]
        else:
            numeric = df_all.select_dtypes(include=[np.number]).columns.tolist()
            exclude = {'umap_1', 'umap_2', 'is_selected', 'aggregate_likelihood'}
            feature_candidates = [c for c in numeric if c not in exclude]

        if not feature_candidates:
            raise ValueError('No numeric features detected in loaded data')

        # Remove columns with zero variance
        variances = df_all[feature_candidates].var(axis=0, ddof=0)
        nonzero = variances[variances > 0].index.tolist()
        if not nonzero:
            raise ValueError('No non-zero-variance numeric features available')

        # Basic imputation
        df_all[nonzero] = df_all[nonzero].apply(lambda s: s.fillna(s.median()))
        df_all = df_all.dropna(subset=nonzero)
        df_all = df_all[~np.isinf(df_all[nonzero]).any(axis=1)]

        self.feature_cols = sorted(list(nonzero))
        self.data = df_all.reset_index(drop=True)
        print(f'Loaded combined data: {len(self.data):,} tracks; features used: {len(self.feature_cols)}')

    def generate_umap(self):
        """Compute UMAP embedding from the currently loaded data and attach
        columns `umap_1` and `umap_2` to `self.data`.
        """
        if self.data is None:
            raise ValueError('No data loaded. Call load_data() first.')

        print('Generating UMAP embedding...')
        feature_cols = list(self.feature_cols or [])
       

        df_clean = self.data[feature_cols].copy()
        df_clean = df_clean.dropna()
        df_clean = df_clean[~np.isinf(df_clean).any(axis=1)]

        if df_clean.shape[0] == 0:
            raise ValueError('No rows available after feature cleaning for UMAP')

        X = df_clean.values
        scaler = StandardScaler()
        Xs = scaler.fit_transform(X)

        reducer = UMAP(n_neighbors=15, min_dist=0.1, n_components=2, random_state=42, n_jobs=-1, verbose=False)
        coords = reducer.fit_transform(Xs)

        # Keep the subset indices consistent with the original dataframe
        df_clean = df_clean.reset_index()
        self.umap_embedding = coords

        # Attach to full dataframe by index
        # Create umap columns filled with NaN then set values for the retained rows
        self.data['umap_1'] = np.nan
        self.data['umap_2'] = np.nan
        self.data.loc[df_clean['index'], 'umap_1'] = coords[:, 0]
        self.data.loc[df_clean['index'], 'umap_2'] = coords[:, 1]

        print(f'UMAP computed for {coords.shape[0]} tracks')

    def plot_umap(self, block=True):
        """Display interactive UMAP and let the user select a rectangular region.

        Sets `self.selected_indices` to a boolean numpy array matching `self.data`.
        """
        if self.data is None or 'umap_1' not in self.data.columns:
            raise ValueError('UMAP coordinates not present; run generate_umap() first')

        print('Opening UMAP plot for interactive selection...')
        self.fig, self.ax = plt.subplots(figsize=(8, 6))
        self.ax.scatter(self.data['umap_1'], self.data['umap_2'], s=10, alpha=0.7, c='gray')
        self.ax.set_title('UMAP - Draw rectangle to select tracks')
        self.ax.set_xlabel('UMAP 1')
        self.ax.set_ylabel('UMAP 2')

        def onselect(eclick, erelease):
            x_min, x_max = sorted([eclick.xdata, erelease.xdata])
            y_min, y_max = sorted([eclick.ydata, erelease.ydata])
            mask = (
                (self.data['umap_1'] >= x_min) &
                (self.data['umap_1'] <= x_max) &
                (self.data['umap_2'] >= y_min) &
                (self.data['umap_2'] <= y_max)
            ).values
            self.selected_indices = mask

            # redraw with selection highlighted (remove previous collections safely)
            for coll in list(self.ax.collections):
                try:
                    coll.remove()
                except Exception:
                    pass
            self.ax.scatter(self.data['umap_1'], self.data['umap_2'], s=10, alpha=0.2, c='gray')
            if mask.any():
                self.ax.scatter(self.data.loc[mask, 'umap_1'], self.data.loc[mask, 'umap_2'], s=20, alpha=0.9, c='red')
            self.fig.canvas.draw_idle()
            print(f'Selected {mask.sum()} tracks')

        rect = RectangleSelector(self.ax, onselect, useblit=False, button=[1], interactive=True)
        try:
            rect.set_active(True)
        except Exception:
            pass

        plt.show(block=block)

    def analyze_selected_tracks(self, results_dir: Optional[Path] = None):
        """Run numeric comparisons and downstream analyses on the current
        selection. If `results_dir` not provided uses default results folder.
        """
        if self.selected_indices is None or not np.any(self.selected_indices):
            print('No tracks selected - please select tracks in the UMAP first')
            return

        mask = np.asarray(self.selected_indices, dtype=bool)
        # Mark selected rows in the main dataframe early so downstream
        # extended analyses that reference 'is_selected' (per-cell-line
        # comparisons, group filters, etc.) do not raise KeyError.
        self.data['is_selected'] = False
        try:
            self.data.loc[mask, 'is_selected'] = True
        except Exception:
            # In case mask length mismatches, fall back to safe assignment
            self.data['is_selected'] = np.where(mask, True, False)
        sel_df = self.data.loc[mask].copy()
        other_df = self.data.loc[~mask].copy()

        # Filter other_df to tracks with perc_ND > 0.9 as requested
        if 'perc_ND' in other_df.columns:
            try:
                other_df = other_df[pd.to_numeric(other_df['perc_ND'], errors='coerce') > 0.9].copy()
                print(f'Filtered other_df to perc_ND>0.9: remaining={len(other_df)}')
            except Exception:
                print('Warning: failed to filter other_df by perc_ND; proceeding without filter')
        else:
            print("Warning: 'perc_ND' column not present; other_df not filtered by perc_ND")

        # If aggregates only exist in channel 'c1', restrict analyses to c1
        if 'channel' in self.data.columns:
            try:
                # Diagnostic: show channel distribution before filtering
                try:
                    print('Selected tracks - channel counts:')
                    print(sel_df['channel'].value_counts(dropna=False).to_dict())
                except Exception:
                    pass
                try:
                    print('Other tracks - channel counts:')
                    print(other_df['channel'].value_counts(dropna=False).to_dict())
                except Exception:
                    pass

                # Normalize channel values to handle variants like 'C1', 'c_1', '1', 'Ch1'
                def _norm_channel(ser):
                    return ser.fillna('').astype(str).str.lower().str.replace(r'[^a-z0-9]', '', regex=True)

                sel_norm = _norm_channel(sel_df['channel'])
                other_norm = _norm_channel(other_df['channel'])

                accepted = {'c1', '1', 'ch1', 'channel1'}
                sel_mask = sel_norm.isin(accepted)
                other_mask = other_norm.isin(accepted)

                sel_c1 = sel_df.loc[sel_mask].copy()
                other_c1 = other_df.loc[other_mask].copy()
                print(f"Filtering analyses to channel 'c1' (normalized): selected_c1={len(sel_c1)}, other_c1={len(other_c1)}")
                sel_df = sel_c1
                other_df = other_c1
            except Exception as e:
                print(f"Warning: failed to filter by channel 'c1': {e}")

        if sel_df.empty:
            print("No selected tracks remain in channel 'c1' after filtering - skipping analyses")
            return

        print('Analyzing selected tracks vs rest...')
        rows = []
        for feat in self.feature_cols:
            x = sel_df[feat].dropna().values
            y = other_df[feat].dropna().values
            if len(x) < 2 or len(y) < 2:
                continue
            d = cohen_d(x, y)
            try:
                mw_p = stats.mannwhitneyu(x, y, alternative='two-sided').pvalue
            except Exception:
                mw_p = np.nan
            rows.append({
                'feature': feat,
                'n_selected': len(x),
                'n_other': len(y),
                'mean_selected': float(np.mean(x)),
                'mean_other': float(np.mean(y)),
                'median_selected': float(np.median(x)),
                'median_other': float(np.median(y)),
                'cohens_d': float(d) if not np.isnan(d) else np.nan,
                'mannwhitney_p': float(mw_p) if not np.isnan(mw_p) else np.nan,
                'mean_diff': float(np.mean(x) - np.mean(y))
            })

        stats_df = pd.DataFrame(rows)
        if not stats_df.empty:
            stats_df = stats_df.sort_values(by='cohens_d', key=lambda s: s.abs(), ascending=False)

        results_dir = Path(results_dir) if results_dir is not None else (self.default_results_root / 'umap_selector_results')
        results_dir.mkdir(parents=True, exist_ok=True)
        out_csv = results_dir / 'umap_selection_stats.csv'
        stats_df.to_csv(out_csv, index=False)
        print(f'Saved selection stats to: {out_csv}')

        # --- Extended analysis: descriptive stats, volcano plot and top-feature boxplots ---
        try:
            # Add descriptive statistics per feature
            desc_rows = []
            for feat in self.feature_cols:
                if feat not in self.data.columns:
                    continue
                x = sel_df[feat].dropna().values
                y = other_df[feat].dropna().values
                if len(x) == 0 and len(y) == 0:
                    continue
                desc_rows.append({
                    'feature': feat,
                    'n_selected': len(x),
                    'n_other': len(y),
                    'mean_selected': float(np.mean(x)) if len(x)>0 else np.nan,
                    'mean_other': float(np.mean(y)) if len(y)>0 else np.nan,
                    'std_selected': float(np.std(x, ddof=1)) if len(x)>1 else np.nan,
                    'std_other': float(np.std(y, ddof=1)) if len(y)>1 else np.nan,
                    'median_selected': float(np.median(x)) if len(x)>0 else np.nan,
                    'median_other': float(np.median(y)) if len(y)>0 else np.nan,
                    'iqr_selected': float(np.subtract(*np.percentile(x, [75,25]))) if len(x)>0 else np.nan,
                    'iqr_other': float(np.subtract(*np.percentile(y, [75,25]))) if len(y)>0 else np.nan,
                })

            desc_df = pd.DataFrame(desc_rows)
            out_desc = results_dir / 'umap_selection_descriptive_stats.csv'
            desc_df.to_csv(out_desc, index=False)
            print(f'Saved descriptive feature stats to: {out_desc}')

            # Volcano-style plot: effect size (Cohen's d) vs -log10(p)
            if not stats_df.empty and 'mannwhitney_p' in stats_df.columns:
                vdf = stats_df.copy()
                vdf['neg_log_p'] = -np.log10(vdf['mannwhitney_p'].replace(0, np.nan)).replace([np.inf, -np.inf], np.nan).fillna(0.0)
                fig, ax = plt.subplots(figsize=(6, 5))
                ax.scatter(vdf['cohens_d'], vdf['neg_log_p'], s=30, alpha=0.7)
                # label top features by absolute effect
                top_feats = vdf.reindex(vdf['cohens_d'].abs().sort_values(ascending=False).index).head(10)
                for _, r in top_feats.iterrows():
                    ax.text(r['cohens_d'], r['neg_log_p'], r['feature'], fontsize=FONT_SIZES['annotation'])
                ax.set_xlabel("Cohen's d")
                ax.set_ylabel('-log10(Mann-Whitney p)')
                ax.set_title('Effect size vs significance (selected vs rest)')
                out_volcano = results_dir / 'volcano_selected_vs_rest.png'
                fig.tight_layout()
                fig.savefig(out_volcano, dpi=150, bbox_inches='tight')
                plt.close(fig)
                print(f'Saved volcano plot to: {out_volcano}')

            # Boxplots / violin plots for top features
            try:
                if not stats_df.empty:
                    top = stats_df.reindex(stats_df['cohens_d'].abs().sort_values(ascending=False).index).head(6)['feature'].tolist()
                    if top:
                        n = len(top)
                        fig, axes = plt.subplots(n, 1, figsize=(6, 3 * n))
                        if n == 1:
                            axes = [axes]
                        for ax, feat in zip(axes, top):
                            data_sel = sel_df[feat].dropna()
                            data_other = other_df[feat].dropna()
                            parts = ax.boxplot([data_other, data_sel], labels=['other', 'selected'], patch_artist=True)
                            ax.set_title(feat)
                        out_box = results_dir / 'top_features_boxplots.png'
                        fig.tight_layout()
                        fig.savefig(out_box, dpi=150, bbox_inches='tight')
                        plt.close(fig)
                        print(f'Saved boxplots for top features to: {out_box}')
            except Exception as e:
                print(f'  Warning: failed to create top-feature boxplots: {e}')

                # Save boxplots for every metric into a folder
                try:
                    box_dir = Path(results_dir) / 'all_metrics_boxplots'
                    box_dir.mkdir(parents=True, exist_ok=True)
                    for feat in [f for f in self.feature_cols if f in self.data.columns]:
                        try:
                            data_sel = sel_df[feat].dropna()
                            data_other = other_df[feat].dropna()
                            if data_sel.empty and data_other.empty:
                                continue
                            fig, ax = plt.subplots(figsize=(6, 4))
                            parts = ax.boxplot([data_other, data_sel], labels=['other', 'selected'], patch_artist=True)
                            ax.set_title(feat)
                            outp = box_dir / f'{feat}_boxplot.png'
                            fig.tight_layout()
                            fig.savefig(outp, dpi=140, bbox_inches='tight')
                            plt.close(fig)
                        except Exception:
                            # skip problematic features silently
                            continue
                    print(f'Saved per-metric boxplots to: {box_dir}')
                except Exception as e:
                    print(f'  Warning: failed to save per-metric boxplots: {e}')
            # Per-feature individual histograms (selected vs other), each class peak-normalized to 1
            try:
                # Save a boxplot for every metric (selected vs other)
                try:
                    self.save_all_metrics_boxplots(sel_df, other_df, results_dir)
                except Exception as e:
                    print(f'  Warning: failed to save all-metrics boxplots: {e}')

                hist_dir = Path(results_dir) / 'feature_histograms_individual'
                hist_dir.mkdir(parents=True, exist_ok=True)
                for feat in [f for f in self.feature_cols if f in self.data.columns]:
                    data_sel = sel_df[feat].dropna()
                    data_other = other_df[feat].dropna()
                    if data_sel.empty and data_other.empty:
                        continue
                    combined = pd.concat([data_other, data_sel])
                    vmin, vmax = combined.min(), combined.max()
                    if pd.isna(vmin) or pd.isna(vmax) or vmin == vmax:
                        # skip degenerate
                        continue
                    bins = np.linspace(vmin, vmax, 61)
                    other_counts, _ = np.histogram(data_other, bins=bins)
                    sel_counts, _ = np.histogram(data_sel, bins=bins)
                    # peak-normalize each class independently
                    other_scale = other_counts.max() if other_counts.max() > 0 else 1
                    sel_scale = sel_counts.max() if sel_counts.max() > 0 else 1
                    other_vals = other_counts.astype(float) / other_scale
                    sel_vals = sel_counts.astype(float) / sel_scale
                    bin_centers = (bins[:-1] + bins[1:]) / 2

                    # Create a two-panel subplot: left = peak-normalized (current), right = raw counts (both classes)
                    fig, axs = plt.subplots(1, 2, figsize=(12, 4))
                    ax_norm, ax_raw = axs[0], axs[1]

                    # Left: peak-normalized per-class (each scaled so peak==1)
                    if other_counts.sum() > 0:
                        ax_norm.fill_between(bin_centers, other_vals, step='mid', color='gray', alpha=0.6, label='other (peak=1)')
                    if sel_counts.sum() > 0:
                        ax_norm.fill_between(bin_centers, sel_vals, step='mid', color='red', alpha=0.6, label='selected (peak=1)')
                    ax_norm.set_title(f'{feat} - Selected vs Other (peak-normalized)')
                    ax_norm.set_xlabel(feat)
                    ax_norm.set_ylabel('Relative (peak=1)')
                    ax_norm.set_ylim(0, 1.05)
                    ax_norm.legend(fontsize=FONT_SIZES['annotation'])

                    # Right: raw counts for both classes using same bins
                    width = bins[1] - bins[0]
                    # Use step-filled histograms for clarity; align to bin centers
                    if other_counts.sum() > 0:
                        ax_raw.bar(bin_centers, other_counts, width=width, align='center', color='gray', alpha=0.4, label='other (counts)')
                    if sel_counts.sum() > 0:
                        ax_raw.bar(bin_centers, sel_counts, width=width, align='center', color='red', alpha=0.4, label='selected (counts)')
                    ax_raw.set_title(f'{feat} - Selected vs Other (raw counts)')
                    ax_raw.set_xlabel(feat)
                    ax_raw.set_ylabel('Counts')
                    ax_raw.legend(fontsize=FONT_SIZES['annotation'])

                    out = hist_dir / f'{feat}_hist_selected_vs_other.png'
                    fig.tight_layout()
                    fig.savefig(out, dpi=150, bbox_inches='tight')
                    plt.close(fig)
                print(f'Saved individual feature histograms to: {hist_dir}')
            except Exception as e:
                print(f'  Warning: failed to create individual feature histograms: {e}')

            # Per-cell-line feature comparisons (if available)
            if 'cell_line' in self.data.columns:
                per_cl_rows = []
                for cl, g in self.data.groupby('cell_line'):
                        # Use selected rows from this cell line, and compare to other_df
                        g_sel = g[g['is_selected'] == True]
                        # other_df was pre-filtered for perc_ND>0.9; restrict to this cell line
                        g_other = other_df[other_df.get('cell_line') == cl]
                        for feat in self.feature_cols:
                            if feat not in g.columns:
                                continue
                            x = g_sel[feat].dropna().values
                            y = g_other[feat].dropna().values
                            if len(x) < 1 or len(y) < 1:
                                continue
                            d = cohen_d(x, y)
                            try:
                                p = stats.mannwhitneyu(x, y, alternative='two-sided').pvalue
                            except Exception:
                                p = np.nan
                            per_cl_rows.append({'cell_line': cl, 'feature': feat, 'n_selected': len(x), 'n_other': len(y), 'cohens_d': float(d) if not np.isnan(d) else np.nan, 'mannwhitney_p': float(p) if not np.isnan(p) else np.nan})

                per_cl_df = pd.DataFrame(per_cl_rows)
                if not per_cl_df.empty:
                    out_cl = results_dir / 'per_cell_line_feature_diffs.csv'
                    per_cl_df.to_csv(out_cl, index=False)
                    print(f'Saved per-cell-line feature differences to: {out_cl}')
        except Exception as e:
            print(f'Warning: extended selection analyses failed: {e}')

    # 'is_selected' already marked earlier before analyses

        # Save selection list and some summary plots
        try:
            self.save_selected_tracks(results_dir)
            self.plot_selection_umap_combined(results_dir)
            self.plot_selection_umap_per_cell_line(results_dir)
            # Ensure concentration column exists before per-concentration plotting
            try:
                self._ensure_concentration()
            except Exception as e:
                print(f'Warning: failed to ensure concentration before per-concentration UMAPs: {e}')
            # Per-concentration UMAPs: one plot per numeric concentration value
            try:
                self.plot_selection_umap_per_concentration(results_dir)
            except Exception as e:
                print(f'Warning: per-concentration UMAP plotting failed: {e}')
            # Also create per-concentration UMAPs colored by channel (c1 vs c0/other)
            try:
                self.plot_umap_concentration_by_channel(results_dir)
            except Exception as e:
                print(f'Warning: per-concentration UMAPs colored by channel failed: {e}')
            self.plot_feature_histograms_selection(results_dir)
            self.per_cell_line_selection_summary(results_dir)
            # Create example grids of individual tracks for selected vs other
            try:
                self.plot_examples_selected_vs_rest(results_dir, n_each=25)
            except Exception as e:
                print(f'Warning: failed to create example grids: {e}')
            # concentration-based summaries and plots
            try:
                self._ensure_concentration()
                self.create_concentration_summaries(results_dir)
                try:
                    # Save per-concentration per-channel distributions (whole dataset, ignore selection)
                    self.save_concentration_channel_distributions(results_dir)
                except Exception as e:
                    print(f'Warning: failed to save concentration-channel distributions: {e}')
                try:
                    # Per-metric comparison across concentrations (one plot per metric)
                    self.save_metrics_concentration_channel_comparison(results_dir)
                except Exception as e:
                    print(f'Warning: failed to save per-metric concentration-channel comparisons: {e}')
            except Exception as e:
                print(f'Warning: concentration summaries failed: {e}')
        except Exception as e:
            print(f'Warning: downstream plotting failed: {e}')

        # We intentionally do not import or run the external pattern-based
        # analysis implementation here. All analyses for the selector are the
        # functions implemented in this file (plots, stats, concentration
        # summaries). Save a copy of the combined tracks with selection flag
        # for external inspection.
        try:
            out_all = Path(results_dir) / 'all_tracks_with_selection.csv'
            self.data.to_csv(out_all, index=False)
            print(f'Saved combined tracks with selection to: {out_all}')
        except Exception as e:
            print(f'Warning: failed to save combined tracks CSV: {e}')

    def analyze_data_structure(self, out_dir: Path):
        """Write a compact report describing `self.data` structure.

        The report contains columns, dtypes, null counts, memory usage,
        small samples, and unique-value summaries for likely categorical cols.
        """
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        report_path = out_dir / 'data_structure_report.txt'
        with report_path.open('w', encoding='utf-8') as fh:
            if self.data is None:
                fh.write('No data loaded\n')
                return
            df = self.data
            fh.write(f'Rows: {len(df)}\n')
            fh.write('\nColumns and dtypes:\n')
            for c, dt in df.dtypes.items():
                fh.write(f' - {c}: {dt}\n')

            fh.write('\nNull / missing counts:\n')
            nulls = df.isna().sum()
            for c in df.columns:
                fh.write(f' - {c}: {int(nulls.get(c,0))}\n')

            fh.write('\nMemory usage (bytes):\n')
            try:
                mem = df.memory_usage(deep=True).sum()
                fh.write(str(mem) + '\n')
            except Exception:
                fh.write('unknown\n')

            fh.write('\nSample rows (head 5):\n')
            try:
                fh.write(df.head(5).to_string())
                fh.write('\n')
            except Exception:
                fh.write('Could not write head()\n')

            # Summarize likely categorical columns
            fh.write('\nCategorical-like summaries (<=20 unique):\n')
            for c in df.columns:
                try:
                    nunique = df[c].nunique(dropna=True)
                    if nunique <= 20:
                        vals = df[c].value_counts(dropna=False).head(10).to_dict()
                        fh.write(f' - {c} (unique={nunique}): {vals}\n')
                except Exception:
                    continue

        print(f'Wrote data structure report to: {report_path}')

    def plot_examples_selected_vs_rest(self, results_dir: Path, n_each: int = 25):
        """Sample up to `n_each` example tracks from selected and from rest and
        plot them as grids of single-track traces. Expects `file` and `track_id`
        information to be available in `self.data` using common column names.
        """
        results_dir = Path(results_dir)
        results_dir.mkdir(parents=True, exist_ok=True)

        if self.data is None:
            print('No data loaded; cannot plot examples')
            return

        if 'is_selected' not in self.data.columns:
            print('No selection flag present; run analyze or set is_selected before calling this')
            return

        # Heuristics for file and track id columns
        file_candidates = ['file_path', 'roi_csv', 'roi_file', 'source_file', 'roi_filename', 'path', 'file']
        track_candidates = ['track_id', 'Track ID', 'particle', 'particle_id', 'cell_id']

        file_col = next((c for c in file_candidates if c in self.data.columns), None)
        track_col = next((c for c in track_candidates if c in self.data.columns), None)

        if file_col is None or track_col is None:
            print('Could not find file or track_id column in data; available columns:')
            print(','.join(list(self.data.columns)))
            return

        sel_df = self.data[self.data['is_selected'] == True].copy()
        other_df = self.data[self.data['is_selected'] == False].copy()

        rng = np.random.RandomState(42)

        def sample_group(df_group, n):
            if df_group.empty:
                return []
            # sample by rows but keep grouping by file for efficient loading
            if len(df_group) <= n:
                return df_group[[file_col, track_col]].to_records(index=False).tolist()
            sampled = df_group.sample(n=n, random_state=rng)
            return sampled[[file_col, track_col]].to_records(index=False).tolist()

        sel_samples = sample_group(sel_df, n_each)
        other_samples = sample_group(other_df, n_each)

        # Lazy import of raw CSV reader and reconstruct helper from the other module; tolerate import paths
        try:
            from .show_tracks_by_pval import read_raw_tracks_from_csv, reconstruct_raw_csv_from_fp
        except Exception:
            try:
                from umap_analysis.show_tracks_by_pval import read_raw_tracks_from_csv, reconstruct_raw_csv_from_fp
            except Exception:
                read_raw_tracks_from_csv = None
                reconstruct_raw_csv_from_fp = None

        def guess_data_base():
            """Try to guess the raw-data base folder corresponding to self.base_folder.

            Heuristic: if self.base_folder contains 'DeepSPT_Results', go up two
            levels (to the Paper folder) and look for 'Data/Data/<dataset_name>'.
            """
            try:
                bf = Path(self.base_folder)
                parts = str(bf).replace('\\', '/').split('/')
                if any('deepSPT_results'.lower() in p.lower() for p in parts):
                    paper_dir = bf.parent.parent
                    candidate = paper_dir / 'Data' / 'Data' / bf.name
                    if candidate.exists():
                        return candidate
                    candidate2 = paper_dir / 'Data' / bf.name
                    if candidate2.exists():
                        return candidate2
                candidate3 = bf.parent.parent / 'Data' / bf.name
                if candidate3.exists():
                    return candidate3
            except Exception:
                pass
            return None

        def load_tracks_map_for_fp(fp_path):
            """Given a stored file path (may be raw CSV or fingerprint/pred path),
            attempt to load and return a dict-like mapping track_id -> ndarray(coords).
            Returns None on failure.
            """
            try:
                p = Path(fp_path)
                # Direct CSV
                if p.exists() and p.suffix.lower() == '.csv' and read_raw_tracks_from_csv is not None:
                    return read_raw_tracks_from_csv(p)
            except Exception:
                pass

            # Try reconstructing raw CSV from fingerprint/prediction path
            tried = set()
            if reconstruct_raw_csv_from_fp is not None:
                try:
                    db = guess_data_base()
                    raw_candidate = reconstruct_raw_csv_from_fp(Path(fp_path), db)
                    if raw_candidate is not None and raw_candidate.exists() and read_raw_tracks_from_csv is not None:
                        return read_raw_tracks_from_csv(raw_candidate)
                    tried.add(str(raw_candidate))
                except Exception:
                    pass

            # Fallback: if fp_path is a bare filename (e.g. 'ROI_C0_1_all_tracks_features.csv'),
            # try searching likely data roots for either the exact basename or the core ROI CSV
            name = Path(fp_path).name
            stem = Path(fp_path).stem
            # strip common suffixes to derive raw ROI filename
            core = re.sub(r'(?i)(_all_tracks_features|_all_tracks|_all|_features)$', '', stem)

            candidate_roots = []
            # prefer guessed data base
            try:
                gb = guess_data_base()
                if gb is not None:
                    candidate_roots.append(gb)
            except Exception:
                pass
            # also try some sensible relatives of base_folder
            try:
                bf = Path(self.base_folder)
                # <paper>/Data/Data/<dataset>
                p1 = bf.parent.parent / 'Data' / 'Data' / bf.name
                candidate_roots.append(p1)
                # <paper>/Data/<dataset>
                p2 = bf.parent.parent / 'Data' / bf.name
                candidate_roots.append(p2)
                # search one level up
                candidate_roots.append(bf.parent)
            except Exception:
                pass

            # de-duplicate and test
            seen = set()
            for root in candidate_roots:
                if root is None:
                    continue
                try:
                    root = Path(root)
                    if not root.exists():
                        continue
                    key = str(root)
                    if key in seen:
                        continue
                    seen.add(key)
                    # look for exact basename first
                    for p in root.rglob(name):
                        if p.exists() and read_raw_tracks_from_csv is not None:
                            try:
                                return read_raw_tracks_from_csv(p)
                            except Exception:
                                continue
                    # look for core+'.csv' (e.g. ROI_C0_1.csv)
                    if core:
                        target = core + '.csv'
                        for p in root.rglob(target):
                            if p.exists() and read_raw_tracks_from_csv is not None:
                                try:
                                    return read_raw_tracks_from_csv(p)
                                except Exception:
                                    continue
                except Exception:
                    continue

            # Last resort: scan the base_folder tree for any matching filename (costly but fallback)
            try:
                bf = Path(self.base_folder)
                for p in bf.rglob(name):
                    if p.exists() and read_raw_tracks_from_csv is not None:
                        try:
                            return read_raw_tracks_from_csv(p)
                        except Exception:
                            continue
                if core:
                    for p in bf.rglob(core + '.csv'):
                        if p.exists() and read_raw_tracks_from_csv is not None:
                            try:
                                return read_raw_tracks_from_csv(p)
                            except Exception:
                                continue
            except Exception:
                pass

            return None

        def plot_grid(samples, out_name):
            out_path = results_dir / out_name
            m = len(samples)
            if m == 0:
                print(f'No samples to plot for {out_name}')
                return
            ncols = min(5, max(1, int(np.ceil(np.sqrt(m)))))
            nrows = int(np.ceil(m / ncols))
            fig, axes = plt.subplots(nrows, ncols, figsize=(3 * ncols, 3 * nrows))
            axes = np.array(axes).reshape(-1)
            for i, rec in enumerate(samples):
                fp, tid = rec[0], rec[1]
                ax = axes[i]
                coords = None
                tracks_map = load_tracks_map_for_fp(fp)
                try:
                    if tracks_map:
                        # Try common key forms
                        matched = False
                        try:
                            t_int = int(tid)
                        except Exception:
                            t_int = None
                        if t_int is not None and t_int in tracks_map:
                            coords = tracks_map.get(t_int); matched = True
                        elif str(tid) in tracks_map:
                            coords = tracks_map.get(str(tid)); matched = True
                        else:
                            # If selection row contains ROI identifier rather than per-track id,
                            # sample a random track from the ROI to illustrate example traces.
                            keys = list(tracks_map.keys())
                            if keys:
                                # choose a reproducible random pick based on rng
                                pick = rng.choice(keys)
                                coords = tracks_map.get(pick)
                                matched = True
                        if not matched:
                            coords = None
                except Exception:
                    coords = None

                if coords is None:
                    ax.text(0.5, 0.5, 'no data', ha='center', va='center')
                    ax.set_axis_off()
                    continue
                ax.plot(coords[:, 0], coords[:, 1], linewidth=1.6)
                ax.set_xticks([])
                ax.set_yticks([])
                ax.set_aspect('equal', adjustable='box')
                ax.set_title(f'{Path(fp).name}\ntrack={tid}', fontsize=FONT_SIZES['annotation'])

            for j in range(i + 1, len(axes)):
                axes[j].axis('off')
            fig.tight_layout()
            fig.savefig(out_path, dpi=200, bbox_inches='tight')
            plt.close(fig)
            print(f'Saved example grid: {out_path}')

        # generate grids
        plot_grid(sel_samples, 'examples_selected.png')
        plot_grid(other_samples, 'examples_other.png')


    def run(self, recompute_umap: bool = True, interactive: bool = True):
        """High-level runner.

        - recompute_umap: if False and a UMAP embedding already exists in
            self.data, the UMAP generation step will be skipped. This enables
            quickly re-running downstream analyses after an initial selection.
        - interactive: if True and no saved selection is used, open the
            interactive UMAP selection window.
        """
        if self.data is None:
            self.load_data()

        if recompute_umap or 'umap_1' not in (self.data.columns if self.data is not None else []):
            self.generate_umap()

        results_dir = self.default_results_root / 'umap_selector_results'
        results_dir.mkdir(parents=True, exist_ok=True)

        loaded = False
        if self.use_saved_selection:
            try:
                loaded = self.load_saved_selection(results_dir)
            except Exception as e:
                print(f'Failed to load saved selection: {e}')

        if not loaded and interactive:
            self.plot_umap(block=True)

        # If selection present, run analyses
        if self.selected_indices is None or not np.any(self.selected_indices):
            print('No selection was made; nothing to analyze')
            return

        self.analyze_selected_tracks(results_dir)

    def rerun_analyses(self, results_dir: Optional[Path] = None):
        """Convenience: re-run downstream analyses without reloading data or
        recomputing UMAP. Useful after manually toggling columns or adjusting
        selection programmatically.
        """
        if self.data is None:
            raise ValueError('No data loaded')
        if self.selected_indices is None or not np.any(self.selected_indices):
            raise ValueError('No selection present')
        self.analyze_selected_tracks(results_dir)

    def load_saved_selection(self, results_dir: Path) -> bool:
        """Load previously saved `selected_tracks.csv` and match to current data.

        Tries to match by (cell_line, track_id, cell_id) if available, else
        falls back to nearest UMAP coordinates.
        """
        sel_csv = Path(results_dir) / 'selected_tracks.csv'
        if not sel_csv.exists():
            print(f'No saved selection CSV at {sel_csv}')
            return False
        try:
            df_sel = pd.read_csv(sel_csv)
        except Exception as e:
            print(f'Failed to read selection CSV: {e}')
            return False

        id_keys = [k for k in ['cell_line', 'track_id', 'cell_id'] if k in df_sel.columns and k in self.data.columns]
        matched_idx = []
        if id_keys:
            merged = pd.merge(self.data.reset_index(), df_sel[id_keys].drop_duplicates(), on=id_keys, how='inner')
            if not merged.empty:
                matched_idx = merged['index'].values

        # Fallback: match by coordinates
        if (len(matched_idx) == 0) and {'umap_1', 'umap_2'}.issubset(df_sel.columns) and {'umap_1', 'umap_2'}.issubset(self.data.columns):
            try:
                # Nearest neighbor matching in UMAP space
                sel_coords = df_sel[['umap_1', 'umap_2']].dropna().values
                from sklearn.neighbors import NearestNeighbors
                nbrs = NearestNeighbors(n_neighbors=1).fit(self.data[['umap_1', 'umap_2']].values)
                dists, inds = nbrs.kneighbors(sel_coords)
                # accept matches within a reasonable radius (heuristic)
                radius = np.percentile(dists, 50) * 3.0
                good = dists.flatten() <= radius
                matched_idx = inds.flatten()[good]
            except Exception:
                matched_idx = []

        if len(matched_idx) > 0:
            mask = np.zeros(len(self.data), dtype=bool)
            mask[matched_idx] = True
            self.selected_indices = mask
            self.data['is_selected'] = False
            self.data.loc[mask, 'is_selected'] = True
            print(f'Re-used selection CSV: matched {mask.sum()} tracks to current data')
            return True

        print('Selection CSV found but no matches in current data')
        return False

    def save_selected_tracks(self, results_dir: Path):
        cols = [c for c in ['cell_line', 'track_id', 'cell_id', 'channel', 'experiment_condition', 'umap_1', 'umap_2'] if c in self.data.columns]
        if not cols:
            cols = ['umap_1', 'umap_2']
        sel = self.data[self.data.get('is_selected', False)].copy()
        sel_out = sel[cols].reset_index().rename(columns={'index': 'original_index'})
        out_path = Path(results_dir) / 'selected_tracks.csv'
        sel_out.to_csv(out_path, index=False)
        print(f'Saved selected track list to: {out_path}')

    def run_pattern_based_analyses(self, results_dir: Path):
        """Adapted bridge to `pattern_based_aggregate_detection`.

        This imports the detector, assigns `detector.all_tracks` to our current
        DataFrame where `aggregate_likelihood` is set to 1.0 for selected rows
        and 0.0 for others. The detector's visualization routines are then
        invoked. All calls are wrapped in try/except to fail gracefully if the
        pattern-based implementation is incomplete.
        """
        pattern_path = Path(__file__).parent / 'pattern_based_aggregate_detection.py'
        if not pattern_path.exists():
            print('pattern_based_aggregate_detection.py not found; skipping pattern-based analyses')
            return

        try:
            spec = importlib.util.spec_from_file_location('pattern_based', str(pattern_path))
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            DetectorClass = getattr(mod, 'PatternBasedAggregateDetector', None)
            if DetectorClass is None:
                print('PatternBasedAggregateDetector class not found in module; skipping')
                return

            det_out = Path(results_dir) / 'pattern_based_analysis'
            det_out.mkdir(parents=True, exist_ok=True)
            detector = DetectorClass(self.base_folder, det_out)

            df_copy = self.data.copy()
            # If channel present, only mark selected rows in channel 'c1' as aggregates
            if 'channel' in df_copy.columns:
                # Normalize common channel encodings to match filtering logic
                chan_norm = df_copy['channel'].fillna('').astype(str).str.lower().str.replace(r'[^a-z0-9]', '', regex=True)
                accepted = {'c1', '1', 'ch1', 'channel1'}
                is_c1 = chan_norm.isin(accepted)
                df_copy['aggregate_likelihood'] = 0.0
                mask_sel = df_copy.get('is_selected', False) & is_c1
                df_copy.loc[mask_sel, 'aggregate_likelihood'] = 1.0
            else:
                df_copy['aggregate_likelihood'] = df_copy.get('is_selected', False).astype(float)

            # Some pattern code expects 'umap_combined_1/2' names - provide them
            if 'umap_1' in df_copy.columns and 'umap_2' in df_copy.columns:
                df_copy['umap_combined_1'] = df_copy['umap_1']
                df_copy['umap_combined_2'] = df_copy['umap_2']

            detector.all_tracks = df_copy.reset_index(drop=True)
            if 'cell_line' in detector.all_tracks.columns:
                # Keep detector.cell_lines as those present in c1 channel only if channel exists
                if 'channel' in detector.all_tracks.columns:
                    clines = detector.all_tracks[detector.all_tracks['channel'] == 'c1']['cell_line'].dropna().unique()
                    detector.cell_lines = sorted(clines)
                else:
                    detector.cell_lines = sorted(detector.all_tracks['cell_line'].unique())

            print('Running pattern-based visualizations on selected data (no thresholds used)')

            # Try typical visualization entry points used by the pattern module
            for fn in ('visualize_results', '_plot_umap_combined', '_plot_feature_histograms'):
                if hasattr(detector, fn):
                    try:
                        getattr(detector, fn)()
                    except Exception as e:
                        print(f'  Warning: detector.{fn}() failed: {e}')

            # Save a CSV copy of detector.all_tracks if available
            try:
                out_all = det_out / 'all_tracks_with_selection.csv'
                detector.all_tracks.to_csv(out_all, index=False)
                print(f'Pattern-based analysis: saved detector.all_tracks to {out_all}')
            except Exception:
                pass

        except Exception as e:
            print(f'Error while running pattern-based analyses: {e}')

    # -------------------- plotting helpers --------------------
    def plot_selection_umap_combined(self, results_dir: Path):
        fig, ax = plt.subplots(1, 1, figsize=(8, 6))
        ax.scatter(self.data['umap_1'], self.data['umap_2'], s=8, alpha=0.2, c='gray')
        sel = self.data.get('is_selected', pd.Series(False, index=self.data.index))
        if sel.any():
            ax.scatter(self.data.loc[sel, 'umap_1'], self.data.loc[sel, 'umap_2'], s=18, alpha=0.9, c='red', label='selected')
        ax.set_xlabel('UMAP 1')
        ax.set_ylabel('UMAP 2')
        ax.set_title(f'UMAP - Selected Tracks (n={int(sel.sum())})')
        ax.legend()
        out = Path(results_dir) / 'umap_selected_combined.png'
        fig.savefig(out, dpi=150, bbox_inches='tight')
        plt.close(fig)
        print(f'Saved combined UMAP with selection to: {out}')

    def plot_selection_umap_per_cell_line(self, results_dir: Path):
        if 'cell_line' not in self.data.columns:
            return
        cell_lines = sorted(self.data['cell_line'].unique())
        n = len(cell_lines)
        ncols = min(3, n)
        nrows = (n + ncols - 1) // ncols
        fig, axes = plt.subplots(nrows, ncols, figsize=(5 * ncols, 4 * nrows))
        axes = axes.flatten()
        for i, cl in enumerate(cell_lines):
            ax = axes[i]
            dfc = self.data[self.data['cell_line'] == cl]
            ax.scatter(dfc['umap_1'], dfc['umap_2'], s=6, alpha=0.2, c='gray')
            sel = dfc.get('is_selected', pd.Series(False, index=dfc.index))
            if sel.any():
                ax.scatter(dfc.loc[sel, 'umap_1'], dfc.loc[sel, 'umap_2'], s=12, alpha=0.9, c='red')
            ax.set_title(f"{cl} (n={len(dfc)}, sel={int(sel.sum())})")
            ax.set_xlabel('UMAP 1')
            ax.set_ylabel('UMAP 2')
        for j in range(i + 1, len(axes)):
            axes[j].axis('off')
        out = Path(results_dir) / 'umap_selected_per_cell_line.png'
        plt.tight_layout()
        fig.savefig(out, dpi=150, bbox_inches='tight')
        plt.close(fig)
        print(f'Saved per-cell-line UMAPs with selection to: {out}')

    def plot_selection_umap_per_concentration(self, results_dir: Path):
        """Create one UMAP plot per numeric concentration value showing only
        tracks that have that concentration. The selected tracks (if any) are
        highlighted in red within each plot. Results saved to
        <results_dir>/umap_by_concentration/ with filenames indicating the
        concentration (numeric values formatted safely).
        """
        if self.data is None or 'umap_1' not in self.data.columns:
            print('No UMAP coordinates present, skipping per-concentration UMAPs')
            return

        if 'concentration' not in self.data.columns:
            try:
                self._ensure_concentration()
            except Exception:
                print('Failed to ensure concentration column; skipping per-concentration UMAPs')
                return

        outdir = Path(results_dir) / 'umap_by_concentration'
        outdir.mkdir(parents=True, exist_ok=True)

        # Use numeric concentrations; ignore NaN
        df = self.data.copy()
        # If aggregates only recorded in channel 'c1', restrict the UMAPs to c1
        if 'channel' in df.columns:
            # Normalize channel strings and accept common variants
            chan_norm = df['channel'].fillna('').astype(str).str.lower().str.replace(r'[^a-z0-9]', '', regex=True)
            accepted = {'c1', '1', 'ch1', 'channel1'}
            df = df[chan_norm.isin(accepted)]
            print(f"plot_selection_umap_per_concentration: restricted to normalized channel 'c1', rows={len(df)}")
        df['concentration'] = pd.to_numeric(df.get('concentration', 0.0), errors='coerce')
        concs = sorted(df['concentration'].dropna().unique())
        print(f'plot_selection_umap_per_concentration: concentrations found = {concs}')
        if not concs:
            print('No numeric concentrations found; skipping per-concentration UMAPs')
            return

        for conc in concs:
            sub = df[df['concentration'] == conc]
            if sub.empty:
                continue
            fig, ax = plt.subplots(figsize=(6, 5))
            ax.scatter(sub['umap_1'], sub['umap_2'], s=8, alpha=0.3, c='gray')
            sel = sub.get('is_selected', pd.Series(False, index=sub.index))
            if sel.any():
                ax.scatter(sub.loc[sel, 'umap_1'], sub.loc[sel, 'umap_2'], s=18, alpha=0.9, c='red')
            ax.set_title(f'UMAP - concentration={conc}')
            ax.set_xlabel('UMAP 1')
            ax.set_ylabel('UMAP 2')
            ax.grid(True, alpha=0.25)
            fname = f'umap_concentration_{str(conc).replace(".", "p")}.png'
            out = outdir / fname
            fig.tight_layout()
            fig.savefig(out, dpi=150, bbox_inches='tight')
            plt.close(fig)
        print(f'Saved per-concentration UMAPs to: {outdir}')

    def plot_umap_concentration_by_channel(self, results_dir: Path):
        """For each numeric concentration, plot a UMAP where tracks are colored
        by channel: c1 (blue) vs others (gray). Uses normalized channel
        encodings to detect c1.
        """
        if self.data is None or 'umap_1' not in self.data.columns:
            print('No UMAP coordinates present, skipping channel-colored per-concentration UMAPs')
            return

        # Ensure concentration exists
        try:
            self._ensure_concentration()
        except Exception:
            print('Failed to ensure concentration; skipping channel-colored per-concentration UMAPs')
            return

        df = self.data.copy()
        df['concentration'] = pd.to_numeric(df.get('concentration', 0.0), errors='coerce')
        concs = sorted(df['concentration'].dropna().unique())
        if not concs:
            print('No numeric concentrations found; skipping channel-colored UMAPs')
            return

        outdir = Path(results_dir) / 'umap_by_concentration_colored_by_channel'
        outdir.mkdir(parents=True, exist_ok=True)

        # Normalize channel encodings
        if 'channel' in df.columns:
            chan_norm = df['channel'].fillna('').astype(str).str.lower().str.replace(r'[^a-z0-9]', '', regex=True)
            accepted_c1 = {'c1', '1', 'ch1', 'channel1'}
            df['is_c1_norm'] = chan_norm.isin(accepted_c1)
        else:
            df['is_c1_norm'] = False

        for conc in concs:
            sub = df[df['concentration'] == conc]
            if sub.empty:
                continue
            fig, ax = plt.subplots(figsize=(6, 5))
            # Plot non-c1 first
            nonc1 = sub[~sub['is_c1_norm']]
            c1 = sub[sub['is_c1_norm']]
            if not nonc1.empty:
                ax.scatter(nonc1['umap_1'], nonc1['umap_2'], s=8, alpha=0.25, c='yellow', label='C0')
            if not c1.empty:
                ax.scatter(c1['umap_1'], c1['umap_2'], s=10, alpha=0.5, c='blue', label='C1')
            # Highlight selected c1 tracks with red edge
            sel_c1 = sub.get('is_selected', False) & sub.get('is_c1_norm', False)
            if sel_c1.any():
                ax.scatter(sub.loc[sel_c1, 'umap_1'], sub.loc[sel_c1, 'umap_2'], s=30, facecolors='none', edgecolors='red', linewidths=0.2, label='selected c1')
            ax.set_title(f'UMAP - conc={conc} (colored by channel)')
            ax.set_xlabel('UMAP 1')
            ax.set_ylabel('UMAP 2')
            ax.legend()
            fname = f'umap_concentration_{str(conc).replace(".", "p")}_by_channel.png'
            out = outdir / fname
            fig.tight_layout()
            fig.savefig(out, dpi=150, bbox_inches='tight')
            plt.close(fig)
        print(f'Saved channel-colored per-concentration UMAPs to: {outdir}')

    def save_concentration_channel_distributions(self, results_dir: Path):
        """For each numeric concentration and each normalized channel value,
        save boxplots and histograms of all features using the entire dataset
        (ignore selection). Results are stored under
        <results_dir>/concentration_channel_distributions/<conc>/<channel>/."""
        if self.data is None:
            print('No data loaded; skipping concentration-channel distributions')
            return

        df = self.data.copy()
        self._ensure_concentration()
        df['concentration'] = pd.to_numeric(df.get('concentration', 0.0), errors='coerce')
        concs = sorted(df['concentration'].dropna().unique())
        if not concs:
            print('No concentrations detected; skipping concentration-channel distributions')
            return

        # Normalize channel encodings
        if 'channel' in df.columns:
            chan_norm = df['channel'].fillna('').astype(str).str.lower().str.replace(r'[^a-z0-9]', '', regex=True)
        else:
            chan_norm = pd.Series(['unknown'] * len(df), index=df.index)
        df['channel_norm'] = chan_norm
        outroot = Path(results_dir) / 'concentration_channel_distributions'
        outroot.mkdir(parents=True, exist_ok=True)

        feature_list = [f for f in self.feature_cols if f in df.columns]

        summary_rows = []
        for conc in concs:
            sub = df[df['concentration'] == conc]
            if sub.empty:
                continue
            channels = sorted(sub['channel_norm'].unique())
            for ch in channels:
                ssub = sub[sub['channel_norm'] == ch]
                if ssub.empty:
                    continue
                for feat in feature_list:
                    vals = ssub[feat].dropna()
                    if vals.empty:
                        continue
                    summary_rows.append({
                        'concentration': conc,
                        'channel': ch,
                        'feature': feat,
                        'n': int(len(vals)),
                        'mean': float(vals.mean()),
                        'std': float(vals.std(ddof=1)) if len(vals) > 1 else np.nan,
                        'median': float(vals.median()),
                    })

        if summary_rows:
            summary_df = pd.DataFrame(summary_rows)
            out_summary = outroot / 'concentration_channel_feature_summary.csv'
            summary_df.to_csv(out_summary, index=False)
            print(f'Saved concentration-channel feature summary CSV to: {out_summary}')
        else:
            print('No concentration-channel feature data to summarize; no individual plots created')

    def save_metrics_concentration_channel_comparison(self, results_dir: Path, max_features: Optional[int] = None):
        """Create one plot per metric comparing channels (c1 vs others) across concentrations.

        Each figure shows grouped boxplots per concentration: other (left) and c1 (right).
        If c1 has no data for a concentration, annotate a dummy/no-data note; for
        concentration==0 and missing c1, write 'dummy' as requested.
        Uses entire dataset (ignores selection).
        """
        if self.data is None:
            print('No data loaded; skipping metric concentration-channel comparisons')
            return

        df = self.data.copy()
        try:
            self._ensure_concentration()
        except Exception:
            pass
        df['concentration'] = pd.to_numeric(df.get('concentration', 0.0), errors='coerce')
        concs = sorted(df['concentration'].dropna().unique())
        if not concs:
            print('No concentrations detected; skipping metric concentration-channel comparisons')
            return

        # normalize channel
        if 'channel' in df.columns:
            chan_norm = df['channel'].fillna('').astype(str).str.lower().str.replace(r'[^a-z0-9]', '', regex=True)
            accepted_c1 = {'c1', '1', 'ch1', 'channel1'}
            df['is_c1_norm'] = chan_norm.isin(accepted_c1)
        else:
            df['is_c1_norm'] = False

        features = [f for f in self.feature_cols if f in df.columns]
        if max_features is not None:
            features = features[:max_features]

        outroot = Path(results_dir) / 'metric_concentration_channel_comparison'
        outroot.mkdir(parents=True, exist_ok=True)

        import matplotlib.patches as mpatches

        for feat in features:
            try:
                all_vals = df[feat].dropna()
                if all_vals.empty:
                    continue

                ncols = max(1, len(concs))
                fig, axes = plt.subplots(2, ncols, figsize=(max(6, ncols * 3), 7), squeeze=False)

                # compute global x-range and an upper bound for density plotting
                vmin = all_vals.min()
                vmax = all_vals.max()
                if vmin == vmax:
                    vmin -= 0.5
                    vmax += 0.5
                nbins = 61
                try:
                    dens_all, _ = np.histogram(all_vals, bins=nbins, density=True)
                    overall_density_max = float(dens_all.max()) if dens_all.size > 0 else 1.0
                except Exception:
                    overall_density_max = 1.0
                y_upper = overall_density_max * 1.15
                y_lower = 0.0

                for j, conc in enumerate(concs):
                    sub = df[df['concentration'] == conc]
                    # row 0: other channels (not c1), row 1: c1
                    for row, is_c1 in enumerate([False, True]):
                        ax = axes[row][j]
                        vals = sub[sub['is_c1_norm'] == is_c1][feat].dropna().values
                        if vals.size > 0:
                            try:
                                bins = np.linspace(vmin, vmax, nbins)
                                densities, edges = np.histogram(vals, bins=bins, density=True)
                                centers = (edges[:-1] + edges[1:]) / 2
                                color = 'tab:blue' if is_c1 else 'lightgray'
                                ax.fill_between(centers, densities, step='mid', color=color, alpha=0.7)
                                ax.set_xlim(vmin, vmax)
                            except Exception:
                                ax.text(0.5, 0.5, 'plot error', ha='center', va='center', fontsize=FONT_SIZES['annotation'], color='red')
                 
                        ax.set_ylim(y_lower, y_upper)
                        if row == 0:
                            ax.set_title(str(conc))
                        if j == 0:
                            ax.set_ylabel('c1' if is_c1 else 'other')
                        ax.set_xticks([])

                # overall labels and legend
                fig.suptitle(f'{feat} - channel x concentration (density histograms)')
                legend_patches = [mpatches.Patch(facecolor='lightgray', label='other'), mpatches.Patch(facecolor='tab:blue', label='c1')]
                fig.legend(handles=legend_patches, loc='upper right')
                out = outroot / f'{feat}_conc_channel_grid.png'
                fig.tight_layout(rect=[0, 0, 1, 0.96])
                fig.savefig(out, dpi=150, bbox_inches='tight')
                plt.close(fig)
            except Exception:
                continue

        print(f'Saved metric concentration-channel comparison plots to: {outroot}')

    def plot_feature_histograms_selection(self, results_dir: Path):
        exclude_cols = {'cell_line', 'is_selected', 'umap_1', 'umap_2', 'track_id', 'cell_id', 'channel', 'experiment_condition'}
        feature_cols = [c for c in self.feature_cols if c not in exclude_cols and c in self.data.columns]
        feature_cols = [c for c in feature_cols if pd.api.types.is_numeric_dtype(self.data[c])]
        if not feature_cols:
            return
        n_features = len(feature_cols)
        ncols = 4
        nrows = (n_features + ncols - 1) // ncols
        fig, axes = plt.subplots(nrows, ncols, figsize=(4 * ncols, 3 * nrows))
        axes = axes.flatten()
        for i, feat in enumerate(feature_cols):
            ax = axes[i]
            data_sel = self.data[self.data.get('is_selected', False)][feat].dropna()
            data_other = self.data[~self.data.get('is_selected', False)][feat].dropna()
            combined = pd.concat([data_other, data_sel])
            if combined.empty:
                continue
            vmin, vmax = combined.min(), combined.max()
            bins = np.linspace(vmin, vmax, 61)
            other_counts, _ = np.histogram(data_other, bins=bins)
            sel_counts, _ = np.histogram(data_sel, bins=bins)
            other_scale = other_counts.max() if other_counts.max() > 0 else 1
            sel_scale = sel_counts.max() if sel_counts.max() > 0 else 1
            other_vals = other_counts / other_scale
            sel_vals = sel_counts / sel_scale
            bin_centers = (bins[:-1] + bins[1:]) / 2
            ax.fill_between(bin_centers, other_vals, step='mid', color='gray', alpha=0.5, label='other')
            if sel_counts.sum() > 0:
                ax.fill_between(bin_centers, sel_vals, step='mid', color='red', alpha=0.5, label='selected')
            ax.set_title(feat)
            ax.set_ylim(0, 1.05)
            ax.legend(fontsize=FONT_SIZES['annotation'])
        for j in range(i + 1, len(axes)):
            axes[j].axis('off')
        out = Path(results_dir) / 'feature_histograms_selected_vs_rest.png'
        plt.tight_layout()
        fig.savefig(out, dpi=150, bbox_inches='tight')
        plt.close(fig)
        print(f'Saved feature histograms comparing selection to rest: {out}')

    def per_cell_line_selection_summary(self, results_dir: Path):
        if 'cell_line' not in self.data.columns:
            return
        grp = self.data.groupby('cell_line')['is_selected'].agg(['sum', 'count'])
        grp['pct_selected'] = grp['sum'] / grp['count']
        out = Path(results_dir) / 'per_cell_line_selection_summary.csv'
        grp = grp.reset_index().rename(columns={'sum': 'n_selected', 'count': 'n_total'})
        grp.to_csv(out, index=False)
        print(f'Saved per-cell-line selection summary to: {out}')

    def save_all_metrics_boxplots(self, sel_df: pd.DataFrame, other_df: pd.DataFrame, results_dir: Path):
        """Save one boxplot PNG per metric comparing selected vs other.

        sel_df and other_df should be DataFrame views containing the same
        feature columns as self.feature_cols. Results are written to
        results_dir / 'all_metrics_boxplots'.
        """
        box_dir = Path(results_dir) / 'all_metrics_boxplots'
        box_dir.mkdir(parents=True, exist_ok=True)
        count = 0
        for feat in [f for f in self.feature_cols if f in self.data.columns]:
            try:
                data_sel = sel_df[feat].dropna() if feat in sel_df.columns else pd.Series(dtype=float)
                data_other = other_df[feat].dropna() if feat in other_df.columns else pd.Series(dtype=float)
                if data_sel.empty and data_other.empty:
                    continue
                fig, ax = plt.subplots(figsize=(6, 4))
                # Create side-by-side boxplots: other (left), selected (right)
                ax.boxplot([data_other, data_sel], labels=['other', 'selected'], patch_artist=True)
                ax.set_title(feat)
                outp = box_dir / f'{feat}_boxplot.png'
                fig.tight_layout()
                fig.savefig(outp, dpi=150, bbox_inches='tight')
                plt.close(fig)
                count += 1
            except Exception:
                # skip problematic features silently
                continue
        print(f'Saved {count} per-metric boxplots to: {box_dir}')

    # ---------------- concentration-based summaries ----------------
    def _extract_concentration_from_string(self, s):
        """Extract numeric concentration in nM from a string like '0001nM' or '0.01 nM'.

        Heuristics:
        - Look for number followed by 'nM'
        - If number has leading zeros like '0001', interpret as integer but if many leading zeros, scale by 10^(len(num)-3) as a heuristic (matches pattern-based code)
        """
        if isinstance(s, (int, float)):
            return s
        if s is None:
            return np.nan
        s = str(s)
        m = re.search(r"(\d+\.?\d*)\s*nM", s, flags=re.IGNORECASE)
        if m:
            num = m.group(1)
            try:
                val = float(num)
                printed = []
                printed.append(f"matched number='{num}' -> raw={val} nM")
                # Heuristic: if num contains leading zeros and length >=4, scale down
                if len(num) >= 4 and num.startswith('0'):
                    scaled = float(int(num)) / (10 ** (len(num) - 3))
                    printed.append(f"leading-zero heuristic applied: scaled -> {scaled} nM (from int({int(num)}) / 10**{len(num)-3})")
                    val = scaled
                print(f"_extract_concentration_from_string: parsed '{s}': {', '.join(printed)}")
                return val
            except Exception:
                print(f"_extract_concentration_from_string: failed to parse numeric from '{s}'")
                return np.nan
        # No match
        print(f"_extract_concentration_from_string: no 'nM' pattern found in '{s}'")
        return np.nan

    def _ensure_concentration(self):
        """Ensure `concentration` and `log_concentration` columns exist in self.data.

        Modifies self.data in-place.
        """
        if self.data is None:
            raise ValueError('No data loaded')
        df = self.data
        if 'concentration' in df.columns:
            df['concentration'] = df['concentration'].apply(self._extract_concentration_from_string)
        else:
            # Try to parse experiment_condition or experiment-like columns
            parsed = None
            for col in ['experiment_condition', 'experiment', 'condition']:
                if col in df.columns:
                    vals = df[col].apply(self._extract_concentration_from_string)
                    if vals.notna().sum() > 0:
                        parsed = vals
                        break
            if parsed is not None:
                df['concentration'] = parsed
            else:
                # Try folder name heuristic from base_folder
                try:
                    folder_name = self.base_folder.name
                    extracted = self._extract_concentration_from_string(folder_name)
                    if not np.isnan(extracted):
                        df['concentration'] = float(extracted)
                    else:
                        df['concentration'] = 0.0
                except Exception:
                    df['concentration'] = 0.0

        df['concentration'] = pd.to_numeric(df.get('concentration', 0.0), errors='coerce').fillna(0.0)
        df['log_concentration'] = np.log10(df['concentration'] + 1e-4)
        self.data = df

    def create_concentration_summaries(self, results_dir: Path):
        """Create per-cell-line and combined concentration summaries and plots.

        Computes for each (cell_line, concentration) the total tracks, number
        of selected tracks, percent selected and median aggregate likelihood
        (if present). Saves `concentration_summary.csv`, one plot per cell line
        and a combined plot overlaying cell lines.
        """
        if self.data is None:
            raise ValueError('No data loaded')
        if 'concentration' not in self.data.columns:
            self._ensure_concentration()

        df = self.data.copy()
        # If channel column present, restrict concentration summaries to channel 'c1'
        if 'channel' in df.columns:
            try:
                chan_norm = df['channel'].fillna('').astype(str).str.lower().str.replace(r'[^a-z0-9]', '', regex=True)
                accepted = {'c1', '1', 'ch1', 'channel1'}
                df = df[chan_norm.isin(accepted)].copy()
                print(f'create_concentration_summaries: restricted to normalized channel c1, rows={len(df)}')
            except Exception as e:
                print(f'  Warning: failed to normalize/filter channel for concentration summaries: {e}')

        # Ensure selection flag exists
        if 'is_selected' not in df.columns:
            df['is_selected'] = False

        group_cols = ['concentration']
        has_cell_line = 'cell_line' in df.columns
        if has_cell_line:
            group_cols = ['cell_line', 'concentration']

        agg_list = []
        grouped = df.groupby(group_cols)
        for name, g in grouped:
            if has_cell_line:
                cl, conc = name
            else:
                cl, conc = 'ALL', name
            # Count total rows in group (may already be filtered to c1 earlier)
            n_total = len(g)
            # Robustly compute counts specifically for normalized c1 channel in the original data
            # normalize channels in the full dataset
            if 'channel' in self.data.columns:
                chan_norm_all = self.data['channel'].fillna('').astype(str).str.lower().str.replace(r'[^a-z0-9]', '', regex=True)
                accepted = {'c1', '1', 'ch1', 'channel1'}
                is_c1_all = chan_norm_all.isin(accepted)
            else:
                is_c1_all = pd.Series(False, index=self.data.index)

            # determine numeric concentration value for comparison
            conc_val = float(conc)

            if has_cell_line and cl != 'ALL':
                mask_total_c1 = (self.data.get('cell_line') == cl) & (pd.to_numeric(self.data.get('concentration', 0.0), errors='coerce').fillna(0.0) == conc_val) & is_c1_all
                # require perc_ND>0.9 for 'other' totals
                if 'perc_ND' in self.data.columns:
                    mask_total_c1 = mask_total_c1 & (pd.to_numeric(self.data.get('perc_ND'), errors='coerce') > 0.9)
                mask_selected_c1 = mask_total_c1 & (self.data.get('is_selected', False))
            else:
                mask_total_c1 = (pd.to_numeric(self.data.get('concentration', 0.0), errors='coerce').fillna(0.0) == conc_val) & is_c1_all
                if 'perc_ND' in self.data.columns:
                    mask_total_c1 = mask_total_c1 & (pd.to_numeric(self.data.get('perc_ND'), errors='coerce') > 0.9)
                mask_selected_c1 = mask_total_c1 & (self.data.get('is_selected', False))

            n_total_c1 = int(mask_total_c1.sum())
            n_selected_c1 = int(mask_selected_c1.sum())
            pct_selected = float(n_selected_c1) / n_total_c1 * 100.0 if n_total_c1 > 0 else 0.0
            # median likelihood for this (cell_line, conc) - restrict to c1 if available
    
            if 'aggregate_likelihood' in self.data.columns:
                median_like_mask = mask_total_c1 if 'mask_total_c1' in locals() else (g.index)
                median_like = float(self.data.loc[median_like_mask, 'aggregate_likelihood'].median())
    
            median_like = float(g['aggregate_likelihood'].median()) if 'aggregate_likelihood' in g.columns else np.nan
            agg_list.append({'cell_line': cl, 'concentration': conc, 'n_total': n_total, 'n_selected': n_selected_c1, 'pct_selected': pct_selected, 'median_likelihood': median_like})

        df_stats = pd.DataFrame(agg_list)
        if df_stats.empty:
            print('No concentration groups found, skipping concentration summaries')
            return

        # Ensure concentration numeric and sort per cell line
        df_stats['concentration'] = pd.to_numeric(df_stats['concentration'], errors='coerce').fillna(0.0)
        df_stats = df_stats.sort_values(['cell_line', 'concentration'])

        out_csv = Path(results_dir) / 'combined_concentration_summary.csv'
        df_stats.to_csv(out_csv, index=False)
        print(f'Saved combined concentration summary CSV to: {out_csv.name}')

        # Per-cell-line plots (use existing helper which maps zeros to small eps and log-scales)
        cell_lines = sorted(df_stats['cell_line'].unique())
        for cl in cell_lines:
            sub = df_stats[df_stats['cell_line'] == cl]
            try:
                self._plot_concentration_dependence(sub, cl, results_dir)
            except Exception as e:
                print(f'  Warning: failed to plot concentration dependence for {cl}: {e}')

        # Combined median likelihood vs concentration (grouped)
        try:
            import seaborn as sns
            plt.figure(figsize=(7, 5))
            sns.lineplot(data=df_stats, x='concentration', y='median_likelihood', hue='cell_line', marker='o')
            plt.xscale('log')
            plt.xlabel('Concentration (nM, log)')
            plt.ylabel('Median Aggregate Likelihood')
            plt.title('Median Aggregate Likelihood vs Concentration (combined)')
            plt.tight_layout()
            plt.savefig(Path(results_dir) / 'combined_median_likelihood_vs_concentration.png', dpi=150)
            plt.close()
            print('Saved combined median likelihood vs concentration plot')
        except Exception as e:
            print(f'  Warning: failed to create combined median-likelihood plot: {e}')

        # Combined pct-selected per cell line (overlay)
        try:
            fig, ax = plt.subplots(figsize=(8, 5))
            small_eps = 1e-4
            xs_minmax = []
            for cl in cell_lines:
                sub = df_stats[df_stats['cell_line'] == cl].copy()
                if sub.empty:
                    continue
                x = pd.to_numeric(sub['concentration'], errors='coerce').fillna(0.0)
                x_plot = x.where(x > 0, small_eps)
                order = np.argsort(x_plot.values)
                x_sorted = x_plot.values[order]
                pct_sorted = sub['pct_selected'].values[order]
                if len(x_sorted) > 0:
                    xs_minmax.append(x_sorted.min())
                    xs_minmax.append(x_sorted.max())
                ax.plot(x_sorted, pct_sorted, marker='o', linestyle='-', label=str(cl))
                # Annotate raw counts (n_selected / n_total) above each point
                try:
                    n_selected = pd.to_numeric(sub.get('n_selected', pd.Series([0]*len(sub))), errors='coerce').fillna(0).values[order]
                    n_total = pd.to_numeric(sub.get('n_total', pd.Series([0]*len(sub))), errors='coerce').fillna(0).values[order]
                    for xi, yi, ns, nt in zip(x_sorted, pct_sorted, n_selected, n_total):
                        ax.text(xi, yi + max(1.0, yi*0.05), f'{int(ns)}/{int(nt)}', fontsize=FONT_SIZES['annotation'], ha='center', va='bottom')
                except Exception:
                    pass
            ax.set_xscale('log')
            ax.set_xlabel('Concentration (nM, log)')
            ax.set_ylabel('% Selected')
            ax.set_title('Percent Selected vs Concentration (combined)')
            ax.legend(title='cell_line')
            ax.grid(True, alpha=0.3)
            if xs_minmax:
                xmin = max(min(xs_minmax) * 0.8, 1e-8)
                xmax = max(xs_minmax) * 1.2
                ax.set_xlim(xmin, xmax)
            out = Path(results_dir) / 'combined_celllines_pct_selected.png'
            fig.tight_layout()
            fig.savefig(out, dpi=150, bbox_inches='tight')
            plt.close(fig)
            print(f'Saved combined percent-selected concentration plot to: {out.name}')
        except Exception as e:
            print(f'  Warning: failed to create combined percent-selected concentration plot: {e}')

    def _plot_concentration_dependence(self, df_stats: pd.DataFrame, cell_line: str, results_dir: Path):
        """Plot concentration dependence for a single cell line.

        df_stats must contain columns: concentration_lo, concentration_hi, pct_selected, median_likelihood
        """
        if df_stats.empty:
            return
        fig, ax1 = plt.subplots(figsize=(6, 4))
        # Support two possible shapes of df_stats:
        # - binned: concentration_lo, concentration_hi
        # - single-value: concentration
        if 'concentration' in df_stats.columns:
            x = pd.to_numeric(df_stats['concentration'], errors='coerce')
        elif {'concentration_lo', 'concentration_hi'}.issubset(df_stats.columns):
            x = (pd.to_numeric(df_stats['concentration_lo'], errors='coerce') + pd.to_numeric(df_stats['concentration_hi'], errors='coerce')) / 2.0
        else:
            # as a last resort, use the dataframe index
            x = pd.Series(range(len(df_stats)))

        pct = pd.to_numeric(df_stats.get('pct_selected', pd.Series([0]*len(df_stats))), errors='coerce').fillna(0.0)

        # Handle zeros / non-positive concentrations for log-scaling by mapping
        # them to a small positive epsilon for plotting. Keep original x for labels.
        x_plot = x.fillna(0.0).copy()
        small_eps = 1e-4
        x_plot = x_plot.where(x_plot > 0, small_eps)
        ax1.plot(x_plot, pct, marker='o', color='tab:blue', label='pct_selected')
        ax1.set_xscale('log')
        ax1.set_xlabel('Concentration (nM)')
        ax1.set_ylabel('Pct Selected', color='tab:blue')
        ax1.tick_params(axis='y', labelcolor='tab:blue')

        ax2 = ax1.twinx()
        median_like = pd.to_numeric(df_stats.get('median_likelihood', pd.Series([np.nan]*len(df_stats))), errors='coerce')
        ax2.plot(x_plot, median_like, marker='s', color='tab:orange', label='median_likelihood')
        ax2.set_ylabel('Median Likelihood', color='tab:orange')
        ax2.tick_params(axis='y', labelcolor='tab:orange')

        plt.title(f'Concentration dependence - {cell_line} (binned)')
        fig.tight_layout()
        out = Path(results_dir) / f'concentration_dependence_{str(cell_line)}.png'
        fig.savefig(out, dpi=150, bbox_inches='tight')
        plt.close(fig)
        print(f'Saved concentration dependence plot to: {out}')


if __name__ == '__main__':
    base_folder = r'\\nasroger.phys.tue.nl\Roger Riera\9 - Receptor mobility perturbations\Paper\DeepSPT_Results\Cetuximab_EGF_Experiments'
    selector = UMAPTrackSelector(base_folder)
    # default behavior: compute UMAP, show interactive selector, run analyses
    selector.run()
"""
Pattern-Based Aggregate Detection Across All Cell Lines
=========================================================

This script identifies potential aggregate tracks across all cell lines using
the discriminating feature patterns found in the HCC827 interactive analysis:

Key patterns of aggregates:
- High pval (p-value, Cohen's d: 2.546)
- High Volume (Cohen's d: 1.783)
- High avgMSD (Cohen's d: 1.481)
- High perc_ND (Cohen's d: 1.457)
- High BroadnessSL (Cohen's d: 1.306)
- Low perc_SD (Cohen's d: -1.155)
- High maxSL (Cohen's d: 1.080)
- Low confinement_ratio (Cohen's d: -1.017)
- Low minSL (Cohen's d: -0.962)
- Low logEfficiency (Cohen's d: -0.854)

Instead of thresholding, we create an "aggregate likelihood score" by:
1. Z-scoring each feature across all tracks
2. Creating weighted composite score based on Cohen's d values
3. Ranking tracks by their aggregate likelihood

Usage:
------
detector = PatternBasedAggregateDetector(base_folder, output_dir)
detector.analyze_all_cell_lines()
detector.visualize_results()

Author: Pattern-based aggregate detection
Date: February 15, 2026
"""

import sys
import os
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from thesis.utils.visualization import setup_plot_style, FONT_SIZES
from utils import setup_plot_style
setup_plot_style('paper')
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from scipy import stats
from scipy.spatial.distance import pdist, squareform
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import shortest_path
from umap import UMAP
import seaborn as sns
import re

# Add parent directory to path
sys.path.append(str(Path(__file__).parent.parent))
from umap_analysis.cetuximab_egf_umap_analysis import load_all_tracks_data, sort_experiments_by_concentration


class PatternBasedAggregateDetector:
    """Detect aggregates using patterns from HCC827 analysis."""
    
    def __init__(self, base_folder, output_dir):
        """
        Initialize detector.
        
        Parameters:
        -----------
        base_folder : Path or str
            Base folder with cell line data
        output_dir : Path or str
            Output directory for results
        """
        self.base_folder = Path(base_folder)
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        # Feature patterns from HCC827 analysis (feature: Cohen's d)
        # Using ALL statistically significant features (p < 0.05), sorted by absolute Cohen's d
        self.feature_patterns = {
            'pval': 2.546,                    # Positive (higher is aggregate-like)
            'Volume': 1.783,                  # Positive
            'avgMSD': 1.481,                  # Positive
            'perc_ND': 1.457,                 # Positive
            'BroadnessSL': 1.306,            # Positive
            'perc_SD': -1.155,                # Negative (lower is aggregate-like)
            'maxSL': 1.080,                   # Positive
            'confinement_ratio': -1.017,      # Negative
            'minSL': -0.962,                  # Negative
            'logEfficiency': -0.854,          # Negative
            'Efficiency': -0.840,             # Negative
            'simSeq': -0.822,                 # Negative
            'stdSequence': -0.814,            # Negative
            'meanSequence': -0.778,           # Negative
            'perc_CD': -0.768,                # Negative
            'medianSequence': -0.765,         # Negative
            'signDP': 0.733,                  # Positive
            'maxSequence': -0.723,            # Negative
            'AvgDP': 0.685,                   # Positive
            'num_changepoints': -0.677,       # Negative
            'log_concentration': 0.656,       # Positive
            'median_photon_count': -0.539,    # Negative
            't2': 0.535,                      # Positive
            'FractionSlow': -0.527,           # Negative
            't0': -0.450,                     # Negative
            'Kurtosis': -0.421,               # Negative
            'CoV': -0.414,                    # Negative
            't1': -0.361,                     # Negative
            'FractionFast': -0.314,           # Negative
            'perc_DM': -0.232,                # Negative
            'avgSL': 0.167,                   # Positive
            'MSDratio': -0.129,               # Negative
            'D': -0.078,                      # Negative
            'inst_msd_D': -0.052,             # Negative
            'Gaussianity': -0.014,            # Negative
        }
        
        self.all_results = []
        self.all_tracks = None
        self.cell_lines = []
        
    def analyze_all_cell_lines(self):
        """Analyze all available cell lines."""
        
        print(f"\n{'='*80}")
        print(f"PATTERN-BASED AGGREGATE DETECTION")
        print(f"{'='*80}")
        print(f"\nDetecting aggregates across all cell lines using patterns from HCC827 analysis")
        print(f"\nFeature patterns (Cohen's d from HCC827):")
        for feature, d in sorted(self.feature_patterns.items(), key=lambda x: abs(x[1]), reverse=True):
            direction = "↑ (higher)" if d > 0 else "↓ (lower)"
            print(f"  {feature:<25} {d:>7.3f} {direction}")
        
        # Find all cell line folders
        cell_line_folders = sorted([d for d in self.base_folder.glob('*') 
                                   if d.is_dir() and not d.name.startswith('UMAP') and not d.name.startswith('.')])
        
        if not cell_line_folders:
            print(f"ERROR: No cell line folders found in {self.base_folder}")
            return
        
        print(f"\n{'='*80}")
        print(f"Loading data from {len(cell_line_folders)} cell line(s)")
        print(f"{'='*80}\n")
        
        # Load and analyze each cell line
        all_dfs = []
        
        for cell_line_path in cell_line_folders:
            cell_line = cell_line_path.name
            print(f"\nProcessing {cell_line}...")
            
            try:
                df_tracks, feature_cols, _ = load_all_tracks_data(
                    str(self.base_folder),
                    cell_line=cell_line
                )
                
                print(f"  Loaded {len(df_tracks):,} tracks with {len(feature_cols)} features")

                # Ensure concentration fields are present and correct
                df_tracks = self._ensure_concentration(df_tracks, cell_line_path)

                # Calculate aggregate likelihood score
                df_tracks = self._calculate_aggregate_scores(df_tracks, feature_cols)
                
                df_tracks['cell_line'] = cell_line
                all_dfs.append(df_tracks)
                self.cell_lines.append(cell_line)
                
                print(f"  ✓ Scores calculated")
                
            except Exception as e:
                print(f"  ✗ Error: {e}")
                continue
        
        if not all_dfs:
            print(f"ERROR: No data loaded!")
            return
        
        # Combine all data
        self.all_tracks = pd.concat(all_dfs, ignore_index=True)
        
        print(f"\n{'='*80}")
        print(f"COMBINED DATASET")
        print(f"{'='*80}")
        print(f"Total tracks: {len(self.all_tracks):,}")
        print(f"Cell lines: {self.all_tracks['cell_line'].nunique()}")
        print(f"Aggregate likelihood score range: [{self.all_tracks['aggregate_likelihood'].min():.3f}, {self.all_tracks['aggregate_likelihood'].max():.3f}]")
        
        # Calculate percentiles for reference
        for pct in [50, 75, 90, 95, 99]:
            threshold = np.percentile(self.all_tracks['aggregate_likelihood'], pct)
            n_tracks = (self.all_tracks['aggregate_likelihood'] >= threshold).sum()
            print(f"  p{pct}: {threshold:.3f} ({n_tracks:,} tracks, {n_tracks/len(self.all_tracks)*100:.1f}%)")

        # Mark global aggregate predictions for p95 and p99
        thr_p95_global = np.percentile(self.all_tracks['aggregate_likelihood'], 95)
        thr_p99_global = np.percentile(self.all_tracks['aggregate_likelihood'], 99)
        thr_fixed_val = 0.99
        self.all_tracks['is_aggregate_p95'] = self.all_tracks['aggregate_likelihood'] >= thr_p95_global
        self.all_tracks['is_aggregate_p99'] = self.all_tracks['aggregate_likelihood'] >= thr_p99_global
        self.all_tracks['is_aggregate_0p99'] = self.all_tracks['aggregate_likelihood'] >= thr_fixed_val
        print(f"\nGlobal thresholds: p95={thr_p95_global:.4f}, p99={thr_p99_global:.4f}, fixed=0.99")

        # Create concentration-based summaries and plots per cell line and combined
        try:
            self._create_concentration_summaries()
        except Exception as e:
            print(f"Warning: failed to create concentration summaries: {e}")
        
    def _calculate_aggregate_scores(self, df_tracks, feature_cols):
        """
        Calculate aggregate likelihood score for each track.
        
        Parameters:
        -----------
        df_tracks : pd.DataFrame
            Track data
        feature_cols : list
            Feature column names
            
        Returns:
        --------
        pd.DataFrame : Input data with added aggregate likelihood scores
        """
        
        # Extract features available in the data from the known pattern list
        available_features = [f for f in self.feature_patterns.keys() if f in df_tracks.columns]

        if not available_features:
            raise ValueError(f"None of the pattern features found in data!")

        # Use only the top-N features by absolute Cohen's d (prefer the strongest patterns)
        TOP_N = 5
        features_sorted = sorted(available_features, key=lambda f: abs(self.feature_patterns[f]), reverse=True)
        features_to_use = features_sorted[:TOP_N]

        print(f"  Using top {len(features_to_use)} pattern features for scoring: {features_to_use}")
        
        # Z-score each feature (within this cell line)
        X = df_tracks[features_to_use].copy()
        
        # Drop rows with NaN or inf values
        X_clean = X.dropna()
        X_clean = X_clean[~np.isinf(X_clean).any(axis=1)]
        valid_indices = X_clean.index
        
        if len(valid_indices) == 0:
            print(f"  Warning: No valid data after removing inf/nan values")
            df_tracks['aggregate_likelihood'] = 0
            return df_tracks
        
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X_clean)
        
        # Create weighted score based on Cohen's d values
        # For positive Cohen's d: higher z-score = more aggregate-like
        # For negative Cohen's d: lower z-score = more aggregate-like (so negate)
        
        weights = np.array([self.feature_patterns[f] for f in features_to_use])
        
        # Sign adjustment: negative Cohen's d means we want lower values, so negate those
        direction = np.sign(weights)  # +1 if positive, -1 if negative
        weights_abs = np.abs(weights)  # Use absolute values for weighting magnitude
        
        # Apply direction to z-scores
        X_directed = X_scaled * direction.reshape(1, -1)
        
        # Weighted average (higher score = more aggregate-like)
        aggregate_scores = np.average(X_directed, axis=1, weights=weights_abs)
        
        # Normalize to 0-1 scale for easier interpretation
        score_min = np.percentile(aggregate_scores, 1)
        score_max = np.percentile(aggregate_scores, 99)
        aggregate_normalized = np.clip((aggregate_scores - score_min) / (score_max - score_min), 0, 1)
        
        # Add to dataframe
        df_tracks.loc[valid_indices, 'aggregate_likelihood'] = aggregate_normalized
        df_tracks['aggregate_likelihood'] = df_tracks['aggregate_likelihood'].fillna(0)
        
        return df_tracks

    def _ensure_concentration(self, df, cell_line_path):
        """Ensure `concentration` and `log_concentration` columns exist and are numeric.

        Tries several heuristics in order:
        - Use existing 'concentration' column if present
        - Parse 'experiment_condition' or 'experiment' style columns containing 'nM'
        - Parse the folder name for an '###nM' pattern
        - Otherwise fill with 0
        """
        df = df.copy()

        # If concentration column exists and numeric, coerce and return
        if 'concentration' in df.columns:
            try:
                df['concentration'] = pd.to_numeric(df['concentration'], errors='coerce')
            except Exception:
                df['concentration'] = df['concentration']
        else:
            # Try common columns that may hold experiment/folder names
            candidate_cols = [c for c in df.columns if 'experiment' in c.lower() or 'folder' in c.lower() or 'condition' in c.lower()]
            conc_vals = []
            if candidate_cols:
                for c in candidate_cols:
                    conc = df[c].astype(str).apply(self._extract_concentration_from_string)
                    if conc.notna().sum() > 0:
                        df['concentration'] = conc
                        break

            # Fallback: try to extract from the provided cell_line_path name
            if 'concentration' not in df.columns or df['concentration'].isna().all():
                folder_name = str(cell_line_path.name)
                extracted = self._extract_concentration_from_string(folder_name)
                if not pd.isna(extracted):
                    df['concentration'] = extracted

        # Final fallback: fill missing with 0
        if 'concentration' not in df.columns:
            df['concentration'] = 0.0
        df['concentration'] = pd.to_numeric(df['concentration'], errors='coerce').fillna(0.0)

        # Create log concentration for plotting (log10 with small offset)
        df['log_concentration'] = np.log10(df['concentration'] + 1e-4)

        return df

    def _extract_concentration_from_string(self, s):
        """Extract numeric concentration in nM from a string like '0001nM' or '0.01 nM'.

        Heuristics:
        - Look for number followed by 'nM'
        - If number has leading zeros like '0001', interpret as integer but if many leading zeros, scale by 1e-3 as a heuristic
        """
        if s is None:
            return np.nan
        s = str(s)
        m = re.search(r"(\d+\.?\d*)\s*nM", s, flags=re.IGNORECASE)
        if m:
            num = m.group(1)
            try:
                val = float(num)
                # Heuristic: if num contains leading zeros and length >=4, scale down
                if len(num) >= 4 and num.startswith('0'):
                    # interpret '0001' -> 0.001 nM as heuristic
                    val = float(int(num)) / (10 ** (len(num) - 3))
                return val
            except Exception:
                return np.nan
        # No match
        return np.nan

    def _create_concentration_summaries(self):
        """Create per-cell-line and combined concentration summaries and plots."""
        combined_summary = []
        for cl in sorted(self.all_tracks['cell_line'].unique()):
            df_cl = self.all_tracks[self.all_tracks['cell_line'] == cl].copy()
            if df_cl.empty:
                continue
            stats = []
            for conc in sorted(df_cl['concentration'].unique()):
                df_c = df_cl[df_cl['concentration'] == conc]
                n_total = len(df_c)
                if n_total == 0:
                    continue
                # compute per-cell-line thresholds at p95 and p99
                thr95 = np.percentile(df_cl['aggregate_likelihood'].values, 95)
                thr99 = np.percentile(df_cl['aggregate_likelihood'].values, 99)
                n_agg95 = (df_c['aggregate_likelihood'] >= thr95).sum()
                n_agg99 = (df_c['aggregate_likelihood'] >= thr99).sum()
                pct_agg95 = n_agg95 / n_total * 100
                pct_agg99 = n_agg99 / n_total * 100
                median_lik = np.median(df_c['aggregate_likelihood'])
                stats.append({
                    'cell_line': cl,
                    'concentration': conc,
                    'n_total': n_total,
                    'n_aggregates_p95': int(n_agg95),
                    'pct_aggregates_p95': float(pct_agg95),
                    'n_aggregates_p99': int(n_agg99),
                    'pct_aggregates_p99': float(pct_agg99),
                    'n_aggregates_0p99': int((df_c['aggregate_likelihood'] >= 0.99).sum()),
                    'pct_aggregates_0p99': float((df_c['aggregate_likelihood'] >= 0.99).sum() / n_total * 100),
                    'median_likelihood': float(median_lik)
                })
            # build dataframe and rename columns for p95/p99
            df_stats = pd.DataFrame(stats)
            # If pct columns not present (old code), try to fill
            if 'pct_aggregates' in df_stats.columns:
                # legacy single threshold column, promote to p95
                if 'pct_aggregates_p95' not in df_stats.columns:
                    df_stats['pct_aggregates_p95'] = df_stats['pct_aggregates']
            # ensure pct_aggregates_p99 exists
            if 'pct_aggregates_p99' not in df_stats.columns:
                if 'pct_aggregates' in df_stats.columns:
                    df_stats['pct_aggregates_p99'] = df_stats['pct_aggregates']
                else:
                    df_stats['pct_aggregates_p99'] = 0.0
            if df_stats.empty:
                continue
            # Save csv per cell line
            out_csv = self.output_dir / f'{cl}_concentration_summary.csv'
            df_stats.to_csv(out_csv, index=False)
            print(f'   ✓ Saved concentration summary for {cl} -> {out_csv.name}')
            combined_summary.append(df_stats.assign(cell_line=cl))
            # Plot (show both p95 and p99)
            self._plot_concentration_dependence(df_stats, cl)

        # Combined summary
        if combined_summary:
            df_comb = pd.concat(combined_summary, ignore_index=True)
            out_csv = self.output_dir / 'combined_concentration_summary.csv'
            df_comb.to_csv(out_csv, index=False)
            print(f'   ✓ Saved combined concentration summary -> {out_csv.name}')
            # Plot overall median likelihood vs concentration (grouped)
            plt.figure(figsize=(7,5))
            sns.lineplot(data=df_comb, x='concentration', y='median_likelihood', hue='cell_line', marker='o')
            plt.xscale('log')
            plt.xlabel('Concentration (nM, log)')
            plt.ylabel('Median Aggregate Likelihood')
            plt.title('Median Aggregate Likelihood vs Concentration (combined)')
            plt.tight_layout()
            plt.savefig(self.output_dir / 'combined_median_likelihood_vs_concentration.png', dpi=150)
            plt.close()

            # Combined cell-lines plot (percent aggregates) without likelihood subplot
            try:
                plt.figure(figsize=(8,5))
                # Plot p95 percentages
                sns.lineplot(data=df_comb, x='concentration', y='pct_aggregates_p95', hue='cell_line', marker='o')
                # Overlay p99 as dashed lines and fixed 0.99 as dotted
                for cl in df_comb['cell_line'].unique():
                    df_cl = df_comb[df_comb['cell_line'] == cl].sort_values('concentration')
                    plt.plot(df_cl['concentration'], df_cl['pct_aggregates_p99'], linestyle='--', marker='x', label=f'{cl} p99')
                    if 'pct_aggregates_0p99' in df_cl.columns:
                        plt.plot(df_cl['concentration'], df_cl['pct_aggregates_0p99'], linestyle=':', marker='s', label=f'{cl} 0.99')
                plt.xscale('log')
                plt.xlabel('Concentration (nM, log)')
                plt.ylabel('% Aggregates')
                plt.title('Percent Aggregates vs Concentration (combined, p95 solid / p99 dashed)')
                plt.tight_layout()
                plt.savefig(self.output_dir / 'combined_celllines_pct_aggregates.png', dpi=150)
                plt.close()
                print(f'   ✓ Saved combined cell-lines percent-aggregates plot -> combined_celllines_pct_aggregates.png')
            except Exception as e:
                print(f'   Warning: failed to create combined cell-lines concentration plot: {e}')

    def _plot_concentration_dependence(self, df_stats, cell_line):
        """Plot concentration dependence for a single cell line.

        df_stats should have columns: concentration, pct_aggregates, median_likelihood
        """
        try:
            df_plot = df_stats.copy()
            # Ensure concentrations are numeric and sorted
            df_plot['concentration'] = pd.to_numeric(df_plot['concentration'], errors='coerce').fillna(0.0)
            df_plot = df_plot.sort_values('concentration')

            fig, axes = plt.subplots(1, 2, figsize=(12, 5))

            # % aggregates (plot p95, p99 and fixed 0.99) - x log, y linear
            ax = axes[0]
            # Fallbacks: accept older 'pct_aggregates' column as p95 if present
            if 'pct_aggregates_p95' not in df_plot.columns and 'pct_aggregates' in df_plot.columns:
                df_plot['pct_aggregates_p95'] = df_plot['pct_aggregates']
            # Ensure columns exist
            df_plot['pct_aggregates_p95'] = pd.to_numeric(df_plot.get('pct_aggregates_p95', 0.0), errors='coerce').fillna(0.0)
            df_plot['pct_aggregates_p99'] = pd.to_numeric(df_plot.get('pct_aggregates_p99', 0.0), errors='coerce').fillna(0.0)
            df_plot['pct_aggregates_0p99'] = pd.to_numeric(df_plot.get('pct_aggregates_0p99', 0.0), errors='coerce').fillna(0.0)

            conc_x = df_plot['concentration'].replace(0, 1e-4)
            ax.plot(conc_x, df_plot['pct_aggregates_p95'], marker='o', color='darkorange', linewidth=2, label='p95')
            ax.plot(conc_x, df_plot['pct_aggregates_p99'], marker='x', color='tab:blue', linewidth=2, linestyle='--', label='p99')
            # fixed threshold 0.99 (dotted) if present
            if df_plot['pct_aggregates_0p99'].sum() > 0:
                ax.plot(conc_x, df_plot['pct_aggregates_0p99'], marker='s', color='purple', linewidth=1.5, linestyle=':', label='0.99')

            ax.set_xscale('log')
            ax.set_xlabel('Concentration (nM, log)')
            ax.set_ylabel('% Aggregates')
            ax.set_title(f'{cell_line} - Aggregate Prevalence vs Concentration')
            ax.grid(True, which='both', alpha=0.3)
            ax.legend()

            # Median likelihood vs concentration
            ax = axes[1]
            ax.plot(df_plot['concentration'].replace(0, 1e-4), df_plot['median_likelihood'], marker='s', color='green', linewidth=2)
            ax.set_xscale('log')
            ax.set_xlabel('Concentration (nM, log)')
            ax.set_ylabel('Median Aggregate Likelihood')
            ax.set_title(f'{cell_line} - Median Likelihood vs Concentration')
            ax.grid(True, which='both', alpha=0.3)

            plt.tight_layout()
            out_png = self.output_dir / f'{cell_line}_concentration_plot.png'
            plt.savefig(out_png, dpi=150, bbox_inches='tight')
            plt.close()
            print(f'   ✓ Saved concentration plot for {cell_line} -> {out_png.name}')
        except Exception as e:
            print(f'   Warning: failed to plot concentration dependence for {cell_line}: {e}')
    
    def _detect_aggregates_unsupervised(self):
        """
        Detect aggregates using unsupervised density-based clustering on UMAP embeddings.
        Uses Local Outlier Factor (LOF) and Isolation Forest for anomaly detection.
        """
        try:
            from sklearn.neighbors import LocalOutlierFactor
            from sklearn.ensemble import IsolationForest
        except ImportError:
            print("  Warning: sklearn anomaly detection modules not available, skipping unsupervised detection")
            return
        
        # Get UMAP coordinates that have valid data
        valid_mask = self.all_tracks['umap_combined_1'].notna() & self.all_tracks['umap_combined_2'].notna()
        valid_indices = self.all_tracks[valid_mask].index
        
        if valid_mask.sum() < 50:
            print("  Warning: Not enough valid UMAP coordinates for unsupervised detection")
            return
        
        X_umap = self.all_tracks.loc[valid_indices, ['umap_combined_1', 'umap_combined_2']].values
        
        # Remove any remaining inf/nan
        finite_mask = np.isfinite(X_umap).all(axis=1)
        X_umap = X_umap[finite_mask]
        valid_indices_finite = valid_indices[finite_mask]
        
        if X_umap.shape[0] < 50:
            print("  Warning: Not enough valid UMAP coordinates after cleaning inf/nan")
            return
        
        # Method 1: Local Outlier Factor (detects local density anomalies)
        lof = LocalOutlierFactor(n_neighbors=min(20, X_umap.shape[0] - 1), contamination=0.1)
        lof_scores = lof.fit_predict(X_umap)
        lof_scores_normalized = -lof.negative_outlier_factor_  # Invert so higher = more anomalous
        lof_scores_normalized = (lof_scores_normalized - lof_scores_normalized.min()) / (lof_scores_normalized.max() - lof_scores_normalized.min() + 1e-10)
        
        # Method 2: Isolation Forest (detects points far from the majority)
        iso_forest = IsolationForest(contamination=0.1, random_state=42)
        iso_forest.fit(X_umap)
        iso_scores = iso_forest.score_samples(X_umap)
        iso_scores_normalized = 1.0 / (1.0 + np.exp(iso_scores))  # Sigmoid to 0-1
        iso_scores_normalized = (iso_scores_normalized - iso_scores_normalized.min()) / (iso_scores_normalized.max() - iso_scores_normalized.min() + 1e-10)
        
        # Combine scores
        unsupervised_scores = (lof_scores_normalized + iso_scores_normalized) / 2
        
        # Store in dataframe
        self.all_tracks['unsupervised_aggregate_score'] = np.nan
        self.all_tracks.loc[valid_indices_finite, 'unsupervised_aggregate_score'] = unsupervised_scores
        
        # Calculate percentiles
        print("\n  Unsupervised Aggregate Score Statistics:")
        print(f"    Mean: {unsupervised_scores.mean():.3f}")
        print(f"    Median: {np.median(unsupervised_scores):.3f}")
        print(f"    Std: {unsupervised_scores.std():.3f}")
        for pct in [75, 90, 95, 99]:
            threshold = np.percentile(unsupervised_scores, pct)
            n_tracks = (unsupervised_scores >= threshold).sum()
            print(f"    p{pct}: {threshold:.3f} ({n_tracks:,} tracks, {n_tracks/len(unsupervised_scores)*100:.1f}%)")
    
    def _detect_aggregates_trajectory(self):
        """
        Detect aggregates using trajectory/progression methods.
        Implements: DPT, Principal Curves, kNN ordering, and Local PCA.
        Only processes C1 channel (C0 does not aggregate).
        For very large datasets (>100k), uses intelligent subsampling.
        """
        print("\nDetecting aggregates using trajectory/progression methods...")
        print("  Filtering for C1 channel only (C0 does not aggregate)...")
        
        try:
            from sklearn.neighbors import NearestNeighbors
        except ImportError:
            print("  Warning: sklearn not available for trajectory detection")
            return
        
        # Filter to C1 channel only
        if 'channel' not in self.all_tracks.columns:
            print("  Warning: 'channel' column not found in data")
            return
        
        df_c1 = self.all_tracks[self.all_tracks['channel'] == 'C1'].copy()
        if len(df_c1) == 0:
            print("  Warning: No C1 channel data found")
            return
        
        print(f"  Processing {len(df_c1):,} C1 tracks...")
        
        # Get feature matrix (clean)
        exclude_cols = {'cell_line', 'aggregate_likelihood', 'unsupervised_aggregate_score',
                       'umap_1', 'umap_2', 'umap_combined_1', 'umap_combined_2',
                       'experiment_condition', 'channel', 'track_id', 'cell_id'}
        
        feature_cols = [col for col in df_c1.columns 
                       if col not in exclude_cols and df_c1[col].dtype in [np.float64, np.float32, np.int64, np.int32]]
        
        # Clean data
        df_clean = df_c1[feature_cols].copy()
        df_clean = df_clean.dropna()
        df_clean = df_clean[~np.isinf(df_clean).any(axis=1)]
        
        if df_clean.shape[0] < 20:
            print("  Warning: Not enough clean C1 data for trajectory detection")
            return
        
        X = df_clean.values
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)
        
        # Initialize output columns (for ALL tracks)
        self.all_tracks['dpt_pseudotime'] = np.nan
        self.all_tracks['principal_curve_projection'] = np.nan
        self.all_tracks['knn_progression_index'] = np.nan
        self.all_tracks['pca_progression_index'] = np.nan
        
        # For very large datasets, use subsampling for memory efficiency
        use_subsample = X_scaled.shape[0] > 100000
        if use_subsample:
            print(f"  Large dataset detected ({X_scaled.shape[0]:,} tracks). Using stratified subsampling...")
            # Subsample to ~50k points for trajectory computation
            n_subsample = min(50000, X_scaled.shape[0])
            subsample_idx = np.random.choice(X_scaled.shape[0], size=n_subsample, replace=False)
            X_sub = X_scaled[subsample_idx]
        else:
            X_sub = X_scaled
            subsample_idx = None
        
        # === Method 1: Diffusion Pseudotime (DPT) ===
        print("  Computing Diffusion Pseudotime (DPT)...")
        try:
            dpt_scores_sub = self._compute_dpt(X_sub)
            if use_subsample:
                # Interpolate to full dataset using kNN
                dpt_scores = self._interpolate_scores(X_scaled, X_sub, dpt_scores_sub, subsample_idx)
            else:
                dpt_scores = dpt_scores_sub
            self.all_tracks.loc[df_clean.index, 'dpt_pseudotime'] = dpt_scores
            print(f"    ✓ DPT scores computed (range: [{dpt_scores.min():.3f}, {dpt_scores.max():.3f}])")
        except Exception as e:
            print(f"    ✗ DPT failed: {e}")
        
        # === Method 2: Principal Curves ===
        print("  Computing Principal Curves...")
        try:
            pc_scores = self._compute_principal_curves(X_scaled)
            self.all_tracks.loc[df_clean.index, 'principal_curve_projection'] = pc_scores
            print(f"    ✓ Principal curve scores computed (range: [{pc_scores.min():.3f}, {pc_scores.max():.3f}])")
        except Exception as e:
            print(f"    ✗ Principal curves failed: {e}")
        
        # === Method 3: kNN Graph Ordering (optimized for large datasets) ===
        print("  Computing kNN progression index...")
        try:
            knn_scores = self._compute_knn_progression_fast(X_scaled)
            self.all_tracks.loc[df_clean.index, 'knn_progression_index'] = knn_scores
            print(f"    ✓ kNN scores computed (range: [{knn_scores.min():.3f}, {knn_scores.max():.3f}])")
        except Exception as e:
            print(f"    ✗ kNN progression failed: {e}")
        
        # === Method 4: Local PCA Ordering ===
        print("  Computing PCA-based progression index...")
        try:
            pca_scores = self._compute_pca_progression(X_scaled)
            self.all_tracks.loc[df_clean.index, 'pca_progression_index'] = pca_scores
            print(f"    ✓ PCA scores computed (range: [{pca_scores.min():.3f}, {pca_scores.max():.3f}])")
        except Exception as e:
            print(f"    ✗ PCA progression failed: {e}")
    
    def _interpolate_scores(self, X_full, X_sub, scores_sub, subsample_idx):
        """Interpolate scores from subsampled data to full dataset using kNN."""
        from sklearn.neighbors import NearestNeighbors
        
        # Build kNN on full data, find nearest neighbors in subsampled data
        nbrs = NearestNeighbors(n_neighbors=3, algorithm='ball_tree').fit(X_sub)
        distances, indices = nbrs.kneighbors(X_full)
        
        # Inverse distance weighting
        scores_full = np.zeros(X_full.shape[0])
        for i in range(X_full.shape[0]):
            if distances[i, 0] < 1e-6:  # Exact match
                scores_full[i] = scores_sub[indices[i, 0]]
            else:
                weights = 1.0 / (distances[i] + 1e-10)
                scores_full[i] = np.sum(weights * scores_sub[indices[i]]) / np.sum(weights)
        
        return scores_full
    
    def _compute_dpt(self, X):
        """
        Compute Diffusion Pseudotime efficiently using sparse matrices.
        Uses kNN graph to build diffusion kernel without storing dense matrix.
        """
        from sklearn.neighbors import NearestNeighbors
        from scipy.sparse import csr_matrix
        from scipy.sparse.linalg import eigsh
        
        n_neighbors = min(15, X.shape[0] - 1)
        
        # Build kNN graph
        nbrs = NearestNeighbors(n_neighbors=n_neighbors, algorithm='ball_tree').fit(X)
        distances, knn_indices = nbrs.kneighbors(X)
        
        # Build sparse diffusion matrix
        sigma = np.median(distances[:, -1])  # Adaptive bandwidth
        n_samples = X.shape[0]
        
        # Create sparse matrix using COO format
        row_indices = []
        col_indices = []
        data = []
        
        for i in range(n_samples):
            for j, dist in zip(knn_indices[i], distances[i]):
                weight = np.exp(-dist**2 / (2 * sigma**2))
                row_indices.append(i)
                col_indices.append(j)
                data.append(weight)
        
        W = csr_matrix((data, (row_indices, col_indices)), shape=(n_samples, n_samples))
        
        # Make symmetric
        W = (W + W.T) / 2
        
        # Row normalize to create transition matrix
        row_sums = np.array(W.sum(axis=1)).flatten()
        row_sums[row_sums == 0] = 1  # Avoid division by zero
        row_inv = 1.0 / row_sums
        P = W.multiply(row_inv[:, np.newaxis])
        
        # Compute eigenvalues/eigenvectors of sparse matrix
        try:
            # Compute a few eigenvalues - use 'LM' (largest magnitude) and k=min(3, n-2)
            k_eigs = min(3, n_samples - 2)
            if k_eigs >= 2:
                eigvals, eigvecs = eigsh(P, k=k_eigs, which='LM', maxiter=300)
                # Use second largest eigenvalue (first is trivial ~1)
                idx = np.argsort(np.real(eigvals))[::-1]
                pseudotime = np.real(eigvecs[:, idx[1]])
            else:
                # Fallback if too few eigenvectors
                centroid = X.mean(axis=0)
                pseudotime = np.linalg.norm(X - centroid, axis=1)
            
            # Normalize to 0-1
            pseudotime = (pseudotime - pseudotime.min()) / (pseudotime.max() - pseudotime.min() + 1e-10)
        except Exception as e:
            # Fallback: use distance from centroid
            centroid = X.mean(axis=0)
            pseudotime = np.linalg.norm(X - centroid, axis=1)
            pseudotime = (pseudotime - pseudotime.min()) / (pseudotime.max() - pseudotime.min() + 1e-10)
        
        return pseudotime
    
    def _compute_principal_curves(self, X):
        """Compute principal curve projection."""
        # Simple approximation: PCA + projection onto first 2 PCs, then distance from center
        pca = PCA(n_components=min(2, X.shape[1]))
        X_pca = pca.fit_transform(X)
        
        # Distance from center in PC space
        center = X_pca.mean(axis=0)
        distances = np.linalg.norm(X_pca - center, axis=1)
        
        # Normalize to 0-1
        projection = (distances - distances.min()) / (distances.max() - distances.min() + 1e-10)
        
        return projection
    
    def _compute_knn_progression_fast(self, X):
        """
        Compute progression index based on kNN local density (fast vectorized version).
        Uses only mean distance to k neighbors - much faster than building full graph.
        """
        from sklearn.neighbors import NearestNeighbors
        
        # Use smaller k for speed on large datasets
        n_neighbors = min(10, X.shape[0] - 1)
        
        # Build kNN graph
        nbrs = NearestNeighbors(n_neighbors=n_neighbors, algorithm='ball_tree', n_jobs=-1).fit(X)
        distances, _ = nbrs.kneighbors(X)
        
        # Use mean distance to neighbors (faster than computing full graph)
        # Exclude self (first distance is 0)
        avg_neighbor_dist = np.mean(distances[:, 1:], axis=1)
        
        # Normalize to 0-1: high density (low distance) = 0, low density (high distance) = 1
        # This makes outliers (aggregates) have high progression scores
        min_dist = avg_neighbor_dist.min()
        max_dist = avg_neighbor_dist.max()
        
        if max_dist > min_dist:
            progression = (avg_neighbor_dist - min_dist) / (max_dist - min_dist)
        else:
            progression = np.ones_like(avg_neighbor_dist)
        
        return progression
    
    def _compute_knn_progression(self, X):
        """Compute progression index based on kNN graph density."""
        from sklearn.neighbors import NearestNeighbors
        
        n_neighbors = min(20, X.shape[0] - 1)
        
        # Build kNN graph
        nbrs = NearestNeighbors(n_neighbors=n_neighbors, algorithm='ball_tree').fit(X)
        distances, _ = nbrs.kneighbors(X)
        
        # Average distance to neighbors
        avg_neighbor_dist = distances[:, 1:].mean(axis=1)  # Exclude self
        
        # Invert: high distance = likely to be aggregate (isolated from main mass)
        progression = 1.0 - (avg_neighbor_dist - avg_neighbor_dist.min()) / (avg_neighbor_dist.max() - avg_neighbor_dist.min() + 1e-10)
        
        return progression
    
    def _compute_pca_progression(self, X):
        """Compute progression based on PCA."""
        pca = PCA(n_components=min(3, X.shape[1]))
        X_pca = pca.fit_transform(X)
        
        # Use PC1 as progression (sorted and normalized)
        progression = X_pca[:, 0]
        progression = (progression - progression.min()) / (progression.max() - progression.min() + 1e-10)
        
        return progression
    
    def visualize_results(self):
        """Create visualizations of results across all cell lines."""
        
        if self.all_tracks is None:
            print("ERROR: No data to visualize! Run analyze_all_cell_lines() first.")
            return
        
        print(f"\n{'='*80}")
        print(f"CREATING VISUALIZATIONS")
        print(f"{'='*80}\n")
        
        # 0. Compute UMAP embeddings (per cell line and combined)
        print("\nComputing UMAP embeddings...")
        self._compute_umap_per_cell_lines()
        self._compute_umap_combined()
        print("✓ UMAP embeddings computed")
        
        # 0b. Compute unsupervised aggregate detection (density-based)
        print("\nDetecting aggregates using unsupervised density clustering...")
        self._detect_aggregates_unsupervised()
        print("✓ Unsupervised detection complete")
        
        # 0c. Compute trajectory-based progression scores
        print("\nComputing trajectory-based progression scores...")
        self._detect_aggregates_trajectory()
        print("✓ Trajectory detection complete")
        
        # 0d. Visualize trajectory detection results
        print("\nCreating trajectory visualization plots...")
        self._plot_trajectory_methods_comparison()
        self._plot_trajectory_density_analysis()
        self._plot_trajectory_correlations()
        print("✓ Trajectory plots created")
        
        # 1. Distribution of aggregate likelihood scores
        self._plot_likelihood_distribution()

        # 1b. UMAP plots showing predicted aggregates at p95 and p99
        print("\nCreating UMAP plots for predicted aggregates (p95 and p99)...")
        try:
            self._plot_umap_with_predictions()
        except Exception as e:
            print(f"Warning: failed to create UMAP prediction plots: {e}")
        
        # 2. Per-cell-line comparison
        self._plot_per_cell_line_comparison()
        
        # 3. Top aggregates by cell line
        self._plot_top_aggregates_per_cell_line()
        
        # 4. Feature correlation with aggregate likelihood
        self._plot_feature_correlation_with_likelihood()
        
        # 5. UMAP visualizations
        self._plot_umap_per_cell_line()
        self._plot_umap_combined()
        self._plot_umap_per_cell_line_by_channel()
        self._plot_umap_combined_by_channel()
        
        # 5b. Compare supervised vs unsupervised detection
        self._plot_supervised_vs_unsupervised()
        
        # 6. Feature histograms colored by aggregate likelihood
        self._plot_feature_histograms()
        
        print(f"\n✓ Visualizations complete")
    
    def _compute_umap_combined(self):
        """Compute UMAP on all tracks combined."""
        print("  Computing UMAP on combined data...")
        
        # Prepare features for UMAP - only numeric columns
        exclude_cols = {'cell_line', 'aggregate_likelihood', 'umap_1', 'umap_2',
                       'umap_combined_1', 'umap_combined_2', 'log_concentration',
                       'experiment_condition'}  # Exclude string columns
        
        feature_cols = [col for col in self.all_tracks.columns 
                       if col not in exclude_cols and self.all_tracks[col].dtype in [np.float64, np.float32, np.int64, np.int32]]
        
        # Add log_concentration if it exists
        if 'log_concentration' in self.all_tracks.columns:
            feature_cols.append('log_concentration')
        
        print(f"    Using {len(feature_cols)} numeric features for UMAP")
        
        # Create a copy and drop rows with inf/nan in feature columns
        df_clean = self.all_tracks[feature_cols + ['cell_line', 'aggregate_likelihood']].copy()
        df_clean = df_clean.dropna()
        df_clean = df_clean[~np.isinf(df_clean[feature_cols]).any(axis=1)]
        
        print(f"    Retained {df_clean.shape[0]}/{self.all_tracks.shape[0]} tracks after removing inf/nan values")
        
        X = df_clean[feature_cols].values
        
        # Standardize features
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)
        
        # Compute UMAP with same parameters as interactive_aggregate_selector.py
        reducer = UMAP(
            n_neighbors=15,
            min_dist=0.1,
            n_components=2,
            random_state=42,
            n_jobs=-1,
            verbose=False
        )
        umap_coords = reducer.fit_transform(X_scaled)
        
        # Store UMAP coordinates back to original dataframe
        self.all_tracks.loc[df_clean.index, 'umap_combined_1'] = umap_coords[:, 0]
        self.all_tracks.loc[df_clean.index, 'umap_combined_2'] = umap_coords[:, 1]

    def _plot_umap_with_predictions(self):
        """Plot combined UMAP colored by predicted aggregate labels for p95 and p99."""
        if 'umap_combined_1' not in self.all_tracks.columns or 'umap_combined_2' not in self.all_tracks.columns:
            print("  UMAP coordinates not available for combined plotting")
            return

        for pct in ['p95', 'p99']:
            col = f'is_aggregate_{pct}'
            if col not in self.all_tracks.columns:
                print(f"  Column {col} missing, skipping")
                continue

            valid = self.all_tracks['umap_combined_1'].notna() & self.all_tracks['umap_combined_2'].notna()
            df_plot = self.all_tracks[valid].copy()

            fig, ax = plt.subplots(1, 1, figsize=(8, 6))
            # plot background points
            ax.scatter(df_plot[~df_plot[col]]['umap_combined_1'], df_plot[~df_plot[col]]['umap_combined_2'], s=8, c='lightgrey', alpha=0.5, label='non-aggregate')
            # plot predicted aggregates
            ax.scatter(df_plot[df_plot[col]]['umap_combined_1'], df_plot[df_plot[col]]['umap_combined_2'], s=12, c='red', alpha=0.8, label=f'predicted {pct}')
            ax.set_title(f'Combined UMAP - Predicted Aggregates ({pct})')
            ax.set_xlabel('UMAP 1')
            ax.set_ylabel('UMAP 2')
            ax.legend()
            out_png = self.output_dir / f'umap_combined_predicted_{pct}.png'
            plt.tight_layout()
            plt.savefig(out_png, dpi=150, bbox_inches='tight')
            plt.close()
            print(f'   ✓ Saved {out_png.name}')
        # Fixed 0.99 UMAP
        if 'is_aggregate_0p99' in self.all_tracks.columns:
            valid = self.all_tracks['umap_combined_1'].notna() & self.all_tracks['umap_combined_2'].notna()
            df_plot = self.all_tracks[valid].copy()
            fig, ax = plt.subplots(1, 1, figsize=(8, 6))
            ax.scatter(df_plot[~df_plot['is_aggregate_0p99']]['umap_combined_1'], df_plot[~df_plot['is_aggregate_0p99']]['umap_combined_2'], s=8, c='lightgrey', alpha=0.5, label='non-aggregate')
            ax.scatter(df_plot[df_plot['is_aggregate_0p99']]['umap_combined_1'], df_plot[df_plot['is_aggregate_0p99']]['umap_combined_2'], s=12, c='purple', alpha=0.8, label='predicted 0.99')
            ax.set_title('Combined UMAP - Predicted Aggregates (0.99)')
            ax.set_xlabel('UMAP 1')
            ax.set_ylabel('UMAP 2')
            ax.legend()
            out_png = self.output_dir / 'umap_combined_predicted_0p99.png'
            plt.tight_layout()
            plt.savefig(out_png, dpi=150, bbox_inches='tight')
            plt.close()
            print(f'   ✓ Saved {out_png.name}')
        
    def _compute_umap_per_cell_lines(self):
        """Compute UMAP for each cell line separately."""
        print("  Computing UMAP per cell line...")
        
        # Prepare features for UMAP - only numeric columns
        exclude_cols = {'cell_line', 'aggregate_likelihood', 'umap_1', 'umap_2',
                       'umap_combined_1', 'umap_combined_2', 'log_concentration',
                       'experiment_condition'}  # Exclude string columns
        
        feature_cols = [col for col in self.all_tracks.columns 
                       if col not in exclude_cols and self.all_tracks[col].dtype in [np.float64, np.float32, np.int64, np.int32]]
        
        # Add log_concentration if it exists
        if 'log_concentration' in self.all_tracks.columns:
            feature_cols.append('log_concentration')
        
        print(f"    Using {len(feature_cols)} numeric features for UMAP")
        
        # Initialize columns for per-cell-line UMAP coords
        self.all_tracks['umap_1'] = np.nan
        self.all_tracks['umap_2'] = np.nan
        
        scaler = StandardScaler()
        
        # Compute UMAP for each cell line
        for cell_line in self.cell_lines:
            cell_line_mask = self.all_tracks['cell_line'] == cell_line
            
            if cell_line_mask.sum() == 0:
                continue
            
            # Get cell line data and drop inf/nan
            df_cell = self.all_tracks[cell_line_mask][feature_cols + ['cell_line']].copy()
            df_cell = df_cell.dropna()
            df_cell = df_cell[~np.isinf(df_cell[feature_cols]).any(axis=1)]
            
            if df_cell.shape[0] == 0:
                print(f"    Warning: {cell_line} has no valid data after removing inf/nan")
                continue
            
            print(f"    {cell_line}: {df_cell.shape[0]} valid tracks")
            
            X = df_cell[feature_cols].values
            
            # Standardize features
            X_scaled = scaler.fit_transform(X)
            
            # Compute UMAP
            reducer = UMAP(
                n_neighbors=min(15, X_scaled.shape[0] - 1),  # Avoid too many neighbors for small datasets
                min_dist=0.1,
                n_components=2,
                random_state=42,
                n_jobs=-1,
                verbose=False
            )
            umap_coords = reducer.fit_transform(X_scaled)
            
            # Store UMAP coordinates back to original dataframe
            self.all_tracks.loc[df_cell.index, 'umap_1'] = umap_coords[:, 0]
            self.all_tracks.loc[df_cell.index, 'umap_2'] = umap_coords[:, 1]
    
    def _plot_umap_per_cell_line(self):
        """Plot UMAP for each cell line separately, colored by aggregate likelihood."""
        print("  Plotting per-cell-line UMAPs...")
        
        n_cell_lines = len(self.cell_lines)
        n_cols = 3
        n_rows = (n_cell_lines + n_cols - 1) // n_cols
        
        fig, axes = plt.subplots(n_rows, n_cols, figsize=(18, 5 * n_rows))
        if n_rows == 1:
            axes = axes.reshape(1, -1)
        axes = axes.flatten()
        
        for idx, cell_line in enumerate(self.cell_lines):
            ax = axes[idx]
            
            cell_line_data = self.all_tracks[self.all_tracks['cell_line'] == cell_line]
            
            if cell_line_data.shape[0] == 0:
                ax.text(0.5, 0.5, f'{cell_line}\n(No data)', ha='center', va='center', fontsize=FONT_SIZES['label'])
                ax.axis('off')
                continue
            
            # Create scatter plot colored by aggregate likelihood
            scatter = ax.scatter(
                cell_line_data['umap_1'],
                cell_line_data['umap_2'],
                c=cell_line_data['aggregate_likelihood'],
                cmap='RdYlGn_r',
                s=30,
                alpha=0.6,
                edgecolors='black',
                linewidth=0.3
            )
            
            ax.set_xlabel('UMAP 1', fontsize=FONT_SIZES['tick'])
            ax.set_ylabel('UMAP 2', fontsize=FONT_SIZES['tick'])
            ax.set_title(f'{cell_line} (n={cell_line_data.shape[0]})', fontsize=FONT_SIZES['label'], fontweight='bold')
            ax.grid(True, alpha=0.3)
            
            # Add colorbar
            cbar = plt.colorbar(scatter, ax=ax)
            cbar.set_label('Aggregate Likelihood', fontsize=FONT_SIZES['annotation'])
        
        # Hide extra subplots
        for idx in range(len(self.cell_lines), len(axes)):
            axes[idx].axis('off')
        
        plt.tight_layout()
        output_path = os.path.join(self.output_dir, 'umap_per_cell_line.png')
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        print(f"    Saved to {output_path}")
        plt.close()
    
    def _plot_umap_combined(self):
        """Plot UMAP with all tracks combined, colored by aggregate likelihood and cell line."""
        print("  Plotting combined UMAP...")
        
        fig, axes = plt.subplots(1, 2, figsize=(18, 8))
        
        # Plot 1: Colored by aggregate likelihood
        ax = axes[0]
        scatter = ax.scatter(
            self.all_tracks['umap_combined_1'],
            self.all_tracks['umap_combined_2'],
            c=self.all_tracks['aggregate_likelihood'],
            cmap='RdYlGn_r',
            s=30,
            alpha=0.6,
            edgecolors='black',
            linewidth=0.3
        )
        ax.set_xlabel('UMAP 1', fontsize=FONT_SIZES['label'])
        ax.set_ylabel('UMAP 2', fontsize=FONT_SIZES['label'])
        ax.set_title(f'Combined UMAP - Colored by Aggregate Likelihood (n={self.all_tracks.shape[0]})', 
                    fontsize=FONT_SIZES['tick'], fontweight='bold')
        ax.grid(True, alpha=0.3)
        cbar = plt.colorbar(scatter, ax=ax)
        cbar.set_label('Aggregate Likelihood', fontsize=FONT_SIZES['label'])
        
        # Plot 2: Colored by cell line
        ax = axes[1]
        
        # Create color map for cell lines
        colors = plt.cm.tab20(np.linspace(0, 1, len(self.cell_lines)))
        cell_line_colors = {cell_line: colors[i] for i, cell_line in enumerate(self.cell_lines)}
        
        for cell_line in self.cell_lines:
            cell_line_data = self.all_tracks[self.all_tracks['cell_line'] == cell_line]
            ax.scatter(
                cell_line_data['umap_combined_1'],
                cell_line_data['umap_combined_2'],
                c=[cell_line_colors[cell_line]],
                label=cell_line,
                s=30,
                alpha=0.6,
                edgecolors='black',
                linewidth=0.3
            )
        
        ax.set_xlabel('UMAP 1', fontsize=FONT_SIZES['label'])
        ax.set_ylabel('UMAP 2', fontsize=FONT_SIZES['label'])
        ax.set_title(f'Combined UMAP - Colored by Cell Line (n={self.all_tracks.shape[0]})', 
                    fontsize=FONT_SIZES['tick'], fontweight='bold')
        ax.grid(True, alpha=0.3)
        ax.legend(bbox_to_anchor=(1.05, 1), loc='upper left', fontsize=FONT_SIZES['annotation'], ncol=1)
        
        plt.tight_layout()
        output_path = os.path.join(self.output_dir, 'umap_combined.png')
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        print(f"    Saved to {output_path}")
        plt.close()
    
    def _plot_supervised_vs_unsupervised(self):
        """Compare supervised (pattern-based) vs unsupervised (density-based) aggregate detection."""
        print("  Comparing supervised vs unsupervised detection...")
        
        if 'unsupervised_aggregate_score' not in self.all_tracks.columns:
            print("    Warning: Unsupervised scores not computed, skipping comparison")
            return
        
        fig, axes = plt.subplots(2, 3, figsize=(18, 12))
        
        # Plot 1: Combined UMAP - Supervised scores
        ax = axes[0, 0]
        valid_mask = self.all_tracks['umap_combined_1'].notna()
        scatter = ax.scatter(
            self.all_tracks[valid_mask]['umap_combined_1'],
            self.all_tracks[valid_mask]['umap_combined_2'],
            c=self.all_tracks[valid_mask]['aggregate_likelihood'],
            cmap='RdYlGn_r',
            s=30,
            alpha=0.6,
            edgecolors='black',
            linewidth=0.3
        )
        ax.set_xlabel('UMAP 1', fontsize=FONT_SIZES['label'])
        ax.set_ylabel('UMAP 2', fontsize=FONT_SIZES['label'])
        ax.set_title('Supervised Detection\n(Pattern-Based Scoring)', fontsize=FONT_SIZES['label'], fontweight='bold')
        ax.grid(True, alpha=0.3)
        cbar = plt.colorbar(scatter, ax=ax)
        cbar.set_label('Likelihood Score', fontsize=FONT_SIZES['annotation'])
        
        # Plot 2: Combined UMAP - Unsupervised scores
        ax = axes[0, 1]
        unsup_valid_mask = self.all_tracks['unsupervised_aggregate_score'].notna()
        scatter = ax.scatter(
            self.all_tracks[unsup_valid_mask]['umap_combined_1'],
            self.all_tracks[unsup_valid_mask]['umap_combined_2'],
            c=self.all_tracks[unsup_valid_mask]['unsupervised_aggregate_score'],
            cmap='RdYlGn_r',
            s=30,
            alpha=0.6,
            edgecolors='black',
            linewidth=0.3
        )
        ax.set_xlabel('UMAP 1', fontsize=FONT_SIZES['label'])
        ax.set_ylabel('UMAP 2', fontsize=FONT_SIZES['label'])
        ax.set_title('Unsupervised Detection\n(Density-Based Clustering)', fontsize=FONT_SIZES['label'], fontweight='bold')
        ax.grid(True, alpha=0.3)
        cbar = plt.colorbar(scatter, ax=ax)
        cbar.set_label('Anomaly Score', fontsize=FONT_SIZES['annotation'])
        
        # Plot 3: Scatter plot comparing both methods
        ax = axes[0, 2]
        both_valid = valid_mask & unsup_valid_mask
        corr = np.corrcoef(
            self.all_tracks[both_valid]['aggregate_likelihood'],
            self.all_tracks[both_valid]['unsupervised_aggregate_score']
        )[0, 1]
        
        ax.scatter(
            self.all_tracks[both_valid]['aggregate_likelihood'],
            self.all_tracks[both_valid]['unsupervised_aggregate_score'],
            alpha=0.3,
            s=10
        )
        ax.set_xlabel('Supervised Score', fontsize=FONT_SIZES['label'], fontweight='bold')
        ax.set_ylabel('Unsupervised Score', fontsize=FONT_SIZES['label'], fontweight='bold')
        ax.set_title(f'Score Correlation\n(r={corr:.3f})', fontsize=FONT_SIZES['label'], fontweight='bold')
        ax.grid(True, alpha=0.3)
        # Add diagonal reference
        lims = [0, 1]
        ax.plot(lims, lims, 'r--', alpha=0.5, label='Perfect agreement')
        ax.legend()
        
        # Plot 4: Distribution comparison - Supervised
        ax = axes[1, 0]
        ax.hist(self.all_tracks[valid_mask]['aggregate_likelihood'], bins=100, color='steelblue', alpha=0.7, edgecolor='black')
        ax.axvline(np.median(self.all_tracks[valid_mask]['aggregate_likelihood']), color='red', linestyle='--', linewidth=2, label='Median')
        ax.set_xlabel('Score', fontsize=FONT_SIZES['label'], fontweight='bold')
        ax.set_ylabel('Count', fontsize=FONT_SIZES['label'])
        ax.set_title('Supervised Distribution', fontsize=FONT_SIZES['label'], fontweight='bold')
        ax.legend(fontsize=FONT_SIZES['annotation'])
        ax.grid(True, alpha=0.3, axis='y')
        
        # Plot 5: Distribution comparison - Unsupervised
        ax = axes[1, 1]
        ax.hist(self.all_tracks[unsup_valid_mask]['unsupervised_aggregate_score'], bins=100, color='orange', alpha=0.7, edgecolor='black')
        ax.axvline(np.median(self.all_tracks[unsup_valid_mask]['unsupervised_aggregate_score']), color='red', linestyle='--', linewidth=2, label='Median')
        ax.set_xlabel('Score', fontsize=FONT_SIZES['label'], fontweight='bold')
        ax.set_ylabel('Count', fontsize=FONT_SIZES['label'])
        ax.set_title('Unsupervised Distribution', fontsize=FONT_SIZES['label'], fontweight='bold')
        ax.legend(fontsize=FONT_SIZES['annotation'])
        ax.grid(True, alpha=0.3, axis='y')
        
        # Plot 6: Top tracks agreement
        ax = axes[1, 2]
        
        # Get top 5% from each method
        sup_threshold = self.all_tracks[valid_mask]['aggregate_likelihood'].quantile(0.95)
        unsup_threshold = self.all_tracks[unsup_valid_mask]['unsupervised_aggregate_score'].quantile(0.95)
        
        sup_top = (self.all_tracks['aggregate_likelihood'] >= sup_threshold).astype(int)
        unsup_top = (self.all_tracks['unsupervised_aggregate_score'] >= unsup_threshold).astype(int)
        
        # Create contingency table
        contingency = np.array([
            [(sup_top == 0) & (unsup_top == 0), (sup_top == 0) & (unsup_top == 1)],
            [(sup_top == 1) & (unsup_top == 0), (sup_top == 1) & (unsup_top == 1)]
        ], dtype=int)
        contingency_data = np.array([
            [contingency[0, 0].sum(), contingency[0, 1].sum()],
            [contingency[1, 0].sum(), contingency[1, 1].sum()]
        ])
        
        # Plot heatmap
        im = ax.imshow(contingency_data, cmap='Blues', aspect='auto')
        ax.set_xticks([0, 1])
        ax.set_yticks([0, 1])
        ax.set_xticklabels(['Not Top (Unsup)', 'Top (Unsup)'], fontsize=FONT_SIZES['annotation'])
        ax.set_yticklabels(['Not Top (Sup)', 'Top (Sup)'], fontsize=FONT_SIZES['annotation'])
        ax.set_title('Top 5% Agreement\n(Blue = More overlap)', fontsize=FONT_SIZES['label'], fontweight='bold')
        
        # Add text annotations
        for i in range(2):
            for j in range(2):
                text = ax.text(j, i, contingency_data[i, j],
                             ha="center", va="center", color="w", fontsize=FONT_SIZES['label'], fontweight='bold')
        
        plt.colorbar(im, ax=ax, label='Count')
        
        plt.tight_layout()
        output_path = os.path.join(self.output_dir, 'supervised_vs_unsupervised_comparison.png')
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        print(f"    Saved to {output_path}")
        plt.close()
    
    def _plot_umap_per_cell_line_by_channel(self):
        """Plot UMAP for each cell line separately, colored by channel."""
        print("  Plotting per-cell-line UMAPs (by channel)...")
        
        n_cell_lines = len(self.cell_lines)
        n_cols = 3
        n_rows = (n_cell_lines + n_cols - 1) // n_cols
        
        fig, axes = plt.subplots(n_rows, n_cols, figsize=(18, 5 * n_rows))
        if n_rows == 1:
            axes = axes.reshape(1, -1)
        axes = axes.flatten()
        
        channel_colors = {'C0': 'blue', 'C1': 'orange'}
        
        for idx, cell_line in enumerate(self.cell_lines):
            ax = axes[idx]
            
            cell_line_data = self.all_tracks[self.all_tracks['cell_line'] == cell_line]
            
            if cell_line_data.shape[0] == 0:
                ax.text(0.5, 0.5, f'{cell_line}\n(No data)', ha='center', va='center', fontsize=FONT_SIZES['label'])
                ax.axis('off')
                continue
            
            # Plot both channels
            for channel in ['C0', 'C1']:
                channel_data = cell_line_data[cell_line_data['channel'] == channel]
                if channel_data.shape[0] > 0:
                    ax.scatter(
                        channel_data['umap_1'],
                        channel_data['umap_2'],
                        c=channel_colors[channel],
                        label=f'{channel} (n={channel_data.shape[0]})',
                        s=30,
                        alpha=0.6,
                        edgecolors='black',
                        linewidth=0.3
                    )
            
            ax.set_xlabel('UMAP 1', fontsize=FONT_SIZES['tick'])
            ax.set_ylabel('UMAP 2', fontsize=FONT_SIZES['tick'])
            ax.set_title(f'{cell_line} (n={cell_line_data.shape[0]})', fontsize=FONT_SIZES['label'], fontweight='bold')
            ax.grid(True, alpha=0.3)
            ax.legend(fontsize=FONT_SIZES['annotation'])
        
        # Hide extra subplots
        for idx in range(len(self.cell_lines), len(axes)):
            axes[idx].axis('off')
        
        plt.tight_layout()
        output_path = os.path.join(self.output_dir, 'umap_per_cell_line_by_channel.png')
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        print(f"    Saved to {output_path}")
        plt.close()
    
    def _plot_umap_combined_by_channel(self):
        """Plot combined UMAP colored by channel and aggregate likelihood."""
        print("  Plotting combined UMAP (by channel)...")
        
        fig, axes = plt.subplots(1, 2, figsize=(18, 8))
        
        channel_colors = {'C0': 'blue', 'C1': 'orange'}
        
        # Plot 1: Colored by channel
        ax = axes[0]
        for channel in ['C0', 'C1']:
            channel_data = self.all_tracks[self.all_tracks['channel'] == channel]
            ax.scatter(
                channel_data['umap_combined_1'],
                channel_data['umap_combined_2'],
                c=channel_colors[channel],
                label=f'{channel} (n={channel_data.shape[0]})',
                s=30,
                alpha=0.6,
                edgecolors='black',
                linewidth=0.3
            )
        
        ax.set_xlabel('UMAP 1', fontsize=FONT_SIZES['label'])
        ax.set_ylabel('UMAP 2', fontsize=FONT_SIZES['label'])
        ax.set_title(f'Combined UMAP - Colored by Channel (n={self.all_tracks.shape[0]})', 
                    fontsize=FONT_SIZES['tick'], fontweight='bold')
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=FONT_SIZES['tick'])
        
        # Plot 2: Channel colored by aggregate likelihood
        ax = axes[1]
        
        # Create subplots for each channel
        for channel in ['C0', 'C1']:
            channel_data = self.all_tracks[self.all_tracks['channel'] == channel]
            scatter = ax.scatter(
                channel_data['umap_combined_1'],
                channel_data['umap_combined_2'],
                c=channel_data['aggregate_likelihood'],
                cmap='RdYlGn_r',
                s=30,
                alpha=0.6,
                edgecolors='black',
                linewidth=0.3,
                label=channel
            )
        
        ax.set_xlabel('UMAP 1', fontsize=FONT_SIZES['label'])
        ax.set_ylabel('UMAP 2', fontsize=FONT_SIZES['label'])
        ax.set_title(f'Combined UMAP - Colored by Aggregate Likelihood (n={self.all_tracks.shape[0]})', 
                    fontsize=FONT_SIZES['tick'], fontweight='bold')
        ax.grid(True, alpha=0.3)
        cbar = plt.colorbar(scatter, ax=ax)
        cbar.set_label('Aggregate Likelihood', fontsize=FONT_SIZES['label'])
        
        plt.tight_layout()
        output_path = os.path.join(self.output_dir, 'umap_combined_by_channel.png')
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        print(f"    Saved to {output_path}")
        plt.close()
    
    def _plot_feature_histograms(self):
        """Plot histograms of all features colored by aggregate likelihood."""
        print("  Plotting feature histograms...")
        
        # Get all numeric features (exclude metadata columns)
        exclude_cols = {'cell_line', 'aggregate_likelihood', 'umap_1', 'umap_2',
                       'umap_combined_1', 'umap_combined_2', 'log_concentration',
                       'experiment_condition', 'channel', 'track_id', 'cell_id'}
        
        feature_cols = [col for col in self.all_tracks.columns 
                       if col not in exclude_cols and self.all_tracks[col].dtype in [np.float64, np.float32, np.int64, np.int32]]
        
        # Remove features with no variation
        feature_cols = [col for col in feature_cols if self.all_tracks[col].std() > 0]
        
        n_features = len(feature_cols)
        n_cols = 5
        n_rows = (n_features + n_cols - 1) // n_cols
        
        fig, axes = plt.subplots(n_rows, n_cols, figsize=(20, 4 * n_rows))
        axes = axes.flatten()
        
        # Define likelihood bins for coloring
        likelihood_bins = [0, 0.25, 0.5, 0.75, 1.0]
        likelihood_labels = ['Low (0-0.25)', 'Medium-Low (0.25-0.5)', 'Medium-High (0.5-0.75)', 'High (0.75-1.0)']
        likelihood_colors = ['blue', 'cyan', 'orange', 'red']
        
        for idx, feature in enumerate(sorted(feature_cols)):
            ax = axes[idx]
            
            # Get valid data (no NaN or inf)
            data = self.all_tracks[[feature, 'aggregate_likelihood']].copy()
            data = data.dropna()
            data = data[~np.isinf(data[feature]).values]
            
            if data.shape[0] == 0:
                ax.text(0.5, 0.5, f'{feature}\n(No valid data)', ha='center', va='center', fontsize=FONT_SIZES['tick'])
                ax.axis('off')
                continue
            
            # Remove extreme outliers using IQR method
            Q1 = data[feature].quantile(0.25)
            Q3 = data[feature].quantile(0.75)
            IQR = Q3 - Q1
            
            # Define bounds (1.5*IQR is standard, but we can be more aggressive if needed)
            lower_bound = Q1 - 3 * IQR  # More permissive
            upper_bound = Q3 + 3 * IQR
            
            # Filter data
            data_filtered = data[(data[feature] >= lower_bound) & (data[feature] <= upper_bound)]
            
            if data_filtered.shape[0] < 10:
                ax.text(0.5, 0.5, f'{feature}\n(Insufficient data)', ha='center', va='center', fontsize=FONT_SIZES['tick'])
                ax.axis('off')
                continue
            
            # Discretize likelihood into bins
            data_filtered['likelihood_bin'] = pd.cut(data_filtered['aggregate_likelihood'], 
                                                     bins=likelihood_bins, 
                                                     labels=likelihood_labels,
                                                     include_lowest=True)
            
            # Plot histogram with stacked colors by likelihood
            for i, (label, color) in enumerate(zip(likelihood_labels, likelihood_colors)):
                subset = data_filtered[data_filtered['likelihood_bin'] == label][feature]
                if len(subset) > 0:
                    ax.hist(subset, bins=30, color=color, alpha=0.6, label=label, edgecolor='black', linewidth=0.5)
            
            # Calculate statistics for display
            mean_val = data_filtered[feature].mean()
            median_val = data_filtered[feature].median()
            
            ax.axvline(mean_val, color='green', linestyle='--', linewidth=1.5, alpha=0.7, label=f'Mean: {mean_val:.2e}')
            ax.axvline(median_val, color='purple', linestyle='--', linewidth=1.5, alpha=0.7, label=f'Median: {median_val:.2e}')
            
            ax.set_xlabel(feature, fontsize=FONT_SIZES['annotation'], fontweight='bold')
            ax.set_ylabel('Count', fontsize=FONT_SIZES['annotation'])
            
            # Use scientific notation if range is large
            feature_range = data_filtered[feature].max() - data_filtered[feature].min()
            if feature_range > 1000 or data_filtered[feature].max() < 0.001:
                ax.ticklabel_format(style='sci', axis='x', scilimits=(0, 0))
            
            # Title with stats
            n_outliers = data.shape[0] - data_filtered.shape[0]
            title = f'{feature}\n(n={data_filtered.shape[0]:,}'
            if n_outliers > 0:
                title += f', {n_outliers} outliers removed'
            title += ')'
            ax.set_title(title, fontsize=FONT_SIZES['annotation'], fontweight='bold')
            ax.grid(True, alpha=0.3, axis='y')
            
            if idx == 0:  # Add legend only to first plot to avoid clutter
                ax.legend(fontsize=FONT_SIZES['annotation'], loc='upper right')
        
        # Hide unused subplots
        for idx in range(n_features, len(axes)):
            axes[idx].axis('off')
        
        plt.tight_layout()
        output_path = os.path.join(self.output_dir, 'feature_histograms_by_likelihood.png')
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        print(f"    Saved to {output_path}")
        plt.close()
        
        # Also create individual detailed histograms for the top pattern features
        pattern_features = [f for f in self.feature_patterns.keys() if f in self.all_tracks.columns]
        
        fig, axes = plt.subplots(2, 5, figsize=(20, 10))
        axes = axes.flatten()
        
        for idx, feature in enumerate(sorted(pattern_features)[:10]):
            ax = axes[idx]
            
            data = self.all_tracks[[feature, 'aggregate_likelihood']].copy()
            data = data.dropna()
            data = data[~np.isinf(data[feature]).values]
            
            if data.shape[0] == 0:
                ax.text(0.5, 0.5, f'{feature}\n(No valid data)', ha='center', va='center', fontsize=FONT_SIZES['tick'])
                ax.axis('off')
                continue
            
            # Remove outliers
            Q1 = data[feature].quantile(0.25)
            Q3 = data[feature].quantile(0.75)
            IQR = Q3 - Q1
            lower_bound = Q1 - 3 * IQR
            upper_bound = Q3 + 3 * IQR
            
            data_filtered = data[(data[feature] >= lower_bound) & (data[feature] <= upper_bound)]
            
            # Create 2D histogram-style plot colored by likelihood
            scatter = ax.scatter(data_filtered[feature], 
                               data_filtered['aggregate_likelihood'],
                               c=data_filtered['aggregate_likelihood'],
                               cmap='RdYlGn_r',
                               s=20,
                               alpha=0.5,
                               edgecolors='black',
                               linewidth=0.3)
            
            # Also add marginal histogram at top
            ax2 = ax.twiny()
            ax2.hist(data_filtered[feature], bins=30, color='steelblue', alpha=0.3, edgecolor='black')
            ax2.set_xlim(ax.get_xlim())
            ax2.set_xticks([])
            
            ax.set_xlabel(feature, fontsize=FONT_SIZES['tick'], fontweight='bold')
            ax.set_ylabel('Aggregate Likelihood', fontsize=FONT_SIZES['tick'], fontweight='bold')
            ax.set_ylim([-0.05, 1.05])
            ax.grid(True, alpha=0.3)
            
            expected_dir = "↑ (positive)" if self.feature_patterns[feature] > 0 else "↓ (negative)"
            ax.set_title(f'{feature}\n{expected_dir}', fontsize=FONT_SIZES['tick'], fontweight='bold')
            
            # Add colorbar
            cbar = plt.colorbar(scatter, ax=ax)
            cbar.set_label('Likelihood', fontsize=FONT_SIZES['annotation'])
        
        plt.tight_layout()
        output_path = os.path.join(self.output_dir, 'feature_histograms_pattern_features.png')
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        print(f"    Saved to {output_path}")
        plt.close()
    
    def _plot_likelihood_distribution(self):
        """Plot distribution of aggregate likelihood scores."""
        
        fig, axes = plt.subplots(1, 2, figsize=(16, 6))
        
        # Plot 1: Overall distribution
        ax = axes[0]
        ax.hist(self.all_tracks['aggregate_likelihood'], bins=100, color='steelblue', alpha=0.7, edgecolor='black')
        ax.axvline(np.median(self.all_tracks['aggregate_likelihood']), color='red', linestyle='--', linewidth=2, label='Median')
        ax.axvline(np.mean(self.all_tracks['aggregate_likelihood']), color='orange', linestyle='--', linewidth=2, label='Mean')
        ax.set_xlabel('Aggregate Likelihood Score', fontsize=FONT_SIZES['label'], fontweight='bold')
        ax.set_ylabel('Number of Tracks', fontsize=FONT_SIZES['label'], fontweight='bold')
        ax.set_title('Distribution of Aggregate Likelihood Scores (All Cell Lines)', fontsize=FONT_SIZES['tick'], fontweight='bold')
        ax.legend(fontsize=FONT_SIZES['tick'])
        ax.grid(True, alpha=0.3)
        
        # Plot 2: Per-cell-line distribution (violin plot)
        ax = axes[1]
        cell_line_order = sorted(self.cell_lines)
        data_by_cl = [self.all_tracks[self.all_tracks['cell_line'] == cl]['aggregate_likelihood'].values 
                      for cl in cell_line_order]
        
        parts = ax.violinplot(data_by_cl, positions=np.arange(len(cell_line_order)), 
                             showmeans=True, showmedians=True)
        ax.set_xticks(np.arange(len(cell_line_order)))
        ax.set_xticklabels(cell_line_order, rotation=45, ha='right')
        ax.set_ylabel('Aggregate Likelihood Score', fontsize=FONT_SIZES['label'], fontweight='bold')
        ax.set_title('Distribution by Cell Line', fontsize=FONT_SIZES['tick'], fontweight='bold')
        ax.grid(axis='y', alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(self.output_dir / 'likelihood_distribution.png', dpi=300, bbox_inches='tight')
        print(f"✓ Saved: likelihood_distribution.png")
        plt.close()
    
    def _plot_per_cell_line_comparison(self):
        """Compare aggregate likelihood statistics across cell lines."""
        
        fig, axes = plt.subplots(2, 2, figsize=(16, 12))
        
        stats_data = []
        cell_line_order = sorted(self.cell_lines)
        
        for cl in cell_line_order:
            scores = self.all_tracks[self.all_tracks['cell_line'] == cl]['aggregate_likelihood']
            stats_data.append({
                'cell_line': cl,
                'mean': scores.mean(),
                'median': scores.median(),
                'std': scores.std(),
                'p75': np.percentile(scores, 75),
                'p90': np.percentile(scores, 90),
                'p95': np.percentile(scores, 95),
                'n_tracks': len(scores)
            })
        
        df_stats = pd.DataFrame(stats_data)
        
        # Plot 1: Mean scores
        ax = axes[0, 0]
        ax.bar(df_stats['cell_line'], df_stats['mean'], color='steelblue', alpha=0.7, edgecolor='black')
        ax.set_ylabel('Mean Likelihood Score', fontsize=FONT_SIZES['label'], fontweight='bold')
        ax.set_title('Mean Aggregate Likelihood by Cell Line', fontsize=FONT_SIZES['label'], fontweight='bold')
        ax.set_xticklabels(df_stats['cell_line'], rotation=45, ha='right')
        ax.grid(axis='y', alpha=0.3)
        
        # Plot 2: Median scores
        ax = axes[0, 1]
        ax.bar(df_stats['cell_line'], df_stats['median'], color='orange', alpha=0.7, edgecolor='black')
        ax.set_ylabel('Median Likelihood Score', fontsize=FONT_SIZES['label'], fontweight='bold')
        ax.set_title('Median Aggregate Likelihood by Cell Line', fontsize=FONT_SIZES['label'], fontweight='bold')
        ax.set_xticklabels(df_stats['cell_line'], rotation=45, ha='right')
        ax.grid(axis='y', alpha=0.3)
        
        # Plot 3: Percentiles
        ax = axes[1, 0]
        x_pos = np.arange(len(df_stats))
        width = 0.2
        ax.bar(x_pos - width, df_stats['p75'], width, label='75th percentile', color='yellow', alpha=0.7)
        ax.bar(x_pos, df_stats['p90'], width, label='90th percentile', color='orange', alpha=0.7)
        ax.bar(x_pos + width, df_stats['p95'], width, label='95th percentile', color='red', alpha=0.7)
        ax.set_xticks(x_pos)
        ax.set_xticklabels(df_stats['cell_line'], rotation=45, ha='right')
        ax.set_ylabel('Likelihood Score', fontsize=FONT_SIZES['label'], fontweight='bold')
        ax.set_title('High Percentile Thresholds by Cell Line', fontsize=FONT_SIZES['label'], fontweight='bold')
        ax.legend(fontsize=FONT_SIZES['annotation'])
        ax.grid(axis='y', alpha=0.3)
        
        # Plot 4: Track counts at different thresholds
        ax = axes[1, 1]
        thresholds = [0.5, 0.6, 0.7, 0.8, 0.9]
        for cl in cell_line_order:
            counts = [(self.all_tracks[self.all_tracks['cell_line'] == cl]['aggregate_likelihood'] >= t).sum() 
                     for t in thresholds]
            ax.plot(thresholds, counts, marker='o', label=cl, linewidth=2)
        
        ax.set_xlabel('Likelihood Threshold', fontsize=FONT_SIZES['label'], fontweight='bold')
        ax.set_ylabel('Number of Aggregate Tracks', fontsize=FONT_SIZES['label'], fontweight='bold')
        ax.set_title('Tracks Above Threshold (Cumulative)', fontsize=FONT_SIZES['label'], fontweight='bold')
        ax.legend(fontsize=FONT_SIZES['annotation'], loc='best')
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(self.output_dir / 'per_cell_line_comparison.png', dpi=300, bbox_inches='tight')
        print(f"✓ Saved: per_cell_line_comparison.png")
        plt.close()
    
    def _plot_top_aggregates_per_cell_line(self):
        """Plot top aggregate tracks for each cell line."""
        
        # Save top 1% for each cell line
        for cl in sorted(self.cell_lines):
            df_cl = self.all_tracks[self.all_tracks['cell_line'] == cl].copy()
            threshold = np.percentile(df_cl['aggregate_likelihood'], 99)
            top_aggregates = df_cl[df_cl['aggregate_likelihood'] >= threshold].copy()
            
            output_file = self.output_dir / f'{cl}_top_1percent_aggregates.csv'
            top_aggregates.to_csv(output_file, index=False)
            print(f"✓ Saved: {cl}_top_1percent_aggregates.csv ({len(top_aggregates):,} tracks)")
    
    def _plot_feature_correlation_with_likelihood(self):
        """Plot correlation between features and aggregate likelihood."""
        
        # Get all pattern features that exist in data
        features_to_check = [f for f in self.feature_patterns.keys() if f in self.all_tracks.columns]
        
        correlations = []
        for feature in features_to_check:
            corr, pval = stats.spearmanr(self.all_tracks[feature].dropna(), 
                                        self.all_tracks.loc[self.all_tracks[feature].notna(), 'aggregate_likelihood'])
            correlations.append({
                'feature': feature,
                'correlation': corr,
                'p_value': pval,
                'expected_direction': '+' if self.feature_patterns[feature] > 0 else '-'
            })
        
        df_corr = pd.DataFrame(correlations)
        df_corr = df_corr.sort_values('correlation', ascending=True)
        
        # Plot
        fig, ax = plt.subplots(figsize=(12, 10))
        
        colors = ['green' if (d > 0 and self.feature_patterns[f] > 0) or (d < 0 and self.feature_patterns[f] < 0) 
                 else 'red' 
                 for f, d in zip(df_corr['feature'], df_corr['correlation'])]
        
        bars = ax.barh(np.arange(len(df_corr)), df_corr['correlation'], color=colors, alpha=0.7)
        
        ax.set_yticks(np.arange(len(df_corr)))
        ax.set_yticklabels(df_corr['feature'], fontsize=FONT_SIZES['tick'])
        ax.set_xlabel('Spearman Correlation with Aggregate Likelihood Score', fontsize=FONT_SIZES['label'], fontweight='bold')
        ax.set_title('Feature Correlation with Aggregate Likelihood\n(Green = Expected, Red = Unexpected)',
                    fontsize=FONT_SIZES['tick'], fontweight='bold')
        ax.axvline(0, color='black', linewidth=0.8)
        ax.grid(axis='x', alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(self.output_dir / 'feature_correlation_with_likelihood.png', dpi=300, bbox_inches='tight')
        print(f"✓ Saved: feature_correlation_with_likelihood.png")
        plt.close()
        
        # Save correlation data
        df_corr.to_csv(self.output_dir / 'feature_correlation_with_likelihood.csv', index=False)
        print(f"✓ Saved: feature_correlation_with_likelihood.csv")
    
    def _plot_trajectory_methods_comparison(self):
        """Create comprehensive comparison of all 4 trajectory methods."""
        print("  Plotting trajectory methods comparison...")
        
        # Get C1 data only
        df_plot = self.all_tracks[self.all_tracks['channel'] == 'C1'].copy()
        
        trajectory_cols = ['dpt_pseudotime', 'principal_curve_projection', 
                          'knn_progression_index', 'pca_progression_index']
        
        # Filter out NaN values
        df_plot = df_plot.dropna(subset=trajectory_cols)
        
        if len(df_plot) == 0:
            print("  Warning: No trajectory scores to plot")
            return
        
        # Create 2x2 grid with UMAP backgrounds
        fig, axes = plt.subplots(2, 2, figsize=(16, 14))
        axes = axes.flatten()
        
        titles = [
            'Diffusion Pseudotime (DPT)',
            'Principal Curves Projection',
            'kNN Progression Index',
            'PCA-based Progression'
        ]
        
        for idx, (col, title) in enumerate(zip(trajectory_cols, titles)):
            ax = axes[idx]
            
            # Create scatter plot with UMAP coordinates and trajectory score coloring
            scatter = ax.scatter(
                df_plot['umap_combined_1'], 
                df_plot['umap_combined_2'],
                c=df_plot[col],
                s=20,
                alpha=0.6,
                cmap='RdYlGn_r',  # Red = high (aggregate), Green = low (monomer)
                edgecolors='none'
            )
            
            # Add colorbar
            cbar = plt.colorbar(scatter, ax=ax)
            cbar.set_label('Progression Score', fontsize=FONT_SIZES['tick'])
            
            # Labels and title
            ax.set_xlabel('UMAP 1', fontsize=FONT_SIZES['label'])
            ax.set_ylabel('UMAP 2', fontsize=FONT_SIZES['label'])
            ax.set_title(title, fontsize=FONT_SIZES['label'], fontweight='bold')
            ax.grid(True, alpha=0.3)
            
            # Add statistics
            score_mean = df_plot[col].mean()
            score_std = df_plot[col].std()
            stats_text = f'μ={score_mean:.3f}\nσ={score_std:.3f}\nn={len(df_plot):,}'
            ax.text(0.02, 0.98, stats_text, transform=ax.transAxes,
                   verticalalignment='top', fontsize=FONT_SIZES['annotation'],
                   bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))
        
        plt.suptitle('Trajectory/Progression Detection Methods - C1 Channel', 
                    fontsize=FONT_SIZES['subtitle'], fontweight='bold', y=0.995)
        plt.tight_layout()
        plt.savefig(self.output_dir / 'trajectory_methods_comparison.png', dpi=300, bbox_inches='tight')
        print(f"✓ Saved: trajectory_methods_comparison.png")
        plt.close()
    
    def _plot_trajectory_density_analysis(self):
        """Create density histograms and violin plots for all trajectory methods."""
        print("  Plotting trajectory density analysis...")
        
        # Get C1 data only
        df_plot = self.all_tracks[self.all_tracks['channel'] == 'C1'].copy()
        
        trajectory_cols = ['dpt_pseudotime', 'principal_curve_projection', 
                          'knn_progression_index', 'pca_progression_index']
        
        # Filter out NaN values
        df_plot = df_plot.dropna(subset=trajectory_cols)
        
        if len(df_plot) == 0:
            return
        
        # Create 3 row subplot: histograms, violin plots, and KDE density
        fig = plt.figure(figsize=(16, 12))
        gs = fig.add_gridspec(3, 4, hspace=0.35, wspace=0.3)
        
        method_names = ['DPT', 'Principal Curves', 'kNN', 'PCA']
        
        # Row 1: Histograms
        for idx, (col, name) in enumerate(zip(trajectory_cols, method_names)):
            ax = fig.add_subplot(gs[0, idx])
            
            ax.hist(df_plot[col], bins=50, color='steelblue', alpha=0.7, edgecolor='black')
            ax.axvline(df_plot[col].mean(), color='red', linestyle='--', linewidth=2, label=f'Mean={df_plot[col].mean():.3f}')
            ax.axvline(df_plot[col].median(), color='orange', linestyle='--', linewidth=2, label=f'Median={df_plot[col].median():.3f}')
            
            ax.set_xlabel('Progression Score', fontsize=FONT_SIZES['tick'])
            ax.set_ylabel('Frequency', fontsize=FONT_SIZES['tick'])
            ax.set_title(f'{name} Distribution', fontsize=FONT_SIZES['label'], fontweight='bold')
            ax.legend(fontsize=FONT_SIZES['annotation'])
            ax.grid(axis='y', alpha=0.3)
        
        # Row 2: Violin plots
        for idx, col in enumerate(trajectory_cols):
            ax = fig.add_subplot(gs[1, idx])
            
            parts = ax.violinplot([df_plot[col].values], positions=[0], widths=0.7,
                                 showmeans=True, showmedians=True)
            
            ax.set_xlim(-0.5, 0.5)
            ax.set_ylabel('Progression Score', fontsize=FONT_SIZES['tick'])
            ax.set_title(f'{method_names[idx]} Violin Plot', fontsize=FONT_SIZES['label'], fontweight='bold')
            ax.set_xticks([])
            ax.grid(axis='y', alpha=0.3)
        
        # Row 3: KDE density plots
        for idx, col in enumerate(trajectory_cols):
            ax = fig.add_subplot(gs[2, idx])
            
            df_plot[col].plot.kde(ax=ax, color='steelblue', linewidth=2)
            ax.fill_between(ax.get_lines()[0].get_xdata(), 
                           ax.get_lines()[0].get_ydata(), alpha=0.3, color='steelblue')
            
            # Mark quartiles
            q1, q2, q3 = df_plot[col].quantile([0.25, 0.5, 0.75])
            ax.axvline(q1, color='gray', linestyle=':', alpha=0.7, label=f'Q1={q1:.3f}')
            ax.axvline(q2, color='black', linestyle='--', alpha=0.7, label=f'Median={q2:.3f}')
            ax.axvline(q3, color='gray', linestyle=':', alpha=0.7, label=f'Q3={q3:.3f}')
            
            ax.set_xlabel('Progression Score', fontsize=FONT_SIZES['tick'])
            ax.set_ylabel('Density', fontsize=FONT_SIZES['tick'])
            ax.set_title(f'{method_names[idx]} KDE Density', fontsize=FONT_SIZES['label'], fontweight='bold')
            ax.legend(fontsize=FONT_SIZES['annotation'])
            ax.grid(axis='y', alpha=0.3)
        
        plt.suptitle('Trajectory Methods - Density Analysis', fontsize=FONT_SIZES['subtitle'], fontweight='bold', y=0.995)
        plt.savefig(self.output_dir / 'trajectory_density_analysis.png', dpi=300, bbox_inches='tight')
        print(f"✓ Saved: trajectory_density_analysis.png")
        plt.close()
    
    def _plot_trajectory_correlations(self):
        """Create correlation analysis between all trajectory methods."""
        print("  Plotting trajectory correlations...")
        
        # Get C1 data only
        df_plot = self.all_tracks[self.all_tracks['channel'] == 'C1'].copy()
        
        trajectory_cols = ['dpt_pseudotime', 'principal_curve_projection', 
                          'knn_progression_index', 'pca_progression_index']
        
        # Filter out NaN values
        df_corr = df_plot[trajectory_cols].dropna()
        
        if len(df_corr) < 10:
            print("  Warning: Not enough data for correlation analysis")
            return
        
        # Compute correlations
        corr_matrix = df_corr.corr()
        
        fig, axes = plt.subplots(2, 2, figsize=(16, 14))
        
        # Plot 1: Correlation heatmap
        ax = axes[0, 0]
        method_labels = ['DPT', 'Principal\nCurves', 'kNN', 'PCA']
        sns.heatmap(corr_matrix, annot=True, fmt='.3f', cmap='coolwarm', center=0,
                   square=True, linewidths=2, cbar_kws={"shrink": 0.8}, ax=ax,
                   xticklabels=method_labels, yticklabels=method_labels,
                   vmin=-1, vmax=1)
        ax.set_title('Pairwise Correlations Between Methods', fontsize=FONT_SIZES['label'], fontweight='bold')
        
        # Plot 2: Pairwise scatter plots - DPT vs Principal Curves
        ax = axes[0, 1]
        ax.scatter(df_corr[trajectory_cols[0]], df_corr[trajectory_cols[1]], 
                  alpha=0.3, s=10, color='steelblue')
        # Add correlation value and fit line
        corr_val = df_corr[trajectory_cols[0]].corr(df_corr[trajectory_cols[1]])
        z = np.polyfit(df_corr[trajectory_cols[0]], df_corr[trajectory_cols[1]], 1)
        p = np.poly1d(z)
        x_line = np.linspace(df_corr[trajectory_cols[0]].min(), df_corr[trajectory_cols[0]].max(), 100)
        ax.plot(x_line, p(x_line), "r--", linewidth=2, label=f'r={corr_val:.3f}')
        ax.set_xlabel('DPT', fontsize=FONT_SIZES['label'])
        ax.set_ylabel('Principal Curves', fontsize=FONT_SIZES['label'])
        ax.set_title('DPT vs Principal Curves', fontsize=FONT_SIZES['label'], fontweight='bold')
        ax.legend(fontsize=FONT_SIZES['tick'])
        ax.grid(True, alpha=0.3)
        
        # Plot 3: Pairwise scatter plots - kNN vs PCA
        ax = axes[1, 0]
        ax.scatter(df_corr[trajectory_cols[2]], df_corr[trajectory_cols[3]], 
                  alpha=0.3, s=10, color='steelblue')
        corr_val = df_corr[trajectory_cols[2]].corr(df_corr[trajectory_cols[3]])
        z = np.polyfit(df_corr[trajectory_cols[2]], df_corr[trajectory_cols[3]], 1)
        p = np.poly1d(z)
        x_line = np.linspace(df_corr[trajectory_cols[2]].min(), df_corr[trajectory_cols[2]].max(), 100)
        ax.plot(x_line, p(x_line), "r--", linewidth=2, label=f'r={corr_val:.3f}')
        ax.set_xlabel('kNN Progression', fontsize=FONT_SIZES['label'])
        ax.set_ylabel('PCA Progression', fontsize=FONT_SIZES['label'])
        ax.set_title('kNN vs PCA Progression', fontsize=FONT_SIZES['label'], fontweight='bold')
        ax.legend(fontsize=FONT_SIZES['tick'])
        ax.grid(True, alpha=0.3)
        
        # Plot 4: Summary statistics table
        ax = axes[1, 1]
        ax.axis('off')
        
        # Create summary statistics
        summary_data = []
        for col, name in zip(trajectory_cols, method_labels):
            summary_data.append([
                name,
                f"{df_corr[col].mean():.4f}",
                f"{df_corr[col].median():.4f}",
                f"{df_corr[col].std():.4f}",
                f"{df_corr[col].min():.4f}",
                f"{df_corr[col].max():.4f}"
            ])
        
        table = ax.table(cellText=summary_data,
                        colLabels=['Method', 'Mean', 'Median', 'Std Dev', 'Min', 'Max'],
                        cellLoc='center',
                        loc='center',
                        bbox=[0, 0, 1, 1])
        
        table.auto_set_font_size(False)
        table.set_fontsize(10)
        table.scale(1, 2.5)
        
        # Color header
        for i in range(6):
            table[(0, i)].set_facecolor('#40466e')
            table[(0, i)].set_text_props(weight='bold', color='white')
        
        # Alternate row colors
        for i in range(1, len(summary_data) + 1):
            for j in range(6):
                if i % 2 == 0:
                    table[(i, j)].set_facecolor('#f0f0f0')
        
        ax.set_title('Summary Statistics', fontsize=FONT_SIZES['label'], fontweight='bold', pad=20)
        
        plt.suptitle('Trajectory Methods - Correlation Analysis', fontsize=FONT_SIZES['subtitle'], fontweight='bold', y=0.995)
        plt.tight_layout()
        plt.savefig(self.output_dir / 'trajectory_correlations.png', dpi=300, bbox_inches='tight')
        print(f"✓ Saved: trajectory_correlations.png")
        plt.close()
        
        # Save correlation matrix
        corr_matrix.to_csv(self.output_dir / 'trajectory_correlations.csv')
        print(f"✓ Saved: trajectory_correlations.csv")
    
    def save_summary(self):
        """Save summary statistics to CSV."""
        
        summary_data = []
        
        for cl in sorted(self.cell_lines):
            df_cl = self.all_tracks[self.all_tracks['cell_line'] == cl]
            scores = df_cl['aggregate_likelihood']
            
            summary_data.append({
                'cell_line': cl,
                'n_total_tracks': len(df_cl),
                'mean_likelihood': scores.mean(),
                'median_likelihood': scores.median(),
                'std_likelihood': scores.std(),
                'p50_threshold': np.percentile(scores, 50),
                'p75_threshold': np.percentile(scores, 75),
                'p90_threshold': np.percentile(scores, 90),
                'p95_threshold': np.percentile(scores, 95),
                'p99_threshold': np.percentile(scores, 99),
                'n_p90_aggregates': (scores >= np.percentile(scores, 90)).sum(),
                'n_p95_aggregates': (scores >= np.percentile(scores, 95)).sum(),
                'n_p99_aggregates': (scores >= np.percentile(scores, 99)).sum(),
            })
        
        df_summary = pd.DataFrame(summary_data)
        df_summary.to_csv(self.output_dir / 'aggregate_detection_summary.csv', index=False)
        print(f"✓ Saved: aggregate_detection_summary.csv")
        
        # Also save all tracks with scores
        self.all_tracks.to_csv(self.output_dir / 'all_tracks_with_aggregate_likelihood.csv', index=False)
        print(f"✓ Saved: all_tracks_with_aggregate_likelihood.csv ({len(self.all_tracks):,} tracks)")


def main():
    """Main execution function."""
    
    # ========================================================================
    # CONFIGURATION
    # ========================================================================
    base_folder = r'Z:\9 - Receptor mobility perturbations\Paper\DeepSPT_Results\Cetuximab_EGF_Experiments'
    output_dir = r'C:\Users\20203080\OneDrive - TU Eindhoven\Documents\Uni\Thesis\Results\Pattern_Based_Aggregate_Detection'
    
    print(f"\n{'='*80}")
    print(f"PATTERN-BASED AGGREGATE DETECTION ACROSS ALL CELL LINES")
    print(f"{'='*80}\n")
    
    # ========================================================================
    # DETECT AGGREGATES
    # ========================================================================
    detector = PatternBasedAggregateDetector(base_folder, output_dir)
    detector.analyze_all_cell_lines()
    
    # ========================================================================
    # VISUALIZE AND SAVE RESULTS
    # ========================================================================
    detector.visualize_results()
    detector.save_summary()
    
    print(f"\n{'='*80}")
    print(f"ANALYSIS COMPLETE")
    print(f"{'='*80}")
    print(f"Output directory: {output_dir}")
    print(f"Files saved:")
    print(f"  - likelihood_distribution.png")
    print(f"  - per_cell_line_comparison.png")
    print(f"  - feature_correlation_with_likelihood.png")
    print(f"  - aggregate_detection_summary.csv")
    print(f"  - all_tracks_with_aggregate_likelihood.csv")
    print(f"  - *_top_1percent_aggregates.csv (per cell line)")
    print(f"{'='*80}\n")
    
    return detector


if __name__ == '__main__':
    detector = main()
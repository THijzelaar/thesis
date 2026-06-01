"""
Automatic Aggregate Region Detection - Per-CellLine + Combined Pipeline v4
===========================================================================

IMPROVEMENTS:
1. Per-cell-line analysis with per-method aggregates (p99)
2. Statistical analysis of anomaly score distributions
3. Proper index handling for UMAP visualization
4. Enhanced concentration analysis with log scale handling
5. Comparison of which metrics differ between methods
6. Visualization of aggregate distribution differences

USAGE:
------
python automatic_aggregate_multi_analysis_v4.py
"""

import sys
import os
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from utils import setup_plot_style
setup_plot_style('paper')
import seaborn as sns
from scipy import stats
from scipy.spatial.distance import mahalanobis
from sklearn.preprocessing import StandardScaler
from sklearn.covariance import EmpiricalCovariance
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import NearestNeighbors
from scipy.stats import multivariate_normal
from umap import UMAP
import warnings
warnings.filterwarnings('ignore')

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from cetuximab_egf_umap_analysis import load_all_tracks_data, extract_concentration_from_condition
from thesis.utils.visualization import setup_plot_style, FONT_SIZES


# ============================================================================
# HELPER: Extract concentration with fallback handling
# ============================================================================

def safe_extract_concentration(condition_str):
    """
    Safely extract concentration from condition string.
    Handles different formats across cell lines with proper leading zero handling.
    
    Concentration encoding uses the number of digits to indicate the scale:
    - 0 = 0 nM (special case)
    - 0001 (4 digits) = 0.001 nM (numeric_val / 10^(digits-1) = 1 / 1000)
    - 001 (3 digits) = 0.01 nM (1 / 100)
    - 01 (2 digits) = 0.1 nM (1 / 10)
    - 1 (1 digit) = 1 nM
    - 10 (2 digits) = 10 nM
    - 100 (3 digits) = 100 nM
    """
    try:
        if condition_str is None or condition_str == '':
            return None
        
        # Split by underscore and find the concentration part
        parts = str(condition_str).split('_')
        
        # Look for part ending with 'nM'
        for part in parts:
            if part.endswith('nM'):
                numeric_str = part[:-2]  # Remove 'nM'
                
                if numeric_str.isdigit() or numeric_str == '0':
                    numeric_val = int(numeric_str)
                    
                    # Special case: zero is always zero
                    if numeric_val == 0:
                        return 0.0
                    else:
                        num_digits = len(numeric_str)
                        
                        # Check if this has leading zeros (starts with 0)
                        if numeric_str[0] == '0' and num_digits > 1:
                            # Has leading zeros: divide by 10^(digits-1)
                            # E.g., "0001" (4 digits) -> 1 / 1000 = 0.001
                            divisor = 10 ** (num_digits - 1)
                            return numeric_val / divisor
                        else:
                            # No leading zeros: direct numeric conversion
                            # E.g., "1" = 1, "10" = 10, "100" = 100
                            return float(numeric_val)
        
        return None
    except Exception as e:
        print(f"      Warning: Could not extract concentration from '{condition_str}': {str(e)}")
        return None


# ============================================================================


# ============================================================================
# ANOMALY SCORE COMPUTATION
# ============================================================================

def compute_anomaly_scores(X_c0_scaled, X_c1_scaled, c0_mean, cov_matrix, verbose=False):
    """
    Compute 6 anomaly scores for C1 tracks based on C0 reference distribution.
    """
    
    scores = {}
    
    # 1. MAHALANOBIS DISTANCE
    try:
        cov_inv = np.linalg.inv(cov_matrix)
    except:
        cov_inv = np.linalg.pinv(cov_matrix)
    
    mahal_distances = np.zeros(len(X_c1_scaled))
    for i in range(len(X_c1_scaled)):
        diff = X_c1_scaled[i] - c0_mean
        mahal_distances[i] = np.sqrt(diff @ cov_inv @ diff.T)
    
    scores['mahalanobis'] = mahal_distances
    
    # 2. ROBUST Z-SCORES (Median Absolute Deviation)
    c0_medians = np.median(X_c0_scaled, axis=0)
    c0_mad = np.median(np.abs(X_c0_scaled - c0_medians), axis=0)
    c0_mad[c0_mad == 0] = 1.0
    
    robust_z_scores = np.abs((X_c1_scaled - c0_medians) / (1.4826 * c0_mad))
    max_robust_z = np.max(robust_z_scores, axis=1)
    scores['robust_z'] = max_robust_z
    
    # 3. LOG-LIKELIHOOD (Multivariate Normal)
    try:
        cov_reg = cov_matrix + np.eye(len(cov_matrix)) * 1e-6
        c0_normal = multivariate_normal(mean=c0_mean, cov=cov_reg, allow_singular=True)
        log_likelihoods = c0_normal.logpdf(X_c1_scaled)
        anomaly_likelihood = -log_likelihoods
        anomaly_likelihood = anomaly_likelihood - np.min(anomaly_likelihood)
        scores['log_likelihood'] = anomaly_likelihood
    except Exception as e:
        scores['log_likelihood'] = None
    
    # 4. KULLBACK-LEIBLER DIVERGENCE
    try:
        c1_mean = np.mean(X_c1_scaled, axis=0)
        c1_cov = np.cov(X_c1_scaled.T)
        
        cov_c0_reg = cov_matrix + np.eye(len(cov_matrix)) * 1e-6
        try:
            np.linalg.cholesky(c1_cov)
        except:
            c1_cov = c1_cov + np.eye(len(c1_cov)) * 1e-6
        
        c0_normal = multivariate_normal(mean=c0_mean, cov=cov_c0_reg, allow_singular=True)
        c1_normal = multivariate_normal(mean=c1_mean, cov=c1_cov, allow_singular=True)
        
        log_ratio = c0_normal.logpdf(X_c1_scaled) - c1_normal.logpdf(X_c1_scaled)
        kl_anomaly = -log_ratio
        kl_anomaly = np.clip(kl_anomaly, 0, np.inf)
        
        scores['kl_divergence'] = kl_anomaly
    except Exception as e:
        scores['kl_divergence'] = None
    
    # 5. ISOLATION FOREST
    try:
        iso_forest = IsolationForest(
            contamination=0.05, random_state=42, n_jobs=-1, n_estimators=100
        )
        iso_forest.fit(X_c0_scaled)
        iso_scores = iso_forest.score_samples(X_c1_scaled)
        iso_anomaly = -iso_scores
        iso_anomaly = iso_anomaly - np.min(iso_anomaly)
        scores['isolation_forest'] = iso_anomaly
    except Exception as e:
        scores['isolation_forest'] = None
    
    # 6. K-NEAREST NEIGHBOR DISTANCE
    try:
        k = min(10, len(X_c0_scaled) // 2)
        nbrs = NearestNeighbors(n_neighbors=k, algorithm='auto', n_jobs=-1).fit(X_c0_scaled)
        distances, indices = nbrs.kneighbors(X_c1_scaled)
        knn_anomaly = distances[:, -1]
        scores['knn'] = knn_anomaly
    except Exception as e:
        scores['knn'] = None
    
    return scores


# ============================================================================
# STATISTICAL ANALYSIS OF ANOMALY SCORES
# ============================================================================

def analyze_anomaly_score_distributions(anomaly_scores, df_c1_clean):
    """
    Analyze statistical properties of each anomaly scoring method.
    """
    
    stats_data = []
    
    for method, scores in anomaly_scores.items():
        if scores is None:
            continue
        
        stats_data.append({
            'method': method,
            'mean': np.mean(scores),
            'median': np.median(scores),
            'std': np.std(scores),
            'min': np.min(scores),
            'max': np.max(scores),
            'p25': np.percentile(scores, 25),
            'p50': np.percentile(scores, 50),
            'p75': np.percentile(scores, 75),
            'p90': np.percentile(scores, 90),
            'p95': np.percentile(scores, 95),
            'p99': np.percentile(scores, 99),
            'skewness': stats.skew(scores),
            'kurtosis': stats.kurtosis(scores),
        })
    
    return pd.DataFrame(stats_data)


# ============================================================================
# PER-CELLLINE ANALYSIS
# ============================================================================

def analyze_single_cellline(base_folder, cell_line, output_base_dir):
    """
    Complete analysis for a single cell line: compute anomaly scores and visualizations.
    """
    
    output_base_dir = Path(output_base_dir)
    cell_line_output = output_base_dir / cell_line
    cell_line_output.mkdir(parents=True, exist_ok=True)
    
    print(f"\n{'='*80}")
    print(f"ANALYZING: {cell_line}")
    print(f"{'='*80}")
    
    # ========================================================================
    # 1. LOAD DATA
    # ========================================================================
    print(f"\n1. Loading {cell_line} data...")
    try:
        df_tracks, feature_cols, _ = load_all_tracks_data(base_folder, cell_line=cell_line)
        df_tracks['cell_line'] = cell_line
        print(f"   ✓ Loaded {len(df_tracks):,} tracks, {len(feature_cols)} features")
    except Exception as e:
        print(f"   ✗ Error loading {cell_line}: {str(e)}")
        return None
    
    # ========================================================================
    # 2. EXTRACT CONCENTRATION (with safe handling)
    # ========================================================================
    print(f"\n2. Extracting concentration values...")
    
    df_tracks['concentration'] = df_tracks['experiment_condition'].apply(safe_extract_concentration)
    print(f"   Found {df_tracks['concentration'].nunique()} unique concentrations")
    print(f"   Concentrations: {sorted(df_tracks['concentration'].dropna().unique())}")
    
    # ========================================================================
    # 3. SEPARATE CHANNELS
    # ========================================================================
    print(f"\n3. Separating channels...")
    df_c0 = df_tracks[df_tracks['channel'] == 'C0'].copy()
    df_c1 = df_tracks[df_tracks['channel'] == 'C1'].copy()
    print(f"   C0: {len(df_c0):,} tracks")
    print(f"   C1: {len(df_c1):,} tracks")
    
    # ========================================================================
    # 4. CLEAN FEATURES
    # ========================================================================
    print(f"\n4. Cleaning features (NaN/Inf removal)...")
    
    def clean_features(df, features):
        X = df[features].copy()
        X = X.replace([np.inf, -np.inf], np.nan)
        valid_mask = X.notna().all(axis=1)
        X_clean = X[valid_mask].values
        df_clean = df[valid_mask].copy().reset_index(drop=True)
        return X_clean, df_clean
    
    X_c0, df_c0_clean = clean_features(df_c0, feature_cols)
    X_c1, df_c1_clean = clean_features(df_c1, feature_cols)
    
    print(f"   C0: {len(X_c0):,} valid")
    print(f"   C1: {len(X_c1):,} valid")
    
    # ========================================================================
    # 5. STANDARDIZE (WITHIN CELL LINE)
    # ========================================================================
    print(f"\n5. Standardizing features (within {cell_line})...")
    
    X_all = np.vstack([X_c0, X_c1])
    scaler = StandardScaler()
    X_all_scaled = scaler.fit_transform(X_all)
    
    X_c0_scaled = X_all_scaled[:len(X_c0)]
    X_c1_scaled = X_all_scaled[len(X_c0):]
    
    # ========================================================================
    # 6. FIT COVARIANCE TO C0
    # ========================================================================
    print(f"\n6. Fitting reference distribution (C0)...")
    
    c0_mean = X_c0_scaled.mean(axis=0)
    try:
        cov_matrix = EmpiricalCovariance().fit(X_c0_scaled).covariance_
    except:
        cov_matrix = np.cov(X_c0_scaled.T)
    
    # ========================================================================
    # 7. COMPUTE ANOMALY SCORES
    # ========================================================================
    print(f"\n7. Computing anomaly scores (6 methods)...")
    
    anomaly_scores = compute_anomaly_scores(X_c0_scaled, X_c1_scaled, c0_mean, cov_matrix, verbose=False)
    
    # ========================================================================
    # 8. ADD SCORES TO C1 DATAFRAME
    # ========================================================================
    print(f"\n8. Adding anomaly scores to C1...")
    
    for method, scores in anomaly_scores.items():
        if scores is not None:
            df_c1_clean[f'anomaly_{method}'] = scores
    
    # ========================================================================
    # 9. ANALYZE SCORE DISTRIBUTIONS
    # ========================================================================
    print(f"\n9. Analyzing anomaly score distributions...")
    
    df_stats = analyze_anomaly_score_distributions(anomaly_scores, df_c1_clean)
    stats_file = cell_line_output / 'anomaly_score_statistics.csv'
    df_stats.to_csv(stats_file, index=False)
    print(f"   ✓ Saved statistics to {stats_file.name}")
    
    print("\n   Score Statistics:")
    print(df_stats.to_string(index=False))
    
    # ========================================================================
    # 10. COMPUTE UMAP (BEFORE creating aggregates)
    # ========================================================================
    print(f"\n10. Computing UMAP for visualizations...")
    
    reducer = UMAP(n_neighbors=15, min_dist=0.1, n_components=2, random_state=42, n_jobs=-1)
    X_combined = np.vstack([X_c0_scaled, X_c1_scaled])
    X_umap = reducer.fit_transform(X_combined)
    
    X_umap_c0 = X_umap[:len(X_c0_scaled)]
    X_umap_c1 = X_umap[len(X_c0_scaled):]
    
    # Add to dataframes for easier indexing
    df_c0_clean['umap_1'] = X_umap_c0[:, 0]
    df_c0_clean['umap_2'] = X_umap_c0[:, 1]
    df_c1_clean['umap_1'] = X_umap_c1[:, 0]
    df_c1_clean['umap_2'] = X_umap_c1[:, 1]
    
    # ========================================================================
    # 11. IDENTIFY AGGREGATES FOR EACH METHOD (p99)
    # ========================================================================
    print(f"\n11. Identifying p99 aggregates for each method...")
    
    results = {
        'cell_line': cell_line,
        'df_c0': df_c0_clean,
        'df_c1': df_c1_clean,
        'X_c0_scaled': X_c0_scaled,
        'X_c1_scaled': X_c1_scaled,
        'feature_cols': feature_cols,
        'scaler': scaler,
        'c0_mean': c0_mean,
        'cov_matrix': cov_matrix,
        'aggregates_by_method': {}
    }
    
    methods = [m for m in anomaly_scores.keys() if anomaly_scores[m] is not None]
    
    for method in methods:
        scores = df_c1_clean[f'anomaly_{method}'].values
        threshold = np.percentile(scores, 99)
        is_agg = scores >= threshold
        
        df_agg = df_c1_clean[is_agg].copy()
        n_agg = len(df_agg)
        pct_agg = n_agg / len(df_c1_clean) * 100
        
        results['aggregates_by_method'][method] = {
            'threshold': threshold,
            'df_aggregates': df_agg,
            'n_aggregates': n_agg,
            'pct_aggregates': pct_agg,
            'anomaly_scores': scores
        }
        
        print(f"   {method:20s}: {n_agg:6d} aggregates ({pct_agg:5.2f}%) threshold={threshold:8.3f}")
        
        # Save aggregates CSV
        agg_file = cell_line_output / f'aggregates_{method}_p99.csv'
        df_agg.to_csv(agg_file, index=False)
    
    # ========================================================================
    # 12. CREATE VISUALIZATIONS FOR EACH METHOD
    # ========================================================================
    print(f"\n12. Creating visualizations for each method...")
    
    for method in methods:
        agg_data = results['aggregates_by_method'][method]
        df_agg = agg_data['df_aggregates']
        threshold = agg_data['threshold']
        
        # UMAP visualization with aggregates
        fig, ax = plt.subplots(figsize=(12, 10))
        
        # C0 baseline
        ax.scatter(df_c0_clean['umap_1'], df_c0_clean['umap_2'], 
                  c='blue', s=10, alpha=0.15, label=f'C0 ({len(df_c0_clean):,})')
        
        # C1 non-aggregates
        df_non_agg = df_c1_clean[~df_c1_clean.index.isin(df_agg.index)]
        ax.scatter(df_non_agg['umap_1'], df_non_agg['umap_2'], 
                  c='orange', s=10, alpha=0.3, label=f'C1 normal ({len(df_non_agg):,})')
        
        # Aggregates
        ax.scatter(df_agg['umap_1'], df_agg['umap_2'],
                  c='red', s=80, alpha=0.9, edgecolors='darkred', linewidths=1.5,
                  label=f'Aggregates p99 ({len(df_agg):,})')
        
        ax.set_xlabel('UMAP 1', fontsize=FONT_SIZES['label'], fontweight='bold')
        ax.set_ylabel('UMAP 2', fontsize=FONT_SIZES['label'], fontweight='bold')
        ax.set_title(f'{cell_line} - {method.replace("_", " ").title()} (p99)', 
                    fontsize=FONT_SIZES['tick'], fontweight='bold')
        ax.legend(fontsize=FONT_SIZES['label'], loc='best')
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        fig_file = cell_line_output / f'umap_{method}_p99.png'
        plt.savefig(fig_file, dpi=300, bbox_inches='tight')
        plt.close()
        print(f"   ✓ {fig_file.name}")
    
    # ========================================================================
    # 13. METHOD COMPARISON PLOTS
    # ========================================================================
    print(f"\n13. Creating method comparison plots...")
    
    # Score distributions by method
    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    axes = axes.flatten()
    
    for idx, method in enumerate(methods[:6]):
        ax = axes[idx]
        scores = results['aggregates_by_method'][method]['anomaly_scores']
        threshold = results['aggregates_by_method'][method]['threshold']
        
        ax.hist(scores, bins=100, color='steelblue', alpha=0.7, edgecolor='black')
        ax.axvline(threshold, color='red', linestyle='--', linewidth=2.5, label=f'p99: {threshold:.2f}')
        ax.set_xlabel('Anomaly Score', fontsize=FONT_SIZES['label'], fontweight='bold')
        ax.set_ylabel('Frequency', fontsize=FONT_SIZES['label'], fontweight='bold')
        ax.set_title(method.replace('_', ' ').title(), fontsize=FONT_SIZES['label'], fontweight='bold')
        ax.legend(fontsize=FONT_SIZES['tick'])
        ax.grid(axis='y', alpha=0.3)
    
    plt.suptitle(f'{cell_line} - Anomaly Score Distributions', fontsize=FONT_SIZES['subtitle'], fontweight='bold')
    plt.tight_layout()
    
    fig_file = cell_line_output / 'method_comparison_distributions.png'
    plt.savefig(fig_file, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"   ✓ {fig_file.name}")
    
    # ========================================================================
    # 14. CONCENTRATION DEPENDENCE (per method)
    # ========================================================================
    print(f"\n14. Creating concentration dependence analysis...")
    
    conc_dir = cell_line_output / 'concentration_analysis'
    conc_dir.mkdir(exist_ok=True)
    
    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    axes = axes.flatten()
    
    for idx, method in enumerate(methods[:6]):
        ax = axes[idx]
        df_agg = results['aggregates_by_method'][method]['df_aggregates']
        
        conc_data = []
        for conc in sorted(df_c1_clean['concentration'].dropna().unique()):
            df_conc = df_c1_clean[df_c1_clean['concentration'] == conc]
            df_agg_conc = df_agg[df_agg['concentration'] == conc]
            
            n_total = len(df_conc)
            n_agg = len(df_agg_conc)
            pct = n_agg / n_total * 100 if n_total > 0 else 0
            
            conc_data.append({'concentration': conc, 'pct_aggregates': pct, 'n_agg': n_agg})
        
        df_conc_summary = pd.DataFrame(conc_data)
        
        # Plot with log scale for non-zero concentrations
        treated = df_conc_summary[df_conc_summary['concentration'] > 0]
        control = df_conc_summary[df_conc_summary['concentration'] == 0]
        
        if not treated.empty:
            treated_sorted = treated.sort_values('concentration')
            ax.loglog(treated_sorted['concentration'], treated_sorted['pct_aggregates'],
                     marker='o', markersize=8, linewidth=2.5, color='red', alpha=0.8)
            
            for _, row in treated_sorted.iterrows():
                ax.text(row['concentration'], row['pct_aggregates'] * 1.15,
                       f"{row['pct_aggregates']:.1f}%", ha='center', fontsize=FONT_SIZES['annotation'], fontweight='bold')
        
        if not control.empty:
            control_pct = control.iloc[0]['pct_aggregates']
            ax.scatter([0.0001], [control_pct], s=200, marker='s', color='blue',
                      edgecolors='black', linewidths=1.5, zorder=5, label=f'Control: {control_pct:.1f}%')
        
        ax.set_xlabel('Cetuximab [nM] (log)', fontsize=FONT_SIZES['tick'], fontweight='bold')
        ax.set_ylabel('% Aggregates (log)', fontsize=FONT_SIZES['tick'], fontweight='bold')
        ax.set_title(method.replace('_', ' ').title(), fontsize=FONT_SIZES['label'], fontweight='bold')
        ax.grid(True, alpha=0.3, which='both')
        ax.legend(fontsize=FONT_SIZES['annotation'])
        
        # Save per-method concentration data
        conc_file = conc_dir / f'concentration_{method}.csv'
        df_conc_summary.to_csv(conc_file, index=False)
    
    plt.suptitle(f'{cell_line} - Concentration Dependence (p99 Aggregates, Log Scale)', 
                fontsize=FONT_SIZES['subtitle'], fontweight='bold')
    plt.tight_layout()
    
    fig_file = cell_line_output / 'concentration_dependence_comparison.png'
    plt.savefig(fig_file, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"   ✓ {fig_file.name}")
    
    print(f"\n✓ {cell_line} analysis complete")
    return results


# ============================================================================
# MAIN
# ============================================================================

def main():
    """Main execution."""
    
    # Configuration
    base_folder = r'Z:\9 - Receptor mobility perturbations\Paper\DeepSPT_Results\Cetuximab_EGF_Experiments'
    output_base_dir = r'C:\Users\20203080\OneDrive - TU Eindhoven\Documents\Uni\Thesis\Results\Automatic_Aggregate_Detection_v4'
    
    print(f"\n{'='*80}")
    print(f"AUTOMATIC AGGREGATE DETECTION v4 - PER CELL LINE ANALYSIS")
    print(f"{'='*80}")
    
    print(f"\nConfiguration:")
    print(f"  Data folder: {base_folder}")
    print(f"  Output folder: {output_base_dir}")
    
    # ========================================================================
    # DETECT CELL LINES
    # ========================================================================
    print(f"\n\nDetecting cell lines...")
    
    base_path = Path(base_folder)
    cell_line_folders = [d for d in base_path.glob('*') if d.is_dir() and d.name != 'UMAP_Analysis']
    cell_lines = sorted([d.name for d in cell_line_folders])
    
    print(f"Found: {', '.join(cell_lines)}")
    
    # ========================================================================
    # ANALYZE EACH CELL LINE
    # ========================================================================
    all_results = {}
    
    for cell_line in cell_lines:
        try:
            results = analyze_single_cellline(base_folder, cell_line, output_base_dir)
            all_results[cell_line] = results
        except Exception as e:
            print(f"\nERROR in {cell_line}: {str(e)}")
            import traceback
            traceback.print_exc()
            all_results[cell_line] = None
    
    # ========================================================================
    # SUMMARY
    # ========================================================================
    print(f"\n\n{'='*80}")
    print(f"ANALYSIS COMPLETE")
    print(f"{'='*80}")
    
    print(f"\nResults saved to:")
    print(f"  {output_base_dir}/")
    
    for cell_line in cell_lines:
        print(f"    ├── {cell_line}/")
        print(f"    │   ├── aggregates_*_p99.csv (for each method)")
        print(f"    │   ├── umap_*_p99.png (UMAP with predicted aggregates)")
        print(f"    │   ├── anomaly_score_statistics.csv (distribution analysis)")
        print(f"    │   ├── method_comparison_distributions.png")
        print(f"    │   ├── concentration_dependence_comparison.png (log scale)")
        print(f"    │   └── concentration_analysis/")
    
    print(f"\n✓ All analyses complete!")


if __name__ == '__main__':
    main()
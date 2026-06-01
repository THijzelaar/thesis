"""
KL Divergence Focused Analysis - Per-CellLine + Combined Pipeline
==================================================================

FOCUS:
1. KL divergence-based anomaly detection per cell line
2. Mahalanobis distance anomaly scoring with p95 threshold
3. Feature importance analysis for discriminative metrics
4. UMAP visualizations with multiple percentile cutoffs
5. Classification models for aggregate prediction
6. Concentration-dependent aggregate analysis

IMPROVEMENTS:
- Per-cell-line analysis (independent scaling)
- Mahalanobis distance with p95 clipping
- Feature importance: top discriminative metrics
- UMAP: multiple percentile thresholds (80, 85, 90, 95, 99)
- Models: single metric, top 5 features, all features
- Concentration dependence with log-scale plotting

USAGE:
------
python kl_divergence_focused_analysis.py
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
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.neighbors import NearestNeighbors
from thesis.utils.visualization import setup_plot_style, FONT_SIZES
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score, roc_curve
from scipy.stats import multivariate_normal
from umap import UMAP
from sklearn.cluster import HDBSCAN
import warnings
warnings.filterwarnings('ignore')
from matplotlib.colors import LogNorm


def safe_percentile(arr, q):
    """Return nan if arr is empty or all-NaN, otherwise np.nanpercentile(arr, q)."""
    try:
        a = np.asarray(arr)
    except Exception:
        return np.nan
    if a.size == 0:
        return np.nan
    if np.all(np.isnan(a)):
        return np.nan
    try:
        return float(np.nanpercentile(a, q))
    except Exception:
        return np.nan


def _safe_filename(s: str) -> str:
    """Make a filesystem-safe filename from a string."""
    if s is None:
        return 'unknown'
    return ''.join(c if c.isalnum() or c in (' ', '_', '-') else '_' for c in str(s)).strip().replace(' ', '_')

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
try:
    from cetuximab_egf_umap_analysis import load_all_tracks_data, extract_concentration_from_condition
except ImportError as e:
    print(f"Warning: Could not import from cetuximab_egf_umap_analysis: {e}")

# Try to import the module as a whole (we'll use it if available for low-level helpers)
try:
    import cetuximab_egf_umap_analysis as ce_module
except Exception:
    ce_module = None

# Import compute_anomaly_scores from the automatic analysis (provides mahalanobis + KL)
try:
    import automatic_aggregate_multi_analysis_v4 as auto_module
    compute_anomaly_scores_external = auto_module.compute_anomaly_scores
except Exception:
    compute_anomaly_scores_external = None


def robust_load_all_tracks(path_or_base, cell_line=None):
    """Robust loader that accepts either:
    - top-level base folder + cell_line name (same as original API)
    - a path to a cell-line folder (contains experiment subfolders)
    - a path to an experiment or folder that directly contains ROI_C*.csv files

    Returns the same contract as the original load_all_tracks_data: (df_tracks, feature_cols, cell_line)
    """
    p = Path(path_or_base)

    # If the cetuximab module is available, prefer using its low-level helpers
    if ce_module is not None:
        # Case: caller passed a path to a folder that already contains ROI CSVs
        try:
            roi_files = list(p.glob('**/ROI_C*.csv'))
        except Exception:
            roi_files = []

        if roi_files:
            all_dfs = []
            # Try to infer experiment_condition from ancestor folder names if possible
            for csv_file in sorted(roi_files):
                try:
                    df = ce_module.load_fingerprint_data(csv_file)
                except Exception:
                    # Fallback to pandas read
                    df = pd.read_csv(csv_file)
                    df['source_file'] = csv_file.name
                    df['cell_id'] = csv_file.stem
                    df['channel'] = 'C0' if 'C0' in csv_file.name else ('C1' if 'C1' in csv_file.name else 'Unknown')

                # Infer experiment condition: look for nearest ancestor folder that looks like an experiment
                exp_cond = ''
                for ancestor in csv_file.parents:
                    if ancestor.name.startswith('Cetuximab_') or ancestor.name.endswith('_Experiment') or ('Cetuximab' in ancestor.name):
                        try:
                            exp_cond = ce_module.extract_experiment_condition(ancestor.name)
                        except Exception:
                            exp_cond = ancestor.name
                        break

                df['experiment_condition'] = exp_cond

                # Infer cell_line: if provided, use it; else try to find a parent folder that is likely the cell line
                inferred_cell_line = cell_line
                if inferred_cell_line is None:
                    # Typical structure: .../Base/CellLine/Experiment/ROI_C*.csv
                    # So take ancestor one level up from experiment folder if possible
                    if exp_cond:
                        # ancestor just above the experiment folder
                        exp_parent = ancestor.parent
                        inferred_cell_line = exp_parent.name
                    else:
                        # fallback: use the direct parent of the csv's parent that isn't the csv filename
                        inferred_cell_line = p.name if p.exists() else str(p)

                df['cell_line'] = inferred_cell_line
                all_dfs.append(df)

            if all_dfs:
                df_tracks = pd.concat(all_dfs, ignore_index=True)
                feature_cols = [col for col in getattr(ce_module, 'FP_NAMES', []) if col in df_tracks.columns]
                if not feature_cols:
                    # fallback: take numeric columns excluding metadata
                    meta = {'experiment_condition', 'cell_line', 'cell_id', 'channel', 'source_file'}
                    feature_cols = [c for c in df_tracks.columns if c not in meta and pd.api.types.is_numeric_dtype(df_tracks[c])]
                return df_tracks, feature_cols, inferred_cell_line

    # Otherwise, fall back to calling the original function signature and return as-is
    try:
        out = load_all_tracks_data(path_or_base) if cell_line is None else load_all_tracks_data(path_or_base, cell_line=cell_line)
        # If the original returned a tuple (df, features, cell_line), return it unchanged
        if isinstance(out, tuple) and len(out) == 3:
            return out
        # If it returned a single DataFrame, try to infer feature_cols
        if isinstance(out, pd.DataFrame):
            df_tracks = out
            meta = {'experiment_condition', 'cell_line', 'cell_id', 'channel', 'source_file'}
            feature_cols = [c for c in df_tracks.columns if c not in meta and pd.api.types.is_numeric_dtype(df_tracks[c])]
            inferred = cell_line if cell_line is not None else (p.name if p.exists() else None)
            return df_tracks, feature_cols, inferred
    except Exception as e:
        # Re-raise with additional context
        raise

    # If we get here, we couldn't load data
    raise FileNotFoundError(f"Could not load fingerprint CSVs from: {path_or_base}")


# ============================================================================
# HELPER: Extract concentration with fallback handling
# ============================================================================

def safe_extract_concentration(condition_str):
    """
    Safely extract concentration from condition string.
    Handles different formats across cell lines with proper leading zero handling.
    
    Concentration encoding uses the number of digits to indicate the scale:
    """
    try:
        if condition_str is None or condition_str == '':
            return np.nan

        # If caller passed a tuple/list (like (cond, drug)), use first element
        if isinstance(condition_str, (list, tuple)) and len(condition_str) > 0:
            condition_str = condition_str[0]

        s = str(condition_str)

        # Normalize common suffix
        if s.endswith('_Experiment'):
            s = s[:-len('_Experiment')]

        # Tokenize by underscore - most experiment labels use '_' separators
        parts = [p for p in s.split('_') if p]
        if not parts:
            return np.nan

        # Find first token that contains an 'nM' (case-insensitive)
        idx_nm = None
        for i, p in enumerate(parts):
            if 'nm' in p.lower():
                idx_nm = i
                break

        # If no 'nM' token found, try to find any token that ends with digits that might encode concentration
        def _extract_from_token(token):
            # strip non-digit characters and return numeric string
            digits = ''.join([c for c in token if c.isdigit()])
            return digits if digits != '' else None

        chosen_digits = None
        if idx_nm is not None:
            # Prefer digits inside the nM token itself (e.g., '001nM'), else try previous token
            token = parts[idx_nm]
            chosen_digits = _extract_from_token(token)
            if chosen_digits is None and idx_nm > 0:
                chosen_digits = _extract_from_token(parts[idx_nm - 1])
        else:
            # No explicit nM token; try to find the first token with digits
            for p in parts:
                d = _extract_from_token(p)
                if d:
                    chosen_digits = d
                    break

        if not chosen_digits:
            return np.nan

        # Parse integer value
        try:
            numeric_val = int(chosen_digits)
        except Exception:
            return np.nan

        if numeric_val == 0:
            return 0.0

        # Leading-zero encoding: '001' -> 1 / 10^(digits-1)
        if chosen_digits[0] == '0' and len(chosen_digits) > 1:
            divisor = 10 ** (len(chosen_digits) - 1)
            return float(numeric_val) / float(divisor)
        else:
            return float(numeric_val)
    except Exception:
        return np.nan
       

# ============================================================================
# KL DIVERGENCE COMPUTATION
# ============================================================================

def compute_kl_divergence_detailed(X_c0_scaled, X_c1_scaled, c0_mean, cov_matrix):
    """
    Compute KL divergence analysis using log-ratio of multivariate normal distributions.
    Uses the exact same method as automatic_aggregate_multi_analysis_v4.py
    """
    
    try:
        c1_mean = np.mean(X_c1_scaled, axis=0)
        c1_cov = np.cov(X_c1_scaled.T)
        
        # Regularize covariances to ensure invertibility
        cov_c0_reg = cov_matrix + np.eye(len(cov_matrix)) * 1e-6
        try:
            np.linalg.cholesky(c1_cov)
        except:
            c1_cov = c1_cov + np.eye(len(c1_cov)) * 1e-6
        
        # Compute KL divergence using log-ratio of multivariate normals
        # This is the EXACT method from automatic_aggregate_multi_analysis_v4.py
        c0_normal = multivariate_normal(mean=c0_mean, cov=cov_c0_reg, allow_singular=True)
        c1_normal = multivariate_normal(mean=c1_mean, cov=c1_cov, allow_singular=True)
        
        # Log-likelihood ratio: log(p_C0) - log(p_C1)
        log_ratio = c0_normal.logpdf(X_c1_scaled) - c1_normal.logpdf(X_c1_scaled)
        kl_anomaly = -log_ratio
        kl_anomaly = np.clip(kl_anomaly, 0, np.inf)
        
        # NO ADDITIONAL CLIPPING - use raw KL divergence scores
        
        # Compute KL divergence components for reference
        diff_mean = c1_mean - c0_mean
        try:
            cov_c0_inv = np.linalg.inv(cov_c0_reg)
        except:
            cov_c0_inv = np.linalg.pinv(cov_c0_reg)
        
        # Mean difference contribution
        mean_term = 0.5 * diff_mean @ cov_c0_inv @ diff_mean
        
        # Covariance difference contribution (trace term)
        trace_term = 0.5 * (np.trace(cov_c0_inv @ c1_cov) - len(cov_matrix))
        
        # Determinant term
        try:
            det_c0 = np.linalg.det(cov_c0_reg)
            det_c1 = np.linalg.det(c1_cov)
            if det_c0 > 0 and det_c1 > 0:
                det_term = 0.5 * (np.log(det_c0) - np.log(det_c1))
            else:
                det_term = 0
        except:
            det_term = 0
        
        kl_overall = mean_term + trace_term + det_term
        
        return {
            'kl_scores': kl_anomaly,
            'c0_mean': c0_mean,
            'c1_mean': c1_mean,
            'cov_c0': cov_c0_reg,
            'cov_c1': c1_cov,
            'mean_term': mean_term,
            'trace_term': trace_term,
            'det_term': det_term,
            'kl_overall': kl_overall,
        }
    except Exception as e:
        print(f"Error computing KL divergence: {e}")
        return None


# ============================================================================
# FEATURE IMPORTANCE ANALYSIS
# ============================================================================

def analyze_feature_importance(X_c0_scaled, X_c1_clean, feature_cols, kl_scores, 
                                is_aggregate_col, percentile=95):
    """
    Analyze which features best discriminate aggregates from non-aggregates.
    
    Args:
        X_c0_scaled: Scaled C0 features (numpy array)
        X_c1_clean: C1 dataframe with features and 'is_aggregate' column
        feature_cols: List of feature column names
        kl_scores: KL divergence scores for C1 tracks
        is_aggregate_col: Boolean column name in X_c1_clean (e.g., 'is_aggregate')
        percentile: Percentile used for threshold (for reference)
    """
    
    results = {
        'feature_col': [],
        'mean_agg': [],
        'mean_non_agg': [],
        'std_agg': [],
        'std_non_agg': [],
        'mean_diff': [],
        'ttest_statistic': [],
        'ttest_pvalue': [],
        'mann_whitney_u': [],
        'mann_whitney_pvalue': [],
        'correlation_with_kl': [],
    }
    
    # Get aggregate mask from dataframe column
    aggregate_mask = X_c1_clean[is_aggregate_col].values
    
    # Extract and scale C1 features
    X_c1_features = X_c1_clean[feature_cols].values
    scaler_local = StandardScaler()
    X_c1_scaled = scaler_local.fit_transform(X_c1_features)
    
    # Get indices for aggregates and non-aggregates
    agg_indices = np.where(aggregate_mask)[0]
    non_agg_indices = np.where(~aggregate_mask)[0]
    
    # Check if we have both aggregates and non-aggregates
    if len(agg_indices) == 0 or len(non_agg_indices) == 0:
        print(f"   Warning: Cannot compute feature importance - only one group present (agg: {len(agg_indices)}, non-agg: {len(non_agg_indices)})")
        return pd.DataFrame(results)
    
    for i, col in enumerate(feature_cols):
        feat_agg = X_c1_scaled[agg_indices, i]
        feat_non_agg = X_c1_scaled[non_agg_indices, i]
        
        mean_agg = np.mean(feat_agg)
        mean_non_agg = np.mean(feat_non_agg)
        std_agg = np.std(feat_agg)
        std_non_agg = np.std(feat_non_agg)
        mean_diff = mean_agg - mean_non_agg
        
        # T-test
        t_stat, t_pval = stats.ttest_ind(feat_agg, feat_non_agg)
        
        # Mann-Whitney U test (non-parametric) - only if both groups are non-empty
        if len(feat_agg) > 0 and len(feat_non_agg) > 0:
            mw_stat, mw_pval = stats.mannwhitneyu(feat_agg, feat_non_agg)
        else:
            mw_stat, mw_pval = np.nan, np.nan
        
        # Correlation with KL divergence
        correlation = np.corrcoef(X_c1_scaled[:, i], kl_scores)[0, 1]
        
        results['feature_col'].append(col)
        results['mean_agg'].append(mean_agg)
        results['mean_non_agg'].append(mean_non_agg)
        results['std_agg'].append(std_agg)
        results['std_non_agg'].append(std_non_agg)
        results['mean_diff'].append(mean_diff)
        results['ttest_statistic'].append(t_stat)
        results['ttest_pvalue'].append(t_pval)
        results['mann_whitney_u'].append(mw_stat)
        results['mann_whitney_pvalue'].append(mw_pval)
        results['correlation_with_kl'].append(correlation)
    
    return pd.DataFrame(results)


# ============================================================================
# SAFE VISUALIZATION FUNCTIONS
# ============================================================================

def safe_savefig(fig, filepath, max_width=4000, max_height=4000, dpi=300):
    """
    Safely save figure, automatically reducing size if needed.
    """
    try:
        plt.savefig(filepath, dpi=dpi, bbox_inches='tight')
    except ValueError as e:
        if "too large" in str(e):
            print(f"   Warning: Figure too large, reducing DPI to 150...")
            plt.savefig(filepath, dpi=150, bbox_inches='tight')
        else:
            raise
    finally:
        plt.close(fig)


def create_safe_scatter_plot(x_data, y_data, c_data=None, labels=None, title="", 
                             xlabel="", ylabel="", figsize=(12, 8), cmap='viridis'):
    """
    Create scatter plot with safe size handling.
    """
    fig, ax = plt.subplots(figsize=figsize)
    
    if c_data is not None:
        scatter = ax.scatter(x_data, y_data, c=c_data, s=20, alpha=0.6, cmap=cmap)
        plt.colorbar(scatter, ax=ax, label='KL Divergence Score')
    else:
        ax.scatter(x_data, y_data, s=20, alpha=0.6)
    
    ax.set_xlabel(xlabel, fontsize=FONT_SIZES['label'], fontweight='bold')
    ax.set_ylabel(ylabel, fontsize=FONT_SIZES['label'], fontweight='bold')
    ax.set_title(title, fontsize=FONT_SIZES['label'], fontweight='bold')
    
    if labels:
        for i, label in enumerate(labels):
            ax.scatter([], [], label=label)
        ax.legend(fontsize=FONT_SIZES['tick'])
    
    ax.grid(True, alpha=0.3)
    
    return fig, ax


# ============================================================================
# UNIFIED ANALYSIS ACROSS ALL CELL LINES
# ============================================================================

def analyze_unified_all_celllines(base_folder, output_base_dir, percentile_thresholds=[90, 92, 94, 95, 96, 98, 99]):
    """
    Unified analysis across all cell lines with single scaling and universal C0 baseline.
    
    Key improvements over per-cellline approach:
    1. All data scaled together (not separately) - allows cross-cell-line comparisons
    2. C0 baseline computed from ALL cell lines - universal reference
    3. Multi-threshold analysis (p90-p99) showing sensitivity
    4. UMAP colored by continuous KL divergence values
    5. No artificial p95 clipping - uses raw Mahalanobis distances
    
    Parameters:
    -----------
    base_folder : str
        Path to Cetuximab_EGF_Experiments folder
    output_base_dir : str
        Path to output directory
    percentile_thresholds : list
        List of percentiles to analyze (default: p90, p92, p94, p95, p96, p98, p99)
    """
    
    output_base_dir = Path(output_base_dir)
    unified_dir = output_base_dir / 'unified_analysis'
    unified_dir.mkdir(parents=True, exist_ok=True)

    # Initialize variables so they exist on all code paths (prevents use-before-assignment)
    df_multi_threshold = pd.DataFrame()
    df_multi_threshold_kl = None
    mahal_distances = np.array([])
    mahal_stats = {'min': np.nan, 'max': np.nan, 'mean': np.nan, 'median': np.nan}
    df_all = pd.DataFrame()
    df_conc_summary = pd.DataFrame()
    p95_threshold = np.nan
    aggregate_mask_p95 = np.array([])
    
    print(f"\n{'='*80}")
    print(f"UNIFIED ANALYSIS ACROSS ALL CELL LINES")
    print(f"{'='*80}")
    
    # ========================================================================
    # 1. DETECT CELL LINES AND LOAD ALL DATA
    # ========================================================================
    print(f"\n1. Detecting cell lines and loading all data...")
    
    base_path = Path(base_folder)
    cell_line_folders = [d for d in base_path.glob('*') if d.is_dir() and d.name != 'UMAP_Analysis']
    cell_lines = sorted([d.name for d in cell_line_folders])
    
    print(f"   Found cell lines: {', '.join(cell_lines)}")
    
    all_dfs = {}
    feature_cols = None
    
    for cell_line in cell_lines:
        try:
            # Load only this cell line folder to avoid re-loading all data for every iteration
            cell_line_path = base_path / cell_line
            df_tracks, feature_cols, _ = robust_load_all_tracks(cell_line_path)
            df_tracks['cell_line'] = cell_line
            
            # Remove zero-variance features
            if feature_cols is not None:
                zero_var_cols = [col for col in feature_cols if df_tracks[col].var() == 0]
                if zero_var_cols:
                    print(f"   {cell_line}: Removed {len(zero_var_cols)} zero-variance features")
            
            all_dfs[cell_line] = df_tracks
            print(f"   ✓ {cell_line}: {len(df_tracks):,} tracks")
        except Exception as e:
            print(f"   ✗ {cell_line}: Failed - {str(e)}")
            all_dfs[cell_line] = None
    
    # Combine all data
    df_all = pd.concat([df for df in all_dfs.values() if df is not None], ignore_index=True)
    print(f"\n   Total tracks loaded: {len(df_all):,} across {len([d for d in all_dfs.values() if d is not None])} cell lines")
    
    # ========================================================================
    # 2. EXTRACT CONCENTRATION AND SEPARATE CHANNELS
    # ========================================================================
    print(f"\n2. Extracting concentration and separating channels...")
    
    df_all['concentration'] = df_all['experiment_condition'].apply(safe_extract_concentration)
    
    df_c0 = df_all[df_all['channel'] == 'C0'].copy()
    df_c1 = df_all[df_all['channel'] == 'C1'].copy()
    
    print(f"   C0 (all cell lines): {len(df_c0):,} tracks")
    print(f"   C1 (all cell lines): {len(df_c1):,} tracks")
    
    # ========================================================================
    # 3. CLEAN FEATURES
    # ========================================================================
    print(f"\n3. Cleaning features (NaN/Inf removal)...")
    
    def clean_features(df, features):
        X = df[features].copy()
        X = X.replace([np.inf, -np.inf], np.nan)
        valid_mask = X.notna().all(axis=1)
        X_clean = X[valid_mask].values
        df_clean = df[valid_mask].copy().reset_index(drop=True)
        return X_clean, df_clean
    
    X_c0, df_c0_clean = clean_features(df_c0, feature_cols)
    X_c1, df_c1_clean = clean_features(df_c1, feature_cols)
    
    print(f"   C0 valid: {len(X_c0):,}")
    print(f"   C1 valid: {len(X_c1):,}")
    
    # ========================================================================
    # 4. STANDARDIZE (UNIFIED - ALL DATA TOGETHER)
    # ========================================================================
    print(f"\n4. Standardizing features (UNIFIED across all cell lines)...")
    
    # Fit scaler on C0 (reference) only to avoid leaking C1 distribution into the
    # scaling parameters. Then apply same transform to C1 so deviations are preserved.
    scaler = StandardScaler()
    try:
        scaler.fit(X_c0)
        X_c0_scaled = scaler.transform(X_c0)
        X_c1_scaled = scaler.transform(X_c1)
        print(f"   ✓ Scaling complete (scaler fitted on C0 and applied to C1)")
    except Exception as e:
        # Fallback to fitting on combined if C0 scaling fails for some reason
        X_all = np.vstack([X_c0, X_c1])
        X_all_scaled = StandardScaler().fit_transform(X_all)
        X_c0_scaled = X_all_scaled[:len(X_c0)]
        X_c1_scaled = X_all_scaled[len(X_c0):]
        print(f"   ⚠ Warning: C0-only scaling failed, fell back to joint scaling: {e}")
    
    # ========================================================================
    # 5. FIT REFERENCE DISTRIBUTION TO UNIFIED C0
    # ========================================================================
    print(f"\n5. Computing unified C0 reference distribution...")
    
    c0_mean = X_c0_scaled.mean(axis=0)
    try:
        cov_matrix = EmpiricalCovariance().fit(X_c0_scaled).covariance_
    except:
        cov_matrix = np.cov(X_c0_scaled.T)
    
    print(f"   ✓ Reference fitted from {len(X_c0_scaled):,} C0 tracks")
    
    # ========================================================================
    # 6. COMPUTE MAHALANOBIS DISTANCES (NO CLIPPING)
    # ========================================================================
    print(f"\n6. Computing Mahalanobis distances for C1 (NO CLIPPING)...")
    
    try:
        cov_inv = np.linalg.inv(cov_matrix + np.eye(len(cov_matrix)) * 1e-6)
    except:
        cov_inv = np.linalg.pinv(cov_matrix + np.eye(len(cov_matrix)) * 1e-6)
    
    mahal_distances = np.zeros(len(X_c1_scaled))
    for i in range(len(X_c1_scaled)):
        diff = X_c1_scaled[i] - c0_mean
        mahal_distances[i] = np.sqrt(np.abs(diff @ cov_inv @ diff.T))
    df_c1_clean['mahal_distance'] = mahal_distances

    # If external compute_anomaly_scores is available, also compute KL (and other scores) using that routine
    if compute_anomaly_scores_external is not None:
        try:
            ext_scores = compute_anomaly_scores_external(X_c0_scaled, X_c1_scaled, c0_mean, cov_matrix)
            # Add mahalanobis (may be redundant) and kl_divergence if present
            if 'mahalanobis' in ext_scores and ext_scores['mahalanobis'] is not None:
                df_c1_clean['mahalanobis_ext'] = ext_scores['mahalanobis']
            if 'kl_divergence' in ext_scores and ext_scores['kl_divergence'] is not None:
                df_c1_clean['kl_divergence'] = ext_scores['kl_divergence']
        except Exception as e:
            print(f"   Warning: external anomaly score computation failed: {e}")
            df_c1_clean['kl_divergence'] = None
    else:
        # Fallback: try to compute kl_divergence via local function if available
        try:
            kl_res = compute_kl_divergence_detailed(X_c0_scaled, X_c1_scaled, c0_mean, cov_matrix)
            if kl_res is not None:
                df_c1_clean['kl_divergence'] = kl_res['kl_scores']
            else:
                df_c1_clean['kl_divergence'] = None
        except Exception:
            df_c1_clean['kl_divergence'] = None
    
    # Print statistics
    mahal_stats = {
        'mean': np.mean(mahal_distances),
        'median': np.median(mahal_distances),
        'std': np.std(mahal_distances),
        'min': np.min(mahal_distances),
        'max': np.max(mahal_distances),
    }
    
    print(f"\n   Mahalanobis Distance Statistics (all C1 tracks):")
    for key, value in mahal_stats.items():
        print(f"     {key:8s}: {value:12.4f}")
    
    # ========================================================================
    # 7. COMPUTE UMAP
    # ========================================================================
    print(f"\n7. Computing UMAP for all data...")
    
    try:
        reducer = UMAP(n_neighbors=15, min_dist=0.1, n_components=2, random_state=42, n_jobs=-1)
        # Use the exact same scaled data used in analysis: stack C0 and C1 after
        # they have been transformed by the C0-fitted scaler. This guarantees the
        # UMAP input equals the arrays used for Mahalanobis / KL computation.
        X_combined_scaled = np.vstack([X_c0_scaled, X_c1_scaled])
        X_umap = reducer.fit_transform(X_combined_scaled)

        X_umap_c0 = X_umap[:len(X_c0_scaled)]
        X_umap_c1 = X_umap[len(X_c0_scaled):]

        df_c0_clean['umap_1'] = X_umap_c0[:, 0]
        df_c0_clean['umap_2'] = X_umap_c0[:, 1]
        df_c1_clean['umap_1'] = X_umap_c1[:, 0]
        df_c1_clean['umap_2'] = X_umap_c1[:, 1]

        print(f"   ✓ UMAP computed")

        # --- New plots: UMAP colored by channel and UMAP colored by concentration ---
        try:
            # 1) Channels colored (alpha for blending)
            fig, ax = plt.subplots(figsize=(10, 8))
            ax.scatter(df_c0_clean['umap_1'], df_c0_clean['umap_2'],
                       c='tab:blue', s=18, alpha=0.25, label=f'C0 ({len(df_c0_clean):,})')
            ax.scatter(df_c1_clean['umap_1'], df_c1_clean['umap_2'],
                       c='tab:orange', s=18, alpha=0.35, label=f'C1 ({len(df_c1_clean):,})')
            ax.set_xlabel('UMAP 1', fontsize=FONT_SIZES['label'], fontweight='bold')
            ax.set_ylabel('UMAP 2', fontsize=FONT_SIZES['label'], fontweight='bold')
            ax.set_title(f'Unified - UMAP by Channel', fontsize=FONT_SIZES['tick'], fontweight='bold')
            ax.legend(fontsize=FONT_SIZES['tick'])
            ax.grid(True, alpha=0.2)
            fig_file = unified_dir / 'umap_channels.png'
            safe_savefig(fig, fig_file, dpi=300)
            print(f"   ✓ {fig_file.name}")
        except Exception as e:
            print(f"   Warning: failed to create UMAP by channel: {e}")

        try:
            # 2) UMAP colored by concentration (shared colormap/norm across channels)
            # Gather concentration values from both channels
            conc_c0 = df_c0_clean['concentration'].dropna().values if 'concentration' in df_c0_clean.columns else np.array([])
            conc_c1 = df_c1_clean['concentration'].dropna().values if 'concentration' in df_c1_clean.columns else np.array([])
            conc_all = np.concatenate([conc_c0, conc_c1]) if conc_c0.size + conc_c1.size > 0 else np.array([])

            if conc_all.size == 0:
                # nothing to color by
                print(f"   Info: no concentration values available to color UMAP")
            else:
                # For color scaling, treat zeros carefully for log scale
                pos_concs = conc_all[conc_all > 0]
                from matplotlib import colors as mcolors
                cmap = plt.cm.viridis
                if pos_concs.size > 0:
                    # use LogNorm for concentrations (replace zeros with a small value for plotting)
                    min_pos = max(pos_concs.min(), 1e-6)
                    # construct norm that maps values >= min_pos on log scale, and maps zeros to min_pos/10 visually
                    def _safe_conc_array(arr):
                        arr_plot = arr.copy()
                        arr_plot = np.where(np.isnan(arr_plot), np.nan, arr_plot)
                        # replace zeros with a small positive for color mapping
                        arr_plot = np.where(arr_plot == 0, min_pos * 0.1, arr_plot)
                        return arr_plot
                    norm = mcolors.LogNorm(vmin=min_pos * 0.1, vmax=conc_all.max())
                else:
                    # all concentrations are zero or non-positive -> use linear normalization
                    norm = mcolors.Normalize(vmin=conc_all.min(), vmax=conc_all.max())
                
                fig, ax = plt.subplots(figsize=(10, 8))
                # Plot C0 with color mapping
                if not df_c0_clean.empty:
                    c0_vals = _safe_conc_array(df_c0_clean['concentration'].values)
                    sc0 = ax.scatter(df_c0_clean['umap_1'], df_c0_clean['umap_2'],
                                     c=c0_vals, cmap=cmap, norm=norm,
                                     s=18, alpha=0.6, marker='o', edgecolors='none', label='C0')
                # Plot C1 with same color mapping
                if not df_c1_clean.empty:
                    c1_vals = _safe_conc_array(df_c1_clean['concentration'].values)
                    # plot C1 with same color mapping
                    sc1 = ax.scatter(df_c1_clean['umap_1'], df_c1_clean['umap_2'],
                                     c=c1_vals, cmap=cmap, norm=norm,
                                     s=28, alpha=0.7, marker='^', edgecolors='black', linewidths=0.3, label='C1')
                # colorbar and save figure
                cbar = plt.colorbar(sc1 if 'sc1' in locals() else sc0, ax=ax)
                cbar.set_label('Concentration (nM)')
                fig_file = unified_dir / 'umap_concentration.png'
                safe_savefig(fig, fig_file, dpi=300)
                print(f"   ✓ {fig_file.name}")
        except Exception as e:
            print("Umap colored by concentration failed", e)
        # --- HDBSCAN clustering per metric (C1 only) ---
        try:
            # Multi-metric HDBSCAN on C1: use either detected feature_cols or numeric columns
            if feature_cols:
                metrics = [m for m in feature_cols if m in df_c1_clean.columns]
            else:
                metrics = [c for c in df_c1_clean.columns if pd.api.types.is_numeric_dtype(df_c1_clean[c]) and c not in ['channel','cell_line','cell_id','source_file','source_path']]

            if not metrics:
                print("   No numeric features available for multi-metric HDBSCAN on C1")
            else:
                print(f"   Running HDBSCAN clustering on {len(metrics)} metrics (C1)...")

                X = df_c1_clean[metrics].copy()
                X = X.replace([np.inf, -np.inf], np.nan)
                # median imputation per column
                for col in metrics:
                    med = X[col].median(skipna=True)
                    X[col] = X[col].fillna(med)

                valid_mask = X.notna().all(axis=1).values
                n_valid = int(valid_mask.sum())
                if n_valid < 50:
                    print(f"   Not enough valid C1 rows for clustering (found {n_valid}); need >=50")
                else:
                    Xs = StandardScaler().fit_transform(X.values)

                    min_cluster_size = 50

                    clusterer = HDBSCAN(min_cluster_size=min_cluster_size, min_samples=1)
                    labels = clusterer.fit_predict(Xs)

                    df_c1_clean['hdb_allmetrics'] = labels

                    # Plot UMAP colored by labels (noise grayed)
                    fig, ax = plt.subplots(figsize=(9, 7))
                    noise_mask = labels == -1
                    ax.scatter(df_c1_clean.loc[noise_mask, 'umap_1'], df_c1_clean.loc[noise_mask, 'umap_2'],
                               s=3, alpha=0.08, c='lightgray', edgecolors='none', rasterized=True)
                    unique_labels = [l for l in np.unique(labels) if l != -1]
                    cmap = plt.get_cmap('tab20' if len(unique_labels) <= 20 else 'tab20b')
                    for lab in unique_labels:
                        mask_lab = labels == lab
                        color = cmap(int(lab) % cmap.N)
                        ax.scatter(df_c1_clean.loc[mask_lab, 'umap_1'], df_c1_clean.loc[mask_lab, 'umap_2'],
                                   s=12, alpha=0.85, c=[color], edgecolors='k', linewidths=0.15, label=f'cluster {lab}')

                    ax.set_title('HDBSCAN clusters (all metrics) - C1')
                    ax.set_xlabel('UMAP 1')
                    ax.set_ylabel('UMAP 2')
                    if len(unique_labels) <= 20:
                        ax.legend(loc='best', fontsize='small')
                    out = unified_dir / 'umap_c1_hdb_allmetrics.png'
                    fig.savefig(out, dpi=150, bbox_inches='tight')
                    plt.close(fig)
                    print(f"   Saved HDBSCAN UMAP (all metrics) to: {out}")

                    try:
                        df_c1_clean.to_csv(unified_dir / 'df_c1_with_hdb_allmetrics.csv', index=False)
                        print(f"   Saved C1 dataframe with HDBSCAN labels to: df_c1_with_hdb_allmetrics.csv")
                    except Exception as e:
                        print(f"   Failed to save C1 dataframe with HDBSCAN labels: {e}")
        except Exception as e:
            print(f"   HDBSCAN clustering failed: {e}")
        # --- end new plots ---
        # --- end new plots ---
    except Exception as e:
        print(f"   Warning: UMAP failed: {e}")
        X_umap_c1 = None
    
    # ========================================================================
    # 8. SIMPLE THRESHOLD SUMMARY (unified)
    # ========================================================================
    print(f"\n8. Simple threshold summary (unified)...")
    try:
        # Recompute mahal_distances (ensure current values are used)
        inv_cov = np.linalg.pinv(cov_matrix)
        diffs = X_c1_scaled - c0_mean
        mahal_distances = np.sqrt(np.sum((diffs @ inv_cov) * diffs, axis=1))
        df_c1_clean['mahal_distance'] = mahal_distances

        mahal_stats = {
            'min': float(np.nanmin(mahal_distances)) if len(mahal_distances)>0 else np.nan,
            'max': float(np.nanmax(mahal_distances)) if len(mahal_distances)>0 else np.nan,
            'mean': float(np.nanmean(mahal_distances)) if len(mahal_distances)>0 else np.nan,
            'median': float(np.nanmedian(mahal_distances)) if len(mahal_distances)>0 else np.nan,
        }

        p99 = safe_percentile(mahal_distances, 99.5)
        summary = {
            'n_c1': int(len(mahal_distances)),
            'p99_mahal': p99,
            'n_agg_p99_mahal': int(np.nansum(mahal_distances >= p99)) if not np.isnan(p99) else 0,
            'kl_available': 'kl_divergence' in df_c1_clean.columns and df_c1_clean['kl_divergence'].notna().sum()>0,
        }
        pd.DataFrame([summary]).to_csv(unified_dir / 'mahal_and_kl_summary.csv', index=False)
        print(f"   ✓ Saved unified mahal and kl summary to mahal_and_kl_summary.csv")
    except Exception as e:
        print(f"   Warning: failed to compute unified Mahalanobis summary or save it: {e}")
        mahal_distances = np.array([])
    
    # ========================================================================
    # 9. ANALYZE DATA INTEGRITY - CHECK C1 AT CONCENTRATION 0
    # ========================================================================
    print(f"\n9. Data integrity check - C1 tracks at concentration=0...")
    
    df_c1_conc0 = df_c1_clean[df_c1_clean['concentration'] == 0.0]
    print(f"\n   C1 tracks at concentration=0: {len(df_c1_conc0):,}")
    
    if len(df_c1_conc0) > 0:
        print(f"   ⚠ WARNING: C1 channel should have NO signal at control condition!")
        print(f"     This may indicate data loading error or C0/C1 signal mixing")
        
        # Show breakdown by cell line
        for cell_line in cell_lines:
            n = len(df_c1_conc0[df_c1_conc0['cell_line'] == cell_line])
            if n > 0:
                print(f"     {cell_line}: {n} tracks at conc=0")
    else:
        print(f"   ✓ Data integrity confirmed: No C1 tracks at control condition")
    
    # ========================================================================
    # 10. VISUALIZATIONS
    # ========================================================================
    print(f"\n10. Creating visualizations...")
    
    # UMAP colored by continuous Mahalanobis distance (log-scaled colorbar)
    if X_umap_c1 is not None:
        try:
            vals = df_c1_clean['mahal_distance'].values
            vals_clean = vals[~np.isnan(vals)]
            vmin = max(vals_clean[vals_clean > 0].min(), 1e-9) if np.any(vals_clean > 0) else 1e-9
            vmax = np.nanmax(vals_clean) if len(vals_clean)>0 else 1.0
            norm = LogNorm(vmin=vmin, vmax=vmax)

            fig, ax = plt.subplots(figsize=(14, 10))
            # Plot C0 baseline
            ax.scatter(df_c0_clean['umap_1'], df_c0_clean['umap_2'], c='lightgrey', s=5, alpha=0.2, label=f'C0 baseline ({len(df_c0_clean):,})')
            # Plot C1 colored by Mahalanobis (log color scale)
            scatter = ax.scatter(df_c1_clean['umap_1'], df_c1_clean['umap_2'],
                                c=df_c1_clean['mahal_distance'] + 1e-12, s=20, alpha=0.8,
                                cmap='YlOrRd', norm=norm, edgecolors='none')
            cbar = plt.colorbar(scatter, ax=ax, label='Mahalanobis Distance (log)')
            ax.set_xlabel('UMAP 1', fontsize=FONT_SIZES['label'], fontweight='bold')
            ax.set_ylabel('UMAP 2', fontsize=FONT_SIZES['label'], fontweight='bold')
            ax.set_title('Unified Analysis: C1 Colored by Mahalanobis Distance (log)', fontsize=FONT_SIZES['tick'], fontweight='bold')
            ax.grid(True, alpha=0.3)
            fig_file = unified_dir / 'umap_mahal_continuous_log.png'
            safe_savefig(fig, fig_file, dpi=300)
            print(f"   ✓ {fig_file.name}")
        except Exception as e:
            print(f"   Warning: mahal continuous UMAP failed: {e}")

    # UMAP colored by continuous KL divergence (log-scaled colorbar if available)
    if X_umap_c1 is not None and 'kl_divergence' in df_c1_clean.columns:
        try:
            kl_vals = df_c1_clean['kl_divergence'].values
            kl_clean = kl_vals[~np.isnan(kl_vals)]
            vmin_kl = max(kl_clean[kl_clean > 0].min(), 1e-9) if np.any(kl_clean > 0) else 1e-9
            vmax_kl = np.nanmax(kl_clean) if len(kl_clean)>0 else 1.0
            norm_kl = LogNorm(vmin=vmin_kl, vmax=vmax_kl)

            fig, ax = plt.subplots(figsize=(14, 10))
            ax.scatter(df_c0_clean['umap_1'], df_c0_clean['umap_2'], c='lightgrey', s=5, alpha=0.2, label=f'C0 baseline ({len(df_c0_clean):,})')
            sc = ax.scatter(df_c1_clean['umap_1'], df_c1_clean['umap_2'],
                            c=df_c1_clean['kl_divergence'] + 1e-12, s=20, alpha=0.8, cmap='viridis', norm=norm_kl, edgecolors='none')
            cbar = plt.colorbar(sc, ax=ax, label='KL Divergence (log)')
            ax.set_xlabel('UMAP 1', fontsize=FONT_SIZES['label'], fontweight='bold')
            ax.set_ylabel('UMAP 2', fontsize=FONT_SIZES['label'], fontweight='bold')
            ax.set_title('Unified Analysis: C1 Colored by KL Divergence (log)', fontsize=FONT_SIZES['tick'], fontweight='bold')
            ax.grid(True, alpha=0.3)
            fig_file = unified_dir / 'umap_kl_continuous_log.png'
            safe_savefig(fig, fig_file, dpi=300)
            print(f"   ✓ {fig_file.name}")
        except Exception as e:
            print(f"   Warning: KL continuous UMAP failed: {e}")
    # --- Recompute UMAPs per concentration per channel (subset UMAP) ---
    try:
        conc_dir = unified_dir / 'umap_by_concentration'
        conc_dir.mkdir(exist_ok=True)

        # determine columns to use for UMAP (features)
        if feature_cols:
            umap_features = [c for c in feature_cols if c in df_all.columns]
        else:
            umap_features = [c for c in df_all.columns if pd.api.types.is_numeric_dtype(df_all[c]) and c not in ['channel','cell_line','cell_id','source_file','source_path']]

        if not umap_features:
            print("   Info: no numeric feature columns found for per-concentration UMAPs; skipping")
        else:
            for channel_label, df_chan_all in (('C1', df_c1_clean), ('C0', df_c0_clean)):
                try:
                    if 'concentration' not in df_chan_all.columns:
                        print(f"   Info: channel {channel_label} missing concentration column; skipping")
                        continue
                    out_chan = conc_dir / channel_label
                    out_chan.mkdir(parents=True, exist_ok=True)
                    concs = sorted(df_chan_all['concentration'].dropna().unique())
                    if not concs:
                        print(f"   Info: no concentration values for {channel_label}")
                        continue

                    for conc in concs:
                        try:
                            df_subset = df_chan_all[df_chan_all['concentration'] == conc].copy()
                            if df_subset.empty:
                                continue

                            # select features and clean
                            Xs = df_subset[umap_features].replace([np.inf, -np.inf], np.nan)
                            for col in umap_features:
                                med = Xs[col].median(skipna=True)
                                Xs[col] = Xs[col].fillna(med)

                            # if insufficient rows, skip
                            if len(Xs) < 10:
                                print(f"   Skipping conc {conc} for {channel_label}: only {len(Xs)} rows")
                                continue

                            # scale and compute UMAP on subset
                            Xs_scaled = StandardScaler().fit_transform(Xs.values)
                            reducer_local = UMAP(n_neighbors=min(15, max(5, int(len(Xs_scaled)/10))), min_dist=0.1, n_components=2, random_state=42)
                            coords = reducer_local.fit_transform(Xs_scaled)
                            df_subset['umap_1'] = coords[:,0]
                            df_subset['umap_2'] = coords[:,1]

                            # save CSV for this concentration
                            csv_out = out_chan / f'{channel_label}_conc_{_safe_filename(str(conc))}_tracks.csv'
                            df_subset.to_csv(csv_out, index=False)

                            # plot
                            fig, ax = plt.subplots(figsize=(9,7))
                            ax.scatter(df_subset['umap_1'], df_subset['umap_2'], s=18, alpha=0.8, c='tab:red' if channel_label=='C1' else 'tab:blue')
                            ax.set_title(f'{channel_label} UMAP (recomputed) - conc={conc} (n={len(df_subset)})')
                            ax.set_xlabel('UMAP 1')
                            ax.set_ylabel('UMAP 2')
                            out = out_chan / f'umap_{channel_label}_conc_{_safe_filename(str(conc))}.png'
                            fig.savefig(out, dpi=150, bbox_inches='tight')
                            plt.close(fig)
                            print(f"   Saved recomputed UMAP + CSV for {channel_label} conc={conc}: {out}, {csv_out}")
                        except Exception as e:
                            print(f"   Failed recomputing UMAP for {channel_label} conc={conc}: {e}")
                except Exception as e:
                    print(f"   Failed per-concentration loop for {channel_label}: {e}")
    except Exception as e:
        print(f"   Warning: failed to create per-concentration recomputed UMAPs: {e}")
    # --- UMAP per channel (all rows) colored by concentration ---
    try:
        perchan_dir = unified_dir / 'umap_per_channel'
        perchan_dir.mkdir(exist_ok=True)
        for channel_label, df_chan in (('C1', df_c1_clean), ('C0', df_c0_clean)):
            try:
                if df_chan.empty:
                    print(f"   Info: no rows for channel {channel_label}; skipping per-channel UMAP")
                    continue
                # select features
                if feature_cols:
                    features_chan = [c for c in feature_cols if c in df_chan.columns]
                else:
                    features_chan = [c for c in df_chan.columns if pd.api.types.is_numeric_dtype(df_chan[c]) and c not in ['channel','cell_line','cell_id','source_file','source_path']]

                if not features_chan:
                    print(f"   Info: no numeric features for channel {channel_label}; skipping")
                    continue

                X = df_chan[features_chan].replace([np.inf, -np.inf], np.nan)
                for col in features_chan:
                    med = X[col].median(skipna=True)
                    X[col] = X[col].fillna(med)

                Xs = StandardScaler().fit_transform(X.values)
                reducer_chan = UMAP(n_neighbors=min(30, max(5, int(len(Xs)/50))), min_dist=0.1, n_components=2, random_state=42)
                coords = reducer_chan.fit_transform(Xs)
                df_chan['umap_all_1'] = coords[:,0]
                df_chan['umap_all_2'] = coords[:,1]

                # save CSV with coords
                csv_out = perchan_dir / f'{channel_label}_all_with_umap.csv'
                df_chan.to_csv(csv_out, index=False)

                # color by concentration
                if 'concentration' in df_chan.columns:
                    conc_vals = df_chan['concentration'].values
                    pos = conc_vals[conc_vals > 0]
                    from matplotlib import colors as mcolors
                    cmap = plt.cm.viridis
                    if len(pos) > 0:
                        vmin = max(pos.min(), 1e-6)
                        norm = mcolors.LogNorm(vmin=vmin*0.1, vmax=max(conc_vals.max(), vmin))
                    else:
                        norm = mcolors.Normalize(vmin=np.nanmin(conc_vals), vmax=np.nanmax(conc_vals))
                    fig, ax = plt.subplots(figsize=(10,8))
                    sc = ax.scatter(df_chan['umap_all_1'], df_chan['umap_all_2'], c=_safe_conc_array(df_chan['concentration'].values) if 'concentration' in df_chan.columns else None, cmap=cmap, norm=norm, s=12, alpha=0.8)
                    cbar = plt.colorbar(sc, ax=ax, label='Concentration (nM)')
                else:
                    fig, ax = plt.subplots(figsize=(10,8))
                    ax.scatter(df_chan['umap_all_1'], df_chan['umap_all_2'], s=12, alpha=0.8)

                ax.set_title(f'UMAP for channel {channel_label} (all rows) colored by concentration')
                ax.set_xlabel('UMAP 1')
                ax.set_ylabel('UMAP 2')
                outpng = perchan_dir / f'umap_{channel_label}_all_colored_by_conc.png'
                fig.savefig(outpng, dpi=150, bbox_inches='tight')
                plt.close(fig)
                print(f"   Saved per-channel UMAP for {channel_label}: {outpng} and CSV {csv_out}")
            except Exception as e:
                print(f"   Failed per-channel UMAP for {channel_label}: {e}")
    except Exception as e:
        print(f"   Warning: failed to create per-channel UMAPs: {e}")
    
    # Mahalanobis distance distribution
    if len(mahal_distances) == 0:
        print("   Info: no Mahalanobis distances available - skipping Mahalanobis histogram")
    else:
        fig, ax = plt.subplots(figsize=(12, 6))
        ax.hist(mahal_distances, bins=200, color='steelblue', alpha=0.7, edgecolor='black')

        # Add percentile lines
        colors_pctl = plt.cm.RdYlGn_r(np.linspace(0.2, 0.8, len(percentile_thresholds)))
        for pctl, color in zip(percentile_thresholds, colors_pctl):
            try:
                thresh = safe_percentile(mahal_distances, pctl)
            except Exception:
                thresh = float('nan')
            if not np.isnan(thresh):
                ax.axvline(thresh, linestyle='--', linewidth=1.5, color=color,
                          label=f'p{pctl}: {thresh:.3f}', alpha=0.8)

        ax.set_xlabel('Mahalanobis Distance', fontsize=FONT_SIZES['label'], fontweight='bold')
        ax.set_ylabel('Frequency', fontsize=FONT_SIZES['label'], fontweight='bold')
        ax.set_title('Unified Analysis: Mahalanobis Distance Distribution (All C1)', fontsize=FONT_SIZES['label'], fontweight='bold')
        ax.set_yscale('log')
        ax.legend(fontsize=FONT_SIZES['annotation'], loc='upper right')
        ax.grid(axis='y', alpha=0.3)

        fig_file = unified_dir / 'mahal_distribution_multi_threshold.png'
        try:
            safe_savefig(fig, fig_file, dpi=300)
            print(f"   ✓ {fig_file.name}")
        except Exception as e:
            print(f"   Warning: failed to save Mahalanobis distribution figure: {e}")

    # KL divergence histogram (if present and non-empty)
    if 'kl_divergence' in df_c1_clean.columns and df_c1_clean['kl_divergence'].notna().sum() > 0:
        try:
            kl_vals = df_c1_clean['kl_divergence'].values
            fig, ax = plt.subplots(figsize=(12, 6))
            ax.hist(kl_vals[~np.isnan(kl_vals)], bins=200, color='olive', alpha=0.7, edgecolor='black')
            for pctl in percentile_thresholds:
                try:
                    thr = safe_percentile(kl_vals, pctl)
                    ax.axvline(thr, linestyle='--', linewidth=1.5, color='grey', label=f'p{pctl}: {thr:.3f}', alpha=0.7)
                except Exception:
                    pass
            ax.set_xlabel('KL Divergence', fontsize=FONT_SIZES['label'], fontweight='bold')
            ax.set_ylabel('Frequency', fontsize=FONT_SIZES['label'], fontweight='bold')
            ax.set_title('Unified Analysis: KL Divergence Distribution (All C1)', fontsize=FONT_SIZES['label'], fontweight='bold')
            ax.set_yscale('log')
            ax.legend(fontsize=FONT_SIZES['annotation'], loc='upper right')
            ax.grid(axis='y', alpha=0.3)
            fig_file = unified_dir / 'kl_distribution_multi_threshold.png'
            safe_savefig(fig, fig_file, dpi=300)
            print(f"   ✓ {fig_file.name}")
        except Exception as e:
            print(f"   Warning: KL histogram failed: {e}")
    
    # ========================================================================
    # p99 AGGREGATE UMAPS + METRIC-DRIVER FEATURE IMPORTANCE (global, not per-cellline)
    # ========================================================================
    try:
        # Mahalanobis p99 aggregates
        p99_mahal = safe_percentile(mahal_distances, 99.5)
        df_c1_clean['is_aggregate_mahal_p99'] = df_c1_clean['mahal_distance'] >= p99_mahal

        if X_umap_c1 is not None:
            fig, ax = plt.subplots(figsize=(14, 10))
            ax.scatter(df_c0_clean['umap_1'], df_c0_clean['umap_2'], c='lightgrey', s=5, alpha=0.2, label='C0 baseline')
            # Only plot aggregates from C1 rows (aggregates only possible in C1 channel)
            df_c1_plot = df_c1_clean.copy()
            if 'channel' in df_c1_plot.columns:
                df_c1_plot = df_c1_plot[df_c1_plot['channel'] == 'C1']
            mask = df_c1_plot['is_aggregate_mahal_p99']
            ax.scatter(df_c1_plot.loc[~mask, 'umap_1'], df_c1_plot.loc[~mask, 'umap_2'], c='blue', s=10, alpha=0.35, label='non-agg')
            ax.scatter(df_c1_plot.loc[mask, 'umap_1'], df_c1_plot.loc[mask, 'umap_2'], c='red', s=20, alpha=0.9, label='agg (p99)')
            ax.set_xlabel('UMAP 1')
            ax.set_ylabel('UMAP 2')
            ax.set_title('Unified UMAP: Mahalanobis p99 aggregates (red)')
            ax.legend()
            fig_file = unified_dir / 'umap_mahal_p99_aggregates.png'
            safe_savefig(fig, fig_file, dpi=300)
            print(f"   ✓ {fig_file.name}")

        # Feature importance for Mahalanobis p99 aggregates (global)
        drivers_dir = unified_dir / 'metric_drivers'
        drivers_dir.mkdir(exist_ok=True)
        try:
            df_imp_mahal = analyze_feature_importance(X_c0_scaled, df_c1_clean, feature_cols, df_c1_clean['mahal_distance'].values, 'is_aggregate_mahal_p99', percentile=99.5)
            df_imp_mahal.to_csv(drivers_dir / 'feature_importance_mahal_p995.csv', index=False)
            # Save a simple barplot of top features by mean_diff
            if len(df_imp_mahal) > 0:
                top = df_imp_mahal.sort_values('mann_whitney_pvalue').head(20)
                fig, ax = plt.subplots(figsize=(8, max(4, len(top)/2)))
                ax.barh(top['feature_col'], top['mean_diff'], color='teal')
                ax.set_xlabel('Mean difference (agg - non-agg) [z-scored]')
                ax.set_title('Top features driving Mahalanobis p99.5 aggregates')
                fig_file = drivers_dir / 'top_features_mahal_p995.png'
                safe_savefig(fig, fig_file, dpi=200)
                print(f"   ✓ {fig_file.name}")

                # Also create histograms for the top 6 features comparing agg vs non-agg
                top_features = top['feature_col'].head(6).tolist()
                for feat in top_features:
                    try:
                        # Use only C1 rows for agg/non-agg feature comparisons
                        df_feat = df_c1_clean.copy()
                        if 'channel' in df_feat.columns:
                            df_feat = df_feat[df_feat['channel'] == 'C1']
                        agg_vals = df_feat.loc[df_feat['is_aggregate_mahal_p99'], feat].dropna().values if 'is_aggregate_mahal_p99' in df_feat.columns else np.array([])
                        nonagg_vals = df_feat.loc[~df_feat['is_aggregate_mahal_p99'], feat].dropna().values if 'is_aggregate_mahal_p99' in df_feat.columns else np.array([])
                        # determine common binning across both groups
                        combined = np.concatenate([agg_vals, nonagg_vals]) if agg_vals.size + nonagg_vals.size > 0 else np.array([])
                        if combined.size == 0:
                            continue
                        bins = 50
                        vmin, vmax = np.nanmin(combined), np.nanmax(combined)
                        fig, ax = plt.subplots(figsize=(8, 4))
                        ax.hist(nonagg_vals, bins=bins, range=(vmin, vmax), alpha=0.6, label='non-agg', color='blue', density=True)
                        ax.hist(agg_vals, bins=bins, range=(vmin, vmax), alpha=0.6, label='agg', color='red', density=True)
                        ax.set_title(f'{feat}: aggregates vs non-aggregates (Mahalanobis p99.5)')
                        ax.set_xlabel(f'{feat}')
                        ax.set_ylabel('Count')
                        ax.legend()
                        fig_file = drivers_dir / f'hist_{feat}_mahal_p995.png'
                        safe_savefig(fig, fig_file, dpi=200)
                    except Exception:
                        pass
        except Exception as e:
            print(f"   Warning: Mahalanobis feature importance failed: {e}")

        # KL p99 aggregates and drivers
        if 'kl_divergence' in df_c1_clean.columns:
        
            kl_vals_all = df_c1_clean['kl_divergence'].values
            p99_kl = safe_percentile(kl_vals_all, 99.5)
            df_c1_clean['is_aggregate_kl_p99'] = df_c1_clean['kl_divergence'] >= p99_kl

            if X_umap_c1 is not None:
                fig, ax = plt.subplots(figsize=(14, 10))
                ax.scatter(df_c0_clean['umap_1'], df_c0_clean['umap_2'], c='lightgrey', s=5, alpha=0.2, label='C0 baseline')
                # Only use C1 rows for aggregate selection/plotting
                df_c1_plot = df_c1_clean.copy()
                if 'channel' in df_c1_plot.columns:
                    df_c1_plot = df_c1_plot[df_c1_plot['channel'] == 'C1']
                maskk = df_c1_plot['is_aggregate_kl_p99']
                ax.scatter(df_c1_plot.loc[~maskk, 'umap_1'], df_c1_plot.loc[~maskk, 'umap_2'], c='blue', s=10, alpha=0.35, label='non-agg')
                ax.scatter(df_c1_plot.loc[maskk, 'umap_1'], df_c1_plot.loc[maskk, 'umap_2'], c='red', s=20, alpha=0.9, label='agg (p99)')
                ax.set_xlabel('UMAP 1')
                ax.set_ylabel('UMAP 2')
                ax.set_title('Unified UMAP: KL p99 aggregates (red)')
                ax.legend()
                fig_file = unified_dir / 'umap_kl_p99_aggregates.png'
                safe_savefig(fig, fig_file, dpi=300)
                print(f"   ✓ {fig_file.name}")

                df_imp_kl = analyze_feature_importance(X_c0_scaled, df_c1_clean, feature_cols, df_c1_clean['kl_divergence'].values, 'is_aggregate_kl_p99', percentile=99.5)
                df_imp_kl.to_csv(drivers_dir / 'feature_importance_kl_p995.csv', index=False)
                if len(df_imp_kl) > 0:
                    topk = df_imp_kl.sort_values('mann_whitney_pvalue').head(20)
                    fig, ax = plt.subplots(figsize=(8, max(4, len(topk)/2)))
                    ax.barh(topk['feature_col'], topk['mean_diff'], color='darkorange')
                    ax.set_xlabel('Mean difference (agg - non-agg) [z-scored]')
                    ax.set_title('Top features driving KL p99.5 aggregates')
                    fig_file = drivers_dir / 'top_features_kl_p995.png'
                    safe_savefig(fig, fig_file, dpi=200)
                    print(f"   ✓ {fig_file.name}")

                    # Histograms for top features (agg vs non-agg) with consistent bins
                    top_features_k = topk['feature_col'].head(6).tolist()
                    for feat in top_features_k:
                        try:
                            agg_vals = df_c1_clean.loc[df_c1_clean['is_aggregate_kl_p99'], feat].dropna().values if 'is_aggregate_kl_p99' in df_c1_clean.columns else np.array([])
                            nonagg_vals = df_c1_clean.loc[~df_c1_clean['is_aggregate_kl_p99'], feat].dropna().values if 'is_aggregate_kl_p99' in df_c1_clean.columns else np.array([])
                            combined = np.concatenate([agg_vals, nonagg_vals]) if agg_vals.size + nonagg_vals.size > 0 else np.array([])
                            if combined.size == 0:
                                continue
                            bins = 50
                            vmin, vmax = np.nanmin(combined), np.nanmax(combined)
                            fig, ax = plt.subplots(figsize=(8, 4))
                            ax.hist(nonagg_vals, bins=bins, range=(vmin, vmax), alpha=0.6, label='non-agg', color='blue', density=True)
                            ax.hist(agg_vals, bins=bins, range=(vmin, vmax), alpha=0.6, label='agg', color='red', density=True)
                            ax.set_title(f'{feat}: aggregates vs non-aggregates (KL p99.5)')
                            ax.set_xlabel(f'{feat}')
                            ax.set_ylabel('Count')
                            ax.legend()
                            fig_file = drivers_dir / f'hist_{feat}_kl_p995.png'
                            safe_savefig(fig, fig_file, dpi=200)
                        except Exception:
                            pass
                # Combined p99 mask: both Mahalanobis p99 AND KL p99
                try:
                    if 'is_aggregate_mahal_p99' in df_c1_clean.columns and 'is_aggregate_kl_p99' in df_c1_clean.columns and X_umap_c1 is not None:
                        df_c1_clean['is_aggregate_both_p99'] = df_c1_clean['is_aggregate_mahal_p99'] & df_c1_clean['is_aggregate_kl_p99']
                        mask_both = df_c1_clean['is_aggregate_both_p99']
                        fig, ax = plt.subplots(figsize=(14, 10))
                        ax.scatter(df_c0_clean['umap_1'], df_c0_clean['umap_2'], c='lightgrey', s=5, alpha=0.2, label='C0 baseline')
                        ax.scatter(df_c1_clean.loc[~mask_both, 'umap_1'], df_c1_clean.loc[~mask_both, 'umap_2'], c='blue', s=10, alpha=0.35, label='non-agg')
                        ax.scatter(df_c1_clean.loc[mask_both, 'umap_1'], df_c1_clean.loc[mask_both, 'umap_2'], c='red', s=30, alpha=0.95, label='agg (both p99)')
                        ax.set_xlabel('UMAP 1')
                        ax.set_ylabel('UMAP 2')
                        ax.set_title('Unified UMAP: Both Mahalanobis p99 AND KL p99 aggregates (red)')
                        ax.legend()
                        fig_file = unified_dir / 'umap_both_p99_aggregates.png'
                        safe_savefig(fig, fig_file, dpi=300)
                        print(f"   ✓ {fig_file.name}")
                except Exception as e:
                    print(f"   Warning: combined p99 UMAP failed: {e}")
            # --- p99.5 (99.5th percentile) UMAPs ---
            try:
                p995_mahal = safe_percentile(mahal_distances, 99.5)
                if not np.isnan(p995_mahal):
                    df_c1_clean['is_aggregate_mahal_p995'] = df_c1_clean['mahal_distance'] >= p995_mahal
                    if X_umap_c1 is not None:
                        fig, ax = plt.subplots(figsize=(14, 10))
                        ax.scatter(df_c0_clean['umap_1'], df_c0_clean['umap_2'], c='lightgrey', s=5, alpha=0.2, label='C0 baseline')
                        mask_p995 = df_c1_clean['is_aggregate_mahal_p995']
                        ax.scatter(df_c1_clean.loc[~mask_p995, 'umap_1'], df_c1_clean.loc[~mask_p995, 'umap_2'], c='blue', s=10, alpha=0.35, label='non-agg')
                        ax.scatter(df_c1_clean.loc[mask_p995, 'umap_1'], df_c1_clean.loc[mask_p995, 'umap_2'], c='red', s=30, alpha=0.95, label='agg (p99.5)')
                        ax.set_xlabel('UMAP 1')
                        ax.set_ylabel('UMAP 2')
                        ax.set_title('Unified UMAP: Mahalanobis p99.5 aggregates (red)')
                        ax.legend()
                        fig_file = unified_dir / 'umap_mahal_p995_aggregates.png'
                        safe_savefig(fig, fig_file, dpi=300)
                        print(f"   ✓ {fig_file.name}")
            except Exception as e:
                print(f"   Warning: p99.5 Mahalanobis UMAP failed: {e}")

            if 'kl_divergence' in df_c1_clean.columns:
                try:
                    kl_vals_all = df_c1_clean['kl_divergence'].values
                    p995_kl = safe_percentile(kl_vals_all, 99.5)
                    if not np.isnan(p995_kl):
                        df_c1_clean['is_aggregate_kl_p995'] = df_c1_clean['kl_divergence'] >= p995_kl
                        if X_umap_c1 is not None:
                            fig, ax = plt.subplots(figsize=(14, 10))
                            ax.scatter(df_c0_clean['umap_1'], df_c0_clean['umap_2'], c='lightgrey', s=5, alpha=0.2, label='C0 baseline')
                            maskk_p995 = df_c1_clean['is_aggregate_kl_p995']
                            ax.scatter(df_c1_clean.loc[~maskk_p995, 'umap_1'], df_c1_clean.loc[~maskk_p995, 'umap_2'], c='blue', s=10, alpha=0.35, label='non-agg')
                            ax.scatter(df_c1_clean.loc[maskk_p995, 'umap_1'], df_c1_clean.loc[maskk_p995, 'umap_2'], c='red', s=30, alpha=0.95, label='agg (p99.5)')
                            ax.set_xlabel('UMAP 1')
                            ax.set_ylabel('UMAP 2')
                            ax.set_title('Unified UMAP: KL p99.5 aggregates (red)')
                            ax.legend()
                            fig_file = unified_dir / 'umap_kl_p995_aggregates.png'
                            safe_savefig(fig, fig_file, dpi=300)
                            print(f"   ✓ {fig_file.name}")
                except Exception as e:
                    print(f"   Warning: p99.5 KL UMAP failed: {e}")
        else:
            print("   Note: KL scores not available - skipping KL p99 analysis")
    except Exception as e:
        print(f"   Warning: p99 aggregate UMAPs or driver analysis failed: {e}")
    
    # Multi-threshold comparison by cell line (guarded)
    try:
        if isinstance(df_multi_threshold, pd.DataFrame) and not df_multi_threshold.empty:
            fig, ax = plt.subplots(figsize=(12, 6))
            x_pos = np.arange(len(percentile_thresholds))
            width = 0.2
            any_plotted = False
            for i, cell_line in enumerate(cell_lines):
                colname = f'{cell_line}_pct'
                if colname in df_multi_threshold.columns:
                    values = df_multi_threshold[colname].values
                    ax.bar(x_pos + i*width, values, width, label=cell_line, alpha=0.8)
                    any_plotted = True

            if any_plotted:
                ax.set_xlabel('Percentile Threshold', fontsize=FONT_SIZES['label'], fontweight='bold')
                ax.set_ylabel('% Aggregates', fontsize=FONT_SIZES['label'], fontweight='bold')
                ax.set_title('Unified Analysis: Aggregate Prevalence by Cell Line (Multi-Threshold)', fontsize=FONT_SIZES['label'], fontweight='bold')
                ax.set_xticks(x_pos + width)
                ax.set_xticklabels([f'p{p}' for p in percentile_thresholds])
                ax.legend(fontsize=FONT_SIZES['tick'])
                ax.grid(axis='y', alpha=0.3)

                fig_file = unified_dir / 'multi_threshold_by_cellline.png'
                safe_savefig(fig, fig_file, dpi=300)
                print(f"   ✓ {fig_file.name}")
            else:
                print("   Info: df_multi_threshold has no per-cell-line percentage columns - skipping multi-threshold by cell line plot")
        else:
            print("   Info: multi-threshold summary is empty or missing - skipping multi-threshold by cell line plot")
    except Exception as e:
        print(f"   Warning: failed to create multi-threshold by cell line plot: {e}")

    # ========================================================================
    # EXTRA COMPARISON PLOTS ACROSS CELL LINES
    # ========================================================================
    print(f"\n10b. Creating cross-cell-line comparison plots...")
    cell_lines_unique = sorted(df_c1_clean['cell_line'].unique())

    # 1) UMAP panels per cell line (C1 only)
    try:
        n = len(cell_lines_unique)
        ncols = 2
        nrows = int(np.ceil(n / ncols))
        fig, axes = plt.subplots(nrows=nrows, ncols=ncols, figsize=(6*ncols, 5*nrows))
        axes = axes.flatten()
        for ax_idx, cl in enumerate(cell_lines_unique):
            ax = axes[ax_idx]
            df_cl = df_c1_clean[df_c1_clean['cell_line'] == cl]
            if len(df_cl) == 0:
                ax.text(0.5, 0.5, 'No data', ha='center', va='center')
                continue
            sc = ax.scatter(df_cl['umap_1'], df_cl['umap_2'], c=df_cl['mahal_distance'], s=10, cmap='YlOrRd', alpha=0.7)
            ax.set_title(f'{cl} (C1)')
            ax.set_xlabel('UMAP 1')
            ax.set_ylabel('UMAP 2')
            plt.colorbar(sc, ax=ax, fraction=0.05)
        # hide extra axes
        for j in range(n, len(axes)):
            fig.delaxes(axes[j])
        plt.tight_layout()
        fig_file = unified_dir / 'umap_c1_by_cellline.png'
        safe_savefig(fig, fig_file, dpi=300)
        print(f"   ✓ {fig_file.name}")
    except Exception as e:
        print(f"   Warning: failed to create UMAP panels per cell line: {e}")

    # 2) Overlaid Mahalanobis distributions per cell line
    try:
        fig, ax = plt.subplots(figsize=(12, 6))
        bins = 200
        for cl in cell_lines_unique:
            vals = df_c1_clean.loc[df_c1_clean['cell_line'] == cl, 'mahal_distance'].values
            if len(vals) > 0:
                ax.hist(vals, bins=bins, alpha=0.5, label=f'{cl} (n={len(vals):,})')
        ax.set_yscale('log')
        ax.set_xlabel('Mahalanobis Distance')
        ax.set_ylabel('Frequency (log)')
        ax.set_title('Mahalanobis Distance Distribution by Cell Line (C1)')
        ax.legend(fontsize=FONT_SIZES['annotation'])
        ax.grid(True, alpha=0.3)
        fig_file = unified_dir / 'mahal_distribution_by_cellline.png'
        safe_savefig(fig, fig_file, dpi=300)
        print(f"   ✓ {fig_file.name}")
    except Exception as e:
        print(f"   Warning: failed to create Mahalanobis overlay: {e}")

    # 2b) Overlaid KL distributions per cell line (if KL exists)
    try:
        if 'kl_divergence' in df_c1_clean.columns:
            fig, ax = plt.subplots(figsize=(12, 6))
            bins = 200
            for cl in cell_lines_unique:
                vals = df_c1_clean.loc[df_c1_clean['cell_line'] == cl, 'kl_divergence'].values
                if len(vals) > 0:
                    ax.hist(vals[~np.isnan(vals)], bins=bins, alpha=0.5, label=f'{cl} (n={np.sum(~np.isnan(vals)):,})')
            ax.set_yscale('log')
            ax.set_xlabel('KL Divergence')
            ax.set_ylabel('Frequency (log)')
            ax.set_title('KL Divergence Distribution by Cell Line (C1)')
            ax.legend(fontsize=FONT_SIZES['annotation'])
            ax.grid(True, alpha=0.3)
            fig_file = unified_dir / 'kl_distribution_by_cellline.png'
            safe_savefig(fig, fig_file, dpi=300)
            print(f"   ✓ {fig_file.name}")
    except Exception as e:
        print(f"   Warning: failed to create KL overlay: {e}")

    # 3) Concentration dependence per cell line (p99 threshold from unified baseline)
    # Ensure p99 threshold is computed from KL divergence (canonical). Fall back to Mahalanobis p99 if KL missing.
    try:
        # Use p99.5 as the canonical aggregate threshold for unified analysis
        if 'kl_divergence' in df_c1_clean.columns and df_c1_clean['kl_divergence'].notna().sum() > 0:
            try:
                p99_threshold = safe_percentile(df_c1_clean['kl_divergence'].values[~np.isnan(df_c1_clean['kl_divergence'].values)], 99.5)
            except Exception:
                p99_threshold = float(np.nan)
            df_c1_clean['is_aggregate_p99_unified'] = df_c1_clean['kl_divergence'] >= p99_threshold
        else:
            # fallback to Mahalanobis p99.5 when KL is unavailable
            p99_threshold = safe_percentile(mahal_distances, 99.5)
            df_c1_clean['is_aggregate_p99_unified'] = df_c1_clean['mahal_distance'] >= p99_threshold

        # canonical aggregate mask used by downstream analyses
        aggregate_mask_p99 = df_c1_clean['is_aggregate_p99_unified'].values
        # set the universal 'is_aggregate' column to this KL-p99 definition (or mahal fallback)
        df_c1_clean['is_aggregate'] = df_c1_clean['is_aggregate_p99_unified']

        conc_dir = unified_dir / 'concentration_by_cellline'
        conc_dir.mkdir(exist_ok=True)
        p99 = p99_threshold
        # Create two-panel figure: top = % aggregates, bottom = raw number of aggregates
        fig, (ax1, ax2) = plt.subplots(nrows=2, ncols=1, figsize=(10, 10), sharex=True)
        for cl in cell_lines_unique:
            df_cl = df_c1_clean[df_c1_clean['cell_line'] == cl]
            if df_cl.empty:
                continue
            concs = sorted(df_cl['concentration'].dropna().unique())
            xs = []
            ys = []
            ys_n = []
            for conc in concs:
                dfc = df_cl[df_cl['concentration'] == conc]
                if len(dfc) == 0:
                    continue
                # Use the unified p99 boolean mask for prevalence calculation.
                # Aggregates originate only from C1; restrict counting to C1 rows
                if 'channel' in dfc.columns:
                    dfc_c1 = dfc.loc[dfc['channel'] == 'C1']
                else:
                    dfc_c1 = dfc
                n_agg = int(np.sum(dfc_c1['is_aggregate_p99_unified'].values)) if len(dfc_c1) > 0 else 0
                pct = n_agg / len(dfc_c1) * 100 if len(dfc_c1) > 0 else 0.0
                xs.append(conc)
                ys.append(pct)
                ys_n.append(n_agg)
            # plot each cell line once (avoid per-point legend entries)
            if len(xs) > 0:
                ax1.semilogx(xs, ys, marker='o', label=cl)
                ax2.semilogx(xs, ys_n, marker='s', linestyle='--', label=cl)
        ax1.set_ylabel('% Aggregates (p99.5 unified)')
        ax1.set_title('Aggregate Prevalence vs Concentration by Cell Line (p99.5 unified baseline)')
        ax1.legend()
        ax1.grid(True, which='both', alpha=0.3)

        ax2.set_xlabel('Cetuximab [nM] (log)')
        ax2.set_ylabel('Number of Aggregates (counts)')
        ax2.legend()
        ax2.grid(True, which='both', alpha=0.3)

        fig_file = conc_dir / 'concentration_dependence_by_cellline.png'
        safe_savefig(fig, fig_file, dpi=300)
        print(f"   ✓ {fig_file.name}")
    except Exception as e:
        print(f"   Warning: failed to create concentration dependence by cell line: {e}")

    # 4) Feature means per cell line (heatmap)
    try:
        feat_dir = unified_dir / 'feature_comparisons'
        feat_dir.mkdir(exist_ok=True)
        # Use feature_cols detected earlier; fall back to numeric columns
        feat_cols = feature_cols if feature_cols is not None else [c for c in df_all.columns if c not in ['experiment_condition','cell_line','cell_id','channel','source_file'] and pd.api.types.is_numeric_dtype(df_all[c])]
        df_means = df_all.groupby('cell_line')[feat_cols].mean()
        df_means.to_csv(feat_dir / 'feature_means_by_cellline.csv')
        # Z-score across cell lines for heatmap
        df_z = (df_means - df_means.mean()) / (df_means.std() + 1e-9)
        fig, ax = plt.subplots(figsize=(14, max(4, len(feat_cols)//4)))
        sns.heatmap(df_z.T, cmap='vlag', center=0, ax=ax)
        ax.set_xlabel('Cell line')
        ax.set_ylabel('Feature')
        ax.set_title('Feature Means (z-scored) by Cell Line')
        fig_file = feat_dir / 'feature_means_heatmap.png'
        safe_savefig(fig, fig_file, dpi=300)
        print(f"   ✓ {fig_file.name} (and CSV)")
    except Exception as e:
        print(f"   Warning: failed to create feature comparison heatmap: {e}")
    
    # ========================================================================
    # 11. CONCENTRATION DEPENDENCE PER CELL LINE (UNIFIED BASELINE)
    # ========================================================================
    print(f"\n11. Analyzing concentration dependence per cell line (using unified p99 baseline)...")

    # Note: p99_threshold and 'is_aggregate_p99_unified' are defined earlier using KL divergence when available.
    conc_dir_all = unified_dir / 'concentration_by_cellline'
    conc_dir_all.mkdir(exist_ok=True)

    per_cell_summaries = []
    cell_lines_unique = sorted(df_c1_clean['cell_line'].unique())
    for cl in cell_lines_unique:
        try:
            df_cl = df_c1_clean[df_c1_clean['cell_line'] == cl]
            out_dir = conc_dir_all / cl
            out_dir.mkdir(parents=True, exist_ok=True)

            conc_data = []
            conc_values = sorted(df_cl['concentration'].dropna().unique())
            for conc in conc_values:
                df_conc = df_cl[df_cl['concentration'] == conc]
                n_total = len(df_conc)
                n_agg = int(np.sum(df_conc['is_aggregate_p99_unified'].values)) if n_total>0 else 0
                pct = float(n_agg / n_total * 100) if n_total>0 else 0.0

                mahal_vals = df_conc['mahal_distance'].values if 'mahal_distance' in df_conc.columns else np.array([np.nan]*len(df_conc))
                kl_vals = df_conc['kl_divergence'].values if 'kl_divergence' in df_conc.columns else np.array([np.nan]*len(df_conc))

                conc_data.append({
                    'cell_line': cl,
                    'concentration': conc,
                    'n_total': n_total,
                    'n_aggregates_p99_unified': n_agg,
                    'pct_aggregates_p99_unified': pct,
                    'mahal_mean': np.nanmean(mahal_vals) if len(mahal_vals)>0 else np.nan,
                    'mahal_median': np.nanmedian(mahal_vals) if len(mahal_vals)>0 else np.nan,
                    'mahal_std': np.nanstd(mahal_vals) if len(mahal_vals)>0 else np.nan,
                    'mahal_p99': safe_percentile(mahal_vals, 99.5) if len(mahal_vals)>0 else np.nan,
                    'kl_mean': np.nanmean(kl_vals) if len(kl_vals)>0 else np.nan,
                    'kl_median': np.nanmedian(kl_vals) if len(kl_vals)>0 else np.nan,
                    'kl_std': np.nanstd(kl_vals) if len(kl_vals)>0 else np.nan,
                    'kl_p99': safe_percentile(kl_vals, 99.5) if len(kl_vals)>0 else np.nan,
                })

            df_cl_conc = pd.DataFrame(conc_data)
            df_cl_conc.to_csv(out_dir / f'concentration_dependence_{cl}.csv', index=False)
            per_cell_summaries.append(df_cl_conc)

            # Plot % aggregates vs concentration (log x, linear y)
            try:
                fig, ax = plt.subplots(figsize=(8, 5))
                treated = df_cl_conc[df_cl_conc['concentration'] > 0].sort_values('concentration')
                control = df_cl_conc[df_cl_conc['concentration'] == 0]
                if not treated.empty:
                    ax.semilogx(treated['concentration'], treated['pct_aggregates_p99_unified'], marker='o', color='red')
                if not control.empty:
                    ax.scatter([0.0001], [control.iloc[0]['pct_aggregates_p99_unified']], s=100, marker='s', color='blue')
                ax.set_xlabel('Cetuximab [nM] (log scale)')
                ax.set_ylabel('% Aggregates (p99 unified)')
                ax.set_title(f'{cl}: Aggregate Prevalence vs Concentration (p99 unified)')
                ax.grid(True, which='both', alpha=0.3)
                safe_savefig(fig, out_dir / f'concentration_pct_aggregates_{cl}.png', dpi=200)
            except Exception as e:
                print(f"   Warning: failed to plot pct aggregates for {cl}: {e}")

            # Plot Mahalanobis medians/p95 vs concentration
            try:
                fig, ax = plt.subplots(figsize=(8, 5))
                if not df_cl_conc[df_cl_conc['concentration']>0].empty:
                    treated = df_cl_conc[df_cl_conc['concentration']>0].sort_values('concentration')
                    ax.semilogx(treated['concentration'], treated['mahal_median'], marker='o', label='Median Mahal', color='green')
                    ax.semilogx(treated['concentration'], treated['mahal_p99'], marker='^', label='p99 Mahal', color='purple')
                if not df_cl_conc[df_cl_conc['concentration']==0].empty:
                    c0 = df_cl_conc[df_cl_conc['concentration']==0].iloc[0]
                    ax.scatter([0.0001], [c0['mahal_median']], s=100, color='blue')
                ax.set_xlabel('Cetuximab [nM] (log)')
                ax.set_ylabel('Mahalanobis Distance (log)')
                ax.set_title(f'{cl}: Mahalanobis Distance vs Concentration')
                ax.legend()
                ax.grid(True, which='both', alpha=0.3)
                safe_savefig(fig, out_dir / f'concentration_mahal_{cl}.png', dpi=200)
            except Exception as e:
                print(f"   Warning: failed to plot mahal for {cl}: {e}")

            # Plot KL medians/p95 vs concentration (if available)
            if 'kl_divergence' in df_c1_clean.columns:
                try:
                    fig, ax = plt.subplots(figsize=(8, 5))
                    if not df_cl_conc[df_cl_conc['concentration']>0].empty:
                        treated = df_cl_conc[df_cl_conc['concentration']>0].sort_values('concentration')
                        ax.semilogx(treated['concentration'], treated['kl_median'], marker='o', label='Median KL', color='darkorange')
                        ax.semilogx(treated['concentration'], treated['kl_p99'], marker='^', label='p99 KL', color='magenta')
                    if not df_cl_conc[df_cl_conc['concentration']==0].empty:
                        c0 = df_cl_conc[df_cl_conc['concentration']==0].iloc[0]
                        ax.scatter([0.0001], [c0['kl_median']], s=100, color='blue')
                    ax.set_xlabel('Cetuximab [nM] (log)')
                    ax.set_ylabel('KL Divergence (log)')
                    ax.set_title(f'{cl}: KL Divergence vs Concentration')
                    ax.legend()
                    ax.grid(True, which='both', alpha=0.3)
                    safe_savefig(fig, out_dir / f'concentration_kl_{cl}.png', dpi=200)
                except Exception as e:
                    print(f"   Warning: failed to plot KL for {cl}: {e}")

        except Exception as e:
            print(f"   Warning: failed concentration analysis for {cl}: {e}")

    # Combined CSV across cell lines
    if len(per_cell_summaries) > 0:
        df_conc_summary = pd.concat(per_cell_summaries, ignore_index=True)
        df_conc_summary.to_csv(unified_dir / 'concentration_dependence_by_cellline.csv', index=False)
        print(f"\n   ✓ Saved per-cell-line concentration summaries to concentration_by_cellline/ and combined CSV")
    else:
        df_conc_summary = pd.DataFrame()

    # Also plot KL statistics vs concentration if available
    if 'kl_median' in df_conc_summary.columns:
        try:
            fig, ax = plt.subplots(figsize=(10, 6))
            treated = df_conc_summary[df_conc_summary['concentration'] > 0].sort_values('concentration')
            if not treated.empty:
                ax.semilogx(treated['concentration'], treated['kl_median'], marker='o', color='darkorange', label='Median KL')
                # Use kl_p99 if available, otherwise use kl_p95 column if present
                if 'kl_p99' in treated.columns:
                    ax.semilogx(treated['concentration'], treated['kl_p99'], marker='^', color='magenta', label='p99 KL')
                elif 'kl_p95' in treated.columns:
                    ax.semilogx(treated['concentration'], treated['kl_p95'], marker='^', color='magenta', label='p95 KL')
            # Add control point (concentration == 0) from the combined summary if present
            if 'concentration' in df_conc_summary.columns:
                control_rows = df_conc_summary[df_conc_summary['concentration'] == 0]
                if not control_rows.empty and 'kl_median' in control_rows.columns:
                    ax.scatter([0.0001], [control_rows.iloc[0]['kl_median']], s=200, marker='s', color='blue', edgecolors='black', linewidths=1.5, zorder=5)
            ax.set_xlabel('Cetuximab [nM] (log)', fontsize=FONT_SIZES['tick'], fontweight='bold')
            ax.set_ylabel('KL Divergence (log)', fontsize=FONT_SIZES['tick'], fontweight='bold')
            ax.set_title('Unified: KL Divergence vs Concentration', fontsize=FONT_SIZES['label'], fontweight='bold')
            ax.grid(True, which='both', alpha=0.3)
            ax.legend()
            fig_file = unified_dir / 'concentration_dependence_kl.png'
            safe_savefig(fig, fig_file, dpi=300)
            print(f"   ✓ {fig_file.name}")
        except Exception as e:
            print(f"   Warning: KL concentration dependence plot failed: {e}")
    
    # ========================================================================
    # SUMMARY
    # ========================================================================
    print(f"\n{'='*80}")
    print(f"UNIFIED ANALYSIS COMPLETE")
    print(f"{'='*80}")
    
    print(f"\nKey Results:")
    print(f"  Total C1 tracks analyzed: {len(df_c1_clean):,}")
    try:
        print(f"  Aggregates at p99 threshold ({p99_threshold:.4f}): {np.sum(aggregate_mask_p99):,} ({np.sum(aggregate_mask_p99)/len(df_c1_clean)*100:.2f}%)")
    except Exception:
        # backward compatible fallback if variables missing
        if 'p95_threshold' in locals() and 'aggregate_mask_p95' in locals():
            print(f"  Aggregates at p95 threshold ({p95_threshold:.4f}): {np.sum(aggregate_mask_p95):,} ({np.sum(aggregate_mask_p95)/len(df_c1_clean)*100:.2f}%)")
    print(f"  Mahalanobis distance range: [{mahal_stats['min']:.4f}, {mahal_stats['max']:.4f}]")
    print(f"\nOutput files saved to: {unified_dir}")
    
    return {
        'df_c0': df_c0_clean,
        'df_c1': df_c1_clean,
        'mahal_distances': mahal_distances,
        'mahal_stats': mahal_stats,
        'c0_mean': c0_mean,
        'cov_matrix': cov_matrix,
        'df_multi_threshold': df_multi_threshold,
    'df_conc_summary': df_conc_summary,
    'kl_scores': df_c1_clean['kl_divergence'].values if 'kl_divergence' in df_c1_clean.columns else None,
    'df_multi_threshold_kl': df_multi_threshold_kl if 'df_multi_threshold_kl' in locals() else None,
        'feature_cols': feature_cols,
    }


# ============================================================================
# PER-CELLLINE ANALYSIS (LEGACY - KEPT FOR REFERENCE)
# ============================================================================

def analyze_single_cellline_kl(base_folder, cell_line, output_base_dir, percentile=95):
    """
    Complete KL divergence focused analysis for a single cell line.
    """
    
    output_base_dir = Path(output_base_dir)
    cell_line_output = output_base_dir / cell_line
    cell_line_output.mkdir(parents=True, exist_ok=True)
    
    print(f"\n{'='*80}")
    print(f"ANALYZING: {cell_line} (KL DIVERGENCE FOCUS)")
    print(f"{'='*80}")
    # local defaults used by multi-threshold and plotting code in this function
    percentile_thresholds = [90, 92, 94, 95, 96, 98, 99]
    # Ensure local variables expected by downstream blocks exist and are cell-line specific
    # single-cellline flow should not rely on unified-level variables
    cell_lines = [cell_line]
    unified_dir = cell_line_output
    df_multi_threshold = pd.DataFrame()
    df_multi_threshold_kl = None
    mahal_distances = np.array([])
    mahal_stats = {'min': np.nan, 'max': np.nan, 'mean': np.nan, 'median': np.nan}
    df_all = pd.DataFrame()
    df_conc_summary = pd.DataFrame()
    p95_threshold = np.nan
    aggregate_mask_p95 = np.array([])
    
    # ========================================================================
    # 1. LOAD DATA
    # ========================================================================
    print(f"\n1. Loading {cell_line} data...")
    try:
        df_tracks, feature_cols, _ = robust_load_all_tracks(base_folder, cell_line=cell_line)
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

    # Fit scaler on C0 only for single-cellline analysis as well
    scaler = StandardScaler()
    try:
        scaler.fit(X_c0)
        X_c0_scaled = scaler.transform(X_c0)
        X_c1_scaled = scaler.transform(X_c1)
    except Exception:
        X_all = np.vstack([X_c0, X_c1])
        X_all_scaled = StandardScaler().fit_transform(X_all)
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
    # 7. COMPUTE KL DIVERGENCE (DETAILED)
    # ========================================================================
    print(f"\n7. Computing KL divergence (detailed analysis)...")

    kl_result = compute_kl_divergence_detailed(X_c0_scaled, X_c1_scaled, c0_mean, cov_matrix)

    if kl_result is None:
        print(f"   ✗ Failed to compute KL divergence")
        return None

    kl_scores = kl_result['kl_scores']
    df_c1_clean['kl_divergence'] = kl_scores

    # Print KL divergence statistics
    kl_stats = {
        'mean': np.mean(kl_scores),
        'median': np.median(kl_scores),
        'std': np.std(kl_scores),
        'min': np.min(kl_scores),
        'max': np.max(kl_scores),
        'p5': safe_percentile(kl_scores, 5),
        'p25': safe_percentile(kl_scores, 25),
        'p50': safe_percentile(kl_scores, 50),
        'p75': safe_percentile(kl_scores, 75),
        'p90': safe_percentile(kl_scores, 90),
        # store the requested percentile (function arg 'percentile') under its name
        f'p{percentile}': safe_percentile(kl_scores, percentile),
        # canonical p99 value (use 99.5th percentile as agreed)
        'p99': safe_percentile(kl_scores, 99.5),
    }

    print(f"\n   KL Divergence Statistics:")
    for key, value in kl_stats.items():
        print(f"     {key:8s}: {value:12.4f}")
    
    # ========================================================================
    # 8. IDENTIFY AGGREGATES (p99 and KL>0)
    # ========================================================================
    print(f"\n8. Identifying aggregates (p99 and KL>0)...")

    # Use p99 as the main threshold
    threshold_p99 = kl_stats['p99']
    aggregate_mask_p99 = kl_scores >= threshold_p99
    n_agg_p99 = np.sum(aggregate_mask_p99)
    pct_agg_p99 = n_agg_p99 / len(kl_scores) * 100

    # Also try KL > 0 as an alternative
    aggregate_mask_nonzero = kl_scores > 0
    n_agg_nonzero = np.sum(aggregate_mask_nonzero)
    pct_agg_nonzero = n_agg_nonzero / len(kl_scores) * 100

    # Add both masks to dataframe
    df_c1_clean['is_aggregate_p99'] = aggregate_mask_p99
    df_c1_clean['is_aggregate_nonzero'] = aggregate_mask_nonzero

    print(f"   p99 Threshold: {threshold_p99:.4f}")
    print(f"   Aggregates (p99): {n_agg_p99:,} ({pct_agg_p99:.2f}%)")
    print(f"   Aggregates (KL>0): {n_agg_nonzero:,} ({pct_agg_nonzero:.2f}%)")

    # For downstream compatibility, set 'is_aggregate' to the main definition (p99)
    df_c1_clean['is_aggregate'] = df_c1_clean['is_aggregate_p99']
    
    # ========================================================================
    # 9. COMPUTE UMAP
    # ========================================================================
    print(f"\n9. Computing UMAP for visualizations...")
    
    try:
        reducer = UMAP(n_neighbors=15, min_dist=0.1, n_components=2, random_state=42, n_jobs=-1)
        X_combined = np.vstack([X_c0_scaled, X_c1_scaled])
        X_umap = reducer.fit_transform(X_combined)
        
        X_umap_c0 = X_umap[:len(X_c0_scaled)]
        X_umap_c1 = X_umap[len(X_c0_scaled):]
        
        df_c0_clean['umap_1'] = X_umap_c0[:, 0]
        df_c0_clean['umap_2'] = X_umap_c0[:, 1]
        df_c1_clean['umap_1'] = X_umap_c1[:, 0]
        df_c1_clean['umap_2'] = X_umap_c1[:, 1]
        
        print(f"   ✓ UMAP computed")

        # --- New plots: UMAP colored by channel and UMAP colored by concentration ---
        try:
            # 1) Channels colored (alpha for blending)
            fig, ax = plt.subplots(figsize=(10, 8))
            ax.scatter(df_c0_clean['umap_1'], df_c0_clean['umap_2'],
                       c='tab:blue', s=18, alpha=0.25, label=f'C0 ({len(df_c0_clean):,})')
            ax.scatter(df_c1_clean['umap_1'], df_c1_clean['umap_2'],
                       c='tab:orange', s=18, alpha=0.35, label=f'C1 ({len(df_c1_clean):,})')
            ax.set_xlabel('UMAP 1', fontsize=FONT_SIZES['label'], fontweight='bold')
            ax.set_ylabel('UMAP 2', fontsize=FONT_SIZES['label'], fontweight='bold')
            ax.set_title(f'{cell_line} - UMAP by Channel', fontsize=FONT_SIZES['tick'], fontweight='bold')
            ax.legend(fontsize=FONT_SIZES['tick'])
            ax.grid(True, alpha=0.2)
            fig_file = cell_line_output / 'umap_channels.png'
            safe_savefig(fig, fig_file, dpi=300)
            print(f"   ✓ {fig_file.name}")
        except Exception as e:
            print(f"   Warning: failed to create UMAP by channel: {e}")

        try:
            # 2) UMAP colored by concentration (shared colormap/norm across channels)
            # Gather concentration values from both channels
            conc_c0 = df_c0_clean['concentration'].dropna().values if 'concentration' in df_c0_clean.columns else np.array([])
            conc_c1 = df_c1_clean['concentration'].dropna().values if 'concentration' in df_c1_clean.columns else np.array([])
            conc_all = np.concatenate([conc_c0, conc_c1]) if conc_c0.size + conc_c1.size > 0 else np.array([])

            if conc_all.size == 0:
                # nothing to color by
                print(f"   Info: no concentration values available to color UMAP")
            else:
                # For color scaling, treat zeros carefully for log scale
                pos_concs = conc_all[conc_all > 0]
                from matplotlib import colors as mcolors
                cmap = plt.cm.viridis
                if pos_concs.size > 0:
                    # use LogNorm for concentrations (replace zeros with a small value for plotting)
                    min_pos = max(pos_concs.min(), 1e-6)
                    # construct norm that maps values >= min_pos on log scale, and maps zeros to min_pos/10 visually
                    def _safe_conc_array(arr):
                        arr_plot = arr.copy()
                        arr_plot = np.where(np.isnan(arr_plot), np.nan, arr_plot)
                        # replace zeros with a small positive for color mapping
                        arr_plot = np.where(arr_plot == 0, min_pos * 0.1, arr_plot)
                        return arr_plot
                    norm = mcolors.LogNorm(vmin=min_pos * 0.1, vmax=conc_all.max())
                else:
                    # all concentrations are zero or non-positive -> use linear normalization
                    norm = mcolors.Normalize(vmin=conc_all.min(), vmax=conc_all.max())
                
                fig, ax = plt.subplots(figsize=(10, 8))
                # Plot C0 with color mapping
                if not df_c0_clean.empty:
                    c0_vals = _safe_conc_array(df_c0_clean['concentration'].values)
                    sc0 = ax.scatter(df_c0_clean['umap_1'], df_c0_clean['umap_2'],
                                     c=c0_vals, cmap=cmap, norm=norm,
                                     s=18, alpha=0.6, marker='o', edgecolors='none', label='C0')
                # Plot C1 with same color mapping
                if not df_c1_clean.empty:
                    c1_vals = _safe_conc_array(df_c1_clean['concentration'].values)
                    sc1 = ax.scatter(df_c1_clean['umap_1'], df_c1_clean['umap_2'],
                                     c=c1_vals, cmap=cmap, norm=norm,
                                     s=28, alpha=0.7, marker='^', edgecolors='black', linewidths=0.3, label='C1')

                ax.set_xlabel('UMAP 1', fontsize=FONT_SIZES['label'], fontweight='bold')
                ax.set_ylabel('UMAP 2', fontsize=FONT_SIZES['label'], fontweight='bold')
                ax.set_title(f'{cell_line} - UMAP colored by Concentration (C0 & C1)', fontsize=FONT_SIZES['tick'], fontweight='bold')
                ax.legend(fontsize=FONT_SIZES['tick'])
                # colorbar
                cbar = plt.colorbar(sc1 if 'sc1' in locals() else sc0, ax=ax)
                cbar.set_label('Concentration (nM)')
                fig_file = cell_line_output / 'umap_concentration.png'
                safe_savefig(fig, fig_file, dpi=300)
                print(f"   ✓ {fig_file.name}")
        except Exception as e:
            print(f"   Warning: failed to create UMAP colored by concentration: {e}")
        # --- end new plots ---
    except Exception as e:
        print(f"   Warning: UMAP failed: {e}")
        X_umap_c1 = None
    
    # ========================================================================
    # 8. MULTI-THRESHOLD ANALYSIS (guarded when no C1 data)
    # ========================================================================
    print(f"\n8. Multi-threshold analysis (p{percentile_thresholds[0]}-p{percentile_thresholds[-1]})...")

    multi_threshold_results = []

    if len(mahal_distances) == 0:
        print("   Info: no Mahalanobis distances available (no valid C1 tracks) - producing empty multi-threshold summary")
        # produce rows with NaN thresholds and zero aggregates
        for pct in percentile_thresholds:
            row = {'percentile': int(pct), 'threshold_value': np.nan, 'total_aggregates': 0, 'pct_aggregates': 0.0}
            for cell_line in cell_lines:
                row[f'{cell_line}_agg'] = 0
                row[f'{cell_line}_pct'] = 0.0
            multi_threshold_results.append(row)
        df_multi_threshold = pd.DataFrame(multi_threshold_results)
    else:
        for perc in percentile_thresholds:
            try:
                threshold = safe_percentile(mahal_distances, perc)
            except Exception:
                threshold = float('nan')
            aggregate_mask = mahal_distances >= threshold if not np.isnan(threshold) else np.array([False]*len(mahal_distances))
            n_agg = int(np.sum(aggregate_mask))

            row = {
                'percentile': int(perc),
                'threshold_value': threshold,
                'total_aggregates': n_agg,
                'pct_aggregates': float(n_agg / len(mahal_distances) * 100) if len(mahal_distances)>0 else 0.0,
            }
            # Count aggregates per cell line (using df_c1_clean if present)
            for cell_line in cell_lines:
                df_c1_cell = df_c1_clean[df_c1_clean['cell_line'] == cell_line]
                if len(df_c1_cell) > 0 and len(mahal_distances)>0:
                    try:
                        # use mahal_distance column on df_c1_clean to compute per-cl counts
                        n_agg_cell = int(np.sum(df_c1_cell['mahal_distance'].values >= threshold))
                        pct = float(n_agg_cell / len(df_c1_cell) * 100)
                    except Exception:
                        n_agg_cell = 0
                        pct = 0.0
                else:
                    n_agg_cell = 0
                    pct = 0.0
                row[f'{cell_line}_agg'] = n_agg_cell
                row[f'{cell_line}_pct'] = pct

            multi_threshold_results.append(row)
        df_multi_threshold = pd.DataFrame(multi_threshold_results)

    print(f"\n   Multi-Threshold Results:")
    print(df_multi_threshold.to_string(index=False))

    # Save multi-threshold analysis
    try:
        multi_threshold_file = unified_dir / 'multi_threshold_analysis.csv'
        df_multi_threshold.to_csv(multi_threshold_file, index=False)
        print(f"\n   ✓ Saved to {multi_threshold_file.name}")
    except Exception as e:
        print(f"   Warning: failed to save multi-threshold CSV: {e}")

    # Also compute multi-threshold analysis based on KL divergence if available
    df_multi_threshold_kl = None
    if 'kl_divergence' in df_c1_clean.columns and df_c1_clean['kl_divergence'].notna().sum() > 0:
        multi_threshold_results_kl = []
        kl_vals = df_c1_clean['kl_divergence'].values
        for perc in percentile_thresholds:
            try:
                threshold = safe_percentile(kl_vals, perc)
            except Exception:
                threshold = float('nan')
            sel = kl_vals >= threshold if not np.isnan(threshold) else np.zeros_like(kl_vals, dtype=bool)
            n_agg = int(np.nansum(sel))
            row = {
                'percentile': int(perc),
                'threshold_value': threshold,
                'total_aggregates': n_agg,
                'pct_aggregates': float(n_agg / np.sum(~np.isnan(kl_vals)) * 100) if np.sum(~np.isnan(kl_vals))>0 else np.nan,
            }
            for cell_line in cell_lines:
                df_c1_cell = df_c1_clean[df_c1_clean['cell_line'] == cell_line]
                if len(df_c1_cell) > 0:
                    vals_cl = df_c1_cell['kl_divergence'].values
                    try:
                        n_agg_cell = int(np.nansum(vals_cl >= threshold))
                        pct = float(n_agg_cell / np.sum(~np.isnan(vals_cl)) * 100) if np.sum(~np.isnan(vals_cl))>0 else np.nan
                    except Exception:
                        n_agg_cell = 0
                        pct = 0.0
                    row[f'{cell_line}_agg'] = n_agg_cell
                    row[f'{cell_line}_pct'] = pct
                else:
                    row[f'{cell_line}_agg'] = 0
                    row[f'{cell_line}_pct'] = 0
            multi_threshold_results_kl.append(row)
        df_multi_threshold_kl = pd.DataFrame(multi_threshold_results_kl)
        try:
            multi_threshold_file_kl = unified_dir / 'multi_threshold_analysis_kl.csv'
            df_multi_threshold_kl.to_csv(multi_threshold_file_kl, index=False)
            print(f"\n   ✓ Saved KL multi-threshold to {multi_threshold_file_kl.name}")
        except Exception as e:
            print(f"   Warning: failed to save KL multi-threshold CSV: {e}")
    
    # ========================================================================
    # 9. ANALYZE DATA INTEGRITY - CHECK C1 AT CONCENTRATION 0
    # ========================================================================
    print(f"\n9. Data integrity check - C1 tracks at concentration=0...")
    
    df_c1_conc0 = df_c1_clean[df_c1_clean['concentration'] == 0.0]
    print(f"\n   C1 tracks at concentration=0: {len(df_c1_conc0):,}")
    
    if len(df_c1_conc0) > 0:
        print(f"   ⚠ WARNING: C1 channel should have NO signal at control condition!")
        print(f"     This may indicate data loading error or C0/C1 signal mixing")
        
        # Show breakdown by cell line
        for cell_line in cell_lines:
            n = len(df_c1_conc0[df_c1_conc0['cell_line'] == cell_line])
            if n > 0:
                print(f"     {cell_line}: {n} tracks at conc=0")
    else:
        print(f"   ✓ Data integrity confirmed: No C1 tracks at control condition")
    
    # ========================================================================
    # 10. VISUALIZATIONS
    # ========================================================================
    print(f"\n10. Creating visualizations...")
    
    # UMAP colored by continuous Mahalanobis distance (log-scaled colorbar)
    if X_umap_c1 is not None:
        try:
            vals = df_c1_clean['mahal_distance'].values
            vals_clean = vals[~np.isnan(vals)]
            vmin = max(vals_clean[vals_clean > 0].min(), 1e-9) if np.any(vals_clean > 0) else 1e-9
            vmax = np.nanmax(vals_clean) if len(vals_clean)>0 else 1.0
            norm = LogNorm(vmin=vmin, vmax=vmax)

            fig, ax = plt.subplots(figsize=(14, 10))
            # Plot C0 baseline
            ax.scatter(df_c0_clean['umap_1'], df_c0_clean['umap_2'], c='lightgrey', s=5, alpha=0.2, label=f'C0 baseline ({len(df_c0_clean):,})')
            # Plot C1 colored by Mahalanobis (log color scale)
            scatter = ax.scatter(df_c1_clean['umap_1'], df_c1_clean['umap_2'],
                                c=df_c1_clean['mahal_distance'] + 1e-12, s=20, alpha=0.8,
                                cmap='YlOrRd', norm=norm, edgecolors='none')
            cbar = plt.colorbar(scatter, ax=ax, label='Mahalanobis Distance (log)')
            ax.set_xlabel('UMAP 1', fontsize=FONT_SIZES['label'], fontweight='bold')
            ax.set_ylabel('UMAP 2', fontsize=FONT_SIZES['label'], fontweight='bold')
            ax.set_title('Unified Analysis: C1 Colored by Mahalanobis Distance (log)', fontsize=FONT_SIZES['tick'], fontweight='bold')
            ax.grid(True, alpha=0.3)
            fig_file = unified_dir / 'umap_mahal_continuous_log.png'
            safe_savefig(fig, fig_file, dpi=300)
            print(f"   ✓ {fig_file.name}")
        except Exception as e:
            print(f"   Warning: mahal continuous UMAP failed: {e}")

    # UMAP colored by continuous KL divergence (log-scaled colorbar if available)
    if X_umap_c1 is not None and 'kl_divergence' in df_c1_clean.columns:
        try:
            kl_vals = df_c1_clean['kl_divergence'].values
            kl_clean = kl_vals[~np.isnan(kl_vals)]
            vmin_kl = max(kl_clean[kl_clean > 0].min(), 1e-9) if np.any(kl_clean > 0) else 1e-9
            vmax_kl = np.nanmax(kl_clean) if len(kl_clean)>0 else 1.0
            norm_kl = LogNorm(vmin=vmin_kl, vmax=vmax_kl)

            fig, ax = plt.subplots(figsize=(14, 10))
            ax.scatter(df_c0_clean['umap_1'], df_c0_clean['umap_2'], c='lightgrey', s=5, alpha=0.2, label=f'C0 baseline ({len(df_c0_clean):,})')
            sc = ax.scatter(df_c1_clean['umap_1'], df_c1_clean['umap_2'],
                            c=df_c1_clean['kl_divergence'] + 1e-12, s=20, alpha=0.8, cmap='viridis', norm=norm_kl, edgecolors='none')
            cbar = plt.colorbar(sc, ax=ax, label='KL Divergence (log)')
            ax.set_xlabel('UMAP 1', fontsize=FONT_SIZES['label'], fontweight='bold')
            ax.set_ylabel('UMAP 2', fontsize=FONT_SIZES['label'], fontweight='bold')
            ax.set_title('Unified Analysis: C1 Colored by KL Divergence (log)', fontsize=FONT_SIZES['tick'], fontweight='bold')
            ax.grid(True, alpha=0.3)
            fig_file = unified_dir / 'umap_kl_continuous_log.png'
            safe_savefig(fig, fig_file, dpi=300)
            print(f"   ✓ {fig_file.name}")
        except Exception as e:
            print(f"   Warning: KL continuous UMAP failed: {e}")
    
    # Mahalanobis distance distribution
    if len(mahal_distances) == 0:
        print("   Info: no Mahalanobis distances available - skipping Mahalanobis histogram")
    else:
        fig, ax = plt.subplots(figsize=(12, 6))
        ax.hist(mahal_distances, bins=200, color='steelblue', alpha=0.7, edgecolor='black')

        # Add percentile lines (guarded)
        colors_pctl = plt.cm.RdYlGn_r(np.linspace(0.2, 0.8, len(percentile_thresholds)))
        for pctl, color in zip(percentile_thresholds, colors_pctl):
            try:
                thresh = safe_percentile(mahal_distances, pctl)
            except Exception:
                thresh = float('nan')
            if not np.isnan(thresh):
                ax.axvline(thresh, linestyle='--', linewidth=1.5, color=color,
                          label=f'p{pctl}: {thresh:.3f}', alpha=0.8)

        ax.set_xlabel('Mahalanobis Distance', fontsize=FONT_SIZES['label'], fontweight='bold')
        ax.set_ylabel('Frequency', fontsize=FONT_SIZES['label'], fontweight='bold')
        ax.set_title('Unified Analysis: Mahalanobis Distance Distribution (All C1)', fontsize=FONT_SIZES['label'], fontweight='bold')
        ax.set_yscale('log')
        ax.legend(fontsize=FONT_SIZES['annotation'], loc='upper right')
        ax.grid(axis='y', alpha=0.3)

        fig_file = unified_dir / 'mahal_distribution_multi_threshold.png'
        try:
            safe_savefig(fig, fig_file, dpi=300)
            print(f"   ✓ {fig_file.name}")
        except Exception as e:
            print(f"   Warning: failed to save Mahalanobis distribution figure: {e}")

    # KL divergence histogram (if present)
    if 'kl_divergence' in df_c1_clean.columns:
        try:
            kl_vals = df_c1_clean['kl_divergence'].values
            fig, ax = plt.subplots(figsize=(12, 6))
            ax.hist(kl_vals[~np.isnan(kl_vals)], bins=200, color='olive', alpha=0.7, edgecolor='black')
            for pctl in percentile_thresholds:
                try:
                    thr = safe_percentile(kl_vals, pctl)
                    ax.axvline(thr, linestyle='--', linewidth=1.5, color='grey', label=f'p{pctl}: {thr:.3f}', alpha=0.7)
                except Exception:
                    pass
            ax.set_xlabel('KL Divergence', fontsize=FONT_SIZES['label'], fontweight='bold')
            ax.set_ylabel('Frequency', fontsize=FONT_SIZES['label'], fontweight='bold')
            ax.set_title('Unified Analysis: KL Divergence Distribution (All C1)', fontsize=FONT_SIZES['label'], fontweight='bold')
            ax.set_yscale('log')
            ax.legend(fontsize=FONT_SIZES['annotation'], loc='upper right')
            ax.grid(axis='y', alpha=0.3)
            fig_file = unified_dir / 'kl_distribution_multi_threshold.png'
            safe_savefig(fig, fig_file, dpi=300)
            print(f"   ✓ {fig_file.name}")
        except Exception as e:
            print(f"   Warning: KL histogram failed: {e}")
    
    # ========================================================================
    # p99 AGGREGATE UMAPS + METRIC-DRIVER FEATURE IMPORTANCE (global, not per-cellline)
    # ========================================================================
    try:
        # Mahalanobis p99 aggregates
        p99_mahal = safe_percentile(mahal_distances, 99.5)
        df_c1_clean['is_aggregate_mahal_p99'] = df_c1_clean['mahal_distance'] >= p99_mahal

        if X_umap_c1 is not None:
            fig, ax = plt.subplots(figsize=(14, 10))
            ax.scatter(df_c0_clean['umap_1'], df_c0_clean['umap_2'], c='lightgrey', s=5, alpha=0.2, label='C0 baseline')
            mask = df_c1_clean['is_aggregate_mahal_p99']
            ax.scatter(df_c1_clean.loc[~mask, 'umap_1'], df_c1_clean.loc[~mask, 'umap_2'], c='blue', s=10, alpha=0.35, label='non-agg')
            ax.scatter(df_c1_clean.loc[mask, 'umap_1'], df_c1_clean.loc[mask, 'umap_2'], c='red', s=20, alpha=0.9, label='agg (p99)')
            ax.set_xlabel('UMAP 1')
            ax.set_ylabel('UMAP 2')
            ax.set_title('Unified UMAP: Mahalanobis p99 aggregates (red)')
            ax.legend()
            fig_file = unified_dir / 'umap_mahal_p99_aggregates.png'
            safe_savefig(fig, fig_file, dpi=300)
            print(f"   ✓ {fig_file.name}")

        # Feature importance for Mahalanobis p99 aggregates (global)
        drivers_dir = unified_dir / 'metric_drivers'
        drivers_dir.mkdir(exist_ok=True)
        try:
            df_imp_mahal = analyze_feature_importance(X_c0_scaled, df_c1_clean, feature_cols, df_c1_clean['mahal_distance'].values, 'is_aggregate_mahal_p99', percentile=99.5)
            df_imp_mahal.to_csv(drivers_dir / 'feature_importance_mahal_p995.csv', index=False)
            # Save a simple barplot of top features by mean_diff
            if len(df_imp_mahal) > 0:
                top = df_imp_mahal.sort_values('mann_whitney_pvalue').head(20)
                fig, ax = plt.subplots(figsize=(8, max(4, len(top)/2)))
                ax.barh(top['feature_col'], top['mean_diff'], color='teal')
                ax.set_xlabel('Mean difference (agg - non-agg) [z-scored]')
                ax.set_title('Top features driving Mahalanobis p99 aggregates')
                fig_file = drivers_dir / 'top_features_mahal_p99.png'
                safe_savefig(fig, fig_file, dpi=200)
                print(f"   ✓ {fig_file.name}")
        except Exception as e:
            print(f"   Warning: Mahalanobis feature importance failed: {e}")

        # KL p99 aggregates and drivers
        if 'kl_divergence' in df_c1_clean.columns:
            try:
                kl_vals_all = df_c1_clean['kl_divergence'].values
                p99_kl = safe_percentile(kl_vals_all, 99.5)
                df_c1_clean['is_aggregate_kl_p99'] = df_c1_clean['kl_divergence'] >= p99_kl

                if X_umap_c1 is not None:
                    fig, ax = plt.subplots(figsize=(14, 10))
                    ax.scatter(df_c0_clean['umap_1'], df_c0_clean['umap_2'], c='lightgrey', s=5, alpha=0.2, label='C0 baseline')
                    maskk = df_c1_clean['is_aggregate_kl_p99']
                    ax.scatter(df_c1_clean.loc[~maskk, 'umap_1'], df_c1_clean.loc[~maskk, 'umap_2'], c='blue', s=10, alpha=0.35, label='non-agg')
                    ax.scatter(df_c1_clean.loc[maskk, 'umap_1'], df_c1_clean.loc[maskk, 'umap_2'], c='red', s=20, alpha=0.9, label='agg (p99)')
                    ax.set_xlabel('UMAP 1')
                    ax.set_ylabel('UMAP 2')
                    ax.set_title('Unified UMAP: KL p99 aggregates (red)')
                    ax.legend()
                    fig_file = unified_dir / 'umap_kl_p99_aggregates.png'
                    safe_savefig(fig, fig_file, dpi=300)
                    print(f"   ✓ {fig_file.name}")

                df_imp_kl = analyze_feature_importance(X_c0_scaled, df_c1_clean, feature_cols, df_c1_clean['kl_divergence'].values, 'is_aggregate_kl_p99', percentile=99.5)
                df_imp_kl.to_csv(drivers_dir / 'feature_importance_kl_p995.csv', index=False)
                if len(df_imp_kl) > 0:
                    topk = df_imp_kl.sort_values('mann_whitney_pvalue').head(20)
                    fig, ax = plt.subplots(figsize=(8, max(4, len(topk)/2)))
                    ax.barh(topk['feature_col'], topk['mean_diff'], color='darkorange')
                    ax.set_xlabel('Mean difference (agg - non-agg) [z-scored]')
                    ax.set_title('Top features driving KL p99 aggregates')
                    fig_file = drivers_dir / 'top_features_kl_p99.png'
                    safe_savefig(fig, fig_file, dpi=200)
                    print(f"   ✓ {fig_file.name}")
                # Combined p99 mask: both Mahalanobis p99 AND KL p99
                try:
                    if 'is_aggregate_mahal_p99' in df_c1_clean.columns and 'is_aggregate_kl_p99' in df_c1_clean.columns and X_umap_c1 is not None:
                        df_c1_clean['is_aggregate_both_p99'] = df_c1_clean['is_aggregate_mahal_p99'] & df_c1_clean['is_aggregate_kl_p99']
                        mask_both = df_c1_clean['is_aggregate_both_p99']
                        fig, ax = plt.subplots(figsize=(14, 10))
                        ax.scatter(df_c0_clean['umap_1'], df_c0_clean['umap_2'], c='lightgrey', s=5, alpha=0.2, label='C0 baseline')
                        ax.scatter(df_c1_clean.loc[~mask_both, 'umap_1'], df_c1_clean.loc[~mask_both, 'umap_2'], c='blue', s=10, alpha=0.35, label='non-agg')
                        ax.scatter(df_c1_clean.loc[mask_both, 'umap_1'], df_c1_clean.loc[mask_both, 'umap_2'], c='red', s=30, alpha=0.95, label='agg (both p99)')
                        ax.set_xlabel('UMAP 1')
                        ax.set_ylabel('UMAP 2')
                        ax.set_title('Unified UMAP: Both Mahalanobis p99 AND KL p99 aggregates (red)')
                        ax.legend()
                        fig_file = unified_dir / 'umap_both_p99_aggregates.png'
                        safe_savefig(fig, fig_file, dpi=300)
                        print(f"   ✓ {fig_file.name}")
                except Exception as e:
                    print(f"   Warning: combined p99 UMAP failed: {e}")
            except Exception as e:
                print(f"   Warning: KL p99 analysis failed: {e}")
        else:
            print("   Note: KL scores not available - skipping KL p99 analysis")
    except Exception as e:
        print(f"   Warning: p99 aggregate UMAPs or driver analysis failed: {e}")
    
    # Multi-threshold comparison by cell line
    fig, ax = plt.subplots(figsize=(12, 6))
    
    x_pos = np.arange(len(percentile_thresholds))
    width = 0.2
    
    for i, cell_line in enumerate(cell_lines):
        if f'{cell_line}_pct' in df_multi_threshold.columns:
            values = df_multi_threshold[f'{cell_line}_pct'].values
            ax.bar(x_pos + i*width, values, width, label=cell_line, alpha=0.8)
    
    ax.set_xlabel('Percentile Threshold', fontsize=FONT_SIZES['label'], fontweight='bold')
    ax.set_ylabel('% Aggregates', fontsize=FONT_SIZES['label'], fontweight='bold')
    ax.set_title('Unified Analysis: Aggregate Prevalence by Cell Line (Multi-Threshold)', fontsize=FONT_SIZES['label'], fontweight='bold')
    ax.set_xticks(x_pos + width)
    ax.set_xticklabels([f'p{p}' for p in percentile_thresholds])
    ax.legend(fontsize=FONT_SIZES['tick'])
    ax.grid(axis='y', alpha=0.3)
    
    fig_file = unified_dir / 'multi_threshold_by_cellline.png'
    safe_savefig(fig, fig_file, dpi=300)
    print(f"   ✓ {fig_file.name}")

    # ========================================================================
    # EXTRA COMPARISON PLOTS ACROSS CELL LINES
    # ========================================================================
    print(f"\n10b. Creating cross-cell-line comparison plots...")
    cell_lines_unique = sorted(df_c1_clean['cell_line'].unique())

    # 1) UMAP panels per cell line (C1 only)
    try:
        n = len(cell_lines_unique)
        ncols = 2
        nrows = int(np.ceil(n / ncols))
        fig, axes = plt.subplots(nrows=nrows, ncols=ncols, figsize=(6*ncols, 5*nrows))
        axes = axes.flatten()
        for ax_idx, cl in enumerate(cell_lines_unique):
            ax = axes[ax_idx]
            df_cl = df_c1_clean[df_c1_clean['cell_line'] == cl]
            if len(df_cl) == 0:
                ax.text(0.5, 0.5, 'No data', ha='center', va='center')
                continue
            sc = ax.scatter(df_cl['umap_1'], df_cl['umap_2'], c=df_cl['mahal_distance'], s=10, cmap='YlOrRd', alpha=0.7)
            ax.set_title(f'{cl} (C1)')
            ax.set_xlabel('UMAP 1')
            ax.set_ylabel('UMAP 2')
            plt.colorbar(sc, ax=ax, fraction=0.05)
        # hide extra axes
        for j in range(n, len(axes)):
            fig.delaxes(axes[j])
        plt.tight_layout()
        fig_file = unified_dir / 'umap_c1_by_cellline.png'
        safe_savefig(fig, fig_file, dpi=300)
        print(f"   ✓ {fig_file.name}")
    except Exception as e:
        print(f"   Warning: failed to create UMAP panels per cell line: {e}")

    # 2) Overlaid Mahalanobis distributions per cell line
    try:
        fig, ax = plt.subplots(figsize=(12, 6))
        bins = 200
        for cl in cell_lines_unique:
            vals = df_c1_clean.loc[df_c1_clean['cell_line'] == cl, 'mahal_distance'].values
            if len(vals) > 0:
                ax.hist(vals, bins=bins, alpha=0.5, label=f'{cl} (n={len(vals):,})')
        ax.set_yscale('log')
        ax.set_xlabel('Mahalanobis Distance')
        ax.set_ylabel('Frequency (log)')
        ax.set_title('Mahalanobis Distance Distribution by Cell Line (C1)')
        ax.legend(fontsize=FONT_SIZES['annotation'])
        ax.grid(True, alpha=0.3)
        fig_file = unified_dir / 'mahal_distribution_by_cellline.png'
        safe_savefig(fig, fig_file, dpi=300)
        print(f"   ✓ {fig_file.name}")
    except Exception as e:
        print(f"   Warning: failed to create Mahalanobis overlay: {e}")

    # 2b) Overlaid KL distributions per cell line (if KL exists)
    try:
        if 'kl_divergence' in df_c1_clean.columns:
            fig, ax = plt.subplots(figsize=(12, 6))
            bins = 200
            for cl in cell_lines_unique:
                vals = df_c1_clean.loc[df_c1_clean['cell_line'] == cl, 'kl_divergence'].values
                if len(vals) > 0:
                    ax.hist(vals[~np.isnan(vals)], bins=bins, alpha=0.5, label=f'{cl} (n={np.sum(~np.isnan(vals)):,})')
            ax.set_yscale('log')
            ax.set_xlabel('KL Divergence')
            ax.set_ylabel('Frequency (log)')
            ax.set_title('KL Divergence Distribution by Cell Line (C1)')
            ax.legend(fontsize=FONT_SIZES['annotation'])
            ax.grid(True, alpha=0.3)
            fig_file = unified_dir / 'kl_distribution_by_cellline.png'
            safe_savefig(fig, fig_file, dpi=300)
            print(f"   ✓ {fig_file.name}")
    except Exception as e:
        print(f"   Warning: failed to create KL overlay: {e}")

    # 3) Concentration dependence per cell line (p99 threshold from unified baseline)
    # Ensure p99 threshold is computed from KL divergence (canonical). Fall back to Mahalanobis p99 if KL missing.
    try:
        if 'kl_divergence' in df_c1_clean.columns and df_c1_clean['kl_divergence'].notna().sum() > 0:
            try:
                p99_threshold = safe_percentile(df_c1_clean['kl_divergence'].values[~np.isnan(df_c1_clean['kl_divergence'].values)], 99.5)
            except Exception:
                p99_threshold = float(np.nan)
            df_c1_clean['is_aggregate_p99_unified'] = df_c1_clean['kl_divergence'] >= p99_threshold
        else:
            # fallback to Mahalanobis p99 when KL is unavailable
            p99_threshold = safe_percentile(mahal_distances, 99.5)
            df_c1_clean['is_aggregate_p99_unified'] = df_c1_clean['mahal_distance'] >= p99_threshold

        # canonical aggregate mask used by downstream analyses
        aggregate_mask_p99 = df_c1_clean['is_aggregate_p99_unified'].values
        # set the universal 'is_aggregate' column to this KL-p99 definition (or mahal fallback)
        df_c1_clean['is_aggregate'] = df_c1_clean['is_aggregate_p99_unified']

        conc_dir = unified_dir / 'concentration_by_cellline'
        conc_dir.mkdir(exist_ok=True)
        p99 = p99_threshold
        fig, ax = plt.subplots(figsize=(10, 6))
        for cl in cell_lines_unique:
            df_cl = df_c1_clean[df_c1_clean['cell_line'] == cl]
            if df_cl.empty:
                continue
            concs = sorted(df_cl['concentration'].dropna().unique())
            xs = []
            ys = []
            for conc in concs:
                dfc = df_cl[df_cl['concentration'] == conc]
                if len(dfc) == 0:
                    continue
                # Use the unified p99 boolean mask for prevalence calculation.
                # Ensure aggregates counted only from C1
                if 'channel' in dfc.columns:
                    dfc_c1 = dfc.loc[dfc['channel'] == 'C1']
                else:
                    dfc_c1 = dfc
                pct = np.sum(dfc_c1['is_aggregate_p99_unified'].values) / len(dfc_c1) * 100 if len(dfc_c1) > 0 else 0.0
                xs.append(conc)
                ys.append(pct)
            # plot each cell line once (avoid per-point legend entries)
            if len(xs) > 0:
                ax.semilogx(xs, ys, marker='o', label=cl)
        ax.set_xlabel('Cetuximab [nM] (log)')
        ax.set_ylabel('% Aggregates (p99, log)')
        ax.set_title('Aggregate Prevalence vs Concentration by Cell Line (p99 unified baseline)')
        ax.legend()
        ax.grid(True, which='both', alpha=0.3)
        fig_file = conc_dir / 'concentration_dependence_by_cellline.png'
        safe_savefig(fig, fig_file, dpi=300)
        print(f"   ✓ {fig_file.name}")
    except Exception as e:
        print(f"   Warning: failed to create concentration dependence by cell line: {e}")

    # 4) Feature means per cell line (heatmap)
    try:
        feat_dir = unified_dir / 'feature_comparisons'
        feat_dir.mkdir(exist_ok=True)
        # Use feature_cols detected earlier; fall back to numeric columns
        feat_cols = feature_cols if feature_cols is not None else [c for c in df_all.columns if c not in ['experiment_condition','cell_line','cell_id','channel','source_file'] and pd.api.types.is_numeric_dtype(df_all[c])]
        df_means = df_all.groupby('cell_line')[feat_cols].mean()
        df_means.to_csv(feat_dir / 'feature_means_by_cellline.csv')
        # Z-score across cell lines for heatmap
        df_z = (df_means - df_means.mean()) / (df_means.std() + 1e-9)
        fig, ax = plt.subplots(figsize=(14, max(4, len(feat_cols)//4)))
        sns.heatmap(df_z.T, cmap='vlag', center=0, ax=ax)
        ax.set_xlabel('Cell line')
        ax.set_ylabel('Feature')
        ax.set_title('Feature Means (z-scored) by Cell Line')
        fig_file = feat_dir / 'feature_means_heatmap.png'
        safe_savefig(fig, fig_file, dpi=300)
        print(f"   ✓ {fig_file.name} (and CSV)")
    except Exception as e:
        print(f"   Warning: failed to create feature comparison heatmap: {e}")
    
    # ========================================================================
    # 11. CONCENTRATION DEPENDENCE PER CELL LINE (UNIFIED BASELINE)
    # ========================================================================
    print(f"\n11. Analyzing concentration dependence per cell line (using unified p99 baseline)...")

    # Note: p99_threshold and 'is_aggregate_p99_unified' are defined earlier using KL divergence when available.
    conc_dir_all = unified_dir / 'concentration_by_cellline'
    conc_dir_all.mkdir(exist_ok=True)

    per_cell_summaries = []
    cell_lines_unique = sorted(df_c1_clean['cell_line'].unique())
    for cl in cell_lines_unique:
        try:
            df_cl = df_c1_clean[df_c1_clean['cell_line'] == cl]
            out_dir = conc_dir_all / cl
            out_dir.mkdir(parents=True, exist_ok=True)

            conc_data = []
            conc_values = sorted(df_cl['concentration'].dropna().unique())
            for conc in conc_values:
                df_conc = df_cl[df_cl['concentration'] == conc]
                n_total = len(df_conc)
                # Count aggregates only from C1 (aggregates not defined for C0)
                if 'channel' in df_conc.columns:
                    df_conc_c1 = df_conc.loc[df_conc['channel'] == 'C1']
                else:
                    df_conc_c1 = df_conc
                n_agg = int(np.sum(df_conc_c1['is_aggregate_p99_unified'].values)) if len(df_conc_c1)>0 else 0
                pct = float(n_agg / len(df_conc_c1) * 100) if len(df_conc_c1)>0 else 0.0

                mahal_vals = df_conc['mahal_distance'].values if 'mahal_distance' in df_conc.columns else np.array([np.nan]*len(df_conc))
                kl_vals = df_conc['kl_divergence'].values if 'kl_divergence' in df_conc.columns else np.array([np.nan]*len(df_conc))

                conc_data.append({
                    'cell_line': cl,
                    'concentration': conc,
                    'n_total': n_total,
                    'n_aggregates_p99_unified': n_agg,
                    'pct_aggregates_p99_unified': pct,
                    'mahal_mean': np.nanmean(mahal_vals) if len(mahal_vals)>0 else np.nan,
                    'mahal_median': np.nanmedian(mahal_vals) if len(mahal_vals)>0 else np.nan,
                    'mahal_std': np.nanstd(mahal_vals) if len(mahal_vals)>0 else np.nan,
                    'mahal_p99': safe_percentile(mahal_vals, 99.5) if len(mahal_vals)>0 else np.nan,
                    'kl_mean': np.nanmean(kl_vals) if len(kl_vals)>0 else np.nan,
                    'kl_median': np.nanmedian(kl_vals) if len(kl_vals)>0 else np.nan,
                    'kl_std': np.nanstd(kl_vals) if len(kl_vals)>0 else np.nan,
                    'kl_p99': safe_percentile(kl_vals, 99.5) if len(kl_vals)>0 else np.nan,
                })

            df_cl_conc = pd.DataFrame(conc_data)
            df_cl_conc.to_csv(out_dir / f'concentration_dependence_{cl}.csv', index=False)
            per_cell_summaries.append(df_cl_conc)

            # Plot % aggregates vs concentration (log x, linear y)
            try:
                fig, ax = plt.subplots(figsize=(8, 5))
                treated = df_cl_conc[df_cl_conc['concentration'] > 0].sort_values('concentration')
                control = df_cl_conc[df_cl_conc['concentration'] == 0]
                if not treated.empty:
                    ax.semilogx(treated['concentration'], treated['pct_aggregates_p99_unified'], marker='o', color='red')
                if not control.empty:
                    ax.scatter([0.0001], [control.iloc[0]['pct_aggregates_p99_unified']], s=100, marker='s', color='blue')
                ax.set_xlabel('Cetuximab [nM] (log scale)')
                ax.set_ylabel('% Aggregates (p99 unified)')
                ax.set_title(f'{cl}: Aggregate Prevalence vs Concentration (p99 unified)')
                ax.grid(True, which='both', alpha=0.3)
                safe_savefig(fig, out_dir / f'concentration_pct_aggregates_{cl}.png', dpi=200)
            except Exception as e:
                print(f"   Warning: failed to plot pct aggregates for {cl}: {e}")

            # Plot Mahalanobis medians/p95 vs concentration
            try:
                fig, ax = plt.subplots(figsize=(8, 5))
                if not df_cl_conc[df_cl_conc['concentration']>0].empty:
                    treated = df_cl_conc[df_cl_conc['concentration']>0].sort_values('concentration')
                    ax.semilogx(treated['concentration'], treated['mahal_median'], marker='o', label='Median Mahal', color='green')
                    ax.semilogx(treated['concentration'], treated['mahal_p99'], marker='^', label='p99 Mahal', color='purple')
                if not df_cl_conc[df_cl_conc['concentration']==0].empty:
                    c0 = df_cl_conc[df_cl_conc['concentration']==0].iloc[0]
                    ax.scatter([0.0001], [c0['mahal_median']], s=100, color='blue')
                ax.set_xlabel('Cetuximab [nM] (log)')
                ax.set_ylabel('Mahalanobis Distance (log)')
                ax.set_title(f'{cl}: Mahalanobis Distance vs Concentration')
                ax.legend()
                ax.grid(True, which='both', alpha=0.3)
                safe_savefig(fig, out_dir / f'concentration_mahal_{cl}.png', dpi=200)
            except Exception as e:
                print(f"   Warning: failed to plot mahal for {cl}: {e}")

            # Plot KL medians/p95 vs concentration (if available)
            if 'kl_divergence' in df_c1_clean.columns:
                try:
                    fig, ax = plt.subplots(figsize=(8, 5))
                    if not df_cl_conc[df_cl_conc['concentration']>0].empty:
                        treated = df_cl_conc[df_cl_conc['concentration']>0].sort_values('concentration')
                        ax.semilogx(treated['concentration'], treated['kl_median'], marker='o', label='Median KL', color='darkorange')
                        ax.semilogx(treated['concentration'], treated['kl_p99'], marker='^', label='p99 KL', color='magenta')
                    if not df_cl_conc[df_cl_conc['concentration']==0].empty:
                        c0 = df_cl_conc[df_cl_conc['concentration']==0].iloc[0]
                        ax.scatter([0.0001], [c0['kl_median']], s=100, color='blue')
                    ax.set_xlabel('Cetuximab [nM] (log)')
                    ax.set_ylabel('KL Divergence (log)')
                    ax.set_title(f'{cl}: KL Divergence vs Concentration')
                    ax.legend()
                    ax.grid(True, which='both', alpha=0.3)
                    safe_savefig(fig, out_dir / f'concentration_kl_{cl}.png', dpi=200)
                except Exception as e:
                    print(f"   Warning: failed to plot KL for {cl}: {e}")

        except Exception as e:
            print(f"   Warning: failed concentration analysis for {cl}: {e}")

    # Combined CSV across cell lines
    if len(per_cell_summaries) > 0:
        df_conc_summary = pd.concat(per_cell_summaries, ignore_index=True)
        df_conc_summary.to_csv(unified_dir / 'concentration_dependence_by_cellline.csv', index=False)
        print(f"\n   ✓ Saved per-cell-line concentration summaries to concentration_by_cellline/ and combined CSV")
    else:
        df_conc_summary = pd.DataFrame()

    # Also plot KL statistics vs concentration if available
    if 'kl_median' in df_conc_summary.columns:
        try:
            fig, ax = plt.subplots(figsize=(10, 6))
            control = df_conc_summary[df_conc_summary['concentration'] == 0]
            if not control.empty:
                # Plot control at a small positive x for log plotting
                ax.scatter([0.0001], [control.iloc[0]['kl_median']], s=200, marker='s', color='blue', edgecolors='black', linewidths=1.5, label='Control (0 nM)', zorder=5)
            treated = df_conc_summary[df_conc_summary['concentration'] > 0].sort_values('concentration')
            if not treated.empty:
                ax.loglog(treated['concentration'], treated['kl_median'], marker='o', color='darkorange', label='Median KL')
                # prefer kl_p99 (canonical) if available, fall back to kl_p95 if present
                if 'kl_p99' in treated.columns:
                    ax.loglog(treated['concentration'], treated['kl_p99'], marker='^', color='magenta', label='p99 KL')
                elif 'kl_p95' in treated.columns:
                    ax.loglog(treated['concentration'], treated['kl_p95'], marker='^', color='magenta', label='p95 KL')
            ax.set_xlabel('Cetuximab [nM] (log)', fontsize=FONT_SIZES['tick'], fontweight='bold')
            ax.set_ylabel('KL Divergence (log)', fontsize=FONT_SIZES['tick'], fontweight='bold')
            ax.set_title('Unified: KL Divergence vs Concentration', fontsize=FONT_SIZES['label'], fontweight='bold')
            ax.grid(True, which='both', alpha=0.3)
            ax.legend()
            fig_file = unified_dir / 'concentration_dependence_kl.png'
            safe_savefig(fig, fig_file, dpi=300)
            print(f"   ✓ {fig_file.name}")
        except Exception as e:
            print(f"   Warning: KL concentration dependence plot failed: {e}")
    
    # ========================================================================
    # SUMMARY
    # ========================================================================
    print(f"\n{'='*80}")
    print(f"UNIFIED ANALYSIS COMPLETE")
    print(f"{'='*80}")
    
    print(f"\nKey Results:")
    print(f"  Total C1 tracks analyzed: {len(df_c1_clean):,}")
    try:
        print(f"  Aggregates at p99 threshold ({p99_threshold:.4f}): {np.sum(aggregate_mask_p99):,} ({np.sum(aggregate_mask_p99)/len(df_c1_clean)*100:.2f}%)")
    except Exception:
        # backward compatible fallback if variables missing
        if 'p95_threshold' in locals() and 'aggregate_mask_p95' in locals():
            print(f"  Aggregates at p95 threshold ({p95_threshold:.4f}): {np.sum(aggregate_mask_p95):,} ({np.sum(aggregate_mask_p95)/len(df_c1_clean)*100:.2f}%)")
    print(f"  Mahalanobis distance range: [{mahal_stats['min']:.4f}, {mahal_stats['max']:.4f}]")
    print(f"\nOutput files saved to: {unified_dir}")
    
    return {
        'df_c0': df_c0_clean,
        'df_c1': df_c1_clean,
        'mahal_distances': mahal_distances,
        'mahal_stats': mahal_stats,
        'c0_mean': c0_mean,
        'cov_matrix': cov_matrix,
        'df_multi_threshold': df_multi_threshold,
    'df_conc_summary': df_conc_summary,
    'kl_scores': df_c1_clean['kl_divergence'].values if 'kl_divergence' in df_c1_clean.columns else None,
    'df_multi_threshold_kl': df_multi_threshold_kl if 'df_multi_threshold_kl' in locals() else None,
        'feature_cols': feature_cols,
    }


# ============================================================================
# COMBINED ANALYSIS
# ============================================================================

def create_combined_analysis(all_results, output_base_dir):
    """
    Create combined analysis across all cell lines.
    """
    
    print(f"\n\n{'='*80}")
    print(f"COMBINED ANALYSIS ACROSS ALL CELL LINES")
    print(f"{'='*80}")
    
    output_base_dir = Path(output_base_dir)
    combined_dir = output_base_dir / 'combined_analysis'
    combined_dir.mkdir(exist_ok=True)
    
    # ========================================================================
    # AGGREGATE KL STATISTICS
    # ========================================================================
    print(f"\n1. Aggregating KL statistics...")
    
    combined_stats = []
    for cell_line, results in all_results.items():
        if results is None:
            continue
        
        stats_dict = results['kl_stats'].copy()
        stats_dict['cell_line'] = cell_line
        # Use dataframe to count aggregates reliably
        n_agg = results['df_c1']['is_aggregate'].sum()
        n_total = len(results['df_c1'])
        stats_dict['n_aggregates'] = n_agg
        stats_dict['pct_aggregates'] = n_agg / n_total * 100
        stats_dict['n_total'] = n_total
        
        combined_stats.append(stats_dict)
    
    df_combined_stats = pd.DataFrame(combined_stats)
    stats_file = combined_dir / 'combined_kl_statistics.csv'
    df_combined_stats.to_csv(stats_file, index=False)
    
    print(f"\n   Combined KL Statistics:")
    print(df_combined_stats.to_string(index=False))
    
    # ========================================================================
    # FEATURE IMPORTANCE ACROSS CELL LINES
    # ========================================================================
    print(f"\n2. Combining feature importance across cell lines...")
    
    importance_combined = []
    for cell_line, results in all_results.items():
        if results is None:
            continue
        
        if len(results['df_importance']) > 0:  # Only add if we have importance data
            df_imp = results['df_importance'].copy()
            df_imp['cell_line'] = cell_line
            importance_combined.append(df_imp)
    
    if len(importance_combined) > 0:
        df_importance_all = pd.concat(importance_combined, ignore_index=True)
        
        # Aggregate across cell lines
        df_importance_summary = df_importance_all.groupby('feature_col').agg({
            'mann_whitney_pvalue': 'mean',
            'correlation_with_kl': 'mean',
            'mean_diff': 'mean',
        }).reset_index()
        
        df_importance_summary = df_importance_summary.sort_values('mann_whitney_pvalue')
        importance_file = combined_dir / 'feature_importance_combined.csv'
        df_importance_summary.to_csv(importance_file, index=False)
        
        print(f"\n   Top 15 Features (combined across cell lines):")
        print(df_importance_summary.head(15).to_string(index=False))
    else:
        print(f"\n   ✗ No feature importance data available from any cell line")
    
    # ========================================================================
    # MODEL PERFORMANCE COMPARISON
    # ========================================================================
    print(f"\n3. Comparing model performance...")
    
    model_results_combined = []
    for cell_line, results in all_results.items():
        if results is None:
            continue
        
        df_models = results['model_results'].copy()
        df_models['cell_line'] = cell_line
        model_results_combined.append(df_models)
    
    if len(model_results_combined) > 0:
        df_models_all = pd.concat(model_results_combined, ignore_index=True)
        
        print(f"\n   Model Performance Summary:")
        for model in df_models_all['model'].unique():
            df_m = df_models_all[df_models_all['model'] == model]
            valid_acc = df_m['accuracy'].dropna()
            valid_auc = df_m['auc_roc'].dropna()
            if len(valid_acc) > 0:
                print(f"\n   {model}:")
                print(f"     Mean Accuracy: {valid_acc.mean():.4f} (+/- {valid_acc.std():.4f})")
                print(f"     Mean AUC-ROC: {valid_auc.mean():.4f} (+/- {valid_auc.std():.4f})")
        
        models_file = combined_dir / 'model_performance_combined.csv'
        df_models_all.to_csv(models_file, index=False)
    else:
        print(f"\n   ✗ No model performance data available")
    
    # ========================================================================
    # COMBINED VISUALIZATIONS
    # ========================================================================
    print(f"\n4. Creating combined visualizations...")
    
    if len(df_combined_stats) > 0:
        # KL statistics by cell line
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        
        ax = axes[0, 0]
        ax.bar(df_combined_stats['cell_line'], df_combined_stats['mean'], color='steelblue', edgecolor='black')
        ax.set_ylabel('Mean KL Divergence', fontsize=FONT_SIZES['tick'], fontweight='bold')
        ax.set_title('Mean KL Divergence by Cell Line', fontsize=FONT_SIZES['label'], fontweight='bold')
        ax.grid(axis='y', alpha=0.3)
        for i, v in enumerate(df_combined_stats['mean']):
            ax.text(i, v, f'{v:.2f}', ha='center', va='bottom', fontsize=FONT_SIZES['annotation'])
        
        ax = axes[0, 1]
        ax.bar(df_combined_stats['cell_line'], df_combined_stats['pct_aggregates'], color='darkorange', edgecolor='black')
        ax.set_ylabel('% Aggregates (p95)', fontsize=FONT_SIZES['tick'], fontweight='bold')
        ax.set_title('Aggregate Prevalence by Cell Line', fontsize=FONT_SIZES['label'], fontweight='bold')
        ax.grid(axis='y', alpha=0.3)
        for i, v in enumerate(df_combined_stats['pct_aggregates']):
            ax.text(i, v, f'{v:.1f}%', ha='center', va='bottom', fontsize=FONT_SIZES['annotation'])
        
        ax = axes[1, 0]
        ax.bar(df_combined_stats['cell_line'], df_combined_stats['std'], color='darkgreen', edgecolor='black')
        ax.set_ylabel('Std Dev KL Divergence', fontsize=FONT_SIZES['tick'], fontweight='bold')
        ax.set_title('KL Divergence Variability by Cell Line', fontsize=FONT_SIZES['label'], fontweight='bold')
        ax.grid(axis='y', alpha=0.3)
        
        ax = axes[1, 1]
        if len(model_results_combined) > 0 and 'df_models_all' in locals():
            for model in df_models_all['model'].unique():
                df_m = df_models_all[df_models_all['model'] == model]
                ax.plot(df_m['cell_line'], df_m['auc_roc'], marker='o', label=model, linewidth=2, markersize=8)
            ax.set_ylabel('AUC-ROC', fontsize=FONT_SIZES['tick'], fontweight='bold')
            ax.set_title('Model Performance (AUC-ROC) by Cell Line', fontsize=FONT_SIZES['label'], fontweight='bold')
            ax.legend(fontsize=FONT_SIZES['annotation'])
            ax.grid(True, alpha=0.3)
            ax.set_ylim([0, 1])
        else:
            ax.text(0.5, 0.5, 'No model data available', ha='center', va='center', transform=ax.transAxes)
        
        plt.tight_layout()
        fig_file = combined_dir / 'combined_statistics.png'
        safe_savefig(fig, fig_file, dpi=300)
        print(f"   ✓ {fig_file.name}")
    else:
        print(f"   ✗ No data available for combined visualizations")
    
    print(f"\n✓ Combined analysis complete")
    

# ============================================================================
# MAIN
# ============================================================================

def main():
    """Main execution - runs per-cellline analysis with all components."""
    
    base_folder = r'Z:\9 - Receptor mobility perturbations\Paper\DeepSPT_Results\Cetuximab_EGF_Experiments'
    output_base_dir = r'C:\Users\20203080\OneDrive - TU Eindhoven\Documents\Uni\Thesis\Results\KL_Divergence_Focused_Analysis'
    
    print(f"\n{'='*80}")
    print(f"AGGREGATE DETECTION ANALYSIS - COMPLETE PER-CELLLINE APPROACH")
    print(f"{'='*80}")
    print(f"\nConfiguration:")
    print(f"  Data folder: {base_folder}")
    print(f"  Output folder: {output_base_dir}")
    print(f"\nApproach:")
    print(f"  ✓ Per-cell-line analysis (independent scaling)")
    print(f"  ✓ Mahalanobis distance with p95 threshold")
    print(f"  ✓ Feature importance analysis (top discriminative metrics)")
    print(f"  ✓ UMAP visualizations (multiple percentile cutoffs)")
    print(f"  ✓ Concentration dependence analysis")
    print(f"  ✓ Classification models (single metric, top 5, all features)")
    
    # ========================================================================
    # DETECT CELL LINES
    # ========================================================================
    print(f"\n\nDetecting cell lines...")
    
    base_path = Path(base_folder)
    # Only use top-level cell line folders (not experiment folders)
    cell_line_folders = [d for d in base_path.iterdir() if d.is_dir() and d.name not in ['UMAP_Analysis'] and not d.name.startswith('Cetuximab_') and not '_' in d.name]
    cell_lines = sorted([d.name for d in cell_line_folders])
    print(f"Found cell lines: {cell_lines}")
    
    print(f"Found: {', '.join(cell_lines)}")
    
    # ========================================================================
    # ANALYSIS MODE: choose combined-only or full per-cellline+combined
    # Set RUN_COMBINED_ONLY=True to run only the unified (combined) analysis and comparison plots
    # Set to False to run full per-cell-line analyses followed by combined summary
    RUN_COMBINED_ONLY = True

    # ========================================================================
    # ANALYZE EACH CELL LINE (FULL PER-CELLLINE ANALYSIS)
    # ========================================================================
    percentile = 99
    if RUN_COMBINED_ONLY:
        print("\nRunning COMBINED (unified) analysis only...")
        try:
            analyze_unified_all_celllines(base_folder, output_base_dir)
        except Exception as e:
            print(f"   ✗ Combined analysis failed: {e}")
            import traceback
            traceback.print_exc()
    else:
        all_results = {}
        print(f"\nRunning full per-cell-line analysis for {len(cell_lines)} cell lines...")
        for cell_line in cell_lines:
            print(f"\n--- Processing cell line: {cell_line} ---")
            try:
                res = analyze_single_cellline_kl(base_folder, cell_line, output_base_dir, percentile=percentile)
                if res is not None:
                    all_results[cell_line] = res
                    print(f"   ✓ Finished {cell_line} analysis")
                else:
                    print(f"   ✗ {cell_line} analysis returned no results")
            except Exception as e:
                print(f"   ✗ ERROR running analysis for {cell_line}: {e}")
                import traceback
                traceback.print_exc()

        # After per-cellline analyses, create combined/summary comparisons if we have results
        if len(all_results) > 0:
            print(f"\nCreating combined analysis from per-cell-line results...")
            try:
                create_combined_analysis(all_results, output_base_dir)
                print(f"   ✓ Combined analysis saved under: {output_base_dir}/combined_analysis/")
            except Exception as e:
                print(f"   ✗ Failed to create combined analysis: {e}")
                import traceback
                traceback.print_exc()
        else:
            print("\nNo per-cell-line results available; skipping combined analysis")
    
    # ========================================================================
    # SUMMARY
    # ========================================================================
    print(f"\n\n{'='*80}")
    print(f"ANALYSIS COMPLETE")
    print(f"{'='*80}")
   


if __name__ == '__main__':
    main()
"""
Statistical Analysis Module for Thesis Analysis Pipeline
=========================================================

This module provides standardized statistical analysis functions for:
- Distribution comparisons (Wasserstein, KS tests)
- Group comparisons (t-tests, Mann-Whitney, ANOVA)
- Correlation analysis
- Effect size calculations
- Multiple comparison corrections

Usage:
    from utils.statistics import (
        compare_distributions,
        calculate_effect_size,
        run_group_comparison,
        compute_feature_variability
    )
"""

import warnings
import importlib
import importlib.util
from typing import Dict, List, Optional, Tuple, Union
import numpy as np
import pandas as pd
from scipy import stats
from scipy.stats import (
    wasserstein_distance, ks_2samp, mannwhitneyu, ttest_ind,
    f_oneway, kruskal, spearmanr, pearsonr, kendalltau
)
from scipy.spatial.distance import cdist
HAS_STATSMODELS = importlib.util.find_spec("statsmodels.stats.multitest") is not None
if HAS_STATSMODELS:
    multipletests = importlib.import_module("statsmodels.stats.multitest").multipletests
else:
    print("⚠ statsmodels not installed - multiple testing correction unavailable")

warnings.filterwarnings('ignore')

# ============================================================================
# DISTRIBUTION COMPARISON
# ============================================================================

def compare_distributions(
    values1: np.ndarray,
    values2: np.ndarray,
    name1: str = "Group1",
    name2: str = "Group2",
    methods: List[str] = ['wasserstein', 'ks', 'mannwhitney']
) -> Dict:
    """
    Compare two distributions using multiple statistical tests.
    
    Parameters:
    -----------
    values1, values2 : np.ndarray
        Values to compare
    name1, name2 : str
        Group names for reporting
    methods : list
        Statistical methods to use:
        - 'wasserstein': Wasserstein (Earth Mover's) distance
        - 'ks': Kolmogorov-Smirnov test
        - 'mannwhitney': Mann-Whitney U test
        - 'ttest': Independent samples t-test
        
    Returns:
    --------
    dict : Dictionary with test results
    """
    # Clean data
    values1 = np.asarray(values1).flatten()
    values2 = np.asarray(values2).flatten()
    values1 = values1[~np.isnan(values1)]
    values2 = values2[~np.isnan(values2)]
    
    results = {
        'group1': name1,
        'group2': name2,
        'n1': len(values1),
        'n2': len(values2),
        'mean1': np.mean(values1) if len(values1) > 0 else np.nan,
        'mean2': np.mean(values2) if len(values2) > 0 else np.nan,
        'std1': np.std(values1) if len(values1) > 0 else np.nan,
        'std2': np.std(values2) if len(values2) > 0 else np.nan,
        'median1': np.median(values1) if len(values1) > 0 else np.nan,
        'median2': np.median(values2) if len(values2) > 0 else np.nan,
    }
    
    if len(values1) == 0 or len(values2) == 0:
        return results
    
    # Wasserstein distance
    if 'wasserstein' in methods:
        try:
            results['wasserstein_distance'] = wasserstein_distance(values1, values2)
        except Exception as e:
            results['wasserstein_distance'] = np.nan
            results['wasserstein_error'] = str(e)
    
    # KS test
    if 'ks' in methods:
        try:
            ks_stat, ks_pval = ks_2samp(values1, values2)
            results['ks_statistic'] = ks_stat
            results['ks_pvalue'] = ks_pval
        except Exception as e:
            results['ks_statistic'] = np.nan
            results['ks_pvalue'] = np.nan
    
    # Mann-Whitney U test
    if 'mannwhitney' in methods:
        try:
            u_stat, mw_pval = mannwhitneyu(values1, values2, alternative='two-sided')
            results['mannwhitney_statistic'] = u_stat
            results['mannwhitney_pvalue'] = mw_pval
        except Exception as e:
            results['mannwhitney_statistic'] = np.nan
            results['mannwhitney_pvalue'] = np.nan
    
    # T-test
    if 'ttest' in methods:
        try:
            t_stat, t_pval = ttest_ind(values1, values2)
            results['ttest_statistic'] = t_stat
            results['ttest_pvalue'] = t_pval
        except Exception as e:
            results['ttest_statistic'] = np.nan
            results['ttest_pvalue'] = np.nan
    
    # Effect size (Cohen's d)
    results['cohens_d'] = calculate_cohens_d(values1, values2)
    
    return results


def calculate_wasserstein_matrix(
    data_dict: Dict[str, np.ndarray]
) -> Tuple[np.ndarray, List[str]]:
    """
    Calculate pairwise Wasserstein distances between multiple distributions.
    
    Parameters:
    -----------
    data_dict : dict
        {group_name: values_array}
        
    Returns:
    --------
    tuple : (distance_matrix, group_names)
    """
    groups = list(data_dict.keys())
    n_groups = len(groups)
    
    dist_matrix = np.zeros((n_groups, n_groups))
    
    for i, group1 in enumerate(groups):
        values1 = np.asarray(data_dict[group1])
        values1 = values1[~np.isnan(values1)]
        
        for j, group2 in enumerate(groups):
            if i >= j:
                continue
                
            values2 = np.asarray(data_dict[group2])
            values2 = values2[~np.isnan(values2)]
            
            if len(values1) > 0 and len(values2) > 0:
                dist = wasserstein_distance(values1, values2)
            else:
                dist = np.nan
            
            dist_matrix[i, j] = dist
            dist_matrix[j, i] = dist
    
    return dist_matrix, groups


def calculate_multidimensional_wasserstein(
    X1: np.ndarray,
    X2: np.ndarray,
    n_samples: int = 1000
) -> float:
    """
    Approximate multidimensional Wasserstein distance using random projections.
    
    Parameters:
    -----------
    X1, X2 : np.ndarray
        Feature matrices (n_samples, n_features)
    n_samples : int
        Number of random projections
        
    Returns:
    --------
    float : Approximate N-D Wasserstein distance
    """
    if len(X1) == 0 or len(X2) == 0:
        return np.nan
    
    # Use sliced Wasserstein distance approximation
    n_features = X1.shape[1]
    
    distances = []
    for _ in range(n_samples):
        # Random direction
        direction = np.random.randn(n_features)
        direction /= np.linalg.norm(direction)
        
        # Project data
        proj1 = X1 @ direction
        proj2 = X2 @ direction
        
        # 1D Wasserstein distance
        dist = wasserstein_distance(proj1, proj2)
        distances.append(dist)
    
    return np.mean(distances)


# ============================================================================
# EFFECT SIZE CALCULATIONS
# ============================================================================

def calculate_cohens_d(values1: np.ndarray, values2: np.ndarray) -> float:
    """
    Calculate Cohen's d effect size.
    
    Parameters:
    -----------
    values1, values2 : np.ndarray
        Values to compare
        
    Returns:
    --------
    float : Cohen's d value
    """
    values1 = np.asarray(values1)
    values2 = np.asarray(values2)
    values1 = values1[~np.isnan(values1)]
    values2 = values2[~np.isnan(values2)]
    
    if len(values1) < 2 or len(values2) < 2:
        return np.nan
    
    n1, n2 = len(values1), len(values2)
    var1, var2 = np.var(values1, ddof=1), np.var(values2, ddof=1)
    
    # Pooled standard deviation
    pooled_std = np.sqrt(((n1 - 1) * var1 + (n2 - 1) * var2) / (n1 + n2 - 2))
    
    if pooled_std == 0:
        return np.nan
    
    return (np.mean(values1) - np.mean(values2)) / pooled_std


def calculate_effect_size(
    values1: np.ndarray,
    values2: np.ndarray,
    method: str = 'cohens_d'
) -> float:
    """
    Calculate effect size between two groups.
    
    Parameters:
    -----------
    values1, values2 : np.ndarray
        Values to compare
    method : str
        Effect size method: 'cohens_d', 'hedges_g', 'glass_delta', 'cliff_delta'
        
    Returns:
    --------
    float : Effect size value
    """
    values1 = np.asarray(values1)
    values2 = np.asarray(values2)
    values1 = values1[~np.isnan(values1)]
    values2 = values2[~np.isnan(values2)]
    
    if len(values1) < 2 or len(values2) < 2:
        return np.nan
    
    if method == 'cohens_d':
        return calculate_cohens_d(values1, values2)
    
    elif method == 'hedges_g':
        # Hedges' g (corrected for small sample sizes)
        d = calculate_cohens_d(values1, values2)
        n = len(values1) + len(values2)
        correction = 1 - (3 / (4 * n - 9))
        return d * correction
    
    elif method == 'glass_delta':
        # Glass's delta (uses control group std)
        std2 = np.std(values2, ddof=1)
        if std2 == 0:
            return np.nan
        return (np.mean(values1) - np.mean(values2)) / std2
    
    elif method == 'cliff_delta':
        # Cliff's delta (non-parametric)
        n1, n2 = len(values1), len(values2)
        dominance = 0
        for v1 in values1:
            dominance += np.sum(v1 > values2) - np.sum(v1 < values2)
        return dominance / (n1 * n2)
    
    else:
        raise ValueError(f"Unknown effect size method: {method}")


def interpret_effect_size(
    effect_size: float,
    method: str = 'cohens_d'
) -> str:
    """
    Interpret the magnitude of an effect size.
    
    Parameters:
    -----------
    effect_size : float
        Effect size value
    method : str
        Effect size method
        
    Returns:
    --------
    str : Interpretation ('negligible', 'small', 'medium', 'large')
    """
    if np.isnan(effect_size):
        return 'undefined'
    
    abs_effect = abs(effect_size)
    
    if method in ('cohens_d', 'hedges_g', 'glass_delta'):
        # Cohen's thresholds
        if abs_effect < 0.2:
            return 'negligible'
        elif abs_effect < 0.5:
            return 'small'
        elif abs_effect < 0.8:
            return 'medium'
        else:
            return 'large'
    
    elif method == 'cliff_delta':
        # Cliff's delta thresholds
        if abs_effect < 0.147:
            return 'negligible'
        elif abs_effect < 0.33:
            return 'small'
        elif abs_effect < 0.474:
            return 'medium'
        else:
            return 'large'
    
    return 'unknown'


def calculate_hedges_g(values1: np.ndarray, values2: np.ndarray) -> float:
    """
    Calculate Hedges' g effect size (bias-corrected Cohen's d for small samples).
    
    Parameters:
    -----------
    values1, values2 : np.ndarray
        Values to compare
        
    Returns:
    --------
    float : Hedges' g value
    """
    d = calculate_cohens_d(values1, values2)
    if np.isnan(d):
        return np.nan
    
    n = len(values1) + len(values2)
    correction = 1 - (3 / (4 * n - 9))
    return d * correction


def calculate_overlap_coefficient(values1: np.ndarray, values2: np.ndarray) -> float:
    """
    Calculate the overlap coefficient (proportion of overlap between two distributions).
    
    Parameters:
    -----------
    values1, values2 : np.ndarray
        Values to compare
        
    Returns:
    --------
    float : Overlap coefficient (0 to 1, where 1 = complete overlap)
    """
    values1 = np.asarray(values1)
    values2 = np.asarray(values2)
    values1 = values1[~np.isnan(values1)]
    values2 = values2[~np.isnan(values2)]
    
    if len(values1) == 0 or len(values2) == 0:
        return np.nan
    
    # Calculate the minimum value in each distribution and maximum value in each distribution
    min_val = max(values1.min(), values2.min())
    max_val = min(values1.max(), values2.max())
    
    if min_val > max_val:
        # No overlap
        return 0.0
    
    # Count values within the overlap range
    overlap1 = np.sum((values1 >= min_val) & (values1 <= max_val))
    overlap2 = np.sum((values2 >= min_val) & (values2 <= max_val))
    
    # Overlap coefficient = min(overlapping_count1, overlapping_count2) / max(count1, count2)
    return min(overlap1, overlap2) / max(len(values1), len(values2))


# ============================================================================
# GROUP COMPARISON
# ============================================================================

def run_group_comparison(
    df: pd.DataFrame,
    feature: str,
    group_col: str,
    test: str = 'auto'
) -> Dict:
    """
    Compare feature values across groups.
    
    Parameters:
    -----------
    df : pd.DataFrame
        DataFrame with data
    feature : str
        Feature column to compare
    group_col : str
        Column defining groups
    test : str
        Test to use: 'auto', 'anova', 'kruskal', 'ttest', 'mannwhitney'
        
    Returns:
    --------
    dict : Test results
    """
    groups = df[group_col].unique()
    group_data = {g: df[df[group_col] == g][feature].dropna().values for g in groups}
    
    results = {
        'feature': feature,
        'group_column': group_col,
        'n_groups': len(groups),
        'groups': list(groups)
    }
    
    # Add group statistics
    for g, values in group_data.items():
        results[f'{g}_n'] = len(values)
        results[f'{g}_mean'] = np.mean(values) if len(values) > 0 else np.nan
        results[f'{g}_median'] = np.median(values) if len(values) > 0 else np.nan
        results[f'{g}_std'] = np.std(values) if len(values) > 0 else np.nan
    
    # Select test
    if test == 'auto':
        # Choose based on number of groups and normality
        if len(groups) == 2:
            test = 'mannwhitney'  # Non-parametric is safer default
        else:
            test = 'kruskal'
    
    # Run test
    valid_groups = [values for values in group_data.values() if len(values) > 0]
    
    if len(valid_groups) < 2:
        results['test'] = 'insufficient_data'
        results['statistic'] = np.nan
        results['pvalue'] = np.nan
        return results
    
    try:
        if test == 'anova':
            statistic, pvalue = f_oneway(*valid_groups)
            results['test'] = 'one-way ANOVA'
        
        elif test == 'kruskal':
            statistic, pvalue = kruskal(*valid_groups)
            results['test'] = 'Kruskal-Wallis'
        
        elif test == 'ttest':
            if len(valid_groups) != 2:
                raise ValueError("t-test requires exactly 2 groups")
            statistic, pvalue = ttest_ind(valid_groups[0], valid_groups[1])
            results['test'] = 'Independent t-test'
        
        elif test == 'mannwhitney':
            if len(valid_groups) != 2:
                raise ValueError("Mann-Whitney requires exactly 2 groups")
            statistic, pvalue = mannwhitneyu(valid_groups[0], valid_groups[1], alternative='two-sided')
            results['test'] = 'Mann-Whitney U'
        
        else:
            raise ValueError(f"Unknown test: {test}")
        
        results['statistic'] = statistic
        results['pvalue'] = pvalue
        
    except Exception as e:
        results['test'] = test
        results['statistic'] = np.nan
        results['pvalue'] = np.nan
        results['error'] = str(e)
    
    return results


def run_pairwise_comparisons(
    df: pd.DataFrame,
    feature: str,
    group_col: str,
    correction: str = 'bonferroni'
) -> pd.DataFrame:
    """
    Run pairwise comparisons between all groups.
    
    Parameters:
    -----------
    df : pd.DataFrame
        DataFrame with data
    feature : str
        Feature column to compare
    group_col : str
        Column defining groups
    correction : str
        Multiple testing correction: 'bonferroni', 'fdr_bh', 'holm', or None
        
    Returns:
    --------
    pd.DataFrame : Pairwise comparison results
    """
    groups = df[group_col].unique()
    group_data = {g: df[df[group_col] == g][feature].dropna().values for g in groups}
    
    results = []
    
    for i, g1 in enumerate(groups):
        for j, g2 in enumerate(groups):
            if i >= j:
                continue
            
            values1, values2 = group_data[g1], group_data[g2]
            
            if len(values1) == 0 or len(values2) == 0:
                continue
            
            # Mann-Whitney U test
            try:
                u_stat, pval = mannwhitneyu(values1, values2, alternative='two-sided')
            except:
                u_stat, pval = np.nan, np.nan
            
            results.append({
                'group1': g1,
                'group2': g2,
                'n1': len(values1),
                'n2': len(values2),
                'mean1': np.mean(values1),
                'mean2': np.mean(values2),
                'statistic': u_stat,
                'pvalue': pval,
                'effect_size': calculate_cohens_d(values1, values2)
            })
    
    results_df = pd.DataFrame(results)
    
    # Multiple testing correction
    if correction and len(results_df) > 0 and HAS_STATSMODELS:
        pvalues = results_df['pvalue'].values
        valid_mask = ~np.isnan(pvalues)
        
        if np.sum(valid_mask) > 0:
            _, corrected_pvals, _, _ = multipletests(
                pvalues[valid_mask], 
                method=correction
            )
            results_df.loc[valid_mask, 'pvalue_corrected'] = corrected_pvals
            results_df['correction_method'] = correction
    
    return results_df


# ============================================================================
# CORRELATION ANALYSIS
# ============================================================================

def compute_correlation_matrix(
    df: pd.DataFrame,
    features: Optional[List[str]] = None,
    method: str = 'spearman'
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Compute correlation matrix with p-values.
    
    Parameters:
    -----------
    df : pd.DataFrame
        DataFrame with features
    features : list, optional
        Features to include (default: all numeric)
    method : str
        Correlation method: 'spearman', 'pearson', 'kendall'
        
    Returns:
    --------
    tuple : (correlation_matrix, pvalue_matrix)
    """
    if features is None:
        features = df.select_dtypes(include=[np.number]).columns.tolist()
    
    features = [f for f in features if f in df.columns]
    n_features = len(features)
    
    corr_matrix = np.zeros((n_features, n_features))
    pval_matrix = np.zeros((n_features, n_features))
    
    for i, f1 in enumerate(features):
        for j, f2 in enumerate(features):
            if i > j:
                corr_matrix[i, j] = corr_matrix[j, i]
                pval_matrix[i, j] = pval_matrix[j, i]
                continue
            
            if i == j:
                corr_matrix[i, j] = 1.0
                pval_matrix[i, j] = 0.0
                continue
            
            v1 = df[f1].values
            v2 = df[f2].values
            
            # Remove NaNs pairwise
            valid = ~(np.isnan(v1) | np.isnan(v2))
            v1, v2 = v1[valid], v2[valid]
            
            if len(v1) < 3:
                corr_matrix[i, j] = np.nan
                pval_matrix[i, j] = np.nan
                continue
            
            try:
                if method == 'spearman':
                    r, p = spearmanr(v1, v2)
                elif method == 'pearson':
                    r, p = pearsonr(v1, v2)
                elif method == 'kendall':
                    r, p = kendalltau(v1, v2)
                else:
                    raise ValueError(f"Unknown method: {method}")
                
                corr_matrix[i, j] = r
                pval_matrix[i, j] = p
            except:
                corr_matrix[i, j] = np.nan
                pval_matrix[i, j] = np.nan
    
    corr_df = pd.DataFrame(corr_matrix, index=features, columns=features)
    pval_df = pd.DataFrame(pval_matrix, index=features, columns=features)
    
    return corr_df, pval_df


def find_significant_correlations(
    corr_df: pd.DataFrame,
    pval_df: pd.DataFrame,
    alpha: float = 0.05,
    min_abs_corr: float = 0.3
) -> pd.DataFrame:
    """
    Find significant correlations above threshold.
    
    Parameters:
    -----------
    corr_df : pd.DataFrame
        Correlation matrix
    pval_df : pd.DataFrame
        P-value matrix
    alpha : float
        Significance threshold
    min_abs_corr : float
        Minimum absolute correlation
        
    Returns:
    --------
    pd.DataFrame : Significant correlations
    """
    results = []
    features = corr_df.columns
    
    for i, f1 in enumerate(features):
        for j, f2 in enumerate(features):
            if i >= j:
                continue
            
            corr = corr_df.loc[f1, f2]
            pval = pval_df.loc[f1, f2]
            
            if np.isnan(corr) or np.isnan(pval):
                continue
            
            if pval < alpha and abs(corr) >= min_abs_corr:
                results.append({
                    'feature1': f1,
                    'feature2': f2,
                    'correlation': corr,
                    'pvalue': pval,
                    'abs_correlation': abs(corr)
                })
    
    results_df = pd.DataFrame(results)
    
    if len(results_df) > 0:
        results_df = results_df.sort_values('abs_correlation', ascending=False)
    
    return results_df


# ============================================================================
# FEATURE VARIABILITY ANALYSIS
# ============================================================================

def compute_feature_variability(
    df: pd.DataFrame,
    features: Optional[List[str]] = None,
    group_col: Optional[str] = None
) -> pd.DataFrame:
    """
    Compute variability metrics for features.
    
    Parameters:
    -----------
    df : pd.DataFrame
        DataFrame with features
    features : list, optional
        Features to analyze
    group_col : str, optional
        If provided, compute between-group variability
        
    Returns:
    --------
    pd.DataFrame : Variability metrics
    """
    from .constants import FP_NAMES
    
    if features is None:
        features = [f for f in FP_NAMES if f in df.columns]
    
    results = []
    
    for feature in features:
        values = df[feature].dropna()
        
        if len(values) == 0:
            continue
        
        result = {
            'feature': feature,
            'n': len(values),
            'mean': np.mean(values),
            'std': np.std(values),
            'cv': np.std(values) / np.mean(values) if np.mean(values) != 0 else np.nan,
            'iqr': np.percentile(values, 75) - np.percentile(values, 25),
            'range': np.max(values) - np.min(values),
            'median': np.median(values),
            'mad': np.median(np.abs(values - np.median(values)))  # Median absolute deviation
        }
        
        # Between-group variability
        if group_col and group_col in df.columns:
            groups = df[group_col].unique()
            group_means = df.groupby(group_col)[feature].mean()
            
            result['between_group_std'] = group_means.std()
            result['between_group_range'] = group_means.max() - group_means.min()
            
            # ANOVA F-statistic
            group_data = [df[df[group_col] == g][feature].dropna().values for g in groups]
            valid_groups = [g for g in group_data if len(g) > 0]
            
            if len(valid_groups) >= 2:
                try:
                    f_stat, f_pval = f_oneway(*valid_groups)
                    result['anova_f'] = f_stat
                    result['anova_pvalue'] = f_pval
                except:
                    pass
        
        results.append(result)
    
    results_df = pd.DataFrame(results)
    
    # Sort by coefficient of variation
    if 'cv' in results_df.columns:
        results_df = results_df.sort_values('cv', ascending=False)
    
    return results_df


def rank_features_by_discriminability(
    df: pd.DataFrame,
    group_col: str,
    features: Optional[List[str]] = None,
    method: str = 'anova'
) -> pd.DataFrame:
    """
    Rank features by their ability to discriminate between groups.
    
    Parameters:
    -----------
    df : pd.DataFrame
        DataFrame with features
    group_col : str
        Column defining groups
    features : list, optional
        Features to analyze
    method : str
        Method for ranking: 'anova', 'kruskal', 'effect_size'
        
    Returns:
    --------
    pd.DataFrame : Feature rankings
    """
    from .constants import FP_NAMES
    
    if features is None:
        features = [f for f in FP_NAMES if f in df.columns]
    
    results = []
    
    for feature in features:
        comparison = run_group_comparison(df, feature, group_col, test=method)
        
        result = {
            'feature': feature,
            'test': comparison.get('test', method),
            'statistic': comparison.get('statistic', np.nan),
            'pvalue': comparison.get('pvalue', np.nan)
        }
        
        # Add effect size for two-group comparison
        groups = df[group_col].unique()
        if len(groups) == 2:
            v1 = df[df[group_col] == groups[0]][feature].dropna().values
            v2 = df[df[group_col] == groups[1]][feature].dropna().values
            result['effect_size'] = calculate_cohens_d(v1, v2)
        
        results.append(result)
    
    results_df = pd.DataFrame(results)
    
    # Sort by p-value (ascending) or statistic (descending)
    if 'pvalue' in results_df.columns:
        results_df = results_df.sort_values('pvalue', ascending=True)
    
    return results_df


# ============================================================================
# COMPREHENSIVE STATISTICS
# ============================================================================

def calculate_comprehensive_statistics(
    values1: np.ndarray,
    values2: np.ndarray,
    group1_name: str = "Group1",
    group2_name: str = "Group2"
) -> Dict:
    """
    Calculate comprehensive statistics for comparing two groups.
    
    Parameters:
    -----------
    values1, values2 : np.ndarray
        Values to compare
    group1_name, group2_name : str
        Group names
        
    Returns:
    --------
    dict : Comprehensive statistics
    """
    # Clean data
    v1 = np.asarray(values1).flatten()
    v2 = np.asarray(values2).flatten()
    v1 = v1[~np.isnan(v1)]
    v2 = v2[~np.isnan(v2)]
    
    # Calculate means
    mean1 = np.mean(v1) if len(v1) > 0 else np.nan
    mean2 = np.mean(v2) if len(v2) > 0 else np.nan
    mean_diff = mean1 - mean2
    mean_pct_diff = ((mean1 - mean2) / mean2 * 100) if mean2 != 0 else np.nan
    
    results = {
        'group1': group1_name,
        'group2': group2_name,
        
        # Sample sizes
        'n1': len(v1),
        'n2': len(v2),
        
        # Central tendency
        'mean1': mean1,
        'mean2': mean2,
        'mean_diff': mean_diff,
        'mean_pct_diff': mean_pct_diff,
        'median1': np.median(v1) if len(v1) > 0 else np.nan,
        'median2': np.median(v2) if len(v2) > 0 else np.nan,
        
        # Dispersion
        'std1': np.std(v1, ddof=1) if len(v1) > 1 else np.nan,
        'std2': np.std(v2, ddof=1) if len(v2) > 1 else np.nan,
        'iqr1': np.percentile(v1, 75) - np.percentile(v1, 25) if len(v1) > 0 else np.nan,
        'iqr2': np.percentile(v2, 75) - np.percentile(v2, 25) if len(v2) > 0 else np.nan,
        
        # Distribution comparison
        'wasserstein_distance': wasserstein_distance(v1, v2) if len(v1) > 0 and len(v2) > 0 else np.nan,
        
        # Effect sizes
        'cohens_d': calculate_cohens_d(v1, v2),
        'hedges_g': calculate_hedges_g(v1, v2),
        'cliffs_delta': calculate_effect_size(v1, v2, 'cliff_delta'),
        'overlap_coefficient': calculate_overlap_coefficient(v1, v2),
    }
    
    # Statistical tests
    if len(v1) >= 2 and len(v2) >= 2:
        # Parametric (Welch's t-test - doesn't assume equal variances)
        t_stat, t_pval = ttest_ind(v1, v2, equal_var=False)
        results['welch_t_statistic'] = t_stat
        results['welch_t_pvalue'] = t_pval
        
        # Non-parametric
        u_stat, mw_pval = mannwhitneyu(v1, v2, alternative='two-sided')
        results['mann_whitney_statistic'] = u_stat
        results['mann_whitney_pvalue'] = mw_pval
        
        # KS test
        ks_stat, ks_pval = ks_2samp(v1, v2)
        results['ks_statistic'] = ks_stat
        results['ks_pvalue'] = ks_pval
    
    # Interpretation
    results['effect_size_interpretation'] = interpret_effect_size(results['cohens_d'])
    
    return results

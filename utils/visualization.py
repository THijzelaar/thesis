"""
Unified Visualization Module for Thesis Analysis Pipeline
==========================================================

This module provides standardized visualization functions for:
- Distribution plots (histograms, KDE, violin plots)
- Heatmaps (correlation, comparison)
- UMAP and clustering visualizations
- Patient comparison plots
- Statistical result visualizations

All functions use consistent styling and color schemes.

Usage:
    from utils.visualization import (
        plot_distribution_comparison,
        plot_correlation_heatmap,
        plot_umap_clustering,
        plot_patient_comparison
    )
"""

import os
import warnings
from pathlib import Path
from typing import Dict, List, Optional, Union, Tuple
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from matplotlib.patches import Patch
import seaborn as sns

from .color_config import (
    PATIENT_COLORS, STATE_COLORS,
    get_patient_color, get_state_color,
    get_patient_colormap, get_patient_colors_as_list
)
from .constants import FP_NAMES, DIFFUSION_TYPE_COLORS, DIFFUSION_TYPE_NAMES

warnings.filterwarnings('ignore')

# ============================================================================
# STYLE CONFIGURATION
# ============================================================================

# Default figure settings
DEFAULT_FIG_DPI = 150
DEFAULT_SAVE_DPI = 300
FONT_SIZES = {
    'title': 24,
    'subtitle': 22,
    'label': 20,
    'tick': 18,
    'legend': 18,
    'annotation': 16
}

# Color palettes for different use cases
CATEGORICAL_PALETTE = 'tab20'
SEQUENTIAL_PALETTE = 'viridis'
DIVERGING_PALETTE = 'RdBu_r'

# Professional color palette for mutations/categories
PROFESSIONAL_COLORS = [
    '#1b9e77',  # Teal
    '#d95f02',  # Orange
    '#7570b3',  # Purple
    '#e7298a',  # Magenta
    '#66a61e',  # Green
    '#e6ab02',  # Gold
    '#a6761d',  # Brown
    '#666666',  # Gray
    '#1f77b4',  # Blue
    '#ff7f0e',  # Orange
    '#2ca02c',  # Green
    '#d62728',  # Red
    '#9467bd',  # Purple
    '#8c564b',  # Brown
    '#e377c2',  # Pink
    '#7f7f7f',  # Gray
]


def _patient_palette_map(patient_ids) -> Dict[str, str]:
    """Return a patient -> hex color mapping compatible with seaborn/matplotlib."""
    return {str(pid): get_patient_color(str(pid)) for pid in patient_ids}


def setup_plot_style(style: str = 'default'):
    """
    Set up matplotlib plotting style.
    
    Parameters:
    -----------
    style : str
        Style name ('default', 'paper', 'presentation')
    """
    # Enforce a non-interactive backend unless explicitly overridden.
    preferred_backend = os.getenv('THESIS_MPL_BACKEND', 'Agg')
    try:
        if preferred_backend:
            plt.switch_backend(preferred_backend)
    except Exception:
        # Keep plotting functional even if backend switching is unavailable.
        pass

    base_rc = {
        'font.size': 12,
        'axes.titlesize': 14,
        'axes.labelsize': 12,
        'xtick.labelsize': 10,
        'ytick.labelsize': 10,
        'legend.fontsize': 10,
        'figure.dpi': DEFAULT_FIG_DPI,
        'savefig.dpi': DEFAULT_SAVE_DPI,
        'figure.figsize': (10, 6),
    }
    paper_rc = {
        'font.size': 10,
        'axes.titlesize': 12,
        'axes.labelsize': 11,
        'xtick.labelsize': 9,
        'ytick.labelsize': 9,
        'legend.fontsize': 9,
        'figure.dpi': 100,
        'savefig.dpi': 300,
        'figure.figsize': (8, 6),
    }
    presentation_rc = {
        'font.size': 14,
        'axes.titlesize': 18,
        'axes.labelsize': 16,
        'xtick.labelsize': 12,
        'ytick.labelsize': 12,
        'legend.fontsize': 12,
        'figure.dpi': 100,
        'savefig.dpi': 150,
        'figure.figsize': (12, 8),
    }

    if style == 'paper':
        plt.rcParams.update(paper_rc)
    elif style == 'presentation':
        plt.rcParams.update(presentation_rc)
    else:
        plt.rcParams.update(base_rc)

    sns.set_style('whitegrid')
    sns.set_palette("husl")


def get_cluster_colors(
    cluster_ids: np.ndarray,
    color_mode: str = 'tab20'
) -> Dict[int, str]:
    """
    Get consistent colors for cluster IDs.
    
    Parameters:
    -----------
    cluster_ids : array-like
        Unique cluster IDs (can include -1 for noise)
    color_mode : str
        Color mode: 'tab20', 'tab10', or 'husl'
        
    Returns:
    --------
    dict : Mapping of cluster_id -> hex color
    """
    cluster_ids_sorted = sorted(set(cluster_ids))
    n_clusters = len(cluster_ids_sorted)
    
    if color_mode == 'tab20':
        cmap = plt.cm.tab20
    elif color_mode == 'tab10':
        cmap = plt.cm.tab10
    else:
        cmap = plt.cm.get_cmap('hsv')
    
    if n_clusters <= 10:
        colors_array = plt.cm.tab10(np.linspace(0, 1, max(n_clusters, 10)))
    elif n_clusters <= 20:
        colors_array = cmap(np.linspace(0, 1, n_clusters))
    else:
        colors_array = plt.cm.get_cmap('hsv')(np.linspace(0, 1, n_clusters))
    
    color_dict = {}
    for i, cluster_id in enumerate(cluster_ids_sorted):
        color = colors_array[i % len(colors_array)]
        color_dict[cluster_id] = mcolors.rgb2hex(color)
    
    # Set noise cluster to gray
    if -1 in color_dict:
        color_dict[-1] = '#808080'
    
    return color_dict


# ============================================================================
# DISTRIBUTION PLOTS
# ============================================================================

def plot_distribution_comparison(
    data_dict: Dict[str, np.ndarray],
    title: str = "Distribution Comparison",
    xlabel: str = "Value",
    ylabel: str = "Density",
    plot_type: str = "kde",
    colors: Optional[Dict[str, str]] = None,
    figsize: Tuple[int, int] = (10, 6),
    save_path: Optional[Union[str, Path]] = None,
    **kwargs
) -> plt.Figure:
    """
    Plot distribution comparison for multiple groups.
    
    Parameters:
    -----------
    data_dict : dict
        {group_name: values_array}
    title : str
        Plot title
    xlabel, ylabel : str
        Axis labels
    plot_type : str
        'kde', 'hist', 'violin', or 'box'
    colors : dict, optional
        {group_name: color}
    figsize : tuple
        Figure size
    save_path : str or Path, optional
        Path to save figure
    **kwargs : dict
        Additional arguments for plotting function
        
    Returns:
    --------
    matplotlib.Figure : The figure object
    """
    fig, ax = plt.subplots(figsize=figsize)
    
    if colors is None:
        colors = {name: PROFESSIONAL_COLORS[i % len(PROFESSIONAL_COLORS)] 
                  for i, name in enumerate(data_dict.keys())}
    
    if plot_type == 'kde':
        for name, values in data_dict.items():
            values = np.array(values)
            values = values[~np.isnan(values)]
            if len(values) > 0:
                sns.kdeplot(values, ax=ax, label=name, color=colors.get(name), **kwargs)
                
    elif plot_type == 'hist':
        for name, values in data_dict.items():
            values = np.array(values)
            values = values[~np.isnan(values)]
            if len(values) > 0:
                ax.hist(values, alpha=0.5, label=name, color=colors.get(name), 
                       bins=kwargs.get('bins', 50), density=True)
                
    elif plot_type == 'violin':
        df_list = []
        for name, values in data_dict.items():
            values = np.array(values)
            values = values[~np.isnan(values)]
            df_list.extend([{'Group': name, 'Value': v} for v in values])
        df = pd.DataFrame(df_list)
        
        palette = {name: colors.get(name, '#808080') for name in data_dict.keys()}
        sns.violinplot(data=df, x='Group', y='Value', palette=palette, ax=ax)
        
    elif plot_type == 'box':
        df_list = []
        for name, values in data_dict.items():
            values = np.array(values)
            values = values[~np.isnan(values)]
            df_list.extend([{'Group': name, 'Value': v} for v in values])
        df = pd.DataFrame(df_list)
        
        palette = {name: colors.get(name, '#808080') for name in data_dict.keys()}
        sns.boxplot(data=df, x='Group', y='Value', palette=palette, ax=ax)
    
    ax.set_title(title, fontsize=FONT_SIZES['title'], fontweight='bold')
    ax.set_xlabel(xlabel, fontsize=FONT_SIZES['label'])
    ax.set_ylabel(ylabel, fontsize=FONT_SIZES['label'])
    
    if plot_type in ('kde', 'hist'):
        ax.legend(fontsize=FONT_SIZES['legend'])
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=DEFAULT_SAVE_DPI, bbox_inches='tight')
        print(f"✓ Saved: {save_path}")
    
    return fig


def plot_feature_distributions(
    df: pd.DataFrame,
    features: Optional[List[str]] = None,
    group_col: Optional[str] = None,
    output_dir: Optional[Union[str, Path]] = None,
    max_features_per_plot: int = 20,
    figsize: Tuple[int, int] = (20, 16)
) -> List[plt.Figure]:
    """
    Create histogram plots for multiple features.
    
    Parameters:
    -----------
    df : pd.DataFrame
        DataFrame with feature columns
    features : list, optional
        Feature columns to plot (default: all numeric)
    group_col : str, optional
        Column for grouping (creates separate histograms per group)
    output_dir : str or Path, optional
        Directory to save plots
    max_features_per_plot : int
        Maximum features per figure
    figsize : tuple
        Figure size
        
    Returns:
    --------
    list : List of figure objects
    """
    if features is None:
        features = [col for col in df.columns if col in FP_NAMES or df[col].dtype in ['float64', 'int64']]
    
    if output_dir:
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
    
    figures = []
    
    # Split features into batches
    n_batches = (len(features) + max_features_per_plot - 1) // max_features_per_plot
    
    for batch_idx in range(n_batches):
        start_idx = batch_idx * max_features_per_plot
        end_idx = min(start_idx + max_features_per_plot, len(features))
        batch_features = features[start_idx:end_idx]
        
        n_features = len(batch_features)
        n_cols = min(4, n_features)
        n_rows = (n_features + n_cols - 1) // n_cols
        
        fig, axes = plt.subplots(n_rows, n_cols, figsize=figsize)
        axes = np.atleast_2d(axes).flatten()
        
        for i, feature in enumerate(batch_features):
            ax = axes[i]
            
            if group_col and group_col in df.columns:
                groups = df[group_col].unique()
                palette = _patient_palette_map(groups) if all(str(g).upper() in PATIENT_COLORS for g in groups) else None
                
                for group in groups:
                    values = df[df[group_col] == group][feature].dropna()
                    color = palette.get(str(group)) if palette else None
                    ax.hist(values, bins=50, alpha=0.5, label=str(group), color=color, density=True)
                ax.legend(fontsize=FONT_SIZES['annotation'])
            else:
                values = df[feature].dropna()
                ax.hist(values, bins=50, alpha=0.7, color='steelblue', density=True)
            
            ax.set_title(feature, fontsize=FONT_SIZES['tick'])
            ax.tick_params(labelsize=8)
        
        # Remove empty axes
        for j in range(len(batch_features), len(axes)):
            fig.delaxes(axes[j])
        
        plt.suptitle(f'Feature Distributions (Batch {batch_idx + 1}/{n_batches})', 
                    fontsize=FONT_SIZES['title'], fontweight='bold')
        plt.tight_layout(rect=[0, 0, 1, 0.96])
        
        if output_dir:
            save_path = output_dir / f'feature_distributions_batch_{batch_idx + 1}.png'
            plt.savefig(save_path, dpi=DEFAULT_SAVE_DPI, bbox_inches='tight')
            print(f"✓ Saved: {save_path}")
        
        figures.append(fig)
    
    return figures


# ============================================================================
# HEATMAPS
# ============================================================================

def plot_correlation_heatmap(
    df: pd.DataFrame,
    features: Optional[List[str]] = None,
    method: str = 'spearman',
    title: str = "Feature Correlation",
    figsize: Tuple[int, int] = (14, 12),
    cmap: str = DIVERGING_PALETTE,
    save_path: Optional[Union[str, Path]] = None,
    **kwargs
) -> plt.Figure:
    """
    Plot correlation heatmap for features.
    
    Parameters:
    -----------
    df : pd.DataFrame
        DataFrame with feature columns
    features : list, optional
        Features to include (default: all numeric)
    method : str
        Correlation method ('spearman', 'pearson', 'kendall')
    title : str
        Plot title
    figsize : tuple
        Figure size
    cmap : str
        Colormap
    save_path : str or Path, optional
        Path to save figure
        
    Returns:
    --------
    matplotlib.Figure : The figure object
    """
    if features is None:
        features = [col for col in df.columns if col in FP_NAMES]
    
    # Filter to available features
    features = [f for f in features if f in df.columns]
    
    if len(features) < 2:
        raise ValueError("Need at least 2 features for correlation heatmap")
    
    # Compute correlation
    corr_matrix = df[features].corr(method=method)
    
    # Create figure
    fig, ax = plt.subplots(figsize=figsize)
    
    # Plot heatmap
    mask = np.triu(np.ones_like(corr_matrix, dtype=bool), k=1)
    
    sns.heatmap(
        corr_matrix,
        mask=mask,
        cmap=cmap,
        center=0,
        vmin=-1, vmax=1,
        square=True,
        linewidths=0.5,
        cbar_kws={'shrink': 0.8, 'label': f'{method.capitalize()} Correlation'},
        ax=ax,
        annot=kwargs.get('annot', len(features) <= 15),
        fmt='.2f' if kwargs.get('annot', len(features) <= 15) else '',
        annot_kws={'size': 8}
    )
    
    ax.set_title(title, fontsize=FONT_SIZES['title'], fontweight='bold', pad=20)
    plt.xticks(rotation=45, ha='right', fontsize=FONT_SIZES['tick'])
    plt.yticks(rotation=0, fontsize=FONT_SIZES['tick'])
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=DEFAULT_SAVE_DPI, bbox_inches='tight')
        print(f"✓ Saved: {save_path}")
    
    return fig


def plot_comparison_heatmap(
    data: pd.DataFrame,
    row_labels: str,
    col_labels: str,
    value_col: str,
    title: str = "Comparison Heatmap",
    normalize: str = 'none',
    cmap: str = DIVERGING_PALETTE,
    figsize: Tuple[int, int] = (12, 10),
    save_path: Optional[Union[str, Path]] = None,
    **kwargs
) -> plt.Figure:
    """
    Plot comparison heatmap from long-format data.
    
    Parameters:
    -----------
    data : pd.DataFrame
        Long-format DataFrame
    row_labels : str
        Column for row labels
    col_labels : str
        Column for column labels
    value_col : str
        Column for values
    title : str
        Plot title
    normalize : str
        'none', 'row', 'col', or 'zscore'
    cmap : str
        Colormap
    figsize : tuple
        Figure size
    save_path : str or Path, optional
        Path to save figure
        
    Returns:
    --------
    matplotlib.Figure : The figure object
    """
    # Pivot data
    pivot_df = data.pivot(index=row_labels, columns=col_labels, values=value_col)
    
    # Normalize if requested
    if normalize == 'row':
        pivot_df = pivot_df.div(pivot_df.sum(axis=1), axis=0)
    elif normalize == 'col':
        pivot_df = pivot_df.div(pivot_df.sum(axis=0), axis=1)
    elif normalize == 'zscore':
        pivot_df = (pivot_df - pivot_df.mean()) / (pivot_df.std() + 1e-8)
    
    # Create figure
    fig, ax = plt.subplots(figsize=figsize)
    
    center = 0 if normalize == 'zscore' else None
    
    sns.heatmap(
        pivot_df,
        cmap=cmap,
        center=center,
        ax=ax,
        annot=kwargs.get('annot', True),
        fmt='.2f',
        linewidths=0.5,
        cbar_kws={'shrink': 0.8}
    )
    
    ax.set_title(title, fontsize=FONT_SIZES['title'], fontweight='bold', pad=20)
    plt.xticks(rotation=45, ha='right', fontsize=FONT_SIZES['tick'])
    plt.yticks(rotation=0, fontsize=FONT_SIZES['tick'])
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=DEFAULT_SAVE_DPI, bbox_inches='tight')
        print(f"✓ Saved: {save_path}")
    
    return fig


# ============================================================================
# UMAP AND CLUSTERING VISUALIZATIONS
# ============================================================================

def plot_umap_clustering(
    X_umap: np.ndarray,
    labels: np.ndarray,
    title: str = "UMAP Clustering",
    color_by: str = 'cluster',
    patient_ids: Optional[np.ndarray] = None,
    figsize: Tuple[int, int] = (12, 10),
    point_size: int = 5,
    alpha: float = 0.6,
    save_path: Optional[Union[str, Path]] = None,
    show_legend: bool = True,
    **kwargs
) -> plt.Figure:
    """
    Plot UMAP embedding with cluster or patient coloring.
    
    Parameters:
    -----------
    X_umap : np.ndarray
        UMAP coordinates (n_samples, 2)
    labels : np.ndarray
        Cluster labels
    title : str
        Plot title
    color_by : str
        'cluster' or 'patient'
    patient_ids : np.ndarray, optional
        Patient IDs for patient coloring
    figsize : tuple
        Figure size
    point_size : int
        Point size
    alpha : float
        Point transparency
    save_path : str or Path, optional
        Path to save figure
    show_legend : bool
        Whether to show legend
        
    Returns:
    --------
    matplotlib.Figure : The figure object
    """
    fig, ax = plt.subplots(figsize=figsize)
    
    if color_by == 'patient' and patient_ids is not None:
        # Color by patient
        unique_patients = np.unique(patient_ids)
        colors = _patient_palette_map(unique_patients)
        
        for patient in unique_patients:
            mask = patient_ids == patient
            ax.scatter(
                X_umap[mask, 0], X_umap[mask, 1],
                c=colors.get(str(patient), '#808080'),
                label=patient,
                s=point_size,
                alpha=alpha
            )
    else:
        # Color by cluster
        unique_labels = np.unique(labels)
        colors = get_cluster_colors(unique_labels)
        
        for label in unique_labels:
            mask = labels == label
            label_name = 'Noise' if label == -1 else f'Cluster {label}'
            ax.scatter(
                X_umap[mask, 0], X_umap[mask, 1],
                c=colors.get(label, '#808080'),
                label=label_name,
                s=point_size,
                alpha=alpha
            )
    
    ax.set_xlabel('UMAP 1', fontsize=FONT_SIZES['label'])
    ax.set_ylabel('UMAP 2', fontsize=FONT_SIZES['label'])
    ax.set_title(title, fontsize=FONT_SIZES['title'], fontweight='bold')
    
    if show_legend:
        ax.legend(bbox_to_anchor=(1.05, 1), loc='upper left', fontsize=FONT_SIZES['legend'])
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=DEFAULT_SAVE_DPI, bbox_inches='tight')
        print(f"✓ Saved: {save_path}")
    
    return fig


def plot_umap_feature(
    X_umap: np.ndarray,
    feature_values: np.ndarray,
    feature_name: str,
    figsize: Tuple[int, int] = (10, 8),
    cmap: str = SEQUENTIAL_PALETTE,
    point_size: int = 5,
    alpha: float = 0.7,
    save_path: Optional[Union[str, Path]] = None,
    **kwargs
) -> plt.Figure:
    """
    Plot UMAP embedding colored by a continuous feature.
    
    Parameters:
    -----------
    X_umap : np.ndarray
        UMAP coordinates (n_samples, 2)
    feature_values : np.ndarray
        Feature values for coloring
    feature_name : str
        Name of the feature
    figsize : tuple
        Figure size
    cmap : str
        Colormap
    point_size : int
        Point size
    alpha : float
        Point transparency
    save_path : str or Path, optional
        Path to save figure
        
    Returns:
    --------
    matplotlib.Figure : The figure object
    """
    fig, ax = plt.subplots(figsize=figsize)
    
    # Handle NaN values
    valid_mask = ~np.isnan(feature_values)
    
    scatter = ax.scatter(
        X_umap[valid_mask, 0], X_umap[valid_mask, 1],
        c=feature_values[valid_mask],
        cmap=cmap,
        s=point_size,
        alpha=alpha
    )
    
    plt.colorbar(scatter, ax=ax, label=feature_name, shrink=0.8)
    
    ax.set_xlabel('UMAP 1', fontsize=FONT_SIZES['label'])
    ax.set_ylabel('UMAP 2', fontsize=FONT_SIZES['label'])
    ax.set_title(f'UMAP colored by {feature_name}', fontsize=FONT_SIZES['title'], fontweight='bold')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=DEFAULT_SAVE_DPI, bbox_inches='tight')
        print(f"✓ Saved: {save_path}")
    
    return fig


# ============================================================================
# PATIENT COMPARISON PLOTS
# ============================================================================

def plot_patient_comparison(
    df: pd.DataFrame,
    feature: str,
    patient_col: str = 'patient_id',
    figsize: Tuple[int, int] = (12, 6),
    plot_type: str = 'bar',
    error_bars: bool = True,
    save_path: Optional[Union[str, Path]] = None,
    **kwargs
) -> plt.Figure:
    """
    Plot patient comparison for a single feature.
    
    Parameters:
    -----------
    df : pd.DataFrame
        DataFrame with patient data
    feature : str
        Feature to compare
    patient_col : str
        Column containing patient IDs
    figsize : tuple
        Figure size
    plot_type : str
        'bar', 'box', or 'violin'
    error_bars : bool
        Whether to show error bars (for bar plot)
    save_path : str or Path, optional
        Path to save figure
        
    Returns:
    --------
    matplotlib.Figure : The figure object
    """
    fig, ax = plt.subplots(figsize=figsize)
    
    # Get patient colors
    patients = df[patient_col].unique()
    palette = _patient_palette_map(patients)
    
    if plot_type == 'bar':
        # Compute statistics
        stats = df.groupby(patient_col)[feature].agg(['mean', 'std', 'count'])
        stats['se'] = stats['std'] / np.sqrt(stats['count'])
        
        x = range(len(stats))
        colors = [palette.get(str(p), '#808080') for p in stats.index]
        
        bars = ax.bar(x, stats['mean'], color=colors, edgecolor='black', linewidth=1)
        
        if error_bars:
            ax.errorbar(x, stats['mean'], yerr=stats['se'], fmt='none', color='black', capsize=3)
        
        ax.set_xticks(x)
        ax.set_xticklabels(stats.index, rotation=45, ha='right')
        
    elif plot_type == 'box':
        sns.boxplot(data=df, x=patient_col, y=feature, palette=palette, ax=ax)
        ax.tick_params(axis='x', rotation=45)
        
    elif plot_type == 'violin':
        sns.violinplot(data=df, x=patient_col, y=feature, palette=palette, ax=ax)
        ax.tick_params(axis='x', rotation=45)
    
    ax.set_xlabel('Patient', fontsize=FONT_SIZES['label'])
    ax.set_ylabel(feature, fontsize=FONT_SIZES['label'])
    ax.set_title(f'{feature} by Patient', fontsize=FONT_SIZES['title'], fontweight='bold')
    
    # Professional styling
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.grid(axis='y', alpha=0.3, linestyle='--')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=DEFAULT_SAVE_DPI, bbox_inches='tight')
        print(f"✓ Saved: {save_path}")
    
    return fig


def plot_multi_feature_patient_comparison(
    df: pd.DataFrame,
    features: List[str],
    patient_col: str = 'patient_id',
    output_dir: Optional[Union[str, Path]] = None,
    figsize: Tuple[int, int] = (14, 6),
    features_per_figure: int = 6
) -> List[plt.Figure]:
    """
    Create comparison plots for multiple features across patients.
    
    Parameters:
    -----------
    df : pd.DataFrame
        DataFrame with patient data
    features : list
        Features to compare
    patient_col : str
        Column containing patient IDs
    output_dir : str or Path, optional
        Directory to save plots
    figsize : tuple
        Figure size
    features_per_figure : int
        Number of features per figure
        
    Returns:
    --------
    list : List of figure objects
    """
    if output_dir:
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
    
    figures = []
    
    # Split features into batches
    n_batches = (len(features) + features_per_figure - 1) // features_per_figure
    
    for batch_idx in range(n_batches):
        start_idx = batch_idx * features_per_figure
        end_idx = min(start_idx + features_per_figure, len(features))
        batch_features = features[start_idx:end_idx]
        
        n_features = len(batch_features)
        n_cols = min(3, n_features)
        n_rows = (n_features + n_cols - 1) // n_cols
        
        fig, axes = plt.subplots(n_rows, n_cols, figsize=(figsize[0], figsize[1] * n_rows / 2))
        axes = np.atleast_2d(axes).flatten()
        
        patients = df[patient_col].unique()
        palette = _patient_palette_map(patients)
        
        for i, feature in enumerate(batch_features):
            ax = axes[i]
            
            sns.barplot(
                data=df,
                x=patient_col,
                y=feature,
                palette=palette,
                ax=ax,
                errorbar='se'
            )
            
            ax.set_title(feature, fontsize=FONT_SIZES['tick'], fontweight='bold')
            ax.set_xlabel('')
            ax.tick_params(axis='x', rotation=45)
            ax.spines['top'].set_visible(False)
            ax.spines['right'].set_visible(False)
        
        # Remove empty axes
        for j in range(len(batch_features), len(axes)):
            fig.delaxes(axes[j])
        
        plt.suptitle(f'Feature Comparison (Batch {batch_idx + 1}/{n_batches})',
                    fontsize=FONT_SIZES['title'], fontweight='bold')
        plt.tight_layout(rect=[0, 0, 1, 0.96])
        
        if output_dir:
            save_path = output_dir / f'patient_comparison_batch_{batch_idx + 1}.png'
            plt.savefig(save_path, dpi=DEFAULT_SAVE_DPI, bbox_inches='tight')
            print(f"✓ Saved: {save_path}")
        
        figures.append(fig)
    
    return figures


# ============================================================================
# SPATIAL VISUALIZATIONS
# ============================================================================

def plot_spatial_tracks(
    df: pd.DataFrame,
    x_col: str = 'x',
    y_col: str = 'y',
    track_col: str = 'particle',
    color_by: Optional[str] = None,
    figsize: Tuple[int, int] = (10, 10),
    alpha: float = 0.7,
    linewidth: float = 0.5,
    save_path: Optional[Union[str, Path]] = None,
    **kwargs
) -> plt.Figure:
    """
    Plot spatial tracks.
    
    Parameters:
    -----------
    df : pd.DataFrame
        Tracking data
    x_col, y_col : str
        Column names for coordinates
    track_col : str
        Column for track ID
    color_by : str, optional
        Column for coloring (None = random colors per track)
    figsize : tuple
        Figure size
    alpha : float
        Line transparency
    linewidth : float
        Line width
    save_path : str or Path, optional
        Path to save figure
        
    Returns:
    --------
    matplotlib.Figure : The figure object
    """
    fig, ax = plt.subplots(figsize=figsize)
    
    # Get unique tracks
    tracks = df[track_col].unique()
    n_tracks = len(tracks)
    
    # Generate colors
    if color_by and color_by in df.columns:
        # Use specified column for coloring
        cmap = plt.cm.get_cmap('viridis')
        values = df.groupby(track_col)[color_by].first()
        norm_values = (values - values.min()) / (values.max() - values.min() + 1e-8)
    else:
        # Random colors
        colors = plt.cm.tab20(np.linspace(0, 1, min(20, n_tracks)))
    
    for i, track_id in enumerate(tracks):
        track_data = df[df[track_col] == track_id].sort_values('frame' if 'frame' in df.columns else x_col)
        
        if color_by and color_by in df.columns:
            color = cmap(norm_values[track_id])
        else:
            color = colors[i % len(colors)]
        
        ax.plot(track_data[x_col], track_data[y_col], 
               color=color, alpha=alpha, linewidth=linewidth)
    
    ax.set_xlabel(f'{x_col} (µm)', fontsize=FONT_SIZES['label'])
    ax.set_ylabel(f'{y_col} (µm)', fontsize=FONT_SIZES['label'])
    ax.set_title(f'Spatial Tracks (n={n_tracks})', fontsize=FONT_SIZES['title'], fontweight='bold')
    ax.set_aspect('equal')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=DEFAULT_SAVE_DPI, bbox_inches='tight')
        print(f"✓ Saved: {save_path}")
    
    return fig


def plot_depth_analysis(
    depths: np.ndarray,
    regions: np.ndarray,
    feature_values: Optional[np.ndarray] = None,
    feature_name: str = 'Feature',
    figsize: Tuple[int, int] = (14, 5),
    save_path: Optional[Union[str, Path]] = None
) -> plt.Figure:
    """
    Plot depth analysis results.
    
    Parameters:
    -----------
    depths : np.ndarray
        Depth values
    regions : np.ndarray
        Region classifications (0=edge, 1=intermediate, 2=deep)
    feature_values : np.ndarray, optional
        Feature values for correlation
    feature_name : str
        Name of the feature
    figsize : tuple
        Figure size
    save_path : str or Path, optional
        Path to save figure
        
    Returns:
    --------
    matplotlib.Figure : The figure object
    """
    n_plots = 3 if feature_values is not None else 2
    fig, axes = plt.subplots(1, n_plots, figsize=figsize)
    
    # Depth distribution
    axes[0].hist(depths, bins=50, alpha=0.7, color='steelblue', edgecolor='black')
    axes[0].set_xlabel('Depth (µm)', fontsize=FONT_SIZES['label'])
    axes[0].set_ylabel('Count', fontsize=FONT_SIZES['label'])
    axes[0].set_title('Depth Distribution', fontsize=FONT_SIZES['subtitle'], fontweight='bold')
    
    # Region distribution
    region_names = ['Edge', 'Intermediate', 'Deep']
    region_counts = [np.sum(regions == i) for i in range(3)]
    colors = ['#ff7f0e', '#2ca02c', '#1f77b4']
    
    axes[1].bar(region_names, region_counts, color=colors, edgecolor='black')
    axes[1].set_xlabel('Region', fontsize=FONT_SIZES['label'])
    axes[1].set_ylabel('Count', fontsize=FONT_SIZES['label'])
    axes[1].set_title('Region Distribution', fontsize=FONT_SIZES['subtitle'], fontweight='bold')
    
    # Depth vs feature correlation
    if feature_values is not None:
        valid = ~np.isnan(feature_values)
        axes[2].scatter(depths[valid], feature_values[valid], alpha=0.5, s=10)
        axes[2].set_xlabel('Depth (µm)', fontsize=FONT_SIZES['label'])
        axes[2].set_ylabel(feature_name, fontsize=FONT_SIZES['label'])
        axes[2].set_title(f'Depth vs {feature_name}', fontsize=FONT_SIZES['subtitle'], fontweight='bold')
        
        # Add correlation
        from scipy.stats import spearmanr
        r, p = spearmanr(depths[valid], feature_values[valid])
        axes[2].annotate(f'ρ = {r:.3f}\np = {p:.2e}', 
                        xy=(0.05, 0.95), xycoords='axes fraction',
                        fontsize=FONT_SIZES['annotation'],
                        verticalalignment='top')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=DEFAULT_SAVE_DPI, bbox_inches='tight')
        print(f"✓ Saved: {save_path}")
    
    return fig


# ============================================================================
# UTILITY FUNCTIONS
# ============================================================================

def save_all_figures(figures: List[plt.Figure], output_dir: Union[str, Path], prefix: str = 'figure'):
    """
    Save all figures to a directory.
    
    Parameters:
    -----------
    figures : list
        List of matplotlib figures
    output_dir : str or Path
        Output directory
    prefix : str
        Filename prefix
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    for i, fig in enumerate(figures):
        save_path = output_dir / f'{prefix}_{i+1}.png'
        fig.savefig(save_path, dpi=DEFAULT_SAVE_DPI, bbox_inches='tight')
        print(f"✓ Saved: {save_path}")


def close_all_figures():
    """Close all open matplotlib figures."""
    plt.close('all')
from thesis.utils.visualization import setup_plot_style, FONT_SIZES
#!/usr/bin/env python3
"""
Analyze HMM state distributions across all datasets (Memory Efficient Version with Advanced Visualizations).

This script loads datasets one at a time (cell lines, leukemia, nanofitins, pleural samples),
predicts their HMM states using trained models, and creates comprehensive visualizations
showing the distribution of states in each dataset. Results are cached to disk to avoid
memory issues with large datasets.

Features:
- Memory-efficient processing with caching system
- Load datasets one at a time to avoid out-of-memory errors
- Cache predictions and sequences to disk for reuse
- Use trained HMM models to predict states via Viterbi algorithm
- Create comparative bar plots of state distributions
- Handle both 3 and 4 component models
- Support both legacy JSON and PyTorch model formats

NEW ADVANCED VISUALIZATIONS (per ROI/CSV file):
- 3D scatter plots with clustering (K-Means, Hierarchical, DBSCAN)
- Ternary plots for 3-state distributions (requires python-ternary)
- Violin plots showing state distribution variability
- Correlation heatmaps between states and patients
- Hierarchical clustering dendrograms
- Statistical significance tests (Kruskal-Wallis, Mann-Whitney U)
- Kernel Density Estimation (KDE) plots
- PCA and t-SNE dimensionality reduction visualizations

Usage:
    python analyze_hmm_state_distributions.py              # Main analysis with advanced visualizations
    python analyze_hmm_state_distributions.py --cross-dataset  # Run cross-dataset evaluation separately

Cache Management:
- Predictions and sequences are automatically cached in output_folder/predictions_cache/
- Rerun the script to use cached data instead of reprocessing
- Delete cache folders to force reprocessing

Output Structure:
- comparative_analysis/per_csv_analysis/ - Basic analysis results
- comparative_analysis/per_csv_analysis/advanced_visualizations/ - All advanced plots
"""

import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from utils import setup_plot_style
setup_plot_style('paper')
import seaborn as sns
from pathlib import Path
from tqdm import tqdm
from collections import defaultdict
import warnings
import pickle
import os
import gc
from scipy import stats
from scipy.cluster.hierarchy import dendrogram, linkage, fcluster
from scipy.spatial.distance import pdist, squareform
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.cluster import KMeans, AgglomerativeClustering, DBSCAN
from mpl_toolkits.mplot3d import Axes3D
import sys
sys.path.append('../utils')
# Import centralized color configuration
from color_config import (
    STATE_COLORS, get_state_color, get_state_colors_as_list
)

warnings.filterwarnings('ignore')

# Try to import pomegranate for legacy JSON models
try:
    from pomegranate import HiddenMarkovModel
    POMEGRANATE_LEGACY_AVAILABLE = True
except ImportError:
    print("Warning: Legacy pomegranate not available. Will only work with converted models.")
    POMEGRANATE_LEGACY_AVAILABLE = False

# Use centralized style from utils


# ============================================================================
# CONFIGURATION OPTIONS - Toggle these to control script behavior
# ============================================================================

# If True, only generates paper-level comparison figures and skips advanced visualizations
PAPER_FIGURES_ONLY = True

# If True, skips per-CSV file analysis (3D clustering, ternary plots, dendrograms, etc.)
SKIP_PER_CSV_ANALYSIS = True

# If True, skips cross-dataset evaluation
SKIP_CROSS_DATASET_EVALUATION = False

# If True, skips per-CSV advanced visualizations but keeps basic CSV analysis
SKIP_ADVANCED_VISUALIZATIONS = True

# ============================================================================

def free_memory():
    """Force garbage collection to free memory."""
    gc.collect()



class PredictionCache:
    """Manages saving and loading of predictions to avoid memory issues."""
    
    def __init__(self, cache_dir):
        self.cache_dir = Path(cache_dir)
        print(cache_dir)
        self.cache_dir.mkdir(exist_ok=True, parents=True)
        self.predictions_dir = self.cache_dir / "predictions_cache"
        self.predictions_dir.mkdir(exist_ok=True)
        self.sequences_dir = self.cache_dir / "sequences_cache"
        self.sequences_dir.mkdir(exist_ok=True)
        
    def get_prediction_filename(self, dataset_name, model_type, n_components):
        """Generate filename for prediction cache."""
        safe_name = dataset_name.lower().replace(' ', '_').replace('(', '').replace(')', '')
        print(safe_name)
        return self.predictions_dir / f"predictions_{safe_name}_{model_type}_n{n_components}.pkl"
    
    def get_sequences_filename(self, dataset_name):
        """Generate filename for sequences cache."""
        safe_name = dataset_name.lower().replace(' ', '_').replace('(', '').replace(')', '')
        return self.sequences_dir / f"sequences_{safe_name}.pkl"
    
    def save_predictions(self, dataset_name, model_type, n_components, states):
        """Save state predictions to disk."""
        filename = self.get_prediction_filename(dataset_name, model_type, n_components)
        try:
            with open(filename, 'wb') as f:
                pickle.dump(states, f)
            return True
        except Exception as e:
            print(f"  Warning: Failed to cache predictions: {e}")
            return False
    
    def load_predictions(self, dataset_name, model_type, n_components):
        """Load state predictions from disk."""
        filename = self.get_prediction_filename(dataset_name, model_type, n_components)
        if filename.exists():
            try:
                with open(filename, 'rb') as f:
                    states = pickle.load(f)
                return states
            except Exception as e:
                print(f"  Warning: Failed to load cached predictions: {e}")
                return None
        return None
    
    def save_sequences(self, dataset_name, sequences_dict):
        """Save sequences to disk."""
        filename = self.get_sequences_filename(dataset_name)
        try:
            with open(filename, 'wb') as f:
                pickle.dump(sequences_dict, f)
            return True
        except Exception as e:
            print(f"  Warning: Failed to cache sequences: {e}")
            return False
    
    def load_sequences(self, dataset_name):
        """Load sequences from disk."""
        filename = self.get_sequences_filename(dataset_name)
        print(filename)
        if filename.exists():
            try:
                with open(filename, 'rb') as f:
                    sequences = pickle.load(f)
                return sequences
            except Exception as e:
                print(f"  Warning: Failed to load cached sequences: {e}")
                return None
        return None
    
    def has_predictions(self, dataset_name, model_type, n_components):
        """Check if predictions are already cached."""
        filename = self.get_prediction_filename(dataset_name, model_type, n_components)
        return filename.exists()
    
    def has_sequences(self, dataset_name):
        """Check if sequences are already cached."""
        filename = self.get_sequences_filename(dataset_name)
        return filename.exists()
    
    def clear_cache(self):
        """Clear all cached files."""
        for cache_file in self.predictions_dir.glob("*.pkl"):
            cache_file.unlink()
        for cache_file in self.sequences_dir.glob("*.pkl"):
            cache_file.unlink()
        print("Cleared all cached predictions and sequences")
    
    def get_cache_summary(self):
        """Get summary of cached files."""
        pred_files = list(self.predictions_dir.glob("*.pkl"))
        seq_files = list(self.sequences_dir.glob("*.pkl"))
        
        total_size = sum(f.stat().st_size for f in pred_files + seq_files)
        total_size_mb = total_size / (1024 * 1024)
        
        return {
            'prediction_files': len(pred_files),
            'sequence_files': len(seq_files),
            'total_size_mb': total_size_mb
        }
    
    def check_dataset_cache_status(self, dataset_name, model_types, component_configs):
        """Check cache status for a specific dataset across all model combinations."""
        status = {
            'sequences_cached': self.has_sequences(dataset_name),
            'predictions_status': {},
            'all_predictions_cached': True,
            'missing_predictions': []
        }
        
        for model_type in model_types:
            for n_components in component_configs:
                key = f"{model_type}_n{n_components}"
                has_pred = self.has_predictions(dataset_name, model_type, n_components)
                status['predictions_status'][key] = has_pred
                
                if not has_pred:
                    status['all_predictions_cached'] = False
                    status['missing_predictions'].append(key)
        
        return status


def create_3d_state_plot_simple(distributions_df, output_folder, model_type, n_components, patient_col='patient'):
    """Create simple 3D scatter plot using the 3 states directly as x, y, z axes (for n=3)."""
    if n_components != 3:
        print(f"  Skipping simple 3D state plot: requires 3 components, got {n_components}")
        return
    
    print(f"  Creating simple 3D state plot (states as axes)...")
    
    # Extract state columns
    state_cols = [f'State_{i}' for i in range(3)]
    X = distributions_df[state_cols].values
    
    if len(X) < 1:
        print(f"    Warning: No data to plot")
        return
    
    # Create figure with multiple views
    fig = plt.figure(figsize=(20, 12))
    
    patients = distributions_df[patient_col].unique()
    colors = plt.cm.tab10(np.linspace(0, 1, len(patients)))
    
    # 1. Main 3D plot
    ax1 = fig.add_subplot(2, 2, 1, projection='3d')
    for i, patient in enumerate(patients):
        mask = distributions_df[patient_col] == patient
        data = X[mask]
        ax1.scatter(data[:, 0], data[:, 1], data[:, 2], 
                   c=[colors[i]], label=patient, s=150, alpha=0.7, 
                   edgecolors='black', linewidths=2)
    
    ax1.set_xlabel('State 0 Proportion', fontsize=FONT_SIZES['label'], labelpad=10)
    ax1.set_ylabel('State 1 Proportion', fontsize=FONT_SIZES['label'], labelpad=10)
    ax1.set_zlabel('State 2 Proportion', fontsize=FONT_SIZES['label'], labelpad=10)
    ax1.set_title('3D View: All Three States', fontsize=FONT_SIZES['tick'], fontweight='bold', pad=15)
    ax1.legend(bbox_to_anchor=(1.05, 1), loc='upper left', fontsize=FONT_SIZES['annotation'])
    
    # Set limits to [0, 1] since these are proportions
    ax1.set_xlim(0, 1)
    ax1.set_ylim(0, 1)
    ax1.set_zlim(0, 1)
    
    # 2. Top view (State 0 vs State 1)
    ax2 = fig.add_subplot(2, 2, 2)
    for i, patient in enumerate(patients):
        mask = distributions_df[patient_col] == patient
        data = X[mask]
        ax2.scatter(data[:, 0], data[:, 1], c=[colors[i]], label=patient, 
                   s=100, alpha=0.7, edgecolors='black', linewidths=1.5)
    
    ax2.set_xlabel('State 0 Proportion', fontsize=FONT_SIZES['label'])
    ax2.set_ylabel('State 1 Proportion', fontsize=FONT_SIZES['label'])
    ax2.set_title('Top View: State 0 vs State 1', fontsize=FONT_SIZES['label'], fontweight='bold')
    ax2.legend(fontsize=FONT_SIZES['annotation'])
    ax2.grid(True, alpha=0.3)
    ax2.set_xlim(0, 1)
    ax2.set_ylim(0, 1)
    
    # 3. Side view (State 0 vs State 2)
    ax3 = fig.add_subplot(2, 2, 3)
    for i, patient in enumerate(patients):
        mask = distributions_df[patient_col] == patient
        data = X[mask]
        ax3.scatter(data[:, 0], data[:, 2], c=[colors[i]], label=patient, 
                   s=100, alpha=0.7, edgecolors='black', linewidths=1.5)
    
    ax3.set_xlabel('State 0 Proportion', fontsize=FONT_SIZES['label'])
    ax3.set_ylabel('State 2 Proportion', fontsize=FONT_SIZES['label'])
    ax3.set_title('Side View: State 0 vs State 2', fontsize=FONT_SIZES['label'], fontweight='bold')
    ax3.legend(fontsize=FONT_SIZES['annotation'])
    ax3.grid(True, alpha=0.3)
    ax3.set_xlim(0, 1)
    ax3.set_ylim(0, 1)
    
    # 4. Front view (State 1 vs State 2)
    ax4 = fig.add_subplot(2, 2, 4)
    for i, patient in enumerate(patients):
        mask = distributions_df[patient_col] == patient
        data = X[mask]
        ax4.scatter(data[:, 1], data[:, 2], c=[colors[i]], label=patient, 
                   s=100, alpha=0.7, edgecolors='black', linewidths=1.5)
    
    ax4.set_xlabel('State 1 Proportion', fontsize=FONT_SIZES['label'])
    ax4.set_ylabel('State 2 Proportion', fontsize=FONT_SIZES['label'])
    ax4.set_title('Front View: State 1 vs State 2', fontsize=FONT_SIZES['label'], fontweight='bold')
    ax4.legend(fontsize=FONT_SIZES['annotation'])
    ax4.grid(True, alpha=0.3)
    ax4.set_xlim(0, 1)
    ax4.set_ylim(0, 1)
    
    plt.suptitle(f'3D State Distribution Analysis (States as Axes)\n{model_type.replace("_", " ").title()} (n={n_components})', 
                fontsize=FONT_SIZES['annotation'], fontweight='bold', y=0.98)
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    
    # Save plot
    plot_file = output_folder / f"3d_state_simple_{model_type}_n{n_components}.svg"
    plt.savefig(plot_file, dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"    Saved simple 3D state plot: {plot_file.name}")


def create_3d_state_clustering_plot(distributions_df, output_folder, model_type, n_components, patient_col='patient'):
    """Create 3D scatter plot with clustering for 3-state distributions."""
    if n_components != 3:
        print(f"  Skipping 3D clustering plot: requires 3 components, got {n_components}")
        return
    
    print(f"  Creating 3D clustering visualization...")
    
    # Extract state columns
    state_cols = [f'State_{i}' for i in range(3)]
    X = distributions_df[state_cols].values
    
    # Validate X shape
    if X.ndim != 2:
        print(f"    Warning: X has {X.ndim} dimensions, expected 2. Shape: {X.shape}")
        return
    
    if X.shape[0] < 2:
        print(f"    Warning: Not enough samples ({X.shape[0]}) for clustering")
        return
    
    # Perform different clustering methods
    fig = plt.figure(figsize=(20, 15))
    
    # 1. Original data colored by patient
    ax1 = fig.add_subplot(2, 3, 1, projection='3d')
    patients = distributions_df[patient_col].unique()
    colors = plt.cm.tab10(np.linspace(0, 1, len(patients)))
    
    for i, patient in enumerate(patients):
        mask = distributions_df[patient_col] == patient
        data = X[mask]
        ax1.scatter(data[:, 0], data[:, 1], data[:, 2], 
                   c=[colors[i]], label=patient, s=100, alpha=0.7, edgecolors='black')
    
    ax1.set_xlabel('State 0 Proportion', fontsize=FONT_SIZES['tick'])
    ax1.set_ylabel('State 1 Proportion', fontsize=FONT_SIZES['tick'])
    ax1.set_zlabel('State 2 Proportion', fontsize=FONT_SIZES['tick'])
    ax1.set_title('Original Data (by Patient)', fontsize=FONT_SIZES['label'], fontweight='bold')
    ax1.legend(bbox_to_anchor=(1.05, 1), loc='upper left', fontsize=FONT_SIZES['annotation'])
    
    # 2. K-Means clustering (k=3)
    ax2 = fig.add_subplot(2, 3, 2, projection='3d')
    kmeans = KMeans(n_clusters=min(3, len(X)), random_state=42)
    kmeans_labels = kmeans.fit_predict(X)
    scatter2 = ax2.scatter(X[:, 0], X[:, 1], X[:, 2], 
                          c=kmeans_labels, cmap='viridis', s=100, alpha=0.7, edgecolors='black')
    ax2.scatter(kmeans.cluster_centers_[:, 0], 
               kmeans.cluster_centers_[:, 1], 
               kmeans.cluster_centers_[:, 2],
               c='red', marker='X', s=300, edgecolors='black', linewidths=2, label='Centroids')
    ax2.set_xlabel('State 0 Proportion', fontsize=FONT_SIZES['tick'])
    ax2.set_ylabel('State 1 Proportion', fontsize=FONT_SIZES['tick'])
    ax2.set_zlabel('State 2 Proportion', fontsize=FONT_SIZES['tick'])
    ax2.set_title(f'K-Means Clustering (k=3)', fontsize=FONT_SIZES['label'], fontweight='bold')
    ax2.legend()
    plt.colorbar(scatter2, ax=ax2, shrink=0.5, aspect=5)
    
    # 3. Hierarchical clustering
    ax3 = fig.add_subplot(2, 3, 3, projection='3d')
    hierarchical = AgglomerativeClustering(n_clusters=min(3, len(X)))
    hierarchical_labels = hierarchical.fit_predict(X)
    scatter3 = ax3.scatter(X[:, 0], X[:, 1], X[:, 2], 
                          c=hierarchical_labels, cmap='plasma', s=100, alpha=0.7, edgecolors='black')
    ax3.set_xlabel('State 0 Proportion', fontsize=FONT_SIZES['tick'])
    ax3.set_ylabel('State 1 Proportion', fontsize=FONT_SIZES['tick'])
    ax3.set_zlabel('State 2 Proportion', fontsize=FONT_SIZES['tick'])
    ax3.set_title('Hierarchical Clustering', fontsize=FONT_SIZES['label'], fontweight='bold')
    plt.colorbar(scatter3, ax=ax3, shrink=0.5, aspect=5)
    
    # 4. DBSCAN clustering
    ax4 = fig.add_subplot(2, 3, 4, projection='3d')
    dbscan = DBSCAN(eps=0.15, min_samples=2)
    dbscan_labels = dbscan.fit_predict(X)
    scatter4 = ax4.scatter(X[:, 0], X[:, 1], X[:, 2], 
                          c=dbscan_labels, cmap='tab10', s=100, alpha=0.7, edgecolors='black')
    ax4.set_xlabel('State 0 Proportion', fontsize=FONT_SIZES['tick'])
    ax4.set_ylabel('State 1 Proportion', fontsize=FONT_SIZES['tick'])
    ax4.set_zlabel('State 2 Proportion', fontsize=FONT_SIZES['tick'])
    ax4.set_title(f'DBSCAN (clusters: {len(set(dbscan_labels)) - (1 if -1 in dbscan_labels else 0)})', 
                 fontsize=FONT_SIZES['label'], fontweight='bold')
    plt.colorbar(scatter4, ax=ax4, shrink=0.5, aspect=5)
    
    # 5. PCA projection (2D)
    ax5 = fig.add_subplot(2, 3, 5)
    if len(X) >= 2:
        pca = PCA(n_components=min(2, X.shape[1]))
        X_pca = pca.fit_transform(X)
        for i, patient in enumerate(patients):
            mask = distributions_df[patient_col] == patient
            data = X_pca[mask]
            if pca.n_components_ == 2:
                ax5.scatter(data[:, 0], data[:, 1], c=[colors[i]], label=patient, s=100, alpha=0.7, edgecolors='black')
            else:
                ax5.scatter(data[:, 0], np.zeros_like(data[:, 0]), c=[colors[i]], label=patient, s=100, alpha=0.7, edgecolors='black')
        
        if pca.n_components_ == 2:
            ax5.set_xlabel(f'PC1 ({pca.explained_variance_ratio_[0]*100:.1f}%)', fontsize=FONT_SIZES['tick'])
            ax5.set_ylabel(f'PC2 ({pca.explained_variance_ratio_[1]*100:.1f}%)', fontsize=FONT_SIZES['tick'])
        else:
            ax5.set_xlabel(f'PC1 ({pca.explained_variance_ratio_[0]*100:.1f}%)', fontsize=FONT_SIZES['tick'])
            ax5.set_ylabel('PC2 (N/A)', fontsize=FONT_SIZES['tick'])
        ax5.set_title('PCA Projection (2D)', fontsize=FONT_SIZES['label'], fontweight='bold')
        ax5.legend(bbox_to_anchor=(1.05, 1), loc='upper left', fontsize=FONT_SIZES['annotation'])
        ax5.grid(True, alpha=0.3)
    else:
        ax5.text(0.5, 0.5, 'Not enough samples for PCA', ha='center', va='center', fontsize=FONT_SIZES['label'])
        ax5.set_xlim(0, 1)
        ax5.set_ylim(0, 1)
    
    # 6. t-SNE projection (2D) - only if we have enough samples
    ax6 = fig.add_subplot(2, 3, 6)
    if len(X) >= 5:  # t-SNE requires at least 5 samples
        try:
            perplexity = min(30, max(5, len(X) // 2 - 1))
            tsne = TSNE(n_components=2, random_state=42, perplexity=perplexity)
            X_tsne = tsne.fit_transform(X)
            for i, patient in enumerate(patients):
                mask = distributions_df[patient_col] == patient
                data = X_tsne[mask]
                ax6.scatter(data[:, 0], data[:, 1], c=[colors[i]], label=patient, s=100, alpha=0.7, edgecolors='black')
            ax6.set_xlabel('t-SNE 1', fontsize=FONT_SIZES['tick'])
            ax6.set_ylabel('t-SNE 2', fontsize=FONT_SIZES['tick'])
            ax6.set_title('t-SNE Projection (2D)', fontsize=FONT_SIZES['label'], fontweight='bold')
            ax6.legend(bbox_to_anchor=(1.05, 1), loc='upper left', fontsize=FONT_SIZES['annotation'])
            ax6.grid(True, alpha=0.3)
        except Exception as e:
            ax6.text(0.5, 0.5, f't-SNE failed:\n{str(e)[:50]}', 
                    ha='center', va='center', fontsize=FONT_SIZES['tick'])
            ax6.set_xlim(0, 1)
            ax6.set_ylim(0, 1)
    else:
        ax6.text(0.5, 0.5, 'Not enough samples for t-SNE\n(requires ≥5)', 
                ha='center', va='center', fontsize=FONT_SIZES['label'])
        ax6.set_xlim(0, 1)
        ax6.set_ylim(0, 1)
    
    plt.suptitle(f'3D State Distribution Clustering Analysis\n{model_type} (n={n_components})', 
                fontsize=FONT_SIZES['annotation'], fontweight='bold', y=0.98)
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    
    # Save plot
    plot_file = output_folder / f"3d_clustering_{model_type}_n{n_components}.svg"
    plt.savefig(plot_file, dpi=300, bbox_inches='tight')
    plt.close()
    
    # Save clustering results
    clustering_results = distributions_df.copy()
    clustering_results['kmeans_cluster'] = kmeans_labels
    clustering_results['hierarchical_cluster'] = hierarchical_labels
    clustering_results['dbscan_cluster'] = dbscan_labels
    if len(X) >= 2:
        clustering_results['pca_1'] = X_pca[:, 0]
        if X_pca.shape[1] > 1:
            clustering_results['pca_2'] = X_pca[:, 1]
    if len(X) >= 5 and 'X_tsne' in locals():
        clustering_results['tsne_1'] = X_tsne[:, 0]
        clustering_results['tsne_2'] = X_tsne[:, 1]
    
    clustering_file = output_folder / f"clustering_results_{model_type}_n{n_components}.csv"
    clustering_results.to_csv(clustering_file, index=False)


def create_ternary_plot(distributions_df, output_folder, model_type, n_components, patient_col='patient'):
    """Create ternary plot for 3-state distributions (requires python-ternary package)."""
    if n_components != 3:
        return
    
    try:
        import ternary
    except ImportError:
        return
    
    # Extract state columns
    state_cols = [f'State_{i}' for i in range(3)]
    data = distributions_df[state_cols].values
    
    # Create figure
    fig, ax = plt.subplots(figsize=(12, 10))
    
    # Create ternary plot
    scale = 100
    figure, tax = ternary.figure(scale=scale, ax=ax)
    
    # Set labels
    tax.set_title(f"Ternary State Distribution Plot\n{model_type} (n={n_components})", 
                 fontsize=FONT_SIZES['subtitle'], fontweight='bold')
    tax.left_axis_label("State 2 Proportion", fontsize=FONT_SIZES['label'])
    tax.right_axis_label("State 0 Proportion", fontsize=FONT_SIZES['label'])
    tax.bottom_axis_label("State 1 Proportion", fontsize=FONT_SIZES['label'])
    
    # Plot points colored by patient
    patients = distributions_df[patient_col].unique()
    colors = plt.cm.tab10(np.linspace(0, 1, len(patients)))
    
    for i, patient in enumerate(patients):
        mask = distributions_df[patient_col] == patient
        patient_data = data[mask] * 100  # Scale to 0-100
        
        # Convert to ternary coordinates (State 0, State 1, State 2)
        points = [(row[0], row[1], row[2]) for row in patient_data]
        tax.scatter(points, marker='o', s=100, c=[colors[i]], 
                   label=patient, alpha=0.7, edgecolors='black', linewidths=1.5)
    
    # Configure plot
    tax.boundary(linewidth=2.0)
    tax.gridlines(multiple=10, color="gray", alpha=0.3)
    tax.ticks(axis='lbr', linewidth=1, multiple=20)
    tax.clear_matplotlib_ticks()
    tax.get_axes().axis('off')
    
    # Add legend
    plt.legend(bbox_to_anchor=(1.15, 1), loc='upper left', fontsize=FONT_SIZES['tick'])
    
    plt.tight_layout()
    
    # Save plot
    plot_file = output_folder / f"ternary_plot_{model_type}_n{n_components}.svg"
    plt.savefig(plot_file, dpi=300, bbox_inches='tight')
    plt.close()


def create_state_histograms_per_roi(distributions_df, output_folder, model_type, n_components, patient_col='patient'):
    """Create histograms showing distribution of each state proportion across ROIs."""
    state_cols = [f'State_{i}' for i in range(n_components)]
    
    # Create figure with subplots for each state
    fig, axes = plt.subplots(1, n_components, figsize=(6*n_components, 5))
    if n_components == 1:
        axes = [axes]
    
    for i, state_col in enumerate(state_cols):
        ax = axes[i]
        
        # Create histogram for all ROIs
        ax.hist(distributions_df[state_col], bins=20, alpha=0.7, 
               color=sns.color_palette("husl", n_components)[i], edgecolor='black')
        
        # Add mean line
        mean_val = distributions_df[state_col].mean()
        ax.axvline(mean_val, color='red', linestyle='--', linewidth=2, label=f'Mean: {mean_val:.3f}')
        
        # Add median line
        median_val = distributions_df[state_col].median()
        ax.axvline(median_val, color='green', linestyle='--', linewidth=2, label=f'Median: {median_val:.3f}')
        
        ax.set_title(f'State {i} Distribution Across ROIs', fontsize=FONT_SIZES['label'], fontweight='bold')
        ax.set_xlabel('Proportion', fontsize=FONT_SIZES['tick'])
        ax.set_ylabel('Number of ROIs', fontsize=FONT_SIZES['tick'])
        ax.legend()
        ax.grid(True, alpha=0.3, axis='y')
    
    plt.suptitle(f'State Distribution Histograms per ROI\n{model_type} (n={n_components})', 
                fontsize=FONT_SIZES['subtitle'], fontweight='bold')
    plt.tight_layout()
    
    # Save plot
    plot_file = output_folder / f"state_histograms_{model_type}_n{n_components}.svg"
    plt.savefig(plot_file, dpi=300, bbox_inches='tight')
    plt.close()


def create_distribution_violin_plots(distributions_df, output_folder, model_type, n_components, patient_col='patient'):
    """Create violin plots showing distribution of each state across patients."""
    print(f"  Creating violin plots...")
    
    if len(distributions_df) < 2:
        print(f"    Warning: Not enough samples ({len(distributions_df)}) for violin plots")
        return
    
    state_cols = [f'State_{i}' for i in range(n_components)]
    
    # Create figure with subplots for each state
    fig, axes = plt.subplots(1, n_components, figsize=(6*n_components, 6))
    if n_components == 1:
        axes = [axes]
    
    for i, state_col in enumerate(state_cols):
        ax = axes[i]
        
        # Violin plot
        sns.violinplot(data=distributions_df, x=patient_col, y=state_col, ax=ax, palette='Set2')
        
        # Add individual points
        sns.swarmplot(data=distributions_df, x=patient_col, y=state_col, ax=ax, 
                     color='black', alpha=0.5, size=4)
        
        ax.set_title(f'State {i} Distribution', fontsize=FONT_SIZES['label'], fontweight='bold')
        ax.set_xlabel('Patient', fontsize=FONT_SIZES['tick'])
        ax.set_ylabel('Proportion', fontsize=FONT_SIZES['tick'])
        ax.tick_params(axis='x', rotation=45)
        ax.grid(True, alpha=0.3, axis='y')
        
        # Add mean line
        means = distributions_df.groupby(patient_col)[state_col].mean()
        for j, (patient, mean_val) in enumerate(means.items()):
            ax.hlines(mean_val, j-0.3, j+0.3, colors='red', linestyles='--', linewidth=2)
    
    plt.suptitle(f'State Distribution Violin Plots\n{model_type} (n={n_components})', 
                fontsize=FONT_SIZES['subtitle'], fontweight='bold')
    plt.tight_layout()
    
    # Save plot
    plot_file = output_folder / f"violin_plots_{model_type}_n{n_components}.svg"
    plt.savefig(plot_file, dpi=300, bbox_inches='tight')
    plt.close()


def create_correlation_heatmap(distributions_df, output_folder, model_type, n_components, patient_col='patient'):
    """Create correlation heatmap and analysis between states and patients."""
    print(f"  Creating correlation heatmap...")
    
    if len(distributions_df) < 2:
        print(f"    Warning: Not enough samples ({len(distributions_df)}) for correlation analysis")
        return
    
    state_cols = [f'State_{i}' for i in range(n_components)]
    
    # Create figure with multiple subplots
    fig = plt.figure(figsize=(18, 6))
    
    # 1. State correlation matrix
    ax1 = plt.subplot(1, 3, 1)
    state_corr = distributions_df[state_cols].corr()
    sns.heatmap(state_corr, annot=True, fmt='.3f', cmap='coolwarm', center=0,
               square=True, linewidths=1, cbar_kws={"shrink": 0.8}, ax=ax1)
    ax1.set_title('State Correlation Matrix', fontsize=FONT_SIZES['label'], fontweight='bold')
    
    # 2. Patient-wise mean state heatmap
    ax2 = plt.subplot(1, 3, 2)
    patient_means = distributions_df.groupby(patient_col)[state_cols].mean()
    sns.heatmap(patient_means.T, annot=True, fmt='.3f', cmap='YlOrRd',
               square=False, linewidths=1, cbar_kws={"shrink": 0.8}, ax=ax2)
    ax2.set_title('Mean State Proportions by Patient', fontsize=FONT_SIZES['label'], fontweight='bold')
    ax2.set_ylabel('State', fontsize=FONT_SIZES['tick'])
    ax2.set_xlabel('Patient', fontsize=FONT_SIZES['tick'])
    
    # 3. Patient-wise standard deviation heatmap
    ax3 = plt.subplot(1, 3, 3)
    patient_stds = distributions_df.groupby(patient_col)[state_cols].std()
    sns.heatmap(patient_stds.T, annot=True, fmt='.3f', cmap='viridis',
               square=False, linewidths=1, cbar_kws={"shrink": 0.8}, ax=ax3)
    ax3.set_title('State Proportion Std Dev by Patient', fontsize=FONT_SIZES['label'], fontweight='bold')
    ax3.set_ylabel('State', fontsize=FONT_SIZES['tick'])
    ax3.set_xlabel('Patient', fontsize=FONT_SIZES['tick'])
    
    plt.suptitle(f'Correlation and Patient Analysis\n{model_type} (n={n_components})', 
                fontsize=FONT_SIZES['subtitle'], fontweight='bold')
    plt.tight_layout()
    
    # Save plot
    plot_file = output_folder / f"correlation_heatmap_{model_type}_n{n_components}.svg"
    plt.savefig(plot_file, dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"  Saved correlation heatmap: {plot_file.name}")
    
    # Save correlation matrices to CSV
    corr_file = output_folder / f"state_correlations_{model_type}_n{n_components}.csv"
    state_corr.to_csv(corr_file)
    
    patient_stats_file = output_folder / f"patient_statistics_detailed_{model_type}_n{n_components}.csv"
    patient_stats = pd.concat([patient_means, patient_stds], axis=1, 
                             keys=['mean', 'std'])
    patient_stats.to_csv(patient_stats_file)


def create_hierarchical_dendrogram(distributions_df, output_folder, model_type, n_components, patient_col='patient'):
    """Create hierarchical clustering dendrogram for CSV files."""
    
    state_cols = [f'State_{i}' for i in range(n_components)]
    X = distributions_df[state_cols].values
    
    # Create figure
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(18, 6))
    
    # 1. Dendrogram colored by distance
    linkage_matrix = linkage(X, method='ward')
    dendrogram(linkage_matrix, ax=ax1, orientation='top', 
              labels=distributions_df.index.tolist(),
              leaf_font_size=8, color_threshold=0.7*max(linkage_matrix[:,2]))
    ax1.set_title('Hierarchical Clustering Dendrogram', fontsize=FONT_SIZES['label'], fontweight='bold')
    ax1.set_xlabel('Sample Index', fontsize=FONT_SIZES['tick'])
    ax1.set_ylabel('Distance', fontsize=FONT_SIZES['tick'])
    ax1.tick_params(axis='x', rotation=90)
    
    # 2. Colored by patient
    patients = distributions_df[patient_col]
    patient_colors = {patient: plt.cm.tab10(i/len(patients.unique())) 
                     for i, patient in enumerate(patients.unique())}
    
    # Create custom dendrogram with patient colors
    dend = dendrogram(linkage_matrix, ax=ax2, orientation='top',
                     labels=distributions_df.index.tolist(),
                     leaf_font_size=8, no_plot=True)
    
    # Plot with patient colors
    dendrogram(linkage_matrix, ax=ax2, orientation='top',
              labels=distributions_df.index.tolist(),
              leaf_font_size=8,
              link_color_func=lambda x: 'black')
    
    # Color the labels by patient
    xlbls = ax2.get_xmajorticklabels()
    for lbl in xlbls:
        idx = int(lbl.get_text()) if lbl.get_text().isdigit() else 0
        if idx < len(patients):
            patient = patients.iloc[idx]
            lbl.set_color(patient_colors.get(patient, 'black'))
    
    ax2.set_title('Dendrogram Colored by Patient', fontsize=FONT_SIZES['label'], fontweight='bold')
    ax2.set_xlabel('Sample Index (colored by patient)', fontsize=FONT_SIZES['tick'])
    ax2.set_ylabel('Distance', fontsize=FONT_SIZES['tick'])
    ax2.tick_params(axis='x', rotation=90)
    
    # Add legend for patients
    from matplotlib.patches import Patch
    legend_elements = [Patch(facecolor=color, label=patient) 
                      for patient, color in patient_colors.items()]
    ax2.legend(handles=legend_elements, loc='upper right', fontsize=FONT_SIZES['annotation'])
    
    plt.suptitle(f'Hierarchical Clustering Analysis\n{model_type} (n={n_components})', 
                fontsize=FONT_SIZES['subtitle'], fontweight='bold')
    plt.tight_layout()
    
    # Save plot
    plot_file = output_folder / f"dendrogram_{model_type}_n{n_components}.svg"
    plt.savefig(plot_file, dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"  Saved dendrogram: {plot_file.name}")
    
    # Cut dendrogram at fixed distance of 0.5
    distance_threshold = 0.5
    clusters = fcluster(linkage_matrix, distance_threshold, criterion='distance')
    n_clusters = len(np.unique(clusters))
    
    print(f"  Cutting dendrogram at distance {distance_threshold}")
    print(f"  Number of clusters formed: {n_clusters}")
    
    # Save cluster assignments
    distributions_df_copy = distributions_df.copy()
    distributions_df_copy['hierarchical_cluster'] = clusters
    
    cluster_file = output_folder / f"hierarchical_clusters_{model_type}_n{n_components}.csv"
    distributions_df_copy.to_csv(cluster_file)
    
    # Create scatter plots colored by clusters
    create_cluster_scatter_plots(distributions_df, clusters, output_folder, model_type, n_components, patient_col)
    
    return clusters


def create_cluster_scatter_plots(distributions_df, clusters, output_folder, model_type, n_components, patient_col='patient'):
    """Create scatter plots showing dendrogram clusters with colors."""
    print(f"  Creating cluster scatter plots...")
    
    state_cols = [f'State_{i}' for i in range(n_components)]
    X = distributions_df[state_cols].values
    
    n_clusters = len(np.unique(clusters))
    
    if n_components == 3:
        # For 3 states, create 3D scatter plot
        fig = plt.figure(figsize=(16, 6))
        
        # 3D plot colored by clusters
        ax1 = fig.add_subplot(1, 2, 1, projection='3d')
        scatter = ax1.scatter(X[:, 0], X[:, 1], X[:, 2], 
                             c=clusters, cmap='tab10', s=150, 
                             alpha=0.7, edgecolors='black', linewidths=2)
        ax1.set_xlabel('State 0 Proportion', fontsize=FONT_SIZES['label'])
        ax1.set_ylabel('State 1 Proportion', fontsize=FONT_SIZES['label'])
        ax1.set_zlabel('State 2 Proportion', fontsize=FONT_SIZES['label'])
        ax1.set_title(f'Hierarchical Clusters (3D)\n{n_clusters} clusters identified', 
                     fontsize=FONT_SIZES['label'], fontweight='bold')
        plt.colorbar(scatter, ax=ax1, label='Cluster', shrink=0.6)
        
        # 2D plot (PCA) colored by clusters
        ax2 = fig.add_subplot(1, 2, 2)
        if X.shape[0] > 1 and X.shape[1] > 1:
            try:
                pca = PCA(n_components=2)
                X_pca = pca.fit_transform(X)
                scatter2 = ax2.scatter(X_pca[:, 0], X_pca[:, 1], 
                                      c=clusters, cmap='tab10', s=150,
                                      alpha=0.7, edgecolors='black', linewidths=2)
                ax2.set_xlabel(f'PC1 ({pca.explained_variance_ratio_[0]*100:.1f}%)', fontsize=FONT_SIZES['label'])
                ax2.set_ylabel(f'PC2 ({pca.explained_variance_ratio_[1]*100:.1f}%)', fontsize=FONT_SIZES['label'])
                ax2.set_title(f'Hierarchical Clusters (PCA 2D)\n{n_clusters} clusters', 
                            fontsize=FONT_SIZES['label'], fontweight='bold')
                plt.colorbar(scatter2, ax=ax2, label='Cluster')
                ax2.grid(True, alpha=0.3)
            except Exception as e:
                ax2.text(0.5, 0.5, f'PCA failed:\n{str(e)[:50]}', 
                        ha='center', va='center', transform=ax2.transAxes)
        
    else:
        # For other numbers of states, create pairwise scatter plots
        n_plots = min(n_components, 3)  # Show at most 3 pairwise plots
        fig, axes = plt.subplots(1, n_plots, figsize=(6*n_plots, 6))
        if n_plots == 1:
            axes = [axes]
        
        plot_idx = 0
        for i in range(n_components):
            for j in range(i+1, n_components):
                if plot_idx >= n_plots:
                    break
                ax = axes[plot_idx]
                scatter = ax.scatter(X[:, i], X[:, j], 
                                   c=clusters, cmap='tab10', s=100,
                                   alpha=0.7, edgecolors='black', linewidths=1.5)
                ax.set_xlabel(f'State {i} Proportion', fontsize=FONT_SIZES['label'])
                ax.set_ylabel(f'State {j} Proportion', fontsize=FONT_SIZES['label'])
                ax.set_title(f'Hierarchical Clusters\nState {i} vs State {j}', 
                           fontsize=FONT_SIZES['label'], fontweight='bold')
                plt.colorbar(scatter, ax=ax, label='Cluster')
                ax.grid(True, alpha=0.3)
                plot_idx += 1
                if plot_idx >= n_plots:
                    break
    
    plt.suptitle(f'Hierarchical Clustering Results\n{model_type.replace("_", " ").title()} (n={n_components})', 
                fontsize=FONT_SIZES['subtitle'], fontweight='bold', y=1.02)
    plt.tight_layout()
    
    # Save plot
    plot_file = output_folder / f"cluster_scatter_{model_type}_n{n_components}.svg"
    plt.savefig(plot_file, dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"    Saved cluster scatter plots: {plot_file.name}")
    
    # Create cluster summary
    create_cluster_summary(distributions_df, clusters, output_folder, model_type, n_components, patient_col)


def create_cluster_summary(distributions_df, clusters, output_folder, model_type, n_components, patient_col='patient'):
    """Create summary statistics for each cluster."""
    print(f"  Creating cluster summary...")
    
    state_cols = [f'State_{i}' for i in range(n_components)]
    
    # Add cluster labels to dataframe
    df_with_clusters = distributions_df.copy()
    df_with_clusters['cluster'] = clusters
    
    # Calculate cluster statistics
    cluster_summary = []
    for cluster_id in sorted(df_with_clusters['cluster'].unique()):
        cluster_data = df_with_clusters[df_with_clusters['cluster'] == cluster_id]
        
        summary = {
            'cluster': cluster_id,
            'n_samples': len(cluster_data),
            'patients': ', '.join(cluster_data[patient_col].unique())
        }
        
        # Add mean and std for each state
        for state_col in state_cols:
            summary[f'{state_col}_mean'] = cluster_data[state_col].mean()
            summary[f'{state_col}_std'] = cluster_data[state_col].std()
        
        cluster_summary.append(summary)
    
    # Save to CSV
    summary_df = pd.DataFrame(cluster_summary)
    summary_file = output_folder / f"cluster_summary_{model_type}_n{n_components}.csv"
    summary_df.to_csv(summary_file, index=False)
    
    print(f"    Saved cluster summary: {summary_file.name}")
    
    # Print summary to console
    print(f"\n    Cluster Summary:")
    for _, row in summary_df.iterrows():
        print(f"      Cluster {int(row['cluster'])}: {int(row['n_samples'])} samples")
        print(f"        Patients: {row['patients']}")
        state_means = [f"State {i}: {row[f'State_{i}_mean']:.3f}" for i in range(n_components)]
        print(f"        Mean proportions: {', '.join(state_means)}")


def create_statistical_tests_report(distributions_df, output_folder, model_type, n_components, patient_col='patient'):
    """Perform statistical tests comparing states across patients."""
    
    state_cols = [f'State_{i}' for i in range(n_components)]
    patients = distributions_df[patient_col].unique()
    
    # Store results
    statistical_results = []
    
    for state_col in state_cols:
        state_idx = int(state_col.split('_')[1])
        
        # Prepare data for each patient
        patient_data = [distributions_df[distributions_df[patient_col] == patient][state_col].values 
                       for patient in patients]
        
        # Perform Kruskal-Wallis test (non-parametric ANOVA)
        if len(patient_data) > 1 and all(len(d) > 0 for d in patient_data):
            h_stat, p_value_kw = stats.kruskal(*patient_data)
            
            result = {
                'state': state_idx,
                'test': 'Kruskal-Wallis',
                'statistic': h_stat,
                'p_value': p_value_kw,
                'significant': p_value_kw < 0.05,
                'interpretation': 'Significant difference' if p_value_kw < 0.05 else 'No significant difference'
            }
            statistical_results.append(result)
            
            # If significant, perform pairwise Mann-Whitney U tests
            if p_value_kw < 0.05 and len(patients) > 2:
                for i in range(len(patients)):
                    for j in range(i+1, len(patients)):
                        u_stat, p_value_mw = stats.mannwhitneyu(patient_data[i], patient_data[j])
                        
                        result_pairwise = {
                            'state': state_idx,
                            'test': f'Mann-Whitney: {patients[i]} vs {patients[j]}',
                            'statistic': u_stat,
                            'p_value': p_value_mw,
                            'significant': p_value_mw < 0.05,
                            'interpretation': 'Significant difference' if p_value_mw < 0.05 else 'No significant difference'
                        }
                        statistical_results.append(result_pairwise)
    
    # Create DataFrame and save
    stats_df = pd.DataFrame(statistical_results)
    stats_file = output_folder / f"statistical_tests_{model_type}_n{n_components}.csv"
    stats_df.to_csv(stats_file, index=False)
    
    # Create summary visualization
    fig, ax = plt.subplots(figsize=(12, 6))
    
    # Filter for Kruskal-Wallis results
    kw_results = stats_df[stats_df['test'] == 'Kruskal-Wallis']
    
    if not kw_results.empty:
        x_pos = np.arange(len(kw_results))
        colors = ['red' if sig else 'gray' for sig in kw_results['significant']]
        
        bars = ax.bar(x_pos, -np.log10(kw_results['p_value']), color=colors, alpha=0.7, edgecolor='black')
        ax.axhline(-np.log10(0.05), color='red', linestyle='--', linewidth=2, label='p=0.05 threshold')
        
        ax.set_xlabel('State', fontsize=FONT_SIZES['label'])
        ax.set_ylabel('-log10(p-value)', fontsize=FONT_SIZES['label'])
        ax.set_title(f'Statistical Significance Tests (Kruskal-Wallis)\n{model_type} (n={n_components})', 
                    fontsize=FONT_SIZES['subtitle'], fontweight='bold')
        ax.set_xticks(x_pos)
        ax.set_xticklabels([f'State {s}' for s in kw_results['state']])
        ax.legend()
        ax.grid(True, alpha=0.3, axis='y')
        
        # Add p-value labels
        for i, (bar, p_val) in enumerate(zip(bars, kw_results['p_value'])):
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height,
                   f'p={p_val:.4f}', ha='center', va='bottom', fontsize=FONT_SIZES['annotation'])
    
    plt.tight_layout()
    
    # Save plot
    plot_file = output_folder / f"statistical_tests_plot_{model_type}_n{n_components}.svg"
    plt.savefig(plot_file, dpi=300, bbox_inches='tight')
    plt.close()
    
    return stats_df


def create_kde_distribution_plots(distributions_df, output_folder, model_type, n_components, patient_col='patient'):
    """Create KDE (kernel density estimation) plots for state distributions."""
    
    state_cols = [f'State_{i}' for i in range(n_components)]
    patients = distributions_df[patient_col].unique()
    
    # Create figure with subplots for each state
    fig, axes = plt.subplots(n_components, 1, figsize=(12, 4*n_components))
    if n_components == 1:
        axes = [axes]
    
    for i, state_col in enumerate(state_cols):
        ax = axes[i]
        
        # Plot KDE for each patient
        for patient in patients:
            patient_data = distributions_df[distributions_df[patient_col] == patient][state_col]
            if len(patient_data) > 1:  # Need at least 2 points for KDE
                patient_data.plot.kde(ax=ax, label=patient, linewidth=2)
        
        ax.set_xlabel('Proportion', fontsize=FONT_SIZES['tick'])
        ax.set_ylabel('Density', fontsize=FONT_SIZES['tick'])
        ax.set_title(f'State {i} Distribution (KDE)', fontsize=FONT_SIZES['label'], fontweight='bold')
        ax.legend(loc='best')
        ax.grid(True, alpha=0.3)
    
    plt.suptitle(f'Kernel Density Estimation Plots\n{model_type} (n={n_components})', 
                fontsize=FONT_SIZES['subtitle'], fontweight='bold')
    plt.tight_layout()
    
    # Save plot
    plot_file = output_folder / f"kde_plots_{model_type}_n{n_components}.svg"
    plt.savefig(plot_file, dpi=300, bbox_inches='tight')
    plt.close()


def create_track_count_visualizations(distributions_df, output_folder, model_type, n_components):
    """Create visualizations showing relationship between track counts and state distributions."""
    print(f"    Creating track count visualizations...")
    
    # Check if we have the required columns
    if 'n_tracks' not in distributions_df.columns:
        print("      Warning: No n_tracks column found, skipping track count visualizations")
        return
    
    # Validate data
    if len(distributions_df) < 2:
        print("      Warning: Not enough data points for track count visualizations")
        return
    
    # 1. Scatter plot: State distributions vs track count (bubble size by total_points)
    n_rows = (n_components + 2) // 3
    fig, axes = plt.subplots(n_rows, 3, figsize=(18, 5*n_rows))
    if n_rows == 1:
        axes = axes.reshape(1, -1)
    
    patient_col = 'patient' if 'patient' in distributions_df.columns else None
    patients = distributions_df[patient_col].unique() if patient_col else ['all']
    colors = plt.cm.tab10(np.linspace(0, 1, len(patients)))
    patient_colors = dict(zip(patients, colors))
    
    for i in range(n_components):
        row, col = i // 3, i % 3
        ax = axes[row, col]
        
        state_col = f'State_{i}'
        
        # Create scatter plot
        for patient in patients:
            if patient_col:
                mask = distributions_df[patient_col] == patient
                subset = distributions_df[mask]
            else:
                subset = distributions_df
            
            # Use total_points for size if available
            sizes = subset['total_points'] / 10 if 'total_points' in subset.columns else 50
            
            ax.scatter(subset['n_tracks'], subset[state_col], 
                      s=sizes, alpha=0.6, label=patient,
                      color=patient_colors[patient], edgecolors='black', linewidth=0.5)
        
        # Calculate correlation
        corr, p_value = stats.pearsonr(distributions_df['n_tracks'], distributions_df[state_col])
        
        ax.set_xlabel('Number of Tracks', fontsize=FONT_SIZES['tick'])
        ax.set_ylabel(f'State {i} Proportion', fontsize=FONT_SIZES['tick'])
        ax.set_title(f'State {i} vs Track Count\n(r={corr:.3f}, p={p_value:.3e})', 
                    fontsize=FONT_SIZES['label'], fontweight='bold')
        ax.legend(loc='best', fontsize=FONT_SIZES['annotation'])
        ax.grid(True, alpha=0.3)
        
        # Add trendline
        z = np.polyfit(distributions_df['n_tracks'], distributions_df[state_col], 1)
        p = np.poly1d(z)
        x_trend = np.linspace(distributions_df['n_tracks'].min(), distributions_df['n_tracks'].max(), 100)
        ax.plot(x_trend, p(x_trend), "r--", alpha=0.5, linewidth=2, label='Trend')
    
    # Hide extra subplots
    for i in range(n_components, n_rows * 3):
        row, col = i // 3, i % 3
        axes[row, col].axis('off')
    
    plt.suptitle(f'State Distributions vs Track Count\n{model_type} (n={n_components})\n(Bubble size = total points)', 
                fontsize=FONT_SIZES['subtitle'], fontweight='bold')
    plt.tight_layout()
    
    # Save plot
    plot_file = output_folder / f"track_count_vs_states_{model_type}_n{n_components}.svg"
    plt.savefig(plot_file, dpi=300, bbox_inches='tight')
    plt.close()
    
    # 2. Bar plot: Average state point counts by patient
    if patient_col and 'total_points' in distributions_df.columns:
        fig, ax = plt.subplots(figsize=(12, 6))
        
        # Calculate mean state point counts per patient
        state_point_cols = [f'State_{i}_points' for i in range(n_components)]
        if all(col in distributions_df.columns for col in state_point_cols):
            x = np.arange(len(patients))
            width = 0.8 / n_components
            
            for i in range(n_components):
                means = [distributions_df[distributions_df[patient_col] == p][f'State_{i}_points'].mean() 
                        for p in patients]
                stds = [distributions_df[distributions_df[patient_col] == p][f'State_{i}_points'].std() 
                       for p in patients]
                
                offset = (i - n_components/2 + 0.5) * width
                ax.bar(x + offset, means, width, yerr=stds, label=f'State {i}',
                      alpha=0.7, capsize=3, edgecolor='black', linewidth=0.5)
            
            ax.set_xlabel('Patient', fontsize=FONT_SIZES['label'], fontweight='bold')
            ax.set_ylabel('Mean Number of Points', fontsize=FONT_SIZES['label'], fontweight='bold')
            ax.set_title(f'Average State Point Counts by Patient\n{model_type} (n={n_components})', 
                        fontsize=FONT_SIZES['subtitle'], fontweight='bold')
            ax.set_xticks(x)
            ax.set_xticklabels(patients, rotation=45, ha='right')
            ax.legend(loc='best')
            ax.grid(True, alpha=0.3, axis='y')
            
            plt.tight_layout()
            
            # Save plot
            plot_file = output_folder / f"state_point_counts_by_patient_{model_type}_n{n_components}.svg"
            plt.savefig(plot_file, dpi=300, bbox_inches='tight')
            plt.close()
    
    # 3. Heatmap: Total points per state across all CSVs
    if all(f'State_{i}_points' in distributions_df.columns for i in range(n_components)):
        fig, ax = plt.subplots(figsize=(14, max(8, len(distributions_df)*0.3)))
        
        # Create matrix of state point counts
        state_points_matrix = distributions_df[[f'State_{i}_points' for i in range(n_components)]].values
        
        # Create heatmap
        im = ax.imshow(state_points_matrix, aspect='auto', cmap='YlOrRd', interpolation='nearest')
        
        ax.set_xlabel('State', fontsize=FONT_SIZES['label'], fontweight='bold')
        ax.set_ylabel('CSV File Index', fontsize=FONT_SIZES['label'], fontweight='bold')
        ax.set_title(f'State Point Counts Heatmap\n{model_type} (n={n_components})', 
                    fontsize=FONT_SIZES['subtitle'], fontweight='bold')
        ax.set_xticks(np.arange(n_components))
        ax.set_xticklabels([f'State {i}' for i in range(n_components)])
        
        # Add colorbar
        cbar = plt.colorbar(im, ax=ax)
        cbar.set_label('Number of Points', rotation=270, labelpad=20, fontsize=FONT_SIZES['label'])
        
        plt.tight_layout()
        
        # Save plot
        plot_file = output_folder / f"state_points_heatmap_{model_type}_n{n_components}.svg"
        plt.savefig(plot_file, dpi=300, bbox_inches='tight')
        plt.close()


def create_total_points_visualizations(distributions_df, output_folder, model_type, n_components):
    """Create visualizations focusing on total point counts and their relationship to distributions."""
    print(f"    Creating total points visualizations...")
    
    # Check if we have the required column
    if 'total_points' not in distributions_df.columns:
        print("      Warning: No total_points column found, skipping total points visualizations")
        return
    
    # Validate data
    if len(distributions_df) < 2:
        print("      Warning: Not enough data points for total points visualizations")
        return
    
    patient_col = 'patient' if 'patient' in distributions_df.columns else None
    
    # 1. Distribution of total points per CSV
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    
    # Histogram
    ax = axes[0, 0]
    ax.hist(distributions_df['total_points'], bins=30, alpha=0.7, color='steelblue', edgecolor='black')
    ax.set_xlabel('Total Points', fontsize=FONT_SIZES['label'])
    ax.set_ylabel('Frequency', fontsize=FONT_SIZES['label'])
    ax.set_title('Distribution of Total Points per CSV', fontsize=FONT_SIZES['label'], fontweight='bold')
    ax.grid(True, alpha=0.3)
    
    # Box plot by patient
    ax = axes[0, 1]
    if patient_col:
        patients = distributions_df[patient_col].unique()
        data_by_patient = [distributions_df[distributions_df[patient_col] == p]['total_points'].values 
                          for p in patients]
        bp = ax.boxplot(data_by_patient, labels=patients, patch_artist=True)
        for patch in bp['boxes']:
            patch.set_facecolor('lightblue')
            patch.set_alpha(0.7)
        ax.set_xlabel('Patient', fontsize=FONT_SIZES['label'])
        ax.set_ylabel('Total Points', fontsize=FONT_SIZES['label'])
        ax.set_title('Total Points by Patient', fontsize=FONT_SIZES['label'], fontweight='bold')
        ax.tick_params(axis='x', rotation=45)
        ax.grid(True, alpha=0.3, axis='y')
    else:
        ax.text(0.5, 0.5, 'No patient grouping available', 
               ha='center', va='center', transform=ax.transAxes)
        ax.axis('off')
    
    # Scatter: Total points vs number of tracks
    ax = axes[1, 0]
    if 'n_tracks' in distributions_df.columns:
        if patient_col:
            patients = distributions_df[patient_col].unique()
            colors = plt.cm.tab10(np.linspace(0, 1, len(patients)))
            for patient, color in zip(patients, colors):
                mask = distributions_df[patient_col] == patient
                subset = distributions_df[mask]
                ax.scatter(subset['n_tracks'], subset['total_points'], 
                          alpha=0.6, label=patient, color=color, s=50, edgecolors='black', linewidth=0.5)
            ax.legend(loc='best', fontsize=FONT_SIZES['annotation'])
        else:
            ax.scatter(distributions_df['n_tracks'], distributions_df['total_points'], 
                      alpha=0.6, color='steelblue', s=50, edgecolors='black', linewidth=0.5)
        
        # Calculate correlation
        corr, p_value = stats.pearsonr(distributions_df['n_tracks'], distributions_df['total_points'])
        
        ax.set_xlabel('Number of Tracks', fontsize=FONT_SIZES['label'])
        ax.set_ylabel('Total Points', fontsize=FONT_SIZES['label'])
        ax.set_title(f'Total Points vs Track Count\n(r={corr:.3f}, p={p_value:.3e})', 
                    fontsize=FONT_SIZES['label'], fontweight='bold')
        ax.grid(True, alpha=0.3)
        
        # Add trendline
        z = np.polyfit(distributions_df['n_tracks'], distributions_df['total_points'], 1)
        p_poly = np.poly1d(z)
        x_trend = np.linspace(distributions_df['n_tracks'].min(), distributions_df['n_tracks'].max(), 100)
        ax.plot(x_trend, p_poly(x_trend), "r--", alpha=0.5, linewidth=2)
    else:
        ax.text(0.5, 0.5, 'No n_tracks data available', 
               ha='center', va='center', transform=ax.transAxes)
        ax.axis('off')
    
    # Summary statistics table
    ax = axes[1, 1]
    ax.axis('off')
    
    stats_text = "Summary Statistics:\n\n"
    stats_text += f"Total CSVs: {len(distributions_df)}\n"
    stats_text += f"Mean points per CSV: {distributions_df['total_points'].mean():.1f}\n"
    stats_text += f"Median points per CSV: {distributions_df['total_points'].median():.1f}\n"
    stats_text += f"Std dev: {distributions_df['total_points'].std():.1f}\n"
    stats_text += f"Min points: {distributions_df['total_points'].min():.0f}\n"
    stats_text += f"Max points: {distributions_df['total_points'].max():.0f}\n"
    
    if 'n_tracks' in distributions_df.columns:
        stats_text += f"\nMean tracks per CSV: {distributions_df['n_tracks'].mean():.1f}\n"
        stats_text += f"Mean points per track: {(distributions_df['total_points'].sum() / distributions_df['n_tracks'].sum()):.1f}\n"
    
    if patient_col:
        stats_text += f"\nNumber of patients: {len(distributions_df[patient_col].unique())}\n"
    
    ax.text(0.1, 0.9, stats_text, transform=ax.transAxes, 
           fontsize=FONT_SIZES['tick'], verticalalignment='top', fontfamily='monospace',
           bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.3))
    
    plt.suptitle(f'Total Points Analysis\n{model_type} (n={n_components})', 
                fontsize=FONT_SIZES['subtitle'], fontweight='bold')
    plt.tight_layout()
    
    # Save plot
    plot_file = output_folder / f"total_points_analysis_{model_type}_n{n_components}.svg"
    plt.savefig(plot_file, dpi=300, bbox_inches='tight')
    plt.close()


def analyze_per_csv_file(input_folder, dataset_pattern, model_folder, output_folder, cache, model_types, component_configs, framerate=33.3):
    """Analyze state distributions per CSV file and compare between patients.
    
    Memory-efficient version that processes CSV files in batches and doesn't store
    all sequences in memory at once.
    """
    # Handle both parameter names for backward compatibility (pattern vs dataset_pattern)
    # If called with 'pattern' keyword argument, it will work through **kwargs
    
    # Skip if configured to skip per-CSV analysis
    if SKIP_PER_CSV_ANALYSIS:
        print(f"\n{'='*80}")
        print("SKIPPING PER-CSV FILE ANALYSIS (SKIP_PER_CSV_ANALYSIS = True)")
        print(f"{'='*80}")
        return {}
    
    print(f"\n{'='*80}")
    print("ANALYZING PER CSV FILE - PLEURAL SAMPLES (MEMORY-EFFICIENT MODE)")
    print(f"{'='*80}")
    
    # Find all CSV files matching the pattern
    csv_files = list(input_folder.glob(dataset_pattern))
    csv_files = [f for f in csv_files if 'Track_Info' not in f.name]
    if '_split' not in dataset_pattern:
        csv_files = [f for f in csv_files if '_split' not in f.name]
    
    print(f"Found {len(csv_files)} CSV files")
    
    if not csv_files:
        print("No CSV files found!")
        return
    
    # Group CSV files by patient (parent folder name)
    csv_by_patient = {}
    for csv_file in csv_files:
        patient_name = csv_file.parent.name
        if patient_name not in csv_by_patient:
            csv_by_patient[patient_name] = []
        csv_by_patient[patient_name].append(csv_file)
    
    print(f"Grouped into {len(csv_by_patient)} patients:")
    for patient, files in csv_by_patient.items():
        print(f"  {patient}: {len(files)} CSV files")
    
    # Process each CSV file individually
    all_csv_results = {}
    accumulated_sequences = {}  # Cache for cross-dataset evaluation
    
    BATCH_SIZE = 50  # Process CSV files in batches to avoid memory buildup
    
    for patient_name, csv_files_list in csv_by_patient.items():
        print(f"\n{'-'*60}")
        print(f"PROCESSING PATIENT: {patient_name}")
        print(f"{'-'*60}")
        
        patient_results = {}
        
        # Initialize sequence accumulator for this patient
        accumulated_sequences[patient_name] = {
            'step_lengths': [],
            'diffusion_speeds': []
        }
        
        # Process in batches
        for batch_start in range(0, len(csv_files_list), BATCH_SIZE):
            batch_end = min(batch_start + BATCH_SIZE, len(csv_files_list))
            batch_files = csv_files_list[batch_start:batch_end]
            
            print(f"  Processing batch {batch_start//BATCH_SIZE + 1} ({batch_start+1}-{batch_end}/{len(csv_files_list)})")
            
            for csv_file in tqdm(batch_files, desc=f"Batch {batch_start//BATCH_SIZE + 1}", leave=False):
                csv_key = f"{patient_name}_{csv_file.stem}"
                
                try:
                    # Load tracks for this CSV file
                    tracks = process_csv_file_for_tracks(str(csv_file))
                    
                    if not tracks or len(tracks) == 0:
                        continue
                    
                    # Build sequences for this CSV file
                    step_length_sequences = build_step_length_sequences(tracks)
                    diffusion_speed_sequences = build_diffusion_speed_sequences(tracks, framerate=framerate)
                    
                    csv_sequences = {
                        'step_lengths': step_length_sequences,
                        'diffusion_speeds': diffusion_speed_sequences
                    }
                    
                    # Accumulate sequences (not storing in memory, just tracking for cache)
                    accumulated_sequences[patient_name]['step_lengths'].extend(step_length_sequences)
                    accumulated_sequences[patient_name]['diffusion_speeds'].extend(diffusion_speed_sequences)
                    
                    # Predict states for each model type and component config
                    csv_predictions = {}
                    
                    for model_type in model_types:
                        sequences = csv_sequences.get(model_type, [])
                        if not sequences:
                            continue
                            
                        for n_components in component_configs:
                            model_path = model_folder / f"hmm_pleural_samples_{model_type}_n{n_components}.json"
                            
                            if not model_path.exists():
                                continue
                            
                            # Load model (reused across files in batch)
                            model = load_hmm_model_json(str(model_path))
                            if model is None:
                                continue
                            
                            # Predict states
                            states = predict_states_for_sequences(sequences, model, model_type)
                            
                            if states:
                                key = f"{model_type}_n{n_components}"
                                csv_predictions[key] = states
                    
                    if csv_predictions:
                        # Calculate additional metrics per model/component
                        metrics = {}
                        for key, states in csv_predictions.items():
                            if states:
                                # Count total points
                                total_points = len(states)
                                # Count points per state
                                unique_states, counts = np.unique(states, return_counts=True)
                                state_counts = {int(s): int(c) for s, c in zip(unique_states, counts)}
                                
                                metrics[key] = {
                                    'total_points': total_points,
                                    'state_counts': state_counts,
                                    'n_sequences': len(csv_sequences.get(key.split('_n')[0], []))
                                }
                        
                        patient_results[csv_file.stem] = {
                            'predictions': csv_predictions,
                            'n_tracks': len(tracks),
                            'sequences': csv_sequences,  # Store briefly for analysis
                            'metrics': metrics
                        }
                    
                    # Free memory after processing
                    del tracks, step_length_sequences, diffusion_speed_sequences, csv_sequences
                    free_memory()
                    
                except Exception as e:
                    print(f"    Error processing {csv_file.name}: {str(e)[:50]}")
                    continue
            
            # Force garbage collection after each batch
            free_memory()
        
        if patient_results:
            all_csv_results[patient_name] = patient_results
    
    # Save accumulated sequences to cache for cross-dataset evaluation
    print(f"\n{'='*60}")
    print("SAVING SEQUENCES TO CACHE FOR CROSS-DATASET EVALUATION")
    print(f"{'='*60}")
    
    for dataset_name, seq_dict in accumulated_sequences.items():
        try:
            # Create the dataset sequences structure expected by cross-dataset evaluation
            dataset_sequences = {
                'step_lengths': seq_dict['step_lengths'],
                'diffusion_speeds': seq_dict['diffusion_speeds']
            }
            
            # Save to cache
            cache.save_sequences(dataset_name, dataset_sequences)
            print(f"✓ Saved {dataset_name} sequences:")
            print(f"  - Step length sequences: {len(seq_dict['step_lengths'])}")
            print(f"  - Diffusion speed sequences: {len(seq_dict['diffusion_speeds'])}")
        except Exception as e:
            print(f"⚠ Failed to save {dataset_name} sequences: {str(e)[:100]}")
    
    # Clear accumulated sequences to free memory
    del accumulated_sequences
    free_memory()
    
    print(f"{'='*60}\n")
    
    # Now create analysis and plots (with chunked processing for large datasets)
    create_per_csv_analysis(all_csv_results, output_folder, model_types, component_configs)
    
    return all_csv_results


def create_per_csv_analysis(all_csv_results, output_folder, model_types, component_configs):
    """Create analysis and plots for per-CSV file results with memory-efficient processing."""
    print(f"\n{'='*80}")
    if SKIP_ADVANCED_VISUALIZATIONS:
        print("CREATING PER-CSV ANALYSIS (SKIPPING ADVANCED VISUALIZATIONS)")
    else:
        print("CREATING PER-CSV ANALYSIS WITH ADVANCED VISUALIZATIONS (MEMORY-EFFICIENT)")
    print(f"{'='*80}")
    
    # Create output subfolder
    per_csv_folder = output_folder / "per_csv_analysis"
    per_csv_folder.mkdir(exist_ok=True)
    
    # Create subfolder for advanced visualizations (only if not skipped)
    advanced_viz_folder = None
    if not SKIP_ADVANCED_VISUALIZATIONS:
        advanced_viz_folder = per_csv_folder / "advanced_visualizations"
        advanced_viz_folder.mkdir(exist_ok=True)
    
    # Process each model type and component config separately to avoid memory buildup
    for model_type in model_types:
        for n_components in component_configs:
            key = f"{model_type}_n{n_components}"
            
            print(f"\n--- Processing {model_type} (n={n_components}) ---")
            
            # Collect data in sections to avoid loading everything at once
            distribution_data_list = []  # List of (patient, csv_name, distribution, metrics) tuples
            
            # First pass: collect all distributions without storing in memory
            for patient_name, patient_data in all_csv_results.items():
                for csv_name, csv_data in patient_data.items():
                    if key in csv_data['predictions']:
                        states = csv_data['predictions'][key]
                        
                        # Calculate state distribution
                        if isinstance(states, list) and len(states) > 0:
                            # Convert to numpy array if needed
                            all_states = np.array(states) if not isinstance(states, np.ndarray) else states
                            
                            # Calculate unique states and their counts
                            unique_states, counts = np.unique(all_states, return_counts=True)
                            distribution = counts / len(all_states)
                            
                            # Create full distribution array (pad with zeros if needed)
                            full_distribution = np.zeros(n_components)
                            for i, state in enumerate(unique_states):
                                if state < n_components:
                                    full_distribution[int(state)] = distribution[i]
                            
                            # Get metrics if available
                            metrics = {}
                            if 'metrics' in csv_data and key in csv_data['metrics']:
                                metrics = csv_data['metrics'][key]
                                total_points = metrics.get('total_points', len(states))
                                state_point_counts = metrics.get('state_counts', {})
                            else:
                                total_points = len(states)
                                state_point_counts = {int(s): int(c) for s, c in zip(unique_states, counts)}
                            
                            # Store as tuple (lightweight)
                            distribution_data_list.append({
                                'patient': patient_name,
                                'csv_name': csv_name,
                                'distribution': full_distribution,
                                'n_tracks': csv_data.get('n_tracks', 0),
                                'total_points': total_points,
                                'state_counts': state_point_counts
                            })
            
            if not distribution_data_list:
                print(f"  No data found for {model_type} n={n_components}")
                continue
            
            # Create DataFrame for analysis
            df_dist = pd.DataFrame({
                'csv_file': [d['csv_name'] for d in distribution_data_list],
                'patient': [d['patient'] for d in distribution_data_list],
                'n_tracks': [d['n_tracks'] for d in distribution_data_list],
                'total_points': [d['total_points'] for d in distribution_data_list]
            })
            
            # Add state columns
            distributions_array = np.array([d['distribution'] for d in distribution_data_list])
            for i in range(n_components):
                df_dist[f'State_{i}'] = distributions_array[:, i]
                df_dist[f'State_{i}_points'] = [d['state_counts'].get(i, 0) for d in distribution_data_list]
            
            # Save distributions to CSV
            dist_file = per_csv_folder / f"state_distributions_{model_type}_n{n_components}.csv"
            df_dist.to_csv(dist_file, index=False)
            print(f"  Saved distributions: {dist_file.name}")
            
            # ===== EXISTING BOX PLOT =====
            plt.figure(figsize=(12, 8))
            
            # Prepare data for box plot
            state_cols = [f'State_{i}' for i in range(n_components)]
            patient_data = {}
            for patient in df_dist['patient'].unique():
                patient_states = df_dist[df_dist['patient'] == patient][state_cols].values
                patient_data[patient] = patient_states.flatten()
            
            # Create box plot
            labels = list(patient_data.keys())
            data_to_plot = [patient_data[patient] for patient in labels]
            
            plt.boxplot(data_to_plot, labels=labels)
            plt.title(f'State Distribution Comparison - {model_type} (n={n_components})')
            plt.ylabel('State Proportion')
            plt.xlabel('Patient')
            plt.xticks(rotation=45)
            plt.grid(True, alpha=0.3)
            
            # Save plot
            plot_file = per_csv_folder / f"patient_comparison_{model_type}_n{n_components}.svg"
            plt.savefig(plot_file, dpi=300, bbox_inches='tight')
            plt.close()
            
            # Calculate and save statistics
            stats_data = []
            for patient in labels:
                patient_df = df_dist[df_dist['patient'] == patient]
                stats_row = {'patient': patient, 'n_csv_files': len(patient_df)}
                for i in range(n_components):
                    state_col = f'State_{i}'
                    stats_row[f'state_{i}_mean'] = patient_df[state_col].mean()
                    stats_row[f'state_{i}_std'] = patient_df[state_col].std()
                    stats_row[f'state_{i}_median'] = patient_df[state_col].median()
                stats_data.append(stats_row)
            
            stats_df = pd.DataFrame(stats_data)
            stats_file = per_csv_folder / f"patient_statistics_{model_type}_n{n_components}.csv"
            stats_df.to_csv(stats_file, index=False)
            
            print(f"  Created analysis for {model_type} (n={n_components}): {len(distribution_data_list)} CSV files")
            
            # ===== NEW ADVANCED ANALYSES (memory-efficient, skippable) =====
            if not SKIP_ADVANCED_VISUALIZATIONS:
                print(f"\n  Generating advanced visualizations for {model_type} (n={n_components})...")
                
                try:
                    # 1. Simple 3D plot with states as axes (for n=3)
                    create_3d_state_plot_simple(df_dist, advanced_viz_folder, model_type, n_components)
                except Exception as e:
                    print(f"    Warning: Simple 3D state plot failed: {str(e)[:100]}")
                
                try:
                    # 2. 3D clustering plot with multiple algorithms (for n=3)
                    create_3d_state_clustering_plot(df_dist, advanced_viz_folder, model_type, n_components)
                except Exception as e:
                    print(f"    Warning: 3D clustering plot failed: {str(e)[:100]}")
                
                try:
                    # 3. Ternary plot (for n=3)
                    create_ternary_plot(df_dist, advanced_viz_folder, model_type, n_components)
                except Exception as e:
                    print(f"    Warning: Ternary plot failed: {str(e)[:100]}")
                
                try:
                    # 4. Violin plots
                    create_distribution_violin_plots(df_dist, advanced_viz_folder, model_type, n_components)
                except Exception as e:
                    print(f"    Warning: Violin plots failed: {str(e)[:100]}")
                
                try:
                    # 5. Correlation heatmap
                    create_correlation_heatmap(df_dist, advanced_viz_folder, model_type, n_components)
                except Exception as e:
                    print(f"    Warning: Correlation heatmap failed: {str(e)[:100]}")
                
                try:
                    # 6. Hierarchical dendrogram
                    create_hierarchical_dendrogram(df_dist, advanced_viz_folder, model_type, n_components)
                except Exception as e:
                    print(f"    Warning: Hierarchical dendrogram failed: {str(e)[:100]}")
                
                try:
                    # 7. Statistical tests
                    create_statistical_tests_report(df_dist, advanced_viz_folder, model_type, n_components)
                except Exception as e:
                    print(f"    Warning: Statistical tests failed: {str(e)[:100]}")
                
                try:
                    # 8. KDE distribution plots
                    create_kde_distribution_plots(df_dist, advanced_viz_folder, model_type, n_components)
                except Exception as e:
                    print(f"    Warning: KDE plots failed: {str(e)[:100]}")
                
                try:
                    # 9. Track count visualizations
                    create_track_count_visualizations(df_dist, advanced_viz_folder, model_type, n_components)
                except Exception as e:
                    print(f"    Warning: Track count visualizations failed: {str(e)[:100]}")
            else:
                print(f"  Skipping advanced visualizations (SKIP_ADVANCED_VISUALIZATIONS = True)")
            
            try:
                # 10. Total points visualizations
                create_total_points_visualizations(df_dist, advanced_viz_folder, model_type, n_components)
            except Exception as e:
                print(f"    Warning: Total points visualizations failed: {str(e)[:100]}")
            
            # Free memory after processing this model/component combo
            del distribution_data_list, distributions_array, df_dist
            free_memory()
    
    print(f"\n{'='*80}")
    print(f"Per-CSV analysis completed!")
    print(f"  Basic results: {per_csv_folder}")
    print(f"  Advanced visualizations: {advanced_viz_folder}")
    print(f"{'='*80}")
    
    # Create paper-level barplots (process separately to minimize memory)
    try:
        create_paper_level_barplots(all_csv_results, per_csv_folder, model_types, component_configs)
    except Exception as e:
        print(f"Warning: paper-level barplots failed: {e}")


def collect_cached_predictions(cache, datasets, model_types, component_configs):
    """Collect all cached predictions efficiently."""
    print(f"\n{'='*60}")
    print("COLLECTING CACHED PREDICTIONS")
    print(f"{'='*60}")
    
    all_results = {}
    
    for model_type in model_types:
        for n_components in component_configs:
            key = f"{model_type}_n{n_components}"
            all_results[key] = {}
            
            for dataset in datasets:
                dataset_name = dataset['name']
                
                if cache.has_predictions(dataset_name, model_type, n_components):
                    print(f"Loading {dataset_name} - {model_type} n={n_components}...")
                    states = cache.load_predictions(dataset_name, model_type, n_components)
                    
                    if states:
                        all_results[key][dataset_name] = states
                        print(f"  Loaded {len(states)} state predictions")
                    else:
                        print(f"  Failed to load predictions")
                else:
                    print(f"No cached predictions for {dataset_name} - {model_type} n={n_components}")
            
         
    return all_results


def load_sequences_for_comparison(cache, dataset_name):
    """Load sequences for model comparison, using cache if available."""
    sequences = cache.load_sequences(dataset_name)
    if sequences is not None:
        return sequences
    
    print(f"No cached sequences found for {dataset_name}")
    return None


def create_leukemia_accuracy_aic_plot(cross_dataset_results, output_folder):
    """Create specialized paper-level barplot for Leukemia accuracy and AIC comparison.
    
    Shows n=3 vs n=4 model accuracy (0-100%) with AIC scores displayed.
    Only for Leukemia dataset, called "Leukemia" (not "Leukemia Split").
    
    Parameters
    ----------
    cross_dataset_results : dict
        Cross-dataset evaluation results with model metrics
    output_folder : Path
        Directory to save output plots
    """
    # Find Leukemia dataset (might be called Leukemia, Leukemia Split, etc.)
    leukemia_data = None
    for dataset_name, dataset_results in cross_dataset_results.items():
        if 'leukemia' in dataset_name.lower():
            leukemia_data = dataset_results
            break
    
    if leukemia_data is None:
        print("⚠ Leukemia dataset not found in cross_dataset_results, skipping specialized plot")
        return
    
    # Collect data for n=3 and n=4
    plot_data = []
    for model_type, model_results in leukemia_data.items():
        for n_components in [3, 4]:
            n_key = f'n{n_components}'
            if n_key not in model_results:
                continue
            
            model_data = model_results[n_key]
            criteria = model_data.get('cross_model_criteria', {})
            accuracy = model_data.get('accuracy_vs_ground_truth', np.nan)
            aic = criteria.get('aic', np.nan)
            
            plot_data.append({
                'model_type': model_type.replace('_', ' ').title(),
                'n_components': n_components,
                'accuracy_pct': accuracy * 100 if pd.notna(accuracy) else np.nan,
                'aic': aic,
                'accuracy': accuracy
            })
    
    if not plot_data:
        print("⚠ No n=3 or n=4 data for Leukemia, skipping specialized plot")
        return
    
    df = pd.DataFrame(plot_data)
    
    # Create figure
    fig, ax = plt.subplots(figsize=(10, 7))
    
    # Get unique models and n_components
    models = sorted(df['model_type'].unique())
    x_pos = np.arange(len(models) * 2)  # 2 positions per model (n=3, n=4)
    width = 0.35
    
    # Colors for n=3 and n=4
    colors_n3 = '#1f77b4'  # Blue for n=3
    colors_n4 = '#ff7f0e'  # Orange for n=4
    
    # Prepare data for plotting
    accuracies_n3 = []
    accuracies_n4 = []
    aics_n3 = []
    aics_n4 = []
    labels = []
    
    for model in models:
        model_data = df[df['model_type'] == model]
        
        # Get n=3 data
        n3_row = model_data[model_data['n_components'] == 3]
        if len(n3_row) > 0:
            accuracies_n3.append(n3_row.iloc[0]['accuracy_pct'])
            aics_n3.append(n3_row.iloc[0]['aic'])
        else:
            accuracies_n3.append(np.nan)
            aics_n3.append(np.nan)
        
        # Get n=4 data
        n4_row = model_data[model_data['n_components'] == 4]
        if len(n4_row) > 0:
            accuracies_n4.append(n4_row.iloc[0]['accuracy_pct'])
            aics_n4.append(n4_row.iloc[0]['aic'])
        else:
            accuracies_n4.append(np.nan)
            aics_n4.append(np.nan)
        
        labels.append(model)
    
    # Create bar positions
    x_n3 = np.arange(len(models)) * (width * 3)
    x_n4 = x_n3 + width
    
    # Plot bars for accuracies
    bars1 = ax.bar(x_n3, accuracies_n3, width, label='n=3 states', color=colors_n3, 
                   alpha=0.85, edgecolor='black', linewidth=1.5)
    bars2 = ax.bar(x_n4, accuracies_n4, width, label='n=4 states', color=colors_n4, 
                   alpha=0.85, edgecolor='black', linewidth=1.5)
    
    # Add value labels and AIC scores on bars
    for i, (bar1, bar2) in enumerate(zip(bars1, bars2)):
        # n=3 bar
        height1 = bar1.get_height()
        if pd.notna(height1):
            ax.text(bar1.get_x() + bar1.get_width()/2., height1 + 2,
                   f'{height1:.1f}%',
                   ha='center', va='bottom', fontsize=FONT_SIZES['tick'], fontweight='bold')
            if pd.notna(aics_n3[i]):
                ax.text(bar1.get_x() + bar1.get_width()/2., height1/2,
                       f'AIC: {aics_n3[i]:.0f}',
                       ha='center', va='center', fontsize=FONT_SIZES['annotation'], color='white', fontweight='bold',
                       bbox=dict(boxstyle='round,pad=0.3', facecolor='black', alpha=0.7))
        
        # n=4 bar
        height2 = bar2.get_height()
        if pd.notna(height2):
            ax.text(bar2.get_x() + bar2.get_width()/2., height2 + 2,
                   f'{height2:.1f}%',
                   ha='center', va='bottom', fontsize=FONT_SIZES['tick'], fontweight='bold')
            if pd.notna(aics_n4[i]):
                ax.text(bar2.get_x() + bar2.get_width()/2., height2/2,
                       f'AIC: {aics_n4[i]:.0f}',
                       ha='center', va='center', fontsize=FONT_SIZES['annotation'], color='white', fontweight='bold',
                       bbox=dict(boxstyle='round,pad=0.3', facecolor='black', alpha=0.7))
    
    # Customize plot
    ax.set_xlabel('Model Type', fontsize=FONT_SIZES['label'], fontweight='bold')
    ax.set_ylabel('Accuracy (%)', fontsize=FONT_SIZES['label'], fontweight='bold')
    ax.set_title('Leukemia: Model Accuracy Comparison (n=3 vs n=4)', 
                fontsize=FONT_SIZES['subtitle'], fontweight='bold', pad=20)
    ax.set_xticks(x_n3 + width/2)
    ax.set_xticklabels(labels, fontsize=FONT_SIZES['label'])
    ax.set_ylim([0, 110])
    ax.axhline(y=50, color='gray', linestyle='--', alpha=0.3, linewidth=1.5)
    ax.grid(True, alpha=0.2, axis='y', linestyle='-', linewidth=0.5)
    ax.legend(fontsize=FONT_SIZES['label'], loc='upper right', framealpha=0.95)
    
    # Add note about AIC values
    ax.text(0.02, 0.98, 'Lower AIC indicates better model fit',
           transform=ax.transAxes, fontsize=FONT_SIZES['annotation'], style='italic', color='gray',
           verticalalignment='top', bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.3))
    
    plt.tight_layout()
    
    # Save figure
    output_file = output_folder / 'leukemia_accuracy_aic_comparison.png'
    fig.savefig(output_file, dpi=300, bbox_inches='tight')
    print(f"✓ Saved: {output_file}")
    
    # Also save as SVG
    svg_file = output_folder / 'leukemia_accuracy_aic_comparison.svg'
    fig.savefig(svg_file, format='svg', bbox_inches='tight')
    print(f"✓ Saved: {svg_file}")
    
    plt.close(fig)
    
    # Print summary
    print("\nLEUKEMIA ACCURACY & AIC SUMMARY:")
    print("-" * 80)
    summary_data = []
    for model in models:
        model_df = df[df['model_type'] == model]
        n3_acc = model_df[model_df['n_components'] == 3]['accuracy_pct'].values
        n4_acc = model_df[model_df['n_components'] == 4]['accuracy_pct'].values
        n3_aic = model_df[model_df['n_components'] == 3]['aic'].values
        n4_aic = model_df[model_df['n_components'] == 4]['aic'].values
        
        summary_data.append({
            'Model': model,
            'n=3 Accuracy': f"{n3_acc[0]:.1f}%" if len(n3_acc) > 0 and pd.notna(n3_acc[0]) else "N/A",
            'n=3 AIC': f"{n3_aic[0]:.0f}" if len(n3_aic) > 0 and pd.notna(n3_aic[0]) else "N/A",
            'n=4 Accuracy': f"{n4_acc[0]:.1f}%" if len(n4_acc) > 0 and pd.notna(n4_acc[0]) else "N/A",
            'n=4 AIC': f"{n4_aic[0]:.0f}" if len(n4_aic) > 0 and pd.notna(n4_aic[0]) else "N/A"
        })
    
    summary_df = pd.DataFrame(summary_data)
    print(summary_df.to_string(index=False))


def create_paper_level_comparison_plots(cross_dataset_results, output_folder):
    """Create publication-quality comparison plots of model metrics.
    
    Parameters
    ----------
    cross_dataset_results : dict
        Cross-dataset evaluation results with model metrics
    output_folder : Path
        Directory to save output plots
    """
    print("\n" + "="*70)
    print("GENERATING PAPER-LEVEL COMPARISON PLOTS")
    print("="*70)
    
    # First create the specialized Leukemia accuracy plot
    create_leukemia_accuracy_aic_plot(cross_dataset_results, output_folder)
    
    # Prepare data from cross-dataset results
    plot_data = []
    for dataset_name, dataset_results in cross_dataset_results.items():
        for model_type, model_results in dataset_results.items():
            for n_components in [2, 3, 4, 5]:
                n_key = f'n{n_components}'
                if n_key not in model_results:
                    continue
                    
                model_data = model_results[n_key]
                criteria = model_data.get('cross_model_criteria', {})
                
                plot_data.append({
                    'Dataset': dataset_name,
                    'Model': model_type.replace('_', ' ').title(),
                    'n_components': n_components,
                    'aic': criteria.get('aic', np.nan),
                    'bic': criteria.get('bic', np.nan),
                    'log_likelihood': criteria.get('log_likelihood', np.nan),
                    'accuracy': model_data.get('accuracy_vs_ground_truth', np.nan),
                    'total_obs': model_data.get('total_observations', 0)
                })
    
    if not plot_data:
        print("❌ No data available for plots")
        return
    
    df = pd.DataFrame(plot_data)
    
    # Create figure with 4 subplots (2x2 grid)
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle('HMM Model Comparison Analysis', fontsize=FONT_SIZES['annotation'], fontweight='bold', y=1.00)
    
    # Color scheme for different models
    model_colors = {'Standard': '#1f77b4', 'Optimized': '#ff7f0e', 'Enhanced': '#2ca02c'}
    
    # Plot 1: AIC vs n_components
    ax = axes[0, 0]
    for model_name in df['Model'].unique():
        model_df = df[df['Model'] == model_name]
        model_df = model_df.sort_values('n_components')
        color = model_colors.get(model_name, '#1f77b4')
        ax.plot(model_df['n_components'], model_df['aic'], 'o-', 
               label=model_name, linewidth=2.5, markersize=8, color=color, alpha=0.8)
    
    ax.set_xlabel('Number of States', fontsize=FONT_SIZES['label'], fontweight='bold')
    ax.set_ylabel('AIC', fontsize=FONT_SIZES['label'], fontweight='bold')
    ax.set_title('(a) Model Selection: AIC', fontsize=FONT_SIZES['label'], fontweight='bold')
    ax.legend(fontsize=FONT_SIZES['tick'])
    ax.grid(True, alpha=0.3, linestyle='--')
    ax.set_xticks([2, 3, 4, 5])
    
    # Plot 2: BIC vs n_components
    ax = axes[0, 1]
    for model_name in df['Model'].unique():
        model_df = df[df['Model'] == model_name]
        model_df = model_df.sort_values('n_components')
        color = model_colors.get(model_name, '#1f77b4')
        ax.plot(model_df['n_components'], model_df['bic'], 's-', 
               label=model_name, linewidth=2.5, markersize=8, color=color, alpha=0.8)
    
    ax.set_xlabel('Number of States', fontsize=FONT_SIZES['label'], fontweight='bold')
    ax.set_ylabel('BIC', fontsize=FONT_SIZES['label'], fontweight='bold')
    ax.set_title('(b) Model Selection: BIC', fontsize=FONT_SIZES['label'], fontweight='bold')
    ax.legend(fontsize=FONT_SIZES['tick'])
    ax.grid(True, alpha=0.3, linestyle='--')
    ax.set_xticks([2, 3, 4, 5])
    
    # Plot 3: Log-Likelihood vs n_components
    ax = axes[1, 0]
    for model_name in df['Model'].unique():
        model_df = df[df['Model'] == model_name]
        model_df = model_df.sort_values('n_components')
        color = model_colors.get(model_name, '#1f77b4')
        ax.plot(model_df['n_components'], model_df['log_likelihood'], '^-', 
               label=model_name, linewidth=2.5, markersize=8, color=color, alpha=0.8)
    
    ax.set_xlabel('Number of States', fontsize=FONT_SIZES['label'], fontweight='bold')
    ax.set_ylabel('Log-Likelihood', fontsize=FONT_SIZES['label'], fontweight='bold')
    ax.set_title('(c) Model Fit: Log-Likelihood', fontsize=FONT_SIZES['label'], fontweight='bold')
    ax.legend(fontsize=FONT_SIZES['tick'])
    ax.grid(True, alpha=0.3, linestyle='--')
    ax.set_xticks([2, 3, 4, 5])
    
    # Plot 4: Accuracy vs n_components
    ax = axes[1, 1]
    valid_acc_df = df[df['accuracy'].notna()]
    if len(valid_acc_df) > 0:
        for model_name in valid_acc_df['Model'].unique():
            model_df = valid_acc_df[valid_acc_df['Model'] == model_name]
            model_df = model_df.sort_values('n_components')
            color = model_colors.get(model_name, '#1f77b4')
            ax.plot(model_df['n_components'], model_df['accuracy'], 'd-', 
                   label=model_name, linewidth=2.5, markersize=8, color=color, alpha=0.8)
        
        ax.set_ylabel('Prediction Accuracy', fontsize=FONT_SIZES['label'], fontweight='bold')
        ax.set_ylim([0, 1.05])
    else:
        ax.text(0.5, 0.5, 'No accuracy data available', ha='center', va='center',
               transform=ax.transAxes, fontsize=FONT_SIZES['label'], style='italic', color='gray')
    
    ax.set_xlabel('Number of States', fontsize=FONT_SIZES['label'], fontweight='bold')
    ax.set_title('(d) Model Performance: Accuracy', fontsize=FONT_SIZES['label'], fontweight='bold')
    ax.legend(fontsize=FONT_SIZES['tick'])
    ax.grid(True, alpha=0.3, linestyle='--')
    ax.set_xticks([2, 3, 4, 5])
    
    plt.tight_layout()
    
    # Save figure
    output_file = output_folder / 'paper_model_comparison.png'
    fig.savefig(output_file, dpi=300, bbox_inches='tight')
    print(f"✓ Saved: {output_file}")
    
    # Also save as SVG for publication
    svg_file = output_folder / 'paper_model_comparison.svg'
    fig.savefig(svg_file, format='svg', bbox_inches='tight')
    print(f"✓ Saved: {svg_file}")
    
    plt.close(fig)
    
    # Create summary statistics table
    print("\nMODEL COMPARISON SUMMARY STATISTICS:")
    print("-" * 100)
    
    summary_stats = []
    for n_comp in sorted(df['n_components'].unique()):
        subset = df[df['n_components'] == n_comp]
        summary_stats.append({
            'n_components': n_comp,
            'min_AIC': f"{subset['aic'].min():.1f}",
            'min_BIC': f"{subset['bic'].min():.1f}",
            'max_LL': f"{subset['log_likelihood'].max():.2f}",
            'mean_Accuracy': f"{subset['accuracy'].mean():.3f}" if subset['accuracy'].notna().any() else "N/A",
            'n_models': len(subset)
        })
    
    summary_df = pd.DataFrame(summary_stats)
    print(summary_df.to_string(index=False))
    
    # Save summary to CSV
    csv_file = output_folder / 'paper_model_comparison_summary.csv'
    summary_df.to_csv(csv_file, index=False)
    print(f"\n✓ Saved summary CSV: {csv_file}")


def load_models_for_comparison(dataset, model_folder, model_types, component_configs):
    """Load models for comparison without storing them globally."""
    models_for_comparison = {
        'step_lengths': {},
        'diffusion_speeds': {}
    }
    
    for model_type in model_types:
        for n_components in component_configs:
            model_path = model_folder / f"hmm_{dataset['file_key']}_{model_type}_n{n_components}.json"
            
            if model_path.exists():
                try:
                    model = load_hmm_model_json(model_path)
                    models_for_comparison[model_type][f'n{n_components}'] = {
                        'model': model,
                        'path': model_path
                    }
                except Exception as e:
                    print(f"Failed to load model {model_path}: {e}")
                    continue
    
    return models_for_comparison


def run_cross_dataset_evaluation_separately():
    """Run cross-dataset evaluation separately to manage memory usage."""
    print("="*80)
    print("CROSS-DATASET EVALUATION (SEPARATE RUN)")
    print("="*80)
    
    # Define paths (same as main function)
    input_folder = Path(r'D:\000 - Data Tijmen')
    model_folder = Path(r'C:\Users\20203080\OneDrive - TU Eindhoven\Documents\Uni\Thesis\Scripts\DeepSPT\_Data\Simulated_diffusion_tracks')
    output_folder = Path(r'C:\Users\20203080\OneDrive - TU Eindhoven\Documents\Uni\Thesis\Results\Pleural Samples\pleural_analysis\hmm_comparison')
    
    # Initialize cache
    cache = PredictionCache(output_folder)
    
    # Define datasets - in same order as they would be processed
    # Analyze Leukemia across 4 different receptors using Cell Lines FLT model
    # Use the pre-trained Cell Lines FLT model to predict on all Leukemia receptors
    datasets = [
        {
            'name': 'Leukemia - FLT',
            'file_key': 'leukemia_flt',
            'pattern': "Leukemia/**/FLT/ROIspotsred_*.csv",
            'receptor': 'FLT'
        },
        {
            'name': 'Leukemia - TIM',
            'file_key': 'leukemia_tim',
            'pattern': "Leukemia/**/TIM/ROIspotsred_*.csv",
            'receptor': 'TIM'
        },
        {
            'name': 'Leukemia - Tala',
            'file_key': 'leukemia_tala',
            'pattern': "Leukemia/**/Tala/ROIspotsred_*.csv",
            'receptor': 'Tala'
        },
        {
            'name': 'Leukemia - Vada',
            'file_key': 'leukemia_vada',
            'pattern': "Leukemia/**/Vada/ROIspotsred_*.csv",
            'receptor': 'Vada'
        }
    ]
    
    model_types = ['step_lengths', 'diffusion_speeds']
    component_configs = [3, 4]
    framerate = 33.3
    
    # Load sequences and models for cross-dataset evaluation
    print("Loading cached sequences and rebuilding cache if necessary...")
    all_sequences = {}
    all_models = {}
    
    for dataset in datasets:
        dataset_name = dataset['name']
        print(f"\nProcessing {dataset_name}...")
        
        # Load sequences from cache
        sequences = cache.load_sequences(dataset_name)
        if sequences:
            all_sequences[dataset_name] = sequences
            print(f"  ✓ Loaded cached sequences")
            print(f"    - Step length sequences: {len(sequences.get('step_lengths', []))}")
            print(f"    - Diffusion speed sequences: {len(sequences.get('diffusion_speeds', []))}")
        else:
            print(f"  ⚠ No cached sequences found - rebuilding from source CSV files...")
            
            # Build sequences from source data (exactly like main analysis does)
            try:
                csv_files = list(input_folder.glob(dataset['pattern']))
                csv_files = [f for f in csv_files if 'Track_Info' not in f.name]
                
                if '_split' not in dataset['pattern']:
                    csv_files = [f for f in csv_files if '_split' not in f.name]
                
                print(f"    Found {len(csv_files)} CSV files")
                
                if csv_files:
                    step_length_sequences = []
                    diffusion_speed_sequences = []
                    total_tracks = 0
                    
                    # Process each CSV file and accumulate sequences
                    for csv_file in csv_files:
                        try:
                            # Load tracks from CSV (using the same function as main analysis)
                            tracks = process_csv_file_for_tracks(str(csv_file))
                            
                            if tracks and len(tracks) > 0:
                                # Build sequences (exactly like main analysis does)
                                step_seqs = build_step_length_sequences(tracks)
                                diff_seqs = build_diffusion_speed_sequences(tracks, framerate=framerate)
                                
                                step_length_sequences.extend(step_seqs)
                                diffusion_speed_sequences.extend(diff_seqs)
                                total_tracks += len(tracks)
                        except Exception as e:
                            continue
                    
                    if step_length_sequences or diffusion_speed_sequences:
                        sequences = {
                            'step_lengths': step_length_sequences,
                            'diffusion_speeds': diffusion_speed_sequences
                        }
                        all_sequences[dataset_name] = sequences
                        
                        print(f"  ✓ Built sequences from CSV files:")
                        print(f"    - Step length sequences: {len(step_length_sequences)}")
                        print(f"    - Diffusion speed sequences: {len(diffusion_speed_sequences)}")
                        print(f"    - Total tracks processed: {total_tracks}")
                        
                        # Save to cache for future use
                        try:
                            cache.save_sequences(dataset_name, sequences)
                            print(f"  ✓ Saved to cache for future runs")
                        except Exception as e:
                            print(f"  ⚠ Could not save to cache: {str(e)[:50]}")
                    else:
                        print(f"  ✗ No sequences generated")
                else:
                    print(f"  ✗ No CSV files found for pattern: {dataset['pattern']}")
                    
            except Exception as e:
                print(f"  ✗ Error rebuilding sequences: {str(e)[:100]}")
        
        # Load models
        models = load_models_for_comparison(dataset, model_folder, model_types, component_configs)
        all_models[dataset_name] = models
        
        # Count how many models were actually loaded
        models_loaded = sum(len(v) for v in models.values()) if models else 0
        if models_loaded > 0:
            print(f"  ✓ Loaded {models_loaded} model(s)")
        else:
            print(f"  ⚠ No models found for {dataset_name}")
    
    # Load Cell Lines FLT model (reference) and Leukemia receptor-specific models for comparison
    print("\n" + "="*80)
    print("LOADING MODELS FOR CROSS-RECEPTOR COMPARISON")
    print("="*80)
    print("\nComparing Cell Lines FLT model with Leukemia receptor-specific models")
    print("Cell Lines FLT model will predict all receptor sequences for accuracy comparison\n")
    
    # Load Cell Lines FLT SPLIT model (reference model) - this will be used to predict on ALL receptors
    cell_lines_flt_model = {}
    print("Loading reference model: Cell Lines FLT SPLIT (trained with proper train/test split)")
    print("(This model will be used to predict sequences from ALL Leukemia receptors)")
    for model_type in model_types:
        for n_components in component_configs:
            model_path = model_folder / f"hmm_cell_lines_split_{model_type}_n{n_components}.json"
            if model_path.exists():
                try:
                    model = load_hmm_model_json(model_path)
                    key = f'n{n_components}'
                    if key not in cell_lines_flt_model:
                        cell_lines_flt_model[key] = {}
                    cell_lines_flt_model[key][model_type] = {
                        'model': model,
                        'path': model_path
                    }
                    print(f"  ✓ Loaded Cell Lines FLT SPLIT {model_type} n={n_components}")
                except Exception as e:
                    print(f"  ✗ Failed to load Cell Lines FLT SPLIT {model_type} n={n_components}: {e}")
    
    # Load Leukemia receptor-specific models (FLT, TIM, Tala, Vada)
    leukemia_receptor_models = {}
    receptor_names = ['FLT', 'TIM', 'Tala', 'Vada']
    for receptor in receptor_names:
        print(f"\nLoading receptor-specific model: Leukemia - {receptor}")
        leukemia_receptor_models[receptor] = {}
        for model_type in model_types:
            leukemia_receptor_models[receptor][model_type] = {}
            for n_components in component_configs:
                # Use underscore format in filename (leukemia_flt, leukemia_tim, leukemia_tala, leukemia_vada)
                model_name = f"leukemia_{receptor.lower()}"
                model_path = model_folder / f"hmm_{model_name}_{model_type}_n{n_components}.json"
                if model_path.exists():
                    try:
                        model = load_hmm_model_json(model_path)
                        key = f'n{n_components}'
                        leukemia_receptor_models[receptor][model_type][key] = {
                            'model': model,
                            'path': model_path
                        }
                        print(f"  ✓ Loaded Leukemia {receptor} {model_type} n={n_components}")
                    except Exception as e:
                        print(f"  ✗ Failed to load Leukemia {receptor} {model_type} n={n_components}: {e}")
                else:
                    print(f"  ⚠ Model not found: {model_path.name}")
    
    # Now run cross-receptor evaluation comparing Cell Lines FLT predictions vs receptor-specific model predictions
    print("\n" + "="*80)
    print("CROSS-RECEPTOR PREDICTION COMPARISON")
    print("="*80)
    print("\nCell Lines FLT model will predict all receptor sequences")
    print("Predictions will be compared with receptor-specific models")
    print("Accuracy = % of state predictions that match between models\n")
    
    if cell_lines_flt_model and leukemia_receptor_models and len(all_sequences) > 0:
        print("Running cross-receptor comparison (Cell Lines FLT vs Leukemia receptors)...")
        print("="*80)
        cross_receptor_results = cross_receptor_evaluation_with_models(
            all_sequences, 
            cell_lines_flt_model, 
            leukemia_receptor_models, 
            output_folder
        )
        
        # Immediately clear sequences to free memory
        del all_sequences
        free_memory()
        
        if cross_receptor_results:
            print("✓ Cross-receptor comparison completed!")
            
            # Create visualizations
            create_paper_level_comparison_plots(cross_receptor_results, output_folder)  # Paper-quality plots
            create_accuracy_aic_barplots(cross_receptor_results, output_folder)  # Accuracy & AIC barplots
            create_log_likelihood_comparison_table(cross_receptor_results, {}, output_folder)
            save_predictions_and_distributions(cross_receptor_results, output_folder)
            compare_cross_dataset_performance(cross_receptor_results, {}, output_folder)
            create_cross_dataset_visualization(cross_receptor_results, output_folder)
            
            # Clear results to free memory
            del cross_receptor_results
            free_memory()
            
            print(f"\n✓ Cross-receptor results saved to: {output_folder}")
        else:
            print("✗ Cross-receptor comparison failed!")
    else:
        print("⚠ CANNOT RUN CROSS-RECEPTOR COMPARISON")
        if not cell_lines_flt_model:
            print("  - Cell Lines FLT models not loaded")
        if not leukemia_receptor_models:
            print("  - Leukemia receptor models not loaded")
        if len(all_sequences) == 0:
            print("  - No sequences loaded")
        print("="*80)
        if 'Cell Lines (Split)' not in all_models:
            print("✗ Cell Lines (Split) models not found")
        if len(all_sequences) <= 1:
            print(f"✗ Need at least 2 datasets with sequences, have {len(all_sequences)}")
            if all_sequences:
                print(f"   Available sequences: {list(all_sequences.keys())}")
            else:
                print("   No sequences available")




def GetStates(SL, model):
    """Predict the viterbi path for a series of steplengths based on a fitted HMM model.

    Parameters
    ----------
    SL : list-like
        step lengths for the trajectory.
    model : pomegranate model
        Fitted pomegranate model used to compute the viterbi path.

    Returns
    -------
    list-like
        State trajectories.
    pomegranate model
        The model used to predict the states

    """
    # Handle zero step lengths
    SL_processed = []
    for i in range(len(SL)):
        if SL[i] == 0:
            SL_processed.append(1e-15)
        else:
            SL_processed.append(SL[i])
    
    # Predict states using Viterbi algorithm
    states = model.predict(SL_processed, algorithm="viterbi")
    
    # Extract means and create state mapping (sort by mean)
    ms = [s.distribution.parameters[0] for s in model.states[:len(model.states)-2]]  # Exclude start/end states
    statemap = dict(zip(np.arange(len(ms))[np.argsort(ms)], np.arange(len(ms))))
    
    # Map states (skip first state which is start state)
    newstates = [statemap[s] for s in states[1:] if s in statemap]
    return newstates, model


def load_hmm_model_json(model_path):
    """Load HMM model from legacy JSON format."""
    if not POMEGRANATE_LEGACY_AVAILABLE:
        raise ImportError("Legacy pomegranate not available for JSON model loading")
    
    with open(model_path, "r") as file:
        json_s = file.read()
    
    model = HiddenMarkovModel.from_json(json_s)
    return model


def process_csv_file_for_tracks(pth):
    """Process one CSV file and return list of track arrays."""
    import pandas as _pd
    from pathlib import Path as _Path

    file_tracks = []
    file_path = _Path(pth).resolve()
    try:
        if 'nanofitins' in str(file_path).lower():
            x_col, y_col, particle_col = 4, 5, 2
            df = _pd.read_csv(file_path, header=None)
            df.rename(columns={x_col: 'x', y_col: 'y', particle_col: 'particle'}, inplace=True)
            df['frame'] = df.groupby('particle').cumcount()
            df['x'] = df['x'] * 0.117
            df['y'] = df['y'] * 0.117
        elif 'pleural samples' in str(file_path).lower() or 'cell lines' in str(file_path).lower() or 'leukemia' in str(file_path).lower():
            x_col, y_col, particle_col = 'X (nm)', 'Y (nm)', 'Track ID'
            df = _pd.read_csv(file_path)
            if 'cell lines' in str(file_path).lower() or 'leukemia' in str(file_path).lower():
                columns = ['Channel Index', 'Frame', 'Track ID', 'Steps', 'X (nm)', 'Y (nm)', 'Z (nm)', 'Photon Count', 'Diffusion coeff. (um^2/s)', 'Total Displacement']
            else:
                columns = ['Channel Index', 'Frame', 'Track ID', 'Steps', 'X (nm)', 'Y (nm)', 'Z (nm)', 'Photon Count', 'Diffusion coeff. (um^2/s)', 'Total Displacement', 'Duration (us)']
            df.columns = columns
            df.rename(columns={x_col: 'x', y_col: 'y', particle_col: 'particle', 'Frame': 'frame'}, inplace=True)
            df['x'] = df['x'] / 1000
            df['y'] = df['y'] / 1000
        else:
            df = _pd.read_csv(file_path)
            if 'Track ID' in df.columns:
                df = df.rename(columns={'Track ID': 'particle'})
            if 'X (nm)' in df.columns and 'x' not in df.columns:
                df = df.rename(columns={'X (nm)': 'x', 'Y (nm)': 'y'})

        if 'frame' not in df.columns:
            group_col = 'particle' if 'particle' in df.columns else df.columns[0]
            df['frame'] = df.groupby(group_col).cumcount()

        if not {'particle', 'x', 'y'}.issubset(set(df.columns)):
            return []

        df = df.sort_values(by=['particle', 'frame']).reset_index(drop=True)
        for pid, g in df.groupby('particle'):
            coords = g[['x', 'y']].to_numpy(dtype=float)
            if coords.shape[0] >= 3:
                file_tracks.append(coords)
    except Exception as e:
        print(f"Skipping {pth}: unable to read or parse - {e}")
    return file_tracks


def load_tracks_from_folder(input_folder, pattern):
    """Load tracks from CSV files matching pattern."""
    csv_files = list(input_folder.glob(pattern))
    csv_files = [f for f in csv_files if 'Track_Info' not in f.name]
    # remove _split files if present, only when not looking for _split files
    if '_split' not in pattern:
        csv_files = [f for f in csv_files if '_split' not in f.name]
    
    if not csv_files:
        return []

    from multiprocessing import Pool, cpu_count
    csv_paths = [str(p) for p in csv_files]

    tracks = []
    n_workers = min(8, cpu_count())
    with Pool(processes=n_workers) as pool:
        for file_result in tqdm(pool.imap_unordered(process_csv_file_for_tracks, csv_paths), 
                               total=len(csv_paths), desc="Processing CSV files"):
            if file_result:
                tracks.extend(file_result)

    return tracks


def build_step_length_sequences(tracks):
    """Build sequences of step lengths from tracks."""
    sequences = []
    
    for track in tracks:
        if len(track) < 2:
            continue

        # Calculate position differences
        dx = np.diff(track[:, 0])
        dy = np.diff(track[:, 1])

        # Calculate step lengths (Euclidean distance)
        step_lengths = np.sqrt(dx**2 + dy**2)

        if len(step_lengths) > 0:
            sequences.append(step_lengths)

    return sequences


def build_diffusion_speed_sequences(tracks, framerate=33.3):
    """Build sequences of diffusion coefficients from tracks."""
    sequences = []
    time_per_frame = 1.0 / framerate  # Time between frames in seconds
    
    for track in tracks:
        if len(track) < 2:
            continue

        # Calculate position differences
        dx = np.diff(track[:, 0])  # μm
        dy = np.diff(track[:, 1])  # μm

        # Calculate squared displacements
        squared_displacements = dx**2 + dy**2  # μm²
        
        # Calculate diffusion coefficients per step
        # For 2D Brownian motion: MSD = 4*D*dt, so D = MSD / (4*dt)
        diffusion_coefficients = squared_displacements / (4.0 * time_per_frame)  # μm²/s

        if len(diffusion_coefficients) > 0:
            sequences.append(diffusion_coefficients)

    return sequences


def predict_states_for_sequences(sequences, model, sequence_type="step lengths"):
    """Predict states for sequences using HMM model (memory-efficient chunked version)."""
    all_states = []
    
    # Use chunked processing for large datasets to avoid memory issues
    CHUNK_SIZE = 50000  # Process 50k sequences at a time
    total_sequences = len(sequences)
    
    # Show progress for large datasets
    show_progress = total_sequences > 100000
    if show_progress:
        print(f"    Processing {total_sequences:,} sequences in chunks of {CHUNK_SIZE:,}...")
    
    for chunk_start in range(0, total_sequences, CHUNK_SIZE):
        chunk_end = min(chunk_start + CHUNK_SIZE, total_sequences)
        chunk = sequences[chunk_start:chunk_end]
        
        chunk_states = []
        for sequence in chunk:
            if len(sequence) == 0:
                continue
                
            try:
                # Predict states using GetStates function
                states, _ = GetStates(sequence, model)
                chunk_states.extend(states)
            except Exception as e:
                continue
        
        # Add chunk states to overall results
        all_states.extend(chunk_states)
        del chunk_states
        
        # Clear chunk memory
        del chunk
        
        if show_progress and chunk_end % (CHUNK_SIZE * 5) == 0:
            print(f"    Processed {chunk_end:,}/{total_sequences:,} sequences ({len(all_states):,} states predicted)...")
    
    if show_progress:
        print(f"    ✓ Finished processing {total_sequences:,} sequences ({len(all_states):,} states predicted)")
    
    return all_states



def predict_states_for_dataset(tracks, model):
    """Predict states for all tracks in dataset using HMM model."""
    all_states = []
    
    for track in tracks:
        if len(track) < 2:
            continue
            
        # Calculate step lengths
        dx = np.diff(track[:, 0])
        dy = np.diff(track[:, 1])
        step_lengths = np.sqrt(dx**2 + dy**2)
        
        if len(step_lengths) == 0:
            continue
            
        try:
            # Predict states using GetStates function
            states, _ = GetStates(step_lengths, model)
            all_states.extend(states)
        except Exception as e:
            continue
    
    return all_states


def create_state_distribution_plot(dataset_states, dataset_names, n_components, output_path, model_type="step_lengths"):
    """Create bar plot showing state distributions across datasets."""
    
    # Prepare data for plotting
    plot_data = []
    for dataset_name, states in dataset_states.items():
        if not states:
            continue
            
        state_counts = np.bincount(states, minlength=n_components)
        state_percentages = (state_counts / len(states)) * 100
        
        for state_idx, percentage in enumerate(state_percentages):
            plot_data.append({
                'Dataset': dataset_name,
                'State': f'State {state_idx}',
                'Percentage': percentage,
                'Count': state_counts[state_idx]
            })
    
    if not plot_data:
        print("No data to plot")
        return
        
    df_plot = pd.DataFrame(plot_data)
    
    # Create the plot
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))
    
    # Format model type for display
    model_display = model_type.replace('_', ' ').title()
    
    # Percentage plot
    sns.barplot(data=df_plot, x='Dataset', y='Percentage', hue='State', ax=ax1)
    ax1.set_title(f'{model_display} HMM State Distribution ({n_components} components)\nPercentages')
    ax1.set_ylabel('Percentage (%)')
    ax1.tick_params(axis='x', rotation=45)
    ax1.legend(title='HMM State')
    
    # Count plot
    sns.barplot(data=df_plot, x='Dataset', y='Count', hue='State', ax=ax2)
    ax2.set_title(f'{model_display} HMM State Distribution ({n_components} components)\nAbsolute Counts')
    ax2.set_ylabel('Count')
    ax2.tick_params(axis='x', rotation=45)
    ax2.legend(title='HMM State')
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.show()
    
    # Print summary statistics
    print(f"\nSummary Statistics for {n_components}-component model:")
    print("="*60)
    for dataset_name, states in dataset_states.items():
        if not states:
            continue
        print(f"\n{dataset_name}:")
        print(f"  Total observations: {len(states)}")
        state_counts = np.bincount(states, minlength=n_components)
        for state_idx in range(n_components):
            count = state_counts[state_idx]
            percentage = (count / len(states)) * 100
            print(f"  State {state_idx}: {count:,} ({percentage:.1f}%)")


def create_individual_model_plot(states, dataset_name, dataset_key, model_type, n_components, output_folder):
    """Create individual plot for a single model showing state distribution."""
    
    # Calculate state statistics
    state_counts = np.bincount(states, minlength=n_components)
    state_percentages = (state_counts / len(states)) * 100
    
    # Prepare data for plotting
    plot_data = {
        'State': [f'State {i}' for i in range(n_components)],
        'Count': state_counts,
        'Percentage': state_percentages
    }
    df_plot = pd.DataFrame(plot_data)
    
    # Create the plot
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(18, 6))
    
    # Format model type for display
    model_display = model_type.replace('_', ' ').title()
    
    # Bar plot - Percentages
    bars1 = ax1.bar(df_plot['State'], df_plot['Percentage'], 
                    color=sns.color_palette("husl", n_components))
    ax1.set_title(f'{dataset_name}\n{model_display} (n={n_components}) - Percentages')
    ax1.set_ylabel('Percentage (%)')
    ax1.set_xlabel('HMM State')
    
    # Add percentage labels on bars
    for bar, pct in zip(bars1, df_plot['Percentage']):
        height = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width()/2., height,
                f'{pct:.1f}%', ha='center', va='bottom')
    
    # Bar plot - Counts
    bars2 = ax2.bar(df_plot['State'], df_plot['Count'],
                    color=sns.color_palette("husl", n_components))
    ax2.set_title(f'{dataset_name}\n{model_display} (n={n_components}) - Counts')
    ax2.set_ylabel('Count')
    ax2.set_xlabel('HMM State')
    
    # Add count labels on bars
    for bar, count in zip(bars2, df_plot['Count']):
        height = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width()/2., height,
                f'{count:,}', ha='center', va='bottom')
    
    # Pie chart
    colors = sns.color_palette("husl", n_components)
    wedges, texts, autotexts = ax3.pie(df_plot['Percentage'], 
                                      labels=df_plot['State'],
                                      colors=colors,
                                      autopct='%1.1f%%',
                                      startangle=90)
    ax3.set_title(f'{dataset_name}\n{model_display} (n={n_components}) - Distribution')
    
    # Make pie chart labels more readable
    for autotext in autotexts:
        autotext.set_color('white')
        autotext.set_fontweight('bold')
    
    plt.tight_layout()
    
    # Save the plot
    output_path = output_folder / f"individual_model_{dataset_key}_{model_type}_n{n_components}.svg"
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()  # Close to free memory
    
    print(f"  Saved individual plot: {output_path.name}")
    
    # Print summary statistics
    print(f"  {dataset_name} - {model_display} (n={n_components}):")
    print(f"    Total observations: {len(states):,}")
    for i in range(n_components):
        print(f"    State {i}: {state_counts[i]:,} ({state_percentages[i]:.1f}%)")


def calculate_prediction_accuracy(predictions_1, predictions_2):
    """Calculate accuracy as percentage agreement between two sets of predictions.
    
    Compares state predictions from two different models and calculates
    the percentage of observations where both models agree on the state.
    
    Parameters
    ----------
    predictions_1 : list
        List of predicted states from first model
    predictions_2 : list
        List of predicted states from second model
        
    Returns
    -------
    float
        Accuracy as percentage (0-100) representing agreement between predictions
    """
    if not predictions_1 or not predictions_2:
        return None
    
    # Convert to numpy arrays if needed
    pred_1 = np.array(predictions_1).flatten()
    pred_2 = np.array(predictions_2).flatten()
    
    # Ensure same length
    min_len = min(len(pred_1), len(pred_2))
    pred_1 = pred_1[:min_len]
    pred_2 = pred_2[:min_len]
    
    # Calculate agreement
    matches = np.sum(pred_1 == pred_2)
    accuracy = (matches / min_len) * 100.0
    
    return accuracy


def calculate_model_selection_criteria(sequences, model, model_path):
    """Calculate AIC, BIC and other model selection criteria for HMM model.
    
    Parameters
    ----------
    sequences : list
        List of sequences for evaluation
    model : pomegranate model
        Loaded HMM model
    model_path : Path
        Path to model file for reference
        
    Returns
    -------
    dict
        Dictionary containing model selection criteria
    """
    print(f"  Calculating model selection criteria for {model_path.name}")
    
    # Calculate total log-likelihood for all sequences
    # Process in chunks to avoid memory issues with large datasets
    total_log_likelihood = 0.0
    total_length = 0
    valid_sequences = 0
    
    CHUNK_SIZE = 10000  # Process sequences in chunks of 10k
    total_sequences = len(sequences)
    
    # Process sequences in chunks with progress indicator for large datasets
    show_progress = total_sequences > 50000
    if show_progress:
        print(f"    Processing {total_sequences:,} sequences in chunks of {CHUNK_SIZE:,}...")
    
    for chunk_start in range(0, total_sequences, CHUNK_SIZE):
        chunk_end = min(chunk_start + CHUNK_SIZE, total_sequences)
        chunk = sequences[chunk_start:chunk_end]
        
        for sequence in chunk:
            if len(sequence) == 0:
                continue
                
            try:
                # Handle zero step lengths like in GetStates function
                sequence_processed = []
                for val in sequence:
                    if val == 0:
                        sequence_processed.append(1e-15)
                    else:
                        sequence_processed.append(val)
                
                # Calculate log probability for this sequence
                log_prob = model.log_probability(sequence_processed)
                
                if np.isfinite(log_prob):
                    total_log_likelihood += log_prob
                    total_length += len(sequence)
                    valid_sequences += 1
                
            except Exception as e:
                # Silently skip invalid sequences for large datasets
                continue
        
        # Clear chunk from memory
        del chunk
        if chunk_end % (CHUNK_SIZE * 5) == 0 and show_progress:
            print(f"    Processed {chunk_end:,}/{total_sequences:,} sequences...")
    
    if show_progress:
        print(f"    ✓ Finished processing {total_sequences:,} sequences")
    
    if valid_sequences == 0:
        return {
            'log_likelihood': np.nan,
            'n_params': np.nan,
            'aic': np.nan,
            'bic': np.nan,
            'n_observations': 0,
            'n_sequences': 0,
            'error': 'No valid sequences for likelihood calculation'
        }
    
    # Count parameters in HMM
    n_states = len(model.states) - 2  # Exclude start and end states
    
    # Parameters count:
    # - Transition matrix: n_states * (n_states - 1) (each row sums to 1)
    # - Emission parameters: for Gaussian distributions, each state has mean and variance
    n_transition_params = n_states * (n_states - 1)
    n_emission_params = n_states * 2  # mean and variance for each state
    n_params = n_transition_params + n_emission_params
    
    # Calculate information criteria
    aic = -2 * total_log_likelihood + 2 * n_params
    bic = -2 * total_log_likelihood + n_params * np.log(total_length)
    
    # Print AIC score
    print(f"      ✓ AIC: {aic:.2f} (LL={total_log_likelihood:.2f}, n_params={n_params}, n_states={n_states})")
    
    # Calculate per-observation metrics
    avg_log_likelihood = total_log_likelihood / total_length if total_length > 0 else np.nan
    
    return {
        'log_likelihood': total_log_likelihood,
        'avg_log_likelihood': avg_log_likelihood,
        'n_params': n_params,
        'n_transition_params': n_transition_params,
        'n_emission_params': n_emission_params,
        'aic': aic,
        'bic': bic,
        'n_observations': total_length,
        'n_sequences': valid_sequences,
        'n_states': n_states
    }


def compare_models_for_dataset(sequences_dict, models_dict, dataset_name):
    """Compare n=3 vs n=4 models for a single dataset.
    
    Parameters
    ----------
    sequences_dict : dict
        Dictionary with keys 'step_lengths', 'diffusion_speeds' containing sequences
    models_dict : dict
        Dictionary with model info for this dataset
    dataset_name : str
        Name of the dataset
        
    Returns
    -------
    dict
        Comparison results
    """
    print(f"\n--- MODEL COMPARISON FOR {dataset_name.upper()} ---")
    
    comparison_results = {}
    
    for model_type in ['step_lengths', 'diffusion_speeds']:
        if model_type not in sequences_dict or not sequences_dict[model_type]:
            print(f"  No {model_type} sequences available")
            continue
            
        sequences = sequences_dict[model_type]
        comparison_results[model_type] = {}
        
        print(f"\n  Comparing {model_type} models:")
        
        # Calculate criteria for both n=3 and n=4 models
        for n_components in [3, 4]:
            model_key = f"n{n_components}"
            
            if model_key not in models_dict[model_type]:
                print(f"    Model n={n_components} not available")
                continue
                
            model_info = models_dict[model_type][model_key]
            model = model_info['model']
            model_path = model_info['path']
            
            criteria = calculate_model_selection_criteria(sequences, model, model_path)
            comparison_results[model_type][model_key] = criteria
            
            # Print results
            print(f"    n={n_components} components:")
            print(f"      Log-likelihood: {criteria['log_likelihood']:.2f}")
            print(f"      Parameters: {criteria['n_params']}")
            print(f"      AIC: {criteria['aic']:.2f}")
            print(f"      BIC: {criteria['bic']:.2f}")
            print(f"      Observations: {criteria['n_observations']:,}")
            print(f"      Sequences: {criteria['n_sequences']:,}")
        
        # Compare models if both are available
        if 'n3' in comparison_results[model_type] and 'n4' in comparison_results[model_type]:
            n3_results = comparison_results[model_type]['n3']
            n4_results = comparison_results[model_type]['n4']
            
            # Check which model is better according to each criterion
            aic_winner = 'n=3' if n3_results['aic'] < n4_results['aic'] else 'n=4'
            bic_winner = 'n=3' if n3_results['bic'] < n4_results['bic'] else 'n=4'
            ll_winner = 'n=4' if n4_results['log_likelihood'] > n3_results['log_likelihood'] else 'n=3'
            
            # Calculate differences
            aic_diff = n4_results['aic'] - n3_results['aic']
            bic_diff = n4_results['bic'] - n3_results['bic']
            ll_diff = n4_results['log_likelihood'] - n3_results['log_likelihood']
            
            print(f"\n    MODEL COMPARISON SUMMARY:")
            print(f"      AIC: {aic_winner} wins (Δ = {aic_diff:+.2f})")
            print(f"      BIC: {bic_winner} wins (Δ = {bic_diff:+.2f})")
            print(f"      Log-likelihood: {ll_winner} wins (Δ = {ll_diff:+.2f})")
            
            # Overall recommendation (BIC is often preferred for model selection)
            if bic_winner == aic_winner:
                recommendation = bic_winner
                confidence = "High"
            else:
                recommendation = bic_winner  # Prefer BIC as it's more conservative
                confidence = "Moderate (AIC disagrees)"
            
            print(f"      RECOMMENDATION: {recommendation} ({confidence} confidence)")
            
            # Store comparison summary
            comparison_results[model_type]['comparison'] = {
                'aic_winner': aic_winner,
                'bic_winner': bic_winner,
                'll_winner': ll_winner,
                'aic_diff': aic_diff,
                'bic_diff': bic_diff,
                'll_diff': ll_diff,
                'recommendation': recommendation,
                'confidence': confidence
            }
    
    return comparison_results


def cross_receptor_evaluation_with_models(all_sequences, cell_lines_flt_model, leukemia_receptor_models, output_folder):
    """Evaluate Cell Lines FLT model vs Leukemia receptor-specific models.
    
    Compares predictions between Cell Lines FLT model and receptor-specific models
    to calculate accuracy (agreement %) for step_lengths only.
    Also calculates model selection criteria (AIC, BIC, LL) for both models.
    
    Parameters
    ----------
    all_sequences : dict
        Dictionary containing sequences for each Leukemia receptor
        {receptor_name: {model_type: [sequences]}}
    cell_lines_flt_model : dict
        Dictionary of Cell Lines FLT models (reference)
        {n_key: {model_type: {model, path}}}
    leukemia_receptor_models : dict
        Dictionary of receptor-specific models
        {receptor_name: {model_type: {n_key: {model, path}}}}
    output_folder : Path
        Output directory for saving results
    """
    print(f"\n{'='*80}")
    print("CROSS-RECEPTOR COMPARISON: CELL LINES FLT VS LEUKEMIA RECEPTORS")
    print(f"{'='*80}")
    print("Calculating step_lengths prediction agreement and model selection criteria\n")
    
    cross_results = {}
    
    for receptor_name, sequences_dict in all_sequences.items():
        print(f"\n{'-'*60}")
        print(f"Evaluating: {receptor_name}")
        print(f"{'-'*60}")
        
        cross_results[receptor_name] = {}
        
        # Only evaluate step_lengths
        model_type = 'step_lengths'
        
        if model_type not in sequences_dict:
            print(f"  ⚠ No step_lengths sequences available")
            continue
        
        sequences = sequences_dict[model_type]
        
        if not sequences or len(sequences) == 0:
            print(f"  ⚠ No sequences available for {model_type}")
            continue
        
        print(f"  Model Type: {model_type}")
        cross_results[receptor_name][model_type] = {}
        
        # Compare n=3 and n=4 models
        for n_key in ['n3', 'n4']:
            print(f"    Comparing {n_key} models...")
            
            # Get Cell Lines FLT model
            if n_key not in cell_lines_flt_model or model_type not in cell_lines_flt_model[n_key]:
                print(f"      ⚠ Cell Lines FLT {n_key} {model_type} model not available")
                continue
            
            cell_lines_model = cell_lines_flt_model[n_key][model_type]['model']
            cell_lines_model_path = cell_lines_flt_model[n_key][model_type]['path']
            
            # Get receptor-specific model
            # Note: leukemia_receptor_models is keyed by capitalized names (FLT, TIM, Tala, Vada)
            receptor_short = receptor_name.split(' - ')[-1]  # Already capitalized
            if receptor_short not in leukemia_receptor_models:
                print(f"      ⚠ No receptor model for {receptor_short}")
                continue
            
            if model_type not in leukemia_receptor_models[receptor_short]:
                print(f"      ⚠ No {model_type} model for {receptor_short}")
                continue
            
            if n_key not in leukemia_receptor_models[receptor_short][model_type]:
                print(f"      ⚠ {n_key} model not trained for {receptor_short} {model_type}")
                continue
            
            receptor_model = leukemia_receptor_models[receptor_short][model_type][n_key]['model']
            receptor_model_path = leukemia_receptor_models[receptor_short][model_type][n_key]['path']
            
            try:
                # Get predictions from both models
                print(f"      - Predicting with Cell Lines FLT {model_type}...")
                cell_lines_predictions = predict_states_for_sequences(sequences, cell_lines_model, model_type)
                
                print(f"      - Predicting with {receptor_name} {model_type}...")
                receptor_predictions = predict_states_for_sequences(sequences, receptor_model, model_type)
                
                # Calculate accuracy (agreement between predictions)
                accuracy = None
                if cell_lines_predictions is not None and receptor_predictions is not None:
                    accuracy = calculate_prediction_accuracy(cell_lines_predictions, receptor_predictions)
                    print(f"      - Step-lengths prediction agreement: {accuracy:.2f}%")
                else:
                    print(f"      ⚠ Could not calculate accuracy (predictions unavailable)")
                
                # Calculate model selection criteria for BOTH models
                print(f"      - Calculating model selection criteria for Cell Lines FLT {n_key}...")
                cell_lines_criteria = calculate_model_selection_criteria(sequences, cell_lines_model, cell_lines_model_path)
                
                print(f"      - Calculating model selection criteria for {receptor_name} {n_key}...")
                receptor_criteria = calculate_model_selection_criteria(sequences, receptor_model, receptor_model_path)
                
                # Store results
                cross_results[receptor_name][model_type][n_key] = {
                    'accuracy_vs_cell_lines': accuracy,           # Step-lengths prediction agreement %
                    'cell_lines_criteria': cell_lines_criteria,   # AIC, BIC, log-likelihood for Cell Lines FLT model
                    'receptor_criteria': receptor_criteria,       # AIC, BIC, log-likelihood for receptor model
                    'receptor_model_path': str(receptor_model_path),
                    'cell_lines_model_path': str(cell_lines_model_path),
                    'num_observations': len(sequences)
                }
                
            except Exception as e:
                print(f"      ✗ Error comparing {n_key}: {e}")
                cross_results[receptor_name][model_type][n_key] = {
                    'accuracy_vs_cell_lines': None,
                    'cell_lines_criteria': None,
                    'receptor_criteria': None,
                    'error': str(e)
                }
    
    return cross_results


def cross_receptor_evaluation(all_sequences, cell_lines_flt_model, output_folder):
    """Evaluate Cell Lines FLT model on all Leukemia receptors.
    
    Parameters
    ----------
    all_sequences : dict
        Dictionary containing sequences for each Leukemia receptor
        {receptor_name: {model_type: [sequences]}}
    cell_lines_flt_model : dict
        Dictionary of Cell Lines FLT models loaded
        {n_key: {model_type: {model, path}}}
    output_folder : Path
        Output directory for saving results
    """
    print(f"\n{'='*80}")
    print("CROSS-RECEPTOR EVALUATION: CELL LINES FLT MODEL ON LEUKEMIA RECEPTORS")
    print(f"{'='*80}")
    
    cross_results = {}
    
    for receptor_name, sequences_dict in all_sequences.items():
        print(f"\n{'-'*60}")
        print(f"EVALUATING ON: {receptor_name}")
        print(f"{'-'*60}")
        
        cross_results[receptor_name] = {}
        
        for model_type in ['step_lengths', 'diffusion_speeds']:
            cross_results[receptor_name][model_type] = {}
            
            if model_type not in sequences_dict or not sequences_dict[model_type]:
                print(f"  ⚠ No {model_type} sequences for {receptor_name}")
                continue
            
            sequences = sequences_dict[model_type]
            print(f"  Processing {model_type}: {len(sequences)} sequences")
            
            for n_key in ['n3', 'n4']:
                if n_key not in cell_lines_flt_model:
                    print(f"    ⚠ {n_key} model not available")
                    continue
                
                if model_type not in cell_lines_flt_model[n_key]:
                    print(f"    ⚠ {model_type} not available for {n_key}")
                    continue
                
                model = cell_lines_flt_model[n_key][model_type]['model']
                model_path = cell_lines_flt_model[n_key][model_type]['path']
                
                # Calculate likelihood and model selection criteria
                criteria = calculate_model_selection_criteria(
                    sequences, model, model_path
                )
                
                cross_results[receptor_name][model_type][n_key] = {
                    'cross_model_criteria': criteria,
                    'accuracy_vs_ground_truth': None,  # No ground truth for cross-receptor
                    'ground_truth_predictions': None,
                    'cross_predictions': None,
                    'cell_lines_flt_model_path': str(model_path)
                }
                
                print(f"    {n_key}:")
                print(f"      Log-likelihood: {criteria['log_likelihood']:.2f}")
                print(f"      Avg Log-likelihood per obs: {criteria['avg_log_likelihood']:.4f}")
                print(f"      AIC: {criteria['aic']:.2f}")
                print(f"      BIC: {criteria['bic']:.2f}")
                print(f"      Observations: {criteria['n_observations']:,}")
                print(f"      Sequences: {criteria['n_sequences']:,}")
    
    return cross_results


def cross_dataset_evaluation(all_sequences, all_models, output_folder):
    """Evaluate Cell Lines Split FLT models on other receptors (TIM, Tala, Vada).
    
    Parameters
    ----------
    all_sequences : dict
        Dictionary containing sequences for each receptor
    all_models : dict
        Dictionary containing loaded models for each receptor
    output_folder : Path
        Output directory for saving results
    """
    # Skip if configured to skip cross-dataset evaluation
    if SKIP_CROSS_DATASET_EVALUATION:
        print(f"\n{'='*80}")
        print("SKIPPING CROSS-RECEPTOR EVALUATION (SKIP_CROSS_DATASET_EVALUATION = True)")
        print(f"{'='*80}")
        return {}
    
    print(f"\n{'='*80}")
    print("CROSS-RECEPTOR EVALUATION: CELL LINES SPLIT FLT MODELS ON ALL RECEPTORS")
    print(f"{'='*80}")
    
    # Get Cell Lines - FLT models (trained on FLT data)
    flt_models = all_models.get('Cell Lines - FLT', {})
    
    if not flt_models:
        print("Cell Lines - FLT models not available for cross-receptor evaluation")
        return {}
    
    cross_results = {}
    
    # Test FLT-trained models on each receptor
    for dataset_name, dataset_sequences in all_sequences.items():
        # Extract receptor name from dataset name (e.g., "Cell Lines - TIM" -> "TIM")
        receptor = dataset_name.split(' - ')[-1] if ' - ' in dataset_name else dataset_name
        
        print(f"\n--- Evaluating FLT models on {receptor} receptor ---")
        cross_results[dataset_name] = {}
        
        for model_type in ['step_lengths', 'diffusion_speeds']:
            if model_type not in dataset_sequences or not dataset_sequences[model_type]:
                print(f"  ⚠ No sequences for {model_type} in {dataset_name}")
                continue
                
            print(f"\n  {model_type.replace('_', ' ').title()} analysis:")
            cross_results[dataset_name][model_type] = {}
            
            sequences = dataset_sequences[model_type]
            
            # Get ground truth predictions from this receptor's own models
            own_models = all_models.get(dataset_name, {}).get(model_type, {})
            
            for n_components in [3, 4]:
                n_key = f'n{n_components}'
                
                # Get FLT model for this configuration
                if n_key not in flt_models.get(model_type, {}):
                    print(f"    FLT {model_type} n={n_components} model not available")
                    continue
                    
                flt_model = flt_models[model_type][n_key]['model']
                flt_path = flt_models[model_type][n_key]['path']
                
                # Calculate likelihood with FLT model
                cross_criteria = calculate_model_selection_criteria(
                    sequences, flt_model, flt_path
                )
                
                # Get ground truth predictions if available
                accuracy_score = None
                ground_truth_predictions = None
                cross_predictions = None
                
                if n_key in own_models:
                    print(f"    Calculating accuracy vs ground truth for n={n_components}...")
                    
                    # Get ground truth predictions from this receptor's own model
                    own_model = own_models[n_key]['model']
                    ground_truth_states = predict_states_for_sequences(
                        sequences, own_model, model_type.replace('_', ' ')
                    )
                    
                    # Get FLT model predictions
                    flt_states = predict_states_for_sequences(
                        sequences, flt_model, model_type.replace('_', ' ')
                    )
                    
                    if ground_truth_states and flt_states:
                        # Calculate accuracy (exact state match)
                        min_length = min(len(ground_truth_states), len(flt_states))
                        if min_length > 0:
                            gt_truncated = ground_truth_states[:min_length]
                            flt_truncated = flt_states[:min_length]
                            
                            matches = sum(1 for gt, flt in zip(gt_truncated, flt_truncated) if gt == flt)
                            accuracy_score = matches / min_length
                            
                            ground_truth_predictions = ground_truth_states
                            cross_predictions = flt_states
                            
                            print(f"      Accuracy: {accuracy_score:.3f} ({matches:,}/{min_length:,} matches)")
                    
                    # Clear large prediction lists from memory
                    del ground_truth_states, flt_states
                    free_memory()

                
                # Store results
                cross_results[dataset_name][model_type][n_key] = {
                    'cross_model_criteria': cross_criteria,
                    'accuracy_vs_ground_truth': accuracy_score,
                    'ground_truth_predictions': ground_truth_predictions,
                    'cross_predictions': cross_predictions,
                    'flt_model_path': str(flt_path)
                }
                
                print(f"    FLT model n={n_components} on {receptor}:")
                print(f"      Log-likelihood: {cross_criteria['log_likelihood']:.2f}")
                print(f"      Avg Log-likelihood per obs: {cross_criteria['avg_log_likelihood']:.4f}")
                print(f"      AIC: {cross_criteria['aic']:.2f}")
                print(f"      BIC: {cross_criteria['bic']:.2f}")
                print(f"      Observations: {cross_criteria['n_observations']:,}")
                print(f"      Sequences: {cross_criteria['n_sequences']:,}")
    
    return cross_results


def create_log_likelihood_comparison_table(cross_results, comparison_results, output_folder=None):
    """Create a comprehensive log likelihood comparison table.
    
    Handles both old structure (cross_model_criteria) and new structure 
    (cell_lines_criteria and receptor_criteria).
    """
    print("\n" + "="*90)
    print("CROSS-RECEPTOR MODEL COMPARISON TABLE")
    print("="*90)
    print("Comparing Cell Lines FLT SPLIT model vs Leukemia receptor-specific models")
    print(f"{'Receptor':<20} {'Model':<10} {'Accuracy %':<12} {'Cell Lines Criteria':<25} {'Receptor Criteria':<25}")
    print("-" * 90)
    
    # Prepare data for CSV export
    csv_data = []
    
    # Print comparison for each dataset
    for dataset_name in sorted(cross_results.keys()):
        # Get step_lengths results (should be available for all datasets)
        if 'step_lengths' not in cross_results[dataset_name]:
            continue
            
        step_results = cross_results[dataset_name]['step_lengths']
        
        # Check if we have both n3 and n4 results
        if 'n3' not in step_results or 'n4' not in step_results:
            continue
        
        # Process each component configuration (n3, n4)
        for n_key in ['n3', 'n4']:
            result = step_results[n_key]
            
            # Handle new structure with cell_lines_criteria and receptor_criteria
            if 'cell_lines_criteria' in result and 'receptor_criteria' in result:
                accuracy = result.get('accuracy_vs_cell_lines', np.nan)
                cell_aic = result['cell_lines_criteria'].get('aic', np.nan)
                receptor_aic = result['receptor_criteria'].get('aic', np.nan)
                
                print(f"{dataset_name:<20} {n_key:<10} {accuracy:<12.1f} AIC: {cell_aic:.0f}      AIC: {receptor_aic:.0f}")
                
                csv_data.append({
                    'Receptor': dataset_name,
                    'n_components': n_key,
                    'Accuracy_vs_cell_lines': accuracy,
                    'Cell_Lines_Criteria_AIC': cell_aic,
                    'Receptor_Criteria_AIC': receptor_aic,
                    'Cell_Lines_Criteria_BIC': result['cell_lines_criteria'].get('bic', np.nan),
                    'Receptor_Criteria_BIC': result['receptor_criteria'].get('bic', np.nan),
                    'Cell_Lines_Criteria_LL': result['cell_lines_criteria'].get('log_likelihood', np.nan),
                    'Receptor_Criteria_LL': result['receptor_criteria'].get('log_likelihood', np.nan),
                    'Num_Observations': result.get('num_observations', 0)
                })
    
    print("-" * 90)
    print("Accuracy = % agreement between Cell Lines FLT SPLIT model and receptor-specific model predictions")
    print("Cell Lines Criteria = Model selection criteria (AIC, BIC, LL) for Cell Lines FLT SPLIT model")
    print("Receptor Criteria = Model selection criteria (AIC, BIC, LL) for receptor-specific model")
    print()
    
    # Save CSV if output folder is provided
    if output_folder and csv_data:
        df = pd.DataFrame(csv_data)
        csv_path = output_folder / "cross_receptor_comparison.csv"
        df.to_csv(csv_path, index=False)
        print(f"Cross-receptor comparison saved to: {csv_path}")
    
    return csv_data



def save_predictions_and_distributions(cross_dataset_results, output_folder):
    """Save only distribution summaries from cross-dataset evaluation (minimal storage).
    
    Individual predictions are NOT saved - only aggregated distribution statistics needed for plots.
    
    Parameters
    ----------
    cross_dataset_results : dict
        Cross-dataset evaluation results containing predictions
    output_folder : Path
        Output directory for saving results
    """
    print(f"\n{'='*60}")
    print("CREATING DISTRIBUTION SUMMARIES (MINIMAL STORAGE MODE)")
    print(f"{'='*60}")
    print("Note: Individual predictions NOT saved (only summary statistics)")
    
    distributions_folder = output_folder / "distributions"
    distributions_folder.mkdir(exist_ok=True)
    
    all_distribution_summaries = []
    
    for target_dataset, dataset_results in cross_dataset_results.items():
        print(f"\nProcessing {target_dataset}...")
        
        for model_type, model_results in dataset_results.items():
            for n_components in [3, 4]:
                n_key = f'n{n_components}'
                
                if n_key not in model_results:
                    continue
                    
                result_data = model_results[n_key]
                
                # Get predictions
                ground_truth = result_data.get('ground_truth_predictions', [])
                cross_predictions = result_data.get('cross_predictions', [])
                accuracy = result_data.get('accuracy_vs_ground_truth')
                criteria = result_data.get('cross_model_criteria', {})
                
                if not cross_predictions:
                    continue
                
                print(f"  {model_type} n={n_components}: {len(cross_predictions):,} observations")
                
                # Calculate distribution statistics (the ONLY thing we save)
                cross_state_counts = np.bincount(cross_predictions, minlength=n_components)
                cross_state_percentages = (cross_state_counts / len(cross_predictions)) * 100
                
                gt_state_counts = None
                gt_state_percentages = None
                if ground_truth:
                    gt_state_counts = np.bincount(ground_truth, minlength=n_components)
                    gt_state_percentages = (gt_state_counts / len(ground_truth)) * 100
                
                distribution_record = {
                    'target_dataset': target_dataset,
                    'model_type': model_type,
                    'n_components': n_components,
                    'total_observations': len(cross_predictions),
                    'accuracy_vs_ground_truth': accuracy,
                    'log_likelihood': criteria.get('log_likelihood'),
                    'avg_log_likelihood': criteria.get('avg_log_likelihood'),
                    'aic': criteria.get('aic'),
                    'bic': criteria.get('bic'),
                    'n_sequences': criteria.get('n_sequences')
                }
                
                # Add state distribution columns
                for state_idx in range(n_components):
                    distribution_record[f'cell_split_state_{state_idx}_count'] = cross_state_counts[state_idx]
                    distribution_record[f'cell_split_state_{state_idx}_percentage'] = cross_state_percentages[state_idx]
                    
                    if gt_state_counts is not None:
                        distribution_record[f'ground_truth_state_{state_idx}_count'] = gt_state_counts[state_idx]
                        distribution_record[f'ground_truth_state_{state_idx}_percentage'] = gt_state_percentages[state_idx]
                        distribution_record[f'state_{state_idx}_difference'] = cross_state_percentages[state_idx] - gt_state_percentages[state_idx]
                    else:
                        distribution_record[f'ground_truth_state_{state_idx}_count'] = None
                        distribution_record[f'ground_truth_state_{state_idx}_percentage'] = None
                        distribution_record[f'state_{state_idx}_difference'] = None
                
                all_distribution_summaries.append(distribution_record)
                
                # Clear predictions from memory immediately after processing
                del cross_predictions, ground_truth
                free_memory()
    
    # Save distribution summaries (minimal storage)
    if all_distribution_summaries:
        distributions_df = pd.DataFrame(all_distribution_summaries)
        dist_path = distributions_folder / "cell_split_state_distributions.csv"
        distributions_df.to_csv(dist_path, index=False)
        print(f"\n✓ Saved distribution summaries to: {dist_path}")
        print(f"  Total records: {len(all_distribution_summaries)}")
        print(f"  File size: minimal (summary statistics only)")
        
        # Create summary statistics
        print(f"\nDISTRIBUTION SUMMARY STATISTICS:")
        print("-" * 60)
        for target_dataset in distributions_df['target_dataset'].unique():
            dataset_dist = distributions_df[distributions_df['target_dataset'] == target_dataset]
            print(f"\n{target_dataset}:")
            
            for model_type in dataset_dist['model_type'].unique():
                model_dist = dataset_dist[dataset_dist['model_type'] == model_type]
                print(f"  {model_type.replace('_', ' ').title()}:")
                
                for _, row in model_dist.iterrows():
                    n_comp = int(row['n_components'])
                    accuracy = row['accuracy_vs_ground_truth']
                    avg_ll = row['avg_log_likelihood']
                    
                    accuracy_str = f"{accuracy:.3f}" if pd.notna(accuracy) else 'N/A'
                    avg_ll_str = f"{avg_ll:.4f}" if pd.notna(avg_ll) else 'N/A'
                    print(f"    n={n_comp}: {int(row['total_observations']):,} obs, "
                          f"accuracy={accuracy_str}, "
                          f"avg_LL={avg_ll_str}")
                    
                    # Show state distribution
                    state_dist = []
                    for state_idx in range(n_comp):
                        pct = row[f'cell_split_state_{state_idx}_percentage']
                        state_dist.append(f"S{state_idx}:{pct:.1f}%")
                    print(f"      State dist: {', '.join(state_dist)}")
    
    # Create visualization of prediction distributions
    create_prediction_distribution_plots(all_distribution_summaries, distributions_folder)
    
    return all_distribution_summaries



def create_prediction_distribution_plots(distribution_data, output_folder):
    """Create plots showing prediction distributions from Cell Lines Split models.
    
    Parameters
    ----------
    distribution_data : list
        List of distribution summary dictionaries
    output_folder : Path
        Output directory for saving plots
    """
    if not distribution_data:
        return
    
    df_dist = pd.DataFrame(distribution_data)
    
    # Create state distribution comparison plots
    for n_components in [3, 4]:
        subset = df_dist[df_dist['n_components'] == n_components]
        
        if subset.empty:
            continue
        
        fig, axes = plt.subplots(2, 2, figsize=(16, 12))
        fig.suptitle(f'Cell Lines Split Model State Distributions (n={n_components})', fontsize=FONT_SIZES['annotation'])
        
        for idx, model_type in enumerate(['step_lengths', 'diffusion_speeds']):
            model_subset = subset[subset['model_type'] == model_type]
            
            if model_subset.empty:
                continue
            
            # Prepare data for plotting
            plot_data = []
            for _, row in model_subset.iterrows():
                target_dataset = row['target_dataset']
                for state_idx in range(n_components):
                    cell_split_pct = row[f'cell_split_state_{state_idx}_percentage']
                    gt_pct = row[f'ground_truth_state_{state_idx}_percentage']
                    
                    plot_data.append({
                        'Dataset': target_dataset,
                        'State': f'State {state_idx}',
                        'Cell_Split_Percentage': cell_split_pct,
                        'Ground_Truth_Percentage': gt_pct if pd.notna(gt_pct) else None
                    })
            
            if not plot_data:
                continue
                
            plot_df = pd.DataFrame(plot_data)
            
            # Cell Lines Split predictions
            ax1 = axes[idx, 0]
            sns.barplot(data=plot_df, x='Dataset', y='Cell_Split_Percentage', hue='State', ax=ax1)
            ax1.set_title(f'{model_type.replace("_", " ").title()}\nCell Lines Split Predictions')
            ax1.set_ylabel('Percentage (%)')
            ax1.tick_params(axis='x', rotation=45)
            ax1.legend(title='State', bbox_to_anchor=(1.05, 1), loc='upper left')
            
            # Ground truth vs Cell Lines Split comparison
            ax2 = axes[idx, 1]
            
            # Filter out None values for ground truth
            valid_gt_data = plot_df[plot_df['Ground_Truth_Percentage'].notna()]
            
            if not valid_gt_data.empty:
                # Create comparison plot
                x_pos = np.arange(len(valid_gt_data))
                width = 0.35
                
                datasets_states = valid_gt_data.apply(lambda row: f"{row['Dataset']}\n{row['State']}", axis=1)
                
                bars1 = ax2.bar(x_pos - width/2, valid_gt_data['Ground_Truth_Percentage'], 
                               width, label='Ground Truth', alpha=0.8)
                bars2 = ax2.bar(x_pos + width/2, valid_gt_data['Cell_Split_Percentage'], 
                               width, label='Cell Lines Split', alpha=0.8)
                
                ax2.set_title(f'{model_type.replace("_", " ").title()}\nGround Truth vs Cell Lines Split')
                ax2.set_ylabel('Percentage (%)')
                ax2.set_xlabel('Dataset / State')
                ax2.set_xticks(x_pos)
                ax2.set_xticklabels(datasets_states, rotation=45, ha='right')
                ax2.legend()
                
                # Add value labels on bars
                for bars in [bars1, bars2]:
                    for bar in bars:
                        height = bar.get_height()
                        ax2.text(bar.get_x() + bar.get_width()/2., height,
                                f'{height:.1f}%', ha='center', va='bottom', fontsize=FONT_SIZES['annotation'])
            else:
                ax2.text(0.5, 0.5, 'No Ground Truth Data Available', 
                        transform=ax2.transAxes, ha='center', va='center')
                ax2.set_title(f'{model_type.replace("_", " ").title()}\nNo Ground Truth Available')
        
        plt.tight_layout()
        
        # Save plot
        output_path = output_folder / f"cell_split_state_distributions_n{n_components}.svg"
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        plt.close()
        print(f"Saved state distribution plot to: {output_path}")
    
    # Create accuracy comparison plot
    create_accuracy_comparison_plot(df_dist, output_folder)


def create_accuracy_comparison_plot(df_dist, output_folder):
    """Create plot comparing prediction accuracy across datasets and models."""
    
    # Filter out rows without accuracy data
    accuracy_data = df_dist[df_dist['accuracy_vs_ground_truth'].notna()]
    
    if accuracy_data.empty:
        print("No accuracy data available for plotting")
        return
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))
    
    # Accuracy by dataset and model type
    sns.barplot(data=accuracy_data, x='target_dataset', y='accuracy_vs_ground_truth', 
                hue='model_type', ax=ax1)
    ax1.set_title('Cell Lines Split Model Accuracy\nby Dataset and Model Type')
    ax1.set_ylabel('Accuracy vs Ground Truth')
    ax1.set_xlabel('Target Dataset')
    ax1.tick_params(axis='x', rotation=45)
    ax1.legend(title='Model Type')
    ax1.set_ylim(0, 1)
    
    # Add accuracy value labels on bars
    for container in ax1.containers:
        ax1.bar_label(container, fmt='%.3f')
    
    # Add AIC values to the bars
    print(f"\n  AIC Values for Accuracy Bars (Dataset and Model Type):")
    print(f"  {'='*70}")
    for idx, row in accuracy_data.iterrows():
        dataset = row['target_dataset']
        model_type = row['model_type']
        accuracy = row['accuracy_vs_ground_truth']
        aic = row['aic']
        n_comp = row['n_components']
        print(f"  {dataset:<20} {model_type:<20} n={n_comp}: Accuracy={accuracy:.3f}, AIC={aic:.2f}")
    print(f"  {'='*70}\n")
    
    # Accuracy by number of components
    sns.barplot(data=accuracy_data, x='target_dataset', y='accuracy_vs_ground_truth', 
                hue='n_components', ax=ax2)
    ax2.set_title('Cell Lines Split Model Accuracy\nby Dataset and Model Complexity')
    ax2.set_ylabel('Accuracy vs Ground Truth')
    ax2.set_xlabel('Target Dataset')
    ax2.tick_params(axis='x', rotation=45)
    ax2.legend(title='Components')
    ax2.set_ylim(0, 1)
    
    # Add accuracy value labels on bars
    for container in ax2.containers:
        ax2.bar_label(container, fmt='%.3f')
    
    # Add AIC values to the bars
    print(f"  AIC Values for Accuracy Bars (Dataset and Components):")
    print(f"  {'='*70}")
    for idx, row in accuracy_data.iterrows():
        dataset = row['target_dataset']
        n_comp = row['n_components']
        accuracy = row['accuracy_vs_ground_truth']
        aic = row['aic']
        model_type = row['model_type']
        print(f"  {dataset:<20} n={n_comp} ({model_type:<15}): Accuracy={accuracy:.3f}, AIC={aic:.2f}")
    print(f"  {'='*70}\n")
    
    plt.tight_layout()
    
    # Save plot
    output_path = output_folder / "cell_split_accuracy_comparison.svg"
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Saved accuracy comparison plot to: {output_path}")


def compare_cross_dataset_performance(cross_results, all_comparisons, output_folder):
    """Compare cross-dataset performance and create summary.
    
    Parameters
    ----------
    cross_results : dict
        Cross-dataset evaluation results
    all_comparisons : dict
        Within-dataset model comparison results
    output_folder : Path
        Output directory for saving results
    """
    print(f"\n{'='*60}")
    print("CROSS-DATASET PERFORMANCE ANALYSIS")
    print(f"{'='*60}")
    
    # Create comprehensive comparison table
    comparison_data = []
    
    for dataset_name, dataset_results in cross_results.items():
        for model_type, model_results in dataset_results.items():
            
            # Get within-dataset comparison if available
            within_dataset_winner = None
            within_dataset_confidence = None
            if (dataset_name in all_comparisons and 
                model_type in all_comparisons[dataset_name] and
                'comparison' in all_comparisons[dataset_name][model_type]):
                
                comp = all_comparisons[dataset_name][model_type]['comparison']
                within_dataset_winner = comp['recommendation']
                within_dataset_confidence = comp['confidence']
            
            # Compare n=3 vs n=4 cross-dataset performance
            n3_data = model_results.get('n3', {})
            n4_data = model_results.get('n4', {})
            
            if n3_data and n4_data:
                n3_criteria = n3_data.get('cross_model_criteria', {})
                n4_criteria = n4_data.get('cross_model_criteria', {})
                
                n3_accuracy = n3_data.get('accuracy_vs_ground_truth')
                n4_accuracy = n4_data.get('accuracy_vs_ground_truth')
                
                # Determine winners for cross-dataset evaluation
                cross_aic_winner = 'n=3' if n3_criteria.get('aic', float('inf')) < n4_criteria.get('aic', float('inf')) else 'n=4'
                cross_bic_winner = 'n=3' if n3_criteria.get('bic', float('inf')) < n4_criteria.get('bic', float('inf')) else 'n=4'
                cross_ll_winner = 'n=4' if n4_criteria.get('log_likelihood', float('-inf')) > n3_criteria.get('log_likelihood', float('-inf')) else 'n=3'
                
                # Accuracy winner
                accuracy_winner = None
                if n3_accuracy is not None and n4_accuracy is not None:
                    accuracy_winner = 'n=3' if n3_accuracy > n4_accuracy else 'n=4'
                
                comparison_data.append({
                    'Target_Dataset': dataset_name,
                    'Model_Type': model_type.replace('_', ' ').title(),
                    'Within_Dataset_Winner': within_dataset_winner or 'N/A',
                    'Within_Dataset_Confidence': within_dataset_confidence or 'N/A',
                    'Cross_AIC_Winner': cross_aic_winner,
                    'Cross_BIC_Winner': cross_bic_winner,
                    'Cross_LL_Winner': cross_ll_winner,
                    'Accuracy_Winner': accuracy_winner or 'N/A',
                    'n3_Cross_AIC': f"{n3_criteria.get('aic', np.nan):.2f}",
                    'n4_Cross_AIC': f"{n4_criteria.get('aic', np.nan):.2f}",
                    'n3_Cross_BIC': f"{n3_criteria.get('bic', np.nan):.2f}",
                    'n4_Cross_BIC': f"{n4_criteria.get('bic', np.nan):.2f}",
                    'n3_Cross_LogLik': f"{n3_criteria.get('log_likelihood', np.nan):.2f}",
                    'n4_Cross_LogLik': f"{n4_criteria.get('log_likelihood', np.nan):.2f}",
                    'n3_Accuracy': f"{n3_accuracy:.3f}" if n3_accuracy is not None else 'N/A',
                    'n4_Accuracy': f"{n4_accuracy:.3f}" if n4_accuracy is not None else 'N/A'
                })
    
    if comparison_data:
        # Save detailed results
        cross_df = pd.DataFrame(comparison_data)
        csv_path = output_folder / "cross_dataset_evaluation.csv"
        cross_df.to_csv(csv_path, index=False)
        
        print(f"\nSaved cross-dataset evaluation to: {csv_path}")
        
        # Print summary
        print("\nCROSS-DATASET EVALUATION SUMMARY:")
        print("-" * 100)
        display_cols = ['Target_Dataset', 'Model_Type', 'Within_Dataset_Winner', 
                       'Cross_BIC_Winner', 'Accuracy_Winner']
        print(cross_df[display_cols].to_string(index=False))
        
        # Agreement analysis
        print(f"\n{'='*60}")
        print("WITHIN-DATASET vs CROSS-DATASET AGREEMENT ANALYSIS")
        print(f"{'='*60}")
        
        # Filter out N/A values for agreement analysis
        valid_comparisons = cross_df[
            (cross_df['Within_Dataset_Winner'] != 'N/A') & 
            (cross_df['Accuracy_Winner'] != 'N/A')
        ]
        
        if len(valid_comparisons) > 0:
            agreements = valid_comparisons[
                valid_comparisons['Within_Dataset_Winner'] == valid_comparisons['Cross_BIC_Winner']
            ]
            
            accuracy_agreements = valid_comparisons[
                valid_comparisons['Within_Dataset_Winner'] == valid_comparisons['Accuracy_Winner']
            ]
            
            print(f"BIC Agreement: {len(agreements)}/{len(valid_comparisons)} "
                  f"({len(agreements)/len(valid_comparisons)*100:.1f}%)")
            
            if len(accuracy_agreements) > 0:
                print(f"Accuracy Agreement: {len(accuracy_agreements)}/{len(valid_comparisons)} "
                      f"({len(accuracy_agreements)/len(valid_comparisons)*100:.1f}%)")
        
        # Cross-dataset model preference summary
        print(f"\n{'='*60}")
        print("CROSS-DATASET MODEL PREFERENCES")
        print(f"{'='*60}")
        
        cross_bic_counts = cross_df['Cross_BIC_Winner'].value_counts()
        cross_accuracy_counts = cross_df[cross_df['Accuracy_Winner'] != 'N/A']['Accuracy_Winner'].value_counts()
        
        print("Based on BIC (Cell Lines Split models on other datasets):")
        for model, count in cross_bic_counts.items():
            print(f"  {model}: {count}/{len(cross_df)} cases ({count/len(cross_df)*100:.1f}%)")
        
        if len(cross_accuracy_counts) > 0:
            print("\nBased on Accuracy vs Ground Truth:")
            total_accuracy_cases = len(cross_df[cross_df['Accuracy_Winner'] != 'N/A'])
            for model, count in cross_accuracy_counts.items():
                print(f"  {model}: {count}/{total_accuracy_cases} cases ({count/total_accuracy_cases*100:.1f}%)")
    
    return comparison_data


def create_cross_dataset_visualization(cross_dataset_results, output_folder):
    """Create visualizations for cross-dataset evaluation results.
    
    Parameters
    ----------
    cross_dataset_results : dict
        Cross-dataset evaluation results
    output_folder : Path
        Output directory for saving plots
    """
    print(f"\n--- Creating cross-dataset evaluation visualizations ---")
    
    # Prepare data for plotting
    plot_data = []
    accuracy_data = []
    
    for dataset_name, dataset_results in cross_dataset_results.items():
        for model_type, model_results in dataset_results.items():
            for n_components in [3, 4]:
                n_key = f'n{n_components}'
                
                if n_key not in model_results:
                    continue
                    
                result = model_results[n_key]
                criteria = result.get('cross_model_criteria', {})
                accuracy = result.get('accuracy_vs_ground_truth')
                
                plot_data.append({
                    'Dataset': dataset_name,
                    'Model_Type': model_type.replace('_', ' ').title(),
                    'Components': f'n={n_components}',
                    'n_components': n_components,
                    'AIC': criteria.get('aic', np.nan),
                    'BIC': criteria.get('bic', np.nan),
                    'Log_Likelihood': criteria.get('log_likelihood', np.nan),
                    'Observations': criteria.get('n_observations', 0)
                })
                
                if accuracy is not None:
                    accuracy_data.append({
                        'Dataset': dataset_name,
                        'Model_Type': model_type.replace('_', ' ').title(),
                        'Components': f'n={n_components}',
                        'n_components': n_components,
                        'Accuracy': accuracy
                    })
    
    if not plot_data:
        print("No data available for cross-dataset visualization")
        return
    
    df_plot = pd.DataFrame(plot_data)
    df_accuracy = pd.DataFrame(accuracy_data) if accuracy_data else None
    
    # Create comprehensive visualization
    n_plots = 3 if df_accuracy is not None else 2
    fig, axes = plt.subplots(1, n_plots, figsize=(6*n_plots, 8))
    if n_plots == 1:
        axes = [axes]
    
    # AIC comparison
    sns.barplot(data=df_plot, x='Dataset', y='AIC', hue='Components', ax=axes[0])
    axes[0].set_title('Cross-Dataset AIC Comparison\n(Cell Lines Split models on other datasets)')
    axes[0].set_ylabel('AIC (lower is better)')
    axes[0].tick_params(axis='x', rotation=45)
    axes[0].legend(title='Model Size')
    
    # BIC comparison  
    sns.barplot(data=df_plot, x='Dataset', y='BIC', hue='Components', ax=axes[1])
    axes[1].set_title('Cross-Dataset BIC Comparison\n(Cell Lines Split models on other datasets)')
    axes[1].set_ylabel('BIC (lower is better)')
    axes[1].tick_params(axis='x', rotation=45)
    axes[1].legend(title='Model Size')
    
    # Accuracy comparison (if available)
    if df_accuracy is not None and len(df_accuracy) > 0:
        sns.barplot(data=df_accuracy, x='Dataset', y='Accuracy', hue='Components', ax=axes[2])
        axes[2].set_title('Cross-Dataset Accuracy vs Ground Truth\n(Cell Lines Split vs Dataset-Specific models)')
        axes[2].set_ylabel('Accuracy (higher is better)')
        axes[2].set_ylim(0, 1)
        axes[2].tick_params(axis='x', rotation=45)
        axes[2].legend(title='Model Size')
        
        # Add percentage labels on accuracy bars
        for container in axes[2].containers:
            axes[2].bar_label(container, fmt='%.3f')
    
    plt.tight_layout()
    
    # Save plot
    output_path = output_folder / "cross_dataset_evaluation_comparison.svg"
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.show()
    print(f"Saved cross-dataset comparison plot to: {output_path}")
    
    # Create summary heatmap if we have enough data
    if len(df_plot) >= 4:  # At least 2 datasets x 2 model sizes
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))
        
        # Create pivot tables for heatmaps
        aic_pivot = df_plot.pivot_table(values='AIC', 
                                       index=['Dataset', 'Model_Type'], 
                                       columns='n_components')
        bic_pivot = df_plot.pivot_table(values='BIC', 
                                       index=['Dataset', 'Model_Type'], 
                                       columns='n_components')
        
        # AIC heatmap
        sns.heatmap(aic_pivot, annot=True, fmt='.1f', cmap='RdYlBu_r', ax=ax1)
        ax1.set_title('AIC Values Heatmap\n(Cell Lines Split models on other datasets)')
        ax1.set_ylabel('Dataset / Model Type')
        
        # BIC heatmap
        sns.heatmap(bic_pivot, annot=True, fmt='.1f', cmap='RdYlBu_r', ax=ax2)
        ax2.set_title('BIC Values Heatmap\n(Cell Lines Split models on other datasets)')
        ax2.set_ylabel('')
        
        plt.tight_layout()
        
        # Save heatmap
        heatmap_path = output_folder / "cross_dataset_evaluation_heatmap.svg"
        plt.savefig(heatmap_path, dpi=300, bbox_inches='tight')
        plt.show()
        print(f"Saved cross-dataset heatmap to: {heatmap_path}")


def create_model_comparison_summary(all_comparisons, output_folder):
    """Create a summary table of all model comparisons.
    
    Parameters
    ----------
    all_comparisons : dict
        Dictionary containing all comparison results
    output_folder : Path
        Output directory for saving results
    """
    print(f"\n{'='*80}")
    print("OVERALL MODEL COMPARISON SUMMARY")
    print(f"{'='*80}")
    
    # Create summary table
    summary_data = []
    
    for dataset_name, dataset_results in all_comparisons.items():
        for model_type, model_results in dataset_results.items():
            if 'comparison' not in model_results:
                continue
                
            comp = model_results['comparison']
            n3_data = model_results.get('n3', {})
            n4_data = model_results.get('n4', {})
            
            summary_data.append({
                'Dataset': dataset_name,
                'Model Type': model_type.replace('_', ' ').title(),
                'AIC Winner': comp['aic_winner'],
                'BIC Winner': comp['bic_winner'],
                'LL Winner': comp['ll_winner'],
                'Recommendation': comp['recommendation'],
                'Confidence': comp['confidence'],
                'AIC Difference (n4-n3)': f"{comp['aic_diff']:+.2f}",
                'BIC Difference (n4-n3)': f"{comp['bic_diff']:+.2f}",
                'LL Difference (n4-n3)': f"{comp['ll_diff']:+.2f}",
                'n3_AIC': f"{n3_data.get('aic', np.nan):.2f}",
                'n4_AIC': f"{n4_data.get('aic', np.nan):.2f}",
                'n3_BIC': f"{n3_data.get('aic', np.nan):.2f}",
                'n4_BIC': f"{n4_data.get('bic', np.nan):.2f}",
                'n3_LogLik': f"{n3_data.get('log_likelihood', np.nan):.2f}",
                'n4_LogLik': f"{n4_data.get('log_likelihood', np.nan):.2f}"
            })
    
    if summary_data:
        # Create DataFrame and save to CSV
        summary_df = pd.DataFrame(summary_data)
        csv_path = output_folder / "model_comparison_summary.csv"
        summary_df.to_csv(csv_path, index=False)
        print(f"\nSaved detailed comparison to: {csv_path}")
        
        # Print summary table
        print("\nCOMPARISON SUMMARY TABLE:")
        print("-" * 100)
        display_cols = ['Dataset', 'Model Type', 'AIC Winner', 'BIC Winner', 'Recommendation', 'Confidence']
        print(summary_df[display_cols].to_string(index=False))
        
        # Count recommendations
        print(f"\n{'='*50}")
        print("RECOMMENDATION COUNTS:")
        print(f"{'='*50}")
        rec_counts = summary_df['Recommendation'].value_counts()
        total = len(summary_df)
        for rec, count in rec_counts.items():
            percentage = (count / total) * 100
            print(f"{rec}: {count}/{total} ({percentage:.1f}%)")
        
        # High confidence recommendations
        high_conf = summary_df[summary_df['Confidence'] == 'High']
        if len(high_conf) > 0:
            print(f"\nHIGH CONFIDENCE RECOMMENDATIONS ({len(high_conf)}/{total}):")
            high_conf_counts = high_conf['Recommendation'].value_counts()
            for rec, count in high_conf_counts.items():
                print(f"  {rec}: {count} cases")
    else:
        print("No comparison data available")

def load_tracks_from_single_csv(csv_file):
    """Load tracks from a single CSV file and return list of (N,2) numpy arrays."""
    file_path = _Path(csv_file).resolve()
    tracks = []
    try:
        path_str = str(file_path).lower()
        # Special handling for pleural samples (column indices, no header)
        if 'pleural samples' in path_str.lower():
            x_col, y_col, particle_col = 4, 5, 2
            frame_col = 1

            # Load the CSV file
            df = pd.read_csv(file_path, header=None)

            # Rename columns for processing
            df.rename(columns={
                x_col: 'x',
                y_col: 'y',
                particle_col: 'particle',
                frame_col: 'frame'
            }, inplace=True)

            # Convert coordinates from nm to µm
            df['x'] = df['x'] / 1000
            df['y'] = df['y'] / 1000

        else:
            # Generic attempt to read CSV with header
            df = pd.read_csv(file_path)
            # Try to harmonize common column names
            rename_map = {}
            if 'Track ID' in df.columns:
                rename_map['Track ID'] = 'particle'
            if 'Track_ID' in df.columns:
                rename_map['Track_ID'] = 'particle'
            if 'Frame' in df.columns:
                rename_map['Frame'] = 'frame'
            if 'X (nm)' in df.columns:
                rename_map['X (nm)'] = 'x'
            if 'Y (nm)' in df.columns:
                rename_map['Y (nm)'] = 'y'
            if 'X' in df.columns and 'x' not in df.columns:
                rename_map['X'] = 'x'
            if 'Y' in df.columns and 'y' not in df.columns:
                rename_map['Y'] = 'y'
            if rename_map:
                df = df.rename(columns=rename_map)

            # If coordinates are in nm, convert to µm if column names indicate that
            # (best-effort; avoid altering if already in µm)
            # Heuristic: if max value > 1000 assume nm
            if 'x' in df.columns and df['x'].dtype.kind in 'fi':
                try:
                    if df['x'].abs().max() > 1000:
                        df['x'] = df['x'] / 1000
                except Exception:
                    pass
            if 'y' in df.columns and df['y'].dtype.kind in 'fi':
                try:
                    if df['y'].abs().max() > 1000:
                        df['y'] = df['y'] / 1000
                except Exception:
                    pass

        # Ensure required columns exist
        if not {'particle', 'x', 'y', 'frame'}.issubset(set(df.columns)):
            return []

        # Sort and group by particle id to build tracks
        df = df.sort_values(by=['particle', 'frame']).reset_index(drop=True)
        for pid, g in df.groupby('particle'):
            coords = g[['x', 'y']].to_numpy(dtype=float)
            if coords.shape[0] >= 3:
                tracks.append(coords)

    except Exception as e:
        return []

    return tracks

def extract_patient_id_from_path(csv_file):
    """Extract patient ID from CSV file path."""
    path_str = str(csv_file)
    
    # Look for patient identifier in path
    # Pleural samples are typically organized as: Pleural Samples/Patient_X/.../file.csv
    if 'Pleural Samples' in path_str:
        parts = path_str.split('Pleural Samples')[1].split(os.sep)
        # Find the patient directory (usually starts with patient identifier)
        for part in parts:
            if part and not part.endswith('.csv'):
                # Look for patterns like "Patient_001", "P001", etc.
                if 'patient' in part.lower() or part.startswith('P') and len(part) > 1:
                    return part
    
    # Fallback: use parent directory name
    return csv_file.parent.name


def create_state_distribution_plot_single(state_percentages, n_components, output_path, title, model_type):
    """Create a state distribution plot for a single CSV file."""
    try:
        fig, ax = plt.subplots(figsize=(8, 6))
        
        # Create state labels
        state_labels = [f'State {i+1}' for i in range(n_components)]
        
        # Create bar plot
        bars = ax.bar(state_labels, state_percentages, 
                     color=sns.color_palette("husl", n_components),
                     alpha=0.8)
        
        # Add percentage labels on bars
        for bar, percentage in zip(bars, state_percentages):
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height + 0.5,
                   f'{percentage:.1f}%', ha='center', va='bottom', fontsize=FONT_SIZES['tick'])
        
        # Customize plot
        ax.set_title(title, fontsize=FONT_SIZES['label'], pad=20)
        ax.set_ylabel('Percentage of Tracks (%)', fontsize=FONT_SIZES['label'])
        ax.set_xlabel('Diffusion States', fontsize=FONT_SIZES['label'])
        ax.set_ylim(0, max(100, max(state_percentages) + 10))
        ax.grid(axis='y', alpha=0.3)
        
        # Add model type info
        model_info = "Step Lengths" if model_type == "step_lengths" else "Diffusion Speeds"
        ax.text(0.02, 0.98, f'Model: {model_info}', 
               transform=ax.transAxes, fontsize=FONT_SIZES['annotation'], verticalalignment='top',
               bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))
        
        plt.tight_layout()
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        plt.close()
        
    except Exception as e:
        pass


def create_paper_level_barplots(all_csv_results, output_folder, model_types, component_configs):
    """Create professional, publication-ready barplots aggregated across all CSV files.
    
    Features:
    - High resolution SVG format for infinite scalability
    - Professional color scheme from centralized configuration
    - Clean typography with optimized font sizes
    - Proper statistical annotations (means, error bars)
    - Large, readable figure with generous spacing
    - Publication-quality styling suitable for journals
    """
    print("  Creating professional paper-level barplots...")
    output_folder.mkdir(parents=True, exist_ok=True)

    # Helper to iterate records
    def iter_records(all_results):
        # all_results expected structure: {patient_name: {csv_name: {predictions, metrics, ...}}}
        for patient_name, patient_data in all_results.items():
            for csv_name, csv_data in patient_data.items():
                yield patient_name, csv_name, csv_data

    for model_type in model_types:
        for n_components in component_configs:
            print(f"    Generating {model_type} (n={n_components}) barplot...")
            
            # Aggregate counts across all CSVs
            agg_counts = np.zeros(n_components, dtype=float)
            total_obs = 0
            state_values = {i: [] for i in range(n_components)}  # For error bars

            for patient_name, csv_name, csv_data in iter_records(all_csv_results):
                # Try to find metrics/state counts for this component
                key = None
                # metrics keys often like 'step_lengths_n3' etc. We look in csv_data['metrics']
                metrics = csv_data.get('metrics', {}) if isinstance(csv_data, dict) else {}
                # Try to find any entry in predictions matching n_components
                for k in csv_data.get('predictions', {}) if isinstance(csv_data, dict) else []:
                    if f"_n{n_components}" in k and model_type in k:
                        key = k
                        break

                # Prefer explicit metrics if available
                if metrics:
                    for mkey, mval in metrics.items():
                        if f"_n{n_components}" in mkey or f"n{n_components}" in mkey:
                            if model_type not in mkey:
                                continue
                            # mval expected to contain 'state_counts' or total_points
                            sc = mval.get('state_counts') if isinstance(mval, dict) else None
                            if sc:
                                for si, cnt in sc.items():
                                    if int(si) < n_components:
                                        agg_counts[int(si)] += cnt
                                        state_values[int(si)].append(cnt)
                                        total_obs += cnt
                                break

                # Fallback: if predictions list available, count directly
                if key and isinstance(csv_data.get('predictions', {}), dict):
                    states = csv_data['predictions'].get(key, [])
                    if states:
                        unique, counts = np.unique(states, return_counts=True)
                        for s, c in zip(unique, counts):
                            if int(s) < n_components:
                                agg_counts[int(s)] += c
                                state_values[int(s)].append(c)
                                total_obs += c

            if total_obs == 0:
                print(f"      No observations found for n={n_components}, skipping")
                continue

            percentages = agg_counts / agg_counts.sum() * 100.0
            
            # Calculate error bars (standard error)
            errors = []
            for i in range(n_components):
                if len(state_values[i]) > 1:
                    values_array = np.array(state_values[i])
                    percentages_array = (values_array / values_array.sum()) * 100.0
                    se = np.std(percentages_array) / np.sqrt(len(percentages_array))
                    errors.append(se)
                else:
                    errors.append(0)
            errors = np.array(errors)

            # Create professional figure with larger size
            fig, ax = plt.subplots(figsize=(14, 9), dpi=100)
            
            # Get state labels and colors
            labels = [f'State {i}' for i in range(n_components)]
            try:
                colors = get_state_colors_as_list(n_components)
            except Exception:
                colors = sns.color_palette('husl', n_components)

            # Create bar plot with professional styling
            x_pos = np.arange(len(labels))
            bars = ax.bar(x_pos, percentages, yerr=errors, 
                         color=colors, edgecolor='black', linewidth=2.5,
                         capsize=8, error_kw={'elinewidth': 2.5, 'capthick': 2.5},
                         alpha=0.85, width=0.6)
            
            # Professional styling
            ax.set_ylabel('Percentage of Observations (%)', 
                         fontsize=FONT_SIZES['annotation'], fontweight='bold', labelpad=15)
            ax.set_xlabel('Diffusion States', 
                         fontsize=FONT_SIZES['annotation'], fontweight='bold', labelpad=15)
            ax.set_xticks(x_pos)
            ax.set_xticklabels(labels, fontsize=FONT_SIZES['subtitle'], fontweight='bold')
            ax.set_ylim(0, 100)
            ax.grid(axis='y', alpha=0.3, linestyle='--', linewidth=1)
            ax.set_axisbelow(True)
            
            # Tick styling
            ax.tick_params(axis='y', labelsize=13, width=2, length=6)
            ax.spines['top'].set_visible(False)
            ax.spines['right'].set_visible(False)
            ax.spines['left'].set_linewidth(2)
            ax.spines['bottom'].set_linewidth(2)
            
            # Add percentage labels on top of bars with improved formatting
            for bar, pct, err in zip(bars, percentages, errors):
                height = bar.get_height()
                # Main percentage label
                ax.text(bar.get_x() + bar.get_width()/2, height + err + 2, 
                       f'{pct:.1f}%',
                       ha='center', va='bottom', fontsize=FONT_SIZES['tick'], fontweight='bold',
                       bbox=dict(boxstyle='round,pad=0.4', facecolor='white', 
                                edgecolor='black', linewidth=1.5, alpha=0.9))
            
            # Add count information below title
            model_label = model_type.replace('_', ' ').title()
            total_points_label = f'n = {int(total_obs):,} observations'
            
            # Title with model info
            title_text = f'Aggregated State Distribution Analysis\n{model_label} Model (n={n_components} states)'
            ax.set_title(title_text, fontsize=FONT_SIZES['tick'], fontweight='bold', pad=25)
            
            # Add metadata box
            metadata_text = f'Total Observations: {int(total_obs):,}\nAggregated from {len(list(iter_records(all_csv_results)))} CSV files'
            ax.text(0.98, 0.97, metadata_text, 
                   transform=ax.transAxes, fontsize=FONT_SIZES['label'],
                   verticalalignment='top', horizontalalignment='right',
                   bbox=dict(boxstyle='round', facecolor='lightgray', 
                            alpha=0.8, edgecolor='black', linewidth=1.5),
                   family='monospace')
            
            # Tight layout with extra space for title and labels
            plt.tight_layout(rect=[0, 0, 1, 0.96])
            
            # Save in multiple formats
            out_name_svg = output_folder / f'paper_level_bar_{model_type}_n{n_components}.svg'
            plt.savefig(out_name_svg, dpi=300, bbox_inches='tight', format='svg')
            print(f"      Saved: {out_name_svg.name}")
            
            # Also save high-res PNG for backup
            out_name_png = output_folder / f'paper_level_bar_{model_type}_n{n_components}.png'
            plt.savefig(out_name_png, dpi=300, bbox_inches='tight', format='png')
            
            plt.close(fig)
            
            # Free memory
            free_memory()


# OLD create_per_csv_analysis - DEPRECATED - Using new version with advanced visualizations
# def create_per_csv_analysis(output_folder, patient_stats, model_types, component_configs):
#     """Create analysis plots comparing patients across CSV files."""
#     pass  # See new version at line ~882 with advanced visualizations


def process_single_csv_file(args):
    """Process a single CSV file for state analysis. Used with multiprocessing."""
    csv_file, model_folder, per_csv_output, model_types, component_configs, framerate = args
    
    try:
        # Load tracks from this specific CSV file
        tracks = load_tracks_from_single_csv(csv_file)
        
        if not tracks:
            return None
        
        # Extract patient ID from file path
        patient_id = extract_patient_id_from_path(csv_file)
        
        # Build sequences for this CSV file
        step_length_sequences = build_step_length_sequences(tracks)
        diffusion_speed_sequences = build_diffusion_speed_sequences(tracks, framerate=framerate)
        
        sequences = {
            'step_lengths': step_length_sequences,
            'diffusion_speeds': diffusion_speed_sequences
        }
        
        # Analyze with each model type and component config
        file_results = {}
        state_percentages_dict = {}
        
        for model_type in model_types:
            seq_data = sequences.get(model_type, [])
            
            if not seq_data:
                continue
            
            for n_components in component_configs:
                # Load model
                model_path = model_folder / f"hmm_pleural_samples_{model_type}_n{n_components}.json"
                
                if not model_path.exists():
                    continue
                
                try:
                    model = load_hmm_model_json(model_path)
                    
                    # Predict states
                    states = predict_states_for_sequences(seq_data, model, model_type)
                    
                    if states:
                        # Store results
                        key = f"{model_type}_n{n_components}"
                        file_results[key] = states
                        
                        # Calculate state distribution
                        state_counts = np.bincount(states, minlength=n_components)
                        state_percentages = state_counts / len(states) * 100
                        
                        # Store state percentages for patient stats
                        for state_idx in range(n_components):
                            state_key = f"{model_type}_n{n_components}_state_{state_idx}"
                            state_percentages_dict[state_key] = state_percentages[state_idx]
                        
                        # Create individual plot for this CSV file
                        plot_title = f"{csv_file.stem}\n{model_type.replace('_', ' ').title()} (n={n_components})"
                        plot_path = per_csv_output / f"{csv_file.stem}_{model_type}_n{n_components}_states.svg"
                        
                        create_state_distribution_plot_single(
                            state_percentages, 
                            n_components, 
                            plot_path, 
                            plot_title,
                            model_type
                        )
                    
                    del states
                    del model
                    
                except Exception as e:
                    continue
        
        # Return results only if we have file_results
        if file_results:
            return {
                'csv_name': csv_file.name,
                'patient_id': patient_id,
                'file_path': str(csv_file),
                'results': file_results,
                'n_tracks': len(tracks),
                'state_percentages': state_percentages_dict
            }
        return None
        
    except Exception as e:
        return None


# OLD analyze_per_csv_file - DEPRECATED - Using new version with advanced visualizations at line ~777
# This old version has been replaced with the new implementation that includes:
# - 3D clustering visualizations
# - Ternary plots for 3-state distributions  
# - Violin plots, KDE plots
# - Correlation heatmaps
# - Hierarchical dendrograms
# - Statistical tests
# See the NEW analyze_per_csv_file function at approximately line 777


def create_accuracy_aic_barplots(cross_dataset_results, output_folder):
    """Create publication-quality barplots for accuracy and AIC across all receptors.
    
    For CROSS-RECEPTOR evaluation:
    - Generates one plot per receptor showing n=3 vs n=4 model accuracy & AIC
    - Shows step_lengths feature comparison
    - Data structure: {receptor: {model_type: {n_key: {accuracy_vs_cell_lines, criteria, ...}}}}
    
    For CROSS-DATASET evaluation (if passed):
    - Creates combined comparison plots across datasets
    - Data structure: {dataset: {model_type: {n_key: {accuracy, aic, ...}}}}
    
    Parameters
    ----------
    cross_dataset_results : dict
        Results from cross-receptor or cross-dataset evaluation
    output_folder : Path
        Directory to save output figures
    """
    if not cross_dataset_results:
        print("⚠ No results available for barplots")
        return
    
    print(f"\n{'='*80}")
    print("CREATING ACCURACY & AIC BARPLOTS")
    print(f"{'='*80}")
    
    # Debug: Show what we received
    print(f"Input data structure:")
    print(f"  Number of items: {len(cross_dataset_results)}")
    first_key = list(cross_dataset_results.keys())[0]
    print(f"  First item: {first_key}")
    first_val = cross_dataset_results[first_key]
    if isinstance(first_val, dict):
        print(f"    Sub-keys: {list(first_val.keys())[:3]}")
    
    # Create paper figures folder
    paper_folder = output_folder / 'paper_figures'
    paper_folder.mkdir(parents=True, exist_ok=True)
    
    # Extract data - handle both cross-receptor and cross-dataset structures
    all_plots_data = {}
    
    for item_name, item_results in cross_dataset_results.items():
        if not isinstance(item_results, dict):
            print(f"  Skipping {item_name}: not a dict")
            continue
            
        for model_type, model_results in item_results.items():
            if not isinstance(model_results, dict):
                print(f"  Skipping {item_name}/{model_type}: not a dict")
                continue
            
            # Skip if has 'error' key (failed result)
            if 'error' in model_results:
                print(f"  Skipping {item_name}/{model_type}: has error - {model_results.get('error', 'unknown')}")
                continue
            
            # Get n3 and n4 results
            n3_key = 'n3'
            n4_key = 'n4'
            
            if n3_key not in model_results or n4_key not in model_results:
                print(f"  Skipping {item_name}/{model_type}: missing n3 or n4")
                continue
            
            n3_data = model_results[n3_key]
            n4_data = model_results[n4_key]
            
            # Skip if data has errors
            if 'error' in n3_data or 'error' in n4_data:
                print(f"  Skipping {item_name}/{model_type}: n3 or n4 has error")
                continue
            
            # Get accuracy (look for cross-receptor or cross-dataset key)
            accuracy_key = None
            for key in ['accuracy_vs_cell_lines', 'accuracy_vs_ground_truth']:
                if key in n3_data and key in n4_data:
                    accuracy_key = key
                    break
            
            if accuracy_key is None:
                print(f"  Skipping {item_name}/{model_type}: missing accuracy key")
                print(f"    n3 keys: {list(n3_data.keys())}")
                continue
            
            # Extract accuracy (should already be 0-100, not 0-1)
            acc_n3 = n3_data.get(accuracy_key, np.nan)
            acc_n4 = n4_data.get(accuracy_key, np.nan)
            
            # If accuracy is decimal (0-1), convert to percentage
            if pd.notna(acc_n3) and acc_n3 <= 1.0:
                acc_n3 = acc_n3 * 100
            if pd.notna(acc_n4) and acc_n4 <= 1.0:
                acc_n4 = acc_n4 * 100
            
            # Get AIC (check for nested criteria structure)
            aic_n3 = np.nan
            aic_n4 = np.nan
            
            # Try nested structure first (cross-receptor)
            if 'cell_lines_criteria' in n3_data:
                aic_n3 = n3_data['cell_lines_criteria'].get('aic', np.nan)
            elif 'receptor_criteria' in n3_data:
                aic_n3 = n3_data['receptor_criteria'].get('aic', np.nan)
            else:
                aic_n3 = n3_data.get('aic', np.nan)
                
            if 'cell_lines_criteria' in n4_data:
                aic_n4 = n4_data['cell_lines_criteria'].get('aic', np.nan)
            elif 'receptor_criteria' in n4_data:
                aic_n4 = n4_data['receptor_criteria'].get('aic', np.nan)
            else:
                aic_n4 = n4_data.get('aic', np.nan)
            
            # Skip if missing critical data
            if np.isnan(acc_n3) or np.isnan(acc_n4) or np.isnan(aic_n3) or np.isnan(aic_n4):
                print(f"  Skipping {item_name}/{model_type}: missing data (acc_n3={acc_n3}, acc_n4={acc_n4}, aic_n3={aic_n3}, aic_n4={aic_n4})")
                continue
            
            plot_key = f"{item_name}_{model_type}"
            all_plots_data[plot_key] = {
                'item': item_name,
                'model_type': model_type,
                'n3_accuracy': acc_n3,
                'n3_aic': aic_n3,
                'n4_accuracy': acc_n4,
                'n4_aic': aic_n4
            }
    
    if not all_plots_data:
        print("⚠ No valid data found for creating barplots")
        return
    
    print(f"✓ Found data for {len(all_plots_data)} item-model combinations")
    
    # Create individual plots for each item (receptor or dataset)
    items = set([item['item'] for item in all_plots_data.values()])
    model_types = set([item['model_type'] for item in all_plots_data.values()])
    
    print(f"\nCreating individual plots for {len(items)} items...")
    for item_name in sorted(items):
        for model_type in sorted(model_types):
            plot_key = f"{item_name}_{model_type}"
            
            if plot_key not in all_plots_data:
                continue
            
            data = all_plots_data[plot_key]
            
            # Create figure with two subplots
            fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.5))
            
            # Bar positioning
            x_positions = np.array([0])
            width = 0.35
            
            # Colors
            color_n3 = '#1f77b4'  # Blue
            color_n4 = '#ff7f0e'  # Orange
            
            # Accuracy data
            acc_n3 = data['n3_accuracy']
            acc_n4 = data['n4_accuracy']
            
            # AIC data
            aic_n3 = data['n3_aic']
            aic_n4 = data['n4_aic']
            
            # ===== LEFT PLOT: ACCURACY =====
            bars1 = ax1.bar(x_positions - width/2, [acc_n3], width, 
                           label='3 states', color=color_n3, alpha=0.85, 
                           edgecolor='black', linewidth=1.5)
            bars2 = ax1.bar(x_positions + width/2, [acc_n4], width,
                           label='4 states', color=color_n4, alpha=0.85,
                           edgecolor='black', linewidth=1.5)
            
            # Add accuracy percentages on bars
            ax1.text(bars1[0].get_x() + bars1[0].get_width()/2., acc_n3 + 2,
                    f'{acc_n3:.1f}%',
                    ha='center', va='bottom', fontsize=FONT_SIZES['label'], fontweight='bold')
            ax1.text(bars2[0].get_x() + bars2[0].get_width()/2., acc_n4 + 2,
                    f'{acc_n4:.1f}%',
                    ha='center', va='bottom', fontsize=FONT_SIZES['label'], fontweight='bold')
            
            # Customize left plot
            ax1.set_xlabel('Model', fontsize=FONT_SIZES['label'], fontweight='bold')
            ax1.set_ylabel('Prediction Accuracy (%)', fontsize=FONT_SIZES['label'], fontweight='bold')
            ax1.set_title('Accuracy Comparison', fontsize=FONT_SIZES['label'], fontweight='bold', pad=10)
            ax1.set_xticks([0])
            ax1.set_xticklabels(['Step Lengths'], fontsize=FONT_SIZES['label'])
            ax1.set_ylim([0, 110])
            ax1.axhline(y=50, color='gray', linestyle='--', alpha=0.25, linewidth=1.5)
            ax1.grid(True, alpha=0.2, axis='y', linestyle='-', linewidth=0.5)
            ax1.legend(fontsize=FONT_SIZES['tick'], loc='upper right', framealpha=0.95)
            
            # ===== RIGHT PLOT: AIC =====
            bars3 = ax2.bar(x_positions - width/2, [aic_n3], width, 
                           label='3 states', color=color_n3, alpha=0.85, 
                           edgecolor='black', linewidth=1.5)
            bars4 = ax2.bar(x_positions + width/2, [aic_n4], width,
                           label='4 states', color=color_n4, alpha=0.85,
                           edgecolor='black', linewidth=1.5)
            
            # Add AIC scores on bars
            ax2.text(bars3[0].get_x() + bars3[0].get_width()/2., aic_n3 + abs(aic_n3)*0.02,
                    f'{aic_n3:.0f}',
                    ha='center', va='bottom', fontsize=FONT_SIZES['label'], fontweight='bold')
            ax2.text(bars4[0].get_x() + bars4[0].get_width()/2., aic_n4 + abs(aic_n4)*0.02,
                    f'{aic_n4:.0f}',
                    ha='center', va='bottom', fontsize=FONT_SIZES['label'], fontweight='bold')
            
            # Customize right plot
            ax2.set_xlabel('Model', fontsize=FONT_SIZES['label'], fontweight='bold')
            ax2.set_ylabel('AIC Score', fontsize=FONT_SIZES['label'], fontweight='bold')
            ax2.set_title('AIC Comparison (Lower is Better)', fontsize=FONT_SIZES['label'], fontweight='bold', pad=10)
            ax2.set_xticks([0])
            ax2.set_xticklabels(['Step Lengths'], fontsize=FONT_SIZES['label'])
            ax2.grid(True, alpha=0.2, axis='y', linestyle='-', linewidth=0.5)
            ax2.legend(fontsize=FONT_SIZES['tick'], loc='upper right', framealpha=0.95)
            
            # Overall title
            fig.suptitle(f'{item_name}: HMM Model Comparison (3-State vs 4-State)', 
                        fontsize=FONT_SIZES['tick'], fontweight='bold', y=0.98)
            
            plt.tight_layout()
            
            # Save figures
            safe_name = item_name.lower().replace(' ', '_').replace('(', '').replace(')', '')
            safe_model = model_type.lower().replace(' ', '_')
            
            png_file = paper_folder / f'{safe_name}_{safe_model}_accuracy_aic.png'
            svg_file = paper_folder / f'{safe_name}_{safe_model}_accuracy_aic.svg'
            
            try:
                fig.savefig(png_file, dpi=300, bbox_inches='tight')
                fig.savefig(svg_file, format='svg', bbox_inches='tight')
                print(f"  ✓ Saved: {png_file.name}")
            except Exception as e:
                print(f"  ✗ Error saving {plot_key}: {e}")
            finally:
                plt.close(fig)
    
    # Create combined comparison plot (all items side-by-side, ONE plot per model type)
    print(f"\nCreating combined comparison plots (one per model type)...")
    
    for model_type in sorted(model_types):
        # Collect all items for this model type
        model_data = {k: v for k, v in all_plots_data.items() if v['model_type'] == model_type}
        
        if not model_data:
            continue
        
        items_in_plot = sorted(set([item['item'] for item in model_data.values()]))
        
        # IMPORTANT: Limit to avoid huge figures
        if len(items_in_plot) > 8:
            print(f"  ⚠ Skipping {model_type}: too many items ({len(items_in_plot)}), max 8")
            continue
        
        # Create figure - size depends on number of items
        n_items = len(items_in_plot)
        fig_width = max(12, n_items * 2.5)  # Scale width with number of items
        fig_height = 6
        
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(fig_width, fig_height))
        
        x_positions = np.arange(len(items_in_plot))
        width = 0.35
        
        color_n3 = '#1f77b4'
        color_n4 = '#ff7f0e'
        
        # Collect accuracy and AIC for all items
        accuracies_n3 = []
        accuracies_n4 = []
        aics_n3 = []
        aics_n4 = []
        
        for item_name in items_in_plot:
            plot_key = f"{item_name}_{model_type}"
            if plot_key in model_data:
                data = model_data[plot_key]
                accuracies_n3.append(data['n3_accuracy'])
                accuracies_n4.append(data['n4_accuracy'])
                aics_n3.append(data['n3_aic'])
                aics_n4.append(data['n4_aic'])
        
        # ===== LEFT: ACCURACY =====
        bars1 = ax1.bar(x_positions - width/2, accuracies_n3, width,
                       label='3 states', color=color_n3, alpha=0.85,
                       edgecolor='black', linewidth=1.5)
        bars2 = ax1.bar(x_positions + width/2, accuracies_n4, width,
                       label='4 states', color=color_n4, alpha=0.85,
                       edgecolor='black', linewidth=1.5)
        
        # Add values on bars
        for bar in bars1:
            height = bar.get_height()
            if height > 0:
                ax1.text(bar.get_x() + bar.get_width()/2., height + 1.5,
                        f'{height:.1f}%',
                        ha='center', va='bottom', fontsize=FONT_SIZES['annotation'], fontweight='bold')
        
        for bar in bars2:
            height = bar.get_height()
            if height > 0:
                ax1.text(bar.get_x() + bar.get_width()/2., height + 1.5,
                        f'{height:.1f}%',
                        ha='center', va='bottom', fontsize=FONT_SIZES['annotation'], fontweight='bold')
        
        ax1.set_xlabel('Item', fontsize=FONT_SIZES['label'], fontweight='bold')
        ax1.set_ylabel('Prediction Accuracy (%)', fontsize=FONT_SIZES['label'], fontweight='bold')
        ax1.set_title(f'Accuracy Comparison', fontsize=FONT_SIZES['label'], fontweight='bold', pad=10)
        ax1.set_xticks(x_positions)
        ax1.set_xticklabels(items_in_plot, fontsize=FONT_SIZES['tick'], rotation=45 if len(items_in_plot) > 4 else 0, ha='right')
        ax1.set_ylim([0, 110])
        ax1.grid(True, alpha=0.2, axis='y', linestyle='-', linewidth=0.5)
        ax1.legend(fontsize=FONT_SIZES['tick'], loc='upper right', framealpha=0.95)
        
        # ===== RIGHT: AIC =====
        bars3 = ax2.bar(x_positions - width/2, aics_n3, width,
                       label='3 states', color=color_n3, alpha=0.85,
                       edgecolor='black', linewidth=1.5)
        bars4 = ax2.bar(x_positions + width/2, aics_n4, width,
                       label='4 states', color=color_n4, alpha=0.85,
                       edgecolor='black', linewidth=1.5)
        
        # Add values on bars
        for bar in bars3:
            height = bar.get_height()
            if height != 0:
                ax2.text(bar.get_x() + bar.get_width()/2., height + abs(height)*0.01,
                        f'{height:.0f}',
                        ha='center', va='bottom', fontsize=FONT_SIZES['annotation'], fontweight='bold')
        
        for bar in bars4:
            height = bar.get_height()
            if height != 0:
                ax2.text(bar.get_x() + bar.get_width()/2., height + abs(height)*0.01,
                        f'{height:.0f}',
                        ha='center', va='bottom', fontsize=FONT_SIZES['annotation'], fontweight='bold')
        
        ax2.set_xlabel('Item', fontsize=FONT_SIZES['label'], fontweight='bold')
        ax2.set_ylabel('AIC Score', fontsize=FONT_SIZES['label'], fontweight='bold')
        ax2.set_title(f'AIC Comparison (Lower is Better)', fontsize=FONT_SIZES['label'], fontweight='bold', pad=10)
        ax2.set_xticks(x_positions)
        ax2.set_xticklabels(items_in_plot, fontsize=FONT_SIZES['tick'], rotation=45 if len(items_in_plot) > 4 else 0, ha='right')
        ax2.grid(True, alpha=0.2, axis='y', linestyle='-', linewidth=0.5)
        ax2.legend(fontsize=FONT_SIZES['tick'], loc='upper right', framealpha=0.95)
        
        fig.suptitle(f'All Items: HMM Model Comparison ({model_type.replace("_", " ").title()})', 
                    fontsize=FONT_SIZES['tick'], fontweight='bold', y=0.98)
        
        plt.tight_layout()
        
        safe_model = model_type.lower().replace(' ', '_')
        png_file = paper_folder / f'all_items_{safe_model}_accuracy_aic.png'
        svg_file = paper_folder / f'all_items_{safe_model}_accuracy_aic.svg'
        
        try:
            fig.savefig(png_file, dpi=300, bbox_inches='tight')
            fig.savefig(svg_file, format='svg', bbox_inches='tight')
            print(f"  ✓ Saved: {png_file.name}")
        except Exception as e:
            print(f"  ✗ Error saving {model_type} combined plot: {e}")
        finally:
            plt.close(fig)
    
    # Print summary table
    print(f"\n{'='*100}")
    print("ACCURACY & AIC SUMMARY TABLE")
    print(f"{'='*100}")
    
    summary_data = []
    for plot_key in sorted(all_plots_data.keys()):
        data = all_plots_data[plot_key]
        summary_data.append({
            'Item': data['item'],
            'Model Type': data['model_type'].replace('_', ' ').title(),
            'n=3 Accuracy (%)': f"{data['n3_accuracy']:.1f}",
            'n=3 AIC': f"{data['n3_aic']:.0f}",
            'n=4 Accuracy (%)': f"{data['n4_accuracy']:.1f}",
            'n=4 AIC': f"{data['n4_aic']:.0f}"
        })
    
    summary_df = pd.DataFrame(summary_data)
    print(summary_df.to_string(index=False))
    
    csv_file = paper_folder / 'accuracy_aic_summary.csv'
    summary_df.to_csv(csv_file, index=False)
    print(f"\n✓ Saved summary: {csv_file.name}")
    
    print(f"\n{'='*100}")
    print(f"✓ All plots saved to: {paper_folder}")
    print(f"{'='*100}")


def main():
    # Define paths
    input_folder = Path(r'D:\000 - Data Tijmen')
    model_folder = Path(r'C:\Users\20203080\OneDrive - TU Eindhoven\Documents\Uni\Thesis\Scripts\DeepSPT\_Data\Simulated_diffusion_tracks')
    output_folder = Path(r'C:\Users\20203080\OneDrive - TU Eindhoven\Documents\Uni\Thesis\Scripts\comparative_analysis')
    output_folder.mkdir(exist_ok=True, parents=True)

    print("="*80)
    print("HMM STATE DISTRIBUTION ANALYSIS")
    print("="*80)
    print("\nCONFIGURATION:")
    print(f"  PAPER_FIGURES_ONLY: {PAPER_FIGURES_ONLY}")
    print(f"  SKIP_PER_CSV_ANALYSIS: {SKIP_PER_CSV_ANALYSIS}")
    print(f"  SKIP_CROSS_DATASET_EVALUATION: {SKIP_CROSS_DATASET_EVALUATION}")
    print(f"  SKIP_ADVANCED_VISUALIZATIONS: {SKIP_ADVANCED_VISUALIZATIONS}")
    print("="*80)

    # If paper figures only mode, just run cross-dataset evaluation
    if PAPER_FIGURES_ONLY:
        print("\n>>> PAPER FIGURES ONLY MODE <<<")
        print("Skipping per-CSV analysis and advanced visualizations...")
        run_cross_dataset_evaluation_separately()
        return

    # Initialize cache
    cache = PredictionCache(output_folder)
    print(f"Cache initialized: {cache.cache_dir}")
    
    # Print cache summary
    cache_summary = cache.get_cache_summary()
    print(f"Cache contains {cache_summary['prediction_files']} prediction files, "
          f"{cache_summary['sequence_files']} sequence files "
          f"({cache_summary['total_size_mb']:.1f} MB total)")
    
    # Define datasets
    datasets = [
        {
            'name': 'Pleural Samples',
            'file_key': 'pleural_samples',
            'pattern': "Pleural Samples/Analysis/**/ROI_C1_*.csv"
        }
    ]
    
    # Component configurations to analyze
    component_configs = [3]
    
    # Model types to analyze
    model_types = ['step_lengths', 'diffusion_speeds']
    framerate = 33.3  # Hz for diffusion speed calculations
    
    print("="*80)
    print("HMM STATE DISTRIBUTION ANALYSIS (Memory Efficient)")
    print("="*80)
    print("Processing datasets one at a time with caching...")
    
    # Check cache status for all datasets first
    print(f"\n{'='*60}")
    print("CACHE STATUS SUMMARY")
    print(f"{'='*60}")
    
    datasets_to_process = []
    datasets_fully_cached = []
    
    for dataset in datasets:
        cache_status = cache.check_dataset_cache_status(dataset['name'], model_types, component_configs)
        
        if cache_status['all_predictions_cached']:
            datasets_fully_cached.append(dataset['name'])
            print(f"✓ {dataset['name']}: All predictions cached (will skip data loading)")
        else:
            datasets_to_process.append(dataset['name'])
            missing_count = len(cache_status['missing_predictions'])
            total_count = len(model_types) * len(component_configs)
            print(f"⚠ {dataset['name']}: {missing_count}/{total_count} predictions missing")
            if not cache_status['sequences_cached']:
                print(f"   - Sequences also need to be processed")
    
    if datasets_fully_cached:
        print(f"\nDatasets with complete cache: {len(datasets_fully_cached)}")
        print("These will use cached predictions only (much faster).")
    
    if datasets_to_process:
        print(f"\nDatasets requiring processing: {len(datasets_to_process)}")
        print("These will load CSV files and run HMM predictions.")
    
    # Store model comparison results
    all_comparisons = {}
    
    # Analyze per CSV file for pleural samples
    dataset = datasets[0]  # Only pleural samples
    csv_results = analyze_per_csv_file(
        input_folder, 
        dataset['pattern'], 
        model_folder, 
        output_folder, 
        cache, 
        model_types, 
        component_configs, 
        framerate
    )
    
    # Phase 2: Collect cached predictions for comparative plots (skip for per-CSV analysis)
    print(f"\n{'='*60}")
    print("PHASE 2: SKIPPED (Per-CSV analysis completed)")
    print(f"{'='*60}")
    
    # Phase 3: Cross-dataset evaluation (skip for per-CSV analysis)
    print(f"\n{'='*60}")
    print("PHASE 3: SKIPPED (Per-CSV analysis completed)")
    print(f"{'='*60}")
    
    # Create model comparison summary (skip for per-CSV analysis)
    print(f"\n{'='*60}")
    print("PHASE 4: SKIPPED (Per-CSV analysis completed)")
    print(f"{'='*60}")
    print("Per-CSV analysis completed successfully!")
    print(f"Results saved to: {output_folder}/per_csv_analysis/")
    
    print("\n" + "="*80)
    print("ANALYSIS COMPLETE!")
    print("="*80)
    print("Per-CSV state distribution analysis completed for pleural samples.")
    print("Results include individual CSV file analyses and patient comparisons.")


if __name__ == '__main__':
    import sys
    from pathlib import Path as _Path

    # Check if user wants to run cross-dataset evaluation separately
    run_cross_dataset_evaluation_separately()
  
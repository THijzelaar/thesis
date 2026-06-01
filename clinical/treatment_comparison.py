"""
Treatment Comparison Analysis

Consolidated imports and analysis functions for multi-receptor treatment comparisons.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import os
import re
import json
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler, QuantileTransformer, RobustScaler
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.metrics import silhouette_score
from scipy import stats
from scipy.stats import f_oneway, kruskal
import umap
import umap.plot

# Import from utils
from utils import (
    FP_NAMES, TREATED_PATIENTS, UNTREATED_PATIENTS, TREATMENT_PAIRS, RECEPTORS,
    PATIENT_MUTATIONS,
    load_patient_data, load_fingerprint_data, create_roi_level_dataframe,
    clear_cache,
    plot_umap_clustering, plot_patient_comparison, setup_plot_style,
    compare_distributions, rank_features_by_discriminability
)
from utils.constants import (
    PATIENT_LEUKEMIA_SUBTYPES, PATIENT_CELL_TYPES, ALL_MUTATIONS, ALL_CELL_TYPES,
    ALL_LEUKEMIA_SUBTYPES
)
from utils.color_config import (
    PATIENT_COLORS, get_patient_color, get_patient_colormap, 
    get_patient_colors_as_list, sort_patients_by_config_order
)
from utils.config import leukemia_split_results, output_treatment

warnings.filterwarnings('ignore')
setup_plot_style('paper')

# NOTE: All constants are now imported from utils/constants.py for consistency
# Available: PATIENT_MUTATIONS, PATIENT_LEUKEMIA_SUBTYPES, PATIENT_CELL_TYPES,
#           ALL_MUTATIONS, ALL_CELL_TYPES, ALL_LEUKEMIA_SUBTYPES, TREATMENT_PAIRS, FP_NAMES

# ============================================================================
# ============================================================================
# METRIC UNIT INFERENCE
# ============================================================================

def infer_metric_unit(metric_name):
    """
    Infer the unit of a metric based on its name and biological meaning.
    Based on DeepSPT feature descriptions and single particle tracking conventions.
    
    Parameters:
    -----------
    metric_name : str
        The name of the metric
        
    Returns:
    --------
    str : The inferred unit, or empty string if no unit can be inferred
    """
    metric_lower = metric_name.lower()
    
    # Diffusion coefficients - µm²/s
    if any(keyword in metric_lower for keyword in ['_d_', '_d$', 'inst_msd_d', 'instd', '^d_', '^d$']):
        return 'µm²/s'
    
    # Velocity metrics - µm/s
    if any(keyword in metric_lower for keyword in ['velocity', 'speed']):
        return 'µm/s'
    
    # Distance/displacement/radius metrics - µm
    if any(keyword in metric_lower for keyword in ['avgsl', 'minsl', 'maxsl', 'sumsl', 'broadsl', 
                                                     'avgmsd', 'msd_', 'displacement', 'radius',
                                                     'step_length', 'confinement']):
        return 'µm'
    
    # Area metrics - µm²
    if any(keyword in metric_lower for keyword in ['area']) and 'volume' not in metric_lower:
        return 'µm²'
    
    # Volume metrics - µm³
    if any(keyword in metric_lower for keyword in ['volume']):
        return 'µm³'
    
    # Time/duration metrics - seconds (s) or frames
    if any(keyword in metric_lower for keyword in ['lifetime', 't0', 't1', 't2', 't3', 'duration', 'time']):
        return 's'
    
    # Angle/direction metrics - degrees
    if any(keyword in metric_lower for keyword in ['angle', 'theta', 'phi', 'turning', 'direction']):
        return '°'
    
    # Dimensionless metrics (ratios, fractions, probabilities, scaling exponents)
    dimensionless_keywords = [
        'alpha',           # Anomalous diffusion exponent
        'efficiency',      # Linearity ratio
        'logefficiency',   # Log of efficiency
        'fractaldim',      # Fractal dimension
        'gaussianity',     # Distribution measure
        'kurtosis',        # Distribution measure
        'msdratio',        # MSD scaling ratio
        'trappedness',     # Probability measure
        'pval',            # P-value
        'cov',             # Coefficient of variation
        'fraction',        # Fraction/percentage
        'perc_',           # Percentage
        'arrested',        # Arrested fraction
        'fast',            # Fast-moving fraction
        'corrdp',          # Correlation measure
        'signdp',          # Sign correlation
        'avgdp',           # Average dot product
        'meandp',          # Mean dot product
        'persistdp',       # Persistence measure
        'avgsigndp',       # Average sign
        'num_changepoints', # Count
        'sequence',        # Sequence encoding
        'extra'            # Extra parameter
    ]
    
    if any(keyword in metric_lower for keyword in dimensionless_keywords):
        return ''  # Dimensionless
    
    # Default: no unit
    return ''


def create_grouped_barplots_top_variable_metrics(df, feature_cols=None, output_dir="grouped_barplots_top_variable", top_n=20):
    """
    Create grouped bar plots for all patients, focusing on the metrics that differ the most between patients.
    Each plot shows the value of a metric for each patient (mean per patient).
    """
    import os
    os.makedirs(output_dir, exist_ok=True)
    if feature_cols is None:
        feature_cols = [col for col in df.columns if col not in ["patient_id", "treatment", "cell_line"] and df[col].dtype != 'O']
    # Compute mean per patient for each metric
    summary = df.groupby('patient_id')[feature_cols].mean().reset_index()
    # Select top_n most variable metrics between patients
    metric_vars = summary[feature_cols].var().sort_values(ascending=False)
    selected_metrics = metric_vars.head(top_n).index.tolist()
    # Plot grouped bar plots (batch in sets of 6)
    for i in range(0, len(selected_metrics), 6):
        metrics_batch = selected_metrics[i:i+6]
        fig, axes = plt.subplots(2, 3, figsize=(18, 8))
        axes = axes.flatten()
        for j, metric in enumerate(metrics_batch):
            ax = axes[j]
            # Use custom patient colors
            patient_palette = get_patient_colormap(summary['patient_id'].unique())
            sns.barplot(x='patient_id', y=metric, data=summary, ax=ax, palette=patient_palette)
            ax.set_title(metric)
            ax.set_xlabel('Patient')
            ax.set_ylabel('Mean Value')
            ax.tick_params(axis='x', rotation=45)
        for k in range(len(metrics_batch), 6):
            fig.delaxes(axes[k])
        plt.suptitle(f'Grouped Bar Plots (Top Variable Metrics) - Metrics {i+1} to {i+len(metrics_batch)}', fontsize=FONT_SIZES['annotation'], fontweight='bold')
        plt.tight_layout(rect=[0, 0.03, 1, 0.95])
        plt.savefig(os.path.join(output_dir, f'grouped_barplots_top_variable_{i//6+1}.png'), dpi=200)
        plt.close()
    print(f"Grouped bar plots (top variable metrics) saved to: {output_dir}")


def create_grouped_barplots_pre_post_patients(df, feature_cols=None, output_dir="grouped_barplots_pre_post", top_n=20):
    """
    Create grouped bar plots comparing pre-treatment (IDs ending with 'a') and
    post-treatment (IDs ending with 'b') patients for the top variable metrics.
    """
    import os
    os.makedirs(output_dir, exist_ok=True)
    if feature_cols is None:
        feature_cols = [col for col in df.columns if col not in ["patient_id", "treatment", "cell_line"] and df[col].dtype != 'O']

    # Split data into pre and post patients
    pre_df = df[df['patient_id'].astype(str).str.endswith('a')]
    post_df = df[df['patient_id'].astype(str).str.endswith('b')]

    if pre_df.empty and post_df.empty:
        raise ValueError("No pre or post treatment patients found with IDs ending 'a' or 'b'.")

    # Compute mean per patient
    pre_summary = pre_df.groupby('patient_id')[feature_cols].mean().reset_index()
    post_summary = post_df.groupby('patient_id')[feature_cols].mean().reset_index()

    # Combine summaries for variance calculation
    combined_summary = pd.concat([pre_summary, post_summary], ignore_index=True)
    metric_vars = combined_summary[feature_cols].var().sort_values(ascending=False)
    selected_metrics = metric_vars.head(top_n).index.tolist()

    # Plot each metric as grouped bar plot with patients grouped by pre/post
    for metric in selected_metrics:
        plt.figure(figsize=(14, 6))
        # melt summaries for plotting
        pre_plot = pre_summary[['patient_id', metric]].copy(); pre_plot['group'] = 'pre'
        post_plot = post_summary[['patient_id', metric]].copy(); post_plot['group'] = 'post'
        plot_df = pd.concat([pre_plot, post_plot], ignore_index=True)
        sns.barplot(x='patient_id', y=metric, hue='group', data=plot_df, palette=['#e74c3c', '#3498db'])
        plt.title(f'{metric} - mean per patient (pre vs post)')
        plt.xlabel('Patient ID')
        plt.ylabel('Mean value')
        plt.xticks(rotation=45)
        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, f'{metric}_pre_post_grouped.png'), dpi=200)
        plt.close()

    print(f"Pre vs Post grouped bar plots saved to: {output_dir}")


def create_mutation_metric_barplots(df, feature_cols=None, output_dir="mutation_metric_barplots", top_n=None):
    """
    Create grouped bar plots showing metrics for each mutation, with all mutations side-by-side.
    This allows direct comparison of how different mutations affect the same metric.
    
    Parameters:
    -----------
    df : pd.DataFrame
        Combined DataFrame with all ROI data (must have 'mutations' column)
    feature_cols : list, optional
        List of metrics to analyze. If None, uses all numeric columns except metadata.
    output_dir : str, optional
        Output directory for plots
    top_n : int, optional
        Number of most variable metrics to plot. If None, plots ALL metrics.
    """
    import os
    os.makedirs(output_dir, exist_ok=True)
    
    if feature_cols is None:
        feature_cols = [col for col in df.columns if col not in ["patient_id", "treatment", "cell_line", "mutations"] and df[col].dtype != 'O']
    
    # Check if mutations column exists
    if 'mutations' not in df.columns:
        print("WARNING: 'mutations' column not found in dataframe. Cannot create mutation-based plots.")
        return
    
    # Expand mutations: each row can have multiple mutations separated by comma
    # Create one row per mutation per original row
    df_expanded = []
    for idx, row in df.iterrows():
        mutations_str = row['mutations']
        if pd.isna(mutations_str) or mutations_str == 'None':
            mutations_list = ['Unknown']
        else:
            mutations_list = [m.strip() for m in str(mutations_str).split(',') if m.strip()]
        
        for mutation in mutations_list:
            row_copy = row.copy()
            row_copy['mutation'] = mutation
            df_expanded.append(row_copy)
    
    df_expanded = pd.DataFrame(df_expanded)
    
    # Calculate mean for each metric per mutation
    mutation_means = df_expanded.groupby('mutation')[feature_cols].mean()
    
    # Get mutations and sort them
    mutations = sorted(mutation_means.index.tolist())
    
    # If top_n is None, use all metrics; otherwise select top N most variable metrics
    if top_n is None:
        selected_metrics = feature_cols
        print(f"Creating mutation metric barplots for ALL {len(feature_cols)} metrics")
    else:
        metric_vars = df_expanded[feature_cols].std().sort_values(ascending=False)
        selected_metrics = metric_vars.head(top_n).index.tolist()
        print(f"Creating mutation metric barplots for top {top_n} most variable metrics")
    
    print(f"Mutations found: {mutations}")
    print(f"Number of metrics to plot: {len(selected_metrics)}")
    
    # Professional color palette - using a perceptually uniform palette
    # Using a professional blue-to-red color scheme from colorbrewer
    professional_colors = [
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
    
    # Create barplots for each metric
    for metric_idx, metric in enumerate(selected_metrics):
        fig, ax = plt.subplots(figsize=(14, 6))
        
        # Get data for this metric for all mutations
        metric_data = mutation_means.loc[mutations, metric].values
        
        # Create bar plot with all mutations side-by-side using professional colors
        colors = [professional_colors[i % len(professional_colors)] for i in range(len(mutations))]
        bars = ax.bar(range(len(mutations)), metric_data, color=colors, edgecolor='black', linewidth=1.2, alpha=0.85)
        
        # Customize plot with professional styling
        ax.set_xticks(range(len(mutations)))
        ax.set_xticklabels(mutations, rotation=45, ha='right', fontsize=FONT_SIZES['label'], fontweight='bold')
        ax.set_ylabel('Mean Value', fontsize=FONT_SIZES['label'], fontweight='bold')
        ax.set_xlabel('Mutation', fontsize=FONT_SIZES['label'], fontweight='bold')
        ax.set_title(f'{metric} - Comparison Across Mutations', fontsize=FONT_SIZES['subtitle'], fontweight='bold')
        
        # Add value labels on bars
        for i, (bar, value) in enumerate(zip(bars, metric_data)):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height(), 
                   f'{value:.3f}', ha='center', va='bottom', fontsize=FONT_SIZES['annotation'], fontweight='bold')
        
        # Professional styling
        ax.grid(axis='y', alpha=0.3, linestyle='--', linewidth=0.5)
        ax.set_axisbelow(True)
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        ax.spines['left'].set_linewidth(1.2)
        ax.spines['bottom'].set_linewidth(1.2)
        
        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, f'{metric_idx:03d}_{metric}_by_mutation.png'), dpi=200, bbox_inches='tight')
        plt.close()
        
        if (metric_idx + 1) % 10 == 0:
            print(f"  Processed {metric_idx + 1}/{len(selected_metrics)} metrics...")
    
    # Also create a summary heatmap showing all metrics x mutations
    fig, ax = plt.subplots(figsize=(14, 12))
    
    # Use all or top metrics for heatmap
    if top_n is None:
        heatmap_metrics = selected_metrics
    else:
        heatmap_metrics = selected_metrics[:min(25, len(selected_metrics))]
    
    heatmap_data = mutation_means.loc[mutations, heatmap_metrics].T
    
    # Normalize each metric row for better color visualization
    heatmap_normalized = (heatmap_data - heatmap_data.mean(axis=1).values.reshape(-1, 1)) / (heatmap_data.std(axis=1).values.reshape(-1, 1) + 1e-8)
    
    # Use a professional diverging colormap
    sns.heatmap(heatmap_normalized, cmap='RdBu_r', center=0, ax=ax, 
                cbar_kws={'label': 'Normalized Value (std from mean)'}, 
                annot=False, linewidths=0.5, linecolor='gray',
                xticklabels=True, yticklabels=True, square=False)
    
    ax.set_title('Mutation Metric Profile Summary (Normalized Values)', fontsize=FONT_SIZES['subtitle'], fontweight='bold', pad=20)
    ax.set_xlabel('Mutation', fontsize=FONT_SIZES['label'], fontweight='bold')
    ax.set_ylabel('Metric', fontsize=FONT_SIZES['label'], fontweight='bold')
    
    # Rotate labels for better readability
    plt.xticks(rotation=45, ha='right', fontweight='bold')
    plt.yticks(rotation=0, fontweight='bold')
    
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'mutations_metrics_heatmap_summary.png'), dpi=200, bbox_inches='tight')
    plt.close()
    
    # Create an additional detailed heatmap with all metrics if top_n was specified
    if top_n is not None and len(selected_metrics) > len(heatmap_metrics):
        fig, ax = plt.subplots(figsize=(14, len(selected_metrics)//2 + 5))
        
        heatmap_data_full = mutation_means.loc[mutations, selected_metrics].T
        heatmap_normalized_full = (heatmap_data_full - heatmap_data_full.mean(axis=1).values.reshape(-1, 1)) / (heatmap_data_full.std(axis=1).values.reshape(-1, 1) + 1e-8)
        
        sns.heatmap(heatmap_normalized_full, cmap='RdBu_r', center=0, ax=ax,
                    cbar_kws={'label': 'Normalized Value (std from mean)'},
                    annot=False, linewidths=0.3, linecolor='gray',
                    xticklabels=True, yticklabels=True, square=False)
        
        ax.set_title('Complete Mutation Metric Profile (All Selected Metrics)', fontsize=FONT_SIZES['subtitle'], fontweight='bold', pad=20)
        ax.set_xlabel('Mutation', fontsize=FONT_SIZES['label'], fontweight='bold')
        ax.set_ylabel('Metric', fontsize=FONT_SIZES['label'], fontweight='bold')
        
        plt.xticks(rotation=45, ha='right', fontweight='bold')
        plt.yticks(rotation=0, fontsize=FONT_SIZES['annotation'], fontweight='bold')
        
        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, 'mutations_metrics_heatmap_complete.png'), dpi=200, bbox_inches='tight')
        plt.close()
    
    print(f"[OK] Mutation metric barplots saved to: {output_dir}")
    print(f"  - Created {len(selected_metrics)} individual metric plots")
    print(f"  - Created summary heatmap")
    if top_n is not None and len(selected_metrics) > len(heatmap_metrics):
        print(f"  - Created complete heatmap with all metrics")


# --- BETWEEN-PATIENT METRIC VARIABILITY ANALYSIS ---
# (Imports consolidated at top of file)

def analyze_metric_variability_between_patients(df, feature_cols=None, top_n=10, output_dir="patient_metric_variability"):
    """
    Analyze which DeepSPT metrics differ the most between patients.
    Ranks metrics by ANOVA F-statistic and visualizes the top ones.

    """
    import os
    os.makedirs(output_dir, exist_ok=True)
    if feature_cols is None:
        feature_cols = [col for col in df.columns if col not in ["patient_id", "treatment", "cell_line"] and df[col].dtype != 'O']
    patient_ids = df['patient_id'].unique()
    metric_stats = []
    for metric in feature_cols:
        # Group values by patient
        groups = [df[df['patient_id'] == pid][metric].dropna().values for pid in patient_ids]
        # Only consider metrics with enough data
        if sum(len(g) > 0 for g in groups) < 2:
            continue
        # ANOVA F-statistic
        try:
            f_stat, p_val = f_oneway(*groups)
        except Exception:
            f_stat, p_val = np.nan, np.nan
        # Kruskal-Wallis H
        try:
            h_stat, h_p = kruskal(*groups)
        except Exception:
            h_stat, h_p = np.nan, np.nan
        metric_stats.append({
            'metric': metric,
            'anova_f': f_stat,
            'anova_p': p_val,
            'kruskal_h': h_stat,
            'kruskal_p': h_p
        })
    stats_df = pd.DataFrame(metric_stats)
    stats_df = stats_df.sort_values('anova_f', ascending=False)
    stats_df.to_csv(os.path.join(output_dir, "metric_variability_stats.csv"), index=False)
    print(f"Top {top_n} metrics that differ most between patients (by ANOVA F-statistic):")
    print(stats_df[['metric', 'anova_f', 'anova_p']].head(top_n))
    # Visualize top metrics
    top_metrics = stats_df['metric'].head(top_n)
    for metric in top_metrics:
        plt.figure(figsize=(12, 6))
        sns.boxplot(x='patient_id', y=metric, data=df, showfliers=False)
        plt.title(f"{metric} by Patient")
        plt.xticks(rotation=45)
        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, f"{metric}_by_patient.png"), dpi=200)
        plt.close()
    print(f"Plots and stats saved to: {output_dir}")
# Metric groups - organized mapping of metrics to conceptual groups
METRIC_GROUPS = {
    'Diffusion_Mobility': {
        'metrics': ['D', 'inst_msd_D', 'avgMSD', 'MSDratio', 'Efficiency', 'logEfficiency'],
        'description': 'Diffusion coefficients and mobility measures',
        'biological_meaning': 'Cell motility, membrane fluidity, cytoplasmic viscosity'
    },
    'Step_Length_Displacement': {
        'metrics': ['avgSL', 'minSL', 'maxSL', 'BroadnessSL', 'CoV', 'AvgDP', 'corrDP', 'signDP'],
        'description': 'Step size variability and displacement patterns',
        'biological_meaning': 'Force generation, adhesion strength, directional persistence'
    },
    'Motion_States': {
        'metrics': ['perc_ND', 'perc_DM', 'perc_CD', 'perc_SD', 'FractionSlow', 'FractionFast'],
        'description': 'Proportion of different motion states',
        'biological_meaning': 'Heterogeneity in cellular behavior, confinement by cytoskeleton or membrane'
    },
    'Temporal_Dynamics': {
        'metrics': ['Alpha', 'lifetime', 't0', 't1', 't2', 't3', 'num_changepoints'],
        'description': 'Temporal characteristics and persistence of motion',
        'biological_meaning': 'Memory effects, cytoskeletal reorganization, cell cycle effects'
    },
    'Confinement_Trapping': {
        'metrics': ['Trappedness', 'FractalDim', 'Volume'],
        'description': 'Spatial confinement and geometric constraints',
        'biological_meaning': 'Membrane organization, cytoskeletal barriers, organelle interactions'
    },
    'Statistical_Properties': {
        'metrics': ['Gaussianity', 'Kurtosis', 'pval', 'extra'],
        'description': 'Statistical deviation from normal diffusion',
        'biological_meaning': 'Non-Gaussian effects, rare events, anomalous behavior'
    },
    'Sequence_Patterns': {
        'metrics': ['meanSequence', 'medianSequence', 'maxSequence', 'minSequence', 'stdSequence', 'simSeq'],
        'description': 'Sequential patterns and similarity measures',
        'biological_meaning': 'Behavioral consistency, pattern recognition, state transitions'
    }
}

# Colors for each metric group (for consistent visualization)
GROUP_COLORS = {
    'Diffusion_Mobility': '#FF6B6B',           # Red
    'Step_Length_Displacement': '#4ECDC4',     # Teal
    'Motion_States': '#45B7D1',                # Blue
    'Temporal_Dynamics': '#96CEB4',            # Green
    'Confinement_Trapping': '#FFEAA7',         # Yellow
    'Statistical_Properties': '#DDA0DD',        # Plum
    'Sequence_Patterns': '#FFB347'             # Orange
}

# ============================================================================

# GLOBAL DATA CACHE - To avoid reloading data every time the script runs
# ============================================================================
_CACHED_PATIENT_DATA = None
_CACHED_DATAFRAME = None
_CACHED_FEATURE_COLS = None
_CACHE_ANALYSIS_FOLDER = None
def clear_data_cache():
    """Clear the cached data to force reloading. Wrapper for utils.data_loader.clear_cache()"""
    global _CACHED_PATIENT_DATA, _CACHED_DATAFRAME, _CACHED_FEATURE_COLS, _CACHE_ANALYSIS_FOLDER
    _CACHED_PATIENT_DATA = None
    _CACHED_DATAFRAME = None
    _CACHED_FEATURE_COLS = None
    _CACHE_ANALYSIS_FOLDER = None
    clear_cache()  # Also clear utils cache
    print("Data cache cleared. Next run will reload all data.")

# ============================================================================

def debug_file_structure(analysis_folder):
    """
    Debug function to understand the file structure and help with patient ID extraction.
    """
    print("\n" + "="*80)
    print("DEBUGGING FILE STRUCTURE")
    print("="*80)
    
    analysis_path = Path(analysis_folder)
    if not analysis_path.exists():
        print(f"ERROR: Analysis folder does not exist: {analysis_folder}")
        return
    
    csv_files = list(analysis_path.glob("**/*all_tracks_features*.csv"))
    
    print(f"Found {len(csv_files)} CSV files:")
    print("Analyzing path structure to extract patient IDs...")
    
    for i, csv_file in enumerate(csv_files[:10]):  # Show first 10 files
        relative_path = csv_file.relative_to(analysis_path)
        print(f"\nFile {i+1}: {csv_file.name}")
        print(f"  Full path: {relative_path}")
        print(f"  Path parts: {list(relative_path.parts)}")
        
        # Try different extraction methods
        import re
        for j, part in enumerate(relative_path.parts):
            patient_match = re.search(r'patient\s*(\d+[ab])', part, re.IGNORECASE)
            if patient_match:
                print(f"  -> Found 'Patient' pattern in part {j}: '{part}' -> {patient_match.group(1).upper()}")
            
            standalone_match = re.search(r'^(\d+[ab])$', part, re.IGNORECASE)
            if standalone_match:
                print(f"  -> Found standalone pattern in part {j}: '{part}' -> {standalone_match.group(1).upper()}")
            
            embedded_match = re.search(r'(\d+[ab])', part, re.IGNORECASE)
            if embedded_match:
                print(f"  -> Found embedded pattern in part {j}: '{part}' -> {embedded_match.group(1).upper()}")
    
    if len(csv_files) > 10:
        print(f"\n... and {len(csv_files) - 10} more files")
    
    print(f"\nPatient IDs defined in PATIENT_MUTATIONS: {list(PATIENT_MUTATIONS.keys())}")
    print("="*80)

def get_patient_base_id(patient_id):
    """Extract base patient ID (e.g., '1A' -> '1', '3B' -> '3')"""
    return ''.join([c for c in patient_id if c.isdigit()])

def is_pre_treatment(patient_id):
    """Check if patient ID represents pre-treatment (ends with 'A')"""
    return patient_id.endswith('A')

def is_post_treatment(patient_id):
    """Check if patient ID represents post-treatment (ends with 'B')"""
    return patient_id.endswith('B')

def get_treatment_status(patient_id):
    """Get treatment status as string"""
    if is_pre_treatment(patient_id):
        return 'Pre-Treatment'
    elif is_post_treatment(patient_id):
        return 'Post-Treatment'
    else:
        return 'Unknown'

def load_patient_data(analysis_folder):
    """
    Load ROI data for all patients from analysis folder.
    Similar to cluster_tracks_and_cells.py but focused on patient comparison.
    
    Parameters:
    -----------
    analysis_folder : str or Path
        Path to the analysis folder containing CSV files
        
    Returns:
    --------
    dict : Dictionary with patient data
    """
    print("="*80)
    print("LOADING PATIENT DATA FOR TREATMENT COMPARISON")
    print("="*80)
    print(f"Analysis folder: {analysis_folder}")
    
    analysis_path = Path(analysis_folder)
    if not analysis_path.exists():
        print(f"ERROR: Analysis folder does not exist: {analysis_folder}")
        return {}
    
    # Search for all all_tracks_features.csv files
    csv_files = list(analysis_path.glob("**/*all_tracks_features*.csv"))
    
    if not csv_files:
        print("No all_tracks_features.csv files found!")
        return {}
    
    print(f"Found {len(csv_files)} CSV files:")
    for csv_file in csv_files:
        print(f"  - {csv_file.relative_to(analysis_path)}")
    
    patient_data = {}
    
    for csv_file in csv_files:
        try:
            # Extract patient/sample name from path - more flexible approach
            relative_path = csv_file.relative_to(analysis_path)
            path_parts = list(relative_path.parts)
            
            print(f"\nAnalyzing path: {relative_path}")
            print(f"Path parts: {path_parts}")
            
            # Look for patient ID in path parts (case-insensitive)
            patient_id = None
            
            # Method 1: Look for "Patient XY" pattern in any path part
            import re
            for part in path_parts:
                # Look for patterns like "Patient 1A", "patient 2b", etc.
                patient_match = re.search(r'patient\s*(\d+[ab])', part, re.IGNORECASE)
                if patient_match:
                    patient_id = patient_match.group(1).upper()  # e.g., "1A", "2B"
                    print(f"  Found patient ID from 'Patient' pattern: {patient_id}")
                    break
                
                # Look for patterns like "1A", "2B" etc. (standalone)
                standalone_match = re.search(r'^(\d+[ab])$', part, re.IGNORECASE)
                if standalone_match:
                    patient_id = standalone_match.group(1).upper()
                    print(f"  Found patient ID from standalone pattern: {patient_id}")
                    break
                
                # Look for patterns within folder names containing numbers and letters
                embedded_match = re.search(r'(\d+[ab])', part, re.IGNORECASE)
                if embedded_match:
                    patient_id = embedded_match.group(1).upper()
                    print(f"  Found patient ID from embedded pattern: {patient_id}")
                    break
            
            # Fallback: use the first folder level if no pattern found
            if patient_id is None:
                patient_id = path_parts[0]
                print(f"  Using fallback patient ID: {patient_id}")
            
            # Extract ROI name from filename
            roi_name = csv_file.stem.replace('_all_tracks_features', '').replace('all_tracks_features', '')
            if not roi_name:
                roi_name = f"ROI_{csv_file.stem}"
            
            print(f"Processing {patient_id}/{roi_name}...")
            
            # Check if this patient ID matches any in our mutation dictionary
            if patient_id not in PATIENT_MUTATIONS:
                print(f"  WARNING: Patient ID '{patient_id}' not found in PATIENT_MUTATIONS dictionary")
                print(f"  Available patient IDs: {list(PATIENT_MUTATIONS.keys())}")
            else:
                print(f"  [OK] Patient ID '{patient_id}' found in mutation data")
            
            # Load the CSV
            roi_data = pd.read_csv(csv_file)
            
            if len(roi_data) == 0:
                print(f"  Skipping: empty file")
                continue
            
            print(f"  Loaded: {len(roi_data)} tracks, {roi_data.shape[1]} columns")
            
            # Handle CSV structure with proper column names from FP_NAMES and confinement_ratio
            # NEW FORMAT: Column names are already in the CSV file (no columns_to_skip needed)
            print(f"  CSV columns (first 10): {list(roi_data.columns[:10])}")
            
            # Check if columns are already named with FP_NAMES (new format)
            if any(col in roi_data.columns for col in FP_NAMES):
                print(f"  [OK] Found proper column names from FP_NAMES (new format)")
                # Extract feature columns (all FP_NAMES that exist, including confinement_ratio)
                feature_cols = [col for col in FP_NAMES if col in roi_data.columns]
                print(f"  [OK] Extracted {len(feature_cols)} feature columns from FP_NAMES")
                
                roi_data_mapped = roi_data[feature_cols].copy()
            
            # Fall back to old format for backwards compatibility (should not be needed for new data)
            elif roi_data.shape[1] >= 5:
                print(f"  Warning: Old CSV format detected, attempting conversion...")
                # Extract only the feature columns (starting from column 5)
                feature_columns = roi_data.iloc[:, 5:]  # Skip first 5 metadata columns
                
                # Map to FP_NAMES
                n_features_available = feature_columns.shape[1]
                n_features_to_use = min(n_features_available, len(FP_NAMES))
                
                print(f"  Available features: {n_features_available}, mapping to {n_features_to_use} FP_NAMES")
                
                if n_features_to_use > 0:
                    # Create DataFrame with FP_NAMES as column names
                    roi_data_mapped = pd.DataFrame(
                        feature_columns.iloc[:, :n_features_to_use].values, 
                        columns=FP_NAMES[:n_features_to_use]
                    )
                    print(f"  [OK] Mapped {n_features_to_use} features to FP_NAMES")
                else:
                    print(f"  ERROR: No features available to map")
                    continue
            else:
                print(f"  ERROR: CSV has only {roi_data.shape[1]} columns, expected at least 5 (metadata) + features")
                continue
            
            # Calculate statistics for each numerical column (mean, median, std)
            roi_stats = {
                'patient_id': patient_id,
                'roi_name': roi_name,
                'full_roi_name': f"{patient_id}_{roi_name}",
                'n_tracks': len(roi_data_mapped)
            }
            
            # Calculate mean, median, std for each feature using FP_NAMES
            for col in roi_data_mapped.columns:
                if roi_data_mapped[col].dtype in ['float64', 'int64', 'float32', 'int32']:
                    clean_values = roi_data_mapped[col].dropna()
                    clean_values = clean_values[np.isfinite(clean_values)]
                    
                    if len(clean_values) > 0:
                        roi_stats[f'{col}_mean'] = float(clean_values.mean())
                        roi_stats[f'{col}_median'] = float(clean_values.median())
                        roi_stats[f'{col}_std'] = float(clean_values.std()) if len(clean_values) > 1 else 0.0
                    else:
                        roi_stats[f'{col}_mean'] = 0.0
                        roi_stats[f'{col}_median'] = 0.0
                        roi_stats[f'{col}_std'] = 0.0
            
            # Add metadata
            roi_stats['treatment_status'] = get_treatment_status(patient_id)
            roi_stats['base_patient_id'] = get_patient_base_id(patient_id)
            roi_stats['is_pre_treatment'] = is_pre_treatment(patient_id)
            roi_stats['is_post_treatment'] = is_post_treatment(patient_id)
            
            # Add mutation data
            mutations = PATIENT_MUTATIONS.get(patient_id, [])
            roi_stats['mutations'] = ','.join(mutations) if mutations else 'None'
            roi_stats['n_mutations'] = len(mutations)
            
            # Add individual mutation flags
            for mutation in ALL_MUTATIONS:
                roi_stats[f'has_{mutation}'] = mutation in mutations
            
            # Add cell type data
            cell_types = PATIENT_CELL_TYPES.get(patient_id, [])
            roi_stats['cell_types'] = ','.join(cell_types) if cell_types else 'None'
            roi_stats['n_cell_types'] = len(cell_types)
            
            # Add individual cell type flags
            for cell_type in ALL_CELL_TYPES:
                roi_stats[f'has_{cell_type}'] = cell_type in cell_types
            
            # Add leukemia subtype data
            leukemia_subtype = PATIENT_LEUKEMIA_SUBTYPES.get(patient_id, 'Unknown')
            roi_stats['leukemia_subtype'] = leukemia_subtype
            
            # Add individual leukemia subtype flags
            for subtype in ALL_LEUKEMIA_SUBTYPES:
                roi_stats[f'is_{subtype}'] = leukemia_subtype == subtype
            
            # Store data
            if patient_id not in patient_data:
                patient_data[patient_id] = []
            patient_data[patient_id].append(roi_stats)
            
        except Exception as e:
            print(f"  Error processing {csv_file}: {e}")
            continue
    
    if not patient_data:
        print("No valid patient data found!")
        return {}
    
    print(f"\n" + "="*80)
    print("PATIENT DATA LOADING COMPLETED")
    print("="*80)
    print(f"Loaded data for {len(patient_data)} patients:")
    for patient_id, rois in patient_data.items():
        status = get_treatment_status(patient_id)
        mutations = PATIENT_MUTATIONS.get(patient_id, [])
        cell_types = PATIENT_CELL_TYPES.get(patient_id, [])
        print(f"  {patient_id} ({status}): {len(rois)} ROIs, mutations: {mutations}, cells: {cell_types}")
    
    return patient_data

def create_combined_dataframe(patient_data):
    """
    Create a combined DataFrame from all patient ROI data.
    
    Parameters:
    -----------
    patient_data : dict
        Dictionary of patient data from load_patient_data
        
    Returns:
    --------
    pd.DataFrame : Combined DataFrame with all ROI data
    """
    all_rois = []
    for patient_id, roi_list in patient_data.items():
        all_rois.extend(roi_list)
    
    df = pd.DataFrame(all_rois)
    print(f"Created combined DataFrame: {len(df)} ROIs from {len(patient_data)} patients")
    return df

def get_feature_columns(df, include_n_tracks=False):
    """
    Extract feature columns from the DataFrame.
    Returns the FP_NAMES + confinement_ratio columns with statistical suffixes (_mean, _median, _std) that are available.
    
    Parameters:
    -----------
    df : pd.DataFrame
        Combined DataFrame
    include_n_tracks : bool
        Whether to include 'n_tracks' as a feature column
        
    Returns:
    --------
    list : List of feature column names
    """
    # Get columns that match FP_NAMES with statistical suffixes
    feature_cols = []
    
    # Add FP_NAMES columns with suffixes
    for fp_name in FP_NAMES:
        for suffix in ['_mean', '_median', '_std']:
            col_name = f"{fp_name}{suffix}"
            if col_name in df.columns:
                feature_cols.append(col_name)
    
    # Add confinement_ratio with suffixes if present
    for suffix in ['_mean', '_median', '_std']:
        col_name = f"confinement_ratio{suffix}"
        if col_name in df.columns:
            feature_cols.append(col_name)
    
    # Optionally include n_tracks
    if include_n_tracks and 'n_tracks' in df.columns:
        feature_cols.append('n_tracks')
    
    print(f"Found {len(feature_cols)} valid feature columns from FP_NAMES + confinement_ratio")
    if len(feature_cols) > 0:
        print(f"First 10 features: {feature_cols[:10]}")
        print(f"Last 10 features: {feature_cols[-10:]}")
    
    return feature_cols

def create_umap_tsne_visualizations(df, feature_cols, output_dir, scaling_method='standard'):
    """
    Create UMAP and t-SNE visualizations colored by various attributes.
    Uses the same optimized embeddings as metric-colored visualizations for consistency.
    
    Parameters:
    -----------
    df : pd.DataFrame
        Combined DataFrame with all ROI data
    feature_cols : list
        List of feature columns to use
    output_dir : Path
        Output directory for plots
    """
    print("\n" + "="*80)
    print("CREATING UMAP AND t-SNE VISUALIZATIONS")
    print("="*80)
    print("Using optimized, cached embeddings for consistency across all plots")
    
    # Get the optimized embeddings (this will cache them if not already calculated)
    embedding_results = calculate_optimized_umap_tsne(df, feature_cols, scaling_method)
    X_umap = embedding_results['X_umap']
    X_tsne = embedding_results['X_tsne']
    df_clean = embedding_results['df_clean']
    mapper = embedding_results['umap_reducer']
    
    print(f"Using cached embeddings for {len(df_clean)} ROIs")
    
    plots_dir = output_dir / "umap_tsne_plots"
    plots_dir.mkdir(exist_ok=True)
    
    # Use the cleaned dataframe that corresponds to the embeddings
    df_viz = df_clean.copy()
    
    print(f"[OK] Using pre-computed optimized embeddings")
    print(f"  - UMAP shape: {X_umap.shape}")
    print(f"  - t-SNE shape: {X_tsne.shape}")
    print(f"  - Data points: {len(df_viz)}")
    
    # Create plots directory
    plots_dir = output_dir / "umap_tsne_plots"
    plots_dir.mkdir(parents=True, exist_ok=True)
    
    # Use the same dataframe that was used for embeddings
    df_for_plots = df_clean
    
    # CREATE ALL UMAP/t-SNE VISUALIZATIONS
    print("\n" + "="*80)
    print("CREATING ALL UMAP AND t-SNE VISUALIZATIONS")
    print("="*80)
    
    # 1. Create UMAP connectivity plots
    print("\n[1/4] Creating UMAP connectivity plots...")
    create_umap_connectivity_plots(mapper, df_for_plots, output_dir, edge_bundling=None)
    
    # 2. Create UMAP diagnostic plots
    print("\n[2/4] Creating UMAP diagnostic plots...")
    create_umap_diagnostic_plots(mapper, df_for_plots, output_dir)
    
    # 3. Create mutation plots (UMAP and t-SNE with patient-specific colors)
    print("\n[3/4] Creating mutation plots...")
    create_mutation_plots(X_umap, X_tsne, df_for_plots, df_for_plots, plots_dir)
    
    # 4. Create standard UMAP/t-SNE colored plots
    print("\n[4/4] Creating standard colored UMAP and t-SNE plots...")
    create_standard_umap_tsne_plots(X_umap, X_tsne, df_for_plots, plots_dir)
    
    print("[OK] All UMAP and t-SNE visualizations completed!")
    
    return mapper

def cluster_umap_and_analyze_differences(df, feature_cols, output_dir, n_clusters=5, scaling_method='standard'):
    """
    Cluster the UMAP data and analyze differences between clusters.
    Also performs clustering on original features and PCA (95% variance).
    
    Parameters:
    -----------
    df : pd.DataFrame
        Combined DataFrame with all ROI data
    feature_cols : list
        List of feature columns to use
    output_dir : Path
        Output directory for results
    n_clusters : int
        Number of clusters to create
    """
    print("\n" + "="*80)
    print("CLUSTERING ANALYSIS: UMAP, ORIGINAL FEATURES, AND PCA (95% VARIANCE)")
    print("="*80)
    
    # Get the optimized embeddings
    embedding_results = calculate_optimized_umap_tsne(df, feature_cols, scaling_method)
    X_umap = embedding_results['X_umap']
    X_scaled = embedding_results['X_scaled']
    df_clean = embedding_results['df_clean']
    scaler = embedding_results['scaler']
    
    print(f"Clustering {len(df_clean)} ROIs into {n_clusters} clusters")
    
    # =========================================================================
    # 1. CLUSTERING ON ORIGINAL FEATURES
    # =========================================================================
    print("\n" + "-"*80)
    print("1. CLUSTERING ON ORIGINAL FEATURES")
    print("-"*80)
    
    # Filter to only numerical columns
    X_original = df_clean[feature_cols].dropna()
    
    # Apply HDBSCAN to original features - more discriminative parameters for finer clustering
    from sklearn.cluster import HDBSCAN
    min_cluster_size = max(3, n_clusters // 3)  # Smaller clusters = more discriminative
    min_samples = max(1, min_cluster_size // 3)  # Fewer samples required per cluster
    clusterer_original = HDBSCAN(min_cluster_size=min_cluster_size, min_samples=min_samples, n_jobs=-1)
    cluster_labels_original = clusterer_original.fit_predict(X_scaled)
    
    print(f"Original features clustering: {len(np.unique(cluster_labels_original))} unique labels (including noise)")
    print(f"  Parameters: min_cluster_size={min_cluster_size}, min_samples={min_samples}")
    
    # =========================================================================
    # 2. CLUSTERING ON PCA (95% VARIANCE)
    # =========================================================================
    print("\n" + "-"*80)
    print("2. CLUSTERING ON PCA (95% VARIANCE)")
    print("-"*80)
    
    # Apply PCA with 95% variance explained
    pca_95 = PCA(n_components=0.95)
    X_pca_95 = pca_95.fit_transform(X_scaled)
    
    n_components_95 = X_pca_95.shape[1]
    variance_explained_95 = np.sum(pca_95.explained_variance_ratio_)
    
    print(f"PCA with 95% variance: {n_components_95} components")
    print(f"Total variance explained: {variance_explained_95:.4f}")
    print(f"First 3 components explain: {np.sum(pca_95.explained_variance_ratio_[:3]):.4f}")
    
    # Apply HDBSCAN to PCA data - more discriminative parameters for finer clustering
    clusterer_pca = HDBSCAN(min_cluster_size=min_cluster_size, min_samples=min_samples, n_jobs=-1)
    cluster_labels_pca = clusterer_pca.fit_predict(X_pca_95)
    
    print(f"PCA clustering: {len(np.unique(cluster_labels_pca))} unique labels (including noise)")
    print(f"  Parameters: min_cluster_size={min_cluster_size}, min_samples={min_samples}")
    
    # =========================================================================
    # 3. CLUSTERING ON UMAP
    # =========================================================================
    print("\n" + "-"*80)
    print("3. CLUSTERING ON UMAP")
    print("-"*80)
    
    # Apply HDBSCAN to UMAP - more discriminative parameters for finer clustering
    clusterer_umap = HDBSCAN(min_cluster_size=min_cluster_size, min_samples=min_samples, n_jobs=-1)
    cluster_labels_umap = clusterer_umap.fit_predict(X_umap)
    
    print(f"UMAP clustering: {len(np.unique(cluster_labels_umap))} unique labels (including noise)")
    print(f"  Parameters: min_cluster_size={min_cluster_size}, min_samples={min_samples}")
    
    # Add all cluster labels to dataframe
    df_clean['original_features_cluster'] = cluster_labels_original
    df_clean['pca_95_cluster'] = cluster_labels_pca
    df_clean['umap_cluster'] = cluster_labels_umap
    
    # Calculate silhouette score (only if we have at least 2 clusters)
    n_unique_clusters_umap = len(set(cluster_labels_umap))
    n_unique_clusters_original = len(set(cluster_labels_original))
    n_unique_clusters_pca = len(set(cluster_labels_pca))
    
    if n_unique_clusters_umap < 2:
        print(f"Warning: Only {n_unique_clusters_umap} cluster(s) found in UMAP. Silhouette score requires at least 2 clusters.")
        print(f"DBSCAN parameters may need adjustment. Consider decreasing eps or min_samples.")
        silhouette_avg_umap = None
    else:
        silhouette_avg_umap = silhouette_score(X_umap, cluster_labels_umap)
        print(f"UMAP - Silhouette Score: {silhouette_avg_umap:.3f}")
    
    if n_unique_clusters_original < 2:
        print(f"Warning: Only {n_unique_clusters_original} cluster(s) found in Original Features.")
        silhouette_avg_original = None
    else:
        silhouette_avg_original = silhouette_score(X_scaled, cluster_labels_original)
        print(f"Original Features - Silhouette Score: {silhouette_avg_original:.3f}")
    
    if n_unique_clusters_pca < 2:
        print(f"Warning: Only {n_unique_clusters_pca} cluster(s) found in PCA.")
        silhouette_avg_pca = None
    else:
        silhouette_avg_pca = silhouette_score(X_pca_95, cluster_labels_pca)
        print(f"PCA (95%) - Silhouette Score: {silhouette_avg_pca:.3f}")
    
    # Create cluster analysis directory
    cluster_dir = output_dir / "cluster_analysis"
    cluster_dir.mkdir(exist_ok=True)
    
    # =========================================================================
    # VISUALIZATIONS FOR EACH CLUSTERING METHOD
    # =========================================================================
    
    # Create visualizations using consistent UMAP coordinates but colored by different cluster assignments
    print("\nCreating cluster visualizations...")
    
    # 1. UMAP colored by UMAP clusters
    plt.figure(figsize=(10, 8))
    scatter = plt.scatter(X_umap[:, 0], X_umap[:, 1], c=cluster_labels_umap, cmap='tab10', alpha=0.7, s=50)
    plt.colorbar(scatter, label='Cluster')
    title = f'UMAP Space - UMAP Clustering'
    if silhouette_avg_umap is not None:
        title += f' (Silhouette={silhouette_avg_umap:.3f})'
    plt.title(title)
    plt.xlabel('UMAP 1')
    plt.ylabel('UMAP 2')
    plt.grid(True, alpha=0.3)
    plt.savefig(cluster_dir / "01_umap_colored_by_umap_clusters.png", dpi=300, bbox_inches='tight')
    plt.close()
    
    # 2. UMAP colored by PCA (95%) clusters
    plt.figure(figsize=(10, 8))
    scatter = plt.scatter(X_umap[:, 0], X_umap[:, 1], c=cluster_labels_pca, cmap='tab10', alpha=0.7, s=50)
    plt.colorbar(scatter, label='Cluster')
    title = f'UMAP Space - PCA (95%) Clustering'
    if silhouette_avg_pca is not None:
        title += f' (Silhouette={silhouette_avg_pca:.3f})'
    plt.title(title)
    plt.xlabel('UMAP 1')
    plt.ylabel('UMAP 2')
    plt.grid(True, alpha=0.3)
    plt.savefig(cluster_dir / "02_umap_colored_by_pca_clusters.png", dpi=300, bbox_inches='tight')
    plt.close()
    
    # 3. UMAP colored by Original Features clusters
    plt.figure(figsize=(10, 8))
    scatter = plt.scatter(X_umap[:, 0], X_umap[:, 1], c=cluster_labels_original, cmap='tab10', alpha=0.7, s=50)
    plt.colorbar(scatter, label='Cluster')
    title = f'UMAP Space - Original Features Clustering'
    if silhouette_avg_original is not None:
        title += f' (Silhouette={silhouette_avg_original:.3f})'
    plt.title(title)
    plt.xlabel('UMAP 1')
    plt.ylabel('UMAP 2')
    plt.grid(True, alpha=0.3)
    plt.savefig(cluster_dir / "03_umap_colored_by_original_clusters.png", dpi=300, bbox_inches='tight')
    plt.close()
    
    # 4. Create a comprehensive comparison figure showing all three clustering methods in UMAP space side by side
    fig, axes = plt.subplots(1, 3, figsize=(24, 7))
    
    # UMAP clustering
    scatter1 = axes[0].scatter(X_umap[:, 0], X_umap[:, 1], c=cluster_labels_umap, cmap='tab10', alpha=0.7, s=50)
    axes[0].set_title('UMAP Clustering\n' + (f'Silhouette={silhouette_avg_umap:.3f}' if silhouette_avg_umap is not None else 'N/A'), fontsize=FONT_SIZES['label'], fontweight='bold')
    axes[0].set_xlabel('UMAP 1')
    axes[0].set_ylabel('UMAP 2')
    plt.colorbar(scatter1, ax=axes[0], label='Cluster')
    axes[0].grid(True, alpha=0.3)
    
    # PCA clustering
    scatter2 = axes[1].scatter(X_umap[:, 0], X_umap[:, 1], c=cluster_labels_pca, cmap='tab10', alpha=0.7, s=50)
    axes[1].set_title('PCA (95%) Clustering\n' + (f'Silhouette={silhouette_avg_pca:.3f}' if silhouette_avg_pca is not None else 'N/A'), fontsize=FONT_SIZES['label'], fontweight='bold')
    axes[1].set_xlabel('UMAP 1')
    axes[1].set_ylabel('UMAP 2')
    plt.colorbar(scatter2, ax=axes[1], label='Cluster')
    axes[1].grid(True, alpha=0.3)
    
    # Original Features clustering
    scatter3 = axes[2].scatter(X_umap[:, 0], X_umap[:, 1], c=cluster_labels_original, cmap='tab10', alpha=0.7, s=50)
    axes[2].set_title('Original Features Clustering\n' + (f'Silhouette={silhouette_avg_original:.3f}' if silhouette_avg_original is not None else 'N/A'), fontsize=FONT_SIZES['label'], fontweight='bold')
    axes[2].set_xlabel('UMAP 1')
    axes[2].set_ylabel('UMAP 2')
    plt.colorbar(scatter3, ax=axes[2], label='Cluster')
    axes[2].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(cluster_dir / "04_all_methods_umap_comparison.png", dpi=300, bbox_inches='tight')
    plt.close()
    
    # 5. PCA variance explained scree plot
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    
    # Scree plot
    ax1.plot(np.cumsum(pca_95.explained_variance_ratio_), 'bo-', linewidth=2)
    ax1.axhline(y=0.95, color='r', linestyle='--', label='95% threshold')
    ax1.set_xlabel('Number of Components')
    ax1.set_ylabel('Cumulative Explained Variance')
    ax1.set_title('PCA Variance Explained (Scree Plot)')
    ax1.grid(True, alpha=0.3)
    ax1.legend()
    
    # Individual variance per component (first 20 or all if less)
    n_show = min(20, len(pca_95.explained_variance_ratio_))
    ax2.bar(range(1, n_show + 1), pca_95.explained_variance_ratio_[:n_show])
    ax2.set_xlabel('Principal Component')
    ax2.set_ylabel('Explained Variance Ratio')
    ax2.set_title(f'Variance Per Component (first {n_show})')
    ax2.grid(True, alpha=0.3, axis='y')
    
    plt.tight_layout()
    plt.savefig(cluster_dir / "05_pca_variance_explained.png", dpi=300, bbox_inches='tight')
    plt.close()
    
    # 6. Visualize clusters in PCA space (first 3 components if available)
    if X_pca_95.shape[1] >= 3:
        from mpl_toolkits.mplot3d import Axes3D
        fig = plt.figure(figsize=(12, 9))
        ax = fig.add_subplot(111, projection='3d')
        scatter = ax.scatter(X_pca_95[:, 0], X_pca_95[:, 1], X_pca_95[:, 2], 
                            c=cluster_labels_pca, cmap='tab10', alpha=0.7, s=50)
        plt.colorbar(scatter, label='Cluster', ax=ax, pad=0.1)
        title = f'PCA (95%) Clusters - PC1 vs PC2 vs PC3'
        if silhouette_avg_pca is not None:
            title += f' (Silhouette={silhouette_avg_pca:.3f})'
        ax.set_title(title)
        ax.set_xlabel(f'PC1 ({pca_95.explained_variance_ratio_[0]:.2%})')
        ax.set_ylabel(f'PC2 ({pca_95.explained_variance_ratio_[1]:.2%})')
        ax.set_zlabel(f'PC3 ({pca_95.explained_variance_ratio_[2]:.2%})')
        plt.savefig(cluster_dir / "06_pca_clusters_3d_pc1_pc2_pc3.png", dpi=300, bbox_inches='tight')
        plt.close()
    
    # 2. Find metrics that differ most between clusters (analyze all three methods)
    print("\nFinding metrics with highest inter-cluster differences...")
    print("(Using UMAP clusters as primary analysis)")
    
    # Get numerical feature columns
    numerical_cols = [col for col in feature_cols if df_clean[col].dtype in ['float64', 'int64']]
    
    # Perform Kruskal-Wallis test for each metric (using UMAP clusters)
    cluster_differences = {}
    
    for col in numerical_cols:
        try:
            # Group data by UMAP cluster
            cluster_data = [df_clean[df_clean['umap_cluster'] == i][col].dropna() for i in range(n_clusters)]
            
            # Remove empty groups
            cluster_data = [data for data in cluster_data if len(data) > 0]
            
            if len(cluster_data) >= 2:
                # Use Kruskal-Wallis test (non-parametric)
                h_stat, p_value = kruskal(*cluster_data)
                cluster_differences[col] = {
                    'h_stat': h_stat,
                    'p_value': p_value,
                    'significant': p_value < 0.05
                }
        except Exception as e:
            print(f"  Warning: Could not analyze {col}: {e}")
    
    # Sort by significance (lowest p-value first)
    sorted_differences = sorted(cluster_differences.items(), key=lambda x: x[1]['p_value'])
    
    print(f"\nAll metrics with inter-cluster differences (sorted by significance):")
    for i, (metric, stats) in enumerate(sorted_differences):
        print(f"{i+1:2d}. {metric:<25} p-value: {stats['p_value']:.2e} {'***' if stats['significant'] else ''}")
    
    # 3. Create histograms for all differing metrics
    print(f"\nCreating histograms for all {len(sorted_differences)} differing metrics...")
    
    all_metrics = [metric for metric, _ in sorted_differences]
    
    # Create histograms in batches of 9 per figure
    metrics_per_figure = 9
    n_figures = (len(all_metrics) + metrics_per_figure - 1) // metrics_per_figure  # Ceiling division
    
    for fig_idx in range(n_figures):
        start_idx = fig_idx * metrics_per_figure
        end_idx = min((fig_idx + 1) * metrics_per_figure, len(all_metrics))
        current_metrics = all_metrics[start_idx:end_idx]
        
        n_plots = len(current_metrics)
        n_cols = 3
        n_rows = (n_plots + n_cols - 1) // n_cols  # Ceiling division
        
        fig, axes = plt.subplots(n_rows, n_cols, figsize=(18, 6*n_rows))
        if n_rows == 1:
            axes = axes.reshape(1, -1)  # Ensure 2D array
        axes = axes.flatten()
        
        for i, metric in enumerate(current_metrics):
            ax = axes[i]
            
            # Create histogram for each cluster
            for cluster in range(n_clusters):
                cluster_data = df_clean[df_clean['umap_cluster'] == cluster][metric].dropna()
                if len(cluster_data) > 0:
                    ax.hist(cluster_data, alpha=0.7, label=f'Cluster {cluster}', bins=30, density=True)
            
            ax.set_title(f'{metric} Distribution by Cluster')
            ax.set_xlabel(metric)
            ax.set_ylabel('Density')
            ax.legend()
            ax.grid(True, alpha=0.3)
        
        # Remove empty subplots
        for i in range(len(current_metrics), len(axes)):
            fig.delaxes(axes[i])
        
        plt.tight_layout()
        plt.savefig(cluster_dir / f"cluster_metric_histograms_part_{fig_idx+1}.png", dpi=300, bbox_inches='tight')
        plt.close()
    
    print(f"  [OK] Created {n_figures} histogram figures")
    
    # 4. Cluster similarity metrics for all three methods
    print("\n" + "="*80)
    print("CLUSTER SIMILARITY METRICS (COMPARISON OF ALL THREE METHODS)")
    print("="*80)
    print("These metrics evaluate how well-separated and compact the clusters are:")
    print("- Silhouette Score: Measures how similar an object is to its own cluster vs other clusters")
    print("  Range: -1 to 1, higher values indicate better clustering")
    print("- Davies-Bouldin Index: Average similarity measure of each cluster with its most similar cluster")
    print("  Lower values indicate better clustering (less overlap between clusters)")
    print("- Calinski-Harabasz Index: Ratio of sum of between-cluster dispersion to within-cluster dispersion")
    print("  Higher values indicate better clustering")
    
    from sklearn.metrics import davies_bouldin_score, calinski_harabasz_score
    
    # =========================================================================
    # ORIGINAL FEATURES METRICS
    # =========================================================================
    print("\n" + "-"*80)
    print("ORIGINAL FEATURES CLUSTERING METRICS")
    print("-"*80)
    
    unique_labels_original = np.unique(cluster_labels_original)
    n_clusters_found_original = len(unique_labels_original) - (1 if -1 in unique_labels_original else 0)
    cluster_sizes_original = np.bincount(cluster_labels_original[cluster_labels_original != -1]) if -1 in cluster_labels_original else np.bincount(cluster_labels_original)
    noise_points_original = np.sum(cluster_labels_original == -1) if -1 in cluster_labels_original else 0
    
    print(f"Number of clusters found: {n_clusters_found_original}")
    print(f"Noise points (unclustered): {noise_points_original}")
    print(f"Cluster sizes: {cluster_sizes_original}")
    
    if n_unique_clusters_original >= 2:
        db_index_original = davies_bouldin_score(X_scaled, cluster_labels_original)
        ch_index_original = calinski_harabasz_score(X_scaled, cluster_labels_original)
        print(f"Silhouette Score: {silhouette_avg_original:.3f}")
        print(f"Davies-Bouldin Index: {db_index_original:.3f} (lower is better)")
        print(f"Calinski-Harabasz Index: {ch_index_original:.2f} (higher is better)")
    else:
        db_index_original = None
        ch_index_original = None
        print("Silhouette Score: N/A (requires at least 2 clusters)")
        print("Davies-Bouldin Index: N/A (requires at least 2 clusters)")
        print("Calinski-Harabasz Index: N/A (requires at least 2 clusters)")
    
    # =========================================================================
    # PCA (95%) METRICS
    # =========================================================================
    print("\n" + "-"*80)
    print("PCA (95% VARIANCE) CLUSTERING METRICS")
    print("-"*80)
    
    unique_labels_pca = np.unique(cluster_labels_pca)
    n_clusters_found_pca = len(unique_labels_pca) - (1 if -1 in unique_labels_pca else 0)
    cluster_sizes_pca = np.bincount(cluster_labels_pca[cluster_labels_pca != -1]) if -1 in cluster_labels_pca else np.bincount(cluster_labels_pca)
    noise_points_pca = np.sum(cluster_labels_pca == -1) if -1 in cluster_labels_pca else 0
    
    print(f"Number of clusters found: {n_clusters_found_pca}")
    print(f"Noise points (unclustered): {noise_points_pca}")
    print(f"Cluster sizes: {cluster_sizes_pca}")
    
    if n_unique_clusters_pca >= 2:
        db_index_pca = davies_bouldin_score(X_pca_95, cluster_labels_pca)
        ch_index_pca = calinski_harabasz_score(X_pca_95, cluster_labels_pca)
        print(f"Silhouette Score: {silhouette_avg_pca:.3f}")
        print(f"Davies-Bouldin Index: {db_index_pca:.3f} (lower is better)")
        print(f"Calinski-Harabasz Index: {ch_index_pca:.2f} (higher is better)")
    else:
        db_index_pca = None
        ch_index_pca = None
        print("Silhouette Score: N/A (requires at least 2 clusters)")
        print("Davies-Bouldin Index: N/A (requires at least 2 clusters)")
        print("Calinski-Harabasz Index: N/A (requires at least 2 clusters)")
    
    # =========================================================================
    # UMAP METRICS
    # =========================================================================
    print("\n" + "-"*80)
    print("UMAP CLUSTERING METRICS")
    print("-"*80)
    
    unique_labels_umap = np.unique(cluster_labels_umap)
    n_clusters_found_umap = len(unique_labels_umap) - (1 if -1 in unique_labels_umap else 0)
    cluster_sizes_umap = np.bincount(cluster_labels_umap[cluster_labels_umap != -1]) if -1 in cluster_labels_umap else np.bincount(cluster_labels_umap)
    noise_points_umap = np.sum(cluster_labels_umap == -1) if -1 in cluster_labels_umap else 0
    
    print(f"Number of clusters found: {n_clusters_found_umap}")
    print(f"Noise points (unclustered): {noise_points_umap}")
    print(f"Cluster sizes: {cluster_sizes_umap}")
    
    if n_unique_clusters_umap >= 2:
        db_index_umap = davies_bouldin_score(X_umap, cluster_labels_umap)
        ch_index_umap = calinski_harabasz_score(X_umap, cluster_labels_umap)
        print(f"Silhouette Score: {silhouette_avg_umap:.3f}")
        print(f"Davies-Bouldin Index: {db_index_umap:.3f} (lower is better)")
        print(f"Calinski-Harabasz Index: {ch_index_umap:.2f} (higher is better)")
    else:
        db_index_umap = None
        ch_index_umap = None
        print("Silhouette Score: N/A (requires at least 2 clusters)")
        print("Davies-Bouldin Index: N/A (requires at least 2 clusters)")
        print("Calinski-Harabasz Index: N/A (requires at least 2 clusters)")
    
    # =========================================================================
    # SUMMARY TABLE
    # =========================================================================
    print("\n" + "="*80)
    print("CLUSTERING METHODS COMPARISON SUMMARY")
    print("="*80)
    
    comparison_data = {
        'Method': ['Original Features', 'PCA (95%)', 'UMAP'],
        'Num Components': [len(feature_cols), n_components_95, 2],
        'Clusters Found': [n_clusters_found_original, n_clusters_found_pca, n_clusters_found_umap],
        'Noise Points': [noise_points_original, noise_points_pca, noise_points_umap],
        'Silhouette Score': [
            f"{silhouette_avg_original:.3f}" if silhouette_avg_original is not None else "N/A",
            f"{silhouette_avg_pca:.3f}" if silhouette_avg_pca is not None else "N/A",
            f"{silhouette_avg_umap:.3f}" if silhouette_avg_umap is not None else "N/A"
        ],
        'Davies-Bouldin': [
            f"{db_index_original:.3f}" if db_index_original is not None else "N/A",
            f"{db_index_pca:.3f}" if db_index_pca is not None else "N/A",
            f"{db_index_umap:.3f}" if db_index_umap is not None else "N/A"
        ],
        'Calinski-Harabasz': [
            f"{ch_index_original:.2f}" if ch_index_original is not None else "N/A",
            f"{ch_index_pca:.2f}" if ch_index_pca is not None else "N/A",
            f"{ch_index_umap:.2f}" if ch_index_umap is not None else "N/A"
        ]
    }
    
    comparison_df = pd.DataFrame(comparison_data)
    print("\n" + comparison_df.to_string(index=False))
    
    # Save comparison table
    comparison_df.to_csv(cluster_dir / "clustering_methods_comparison.csv", index=False)
    
    # Save cluster analysis results with all three representations
    results_df = df_clean.copy()
    
    # Add UMAP coordinates
    results_df['umap_x'] = X_umap[:, 0]
    results_df['umap_y'] = X_umap[:, 1]
    results_df['umap_cluster'] = cluster_labels_umap
    
    # Add PCA coordinates
    results_df['pca_pc1'] = X_pca_95[:, 0]
    results_df['pca_pc2'] = X_pca_95[:, 1]
    if X_pca_95.shape[1] >= 3:
        results_df['pca_pc3'] = X_pca_95[:, 2]
    results_df['pca_cluster'] = cluster_labels_pca
    
    # Add original features cluster labels
    results_df['original_features_cluster'] = cluster_labels_original
    
    results_df.to_csv(cluster_dir / "all_clustering_results_with_coordinates.csv", index=False)
    
    # Save cluster statistics
    with open(cluster_dir / "cluster_statistics.txt", 'w') as f:
        f.write("MULTI-METHOD CLUSTERING ANALYSIS (HDBSCAN)\n")
        f.write("="*80 + "\n\n")
        f.write(f"Clustering method: HDBSCAN (more discriminative parameters for finer clustering)\n")
        f.write(f"Min cluster size: {min_cluster_size}, Min samples: {min_samples}\n")
        f.write(f"(Calculated from n_clusters={n_clusters}: min_cluster_size={n_clusters}//3={min_cluster_size}, min_samples={min_cluster_size}//3={min_samples})\n\n")
        
        # Original Features section
        f.write("ORIGINAL FEATURES CLUSTERING\n")
        f.write("-"*80 + "\n")
        f.write(f"Number of components: {len(feature_cols)}\n")
        f.write(f"Number of clusters found: {n_clusters_found_original}\n")
        f.write(f"Noise points (unclustered): {noise_points_original}\n")
        f.write("Cluster sizes: " + str(list(cluster_sizes_original)) + "\n")
        if silhouette_avg_original is not None:
            f.write(f"Silhouette Score: {silhouette_avg_original:.3f}\n")
            f.write(f"Davies-Bouldin Index: {db_index_original:.3f}\n")
            f.write(f"Calinski-Harabasz Index: {ch_index_original:.2f}\n")
        else:
            f.write("Silhouette Score: N/A (requires at least 2 clusters)\n")
        f.write("\n")
        
        # PCA (95%) section
        f.write("PCA (95% VARIANCE) CLUSTERING\n")
        f.write("-"*80 + "\n")
        f.write(f"Number of components: {n_components_95}\n")
        f.write(f"Cumulative variance explained: {variance_explained_95:.4f}\n")
        f.write(f"Number of clusters found: {n_clusters_found_pca}\n")
        f.write(f"Noise points (unclustered): {noise_points_pca}\n")
        f.write("Cluster sizes: " + str(list(cluster_sizes_pca)) + "\n")
        if silhouette_avg_pca is not None:
            f.write(f"Silhouette Score: {silhouette_avg_pca:.3f}\n")
            f.write(f"Davies-Bouldin Index: {db_index_pca:.3f}\n")
            f.write(f"Calinski-Harabasz Index: {ch_index_pca:.2f}\n")
        else:
            f.write("Silhouette Score: N/A (requires at least 2 clusters)\n")
        f.write("\n")
        
        # UMAP section
        f.write("UMAP CLUSTERING\n")
        f.write("-"*80 + "\n")
        f.write(f"Number of clusters found: {n_clusters_found_umap}\n")
        f.write(f"Noise points (unclustered): {noise_points_umap}\n")
        f.write("Cluster sizes: " + str(list(cluster_sizes_umap)) + "\n")
        if silhouette_avg_umap is not None:
            f.write(f"Silhouette Score: {silhouette_avg_umap:.3f}\n")
            f.write(f"Davies-Bouldin Index: {db_index_umap:.3f}\n")
            f.write(f"Calinski-Harabasz Index: {ch_index_umap:.2f}\n")
        else:
            f.write("Silhouette Score: N/A (requires at least 2 clusters)\n")
        f.write("\n\n")
        
        f.write("METRIC DIFFERENCES (UMAP clusters)\n")
        f.write("-"*80 + "\n")
        f.write("All metrics with inter-cluster differences (sorted by significance):\n")
        for i, (metric, stats) in enumerate(sorted_differences):
            f.write(f"{i+1:2d}. {metric:<25} p-value: {stats['p_value']:.2e} {'***' if stats['significant'] else ''}\n")
    
    print(f"\n[OK] Cluster analysis completed! Results saved to: {cluster_dir}")
    
    return {
        'original_features': {
            'cluster_labels': cluster_labels_original,
            'silhouette_score': silhouette_avg_original,
            'davies_bouldin': db_index_original,
            'calinski_harabasz': ch_index_original,
            'n_clusters_found': n_clusters_found_original,
            'noise_points': noise_points_original,
            'cluster_sizes': cluster_sizes_original,
            'n_components': len(feature_cols)
        },
        'pca_95': {
            'cluster_labels': cluster_labels_pca,
            'silhouette_score': silhouette_avg_pca,
            'davies_bouldin': db_index_pca,
            'calinski_harabasz': ch_index_pca,
            'n_clusters_found': n_clusters_found_pca,
            'noise_points': noise_points_pca,
            'cluster_sizes': cluster_sizes_pca,
            'n_components': n_components_95,
            'variance_explained': variance_explained_95,
            'pca_model': pca_95
        },
        'umap': {
            'cluster_labels': cluster_labels_umap,
            'silhouette_score': silhouette_avg_umap,
            'davies_bouldin': db_index_umap,
            'calinski_harabasz': ch_index_umap,
            'n_clusters_found': n_clusters_found_umap,
            'noise_points': noise_points_umap,
            'cluster_sizes': cluster_sizes_umap
        },
        'top_differing_metrics': sorted_differences,
        'comparison_df': comparison_df
    }

def create_treatment_status_plot(X_umap, X_tsne, df_umap, df_tsne, plots_dir):
    """Create UMAP and t-SNE plots colored by treatment status."""
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    
    # UMAP plot
    ax = axes[0]
    # Enhanced color scheme for better contrast
    treatment_colors = {'Pre-Treatment': '#d62728', 'Post-Treatment': '#2ca02c'}  # Red and Green for better contrast
    
    for status in ['Pre-Treatment', 'Post-Treatment']:
        mask = df_umap['treatment_status'] == status
        if np.any(mask):
            ax.scatter(X_umap[mask, 0], X_umap[mask, 1], 
                      c=treatment_colors[status], label=status, 
                      alpha=0.8, s=60, edgecolors='black', linewidth=0.5)  # Enhanced visibility
    
    ax.set_title('UMAP: Treatment Status', fontsize=FONT_SIZES['subtitle'], fontweight='bold')
    ax.set_xlabel('UMAP 1')
    ax.set_ylabel('UMAP 2')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # t-SNE plot
    ax = axes[1]
    for status in ['Pre-Treatment', 'Post-Treatment']:
        mask = df_tsne['treatment_status'] == status
        if np.any(mask):
            ax.scatter(X_tsne[mask, 0], X_tsne[mask, 1], 
                      c=treatment_colors[status], label=status, 
                      alpha=0.8, s=60, edgecolors='black', linewidth=0.5)  # Enhanced visibility
    
    ax.set_title('t-SNE: Treatment Status', fontsize=FONT_SIZES['subtitle'], fontweight='bold')
    ax.set_xlabel('t-SNE 1')
    ax.set_ylabel('t-SNE 2')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(plots_dir / "treatment_status_umap_tsne.png", dpi=300, bbox_inches='tight')
    plt.close()
    print("  [OK] Treatment status visualization saved")

def create_mutation_plots(X_umap, X_tsne, df_umap, df_tsne, plots_dir):
    """
    Create comprehensive UMAP and t-SNE plots colored by mutations.
    
    Creates:
    1. Combined plot where each mutation has a different color
    2. Individual plots for each mutation separately
    3. Multi-mutation patients highlighted differently
    """
    
    # Get mutations that are actually present in the data
    present_mutations = []
    for mutation in ALL_MUTATIONS:
        if f'has_{mutation}' in df_umap.columns and df_umap[f'has_{mutation}'].any():
            present_mutations.append(mutation)
    
    if not present_mutations:
        print("  No mutations found in data")
        return
    
    print(f"  Creating mutation plots for: {present_mutations}")
    
    # ========================================================================
    # 1. COMBINED PLOT: All mutations with different colors
    # ========================================================================
    fig, axes = plt.subplots(1, 2, figsize=(24, 10))
    
    # Define distinct colors for mutations
    mutation_colors = plt.cm.Set3(np.linspace(0, 1, len(present_mutations)))
    mutation_color_map = {mutation: color for mutation, color in zip(present_mutations, mutation_colors)}
    
    # UMAP plot - all mutations with different colors
    ax = axes[0]
    
    # First plot all points without mutations in light gray
    no_mutation_mask = True
    for mutation in present_mutations:
        no_mutation_mask = no_mutation_mask & (~df_umap[f'has_{mutation}'])
    
    if np.any(no_mutation_mask):
        ax.scatter(X_umap[no_mutation_mask, 0], X_umap[no_mutation_mask, 1], 
                  c='lightgray', label='No mutations', alpha=0.3, s=25)  # Smaller, more transparent
    
    # Plot each mutation with its own color - enhanced visibility
    for i, mutation in enumerate(present_mutations):
        mask = df_umap[f'has_{mutation}'] == True
        if np.any(mask):
            ax.scatter(X_umap[mask, 0], X_umap[mask, 1], 
                      c=[mutation_color_map[mutation]], label=f'{mutation}', 
                      alpha=0.9, s=80, edgecolors='black', linewidth=1.0)  # Larger, more opaque
    
    ax.set_title('UMAP: All Mutations (Each Color = Different Mutation)', 
                fontsize=FONT_SIZES['subtitle'], fontweight='bold')
    ax.set_xlabel('UMAP 1', fontsize=FONT_SIZES['label'])
    ax.set_ylabel('UMAP 2', fontsize=FONT_SIZES['label'])
    ax.legend(bbox_to_anchor=(1.05, 1), loc='upper left', fontsize=FONT_SIZES['tick'])
    ax.grid(True, alpha=0.3)
    
    # t-SNE plot - all mutations with different colors
    ax = axes[1]
    
    # First plot all points without mutations in light gray
    no_mutation_mask_tsne = True
    for mutation in present_mutations:
        no_mutation_mask_tsne = no_mutation_mask_tsne & (~df_tsne[f'has_{mutation}'])
    
    if np.any(no_mutation_mask_tsne):
        ax.scatter(X_tsne[no_mutation_mask_tsne, 0], X_tsne[no_mutation_mask_tsne, 1], 
                  c='lightgray', label='No mutations', alpha=0.3, s=25)  # Smaller, more transparent
    
    # Plot each mutation with its own color - enhanced visibility
    for i, mutation in enumerate(present_mutations):
        mask = df_tsne[f'has_{mutation}'] == True
        if np.any(mask):
            ax.scatter(X_tsne[mask, 0], X_tsne[mask, 1], 
                      c=[mutation_color_map[mutation]], label=f'{mutation}', 
                      alpha=0.9, s=80, edgecolors='black', linewidth=1.0)  # Larger, more opaque
    
    ax.set_title('t-SNE: All Mutations (Each Color = Different Mutation)', 
                fontsize=FONT_SIZES['subtitle'], fontweight='bold')
    ax.set_xlabel('t-SNE 1', fontsize=FONT_SIZES['label'])
    ax.set_ylabel('t-SNE 2', fontsize=FONT_SIZES['label'])
    ax.legend(bbox_to_anchor=(1.05, 1), loc='upper left', fontsize=FONT_SIZES['tick'])
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(plots_dir / "mutations_all_colored_umap_tsne.png", dpi=300, bbox_inches='tight')
    plt.close()
    
    # ========================================================================
    # 2. INDIVIDUAL MUTATION PLOTS: Each mutation highlighted separately
    #    with patient-specific color shades
    # ========================================================================
    n_mutations = len(present_mutations)
    n_cols = min(4, n_mutations)
    n_rows = (n_mutations + n_cols - 1) // n_cols
    
    # UMAP individual mutation plots
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(5*n_cols, 4*n_rows))
    if n_rows == 1:
        axes = axes.reshape(1, -1) if n_mutations > 1 else [axes]
    elif n_mutations == 1:
        axes = [axes]
    fig.suptitle('UMAP: Individual Mutations - Patient-Colored (One Mutation Per Plot)', 
                fontsize=FONT_SIZES['annotation'], fontweight='bold')
    
    for i, mutation in enumerate(present_mutations):
        row = i // n_cols
        col = i % n_cols
        ax = axes[row][col] if n_rows > 1 else axes[col]
        
        # Plot all points in light gray first (even more subtle)
        ax.scatter(X_umap[:, 0], X_umap[:, 1], c='lightgray', alpha=0.2, s=20, 
                  label='Other patients')
        
        # Highlight points with this specific mutation (more prominent)
        mask_pos = df_umap[f'has_{mutation}']
        if np.any(mask_pos):
            # Get the base color for this mutation
            base_color = mutation_color_map[mutation]
            
            # Get unique patients with this mutation
            patients_with_mutation = df_umap[mask_pos]['patient_id'].unique()
            n_patients_with_mutation = len(patients_with_mutation)
            
            # Generate a palette of shades for this mutation's patients
            # Convert base color to RGBA if it's a tuple
            if isinstance(base_color, (tuple, list)):
                base_rgb = base_color[:3]
            else:
                # Convert matplotlib color to RGB
                import matplotlib.colors as mcolors
                base_rgb = mcolors.to_rgb(base_color)
            
            # Create a lighter-to-darker palette based on the number of patients
            # This creates distinct shades of the base color
            patient_colors = plt.cm.get_cmap(name='YlOrRd')(
                np.linspace(0.3, 0.95, n_patients_with_mutation)
            )
            # Apply a hue shift to match the base color's hue
            # For simplicity, we'll use variations of the base color
            hsv_colors = mcolors.rgb_to_hsv(np.array([base_rgb]))[0]
            h, s, v = hsv_colors[0], hsv_colors[1], hsv_colors[2]
            
            # Create color palette by varying lightness
            from matplotlib.colors import hsv_to_rgb
            patient_color_palette = {}
            for j, patient_id in enumerate(sort_patients_by_config_order(patients_with_mutation)):
                # Vary saturation and value to create patient-specific shades
                var_factor = (j + 1) / (n_patients_with_mutation + 1)
                new_v = v * (0.5 + 0.5 * var_factor)  # Vary between 50% and 100% of original value
                new_s = s * (0.6 + 0.4 * var_factor)  # Vary saturation
                new_color = hsv_to_rgb(np.array([[h, new_s, new_v]]))[0]
                patient_color_palette[patient_id] = new_color
            
            # Plot each patient with their unique shade
            for patient_id, patient_color in patient_color_palette.items():
                patient_mask = mask_pos & (df_umap['patient_id'] == patient_id)
                if np.any(patient_mask):
                    ax.scatter(X_umap[patient_mask, 0], X_umap[patient_mask, 1],
                              c=[patient_color], alpha=0.9, s=100,
                              edgecolors='black', linewidth=1.5,
                              label=f'{patient_id}')
            
            # Add count to title
            n_rois_with_mutation = np.sum(mask_pos)
            ax.set_title(f'{mutation}\n({n_patients_with_mutation} patients, {n_rois_with_mutation} ROIs)', 
                        fontsize=FONT_SIZES['label'], fontweight='bold')
        else:
            ax.set_title(f'{mutation}\n(0 patients)', fontsize=FONT_SIZES['label'], fontweight='bold')
        
        ax.set_xlabel('UMAP 1', fontsize=FONT_SIZES['tick'])
        ax.set_ylabel('UMAP 2', fontsize=FONT_SIZES['tick'])
        ax.legend(fontsize=FONT_SIZES['annotation'], loc='best')
        ax.grid(True, alpha=0.3)
    
    # Hide empty subplots
    for i in range(n_mutations, n_rows * n_cols):
        row = i // n_cols
        col = i % n_cols
        if n_rows > 1:
            axes[row][col].set_visible(False)
        else:
            axes[col].set_visible(False)
    
    plt.tight_layout()
    plt.savefig(plots_dir / "mutations_individual_umap.png", dpi=300, bbox_inches='tight')
    plt.close()
    
    # t-SNE individual mutation plots
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(5*n_cols, 4*n_rows))
    if n_rows == 1:
        axes = axes.reshape(1, -1) if n_mutations > 1 else [axes]
    elif n_mutations == 1:
        axes = [axes]
    fig.suptitle('t-SNE: Individual Mutations - Patient-Colored (One Mutation Per Plot)', 
                fontsize=FONT_SIZES['annotation'], fontweight='bold')
    
    for i, mutation in enumerate(present_mutations):
        row = i // n_cols
        col = i % n_cols
        ax = axes[row][col] if n_rows > 1 else axes[col]
        
        # Plot all points in light gray first
        ax.scatter(X_tsne[:, 0], X_tsne[:, 1], c='lightgray', alpha=0.2, s=20,
                  label='Other patients')
        
        # Highlight points with this specific mutation
        mask_pos = df_tsne[f'has_{mutation}']
        if np.any(mask_pos):
            # Get the base color for this mutation
            base_color = mutation_color_map[mutation]
            
            # Get unique patients with this mutation
            patients_with_mutation = df_tsne[mask_pos]['patient_id'].unique()
            n_patients_with_mutation = len(patients_with_mutation)
            
            # Generate a palette of shades for this mutation's patients
            # Convert base color to RGBA if it's a tuple
            if isinstance(base_color, (tuple, list)):
                base_rgb = base_color[:3]
            else:
                # Convert matplotlib color to RGB
                import matplotlib.colors as mcolors
                base_rgb = mcolors.to_rgb(base_color)
            
            # Create patient-specific color palette by varying HSV components
            from matplotlib.colors import hsv_to_rgb
            hsv_colors = mcolors.rgb_to_hsv(np.array([base_rgb]))[0]
            h, s, v = hsv_colors[0], hsv_colors[1], hsv_colors[2]
            
            # Create color palette by varying lightness
            patient_color_palette = {}
            for j, patient_id in enumerate(sort_patients_by_config_order(patients_with_mutation)):
                # Vary saturation and value to create patient-specific shades
                var_factor = (j + 1) / (n_patients_with_mutation + 1)
                new_v = v * (0.5 + 0.5 * var_factor)  # Vary between 50% and 100% of original value
                new_s = s * (0.6 + 0.4 * var_factor)  # Vary saturation
                new_color = hsv_to_rgb(np.array([[h, new_s, new_v]]))[0]
                patient_color_palette[patient_id] = new_color
            
            # Plot each patient with their unique shade
            for patient_id, patient_color in patient_color_palette.items():
                patient_mask = mask_pos & (df_tsne['patient_id'] == patient_id)
                if np.any(patient_mask):
                    ax.scatter(X_tsne[patient_mask, 0], X_tsne[patient_mask, 1],
                              c=[patient_color], alpha=0.9, s=100,
                              edgecolors='black', linewidth=1.5,
                              label=f'{patient_id}')
            
            # Add count to title
            n_rois_with_mutation = np.sum(mask_pos)
            ax.set_title(f'{mutation}\n({n_patients_with_mutation} patients, {n_rois_with_mutation} ROIs)', 
                        fontsize=FONT_SIZES['label'], fontweight='bold')
        else:
            ax.set_title(f'{mutation}\n(0 patients)', fontsize=FONT_SIZES['label'], fontweight='bold')
        
        ax.set_xlabel('t-SNE 1', fontsize=FONT_SIZES['tick'])
        ax.set_ylabel('t-SNE 2', fontsize=FONT_SIZES['tick'])
        ax.legend(fontsize=FONT_SIZES['annotation'], loc='best')
        ax.grid(True, alpha=0.3)
    
    # Hide empty subplots
    for i in range(n_mutations, n_rows * n_cols):
        row = i // n_cols
        col = i % n_cols
        if n_rows > 1:
            axes[row][col].set_visible(False)
        else:
            axes[col].set_visible(False)
    
    plt.tight_layout()
    plt.savefig(plots_dir / "mutations_individual_tsne.png", dpi=300, bbox_inches='tight')
    plt.close()
    
    # ========================================================================
    # 3. MUTATION OVERLAP ANALYSIS: Show patients with multiple mutations
    # ========================================================================
    
    # Calculate mutation counts per ROI
    df_umap_copy = df_umap.copy()
    df_tsne_copy = df_tsne.copy()
    
    # Count how many mutations each ROI has
    mutation_counts_umap = np.zeros(len(df_umap_copy))
    mutation_counts_tsne = np.zeros(len(df_tsne_copy))
    
    for mutation in present_mutations:
        mutation_counts_umap += df_umap_copy[f'has_{mutation}'].astype(int)
        mutation_counts_tsne += df_tsne_copy[f'has_{mutation}'].astype(int)
    
    # Create mutation count plot (combined - legacy)
    fig, axes = plt.subplots(1, 2, figsize=(20, 8))
    
    # UMAP plot colored by number of mutations
    ax = axes[0]
    scatter = ax.scatter(X_umap[:, 0], X_umap[:, 1], c=mutation_counts_umap, 
                        cmap='viridis', s=60, alpha=0.8, edgecolors='black', linewidth=0.5)
    ax.set_title('UMAP: Number of Mutations per Patient', fontsize=FONT_SIZES['subtitle'], fontweight='bold')
    ax.set_xlabel('UMAP 1', fontsize=FONT_SIZES['label'])
    ax.set_ylabel('UMAP 2', fontsize=FONT_SIZES['label'])
    cbar = plt.colorbar(scatter, ax=ax)
    cbar.set_label('Number of Mutations', fontsize=FONT_SIZES['label'])
    ax.grid(True, alpha=0.3)
    
    # t-SNE plot colored by number of mutations
    ax = axes[1]
    scatter = ax.scatter(X_tsne[:, 0], X_tsne[:, 1], c=mutation_counts_tsne, 
                        cmap='viridis', s=60, alpha=0.8, edgecolors='black', linewidth=0.5)
    ax.set_title('t-SNE: Number of Mutations per Patient', fontsize=FONT_SIZES['subtitle'], fontweight='bold')
    ax.set_xlabel('t-SNE 1', fontsize=FONT_SIZES['label'])
    ax.set_ylabel('t-SNE 2', fontsize=FONT_SIZES['label'])
    cbar = plt.colorbar(scatter, ax=ax)
    cbar.set_label('Number of Mutations', fontsize=FONT_SIZES['label'])
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(plots_dir / "mutations_count_heatmap_umap_tsne.png", dpi=300, bbox_inches='tight')
    plt.close()
    
    # ========================================================================
    # 4. PUBLICATION-QUALITY SEPARATE PLOTS: Mutation burden
    # ========================================================================
    
    # UMAP - Mutation Burden (separate plot for publication)
    fig, ax = plt.subplots(figsize=(10, 8))
    scatter = ax.scatter(X_umap[:, 0], X_umap[:, 1], c=mutation_counts_umap, 
                        cmap='viridis', s=60, alpha=0.8, edgecolors='black', linewidth=0.5)
    ax.set_title('Mutation Burden', fontsize=FONT_SIZES['annotation'], fontweight='bold')
    ax.set_xlabel('UMAP 1', fontsize=FONT_SIZES['subtitle'], fontweight='bold')
    ax.set_ylabel('UMAP 2', fontsize=FONT_SIZES['subtitle'], fontweight='bold')
    cbar = plt.colorbar(scatter, ax=ax, pad=0.02)
    cbar.set_label('Mutation Burden', fontsize=FONT_SIZES['subtitle'], fontweight='bold')
    cbar.ax.tick_params(labelsize=12)
    ax.tick_params(labelsize=12)
    ax.grid(True, alpha=0.3, linestyle='--', linewidth=0.5)
    plt.tight_layout()
    plt.savefig(plots_dir / "mutation_burden_umap.png", dpi=300, bbox_inches='tight')
    plt.close()
    
    # t-SNE - Mutation Burden (separate plot for publication)
    fig, ax = plt.subplots(figsize=(10, 8))
    scatter = ax.scatter(X_tsne[:, 0], X_tsne[:, 1], c=mutation_counts_tsne, 
                        cmap='viridis', s=60, alpha=0.8, edgecolors='black', linewidth=0.5)
    ax.set_title('Mutation Burden', fontsize=FONT_SIZES['annotation'], fontweight='bold')
    ax.set_xlabel('t-SNE 1', fontsize=FONT_SIZES['subtitle'], fontweight='bold')
    ax.set_ylabel('t-SNE 2', fontsize=FONT_SIZES['subtitle'], fontweight='bold')
    cbar = plt.colorbar(scatter, ax=ax, pad=0.02)
    cbar.set_label('Mutation Burden', fontsize=FONT_SIZES['subtitle'], fontweight='bold')
    cbar.ax.tick_params(labelsize=12)
    ax.tick_params(labelsize=12)
    ax.grid(True, alpha=0.3, linestyle='--', linewidth=0.5)
    plt.tight_layout()
    plt.savefig(plots_dir / "mutation_burden_tsne.png", dpi=300, bbox_inches='tight')
    plt.close()
    
    # ========================================================================
    # 5. PUBLICATION-QUALITY HISTOGRAMS: Per-patient overlaid
    # ========================================================================
    
    # Get unique patients
    unique_patients = sort_patients_by_config_order(df_umap['patient_id'].unique())
    
    if len(unique_patients) > 1:
        # Use custom patient colors from color_config
        patient_color_map_hist = get_patient_colormap(unique_patients)
        
        # Create overlaid histogram for mutation burden per patient
        fig, ax = plt.subplots(figsize=(12, 8))
        
        # Calculate mutation burden per patient and plot with peak normalization
        # For discrete integer data (mutation burden), we'll use a hybrid approach:
        # smooth KDE for visualization but respecting the discrete nature
        from scipy.stats import gaussian_kde
        
        for patient in unique_patients:
            patient_mask = df_umap['patient_id'] == patient
            patient_mutation_counts = mutation_counts_umap[patient_mask]
            
            if len(patient_mutation_counts) > 5:
                try:
                    # Use KDE with smaller bandwidth for discrete data
                    kde = gaussian_kde(patient_mutation_counts, bw_method=0.3)
                    
                    # Create smooth x-axis points
                    x_smooth = np.linspace(0, max(mutation_counts_umap), 300)
                    y_smooth = kde(x_smooth)
                    
                    # Normalize so peak = 1.0
                    if y_smooth.max() > 0:
                        y_smooth_normalized = y_smooth / y_smooth.max()
                    else:
                        y_smooth_normalized = y_smooth
                    
                    # Plot smooth curve
                    ax.plot(x_smooth, y_smooth_normalized,
                           label=f'Patient {patient}', 
                           color=patient_color_map_hist[patient],
                           linewidth=2.5, alpha=0.8)
                    
                    # Add subtle filled area
                    ax.fill_between(x_smooth, y_smooth_normalized, 
                                   alpha=0.15, color=patient_color_map_hist[patient])
                except:
                    # Fallback to histogram for discrete bins
                    bin_edges = np.arange(0, int(max(mutation_counts_umap)) + 2)
                    counts, _ = np.histogram(patient_mutation_counts, bins=bin_edges)
                    if counts.max() > 0:
                        counts_normalized = counts / counts.max()
                    else:
                        counts_normalized = counts
                    bin_centers = (bin_edges[:-1] + bin_edges[1:]) / 2
                    ax.plot(bin_centers, counts_normalized,
                           label=f'Patient {patient}', 
                           color=patient_color_map_hist[patient],
                           linewidth=2.5, alpha=0.8,
                           drawstyle='steps-mid')
            elif len(patient_mutation_counts) > 0:
                # For small samples, use discrete histogram
                bin_edges = np.arange(0, int(max(mutation_counts_umap)) + 2)
                counts, _ = np.histogram(patient_mutation_counts, bins=bin_edges)
                if counts.max() > 0:
                    counts_normalized = counts / counts.max()
                else:
                    counts_normalized = counts
                bin_centers = (bin_edges[:-1] + bin_edges[1:]) / 2
                ax.plot(bin_centers, counts_normalized,
                       label=f'Patient {patient}', 
                       color=patient_color_map_hist[patient],
                       linewidth=2.5, alpha=0.8,
                       drawstyle='steps-mid')
        
        ax.set_title('Mutation Burden Distribution by Patient', fontsize=FONT_SIZES['annotation'], fontweight='bold')
        ax.set_xlabel('Mutation Burden', fontsize=FONT_SIZES['subtitle'], fontweight='bold')
        ax.set_ylabel('Normalized Frequency (Peak = 1.0)', fontsize=FONT_SIZES['subtitle'], fontweight='bold')
        ax.legend(fontsize=FONT_SIZES['label'], loc='upper right')
        ax.tick_params(labelsize=12)
        ax.grid(True, alpha=0.3, linestyle='--', linewidth=0.5)
        ax.set_ylim(0, 1.15)  # Set y-axis to show normalized scale
        plt.tight_layout()
        plt.savefig(plots_dir / "mutation_burden_histogram_by_patient.png", dpi=300, bbox_inches='tight')
        plt.close()
    
    print(f"  [OK] Comprehensive mutation visualizations saved:")
    print(f"    - mutations_all_colored_umap_tsne.png: All mutations with different colors")
    print(f"    - mutations_individual_umap.png: Each mutation highlighted separately (UMAP)")
    print(f"    - mutations_individual_tsne.png: Each mutation highlighted separately (t-SNE)")
    print(f"    - mutations_count_heatmap_umap_tsne.png: Heatmap showing mutation count per patient")
    print(f"    - mutation_burden_umap.png: Publication-quality UMAP with mutation burden")
    print(f"    - mutation_burden_tsne.png: Publication-quality t-SNE with mutation burden")
    print(f"    - mutation_burden_histogram_by_patient.png: Per-patient mutation burden histograms")
    print(f"    Total mutations visualized: {len(present_mutations)}")

def create_standard_umap_tsne_plots(X_umap, X_tsne, df, plots_dir):
    """
    Create standard UMAP and t-SNE visualizations colored by various attributes.
    Calls all the detailed visualization functions.
    
    Parameters:
    -----------
    X_umap : np.ndarray
        UMAP embeddings (N x 2)
    X_tsne : np.ndarray
        t-SNE embeddings (N x 2)
    df : pd.DataFrame
        DataFrame with corresponding data
    plots_dir : Path
        Output directory for plots
    """
    print("  Creating standard colored UMAP and t-SNE plots...")
    
    # Create treatment status plot
    create_treatment_status_plot(X_umap, X_tsne, df, df, plots_dir)
    
    # Create patient comparison plots
    create_patient_comparison_plots(X_umap, X_tsne, df, df, plots_dir)
    
    # Create leukemia subtype plots
    create_leukemia_subtype_plots(X_umap, X_tsne, df, df, plots_dir)
    
    # Create cell type plots
    create_cell_type_plots(X_umap, X_tsne, df, df, plots_dir)
    
    print("  [OK] Standard colored UMAP and t-SNE plots created!")

def create_leukemia_subtype_plots(X_umap, X_tsne, df_umap, df_tsne, plots_dir):
    """
    Create comprehensive UMAP and t-SNE plots colored by leukemia subtypes.
    
    Creates visualizations for:
    1. All subtypes with different colors
    2. Individual plots for each subtype (focusing on AML-MRC and other key subtypes)
    3. Subtype distribution analysis
    """
    
    # Get leukemia subtypes that are actually present in the data
    present_subtypes = []
    for subtype in ALL_LEUKEMIA_SUBTYPES:
        if f'is_{subtype}' in df_umap.columns and df_umap[f'is_{subtype}'].any():
            present_subtypes.append(subtype)
    
    if not present_subtypes:
        print("  No leukemia subtypes found in data")
        return
    
    print(f"  Creating leukemia subtype plots for: {present_subtypes}")
    
    # ========================================================================
    # 1. COMBINED PLOT: All subtypes with different colors
    # ========================================================================
    fig, axes = plt.subplots(1, 2, figsize=(24, 10))
    
    # Define distinct colors for subtypes (use a qualitative colormap)
    subtype_colors = plt.cm.Set1(np.linspace(0, 1, len(present_subtypes)))
    subtype_color_map = {subtype: color for subtype, color in zip(present_subtypes, subtype_colors)}
    
    # UMAP plot - all subtypes with different colors
    ax = axes[0]
    
    # First plot all points without specific subtypes in light gray
    no_subtype_mask = True
    for subtype in present_subtypes:
        no_subtype_mask = no_subtype_mask & (~df_umap[f'is_{subtype}'])
    
    if np.any(no_subtype_mask):
        ax.scatter(X_umap[no_subtype_mask, 0], X_umap[no_subtype_mask, 1], 
                  c='lightgray', label='Unknown/Other', alpha=0.3, s=25)
    
    # Plot each subtype with its own color - enhanced visibility
    for i, subtype in enumerate(present_subtypes):
        mask = df_umap[f'is_{subtype}'] == True
        if np.any(mask):
            # Count patients and ROIs with this subtype
            n_rois_with_subtype = np.sum(mask)
            n_patients_with_subtype = len(df_umap[mask]['patient_id'].unique())
            
            ax.scatter(X_umap[mask, 0], X_umap[mask, 1], 
                      c=[subtype_color_map[subtype]], 
                      label=f'{subtype} ({n_patients_with_subtype}p, {n_rois_with_subtype}r)', 
                      alpha=0.9, s=80, edgecolors='black', linewidth=1.0)
    
    ax.set_title('UMAP: All Leukemia Subtypes (Each Color = Different Subtype)', 
                fontsize=FONT_SIZES['subtitle'], fontweight='bold')
    ax.set_xlabel('UMAP 1')
    ax.set_ylabel('UMAP 2')
    ax.legend(bbox_to_anchor=(1.05, 1), loc='upper left', fontsize=FONT_SIZES['tick'])
    ax.grid(True, alpha=0.3)
    
    # t-SNE plot with subtypes
    ax = axes[1]
    
    # First plot all points without specific subtypes in light gray
    no_subtype_mask_tsne = True
    for subtype in present_subtypes:
        no_subtype_mask_tsne = no_subtype_mask_tsne & (~df_tsne[f'is_{subtype}'])
    
    if np.any(no_subtype_mask_tsne):
        ax.scatter(X_tsne[no_subtype_mask_tsne, 0], X_tsne[no_subtype_mask_tsne, 1], 
                  c='lightgray', label='Unknown/Other', alpha=0.3, s=25)
    
    # Plot each subtype with its own color - enhanced visibility
    for i, subtype in enumerate(present_subtypes):
        mask = df_tsne[f'is_{subtype}'] == True
        if np.any(mask):
            # Count patients and ROIs with this subtype
            n_rois_with_subtype = np.sum(mask)
            n_patients_with_subtype = len(df_tsne[mask]['patient_id'].unique())
            
            ax.scatter(X_tsne[mask, 0], X_tsne[mask, 1], 
                      c=[subtype_color_map[subtype]], 
                      label=f'{subtype} ({n_patients_with_subtype}p, {n_rois_with_subtype}r)', 
                      alpha=0.9, s=80, edgecolors='black', linewidth=1.0)
    
    ax.set_title('t-SNE: All Leukemia Subtypes (Each Color = Different Subtype)', 
                fontsize=FONT_SIZES['subtitle'], fontweight='bold')
    ax.set_xlabel('t-SNE 1')
    ax.set_ylabel('t-SNE 2')
    ax.legend(bbox_to_anchor=(1.05, 1), loc='upper left', fontsize=FONT_SIZES['tick'])
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(plots_dir / "leukemia_subtypes_all_colored_umap_tsne.png", dpi=300, bbox_inches='tight')
    plt.close()
    
    # ========================================================================
    # 2. INDIVIDUAL SUBTYPE PLOTS: Each subtype highlighted separately
    #    with patient-specific color shades
    # ========================================================================
    
    # Get unique patients for color mapping
    unique_patients = sort_patients_by_config_order(df_umap['patient_id'].unique())
    patient_color_map = get_patient_colormap(unique_patients)
    
    # UMAP individual subtype plots
    n_cols = 3
    n_rows = (len(present_subtypes) + n_cols - 1) // n_cols
    
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(5*n_cols, 4*n_rows))
    fig.suptitle('UMAP: Individual Leukemia Subtypes - Patient-Colored (One Subtype Per Plot)', 
                fontsize=FONT_SIZES['annotation'], fontweight='bold')
    
    for i, subtype in enumerate(present_subtypes):
        row = i // n_cols
        col = i % n_cols
        ax = axes[row][col] if n_rows > 1 else axes[col]
        
        # Plot all points in light gray first (even more subtle)
        ax.scatter(X_umap[:, 0], X_umap[:, 1], c='lightgray', alpha=0.2, s=20, 
                  label='Other subtypes')
        
        # Highlight points with this specific subtype, colored by patient
        mask_pos = df_umap[f'is_{subtype}']
        if np.any(mask_pos):
            # Color each patient's points differently for the selected subtype
            n_patients_with_subtype = len(df_umap[mask_pos]['patient_id'].unique())
            
            for patient_id in unique_patients:
                patient_mask = mask_pos & (df_umap['patient_id'] == patient_id)
                if np.any(patient_mask):
                    patient_color = patient_color_map[patient_id]
                    ax.scatter(X_umap[patient_mask, 0], X_umap[patient_mask, 1], 
                              c=[patient_color], alpha=0.9, s=100, 
                              edgecolors='black', linewidth=1.5,
                              label=f'{patient_id}')
            
            # Add count to title
            n_rois_with_subtype = np.sum(mask_pos)
            ax.set_title(f'{subtype}\n({n_patients_with_subtype} patients, {n_rois_with_subtype} ROIs)', 
                        fontsize=FONT_SIZES['label'], fontweight='bold')
        else:
            ax.set_title(f'{subtype}\n(0 patients)', fontsize=FONT_SIZES['label'], fontweight='bold')
        
        ax.set_xlabel('UMAP 1', fontsize=FONT_SIZES['tick'])
        ax.set_ylabel('UMAP 2', fontsize=FONT_SIZES['tick'])
        ax.legend(fontsize=FONT_SIZES['annotation'], loc='best')
        ax.grid(True, alpha=0.3)
    
    # Hide empty subplots
    for i in range(len(present_subtypes), n_rows * n_cols):
        row = i // n_cols
        col = i % n_cols
        if n_rows > 1:
            axes[row][col].set_visible(False)
        else:
            axes[col].set_visible(False)
    
    plt.tight_layout()
    plt.savefig(plots_dir / "leukemia_subtypes_individual_umap.png", dpi=300, bbox_inches='tight')
    plt.close()
    
    # Similar t-SNE individual plots
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(5*n_cols, 4*n_rows))
    fig.suptitle('t-SNE: Individual Leukemia Subtypes - Patient-Colored (One Subtype Per Plot)', 
                fontsize=FONT_SIZES['annotation'], fontweight='bold')
    
    for i, subtype in enumerate(present_subtypes):
        row = i // n_cols
        col = i % n_cols
        ax = axes[row][col] if n_rows > 1 else axes[col]
        
        # Plot all points in light gray first
        ax.scatter(X_tsne[:, 0], X_tsne[:, 1], c='lightgray', alpha=0.2, s=20, 
                  label='Other subtypes')
        
        # Highlight points with this specific subtype, colored by patient
        mask_pos = df_tsne[f'is_{subtype}']
        if np.any(mask_pos):
            # Color each patient's points differently for the selected subtype
            n_patients_with_subtype = len(df_tsne[mask_pos]['patient_id'].unique())
            
            for patient_id in unique_patients:
                patient_mask = mask_pos & (df_tsne['patient_id'] == patient_id)
                if np.any(patient_mask):
                    patient_color = patient_color_map[patient_id]
                    ax.scatter(X_tsne[patient_mask, 0], X_tsne[patient_mask, 1],
                              c=[patient_color], alpha=0.9, s=100,
                              edgecolors='black', linewidth=1.5,
                              label=f'{patient_id}')
            
            n_rois_with_subtype = np.sum(mask_pos)
            ax.set_title(f'{subtype}\n({n_patients_with_subtype} patients, {n_rois_with_subtype} ROIs)', 
                        fontsize=FONT_SIZES['label'], fontweight='bold')
        else:
            ax.set_title(f'{subtype}\n(0 patients)', fontsize=FONT_SIZES['label'], fontweight='bold')
        
        ax.set_xlabel('t-SNE 1', fontsize=FONT_SIZES['tick'])
        ax.set_ylabel('t-SNE 2', fontsize=FONT_SIZES['tick'])
        ax.legend(fontsize=FONT_SIZES['annotation'], loc='best')
        ax.grid(True, alpha=0.3)
    
    # Hide empty subplots
    for i in range(len(present_subtypes), n_rows * n_cols):
        row = i // n_cols
        col = i % n_cols
        if n_rows > 1:
            axes[row][col].set_visible(False)
        else:
            axes[col].set_visible(False)
    
    plt.tight_layout()
    plt.savefig(plots_dir / "leukemia_subtypes_individual_tsne.png", dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"  [OK] Comprehensive leukemia subtype visualizations saved:")
    print(f"    - leukemia_subtypes_all_colored_umap_tsne.png: All subtypes with different colors")
    print(f"    - leukemia_subtypes_individual_umap.png: Each subtype highlighted separately (UMAP)")
    print(f"    - leukemia_subtypes_individual_tsne.png: Each subtype highlighted separately (t-SNE)")
    print(f"    Total subtypes visualized: {len(present_subtypes)}")
    print(f"    Focus on AML-MRC (myelodysplasia-related changes) and other key subtypes")

def create_cell_type_plots(X_umap, X_tsne, df_umap, df_tsne, plots_dir):
    """Create UMAP and t-SNE plots colored by cell types."""
    
    # Get cell types that are actually present in the data
    present_cell_types = []
    for cell_type in ALL_CELL_TYPES:
        if f'has_{cell_type}' in df_umap.columns and df_umap[f'has_{cell_type}'].any():
            present_cell_types.append(cell_type)
    
    if not present_cell_types:
        print("  No cell types found in data")
        return
    
    # Create plots for each cell type
    n_cell_types = len(present_cell_types)
    n_cols = min(3, n_cell_types)
    n_rows = (n_cell_types + n_cols - 1) // n_cols
    
    # Color palette for cell types
    cell_type_colors = plt.cm.Set3(np.linspace(0, 1, len(present_cell_types)))
    
    # UMAP plots
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(6*n_cols, 5*n_rows))
    if n_rows == 1 and n_cols == 1:
        axes = np.array([[axes]])
    elif n_rows == 1:
        axes = axes.reshape(1, -1)
    elif n_cols == 1:
        axes = axes.reshape(-1, 1)
    else:
        axes = np.atleast_2d(axes)
    fig.suptitle('UMAP: Cell Types', fontsize=FONT_SIZES['annotation'], fontweight='bold')
    
    for i, cell_type in enumerate(present_cell_types):
        row = i // n_cols
        col = i % n_cols
        ax = axes[row, col]  # axes is always 2D
        color = cell_type_colors[i]
        
        # Plot points without cell type in gray
        mask_neg = ~df_umap[f'has_{cell_type}']
        ax.scatter(X_umap[mask_neg, 0], X_umap[mask_neg, 1], 
                  c='lightgray', label=f'{cell_type} absent', alpha=0.5, s=30)
        
        # Plot points with cell type in color
        mask_pos = df_umap[f'has_{cell_type}']
        if np.any(mask_pos):
            ax.scatter(X_umap[mask_pos, 0], X_umap[mask_pos, 1], 
                      c=[color], label=f'{cell_type} present', alpha=0.8, s=50)
        
        ax.set_title(f'{cell_type}', fontsize=FONT_SIZES['label'], fontweight='bold')
        ax.set_xlabel('UMAP 1')
        ax.set_ylabel('UMAP 2')
        ax.legend(fontsize=FONT_SIZES['tick'])
        ax.grid(True, alpha=0.3)
    
    # Hide empty subplots
    for i in range(n_cell_types, n_rows * n_cols):
        row = i // n_cols
        col = i % n_cols
        ax = axes[row, col]  # axes is always 2D
        ax.set_visible(False)
    
    plt.tight_layout()
    plt.savefig(plots_dir / "cell_types_umap.png", dpi=300, bbox_inches='tight')
    plt.close()
    
    # t-SNE plots
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(6*n_cols, 5*n_rows))
    if n_rows == 1 and n_cols == 1:
        axes = np.array([[axes]])
    elif n_rows == 1:
        axes = axes.reshape(1, -1)
    elif n_cols == 1:
        axes = axes.reshape(-1, 1)
    else:
        axes = np.atleast_2d(axes)
    fig.suptitle('t-SNE: Cell Types', fontsize=FONT_SIZES['annotation'], fontweight='bold')
    
    for i, cell_type in enumerate(present_cell_types):
        row = i // n_cols
        col = i % n_cols
        ax = axes[row, col]  # axes is always 2D
        color = cell_type_colors[i]
        
        # Plot points without cell type in gray
        mask_neg = ~df_tsne[f'has_{cell_type}']
        ax.scatter(X_tsne[mask_neg, 0], X_tsne[mask_neg, 1], 
                  c='lightgray', label=f'{cell_type} absent', alpha=0.5, s=30)
        
        # Plot points with cell type in color
        mask_pos = df_tsne[f'has_{cell_type}']
        if np.any(mask_pos):
            ax.scatter(X_tsne[mask_pos, 0], X_tsne[mask_pos, 1], 
                      c=[color], label=f'{cell_type} present', alpha=0.8, s=50)
        
        ax.set_title(f'{cell_type}', fontsize=FONT_SIZES['label'], fontweight='bold')
        ax.set_xlabel('t-SNE 1')
        ax.set_ylabel('t-SNE 2')
        ax.legend(fontsize=FONT_SIZES['tick'])
        ax.grid(True, alpha=0.3)
    
    # Hide empty subplots
    for i in range(n_cell_types, n_rows * n_cols):
        row = i // n_cols
        col = i % n_cols
        ax = axes[row, col]  # axes is always 2D
        ax.set_visible(False)
    
    plt.tight_layout()
    plt.savefig(plots_dir / "cell_types_tsne.png", dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"  [OK] Cell type visualizations saved for {len(present_cell_types)} cell types")

def create_patient_comparison_plots(X_umap, X_tsne, df_umap, df_tsne, plots_dir):
    """Create UMAP and t-SNE plots colored by individual patients."""
    
    # Get unique patients
    unique_patients = sort_patients_by_config_order(df_umap['patient_id'].unique())
    
    if len(unique_patients) <= 1:
        print("  Not enough patients for comparison plots")
        return
    
    # Use custom patient colors from color_config
    patient_color_map = get_patient_colormap(unique_patients)

    # UMAP plot (combined with t-SNE - legacy)
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    
    ax = axes[0]
    for patient in unique_patients:
        mask = df_umap['patient_id'] == patient
        if np.any(mask):
            ax.scatter(X_umap[mask, 0], X_umap[mask, 1], 
                      c=[patient_color_map[patient]], label=patient, alpha=0.7, s=50)
    
    ax.set_title('UMAP: All Patients', fontsize=FONT_SIZES['subtitle'], fontweight='bold')
    ax.set_xlabel('UMAP 1')
    ax.set_ylabel('UMAP 2')
    ax.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    ax.grid(True, alpha=0.3)
    
    # t-SNE plot
    ax = axes[1]
    for patient in unique_patients:
        mask = df_tsne['patient_id'] == patient
        if np.any(mask):
            ax.scatter(X_tsne[mask, 0], X_tsne[mask, 1], 
                      c=[patient_color_map[patient]], label=patient, alpha=0.7, s=50)
    
    ax.set_title('t-SNE: All Patients', fontsize=FONT_SIZES['subtitle'], fontweight='bold')
    ax.set_xlabel('t-SNE 1')
    ax.set_ylabel('t-SNE 2')
    ax.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(plots_dir / "patients_umap_tsne.png", dpi=300, bbox_inches='tight')
    plt.close()
    
    # ========================================================================
    # PUBLICATION-QUALITY SEPARATE UMAP PLOT: Patient Phenotypes
    # ========================================================================
    
    fig, ax = plt.subplots(figsize=(10, 8))
    
    for patient in unique_patients:
        mask = df_umap['patient_id'] == patient
        if np.any(mask):
            ax.scatter(X_umap[mask, 0], X_umap[mask, 1], 
                      c=[patient_color_map[patient]], label=f'Patient {patient}', 
                      alpha=0.75, s=65, edgecolors='black', linewidth=0.5)
    
    ax.set_title('Patient Phenotypes', fontsize=FONT_SIZES['annotation'], fontweight='bold')
    ax.set_xlabel('UMAP 1', fontsize=FONT_SIZES['subtitle'], fontweight='bold')
    ax.set_ylabel('UMAP 2', fontsize=FONT_SIZES['subtitle'], fontweight='bold')
    ax.legend(fontsize=FONT_SIZES['label'], loc='best', framealpha=0.9)
    ax.tick_params(labelsize=12)
    ax.grid(True, alpha=0.3, linestyle='--', linewidth=0.5)
    plt.tight_layout()
    plt.savefig(plots_dir / "patient_phenotypes_umap.png", dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"  [OK] Patient comparison visualizations saved for {len(unique_patients)} patients")
    print(f"    - patients_umap_tsne.png: Combined UMAP and t-SNE plots")
    print(f"    - patient_phenotypes_umap.png: Publication-quality UMAP with patient phenotypes")

# Global variables to cache UMAP and t-SNE results
_CACHED_UMAP_TSNE_RESULTS = None

def calculate_optimized_umap_tsne(df, feature_cols, scaling_method='standard'):
    """
    Calculate optimized UMAP and t-SNE embeddings once and cache for reuse.
    Uses all available metrics and optimized parameters for better clustering.
    
    Parameters:
    -----------
    df : pd.DataFrame
        Combined DataFrame with all ROI data
    feature_cols : list
        List of all available feature column names
    scaling_method : str, optional
        Scaling method to use: 'standard', 'quantile', 'robust', or 'custom' (default: 'standard')
        - 'standard': StandardScaler (z-score normalization)
        - 'quantile': QuantileTransformer (uniform distribution)
        - 'robust': RobustScaler (less sensitive to outliers, using IQR)
        - 'custom': Mix of standard and pre-scaled features
        
    Returns:
    --------
    dict: Contains X_umap, X_tsne, scaler, feature_cols_used, df_indices
    """
    global _CACHED_UMAP_TSNE_RESULTS
    
    # Initialize cache if not exists
    if '_CACHED_UMAP_TSNE_RESULTS' not in globals():
        _CACHED_UMAP_TSNE_RESULTS = None
    
    # Create cache key based on feature columns and scaling method to ensure cache is invalidated when features or scaling change
    cache_key = (tuple(sorted(feature_cols)), scaling_method)
    
    if _CACHED_UMAP_TSNE_RESULTS is not None and _CACHED_UMAP_TSNE_RESULTS.get('cache_key') == cache_key:
        print("Using cached UMAP/t-SNE results...")
        return _CACHED_UMAP_TSNE_RESULTS
    
    print("\n" + "="*60)
    print("COMPUTING OPTIMIZED UMAP AND t-SNE EMBEDDINGS")
    print("="*60)
    
    # Use ALL available feature columns (mean, median, std versions)
    # Filter out non-numeric columns and those with too many NaN values
    valid_features = []
    for col in feature_cols:
        if col in df.columns:
            col_data = df[col]
            if pd.api.types.is_numeric_dtype(col_data):
                # Keep features with at least 70% non-NaN values
                if col_data.notna().sum() / len(col_data) >= 0.7:
                    valid_features.append(col)
    
    print(f"Using {len(valid_features)} features out of {len(feature_cols)} available")
    print(f"Features include: mean, median, std aggregations and individual metrics")
    
    # Prepare data
    X = df[valid_features].copy()
    
    # Fill NaN values with column medians and handle infinite values
    X_filled = X.fillna(X.median())
    
    # Replace infinite values with finite values
    X_filled = X_filled.replace([np.inf, -np.inf], np.nan)
    X_filled = X_filled.fillna(X_filled.median())
    
    # Final check: ensure all values are finite
    X_clean = X_filled.select_dtypes(include=[np.number])
    
    # Remove any columns that still have non-finite values
    finite_mask = np.isfinite(X_clean).all(axis=0)
    X_clean = X_clean.loc[:, finite_mask]
    
    # Remove any rows that still have non-finite values
    row_finite_mask = np.isfinite(X_clean).all(axis=1)
    X_clean = X_clean.loc[row_finite_mask, :]
    df_clean = df.loc[X_clean.index].copy()       # Keep corresponding rows
    
    print(f"Final data shape: {X_clean.shape}")
    print(f"Features after cleaning: {X_clean.shape[1]}")
    
    # Verify data is completely clean
    if not np.isfinite(X_clean).all().all():
        print("WARNING: Non-finite values detected after cleaning!")
        # Additional cleanup
        X_clean = X_clean.replace([np.inf, -np.inf], np.nan).fillna(0)
        print("Applied additional cleanup - replaced remaining non-finite values with 0")
    
    # Apply selected scaling method
    if scaling_method == 'standard':
        print("Using StandardScaler (z-score normalization)")
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X_clean)
    elif scaling_method == 'quantile':
        print("Using QuantileTransformer (uniform distribution)")
        scaler = QuantileTransformer(output_distribution='uniform', random_state=42)
        X_scaled = scaler.fit_transform(X_clean)
    elif scaling_method == 'robust':
        print("Using RobustScaler (less sensitive to outliers - uses IQR)")
        scaler = RobustScaler()
        X_scaled = scaler.fit_transform(X_clean)
    elif scaling_method == 'custom':
        print("Using custom scaling (skip features already in [0,1] range)")
        # Define features that are already in [0,1] range and should not be scaled
        skip_features = []
        for col in X_clean.columns:
            if col.startswith('perc_') or col.startswith('Fraction') or col == 'num_changepoints':
                # Check if values are actually in [0,1] range
                col_min, col_max = X_clean[col].min(), X_clean[col].max()
                if 0 <= col_min and col_max <= 1:
                    skip_features.append(col)
        
        print(f"Skipping scaling for {len(skip_features)} features: {skip_features}")
        
        # Apply StandardScaler only to features not in skip_features
        X_scaled = X_clean.copy()
        scaler = StandardScaler()
        scale_features = [col for col in X_clean.columns if col not in skip_features]
        if scale_features:
            X_scaled[scale_features] = scaler.fit_transform(X_clean[scale_features])
        else:
            # If no features to scale, just convert to numpy array
            X_scaled = X_clean.values
            scaler = None
    else:
        raise ValueError(f"Unknown scaling_method: {scaling_method}. Choose 'standard', 'quantile', 'robust', or 'custom'")
    
    # Ensure X_scaled is a numpy array
    if not isinstance(X_scaled, np.ndarray):
        X_scaled = X_scaled.values
    
    # Remove all-zero columns after scaling
    # Check which columns are all zeros
    zero_cols = np.all(X_scaled == 0, axis=0)
    n_zero_cols = np.sum(zero_cols)
    
    if n_zero_cols > 0:
        print(f"\nRemoving {n_zero_cols} all-zero columns after scaling...")
        zero_col_names = [X_clean.columns[i] for i in range(len(X_clean.columns)) if zero_cols[i]]
        print(f"All-zero columns: {zero_col_names}")
        
        # Keep only non-zero columns
        X_scaled = X_scaled[:, ~zero_cols]
        X_clean = X_clean.loc[:, ~zero_cols]
        
        print(f"Data shape after removing zero columns: {X_scaled.shape}")
    else:
        print("\n[OK] No all-zero columns detected after scaling")
    
    # Final verification that scaled data is finite
    if not np.isfinite(X_scaled).all():
        print("WARNING: Non-finite values in scaled data!")
        X_scaled = np.nan_to_num(X_scaled, nan=0.0, posinf=0.0, neginf=0.0)
        print("Applied np.nan_to_num to ensure finite values")
    
    print("Computing optimized UMAP embedding...")
    # Optimized UMAP parameters for better clustering
    n_neighbors = min(50, max(15, len(df_clean) // 10))  # Adaptive based on data size
    min_dist = 0.05  # Tighter clusters
    
    umap_reducer = umap.UMAP(
        n_neighbors=n_neighbors,
        min_dist=min_dist, 
        n_components=2, 
        random_state=42,
        metric='euclidean',
        verbose=True
    )
    X_umap = umap_reducer.fit_transform(X_scaled)
    
    print("Computing t-SNE embedding...")
    # Optimized t-SNE parameters
    perplexity = min(50, max(10, len(df_clean) // 8))  # Adaptive perplexity
    
    tsne = TSNE(
        n_components=2, 
        random_state=42, 
        perplexity=perplexity,
        learning_rate='auto',
        n_iter=1000,
        early_exaggeration=12.0,
        init='pca'
    )
    X_tsne = tsne.fit_transform(X_scaled)
    
    print(f"[OK] UMAP completed with n_neighbors={n_neighbors}, min_dist={min_dist}")
    print(f"[OK] t-SNE completed with perplexity={perplexity}")
    
    # Cache results
    _CACHED_UMAP_TSNE_RESULTS = {
        'X_umap': X_umap,
        'X_tsne': X_tsne,
        'X_scaled': X_scaled,
        'scaler': scaler,
        'scaling_method': scaling_method,
        'feature_cols_used': list(X_clean.columns),
        'df_clean': df_clean,
        'umap_reducer': umap_reducer,
        'tsne_params': {'perplexity': perplexity},
        'cache_key': cache_key
    }
    
    print("[OK] Results cached for reuse across all visualizations")
    
    return _CACHED_UMAP_TSNE_RESULTS


def sweep_umap_parameters(df, feature_cols, output_dir,
                          n_neighbors_list=None,
                          min_dist_list=None,
                          metrics_list=None,
                          n_components_list=None,
                          spread_list=None,
                          repulsion_list=None,
                          local_connectivity_list=None,
                          negative_sample_rate_list=None,
                          random_states=None,
                          max_examples_per_plot=5000):
    """
    Sweep UMAP parameters and save UMAP projections colored by patient and by mutations.

    Parameters:
    -----------
    df : pd.DataFrame
        Combined DataFrame with ROI data (may be uncleaned; function will clean similarly to calculate_optimized_umap_tsne)
    feature_cols : list
        List of feature columns to use for UMAP
    output_dir : Path or str
        Directory where sweep plots will be saved. Creates `umap_parameter_sweep` subdirectory.
    n_neighbors_list : list[int]
        List of n_neighbors values to try. If None, defaults to [15, 30, 50]
    min_dist_list : list[float]
        List of min_dist values to try. If None, defaults to [0.001, 0.05, 0.2]
    metrics_list : list[str]
        List of distance metrics to try. If None, defaults to ['euclidean']
    n_components : int
        Number of UMAP components (2 by default)
    random_states : list[int]
        Random seeds to try. If None, defaults to [42]
    max_examples_per_plot : int
        To keep plots readable and fast, subsample to this many points if dataset is larger.

    Produces PNG files in output_dir/umap_parameter_sweep with filenames describing parameters.
    """
    from pathlib import Path
    output_dir = Path(output_dir)
    sweep_dir = output_dir / "umap_parameter_sweep"
    sweep_dir.mkdir(parents=True, exist_ok=True)

    # MINIMAL sweep parameters for fast iteration (1-2 options each, 3-5 random seeds)
    if n_neighbors_list is None:
        n_neighbors_list = [15, 50]  # Single default value
    if min_dist_list is None:
        min_dist_list = [0.05, 0.1]  # Single default value
    if metrics_list is None:
        metrics_list = ['euclidean']  # Single metric
    if n_components_list is None:
        n_components_list = [2]  # 2D embedding
    if spread_list is None:
        spread_list = [1.0]  # Single default
    if repulsion_list is None:
        repulsion_list = [1.0]  # Single default
    if local_connectivity_list is None:
        local_connectivity_list = [1.0]  # Single default
    if negative_sample_rate_list is None:
        negative_sample_rate_list = [5]  # Single default
    if random_states is None:
        random_states = [1, 42, 123, 456, 789]  # 5 different random seeds for robustness

    # Prepare and clean features like calculate_optimized_umap_tsne
    valid_features = []
    for col in feature_cols:
        if col in df.columns and pd.api.types.is_numeric_dtype(df[col]):
            if df[col].notna().sum() / len(df) >= 0.7:
                valid_features.append(col)

    if not valid_features:
        raise ValueError("No valid numeric features available for UMAP sweep")

    X = df[valid_features].copy()
    X_filled = X.fillna(X.median())
    X_filled = X_filled.replace([np.inf, -np.inf], np.nan).fillna(X_filled.median())
    X_clean = X_filled.select_dtypes(include=[np.number])
    finite_mask = np.isfinite(X_clean).all(axis=0)
    X_clean = X_clean.loc[:, finite_mask]
    row_finite_mask = np.isfinite(X_clean).all(axis=1)
    X_clean = X_clean.loc[row_finite_mask, :]
    df_clean = df.loc[X_clean.index].copy()

    # Standardize
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_clean)
    
    # Remove all-zero columns after scaling
    zero_cols = np.all(X_scaled == 0, axis=0)
    n_zero_cols = np.sum(zero_cols)
    
    if n_zero_cols > 0:
        print(f"Removing {n_zero_cols} all-zero columns after scaling...")
        zero_col_names = [X_clean.columns[i] for i in range(len(X_clean.columns)) if zero_cols[i]]
        print(f"All-zero columns: {zero_col_names}")
        X_scaled = X_scaled[:, ~zero_cols]
        X_clean = X_clean.loc[:, ~zero_cols]
        print(f"Data shape after removing zero columns: {X_scaled.shape}")

    # Subsampling indices for plotting (keeps reproducible subset)
    rng = np.random.default_rng(0)
    n_points = X_scaled.shape[0]
    if n_points > max_examples_per_plot:
        subset_idx = rng.choice(n_points, size=max_examples_per_plot, replace=False)
    else:
        subset_idx = np.arange(n_points)

    # Helper to draw and save a patient-colored and mutation-colored UMAP
    def _save_colored_plots(embedding, df_local, base_name):
        # Subset embedding and df
        emb = embedding[subset_idx]
        df_sub = df_local.iloc[subset_idx]

        # Patient-colored
        plt.figure(figsize=(8, 6))
        unique_patients = df_sub['patient_id'].astype(str).unique()
        # Use custom patient colors
        color_map = get_patient_colormap(unique_patients)
        for p in unique_patients:
            mask = df_sub['patient_id'].astype(str) == p
            plt.scatter(emb[mask, 0], emb[mask, 1], c=[color_map[p]], label=p, s=40, alpha=0.9, edgecolors='k', linewidth=0.3)
        plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left', fontsize=FONT_SIZES['annotation'])
        plt.title(f'UMAP by patient — {base_name}')
        plt.xlabel('UMAP1'); plt.ylabel('UMAP2')
        plt.tight_layout()
        plt.savefig(sweep_dir / f'umap_patients_{base_name}.png', dpi=200, bbox_inches='tight')
        plt.close()

        # Mutation count heatmap
        # Count number of mutations per ROI based on ALL_MUTATIONS flags (fall back to 'n_mutations' if not available)
        if 'n_mutations' in df_sub.columns:
            mutation_counts = df_sub['n_mutations'].values
        else:
            mutation_counts = np.zeros(len(df_sub), dtype=int)
            for m in ALL_MUTATIONS:
                flag_col = f'has_{m}'
                if flag_col in df_sub.columns:
                    mutation_counts += df_sub[flag_col].astype(int).values

        plt.figure(figsize=(8, 6))
        sc = plt.scatter(emb[:, 0], emb[:, 1], c=mutation_counts, cmap='plasma', s=50, alpha=0.85, edgecolors='k', linewidth=0.2)
        cbar = plt.colorbar(sc)
        cbar.set_label('Number of mutations')
        plt.title(f'UMAP mutation count — {base_name}')
        plt.xlabel('UMAP1'); plt.ylabel('UMAP2')
        plt.tight_layout()
        plt.savefig(sweep_dir / f'umap_mutationcount_{base_name}.png', dpi=200, bbox_inches='tight')
        plt.close()

        # Individual mutation overlays: only for mutations present in subset (limit to first 6 to avoid huge grids)
        present_mutations = [m for m in ALL_MUTATIONS if f'has_{m}' in df_sub.columns and df_sub[f'has_{m}'].any()]
        if present_mutations:
            max_show = 6
            show_mutations = present_mutations[:max_show]
            n = len(show_mutations)
            cols = min(3, n)
            rows = (n + cols - 1) // cols
            fig, axes = plt.subplots(rows, cols, figsize=(5*cols, 4*rows))
            axes = np.array(axes).reshape(-1)
            for i, mut in enumerate(show_mutations):
                ax = axes[i]
                ax.scatter(emb[:, 0], emb[:, 1], c='lightgray', s=20, alpha=0.3)
                mask = df_sub[f'has_{mut}'].astype(bool).values
                if mask.any():
                    ax.scatter(emb[mask, 0], emb[mask, 1], c='tab:red', s=60, edgecolors='k', linewidth=0.4)
                ax.set_title(mut)
                ax.set_xlabel('UMAP1'); ax.set_ylabel('UMAP2')
            for j in range(n, len(axes)):
                axes[j].set_visible(False)
            plt.tight_layout()
            plt.savefig(sweep_dir / f'umap_mutations_overlay_{base_name}.png', dpi=200, bbox_inches='tight')
            plt.close()

    # Run grid (expanded)
    total_runs = (len(n_neighbors_list) * len(min_dist_list) * len(metrics_list) * len(n_components_list)
                  * len(spread_list) * len(repulsion_list) * len(local_connectivity_list) * len(negative_sample_rate_list)
                  * len(random_states))
    print(f"Starting UMAP sweep: {total_runs} total parameter combinations (may take long)")
    run_idx = 0
    for n_neighbors in n_neighbors_list:
        for min_dist in min_dist_list:
            for metric_name in metrics_list:
                for n_comp in n_components_list:
                    for spread in spread_list:
                        for repulsion in repulsion_list:
                            for local_conn in local_connectivity_list:
                                for neg_samp in negative_sample_rate_list:
                                    for seed in random_states:
                                        run_idx += 1
                                        base_name = (
                                            f'nn{n_neighbors}_md{min_dist}_m{metric_name}_nc{n_comp}'
                                            f'_sp{spread}_rep{repulsion}_lc{local_conn}_ns{neg_samp}_rs{seed}'
                                        )
                                        try:
                                            reducer = umap.UMAP(
                                                n_neighbors=int(n_neighbors),
                                                min_dist=float(min_dist),
                                                n_components=int(n_comp),
                                                metric=metric_name,
                                                random_state=int(seed),
                                                spread=float(spread),
                                                local_connectivity=float(local_conn),
                                                repulsion_strength=float(repulsion),
                                                negative_sample_rate=int(neg_samp),
                                            )
                                            emb = reducer.fit_transform(X_scaled)
                                            print(f"[{run_idx}/{total_runs}] Computed UMAP: {base_name} shape={emb.shape}")
                                            _save_colored_plots(emb, df_clean, base_name)
                                        except Exception as e:
                                            print(f"[{run_idx}/{total_runs}] Error computing UMAP for {base_name}: {e}")

    print(f"UMAP parameter sweep completed. Plots saved to: {sweep_dir}")


def compute_mutation_statistics(df, output_dir, save_csv=True, plot_histograms=True, bins=30):
    """
    Compute and save statistics per mutation, and create histograms for tracks-per-ROI.

    Parameters:
    -----------
    df : pd.DataFrame
        Combined DataFrame from `create_combined_dataframe` or similar. Must contain 'patient_id', 'roi_name' and 'n_tracks' or equivalent.
    output_dir : Path or str
        Directory where summary CSV and histograms will be saved. Creates `mutation_stats` subdirectory.
    save_csv : bool
        Whether to write a CSV summary with per-mutation statistics.
    plot_histograms : bool
        Whether to generate histograms per mutation and overall.
    bins : int
        Number of bins for histograms.

    Returns:
    -------
    pd.DataFrame
        Summary DataFrame with per-mutation statistics.
    """
    from pathlib import Path
    output_dir = Path(output_dir)
    stats_dir = output_dir / 'mutation_stats'
    stats_dir.mkdir(parents=True, exist_ok=True)

    # Ensure n_tracks exists
    if 'n_tracks' not in df.columns:
        # attempt to infer from roi data: if original ROI entries had counts in 'n_tracks' earlier, otherwise assume NaN
        df['n_tracks'] = df.get('n_tracks', np.nan)

    # Prepare results list
    rows = []

    # Overall histogram for tracks per ROI
    if plot_histograms:
        plt.figure(figsize=(8, 5))
        vals = df['n_tracks'].dropna()
        if len(vals) > 0:
            plt.hist(vals, bins=bins, color='#4E79A7', alpha=0.9)
            plt.title('Distribution of tracks per ROI (all)')
            plt.xlabel('Number of tracks per ROI')
            plt.ylabel('Count of ROIs')
            plt.tight_layout()
            plt.savefig(stats_dir / 'tracks_per_roi_overall_hist.png', dpi=200)
            plt.close()

    # For each mutation, compute stats over ROIs that have that mutation
    present_mutations = [m for m in ALL_MUTATIONS if f'has_{m}' in df.columns]
    if not present_mutations:
        # If no boolean columns, try to parse 'mutations' column (comma-separated)
        if 'mutations' in df.columns:
            # Build flags dynamically
            for m in ALL_MUTATIONS:
                df[f'has_{m}'] = df['mutations'].fillna('').str.contains(m)
            present_mutations = [m for m in ALL_MUTATIONS if f'has_{m}' in df.columns]

    for mutation in present_mutations:
        flag_col = f'has_{mutation}'
        mask = df[flag_col].astype(bool)
        n_rois = int(mask.sum())
        n_patients = int(df.loc[mask, 'patient_id'].nunique()) if n_rois > 0 else 0
        tracks = df.loc[mask, 'n_tracks'].dropna().astype(float)
        mean_tracks = float(tracks.mean()) if len(tracks) > 0 else float('nan')
        median_tracks = float(tracks.median()) if len(tracks) > 0 else float('nan')
        std_tracks = float(tracks.std()) if len(tracks) > 1 else float('nan')
        min_tracks = float(tracks.min()) if len(tracks) > 0 else float('nan')
        max_tracks = float(tracks.max()) if len(tracks) > 0 else float('nan')

        rows.append({
            'mutation': mutation,
            'n_rois': n_rois,
            'n_patients': n_patients,
            'mean_tracks_per_roi': mean_tracks,
            'median_tracks_per_roi': median_tracks,
            'std_tracks_per_roi': std_tracks,
            'min_tracks_per_roi': min_tracks,
            'max_tracks_per_roi': max_tracks
        })

        # Per-mutation histogram
        if plot_histograms and n_rois > 0:
            plt.figure(figsize=(7, 4))
            plt.hist(tracks, bins=bins, color='#E15759', alpha=0.9)
            plt.title(f'Tracks per ROI — {mutation} (n_rois={n_rois}, n_patients={n_patients})')
            plt.xlabel('Number of tracks per ROI')
            plt.ylabel('Count of ROIs')
            plt.tight_layout()
            safe_name = mutation.replace('+', 'plus').replace('/', '_')
            plt.savefig(stats_dir / f'tracks_per_roi_{safe_name}.png', dpi=200)
            plt.close()

    summary_df = pd.DataFrame(rows)
    summary_df = summary_df.sort_values('n_rois', ascending=False)

    if save_csv:
        summary_df.to_csv(stats_dir / 'mutation_summary_tracks_per_roi.csv', index=False)

    print(f"Mutation statistics saved to: {stats_dir}")
    return summary_df

def create_metric_colored_umap_tsne(df, feature_cols, output_dir, n_metrics=None, scaling_method='standard'):
    """
    Create UMAP and t-SNE plots colored by ALL metric values to understand what drives clustering.
    Uses optimized, cached UMAP/t-SNE embeddings for consistency across all visualizations.
    Creates multiple plots to handle all metrics effectively.
    
    Parameters:
    -----------
    df : pd.DataFrame
        Combined DataFrame with all ROI data
    feature_cols : list
        List of feature column names to use for coloring
    output_dir : Path
        Output directory for saving plots
    n_metrics : int, optional
        If specified, limits to top n varying metrics. If None, uses ALL metrics (default: None)
    """
    print("\n" + "="*60)
    print("CREATING METRIC-COLORED UMAP/t-SNE VISUALIZATIONS")
    print("="*60)
    print("Using ALL available metrics (mean, median, std) for comprehensive analysis")
    
    plots_dir = output_dir / "metric_colored_plots"
    plots_dir.mkdir(exist_ok=True)
    
    # Get optimized UMAP/t-SNE results
    embedding_results = calculate_optimized_umap_tsne(df, feature_cols, scaling_method)
    X_umap = embedding_results['X_umap']
    X_tsne = embedding_results['X_tsne']
    df_clean = embedding_results['df_clean']
    features_used = embedding_results['feature_cols_used']
    
    print(f"Using embeddings calculated from {len(features_used)} features")
    print(f"Embedding {len(df_clean)} ROIs (cleaned data)")
    
    # Select metrics with highest variance for visualization
    # Use ALL available metrics, not just mean
    colorable_metrics = []
    metric_variances = {}
    
    for col in features_used:
        if col in df_clean.columns:
            values = df_clean[col].dropna()
            if len(values) > 1 and values.var() > 0:
                metric_variances[col] = values.var()
                colorable_metrics.append(col)
    
    # Use ALL metrics or select top n if specified
    if n_metrics is None:
        print(f"\nUsing ALL {len(colorable_metrics)} variable metrics for visualization")
        all_metrics = sorted(metric_variances.items(), key=lambda x: x[1], reverse=True)
        selected_metrics = [metric for metric, _ in all_metrics]
        
        # Show top 10 for summary
        print(f"Top 10 most variable metrics:")
        for i, (metric, variance) in enumerate(all_metrics[:10], 1):
            metric_type = "mean" if "_mean" in metric else "median" if "_median" in metric else "std" if "_std" in metric else "raw"
            print(f"  {i}. {metric} ({metric_type}): variance = {variance:.3f}")
        if len(all_metrics) > 10:
            print(f"  ... and {len(all_metrics)-10} more metrics")
    else:
        # Select top metrics by variance
        top_metrics = sorted(metric_variances.items(), key=lambda x: x[1], reverse=True)[:n_metrics]
        selected_metrics = [metric for metric, _ in top_metrics]
        
        print(f"\nSelected top {len(selected_metrics)} most variable metrics for visualization:")
        for i, (metric, variance) in enumerate(top_metrics, 1):
            metric_type = "mean" if "_mean" in metric else "median" if "_median" in metric else "std" if "_std" in metric else "raw"
            print(f"  {i}. {metric} ({metric_type}): variance = {variance:.3f}")
    
    # Create individual plots for each metric in organized batches
    print(f"\nCreating individual metric visualizations...")
    
    # For all metrics mode, create organized folder structure
    if n_metrics is None and len(selected_metrics) > 20:
        # Create subfolders for organization
        mean_dir = plots_dir / "mean_metrics"
        median_dir = plots_dir / "median_metrics" 
        std_dir = plots_dir / "std_metrics"
        other_dir = plots_dir / "other_metrics"
        
        mean_dir.mkdir(exist_ok=True)
        median_dir.mkdir(exist_ok=True)
        std_dir.mkdir(exist_ok=True)
        other_dir.mkdir(exist_ok=True)
        
        print(f"Organizing {len(selected_metrics)} plots into subfolders by metric type")
    
    for i, metric in enumerate(selected_metrics, 1):
        metric_values = df_clean[metric].fillna(df_clean[metric].median())
        
        # Create figure with UMAP and t-SNE side by side
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 7))
        
        # UMAP plot
        scatter1 = ax1.scatter(X_umap[:, 0], X_umap[:, 1], 
                              c=metric_values, cmap='viridis', 
                              alpha=0.7, s=30, edgecolors='black', linewidth=0.1)
        ax1.set_title(f'UMAP colored by {metric}', fontsize=FONT_SIZES['subtitle'], fontweight='bold')
        ax1.set_xlabel('UMAP 1', fontweight='bold')
        ax1.set_ylabel('UMAP 2', fontweight='bold')
        ax1.grid(True, alpha=0.3)
        
        # Add colorbar for UMAP
        cbar1 = plt.colorbar(scatter1, ax=ax1, shrink=0.8)
        cbar1.set_label(metric, fontweight='bold')
        
        # t-SNE plot
        scatter2 = ax2.scatter(X_tsne[:, 0], X_tsne[:, 1], 
                              c=metric_values, cmap='viridis', 
                              alpha=0.7, s=30, edgecolors='black', linewidth=0.1)
        ax2.set_title(f't-SNE colored by {metric}', fontsize=FONT_SIZES['subtitle'], fontweight='bold')
        ax2.set_xlabel('t-SNE 1', fontweight='bold')
        ax2.set_ylabel('t-SNE 2', fontweight='bold')
        ax2.grid(True, alpha=0.3)
        
        # Add colorbar for t-SNE
        cbar2 = plt.colorbar(scatter2, ax=ax2, shrink=0.8)
        cbar2.set_label(metric, fontweight='bold')
        
        # Add statistics text
        metric_stats = f"Mean: {metric_values.mean():.3f}\nStd: {metric_values.std():.3f}\nRange: {metric_values.min():.3f} - {metric_values.max():.3f}"
        ax1.text(0.02, 0.98, metric_stats, transform=ax1.transAxes, 
                verticalalignment='top', bbox=dict(boxstyle='round', facecolor='white', alpha=0.8),
                fontsize=FONT_SIZES['annotation'])
        
        plt.tight_layout()
        
        # Clean metric name for filename
        clean_metric_name = metric.replace('/', '_').replace(' ', '_').replace('(', '').replace(')', '')
        
        # Determine appropriate subfolder for organization
        if n_metrics is None and len(selected_metrics) > 20:
            if "_mean" in metric:
                save_dir = mean_dir
            elif "_median" in metric:
                save_dir = median_dir
            elif "_std" in metric:
                save_dir = std_dir
            else:
                save_dir = other_dir
        else:
            save_dir = plots_dir
            
        plt.savefig(save_dir / f"metric_colored_{clean_metric_name}.png", 
                   dpi=300, bbox_inches='tight')
        plt.close()
        
        # Progress reporting - more frequent for large numbers of plots
        report_interval = 10 if len(selected_metrics) > 50 else 5
        if i % report_interval == 0 or i == len(selected_metrics):
            print(f"  Completed {i}/{len(selected_metrics)} individual plots")
    
    # Create comprehensive overview plots with multiple metrics
    # For ALL metrics mode, create multiple overview plots
    if n_metrics is None:
        metrics_per_overview = 9  # 3x3 grid per overview
        num_overviews = (len(selected_metrics) + metrics_per_overview - 1) // metrics_per_overview
        print(f"\nCreating {num_overviews} comprehensive overview plots for all {len(selected_metrics)} metrics...")
        
        for overview_idx in range(num_overviews):
            start_idx = overview_idx * metrics_per_overview
            end_idx = min((overview_idx + 1) * metrics_per_overview, len(selected_metrics))
            overview_metrics = selected_metrics[start_idx:end_idx]
            
            print(f"  Overview {overview_idx+1}/{num_overviews}: {len(overview_metrics)} metrics")
            
            # Calculate grid dimensions for this overview
            cols = 3
            n_overview = len(overview_metrics)
            rows = (n_overview + cols - 1) // cols
            
            fig, axes = plt.subplots(rows, cols * 2, figsize=(6*cols, 4*rows))  # Double width for UMAP+tSNE
            if rows == 1:
                axes = axes.reshape(1, -1)
    
            for i, metric in enumerate(overview_metrics):
                row = i // cols
                col = i % cols
                
                metric_values = df_clean[metric].fillna(df_clean[metric].median())
                
                # UMAP (left side)
                ax_umap = axes[row, col*2]
                scatter_umap = ax_umap.scatter(X_umap[:, 0], X_umap[:, 1], 
                                              c=metric_values, cmap='viridis', 
                                              alpha=0.7, s=15, edgecolors='black', linewidth=0.1)
                ax_umap.set_title(f'UMAP: {metric}', fontsize=FONT_SIZES['tick'], fontweight='bold')
                ax_umap.set_xlabel('UMAP 1', fontsize=FONT_SIZES['annotation'])
                ax_umap.set_ylabel('UMAP 2', fontsize=FONT_SIZES['annotation'])
                ax_umap.grid(True, alpha=0.3)
                
                # t-SNE (right side)
                ax_tsne = axes[row, col*2 + 1]
                scatter_tsne = ax_tsne.scatter(X_tsne[:, 0], X_tsne[:, 1], 
                                              c=metric_values, cmap='viridis', 
                                              alpha=0.7, s=15, edgecolors='black', linewidth=0.1)
                ax_tsne.set_title(f't-SNE: {metric}', fontsize=FONT_SIZES['tick'], fontweight='bold')
                ax_tsne.set_xlabel('t-SNE 1', fontsize=FONT_SIZES['annotation'])
                ax_tsne.set_ylabel('t-SNE 2', fontsize=FONT_SIZES['annotation'])
                ax_tsne.grid(True, alpha=0.3)
                
                # Add small colorbars
                cbar_umap = plt.colorbar(scatter_umap, ax=ax_umap, shrink=0.8)
                cbar_umap.ax.tick_params(labelsize=7)
                cbar_tsne = plt.colorbar(scatter_tsne, ax=ax_tsne, shrink=0.8)
                cbar_tsne.ax.tick_params(labelsize=7)
            
            # Hide unused subplots
            for i in range(n_overview, rows * cols):
                row = i // cols
                col = i % cols
                axes[row, col*2].set_visible(False)
                axes[row, col*2 + 1].set_visible(False)
            
            plt.suptitle(f'UMAP and t-SNE Colored by Variable Metrics\n(Overview {overview_idx+1}/{num_overviews})', 
                        fontsize=FONT_SIZES['annotation'], fontweight='bold', y=0.98)
            plt.tight_layout()
            plt.subplots_adjust(top=0.93)
            
            overview_filename = f"metric_colored_overview_{overview_idx+1}_of_{num_overviews}.png"
            plt.savefig(plots_dir / overview_filename, dpi=300, bbox_inches='tight')
            plt.close()
    else:
        # Original logic for limited number of metrics
        n_overview = min(9, len(selected_metrics))  # 3x3 grid
        overview_metrics = selected_metrics[:n_overview]
        
        print(f"\nCreating comprehensive overview with {n_overview} metrics...")
        
        # Calculate grid dimensions
        cols = 3
        rows = (n_overview + cols - 1) // cols
        
        fig, axes = plt.subplots(rows, cols * 2, figsize=(6*cols, 4*rows))
        if rows == 1:
            axes = axes.reshape(1, -1)
        
        for i, metric in enumerate(overview_metrics):
            row = i // cols
            col = i % cols
            
            metric_values = df_clean[metric].fillna(df_clean[metric].median())
            
            # UMAP (left side)
            ax_umap = axes[row, col*2]
            scatter_umap = ax_umap.scatter(X_umap[:, 0], X_umap[:, 1], 
                                          c=metric_values, cmap='viridis', 
                                          alpha=0.7, s=15, edgecolors='black', linewidth=0.1)
            ax_umap.set_title(f'UMAP: {metric}', fontsize=FONT_SIZES['tick'], fontweight='bold')
            ax_umap.set_xlabel('UMAP 1', fontsize=FONT_SIZES['annotation'])
            ax_umap.set_ylabel('UMAP 2', fontsize=FONT_SIZES['annotation'])
            ax_umap.grid(True, alpha=0.3)
            
            # t-SNE (right side)
            ax_tsne = axes[row, col*2 + 1]
            scatter_tsne = ax_tsne.scatter(X_tsne[:, 0], X_tsne[:, 1], 
                                          c=metric_values, cmap='viridis', 
                                          alpha=0.7, s=15, edgecolors='black', linewidth=0.1)
            ax_tsne.set_title(f't-SNE: {metric}', fontsize=FONT_SIZES['tick'], fontweight='bold')
            ax_tsne.set_xlabel('t-SNE 1', fontsize=FONT_SIZES['annotation'])
            ax_tsne.set_ylabel('t-SNE 2', fontsize=FONT_SIZES['annotation'])
            ax_tsne.grid(True, alpha=0.3)
            
            # Add small colorbars
            cbar_umap = plt.colorbar(scatter_umap, ax=ax_umap, shrink=0.8)
            cbar_umap.ax.tick_params(labelsize=7)
            cbar_tsne = plt.colorbar(scatter_tsne, ax=ax_tsne, shrink=0.8)
            cbar_tsne.ax.tick_params(labelsize=7)
        
        # Hide unused subplots
        for i in range(n_overview, rows * cols):
            row = i // cols
            col = i % cols
            axes[row, col*2].set_visible(False)
            axes[row, col*2 + 1].set_visible(False)
        
        plt.suptitle('UMAP and t-SNE Colored by Top Variable Metrics', 
                    fontsize=FONT_SIZES['annotation'], fontweight='bold', y=0.98)
        plt.tight_layout()
        plt.subplots_adjust(top=0.93)
        
        plt.savefig(plots_dir / "metric_colored_overview.png", dpi=300, bbox_inches='tight')
        plt.close()
    
    # Create treatment comparison colored plots if treatment status available
    if 'treatment_status' in df_clean.columns:
        print("\nCreating treatment-specific metric visualizations...")
        
        # Split by treatment status
        pre_indices = df_clean['treatment_status'] == 'Pre-Treatment'
        post_indices = df_clean['treatment_status'] == 'Post-Treatment'
        
        if pre_indices.sum() > 0 and post_indices.sum() > 0:
            # Select top 3 most variable metrics for treatment comparison
            key_metrics = selected_metrics[:3]
            
            for metric in key_metrics:
                fig, axes = plt.subplots(2, 2, figsize=(14, 12))
                
                metric_values = df_clean[metric].fillna(df_clean[metric].median())
                pre_values = metric_values[pre_indices]
                post_values = metric_values[post_indices]
                
                # Pre-treatment UMAP
                scatter1 = axes[0, 0].scatter(X_umap[pre_indices, 0], X_umap[pre_indices, 1], 
                                             c=pre_values, cmap='Reds', alpha=0.7, s=40,
                                             edgecolors='black', linewidth=0.2)
                axes[0, 0].set_title(f'Pre-Treatment UMAP: {metric}', fontweight='bold')
                axes[0, 0].grid(True, alpha=0.3)
                plt.colorbar(scatter1, ax=axes[0, 0], shrink=0.8)
                
                # Post-treatment UMAP
                scatter2 = axes[0, 1].scatter(X_umap[post_indices, 0], X_umap[post_indices, 1], 
                                             c=post_values, cmap='Blues', alpha=0.7, s=40,
                                             edgecolors='black', linewidth=0.2)
                axes[0, 1].set_title(f'Post-Treatment UMAP: {metric}', fontweight='bold')
                axes[0, 1].grid(True, alpha=0.3)
                plt.colorbar(scatter2, ax=axes[0, 1], shrink=0.8)
                
                # Pre-treatment t-SNE
                scatter3 = axes[1, 0].scatter(X_tsne[pre_indices, 0], X_tsne[pre_indices, 1], 
                                             c=pre_values, cmap='Reds', alpha=0.7, s=40,
                                             edgecolors='black', linewidth=0.2)
                axes[1, 0].set_title(f'Pre-Treatment t-SNE: {metric}', fontweight='bold')
                axes[1, 0].grid(True, alpha=0.3)
                plt.colorbar(scatter3, ax=axes[1, 0], shrink=0.8)
                
                # Post-treatment t-SNE
                scatter4 = axes[1, 1].scatter(X_tsne[post_indices, 0], X_tsne[post_indices, 1], 
                                             c=post_values, cmap='Blues', alpha=0.7, s=40,
                                             edgecolors='black', linewidth=0.2)
                axes[1, 1].set_title(f'Post-Treatment t-SNE: {metric}', fontweight='bold')
                axes[1, 1].grid(True, alpha=0.3)
                plt.colorbar(scatter4, ax=axes[1, 1], shrink=0.8)
                
                plt.suptitle(f'Treatment Comparison: {metric}\n(Optimized Embeddings)', 
                            fontsize=FONT_SIZES['annotation'], fontweight='bold')
                plt.tight_layout()
                
                clean_metric_name = metric.replace('/', '_').replace(' ', '_').replace('(', '').replace(')', '')
                plt.savefig(plots_dir / f"treatment_comparison_{clean_metric_name}.png", 
                           dpi=300, bbox_inches='tight')
                plt.close()
    
    # Save the coordinates and metric values for further analysis
    results_df = pd.DataFrame({
        'UMAP_1': X_umap[:, 0],
        'UMAP_2': X_umap[:, 1],
        'tSNE_1': X_tsne[:, 0],
        'tSNE_2': X_tsne[:, 1],
        'patient_id': df_clean['patient_id'].values if 'patient_id' in df_clean.columns else range(len(df_clean)),
        'treatment_status': df_clean['treatment_status'].values if 'treatment_status' in df_clean.columns else 'Unknown'
    })
    
    # Add the metric values
    for metric in selected_metrics:
        results_df[f'{metric}_value'] = df_clean[metric].values
    
    results_df.to_csv(plots_dir / "umap_tsne_coordinates_with_all_metrics.csv", index=False)
    
    # Save embedding parameters and feature info
    embedding_info = {
        'umap_n_neighbors': embedding_results['umap_reducer'].n_neighbors,
        'umap_min_dist': embedding_results['umap_reducer'].min_dist,
        'tsne_perplexity': embedding_results['tsne_params']['perplexity'],
        'features_used_count': len(features_used),
        'total_rois_embedded': len(df_clean),
        'top_metrics_visualized': len(selected_metrics)
    }
    
    pd.DataFrame([embedding_info]).to_csv(plots_dir / "embedding_parameters.csv", index=False)
    
    print(f"\n[OK] Metric-colored visualizations completed!")
    if n_metrics is None:
        print(f"    - Individual plots for ALL {len(selected_metrics)} metrics (organized by type)")
        if len(selected_metrics) > 20:
            print(f"    - Plots organized in subfolders: mean_metrics, median_metrics, std_metrics, other_metrics")
        num_overviews = (len(selected_metrics) + 8) // 9  # 9 metrics per overview
        print(f"    - Overview plots: {num_overviews} comprehensive plots (9 metrics each)")
    else:
        print(f"    - Individual plots for top {len(selected_metrics)} metrics")
        print(f"    - Overview plot: metric_colored_overview.png")
    print(f"    - Treatment comparison plots for top 3 metrics")
    print(f"    - Coordinates saved: umap_tsne_coordinates_with_all_metrics.csv")
    print(f"    - Embedding parameters saved: embedding_parameters.csv")
    print(f"    - Used optimized UMAP (n_neighbors={embedding_results['umap_reducer'].n_neighbors}, min_dist={embedding_results['umap_reducer'].min_dist})")
    print(f"    - These plots reveal which metrics drive the clustering structure")

def create_individual_metric_histograms(df, feature_cols, output_dir):
    """
    Create individual histograms for each metric showing overall distribution patterns.
    Provides a comprehensive view of each metric's distribution across all data.
    
    Parameters:
    -----------
    df : pd.DataFrame
        Combined DataFrame with all ROI data
    feature_cols : list
        List of feature column names to analyze
    output_dir : Path
        Output directory for saving plots
    """
    print("\n" + "="*60)
    print("CREATING INDIVIDUAL METRIC HISTOGRAMS")
    print("="*60)
    
    plots_dir = output_dir / "individual_histograms"
    plots_dir.mkdir(parents=True, exist_ok=True)
    
    # Filter for metrics that have valid data
    valid_metrics = []
    for feature in feature_cols:
        if feature in df.columns:
            values = df[feature].dropna()
            if len(values) > 5:  # At least 5 data points
                valid_metrics.append(feature)
    
    print(f"Creating individual histograms for {len(valid_metrics)} metrics")
    
    # Organize metrics by type for better organization
    metric_types = {
        'mean': [m for m in valid_metrics if '_mean' in m],
        'median': [m for m in valid_metrics if '_median' in m], 
        'std': [m for m in valid_metrics if '_std' in m],
        'other': [m for m in valid_metrics if not any(x in m for x in ['_mean', '_median', '_std'])]
    }
    
    # Create subfolders for organization
    for metric_type in metric_types.keys():
        if metric_types[metric_type]:  # Only create if we have metrics of this type
            (plots_dir / metric_type).mkdir(exist_ok=True)
    
    # Create individual histograms
    for i, feature in enumerate(valid_metrics, 1):
        values = df[feature].dropna()
        
        # Determine metric type and subfolder
        if '_mean' in feature:
            subfolder = 'mean'
            metric_type_label = '(Mean)'
        elif '_median' in feature:
            subfolder = 'median' 
            metric_type_label = '(Median)'
        elif '_std' in feature:
            subfolder = 'std'
            metric_type_label = '(Std Dev)'
        else:
            subfolder = 'other'
            metric_type_label = ''
        
        fig, ax = plt.subplots(figsize=(10, 6))
        
        # Create histogram
        n_bins = min(50, max(20, len(values) // 10))  # Adaptive number of bins
        counts, bins, patches = ax.hist(values, bins=n_bins, alpha=0.7, 
                                       edgecolor='black', linewidth=0.5,
                                       color='skyblue', density=False)
        
        # Add statistics
        mean_val = values.mean()
        median_val = values.median()
        std_val = values.std()
        
        # Add vertical lines for mean and median
        ax.axvline(mean_val, color='red', linestyle='--', linewidth=2, 
                  label=f'Mean: {mean_val:.3f}')
        ax.axvline(median_val, color='orange', linestyle='--', linewidth=2,
                  label=f'Median: {median_val:.3f}')
        
        # Clean feature name for title
        display_name = feature.replace('_mean', '').replace('_median', '').replace('_std', '')
        display_name = display_name.replace('_', ' ').title()
        
        ax.set_title(f'{display_name} {metric_type_label}\nDistribution Across All ROIs', 
                    fontsize=FONT_SIZES['subtitle'], fontweight='bold')
        ax.set_xlabel('Value', fontsize=FONT_SIZES['label'], fontweight='bold')
        ax.set_ylabel('Frequency', fontsize=FONT_SIZES['label'], fontweight='bold')
        ax.legend(fontsize=FONT_SIZES['tick'])
        ax.grid(True, alpha=0.3)
        
        # Add statistics box
        stats_text = f'N = {len(values):,}\nMean = {mean_val:.3f}\nMedian = {median_val:.3f}\nStd = {std_val:.3f}\nMin = {values.min():.3f}\nMax = {values.max():.3f}'
        ax.text(0.98, 0.98, stats_text, transform=ax.transAxes, 
               verticalalignment='top', horizontalalignment='right',
               bbox=dict(boxstyle='round', facecolor='white', alpha=0.8),
               fontsize=FONT_SIZES['annotation'], fontfamily='monospace')
        
        plt.tight_layout()
        
        # Save in appropriate subfolder
        clean_name = feature.replace('/', '_').replace(' ', '_').replace('(', '').replace(')', '')
        save_path = plots_dir / subfolder / f"histogram_{clean_name}.png"
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        # Progress reporting
        if i % 20 == 0 or i == len(valid_metrics):
            print(f"  Completed {i}/{len(valid_metrics)} individual histograms")
    
    # Create summary of metric types
    summary_path = plots_dir / "histogram_summary.txt"
    with open(summary_path, 'w') as f:
        f.write("INDIVIDUAL METRIC HISTOGRAMS SUMMARY\n")
        f.write("=" * 40 + "\n\n")
        f.write(f"Total metrics analyzed: {len(valid_metrics)}\n\n")
        
        for metric_type, metrics in metric_types.items():
            if metrics:
                f.write(f"{metric_type.upper()} METRICS ({len(metrics)}):\n")
                f.write("-" * 30 + "\n")
                for metric in sorted(metrics):
                    f.write(f"  {metric}\n")
                f.write("\n")
    
    print(f"  [OK] Individual histogram analysis completed!")
    print(f"    - Created {len(valid_metrics)} individual histograms")
    print(f"    - Organized by metric type: {len(metric_types['mean'])} mean, {len(metric_types['median'])} median, {len(metric_types['std'])} std, {len(metric_types['other'])} other")
    print(f"    - Summary saved: histogram_summary.txt")

def create_per_patient_overlaid_histograms(df, feature_cols, output_dir):
    """
    Create publication-quality histograms with all patients overlaid in the same plot.
    Each patient gets a different color from the tab10 colormap.
    
    Parameters:
    -----------
    df : pd.DataFrame
        Combined DataFrame with all ROI data including patient_id column
    feature_cols : list
        List of feature column names to analyze
    output_dir : Path
        Output directory for saving plots
    """
    print("\n" + "="*60)
    print("CREATING PER-PATIENT OVERLAID HISTOGRAMS")
    print("="*60)
    
    plots_dir = output_dir / "per_patient_histograms"
    plots_dir.mkdir(parents=True, exist_ok=True)
    
    # Get unique patients
    unique_patients = sort_patients_by_config_order(df['patient_id'].unique())
    
    if len(unique_patients) <= 1:
        print("  Not enough patients for comparison - need at least 2 patients")
        return
    
    print(f"Creating overlaid histograms for {len(unique_patients)} patients")
    
    # Use custom patient colors from color_config
    patient_color_map = get_patient_colormap(unique_patients)
    
    # Filter for metrics that have valid data
    valid_metrics = []
    for feature in feature_cols:
        if feature in df.columns:
            values = df[feature].dropna()
            if len(values) > 5:  # At least 5 data points
                valid_metrics.append(feature)
    
    print(f"Analyzing {len(valid_metrics)} metrics with sufficient data")
    
    # Organize metrics by type for better organization
    metric_types = {
        'mean': [m for m in valid_metrics if '_mean' in m],
        'median': [m for m in valid_metrics if '_median' in m], 
        'std': [m for m in valid_metrics if '_std' in m],
        'other': [m for m in valid_metrics if not any(x in m for x in ['_mean', '_median', '_std'])]
    }
    
    # Create subfolders for organization
    for metric_type in metric_types.keys():
        if metric_types[metric_type]:
            (plots_dir / metric_type).mkdir(exist_ok=True)
    
    # Create per-patient overlaid histograms
    for i, feature in enumerate(valid_metrics, 1):
        # Determine metric type and subfolder
        if '_mean' in feature:
            subfolder = 'mean'
            metric_type_label = '(Mean)'
        elif '_median' in feature:
            subfolder = 'median' 
            metric_type_label = '(Median)'
        elif '_std' in feature:
            subfolder = 'std'
            metric_type_label = '(Std Dev)'
        else:
            subfolder = 'other'
            metric_type_label = ''
        
        fig, ax = plt.subplots(figsize=(12, 8))
        
        # Determine global range across all patients for consistency
        # STEP 1: Remove severe outliers using IQR method (across all patients combined)
        all_values = df[feature].dropna()
        if len(all_values) == 0:
            continue
        
        # Calculate IQR for outlier detection
        Q1 = all_values.quantile(0.25)
        Q3 = all_values.quantile(0.75)
        IQR = Q3 - Q1
        
        # Define outlier bounds (using 3*IQR for severe outliers only, not 1.5*IQR)
        # This removes only extreme outliers while keeping moderate variations
        lower_bound = Q1 - 3.0 * IQR
        upper_bound = Q3 + 3.0 * IQR
        
        # Filter out severe outliers from all data for range calculation
        all_values_filtered = all_values[(all_values >= lower_bound) & (all_values <= upper_bound)]
        
        # If too many values were filtered, use original data
        if len(all_values_filtered) < len(all_values) * 0.5:
            print(f"    Warning: Too many outliers detected for {feature}, using original range")
            all_values_filtered = all_values
        
        # Get data range with padding (based on filtered data)
        data_min, data_max = all_values_filtered.min(), all_values_filtered.max()
        pad = (data_max - data_min) * 0.05 if data_max > data_min else 0.5
        plot_range = (data_min - pad, data_max + pad)
        
        # Track number of outliers removed per patient for reporting
        outliers_removed = {}
        
        # Plot KDE for each patient with peak normalization
        # Each patient's KDE is normalized so the peak = 1.0 for better comparison
        from scipy.stats import gaussian_kde
        
        for patient in unique_patients:
            patient_mask = df['patient_id'] == patient
            patient_values = df.loc[patient_mask, feature].dropna()
            
            if len(patient_values) > 3:  # Need at least 3 points for KDE
                try:
                    # Create kernel density estimation
                    kde = gaussian_kde(patient_values, bw_method='scott')
                    
                    # Create smooth x-axis points for plotting
                    x_smooth = np.linspace(plot_range[0], plot_range[1], 500)
                    y_smooth = kde(x_smooth)
                    
                    # Normalize so peak = 1.0
                    if y_smooth.max() > 0:
                        y_smooth_normalized = y_smooth / y_smooth.max()
                    else:
                        y_smooth_normalized = y_smooth
                    
                    # Plot smooth density curve
                    ax.plot(x_smooth, y_smooth_normalized, 
                           label=f'Patient {patient}', 
                           color=patient_color_map[patient],
                           linewidth=2.5, alpha=0.8)
                    
                    # Optional: add subtle filled area under curve
                    ax.fill_between(x_smooth, y_smooth_normalized, alpha=0.15, 
                                   color=patient_color_map[patient])
                except Exception as e:
                    # Fallback to histogram if KDE fails
                    print(f"    Warning: KDE failed for {patient} on {feature}, using histogram")
                    n_bins = min(100, max(50, len(all_values) // 10))
                    counts, bin_edges = np.histogram(patient_values, bins=n_bins, range=plot_range)
                    if counts.max() > 0:
                        counts_normalized = counts / counts.max()
                    else:
                        counts_normalized = counts
                    bin_centers = (bin_edges[:-1] + bin_edges[1:]) / 2
                    ax.plot(bin_centers, counts_normalized,
                           label=f'Patient {patient}', 
                           color=patient_color_map[patient],
                           linewidth=2.5, alpha=0.8,
                           drawstyle='steps-mid')
            elif len(patient_values) > 0:
                # For very small samples, use histogram
                n_bins = min(20, max(5, len(patient_values)))
                counts, bin_edges = np.histogram(patient_values, bins=n_bins, range=plot_range)
                if counts.max() > 0:
                    counts_normalized = counts / counts.max()
                else:
                    counts_normalized = counts
                bin_centers = (bin_edges[:-1] + bin_edges[1:]) / 2
                ax.plot(bin_centers, counts_normalized,
                       label=f'Patient {patient}', 
                       color=patient_color_map[patient],
                       linewidth=2.5, alpha=0.8,
                       drawstyle='steps-mid')
        
        # Clean feature name for x-axis label
        display_name = feature.replace('_mean', '').replace('_median', '').replace('_std', '')
        display_name = display_name.replace('_', ' ').title()
        
        ax.set_title(f'{display_name} {metric_type_label}', 
                    fontsize=FONT_SIZES['annotation'], fontweight='bold')
        ax.set_xlabel('Value', fontsize=FONT_SIZES['subtitle'], fontweight='bold')
        ax.set_ylabel('Normalized Frequency (Peak = 1.0)', fontsize=FONT_SIZES['subtitle'], fontweight='bold')
        ax.legend(fontsize=FONT_SIZES['label'], loc='best', framealpha=0.9)
        ax.tick_params(labelsize=12)
        ax.grid(True, alpha=0.3, linestyle='--', linewidth=0.5)
        
        # Set y-axis to start at 0 and go slightly above 1.0
        ax.set_ylim(0, 1.15)
        
        plt.tight_layout()
        
        # Save in appropriate subfolder
        clean_name = feature.replace('/', '_').replace(' ', '_').replace('(', '').replace(')', '')
        save_path = plots_dir / subfolder / f"per_patient_{clean_name}.png"
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        # Progress reporting
        if i % 10 == 0 or i == len(valid_metrics):
            print(f"  Completed {i}/{len(valid_metrics)} per-patient overlaid histograms")
    
    # Create summary
    summary_path = plots_dir / "per_patient_histogram_summary.txt"
    with open(summary_path, 'w') as f:
        f.write("PER-PATIENT OVERLAID HISTOGRAMS SUMMARY\n")
        f.write("=" * 40 + "\n\n")
        f.write(f"Number of patients: {len(unique_patients)}\n")
        f.write(f"Patients: {', '.join(map(str, unique_patients))}\n\n")
        f.write(f"Total metrics analyzed: {len(valid_metrics)}\n\n")
        
        for metric_type, metrics in metric_types.items():
            if metrics:
                f.write(f"{metric_type.upper()} METRICS ({len(metrics)}):\n")
                f.write("-" * 30 + "\n")
                for metric in sorted(metrics):
                    f.write(f"  {metric}\n")
                f.write("\n")
    
    print(f"  [OK] Per-patient overlaid histogram analysis completed!")
    print(f"    - Created {len(valid_metrics)} histograms with {len(unique_patients)} patients overlaid")
    print(f"    - Organized by metric type: {len(metric_types['mean'])} mean, {len(metric_types['median'])} median, {len(metric_types['std'])} std, {len(metric_types['other'])} other")
    print(f"    - Summary saved: per_patient_histogram_summary.txt")

def create_treatment_comparison_histograms(df, feature_cols, output_dir):
    """
    Create histograms comparing feature distributions before and after treatment.
    Now includes individual patient pair comparisons with consistent scales.
    
    Parameters:
    -----------
    df : pd.DataFrame
        Combined DataFrame with all ROI data
    feature_cols : list
        List of feature columns to analyze
    output_dir : Path
        Output directory for plots
    """
    print("\n" + "="*80)
    print("CREATING TREATMENT COMPARISON HISTOGRAMS")
    print("="*80)
    
    # Create plots directory
    plots_dir = output_dir / "treatment_histograms"
    plots_dir.mkdir(parents=True, exist_ok=True)
    
    # Get pre and post treatment data
    pre_treatment_data = df[df['is_pre_treatment'] == True]
    post_treatment_data = df[df['is_post_treatment'] == True]
    
    if len(pre_treatment_data) == 0 or len(post_treatment_data) == 0:
        print("  Insufficient data for treatment comparison")
        return
    
    print(f"Pre-treatment ROIs: {len(pre_treatment_data)}")
    print(f"Post-treatment ROIs: {len(post_treatment_data)}")
    
    # Find actual treatment pairs from the data
    actual_pairs = []
    pre_patients = set(pre_treatment_data['patient_id'].unique())
    post_patients = set(post_treatment_data['patient_id'].unique())
    
    # Check TREATMENT_PAIRS dictionary and verify data exists
    for pre_id, post_id in TREATMENT_PAIRS.items():
        if pre_id in pre_patients and post_id in post_patients:
            actual_pairs.append((pre_id, post_id))
            print(f"  Found treatment pair: {pre_id} -> {post_id}")
    
    if not actual_pairs:
        print("  No treatment pairs found in data, creating overall comparison only")
    
    # Use ALL features for histograms (no limitation)
    print(f"Creating histograms for ALL {len(feature_cols)} features")
    selected_features = feature_cols  # Use all features, no selection
    
    # ========================================================================
    # 1. OVERALL COMPARISON: All pre-treatment vs all post-treatment
    # ========================================================================
    print("  Creating overall comparison histograms...")
    
    n_features = len(selected_features)
    
    # Create multiple figures if we have too many features for one plot
    max_features_per_figure = 20  # Maximum features per figure for readability
    n_figures = (n_features + max_features_per_figure - 1) // max_features_per_figure
    
    print(f"  Creating {n_figures} figure(s) for {n_features} features")
    
    for fig_idx in range(n_figures):
        start_idx = fig_idx * max_features_per_figure
        end_idx = min((fig_idx + 1) * max_features_per_figure, n_features)
        features_in_fig = selected_features[start_idx:end_idx]
        
        n_features_fig = len(features_in_fig)
        n_cols = 5  # More columns for better layout
        n_rows = (n_features_fig + n_cols - 1) // n_cols
        
        fig, axes = plt.subplots(n_rows, n_cols, figsize=(4*n_cols, 3*n_rows))
        # Flatten axes for easier indexing
        if n_rows == 1 and n_cols == 1:
            axes = [axes]  # Single axes object
        elif n_rows == 1:
            axes = axes.flatten()[:n_features_fig]  # 1D array, take only what we need
        else:
            axes = axes.flatten()[:n_features_fig]  # 2D array flattened
        
        fig.suptitle(f'Overall Treatment Comparison (Figure {fig_idx+1}/{n_figures}): '
                    f'Pre-treatment vs Post-treatment (All Patients)', 
                     fontsize=FONT_SIZES['annotation'], fontweight='bold')
        
        for i, feature in enumerate(features_in_fig):
            ax = axes[i]  # Now axes is a flat list
            
            # Get data for this feature
            pre_values = pre_treatment_data[feature].dropna()
            post_values = post_treatment_data[feature].dropna()
            
            if len(pre_values) == 0 or len(post_values) == 0:
                ax.text(0.5, 0.5, 'No data', ha='center', va='center', transform=ax.transAxes)
                ax.set_title(feature, fontsize=FONT_SIZES['annotation'])
                continue
            
            # Calculate shared range for consistent scaling
            all_values = np.concatenate([pre_values, post_values])
            value_range = (all_values.min(), all_values.max())
            
            # Create histograms with consistent bins and range
            bins = np.linspace(value_range[0], value_range[1], 25)
            
            ax.hist(pre_values, bins=bins, alpha=0.7, label='Pre-treatment', 
                   color='red', density=True, edgecolor='white', linewidth=0.5)
            ax.hist(post_values, bins=bins, alpha=0.7, label='Post-treatment', 
                   color='blue', density=True, edgecolor='white', linewidth=0.5)
            
            # Statistical test
            try:
                stat, p_value = stats.mannwhitneyu(pre_values, post_values, alternative='two-sided')
                significance = "***" if p_value < 0.001 else "**" if p_value < 0.01 else "*" if p_value < 0.05 else "ns"
            except:
                significance = "n/a"
            
            # Format feature name for display
            display_name = feature.replace('_mean', '').replace('_median', '').replace('_std', '')
            if '_mean' in feature:
                display_name += ' (mean)'
            elif '_median' in feature:
                display_name += ' (median)'
            elif '_std' in feature:
                display_name += ' (std)'
            
            ax.set_title(f'{display_name}\np={significance}', fontsize=FONT_SIZES['annotation'])
            ax.set_xlabel('Value', fontsize=FONT_SIZES['annotation'])
            ax.set_ylabel('Density', fontsize=FONT_SIZES['annotation'])
            ax.legend(fontsize=FONT_SIZES['annotation'])
            ax.grid(True, alpha=0.3)
        
        # Hide empty subplots in this figure
        if hasattr(fig, 'axes'):
            for ax in fig.axes:
                if ax not in axes:
                    ax.set_visible(False)
        
        plt.tight_layout()
        plt.savefig(plots_dir / f"overall_treatment_comparison_histograms_part_{fig_idx+1}.png", 
                   dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"    [OK] Saved overall comparison part {fig_idx+1}/{n_figures}")
    
    print(f"  [OK] Overall comparison completed with {n_figures} figure(s)")
    
    # ========================================================================
    # 2. INDIVIDUAL PATIENT PAIR COMPARISONS with consistent scales
    # ========================================================================
    if actual_pairs:
        print(f"  Creating individual patient pair comparisons for {len(actual_pairs)} pairs...")
        
        # Use ALL features for individual comparisons too
        individual_features = selected_features  # Use all features, no limitation
        print(f"  Using ALL {len(individual_features)} features for individual comparisons")
        
        for pair_idx, (pre_id, post_id) in enumerate(actual_pairs):
            print(f"    Creating comparison for {pre_id} -> {post_id}")
            
            # Get data for this specific patient pair
            pre_patient_data = df[df['patient_id'] == pre_id]
            post_patient_data = df[df['patient_id'] == post_id]
            
            # Create multiple figures for this pair if needed
            n_features_pair = len(individual_features)
            max_features_per_pair_figure = 16  # Features per figure for patient pairs
            n_pair_figures = (n_features_pair + max_features_per_pair_figure - 1) // max_features_per_pair_figure
            
            print(f"      Creating {n_pair_figures} figure(s) for {n_features_pair} features")
            
            for pair_fig_idx in range(n_pair_figures):
                start_idx = pair_fig_idx * max_features_per_pair_figure
                end_idx = min((pair_fig_idx + 1) * max_features_per_pair_figure, n_features_pair)
                features_in_pair_fig = individual_features[start_idx:end_idx]
                
                n_features_in_pair_fig = len(features_in_pair_fig)
                n_cols_pair = 4
                n_rows_pair = (n_features_in_pair_fig + n_cols_pair - 1) // n_cols_pair
                
                fig, axes = plt.subplots(n_rows_pair, n_cols_pair, figsize=(4*n_cols_pair, 3*n_rows_pair))
                # Ensure axes is always a 2D array for consistent indexing
                if n_rows_pair == 1 and n_cols_pair == 1:
                    axes = np.array([[axes]])
                elif n_rows_pair == 1:
                    axes = axes.reshape(1, -1)
                elif n_cols_pair == 1:
                    axes = axes.reshape(-1, 1)
                else:
                    axes = np.atleast_2d(axes)
                
                fig.suptitle(f'Patient Pair: {pre_id} (Pre) vs {post_id} (Post) - Part {pair_fig_idx+1}/{n_pair_figures}\n'
                            f'ROIs: {len(pre_patient_data)} pre -> {len(post_patient_data)} post', 
                            fontsize=FONT_SIZES['subtitle'], fontweight='bold')
                
                for i, feature in enumerate(features_in_pair_fig):
                    row = i // n_cols_pair
                    col = i % n_cols_pair
                    ax = axes[row, col]  # axes is always 2D due to reshape above
                    
                    # Get data for this feature from both time points
                    pre_values = pre_patient_data[feature].dropna()
                    post_values = post_patient_data[feature].dropna()
                    
                    if len(pre_values) == 0 or len(post_values) == 0:
                        ax.text(0.5, 0.5, 'No data', ha='center', va='center', transform=ax.transAxes)
                        ax.set_title(feature, fontsize=FONT_SIZES['annotation'])
                        continue
                    
                    # Calculate shared range for this patient pair (consistent scaling)
                    pair_values = np.concatenate([pre_values, post_values])
                    pair_range = (pair_values.min(), pair_values.max())
                    
                    # Add some padding to the range
                    range_padding = (pair_range[1] - pair_range[0]) * 0.05
                    pair_range = (pair_range[0] - range_padding, pair_range[1] + range_padding)
                    
                    # Create histograms with consistent bins and range for this pair
                    bins = np.linspace(pair_range[0], pair_range[1], 20)
                    
                    ax.hist(pre_values, bins=bins, alpha=0.7, label=f'{pre_id} (Pre)', 
                           color='red', density=True, edgecolor='white', linewidth=0.5)
                    ax.hist(post_values, bins=bins, alpha=0.7, label=f'{post_id} (Post)', 
                           color='blue', density=True, edgecolor='white', linewidth=0.5)
                    
                    # Statistical test for this pair
                    try:
                        if len(pre_values) > 1 and len(post_values) > 1:
                            stat, p_value = stats.mannwhitneyu(pre_values, post_values, alternative='two-sided')
                            significance = "***" if p_value < 0.001 else "**" if p_value < 0.01 else "*" if p_value < 0.05 else "ns"
                            
                            # Calculate effect size (mean difference)
                            pre_mean = pre_values.mean()
                            post_mean = post_values.mean()
                            mean_diff = post_mean - pre_mean
                            percent_change = (mean_diff / pre_mean * 100) if pre_mean != 0 else 0
                        else:
                            significance = "n/a"
                            percent_change = 0
                    except:
                        significance = "n/a"
                        percent_change = 0
                    
                    # Format feature name for display
                    display_name = feature.replace('_mean', '').replace('_median', '').replace('_std', '')
                    if '_mean' in feature:
                        display_name += ' (mean)'
                    elif '_median' in feature:
                        display_name += ' (median)'
                    elif '_std' in feature:
                        display_name += ' (std)'
                    
                    ax.set_title(f'{display_name}\np={significance}, Δ={percent_change:.1f}%', fontsize=FONT_SIZES['annotation'])
                    ax.set_xlabel('Value', fontsize=FONT_SIZES['annotation'])
                    ax.set_ylabel('Density', fontsize=FONT_SIZES['annotation'])
                    ax.legend(fontsize=FONT_SIZES['annotation'])
                    ax.grid(True, alpha=0.3)
                
                # Hide empty subplots in this pair figure
                for i in range(n_features_in_pair_fig, n_rows_pair * n_cols_pair):
                    row = i // n_cols_pair
                    col = i % n_cols_pair
                    ax = axes[row, col]  # axes is always 2D due to reshape above
                    ax.set_visible(False)
                
                plt.tight_layout()
                plt.savefig(plots_dir / f"patient_pair_{pre_id}_vs_{post_id}_part_{pair_fig_idx+1}_histograms.png", 
                           dpi=300, bbox_inches='tight')
                plt.close()
            
            print(f"      [OK] Saved {n_pair_figures} figure(s) for pair {pre_id} -> {post_id}")
        
        print(f"    [OK] Completed all individual patient pair comparisons")
        print(f"    [OK] Generated histograms for all {len(selected_features)} features")
    
    # Create summary statistics table for all comparisons
    create_treatment_statistics_table(df, selected_features, plots_dir, actual_pairs)
    
    print(f"  [OK] Treatment comparison histograms completed!")
    print(f"    - Overall comparison saved")
    if actual_pairs:
        print(f"    - {len(actual_pairs)} individual patient pair comparisons saved")
    print(f"    - Statistics summary saved")

def create_treatment_comparison_bar_plots(df, feature_cols, output_dir, n_metrics=None):
    """
    Create grouped bar plots comparing treatment effects for ALL metrics.
    Shows before/after values for each patient with grouped bars for easy comparison.
    Creates multiple plots to handle all metrics effectively.
    
    Parameters:
    -----------
    df : pd.DataFrame
        Combined DataFrame with all ROI data
    feature_cols : list
        List of feature column names to analyze
    output_dir : Path
        Output directory for saving plots
    n_metrics : int, optional
        If specified, limits to top n metrics. If None, uses ALL metrics (default: None)
    """
    print("\n" + "="*60)
    print("CREATING TREATMENT COMPARISON BAR PLOTS")
    print("="*60)
    
    plots_dir = output_dir / "bar_plots"
    plots_dir.mkdir(exist_ok=True)
    
    # Find treatment pairs in the data
    actual_pairs = [(pre, post) for pre, post in TREATMENT_PAIRS.items() 
                   if pre in df['patient_id'].values and post in df['patient_id'].values]
    
    if not actual_pairs:
        print("No treatment pairs found for bar plot analysis")
        return
    
    print(f"Analyzing {len(actual_pairs)} treatment pairs: {actual_pairs}")
    
    # Calculate effect sizes for ALL metrics
    metric_effect_sizes = {}
    
    for feature in feature_cols:
        if feature not in df.columns:
            continue
            
        effect_sizes = []
        
        for pre_id, post_id in actual_pairs:
            pre_values = df[df['patient_id'] == pre_id][feature].dropna()
            post_values = df[df['patient_id'] == post_id][feature].dropna()
            
            if len(pre_values) > 0 and len(post_values) > 0:
                pre_mean = pre_values.mean()
                post_mean = post_values.mean()
                
                # Calculate percent change as effect size
                if pre_mean != 0:
                    percent_change = abs((post_mean - pre_mean) / pre_mean * 100)
                    effect_sizes.append(percent_change)
        
        if effect_sizes:
            metric_effect_sizes[feature] = np.mean(effect_sizes)
    
    # Use ALL metrics or select top n if specified
    if n_metrics is None:
        print(f"Using ALL {len(metric_effect_sizes)} metrics with valid data")
        selected_features = list(metric_effect_sizes.keys())
        # Sort by effect size for better visualization
        all_metrics = sorted(metric_effect_sizes.items(), key=lambda x: x[1], reverse=True)
        selected_features = [metric for metric, _ in all_metrics]
    else:
        # Select top metrics by average effect size
        top_metrics = sorted(metric_effect_sizes.items(), key=lambda x: x[1], reverse=True)[:n_metrics]
        selected_features = [metric for metric, _ in top_metrics]
        
        print(f"Selected top {len(selected_features)} metrics by effect size:")
        for i, (metric, effect) in enumerate(top_metrics, 1):
            print(f"  {i}. {metric}: {effect:.1f}% average change")
    
    # Prepare data for plotting
    plot_data = []
    
    for feature in selected_features:
        for pre_id, post_id in actual_pairs:
            pre_values = df[df['patient_id'] == pre_id][feature].dropna()
            post_values = df[df['patient_id'] == post_id][feature].dropna()
            
            if len(pre_values) > 0 and len(post_values) > 0:
                plot_data.append({
                    'Feature': feature,
                    'Patient_Pair': f"Patient {pre_id[0]}",  # Extract patient number
                    'Pre_Treatment': pre_values.mean(),
                    'Post_Treatment': post_values.mean(),
                    'Pre_ID': pre_id,
                    'Post_ID': post_id
                })
    
    if not plot_data:
        print("No valid data for bar plots")
        return
    
    plot_df = pd.DataFrame(plot_data)
    
    # Create multiple plots to handle all metrics effectively
    metrics_per_plot = 6  # Maximum metrics per plot for readability
    num_plots = (len(selected_features) + metrics_per_plot - 1) // metrics_per_plot
    
    print(f"Creating {num_plots} bar plots for {len(selected_features)} metrics ({metrics_per_plot} metrics per plot)")
    
    # Color scheme for patients
    patient_pairs = plot_df['Patient_Pair'].unique()
    colors = plt.cm.Set3(np.linspace(0, 1, len(patient_pairs)))
    patient_colors = dict(zip(patient_pairs, colors))
    
    for plot_idx in range(num_plots):
        start_idx = plot_idx * metrics_per_plot
        end_idx = min((plot_idx + 1) * metrics_per_plot, len(selected_features))
        plot_features = selected_features[start_idx:end_idx]
        
        fig, axes = plt.subplots(1, len(plot_features), figsize=(4*len(plot_features), 8))
        if len(plot_features) == 1:
            axes = [axes]
            
        for idx, feature in enumerate(plot_features):
            ax = axes[idx]
            feature_data = plot_df[plot_df['Feature'] == feature]
            
            # Prepare data for grouped bars
            x_pos = np.arange(len(patient_pairs))
            width = 0.35
            
            pre_values = []
            post_values = []
            labels = []
            
            for pair in patient_pairs:
                pair_data = feature_data[feature_data['Patient_Pair'] == pair]
                if len(pair_data) > 0:
                    pre_values.append(pair_data['Pre_Treatment'].iloc[0])
                    post_values.append(pair_data['Post_Treatment'].iloc[0])
                    labels.append(pair)
            
            # Create grouped bars
            bars1 = ax.bar(x_pos - width/2, pre_values, width, 
                          label='Pre-Treatment', alpha=0.8, color='lightcoral', edgecolor='black', linewidth=1)
            bars2 = ax.bar(x_pos + width/2, post_values, width, 
                          label='Post-Treatment', alpha=0.8, color='lightblue', edgecolor='black', linewidth=1)
            
            # Add value labels on bars
            for bar in bars1:
                height = bar.get_height()
                if not np.isnan(height):
                    ax.annotate(f'{height:.2f}',
                               xy=(bar.get_x() + bar.get_width() / 2, height),
                               xytext=(0, 3),  # 3 points vertical offset
                               textcoords="offset points",
                               ha='center', va='bottom', fontsize=FONT_SIZES['annotation'])
            
            for bar in bars2:
                height = bar.get_height()
                if not np.isnan(height):
                    ax.annotate(f'{height:.2f}',
                               xy=(bar.get_x() + bar.get_width() / 2, height),
                               xytext=(0, 3),  # 3 points vertical offset
                               textcoords="offset points",
                               ha='center', va='bottom', fontsize=FONT_SIZES['annotation'])
            
            # Calculate percent changes and add significance indicators
            for i, pair in enumerate(labels):
                if i < len(pre_values) and i < len(post_values):
                    pre_val = pre_values[i]
                    post_val = post_values[i]
                    
                    if pre_val != 0:
                        pct_change = ((post_val - pre_val) / pre_val) * 100
                        
                        # Add percent change annotation between bars
                        max_height = max(pre_val, post_val)
                        ax.annotate(f'{pct_change:+.1f}%',
                                   xy=(x_pos[i], max_height * 1.1),
                                   ha='center', va='bottom', 
                                   fontweight='bold', fontsize=FONT_SIZES['annotation'],
                                   color='red' if abs(pct_change) > 20 else 'black')
            
            # Customize subplot
            ax.set_xlabel('Patient Pairs', fontweight='bold')
            ax.set_ylabel('Mean Value', fontweight='bold')
            ax.set_title(f'{feature}', fontweight='bold', fontsize=FONT_SIZES['label'])
            ax.set_xticks(x_pos)
            ax.set_xticklabels(labels, rotation=45, ha='right')
            ax.grid(True, alpha=0.3, axis='y')
            
            # Add legend only to first subplot
            if idx == 0:
                ax.legend(loc='upper left', framealpha=0.9)
        
        plt.tight_layout()
        plot_filename = f"treatment_comparison_bar_plot_part_{plot_idx+1}_of_{num_plots}.png"
        plt.savefig(plots_dir / plot_filename, dpi=300, bbox_inches='tight')
        plt.close()
        print(f"  [OK] Saved plot {plot_idx+1}/{num_plots}: {plot_filename}")
    
    print(f"  [OK] Bar plot analysis completed!")
    print(f"    - Created {num_plots} plots with all {len(selected_features)} metrics")
    print(f"    - Each plot contains up to {metrics_per_plot} metrics for readability")
    
    # Save a summary of the metrics and their effect sizes
    summary_path = plots_dir / "bar_plot_metrics_summary.txt"
    with open(summary_path, 'w') as f:
        f.write(f"TREATMENT COMPARISON BAR PLOTS SUMMARY\n")
        f.write(f"======================================\n\n")
        f.write(f"Total metrics analyzed: {len(selected_features)}\n")
        f.write(f"Number of plots created: {num_plots}\n")
        f.write(f"Metrics per plot: {metrics_per_plot}\n")
        f.write(f"Patient pairs: {len(actual_pairs)}\n\n")
        f.write(f"METRICS BY EFFECT SIZE:\n")
        f.write(f"-" * 50 + "\n")
        
        if n_metrics is None:
            all_metrics_sorted = sorted(metric_effect_sizes.items(), key=lambda x: x[1], reverse=True)
            for i, (metric, effect) in enumerate(all_metrics_sorted, 1):
                f.write(f"{i:3d}. {metric:40} | {effect:6.1f}% avg change\n")
        else:
            for i, (metric, effect) in enumerate(top_metrics, 1):
                f.write(f"{i:3d}. {metric:40} | {effect:6.1f}% avg change\n")
    
    print(f"    - Metrics summary saved to: bar_plot_metrics_summary.txt")
    
    # Save the data used for plotting
    plot_df.to_csv(plots_dir / "bar_plot_data.csv", index=False)
    print(f"    - Plot data saved: bar_plot_data.csv")

def analyze_within_group_homogeneity(df, feature_cols, output_dir):
    """
    Analyze whether pre-treatment patients are similar to each other and 
    post-treatment patients are similar to each other (within-group homogeneity).
    
    This helps determine if treatment groups are internally consistent or if 
    there's significant variability within each group.
    
    Parameters:
    -----------
    df : pd.DataFrame
        Combined DataFrame with all ROI data
    feature_cols : list
        List of feature column names to analyze
    output_dir : Path
        Output directory for saving results
    """
    print("\n" + "="*80)
    print("WITHIN-GROUP HOMOGENEITY ANALYSIS")
    print("="*80)
    print("Analyzing whether patients within each treatment group are similar")
    
    # Create results directory
    results_dir = output_dir / "within_group_homogeneity"
    results_dir.mkdir(exist_ok=True)
    
    # Identify treatment groups
    pre_treatment_data = df[df['is_pre_treatment'] == True]
    post_treatment_data = df[df['is_post_treatment'] == True]
    
    if len(pre_treatment_data) == 0 or len(post_treatment_data) == 0:
        print("Insufficient data for within-group homogeneity analysis")
        return None
    
    pre_patients = list(pre_treatment_data['patient_id'].unique())
    post_patients = list(post_treatment_data['patient_id'].unique())
    
    print(f"\nGroup Overview:")
    print(f"  Pre-treatment group:  {len(pre_patients)} patients, {len(pre_treatment_data):,} ROIs")
    print(f"    Patients: {', '.join(pre_patients)}")
    print(f"  Post-treatment group: {len(post_patients)} patients, {len(post_treatment_data):,} ROIs")  
    print(f"    Patients: {', '.join(post_patients)}")
    
    # Filter valid metrics
    valid_metrics = []
    for feature in feature_cols:
        if feature in df.columns:
            pre_vals = pre_treatment_data[feature].dropna()
            post_vals = post_treatment_data[feature].dropna()
            if len(pre_vals) > 10 and len(post_vals) > 10:  # Need sufficient data
                valid_metrics.append(feature)
    
    print(f"\nAnalyzing {len(valid_metrics)} valid metrics...")
    
    # === ANALYSIS 1: Patient-to-Patient Similarity Within Each Group ===
    print("\n1. PATIENT-TO-PATIENT SIMILARITY ANALYSIS")
    print("-" * 50)
    
    homogeneity_results = []
    
    def calculate_patient_similarities(patients_list, group_data, group_name):
        """Calculate pairwise similarities between patients in a group"""
        print(f"\n  {group_name} Group Analysis:")
        
        patient_means = {}
        # Calculate mean values for each patient
        for patient in patients_list:
            patient_data = group_data[group_data['patient_id'] == patient]
            patient_means[patient] = {}
            
            for metric in valid_metrics:
                values = patient_data[metric].dropna()
                if len(values) > 0:
                    patient_means[patient][metric] = values.mean()
        
        # Calculate pairwise differences between patients
        pairwise_results = []
        for i, patient1 in enumerate(patients_list):
            for j, patient2 in enumerate(patients_list):
                if i < j:  # Avoid duplicates
                    differences = []
                    common_metrics = []
                    
                    for metric in valid_metrics:
                        if metric in patient_means[patient1] and metric in patient_means[patient2]:
                            mean1 = patient_means[patient1][metric]
                            mean2 = patient_means[patient2][metric]
                            
                            # Calculate relative difference (percentage)
                            if mean1 != 0:
                                rel_diff = abs((mean2 - mean1) / mean1) * 100
                                differences.append(rel_diff)
                                common_metrics.append(metric)
                    
                    if differences:
                        avg_difference = np.mean(differences)
                        max_difference = np.max(differences)
                        min_difference = np.min(differences)
                        
                        pairwise_results.append({
                            'patient1': patient1,
                            'patient2': patient2,
                            'avg_rel_difference_pct': avg_difference,
                            'max_rel_difference_pct': max_difference,
                            'min_rel_difference_pct': min_difference,
                            'n_metrics_compared': len(common_metrics)
                        })
                        
                        print(f"    {patient1} vs {patient2}: {avg_difference:.1f}% avg difference (range: {min_difference:.1f}%-{max_difference:.1f}%)")
        
        if pairwise_results:
            overall_avg = np.mean([r['avg_rel_difference_pct'] for r in pairwise_results])
            overall_max = np.max([r['max_rel_difference_pct'] for r in pairwise_results])
            print(f"    -> Group homogeneity: {overall_avg:.1f}% average difference between patients")
            print(f"    -> Largest difference: {overall_max:.1f}%")
            
            return pairwise_results, overall_avg, overall_max
        else:
            return [], None, None
    
    # Analyze pre-treatment group
    pre_pairwise, pre_avg_diff, pre_max_diff = calculate_patient_similarities(
        pre_patients, pre_treatment_data, "Pre-treatment")
    
    # Analyze post-treatment group  
    post_pairwise, post_avg_diff, post_max_diff = calculate_patient_similarities(
        post_patients, post_treatment_data, "Post-treatment")
    
    # === ANALYSIS 2: Statistical Tests for Within-Group Variance ===
    print("\n\n2. WITHIN-GROUP VARIANCE ANALYSIS")
    print("-" * 50)
    
    variance_results = []
    
    for metric in valid_metrics[:20]:  # Analyze top 20 metrics for detailed output
        # Get patient-level means for each group
        pre_patient_means = []
        for patient in pre_patients:
            patient_data = pre_treatment_data[pre_treatment_data['patient_id'] == patient]
            values = patient_data[metric].dropna()
            if len(values) > 0:
                pre_patient_means.append(values.mean())
        
        post_patient_means = []
        for patient in post_patients:
            patient_data = post_treatment_data[post_treatment_data['patient_id'] == patient]
            values = patient_data[metric].dropna()
            if len(values) > 0:
                post_patient_means.append(values.mean())
        
        if len(pre_patient_means) > 1 and len(post_patient_means) > 1:
            # Calculate coefficient of variation (CV = std/mean) for each group
            pre_cv = (np.std(pre_patient_means) / np.mean(pre_patient_means)) * 100 if np.mean(pre_patient_means) != 0 else 0
            post_cv = (np.std(post_patient_means) / np.mean(post_patient_means)) * 100 if np.mean(post_patient_means) != 0 else 0
            
            # Levene's test for equality of variances
            try:
                levene_stat, levene_p = stats.levene(pre_patient_means, post_patient_means)
            except:
                levene_stat, levene_p = np.nan, np.nan
            
            # F-test for variance ratio
            f_stat = np.var(pre_patient_means) / np.var(post_patient_means) if np.var(post_patient_means) > 0 else np.nan
            
            variance_results.append({
                'metric': metric,
                'pre_cv': pre_cv,
                'post_cv': post_cv,
                'cv_ratio': pre_cv / post_cv if post_cv > 0 else np.nan,
                'levene_stat': levene_stat,
                'levene_p': levene_p,
                'f_stat': f_stat,
                'pre_n_patients': len(pre_patient_means),
                'post_n_patients': len(post_patient_means)
            })
    
    # Display variance results
    print(f"\nCoefficient of Variation (CV) for patient means (lower = more homogeneous):")
    print("Metric".ljust(40), "Pre-CV%", "Post-CV%", "Ratio", "Levene p")
    print("-" * 80)
    
    for result in sorted(variance_results, key=lambda x: x['pre_cv'] + x['post_cv'])[:15]:
        cv_ratio_str = f"{result['cv_ratio']:.2f}" if not np.isnan(result['cv_ratio']) else "N/A"
        levene_p_str = f"{result['levene_p']:.3f}" if not np.isnan(result['levene_p']) else "N/A"
        
        print(f"{result['metric'][:39]:40} {result['pre_cv']:6.1f}  {result['post_cv']:7.1f}  {cv_ratio_str:6}  {levene_p_str:8}")
    
    # === ANALYSIS 3: Cluster Analysis Within Groups ===
    print("\n\n3. CLUSTER ANALYSIS WITHIN GROUPS")
    print("-" * 50)
    
    from sklearn.cluster import KMeans
    from sklearn.preprocessing import StandardScaler
    from sklearn.metrics import silhouette_score
    
    def analyze_clustering_within_group(group_data, group_name, patients_list):
        """Analyze clustering tendency within a treatment group"""
        print(f"\n  {group_name} Group Clustering:")
        
        # Create patient-level feature matrix
        patient_features = []
        valid_patients = []
        
        for patient in patients_list:
            patient_data = group_data[group_data['patient_id'] == patient]
            patient_feature_vector = []
            
            for metric in valid_metrics[:50]:  # Use top 50 metrics for clustering
                values = patient_data[metric].dropna()
                if len(values) > 0:
                    patient_feature_vector.append(values.mean())
                else:
                    patient_feature_vector.append(np.nan)
            
            # Only include patients with sufficient data
            if np.isfinite(patient_feature_vector).sum() >= len(valid_metrics[:50]) * 0.7:
                # Fill any remaining NaN with median
                feature_vector = np.array(patient_feature_vector)
                median_val = np.nanmedian(feature_vector)
                feature_vector = np.where(np.isfinite(feature_vector), feature_vector, median_val)
                
                patient_features.append(feature_vector)
                valid_patients.append(patient)
        
        if len(patient_features) >= 2:
            # Standardize features
            scaler = StandardScaler()
            features_scaled = scaler.fit_transform(patient_features)
            
            # Try different numbers of clusters
            max_k = min(len(valid_patients) - 1, 4)
            silhouette_scores = []
            
            # Need at least 2 clusters for silhouette analysis
            if max_k >= 2:
                for k in range(2, max_k + 1):
                    kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
                    cluster_labels = kmeans.fit_predict(features_scaled)
                    sil_score = silhouette_score(features_scaled, cluster_labels)
                    silhouette_scores.append((k, sil_score))
                    
                    print(f"    {k} clusters: silhouette score = {sil_score:.3f}")
            
            # Best clustering (only if we have silhouette scores)
            if silhouette_scores:
                best_k, best_score = max(silhouette_scores, key=lambda x: x[1])
                
                if best_score > 0.5:
                    print(f"    -> Strong clustering detected with {best_k} clusters (score: {best_score:.3f})")
                    print(f"    -> Group appears heterogeneous")
                elif best_score > 0.3:
                    print(f"    -> Moderate clustering with {best_k} clusters (score: {best_score:.3f})")
                    print(f"    -> Group moderately heterogeneous")
                else:
                    print(f"    -> Weak clustering (best score: {best_score:.3f})")
                    print(f"    -> Group appears relatively homogeneous")
                    
                return best_k, best_score, valid_patients
            else:
                print(f"    -> Cannot perform clustering analysis (need at least 3 patients for meaningful clustering)")
                print(f"    -> Insufficient data for heterogeneity assessment")
                return None, None, valid_patients
        else:
            print(f"    -> Insufficient patients for clustering analysis")
            return None, None, valid_patients
    
    # Analyze clustering for both groups
    pre_clusters = analyze_clustering_within_group(pre_treatment_data, "Pre-treatment", pre_patients)
    post_clusters = analyze_clustering_within_group(post_treatment_data, "Post-treatment", post_patients)
    
    # === SUMMARY ===
    print("\n\n" + "="*60)
    print("WITHIN-GROUP HOMOGENEITY SUMMARY")
    print("="*60)
    
    summary = {
        'pre_avg_patient_difference': pre_avg_diff,
        'post_avg_patient_difference': post_avg_diff,
        'pre_patients': len(pre_patients),
        'post_patients': len(post_patients),
        'pre_clustering': pre_clusters,
        'post_clustering': post_clusters,
        'metrics_analyzed': len(valid_metrics)
    }
    
    print(f"\n1. PATIENT-TO-PATIENT SIMILARITY:")
    if pre_avg_diff is not None:
        print(f"   Pre-treatment:  {pre_avg_diff:.1f}% average difference between patients")
        homogeneity_pre = "High" if pre_avg_diff < 15 else "Moderate" if pre_avg_diff < 30 else "Low"
        print(f"                   -> {homogeneity_pre} homogeneity")
    
    if post_avg_diff is not None:
        print(f"   Post-treatment: {post_avg_diff:.1f}% average difference between patients") 
        homogeneity_post = "High" if post_avg_diff < 15 else "Moderate" if post_avg_diff < 30 else "Low"
        print(f"                   -> {homogeneity_post} homogeneity")
    
    if pre_avg_diff is not None and post_avg_diff is not None:
        if pre_avg_diff < post_avg_diff:
            print(f"   -> Pre-treatment group is MORE homogeneous")
        elif post_avg_diff < pre_avg_diff:
            print(f"   -> Post-treatment group is MORE homogeneous")
        else:
            print(f"   -> Groups have similar homogeneity")
    
    print(f"\n2. CLUSTERING ANALYSIS:")
    if pre_clusters[1] is not None:
        cluster_strength_pre = "Strong" if pre_clusters[1] > 0.5 else "Moderate" if pre_clusters[1] > 0.3 else "Weak"
        print(f"   Pre-treatment:  {cluster_strength_pre} internal clustering (silhouette: {pre_clusters[1]:.3f})")
    else:
        print(f"   Pre-treatment:  Insufficient data for clustering analysis")
    
    if post_clusters[1] is not None:
        cluster_strength_post = "Strong" if post_clusters[1] > 0.5 else "Moderate" if post_clusters[1] > 0.3 else "Weak"
        print(f"   Post-treatment: {cluster_strength_post} internal clustering (silhouette: {post_clusters[1]:.3f})")
    else:
        print(f"   Post-treatment: Insufficient data for clustering analysis")
    
    # Save detailed results
    results_data = {
        'summary': summary,
        'pairwise_pre': pre_pairwise,
        'pairwise_post': post_pairwise,
        'variance_analysis': variance_results
    }
    
    # Save to files
    pd.DataFrame(variance_results).to_csv(results_dir / "within_group_variance_analysis.csv", index=False)
    
    if pre_pairwise:
        pd.DataFrame(pre_pairwise).to_csv(results_dir / "pre_treatment_pairwise_similarity.csv", index=False)
    if post_pairwise:
        pd.DataFrame(post_pairwise).to_csv(results_dir / "post_treatment_pairwise_similarity.csv", index=False)
    
    with open(results_dir / "homogeneity_summary.txt", 'w') as f:
        f.write("WITHIN-GROUP HOMOGENEITY ANALYSIS SUMMARY\n")
        f.write("=" * 50 + "\n\n")
        f.write(f"Analysis Date: {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")
        
        f.write("SAMPLE SIZES:\n")
        f.write(f"  Pre-treatment:  {len(pre_patients)} patients, {len(pre_treatment_data):,} ROIs\n")
        f.write(f"  Post-treatment: {len(post_patients)} patients, {len(post_treatment_data):,} ROIs\n\n")
        
        f.write("HOMOGENEITY RESULTS:\n")
        if pre_avg_diff is not None:
            f.write(f"  Pre-treatment avg difference:  {pre_avg_diff:.1f}%\n")
        if post_avg_diff is not None:
            f.write(f"  Post-treatment avg difference: {post_avg_diff:.1f}%\n")
        
        f.write(f"\nMETRICS ANALYZED: {len(valid_metrics)}\n")
    
    print(f"\n[OK] Within-group homogeneity analysis completed!")
    print(f"  - Variance analysis: within_group_variance_analysis.csv")
    print(f"  - Pairwise similarities: pre/post_treatment_pairwise_similarity.csv")
    print(f"  - Summary: homogeneity_summary.txt")
    
    return results_data

def analyze_group_level_treatment_effects(df, feature_cols, output_dir):
    """
    Analyze treatment effects by comparing ALL pre-treatment patients as one group 
    vs ALL post-treatment patients as one group. This provides population-level 
    statistical insights rather than individual patient pair comparisons.
    
    Parameters:
    -----------
    df : pd.DataFrame
        Combined DataFrame with all ROI data
    feature_cols : list
        List of feature column names to analyze
    output_dir : Path
        Output directory for saving results
    """
    print("\n" + "="*80)
    print("GROUP-LEVEL TREATMENT EFFECTS ANALYSIS")
    print("="*80)
    print("Comparing ALL pre-treatment vs ALL post-treatment patients as groups")
    
    # Create results directory
    results_dir = output_dir / "group_treatment_analysis"
    results_dir.mkdir(exist_ok=True)
    
    # Identify pre and post treatment groups
    pre_treatment_data = df[df['is_pre_treatment'] == True]
    post_treatment_data = df[df['is_post_treatment'] == True]
    
    if len(pre_treatment_data) == 0 or len(post_treatment_data) == 0:
        print("Insufficient data for group-level treatment comparison")
        return None
    
    print(f"\nData Overview:")
    print(f"  Pre-treatment group:  {len(pre_treatment_data):,} ROIs from {pre_treatment_data['patient_id'].nunique()} patients")
    print(f"  Post-treatment group: {len(post_treatment_data):,} ROIs from {post_treatment_data['patient_id'].nunique()} patients")
    
    pre_patients = list(pre_treatment_data['patient_id'].unique())
    post_patients = list(post_treatment_data['patient_id'].unique())
    print(f"  Pre-treatment patients: {', '.join(pre_patients)}")
    print(f"  Post-treatment patients: {', '.join(post_patients)}")
    
    # Analyze ALL metrics
    group_results = []
    significant_metrics = []
    
    print(f"\nAnalyzing {len(feature_cols)} metrics for group-level differences...")
    
    for i, feature in enumerate(feature_cols, 1):
        if feature not in df.columns:
            continue
            
        # Get values for each group
        pre_values = pre_treatment_data[feature].dropna()
        post_values = post_treatment_data[feature].dropna()
        
        if len(pre_values) < 5 or len(post_values) < 5:
            continue  # Need minimum data for meaningful comparison
        
        # Calculate descriptive statistics
        pre_mean = pre_values.mean()
        pre_median = pre_values.median()
        pre_std = pre_values.std()
        
        post_mean = post_values.mean()
        post_median = post_values.median() 
        post_std = post_values.std()
        
        # Statistical tests
        try:
            # Mann-Whitney U test (non-parametric)
            mw_stat, mw_p = stats.mannwhitneyu(pre_values, post_values, alternative='two-sided')
            
            # Welch's t-test (assumes unequal variances)
            t_stat, t_p = stats.ttest_ind(pre_values, post_values, equal_var=False)
            
            # Kolmogorov-Smirnov test (distribution difference)
            ks_stat, ks_p = stats.ks_2samp(pre_values, post_values)
            
        except Exception as e:
            print(f"  Warning: Statistical test failed for {feature}: {e}")
            continue
        
        # Effect size (Cohen's d)
        pooled_std = np.sqrt(((len(pre_values)-1)*pre_std**2 + (len(post_values)-1)*post_std**2) / 
                            (len(pre_values) + len(post_values) - 2))
        cohens_d = (post_mean - pre_mean) / pooled_std if pooled_std > 0 else 0
        
        # Percent change
        percent_change = ((post_mean - pre_mean) / pre_mean * 100) if pre_mean != 0 else 0
        
        # Store results
        result = {
            'metric': feature,
            'pre_n': len(pre_values),
            'post_n': len(post_values),
            'pre_mean': pre_mean,
            'pre_median': pre_median,
            'pre_std': pre_std,
            'post_mean': post_mean,
            'post_median': post_median,
            'post_std': post_std,
            'mean_difference': post_mean - pre_mean,
            'median_difference': post_median - pre_median,
            'percent_change': percent_change,
            'cohens_d': cohens_d,
            'mannwhitney_stat': mw_stat,
            'mannwhitney_p': mw_p,
            'ttest_stat': t_stat,
            'ttest_p': t_p,
            'ks_stat': ks_stat,
            'ks_p': ks_p,
            'min_p': min(mw_p, t_p, ks_p)
        }
        
        group_results.append(result)
        
        # Check significance
        if mw_p < 0.05:  # Using Mann-Whitney as primary test
            significant_metrics.append((feature, mw_p, cohens_d, percent_change))
        
        # Progress report
        if i % 50 == 0:
            print(f"  Processed {i}/{len(feature_cols)} metrics...")
    
    print(f"  [OK] Completed analysis of {len(group_results)} valid metrics")
    
    # Convert to DataFrame and sort by significance
    results_df = pd.DataFrame(group_results)
    results_df = results_df.sort_values('min_p')
    
    # Apply multiple testing correction (Benjamini-Hochberg)
    try:
        from statsmodels.stats.multitest import multipletests
        rejected, p_corrected, _, _ = multipletests(results_df['mannwhitney_p'], alpha=0.05, method='fdr_bh')
        results_df['mw_p_corrected'] = p_corrected
        results_df['mw_significant_corrected'] = rejected
        correction_applied = True
    except ImportError:
        print("  Warning: statsmodels not available, skipping multiple testing correction")
        results_df['mw_p_corrected'] = results_df['mannwhitney_p']
        results_df['mw_significant_corrected'] = results_df['mannwhitney_p'] < 0.05
        correction_applied = False
    
    # Save detailed results
    results_df.to_csv(results_dir / "group_treatment_analysis_detailed.csv", index=False)
    
    # Create summary of most significant findings
    print(f"\n" + "="*60)
    print("SIGNIFICANT GROUP-LEVEL TREATMENT EFFECTS")
    print("="*60)
    
    significant_corrected = results_df[results_df['mw_significant_corrected'] == True]
    
    if len(significant_corrected) > 0:
        print(f"Found {len(significant_corrected)} metrics with significant differences (FDR-corrected p < 0.05):")
        print("\nTop 20 most significant metrics:")
        print("-" * 80)
        
        top_20 = significant_corrected.head(20)
        for _, row in top_20.iterrows():
            significance_stars = "***" if row['mw_p_corrected'] < 0.001 else "**" if row['mw_p_corrected'] < 0.01 else "*"
            direction = "up" if row['percent_change'] > 0 else "down"
            
            print(f"{row['metric']:40} | p={row['mw_p_corrected']:.2e} {significance_stars} | "
                f"delta={row['percent_change']:+6.1f}% {direction} | d={row['cohens_d']:+5.2f}")
    else:
        print("No metrics showed significant differences after multiple testing correction.")
        print("\nTop 10 metrics by raw p-value (uncorrected):")
        top_10_raw = results_df.head(10)
        for _, row in top_10_raw.iterrows():
            direction = "up" if row['percent_change'] > 0 else "down"
            print(f"{row['metric']:40} | p={row['mannwhitney_p']:.3f} | "
                f"delta={row['percent_change']:+6.1f}% {direction} | d={row['cohens_d']:+5.2f}")
    
    # Create summary statistics
    summary_stats = {
        'total_metrics_analyzed': len(group_results),
        'significant_raw_p05': len(results_df[results_df['mannwhitney_p'] < 0.05]),
        'significant_corrected_p05': len(significant_corrected),
        'large_effect_sizes': len(results_df[abs(results_df['cohens_d']) > 0.8]),
        'medium_effect_sizes': len(results_df[abs(results_df['cohens_d']) > 0.5]),
        'pre_treatment_rois': len(pre_treatment_data),
        'post_treatment_rois': len(post_treatment_data),
        'pre_treatment_patients': len(pre_patients),
        'post_treatment_patients': len(post_patients)
    }
    
    # Save summary
    with open(results_dir / "group_analysis_summary.txt", 'w', encoding='utf-8') as f:
        f.write("GROUP-LEVEL TREATMENT EFFECTS SUMMARY\n")
        f.write("=" * 50 + "\n\n")
        f.write(f"Analysis Date: {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")
        
        f.write("SAMPLE SIZES:\n")
        f.write(f"  Pre-treatment:  {summary_stats['pre_treatment_rois']:,} ROIs from {summary_stats['pre_treatment_patients']} patients\n")
        f.write(f"  Post-treatment: {summary_stats['post_treatment_rois']:,} ROIs from {summary_stats['post_treatment_patients']} patients\n\n")
        
        f.write("STATISTICAL RESULTS:\n")
        f.write(f"  Total metrics analyzed: {summary_stats['total_metrics_analyzed']}\n")
        f.write(f"  Significant (raw p<0.05): {summary_stats['significant_raw_p05']}\n") 
        f.write(f"  Significant (FDR-corrected p<0.05): {summary_stats['significant_corrected_p05']}\n")
        f.write(f"  Large effect sizes (|d|>0.8): {summary_stats['large_effect_sizes']}\n")
        f.write(f"  Medium effect sizes (|d|>0.5): {summary_stats['medium_effect_sizes']}\n\n")
        
        if len(significant_corrected) > 0:
            f.write("TOP SIGNIFICANT METRICS (FDR-CORRECTED):\n")
            f.write("-" * 50 + "\n")
            for _, row in significant_corrected.head(10).iterrows():
                f.write(f"{row['metric']:40} p={row['mw_p_corrected']:.2e} delta={row['percent_change']:+6.1f}%\n")
    
    print(f"\n[OK] Group-level treatment analysis completed!")
    print(f"  - Detailed results: group_treatment_analysis_detailed.csv")
    print(f"  - Summary: group_analysis_summary.txt")
    print(f"  - {len(significant_corrected)} significant metrics after multiple testing correction")
    
    return results_df

def analyze_metric_groups_treatment_effects(df, feature_cols, output_dir, actual_pairs=None):
    """
    Analyze treatment effects at the metric group level to understand which biological/physical
    aspects of cell behavior change significantly with treatment.
    
    Parameters:
    -----------
    df : pd.DataFrame
        Combined DataFrame with all ROI data
    feature_cols : list
        List of feature column names
    output_dir : Path
        Output directory for saving results
    actual_pairs : list
        List of (pre_id, post_id) tuples for individual patient analysis
    """
    print("\n" + "="*80)
    print("ANALYZING METRIC GROUPS FOR TREATMENT EFFECTS")
    print("="*80)
    print("Grouping metrics by biological/physical meaning to understand")
    print("which functional aspects change with treatment")
    print("="*80)
    
    # Create output directory
    group_analysis_dir = output_dir / "metric_group_analysis"
    group_analysis_dir.mkdir(exist_ok=True)
    
    # Match available features to metric groups
    available_groups = {}
    for group_name, group_info in METRIC_GROUPS.items():
        available_metrics = []
        
        # Check for mean, median, std versions of metrics
        for base_metric in group_info['metrics']:
            for suffix in ['_mean', '_median', '_std', '']:
                full_metric = base_metric + suffix
                if full_metric in feature_cols:
                    available_metrics.append(full_metric)
        
        if available_metrics:
            available_groups[group_name] = {
                'metrics': available_metrics,
                'description': group_info['description'],
                'biological_meaning': group_info['biological_meaning']
            }
    
    print(f"Found {len(available_groups)} metric groups with available data:")
    for group_name, group_data in available_groups.items():
        print(f"  {group_name}: {len(group_data['metrics'])} metrics")
        print(f"    Description: {group_data['description']}")
        print(f"    Biological meaning: {group_data['biological_meaning']}")
        print(f"    Metrics: {group_data['metrics'][:5]}{'...' if len(group_data['metrics']) > 5 else ''}")
        print()
    
    if not available_groups:
        print("No metric groups with available data found")
        return None
    
    # Overall group-level analysis
    print("="*60)
    print("OVERALL GROUP-LEVEL TREATMENT EFFECTS")
    print("="*60)
    
    group_results = []
    
    for group_name, group_data in available_groups.items():
        print(f"\nAnalyzing {group_name}:")
        print(f"Description: {group_data['description']}")
        
        # Calculate group-level statistics
        pre_treatment = df[df['is_pre_treatment'] == True]
        post_treatment = df[df['is_post_treatment'] == True]
        
        group_p_values = []
        group_effect_sizes = []
        significant_metrics = []
        
        for metric in group_data['metrics']:
            if metric in df.columns:
                pre_values = pre_treatment[metric].dropna()
                post_values = post_treatment[metric].dropna()
                
                if len(pre_values) > 1 and len(post_values) > 1:
                    try:
                        # Statistical test
                        stat, p_value = stats.mannwhitneyu(pre_values, post_values, alternative='two-sided')
                        
                        # Effect size (Cohen's d)
                        pre_mean, post_mean = pre_values.mean(), post_values.mean()
                        pre_std, post_std = pre_values.std(), post_values.std()
                        pooled_std = np.sqrt(((len(pre_values) - 1) * pre_std**2 + 
                                             (len(post_values) - 1) * post_std**2) / 
                                            (len(pre_values) + len(post_values) - 2))
                        cohens_d = (post_mean - pre_mean) / pooled_std if pooled_std > 0 else 0
                        
                        group_p_values.append(p_value)
                        group_effect_sizes.append(abs(cohens_d))
                        
                        if p_value < 0.05:
                            significant_metrics.append((metric, p_value, cohens_d))
                        
                    except Exception as e:
                        print(f"    Warning: Could not analyze {metric}: {e}")
        
        # Group-level summary
        if group_p_values:
            # Combined p-value using Fisher's method
            try:
                from scipy.stats import combine_pvalues
                combined_stat, combined_pvalue = combine_pvalues(group_p_values, method='fisher')
            except ImportError:
                # Fallback: use geometric mean of p-values as approximation
                combined_pvalue = np.exp(np.mean(np.log(group_p_values)))
                combined_stat = None
            
            # Average effect size
            avg_effect_size = np.mean(group_effect_sizes)
            
            # Proportion of significant metrics
            prop_significant = len(significant_metrics) / len(group_p_values)
            
            group_results.append({
                'Group': group_name,
                'Description': group_data['description'],
                'Biological_Meaning': group_data['biological_meaning'],
                'Total_Metrics': len(group_p_values),
                'Significant_Metrics': len(significant_metrics),
                'Proportion_Significant': prop_significant,
                'Combined_P_Value': combined_pvalue,
                'Average_Effect_Size': avg_effect_size,
                'Individual_P_Values': group_p_values,
                'Significant_Details': significant_metrics
            })
            
            # Print results
            significance_level = "***" if combined_pvalue < 0.001 else "**" if combined_pvalue < 0.01 else "*" if combined_pvalue < 0.05 else "ns"
            effect_level = "Large" if avg_effect_size > 0.8 else "Medium" if avg_effect_size > 0.5 else "Small"
            
            print(f"  Combined p-value: {combined_pvalue:.2e} {significance_level}")
            print(f"  Average effect size: {avg_effect_size:.3f} ({effect_level})")
            print(f"  Significant metrics: {len(significant_metrics)}/{len(group_p_values)} ({prop_significant:.1%})")
            
            if significant_metrics:
                print(f"  Most significant individual metrics:")
                sorted_significant = sorted(significant_metrics, key=lambda x: x[1])[:3]
                for metric, p_val, effect in sorted_significant:
                    print(f"    - {metric}: p={p_val:.2e}, Cohen's d={effect:.3f}")
        else:
            print(f"  No valid metrics found for analysis")
    
    # Sort groups by significance
    significant_groups = [g for g in group_results if g['Combined_P_Value'] < 0.05]
    significant_groups.sort(key=lambda x: x['Combined_P_Value'])
    
    print(f"\n" + "="*60)
    print("SUMMARY: MOST AFFECTED BIOLOGICAL PROCESSES")
    print("="*60)
    
    if significant_groups:
        print(f"Found {len(significant_groups)} significantly affected metric groups:")
        print()
        
        for i, group in enumerate(significant_groups, 1):
            significance = "***" if group['Combined_P_Value'] < 0.001 else "**" if group['Combined_P_Value'] < 0.01 else "*"
            print(f"{i}. {group['Group']} {significance}")
            print(f"   Biological meaning: {group['Biological_Meaning']}")
            print(f"   Combined p-value: {group['Combined_P_Value']:.2e}")
            print(f"   Average effect size: {group['Average_Effect_Size']:.3f}")
            print(f"   Affected metrics: {group['Significant_Metrics']}/{group['Total_Metrics']} ({group['Proportion_Significant']:.1%})")
            print()
    else:
        print("No significantly affected metric groups found (p < 0.05)")
    
    # Create visualization of group effects
    if group_results:
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 8))
        
        # Plot 1: Combined p-values
        group_names = [g['Group'] for g in group_results]
        p_values = [g['Combined_P_Value'] for g in group_results]
        colors = [GROUP_COLORS.get(name, '#808080') for name in group_names]
        
        bars1 = ax1.barh(group_names, [-np.log10(p) for p in p_values], color=colors, alpha=0.7, edgecolor='black')
        ax1.axvline(-np.log10(0.05), color='red', linestyle='--', linewidth=2, label='p=0.05')
        ax1.axvline(-np.log10(0.01), color='orange', linestyle='--', linewidth=2, label='p=0.01')
        ax1.axvline(-np.log10(0.001), color='darkred', linestyle='--', linewidth=2, label='p=0.001')
        ax1.set_xlabel('-log10(Combined P-Value)', fontweight='bold')
        ax1.set_title('Statistical Significance by Metric Group', fontweight='bold')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        # Add p-value labels
        for i, (bar, p_val) in enumerate(zip(bars1, p_values)):
            ax1.text(bar.get_width() + 0.1, bar.get_y() + bar.get_height()/2, 
                    f'p={p_val:.1e}', va='center', fontsize=FONT_SIZES['annotation'])
        
        # Plot 2: Effect sizes
        effect_sizes = [g['Average_Effect_Size'] for g in group_results]
        bars2 = ax2.barh(group_names, effect_sizes, color=colors, alpha=0.7, edgecolor='black')
        ax2.axvline(0.2, color='green', linestyle='--', linewidth=2, label='Small (0.2)')
        ax2.axvline(0.5, color='orange', linestyle='--', linewidth=2, label='Medium (0.5)')
        ax2.axvline(0.8, color='red', linestyle='--', linewidth=2, label='Large (0.8)')
        ax2.set_xlabel('Average Effect Size (|Cohen\'s d|)', fontweight='bold')
        ax2.set_title('Effect Size by Metric Group', fontweight='bold')
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        
        # Add effect size labels
        for bar, effect in zip(bars2, effect_sizes):
            ax2.text(bar.get_width() + 0.02, bar.get_y() + bar.get_height()/2, 
                    f'{effect:.3f}', va='center', fontsize=FONT_SIZES['annotation'])
        
        plt.tight_layout()
        plt.savefig(group_analysis_dir / "metric_group_treatment_effects.png", dpi=300, bbox_inches='tight')
        plt.close()
    
    # Individual patient pair analysis
    if actual_pairs and len(actual_pairs) > 1:
        print(f"\n" + "="*60)
        print("INDIVIDUAL PATIENT PAIR GROUP ANALYSIS")
        print("="*60)
        
        pair_group_results = []
        
        for pre_id, post_id in actual_pairs:
            print(f"\nPatient Pair {pre_id} -> {post_id}:")
            
            pre_patient = df[df['patient_id'] == pre_id]
            post_patient = df[df['patient_id'] == post_id]
            
            pair_results = {}
            
            for group_name, group_data in available_groups.items():
                group_p_values = []
                
                for metric in group_data['metrics']:
                    if metric in df.columns:
                        pre_values = pre_patient[metric].dropna()
                        post_values = post_patient[metric].dropna()
                        
                        if len(pre_values) > 1 and len(post_values) > 1:
                            try:
                                stat, p_value = stats.mannwhitneyu(pre_values, post_values, alternative='two-sided')
                                group_p_values.append(p_value)
                            except:
                                pass
                
                if group_p_values:
                    combined_stat, combined_pvalue = combine_pvalues(group_p_values, method='fisher')
                    pair_results[group_name] = combined_pvalue
                    
                    significance = "***" if combined_pvalue < 0.001 else "**" if combined_pvalue < 0.01 else "*" if combined_pvalue < 0.05 else "ns"
                    print(f"  {group_name}: p={combined_pvalue:.2e} {significance}")
            
            pair_group_results.append({
                'Pair': f"{pre_id}->{post_id}",
                'Results': pair_results
            })
    
    # Save detailed results
    group_results_df = pd.DataFrame(group_results)
    group_results_df.to_csv(group_analysis_dir / "metric_group_analysis_results.csv", index=False)
    
    # Save group definitions
    group_definitions = []
    for group_name, group_data in available_groups.items():
        group_definitions.append({
            'Group_Name': group_name,
            'Description': group_data['description'],
            'Biological_Meaning': group_data['biological_meaning'],
            'Available_Metrics': ', '.join(group_data['metrics']),
            'Number_of_Metrics': len(group_data['metrics'])
        })
    
    group_definitions_df = pd.DataFrame(group_definitions)
    group_definitions_df.to_csv(group_analysis_dir / "metric_group_definitions.csv", index=False)
    
    print(f"\n[OK] Metric group analysis completed!")
    print(f"  Results saved to: {group_analysis_dir}")
    print(f"  - metric_group_analysis_results.csv: Statistical results")
    print(f"  - metric_group_definitions.csv: Group definitions")
    print(f"  - metric_group_treatment_effects.png: Visualization")
    
    return {
        'group_results': group_results,
        'significant_groups': significant_groups,
        'available_groups': available_groups
    }

def create_treatment_statistics_table(df, feature_cols, output_dir, actual_pairs=None):
    """
    Create comprehensive summary statistics tables comparing pre and post treatment.
    Now includes both overall and individual patient pair statistics.
    """
    
    # Overall comparison
    pre_treatment = df[df['is_pre_treatment'] == True]
    post_treatment = df[df['is_post_treatment'] == True]
    
    overall_stats_data = []
    
    for feature in feature_cols:
        pre_values = pre_treatment[feature].dropna()
        post_values = post_treatment[feature].dropna()
        
        if len(pre_values) == 0 or len(post_values) == 0:
            continue
        
        # Calculate statistics
        pre_mean = pre_values.mean()
        post_mean = post_values.mean()
        pre_std = pre_values.std()
        post_std = post_values.std()
        
        # Statistical test
        try:
            stat, p_value = stats.mannwhitneyu(pre_values, post_values, alternative='two-sided')
        except:
            p_value = np.nan
        
        # Effect size (Cohen's d)
        pooled_std = np.sqrt(((len(pre_values) - 1) * pre_std**2 + 
                             (len(post_values) - 1) * post_std**2) / 
                            (len(pre_values) + len(post_values) - 2))
        cohens_d = (post_mean - pre_mean) / pooled_std if pooled_std > 0 else 0
        
        overall_stats_data.append({
            'Feature': feature,
            'Pre_Mean': pre_mean,
            'Pre_Std': pre_std,
            'Post_Mean': post_mean,
            'Post_Std': post_std,
            'Mean_Difference': post_mean - pre_mean,
            'Percent_Change': ((post_mean - pre_mean) / pre_mean * 100) if pre_mean != 0 else 0,
            'P_Value': p_value,
            'Cohens_D': cohens_d,
            'Pre_N': len(pre_values),
            'Post_N': len(post_values)
        })
    
    overall_stats_df = pd.DataFrame(overall_stats_data)
    overall_stats_df = overall_stats_df.sort_values('P_Value')
    
    # Save overall statistics
    overall_stats_df.to_csv(output_dir / "overall_treatment_statistics_summary.csv", index=False)
    print(f"  [OK] Overall statistics summary saved with {len(overall_stats_df)} features")
    
    # Individual patient pair statistics
    if actual_pairs:
        pair_stats_data = []
        
        for pre_id, post_id in actual_pairs:
            pre_patient = df[df['patient_id'] == pre_id]
            post_patient = df[df['patient_id'] == post_id]
            
            for feature in feature_cols:
                pre_values = pre_patient[feature].dropna()
                post_values = post_patient[feature].dropna()
                
                if len(pre_values) == 0 or len(post_values) == 0:
                    continue
                
                # Calculate statistics for this pair
                pre_mean = pre_values.mean()
                post_mean = post_values.mean()
                pre_std = pre_values.std()
                post_std = post_values.std()
                
                # Statistical test (if enough data)
                try:
                    if len(pre_values) > 1 and len(post_values) > 1:
                        stat, p_value = stats.mannwhitneyu(pre_values, post_values, alternative='two-sided')
                    else:
                        p_value = np.nan
                except:
                    p_value = np.nan
                
                # Effect size for this pair
                if len(pre_values) > 1 and len(post_values) > 1:
                    pooled_std = np.sqrt(((len(pre_values) - 1) * pre_std**2 + 
                                         (len(post_values) - 1) * post_std**2) / 
                                        (len(pre_values) + len(post_values) - 2))
                    cohens_d = (post_mean - pre_mean) / pooled_std if pooled_std > 0 else 0
                else:
                    cohens_d = np.nan
                
                pair_stats_data.append({
                    'Patient_Pair': f"{pre_id}->{post_id}",
                    'Pre_Patient': pre_id,
                    'Post_Patient': post_id,
                    'Feature': feature,
                    'Pre_Mean': pre_mean,
                    'Pre_Std': pre_std,
                    'Post_Mean': post_mean,
                    'Post_Std': post_std,
                    'Mean_Difference': post_mean - pre_mean,
                    'Percent_Change': ((post_mean - pre_mean) / pre_mean * 100) if pre_mean != 0 else 0,
                    'P_Value': p_value,
                    'Cohens_D': cohens_d,
                    'Pre_N_ROIs': len(pre_values),
                    'Post_N_ROIs': len(post_values)
                })
        
        pair_stats_df = pd.DataFrame(pair_stats_data)
        
        # Sort by patient pair and then by significance
        pair_stats_df = pair_stats_df.sort_values(['Patient_Pair', 'P_Value'])
        
        # Save individual pair statistics
        pair_stats_df.to_csv(output_dir / "individual_patient_pair_statistics.csv", index=False)
        print(f"  [OK] Individual pair statistics saved for {len(actual_pairs)} pairs")
        
        # Create summary by patient pair
        pair_summary = []
        for pre_id, post_id in actual_pairs:
            pair_data = pair_stats_df[pair_stats_df['Patient_Pair'] == f"{pre_id}->{post_id}"]
            
            # Count significant changes
            significant_changes = len(pair_data[pair_data['P_Value'] < 0.05])
            total_features = len(pair_data)
            
            # Average percent change
            avg_percent_change = pair_data['Percent_Change'].mean()
            
            pair_summary.append({
                'Patient_Pair': f"{pre_id}->{post_id}",
                'Pre_Patient': pre_id,
                'Post_Patient': post_id,
                'Total_Features': total_features,
                'Significant_Changes': significant_changes,
                'Percent_Significant': (significant_changes / total_features * 100) if total_features > 0 else 0,
                'Avg_Percent_Change': avg_percent_change,
                'Pre_ROIs': len(df[df['patient_id'] == pre_id]),
                'Post_ROIs': len(df[df['patient_id'] == post_id])
            })
        
        pair_summary_df = pd.DataFrame(pair_summary)
        pair_summary_df.to_csv(output_dir / "patient_pair_summary.csv", index=False)
        print(f"  [OK] Patient pair summary saved")
        
        return overall_stats_df, pair_stats_df, pair_summary_df
    
    return overall_stats_df

def find_biggest_significance_differences(df, feature_cols, output_dir, actual_pairs=None):
    """
    Find the biggest differences in metrics between treatment pairs in terms of significance.
    Returns detailed analysis of the most significant changes.
    """
    print("\n" + "="*80)
    print("FINDING BIGGEST SIGNIFICANCE DIFFERENCES")
    print("="*80)
    
    # Get overall and individual statistics
    if actual_pairs:
        overall_stats_df, pair_stats_df, pair_summary_df = create_treatment_statistics_table(
            df, feature_cols, output_dir, actual_pairs
        )
    else:
        overall_stats_df = create_treatment_statistics_table(df, feature_cols, output_dir)
        pair_stats_df = None
        pair_summary_df = None
    
    # Analyze overall most significant differences
    print("\n" + "="*60)
    print("OVERALL MOST SIGNIFICANT DIFFERENCES")
    print("="*60)
    
    # Filter out NaN p-values and sort by significance
    significant_overall = overall_stats_df.dropna(subset=['P_Value']).copy()
    significant_overall = significant_overall.sort_values('P_Value')
    
    print(f"Found {len(significant_overall)} features with valid p-values")
    
    # Top 10 most significant differences
    top_significant = significant_overall.head(10)
    
    print("\nTOP 10 MOST SIGNIFICANT OVERALL DIFFERENCES:")
    print("-" * 100)
    print(f"{'Rank':<4} {'Feature':<20} {'P-Value':<12} {'Effect Size':<12} {'% Change':<12} {'Pre Mean':<12} {'Post Mean':<12}")
    print("-" * 100)
    
    for i, (_, row) in enumerate(top_significant.iterrows(), 1):
        p_val_str = f"{row['P_Value']:.2e}" if row['P_Value'] < 0.001 else f"{row['P_Value']:.4f}"
        effect_str = f"{row['Cohens_D']:.3f}" if pd.notna(row['Cohens_D']) else "N/A"
        change_str = f"{row['Percent_Change']:.1f}%" if pd.notna(row['Percent_Change']) else "N/A"
        
        # Add significance stars
        if row['P_Value'] < 0.001:
            significance = "***"
        elif row['P_Value'] < 0.01:
            significance = "**"
        elif row['P_Value'] < 0.05:
            significance = "*"
        else:
            significance = "ns"
        
        print(f"{i:<4} {row['Feature']:<20} {p_val_str:<12} {effect_str:<12} {change_str:<12} {row['Pre_Mean']:.3f}      {row['Post_Mean']:.3f}      {significance}")
    
    # Analysis by effect size (Cohen's d)
    effect_size_analysis = significant_overall.dropna(subset=['Cohens_D']).copy()
    effect_size_analysis['abs_effect_size'] = effect_size_analysis['Cohens_D'].abs()
    effect_size_analysis = effect_size_analysis.sort_values('abs_effect_size', ascending=False)
    
    print(f"\n\nTOP 10 LARGEST EFFECT SIZES (|Cohen's d|):")
    print("-" * 100)
    cohens_d_header = "|Cohen's d|"
    print(f"{'Rank':<4} {'Feature':<20} {cohens_d_header:<12} {'P-Value':<12} {'% Change':<12} {'Direction':<10}")
    print("-" * 100)
    
    for i, (_, row) in enumerate(effect_size_analysis.head(10).iterrows(), 1):
        p_val_str = f"{row['P_Value']:.2e}" if row['P_Value'] < 0.001 else f"{row['P_Value']:.4f}"
        change_str = f"{row['Percent_Change']:.1f}%" if pd.notna(row['Percent_Change']) else "N/A"
        direction = "Increase" if row['Cohens_D'] > 0 else "Decrease"
        
        print(f"{i:<4} {row['Feature']:<20} {row['abs_effect_size']:.3f}        {p_val_str:<12} {change_str:<12} {direction:<10}")
    
    # Individual patient pair analysis (if available)
    if pair_stats_df is not None:
        print(f"\n\n" + "="*60)
        print("INDIVIDUAL PATIENT PAIR ANALYSIS")
        print("="*60)
        
        # Find most significant changes for each patient pair
        for pre_id, post_id in actual_pairs:
            pair_data = pair_stats_df[pair_stats_df['Patient_Pair'] == f"{pre_id}->{post_id}"].copy()
            pair_significant = pair_data.dropna(subset=['P_Value']).sort_values('P_Value')
            
            print(f"\nPatient Pair {pre_id}->{post_id}:")
            print("-" * 80)
            
            if len(pair_significant) > 0:
                top_pair = pair_significant.head(5)
                print(f"{'Feature':<20} {'P-Value':<12} {'% Change':<12} {'Effect Size':<12} {'Significance':<12}")
                print("-" * 80)
                
                for _, row in top_pair.iterrows():
                    p_val_str = f"{row['P_Value']:.2e}" if row['P_Value'] < 0.001 else f"{row['P_Value']:.4f}"
                    change_str = f"{row['Percent_Change']:.1f}%" if pd.notna(row['Percent_Change']) else "N/A"
                    effect_str = f"{row['Cohens_D']:.3f}" if pd.notna(row['Cohens_D']) else "N/A"
                    
                    if row['P_Value'] < 0.001:
                        significance = "***"
                    elif row['P_Value'] < 0.01:
                        significance = "**"
                    elif row['P_Value'] < 0.05:
                        significance = "*"
                    else:
                        significance = "ns"
                    
                    print(f"{row['Feature']:<20} {p_val_str:<12} {change_str:<12} {effect_str:<12} {significance:<12}")
                
                # Summary for this pair
                total_significant = len(pair_significant[pair_significant['P_Value'] < 0.05])
                print(f"\nSummary: {total_significant}/{len(pair_data)} features significantly different (p<0.05)")
            else:
                print("No valid statistical comparisons for this pair")
    
    # Save detailed results
    results_summary = {
        'analysis_date': pd.Timestamp.now(),
        'total_features_analyzed': len(overall_stats_df),
        'features_with_valid_pvalues': len(significant_overall),
        'significant_features_p005': len(significant_overall[significant_overall['P_Value'] < 0.05]),
        'significant_features_p001': len(significant_overall[significant_overall['P_Value'] < 0.001]),
        'most_significant_feature': top_significant.iloc[0]['Feature'] if len(top_significant) > 0 else None,
        'most_significant_pvalue': top_significant.iloc[0]['P_Value'] if len(top_significant) > 0 else None,
        'largest_effect_size_feature': effect_size_analysis.iloc[0]['Feature'] if len(effect_size_analysis) > 0 else None,
        'largest_effect_size_value': effect_size_analysis.iloc[0]['abs_effect_size'] if len(effect_size_analysis) > 0 else None,
    }
    
    # Add patient pair summaries if available
    if pair_summary_df is not None:
        results_summary['patient_pairs_analyzed'] = len(actual_pairs)
        results_summary['average_significant_features_per_pair'] = pair_summary_df['Significant_Changes'].mean()
        results_summary['most_responsive_pair'] = pair_summary_df.loc[pair_summary_df['Significant_Changes'].idxmax(), 'Patient_Pair']
        results_summary['most_responsive_pair_significant_count'] = pair_summary_df['Significant_Changes'].max()
    
    # Save summary
    pd.DataFrame([results_summary]).to_csv(output_dir / "significance_analysis_summary.csv", index=False)
    
    print(f"\n\n" + "="*80)
    print("SIGNIFICANCE ANALYSIS SUMMARY")
    print("="*80)
    print(f"Total features analyzed: {results_summary['total_features_analyzed']}")
    print(f"Features with valid p-values: {results_summary['features_with_valid_pvalues']}")
    print(f"Significantly different features (p<0.05): {results_summary['significant_features_p005']}")
    print(f"Highly significant features (p<0.001): {results_summary['significant_features_p001']}")
    
    if results_summary['most_significant_feature']:
        print(f"\nMost significant difference:")
        print(f"  Feature: {results_summary['most_significant_feature']}")
        print(f"  P-value: {results_summary['most_significant_pvalue']:.2e}")
    
    if results_summary['largest_effect_size_feature']:
        print(f"\nLargest effect size:")
        print(f"  Feature: {results_summary['largest_effect_size_feature']}")
        print(f"  |Cohen's d|: {results_summary['largest_effect_size_value']:.3f}")
    
    if 'patient_pairs_analyzed' in results_summary:
        print(f"\nPatient pair analysis:")
        print(f"  Pairs analyzed: {results_summary['patient_pairs_analyzed']}")
        print(f"  Average significant features per pair: {results_summary['average_significant_features_per_pair']:.1f}")
        print(f"  Most responsive pair: {results_summary['most_responsive_pair']} ({results_summary['most_responsive_pair_significant_count']} significant features)")
    
    # Run similarity analysis if we have patient pairs
    similarity_results = None
    if actual_pairs and len(actual_pairs) >= 2:
        similarity_results = analyze_similar_feature_changes(df, feature_cols, output_dir, actual_pairs)
    
    print(f"\nDetailed results saved to: {output_dir}")
    print("="*80)
    
    return results_summary, top_significant, effect_size_analysis, similarity_results

def analyze_similar_feature_changes(df, feature_cols, output_dir, actual_pairs):
    """
    Analyze which features change similarly between patient pairs.
    This identifies patterns in treatment response across different patients.
    """
    print("\n" + "="*80)
    print("ANALYZING SIMILAR FEATURE CHANGES BETWEEN PATIENT PAIRS")
    print("="*80)
    
    if not actual_pairs or len(actual_pairs) < 2:
        print("Need at least 2 patient pairs for similarity analysis")
        return None
    
    # Calculate percent changes for each patient pair and feature
    pair_changes = {}
    
    for pre_id, post_id in actual_pairs:
        pair_changes[f"{pre_id}->{post_id}"] = {}
        
        pre_patient = df[df['patient_id'] == pre_id]
        post_patient = df[df['patient_id'] == post_id]
        
        for feature in feature_cols:
            pre_values = pre_patient[feature].dropna()
            post_values = post_patient[feature].dropna()
            
            if len(pre_values) > 0 and len(post_values) > 0:
                pre_mean = pre_values.mean()
                post_mean = post_values.mean()
                
                if pre_mean != 0:
                    percent_change = ((post_mean - pre_mean) / pre_mean) * 100
                    pair_changes[f"{pre_id}->{post_id}"][feature] = percent_change
                else:
                    pair_changes[f"{pre_id}->{post_id}"][feature] = np.nan
            else:
                pair_changes[f"{pre_id}->{post_id}"][feature] = np.nan
    
    # Convert to DataFrame for analysis
    changes_df = pd.DataFrame(pair_changes).T
    
    # Calculate correlation matrix between patient pairs
    print(f"Analyzing feature change patterns across {len(actual_pairs)} patient pairs...")
    
    # Remove features with too many NaN values
    valid_features = changes_df.columns[changes_df.notna().sum() >= len(actual_pairs) * 0.7]
    changes_clean = changes_df[valid_features].dropna(axis=1, thresh=len(actual_pairs) * 0.7)
    
    print(f"Using {len(changes_clean.columns)} features with sufficient data")
    
    if len(changes_clean.columns) == 0:
        print("No features with sufficient data for correlation analysis")
        return None
    
    # Calculate correlations between patient pairs
    pair_correlations = changes_clean.T.corr()
    
    print("\n" + "="*60)
    print("PATIENT PAIR SIMILARITY ANALYSIS")
    print("="*60)
    print("Correlation of feature changes between patient pairs:")
    print("(1.0 = identical response patterns, -1.0 = opposite patterns)")
    print("-" * 60)
    
    # Show correlation matrix
    pair_names = list(pair_correlations.index)
    for i, pair1 in enumerate(pair_names):
        for j, pair2 in enumerate(pair_names):
            if i < j:  # Only show upper triangle
                corr = pair_correlations.loc[pair1, pair2]
                if pd.notna(corr):
                    print(f"{pair1:<15} vs {pair2:<15}: {corr:.3f}")
    
    # Find most similarly responding features
    print(f"\n" + "="*60)
    print("FEATURES WITH SIMILAR RESPONSE PATTERNS")
    print("="*60)
    
    # Calculate coefficient of variation for each feature across pairs
    feature_consistency = {}
    similar_responses = {}
    
    for feature in changes_clean.columns:
        feature_changes = changes_clean[feature].dropna()
        if len(feature_changes) >= 2:
            # Check if changes are in the same direction
            same_direction = (feature_changes > 0).all() or (feature_changes < 0).all()
            
            # Calculate consistency (lower coefficient of variation = more consistent)
            if feature_changes.std() != 0 and feature_changes.mean() != 0:
                cv = abs(feature_changes.std() / feature_changes.mean())
            else:
                cv = np.inf
            
            feature_consistency[feature] = {
                'mean_change': feature_changes.mean(),
                'std_change': feature_changes.std(),
                'cv': cv,
                'same_direction': same_direction,
                'num_pairs': len(feature_changes),
                'changes': feature_changes.to_dict()
            }
    
    # Sort by consistency (lower CV = more consistent)
    consistent_features = sorted(
        [(feat, stats) for feat, stats in feature_consistency.items() 
         if stats['same_direction'] and stats['cv'] < np.inf],
        key=lambda x: x[1]['cv']
    )
    
    print("Features with consistent response patterns across patient pairs:")
    print("(sorted by consistency - lower coefficient of variation is more consistent)")
    print("-" * 80)
    print(f"{'Feature':<20} {'Avg Change':<12} {'Direction':<10} {'Consistency':<12} {'Pairs':<6}")
    print("-" * 80)
    
    for feature, stats in consistent_features[:15]:  # Top 15 most consistent
        direction = "Increase" if stats['mean_change'] > 0 else "Decrease"
        consistency = "High" if stats['cv'] < 0.5 else "Medium" if stats['cv'] < 1.0 else "Low"
        
        print(f"{feature:<20} {stats['mean_change']:>8.1f}%    {direction:<10} {consistency:<12} {stats['num_pairs']:<6}")
    
    # Find features with opposite patterns
    opposite_features = sorted(
        [(feat, stats) for feat, stats in feature_consistency.items() 
         if not stats['same_direction'] and stats['cv'] < np.inf],
        key=lambda x: x[1]['std_change'], reverse=True
    )
    
    if opposite_features:
        print(f"\n" + "="*60)
        print("FEATURES WITH OPPOSITE RESPONSE PATTERNS")
        print("="*60)
        print("Features where patient pairs respond in opposite directions:")
        print("-" * 80)
        print(f"{'Feature':<20} {'Std Dev':<12} {'Range':<15} {'Pairs':<6}")
        print("-" * 80)
        
        for feature, stats in opposite_features[:10]:  # Top 10
            changes = list(stats['changes'].values())
            range_val = max(changes) - min(changes)
            print(f"{feature:<20} {stats['std_change']:>8.1f}%    {range_val:>8.1f}%      {stats['num_pairs']:<6}")
    
    # Create detailed comparison table
    comparison_data = []
    for feature in changes_clean.columns:
        row = {'Feature': feature}
        for pair in changes_clean.index:
            row[f'{pair}_change'] = changes_clean.loc[pair, feature]
        
        # Add summary statistics
        feature_changes = changes_clean[feature].dropna()
        if len(feature_changes) > 0:
            row['Mean_Change'] = feature_changes.mean()
            row['Std_Change'] = feature_changes.std()
            row['Min_Change'] = feature_changes.min()
            row['Max_Change'] = feature_changes.max()
            row['Range'] = feature_changes.max() - feature_changes.min()
            row['Same_Direction'] = (feature_changes > 0).all() or (feature_changes < 0).all()
            row['CV'] = abs(feature_changes.std() / feature_changes.mean()) if feature_changes.mean() != 0 else np.inf
        
        comparison_data.append(row)
    
    comparison_df = pd.DataFrame(comparison_data)
    
    # Save results
    comparison_df.to_csv(output_dir / "feature_change_similarity_analysis.csv", index=False)
    pair_correlations.to_csv(output_dir / "patient_pair_correlations.csv")
    
    # Save consistent features summary
    consistent_summary = pd.DataFrame([
        {
            'Feature': feat,
            'Mean_Change_Percent': stats['mean_change'],
            'Std_Change_Percent': stats['std_change'],
            'Coefficient_of_Variation': stats['cv'],
            'Same_Direction': stats['same_direction'],
            'Num_Pairs': stats['num_pairs'],
            'Consistency_Level': "High" if stats['cv'] < 0.5 else "Medium" if stats['cv'] < 1.0 else "Low"
        }
        for feat, stats in feature_consistency.items()
    ])
    
    consistent_summary = consistent_summary.sort_values('Coefficient_of_Variation')
    consistent_summary.to_csv(output_dir / "consistent_features_summary.csv", index=False)
    
    print(f"\n[OK] Similarity analysis results saved:")
    print(f"  - feature_change_similarity_analysis.csv: Detailed comparison")
    print(f"  - patient_pair_correlations.csv: Correlation matrix")
    print(f"  - consistent_features_summary.csv: Features ranked by consistency")
    
    return {
        'pair_correlations': pair_correlations,
        'consistent_features': consistent_features,
        'opposite_features': opposite_features,
        'comparison_df': comparison_df,
        'consistent_summary': consistent_summary
    }

def print_mutation_clustering_summary(df):
    """
    Print a summary of how mutations are distributed across the dataset.
    This helps understand if patients with similar mutations cluster together.
    """
    print("\n" + "="*60)
    print("MUTATION CLUSTERING SUMMARY")
    print("="*60)
    
    # Get unique patients and their mutations
    patient_mutation_summary = {}
    for patient_id in df['patient_id'].unique():
        patient_data = df[df['patient_id'] == patient_id].iloc[0]
        mutations = [mut for mut in ALL_MUTATIONS if patient_data.get(f'has_{mut}', False)]
        patient_mutation_summary[patient_id] = mutations
    
    # Group patients by mutation profile
    mutation_profiles = {}
    for patient_id, mutations in patient_mutation_summary.items():
        profile = tuple(sorted(mutations))
        if profile not in mutation_profiles:
            mutation_profiles[profile] = []
        mutation_profiles[profile].append(patient_id)
    
    print(f"Found {len(mutation_profiles)} unique mutation profiles:")
    for i, (profile, patients) in enumerate(mutation_profiles.items(), 1):
        if profile:
            print(f"  Profile {i}: {', '.join(profile)}")
        else:
            print(f"  Profile {i}: No mutations")
        print(f"    Patients: {', '.join(patients)}")
        print(f"    Total ROIs: {len(df[df['patient_id'].isin(patients)])}")
        print()
    
    # Print individual mutation frequencies
    print("Individual mutation frequencies:")
    for mutation in ALL_MUTATIONS:
        if f'has_{mutation}' in df.columns:
            n_rois_with_mutation = df[f'has_{mutation}'].sum()
            n_patients_with_mutation = len([p for p, muts in patient_mutation_summary.items() if mutation in muts])
            if n_rois_with_mutation > 0:
                print(f"  {mutation}: {n_patients_with_mutation} patients, {n_rois_with_mutation} ROIs")
    
    return patient_mutation_summary, mutation_profiles

def print_leukemia_subtype_summary(df):
    """
    Print summary of leukemia subtypes and their distribution.
    Focus on AML-MRC (myelodysplasia-related changes) and other key subtypes.
    """
    print("\n" + "="*80)
    print("LEUKEMIA SUBTYPE CLASSIFICATION SUMMARY")
    print("="*80)
    
    # Get patient subtype information
    patient_subtype_summary = {}
    for patient_id in df['patient_id'].unique():
        subtype = PATIENT_LEUKEMIA_SUBTYPES.get(patient_id, 'Unknown')
        patient_subtype_summary[patient_id] = subtype
    
    print("Patient Subtype Classification:")
    for patient_id, subtype in patient_subtype_summary.items():
        status = get_treatment_status(patient_id)
        n_rois = len(df[df['patient_id'] == patient_id])
        print(f"  {patient_id} ({status}): {subtype} - {n_rois} ROIs")
    
    print("\nSubtype Distribution Analysis:")
    
    # Count subtypes
    subtype_counts = {}
    for subtype in patient_subtype_summary.values():
        subtype_counts[subtype] = subtype_counts.get(subtype, 0) + 1
    
    # Print subtype statistics
    for subtype in ALL_LEUKEMIA_SUBTYPES:
        if f'is_{subtype}' in df.columns:
            n_rois_with_subtype = df[f'is_{subtype}'].sum()
            n_patients_with_subtype = len([p for p, s in patient_subtype_summary.items() if s == subtype])
            if n_rois_with_subtype > 0:
                print(f"  {subtype}: {n_patients_with_subtype} patients, {n_rois_with_subtype} ROIs")
                
                # Special notes for key subtypes
                if subtype == 'AML-MRC':
                    print(f"    -> AML with myelodysplasia-related changes - key subtype for analysis")
                elif subtype == 'MPAL':
                    print(f"    -> Mixed phenotype acute leukemia (AML+ALL) - rare and clinically significant")
                elif subtype == 'Unknown':
                    print(f"    -> No known subtype - may need further classification")
    
    # Check for unknown subtypes
    unknown_count = subtype_counts.get('Unknown', 0)
    if unknown_count > 0:
        print(f"  Unknown: {unknown_count} patients - consider updating PATIENT_LEUKEMIA_SUBTYPES")
    
    return patient_subtype_summary


# ============================================================================
# UMAP CONNECTIVITY AND DIAGNOSTIC PLOTTING
# ============================================================================

def create_umap_connectivity_plots(mapper, df, output_dir, edge_bundling=None):
    """
    Create UMAP connectivity plots showing the graph structure used by UMAP.
    
    Parameters:
    -----------
    mapper : umap.UMAP
        Fitted UMAP mapper object
    df : pd.DataFrame
        DataFrame with the data (for reference)
    output_dir : Path or str
        Output directory for plots
    edge_bundling : str, optional
        Edge bundling method: None, 'hammer'. If None, plots without bundling (simpler).
        If 'hammer', uses hammer bundling (computationally expensive but cleaner).
    """
    output_dir = Path(output_dir)
    connectivity_dir = output_dir / "umap_connectivity_diagnostics"
    connectivity_dir.mkdir(parents=True, exist_ok=True)
    
    print("\n" + "="*80)
    print("CREATING UMAP CONNECTIVITY PLOTS")
    print("="*80)
    print("Connectivity plots show the manifold graph structure that UMAP uses")
    print(f"Total data points: {len(df)}")
    
    # Plot 1: Basic connectivity (points + edges)
    print("\n1. Creating basic connectivity plot (with points)...")
    try:
        result = umap.plot.connectivity(mapper, show_points=True, edge_cmap='gray')
        # umap.plot.connectivity returns either a figure or axes object
        import matplotlib.axes
        if isinstance(result, matplotlib.axes.Axes):
            ax = result
            fig = ax.get_figure()
        elif hasattr(result, 'axes'):
            fig = result
            ax = fig.axes[0] if len(fig.axes) > 0 else None
        else:
            fig = result
            ax = None
            
        if ax is not None:
            ax.set_title('UMAP Connectivity: Manifold Graph Structure\n(Points + Connectivity Edges)', 
                         fontsize=FONT_SIZES['subtitle'], fontweight='bold', pad=20)
            ax.set_xlabel('UMAP 1', fontsize=FONT_SIZES['label'], fontweight='bold')
            ax.set_ylabel('UMAP 2', fontsize=FONT_SIZES['label'], fontweight='bold')
        plt.tight_layout()
        plt.savefig(connectivity_dir / "connectivity_with_points.png", dpi=300, bbox_inches='tight')
        plt.close()
        print("   [OK] Saved: connectivity_with_points.png")
    except Exception as e:
        print(f"   [FAIL] Error creating basic connectivity plot: {e}")
    
    # Plot 2: Connectivity without points
    print("2. Creating connectivity plot (edges only)...")
    try:
        result = umap.plot.connectivity(mapper, show_points=False, edge_cmap='gray')
        # umap.plot.connectivity returns either a figure or axes object
        import matplotlib.axes
        if isinstance(result, matplotlib.axes.Axes):
            ax = result
            fig = ax.get_figure()
        elif hasattr(result, 'axes'):
            fig = result
            ax = fig.axes[0] if len(fig.axes) > 0 else None
        else:
            fig = result
            ax = None
            
        if ax is not None:
            ax.set_title('UMAP Connectivity: Manifold Graph Structure\n(Connectivity Edges Only)', 
                         fontsize=FONT_SIZES['subtitle'], fontweight='bold', pad=20)
            ax.set_xlabel('UMAP 1', fontsize=FONT_SIZES['label'], fontweight='bold')
            ax.set_ylabel('UMAP 2', fontsize=FONT_SIZES['label'], fontweight='bold')
        plt.tight_layout()
        plt.savefig(connectivity_dir / "connectivity_edges_only.png", dpi=300, bbox_inches='tight')
        plt.close()
        print("   [OK] Saved: connectivity_edges_only.png")
    except Exception as e:
        print(f"   [FAIL] Error creating edges-only connectivity plot: {e}")
    
    # Plot 3: Connectivity with custom edge colormap
    print("3. Creating connectivity plot (with viridis colormap)...")
    try:
        result = umap.plot.connectivity(mapper, show_points=True, edge_cmap='viridis')
        # umap.plot.connectivity returns either a figure or axes object
        import matplotlib.axes
        if isinstance(result, matplotlib.axes.Axes):
            ax = result
            fig = ax.get_figure()
        elif hasattr(result, 'axes'):
            fig = result
            ax = fig.axes[0] if len(fig.axes) > 0 else None
        else:
            fig = result
            ax = None
            
        if ax is not None:
            ax.set_title('UMAP Connectivity: Manifold Graph Structure\n(Viridis Edges)', 
                         fontsize=FONT_SIZES['subtitle'], fontweight='bold', pad=20)
            ax.set_xlabel('UMAP 1', fontsize=FONT_SIZES['label'], fontweight='bold')
            ax.set_ylabel('UMAP 2', fontsize=FONT_SIZES['label'], fontweight='bold')
        plt.tight_layout()
        plt.savefig(connectivity_dir / "connectivity_viridis.png", dpi=300, bbox_inches='tight')
        plt.close()
        print("   [OK] Saved: connectivity_viridis.png")
    except Exception as e:
        print(f"   [FAIL] Error creating viridis connectivity plot: {e}")
    
    # Plot 4: Edge-bundled connectivity (if requested and data is not too large)
    if edge_bundling == 'hammer' and len(df) < 10000:
        print("4. Creating edge-bundled connectivity plot (hammer bundling)...")
        print("   (This may take a moment...)")
        try:
            fig, ax = plt.subplots(figsize=(14, 10))
            umap.plot.connectivity(
                mapper,
                show_points=True,
                edge_cmap='gray',
                ax=ax
            )
            ax.set_title('UMAP Connectivity: Manifold Graph Structure\n(Edge-Bundled with Hammer)', 
                         fontsize=FONT_SIZES['subtitle'], fontweight='bold', pad=20)
            ax.set_xlabel('UMAP 1', fontsize=FONT_SIZES['label'], fontweight='bold')
            ax.set_ylabel('UMAP 2', fontsize=FONT_SIZES['label'], fontweight='bold')
            plt.tight_layout()
            plt.savefig(connectivity_dir / "connectivity_hammer_bundled.png", dpi=300, bbox_inches='tight')
            plt.close()
            print("   [OK] Saved: connectivity_hammer_bundled.png")
        except Exception as e:
            print(f"   [FAIL] Error creating hammer-bundled connectivity plot: {e}")
    elif edge_bundling == 'hammer':
        print("4. Skipping edge-bundled plot (dataset too large for hammer bundling)")
    
    print(f"\n[OK] Connectivity plots saved to: {connectivity_dir}")
    return connectivity_dir


def create_umap_diagnostic_plots(mapper, df, output_dir):
    """
    Create UMAP diagnostic plots to assess embedding quality.
    
    Includes:
    1. PCA diagnostic: Uses PCA to preserve global structure and generate colors
    2. Vector Quantization (VQ) diagnostic: Uses VQ to generate colors
    3. Local Dimension diagnostic: Shows local dimensionality of data
    4. Neighborhood Preservation diagnostic: Shows Jaccard index of neighborhoods
    
    Parameters:
    -----------
    mapper : umap.UMAP
        Fitted UMAP mapper object
    df : pd.DataFrame
        DataFrame with the data (for reference)
    output_dir : Path or str
        Output directory for plots
    """
    output_dir = Path(output_dir)
    diagnostic_dir = output_dir / "umap_connectivity_diagnostics"
    diagnostic_dir.mkdir(parents=True, exist_ok=True)
    
    print("\n" + "="*80)
    print("CREATING UMAP DIAGNOSTIC PLOTS")
    print("="*80)
    print("Diagnostic plots assess embedding quality and reveal data structure")
    print(f"Total data points: {len(df)}")
    
    # Diagnostic 1: PCA-based diagnostic
    print("\n1. Creating PCA diagnostic plot...")
    print("   (Uses PCA to preserve global structure and generate RGB colors)")
    try:
        result = umap.plot.diagnostic(mapper, diagnostic_type='pca')
        # umap.plot.diagnostic returns either a figure or axes object
        import matplotlib.axes
        if isinstance(result, matplotlib.axes.Axes):
            ax = result
            fig = ax.get_figure()
        elif hasattr(result, 'axes'):
            fig = result
            ax = fig.axes[0] if len(fig.axes) > 0 else None
        else:
            fig = result
            ax = None
            
        if ax is not None:
            ax.set_title('UMAP Diagnostic: PCA-based Color Mapping\n' + 
                         'Smooth color transitions indicate good global structure preservation',
                         fontsize=FONT_SIZES['subtitle'], fontweight='bold', pad=20)
            ax.set_xlabel('UMAP 1', fontsize=FONT_SIZES['label'], fontweight='bold')
            ax.set_ylabel('UMAP 2', fontsize=FONT_SIZES['label'], fontweight='bold')
        
        # Add explanation text to the figure
        if hasattr(fig, 'text'):
            fig.text(0.5, 0.02, 
                    'Interpretation: Look for smooth color transitions between nearby clusters.\n' + 
                    'Misaligned colors suggest the embedding may have flipped clusters vertically/horizontally.',
                    ha='center', fontsize=FONT_SIZES['tick'], style='italic', wrap=True)
        
        plt.tight_layout(rect=[0, 0.05, 1, 1])
        plt.savefig(diagnostic_dir / "diagnostic_pca.png", dpi=300, bbox_inches='tight')
        plt.close()
        print("   [OK] Saved: diagnostic_pca.png")
    except Exception as e:
        print(f"   [FAIL] Error creating PCA diagnostic plot: {e}")
    
    # Diagnostic 2: Vector Quantization diagnostic
    print("2. Creating Vector Quantization (VQ) diagnostic plot...")
    print("   (Uses VQ to identify 3 representative centers)")
    try:
        result = umap.plot.diagnostic(mapper, diagnostic_type='vq')
        # umap.plot.diagnostic returns either a figure or axes object
        import matplotlib.axes
        if isinstance(result, matplotlib.axes.Axes):
            ax = result
            fig = ax.get_figure()
        elif hasattr(result, 'axes'):
            fig = result
            ax = fig.axes[0] if len(fig.axes) > 0 else None
        else:
            fig = result
            ax = None
            
        if ax is not None:
            ax.set_title('UMAP Diagnostic: Vector Quantization Color Mapping\n' + 
                         'Related colors should match between clusters for good embedding',
                         fontsize=FONT_SIZES['subtitle'], fontweight='bold', pad=20)
            ax.set_xlabel('UMAP 1', fontsize=FONT_SIZES['label'], fontweight='bold')
            ax.set_ylabel('UMAP 2', fontsize=FONT_SIZES['label'], fontweight='bold')
        
        # Add explanation text to the figure
        if hasattr(fig, 'text'):
            fig.text(0.5, 0.02,
                    'Interpretation: Colors represent distances to 3 VQ centers.\n' +
                    'Smooth transitions and matching colors between clusters indicate good structure preservation.',
                    ha='center', fontsize=FONT_SIZES['tick'], style='italic', wrap=True)
        
        plt.tight_layout(rect=[0, 0.05, 1, 1])
        plt.savefig(diagnostic_dir / "diagnostic_vq.png", dpi=300, bbox_inches='tight')
        plt.close()
        print("   [OK] Saved: diagnostic_vq.png")
    except Exception as e:
        print(f"   [FAIL] Error creating VQ diagnostic plot: {e}")
    
    # Diagnostic 3: Local Dimension diagnostic
    print("3. Creating Local Dimension diagnostic plot...")
    print("   (Shows local dimensionality of data around each point)")
    try:
        result = umap.plot.diagnostic(mapper, diagnostic_type='local_dim')
        # umap.plot.diagnostic returns either a figure or axes object
        import matplotlib.axes
        if isinstance(result, matplotlib.axes.Axes):
            ax = result
            fig = ax.get_figure()
        elif hasattr(result, 'axes'):
            fig = result
            ax = fig.axes[0] if len(fig.axes) > 0 else None
        else:
            fig = result
            ax = None
            
        if ax is not None:
            ax.set_title('UMAP Diagnostic: Local Dimension\n' + 
                         'Lower local dimension = easier to embed accurately (darker = lower)',
                         fontsize=FONT_SIZES['subtitle'], fontweight='bold', pad=20)
            ax.set_xlabel('UMAP 1', fontsize=FONT_SIZES['label'], fontweight='bold')
            ax.set_ylabel('UMAP 2', fontsize=FONT_SIZES['label'], fontweight='bold')
        
        # Add explanation text to the figure
        if hasattr(fig, 'text'):
            fig.text(0.5, 0.02,
                    'Interpretation: Dark regions have lower local dimension and should be embedded more accurately.\n' +
                    'Bright regions have high local dimension and may contain embedding compromises.',
                    ha='center', fontsize=FONT_SIZES['tick'], style='italic', wrap=True)
        
        plt.tight_layout(rect=[0, 0.05, 1, 1])
        plt.savefig(diagnostic_dir / "diagnostic_local_dim.png", dpi=300, bbox_inches='tight')
        plt.close()
        print("   [OK] Saved: diagnostic_local_dim.png")
    except Exception as e:
        print(f"   [FAIL] Error creating Local Dimension diagnostic plot: {e}")
    
    # Diagnostic 4: Neighborhood Preservation diagnostic
    print("4. Creating Neighborhood Preservation diagnostic plot...")
    print("   (Shows Jaccard index of neighborhoods - how well local structure is preserved)")
    try:
        result = umap.plot.diagnostic(mapper, diagnostic_type='neighborhood')
        # umap.plot.diagnostic returns either a figure or axes object
        import matplotlib.axes
        if isinstance(result, matplotlib.axes.Axes):
            ax = result
            fig = ax.get_figure()
        elif hasattr(result, 'axes'):
            fig = result
            ax = fig.axes[0] if len(fig.axes) > 0 else None
        else:
            fig = result
            ax = None
            
        if ax is not None:
            ax.set_title('UMAP Diagnostic: Local Neighborhood Preservation (Jaccard Index)\n' + 
                         'Higher Jaccard = better neighborhood preservation (brighter = better)',
                         fontsize=FONT_SIZES['subtitle'], fontweight='bold', pad=20)
            ax.set_xlabel('UMAP 1', fontsize=FONT_SIZES['label'], fontweight='bold')
            ax.set_xlabel('UMAP 1', fontsize=FONT_SIZES['label'], fontweight='bold')
        ax.set_ylabel('UMAP 2', fontsize=FONT_SIZES['label'], fontweight='bold')
        
        # Add explanation text to the figure
        if hasattr(fig, 'text'):
            fig.text(0.5, 0.02,
                    'Interpretation: Bright regions have better neighborhood preservation (trustworthy).\n' +
                    'Dark regions may have compromised local structure (particularly cluster centers with high local dimension).',
                    ha='center', fontsize=FONT_SIZES['tick'], style='italic', wrap=True)
        
        plt.tight_layout(rect=[0, 0.05, 1, 1])
        plt.savefig(diagnostic_dir / "diagnostic_neighborhood.png", dpi=300, bbox_inches='tight')
        plt.close()
        print("   [OK] Saved: diagnostic_neighborhood.png")
    except Exception as e:
        print(f"   [FAIL] Error creating Neighborhood Preservation diagnostic plot: {e}")
    
    print(f"\n[OK] Diagnostic plots saved to: {diagnostic_dir}")
    print("\nDiagnostic Interpretation Guide:")
    print("  • PCA & VQ: Smooth color transitions indicate good global structure preservation")
    print("  • Local Dimension: Dark areas = easier to embed; Bright areas = embedding compromises needed")
    print("  • Neighborhood Preservation: Bright areas = trustworthy embedding; Dark areas = possible local distortions")
    
    return diagnostic_dir


def run_treatment_comparison_analysis(
    analysis_folder=None,
    output_folder=None,
    run_umap_sweep=False, 
    run_mutation_stats=False, 
    scaling_method='standard',
    # Toggle parameters for plot generation (new publication-quality plots enabled by default)
    create_umap_tsne_plots=True,
    create_cluster_analysis=False,
    create_metric_colored_plots=False,
    create_treatment_histograms=False,
    create_individual_histograms=False,
    create_per_patient_histograms=True,  # NEW: Publication-quality overlaid histograms
    create_treatment_barplots=False,
    create_grouped_barplots=False,
    create_mutation_barplots=False
):
    """
    Main function to run the complete treatment comparison analysis.
    
    Parameters:
    -----------
    analysis_folder : str, optional
        Path to the analysis folder containing patient data. If None, uses default Vada path.
    output_folder : str, optional
        Path to the output folder for results. If None, uses default path based on analysis_folder.
    run_umap_sweep : bool
        Whether to run exhaustive UMAP parameter sweep
    run_mutation_stats : bool
        Whether to compute mutation statistics
    scaling_method : str
        Scaling method for features ('standard', 'quantile', 'robust', 'custom')
    create_umap_tsne_plots : bool
        Create UMAP and t-SNE visualizations (includes publication-quality plots)
    create_cluster_analysis : bool
        Cluster UMAP data and analyze differences between clusters
    create_metric_colored_plots : bool
        Create metric-colored UMAP and t-SNE visualizations
    create_treatment_histograms : bool
        Create treatment comparison histograms
    create_individual_histograms : bool
        Create individual metric histograms (one per metric)
    create_per_patient_histograms : bool
        Create per-patient overlaid histograms (NEW: publication quality)
    create_treatment_barplots : bool
        Create treatment comparison bar plots
    create_grouped_barplots : bool
        Create grouped bar plots for variable metrics
    create_mutation_barplots : bool
        Create mutation metric bar plots
    """
    print("="*80)
    print("TREATMENT COMPARISON ANALYSIS")
    print("="*80)
    
    # Configuration - Update these paths as needed
    if analysis_folder is None:
        ANALYSIS_FOLDER = str(leukemia_split_results() / 'Vada')
    else:
        ANALYSIS_FOLDER = analysis_folder

    if output_folder is None:
        # Create output folder: output_treatment/[receptor]
        receptor_name = Path(ANALYSIS_FOLDER).name
        OUTPUT_FOLDER = str(output_treatment() / receptor_name)
    else:
        OUTPUT_FOLDER = output_folder
    
    # Create output directory
    output_path = Path(OUTPUT_FOLDER)
    output_path.mkdir(parents=True, exist_ok=True)
    
    print(f"Analysis folder: {ANALYSIS_FOLDER}")
    print(f"Output folder: {OUTPUT_FOLDER}")
    
    # Check if data is already cached and analysis folder hasn't changed
    global _CACHED_PATIENT_DATA, _CACHED_DATAFRAME, _CACHED_FEATURE_COLS, _CACHE_ANALYSIS_FOLDER
    
    if (_CACHED_PATIENT_DATA is not None and 
        _CACHED_DATAFRAME is not None and 
        _CACHED_FEATURE_COLS is not None and
        _CACHE_ANALYSIS_FOLDER == ANALYSIS_FOLDER):
        print("\n" + "="*60)
        print("USING CACHED DATA (data already loaded)")
        print("="*60)
        print("To reload data from files, call: clear_data_cache()")
        
        patient_data = _CACHED_PATIENT_DATA
        df = _CACHED_DATAFRAME
        feature_cols = _CACHED_FEATURE_COLS
    else:
        print("\n" + "="*60)
        print("LOADING DATA FROM FILES")
        print("="*60)
        
        # First, debug the file structure to understand how to extract patient IDs
        debug_file_structure(ANALYSIS_FOLDER)
        
        # Load patient data
        patient_data = load_patient_data(ANALYSIS_FOLDER)
        if not patient_data:
            print("No patient data loaded. Exiting.")
            return False
        
        # Create combined DataFrame
        df = create_combined_dataframe(patient_data)
        
        # Get feature columns
        feature_cols = get_feature_columns(df)
        
        # Cache the loaded data
        _CACHED_PATIENT_DATA = patient_data
        _CACHED_DATAFRAME = df.copy()  # Make a copy to avoid modification issues
        _CACHED_FEATURE_COLS = feature_cols.copy()
        _CACHE_ANALYSIS_FOLDER = ANALYSIS_FOLDER
        
        print(f"[OK] Data cached for future runs (use clear_data_cache() to reload)")
    
    # Continue with analysis using loaded/cached data
    if not feature_cols:
        print("No valid feature columns found. Exiting.")
        return False

    # Save the combined data
    df.to_csv(output_path / "combined_patient_data.csv", index=False)
    print(f"Combined patient data saved: {len(df)} ROIs")
    
    # ========================================================================
    # ONLY CREATE UMAP CONNECTIVITY AND DIAGNOSTIC PLOTS
    # ========================================================================
    # All other plots are turned OFF (set to False)
    
    if create_umap_tsne_plots:
        try:
            print("\n" + "="*80)
            print("CREATING CONNECTIVITY AND DIAGNOSTIC PLOTS ONLY")
            print("="*80)
            create_umap_tsne_visualizations(df, feature_cols, output_path)
        except Exception as e:
            print(f"[Error] Failed to create connectivity and diagnostic plots: {e}")
            import traceback
            traceback.print_exc()
            return False
    else:
        print("\n[Info] create_umap_tsne_plots is False - skipping connectivity and diagnostic plots")
    
    
    # Grouped bar plots for top variable metrics between patients
    if create_grouped_barplots:
        try:
            print("\nCreating grouped bar plots for top variable metrics between patients...")
            create_grouped_barplots_top_variable_metrics(df, feature_cols, output_dir=output_path / "grouped_barplots_top_variable")
        except Exception as e:
            print(f"[Warning] Could not create grouped bar plots for top variable metrics: {e}")
    
    # Optionally compute mutation statistics (tracks per ROI, histograms)
    if run_mutation_stats:
        try:
            print("\nComputing mutation statistics and histograms...")
            compute_mutation_statistics(df, output_path)
        except Exception as e:
            print(f"[Warning] compute_mutation_statistics failed: {e}")

    # Print mutation clustering summary
    patient_mutations, mutation_profiles = print_mutation_clustering_summary(df)
    
    # Print leukemia subtype classification summary
    patient_subtypes = print_leukemia_subtype_summary(df)
    
    # Create mutation metric barplots
    if create_mutation_barplots:
        try:
            print("\nCreating mutation metric barplots for ALL metrics...")
            mutation_barplots_dir = output_path / "mutation_metric_barplots"
            create_mutation_metric_barplots(df, feature_cols, output_dir=str(mutation_barplots_dir), top_n=None)
        except Exception as e:
            print(f"[Warning] create_mutation_metric_barplots failed: {e}")
    
    # Cluster UMAP data and analyze differences between clusters
    if create_cluster_analysis:
        cluster_umap_and_analyze_differences(df, feature_cols, output_path, n_clusters=5)

    # Optionally run an exhaustive UMAP parameter sweep (separate folder)
    if run_umap_sweep:
        try:
            print("\nRunning UMAP parameter sweep (this may take a while)...")
            sweep_umap_parameters(df, feature_cols, output_path)
        except Exception as e:
            print(f"[Warning] sweep_umap_parameters failed: {e}")
    
    # Create metric-colored UMAP and t-SNE visualizations
    if create_metric_colored_plots:
        create_metric_colored_umap_tsne(df, feature_cols, output_path, n_metrics=None)  # Use ALL metrics
    
    # Create treatment comparison histograms
    if create_treatment_histograms:
        create_treatment_comparison_histograms(df, feature_cols, output_path)
    
    # Create individual metric histograms
    if create_individual_histograms:
        create_individual_metric_histograms(df, feature_cols, output_path)
    
    # Create per-patient overlaid histograms (publication quality) - NEW!
    if create_per_patient_histograms:
        create_per_patient_overlaid_histograms(df, feature_cols, output_path)
    
    # Create treatment comparison bar plots
    if create_treatment_barplots:
        create_treatment_comparison_bar_plots(df, feature_cols, output_path, n_metrics=None)  # Use ALL metrics
    
    # Analyze within-group homogeneity (are pre-treatment patients similar? post-treatment similar?)
    homogeneity_results = analyze_within_group_homogeneity(df, feature_cols, output_path)
    
    # Perform group-level treatment analysis (ALL pre vs ALL post)
    group_results = analyze_group_level_treatment_effects(df, feature_cols, output_path)
    
    # Find biggest significance differences between treatment pairs
    actual_pairs = [(pre, post) for pre, post in TREATMENT_PAIRS.items() 
                   if pre in df['patient_id'].values and post in df['patient_id'].values]
    
    if actual_pairs:
        print(f"\nAnalyzing treatment pairs: {actual_pairs}")
        significance_results = find_biggest_significance_differences(df, feature_cols, output_path, actual_pairs)
        
        # Analyze metric groups for biological insights
        group_analysis_results = analyze_metric_groups_treatment_effects(df, feature_cols, output_path, actual_pairs)
    else:
        print("\nNo valid treatment pairs found in data. Running overall comparison only.")
        significance_results = find_biggest_significance_differences(df, feature_cols, output_path)
        
        # Analyze metric groups for biological insights (overall comparison)
        group_analysis_results = analyze_metric_groups_treatment_effects(df, feature_cols, output_path)
    
    # Create leukemia subtype analysis summary
    print("\n" + "="*80)
    print("LEUKEMIA SUBTYPE ANALYSIS OVERVIEW")
    print("="*80)
    print("Key findings for specialized leukemia subtypes:")
    print("- AML with myelodysplasia-related changes (AML-MRC)")
    print("- Mixed phenotype acute leukemia (MPAL)")
    print("- Other classified subtypes and unknown cases")
    
    # Quick subtype statistics
    subtype_stats = {}
    for subtype in ALL_LEUKEMIA_SUBTYPES:
        if f'is_{subtype}' in df.columns:
            n_rois = df[f'is_{subtype}'].sum()
            if n_rois > 0:
                patients_with_subtype = df[df[f'is_{subtype}'] == True]['patient_id'].unique()
                subtype_stats[subtype] = {
                    'n_patients': len(patients_with_subtype),
                    'n_rois': n_rois,
                    'patients': list(patients_with_subtype)
                }
    
    for subtype, stats in subtype_stats.items():
        print(f"  {subtype}: {stats['n_patients']} patients ({', '.join(stats['patients'])}), {stats['n_rois']} ROIs")
        if subtype == 'AML-MRC':
            print(f"    -> This is a key subtype showing myelodysplasia-related changes")
        elif subtype == 'MPAL':
            print(f"    -> Rare mixed phenotype leukemia with both AML and ALL features")
        elif subtype == 'Unknown':
            print(f"    -> Requires further classification or represents unclassified cases")
    
    # Check for key subtypes
    key_findings = []
    if 'AML-MRC' in subtype_stats:
        key_findings.append("AML-MRC data available for myelodysplasia analysis")
    if 'MPAL' in subtype_stats:
        key_findings.append("MPAL data available for mixed phenotype analysis")
    if 'Unknown' in subtype_stats:
        key_findings.append(f"Unknown subtlets sweep even more parameters. maybe also add some very high/low values to test the limitsypes present - may need reclassification")
    
    if key_findings:
        print(f"\n[OK] Key findings:")
        for finding in key_findings:
            print(f"  - {finding}")
    else:
        print(f"\n! No key subtypes found - consider updating PATIENT_LEUKEMIA_SUBTYPES")
    
    print("\nVisualizations created:")
    print("  - UMAP/t-SNE plots colored by leukemia subtypes")
    print("  - Individual subtype highlight plots (including AML-MRC and MPAL)")
    print("  - Combined view showing all subtypes simultaneously")
    
    # Print summary
    print("\n" + "="*80)
    print("ANALYSIS COMPLETED SUCCESSFULLY!")
    print("="*80)
    print(f"Results saved to: {OUTPUT_FOLDER}")
    print(f"Processed {len(df)} ROIs from {len(patient_data)} patients")
    
    # Print patient summary
    print("\nPatient Summary:")
    for patient_id in sort_patients_by_config_order(df['patient_id'].unique()):
        patient_rois = df[df['patient_id'] == patient_id]
        status = patient_rois.iloc[0]['treatment_status']
        mutations = patient_rois.iloc[0]['mutations']
        cell_types = patient_rois.iloc[0]['cell_types']
        print(f"  {patient_id} ({status}): {len(patient_rois)} ROIs, mutations: {mutations}, cells: {cell_types}")
    
    return True

def run_treatment_comparison_analysis_with_tracks(
    analysis_folder=None,
    output_folder=None,
    run_umap_sweep=False, 
    run_mutation_stats=False, 
    scaling_method='standard',
    # Toggle parameters for plot generation (new publication-quality plots enabled by default)
    create_umap_tsne_plots=True,
    create_cluster_analysis=False,
    create_metric_colored_plots=False,
    create_treatment_histograms=False,
    create_individual_histograms=False,
    create_per_patient_histograms=True,  # NEW: Publication-quality overlaid histograms
    create_treatment_barplots=False,
    create_grouped_barplots=False,
    create_mutation_barplots=False
):
    """
    Main function to run the complete treatment comparison analysis including track counts.
    
    Parameters:
    -----------
    analysis_folder : str, optional
        Path to the analysis folder containing patient data. If None, uses default Vada path.
    output_folder : str, optional
        Path to the output folder for results. If None, uses default path based on analysis_folder.
    run_umap_sweep : bool
        Whether to run exhaustive UMAP parameter sweep
    run_mutation_stats : bool
        Whether to compute mutation statistics
    scaling_method : str
        Scaling method for features ('standard', 'quantile', 'robust', 'custom')
    create_umap_tsne_plots : bool
        Create UMAP and t-SNE visualizations (includes publication-quality plots)
    create_cluster_analysis : bool
        Cluster UMAP data and analyze differences between clusters
    create_metric_colored_plots : bool
        Create metric-colored UMAP and t-SNE visualizations
    create_treatment_histograms : bool
        Create treatment comparison histograms
    create_individual_histograms : bool
        Create individual metric histograms (one per metric)
    create_per_patient_histograms : bool
        Create per-patient overlaid histograms (NEW: publication quality)
    create_treatment_barplots : bool
        Create treatment comparison bar plots
    create_grouped_barplots : bool
        Create grouped bar plots for variable metrics
    create_mutation_barplots : bool
        Create mutation metric bar plots
    """
    print("="*80)
    print("TREATMENT COMPARISON ANALYSIS (WITH TRACK COUNTS)")
    print("="*80)
    
    # Configuration - Update these paths as needed
    if analysis_folder is None:
        ANALYSIS_FOLDER = str(leukemia_split_results() / 'Vada')
    else:
        ANALYSIS_FOLDER = analysis_folder

    if output_folder is None:
        # Create output folder: output_treatment/treatment_with_tracks/[receptor]
        receptor_name = Path(ANALYSIS_FOLDER).name
        OUTPUT_FOLDER = str(output_treatment() / 'treatment_with_tracks' / receptor_name)
    else:
        OUTPUT_FOLDER = output_folder
    
    # Create output directory
    output_path = Path(OUTPUT_FOLDER)
    output_path.mkdir(parents=True, exist_ok=True)
    
    print(f"Analysis folder: {ANALYSIS_FOLDER}")
    print(f"Output folder: {OUTPUT_FOLDER}")
    
    # Check if data is already cached and analysis folder hasn't changed
    global _CACHED_PATIENT_DATA, _CACHED_DATAFRAME, _CACHED_FEATURE_COLS, _CACHE_ANALYSIS_FOLDER
    
    if (_CACHED_PATIENT_DATA is not None and 
        _CACHED_DATAFRAME is not None and 
        _CACHED_FEATURE_COLS is not None and
        _CACHE_ANALYSIS_FOLDER == ANALYSIS_FOLDER):
        print("\n" + "="*60)
        print("USING CACHED DATA (data already loaded)")
        print("="*60)
        print("To reload data from files, call: clear_data_cache()")
        
        patient_data = _CACHED_PATIENT_DATA
        df = _CACHED_DATAFRAME
        # Get feature columns including n_tracks
        feature_cols = get_feature_columns(df, include_n_tracks=True)
    else:
        print("\n" + "="*60)
        print("LOADING DATA FROM FILES")
        print("="*60)
        
        # First, debug the file structure to understand how to extract patient IDs
        debug_file_structure(ANALYSIS_FOLDER)
        
        # Load patient data
        patient_data = load_patient_data(ANALYSIS_FOLDER)
        if not patient_data:
            print("No patient data loaded. Exiting.")
            return False
        
        # Create combined DataFrame
        df = create_combined_dataframe(patient_data)
        
        # Get feature columns including n_tracks
        feature_cols = get_feature_columns(df, include_n_tracks=True)
        
        # Cache the loaded data
        _CACHED_PATIENT_DATA = patient_data
        _CACHED_DATAFRAME = df.copy()  # Make a copy to avoid modification issues
        _CACHED_FEATURE_COLS = feature_cols.copy()
        _CACHE_ANALYSIS_FOLDER = ANALYSIS_FOLDER
        
        print(f"[OK] Data cached for future runs (use clear_data_cache() to reload)")
    
    # Continue with analysis using loaded/cached data
    if not feature_cols:
        print("No valid feature columns found. Exiting.")
        return False

    # --- Grouped bar plots for top variable metrics between patients ---
    if create_grouped_barplots:
        try:
            print("\nCreating grouped bar plots for top variable metrics between patients...")
            create_grouped_barplots_top_variable_metrics(df, feature_cols, output_dir=output_path / "grouped_barplots_top_variable")
        except Exception as e:
            print(f"[Warning] Could not create grouped bar plots for top variable metrics: {e}")

        # Additionally create grouped bar plots comparing pre vs post patients
        try:
            print("\nCreating grouped bar plots comparing pre-treatment (a) and post-treatment (b) patients...")
            create_grouped_barplots_pre_post_patients(df, feature_cols, output_dir=output_path / "grouped_barplots_pre_post")
        except Exception as e:
            print(f"[Warning] Could not create pre/post grouped bar plots: {e}")

    # Save the combined data
    df.to_csv(output_path / "combined_patient_data.csv", index=False)
    print(f"Combined patient data saved: {len(df)} ROIs")
    
    # Optionally compute mutation statistics (tracks per ROI, histograms)
    if run_mutation_stats:
        try:
            print("\nComputing mutation statistics and histograms...")
            compute_mutation_statistics(df, output_path)
        except Exception as e:
            print(f"[Warning] compute_mutation_statistics failed: {e}")

    # Print mutation clustering summary
    patient_mutations, mutation_profiles = print_mutation_clustering_summary(df)
    
    # Print leukemia subtype classification summary
    patient_subtypes = print_leukemia_subtype_summary(df)
    
    # Create mutation metric barplots
    if create_mutation_barplots:
        try:
            print("\nCreating mutation metric barplots for ALL metrics...")
            mutation_barplots_dir = output_path / "mutation_metric_barplots"
            create_mutation_metric_barplots(df, feature_cols, output_dir=str(mutation_barplots_dir), top_n=None)
        except Exception as e:
            print(f"[Warning] create_mutation_metric_barplots failed: {e}")
    
    # Create UMAP and t-SNE visualizations (includes publication-quality plots)
    if create_umap_tsne_plots:
        create_umap_tsne_visualizations(df, feature_cols, output_path, scaling_method)
    
    # Cluster UMAP data and analyze differences between clusters
    if create_cluster_analysis:
        cluster_umap_and_analyze_differences(df, feature_cols, output_path, n_clusters=5, scaling_method=scaling_method)

    # Optionally run an exhaustive UMAP parameter sweep (separate folder)
    if run_umap_sweep:
        try:
            print("\nRunning UMAP parameter sweep (this may take a while)...")
            sweep_umap_parameters(df, feature_cols, output_path)
        except Exception as e:
            print(f"[Warning] sweep_umap_parameters failed: {e}")
    
    # Create metric-colored UMAP and t-SNE visualizations
    if create_metric_colored_plots:
        create_metric_colored_umap_tsne(df, feature_cols, output_path, n_metrics=None, scaling_method=scaling_method)  # Use ALL metrics
    
    # Create treatment comparison histograms
    if create_treatment_histograms:
        create_treatment_comparison_histograms(df, feature_cols, output_path)
    
    # Create individual metric histograms
    if create_individual_histograms:
        create_individual_metric_histograms(df, feature_cols, output_path)
    
    # Create per-patient overlaid histograms (publication quality) - NEW!
    if create_per_patient_histograms:
        create_per_patient_overlaid_histograms(df, feature_cols, output_path)
    
    # Create treatment comparison bar plots
    if create_treatment_barplots:
        create_treatment_comparison_bar_plots(df, feature_cols, output_path, n_metrics=None)  # Use ALL metrics
    
    # Analyze within-group homogeneity (are pre-treatment patients similar? post-treatment similar?)
    homogeneity_results = analyze_within_group_homogeneity(df, feature_cols, output_path)
    
    # Perform group-level treatment analysis (ALL pre vs ALL post)
    group_results = analyze_group_level_treatment_effects(df, feature_cols, output_path)
    
    # Find biggest significance differences between treatment pairs
    actual_pairs = [(pre, post) for pre, post in TREATMENT_PAIRS.items() 
                   if pre in df['patient_id'].values and post in df['patient_id'].values]
    
    if actual_pairs:
        print(f"\nAnalyzing treatment pairs: {actual_pairs}")
        significance_results = find_biggest_significance_differences(df, feature_cols, output_path, actual_pairs)
        
        # Analyze metric groups for biological insights
        group_analysis_results = analyze_metric_groups_treatment_effects(df, feature_cols, output_path, actual_pairs)
    else:
        print("\nNo valid treatment pairs found in data. Running overall comparison only.")
        significance_results = find_biggest_significance_differences(df, feature_cols, output_path)
        
        # Analyze metric groups for biological insights (overall comparison)
        group_analysis_results = analyze_metric_groups_treatment_effects(df, feature_cols, output_path)
    
    # Create leukemia subtype analysis summary
    print("\n" + "="*80)
    print("LEUKEMIA SUBTYPE ANALYSIS OVERVIEW")
    print("="*80)
    print("Key findings for specialized leukemia subtypes:")
    print("- AML with myelodysplasia-related changes (AML-MRC)")
    print("- Mixed phenotype acute leukemia (MPAL)")
    print("- Other classified subtypes and unknown cases")
    
    # Quick subtype statistics
    subtype_stats = {}
    for subtype in ALL_LEUKEMIA_SUBTYPES:
        if f'is_{subtype}' in df.columns:
            n_rois = df[f'is_{subtype}'].sum()
            if n_rois > 0:
                patients_with_subtype = df[df[f'is_{subtype}'] == True]['patient_id'].unique()
                subtype_stats[subtype] = {
                    'n_patients': len(patients_with_subtype),
                    'n_rois': n_rois,
                    'patients': list(patients_with_subtype)
                }
    
    for subtype, stats in subtype_stats.items():
        print(f"  {subtype}: {stats['n_patients']} patients ({', '.join(stats['patients'])}), {stats['n_rois']} ROIs")
        if subtype == 'AML-MRC':
            print(f"    -> This is a key subtype showing myelodysplasia-related changes")
        elif subtype == 'MPAL':
            print(f"    -> Rare mixed phenotype leukemia with both AML and ALL features")
        elif subtype == 'Unknown':
            print(f"    -> Requires further classification or represents unclassified cases")
    
    # Check for key subtypes
    key_findings = []
    if 'AML-MRC' in subtype_stats:
        key_findings.append("AML-MRC data available for myelodysplasia analysis")
    if 'MPAL' in subtype_stats:
        key_findings.append("MPAL data available for mixed phenotype analysis")
    if 'Unknown' in subtype_stats:
        key_findings.append(f"Unknown subtypes present - may need reclassification")
    
    if key_findings:
        print(f"\n[OK] Key findings:")
        for finding in key_findings:
            print(f"  - {finding}")
    else:
        print(f"\n! No key subtypes found - consider updating PATIENT_LEUKEMIA_SUBTYPES")
    
    print("\nVisualizations created:")
    print("  - UMAP/t-SNE plots colored by leukemia subtypes")
    print("  - Individual subtype highlight plots (including AML-MRC and MPAL)")
    print("  - Combined view showing all subtypes simultaneously")
    
    # Print summary
    print("\n" + "="*80)
    print("ANALYSIS COMPLETED SUCCESSFULLY!")
    print("="*80)
    print(f"Results saved to: {OUTPUT_FOLDER}")
    print(f"Processed {len(df)} ROIs from {len(patient_data)} patients")
    
    # Print patient summary
    print("\nPatient Summary:")
    for patient_id in sort_patients_by_config_order(df['patient_id'].unique()):
        patient_rois = df[df['patient_id'] == patient_id]
        status = patient_rois.iloc[0]['treatment_status']
        mutations = patient_rois.iloc[0]['mutations']
        cell_types = patient_rois.iloc[0]['cell_types']
        print(f"  {patient_id} ({status}): {len(patient_rois)} ROIs, mutations: {mutations}, cells: {cell_types}")
    
    return True

# NOTE: clear_data_cache is already defined above and is a wrapper for utils.clear_cache()
# Removed duplicate definition

def rerun_analysis():
    """Convenience function to rerun analysis with current cache"""
    return run_treatment_comparison_analysis()

def rerun_analysis_with_tracks():
    """Convenience function to rerun analysis with tracks with current cache"""
    return run_treatment_comparison_analysis_with_tracks()

def run_significance_analysis_only():
    """
    Run only the significance analysis to find the biggest differences.
    This is faster if you just want the statistical results.
    """
    print("="*80)
    print("TREATMENT COMPARISON - SIGNIFICANCE ANALYSIS ONLY")
    print("="*80)
    
    # Check if data is cached
    global _CACHED_PATIENT_DATA, _CACHED_DATAFRAME, _CACHED_FEATURE_COLS, _CACHE_ANALYSIS_FOLDER
    
    if (_CACHED_PATIENT_DATA is not None and 
        _CACHED_DATAFRAME is not None and 
        _CACHED_FEATURE_COLS is not None):
        print("Using cached data...")
        df = _CACHED_DATAFRAME.copy()
        feature_cols = _CACHED_FEATURE_COLS.copy()
        
        # Output path
        output_path = output_treatment()
        output_path.mkdir(parents=True, exist_ok=True)
        
        # Find treatment pairs in the data
        actual_pairs = [(pre, post) for pre, post in TREATMENT_PAIRS.items() 
                       if pre in df['patient_id'].values and post in df['patient_id'].values]
        
        if actual_pairs:
            print(f"Analyzing treatment pairs: {actual_pairs}")
            significance_results = find_biggest_significance_differences(df, feature_cols, output_path, actual_pairs)
        else:
            print("No valid treatment pairs found in data. Running overall comparison only.")
            significance_results = find_biggest_significance_differences(df, feature_cols, output_path)
        
        return significance_results
    else:
        print("No cached data found. Running full analysis first...")
        return run_treatment_comparison_analysis()

def run_significance_analysis_only_with_tracks():
    """
    Run only the significance analysis to find the biggest differences (including track counts).
    This is faster if you just want the statistical results.
    """
    print("="*80)
    print("TREATMENT COMPARISON - SIGNIFICANCE ANALYSIS ONLY (WITH TRACKS)")
    print("="*80)
    
    # Check if data is cached
    global _CACHED_PATIENT_DATA, _CACHED_DATAFRAME, _CACHED_FEATURE_COLS, _CACHE_ANALYSIS_FOLDER
    
    if (_CACHED_PATIENT_DATA is not None and 
        _CACHED_DATAFRAME is not None and 
        _CACHED_FEATURE_COLS is not None):
        print("Using cached data...")
        df = _CACHED_DATAFRAME.copy()
        feature_cols = get_feature_columns(df, include_n_tracks=True)
        
        # Output path
        output_path = output_treatment() / 'treatment_with_tracks'
        output_path.mkdir(parents=True, exist_ok=True)
        
        # Find treatment pairs in the data
        actual_pairs = [(pre, post) for pre, post in TREATMENT_PAIRS.items() 
                       if pre in df['patient_id'].values and post in df['patient_id'].values]
        
        if actual_pairs:
            print(f"Analyzing treatment pairs: {actual_pairs}")
            significance_results = find_biggest_significance_differences(df, feature_cols, output_path, actual_pairs)
        else:
            print("No valid treatment pairs found in data. Running overall comparison only.")
            significance_results = find_biggest_significance_differences(df, feature_cols, output_path)
        
        return significance_results
    else:
        print("No cached data found. Running full analysis first...")
        return run_treatment_comparison_analysis_with_tracks()

# ============================================================================
# MULTI-RECEPTOR STITCHED FINGERPRINT ANALYSIS
# ============================================================================

def analyze_multi_receptor_stitched_fingerprints(
    analysis_folder,
    output_folder,
    receptors=['FLT', 'Tala', 'TIM', 'Vada'],
    n_samples_per_receptor=50,
    n_iterations=10,
    feature_cols=None,
    scaling_method='standard'
):
    """
    Analyze multiple receptors together by creating stitched fingerprints.
    
    For each patient, randomly samples N cells from each receptor (if available),
    combines their mean/median/std metrics to create a multi-receptor fingerprint,
    and repeats this process N times to assess robustness.
    
    Parameters:
    -----------
    analysis_folder : str or Path
        Path to the analysis folder containing CSV files
    output_folder : str or Path
        Path to output folder for results
    receptors : list
        List of receptor names to include
    n_samples_per_receptor : int
        Number of cells to sample from each receptor (default: 50)
    n_iterations : int
        Number of random sampling iterations to perform
    feature_cols : list, optional
        List of feature columns to use. If None, uses FP_NAMES columns.
    scaling_method : str
        Scaling method for UMAP ('standard', 'robust', 'quantile')
        
    Returns:
    --------
    dict : Dictionary containing results and metadata
    """
    import json


# ============================================================================
# PATIENT vs CELL LINE COMPARISON
# ============================================================================

def compare_patient_vs_cellline(
    patient_data_path,
    cellline_data_path,
    output_folder=None,
    receptors=['FLT', 'Tala', 'TIM', 'Vada'],
    feature_cols=None,
    scaling_method='standard',
    use_cache=True
):
    """
    Compare patient data with cell line data using UMAP/t-SNE visualization.
    
    Creates side-by-side UMAP and t-SNE plots showing how patient and cell line
    samples cluster and separate in the feature space.
    
    Parameters:
    -----------
    patient_data_path : str or Path
        Path to patient data folder (e.g., Leukemia_split)
    cellline_data_path : str or Path
        Path to cell line data folder (e.g., cell_lines_split)
    output_folder : str or Path, optional
        Output folder for results. If None, creates in patient_data_path
    receptors : list, optional
        List of receptors to include in analysis
    feature_cols : list, optional
        Feature columns to use. If None, uses FP_NAMES
    scaling_method : str, optional
        Scaling method ('standard', 'robust', 'quantile')
    use_cache : bool, optional
        If True and cache file exists, load cached data instead of reloading
        
    Returns:
    --------
    dict : Dictionary with results including UMAP/t-SNE data and cached data
    """
    
    print("\n" + "="*100)
    print("COMPARING PATIENT vs CELL LINE DATA")
    print("="*100)
    
    patient_path = Path(patient_data_path)
    cellline_path = Path(cellline_data_path)
    
    if output_folder is None:
        # Create output folder: Results/Leukemia_split/leukemia_analysis/patient_vs_cellline/[receptor]
        receptor_name = patient_path.name
        base_path = patient_path.parent.parent  # Go up to Leukemia_split
        output_folder = base_path / "leukemia_analysis" / "patient_vs_cellline" / receptor_name
    else:
        output_folder = Path(output_folder)
    
    output_folder.mkdir(parents=True, exist_ok=True)
    
    # =========================================================================
    # CHECK FOR CACHED DATA
    # =========================================================================
    cache_file = output_folder / "patient_vs_cellline_data_cache.pkl"
    
    if use_cache and cache_file.exists():
        print("\nLoading cached data from previous run...")
        try:
            import pickle
            with open(cache_file, 'rb') as f:
                cached_data = pickle.load(f)
            print(f"[OK] Successfully loaded cached data")
            print(f"  - Patient samples: {len(cached_data['patient_data_list'])}")
            print(f"  - Cell line samples: {len(cached_data['cellline_data_list'])}")
            
            # Use cached data
            patient_data_list = cached_data['patient_data_list']
            patient_labels = cached_data['patient_labels']
            patient_colors = cached_data['patient_colors']
            cellline_data_list = cached_data['cellline_data_list']
            cellline_labels = cached_data['cellline_labels']
            cellline_colors = cached_data['cellline_colors']
            receptors_used = cached_data['receptors']
            skip_first_n = cached_data['skip_first_n']
            
            # Extract unique patient and cell line IDs from labels for legend
            patient_ids_unique = []
            cellline_ids_unique = []
            for label in patient_labels:
                # Extract patient ID from label (format: "Patient XXX\n(RECEPTOR)")
                parts = label.split('\n')
                if parts:
                    patient_id = parts[0].replace('Patient ', '')
                    if patient_id not in patient_ids_unique:
                        patient_ids_unique.append(patient_id)
            for label in cellline_labels:
                # Extract cell line ID from label
                parts = label.split('\n')
                if parts:
                    cellline_id = parts[0]
                    if cellline_id not in cellline_ids_unique:
                        cellline_ids_unique.append(cellline_id)
            
            # Reconstruct color maps from unique IDs and cached colors
            # Match unique IDs with their first occurrence color in the lists
            patient_color_map = {}
            for i, label in enumerate(patient_labels):
                parts = label.split('\n')
                if parts:
                    patient_id = parts[0].replace('Patient ', '')
                    if patient_id not in patient_color_map:
                        patient_color_map[patient_id] = patient_colors[i]
            
            cellline_color_map = {}
            for i, label in enumerate(cellline_labels):
                parts = label.split('\n')
                if parts:
                    cellline_id = parts[0]
                    if cellline_id not in cellline_color_map:
                        cellline_color_map[cellline_id] = cellline_colors[i]
            
            print(f"  [OK] Loaded {len(patient_data_list)} patient samples")
            print(f"    Unique patients: {len(patient_ids_unique)}")
            print(f"  [OK] Loaded {len(cellline_data_list)} cell line samples")
            print(f"    Unique cell lines: {len(cellline_ids_unique)}")
            
        except Exception as e:
            print(f"  ⚠ Failed to load cache: {e}")
            print("  Proceeding with fresh data loading...")
            use_cache = False
    else:
        use_cache = False
    
    if not use_cache:
        # =========================================================================
        # STEP 1: Load patient data
        # =========================================================================
        print("\nSTEP 1: Loading patient data...")
        
        skip_first_n = 5  # Skip first 5 columns as per user request
        receptors_used = receptors
        
        patient_data_list = []
        patient_labels = []
        patient_colors = []  # Track individual patient for coloring
        
        # Create color palette for patients
        patient_ids_unique = []
        for receptor in receptors_used:
            receptor_path = patient_path / receptor
            if not receptor_path.exists():
                continue
            for patient_folder in receptor_path.iterdir():
                if patient_folder.is_dir() and patient_folder.name.startswith('Patient'):
                    pid = patient_folder.name.replace('Patient ', '')
                    if pid not in patient_ids_unique:
                        patient_ids_unique.append(pid)
        
        # Generate colors for unique patients - use diverse color palette
        patient_color_map = {}
        # Use tab20b and tab20c for better color separation
        if len(patient_ids_unique) <= 10:
            colors_patient = plt.cm.tab10(np.linspace(0, 1, 10))
        elif len(patient_ids_unique) <= 20:
            colors_patient = np.vstack([
                plt.cm.tab20(np.linspace(0, 1, 20))
            ])
        else:
            # For more than 20 patients, use multiple colormaps
            colors_1 = plt.cm.tab20(np.linspace(0, 1, 20))
            colors_2 = plt.cm.tab20b(np.linspace(0, 1, 20))
            colors_patient = np.vstack([colors_1, colors_2[:len(patient_ids_unique)-20]])
        
        for i, pid in enumerate(patient_ids_unique):
            patient_color_map[pid] = colors_patient[i % len(colors_patient)]
        
        # Load patient data from receptor folders
        for receptor in receptors_used:
            receptor_path = patient_path / receptor
            if not receptor_path.exists():
                print(f"  ⚠ Patient {receptor} folder not found")
                continue
            
            # Iterate through patient folders
            for patient_folder in receptor_path.iterdir():
                if not patient_folder.is_dir() or not patient_folder.name.startswith('Patient'):
                    continue
                
                patient_id = patient_folder.name.replace('Patient ', '')
                
                # Load CSVs
                csv_files = list(patient_folder.rglob('*_all_tracks_features.csv'))
                
                for csv_file in csv_files:
                    try:
                        df = pd.read_csv(csv_file)
                        # Get numeric columns, skip first 5
                        numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
                        if len(numeric_cols) > skip_first_n:
                            numeric_cols = numeric_cols[skip_first_n:]  # Skip first N columns
                        
                        # Compute mean across trajectories
                        row_data = df[numeric_cols].mean(axis=0)
                        patient_data_list.append(row_data)
                        patient_labels.append(f"Patient {patient_id}\n({receptor})")
                        patient_colors.append(patient_color_map[patient_id])
                    except:
                        pass
        
        print(f"  [OK] Loaded {len(patient_data_list)} patient samples")
        print(f"    Unique patients: {len(patient_ids_unique)}")
        
        # =========================================================================
        # STEP 2: Load cell line data
        # =========================================================================
        print("\nSTEP 2: Loading cell line data...")
        
        cellline_data_list = []
        cellline_labels = []
        cellline_colors = []  # Track individual cell line for coloring
        
        # Create color palette for cell lines
        cellline_ids_unique = []
        for receptor in receptors_used:
            receptor_path = cellline_path / receptor
            if not receptor_path.exists():
                continue
            for cellline_folder in receptor_path.iterdir():
                if cellline_folder.is_dir():
                    cid = cellline_folder.name
                    if cid not in cellline_ids_unique:
                        cellline_ids_unique.append(cid)
        
        # Generate colors for unique cell lines - use distinct palette
        cellline_color_map = {}
        # Use Paired colormap which has good contrast, or Set3 for more colors
        if len(cellline_ids_unique) <= 8:
            colors_cellline = plt.cm.Set2(np.linspace(0, 1, 8))
        elif len(cellline_ids_unique) <= 12:
            colors_cellline = plt.cm.Set3(np.linspace(0, 1, 12))
        else:
            # For more cell lines, combine palettes
            colors_1 = plt.cm.Set3(np.linspace(0, 1, 12))
            colors_2 = plt.cm.Paired(np.linspace(0, 1, 12))
            colors_cellline = np.vstack([colors_1, colors_2[:len(cellline_ids_unique)-12]])
        
        for i, cid in enumerate(cellline_ids_unique):
            cellline_color_map[cid] = colors_cellline[i % len(colors_cellline)]
        
        for receptor in receptors_used:
            receptor_path = cellline_path / receptor
            if not receptor_path.exists():
                print(f"  ⚠ Cell line {receptor} folder not found")
                continue
            
            # Look for cell line folders
            for cellline_folder in receptor_path.iterdir():
                if not cellline_folder.is_dir():
                    continue
                
                # Extract cell line name (e.g., "Cell line - HL60" -> "HL60")
                cellline_name = cellline_folder.name
                
                # Find all CSV files in subfolders
                csv_files = list(cellline_folder.rglob('*_all_tracks_features.csv'))
                
                for csv_file in csv_files:
                    try:
                        df = pd.read_csv(csv_file)
                        # Get numeric columns, skip first N
                        numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
                        if len(numeric_cols) > skip_first_n:
                            numeric_cols = numeric_cols[skip_first_n:]  # Skip first N columns
                        
                        # Compute mean across trajectories
                        row_data = df[numeric_cols].mean(axis=0)
                        cellline_data_list.append(row_data)
                        cellline_labels.append(f"{cellline_name}\n({receptor})")
                        cellline_colors.append(cellline_color_map[cellline_name])
                    except:
                        pass
        
        print(f"  [OK] Loaded {len(cellline_data_list)} cell line samples")
        print(f"    Unique cell lines: {len(cellline_ids_unique)}")
    
    if len(patient_data_list) == 0 or len(cellline_data_list) == 0:
        print("  ⚠ Not enough data to compare!")
        return
    
    # =========================================================================
    # STEP 3: Combine data and create labels
    # =========================================================================
    print("\nSTEP 3: Combining data and preparing for visualization...")
    
    # Convert to DataFrames
    df_patient = pd.DataFrame(patient_data_list)
    df_cellline = pd.DataFrame(cellline_data_list)
    
    # Combine
    df_combined = pd.concat([df_patient, df_cellline], ignore_index=True)
    
    # Create source labels and colors
    source_labels = ['Patient'] * len(df_patient) + ['Cell Line'] * len(df_cellline)
    sample_labels = patient_labels + cellline_labels
    sample_colors = patient_colors + cellline_colors
    
    print(f"  Combined shape: {df_combined.shape}")
    print(f"  Patient samples: {len(df_patient)}")
    print(f"  Cell line samples: {len(df_cellline)}")
    
    # =========================================================================
    # STEP 4: Clean data (remove NaN and infinite values)
    # =========================================================================
    print("\nSTEP 4: Cleaning data...")
    
    # Check for NaN values
    nan_count = df_combined.isna().sum().sum()
    if nan_count > 0:
        print(f"  Found {nan_count} NaN values - imputing with column mean")
        df_combined = df_combined.fillna(df_combined.mean())
    
    # Check for infinite values
    inf_mask = np.isinf(df_combined).sum().sum()
    if inf_mask > 0:
        print(f"  Found {inf_mask} infinite values - replacing with column max/min")
        for col in df_combined.columns:
            col_inf_mask = np.isinf(df_combined[col])
            if col_inf_mask.any():
                # Replace inf with max finite value, -inf with min finite value
                col_data = df_combined[col]
                finite_vals = col_data[~np.isinf(col_data)]
                if len(finite_vals) > 0:
                    max_val = finite_vals.max()
                    min_val = finite_vals.min()
                    df_combined.loc[col_inf_mask & (col_data == np.inf), col] = max_val
                    df_combined.loc[col_inf_mask & (col_data == -np.inf), col] = min_val
    
    print(f"  [OK] Data cleaned")
    
    # =========================================================================
    # STEP 5: Scale data
    # =========================================================================
    print("\nSTEP 5: Scaling data...")
    
    if scaling_method == 'standard':
        scaler = StandardScaler()
    elif scaling_method == 'robust':
        scaler = RobustScaler()
    elif scaling_method == 'quantile':
        scaler = QuantileTransformer(output_distribution='normal')
    else:
        scaler = StandardScaler()
    
    X_scaled = scaler.fit_transform(df_combined)
    print(f"  [OK] Data scaled using {scaling_method} scaling")
    
    # =========================================================================
    # STEP 6: Compute UMAP (using same settings as calculate_optimized_umap_tsne)
    # =========================================================================
    print("\nSTEP 6: Computing UMAP...")
    
    # Use same adaptive parameters as calculate_optimized_umap_tsne
    n_neighbors = min(50, max(15, len(df_combined) // 10))  # Adaptive based on data size
    min_dist = 0.05  # Tighter clusters
    
    mapper = umap.UMAP(
        n_neighbors=n_neighbors,
        min_dist=min_dist,
        n_components=2,
        metric='euclidean',
        random_state=42,
        verbose=False
    )
    
    X_umap = mapper.fit_transform(X_scaled)
    print(f"  [OK] UMAP computed: {X_umap.shape}")
    print(f"    Parameters: n_neighbors={n_neighbors}, min_dist={min_dist}")
    
    # =========================================================================
    # STEP 7: Compute t-SNE (using same settings as calculate_optimized_umap_tsne)
    # =========================================================================
    print("\nSTEP 7: Computing t-SNE...")
    
    # Use adaptive perplexity like calculate_optimized_umap_tsne
    perplexity = min(50, max(10, len(df_combined) // 8))
    
    tsne = TSNE(
        n_components=2,
        random_state=42,
        perplexity=perplexity,
        learning_rate='auto',
        n_iter=1000,
        early_exaggeration=12.0,
        init='pca',
        verbose=0
    )
    
    X_tsne = tsne.fit_transform(X_scaled)
    print(f"  [OK] t-SNE computed: {X_tsne.shape}")
    print(f"    Parameters: perplexity={perplexity}")
    
    # =========================================================================
    # STEP 8: Create visualizations
    # =========================================================================
    print("\nSTEP 8: Creating visualizations...")
    
    # Plot 1: UMAP and t-SNE colored by INDIVIDUAL patient/cell line
    fig, axes = plt.subplots(1, 2, figsize=(22, 8))
    
    # Separate patient and cell line indices
    patient_indices = [i for i, label in enumerate(source_labels) if label == 'Patient']
    cellline_indices = [i for i, label in enumerate(source_labels) if label == 'Cell Line']
    
    # UMAP - colored by individual patient/cell line (patients as circles, cell lines as squares)
    ax = axes[0]
    
    # Plot patients as circles
    if patient_indices:
        patient_colors_list = [sample_colors[i] for i in patient_indices]
        ax.scatter(X_umap[patient_indices, 0], X_umap[patient_indices, 1], 
                  c=patient_colors_list, s=100, marker='o',
                  edgecolors='black', linewidth=0.8, alpha=0.8)
    
    # Plot cell lines as squares
    if cellline_indices:
        cellline_colors_list = [sample_colors[i] for i in cellline_indices]
        ax.scatter(X_umap[cellline_indices, 0], X_umap[cellline_indices, 1], 
                  c=cellline_colors_list, s=100, marker='s',
                  edgecolors='black', linewidth=0.8, alpha=0.8)
    
    ax.set_title('UMAP: Colored by Patient/Cell Line', fontsize=FONT_SIZES['subtitle'], fontweight='bold')
    ax.set_xlabel('UMAP 1', fontsize=FONT_SIZES['label'])
    ax.set_ylabel('UMAP 2', fontsize=FONT_SIZES['label'])
    ax.grid(True, alpha=0.3)
    
    # Create proper legends with actual sample labels
    from matplotlib.patches import Patch
    from matplotlib.lines import Line2D
    
    # Build legend entries showing UNIQUE patient and cell line colors
    legend_elements = []
    
    # Add patient header and entries
    if patient_labels:
        legend_elements.append(Patch(facecolor='none', edgecolor='none', 
                                    label='─── PATIENTS ───'))
        for patient_id in patient_ids_unique:
            color = patient_color_map[patient_id]
            legend_elements.append(Line2D([0], [0], marker='o', color='w', 
                                         markerfacecolor=color, 
                                         markersize=10, markeredgecolor='black',
                                         markeredgewidth=0.5,
                                         label=f'  {patient_id}'))
    
    # Add spacing
    if patient_labels and cellline_labels:
        legend_elements.append(Patch(facecolor='none', edgecolor='none', 
                                    label=''))
    
    # Add cell line header and entries
    if cellline_labels:
        legend_elements.append(Patch(facecolor='none', edgecolor='none', 
                                    label='─── CELL LINES ───'))
        for cellline_id in cellline_ids_unique:
            color = cellline_color_map[cellline_id]
            legend_elements.append(Line2D([0], [0], marker='s', color='w', 
                                         markerfacecolor=color, 
                                         markersize=10, markeredgecolor='black',
                                         markeredgewidth=0.5,
                                         label=f'  {cellline_id}'))
    
    ax.legend(handles=legend_elements, fontsize=FONT_SIZES['tick'], loc='center left', 
             bbox_to_anchor=(1.02, 0.5), framealpha=0.98, title='Sample Legend',
             title_fontsize=FONT_SIZES['label'], ncol=1, frameon=True, fancybox=True, shadow=True,
             edgecolor='black')
    
    # t-SNE - colored by individual patient/cell line (patients as circles, cell lines as squares)
    ax = axes[1]
    
    # Plot patients as circles
    if patient_indices:
        patient_colors_list = [sample_colors[i] for i in patient_indices]
        ax.scatter(X_tsne[patient_indices, 0], X_tsne[patient_indices, 1], 
                  c=patient_colors_list, s=100, marker='o',
                  edgecolors='black', linewidth=0.8, alpha=0.8)
    
    # Plot cell lines as squares
    if cellline_indices:
        cellline_colors_list = [sample_colors[i] for i in cellline_indices]
        ax.scatter(X_tsne[cellline_indices, 0], X_tsne[cellline_indices, 1], 
                  c=cellline_colors_list, s=100, marker='s',
                  edgecolors='black', linewidth=0.8, alpha=0.8)
    
    ax.set_title('t-SNE: Colored by Patient/Cell Line', fontsize=FONT_SIZES['subtitle'], fontweight='bold')
    ax.set_xlabel('t-SNE 1', fontsize=FONT_SIZES['label'])
    ax.set_ylabel('t-SNE 2', fontsize=FONT_SIZES['label'])
    ax.grid(True, alpha=0.3)
    
    # Add same legend to t-SNE plot for consistency
    ax.legend(handles=legend_elements, fontsize=FONT_SIZES['tick'], loc='center left', 
             bbox_to_anchor=(1.02, 0.5), framealpha=0.98, title='Sample Legend',
             title_fontsize=FONT_SIZES['label'], ncol=1, frameon=True, fancybox=False, shadow=True,
             edgecolor='black')
    
    plt.tight_layout()
    plt.savefig(output_folder / "01_patient_vs_cellline_individual_colors.png", dpi=300, bbox_inches='tight')
    plt.close()
    print("  [OK] Saved: 01_patient_vs_cellline_individual_colors.png")
    
    # Plot 2: UMAP and t-SNE colored by receptor
    fig, axes = plt.subplots(1, 2, figsize=(20, 8))
    
    # Extract receptors from labels
    receptor_names = set()
    for label in sample_labels:
        # Extract receptor from label (last part in parentheses)
        match = re.search(r'\(([^)]+)\)$', label)
        if match:
            receptor_names.add(match.group(1))
    
    receptor_names = sorted(list(receptor_names))
    receptor_colors = {
        'FLT': '#1f77b4',    # blue
        'Tala': '#ff7f0e',   # orange
        'TIM': '#2ca02c',    # green
        'Vada': '#d62728'    # red
    }
    
    # UMAP colored by receptor
    ax = axes[0]
    for receptor in receptor_names:
        mask = np.array([receptor in label for label in sample_labels])
        color = receptor_colors.get(receptor, '#999999')
        ax.scatter(X_umap[mask, 0], X_umap[mask, 1], 
                  c=color, label=receptor, alpha=0.7, s=100, 
                  edgecolors='black', linewidth=0.8)
    
    ax.set_title('UMAP: Colored by Receptor', fontsize=FONT_SIZES['subtitle'], fontweight='bold')
    ax.set_xlabel('UMAP 1', fontsize=FONT_SIZES['label'])
    ax.set_ylabel('UMAP 2', fontsize=FONT_SIZES['label'])
    ax.legend(fontsize=FONT_SIZES['label'], loc='best')
    ax.grid(True, alpha=0.3)
    
    # t-SNE colored by receptor
    ax = axes[1]
    for receptor in receptor_names:
        mask = np.array([receptor in label for label in sample_labels])
        color = receptor_colors.get(receptor, '#999999')
        ax.scatter(X_tsne[mask, 0], X_tsne[mask, 1], 
                  c=color, label=receptor, alpha=0.7, s=100, 
                  edgecolors='black', linewidth=0.8)
    
    ax.set_title('t-SNE: Colored by Receptor', fontsize=FONT_SIZES['subtitle'], fontweight='bold')
    ax.set_xlabel('t-SNE 1', fontsize=FONT_SIZES['label'])
    ax.set_ylabel('t-SNE 2', fontsize=FONT_SIZES['label'])
    ax.legend(fontsize=FONT_SIZES['label'], loc='best')
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(output_folder / "02_patient_vs_cellline_by_receptor.png", dpi=300, bbox_inches='tight')
    plt.close()
    print("  [OK] Saved: 02_patient_vs_cellline_by_receptor.png")
    
    # Plot 3: Separate plots for each receptor
    for receptor in receptor_names:
        fig, axes = plt.subplots(1, 2, figsize=(18, 7))
        
        # Get samples for this receptor
        mask = np.array([receptor in label for label in sample_labels])
        X_umap_receptor = X_umap[mask]
        X_tsne_receptor = X_tsne[mask]
        colors_receptor = [sample_colors[i] for i, m in enumerate(mask) if m]
        labels_receptor = [source_labels[i] for i, m in enumerate(mask) if m]
        
        # Get indices for patients and cell lines in this receptor subset
        original_patient_indices = [i for i, m in enumerate(mask) if m and source_labels[i] == 'Patient']
        original_cellline_indices = [i for i, m in enumerate(mask) if m and source_labels[i] == 'Cell Line']
        
        # UMAP - colored by individual patient/cell line (patients as circles, cell lines as squares)
        ax = axes[0]
        
        # Plot patients as circles
        if original_patient_indices:
            patient_colors_receptor = [sample_colors[i] for i in original_patient_indices]
            ax.scatter(X_umap_receptor[original_patient_indices, 0], X_umap_receptor[original_patient_indices, 1], 
                      c=patient_colors_receptor, s=100, marker='o',
                      edgecolors='black', linewidth=0.8, alpha=0.8)
        
        # Plot cell lines as squares
        if original_cellline_indices:
            cellline_colors_receptor = [sample_colors[i] for i in original_cellline_indices]
            ax.scatter(X_umap_receptor[original_cellline_indices, 0], X_umap_receptor[original_cellline_indices, 1], 
                      c=cellline_colors_receptor, s=100, marker='s',
                      edgecolors='black', linewidth=0.8, alpha=0.8)
        
        ax.set_title(f'UMAP: {receptor} (Individual Colors)', fontsize=FONT_SIZES['tick'], fontweight='bold')
        ax.set_xlabel('UMAP 1', fontsize=FONT_SIZES['label'])
        ax.set_ylabel('UMAP 2', fontsize=FONT_SIZES['label'])
        ax.grid(True, alpha=0.3)
        
        # t-SNE - colored by individual patient/cell line (patients as circles, cell lines as squares)
        ax = axes[1]
        
        # Plot patients as circles
        if original_patient_indices:
            patient_colors_receptor = [sample_colors[i] for i in original_patient_indices]
            ax.scatter(X_tsne_receptor[original_patient_indices, 0], X_tsne_receptor[original_patient_indices, 1], 
                      c=patient_colors_receptor, s=100, marker='o',
                      edgecolors='black', linewidth=0.8, alpha=0.8)
        
        # Plot cell lines as squares
        if original_cellline_indices:
            cellline_colors_receptor = [sample_colors[i] for i in original_cellline_indices]
            ax.scatter(X_tsne_receptor[original_cellline_indices, 0], X_tsne_receptor[original_cellline_indices, 1], 
                      c=cellline_colors_receptor, s=100, marker='s',
                      edgecolors='black', linewidth=0.8, alpha=0.8)
        
        ax.set_title(f't-SNE: {receptor} (Individual Colors)', fontsize=FONT_SIZES['tick'], fontweight='bold')
        ax.set_xlabel('t-SNE 1', fontsize=FONT_SIZES['label'])
        ax.set_ylabel('t-SNE 2', fontsize=FONT_SIZES['label'])
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(output_folder / f"03_{receptor}_patient_vs_cellline.png", dpi=300, bbox_inches='tight')
        plt.close()
    
    print(f"  [OK] Saved receptor-specific plots")
    
    # =========================================================================
    # STEP 9: Generate report
    # =========================================================================
    print("\nSTEP 9: Generating report...")
    
    report_path = output_folder / "comparison_report.txt"
    with open(report_path, 'w') as f:
        f.write("="*100 + "\n")
        f.write("PATIENT vs CELL LINE DATA COMPARISON\n")
        f.write("="*100 + "\n\n")
        
        f.write("DATA SUMMARY\n")
        f.write("-" * 100 + "\n")
        f.write(f"Patient samples: {len(df_patient)}\n")
        f.write(f"Cell line samples: {len(df_cellline)}\n")
        f.write(f"Total samples: {len(df_combined)}\n")
        f.write(f"Features: {df_combined.shape[1]}\n\n")
        
        f.write("RECEPTORS INCLUDED\n")
        f.write("-" * 100 + "\n")
        for receptor in receptor_names:
            n_patient_receptors = sum(1 for label in patient_labels if receptor in label)
            n_cellline_receptors = sum(1 for label in cellline_labels if receptor in label)
            f.write(f"{receptor:10s}: {n_patient_receptors} patient samples, {n_cellline_receptors} cell line samples\n")
        f.write("\n")
        
        f.write("INTERPRETATION\n")
        f.write("-" * 100 + "\n")
        f.write("Red points: Patient samples\n")
        f.write("Green points: Cell line samples\n\n")
        f.write("Observations:\n")
        f.write("- If patient and cell line samples cluster separately -> distinct biology\n")
        f.write("- If they overlap -> similar behavior\n")
        f.write("- Receptor coloring shows if specific receptors drive differences\n\n")
        
        f.write("OUTPUT FILES\n")
        f.write("-" * 100 + "\n")
        f.write("01_patient_vs_cellline_main.png - Main comparison plot\n")
        f.write("02_patient_vs_cellline_by_receptor.png - Colored by receptor\n")
        f.write("03_*.png - Individual receptor comparisons\n")
        f.write("comparison_report.txt - This report\n\n")
    
    print(f"  [OK] Saved: comparison_report.txt")
    
    # =========================================================================
    # Summary
    # =========================================================================
    print("\n" + "="*100)
    print("[OK] PATIENT vs CELL LINE COMPARISON COMPLETE")
    print("="*100)
    print(f"\nOutput saved to: {output_folder}")
    print(f"\nKey statistics:")
    print(f"  • Patient samples: {len(df_patient)}")
    print(f"  • Cell line samples: {len(df_cellline)}")
    print(f"  • Receptors analyzed: {', '.join(receptor_names)}")
    
    # =========================================================================
    # STEP 10: Save data cache for reuse on next run
    # =========================================================================
    print("\nSTEP 10: Saving data cache for reuse...")
    
    import pickle
    cache_file = output_folder / "patient_vs_cellline_data_cache.pkl"
    cache_data = {
        'patient_data_list': patient_data_list,
        'patient_labels': patient_labels,
        'patient_colors': patient_colors,
        'cellline_data_list': cellline_data_list,
        'cellline_labels': cellline_labels,
        'cellline_colors': cellline_colors,
        'receptors': receptors_used,
        'skip_first_n': skip_first_n,
        'scaling_method': scaling_method,
        'X_scaled': X_scaled,
        'X_umap': X_umap,
        'X_tsne': X_tsne,
        'df_combined': df_combined
    }
    
    try:
        with open(cache_file, 'wb') as f:
            pickle.dump(cache_data, f)
        print(f"  [OK] Cache saved: {cache_file}")
        print(f"    Next run with use_cache=True will load this data and skip reprocessing")
    except Exception as e:
        print(f"  ⚠ Warning: Could not save cache: {e}")
    
    return {
        'X_umap': X_umap,
        'X_tsne': X_tsne,
        'X_scaled': X_scaled,
        'df_combined': df_combined,
        'source_labels': source_labels,
        'sample_labels': sample_labels,
        'output_path': str(output_folder),
        'mapper': mapper,
        'n_patient_samples': len(df_patient),
        'n_cellline_samples': len(df_cellline),
        'cache_file': str(cache_file)
    }

if __name__ == "__main__":
    # Base path for all receptors
    BASE_PATH = r"C:\Users\20203080\OneDrive - TU Eindhoven\Documents\Uni\Thesis\Results\Leukemia_split"
    
    # Choose which analysis to run:
    # 1. Run individual receptor analysis (original approach)
    # 2. Run multi-receptor stitched fingerprint analysis
    # 3. Run both
    
    RUN_INDIVIDUAL_RECEPTORS = True  # Set to False to skip
    RUN_MULTI_RECEPTOR = False        # Set to True to run the new analysis
    
    # =========================================================================
    # OPTION 1: Individual Receptor Analysis (Original Approach)
    # =========================================================================
    if RUN_INDIVIDUAL_RECEPTORS:
        print("\n" + "="*100)
        print("RUNNING INDIVIDUAL RECEPTOR ANALYSIS")
        print("="*100)
        
        # Define receptor configurations
        RECEPTORS = {
            'FLT': {
                'analysis_folder': os.path.join(BASE_PATH, 'FLT'),
                'output_folder': os.path.join(BASE_PATH, 'leukemia_analysis', 'treatment_comparison', 'FLT')
            },
            'TIM': {
                'analysis_folder': os.path.join(BASE_PATH, 'TIM'),
                'output_folder': os.path.join(BASE_PATH, 'leukemia_analysis', 'treatment_comparison', 'TIM')
            },
            'Tala': {
                'analysis_folder': os.path.join(BASE_PATH, 'Tala'),
                'output_folder': os.path.join(BASE_PATH, 'leukemia_analysis', 'treatment_comparison', 'Tala')
            },
            'Vada': {
                'analysis_folder': os.path.join(BASE_PATH, 'Vada'),
                'output_folder': os.path.join(BASE_PATH, 'leukemia_analysis', 'treatment_comparison', 'Vada')
            }
        }
        
        # Run analysis for each receptor with ALL optional analyses enabled
        for receptor_name, paths in RECEPTORS.items():
            print(f"\n{'='*100}")
            print(f"RUNNING ANALYSIS FOR RECEPTOR: {receptor_name}")
            print(f"{'='*100}")
            
            # Run WITHOUT tracks
            print(f"\n  [1/2] Running analysis WITHOUT track counts...")
            success = run_treatment_comparison_analysis(
                analysis_folder=paths['analysis_folder'],
                output_folder=paths['output_folder'],
                run_umap_sweep=False,  # Keep disabled (too slow)
                run_mutation_stats=False,
                scaling_method='standard',
                # ALL OPTIONS ENABLED
                create_umap_tsne_plots=True,  # This creates connectivity and diagnostic plots
                create_cluster_analysis=False,
                create_metric_colored_plots=False,
                create_treatment_histograms=False,
                create_individual_histograms=False,
                create_per_patient_histograms=False,
                create_treatment_barplots=False,
                create_grouped_barplots=False,
                create_mutation_barplots=False
            )
            
            if not success:
                print(f'[FAIL] Analysis for {receptor_name} (without tracks) failed.')
            else:
                print(f"[OK] Completed analysis for {receptor_name} (without tracks)")
            
            # Clear cache between runs
            clear_data_cache()
            
            # Run WITH tracks
            print(f"\n  [2/2] Running analysis WITH track counts...")
            success = run_treatment_comparison_analysis_with_tracks(
                analysis_folder=paths['analysis_folder'],
                output_folder=paths['output_folder']+'with_tracks',
                run_umap_sweep=False,  # Keep disabled (too slow)
                run_mutation_stats=False,
                scaling_method='standard',
                # ALL OPTIONS ENABLED
                create_umap_tsne_plots=True,  # This creates connectivity and diagnostic plots
                create_cluster_analysis=False,
                create_metric_colored_plots=False,
                create_treatment_histograms=False,
                create_individual_histograms=False,
                create_per_patient_histograms=False,
                create_treatment_barplots=False,
                create_grouped_barplots=False,
                create_mutation_barplots=False
            )
            
            if not success:
                print(f'[FAIL] Analysis for {receptor_name} (with tracks) failed.')
            else:
                print(f"[OK] Completed analysis for {receptor_name} (with tracks)")
            
            # IMPORTANT: Clear all caches between receptors to ensure independent analysis
            print(f"\n  Clearing cache for next receptor...")
            clear_data_cache()
            
            print(f"{'='*100}")
    
    # =========================================================================
    # OPTION 2: Multi-Receptor Stitched Fingerprint Analysis (NEW)
    # =========================================================================
    if RUN_MULTI_RECEPTOR:
        print("\n" + "="*100)
        print("RUNNING MULTI-RECEPTOR STITCHED FINGERPRINT ANALYSIS")
        print("="*100)
        
        # Run multi-receptor analysis
        # The function will automatically:
        # 1. Load data from each receptor
        # 2. Identify patients with ALL 4 receptors
        # 3. Determine sample sizes (50 for standard, 100 if >=100 cells per receptor)
        # 4. Create stitched fingerprints by random sampling and combining receptors
        # 5. Generate UMAP/t-SNE visualizations
        # 6. Save results and robustness statistics
        
        multi_receptor_output = os.path.join(BASE_PATH, 'Multi_Receptor_Analysis')
        
        results = analyze_multi_receptor_stitched_fingerprints(
            analysis_folder=BASE_PATH,
            output_folder=multi_receptor_output,
            receptors=['FLT', 'Tala', 'TIM', 'Vada'],
            n_samples_per_receptor=50,
            n_iterations=10,
            feature_cols=None,  # Will use FP_NAMES by default
            scaling_method='standard'
        )
        
        print(f"\n[OK] Multi-receptor analysis completed!")
        print(f"  Results saved to: {multi_receptor_output}")
    
    # =========================================================================
    # OPTION 3: Patient vs Cell Line Comparison for EVERY RECEPTOR
    # =========================================================================
    print("\n" + "="*100)
    print("RUNNING PATIENT vs CELL LINE COMPARISON FOR ALL RECEPTORS")
    print("="*100)
    
    # List all available receptors
    RECEPTORS = ['FLT', 'TIM', 'Tala', 'Vada']
    
    cellline_data_path = r"C:\Users\20203080\OneDrive - TU Eindhoven\Documents\Uni\Thesis\Results\cell_lines_split"
    
    if not os.path.exists(cellline_data_path):
        print(f"\n⚠ Cell line data not found at {cellline_data_path}")
        print("  Cannot run patient vs cell line comparison")
    else:
        print(f"\nCell line data found at: {cellline_data_path}")
        print(f"Running comparison for {len(RECEPTORS)} receptors: {', '.join(RECEPTORS)}\n")
        
        # Process each receptor
        all_results = {}
        for i, receptor in enumerate(RECEPTORS, 1):
            print(f"\n{'='*100}")
            print(f"[{i}/{len(RECEPTORS)}] PROCESSING RECEPTOR: {receptor}")
            print(f"{'='*100}")
            
            patient_data_path = os.path.join(BASE_PATH, receptor)
            
            # Verify patient data exists for this receptor
            if not os.path.exists(patient_data_path):
                print(f"⚠ Patient data not found for {receptor} at {patient_data_path}")
                print(f"  Skipping {receptor}\n")
                continue
            
            # Create output folder for this receptor
            comparison_output = os.path.join(BASE_PATH, receptor, 'Patient_vs_CellLine_Comparison')
            
            try:
                print(f"\nComparing patient {receptor} data with cell line data...")
                print(f"  Patient data path: {patient_data_path}")
                print(f"  Cell line data path: {cellline_data_path}")
                print(f"  Output path: {comparison_output}\n")
                
                comparison_results = compare_patient_vs_cellline(
                    patient_data_path=patient_data_path,
                    cellline_data_path=cellline_data_path,
                    output_folder=comparison_output,
                    receptors=[receptor],  # Only this receptor
                    scaling_method='standard',
                    use_cache=False  # Fresh analysis for each receptor
                )
                
                all_results[receptor] = {
                    'status': 'completed',
                    'output_path': comparison_output,
                    'results': comparison_results
                }
                
                print(f"\n[OK] {receptor} comparison completed successfully!")
                print(f"  Results saved to: {comparison_output}\n")
                
            except Exception as e:
                print(f"\n[ERROR] Failed to process {receptor}: {e}")
                import traceback
                traceback.print_exc()
                
                all_results[receptor] = {
                    'status': 'failed',
                    'error': str(e)
                }
                print()
        
        # =====================================================================
        # SUMMARY OF ALL RECEPTOR COMPARISONS
        # =====================================================================
        print("\n" + "="*100)
        print("PATIENT vs CELL LINE COMPARISON - SUMMARY FOR ALL RECEPTORS")
        print("="*100)
        
        # Count successful and failed analyses
        successful = [r for r, result in all_results.items() if result['status'] == 'completed']
        failed = [r for r, result in all_results.items() if result['status'] == 'failed']
        
        print(f"\nResults Summary:")
        print(f"  Total receptors: {len(RECEPTORS)}")
        print(f"  Successful: {len(successful)}")
        if successful:
            print(f"    ✓ {', '.join(successful)}")
        print(f"  Failed: {len(failed)}")
        if failed:
            print(f"    ✗ {', '.join(failed)}")
            for receptor in failed:
                print(f"      Error: {all_results[receptor]['error']}")
        
        print(f"\nOutput Locations:")
        for receptor in successful:
            output_path = all_results[receptor]['output_path']
            print(f"  {receptor}: {output_path}")
        
        print(f"\nVisualization Files Generated:")
        for receptor in successful:
            output_path = Path(all_results[receptor]['output_path'])
            if output_path.exists():
                png_files = list(output_path.glob('*.png'))
                txt_files = list(output_path.glob('*.txt'))
                print(f"\n  {receptor}:")
                print(f"    Plots: {len(png_files)} PNG files")
                print(f"    Reports: {len(txt_files)} text files")
                
                # List plot names
                if png_files:
                    print(f"    Plot files:")
                    for png in sorted(png_files)[:5]:  # Show first 5
                        print(f"      - {png.name}")
                    if len(png_files) > 5:
                        print(f"      ... and {len(png_files) - 5} more")
        
        # Create summary report
        print(f"\n\nCreating comprehensive summary report...")
        
        summary_report_path = os.path.join(BASE_PATH, 'Patient_vs_CellLine_Summary_Report.txt')
        with open(summary_report_path, 'w') as f:
            f.write("="*100 + "\n")
            f.write("PATIENT vs CELL LINE COMPARISON - COMPREHENSIVE REPORT\n")
            f.write("="*100 + "\n\n")
            
            f.write(f"Analysis Date: {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write(f"Base Path: {BASE_PATH}\n")
            f.write(f"Cell Line Data Path: {cellline_data_path}\n\n")
            
            f.write("RECEPTORS ANALYZED\n")
            f.write("-"*100 + "\n")
            f.write(f"Total receptors: {len(RECEPTORS)}\n")
            f.write(f"Receptors: {', '.join(RECEPTORS)}\n\n")
            
            f.write("ANALYSIS RESULTS\n")
            f.write("-"*100 + "\n")
            f.write(f"Successful: {len(successful)}/{len(RECEPTORS)}\n")
            f.write(f"Failed: {len(failed)}/{len(RECEPTORS)}\n\n")
            
            if successful:
                f.write("SUCCESSFUL COMPARISONS\n")
                f.write("-"*100 + "\n")
                for receptor in successful:
                    result = all_results[receptor]['results']
                    output_path = all_results[receptor]['output_path']
                    
                    f.write(f"\n{receptor}:\n")
                    f.write(f"  Status: COMPLETED\n")
                    f.write(f"  Output Path: {output_path}\n")
                    f.write(f"  Patient Samples: {result.get('n_patient_samples', 'N/A')}\n")
                    f.write(f"  Cell Line Samples: {result.get('n_cellline_samples', 'N/A')}\n")
                    f.write(f"  Total Data Points: {len(result.get('df_combined', []))}\n")
                    f.write(f"  Features: {result.get('df_combined').shape[1] if 'df_combined' in result else 'N/A'}\n")
                    f.write(f"  Cache File: {result.get('cache_file', 'N/A')}\n")
            
            if failed:
                f.write("\n\nFAILED COMPARISONS\n")
                f.write("-"*100 + "\n")
                for receptor in failed:
                    result = all_results[receptor]
                    f.write(f"\n{receptor}:\n")
                    f.write(f"  Status: FAILED\n")
                    f.write(f"  Error: {result.get('error', 'Unknown error')}\n")
            
            f.write("\n\n" + "="*100 + "\n")
            f.write("OUTPUT FILE DESCRIPTIONS\n")
            f.write("="*100 + "\n\n")
            
            f.write("For each receptor, the following files are generated:\n\n")
            f.write("1. 01_patient_vs_cellline_individual_colors.png\n")
            f.write("   - Main comparison plot (UMAP and t-SNE side-by-side)\n")
            f.write("   - Each patient and cell line colored uniquely\n")
            f.write("   - Patients shown as circles (○), cell lines as squares (□)\n\n")
            
            f.write("2. 02_patient_vs_cellline_by_receptor.png\n")
            f.write("   - Same embedding colored by receptor instead of individual sample\n")
            f.write("   - Helps identify receptor-specific effects\n\n")
            
            f.write("3. 03_{RECEPTOR}_patient_vs_cellline.png\n")
            f.write("   - Receptor-specific comparison plot\n")
            f.write("   - Zoomed view of just that receptor's samples\n\n")
            
            f.write("4. {RECEPTOR}_patient_vs_cellline_data_cache.pkl\n")
            f.write("   - Cached data for faster re-analysis\n")
            f.write("   - Use use_cache=True to skip reprocessing\n\n")
            
            f.write("5. comparison_report.txt\n")
            f.write("   - Detailed text report with interpretation guidelines\n\n")
            
            f.write("INTERPRETATION GUIDE\n")
            f.write("-"*100 + "\n")
            f.write("If patient and cell line samples cluster SEPARATELY:\n")
            f.write("  → Distinct biology between patient cells and cell lines\n")
            f.write("  → Cell lines may not fully represent primary patient behavior\n\n")
            
            f.write("If patient and cell line samples OVERLAP or CLUSTER TOGETHER:\n")
            f.write("  → Similar behavior patterns\n")
            f.write("  → Cell lines may be good models for this receptor\n\n")
            
            f.write("If specific RECEPTORS cluster together:\n")
            f.write("  → That receptor drives the biological differences\n")
            f.write("  → Consider receptor-specific treatments or interventions\n\n")
            
            f.write("NEXT STEPS\n")
            f.write("-"*100 + "\n")
            f.write("1. Examine each plot to compare patient vs cell line distributions\n")
            f.write("2. Look for receptor-specific separation patterns\n")
            f.write("3. Check individual receptor plots for detailed comparison\n")
            f.write("4. Consider using cached data for follow-up analyses\n")
            f.write("5. Combine results across receptors for comprehensive view\n")
        
        print(f"[OK] Summary report saved: {summary_report_path}")
        
        print(f"\n{'='*100}")
        print("ALL RECEPTOR COMPARISONS COMPLETE")
        print(f"{'='*100}\n")
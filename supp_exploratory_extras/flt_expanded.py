"""
FLT Receptor Expanded Cluster Analysis

Extends the main FLT analysis (which excludes 1A and 5A) to include:
1. Separate clustering analysis for excluded patients (1A, 5A)
2. Mapping treated vs untreated patients to main cohort clusters
   - Shows how 3A and 3B distribute across main clusters
   - Shows how 4A and 4B distribute across main clusters
   - Shows how 9A and 9B distribute across main clusters
3. Analysis of treatment effects using main cluster definitions
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import warnings

warnings.filterwarnings('ignore')

# Import from utils
from utils import (
    RECEPTORS, TREATMENT_PAIRS, load_patient_data, load_fingerprint_data,
    plot_umap_clustering, plot_patient_comparison, setup_plot_style
)
from utils.color_config import (
    PATIENT_COLORS, get_patient_color, get_patient_colormap, 
    get_patient_colors_as_list
)

setup_plot_style('paper')

# Import functions from the main analysis
import importlib.util
from utils import setup_plot_style, FONT_SIZES
# Sibling script was renamed during thesis consolidation.
_sibling_candidates = [
    Path(__file__).parent / "receptor_cluster.py",
    Path(__file__).parent / "receptor_cluster_analysis.py",
]
flt_analysis_path = next((p for p in _sibling_candidates if p.exists()), _sibling_candidates[0])
spec = importlib.util.spec_from_file_location("receptor_cluster_analysis", flt_analysis_path)
flt_main = importlib.util.module_from_spec(spec)
spec.loader.exec_module(flt_main)

# ============================================================================
# SINGLE PATIENT ANALYSIS (FOR 1A, 5A)
# ============================================================================

def load_single_patient_data(analysis_folder, patient_id):
    """
    Load data for a single patient.
    
    Parameters:
    -----------
    analysis_folder : str or Path
        Path to the data folder
    patient_id : str
        Patient ID (e.g., '1A', '5A')
        
    Returns:
    --------
    dict : Patient data (list of ROI statistics)
    """
    from pathlib import Path
    import pandas as pd
    import numpy as np
    import re
    
    print("="*80)
    print(f"LOADING DATA FOR PATIENT {patient_id}")
    print("="*80)
    
    analysis_path = Path(analysis_folder)
    if not analysis_path.exists():
        raise FileNotFoundError(f"Analysis folder not found: {analysis_folder}")
    
    csv_files = list(analysis_path.glob("**/*all_tracks_features*.csv"))
    
    if not csv_files:
        raise FileNotFoundError(f"No all_tracks_features*.csv files found in {analysis_folder}")
    
    print(f"Searching through {len(csv_files)} CSV files")
    
    patient_rois = []
    
    for csv_file in csv_files:
        try:
            relative_path = csv_file.relative_to(analysis_path)
            path_parts = list(relative_path.parts)
            
            # Extract patient ID from path
            found_patient_id = None
            
            for part in path_parts:
                patient_match = re.search(r'patient\s*(\d+[ab])', part, re.IGNORECASE)
                if patient_match:
                    found_patient_id = patient_match.group(1).upper()
                    break
                
                standalone_match = re.search(r'^(\d+[ab])$', part, re.IGNORECASE)
                if standalone_match:
                    found_patient_id = standalone_match.group(1).upper()
                    break
                
                embedded_match = re.search(r'(\d+[ab])', part, re.IGNORECASE)
                if embedded_match:
                    found_patient_id = embedded_match.group(1).upper()
                    break
            
            if found_patient_id != patient_id:
                continue
            
            roi_name = csv_file.stem.replace('_all_tracks_features', '').replace('all_tracks_features', '')
            if not roi_name:
                roi_name = f"ROI_{csv_file.stem}"
            
            print(f"  ✓ Loading {patient_id}/{roi_name}...")

            header_cols = pd.read_csv(csv_file, nrows=0).columns.tolist()
            feature_cols = [col for col in flt_main.FP_NAMES if col in header_cols]
            if not feature_cols:
                print(f"    ⚠ No FP_NAMES columns found")
                continue

            roi_data = pd.read_csv(
                csv_file,
                usecols=feature_cols,
                dtype=np.float32,
                low_memory=False,
            )
            
            if len(roi_data) == 0:
                print(f"    ⚠ Empty file, skipping")
                continue
            
            print(f"    ✓ Loaded: {len(roi_data)} tracks, {len(feature_cols)} features")
            
            roi_stats = {
                'patient_id': patient_id,
                'roi_name': roi_name,
                'full_roi_name': f"{patient_id}_{roi_name}",
                'n_tracks': len(roi_data)
            }
            
            for col in feature_cols:
                if roi_data[col].dtype in ['float64', 'int64', 'float32', 'int32']:
                    clean_values = roi_data[col].dropna()
                    clean_values = clean_values[np.isfinite(clean_values)]
                    
                    if len(clean_values) > 0:
                        roi_stats[f'{col}_mean'] = float(clean_values.mean())
                        roi_stats[f'{col}_median'] = float(clean_values.median())
                        roi_stats[f'{col}_std'] = float(clean_values.std()) if len(clean_values) > 1 else 0.0
                    else:
                        roi_stats[f'{col}_mean'] = 0.0
                        roi_stats[f'{col}_median'] = 0.0
                        roi_stats[f'{col}_std'] = 0.0
            
            patient_rois.append(roi_stats)
            
        except Exception as e:
            print(f"  ✗ Error processing {csv_file}: {e}")
            continue
    
    if not patient_rois:
        raise ValueError(f"No data could be loaded for patient {patient_id}")
    
    print(f"\n✓ Loaded {len(patient_rois)} ROIs for patient {patient_id}")
    return {patient_id: patient_rois}


def analyze_single_patient(patient_data, patient_id, analysis_folder, output_folder):
    """
    Perform clustering analysis on a single patient's data.
    Used for patients 1A and 5A.
    
    Parameters:
    -----------
    patient_data : dict
        Patient data dictionary
    patient_id : str
        Patient ID
    analysis_folder : str
        Path to data folder
    output_folder : Path
        Output directory for results
        
    Returns:
    --------
    dict : Analysis results
    """
    print("\n" + "="*80)
    print(f"ANALYZING PATIENT {patient_id}")
    print("="*80)
    
    patient_output = output_folder / f"patient_{patient_id}"
    patient_output.mkdir(parents=True, exist_ok=True)
    
    df_combined = flt_main.create_combined_dataframe(patient_data)
    feature_cols = flt_main.get_feature_columns(df_combined)
    
    X_scaled, df_clean, scaler, valid_features = flt_main.prepare_data_for_umap(
        df_combined, feature_cols, scaling_method='standard'
    )
    
    X_umap, cluster_labels_umap, mapper = flt_main.compute_umap_embedding(X_scaled, df_clean)
    
    df_analysis, pivot_table, percentage_table, composition_table = flt_main.analyze_clusters(
        df_clean, X_umap, cluster_labels_umap
    )
    
    flt_main.create_visualizations(X_umap, cluster_labels_umap, df_analysis, patient_output)
    flt_main.save_analysis_results(df_analysis, pivot_table, percentage_table, 
                                   composition_table, patient_output)
    
    stats_dict = flt_main.calculate_cluster_statistics(df_analysis, valid_features, clustering_method='umap')
    stats_df = flt_main.save_cluster_statistics_to_csv(stats_dict, patient_output, clustering_method='umap')
    flt_main.create_statistics_summary_plots(stats_dict, patient_output, clustering_method='umap')
    
    print(f"\n✓ Analysis complete for patient {patient_id}")
    print(f"  Results saved to: {patient_output}")
    
    return {
        'patient_id': patient_id,
        'df_analysis': df_analysis,
        'pivot_table': pivot_table,
        'percentage_table': percentage_table,
        'composition_table': composition_table,
        'X_umap': X_umap,
        'cluster_labels': cluster_labels_umap,
        'mapper': mapper,
        'stats_dict': stats_dict,
        'X_scaled': X_scaled,
        'valid_features': valid_features,
        'output_folder': patient_output
    }


# ============================================================================
# TREATED VS UNTREATED ANALYSIS USING MAIN COHORT CLUSTERS
# ============================================================================

def map_patients_to_main_clusters(df_patients, X_scaled_patients, mapper_main, 
                                  X_umap_main, cluster_labels_main):
    """
    Map new patient data to the UMAP space and assign to main cohort clusters.
    Uses nearest neighbor assignment to preserve the 2 main clusters.
    
    Parameters:
    -----------
    df_patients : pd.DataFrame
        Patient data to map
    X_scaled_patients : np.ndarray
        Scaled features for patient data
    mapper_main : UMAP mapper
        Fitted UMAP mapper from main analysis
    X_umap_main : np.ndarray
        Main cohort UMAP coordinates
    cluster_labels_main : np.ndarray
        Main cohort cluster labels (should be 2 clusters)
        
    Returns:
    --------
    tuple : (X_umap_mapped, df_mapped, cluster_labels)
    """
    from sklearn.metrics import pairwise_distances
    
    # Transform to main UMAP space
    X_umap_mapped = mapper_main.transform(X_scaled_patients)
    
    # Assign to nearest cluster in main cohort
    distances = pairwise_distances(X_umap_mapped, X_umap_main)
    nearest_indices = np.argmin(distances, axis=1)
    cluster_labels_mapped = cluster_labels_main[nearest_indices]
    
    n_clusters = len(set(cluster_labels_mapped)) - (1 if -1 in cluster_labels_mapped else 0)
    print(f"  Assigned to main clusters: {n_clusters} clusters found")
    
    df_mapped = df_patients.copy()
    df_mapped['umap_x'] = X_umap_mapped[:, 0]
    df_mapped['umap_y'] = X_umap_mapped[:, 1]
    df_mapped['cluster'] = cluster_labels_mapped
    
    return X_umap_mapped, df_mapped, cluster_labels_mapped


def extract_treatment_pair_from_main(untreated_id, treated_id, main_analysis_results):
    """
    Extract treatment pair data directly from main analysis results.
    Both patients are already in the main cohort with cluster labels assigned.
    
    Parameters:
    -----------
    untreated_id : str
        Untreated patient ID (e.g., '3A', '4A', '9A')
    treated_id : str
        Treated patient ID (e.g., '3B', '4B', '9B')
    main_analysis_results : dict
        Results from main flt_cluster_analysis
        
    Returns:
    --------
    dict : {
        'untreated': (df_untreated, X_umap_untreated, clusters_untreated),
        'treated': (df_treated, X_umap_treated, clusters_treated)
    }
    """
    df_main = main_analysis_results['umap']['df_analysis'].copy()
    X_umap_main = main_analysis_results['umap']['X_umap']
    cluster_labels_main = main_analysis_results['umap']['cluster_labels']
    
    # Extract untreated patient
    mask_untreated = df_main['patient_id'] == untreated_id
    df_untreated = df_main[mask_untreated].copy()
    
    # Find indices in the main analysis
    indices_untreated = np.where(mask_untreated)[0]
    X_umap_untreated = X_umap_main[indices_untreated]
    clusters_untreated = cluster_labels_main[indices_untreated]
    
    print(f"\n{untreated_id} (untreated):")
    print(f"  ROIs: {len(df_untreated)}")
    unique_u, counts_u = np.unique(clusters_untreated, return_counts=True)
    for u, c in zip(unique_u, counts_u):
        print(f"  Cluster {u}: {c} ROIs ({c/len(clusters_untreated)*100:.1f}%)")
    
    # Extract treated patient
    mask_treated = df_main['patient_id'] == treated_id
    df_treated = df_main[mask_treated].copy()
    
    # Find indices in the main analysis
    indices_treated = np.where(mask_treated)[0]
    X_umap_treated = X_umap_main[indices_treated]
    clusters_treated = cluster_labels_main[indices_treated]
    
    print(f"\n{treated_id} (treated):")
    print(f"  ROIs: {len(df_treated)}")
    unique_t, counts_t = np.unique(clusters_treated, return_counts=True)
    for u, c in zip(unique_t, counts_t):
        print(f"  Cluster {u}: {c} ROIs ({c/len(clusters_treated)*100:.1f}%)")
    
    return {
        'untreated': (df_untreated, X_umap_untreated, clusters_untreated),
        'treated': (df_treated, X_umap_treated, clusters_treated)
    }


def analyze_metric_changes_per_cluster(untreated_id, treated_id, df_untreated, df_treated, 
                                       valid_features, analysis_folder, output_folder):
    """
    Calculate and visualize metric changes for each cluster between treated and untreated.
    Includes ROI-level and track-level analysis with Wasserstein distance as change metric.
    
    Parameters:
    -----------
    untreated_id : str
        Untreated patient ID
    treated_id : str
        Treated patient ID
    df_untreated : pd.DataFrame
        Untreated patient data with cluster assignments
    df_treated : pd.DataFrame
        Treated patient data with cluster assignments
    valid_features : list
        List of valid feature column names
    analysis_folder : str
        Path to data folder (for loading track data)
    output_folder : Path
        Output directory for results
        
    Returns:
    --------
    dict : Metric change statistics per cluster
    """
    print("\n" + "-"*80)
    print("ANALYZING METRIC CHANGES PER CLUSTER (ROI and TRACK LEVEL)")
    print("-"*80)
    
    from scipy.stats import wasserstein_distance
    
    # Get unique clusters (excluding noise)
    unique_clusters = sorted(set(df_untreated['cluster'].unique()) | set(df_treated['cluster'].unique()))
    unique_clusters = [c for c in unique_clusters if c != -1]
    
    metric_changes = {}
    change_summary = []
    cluster_sensitivity_roi = {}  # Wasserstein distance at ROI level
    cluster_sensitivity_track = {}  # Wasserstein distance at track level
    
    # Load track data for track-level analysis
    print("\n  Loading track-level data...")
    untreated_track_data = load_single_patient_data(analysis_folder, untreated_id)
    treated_track_data = load_single_patient_data(analysis_folder, treated_id)
    
    untreated_track_df = flt_main.create_combined_dataframe(untreated_track_data)
    treated_track_df = flt_main.create_combined_dataframe(treated_track_data)
    print(f"  ✓ Loaded {len(untreated_track_df)} tracks (untreated), {len(treated_track_df)} tracks (treated)")
    
    for cluster_id in unique_clusters:
        print(f"\n  Cluster {cluster_id}:")
        
        # Get data for this cluster at ROI level
        u_mask = df_untreated['cluster'] == cluster_id
        t_mask = df_treated['cluster'] == cluster_id
        
        df_u_cluster = df_untreated[u_mask]
        df_t_cluster = df_treated[t_mask]
        
        print(f"    ROI level - Untreated: {len(df_u_cluster)} ROIs, Treated: {len(df_t_cluster)} ROIs")
        
        # Calculate metric changes at ROI level
        cluster_changes = {'cluster': cluster_id}
        wasserstein_distances_roi = []
        wasserstein_distances_track = []
        
        if len(df_u_cluster) > 0 and len(df_t_cluster) > 0:
            for feature in valid_features:
                if feature in df_u_cluster.columns and feature in df_t_cluster.columns:
                    val_u = df_u_cluster[feature].mean()
                    val_t = df_t_cluster[feature].mean()
                    
                    # Get distributions for Wasserstein distance at ROI level
                    u_dist = df_u_cluster[feature].dropna().values
                    t_dist = df_t_cluster[feature].dropna().values
                    
                    # Calculate Wasserstein distance (works with any distribution shape)
                    if len(u_dist) > 0 and len(t_dist) > 0:
                        wd_roi = wasserstein_distance(u_dist, t_dist)
                        wasserstein_distances_roi.append(wd_roi)
                    
                    # Calculate fold change for reference
                    if val_u != 0 and np.isfinite(val_u) and np.isfinite(val_t):
                        fold_change = val_t / val_u
                        pct_change = ((val_t - val_u) / abs(val_u)) * 100
                    else:
                        fold_change = np.nan
                        pct_change = np.nan
                    
                    cluster_changes[f'{feature}_untreated'] = val_u
                    cluster_changes[f'{feature}_treated'] = val_t
                    cluster_changes[f'{feature}_fold_change'] = fold_change
                    cluster_changes[f'{feature}_pct_change'] = pct_change
                    cluster_changes[f'{feature}_wasserstein'] = wd_roi if 'wd_roi' in locals() else np.nan
        
        # Calculate overall ROI-level change metric (mean Wasserstein distance)
        if wasserstein_distances_roi:
            cluster_sensitivity_roi[cluster_id] = np.mean(wasserstein_distances_roi)
            print(f"    ROI Change Score (mean Wasserstein): {cluster_sensitivity_roi[cluster_id]:.4f}")
        
        # Track-level analysis
        # Find tracks that belong to ROIs in this cluster
        u_roi_names = df_u_cluster['full_roi_name'].unique()
        t_roi_names = df_t_cluster['full_roi_name'].unique()
        
        # Get track data for these ROIs
        u_track_cluster = untreated_track_df[untreated_track_df['full_roi_name'].isin(u_roi_names)]
        t_track_cluster = treated_track_df[treated_track_df['full_roi_name'].isin(t_roi_names)]
        
        print(f"    Track level - Untreated: {len(u_track_cluster)} tracks, Treated: {len(t_track_cluster)} tracks")
        
        if len(u_track_cluster) > 0 and len(t_track_cluster) > 0:
            for feature in valid_features:
                if feature in u_track_cluster.columns and feature in t_track_cluster.columns:
                    u_track_dist = u_track_cluster[feature].dropna().values
                    t_track_dist = t_track_cluster[feature].dropna().values
                    
                    if len(u_track_dist) > 0 and len(t_track_dist) > 0:
                        wd_track = wasserstein_distance(u_track_dist, t_track_dist)
                        wasserstein_distances_track.append(wd_track)
        
        # Calculate overall track-level change metric
        if wasserstein_distances_track:
            cluster_sensitivity_track[cluster_id] = np.mean(wasserstein_distances_track)
            print(f"    Track Change Score (mean Wasserstein): {cluster_sensitivity_track[cluster_id]:.4f}")
        
        metric_changes[cluster_id] = cluster_changes
        change_summary.append(cluster_changes)
    
    # Create DataFrame for easy viewing
    df_changes = pd.DataFrame(change_summary)
    
    # Save to CSV
    df_changes.to_csv(output_folder / f"metric_changes_per_cluster_{untreated_id}_vs_{treated_id}.csv", 
                     index=False)
    print(f"\n  ✓ Saved metric changes to CSV")
    
    # ========================================================================
    # Figure 1: Top changing metrics per cluster with fold changes
    # ========================================================================
    fig, axes = plt.subplots(len(unique_clusters), 1, figsize=(14, 5*len(unique_clusters)))
    if len(unique_clusters) == 1:
        axes = [axes]
    
    for idx, cluster_id in enumerate(unique_clusters):
        cluster_data = metric_changes[cluster_id]
        
        # Get fold changes for all features
        fold_changes = {}
        for feature in valid_features:
            fc_key = f'{feature}_fold_change'
            if fc_key in cluster_data:
                fold_changes[feature] = cluster_data[fc_key]
        
        # Filter out NaN and sort by absolute fold change
        fold_changes = {k: v for k, v in fold_changes.items() if not np.isnan(v) and np.isfinite(v)}
        fold_changes = dict(sorted(fold_changes.items(), key=lambda x: abs(np.log2(x[1])) if x[1] > 0 else 0, reverse=True)[:20])
        
        if fold_changes:
            # Plot fold changes on log scale
            features = list(fold_changes.keys())
            fc_values = list(fold_changes.values())
            
            # Log2 fold change for visualization
            log2_fc = [np.log2(fc) if fc > 0 else 0 for fc in fc_values]
            
            colors = ['red' if fc > 1 else 'blue' for fc in log2_fc]
            
            axes[idx].barh(features, log2_fc, color=colors, edgecolor='black', linewidth=1.0, alpha=0.8)
            axes[idx].axvline(x=0, color='black', linestyle='-', linewidth=1.5)
            axes[idx].set_xlabel('Log2(Fold Change)', fontsize=FONT_SIZES['label'], fontweight='bold')
            score_roi = cluster_sensitivity_roi.get(cluster_id, 0)
            score_track = cluster_sensitivity_track.get(cluster_id, 0)
            axes[idx].set_title(f'Cluster {cluster_id} - Top 20 Metrics (ROI WD: {score_roi:.4f}, Track WD: {score_track:.4f})', 
                              fontsize=FONT_SIZES['label'], fontweight='bold')
            axes[idx].grid(axis='x', alpha=0.3)
        else:
            axes[idx].text(0.5, 0.5, f'No valid metric changes for Cluster {cluster_id}', 
                         ha='center', va='center', transform=axes[idx].transAxes)
            axes[idx].set_title(f'Cluster {cluster_id} - No Changes', fontsize=FONT_SIZES['label'], fontweight='bold')
    
    plt.tight_layout()
    plt.savefig(output_folder / f"02a_metric_fold_changes_{untreated_id}_vs_{treated_id}.png", 
               dpi=300, bbox_inches='tight')
    plt.close()
    print(f"  ✓ Saved: 02a_metric_fold_changes_{untreated_id}_vs_{treated_id}.png")
    
    # ========================================================================
    # Figure 2: Cluster sensitivity comparison (Wasserstein distance)
    # ========================================================================
    if cluster_sensitivity_roi or cluster_sensitivity_track:
        fig, ax = plt.subplots(figsize=(12, 6))
        
        clusters = sorted(set(list(cluster_sensitivity_roi.keys()) + list(cluster_sensitivity_track.keys())))
        roi_scores = [cluster_sensitivity_roi.get(c, 0) for c in clusters]
        track_scores = [cluster_sensitivity_track.get(c, 0) for c in clusters]
        
        x = np.arange(len(clusters))
        width = 0.35
        
        bars1 = ax.bar(x - width/2, roi_scores, width, label='ROI-level', 
                       color='#3498db', edgecolor='black', linewidth=1.5, alpha=0.8)
        bars2 = ax.bar(x + width/2, track_scores, width, label='Track-level', 
                       color='#E74C3C', edgecolor='black', linewidth=1.5, alpha=0.8)
        
        ax.set_ylabel('Wasserstein Distance (Change Metric)', fontsize=FONT_SIZES['label'], fontweight='bold')
        ax.set_xlabel('Cluster', fontsize=FONT_SIZES['label'], fontweight='bold')
        ax.set_title(f'Treatment Response Sensitivity by Cluster (Wasserstein Distance)\n{untreated_id} vs {treated_id}', 
                    fontsize=FONT_SIZES['tick'], fontweight='bold')
        ax.set_xticks(x)
        ax.set_xticklabels([f'Cluster {c}' for c in clusters])
        ax.legend(fontsize=FONT_SIZES['label'])
        ax.grid(axis='y', alpha=0.3)
        
        # Add value labels on bars
        for bars in [bars1, bars2]:
            for bar in bars:
                height = bar.get_height()
                ax.text(bar.get_x() + bar.get_width()/2., height,
                       f'{height:.4f}', ha='center', va='bottom', fontweight='bold', fontsize=FONT_SIZES['tick'])
        
        plt.tight_layout()
        plt.savefig(output_folder / f"02b_cluster_sensitivity_wasserstein_{untreated_id}_vs_{treated_id}.png", 
                   dpi=300, bbox_inches='tight')
        plt.close()
        print(f"  ✓ Saved: 02b_cluster_sensitivity_wasserstein_{untreated_id}_vs_{treated_id}.png")
    
    # ========================================================================
    # Figure 3: ROI-level histograms of top changing metrics per cluster (8 metrics)
    # ========================================================================
    for cluster_id in unique_clusters:
        cluster_data = metric_changes[cluster_id]
        
        # Get top 8 changing features by Wasserstein distance
        wasserstein_scores = {}
        for feature in valid_features:
            wd_key = f'{feature}_wasserstein'
            if wd_key in cluster_data:
                wasserstein_scores[feature] = cluster_data[wd_key]
        
        wasserstein_scores = {k: v for k, v in wasserstein_scores.items() if not np.isnan(v) and np.isfinite(v)}
        wasserstein_scores = dict(sorted(wasserstein_scores.items(), key=lambda x: x[1], reverse=True)[:8])
        
        if wasserstein_scores:
            fig, axes = plt.subplots(2, 4, figsize=(20, 10))
            axes = axes.flatten()
            
            for idx, feature in enumerate(wasserstein_scores.keys()):
                u_mask = df_untreated['cluster'] == cluster_id
                t_mask = df_treated['cluster'] == cluster_id
                
                u_data = df_untreated[u_mask][feature].dropna()
                t_data = df_treated[t_mask][feature].dropna()
                
                # Use same x-axis for before and after
                data_min = min(u_data.min(), t_data.min()) if len(u_data) > 0 and len(t_data) > 0 else 0
                data_max = max(u_data.max(), t_data.max()) if len(u_data) > 0 and len(t_data) > 0 else 1
                bins = np.linspace(data_min, data_max, 20)
                
                axes[idx].hist(u_data, bins=bins, alpha=0.6, label=f'{untreated_id} (n={len(u_data)})', 
                              color='#3498db', edgecolor='black', linewidth=1)
                axes[idx].hist(t_data, bins=bins, alpha=0.6, label=f'{treated_id} (n={len(t_data)})', 
                              color='#E74C3C', edgecolor='black', linewidth=1)
                
                axes[idx].set_xlabel(feature, fontsize=FONT_SIZES['tick'], fontweight='bold')
                axes[idx].set_ylabel('Frequency (ROIs)', fontsize=FONT_SIZES['tick'], fontweight='bold')
                
                wd = wasserstein_scores[feature]
                axes[idx].set_title(f'{feature}\nWasserstein: {wd:.4f}', fontsize=FONT_SIZES['tick'], fontweight='bold')
                axes[idx].legend(fontsize=FONT_SIZES['annotation'])
                axes[idx].grid(axis='y', alpha=0.3)
            
            fig.suptitle(f'Cluster {cluster_id} - Top 8 ROI-level Metrics (shared x-axis)\n{untreated_id} vs {treated_id}', 
                        fontsize=FONT_SIZES['tick'], fontweight='bold', y=1.00)
            plt.tight_layout()
            plt.savefig(output_folder / f"02c_roi_histograms_cluster{cluster_id}_{untreated_id}_vs_{treated_id}.png", 
                       dpi=300, bbox_inches='tight')
            plt.close()
            print(f"  ✓ Saved: 02c_roi_histograms_cluster{cluster_id}_{untreated_id}_vs_{treated_id}.png")
    
    # ========================================================================
    # Figure 4: Track-level histograms of top changing metrics per cluster (8 metrics)
    # ========================================================================
    for cluster_id in unique_clusters:
        u_roi_names = df_untreated[df_untreated['cluster'] == cluster_id]['full_roi_name'].unique()
        t_roi_names = df_treated[df_treated['cluster'] == cluster_id]['full_roi_name'].unique()
        
        u_track_cluster = untreated_track_df[untreated_track_df['full_roi_name'].isin(u_roi_names)]
        t_track_cluster = treated_track_df[treated_track_df['full_roi_name'].isin(t_roi_names)]
        
        if len(u_track_cluster) > 0 and len(t_track_cluster) > 0:
            # Get top 8 changing features
            wasserstein_scores = {}
            for feature in valid_features:
                if feature in u_track_cluster.columns and feature in t_track_cluster.columns:
                    u_dist = u_track_cluster[feature].dropna().values
                    t_dist = t_track_cluster[feature].dropna().values
                    
                    if len(u_dist) > 0 and len(t_dist) > 0:
                        from scipy.stats import wasserstein_distance
                        wd = wasserstein_distance(u_dist, t_dist)
                        wasserstein_scores[feature] = wd
            
            wasserstein_scores = dict(sorted(wasserstein_scores.items(), key=lambda x: x[1], reverse=True)[:8])
            
            if wasserstein_scores:
                fig, axes = plt.subplots(2, 4, figsize=(20, 10))
                axes = axes.flatten()
                
                for idx, feature in enumerate(wasserstein_scores.keys()):
                    u_data = u_track_cluster[feature].dropna()
                    t_data = t_track_cluster[feature].dropna()
                    
                    # Use same x-axis for before and after
                    data_min = min(u_data.min(), t_data.min()) if len(u_data) > 0 and len(t_data) > 0 else 0
                    data_max = max(u_data.max(), t_data.max()) if len(u_data) > 0 and len(t_data) > 0 else 1
                    bins = np.linspace(data_min, data_max, 25)
                    
                    axes[idx].hist(u_data, bins=bins, alpha=0.6, label=f'{untreated_id} (n={len(u_data)})', 
                                  color='#3498db', edgecolor='black', linewidth=1)
                    axes[idx].hist(t_data, bins=bins, alpha=0.6, label=f'{treated_id} (n={len(t_data)})', 
                                  color='#E74C3C', edgecolor='black', linewidth=1)
                    
                    axes[idx].set_xlabel(feature, fontsize=FONT_SIZES['tick'], fontweight='bold')
                    axes[idx].set_ylabel('Frequency (Tracks)', fontsize=FONT_SIZES['tick'], fontweight='bold')
                    
                    wd = wasserstein_scores[feature]
                    axes[idx].set_title(f'{feature}\nWasserstein: {wd:.4f}', fontsize=FONT_SIZES['tick'], fontweight='bold')
                    axes[idx].legend(fontsize=FONT_SIZES['annotation'])
                    axes[idx].grid(axis='y', alpha=0.3)
                
                fig.suptitle(f'Cluster {cluster_id} - Top 8 Track-level Metrics (shared x-axis)\n{untreated_id} vs {treated_id}', 
                            fontsize=FONT_SIZES['tick'], fontweight='bold', y=1.00)
                plt.tight_layout()
                plt.savefig(output_folder / f"02d_track_histograms_cluster{cluster_id}_{untreated_id}_vs_{treated_id}.png", 
                           dpi=300, bbox_inches='tight')
                plt.close()
                print(f"  ✓ Saved: 02d_track_histograms_cluster{cluster_id}_{untreated_id}_vs_{treated_id}.png")
    
    return metric_changes


def analyze_cluster_metrics_in_depth(untreated_id, treated_id, df_untreated, df_treated,
                                     X_umap_untreated, X_umap_treated,
                                     valid_features, output_folder):
    """
    Create metric-colored UMAPs to visualize how metrics differ across clusters and treatments.
    This helps understand WHY clusters react differently to treatment.
    
    Parameters:
    -----------
    untreated_id, treated_id : str
        Patient IDs
    df_untreated, df_treated : pd.DataFrame
        Patient data with cluster assignments
    X_umap_untreated, X_umap_treated : np.ndarray
        UMAP embeddings
    valid_features : list
        All valid feature names
    output_folder : Path
        Output directory
    """
    print("\n" + "-"*80)
    print("IN-DEPTH CLUSTER METRICS ANALYSIS")
    print("-"*80)
    
    from scipy.stats import wasserstein_distance
    
    # Get unique clusters
    unique_clusters = sorted(set(df_untreated['cluster'].unique()) | set(df_treated['cluster'].unique()))
    unique_clusters = [c for c in unique_clusters if c != -1]
    
    # ========================================================================
    # Select top 12 metrics that show the most variation between clusters
    # ========================================================================
    print("\n  Finding top discriminative metrics...")
    
    metric_variance = {}
    for feature in valid_features:
        if feature in df_untreated.columns and feature in df_treated.columns:
            u_data = df_untreated[feature].dropna()
            t_data = df_treated[feature].dropna()
            
            # Combine all data and calculate variation
            all_data = pd.concat([u_data, t_data])
            if len(all_data) > 0 and all_data.std() > 0:
                # Score: combination of std and mean difference
                metric_variance[feature] = all_data.std() + abs(u_data.mean() - t_data.mean())
    
    # Get top 12 metrics
    top_metrics = sorted(metric_variance.items(), key=lambda x: x[1], reverse=True)[:12]
    top_metrics = [m[0] for m in top_metrics]
    print(f"  ✓ Selected top 12 metrics: {', '.join(top_metrics[:3])}...")
    
    # ========================================================================
    # Create metric-colored UMAPs (6 metrics for untreated, 6 for treated)
    # ========================================================================
    for idx, feature in enumerate(top_metrics[:6]):
        fig, axes = plt.subplots(1, 2, figsize=(16, 7))
        
        # Untreated
        if feature in df_untreated.columns:
            scatter = axes[0].scatter(X_umap_untreated[:, 0], X_umap_untreated[:, 1],
                                    c=df_untreated[feature].values, s=100, cmap='RdYlBu_r',
                                    edgecolors='black', linewidth=0.5, alpha=0.8)
            cbar = plt.colorbar(scatter, ax=axes[0])
            cbar.set_label(feature, fontsize=FONT_SIZES['label'], fontweight='bold')
            axes[0].set_xlabel('UMAP 1', fontsize=FONT_SIZES['label'], fontweight='bold')
            axes[0].set_ylabel('UMAP 2', fontsize=FONT_SIZES['label'], fontweight='bold')
            axes[0].set_title(f'{untreated_id} (Untreated)\nColored by {feature}', 
                            fontsize=FONT_SIZES['tick'], fontweight='bold')
            axes[0].grid(True, alpha=0.3)
        
        # Treated
        if feature in df_treated.columns:
            scatter = axes[1].scatter(X_umap_treated[:, 0], X_umap_treated[:, 1],
                                    c=df_treated[feature].values, s=100, cmap='RdYlBu_r',
                                    edgecolors='black', linewidth=0.5, alpha=0.8)
            cbar = plt.colorbar(scatter, ax=axes[1])
            cbar.set_label(feature, fontsize=FONT_SIZES['label'], fontweight='bold')
            axes[1].set_xlabel('UMAP 1', fontsize=FONT_SIZES['label'], fontweight='bold')
            axes[1].set_ylabel('UMAP 2', fontsize=FONT_SIZES['label'], fontweight='bold')
            axes[1].set_title(f'{treated_id} (Treated)\nColored by {feature}', 
                            fontsize=FONT_SIZES['tick'], fontweight='bold')
            axes[1].grid(True, alpha=0.3)
        
        fig.suptitle(f'Metric Distribution: {feature}\n{untreated_id} vs {treated_id}', 
                    fontsize=FONT_SIZES['subtitle'], fontweight='bold')
        plt.tight_layout()
        plt.savefig(output_folder / f"03a_metric_umap_{idx+1:02d}_{feature}_{untreated_id}_vs_{treated_id}.png",
                   dpi=300, bbox_inches='tight')
        plt.close()
        print(f"  ✓ Saved: 03a_metric_umap_{idx+1:02d}_{feature}...")
    
    # ========================================================================
    # Metric differences between clusters (heatmap)
    # ========================================================================
    print("\n  Creating metric difference heatmap...")
    
    metric_diff_data = []
    for cluster_id in unique_clusters:
        u_cluster = df_untreated[df_untreated['cluster'] == cluster_id]
        t_cluster = df_treated[df_treated['cluster'] == cluster_id]
        
        cluster_diffs = {'cluster': f'C{cluster_id}'}
        
        for feature in top_metrics:
            if len(u_cluster) > 0 and len(t_cluster) > 0:
                if feature in u_cluster.columns and feature in t_cluster.columns:
                    u_val = u_cluster[feature].mean()
                    t_val = t_cluster[feature].mean()
                    
                    if u_val != 0 and np.isfinite(u_val) and np.isfinite(t_val):
                        # Percent change
                        pct_change = ((t_val - u_val) / abs(u_val)) * 100
                    else:
                        pct_change = 0
                    
                    cluster_diffs[feature] = pct_change
        
        metric_diff_data.append(cluster_diffs)
    
    df_metric_diff = pd.DataFrame(metric_diff_data).set_index('cluster')
    
    # Create heatmap
    fig, ax = plt.subplots(figsize=(16, 6))
    sns.heatmap(df_metric_diff, annot=True, fmt='.1f', cmap='RdBu_r', center=0,
               cbar_kws={'label': '% Change (Treated vs Untreated)'}, ax=ax,
               vmin=-100, vmax=100, linewidths=1, linecolor='black', 
               annot_kws={'fontsize': 10, 'fontweight': 'bold'})
    ax.set_xlabel('Top Metrics', fontsize=FONT_SIZES['label'], fontweight='bold')
    ax.set_ylabel('Cluster', fontsize=FONT_SIZES['label'], fontweight='bold')
    ax.set_title(f'Metric Changes per Cluster: {untreated_id} vs {treated_id}\n(% change when treated)', 
                fontsize=FONT_SIZES['tick'], fontweight='bold')
    
    plt.tight_layout()
    plt.savefig(output_folder / f"03b_metric_diff_heatmap_{untreated_id}_vs_{treated_id}.png",
               dpi=300, bbox_inches='tight')
    plt.close()
    print(f"  ✓ Saved: 03b_metric_diff_heatmap_{untreated_id}_vs_{treated_id}.png")
    
    return top_metrics


def analyze_patient_similarity_in_clusters(untreated_id, treated_id, df_untreated, df_treated,
                                          valid_features, output_folder):
    """
    Analyze how similar each patient is within each cluster using Wasserstein distance.
    This helps understand if one patient is more homogeneous within clusters.
    
    Parameters:
    -----------
    untreated_id, treated_id : str
        Patient IDs
    df_untreated, df_treated : pd.DataFrame
        Patient data with cluster assignments
    valid_features : list
        All valid feature names
    output_folder : Path
        Output directory
    """
    print("\n" + "-"*80)
    print("PATIENT SIMILARITY WITHIN CLUSTERS ANALYSIS")
    print("-"*80)
    
    from scipy.stats import wasserstein_distance
    
    # Get unique clusters
    unique_clusters = sorted(set(df_untreated['cluster'].unique()) | set(df_treated['cluster'].unique()))
    unique_clusters = [c for c in unique_clusters if c != -1]
    
    # Calculate within-cluster consistency for each patient
    print(f"\n  Calculating within-cluster similarity for each patient...")
    
    patient_consistency = {
        untreated_id: {},
        treated_id: {}
    }
    
    # For each cluster, calculate how similar ROIs are within that cluster
    # Using average pairwise Wasserstein distance as a measure of homogeneity
    for cluster_id in unique_clusters:
        u_cluster = df_untreated[df_untreated['cluster'] == cluster_id]
        t_cluster = df_treated[df_treated['cluster'] == cluster_id]
        
        # Calculate consistency for untreated
        if len(u_cluster) > 1:
            wasserstein_distances = []
            for feature in valid_features:
                if feature in u_cluster.columns:
                    data = u_cluster[feature].dropna().values
                    if len(data) > 1:
                        # Split into two halves and compare
                        half = len(data) // 2
                        wd = wasserstein_distance(data[:half], data[half:])
                        wasserstein_distances.append(wd)
            
            if wasserstein_distances:
                consistency = np.mean(wasserstein_distances)
                patient_consistency[untreated_id][f'C{cluster_id}'] = consistency
        
        # Calculate consistency for treated
        if len(t_cluster) > 1:
            wasserstein_distances = []
            for feature in valid_features:
                if feature in t_cluster.columns:
                    data = t_cluster[feature].dropna().values
                    if len(data) > 1:
                        half = len(data) // 2
                        wd = wasserstein_distance(data[:half], data[half:])
                        wasserstein_distances.append(wd)
            
            if wasserstein_distances:
                consistency = np.mean(wasserstein_distances)
                patient_consistency[treated_id][f'C{cluster_id}'] = consistency
    
    # Create visualization
    fig, ax = plt.subplots(figsize=(12, 6))
    
    patients = [untreated_id, treated_id]
    clusters_list = sorted(set(list(patient_consistency[untreated_id].keys()) + 
                               list(patient_consistency[treated_id].keys())))
    
    x = np.arange(len(clusters_list))
    width = 0.35
    
    u_consistency = [patient_consistency[untreated_id].get(c, 0) for c in clusters_list]
    t_consistency = [patient_consistency[treated_id].get(c, 0) for c in clusters_list]
    
    bars1 = ax.bar(x - width/2, u_consistency, width, label=untreated_id,
                  color='#3498db', edgecolor='black', linewidth=1.5, alpha=0.8)
    bars2 = ax.bar(x + width/2, t_consistency, width, label=treated_id,
                  color='#e74c3c', edgecolor='black', linewidth=1.5, alpha=0.8)
    
    ax.set_ylabel('Within-Cluster Homogeneity\n(Lower = More Similar)', fontsize=FONT_SIZES['label'], fontweight='bold')
    ax.set_xlabel('Cluster', fontsize=FONT_SIZES['label'], fontweight='bold')
    ax.set_title(f'Patient Homogeneity within Clusters: {untreated_id} vs {treated_id}\n' +
                'Measured as mean Wasserstein distance between subpopulations',
                fontsize=FONT_SIZES['tick'], fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(clusters_list)
    ax.legend(fontsize=FONT_SIZES['label'])
    ax.grid(axis='y', alpha=0.3)
    
    # Add value labels
    for bars in [bars1, bars2]:
        for bar in bars:
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height,
                   f'{height:.3f}', ha='center', va='bottom', fontsize=FONT_SIZES['tick'], fontweight='bold')
    
    plt.tight_layout()
    plt.savefig(output_folder / f"04_patient_homogeneity_{untreated_id}_vs_{treated_id}.png",
               dpi=300, bbox_inches='tight')
    plt.close()
    print(f"  ✓ Saved: 04_patient_homogeneity_{untreated_id}_vs_{treated_id}.png")
    
    # Also save detailed table
    summary_data = []
    for cluster in clusters_list:
        summary_data.append({
            'Cluster': cluster,
            f'{untreated_id}_Homogeneity': patient_consistency[untreated_id].get(cluster, np.nan),
            f'{treated_id}_Homogeneity': patient_consistency[treated_id].get(cluster, np.nan),
            'Difference': patient_consistency[treated_id].get(cluster, 0) - patient_consistency[untreated_id].get(cluster, 0)
        })
    
    df_summary = pd.DataFrame(summary_data)
    df_summary.to_csv(output_folder / f"patient_homogeneity_{untreated_id}_vs_{treated_id}.csv", index=False)
    print(f"  ✓ Saved: patient_homogeneity_{untreated_id}_vs_{treated_id}.csv")
    
    return patient_consistency


def analyze_cluster_response_profiles(untreated_id, treated_id, df_untreated, df_treated,
                                     valid_features, output_folder):
    """
    Create comprehensive cluster response profiles showing which metrics drive treatment response.
    
    Parameters:
    -----------
    untreated_id, treated_id : str
        Patient IDs
    df_untreated, df_treated : pd.DataFrame
        Patient data with cluster assignments
    valid_features : list
        All valid feature names
    output_folder : Path
        Output directory
    """
    print("\n" + "-"*80)
    print("CLUSTER RESPONSE PROFILES")
    print("-"*80)
    
    from scipy.stats import wasserstein_distance
    
    # Get unique clusters
    unique_clusters = sorted(set(df_untreated['cluster'].unique()) | set(df_treated['cluster'].unique()))
    unique_clusters = [c for c in unique_clusters if c != -1]
    
    # For each cluster, identify which metrics change most
    print(f"\n  Analyzing metric response profiles...")
    
    cluster_profiles = {}
    
    for cluster_id in unique_clusters:
        u_cluster = df_untreated[df_untreated['cluster'] == cluster_id]
        t_cluster = df_treated[df_treated['cluster'] == cluster_id]
        
        if len(u_cluster) == 0 or len(t_cluster) == 0:
            continue
        
        # Calculate Wasserstein distance for each metric
        metric_responses = {}
        
        for feature in valid_features:
            if feature in u_cluster.columns and feature in t_cluster.columns:
                u_data = u_cluster[feature].dropna().values
                t_data = t_cluster[feature].dropna().values
                
                if len(u_data) > 0 and len(t_data) > 0:
                    wd = wasserstein_distance(u_data, t_data)
                    metric_responses[feature] = wd
        
        # Sort by response magnitude
        sorted_metrics = sorted(metric_responses.items(), key=lambda x: x[1], reverse=True)
        cluster_profiles[cluster_id] = sorted_metrics
        
        print(f"    Cluster {cluster_id}:")
        for metric, wd in sorted_metrics[:5]:
            print(f"      {metric}: {wd:.4f}")
    
    # Create comparison figure showing top metrics per cluster
    fig, axes = plt.subplots(1, len(unique_clusters), figsize=(6*len(unique_clusters), 6))
    if len(unique_clusters) == 1:
        axes = [axes]
    
    for idx, cluster_id in enumerate(unique_clusters):
        # Skip if cluster doesn't have data in both conditions
        if cluster_id not in cluster_profiles:
            continue
            
        sorted_metrics = cluster_profiles[cluster_id][:15]  # Top 15 metrics
        
        if sorted_metrics:
            metrics = [m[0] for m in sorted_metrics]
            responses = [m[1] for m in sorted_metrics]
            
            colors = plt.cm.viridis(np.linspace(0, 1, len(metrics)))
            
            axes[idx].barh(metrics, responses, color=colors, edgecolor='black', 
                          linewidth=1, alpha=0.8)
            axes[idx].set_xlabel('Wasserstein Distance (Treatment Effect)', fontsize=FONT_SIZES['label'], fontweight='bold')
            axes[idx].set_title(f'Cluster {cluster_id}\nMetric Response Profile', 
                              fontsize=FONT_SIZES['label'], fontweight='bold')
            axes[idx].grid(axis='x', alpha=0.3)
    
    fig.suptitle(f'Metric Response Profiles by Cluster: {untreated_id} vs {treated_id}\n' +
                'Which metrics respond most to treatment in each cluster?',
                fontsize=FONT_SIZES['subtitle'], fontweight='bold')
    plt.tight_layout()
    plt.savefig(output_folder / f"05_cluster_response_profiles_{untreated_id}_vs_{treated_id}.png",
               dpi=300, bbox_inches='tight')
    plt.close()
    print(f"  ✓ Saved: 05_cluster_response_profiles_{untreated_id}_vs_{treated_id}.png")
    
    return cluster_profiles


def analyze_treatment_pair_with_main_clusters(untreated_id, treated_id, 
                                              main_analysis_results, output_folder, analysis_folder):
    """
    Compare treated vs untreated patients using their cluster assignments from main cohort.
    Both patients are already in the main analysis results with cluster labels.
    
    Parameters:
    -----------
    untreated_id : str
        Untreated patient ID (e.g., '3A', '4A', '9A')
    treated_id : str
        Treated patient ID (e.g., '3B', '4B', '9B')
    main_analysis_results : dict
        Results from main flt_cluster_analysis
    output_folder : Path
        Output directory for results
    analysis_folder : str
        Path to data folder (for loading track data)
        
    Returns:
    --------
    dict : Treatment comparison results
    """
    print("\n" + "="*80)
    print(f"ANALYZING TREATMENT PAIR: {untreated_id} (untreated) vs {treated_id} (treated)")
    print(f"Using main cohort cluster assignments")
    print("="*80)
    
    comparison_output = output_folder / f"comparison_{untreated_id}_vs_{treated_id}"
    comparison_output.mkdir(parents=True, exist_ok=True)
    
    # Extract treatment pair from main analysis
    pair_data = extract_treatment_pair_from_main(untreated_id, treated_id, main_analysis_results)
    
    df_untreated, X_umap_untreated, clusters_untreated = pair_data['untreated']
    df_treated, X_umap_treated, clusters_treated = pair_data['treated']
    
    # Get main cohort data for comparison
    X_umap_main = main_analysis_results['umap']['X_umap']
    cluster_labels_main = main_analysis_results['umap']['cluster_labels']
    valid_features = main_analysis_results['valid_features']
    
    # Create comparative visualizations
    create_treatment_comparison_plots_main_clusters(
        untreated_id, treated_id,
        X_umap_main, cluster_labels_main,
        X_umap_untreated, X_umap_treated,
        df_untreated, df_treated,
        comparison_output
    )
    
    # Analyze metric changes per cluster
    metric_changes = analyze_metric_changes_per_cluster(
        untreated_id, treated_id,
        df_untreated, df_treated,
        valid_features, analysis_folder, comparison_output
    )
    
    # NEW: In-depth cluster metrics analysis (metric-colored UMAPs and heatmaps)
    top_metrics = analyze_cluster_metrics_in_depth(
        untreated_id, treated_id,
        df_untreated, df_treated,
        X_umap_untreated, X_umap_treated,
        valid_features, comparison_output
    )
    
    # NEW: Patient similarity analysis within clusters
    patient_consistency = analyze_patient_similarity_in_clusters(
        untreated_id, treated_id,
        df_untreated, df_treated,
        valid_features, comparison_output
    )
    
    # NEW: Cluster response profiles
    cluster_profiles = analyze_cluster_response_profiles(
        untreated_id, treated_id,
        df_untreated, df_treated,
        valid_features, comparison_output
    )
    
    # Save detailed comparison results
    save_treatment_comparison_results(
        untreated_id, treated_id,
        df_untreated, df_treated,
        comparison_output
    )
    
    print(f"\n✓ Comparison complete")
    print(f"  Results saved to: {comparison_output}")
    
    return {
        'untreated_id': untreated_id,
        'treated_id': treated_id,
        'X_umap_untreated': X_umap_untreated,
        'X_umap_treated': X_umap_treated,
        'clusters_untreated': clusters_untreated,
        'clusters_treated': clusters_treated,
        'df_untreated': df_untreated,
        'df_treated': df_treated,
        'metric_changes': metric_changes,
        'top_metrics': top_metrics,
        'patient_consistency': patient_consistency,
        'cluster_profiles': cluster_profiles,
        'X_umap_main': X_umap_main,
        'cluster_labels_main': cluster_labels_main,
        'output_folder': comparison_output
    }


def create_treatment_comparison_plots_main_clusters(untreated_id, treated_id, 
                                                   X_umap_main, cluster_labels_main,
                                                   X_umap_untreated, X_umap_treated,
                                                   df_untreated, df_treated, output_folder):
    """
    Create comparative visualizations for treated vs untreated using main cohort clusters.
    
    Parameters:
    -----------
    untreated_id : str
        Untreated patient ID
    treated_id : str
        Treated patient ID
    X_umap_main : np.ndarray
        Main cohort UMAP coordinates
    cluster_labels_main : np.ndarray
        Main cohort cluster labels
    X_umap_untreated : np.ndarray
        Untreated patient UMAP coordinates
    X_umap_treated : np.ndarray
        Treated patient UMAP coordinates
    df_untreated : pd.DataFrame
        Untreated patient mapped data
    df_treated : pd.DataFrame
        Treated patient mapped data
    output_folder : Path
        Output directory
    """
    print("\n" + "-"*80)
    print("CREATING TREATMENT COMPARISON VISUALIZATIONS")
    print("-"*80)
    
    # ========================================================================
    # Figure 1: Three-panel UMAP showing main clusters, untreated, and treated
    # ========================================================================
    fig, axes = plt.subplots(1, 3, figsize=(22, 7))
    
    # Panel 1: Main cohort clusters
    unique_clusters = sorted(set(cluster_labels_main))
    colors = plt.cm.tab10(np.linspace(0, 1, max(len(unique_clusters), 10)))
    
    for cluster_id in unique_clusters:
        if cluster_id == -1:
            label = 'Noise'
            marker = 'x'
            s = 50
            alpha = 0.4
            color_idx = 0
        else:
            label = f'C{cluster_id}'
            marker = 'o'
            s = 40
            alpha = 0.6
            color_idx = cluster_id
        
        mask = cluster_labels_main == cluster_id
        axes[0].scatter(X_umap_main[mask, 0], X_umap_main[mask, 1], 
                       label=label, s=s, alpha=alpha, marker=marker, 
                       edgecolors='black', linewidth=0.3, color=colors[color_idx])
    
    axes[0].set_xlabel('UMAP 1', fontsize=FONT_SIZES['label'], fontweight='bold')
    axes[0].set_ylabel('UMAP 2', fontsize=FONT_SIZES['label'], fontweight='bold')
    axes[0].set_title('Main Cohort Clusters\n(Excludes 1A, 5A)', fontsize=FONT_SIZES['tick'], fontweight='bold')
    axes[0].legend(fontsize=FONT_SIZES['tick'], loc='best', ncol=2)
    axes[0].grid(True, alpha=0.3)
    
    # Panel 2: Untreated patient mapped to main clusters
    unique_clusters_u = sorted(set(df_untreated['cluster'].unique()))
    
    for cluster_id in unique_clusters_u:
        if cluster_id == -1:
            label = 'Noise'
            marker = 'x'
            s = 70
            color_idx = 0
        else:
            label = f'C{cluster_id}'
            marker = 'o'
            s = 70
            color_idx = cluster_id
        
        mask = df_untreated['cluster'].values == cluster_id
        axes[1].scatter(X_umap_untreated[mask, 0], X_umap_untreated[mask, 1], 
                       label=label, s=s, alpha=0.7, marker=marker, 
                       edgecolors='black', linewidth=0.5, color=colors[color_idx])
    
    axes[1].set_xlabel('UMAP 1', fontsize=FONT_SIZES['label'], fontweight='bold')
    axes[1].set_ylabel('UMAP 2', fontsize=FONT_SIZES['label'], fontweight='bold')
    axes[1].set_title(f'{untreated_id} (Untreated)\nMapped to Main Clusters', fontsize=FONT_SIZES['tick'], fontweight='bold')
    axes[1].legend(fontsize=FONT_SIZES['tick'], loc='best', ncol=2)
    axes[1].grid(True, alpha=0.3)
    
    # Panel 3: Treated patient mapped to main clusters
    unique_clusters_t = sorted(set(df_treated['cluster'].unique()))
    
    for cluster_id in unique_clusters_t:
        if cluster_id == -1:
            label = 'Noise'
            marker = 'x'
            s = 70
            color_idx = 0
        else:
            label = f'C{cluster_id}'
            marker = 'o'
            s = 70
            color_idx = cluster_id
        
        mask = df_treated['cluster'].values == cluster_id
        axes[2].scatter(X_umap_treated[mask, 0], X_umap_treated[mask, 1], 
                       label=label, s=s, alpha=0.7, marker=marker, 
                       edgecolors='black', linewidth=0.5, color=colors[color_idx])
    
    axes[2].set_xlabel('UMAP 1', fontsize=FONT_SIZES['label'], fontweight='bold')
    axes[2].set_ylabel('UMAP 2', fontsize=FONT_SIZES['label'], fontweight='bold')
    axes[2].set_title(f'{treated_id} (Treated)\nMapped to Main Clusters', fontsize=FONT_SIZES['tick'], fontweight='bold')
    axes[2].legend(fontsize=FONT_SIZES['tick'], loc='best', ncol=2)
    axes[2].grid(True, alpha=0.3)
    
    fig.suptitle(f'Treatment Comparison: {untreated_id} vs {treated_id}\n(Using Main Cohort Cluster Space)', 
                fontsize=FONT_SIZES['tick'], fontweight='bold', y=1.00)
    
    plt.tight_layout()
    plt.savefig(output_folder / f"01_umap_main_clusters_comparison.png", dpi=300, bbox_inches='tight')
    plt.close()
    print(f"  ✓ Saved: 01_umap_main_clusters_comparison.png")
    
    # ========================================================================
    # Figure 2: Cluster distribution comparison
    # ========================================================================
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    
    # Count clusters in untreated (excluding noise)
    cluster_counts_u = {}
    for c in sorted(set(df_untreated['cluster'].values)):
        if c != -1:
            cluster_counts_u[f'C{c}'] = len(df_untreated[df_untreated['cluster'] == c])
    
    if cluster_counts_u:
        axes[0].bar(cluster_counts_u.keys(), cluster_counts_u.values(), 
                   color='#3498db', edgecolor='black', linewidth=1.5, alpha=0.8)
    axes[0].set_ylabel('Number of ROIs', fontsize=FONT_SIZES['label'], fontweight='bold')
    axes[0].set_title(f'{untreated_id} - Distribution Across Main Clusters', 
                     fontsize=FONT_SIZES['tick'], fontweight='bold')
    axes[0].grid(axis='y', alpha=0.3)
    
    # Count clusters in treated (excluding noise)
    cluster_counts_t = {}
    for c in sorted(set(df_treated['cluster'].values)):
        if c != -1:
            cluster_counts_t[f'C{c}'] = len(df_treated[df_treated['cluster'] == c])
    
    if cluster_counts_t:
        axes[1].bar(cluster_counts_t.keys(), cluster_counts_t.values(), 
                   color='#e74c3c', edgecolor='black', linewidth=1.5, alpha=0.8)
    axes[1].set_ylabel('Number of ROIs', fontsize=FONT_SIZES['label'], fontweight='bold')
    axes[1].set_title(f'{treated_id} - Distribution Across Main Clusters', 
                     fontsize=FONT_SIZES['tick'], fontweight='bold')
    axes[1].grid(axis='y', alpha=0.3)
    
    fig.suptitle(f'Cluster Distribution: {untreated_id} vs {treated_id}', 
                fontsize=FONT_SIZES['tick'], fontweight='bold', y=1.00)
    
    plt.tight_layout()
    plt.savefig(output_folder / f"02_cluster_distribution_comparison.png", dpi=300, bbox_inches='tight')
    plt.close()
    print(f"  ✓ Saved: 02_cluster_distribution_comparison.png")
    
    # ========================================================================
    # Figure 3: Side-by-side bar comparison with percentages
    # ========================================================================
    fig, ax = plt.subplots(figsize=(12, 6))
    
    all_clusters = sorted(set(list(df_untreated['cluster'].values) + list(df_treated['cluster'].values)))
    all_clusters = [c for c in all_clusters if c != -1]  # Exclude noise
    
    untreated_counts = [len(df_untreated[df_untreated['cluster'] == c]) for c in all_clusters]
    treated_counts = [len(df_treated[df_treated['cluster'] == c]) for c in all_clusters]
    
    x = np.arange(len(all_clusters))
    width = 0.35
    
    bars1 = ax.bar(x - width/2, untreated_counts, width, label=untreated_id, 
                  color='#3498db', edgecolor='black', linewidth=1.5, alpha=0.8)
    bars2 = ax.bar(x + width/2, treated_counts, width, label=treated_id, 
                  color='#e74c3c', edgecolor='black', linewidth=1.5, alpha=0.8)
    
    # Add value labels on bars
    for bars in [bars1, bars2]:
        for bar in bars:
            height = bar.get_height()
            if height > 0:
                ax.text(bar.get_x() + bar.get_width()/2., height,
                       f'{int(height)}',
                       ha='center', va='bottom', fontsize=FONT_SIZES['annotation'], fontweight='bold')
    
    ax.set_xlabel('Cluster', fontsize=FONT_SIZES['tick'], fontweight='bold')
    ax.set_ylabel('Number of ROIs', fontsize=FONT_SIZES['tick'], fontweight='bold')
    ax.set_title(f'ROI Distribution Across Main Clusters: {untreated_id} vs {treated_id}', 
                fontsize=FONT_SIZES['subtitle'], fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels([f'C{c}' for c in all_clusters])
    ax.legend(fontsize=FONT_SIZES['label'], loc='upper right')
    ax.grid(axis='y', alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(output_folder / f"03_direct_cluster_counts_comparison.png", dpi=300, bbox_inches='tight')
    plt.close()
    print(f"  ✓ Saved: 03_direct_cluster_counts_comparison.png")
    
    print(f"\n✓ Comparison visualizations complete!")


def save_treatment_comparison_results(untreated_id, treated_id, df_untreated, df_treated, output_folder):
    """
    Save detailed treatment comparison results to CSV.
    
    Parameters:
    -----------
    untreated_id : str
        Untreated patient ID
    treated_id : str
        Treated patient ID
    df_untreated : pd.DataFrame
        Untreated patient mapped data
    df_treated : pd.DataFrame
        Treated patient mapped data
    output_folder : Path
        Output directory
    """
    print(f"\nSaving comparison results...")
    
    # Get all clusters (excluding noise)
    all_clusters = sorted(set(list(df_untreated['cluster'].values) + list(df_treated['cluster'].values)))
    all_clusters = [c for c in all_clusters if c != -1]
    
    # Create summary table
    summary_rows = []
    
    for cluster_id in all_clusters:
        untreated_count = len(df_untreated[df_untreated['cluster'] == cluster_id])
        treated_count = len(df_treated[df_treated['cluster'] == cluster_id])
        
        total_untreated = len(df_untreated[df_untreated['cluster'] != -1])
        total_treated = len(df_treated[df_treated['cluster'] != -1])
        
        untreated_pct = (untreated_count / total_untreated * 100) if total_untreated > 0 else 0
        treated_pct = (treated_count / total_treated * 100) if total_treated > 0 else 0
        
        change_abs = treated_count - untreated_count
        change_pct = treated_pct - untreated_pct
        
        summary_rows.append({
            'Cluster': f'C{cluster_id}',
            f'{untreated_id}_ROIs': untreated_count,
            f'{untreated_id}_%': round(untreated_pct, 2),
            f'{treated_id}_ROIs': treated_count,
            f'{treated_id}_%': round(treated_pct, 2),
            'Absolute_Change': change_abs,
            'Percentage_Point_Change': round(change_pct, 2),
            'Fold_Change': round(treated_count / untreated_count, 2) if untreated_count > 0 else 'N/A'
        })
    
    summary_df = pd.DataFrame(summary_rows)
    summary_df.to_csv(output_folder / "treatment_comparison_summary.csv", index=False)
    print(f"  ✓ Saved: treatment_comparison_summary.csv")
    
    # Print summary to console as well
    print(f"\n{untreated_id} vs {treated_id} Cluster Distribution:")
    print(summary_df.to_string(index=False))
    
    # Save full datasets
    df_untreated.to_csv(output_folder / f"{untreated_id}_mapped_to_main_clusters.csv", index=False)
    df_treated.to_csv(output_folder / f"{treated_id}_mapped_to_main_clusters.csv", index=False)
    print(f"  ✓ Saved: {untreated_id}_mapped_to_main_clusters.csv")
    print(f"  ✓ Saved: {treated_id}_mapped_to_main_clusters.csv")


# ============================================================================
# ANALYSIS OF TREATMENT EFFECTS ON MAIN CLUSTERS
# ============================================================================

def analyze_main_cluster_treatment_response(untreated_id, treated_id, analysis_folder,
                                           main_analysis_results, output_folder):
    """
    Analyze how cells in each main cluster respond to treatment.
    
    Shows:
    1. How many cells move between clusters with treatment
    2. How the metrics (features) change within each cluster
    3. Which cluster's cells are more receptive to treatment
    
    Parameters:
    -----------
    untreated_id, treated_id : str
        Patient IDs (e.g., '3A', '3B' or '4A', '4B' or '9A', '9B')
    analysis_folder : str
        Path to data folder
    main_analysis_results : dict
        Results from main flt_cluster_analysis (contains UMAP, scalers, etc.)
    output_folder : Path
        Output directory for results
        
    Returns:
    --------
    dict : Treatment analysis results
    """
    print("\n" + "="*80)
    print(f"ANALYZING TREATMENT RESPONSE IN MAIN CLUSTERS: {untreated_id} vs {treated_id}")
    print("="*80)
    
    comparison_output = output_folder / f"treatment_response_main_clusters_{untreated_id}_vs_{treated_id}"
    comparison_output.mkdir(parents=True, exist_ok=True)
    
    # Get main analysis components
    umap_mapper = main_analysis_results['umap']['mapper']
    main_cluster_labels = main_analysis_results['umap']['cluster_labels']
    X_umap_main = main_analysis_results['umap']['X_umap']
    df_main = main_analysis_results['umap']['df_analysis'].copy()
    valid_features = main_analysis_results['valid_features']
    X_scaled = main_analysis_results['X_scaled']
    
    # Need to create a scaler that matches the main data
    from sklearn.preprocessing import StandardScaler
    scaler = StandardScaler()
    scaler.fit(X_scaled)
    
    # Load and prepare treatment pair data
    print(f"\nLoading {untreated_id}...")
    untreated_data = load_single_patient_data(analysis_folder, untreated_id)
    untreated_df = flt_main.create_combined_dataframe(untreated_data)
    
    print(f"Loading {treated_id}...")
    treated_data = load_single_patient_data(analysis_folder, treated_id)
    treated_df = flt_main.create_combined_dataframe(treated_data)
    
    # Extract and scale features
    print(f"\nPreparing data for mapping...")
    
    # Untreated
    X_untreated = untreated_df[valid_features].copy()
    X_untreated = X_untreated.fillna(X_untreated.median())
    X_untreated = X_untreated.replace([np.inf, -np.inf], np.nan)
    X_untreated = X_untreated.fillna(X_untreated.median())
    row_finite_mask_u = np.isfinite(X_untreated).all(axis=1)
    X_untreated = X_untreated.loc[row_finite_mask_u, :]
    untreated_df = untreated_df.loc[X_untreated.index].copy()
    X_untreated_scaled = scaler.transform(X_untreated)
    
    # Treated
    X_treated = treated_df[valid_features].copy()
    X_treated = X_treated.fillna(X_treated.median())
    X_treated = X_treated.replace([np.inf, -np.inf], np.nan)
    X_treated = X_treated.fillna(X_treated.median())
    row_finite_mask_t = np.isfinite(X_treated).all(axis=1)
    X_treated = X_treated.loc[row_finite_mask_t, :]
    treated_df = treated_df.loc[X_treated.index].copy()
    X_treated_scaled = scaler.transform(X_treated)
    
    # Map to main cluster space
    print(f"Mapping {untreated_id} to main cluster space...")
    X_umap_untreated, untreated_df, untreated_clusters_array = map_patients_to_main_clusters(
        untreated_df, X_untreated_scaled, umap_mapper, X_umap_main, main_cluster_labels
    )
    untreated_clusters = untreated_df['cluster'].values
    
    print(f"\n{untreated_id} Cluster Distribution:")
    unique_u, counts_u = np.unique(untreated_clusters, return_counts=True)
    for u, c in zip(unique_u, counts_u):
        print(f"  Cluster {u}: {c} ROIs ({c/len(untreated_clusters)*100:.1f}%)")
    
    print(f"\nMapping {treated_id} to main cluster space...")
    X_umap_treated, treated_df, treated_clusters_array = map_patients_to_main_clusters(
        treated_df, X_treated_scaled, umap_mapper, X_umap_main, main_cluster_labels
    )
    treated_clusters = treated_df['cluster'].values
    
    print(f"\n{treated_id} Cluster Distribution:")
    unique_t, counts_t = np.unique(treated_clusters, return_counts=True)
    for u, c in zip(unique_t, counts_t):
        print(f"  Cluster {u}: {c} ROIs ({c/len(treated_clusters)*100:.1f}%)")
    
    # Create visualizations
    create_cluster_treatment_response_plots(
        untreated_id, treated_id,
        untreated_df, treated_df,
        untreated_clusters, treated_clusters,
        valid_features,
        comparison_output
    )
    
    # Save results and statistics
    save_cluster_treatment_statistics(
        untreated_id, treated_id,
        untreated_df, treated_df,
        untreated_clusters, treated_clusters,
        valid_features,
        comparison_output
    )
    
    print(f"\n✓ Treatment response analysis complete")
    print(f"  Results saved to: {comparison_output}")
    
    return {
        'untreated_id': untreated_id,
        'treated_id': treated_id,
        'df_untreated': untreated_df,
        'df_treated': treated_df,
        'clusters_untreated': untreated_clusters,
        'clusters_treated': treated_clusters,
        'output_folder': comparison_output
    }


def create_cluster_treatment_response_plots(untreated_id, treated_id,
                                           df_untreated, df_treated,
                                           clusters_untreated, clusters_treated,
                                           valid_features,
                                           output_folder):
    """
    Create visualizations of treatment response per cluster.
    
    Generates:
    1. Cluster distribution comparison (bar chart)
    2. Feature change heatmap per cluster
    3. Individual feature changes within each cluster
    
    Parameters:
    -----------
    untreated_id, treated_id : str
        Patient IDs
    df_untreated, df_treated : pd.DataFrame
        Patient data with cluster assignments
    clusters_untreated, clusters_treated : np.ndarray
        Cluster labels for each patient
    valid_features : list
        Features to analyze
    output_folder : Path
        Output directory
    """
    print("\n" + "-"*80)
    print("CREATING CLUSTER TREATMENT RESPONSE VISUALIZATIONS")
    print("-"*80)
    
    # Add cluster assignments
    df_untreated['main_cluster'] = clusters_untreated
    df_treated['main_cluster'] = clusters_treated
    
    # Get unique clusters
    all_clusters = sorted(set(list(clusters_untreated) + list(clusters_treated)))
    all_clusters = [c for c in all_clusters if c != -1]  # Exclude noise
    
    # ========================================================================
    # Figure 1: Cluster distribution comparison
    # ========================================================================
    fig, ax = plt.subplots(figsize=(10, 6))
    
    cluster_labels = [f'Cluster {c}' for c in all_clusters]
    untreated_counts = [len(df_untreated[df_untreated['main_cluster'] == c]) for c in all_clusters]
    treated_counts = [len(df_treated[df_treated['main_cluster'] == c]) for c in all_clusters]
    
    x = np.arange(len(all_clusters))
    width = 0.35
    
    bars1 = ax.bar(x - width/2, untreated_counts, width, label=untreated_id, 
                   color='#3498db', edgecolor='black', linewidth=1.5, alpha=0.8)
    bars2 = ax.bar(x + width/2, treated_counts, width, label=treated_id,
                   color='#e74c3c', edgecolor='black', linewidth=1.5, alpha=0.8)
    
    # Add value labels on bars
    for bars in [bars1, bars2]:
        for bar in bars:
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height,
                   f'{int(height)}',
                   ha='center', va='bottom', fontsize=FONT_SIZES['tick'], fontweight='bold')
    
    ax.set_ylabel('Number of ROIs', fontsize=FONT_SIZES['label'], fontweight='bold')
    ax.set_title(f'Main Cluster Distribution: {untreated_id} vs {treated_id}', 
                fontsize=FONT_SIZES['tick'], fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(cluster_labels, fontsize=FONT_SIZES['label'], fontweight='bold')
    ax.legend(fontsize=FONT_SIZES['label'])
    ax.grid(axis='y', alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(output_folder / "01_cluster_distribution_comparison.png", dpi=300, bbox_inches='tight')
    plt.close()
    print(f"  ✓ Saved: 01_cluster_distribution_comparison.png")
    
    # ========================================================================
    # Figure 2: Feature changes within each cluster (heatmap)
    # ========================================================================
    # Calculate median feature values for each cluster in both conditions
    feature_changes = {}
    
    for cluster_id in all_clusters:
        untreated_cluster = df_untreated[df_untreated['main_cluster'] == cluster_id]
        treated_cluster = df_treated[df_treated['main_cluster'] == cluster_id]
        
        if len(untreated_cluster) > 0 and len(treated_cluster) > 0:
            # Calculate median values for key features
            changes = []
            feature_names = []
            
            for feat in valid_features[:20]:  # Use first 20 features for visibility
                try:
                    untreated_median = untreated_cluster[feat].median()
                    treated_median = treated_cluster[feat].median()
                    
                    # Calculate percent change
                    if untreated_median != 0:
                        pct_change = ((treated_median - untreated_median) / abs(untreated_median)) * 100
                    else:
                        pct_change = 0
                    
                    changes.append(pct_change)
                    feature_names.append(feat)
                except:
                    continue
            
            feature_changes[f'C{cluster_id}'] = changes
    
    if feature_changes:
        fig, ax = plt.subplots(figsize=(14, 8))
        
        # Create heatmap data
        heatmap_data = pd.DataFrame(feature_changes).T
        heatmap_data.columns = feature_names[:len(heatmap_data.columns)]
        
        sns.heatmap(heatmap_data, annot=True, fmt='.1f', cmap='RdBu_r', center=0,
                   cbar_kws={'label': 'Percent Change (%)'}, ax=ax, 
                   linewidths=0.5, linecolor='gray')
        
        ax.set_title(f'Feature Changes Within Clusters: {untreated_id} → {treated_id}',
                    fontsize=FONT_SIZES['tick'], fontweight='bold')
        ax.set_xlabel('Features', fontsize=FONT_SIZES['label'], fontweight='bold')
        ax.set_ylabel('Main Clusters', fontsize=FONT_SIZES['label'], fontweight='bold')
        
        plt.tight_layout()
        plt.savefig(output_folder / "02_cluster_feature_changes_heatmap.png", dpi=300, bbox_inches='tight')
        plt.close()
        print(f"  ✓ Saved: 02_cluster_feature_changes_heatmap.png")
    
    # ========================================================================
    # Figure 3: Top 6 features showing biggest changes per cluster
    # ========================================================================
    n_clusters = len(all_clusters)
    n_cols = max(1, (n_clusters + 1) // 2)
    n_rows = 2 if n_clusters > 1 else 1
    
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(15, 10))
    
    # Ensure axes is always 2D
    if n_clusters == 1:
        axes = np.array([[axes]])
    elif n_rows == 1:
        axes = axes.reshape(1, -1)
    elif n_cols == 1:
        axes = axes.reshape(-1, 1)
    else:
        axes = axes.reshape(n_rows, n_cols)
    
    for idx, cluster_id in enumerate(all_clusters):
        row = idx // n_cols
        col = idx % n_cols
        ax = axes[row, col] if axes.ndim == 2 else axes[idx]
        
        untreated_cluster = df_untreated[df_untreated['main_cluster'] == cluster_id]
        treated_cluster = df_treated[df_treated['main_cluster'] == cluster_id]
        
        if len(untreated_cluster) > 0 and len(treated_cluster) > 0:
            # Calculate feature changes
            feature_changes_list = []
            
            for feat in valid_features[:15]:  # Top 15 features
                try:
                    u_median = untreated_cluster[feat].median()
                    t_median = treated_cluster[feat].median()
                    
                    if u_median != 0:
                        pct_change = ((t_median - u_median) / abs(u_median)) * 100
                    else:
                        pct_change = 0
                    
                    feature_changes_list.append((feat, pct_change))
                except:
                    continue
            
            # Sort and get top 6
            feature_changes_list = sorted(feature_changes_list, key=lambda x: abs(x[1]), reverse=True)[:6]
            
            feat_names = [f[0] for f in feature_changes_list]
            feat_changes = [f[1] for f in feature_changes_list]
            
            colors = ['#e74c3c' if x < 0 else '#27ae60' for x in feat_changes]
            
            ax.barh(feat_names, feat_changes, color=colors, edgecolor='black', linewidth=1.5, alpha=0.8)
            ax.axvline(x=0, color='black', linestyle='-', linewidth=1)
            ax.set_xlabel('% Change', fontsize=FONT_SIZES['tick'], fontweight='bold')
            ax.set_title(f'Cluster {cluster_id}\n({untreated_id}: {len(untreated_cluster)} → {treated_id}: {len(treated_cluster)})',
                              fontsize=FONT_SIZES['label'], fontweight='bold')
            ax.grid(axis='x', alpha=0.3)
    
    # Hide unused subplots
    for row in range(n_rows):
        for col in range(n_cols):
            ax = axes[row, col] if axes.ndim == 2 else axes[row * n_cols + col]
            if row * n_cols + col >= len(all_clusters):
                ax.set_visible(False)
    
    fig.suptitle(f'Top Feature Changes Per Main Cluster: {untreated_id} → {treated_id}',
                fontsize=FONT_SIZES['subtitle'], fontweight='bold', y=1.00)
    
    plt.tight_layout()
    plt.savefig(output_folder / "03_top_feature_changes_per_cluster.png", dpi=300, bbox_inches='tight')
    plt.close()
    print(f"  ✓ Saved: 03_top_feature_changes_per_cluster.png")
    
    print(f"\n✓ Cluster treatment response visualizations complete!")


def save_cluster_treatment_statistics(untreated_id, treated_id,
                                     df_untreated, df_treated,
                                     clusters_untreated, clusters_treated,
                                     valid_features,
                                     output_folder):
    """
    Save detailed statistics of treatment response per cluster.
    
    Parameters:
    -----------
    untreated_id, treated_id : str
        Patient IDs
    df_untreated, df_treated : pd.DataFrame
        Patient data
    clusters_untreated, clusters_treated : np.ndarray
        Cluster labels
    valid_features : list
        Features to analyze
    output_folder : Path
        Output directory
    """
    print(f"\nSaving cluster treatment statistics...")
    
    # Add cluster assignments
    df_untreated['main_cluster'] = clusters_untreated
    df_treated['main_cluster'] = clusters_treated
    
    # Get unique clusters
    all_clusters = sorted(set(list(clusters_untreated) + list(clusters_treated)))
    all_clusters = [c for c in all_clusters if c != -1]
    
    # Create summary table
    summary_rows = []
    
    for cluster_id in all_clusters:
        untreated_count = len(df_untreated[df_untreated['main_cluster'] == cluster_id])
        treated_count = len(df_treated[df_treated['main_cluster'] == cluster_id])
        
        total_untreated = len(df_untreated[df_untreated['main_cluster'] != -1])
        total_treated = len(df_treated[df_treated['main_cluster'] != -1])
        
        untreated_pct = (untreated_count / total_untreated * 100) if total_untreated > 0 else 0
        treated_pct = (treated_count / total_treated * 100) if total_treated > 0 else 0
        
        summary_rows.append({
            'Cluster': f'Cluster {cluster_id}',
            f'{untreated_id}_Count': untreated_count,
            f'{untreated_id}_%': round(untreated_pct, 2),
            f'{treated_id}_Count': treated_count,
            f'{treated_id}_%': round(treated_pct, 2),
            'Absolute_Change': treated_count - untreated_count,
            'Percentage_Point_Change': round(treated_pct - untreated_pct, 2),
            'Fold_Change': round(treated_count / untreated_count, 2) if untreated_count > 0 else np.nan
        })
    
    summary_df = pd.DataFrame(summary_rows)
    summary_df.to_csv(output_folder / "cluster_distribution_summary.csv", index=False)
    print(f"  ✓ Saved: cluster_distribution_summary.csv")
    
    # Create detailed feature statistics per cluster
    detailed_stats = []
    
    for cluster_id in all_clusters:
        untreated_cluster = df_untreated[df_untreated['main_cluster'] == cluster_id]
        treated_cluster = df_treated[df_treated['main_cluster'] == cluster_id]
        
        if len(untreated_cluster) > 0 and len(treated_cluster) > 0:
            for feat in valid_features:
                try:
                    u_median = untreated_cluster[feat].median()
                    u_mean = untreated_cluster[feat].mean()
                    u_std = untreated_cluster[feat].std()
                    
                    t_median = treated_cluster[feat].median()
                    t_mean = treated_cluster[feat].mean()
                    t_std = treated_cluster[feat].std()
                    
                    # Percent change
                    pct_change_median = ((t_median - u_median) / abs(u_median) * 100) if u_median != 0 else 0
                    pct_change_mean = ((t_mean - u_mean) / abs(u_mean) * 100) if u_mean != 0 else 0
                    
                    detailed_stats.append({
                        'Cluster': cluster_id,
                        'Feature': feat,
                        f'{untreated_id}_Median': round(u_median, 4),
                        f'{untreated_id}_Mean': round(u_mean, 4),
                        f'{untreated_id}_Std': round(u_std, 4),
                        f'{treated_id}_Median': round(t_median, 4),
                        f'{treated_id}_Mean': round(t_mean, 4),
                        f'{treated_id}_Std': round(t_std, 4),
                        'Median_%_Change': round(pct_change_median, 2),
                        'Mean_%_Change': round(pct_change_mean, 2),
                    })
                except:
                    continue
    
    detailed_df = pd.DataFrame(detailed_stats)
    detailed_df.to_csv(output_folder / "detailed_feature_statistics.csv", index=False)
    print(f"  ✓ Saved: detailed_feature_statistics.csv")
    print(f"\n✓ Cluster Treatment Statistics Summary:")
    print(summary_df.to_string(index=False))


# ============================================================================
# MAIN EXPANDED ANALYSIS
# ============================================================================

def run_expanded_flt_analysis(analysis_folder, main_analysis_results=None, output_folder=None):
    """
    Run expanded FLT analysis including:
    1. Separate analysis for excluded patients (1A, 5A)
    2. Treatment comparison using main cohort clusters (3A vs 3B, 4A vs 4B, 9A vs 9B)
    
    Parameters:
    -----------
    analysis_folder : str or Path
        Path to the data folder
    main_analysis_results : dict, optional
        Results from main flt_cluster_analysis. If None, will run it first.
    output_folder : str or Path, optional
        Output folder for results
    """
    print("\n" + "="*80)
    print("FLT RECEPTOR EXPANDED CLUSTER ANALYSIS")
    print("="*80)
    
    if output_folder is None:
        output_folder = Path(analysis_folder).parent / "Analysis" / "flt_expanded_analysis_results"
    else:
        output_folder = Path(output_folder)
    
    output_folder.mkdir(parents=True, exist_ok=True)
    print(f"Output folder: {output_folder}\n")
    
    results = {}
    
    # Run main analysis if not provided
    if main_analysis_results is None:
        print("\n" + "="*80)
        print("RUNNING MAIN COHORT ANALYSIS (excluding 1A, 5A)")
        print("="*80 + "\n")
        main_analysis_results = flt_main.run_flt_cluster_analysis(analysis_folder, output_folder)
    
    results['main_cohort'] = main_analysis_results
    
    # ========================================================================
    # PART 1: ANALYZE EXCLUDED PATIENTS (1A, 5A)
    # ========================================================================
    print("\n" + "="*80)
    print("PART 1: ANALYZING EXCLUDED PATIENTS (1A, 5A)")
    print("="*80 + "\n")
    
    excluded_patients = ['1A', '5A']
    excluded_results = {}
    
    for patient_id in excluded_patients:
        try:
            patient_data = load_single_patient_data(analysis_folder, patient_id)
            analysis_result = analyze_single_patient(patient_data, patient_id, 
                                                     analysis_folder, output_folder)
            excluded_results[patient_id] = analysis_result
            print(f"\n✓ Successfully analyzed patient {patient_id}")
        except Exception as e:
            print(f"\n✗ Error analyzing patient {patient_id}: {e}")
            import traceback
            traceback.print_exc()
            continue
    
    results['excluded_patients'] = excluded_results
    
    # ========================================================================
    # PART 2: TREATMENT PAIR COMPARISONS USING MAIN CLUSTERS
    # ========================================================================
    print("\n\n" + "="*80)
    print("PART 2: ANALYZING TREATMENT RESPONSE IN MAIN CLUSTERS")
    print("How cells shift between main clusters and how metrics change per cluster")
    print("="*80 + "\n")
    
    # Get treatment pairs from utils constants
    treatment_pairs = [(untreated_id, TREATMENT_PAIRS[untreated_id]) 
                       for untreated_id in TREATMENT_PAIRS.keys()]
    treatment_results = {}
    
    # Get list of available patients in main analysis
    available_patients = set(main_analysis_results['umap']['df_analysis']['patient_id'].unique())
    print(f"\nAvailable patients in main analysis: {sorted(available_patients)}")
    print(f"Found {len(treatment_pairs)} treatment pairs configured: {[f'{u}→{t}' for u, t in treatment_pairs]}\n")
    
    # Filter treatment pairs to only those where both patients are available
    available_pairs = [(u, t) for u, t in treatment_pairs if u in available_patients and t in available_patients]
    unavailable_pairs = [(u, t) for u, t in treatment_pairs if u not in available_patients or t not in available_patients]
    
    if unavailable_pairs:
        print(f"⚠ Skipping {len(unavailable_pairs)} treatment pair(s) - patients not in main analysis:")
        for u, t in unavailable_pairs:
            missing = []
            if u not in available_patients:
                missing.append(u)
            if t not in available_patients:
                missing.append(t)
            print(f"  {u}→{t}: Missing {', '.join(missing)}")
        print()
    
    print(f"Processing {len(available_pairs)} available treatment pair(s):\n")
    
    for untreated_id, treated_id in available_pairs:
        try:
            print(f"  Processing {untreated_id} → {treated_id}...")
            comparison_result = analyze_treatment_pair_with_main_clusters(
                untreated_id, treated_id, 
                main_analysis_results, output_folder, analysis_folder
            )
            treatment_results[f"{untreated_id}_vs_{treated_id}"] = comparison_result
            print(f"\n✓ Successfully analyzed treatment response {untreated_id} vs {treated_id}")
        except FileNotFoundError as e:
            print(f"\n⚠ Skipping {untreated_id} vs {treated_id}: Patient data not found - {e}")
            continue
        except Exception as e:
            print(f"\n✗ Error analyzing treatment response {untreated_id} vs {treated_id}: {e}")
            import traceback
            traceback.print_exc()
            continue
    
    results['treatment_pairs_main'] = treatment_results
    results['treatment_pairs_original'] = {}
    
    # ========================================================================
    # GENERATE SUMMARY REPORT
    # ========================================================================
    print("\n" + "="*80)
    print("GENERATING SUMMARY REPORT")
    print("="*80)
    
    summary_lines = [
        "# FLT Receptor Expanded Cluster Analysis - Summary Report\n\n",
        f"Analysis Date: {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')}\n",
        f"Output Folder: {output_folder}\n\n",
        "## Analysis Components\n\n",
        "This analysis extends the main FLT cluster analysis with:\n",
        "1. **Excluded Patient Analysis**: Separate clustering for patients 1A and 5A\n",
        "2. **Treatment Comparison (UMAP)**: Mapping 3A/3B, 4A/4B, and 9A/9B to main cohort clusters\n",
        "3. **Treatment Comparison (Original Features)**: Independent clustering of treated/untreated to identify treatment-sensitive cell types\n\n",
        "## Results Summary\n\n",
        "### Main Cohort (Used for cluster definitions)\n",
        f"- Patients: {len(main_analysis_results['umap']['df_analysis']['patient_id'].unique())} (excludes 1A, 5A)\n",
        f"- Total ROIs: {len(main_analysis_results['umap']['df_analysis'])}\n",
        f"- Clusters identified: {len(set(main_analysis_results['umap']['cluster_labels'])) - (1 if -1 in main_analysis_results['umap']['cluster_labels'] else 0)}\n\n",
        "### Part 1: Excluded Patients\n",
    ]
    
    for patient_id, analysis in excluded_results.items():
        n_clusters = len(set(analysis['cluster_labels'])) - (1 if -1 in analysis['cluster_labels'] else 0)
        n_rois = len(analysis['df_analysis'])
        summary_lines.append(f"- **Patient {patient_id}**: {n_clusters} clusters found, {n_rois} ROIs analyzed\n")
    
    summary_lines.append("\n### Part 2: Treatment Response Analysis (Main Clusters)\n")
    
    for pair_name, comparison in treatment_results.items() if treatment_results else []:
        untreated_id = comparison['untreated_id']
        treated_id = comparison['treated_id']
        
        n_rois_u = len(comparison['df_untreated'])
        n_rois_t = len(comparison['df_treated'])
        
        summary_lines.append(f"- **{untreated_id}**: {n_rois_u} ROIs mapped to main clusters\n")
        summary_lines.append(f"- **{treated_id}**: {n_rois_t} ROIs mapped to main clusters\n")
        summary_lines.append(f"  - Cluster distribution changes shown\n")
        summary_lines.append(f"  - Feature changes within each cluster analyzed\n\n")
    summary_lines.append("## Output Files Generated\n\n")
    summary_lines.append("- Main cohort results (excludes 1A, 5A)\n")
    summary_lines.append("- Separate analysis folders for patients 1A and 5A\n")
    summary_lines.append("- Treatment comparison folders with visualizations\n")
    summary_lines.append("- CSV files with cluster distributions and statistics\n")
    
    # Save summary report
    summary_report = "".join(summary_lines)
    report_file = output_folder / "ANALYSIS_SUMMARY.md"
    with open(report_file, 'w') as f:
        f.write(summary_report)
    
    print(f"\n✓ Summary report saved to: {report_file}")
    
    print("\n" + "="*80)
    print("EXPANDED ANALYSIS COMPLETE")
    print("="*80)
    print(f"\nAll results saved to: {output_folder}")
    
    return results


if __name__ == "__main__":
    # Set the analysis folder path
    analysis_folder = r"C:\Users\20203080\OneDrive - TU Eindhoven\Documents\Uni\Thesis\Results\Leukemia_split\FLT"
    
    # Run expanded analysis
    results = run_expanded_flt_analysis(analysis_folder)

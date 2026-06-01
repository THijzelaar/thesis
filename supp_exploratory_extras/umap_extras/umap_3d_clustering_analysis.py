#!/usr/bin/env python3
"""
3D UMAP Clustering Analysis Script

This script extracts the data loading and 3D UMAP clustering functionality from 
autoencoder_roi_analysis.py, focusing specifically on clustering patients/samples 
based on 3D UMAP embeddings without autoencoder components.

Features:
- Load track metrics from CSV files (same as autoencoder script)
- Apply 3D UMAP dimensionality reduction
- Apply K-means clustering on 3D UMAP space
- Analyze which patients/samples belong to which clusters
- Create interactive 3D visualizations
- Generate detailed cluster composition reports

Usage:
    python umap_3d_clustering_analysis.py
"""

import os
import glob
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from utils import setup_plot_style
setup_plot_style('paper')
import seaborn as sns
from pathlib import Path
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans, DBSCAN, HDBSCAN
from sklearn.metrics import silhouette_score, calinski_harabasz_score, adjusted_rand_score
import umap
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import plotly.offline as pyo
from collections import Counter
import warnings
from thesis.utils.visualization import setup_plot_style, FONT_SIZES
# Import centralized color configuration
from color_config import (
    PATIENT_COLORS, get_patient_color, get_patient_colormap, get_patient_colors_as_list
)

warnings.filterwarnings('ignore')

# Set plotting style
setup_plot_style('paper')
sns.set_palette("husl")

# Feature names from your fingerprint data
FP_NAMES = np.array(['Alpha', 'D', 'extra', 'pval', 'Efficiency', 'logEfficiency', 'FractalDim', 
                    'Gaussianity', 'Kurtosis', 'MSDratio', 
                    'Trappedness', 't0', 't1', 't2', 't3', 'lifetime', 
                    'avgSL', 'avgMSD', 'AvgDP', 'corrDP',
                    'signDP', 'minSL', 'maxSL',
                    'BroadnessSL', 'CoV', 'FractionSlow', 
                    'FractionFast', 'Volume', 'perc_ND', 'perc_DM', 
                    'perc_CD', 'perc_SD', 'num_changepoints', 'inst_msd_D',
                    'meanSequence', 'medianSequence', 'maxSequence', 
                    'minSequence', 'stdSequence', 'simSeq'])

def analyze_umap_3d_clustering(analysis_folder, output_dir, dataset_name="Dataset"):
    """
    Analyze 3D UMAP clustering with detailed patient/sample composition analysis.
    
    Parameters:
    -----------
    analysis_folder : str
        Path to folder containing CSV track feature files
    output_dir : str
        Path to save outputs
    dataset_name : str
        Name of the dataset for labeling
    
    Returns:
    --------
    dict : Results dictionary with clustering information and sample compositions
    """
    
    print(f"\\n{'='*80}")
    print(f"3D UMAP CLUSTERING ANALYSIS FOR {dataset_name.upper()}")
    print(f"{'='*80}")
    print(f"Analysis folder: {analysis_folder}")
    print(f"Output folder: {output_dir}")
    print("Searching for all_tracks_features.csv files...")
    
    # Create output folder
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    
    # Find all CSV files with the pattern - EXACT SAME AS AUTOENCODER SCRIPT
    analysis_path = Path(analysis_folder)
    if not analysis_path.exists():
        print(f"ERROR: Analysis folder does not exist: {analysis_folder}")
        return False
    
    # Search for all all_tracks_features.csv files
    csv_files = list(analysis_path.glob("**/*all_tracks_features*.csv"))
    
    if not csv_files:
        print("No all_tracks_features.csv files found in the Analysis folder!")
        return False
    
    print(f"Found {len(csv_files)} CSV files:")
    for csv_file in csv_files:
        print(f"  - {csv_file.relative_to(analysis_path)}")
    
    # Group files by sample (based on folder structure) - EXACT SAME AS AUTOENCODER SCRIPT
    sample_roi_data = {}
    all_roi_data = []  # For combined analysis

    for csv_file in csv_files:
        try:
            # Extract sample name from path
            relative_path = csv_file.relative_to(analysis_path)
            sample_name = relative_path.parts[0]  # First folder level
            
            # Extract ROI name from filename
            roi_name = csv_file.stem.replace('_all_tracks_features', '').replace('all_tracks_features', '')
            if not roi_name:
                roi_name = f"ROI_{csv_file.stem}"
                
            # Load and process the CSV
            print(f"\\nProcessing {sample_name}/{roi_name}...")
            roi_data = pd.read_csv(csv_file)
            
            
            print(f"  Loaded: {len(roi_data)} tracks, {roi_data.shape[1]} features")
            print(f"  CSV columns: {list(roi_data.columns[:10])}{'...' if len(roi_data.columns) > 10 else ''}")
            
            # Check if columns are already named with FP_NAMES (new format)
            if any(col in roi_data.columns for col in FP_NAMES[:5]):
                print(f"  ✓ Found proper column names from FP_NAMES")
                # Extract feature columns (FP_NAMES + confinement_ratio if present)
                feature_cols = [col for col in FP_NAMES if col in roi_data.columns]
                if 'confinement_ratio' in roi_data.columns:
                    feature_cols.append('confinement_ratio')
                    print(f"  ✓ Found confinement_ratio column")
                
                roi_data_mapped = roi_data[feature_cols].copy()
                print(f"  ✓ Extracted {len(feature_cols)} feature columns")
            
            # Fall back to old format for backwards compatibility
            elif roi_data.shape[1] > 5:  # Must have at least metadata + some features
                print(f"  Warning: Old CSV format detected, attempting conversion...")
                # Skip the first 5 metadata columns
                feature_data = roi_data.iloc[:, 5:]
                
                # Map to FP_NAMES
                n_features_available = feature_data.shape[1]
                n_features_to_use = min(n_features_available, len(FP_NAMES))
                
                print(f"  Available features: {n_features_available}, mapping to {n_features_to_use} FP_NAMES")
                
                if n_features_to_use > 0:
                    # Create DataFrame with FP_NAMES as column names
                    roi_data_mapped = pd.DataFrame(
                        feature_data.iloc[:, :n_features_to_use].values, 
                        columns=FP_NAMES[:n_features_to_use]
                    )
                    print(f"  ✓ Mapped {n_features_to_use} features to FP_NAMES")
                else:
                    print(f"  ERROR: No features available to map")
                    continue
            else:
                print(f"  ERROR: CSV has only {roi_data.shape[1]} columns, expected at least 5 (metadata) + features")
                continue

            # Calculate statistics for each numerical column using mapped feature data
            roi_stats = {'sample': sample_name, 'roi_name': roi_name}
            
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
            
            # Add to sample group
            if sample_name not in sample_roi_data:
                sample_roi_data[sample_name] = []
            sample_roi_data[sample_name].append(roi_stats)
            
            # Add to combined data
            roi_stats_combined = roi_stats.copy()
            roi_stats_combined['full_roi_name'] = f"{sample_name}_{roi_name}"
            all_roi_data.append(roi_stats_combined)
            
        except Exception as e:
            print(f"  Error processing {csv_file}: {e}")
            continue
    
    if not sample_roi_data:
        print("No valid ROI data found!")
        return False
    
    # Convert to DataFrame for analysis
    combined_df = pd.DataFrame(all_roi_data)
    print(f"\\nCombined data shape: {combined_df.shape}")
    
    # Identify feature columns based on FP_NAMES with statistical suffixes
    feature_cols = []
    for fp_name in FP_NAMES:
        for suffix in ['_mean', '_median', '_std']:
            col_name = f"{fp_name}{suffix}"
            if col_name in combined_df.columns:
                feature_cols.append(col_name)
    
    print(f"Found {len(feature_cols)} valid feature columns from FP_NAMES")
    if len(feature_cols) > 0:
        print(f"First 10 features: {feature_cols[:10]}")
        print(f"Last 10 features: {feature_cols[-10:]}")
    
    if len(feature_cols) == 0:
        print("ERROR: No valid feature columns found!")
        return False
    
    # Extract features for analysis
    X_combined = combined_df[feature_cols].values
    
    # Remove any remaining NaN or infinite values
    mask = np.isfinite(X_combined).all(axis=1)
    X_combined = X_combined[mask]
    combined_df_clean = combined_df[mask]
    
    if X_combined.shape[0] < 10:
        print("Warning: Too few ROI samples for meaningful analysis")
        return None
    
    # Standardize the features - SAME AS autoencoder script
    scaler = StandardScaler()
    X_combined_scaled = scaler.fit_transform(X_combined)
    
    # Create sample information for coloring plots by patient origin
    # Use the cleaned data that matches the filtered X_combined_scaled
    sample_names = np.array(combined_df_clean['sample'].values)
    roi_names = np.array(combined_df_clean['full_roi_name'].values)
    unique_samples = list(set(sample_names))
    
    # Create distinct colors for samples - improved color scheme from cluster_tracks_and_cells.py
    if len(unique_samples) <= 10:
        colors = ['#e41a1c', '#377eb8', '#4daf4a', '#984ea3', '#ff7f00', 
                 '#ffff33', '#a65628', '#f781bf', '#999999', '#66c2a5']
        sample_colors = colors[:len(unique_samples)]
    else:
        # Use custom patient colors from color_config
        sample_color_map = get_patient_colormap(unique_samples)
        sample_colors = [sample_color_map[s] for s in unique_samples]
    
    if isinstance(sample_colors, list):
        sample_color_map = {sample: color for sample, color in zip(unique_samples, sample_colors)}
    # else it's already a dict from get_patient_colormap
    
    print(f"\\n📊 DATASET OVERVIEW:")
    print(f"Unique samples: {unique_samples}")
    print(f"Final data shape for analysis: {X_combined_scaled.shape}")
    
    # Sample distribution
    print(f"\\nSample distribution:")
    for sample in unique_samples:
        count = np.sum(sample_names == sample)
        print(f"  {sample}: {count} ROIs")
    
    # 3D UMAP Analysis - EXACT SAME AS AUTOENCODER SCRIPT
    print(f"\\n{'='*60}")
    print("3D UMAP EMBEDDING AND CLUSTERING")
    print(f"{'='*60}")
    
    print("Generating 3D UMAP embedding from scaled original features...")
    
    # Create 3D UMAP embedding
    umap_3d = umap.UMAP(
        n_components=3,
        n_neighbors=10,  # Adjust for small datasets
        min_dist=0.05,
        spread=1.0,
        random_state=42,
        verbose=False
    )
    
    X_umap_3d = umap_3d.fit_transform(X_combined_scaled)
    
    # Apply multiple clustering algorithms to 3D UMAP
    clustering_results = {}
    
    # K-means clustering
    print(f"\\n🔍 Testing K-means clustering...")
    kmeans_scores = {}
    best_kmeans_k = 2
    best_kmeans_silhouette = -1
    
    max_k = min(8, len(X_umap_3d) // 2)
    for k in range(2, max_k + 1):
        try:
            kmeans = KMeans(n_clusters=k, random_state=42)
            cluster_labels = kmeans.fit_predict(X_umap_3d)
            silhouette = silhouette_score(X_umap_3d, cluster_labels)
            calinski = calinski_harabasz_score(X_umap_3d, cluster_labels)
            
            kmeans_scores[k] = {
                'silhouette': silhouette,
                'calinski_harabasz': calinski,
                'labels': cluster_labels,
                'centers': kmeans.cluster_centers_
            }
            
            if silhouette > best_kmeans_silhouette:
                best_kmeans_silhouette = silhouette
                best_kmeans_k = k
                
            print(f"  K-means k={k}: Silhouette={silhouette:.3f}, Calinski-Harabasz={calinski:.1f}")
            
        except Exception as e:
            print(f"  K-means k={k}: Error - {e}")
    
    clustering_results['kmeans'] = {
        'scores': kmeans_scores,
        'best_k': best_kmeans_k,
        'best_silhouette': best_kmeans_silhouette,
        'best_labels': kmeans_scores[best_kmeans_k]['labels']
    }
    
    # DBSCAN clustering
    print(f"\\n🔍 Testing DBSCAN clustering...")
    dbscan_results = []
    eps_values = [0.3, 0.5, 0.7, 1.0, 1.5, 2.0]
    min_samples_values = [3, 5, 7]
    
    best_dbscan = None
    best_dbscan_silhouette = -1
    
    for eps in eps_values:
        for min_samples in min_samples_values:
            try:
                dbscan = DBSCAN(eps=eps, min_samples=min_samples)
                cluster_labels = dbscan.fit_predict(X_umap_3d)
                
                n_clusters = len(set(cluster_labels)) - (1 if -1 in cluster_labels else 0)
                n_noise = list(cluster_labels).count(-1)
                
                if n_clusters > 1 and n_clusters < len(X_umap_3d) - 1:
                    # Only calculate silhouette if we have valid clusters
                    non_noise_mask = cluster_labels != -1
                    if np.sum(non_noise_mask) > 1:
                        silhouette = silhouette_score(X_umap_3d[non_noise_mask], cluster_labels[non_noise_mask])
                    else:
                        silhouette = -1
                else:
                    silhouette = -1
                
                result = {
                    'eps': eps,
                    'min_samples': min_samples,
                    'n_clusters': n_clusters,
                    'n_noise': n_noise,
                    'silhouette': silhouette,
                    'labels': cluster_labels
                }
                
                dbscan_results.append(result)
                
                if silhouette > best_dbscan_silhouette:
                    best_dbscan_silhouette = silhouette
                    best_dbscan = result
                
                print(f"  DBSCAN eps={eps}, min_samples={min_samples}: {n_clusters} clusters, {n_noise} noise, Sil={silhouette:.3f}")
                
            except Exception as e:
                print(f"  DBSCAN eps={eps}, min_samples={min_samples}: Error - {e}")
    
    clustering_results['dbscan'] = {
        'results': dbscan_results,
        'best_result': best_dbscan,
        'best_silhouette': best_dbscan_silhouette
    }
    
    # HDBSCAN clustering
    print(f"\\n🔍 Testing HDBSCAN clustering...")
    try:
        hdbscan_clusterer = HDBSCAN(min_cluster_size=max(2, len(X_umap_3d) // 10))
        hdbscan_labels = hdbscan_clusterer.fit_predict(X_umap_3d)
        
        n_clusters_hdbscan = len(set(hdbscan_labels)) - (1 if -1 in hdbscan_labels else 0)
        n_noise_hdbscan = list(hdbscan_labels).count(-1)
        
        if n_clusters_hdbscan > 1:
            non_noise_mask = hdbscan_labels != -1
            if np.sum(non_noise_mask) > 1:
                hdbscan_silhouette = silhouette_score(X_umap_3d[non_noise_mask], hdbscan_labels[non_noise_mask])
            else:
                hdbscan_silhouette = -1
        else:
            hdbscan_silhouette = -1
        
        clustering_results['hdbscan'] = {
            'n_clusters': n_clusters_hdbscan,
            'n_noise': n_noise_hdbscan,
            'silhouette': hdbscan_silhouette,
            'labels': hdbscan_labels
        }
        
        print(f"  HDBSCAN: {n_clusters_hdbscan} clusters, {n_noise_hdbscan} noise, Silhouette={hdbscan_silhouette:.3f}")
        
    except Exception as e:
        print(f"  HDBSCAN: Error - {e}")
        clustering_results['hdbscan'] = {'silhouette': -1}
    
    # Determine best clustering method
    best_method = 'kmeans'  # Default to K-means
    best_overall_silhouette = best_kmeans_silhouette
    
    if best_dbscan and best_dbscan['silhouette'] > best_overall_silhouette:
        best_method = 'dbscan'
        best_overall_silhouette = best_dbscan['silhouette']
    
    if clustering_results['hdbscan']['silhouette'] > best_overall_silhouette:
        best_method = 'hdbscan'
        best_overall_silhouette = clustering_results['hdbscan']['silhouette']
    
    print(f"\\n🏆 BEST CLUSTERING METHOD: {best_method.upper()}")
    print(f"   Silhouette Score: {best_overall_silhouette:.3f}")
    
    # Get best clustering labels
    if best_method == 'kmeans':
        best_labels = clustering_results['kmeans']['best_labels']
        best_k = clustering_results['kmeans']['best_k']
    elif best_method == 'dbscan':
        best_labels = best_dbscan['labels']
        best_k = best_dbscan['n_clusters']
    else:  # hdbscan
        best_labels = clustering_results['hdbscan']['labels']
        best_k = clustering_results['hdbscan']['n_clusters']
    
    # DETAILED CLUSTER COMPOSITION ANALYSIS
    print(f"\\n{'='*60}")
    print("DETAILED CLUSTER COMPOSITION ANALYSIS")
    print(f"{'='*60}")
    
    cluster_composition = analyze_cluster_composition(best_labels, sample_names, roi_names, unique_samples)
    
    # Create comprehensive visualization
    create_comprehensive_3d_visualization(X_umap_3d, sample_names, sample_color_map, 
                                        clustering_results, best_method, best_labels, 
                                        dataset_name, output_dir)
    
    # Create cluster composition heatmap
    create_cluster_composition_heatmap(cluster_composition, best_labels, sample_names, 
                                     unique_samples, dataset_name, output_dir)
    
    # Create interactive 3D plots
    create_interactive_3d_plots(X_umap_3d, sample_names, sample_color_map, 
                               best_labels, best_k, best_overall_silhouette,
                               best_method, dataset_name, output_dir)
    
    # Generate detailed report
    generate_detailed_report(cluster_composition, clustering_results, best_method, 
                           dataset_name, output_dir, X_combined_scaled.shape)
    
    # Store all results
    results = {
        'umap_3d_embedding': X_umap_3d,
        'sample_names': sample_names,
        'roi_names': roi_names,
        'unique_samples': unique_samples,
        'clustering_results': clustering_results,
        'best_method': best_method,
        'best_labels': best_labels,
        'best_k': best_k,
        'best_silhouette': best_overall_silhouette,
        'cluster_composition': cluster_composition,
        'sample_color_map': sample_color_map
    }
    
    return results

def analyze_cluster_composition(cluster_labels, sample_names, roi_names, unique_samples):
    """
    Analyze the composition of each cluster in terms of samples/patients.
    
    Returns detailed breakdown of which samples are in which clusters.
    """
    
    # Handle noise points (labeled as -1 in DBSCAN/HDBSCAN)
    unique_clusters = np.unique(cluster_labels)
    if -1 in unique_clusters:
        print(f"\\n⚠️  Found {np.sum(cluster_labels == -1)} noise points (will be analyzed separately)")
    
    cluster_composition = {}
    
    for cluster_id in unique_clusters:
        cluster_mask = cluster_labels == cluster_id
        cluster_samples = sample_names[cluster_mask]
        cluster_rois = roi_names[cluster_mask]
        
        # Count samples in this cluster
        sample_counts = Counter(cluster_samples)
        total_rois = len(cluster_samples)
        
        cluster_name = f"Noise" if cluster_id == -1 else f"Cluster {cluster_id}"
        
        print(f"\\n📋 {cluster_name} ({total_rois} ROIs):")
        print(f"   Sample composition:")
        
        sample_percentages = {}
        for sample, count in sample_counts.items():
            percentage = (count / total_rois) * 100
            sample_percentages[sample] = {'count': count, 'percentage': percentage}
            print(f"     • {sample}: {count} ROIs ({percentage:.1f}%)")
        
        # Identify dominant sample(s)
        max_count = max(sample_counts.values())
        dominant_samples = [sample for sample, count in sample_counts.items() if count == max_count]
        
        if len(dominant_samples) == 1:
            dominant_percentage = (max_count / total_rois) * 100
            if dominant_percentage >= 70:
                print(f"   🎯 DOMINANT SAMPLE: {dominant_samples[0]} ({dominant_percentage:.1f}%)")
            elif dominant_percentage >= 50:
                print(f"   📊 MAJORITY SAMPLE: {dominant_samples[0]} ({dominant_percentage:.1f}%)")
        else:
            print(f"   ⚖️  MIXED CLUSTER: No clear dominant sample")
        
        # Store composition data
        cluster_composition[cluster_id] = {
            'total_rois': total_rois,
            'sample_counts': dict(sample_counts),
            'sample_percentages': sample_percentages,
            'dominant_samples': dominant_samples,
            'cluster_rois': cluster_rois.tolist()
        }
    
    # Cross-tabulation analysis
    print(f"\\n{'='*40}")
    print("CROSS-TABULATION ANALYSIS")
    print(f"{'='*40}")
    
    # Create contingency table
    cluster_labels_clean = cluster_labels.copy()
    if -1 in cluster_labels_clean:
        cluster_labels_clean[cluster_labels_clean == -1] = max(cluster_labels) + 1  # Convert -1 to positive number for easier handling
    
    contingency_table = pd.crosstab(sample_names, cluster_labels_clean, margins=True)
    print(contingency_table)
    
    # Calculate cluster purity (how homogeneous each cluster is)
    print(f"\\n📊 CLUSTER PURITY ANALYSIS:")
    for cluster_id in unique_clusters:
        if cluster_id in cluster_composition:
            composition = cluster_composition[cluster_id]
            max_percentage = max([data['percentage'] for data in composition['sample_percentages'].values()])
            purity_level = "High" if max_percentage >= 80 else "Medium" if max_percentage >= 60 else "Low"
            cluster_name = f"Noise" if cluster_id == -1 else f"Cluster {cluster_id}"
            print(f"   {cluster_name}: {max_percentage:.1f}% purity ({purity_level})")
    
    return cluster_composition

def create_comprehensive_3d_visualization(X_umap_3d, sample_names, sample_color_map, 
                                        clustering_results, best_method, best_labels, 
                                        dataset_name, output_dir):
    """Create comprehensive 3D matplotlib visualization."""
    
    fig = plt.figure(figsize=(20, 12))
    fig.suptitle(f'3D UMAP Clustering Analysis - {dataset_name}', fontsize=FONT_SIZES['annotation'])
    
    # Plot 1: Original samples
    ax1 = fig.add_subplot(231, projection='3d')
    for sample, color in sample_color_map.items():
        sample_mask = sample_names == sample
        ax1.scatter(X_umap_3d[sample_mask, 0], X_umap_3d[sample_mask, 1], X_umap_3d[sample_mask, 2],
                   alpha=0.8, s=40, c=[color], label=sample, edgecolors='black', linewidth=0.5)
    
    ax1.set_title('Original Samples')
    ax1.set_xlabel('UMAP 1')
    ax1.set_ylabel('UMAP 2')
    ax1.set_zlabel('UMAP 3')
    ax1.legend(bbox_to_anchor=(1.05, 1), loc='upper left', fontsize=FONT_SIZES['annotation'])
    
    # Plot 2: Best clustering result
    ax2 = fig.add_subplot(232, projection='3d')
    unique_clusters = np.unique(best_labels)
    
    if -1 in unique_clusters:
        # Handle noise points
        noise_mask = best_labels == -1
        ax2.scatter(X_umap_3d[noise_mask, 0], X_umap_3d[noise_mask, 1], X_umap_3d[noise_mask, 2],
                   alpha=0.5, s=20, c='gray', label='Noise', marker='x')
        cluster_colors = plt.cm.Set1(np.linspace(0, 1, len(unique_clusters) - 1))
        color_idx = 0
    else:
        cluster_colors = plt.cm.Set1(np.linspace(0, 1, len(unique_clusters)))
        color_idx = 0
    
    for cluster_id in unique_clusters:
        if cluster_id == -1:
            continue
        cluster_mask = best_labels == cluster_id
        cluster_points = np.sum(cluster_mask)
        ax2.scatter(X_umap_3d[cluster_mask, 0], X_umap_3d[cluster_mask, 1], X_umap_3d[cluster_mask, 2],
                   alpha=0.8, s=40, c=[cluster_colors[color_idx]], 
                   label=f'Cluster {cluster_id} ({cluster_points})', edgecolors='black', linewidth=0.5)
        color_idx += 1
    
    best_silhouette = clustering_results[best_method]['best_silhouette'] if 'best_silhouette' in clustering_results[best_method] else clustering_results[best_method]['silhouette']
    ax2.set_title(f'Best Clustering: {best_method.upper()}\\n(Silhouette: {best_silhouette:.3f})')
    ax2.set_xlabel('UMAP 1')
    ax2.set_ylabel('UMAP 2')
    ax2.set_zlabel('UMAP 3')
    ax2.legend(bbox_to_anchor=(1.05, 1), loc='upper left', fontsize=FONT_SIZES['annotation'])
    
    # Plot 3: K-means comparison
    ax3 = fig.add_subplot(233, projection='3d')
    if 'kmeans' in clustering_results:
        kmeans_labels = clustering_results['kmeans']['best_labels']
        kmeans_k = clustering_results['kmeans']['best_k']
        kmeans_colors = plt.cm.tab10(np.linspace(0, 1, kmeans_k))
        
        for cluster_id in range(kmeans_k):
            cluster_mask = kmeans_labels == cluster_id
            cluster_points = np.sum(cluster_mask)
            ax3.scatter(X_umap_3d[cluster_mask, 0], X_umap_3d[cluster_mask, 1], X_umap_3d[cluster_mask, 2],
                       alpha=0.8, s=40, c=[kmeans_colors[cluster_id]], 
                       label=f'K{cluster_id} ({cluster_points})', edgecolors='black', linewidth=0.5)
    
    kmeans_sil = clustering_results['kmeans']['best_silhouette']
    ax3.set_title(f'K-means (k={kmeans_k})\\n(Silhouette: {kmeans_sil:.3f})')
    ax3.set_xlabel('UMAP 1')
    ax3.set_ylabel('UMAP 2')
    ax3.set_zlabel('UMAP 3')
    ax3.legend(bbox_to_anchor=(1.05, 1), loc='upper left', fontsize=FONT_SIZES['annotation'])
    
    # Plot 4: DBSCAN if available
    ax4 = fig.add_subplot(234, projection='3d')
    if 'dbscan' in clustering_results and clustering_results['dbscan']['best_result']:
        dbscan_result = clustering_results['dbscan']['best_result']
        dbscan_labels = dbscan_result['labels']
        unique_dbscan = np.unique(dbscan_labels)
        
        if -1 in unique_dbscan:
            noise_mask = dbscan_labels == -1
            ax4.scatter(X_umap_3d[noise_mask, 0], X_umap_3d[noise_mask, 1], X_umap_3d[noise_mask, 2],
                       alpha=0.5, s=20, c='gray', label='Noise', marker='x')
            
        dbscan_colors = plt.cm.Set2(np.linspace(0, 1, len(unique_dbscan)))
        color_idx = 0
        
        for cluster_id in unique_dbscan:
            if cluster_id == -1:
                continue
            cluster_mask = dbscan_labels == cluster_id
            cluster_points = np.sum(cluster_mask)
            ax4.scatter(X_umap_3d[cluster_mask, 0], X_umap_3d[cluster_mask, 1], X_umap_3d[cluster_mask, 2],
                       alpha=0.8, s=40, c=[dbscan_colors[color_idx]], 
                       label=f'DB{cluster_id} ({cluster_points})', edgecolors='black', linewidth=0.5)
            color_idx += 1
        
        ax4.set_title(f'DBSCAN (eps={dbscan_result["eps"]})\\n(Silhouette: {dbscan_result["silhouette"]:.3f})')
    else:
        ax4.text(0.5, 0.5, 0.5, 'DBSCAN\\nNot Available', ha='center', va='center', transform=ax4.transAxes)
        ax4.set_title('DBSCAN')
    
    ax4.set_xlabel('UMAP 1')
    ax4.set_ylabel('UMAP 2')
    ax4.set_zlabel('UMAP 3')
    
    # Plot 5: HDBSCAN if available
    ax5 = fig.add_subplot(235, projection='3d')
    if 'hdbscan' in clustering_results and clustering_results['hdbscan']['silhouette'] > -1:
        hdbscan_labels = clustering_results['hdbscan']['labels']
        unique_hdbscan = np.unique(hdbscan_labels)
        
        if -1 in unique_hdbscan:
            noise_mask = hdbscan_labels == -1
            ax5.scatter(X_umap_3d[noise_mask, 0], X_umap_3d[noise_mask, 1], X_umap_3d[noise_mask, 2],
                       alpha=0.5, s=20, c='gray', label='Noise', marker='x')
        
        hdbscan_colors = plt.cm.Dark2(np.linspace(0, 1, len(unique_hdbscan)))
        color_idx = 0
        
        for cluster_id in unique_hdbscan:
            if cluster_id == -1:
                continue
            cluster_mask = hdbscan_labels == cluster_id
            cluster_points = np.sum(cluster_mask)
            ax5.scatter(X_umap_3d[cluster_mask, 0], X_umap_3d[cluster_mask, 1], X_umap_3d[cluster_mask, 2],
                       alpha=0.8, s=40, c=[hdbscan_colors[color_idx]], 
                       label=f'HDB{cluster_id} ({cluster_points})', edgecolors='black', linewidth=0.5)
            color_idx += 1
        
        hdbscan_sil = clustering_results['hdbscan']['silhouette']
        ax5.set_title(f'HDBSCAN\\n(Silhouette: {hdbscan_sil:.3f})')
    else:
        ax5.text(0.5, 0.5, 0.5, 'HDBSCAN\\nNot Available', ha='center', va='center', transform=ax5.transAxes)
        ax5.set_title('HDBSCAN')
    
    ax5.set_xlabel('UMAP 1')
    ax5.set_ylabel('UMAP 2')
    ax5.set_zlabel('UMAP 3')
    
    # Plot 6: Feature space overview (2D projection)
    ax6 = fig.add_subplot(236)
    for sample, color in sample_color_map.items():
        sample_mask = sample_names == sample
        ax6.scatter(X_umap_3d[sample_mask, 0], X_umap_3d[sample_mask, 1],
                   alpha=0.8, s=40, c=[color], label=sample, edgecolors='black', linewidth=0.5)
    
    ax6.set_title('2D Projection (UMAP 1 vs UMAP 2)')
    ax6.set_xlabel('UMAP 1')
    ax6.set_ylabel('UMAP 2')
    ax6.grid(True, alpha=0.3)
    ax6.legend(bbox_to_anchor=(1.05, 1), loc='upper left', fontsize=FONT_SIZES['annotation'])
    
    plt.tight_layout()
    
    # Save the plot
    output_file = Path(output_dir) / f"{dataset_name.replace(' ', '_')}_3d_umap_comprehensive.png"
    plt.savefig(output_file, dpi=300, bbox_inches='tight')
    print(f"\\n💾 Comprehensive visualization saved: {output_file}")
    
    plt.show()

def create_cluster_composition_heatmap(cluster_composition, cluster_labels, sample_names, 
                                     unique_samples, dataset_name, output_dir):
    """
    Create a heatmap showing the distribution of patients/samples across clusters.
    
    Parameters:
    -----------
    cluster_composition : dict
        Dictionary containing cluster composition data
    cluster_labels : np.ndarray
        Cluster labels for each data point
    sample_names : np.ndarray
        Sample names for each data point
    unique_samples : list
        List of unique sample names
    dataset_name : str
        Name of the dataset
    output_dir : str
        Directory to save the heatmap
    """
    
    print(f"\\n📊 Creating cluster composition heatmap...")
    
    # Create contingency table
    unique_clusters = np.unique(cluster_labels)
    
    # Initialize the heatmap data matrix
    heatmap_data = np.zeros((len(unique_samples), len(unique_clusters)))
    percentage_data = np.zeros((len(unique_samples), len(unique_clusters)))
    
    # Fill the matrix with counts and percentages
    for i, sample in enumerate(unique_samples):
        sample_mask = sample_names == sample
        sample_clusters = cluster_labels[sample_mask]
        total_sample_rois = len(sample_clusters)
        
        for j, cluster_id in enumerate(unique_clusters):
            count = np.sum(sample_clusters == cluster_id)
            heatmap_data[i, j] = count
            percentage_data[i, j] = (count / total_sample_rois) * 100 if total_sample_rois > 0 else 0
    
    # Create cluster labels for display
    cluster_display_labels = []
    for cluster_id in unique_clusters:
        if cluster_id == -1:
            cluster_display_labels.append('Noise')
        else:
            cluster_display_labels.append(f'Cluster {cluster_id}')
    
    # Create the heatmap figure with subplots
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, max(8, len(unique_samples) * 0.5)))
    fig.suptitle(f'Cluster Composition Analysis - {dataset_name}', fontsize=FONT_SIZES['annotation'], fontweight='bold')
    
    # Heatmap 1: Absolute counts
    im1 = ax1.imshow(heatmap_data, cmap='Blues', aspect='auto')
    ax1.set_title('Number of ROIs per Sample-Cluster Combination', fontsize=FONT_SIZES['label'], fontweight='bold')
    ax1.set_xlabel('Clusters', fontsize=FONT_SIZES['label'])
    ax1.set_ylabel('Patients/Samples', fontsize=FONT_SIZES['label'])
    
    # Set ticks and labels
    ax1.set_xticks(range(len(cluster_display_labels)))
    ax1.set_xticklabels(cluster_display_labels, rotation=45, ha='right')
    ax1.set_yticks(range(len(unique_samples)))
    ax1.set_yticklabels(unique_samples)
    
    # Add text annotations for counts
    for i in range(len(unique_samples)):
        for j in range(len(unique_clusters)):
            count = int(heatmap_data[i, j])
            if count > 0:
                color = 'white' if heatmap_data[i, j] > heatmap_data.max() * 0.5 else 'black'
                ax1.text(j, i, str(count), ha='center', va='center', 
                        color=color, fontweight='bold', fontsize=FONT_SIZES['tick'])
    
    # Add colorbar for first heatmap
    cbar1 = plt.colorbar(im1, ax=ax1, shrink=0.8)
    cbar1.set_label('Number of ROIs', fontsize=FONT_SIZES['tick'])
    
    # Heatmap 2: Percentages
    im2 = ax2.imshow(percentage_data, cmap='Reds', aspect='auto')
    ax2.set_title('Percentage of Sample ROIs in Each Cluster', fontsize=FONT_SIZES['label'], fontweight='bold')
    ax2.set_xlabel('Clusters', fontsize=FONT_SIZES['label'])
    ax2.set_ylabel('Patients/Samples', fontsize=FONT_SIZES['label'])
    
    # Set ticks and labels
    ax2.set_xticks(range(len(cluster_display_labels)))
    ax2.set_xticklabels(cluster_display_labels, rotation=45, ha='right')
    ax2.set_yticks(range(len(unique_samples)))
    ax2.set_yticklabels(unique_samples)
    
    # Add text annotations for percentages
    for i in range(len(unique_samples)):
        for j in range(len(unique_clusters)):
            percentage = percentage_data[i, j]
            if percentage > 0:
                color = 'white' if percentage > percentage_data.max() * 0.5 else 'black'
                ax2.text(j, i, f'{percentage:.1f}%', ha='center', va='center', 
                        color=color, fontweight='bold', fontsize=FONT_SIZES['annotation'])
    
    # Add colorbar for second heatmap
    cbar2 = plt.colorbar(im2, ax=ax2, shrink=0.8)
    cbar2.set_label('Percentage (%)', fontsize=FONT_SIZES['tick'])
    
    # Adjust layout to prevent label cutoff
    plt.tight_layout()
    
    # Save the heatmap
    output_file = Path(output_dir) / f"{dataset_name.replace(' ', '_')}_cluster_composition_heatmap.png"
    plt.savefig(output_file, dpi=300, bbox_inches='tight')
    print(f"  ✅ Cluster composition heatmap saved: {output_file}")
    
    plt.show()
    
    # Create an additional detailed analysis table
    create_cluster_summary_table(heatmap_data, percentage_data, unique_samples, 
                                cluster_display_labels, dataset_name, output_dir)

def create_cluster_summary_table(count_data, percentage_data, sample_names, 
                                cluster_labels, dataset_name, output_dir):
    """Create a detailed summary table of cluster compositions."""
    
    print(f"\\n📋 Creating detailed cluster summary table...")
    
    # Create a comprehensive DataFrame
    summary_data = []
    
    for i, sample in enumerate(sample_names):
        total_rois = int(np.sum(count_data[i, :]))
        
        for j, cluster_label in enumerate(cluster_labels):
            count = int(count_data[i, j])
            percentage = percentage_data[i, j]
            
            if count > 0:  # Only include non-zero entries
                summary_data.append({
                    'Sample': sample,
                    'Cluster': cluster_label,
                    'ROI_Count': count,
                    'Percentage_of_Sample': round(percentage, 1),
                    'Total_Sample_ROIs': total_rois
                })
    
    # Convert to DataFrame
    summary_df = pd.DataFrame(summary_data)
    
    if not summary_df.empty:
        # Save as CSV
        csv_file = Path(output_dir) / f"{dataset_name.replace(' ', '_')}_cluster_composition_table.csv"
        summary_df.to_csv(csv_file, index=False)
        print(f"  ✅ Detailed composition table saved: {csv_file}")
        
        # Print summary statistics
        print(f"\\n🔍 CLUSTER COMPOSITION SUMMARY:")
        
        # Group by cluster and show dominant samples
        for cluster in summary_df['Cluster'].unique():
            cluster_data = summary_df[summary_df['Cluster'] == cluster]
            total_cluster_rois = cluster_data['ROI_Count'].sum()
            
            print(f"\\n  {cluster} ({total_cluster_rois} total ROIs):")
            
            # Sort by count to show dominant samples
            cluster_sorted = cluster_data.sort_values('ROI_Count', ascending=False)
            
            for _, row in cluster_sorted.iterrows():
                sample_contribution = (row['ROI_Count'] / total_cluster_rois) * 100
                print(f"    • {row['Sample']}: {row['ROI_Count']} ROIs ({sample_contribution:.1f}% of cluster, {row['Percentage_of_Sample']:.1f}% of sample)")
        
        # Identify cluster characteristics
        print(f"\\n🎯 CLUSTER CHARACTERISTICS:")
        
        for cluster in summary_df['Cluster'].unique():
            cluster_data = summary_df[summary_df['Cluster'] == cluster]
            
            # Find dominant sample in this cluster
            max_count_idx = cluster_data['ROI_Count'].idxmax()
            dominant_sample = cluster_data.loc[max_count_idx, 'Sample']
            dominant_count = cluster_data.loc[max_count_idx, 'ROI_Count']
            total_cluster_rois = cluster_data['ROI_Count'].sum()
            dominant_percentage = (dominant_count / total_cluster_rois) * 100
            
            if dominant_percentage >= 80:
                characteristic = f"HIGHLY {dominant_sample.upper()}-SPECIFIC"
            elif dominant_percentage >= 60:
                characteristic = f"PREDOMINANTLY {dominant_sample.upper()}"
            elif dominant_percentage >= 40:
                characteristic = f"MODERATELY {dominant_sample.upper()}-ENRICHED"
            else:
                characteristic = "MIXED/HETEROGENEOUS"
            
            print(f"  {cluster}: {characteristic} ({dominant_percentage:.1f}% from {dominant_sample})")
    
    else:
        print(f"  ⚠️  No cluster composition data to summarize")

def create_interactive_3d_plots(X_umap_3d, sample_names, sample_color_map, 
                               best_labels, best_k, best_silhouette,
                               best_method, dataset_name, output_dir):
    """Create interactive 3D Plotly visualization focused on clustering results."""
    
    print(f"\\n🎯 Creating Interactive 3D Visualization...")
    
    # Create a DataFrame for easier plotting
    df_3d = pd.DataFrame({
        'UMAP_1': X_umap_3d[:, 0],
        'UMAP_2': X_umap_3d[:, 1], 
        'UMAP_3': X_umap_3d[:, 2],
        'Sample': sample_names,
        'Cluster': best_labels,
        'Index': range(len(X_umap_3d))
    })
    
    # Convert color map to hex colors for Plotly
    sample_colors_hex = {}
    for sample, color in sample_color_map.items():
        if isinstance(color, str):
            sample_colors_hex[sample] = color
        else:
            # Convert matplotlib color to hex
            import matplotlib.colors as mcolors
            sample_colors_hex[sample] = mcolors.to_hex(color)
    
    # Create subplots with 2 interactive 3D scatter plots
    fig = make_subplots(
        rows=1, cols=2,
        specs=[[{'type': 'scatter3d'}, {'type': 'scatter3d'}]],
        subplot_titles=(f'3D UMAP - Original Samples', 
                       f'3D UMAP - {best_method.upper()} Clusters (Silhouette: {best_silhouette:.3f})'),
        horizontal_spacing=0.1
    )
    
    # Plot 1: Original samples
    unique_samples = list(sample_color_map.keys())
    for sample in unique_samples:
        sample_mask = df_3d['Sample'] == sample
        sample_data = df_3d[sample_mask]
        
        fig.add_trace(
            go.Scatter3d(
                x=sample_data['UMAP_1'],
                y=sample_data['UMAP_2'],
                z=sample_data['UMAP_3'],
                mode='markers',
                marker=dict(
                    size=6,
                    color=sample_colors_hex[sample],
                    opacity=0.8,
                    line=dict(width=1, color='black')
                ),
                name=f'{sample} (n={len(sample_data)})',
                text=sample_data['Sample'],
                customdata=sample_data['Index'],
                hovertemplate='<b>Sample: %{text}</b><br>' +
                             'UMAP 1: %{x:.3f}<br>' +
                             'UMAP 2: %{y:.3f}<br>' +
                             'UMAP 3: %{z:.3f}<br>' +
                             'ROI Index: %{customdata}<br>' +
                             '<extra></extra>',
                legendgroup="samples"
            ),
            row=1, col=1
        )
    
    # Plot 2: Clustering results
    unique_clusters = np.unique(best_labels)
    
    # Handle noise points if present
    if -1 in unique_clusters:
        noise_mask = df_3d['Cluster'] == -1
        noise_data = df_3d[noise_mask]
        
        fig.add_trace(
            go.Scatter3d(
                x=noise_data['UMAP_1'],
                y=noise_data['UMAP_2'],
                z=noise_data['UMAP_3'],
                mode='markers',
                marker=dict(
                    size=4,
                    color='gray',
                    opacity=0.6,
                    symbol='x',
                    line=dict(width=1, color='black')
                ),
                name=f'Noise (n={len(noise_data)})',
                text=['Noise'] * len(noise_data),
                customdata=noise_data['Sample'],
                hovertemplate='<b>%{text}</b><br>' +
                             'Sample: %{customdata}<br>' +
                             'UMAP 1: %{x:.3f}<br>' +
                             'UMAP 2: %{y:.3f}<br>' +
                             'UMAP 3: %{z:.3f}<br>' +
                             '<extra></extra>',
                legendgroup="clusters",
                showlegend=True
            ),
            row=1, col=2
        )
        
        cluster_colors = px.colors.qualitative.Set1
    else:
        cluster_colors = px.colors.qualitative.Set1
    
    color_idx = 0
    for cluster_id in unique_clusters:
        if cluster_id == -1:
            continue
            
        cluster_mask = df_3d['Cluster'] == cluster_id
        cluster_data = df_3d[cluster_mask]
        
        fig.add_trace(
            go.Scatter3d(
                x=cluster_data['UMAP_1'],
                y=cluster_data['UMAP_2'],
                z=cluster_data['UMAP_3'],
                mode='markers',
                marker=dict(
                    size=6,
                    color=cluster_colors[color_idx % len(cluster_colors)],
                    opacity=0.8,
                    line=dict(width=1, color='black')
                ),
                name=f'Cluster {cluster_id} (n={len(cluster_data)})',
                text=[f'Cluster {cluster_id}'] * len(cluster_data),
                customdata=cluster_data['Sample'],
                hovertemplate='<b>%{text}</b><br>' +
                             'Sample: %{customdata}<br>' +
                             'UMAP 1: %{x:.3f}<br>' +
                             'UMAP 2: %{y:.3f}<br>' +
                             'UMAP 3: %{z:.3f}<br>' +
                             '<extra></extra>',
                legendgroup="clusters",
                showlegend=True
            ),
            row=1, col=2
        )
        color_idx += 1
    
    # Update layout for better visualization
    fig.update_layout(
        title=dict(
            text=f"Interactive 3D UMAP Clustering Analysis - {dataset_name}",
            x=0.5,
            font=dict(size=16)
        ),
        width=1400,
        height=700,
        margin=dict(l=0, r=0, t=80, b=0),
        scene=dict(
            xaxis_title="UMAP Dimension 1",
            yaxis_title="UMAP Dimension 2", 
            zaxis_title="UMAP Dimension 3",
            camera=dict(eye=dict(x=1.8, y=1.8, z=1.8)),
            bgcolor='rgba(245,245,245,0.8)',
            xaxis=dict(gridcolor='white', gridwidth=2),
            yaxis=dict(gridcolor='white', gridwidth=2),
            zaxis=dict(gridcolor='white', gridwidth=2)
        ),
        scene2=dict(
            xaxis_title="UMAP Dimension 1",
            yaxis_title="UMAP Dimension 2",
            zaxis_title="UMAP Dimension 3", 
            camera=dict(eye=dict(x=1.8, y=1.8, z=1.8)),
            bgcolor='rgba(245,245,245,0.8)',
            xaxis=dict(gridcolor='white', gridwidth=2),
            yaxis=dict(gridcolor='white', gridwidth=2),
            zaxis=dict(gridcolor='white', gridwidth=2)
        ),
        legend=dict(
            orientation="v",
            yanchor="top",
            y=1,
            xanchor="left",
            x=1.02,
            bgcolor="rgba(255,255,255,0.9)"
        )
    )
    
    # Save and show the interactive plot
    output_file = Path(output_dir) / f"{dataset_name.replace(' ', '_')}_interactive_3d_clustering.html"
    pyo.plot(fig, filename=str(output_file), auto_open=True)
    print(f"  ✅ Interactive 3D plot saved: {output_file}")
    print(f"  🌐 Opening in your default web browser...")

def generate_detailed_report(cluster_composition, clustering_results, best_method, 
                           dataset_name, output_dir, data_shape):
    """Generate a detailed text report of the clustering analysis."""
    
    report_file = Path(output_dir) / f"{dataset_name.replace(' ', '_')}_clustering_report.txt"
    
    with open(report_file, 'w') as f:
        f.write(f"{'='*80}\\n")
        f.write(f"3D UMAP CLUSTERING ANALYSIS REPORT\\n")
        f.write(f"Dataset: {dataset_name}\\n")
        f.write(f"{'='*80}\\n\\n")
        
        f.write(f"DATASET OVERVIEW:\\n")
        f.write(f"- Data shape: {data_shape}\\n")
        total_rois = sum([comp['total_rois'] for comp in cluster_composition.values()]) if cluster_composition else 0
        f.write(f"- Total ROIs analyzed: {total_rois}\\n")
        f.write(f"- Analysis method: 3D UMAP + {best_method.upper()} clustering\\n\\n")
        
        f.write(f"CLUSTERING RESULTS SUMMARY:\\n")
        f.write(f"- Best method: {best_method.upper()}\\n")
        if best_method == 'kmeans':
            f.write(f"- Number of clusters: {clustering_results['kmeans']['best_k']}\\n")
            f.write(f"- Silhouette score: {clustering_results['kmeans']['best_silhouette']:.3f}\\n")
        elif best_method == 'dbscan':
            best_result = clustering_results['dbscan']['best_result']
            f.write(f"- Number of clusters: {best_result['n_clusters']}\\n")
            f.write(f"- Noise points: {best_result['n_noise']}\\n")
            f.write(f"- Parameters: eps={best_result['eps']}, min_samples={best_result['min_samples']}\\n")
            f.write(f"- Silhouette score: {best_result['silhouette']:.3f}\\n")
        elif best_method == 'hdbscan':
            f.write(f"- Number of clusters: {clustering_results['hdbscan']['n_clusters']}\\n")
            f.write(f"- Noise points: {clustering_results['hdbscan']['n_noise']}\\n")
            f.write(f"- Silhouette score: {clustering_results['hdbscan']['silhouette']:.3f}\\n")
        
        f.write(f"\\n{'='*60}\\n")
        f.write(f"DETAILED CLUSTER COMPOSITION\\n")
        f.write(f"{'='*60}\\n\\n")
        
        for cluster_id, composition in cluster_composition.items():
            cluster_name = f"Noise" if cluster_id == -1 else f"Cluster {cluster_id}"
            f.write(f"{cluster_name} ({composition['total_rois']} ROIs):\\n")
            f.write(f"  Sample composition:\\n")
            
            for sample, data in composition['sample_percentages'].items():
                f.write(f"    - {sample}: {data['count']} ROIs ({data['percentage']:.1f}%)\\n")
            
            # Determine cluster characteristics
            max_percentage = max([data['percentage'] for data in composition['sample_percentages'].values()])
            if max_percentage >= 80:
                f.write(f"  Characteristics: HIGHLY HOMOGENEOUS ({max_percentage:.1f}% dominant sample)\\n")
            elif max_percentage >= 60:
                f.write(f"  Characteristics: MODERATELY HOMOGENEOUS ({max_percentage:.1f}% majority sample)\\n")
            else:
                f.write(f"  Characteristics: HETEROGENEOUS (mixed samples)\\n")
            
            if len(composition['dominant_samples']) == 1:
                f.write(f"  Dominant sample: {composition['dominant_samples'][0]}\\n")
            
            f.write(f"\\n")
        
        f.write(f"{'='*60}\\n")
        f.write(f"METHOD COMPARISON\\n")
        f.write(f"{'='*60}\\n\\n")
        
        f.write(f"K-means clustering:\\n")
        if 'kmeans' in clustering_results:
            f.write(f"  - Best k: {clustering_results['kmeans']['best_k']}\\n")
            f.write(f"  - Best silhouette: {clustering_results['kmeans']['best_silhouette']:.3f}\\n")
            f.write(f"  - Tested k values: {list(clustering_results['kmeans']['scores'].keys())}\\n")
        
        f.write(f"\\nDBSCAN clustering:\\n")
        if 'dbscan' in clustering_results and clustering_results['dbscan']['best_result']:
            best_db = clustering_results['dbscan']['best_result']
            f.write(f"  - Best configuration: eps={best_db['eps']}, min_samples={best_db['min_samples']}\\n")
            f.write(f"  - Clusters found: {best_db['n_clusters']}\\n")
            f.write(f"  - Noise points: {best_db['n_noise']}\\n")
            f.write(f"  - Best silhouette: {best_db['silhouette']:.3f}\\n")
        else:
            f.write(f"  - No valid DBSCAN clusters found\\n")
        
        f.write(f"\\nHDBSCAN clustering:\\n")
        if 'hdbscan' in clustering_results and clustering_results['hdbscan']['silhouette'] > -1:
            f.write(f"  - Clusters found: {clustering_results['hdbscan']['n_clusters']}\\n")
            f.write(f"  - Noise points: {clustering_results['hdbscan']['n_noise']}\\n")
            f.write(f"  - Silhouette score: {clustering_results['hdbscan']['silhouette']:.3f}\\n")
        else:
            f.write(f"  - No valid HDBSCAN clusters found\\n")
        
        f.write(f"\\n{'='*60}\\n")
        f.write(f"RECOMMENDATIONS\\n")
        f.write(f"{'='*60}\\n\\n")
        
        # Generate recommendations based on results
        if best_method == 'kmeans':
            f.write(f"1. K-means clustering provided the best separation in 3D UMAP space\\n")
            f.write(f"2. Consider the optimal number of clusters (k={clustering_results['kmeans']['best_k']}) for further analysis\\n")
            if clustering_results['kmeans']['best_silhouette'] > 0.5:
                f.write(f"3. Good clustering quality (silhouette > 0.5) suggests meaningful patient groups\\n")
            elif clustering_results['kmeans']['best_silhouette'] > 0.3:
                f.write(f"3. Moderate clustering quality suggests some patient grouping structure\\n")
            else:
                f.write(f"3. Low clustering quality suggests limited patient grouping in this feature space\\n")
        
        elif best_method in ['dbscan', 'hdbscan']:
            f.write(f"1. Density-based clustering ({best_method.upper()}) found natural patient groupings\\n")
            f.write(f"2. Consider investigating noise points - they may represent outlier cases\\n")
            f.write(f"3. The automatic cluster detection suggests inherent structure in the data\\n")
        
        # Sample-specific recommendations
        pure_clusters = [cid for cid, comp in cluster_composition.items() 
                        if max([data['percentage'] for data in comp['sample_percentages'].values()]) >= 80]
        
        if pure_clusters:
            f.write(f"\\n4. High-purity clusters found: {len(pure_clusters)} clusters are sample-specific\\n")
            f.write(f"   This suggests strong sample-specific patterns in the track features\\n")
        else:
            f.write(f"\\n4. No high-purity clusters found - samples show overlapping feature patterns\\n")
            f.write(f"   Consider investigating what drives the clustering beyond sample origin\\n")
    
    print(f"\\n📝 Detailed report saved: {report_file}")

# Dataset-specific functions (same paths as autoencoder script)
def run_umap_clustering_pleural_samples():
    """Run 3D UMAP clustering analysis on Pleural Samples dataset"""
    return analyze_umap_3d_clustering(
        analysis_folder=r"C:\Users\20203080\OneDrive - TU Eindhoven\Documents\Uni\Thesis\Results\Pleural Samples\data_analysis",
        output_dir=r"C:\Users\20203080\OneDrive - TU Eindhoven\Documents\Uni\Thesis\Scripts\comparative_analysis",
        dataset_name="Pleural Samples"
    )

def run_umap_clustering_leukemia():
    """Run 3D UMAP clustering analysis on Leukemia dataset"""
    return analyze_umap_3d_clustering(
        analysis_folder=r"C:\Users\20203080\OneDrive - TU Eindhoven\Documents\Uni\Thesis\Results\Leukemia_split", 
        output_dir=r"C:\Users\20203080\OneDrive - TU Eindhoven\Documents\Uni\Thesis\Scripts\comparative_analysis",
        dataset_name="Leukemia"
    )

def run_umap_clustering_leukemia_fast():
    """Run 3D UMAP clustering analysis on Leukemia Fast dataset"""
    return analyze_umap_3d_clustering(
        analysis_folder=r"C:\Users\20203080\OneDrive - TU Eindhoven\Documents\Uni\Thesis\Results\Leukemia_fast_mode",
        output_dir=r"C:\Users\20203080\OneDrive - TU Eindhoven\Documents\Uni\Thesis\Scripts\comparative_analysis", 
        dataset_name="Leukemia Fast Non Split"
    )

def analyze_roi_cluster_patterns(results_df, hdbscan_labels, dataset_name, output_dir):
    """
    Analyze how tracks from each ROI are distributed across HDBSCAN clusters.
    This helps identify potential cell type patterns across different patients/samples.
    
    Parameters:
    -----------
    results_df : pd.DataFrame
        DataFrame containing track data with sample, ROI, and cluster information
    hdbscan_labels : np.ndarray
        HDBSCAN cluster labels for each track
    dataset_name : str
        Name of the dataset for file naming
    output_dir : str
        Directory to save analysis results
        
    Returns:
    --------
    dict : Dictionary containing ROI cluster analysis results
    """
    
    print(f"\n{'='*80}")
    print("ROI-CLUSTER PATTERN ANALYSIS (HDBSCAN)")
    print("Analyzing how tracks from each ROI distribute across clusters")
    print(f"{'='*80}")
    
    # Add HDBSCAN labels to the dataframe
    analysis_df = results_df.copy()
    analysis_df['hdbscan_cluster'] = hdbscan_labels
    
    # Get unique clusters (excluding noise points)
    unique_clusters = np.unique(hdbscan_labels)
    clusters = [c for c in unique_clusters if c != -1]  # Remove noise
    has_noise = -1 in unique_clusters
    
    print(f"Found {len(clusters)} HDBSCAN clusters" + (f" + noise points" if has_noise else ""))
    
    # Analyze each ROI
    roi_cluster_data = []
    roi_names = analysis_df['full_roi_name'].unique()
    
    print(f"\nAnalyzing {len(roi_names)} ROIs...")
    
    for roi_name in roi_names:
        roi_tracks = analysis_df[analysis_df['full_roi_name'] == roi_name]
        total_tracks = len(roi_tracks)
        sample_name = roi_tracks['sample'].iloc[0]
        
        # Count tracks in each cluster for this ROI
        cluster_counts = {}
        cluster_percentages = {}
        
        for cluster_id in clusters:
            count = np.sum(roi_tracks['hdbscan_cluster'] == cluster_id)
            cluster_counts[cluster_id] = count
            cluster_percentages[cluster_id] = (count / total_tracks) * 100 if total_tracks > 0 else 0
        
        # Count noise points
        noise_count = np.sum(roi_tracks['hdbscan_cluster'] == -1) if has_noise else 0
        noise_percentage = (noise_count / total_tracks) * 100 if total_tracks > 0 else 0
        
        # Find dominant cluster(s)
        if cluster_counts:
            max_count = max(cluster_counts.values())
            dominant_clusters = [cid for cid, count in cluster_counts.items() if count == max_count]
            dominant_cluster_id = dominant_clusters[0] if len(dominant_clusters) == 1 else "Mixed"
            dominant_percentage = cluster_percentages[dominant_clusters[0]] if len(dominant_clusters) == 1 else max_count/total_tracks*100
        else:
            dominant_cluster_id = "Noise" if noise_count > 0 else "None"
            dominant_percentage = noise_percentage
        
        # Calculate cluster diversity (how many clusters have >5% of tracks)
        significant_clusters = [cid for cid, pct in cluster_percentages.items() if pct >= 5.0]
        cluster_diversity = len(significant_clusters)
        
        # Determine ROI cluster pattern type
        if dominant_percentage >= 80:
            pattern_type = "Homogeneous"  # Dominated by single cluster
        elif dominant_percentage >= 60:
            pattern_type = "Enriched"     # Enriched in one cluster but mixed
        elif cluster_diversity >= 3:
            pattern_type = "Multi-cluster" # Multiple significant clusters
        elif noise_percentage >= 50:
            pattern_type = "Noisy"        # Mostly noise points
        else:
            pattern_type = "Mixed"        # No clear pattern
        
        roi_data = {
            'roi_name': roi_name,
            'sample': sample_name,
            'total_tracks': total_tracks,
            'cluster_counts': cluster_counts.copy(),
            'cluster_percentages': cluster_percentages.copy(),
            'noise_count': noise_count,
            'noise_percentage': noise_percentage,
            'dominant_cluster': dominant_cluster_id,
            'dominant_percentage': dominant_percentage,
            'cluster_diversity': cluster_diversity,
            'pattern_type': pattern_type
        }
        
        roi_cluster_data.append(roi_data)
    
    # Convert to DataFrame for easier analysis
    roi_analysis_df = pd.DataFrame(roi_cluster_data)
    
    # COMPREHENSIVE ANALYSIS AND REPORTING
    print(f"\n{'='*60}")
    print("ROI CLUSTER PATTERN SUMMARY")
    print(f"{'='*60}")
    
    # Pattern type distribution
    pattern_counts = roi_analysis_df['pattern_type'].value_counts()
    print(f"\nROI Pattern Types:")
    for pattern, count in pattern_counts.items():
        percentage = (count / len(roi_analysis_df)) * 100
        print(f"  {pattern}: {count} ROIs ({percentage:.1f}%)")
    
    # Sample-wise analysis
    print(f"\n{'='*60}")
    print("SAMPLE-WISE CLUSTER PATTERNS")
    print(f"{'='*60}")
    
    sample_analysis = {}
    for sample in roi_analysis_df['sample'].unique():
        sample_rois = roi_analysis_df[roi_analysis_df['sample'] == sample]
        
        print(f"\n🔬 {sample} ({len(sample_rois)} ROIs):")
        
        # Pattern distribution in this sample
        sample_patterns = sample_rois['pattern_type'].value_counts()
        for pattern, count in sample_patterns.items():
            pct = (count / len(sample_rois)) * 100
            print(f"  {pattern}: {count} ROIs ({pct:.1f}%)")
        
        # Dominant clusters in this sample
        dominant_clusters = sample_rois['dominant_cluster'].value_counts()
        print(f"  Dominant clusters:")
        for cluster, count in dominant_clusters.head(5).items():
            if cluster not in ["Mixed", "None", "Noise"]:
                pct = (count / len(sample_rois)) * 100
                print(f"    Cluster {cluster}: {count} ROIs ({pct:.1f}%)")
        
        sample_analysis[sample] = {
            'n_rois': len(sample_rois),
            'pattern_distribution': dict(sample_patterns),
            'dominant_clusters': dict(dominant_clusters)
        }
    
    # CROSS-SAMPLE CLUSTER ANALYSIS
    print(f"\n{'='*60}")
    print("CROSS-SAMPLE CLUSTER ANALYSIS")
    print("Identifying clusters that appear across multiple patients")
    print(f"{'='*60}")
    
    cluster_sample_analysis = {}
    for cluster_id in clusters:
        cluster_rois = roi_analysis_df[roi_analysis_df['dominant_cluster'] == cluster_id]
        samples_with_cluster = cluster_rois['sample'].unique()
        
        if len(samples_with_cluster) > 1:  # Cross-patient cluster
            print(f"\n🌐 Cluster {cluster_id} (Cross-patient cluster):")
            print(f"  Found in {len(samples_with_cluster)} patients: {', '.join(samples_with_cluster)}")
            print(f"  Total ROIs dominated: {len(cluster_rois)}")
            
            # Show distribution across patients
            for sample in samples_with_cluster:
                sample_cluster_rois = cluster_rois[cluster_rois['sample'] == sample]
                avg_dominance = sample_cluster_rois['dominant_percentage'].mean()
                print(f"    {sample}: {len(sample_cluster_rois)} ROIs (avg {avg_dominance:.1f}% dominance)")
                
        elif len(samples_with_cluster) == 1:  # Patient-specific cluster
            sample = samples_with_cluster[0]
            print(f"\n👤 Cluster {cluster_id} (Patient-specific: {sample}):")
            print(f"  Exclusive to {sample} ({len(cluster_rois)} ROIs)")
        
        cluster_sample_analysis[cluster_id] = {
            'samples': list(samples_with_cluster),
            'n_samples': len(samples_with_cluster),
            'n_rois': len(cluster_rois),
            'cross_patient': len(samples_with_cluster) > 1
        }
    
    # POTENTIAL CELL TYPE ANALYSIS
    print(f"\n{'='*60}")
    print("POTENTIAL CELL TYPE IDENTIFICATION")
    print("Analyzing cluster characteristics for cell type signatures")
    print(f"{'='*60}")
    
    cell_type_candidates = []
    
    for cluster_id in clusters:
        cluster_info = cluster_sample_analysis[cluster_id]
        
        # Criteria for potential cell type:
        # 1. Cross-patient (appears in multiple patients)
        # 2. Consistent pattern (multiple ROIs with high dominance)
        
        if cluster_info['cross_patient'] and cluster_info['n_rois'] >= 3:
            cluster_rois = roi_analysis_df[roi_analysis_df['dominant_cluster'] == cluster_id]
            avg_dominance = cluster_rois['dominant_percentage'].mean()
            consistency = np.std(cluster_rois['dominant_percentage'])
            
            cell_type_score = (cluster_info['n_samples'] * cluster_info['n_rois'] * avg_dominance) / (consistency + 1)
            
            cell_type_candidates.append({
                'cluster_id': cluster_id,
                'n_patients': cluster_info['n_samples'],
                'n_rois': cluster_info['n_rois'],
                'avg_dominance': avg_dominance,
                'consistency': consistency,
                'cell_type_score': cell_type_score,
                'patients': cluster_info['samples']
            })
    
    # Sort by cell type score
    cell_type_candidates.sort(key=lambda x: x['cell_type_score'], reverse=True)
    
    print(f"\nTop Cell Type Candidates:")
    for i, candidate in enumerate(cell_type_candidates[:5], 1):
        print(f"\n  {i}. Cluster {candidate['cluster_id']} (Score: {candidate['cell_type_score']:.1f})")
        print(f"     Patients: {', '.join(candidate['patients'])} ({candidate['n_patients']} patients)")
        print(f"     ROIs: {candidate['n_rois']} (avg {candidate['avg_dominance']:.1f}% dominance)")
        print(f"     Consistency: {candidate['consistency']:.1f}% std deviation")
    
    # SAVE DETAILED RESULTS
    print(f"\n{'='*60}")
    print("SAVING DETAILED ANALYSIS RESULTS")
    print(f"{'='*60}")
    
    # Save ROI-cluster analysis CSV
    roi_analysis_file = os.path.join(output_dir, f"{dataset_name.lower().replace(' ', '_')}_roi_cluster_analysis.csv")
    roi_analysis_df.to_csv(roi_analysis_file, index=False)
    print(f"✅ ROI cluster analysis saved: {roi_analysis_file}")
    
    # Save cell type candidates
    if cell_type_candidates:
        cell_type_df = pd.DataFrame(cell_type_candidates)
        cell_type_file = os.path.join(output_dir, f"{dataset_name.lower().replace(' ', '_')}_cell_type_candidates.csv")
        cell_type_df.to_csv(cell_type_file, index=False)
        print(f"✅ Cell type candidates saved: {cell_type_file}")
    
    # Create ROI-cluster heatmap
    create_roi_cluster_heatmap(roi_analysis_df, clusters, dataset_name, output_dir)
    
    return {
        'roi_analysis': roi_analysis_df,
        'sample_analysis': sample_analysis,
        'cluster_sample_analysis': cluster_sample_analysis,
        'cell_type_candidates': cell_type_candidates,
        'pattern_distribution': dict(pattern_counts)
    }

def create_roi_cluster_heatmap(roi_analysis_df, clusters, dataset_name, output_dir):
    """Create a heatmap showing ROI cluster patterns"""
    
    print(f"\n📊 Creating ROI-cluster pattern heatmap...")
    
    # Handle large datasets by sampling or grouping
    max_rois_for_heatmap = 200  # Maximum ROIs to display without sampling
    
    if len(roi_analysis_df) > max_rois_for_heatmap:
        print(f"  ⚠️  Large dataset detected: {len(roi_analysis_df)} ROIs")
        print(f"  🎯 Creating sample-wise summary heatmap instead of individual ROI heatmap")
        
        # Create sample-wise aggregated heatmap instead
        create_sample_cluster_summary_heatmap(roi_analysis_df, clusters, dataset_name, output_dir)
        
        # Also create a top ROIs heatmap showing most interesting patterns
        create_top_rois_heatmap(roi_analysis_df, clusters, dataset_name, output_dir, max_rois_for_heatmap)
        
        return
    
    # Original detailed ROI heatmap for smaller datasets
    # Prepare data for heatmap
    roi_names = roi_analysis_df['roi_name'].tolist()
    samples = roi_analysis_df['sample'].tolist()
    
    # Create matrix: ROIs x Clusters
    heatmap_data = np.zeros((len(roi_analysis_df), len(clusters)))
    
    for i, (_, roi_data) in enumerate(roi_analysis_df.iterrows()):
        for j, cluster_id in enumerate(clusters):
            heatmap_data[i, j] = roi_data['cluster_percentages'].get(cluster_id, 0)
    
    # Create the heatmap
    plt.figure(figsize=(max(12, len(clusters) * 1.5), max(8, len(roi_names) * 0.3)))
    
    # Use custom colormap
    cmap = plt.cm.RdYlBu_r
    
    im = plt.imshow(heatmap_data, cmap=cmap, aspect='auto', vmin=0, vmax=100)
    
    # Set labels
    plt.xlabel('HDBSCAN Clusters', fontsize=FONT_SIZES['label'], fontweight='bold')
    plt.ylabel('ROIs', fontsize=FONT_SIZES['label'], fontweight='bold')
    plt.title(f'ROI-Cluster Distribution Heatmap - {dataset_name}\\n(Percentage of tracks per ROI in each cluster)', 
              fontsize=FONT_SIZES['subtitle'], fontweight='bold')
    
    # Set ticks
    plt.xticks(range(len(clusters)), [f'C{c}' for c in clusters])
    
    # For ROI labels, show sample_roiName format (abbreviated)
    roi_labels = [f"{roi_data['sample'][:3]}_{roi_data['roi_name'].split('_')[-1]}" 
                  for _, roi_data in roi_analysis_df.iterrows()]
    plt.yticks(range(len(roi_names)), roi_labels, fontsize=FONT_SIZES['annotation'])
    
    # Add colorbar
    cbar = plt.colorbar(im)
    cbar.set_label('Percentage of tracks (%)', fontsize=FONT_SIZES['label'])
    
    # Add sample grouping lines
    current_sample = None
    for i, sample in enumerate(samples):
        if sample != current_sample:
            if i > 0:
                plt.axhline(y=i-0.5, color='black', linewidth=1.5, alpha=0.7)
            current_sample = sample
    
    plt.tight_layout()
    
    # Save the heatmap
    heatmap_file = os.path.join(output_dir, f"{dataset_name.lower().replace(' ', '_')}_roi_cluster_heatmap.png")
    plt.savefig(heatmap_file, dpi=300, bbox_inches='tight')
    print(f"  ✅ ROI-cluster heatmap saved: {heatmap_file}")
    
    plt.show()

def create_sample_cluster_summary_heatmap(roi_analysis_df, clusters, dataset_name, output_dir):
    """Create a sample-wise summary heatmap for large datasets"""
    
    print(f"  📊 Creating sample-wise cluster summary heatmap...")
    
    # Group by sample and calculate average cluster percentages
    sample_summary = {}
    
    for sample in roi_analysis_df['sample'].unique():
        sample_rois = roi_analysis_df[roi_analysis_df['sample'] == sample]
        
        # Calculate average percentage across all ROIs in this sample
        sample_cluster_avg = {}
        for cluster_id in clusters:
            percentages = [roi_data['cluster_percentages'].get(cluster_id, 0) 
                          for _, roi_data in sample_rois.iterrows()]
            sample_cluster_avg[cluster_id] = np.mean(percentages)
        
        sample_summary[sample] = {
            'n_rois': len(sample_rois),
            'cluster_averages': sample_cluster_avg
        }
    
    # Create heatmap data
    samples = list(sample_summary.keys())
    heatmap_data = np.zeros((len(samples), len(clusters)))
    
    for i, sample in enumerate(samples):
        for j, cluster_id in enumerate(clusters):
            heatmap_data[i, j] = sample_summary[sample]['cluster_averages'][cluster_id]
    
    # Create the heatmap
    plt.figure(figsize=(max(12, len(clusters) * 2), max(8, len(samples) * 1)))
    
    cmap = plt.cm.RdYlBu_r
    im = plt.imshow(heatmap_data, cmap=cmap, aspect='auto', vmin=0, vmax=100)
    
    # Set labels
    plt.xlabel('HDBSCAN Clusters', fontsize=FONT_SIZES['subtitle'], fontweight='bold')
    plt.ylabel('Samples/Patients', fontsize=FONT_SIZES['subtitle'], fontweight='bold')
    plt.title(f'Sample-wise Cluster Distribution Summary - {dataset_name}\\n(Average percentage of tracks per sample in each cluster)', 
              fontsize=FONT_SIZES['annotation'], fontweight='bold')
    
    # Set ticks
    plt.xticks(range(len(clusters)), [f'Cluster {c}' for c in clusters])
    
    # Sample labels with ROI counts
    sample_labels = [f"{sample}\\n({sample_summary[sample]['n_rois']} ROIs)" for sample in samples]
    plt.yticks(range(len(samples)), sample_labels, fontsize=FONT_SIZES['tick'])
    
    # Add colorbar
    cbar = plt.colorbar(im)
    cbar.set_label('Average percentage of tracks (%)', fontsize=FONT_SIZES['label'])
    
    # Add text annotations for values
    for i in range(len(samples)):
        for j in range(len(clusters)):
            value = heatmap_data[i, j]
            if value > 5:  # Only show significant values
                plt.text(j, i, f'{value:.1f}%', ha='center', va='center', 
                        color='white' if value > 50 else 'black', fontweight='bold', fontsize=FONT_SIZES['annotation'])
    
    plt.tight_layout()
    
    # Save the heatmap
    heatmap_file = os.path.join(output_dir, f"{dataset_name.lower().replace(' ', '_')}_sample_cluster_summary.png")
    plt.savefig(heatmap_file, dpi=300, bbox_inches='tight')
    print(f"    ✅ Sample cluster summary saved: {heatmap_file}")
    
    plt.show()

def create_top_rois_heatmap(roi_analysis_df, clusters, dataset_name, output_dir, max_rois=200):
    """Create a heatmap showing the most interesting ROI patterns"""
    
    print(f"  🎯 Creating top {max_rois} ROIs heatmap (most interesting patterns)...")
    
    # Score ROIs by "interestingness" - prioritize:
    # 1. High dominance in any cluster (homogeneous ROIs)
    # 2. Multi-cluster patterns
    # 3. Cross-patient clusters
    
    roi_scores = []
    
    for _, roi_data in roi_analysis_df.iterrows():
        score = 0
        
        # High dominance bonus
        if roi_data['dominant_percentage'] >= 80:
            score += 100
        elif roi_data['dominant_percentage'] >= 60:
            score += 50
        
        # Multi-cluster bonus
        if roi_data['cluster_diversity'] >= 3:
            score += 30
        elif roi_data['cluster_diversity'] >= 2:
            score += 15
        
        # Pattern type bonus
        pattern_bonuses = {
            'Homogeneous': 40,
            'Enriched': 25,
            'Multi-cluster': 35,
            'Mixed': 10,
            'Noisy': 5
        }
        score += pattern_bonuses.get(roi_data['pattern_type'], 0)
        
        # Cross-patient cluster bonus (if dominant cluster appears in multiple samples)
        # This requires checking if the dominant cluster appears in other samples
        if roi_data['dominant_cluster'] not in ['Mixed', 'None', 'Noise']:
            other_samples_with_cluster = roi_analysis_df[
                (roi_analysis_df['dominant_cluster'] == roi_data['dominant_cluster']) & 
                (roi_analysis_df['sample'] != roi_data['sample'])
            ]
            if len(other_samples_with_cluster) > 0:
                score += 25  # Cross-patient bonus
        
        roi_scores.append((roi_data.name, score))
    
    # Sort by score and take top ROIs
    roi_scores.sort(key=lambda x: x[1], reverse=True)
    top_roi_indices = [idx for idx, score in roi_scores[:max_rois]]
    
    # Create heatmap for top ROIs
    top_rois_df = roi_analysis_df.iloc[top_roi_indices]
    
    # Prepare data for heatmap
    roi_names = top_rois_df['roi_name'].tolist()
    samples = top_rois_df['sample'].tolist()
    
    # Create matrix: ROIs x Clusters
    heatmap_data = np.zeros((len(top_rois_df), len(clusters)))
    
    for i, (_, roi_data) in enumerate(top_rois_df.iterrows()):
        for j, cluster_id in enumerate(clusters):
            heatmap_data[i, j] = roi_data['cluster_percentages'].get(cluster_id, 0)
    
    # Create the heatmap
    plt.figure(figsize=(max(12, len(clusters) * 1.5), max(8, len(roi_names) * 0.2)))
    
    cmap = plt.cm.RdYlBu_r
    im = plt.imshow(heatmap_data, cmap=cmap, aspect='auto', vmin=0, vmax=100)
    
    # Set labels
    plt.xlabel('HDBSCAN Clusters', fontsize=FONT_SIZES['label'], fontweight='bold')
    plt.ylabel('Top ROIs (by pattern interest)', fontsize=FONT_SIZES['label'], fontweight='bold')
    plt.title(f'Top {len(top_rois_df)} Most Interesting ROI Patterns - {dataset_name}\\n(Sorted by pattern significance and cross-patient relevance)', 
              fontsize=FONT_SIZES['subtitle'], fontweight='bold')
    
    # Set ticks
    plt.xticks(range(len(clusters)), [f'C{c}' for c in clusters])
    
    # For ROI labels, show sample_roiName format with pattern type
    roi_labels = [f"{roi_data['sample'][:3]}_{roi_data['roi_name'].split('_')[-1]} ({roi_data['pattern_type'][:4]})" 
                  for _, roi_data in top_rois_df.iterrows()]
    plt.yticks(range(len(roi_names)), roi_labels, fontsize=FONT_SIZES['annotation'])
    
    # Add colorbar
    cbar = plt.colorbar(im)
    cbar.set_label('Percentage of tracks (%)', fontsize=FONT_SIZES['label'])
    
    # Add sample grouping lines
    current_sample = None
    for i, sample in enumerate(samples):
        if sample != current_sample:
            if i > 0:
                plt.axhline(y=i-0.5, color='black', linewidth=1, alpha=0.5)
            current_sample = sample
    
    plt.tight_layout()
    
    # Save the heatmap
    heatmap_file = os.path.join(output_dir, f"{dataset_name.lower().replace(' ', '_')}_top_roi_patterns.png")
    plt.savefig(heatmap_file, dpi=300, bbox_inches='tight')
    print(f"    ✅ Top ROI patterns heatmap saved: {heatmap_file}")
    
    plt.show()

def analyze_track_behaviors_in_rois(results_df, hdbscan_labels, dataset_name, output_dir):
    """
    Analyze track behaviors (HDBSCAN clusters) within each ROI to identify cell type signatures.
    Each cluster represents a distinct track behavior, and the combination of behaviors 
    within an ROI can indicate the cell type.
    
    Parameters:
    -----------
    results_df : pd.DataFrame
        DataFrame containing track data with ROI information
    hdbscan_labels : np.ndarray
        HDBSCAN cluster labels representing track behaviors
    dataset_name : str
        Name of the dataset
    output_dir : str
        Directory to save analysis results
        
    Returns:
    --------
    dict : Dictionary containing behavior analysis results
    """
    
    print(f"\n{'='*80}")
    print("TRACK BEHAVIOR ANALYSIS IN ROIs")
    print("Analyzing combinations of track behaviors within each ROI")
    print("Each HDBSCAN cluster = distinct track behavior pattern")
    print(f"{'='*80}")
    
    # Add HDBSCAN labels to dataframe
    analysis_df = results_df.copy()
    analysis_df['behavior_cluster'] = hdbscan_labels
    
    # Get unique behaviors (clusters, excluding noise)
    unique_behaviors = np.unique(hdbscan_labels)
    behaviors = [b for b in unique_behaviors if b != -1]  # Remove noise
    has_noise = -1 in unique_behaviors
    
    print(f"Found {len(behaviors)} distinct track behaviors" + (f" + noise tracks" if has_noise else ""))
    
    # Analyze behavior profiles for each ROI
    roi_behavior_profiles = []
    roi_names = analysis_df['full_roi_name'].unique()
    
    print(f"\nAnalyzing behavior profiles for {len(roi_names)} ROIs...")
    
    for roi_name in roi_names:
        roi_tracks = analysis_df[analysis_df['full_roi_name'] == roi_name]
        total_tracks = len(roi_tracks)
        sample_name = roi_tracks['sample'].iloc[0]
        
        # Calculate behavior fractions
        behavior_fractions = {}
        behavior_counts = {}
        
        for behavior_id in behaviors:
            count = np.sum(roi_tracks['behavior_cluster'] == behavior_id)
            behavior_counts[behavior_id] = count
            behavior_fractions[behavior_id] = (count / total_tracks) * 100 if total_tracks > 0 else 0
        
        # Noise fraction
        noise_count = np.sum(roi_tracks['behavior_cluster'] == -1) if has_noise else 0
        noise_fraction = (noise_count / total_tracks) * 100 if total_tracks > 0 else 0
        
        # Identify dominant behaviors (>10% of tracks)
        significant_behaviors = {bid: frac for bid, frac in behavior_fractions.items() if frac >= 10.0}
        
        # Create behavior signature (sorted list of significant behaviors)
        behavior_signature = sorted(significant_behaviors.keys(), key=lambda x: behavior_fractions[x], reverse=True)
        
        # Calculate behavior diversity (Shannon entropy-like measure)
        fractions = [f for f in behavior_fractions.values() if f > 0]
        if fractions:
            # Normalize fractions to sum to 1
            norm_fractions = np.array(fractions) / 100.0
            behavior_diversity = -np.sum(norm_fractions * np.log2(norm_fractions + 1e-10))
        else:
            behavior_diversity = 0
        
        # Classify ROI based on behavior pattern
        if len(significant_behaviors) == 1:
            pattern_class = "Single-Behavior"
            dominant_behavior = behavior_signature[0]
        elif len(significant_behaviors) == 2:
            pattern_class = "Dual-Behavior"
            dominant_behavior = behavior_signature[0]
        elif len(significant_behaviors) >= 3:
            pattern_class = "Multi-Behavior"
            dominant_behavior = behavior_signature[0]
        elif noise_fraction >= 50:
            pattern_class = "Noisy"
            dominant_behavior = "Noise"
        else:
            pattern_class = "Low-Activity"
            dominant_behavior = "None"
        
        roi_profile = {
            'roi_name': roi_name,
            'sample': sample_name,
            'total_tracks': total_tracks,
            'behavior_fractions': behavior_fractions.copy(),
            'behavior_counts': behavior_counts.copy(),
            'noise_fraction': noise_fraction,
            'noise_count': noise_count,
            'significant_behaviors': list(significant_behaviors.keys()),
            'behavior_signature': behavior_signature[:3],  # Top 3 behaviors
            'behavior_diversity': behavior_diversity,
            'pattern_class': pattern_class,
            'dominant_behavior': dominant_behavior
        }
        
        roi_behavior_profiles.append(roi_profile)
    
    # Convert to DataFrame
    behavior_df = pd.DataFrame(roi_behavior_profiles)
    
    print(f"\n{'='*60}")
    print("BEHAVIOR PATTERN CLASSIFICATION")
    print(f"{'='*60}")
    
    # Show pattern distribution
    pattern_counts = behavior_df['pattern_class'].value_counts()
    print(f"\nROI Behavior Pattern Distribution:")
    for pattern, count in pattern_counts.items():
        pct = (count / len(behavior_df)) * 100
        print(f"  {pattern}: {count} ROIs ({pct:.1f}%)")
    
    # CELL TYPE IDENTIFICATION BASED ON BEHAVIOR COMBINATIONS
    print(f"\n{'='*60}")
    print("CELL TYPE IDENTIFICATION")
    print("Clustering ROIs by behavior signatures")
    print(f"{'='*60}")
    
    # Create behavior profile matrix for clustering
    behavior_matrix = np.zeros((len(behavior_df), len(behaviors)))
    
    for i, profile in enumerate(roi_behavior_profiles):
        for j, behavior_id in enumerate(behaviors):
            behavior_matrix[i, j] = profile['behavior_fractions'].get(behavior_id, 0)
    
    # Cluster ROIs based on behavior profiles
    from sklearn.cluster import KMeans
    from sklearn.preprocessing import StandardScaler
    
    # Scale behavior fractions
    scaler = StandardScaler()
    behavior_matrix_scaled = scaler.fit_transform(behavior_matrix)
    
    # Determine optimal number of cell type clusters
    max_cell_types = min(8, len(behavior_df) // 3)  # At most 8 cell types, at least 3 ROIs per type
    
    if max_cell_types >= 2:
        # Use K-means to identify cell types based on behavior profiles
        cell_type_kmeans = KMeans(n_clusters=max_cell_types, random_state=42, n_init=10)
        cell_type_labels = cell_type_kmeans.fit_predict(behavior_matrix_scaled)
        
        # Calculate silhouette score for cell type clustering
        if len(np.unique(cell_type_labels)) > 1:
            cell_type_silhouette = silhouette_score(behavior_matrix_scaled, cell_type_labels)
            print(f"Cell type clustering silhouette score: {cell_type_silhouette:.3f}")
        else:
            cell_type_silhouette = -1
            
        # Add cell type labels to behavior DataFrame
        behavior_df['cell_type_cluster'] = cell_type_labels
        
        # Analyze each potential cell type
        cell_type_analysis = {}
        
        for cell_type_id in range(max_cell_types):
            cell_type_rois = behavior_df[behavior_df['cell_type_cluster'] == cell_type_id]
            
            if len(cell_type_rois) == 0:
                continue
                
            print(f"\n🔬 Potential Cell Type {cell_type_id} ({len(cell_type_rois)} ROIs):")
            
            # Calculate average behavior profile for this cell type
            avg_behavior_profile = {}
            for behavior_id in behaviors:
                fractions = [roi['behavior_fractions'].get(behavior_id, 0) for roi in roi_behavior_profiles 
                           if roi_behavior_profiles.index(roi) in cell_type_rois.index]
                avg_behavior_profile[behavior_id] = np.mean(fractions)
            
            # Find characteristic behaviors (>15% average)
            characteristic_behaviors = {bid: frac for bid, frac in avg_behavior_profile.items() if frac >= 15.0}
            
            print(f"  Characteristic behaviors:")
            for behavior_id, fraction in sorted(characteristic_behaviors.items(), key=lambda x: x[1], reverse=True):
                print(f"    Behavior {behavior_id}: {fraction:.1f}% of tracks (avg)")
            
            # Show sample distribution
            sample_counts = cell_type_rois['sample'].value_counts()
            print(f"  Found in samples: {', '.join(sample_counts.index.tolist())}")
            for sample, count in sample_counts.items():
                pct = (count / len(cell_type_rois)) * 100
                print(f"    {sample}: {count} ROIs ({pct:.1f}%)")
            
            # Determine if this is a cross-patient cell type
            cross_patient = len(sample_counts) > 1
            print(f"  Cross-patient cell type: {'Yes' if cross_patient else 'No'}")
            
            # Calculate consistency (how similar are the behavior profiles within this cell type)
            behavior_variability = []
            for behavior_id in behaviors:
                fractions = [roi['behavior_fractions'].get(behavior_id, 0) for roi in roi_behavior_profiles 
                           if roi_behavior_profiles.index(roi) in cell_type_rois.index]
                if len(fractions) > 1:
                    behavior_variability.append(np.std(fractions))
            
            avg_variability = np.mean(behavior_variability) if behavior_variability else 0
            consistency_score = 100 - avg_variability  # Higher is more consistent
            
            print(f"  Behavior consistency: {consistency_score:.1f}% (lower variability = more consistent)")
            
            cell_type_analysis[cell_type_id] = {
                'n_rois': len(cell_type_rois),
                'avg_behavior_profile': avg_behavior_profile,
                'characteristic_behaviors': characteristic_behaviors,
                'sample_distribution': dict(sample_counts),
                'cross_patient': cross_patient,
                'consistency_score': consistency_score,
                'roi_list': cell_type_rois['roi_name'].tolist()
            }
    else:
        print(f"⚠️  Too few ROIs ({len(behavior_df)}) for meaningful cell type clustering")
        cell_type_labels = np.zeros(len(behavior_df))
        cell_type_analysis = {}
        cell_type_silhouette = -1
    
    # CROSS-SAMPLE BEHAVIOR ANALYSIS
    print(f"\n{'='*60}")
    print("CROSS-SAMPLE BEHAVIOR ANALYSIS")
    print(f"{'='*60}")
    
    sample_behavior_summary = {}
    for sample in behavior_df['sample'].unique():
        sample_rois = behavior_df[behavior_df['sample'] == sample]
        
        print(f"\n🧬 {sample} ({len(sample_rois)} ROIs):")
        
        # Calculate average behavior profile for this sample
        sample_avg_behaviors = {}
        for behavior_id in behaviors:
            fractions = [roi['behavior_fractions'].get(behavior_id, 0) for _, roi in sample_rois.iterrows()]
            sample_avg_behaviors[behavior_id] = np.mean(fractions)
        
        # Show top behaviors in this sample
        top_behaviors = sorted(sample_avg_behaviors.items(), key=lambda x: x[1], reverse=True)[:3]
        print(f"  Top behaviors:")
        for behavior_id, avg_fraction in top_behaviors:
            if avg_fraction >= 5:  # Only show significant behaviors
                print(f"    Behavior {behavior_id}: {avg_fraction:.1f}% (average across ROIs)")
        
        # Show pattern class distribution
        pattern_dist = sample_rois['pattern_class'].value_counts()
        print(f"  Pattern distribution:")
        for pattern, count in pattern_dist.items():
            pct = (count / len(sample_rois)) * 100
            print(f"    {pattern}: {count} ROIs ({pct:.1f}%)")
        
        sample_behavior_summary[sample] = {
            'n_rois': len(sample_rois),
            'avg_behavior_profile': sample_avg_behaviors,
            'top_behaviors': dict(top_behaviors),
            'pattern_distribution': dict(pattern_dist)
        }
    
    # SAVE RESULTS
    print(f"\n{'='*60}")
    print("SAVING BEHAVIOR ANALYSIS RESULTS")
    print(f"{'='*60}")
    
    # Save detailed behavior profiles
    behavior_file = os.path.join(output_dir, f"{dataset_name.lower().replace(' ', '_')}_roi_behavior_profiles.csv")
    behavior_df.to_csv(behavior_file, index=False)
    print(f"✅ ROI behavior profiles saved: {behavior_file}")
    
    # Save cell type analysis if available
    if cell_type_analysis:
        cell_type_summary = []
        for ct_id, ct_data in cell_type_analysis.items():
            summary_row = {
                'cell_type_id': ct_id,
                'n_rois': ct_data['n_rois'],
                'cross_patient': ct_data['cross_patient'],
                'consistency_score': ct_data['consistency_score'],
                'samples': ', '.join(ct_data['sample_distribution'].keys()),
                'top_behavior_1': max(ct_data['characteristic_behaviors'].items(), key=lambda x: x[1])[0] if ct_data['characteristic_behaviors'] else 'None',
                'top_behavior_1_fraction': max(ct_data['characteristic_behaviors'].items(), key=lambda x: x[1])[1] if ct_data['characteristic_behaviors'] else 0
            }
            cell_type_summary.append(summary_row)
        
        cell_type_df = pd.DataFrame(cell_type_summary)
        cell_type_file = os.path.join(output_dir, f"{dataset_name.lower().replace(' ', '_')}_cell_type_behaviors.csv")
        cell_type_df.to_csv(cell_type_file, index=False)
        print(f"✅ Cell type behavior analysis saved: {cell_type_file}")
    
    # Create visualizations
    create_behavior_profile_heatmap(behavior_df, behaviors, dataset_name, output_dir)
    
    if len(cell_type_analysis) > 1:
        create_cell_type_behavior_summary(cell_type_analysis, behaviors, dataset_name, output_dir)
    
    return {
        'roi_behavior_profiles': behavior_df,
        'cell_type_analysis': cell_type_analysis,
        'sample_behavior_summary': sample_behavior_summary,
        'behavior_matrix': behavior_matrix,
        'cell_type_silhouette': cell_type_silhouette if 'cell_type_silhouette' in locals() else -1
    }

def cluster_rois_by_behavior_profiles(roi_behavior_df, behavior_matrix, behavior_labels, dataset_name):
    """
    Cluster ROIs based on their track behavior compositions. This creates a second level
    of clustering where each ROI is represented by its behavior profile (% of tracks in each cluster).
    
    Parameters:
    -----------
    roi_behavior_df : pd.DataFrame
        DataFrame containing ROI behavior profiles from analyze_track_behaviors_in_rois
    behavior_matrix : np.ndarray
        Matrix of behavior percentages for each ROI
    behavior_labels : list
        Labels for each behavior/cluster
    dataset_name : str
        Name of the dataset
        
    Returns:
    --------
    dict : Dictionary containing ROI-level clustering results
    """
    
    print(f"\n{'='*80}")
    print("ROI-LEVEL CLUSTERING BASED ON BEHAVIOR PROFILES")
    print("Creating 'behavior fingerprints' for each ROI and clustering similar ROIs")
    print("This identifies cell types based on track behavior combinations")
    print(f"{'='*80}")
    
    if len(roi_behavior_df) < 3:
        print(f"⚠️  Too few ROIs ({len(roi_behavior_df)}) for meaningful clustering")
        return None
    
    print(f"Clustering {len(roi_behavior_df)} ROIs based on {len(behavior_labels)} behavior features")
    
    behavior_matrix_scaled = behavior_matrix
    # CLUSTER DIRECTLY ON BEHAVIOR PROFILES (NO UMAP FOR ROI CLUSTERING)
    print(f"\n🎯 Clustering ROIs directly on behavior percentages...")
    print(f"   (Skipping UMAP for ROI clustering as requested)")
    
    # Use scaled behavior profiles directly for clustering
    clustering_data = behavior_matrix_scaled
    clustering_data_name = "scaled behavior profiles"
    behavior_umap = None  # No UMAP for ROI clustering
    
    print(f"  ✅ Using direct behavior profiles for clustering")
    
    # Initialize clustering results storage
    clustering_results = {}
    best_method = None
    best_silhouette = -1
    best_labels = None
    best_k = 2
    
    print(f"\n🔍 Clustering {len(roi_behavior_df)} ROIs using {clustering_data_name}")
    print(f"   Input dimensions: {clustering_data.shape}")
    
    # TRY K-MEANS CLUSTERING
    print(f"\n🔍 Testing K-means clustering...")
    from sklearn.cluster import KMeans
    from sklearn.metrics import silhouette_score
    
    max_k = min(8, len(roi_behavior_df) // 3)
    if max_k >= 2:
        kmeans_results = {}
        best_kmeans_silhouette = -1
        best_kmeans_k = 2
        
        for k in range(2, max_k + 1):
            try:
                kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
                labels = kmeans.fit_predict(clustering_data)
                
                if len(np.unique(labels)) > 1:
                    silhouette = silhouette_score(clustering_data, labels)
                    
                    kmeans_results[k] = {
                        'k': k,
                        'labels': labels,
                        'silhouette': silhouette,
                        'centroids': kmeans.cluster_centers_
                    }
                    
                    print(f"  K={k}: silhouette={silhouette:.3f}")
                    
                    if silhouette > best_kmeans_silhouette:
                        best_kmeans_silhouette = silhouette
                        best_kmeans_k = k
                        
            except Exception as e:
                print(f"  K={k}: Failed ({e})")
        
        clustering_results['kmeans'] = {
            'scores': kmeans_results,
            'best_k': best_kmeans_k,
            'best_silhouette': best_kmeans_silhouette,
            'best_labels': kmeans_results.get(best_kmeans_k, {}).get('labels', None)
        }
        
        if best_kmeans_silhouette > best_silhouette:
            best_silhouette = best_kmeans_silhouette
            best_method = 'kmeans'
            best_labels = kmeans_results[best_kmeans_k]['labels']
            best_k = best_kmeans_k
    
    # TRY HIERARCHICAL CLUSTERING
    print(f"\n🌳 Testing Hierarchical clustering...")
    try:
        from sklearn.cluster import AgglomerativeClustering
        
        hierarchical_results = {}
        best_hierarchical_silhouette = -1
        best_hierarchical_k = 2
        
        for k in range(2, max_k + 1):
            try:
                hierarchical = AgglomerativeClustering(n_clusters=k, linkage='ward')
                labels = hierarchical.fit_predict(clustering_data)
                
                if len(np.unique(labels)) > 1:
                    silhouette = silhouette_score(clustering_data, labels)
                    
                    hierarchical_results[k] = {
                        'k': k,
                        'labels': labels,
                        'silhouette': silhouette
                    }
                    
                    print(f"  K={k}: silhouette={silhouette:.3f}")
                    
                    if silhouette > best_hierarchical_silhouette:
                        best_hierarchical_silhouette = silhouette
                        best_hierarchical_k = k
                        
            except Exception as e:
                print(f"  K={k}: Failed ({e})")
        
        clustering_results['hierarchical'] = {
            'scores': hierarchical_results,
            'best_k': best_hierarchical_k,
            'best_silhouette': best_hierarchical_silhouette,
            'best_labels': hierarchical_results.get(best_hierarchical_k, {}).get('labels', None)
        }
        
        if best_hierarchical_silhouette > best_silhouette:
            best_silhouette = best_hierarchical_silhouette
            best_method = 'hierarchical'
            best_labels = hierarchical_results[best_hierarchical_k]['labels']
            best_k = best_hierarchical_k
            
    except Exception as e:
        print(f"Hierarchical clustering failed: {e}")
    
    # TRY HDBSCAN CLUSTERING
    print(f"\n🔍 Testing HDBSCAN clustering...")
    try:
        from sklearn.cluster import HDBSCAN
        
        # Adaptive HDBSCAN parameters for ROI clustering
        n_rois = len(roi_behavior_df)
        
        # For ROI clustering, we want smaller, more granular clusters
        min_cluster_size = max(2, n_rois // 10)  # Allow smaller clusters for ROI-level
        min_samples = max(1, min_cluster_size // 2)
        
        print(f"  HDBSCAN parameters: min_cluster_size={min_cluster_size}, min_samples={min_samples}")
        
        hdbscan = HDBSCAN(
            min_cluster_size=min_cluster_size,
            min_samples=min_samples,
            metric='euclidean'
        )
        
        hdbscan_labels = hdbscan.fit_predict(clustering_data)
        
        # Check if HDBSCAN found meaningful clusters
        unique_labels = np.unique(hdbscan_labels)
        n_clusters = len(unique_labels[unique_labels != -1])  # Exclude noise (-1)
        n_noise = np.sum(hdbscan_labels == -1)
        
        print(f"  HDBSCAN results: {n_clusters} clusters, {n_noise} noise points")
        
        if n_clusters >= 2 and n_noise < len(roi_behavior_df) * 0.8:  # At least 2 clusters, not too much noise
            # Calculate silhouette score (exclude noise points for fair comparison)
            non_noise_mask = hdbscan_labels != -1
            if np.sum(non_noise_mask) > 1 and len(np.unique(hdbscan_labels[non_noise_mask])) > 1:
                hdbscan_silhouette = silhouette_score(clustering_data[non_noise_mask], 
                                                    hdbscan_labels[non_noise_mask])
                
                print(f"  HDBSCAN silhouette (non-noise): {hdbscan_silhouette:.3f}")
                
                clustering_results['hdbscan'] = {
                    'labels': hdbscan_labels,
                    'n_clusters': n_clusters,
                    'n_noise': n_noise,
                    'silhouette': hdbscan_silhouette,
                    'cluster_persistence': hdbscan.cluster_persistence_,
                    'probabilities': hdbscan.probabilities_
                }
                
                # Update best method if HDBSCAN is better
                if hdbscan_silhouette > best_silhouette:
                    best_silhouette = hdbscan_silhouette
                    best_method = 'hdbscan'
                    best_labels = hdbscan_labels
                    best_k = n_clusters
            else:
                print(f"  ❌ HDBSCAN: Too few non-noise points for silhouette calculation")
        else:
            print(f"  ❌ HDBSCAN: No suitable clustering found (too few clusters or too much noise)")
                
    except Exception as e:
        print(f"HDBSCAN clustering failed: {e}")
    
    # TRY DBSCAN CLUSTERING
    print(f"\n🔍 Testing DBSCAN clustering...")
    try:
        from sklearn.cluster import DBSCAN
        from sklearn.neighbors import NearestNeighbors
        
        # Adaptive eps selection using the k-distance graph method
        print(f"  📊 Calculating adaptive eps values...")
        
        # Use k=min_samples for k-nearest neighbors
        k = min(3, len(roi_behavior_df) // 2)
        nbrs = NearestNeighbors(n_neighbors=k)
        nbrs.fit(clustering_data)
        distances, indices = nbrs.kneighbors(clustering_data)
        
        # Sort distances to k-th nearest neighbor
        k_distances = np.sort(distances[:, k-1])
        
        # Calculate adaptive eps values based on data distribution
        percentiles = [50, 70, 85, 95]
        eps_values = [np.percentile(k_distances, p) for p in percentiles]
        
        # Add some manual values that might work better for standardized data
        eps_values.extend([0.5, 1.0, 1.5, 2.0])
        eps_values = sorted(list(set(eps_values)))  # Remove duplicates and sort
        
        min_samples_values = [2, 3, max(2, len(roi_behavior_df) // 8)]
        
        print(f"  🎯 Testing eps values: {[f'{e:.2f}' for e in eps_values]}")
        print(f"  🎯 Testing min_samples: {min_samples_values}")
        
        best_dbscan_silhouette = -1
        best_dbscan_result = None
        
        for eps in eps_values:
            for min_samples in min_samples_values:
                try:
                    dbscan = DBSCAN(eps=eps, min_samples=min_samples)
                    labels = dbscan.fit_predict(clustering_data)
                    
                    n_clusters = len(set(labels)) - (1 if -1 in labels else 0)
                    n_noise = list(labels).count(-1)
                    noise_ratio = n_noise / len(labels)
                    
                    # More lenient criteria for ROI clustering
                    if n_clusters >= 2 and noise_ratio < 0.7:  # At least 2 clusters, <70% noise
                        # Calculate silhouette only on non-noise points
                        non_noise_mask = labels != -1
                        if np.sum(non_noise_mask) >= 4:  # Need at least 4 points for silhouette
                            silhouette = silhouette_score(clustering_data[non_noise_mask], 
                                                         labels[non_noise_mask])
                            
                            print(f"  eps={eps:.2f}, min_samples={min_samples}: {n_clusters} clusters, {n_noise} noise ({noise_ratio:.1%}), silhouette={silhouette:.3f}")
                            
                            if silhouette > best_dbscan_silhouette:
                                best_dbscan_silhouette = silhouette
                                best_dbscan_result = {
                                    'eps': eps,
                                    'min_samples': min_samples,
                                    'labels': labels,
                                    'n_clusters': n_clusters,
                                    'n_noise': n_noise,
                                    'silhouette': silhouette,
                                    'noise_ratio': noise_ratio
                                }
                        else:
                            print(f"  eps={eps:.2f}, min_samples={min_samples}: {n_clusters} clusters, {n_noise} noise (too few non-noise points for silhouette)")
                    else:
                        if n_clusters < 2:
                            print(f"  eps={eps:.2f}, min_samples={min_samples}: {n_clusters} clusters (too few clusters)")
                        else:
                            print(f"  eps={eps:.2f}, min_samples={min_samples}: {n_clusters} clusters, {n_noise} noise ({noise_ratio:.1%}) (too much noise)")
                        
                except Exception as e:
                    print(f"  eps={eps:.2f}, min_samples={min_samples}: Failed ({e})")
        
        if best_dbscan_result:
            clustering_results['dbscan'] = {
                'best_result': best_dbscan_result,
                'best_silhouette': best_dbscan_silhouette
            }
            
            print(f"  ✅ Best DBSCAN: eps={best_dbscan_result['eps']:.2f}, {best_dbscan_result['n_clusters']} clusters, silhouette={best_dbscan_silhouette:.3f}")
            
            if best_dbscan_silhouette > best_silhouette:
                best_silhouette = best_dbscan_silhouette
                best_method = 'dbscan'
                best_labels = best_dbscan_result['labels']
                best_k = best_dbscan_result['n_clusters']
        else:
            print(f"  ❌ DBSCAN: No suitable clustering found with current parameters")
                
    except Exception as e:
        print(f"DBSCAN clustering failed: {e}")
    
    if best_method is None:
        print("❌ All clustering methods failed!")
        return None
    
    print(f"\n🏆 BEST ROI CLUSTERING METHOD: {best_method.upper()}")
    print(f"   Clusters: {best_k}")
    print(f"   Silhouette Score: {best_silhouette:.3f}")
    
    # Add cluster labels to the ROI dataframe
    roi_cluster_df = roi_behavior_df.copy()
    roi_cluster_df['roi_cluster'] = best_labels
    
    return {
        'clustering_results': clustering_results,
        'best_method': best_method,
        'best_k': best_k,
        'best_silhouette': best_silhouette,
        'best_labels': best_labels,
        'roi_cluster_df': roi_cluster_df,
        'behavior_umap': behavior_umap,
        'clustering_data': clustering_data,
        'original_behavior_matrix': behavior_matrix,
        'scaled_behavior_matrix': behavior_matrix_scaled
    }

def cluster_rois_by_behavior_profiles_old(results_df, hdbscan_labels, dataset_name, output_dir):
    """
    DEPRECATED: Old version of ROI clustering - kept for reference
    Use cluster_rois_by_behavior_profiles() instead
    """
    
    # Get unique behaviors
    unique_behaviors = np.unique(hdbscan_labels)
    behaviors = [b for b in unique_behaviors if b != -1]
    has_noise = -1 in unique_behaviors
    
    print(f"Using {len(behaviors)} track behaviors as features for ROI clustering")
    if has_noise:
        print(f"Including noise fraction as additional feature")
    
    # Create behavior profiles for each ROI
    roi_profiles = []
    roi_names = results_df['full_roi_name'].unique()
    
    print(f"Creating behavior profiles for {len(roi_names)} ROIs...")
    
    for roi_name in roi_names:
        roi_tracks = results_df[results_df['full_roi_name'] == roi_name]
        total_tracks = len(roi_tracks)
        sample_name = roi_tracks['sample'].iloc[0]
        
        # Calculate behavior fractions
        behavior_fractions = []
        behavior_labels = []
        
        for behavior_id in behaviors:
            count = np.sum(roi_tracks['hdbscan_cluster'] == behavior_id)
            fraction = (count / total_tracks) * 100 if total_tracks > 0 else 0
            behavior_fractions.append(fraction)
            behavior_labels.append(f'Behavior_{behavior_id}')
        
        # Add noise fraction if present
        if has_noise:
            noise_count = np.sum(roi_tracks['hdbscan_cluster'] == -1)
            noise_fraction = (noise_count / total_tracks) * 100 if total_tracks > 0 else 0
            behavior_fractions.append(noise_fraction)
            behavior_labels.append('Noise')
        
        roi_profile = {
            'roi_name': roi_name,
            'sample': sample_name,
            'total_tracks': total_tracks,
            'behavior_fractions': behavior_fractions,
            'behavior_labels': behavior_labels
        }
        
        roi_profiles.append(roi_profile)
    
    # Convert to matrix for clustering
    behavior_matrix = np.array([profile['behavior_fractions'] for profile in roi_profiles])
    roi_names_list = [profile['roi_name'] for profile in roi_profiles]
    sample_names_list = [profile['sample'] for profile in roi_profiles]
    
    print(f"Behavior profile matrix: {behavior_matrix.shape[0]} ROIs × {behavior_matrix.shape[1]} behavior features")
    
    # Standardize behavior profiles
    from sklearn.preprocessing import StandardScaler
    scaler = StandardScaler()
    behavior_matrix_scaled = scaler.fit_transform(behavior_matrix)
    
    print(f"Standardized behavior profiles for clustering")
    
    # MULTIPLE CLUSTERING APPROACHES ON ROI BEHAVIOR PROFILES
    print(f"\n{'='*60}")
    print("CLUSTERING ROIs BY BEHAVIOR PROFILES")
    print(f"{'='*60}")
    
    roi_clustering_results = {}
    
    # 1. K-MEANS CLUSTERING ON BEHAVIOR PROFILES
    print(f"\n🔍 K-means clustering of ROIs by behavior profiles...")
    
    max_k = min(8, len(roi_profiles) // 3)  # At least 3 ROIs per cluster
    kmeans_scores = {}
    best_kmeans_k = 2
    best_kmeans_silhouette = -1
    
    if max_k >= 2:
        for k in range(2, max_k + 1):
            kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
            roi_labels = kmeans.fit_predict(behavior_matrix_scaled)
            
            silhouette = silhouette_score(behavior_matrix_scaled, roi_labels)
            kmeans_scores[k] = {
                'labels': roi_labels,
                'silhouette': silhouette,
                'centroids': kmeans.cluster_centers_
            }
            
            print(f"  K={k}: Silhouette={silhouette:.4f}")
            
            if silhouette > best_kmeans_silhouette:
                best_kmeans_silhouette = silhouette
                best_kmeans_k = k
        
        roi_clustering_results['kmeans'] = {
            'scores': kmeans_scores,
            'best_k': best_kmeans_k,
            'best_silhouette': best_kmeans_silhouette,
            'best_labels': kmeans_scores[best_kmeans_k]['labels']
        }
        
        print(f"  ✅ Best K-means: K={best_kmeans_k}, Silhouette={best_kmeans_silhouette:.4f}")
    
    # 2. HIERARCHICAL CLUSTERING
    print(f"\n🔍 Hierarchical clustering of ROIs...")
    
    from sklearn.cluster import AgglomerativeClustering
    from scipy.cluster.hierarchy import dendrogram, linkage
    from scipy.spatial.distance import pdist
    
    # Try different numbers of clusters
    best_hierarchical_k = best_kmeans_k
    hierarchical_scores = {}
    best_hierarchical_silhouette = -1
    
    for k in range(2, max_k + 1):
        hierarchical = AgglomerativeClustering(n_clusters=k, linkage='ward')
        roi_labels = hierarchical.fit_predict(behavior_matrix_scaled)
        
        silhouette = silhouette_score(behavior_matrix_scaled, roi_labels)
        hierarchical_scores[k] = {
            'labels': roi_labels,
            'silhouette': silhouette
        }
        
        print(f"  K={k}: Silhouette={silhouette:.4f}")
        
        if silhouette > best_hierarchical_silhouette:
            best_hierarchical_silhouette = silhouette
            best_hierarchical_k = k
    
    roi_clustering_results['hierarchical'] = {
        'scores': hierarchical_scores,
        'best_k': best_hierarchical_k,
        'best_silhouette': best_hierarchical_silhouette,
        'best_labels': hierarchical_scores[best_hierarchical_k]['labels']
    }
    
    print(f"  ✅ Best Hierarchical: K={best_hierarchical_k}, Silhouette={best_hierarchical_silhouette:.4f}")
    
    # 3. DBSCAN ON BEHAVIOR PROFILES
    print(f"\n🔍 DBSCAN clustering of ROIs...")
    
    from sklearn.cluster import DBSCAN
    
    eps_values = [0.5, 0.7, 1.0, 1.5, 2.0]
    min_samples_values = [2, 3, 4]
    
    best_dbscan = None
    best_dbscan_silhouette = -1
    
    for eps in eps_values:
        for min_samples in min_samples_values:
            try:
                dbscan = DBSCAN(eps=eps, min_samples=min_samples)
                roi_labels = dbscan.fit_predict(behavior_matrix_scaled)
                
                n_clusters = len(set(roi_labels)) - (1 if -1 in roi_labels else 0)
                n_noise = list(roi_labels).count(-1)
                
                if n_clusters > 1:
                    non_noise_mask = roi_labels != -1
                    if np.sum(non_noise_mask) > 3:
                        silhouette = silhouette_score(behavior_matrix_scaled[non_noise_mask], roi_labels[non_noise_mask])
                    else:
                        silhouette = -1
                else:
                    silhouette = -1
                
                result = {
                    'eps': eps,
                    'min_samples': min_samples,
                    'labels': roi_labels,
                    'n_clusters': n_clusters,
                    'n_noise': n_noise,
                    'silhouette': silhouette
                }
                
                if silhouette > best_dbscan_silhouette:
                    best_dbscan_silhouette = silhouette
                    best_dbscan = result
                
                print(f"  eps={eps}, min_samples={min_samples}: {n_clusters} clusters, {n_noise} noise, silhouette={silhouette:.4f}")
                
            except Exception as e:
                continue
    
    roi_clustering_results['dbscan'] = {
        'best_result': best_dbscan,
        'best_silhouette': best_dbscan_silhouette
    }
    
    if best_dbscan:
        print(f"  ✅ Best DBSCAN: eps={best_dbscan['eps']}, {best_dbscan['n_clusters']} clusters, Silhouette={best_dbscan_silhouette:.4f}")
    
    # DETERMINE BEST ROI CLUSTERING METHOD
    best_roi_method = 'kmeans'
    best_roi_silhouette = best_kmeans_silhouette
    best_roi_labels = roi_clustering_results['kmeans']['best_labels']
    
    if best_hierarchical_silhouette > best_roi_silhouette:
        best_roi_method = 'hierarchical'
        best_roi_silhouette = best_hierarchical_silhouette
        best_roi_labels = roi_clustering_results['hierarchical']['best_labels']
    
    if best_dbscan and best_dbscan_silhouette > best_roi_silhouette:
        best_roi_method = 'dbscan'
        best_roi_silhouette = best_dbscan_silhouette
        best_roi_labels = best_dbscan['labels']
    
    print(f"\n🏆 BEST ROI CLUSTERING: {best_roi_method.upper()}")
    print(f"   Silhouette Score: {best_roi_silhouette:.4f}")
    
    # ANALYZE ROI CLUSTERS (CELL TYPES)
    print(f"\n{'='*60}")
    print("ROI CLUSTER ANALYSIS (CELL TYPE IDENTIFICATION)")
    print(f"{'='*60}")
    
    # Create ROI clustering DataFrame
    roi_cluster_df = pd.DataFrame({
        'roi_name': roi_names_list,
        'sample': sample_names_list,
        'total_tracks': [profile['total_tracks'] for profile in roi_profiles],
        'roi_cluster': best_roi_labels
    })
    
    # Add behavior fractions as columns
    for i, label in enumerate(roi_profiles[0]['behavior_labels']):
        roi_cluster_df[f'{label}_fraction'] = behavior_matrix[:, i]
    
    # Analyze each ROI cluster
    unique_roi_clusters = np.unique(best_roi_labels)
    if -1 in unique_roi_clusters:
        unique_roi_clusters = [c for c in unique_roi_clusters if c != -1]  # Remove noise if present
    
    roi_cluster_analysis = {}
    
    for cluster_id in unique_roi_clusters:
        cluster_rois = roi_cluster_df[roi_cluster_df['roi_cluster'] == cluster_id]
        
        print(f"\n🔬 ROI Cluster {cluster_id} ({len(cluster_rois)} ROIs):")
        print(f"   Potential Cell Type #{cluster_id}")
        
        # Sample distribution
        sample_counts = cluster_rois['sample'].value_counts()
        print(f"   Sample distribution:")
        for sample, count in sample_counts.items():
            pct = (count / len(cluster_rois)) * 100
            print(f"     {sample}: {count} ROIs ({pct:.1f}%)")
        
        # Average behavior profile for this cluster
        behavior_cols = [col for col in roi_cluster_df.columns if col.endswith('_fraction')]
        avg_behavior_profile = cluster_rois[behavior_cols].mean()
        
        print(f"   Characteristic behavior profile:")
        for behavior_col, avg_fraction in avg_behavior_profile.items():
            if avg_fraction >= 5.0:  # Only show significant behaviors
                behavior_name = behavior_col.replace('_fraction', '')
                print(f"     {behavior_name}: {avg_fraction:.1f}% of tracks (avg)")
        
        # Cross-patient validation
        cross_patient = len(sample_counts) > 1
        print(f"   Cross-patient cell type: {'Yes' if cross_patient else 'No'}")
        
        # Consistency within cluster
        behavior_variability = cluster_rois[behavior_cols].std().mean()
        consistency_score = 100 - behavior_variability
        print(f"   Behavior consistency: {consistency_score:.1f}%")
        
        roi_cluster_analysis[cluster_id] = {
            'n_rois': len(cluster_rois),
            'sample_distribution': dict(sample_counts),
            'avg_behavior_profile': dict(avg_behavior_profile),
            'cross_patient': cross_patient,
            'consistency_score': consistency_score,
            'roi_list': cluster_rois['roi_name'].tolist()
        }
    
    # SAVE RESULTS
    print(f"\n{'='*60}")
    print("SAVING ROI CLUSTERING RESULTS")
    print(f"{'='*60}")
    
    # Save ROI cluster assignments
    roi_cluster_file = os.path.join(output_dir, f"{dataset_name.lower().replace(' ', '_')}_roi_clusters_by_behavior.csv")
    roi_cluster_df.to_csv(roi_cluster_file, index=False)
    print(f"✅ ROI cluster assignments saved: {roi_cluster_file}")
    
    # Save behavior profiles matrix
    behavior_profiles_df = pd.DataFrame(
        behavior_matrix, 
        columns=roi_profiles[0]['behavior_labels'],
        index=[f"{sample}_{roi}" for sample, roi in zip(sample_names_list, roi_names_list)]
    )
    behavior_profiles_file = os.path.join(output_dir, f"{dataset_name.lower().replace(' ', '_')}_roi_behavior_profiles_matrix.csv")
    behavior_profiles_df.to_csv(behavior_profiles_file)
    print(f"✅ Behavior profiles matrix saved: {behavior_profiles_file}")
    
    # CREATE VISUALIZATIONS
    create_roi_behavior_clustering_visualizations(
        roi_cluster_df, behavior_matrix, roi_profiles[0]['behavior_labels'], 
        roi_clustering_results, best_roi_method, dataset_name, output_dir
    )
    
    return {
        'roi_cluster_df': roi_cluster_df,
        'roi_clustering_results': roi_clustering_results,
        'roi_cluster_analysis': roi_cluster_analysis,
        'behavior_matrix': behavior_matrix,
        'behavior_labels': roi_profiles[0]['behavior_labels'],
        'best_method': best_roi_method,
        'best_k': roi_clustering_results.get('best_k', len(np.unique(best_roi_labels))),
        'best_silhouette': roi_clustering_results.get('best_silhouette', -1),
        'best_labels': roi_clustering_results.get('best_labels', best_roi_labels)
    }

def run_roi_level_clustering_from_file_or_data(dataset_choice, use_existing_data=True):
    """
    Run the complete ROI-level clustering pipeline with option to use existing prepared data
    
    Parameters:
    -----------
    dataset_choice : str
        'pleural' or 'leukemia'
    use_existing_data : bool
        If True, try to load existing prepared data file; if False, prepare new data
    """
    
    print(f"\n🧬 ROI-LEVEL CLUSTERING FOR CELL TYPE IDENTIFICATION")
    print("="*60)
    print("This analysis will:")
    print("1. Run track-level clustering to identify distinct track behaviors")
    print("2. Analyze how much each behavior is present in each ROI")
    print("3. Cluster ROIs based on their behavior profiles")
    print("4. Identify cell types based on behavior combinations")
    print()
    
    output_dir = r"C:\Users\20203080\OneDrive - TU Eindhoven\Documents\Uni\Thesis\Scripts\comparative_analysis"
    
    # Step 1: Get or prepare data
    prepared_data = None
    
    if use_existing_data:
        print("🔍 Looking for existing prepared data files...")
        import glob
        
        # Look for matching prepared data files
        search_pattern = f"*{dataset_choice.lower()}*_prepared_data.pkl"
        prepared_files = glob.glob(os.path.join(output_dir, search_pattern))
        
        if prepared_files:
            # Use most recent file
            most_recent = max(prepared_files, key=os.path.getmtime)
            print(f"📁 Found existing data: {os.path.basename(most_recent)}")
            
            try:
                prepared_data = load_prepared_data(most_recent)
                if prepared_data:
                    print(f"✅ Successfully loaded prepared data!")
                    print(f"  - Dataset: {prepared_data['dataset_name']}")
                    print(f"  - Tracks: {prepared_data['X_umap_3d'].shape[0]}")
                    print(f"  - Features: {prepared_data['n_features']}")
                else:
                    print("❌ Failed to load prepared data, will prepare new data")
            except Exception as e:
                print(f"❌ Error loading prepared data: {e}")
                print("Will prepare new data instead")
        else:
            print(f"No existing {dataset_choice} prepared data found, will prepare new data")
    
    # If no existing data or failed to load, prepare new data
    if prepared_data is None:
        print(f"Step 1: Preparing {dataset_choice} track-level data...")
        if dataset_choice.lower() in ['pleural', 'p']:
            prepared_data = prepare_pleural_data()  # Sample for efficiency
        elif dataset_choice.lower() in ['leukemia', 'l']:
            prepared_data = prepare_leukemia_data(sample_size=100)
        else:
            print("❌ Invalid dataset choice. Please choose 'pleural' or 'leukemia'.")
            return None
    
    if not prepared_data:
        print("❌ Failed to prepare data")
        return None
    
    # Step 2: Run track-level UMAP and clustering (using same settings as options 8-11)
    print("Step 2: Running track-level UMAP and clustering (same settings as options 8-11)...")
    
    # Extract track data for UMAP processing
    combined_df_clean = prepared_data['combined_df_clean']
    
    # Use same feature processing as in the main track analysis
    # Exclude non-numeric columns (identifiers, categorical variables)
    exclude_columns = ['sample', 'roi_name', 'full_roi_name', 'track_id', 'particle', 
                      'TRACK_ID', 'ROI', 'roi_id']  # Common ID column names
    
    # Get only numeric feature columns
    feature_columns = []
    for col in combined_df_clean.columns:
        if col not in exclude_columns:
            # Check if column is numeric
            try:
                pd.to_numeric(combined_df_clean[col], errors='raise')
                feature_columns.append(col)
            except (ValueError, TypeError):
                print(f"  ⚠️  Skipping non-numeric column: {col}")
                continue
                
    print(f"  📊 Using {len(feature_columns)} numeric features: {feature_columns[:10]}...")
    X_features = combined_df_clean[feature_columns].values
    # scale the features
    X_features = StandardScaler().fit_transform(X_features)
    
    print(f"  📊 Track features matrix: {X_features.shape}")
    
    # Apply 3D UMAP (same as options 8-11)
    print("  🗺️  Applying 3D UMAP to tracks...")
    try:
        reducer = umap.UMAP(
            n_components=3,
            n_neighbors=15,
            min_dist=0.0,
            metric='euclidean',
            random_state=42,
            spread=1.0,
            n_jobs=-1
        )
        
        X_umap_3d = reducer.fit_transform(X_features)
        print(f"  ✅ UMAP embedding: {X_features.shape} → {X_umap_3d.shape}")
        
    except Exception as e:
        print(f"  ❌ UMAP failed: {e}")
        return None
    
    # Step 3: Cluster tracks in UMAP space using HDBSCAN
    print("Step 3: Clustering tracks in 3D UMAP space using HDBSCAN...")
    
    try:
        from sklearn.cluster import HDBSCAN
        
        # Use adaptive HDBSCAN parameters based on dataset size
        n_tracks = len(X_umap_3d)
        min_cluster_size = max(10, n_tracks // 50)  # At least 10, scale with dataset
        min_samples = max(5, min_cluster_size // 10)
        
        print(f"  🎯 HDBSCAN parameters: min_cluster_size={min_cluster_size}, min_samples={min_samples}")
        
        hdbscan = HDBSCAN(
            min_cluster_size=min_cluster_size,
            min_samples=min_samples,
            cluster_selection_epsilon=0.0
        )
        
        track_cluster_labels = hdbscan.fit_predict(X_umap_3d)
        
        n_clusters = len(set(track_cluster_labels)) - (1 if -1 in track_cluster_labels else 0)
        n_noise = list(track_cluster_labels).count(-1)
        noise_ratio = n_noise / len(track_cluster_labels)
        
        print(f"  ✅ Track clustering results:")
        print(f"    - Clusters found: {n_clusters}")
        print(f"    - Noise tracks: {n_noise} ({noise_ratio:.1%})")
        print(f"    - Clustered tracks: {len(track_cluster_labels) - n_noise}")
        
        if n_clusters < 2:
            print("  ⚠️  Too few clusters found, continuing anyway...")
            
    except Exception as e:
        print(f"  ❌ Track clustering failed: {e}")
        return None
    
    # INTERMEDIATE STEP: Visualize track-level clustering results
    print("🔍 INTERMEDIATE VIEW: Analyzing track-level clustering results...")
    
    # Add cluster labels to the dataframe for intermediate analysis
    results_df = combined_df_clean.copy()
    results_df['umap_x'] = X_umap_3d[:, 0]
    results_df['umap_y'] = X_umap_3d[:, 1]
    results_df['umap_z'] = X_umap_3d[:, 2]
    results_df['track_cluster'] = track_cluster_labels
    
    # Create comprehensive intermediate visualizations
    create_intermediate_track_clustering_analysis(
        X_umap_3d, track_cluster_labels, results_df, 
        prepared_data['dataset_name'], output_dir
    )
    
    # Step 4: Create ROI behavior profiles (% tracks in each cluster per ROI)
    print("Step 4: Creating ROI behavior profiles from track cluster assignments...")
    
    # results_df already created in intermediate step above
    
    # Get unique track behaviors (excluding noise)
    unique_behaviors = np.unique(track_cluster_labels)
    behaviors = [b for b in unique_behaviors if b != -1]
    has_noise = -1 in unique_behaviors
    
    print(f"  📊 Creating behavior profiles using {len(behaviors)} track behaviors" + 
          (f" + noise category" if has_noise else ""))
    
    # Create ROI behavior profiles
    roi_behavior_profiles = []
    roi_names = results_df['full_roi_name'].unique()
    
    for roi_name in roi_names:
        roi_tracks = results_df[results_df['full_roi_name'] == roi_name]
        total_tracks = len(roi_tracks)
        sample_name = roi_tracks['sample'].iloc[0]
        
        # Calculate percentage of tracks in each cluster
        behavior_percentages = []
        behavior_labels = []
        
        for behavior_id in behaviors:
            count = np.sum(roi_tracks['track_cluster'] == behavior_id)
            percentage = (count / total_tracks) * 100 if total_tracks > 0 else 0
            behavior_percentages.append(percentage)
            behavior_labels.append(f'TrackCluster_{behavior_id}')
        
        # Add noise percentage if present
        if has_noise:
            noise_count = np.sum(roi_tracks['track_cluster'] == -1)
            noise_percentage = (noise_count / total_tracks) * 100 if total_tracks > 0 else 0
            behavior_percentages.append(noise_percentage)
            behavior_labels.append('Noise_Tracks')
        
        roi_profile = {
            'roi_name': roi_name,
            'sample': sample_name,
            'total_tracks': total_tracks,
            **{label: pct for label, pct in zip(behavior_labels, behavior_percentages)}
        }
        
        roi_behavior_profiles.append(roi_profile)
    
    # Convert to DataFrame and matrix
    roi_behavior_df = pd.DataFrame(roi_behavior_profiles)
    behavior_matrix = np.array([behavior_percentages for behavior_percentages in 
                               [list(profile.values())[3:] for profile in roi_behavior_profiles]])
    
    print(f"  ✅ ROI behavior profiles created:")
    print(f"    - ROIs analyzed: {len(roi_behavior_df)}")
    print(f"    - Behavior features per ROI: {len(behavior_labels)}")
    print(f"    - Behavior matrix shape: {behavior_matrix.shape}")
    
    # Step 5: Cluster ROIs based on their behavior profiles (cell type identification)
    print("Step 5: Clustering ROIs by behavior profiles to identify cell types...")
    
    roi_clustering_results = cluster_rois_by_behavior_profiles(
        roi_behavior_df,
        behavior_matrix,
        behavior_labels,
        prepared_data['dataset_name']
    )
    
    if not roi_clustering_results:
        print("❌ Failed to cluster ROIs")
        return None
    
    # Step 6: Create visualizations
    print("Step 6: Creating comprehensive visualizations...")
    
    try:
        # First, create track-level UMAP visualization
        print("  📊 Creating track-level UMAP clustering visualization...")
        create_track_umap_clustering_visualization(
            X_umap_3d, track_cluster_labels, results_df, 
            prepared_data['dataset_name'], output_dir
        )
        
        # Then create ROI-level clustering visualizations
        roi_cluster_df_with_clusters = roi_clustering_results['roi_cluster_df']
        
        create_roi_behavior_clustering_visualizations(
            roi_cluster_df_with_clusters,  # This has the roi_cluster column
            behavior_matrix,
            behavior_labels,
            roi_clustering_results,
            roi_clustering_results['best_method'],
            prepared_data['dataset_name'],
            output_dir
        )
        
        print("\n🎉 ROI-level clustering analysis complete!")
        print("✅ Check the generated visualizations to see identified cell types!")
        
        # Print summary
        print(f"\n📊 FINAL RESULTS SUMMARY:")
        print(f"  - ROIs analyzed: {len(roi_cluster_df_with_clusters)}")
        print(f"  - Track behaviors identified: {len(behavior_labels)}")
        print(f"  - Best ROI clustering method: {roi_clustering_results['best_method']}")
        print(f"  - Cell types identified: {roi_clustering_results.get('best_k', 'N/A')}")
        print(f"  - ROI clustering silhouette: {roi_clustering_results.get('best_silhouette', 'N/A'):.3f}")
        
        return {
            'prepared_data': prepared_data,
            'track_umap_3d': X_umap_3d,
            'track_cluster_labels': track_cluster_labels,
            'track_clustering_info': {
                'n_clusters': n_clusters,
                'n_noise': n_noise,
                'noise_ratio': noise_ratio
            },
            'results_df': results_df,
            'roi_behavior_df': roi_behavior_df,
            'behavior_matrix': behavior_matrix,
            'behavior_labels': behavior_labels,
            'roi_clustering_results': roi_clustering_results
        }
        
    except Exception as e:
        print(f"❌ Error creating visualizations: {e}")
        print("Analysis completed but visualization failed")
        return None

def create_intermediate_track_clustering_analysis(X_umap_3d, track_cluster_labels, results_df, dataset_name, output_dir):
    """Create comprehensive intermediate analysis of track-level clustering results"""
    
    print(f"\n📊 INTERMEDIATE ANALYSIS: Track-Level Clustering Results")
    print(f"{'='*70}")
    
    try:
        import matplotlib.pyplot as plt
from utils import setup_plot_style
setup_plot_style('paper')
        from mpl_toolkits.mplot3d import Axes3D
        import numpy as np
        import pandas as pd
        
        # 1. CLUSTER STATISTICS
        print(f"\n1️⃣ CLUSTER STATISTICS:")
        unique_clusters = np.unique(track_cluster_labels)
        cluster_stats = {}
        
        for cluster in unique_clusters:
            count = np.sum(track_cluster_labels == cluster)
            percentage = count / len(track_cluster_labels) * 100
            cluster_stats[cluster] = {'count': count, 'percentage': percentage}
            
            if cluster == -1:
                print(f"   🔸 Noise: {count} tracks ({percentage:.1f}%)")
            else:
                print(f"   🔸 Cluster {cluster}: {count} tracks ({percentage:.1f}%)")
        
        # 2. SAMPLE DISTRIBUTION PER CLUSTER
        print(f"\n2️⃣ SAMPLE DISTRIBUTION PER CLUSTER:")
        cluster_sample_crosstab = pd.crosstab(results_df['track_cluster'], results_df['sample'])
        print(cluster_sample_crosstab)
        
        # 3. ROI DISTRIBUTION PER CLUSTER  
        print(f"\n3️⃣ ROI DISTRIBUTION (top ROIs per cluster):")
        for cluster in sorted(unique_clusters):
            if cluster == -1:
                continue
                
            cluster_tracks = results_df[results_df['track_cluster'] == cluster]
            roi_counts = cluster_tracks['full_roi_name'].value_counts().head(5)
            print(f"\n   Cluster {cluster} - Top ROIs:")
            for roi, count in roi_counts.items():
                total_in_roi = len(results_df[results_df['full_roi_name'] == roi])
                roi_percentage = count / total_in_roi * 100
                print(f"     {roi}: {count} tracks ({roi_percentage:.1f}% of ROI)")
        
        # 4. CREATE COMPREHENSIVE VISUALIZATIONS
        print(f"\n4️⃣ CREATING VISUALIZATIONS:")
        
        # 4a. 3D UMAP with clusters
        print(f"   📊 Creating 3D UMAP visualization...")
        fig = plt.figure(figsize=(20, 15))
        
        # Main 3D plot
        ax1 = fig.add_subplot(2, 3, (1, 4), projection='3d')
        colors = plt.cm.tab10(np.linspace(0, 1, len(unique_clusters)))
        
        for i, cluster in enumerate(unique_clusters):
            mask = track_cluster_labels == cluster
            cluster_points = X_umap_3d[mask]
            
            if cluster == -1:
                ax1.scatter(cluster_points[:, 0], cluster_points[:, 1], cluster_points[:, 2],
                           c='gray', s=15, alpha=0.4, label=f'Noise ({np.sum(mask)})')
            else:
                ax1.scatter(cluster_points[:, 0], cluster_points[:, 1], cluster_points[:, 2],
                           c=[colors[i]], s=25, alpha=0.7, label=f'Cluster {cluster} ({np.sum(mask)})')
        
        ax1.set_xlabel('UMAP 1')
        ax1.set_ylabel('UMAP 2') 
        ax1.set_zlabel('UMAP 3')
        ax1.set_title(f'Track-Level UMAP Clustering\n{dataset_name}')
        ax1.legend(bbox_to_anchor=(1.05, 1), loc='upper left', fontsize=FONT_SIZES['annotation'])
        
        # 4b. Cluster size pie chart
        ax2 = fig.add_subplot(2, 3, 2)
        sizes = [cluster_stats[c]['count'] for c in unique_clusters if c != -1]
        labels = [f'Cluster {c}' for c in unique_clusters if c != -1]
        
        if -1 in unique_clusters:
            sizes.append(cluster_stats[-1]['count'])
            labels.append('Noise')
            
        ax2.pie(sizes, labels=labels, autopct='%1.1f%%', startangle=90)
        ax2.set_title('Track Distribution by Cluster')
        
        # 4c. Sample distribution heatmap
        ax3 = fig.add_subplot(2, 3, 3)
        cluster_sample_pct = cluster_sample_crosstab.div(cluster_sample_crosstab.sum(axis=1), axis=0) * 100
        im = ax3.imshow(cluster_sample_pct.values, cmap='viridis', aspect='auto')
        ax3.set_xticks(range(len(cluster_sample_pct.columns)))
        ax3.set_xticklabels(cluster_sample_pct.columns, rotation=45, ha='right')
        ax3.set_yticks(range(len(cluster_sample_pct.index)))
        ax3.set_yticklabels([f'Cluster {i}' if i != -1 else 'Noise' for i in cluster_sample_pct.index])
        ax3.set_title('Sample Distribution per Cluster (%)')
        plt.colorbar(im, ax=ax3)
        
        # 4d. 2D projections
        ax4 = fig.add_subplot(2, 3, 5)
        for i, cluster in enumerate(unique_clusters):
            mask = track_cluster_labels == cluster
            cluster_points = X_umap_3d[mask]
            
            if cluster == -1:
                ax4.scatter(cluster_points[:, 0], cluster_points[:, 1], 
                           c='gray', s=10, alpha=0.4, label=f'Noise')
            else:
                ax4.scatter(cluster_points[:, 0], cluster_points[:, 1],
                           c=[colors[i]], s=15, alpha=0.7, label=f'Cluster {cluster}')
        
        ax4.set_xlabel('UMAP 1')
        ax4.set_ylabel('UMAP 2')
        ax4.set_title('2D Projection (UMAP 1 vs 2)')
        ax4.legend(fontsize=FONT_SIZES['annotation'])
        
        ax5 = fig.add_subplot(2, 3, 6)
        for i, cluster in enumerate(unique_clusters):
            mask = track_cluster_labels == cluster
            cluster_points = X_umap_3d[mask]
            
            if cluster == -1:
                ax5.scatter(cluster_points[:, 1], cluster_points[:, 2], 
                           c='gray', s=10, alpha=0.4, label=f'Noise')
            else:
                ax5.scatter(cluster_points[:, 1], cluster_points[:, 2],
                           c=[colors[i]], s=15, alpha=0.7, label=f'Cluster {cluster}')
        
        ax5.set_xlabel('UMAP 2')
        ax5.set_ylabel('UMAP 3')
        ax5.set_title('2D Projection (UMAP 2 vs 3)')
        ax5.legend(fontsize=FONT_SIZES['annotation'])
        
        plt.suptitle(f'INTERMEDIATE ANALYSIS: Track-Level Clustering\n{dataset_name}\n' +
                    f'{len(unique_clusters)} clusters, {len(X_umap_3d)} tracks', fontsize=FONT_SIZES['annotation'], fontweight='bold')
        plt.tight_layout()
        
        # Save the comprehensive analysis
        intermediate_file = os.path.join(output_dir, f'{dataset_name}_intermediate_track_clustering_analysis.png')
        plt.savefig(intermediate_file, dpi=300, bbox_inches='tight')
        plt.show()
        print(f"   ✅ Intermediate analysis saved: {intermediate_file}")
        
        # 5. CREATE INTERACTIVE 3D PLOT
        print(f"   🌐 Creating interactive 3D track clustering plot...")
        create_interactive_3d_track_plot(X_umap_3d, track_cluster_labels, results_df, dataset_name, output_dir)
        
        print(f"\n✅ Intermediate track clustering analysis complete!")
        print(f"{'='*70}")
        
        return intermediate_file
        
    except Exception as e:
        print(f"❌ Error creating intermediate analysis: {e}")
        return None

def create_interactive_3d_track_plot(X_umap_3d, track_cluster_labels, results_df, dataset_name, output_dir):
    """Create interactive 3D plot for track-level clustering"""
    
    try:
        import plotly.graph_objects as go
        import plotly.express as px
        
        unique_clusters = np.unique(track_cluster_labels)
        cluster_colors = px.colors.qualitative.Set1[:len(unique_clusters)]
        if len(unique_clusters) > len(cluster_colors):
            cluster_colors = px.colors.qualitative.Set3[:len(unique_clusters)]
        
        fig = go.Figure()
        
        for i, cluster in enumerate(unique_clusters):
            mask = track_cluster_labels == cluster
            cluster_data = results_df[mask]
            cluster_coords = X_umap_3d[mask]
            
            # Create hover text
            hover_text = []
            for _, row in cluster_data.iterrows():
                hover_info = f"<b>ROI:</b> {row['full_roi_name']}<br>"
                hover_info += f"<b>Sample:</b> {row['sample']}<br>"
                if cluster == -1:
                    hover_info += f"<b>Cluster:</b> Noise<br>"
                else:
                    hover_info += f"<b>Cluster:</b> {cluster}<br>"
                hover_text.append(hover_info)
            
            # Add trace
            if cluster == -1:
                fig.add_trace(go.Scatter3d(
                    x=cluster_coords[:, 0], y=cluster_coords[:, 1], z=cluster_coords[:, 2],
                    mode='markers',
                    marker=dict(size=4, color='gray', opacity=0.6),
                    name=f'Noise ({len(cluster_data)} tracks)',
                    text=hover_text,
                    hovertemplate='%{text}<extra></extra>'
                ))
            else:
                fig.add_trace(go.Scatter3d(
                    x=cluster_coords[:, 0], y=cluster_coords[:, 1], z=cluster_coords[:, 2],
                    mode='markers', 
                    marker=dict(size=5, color=cluster_colors[i % len(cluster_colors)], opacity=0.8),
                    name=f'Cluster {cluster} ({len(cluster_data)} tracks)',
                    text=hover_text,
                    hovertemplate='%{text}<extra></extra>'
                ))
        
        fig.update_layout(
            title=f'Interactive Track-Level UMAP Clustering - {dataset_name}',
            scene=dict(
                xaxis_title='UMAP 1',
                yaxis_title='UMAP 2', 
                zaxis_title='UMAP 3'
            ),
            width=1000, height=700
        )
        
        # Save interactive plot
        interactive_track_file = os.path.join(output_dir, f'{dataset_name}_interactive_track_clustering.html')
        fig.write_html(interactive_track_file)
        fig.show()
        print(f"   ✅ Interactive track plot saved: {interactive_track_file}")
        
        return interactive_track_file
        
    except ImportError:
        print("   ⚠️  Plotly not available, skipping interactive track plot")
        return None
    except Exception as e:
        print(f"   ❌ Error creating interactive track plot: {e}")
        return None

def create_track_umap_clustering_visualization(X_umap_3d, track_cluster_labels, results_df, dataset_name, output_dir):
    """Create 3D UMAP visualization showing track-level clustering results"""
    
    print(f"\n📊 Creating track-level UMAP clustering visualization...")
    
    try:
        import matplotlib.pyplot as plt
from utils import setup_plot_style
setup_plot_style('paper')
        from mpl_toolkits.mplot3d import Axes3D
        import numpy as np
        
        # Create 3D scatter plot
        fig = plt.figure(figsize=(16, 12))
        ax = fig.add_subplot(111, projection='3d')
        
        # Get unique clusters and assign colors
        unique_clusters = np.unique(track_cluster_labels)
        colors = plt.cm.tab10(np.linspace(0, 1, len(unique_clusters)))
        
        # Plot each cluster
        for i, cluster in enumerate(unique_clusters):
            mask = track_cluster_labels == cluster
            cluster_points = X_umap_3d[mask]
            
            if cluster == -1:  # Noise points
                ax.scatter(cluster_points[:, 0], cluster_points[:, 1], cluster_points[:, 2],
                          c='gray', s=20, alpha=0.6, label=f'Noise ({np.sum(mask)} tracks)')
            else:
                ax.scatter(cluster_points[:, 0], cluster_points[:, 1], cluster_points[:, 2],
                          c=[colors[i]], s=30, alpha=0.7, label=f'Cluster {cluster} ({np.sum(mask)} tracks)')
        
        ax.set_xlabel('UMAP 1')
        ax.set_ylabel('UMAP 2')
        ax.set_zlabel('UMAP 3')
        ax.set_title(f'Track-Level UMAP Clustering\n{dataset_name}\n{len(unique_clusters)} clusters, {len(X_umap_3d)} tracks')
        
        # Add legend with proper positioning
        ax.legend(bbox_to_anchor=(1.05, 1), loc='upper left', fontsize=FONT_SIZES['annotation'])
        
        plt.tight_layout()
        
        # Save the plot
        track_viz_path = os.path.join(output_dir, f'{dataset_name}_track_umap_clustering.png')
        plt.savefig(track_viz_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"  ✅ Saved track-level UMAP visualization to: {track_viz_path}")
        
        # Print cluster summary
        cluster_summary = {}
        for cluster in unique_clusters:
            count = np.sum(track_cluster_labels == cluster)
            cluster_summary[cluster] = count
            
        print(f"  📈 Cluster summary:")
        for cluster, count in sorted(cluster_summary.items()):
            if cluster == -1:
                print(f"    Noise: {count} tracks ({count/len(track_cluster_labels)*100:.1f}%)")
            else:
                print(f"    Cluster {cluster}: {count} tracks ({count/len(track_cluster_labels)*100:.1f}%)")
        
        return track_viz_path
        
    except Exception as e:
        print(f"❌ Error creating track-level visualization: {e}")
        return None

def create_roi_behavior_clustering_visualizations(roi_cluster_df, behavior_matrix, behavior_labels, 
                                                 roi_clustering_results, best_method, dataset_name, output_dir):
    """Create comprehensive visualizations for ROI-level clustering based on behavior profiles"""
    
    print(f"\n📊 Creating ROI behavior clustering visualizations...")
    
    # 1. ROI BEHAVIOR PROFILE HEATMAP WITH CLUSTERS
    create_roi_behavior_heatmap_with_clusters(roi_cluster_df, behavior_matrix, behavior_labels, dataset_name, output_dir)
    
    # 2. CLUSTER CENTROIDS VISUALIZATION
    create_cluster_centroids_visualization(roi_clustering_results, behavior_labels, best_method, dataset_name, output_dir)
    
    # 3. 2D PROJECTION OF ROI BEHAVIOR SPACE
    behavior_umap = roi_clustering_results.get('behavior_umap', None)
    create_roi_behavior_space_projection(roi_cluster_df, behavior_matrix, dataset_name, output_dir, behavior_umap)
    
    # 4. CROSS-PATIENT CELL TYPE VALIDATION
    create_cross_patient_validation_plot(roi_cluster_df, dataset_name, output_dir)
    
    # 5. 3D INTERACTIVE ROI CLUSTERING VISUALIZATION
    create_interactive_3d_roi_clustering_plot(roi_cluster_df, behavior_matrix, behavior_labels, 
                                             roi_clustering_results, dataset_name, output_dir)
    
    # 6. UMAP CLUSTERING SPACE VISUALIZATION (if UMAP was used)
    if behavior_umap is not None:
        create_umap_clustering_visualization(roi_cluster_df, behavior_umap, roi_clustering_results, dataset_name, output_dir)

def create_roi_behavior_heatmap_with_clusters(roi_cluster_df, behavior_matrix, behavior_labels, dataset_name, output_dir):
    """Create heatmap showing ROI behavior profiles grouped by clusters"""
    
    print(f"  📊 Creating ROI behavior profile heatmap with clusters...")
    
    # Sort ROIs by cluster for better visualization
    roi_cluster_df_sorted = roi_cluster_df.sort_values(['roi_cluster', 'sample'])
    sort_indices = roi_cluster_df_sorted.index
    
    behavior_matrix_sorted = behavior_matrix[sort_indices]
    
    # Handle large datasets
    max_rois = 200
    if len(roi_cluster_df_sorted) > max_rois:
        print(f"    Large dataset: showing top {max_rois} most representative ROIs")
        
        # Sample representatives from each cluster
        sampled_indices = []
        for cluster_id in roi_cluster_df_sorted['roi_cluster'].unique():
            cluster_rois = roi_cluster_df_sorted[roi_cluster_df_sorted['roi_cluster'] == cluster_id]
            n_sample = min(max_rois // len(roi_cluster_df_sorted['roi_cluster'].unique()), len(cluster_rois))
            sampled = cluster_rois.sample(n=n_sample, random_state=42)
            sampled_indices.extend(sampled.index.tolist())
        
        roi_cluster_df_plot = roi_cluster_df_sorted.loc[sampled_indices]
        behavior_matrix_plot = behavior_matrix_sorted[[roi_cluster_df_sorted.index.get_loc(i) for i in sampled_indices]]
    else:
        roi_cluster_df_plot = roi_cluster_df_sorted
        behavior_matrix_plot = behavior_matrix_sorted
    
    # Create heatmap
    fig, ax = plt.subplots(figsize=(max(12, len(behavior_labels) * 1.2), max(8, len(roi_cluster_df_plot) * 0.15)))
    
    # Use a colormap that emphasizes differences
    cmap = plt.cm.viridis
    im = ax.imshow(behavior_matrix_plot, cmap=cmap, aspect='auto', vmin=0, vmax=100)
    
    # Labels and title
    ax.set_xlabel('Track Behaviors', fontsize=FONT_SIZES['label'], fontweight='bold')
    ax.set_ylabel('ROIs (grouped by cluster)', fontsize=FONT_SIZES['label'], fontweight='bold')
    ax.set_title(f'ROI Behavior Profiles Clustered by Similarity - {dataset_name}\\n(ROIs with similar behavior patterns are grouped together)', 
                 fontsize=FONT_SIZES['subtitle'], fontweight='bold')
    
    # Set ticks
    ax.set_xticks(range(len(behavior_labels)))
    ax.set_xticklabels(behavior_labels, rotation=45, ha='right')
    
    # ROI labels with cluster info
    roi_labels = []
    for _, row in roi_cluster_df_plot.iterrows():
        sample_short = row['sample'][:3]
        roi_short = row['roi_name'].split('_')[-1]
        cluster_id = row['roi_cluster']
        roi_labels.append(f"C{cluster_id}_{sample_short}_{roi_short}")
    
    ax.set_yticks(range(len(roi_cluster_df_plot)))
    ax.set_yticklabels(roi_labels, fontsize=FONT_SIZES['annotation'])
    
    # Add cluster separation lines
    current_cluster = None
    for i, (_, row) in enumerate(roi_cluster_df_plot.iterrows()):
        if row['roi_cluster'] != current_cluster:
            if i > 0:
                ax.axhline(y=i-0.5, color='red', linewidth=2, alpha=0.8)
            current_cluster = row['roi_cluster']
    
    # Colorbar
    cbar = plt.colorbar(im, ax=ax)
    cbar.set_label('Percentage of tracks (%)', fontsize=FONT_SIZES['label'])
    
    # Add cluster legend
    unique_clusters = roi_cluster_df_plot['roi_cluster'].unique()
    cluster_colors = plt.cm.Set1(np.linspace(0, 1, len(unique_clusters)))
    
    # Create cluster patches for legend
    from matplotlib.patches import Patch
    legend_elements = [Patch(facecolor=cluster_colors[i], label=f'ROI Cluster {cluster_id}') 
                      for i, cluster_id in enumerate(unique_clusters)]
    ax.legend(handles=legend_elements, bbox_to_anchor=(1.15, 1), loc='upper left')
    
    plt.tight_layout()
    
    # Save
    heatmap_file = os.path.join(output_dir, f"{dataset_name.lower().replace(' ', '_')}_roi_behavior_clustering.png")
    plt.savefig(heatmap_file, dpi=300, bbox_inches='tight')
    print(f"    ✅ ROI behavior clustering heatmap saved: {heatmap_file}")
    
    plt.show()

def create_cluster_centroids_visualization(roi_clustering_results, behavior_labels, best_method, dataset_name, output_dir):
    """Create visualization of cluster centroids showing characteristic behavior profiles"""
    
    print(f"  🎯 Creating cluster centroids visualization...")
    
    if best_method == 'kmeans' and 'kmeans' in roi_clustering_results:
        best_k = roi_clustering_results['kmeans']['best_k']
        centroids = roi_clustering_results['kmeans']['scores'][best_k]['centroids']
        
        # Create bar plot of centroids
        fig, axes = plt.subplots(1, len(centroids), figsize=(len(centroids) * 5, 6))
        if len(centroids) == 1:
            axes = [axes]
        
        for i, centroid in enumerate(centroids):
            axes[i].bar(range(len(behavior_labels)), centroid, color=plt.cm.Set1(i))
            axes[i].set_title(f'ROI Cluster {i}\\n(Cell Type #{i})', fontweight='bold')
            axes[i].set_xlabel('Track Behaviors')
            axes[i].set_ylabel('Standardized Behavior Score')
            axes[i].set_xticks(range(len(behavior_labels)))
            axes[i].set_xticklabels(behavior_labels, rotation=45, ha='right')
            axes[i].grid(True, alpha=0.3)
            
            # Highlight dominant behaviors
            max_val = np.max(centroid)
            for j, val in enumerate(centroid):
                if val > max_val * 0.7:  # Highlight behaviors that are >70% of max
                    axes[i].bar(j, val, color='red', alpha=0.8)
        
        plt.suptitle(f'ROI Cluster Centroids (Cell Type Signatures) - {dataset_name}', fontsize=FONT_SIZES['annotation'], fontweight='bold')
        plt.tight_layout()
        
        # Save
        centroids_file = os.path.join(output_dir, f"{dataset_name.lower().replace(' ', '_')}_roi_cluster_centroids.png")
        plt.savefig(centroids_file, dpi=300, bbox_inches='tight')
        print(f"    ✅ Cluster centroids saved: {centroids_file}")
        
        plt.show()

def create_roi_behavior_space_projection(roi_cluster_df, behavior_matrix, dataset_name, output_dir, behavior_umap=None):
    """Create 2D projection of ROI behavior space using PCA/UMAP"""
    
    print(f"  🗺️  Creating 2D projection of ROI behavior space...")
    
    # Use UMAP embedding if available, otherwise PCA
    if behavior_umap is not None and behavior_umap.shape[1] >= 2:
        print(f"    Using existing UMAP embedding ({behavior_umap.shape[1]}D)")
        if behavior_umap.shape[1] == 2:
            roi_coords_2d = behavior_umap
            method_name = "UMAP"
            explained_variance = [0, 0]  # UMAP doesn't have explained variance
        else:
            # Take first 2 components of higher-dimensional UMAP
            roi_coords_2d = behavior_umap[:, :2]
            method_name = f"UMAP (first 2 of {behavior_umap.shape[1]} components)"
            explained_variance = [0, 0]
    else:
        print(f"    Creating new 2D projection using PCA")
        from sklearn.decomposition import PCA
        
        # PCA for 2D projection
        pca = PCA(n_components=2, random_state=42)
        roi_coords_2d = pca.fit_transform(behavior_matrix)
        method_name = "PCA"
        explained_variance = pca.explained_variance_ratio_
    
    # Create figure with subplots
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))
    
    # Plot 1: Colored by cluster
    unique_clusters = roi_cluster_df['roi_cluster'].unique()
    cluster_colors = plt.cm.Set1(np.linspace(0, 1, len(unique_clusters)))
    
    for i, cluster_id in enumerate(unique_clusters):
        cluster_mask = roi_cluster_df['roi_cluster'] == cluster_id
        cluster_coords = roi_coords_2d[cluster_mask]
        
        ax1.scatter(cluster_coords[:, 0], cluster_coords[:, 1], 
                   c=[cluster_colors[i]], s=60, alpha=0.7, 
                   label=f'ROI Cluster {cluster_id} ({np.sum(cluster_mask)} ROIs)',
                   edgecolors='black', linewidth=0.5)
    
    if method_name == "PCA":
        ax1.set_xlabel(f'PC1 ({explained_variance[0]:.1%} variance)', fontsize=FONT_SIZES['label'])
        ax1.set_ylabel(f'PC2 ({explained_variance[1]:.1%} variance)', fontsize=FONT_SIZES['label'])
    else:
        ax1.set_xlabel(f'{method_name} Dimension 1', fontsize=FONT_SIZES['label'])
        ax1.set_ylabel(f'{method_name} Dimension 2', fontsize=FONT_SIZES['label'])
    
    ax1.set_title(f'ROI Behavior Space ({method_name})\\n(Colored by ROI Cluster)', fontweight='bold')
    ax1.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    ax1.grid(True, alpha=0.3)
    
    # Plot 2: Colored by sample - use custom patient colors
    unique_samples = roi_cluster_df['sample'].unique()
    sample_color_map = get_patient_colormap(unique_samples)
    sample_colors = [sample_color_map[s] for s in unique_samples]
    
    for i, sample in enumerate(unique_samples):
        sample_mask = roi_cluster_df['sample'] == sample
        sample_coords = roi_coords_2d[sample_mask]
        
        ax2.scatter(sample_coords[:, 0], sample_coords[:, 1], 
                   c=[sample_colors[i]], s=60, alpha=0.7, 
                   label=f'{sample} ({np.sum(sample_mask)} ROIs)',
                   edgecolors='black', linewidth=0.5)
    
    if method_name == "PCA":
        ax2.set_xlabel(f'PC1 ({explained_variance[0]:.1%} variance)', fontsize=FONT_SIZES['label'])
        ax2.set_ylabel(f'PC2 ({explained_variance[1]:.1%} variance)', fontsize=FONT_SIZES['label'])
    else:
        ax2.set_xlabel(f'{method_name} Dimension 1', fontsize=FONT_SIZES['label'])
        ax2.set_ylabel(f'{method_name} Dimension 2', fontsize=FONT_SIZES['label'])
    ax2.set_title('ROI Behavior Space\\n(Colored by Sample/Patient)', fontweight='bold')
    ax2.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    ax2.grid(True, alpha=0.3)
    
    plt.suptitle(f'2D Projection of ROI Behavior Space - {dataset_name}', fontsize=FONT_SIZES['annotation'], fontweight='bold')
    plt.tight_layout()
    
    # Save
    projection_file = os.path.join(output_dir, f"{dataset_name.lower().replace(' ', '_')}_roi_behavior_space.png")
    plt.savefig(projection_file, dpi=300, bbox_inches='tight')
    print(f"    ✅ ROI behavior space projection saved: {projection_file}")
    
    plt.show()

def create_cross_patient_validation_plot(roi_cluster_df, dataset_name, output_dir):
    """Create visualization showing cross-patient validation of cell types"""
    
    print(f"  🔬 Creating cross-patient cell type validation plot...")
    
    # Create cross-tabulation
    cross_tab = pd.crosstab(roi_cluster_df['sample'], roi_cluster_df['roi_cluster'], margins=True)
    
    # Remove the 'All' row and column for visualization
    cross_tab_plot = cross_tab.iloc[:-1, :-1]
    
    # Create heatmap
    fig, ax = plt.subplots(figsize=(max(8, len(cross_tab_plot.columns) * 1.5), max(6, len(cross_tab_plot.index) * 0.8)))
    
    # Convert to percentages within each sample
    cross_tab_pct = cross_tab_plot.div(cross_tab_plot.sum(axis=1), axis=0) * 100
    
    im = ax.imshow(cross_tab_pct.values, cmap='YlOrRd', aspect='auto', vmin=0, vmax=100)
    
    # Labels and title
    ax.set_xlabel('ROI Clusters (Cell Types)', fontsize=FONT_SIZES['label'], fontweight='bold')
    ax.set_ylabel('Samples/Patients', fontsize=FONT_SIZES['label'], fontweight='bold')
    ax.set_title(f'Cross-Patient Cell Type Validation - {dataset_name}\\n(Percentage of ROIs from each patient in each cell type)', 
                 fontsize=FONT_SIZES['subtitle'], fontweight='bold')
    
    # Set ticks
    ax.set_xticks(range(len(cross_tab_plot.columns)))
    ax.set_xticklabels([f'Cell Type {col}' for col in cross_tab_plot.columns])
    ax.set_yticks(range(len(cross_tab_plot.index)))
    ax.set_yticklabels(cross_tab_plot.index)
    
    # Add text annotations
    for i in range(len(cross_tab_plot.index)):
        for j in range(len(cross_tab_plot.columns)):
            count = cross_tab_plot.iloc[i, j]
            pct = cross_tab_pct.iloc[i, j]
            if count > 0:
                text_color = 'white' if pct > 50 else 'black'
                ax.text(j, i, f'{count}\\n({pct:.0f}%)', ha='center', va='center', 
                       color=text_color, fontweight='bold', fontsize=FONT_SIZES['annotation'])
    
    # Colorbar
    cbar = plt.colorbar(im, ax=ax)
    cbar.set_label('Percentage of patient ROIs (%)', fontsize=FONT_SIZES['label'])
    
    plt.tight_layout()
    
    # Save
    validation_file = os.path.join(output_dir, f"{dataset_name.lower().replace(' ', '_')}_cross_patient_validation.png")
    plt.savefig(validation_file, dpi=300, bbox_inches='tight')
    print(f"    ✅ Cross-patient validation plot saved: {validation_file}")
    
    plt.show()

def create_interactive_3d_roi_clustering_plot(roi_cluster_df, behavior_matrix, behavior_labels, 
                                             roi_clustering_results, dataset_name, output_dir):
    """Create interactive 3D plot of ROI clustering using PCA projection of behavior profiles"""
    
    print(f"  🌐 Creating interactive 3D ROI clustering plot...")
    
    try:
        import plotly.graph_objects as go
        import plotly.express as px
        from sklearn.decomposition import PCA
        import numpy as np
        
        # Apply PCA to get 3D coordinates from behavior profiles
        print(f"    📊 Applying PCA to behavior matrix for 3D visualization...")
        
        # Standardize the behavior matrix
        from sklearn.preprocessing import StandardScaler
        scaler = StandardScaler()
        behavior_standardized = scaler.fit_transform(behavior_matrix)
        
        # Apply PCA to get 3D coordinates
        pca = PCA(n_components=3, random_state=42)
        roi_coords_3d = pca.fit_transform(behavior_standardized)
        
        explained_variance = pca.explained_variance_ratio_
        print(f"    ✅ PCA explained variance: {explained_variance[0]:.2%}, {explained_variance[1]:.2%}, {explained_variance[2]:.2%}")
        print(f"       Total explained: {sum(explained_variance):.2%}")
        
        # Prepare data for plotting
        unique_clusters = roi_cluster_df['roi_cluster'].unique()
        unique_samples = roi_cluster_df['sample'].unique()
        
        # Create color palette for clusters
        cluster_colors = px.colors.qualitative.Set1[:len(unique_clusters)]
        if len(unique_clusters) > len(cluster_colors):
            cluster_colors = px.colors.qualitative.Set3[:len(unique_clusters)]
        
        # Create the interactive plot
        fig = go.Figure()
        
        # Add traces for each cluster
        for i, cluster_id in enumerate(unique_clusters):
            cluster_mask = roi_cluster_df['roi_cluster'] == cluster_id
            cluster_data = roi_cluster_df[cluster_mask]
            cluster_coords = roi_coords_3d[cluster_mask]
            
            # Create hover text with detailed info
            hover_text = []
            for _, row in cluster_data.iterrows():
                behavior_profile = behavior_matrix[roi_cluster_df.index.get_loc(row.name)]
                top_behaviors = np.argsort(behavior_profile)[-3:][::-1]  # Top 3 behaviors
                
                hover_info = f"<b>ROI:</b> {row['roi_name']}<br>"
                hover_info += f"<b>Sample:</b> {row['sample']}<br>"
                hover_info += f"<b>Cell Type:</b> {cluster_id}<br>"
                hover_info += f"<b>Top Behaviors:</b><br>"
                for j, behavior_idx in enumerate(top_behaviors):
                    behavior_name = behavior_labels[behavior_idx]
                    behavior_pct = behavior_profile[behavior_idx]
                    hover_info += f"  {j+1}. {behavior_name}: {behavior_pct:.1f}%<br>"
                
                hover_text.append(hover_info)
            
            # Add scatter trace
            fig.add_trace(go.Scatter3d(
                x=cluster_coords[:, 0],
                y=cluster_coords[:, 1], 
                z=cluster_coords[:, 2],
                mode='markers',
                marker=dict(
                    size=8,
                    color=cluster_colors[i % len(cluster_colors)],
                    opacity=0.8,
                    line=dict(width=1, color='black')
                ),
                name=f'Cell Type {cluster_id} ({len(cluster_data)} ROIs)',
                text=hover_text,
                hovertemplate='%{text}<extra></extra>',
                showlegend=True
            ))
        
        # Update layout
        fig.update_layout(
            title={
                'text': f'Interactive 3D ROI Clustering - {dataset_name}<br>' +
                        f'<sub>Clustered by Track Behavior Profiles (PCA Projection)</sub>',
                'x': 0.5,
                'font': {'size': 16}
            },
            scene=dict(
                xaxis_title=f'PC1 ({explained_variance[0]:.1%} variance)',
                yaxis_title=f'PC2 ({explained_variance[1]:.1%} variance)',
                zaxis_title=f'PC3 ({explained_variance[2]:.1%} variance)',
                camera=dict(
                    eye=dict(x=1.5, y=1.5, z=1.5)
                )
            ),
            width=1000,
            height=700,
            legend=dict(
                yanchor="top",
                y=0.99,
                xanchor="left",
                x=0.01
            )
        )
        
        # Save as HTML
        interactive_file = os.path.join(output_dir, f"{dataset_name.lower().replace(' ', '_')}_roi_clustering_3d_interactive.html")
        fig.write_html(interactive_file)
        print(f"    ✅ Interactive 3D plot saved: {interactive_file}")
        
        # Show the plot
        fig.show()
        
        # Note: Skipping static PNG creation to avoid kaleido dependency
        print(f"    ✅ Interactive plot created (HTML format preferred to avoid kaleido dependency)")
        
        return interactive_file
        
    except ImportError:
        print("    ⚠️  Plotly not available, creating matplotlib 3D plot instead...")
        return create_matplotlib_3d_roi_plot(roi_cluster_df, behavior_matrix, behavior_labels, 
                                           roi_clustering_results, dataset_name, output_dir)
    
    except Exception as e:
        print(f"    ❌ Error creating interactive 3D plot: {e}")
        return None

def create_matplotlib_3d_roi_plot(roi_cluster_df, behavior_matrix, behavior_labels, 
                                 roi_clustering_results, dataset_name, output_dir):
    """Fallback 3D plot using matplotlib"""
    
    try:
        import matplotlib.pyplot as plt
from utils import setup_plot_style
setup_plot_style('paper')
        from mpl_toolkits.mplot3d import Axes3D
        from sklearn.decomposition import PCA
        from sklearn.preprocessing import StandardScaler
        
        # Apply PCA for 3D coordinates
        scaler = StandardScaler()
        behavior_standardized = scaler.fit_transform(behavior_matrix)
        
        pca = PCA(n_components=3, random_state=42)
        roi_coords_3d = pca.fit_transform(behavior_standardized)
        
        # Create 3D plot
        fig = plt.figure(figsize=(14, 10))
        ax = fig.add_subplot(111, projection='3d')
        
        # Plot each cluster
        unique_clusters = roi_cluster_df['roi_cluster'].unique()
        colors = plt.cm.Set1(np.linspace(0, 1, len(unique_clusters)))
        
        for i, cluster_id in enumerate(unique_clusters):
            cluster_mask = roi_cluster_df['roi_cluster'] == cluster_id
            cluster_coords = roi_coords_3d[cluster_mask]
            
            ax.scatter(cluster_coords[:, 0], cluster_coords[:, 1], cluster_coords[:, 2],
                      c=[colors[i]], s=60, alpha=0.7, edgecolors='black', linewidth=0.5,
                      label=f'Cell Type {cluster_id} ({np.sum(cluster_mask)} ROIs)')
        
        # Labels and title
        explained_variance = pca.explained_variance_ratio_
        ax.set_xlabel(f'PC1 ({explained_variance[0]:.1%} variance)')
        ax.set_ylabel(f'PC2 ({explained_variance[1]:.1%} variance)')
        ax.set_zlabel(f'PC3 ({explained_variance[2]:.1%} variance)')
        ax.set_title(f'3D ROI Clustering - {dataset_name}\\nClustered by Track Behavior Profiles (PCA)')
        
        ax.legend()
        
        # Save
        static_file = os.path.join(output_dir, f"{dataset_name.lower().replace(' ', '_')}_roi_clustering_3d_matplotlib.png")
        plt.savefig(static_file, dpi=300, bbox_inches='tight')
        print(f"    ✅ Matplotlib 3D plot saved: {static_file}")
        
        plt.show()
        return static_file
        
    except Exception as e:
        print(f"    ❌ Error creating matplotlib 3D plot: {e}")
        return None

def create_umap_clustering_visualization(roi_cluster_df, behavior_umap, roi_clustering_results, dataset_name, output_dir):
    """Create visualization of ROI clustering in UMAP space"""
    
    print(f"  🗺️  Creating UMAP clustering space visualization...")
    
    n_dims = behavior_umap.shape[1]
    
    if n_dims == 2:
        # 2D UMAP visualization
        fig, axes = plt.subplots(1, 2, figsize=(16, 6))
        
        # Plot 1: Colored by cluster
        unique_clusters = roi_cluster_df['roi_cluster'].unique()
        cluster_colors = plt.cm.Set1(np.linspace(0, 1, len(unique_clusters)))
        
        for i, cluster_id in enumerate(unique_clusters):
            cluster_mask = roi_cluster_df['roi_cluster'] == cluster_id
            cluster_coords = behavior_umap[cluster_mask]
            
            axes[0].scatter(cluster_coords[:, 0], cluster_coords[:, 1], 
                           c=[cluster_colors[i]], s=80, alpha=0.7, 
                           label=f'Cell Type {cluster_id} ({np.sum(cluster_mask)} ROIs)',
                           edgecolors='black', linewidth=1)
        
        axes[0].set_xlabel('UMAP Dimension 1', fontsize=FONT_SIZES['label'], fontweight='bold')
        axes[0].set_ylabel('UMAP Dimension 2', fontsize=FONT_SIZES['label'], fontweight='bold')
        axes[0].set_title('ROI Clustering in UMAP Space\\n(Cell Types by Behavior Similarity)', fontweight='bold')
        axes[0].legend(bbox_to_anchor=(1.05, 1), loc='upper left')
        axes[0].grid(True, alpha=0.3)
        
        # Plot 2: Colored by sample
        unique_samples = roi_cluster_df['sample'].unique()
        sample_colors = plt.cm.tab10(np.linspace(0, 1, len(unique_samples)))
        
        for i, sample in enumerate(unique_samples):
            sample_mask = roi_cluster_df['sample'] == sample
            sample_coords = behavior_umap[sample_mask]
            
            axes[1].scatter(sample_coords[:, 0], sample_coords[:, 1], 
                           c=[sample_colors[i]], s=80, alpha=0.7, 
                           label=f'{sample} ({np.sum(sample_mask)} ROIs)',
                           edgecolors='black', linewidth=1)
        
        axes[1].set_xlabel('UMAP Dimension 1', fontsize=FONT_SIZES['label'], fontweight='bold')
        axes[1].set_ylabel('UMAP Dimension 2', fontsize=FONT_SIZES['label'], fontweight='bold')
        axes[1].set_title('ROI Distribution in UMAP Space\\n(Colored by Patient/Sample)', fontweight='bold')
        axes[1].legend(bbox_to_anchor=(1.05, 1), loc='upper left')
        axes[1].grid(True, alpha=0.3)
        
    elif n_dims >= 3:
        # 3D UMAP visualization
        fig = plt.figure(figsize=(20, 8))
        
        # Plot 1: 3D scatter colored by cluster
        ax1 = fig.add_subplot(121, projection='3d')
        
        unique_clusters = roi_cluster_df['roi_cluster'].unique()
        cluster_colors = plt.cm.Set1(np.linspace(0, 1, len(unique_clusters)))
        
        for i, cluster_id in enumerate(unique_clusters):
            cluster_mask = roi_cluster_df['roi_cluster'] == cluster_id
            cluster_coords = behavior_umap[cluster_mask]
            
            ax1.scatter(cluster_coords[:, 0], cluster_coords[:, 1], cluster_coords[:, 2],
                       c=[cluster_colors[i]], s=80, alpha=0.7, 
                       label=f'Cell Type {cluster_id} ({np.sum(cluster_mask)} ROIs)',
                       edgecolors='black', linewidth=0.5)
        
        ax1.set_xlabel('UMAP Dimension 1', fontsize=FONT_SIZES['tick'], fontweight='bold')
        ax1.set_ylabel('UMAP Dimension 2', fontsize=FONT_SIZES['tick'], fontweight='bold')
        ax1.set_zlabel('UMAP Dimension 3', fontsize=FONT_SIZES['tick'], fontweight='bold')
        ax1.set_title('3D ROI Clustering in UMAP Space\\n(Cell Types)', fontweight='bold')
        ax1.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
        
        # Plot 2: 3D scatter colored by sample
        ax2 = fig.add_subplot(122, projection='3d')
        
        unique_samples = roi_cluster_df['sample'].unique()
        sample_colors = plt.cm.tab10(np.linspace(0, 1, len(unique_samples)))
        
        for i, sample in enumerate(unique_samples):
            sample_mask = roi_cluster_df['sample'] == sample
            sample_coords = behavior_umap[sample_mask]
            
            ax2.scatter(sample_coords[:, 0], sample_coords[:, 1], sample_coords[:, 2],
                       c=[sample_colors[i]], s=80, alpha=0.7, 
                       label=f'{sample} ({np.sum(sample_mask)} ROIs)',
                       edgecolors='black', linewidth=0.5)
        
        ax2.set_xlabel('UMAP Dimension 1', fontsize=FONT_SIZES['tick'], fontweight='bold')
        ax2.set_ylabel('UMAP Dimension 2', fontsize=FONT_SIZES['tick'], fontweight='bold')
        ax2.set_zlabel('UMAP Dimension 3', fontsize=FONT_SIZES['tick'], fontweight='bold')
        ax2.set_title('3D ROI Distribution in UMAP Space\\n(Patients/Samples)', fontweight='bold')
        ax2.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    
    plt.suptitle(f'ROI Behavior Clustering in {n_dims}D UMAP Space - {dataset_name}', fontsize=FONT_SIZES['annotation'], fontweight='bold')
    plt.tight_layout()
    
    # Save
    umap_file = os.path.join(output_dir, f"{dataset_name.lower().replace(' ', '_')}_umap_clustering_space.png")
    plt.savefig(umap_file, dpi=300, bbox_inches='tight')
    print(f"    ✅ UMAP clustering space visualization saved: {umap_file}")
    
    plt.show()

def create_behavior_profile_heatmap(behavior_df, behaviors, dataset_name, output_dir):
    """Create heatmap showing behavior profiles for each ROI"""
    
    print(f"\n📊 Creating behavior profile heatmap...")
    
    # Handle large datasets
    max_rois_for_heatmap = 150
    
    if len(behavior_df) > max_rois_for_heatmap:
        print(f"  📊 Large dataset: creating sample-wise behavior summary")
        create_sample_behavior_summary(behavior_df, behaviors, dataset_name, output_dir)
        return
    
    # Create behavior matrix
    behavior_matrix = np.zeros((len(behavior_df), len(behaviors)))
    
    for i, (_, roi_data) in enumerate(behavior_df.iterrows()):
        for j, behavior_id in enumerate(behaviors):
            behavior_matrix[i, j] = roi_data['behavior_fractions'].get(behavior_id, 0)
    
    # Create heatmap
    plt.figure(figsize=(max(10, len(behaviors) * 1.2), max(8, len(behavior_df) * 0.25)))
    
    cmap = plt.cm.viridis
    im = plt.imshow(behavior_matrix, cmap=cmap, aspect='auto', vmin=0, vmax=100)
    
    # Labels and title
    plt.xlabel('Track Behaviors (HDBSCAN Clusters)', fontsize=FONT_SIZES['label'], fontweight='bold')
    plt.ylabel('ROIs', fontsize=FONT_SIZES['label'], fontweight='bold')
    plt.title(f'Track Behavior Profiles per ROI - {dataset_name}\\n(Percentage of tracks showing each behavior)', 
              fontsize=FONT_SIZES['subtitle'], fontweight='bold')
    
    # Set ticks
    plt.xticks(range(len(behaviors)), [f'Behavior {b}' for b in behaviors], rotation=45)
    
    # ROI labels with pattern class
    roi_labels = [f"{row['sample'][:3]}_{row['roi_name'].split('_')[-1]} ({row['pattern_class'][:4]})"
                  for _, row in behavior_df.iterrows()]
    plt.yticks(range(len(behavior_df)), roi_labels, fontsize=FONT_SIZES['annotation'])
    
    # Colorbar
    cbar = plt.colorbar(im)
    cbar.set_label('Percentage of tracks (%)', fontsize=FONT_SIZES['label'])
    
    # Add sample grouping lines
    current_sample = None
    for i, (_, row) in enumerate(behavior_df.iterrows()):
        if row['sample'] != current_sample:
            if i > 0:
                plt.axhline(y=i-0.5, color='white', linewidth=1, alpha=0.8)
            current_sample = row['sample']
    
    plt.tight_layout()
    
    # Save
    heatmap_file = os.path.join(output_dir, f"{dataset_name.lower().replace(' ', '_')}_behavior_profiles.png")
    plt.savefig(heatmap_file, dpi=300, bbox_inches='tight')
    print(f"  ✅ Behavior profile heatmap saved: {heatmap_file}")
    
    plt.show()

def create_sample_behavior_summary(behavior_df, behaviors, dataset_name, output_dir):
    """Create sample-wise behavior summary for large datasets"""
    
    print(f"  📊 Creating sample-wise behavior summary...")
    
    # Calculate average behavior profiles per sample
    sample_behavior_matrix = []
    sample_names = []
    
    for sample in behavior_df['sample'].unique():
        sample_rois = behavior_df[behavior_df['sample'] == sample]
        
        # Average behavior fractions across ROIs
        sample_avg_behaviors = []
        for behavior_id in behaviors:
            fractions = [roi['behavior_fractions'].get(behavior_id, 0) for _, roi in sample_rois.iterrows()]
            sample_avg_behaviors.append(np.mean(fractions))
        
        sample_behavior_matrix.append(sample_avg_behaviors)
        sample_names.append(f"{sample}\\n({len(sample_rois)} ROIs)")
    
    sample_behavior_matrix = np.array(sample_behavior_matrix)
    
    # Create heatmap
    plt.figure(figsize=(max(10, len(behaviors) * 1.5), max(6, len(sample_names) * 0.8)))
    
    cmap = plt.cm.viridis
    im = plt.imshow(sample_behavior_matrix, cmap=cmap, aspect='auto', vmin=0, vmax=50)  # Cap at 50% for better contrast
    
    # Labels and title
    plt.xlabel('Track Behaviors (HDBSCAN Clusters)', fontsize=FONT_SIZES['label'], fontweight='bold')
    plt.ylabel('Samples/Patients', fontsize=FONT_SIZES['label'], fontweight='bold')
    plt.title(f'Average Track Behavior Profiles per Sample - {dataset_name}\\n(Average percentage of tracks showing each behavior)', 
              fontsize=FONT_SIZES['subtitle'], fontweight='bold')
    
    # Set ticks
    plt.xticks(range(len(behaviors)), [f'Behavior {b}' for b in behaviors])
    plt.yticks(range(len(sample_names)), sample_names)
    
    # Add text annotations
    for i in range(len(sample_names)):
        for j in range(len(behaviors)):
            value = sample_behavior_matrix[i, j]
            if value > 5:  # Only show significant values
                plt.text(j, i, f'{value:.1f}%', ha='center', va='center', 
                        color='white' if value > 25 else 'black', fontweight='bold', fontsize=FONT_SIZES['annotation'])
    
    # Colorbar
    cbar = plt.colorbar(im)
    cbar.set_label('Average percentage of tracks (%)', fontsize=FONT_SIZES['label'])
    
    plt.tight_layout()
    
    # Save
    heatmap_file = os.path.join(output_dir, f"{dataset_name.lower().replace(' ', '_')}_sample_behavior_summary.png")
    plt.savefig(heatmap_file, dpi=300, bbox_inches='tight')
    print(f"    ✅ Sample behavior summary saved: {heatmap_file}")
    
    plt.show()

def create_cell_type_behavior_summary(cell_type_analysis, behaviors, dataset_name, output_dir):
    """Create summary visualization of cell type behavior signatures"""
    
    print(f"  🔬 Creating cell type behavior signatures...")
    
    # Prepare data
    cell_type_ids = list(cell_type_analysis.keys())
    behavior_signatures = np.zeros((len(cell_type_ids), len(behaviors)))
    
    for i, ct_id in enumerate(cell_type_ids):
        for j, behavior_id in enumerate(behaviors):
            behavior_signatures[i, j] = cell_type_analysis[ct_id]['avg_behavior_profile'].get(behavior_id, 0)
    
    # Create heatmap
    plt.figure(figsize=(max(10, len(behaviors) * 1.5), max(6, len(cell_type_ids) * 1)))
    
    cmap = plt.cm.plasma
    im = plt.imshow(behavior_signatures, cmap=cmap, aspect='auto', vmin=0, vmax=60)
    
    # Labels and title
    plt.xlabel('Track Behaviors (HDBSCAN Clusters)', fontsize=FONT_SIZES['label'], fontweight='bold')
    plt.ylabel('Potential Cell Types', fontsize=FONT_SIZES['label'], fontweight='bold')
    plt.title(f'Cell Type Behavior Signatures - {dataset_name}\\n(Average behavior profile for each identified cell type)', 
              fontsize=FONT_SIZES['subtitle'], fontweight='bold')
    
    # Set ticks
    plt.xticks(range(len(behaviors)), [f'Behavior {b}' for b in behaviors])
    
    # Cell type labels with additional info
    ct_labels = []
    for ct_id in cell_type_ids:
        ct_data = cell_type_analysis[ct_id]
        cross_patient = "Multi-patient" if ct_data['cross_patient'] else "Single-patient"
        ct_labels.append(f"Cell Type {ct_id}\\n({ct_data['n_rois']} ROIs, {cross_patient})")
    
    plt.yticks(range(len(cell_type_ids)), ct_labels)
    
    # Add text annotations for significant behaviors
    for i in range(len(cell_type_ids)):
        for j in range(len(behaviors)):
            value = behavior_signatures[i, j]
            if value > 15:  # Only show significant behaviors
                plt.text(j, i, f'{value:.0f}%', ha='center', va='center', 
                        color='white' if value > 30 else 'black', fontweight='bold', fontsize=FONT_SIZES['tick'])
    
    # Colorbar
    cbar = plt.colorbar(im)
    cbar.set_label('Average percentage of tracks (%)', fontsize=FONT_SIZES['label'])
    
    plt.tight_layout()
    
    # Save
    signature_file = os.path.join(output_dir, f"{dataset_name.lower().replace(' ', '_')}_cell_type_signatures.png")
    plt.savefig(signature_file, dpi=300, bbox_inches='tight')
    print(f"    ✅ Cell type signatures saved: {signature_file}")
    
    plt.show()

def load_and_prepare_track_data(analysis_folder, dataset_name="Dataset", sample_tracks_per_roi=None, save_prepared_data=True, output_dir=None):
    """
    Load and prepare track data for clustering analysis. This function handles the time-consuming
    data loading, cleaning, and UMAP computation, then saves the results for reuse.
    
    Parameters:
    -----------
    analysis_folder : str
        Path to folder containing CSV track feature files
    dataset_name : str
        Name of the dataset for labeling
    sample_tracks_per_roi : int, optional
        If specified, randomly sample this many tracks from each ROI
    save_prepared_data : bool
        Whether to save the prepared data for reuse
    output_dir : str, optional
        Directory to save prepared data
        
    Returns:
    --------
    dict : Dictionary containing prepared data for clustering
    """
    
    print(f"\n{'='*80}")
    print(f"LOADING AND PREPARING TRACK DATA FOR {dataset_name.upper()}")
    if sample_tracks_per_roi:
        print(f"🎲 SAMPLING MODE: Using {sample_tracks_per_roi} tracks per ROI")
    else:
        print("📊 FULL MODE: Using all tracks")
    print(f"{'='*80}")
    print(f"Analysis folder: {analysis_folder}")
    
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
    
    # Find all CSV files
    analysis_path = Path(analysis_folder)
    csv_files = list(analysis_path.rglob("*all_tracks_features*.csv"))
    
    if not csv_files:
        print("No CSV files found!")
        return None
    
    print(f"Found {len(csv_files)} CSV files")
    
    # Load individual tracks
    all_track_data = []
    
    for csv_file in csv_files:
        try:
            # Extract sample name from path
            relative_path = csv_file.relative_to(analysis_path)
            sample_name = relative_path.parts[0]
            
            # Extract ROI name from filename
            roi_name = csv_file.stem.replace('_all_tracks_features', '').replace('all_tracks_features', '')
            if not roi_name:
                roi_name = f"ROI_{csv_file.stem}"
                
            print(f"\nProcessing {sample_name}/{roi_name}...")
            roi_data = pd.read_csv(csv_file)
            
            print(f"  Loaded: {len(roi_data)} tracks, {roi_data.shape[1]} features")
            
            # Handle CSV structure: first 5 columns are metadata, then feature_0, feature_1, etc.
            if roi_data.shape[1] > 5:
                feature_cols = [col for col in roi_data.columns if col.startswith('feature_')]
                if len(feature_cols) == 0:
                    feature_cols = roi_data.columns[5:].tolist()
                
                print(f"  Found {len(feature_cols)} feature columns")
                
                if len(feature_cols) > 0:
                    feature_data = roi_data[feature_cols]
                    n_features_available = len(feature_cols)
                    n_features_to_use = min(n_features_available, len(FP_NAMES))
                    
                    if n_features_to_use > 0:
                        # Create DataFrame with FP_NAMES as column names
                        tracks_mapped = pd.DataFrame(
                            feature_data.iloc[:, :n_features_to_use].values, 
                            columns=FP_NAMES[:n_features_to_use]
                        )
                        
                        # Add metadata
                        tracks_mapped['sample'] = sample_name
                        tracks_mapped['roi_name'] = roi_name
                        tracks_mapped['full_roi_name'] = f"{sample_name}_{roi_name}"
                        
                        if 'track_id' in roi_data.columns:
                            tracks_mapped['track_id'] = roi_data['track_id'].values
                        else:
                            tracks_mapped['track_id'] = range(len(tracks_mapped))
                        
                        tracks_mapped['full_track_name'] = tracks_mapped.apply(
                            lambda row: f"{row['sample']}_{row['roi_name']}_track_{row['track_id']}", axis=1
                        )
                        
                        # Apply sampling if specified
                        if sample_tracks_per_roi is not None:
                            original_count = len(tracks_mapped)
                            if original_count > sample_tracks_per_roi:
                                tracks_mapped = tracks_mapped.sample(n=sample_tracks_per_roi, random_state=42)
                                print(f"  🎲 Sampled {sample_tracks_per_roi} tracks from {original_count}")
                            else:
                                print(f"  📊 Using all {original_count} tracks (less than sample size)")
                        else:
                            print(f"  📊 Using all {len(tracks_mapped)} tracks")
                        
                        # Add to combined data
                        all_track_data.extend(tracks_mapped.to_dict('records'))
                        
                    else:
                        print(f"  ERROR: No features available to map")
                        continue
                else:
                    print(f"  ERROR: No feature columns found")
                    continue
            else:
                print(f"  ERROR: CSV has only {roi_data.shape[1]} columns, expected at least 5")
                continue
                
        except Exception as e:
            print(f"  Error processing {csv_file}: {e}")
            continue
    
    if not all_track_data:
        print("No valid track data found!")
        return None
    
    # Convert to DataFrame for analysis
    combined_df = pd.DataFrame(all_track_data)
    print(f"\nCombined track data shape: {combined_df.shape}")
    print(f"Total tracks from {len(set(combined_df['sample']))} samples")
    
    # MEMORY MANAGEMENT: Auto-sample if dataset is too large
    max_tracks_for_memory = 500000
    if len(combined_df) > max_tracks_for_memory and sample_tracks_per_roi is None:
        print(f"\n⚠️  LARGE DATASET DETECTED: {len(combined_df)} tracks")
        print(f"🔧 Auto-sampling to {max_tracks_for_memory} tracks to prevent memory issues...")
        
        # Sample proportionally from each ROI
        sampled_dfs = []
        for roi_name in combined_df['full_roi_name'].unique():
            roi_tracks = combined_df[combined_df['full_roi_name'] == roi_name]
            n_roi_tracks = len(roi_tracks)
            
            sample_ratio = max_tracks_for_memory / len(combined_df)
            roi_sample_size = max(1, int(n_roi_tracks * sample_ratio))
            
            if n_roi_tracks > roi_sample_size:
                roi_sampled = roi_tracks.sample(n=roi_sample_size, random_state=42)
                print(f"  {roi_name}: {n_roi_tracks} → {roi_sample_size} tracks")
            else:
                roi_sampled = roi_tracks
                print(f"  {roi_name}: keeping all {n_roi_tracks} tracks")
            
            sampled_dfs.append(roi_sampled)
        
        combined_df = pd.concat(sampled_dfs, ignore_index=True)
        print(f"✅ Reduced dataset to {len(combined_df)} tracks")
    
    # Identify feature columns
    feature_cols = [col for col in FP_NAMES if col in combined_df.columns]
    print(f"Found {len(feature_cols)} valid feature columns from FP_NAMES")
    
    if len(feature_cols) == 0:
        print("ERROR: No valid feature columns found!")
        return None
    
    # Extract and clean features
    print(f"Extracting {len(feature_cols)} features from {len(combined_df)} tracks...")
    X_combined = combined_df[feature_cols].values
    
    print("Cleaning data (removing NaN/infinite values)...")
    mask = np.isfinite(X_combined).all(axis=1)
    X_combined = X_combined[mask]
    combined_df_clean = combined_df[mask]
    
    print(f"After cleaning: {X_combined.shape[0]} tracks with {X_combined.shape[1]} features")
    
    if X_combined.shape[0] < 10:
        print("Warning: Too few track samples for meaningful analysis")
        return None
    
    # Memory check before scaling
    memory_gb = (X_combined.nbytes / 1024**3)
    print(f"Dataset memory usage: {memory_gb:.2f} GB")
    
    if memory_gb > 16:
        print(f"⚠️  Still too large for memory! Further reducing dataset...")
        reduction_factor = 16 / memory_gb
        new_size = int(len(X_combined) * reduction_factor)
        
        indices = np.random.choice(len(X_combined), size=new_size, replace=False)
        X_combined = X_combined[indices]
        combined_df_clean = combined_df_clean.iloc[indices]
        
        print(f"✅ Final dataset: {X_combined.shape[0]} tracks")
    
    # Standardize features
    print("Standardizing features...")
    scaler = StandardScaler()
    X_combined_scaled = scaler.fit_transform(X_combined.astype(np.float32))
    
    # Create sample information
    sample_info = combined_df_clean['sample'].values
    roi_info = combined_df_clean['full_roi_name'].values
    
    print(f"\nSample distribution:")
    sample_counts = Counter(sample_info)
    for sample, count in sorted(sample_counts.items()):
        print(f"  {sample}: {count} tracks")
    
    # UMAP COMPUTATION
    print(f"\n{'='*80}")
    print("COMPUTING 3D UMAP EMBEDDING")
    print(f"{'='*80}")
    
    n_samples = X_combined_scaled.shape[0]
    n_features = X_combined_scaled.shape[1]
    
    print(f"Dataset: {n_samples} tracks × {n_features} features")
    print(f"Optimizing UMAP parameters for {n_samples} samples...")
    
    # Adaptive parameters
    if n_samples > 100000:
        n_neighbors = 10
        n_epochs = 100
        print("🚀 Using ultra-fast settings for very large dataset (>100k tracks)")
    elif n_samples > 50000:
        n_neighbors = 15
        n_epochs = 150
        print("🚀 Using fast settings for large dataset (50-100k tracks)")
    elif n_samples > 10000:
        n_neighbors = 15
        n_epochs = 200
        print("⚡ Using medium-fast settings for medium-large dataset (10-50k tracks)")
    elif n_samples > 5000:
        n_neighbors = 20
        n_epochs = 250
        print("⚡ Using medium settings for medium dataset (5-10k tracks)")
    else:
        n_neighbors = 30
        n_epochs = 300
        print("🐌 Using standard settings for small dataset (<5k tracks)")
    
    # PCA preprocessing if needed
    use_pca = n_features > 50
    if use_pca:
        from sklearn.decomposition import PCA
        pca_components = min(50, n_features - 1, n_samples - 1)
        print(f"📉 Applying PCA preprocessing ({n_features} → {pca_components} dimensions)...")
        pca = PCA(n_components=pca_components, random_state=42)
        X_for_umap = pca.fit_transform(X_combined_scaled)
        print(f"   PCA explained variance: {pca.explained_variance_ratio_.sum():.3f}")
        
        del X_combined_scaled
        import gc
        gc.collect()
    else:
        X_for_umap = X_combined_scaled
        pca = None
    
    # UMAP computation
    print("⚙️ Configuring UMAP...")
    umap_3d = umap.UMAP(
        n_components=3,
        n_neighbors=n_neighbors,
        min_dist=0.0,
        metric='euclidean',
        spread=1.0,
        random_state=42,
        n_epochs=n_epochs,
        init='spectral',
        low_memory=True,
        verbose=True,
        transform_seed=42
    )
    
    import time
    start_time = time.time()
    print("🔄 Computing UMAP embedding...")
    
    X_umap_3d = umap_3d.fit_transform(X_for_umap)
    
    end_time = time.time()
    print(f"✅ UMAP completed in {end_time - start_time:.1f} seconds")
    print(f"3D UMAP embedding shape: {X_umap_3d.shape}")
    
    # Clean up memory
    del X_for_umap
    if pca is not None:
        del pca
    import gc
    gc.collect()
    
    # Prepare prepared data dictionary
    prepared_data = {
        'X_umap_3d': X_umap_3d,
        'combined_df_clean': combined_df_clean,
        'sample_info': sample_info,
        'roi_info': roi_info,
        'feature_cols': feature_cols,
        'dataset_name': dataset_name,
        'n_samples': n_samples,
        'n_features': len(feature_cols),
        'unique_samples': list(set(sample_info)),
        'scaler': scaler,
        'umap_model': umap_3d,
        'sample_tracks_per_roi': sample_tracks_per_roi
    }
    
    # Save prepared data if requested
    if save_prepared_data and output_dir:
        import pickle
        prepared_file = os.path.join(output_dir, f"{dataset_name.lower().replace(' ', '_')}_prepared_data.pkl")
        with open(prepared_file, 'wb') as f:
            pickle.dump(prepared_data, f)
        print(f"\n💾 Prepared data saved: {prepared_file}")
        print("🔄 You can now reuse this data for different clustering experiments!")
        # Create interactive 3D UMAP plot for quick inspection (dataset-level, saved in output_dir)
        try:
            print("\n🌐 Creating interactive 3D UMAP plot for quick inspection...")
            sample_names = combined_df_clean['sample'].values
            unique_samples = list(set(sample_names))
            sample_colors = plt.cm.tab20(np.linspace(0, 1, len(unique_samples)))
            sample_color_map = {s: c for s, c in zip(unique_samples, sample_colors)}
            dummy_labels = np.zeros(X_umap_3d.shape[0], dtype=int)
            # best_k and silhouette are placeholders here
            create_interactive_3d_plots(X_umap_3d, sample_names, sample_color_map, dummy_labels, 1, -1.0, 'none', dataset_name, output_dir)
        except Exception as e:
            print(f"    ⚠️  Interactive plot failed: {e}")
    
    return prepared_data

def load_prepared_data(prepared_data_file):
    """
    Load previously prepared track data for clustering experiments.
    
    Parameters:
    -----------
    prepared_data_file : str
        Path to the prepared data pickle file
        
    Returns:
    --------
    dict : Dictionary containing prepared data for clustering
    """
    
    import pickle
    
    print(f"\n📁 Loading prepared data from: {prepared_data_file}")
    
    if not os.path.exists(prepared_data_file):
        print(f"❌ Prepared data file not found: {prepared_data_file}")
        return None
    
    try:
        with open(prepared_data_file, 'rb') as f:
            prepared_data = pickle.load(f)
        
        print(f"✅ Loaded prepared data:")
        print(f"   Dataset: {prepared_data['dataset_name']}")
        print(f"   Tracks: {prepared_data['X_umap_3d'].shape[0]}")
        print(f"   Features: {prepared_data['n_features']}")
        print(f"   Samples: {len(prepared_data['unique_samples'])}")
        print(f"   UMAP embedding: {prepared_data['X_umap_3d'].shape}")
        
        return prepared_data
        
    except Exception as e:
        print(f"❌ Error loading prepared data: {e}")
        return None

def analyze_clustering_on_prepared_data(prepared_data, output_dir, clustering_methods=['kmeans', 'hdbscan'], 
                                       kmeans_k_range=None, hdbscan_params=None, 
                                       run_behavior_analysis=True, create_visualizations=True):
    """
    Run clustering analysis on pre-prepared UMAP data. This allows rapid experimentation
    with different clustering parameters without recomputing UMAP.
    
    Parameters:
    -----------
    prepared_data : dict
        Dictionary from load_and_prepare_track_data() or load_prepared_data()
    output_dir : str
        Directory to save results
    clustering_methods : list
        List of clustering methods to try ['kmeans', 'hdbscan', 'dbscan']
    kmeans_k_range : tuple, optional
        (min_k, max_k) for K-means testing. If None, uses adaptive range
    hdbscan_params : dict, optional
        HDBSCAN parameters. If None, uses adaptive parameters
    run_behavior_analysis : bool
        Whether to run the track behavior analysis
    create_visualizations : bool
        Whether to create visualization plots
        
    Returns:
    --------
    dict : Results dictionary with clustering information
    """
    
    print(f"\n{'='*80}")
    print(f"CLUSTERING ANALYSIS ON PREPARED DATA")
    print(f"Dataset: {prepared_data['dataset_name']}")
    print(f"Methods: {', '.join(clustering_methods)}")
    print(f"{'='*80}")
    
    # Extract prepared data
    X_umap_3d = prepared_data['X_umap_3d']
    combined_df_clean = prepared_data['combined_df_clean']
    sample_info = prepared_data['sample_info']
    roi_info = prepared_data['roi_info']
    dataset_name = prepared_data['dataset_name']
    unique_samples = prepared_data['unique_samples']
    
    os.makedirs(output_dir, exist_ok=True)
    
    clustering_results = {}
    best_method = None
    best_silhouette = -1
    best_labels = None
    
    # K-MEANS CLUSTERING
    if 'kmeans' in clustering_methods:
        print(f"\n🔍 K-means Clustering Analysis...")
        
        if kmeans_k_range is None:
            # Adaptive K range
            min_k = 2
            max_k = min(10, len(unique_samples) + 2, len(X_umap_3d) // 50)
        else:
            min_k, max_k = kmeans_k_range
        
        print(f"Testing K values from {min_k} to {max_k}")
        
        kmeans_scores = {}
        best_kmeans_k = min_k
        best_kmeans_silhouette = -1
        
        for k in range(min_k, max_k + 1):
            kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
            labels = kmeans.fit_predict(X_umap_3d)
            
            silhouette = silhouette_score(X_umap_3d, labels)
            calinski = calinski_harabasz_score(X_umap_3d, labels)
            
            kmeans_scores[k] = {
                'labels': labels,
                'silhouette': silhouette,
                'calinski': calinski,
                'inertia': kmeans.inertia_
            }
            
            print(f"  K={k}: Silhouette={silhouette:.4f}, Calinski={calinski:.2f}")
            
            if silhouette > best_kmeans_silhouette:
                best_kmeans_silhouette = silhouette
                best_kmeans_k = k
        
        clustering_results['kmeans'] = {
            'scores': kmeans_scores,
            'best_k': best_kmeans_k,
            'best_silhouette': best_kmeans_silhouette,
            'best_labels': kmeans_scores[best_kmeans_k]['labels']
        }
        
        print(f"  ✅ Best K-means: K={best_kmeans_k}, Silhouette={best_kmeans_silhouette:.4f}")
        
        if best_kmeans_silhouette > best_silhouette:
            best_silhouette = best_kmeans_silhouette
            best_method = 'kmeans'
            best_labels = kmeans_scores[best_kmeans_k]['labels']
    
    # HDBSCAN CLUSTERING
    if 'hdbscan' in clustering_methods:
        print(f"\n🔍 HDBSCAN Clustering Analysis...")
        
        if hdbscan_params is None:
            # Adaptive parameters
            min_cluster_size = max(5, len(X_umap_3d) // 100)
            min_samples = min(3, min_cluster_size // 2)
            hdbscan_params = {
                'min_cluster_size': min_cluster_size,
                'min_samples': min_samples,
                'cluster_selection_epsilon': 0.0,
                'algorithm': 'auto',
                'metric': 'euclidean'
            }
        
        print(f"Parameters: {hdbscan_params}")
        
        try:
            hdbscan_clusterer = HDBSCAN(**hdbscan_params)
            hdbscan_labels = hdbscan_clusterer.fit_predict(X_umap_3d)
            
            n_clusters_hdbscan = len(set(hdbscan_labels)) - (1 if -1 in hdbscan_labels else 0)
            n_noise_hdbscan = list(hdbscan_labels).count(-1)
            
            print(f"  Found {n_clusters_hdbscan} clusters with {n_noise_hdbscan} noise points")
            
            if n_clusters_hdbscan > 1:
                non_noise_mask = hdbscan_labels != -1
                if np.sum(non_noise_mask) > 10:
                    hdbscan_silhouette = silhouette_score(X_umap_3d[non_noise_mask], hdbscan_labels[non_noise_mask])
                    print(f"  HDBSCAN Silhouette Score: {hdbscan_silhouette:.4f}")
                else:
                    hdbscan_silhouette = -1
                    print(f"  HDBSCAN Silhouette Score: Not enough non-noise points")
            else:
                hdbscan_silhouette = -1
                print(f"  HDBSCAN Silhouette Score: Not enough clusters")
            
            clustering_results['hdbscan'] = {
                'labels': hdbscan_labels,
                'n_clusters': n_clusters_hdbscan,
                'n_noise': n_noise_hdbscan,
                'silhouette': hdbscan_silhouette,
                'params': hdbscan_params
            }
            
            print(f"  ✅ HDBSCAN completed: {n_clusters_hdbscan} clusters, Silhouette={hdbscan_silhouette:.4f}")
            
            if hdbscan_silhouette > best_silhouette:
                best_silhouette = hdbscan_silhouette
                best_method = 'hdbscan'
                best_labels = hdbscan_labels
            
        except Exception as e:
            print(f"  ❌ HDBSCAN failed: {e}")
            clustering_results['hdbscan'] = None
    
    # DBSCAN CLUSTERING (if requested)
    if 'dbscan' in clustering_methods:
        print(f"\n🔍 DBSCAN Clustering Analysis...")
        
        eps_values = [0.3, 0.5, 0.7, 1.0, 1.5, 2.0]
        min_samples_values = [3, 5, 7]
        
        best_dbscan = None
        best_dbscan_silhouette = -1
        dbscan_results = []
        
        for eps in eps_values:
            for min_samples in min_samples_values:
                try:
                    dbscan = DBSCAN(eps=eps, min_samples=min_samples)
                    dbscan_labels = dbscan.fit_predict(X_umap_3d)
                    
                    n_clusters = len(set(dbscan_labels)) - (1 if -1 in dbscan_labels else 0)
                    n_noise = list(dbscan_labels).count(-1)
                    
                    if n_clusters > 1:
                        non_noise_mask = dbscan_labels != -1
                        if np.sum(non_noise_mask) > 10:
                            silhouette = silhouette_score(X_umap_3d[non_noise_mask], dbscan_labels[non_noise_mask])
                        else:
                            silhouette = -1
                    else:
                        silhouette = -1
                    
                    result = {
                        'eps': eps,
                        'min_samples': min_samples,
                        'labels': dbscan_labels,
                        'n_clusters': n_clusters,
                        'n_noise': n_noise,
                        'silhouette': silhouette
                    }
                    
                    dbscan_results.append(result)
                    
                    if silhouette > best_dbscan_silhouette:
                        best_dbscan_silhouette = silhouette
                        best_dbscan = result
                    
                    print(f"  eps={eps}, min_samples={min_samples}: {n_clusters} clusters, silhouette={silhouette:.4f}")
                    
                except Exception as e:
                    print(f"  eps={eps}, min_samples={min_samples}: Failed ({e})")
        
        clustering_results['dbscan'] = {
            'results': dbscan_results,
            'best_result': best_dbscan,
            'best_silhouette': best_dbscan_silhouette
        }
        
        if best_dbscan and best_dbscan_silhouette > best_silhouette:
            best_silhouette = best_dbscan_silhouette
            best_method = 'dbscan'
            best_labels = best_dbscan['labels']
    
    print(f"\n🏆 BEST CLUSTERING METHOD: {best_method.upper()}")
    print(f"   Silhouette Score: {best_silhouette:.4f}")
    
    # Create results DataFrame
    results_df = combined_df_clean.copy()
    results_df['umap_x'] = X_umap_3d[:, 0]
    results_df['umap_y'] = X_umap_3d[:, 1]
    results_df['umap_z'] = X_umap_3d[:, 2]
    results_df['best_cluster'] = best_labels
    
    # Add individual clustering results
    if 'kmeans' in clustering_results:
        results_df['kmeans_cluster'] = clustering_results['kmeans']['best_labels']
    if 'hdbscan' in clustering_results and clustering_results['hdbscan']:
        results_df['hdbscan_cluster'] = clustering_results['hdbscan']['labels']
    if 'dbscan' in clustering_results and clustering_results['dbscan']['best_result']:
        results_df['dbscan_cluster'] = clustering_results['dbscan']['best_result']['labels']
    
    # BEHAVIOR ANALYSIS
    behavior_analysis = None
    if run_behavior_analysis and 'hdbscan' in clustering_results and clustering_results['hdbscan']:
        if clustering_results['hdbscan']['n_clusters'] > 1:
            print(f"\n{'='*60}")
            print("RUNNING TRACK BEHAVIOR ANALYSIS")
            print(f"{'='*60}")
            
            behavior_analysis = analyze_track_behaviors_in_rois(
                results_df, clustering_results['hdbscan']['labels'], dataset_name, output_dir
            )
        else:
            print(f"\n⚠️  Skipping behavior analysis: HDBSCAN found insufficient clusters")
    
    # VISUALIZATIONS
    if create_visualizations:
        print(f"\n{'='*60}")
        print("CREATING VISUALIZATIONS")
        print(f"{'='*60}")
        
        # Color mapping for samples
        sample_colors = plt.cm.tab20(np.linspace(0, 1, len(unique_samples)))
        sample_color_map = {sample: color for sample, color in zip(unique_samples, sample_colors)}
        
        # Create comprehensive visualization
        create_comprehensive_3d_visualization(X_umap_3d, sample_info, sample_color_map, 
                                            clustering_results, best_method, best_labels, 
                                            f"{dataset_name} (Clustering Experiment)", output_dir)
        
        # Interactive plots
        best_k = clustering_results[best_method].get('best_k', len(np.unique(best_labels)))
        create_interactive_3d_plots(X_umap_3d, sample_info, sample_color_map, 
                                   best_labels, best_k, best_silhouette,
                                   best_method, f"{dataset_name} (Clustering Experiment)", output_dir)
    
    # Save results
    results_file = os.path.join(output_dir, f"{dataset_name.lower().replace(' ', '_')}_clustering_experiment_results.csv")
    results_df.to_csv(results_file, index=False)
    print(f"\n💾 Results saved: {results_file}")
    
    return {
        'results_df': results_df,
        'clustering_results': clustering_results,
        'behavior_analysis': behavior_analysis,
        'best_method': best_method,
        'best_labels': best_labels,
        'best_silhouette': best_silhouette,
        'X_umap_3d': X_umap_3d,
        'prepared_data': prepared_data
    }

def analyze_umap_3d_clustering_tracks(analysis_folder, output_dir, dataset_name="Dataset", sample_tracks_per_roi=None):
    """
    Analyze 3D UMAP clustering on individual tracks instead of ROI-level statistics.
    This function reuses most of the existing clustering and visualization functions
    but works with individual tracks rather than aggregated ROI data.
    
    Parameters:
    -----------
    analysis_folder : str
        Path to folder containing CSV track feature files
    output_dir : str
        Path to save outputs
    dataset_name : str
        Name of the dataset for labeling
    sample_tracks_per_roi : int, optional
        If specified, randomly sample this many tracks from each ROI for faster testing.
        If None, use all tracks.
    
    Returns:
    --------
    dict : Results dictionary with clustering information and track compositions
    """
    
    print(f"\n{'='*80}")
    print(f"3D UMAP CLUSTERING ANALYSIS (TRACK-LEVEL) FOR {dataset_name.upper()}")
    if sample_tracks_per_roi:
        print(f"🎲 SAMPLING MODE: Using {sample_tracks_per_roi} tracks per ROI for testing")
    else:
        print("📊 FULL MODE: Using all tracks")
    print(f"{'='*80}")
    print(f"Analysis folder: {analysis_folder}")
    print(f"Output folder: {output_dir}")
    print("Searching for all_tracks_features.csv files...")
    
    # Create output folder
    os.makedirs(output_dir, exist_ok=True)
    
    # Find all CSV files
    analysis_path = Path(analysis_folder)
    csv_files = list(analysis_path.rglob("*all_tracks_features*.csv"))
    
    if not csv_files:
        print("No CSV files found!")
        return False
    
    print(f"Found {len(csv_files)} CSV files")
    
    # Load individual tracks (not aggregated ROI stats)
    all_track_data = []  # For individual tracks
    
    for csv_file in csv_files:
        try:
            # Extract sample name from path
            relative_path = csv_file.relative_to(analysis_path)
            sample_name = relative_path.parts[0]  # First folder level
            
            # Extract ROI name from filename
            roi_name = csv_file.stem.replace('_all_tracks_features', '').replace('all_tracks_features', '')
            if not roi_name:
                roi_name = f"ROI_{csv_file.stem}"
                
            # Load and process the CSV
            print(f"\nProcessing {sample_name}/{roi_name}...")
            roi_data = pd.read_csv(csv_file)
            
            print(f"  Loaded: {len(roi_data)} tracks, {roi_data.shape[1]} features")
            print(f"  CSV columns: {list(roi_data.columns[:10])}{'...' if len(roi_data.columns) > 10 else ''}")
            
            # Handle CSV structure: first 5 columns are metadata, then feature_0, feature_1, etc.
            if roi_data.shape[1] > 5:  # Must have at least metadata + some features
                # Get feature columns (should be named feature_0, feature_1, etc.)
                feature_cols = [col for col in roi_data.columns if col.startswith('feature_')]
                if len(feature_cols) == 0:
                    # Fallback: assume columns after first 5 are features
                    feature_cols = roi_data.columns[5:].tolist()
                
                print(f"  Found {len(feature_cols)} feature columns")
                
                if len(feature_cols) > 0:
                    # Extract only the feature data
                    feature_data = roi_data[feature_cols]
                    
                    # Map to FP_NAMES
                    n_features_available = len(feature_cols)
                    n_features_to_use = min(n_features_available, len(FP_NAMES))
                    
                    print(f"  Available features: {n_features_available}, FP_NAMES: {len(FP_NAMES)}, using: {n_features_to_use}")
                    
                    if n_features_to_use > 0:
                        # Create DataFrame with FP_NAMES as column names
                        tracks_mapped = pd.DataFrame(
                            feature_data.iloc[:, :n_features_to_use].values, 
                            columns=FP_NAMES[:n_features_to_use]
                        )
                        
                        # Add metadata for each track
                        tracks_mapped['sample'] = sample_name
                        tracks_mapped['roi_name'] = roi_name
                        tracks_mapped['full_roi_name'] = f"{sample_name}_{roi_name}"
                        
                        # Add track ID if available
                        if 'track_id' in roi_data.columns:
                            tracks_mapped['track_id'] = roi_data['track_id'].values
                        else:
                            tracks_mapped['track_id'] = range(len(tracks_mapped))
                        
                        tracks_mapped['full_track_name'] = tracks_mapped.apply(
                            lambda row: f"{row['sample']}_{row['roi_name']}_track_{row['track_id']}", axis=1
                        )
                        
                        # Apply sampling if specified
                        if sample_tracks_per_roi is not None:
                            original_count = len(tracks_mapped)
                            if original_count > sample_tracks_per_roi:
                                # Randomly sample tracks
                                tracks_mapped = tracks_mapped.sample(n=sample_tracks_per_roi, random_state=42)
                                print(f"  🎲 Sampled {len(tracks_mapped)} tracks from {original_count} (sampling ratio: {len(tracks_mapped)/original_count:.2f})")
                            else:
                                print(f"  📊 Using all {original_count} tracks (less than sample size)")
                        else:
                            print(f"  📊 Using all {len(tracks_mapped)} tracks")
                        
                        print(f"  ✓ Successfully mapped {n_features_to_use} features to FP_NAMES for {len(tracks_mapped)} tracks")
                        
                        # Add all tracks to combined data
                        all_track_data.extend(tracks_mapped.to_dict('records'))
                        
                    else:
                        print(f"  ERROR: No features available to map")
                        continue
                else:
                    print(f"  ERROR: No feature columns found")
                    continue
            else:
                print(f"  ERROR: CSV has only {roi_data.shape[1]} columns, expected at least 5 (metadata) + features")
                continue
                
        except Exception as e:
            print(f"  Error processing {csv_file}: {e}")
            continue
    
    if not all_track_data:
        print("No valid track data found!")
        return False
    
    # Convert to DataFrame for analysis
    combined_df = pd.DataFrame(all_track_data)
    print(f"\nCombined track data shape: {combined_df.shape}")
    print(f"Total tracks from {len(set(combined_df['sample']))} samples")
    
    # MEMORY MANAGEMENT: Auto-sample if dataset is too large
    max_tracks_for_memory = 50000  # 50K tracks should be manageable
    if len(combined_df) > max_tracks_for_memory and sample_tracks_per_roi is None:
        print(f"\n⚠️  LARGE DATASET DETECTED: {len(combined_df)} tracks")
        print(f"🔧 Auto-sampling to {max_tracks_for_memory} tracks to prevent memory issues...")
        
        # Sample proportionally from each ROI
        sampled_dfs = []
        for roi_name in combined_df['full_roi_name'].unique():
            roi_tracks = combined_df[combined_df['full_roi_name'] == roi_name]
            n_roi_tracks = len(roi_tracks)
            
            # Calculate proportional sample size
            sample_ratio = max_tracks_for_memory / len(combined_df)
            roi_sample_size = max(1, int(n_roi_tracks * sample_ratio))
            
            if n_roi_tracks > roi_sample_size:
                roi_sampled = roi_tracks.sample(n=roi_sample_size, random_state=42)
                print(f"  {roi_name}: {n_roi_tracks} → {roi_sample_size} tracks")
            else:
                roi_sampled = roi_tracks
                print(f"  {roi_name}: keeping all {n_roi_tracks} tracks")
            
            sampled_dfs.append(roi_sampled)
        
        combined_df = pd.concat(sampled_dfs, ignore_index=True)
        print(f"✅ Reduced dataset to {len(combined_df)} tracks")
    
    # Identify feature columns based on FP_NAMES (direct features, not aggregated)
    feature_cols = [col for col in FP_NAMES if col in combined_df.columns]
    
    print(f"Found {len(feature_cols)} valid feature columns from FP_NAMES")
    if len(feature_cols) > 0:
        print(f"First 10 features: {feature_cols[:10]}")
        print(f"Last 10 features: {feature_cols[-10:]}")
    
    if len(feature_cols) == 0:
        print("ERROR: No valid feature columns found!")
        return False
    
    # Extract features for analysis
    print(f"Extracting {len(feature_cols)} features from {len(combined_df)} tracks...")
    X_combined = combined_df[feature_cols].values
    
    # Remove any remaining NaN or infinite values
    print("Cleaning data (removing NaN/infinite values)...")
    mask = np.isfinite(X_combined).all(axis=1)
    X_combined = X_combined[mask]
    combined_df_clean = combined_df[mask]
    
    print(f"After cleaning: {X_combined.shape[0]} tracks with {X_combined.shape[1]} features")
    
    if X_combined.shape[0] < 10:
        print("Warning: Too few track samples for meaningful analysis")
        return None
    
    # Memory check before scaling
    memory_gb = (X_combined.nbytes / 1024**3)
    print(f"Dataset memory usage: {memory_gb:.2f} GB")
    
    if memory_gb > 16:  # If more than 16GB, further reduce
        print(f"⚠️  Still too large for memory! Further reducing dataset...")
        reduction_factor = 16 / memory_gb
        new_size = int(len(X_combined) * reduction_factor)
        
        # Random sampling
        indices = np.random.choice(len(X_combined), size=new_size, replace=False)
        X_combined = X_combined[indices]
        combined_df_clean = combined_df_clean.iloc[indices]
        
        print(f"✅ Final dataset: {X_combined.shape[0]} tracks")
    
    print(f"Final dataset: {X_combined.shape[0]} tracks with {X_combined.shape[1]} features")
    
    # Standardize the features (using float32 to save memory)
    print("Standardizing features...")
    scaler = StandardScaler()
    X_combined_scaled = scaler.fit_transform(X_combined.astype(np.float32))
    
    # Create sample information for coloring plots by patient origin
    sample_info = combined_df_clean['sample'].values
    roi_info = combined_df_clean['full_roi_name'].values
    
    print(f"\nSample distribution:")
    sample_counts = Counter(sample_info)
    for sample, count in sorted(sample_counts.items()):
        print(f"  {sample}: {count} tracks")
    
    # 3D UMAP Analysis
    print(f"\n{'='*80}")
    print("3D UMAP EMBEDDING AND CLUSTERING (TRACK LEVEL)")
    print(f"{'='*80}")
    
    print("Generating 3D UMAP embedding from scaled track features...")
    print(f"Dataset size: {X_combined_scaled.shape[0]} tracks × {X_combined_scaled.shape[1]} features")
    
    # UMAP PERFORMANCE OPTIMIZATIONS
    # 1. Adaptive parameters based on dataset size
    n_samples = X_combined_scaled.shape[0]
    n_features = X_combined_scaled.shape[1]
    
    print(f"Optimizing UMAP parameters for {n_samples} samples...")
    
    # Adaptive n_neighbors: smaller for large datasets
    if n_samples > 100000:
        n_neighbors = 10  # Very fast for very large datasets
        n_epochs = 100    # Reduce epochs significantly
        print("🚀 Using ultra-fast settings for very large dataset (>100k tracks)")
    elif n_samples > 50000:
        n_neighbors = 15  # Fast for large datasets
        n_epochs = 150    # Reduce epochs
        print("🚀 Using fast settings for large dataset (50-100k tracks)")
    elif n_samples > 10000:
        n_neighbors = 15  # Fast for large datasets
        n_epochs = 200    # Some reduction
        print("⚡ Using medium-fast settings for medium-large dataset (10-50k tracks)")
    elif n_samples > 5000:
        n_neighbors = 20  # Medium speed
        n_epochs = 250    # Slight reduction
        print("⚡ Using medium settings for medium dataset (5-10k tracks)")
    else:
        n_neighbors = 30  # Default for smaller datasets
        n_epochs = 300    # Standard epochs
        print("🐌 Using standard settings for small dataset (<5k tracks)")
    
    # 2. Use PCA preprocessing for high-dimensional data to speed up UMAP
    use_pca = n_features > 50
    if use_pca:
        from sklearn.decomposition import PCA
        pca_components = min(50, n_features - 1, n_samples - 1)  # Ensure valid number
        print(f"📉 Applying PCA preprocessing ({n_features} → {pca_components} dimensions) for speed...")
        pca = PCA(n_components=pca_components, random_state=42)
        X_for_umap = pca.fit_transform(X_combined_scaled)
        print(f"   PCA explained variance: {pca.explained_variance_ratio_.sum():.3f}")
        
        # Clear original data to save memory
        del X_combined_scaled
        import gc
        gc.collect()
    else:
        X_for_umap = X_combined_scaled
    
    # 3. Optimized UMAP parameters for speed and memory
    print("⚙️ Configuring optimized UMAP parameters...")
    umap_3d = umap.UMAP(
        n_components=3,
        n_neighbors=n_neighbors,       # Adaptive based on dataset size
        min_dist=0.0,                  # Keep structure clear
        metric='euclidean',            # Fastest metric
        spread=1.0,
        random_state=42,
        # SPEED AND MEMORY OPTIMIZATIONS:
        n_epochs=n_epochs,             # Adaptive epochs
        init='spectral',               # Fast initialization
        low_memory=True,               # Use less memory
        verbose=True,                  # Show progress
        transform_seed=42              # Reproducible results
    )
    
    import time
    start_time = time.time()
    print("🔄 Computing UMAP embedding...")
    
    X_umap_3d = umap_3d.fit_transform(X_for_umap)
    
    end_time = time.time()
    print(f"✅ UMAP completed in {end_time - start_time:.1f} seconds")
    print(f"3D UMAP embedding shape: {X_umap_3d.shape}")
    
    # Clear intermediate data to save memory
    del X_for_umap
    if 'pca' in locals():
        del pca
    import gc
    gc.collect()
    
    # Apply K-means clustering in 3D UMAP space
    optimal_clusters = min(8, max(3, len(np.unique(sample_info))))  # Adaptive number of clusters
    
    print(f"\nApplying K-means clustering with {optimal_clusters} clusters...")
    kmeans_3d = KMeans(n_clusters=optimal_clusters, random_state=42, n_init=10)
    cluster_labels_3d = kmeans_3d.fit_predict(X_umap_3d)
    
    # Calculate clustering metrics
    silhouette_3d = silhouette_score(X_umap_3d, cluster_labels_3d)
    calinski_3d = calinski_harabasz_score(X_umap_3d, cluster_labels_3d)
    
    print(f"3D UMAP K-means clustering:")
    print(f"  Silhouette Score: {silhouette_3d:.4f}")
    print(f"  Calinski-Harabasz Score: {calinski_3d:.4f}")
    
    # HDBSCAN clustering for track-level analysis
    print(f"\n🔍 Testing HDBSCAN clustering on tracks...")
    try:
        # Use adaptive min_cluster_size based on dataset size
        min_cluster_size = max(5, len(X_umap_3d) // 100)  # At least 5, or 1% of data
        hdbscan_clusterer = HDBSCAN(
            min_cluster_size=min_cluster_size,
            min_samples=min(3, min_cluster_size//2),
            cluster_selection_epsilon=0.0,
            algorithm='auto',
            metric='euclidean'
        )
        hdbscan_labels = hdbscan_clusterer.fit_predict(X_umap_3d)
        
        n_clusters_hdbscan = len(set(hdbscan_labels)) - (1 if -1 in hdbscan_labels else 0)
        n_noise_hdbscan = list(hdbscan_labels).count(-1)
        
        print(f"  HDBSCAN found {n_clusters_hdbscan} clusters with {n_noise_hdbscan} noise points")
        print(f"  Parameters: min_cluster_size={min_cluster_size}, min_samples={min(3, min_cluster_size//2)}")
        
        if n_clusters_hdbscan > 1:
            non_noise_mask = hdbscan_labels != -1
            if np.sum(non_noise_mask) > 10:  # Need enough non-noise points
                hdbscan_silhouette = silhouette_score(X_umap_3d[non_noise_mask], hdbscan_labels[non_noise_mask])
                print(f"  HDBSCAN Silhouette Score: {hdbscan_silhouette:.4f}")
            else:
                hdbscan_silhouette = -1
                print(f"  HDBSCAN Silhouette Score: Not enough non-noise points")
        else:
            hdbscan_silhouette = -1
            print(f"  HDBSCAN Silhouette Score: Not enough clusters found")
            
        hdbscan_results = {
            'labels': hdbscan_labels,
            'n_clusters': n_clusters_hdbscan,
            'n_noise': n_noise_hdbscan,
            'silhouette': hdbscan_silhouette,
            'min_cluster_size': min_cluster_size
        }
        
    except Exception as e:
        print(f"  HDBSCAN failed: {e}")
        hdbscan_results = None
    
    # Create results DataFrame
    results_df = combined_df_clean.copy()
    results_df['umap_x'] = X_umap_3d[:, 0]
    results_df['umap_y'] = X_umap_3d[:, 1] 
    results_df['umap_z'] = X_umap_3d[:, 2]
    results_df['kmeans_cluster'] = cluster_labels_3d
    if hdbscan_results:
        results_df['hdbscan_cluster'] = hdbscan_results['labels']
    
    # Analyze cluster composition by sample
    print(f"\n{'='*60}")
    print("CLUSTER COMPOSITION ANALYSIS (TRACK LEVEL)")
    print(f"{'='*60}")
    
    cluster_composition = {}
    for cluster_id in range(optimal_clusters):
        cluster_mask = cluster_labels_3d == cluster_id
        cluster_samples = sample_info[cluster_mask]
        cluster_size = len(cluster_samples)
        
        sample_counts = Counter(cluster_samples)
        composition = {sample: count/cluster_size*100 for sample, count in sample_counts.items()}
        
        cluster_composition[cluster_id] = {
            'size': cluster_size,
            'composition': composition
        }
        
        print(f"\nCluster {cluster_id}: {cluster_size} tracks")
        for sample, percentage in sorted(composition.items()):
            print(f"  {sample}: {sample_counts[sample]} tracks ({percentage:.1f}%)")
    
    # COMPREHENSIVE ROI-CLUSTER ANALYSIS FOR HDBSCAN
    if hdbscan_results and hdbscan_results['n_clusters'] > 1:
        roi_cluster_analysis = analyze_roi_cluster_patterns(
            results_df, hdbscan_results['labels'], dataset_name, output_dir
        )
        
        # TRACK BEHAVIOR ANALYSIS
        behavior_analysis = analyze_track_behaviors_in_rois(
            results_df, hdbscan_results['labels'], dataset_name, output_dir
        )
        
    else:
        print(f"\n⚠️  Skipping ROI-cluster analysis: HDBSCAN found insufficient clusters")
        roi_cluster_analysis = None
        behavior_analysis = None
    
    # Save results
    results_file = os.path.join(output_dir, f"{dataset_name.lower().replace(' ', '_')}_track_clustering_results.csv")
    results_df.to_csv(results_file, index=False)
    print(f"\nResults saved to: {results_file}")
    
    # CREATE VISUALIZATIONS FOR TRACK-LEVEL ANALYSIS
    print(f"\n{'='*80}")
    print("CREATING TRACK-LEVEL VISUALIZATIONS")
    print(f"{'='*80}")
    
    # Prepare color mapping for samples
    unique_samples = np.unique(sample_info)
    sample_colors = plt.cm.tab20(np.linspace(0, 1, len(unique_samples)))
    sample_color_map = {sample: color for sample, color in zip(unique_samples, sample_colors)}
    
    # Create clustering results dict for visualization (compatible with existing functions)
    clustering_results = {
        'kmeans': {
            'best_labels': cluster_labels_3d,
            'best_silhouette': silhouette_3d,
            'best_k': optimal_clusters,
            'scores': {optimal_clusters: {'labels': cluster_labels_3d, 'silhouette': silhouette_3d}}
        }
    }
    
    # Add HDBSCAN results if available
    if hdbscan_results:
        clustering_results['hdbscan'] = {
            'labels': hdbscan_results['labels'],
            'n_clusters': hdbscan_results['n_clusters'],
            'n_noise': hdbscan_results['n_noise'],
            'silhouette': hdbscan_results['silhouette']
        }
    
    # Create comprehensive 3D visualization
    print("📊 Creating comprehensive 3D visualization...")
    create_comprehensive_3d_visualization(X_umap_3d, sample_info, sample_color_map, 
                                        clustering_results, 'kmeans', cluster_labels_3d, 
                                        f"{dataset_name} (Track-Level)", output_dir)
    
    # Create interactive 3D plots
    print("🌐 Creating interactive 3D plots...")
    create_interactive_3d_plots(X_umap_3d, sample_info, sample_color_map, 
                               cluster_labels_3d, optimal_clusters, silhouette_3d,
                               'kmeans', f"{dataset_name} (Track-Level)", output_dir)
    
    print("✅ All visualizations created successfully!")
    
    return {
        'results_df': results_df,
        'cluster_composition': cluster_composition,
        'roi_cluster_analysis': roi_cluster_analysis,
        'behavior_analysis': behavior_analysis,
        'hdbscan_results': hdbscan_results,
        'clustering_results': clustering_results,
        'silhouette_score': silhouette_3d,
        'calinski_score': calinski_3d,
        'n_clusters': optimal_clusters,
        'n_tracks': len(results_df),
        'n_samples': len(np.unique(sample_info))
    }

# NEW WORKFLOW: Convenience functions for data preparation
def prepare_pleural_data(sample_size=None, output_dir=r"C:\Users\20203080\OneDrive - TU Eindhoven\Documents\Uni\Thesis\Scripts\comparative_analysis"):
    """Prepare Pleural dataset for clustering experiments"""
    return load_and_prepare_track_data(
        analysis_folder=r"C:\Users\20203080\OneDrive - TU Eindhoven\Documents\Uni\Thesis\Results\Pleural Samples\data_analysis",
        dataset_name=f"Pleural{'_Sampled' if sample_size else ''}",
        sample_tracks_per_roi=sample_size,
        output_dir=output_dir
    )

def prepare_leukemia_data(sample_size=None, output_dir=r"C:\Users\20203080\OneDrive - TU Eindhoven\Documents\Uni\Thesis\Scripts\comparative_analysis"):
    """Prepare Leukemia dataset for clustering experiments"""
    return load_and_prepare_track_data(
        analysis_folder=r"C:\Users\20203080\OneDrive - TU Eindhoven\Documents\Uni\Thesis\Results\Leukemia_split",
        dataset_name=f"Leukemia{'_Sampled' if sample_size else ''}",
        sample_tracks_per_roi=sample_size,
        output_dir=output_dir
    )

def experiment_with_clustering(prepared_data_or_file, output_dir=r"C:\Users\20203080\OneDrive - TU Eindhoven\Documents\Uni\Thesis\Scripts\comparative_analysis", **kwargs):
    """
    Run clustering experiments on prepared data.
    
    Parameters:
    -----------
    prepared_data_or_file : dict or str
        Either prepared data dict or path to saved prepared data file
    output_dir : str
        Output directory for results
    **kwargs : additional arguments for analyze_clustering_on_prepared_data
    """
    
    if isinstance(prepared_data_or_file, str):
        # Load from file
        prepared_data = load_prepared_data(prepared_data_or_file)
        if prepared_data is None:
            return None
    else:
        # Use provided data
        prepared_data = prepared_data_or_file
    
    return analyze_clustering_on_prepared_data(prepared_data, output_dir, **kwargs)

# Convenience functions for running track-level analysis
def run_umap_clustering_pleural_tracks():
    """Run 3D UMAP clustering analysis on Pleural dataset (track-level)"""
    return analyze_umap_3d_clustering_tracks(
        analysis_folder=r"C:\Users\20203080\OneDrive - TU Eindhoven\Documents\Uni\Thesis\Results\Pleural Samples\data_analysis",
        output_dir=r"C:\Users\20203080\OneDrive - TU Eindhoven\Documents\Uni\Thesis\Scripts\comparative_analysis", 
        dataset_name="Pleural Tracks"
    )

def run_umap_clustering_leukemia_tracks():
    """Run 3D UMAP clustering analysis on Leukemia dataset (track-level)"""
    return analyze_umap_3d_clustering_tracks(
        analysis_folder=r"C:\Users\20203080\OneDrive - TU Eindhoven\Documents\Uni\Thesis\Results\Leukemia_split", 
        output_dir=r"C:\Users\20203080\OneDrive - TU Eindhoven\Documents\Uni\Thesis\Scripts\comparative_analysis",
        dataset_name="Leukemia Tracks"
    )

# Convenience functions for running SAMPLED track-level analysis (for testing)
def run_umap_clustering_pleural_tracks_sampled(sample_size=100):
    """Run 3D UMAP clustering analysis on Pleural dataset (track-level, sampled for testing)"""
    return analyze_umap_3d_clustering_tracks(
        analysis_folder=r"C:\Users\20203080\OneDrive - TU Eindhoven\Documents\Uni\Thesis\Results\Pleural_samples",
        output_dir=r"C:\Users\20203080\OneDrive - TU Eindhoven\Documents\Uni\Thesis\Scripts\comparative_analysis", 
        dataset_name=f"Pleural Tracks (Sample {sample_size})",
        sample_tracks_per_roi=sample_size
    )

def run_umap_clustering_leukemia_tracks_sampled(sample_size=100):
    """Run 3D UMAP clustering analysis on Leukemia dataset (track-level, sampled for testing)"""
    return analyze_umap_3d_clustering_tracks(
        analysis_folder=r"C:\Users\20203080\OneDrive - TU Eindhoven\Documents\Uni\Thesis\Results\Leukemia_split", 
        output_dir=r"C:\Users\20203080\OneDrive - TU Eindhoven\Documents\Uni\Thesis\Scripts\comparative_analysis",
        dataset_name=f"Leukemia Tracks (Sample {sample_size})",
        sample_tracks_per_roi=sample_size
    )

if __name__ == "__main__":
    print("3D UMAP Clustering Analysis")
    print("="*50)
    print("Choose analysis type:")
    print("\n--- ROI-LEVEL ANALYSIS (Statistical Aggregation) ---")
    print("1. Pleural Samples (ROI-level)")
    print("2. Leukemia (ROI-level)") 
    print("3. Leukemia Fast (ROI-level)")
    print("4. All datasets (ROI-level)")
    print("\n--- TRACK-LEVEL ANALYSIS (Individual Tracks) ---")
    print("5. Pleural Samples (Track-level - FULL)")
    print("6. Leukemia (Track-level - FULL)")
    print("7. Compare ROI vs Track Analysis")
    print("\n--- TRACK-LEVEL ANALYSIS (SAMPLED for Testing) ---")
    print("8. Pleural Samples (Track-level - Sample 100 per ROI)")
    print("9. Leukemia (Track-level - Sample 100 per ROI)")
    print("10. Pleural Samples (Track-level - Sample 50 per ROI)")
    print("11. Leukemia (Track-level - Sample 50 per ROI)")
    print("\n--- NEW: EFFICIENT CLUSTERING EXPERIMENTATION ---")
    print("12. Prepare Pleural data for clustering experiments (sampled)")
    print("13. Prepare Leukemia data for clustering experiments (sampled)")
    print("14. Prepare Pleural data for clustering experiments (full)")
    print("15. Prepare Leukemia data for clustering experiments (full)")
    print("16. Load prepared data and run clustering experiments")
    print("17. Quick clustering experiment on existing prepared data")
    print("\n--- NEW: ROI-LEVEL CLUSTERING (CELL TYPE IDENTIFICATION) ---")
    print("18. Analyze track behaviors in ROIs and cluster ROIs by behavior profiles")
    
    choice = input("\nEnter choice (1-18): ").strip()
    
    if choice == "1":
        results = run_umap_clustering_pleural_samples()
    elif choice == "2":
        results = run_umap_clustering_leukemia() 
    elif choice == "3":
        results = run_umap_clustering_leukemia_fast()
    elif choice == "4":
        print("\nRunning all ROI-level datasets...")
        print("\n" + "="*60)
        results1 = run_umap_clustering_pleural_samples()
        print("\n" + "="*60)
        results2 = run_umap_clustering_leukemia()
        print("\n" + "="*60)
        results3 = run_umap_clustering_leukemia_fast()
        
        print("\n" + "="*80)
        print("CROSS-DATASET SUMMARY (ROI-LEVEL)")
        print("="*80)
        
        if results1:
            print(f"\nPleural Samples:")
            print(f"  - Best method: {results1['best_method'].upper()}")
            print(f"  - Clusters: {results1['best_k']}")
            print(f"  - Silhouette: {results1['best_silhouette']:.3f}")
            print(f"  - Samples: {len(results1['unique_samples'])}")
            
        if results2:
            print(f"\nLeukemia:")
            print(f"  - Best method: {results2['best_method'].upper()}")
            print(f"  - Clusters: {results2['best_k']}")
            print(f"  - Silhouette: {results2['best_silhouette']:.3f}")
            print(f"  - Samples: {len(results2['unique_samples'])}")
            
        if results3:
            print(f"\nLeukemia Fast:")
            print(f"  - Best method: {results3['best_method'].upper()}")
            print(f"  - Clusters: {results3['best_k']}")
            print(f"  - Silhouette: {results3['best_silhouette']:.3f}")
            print(f"  - Samples: {len(results3['unique_samples'])}")
    
    elif choice == "5":
        print("\n🔬 Running TRACK-LEVEL analysis on Pleural Samples...")
        results = run_umap_clustering_pleural_tracks()
        if results:
            print(f"\n📊 TRACK-LEVEL RESULTS:")
            print(f"  - Total tracks analyzed: {results['n_tracks']}")
            print(f"  - Samples: {results['n_samples']}")
            print(f"  - Clusters: {results['n_clusters']}")
            print(f"  - Silhouette Score: {results['silhouette_score']:.4f}")
            print(f"  - Calinski Score: {results['calinski_score']:.2f}")
            
    elif choice == "6":
        print("\n🔬 Running TRACK-LEVEL analysis on Leukemia...")
        results = run_umap_clustering_leukemia_tracks()
        if results:
            print(f"\n📊 TRACK-LEVEL RESULTS:")
            print(f"  - Total tracks analyzed: {results['n_tracks']}")
            print(f"  - Samples: {results['n_samples']}")
            print(f"  - Clusters: {results['n_clusters']}")
            print(f"  - Silhouette Score: {results['silhouette_score']:.4f}")
            print(f"  - Calinski Score: {results['calinski_score']:.2f}")
            
    elif choice == "7":
        print("\n🔬 COMPARING ROI-LEVEL vs TRACK-LEVEL ANALYSIS...")
        print("\n" + "="*60)
        print("RUNNING ROI-LEVEL ANALYSIS (PLEURAL)...")
        roi_results = run_umap_clustering_pleural_samples()
        
        print("\n" + "="*60)
        print("RUNNING TRACK-LEVEL ANALYSIS (PLEURAL)...")
        track_results = run_umap_clustering_pleural_tracks()
        
        print("\n" + "="*80)
        print("COMPARISON SUMMARY")
        print("="*80)
        
        if roi_results and track_results:
            print(f"\nROI-LEVEL ANALYSIS:")
            print(f"  - Data points: {len(roi_results.get('unique_samples', []))} ROIs")
            print(f"  - Best clusters: {roi_results.get('best_k', 'N/A')}")
            print(f"  - Best silhouette: {roi_results.get('best_silhouette', 'N/A'):.4f}")
            
            print(f"\nTRACK-LEVEL ANALYSIS:")
            print(f"  - Data points: {track_results['n_tracks']} tracks")
            print(f"  - Clusters: {track_results['n_clusters']}")
            print(f"  - Silhouette: {track_results['silhouette_score']:.4f}")
            
            print(f"\n📈 INSIGHTS:")
            print(f"  - Track-level provides {track_results['n_tracks']//len(roi_results.get('unique_samples', [1]))}x more data points")
            print(f"  - Track-level captures individual variation within ROIs")
            print(f"  - ROI-level shows regional patterns and reduces noise")
    
    elif choice == "8":
        print("\n🎲 Running SAMPLED TRACK-LEVEL analysis on Pleural Samples (100 per ROI)...")
        results = run_umap_clustering_pleural_tracks_sampled(sample_size=100)
        if results:
            print(f"\n📊 SAMPLED TRACK-LEVEL RESULTS:")
            print(f"  - Total tracks analyzed: {results['n_tracks']}")
            print(f"  - Samples: {results['n_samples']}")
            print(f"  - Clusters: {results['n_clusters']}")
            print(f"  - Silhouette Score: {results['silhouette_score']:.4f}")
            print(f"  - Calinski Score: {results['calinski_score']:.2f}")
            
    elif choice == "9":
        print("\n🎲 Running SAMPLED TRACK-LEVEL analysis on Leukemia (100 per ROI)...")
        results = run_umap_clustering_leukemia_tracks_sampled(sample_size=100)
        if results:
            print(f"\n📊 SAMPLED TRACK-LEVEL RESULTS:")
            print(f"  - Total tracks analyzed: {results['n_tracks']}")
            print(f"  - Samples: {results['n_samples']}")
            print(f"  - Clusters: {results['n_clusters']}")
            print(f"  - Silhouette Score: {results['silhouette_score']:.4f}")
            print(f"  - Calinski Score: {results['calinski_score']:.2f}")
            
    elif choice == "10":
        print("\n🎲 Running SAMPLED TRACK-LEVEL analysis on Pleural Samples (50 per ROI)...")
        results = run_umap_clustering_pleural_tracks_sampled(sample_size=50)
        if results:
            print(f"\n📊 SAMPLED TRACK-LEVEL RESULTS:")
            print(f"  - Total tracks analyzed: {results['n_tracks']}")
            print(f"  - Samples: {results['n_samples']}")
            print(f"  - Clusters: {results['n_clusters']}")
            print(f"  - Silhouette Score: {results['silhouette_score']:.4f}")
            print(f"  - Calinski Score: {results['calinski_score']:.2f}")
            
    elif choice == "11":
        print("\n🎲 Running SAMPLED TRACK-LEVEL analysis on Leukemia (50 per ROI)...")
        results = run_umap_clustering_leukemia_tracks_sampled(sample_size=50)
        if results:
            print(f"\n📊 SAMPLED TRACK-LEVEL RESULTS:")
            print(f"  - Total tracks analyzed: {results['n_tracks']}")
            print(f"  - Samples: {results['n_samples']}")
            print(f"  - Clusters: {results['n_clusters']}")
            print(f"  - Silhouette Score: {results['silhouette_score']:.4f}")
            print(f"  - Calinski Score: {results['calinski_score']:.2f}")
    
    elif choice == "12":
        print("\n🔧 Preparing Pleural data for clustering experiments (sampled)...")
        prepared_data = prepare_pleural_data(sample_size=100)
        if prepared_data:
            print(f"\n✅ Data prepared successfully!")
            print(f"  - Dataset: {prepared_data['dataset_name']}")
            print(f"  - Tracks: {prepared_data['X_umap_3d'].shape[0]}")
            print(f"  - Features: {prepared_data['n_features']}")
            print(f"  - UMAP shape: {prepared_data['X_umap_3d'].shape}")
            print(f"\n💡 You can now run clustering experiments with option 16 or 17!")
    
    elif choice == "13":
        print("\n🔧 Preparing Leukemia data for clustering experiments (sampled)...")
        prepared_data = prepare_leukemia_data(sample_size=100)
        if prepared_data:
            print(f"\n✅ Data prepared successfully!")
            print(f"  - Dataset: {prepared_data['dataset_name']}")
            print(f"  - Tracks: {prepared_data['X_umap_3d'].shape[0]}")
            print(f"  - Features: {prepared_data['n_features']}")
            print(f"  - UMAP shape: {prepared_data['X_umap_3d'].shape}")
            print(f"\n💡 You can now run clustering experiments with option 16 or 17!")
    
    elif choice == "14":
        print("\n🔧 Preparing Pleural data for clustering experiments (full dataset)...")
        prepared_data = prepare_pleural_data()
        if prepared_data:
            print(f"\n✅ Data prepared successfully!")
            print(f"  - Dataset: {prepared_data['dataset_name']}")
            print(f"  - Tracks: {prepared_data['X_umap_3d'].shape[0]}")
            print(f"  - Features: {prepared_data['n_features']}")
            print(f"  - UMAP shape: {prepared_data['X_umap_3d'].shape}")
            print(f"\n💡 You can now run clustering experiments with option 16 or 17!")
    
    elif choice == "15":
        print("\n🔧 Preparing Leukemia data for clustering experiments (full dataset)...")
        prepared_data = prepare_leukemia_data()
        if prepared_data:
            print(f"\n✅ Data prepared successfully!")
            print(f"  - Dataset: {prepared_data['dataset_name']}")
            print(f"  - Tracks: {prepared_data['X_umap_3d'].shape[0]}")
            print(f"  - Features: {prepared_data['n_features']}")
            print(f"  - UMAP shape: {prepared_data['X_umap_3d'].shape}")
            print(f"\n💡 You can now run clustering experiments with option 16 or 17!")
    
    elif choice == "16":
        print("\n🧪 Load prepared data and run clustering experiments...")
        
        # List available prepared data files
        output_dir = r"C:\Users\20203080\OneDrive - TU Eindhoven\Documents\Uni\Thesis\Scripts\comparative_analysis"
        import glob
        prepared_files = glob.glob(os.path.join(output_dir, "*_prepared_data.pkl"))
        
        if not prepared_files:
            print("❌ No prepared data files found!")
            print(f"   Please run options 12-15 first to prepare data.")
        else:
            print("Available prepared data files:")
            for i, file in enumerate(prepared_files, 1):
                filename = os.path.basename(file)
                print(f"  {i}. {filename}")
            
            try:
                file_choice = int(input(f"\nSelect file (1-{len(prepared_files)}): "))
                if 1 <= file_choice <= len(prepared_files):
                    selected_file = prepared_files[file_choice - 1]
                    
                    print(f"\n🔬 Running clustering experiments on {os.path.basename(selected_file)}...")
                    
                    # Run with default settings
                    results = experiment_with_clustering(
                        selected_file,
                        clustering_methods=['kmeans', 'hdbscan'],
                        run_behavior_analysis=True,
                        create_visualizations=True
                    )
                    
                    if results:
                        print(f"\n📊 CLUSTERING EXPERIMENT RESULTS:")
                        print(f"  - Best method: {results['best_method'].upper()}")
                        print(f"  - Best silhouette: {results['best_silhouette']:.4f}")
                        print(f"  - Total tracks: {results['X_umap_3d'].shape[0]}")
                        if results['behavior_analysis']:
                            print(f"  - Behavior analysis completed ✅")
                        print(f"  - Visualizations created ✅")
                else:
                    print("Invalid selection.")
            except ValueError:
                print("Invalid input. Please enter a number.")
    
    elif choice == "17":
        print("\n⚡ Quick clustering experiment...")
        print("This will run a quick clustering experiment on the most recent prepared data.")
        
        output_dir = r"C:\Users\20203080\OneDrive - TU Eindhoven\Documents\Uni\Thesis\Scripts\comparative_analysis"
        import glob
        prepared_files = glob.glob(os.path.join(output_dir, "*_prepared_data.pkl"))
        
        if not prepared_files:
            print("❌ No prepared data files found!")
            print("   Please run options 12-15 first to prepare data.")
        else:
            # Use most recent file
            most_recent = max(prepared_files, key=os.path.getmtime)
            print(f"📁 Using: {os.path.basename(most_recent)}")
            
            # Quick experiment with custom parameters
            print("\n🧪 Running quick experiment with custom HDBSCAN parameters...")
            
            # Try different HDBSCAN parameters
            hdbscan_params = {
                'min_cluster_size': 10,
                'min_samples': 5,
                'cluster_selection_epsilon': 0.1,
                'algorithm': 'auto',
                'metric': 'euclidean'
            }
            
            results = experiment_with_clustering(
                most_recent,
                clustering_methods=['hdbscan'],
                hdbscan_params=hdbscan_params,
                run_behavior_analysis=True,
                create_visualizations=False  # Skip viz for speed
            )
            
            if results:
                print(f"\n📊 QUICK EXPERIMENT RESULTS:")
                print(f"  - HDBSCAN clusters: {results['clustering_results']['hdbscan']['n_clusters']}")
                print(f"  - Noise points: {results['clustering_results']['hdbscan']['n_noise']}")
                print(f"  - Silhouette: {results['clustering_results']['hdbscan']['silhouette']:.4f}")
                if results['behavior_analysis']:
                    print(f"  - Behavior analysis completed ✅")
            
    elif choice == "18":
        print("\n🧬 ROI-LEVEL CLUSTERING FOR CELL TYPE IDENTIFICATION")
        print("="*60)
        
        dataset_choice = input("Select dataset (pleural/leukemia): ").strip().lower()
        
        if dataset_choice not in ['pleural', 'p', 'leukemia', 'l']:
            print("Invalid dataset choice. Please choose 'pleural' or 'leukemia'.")
        else:
            # Ask if they want to use existing prepared data
            use_existing = input("Use existing prepared data if available? (y/n): ").strip().lower()
            use_existing_data = use_existing in ['y', 'yes', '']
            
            # Run the complete analysis
            results = run_roi_level_clustering_from_file_or_data(
                dataset_choice, 
                use_existing_data=use_existing_data
            )
            
            if results:
                print("\n🎉 Analysis completed successfully!")
            else:
                print("\n❌ Analysis failed. Please check the error messages above.")
    
    else:
        print("Invalid choice. Running Pleural Samples (ROI-level) as default...")
        results = run_umap_clustering_pleural_samples()
    
    print("\n🎉 Analysis complete!")
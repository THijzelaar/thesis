#!/usr/bin/env python3
"""
Cluster Tracks and Cells Analysis Script

This script performs two-level clustering analysis:
1. First Level: Cluster tracks within individual cells/ROIs based on their feature metrics
2. Second Level: Aggregate metrics per cell/ROI and cluster cells within patients

Features:
- Load track metrics from CSV files
- Cluster tracks within each ROI using multiple clustering algorithms
- Calculate mean, median, std statistics per ROI
- Cluster ROIs/cells within each patient
- Generate comprehensive visualizations and reports
- Export results for further analysis

Usage:
    python cluster_tracks_and_cells.py
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from utils import setup_plot_style
setup_plot_style('paper')
import seaborn as sns
import itertools
from pathlib import Path
from sklearn.cluster import DBSCAN, HDBSCAN, KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA, FastICA, KernelPCA
from sklearn.metrics import silhouette_score, calinski_harabasz_score, davies_bouldin_score
from sklearn.linear_model import LinearRegression
from sklearn.manifold import TSNE
from sklearn.ensemble import IsolationForest
from scipy.stats import pearsonr
import umap
import warnings
from tqdm import tqdm
from thesis.utils.visualization import setup_plot_style, FONT_SIZES
warnings.filterwarnings('ignore')

# Set plotting style
setup_plot_style('paper')
sns.set_palette("husl")

# Feature names mapping for clearer plot labels
def get_feature_display_names():
    """
    Returns mapping from feature column indices to clear display names.
    The fp_names correspond to mean, median, and std metrics in order.
    """
    fp_names = np.array(['Alpha', 'D', 'extra', 'pval', 'Efficiency', 'logEfficiency', 'FractalDim', 
                        'Gaussianity', 'Kurtosis', 'MSDratio', 
                        'Trappedness', 't0', 't1', 't2', 't3', 'lifetime', 
                        'avgSL', 'avgMSD', 'AvgDP', 'corrDP',
                        'signDP', 'minSL', 'maxSL',
                        'BroadnessSL', 'CoV', 'FractionSlow', 
                        'FractionFast', 'Volume', 'perc_ND', 'perc_DM', 
                        'perc_CD', 'perc_SD', 'num_changepoints', 'inst_msd_D',
                        'meanSequence', 'medianSequence', 'maxSequence', 
                        'minSequence', 'stdSequence', 'simSeq'])
    
    # Create expanded names for mean, median, std metrics
    expanded_names = []
    for name in fp_names:
        expanded_names.extend([f"{name}_mean", f"{name}_median", f"{name}_std"])
    
    return expanded_names

def map_feature_names_to_display_names(feature_cols):
    """
    Maps feature column names to clearer display names for plots.
    
    Args:
        feature_cols: List of feature column names from the dataframe
        
    Returns:
        List of clearer display names matching the feature_cols order
    """
    display_names = get_feature_display_names()
    
    # If the number of features matches our expected pattern, use the mapping
    if len(feature_cols) == len(display_names):
        return display_names
    
    # Otherwise, try to match by pattern
    mapped_names = []
    for col in feature_cols:
        # Look for exact matches first (case-insensitive)
        found_match = False
        col_normalized = col.lower().replace('_', '').replace('-', '')
        
        for display_name in display_names:
            display_normalized = display_name.lower().replace('_', '').replace('-', '')
            # Check for exact match
            if col_normalized == display_normalized:
                mapped_names.append(display_name)
                found_match = True
                break
        
        if not found_match:
            # Try partial matching - check if column base name matches display name base
            col_base = col.split('_')[0].lower()  # Get base name before first underscore
            for display_name in display_names:
                display_base = display_name.split('_')[0].lower()
                if col_base == display_base:
                    mapped_names.append(display_name)
                    found_match = True
                    break
        
        if not found_match:
            # Clean up the original column name for better display
            clean_name = col.replace('_', ' ').title()
            mapped_names.append(clean_name)
    
    return mapped_names

def detect_roi_outliers(X_data, roi_names, contamination=0.1, random_state=42, output_dir=None):
    """
    Detect outlier ROIs using Isolation Forest.
    
    Parameters:
    -----------
    X_data : np.ndarray
        Feature matrix for ROIs
    roi_names : list or np.ndarray
        Names/identifiers for each ROI
    contamination : float, default=0.1
        The proportion of outliers in the data set (between 0 and 0.5)
    random_state : int, default=42
        Random state for reproducibility
    output_dir : Path or str, optional
        Directory to save outlier analysis plots
        
    Returns:
    --------
    dict : Dictionary containing outlier information
        - 'outlier_mask': boolean array indicating outliers
        - 'outlier_scores': anomaly scores for each ROI
        - 'outlier_rois': list of outlier ROI names
        - 'normal_rois': list of normal ROI names
        - 'outlier_indices': indices of outlier ROIs
        - 'normal_indices': indices of normal ROIs
    """
    from sklearn.ensemble import IsolationForest
    import matplotlib.pyplot as plt
from utils import setup_plot_style
setup_plot_style('paper')
    import seaborn as sns
    import numpy as np
    import pandas as pd
    from pathlib import Path
    
    print(f"  Detecting outliers using Isolation Forest (contamination={contamination})...")
    
    # Initialize Isolation Forest
    iso_forest = IsolationForest(
        contamination=contamination,
        random_state=random_state,
        n_estimators=100
    )
    
    # Fit and predict outliers (-1 for outliers, 1 for normal)
    outlier_predictions = iso_forest.fit_predict(X_data)
    
    # Get anomaly scores (lower scores = more anomalous)
    anomaly_scores = iso_forest.decision_function(X_data)
    
    # Create boolean mask for outliers
    outlier_mask = outlier_predictions == -1
    
    # Extract outlier and normal ROI information
    outlier_indices = np.where(outlier_mask)[0]
    normal_indices = np.where(~outlier_mask)[0]
    
    outlier_rois = [roi_names[i] for i in outlier_indices]
    normal_rois = [roi_names[i] for i in normal_indices]
    
    n_outliers = len(outlier_rois)
    n_normal = len(normal_rois)
    
    print(f"    Found {n_outliers} outlier ROIs ({n_outliers/len(roi_names)*100:.1f}%)")
    print(f"    Normal ROIs: {n_normal} ({n_normal/len(roi_names)*100:.1f}%)")
    
    if n_outliers > 0:
        print(f"    Outlier ROIs: {outlier_rois}")
        print(f"    Anomaly score range: {anomaly_scores.min():.3f} to {anomaly_scores.max():.3f}")
        print(f"    Outlier score threshold: {anomaly_scores[outlier_mask].max():.3f}")
    
    # Create visualization if output directory is provided
    if output_dir is not None:
        try:
            output_path = Path(output_dir)
            output_path.mkdir(parents=True, exist_ok=True)
            
            # Plot 1: Anomaly scores distribution
            plt.figure(figsize=(12, 5))
            
            plt.subplot(1, 2, 1)
            plt.hist(anomaly_scores, bins=20, alpha=0.7, color='blue', edgecolor='black')
            plt.axvline(anomaly_scores[outlier_mask].max() if n_outliers > 0 else anomaly_scores.min(), 
                       color='red', linestyle='--', linewidth=2, label='Outlier Threshold')
            plt.xlabel('Anomaly Score')
            plt.ylabel('Frequency')
            plt.title('Distribution of Anomaly Scores')
            plt.legend()
            plt.grid(True, alpha=0.3)
            
            # Plot 2: ROI anomaly scores (sorted)
            plt.subplot(1, 2, 2)
            sorted_indices = np.argsort(anomaly_scores)
            sorted_scores = anomaly_scores[sorted_indices]
            colors = ['red' if outlier_mask[i] else 'blue' for i in sorted_indices]
            
            plt.scatter(range(len(sorted_scores)), sorted_scores, c=colors, alpha=0.7)
            plt.axhline(anomaly_scores[outlier_mask].max() if n_outliers > 0 else anomaly_scores.min(), 
                       color='red', linestyle='--', linewidth=2, label='Outlier Threshold')
            plt.xlabel('ROI Index (sorted by score)')
            plt.ylabel('Anomaly Score')
            plt.title('ROI Anomaly Scores (Red = Outliers)')
            plt.legend()
            plt.grid(True, alpha=0.3)
            
            plt.tight_layout()
            plt.savefig(output_path / "roi_outlier_detection_analysis.png", dpi=300, bbox_inches='tight')
            plt.close()
            
            # Save outlier information to CSV
            outlier_df = pd.DataFrame({
                'roi_name': roi_names,
                'anomaly_score': anomaly_scores,
                'is_outlier': outlier_mask,
                'outlier_prediction': outlier_predictions
            })
            outlier_df = outlier_df.sort_values('anomaly_score')
            outlier_df.to_csv(output_path / "roi_outlier_analysis.csv", index=False)
            
            print(f"    Outlier analysis saved to: {output_path}")
            
        except Exception as e:
            print(f"    Warning: Could not save outlier analysis plots: {e}")
    
    return {
        'outlier_mask': outlier_mask,
        'outlier_scores': anomaly_scores,
        'outlier_rois': outlier_rois,
        'normal_rois': normal_rois,
        'outlier_indices': outlier_indices,
        'normal_indices': normal_indices,
        'n_outliers': n_outliers,
        'n_normal': n_normal,
        'contamination': contamination
    }

def run_statistical_roi_clustering():
    """
    Direct ROI clustering from all_tracks_features.csv files in the Analysis folder.
    Finds all CSV files, calculates mean/std/median, and clusters ROIs per sample and combined.
    NO dependency on previous clustering results.
    """
    # Configuration - Direct path to data_analysis folder
    ANALYSIS_FOLDER = r"C:\Users\20203080\OneDrive - TU Eindhoven\Documents\Uni\Thesis\Results\Pleural Samples\data_analysis"
    OUTPUT_FOLDER = r"C:\Users\20203080\OneDrive - TU Eindhoven\Documents\Uni\Thesis\Results\Pleural Samples\Direct_ROI_Clustering"
    
    return run_statistical_roi_clustering_dataset(ANALYSIS_FOLDER, OUTPUT_FOLDER, "Pleural Samples")


def run_statistical_roi_clustering_leukemia():
    """
    Direct ROI clustering for Leukemia dataset.
    """
    ANALYSIS_FOLDER = r"C:\Users\20203080\OneDrive - TU Eindhoven\Documents\Uni\Thesis\Results\Leukemia_split"
    OUTPUT_FOLDER = r"C:\Users\20203080\OneDrive - TU Eindhoven\Documents\Uni\Thesis\Results\Leukemia_split\Direct_ROI_Clustering"
    
    return run_statistical_roi_clustering_dataset(ANALYSIS_FOLDER, OUTPUT_FOLDER, "Leukemia split")



def run_statistical_roi_clustering_leukemia_fast():
    """
    Direct ROI clustering for Leukemia dataset.
    """
    ANALYSIS_FOLDER = r"C:\Users\20203080\OneDrive - TU Eindhoven\Documents\Uni\Thesis\Results\Leukemia_split_fast_mode"
    OUTPUT_FOLDER = r"C:\Users\20203080\OneDrive - TU Eindhoven\Documents\Uni\Thesis\Results\Leukemia_split_fast_mode\Direct_ROI_Clustering"
    
    return run_statistical_roi_clustering_dataset(ANALYSIS_FOLDER, OUTPUT_FOLDER, "Leukemia split fast")


def run_statistical_roi_clustering_dataset(analysis_folder, output_folder, dataset_name):
    """
    Generic direct ROI clustering function that works with any dataset.
    Finds all CSV files, calculates mean/std/median, and clusters ROIs per sample and combined.
    NO dependency on previous clustering results.
    """
    # Configuration
    ANALYSIS_FOLDER = analysis_folder
    OUTPUT_FOLDER = output_folder
    
    print("="*80)
    print(f"DIRECT ROI CLUSTERING FROM ANALYSIS FOLDER - {dataset_name}")
    print("="*80)
    print(f"Analysis folder: {ANALYSIS_FOLDER}")
    print(f"Output folder: {OUTPUT_FOLDER}")
    print("Searching for all_tracks_features.csv files...")
    
    # Create output folder
    Path(OUTPUT_FOLDER).mkdir(parents=True, exist_ok=True)
    
    # Find all CSV files with the pattern
    analysis_path = Path(ANALYSIS_FOLDER)
    if not analysis_path.exists():
        print(f"ERROR: Analysis folder does not exist: {ANALYSIS_FOLDER}")
        return False
    
    # Search for all all_tracks_features.csv files
    csv_files = list(analysis_path.glob("**/*all_tracks_features*.csv"))
    
    if not csv_files:
        print("No all_tracks_features.csv files found in the Analysis folder!")
        return False
    
    print(f"Found {len(csv_files)} CSV files:")
    for csv_file in csv_files:
        print(f"  - {csv_file.relative_to(analysis_path)}")
    
    # Group files by sample (based on folder structure)
    sample_roi_data = {}
    all_roi_data = []  # For combined clustering

    for csv_file in csv_files:
        try:
            # Extract sample name from path
            relative_path = csv_file.relative_to(analysis_path)
            sample_name = relative_path.parts[0]  # First folder level
            
            # Extract ROI name from filename
            roi_name = csv_file.stem.replace('_all_tracks_features', '').replace('all_tracks_features', '')
            if not roi_name:
                roi_name = f"ROI_{csv_file.stem}"
            # Skip specific samples if needed
            if "patient 1a" in sample_name.lower():
                continue
            # Load and process the CSV
            print(f"\nProcessing {sample_name}/{roi_name}...")
            roi_data = pd.read_csv(csv_file)
            
            #if len(roi_data) <= 10:
                #print(f"  Skipping: insufficient data")
                #continue
            
            print(f"  Loaded: {len(roi_data)} tracks, {roi_data.shape[1]} features")
            
            # Calculate statistics for each numerical column
            roi_stats = {'sample': sample_name, 'roi_name': roi_name}
            
            for col in roi_data.columns:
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
    
    # Run clustering
    try:
        # Toggle to skip individual clustering (set to True to only do combined clustering)
        SKIP_INDIVIDUAL_CLUSTERING = True  # Change to False if you want individual clustering too
        
        results = cluster_rois_direct(sample_roi_data, all_roi_data, OUTPUT_FOLDER, skip_individual=SKIP_INDIVIDUAL_CLUSTERING)
        
        print("\n" + "="*80)
        print("DIRECT ROI CLUSTERING COMPLETED!")
        print("="*80)
        print(f"Results saved to: {OUTPUT_FOLDER}")
        print(f"Processed {len(sample_roi_data)} samples with {len(all_roi_data)} total ROIs")
        
        return True
        
    except Exception as e:
        print(f"Error during clustering: {e}")
        import traceback
        traceback.print_exc()
        return False


def calculate_piecewise_elbow_standalone(X_scaled, max_k=10, min_k=2, plots_dir=None, dataset_name="", use_minibatch=False, batch_size=None):
    """
    Standalone piecewise elbow method for cluster_rois_direct function.
    Find optimal K using piecewise linear regression on the elbow curve.
    Also calculates and plots silhouette scores for each K.
    
    Parameters:
    -----------
    X_scaled : np.ndarray
        Scaled feature data for clustering
    max_k : int
        Maximum number of clusters to test
    min_k : int
        Minimum number of clusters to test
    plots_dir : Path or None
        Directory to save plot (if None, display only)
    dataset_name : str
        Name for the dataset (used in plot title)
    use_minibatch : bool
        Whether to use Mini-Batch KMeans for large datasets
    batch_size : int or None
        Batch size for Mini-Batch KMeans (auto-calculated if None)
        
    Returns:
    --------
    dict : Dictionary containing optimal_k, k_values, inertia_values, silhouette_values
    """
    from sklearn.cluster import KMeans, MiniBatchKMeans
    from sklearn.linear_model import LinearRegression
    from sklearn.metrics import silhouette_score
    import matplotlib.pyplot as plt
from utils import setup_plot_style
setup_plot_style('paper')
    import numpy as np
    
    n_samples = len(X_scaled)
    max_reasonable_k = min(max_k, n_samples - 1)  # Can't have more clusters than samples-1
    
    if max_reasonable_k < min_k:
        return {'optimal_k': min_k, 'k_values': [min_k], 'inertia_values': [0], 'silhouette_values': [np.nan]}
    
    algorithm_name = "Mini-Batch KMeans" if use_minibatch else "KMeans"
    print(f"      Computing piecewise elbow method for K={min_k} to K={max_reasonable_k} using {algorithm_name}...")
    
    if use_minibatch and batch_size is None:
        batch_size = min(1000, max(100, n_samples // 10))
        print(f"      Using batch size: {batch_size}")
    
    # Step 1: Compute inertia and silhouette values
    Ks = np.arange(min_k, max_reasonable_k + 1)
    inertia = []
    silhouette_scores = []
    
    for k in Ks:
        try:
            # Always use full KMeans for better clustering quality
            km = KMeans(n_clusters=k, random_state=42, n_init=25, max_iter=300)
            
            labels = km.fit_predict(X_scaled)
            inertia.append(km.inertia_)
            
            # Calculate silhouette score
            if k > 1 and len(set(labels)) > 1:
                sil_score = silhouette_score(X_scaled, labels)
                silhouette_scores.append(sil_score)
            else:
                silhouette_scores.append(np.nan)
        except Exception as e:
            print(f"        Warning: Failed to compute K={k}: {e}")
            inertia.append(np.nan)
            silhouette_scores.append(np.nan)
    
    inertia = np.array(inertia)
    silhouette_scores = np.array(silhouette_scores)
    
    # Remove any NaN values for elbow calculation
    valid_mask = ~np.isnan(inertia)
    Ks_valid = Ks[valid_mask]
    inertia_valid = inertia[valid_mask]
    
    if len(Ks_valid) < 4:  # Need at least 4 points for piecewise regression
        elbow_k = Ks_valid[len(Ks_valid)//2] if len(Ks_valid) > 0 else min_k
        print(f"        Not enough points for piecewise regression, using middle value: {elbow_k}")
        return {
            'optimal_k_elbow': elbow_k, 
            'optimal_k_silhouette': Ks[np.nanargmax(silhouette_scores)] if np.any(~np.isnan(silhouette_scores)) else elbow_k,
            'k_values': Ks.tolist(), 
            'inertia_values': inertia.tolist(),
            'silhouette_values': silhouette_scores.tolist()
        }

    best_split = None
    best_error = float("inf")
    best_models = None

    # Step 2: Test every possible split for piecewise linear regression
    for split in range(1, len(Ks_valid) - 1):
        # Fit line on first segment
        X1, y1 = Ks_valid[:split+1].reshape(-1, 1), inertia_valid[:split+1]
        m1 = LinearRegression().fit(X1, y1)
        y1_pred = m1.predict(X1)

        # Fit line on second segment  
        X2, y2 = Ks_valid[split:].reshape(-1, 1), inertia_valid[split:]
        m2 = LinearRegression().fit(X2, y2)
        y2_pred = m2.predict(X2)

        # Compute total error
        error = np.sum((y1 - y1_pred) ** 2) + np.sum((y2 - y2_pred) ** 2)

        if error < best_error:
            best_error = error
            best_split = split
            best_models = (m1, m2)

    # Step 3: Compute intersection point (elbow)
    elbow_k = min_k
    if best_models is not None:
        m1, m2 = best_models
        a1, b1 = m1.coef_[0], m1.intercept_
        a2, b2 = m2.coef_[0], m2.intercept_

        # Solve a1*x+b1 = a2*x+b2 for intersection
        if abs(a1 - a2) > 1e-10:  # Avoid division by zero
            elbow_x = (b2 - b1) / (a1 - a2)
            elbow_k = int(round(elbow_x))
        else:
            elbow_k = Ks_valid[best_split]

        # Ensure it's in valid range
        elbow_k = max(min_k, min(max_reasonable_k, elbow_k))
    
    # Find optimal K based on silhouette score
    optimal_k_silhouette = min_k
    if np.any(~np.isnan(silhouette_scores)):
        best_silhouette_idx = np.nanargmax(silhouette_scores)
        optimal_k_silhouette = Ks[best_silhouette_idx]
        best_silhouette_score = silhouette_scores[best_silhouette_idx]
        print(f"        Best silhouette score: {best_silhouette_score:.3f} at K={optimal_k_silhouette}")
    
    print(f"        Piecewise elbow method found optimal K={elbow_k}")
    
    # Step 4: Create visualization
    plot_piecewise_elbow_and_silhouette_standalone(Ks, inertia, silhouette_scores, Ks_valid, inertia_valid, best_split, 
                                   best_models, elbow_k, optimal_k_silhouette, plots_dir, dataset_name)

    return {
        'optimal_k_elbow': elbow_k,
        'optimal_k_silhouette': optimal_k_silhouette,
        'k_values': Ks.tolist(),
        'inertia_values': inertia.tolist(),
        'silhouette_values': silhouette_scores.tolist(),
        'method': 'piecewise_elbow_with_silhouette'
    }


def calculate_piecewise_elbow_standalone_parallel(X_scaled, max_k=10, min_k=2, plots_dir=None, dataset_name="", use_minibatch=False, n_jobs=1):
    """
    Parallel version of the piecewise elbow method using multiple CPU cores and optionally Mini-Batch KMeans.
    """
    from sklearn.cluster import KMeans, MiniBatchKMeans
    from sklearn.linear_model import LinearRegression
    from sklearn.metrics import silhouette_score
    from concurrent.futures import ProcessPoolExecutor, as_completed
    import matplotlib.pyplot as plt
from utils import setup_plot_style
setup_plot_style('paper')
    import numpy as np
    
    n_samples = len(X_scaled)
    max_reasonable_k = min(max_k, n_samples - 1)
    
    if max_reasonable_k < min_k:
        return {'optimal_k': min_k, 'k_values': [min_k], 'inertia_values': [0], 'silhouette_values': [np.nan]}
    
    print(f"      Computing parallel piecewise elbow method for K={min_k} to K={max_reasonable_k}...")
    print(f"      Using {'Mini-Batch KMeans' if use_minibatch else 'KMeans'} with {n_jobs} parallel processes...")
    
    Ks = np.arange(min_k, max_reasonable_k + 1)
    
    def compute_kmeans_metrics(k):
        """Helper function for parallel computation"""
        try:
            # Always use full KMeans for better clustering quality
            km = KMeans(n_clusters=k, random_state=42, n_init=25, max_iter=300, n_jobs=1)
            
            labels = km.fit_predict(X_scaled)
            inertia = km.inertia_
            
            # Calculate silhouette score
            if k > 1 and len(set(labels)) > 1:
                sil_score = silhouette_score(X_scaled, labels)
            else:
                sil_score = np.nan
            
            return k, inertia, sil_score
        except Exception as e:
            print(f"        Warning: Failed to compute K={k}: {e}")
            return k, np.nan, np.nan
    
    # Compute metrics in parallel
    results = []
    if n_jobs > 1:
        with ProcessPoolExecutor(max_workers=n_jobs) as executor:
            future_to_k = {executor.submit(compute_kmeans_metrics, k): k for k in Ks}
            
            for future in as_completed(future_to_k):
                k, inertia, sil_score = future.result()
                results.append((k, inertia, sil_score))
    else:
        # Sequential computation if n_jobs=1
        for k in Ks:
            results.append(compute_kmeans_metrics(k))
    
    # Sort results by k
    results.sort(key=lambda x: x[0])
    
    # Extract arrays
    inertia = np.array([r[1] for r in results])
    silhouette_scores = np.array([r[2] for r in results])
    
    # Remove any NaN values for elbow calculation
    valid_mask = ~np.isnan(inertia)
    Ks_valid = Ks[valid_mask]
    inertia_valid = inertia[valid_mask]
    
    if len(Ks_valid) < 4:
        elbow_k = Ks_valid[len(Ks_valid)//2] if len(Ks_valid) > 0 else min_k
        print(f"        Not enough points for piecewise regression, using middle value: {elbow_k}")
        return {
            'optimal_k_elbow': elbow_k, 
            'optimal_k_silhouette': Ks[np.nanargmax(silhouette_scores)] if np.any(~np.isnan(silhouette_scores)) else elbow_k,
            'k_values': Ks.tolist(), 
            'inertia_values': inertia.tolist(),
            'silhouette_values': silhouette_scores.tolist()
        }

    # Find best piecewise fit (same as original)
    best_split = None
    best_error = float("inf")
    best_models = None

    for split in range(1, len(Ks_valid) - 1):
        X1, y1 = Ks_valid[:split+1].reshape(-1, 1), inertia_valid[:split+1]
        m1 = LinearRegression().fit(X1, y1)
        y1_pred = m1.predict(X1)

        X2, y2 = Ks_valid[split:].reshape(-1, 1), inertia_valid[split:]
        m2 = LinearRegression().fit(X2, y2)
        y2_pred = m2.predict(X2)

        error = np.sum((y1 - y1_pred) ** 2) + np.sum((y2 - y2_pred) ** 2)

        if error < best_error:
            best_error = error
            best_split = split
            best_models = (m1, m2)

    # Compute intersection point (elbow)
    elbow_k = min_k
    if best_models is not None:
        m1, m2 = best_models
        a1, b1 = m1.coef_[0], m1.intercept_
        a2, b2 = m2.coef_[0], m2.intercept_

        if abs(a1 - a2) > 1e-10:
            elbow_x = (b2 - b1) / (a1 - a2)
            elbow_k = int(round(elbow_x))
        else:
            elbow_k = Ks_valid[best_split]

        elbow_k = max(min_k, min(max_reasonable_k, elbow_k))
    
    # Find optimal K based on silhouette score
    optimal_k_silhouette = min_k
    if np.any(~np.isnan(silhouette_scores)):
        best_silhouette_idx = np.nanargmax(silhouette_scores)
        optimal_k_silhouette = Ks[best_silhouette_idx]
        best_silhouette_score = silhouette_scores[best_silhouette_idx]
        print(f"        Best silhouette score: {best_silhouette_score:.3f} at K={optimal_k_silhouette}")
    
    print(f"        Parallel piecewise elbow method found optimal K={elbow_k}")
    
    # Create visualization (same as original)
    if plots_dir is not None:
        plot_piecewise_elbow_and_silhouette_standalone(Ks, inertia, silhouette_scores, Ks_valid, inertia_valid, best_split, 
                                       best_models, elbow_k, optimal_k_silhouette, plots_dir, dataset_name)

    return {
        'optimal_k_elbow': elbow_k,
        'optimal_k_silhouette': optimal_k_silhouette,
        'k_values': Ks.tolist(),
        'inertia_values': inertia.tolist(),
        'silhouette_values': silhouette_scores.tolist(),
        'method': 'parallel_piecewise_elbow_with_silhouette'
    }


def plot_piecewise_elbow_and_silhouette_standalone(Ks, inertia, silhouette_scores, Ks_valid, inertia_valid, best_split, 
                                   best_models, elbow_k, optimal_k_silhouette, plots_dir, dataset_name):
    """
    Plot both the elbow curve and silhouette scores with piecewise linear regression lines.
    """
    import matplotlib.pyplot as plt
from utils import setup_plot_style
setup_plot_style('paper')
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))
    
    # Plot 1: Elbow curve
    ax1.plot(Ks, inertia, 'bo-', label='Inertia', markersize=8, linewidth=2)
    
    if best_models is not None and best_split is not None:
        m1, m2 = best_models
        
        # Plot first line segment
        X1 = Ks_valid[:best_split+1].reshape(-1, 1)
        y1_pred = m1.predict(X1)
        ax1.plot(Ks_valid[:best_split+1], y1_pred, 'r-', linewidth=3, label='Line 1 (steep decline)', alpha=0.8)
        
        # Plot second line segment
        X2 = Ks_valid[best_split:].reshape(-1, 1)
        y2_pred = m2.predict(X2)
        ax1.plot(Ks_valid[best_split:], y2_pred, 'g-', linewidth=3, label='Line 2 (gradual decline)', alpha=0.8)
    
    # Mark the elbow point
    ax1.axvline(x=elbow_k, color='orange', linestyle='--', linewidth=3, label=f'Elbow K={elbow_k}')
    
    ax1.set_xlabel('Number of clusters K', fontsize=FONT_SIZES['label'])
    ax1.set_ylabel('Inertia (WCSS)', fontsize=FONT_SIZES['label'])
    ax1.set_title(f'Piecewise Elbow Method - {dataset_name}', fontsize=FONT_SIZES['subtitle'], fontweight='bold')
    ax1.legend(fontsize=FONT_SIZES['label'])
    ax1.grid(True, alpha=0.3)
    
    # Plot 2: Silhouette scores
    # Filter out NaN values for plotting
    valid_silhouette_mask = ~np.isnan(silhouette_scores)
    Ks_silhouette = Ks[valid_silhouette_mask]
    silhouette_valid = silhouette_scores[valid_silhouette_mask]
    
    if len(Ks_silhouette) > 0:
        ax2.plot(Ks_silhouette, silhouette_valid, 'go-', label='Silhouette Score', markersize=8, linewidth=2)
        
        # Mark the best silhouette point
        if optimal_k_silhouette in Ks:
            best_silhouette_score = silhouette_scores[Ks == optimal_k_silhouette][0]
            if not np.isnan(best_silhouette_score):
                ax2.axvline(x=optimal_k_silhouette, color='red', linestyle='--', linewidth=3, 
                           label=f'Best Silhouette K={optimal_k_silhouette}')
                ax2.plot(optimal_k_silhouette, best_silhouette_score, 'r*', markersize=15, 
                        label=f'Score={best_silhouette_score:.3f}')
    
    ax2.set_xlabel('Number of clusters K', fontsize=FONT_SIZES['label'])
    ax2.set_ylabel('Silhouette Score', fontsize=FONT_SIZES['label'])
    ax2.set_title(f'Silhouette Analysis - {dataset_name}', fontsize=FONT_SIZES['subtitle'], fontweight='bold')
    ax2.legend(fontsize=FONT_SIZES['label'])
    ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    # Save the combined plot
    if plots_dir is not None:
        plot_path = plots_dir / f"{dataset_name}_piecewise_elbow_and_silhouette.png"
        plt.savefig(plot_path, dpi=300, bbox_inches='tight')
        plt.close()
        print(f"        Saved combined elbow and silhouette plot: {plot_path}")
    else:
        plt.show()


def plot_piecewise_elbow_standalone(Ks, inertia, Ks_valid, inertia_valid, best_split, 
                                   best_models, elbow_k, plots_dir, dataset_name):
    """
    Plot the elbow curve with piecewise linear regression lines.
    """
    import matplotlib.pyplot as plt
from utils import setup_plot_style
setup_plot_style('paper')
    
    plt.figure(figsize=(10, 6))
    
    # Plot the original elbow curve
    plt.plot(Ks, inertia, 'bo-', label='Inertia', markersize=8, linewidth=2)
    
    if best_models is not None and best_split is not None:
        m1, m2 = best_models
        
        # Plot first line segment
        X1 = Ks_valid[:best_split+1].reshape(-1, 1)
        y1_pred = m1.predict(X1)
        plt.plot(Ks_valid[:best_split+1], y1_pred, 'r-', linewidth=3, label='Line 1 (steep decline)')
        
        # Plot second line segment
        X2 = Ks_valid[best_split:].reshape(-1, 1)
        y2_pred = m2.predict(X2)
        plt.plot(Ks_valid[best_split:], y2_pred, 'g-', linewidth=3, label='Line 2 (gradual decline)')
    
    # Mark the elbow point
    plt.axvline(x=elbow_k, color='orange', linestyle='--', linewidth=3, label=f'Optimal K={elbow_k}')
    
    plt.xlabel('Number of clusters K', fontsize=FONT_SIZES['label'])
    plt.ylabel('Inertia (WCSS)', fontsize=FONT_SIZES['label'])
    plt.title(f'Piecewise Linear Regression Elbow Method - {dataset_name}', fontsize=FONT_SIZES['subtitle'])
    plt.legend(fontsize=FONT_SIZES['label'])
    plt.grid(True, alpha=0.3)
    
    # Save plot if directory provided
    if plots_dir is not None:
        plots_dir.mkdir(parents=True, exist_ok=True)  # Added parents=True
        safe_name = dataset_name.replace(' ', '_').replace('/', '_')
        plot_path = plots_dir / f"{safe_name}_piecewise_elbow_method.png"
        plt.savefig(plot_path, dpi=300, bbox_inches='tight')
        print(f"        Saved elbow plot: {plot_path}")
    
    plt.tight_layout()
    plt.show()


def run_roi_clustering_algorithms(X_data, sample_names, unique_samples, plots_dir, approach_suffix, n_rois):
    """
    Run KMeans clustering only (speed optimized version).
    
    Parameters:
    -----------
    X_data : np.ndarray
        Feature matrix (either PCA-reduced or KernelPCA-reduced)
    sample_names : np.ndarray
        Array of sample names for each ROI
    unique_samples : list
        List of unique sample names
    plots_dir : Path
        Directory to save plots
    approach_suffix : str
        Suffix to identify the approach ("ROI_PCA" or "ROI_KernelPCA")
    n_rois : int
        Number of ROIs being clustered
        
    Returns:
    --------
    dict : Dictionary with results from KMeans only
    """
    from sklearn.cluster import KMeans, MiniBatchKMeans
    from sklearn.metrics import silhouette_score, calinski_harabasz_score, davies_bouldin_score
    import multiprocessing
    
    # Determine optimal CPU usage
    n_cpus = multiprocessing.cpu_count()
    n_jobs = min(n_cpus, 8)  # Use up to 8 cores for stability
    
    print(f"  Testing KMeans clustering on {X_data.shape[0]} ROIs ({X_data.shape[1]} features)...")
    print(f"  Using {n_jobs}/{n_cpus} CPU cores for parallel processing...")
    
    # Choose algorithm based on data size
    use_minibatch = X_data.shape[0] > 1000  # Use MiniBatch for large datasets
    algorithm_name = "Mini-Batch K-means" if use_minibatch else "K-means"
    
    if use_minibatch:
        print(f"  Using Mini-Batch K-means for faster processing on {X_data.shape[0]} samples...")
        batch_size = min(1000, max(100, X_data.shape[0] // 10))  # Adaptive batch size
        print(f"  Batch size: {batch_size}")
    else:
        print(f"  Using standard K-means with parallel processing...")
    
    all_results = {}
    
    # ==========================================================================
    # TEMPORARY TEST CONFIGURATION - REMOVE LATER!
    # Setting number of clusters equal to number of patients for testing
    # ==========================================================================
    n_patients = len(unique_samples)
    print(f"    TESTING MODE: Setting clusters = patients = {n_patients}")
    print("    *** THIS IS A TEST CONFIGURATION - SHOULD BE REMOVED LATER ***")
    
    # Use number of patients as the fixed K for testing
    fixed_k_for_testing = n_patients
    
    # K-means with elbow method only (temporarily overridden by fixed K)
    print("    Trying K-means with elbow method...")
    best_kmeans = None
    max_k = min(15, n_rois//2)  # More clusters allowed for ROI data
    
    if max_k >= 2:
        elbow_results = calculate_piecewise_elbow_standalone(X_data, max_k=max_k, min_k=2, 
                                                           plots_dir=plots_dir, dataset_name=approach_suffix,
                                                           use_minibatch=use_minibatch, batch_size=batch_size if use_minibatch else None)
        if elbow_results:
            # Use elbow method as primary, silhouette as secondary suggestion
            optimal_k_elbow = elbow_results.get('optimal_k_elbow', elbow_results.get('optimal_k', 3))
            optimal_k_silhouette = elbow_results.get('optimal_k_silhouette', optimal_k_elbow)
            
            print(f"      Elbow method suggests optimal K={optimal_k_elbow}")
            if 'optimal_k_silhouette' in elbow_results:
                print(f"      Silhouette analysis suggests optimal K={optimal_k_silhouette}")
            
            # Use elbow method result as primary
            optimal_k = optimal_k_elbow
            
            # Test a range around the optimal k
            k_range = range(max(2, optimal_k - 1), min(max_k + 1, optimal_k + 2))
        else:
            k_range = range(2, min(max_k + 1, 6))  # Fallback range
            print(f"      Using fallback K range: {list(k_range)}")
    else:
        k_range = [2]  # Minimal fallback
        print(f"      Using minimal K range: {list(k_range)}")
    
    for k in k_range:
        try:
            # Always use standard KMeans for best clustering quality
            kmeans = KMeans(
                n_clusters=k, 
                random_state=42, 
                n_init=25,
                algorithm='lloyd',  # Most stable algorithm
                max_iter=300
            )
            
            labels_km = kmeans.fit_predict(X_data)
            
            try:
                ch_score = calinski_harabasz_score(X_data, labels_km)
                db_score = davies_bouldin_score(X_data, labels_km)
                combined_score = ch_score - db_score * 10
                
                if best_kmeans is None or combined_score > best_kmeans['score']:
                    best_kmeans = {
                        'labels': labels_km,
                        'score': combined_score,
                        'n_clusters': k,
                        'noise_ratio': 0.0,
                        'algorithm': f'{algorithm_name}(k={k})',
                        'ch_score': ch_score,
                        'db_score': db_score
                    }
            except Exception as e:
                print(f"      {algorithm_name} k={k} scoring failed: {e}")
                continue
                
        except Exception as e:
            print(f"      {algorithm_name} k={k} failed: {e}")
            continue
    
    if best_kmeans is not None:
        all_results['K-means'] = best_kmeans
        print(f"    ✓ {algorithm_name} best: k={best_kmeans['n_clusters']}, score={best_kmeans['score']:.3f}")
    
    return all_results


def cluster_rois_direct(sample_roi_data, all_roi_data, output_folder, skip_individual=False):
    """
    Direct clustering function that doesn't need the full TrackCellClusterer class.
    
    Parameters:
    -----------
    sample_roi_data : dict
        Dictionary of sample ROI data
    all_roi_data : list
        Combined ROI data from all samples
    output_folder : str or Path
        Output directory for results
    skip_individual : bool, default=False
        If True, skip individual sample clustering and only do combined clustering
    """
    from sklearn.preprocessing import StandardScaler
    from sklearn.cluster import KMeans, DBSCAN, HDBSCAN
    from sklearn.decomposition import PCA
    import matplotlib.pyplot as plt
from utils import setup_plot_style
setup_plot_style('paper')
    import seaborn as sns
    import numpy as np
    import pandas as pd
    
    output_path = Path(output_folder)
    individual_results = {}
    
    # PART 1: Individual sample clustering (optional)
    if skip_individual:
        print("\n" + "="*60)
        print("PART 1: INDIVIDUAL CLUSTERING SKIPPED (skip_individual=True)")
        print("="*60)
        print("Proceeding directly to combined clustering...")
    else:
        print("\n" + "="*60)
        print("PART 1: CLUSTERING EACH SAMPLE INDIVIDUALLY")
        print("="*60)
        
        # NOTE: Individual clustering code would go here
        # For now, we're skipping it since you set SKIP_INDIVIDUAL_CLUSTERING = True
        print("Individual clustering implementation temporarily simplified...")
        print("Set skip_individual=False to enable full individual clustering.")
        
        # Placeholder for individual results
        for sample_name, roi_list in sample_roi_data.items():
            if len(roi_list) >= 2:
                individual_results[sample_name] = {
                    'n_clusters': 1,  # Placeholder
                    'algorithm': 'Skipped',
                    'score': 0.0,
                    'labels': [0] * len(roi_list),
                    'all_results': {}
                }
                print(f"  ✓ {sample_name}: Placeholder result (individual clustering skipped)")

    # PART 2: Combined clustering
    print("\n" + "="*60)
    print("PART 2: CLUSTERING ALL SAMPLES TOGETHER")
    print("="*60)
    if len(all_roi_data) >= 2:
        print(f"Clustering {len(all_roi_data)} ROIs from all samples...")
        
        # Convert to DataFrame
        combined_df = pd.DataFrame(all_roi_data)
        feature_cols = [col for col in combined_df.columns if col not in ['sample', 'roi_name', 'full_roi_name']]
        
        X_combined = combined_df[feature_cols].values
        X_combined = np.nan_to_num(X_combined, nan=0.0, posinf=0.0, neginf=0.0)
        
        # Standardize
        scaler_combined = StandardScaler()
        X_combined_scaled = scaler_combined.fit_transform(X_combined)
        
        # Create sample information for coloring plots by patient origin
        sample_names = np.array([roi['sample'] for roi in all_roi_data])
        unique_samples = list(set(sample_names))
        
        # Use a more distinctive color palette with better contrast
        if len(unique_samples) <= 10:
            # Use qualitative colors for better distinction
            distinct_colors = ['#e41a1c', '#377eb8', '#4daf4a', '#984ea3', '#ff7f00', 
                             '#ffff33', '#a65628', '#f781bf', '#999999', "#030b10"]
            sample_colors = [distinct_colors[i % len(distinct_colors)] for i in range(len(unique_samples))]
        else:
            # For more than 10 samples, use tab20 which has better distinction
            sample_colors = plt.cm.tab20(np.linspace(0, 1, len(unique_samples)))
        
        sample_color_map = {sample: color for sample, color in zip(unique_samples, sample_colors)}
        
        # OUTLIER DETECTION using Isolation Forest
        print(f"\nPerforming outlier detection using Isolation Forest...")
        roi_names = np.array([roi['full_roi_name'] for roi in all_roi_data])
        plots_dir = output_path / "plots"
        plots_dir.mkdir(parents=True, exist_ok=True)
        
        # Detect outliers with different contamination levels
        contamination_levels = [0.05, 0.1, 0.15, 0.2]
        outlier_results = {}
        
        for contamination in contamination_levels:
            print(f"  Testing contamination level: {contamination}")
            outlier_result = detect_roi_outliers(
                X_combined_scaled, 
                roi_names, 
                contamination=contamination,
                output_dir=plots_dir / f"outlier_analysis_contamination_{contamination}"
            )
            outlier_results[contamination] = outlier_result
            
            # Print summary for this contamination level
            print(f"    Contamination {contamination}: {outlier_result['n_outliers']} outliers identified")
            if outlier_result['n_outliers'] > 0:
                print(f"    Outlier ROIs: {', '.join(outlier_result['outlier_rois'][:5])}{'...' if len(outlier_result['outlier_rois']) > 5 else ''}")
        
        # Choose optimal contamination level (e.g., 0.1 as default, but you can modify this logic)
        optimal_contamination = 0.1
        optimal_outlier_result = outlier_results[optimal_contamination]
        
        print(f"\nUsing contamination level {optimal_contamination} for further analysis")
        print(f"Final outlier detection: {optimal_outlier_result['n_outliers']} outliers, {optimal_outlier_result['n_normal']} normal ROIs")
        
        # Save comprehensive outlier analysis
        outlier_summary_df = pd.DataFrame({
            'roi_name': roi_names,
            'sample': sample_names,
            'anomaly_score': optimal_outlier_result['outlier_scores'],
            'is_outlier': optimal_outlier_result['outlier_mask']
        })
        
        # Add outlier information for each contamination level
        for contamination, result in outlier_results.items():
            outlier_summary_df[f'is_outlier_cont_{contamination}'] = result['outlier_mask']
            outlier_summary_df[f'anomaly_score_cont_{contamination}'] = result['outlier_scores']
        
        outlier_summary_df = outlier_summary_df.sort_values('anomaly_score')
        outlier_summary_df.to_csv(plots_dir / "comprehensive_outlier_analysis.csv", index=False)
        
        print(f"Comprehensive outlier analysis saved to: {plots_dir / 'comprehensive_outlier_analysis.csv'}")
        
        # Option 1: Continue with all ROIs (including outliers) - DEFAULT
        print(f"\nContinuing analysis with ALL ROIs (including outliers)")
        print(f"Note: Outlier information is saved for reference and manual inspection")
        
        # Option 2: If you want to exclude outliers from clustering, uncomment the following:
        # print(f"\nExcluding outliers from clustering analysis...")
        # normal_indices = optimal_outlier_result['normal_indices']
        # X_combined_scaled = X_combined_scaled[normal_indices]
        # combined_df = combined_df.iloc[normal_indices].reset_index(drop=True)
        # all_roi_data = [all_roi_data[i] for i in normal_indices]
        # sample_names = sample_names[normal_indices]
        # roi_names = roi_names[normal_indices]
        # print(f"Proceeding with {len(normal_indices)} normal ROIs (outliers excluded)")
        
        # Perform PCA analysis for ROI clustering visualization
        print(f"\nPerforming PCA analysis for ROI visualization...")
        if X_combined_scaled.shape[1] > 3 and X_combined_scaled.shape[0] > 10:
            # Determine optimal number of PCA components (95% variance explained)
            pca_full = PCA(random_state=42)
            pca_full.fit(X_combined_scaled)
            cumsum_var = np.cumsum(pca_full.explained_variance_ratio_)
            n_components_95 = np.argmax(cumsum_var >= 0.95) + 1
            n_components_90 = np.argmax(cumsum_var >= 0.90) + 1
            
            print(f"  PCA components for 90% variance: {n_components_90}")
            print(f"  PCA components for 95% variance: {n_components_95}")
            
            # Use 95% variance for PCA visualization
            pca_reducer = PCA(n_components=n_components_95, random_state=42)
            X_combined_pca = pca_reducer.fit_transform(X_combined_scaled)
            
            print(f"  PCA-reduced matrix shape: {X_combined_pca.shape}")
            print(f"  Explained variance ratio: {pca_reducer.explained_variance_ratio_.sum():.3f}")
            
            # Create PCA component comparison plot for ROI clustering
            plots_dir = output_path / "plots"
            plots_dir.mkdir(parents=True, exist_ok=True)
            create_pca_comparison_plot_standalone(X_combined_pca, plots_dir, "ROI_Combined_Clustering", 
                                                sample_names, unique_samples, sample_color_map)
            
            # Create PCA component interpretation
            print(f"  Creating PCA component interpretation...")
            feature_cols_clean = [col for col in combined_df.columns if col not in ['sample', 'roi_name', 'full_roi_name']]
            pca_interpretation = create_pca_component_interpretation(
                pca_reducer, feature_cols_clean, plots_dir, "ROI_Combined_PCA"
            )
        else:
            print(f"  Skipping PCA (insufficient features or samples: {X_combined_scaled.shape})")
            X_combined_pca = None
        
        # Skip scaled features comparison plot (speed optimization)
        plots_dir = output_path / "plots"
        plots_dir.mkdir(parents=True, exist_ok=True)
            
        # Skip FastICA analysis for speed optimization
        print(f"\nSkipping FastICA analysis (speed optimization)...")
        X_combined_ica = None
            
        # Perform Kernel PCA analysis for ROI clustering
        print(f"\nPerforming Kernel PCA analysis for ROI clustering...")
        if X_combined_scaled.shape[1] > 3 and X_combined_scaled.shape[0] > 10:
            try:
                from sklearn.decomposition import KernelPCA
                # Use fewer components for speed, limited by dataset size
                max_kpca_components = min(20, X_combined_scaled.shape[1], X_combined_scaled.shape[0] - 1)
                n_components_kpca = min(n_components_95 if 'n_components_95' in locals() else 5, max_kpca_components)
                
                # Use linear kernel for large datasets (much faster)
                use_linear_kernel = X_combined_scaled.shape[0] > 500
                kernel = 'linear' if use_linear_kernel else 'cosine'
                
                if use_linear_kernel:
                    print(f"  Using linear kernel for speed optimization on {X_combined_scaled.shape[0]} samples...")
                    kpca_reducer = KernelPCA(n_components=n_components_kpca, kernel=kernel, random_state=42)
                else:
                    print(f"  Using cosine kernel for {X_combined_scaled.shape[0]} samples...")
                    kpca_reducer = KernelPCA(n_components=n_components_kpca, kernel=kernel, 
                                           gamma=1.0/X_combined_scaled.shape[1], random_state=42)
                
                X_combined_kpca = kpca_reducer.fit_transform(X_combined_scaled)
                
                print(f"  Kernel PCA-reduced matrix shape: {X_combined_kpca.shape}")
                print(f"  Kernel PCA components: {n_components_kpca} (kernel: {kernel})")
                
                # Create Kernel PCA component comparison plot
                create_kernelpca_comparison_plot(X_combined_kpca, plots_dir, "ROI_Combined_Clustering", 
                                               sample_names, unique_samples, sample_color_map)
                
                # Skip component interpretation for speed
                print(f"  Skipping Kernel PCA component interpretation for speed...")
            except Exception as e:
                print(f"  Kernel PCA failed: {e}")
                X_combined_kpca = None
        else:
            print(f"  Skipping Kernel PCA (insufficient features or samples: {X_combined_scaled.shape})")
            X_combined_kpca = None
        
        # Clustering - Test only PCA and Kernel PCA features for speed
        print(f"\n" + "="*60)
        print("CLUSTERING COMPARISON: PCA vs Kernel PCA (Speed Optimized)")
        print("="*60)
        
        # Store results for selected approaches only
        clustering_results = {
            'pca_features': {},
            'kernelpca_features': {}
        }
        
        # Test clustering on PCA features (if available)
        if X_combined_pca is not None:
            print(f"\n1. CLUSTERING ON PCA FEATURES ({X_combined_pca.shape[1]} dimensions)")
            print("-" * 50)
            pca_results = run_roi_clustering_algorithms(X_combined_pca, sample_names, unique_samples, 
                                                      plots_dir, "ROI_PCA", len(all_roi_data))
            clustering_results['pca_features'] = pca_results
            
        # Test clustering on Kernel PCA features (if available)
        if X_combined_kpca is not None:
            print(f"\n2. CLUSTERING ON KERNEL PCA FEATURES ({X_combined_kpca.shape[1]} dimensions)")
            print("-" * 50)
            kpca_results = run_roi_clustering_algorithms(X_combined_kpca, sample_names, unique_samples, 
                                                        plots_dir, "ROI_KernelPCA", len(all_roi_data))
            clustering_results['kernelpca_features'] = kpca_results
        
        # Find best overall approach
        best_score = -1
        best_algorithm = None
        best_labels = None
        best_approach = None
        
        for approach_name, results in clustering_results.items():
            if results:  # Check if results exist
                for alg_name, result in results.items():
                    if result['score'] > best_score:
                        best_score = result['score']
                        best_algorithm = alg_name
                        best_labels = result['labels']
                        best_approach = approach_name
        
        print(f"\n" + "="*50)
        print("BEST OVERALL ROI CLUSTERING RESULT")
        print("="*50)
        print(f"Best approach: {best_approach}")
        print(f"Best algorithm: {best_algorithm}")
        print(f"Best score: {best_score:.3f}")
        
        # Legacy results for backwards compatibility
        all_combined_results = clustering_results
        
        # Create flattened results for backward compatibility with plotting functions
        flattened_results = {}
        for approach_name, approach_results in clustering_results.items():
            for alg_name, result in approach_results.items():
                if result:  # Check if result exists
                    # Create a unique key combining approach and algorithm
                    key = f"{alg_name}_{approach_name}"
                    flattened_results[key] = result
        
        # Save combined results
        if best_labels is not None:
            combined_output = output_path / "combined_all_samples"
            combined_output.mkdir(parents=True, exist_ok=True)
            
            # Save best assignments
            result_df = combined_df[['sample', 'roi_name', 'full_roi_name']].copy()
            result_df['cluster_id'] = best_labels
            result_df['algorithm'] = best_algorithm
            result_df['approach'] = best_approach
            result_df.to_csv(combined_output / "all_samples_best_cluster_assignments.csv", index=False)
            
            # Save all clustering results separately (best of each type and approach)
            for approach_name, approach_results in clustering_results.items():
                for alg_type, result in approach_results.items():
                    if result:  # Check if result exists
                        alg_result_df = combined_df[['sample', 'roi_name', 'full_roi_name']].copy()
                        alg_result_df['cluster_id'] = result['labels']
                        alg_result_df['algorithm'] = result['algorithm']
                        alg_result_df['approach'] = approach_name
                        safe_name = f"{approach_name}_{alg_type}".lower().replace('-', '_').replace(' ', '_')
                        alg_result_df.to_csv(combined_output / f"all_samples_{safe_name}_assignments.csv", index=False)
            
            # Save statistics
            stats_df = combined_df[['sample', 'roi_name', 'full_roi_name'] + feature_cols]
            stats_df.to_csv(combined_output / "all_samples_roi_statistics.csv", index=False)
            
            # Sample distribution per cluster
            dist_df = result_df.groupby(['cluster_id', 'sample']).size().unstack(fill_value=0)
            dist_df.to_csv(combined_output / "cluster_sample_distribution.csv")
            
            # Create patient-colored plots for original features
            if X_combined_scaled is not None:
                create_patient_colored_tsne_umap(X_combined_scaled, sample_names, unique_samples, 
                                               sample_color_map, plots_dir, "ROI_Combined", "Original_Features")
            
            # If PCA features are available, also create patient-colored plots for PCA space
            # Both t-SNE and UMAP now use PCA features
            if X_combined_pca is not None:
                create_patient_colored_tsne_umap(X_combined_pca, sample_names, unique_samples, 
                                               sample_color_map, plots_dir, "ROI_Combined", "PCA_Features", 
                                               X_original_scaled=X_combined_scaled)
                
            # Create FastICA visualizations
            if X_combined_ica is not None:
                create_patient_colored_tsne_umap(X_combined_ica, sample_names, unique_samples, 
                                               sample_color_map, plots_dir, "ROI_Combined", "FastICA_Features",
                                               X_original_scaled=X_combined_scaled)
                
            # If Kernel PCA features are available, create patient-colored plots for Kernel PCA space
            # Both t-SNE and UMAP now use KernelPCA features
            if X_combined_kpca is not None:
                create_patient_colored_tsne_umap(X_combined_kpca, sample_names, unique_samples, 
                                               sample_color_map, plots_dir, "ROI_Combined", "KernelPCA_Features",
                                               X_original_scaled=X_combined_scaled)
            
            # Create plots for best result of each clustering technique
            create_best_technique_plots(combined_df, feature_cols, clustering_results, 
                                      combined_output, X_combined_scaled, X_combined_pca, X_combined_ica, X_combined_kpca,
                                      sample_names, unique_samples, sample_color_map)
            
            # Create combined plots (for overall best result)
            if 'create_combined_plots' in globals():
                create_combined_plots(combined_df, feature_cols, best_labels, best_algorithm, 
                                    combined_output, X_combined_scaled, flattened_results)
            
            n_clusters = len(set(best_labels)) - (1 if -1 in best_labels else 0)
            print(f"  ✓ Combined best: {best_algorithm} on {best_approach}, {n_clusters} clusters")
            
            # Report on all algorithm results for combined analysis
            print(f"    Algorithm comparison summary:")
            for approach_name, approach_results in clustering_results.items():
                if approach_results:
                    print(f"      {approach_name.replace('_', ' ').title()}:")
                    for alg_type, result in approach_results.items():
                        noise_info = f", {result.get('noise_ratio', 0)*100:.1f}% noise" if 'noise_ratio' in result else ""
                        print(f"        {alg_type}: {result['n_clusters']} clusters (score: {result['score']:.2f}{noise_info})")
        else:
            print("  ⚠ No successful clustering results found")
    
    print(f"\nResults saved to: {output_path}")
    return {'individual': individual_results, 'combined': len(all_roi_data) if len(all_roi_data) >= 2 else None}


def run_direct_track_clustering():
    """
    Direct track clustering approach - clusters individual tracks without ROI aggregation.
    This is the new approach requested by the user to cluster tracks separately.
    """
    # Configuration - Direct path to data_analysis folder
    ANALYSIS_FOLDER = r"C:\Users\20203080\OneDrive - TU Eindhoven\Documents\Uni\Thesis\Results\Pleural Samples\data_analysis"
    OUTPUT_FOLDER = r"C:\Users\20203080\OneDrive - TU Eindhoven\Documents\Uni\Thesis\Results\Pleural Samples\Direct_Track_Clustering"
    
    return run_direct_track_clustering_dataset(ANALYSIS_FOLDER, OUTPUT_FOLDER, "Pleural Samples")


def run_direct_track_clustering_leukemia():
    """
    Direct track clustering for Leukemia dataset.
    """
    ANALYSIS_FOLDER = r"C:\Users\20203080\OneDrive - TU Eindhoven\Documents\Uni\Thesis\Results\Leukemia_split"
    OUTPUT_FOLDER = r"C:\Users\20203080\OneDrive - TU Eindhoven\Documents\Uni\Thesis\Results\Leukemia_split\Direct_Track_Clustering"
    
    return run_direct_track_clustering_dataset(ANALYSIS_FOLDER, OUTPUT_FOLDER, "Leukemia")

def run_direct_track_clustering_leukemia_fast():
    """
    Direct track clustering for Leukemia dataset.
    """
    ANALYSIS_FOLDER = r"C:\Users\20203080\OneDrive - TU Eindhoven\Documents\Uni\Thesis\Results\Leukemia_split_fast_mode"
    OUTPUT_FOLDER = r"C:\Users\20203080\OneDrive - TU Eindhoven\Documents\Uni\Thesis\Results\Leukemia_split_fast_mode\Direct_Track_Clustering"
    
    return run_direct_track_clustering_dataset(ANALYSIS_FOLDER, OUTPUT_FOLDER, "Leukemia split fast")

def run_direct_track_clustering_dataset(analysis_folder, output_folder, dataset_name):
    """
    Generic direct track clustering function that works with any dataset.
    Clusters individual tracks directly without ROI aggregation.
    """
    print("="*80)
    print(f"DIRECT TRACK CLUSTERING FROM ANALYSIS FOLDER - {dataset_name}")
    print("="*80)
    print(f"Analysis folder: {analysis_folder}")
    print(f"Output folder: {output_folder}")
    print("Searching for all_tracks_features.csv files...")
    
    # Create output folder
    Path(output_folder).mkdir(parents=True, exist_ok=True)
    
    # Find all CSV files with the pattern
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
    
    # Load all tracks from all files
    all_tracks_data = []
    sample_info = []
    
    for csv_file in csv_files:
        try:
            # Extract sample and ROI info from path
            relative_path = csv_file.relative_to(analysis_path)
            sample_name = relative_path.parts[0]  # First folder level
            
            # Extract ROI name from filename
            roi_name = csv_file.stem.replace('_all_tracks_features', '').replace('all_tracks_features', '')
            if not roi_name:
                roi_name = f"ROI_{csv_file.stem}"
            
            # Load the CSV
            print(f"\nLoading tracks from {sample_name}/{roi_name}...")
            track_data = pd.read_csv(csv_file)
            
            if len(track_data) == 0:
                print(f"  Skipping: empty file")
                continue
            
            print(f"  Loaded: {len(track_data)} tracks, {track_data.shape[1]} features")
            
            # Add metadata columns
            track_data['sample_name'] = sample_name
            track_data['roi_name'] = roi_name
            track_data['full_roi_name'] = f"{sample_name}_{roi_name}"
            track_data['track_id'] = range(len(track_data))
            track_data['global_track_id'] = f"{sample_name}_{roi_name}_" + track_data['track_id'].astype(str)
            
            all_tracks_data.append(track_data)
            
            # Store sample info
            for _ in range(len(track_data)):
                sample_info.append({
                    'sample': sample_name,
                    'roi': roi_name,
                    'full_roi': f"{sample_name}_{roi_name}"
                })
            
        except Exception as e:
            print(f"  Error processing {csv_file}: {e}")
            continue
    
    if not all_tracks_data:
        print("No valid track data found!")
        return False
    
    # Combine all tracks into one dataset
    print(f"\nCombining data from {len(all_tracks_data)} files...")
    combined_tracks = pd.concat(all_tracks_data, ignore_index=True)
    print(f"Total tracks: {len(combined_tracks)}")
    
    # Identify feature columns (exclude metadata)
    metadata_cols = ['sample_name', 'roi_name', 'full_roi_name', 'track_id', 'global_track_id']
    feature_cols = [col for col in combined_tracks.columns if col not in metadata_cols]
    
    print(f"Feature columns: {len(feature_cols)}")
    print(f"First 10 features: {feature_cols[:10]}")
    
    # Run clustering on all tracks
    try:
        results = cluster_tracks_direct(combined_tracks, feature_cols, sample_info, output_folder, dataset_name)
        
        print("\n" + "="*80)
        print("DIRECT TRACK CLUSTERING COMPLETED!")
        print("="*80)
        print(f"Results saved to: {output_folder}")
        print(f"Processed {len(combined_tracks)} tracks from {len(set(combined_tracks['sample_name']))} samples")
        
        return True
        
    except Exception as e:
        print(f"Error during clustering: {e}")
        import traceback
        traceback.print_exc()
        return False


def find_optimal_k_elbow_method(X_scaled, max_k=10, plots_dir=None, dataset_name=""):
    """
    Find optimal K using the elbow method with piecewise linear regression.
    Also calculates and plots silhouette scores for each K.
    Adapted from the existing elbow method in TrackCellClusterer class.
    Tests up to k=50 with smart skipping for efficiency.
    """
    from sklearn.cluster import KMeans
    from sklearn.linear_model import LinearRegression
    from sklearn.metrics import silhouette_score
    import matplotlib.pyplot as plt
from utils import setup_plot_style
setup_plot_style('paper')
    import numpy as np
    
    n_samples = len(X_scaled)
    max_reasonable_k = min(max_k, n_samples // 3, 50)  # Allow up to 50 clusters
    min_k = 2
    
    if max_reasonable_k < min_k:
        return min_k, None
    
    print(f"    Computing elbow method for K={min_k} to K={max_reasonable_k} (with smart skipping)...")
    
    # Smart k selection: test every k up to 15, then skip some for efficiency
    Ks_list = []
    
    # Test every k from 2 to 15
    for k in range(min_k, min(16, max_reasonable_k + 1)):
        Ks_list.append(k)
    
    # For k > 15, test every 2nd value up to 30, then every 5th value up to 50
    if max_reasonable_k > 15:
        # Every 2nd value from 16 to 30
        for k in range(16, min(31, max_reasonable_k + 1), 2):
            if k not in Ks_list:
                Ks_list.append(k)
        
        # Every 5th value from 35 to 50
        for k in range(35, max_reasonable_k + 1, 5):
            if k not in Ks_list:
                Ks_list.append(k)
    
    Ks = np.array(sorted(Ks_list))
    inertia = []
    silhouette_scores = []
    
    print(f"    Testing K values: {Ks.tolist()}")
    
    for k in Ks:
        try:
            kmeans = KMeans(n_clusters=k, random_state=42, n_init=25, max_iter=300)
            labels = kmeans.fit_predict(X_scaled)
            
            # Calculate inertia
            inertia.append(kmeans.inertia_)
            
            # Calculate silhouette score (only if we have at least 2 clusters and not all same cluster)
            if k > 1 and len(set(labels)) > 1:
                sil_score = silhouette_score(X_scaled, labels)
                silhouette_scores.append(sil_score)
            else:
                silhouette_scores.append(np.nan)
            
            if k <= 10 or k % 5 == 0:  # Print progress for small k or every 5th
                if not np.isnan(silhouette_scores[-1]):
                    print(f"      K={k}: inertia={kmeans.inertia_:.1f}, silhouette={silhouette_scores[-1]:.3f}")
                else:
                    print(f"      K={k}: inertia={kmeans.inertia_:.1f}, silhouette=N/A")
        except Exception as e:
            print(f"      Warning: Failed to compute K={k}: {e}")
            inertia.append(np.nan)
            silhouette_scores.append(np.nan)
    
    inertia = np.array(inertia)
    silhouette_scores = np.array(silhouette_scores)
    
    # Remove any NaN values from inertia for elbow calculation
    valid_mask = ~np.isnan(inertia)
    Ks_valid = Ks[valid_mask]
    inertia_valid = inertia[valid_mask]
    
    if len(Ks_valid) < 4:  # Need at least 4 points for piecewise regression
        return Ks_valid[len(Ks_valid)//2] if len(Ks_valid) > 0 else min_k, {
            'k_values': Ks.tolist(), 
            'inertia_values': inertia.tolist(),
            'silhouette_values': silhouette_scores.tolist()
        }

    best_split = None
    best_error = float("inf")
    best_models = None

    # Test every possible split for piecewise linear regression
    for split in range(1, len(Ks_valid) - 1):
        # Fit line on first segment
        X1, y1 = Ks_valid[:split+1].reshape(-1, 1), inertia_valid[:split+1]
        m1 = LinearRegression().fit(X1, y1)
        y1_pred = m1.predict(X1)

        # Fit line on second segment
        X2, y2 = Ks_valid[split:].reshape(-1, 1), inertia_valid[split:]
        m2 = LinearRegression().fit(X2, y2)
        y2_pred = m2.predict(X2)

        # Compute total error
        error = np.sum((y1 - y1_pred) ** 2) + np.sum((y2 - y2_pred) ** 2)

        if error < best_error:
            best_error = error
            best_split = split
            best_models = (m1, m2)

    # Compute intersection point (elbow)
    elbow_k = min_k
    if best_models is not None:
        m1, m2 = best_models
        a1, b1 = m1.coef_[0], m1.intercept_
        a2, b2 = m2.coef_[0], m2.intercept_

        # Solve a1*x+b1 = a2*x+b2
        if abs(a1 - a2) > 1e-10:  # Avoid division by zero
            elbow_x = (b2 - b1) / (a1 - a2)
            elbow_k = int(round(elbow_x))
        else:
            elbow_k = Ks_valid[best_split]

        # Ensure it's in range
        elbow_k = max(min_k, min(max_reasonable_k, elbow_k))

    # Find optimal K based on silhouette score
    silhouette_valid_mask = ~np.isnan(silhouette_scores)
    if np.any(silhouette_valid_mask):
        best_silhouette_idx = np.nanargmax(silhouette_scores)
        optimal_k_silhouette = Ks[best_silhouette_idx]
        best_silhouette_score = silhouette_scores[best_silhouette_idx]
        print(f"    Best silhouette score: {best_silhouette_score:.3f} at K={optimal_k_silhouette}")
    else:
        optimal_k_silhouette = elbow_k
        best_silhouette_score = np.nan

    # Create elbow and silhouette plots
    if plots_dir is not None:
        plot_elbow_and_silhouette_curves(Ks, inertia, silhouette_scores, Ks_valid, inertia_valid, 
                                        best_split, best_models, elbow_k, optimal_k_silhouette, plots_dir, dataset_name)

    elbow_results = {
        'k_values': Ks.tolist(),
        'inertia_values': inertia.tolist(),
        'silhouette_values': silhouette_scores.tolist(),
        'optimal_k_elbow': elbow_k,
        'optimal_k_silhouette': optimal_k_silhouette,
        'best_silhouette_score': best_silhouette_score,
        'method': 'piecewise_elbow_with_silhouette'
    }

    return elbow_k, elbow_results


def plot_elbow_and_silhouette_curves(Ks, inertia, silhouette_scores, Ks_valid, inertia_valid, best_split, best_models, elbow_k, optimal_k_silhouette, plots_dir, dataset_name):
    """
    Plot both the elbow curve and silhouette scores with piecewise linear regression lines.
    """
    import matplotlib.pyplot as plt
from utils import setup_plot_style
setup_plot_style('paper')
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))
    
    # Plot 1: Elbow curve
    ax1.plot(Ks, inertia, 'bo-', label='Inertia', markersize=8, linewidth=2)
    
    if best_models is not None and best_split is not None:
        m1, m2 = best_models
        
        # Plot first line segment
        X1 = Ks_valid[:best_split+1].reshape(-1, 1)
        y1_pred = m1.predict(X1)
        ax1.plot(Ks_valid[:best_split+1], y1_pred, 'r-', linewidth=3, label='Line 1', alpha=0.8)
        
        # Plot second line segment
        X2 = Ks_valid[best_split:].reshape(-1, 1)
        y2_pred = m2.predict(X2)
        ax1.plot(Ks_valid[best_split:], y2_pred, 'g-', linewidth=3, label='Line 2', alpha=0.8)
    
    # Mark the elbow point
    ax1.axvline(x=elbow_k, color='orange', linestyle='--', linewidth=3, label=f'Elbow K={elbow_k}')
    
    ax1.set_xlabel('Number of clusters K', fontsize=FONT_SIZES['label'])
    ax1.set_ylabel('Inertia (WCSS)', fontsize=FONT_SIZES['label'])
    ax1.set_title(f'Elbow Method - {dataset_name}', fontsize=FONT_SIZES['subtitle'], fontweight='bold')
    ax1.legend(fontsize=FONT_SIZES['label'])
    ax1.grid(True, alpha=0.3)
    
    # Plot 2: Silhouette scores
    # Filter out NaN values for plotting
    valid_silhouette_mask = ~np.isnan(silhouette_scores)
    Ks_silhouette = Ks[valid_silhouette_mask]
    silhouette_valid = silhouette_scores[valid_silhouette_mask]
    
    if len(Ks_silhouette) > 0:
        ax2.plot(Ks_silhouette, silhouette_valid, 'go-', label='Silhouette Score', markersize=8, linewidth=2)
        
        # Mark the best silhouette point
        if not np.isnan(optimal_k_silhouette):
            best_silhouette_score = silhouette_scores[Ks == optimal_k_silhouette][0] if optimal_k_silhouette in Ks else np.nan
            if not np.isnan(best_silhouette_score):
                ax2.axvline(x=optimal_k_silhouette, color='red', linestyle='--', linewidth=3, 
                           label=f'Best Silhouette K={optimal_k_silhouette}')
                ax2.plot(optimal_k_silhouette, best_silhouette_score, 'r*', markersize=15, label=f'Score={best_silhouette_score:.3f}')
    
    ax2.set_xlabel('Number of clusters K', fontsize=FONT_SIZES['label'])
    ax2.set_ylabel('Silhouette Score', fontsize=FONT_SIZES['label'])
    ax2.set_title(f'Silhouette Analysis - {dataset_name}', fontsize=FONT_SIZES['subtitle'], fontweight='bold')
    ax2.legend(fontsize=FONT_SIZES['label'])
    ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    # Save the combined plot
    plot_path = plots_dir / f"{dataset_name}_kmeans_elbow_and_silhouette.png"
    plt.savefig(plot_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"    Saved elbow and silhouette plot: {plot_path}")


def plot_elbow_curve(Ks, inertia, Ks_valid, inertia_valid, best_split, best_models, elbow_k, plots_dir, dataset_name):
    """
    Plot the elbow curve with piecewise linear regression lines.
    """
    import matplotlib.pyplot as plt
from utils import setup_plot_style
setup_plot_style('paper')
    
    plt.figure(figsize=(10, 6))
    
    # Plot the original elbow curve
    plt.plot(Ks, inertia, 'bo-', label='Inertia', markersize=8, linewidth=2)
    
    if best_models is not None and best_split is not None:
        m1, m2 = best_models
        
        # Plot first line segment
        X1 = Ks_valid[:best_split+1].reshape(-1, 1)
        y1_pred = m1.predict(X1)
        plt.plot(Ks_valid[:best_split+1], y1_pred, 'r-', linewidth=3, label='Line 1', alpha=0.8)
        
        # Plot second line segment
        X2 = Ks_valid[best_split:].reshape(-1, 1)
        y2_pred = m2.predict(X2)
        plt.plot(Ks_valid[best_split:], y2_pred, 'g-', linewidth=3, label='Line 2', alpha=0.8)
    
    # Mark the elbow point
    plt.axvline(x=elbow_k, color='orange', linestyle='--', linewidth=3, label=f'Optimal K={elbow_k}')
    
    plt.xlabel('Number of clusters K', fontsize=FONT_SIZES['label'])
    plt.ylabel('Inertia (WCSS)', fontsize=FONT_SIZES['label'])
    plt.title(f'Elbow Method for Optimal K - {dataset_name} Dataset', fontsize=FONT_SIZES['subtitle'])
    plt.legend(fontsize=FONT_SIZES['label'])
    plt.grid(True, alpha=0.3)
    
    # Save the plot
    plot_path = plots_dir / f"{dataset_name}_kmeans_elbow_method.png"
    plt.savefig(plot_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"    Saved elbow plot: {plot_path}")


def run_clustering_algorithms(X_data, sample_names, unique_samples, plots_dir, dataset_name, approach_suffix):
    """
    Run all clustering algorithms on the given feature matrix.
    Enhanced version with Ward clustering and improved elbow method.
    
    Parameters:
    -----------
    X_data : np.ndarray
        Feature matrix (either original or PCA-reduced)
    approach_suffix : str
        Suffix to identify the approach ("original" or "pca")
    """
    from sklearn.cluster import KMeans, MiniBatchKMeans, DBSCAN, HDBSCAN, AgglomerativeClustering
    from sklearn.metrics import silhouette_score, calinski_harabasz_score, davies_bouldin_score
    
    print(f"  Testing clustering algorithms on {X_data.shape[0]} tracks ({X_data.shape[1]} features)...")
    
    # ==========================================================================
    # TEMPORARY TEST CONFIGURATION - REMOVE LATER!
    # Setting number of clusters equal to number of patients for testing
    # ==========================================================================
    n_patients = len(unique_samples)
    print(f"    TESTING MODE: Setting clusters = patients = {n_patients}")
    print("    *** THIS IS A TEST CONFIGURATION FOR DIRECT CLUSTERING - SHOULD BE REMOVED LATER ***")
    
    # Use number of patients as the fixed K for testing
    fixed_k_for_testing = n_patients
    
    all_results = {}
    n_tracks = len(X_data)
    
    # HDBSCAN - try different parameter combinations with fixed values
    print("    Trying HDBSCAN...")
    best_hdbscan = None
    
    # Fixed parameters that don't depend on data size
    hdbscan_configs = [
        {'min_cluster_size': 5, 'min_samples': 5},
        {'min_cluster_size': 10, 'min_samples': 5},
        {'min_cluster_size': 15, 'min_samples': 8},
        {'min_cluster_size': 20, 'min_samples': 10, 'cluster_selection_epsilon': 0.1},
        {'min_cluster_size': 25, 'min_samples': 12, 'cluster_selection_epsilon': 0.2},
        {'min_cluster_size': 30, 'min_samples': 15, 'cluster_selection_epsilon': 0.3}
    ]
    
    for config in hdbscan_configs:
        try:
            clusterer = HDBSCAN(**config)
            labels_hdb = clusterer.fit_predict(X_data)
            n_clusters = len(set(labels_hdb)) - (1 if -1 in labels_hdb else 0)
            n_noise = np.sum(labels_hdb == -1)
            
            if n_clusters > 0:
                noise_ratio = n_noise / len(labels_hdb)
                
                # Only accept results with at most 25% noise (filter out bad clusterings)
                if noise_ratio <= 0.25:
                    # Use same scoring as K-means and Ward
                    ch_score = calinski_harabasz_score(X_data, labels_hdb)
                    db_score = davies_bouldin_score(X_data, labels_hdb)
                    combined_score = ch_score - db_score * 10
                    
                    if best_hdbscan is None or combined_score > best_hdbscan['score']:
                        best_hdbscan = {
                            'labels': labels_hdb,
                            'score': combined_score,
                            'n_clusters': n_clusters,
                            'noise_ratio': noise_ratio,
                            'algorithm': f'HDBSCAN(min_size={config["min_cluster_size"]})',
                            'config': config,
                            'ch_score': ch_score,
                            'db_score': db_score
                        }
                else:
                    print(f"      HDBSCAN config {config} rejected: {noise_ratio*100:.1f}% noise (>25%)")
        except Exception as e:
            print(f"      HDBSCAN config {config} failed: {e}")
            continue
    
    if best_hdbscan is not None:
        all_results['HDBSCAN'] = best_hdbscan
        print(f"    ✓ HDBSCAN best: {best_hdbscan['n_clusters']} clusters, score={best_hdbscan['score']:.3f}")
    
    # K-means with fixed K (testing mode - no elbow method)
    print("    Using K-means with fixed K (testing mode - skipping elbow method)...")
    best_kmeans = None
    
    # TESTING MODE: Skip elbow method entirely and use fixed K directly
    print(f"    *** TESTING MODE: Skipping elbow method, using fixed K={fixed_k_for_testing} ***")
    
    # Determine if we should use Mini-Batch KMeans for speed
    n_samples = X_data.shape[0]
    use_minibatch = True # Use Mini-Batch for large datasets
    
    if use_minibatch:
        print(f"    Using Mini-Batch K-means for faster processing on {n_samples} samples...")
        batch_size = min(1000, max(100, n_samples // 10))  # Adaptive batch size
        print(f"    Batch size: {batch_size}")
    else:
        print(f"    Using standard K-means with parallel processing...")
    
    k_to_test = fixed_k_for_testing
    try:
        # Always use standard KMeans for best quality
        kmeans = KMeans(
            n_clusters=k_to_test, 
            random_state=42, 
            n_init=25,
            algorithm='lloyd',  # Most stable algorithm
            max_iter=300
        )
        
        labels_km = kmeans.fit_predict(X_data)
        
        ch_score = calinski_harabasz_score(X_data, labels_km)
        db_score = davies_bouldin_score(X_data, labels_km)
        combined_score = ch_score - db_score * 10
        
        algorithm_name = "Mini-Batch K-means" if use_minibatch else "K-means"
        
        best_kmeans = {
            'labels': labels_km,
            'score': combined_score,
            'n_clusters': k_to_test,
            'noise_ratio': 0.0,
            'algorithm': f'{algorithm_name}(k={k_to_test})',
            'ch_score': ch_score,
            'db_score': db_score,
            'elbow_suggested': f'TESTING MODE: Fixed K={k_to_test}'
        }
        print(f"      {algorithm_name} using fixed k={k_to_test}, score={combined_score:.3f}")
        
    except Exception as e:
        algorithm_name = "Mini-Batch K-means" if use_minibatch else "K-means"
        print(f"      {algorithm_name} k={k_to_test} failed: {e}")
    
    if best_kmeans is not None:
        all_results['K-means'] = best_kmeans
        print(f"    ✓ K-means best: k={best_kmeans['n_clusters']}, score={best_kmeans['score']:.3f}")
    
    # DBSCAN - try different parameters with fixed values
    print("    Trying DBSCAN...")
    best_dbscan = None
    
    # Fixed parameters that don't depend on data size
    eps_values = [0.3, 0.5, 0.8, 1.0, 1.5, 2.0]
    min_samples_values = [3, 5, 8, 10, 15]
    
    for eps in eps_values:
        for min_samples in min_samples_values:
            try:
                dbscan = DBSCAN(eps=eps, min_samples=min_samples)
                labels_db = dbscan.fit_predict(X_data)
                n_clusters = len(set(labels_db)) - (1 if -1 in labels_db else 0)
                n_noise = np.sum(labels_db == -1)
                
                if n_clusters > 0:
                    noise_ratio = n_noise / len(labels_db)
                    
                    # Only accept results with at most 25% noise (filter out bad clusterings)
                    if noise_ratio <= 0.25:
                        # Use same scoring as K-means and Ward
                        ch_score = calinski_harabasz_score(X_data, labels_db)
                        db_score = davies_bouldin_score(X_data, labels_db)
                        combined_score = ch_score - db_score * 10
                        
                        if best_dbscan is None or combined_score > best_dbscan['score']:
                            best_dbscan = {
                                'labels': labels_db,
                                'score': combined_score,
                                'n_clusters': n_clusters,
                                'noise_ratio': noise_ratio,
                                'algorithm': f'DBSCAN(eps={eps}, min_samples={min_samples})',
                                'eps': eps,
                                'min_samples': min_samples,
                                'ch_score': ch_score,
                                'db_score': db_score
                            }
            except Exception as e:
                continue
    
    if best_dbscan is not None:
        all_results['DBSCAN'] = best_dbscan
        print(f"    ✓ DBSCAN best: {best_dbscan['n_clusters']} clusters, score={best_dbscan['score']:.3f}")
    
    # Ward Hierarchical Clustering with distance threshold - suitable for track clustering
    print("    Trying Ward Hierarchical Clustering with distance threshold...")
    best_ward = None
    
    # Try different distance thresholds for track clustering 
    # Use smaller thresholds for track data as tracks may be more similar
    distance_thresholds = [0.1, 0.3, 0.5, 0.8, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 15.0, 20.0, 50.0]
    
    for distance_threshold in distance_thresholds:
        try:
            ward = AgglomerativeClustering(
                n_clusters=None,  # Must be None when using distance_threshold
                distance_threshold=distance_threshold,
                linkage='ward',
                compute_full_tree=True  # Required when using distance_threshold
            )
            labels_ward = ward.fit_predict(X_data)
            
            # Get number of clusters formed
            n_clusters = len(set(labels_ward))
            
            # Only consider solutions with reasonable number of clusters for track data
            if 2 <= n_clusters <= max_k:
                # Use same scoring as K-means, HDBSCAN, and DBSCAN
                ch_score = calinski_harabasz_score(X_data, labels_ward)
                db_score = davies_bouldin_score(X_data, labels_ward)
                combined_score = ch_score - db_score * 10
                
                print(f"      Distance threshold {distance_threshold}: {n_clusters} clusters, score={combined_score:.2f}")
                
                if best_ward is None or combined_score > best_ward['score']:
                    best_ward = {
                        'labels': labels_ward,
                        'score': combined_score,
                        'ch_score': ch_score,
                        'db_score': db_score,
                        'n_clusters': n_clusters,
                        'noise_ratio': 0.0,
                        'algorithm': f'Ward(threshold={distance_threshold})',
                        'distance_threshold': distance_threshold
                    }
            else:
                print(f"      Distance threshold {distance_threshold}: {n_clusters} clusters (out of range)")
                
        except Exception as e:
            print(f"      Ward with threshold {distance_threshold} failed: {e}")
            continue
    
    if best_ward is not None:
        all_results['Ward'] = best_ward
        print(f"    ✓ Ward best: k={best_ward['n_clusters']}, score={best_ward['score']:.3f}")
    
    # ==========================================================================
    # REMINDER: REMOVE TEST CONFIGURATION!
    # This function is currently using K = number of patients for testing
    # Remove the test configuration before production use!
    # ==========================================================================
    print("\n*** REMINDER: Direct clustering test configuration active - clusters = patients ***")
    print("*** Remove test configuration before production use! ***")
    
    return all_results


def cluster_tracks_direct(combined_tracks, feature_cols, sample_info, output_folder, dataset_name):
    """
    Direct clustering of individual tracks using multiple algorithms.
    Enhanced with comprehensive plotting.
    """
    from sklearn.preprocessing import StandardScaler
    from sklearn.cluster import KMeans, DBSCAN
    from sklearn.decomposition import PCA
    from sklearn.manifold import TSNE
    from sklearn.metrics import silhouette_score, calinski_harabasz_score, davies_bouldin_score
    from sklearn.cluster import AgglomerativeClustering
    import matplotlib.pyplot as plt
from utils import setup_plot_style
setup_plot_style('paper')
    import seaborn as sns
    import pandas as pd
    import umap
    
    output_path = Path(output_folder)
    plots_dir = output_path / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)
    
    print(f"\n" + "="*60)
    print("CLUSTERING ALL TRACKS DIRECTLY")
    print("="*60)
    
    # Sample 10,000 random tracks from each patient for testing
    print(f"Original dataset: {len(combined_tracks)} tracks from {len(set(combined_tracks['sample_name']))} patients")
    
    sampled_tracks_list = []
    tracks_per_patient = 100000000000000000000
    
    for patient in combined_tracks['sample_name'].unique():
        patient_tracks = combined_tracks[combined_tracks['sample_name'] == patient]
        print(f"  Patient {patient}: {len(patient_tracks)} tracks available")
        
        if len(patient_tracks) <= tracks_per_patient:
            # Use all tracks if we have fewer than requested
            sampled_tracks_list.append(patient_tracks)
            print(f"    → Using all {len(patient_tracks)} tracks")
        else:
            # Randomly sample the requested number
            sampled_patient_tracks = patient_tracks.sample(n=tracks_per_patient, random_state=42)
            sampled_tracks_list.append(sampled_patient_tracks)
            print(f"    → Sampled {tracks_per_patient} random tracks")
    
    # Combine sampled tracks
    combined_tracks_sampled = pd.concat(sampled_tracks_list, ignore_index=True)
    print(f"Final sampled dataset: {len(combined_tracks_sampled)} tracks")
    
    # Use sampled tracks for clustering
    combined_tracks = combined_tracks_sampled
    
    # Prepare feature matrix
    X = combined_tracks[feature_cols].values
    
    # Handle NaN/inf values
    X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
    
    # Standardize features
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    print(f"Feature matrix shape: {X_scaled.shape}")
    print(f"Samples from {len(set(combined_tracks['sample_name']))} different patients")
    
    # Track sample origins for coloring
    sample_names = combined_tracks['sample_name'].values
    unique_samples = list(set(sample_names))
    
    # Use a more distinctive color palette with better contrast
    if len(unique_samples) <= 10:
        # Use qualitative colors for better distinction
        distinct_colors = ['#e41a1c', '#377eb8', '#4daf4a', '#984ea3', '#ff7f00', 
                         '#ffff33', '#a65628', '#f781bf', '#999999', '#030b10']
        sample_colors = [distinct_colors[i % len(distinct_colors)] for i in range(len(unique_samples))]
    else:
        # For more than 10 samples, use tab20 which has better distinction
        sample_colors = plt.cm.tab20(np.linspace(0, 1, len(unique_samples)))
    
    sample_color_map = {sample: color for sample, color in zip(unique_samples, sample_colors)}
    
    # Initialize clustering results storage
    all_results = {}
    best_score = -float('inf')
    best_algorithm = None
    best_labels = None
    best_representation = "original"
    
    # Create different feature representations
    print(f"\nCreating feature representations...")
    representations = {'original': X_scaled}
    
    # Create scaled features comparison plot first
    create_scaled_features_comparison_plot(X_scaled, plots_dir, f"{dataset_name}_direct", sample_names, unique_samples, sample_color_map)
    
    # Add PCA representation
    X_pca = None  # Initialize to None in case PCA fails
    if X_scaled.shape[1] > 3 and X_scaled.shape[0] > 10:
        try:
            from sklearn.decomposition import PCA
            n_components = min(5, X_scaled.shape[1], X_scaled.shape[0] - 1)
            pca = PCA(n_components=n_components, random_state=42)
            X_pca = pca.fit_transform(X_scaled)
            representations['pca'] = X_pca
            print(f"  PCA created: {X_pca.shape[1]} components ({pca.explained_variance_ratio_.sum():.1%} variance)")
            
            # Create PCA comparison plot
            create_pca_comparison_plot_standalone(X_pca, plots_dir, f"{dataset_name}_direct", sample_names, unique_samples, sample_color_map)
            
            # Create PCA component interpretation for track clustering
            print(f"  Creating PCA component interpretation for track clustering...")
            pca_interpretation = create_pca_component_interpretation(
                pca, feature_cols, plots_dir, f"{dataset_name}_tracks_PCA"
            )
        except Exception as e:
            print(f"  PCA failed: {e}")
            X_pca = None
    
    # Add FastICA representation
    if X_scaled.shape[1] > 3 and X_scaled.shape[0] > 10:
        try:
            from sklearn.decomposition import FastICA
            n_components = min(5, X_scaled.shape[1], X_scaled.shape[0] - 1)
            ica = FastICA(n_components=n_components, random_state=42, max_iter=1000)
            X_ica = ica.fit_transform(X_scaled)
            representations['fastica'] = X_ica
            print(f"  FastICA created: {X_ica.shape[1]} independent components")
            
            # Create FastICA comparison plot
            create_fastica_comparison_plot(X_ica, plots_dir, f"{dataset_name}_direct", sample_names, unique_samples, sample_color_map)
        except Exception as e:
            print(f"  FastICA failed: {e}")
    
    # Add Kernel PCA representation
    if X_scaled.shape[1] > 3 and X_scaled.shape[0] > 10:
        try:
            from sklearn.decomposition import KernelPCA
            n_components = min(5, X_scaled.shape[1], X_scaled.shape[0] - 1)
            kpca = KernelPCA(n_components=n_components, kernel='cosine', gamma=1.0/X_scaled.shape[1], random_state=42)
            X_kpca = kpca.fit_transform(X_scaled)
            representations['kernelpca'] = X_kpca
            print(f"  Kernel PCA created: {X_kpca.shape[1]} kernel principal components")
            
            # Create Kernel PCA comparison plot
            create_kernelpca_comparison_plot(X_kpca, plots_dir, f"{dataset_name}_direct", sample_names, unique_samples, sample_color_map)
            
            # Kernel PCA component interpretation
            kernelpca_interpretation = create_kernelpca_feature_importance(X_scaled, X_kpca, feature_cols, plots_dir, f"{dataset_name}_tracks_KernelPCA")
        except Exception as e:
            print(f"  Kernel PCA failed: {e}")
    
    print(f"  Testing {len(representations)} representations: {list(representations.keys())}")
    
    # ==========================================================================
    # TEMPORARY TEST CONFIGURATION - REMOVE LATER!
    # Setting number of clusters equal to number of patients for testing
    # ==========================================================================
    n_patients = len(unique_samples)
    print(f"    TESTING MODE: Setting clusters = patients = {n_patients}")
    print("    *** THIS IS A TEST CONFIGURATION FOR DIRECT TRACK CLUSTERING - SHOULD BE REMOVED LATER ***")
    
    # Use number of patients as the fixed K for testing
    fixed_k_for_testing = n_patients
    
    # 1. Run clustering algorithms on each representation
    print(f"\nRunning K-means clustering on each representation...")
    
    # TESTING MODE: Skip elbow method entirely and use fixed K directly
    print(f"*** TESTING MODE: Skipping elbow method, using fixed K={fixed_k_for_testing} ***")
    optimal_k = fixed_k_for_testing
    elbow_results = None
    print(f"Fixed K = {optimal_k} (based on number of patients)")
    
    # Test K-means on each representation
    from sklearn.cluster import KMeans
    from sklearn.metrics import silhouette_score, calinski_harabasz_score, davies_bouldin_score
    
    # Test K-means with fixed k only
    k_range = [fixed_k_for_testing]
    
    for repr_name, X_repr in representations.items():
        print(f"\n  Testing Mini-Batch K-means on {repr_name} features ({X_repr.shape[1]} dimensions)...")
        
        # Determine batch size based on data size
        n_samples = X_repr.shape[0]
        batch_size = min(1000, max(100, n_samples // 10))  # Adaptive batch size
        print(f"    Using batch size: {batch_size} for {n_samples} samples")
        
        for k in k_range:
            try:
                from sklearn.cluster import MiniBatchKMeans
                # Always use full KMeans for best quality
                kmeans = KMeans(
                    n_clusters=k, 
                    random_state=42, 
                    n_init=25,
                    max_iter=300,
                    algorithm='lloyd'
                )
                labels_kmeans = kmeans.fit_predict(X_repr)
                
                sil_score = silhouette_score(X_repr, labels_kmeans)
                ch_score = calinski_harabasz_score(X_repr, labels_kmeans)
                db_score = davies_bouldin_score(X_repr, labels_kmeans)
                
                # Combined score
                score = sil_score + (ch_score / 1000) - db_score
                if k == optimal_k:
                    score += 0.1  # Bonus for elbow-suggested k
                
                result = {
                    'labels': labels_kmeans,
                    'score': score,
                    'sil_score': sil_score,
                    'ch_score': ch_score,
                    'db_score': db_score,
                    'n_clusters': k,
                    'algorithm': f'KMeans(k={k})',
                    'representation': repr_name,
                    'inertia': kmeans.inertia_
                }
                
                result_key = f'MiniBatchKMeans_{repr_name}_k{k}'
                all_results[result_key] = result
                print(f"    K={k}: Silhouette={sil_score:.3f}, CH={ch_score:.1f}, DB={db_score:.3f}, Score={score:.3f}")
                
                # Track overall best
                if score > best_score:
                    best_score = score
                    best_algorithm = f'{result["algorithm"]} on {repr_name}'
                    best_labels = labels_kmeans
                    best_representation = repr_name
                
            except Exception as e:
                print(f"    K={k}: Failed - {e}")
                continue
    
    # Print best result
    if best_algorithm:
        print(f"\n  ✓ Best K-means overall: {best_algorithm}, score={best_score:.3f}")
    else:
        # Fallback if all failed
        print("  All K-means attempts failed, using optimal_k on original features")
        kmeans = KMeans(n_clusters=optimal_k, random_state=42, n_init=25, max_iter=300)
        best_labels = kmeans.fit_predict(X_scaled)
        best_algorithm = f'KMeans(k={optimal_k}) on original'
        best_score = 0.0
        best_representation = "original"
    
    print(f"\nBest clustering algorithm: {best_algorithm} (score: {best_score:.3f})")
    
    # Create comprehensive visualization plots
    create_best_technique_plots_tracks(combined_tracks, feature_cols, all_results, plots_dir,
                                     X_scaled, X_pca, sample_names, unique_samples, sample_color_map)
    
    # Create UMAP and t-SNE visualizations for direct track clustering
    print("\n" + "="*60)
    print("CREATING UMAP AND t-SNE VISUALIZATIONS")
    print("="*60)
    
    # Create UMAP and t-SNE visualizations
    create_direct_clustering_umap_tsne_plots(X_scaled, X_pca, best_labels, sample_names, 
                                           unique_samples, sample_color_map, plots_dir, dataset_name)
    
    # ==========================================================================
    # REMINDER: REMOVE TEST CONFIGURATION!
    # This function is currently using K = number of patients for testing
    # Remove the test configuration before production use!
    # ==========================================================================
    print("\n*** REMINDER: Direct track clustering test configuration active - clusters = patients ***")
    print("*** Remove test configuration before production use! ***")


def create_pca_comparison_plot_standalone(pca_features, plots_dir, dataset_name, sample_names, unique_samples, sample_color_map):
    """
    Create a comprehensive plot comparing all combinations of the first 5 PCA components,
    colored by patient origin.
    """
    create_component_comparison_plot_generic(
        pca_features, plots_dir, dataset_name, sample_names, unique_samples, 
        sample_color_map, "PCA", "PC"
    )


def create_component_comparison_plot_generic(features, plots_dir, dataset_name, sample_names, unique_samples, sample_color_map, representation_name, component_prefix="Comp"):
    """
    Create a comprehensive plot comparing all combinations of the first 5 components for any representation,
    colored by patient origin. Uses a subset of data for visualization speed.
    
    Parameters:
    -----------
    features : np.ndarray
        Transformed features (PCA, FastICA, KernelPCA, etc.)
    plots_dir : Path
        Directory to save the plot
    dataset_name : str
        Name for the plot and file saving
    sample_names : np.ndarray
        Array of sample names for each data point
    unique_samples : list
        List of unique sample names
    sample_color_map : dict
        Mapping of sample names to colors
    representation_name : str
        Name of the representation (e.g., "PCA", "FastICA", "KernelPCA", "Scaled")
    component_prefix : str
        Prefix for component labels (e.g., "PC", "IC", "KC", "Dim")
    """
    import itertools
    import numpy as np
    import matplotlib.pyplot as plt
from utils import setup_plot_style
setup_plot_style('paper')
    
    # Use subset for visualization (speed optimization)
    n_total = len(features)
    max_viz_points = 5000  # Maximum points for visualization
    
    if n_total > max_viz_points:
        print(f"        Using subset of {max_viz_points}/{n_total} points for {representation_name} visualization (speed optimization)")
        # Stratified sampling to maintain sample proportions
        np.random.seed(42)  # For reproducibility
        
        # Get indices for each sample to maintain proportions
        subset_indices = []
        for sample in unique_samples:
            sample_mask = sample_names == sample
            sample_indices = np.where(sample_mask)[0]
            n_sample = len(sample_indices)
            
            if n_sample > 0:
                # Calculate proportion for this sample
                sample_proportion = n_sample / n_total
                n_sample_viz = max(1, int(sample_proportion * max_viz_points))
                
                # Randomly sample indices for this sample
                if n_sample_viz < n_sample:
                    sampled_indices = np.random.choice(sample_indices, n_sample_viz, replace=False)
                else:
                    sampled_indices = sample_indices
                
                subset_indices.extend(sampled_indices)
        
        subset_indices = np.array(subset_indices)
        features_viz = features[subset_indices]
        sample_names_viz = sample_names[subset_indices]
    else:
        print(f"        Using all {n_total} points for {representation_name} visualization")
        features_viz = features
        sample_names_viz = sample_names
    
    # Determine how many components to plot (up to 5)
    n_components = min(5, features_viz.shape[1])
    
    if n_components < 2:
        print(f"        Warning: Only {n_components} {representation_name} component(s) available, skipping comparison plot")
        return
    
    print(f"        Creating {representation_name} comparison plot for first {n_components} components colored by patient origin...")
    
    # Generate all unique combinations of 2 components
    component_pairs = list(itertools.combinations(range(n_components), 2))
    n_plots = len(component_pairs)
    
    # Calculate grid dimensions
    n_cols = min(4, n_plots)  # Max 4 columns
    n_rows = (n_plots + n_cols - 1) // n_cols  # Ceiling division
    
    # Create the figure
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(5*n_cols, 4*n_rows))
    fig.suptitle(f'{representation_name} Component Comparison - Colored by Patient Origin\n{dataset_name} Dataset (Viz subset: {len(features_viz)} points)', 
                 fontsize=FONT_SIZES['annotation'], fontweight='bold')
    
    # Handle case where we have only one row
    if n_rows == 1:
        axes = axes.reshape(1, -1) if n_plots > 1 else [axes]
    
    # Plot each combination colored by patient origin
    for idx, (comp1, comp2) in enumerate(component_pairs):
        row = idx // n_cols
        col = idx % n_cols
        
        if n_rows == 1:
            ax = axes[col] if n_plots > 1 else axes
        else:
            ax = axes[row, col]
        
        # Plot each patient group with different colors
        for sample in unique_samples:
            mask = sample_names_viz == sample
            count = np.sum(mask)
            if count > 0:  # Only plot if sample has points in subset
                ax.scatter(features_viz[mask, comp1], features_viz[mask, comp2], 
                          c=[sample_color_map[sample]], label=f'{sample} ({count})', 
                          alpha=0.7, s=30, edgecolors='white', linewidth=0.5)
        
        ax.set_xlabel(f'{component_prefix}{comp1+1}')
        ax.set_ylabel(f'{component_prefix}{comp2+1}')
        ax.set_title(f'{component_prefix}{comp1+1} vs {component_prefix}{comp2+1}')
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=FONT_SIZES['annotation'], loc='best')
    
    # Hide unused subplots
    for idx in range(n_plots, n_rows * n_cols):
        row = idx // n_cols
        col = idx % n_cols
        if n_rows == 1:
            if n_plots > 1:
                axes[col].set_visible(False)
        else:
            axes[row, col].set_visible(False)
    
    plt.tight_layout()
    
    # Save the plot
    plot_filename = f"{representation_name.lower()}_component_comparison_{dataset_name.replace(' ', '_')}_by_patient.png"
    plot_path = plots_dir / plot_filename
    plt.savefig(plot_path, dpi=300, bbox_inches='tight')
    plt.show()
    
    print(f"        {representation_name} component comparison plot saved to: {plot_path}")


def create_scaled_features_comparison_plot(scaled_features, plots_dir, dataset_name, sample_names, unique_samples, sample_color_map):
    """
    Create a comparison plot for the first 5 dimensions of scaled original features.
    """
    create_component_comparison_plot_generic(
        scaled_features, plots_dir, dataset_name, sample_names, unique_samples, 
        sample_color_map, "Scaled_Features", "Dim"
    )


def create_fastica_comparison_plot(ica_features, plots_dir, dataset_name, sample_names, unique_samples, sample_color_map):
    """
    Create a comparison plot for FastICA components.
    """
    create_component_comparison_plot_generic(
        ica_features, plots_dir, dataset_name, sample_names, unique_samples, 
        sample_color_map, "FastICA", "IC"
    )


def create_kernelpca_comparison_plot(kpca_features, plots_dir, dataset_name, sample_names, unique_samples, sample_color_map):
    """
    Create a comparison plot for Kernel PCA components.
    """
    create_component_comparison_plot_generic(
        kpca_features, plots_dir, dataset_name, sample_names, unique_samples, 
        sample_color_map, "KernelPCA", "KC"
    )


def create_best_technique_plots(combined_df, feature_cols, clustering_results, output_path, 
                               X_combined_scaled, X_combined_pca, X_combined_ica, X_combined_kpca,
                               sample_names, unique_samples, sample_color_map):
    """
    Create plots for the best result of each clustering technique across all approaches.
    
    Parameters:
    -----------
    combined_df : pd.DataFrame
        Combined ROI data
    feature_cols : list
        List of feature column names
    clustering_results : dict
        Dictionary containing all clustering results per approach
    output_path : Path
        Output directory
    X_combined_scaled : np.ndarray
        Scaled original features
    X_combined_pca : np.ndarray or None
        PCA-reduced features
    sample_names : np.ndarray
        Array of sample names
    unique_samples : list
        List of unique sample names
    sample_color_map : dict
        Mapping of sample names to colors
    """
    import matplotlib.pyplot as plt
from utils import setup_plot_style
setup_plot_style('paper')
    from sklearn.decomposition import PCA
    from sklearn.manifold import TSNE
    import umap
    import itertools
    import pandas as pd
    
    print("\n" + "="*60)
    print("CREATING PLOTS FOR BEST OF EACH CLUSTERING TECHNIQUE")
    print("="*60)
    
    # Create plots directory
    plots_dir = output_path / "best_technique_plots"
    plots_dir.mkdir(parents=True, exist_ok=True)
    
    # Find best result for each algorithm type across all approaches
    algorithm_best = {}
    
    for approach_name, approach_results in clustering_results.items():
        if approach_results:
            for alg_name, result in approach_results.items():
                if result and 'score' in result:
                    current_score = result.get('score', -1)
                    best_score_so_far = algorithm_best.get(alg_name, {}).get('score', -1)
                    
                    if current_score > best_score_so_far:
                        algorithm_best[alg_name] = {
                            'result': result,
                            'approach': approach_name,
                            'approach_data': X_combined_scaled if approach_name == 'original_features' 
                                           else X_combined_pca if approach_name == 'pca_features' 
                                           else X_combined_ica if approach_name == 'fastica_features'
                                           else X_combined_kpca if approach_name == 'kernelpca_features'
                                           else None
                        }
    
    print(f"Found best results for {len(algorithm_best)} clustering techniques:")
    for alg_name, alg_info in algorithm_best.items():
        result = alg_info['result']
        approach = alg_info['approach']
        print(f"  {alg_name}: score={result['score']:.3f} on {approach}")
    
    # Create plots for each best algorithm
    for alg_name, alg_info in algorithm_best.items():
        result = alg_info['result']
        approach = alg_info['approach']
        approach_data = alg_info['approach_data']
        
        if approach_data is None:
            print(f"  Skipping {alg_name} - no data available for {approach}")
            continue
            
        print(f"\nCreating plots for best {alg_name} result (from {approach})...")
        
        labels = result['labels']
        n_clusters = result['n_clusters']
        
        # Create comprehensive plot for this algorithm
        fig, axes = plt.subplots(2, 2, figsize=(16, 12))
        fig.suptitle(f'Best {alg_name} Clustering Result\n'
                    f'Approach: {approach.replace("_", " ").title()}, '
                    f'Clusters: {n_clusters}, Score: {result["score"]:.3f}', 
                    fontsize=FONT_SIZES['annotation'], fontweight='bold')
        
        # Plot 1: PCA view
        if approach_data.shape[1] >= 2:
            pca_2d = PCA(n_components=2, random_state=42)
            X_pca_2d = pca_2d.fit_transform(approach_data)
            
            unique_labels = np.unique(labels)
            colors = plt.cm.tab10(np.linspace(0, 1, len(unique_labels)))
            
            for i, label in enumerate(unique_labels):
                mask = labels == label
                label_name = f'Cluster {label}' if label != -1 else 'Noise'
                color = 'gray' if label == -1 else colors[i % len(colors)]
                axes[0, 0].scatter(X_pca_2d[mask, 0], X_pca_2d[mask, 1], 
                                 c=[color], label=label_name, s=60, alpha=0.7)
            
            axes[0, 0].set_xlabel(f'PC1 ({pca_2d.explained_variance_ratio_[0]:.1%} var)')
            axes[0, 0].set_ylabel(f'PC2 ({pca_2d.explained_variance_ratio_[1]:.1%} var)')
            axes[0, 0].set_title('PCA View - Colored by Cluster')
            axes[0, 0].legend(bbox_to_anchor=(1.05, 1), loc='upper left', fontsize=FONT_SIZES['annotation'])
            axes[0, 0].grid(True, alpha=0.3)
        else:
            axes[0, 0].text(0.5, 0.5, 'Insufficient dimensions\nfor PCA visualization', 
                           ha='center', va='center', transform=axes[0, 0].transAxes)
            axes[0, 0].set_title('PCA View - Not Available')
        
        # Plot 2: Sample-colored PCA view
        if approach_data.shape[1] >= 2:
            for sample in unique_samples:
                mask = sample_names == sample
                color = sample_color_map[sample]
                axes[0, 1].scatter(X_pca_2d[mask, 0], X_pca_2d[mask, 1], 
                                 c=[color], label=sample, s=60, alpha=0.7)
            
            axes[0, 1].set_xlabel(f'PC1 ({pca_2d.explained_variance_ratio_[0]:.1%} var)')
            axes[0, 1].set_ylabel(f'PC2 ({pca_2d.explained_variance_ratio_[1]:.1%} var)')
            axes[0, 1].set_title('PCA View - Colored by Sample')
            axes[0, 1].legend(bbox_to_anchor=(1.05, 1), loc='upper left', fontsize=FONT_SIZES['annotation'])
            axes[0, 1].grid(True, alpha=0.3)
        else:
            axes[0, 1].text(0.5, 0.5, 'Insufficient dimensions\nfor PCA visualization', 
                           ha='center', va='center', transform=axes[0, 1].transAxes)
            axes[0, 1].set_title('PCA View (Sample-colored) - Not Available')
        
        # Plot 3: Cluster distribution
        unique_labels, counts = np.unique(labels, return_counts=True)
        label_names = [f'Cluster {i}' if i != -1 else 'Noise' for i in unique_labels]
        colors_bar = ['gray' if i == -1 else colors[j % len(colors)] for j, i in enumerate(unique_labels)]
        
        bars = axes[1, 0].bar(range(len(unique_labels)), counts, color=colors_bar, alpha=0.8)
        axes[1, 0].set_xlabel('Cluster ID')
        axes[1, 0].set_ylabel('Number of ROIs')
        axes[1, 0].set_title('Cluster Size Distribution')
        axes[1, 0].set_xticks(range(len(unique_labels)))
        axes[1, 0].set_xticklabels(label_names, rotation=45)
        axes[1, 0].grid(True, alpha=0.3)
        
        # Add count labels on bars
        for bar, count in zip(bars, counts):
            height = bar.get_height()
            axes[1, 0].annotate(f'{count}', xy=(bar.get_x() + bar.get_width() / 2, height),
                              xytext=(0, 3), textcoords="offset points", ha='center', va='bottom')
        
        # Plot 4: Sample distribution per cluster
        sample_cluster_data = []
        for sample in unique_samples:
            sample_mask = sample_names == sample
            sample_labels = labels[sample_mask]
            for label in unique_labels:
                count = np.sum(sample_labels == label)
                sample_cluster_data.append({
                    'sample': sample,
                    'cluster': f'Cluster {label}' if label != -1 else 'Noise',
                    'count': count
                })
        
        if sample_cluster_data:
            import pandas as pd
            sample_cluster_df = pd.DataFrame(sample_cluster_data)
            pivot_df = sample_cluster_df.pivot(index='sample', columns='cluster', values='count').fillna(0)
            
            im = axes[1, 1].imshow(pivot_df.values, cmap='Blues', aspect='auto')
            axes[1, 1].set_xticks(range(len(pivot_df.columns)))
            axes[1, 1].set_xticklabels(pivot_df.columns, rotation=45)
            axes[1, 1].set_yticks(range(len(pivot_df.index)))
            axes[1, 1].set_yticklabels(pivot_df.index)
            axes[1, 1].set_title('Sample-Cluster Distribution')
            
            # Add count annotations
            for i in range(len(pivot_df.index)):
                for j in range(len(pivot_df.columns)):
                    count = int(pivot_df.iloc[i, j])
                    if count > 0:
                        axes[1, 1].text(j, i, str(count), ha='center', va='center',
                                       color='white' if count > pivot_df.values.max()/2 else 'black')
            
            plt.colorbar(im, ax=axes[1, 1])
        else:
            axes[1, 1].text(0.5, 0.5, 'No sample distribution\ndata available', 
                           ha='center', va='center', transform=axes[1, 1].transAxes)
            axes[1, 1].set_title('Sample-Cluster Distribution - Not Available')
        
        plt.tight_layout()
        
        # Save plot
        safe_alg_name = alg_name.lower().replace('-', '_').replace(' ', '_')
        safe_approach = approach.lower().replace('_', '')
        plot_path = plots_dir / f"best_{safe_alg_name}_{safe_approach}_clustering.png"
        plt.savefig(plot_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"    ✓ Saved plot: {plot_path}")
        
        # Also save individual cluster assignments for this algorithm
        alg_result_df = combined_df[['sample', 'roi_name', 'full_roi_name']].copy()
        alg_result_df['cluster_id'] = labels
        alg_result_df['algorithm'] = alg_name
        alg_result_df['approach'] = approach
        alg_result_df['score'] = result['score']
        
        csv_path = plots_dir / f"best_{safe_alg_name}_{safe_approach}_assignments.csv"
        alg_result_df.to_csv(csv_path, index=False)
        print(f"    ✓ Saved assignments: {csv_path}")
    
    print(f"\nBest technique plots saved to: {plots_dir}")


def create_approach_comparison_plots(X_scaled, X_pca, clustering_results, sample_names, unique_samples, 
                                   sample_color_map, plots_dir, dataset_name, pca_reducer):
    """Create comprehensive comparison plots between original and PCA-based clustering."""
    import matplotlib.pyplot as plt
from utils import setup_plot_style
setup_plot_style('paper')
    import seaborn as sns
    from sklearn.decomposition import PCA
    from sklearn.manifold import TSNE
    import umap
    
    print(f"\nCreating approach comparison visualizations...")
    
    # Create PCA visualization for both feature spaces
    pca_viz = PCA(n_components=2, random_state=42)
    X_scaled_pca2d = pca_viz.fit_transform(X_scaled)
    X_pca_pca2d = PCA(n_components=2, random_state=42).fit_transform(X_pca)
    
    # Find best results for each approach
    best_original = None
    best_pca = None
    
    if clustering_results['original_features']:
        best_original_score = max(r['score'] for r in clustering_results['original_features'].values())
        best_original = next(r for r in clustering_results['original_features'].values() if r['score'] == best_original_score)
        best_original_name = next(name for name, r in clustering_results['original_features'].items() if r['score'] == best_original_score)
    
    if clustering_results['pca_features']:
        best_pca_score = max(r['score'] for r in clustering_results['pca_features'].values())
        best_pca = next(r for r in clustering_results['pca_features'].values() if r['score'] == best_pca_score)
        best_pca_name = next(name for name, r in clustering_results['pca_features'].items() if r['score'] == best_pca_score)
    
    # Create comparison plot
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    fig.suptitle(f'Clustering Approach Comparison - {dataset_name} Dataset', fontsize=FONT_SIZES['annotation'])
    
    # Plot 1: Original features clustering result
    if best_original is not None:
        labels = best_original['labels']
        unique_labels = np.unique(labels)
        colors = plt.cm.tab10(np.linspace(0, 1, len(unique_labels)))
        
        for i, label in enumerate(unique_labels):
            mask = labels == label
            if label == -1:
                axes[0,0].scatter(X_scaled_pca2d[mask, 0], X_scaled_pca2d[mask, 1], c='gray', alpha=0.4, s=20, label='Noise')
            else:
                axes[0,0].scatter(X_scaled_pca2d[mask, 0], X_scaled_pca2d[mask, 1], c=[colors[i]], alpha=0.7, s=25, 
                                label=f'Cluster {label}')
        
        axes[0,0].set_title(f'Original Features ({X_scaled.shape[1]}D)\n{best_original_name}: {best_original["n_clusters"]} clusters, Score: {best_original["score"]:.3f}')
        axes[0,0].set_xlabel(f'PC1 ({pca_viz.explained_variance_ratio_[0]:.1%})')
        axes[0,0].set_ylabel(f'PC2 ({pca_viz.explained_variance_ratio_[1]:.1%})')
        axes[0,0].legend(bbox_to_anchor=(1.05, 1), loc='upper left', fontsize=FONT_SIZES['annotation'])
        axes[0,0].grid(True, alpha=0.3)
    
    # Plot 2: PCA features clustering result
    if best_pca is not None:
        labels = best_pca['labels']
        unique_labels = np.unique(labels)
        colors = plt.cm.tab10(np.linspace(0, 1, len(unique_labels)))
        
        for i, label in enumerate(unique_labels):
            mask = labels == label
            if label == -1:
                axes[0,1].scatter(X_pca_pca2d[mask, 0], X_pca_pca2d[mask, 1], c='gray', alpha=0.4, s=20, label='Noise')
            else:
                axes[0,1].scatter(X_pca_pca2d[mask, 0], X_pca_pca2d[mask, 1], c=[colors[i]], alpha=0.7, s=25, 
                                label=f'Cluster {label}')
        
        axes[0,1].set_title(f'PCA Features ({X_pca.shape[1]}D)\n{best_pca_name}: {best_pca["n_clusters"]} clusters, Score: {best_pca["score"]:.3f}')
        axes[0,1].set_xlabel('PC1 of PCA features')
        axes[0,1].set_ylabel('PC2 of PCA features')
        axes[0,1].legend(bbox_to_anchor=(1.05, 1), loc='upper left', fontsize=FONT_SIZES['annotation'])
        axes[0,1].grid(True, alpha=0.3)
    
    # Plot 3: Patient origins on original features
    for i, sample in enumerate(unique_samples):
        mask = sample_names == sample
        count = np.sum(mask)
        axes[1,0].scatter(X_scaled_pca2d[mask, 0], X_scaled_pca2d[mask, 1], 
                        c=[sample_color_map[sample]], label=f'{sample} ({count})', alpha=0.7, s=25)
    
    axes[1,0].set_title('Patient Origins - Original Feature Space')
    axes[1,0].set_xlabel(f'PC1 ({pca_viz.explained_variance_ratio_[0]:.1%})')
    axes[1,0].set_ylabel(f'PC2 ({pca_viz.explained_variance_ratio_[1]:.1%})')
    axes[1,0].legend(bbox_to_anchor=(1.05, 1), loc='upper left', fontsize=FONT_SIZES['annotation'])
    axes[1,0].grid(True, alpha=0.3)
    
    # Plot 4: Performance comparison table
    axes[1,1].axis('off')
    
    # Create performance table
    comparison_data = []
    
    for approach_name, results in clustering_results.items():
        for alg_name, result in results.items():
            comparison_data.append({
                'Approach': approach_name.replace('_', ' ').title(),
                'Algorithm': alg_name,
                'Clusters': result['n_clusters'],
                'Score': f"{result['score']:.3f}",
                'Silhouette': f"{result.get('sil_score', 0):.3f}" if 'sil_score' in result else 'N/A'
            })
    
    if comparison_data:
        import pandas as pd
        df = pd.DataFrame(comparison_data)
        table = axes[1,1].table(cellText=df.values, colLabels=df.columns, cellLoc='center', loc='center')
        table.auto_set_font_size(False)
        table.set_fontsize(9)
        table.scale(1.2, 1.5)
        
        # Style the table
        for i in range(len(df.columns)):
            table[(0, i)].set_facecolor('#40466e')
            table[(0, i)].set_text_props(weight='bold', color='white')
        
        axes[1,1].set_title('Performance Comparison', fontsize=FONT_SIZES['label'])
    
    plt.tight_layout()
    plot_path = plots_dir / f"{dataset_name}_approach_comparison.png"
    plt.savefig(plot_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"  Saved approach comparison: {plot_path}")
    
    # Create detailed algorithm comparison for each approach
    for approach_name, results in clustering_results.items():
        if results:
            create_all_track_clustering_plots(X_scaled if approach_name == 'original_features' else X_pca, 
                                            results, sample_names, unique_samples, sample_color_map, 
                                            plots_dir, f"{dataset_name}_{approach_name}")



    
    output_path = Path(output_folder)
    plots_dir = output_path / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)
    
    print(f"\n" + "="*60)
    print("CLUSTERING ALL TRACKS DIRECTLY")
    print("="*60)
    
    # Prepare feature matrix
    X = combined_tracks[feature_cols].values
    
    # Handle NaN/inf values
    X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
    
    # Standardize features
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    print(f"Feature matrix shape: {X_scaled.shape}")
    print(f"Samples from {len(set(combined_tracks['sample_name']))} different patients")
    
    # Track sample origins for coloring
    sample_names = combined_tracks['sample_name'].values
    unique_samples = list(set(sample_names))
    sample_colors = plt.cm.Set3(np.linspace(0, 1, len(unique_samples)))
    sample_color_map = {sample: color for sample, color in zip(unique_samples, sample_colors)}
    
    # 1. PCA PREPARATION
    print(f"\nPreparing PCA-reduced features...")
    
    # Determine optimal number of PCA components (95% variance explained)
    pca_full = PCA(random_state=42)
    pca_full.fit(X_scaled)
    cumsum_var = np.cumsum(pca_full.explained_variance_ratio_)
    n_components_95 = np.argmax(cumsum_var >= 0.95) + 1
    n_components_90 = np.argmax(cumsum_var >= 0.90) + 1
    
    print(f"  PCA components for 90% variance: {n_components_90}")
    print(f"  PCA components for 95% variance: {n_components_95}")
    
    # Use 95% variance for PCA clustering
    pca_reducer = PCA(n_components=n_components_95, random_state=42)
    X_pca = pca_reducer.fit_transform(X_scaled)
    
    print(f"  PCA-reduced matrix shape: {X_pca.shape}")
    print(f"  Explained variance ratio: {pca_reducer.explained_variance_ratio_.sum():.3f}")
    
    # Create PCA component comparison plot
    create_pca_comparison_plot_standalone(X_pca, plots_dir, f"{dataset_name}_tracks", sample_names, unique_samples, sample_color_map)
    
    # Create scaled features comparison plot
    create_scaled_features_comparison_plot(X_scaled, plots_dir, f"{dataset_name}_tracks", sample_names, unique_samples, sample_color_map)
    
    # 2. RUN CLUSTERING ON ALL FEATURE SPACES
    print(f"\n" + "="*60)
    print("CLUSTERING COMPARISON: ORIGINAL vs PCA")
    print("="*60)
    
    # Store results for all approaches
    clustering_results = {
        'original_features': {},
        'pca_features': {}
    }
    
    # Run clustering on original features
    print(f"\n1. CLUSTERING ON ORIGINAL FEATURES ({X_scaled.shape[1]} dimensions)")
    print("-" * 50)
    original_results = run_clustering_algorithms(X_scaled, sample_names, unique_samples, plots_dir, dataset_name, "original")
    clustering_results['original_features'] = original_results
    
    # Run clustering on PCA features  
    print(f"\n2. CLUSTERING ON PCA FEATURES ({X_pca.shape[1]} dimensions)")
    print("-" * 50)
    pca_results = run_clustering_algorithms(X_pca, sample_names, unique_samples, plots_dir, dataset_name, "pca")
    clustering_results['pca_features'] = pca_results
    
    # 3. FIND BEST OVERALL APPROACH
    best_overall_score = -1
    best_overall_approach = None
    best_overall_algorithm = None
    best_overall_labels = None
    
    for approach_name, results in clustering_results.items():
        if results:  # Skip None results
            for alg_name, result in results.items():
                if result['score'] > best_overall_score:
                    best_overall_score = result['score']
                    best_overall_approach = approach_name
                    best_overall_algorithm = alg_name
                    best_overall_labels = result['labels']
    
    print(f"\n" + "="*60)
    print("BEST OVERALL RESULT")
    print("="*60)
    print(f"Best approach: {best_overall_approach}")
    print(f"Best algorithm: {best_overall_algorithm}")
    print(f"Best score: {best_overall_score:.3f}")
    
    # 5. CREATE COMPREHENSIVE VISUALIZATIONS
    print(f"\n" + "="*60)
    print("CREATING COMPREHENSIVE VISUALIZATIONS")
    print("="*60)
    
    # Create best technique plots for each algorithm type
    create_best_technique_plots_tracks(combined_tracks, feature_cols, clustering_results, 
                                     output_path, X_scaled, X_pca,
                                     sample_names, unique_samples, sample_color_map)
    
    # Create combined comparison plots
    try:
        print("  Creating combined plots...")
        
        # Select the best X features for plotting based on the best approach
        if best_overall_approach == 'original_features':
            X_best = X_scaled
            approach_name = "Original Features"
        elif best_overall_approach == 'pca_features':
            X_best = X_pca  
            approach_name = "PCA Features"
        else:
            X_best = X_scaled
            approach_name = "Original Features"
        
        # Create the combined plots using the best result
        combined_df = combined_tracks.copy()
        combined_df['cluster'] = best_overall_labels
        
        create_combined_plots(X_best, best_overall_labels, best_overall_algorithm, 
                            f"Best Track Clustering ({approach_name})", plots_dir,
                            sample_names, len(combined_tracks), 'track_clustering')
        
    except Exception as e:
        print(f"  Combined plots creation failed: {e}")
        import traceback
        traceback.print_exc()
    
    # Create dedicated t-SNE and UMAP comparison plots for track clustering
    try:
        print("  Creating track clustering t-SNE and UMAP visualizations...")
        create_patient_colored_tsne_umap(X_best, sample_names, unique_samples, 
                                       sample_color_map, plots_dir, 
                                       f"{dataset_name} Direct Track Clustering", 
                                       f"({approach_name})")
        print("  ✅ Track clustering t-SNE and UMAP plots completed")
        
    except Exception as e:
        print(f"  Track clustering t-SNE and UMAP creation failed: {e}")
        import traceback
        traceback.print_exc()
    
    # 6. SAVE RESULTS
    results_df = combined_tracks.copy()
    
    # Add clustering results for all approaches
    for approach_name, results in clustering_results.items():
        if results:  # Skip None results
            for alg_name, result in results.items():
                results_df[f'cluster_{approach_name}_{alg_name}'] = result['labels']
    
    # Save comprehensive results
    results_path = output_path / f"{dataset_name}_direct_track_clustering_results.csv"
    results_df.to_csv(results_path, index=False)
    
    # Save summary
    summary = {
        'dataset': dataset_name,
        'total_tracks': len(combined_tracks),
        'total_samples': len(unique_samples),
        'samples': unique_samples,
        'feature_count': len(feature_cols),
        'pca_components': X_pca.shape[1],
        'pca_variance_explained': float(pca_reducer.explained_variance_ratio_.sum()),
        'best_overall_approach': best_overall_approach,
        'best_overall_algorithm': best_overall_algorithm,
        'best_overall_score': best_overall_score,
        'clustering_results': {}
    }
    
    # Add results for all approaches
    for approach_name, results in clustering_results.items():
        if results:  # Skip None results
            summary['clustering_results'][approach_name] = {}
            for alg_name, result in results.items():
                summary['clustering_results'][approach_name][alg_name] = {
                    'n_clusters': result['n_clusters'],
                    'score': result['score'],
                    'algorithm_detail': result['algorithm']
                }
                if 'noise_ratio' in result:
                    summary['clustering_results'][approach_name][alg_name]['noise_ratio'] = result['noise_ratio']
                if 'elbow_suggested' in result:
                    summary['clustering_results'][approach_name][alg_name]['elbow_suggested'] = result['elbow_suggested']
    
    summary_path = output_path / f"{dataset_name}_clustering_summary.json"
    import json
    with open(summary_path, 'w') as f:
        json.dump(summary, f, indent=2)
    
    print(f"\nResults saved:")
    print(f"  - Full results: {results_path}")
    print(f"  - Summary: {summary_path}")
    print(f"  - Plots: {plots_dir}")
    
    return summary


def create_direct_clustering_umap_tsne_plots(X_scaled, X_pca, cluster_labels, sample_names, 
                                           unique_samples, sample_color_map, plots_dir, dataset_name):
    """
    Create UMAP and t-SNE visualizations for direct track clustering.
    
    Parameters:
    -----------
    X_scaled : np.ndarray
        Standardized feature matrix
    X_pca : np.ndarray
        PCA-transformed features
    cluster_labels : np.ndarray
        Cluster assignments from best clustering algorithm
    sample_names : np.ndarray
        Sample/patient names for each track
    unique_samples : list
        List of unique sample names
    sample_color_map : dict
        Color mapping for samples
    plots_dir : Path
        Directory to save plots
    dataset_name : str
        Name of the dataset for plot titles
    """
    from sklearn.manifold import TSNE
    import umap
    import matplotlib.pyplot as plt
from utils import setup_plot_style
setup_plot_style('paper')
    import numpy as np
    
    print("  Creating UMAP and t-SNE visualizations for direct track clustering...")
    
    # For t-SNE, use sampling to avoid computational issues with large datasets
    max_tsne_points = 10000  # Maximum points for t-SNE
    n_total = len(X_scaled)
    
    if n_total > max_tsne_points:
        print(f"    Using stratified sample of {max_tsne_points}/{n_total} tracks for t-SNE (performance optimization)")
        
        # Stratified sampling to maintain sample proportions
        np.random.seed(42)  # For reproducibility
        subset_indices = []
        
        for sample in unique_samples:
            sample_mask = sample_names == sample
            sample_indices = np.where(sample_mask)[0]
            n_sample = len(sample_indices)
            
            if n_sample > 0:
                # Calculate proportion for this sample
                sample_proportion = n_sample / n_total
                n_sample_viz = max(10, int(sample_proportion * max_tsne_points))  # At least 10 points per sample
                
                # Randomly sample indices for this sample
                if n_sample_viz < n_sample:
                    sampled_indices = np.random.choice(sample_indices, n_sample_viz, replace=False)
                else:
                    sampled_indices = sample_indices
                
                subset_indices.extend(sampled_indices)
        
        subset_indices = np.array(subset_indices[:max_tsne_points])  # Limit to max_tsne_points
        
        # Create subset data for t-SNE
        X_scaled_tsne = X_scaled[subset_indices]
        X_pca_tsne = X_pca[subset_indices] if X_pca is not None else None
        cluster_labels_tsne = cluster_labels[subset_indices]
        sample_names_tsne = sample_names[subset_indices]
        
        print(f"    t-SNE subset: {len(X_scaled_tsne)} tracks")
    else:
        print(f"    Using all {n_total} tracks for t-SNE")
        X_scaled_tsne = X_scaled
        X_pca_tsne = X_pca
        cluster_labels_tsne = cluster_labels
        sample_names_tsne = sample_names
    
    # For UMAP, use all data points (UMAP handles large datasets better)
    print(f"    Using all {n_total} tracks for UMAP")
    
    # Create the visualization figure
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    fig.suptitle(f'UMAP and t-SNE Visualizations - Direct Track Clustering\n{dataset_name} Dataset', 
                 fontsize=FONT_SIZES['annotation'], fontweight='bold')
    
    # Color maps for different visualization types
    cluster_colors = plt.cm.Set3(np.linspace(0, 1, len(np.unique(cluster_labels))))
    
    # --- UMAP Visualizations (Top Row) ---
    print("    Computing UMAP embeddings...")
    
    # UMAP on original scaled features - colored by sample
    try:
        umap_original = umap.UMAP(n_neighbors=15, min_dist=0.1, metric='euclidean', random_state=42)
        X_umap_original = umap_original.fit_transform(X_scaled)
        
        # Plot UMAP original features colored by sample
        ax = axes[0, 0]
        for i, sample in enumerate(unique_samples):
            mask = sample_names == sample
            ax.scatter(X_umap_original[mask, 0], X_umap_original[mask, 1], 
                      c=[sample_color_map[sample]], label=sample, alpha=0.7, s=20)
        ax.set_title('UMAP (Original Features)\nColored by Sample', fontsize=FONT_SIZES['label'], fontweight='bold')
        ax.set_xlabel('UMAP 1')
        ax.set_ylabel('UMAP 2')
        ax.legend(bbox_to_anchor=(1.05, 1), loc='upper left', fontsize=FONT_SIZES['annotation'])
        ax.grid(True, alpha=0.3)
        
        # Plot UMAP original features colored by cluster
        ax = axes[0, 1]
        for cluster_id in np.unique(cluster_labels):
            mask = cluster_labels == cluster_id
            ax.scatter(X_umap_original[mask, 0], X_umap_original[mask, 1], 
                      c=[cluster_colors[cluster_id]], label=f'Cluster {cluster_id}', alpha=0.7, s=20)
        ax.set_title('UMAP (Original Features)\nColored by Cluster', fontsize=FONT_SIZES['label'], fontweight='bold')
        ax.set_xlabel('UMAP 1')
        ax.set_ylabel('UMAP 2')
        ax.legend(bbox_to_anchor=(1.05, 1), loc='upper left', fontsize=FONT_SIZES['annotation'])
        ax.grid(True, alpha=0.3)
        
    except Exception as e:
        print(f"    Warning: UMAP on original features failed: {e}")
        axes[0, 0].text(0.5, 0.5, f'UMAP (Original) Failed:\n{str(e)[:50]}...', 
                       ha='center', va='center', transform=axes[0, 0].transAxes)
        axes[0, 1].text(0.5, 0.5, f'UMAP (Original) Failed:\n{str(e)[:50]}...', 
                       ha='center', va='center', transform=axes[0, 1].transAxes)
    
    # UMAP on PCA features - colored by cluster
    if X_pca is not None:
        try:
            umap_pca = umap.UMAP(n_neighbors=15, min_dist=0.1, metric='euclidean', random_state=42)
            X_umap_pca = umap_pca.fit_transform(X_pca)
            
            ax = axes[0, 2]
            for cluster_id in np.unique(cluster_labels):
                mask = cluster_labels == cluster_id
                ax.scatter(X_umap_pca[mask, 0], X_umap_pca[mask, 1], 
                          c=[cluster_colors[cluster_id]], label=f'Cluster {cluster_id}', alpha=0.7, s=20)
            ax.set_title('UMAP (PCA Features)\nColored by Cluster', fontsize=FONT_SIZES['label'], fontweight='bold')
            ax.set_xlabel('UMAP 1')
            ax.set_ylabel('UMAP 2')
            ax.legend(bbox_to_anchor=(1.05, 1), loc='upper left', fontsize=FONT_SIZES['annotation'])
            ax.grid(True, alpha=0.3)
            
        except Exception as e:
            print(f"    Warning: UMAP on PCA features failed: {e}")
            axes[0, 2].text(0.5, 0.5, f'UMAP (PCA) Failed:\n{str(e)[:50]}...', 
                           ha='center', va='center', transform=axes[0, 2].transAxes)
    else:
        axes[0, 2].text(0.5, 0.5, 'PCA features\nnot available', 
                       ha='center', va='center', transform=axes[0, 2].transAxes)
    
    # --- t-SNE Visualizations (Bottom Row) ---
    print("    Computing t-SNE embeddings...")
    
    # t-SNE on original scaled features (subset) - colored by sample
    try:
        tsne_original = TSNE(n_components=2, perplexity=30, learning_rate=200, 
                           n_iter=1000, random_state=42, n_jobs=1)
        X_tsne_original = tsne_original.fit_transform(X_scaled_tsne)
        
        # Plot t-SNE original features colored by sample
        ax = axes[1, 0]
        for i, sample in enumerate(unique_samples):
            mask = sample_names_tsne == sample
            if np.any(mask):
                ax.scatter(X_tsne_original[mask, 0], X_tsne_original[mask, 1], 
                          c=[sample_color_map[sample]], label=sample, alpha=0.7, s=20)
        ax.set_title(f't-SNE (Original Features)\nColored by Sample\n(Subset: {len(X_scaled_tsne)} tracks)', 
                    fontsize=FONT_SIZES['label'], fontweight='bold')
        ax.set_xlabel('t-SNE 1')
        ax.set_ylabel('t-SNE 2')
        ax.legend(bbox_to_anchor=(1.05, 1), loc='upper left', fontsize=FONT_SIZES['annotation'])
        ax.grid(True, alpha=0.3)
        
        # Plot t-SNE original features colored by cluster
        ax = axes[1, 1]
        for cluster_id in np.unique(cluster_labels_tsne):
            mask = cluster_labels_tsne == cluster_id
            ax.scatter(X_tsne_original[mask, 0], X_tsne_original[mask, 1], 
                      c=[cluster_colors[cluster_id]], label=f'Cluster {cluster_id}', alpha=0.7, s=20)
        ax.set_title(f't-SNE (Original Features)\nColored by Cluster\n(Subset: {len(X_scaled_tsne)} tracks)', 
                    fontsize=FONT_SIZES['label'], fontweight='bold')
        ax.set_xlabel('t-SNE 1')
        ax.set_ylabel('t-SNE 2')
        ax.legend(bbox_to_anchor=(1.05, 1), loc='upper left', fontsize=FONT_SIZES['annotation'])
        ax.grid(True, alpha=0.3)
        
    except Exception as e:
        print(f"    Warning: t-SNE on original features failed: {e}")
        axes[1, 0].text(0.5, 0.5, f't-SNE (Original) Failed:\n{str(e)[:50]}...', 
                       ha='center', va='center', transform=axes[1, 0].transAxes)
        axes[1, 1].text(0.5, 0.5, f't-SNE (Original) Failed:\n{str(e)[:50]}...', 
                       ha='center', va='center', transform=axes[1, 1].transAxes)
    
    # t-SNE on PCA features (subset) - colored by cluster
    if X_pca_tsne is not None:
        try:
            tsne_pca = TSNE(n_components=2, perplexity=30, learning_rate=200, 
                          n_iter=1000, random_state=42, n_jobs=1)
            X_tsne_pca = tsne_pca.fit_transform(X_pca_tsne)
            
            ax = axes[1, 2]
            for cluster_id in np.unique(cluster_labels_tsne):
                mask = cluster_labels_tsne == cluster_id
                ax.scatter(X_tsne_pca[mask, 0], X_tsne_pca[mask, 1], 
                          c=[cluster_colors[cluster_id]], label=f'Cluster {cluster_id}', alpha=0.7, s=20)
            ax.set_title(f't-SNE (PCA Features)\nColored by Cluster\n(Subset: {len(X_pca_tsne)} tracks)', 
                        fontsize=FONT_SIZES['label'], fontweight='bold')
            ax.set_xlabel('t-SNE 1')
            ax.set_ylabel('t-SNE 2')
            ax.legend(bbox_to_anchor=(1.05, 1), loc='upper left', fontsize=FONT_SIZES['annotation'])
            ax.grid(True, alpha=0.3)
            
        except Exception as e:
            print(f"    Warning: t-SNE on PCA features failed: {e}")
            axes[1, 2].text(0.5, 0.5, f't-SNE (PCA) Failed:\n{str(e)[:50]}...', 
                           ha='center', va='center', transform=axes[1, 2].transAxes)
    else:
        axes[1, 2].text(0.5, 0.5, 'PCA features\nnot available', 
                       ha='center', va='center', transform=axes[1, 2].transAxes)
    
    # Adjust layout and save
    plt.tight_layout()
    
    # Save the plot
    output_path = plots_dir / f"{dataset_name}_direct_clustering_umap_tsne.png"
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"    UMAP and t-SNE visualizations saved to: {output_path}")
    print("  ✓ UMAP and t-SNE visualizations completed!")


def create_best_technique_plots_tracks(combined_tracks, feature_cols, clustering_results, output_path, 
                                      X_scaled, X_pca,
                                      sample_names, unique_samples, sample_color_map):
    """
    Create plots for the best result of each clustering technique for track clustering.
    """
    import matplotlib.pyplot as plt
from utils import setup_plot_style
setup_plot_style('paper')
    from sklearn.decomposition import PCA
    from sklearn.manifold import TSNE
    import umap
    
    print("\n" + "="*60)
    print("CREATING PLOTS FOR BEST OF EACH TRACK CLUSTERING TECHNIQUE")
    print("="*60)
    
    # Create plots directory
    plots_dir = output_path / "best_technique_plots"
    plots_dir.mkdir(parents=True, exist_ok=True)
    
    # Find best result for each algorithm type across all approaches
    algorithm_best = {}
    
    for approach_name, approach_results in clustering_results.items():
        if not approach_results:  # Skip None results
            continue
            
        for alg_name, result in approach_results.items():
            # Extract base algorithm name (e.g., "K-means" from "K-means(k=4)")
            base_alg = alg_name.split('(')[0] if '(' in alg_name else alg_name
            
            if base_alg not in algorithm_best or result['score'] > algorithm_best[base_alg]['score']:
                algorithm_best[base_alg] = {
                    'result': result,
                    'approach': approach_name,
                    'full_alg_name': alg_name
                }
    
    print(f"Found best results for {len(algorithm_best)} algorithm types:")
    for alg, info in algorithm_best.items():
        print(f"  {alg}: {info['full_alg_name']} on {info['approach']} (score: {info['result']['score']:.3f})")
    
    # Create plots for each best algorithm
    for base_alg, info in algorithm_best.items():
        try:
            print(f"\nCreating plots for best {base_alg}...")
            
            result = info['result']
            approach = info['approach']
            labels = result['labels']
            
            # Select appropriate feature matrix
            if approach == 'original_features':
                X_plot = X_scaled
                approach_title = "Original Features"
            elif approach == 'pca_features':
                X_plot = X_pca
                approach_title = "PCA Features"
            else:
                print(f"  Skipping {base_alg}: unsupported approach {approach}")
                continue
            
            # Create comprehensive plots for this algorithm
            create_dimensionality_plots(X_plot, labels, info['full_alg_name'], 
                                      f"Best {base_alg} ({approach_title})", 
                                      plots_dir, sample_names, len(combined_tracks), 'track_clustering')
            
            # Create algorithm-specific analysis plots
            create_track_clustering_analysis_plots(X_plot, labels, combined_tracks, sample_names, 
                                                 unique_samples, sample_color_map, 
                                                 base_alg, info['full_alg_name'], approach_title, 
                                                 plots_dir, result)
            
        except Exception as e:
            print(f"  Error creating plots for {base_alg}: {e}")
            import traceback
            traceback.print_exc()
            continue
    
    print(f"\nBest technique plots saved to: {plots_dir}")


def create_track_clustering_analysis_plots(X_data, labels, combined_tracks, sample_names, 
                                         unique_samples, sample_color_map, 
                                         base_alg, full_alg_name, approach_title, 
                                         plots_dir, result):
    """Create specific analysis plots for track clustering results."""
    import matplotlib.pyplot as plt
from utils import setup_plot_style
setup_plot_style('paper')
    import seaborn as sns
    
    # Create a 2x2 subplot for comprehensive analysis
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    
    # Plot 1: Cluster size distribution
    unique_labels, counts = np.unique(labels, return_counts=True)
    
    # Handle noise points (-1 labels) if present
    if -1 in unique_labels:
        noise_idx = np.where(unique_labels == -1)[0][0]
        cluster_labels = unique_labels[unique_labels != -1]
        cluster_counts = counts[unique_labels != -1]
        noise_count = counts[noise_idx]
        
        bars = axes[0, 0].bar(range(len(cluster_labels)), cluster_counts, 
                             color='skyblue', alpha=0.7, label='Clusters')
        axes[0, 0].bar([len(cluster_labels)], [noise_count], 
                      color='red', alpha=0.7, label='Noise')
        
        axes[0, 0].set_xticks(list(range(len(cluster_labels))) + [len(cluster_labels)])
        axes[0, 0].set_xticklabels([f'C{i}' for i in cluster_labels] + ['Noise'])
        axes[0, 0].set_title(f'Cluster Sizes ({full_alg_name})\n{len(cluster_labels)} clusters + {noise_count} noise points')
    else:
        cluster_labels = unique_labels
        cluster_counts = counts
        
        bars = axes[0, 0].bar(range(len(cluster_labels)), cluster_counts, 
                             color='skyblue', alpha=0.7)
        axes[0, 0].set_xticks(range(len(cluster_labels)))
        axes[0, 0].set_xticklabels([f'C{i}' for i in cluster_labels])
        axes[0, 0].set_title(f'Cluster Sizes ({full_alg_name})\n{len(cluster_labels)} clusters')
    
    axes[0, 0].set_xlabel('Cluster')
    axes[0, 0].set_ylabel('Number of Tracks')
    axes[0, 0].grid(True, alpha=0.3)
    if -1 in unique_labels:
        axes[0, 0].legend()
    
    # Add counts on bars
    for i, bar in enumerate(bars):
        height = bar.get_height()
        axes[0, 0].text(bar.get_x() + bar.get_width()/2., height + 0.5,
                       f'{int(height)}', ha='center', va='bottom')
    
    # Plot 2: Sample distribution across clusters
    sample_cluster_matrix = []
    for sample in unique_samples:
        sample_mask = sample_names == sample
        sample_clusters = labels[sample_mask]
        
        cluster_dist = []
        for cluster_id in cluster_labels:
            count = np.sum(sample_clusters == cluster_id)
            cluster_dist.append(count)
        sample_cluster_matrix.append(cluster_dist)
    
    sample_cluster_matrix = np.array(sample_cluster_matrix)
    
    if len(unique_samples) <= 20 and len(cluster_labels) <= 20:
        im = axes[0, 1].imshow(sample_cluster_matrix, cmap='Blues', aspect='auto')
        axes[0, 1].set_xticks(range(len(cluster_labels)))
        axes[0, 1].set_xticklabels([f'C{i}' for i in cluster_labels])
        axes[0, 1].set_yticks(range(len(unique_samples)))
        axes[0, 1].set_yticklabels(unique_samples, rotation=0)
        axes[0, 1].set_xlabel('Cluster')
        axes[0, 1].set_ylabel('Sample')
        axes[0, 1].set_title('Sample-Cluster Distribution')
        
        # Add text annotations
        for i in range(len(unique_samples)):
            for j in range(len(cluster_labels)):
                text = axes[0, 1].text(j, i, int(sample_cluster_matrix[i, j]),
                                     ha="center", va="center", color="black", fontsize=FONT_SIZES['annotation'])
        
        plt.colorbar(im, ax=axes[0, 1])
    else:
        axes[0, 1].text(0.5, 0.5, f'Too many samples/clusters\nto display matrix\n({len(unique_samples)} samples, {len(cluster_labels)} clusters)', 
                       ha='center', va='center', transform=axes[0, 1].transAxes)
        axes[0, 1].set_title('Sample-Cluster Distribution - Too Large to Display')
    
    # Plot 3: Clustering metrics
    metrics_data = {
        'Metric': [],
        'Value': []
    }
    
    if 'ch_score' in result:
        metrics_data['Metric'].append('Calinski-Harabasz')
        metrics_data['Value'].append(result['ch_score'])
    
    if 'db_score' in result:
        metrics_data['Metric'].append('Davies-Bouldin')
        metrics_data['Value'].append(result['db_score'])
    
    if 'sil_score' in result:
        metrics_data['Metric'].append('Silhouette')
        metrics_data['Value'].append(result['sil_score'])
    
    metrics_data['Metric'].append('Combined Score')
    metrics_data['Value'].append(result['score'])
    
    if 'noise_ratio' in result:
        metrics_data['Metric'].append('Noise Ratio')
        metrics_data['Value'].append(result['noise_ratio'])
    
    if metrics_data['Metric']:
        bars = axes[1, 0].bar(metrics_data['Metric'], metrics_data['Value'], 
                             color=['skyblue', 'lightgreen', 'orange', 'red', 'purple'][:len(metrics_data['Metric'])],
                             alpha=0.7)
        axes[1, 0].set_title(f'Clustering Metrics ({full_alg_name})')
        axes[1, 0].set_ylabel('Score')
        axes[1, 0].tick_params(axis='x', rotation=45)
        axes[1, 0].grid(True, alpha=0.3)
        
        # Add value labels on bars
        for bar, value in zip(bars, metrics_data['Value']):
            axes[1, 0].text(bar.get_x() + bar.get_width()/2., bar.get_height() + 0.01,
                           f'{value:.3f}', ha='center', va='bottom', fontsize=FONT_SIZES['annotation'])
    else:
        axes[1, 0].text(0.5, 0.5, 'No metrics available', 
                       ha='center', va='center', transform=axes[1, 0].transAxes)
        axes[1, 0].set_title('Clustering Metrics - Not Available')
    
    # Plot 4: Track characteristics by cluster (if possible)
    try:
        # Get a few key track features for comparison
        feature_names = combined_tracks.columns.tolist()
        key_features = []
        for feat in feature_names:
            if any(keyword in feat.lower() for keyword in ['speed', 'length', 'displacement', 'msd']):
                key_features.append(feat)
                if len(key_features) >= 4:  # Limit to 4 features
                    break
        
        if key_features and len(key_features) > 0:
            cluster_feature_means = []
            cluster_feature_stds = []
            
            for cluster_id in cluster_labels:
                cluster_mask = labels == cluster_id
                cluster_tracks = combined_tracks[cluster_mask]
                
                means = []
                stds = []
                for feat in key_features[:4]:  # Max 4 features
                    if feat in cluster_tracks.columns:
                        feat_values = cluster_tracks[feat].values
                        feat_values = feat_values[~np.isnan(feat_values)]  # Remove NaN
                        if len(feat_values) > 0:
                            means.append(np.mean(feat_values))
                            stds.append(np.std(feat_values))
                        else:
                            means.append(0)
                            stds.append(0)
                    else:
                        means.append(0)
                        stds.append(0)
                
                cluster_feature_means.append(means)
                cluster_feature_stds.append(stds)
            
            cluster_feature_means = np.array(cluster_feature_means)
            cluster_feature_stds = np.array(cluster_feature_stds)
            
            # Plot as grouped bar chart
            x = np.arange(len(key_features[:4]))
            width = 0.8 / len(cluster_labels)
            
            for i, cluster_id in enumerate(cluster_labels):
                offset = (i - len(cluster_labels)/2) * width + width/2
                axes[1, 1].bar(x + offset, cluster_feature_means[i], width, 
                              yerr=cluster_feature_stds[i], 
                              label=f'Cluster {cluster_id}', alpha=0.7,
                              capsize=3)
            
            axes[1, 1].set_xlabel('Track Features')
            axes[1, 1].set_ylabel('Mean Value')
            axes[1, 1].set_title('Track Features by Cluster')
            axes[1, 1].set_xticks(x)
            axes[1, 1].set_xticklabels([feat.replace('_', ' ').title() for feat in key_features[:4]], rotation=45)
            axes[1, 1].legend()
            axes[1, 1].grid(True, alpha=0.3)
        else:
            axes[1, 1].text(0.5, 0.5, 'No suitable track features\nfound for comparison', 
                           ha='center', va='center', transform=axes[1, 1].transAxes)
            axes[1, 1].set_title('Track Features by Cluster - Not Available')
            
    except Exception as e:
        axes[1, 1].text(0.5, 0.5, f'Feature analysis failed:\n{str(e)[:50]}...', 
                       ha='center', va='center', transform=axes[1, 1].transAxes)
        axes[1, 1].set_title('Track Features by Cluster - Error')
    
    plt.tight_layout()
    
    # Save plot
    safe_alg_name = base_alg.lower().replace('-', '_').replace(' ', '_')
    safe_approach = approach_title.lower().replace(' ', '_').replace('-', '_')
    plot_path = plots_dir / f"track_analysis_{safe_alg_name}_{safe_approach}.png"
    plt.savefig(plot_path, dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"    ✓ Saved analysis plot: {plot_path}")


def create_best_technique_plots_tracks(combined_tracks, feature_cols, clustering_results, output_path,
                                      X_scaled, X_pca,
                                      sample_names, unique_samples, sample_color_map):
    """
    Create plots for the best result of each clustering technique for track clustering.
    """
    import matplotlib.pyplot as plt
from utils import setup_plot_style
setup_plot_style('paper')
    from sklearn.decomposition import PCA
    from sklearn.manifold import TSNE
    import umap
    
    print("\n" + "="*60)
    print("CREATING PLOTS FOR BEST OF EACH TRACK CLUSTERING TECHNIQUE")
    print("="*60)
    
    # Create plots directory
    plots_dir = output_path / "best_technique_plots"
    plots_dir.mkdir(parents=True, exist_ok=True)
    
    # Find best result for each algorithm type across all approaches
    algorithm_best = {}
    
    # Process clustering results to find best of each algorithm type
    for result_key, result in clustering_results.items():
        # Extract algorithm name from result_key or use the key directly for simple cases
        if 'KMeans_' in result_key:
            # For detailed K-means results like 'KMeans_original_k3'
            alg_name = 'K-means'
            parts = result_key.split('_')
            approach = parts[1] if len(parts) > 1 else 'original'  # 'original', 'pca', etc.
        else:
            # For simple algorithm results like 'HDBSCAN', 'DBSCAN', 'Ward'
            alg_name = result_key
            approach = 'original'
        
        # Check if this is the best result for this algorithm
        if alg_name not in algorithm_best or result['score'] > algorithm_best[alg_name]['result']['score']:
            algorithm_best[alg_name] = {
                'result': result,
                'approach': approach,
                'result_key': result_key,
                'approach_data': X_scaled if approach == 'original' else X_pca
            }
    
    print(f"Found best results for {len(algorithm_best)} clustering techniques:")
    for alg_name, alg_info in algorithm_best.items():
        result = alg_info['result']
        approach = alg_info['approach']
        print(f"  {alg_name}: score={result['score']:.3f} on {approach}")
    
    # Create plots for each best algorithm
    for alg_name, alg_info in algorithm_best.items():
        result = alg_info['result']
        approach = alg_info['approach']
        approach_data = alg_info['approach_data']
        
        if approach_data is None:
            print(f"  Skipping {alg_name} - no data available for {approach}")
            continue
            
        print(f"\nCreating plots for best {alg_name} result (from {approach})...")
        
        labels = result['labels']
        n_clusters = result['n_clusters']
        n_tracks = len(combined_tracks)
        
        # Create comprehensive plot for this algorithm
        fig, axes = plt.subplots(2, 2, figsize=(16, 12))
        fig.suptitle(f'Best {alg_name} Track Clustering Result\n'
                    f'Approach: {approach.replace("_", " ").title()}, '
                    f'Clusters: {n_clusters}, Score: {result["score"]:.3f}, Tracks: {n_tracks:,}', 
                    fontsize=FONT_SIZES['annotation'], fontweight='bold')
        
        # Plot 1: PCA view (using all tracks or subset if too many)
        if approach_data.shape[1] >= 2:
            # For large datasets, subsample for visualization
            if n_tracks > 5000:
                np.random.seed(42)  # For reproducibility
                idx_sample = np.random.choice(n_tracks, 5000, replace=False)
                X_vis = approach_data[idx_sample]
                labels_vis = labels[idx_sample]
                sample_names_vis = sample_names[idx_sample]
                print(f"    Using {len(idx_sample)} randomly sampled tracks for visualization")
            else:
                X_vis = approach_data
                labels_vis = labels
                sample_names_vis = sample_names
                idx_sample = np.arange(n_tracks)
            
            pca_2d = PCA(n_components=2, random_state=42)
            X_pca_2d = pca_2d.fit_transform(X_vis)
            
            unique_labels = np.unique(labels_vis)
            colors = plt.cm.tab10(np.linspace(0, 1, len(unique_labels)))
            
            for i, label in enumerate(unique_labels):
                mask = labels_vis == label
                label_name = f'Type {label}' if label != -1 else 'Noise'
                color = 'gray' if label == -1 else colors[i % len(colors)]
                axes[0, 0].scatter(X_pca_2d[mask, 0], X_pca_2d[mask, 1], 
                                 c=[color], label=label_name, s=20, alpha=0.6)
            
            axes[0, 0].set_xlabel(f'PC1 ({pca_2d.explained_variance_ratio_[0]:.1%} var)')
            axes[0, 0].set_ylabel(f'PC2 ({pca_2d.explained_variance_ratio_[1]:.1%} var)')
            axes[0, 0].set_title('PCA View - Colored by Track Type')
            axes[0, 0].legend(bbox_to_anchor=(1.05, 1), loc='upper left', fontsize=FONT_SIZES['annotation'])
            axes[0, 0].grid(True, alpha=0.3)
        else:
            axes[0, 0].text(0.5, 0.5, 'Insufficient dimensions\nfor PCA visualization', 
                           ha='center', va='center', transform=axes[0, 0].transAxes)
            axes[0, 0].set_title('PCA View - Not Available')
        
        # Plot 2: Sample-colored PCA view
        if approach_data.shape[1] >= 2:
            for sample in unique_samples:
                mask = sample_names_vis == sample
                if np.sum(mask) > 0:  # Only plot if this sample has tracks in the visualization
                    color = sample_color_map[sample]
                    axes[0, 1].scatter(X_pca_2d[mask, 0], X_pca_2d[mask, 1], 
                                     c=[color], label=sample, s=20, alpha=0.6)
            
            axes[0, 1].set_xlabel(f'PC1 ({pca_2d.explained_variance_ratio_[0]:.1%} var)')
            axes[0, 1].set_ylabel(f'PC2 ({pca_2d.explained_variance_ratio_[1]:.1%} var)')
            axes[0, 1].set_title('PCA View - Colored by Sample')
            axes[0, 1].legend(bbox_to_anchor=(1.05, 1), loc='upper left', fontsize=FONT_SIZES['annotation'])
            axes[0, 1].grid(True, alpha=0.3)
        else:
            axes[0, 1].text(0.5, 0.5, 'Insufficient dimensions\nfor PCA visualization', 
                           ha='center', va='center', transform=axes[0, 1].transAxes)
            axes[0, 1].set_title('PCA View (Sample-colored) - Not Available')
        
        # Plot 3: Track type distribution
        unique_labels, counts = np.unique(labels, return_counts=True)
        label_names = [f'Type {i}' if i != -1 else 'Noise' for i in unique_labels]
        colors_bar = ['gray' if i == -1 else colors[j % len(colors)] for j, i in enumerate(unique_labels)]
        
        bars = axes[1, 0].bar(range(len(unique_labels)), counts, color=colors_bar, alpha=0.8)
        axes[1, 0].set_xlabel('Track Type')
        axes[1, 0].set_ylabel('Number of Tracks')
        axes[1, 0].set_title('Track Type Distribution')
        axes[1, 0].set_xticks(range(len(unique_labels)))
        axes[1, 0].set_xticklabels(label_names, rotation=45)
        axes[1, 0].grid(True, alpha=0.3)
        
        # Add count labels on bars (show percentage for large numbers)
        for bar, count in zip(bars, counts):
            height = bar.get_height()
            percentage = count / n_tracks * 100
            label_text = f'{count:,}\n({percentage:.1f}%)' if count > 1000 else f'{count}'
            axes[1, 0].annotate(label_text, xy=(bar.get_x() + bar.get_width() / 2, height),
                              xytext=(0, 3), textcoords="offset points", ha='center', va='bottom', fontsize=FONT_SIZES['annotation'])
        
        # Plot 4: Sample distribution per track type
        sample_type_data = []
        for sample in unique_samples:
            sample_mask = sample_names == sample
            sample_labels = labels[sample_mask]
            for label in unique_labels:
                count = np.sum(sample_labels == label)
                if count > 0:  # Only include non-zero counts
                    sample_type_data.append({
                        'sample': sample,
                        'track_type': f'Type {label}' if label != -1 else 'Noise',
                        'count': count
                    })
        
        if sample_type_data:
            import pandas as pd
            sample_type_df = pd.DataFrame(sample_type_data)
            pivot_df = sample_type_df.pivot(index='sample', columns='track_type', values='count').fillna(0)
            
            # Normalize by row to show percentages
            pivot_df_pct = pivot_df.div(pivot_df.sum(axis=1), axis=0) * 100
            
            im = axes[1, 1].imshow(pivot_df_pct.values, cmap='Blues', aspect='auto')
            axes[1, 1].set_xticks(range(len(pivot_df_pct.columns)))
            axes[1, 1].set_xticklabels(pivot_df_pct.columns, rotation=45)
            axes[1, 1].set_yticks(range(len(pivot_df_pct.index)))
            axes[1, 1].set_yticklabels(pivot_df_pct.index)
            axes[1, 1].set_title('Sample-Track Type Distribution (%)')
            
            # Add percentage annotations
            for i in range(len(pivot_df_pct.index)):
                for j in range(len(pivot_df_pct.columns)):
                    pct = pivot_df_pct.iloc[i, j]
                    count = int(pivot_df.iloc[i, j])
                    if pct > 0:
                        text_color = 'white' if pct > 50 else 'black'
                        axes[1, 1].text(j, i, f'{pct:.1f}%\n({count})', ha='center', va='center',
                                       color=text_color, fontsize=FONT_SIZES['annotation'])
            
            plt.colorbar(im, ax=axes[1, 1], label='Percentage')
        else:
            axes[1, 1].text(0.5, 0.5, 'No sample distribution\ndata available', 
                           ha='center', va='center', transform=axes[1, 1].transAxes)
            axes[1, 1].set_title('Sample-Track Type Distribution - Not Available')
        
        plt.tight_layout()
        
        # Save plot
        safe_alg_name = alg_name.lower().replace('-', '_').replace(' ', '_')
        safe_approach = approach.lower().replace('_', '')
        plot_path = plots_dir / f"best_{safe_alg_name}_{safe_approach}_track_clustering.png"
        plt.savefig(plot_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"    ✓ Saved plot: {plot_path}")
        
        # Also save individual track assignments for this algorithm
        alg_result_df = combined_tracks[['sample_name', 'roi_name', 'full_roi_name', 'track_id', 'global_track_id']].copy()
        alg_result_df['cluster_id'] = labels
        alg_result_df['algorithm'] = alg_name
        alg_result_df['approach'] = approach
        alg_result_df['score'] = result['score']
        
        csv_path = plots_dir / f"best_{safe_alg_name}_{safe_approach}_track_assignments.csv"
        alg_result_df.to_csv(csv_path, index=False)
        print(f"    ✓ Saved assignments: {csv_path}")
    
    print(f"\nBest track clustering technique plots saved to: {plots_dir}")


def create_track_clustering_plots(X_scaled, labels, algorithm, sample_names, unique_samples,
                                sample_color_map, plots_dir, dataset_name, suffix, all_results):
    """Create comprehensive plots for track clustering results with enhanced UMAP and t-SNE visualizations."""
    import matplotlib.pyplot as plt
from utils import setup_plot_style
setup_plot_style('paper')
    import seaborn as sns
    from sklearn.decomposition import PCA
    from sklearn.manifold import TSNE
    import umap
    
    print(f"  DEBUG: Starting clustering algorithms on {X_data.shape} data")
    print(f"  DEBUG: approach_suffix={approach_suffix}")
    
    # Try different clustering algorithms
    best_score = -1
    best_algorithm = None
    best_labels = None
    all_results = {}
    
    # Create sample color mapping
    sample_color_map = {}
    colors = plt.cm.tab10(np.linspace(0, 1, len(unique_samples)))
    for i, sample in enumerate(unique_samples):
        sample_color_map[sample] = colors[i]
    
    print(f"Trying clustering algorithms on {len(X_data)} tracks ({X_data.shape[1]} features)...")
    
    # HDBSCAN - use fixed parameters
    print("  Trying HDBSCAN...")
    best_hdbscan = None
    n_tracks = len(X_data)
    
    # Fixed configuration as requested (no scaling with data size)
    hdbscan_configs = [
        {'min_cluster_size': 5, 'min_samples': 5},
        {'min_cluster_size': 2, 'min_samples': 2},
        {'min_cluster_size': 1, 'min_samples': 1},
        {'min_cluster_size': 10, 'min_samples': 10},
        {'min_cluster_size': 10, 'min_samples': 2}
    ]
    
    for i, config in enumerate(hdbscan_configs):
        try:
            print(f"    Config {i+1}: min_cluster_size={config['min_cluster_size']}, min_samples={config['min_samples']}")
            clusterer = HDBSCAN(**config)
            labels_hdb = clusterer.fit_predict(X_data)
            n_clusters = len(set(labels_hdb)) - (1 if -1 in labels_hdb else 0)
            n_noise = np.sum(labels_hdb == -1)
            
            print(f"      → Found {n_clusters} clusters, {n_noise} noise points")
            
            if n_clusters > 1:
                # Calculate metrics
                non_noise_mask = labels_hdb != -1
                if np.sum(non_noise_mask) > 1 and len(set(labels_hdb[non_noise_mask])) > 1:
                    sil_score = silhouette_score(X_data[non_noise_mask], labels_hdb[non_noise_mask])
                    ch_score = calinski_harabasz_score(X_data[non_noise_mask], labels_hdb[non_noise_mask])
                    db_score = davies_bouldin_score(X_data[non_noise_mask], labels_hdb[non_noise_mask])
                    
                    # Combined score (higher is better)
                    noise_penalty = n_noise / len(labels_hdb)
                    score = sil_score * (1 - noise_penalty) + (ch_score / 1000) * (1 - noise_penalty) - db_score * noise_penalty
                    
                    print(f"      → Silhouette: {sil_score:.3f}, CH: {ch_score:.1f}, DB: {db_score:.3f}")
                    print(f"      → Combined score: {score:.3f}")
                    
                    # Only accept if noise ratio is <= 10%
                    if noise_penalty <= 0.25 and (best_hdbscan is None or score > best_hdbscan['score']):
                        best_hdbscan = {
                            'labels': labels_hdb,
                            'score': score,
                            'sil_score': sil_score,
                            'ch_score': ch_score,
                            'db_score': db_score,
                            'n_clusters': n_clusters,
                            'noise_ratio': noise_penalty,
                            'algorithm': f'HDBSCAN(min_size={config["min_cluster_size"]})',
                            'config': config
                        }
                        print(f"      → New best HDBSCAN configuration!")
        except Exception as e:
            print(f"      → Failed: {e}")
            continue
    
    if best_hdbscan is not None:
        all_results['HDBSCAN'] = best_hdbscan
        print(f"  ✓ HDBSCAN best: {best_hdbscan['n_clusters']} clusters, score={best_hdbscan['score']:.3f}")
        if best_hdbscan['score'] > best_score:
            best_score = best_hdbscan['score']
            best_algorithm = best_hdbscan['algorithm']
            best_labels = best_hdbscan['labels']
    
    # K-means with elbow method - find optimal k
    print("  Trying K-means with elbow method...")
    best_kmeans = None
    max_k = min(50, len(unique_samples) * 10, n_tracks // 5)  # Allow up to 50 clusters
    
    # Use elbow method to find optimal k
    optimal_k, elbow_results = find_optimal_k_elbow_method(X_data, max_k=max_k, plots_dir=plots_dir, dataset_name=dataset_name)
    
    print(f"    Elbow method suggests optimal k = {optimal_k}")
    
    # Use only the exact elbow-suggested value
    k_range = [optimal_k]
    print(f"    Using only elbow-suggested k = {optimal_k}")
    
    for k in k_range:
        try:
            kmeans = KMeans(n_clusters=k, random_state=42, n_init=25, max_iter=300)
            labels_km = kmeans.fit_predict(X_data)
            
            sil_score = silhouette_score(X_data, labels_km)
            ch_score = calinski_harabasz_score(X_data, labels_km)
            db_score = davies_bouldin_score(X_data, labels_km)
            
            # Combined score with bonus for elbow-suggested k
            score = sil_score + (ch_score / 1000) - db_score
            if k == optimal_k:
                score += 0.1  # Bonus for elbow-suggested k
            
            print(f"    K={k}: Silhouette={sil_score:.3f}, CH={ch_score:.1f}, DB={db_score:.3f}, Score={score:.3f}")
            if k == optimal_k:
                print(f"      → (Elbow method suggestion)")
            
            if best_kmeans is None or score > best_kmeans['score']:
                best_kmeans = {
                    'labels': labels_km,
                    'score': score,
                    'sil_score': sil_score,
                    'ch_score': ch_score,
                    'db_score': db_score,
                    'n_clusters': k,
                    'algorithm': f'K-means(k={k})',
                    'elbow_suggested': k == optimal_k,
                    'elbow_results': elbow_results
                }
        except Exception as e:
            print(f"    K={k}: Failed - {e}")
            continue
    
    if best_kmeans is not None:
        all_results['K-means'] = best_kmeans
        print(f"  ✓ K-means best: k={best_kmeans['n_clusters']}, score={best_kmeans['score']:.3f}")
        if best_kmeans['score'] > best_score:
            best_score = best_kmeans['score']
            best_algorithm = best_kmeans['algorithm']
            best_labels = best_kmeans['labels']
    
    # DBSCAN - try different parameters
    print("  Trying DBSCAN...")
    best_dbscan = None
    
    eps_values = [0.3, 0.5, 0.7, 1.0, 1.5, 2.0]
    min_samples_values = [5, 10, 15, 20]
    
    for eps in eps_values:
        for min_samples in min_samples_values:
            try:
                dbscan = DBSCAN(eps=eps, min_samples=min_samples)
                labels_db = dbscan.fit_predict(X_data)
                n_clusters = len(set(labels_db)) - (1 if -1 in labels_db else 0)
                n_noise = np.sum(labels_db == -1)
                
                if n_clusters > 1:
                    non_noise_mask = labels_db != -1
                    if np.sum(non_noise_mask) > 1:
                        sil_score = silhouette_score(X_data[non_noise_mask], labels_db[non_noise_mask])
                        ch_score = calinski_harabasz_score(X_data[non_noise_mask], labels_db[non_noise_mask])
                        db_score = davies_bouldin_score(X_data[non_noise_mask], labels_db[non_noise_mask])
                        
                        noise_penalty = n_noise / len(labels_db)
                        score = sil_score * (1 - noise_penalty) + (ch_score / 1000) * (1 - noise_penalty) - db_score * noise_penalty
                        
                        # Only accept if noise ratio is <= 10%
                        if noise_penalty <= 0.25 and (best_dbscan is None or score > best_dbscan['score']):
                            best_dbscan = {
                                'labels': labels_db,
                                'score': score,
                                'sil_score': sil_score,
                                'ch_score': ch_score,
                                'db_score': db_score,
                                'n_clusters': n_clusters,
                                'noise_ratio': noise_penalty,
                                'algorithm': f'DBSCAN(eps={eps}, min_samples={min_samples})'
                            }
            except Exception as e:
                continue
    
    if best_dbscan is not None:
        all_results['DBSCAN'] = best_dbscan
        print(f"  ✓ DBSCAN best: {best_dbscan['n_clusters']} clusters, score={best_dbscan['score']:.3f}")
        if best_dbscan['score'] > best_score:
            best_score = best_dbscan['score']
            best_algorithm = best_dbscan['algorithm']
            best_labels = best_dbscan['labels']
    
    # Ward Hierarchical Clustering - try different distance thresholds
    print("  Trying Ward Hierarchical Clustering...")
    best_ward = None
    
    # Test different distance thresholds for track data
    distance_thresholds = [0.1, 0.3, 0.5, 0.8, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0]
    
    for threshold in distance_thresholds:
        try:
            ward = AgglomerativeClustering(
                n_clusters=None, 
                linkage='ward', 
                distance_threshold=threshold,
                compute_full_tree=True
            )
            labels_ward = ward.fit_predict(X_data)
            
            n_clusters = len(np.unique(labels_ward))
            
            # Skip if only 1 cluster or too many clusters
            if n_clusters < 2 or n_clusters > len(X_data) // 2:
                print(f"    Threshold={threshold}: {n_clusters} clusters (skipping)")
                continue
                
            sil_score = silhouette_score(X_data, labels_ward)
            ch_score = calinski_harabasz_score(X_data, labels_ward)
            db_score = davies_bouldin_score(X_data, labels_ward)
            
            # Use standardized scoring: CH - DB * 10
            score = ch_score - db_score * 10
            
            print(f"    Threshold={threshold}: {n_clusters} clusters, Silhouette={sil_score:.3f}, CH={ch_score:.1f}, DB={db_score:.3f}, Score={score:.3f}")
            
            if best_ward is None or score > best_ward['score']:
                best_ward = {
                    'labels': labels_ward,
                    'score': score,
                    'sil_score': sil_score,
                    'ch_score': ch_score,
                    'db_score': db_score,
                    'n_clusters': n_clusters,
                    'algorithm': f'Ward(threshold={threshold})',
                    'distance_threshold': threshold
                }
        except Exception as e:
            print(f"    Threshold={threshold}: Failed - {e}")
            continue
    
    if best_ward is not None:
        all_results['Ward'] = best_ward
        print(f"  ✓ Ward best: k={best_ward['n_clusters']}, score={best_ward['score']:.3f}")
        if best_ward['score'] > best_score:
            best_score = best_ward['score']
            best_algorithm = best_ward['algorithm']
            best_labels = best_ward['labels']
    
    # Create comprehensive plots for all results
    print(f"  DEBUG: all_results contents: {list(all_results.keys()) if all_results else 'EMPTY'}")
    print(f"  DEBUG: best_algorithm: {best_algorithm}")
    print(f"  DEBUG: best_labels type: {type(best_labels) if best_labels is not None else 'None'}")
    
    if best_labels is not None:
        create_track_clustering_plots(X_data, best_labels, best_algorithm, sample_names, unique_samples,
                                        sample_color_map, plots_dir, dataset_name, approach_suffix, all_results)
    else:
        print("  WARNING: best_labels is None - cannot create plots!")
        print("  This means no clustering algorithm succeeded.")
    
    print(f"\n  Best overall: {best_algorithm} with score {best_score:.3f}")
    print(f"  Number of clusters: {len(set(best_labels)) - (1 if -1 in best_labels else 0)}")
    
    return all_results


def create_track_clustering_plots(X_scaled, labels, algorithm, sample_names, unique_samples, 
                                sample_color_map, plots_dir, dataset_name, suffix, all_results):
    """Create comprehensive plots for track clustering results with enhanced UMAP and t-SNE visualizations."""
    import matplotlib.pyplot as plt
from utils import setup_plot_style
setup_plot_style('paper')
    import seaborn as sns
    from sklearn.decomposition import PCA
    from sklearn.manifold import TSNE
    import umap
    
    print(f"  DEBUG: create_track_clustering_plots called with:")
    print(f"    algorithm: {algorithm}")
    print(f"    X_scaled shape: {X_scaled.shape}")
    print(f"    labels shape: {labels.shape if labels is not None else 'None'}")
    print(f"    plots_dir: {plots_dir}")
    print(f"    dataset_name: {dataset_name}")
    print(f"    suffix: {suffix}")
    print(f"    all_results keys: {list(all_results.keys()) if all_results else 'EMPTY'}")
    
    print(f"  Creating {algorithm} plots...")
    
    try:
        # Calculate dimensionality reductions
        print(f"    Computing PCA...")
        pca = PCA(n_components=2, random_state=42)
        X_pca = pca.fit_transform(X_scaled)
        print(f"    PCA completed: {X_pca.shape}")
        
        print(f"    Computing t-SNE...")
        # Adaptive perplexity for t-SNE
        perplexity = min(30, max(5, len(X_scaled) // 4))
        tsne = TSNE(n_components=2, random_state=42, perplexity=perplexity, n_iter=1000, learning_rate='auto')
        X_tsne = tsne.fit_transform(X_scaled)
        print(f"    t-SNE completed: {X_tsne.shape}")
    except Exception as e:
        print(f"    ERROR during dimensionality reduction: {e}")
        import traceback
        traceback.print_exc()
        return
    
    print(f"    Computing UMAP...")
    # Adaptive parameters for UMAP
    n_neighbors = 30
    reducer = umap.UMAP(n_components=2, random_state=42, n_neighbors=n_neighbors, min_dist=0.0)
    X_umap = reducer.fit_transform(X_scaled)
    
    # Create main comprehensive figure
    fig, axes = plt.subplots(2, 3, figsize=(20, 12))
    fig.suptitle(f'Direct Track Clustering - {algorithm}\n{dataset_name} Dataset', fontsize=FONT_SIZES['annotation'], y=0.98)
    
    # Plot 1: PCA colored by clusters
    unique_labels = np.unique(labels)
    n_clusters = len(unique_labels) - (1 if -1 in unique_labels else 0)
    colors = plt.cm.tab10(np.linspace(0, 1, len(unique_labels)))
    
    for i, label in enumerate(unique_labels):
        mask = labels == label
        if label == -1:  # Noise points
            axes[0,0].scatter(X_pca[mask, 0], X_pca[mask, 1], c='gray', alpha=0.4, s=20, label='Noise')
        else:
            axes[0,0].scatter(X_pca[mask, 0], X_pca[mask, 1], c=[colors[i]], alpha=0.7, s=25, 
                            label=f'Cluster {label}')
    
    axes[0,0].set_title(f'PCA - Colored by Clusters\n{n_clusters} clusters', fontsize=FONT_SIZES['label'])
    axes[0,0].set_xlabel(f'PC1 ({pca.explained_variance_ratio_[0]:.1%} variance)')
    axes[0,0].set_ylabel(f'PC2 ({pca.explained_variance_ratio_[1]:.1%} variance)')
    axes[0,0].legend(bbox_to_anchor=(1.05, 1), loc='upper left', fontsize=FONT_SIZES['annotation'])
    axes[0,0].grid(True, alpha=0.3)
    
    # Plot 2: t-SNE colored by clusters
    for i, label in enumerate(unique_labels):
        mask = labels == label
        if label == -1:  # Noise points
            axes[0,1].scatter(X_tsne[mask, 0], X_tsne[mask, 1], c='gray', alpha=0.4, s=20, label='Noise')
        else:
            axes[0,1].scatter(X_tsne[mask, 0], X_tsne[mask, 1], c=[colors[i]], alpha=0.7, s=25, 
                            label=f'Cluster {label}')
    
    axes[0,1].set_title(f't-SNE - Colored by Clusters\nperplexity={perplexity}', fontsize=FONT_SIZES['label'])
    axes[0,1].set_xlabel('t-SNE 1')
    axes[0,1].set_ylabel('t-SNE 2')
    axes[0,1].grid(True, alpha=0.3)
    
    # Plot 3: UMAP colored by clusters
    for i, label in enumerate(unique_labels):
        mask = labels == label
        if label == -1:  # Noise points
            axes[0,2].scatter(X_umap[mask, 0], X_umap[mask, 1], c='gray', alpha=0.4, s=20, label='Noise')
        else:
            axes[0,2].scatter(X_umap[mask, 0], X_umap[mask, 1], c=[colors[i]], alpha=0.7, s=25, 
                            label=f'Cluster {label}')
    
    axes[0,2].set_title(f'UMAP - Colored by Clusters\nn_neighbors={n_neighbors}', fontsize=FONT_SIZES['label'])
    axes[0,2].set_xlabel('UMAP 1')
    axes[0,2].set_ylabel('UMAP 2')
    axes[0,2].grid(True, alpha=0.3)
    
    # Plot 4: PCA colored by sample origin
    for i, sample in enumerate(unique_samples):
        mask = sample_names == sample
        axes[1,0].scatter(X_pca[mask, 0], X_pca[mask, 1], 
                        c=[sample_color_map[sample]], label=sample, alpha=0.7, s=25)
    axes[1,0].set_title('PCA - Colored by Patient Origin', fontsize=FONT_SIZES['label'])
    axes[1,0].set_xlabel(f'PC1 ({pca.explained_variance_ratio_[0]:.1%} variance)')
    axes[1,0].set_ylabel(f'PC2 ({pca.explained_variance_ratio_[1]:.1%} variance)')
    axes[1,0].legend(bbox_to_anchor=(1.05, 1), loc='upper left', fontsize=FONT_SIZES['annotation'])
    axes[1,0].grid(True, alpha=0.3)
    
    # Plot 5: t-SNE colored by sample origin
    for i, sample in enumerate(unique_samples):
        mask = sample_names == sample
        axes[1,1].scatter(X_tsne[mask, 0], X_tsne[mask, 1], 
                        c=[sample_color_map[sample]], label=sample, alpha=0.7, s=25)
    axes[1,1].set_title('t-SNE - Colored by Patient Origin', fontsize=FONT_SIZES['label'])
    axes[1,1].set_xlabel('t-SNE 1')
    axes[1,1].set_ylabel('t-SNE 2')
    axes[1,1].grid(True, alpha=0.3)
    
    # Plot 6: UMAP colored by sample origin
    for i, sample in enumerate(unique_samples):
        mask = sample_names == sample
        axes[1,2].scatter(X_umap[mask, 0], X_umap[mask, 1], 
                        c=[sample_color_map[sample]], label=sample, alpha=0.7, s=25)
    axes[1,2].set_title('UMAP - Colored by Patient Origin', fontsize=FONT_SIZES['label'])
    axes[1,2].set_xlabel('UMAP 1')
    axes[1,2].set_ylabel('UMAP 2')
    axes[1,2].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plot_path = plots_dir / f"{dataset_name}_track_clustering_{suffix}_{algorithm.replace(' ', '_').replace('(', '').replace(')', '').replace('=', '_').replace(',', '_')}.png"
    plt.savefig(plot_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"    Saved comprehensive plot: {plot_path}")
    
    # Create individual detailed plots for each dimensionality reduction
    create_detailed_dimensionality_plots(X_pca, X_tsne, X_umap, labels, sample_names, unique_samples, 
                                       sample_color_map, plots_dir, dataset_name, algorithm, pca)


def create_detailed_dimensionality_plots(X_pca, X_tsne, X_umap, labels, sample_names, unique_samples, 
                                       sample_color_map, plots_dir, dataset_name, algorithm, pca):
    """Create individual detailed plots for PCA, t-SNE, and UMAP."""
    import matplotlib.pyplot as plt
from utils import setup_plot_style
setup_plot_style('paper')
    import seaborn as sns
    
    algorithm_clean = algorithm.replace(' ', '_').replace('(', '').replace(')', '').replace('=', '_').replace(',', '_')
    
    # Create detailed PCA plots for all combinations of top 5 components
    n_components_to_plot = min(5, X_pca.shape[1])
    
    # Calculate grid size for subplots
    n_plots = len(pc_combinations)
    n_cols = min(3, n_plots)  # Max 3 columns
    n_rows = (n_plots + n_cols - 1) // n_cols  # Ceiling division
    
    # Create figure for PCA plots colored by patient origin
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(6*n_cols, 5*n_rows))
    fig.suptitle(f'PCA Analysis - Colored by Patient Origin - {algorithm}\n{dataset_name} Dataset', fontsize=FONT_SIZES['annotation'])
    
    # Ensure axes is always 2D array
    if n_rows == 1 and n_cols == 1:
        axes = np.array([[axes]])
    elif n_rows == 1:
        axes = axes.reshape(1, -1)
    elif n_cols == 1:
        axes = axes.reshape(-1, 1)
    
    # Plot each PC combination
    pc_combinations = [(i, j) for i in range(n_components_to_plot) for j in range(i+1, n_components_to_plot)]
    for plot_idx, (pc1, pc2) in enumerate(pc_combinations):
        row = plot_idx // n_cols
        col = plot_idx % n_cols
        ax = axes[row, col]
        
        # Plot by patient origin
        for i, sample in enumerate(unique_samples):
            mask = sample_names == sample
            count = np.sum(mask)
            ax.scatter(X_pca[mask, pc1], X_pca[mask, pc2], 
                      c=[sample_color_map[sample]], label=f'{sample} ({count})', alpha=0.7, s=30)
        
        ax.set_title(f'PC{pc1+1} vs PC{pc2+1}')
        ax.set_xlabel(f'PC{pc1+1} ({pca.explained_variance_ratio_[pc1]:.1%} variance)')
        ax.set_ylabel(f'PC{pc2+1} ({pca.explained_variance_ratio_[pc2]:.1%} variance)')
        ax.legend(bbox_to_anchor=(1.05, 1), loc='upper left', fontsize=FONT_SIZES['annotation'])
        ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(plots_dir / f"{dataset_name}_detailed_PCA_patient_combinations_{algorithm_clean}.png", 
                dpi=300, bbox_inches='tight')
    plt.close()
    
    # Create figure for PCA plots colored by clusters (original single plot)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))
    fig.suptitle(f'PCA Analysis - {algorithm}\n{dataset_name} Dataset', fontsize=FONT_SIZES['annotation'])
    
    # PCA by clusters (PC1 vs PC2)
    unique_labels = np.unique(labels)
    colors = plt.cm.tab10(np.linspace(0, 1, len(unique_labels)))
    
    for i, label in enumerate(unique_labels):
        mask = labels == label
        if label == -1:
            ax1.scatter(X_pca[mask, 0], X_pca[mask, 1], c='gray', alpha=0.4, s=30, label='Noise')
        else:
            ax1.scatter(X_pca[mask, 0], X_pca[mask, 1], c=[colors[i]], alpha=0.7, s=30, label=f'Cluster {label}')
    
    ax1.set_title('Colored by Clusters')
    ax1.set_xlabel(f'PC1 ({pca.explained_variance_ratio_[0]:.1%} variance)')
    ax1.set_ylabel(f'PC2 ({pca.explained_variance_ratio_[1]:.1%} variance)')
    ax1.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    ax1.grid(True, alpha=0.3)
    
    # PCA by patients (PC1 vs PC2)
    for i, sample in enumerate(unique_samples):
        mask = sample_names == sample
        count = np.sum(mask)
        ax2.scatter(X_pca[mask, 0], X_pca[mask, 1], 
                   c=[sample_color_map[sample]], label=f'{sample} ({count})', alpha=0.7, s=30)
    
    ax2.set_title('Colored by Patient Origin')
    ax2.set_xlabel(f'PC1 ({pca.explained_variance_ratio_[0]:.1%} variance)')
    ax2.set_ylabel(f'PC2 ({pca.explained_variance_ratio_[1]:.1%} variance)')
    ax2.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(plots_dir / f"{dataset_name}_detailed_PCA_{algorithm_clean}.png", dpi=300, bbox_inches='tight')
    plt.close()
    
    # Detailed t-SNE plot
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))
    fig.suptitle(f't-SNE Analysis - {algorithm}\n{dataset_name} Dataset', fontsize=FONT_SIZES['annotation'])
    
    # t-SNE by clusters
    for i, label in enumerate(unique_labels):
        mask = labels == label
        if label == -1:
            ax1.scatter(X_tsne[mask, 0], X_tsne[mask, 1], c='gray', alpha=0.4, s=30, label='Noise')
        else:
            ax1.scatter(X_tsne[mask, 0], X_tsne[mask, 1], c=[colors[i]], alpha=0.7, s=30, label=f'Cluster {label}')
    
    ax1.set_title('Colored by Clusters')
    ax1.set_xlabel('t-SNE 1')
    ax1.set_ylabel('t-SNE 2')
    ax1.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    ax1.grid(True, alpha=0.3)
    
    # t-SNE by patients
    for i, sample in enumerate(unique_samples):
        mask = sample_names == sample
        count = np.sum(mask)
        ax2.scatter(X_tsne[mask, 0], X_tsne[mask, 1], 
                   c=[sample_color_map[sample]], label=f'{sample} ({count})', alpha=0.7, s=30)
    
    ax2.set_title('Colored by Patient Origin')
    ax2.set_xlabel('t-SNE 1')
    ax2.set_ylabel('t-SNE 2')
    ax2.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(plots_dir / f"{dataset_name}_detailed_tSNE_{algorithm_clean}.png", dpi=300, bbox_inches='tight')
    plt.close()
    
    # Detailed UMAP plot
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))
    fig.suptitle(f'UMAP Analysis - {algorithm}\n{dataset_name} Dataset', fontsize=FONT_SIZES['annotation'])
    
    # UMAP by clusters
    for i, label in enumerate(unique_labels):
        mask = labels == label
        if label == -1:
            ax1.scatter(X_umap[mask, 0], X_umap[mask, 1], c='gray', alpha=0.4, s=30, label='Noise')
        else:
            ax1.scatter(X_umap[mask, 0], X_umap[mask, 1], c=[colors[i]], alpha=0.7, s=30, label=f'Cluster {label}')
    
    ax1.set_title('Colored by Clusters')
    ax1.set_xlabel('UMAP 1')
    ax1.set_ylabel('UMAP 2')
    ax1.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    ax1.grid(True, alpha=0.3)
    
    # UMAP by patients
    for i, sample in enumerate(unique_samples):
        mask = sample_names == sample
        count = np.sum(mask)
        ax2.scatter(X_umap[mask, 0], X_umap[mask, 1], 
                   c=[sample_color_map[sample]], label=f'{sample} ({count})', alpha=0.7, s=30)
    
    ax2.set_title('Colored by Patient Origin')
    ax2.set_xlabel('UMAP 1')
    ax2.set_ylabel('UMAP 2')
    ax2.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(plots_dir / f"{dataset_name}_detailed_UMAP_{algorithm_clean}.png", dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"    Saved detailed dimensionality reduction plots")


def create_all_track_clustering_plots(X_scaled, all_results, sample_names, unique_samples, 
                                    sample_color_map, plots_dir, dataset_name):
    """Create enhanced comparison plots for all clustering algorithms."""
    import matplotlib.pyplot as plt
from utils import setup_plot_style
setup_plot_style('paper')
    import seaborn as sns
    from sklearn.decomposition import PCA
    
    n_algorithms = len(all_results)
    if n_algorithms == 0:
        return
    
    # PCA for visualization
    pca = PCA(n_components=2, random_state=42)
    X_pca = pca.fit_transform(X_scaled)
    
    # Create comprehensive comparison plot
    fig, axes = plt.subplots(2, n_algorithms, figsize=(6*n_algorithms, 10))
    if n_algorithms == 1:
        axes = axes.reshape(2, 1)
    
    fig.suptitle(f'Algorithm Comparison - Direct Track Clustering\n{dataset_name} Dataset', fontsize=FONT_SIZES['annotation'])
    
    # First row: Clustering results
    for idx, (alg_name, result) in enumerate(all_results.items()):
        labels = result['labels']
        unique_labels = np.unique(labels)
        n_clusters = len(unique_labels) - (1 if -1 in unique_labels else 0)
        colors = plt.cm.tab10(np.linspace(0, 1, len(unique_labels)))
        
        # Plot clustering results
        for i, label in enumerate(unique_labels):
            mask = labels == label
            if label == -1:
                axes[0, idx].scatter(X_pca[mask, 0], X_pca[mask, 1], c='gray', alpha=0.4, s=15, label='Noise')
            else:
                axes[0, idx].scatter(X_pca[mask, 0], X_pca[mask, 1], c=[colors[i]], alpha=0.7, s=20, 
                                   label=f'Cluster {label}')
        
        # Add performance metrics to title
        title = f'{alg_name}\n{n_clusters} clusters'
        if 'sil_score' in result:
            title += f'\nSilhouette: {result["sil_score"]:.3f}'
        if 'noise_ratio' in result:
            title += f'\nNoise: {result["noise_ratio"]:.1%}'
        if 'elbow_suggested' in result and result['elbow_suggested']:
            title += '\n(Elbow suggested)'
        
        axes[0, idx].set_title(title, fontsize=FONT_SIZES['tick'])
        axes[0, idx].set_xlabel(f'PC1 ({pca.explained_variance_ratio_[0]:.1%})')
        axes[0, idx].set_ylabel(f'PC2 ({pca.explained_variance_ratio_[1]:.1%})')
        axes[0, idx].grid(True, alpha=0.3)
        
        # Second row: Patient origins for the same algorithm
        for i, sample in enumerate(unique_samples):
            mask = sample_names == sample
            count = np.sum(mask)
            axes[1, idx].scatter(X_pca[mask, 0], X_pca[mask, 1], 
                               c=[sample_color_map[sample]], label=f'{sample} ({count})', 
                               alpha=0.7, s=20)
        
        axes[1, idx].set_title(f'{alg_name}\nPatient Origins', fontsize=FONT_SIZES['tick'])
        axes[1, idx].set_xlabel(f'PC1 ({pca.explained_variance_ratio_[0]:.1%})')
        axes[1, idx].set_ylabel(f'PC2 ({pca.explained_variance_ratio_[1]:.1%})')
        axes[1, idx].grid(True, alpha=0.3)
        
        if idx == n_algorithms - 1:  # Add legend to last plot
            axes[1, idx].legend(bbox_to_anchor=(1.05, 1), loc='upper left', fontsize=FONT_SIZES['annotation'])
    
    plt.tight_layout()
    plot_path = plots_dir / f"{dataset_name}_all_algorithms_detailed_comparison.png"
    plt.savefig(plot_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"  Saved detailed algorithm comparison: {plot_path}")
    
    # Create performance metrics comparison table
    create_algorithm_performance_summary(all_results, plots_dir, dataset_name)


def create_algorithm_performance_summary(all_results, plots_dir, dataset_name):
    """Create a visual summary table of algorithm performance metrics."""
    import matplotlib.pyplot as plt
from utils import setup_plot_style
setup_plot_style('paper')
    import pandas as pd
    
    if not all_results:
        return
    
    # Prepare data for table
    data = []
    for alg_name, result in all_results.items():
        row = {
            'Algorithm': alg_name,
            'Clusters': result['n_clusters'],
            'Score': f"{result['score']:.3f}"
        }
        
        if 'sil_score' in result:
            row['Silhouette'] = f"{result['sil_score']:.3f}"
        if 'ch_score' in result:
            row['Calinski-Harabasz'] = f"{result['ch_score']:.1f}"
        if 'db_score' in result:
            row['Davies-Bouldin'] = f"{result['db_score']:.3f}"
        if 'noise_ratio' in result:
            row['Noise Ratio'] = f"{result['noise_ratio']:.1%}"
        if 'elbow_suggested' in result and result['elbow_suggested']:
            row['Notes'] = 'Elbow suggested'
        else:
            row['Notes'] = ''
        
        data.append(row)
    
    # Create the table plot
    fig, ax = plt.subplots(figsize=(12, 6))
    ax.axis('tight')
    ax.axis('off')
    
    df = pd.DataFrame(data)
    table = ax.table(cellText=df.values, colLabels=df.columns, cellLoc='center', loc='center')
    table.auto_set_font_size(False)
    table.set_fontsize(9)
    table.scale(1.2, 1.5)
    
    # Style the table
    for i in range(len(df.columns)):
        table[(0, i)].set_facecolor('#40466e')
        table[(0, i)].set_text_props(weight='bold', color='white')
    
    # Highlight best scores
    best_score_idx = max(range(len(data)), key=lambda i: float(data[i]['Score']))
    for j in range(len(df.columns)):
        table[(best_score_idx + 1, j)].set_facecolor('#90EE90')
    
    plt.title(f'Algorithm Performance Summary - {dataset_name} Dataset', fontsize=FONT_SIZES['subtitle'], pad=20)
    plt.savefig(plots_dir / f"{dataset_name}_algorithm_performance_summary.png", dpi=300, bbox_inches='tight')
    plt.close()
    print(f"  Saved performance summary: {plots_dir / f'{dataset_name}_algorithm_performance_summary.png'}")


def create_sample_origin_plots(X_scaled, sample_names, unique_samples, sample_color_map, 
                             plots_dir, dataset_name):
    """Create plots showing tracks colored by their patient origin."""
    import matplotlib.pyplot as plt
from utils import setup_plot_style
setup_plot_style('paper')
    from sklearn.decomposition import PCA
    from sklearn.manifold import TSNE
    import umap
    
    print(f"  Creating sample origin plots...")
    
    # Prepare embeddings
    pca = PCA(n_components=2, random_state=42)
    X_pca = pca.fit_transform(X_scaled)
    
    tsne = TSNE(n_components=2, random_state=42, perplexity=min(30, len(X_scaled)-1))
    X_tsne = tsne.fit_transform(X_scaled)
    
    reducer = umap.UMAP(n_components=2, random_state=42)
    X_umap = reducer.fit_transform(X_scaled)
    
    # Create comprehensive patient origin plot
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    fig.suptitle(f'Track Origins by Patient - {dataset_name} Dataset', fontsize=FONT_SIZES['annotation'])
    
    # Count tracks per patient
    track_counts = {}
    for sample in unique_samples:
        track_counts[sample] = np.sum(sample_names == sample)
    
    # Plot 1: PCA
    for i, sample in enumerate(unique_samples):
        mask = sample_names == sample
        axes[0].scatter(X_pca[mask, 0], X_pca[mask, 1], 
                       c=[sample_color_map[sample]], 
                       label=f'{sample} ({track_counts[sample]} tracks)', 
                       alpha=0.7, s=30)
    axes[0].set_title('PCA')
    axes[0].set_xlabel(f'PC1 ({pca.explained_variance_ratio_[0]:.1%} variance)')
    axes[0].set_ylabel(f'PC2 ({pca.explained_variance_ratio_[1]:.1%} variance)')
    axes[0].legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    
    # Plot 2: t-SNE
    for i, sample in enumerate(unique_samples):
        mask = sample_names == sample
        axes[1].scatter(X_tsne[mask, 0], X_tsne[mask, 1], 
                       c=[sample_color_map[sample]], 
                       label=f'{sample} ({track_counts[sample]} tracks)', 
                       alpha=0.7, s=30)
    axes[1].set_title('t-SNE')
    axes[1].set_xlabel('t-SNE 1')
    axes[1].set_ylabel('t-SNE 2')
    
    # Plot 3: UMAP
    for i, sample in enumerate(unique_samples):
        mask = sample_names == sample
        axes[2].scatter(X_umap[mask, 0], X_umap[mask, 1], 
                       c=[sample_color_map[sample]], 
                       label=f'{sample} ({track_counts[sample]} tracks)', 
                       alpha=0.7, s=30)
    axes[2].set_title('UMAP')
    axes[2].set_xlabel('UMAP 1')
    axes[2].set_ylabel('UMAP 2')
    
    plt.tight_layout()
    plot_path = plots_dir / f"{dataset_name}_tracks_by_patient_origin.png"
    plt.savefig(plot_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"    Saved: {plot_path}")


def create_sample_plots(sample_df, feature_cols, labels, algorithm, output_path, sample_name, X_scaled, all_results):
    """Create plots for individual sample clustering including UMAP and t-SNE"""
    import matplotlib.pyplot as plt
from utils import setup_plot_style
setup_plot_style('paper')
    import seaborn as sns
    from sklearn.preprocessing import StandardScaler
    from sklearn.decomposition import PCA
    from sklearn.manifold import TSNE
    import umap
    
    # Set up the plot style
    setup_plot_style('paper')
    sns.set_palette("husl")
    
    # Create plots directory
    plots_dir = output_path / "plots"
    plots_dir.mkdir(exist_ok=True)
    
    n_samples = len(sample_df)
    
    # Create dimensionality reduction visualizations
    create_dimensionality_plots(X_scaled, labels, algorithm, sample_name, plots_dir, 
                               sample_df['roi_name'], n_samples, "sample")
    
    # Create plots for all clustering results
    create_all_clustering_plots(X_scaled, all_results, sample_name, plots_dir, 
                               sample_df['roi_name'], n_samples, "sample")
    
    # Feature distribution by cluster
    n_clusters = len(set(labels)) - (1 if -1 in labels else 0)
    if n_clusters > 1 and len(feature_cols) > 0:
        create_feature_distribution_plots(sample_df, feature_cols, labels, algorithm, 
                                        sample_name, plots_dir)
    
    # Cluster summary bar plot
    create_cluster_summary_plot(labels, algorithm, sample_name, plots_dir, "sample")


def create_combined_plots(combined_df, feature_cols, labels, algorithm, output_path, X_scaled, all_results):
    """Create plots for combined sample clustering including UMAP and t-SNE"""
    import matplotlib.pyplot as plt
from utils import setup_plot_style
setup_plot_style('paper')
    import seaborn as sns
    import numpy as np
    from sklearn.preprocessing import StandardScaler
    from sklearn.decomposition import PCA
    from sklearn.manifold import TSNE
    import umap
    
    print(f"\n  Creating combined plots...")
    print(f"    Data shape: {X_scaled.shape}")
    print(f"    Labels shape: {len(labels) if labels is not None else 'None'}")
    print(f"    Unique labels: {np.unique(labels) if labels is not None else 'None'}")
    print(f"    Algorithm: {algorithm}")
    print(f"    Combined_df shape: {combined_df.shape}")
    
    # Check if we have valid data
    if X_scaled is None or len(X_scaled) == 0:
        print("    ERROR: X_scaled is empty or None!")
        return
        
    if labels is None or len(labels) == 0:
        print("    ERROR: labels is empty or None!")
        return
    
    # Set up the plot style
    setup_plot_style('paper')
    sns.set_palette("husl")
    
    # Create plots directory
    plots_dir = output_path / "plots"
    plots_dir.mkdir(exist_ok=True)
    print(f"    Plots directory: {plots_dir}")
    
    n_samples = len(combined_df)
    print(f"    Number of samples: {n_samples}")
    
    try:
        # Create dimensionality reduction visualizations
        print("    Creating dimensionality plots...")
        create_dimensionality_plots(X_scaled, labels, algorithm, "Combined", plots_dir, 
                                   combined_df['full_roi_name'], n_samples, "combined")
    except Exception as e:
        print(f"    ERROR in dimensionality plots: {e}")
    
    try:
        # Create plots for all clustering results
        print("    Creating all clustering plots...")
        create_all_clustering_plots(X_scaled, all_results, "Combined", plots_dir, 
                                   combined_df['full_roi_name'], n_samples, "combined")
    except Exception as e:
        print(f"    ERROR in all clustering plots: {e}")
    
    try:
        # Sample-colored visualization
        print("    Creating sample-colored plots...")
        create_sample_colored_plots(X_scaled, combined_df, plots_dir)
    except Exception as e:
        print(f"    ERROR in sample-colored plots: {e}")
    
    try:
        # Cluster-Sample distribution heatmap
        print("    Creating cluster-sample heatmap...")
        create_cluster_sample_heatmap(combined_df, labels, algorithm, plots_dir)
    except Exception as e:
        print(f"    ERROR in cluster-sample heatmap: {e}")
    
    try:
        # Cluster summary
        print("    Creating cluster summary plot...")
        create_cluster_summary_plot(labels, algorithm, "Combined", plots_dir, "combined")
    except Exception as e:
        print(f"    ERROR in cluster summary plot: {e}")
        
    print("    Combined plots creation completed!")


def create_dimensionality_plots(X_scaled, labels, algorithm, name, plots_dir, roi_names, n_samples, plot_type):
    """Create PCA, UMAP, and t-SNE plots for the best overall result"""
    import matplotlib.pyplot as plt
from utils import setup_plot_style
setup_plot_style('paper')
    from sklearn.decomposition import PCA
    from sklearn.manifold import TSNE
    import umap
    
    print(f"      Creating dimensionality plots for {name}...")
    print(f"        X_scaled shape: {X_scaled.shape}")
    print(f"        Labels shape: {len(labels)}")
    print(f"        Unique labels: {np.unique(labels)}")
    print(f"        ROI names length: {len(roi_names)}")
    
    # PCA
    n_components = min(2, X_scaled.shape[1], X_scaled.shape[0]-1)
    print(f"        PCA components: {n_components}")
    
    if n_components >= 2:
        try:
            print("        Fitting PCA...")
            pca = PCA(n_components=2)
            X_pca = pca.fit_transform(X_scaled)
            print(f"        PCA fit successful, shape: {X_pca.shape}")
            
            print("        Creating PCA plot...")
            plt.figure(figsize=(10, 8))
            
            # Check if labels are valid for coloring
            if len(labels) == len(X_pca):
                scatter = plt.scatter(X_pca[:, 0], X_pca[:, 1], c=labels, cmap='tab10', s=100, alpha=0.7)
                plt.colorbar(scatter)
                print(f"        PCA scatter plot created with {len(X_pca)} points")
            else:
                print(f"        ERROR: Labels length {len(labels)} doesn't match data length {len(X_pca)}")
                plt.scatter(X_pca[:, 0], X_pca[:, 1], s=100, alpha=0.7)
            
            plt.xlabel(f'PC1 ({pca.explained_variance_ratio_[0]:.2%} variance)')
            plt.ylabel(f'PC2 ({pca.explained_variance_ratio_[1]:.2%} variance)')
            plt.title(f'{name} - Best Result ({algorithm})\nPCA Visualization')
            
            # Add ROI labels for smaller datasets
            if n_samples <= 20:
                print(f"        Adding ROI labels for {n_samples} samples...")
                for i, roi_name in enumerate(roi_names):
                    if i < len(X_pca):
                        plt.annotate(roi_name, (X_pca[i, 0], X_pca[i, 1]), 
                                   xytext=(5, 5), textcoords='offset points', fontsize=FONT_SIZES['annotation'])
            
            plt.grid(True, alpha=0.3)
            plt.tight_layout()
            
            # Save plot
            pca_plot_path = plots_dir / f"{name.lower()}_best_pca_clustering.png"
            plt.savefig(pca_plot_path, dpi=300, bbox_inches='tight')
            print(f"        PCA plot saved to: {pca_plot_path}")
            plt.close()
            
        except Exception as e:
            print(f"        ERROR in PCA plotting: {e}")
            import traceback
            traceback.print_exc()
    else:
        print(f"        Skipping PCA: insufficient components ({n_components})")
    
    # UMAP (if enough samples)
    if n_samples >= 4:
        try:
            print("        Creating UMAP plot...")
            # Optimize UMAP parameters for small datasets
            n_neighbors = 30
            min_dist = 0.0
            
            print(f"        UMAP params: n_neighbors={n_neighbors}, min_dist={min_dist}")
            reducer = umap.UMAP(n_neighbors=n_neighbors, min_dist=min_dist, random_state=42)
            X_umap = reducer.fit_transform(X_scaled)
            print(f"        UMAP fit successful, shape: {X_umap.shape}")
            
            plt.figure(figsize=(10, 8))
            
            if len(labels) == len(X_umap):
                scatter = plt.scatter(X_umap[:, 0], X_umap[:, 1], c=labels, cmap='tab10', s=100, alpha=0.7)
                plt.colorbar(scatter)
                print(f"        UMAP scatter plot created with {len(X_umap)} points")
            else:
                print(f"        ERROR: Labels length {len(labels)} doesn't match UMAP data length {len(X_umap)}")
                plt.scatter(X_umap[:, 0], X_umap[:, 1], s=100, alpha=0.7)
                
            plt.xlabel('UMAP 1')
            plt.ylabel('UMAP 2')
            plt.title(f'{name} - Best Result ({algorithm})\nUMAP Visualization')
            
            # Add ROI labels for smaller datasets
            if n_samples <= 20:
                for i, roi_name in enumerate(roi_names):
                    if i < len(X_umap):
                        plt.annotate(roi_name, (X_umap[i, 0], X_umap[i, 1]), 
                                   xytext=(5, 5), textcoords='offset points', fontsize=FONT_SIZES['annotation'])
            
            plt.grid(True, alpha=0.3)
            plt.tight_layout()
            
            umap_plot_path = plots_dir / f"{name.lower()}_best_umap_clustering.png"
            plt.savefig(umap_plot_path, dpi=300, bbox_inches='tight')
            print(f"        UMAP plot saved to: {umap_plot_path}")
            plt.close()
            
        except Exception as e:
            print(f"        ERROR in UMAP plotting: {e}")
            import traceback
            traceback.print_exc()
    else:
        print(f"        Skipping UMAP: insufficient samples ({n_samples})")
    
    # t-SNE (if enough samples)  
    if n_samples >= 4:
        try:
            print("        Creating t-SNE plot...")
            # Optimize t-SNE parameters for small datasets
            perplexity = min(30, max(1, n_samples - 1))
            
            print(f"        t-SNE params: perplexity={perplexity}")
            tsne = TSNE(n_components=2, perplexity=perplexity, random_state=42, 
                       learning_rate='auto', init='random')
            X_tsne = tsne.fit_transform(X_scaled)
            print(f"        t-SNE fit successful, shape: {X_tsne.shape}")
            
            plt.figure(figsize=(10, 8))
            
            if len(labels) == len(X_tsne):
                scatter = plt.scatter(X_tsne[:, 0], X_tsne[:, 1], c=labels, cmap='tab10', s=100, alpha=0.7)
                plt.colorbar(scatter)
                print(f"        t-SNE scatter plot created with {len(X_tsne)} points")
            else:
                print(f"        ERROR: Labels length {len(labels)} doesn't match t-SNE data length {len(X_tsne)}")
                plt.scatter(X_tsne[:, 0], X_tsne[:, 1], s=100, alpha=0.7)
            
            plt.xlabel('t-SNE 1')
            plt.ylabel('t-SNE 2')
            plt.title(f'{name} - Best Result ({algorithm})\nt-SNE Visualization')
            
            # Add ROI labels for smaller datasets
            if n_samples <= 20:
                for i, roi_name in enumerate(roi_names):
                    if i < len(X_tsne):
                        plt.annotate(roi_name, (X_tsne[i, 0], X_tsne[i, 1]), 
                                   xytext=(5, 5), textcoords='offset points', fontsize=FONT_SIZES['annotation'])
            
            plt.grid(True, alpha=0.3)
            plt.tight_layout()
            
            tsne_plot_path = plots_dir / f"{name.lower()}_best_tsne_clustering.png"
            plt.savefig(tsne_plot_path, dpi=300, bbox_inches='tight')
            print(f"        t-SNE plot saved to: {tsne_plot_path}")
            plt.close()
            
        except Exception as e:
            print(f"        ERROR in t-SNE plotting: {e}")
            import traceback
            traceback.print_exc()
    else:
        print(f"        Skipping t-SNE: insufficient samples ({n_samples})")
        
    print(f"      Dimensionality plots for {name} completed!")


def create_hdbscan_kmeans_detailed_plots(X_scaled, all_results, name, plots_dir, roi_names, n_samples):
    """Create detailed PCA, UMAP, and t-SNE plots for both HDBSCAN and K-means"""
    import matplotlib.pyplot as plt
from utils import setup_plot_style
setup_plot_style('paper')
    from sklearn.decomposition import PCA
    from sklearn.manifold import TSNE
    import umap
    
    # Only create if we have both algorithms
    if 'HDBSCAN' not in all_results or 'K-means' not in all_results:
        return
    
    # PCA comparison
    n_components = min(2, X_scaled.shape[1], X_scaled.shape[0]-1)
    if n_components >= 2:
        pca = PCA(n_components=2)
        X_pca = pca.fit_transform(X_scaled)
        
        fig, axes = plt.subplots(1, 2, figsize=(16, 6))
        
        # HDBSCAN PCA
        hdb_result = all_results['HDBSCAN']
        scatter = axes[0].scatter(X_pca[:, 0], X_pca[:, 1], c=hdb_result['labels'], 
                                cmap='tab10', s=80, alpha=0.7)
        axes[0].set_xlabel(f'PC1 ({pca.explained_variance_ratio_[0]:.2%} variance)')
        axes[0].set_ylabel(f'PC2 ({pca.explained_variance_ratio_[1]:.2%} variance)')
        title = f'HDBSCAN - {hdb_result["n_clusters"]} clusters'
        if 'noise_ratio' in hdb_result:
            title += f'\n{hdb_result["noise_ratio"]:.1%} noise'
        axes[0].set_title(title, fontweight='bold')
        axes[0].grid(True, alpha=0.3)
        
        # K-means PCA
        km_result = all_results['K-means']
        scatter = axes[1].scatter(X_pca[:, 0], X_pca[:, 1], c=km_result['labels'], 
                                cmap='tab10', s=80, alpha=0.7)
        axes[1].set_xlabel(f'PC1 ({pca.explained_variance_ratio_[0]:.2%} variance)')
        axes[1].set_ylabel(f'PC2 ({pca.explained_variance_ratio_[1]:.2%} variance)')
        axes[1].set_title(f'K-means - {km_result["n_clusters"]} clusters', fontweight='bold')
        axes[1].grid(True, alpha=0.3)
        
        plt.suptitle(f'{name} - HDBSCAN vs K-means (PCA)', fontsize=FONT_SIZES['annotation'], fontweight='bold')
        plt.tight_layout()
        plt.savefig(plots_dir / f"{name.lower()}_hdbscan_kmeans_pca_detailed.png", 
                   dpi=300, bbox_inches='tight')
        plt.close()
    
    # UMAP comparison (if enough samples)
    if n_samples >= 4:
        try:
            n_neighbors = 30
            min_dist = 0.0
            
            reducer = umap.UMAP(n_neighbors=n_neighbors, min_dist=min_dist, random_state=42)
            X_umap = reducer.fit_transform(X_scaled)
            
            fig, axes = plt.subplots(1, 2, figsize=(16, 6))
            
            # HDBSCAN UMAP
            hdb_result = all_results['HDBSCAN']
            scatter = axes[0].scatter(X_umap[:, 0], X_umap[:, 1], c=hdb_result['labels'], 
                                    cmap='tab10', s=80, alpha=0.7)
            axes[0].set_xlabel('UMAP 1')
            axes[0].set_ylabel('UMAP 2')
            title = f'HDBSCAN - {hdb_result["n_clusters"]} clusters'
            if 'noise_ratio' in hdb_result:
                title += f'\n{hdb_result["noise_ratio"]:.1%} noise'
            axes[0].set_title(title, fontweight='bold')
            axes[0].grid(True, alpha=0.3)
            
            # K-means UMAP
            km_result = all_results['K-means']
            scatter = axes[1].scatter(X_umap[:, 0], X_umap[:, 1], c=km_result['labels'], 
                                    cmap='tab10', s=80, alpha=0.7)
            axes[1].set_xlabel('UMAP 1')
            axes[1].set_ylabel('UMAP 2')
            axes[1].set_title(f'K-means - {km_result["n_clusters"]} clusters', fontweight='bold')
            axes[1].grid(True, alpha=0.3)
            
            plt.suptitle(f'{name} - HDBSCAN vs K-means (UMAP)', fontsize=FONT_SIZES['annotation'], fontweight='bold')
            plt.tight_layout()
            plt.savefig(plots_dir / f"{name.lower()}_hdbscan_kmeans_umap_detailed.png", 
                       dpi=300, bbox_inches='tight')
            plt.close()
        except Exception as e:
            print(f"    UMAP detailed comparison failed: {e}")
    
    # t-SNE comparison (if enough samples)
    if n_samples >= 4:
        try:
            perplexity = min(30, max(1, n_samples - 1))
            
            tsne = TSNE(n_components=2, perplexity=perplexity, random_state=42, 
                       learning_rate='auto', init='random')
            X_tsne = tsne.fit_transform(X_scaled)
            
            fig, axes = plt.subplots(1, 2, figsize=(16, 6))
            
            # HDBSCAN t-SNE
            hdb_result = all_results['HDBSCAN']
            scatter = axes[0].scatter(X_tsne[:, 0], X_tsne[:, 1], c=hdb_result['labels'], 
                                    cmap='tab10', s=80, alpha=0.7)
            axes[0].set_xlabel('t-SNE 1')
            axes[0].set_ylabel('t-SNE 2')
            title = f'HDBSCAN - {hdb_result["n_clusters"]} clusters'
            if 'noise_ratio' in hdb_result:
                title += f'\n{hdb_result["noise_ratio"]:.1%} noise'
            axes[0].set_title(title, fontweight='bold')
            axes[0].grid(True, alpha=0.3)
            
            # K-means t-SNE
            km_result = all_results['K-means']
            scatter = axes[1].scatter(X_tsne[:, 0], X_tsne[:, 1], c=km_result['labels'], 
                                    cmap='tab10', s=80, alpha=0.7)
            axes[1].set_xlabel('t-SNE 1')
            axes[1].set_ylabel('t-SNE 2')
            axes[1].set_title(f'K-means - {km_result["n_clusters"]} clusters', fontweight='bold')
            axes[1].grid(True, alpha=0.3)
            
            plt.suptitle(f'{name} - HDBSCAN vs K-means (t-SNE)', fontsize=FONT_SIZES['annotation'], fontweight='bold')
            plt.tight_layout()
            plt.savefig(plots_dir / f"{name.lower()}_hdbscan_kmeans_tsne_detailed.png", 
                       dpi=300, bbox_inches='tight')
            plt.close()
        except Exception as e:
            print(f"    t-SNE detailed comparison failed: {e}")


def create_all_clustering_plots(X_scaled, all_results, name, plots_dir, roi_names, n_samples, plot_type):
    """Create comparison plots showing HDBSCAN and K-means results side by side"""
    import matplotlib.pyplot as plt
from utils import setup_plot_style
setup_plot_style('paper')
    from sklearn.decomposition import PCA
    
    if len(all_results) == 0:
        return
    
    # Create comparison plot using PCA - always show HDBSCAN and K-means
    n_components = min(2, X_scaled.shape[1], X_scaled.shape[0]-1)
    if n_components >= 2:
        pca = PCA(n_components=2)
        X_pca = pca.fit_transform(X_scaled)
        
        # Always show HDBSCAN and K-means side by side
        fig, axes = plt.subplots(1, 2, figsize=(12, 5))
        
        # Plot HDBSCAN result
        if 'HDBSCAN' in all_results:
            result = all_results['HDBSCAN']
            scatter = axes[0].scatter(X_pca[:, 0], X_pca[:, 1], c=result['labels'], 
                                   cmap='tab10', s=60, alpha=0.7)
            axes[0].set_xlabel(f'PC1 ({pca.explained_variance_ratio_[0]:.2%})')
            axes[0].set_ylabel(f'PC2 ({pca.explained_variance_ratio_[1]:.2%})')
            
            title = f'HDBSCAN\n{result["n_clusters"]} clusters'
            if 'noise_ratio' in result:
                title += f'\n{result["noise_ratio"]:.1%} noise'
            axes[0].set_title(title, fontweight='bold')
            axes[0].grid(True, alpha=0.3)
        else:
            axes[0].text(0.5, 0.5, 'HDBSCAN\nNot Available', 
                        transform=axes[0].transAxes, ha='center', va='center',
                        fontsize=FONT_SIZES['label'], style='italic')
            axes[0].set_title('HDBSCAN', fontweight='bold')
        
        # Plot K-means result
        if 'K-means' in all_results:
            result = all_results['K-means']
            scatter = axes[1].scatter(X_pca[:, 0], X_pca[:, 1], c=result['labels'], 
                                   cmap='tab10', s=60, alpha=0.7)
            axes[1].set_xlabel(f'PC1 ({pca.explained_variance_ratio_[0]:.2%})')
            axes[1].set_ylabel(f'PC2 ({pca.explained_variance_ratio_[1]:.2%})')
            
            title = f'K-means\n{result["n_clusters"]} clusters'
            axes[1].set_title(title, fontweight='bold')
            axes[1].grid(True, alpha=0.3)
        else:
            axes[1].text(0.5, 0.5, 'K-means\nNot Available', 
                        transform=axes[1].transAxes, ha='center', va='center',
                        fontsize=FONT_SIZES['label'], style='italic')
            axes[1].set_title('K-means', fontweight='bold')
        
        plt.suptitle(f'{name} - HDBSCAN vs K-means Comparison (PCA)', fontsize=FONT_SIZES['subtitle'], fontweight='bold')
        plt.tight_layout()
        plt.savefig(plots_dir / f"{name.lower()}_hdbscan_vs_kmeans_comparison.png", 
                   dpi=300, bbox_inches='tight')
        plt.close()
        
        # Create additional plot with all algorithms if more than 2
        if len(all_results) > 2:
            fig, axes = plt.subplots(1, len(all_results), figsize=(5*len(all_results), 4))
            if len(all_results) == 1:
                axes = [axes]
            
            algorithm_types = ['HDBSCAN', 'K-means', 'DBSCAN']  # Preferred order
            plot_idx = 0
            
            for alg_type in algorithm_types:
                if alg_type in all_results and plot_idx < len(axes):
                    result = all_results[alg_type]
                    ax = axes[plot_idx]
                    scatter = ax.scatter(X_pca[:, 0], X_pca[:, 1], c=result['labels'], 
                                       cmap='tab10', s=60, alpha=0.7)
                    ax.set_xlabel(f'PC1 ({pca.explained_variance_ratio_[0]:.2%})')
                    ax.set_ylabel(f'PC2 ({pca.explained_variance_ratio_[1]:.2%})')
                    
                    title = f'{alg_type}\n{result["n_clusters"]} clusters'
                    if 'noise_ratio' in result:
                        title += f'\n{result["noise_ratio"]:.1%} noise'
                    ax.set_title(title, fontweight='bold')
                    ax.grid(True, alpha=0.3)
                    plot_idx += 1
            
            plt.suptitle(f'{name} - All Clustering Algorithms Comparison (PCA)', fontsize=FONT_SIZES['subtitle'])
            plt.tight_layout()
            plt.savefig(plots_dir / f"{name.lower()}_all_algorithms_comparison.png", 
                       dpi=300, bbox_inches='tight')
            plt.close()
        
        # Create detailed performance comparison table
        create_algorithm_performance_table(all_results, plots_dir, name)


def create_feature_distribution_plots(sample_df, feature_cols, labels, algorithm, sample_name, plots_dir):
    """Create feature distribution plots"""
    import matplotlib.pyplot as plt
from utils import setup_plot_style
setup_plot_style('paper')
    
    # Select top features for plotting (max 6)
    plot_features = feature_cols[:6]
    n_features = len(plot_features)
    
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    axes = axes.flatten()
    
    for i, feature in enumerate(plot_features):
        if i < len(axes):
            for cluster_id in set(labels):
                if cluster_id != -1:  # Skip noise points
                    cluster_data = sample_df[labels == cluster_id][feature]
                    axes[i].hist(cluster_data, alpha=0.7, label=f'Cluster {cluster_id}', bins=10)
            
            axes[i].set_xlabel(feature)
            axes[i].set_ylabel('Frequency')
            axes[i].set_title(f'{feature} Distribution')
            axes[i].legend()
            axes[i].grid(True, alpha=0.3)
    
    # Hide unused subplots
    for i in range(n_features, len(axes)):
        axes[i].set_visible(False)
    
    plt.suptitle(f'{sample_name} - Feature Distributions by Cluster ({algorithm})')
    plt.tight_layout()
    plt.savefig(plots_dir / f"{sample_name}_feature_distributions.png", dpi=300, bbox_inches='tight')
    plt.close()


def create_algorithm_performance_table(all_results, plots_dir, name):
    """Create a performance comparison table for clustering algorithms"""
    import matplotlib.pyplot as plt
from utils import setup_plot_style
setup_plot_style('paper')
    
    if len(all_results) == 0:
        return
    
    # Create performance table
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.axis('tight')
    ax.axis('off')
    
    # Prepare table data
    table_data = []
    headers = ['Algorithm', 'Clusters', 'Score', 'Noise %', 'Details']
    
    for alg_type, result in all_results.items():
        noise_pct = f"{result.get('noise_ratio', 0)*100:.1f}%" if 'noise_ratio' in result else "N/A"
        details = result.get('algorithm', alg_type)
        
        table_data.append([
            alg_type,
            str(result['n_clusters']),
            f"{result['score']:.2f}",
            noise_pct,
            details
        ])
    
    # Create table
    table = ax.table(cellText=table_data, colLabels=headers, 
                    cellLoc='center', loc='center')
    table.auto_set_font_size(False)
    table.set_fontsize(10)
    table.scale(1.2, 1.5)
    
    # Style the table
    for i in range(len(headers)):
        table[(0, i)].set_facecolor('#4CAF50')
        table[(0, i)].set_text_props(weight='bold', color='white')
    
    # Highlight best score
    if table_data:
        best_idx = max(range(len(table_data)), key=lambda i: float(table_data[i][2]))
        for j in range(len(headers)):
            table[(best_idx + 1, j)].set_facecolor('#E8F5E8')
    
    plt.title(f'{name} - Clustering Algorithm Performance Comparison', 
              fontsize=FONT_SIZES['subtitle'], fontweight='bold', pad=20)
    plt.tight_layout()
    plt.savefig(plots_dir / f"{name.lower()}_algorithm_performance_table.png", 
               dpi=300, bbox_inches='tight')
    plt.close()


def create_cluster_summary_plot(labels, algorithm, name, plots_dir, plot_type):
    """Create cluster summary bar plot"""
    import matplotlib.pyplot as plt
from utils import setup_plot_style
setup_plot_style('paper')
    import seaborn as sns
    
    cluster_counts = pd.Series(labels).value_counts().sort_index()
    cluster_counts = cluster_counts[cluster_counts.index != -1]  # Remove noise
    
    if len(cluster_counts) > 0:
        plt.figure(figsize=(8, 6))
        bars = plt.bar(range(len(cluster_counts)), cluster_counts.values, 
                      color=sns.color_palette("husl", len(cluster_counts)))
        plt.xlabel('Cluster ID')
        plt.ylabel('Number of ROIs')
        plt.title(f'{name} - ROIs per Cluster ({algorithm})')
        plt.xticks(range(len(cluster_counts)), cluster_counts.index)
        
        # Add value labels on bars
        for bar, count in zip(bars, cluster_counts.values):
            plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.05,
                    str(count), ha='center', va='bottom')
        
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(plots_dir / f"{name.lower()}_cluster_summary.png", dpi=300, bbox_inches='tight')
        plt.close()


def create_sample_colored_plots(X_scaled, combined_df, plots_dir):
    """Create plots colored by sample for combined analysis"""
    import matplotlib.pyplot as plt
from utils import setup_plot_style
setup_plot_style('paper')
    import seaborn as sns
    from sklearn.decomposition import PCA
    from sklearn.manifold import TSNE
    import umap
    
    n_samples = len(combined_df)
    
    # PCA colored by sample
    n_components = min(2, X_scaled.shape[1], X_scaled.shape[0]-1)
    if n_components >= 2:
        pca = PCA(n_components=2)
        X_pca = pca.fit_transform(X_scaled)
        
        plt.figure(figsize=(12, 8))
        samples = combined_df['sample'].unique()
        colors = sns.color_palette("husl", len(samples))
        for i, sample in enumerate(samples):
            mask = combined_df['sample'] == sample
            plt.scatter(X_pca[mask, 0], X_pca[mask, 1], 
                       c=[colors[i]], label=sample, s=60, alpha=0.7)
        
        plt.xlabel(f'PC1 ({pca.explained_variance_ratio_[0]:.2%} variance)')
        plt.ylabel(f'PC2 ({pca.explained_variance_ratio_[1]:.2%} variance)')
        plt.title('Combined ROI Data - Colored by Sample\nPCA Visualization')
        plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(plots_dir / "combined_pca_by_sample.png", dpi=300, bbox_inches='tight')
        plt.close()


def create_pca_component_interpretation(pca_reducer, feature_names, plots_dir, dataset_name, n_components_to_show=5):
    """
    Create visualizations explaining what each PCA component represents.
    
    Parameters:
    -----------
    pca_reducer : sklearn.decomposition.PCA
        Fitted PCA object
    feature_names : list
        List of original feature names
    plots_dir : Path
        Directory to save plots
    dataset_name : str
        Name for the dataset
    n_components_to_show : int
        Number of components to analyze and visualize
    """
    import matplotlib.pyplot as plt
from utils import setup_plot_style
setup_plot_style('paper')
    import seaborn as sns
    import pandas as pd
    
    print(f"        Creating PCA component interpretation for {dataset_name}...")
    print(f"        Original feature names count: {len(feature_names)}")
    print(f"        First 10 original features: {feature_names[:10]}")
    
    # Map feature names to clearer display names
    display_names = map_feature_names_to_display_names(feature_names)
    print(f"        Display names count: {len(display_names)}")
    print(f"        First 10 display names: {display_names[:10]}")
    
    # Get the component loadings (how much each original feature contributes to each PC)
    components = pca_reducer.components_[:n_components_to_show]
    explained_variance = pca_reducer.explained_variance_ratio_[:n_components_to_show]
    
    # Create interpretation plots
    fig, axes = plt.subplots(2, 1, figsize=(14, 12))
    
    # Plot 1: Heatmap of component loadings
    loadings_df = pd.DataFrame(
        components.T,
        columns=[f'PC{i+1}' for i in range(n_components_to_show)],
        index=display_names  # Use clearer display names
    )
    
    # Sort features by their maximum absolute loading across components
    max_loadings = loadings_df.abs().max(axis=1)
    top_features_idx = max_loadings.nlargest(20).index  # Show top 20 features
    loadings_top = loadings_df.loc[top_features_idx]
    
    sns.heatmap(loadings_top, annot=True, cmap='RdBu_r', center=0, 
                cbar_kws={'label': 'Component Loading'}, ax=axes[0], fmt='.3f')
    axes[0].set_title(f'PCA Component Loadings - Top Contributing Features\n{dataset_name}', 
                     fontsize=FONT_SIZES['subtitle'], fontweight='bold')
    axes[0].set_xlabel('Principal Components')
    axes[0].set_ylabel('Original Features')
    
    # Plot 2: Top contributing features for each component
    n_top_features = 8  # Show top 8 features per component
    
    # Create bar plots for each component's top features
    fig2, axes2 = plt.subplots(1, min(n_components_to_show, 3), figsize=(15, 6))
    if min(n_components_to_show, 3) == 1:
        axes2 = [axes2]
    
    component_interpretations = {}
    
    for pc_idx in range(min(n_components_to_show, 3)):
        # Get top positive and negative loadings
        pc_loadings = loadings_df.iloc[:, pc_idx]
        top_positive = pc_loadings.nlargest(n_top_features//2)
        top_negative = pc_loadings.nsmallest(n_top_features//2)
        
        # Combine and sort by absolute value
        top_features = pd.concat([top_positive, top_negative])
        top_features = top_features.reindex(top_features.abs().sort_values(ascending=True).index)
        
        # Store interpretation
        component_interpretations[f'PC{pc_idx+1}'] = {
            'explained_variance': explained_variance[pc_idx],
            'top_positive': top_positive.to_dict(),
            'top_negative': top_negative.to_dict(),
            'interpretation': interpret_component_meaning(top_positive, top_negative)
        }
        
        # Create bar plot
        colors = ['red' if x < 0 else 'blue' for x in top_features.values]
        bars = axes2[pc_idx].barh(range(len(top_features)), top_features.values, color=colors, alpha=0.7)
        
        axes2[pc_idx].set_yticks(range(len(top_features)))
        axes2[pc_idx].set_yticklabels([name.replace('_', ' ').title() for name in top_features.index], 
                                     fontsize=FONT_SIZES['annotation'])
        axes2[pc_idx].set_xlabel('Component Loading')
        axes2[pc_idx].set_title(f'PC{pc_idx+1} ({explained_variance[pc_idx]:.1%} variance)\n'
                               f'{component_interpretations[f"PC{pc_idx+1}"]["interpretation"]}', 
                               fontsize=FONT_SIZES['label'], fontweight='bold')
        axes2[pc_idx].axvline(x=0, color='black', linestyle='-', linewidth=0.8)
        axes2[pc_idx].grid(True, alpha=0.3)
        
        # Add loading values as text
        for i, (bar, value) in enumerate(zip(bars, top_features.values)):
            x_pos = value + (0.01 if value > 0 else -0.01)
            ha = 'left' if value > 0 else 'right'
            axes2[pc_idx].text(x_pos, bar.get_y() + bar.get_height()/2, f'{value:.3f}',
                              ha=ha, va='center', fontsize=FONT_SIZES['annotation'], fontweight='bold')
    
    plt.tight_layout()
    
    # Save plots
    heatmap_path = plots_dir / f"{dataset_name}_pca_component_loadings_heatmap.png"
    plt.figure(fig.number)
    plt.savefig(heatmap_path, dpi=300, bbox_inches='tight')
    plt.close()
    
    interpretation_path = plots_dir / f"{dataset_name}_pca_component_interpretation.png"
    plt.figure(fig2.number)
    plt.savefig(interpretation_path, dpi=300, bbox_inches='tight')
    plt.close()
    
    # Create summary text file
    summary_path = plots_dir / f"{dataset_name}_pca_component_summary.txt"
    with open(summary_path, 'w') as f:
        f.write(f"PCA Component Analysis Summary - {dataset_name}\n")
        f.write("="*60 + "\n\n")
        
        f.write(f"Total variance explained by first {n_components_to_show} components: "
                f"{sum(explained_variance):.1%}\n\n")
        
        for pc_name, info in component_interpretations.items():
            f.write(f"{pc_name} (Explains {info['explained_variance']:.1%} of variance):\n")
            f.write(f"Interpretation: {info['interpretation']}\n\n")
            
            f.write("Top Positive Contributors (features that increase with this component):\n")
            for feature, loading in info['top_positive'].items():
                f.write(f"  {feature.replace('_', ' ').title()}: {loading:.3f}\n")
            
            f.write("\nTop Negative Contributors (features that decrease with this component):\n")
            for feature, loading in info['top_negative'].items():
                f.write(f"  {feature.replace('_', ' ').title()}: {loading:.3f}\n")
            f.write("\n" + "-"*40 + "\n\n")
    
    print(f"        PCA interpretation saved to: {heatmap_path}")
    print(f"        Component details saved to: {interpretation_path}")
    print(f"        Summary saved to: {summary_path}")
    
    return component_interpretations


def interpret_component_meaning(top_positive, top_negative):
    """
    Generate human-readable interpretation of what a PCA component represents
    based on the features with highest positive and negative loadings.
    """
    # Define feature categories and their meanings
    feature_categories = {
        'speed': ['speed', 'velocity', 'displacement'],
        'track_length': ['length', 'duration', 'time', 'frame'],
        'directionality': ['direction', 'straight', 'angle', 'turn'],
        'confinement': ['confine', 'msd', 'diffusion', 'radius'],
        'motion_pattern': ['autocorr', 'correlation', 'pattern'],
        'geometry': ['area', 'perimeter', 'shape', 'size'],
        'intensity': ['intensity', 'brightness', 'signal'],
        'efficiency': ['efficiency', 'ratio']
    }
    
    def categorize_features(features):
        """Categorize features based on their names"""
        categories = {}
        for feature in features.index:
            feature_lower = feature.lower()
            for category, keywords in feature_categories.items():
                if any(keyword in feature_lower for keyword in keywords):
                    if category not in categories:
                        categories[category] = []
                    categories[category].append(feature)
                    break
        return categories
    
    # Categorize positive and negative features
    pos_categories = categorize_features(top_positive)
    neg_categories = categorize_features(top_negative)
    
    # Generate interpretation
    interpretation_parts = []
    
    # Positive associations
    if pos_categories:
        main_pos_category = max(pos_categories.keys(), key=lambda x: len(pos_categories[x]))
        if main_pos_category == 'speed':
            interpretation_parts.append("High Speed/Active Motion")
        elif main_pos_category == 'track_length':
            interpretation_parts.append("Long Duration Tracks")
        elif main_pos_category == 'directionality':
            interpretation_parts.append("Directional Motion")
        elif main_pos_category == 'confinement':
            interpretation_parts.append("Confined/Restricted Motion")
        else:
            interpretation_parts.append(f"High {main_pos_category.replace('_', ' ').title()}")
    
    # Negative associations
    if neg_categories:
        main_neg_category = max(neg_categories.keys(), key=lambda x: len(neg_categories[x]))
        if main_neg_category == 'speed':
            interpretation_parts.append("vs Low Speed/Static")
        elif main_neg_category == 'track_length':
            interpretation_parts.append("vs Short Duration")
        elif main_neg_category == 'directionality':
            interpretation_parts.append("vs Random Motion")
        elif main_neg_category == 'confinement':
            interpretation_parts.append("vs Free Motion")
        else:
            interpretation_parts.append(f"vs Low {main_neg_category.replace('_', ' ').title()}")
    
    if interpretation_parts:
        return " ".join(interpretation_parts)
    else:
        return "Mixed Feature Component"


def create_kernelpca_feature_importance(X_original, X_kpca, feature_names, plots_dir, dataset_name, n_components_to_show=5):
    """
    Analyze Kernel PCA components by computing correlation with original features.
    Since Kernel PCA doesn't have explicit loadings, we use correlation analysis.
    
    Parameters:
    -----------
    X_original : np.ndarray
        Original standardized feature matrix
    X_kpca : np.ndarray
        Kernel PCA transformed features
    feature_names : list
        List of original feature names
    plots_dir : Path
        Directory to save plots
    dataset_name : str
        Name for the dataset
    n_components_to_show : int
        Number of Kernel PCA components to analyze
    """
    import matplotlib.pyplot as plt
from utils import setup_plot_style
setup_plot_style('paper')
    import seaborn as sns
    import pandas as pd
    from scipy.stats import pearsonr
    
    print(f"        Creating Kernel PCA component interpretation for {dataset_name}...")
    
    # Map feature names to clearer display names
    display_names = map_feature_names_to_display_names(feature_names)
    
    n_components_available = min(n_components_to_show, X_kpca.shape[1])
    
    # Compute correlations between original features and Kernel PCA components
    correlations = np.zeros((len(feature_names), n_components_available))
    p_values = np.zeros((len(feature_names), n_components_available))
    
    for i, feature_name in enumerate(feature_names):
        for j in range(n_components_available):
            corr, p_val = pearsonr(X_original[:, i], X_kpca[:, j])
            correlations[i, j] = corr
            p_values[i, j] = p_val
    
    # Create correlation DataFrame with display names
    correlations_df = pd.DataFrame(
        correlations,
        columns=[f'KC{i+1}' for i in range(n_components_available)],
        index=display_names  # Use clearer display names
    )
    
    # Create interpretation plots
    fig, axes = plt.subplots(2, 1, figsize=(14, 12))
    
    # Plot 1: Heatmap of correlations
    # Show top features based on maximum absolute correlation
    max_correlations = correlations_df.abs().max(axis=1)
    top_features_idx = max_correlations.nlargest(20).index  # Show top 20 features
    correlations_top = correlations_df.loc[top_features_idx]
    
    sns.heatmap(correlations_top, annot=True, cmap='RdBu_r', center=0, 
                cbar_kws={'label': 'Correlation with KC'}, ax=axes[0], fmt='.3f')
    axes[0].set_title(f'Kernel PCA Component Correlations - Top Contributing Features\n{dataset_name}', 
                     fontsize=FONT_SIZES['subtitle'], fontweight='bold')
    axes[0].set_xlabel('Kernel PCA Components')
    axes[0].set_ylabel('Original Features')
    
    # Plot 2: Feature importance for each component
    n_top_features = 8
    fig2, axes2 = plt.subplots(1, min(n_components_available, 3), figsize=(15, 6))
    if min(n_components_available, 3) == 1:
        axes2 = [axes2]
    
    component_interpretations = {}
    
    for kc_idx in range(min(n_components_available, 3)):
        # Get top positive and negative correlations
        kc_correlations = correlations_df.iloc[:, kc_idx]
        top_positive = kc_correlations.nlargest(n_top_features//2)
        top_negative = kc_correlations.nsmallest(n_top_features//2)
        
        # Combine and sort by absolute value
        top_features = pd.concat([top_positive, top_negative])
        top_features = top_features.reindex(top_features.abs().sort_values(ascending=True).index)
        
        # Store interpretation
        component_interpretations[f'KC{kc_idx+1}'] = {
            'top_positive': top_positive.to_dict(),
            'top_negative': top_negative.to_dict(),
            'interpretation': interpret_kernelpca_component(top_positive, top_negative)
        }
        
        # Create bar plot
        colors = ['red' if x < 0 else 'blue' for x in top_features.values]
        bars = axes2[kc_idx].barh(range(len(top_features)), top_features.values, color=colors, alpha=0.7)
        
        axes2[kc_idx].set_yticks(range(len(top_features)))
        axes2[kc_idx].set_yticklabels([name.replace('_', ' ').title() for name in top_features.index], 
                                     fontsize=FONT_SIZES['annotation'])
        axes2[kc_idx].set_xlabel('Correlation with KC')
        axes2[kc_idx].set_title(f'KC{kc_idx+1} Feature Correlations\n'
                               f'{component_interpretations[f"KC{kc_idx+1}"]["interpretation"]}', 
                               fontsize=FONT_SIZES['label'], fontweight='bold')
        axes2[kc_idx].axvline(x=0, color='black', linestyle='-', linewidth=0.8)
        axes2[kc_idx].grid(True, alpha=0.3)
        
        # Add correlation values as text
        for i, (bar, value) in enumerate(zip(bars, top_features.values)):
            x_pos = value + (0.02 if value > 0 else -0.02)
            ha = 'left' if value > 0 else 'right'
            axes2[kc_idx].text(x_pos, bar.get_y() + bar.get_height()/2, f'{value:.3f}',
                              ha=ha, va='center', fontsize=FONT_SIZES['annotation'], fontweight='bold')
    
    plt.tight_layout()
    
    # Save plots
    heatmap_path = plots_dir / f"{dataset_name}_kernelpca_component_correlations_heatmap.png"
    plt.figure(fig.number)
    plt.savefig(heatmap_path, dpi=300, bbox_inches='tight')
    plt.close()
    
    interpretation_path = plots_dir / f"{dataset_name}_kernelpca_component_interpretation.png"
    plt.figure(fig2.number)
    plt.savefig(interpretation_path, dpi=300, bbox_inches='tight')
    plt.close()
    
    # Create summary text file
    summary_path = plots_dir / f"{dataset_name}_kernelpca_component_summary.txt"
    with open(summary_path, 'w') as f:
        f.write(f"Kernel PCA Component Analysis Summary - {dataset_name}\n")
        f.write("="*60 + "\n\n")
        
        f.write("Note: Kernel PCA uses non-linear transformations, so these correlations\n")
        f.write("represent the linear relationship between original features and the\n")
        f.write("kernel-transformed components.\n\n")
        
        for kc_name, info in component_interpretations.items():
            f.write(f"{kc_name}:\n")
            f.write(f"Interpretation: {info['interpretation']}\n\n")
            
            f.write("Most Positively Correlated Features:\n")
            for feature, corr in info['top_positive'].items():
                f.write(f"  {feature.replace('_', ' ').title()}: {corr:.3f}\n")
            
            f.write("\nMost Negatively Correlated Features:\n")
            for feature, corr in info['top_negative'].items():
                f.write(f"  {feature.replace('_', ' ').title()}: {corr:.3f}\n")
            f.write("\n" + "-"*40 + "\n\n")
    
    print(f"        Kernel PCA interpretation saved to: {heatmap_path}")
    print(f"        Component details saved to: {interpretation_path}")
    print(f"        Summary saved to: {summary_path}")
    
    return component_interpretations


def interpret_kernelpca_component(top_positive, top_negative):
    """
    Generate interpretation for Kernel PCA components based on feature correlations.
    """
    # Similar to PCA interpretation but acknowledge non-linear nature
    feature_categories = {
        'speed': ['speed', 'velocity', 'displacement'],
        'track_length': ['length', 'duration', 'time', 'frame'],
        'directionality': ['direction', 'straight', 'angle', 'turn'],
        'confinement': ['confine', 'msd', 'diffusion', 'radius'],
        'motion_pattern': ['autocorr', 'correlation', 'pattern'],
        'geometry': ['area', 'perimeter', 'shape', 'size'],
        'intensity': ['intensity', 'brightness', 'signal'],
        'efficiency': ['efficiency', 'ratio']
    }
    
    def categorize_features(features):
        categories = {}
        for feature in features.index:
            feature_lower = feature.lower()
            for category, keywords in feature_categories.items():
                if any(keyword in feature_lower for keyword in keywords):
                    if category not in categories:
                        categories[category] = []
                    categories[category].append(feature)
                    break
        return categories
    
    pos_categories = categorize_features(top_positive)
    neg_categories = categorize_features(top_negative)
    
    interpretation_parts = ["Non-linear:"]
    
    if pos_categories:
        main_pos_category = max(pos_categories.keys(), key=lambda x: len(pos_categories[x]))
        if main_pos_category == 'speed':
            interpretation_parts.append("High Motility")
        elif main_pos_category == 'track_length':
            interpretation_parts.append("Persistent Tracks")
        elif main_pos_category == 'directionality':
            interpretation_parts.append("Directed Motion")
        elif main_pos_category == 'confinement':
            interpretation_parts.append("Spatially Constrained")
        else:
            interpretation_parts.append(f"High {main_pos_category.replace('_', ' ').title()}")
    
    if neg_categories:
        main_neg_category = max(neg_categories.keys(), key=lambda x: len(neg_categories[x]))
        if main_neg_category == 'speed':
            interpretation_parts.append("vs Static Behavior")
        elif main_neg_category == 'track_length':
            interpretation_parts.append("vs Transient Tracks")
        elif main_neg_category == 'directionality':
            interpretation_parts.append("vs Erratic Motion")
        elif main_neg_category == 'confinement':
            interpretation_parts.append("vs Free Movement")
        else:
            interpretation_parts.append(f"vs Low {main_neg_category.replace('_', ' ').title()}")
    
    return " ".join(interpretation_parts) if len(interpretation_parts) > 1 else "Non-linear Feature Combination"


def create_patient_colored_tsne_umap(X_features, sample_names, unique_samples, sample_color_map, plots_dir, dataset_name, title_suffix="", X_original_scaled=None):
    """
    Create dedicated t-SNE and UMAP plots colored by patient groups.
    Both t-SNE and UMAP use the provided features (can be original, PCA, FastICA, KernelPCA, etc.).
    Uses a subset of data for visualization speed.
    
    Parameters:
    -----------
    X_features : np.ndarray
        Feature data for both t-SNE and UMAP visualization (can be original, PCA, etc.)
    sample_names : np.ndarray
        Array of sample/patient names for each data point
    unique_samples : list
        List of unique sample/patient names
    sample_color_map : dict
        Mapping of sample names to colors
    plots_dir : Path
        Directory to save plots
    dataset_name : str
        Name for the dataset (used in filenames and titles)
    title_suffix : str, optional
        Additional suffix for the plot title
    X_original_scaled : np.ndarray, optional
        Original scaled feature data (kept for backward compatibility, but not used)
    """
    import matplotlib.pyplot as plt
from utils import setup_plot_style
setup_plot_style('paper')
    from sklearn.manifold import TSNE
    import umap
    import numpy as np
    
    print(f"  Creating patient-colored t-SNE and UMAP plots for {dataset_name}...")
    
    # Use subset for visualization speed optimization
    n_total = len(X_features)
    max_viz_points = 3000  # Maximum points for t-SNE/UMAP visualization
    
    if n_total > max_viz_points:
        print(f"    Using subset of {max_viz_points}/{n_total} points for t-SNE/UMAP visualization (speed optimization)")
        # Stratified sampling to maintain sample proportions
        np.random.seed(42)  # For reproducibility
        
        # Get indices for each sample to maintain proportions
        subset_indices = []
        for sample in unique_samples:
            sample_mask = sample_names == sample
            sample_indices = np.where(sample_mask)[0]
            n_sample = len(sample_indices)
            
            if n_sample > 0:
                # Calculate proportion for this sample
                sample_proportion = n_sample / n_total
                n_sample_viz = max(1, int(sample_proportion * max_viz_points))
                
                # Randomly sample indices for this sample
                if n_sample_viz < n_sample:
                    sampled_indices = np.random.choice(sample_indices, n_sample_viz, replace=False)
                else:
                    sampled_indices = sample_indices
                
                subset_indices.extend(sampled_indices)
        
        subset_indices = np.array(subset_indices)
        X_tsne_data = X_features[subset_indices]
        X_umap_data = X_features[subset_indices]  
        sample_names_viz = sample_names[subset_indices]
    else:
        print(f"    Using all {n_total} points for t-SNE/UMAP visualization")
        X_tsne_data = X_features
        X_umap_data = X_features
        sample_names_viz = sample_names
    
    n_samples = len(X_tsne_data)
    
    # Calculate adaptive parameters
    tsne_perplexity = min(30, max(5, n_samples // 4))
    umap_n_neighbors = 30
    
    print(f"    Data shape: {X_features.shape}")
    print(f"    t-SNE perplexity: {tsne_perplexity}")
    print(f"    UMAP n_neighbors: {umap_n_neighbors}")
    print(f"    Unique patients: {len(unique_samples)}")
    print(f"    Both t-SNE and UMAP using {title_suffix} features")
    
    # Create side-by-side t-SNE and UMAP plot
    fig, axes = plt.subplots(1, 2, figsize=(20, 8))
    
    # t-SNE colored by patient (uses provided features)
    if n_samples >= 4:
        try:
            print("    Computing t-SNE...")
            tsne = TSNE(n_components=2, random_state=42, perplexity=tsne_perplexity, 
                       n_iter=1000, learning_rate='auto', init='random')
            X_tsne = tsne.fit_transform(X_tsne_data)
            
            # Plot each patient group with different colors
            for sample in unique_samples:
                mask = sample_names_viz == sample
                count = np.sum(mask)
                if count > 0:  # Only plot if sample has points in subset
                    color = sample_color_map[sample]
                    axes[0].scatter(X_tsne[mask, 0], X_tsne[mask, 1], 
                                  c=[color], label=f'{sample} (n={count})', 
                                  alpha=0.85, s=60, edgecolors='black', linewidth=0.8)
            
            axes[0].set_xlabel('t-SNE 1', fontsize=FONT_SIZES['label'])
            axes[0].set_ylabel('t-SNE 2', fontsize=FONT_SIZES['label'])
            viz_note = f" (viz subset: {n_samples:,})" if n_total > max_viz_points else f" ({n_samples:,} points)"
            axes[0].set_title(f't-SNE - Colored by Patient Group\n{dataset_name} {title_suffix}\n'
                            f'Perplexity: {tsne_perplexity}{viz_note}', fontsize=FONT_SIZES['subtitle'])
            axes[0].legend(bbox_to_anchor=(1.05, 1), loc='upper left', fontsize=FONT_SIZES['tick'])
            axes[0].grid(True, alpha=0.3)
            axes[0].set_facecolor('#f8f8f8')  # Light gray background for better contrast
            
            print(f"    t-SNE completed successfully")
            
        except Exception as e:
            print(f"    t-SNE failed: {e}")
            axes[0].text(0.5, 0.5, f't-SNE computation failed:\n{str(e)[:100]}...', 
                        ha='center', va='center', transform=axes[0].transAxes)
            axes[0].set_title('t-SNE - Failed', fontsize=FONT_SIZES['subtitle'])
    else:
        axes[0].text(0.5, 0.5, f'Insufficient data for t-SNE\n(need ≥4 samples, got {n_samples})', 
                    ha='center', va='center', transform=axes[0].transAxes)
        axes[0].set_title('t-SNE - Insufficient Data', fontsize=FONT_SIZES['subtitle'])
    
    # UMAP colored by patient (now uses same features as t-SNE)
    if n_samples >= 4:
        try:
            print(f"    Computing UMAP (using {title_suffix} features)...")
            reducer = umap.UMAP(n_components=2, random_state=42, 
                              n_neighbors=umap_n_neighbors, min_dist=0.0)
            X_umap = reducer.fit_transform(X_umap_data)
            
            # Plot each patient group with different colors
            for sample in unique_samples:
                mask = sample_names_viz == sample
                count = np.sum(mask)
                if count > 0:  # Only plot if sample has points in subset
                    color = sample_color_map[sample]
                    axes[1].scatter(X_umap[mask, 0], X_umap[mask, 1], 
                                  c=[color], label=f'{sample} (n={count})', 
                                  alpha=0.85, s=60, edgecolors='black', linewidth=0.8)
            
            axes[1].set_xlabel('UMAP 1', fontsize=FONT_SIZES['label'])
            axes[1].set_ylabel('UMAP 2', fontsize=FONT_SIZES['label'])
            umap_title = f'UMAP - Colored by Patient Group\n{dataset_name} {title_suffix}\n'
            viz_note = f" (viz subset: {n_samples:,})" if n_total > max_viz_points else f" ({n_samples:,} points)"
            umap_title += f'Neighbors: {umap_n_neighbors}{viz_note}'
            axes[1].set_title(umap_title, fontsize=FONT_SIZES['subtitle'])
            axes[1].legend(bbox_to_anchor=(1.05, 1), loc='upper left', fontsize=FONT_SIZES['tick'])
            axes[1].grid(True, alpha=0.3)
            axes[1].set_facecolor('#f8f8f8')  # Light gray background for better contrast
            
            print(f"    UMAP completed successfully")
            
        except Exception as e:
            print(f"    UMAP failed: {e}")
            axes[1].text(0.5, 0.5, f'UMAP computation failed:\n{str(e)[:100]}...', 
                        ha='center', va='center', transform=axes[1].transAxes)
            axes[1].set_title('UMAP - Failed', fontsize=FONT_SIZES['subtitle'])
    else:
        axes[1].text(0.5, 0.5, f'Insufficient data for UMAP\n(need ≥4 samples, got {n_samples})', 
                    ha='center', va='center', transform=axes[1].transAxes)
        axes[1].set_title('UMAP - Insufficient Data', fontsize=FONT_SIZES['subtitle'])
    
    plt.tight_layout()
    
    # Save the plot
    safe_dataset_name = dataset_name.replace(' ', '_').replace('/', '_')
    safe_title_suffix = title_suffix.replace(' ', '_').replace('/', '_')
    plot_filename = f"patient_colored_tsne_umap_{safe_dataset_name}_{safe_title_suffix}.png"
    plot_path = plots_dir / plot_filename
    plt.savefig(plot_path, dpi=300, bbox_inches='tight')
    plt.show()
    
    print(f"    Patient-colored t-SNE and UMAP plot saved to: {plot_path}")
    
    return plot_path
    
def create_cluster_sample_heatmap(combined_df, labels, algorithm, plots_dir):
    """Create cluster-sample distribution heatmap"""
    import matplotlib.pyplot as plt
from utils import setup_plot_style
setup_plot_style('paper')
    import seaborn as sns
    
    # Cluster-Sample distribution heatmap
    cluster_sample_df = combined_df[['sample']].copy()
    cluster_sample_df['cluster_id'] = labels
    
    # Remove noise points
    cluster_sample_df = cluster_sample_df[cluster_sample_df['cluster_id'] != -1]
    
    if len(cluster_sample_df) > 0:
        heatmap_data = cluster_sample_df.groupby(['cluster_id', 'sample']).size().unstack(fill_value=0)
        
        plt.figure(figsize=(10, 6))
        sns.heatmap(heatmap_data, annot=True, fmt='d', cmap='Blues', cbar_kws={'label': 'Number of ROIs'})
        plt.xlabel('Sample')
        plt.ylabel('Cluster ID')
        plt.title(f'ROI Distribution: Clusters vs Samples ({algorithm})')
        plt.tight_layout()
        plt.savefig(plots_dir / "cluster_sample_heatmap.png", dpi=300, bbox_inches='tight')
        plt.close()

if __name__ == "__main__":
    print('Starting analysis')
    # Run enhanced ROI clustering using statistical profiles:
    run_direct_track_clustering()
    run_statistical_roi_clustering()
    run_statistical_roi_clustering_leukemia()
    # Run direct track clustering (NEW: cluster tracks directly without ROI aggregation):
    #run_direct_track_clustering_leukemia()
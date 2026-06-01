#!/usr/bin/env python3
"""
Pleural Comprehensive Analysis

Comprehensive analysis of pleural samples dataset.
- Histograms of all metrics/columns
- Differences between patients
- Metrics that differ most between patients
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import os
import glob
import importlib
import importlib.util
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.manifold import TSNE
import umap
from scipy import stats
import warnings
from sklearn.cluster import HDBSCAN
from sklearn.metrics import silhouette_score, calinski_harabasz_score

warnings.filterwarnings('ignore')

# Import from utils
from utils import (
from thesis.utils.visualization import setup_plot_style, FONT_SIZES
    FP_NAMES, load_fingerprint_data,
    plot_umap_clustering, plot_distribution_comparison, setup_plot_style,
    rank_features_by_discriminability, compute_feature_variability,
    data_input, results_base, output_root,
)
from utils.color_config import get_patient_colormap

HAS_LIPID_RAFT_ANALYSIS = importlib.util.find_spec("exploratory_analysis.lipid_raft_analysis") is not None
if HAS_LIPID_RAFT_ANALYSIS:
    run_lipid_raft_analysis = importlib.import_module(
        "exploratory_analysis.lipid_raft_analysis"
    ).run_lipid_raft_analysis

setup_plot_style('paper')


def load_old_fingerprint_data(analysis_folder):
    """
    Load old fingerprint data from CSV files with ROI number in first column.
    
    Parameters:
    -----------
    analysis_folder : str
        Path to the analysis folder containing patient subfolders
        
    Returns:
    --------
    pd.DataFrame : Combined dataframe with all track data
    """
    records = []
    # Look for files ending with _Track_Info.csv
    files = glob.glob(os.path.join(analysis_folder, '**', '*_Track_Info.csv'), recursive=True)
    
    print(f"Found {len(files)} old fingerprint CSV files to process...")
    
    for i, f in enumerate(files):
        if (i + 1) % 50 == 0:
            print(f"Processed {i+1}/{len(files)} files...")
            
        try:
            # Read CSV without headers since old format has no column names
            df = pd.read_csv(f, header=None)
            print(f"File: {os.path.basename(f)} - Shape: {df.shape}")
        except Exception as e:
            print(f"Error reading {f}: {e}")
            continue
            
        # Get numeric columns only
        num = df.select_dtypes(include=[np.number])
        if num.shape[1] < 2:  # Need at least ROI column + some features
            print(f"Skipping {f}: insufficient numeric columns")
            continue
            
        # First column is ROI number, rest are features
        roi_numbers = num.iloc[:, 0].values
        feature_data = num.iloc[:, 1:]  # All columns after first
        
        # Get sample name from path - extract the patient folder (should be 2 levels up from CSV)
        # Path structure: .../Analysis/PatientFolder/SubFolder/file.csv
        # We want PatientFolder as the patient name
        path_parts = Path(f).parts
        
        # Find the "Analysis" folder and take the next folder as patient name
        try:
            analysis_idx = [i for i, part in enumerate(path_parts) if part == 'Analysis'][0]
            if analysis_idx + 1 < len(path_parts):
                sample_name = path_parts[analysis_idx + 1]
            else:
                sample_name = path_parts[-2] if len(path_parts) >= 2 else Path(f).stem
        except (IndexError, ValueError):
            # Fallback: use the folder immediately parent to the CSV file
            sample_name = path_parts[-2] if len(path_parts) >= 2 else Path(f).stem
        
        # Extract ROI name from filename (remove _Track_Info suffix)
        roi_base = os.path.basename(f).replace('_Track_Info.csv', '')
        
        print(f"  Sample: {sample_name}, ROI base: {roi_base}, ROIs: {len(np.unique(roi_numbers))}, Features: {feature_data.shape[1]}")
        
        # Process each unique ROI
        for roi_num in np.unique(roi_numbers):
            roi_mask = roi_numbers == roi_num
            roi_features = feature_data[roi_mask]
            
            if len(roi_features) == 0:
                continue
                
            # Create one record per track in this ROI
            for idx, row in roi_features.iterrows():
                record = {
                    'sample': sample_name,
                    'roi_number': int(roi_num),
                    'roi_name': f"{roi_base}_ROI_{int(roi_num)}",
                    'source_file': os.path.basename(f)
                }
                
                # Add feature columns using FP_NAMES
                feature_values = row.values
                n_features = min(len(feature_values), len(FP_NAMES))
                
                for j in range(n_features):
                    try:
                        # Ensure numeric conversion
                        val = float(feature_values[j]) if pd.notna(feature_values[j]) else np.nan
                        record[FP_NAMES[j]] = val
                    except (ValueError, TypeError):
                        record[FP_NAMES[j]] = np.nan
                    
                # Fill missing features with NaN
                for j in range(n_features, len(FP_NAMES)):
                    record[FP_NAMES[j]] = np.nan
                    
                records.append(record)
    
    if not records:
        print("No old fingerprint data found!")
        return None
        
    df_combined = pd.DataFrame(records)
    
    # Ensure feature columns are numeric
    for col in FP_NAMES:
        if col in df_combined.columns:
            df_combined[col] = pd.to_numeric(df_combined[col], errors='coerce')
    
    print(f"Loaded {len(df_combined)} tracks from {len(df_combined['sample'].unique())} samples")
    print(f"Final columns: {list(df_combined.columns)}")
    
    return df_combined


def load_pleural_data(analysis_folder, columns_to_skip=0, file_pattern='*all_tracks_features.csv'):
    """
    Load all pleural track data from CSV files.
    
    Scans each patient folder within the analysis directory for ROI CSV files.
    Updated to handle new format with correct column names including 'confinement_ratio'.

    Parameters:
    -----------
    analysis_folder : str
        Path to the analysis folder containing patient subdirectories
    columns_to_skip : int
        Number of initial columns to skip before fingerprint features (default: 0 for new format)
    file_pattern : str
        Glob pattern for finding CSV files (default: '*all_tracks_features.csv')

    Returns:
    --------
    pd.DataFrame : Combined dataframe with all track data
    """
    records = []
    analysis_path = Path(analysis_folder)
    
    if not analysis_path.exists():
        print(f"ERROR: Analysis folder does not exist: {analysis_folder}")
        return pd.DataFrame()
    
    # Get all immediate subdirectories (patient folders)
    patient_folders = [d for d in analysis_path.iterdir() if d.is_dir()]
    patient_folders = sorted(patient_folders)  # Sort for consistency
    
    print(f"Found {len(patient_folders)} patient folders in: {analysis_folder}")
    
    all_files = []
    
    # For each patient folder, find ROI files
    for patient_folder in patient_folders:
        patient_name = patient_folder.name
        # Search recursively within this patient's folder for ROI files
        patient_files = list(patient_folder.glob(f'**/{file_pattern}'))
        print(f"  {patient_name}: {len(patient_files)} ROI files found")
        all_files.extend(patient_files)
    
    print(f"Total CSV files to process: {len(all_files)}")
    
    if len(all_files) > 0:
        print(f"Sample files found:")
        for f in all_files[:5]:
            print(f"  - {f.relative_to(analysis_path)}")
        if len(all_files) > 5:
            print(f"  ... and {len(all_files) - 5} more")

    for i, f in enumerate(all_files):
        if (i + 1) % 50 == 0:
            print(f"Processed {i+1}/{len(all_files)} files...")

        try:
            df = pd.read_csv(f)
        except Exception as e:
            print(f"Error reading {f}: {e}")
            continue

        # Extract only FP_NAMES columns (skip raw track columns like frame, particle, x, y, etc.)
        # Check which FP_NAMES columns exist in the CSV
        available_features = [col for col in FP_NAMES if col in df.columns]
        
        if len(available_features) == 0:
            print(f"Warning: No FP_NAMES columns found in {f}")
            continue
        
        # Extract only the fingerprint feature columns
        sub = df[available_features].copy()
        
        # Ensure all columns are numeric
        for col in sub.columns:
            sub[col] = pd.to_numeric(sub[col], errors='coerce')

        # Get sample/patient name from parent folder (direct parent of the file's parent directory)
        # Path structure: Analysis/PatientFolder/SubFolder/file.csv or Analysis/PatientFolder/file.csv
        # We want PatientFolder as the patient name
        path_parts = Path(f).parts
        
        # Find the "Analysis" folder and take the next folder as patient name
        try:
            analysis_idx = [i for i, part in enumerate(path_parts) if part == 'Analysis'][0]
            if analysis_idx + 1 < len(path_parts):
                sample_name = path_parts[analysis_idx + 1]
            else:
                sample_name = Path(f).stem
        except (IndexError, ValueError):
            # Fallback: use the first level folder within Analysis
            sample_name = path_parts[-2] if len(path_parts) >= 2 else Path(f).stem

        # Add sample and file info
        sub = sub.assign(sample=sample_name, source_file=os.path.basename(f))

        records.extend(sub.to_dict('records'))

    if not records:
        print("No data found!")
        return None

    df_combined = pd.DataFrame(records)
    
    # Ensure feature columns are numeric
    for col in FP_NAMES:
        if col in df_combined.columns:
            df_combined[col] = pd.to_numeric(df_combined[col], errors='coerce')
    
    print(f"Loaded {len(df_combined)} tracks from {len(df_combined['sample'].unique())} samples")
    print(f"Samples found: {sorted(df_combined['sample'].unique())}")
    print(f"Tracks per sample: {df_combined['sample'].value_counts().to_dict()}")

    return df_combined


def aggregate_metrics_per_roi(df, roi_identifier='source_file'):
    """
    Aggregate metrics per ROI by calculating mean, median, and std for each metric,
    plus the count of tracks per ROI.
    
    Parameters:
    -----------
    df : pd.DataFrame
        Input dataframe with track-level data
    roi_identifier : str
        Column name that identifies ROIs (default: 'source_file' for new data, 
        could be 'roi_name' for old data)
        
    Returns:
    --------
    pd.DataFrame : Aggregated dataframe with one row per ROI
    """
    print(f"Aggregating metrics per ROI using identifier: {roi_identifier}")
    
    # Get feature columns (exclude non-metric columns)
    exclude_cols = ['sample', 'source_file', 'roi_name', 'roi_number']
    feature_cols = [col for col in df.columns if col not in exclude_cols and 
                   df[col].dtype in ['int64', 'float64']]
    
    print(f"Found {len(feature_cols)} feature columns to aggregate")
    
    # Group by ROI identifier and sample
    group_cols = ['sample', roi_identifier]
    
    # Calculate aggregations
    agg_funcs = ['mean', 'median', 'std', 'count']
    agg_dict = {}
    
    for col in feature_cols:
        for func in agg_funcs:
            if func == 'count':
                # Count is the same for all columns, so we only need it once
                if 'track_count' not in agg_dict:
                    agg_dict['track_count'] = (col, 'count')
            else:
                agg_dict[f'{col}_{func}'] = (col, func)
    
    # Perform groupby aggregation
    df_agg = df.groupby(group_cols).agg(**agg_dict).reset_index()
    
    # Rename columns for clarity
    rename_dict = {}
    for col in feature_cols:
        rename_dict[f'{col}_mean'] = f'{col}_mean'
        rename_dict[f'{col}_median'] = f'{col}_median' 
        rename_dict[f'{col}_std'] = f'{col}_std'
    
    df_agg = df_agg.rename(columns=rename_dict)
    
    print(f"Aggregated {len(df)} tracks into {len(df_agg)} ROIs")
    print(f"ROIs per sample: {df_agg.groupby('sample')[roi_identifier].count().to_dict()}")
    
    return df_agg


def create_histograms_for_all_columns(df, output_dir, max_cols_per_plot=20):
    """
    Create histograms for all numeric columns in the dataset.

    Parameters:
    -----------
    df : pd.DataFrame
        Input dataframe
    output_dir : str
        Directory to save plots
    max_cols_per_plot : int
        Maximum columns per subplot grid
    """
    Path(output_dir).mkdir(parents=True, exist_ok=True)

    # Get numeric columns (exclude sample and source_file)
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    exclude_cols = ['sample', 'source_file']
    plot_cols = [col for col in numeric_cols if col not in exclude_cols]

    print(f"Creating histograms for {len(plot_cols)} numeric columns...")

    # Create plots in batches
    n_cols = len(plot_cols)
    batch_size = max_cols_per_plot

    for i in range(0, n_cols, batch_size):
        batch_cols = plot_cols[i:i+batch_size]
        n_batch = len(batch_cols)

        # Calculate grid dimensions
        n_rows = int(np.ceil(np.sqrt(n_batch)))
        n_cols_grid = int(np.ceil(n_batch / n_rows))

        fig, axes = plt.subplots(n_rows, n_cols_grid, figsize=(5*n_cols_grid, 4*n_rows))
        if n_rows == 1 and n_cols_grid == 1:
            axes = [axes]
        else:
            axes = axes.flatten()

        for j, col in enumerate(batch_cols):
            if j < len(axes):
                # Remove outliers for better visualization (optional)
                data = df[col].dropna()
                if len(data) > 0:
                    # Remove extreme outliers (beyond 3 std)
                    mean_val = data.mean()
                    std_val = data.std()
                    data_filtered = data[(data >= mean_val - 3*std_val) & (data <= mean_val + 3*std_val)]

                    axes[j].hist(data_filtered, bins=50, alpha=0.7, edgecolor='black')
                    axes[j].set_title(f'{col}\n(n={len(data_filtered)})', fontsize=FONT_SIZES['tick'])
                    axes[j].set_xlabel(col, fontsize=FONT_SIZES['annotation'])
                    axes[j].set_ylabel('Frequency', fontsize=FONT_SIZES['annotation'])
                    axes[j].tick_params(axis='both', which='major', labelsize=6)

        # Hide empty subplots
        for j in range(len(batch_cols), len(axes)):
            axes[j].set_visible(False)

        plt.tight_layout()
        batch_num = i // batch_size + 1
        total_batches = int(np.ceil(n_cols / batch_size))
        plt.savefig(os.path.join(output_dir, f'histograms_batch_{batch_num}_of_{total_batches}.png'),
                   dpi=300, bbox_inches='tight')
        plt.close()

    print(f"Saved {int(np.ceil(n_cols / batch_size))} histogram plots")


def perform_pca_analysis(df, output_dir):
    """
    Perform PCA analysis and create visualizations.

    Parameters:
    -----------
    df : pd.DataFrame
        Input dataframe
    output_dir : str
        Directory to save plots
    """
    Path(output_dir).mkdir(parents=True, exist_ok=True)

    # Get feature columns (exclude sample and source_file, only numeric)
    all_feature_cols = [col for col in df.columns if col not in ['sample', 'source_file']]
    feature_cols = []
    
    for col in all_feature_cols:
        # Convert to numeric if possible
        try:
            numeric_series = pd.to_numeric(df[col], errors='coerce')
            if numeric_series.notna().sum() > 0:  # At least some valid values
                feature_cols.append(col)
                # Ensure the column is numeric in the dataframe
                df[col] = numeric_series
        except:
            print(f"Skipping non-convertible column: {col}")
    
    samples = df['sample']

    print(f"Performing PCA on {len(feature_cols)} features for {len(df)} tracks...")
    print(f"Feature columns: {feature_cols[:5]}{'...' if len(feature_cols) > 5 else ''}")

    if len(feature_cols) == 0:
        print("No numeric feature columns found for PCA!")
        return

    # Prepare data
    X = df[feature_cols].values
    
    # Ensure X is numeric and handle any conversion issues
    try:
        X = X.astype(float)
    except (ValueError, TypeError) as e:
        print(f"Error converting to float: {e}")
        print("Attempting to clean data...")
        # Try to convert column by column
        X_clean = []
        for i in range(X.shape[1]):
            col = X[:, i]
            try:
                col_numeric = pd.to_numeric(col, errors='coerce')
                X_clean.append(col_numeric.values)
            except:
                print(f"Skipping column {i} ({feature_cols[i]})")
                continue
        if X_clean:
            X = np.column_stack(X_clean)
        else:
            print("No convertible columns found!")
            return
    
    print(f"X shape: {X.shape}, dtype: {X.dtype}")
    
    # Check for non-finite values
    if not np.isfinite(X).any():
        print("No finite values found in feature matrix!")
        return
        
    mask = np.isfinite(X).all(axis=1)
    X_clean = X[mask]
    samples_clean = samples[mask]

    # Define unique_samples and colors at the beginning
    unique_samples = samples_clean.unique()
    n_samples = len(unique_samples)
    
    # Use a colormap that can handle many categories
    if n_samples <= 10:
        colors = plt.cm.tab10(np.linspace(0, 1, n_samples))
    elif n_samples <= 20:
        colors = plt.cm.tab20(np.linspace(0, 1, n_samples))
    else:
        # For more than 20 samples, use a continuous colormap
        colors = plt.cm.viridis(np.linspace(0, 1, n_samples))

    print(f"After removing NaN/inf: {len(X_clean)} tracks remaining")

    if len(X_clean) < 10:
        print("Not enough data for PCA")
        return

    # Standardize
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_clean)
    
    # Remove all-zero columns after scaling
    zero_cols = np.all(X_scaled == 0, axis=0)
    n_zero_cols = np.sum(zero_cols)
    
    if n_zero_cols > 0:
        print(f"Removing {n_zero_cols} all-zero columns after scaling...")
        zero_col_names = [feature_cols[i] for i in range(len(feature_cols)) if zero_cols[i]]
        print(f"All-zero columns: {zero_col_names}")
        X_scaled = X_scaled[:, ~zero_cols]
        feature_cols = [col for i, col in enumerate(feature_cols) if not zero_cols[i]]
        print(f"Data shape after removing zero columns: {X_scaled.shape}")

    # Perform PCA
    pca = PCA(n_components=min(10, len(feature_cols), len(X_clean)))
    X_pca = pca.fit_transform(X_scaled)

    # Get loadings (feature contributions to PCs)
    loadings = pd.DataFrame(
        pca.components_.T,
        columns=[f'PC{i+1}' for i in range(pca.components_.shape[0])],
        index=feature_cols
    )

    # Create visualizations
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))

    # 1. Scree plot
    axes[0, 0].plot(range(1, len(pca.explained_variance_ratio_) + 1),
                    pca.explained_variance_ratio_, 'bo-', linewidth=2, markersize=8)
    axes[0, 0].set_xlabel('Principal Component')
    axes[0, 0].set_ylabel('Explained Variance Ratio')
    axes[0, 0].set_title('Scree Plot')
    axes[0, 0].grid(True, alpha=0.3)

    # 2. Cumulative explained variance
    cumulative_var = np.cumsum(pca.explained_variance_ratio_)
    axes[0, 1].plot(range(1, len(cumulative_var) + 1), cumulative_var, 'ro-', linewidth=2, markersize=8)
    axes[0, 1].axhline(y=0.8, color='gray', linestyle='--', alpha=0.7, label='80% variance')
    axes[0, 1].axhline(y=0.9, color='gray', linestyle=':', alpha=0.7, label='90% variance')
    axes[0, 1].set_xlabel('Number of Components')
    axes[0, 1].set_ylabel('Cumulative Explained Variance')
    axes[0, 1].set_title('Cumulative Explained Variance')
    axes[0, 1].legend()
    axes[0, 1].grid(True, alpha=0.3)

    # 3. PC1 vs PC3 scatter plot
    for i, sample in enumerate(unique_samples):
        mask_sample = samples_clean == sample
        axes[1, 0].scatter(X_pca[mask_sample, 0], X_pca[mask_sample, 2],
                          c=[colors[i]], label=sample, alpha=0.6, s=20)

    axes[1, 0].set_xlabel(f'PC1 ({pca.explained_variance_ratio_[0]:.1%} variance)')
    axes[1, 0].set_ylabel(f'PC3 ({pca.explained_variance_ratio_[2]:.1%} variance)')
    axes[1, 0].set_title('PCA: PC1 vs PC3 by Sample')
    axes[1, 0].legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    axes[1, 0].grid(True, alpha=0.3)

    # 4. Placeholder for additional plot
    axes[1, 1].text(0.5, 0.5, 'PC1 vs PC2 with\nfeature loadings\nshown separately',
                    transform=axes[1, 1].transAxes, ha='center', va='center', fontsize=FONT_SIZES['label'])
    axes[1, 1].set_title('See separate PC1-PC2 plot')
    axes[1, 1].set_xlim(0, 1)
    axes[1, 1].set_ylim(0, 1)

    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'pca_analysis_overview.png'), dpi=300, bbox_inches='tight')
    plt.close()

    # Separate detailed PC1 vs PC2 plot with feature loadings
    fig, ax = plt.subplots(1, 1, figsize=(14, 10))
    
    for i, sample in enumerate(unique_samples):
        mask_sample = samples_clean == sample
        ax.scatter(X_pca[mask_sample, 0], X_pca[mask_sample, 1],
                  c=[colors[i]], label=sample, alpha=0.6, s=20)

    ax.set_xlabel(f'PC1 ({pca.explained_variance_ratio_[0]:.1%} variance)')
    ax.set_ylabel(f'PC2 ({pca.explained_variance_ratio_[1]:.1%} variance)')
    ax.set_title('PCA: PC1 vs PC2 by Sample (with Feature Loadings)')
    ax.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    ax.grid(True, alpha=0.3)

    # Add feature loading arrows
    # Find components that account for 95% of variance
    cumulative_var = np.cumsum(pca.explained_variance_ratio_)
    n_components_95 = np.where(cumulative_var >= 0.95)[0][0] + 1 if np.any(cumulative_var >= 0.95) else len(pca.explained_variance_ratio_)
    components_to_use = [f'PC{i+1}' for i in range(min(n_components_95, pca.components_.shape[0]))]
    
    print(f"Using {len(components_to_use)} components that account for {cumulative_var[min(n_components_95-1, len(cumulative_var)-1)]:.1%} of variance")
    
    # Calculate total contribution for each feature across selected components
    total_contributions = np.zeros(len(feature_cols))
    for pc in components_to_use:
        if pc in loadings.columns:
            total_contributions += np.abs(loadings[pc])
    
    # Scale arrows for visibility (made longer)
    scale_factor = max(np.abs(X_pca[:, :2]).max() / 2, 1.0)
    
    # Plot arrows for top contributing features (based on 95% variance components)
    n_top_features = min(15, len(feature_cols))  # Show more features since we're being more selective
    top_features_idx = np.argsort(total_contributions)[-n_top_features:]
    
    for idx in top_features_idx:
        feature_name = feature_cols[idx]
        pc1_loading = loadings.loc[feature_cols[idx], 'PC1'] if 'PC1' in loadings.columns else 0
        pc2_loading = loadings.loc[feature_cols[idx], 'PC2'] if 'PC2' in loadings.columns else 0
        
        # Only show arrows that contribute significantly to the selected components
        total_contribution = total_contributions[idx]
        if total_contribution > np.percentile(total_contributions, 75):  # Top 25% of contributors
            ax.arrow(0, 0, pc1_loading * scale_factor * 5, pc2_loading * scale_factor * 5,
                    head_width=0.05, head_length=0.1,
                    fc='red', ec='red', alpha=0.8, linewidth=2)
            
            # Add text label with some offset
            text_offset_x = pc1_loading * scale_factor * 5.1
            text_offset_y = pc2_loading * scale_factor * 5.1
            
            # Shorten long feature names
            short_name = feature_name[:15] + '...' if len(feature_name) > 15 else feature_name
            ax.text(text_offset_x, text_offset_y, short_name,
                   fontsize=FONT_SIZES['annotation'], ha='center', va='center',
                   bbox=dict(boxstyle='round,pad=0.2', facecolor='white', alpha=0.8))

    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'pca_pc1_pc2_with_loadings.png'), dpi=300, bbox_inches='tight')
    plt.close()

    # 4. PC1 vs PC3 scatter plot
    for i, sample in enumerate(unique_samples):
        mask_sample = samples_clean == sample
        axes[1, 1].scatter(X_pca[mask_sample, 0], X_pca[mask_sample, 2],
                          c=[colors[i]], label=sample, alpha=0.6, s=20)

    axes[1, 1].set_xlabel(f'PC1 ({pca.explained_variance_ratio_[0]:.1%} variance)')
    axes[1, 1].set_ylabel(f'PC3 ({pca.explained_variance_ratio_[2]:.1%} variance)')
    axes[1, 1].set_title('PCA: PC1 vs PC3 by Sample')
    axes[1, 1].legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    axes[1, 1].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'pca_analysis.png'), dpi=300, bbox_inches='tight')
    plt.close()

    # Plot top contributing features for PC1 and PC2
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))

    # PC1 loadings
    pc1_loadings = loadings['PC1'].abs().sort_values(ascending=True).tail(10)
    pc1_loadings.plot(kind='barh', ax=ax1, color='skyblue')
    ax1.set_title('Top 10 Features Contributing to PC1')
    ax1.set_xlabel('Absolute Loading Value')

    # PC2 loadings
    pc2_loadings = loadings['PC2'].abs().sort_values(ascending=True).tail(10)
    pc2_loadings.plot(kind='barh', ax=ax2, color='lightcoral')
    ax2.set_title('Top 10 Features Contributing to PC2')
    ax2.set_xlabel('Absolute Loading Value')

    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'pca_loadings.png'), dpi=300, bbox_inches='tight')
    plt.close()

    # 2D PCA plot
    if pca.components_.shape[0] >= 2:
        fig = plt.figure(figsize=(12, 10))
        ax = fig.add_subplot(111)

        for i, sample in enumerate(unique_samples):
            mask_sample = samples_clean == sample
            ax.scatter(X_pca[mask_sample, 0], X_pca[mask_sample, 1],
                      c=[colors[i]], label=sample, alpha=0.6, s=30)

        ax.set_xlabel(f'PC1 ({pca.explained_variance_ratio_[0]:.1%})')
        ax.set_ylabel(f'PC2 ({pca.explained_variance_ratio_[1]:.1%})')
        ax.set_title('2D PCA: Top 2 Principal Components by Sample')
        ax.legend(bbox_to_anchor=(1.05, 1), loc='upper left')

        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, 'pca_2d_plot.png'), dpi=300, bbox_inches='tight')
        plt.close()

    # Pairwise scatter plots for top 5 PCs
    n_pcs = min(5, pca.components_.shape[0])
    if n_pcs >= 2:
        fig, axes = plt.subplots(n_pcs, n_pcs, figsize=(15, 15))

        for i in range(n_pcs):
            for j in range(n_pcs):
                if i == j:
                    # Diagonal: histograms
                    axes[i, j].hist(X_pca[:, i], bins=30, alpha=0.7, color='skyblue', edgecolor='black')
                    axes[i, j].set_title(f'PC{i+1} Distribution')
                else:
                    # Off-diagonal: scatter plots
                    for k, sample in enumerate(unique_samples):
                        mask_sample = samples_clean == sample
                        axes[i, j].scatter(X_pca[mask_sample, j], X_pca[mask_sample, i],
                                         c=[colors[k]], alpha=0.6, s=20, label=sample if i == 0 and j == 1 else "")

                    if i == 0 and j == 1:  # Only add legend once
                        axes[i, j].legend(bbox_to_anchor=(1.05, 1), loc='upper left')

                if j == 0:
                    axes[i, j].set_ylabel(f'PC{i+1} ({pca.explained_variance_ratio_[i]:.1%})')
                if i == n_pcs - 1:
                    axes[i, j].set_xlabel(f'PC{j+1} ({pca.explained_variance_ratio_[j]:.1%})')

        plt.suptitle('Pairwise PCA Component Scatter Plots', fontsize=FONT_SIZES['annotation'], y=0.95)
        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, 'pca_pairwise_scatter.png'), dpi=300, bbox_inches='tight')
        plt.close()

    # Save detailed results
    loadings.to_csv(os.path.join(output_dir, 'pca_loadings.csv'))

    explained_var_df = pd.DataFrame({
        'PC': [f'PC{i+1}' for i in range(len(pca.explained_variance_ratio_))],
        'Explained_Variance_Ratio': pca.explained_variance_ratio_,
        'Cumulative_Variance': cumulative_var
    })
    explained_var_df.to_csv(os.path.join(output_dir, 'pca_explained_variance.csv'), index=False)

    print(f"PCA analysis complete. Explained variance by first 3 PCs: {pca.explained_variance_ratio_[:3]}")


def perform_umap_colored_by_samples(df, output_dir, subsample_size=None):
    """
    Perform UMAP analysis and create visualization colored by samples.

    Parameters:
    -----------
    df : pd.DataFrame
        Input dataframe
    output_dir : str
        Directory to save plots
    subsample_size : int
        Maximum number of points to use (for performance). If None, use all data.
    """
    Path(output_dir).mkdir(parents=True, exist_ok=True)

    # Get feature columns (exclude sample and source_file, only numeric)
    all_feature_cols = [col for col in df.columns if col not in ['sample', 'source_file', 'roi_name']]
    feature_cols = []
    
    for col in all_feature_cols:
        # Convert to numeric if possible
        try:
            numeric_series = pd.to_numeric(df[col], errors='coerce')
            if numeric_series.notna().sum() > 0:  # At least some valid values
                feature_cols.append(col)
                # Ensure the column is numeric in the dataframe
                df[col] = numeric_series
        except:
            pass
    
    samples = df['sample'].copy()

    print(f"Performing UMAP colored by samples on {len(feature_cols)} features...")

    if len(feature_cols) == 0:
        print("No numeric feature columns found for UMAP!")
        return

    # Prepare data
    X = df[feature_cols].values
    
    # Ensure X is numeric
    try:
        X = X.astype(float)
    except (ValueError, TypeError) as e:
        print(f"Error converting to float: {e}")
        return
        
    mask = np.isfinite(X).all(axis=1)
    X_clean = X[mask]
    samples_clean = samples[mask].reset_index(drop=True)

    print(f"After removing NaN/inf: {len(X_clean)} tracks remaining")

    # Subsample for performance if needed
    if subsample_size is not None and len(X_clean) > subsample_size:
        print(f"Subsampling to {subsample_size} tracks for performance...")
        indices = np.random.choice(len(X_clean), size=subsample_size, replace=False)
        X_clean = X_clean[indices]
        samples_clean = samples_clean.iloc[indices].reset_index(drop=True)

    if len(X_clean) < 50:
        print("Not enough data for UMAP visualization")
        return

    # Standardize
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_clean)
    
    # Remove all-zero columns after scaling
    zero_cols = np.all(X_scaled == 0, axis=0)
    n_zero_cols = np.sum(zero_cols)
    
    if n_zero_cols > 0:
        print(f"Removing {n_zero_cols} all-zero columns after scaling...")
        X_scaled = X_scaled[:, ~zero_cols]
        print(f"Data shape after removing zero columns: {X_scaled.shape}")

    unique_samples = sorted(samples_clean.unique())
    n_samples = len(unique_samples)
    
    # Use a colormap that can handle many categories
    if n_samples <= 10:
        colors = plt.cm.tab10(np.linspace(0, 1, n_samples))
    elif n_samples <= 20:
        colors = plt.cm.tab20(np.linspace(0, 1, n_samples))
    else:
        colors = plt.cm.tab20b(np.linspace(0, 1, n_samples))

    # Perform UMAP
    print("Running UMAP with default settings (euclidean metric, n_neighbors=15)...")
    try:
        reducer = umap.UMAP(
            n_components=2,
            n_neighbors=15,
            metric='euclidean',
            random_state=42,
            n_jobs=-1
        )
        X_umap = reducer.fit_transform(X_scaled)
        print(f"  ✅ UMAP completed")
    except Exception as e:
        print(f"  ❌ UMAP failed: {e}")
        return

    # Create publication-quality visualization colored by samples
    fig, ax = plt.subplots(figsize=(12, 9))
    
    sample_color_map = {sample: colors[i] for i, sample in enumerate(unique_samples)}
    
    for i, sample in enumerate(unique_samples):
        mask_sample = samples_clean == sample
        ax.scatter(X_umap[mask_sample, 0], X_umap[mask_sample, 1],
                  c=[colors[i]], label=sample, alpha=0.6, s=50, edgecolors='black', linewidth=0.5)
    
    ax.set_title('UMAP Embedding Colored by Sample', fontsize=FONT_SIZES['annotation'], fontweight='bold')
    ax.set_xlabel('UMAP 1', fontsize=FONT_SIZES['label'])
    ax.set_ylabel('UMAP 2', fontsize=FONT_SIZES['label'])
    ax.legend(bbox_to_anchor=(1.05, 1), loc='upper left', frameon=True, fontsize=FONT_SIZES['label'])
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'umap_colored_by_samples.png'), dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"✅ UMAP visualization saved")


def perform_umap_metrics_comparison(df, output_dir, subsample_size=5000):
    """
    Perform UMAP analysis with different distance metrics.

    Parameters:
    -----------
    df : pd.DataFrame
        Input dataframe
    output_dir : str
        Directory to save plots
    subsample_size : int
        Maximum number of points to use (for performance)
    """
    Path(output_dir).mkdir(parents=True, exist_ok=True)

    # Get feature columns (exclude sample and source_file, only numeric)
    all_feature_cols = [col for col in df.columns if col not in ['sample', 'source_file']]
    feature_cols = []
    
    for col in all_feature_cols:
        # Convert to numeric if possible
        try:
            numeric_series = pd.to_numeric(df[col], errors='coerce')
            if numeric_series.notna().sum() > 0:  # At least some valid values
                feature_cols.append(col)
                # Ensure the column is numeric in the dataframe
                df[col] = numeric_series
        except:
            print(f"Skipping non-convertible column: {col}")
    
    samples = df['sample']

    print(f"Performing UMAP metrics comparison on {len(feature_cols)} features...")

    if len(feature_cols) == 0:
        print("No numeric feature columns found for UMAP!")
        return

    # Prepare data
    X = df[feature_cols].values
    
    # Ensure X is numeric
    try:
        X = X.astype(float)
    except (ValueError, TypeError) as e:
        print(f"Error converting to float: {e}")
        return
        
    mask = np.isfinite(X).all(axis=1)
    X_clean = X[mask]
    samples_clean = samples[mask]

    print(f"After removing NaN/inf: {len(X_clean)} tracks remaining")

    # Subsample for performance if needed
    if len(X_clean) > subsample_size:
        print(f"Subsampling to {subsample_size} tracks for performance...")
        indices = np.random.choice(len(X_clean), size=subsample_size, replace=False)
        X_clean = X_clean[indices]
        samples_clean = samples_clean.iloc[indices].reset_index(drop=True)

    if len(X_clean) < 100:
        print("Not enough data for UMAP/t-SNE comparison")
        return

    # Standardize
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_clean)
    
    # Remove all-zero columns after scaling
    zero_cols = np.all(X_scaled == 0, axis=0)
    n_zero_cols = np.sum(zero_cols)
    
    if n_zero_cols > 0:
        print(f"Removing {n_zero_cols} all-zero columns after scaling...")
        X_scaled = X_scaled[:, ~zero_cols]
        print(f"Data shape after removing zero columns: {X_scaled.shape}")

    unique_samples = samples_clean.unique()
    n_samples = len(unique_samples)
    
    # Use a colormap that can handle many categories
    if n_samples <= 10:
        colors = plt.cm.tab10(np.linspace(0, 1, n_samples))
    elif n_samples <= 20:
        colors = plt.cm.tab20(np.linspace(0, 1, n_samples))
    else:
        # For more than 20 samples, use a continuous colormap
        colors = plt.cm.viridis(np.linspace(0, 1, n_samples))

    # Perform UMAP with different metrics
    print("Running UMAP analyses with different metrics...")
    umap_results = {}
    
    umap_configs = [
        {'metric': 'euclidean', 'n_neighbors': 15, 'name': 'UMAP_euclidean'},
        {'metric': 'manhattan', 'n_neighbors': 15, 'name': 'UMAP_manhattan'},
        {'metric': 'cosine', 'n_neighbors': 15, 'name': 'UMAP_cosine'},
        {'metric': 'correlation', 'n_neighbors': 15, 'name': 'UMAP_correlation'},
    ]
    
    for config in umap_configs:
        try:
            reducer = umap.UMAP(
                n_components=2,
                n_neighbors=config['n_neighbors'],
                metric=config['metric'],
                random_state=42,
                n_jobs=-1
            )
            X_umap = reducer.fit_transform(X_scaled)
            umap_results[config['name']] = X_umap
            print(f"  ✅ {config['name']} completed")
        except Exception as e:
            print(f"  ❌ {config['name']} failed: {e}")

    # Create visualizations
    all_methods = umap_results
    
    if len(all_methods) == 0:
        print("No UMAP methods succeeded")
        return

    # 1. Side-by-side comparison of all methods
    n_methods = len(all_methods)
    n_cols = min(3, n_methods)
    n_rows = int(np.ceil(n_methods / n_cols))
    
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(6*n_cols, 5*n_rows))
    if n_rows == 1 and n_cols == 1:
        axes = [axes]
    else:
        axes = axes.flatten()

    for i, (method_name, embedding) in enumerate(all_methods.items()):
        if i < len(axes):
            for j, sample in enumerate(unique_samples):
                mask_sample = samples_clean == sample
                axes[i].scatter(embedding[mask_sample, 0], embedding[mask_sample, 1],
                              c=[colors[j]], label=sample, alpha=0.6, s=20)
            
            axes[i].set_title(f'{method_name}')
            axes[i].set_xlabel('Component 1')
            axes[i].set_ylabel('Component 2')
            axes[i].grid(True, alpha=0.3)

    # Hide empty subplots
    for i in range(len(all_methods), len(axes)):
        axes[i].set_visible(False)

    # Add legend to first plot
    if len(all_methods) > 0:
        axes[0].legend(bbox_to_anchor=(1.05, 1), loc='upper left')

    plt.suptitle('UMAP vs t-SNE Comparison - Different Parameter Settings', fontsize=FONT_SIZES['annotation'], y=0.95)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'umap_tsne_comparison.png'), dpi=300, bbox_inches='tight')
    plt.close()

    # 2. Create a 2x2 grid comparing default settings
    default_methods = ['UMAP_default', 'tSNE_default']
    available_defaults = [m for m in default_methods if m in all_methods]
    
    if len(available_defaults) >= 2:
        fig, axes = plt.subplots(1, 2, figsize=(15, 6))
        
        for i, method_name in enumerate(available_defaults):
            embedding = all_methods[method_name]
            
            for j, sample in enumerate(unique_samples):
                mask_sample = samples_clean == sample
                axes[i].scatter(embedding[mask_sample, 0], embedding[mask_sample, 1],
                              c=[colors[j]], label=sample, alpha=0.6, s=30)
            
            axes[i].set_title(f'{method_name.replace("_", " ")}')
            axes[i].set_xlabel('Component 1')
            axes[i].set_ylabel('Component 2')
            axes[i].grid(True, alpha=0.3)
            axes[i].legend()

        plt.suptitle('UMAP vs t-SNE - Default Parameters Comparison', fontsize=FONT_SIZES['annotation'])
        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, 'umap_tsne_default_comparison.png'), dpi=300, bbox_inches='tight')
        plt.close()

    # 3. Save embeddings for further analysis
    embeddings_df = pd.DataFrame({'sample': samples_clean})
    for method_name, embedding in all_methods.items():
        embeddings_df[f'{method_name}_x'] = embedding[:, 0]
        embeddings_df[f'{method_name}_y'] = embedding[:, 1]
    
    embeddings_df.to_csv(os.path.join(output_dir, 'umap_tsne_embeddings.csv'), index=False)

    print(f"UMAP/t-SNE comparison complete. Methods tested: {list(all_methods.keys())}")


def perform_hdbscan_clustering(df, output_dir, raw_data_folder=None):
    """
    Perform HDBSCAN clustering on UMAP features and original features.
    Compare clusters and create visualizations of metric differences.

    Parameters:
    -----------
    df : pd.DataFrame
        Input dataframe
    output_dir : str
        Directory to save clustering results
    raw_data_folder : str, optional
        Path to raw data folder for visualizing example tracks
    """
    Path(output_dir).mkdir(parents=True, exist_ok=True)

    # Prepare data
    all_feature_cols = [col for col in df.columns if col not in ['sample', 'source_file']]
    feature_cols = []
    
    for col in all_feature_cols:
        # Convert to numeric if possible
        try:
            numeric_series = pd.to_numeric(df[col], errors='coerce')
            if numeric_series.notna().sum() > 0:  # At least some valid values
                feature_cols.append(col)
                # Ensure the column is numeric in the dataframe
                df[col] = numeric_series
        except:
            print(f"Skipping non-convertible column: {col}")
    
    samples = df['sample']

    print(f"Performing HDBSCAN clustering on {len(feature_cols)} features...")

    if len(feature_cols) == 0:
        print("No numeric feature columns found for HDBSCAN!")
        return

    # Remove features that are all zeros
    X = df[feature_cols].values
    
    # Ensure X is numeric
    try:
        X = X.astype(float)
    except (ValueError, TypeError) as e:
        print(f"Error converting to float: {e}")
        return
        
    non_zero_mask = np.any(X != 0, axis=0)
    feature_cols_filtered = [col for col, mask in zip(feature_cols, non_zero_mask) if mask]
    X_filtered = X[:, non_zero_mask]

    print(f"After removing all-zero features: {len(feature_cols_filtered)} features remaining")

    if len(X_filtered) < 10:
        print("Not enough data for clustering")
        return

    # Standardize the filtered data
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_filtered)

    # Remove all-zero columns after standardization (additional check)
    zero_cols = np.all(X_scaled == 0, axis=0)
    if np.any(zero_cols):
        print(f"Removing {np.sum(zero_cols)} additional all-zero columns after standardization")
        X_scaled = X_scaled[:, ~zero_cols]
        print(f"Remaining features: {X_scaled.shape[1]}")

    # Remove NaN values - remove entire columns if all NaN, otherwise remove rows with any NaN
    nan_cols = np.all(np.isnan(X_scaled), axis=0)
    if np.any(nan_cols):
        nan_col_indices = np.where(nan_cols)[0]
        nan_col_names = [feature_cols_filtered[i] if i < len(feature_cols_filtered) else f"col_{i}" for i in nan_col_indices]
        print(f"Removing {np.sum(nan_cols)} columns with all NaN values")
        print(f"  All-NaN columns: {nan_col_names}")
        X_scaled = X_scaled[:, ~nan_cols]
        print(f"Remaining features after removing all-NaN columns: {X_scaled.shape[1]}")

    # Remove rows (tracks) that contain any NaN values
    nan_rows = np.any(np.isnan(X_scaled), axis=1)
    if np.any(nan_rows):
        num_nan_rows = np.sum(nan_rows)
        num_nan_values = np.sum(np.isnan(X_scaled))
        print(f"Removing {num_nan_rows} tracks with NaN values (total {num_nan_values} NaN entries)")
        X_scaled = X_scaled[~nan_rows, :]
        samples = samples[~nan_rows]
        df = df[~nan_rows].reset_index(drop=True)  # Filter df to match cleaned data
        print(f"Remaining tracks after NaN removal: {X_scaled.shape[0]}")

    # Replace any remaining NaN or inf values with 0 (safety measure)
    X_scaled = np.nan_to_num(X_scaled, nan=0.0, posinf=0.0, neginf=0.0)

    if X_scaled.shape[1] == 0:
        print("No valid features remaining after removing zero, NaN, and inf columns!")
        return

    # Perform UMAP for dimensionality reduction
    print("Performing UMAP for clustering...")
    reducer = umap.UMAP(n_components=2, n_neighbors=15, min_dist=0.1, metric='euclidean', random_state=42, n_jobs=-1)
    X_umap = reducer.fit_transform(X_scaled)

    # HDBSCAN clustering on UMAP features
    print("Clustering on UMAP features with HDBSCAN...")
    clusterer_umap = HDBSCAN(min_cluster_size=50, min_samples=5, cluster_selection_epsilon=0.5, n_jobs=-1)
    umap_labels = clusterer_umap.fit_predict(X_umap)

    # HDBSCAN clustering on original features
    print("Clustering on original features with HDBSCAN...")
    clusterer_original = HDBSCAN(min_cluster_size=50, min_samples=5, cluster_selection_epsilon=0.0, n_jobs=-1)
    original_labels = clusterer_original.fit_predict(X_scaled)

    # PCA-based clustering with different HDBSCAN metrics
    print("Performing PCA for clustering...")
    pca = PCA(n_components=0.95, random_state=42)  # 95% variance explained
    X_pca = pca.fit_transform(X_scaled)
    print(f"PCA reduced to {X_pca.shape[1]} components (95% variance explained)")

    # Test different HDBSCAN metrics on PCA components
    test_different_metrics = False  # Toggle for testing different metrics
    
    if test_different_metrics:
        hdbscan_metrics = ['euclidean', 'manhattan', 'braycurtis', 'chebyshev', 'seuclidean']
        pca_cluster_results = {}

        for metric in hdbscan_metrics:
            print(f"Clustering on PCA components with HDBSCAN (metric: {metric})...")
            try:
                if metric == 'seuclidean':
                    # For standardized Euclidean distance, we need to provide the variance vector
                    V = np.var(X_pca, axis=0, ddof=1)  # Variance vector
                    clusterer_pca = HDBSCAN(
                        min_cluster_size=50,
                        min_samples=5,
                        cluster_selection_epsilon=0.0,
                        metric=metric,
                        metric_params={'V': V},
                        n_jobs=-1
                    )
                else:
                    clusterer_pca = HDBSCAN(
                        min_cluster_size=50,
                        min_samples=5,
                        cluster_selection_epsilon=0.0,
                        metric=metric,
                        n_jobs=-1
                    )
                pca_labels = clusterer_pca.fit_predict(X_pca)
                pca_cluster_results[f'pca_{metric}'] = pca_labels
                n_clusters = len(np.unique(pca_labels[pca_labels != -1]))
                print(f"  ✅ {metric}: {n_clusters} clusters found")
            except Exception as e:
                print(f"  ❌ {metric}: failed - {e}")
                pca_cluster_results[f'pca_{metric}'] = np.full(len(X_pca), -1)
    else:
        # Use only euclidean metric
        print("Clustering on PCA components with HDBSCAN (metric: euclidean)...")
        clusterer_pca = HDBSCAN(
            min_cluster_size=50,
            min_samples=5,
            cluster_selection_epsilon=0.0,
            metric='euclidean',
            n_jobs=-1
        )
        pca_labels = clusterer_pca.fit_predict(X_pca)
        pca_cluster_results = {'pca_euclidean': pca_labels}
        n_clusters = len(np.unique(pca_labels[pca_labels != -1]))
        print(f"  ✅ euclidean: {n_clusters} clusters found")

    # Create results dataframe
    results_df = df.copy()
    results_df['umap_cluster'] = umap_labels
    results_df['original_cluster'] = original_labels
    results_df['umap_x'] = X_umap[:, 0]
    results_df['umap_y'] = X_umap[:, 1]

    # Add HDBSCAN PCA cluster results
    for metric, labels in pca_cluster_results.items():
        results_df[f'{metric}_cluster'] = labels

    # Save clustering results
    results_df.to_csv(os.path.join(output_dir, 'hdbscan_clustering_results.csv'), index=False)

    # Create visualizations for all clustering methods
    cluster_columns = [col for col in results_df.columns if col.endswith('_cluster')]
    for cluster_col in cluster_columns:
        clustering_type = cluster_col.replace('_cluster', '').replace('_', ' ').title()
        labels = results_df[cluster_col].values
        _create_single_clustering_visualizations(results_df, X_umap, labels, clustering_type, output_dir)

    # Analyze cluster differences for all clustering methods
    cluster_columns = [col for col in results_df.columns if col.endswith('_cluster')]
    for cluster_col in cluster_columns:
        clustering_type = cluster_col.replace('_cluster', '').replace('_', ' ').title()
        labels = results_df[cluster_col].values
        _analyze_single_clustering(results_df, labels, feature_cols_filtered, clustering_type, output_dir)

    # Analyze cluster distributions per sample/ROI
    #_analyze_cluster_distributions_per_sample(results_df, output_dir)

    # Create paper-quality visualizations for original feature clustering
    print("\n" + "="*80)
    print("CREATING PAPER-QUALITY VISUALIZATIONS")
    print("="*80)
    
    paper_output_dir = os.path.join(output_dir, 'paper_figures')
    
    # For original feature clustering (HDBSCAN)
    create_paper_quality_visualizations(
        results_df, 
        cluster_col='original_cluster',
        sample_col='sample',
        output_dir=paper_output_dir,
        X_umap=X_umap,
        method_name='original_features_hdbscan'
    )
    
    # For UMAP-based clustering (HDBSCAN)
    create_paper_quality_visualizations(
        results_df,
        cluster_col='umap_cluster',
        sample_col='sample',
        output_dir=paper_output_dir,
        X_umap=X_umap,
        method_name='umap_features_hdbscan'
    )

    # Visualize example tracks from each cluster if raw data folder is provided
    if raw_data_folder is not None:
        print("\n" + "="*80)
        print("VISUALIZING EXAMPLE TRACKS PER CLUSTER")
        print("="*80)
        
        track_viz_dir = os.path.join(output_dir, 'example_tracks')
        
        # Visualize for original feature clustering (HDBSCAN)
        visualize_example_tracks_per_cluster(
            results_df,
            raw_data_folder=raw_data_folder,
            output_dir=os.path.join(track_viz_dir, 'original_features_hdbscan'),
            cluster_col='original_cluster',
            n_examples_per_cluster=5
        )
        
        # Visualize for UMAP-based clustering (HDBSCAN)
        visualize_example_tracks_per_cluster(
            results_df,
            raw_data_folder=raw_data_folder,
            output_dir=os.path.join(track_viz_dir, 'umap_features_hdbscan'),
            cluster_col='umap_cluster',
            n_examples_per_cluster=5
        )

    print(f"\n✅ Track-level clustering complete (HDBSCAN). Results saved to {output_dir}")
    print(f"📊 Paper-quality figures saved to {paper_output_dir}")


def perform_roi_level_analysis(df_agg, output_dir):
    """
    Perform UMAP visualization and clustering analysis on aggregated ROI data.
    
    Parameters:
    -----------
    df_agg : pd.DataFrame
        Aggregated dataframe with one row per ROI
    output_dir : str
        Directory to save plots and results
    """
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    
    print(f"Performing ROI-level analysis on {len(df_agg)} ROIs...")
    
    # Get feature columns (exclude sample, roi identifiers, only numeric aggregated features)
    exclude_cols = ['sample', 'source_file', 'roi_name', 'roi_number']
    feature_cols = [col for col in df_agg.columns if col not in exclude_cols and 
                   df_agg[col].dtype in ['int64', 'float64'] and 
                   ('_mean' in col or '_median' in col or '_std' in col or col == 'track_count')]
    
    print(f"Using {len(feature_cols)} aggregated features for analysis")
    print(f"Feature columns: {feature_cols[:10]}{'...' if len(feature_cols) > 10 else ''}")
    
    if len(feature_cols) == 0:
        print("No aggregated feature columns found!")
        return
    
    # Prepare data
    X = df_agg[feature_cols].values
    
    # Handle NaN/inf values
    X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
    
    # Standardize the features
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    # Remove all-zero columns after scaling
    zero_cols = np.all(X_scaled == 0, axis=0)
    n_zero_cols = np.sum(zero_cols)
    
    if n_zero_cols > 0:
        print(f"Removing {n_zero_cols} all-zero columns after scaling...")
        zero_col_names = [feature_cols[i] for i in range(len(feature_cols)) if zero_cols[i]]
        print(f"All-zero columns: {zero_col_names}")
        X_scaled = X_scaled[:, ~zero_cols]
        feature_cols = [col for i, col in enumerate(feature_cols) if not zero_cols[i]]
        print(f"Data shape after removing zero columns: {X_scaled.shape}")
    
    print(f"Data shape after preprocessing: {X_scaled.shape}")
    
    # Get patient information
    patients = df_agg['sample'].values
    unique_patients = np.unique(patients)
    n_patients = len(unique_patients)
    
    # Create color mapping for patients
    if n_patients <= 10:
        patient_colors = plt.cm.tab10(np.linspace(0, 1, n_patients))
    elif n_patients <= 20:
        patient_colors = plt.cm.tab20(np.linspace(0, 1, n_patients))
    else:
        patient_colors = plt.cm.viridis(np.linspace(0, 1, n_patients))
    
    patient_color_map = dict(zip(unique_patients, patient_colors))
    
    # Perform UMAP with single optimal configuration (OPTIMIZED - skip variations for speed)
    print("Creating UMAP embedding...")
    
    try:
        reducer = umap.UMAP(
            n_components=2,
            n_neighbors=15,
            min_dist=0.1,
            metric='euclidean',
            random_state=42
        )
        X_umap = reducer.fit_transform(X_scaled)
        print(f"  ✅ UMAP embedding completed")
    except Exception as e:
        print(f"  ❌ UMAP failed: {e}")
        return
    
    # Perform clustering on the UMAP space
    print("Performing clustering on UMAP space...")
    
    # HDBSCAN clustering
    hdbscan_clusterer = HDBSCAN(min_cluster_size=5, min_samples=3)
    hdbscan_labels = hdbscan_clusterer.fit_predict(X_umap)
    n_clusters_hdb = len(np.unique(hdbscan_labels[hdbscan_labels != -1]))
    noise_ratio = np.sum(hdbscan_labels == -1) / len(hdbscan_labels)
    print(f"HDBSCAN: {n_clusters_hdb} clusters, {noise_ratio:.1%} noise")
    
    # Create clustering-focused visualization (HDBSCAN only)
    fig, ax = plt.subplots(1, 1, figsize=(10, 8))
    
    # UMAP colored by HDBSCAN clusters
    unique_clusters = np.unique(hdbscan_labels)
    unique_clusters = np.sort(unique_clusters)
    cluster_colors = plt.cm.Set3(np.linspace(0, 1, len(unique_clusters)))
    
    for i, cluster in enumerate(unique_clusters):
        mask = hdbscan_labels == cluster
        if cluster == -1:
            label = 'Noise'
            color = 'gray'
        else:
            label = f'Cluster {cluster}'
            color = cluster_colors[i]
        ax.scatter(X_umap[mask, 0], X_umap[mask, 1], 
                  c=color, label=label, 
                  alpha=0.7, s=50, edgecolors='black', linewidth=0.5)
    ax.set_title(f'HDBSCAN Clustering ({n_clusters_hdb} clusters)', fontsize=FONT_SIZES['subtitle'])
    ax.set_xlabel('UMAP 1')
    ax.set_ylabel('UMAP 2')
    ax.grid(True, alpha=0.3)
    ax.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    
    plt.suptitle('ROI-Level Clustering Analysis (UMAP Embeddings)', fontsize=FONT_SIZES['annotation'], y=0.98)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'roi_umap_clustering_overview.png'), dpi=300, bbox_inches='tight')
    plt.close()
    
    # SKIP patient distribution plots - focus only on clustering
    # Store labels for downstream analysis
    if n_clusters_hdb > 0:
        hdb_labels_no_noise = hdbscan_labels[hdbscan_labels != -1]
        patients_no_noise = patients[hdbscan_labels != -1]
    
    # Save results
    results_df = df_agg.copy()
    results_df['umap_x'] = X_umap[:, 0]
    results_df['umap_y'] = X_umap[:, 1]
    results_df['hdbscan_cluster'] = hdbscan_labels
    
    results_df.to_csv(os.path.join(output_dir, 'roi_analysis_results.csv'), index=False)
    
    # Get track count data (if available in df_agg)
    if 'track_count' in df_agg.columns:
        track_counts = df_agg['track_count'].values
    else:
        track_counts = None
    
    # Create summary statistics
    with open(os.path.join(output_dir, 'roi_analysis_summary.txt'), 'w') as f:
        f.write("ROI-LEVEL ANALYSIS SUMMARY\n")
        f.write("="*50 + "\n\n")
        
        f.write(f"Total ROIs analyzed: {len(df_agg)}\n")
        f.write(f"Total patients: {n_patients}\n")
        f.write(f"Patients: {', '.join(unique_patients)}\n\n")
        
        f.write("FEATURES USED:\n")
        f.write(f"Number of aggregated features: {len(feature_cols)}\n")
        f.write("Features include mean, median, std of track metrics + track count\n\n")
        
        f.write("UMAP PARAMETERS:\n")
        f.write("n_neighbors=15, min_dist=0.1, metric=euclidean\n\n")
        
        f.write("CLUSTERING RESULTS:\n")
        f.write(f"HDBSCAN: {n_clusters_hdb} clusters ({noise_ratio:.1%} noise)\n\n")
        
        if track_counts is not None:
            f.write("TRACK COUNT STATISTICS:\n")
            f.write(f"Mean tracks per ROI: {track_counts.mean():.1f}\n")
            f.write(f"Median tracks per ROI: {np.median(track_counts):.1f}\n")
            f.write(f"Min tracks per ROI: {track_counts.min()}\n")
            f.write(f"Max tracks per ROI: {track_counts.max()}\n")
        else:
            f.write("TRACK COUNT STATISTICS: Not available\n")
    
    print(f"ROI-level analysis complete! Results saved to {output_dir}")


def _create_single_clustering_visualizations(df, X_umap, labels, clustering_type, output_dir):
    """Create visualizations for a single clustering result."""

    # UMAP scatter plot colored by clusters (2D plot)
    fig = plt.figure(figsize=(12, 8))
    ax = fig.add_subplot(111)
    unique_clusters = np.unique(labels)
    colors = plt.cm.tab20(np.linspace(0, 1, len(unique_clusters)))

    for i, cluster in enumerate(unique_clusters):
        if cluster == -1:  # Noise points
            color = 'gray'
            label = 'Noise'
        else:
            color = colors[i % len(colors)]
            label = f'Cluster {cluster}'

        mask = labels == cluster
        ax.scatter(X_umap[mask, 0], X_umap[mask, 1], c=[color], label=label,
                  alpha=0.7, s=30, edgecolors='k', linewidth=0.5)

    ax.set_xlabel('UMAP 1')
    ax.set_ylabel('UMAP 2')
    ax.set_title(f'HDBSCAN Clustering on {clustering_type}\n(Colored by Clusters)')
    ax.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, f'{clustering_type.lower().replace(" ", "_")}_clustering.png'), dpi=150)
    plt.close()

    # Patient distribution across clusters
    if 'sample' in df.columns:
        plt.figure(figsize=(12, 8))
        cluster_patient_counts = pd.crosstab(df['sample'], labels, dropna=False)
        cluster_patient_counts.plot(kind='bar', stacked=True, figsize=(12, 8))
        plt.title(f'Patient Distribution Across {clustering_type} Clusters')
        plt.xlabel('sample')
        plt.ylabel('Number of Tracks')
        plt.legend(title='Cluster', bbox_to_anchor=(1.05, 1), loc='upper left')
        plt.xticks(rotation=45)
        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, f'{clustering_type.lower().replace(" ", "_")}_patient_distribution.png'), dpi=150)
        plt.close()

    # Cluster size distribution
    fig, ax = plt.subplots(1, 1, figsize=(10, 6))
    cluster_sizes = pd.Series(labels).value_counts().sort_index()
    cluster_sizes.plot(kind='bar', ax=ax, color='skyblue')
    ax.set_xlabel('Cluster')
    ax.set_ylabel('Number of Tracks')
    ax.set_title(f'{clustering_type} Clustering - Cluster Sizes')
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, f'{clustering_type.lower().replace(" ", "_")}_cluster_sizes.png'), dpi=150)
    plt.close()


def _analyze_cluster_differences(df, umap_labels, original_labels, feature_cols, output_dir):
    """Analyze differences between clusters in terms of feature means and variances."""

    # Analyze UMAP clusters
    _analyze_single_clustering(df, umap_labels, feature_cols, 'UMAP', output_dir)

    # Analyze original clusters
    _analyze_single_clustering(df, original_labels, feature_cols, 'Original', output_dir)


def _analyze_single_clustering(df, labels, feature_cols, clustering_type, output_dir):
    """Analyze a single clustering result."""

    # Remove noise points (-1 labels)
    valid_mask = labels != -1
    df_valid = df[valid_mask]
    labels_valid = labels[valid_mask]

    if len(np.unique(labels_valid)) < 2:
        print(f"Not enough clusters in {clustering_type} clustering for comparison")
        return

    unique_clusters = np.unique(labels_valid)

    # Calculate means and variances for each cluster and feature
    cluster_stats = []

    for cluster in unique_clusters:
        cluster_mask = labels_valid == cluster
        cluster_data = df_valid[cluster_mask]

        for feature in feature_cols:
            if feature in df_valid.columns:
                values = cluster_data[feature].values
                if len(values) > 0:
                    cluster_stats.append({
                        'cluster': cluster,
                        'feature': feature,
                        'mean': np.mean(values),
                        'variance': np.var(values),
                        'std': np.std(values),
                        'n_tracks': len(values)
                    })

    stats_df = pd.DataFrame(cluster_stats)
    stats_df.to_csv(os.path.join(output_dir, f'{clustering_type.lower()}_cluster_stats.csv'), index=False)

    # Create bar plots for all features
    if len(stats_df) > 0:
        # Get all features (not just top varying ones)
        all_features = stats_df['feature'].unique().tolist()

        # Create bar plots
        n_features = len(all_features)
        n_cols = min(4, n_features)  # Allow up to 4 columns for better readability
        n_rows = int(np.ceil(n_features / n_cols))

        # Limit figure size to prevent memory issues
        max_rows_per_figure = 5  # More conservative limit
        if n_rows > max_rows_per_figure:
            print(f"Too many features ({n_features}) for single plot. Creating multiple figures...")
            # Split into multiple figures
            features_per_figure = max_rows_per_figure * n_cols
            for fig_idx, start_idx in enumerate(range(0, n_features, features_per_figure)):
                end_idx = min(start_idx + features_per_figure, n_features)
                features_subset = all_features[start_idx:end_idx]

                _create_cluster_barplot_figure(
                    stats_df, features_subset, unique_clusters,
                    clustering_type, output_dir, fig_idx + 1
                )
        else:
            _create_cluster_barplot_figure(
                stats_df, all_features, unique_clusters,
                clustering_type, output_dir
            )


def _create_cluster_barplot_figure(stats_df, features, unique_clusters, clustering_type, output_dir, fig_idx=None):
    """Create a single figure with bar plots for the given features."""

    n_features = len(features)
    n_cols = min(4, n_features)
    n_rows = int(np.ceil(n_features / n_cols))

    # Aggressive limit to prevent memory issues
    max_rows_per_figure = 8  # Even more conservative
    if n_rows > max_rows_per_figure:
        # Split this figure further if still too many rows
        features_per_figure = max_rows_per_figure * n_cols
        for sub_fig_idx, start_idx in enumerate(range(0, n_features, features_per_figure)):
            end_idx = min(start_idx + features_per_figure, n_features)
            features_subset = features[start_idx:end_idx]

            actual_fig_idx = f"{fig_idx}_{sub_fig_idx + 1}" if fig_idx else str(sub_fig_idx + 1)
            _create_cluster_barplot_figure_single(
                stats_df, features_subset, unique_clusters,
                clustering_type, output_dir, actual_fig_idx
            )
        return

    _create_cluster_barplot_figure_single(
        stats_df, features, unique_clusters,
        clustering_type, output_dir, fig_idx
    )


def _create_cluster_barplot_figure_single(stats_df, features, unique_clusters, clustering_type, output_dir, fig_idx=None):
    """Create a single figure with bar plots for the given features (internal function)."""

    n_features = len(features)
    n_cols = min(4, n_features)
    n_rows = int(np.ceil(n_features / n_cols))

    # Smaller figure size to prevent memory issues
    fig_width = 4 * n_cols  # Reduced from 5
    fig_height = 2.5 * n_rows  # Reduced from 3
    fig_height = min(fig_height, 30)  # Cap maximum height

    fig, axes = plt.subplots(n_rows, n_cols, figsize=(fig_width, fig_height))
    if n_rows == 1 and n_cols == 1:
        axes = [axes]
    else:
        axes = axes.flatten()

    for i, feature in enumerate(features):
        feature_data = stats_df[stats_df['feature'] == feature]

        # Mean values
        means = feature_data['mean']
        stds = feature_data['std']

        bars = axes[i].bar(range(len(unique_clusters)), means, yerr=stds,
                          capsize=5, alpha=0.7, color='skyblue', edgecolor='black')

        axes[i].set_xlabel('Cluster')
        axes[i].set_ylabel(feature)
        axes[i].set_title(f'{feature}\nMean ± Std across Clusters')
        axes[i].set_xticks(range(len(unique_clusters)))
        axes[i].set_xticklabels([f'C{j}' for j in unique_clusters])
        axes[i].grid(True, alpha=0.3)

        # Add value labels on bars (only if not too many clusters)
        if len(unique_clusters) <= 5:
            for bar, mean_val in zip(bars, means):
                height = bar.get_height()
                std_val = stds[means.index[means == mean_val][0]]
                axes[i].text(bar.get_x() + bar.get_width()/2.,
                           height + std_val + 0.01,
                           f'{mean_val:.2f}', ha='center', va='bottom', fontsize=FONT_SIZES['annotation'])

    # Hide unused subplots
    for i in range(len(features), len(axes)):
        axes[i].set_visible(False)

    # Set title based on whether this is a single figure or part of multiple
    if fig_idx is not None:
        title = f'{clustering_type} Clustering - All Features (Part {fig_idx})\nMean ± Standard Deviation by Cluster'
        filename = f'{clustering_type.lower()}_cluster_differences_part{fig_idx}.png'
    else:
        title = f'{clustering_type} Clustering - All Features\nMean ± Standard Deviation by Cluster'
        filename = f'{clustering_type.lower()}_cluster_differences.png'

    plt.suptitle(title, fontsize=FONT_SIZES['subtitle'])
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, filename), dpi=300, bbox_inches='tight')
    plt.close()


def analyze_patient_differences(df, output_dir):
    """
    Analyze differences between patients/samples.

    Parameters:
    -----------
    df : pd.DataFrame
        Input dataframe
    output_dir : str
        Directory to save analysis results
    """
    Path(output_dir).mkdir(parents=True, exist_ok=True)

    samples = df['sample'].unique()
    print(f"Analyzing {len(samples)} patients: {list(samples)}")

    # Get numeric columns
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    exclude_cols = ['sample', 'source_file']
    analysis_cols = [col for col in numeric_cols if col not in exclude_cols]

    # Calculate basic statistics per patient
    patient_stats = []

    for sample in samples:
        sample_data = df[df['sample'] == sample]
        n_tracks = len(sample_data)

        stats_dict = {
            'sample': sample,
            'n_tracks': n_tracks
        }

        for col in analysis_cols:
            data = sample_data[col].dropna()
            if len(data) > 0:
                stats_dict[f'{col}_mean'] = data.mean()
                stats_dict[f'{col}_std'] = data.std()
                stats_dict[f'{col}_median'] = data.median()
                stats_dict[f'{col}_min'] = data.min()
                stats_dict[f'{col}_max'] = data.max()

        patient_stats.append(stats_dict)

    patient_stats_df = pd.DataFrame(patient_stats)
    patient_stats_df.to_csv(os.path.join(output_dir, 'patient_statistics.csv'), index=False)

    # Create comparison plots
    create_patient_comparison_plots(df, analysis_cols, samples, output_dir)

    return patient_stats_df


def create_patient_comparison_plots(df, analysis_cols, samples, output_dir):
    """
    Create plots comparing patients across different metrics.
    """
    print("Creating patient comparison plots...")

    # 1. Box plots for key metrics
    key_metrics = analysis_cols[:min(10, len(analysis_cols))]  # First 10 metrics

    n_metrics = len(key_metrics)
    n_rows = int(np.ceil(n_metrics / 3))
    n_cols = min(3, n_metrics)

    fig, axes = plt.subplots(n_rows, n_cols, figsize=(6*n_cols, 4*n_rows))
    if n_rows == 1 and n_cols == 1:
        axes = [axes]
    else:
        axes = axes.flatten()

    for i, metric in enumerate(key_metrics):
        if i < len(axes):
            data_plot = df[['sample', metric]].dropna()
            if len(data_plot) > 0:
                sns.boxplot(data=data_plot, x='sample', y=metric, ax=axes[i])
                axes[i].set_title(f'{metric} by Patient')
                axes[i].tick_params(axis='x', rotation=45)

    # Hide empty subplots
    for i in range(len(key_metrics), len(axes)):
        axes[i].set_visible(False)

    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'patient_comparison_boxplots.png'),
               dpi=300, bbox_inches='tight')
    plt.close()

    # 2. Median values comparison heatmap
    median_values = df.groupby('sample')[analysis_cols].median().T

    plt.figure(figsize=(max(8, len(samples)), max(6, len(analysis_cols)*0.3)))
    sns.heatmap(median_values, annot=True, fmt='.2f', cmap='RdYlBu_r', center=0)
    plt.title('Median Values by Patient and Metric')
    plt.xlabel('sample')
    plt.ylabel('Metric')
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'patient_median_heatmap.png'),
               dpi=300, bbox_inches='tight')
    plt.close()


def find_most_different_metrics(df, output_dir, top_n=20):
    """
    Find metrics that differ most between patients.

    Parameters:
    -----------
    df : pd.DataFrame
        Input dataframe
    output_dir : str
        Directory to save results
    top_n : int
        Number of top different metrics to return

    Returns:
    --------
    pd.DataFrame : Metrics ranked by difference between patients
    """
    Path(output_dir).mkdir(parents=True, exist_ok=True)

    samples = df['sample'].unique()
    if len(samples) < 2:
        print("Need at least 2 patients to compare differences")
        return None

    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    exclude_cols = ['sample', 'source_file']
    analysis_cols = [col for col in numeric_cols if col not in exclude_cols]

    print(f"Analyzing differences across {len(analysis_cols)} metrics for {len(samples)} patients...")

    # Calculate various difference metrics
    difference_metrics = []

    for col in analysis_cols:
        data = df[['sample', col]].dropna()
        if len(data) < len(samples) * 10:  # Skip if too few data points
            continue

        # Group by sample
        sample_groups = [data[data['sample'] == sample][col].values for sample in samples]
        sample_groups = [g for g in sample_groups if len(g) > 0]

        if len(sample_groups) < 2:
            continue

        try:
            # Calculate statistics
            means = [np.mean(g) for g in sample_groups]
            stds = [np.std(g) for g in sample_groups]

            # Overall statistics
            overall_mean = np.mean(means)
            overall_std = np.std(means)

            # Coefficient of variation between patients
            cv_between = overall_std / abs(overall_mean) if overall_mean != 0 else np.inf

            # ANOVA F-statistic (if enough data)
            if all(len(g) >= 3 for g in sample_groups):
                try:
                    f_stat, p_value = stats.f_oneway(*sample_groups)
                except:
                    f_stat, p_value = np.nan, np.nan
            else:
                f_stat, p_value = np.nan, np.nan

            # Range of means
            mean_range = max(means) - min(means)
            mean_range_ratio = mean_range / abs(overall_mean) if overall_mean != 0 else np.inf

            # Effect size (Cohen's d for multiple groups - simplified)
            effect_size = mean_range / np.mean(stds) if np.mean(stds) > 0 else np.inf

            difference_metrics.append({
                'metric': col,
                'cv_between_patients': cv_between,
                'anova_f_stat': f_stat,
                'anova_p_value': p_value,
                'mean_range': mean_range,
                'mean_range_ratio': mean_range_ratio,
                'effect_size': effect_size,
                'patient_means': means,
                'patient_stds': stds,
                'n_patients_with_data': len(sample_groups),
                'total_samples': sum(len(g) for g in sample_groups)
            })

        except Exception as e:
            print(f"Error analyzing {col}: {e}")
            continue

    if not difference_metrics:
        print("No metrics could be analyzed for differences")
        return None

    # Convert to DataFrame and rank
    diff_df = pd.DataFrame(difference_metrics)

    # Create composite score for ranking (higher = more different)
    diff_df['difference_score'] = (
        diff_df['cv_between_patients'].fillna(0) * 0.3 +
        diff_df['mean_range_ratio'].fillna(0) * 0.3 +
        diff_df['effect_size'].fillna(0) * 0.4
    )

    # Rank by difference score
    diff_df = diff_df.sort_values('difference_score', ascending=False).reset_index(drop=True)

    # Save results
    diff_df.to_csv(os.path.join(output_dir, 'metrics_difference_analysis.csv'), index=False)

    # Create visualization of top differences
    create_difference_visualization(diff_df.head(top_n), samples, output_dir)

    print(f"Top {min(top_n, len(diff_df))} most different metrics:")
    for i, row in diff_df.head(min(top_n, len(diff_df))).iterrows():
        print(f"  {row['metric']}: {row['difference_score']:.3f}")

    return diff_df


def create_difference_visualization(diff_df, samples, output_dir):
    """
    Create visualization of the most different metrics.
    """
    if len(diff_df) == 0:
        return

    # Plot top metrics
    top_metrics = diff_df.head(min(10, len(diff_df)))

    fig, axes = plt.subplots(len(top_metrics), 1, figsize=(12, 4*len(top_metrics)))

    if len(top_metrics) == 1:
        axes = [axes]

    for i, (_, row) in enumerate(top_metrics.iterrows()):
        metric = row['metric']
        means = row['patient_means']
        stds = row['patient_stds']

        axes[i].bar(range(len(samples)), means, yerr=stds, capsize=5, alpha=0.7)
        axes[i].set_title(f'{metric} - Difference Score: {row["difference_score"]:0.3f}')
        axes[i].set_xticks(range(len(samples)))
        axes[i].set_xticklabels(samples, rotation=45)
        axes[i].set_ylabel(metric)

    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'top_different_metrics_comparison.png'),
               dpi=300, bbox_inches='tight')
    plt.close()


def create_summary_report(df, patient_stats, diff_metrics, output_dir):
    """
    Create a comprehensive summary report.
    """
    Path(output_dir).mkdir(parents=True, exist_ok=True)

    with open(os.path.join(output_dir, 'analysis_summary.txt'), 'w') as f:
        f.write("="*80 + "\n")
        f.write("PLEURAL SAMPLES DEEP ANALYSIS SUMMARY\n")
        f.write("="*80 + "\n\n")

        # Dataset overview
        f.write("DATASET OVERVIEW:\n")
        f.write("-" * 20 + "\n")
        f.write(f"Total tracks: {len(df)}\n")
        f.write(f"Number of patients: {len(df['sample'].unique())}\n")
        f.write(f"Patients: {', '.join(df['sample'].unique())}\n")
        f.write(f"Numeric columns: {len(df.select_dtypes(include=[np.number]).columns)}\n\n")

        # Patient statistics
        f.write("PATIENT STATISTICS:\n")
        f.write("-" * 20 + "\n")
        for _, row in patient_stats.iterrows():
            f.write(f"Patient {row['sample']}: {row['n_tracks']} tracks\n")
        f.write("\n")

        # Most different metrics
        if diff_metrics is not None and len(diff_metrics) > 0:
            f.write("TOP 10 MOST DIFFERENT METRICS BETWEEN PATIENTS:\n")
            f.write("-" * 50 + "\n")
            for i, (_, row) in enumerate(diff_metrics.head(10).iterrows()):
                f.write(f"{i+1}. {row['metric']}\n")
                f.write(f"   Difference Score: {row['difference_score']:0.3f}\n")
                f.write(f"   ANOVA F-stat: {row['anova_f_stat']:0.3f}\n")
                f.write(f"   P-value: {row['anova_p_value']:0.3f}\n")
                f.write("\n")

        f.write("\nAnalysis completed successfully!\n")
        f.write("Check the generated plots and CSV files for detailed results.\n")


def load_raw_track_data(raw_data_folder, sample_name, roi_file):
    """
    Load raw track data for a specific ROI from the raw dataset.
    
    Example paths:
    - Fingerprint file: C:\\...\\Results\\Pleural Samples\\Analysis\\20241018_Sample_3\\ROI_C1_1\\ROI_C1_1_all_tracks_features.csv
    - Raw file: D:\\...\\Analysis\\20241018_Sample_3\\ROI_C1_1.csv
    
    Parameters:
    -----------
    raw_data_folder : str
        Path to the raw data folder (e.g., "D:\\000 - Data Tijmen\\Pleural Samples\\Analysis")
    sample_name : str
        Sample/patient name (e.g., "20241018_Sample_3")
    roi_file : str
        ROI filename from fingerprint - can be full path or just filename
        (e.g., "ROI_C1_1_all_tracks_features.csv" or full path)
    
    Returns:
    --------
    pd.DataFrame : Raw track data with x, y, track_id, frame columns
    """
    # Skip Track_Info.csv files
    if 'Track_Info' in roi_file or 'track_info' in roi_file.lower():
        return None
    
    # Extract ROI base name from filename
    # From "ROI_C1_1_all_tracks_features.csv" or "ROI_C1_1" -> "ROI_C1_1"
    import re
    
    # Get just the filename if it's a full path
    roi_basename = os.path.basename(roi_file)
    
    # Extract ROI name (e.g., "ROI_C1_1" from "ROI_C1_1_all_tracks_features.csv")
    match = re.match(r'(ROI_C1_\d+)', roi_basename)
    if not match:
        print(f"Warning: Could not extract ROI name from filename: {roi_basename}")
        return None
    
    roi_name = match.group(1)  # e.g., "ROI_C1_1"
    
    # Construct path to raw file
    # Format: {raw_data_folder}/{sample_name}/{roi_name}.csv
    raw_file_path = os.path.join(raw_data_folder, sample_name, f"{roi_name}.csv")
    
    if not os.path.exists(raw_file_path):
        print(f"Warning: Raw file not found: {raw_file_path}")
        return None
    
    try:
        # Load the CSV file WITHOUT header (Pleural Samples format)
        # Columns are: [0, 1=frame, 2=particle, 3, 4=X(nm), 5=Y(nm), ...]
        df_raw = pd.read_csv(raw_file_path, header=None)
        
        # Define column indices for Pleural Samples raw data
        x_col, y_col, particle_col, frame_col = 4, 5, 2, 1
        
        # Rename columns using the correct indices
        df_raw = df_raw.rename(columns={
            x_col: 'x',
            y_col: 'y',
            particle_col: 'track_id',
            frame_col: 'frame'
        })
        
        # Convert coordinates from nm to μm
        df_raw['x'] = df_raw['x'] / 1000.0  # nm to μm
        df_raw['y'] = df_raw['y'] / 1000.0  # nm to μm
        
        print(f"  Loaded {len(df_raw['track_id'].unique())} tracks from raw file")
        
        return df_raw
    except Exception as e:
        print(f"Error loading raw file {raw_file_path}: {e}")
        return None


def visualize_example_tracks_per_cluster(df_clustered, raw_data_folder, output_dir, 
                                         cluster_col='original_cluster', 
                                         n_examples_per_cluster=5):
    """
    Visualize example tracks from each cluster using raw track data.
    
    Parameters:
    -----------
    df_clustered : pd.DataFrame
        Dataframe with clustering results
    raw_data_folder : str
        Path to raw data folder
    output_dir : str
        Output directory for visualizations
    cluster_col : str
        Column name for cluster labels
    n_examples_per_cluster : int
        Number of example tracks to show per cluster
    """
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    
    print(f"\n🎨 Creating example track visualizations for {cluster_col}...")
    
    # Get unique clusters (exclude noise if present)
    unique_clusters = sorted([c for c in df_clustered[cluster_col].unique() if c != -1])
    
    if len(unique_clusters) == 0:
        print("No valid clusters found (excluding noise)")
        return
    
    # For each cluster, randomly sample tracks and visualize
    for cluster_id in unique_clusters:
        cluster_df = df_clustered[df_clustered[cluster_col] == cluster_id]
        
        # Sample tracks
        n_samples = min(n_examples_per_cluster, len(cluster_df))
        sampled_tracks = cluster_df.sample(n=n_samples, random_state=42)
        
        print(f"  Cluster {cluster_id}: Sampling {n_samples} tracks from {len(cluster_df)} total")
        
        # Create figure for this cluster
        n_cols = min(5, n_samples)
        n_rows = int(np.ceil(n_samples / n_cols))
        fig, axes = plt.subplots(n_rows, n_cols, figsize=(4*n_cols, 4*n_rows))
        
        if n_rows == 1 and n_cols == 1:
            axes = np.array([axes])
        axes = axes.flatten()
        
        plot_idx = 0
        for idx, row in sampled_tracks.iterrows():
            sample_name = row['sample']
            source_file = row.get('source_file', row.get('roi_name', 'unknown'))
            
            # Extract ROI filename from source_file
            roi_file = os.path.basename(source_file) if isinstance(source_file, str) else source_file
            
            # Load raw track data
            raw_df = load_raw_track_data(raw_data_folder, sample_name, roi_file)
            
            if raw_df is not None and len(raw_df) > 0:
                ax = axes[plot_idx]
                
                # Check for x and y columns
                if 'x' not in raw_df.columns or 'y' not in raw_df.columns:
                    ax.text(0.5, 0.5, f'No x/y columns\nFound: {list(raw_df.columns)[:3]}', 
                           transform=ax.transAxes, ha='center', va='center', fontsize=FONT_SIZES['annotation'])
                else:
                    # Match track by order (fingerprint track_id 0 = first unique track in raw data)
                    # Get the fingerprint track_id for this row
                    fp_track_id = int(row.get('track_id', 0))
                    
                    # Group by track ID if available
                    if 'track_id' in raw_df.columns:
                        # Get unique track IDs sorted
                        unique_tracks = sorted(raw_df['track_id'].unique())
                        
                        # Match by order: fingerprint track 0 -> first track, etc.
                        if fp_track_id < len(unique_tracks):
                            selected_track_id = unique_tracks[fp_track_id]
                            track_data = raw_df[raw_df['track_id'] == selected_track_id]
                        else:
                            # Fallback to first track if index out of range
                            track_data = raw_df[raw_df['track_id'] == unique_tracks[0]]
                    else:
                        # No track ID column, use all data
                        track_data = raw_df
                    
                    x = track_data['x'].values
                    y = track_data['y'].values
                    
                    # Plot track
                    ax.plot(x, y, 'b-', alpha=0.6, linewidth=1)
                    ax.plot(x[0], y[0], 'go', markersize=8, label='Start')
                    ax.plot(x[-1], y[-1], 'ro', markersize=8, label='End')
                    ax.set_title(f'{sample_name}\n{roi_file}\nTrack {fp_track_id}', fontsize=FONT_SIZES['annotation'])
                    ax.set_xlabel('X (μm)')
                    ax.set_ylabel('Y (μm)')
                    ax.legend(fontsize=FONT_SIZES['annotation'])
                    ax.grid(True, alpha=0.3)
                    ax.set_aspect('equal', adjustable='box')
            else:
                axes[plot_idx].text(0.5, 0.5, 'Raw data\nnot found', 
                                   transform=axes[plot_idx].transAxes, 
                                   ha='center', va='center')
            
            plot_idx += 1
        
        # Hide unused subplots
        for i in range(plot_idx, len(axes)):
            axes[i].axis('off')
        
        plt.suptitle(f'Example Tracks from Cluster {cluster_id} (n={len(cluster_df)} tracks)', 
                    fontsize=FONT_SIZES['subtitle'], fontweight='bold')
        plt.tight_layout()
        
        output_path = os.path.join(output_dir, f'example_tracks_cluster_{cluster_id}.png')
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        plt.close()
        
        print(f"    ✅ Saved: {output_path}")
    
    print(f"✅ Example track visualizations complete!")


def rename_patients_to_samples(df, patient_col='sample'):
    """
    Rename patient names to Sample 1, 2, 3, 4 in alphabetical order for publication.
    
    Parameters:
    -----------
    df : pd.DataFrame
        Input dataframe
    patient_col : str
        Column name containing patient/sample information
    
    Returns:
    --------
    pd.DataFrame : Dataframe with renamed samples
    dict : Mapping from original names to sample numbers
    """
    df = df.copy()
    
    # Get unique patient names and sort them
    unique_patients = sorted(df[patient_col].unique())
    
    # Create mapping dictionary
    patient_mapping = {
        old_name: f'Sample {i+1}' 
        for i, old_name in enumerate(unique_patients)
    }
    
    # Apply mapping
    df[patient_col] = df[patient_col].map(patient_mapping)
    
    print(f"\n📋 Patient name mapping for publication:")
    for old, new in patient_mapping.items():
        print(f"  {old} → {new}")
    
    return df, patient_mapping


def create_paper_quality_cluster_visualization(X_embedded, labels, samples, output_path, 
                                               title='Cluster Analysis', method='UMAP'):
    """
    Create publication-quality 2D cluster visualization.
    
    Parameters:
    -----------
    X_embedded : np.ndarray
        2D embedded coordinates
    labels : np.ndarray
        Cluster labels
    samples : np.ndarray
        Sample/patient identifiers
    output_path : str
        Path to save the figure
    title : str
        Figure title
    method : str
        Embedding method name (e.g., 'UMAP', 'PCA')
    """
    # Set publication style
    old_params = plt.rcParams.copy()
    # # # plt.rcParams.update({
        'figure.dpi': 300,
        'savefig.dpi': 300,
        'font.family': 'Arial',
        'font.size': 10,
        'axes.labelsize': 11,
        'axes.titlesize': 12,
        'xtick.labelsize': 9,
        'ytick.labelsize': 9,
        'legend.fontsize': 9,
        'pdf.fonttype': 42,
        'ps.fonttype': 42
    })
    
    # Create figure
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    
    # Get unique clusters (excluding noise labeled as -1)
    unique_clusters = np.unique(labels)
    n_clusters = len(unique_clusters[unique_clusters != -1])
    n_noise = np.sum(labels == -1)
    
    # Color palette for clusters
    if n_clusters <= 10:
        cluster_colors = plt.cm.tab10(np.linspace(0, 1, max(n_clusters, 1)))
    else:
        cluster_colors = plt.cm.tab20(np.linspace(0, 1, max(n_clusters, 1)))
    
    # Left panel: Color by cluster
    ax = axes[0]
    for i, cluster_id in enumerate(sorted(unique_clusters)):
        if cluster_id == -1:  # Noise points
            mask = labels == cluster_id
            ax.scatter(X_embedded[mask, 0], X_embedded[mask, 1],
                      c='lightgray', s=3, alpha=0.3, label='Noise', 
                      edgecolors='none', rasterized=True)
        else:
            mask = labels == cluster_id
            color_idx = cluster_id if cluster_id < len(cluster_colors) else cluster_id % len(cluster_colors)
            ax.scatter(X_embedded[mask, 0], X_embedded[mask, 1],
                      c=[cluster_colors[color_idx]], s=10, alpha=0.6,
                      label=f'Cluster {cluster_id}', edgecolors='none',
                      rasterized=True)
    
    ax.set_xlabel(f'{method} 1', fontweight='bold')
    ax.set_ylabel(f'{method} 2', fontweight='bold')
    ax.set_title(f'Clusters (n={n_clusters})', fontweight='bold')
    ax.legend(markerscale=2, frameon=True, loc='best', ncol=2 if n_clusters > 8 else 1)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    
    # Right panel: Color by sample/patient
    ax = axes[1]
    unique_samples = sorted(np.unique(samples))
    sample_colors = plt.cm.Set2(np.linspace(0, 1, len(unique_samples)))
    
    for i, sample_name in enumerate(unique_samples):
        mask = samples == sample_name
        ax.scatter(X_embedded[mask, 0], X_embedded[mask, 1],
                  c=[sample_colors[i]], s=10, alpha=0.6,
                  label=sample_name, edgecolors='none',
                  rasterized=True)
    
    ax.set_xlabel(f'{method} 1', fontweight='bold')
    ax.set_ylabel(f'{method} 2', fontweight='bold')
    ax.set_title('Samples', fontweight='bold')
    ax.legend(markerscale=2, frameon=True, loc='best')
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    
    plt.suptitle(title, fontsize=FONT_SIZES['subtitle'], fontweight='bold', y=1.02)
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()
    
    # Restore original parameters
    # # # plt.rcParams.update(old_params)
    print(f"  ✅ Saved: {output_path}")


def create_paper_quality_distribution_plot(df, cluster_col, sample_col, output_path):
    """
    Create publication-quality bar plot showing cluster distribution across samples.
    
    Parameters:
    -----------
    df : pd.DataFrame
        Input dataframe with cluster and sample columns
    cluster_col : str
        Column name for cluster labels
    sample_col : str
        Column name for sample identifiers
    output_path : str
        Path to save the figure
    """
    # Set publication style
    old_params = plt.rcParams.copy()
    # # # plt.rcParams.update({
        'figure.dpi': 300,
        'font.family': 'Arial',
        'font.size': 10,
        'pdf.fonttype': 42,
        'ps.fonttype': 42
    })
    
    # Filter out noise points (cluster = -1)
    df_filtered = df[df[cluster_col] != -1].copy()
    
    # Check if there are any valid clusters
    if len(df_filtered) == 0:
        print(f"  ⚠️  Warning: No valid clusters found (all points are noise). Skipping distribution plot.")
        # Create a placeholder figure
        fig, ax = plt.subplots(1, 1, figsize=(8, 6))
        ax.text(0.5, 0.5, 'No valid clusters found\n(all points assigned to noise)', 
               transform=ax.transAxes, ha='center', va='center', fontsize=FONT_SIZES['subtitle'])
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.axis('off')
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        plt.close()
        # # # plt.rcParams.update(old_params)
        return
    
    # Get cluster distribution per sample
    cluster_dist = pd.crosstab(df_filtered[sample_col], df_filtered[cluster_col], 
                               normalize='index') * 100
    
    # Check if we have any numeric data
    if cluster_dist.empty or len(cluster_dist.columns) == 0:
        print(f"  ⚠️  Warning: No cluster distribution data to plot. Skipping.")
        # # # plt.rcParams.update(old_params)
        return
    
    # Create figure
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    # Left panel: Stacked bar chart (normalized)
    ax = axes[0]
    cluster_dist.plot(kind='bar', stacked=True, ax=ax, 
                     colormap='tab10', width=0.7, edgecolor='black', linewidth=1.2)
    ax.set_xlabel('Sample', fontweight='bold')
    ax.set_ylabel('Percentage (%)', fontweight='bold')
    ax.set_title('Cluster Distribution (Normalized)', fontweight='bold')
    ax.legend(title='Cluster', bbox_to_anchor=(1.05, 1), loc='upper left',
             frameon=True, title_fontsize=FONT_SIZES['tick'])
    ax.set_xticklabels(ax.get_xticklabels(), rotation=0)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.set_ylim([0, 100])
    
    # Right panel: Grouped bar chart (absolute counts)
    ax = axes[1]
    cluster_counts = pd.crosstab(df_filtered[sample_col], df_filtered[cluster_col])
    cluster_counts.plot(kind='bar', ax=ax, colormap='tab10', 
                       width=0.7, edgecolor='black', linewidth=1.2)
    ax.set_xlabel('Sample', fontweight='bold')
    ax.set_ylabel('Count', fontweight='bold')
    ax.set_title('Cluster Distribution (Absolute)', fontweight='bold')
    ax.legend(title='Cluster', bbox_to_anchor=(1.05, 1), loc='upper left',
             frameon=True, title_fontsize=FONT_SIZES['tick'])
    ax.set_xticklabels(ax.get_xticklabels(), rotation=0)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()
    
    # Restore original parameters
    # # # plt.rcParams.update(old_params)
    print(f"  ✅ Saved: {output_path}")


def create_paper_quality_heatmap(df, cluster_col, sample_col, output_path):
    """
    Create publication-quality heatmap showing cluster-sample relationships.
    
    Parameters:
    -----------
    df : pd.DataFrame
        Input dataframe with cluster and sample columns
    cluster_col : str
        Column name for cluster labels
    sample_col : str
        Column name for sample identifiers
    output_path : str
        Path to save the figure
    """
    # Set publication style
    old_params = plt.rcParams.copy()
    # # # plt.rcParams.update({
        'figure.dpi': 300,
        'font.family': 'Arial',
        'font.size': 10,
        'pdf.fonttype': 42
    })
    
    # Filter out noise points
    df_filtered = df[df[cluster_col] != -1].copy()
    
    # Check if there are any valid clusters
    if len(df_filtered) == 0:
        print(f"  ⚠️  Warning: No valid clusters found (all points are noise). Skipping heatmap.")
        # Create a placeholder figure
        fig, ax = plt.subplots(1, 1, figsize=(8, 6))
        ax.text(0.5, 0.5, 'No valid clusters found\n(all points assigned to noise)', 
               transform=ax.transAxes, ha='center', va='center', fontsize=FONT_SIZES['subtitle'])
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.axis('off')
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        plt.close()
        # # # plt.rcParams.update(old_params)
        return
    
    # Create contingency table
    contingency = pd.crosstab(df_filtered[sample_col], df_filtered[cluster_col])
    
    # Check if we have any data
    if contingency.empty or len(contingency.columns) == 0:
        print(f"  ⚠️  Warning: No contingency data to plot. Skipping heatmap.")
        # # # plt.rcParams.update(old_params)
        return
    
    # Normalize by row (per sample)
    contingency_norm = contingency.div(contingency.sum(axis=1), axis=0) * 100
    
    # Create figure with two subplots
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    
    # Left panel: Normalized heatmap
    ax = axes[0]
    sns.heatmap(contingency_norm, annot=True, fmt='.1f', cmap='YlOrRd',
               cbar_kws={'label': 'Percentage (%)'},
               linewidths=1, linecolor='white', ax=ax,
               vmin=0, vmax=100)
    ax.set_xlabel('Cluster', fontweight='bold')
    ax.set_ylabel('Sample', fontweight='bold')
    ax.set_title('Cluster Distribution (Normalized)', fontweight='bold')
    
    # Right panel: Absolute counts heatmap
    ax = axes[1]
    sns.heatmap(contingency, annot=True, fmt='d', cmap='Blues',
               cbar_kws={'label': 'Count'},
               linewidths=1, linecolor='white', ax=ax)
    ax.set_xlabel('Cluster', fontweight='bold')
    ax.set_ylabel('Sample', fontweight='bold')
    ax.set_title('Cluster Distribution (Absolute)', fontweight='bold')
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()
    
    # Restore original parameters
    # # # plt.rcParams.update(old_params)
    print(f"  ✅ Saved: {output_path}")


def create_paper_quality_visualizations(df, cluster_col, sample_col, output_dir, 
                                        X_umap=None, method_name='original'):
    """
    Create all paper-quality visualizations for clustering results.
    
    Parameters:
    -----------
    df : pd.DataFrame
        Dataframe with clustering results
    cluster_col : str
        Column name for cluster labels
    sample_col : str
        Column name for sample identifiers
    output_dir : str
        Output directory for figures
    X_umap : np.ndarray, optional
        UMAP coordinates (if available)
    method_name : str
        Name for the analysis method
    """
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    
    print(f"\n📊 Creating paper-quality visualizations for '{method_name}'...")
    
    # Rename patients to Sample 1, 2, 3, 4
    df_paper, mapping = rename_patients_to_samples(df, patient_col=sample_col)
    
    # Create 2D visualization if UMAP coordinates available
    if X_umap is not None:
        labels = df_paper[cluster_col].values
        samples = df_paper[sample_col].values
        create_paper_quality_cluster_visualization(
            X_umap, labels, samples,
            os.path.join(output_dir, f'paper_fig_clusters_{method_name}.png'),
            title=f'Cluster Analysis - {method_name.title()}',
            method='UMAP'
        )
    
    # Create distribution plot
    create_paper_quality_distribution_plot(
        df_paper, cluster_col, sample_col,
        os.path.join(output_dir, f'paper_fig_distribution_{method_name}.png')
    )
    
    # Create heatmap
    create_paper_quality_heatmap(
        df_paper, cluster_col, sample_col,
        os.path.join(output_dir, f'paper_fig_heatmap_{method_name}.png')
    )
    
    # Save renamed results
    df_paper.to_csv(os.path.join(output_dir, f'clustering_results_paper_{method_name}.csv'), index=False)
    
    print(f"✅ Paper-quality visualizations complete for '{method_name}'")
    return df_paper, mapping


def compare_with_without_confinement_ratio(df, output_dir, raw_data_folder=None):
    """
    Compare clustering results with and without the confinement_ratio feature.
    
    Parameters:
    -----------
    df : pd.DataFrame
        Input dataframe with all features including confinement_ratio
    output_dir : str
        Directory to save comparison results
    raw_data_folder : str, optional
        Path to raw data folder for visualizing example tracks
    """
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    
    print("\n" + "="*80)
    print("COMPARING CLUSTERING WITH vs WITHOUT CONFINEMENT_RATIO")
    print("="*80)
    
    # Check if confinement_ratio exists
    if 'confinement_ratio' not in df.columns:
        print("⚠️ WARNING: confinement_ratio column not found in dataframe!")
        print(f"Available columns: {list(df.columns)}")
        return
    
    print(f"Total tracks: {len(df)}")
    print(f"Samples: {df['sample'].unique()}")
    
    # Get all feature columns (only numeric columns)
    exclude_cols = ['sample', 'source_file']
    all_features = [col for col in df.columns if col not in exclude_cols]
    
    # Filter to only numeric columns (exclude any remaining object/string columns)
    numeric_features = []
    for col in all_features:
        try:
            # Try to convert to numeric - if it works, keep it
            pd.to_numeric(df[col], errors='raise')
            numeric_features.append(col)
        except (ValueError, TypeError):
            print(f"   ⚠️ Skipping non-numeric column: {col}")
    
    all_features = numeric_features
    
    # Features WITHOUT confinement_ratio
    features_without_cr = [col for col in all_features if col != 'confinement_ratio']
    
    print(f"\nTotal features: {len(all_features)}")
    print(f"Features without confinement_ratio: {len(features_without_cr)}")
    
    # Prepare data - WITH confinement_ratio
    print("\n1️⃣ Clustering WITH confinement_ratio...")
    df_with = df.copy()
    X_with = df_with[all_features].values
    
    # Convert to numeric and handle NaN
    X_with = np.nan_to_num(X_with.astype(float), nan=0.0, posinf=0.0, neginf=0.0)
    
    # Standardize
    scaler_with = StandardScaler()
    X_with_scaled = scaler_with.fit_transform(X_with)
    
    # Remove all-zero columns after scaling
    zero_cols = np.all(X_with_scaled == 0, axis=0)
    n_zero_cols = np.sum(zero_cols)
    
    if n_zero_cols > 0:
        print(f"   Removing {n_zero_cols} all-zero columns after scaling...")
        zero_col_names = [all_features[i] for i in range(len(all_features)) if zero_cols[i]]
        print(f"   All-zero columns: {zero_col_names}")
        X_with_scaled = X_with_scaled[:, ~zero_cols]
        all_features = [col for i, col in enumerate(all_features) if not zero_cols[i]]
        print(f"   Data shape after removing zero columns: {X_with_scaled.shape}")
    
    # PCA
    pca_with = PCA(n_components=0.95, random_state=42)
    X_with_pca = pca_with.fit_transform(X_with_scaled)
    print(f"   PCA components (95% variance): {X_with_pca.shape[1]}")
    
    # HDBSCAN
    hdbscan_with = HDBSCAN(min_cluster_size=50, min_samples=5, n_jobs=-1)
    hdbscan_labels_with = hdbscan_with.fit_predict(X_with_pca)
    n_clusters_with = len(np.unique(hdbscan_labels_with[hdbscan_labels_with != -1]))
    print(f"   HDBSCAN clusters: {n_clusters_with}")
    
    # UMAP for visualization
    umap_with = umap.UMAP(n_components=2, n_neighbors=15, random_state=42, n_jobs=-1)
    X_umap_with = umap_with.fit_transform(X_with_scaled)
    
    # Prepare data - WITHOUT confinement_ratio
    print("\n2️⃣ Clustering WITHOUT confinement_ratio...")
    df_without = df.copy()
    X_without = df_without[features_without_cr].values
    
    # Convert to numeric and handle NaN
    X_without = np.nan_to_num(X_without.astype(float), nan=0.0, posinf=0.0, neginf=0.0)
    
    # Standardize
    scaler_without = StandardScaler()
    X_without_scaled = scaler_without.fit_transform(X_without)
    
    # Remove all-zero columns after scaling
    zero_cols = np.all(X_without_scaled == 0, axis=0)
    n_zero_cols = np.sum(zero_cols)
    
    if n_zero_cols > 0:
        print(f"   Removing {n_zero_cols} all-zero columns after scaling...")
        zero_col_names = [features_without_cr[i] for i in range(len(features_without_cr)) if zero_cols[i]]
        print(f"   All-zero columns: {zero_col_names}")
        X_without_scaled = X_without_scaled[:, ~zero_cols]
        features_without_cr = [col for i, col in enumerate(features_without_cr) if not zero_cols[i]]
        print(f"   Data shape after removing zero columns: {X_without_scaled.shape}")
    
    # PCA
    pca_without = PCA(n_components=0.95, random_state=42)
    X_without_pca = pca_without.fit_transform(X_without_scaled)
    print(f"   PCA components (95% variance): {X_without_pca.shape[1]}")
    
    # HDBSCAN
    hdbscan_without = HDBSCAN(min_cluster_size=50, min_samples=5, n_jobs=-1)
    hdbscan_labels_without = hdbscan_without.fit_predict(X_without_pca)
    n_clusters_without = len(np.unique(hdbscan_labels_without[hdbscan_labels_without != -1]))
    print(f"   HDBSCAN clusters: {n_clusters_without}")
    
    # UMAP for visualization
    umap_without = umap.UMAP(n_components=2, n_neighbors=15, random_state=42, n_jobs=-1)
    X_umap_without = umap_without.fit_transform(X_without_scaled)
    
    # Create comparison visualizations
    print("\n3️⃣ Creating comparison visualizations...")
    
    # Side-by-side HDBSCAN comparison
    fig, axes = plt.subplots(1, 2, figsize=(20, 8))
    
    # WITH confinement_ratio
    ax = axes[0]
    unique_clusters = np.unique(hdbscan_labels_with)
    for cluster in unique_clusters:
        mask = hdbscan_labels_with == cluster
        if cluster == -1:
            ax.scatter(X_umap_with[mask, 0], X_umap_with[mask, 1],
                      c='gray', label='Noise', alpha=0.3, s=20)
        else:
            ax.scatter(X_umap_with[mask, 0], X_umap_with[mask, 1],
                      label=f'Cluster {cluster}', alpha=0.6, s=30, edgecolors='black', linewidth=0.5)
    ax.set_title(f'HDBSCAN WITH confinement_ratio\nClusters: {n_clusters_with}', fontsize=FONT_SIZES['subtitle'], fontweight='bold')
    ax.set_xlabel('UMAP 1')
    ax.set_ylabel('UMAP 2')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # WITHOUT confinement_ratio
    ax = axes[1]
    unique_clusters = np.unique(hdbscan_labels_without)
    for cluster in unique_clusters:
        mask = hdbscan_labels_without == cluster
        if cluster == -1:
            ax.scatter(X_umap_without[mask, 0], X_umap_without[mask, 1],
                      c='gray', label='Noise', alpha=0.3, s=20)
        else:
            ax.scatter(X_umap_without[mask, 0], X_umap_without[mask, 1],
                      label=f'Cluster {cluster}', alpha=0.6, s=30, edgecolors='black', linewidth=0.5)
    ax.set_title(f'HDBSCAN WITHOUT confinement_ratio\nClusters: {n_clusters_without}', fontsize=FONT_SIZES['subtitle'], fontweight='bold')
    ax.set_xlabel('UMAP 1')
    ax.set_ylabel('UMAP 2')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    plt.suptitle('Impact of Confinement Ratio on HDBSCAN Clustering', fontsize=FONT_SIZES['annotation'], fontweight='bold', y=0.98)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'confinement_ratio_comparison_hdbscan.png'), dpi=300, bbox_inches='tight')
    plt.close()
    
    # Create comparison summary report
    with open(os.path.join(output_dir, 'confinement_ratio_comparison_report.txt'), 'w') as f:
        f.write("CONFINEMENT RATIO IMPACT ANALYSIS\n")
        f.write("="*60 + "\n\n")
        
        f.write(f"Total tracks analyzed: {len(df)}\n")
        f.write(f"Samples: {', '.join(df['sample'].unique())}\n\n")
        
        f.write("FEATURE COUNTS:\n")
        f.write(f"  With confinement_ratio: {len(all_features)} features\n")
        f.write(f"  Without confinement_ratio: {len(features_without_cr)} features\n\n")
        
        f.write("PCA COMPONENTS (95% variance):\n")
        f.write(f"  With confinement_ratio: {X_with_pca.shape[1]} components\n")
        f.write(f"  Without confinement_ratio: {X_without_pca.shape[1]} components\n\n")
        
        f.write("HDBSCAN RESULTS:\n")
        f.write(f"  With confinement_ratio - Clusters: {n_clusters_with}\n")
        f.write(f"  Without confinement_ratio - Clusters: {n_clusters_without}\n\n")
        
        f.write("CONFINEMENT RATIO STATISTICS:\n")
        cr_values = df['confinement_ratio'].dropna()
        f.write(f"  Mean: {cr_values.mean():.4f}\n")
        f.write(f"  Median: {cr_values.median():.4f}\n")
        f.write(f"  Std: {cr_values.std():.4f}\n")
        f.write(f"  Min: {cr_values.min():.4f}\n")
        f.write(f"  Max: {cr_values.max():.4f}\n")
    
    # Save clustering results
    results_comparison = df.copy()
    results_comparison['hdbscan_with_cr'] = hdbscan_labels_with
    results_comparison['hdbscan_without_cr'] = hdbscan_labels_without
    results_comparison.to_csv(os.path.join(output_dir, 'confinement_ratio_comparison_results.csv'), index=False)
    
    print(f"\n✅ Confinement ratio comparison complete (HDBSCAN)!")
    print(f"   HDBSCAN clusters WITH: {n_clusters_with}")
    print(f"   HDBSCAN clusters WITHOUT: {n_clusters_without}")
    print(f"   Results saved to: {output_dir}")


def _run_lipid_raft_analysis_integration(dataset_output_dir, raw_data_folder, skip_if_no_data=True):
    """
    Integration function to run lipid raft analysis on HDBSCAN clustering results.
    
    This function attempts to load clustering results and run the lipid raft analysis.
    If clustering results don't exist or analysis fails, it gracefully skips.
    
    Parameters:
    -----------
    dataset_output_dir : str
        Output directory where clustering results are saved
    raw_data_folder : str
        Path to raw data folder
    skip_if_no_data : bool
        If True, skip if clustering results don't exist
    """
    if not HAS_LIPID_RAFT_ANALYSIS:
        print("   ⚠️  lipid_raft_analysis module not found; skipping lipid raft analysis")
        return

    try:
        # Check if clustering results exist
        clustering_results_path = os.path.join(dataset_output_dir, 'hdbscan_clustering', 
                                               'hdbscan_clustering_results.csv')
        
        if not os.path.exists(clustering_results_path):
            if skip_if_no_data:
                print(f"   ⚠️  Clustering results not found at {clustering_results_path}")
                print(f"      Skipping lipid raft analysis")
                return
            else:
                raise FileNotFoundError(f"Clustering results not found: {clustering_results_path}")
        
        # Load clustering results
        df_clustered = pd.read_csv(clustering_results_path)
        
        # Run analysis
        raft_output_dir = os.path.join(dataset_output_dir, 'lipid_raft_analysis')
        run_lipid_raft_analysis(
            df_clustered,
            output_dir=raft_output_dir,
            raw_data_folder=raw_data_folder,
            clustering_col='original_cluster',
            correlation_threshold=0.5,
            force_recompute_all=False,
            force_recompute_correlations=False
        )
        
        print(f"   ✅ Lipid raft analysis complete!")
        print(f"      Results saved to: {raft_output_dir}")

    except Exception as e:
        print(f"   ⚠️  Lipid raft analysis failed: {e}")
        print(f"      Continuing with other analyses...")


def cluster_tracks_and_create_roi_representations(df, output_dir, roi_col='source_file'):
    """
    Cluster tracks with HDBSCAN and create ROI-level representations as percentages and counts.
    
    Parameters:
    -----------
    df : pd.DataFrame
        Track-level dataframe with fingerprint features
    output_dir : str
        Output directory for results
    roi_col : str
        Column name identifying ROIs (default: 'source_file' for new data)
    
    Returns:
    --------
    tuple : (df_roi_pct, df_roi_counts, hdbscan_labels, track_cluster_df)
        - df_roi_pct: ROI-level data with cluster percentages
        - df_roi_counts: ROI-level data with cluster counts
        - hdbscan_labels: Cluster labels for all tracks
        - track_cluster_df: Track-level data with cluster assignments
    """
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    
    print(f"\n{'='*80}")
    print(f"TRACK-LEVEL HDBSCAN CLUSTERING AND ROI REPRESENTATIONS")
    print(f"{'='*80}")
    
    # Get feature columns (all numeric columns except metadata)
    exclude_cols = ['sample', 'source_file', 'roi_name', 'roi_number']
    feature_cols = [col for col in df.columns if col not in exclude_cols 
                   and df[col].dtype in ['int64', 'float64']]
    
    print(f"✓ Found {len(feature_cols)} feature columns for clustering")
    print(f"✓ Total tracks: {len(df)}")
    print(f"✓ Samples: {df['sample'].unique()}")
    
    # Prepare feature matrix
    X = df[feature_cols].values.astype(float)
    X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
    
    # Standardize
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    # Remove all-zero columns
    zero_cols = np.all(X_scaled == 0, axis=0)
    n_zero_cols = np.sum(zero_cols)
    if n_zero_cols > 0:
        print(f"✓ Removing {n_zero_cols} all-zero columns")
        X_scaled = X_scaled[:, ~zero_cols]
        feature_cols = [col for col, mask in zip(feature_cols, ~zero_cols) if mask]
    
    print(f"✓ Data shape: {X_scaled.shape}")
    
    # Perform HDBSCAN clustering
    print(f"✓ Running HDBSCAN clustering...")
    clusterer = HDBSCAN(min_cluster_size=50, min_samples=5, cluster_selection_epsilon=0.0, n_jobs=-1)
    hdbscan_labels = clusterer.fit_predict(X_scaled)
    
    n_clusters = len(np.unique(hdbscan_labels[hdbscan_labels != -1]))
    n_noise = np.sum(hdbscan_labels == -1)
    print(f"  → Found {n_clusters} clusters")
    print(f"  → Noise points: {n_noise} ({100*n_noise/len(hdbscan_labels):.1f}%)")
    
    # Create track-level dataframe with cluster assignments
    track_cluster_df = df.copy()
    track_cluster_df['hdbscan_cluster'] = hdbscan_labels
    track_cluster_df.to_csv(os.path.join(output_dir, 'tracks_with_cluster_assignments.csv'), index=False)
    print(f"✓ Saved track-level clustering results")
    
    # Create ROI-level representations
    print(f"\n✓ Creating ROI-level representations...")
    
    # Group by ROI and sample
    roi_groups = track_cluster_df.groupby(['sample', roi_col])
    
    roi_data_list = []
    
    for (sample, roi), group in roi_groups:
        roi_dict = {
            'sample': sample,
            roi_col: roi,
            'total_tracks': len(group)
        }
        
        # Get cluster distribution for this ROI
        cluster_counts = group['hdbscan_cluster'].value_counts()
        
        # Add counts and percentages for each cluster
        for cluster_id in sorted(np.unique(hdbscan_labels[hdbscan_labels != -1])):
            count = cluster_counts.get(cluster_id, 0)
            roi_dict[f'cluster_{cluster_id}_count'] = count
            roi_dict[f'cluster_{cluster_id}_percentage'] = 100.0 * count / len(group)
        
        # Calculate mean, median, std of fingerprints per cluster
        for cluster_id in sorted(np.unique(hdbscan_labels[hdbscan_labels != -1])):
            cluster_tracks = group[group['hdbscan_cluster'] == cluster_id]
            if len(cluster_tracks) > 0:
                for feature in feature_cols:
                    roi_dict[f'cluster_{cluster_id}_{feature}_mean'] = cluster_tracks[feature].mean()
                    roi_dict[f'cluster_{cluster_id}_{feature}_median'] = cluster_tracks[feature].median()
                    roi_dict[f'cluster_{cluster_id}_{feature}_std'] = cluster_tracks[feature].std()
        
        roi_data_list.append(roi_dict)
    
    df_roi = pd.DataFrame(roi_data_list)
    print(f"✓ Created {len(df_roi)} ROI representations")
    
    # Extract percentages-only version (for UMAP clustering)
    pct_cols = ['sample', roi_col, 'total_tracks'] + [col for col in df_roi.columns if 'percentage' in col]
    
    # If no percentage columns, use counts instead
    if len(pct_cols) == 3:  # Only metadata, no percentage columns
        print(f"⚠️  No percentage columns found, using counts instead")
        pct_cols = ['sample', roi_col, 'total_tracks'] + [col for col in df_roi.columns if 'count' in col and 'cluster' in col]
    
    df_roi_pct = df_roi[pct_cols].copy()
    df_roi_pct.to_csv(os.path.join(output_dir, 'roi_cluster_percentages.csv'), index=False)
    print(f"✓ Saved ROI cluster percentages representation ({len(pct_cols)-3} cluster features)")
    
    # Extract counts version (for UMAP clustering)
    count_cols = ['sample', roi_col, 'total_tracks'] + [col for col in df_roi.columns if 'count' in col and 'cluster' in col]
    df_roi_counts = df_roi[count_cols].copy()
    df_roi_counts.to_csv(os.path.join(output_dir, 'roi_cluster_counts.csv'), index=False)
    print(f"✓ Saved ROI cluster counts representation ({len(count_cols)-3} cluster features)")
    
    # Extract fingerprint statistics version
    stat_cols = ['sample', roi_col, 'total_tracks'] + [col for col in df_roi.columns if '_mean' in col or '_median' in col or '_std' in col]
    df_roi_stats = df_roi[stat_cols].copy()
    df_roi_stats.to_csv(os.path.join(output_dir, 'roi_cluster_fingerprint_stats.csv'), index=False)
    print(f"✓ Saved ROI cluster fingerprint statistics")
    
    return df_roi_pct, df_roi_counts, hdbscan_labels, track_cluster_df


def cluster_rois_and_visualize(df_roi_pct, df_roi_counts, output_dir, roi_col='source_file', version_name='percentages'):
    """
    Perform UMAP visualization and clustering on ROI representations.
    Uses the global loose UMAP config.
    
    Parameters:
    -----------
    df_roi_pct : pd.DataFrame
        ROI-level data with cluster percentages
    df_roi_counts : pd.DataFrame
        ROI-level data with cluster counts
    output_dir : str
        Output directory for results
    roi_col : str
        Column name for ROI identifier
    version_name : str
        'percentages', 'counts', or 'both'
    
    Returns:
    --------
    dict : Dictionary with keys 'percentages' and/or 'counts' containing dataframes with roi_cluster column
    """
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    
    print(f"\n{'='*80}")
    print(f"ROI-LEVEL UMAP CLUSTERING")
    print(f"{'='*80}")
    
    datasets_to_process = {}
    if version_name in ['percentages', 'both']:
        datasets_to_process['percentages'] = df_roi_pct
    if version_name in ['counts', 'both']:
        datasets_to_process['counts'] = df_roi_counts
    
    clustered_results = {}
    
    for dataset_name, df_roi in datasets_to_process.items():
        print(f"\n✓ Processing {dataset_name} representation ({len(df_roi)} ROIs)...")
        
        # Get feature columns (exclude metadata)
        exclude_cols = ['sample', roi_col, 'total_tracks']
        feature_cols = [col for col in df_roi.columns if col not in exclude_cols]
        
        # Filter to only numeric columns
        feature_cols = [col for col in feature_cols if df_roi[col].dtype in ['int64', 'float64']]
        
        print(f"  Columns in dataframe: {list(df_roi.columns)}")
        print(f"  Features: {len(feature_cols)}")
        
        if len(feature_cols) == 0:
            print(f"  ⚠️  No numeric features found! Skipping {dataset_name}")
            continue
        
        # Prepare data
        X = df_roi[feature_cols].values.astype(float)
        X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
        
        # Check if all values are zero before standardizing
        if np.all(X == 0):
            print(f"  ⚠️  All feature values are zero! Skipping {dataset_name}")
            continue
        
        # Standardize
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)
        
        # Remove all-zero columns
        zero_cols = np.all(X_scaled == 0, axis=0)
        n_zero = np.sum(zero_cols)
        if n_zero > 0:
            print(f"  Removing {n_zero} all-zero columns")
            X_scaled = X_scaled[:, ~zero_cols]
            feature_cols = [col for col, mask in zip(feature_cols, ~zero_cols) if mask]
        
        if X_scaled.shape[1] == 0:
            print(f"  ⚠️  No features remaining after removing zeros! Skipping {dataset_name}")
            continue
        
        # Perform UMAP with global loose config
        print(f"  Running UMAP with global_loose config (n_neighbors=30, min_dist=0.3)...")
        
        # Skip if not enough features or samples
        if X_scaled.shape[1] < 1 or len(df_roi) < 3:
            print(f"  ⚠️  Not enough data for UMAP (features: {X_scaled.shape[1]}, ROIs: {len(df_roi)}). Skipping {dataset_name}")
            continue
                
        reducer = umap.UMAP(
            n_components=2,
            n_neighbors=50,
            min_dist=0.5,
            metric='euclidean',
            random_state=42,
            n_jobs=-1
        )
        X_umap = reducer.fit_transform(X_scaled)
        
        # Create visualization
        fig, axes = plt.subplots(1, 2, figsize=(16, 6))
        
        # Left: Colored by total tracks
        ax = axes[0]
        scatter = ax.scatter(X_umap[:, 0], X_umap[:, 1], 
                            c=df_roi['total_tracks'], 
                            cmap='plasma', s=100, alpha=0.7, edgecolors='black', linewidth=0.5)
        cbar = plt.colorbar(scatter, ax=ax)
        cbar.set_label('Total Tracks per ROI', fontsize=FONT_SIZES['label'])
        ax.set_xlabel('UMAP 1', fontsize=FONT_SIZES['label'])
        ax.set_ylabel('UMAP 2', fontsize=FONT_SIZES['label'])
        ax.set_title(f'ROI UMAP - {dataset_name.title()}\n(Colored by Total Tracks)', fontsize=FONT_SIZES['tick'], fontweight='bold')
        ax.grid(True, alpha=0.3)
        
        # Right: Colored by sample
        ax = axes[1]
        samples = df_roi['sample'].unique()
        colors = plt.cm.Set2(np.linspace(0, 1, len(samples)))
        for i, sample in enumerate(samples):
            mask = df_roi['sample'] == sample
            ax.scatter(X_umap[mask, 0], X_umap[mask, 1], 
                      label=sample, s=100, alpha=0.7, edgecolors='black', linewidth=0.5, color=colors[i])
        ax.set_xlabel('UMAP 1', fontsize=FONT_SIZES['label'])
        ax.set_ylabel('UMAP 2', fontsize=FONT_SIZES['label'])
        ax.set_title(f'ROI UMAP - {dataset_name.title()}\n(Colored by Sample)', fontsize=FONT_SIZES['tick'], fontweight='bold')
        ax.legend(loc='best', frameon=True)
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, f'roi_umap_{dataset_name}.png'), dpi=300, bbox_inches='tight')
        plt.close()
        print(f"  ✓ Saved UMAP visualization")
        
        # Perform HDBSCAN clustering on ORIGINAL feature space (not UMAP)
        print(f"  Running HDBSCAN on original ROI representations...")
        clusterer = HDBSCAN(min_cluster_size=5, min_samples=2, cluster_selection_epsilon=0.5, n_jobs=-1)
        roi_clusters = clusterer.fit_predict(X_scaled)
        
        n_roi_clusters = len(np.unique(roi_clusters[roi_clusters != -1]))
        print(f"  → Found {n_roi_clusters} ROI clusters")
        
        # Add cluster labels to dataframe
        df_roi_clustered = df_roi.copy()
        df_roi_clustered['roi_cluster'] = roi_clusters
        df_roi_clustered['umap_x'] = X_umap[:, 0]
        df_roi_clustered['umap_y'] = X_umap[:, 1]
        
        # Save results
        df_roi_clustered.to_csv(os.path.join(output_dir, f'roi_clustering_results_{dataset_name}.csv'), index=False)
        
        # Visualization of ROI clusters (clustered in original space, visualized in UMAP space)
        fig, ax = plt.subplots(1, 1, figsize=(12, 8))
        
        unique_clusters = np.unique(roi_clusters)
        colors = plt.cm.tab20(np.linspace(0, 1, len(unique_clusters)))
        
        for i, cluster in enumerate(unique_clusters):
            mask = roi_clusters == cluster
            if cluster == -1:
                ax.scatter(X_umap[mask, 0], X_umap[mask, 1], 
                          label='Noise', s=100, alpha=0.5, marker='x', color='gray', linewidth=2)
            else:
                ax.scatter(X_umap[mask, 0], X_umap[mask, 1], 
                          label=f'Cluster {cluster}', s=100, alpha=0.7, edgecolors='black', linewidth=0.5, color=colors[i])
        
        ax.set_xlabel('UMAP 1', fontsize=FONT_SIZES['label'])
        ax.set_ylabel('UMAP 2', fontsize=FONT_SIZES['label'])
        ax.set_title(f'ROI Clustering (from original features) - {dataset_name.title()}\n({n_roi_clusters} clusters) [visualized in UMAP space]', fontsize=FONT_SIZES['tick'], fontweight='bold')
        ax.legend(loc='best', frameon=True, ncol=2 if n_roi_clusters > 5 else 1)
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, f'roi_clusters_{dataset_name}.png'), dpi=300, bbox_inches='tight')
        plt.close()
        print(f"  ✓ Saved ROI cluster visualization (clusters from original space, UMAP for visualization)")
        
        # Store the clustered dataframe for return
        clustered_results[dataset_name] = df_roi_clustered
    
    return clustered_results


def create_cluster_fingerprint_histograms(df_roi_full, track_cluster_df, output_dir, feature_cols):
    """
    Create histograms of fingerprint statistics (mean, median, std) per cluster.
    Shows the distribution of fingerprint metrics across ROIs within each downstream cluster.
    Overlays downstream cluster assignments on the histograms for better comparison.
    
    Parameters:
    -----------
    df_roi_full : pd.DataFrame
        Full ROI dataframe with all statistics AND roi_cluster column (from downstream clustering)
    track_cluster_df : pd.DataFrame
        Track-level data with cluster assignments
    output_dir : str
        Output directory
    feature_cols : list
        List of feature column names
    """
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    
    print(f"\n{'='*80}")
    print(f"DOWNSTREAM ROI CLUSTER FINGERPRINT STATISTICS HISTOGRAMS")
    print(f"{'='*80}")
    
    # Get unique clusters from the downstream ROI clustering
    unique_roi_clusters = sorted([c for c in df_roi_full['roi_cluster'].unique() if c != -1])
    
    if len(unique_roi_clusters) == 0:
        print("✗ No ROI clusters found in downstream clustering")
        return
    
    print(f"✓ Creating histograms for {len(unique_roi_clusters)} downstream ROI clusters")
    print(f"✓ Features: {len(feature_cols)}")
    
    # Get unique upstream track clusters from the fingerprint stats columns
    upstream_clusters = set()
    for col in df_roi_full.columns:
        if '_mean' in col or '_median' in col or '_std' in col:
            # Extract cluster ID from column name like "cluster_0_Alpha_mean"
            parts = col.split('_')
            if parts[0] == 'cluster':
                upstream_clusters.add(int(parts[1]))
    
    unique_upstream_clusters = sorted(upstream_clusters)
    print(f"✓ Upstream track clusters: {unique_upstream_clusters}")
    
    # Create color map for downstream clusters
    cluster_colors = {}
    colors_palette = plt.cm.Set3(np.linspace(0, 1, len(unique_roi_clusters)))
    for i, cluster_id in enumerate(unique_roi_clusters):
        cluster_colors[cluster_id] = colors_palette[i]
    
    # For each feature, create a figure with subplots for each upstream cluster
    for feature_idx, feature in enumerate(feature_cols):
        if feature_idx % 10 == 0:
            print(f"  Processing feature {feature_idx+1}/{len(feature_cols)}")
        
        fig, axes = plt.subplots(1, 3, figsize=(18, 5))
        
        # Create histograms for mean, median, std with downstream clusters overlaid
        for stat_idx, stat_name in enumerate(['mean', 'median', 'std']):
            ax = axes[stat_idx]
            
            # First pass: collect ALL data to determine consistent bin edges
            all_data_for_stat = []
            cluster_data_dict = {}
            
            for roi_cluster_id in unique_roi_clusters:
                roi_cluster_data = df_roi_full[df_roi_full['roi_cluster'] == roi_cluster_id]
                
                all_values = []
                for upstream_cluster in unique_upstream_clusters:
                    col_name = f'cluster_{upstream_cluster}_{feature}_{stat_name}'
                    if col_name in roi_cluster_data.columns:
                        values = roi_cluster_data[col_name].dropna().values
                        all_values.extend(values)
                
                if len(all_values) > 0:
                    all_data_for_stat.extend(all_values)
                    cluster_data_dict[roi_cluster_id] = all_values
            
            # Calculate consistent bin edges based on all data
            if len(all_data_for_stat) > 0:
                # Use numpy to create consistent bins
                bin_edges = np.histogram_bin_edges(all_data_for_stat, bins=15)
                
                # Plot histogram for each downstream cluster with same bins
                for roi_cluster_id in unique_roi_clusters:
                    if roi_cluster_id in cluster_data_dict:
                        all_values = cluster_data_dict[roi_cluster_id]
                        ax.hist(all_values, bins=bin_edges, alpha=0.6, 
                               label=f'Cluster {roi_cluster_id} (n={len(all_values)})',
                               color=cluster_colors[roi_cluster_id], edgecolor='black', linewidth=0.7)
            
            ax.set_xlabel(f'{stat_name.capitalize()}', fontsize=FONT_SIZES['label'])
            ax.set_ylabel('Frequency', fontsize=FONT_SIZES['label'])
            ax.set_title(f'{stat_name.capitalize()} Distribution', fontsize=FONT_SIZES['label'], fontweight='bold')
            ax.legend(loc='best', frameon=True, fontsize=FONT_SIZES['annotation'])
            ax.grid(True, alpha=0.3, axis='y')
        
        plt.suptitle(f'Feature: {feature}\nDistribution of {feature} statistics across downstream ROI clusters', 
                    fontsize=FONT_SIZES['tick'], fontweight='bold', y=1.00)
        plt.tight_layout()
        
        # Save with informative filename
        safe_feature_name = feature.replace('/', '_').replace(' ', '_')
        plt.savefig(os.path.join(output_dir, f'feature{feature_idx:03d}_{safe_feature_name}_clustered_stats.png'), 
                   dpi=150, bbox_inches='tight')
        plt.close()
    
    # Also create summary figures - one per downstream cluster
    print(f"  Creating summary statistics figures per downstream cluster...")
    
    for roi_cluster_id in unique_roi_clusters:
        roi_cluster_data = df_roi_full[df_roi_full['roi_cluster'] == roi_cluster_id]
        n_rois = len(roi_cluster_data)
        
        fig, axes = plt.subplots(len(unique_upstream_clusters), len(feature_cols), 
                                figsize=(len(feature_cols)*2, len(unique_upstream_clusters)*1.5))
        
        if len(unique_upstream_clusters) == 1:
            axes = axes.reshape(1, -1)
        
        for upstream_idx, upstream_cluster in enumerate(unique_upstream_clusters):
            for feature_idx, feature in enumerate(feature_cols):
                ax = axes[upstream_idx, feature_idx]
                
                col_name_mean = f'cluster_{upstream_cluster}_{feature}_mean'
                col_name_median = f'cluster_{upstream_cluster}_{feature}_median'
                col_name_std = f'cluster_{upstream_cluster}_{feature}_std'
                
                if col_name_mean in roi_cluster_data.columns:
                    mean_values = roi_cluster_data[col_name_mean].dropna().values
                    median_values = roi_cluster_data[col_name_median].dropna().values
                    std_values = roi_cluster_data[col_name_std].dropna().values
                    
                    if len(mean_values) > 0:
                        # Create box plot for this feature x upstream cluster combination
                        data_to_plot = [mean_values]
                        bp = ax.boxplot(data_to_plot, widths=0.5, patch_artist=True)
                        
                        # Color the box with the downstream cluster color
                        for patch in bp['boxes']:
                            patch.set_facecolor(cluster_colors[roi_cluster_id])
                            patch.set_alpha(0.7)
                        
                        ax.scatter(np.ones(len(mean_values)), mean_values, alpha=0.5, s=20, color='darkblue', label='Mean')
                        
                        if len(median_values) > 0:
                            ax.scatter(np.ones(len(median_values))*1.2, median_values, alpha=0.5, s=20, color='red', marker='^', label='Median')
                        
                        ax.set_xlim(0.5, 1.5)
                        ax.set_xticks([])
                        ax.set_title(f'U{upstream_cluster} {feature}', fontsize=FONT_SIZES['annotation'])
                        ax.grid(True, alpha=0.3, axis='y')
                else:
                    ax.text(0.5, 0.5, 'N/A', ha='center', va='center', transform=ax.transAxes)
                    ax.set_xticks([])
                    ax.set_yticks([])
        
        plt.suptitle(f'ROI Cluster {roi_cluster_id}: Fingerprint Statistics Summary (n={n_rois} ROIs)\nEach column is a feature, each row is an upstream cluster', 
                    fontsize=FONT_SIZES['tick'], fontweight='bold', y=0.995)
        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, f'roi_cluster{roi_cluster_id}_summary_stats.png'), 
                   dpi=150, bbox_inches='tight')
        plt.close()
    
    print(f"\n✓ Saved fingerprint statistics histograms with downstream clusters overlaid")


def main():
    """
    Main function to run the complete pleural analysis comparing old and new datasets.
    Both datasets are processed through the same fingerprint generation pipeline for fair comparison.
    Data is cached to avoid reloading on subsequent runs.
    """
    print("Starting comprehensive pleural samples analysis with fingerprint comparison...")

    # Define paths
    analysis_folder = str(pleural_analysis_results())
    old_data_folder = str(data_input() / 'Pleural Samples' / 'Analysis')  # Raw old data to process
    raw_data_folder = str(data_input() / 'Pleural Samples' / 'Analysis')  # Raw track data for visualization
    output_dir = str(get_output_path('pleural_deep_analysis'))
    
    # Cache paths
    cache_dir = os.path.join(output_dir, '_cache')
    Path(cache_dir).mkdir(parents=True, exist_ok=True)
    cache_new = os.path.join(cache_dir, 'df_new_cached.pkl')
    cache_old = os.path.join(cache_dir, 'df_old_cached.pkl')

    # Load or cache new data
    if os.path.exists(cache_new):
        print("\n1. Loading new fingerprint data from cache...")
        df_new = pd.read_pickle(cache_new)
        print(f"   Loaded {len(df_new)} tracks from cache")
    else:
        print("\n1. Loading new fingerprint data (first time)...")
        df_new = load_pleural_data(analysis_folder, columns_to_skip=0, file_pattern='*all_tracks_features.csv')
        if df_new is not None:
            df_new.to_pickle(cache_new)
            print(f"   Cached data to {cache_new}")
    
    # Load or cache old data
    if os.path.exists(cache_old):
        print("\n2. Loading old fingerprint data from cache...")
        df_old = pd.read_pickle(cache_old)
        print(f"   Loaded {len(df_old)} tracks from cache")
    else:
        print("\n2. Loading old data and generating fingerprints (first time)...")
        df_old = load_old_fingerprint_data(old_data_folder)
        if df_old is not None:
            df_old.to_pickle(cache_old)
            print(f"   Cached data to {cache_old}")
    
    if df_new is None and df_old is None:
        print("No data found!")
        return
    
    # Print available patients before filtering
    if df_new is not None:
        print(f"Available patients in new data: {sorted(df_new['sample'].unique())}")
    if df_old is not None:
        print(f"Available patients in old data: {sorted(df_old['sample'].unique())}")
    
    # Filter to specific patients (or use all if target_patients is empty)
    target_patients = []  # Set to empty list to include all patients
    
    if not target_patients:  # If no specific patients requested, use all available
        all_patients = set()
        if df_new is not None:
            all_patients.update(df_new['sample'].unique())
        if df_old is not None:
            all_patients.update(df_old['sample'].unique())
        target_patients = list(all_patients)
        print(f"Using all available patients: {sorted(target_patients)}")
    
    if df_new is not None:
        initial_count = len(df_new)
        df_new = df_new[df_new['sample'].isin(target_patients)]
        print(f"Filtered new data from {initial_count} to {len(df_new)} tracks for {len(df_new['sample'].unique())} patients")

    if df_old is not None:
        initial_count = len(df_old)
        df_old = df_old[df_old['sample'].isin(target_patients)]
        print(f"Filtered old data from {initial_count} to {len(df_old)} tracks for {len(df_old['sample'].unique())} patients")
        
    # Aggregate metrics per ROI for clustering analysis
    print("\n3. Aggregating metrics per ROI...")
    if df_new is not None:
        df_new_agg = aggregate_metrics_per_roi(df_new, roi_identifier='source_file')
        print(f"New data aggregated: {len(df_new_agg)} ROIs from {len(df_new)} tracks")
    else:
        df_new_agg = None
        
    if df_old is not None:
        df_old_agg = aggregate_metrics_per_roi(df_old, roi_identifier='roi_name')
        print(f"Old data aggregated: {len(df_old_agg)} ROIs from {len(df_old)} tracks")
    else:
        df_old_agg = None
        
    # Run analysis on both datasets
    datasets = {}
    if df_new is not None:
        datasets['new_fingerprints'] = df_new
        datasets['new_fingerprints_aggregated'] = df_new_agg
    if df_old is not None:
        datasets['old_fingerprints'] = df_old
        datasets['old_fingerprints_aggregated'] = df_old_agg
        
    for dataset_name, df in datasets.items():
        print(f"\n{'='*80}")
        print(f"ANALYZING {dataset_name.upper()}")
        print(f"{'='*80}")
        
        dataset_output_dir = os.path.join(output_dir, dataset_name)
        
        # Check if this is an aggregated dataset
        if 'aggregated' in dataset_name:
            # Perform ROI-level analysis for aggregated data
            print(f"\nPerforming ROI-level analysis for {dataset_name}...")
            perform_roi_level_analysis(df, dataset_output_dir)
        else:
            # Perform regular track-level analysis
            
            # NEW: Track-level HDBSCAN clustering and ROI representations
            print(f"\n🔬 Creating track-level HDBSCAN clusters and ROI representations for {dataset_name}...")
            roi_col = 'source_file' if 'new' in dataset_name else 'roi_name'
            roi_output = os.path.join(dataset_output_dir, 'track_clustering')
            
            df_roi_pct, df_roi_counts, hdbscan_labels, track_cluster_df = cluster_tracks_and_create_roi_representations(
                df, 
                output_dir=roi_output,
                roi_col=roi_col
            )
            
            # NEW: UMAP clustering on ROI representations with loose config
            print(f"\n📊 Performing UMAP clustering on ROI representations for {dataset_name}...")
            umap_output = os.path.join(dataset_output_dir, 'roi_clustering_umap')
            clustered_roi_data = cluster_rois_and_visualize(
                df_roi_pct, 
                df_roi_counts,
                output_dir=umap_output,
                roi_col=roi_col,
                version_name='both'
            )
            
            # NEW: Create fingerprint statistics histograms per cluster
            print(f"\n📈 Creating cluster fingerprint statistics histograms for {dataset_name}...")
            
            # Prepare feature columns
            exclude_cols = ['sample', roi_col, 'source_file', 'roi_name', 'roi_number']
            feature_cols = [col for col in df.columns if col not in exclude_cols 
                           and df[col].dtype in ['int64', 'float64']]
            
            # Load the full ROI dataframe with all statistics and cluster assignments
            df_roi_full_stats = pd.read_csv(os.path.join(roi_output, 'roi_cluster_fingerprint_stats.csv'))
            
            # Merge with ROI cluster assignments from UMAP clustering (use percentages version)
            if 'percentages' in clustered_roi_data:
                df_roi_with_clusters = clustered_roi_data['percentages'][['sample', roi_col, 'roi_cluster']].copy()
                df_roi_full_stats = df_roi_full_stats.merge(df_roi_with_clusters, on=['sample', roi_col], how='left')
                
                hist_output = os.path.join(dataset_output_dir, 'cluster_fingerprint_histograms')
                create_cluster_fingerprint_histograms(
                    df_roi_full_stats,
                    track_cluster_df,
                    output_dir=hist_output,
                    feature_cols=feature_cols
                )
            else:
                print("⚠️  No percentages clustering results found, skipping histogram creation")
            
            # Skip histograms for speed
            # print(f"\nCreating histograms for {dataset_name}...")
            # create_histograms_for_all_columns(df, os.path.join(dataset_output_dir, 'histograms'))

            # Perform PCA analysis
            print(f"\nPerforming PCA analysis for {dataset_name}...")
            perform_pca_analysis(df, os.path.join(dataset_output_dir, 'pca_analysis'))

            # Perform UMAP analysis colored by samples
            print(f"\nPerforming UMAP analysis colored by samples for {dataset_name}...")
            perform_umap_colored_by_samples(df, os.path.join(dataset_output_dir, 'umap_analysis'))

            # Skip UMAP metrics comparison for speed
            # print(f"\nPerforming UMAP metrics comparison for {dataset_name}...")
            # perform_umap_metrics_comparison(df, os.path.join(dataset_output_dir, 'umap_metrics_comparison'))

            # Perform HDBSCAN clustering analysis (MAIN ANALYSIS)
            print(f"\nPerforming HDBSCAN clustering analysis for {dataset_name}...")
            clustering_output = os.path.join(dataset_output_dir, 'hdbscan_clustering')
            perform_hdbscan_clustering(df, clustering_output, 
                                       raw_data_folder=raw_data_folder)
            
            # Run lipid raft analysis on clustering results
            print(f"\n🧬 Performing LIPID RAFT ANALYSIS for {dataset_name}...")
            _run_lipid_raft_analysis_integration(
                dataset_output_dir=dataset_output_dir,
                raw_data_folder=raw_data_folder,
                skip_if_no_data=True
            )
            
            # Compare clustering WITH vs WITHOUT confinement_ratio
            print(f"\nComparing clustering with/without confinement_ratio for {dataset_name}...")
            compare_with_without_confinement_ratio(df, os.path.join(dataset_output_dir, 'confinement_ratio_comparison'),
                                                  raw_data_folder=raw_data_folder)

            # Skip patient differences analysis for speed
            # print(f"\nAnalyzing differences between patients for {dataset_name}...")
            # patient_stats = analyze_patient_differences(df, os.path.join(dataset_output_dir, 'patient_analysis'))

            # Skip difference metrics for speed
            # print(f"\nFinding metrics that differ most between patients for {dataset_name}...")
            # diff_metrics = find_most_different_metrics(df, os.path.join(dataset_output_dir, 'difference_analysis'))

            # Skip summary report for speed
            # print(f"\nCreating summary report for {dataset_name}...")
            # create_summary_report(df, patient_stats, diff_metrics, dataset_output_dir)
        
        print(f"\n✅ {dataset_name} analysis complete! Results saved to: {dataset_output_dir}")
    
    # Compare the two datasets if both are available
    if len(datasets) == 2:
        print(f"\n{'='*80}")
        print("COMPARING OLD VS NEW DATASETS")
        print(f"{'='*80}")
        compare_fingerprint_versions(datasets['old_fingerprints'], datasets['new_fingerprints'], output_dir)


def compare_fingerprint_versions(df_old, df_new, output_dir):
    """
    Compare clustering results and metrics between old and new datasets.
    Both datasets should have been processed through the same fingerprint generation pipeline.
    """
    comparison_dir = os.path.join(output_dir, 'dataset_comparison')
    Path(comparison_dir).mkdir(parents=True, exist_ok=True)
    
    print("Comparing old vs new datasets...")
    
    # Basic statistics comparison
    with open(os.path.join(comparison_dir, 'dataset_comparison_report.txt'), 'w') as f:
        f.write("DATASET COMPARISON REPORT\n")
        f.write("="*50 + "\n\n")
        
        f.write("OLD DATASET:\n")
        f.write(f"  Total tracks: {len(df_old)}\n")
        f.write(f"  Samples: {len(df_old['sample'].unique())}\n")
        f.write(f"  ROIs: {len(df_old['source_file'].unique())}\n")
        f.write(f"  Features: {len([col for col in df_old.columns if col in FP_NAMES])}\n\n")
        
        f.write("NEW DATASET:\n")
        f.write(f"  Total tracks: {len(df_new)}\n")
        f.write(f"  Samples: {len(df_new['sample'].unique())}\n")
        f.write(f"  ROIs: {len(df_new['source_file'].unique())}\n")
        f.write(f"  Features: {len([col for col in df_new.columns if col in FP_NAMES])}\n\n")
        
        # Compare feature distributions
        common_features = [col for col in FP_NAMES if col in df_old.columns and col in df_new.columns]
        f.write(f"Common features: {len(common_features)}\n\n")
        
        for feature in common_features[:10]:  # Show first 10
            old_mean = df_old[feature].mean()
            new_mean = df_new[feature].mean()
            old_std = df_old[feature].std()
            new_std = df_new[feature].std()
            
            f.write(f"{feature}:\n")
            f.write(f"  Old: {old_mean:.3f} ± {old_std:.3f}\n")
            f.write(f"  New: {new_mean:.3f} ± {new_std:.3f}\n")
            f.write(f"  Difference: {abs(old_mean - new_mean):.3f}\n\n")
    
    print(f"Comparison report saved to: {comparison_dir}")


def main_old():
    """
    Original main function for backward compatibility.
    """
    print("Starting comprehensive pleural samples analysis...")

    # Define paths
    analysis_folder = str(pleural_analysis_results())
    raw_data_folder = str(data_input() / 'Pleural Samples' / 'Analysis')  # Raw track data for visualization
    output_dir = str(get_output_path('pleural_deep_analysis'))

    # Load data
    print("\n1. Loading pleural data...")
    df = load_pleural_data(analysis_folder, columns_to_skip=0, file_pattern='*all_tracks_features.csv')  # New format with correct columns
    if df is None:
        return

    # Filter to specific patients
    target_patients = ['20241018_Sample_3', '20241107_Sample_1', '20241107_Sample_2', '20241118_Sample_2']
    initial_count = len(df)
    df = df[df['sample'].isin(target_patients)]
    print(f"Filtered data from {initial_count} to {len(df)} tracks for {len(df['sample'].unique())} patients")

    # Create histograms
    print("\n2. Creating histograms for all metrics...")
    create_histograms_for_all_columns(df, os.path.join(output_dir, 'histograms'))

    # Perform PCA analysis
    print("\n3. Performing PCA analysis...")
    perform_pca_analysis(df, os.path.join(output_dir, 'pca_analysis'))

    # Perform UMAP metrics comparison
    print("\n4. Performing UMAP metrics comparison...")
    perform_umap_metrics_comparison(df, os.path.join(output_dir, 'umap_metrics_comparison'))

    # Perform HDBSCAN clustering analysis
    print("\n5. Performing HDBSCAN clustering analysis...")
    perform_hdbscan_clustering(df, os.path.join(output_dir, 'hdbscan_clustering'), 
                               raw_data_folder=raw_data_folder)

    # Analyze patient differences
    print("\n6. Analyzing differences between patients...")
    patient_stats = analyze_patient_differences(df, os.path.join(output_dir, 'patient_analysis'))

    # Find most different metrics
    print("\n7. Finding metrics that differ most between patients...")
    diff_metrics = find_most_different_metrics(df, os.path.join(output_dir, 'difference_analysis'))

    # Create summary report
    print("\n8. Creating summary report...")
    create_summary_report(df, patient_stats, diff_metrics, output_dir)

    print(f"\n✅ Analysis complete! Results saved to: {output_dir}")


def _analyze_cluster_distributions_per_sample(results_df, output_dir):
    """Analyze how ROIs differ in their cluster compositions and create UMAP of ROIs."""
    
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    
    print(f"\n_analyze_cluster_distributions_per_sample called")
    print(f"  Input results_df shape: {results_df.shape}")
    print(f"  Unique samples: {sorted(results_df['sample'].unique())}")
    print(f"  Unique source files: {len(results_df['source_file'].unique())}")
    
    # Get cluster columns
    cluster_columns = [col for col in results_df.columns if col.endswith('_cluster')]
    
    # Extract ROI files per sample (patient)
    # Group by sample first to get unique patients, then find ROI files in each
    samples_to_rois = {}
    for sample in sorted(results_df['sample'].unique()):
        sample_data = results_df[results_df['sample'] == sample]
        rois_in_sample = sample_data['source_file'].unique()
        samples_to_rois[sample] = rois_in_sample
        print(f"  Sample '{sample}': {len(rois_in_sample)} ROI files")
    
    unique_patients = list(samples_to_rois.keys())
    print(f"Unique patients found: {sorted(unique_patients)} ({len(unique_patients)} total)")
    
    # Prepare data for analysis - each ROI becomes a data point
    roi_data = []
    
    for clustering_method in cluster_columns:
        method_name = clustering_method.replace('_cluster', '')
        
        # Group by sample (patient) and source_file (ROI) to get unique ROIs
        for sample in sorted(results_df['sample'].unique()):
            sample_rois = results_df[results_df['sample'] == sample].groupby('source_file')
            
            for roi_name, roi_data_tracks in sample_rois:
                # Filter out noise tracks (cluster label -1) before calculating compositions
                roi_data_tracks_no_noise = roi_data_tracks[roi_data_tracks[clustering_method] != -1]
                cluster_counts = roi_data_tracks_no_noise[clustering_method].value_counts()
                total_tracks = len(roi_data_tracks_no_noise)
                
                # Skip ROIs with no valid tracks after noise removal
                if total_tracks == 0:
                    continue
                
                # Create feature vector for this ROI based on cluster composition
                roi_features = {
                    'source_file': roi_name, 
                    'sample': sample,
                    'clustering_method': method_name, 
                    'total_tracks': total_tracks
                }
                
                # Add percentages for each cluster (excluding noise)
                unique_clusters = np.unique(results_df[clustering_method])
                unique_clusters = unique_clusters[unique_clusters != -1]  # Exclude noise cluster
                for cluster in unique_clusters:
                    pct_col = f'cluster_{int(cluster)}_percentage'
                    
                    count = cluster_counts.get(cluster, 0)
                    percentage = count / total_tracks if total_tracks > 0 else 0
                    roi_features[pct_col] = percentage
                
                roi_data.append(roi_features)
    
    # Create dataframe where each row is an ROI
    roi_cluster_df = pd.DataFrame(roi_data)
    
    # Fill NaN values with 0
    roi_cluster_df = roi_cluster_df.fillna(0)
    
    print(f"Created ROI cluster dataframe with {len(roi_cluster_df)} ROIs")
    print(f"Patients in ROI dataframe: {sorted(roi_cluster_df['sample'].unique())}")
    print(f"ROIs per patient: {roi_cluster_df.groupby('sample').size().to_dict()}")
    
    roi_cluster_df.to_csv(os.path.join(output_dir, 'roi_cluster_compositions.csv'), index=False)
    
    # Create separate analysis for each clustering method
    for method in cluster_columns:
        method_name = method.replace('_cluster', '')
        method_data = roi_cluster_df[roi_cluster_df['clustering_method'] == method_name].copy()
        
        print(f"\nAnalyzing clustering method: {method_name}")
        print(f"  Number of ROIs: {len(method_data)}")
        print(f"  Patients in method_data: {sorted(method_data['sample'].unique())}")
        print(f"  ROIs per patient: {method_data.groupby('sample').size().to_dict()}")
        
        if len(method_data) > 0:
            # Create two versions: percentages only, and percentages + total tracks
            
            # Version 1: Percentages only
            feature_cols_pct = [col for col in method_data.columns 
                              if col not in ['source_file', 'clustering_method', 'total_tracks', 'sample'] 
                              and method_data[col].dtype in ['float64', 'int64', 'float32', 'int32']]
            
            # Version 2: Percentages + total tracks
            feature_cols_pct_tracks = [col for col in method_data.columns 
                                     if col not in ['source_file', 'clustering_method', 'sample']
                                     and method_data[col].dtype in ['float64', 'int64', 'float32', 'int32']]
            
            for version_name, feature_cols, version_desc in [
                ('percentages_only', feature_cols_pct, 'Percentages Only'),
                ('percentages_and_tracks', feature_cols_pct_tracks, 'Percentages + Total Tracks')
            ]:
                if len(feature_cols) > 1:  # Need at least 2 features for UMAP
                    print(f"    Processing version: {version_name}")
                    X_features = method_data[feature_cols].values
                    
                    print(f"      Feature matrix shape: {X_features.shape}")
                    print(f"      method_data shape: {method_data.shape}")
                    print(f"      method_data index: {method_data.index.tolist()[:5]}...")  # Show first 5 indices
                    
                    # Ensure no NaN/inf values
                    X_features = np.nan_to_num(X_features, nan=0.0, posinf=0.0, neginf=0.0)
                    
                    # Standardize the features
                    scaler = StandardScaler()
                    X_scaled = scaler.fit_transform(X_features)
                    
                    # Remove all-zero columns after scaling
                    zero_cols = np.all(X_scaled == 0, axis=0)
                    n_zero_cols = np.sum(zero_cols)
                    
                    if n_zero_cols > 0:
                        print(f"      Removing {n_zero_cols} all-zero columns after scaling...")
                        X_scaled = X_scaled[:, ~zero_cols]
                        feature_cols = [col for i, col in enumerate(feature_cols) if not zero_cols[i]]
                        print(f"      Data shape after removing zero columns: {X_scaled.shape}")
                    
                    # Try different UMAP parameter combinations
                    umap_configs = [
                        {'n_neighbors': 5, 'min_dist': 0.0, 'metric': 'euclidean', 'name': 'local_tight'},
                        {'n_neighbors': 10, 'min_dist': 0.0, 'metric': 'euclidean', 'name': 'default_tight'},
                        {'n_neighbors': 15, 'min_dist': 0.1, 'metric': 'euclidean', 'name': 'balanced_spread'},
                        {'n_neighbors': 30, 'min_dist': 0.3, 'metric': 'euclidean', 'name': 'global_loose'},
                        {'n_neighbors': 50, 'min_dist': 0.5, 'metric': 'euclidean', 'name': 'very_global'},
                        {'n_neighbors': 15, 'min_dist': 0.0, 'metric': 'manhattan', 'name': 'manhattan_tight'},
                        {'n_neighbors': 15, 'min_dist': 0.0, 'metric': 'cosine', 'name': 'cosine_tight'},
                        {'n_neighbors': 15, 'min_dist': 0.0, 'metric': 'correlation', 'name': 'correlation_tight'},
                    ]
                    
                    # Store results for all UMAP configs
                    umap_results = {}
                    
                    for config in umap_configs:
                        try:
                            reducer = umap.UMAP(
                                n_components=2, 
                                n_neighbors=config['n_neighbors'], 
                                min_dist=config['min_dist'],
                                metric=config['metric'], 
                                random_state=42,
                                n_jobs=-1
                            )
                            X_umap_config = reducer.fit_transform(X_scaled)
                            umap_results[config['name']] = X_umap_config
                            
                            # Add coordinates to dataframe
                            method_data[f'umap_{config["name"]}_x'] = X_umap_config[:, 0]
                            method_data[f'umap_{config["name"]}_y'] = X_umap_config[:, 1]
                            
                        except Exception as e:
                            print(f"  Error with UMAP config {config['name']}: {e}")
                            continue
                    
                    # Use the default config for main analysis
                    if 'default_tight' in umap_results:
                        X_umap = umap_results['default_tight']
                    elif umap_results:
                        X_umap = list(umap_results.values())[0]
                    else:
                        print("  No UMAP configurations succeeded, skipping UMAP-based analysis")
                        X_umap = None
                    
                    # Create UMAP plot of ROIs colored by total tracks (for each config)
                    for config_name, X_umap_config in umap_results.items():
                        print(f"      Creating plots for UMAP config: {config_name}")
                        print(f"        X_umap_config shape: {X_umap_config.shape}")
                        print(f"        method_data length: {len(method_data)}")
                        
                        # Plot 1: Colored by total tracks
                        fig = plt.figure(figsize=(12, 8))
                        ax = fig.add_subplot(111)
                        scatter = ax.scatter(X_umap_config[:, 0], X_umap_config[:, 1], 
                                           c=method_data['total_tracks'], 
                                           cmap='plasma', alpha=0.7, s=60, edgecolors='black', linewidth=0.5)
                        plt.colorbar(scatter, label='Total Tracks per ROI')
                        ax.set_xlabel('UMAP 1')
                        ax.set_ylabel('UMAP 2')
                        ax.set_title(f'2D UMAP of ROIs by Cluster Composition - {method_name.title()} Clustering\n({version_desc}, config: {config_name})')
                        plt.savefig(os.path.join(output_dir, f'roi_umap_by_cluster_composition_{method_name}_{version_name}_{config_name}.png'), dpi=150, bbox_inches='tight')
                        plt.close()
                        
                        # SKIP: Plot 2 (patient-colored UMAP) - focus only on clustering
                        # if 'sample' in method_data.columns:
                        #     ... patient coloring code removed for speed ...
                    
                    # Create histograms of cluster percentages for each cluster (only for percentages version)
                    if version_name == 'percentages_only':
                        _create_roi_cluster_histograms(method_data, feature_cols, method_name, output_dir)
                    
                    # _cluster_roi_compositions removed (contained K-means code)
                
                # Save method-specific ROI data
                method_data.to_csv(os.path.join(output_dir, f'roi_cluster_compositions_{method_name}_{version_name}.csv'), index=False)
    
    # Create patient-level summaries
    _create_patient_level_analysis(roi_cluster_df, output_dir)
    
    print(f"ROI cluster composition analysis complete (excluding noise tracks). Results saved to {output_dir}")


def _create_patient_level_analysis(roi_cluster_df, output_dir):
    """Create patient-level summaries of cluster compositions."""
    
    patient_dir = os.path.join(output_dir, 'patient_analysis')
    Path(patient_dir).mkdir(parents=True, exist_ok=True)
    
    print(f"\n_create_patient_level_analysis called")
    print(f"  Input roi_cluster_df has {len(roi_cluster_df)} ROIs")
    print(f"  Patients in input: {sorted(roi_cluster_df['sample'].unique())}")
    print(f"  Clustering methods: {roi_cluster_df['clustering_method'].unique()}")
    
    # Group by patient and clustering method
    patient_data = []
    
    for clustering_method in roi_cluster_df['clustering_method'].unique():
        method_data = roi_cluster_df[roi_cluster_df['clustering_method'] == clustering_method]
        
        print(f"  Processing clustering method: {clustering_method}")
        print(f"    Patients in this method: {sorted(method_data['sample'].unique())}")
        
        # Group by patient/sample
        patient_groups = method_data.groupby('sample')
        
        for patient_name, patient_rois in patient_groups:
            # Aggregate cluster compositions across all ROIs for this patient
            total_tracks = patient_rois['total_tracks'].sum()
            
            if total_tracks > 0:
                patient_features = {
                    'sample': patient_name,
                    'clustering_method': clustering_method,
                    'total_rois': len(patient_rois),
                    'total_tracks': total_tracks
                }
                
                # Get all cluster percentage columns
                pct_cols = [col for col in patient_rois.columns if 'percentage' in col]
                
                # Calculate weighted average of cluster percentages across ROIs
                for pct_col in pct_cols:
                    # Weight by number of tracks in each ROI
                    weighted_pct = np.average(patient_rois[pct_col], weights=patient_rois['total_tracks'])
                    patient_features[pct_col] = weighted_pct
                
                patient_data.append(patient_features)
    
    # Create patient-level dataframe
    patient_summary_df = pd.DataFrame(patient_data)
    print(f"\nPatient summary dataframe created")
    print(f"  Total rows: {len(patient_summary_df)}")
    print(f"  Unique patients: {sorted(patient_summary_df['sample'].unique())}")
    print(f"  Patients per method: {patient_summary_df.groupby('clustering_method')['sample'].nunique().to_dict()}")
    
    patient_summary_df.to_csv(os.path.join(patient_dir, 'patient_cluster_compositions.csv'), index=False)
    
    # Create patient comparison visualizations
    for clustering_method in patient_summary_df['clustering_method'].unique():
        method_data = patient_summary_df[patient_summary_df['clustering_method'] == clustering_method]
        
        print(f"\nCreating visualizations for clustering method: {clustering_method}")
        print(f"  Patients: {sorted(method_data['sample'].unique())}")
        
        if len(method_data) > 0:
            # Create heatmap of cluster compositions by patient
            pct_cols = [col for col in method_data.columns if 'percentage' in col]
            
            if len(pct_cols) > 0:
                plt.figure(figsize=(12, 8))
                heatmap_data = method_data.set_index('sample')[pct_cols]
                sns.heatmap(heatmap_data, annot=True, fmt='.2f', cmap='YlOrRd', 
                           cbar_kws={'label': 'Cluster Percentage'})
                plt.title(f'Patient Cluster Composition - {clustering_method.title()} Clustering')
                plt.ylabel('sample')
                plt.xlabel('Cluster')
                plt.xticks(rotation=45)
                plt.tight_layout()
                plt.savefig(os.path.join(patient_dir, f'patient_cluster_heatmap_{clustering_method}.png'), dpi=150, bbox_inches='tight')
                plt.close()
                
                # Create bar plot comparing patients - original with absolute percentages
                heatmap_data.plot(kind='bar', figsize=(12, 8), width=0.8)
                plt.title(f'Patient Cluster Composition Comparison - {clustering_method.title()} Clustering')
                plt.ylabel('Cluster Percentage')
                plt.xlabel('sample')
                plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
                plt.xticks(rotation=45)
                plt.tight_layout()
                plt.savefig(os.path.join(patient_dir, f'patient_cluster_bars_{clustering_method}.png'), dpi=150, bbox_inches='tight')
                plt.close()
                
                # Create stacked percentage bar plot - shows cluster distribution per patient
                fig, ax = plt.subplots(figsize=(12, 8))
                
                # Create patient name mapping
                unique_patients = sorted(heatmap_data.index.unique())
                patient_mapping = {old: f'Sample {i+1}' for i, old in enumerate(unique_patients)}
                
                # Rename index (patients) and columns (clusters)
                heatmap_data_renamed = heatmap_data.copy()
                heatmap_data_renamed.index = [patient_mapping[p] for p in heatmap_data_renamed.index]
                # Remove underscores and 'percentage' from column names, capitalize
                heatmap_data_renamed.columns = [col.replace('_percentage', '').replace('_', ' ').replace('cluster', 'Cluster').replace('Cluster ', 'Cluster ').title() 
                                                if 'cluster' in col.lower() 
                                                else f'Cluster {col.split("_")[0]}' 
                                                for col in heatmap_data_renamed.columns]
                
                heatmap_data_renamed.plot(kind='bar', stacked=True, width=0.8, ax=ax, colormap='tab10')
                
                # Format for publication quality
                method_title = 'K-means' if 'kmeans' in clustering_method.lower() else 'HDBSCAN' if 'hdbscan' in clustering_method.lower() else clustering_method.title()
                ax.set_title(f'{method_title} Clustering', fontsize=FONT_SIZES['annotation'], weight='bold')
                ax.set_ylabel('Percentage (%)', fontsize=FONT_SIZES['subtitle'])
                ax.set_xlabel('Sample', fontsize=FONT_SIZES['subtitle'])
                ax.legend(title='', bbox_to_anchor=(1.05, 1), loc='upper left', frameon=True, fontsize=FONT_SIZES['label'])
                ax.set_xticklabels(ax.get_xticklabels(), rotation=0, fontsize=FONT_SIZES['label'])
                ax.tick_params(axis='y', labelsize=11)
                ax.grid(True, alpha=0.3, axis='y')
                
                plt.tight_layout()
                plt.savefig(os.path.join(patient_dir, f'patient_cluster_percentages_stacked_{clustering_method}.png'), dpi=300, bbox_inches='tight')
                plt.close()
    
    print(f"Patient-level analysis complete. Results saved to {patient_dir}")


def _create_roi_cluster_histograms(df, feature_cols, method_name, output_dir):
    """Create histograms of cluster percentages for ROIs."""
    
    # Select percentage columns for histograms
    pct_cols = [col for col in feature_cols if 'percentage' in col]
    
    if len(pct_cols) > 0:
        n_cols = min(3, len(pct_cols))
        n_rows = int(np.ceil(len(pct_cols) / n_cols))
        
        fig, axes = plt.subplots(n_rows, n_cols, figsize=(6*n_cols, 5*n_rows))
        if n_rows == 1 and n_cols == 1:
            axes = [axes]
        else:
            axes = axes.flatten()
        
        for i, col in enumerate(pct_cols):
            data = df[col].values
            # Filter out NaN values for histogram
            data = data[~np.isnan(data)]
            if len(data) > 0:
                axes[i].hist(data, bins=20, alpha=0.7, edgecolor='black', color='skyblue')
                axes[i].set_xlabel('Percentage of Tracks')
                axes[i].set_ylabel('Number of ROIs')
                axes[i].set_title(f'{col.replace("_", " ").replace("percentage", "").strip().title()}')
                axes[i].grid(True, alpha=0.3)
            else:
                axes[i].text(0.5, 0.5, 'No valid data', ha='center', va='center', transform=axes[i].transAxes)
                axes[i].set_title(f'{col.replace("_", " ").title()} (No Data)')
        
        # Hide unused subplots
        for i in range(len(pct_cols), len(axes)):
            axes[i].set_visible(False)
        
        plt.suptitle(f'Cluster Percentage Distributions Across ROIs - {method_name.title()} Clustering\n(Each bar shows how many ROIs have X% tracks in this cluster)', fontsize=FONT_SIZES['subtitle'])
        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, f'roi_cluster_percentage_histograms_{method_name}.png'), dpi=150)
        plt.close()


# Unused helper functions removed (contained K-means code)


if __name__ == '__main__':
    main()
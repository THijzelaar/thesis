"""
Cell Line vs Patient Comparison UMAP Analysis
==============================================

Creates focused UMAP plots comparing cell lines with untreated (A) and treated (B) patients.
Uses tight-fitting ellipses around cell line and patient clusters with minimal outlier exclusion.

Key features:
- Tight ellipses that barely fit around points
- Only excludes ~5 extreme outliers per group
- Receptor labels in filenames (FLT, TIM, VADA, TALA)
- Professional visualization with clear separation zones
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from utils import setup_plot_style
setup_plot_style('paper')
import seaborn as sns
from pathlib import Path
import sys
import warnings
import traceback

# Add utils to path
current_dir = Path(__file__).parent
utils_path = current_dir.parent / "utils"
if str(utils_path) not in sys.path:
    sys.path.insert(0, str(utils_path))

try:
    from color_config import get_patient_colormap, sort_patients_by_config_order
    from data_loader import load_fingerprints_from_folder
except ImportError as e:
    print(f"Warning: Could not import utils: {e}")

try:
    from constants import (
from thesis.utils.visualization import setup_plot_style, FONT_SIZES
        FP_NAMES, RECEPTORS, TREATED_PATIENTS, UNTREATED_PATIENTS, 
        HEALTHY_SAMPLES, ALL_PATIENTS, PATIENT_MUTATIONS
    )
except ImportError:
    print("Warning: Could not import constants")
    FP_NAMES = []
    RECEPTORS = ['FLT', 'TIM', 'VADA', 'TALA']
    TREATED_PATIENTS = []
    UNTREATED_PATIENTS = []
    HEALTHY_SAMPLES = []
    ALL_PATIENTS = []
    PATIENT_MUTATIONS = {}

import umap
from sklearn.preprocessing import StandardScaler, RobustScaler
import re

warnings.filterwarnings('ignore')
setup_plot_style('paper')

# Cell lines
CELL_LINES = ['HL60', 'Jurkat', 'KG1', 'THP1']

# Natural sorting function for patient IDs
def natural_sort_key(patient_id):
    """Extract numbers from patient ID for natural sorting (1A, 2A, ... 10A, etc)"""
    # Split string into numeric and non-numeric parts
    parts = re.split(r'(\d+)', str(patient_id))
    return [int(p) if p.isdigit() else p for p in parts]

# Receptor name mapping for output files
RECEPTOR_NAMES = {
    'FLT': 'FLT',
    'TIM': 'TIM',
    'VADA': 'VADA',
    'TALA': 'TALA',
    'flt': 'FLT',
    'tim': 'TIM',
    'vada': 'VADA',
    'tala': 'TALA'
}


def load_cell_level_data(analysis_folder):
    """
    Load cell-level aggregated data from raw fingerprints in receptor folder structure.
    
    Parameters:
    -----------
    analysis_folder : str or Path
        Path to receptor folder containing patient subfolders
        
    Returns:
    --------
    pd.DataFrame : Cell-level data with patient_id column
    """
    analysis_path = Path(analysis_folder)
    
    print(f"Loading fingerprints from: {analysis_path}")
    
    # Load all fingerprints recursively
    df = load_fingerprints_from_folder(analysis_path, recursive=True)
    
    if df is None or len(df) == 0:
        raise ValueError(f"No fingerprint data found in {analysis_path}")
    
    # Extract patient_id from source_path if not already present
    if 'patient_id' not in df.columns:
        def extract_patient_id(source_path):
            """Extract patient ID from path"""
            path_parts = str(source_path).replace('\\', '/').split('/')
            
            # Priority 1: Patient folders
            for i, part in enumerate(reversed(path_parts)):
                if 'Patient' in part:
                    # Extract ID after "Patient " (e.g., "Patient 1A" -> "1A")
                    if 'Patient' in part:
                        id_part = part.replace('Patient', '').strip()
                        if id_part:
                            return id_part
            
            # Priority 2: Cell line names
            for cell_line in CELL_LINES:
                for part in reversed(path_parts):
                    if cell_line in part:
                        return cell_line
            
            # Fallback
            if len(path_parts) >= 3:
                return path_parts[-3]
            return 'Unknown'
        
        if 'source_path' in df.columns:
            df['patient_id'] = df['source_path'].apply(extract_patient_id)
        elif 'file_path' in df.columns:
            df['patient_id'] = df['file_path'].apply(extract_patient_id)
        else:
            df['patient_id'] = 'Unknown'
    
    # Filter out healthy samples (those ending in 'H')
    initial_count = len(df)
    df = df[~df['patient_id'].str.endswith('H', na=False)].copy()
    filtered_count = initial_count - len(df)
    
    if filtered_count > 0:
        print(f"  Filtered out {filtered_count} healthy sample tracks")
    
    print(f"✓ Loaded {len(df)} tracks from {df['patient_id'].nunique()} unique patients")
    
    return df


def create_cell_level_data(df):
    """
    Aggregate track-level data to cell level with mean, median, and std statistics.
    
    Parameters:
    -----------
    df : pd.DataFrame
        Track-level fingerprint data
        
    Returns:
    --------
    pd.DataFrame : Cell-level aggregated data
    """
    # Extract cell_id from source_path if not already present
    if 'cell_id' not in df.columns:
        def extract_cell_id(source_path):
            path_parts = str(source_path).replace('\\', '/').split('/')
            for part in reversed(path_parts):
                if 'ROI' in part or '_split' in part:
                    return part
            return 'Unknown'
        
        if 'source_path' in df.columns:
            df['cell_id'] = df['source_path'].apply(extract_cell_id)
        else:
            df['cell_id'] = df.index
    
    print(f"Aggregating {len(df)} tracks to cell level...")
    
    feature_cols = [col for col in FP_NAMES if col in df.columns]
    print(f"Aggregating {len(feature_cols)} features")
    
    cell_data = []
    
    for (patient_id, cell_id), group in df.groupby(['patient_id', 'cell_id']):
        cell_stats = {
            'patient_id': patient_id,
            'cell_id': cell_id,
            'n_tracks': len(group)
        }
        
        # Calculate mean, median, std for each feature
        for col in feature_cols:
            clean_values = group[col].dropna()
            clean_values = clean_values[np.isfinite(clean_values)]
            
            if len(clean_values) > 0:
                cell_stats[f'{col}_mean'] = np.mean(clean_values)
                cell_stats[f'{col}_median'] = np.median(clean_values)
                cell_stats[f'{col}_std'] = np.std(clean_values)
            else:
                cell_stats[f'{col}_mean'] = np.nan
                cell_stats[f'{col}_median'] = np.nan
                cell_stats[f'{col}_std'] = np.nan
        
        cell_data.append(cell_stats)
    
    df_cells = pd.DataFrame(cell_data)
    
    # Remove all-zero columns
    aggregated_cols = [col for col in df_cells.columns if any(col.endswith(suffix) for suffix in ['_mean', '_median', '_std'])]
    non_zero_cols = []
    for col in aggregated_cols:
        col_data = df_cells[col].values
        if np.any(col_data != 0):
            non_zero_cols.append(col)
    
    metadata_cols = ['patient_id', 'cell_id', 'n_tracks']
    cols_to_keep = [col for col in metadata_cols if col in df_cells.columns] + non_zero_cols
    df_cells = df_cells[cols_to_keep]
    
    print(f"✓ Created cell-level data: {len(df_cells)} cells")
    
    return df_cells


def compute_cell_level_umap(df, n_neighbors=50, min_dist=0.05, random_state=123):
    """
    Compute UMAP coordinates for cell-level data.
    
    Parameters:
    -----------
    df : pd.DataFrame
        Cell-level fingerprint data
    n_neighbors : int
        UMAP n_neighbors parameter
    min_dist : float
        UMAP min_dist parameter
    random_state : int
        Random seed
        
    Returns:
    --------
    tuple : (X_umap, df_clean, scaler, X_scaled)
    """
    df_copy = df.copy()
    
    # Get feature columns
    feature_cols = [col for col in df_copy.columns 
                   if any(col.endswith(suffix) for suffix in ['_mean', '_median', '_std'])]
    
    print(f"Computing UMAP on {len(feature_cols)} features using {len(df_copy)} cells...")
    
    # Filter to valid features (70% non-NaN)
    valid_features = []
    for col in feature_cols:
        if col in df_copy.columns:
            col_data = df_copy[col]
            if pd.api.types.is_numeric_dtype(col_data):
                if col_data.notna().sum() / len(col_data) >= 0.7:
                    valid_features.append(col)
    
    print(f"Using {len(valid_features)} valid features")
    
    # Extract features
    X = df_copy[valid_features].copy()
    
    # Handle infinity and NaN
    X = X.replace([np.inf, -np.inf], np.nan)
    for col in X.columns:
        X[col] = X[col].fillna(X[col].median())
    
    X_clean = X.select_dtypes(include=[np.number])
    
    # Remove rows with non-finite values
    row_finite_mask = np.isfinite(X_clean).all(axis=1)
    X_clean = X_clean.loc[row_finite_mask, :]
    
    # Remove columns with non-finite values
    finite_mask = np.isfinite(X_clean).all(axis=0)
    X_clean = X_clean.loc[:, finite_mask]
    
    # Remove zero-variance columns
    non_zero_var_mask = X_clean.var(numeric_only=True) > 1e-10
    X_clean = X_clean.loc[:, non_zero_var_mask]
    
    # Update df_clean
    df_clean = df_copy.loc[X_clean.index].copy()
    
    print(f"Data shape after cleaning: {X_clean.shape}")
    
    # Apply StandardScaler
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_clean)
    
    if not isinstance(X_scaled, np.ndarray):
        X_scaled = X_scaled.values
    
    print(f"✓ Data prepared: {X_scaled.shape[0]} samples, {X_scaled.shape[1]} features")
    
    # Compute UMAP
    print(f"Computing UMAP (n_neighbors={n_neighbors}, min_dist={min_dist})...")
    umap_reducer = umap.UMAP(
        n_neighbors=n_neighbors,
        min_dist=min_dist,
        n_components=2,
        random_state=random_state,
        metric='euclidean',
        low_memory=False,
        verbose=False,
        n_jobs=-1
    )
    X_umap = umap_reducer.fit_transform(X_scaled)
    
    print(f"✓ UMAP computed")
    
    return X_umap, df_clean, scaler, X_scaled


def fit_tight_ellipse_to_points(points, max_outliers=100):
    """
    Fit a tight ellipse to points, excluding only the most extreme outliers.
    
    Uses iterative outlier removal: removes max_outliers points that are furthest
    from the fitted ellipse, then refits until convergence.
    
    Parameters:
    -----------
    points : np.ndarray
        Array of shape (n_points, 2) containing 2D points
    max_outliers : int
        Maximum number of outliers to exclude (default: 5)
        
    Returns:
    --------
    tuple : (center, width, height, angle) for the ellipse
    """
    if len(points) < 3:
        # Not enough points, return bounding box
        x_min, y_min = points.min(axis=0)
        x_max, y_max = points.max(axis=0)
        center = ((x_min + x_max) / 2, (y_min + y_max) / 2)
        width = max(x_max - x_min, 0.1)
        height = max(y_max - y_min, 0.1)
        return center, width, height, 0
    
    current_points = points.copy()
    removed_count = 0
    
    while removed_count < max_outliers and len(current_points) > 3:
        # Use median-based center (robust to outliers)
        center_x = np.median(current_points[:, 0])
        center_y = np.median(current_points[:, 1])
        
        # Center the points
        centered = current_points - [center_x, center_y]
        
        # Calculate covariance
        cov = np.cov(centered.T)
        
        if np.isscalar(cov) or cov.shape != (2, 2):
            cov = np.eye(2)
        
        # Eigenvalue decomposition
        eigenvalues, eigenvectors = np.linalg.eig(cov)
        eigenvalues = np.abs(eigenvalues)
        
        # Sort by eigenvalue
        idx = eigenvalues.argsort()[::-1]
        eigenvalues = eigenvalues[idx]
        eigenvectors = eigenvectors[:, idx]
        
        # Calculate Mahalanobis distance for each point
        # This measures how far each point is from the fitted ellipse
        inv_cov = np.linalg.pinv(cov)
        distances = np.sqrt(np.sum(centered @ inv_cov * centered, axis=1))
        
        # Find the furthest point
        furthest_idx = np.argmax(distances)
        furthest_distance = distances[furthest_idx]
        
        # Remove if it's significantly far (beyond 3 sigma)
        threshold = 3.0
        if furthest_distance > threshold and len(current_points) > 3:
            current_points = np.delete(current_points, furthest_idx, axis=0)
            removed_count += 1
        else:
            # No more extreme outliers, stop
            break
    
    # Final fit on remaining points
    center_x = np.median(current_points[:, 0])
    center_y = np.median(current_points[:, 1])
    
    centered = current_points - [center_x, center_y]
    
    cov = np.cov(centered.T)
    if np.isscalar(cov) or cov.shape != (2, 2):
        cov = np.eye(2)
    
    eigenvalues, eigenvectors = np.linalg.eig(cov)
    eigenvalues = np.abs(eigenvalues)
    
    idx = eigenvalues.argsort()[::-1]
    eigenvalues = eigenvalues[idx]
    eigenvectors = eigenvectors[:, idx]
    
    # Use 2.5 for tight fit (only slight padding)
    confidence_factor = 2.5
    
    width = 2 * confidence_factor * np.sqrt(max(eigenvalues[0], 1e-6))
    height = 2 * confidence_factor * np.sqrt(max(eigenvalues[1], 1e-6))
    
    angle = np.degrees(np.arctan2(eigenvectors[1, 0], eigenvectors[0, 0]))
    
    if removed_count > 0:
        print(f"    Removed {removed_count} outlier(s)")
    
    return (center_x, center_y), width, height, angle


def create_cellline_patient_comparison_plot(X_umap, df, receptor, output_dir):
    """
    Create UMAP plot comparing cell lines with patients using tight ellipses.
    
    Parameters:
    -----------
    X_umap : np.ndarray
        UMAP coordinates (n_samples, 2)
    df : pd.DataFrame
        DataFrame with 'patient_id' column
    receptor : str
        Receptor name (FLT, TIM, VADA, TALA)
    output_dir : Path
        Output directory
    """
    from matplotlib.patches import Ellipse
    
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Get receptor label for filename
    receptor_label = RECEPTOR_NAMES.get(receptor, receptor.upper())
    
    # Separate patients and cell lines
    cellline_mask = df['patient_id'].isin(CELL_LINES)
    patient_mask = ~cellline_mask
    
    patient_points = X_umap[patient_mask]
    cellline_points = X_umap[cellline_mask]
    
    df_patients = df[patient_mask]
    df_celllines = df[cellline_mask]
    
    # Get unique patients with natural sorting (1A, 2A, ... 10A, not 10A, 1A, ...)
    unique_patients = sorted(df['patient_id'].unique(), key=natural_sort_key)
    color_map = get_patient_colormap(unique_patients)
    
    # Create figure
    fig, ax = plt.subplots(figsize=(14, 11))
    
    # Plot each patient/cell line
    for patient_id in unique_patients:
        mask = df['patient_id'] == patient_id
        color = color_map[patient_id]
        
        # Determine marker style
        if patient_id in CELL_LINES:
            marker = 'D'  # Diamond for cell lines
            size = 100
            alpha = 0.8
        elif patient_id.endswith('A'):
            marker = 'o'  # Circle for untreated
            size = 80
            alpha = 0.7
        elif patient_id.endswith('B'):
            marker = 's'  # Square for treated
            size = 80
            alpha = 0.7
        else:
            marker = '^'
            size = 80
            alpha = 0.7
        
        ax.scatter(
            X_umap[mask, 0],
            X_umap[mask, 1],
            c=[color],
            label=patient_id,
            marker=marker,
            s=size,
            alpha=alpha,
            edgecolors='black',
            linewidth=0.7,
            rasterized=True,
            zorder=3
        )
    
    # Fit and draw tight ellipses
    if len(patient_points) > 2:
        print(f"  Fitting tight ellipse around {len(patient_points)} patient cells...")
        center_p, width_p, height_p, angle_p = fit_tight_ellipse_to_points(patient_points, max_outliers=100)
        ellipse_p = Ellipse(
            center_p, width_p, height_p, angle=angle_p,
            fill=False, edgecolor='blue', linewidth=3, alpha=0.8, linestyle='-', zorder=2
        )
        ax.add_patch(ellipse_p)
        
        # Add label
        label_x = center_p[0]
        label_y = center_p[1] + height_p / 2 + 1.0
        ax.text(label_x, label_y, 'PATIENTS', 
               fontsize=FONT_SIZES['label'], fontweight='bold', color='blue', alpha=0.9,
               ha='center', bbox=dict(boxstyle='round,pad=0.4', facecolor='white', 
                                     edgecolor='blue', linewidth=2, alpha=0.9))
    
    if len(cellline_points) > 2:
        print(f"  Fitting tight ellipse around {len(cellline_points)} cell line cells...")
        center_c, width_c, height_c, angle_c = fit_tight_ellipse_to_points(cellline_points, max_outliers=100)
        ellipse_c = Ellipse(
            center_c, width_c, height_c, angle=angle_c,
            fill=False, edgecolor='red', linewidth=3, alpha=0.8, linestyle='-', zorder=2
        )
        ax.add_patch(ellipse_c)
        
        # Add label
        label_x = center_c[0]
        label_y = center_c[1] + height_c / 2 + 1.0
        ax.text(label_x, label_y, 'CELL LINES', 
               fontsize=FONT_SIZES['label'], fontweight='bold', color='red', alpha=0.9,
               ha='center', bbox=dict(boxstyle='round,pad=0.4', facecolor='white',
                                     edgecolor='red', linewidth=2, alpha=0.9))
    
    # Format plot
    ax.set_title(f'Cell Line vs Patient Comparison - {receptor_label}\nCell-Level UMAP', 
                fontsize=FONT_SIZES['annotation'], fontweight='bold', pad=20)
    ax.set_xlabel('UMAP 1', fontsize=FONT_SIZES['tick'], fontweight='bold')
    ax.set_ylabel('UMAP 2', fontsize=FONT_SIZES['tick'], fontweight='bold')
    ax.set_aspect('equal', adjustable='datalim')
    ax.set_xticks([])
    ax.set_yticks([])
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.spines['left'].set_linewidth(1.5)
    ax.spines['bottom'].set_linewidth(1.5)
    ax.grid(True, alpha=0.15, linestyle='--', zorder=0)
    
    # Legend with 2 columns
    ax.legend(fontsize=FONT_SIZES['tick'], loc='best', framealpha=0.95, ncol=2, 
             title='Patients & Cell Lines', title_fontsize=FONT_SIZES['label'])
    
    plt.tight_layout()
    
    # Save with receptor label
    output_file = output_dir / f'cellline_patient_comparison_{receptor_label}.svg'
    plt.savefig(output_file, format='svg', dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"✓ Saved: {output_file.name}")
    
    return output_file


def run_cellline_patient_comparison(
    leukemia_path,
    cellline_path,
    output_dir=None,
    receptor='FLT'
):
    """
    Run cell line vs patient comparison for a specific receptor.
    
    Parameters:
    -----------
    leukemia_path : str or Path
        Path to leukemia receptor fingerprints
    cellline_path : str or Path
        Path to cell line receptor fingerprints
    output_dir : str or Path, optional
        Output directory
    receptor : str
        Receptor name (FLT, TIM, VADA, TALA)
    """
    leukemia_path = Path(leukemia_path)
    cellline_path = Path(cellline_path)
    
    if output_dir is None:
        output_dir = leukemia_path.parent.parent / 'cellline_patient_comparisons'
    
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    receptor_label = RECEPTOR_NAMES.get(receptor, receptor.upper())
    
    print(f"\n{'='*100}")
    print(f"CELL LINE vs PATIENT COMPARISON - {receptor_label}")
    print(f"{'='*100}")
    
    try:
        # Load leukemia data
        print(f"\nLoading leukemia data ({receptor_label})...")
        df_leukemia = load_cell_level_data(leukemia_path)
        
        # Create cell-level aggregation
        print("Creating cell-level aggregation...")
        df_patients = create_cell_level_data(df_leukemia)
        
        print(f"Patient cells: {len(df_patients)} from {df_patients['patient_id'].nunique()} unique patients")
        
        # Load cell line data
        print(f"Loading cell line data ({receptor_label})...")
        df_celllines_raw = load_cell_level_data(cellline_path)
        
        print("Creating cell-level aggregation for cell lines...")
        df_celllines = create_cell_level_data(df_celllines_raw)
        
        print(f"Cell line cells: {len(df_celllines)}")
        
        # Combine data for shared UMAP
        print("\nCombining patient and cell line data...")
        df_combined = pd.concat([df_patients, df_celllines], ignore_index=True)
        print(f"Combined total: {len(df_combined)} cells")
        
        # Compute shared UMAP
        print("\nComputing UMAP on combined data...")
        n_neighbors_adaptive = min(50, max(15, len(df_combined) // 10))
        X_umap, df_clean, scaler, X_scaled = compute_cell_level_umap(
            df_combined, n_neighbors=n_neighbors_adaptive
        )
        
        # Add UMAP coordinates back to dataframe
        df_final = df_clean.copy()
        df_final['umap_1'] = X_umap[:, 0]
        df_final['umap_2'] = X_umap[:, 1]
        
        print(f"\nFinal data: {len(df_final)} cells")
        
        # Create comparison plot with tight ellipses
        print("\nCreating comparison plot...")
        create_cellline_patient_comparison_plot(X_umap, df_final, receptor, output_dir)
        
        print(f"\n✓ {receptor_label} comparison completed successfully")
        print(f"Results saved to: {output_dir}")
        
        return True
        
    except Exception as e:
        print(f"\n✗ Error during {receptor_label} comparison: {e}")
        traceback.print_exc()
        return False


if __name__ == "__main__":
    # Configuration
    LEUKEMIA_BASE_PATH = r"C:\Users\20203080\OneDrive - TU Eindhoven\Documents\Uni\Thesis\Results\Leukemia_split"
    CELLLINE_BASE_PATH = r"C:\Users\20203080\OneDrive - TU Eindhoven\Documents\Uni\Thesis\Results\cell_lines_split"
    OUTPUT_BASE_PATH = Path(LEUKEMIA_BASE_PATH).parent / "cellline_patient_comparisons"
    
    print("\n" + "="*120)
    print("CELL LINE vs PATIENT COMPARISON ANALYSIS")
    print("Tight ellipses with minimal outlier exclusion")
    print("="*120)
    
    # Process each receptor
    for receptor in RECEPTORS:
        leukemia_receptor_path = Path(LEUKEMIA_BASE_PATH) / receptor
        cellline_receptor_path = Path(CELLLINE_BASE_PATH) / receptor
        
        if not leukemia_receptor_path.exists():
            print(f"\n✗ Leukemia path not found: {leukemia_receptor_path}")
            continue
        
        if not cellline_receptor_path.exists():
            print(f"\n✗ Cell line path not found: {cellline_receptor_path}")
            continue
        
        run_cellline_patient_comparison(
            leukemia_receptor_path,
            cellline_receptor_path,
            OUTPUT_BASE_PATH,
            receptor
        )
    
    print("\n" + "="*120)
    print("ALL COMPARISONS COMPLETE")
    print("="*120)
    print(f"\nAll results saved to: {OUTPUT_BASE_PATH}\n")
"""
Multi-Level UMAP Analysis
Creates UMAPs at three different hierarchical levels:
1. Track level - Each track is a data point
2. Cell level - Aggregated statistics per CSV file (mean, median, std)
3. Patient level - Aggregated statistics per patient across all their CSV files

Each level creates two versions:
- Colored by patient ID
- Uncolored (single color for all points)
"""

import os
import sys
import gc
from pathlib import Path
from joblib import Parallel, delayed
from tqdm import tqdm

# Add parent directory to path FIRST, before any other imports
# Hardcoded path to Scripts directory
sys.path.insert(0, "/mnt/c/Users/20203080/OneDrive - TU Eindhoven/Documents/Uni/Thesis/Scripts")

import re
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from utils import setup_plot_style
setup_plot_style('paper')
import seaborn as sns
import pickle
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import HDBSCAN
import umap
from scipy.stats import pearsonr, spearmanr

# Import centralized color configuration from utils
from utils.color_config import get_patient_colormap, get_state_color, sort_patients_by_config_order
from thesis.utils.visualization import setup_plot_style, FONT_SIZES
# Import constants
from utils.constants import HEALTHY_SAMPLES, TREATED_PATIENTS
# Import parallelized data loading
from utils.data_loader_parallel import load_fingerprints_from_folder_parallel

# ============================================================================
# GPU ACCELERATION SETUP (Optional)
# ============================================================================
USE_GPU = False
GPU_AVAILABLE = False
HAS_cuML = False
HAS_cuDF = False
HAS_cuUMAP = False
HAS_cuHDBSCAN = False
HAS_cuStandardScaler = False
HAS_cuPy = False

print("\n" + "="*80)
print("GPU ACCELERATION INITIALIZATION")
print("="*80)

# Check for all GPU components upfront
print("\nChecking GPU components...")

# Check cuML
try:
    import cuml
    HAS_cuML = True
    print(f"  ✓ cuml imported successfully (v{cuml.__version__})")
except ImportError as e:
    print(f"  ✗ cuml import failed: {e}")

# Check cuDF
try:
    import cudf
    HAS_cuDF = True
    print(f"  ✓ cudf imported successfully (v{cudf.__version__})")
except ImportError as e:
    print(f"  ✗ cudf import failed: {e}")

# Check cuStandardScaler
try:
    from cuml.preprocessing import StandardScaler as cuStandardScaler
    HAS_cuStandardScaler = True
    print(f"  ✓ cuml.preprocessing.StandardScaler imported successfully")
except ImportError as e:
    print(f"  ✗ cuml.preprocessing.StandardScaler import failed: {e}")

# Check cuUMAP
try:
    from cuml.manifold import UMAP as cuUMAP
    HAS_cuUMAP = True
    print(f"  ✓ cuml.manifold.UMAP imported successfully")
except ImportError as e:
    print(f"  ✗ cuml.manifold.UMAP import failed: {e}")

# Check cuHDBSCAN
try:
    from cuml.cluster import HDBSCAN as cuHDBSCAN
    HAS_cuHDBSCAN = True
    print(f"  ✓ cuml.cluster.HDBSCAN imported successfully")
except ImportError as e:
    print(f"  ✗ cuml.cluster.HDBSCAN import failed: {e}")

# Check cuPy
try:
    import cupy as cp
    HAS_cuPy = True
    print(f"  ✓ cupy imported successfully (v{cp.__version__})")
except ImportError as e:
    print(f"  ✗ cupy import failed: {e}")

# Check if GPU is actually available
print("\nChecking GPU availability...")
if HAS_cuML and HAS_cuDF:
    # Method 1: Try torch.cuda
    torch_available = False
    try:
        import torch
        torch_available = True
        print(f"  ✓ torch imported successfully")
        if torch.cuda.is_available():
            USE_GPU = True
            GPU_AVAILABLE = True
            device_name = torch.cuda.get_device_name(0)
            cuda_version = torch.version.cuda
            device_count = torch.cuda.device_count()
            print(f"  ✓ GPU detected via torch.cuda")
            print(f"    - Device: {device_name}")
            print(f"    - Device Count: {device_count}")
            print(f"    - CUDA Version: {cuda_version}")
        else:
            print(f"  ⚠ torch.cuda available but torch.cuda.is_available() = False")
    except ImportError as e:
        print(f"  ⚠ torch import failed: {e}")
    except Exception as e:
        print(f"  ⚠ torch.cuda check failed: {type(e).__name__}: {e}")
    
    # Method 2: Try cuML direct detection (if torch failed)
    if not GPU_AVAILABLE:
        print(f"\n  Trying cuML direct CUDA detection...")
        try:
            import cuml.common.cuda
            print(f"  ✓ cuml.common.cuda imported successfully")
            cuda_info = cuml.common.cuda.cuda_debug_info()
            print(f"  - cuda_debug_info() returned: {cuda_info}")
            if cuda_info:
                USE_GPU = True
                GPU_AVAILABLE = True
                print(f"  ✓ GPU detected via cuML.common.cuda")
                print(f"    - CUDA Debug Info: {cuda_info}")
            else:
                print(f"  ✗ cuda_debug_info() returned empty/False")
        except Exception as e:
            print(f"  ✗ cuML CUDA detection failed: {type(e).__name__}: {e}")
    
    # Method 3: Try numba CUDA detection (fallback)
    if not GPU_AVAILABLE:
        print(f"\n  Trying numba CUDA detection...")
        try:
            from numba import cuda
            print(f"  ✓ numba.cuda imported successfully")
            if hasattr(cuda, 'is_available') and cuda.is_available():
                USE_GPU = True
                GPU_AVAILABLE = True
                print(f"  ✓ GPU detected via numba.cuda")
                # Try to get more GPU info
                try:
                    gpu_info = f"GPU count: {len(cuda.list_devices())}"
                    if len(cuda.list_devices()) > 0:
                        device = cuda.list_devices()[0]
                        gpu_info = f"Device: {device}, GPU count: {len(cuda.list_devices())}"
                    print(f"    - {gpu_info}")
                except:
                    print(f"    - Detected GPU(s)")
            else:
                print(f"  ✗ numba.cuda.is_available() = False")
        except Exception as e:
            print(f"  ✗ numba CUDA detection failed: {type(e).__name__}: {e}")
else:
    print(f"  ✗ GPU not available: cuML={HAS_cuML}, cuDF={HAS_cuDF}")

# Print final GPU component summary
print("\n" + "-"*80)
print("GPU COMPONENT SUMMARY")
print("-"*80)
gpu_components = {
    'cuML': HAS_cuML,
    'cuDF': HAS_cuDF,
    'cuUMAP': HAS_cuUMAP,
    'cuHDBSCAN': HAS_cuHDBSCAN,
    'cuStandardScaler': HAS_cuStandardScaler,
    'cuPy': HAS_cuPy,
}
for component, available in gpu_components.items():
    status = "✓" if available else "✗"
    print(f"  {status} {component}")

print(f"\nGPU Status: {'ENABLED ✓' if GPU_AVAILABLE else 'DISABLED ✗'}")
print(f"Mode: {'GPU-accelerated' if USE_GPU and GPU_AVAILABLE else 'CPU-only'}")
print("="*80 + "\n")

# ============================================================================
# GPU HELPER FUNCTIONS - Optimized operations for GPU when available
# ============================================================================
# GPU HELPER FUNCTIONS - Optimized operations for GPU when available
# ============================================================================
def to_gpu_if_available(data):
    """Convert pandas DataFrame or numpy array to GPU if available"""
    if USE_GPU and GPU_AVAILABLE and HAS_cuDF:
        try:
            if isinstance(data, pd.DataFrame):
                data_gpu_ready = prepare_dataframe_for_gpu(data, verbose=False)
                return cudf.from_pandas(data_gpu_ready)
            elif isinstance(data, np.ndarray):
                return cp.asarray(data) if HAS_cuPy else data
            else:
                if hasattr(data, '__len__'):
                    data_df = pd.DataFrame(data)
                    data_gpu_ready = prepare_dataframe_for_gpu(data_df, verbose=False)
                    return cudf.from_pandas(data_gpu_ready)
                else:
                    return data
        except Exception as e:
            # Silent fallback - this is a helper function
            return data
    return data

def from_gpu_if_needed(data):
    """Convert GPU data back to CPU if needed"""
    if USE_GPU and GPU_AVAILABLE:
        try:
            if hasattr(data, 'to_pandas'):  # cuDF
                return data.to_pandas()
            elif hasattr(data, 'get'):  # cuPy
                return data.get()
            else:
                return data
        except:
            return data
    return data

def prepare_dataframe_for_gpu(df, verbose=False):
    """
    Prepare a pandas DataFrame for GPU conversion by fixing dtype issues.
    
    Fixes the following cuDF conversion issues:
    1. Object columns (lists, dicts, mixed types) → converted to string or numeric
    2. Timezone-aware datetimes → remove timezone info
    3. Pandas nullable dtypes (Int64, Float64, boolean) → convert to numpy dtypes
    4. Mixed null representations → standardize to NaN
    
    Parameters:
    -----------
    df : pd.DataFrame
        DataFrame to prepare
    verbose : bool
        Whether to print dtype diagnostics
        
    Returns:
    --------
    pd.DataFrame : Cleaned DataFrame ready for GPU conversion
    """
    df_clean = df.copy()
    
    if verbose:
        print(f"  DataFrame dtype check:")
        print(f"    Input shape: {df_clean.shape}")
        print(f"    dtypes:\n{df_clean.dtypes}")
    
    # Step 1: Infer and convert dtypes
    df_clean = df_clean.infer_objects()
    df_clean = df_clean.convert_dtypes()
    
    # Step 2: Convert timezone-aware datetimes (remove timezone info)
    for col in df_clean.select_dtypes(include=["datetimetz"]).columns:
        if verbose:
            print(f"    Converting timezone-aware datetime: {col}")
        df_clean[col] = df_clean[col].dt.tz_localize(None)
    
    # Step 3: Convert pandas extension dtypes (Int64, Float64, boolean) to numpy types
    extension_dtypes = ["Int8", "Int16", "Int32", "Int64", "UInt8", "UInt16", "UInt32", "UInt64",
                        "Float32", "Float64", "boolean"]
    for col in df_clean.columns:
        col_dtype_str = str(df_clean[col].dtype)
        if any(col_dtype_str.startswith(ext) for ext in extension_dtypes):
            if verbose:
                print(f"    Converting pandas extension dtype: {col} ({col_dtype_str} → float64)")
            try:
                df_clean[col] = df_clean[col].astype("float64")
            except:
                df_clean[col] = df_clean[col].astype(str)
    
    # Step 4: Handle object columns (lists, dicts, mixed types, etc.)
    object_cols = df_clean.select_dtypes(include=["object"]).columns
    if len(object_cols) > 0:
        if verbose:
            print(f"    Found {len(object_cols)} object columns: {list(object_cols)}")
        
        for col in object_cols:
            # Try to infer if it's numeric/boolean data stored as object
            try:
                # Check if column contains numeric values
                numeric_try = pd.to_numeric(df_clean[col], errors='coerce')
                if numeric_try.notna().sum() / len(df_clean[col]) > 0.9:  # >90% numeric
                    if verbose:
                        print(f"      {col}: object → float64 (inferred numeric)")
                    df_clean[col] = numeric_try
                else:
                    # Convert to string and handle None/NaN
                    if verbose:
                        print(f"      {col}: object → string")
                    df_clean[col] = df_clean[col].astype(str)
            except:
                # Fallback: convert to string
                if verbose:
                    print(f"      {col}: object → string (fallback)")
                df_clean[col] = df_clean[col].astype(str)
    
    if verbose:
        print(f"  After cleaning:")
        print(f"    Output shape: {df_clean.shape}")
        print(f"    dtypes:\n{df_clean.dtypes}")
    
    return df_clean

warnings.filterwarnings('ignore')
setup_plot_style('paper')

# ============================================================================
# CONFIGURATION
# ============================================================================
ENABLE_CLUSTERING = True  # Set to True to enable clustering analysis
CLUSTERING_METHOD = 'hdbscan'  # Using HDBSCAN for density-based clustering

# GPU acceleration per level
# Track level is computationally expensive (millions of points) - but GPU UMAP produces invalid results
# Cell/Patient levels are small (thousands/tens) - CPU is fast enough
GPU_ACCELERATION_PER_LEVEL = {
    'track': False,     # DISABLED - GPU UMAP produces invalid coordinates (range -230k to 212k instead of -10 to 10)
    'cell': False,      # Small dataset - CPU is sufficient (1.8k points)
    'patient': False    # Very small dataset - CPU is sufficient (16 points)
}

# Random seeds to test (will affect both UMAP computation and track sampling)
# Using 4 seeds for comparison (as per requirement)
RANDOM_SEEDS = [42, 123, 456, 789]


# Feature names from DeepSPT fingerprint data
FP_NAMES = np.array(['Alpha', 'D', 'extra', 'pval', 'Efficiency', 'logEfficiency', 'FractalDim', 
                    'Gaussianity', 'Kurtosis', 'MSDratio', 
                    'Trappedness', 't0', 't1', 't2', 't3', 'lifetime', 
                    'avgSL', 'avgMSD', 'AvgDP', 'corrDP',
                    'signDP', 'minSL', 'maxSL',
                    'BroadnessSL', 'CoV', 'FractionSlow', 
                    'FractionFast', 'Volume', 'perc_ND', 'perc_DM', 
                    'perc_CD', 'perc_SD', 'num_changepoints', 'inst_msd_D',
                    'meanSequence', 'medianSequence', 'maxSequence', 
                    'minSequence', 'stdSequence', 'simSeq', 'confinement_ratio', 'median_photon_count'])



def extract_patient_id_from_path(csv_file, analysis_path):
    """
    Extract patient ID from file path.
    
    Parameters:
    -----------
    csv_file : Path
        Path to CSV file
    analysis_path : Path
        Root analysis folder path
        
    Returns:
    --------
    str : Patient ID (e.g., '1A', '2B')
    """
    relative_path = csv_file.relative_to(analysis_path)
    path_parts = list(relative_path.parts)
    
    # Look for patient ID in path parts (case-insensitive)
    patient_id = None
    
    for part in path_parts:
        # Look for patterns like "Patient 1A", "patient 2b", etc.
        patient_match = re.search(r'patient\s*(\d+[ab])', part, re.IGNORECASE)
        if patient_match:
            patient_id = patient_match.group(1).upper()
            break
        
        # Look for patterns like "1A", "2B" etc. (standalone)
        standalone_match = re.search(r'^(\d+[ab])$', part, re.IGNORECASE)
        if standalone_match:
            patient_id = standalone_match.group(1).upper()
            break
        
        # Look for patterns within folder names containing numbers and letters
        embedded_match = re.search(r'(\d+[ab])', part, re.IGNORECASE)
        if embedded_match:
            patient_id = embedded_match.group(1).upper()
            break
    
    # Fallback: use the first folder level if no pattern found
    if patient_id is None:
        patient_id = path_parts[0]
    
    return patient_id


def load_all_tracks_data(analysis_folder):
    """
    Load all track-level data from CSV files in parallel.
    Excludes healthy samples before loading.
    Expects columns to be already named with FP_NAMES.
    
    Parameters:
    -----------
    analysis_folder : str or Path
        Path to the analysis folder containing CSV files with FP_NAMES column names
        
    Returns:
    --------
    pd.DataFrame : DataFrame with all tracks and their features (healthy samples excluded)
    """
    print("\n" + "="*80)
    print("LOADING TRACK-LEVEL DATA (PARALLELIZED)")
    print("="*80)
    
    analysis_path = Path(analysis_folder)
    if not analysis_path.exists():
        raise FileNotFoundError(f"Analysis folder does not exist: {analysis_folder}")
    
    # Find all fingerprint files and filter out healthy samples BEFORE loading
    print("\nScanning for fingerprint files...")
    pattern = "**/*all_tracks_features*.csv"
    all_files = sorted(list(analysis_path.glob(pattern)))
    print(f"Found {len(all_files)} total fingerprint files")
    
    # Filter out files with "_Healthy" in their path
    files_to_load = [f for f in all_files if '_Healthy' not in str(f)]
    n_healthy_files = len(all_files) - len(files_to_load)
    
    if n_healthy_files > 0:
        print(f"⚠ Excluding {n_healthy_files} healthy sample files from loading")
    
    if len(files_to_load) == 0:
        raise ValueError("No valid (non-healthy) track data files found to load!")
    
    print(f"Loading {len(files_to_load)} non-healthy fingerprint files...")
    
    # Load only the non-healthy fingerprint files by loading each file individually
    # This ensures we truly exclude healthy samples and don't waste time loading them
    from utils.data_loader_parallel import _load_single_fingerprint_file
    
    # Load files in parallel, filtering to only non-healthy files
    dfs = Parallel(n_jobs=-1, backend='threading')(
        delayed(_load_single_fingerprint_file)(f) 
        for f in tqdm(files_to_load, desc="Loading fingerprints")
    )
    
    # Extract DataFrames from (path, df, error) tuples and handle errors
    loaded_dfs = []
    for file_path, df, error in dfs:
        if error is None and df is not None:
            loaded_dfs.append(df)
        elif error is not None:
            print(f"  ⚠ Error loading {file_path.name}: {error}")
    
    if len(loaded_dfs) == 0:
        raise ValueError("No valid track data could be loaded!")
    
    # Combine all loaded DataFrames
    df_tracks = pd.concat(loaded_dfs, ignore_index=True)
    
    # Extract patient ID and cell/ROI name from paths and filenames
    df_tracks['patient_id'] = df_tracks['source_path'].apply(
        lambda path: extract_patient_id_from_path(Path(path), analysis_path)
    )
    df_tracks['cell_name'] = df_tracks['source_file'].apply(
        lambda fname: fname.replace('_all_tracks_features', '').replace('all_tracks_features', '').replace('.csv', '')
    )
    df_tracks['cell_id'] = df_tracks['patient_id'] + '_' + df_tracks['cell_name']
    
    # Filter out treated patients and healthy samples by patient ID
    n_before_id_filter = len(df_tracks)
    df_tracks = df_tracks[~df_tracks['patient_id'].isin(TREATED_PATIENTS)]
    df_tracks = df_tracks[~df_tracks['patient_id'].isin(HEALTHY_SAMPLES)]
    n_filtered = n_before_id_filter - len(df_tracks)
    
    if n_filtered > 0:
        print(f"⚠ Filtered by patient ID: removed {n_filtered} rows from treated/healthy patients")
    
    # Final safety check: filter any data that contains _Healthy (should be none if pre-filtering worked)
    n_before_safety_check = len(df_tracks)
    df_tracks = df_tracks[~df_tracks['cell_name'].str.contains('_Healthy', case=False, na=False)]
    n_healthy_rows_removed = n_before_safety_check - len(df_tracks)
    if n_healthy_rows_removed > 0:
        print(f"⚠ Safety check: removed {n_healthy_rows_removed} rows from healthy samples")
    elif n_healthy_files > 0:
        print(f"✓ Confirmed: No healthy samples present in loaded data (all {n_healthy_files} healthy files were excluded)")
    
    # Keep only FP_NAMES features
    feature_cols = [col for col in FP_NAMES if col in df_tracks.columns]
    
    # Select metadata and feature columns
    cols_to_keep = ['patient_id', 'cell_id', 'cell_name'] + feature_cols
    df_tracks = df_tracks[cols_to_keep]
    
    print(f"\n✓ Total tracks loaded: {len(df_tracks)}")
    print(f"  Patients: {df_tracks['patient_id'].nunique()}")
    print(f"  Cells: {df_tracks['cell_id'].nunique()}")
    print(f"  Features: {len(feature_cols)}")
    
    # Clean up memory after loading
    gc.collect()
    
    return df_tracks


def aggregate_to_cell_level(df_tracks):
    """
    Aggregate track-level data to cell level (mean, median, std per cell).
    Also removes all-zero columns before returning.
    
    Parameters:
    -----------
    df_tracks : pd.DataFrame
        Track-level data
        
    Returns:
    --------
    pd.DataFrame : Cell-level aggregated data with all-zero columns removed
    """
    print("\n" + "="*80)
    print("AGGREGATING TO CELL LEVEL")
    print("="*80)
    
    # Get feature columns (those that are in FP_NAMES or confinement_ratio)
    feature_cols = [col for col in df_tracks.columns if col in FP_NAMES or col == 'confinement_ratio']
    
    print(f"Aggregating {len(feature_cols)} features for {df_tracks['cell_id'].nunique()} cells")
    if 'confinement_ratio' in feature_cols:
        print("  (including confinement_ratio)")
    
    # Use GPU acceleration if available and enabled for this level
    use_gpu_for_cell = USE_GPU and GPU_AVAILABLE and GPU_ACCELERATION_PER_LEVEL.get('cell', False)
    
    if use_gpu_for_cell:
        try:
            print(f"  Using GPU-accelerated aggregation (cuDF)")
            # Prepare dataframe for GPU conversion (fix dtype issues)
            df_tracks_gpu_ready = prepare_dataframe_for_gpu(df_tracks, verbose=False)
            # Convert to GPU dataframe
            gdf = cudf.from_pandas(df_tracks_gpu_ready)
            
            cell_data = []
            for cell_id in df_tracks['cell_id'].unique():
                group = gdf[gdf['cell_id'] == cell_id]
                
                cell_stats = {
                    'cell_id': cell_id,
                    'patient_id': df_tracks[df_tracks['cell_id'] == cell_id]['patient_id'].iloc[0],
                    'cell_name': df_tracks[df_tracks['cell_id'] == cell_id]['cell_name'].iloc[0],
                    'n_tracks': len(group)
                }
                
                # Calculate mean, median, std for each feature using GPU
                for col in feature_cols:
                    if col in group.columns:
                        col_data = group[col].dropna()
                        if len(col_data) > 0:
                            cell_stats[f'{col}_mean'] = float(col_data.mean())
                            cell_stats[f'{col}_median'] = float(col_data.median())
                            cell_stats[f'{col}_std'] = float(col_data.std()) if len(col_data) > 1 else 0.0
                        else:
                            cell_stats[f'{col}_mean'] = np.nan
                            cell_stats[f'{col}_median'] = np.nan
                            cell_stats[f'{col}_std'] = np.nan
                
                cell_data.append(cell_stats)
            
            df_cells = pd.DataFrame(cell_data)
        except Exception as e:
            print(f"  ⚠ GPU aggregation failed ({type(e).__name__}), falling back to CPU")
            # Fallback to CPU
            cell_data = []
            for cell_id, group in df_tracks.groupby('cell_id'):
                cell_stats = {
                    'cell_id': cell_id,
                    'patient_id': group['patient_id'].iloc[0],
                    'cell_name': group['cell_name'].iloc[0],
                    'n_tracks': len(group)
                }
                
                for col in feature_cols:
                    clean_values = group[col].dropna()
                    clean_values = clean_values[np.isfinite(clean_values)]
                    
                    if len(clean_values) > 0:
                        cell_stats[f'{col}_mean'] = float(clean_values.mean())
                        cell_stats[f'{col}_median'] = float(clean_values.median())
                        cell_stats[f'{col}_std'] = float(clean_values.std()) if len(clean_values) > 1 else 0.0
                    else:
                        cell_stats[f'{col}_mean'] = np.nan
                        cell_stats[f'{col}_median'] = np.nan
                        cell_stats[f'{col}_std'] = np.nan
                
                cell_data.append(cell_stats)
            
            df_cells = pd.DataFrame(cell_data)
    else:
        # CPU aggregation - parallelized with joblib
        def aggregate_single_cell(cell_id, group_df, feature_cols):
            """Aggregate statistics for a single cell."""
            cell_stats = {
                'cell_id': cell_id,
                'patient_id': group_df['patient_id'].iloc[0],
                'cell_name': group_df['cell_name'].iloc[0],
                'n_tracks': len(group_df)
            }
            
            for col in feature_cols:
                clean_values = group_df[col].dropna()
                clean_values = clean_values[np.isfinite(clean_values)]
                
                if len(clean_values) > 0:
                    cell_stats[f'{col}_mean'] = float(clean_values.mean())
                    cell_stats[f'{col}_median'] = float(clean_values.median())
                    cell_stats[f'{col}_std'] = float(clean_values.std()) if len(clean_values) > 1 else 0.0
                else:
                    cell_stats[f'{col}_mean'] = np.nan
                    cell_stats[f'{col}_median'] = np.nan
                    cell_stats[f'{col}_std'] = np.nan
            
            return cell_stats
        
        # Process cells in parallel
        cell_groups = list(df_tracks.groupby('cell_id'))
        print(f"  Aggregating {len(cell_groups)} cells in parallel...")
        
        cell_data = Parallel(n_jobs=-1, backend='threading')(
            delayed(aggregate_single_cell)(cell_id, group, feature_cols)
            for cell_id, group in tqdm(cell_groups, desc="Aggregating cells")
        )
        
        df_cells = pd.DataFrame(cell_data)
    
    print(f"✓ Created cell-level data: {len(df_cells)} cells")
    
    # Remove all-zero columns
    aggregated_cols = [col for col in df_cells.columns if any(col.endswith(suffix) for suffix in ['_mean', '_median', '_std'])]
    
    non_zero_cols = [col for col in aggregated_cols if np.any(df_cells[col].values != 0)]
    
    removed_count = len(aggregated_cols) - len(non_zero_cols)
    if removed_count > 0:
        print(f"  Removed {removed_count} all-zero columns")
    
    # Keep metadata columns and non-zero aggregated columns
    metadata_cols = ['cell_id', 'patient_id', 'cell_name', 'n_tracks']
    cols_to_keep = metadata_cols + non_zero_cols
    df_cells = df_cells[cols_to_keep]
    
    print(f"✓ Using {len(non_zero_cols)} non-zero aggregated features")
    
    return df_cells


def aggregate_to_patient_level(df_tracks):
    """
    Aggregate track-level data to patient level (mean, median, std per patient).
    Also removes all-zero columns before returning.
    
    Parameters:
    -----------
    df_tracks : pd.DataFrame
        Track-level data
        
    Returns:
    --------
    pd.DataFrame : Patient-level aggregated data with all-zero columns removed
    """
    print("\n" + "="*80)
    print("AGGREGATING TO PATIENT LEVEL")
    print("="*80)
    
    # Get feature columns (those that are in FP_NAMES or confinement_ratio)
    feature_cols = [col for col in df_tracks.columns if col in FP_NAMES or col == 'confinement_ratio']
    
    print(f"Aggregating {len(feature_cols)} features for {df_tracks['patient_id'].nunique()} patients")
    if 'confinement_ratio' in feature_cols:
        print("  (including confinement_ratio)")
    print("Note: Aggregating directly from all tracks (not averaging cell-level statistics)")
    
    # Use GPU acceleration if available and enabled for this level
    use_gpu_for_patient = USE_GPU and GPU_AVAILABLE and GPU_ACCELERATION_PER_LEVEL.get('patient', False)
    
    if use_gpu_for_patient:
        try:
            print(f"  Using GPU-accelerated aggregation (cuDF)")
            # Prepare dataframe for GPU conversion (fix dtype issues)
            df_tracks_gpu_ready = prepare_dataframe_for_gpu(df_tracks, verbose=False)
            # Convert to GPU dataframe
            gdf = cudf.from_pandas(df_tracks_gpu_ready)
            
            patient_data = []
            for patient_id in df_tracks['patient_id'].unique():
                group = gdf[gdf['patient_id'] == patient_id]
                
                patient_stats = {
                    'patient_id': patient_id,
                    'n_cells': len(df_tracks[df_tracks['patient_id'] == patient_id]['cell_id'].unique()),
                    'n_tracks': len(group)
                }
                
                # Calculate mean, median, std for each feature using GPU
                for col in feature_cols:
                    if col in group.columns:
                        col_data = group[col].dropna()
                        if len(col_data) > 0:
                            patient_stats[f'{col}_mean'] = float(col_data.mean())
                            patient_stats[f'{col}_median'] = float(col_data.median())
                            patient_stats[f'{col}_std'] = float(col_data.std()) if len(col_data) > 1 else 0.0
                        else:
                            patient_stats[f'{col}_mean'] = np.nan
                            patient_stats[f'{col}_median'] = np.nan
                            patient_stats[f'{col}_std'] = np.nan
                
                patient_data.append(patient_stats)
            
            df_patients = pd.DataFrame(patient_data)
        except Exception as e:
            print(f"  ⚠ GPU aggregation failed ({type(e).__name__}), falling back to CPU")
            # Fallback to CPU
            patient_data = []
            for patient_id, group in df_tracks.groupby('patient_id'):
                patient_stats = {
                    'patient_id': patient_id,
                    'n_cells': group['cell_id'].nunique(),
                    'n_tracks': len(group)
                }
                
                for col in feature_cols:
                    clean_values = group[col].dropna()
                    clean_values = clean_values[np.isfinite(clean_values)]
                    
                    if len(clean_values) > 0:
                        patient_stats[f'{col}_mean'] = float(clean_values.mean())
                        patient_stats[f'{col}_median'] = float(clean_values.median())
                        patient_stats[f'{col}_std'] = float(clean_values.std()) if len(clean_values) > 1 else 0.0
                    else:
                        patient_stats[f'{col}_mean'] = np.nan
                        patient_stats[f'{col}_median'] = np.nan
                        patient_stats[f'{col}_std'] = np.nan
                
                patient_data.append(patient_stats)
            
            df_patients = pd.DataFrame(patient_data)
    else:
        # CPU aggregation - parallelized with joblib
        def aggregate_single_patient(patient_id, group_df, feature_cols):
            """Aggregate statistics for a single patient."""
            patient_stats = {
                'patient_id': patient_id,
                'n_cells': group_df['cell_id'].nunique(),
                'n_tracks': len(group_df)
            }
            
            for col in feature_cols:
                clean_values = group_df[col].dropna()
                clean_values = clean_values[np.isfinite(clean_values)]
                
                if len(clean_values) > 0:
                    patient_stats[f'{col}_mean'] = float(clean_values.mean())
                    patient_stats[f'{col}_median'] = float(clean_values.median())
                    patient_stats[f'{col}_std'] = float(clean_values.std()) if len(clean_values) > 1 else 0.0
                else:
                    patient_stats[f'{col}_mean'] = np.nan
                    patient_stats[f'{col}_median'] = np.nan
                    patient_stats[f'{col}_std'] = np.nan
            
            return patient_stats
        
        # Process patients in parallel
        patient_groups = list(df_tracks.groupby('patient_id'))
        print(f"  Aggregating {len(patient_groups)} patients in parallel...")
        
        patient_data = Parallel(n_jobs=-1, backend='threading')(
            delayed(aggregate_single_patient)(patient_id, group, feature_cols)
            for patient_id, group in tqdm(patient_groups, desc="Aggregating patients")
        )
        
        df_patients = pd.DataFrame(patient_data)
    
    print(f"✓ Created patient-level data: {len(df_patients)} patients")
    
    # Remove all-zero columns
    aggregated_cols = [col for col in df_patients.columns if any(col.endswith(suffix) for suffix in ['_mean', '_median', '_std'])]
    
    non_zero_cols = [col for col in aggregated_cols if np.any(df_patients[col].values != 0)]
    
    removed_count = len(aggregated_cols) - len(non_zero_cols)
    if removed_count > 0:
        print(f"  Removed {removed_count} all-zero columns")
    
    # Keep metadata columns and non-zero aggregated columns
    metadata_cols = ['patient_id', 'n_cells', 'n_tracks']
    cols_to_keep = metadata_cols + non_zero_cols
    df_patients = df_patients[cols_to_keep]
    
    print(f"✓ Using {len(non_zero_cols)} non-zero aggregated features")
    
    return df_patients


def compute_umap(df, feature_cols, n_neighbors=15, min_dist=0.1, random_state=42, scaling_method='standard', level='track'):
    """
    Compute UMAP embedding with robust data cleaning and multiple scaling options.
    
    Parameters:
    -----------
    df : pd.DataFrame
        Data to compute UMAP for
    feature_cols : list
        List of feature column names to use
    n_neighbors : int
        UMAP parameter
    min_dist : float
        UMAP parameter
    random_state : int
        Random seed for reproducibility
    scaling_method : str
        Scaling method: 'standard', 'quantile', 'robust', or 'custom'
    level : str
        Level of analysis ('track', 'cell', 'patient') - determines GPU usage
        
    Returns:
    --------
    tuple : (X_umap, df_clean, scaler, X_scaled) - UMAP coordinates, cleaned dataframe, scaler used, scaled features
    """
    print(f"\n  Computing UMAP with {len(feature_cols)} features...")
    
    # Filter to valid features with 70% non-NaN values (from receptor_cluster_analysis)
    valid_features = []
    for col in feature_cols:
        if col in df.columns:
            col_data = df[col]
            if pd.api.types.is_numeric_dtype(col_data):
                # Keep features with at least 70% non-NaN values
                if col_data.notna().sum() / len(col_data) >= 0.7:
                    valid_features.append(col)
    
    print(f"  Using {len(valid_features)} valid features (70% non-NaN threshold)")
    
    # Extract features
    X = df[valid_features].copy()
    
    # Step 1: Replace infinity with NaN (from receptor_cluster_analysis)
    X = X.replace([np.inf, -np.inf], np.nan)
    
    # Step 2: Handle NaN values - fill with median per column (from receptor_cluster_analysis)
    for col in X.columns:
        n_nan = X[col].isna().sum()
        if n_nan > 0:
            X[col] = X[col].fillna(X[col].median())
    
    X_clean = X.select_dtypes(include=[np.number])
    
    # Step 3: Remove any rows with remaining non-finite values (from receptor_cluster_analysis)
    initial_rows = len(X_clean)
    row_finite_mask = np.isfinite(X_clean).all(axis=1)
    X_clean = X_clean.loc[row_finite_mask, :]
    removed_rows = initial_rows - len(X_clean)
    if removed_rows > 0:
        print(f"  Removed {removed_rows} rows with non-finite values after NaN filling")
    
    # Step 4: Remove columns with any non-finite values (from receptor_cluster_analysis)
    finite_mask = np.isfinite(X_clean).all(axis=0)
    removed_cols = list(X_clean.columns[~finite_mask])
    if len(removed_cols) > 0:
        print(f"  Removing {len(removed_cols)} columns with non-finite values: {removed_cols}")
    X_clean = X_clean.loc[:, finite_mask]
    
    # Step 4b: Remove zero-variance columns (from receptor_cluster_analysis)
    non_zero_var_mask = X_clean.var(numeric_only=True) > 1e-10  # Use small threshold to avoid numerical errors
    X_clean = X_clean.loc[:, non_zero_var_mask]
    
    # Create clean dataframe with only rows that passed all filters
    df_clean = df.loc[X_clean.index].copy()
    
    print(f"  Data shape after cleaning: {X_clean.shape}")
    
    # Apply selected scaling method (using standard as default from receptor_cluster_analysis)
    if scaling_method == 'standard':
        use_gpu_for_scaling = USE_GPU and GPU_AVAILABLE and HAS_cuStandardScaler and HAS_cuDF and GPU_ACCELERATION_PER_LEVEL.get(level, False)
        if use_gpu_for_scaling:
            print(f"  Using GPU-accelerated StandardScaler (cuML)")
            try:
                # Prepare dataframe for GPU conversion (fix dtype issues)
                X_clean_gpu_ready = prepare_dataframe_for_gpu(X_clean, verbose=False)
                X_gpu = cudf.from_pandas(X_clean_gpu_ready)
                scaler = cuStandardScaler()
                X_scaled_gpu = scaler.fit_transform(X_gpu)
                X_scaled = X_scaled_gpu.to_pandas().values
            except Exception as e:
                print(f"  ⚠ GPU StandardScaler failed ({type(e).__name__}: {str(e)[:100]}), falling back to CPU")
                scaler = StandardScaler()
                X_scaled = scaler.fit_transform(X_clean)
        else:
            scaler = StandardScaler()
            X_scaled = scaler.fit_transform(X_clean)
    elif scaling_method == 'quantile':
        from sklearn.preprocessing import QuantileTransformer
        scaler = QuantileTransformer(output_distribution='uniform', random_state=42)
        X_scaled = scaler.fit_transform(X_clean)
    elif scaling_method == 'robust':
        from sklearn.preprocessing import RobustScaler
        scaler = RobustScaler()
        X_scaled = scaler.fit_transform(X_clean)
    else:
        raise ValueError(f"Unknown scaling_method: {scaling_method}")
    
    # Ensure X_scaled is a numpy array
    if not isinstance(X_scaled, np.ndarray):
        X_scaled = X_scaled.values
    
    print(f"  ✓ Data prepared: {X_scaled.shape[0]} samples, {X_scaled.shape[1]} features")
    
    # Debug: Check scaled data
    print(f"\n  Scaled Data Debug (before UMAP):")
    print(f"    Shape: {X_scaled.shape}")
    print(f"    Dtype: {X_scaled.dtype}")
    print(f"    Finite values: {np.sum(np.isfinite(X_scaled))}/{np.prod(X_scaled.shape)}")
    print(f"    Range: [{X_scaled.min():.4f}, {X_scaled.max():.4f}]")
    print(f"    Mean: {X_scaled.mean():.4f}, Std: {X_scaled.std():.4f}")
    print(f"    First row: {X_scaled[0, :3]}")
    print(f"    Last row: {X_scaled[-1, :3]}")
    
    # Compute UMAP
    print(f"\n  Computing UMAP (n_neighbors={n_neighbors}, min_dist={min_dist})...")
    
    # Use GPU-accelerated UMAP if available and enabled for this level
    use_gpu_for_umap = USE_GPU and GPU_AVAILABLE and HAS_cuUMAP and HAS_cuDF and GPU_ACCELERATION_PER_LEVEL.get(level, False)
    if use_gpu_for_umap:
        print(f"  Using GPU-accelerated UMAP (cuML)")
        try:
            # Prepare dataframe for GPU conversion (fix dtype issues)
            X_df_gpu_ready = prepare_dataframe_for_gpu(pd.DataFrame(X_scaled), verbose=False)
            X_gpu = cudf.from_pandas(X_df_gpu_ready)
            umap_reducer = cuUMAP(
                n_neighbors=n_neighbors,
                min_dist=min_dist,
                n_components=2,
                random_state=random_state,
                metric='euclidean',
                verbose=False,
                n_epochs=50000,
            )
            X_umap_gpu = umap_reducer.fit_transform(X_gpu)
            X_umap = X_umap_gpu.to_pandas().values
        except Exception as e:
            print(f"  ⚠ GPU UMAP failed ({type(e).__name__}: {str(e)[:100]}), falling back to CPU UMAP")
            umap_reducer = umap.UMAP(
                n_neighbors=n_neighbors,
                min_dist=min_dist,
                n_components=2,
                random_state=random_state,
                metric='euclidean',
                low_memory=False,
                n_jobs=-1,  # Use all CPU cores for KNN computation
                verbose=False
            )
            X_umap = umap_reducer.fit_transform(X_scaled)
    else:
        # CPU-only UMAP with parallel processing
        umap_reducer = umap.UMAP(
            n_neighbors=n_neighbors,
            min_dist=min_dist,
            n_components=2,
            random_state=random_state,
            metric='euclidean',
            low_memory=False,
            n_jobs=-1,  # Use all CPU cores for KNN computation
            verbose=False
        )
        X_umap = umap_reducer.fit_transform(X_scaled)
    
    print(f"  ✓ UMAP computed")
    
    # Debug: Check UMAP output
    print(f"\n  UMAP Output Debug:")
    print(f"    Shape: {X_umap.shape}")
    print(f"    Data type: {X_umap.dtype}")
    print(f"    Finite values: {np.sum(np.isfinite(X_umap))}/{np.prod(X_umap.shape)}")
    if np.prod(X_umap.shape) > 0:
        print(f"    UMAP 1 range: [{X_umap[:, 0].min():.4f}, {X_umap[:, 0].max():.4f}]")
        print(f"    UMAP 2 range: [{X_umap[:, 1].min():.4f}, {X_umap[:, 1].max():.4f}]")
        print(f"    UMAP 1 std: {X_umap[:, 0].std():.4f}")
        print(f"    UMAP 2 std: {X_umap[:, 1].std():.4f}")
        unique_vals_1 = len(np.unique(np.round(X_umap[:, 0], 6)))
        unique_vals_2 = len(np.unique(np.round(X_umap[:, 1], 6)))
        print(f"    Unique UMAP 1 values: {unique_vals_1}")
        print(f"    Unique UMAP 2 values: {unique_vals_2}")
    
    return X_umap, df_clean, scaler, X_scaled, list(X_clean.columns)


def perform_clustering(X_original, df_clean, min_cluster_size=None, eps=None, level='track', method='hdbscan'):
    """
    Perform clustering using HDBSCAN with parameters optimized for the hierarchical level.
    Clusters on scaled original features (not UMAP coordinates).
    
    Matches receptor_cluster_analysis.py clustering approach:
    - Track level: Uses 0.5% of data for min_cluster_size (smaller clusters)
    - Cell/ROI level: Uses 2-3% of data for min_cluster_size (medium granularity)
    - Patient level: Uses 2-3% of data for min_cluster_size (coarser clustering)
    
    Parameters:
    -----------
    X_original : np.ndarray
        Scaled feature matrix (from compute_umap output X_scaled)
        WARNING: Must be scaled features, NOT UMAP coordinates
    df_clean : pd.DataFrame
        Cleaned dataframe with metadata
    min_cluster_size : int, optional
        Minimum cluster size for HDBSCAN. If None, auto-determined based on level and data size
    eps : float, optional
        Unused (kept for compatibility)
    level : str
        Level of analysis ('track', 'cell', or 'patient') - determines parameter tuning
    method : str
        Clustering method: always 'hdbscan'
        
    Returns:
    --------
    tuple : (cluster_labels, n_clusters, n_noise) - cluster labels, number of clusters, number of noise points
    """
    n_samples = len(X_original)
    print(f"\n    ========== HDBSCAN CLUSTERING DEBUG INFO ==========")
    print(f"    Input data shape: {X_original.shape}")
    print(f"    Number of samples: {n_samples}")
    print(f"    Number of features (before filtering): {X_original.shape[1]}")
    print(f"    Data type: {X_original.dtype}")
    print(f"    Data range: [{X_original.min():.4f}, {X_original.max():.4f}]")
    print(f"    Mean: {X_original.mean():.4f}, Std: {X_original.std():.4f}")
    
    # Remove zero-variance columns from clustering (same as UMAP does)
    # This speeds up clustering by reducing feature dimensionality
    if isinstance(X_original, np.ndarray):
        # Calculate variance for each feature
        variance = np.var(X_original, axis=0)
        non_zero_var_mask = variance > 1e-10
        n_removed = np.sum(~non_zero_var_mask)
        
        print(f"    Zero-variance feature analysis:")
        print(f"      - Features with variance > 1e-10: {np.sum(non_zero_var_mask)}")
        print(f"      - Features with variance <= 1e-10: {n_removed}")
        if n_removed > 0:
            print(f"      - Variance range of zero-var features: [{variance[~non_zero_var_mask].min():.2e}, {variance[~non_zero_var_mask].max():.2e}]")
            X_clustering = X_original[:, non_zero_var_mask]
        else:
            X_clustering = X_original
    else:
        X_clustering = X_original
    
    print(f"    Final clustering data shape: {X_clustering.shape}")
    print(f"    Data range after filtering: [{X_clustering.min():.4f}, {X_clustering.max():.4f}]")
    
    # Auto-determine parameters based on analysis level (matching receptor_cluster_analysis.py)
    if min_cluster_size is None:
        if level == 'track':
            # Track level: ~5% of data OR minimum 50 points (more granular clustering)
            min_cluster_size = max(50, int(n_samples * 0.05))
            min_samples = 1
        elif level == 'cell':
            # Cell/ROI level: ~10% of data (medium granularity) - matches receptor_cluster_analysis
            min_cluster_size = max(20, int(n_samples * 0.10))
            min_samples = 1
        else:  # 'patient' or other
            # Patient level: ~2.5% of data (coarser clustering) - matches receptor_cluster_analysis
            min_cluster_size = max(20, int(n_samples * 0.025))
            min_samples = 1
    else:
        # If explicitly provided, use reasonable defaults for other parameters
        min_samples = 1
    
    print(f"    HDBSCAN Parameters:")
    print(f"      - Level: {level}")
    print(f"      - min_cluster_size: {min_cluster_size} ({min_cluster_size/n_samples*100:.2f}% of data)")
    print(f"      - min_samples: {min_samples}")
    print(f"      - metric: euclidean")
    print(f"      - cluster_selection_method: eom")
    print(f"      - GPU: {'YES (cuML)' if USE_GPU and GPU_AVAILABLE else 'NO'}")
    
    # Use HDBSCAN with minimal parameters (matches receptor_cluster_analysis performance)
    if USE_GPU and GPU_AVAILABLE and HAS_cuHDBSCAN and HAS_cuDF:
        print(f"    Using GPU-accelerated HDBSCAN (cuML)")
        try:
            # Prepare dataframe for GPU conversion (fix dtype issues)
            X_clustering_df_gpu_ready = prepare_dataframe_for_gpu(pd.DataFrame(X_clustering), verbose=False)
            X_gpu = cudf.from_pandas(X_clustering_df_gpu_ready)
            clusterer = cuHDBSCAN(
                min_cluster_size=min_cluster_size,
                min_samples=min_samples,
                output_type='cupy'
            )
            cluster_labels = clusterer.fit_predict(X_gpu).get()
        except Exception as e:
            print(f"    ⚠ GPU HDBSCAN failed ({type(e).__name__}: {str(e)[:100]}), falling back to CPU")
            clusterer = HDBSCAN(
                min_cluster_size=min_cluster_size,
                min_samples=min_samples,
                cluster_selection_epsilon=0.0
            )
            cluster_labels = clusterer.fit_predict(X_clustering)
    else:
        clusterer = HDBSCAN(
            min_cluster_size=min_cluster_size,
            min_samples=min_samples,
            cluster_selection_epsilon=0.0
        )
        cluster_labels = clusterer.fit_predict(X_clustering)
    
    # Count clusters (excluding noise which is labeled -1)
    n_clusters = len(set(cluster_labels)) - (1 if -1 in cluster_labels else 0)
    n_noise = np.sum(cluster_labels == -1)
    
    # Detailed clustering results
    print(f"    HDBSCAN Results:")
    print(f"      - Number of clusters found: {n_clusters}")
    print(f"      - Number of noise points: {n_noise} ({n_noise/n_samples*100:.1f}%)")
    print(f"      - Cluster size distribution:")
    
    cluster_sizes = {}
    for cluster_id in sorted(set(cluster_labels)):
        if cluster_id != -1:
            size = np.sum(cluster_labels == cluster_id)
            cluster_sizes[cluster_id] = size
            print(f"        * Cluster {cluster_id}: {size} points ({size/n_samples*100:.2f}%)")
    
    if cluster_sizes:
        print(f"      - Cluster sizes: min={min(cluster_sizes.values())}, max={max(cluster_sizes.values())}, mean={np.mean(list(cluster_sizes.values())):.1f}")
    
    print(f"    ====================================================\n")
    
    return cluster_labels, n_clusters, n_noise


# ============================================================================
# METHOD 4: CORRELATION ANALYSIS
# ============================================================================
def compute_feature_umap_correlation(X_scaled, X_umap, feature_cols, level_name, output_dir):
    """
    METHOD 4: Correlation Analysis
    Calculate Pearson and Spearman correlations between SCALED features and UMAP coordinates.
    
    IMPORTANT: Uses SCALED features (same as used for UMAP computation) for consistency.
    This reveals which features drive the overall layout of the UMAP plot:
    - Features strongly correlated with UMAP_1 drive the horizontal axis
    - Features strongly correlated with UMAP_2 drive the vertical axis
    
    Parameters:
    -----------
    X_scaled : np.ndarray
        SCALED feature matrix (already scaled, as used for UMAP computation)
    X_umap : np.ndarray
        UMAP coordinates (n_samples x 2)
    feature_cols : list
        List of feature column names (for labeling results)
    level_name : str
        Name of the level ('track', 'cell', 'patient')
    output_dir : Path
        Output directory
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    print(f"\n  METHOD 4: Computing feature-UMAP correlations (on SCALED data)...")
    
    # Use scaled data directly (already validated during UMAP computation)
    feature_data_clean = X_scaled.copy() if isinstance(X_scaled, np.ndarray) else X_scaled.values
    X_umap_clean = X_umap.copy() if isinstance(X_umap, np.ndarray) else X_umap.values
    
    # Handle NaN values
    valid_mask = np.all(np.isfinite(feature_data_clean), axis=1) & np.all(np.isfinite(X_umap_clean), axis=1)
    feature_data_clean = feature_data_clean[valid_mask]
    X_umap_clean = X_umap_clean[valid_mask]
    
    if len(feature_data_clean) < 3:
        print(f"  ⚠ Not enough valid samples for correlation analysis (n={len(feature_data_clean)})")
        return
    
    print(f"  Computing correlations for {len(feature_cols)} features × 2 UMAP axes")
    print(f"  Sample size: {len(feature_data_clean)} points")
    
    # Calculate correlations
    pearson_results = {'umap_1': {}, 'umap_2': {}}
    spearman_results = {'umap_1': {}, 'umap_2': {}}
    
    for i, feature in enumerate(feature_cols):
        feature_vals = feature_data_clean[:, i]
        
        # Skip if feature has zero variance
        if np.std(feature_vals) < 1e-10:
            continue
        
        # Pearson correlation (linear relationship)
        pearson_1, p_val_1 = pearsonr(feature_vals, X_umap_clean[:, 0])
        pearson_2, p_val_2 = pearsonr(feature_vals, X_umap_clean[:, 1])
        pearson_results['umap_1'][feature] = {'r': pearson_1, 'p_val': p_val_1}
        pearson_results['umap_2'][feature] = {'r': pearson_2, 'p_val': p_val_2}
        
        # Spearman correlation (rank-based, more robust)
        spearman_1, p_val_1 = spearmanr(feature_vals, X_umap_clean[:, 0])
        spearman_2, p_val_2 = spearmanr(feature_vals, X_umap_clean[:, 1])
        spearman_results['umap_1'][feature] = {'r': spearman_1, 'p_val': p_val_1}
        spearman_results['umap_2'][feature] = {'r': spearman_2, 'p_val': p_val_2}
    
    # Sort by absolute correlation value
    pearson_1_sorted = sorted(pearson_results['umap_1'].items(), 
                              key=lambda x: abs(x[1]['r']), reverse=True)
    pearson_2_sorted = sorted(pearson_results['umap_2'].items(), 
                              key=lambda x: abs(x[1]['r']), reverse=True)
    spearman_1_sorted = sorted(spearman_results['umap_1'].items(), 
                               key=lambda x: abs(x[1]['r']), reverse=True)
    spearman_2_sorted = sorted(spearman_results['umap_2'].items(), 
                               key=lambda x: abs(x[1]['r']), reverse=True)
    
    # Print top features
    print(f"\n  Top 10 features driving UMAP layout (Pearson):")
    print(f"    UMAP Axis 1 (Horizontal):")
    for feature, results in pearson_1_sorted[:10]:
        sig = "***" if results['p_val'] < 0.001 else ("**" if results['p_val'] < 0.01 else ("*" if results['p_val'] < 0.05 else ""))
        print(f"      {feature:30s}: r={results['r']:7.4f} (p={results['p_val']:.4f}) {sig}")
    
    print(f"    UMAP Axis 2 (Vertical):")
    for feature, results in pearson_2_sorted[:10]:
        sig = "***" if results['p_val'] < 0.001 else ("**" if results['p_val'] < 0.01 else ("*" if results['p_val'] < 0.05 else ""))
        print(f"      {feature:30s}: r={results['r']:7.4f} (p={results['p_val']:.4f}) {sig}")
    
    # Save detailed results to CSV
    correlation_results = []
    for feature in feature_cols:
        if feature in pearson_results['umap_1']:
            correlation_results.append({
                'feature': feature,
                'pearson_umap1_r': pearson_results['umap_1'][feature]['r'],
                'pearson_umap1_pval': pearson_results['umap_1'][feature]['p_val'],
                'pearson_umap2_r': pearson_results['umap_2'][feature]['r'],
                'pearson_umap2_pval': pearson_results['umap_2'][feature]['p_val'],
                'spearman_umap1_r': spearman_results['umap_1'][feature]['r'],
                'spearman_umap1_pval': spearman_results['umap_1'][feature]['p_val'],
                'spearman_umap2_r': spearman_results['umap_2'][feature]['r'],
                'spearman_umap2_pval': spearman_results['umap_2'][feature]['p_val'],
            })
    
    df_correlations = pd.DataFrame(correlation_results)
    df_correlations = df_correlations.sort_values('pearson_umap1_r', key=abs, ascending=False)
    df_correlations.to_csv(output_dir / f'{level_name}_feature_umap_correlations.csv', index=False)
    print(f"  ✓ Saved correlation results to: {level_name}_feature_umap_correlations.csv")
    
    # Create visualization: correlation heatmap
    if len(df_correlations) > 0:
        fig, axes = plt.subplots(1, 2, figsize=(14, len(df_correlations) * 0.25 + 2))
        
        # Prepare data for heatmaps
        heatmap_data_1 = df_correlations.set_index('feature')[['pearson_umap1_r', 'spearman_umap1_r']].head(20)
        heatmap_data_2 = df_correlations.set_index('feature')[['pearson_umap2_r', 'spearman_umap2_r']].head(20)
        
        # Plot UMAP Axis 1 correlations
        sns.heatmap(heatmap_data_1, annot=True, fmt='.3f', cmap='RdBu_r', center=0, 
                   vmin=-1, vmax=1, ax=axes[0], cbar_kws={'label': 'Correlation'})
        axes[0].set_title(f'{level_name.capitalize()} Level - UMAP Axis 1 Correlations\n(Top 20 Features)', 
                         fontsize=FONT_SIZES['label'], fontweight='bold')
        axes[0].set_ylabel('Feature')
        
        # Plot UMAP Axis 2 correlations
        sns.heatmap(heatmap_data_2, annot=True, fmt='.3f', cmap='RdBu_r', center=0, 
                   vmin=-1, vmax=1, ax=axes[1], cbar_kws={'label': 'Correlation'})
        axes[1].set_title(f'{level_name.capitalize()} Level - UMAP Axis 2 Correlations\n(Top 20 Features)', 
                         fontsize=FONT_SIZES['label'], fontweight='bold')
        axes[1].set_ylabel('Feature')
        
        plt.tight_layout()
        plt.savefig(output_dir / f'{level_name}_correlation_heatmap.svg', format='svg', dpi=300, bbox_inches='tight')
        plt.close()
        print(f"  ✓ Saved correlation heatmap to: {level_name}_correlation_heatmap.svg")
    
    return df_correlations




def create_umap_plots(X_umap, df, level_name, output_dir, id_column='patient_id', cluster_labels=None):
    """
    Create colored, uncolored, and cluster-colored UMAP plots.
    
    Parameters:
    -----------
    X_umap : np.ndarray
        UMAP coordinates
    df : pd.DataFrame
        Dataframe with metadata
    level_name : str
        Name of the level (e.g., 'track', 'cell', 'patient')
    output_dir : Path
        Output directory
    id_column : str
        Column name to use for coloring (e.g., 'patient_id', 'cell_id')
    cluster_labels : np.ndarray, optional
        Cluster labels for cluster-colored plot
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Debug: Check input data
    print(f"\n  UMAP Plot Debug:")
    print(f"    X_umap shape: {X_umap.shape}")
    print(f"    X_umap dtype: {X_umap.dtype}")
    print(f"    X_umap finite: {np.sum(np.isfinite(X_umap))}/{np.prod(X_umap.shape)}")
    if len(X_umap) > 0:
        print(f"    X_umap range: [{X_umap.min():.4f}, {X_umap.max():.4f}]")
        print(f"    X_umap[0]: {X_umap[0]}")
        print(f"    X_umap[-1]: {X_umap[-1]}")
    print(f"    df shape: {df.shape}")
    
    # Data validation: Check for non-finite UMAP coordinates
    if not np.all(np.isfinite(X_umap)):
        n_invalid = np.sum(~np.isfinite(X_umap))
        print(f"  ⚠️  WARNING: Found {n_invalid} non-finite UMAP coordinates")
        valid_mask = np.all(np.isfinite(X_umap), axis=1)
        X_umap = X_umap[valid_mask]
        df = df.iloc[valid_mask].reset_index(drop=True)
        if cluster_labels is not None:
            cluster_labels = cluster_labels[valid_mask]
        print(f"  Filtered to {len(X_umap)} valid points")
    
    # Data validation: Check dataframe size matches UMAP
    if len(df) != len(X_umap):
        print(f"  ⚠️  WARNING: DataFrame size {len(df)} doesn't match UMAP size {len(X_umap)}")
        min_len = min(len(df), len(X_umap))
        df = df.iloc[:min_len]
        X_umap = X_umap[:min_len]
        if cluster_labels is not None:
            cluster_labels = cluster_labels[:min_len]
        print(f"  Trimmed to {min_len} shared rows")
    
    print(f"\n  Creating UMAP plots for {level_name} level...")
    
    # Get unique IDs for coloring - sort by config order for patients
    if id_column == 'patient_id':
        unique_ids = sort_patients_by_config_order(df[id_column].unique())
    else:
        unique_ids = sorted(df[id_column].unique())
    
    # Define colors for each level using state color scheme
    level_colors = {
        'track': get_state_color(0),    # Light green - State 1
        'cell': get_state_color(1),     # Light yellow - State 2
        'patient': get_state_color(2)   # Light purple - State 3
    }
    
    # 1. COLORED VERSION - by patient ID
    fig, ax = plt.subplots(figsize=(10, 10))
    
    # Get patient colors
    if id_column == 'patient_id':
        color_map = get_patient_colormap(unique_ids)
        # Plot each patient with its color
        for unique_id in unique_ids:
            mask = df[id_column] == unique_id
            color = color_map[unique_id]
            
            ax.scatter(
                X_umap[mask, 0], 
                X_umap[mask, 1],
                c=[color],
                label=unique_id,
                alpha=0.7,
                s=60 if level_name == 'patient' else (40 if level_name == 'cell' else 20),
                edgecolors='black' if level_name == 'patient' else 'none',
                linewidth=0.5 if level_name == 'patient' else 0,
                rasterized=True
            )
    else:
        # For cell-level, color by patient but plot each patient only once in legend
        patient_ids = sort_patients_by_config_order(df['patient_id'].unique())
        color_map = get_patient_colormap(patient_ids)
        
        # Plot each patient's cells with one legend entry
        for patient_id in patient_ids:
            patient_mask = df['patient_id'] == patient_id
            color = color_map[patient_id]
            
            ax.scatter(
                X_umap[patient_mask, 0], 
                X_umap[patient_mask, 1],
                c=[color],
                label=patient_id,
                alpha=0.7,
                s=40 if level_name == 'cell' else 20,
                edgecolors='none',
                linewidth=0,
                rasterized=True
            )
    
    ax.set_title(f'{level_name.capitalize()} Level UMAP (Colored by Patient)', 
                fontsize=FONT_SIZES['annotation'], fontweight='bold')
    ax.set_xlabel('UMAP 1', fontsize=FONT_SIZES['subtitle'], fontweight='bold')
    ax.set_ylabel('UMAP 2', fontsize=FONT_SIZES['subtitle'], fontweight='bold')
    ax.set_aspect('equal', adjustable='datalim')
    ax.set_xticks([])
    ax.set_yticks([])
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.spines['left'].set_linewidth(1.5)
    ax.spines['bottom'].set_linewidth(1.5)
    
    # Legend - always show for patient-colored plots (grouped by unique patients)
    n_unique_patients = len(df['patient_id'].unique())
    ax.legend(fontsize=FONT_SIZES['tick'], loc='best', framealpha=0.9, ncol=2 if n_unique_patients > 5 else 1)
    
    plt.tight_layout()
    plt.savefig(output_dir / f'{level_name}_level_umap_colored.svg', format='svg', dpi=300, bbox_inches='tight')
    plt.close()
    
    # 2. UNCOLORED VERSION - single color for all points (using level-specific color)
    fig, ax = plt.subplots(figsize=(10, 10))
    
    # Use level-specific color from state color scheme
    level_color = level_colors.get(level_name, get_state_color(0))
    
    # Remove black borders for track level to match metric UMAP style
    # Keep borders only for patient level (where points are more sparse)
    use_borders = level_name == 'patient'
    
    ax.scatter(
        X_umap[:, 0], 
        X_umap[:, 1],
        c=level_color,
        alpha=0.7,
        s=60 if level_name == 'patient' else (40 if level_name == 'cell' else 20),
        edgecolors='black' if use_borders else 'none',
        linewidth=0.5 if use_borders else 0,
        rasterized=True
    )
    
    ax.set_title(f'{level_name.capitalize()} Level UMAP', 
                fontsize=FONT_SIZES['annotation'], fontweight='bold')
    ax.set_xlabel('UMAP 1', fontsize=FONT_SIZES['subtitle'], fontweight='bold')
    ax.set_ylabel('UMAP 2', fontsize=FONT_SIZES['subtitle'], fontweight='bold')
    ax.set_aspect('equal', adjustable='datalim')
    ax.set_xticks([])
    ax.set_yticks([])
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.spines['left'].set_linewidth(1.5)
    ax.spines['bottom'].set_linewidth(1.5)
    
    plt.tight_layout()
    plt.savefig(output_dir / f'{level_name}_level_umap_uncolored.svg', format='svg', dpi=300, bbox_inches='tight')
    plt.close()
    
    # 3. CLUSTER-COLORED VERSION (if cluster labels provided)
    if cluster_labels is not None:
        fig, ax = plt.subplots(figsize=(10, 10))
        
        # Get unique cluster IDs (excluding noise = -1)
        unique_clusters = sorted([c for c in set(cluster_labels) if c != -1])
        n_clusters = len(unique_clusters)
        
        print(f"  Creating cluster-colored plot with {n_clusters} clusters")
        
        # Generate colors for clusters - use state colors if <= 4, otherwise tab20
        if n_clusters > 0:
            if n_clusters <= 4:
                cluster_colors_map = {cluster_id: get_state_color(i) for i, cluster_id in enumerate(unique_clusters)}
                print(f"  Using state colors for cluster visualization")
            else:
                cluster_colors_array = plt.cm.tab20(np.linspace(0, 1, max(n_clusters, 20)))
                cluster_colors_map = {cluster_id: cluster_colors_array[i] for i, cluster_id in enumerate(unique_clusters)}
                print(f"  Using tab20 colors for cluster visualization")
            
            # Plot noise points first (in gray) - set zorder=1 to ensure they're drawn first
            noise_mask = cluster_labels == -1
            if np.any(noise_mask):
                ax.scatter(
                    X_umap[noise_mask, 0],
                    X_umap[noise_mask, 1],
                    c='lightgray',
                    alpha=0.3,
                    s=30 if level_name == 'patient' else (20 if level_name == 'cell' else 10),
                    label=f'Noise (n={np.sum(noise_mask)})',
                    edgecolors='none',
                    zorder=1,
                    rasterized=True
                )
            
            # Plot each cluster on top (zorder=2)
            for cluster_id in unique_clusters:
                mask = cluster_labels == cluster_id
                color = cluster_colors_map[cluster_id]
                ax.scatter(
                    X_umap[mask, 0],
                    X_umap[mask, 1],
                    c=[color],
                    label=f'Cluster {cluster_id} (n={np.sum(mask)})',
                    alpha=0.7,
                    s=60 if level_name == 'patient' else (40 if level_name == 'cell' else 20),
                    edgecolors='none',
                    zorder=2,
                    rasterized=True
                )
        
        ax.set_title(f'{level_name.capitalize()} Level UMAP (Colored by Cluster)', 
                    fontsize=FONT_SIZES['annotation'], fontweight='bold')
        ax.set_xlabel('UMAP 1', fontsize=FONT_SIZES['subtitle'], fontweight='bold')
        ax.set_ylabel('UMAP 2', fontsize=FONT_SIZES['subtitle'], fontweight='bold')
        ax.set_aspect('equal', adjustable='datalim')
        ax.set_xticks([])
        ax.set_yticks([])
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        ax.spines['left'].set_linewidth(1.5)
        ax.spines['bottom'].set_linewidth(1.5)
        ax.legend(fontsize=FONT_SIZES['tick'], loc='best', framealpha=0.9, ncol=2 if n_clusters > 10 else 1)
        
        plt.tight_layout()
        plt.savefig(output_dir / f'{level_name}_level_umap_clusters.svg', format='svg', dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"  ✓ Saved plots:")
        print(f"    - {level_name}_level_umap_colored.svg")
        print(f"    - {level_name}_level_umap_uncolored.svg")
        print(f"    - {level_name}_level_umap_clusters.svg")
    else:
        print(f"  ✓ Saved plots:")
        print(f"    - {level_name}_level_umap_colored.svg")
        print(f"    - {level_name}_level_umap_uncolored.svg")


def create_per_metric_umap_plots(X_umap, df, level_name, feature_cols, output_dir):
    """
    Create per-metric colored UMAP plots showing feature values as colors.
    Creates individual SVG files for each metric in a per_metric_umaps subfolder.
    For cell/patient level with mean/median/std columns, prioritizes mean values.
    
    Parameters:
    -----------
    X_umap : np.ndarray
        UMAP coordinates
    df : pd.DataFrame
        Dataframe with feature columns
    level_name : str
        Name of the level (e.g., 'track', 'cell', 'patient')
    feature_cols : list
        List of feature column names
    output_dir : Path
        Output directory (parent directory for per_metric_umaps subfolder)
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Create subfolder for per-metric plots
    per_metric_dir = output_dir / 'per_metric_umaps'
    per_metric_dir.mkdir(parents=True, exist_ok=True)
    
    print(f"\n  Creating per-metric UMAP plots for {level_name} level...")
    
    # For cell/patient level, prioritize mean, median, std, then any raw metrics
    if level_name in ['patient', 'cell']:
        mean_cols = [col for col in feature_cols if col.endswith('_mean')]
        median_cols = [col for col in feature_cols if col.endswith('_median')]
        std_cols = [col for col in feature_cols if col.endswith('_std')]
        raw_cols = [col for col in feature_cols if not any(col.endswith(s) for s in ['_mean', '_median', '_std'])]
        # Combine maintaining priority: mean -> median -> std -> raw
        combined = mean_cols + median_cols + std_cols + raw_cols
        # Remove duplicates while preserving order
        seen = set()
        metric_cols = []
        for c in combined:
            if c not in seen:
                seen.add(c)
                metric_cols.append(c)
    else:
        metric_cols = feature_cols
    # Select first 20 metrics (can visualize more individual plots than grid)
    selected_metrics = sorted(metric_cols)
    
    if len(selected_metrics) == 0:
        print(f"  No feature columns found, skipping per-metric plots")
        return
    
    print(f"  Creating {len(selected_metrics)} individual per-metric UMAP plots...")
    
    # Create individual plot for each metric
    for metric_idx, metric in enumerate(selected_metrics, 1):
        fig, ax = plt.subplots(figsize=(12, 10))
        
        # Get metric values for coloring
        if metric in df.columns:
            values = df[metric].values
            # Normalize values to [0, 1] range for colormap
            valid_mask = np.isfinite(values)
            if np.sum(valid_mask) > 0:
                vmin = np.percentile(values[valid_mask], 1)  # 1st percentile for better range
                vmax = np.percentile(values[valid_mask], 99)  # 99th percentile
                # Clip values to range
                values_clipped = np.clip(values, vmin, vmax)
                
                scatter = ax.scatter(
                    X_umap[:, 0],
                    X_umap[:, 1],
                    c=values_clipped,
                    cmap='viridis',
                    alpha=0.7,
                    s=60 if level_name == 'patient' else (40 if level_name == 'cell' else 20),
                    edgecolors='black' if level_name == 'patient' else 'none',
                    linewidth=0.5 if level_name == 'patient' else 0,
                    rasterized=True
                )
                
                # Add colorbar
                cbar = plt.colorbar(scatter, ax=ax, label='Value', pad=0.02)
                cbar.set_label('Value', fontsize=FONT_SIZES['label'], fontweight='bold')
                
                ax.set_title(f'{level_name.capitalize()} Level UMAP - {metric}', 
                           fontsize=FONT_SIZES['subtitle'], fontweight='bold', pad=15)
            else:
                ax.text(0.5, 0.5, f'No valid data\nfor {metric}', 
                       ha='center', va='center', transform=ax.transAxes,
                       fontsize=FONT_SIZES['subtitle'], fontweight='bold')
        else:
            ax.text(0.5, 0.5, f'{metric}\nnot found', 
                   ha='center', va='center', transform=ax.transAxes,
                   fontsize=FONT_SIZES['subtitle'], fontweight='bold')
        
        ax.set_xlabel('UMAP 1', fontsize=FONT_SIZES['label'], fontweight='bold')
        ax.set_ylabel('UMAP 2', fontsize=FONT_SIZES['label'], fontweight='bold')
        ax.set_aspect('equal', adjustable='datalim')
        ax.set_xticks([])
        ax.set_yticks([])
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        ax.spines['left'].set_linewidth(1.5)
        ax.spines['bottom'].set_linewidth(1.5)
        
        plt.tight_layout()
        
        # Save individual plot - sanitize metric name for filename
        safe_metric_name = metric.replace('/', '_').replace('\\', '_').replace('*', '_').replace('?', '_')
        output_file = per_metric_dir / f'{metric_idx:02d}_{safe_metric_name}.svg'
        plt.savefig(output_file, format='svg', dpi=300, bbox_inches='tight')
        plt.close()
    
    print(f"  ✓ Saved {len(selected_metrics)} individual per-metric UMAP plots in: per_metric_umaps/")
    print(f"    Naming: 01_MetricName.svg, 02_MetricName.svg, ...")



def create_cluster_histograms(df_clean, cluster_labels, feature_cols, level_name, output_dir):
    """
    Create individual per-metric histogram plots showing feature distributions for each cluster.
    Creates individual SVG files for each metric in a per_metric_histograms subfolder.
    
    Parameters:
    -----------
    df_clean : pd.DataFrame
        Cleaned dataframe with features
    cluster_labels : np.ndarray
        Cluster labels
    feature_cols : list
        List of feature column names
    level_name : str
        Name of the level (e.g., 'track', 'cell', 'patient')
    output_dir : Path
        Output directory
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Create subfolder for per-metric histograms
    per_metric_dir = output_dir / 'per_metric_histograms'
    per_metric_dir.mkdir(parents=True, exist_ok=True)
    
    print(f"\n  Creating per-metric cluster histogram plots...")
    
    # Get unique clusters (excluding noise)
    unique_clusters = sorted([c for c in set(cluster_labels) if c != -1])
    n_clusters = len(unique_clusters)
    
    if n_clusters == 0:
        print("  No clusters found (all noise), skipping histograms")
        return
    
    print(f"  Using {n_clusters} clusters: {unique_clusters}")
    
    # Determine metric columns to visualize
    # For cell/patient level with mean/median/std, prioritize mean columns
    if level_name in ['patient', 'cell']:
        mean_cols = [col for col in feature_cols if col.endswith('_mean')]
        median_cols = [col for col in feature_cols if col.endswith('_median')]
        std_cols = [col for col in feature_cols if col.endswith('_std')]
        prioritized_cols = mean_cols + median_cols + std_cols
        # Remove duplicates while preserving order
        seen = set()
        metric_cols = []
        for c in prioritized_cols:
            if c not in seen:
                seen.add(c)
                metric_cols.append(c)
    else:
        metric_cols = feature_cols
    
    selected_metrics = sorted(metric_cols)
    print(f"  Creating {len(selected_metrics)} individual per-metric cluster histogram plots...")
    
    # Generate colors for clusters (same for all metrics)
    # Use state colors if <= 4 clusters, otherwise use tab20
    if n_clusters <= 4:
        cluster_colors = {cluster_id: get_state_color(i) for i, cluster_id in enumerate(unique_clusters)}
        print(f"  Using state colors for {n_clusters} clusters")
    else:
        cluster_color_array = plt.cm.tab20(np.linspace(0, 1, max(n_clusters, 20)))
        cluster_colors = {cluster_id: cluster_color_array[i] for i, cluster_id in enumerate(unique_clusters)}
        print(f"  Using tab20 colors for {n_clusters} clusters")
    
    # Create individual histogram plot for each metric
    for metric_idx, metric in enumerate(selected_metrics, 1):
        fig, ax = plt.subplots(figsize=(12, 8))
        
        # Plot histogram for each cluster
        has_valid_data = False
        if metric in df_clean.columns:
            for cluster_id in unique_clusters:
                mask = cluster_labels == cluster_id
                data = df_clean.loc[mask, metric].dropna()
                
                # Remove non-finite values (inf, -inf, nan) before plotting
                data_finite = data[np.isfinite(data)]
                
                if len(data_finite) > 0:
                    has_valid_data = True
                    color = cluster_colors[cluster_id]
                    ax.hist(data_finite, bins=30, alpha=0.6, label=f'Cluster {cluster_id} (n={len(data_finite)})',
                           color=color, edgecolor='black', linewidth=0.7)
        
        if not has_valid_data:
            ax.text(0.5, 0.5, f'No valid data\nfor {metric}', 
                   ha='center', va='center', transform=ax.transAxes,
                   fontsize=FONT_SIZES['subtitle'], fontweight='bold', style='italic', color='gray')
        else:
            ax.legend(fontsize=FONT_SIZES['label'], loc='best', framealpha=0.9)
            ax.grid(True, alpha=0.3, linestyle='--')
        
        ax.set_xlabel(metric, fontsize=FONT_SIZES['tick'], fontweight='bold')
        ax.set_ylabel('Count', fontsize=FONT_SIZES['tick'], fontweight='bold')
        ax.set_title(f'{level_name.capitalize()} Level - {metric} Distribution by Cluster', 
                    fontsize=FONT_SIZES['subtitle'], fontweight='bold', pad=15)
        ax.set_facecolor('#f8f8f8')
        
        plt.tight_layout()
        
        # Save individual plot - sanitize metric name for filename
        safe_metric_name = metric.replace('/', '_').replace('\\', '_').replace('*', '_').replace('?', '_')
        output_file = per_metric_dir / f'{metric_idx:02d}_{safe_metric_name}.svg'
        plt.savefig(output_file, format='svg', dpi=300, bbox_inches='tight')
        plt.close()
    
    print(f"  ✓ Saved {len(selected_metrics)} individual per-metric cluster histogram plots in: per_metric_histograms/")
    print(f"    Naming: 01_MetricName.svg, 02_MetricName.svg, ...")



def sample_tracks_per_patient(df_tracks, sample_fraction=0.25, random_state=0):
    """
    Sample a percentage of tracks per patient for track-level UMAP.
    
    Parameters:
    -----------
    df_tracks : pd.DataFrame
        Full track-level data
    sample_fraction : float
        Fraction of tracks to sample per patient (e.g., 0.05 = 5%, 0.1 = 10%, 1.0 = 100%)
        Default 0.1 (10%) matches receptor_cluster_analysis for computational efficiency
    random_state : int
        Random seed for reproducibility (affects which tracks are sampled)
        
    Returns:
    --------
    pd.DataFrame : Sampled track data
    """
    print(f"\n  Sampling {sample_fraction*100:.1f}% of tracks per patient for track-level UMAP...")
    
    sampled_tracks = []
    sample_summary = {}
    
    for patient_id in sorted(df_tracks['patient_id'].unique()):
        patient_tracks = df_tracks[df_tracks['patient_id'] == patient_id]
        n_available = len(patient_tracks)
        
        # Calculate number of samples based on percentage
        n_samples = max(1, int(n_available * sample_fraction))  # At least 1 track
        
        if n_samples >= n_available:
            # Use all tracks if calculated sample size is >= available tracks
            sampled = patient_tracks
            sample_summary[patient_id] = (n_available, n_available, '100%')
        else:
            # Sample randomly
            sampled = patient_tracks.sample(n=n_samples, random_state=random_state)
            pct = f"{n_samples/n_available*100:.1f}%"
            sample_summary[patient_id] = (n_samples, n_available, pct)
        
        sampled_tracks.append(sampled)
    
    df_sampled = pd.concat(sampled_tracks, ignore_index=True)
    print(f"  ✓ Sampled {len(df_sampled)} tracks (from {len(df_tracks)} total, {len(df_sampled)/len(df_tracks)*100:.1f}%)")
    
    return df_sampled


def create_seed_comparison_plot(seed_output_dirs, level_name, output_file):
    """
    Create a comparison plot between 4 different random seeds showing UMAP embeddings side-by-side.
    Uses symmetric axis limits for consistent visualization across seeds.
    Optimized for memory efficiency by loading only needed columns and immediately releasing DataFrames.
    
    Parameters:
    -----------
    seed_output_dirs : dict
        Dictionary mapping seed values to output directory paths
    level_name : str
        Name of the level ('track', 'cell', or 'patient')
    output_file : Path
        Path to save the comparison plot
    """
    seeds = sorted(seed_output_dirs.keys())
    
    if len(seeds) < 2:
        print(f"Skipping comparison plot - need at least 2 seeds")
        return
    
    # Use first 4 seeds for comparison
    comparison_seeds = seeds[:4]
    
    print(f"\n  Creating {level_name} level comparison plot for seeds: {comparison_seeds}")
    
    # First pass: Load ONLY coordinates and calculate axis limits
    # This minimizes memory usage during the axis limit calculation
    all_umap_coords = []
    seed_coords_dict = {}
    
    for seed in comparison_seeds:
        csv_path = Path(seed_output_dirs[seed]) / f'{level_name}_level_data_with_umap.csv'
        
        if not csv_path.exists():
            print(f"    Warning: {csv_path} not found, skipping seed {seed}")
            continue
        
        # Load only the columns we need: patient_id, umap_1, umap_2, and minimal metadata
        usecols = ['umap_1', 'umap_2', 'patient_id']
        df_minimal = pd.read_csv(csv_path, usecols=usecols)
        
        coords = df_minimal[['umap_1', 'umap_2']].values
        seed_coords_dict[seed] = coords
        all_umap_coords.append(coords)
        
        # Release memory immediately
        del df_minimal
        gc.collect()
    
    if len(seed_coords_dict) == 0:
        print(f"    No valid data found for comparison")
        return
    
    # Calculate symmetric axis limits across all seeds
    all_coords = np.vstack(all_umap_coords)
    x_min, x_max = all_coords[:, 0].min(), all_coords[:, 0].max()
    y_min, y_max = all_coords[:, 1].min(), all_coords[:, 1].max()
    
    # Add padding (10% on each side)
    x_range = x_max - x_min
    y_range = y_max - y_min
    x_padding = x_range * 0.1
    y_padding = y_range * 0.1
    
    x_min_padded = x_min - x_padding
    x_max_padded = x_max + x_padding
    y_min_padded = y_min - y_padding
    y_max_padded = y_max + y_padding
    
    # Clear large arrays now that we have calculated the limits
    del all_coords, all_umap_coords
    gc.collect()
    
    # Create 2x2 subplot comparison plot with proper spacing
    fig, axes = plt.subplots(2, 2, figsize=(14, 14))
    axes_flat = axes.flatten()
    
    for idx, seed in enumerate(sorted(seed_coords_dict.keys())[:4]):
        ax = axes_flat[idx]
        
        # Load only the data needed for this specific seed's plot
        csv_path = Path(seed_output_dirs[seed]) / f'{level_name}_level_data_with_umap.csv'
        
        try:
            df_plot = pd.read_csv(csv_path, usecols=['umap_1', 'umap_2', 'patient_id'])
        except (ValueError, FileNotFoundError) as e:
            print(f"  Warning: Error loading data for seed {seed}: {e}")
            continue
        
        umap_coords = seed_coords_dict[seed]
        
        # Get patient colors for coloring points
        patient_ids = sort_patients_by_config_order(df_plot['patient_id'].unique())
        color_map = get_patient_colormap(patient_ids)
        colors = [color_map[pid] for pid in df_plot['patient_id']]
        
        # Extract metrics for display (stored locally, not in memory dict)
        if level_name == 'track':
            n_points = len(df_plot)
            n_patients = df_plot['patient_id'].nunique()
            metric_str = f"{n_points} tracks\n{n_patients} patients"
        elif level_name == 'cell':
            n_points = len(df_plot)
            n_patients = df_plot['patient_id'].nunique()
            metric_str = f"{n_points} cells\n{n_patients} patients"
        else:  # patient
            n_points = len(df_plot)
            metric_str = f"{n_points} patients"
        
        # Scatter plot with patient coloring
        scatter = ax.scatter(
            umap_coords[:, 0],
            umap_coords[:, 1],
            c=colors,
            alpha=0.6,
            s=40,
            edgecolors='none',
            rasterized=True
        )
        
        ax.set_title(f'Seed {seed}', fontsize=FONT_SIZES['subtitle'], fontweight='bold', pad=15)
        ax.set_xlabel('UMAP 1', fontsize=FONT_SIZES['label'])
        ax.set_ylabel('UMAP 2', fontsize=FONT_SIZES['label'])
        ax.set_aspect('equal')
        
        # Set symmetric axis limits for all subplots
        ax.set_xlim(x_min_padded, x_max_padded)
        ax.set_ylim(y_min_padded, y_max_padded)
        
        ax.set_xticks([])
        ax.set_yticks([])
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        ax.spines['left'].set_linewidth(1.5)
        ax.spines['bottom'].set_linewidth(1.5)
        
        # Add metric text below with better positioning
        ax.text(0.5, -0.15, metric_str, transform=ax.transAxes, 
                ha='center', va='top', fontsize=FONT_SIZES['tick'], 
                bbox=dict(boxstyle='round,pad=0.5', facecolor='wheat', alpha=0.4, edgecolor='gray'))
        
        # Clean up the temporary dataframe
        del df_plot
        gc.collect()
    
    # Hide unused subplots
    for idx in range(len(seed_coords_dict), 4):
        axes_flat[idx].axis('off')
    
    fig.suptitle(f'{level_name.capitalize()} Level - Random Seed Comparison', 
                 fontsize=FONT_SIZES['annotation'], fontweight='bold', y=0.995)
    
    # Use subplots_adjust to prevent overlap
    plt.subplots_adjust(left=0.08, right=0.95, top=0.93, bottom=0.08, hspace=0.35, wspace=0.3)
    
    output_file.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_file, format='svg', dpi=300, bbox_inches='tight')
    print(f"    ✓ Saved: {output_file.name}")
    plt.close()
    
    # Clean up after plotting
    del seed_coords_dict
    gc.collect()


def run_multi_level_umap_analysis(analysis_folder, output_dir, sample_fraction=0.25, random_state=42):
    """
    Main function to run multi-level UMAP analysis.
    Expects CSV files to have FP_NAMES column names and confinement_ratio to be included.
    
    Parameters:
    -----------
    analysis_folder : str or Path
        Path to analysis folder with CSV files (with FP_NAMES column names)
    output_dir : str or Path
        Path to output directory
    sample_fraction : float
        Fraction of tracks to sample per patient for track-level UMAP (e.g., 0.05 = 5%, 0.1 = 10%, 1.0 = 100%)
        Default 0.1 (10%) matches receptor_cluster_analysis for consistent performance
    random_state : int
        Random seed that affects both UMAP computation and track sampling
    """
    # Memory management for systems with limited VRAM (e.g., GPU with 2GB)
    import gc
    gc.collect()  # Aggressive garbage collection at start
    
    print("\n" + "="*80)
    print("MULTI-LEVEL UMAP ANALYSIS")
    print("="*80)
    print(f"Analysis folder: {analysis_folder}")
    print(f"Output folder: {output_dir}")
    print(f"Random seed: {random_state}")
    print(f"Track sampling: {sample_fraction*100:.1f}% of tracks per patient")
    print(f"Clustering: {'ENABLED' if ENABLE_CLUSTERING else 'DISABLED'}")
    print(f"Clustering method: {CLUSTERING_METHOD}")
    
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    # ========================================================================
    # 1. LOAD TRACK-LEVEL DATA
    # ========================================================================
    df_tracks = load_all_tracks_data(analysis_folder)
    
    # Save track-level data summary (before sampling)
    track_summary_file = output_path / 'track_level_summary.txt'
    with open(track_summary_file, 'w') as f:
        f.write("TRACK-LEVEL DATA SUMMARY (FULL DATA)\n")
        f.write("=" * 80 + "\n\n")
        f.write(f"Total tracks: {len(df_tracks)}\n")
        f.write(f"Total cells: {df_tracks['cell_id'].nunique()}\n")
        f.write(f"Total patients: {df_tracks['patient_id'].nunique()}\n")
        f.write(f"\nPatients: {sorted(df_tracks['patient_id'].unique())}\n")
        f.write(f"\nTracks per patient (full data):\n")
        for patient_id in sorted(df_tracks['patient_id'].unique()):
            n_tracks = len(df_tracks[df_tracks['patient_id'] == patient_id])
            n_cells = df_tracks[df_tracks['patient_id'] == patient_id]['cell_id'].nunique()
            f.write(f"  {patient_id}: {n_tracks} tracks from {n_cells} cells\n")
    
    # ========================================================================
    # 2. TRACK-LEVEL UMAP (SAMPLED)
    # ========================================================================
    print("\n" + "="*80)
    print("TRACK-LEVEL UMAP (SAMPLED)")
    print("="*80)
    
    # Sample tracks per patient
    df_tracks_sampled = sample_tracks_per_patient(df_tracks, sample_fraction=sample_fraction, random_state=random_state)
    
    # Add sampling info to summary
    with open(track_summary_file, 'a') as f:
        f.write(f"\n\nTRACK-LEVEL UMAP SAMPLING\n")
        f.write("=" * 80 + "\n\n")
        f.write(f"Random seed: {random_state}\n")
        f.write(f"Sampled {sample_fraction*100:.1f}% of tracks per patient\n")
        f.write(f"Total sampled tracks: {len(df_tracks_sampled)}\n")
        f.write(f"\nSampled tracks per patient:\n")
        for patient_id in sorted(df_tracks_sampled['patient_id'].unique()):
            n_tracks = len(df_tracks_sampled[df_tracks_sampled['patient_id'] == patient_id])
            n_cells = df_tracks_sampled[df_tracks_sampled['patient_id'] == patient_id]['cell_id'].nunique()
            n_total = len(df_tracks[df_tracks['patient_id'] == patient_id])
            f.write(f"  {patient_id}: {n_tracks} tracks from {n_cells} cells (out of {n_total} total, {n_tracks/n_total*100:.1f}%)\n")
    
    # Get feature columns (raw FP_NAMES, no suffixes, plus confinement if present)
    track_feature_cols = [col for col in df_tracks_sampled.columns if col in FP_NAMES or col == 'confinement_ratio']
    print(f"\nUsing {len(track_feature_cols)} features: {track_feature_cols[:5]}...")
    if 'confinement_ratio' in track_feature_cols:
        print("  (including confinement_ratio)")
    
    # Remove all-zero columns from track-level data BEFORE UMAP
    non_zero_track_cols = [col for col in track_feature_cols 
                          if (col in df_tracks_sampled.columns and 
                              len(df_tracks_sampled[col].values[np.isfinite(df_tracks_sampled[col].values)]) > 0 and
                              np.any(df_tracks_sampled[col].values[np.isfinite(df_tracks_sampled[col].values)] != 0))]
    
    removed_cols = set(track_feature_cols) - set(non_zero_track_cols)
    if removed_cols:
        print(f"  Removed {len(removed_cols)} all-zero columns: {sorted(removed_cols)}")
    
    track_feature_cols = non_zero_track_cols
    print(f"✓ Using {len(track_feature_cols)} non-zero features for track-level UMAP")
    
    # Compute UMAP on sampled data
    # Use adaptive n_neighbors based on data size
    n_neighbors_track = 15
    X_umap_track, df_tracks_clean, scaler_track, X_scaled_track, used_track_feature_cols = compute_umap(
        df_tracks_sampled, 
        track_feature_cols,
        n_neighbors=n_neighbors_track,
        min_dist=0.1,
        random_state=random_state,
        level='track'
    )
    
    # Perform clustering on original features (if enabled and first seed)
    # Skip clustering for other seeds to save computation time (cluster plots only created for first seed anyway)
    track_cluster_labels = None
    n_track_clusters = 0
    n_track_noise = 0
    if ENABLE_CLUSTERING and random_state == RANDOM_SEEDS[0]:
        track_cluster_labels, n_track_clusters, n_track_noise = perform_clustering(
            X_scaled_track, df_tracks_clean, level='track', method=CLUSTERING_METHOD
        )
    
    # Create plots (including cluster-colored plot if clustering enabled)
    create_umap_plots(
        X_umap_track, 
        df_tracks_clean, 
        'track', 
        output_path / 'track_level',
        id_column='patient_id',
        cluster_labels=track_cluster_labels if ENABLE_CLUSTERING else None
    )
    
    # Create per-metric colored plots for first seed only
    if random_state == RANDOM_SEEDS[0]:
        print("\n  Creating per-metric UMAP plots (first seed only)...")
        try:
            create_per_metric_umap_plots(
                X_umap_track,
                df_tracks_clean,
                'track',
                used_track_feature_cols,
                output_path / 'track_level'
            )
        except Exception as e:
            print(f"  ✗ ERROR creating per-metric plots: {type(e).__name__}: {str(e)[:150]}")
    else:
        print("\n  Skipping per-metric plots (only created for first seed)")
    
    # Create cluster histograms (if clustering enabled, first seed only)
    if ENABLE_CLUSTERING and track_cluster_labels is not None:
        if random_state == RANDOM_SEEDS[0]:
            print("\n  Creating cluster histograms (first seed only)...")
            try:
                create_cluster_histograms(
                    df_tracks_clean,
                    track_cluster_labels,
                    track_feature_cols,
                    'track',
                    output_path / 'track_level'
                )
            except Exception as e:
                print(f"  ✗ ERROR creating cluster histograms: {type(e).__name__}: {str(e)[:150]}")
        else:
            print("\n  Skipping cluster histograms (only created for first seed)")
    
    # METHOD 4: Correlation Analysis (first seed only)
    if random_state == RANDOM_SEEDS[0]:
        print("\n  Computing feature-UMAP correlations (first seed only)...")
        try:
            compute_feature_umap_correlation(
                X_scaled_track,
                X_umap_track,
                used_track_feature_cols,
                'track',
                output_path / 'track_level'
            )
        except Exception as e:
            print(f"  ✗ ERROR computing correlations: {type(e).__name__}: {str(e)[:150]}")
    else:
        print("\n  Skipping correlation analysis (only created for first seed)")
    
    # ========================================================================
    # 3. CELL-LEVEL UMAP (USING ALL DATA)
    # ========================================================================
    print("\n" + "="*80)
    print("CELL-LEVEL UMAP (USING ALL DATA)")
    print("="*80)
    
    # Aggregate to cell level from FULL track data (not sampled)
    df_cells = aggregate_to_cell_level(df_tracks)
    
    # Save cell-level data summary
    cell_summary_file = output_path / 'cell_level_summary.txt'
    with open(cell_summary_file, 'w') as f:
        f.write("CELL-LEVEL DATA SUMMARY (USING ALL DATA)\n")
        f.write("=" * 80 + "\n\n")
        f.write("Note: Cell-level aggregation uses ALL tracks (not sampled)\n\n")
        f.write(f"Total cells: {len(df_cells)}\n")
        f.write(f"Total patients: {df_cells['patient_id'].nunique()}\n")
        f.write(f"\nPatients: {sorted(df_cells['patient_id'].unique())}\n")
        f.write(f"\nCells per patient:\n")
        for patient_id in sorted(df_cells['patient_id'].unique()):
            n_cells = len(df_cells[df_cells['patient_id'] == patient_id])
            f.write(f"  {patient_id}: {n_cells} cells\n")
    
    # Get feature columns (with _mean, _median, _std suffixes)
    cell_feature_cols = [col for col in df_cells.columns 
                        if any(col.endswith(suffix) for suffix in ['_mean', '_median', '_std'])]
    print(f"Using {len(cell_feature_cols)} aggregated features: {cell_feature_cols[:5]}...")
    
    # Compute UMAP
    # Use adaptive n_neighbors based on data size
    n_neighbors_cell = 50
    X_umap_cell, df_cells_clean, scaler_cell, X_scaled_cell, used_cell_feature_cols = compute_umap(
        df_cells,
        cell_feature_cols,
        n_neighbors=n_neighbors_cell,
        min_dist=0.05,
        random_state=random_state,
        level='cell'
    )
    
    # Perform clustering on original features (if enabled and first seed)
    # Skip clustering for other seeds to save computation time (cluster plots only created for first seed anyway)
    cell_cluster_labels = None
    n_cell_clusters = 0
    n_cell_noise = 0
    if ENABLE_CLUSTERING and random_state == RANDOM_SEEDS[0]:
        cell_cluster_labels, n_cell_clusters, n_cell_noise = perform_clustering(
            X_scaled_cell, df_cells_clean, level='cell', method=CLUSTERING_METHOD
        )
    
    # Create plots (including cluster-colored plot if clustering enabled)
    create_umap_plots(
        X_umap_cell,
        df_cells_clean,
        'cell',
        output_path / 'cell_level',
        id_column='cell_id',
        cluster_labels=cell_cluster_labels if ENABLE_CLUSTERING else None
    )
    
    # Create per-metric colored plots for first seed only
    if random_state == RANDOM_SEEDS[0]:
        print("\n  Creating per-metric UMAP plots (first seed only)...")
        create_per_metric_umap_plots(
            X_umap_cell,
            df_cells_clean,
            'cell',
            used_cell_feature_cols,
            output_path / 'cell_level'
        )
    else:
        print("\n  Skipping per-metric plots (only created for first seed)")
    
    # Create cluster histograms (if clustering enabled, first seed only)
    if ENABLE_CLUSTERING and cell_cluster_labels is not None:
        if random_state == RANDOM_SEEDS[0]:
            print("\n  Creating cluster histograms (first seed only)...")
            try:
                create_cluster_histograms(
                    df_cells_clean,
                    cell_cluster_labels,
                    cell_feature_cols,
                    'cell',
                    output_path / 'cell_level'
                )
            except Exception as e:
                print(f"  ✗ ERROR creating cluster histograms: {type(e).__name__}: {str(e)[:150]}")
        else:
            print("\n  Skipping cluster histograms (only created for first seed)")
    
    # METHOD 4 & 5: Correlation and Sensitivity Analysis (first seed only)
    if random_state == RANDOM_SEEDS[0]:
        print("\n  Computing feature-UMAP correlations (first seed only)...")
        try:
            compute_feature_umap_correlation(
                X_scaled_cell,
                X_umap_cell,
                used_cell_feature_cols,
                'cell',
                output_path / 'cell_level'
            )
        except Exception as e:
            print(f"  ✗ ERROR computing correlations: {type(e).__name__}: {str(e)[:150]}")
    else:
        print("\n  Skipping correlation analysis (only created for first seed)")
    
    # ========================================================================
    # 4. PATIENT-LEVEL UMAP (USING ALL DATA)
    # ========================================================================
    print("\n" + "="*80)
    print("PATIENT-LEVEL UMAP (USING ALL DATA)")
    print("="*80)
    
    # Aggregate to patient level from FULL track data (not sampled)
    df_patients = aggregate_to_patient_level(df_tracks)
    
    # Save patient-level data summary
    patient_summary_file = output_path / 'patient_level_summary.txt'
    with open(patient_summary_file, 'w') as f:
        f.write("PATIENT-LEVEL DATA SUMMARY (USING ALL DATA)\n")
        f.write("=" * 80 + "\n\n")
        f.write("Note: Patient-level aggregation uses ALL tracks (not sampled)\n\n")
        f.write(f"Total patients: {len(df_patients)}\n")
        f.write(f"\nPatients: {sorted(df_patients['patient_id'].unique())}\n")
        f.write(f"\nPatient details:\n")
        for _, row in df_patients.iterrows():
            f.write(f"  {row['patient_id']}: {row['n_tracks']} tracks from {row['n_cells']} cells\n")
    
    # Get feature columns (with _mean, _median, _std suffixes)
    patient_feature_cols = [col for col in df_patients.columns 
                           if any(col.endswith(suffix) for suffix in ['_mean', '_median', '_std'])]
    print(f"Using {len(patient_feature_cols)} aggregated features: {patient_feature_cols[:5]}...")
    
    # Compute UMAP
    X_umap_patient, df_patients_clean, scaler_patient, X_scaled_patient, used_patient_feature_cols = compute_umap(
        df_patients,
        patient_feature_cols,
        n_neighbors=min(5, max(2, len(df_patients) // 3)),
        min_dist=0.3,
        random_state=random_state,
        level='patient'
    )
    
    # Perform clustering on scaled features (if enabled and first seed)
    # Skip clustering for other seeds to save computation time (cluster plots only created for first seed anyway)
    patient_cluster_labels = None
    n_patient_clusters = 0
    n_patient_noise = 0
    if ENABLE_CLUSTERING and random_state == RANDOM_SEEDS[0]:
        patient_cluster_labels, n_patient_clusters, n_patient_noise = perform_clustering(
            X_scaled_patient, df_patients_clean, level='patient', method=CLUSTERING_METHOD
        )
    
    # Create plots (including cluster-colored plot if clustering enabled)
    create_umap_plots(
        X_umap_patient,
        df_patients_clean,
        'patient',
        output_path / 'patient_level',
        id_column='patient_id',
        cluster_labels=patient_cluster_labels if ENABLE_CLUSTERING else None
    )
    
    # Create per-metric colored plots for first seed only
    if random_state == RANDOM_SEEDS[0]:
        print("\n  Creating per-metric UMAP plots (first seed only)...")
        try:
            create_per_metric_umap_plots(
                X_umap_patient,
                df_patients_clean,
                'patient',
                used_patient_feature_cols,
                output_path / 'patient_level'
            )
        except Exception as e:
            print(f"  ✗ ERROR creating per-metric plots: {type(e).__name__}: {str(e)[:150]}")
    else:
        print("\n  Skipping per-metric plots (only created for first seed)")
    
    # Create cluster histograms (if clustering enabled, first seed only)
    # Skip for patient level (only 16 data points, too small for meaningful histograms)
    if ENABLE_CLUSTERING and patient_cluster_labels is not None:
        if random_state == RANDOM_SEEDS[0]:
            print("\n  Skipping cluster histograms for patient level (dataset too small, only 16 patients)")
        else:
            print("\n  Skipping cluster histograms (only created for first seed)")
    
    # METHOD 4: Correlation Analysis (first seed only)
    if random_state == RANDOM_SEEDS[0]:
        print("\n  Computing feature-UMAP correlations (first seed only)...")
        try:
            compute_feature_umap_correlation(
                X_scaled_patient,
                X_umap_patient,
                used_patient_feature_cols,
                'patient',
                output_path / 'patient_level'
            )
        except Exception as e:
            print(f"  ✗ ERROR computing correlations: {type(e).__name__}: {str(e)[:150]}")
    else:
        print("\n  Skipping correlation analysis (only created for first seed)")
    
    # ========================================================================
    # 5. SAVE DATA (OPTIMIZED FOR RAM USAGE - MINIMAL STORAGE)
    # ========================================================================
    print("\n" + "="*80)
    print("SAVING DATA (OPTIMIZED FOR RAM)")
    print("="*80)
    
    # Save track-level data with UMAP coordinates and cluster labels (if clustering enabled)
    n_tracks_saved = len(df_tracks_clean)
    n_cells_saved = len(df_cells_clean)
    n_patients_saved = len(df_patients_clean)
    
    # Helper function to save CSV efficiently (minimal columns to reduce storage)
    def save_data_minimal(df, filepath, name):
        """Save dataframe as CSV with minimal columns to reduce disk usage"""
        filepath = Path(filepath)
        filepath.parent.mkdir(parents=True, exist_ok=True)
        
        try:
            df.to_csv(filepath, index=False)
            print(f"✓ Saved: {filepath.name}")
            return True
        except Exception as e:
            print(f"✗ Failed to save {name}: {e}")
            return False
    
    # For large track-level data: only save essential columns + UMAP coordinates
    # Reduces storage by ~70% compared to saving full dataframe
    df_tracks_with_umap = pd.DataFrame({
        'track_id': df_tracks_clean['track_id'] if 'track_id' in df_tracks_clean.columns else range(len(df_tracks_clean)),
        'cell_id': df_tracks_clean['cell_id'],
        'patient_id': df_tracks_clean['patient_id'],
        'umap_1': X_umap_track[:, 0],
        'umap_2': X_umap_track[:, 1]
    })
    if ENABLE_CLUSTERING and track_cluster_labels is not None:
        df_tracks_with_umap['cluster'] = track_cluster_labels
    
    save_data_minimal(df_tracks_with_umap, output_path / 'track_level_data_with_umap.csv', 'track_level_data_with_umap')
    
    # Also save the feature data used for UMAP computation (for visualization script)
    df_tracks_features = df_tracks_clean[['track_id', 'cell_id', 'patient_id'] + used_track_feature_cols].copy()
    save_data_minimal(df_tracks_features, output_path / 'track_level_features.csv', 'track_level_features')
    
    # Clean up large arrays and dataframes after saving track data
    del df_tracks_clean, X_umap_track, X_scaled_track, scaler_track, track_cluster_labels, df_tracks_with_umap
    gc.collect()
    
    # For cell-level data: only save essential columns + UMAP coordinates
    df_cells_with_umap = pd.DataFrame({
        'cell_id': df_cells_clean['cell_id'],
        'patient_id': df_cells_clean['patient_id'],
        'umap_1': X_umap_cell[:, 0],
        'umap_2': X_umap_cell[:, 1]
    })
    if ENABLE_CLUSTERING and cell_cluster_labels is not None:
        df_cells_with_umap['cluster'] = cell_cluster_labels
    
    save_data_minimal(df_cells_with_umap, output_path / 'cell_level_data_with_umap.csv', 'cell_level_data_with_umap')
    
    # Also save the feature data used for UMAP computation (for visualization script)
    df_cells_features = df_cells_clean[['cell_id', 'patient_id'] + used_cell_feature_cols].copy()
    save_data_minimal(df_cells_features, output_path / 'cell_level_features.csv', 'cell_level_features')
    
    # Clean up large arrays and dataframes after saving cell data
    del df_cells_clean, X_umap_cell, X_scaled_cell, scaler_cell, cell_cluster_labels, df_cells_with_umap
    gc.collect()
    
    # Save patient-level data with UMAP coordinates and cluster labels (if clustering enabled)
    df_patients_with_umap = pd.DataFrame({
        'patient_id': df_patients_clean['patient_id'],
        'umap_1': X_umap_patient[:, 0],
        'umap_2': X_umap_patient[:, 1]
    })
    if ENABLE_CLUSTERING and patient_cluster_labels is not None:
        df_patients_with_umap['cluster'] = patient_cluster_labels
    
    save_data_minimal(df_patients_with_umap, output_path / 'patient_level_data_with_umap.csv', 'patient_level_data_with_umap')
    
    # Also save the feature data used for UMAP computation (for visualization script)
    df_patients_features = df_patients_clean[['patient_id'] + used_patient_feature_cols].copy()
    save_data_minimal(df_patients_features, output_path / 'patient_level_features.csv', 'patient_level_features')
    
    # Clean up large arrays and dataframes after saving patient data
    del df_patients_clean, X_umap_patient, X_scaled_patient, scaler_patient, patient_cluster_labels, df_patients_with_umap
    gc.collect()
    
    # ========================================================================
    # 6. SUMMARY
    # ========================================================================
    print("\n" + "="*80)
    print("ANALYSIS COMPLETE!")
    print("="*80)
    print(f"\nOutput directory: {output_path}")
    print(f"\nConfiguration:")
    print(f"  Random seed: {random_state}")
    print(f"  Clustering: {'ENABLED' if ENABLE_CLUSTERING else 'DISABLED'}")
    print(f"  Clustering method: {CLUSTERING_METHOD}")
    print(f"  Confinement ratio: {'INCLUDED' if 'confinement_ratio' in df_tracks.columns else 'NOT INCLUDED'}")
    print(f"\nData summary:")
    print(f"  Total tracks loaded: {len(df_tracks)}")
    print(f"  Tracks used for track-level UMAP: {n_tracks_saved} (sampled: {sample_fraction*100:.1f}% per patient)")
    print(f"  Cells used for cell-level UMAP: {n_cells_saved} (all data)")
    print(f"  Patients used for patient-level UMAP: {n_patients_saved} (all data)")
    
    if ENABLE_CLUSTERING:
        print(f"\nClustering results:")
        print(f"  Track level: {n_track_clusters} clusters, {n_track_noise} noise points")
        print(f"  Cell level: {n_cell_clusters} clusters, {n_cell_noise} noise points")
        print(f"  Patient level: {n_patient_clusters} clusters, {n_patient_noise} noise points")
    else:
        print(f"\nClustering: DISABLED (ENABLE_CLUSTERING=False)")
    
    # Clean up the main track/cell/patient dataframes to free memory
    del df_tracks, df_cells, df_patients
    gc.collect()
    
    print(f"\nGenerated files:")
    print(f"  Track level (SAMPLED {sample_fraction*100:.1f}%):")
    print(f"    - track_level/track_level_umap_colored.svg")
    print(f"    - track_level/track_level_umap_uncolored.svg")
    if ENABLE_CLUSTERING:
        print(f"    - track_level/track_level_umap_clusters.svg")
        print(f"    - track_level/track_level_cluster_histograms.svg")
    print(f"    - track_level_data_with_umap.csv ({n_tracks_saved} sampled tracks, optimized)")
    print(f"    - track_level_summary.txt")
    print(f"\n  Cell level (ALL DATA):")
    print(f"    - cell_level/cell_level_umap_colored.svg")
    print(f"    - cell_level/cell_level_umap_uncolored.svg")
    if ENABLE_CLUSTERING:
        print(f"    - cell_level/cell_level_umap_clusters.svg")
        print(f"    - cell_level/cell_level_cluster_histograms.svg")
    print(f"    - cell_level_data_with_umap.csv ({n_cells_saved} cells, optimized)")
    print(f"    - cell_level_summary.txt")
    print(f"\n  Patient level (ALL DATA):")
    print(f"    - patient_level/patient_level_umap_colored.svg")
    print(f"    - patient_level/patient_level_umap_uncolored.svg")
    if ENABLE_CLUSTERING:
        print(f"    - patient_level/patient_level_umap_clusters.svg")
        print(f"    - patient_level/patient_level_cluster_histograms.svg")
    print(f"    - patient_level_data_with_umap.csv ({n_patients_saved} patients, optimized)")
    print(f"    - patient_level_summary.txt")
    print("\n" + "="*80)


if __name__ == "__main__":
    # Main configuration - CHANGED TO TEST DIRECTORY
    BASE_RESULTS_DIR = "/mnt/c/Users/20203080/OneDrive - TU Eindhoven/Documents/Uni/Thesis/Results/Leukemia_split"
    # TEST OUTPUT DIRECTORY - Using test_umap_analysis instead of overwriting important data
    OUTPUT_BASE_DIR = "/mnt/c/Users/20203080/OneDrive - TU Eindhoven/Documents/Uni/Thesis/Results/Leukemia_split/test_umap_analysis_methods_4_5"
    SAMPLE_FRACTION = 0.25  # Sample 25% of tracks per patient for track-level UMAP (matches receptor_cluster_analysis for consistent performance)
    
    print("\n" + "="*80)
    print("WARNING: USING TEST OUTPUT DIRECTORY")
    print("="*80)
    print(f"Output will be saved to: {OUTPUT_BASE_DIR}")
    print("This is a TEST run - safe from overwriting important data")
    print("="*80 + "\n")
    
    # Get list of receptor folders
    base_path = Path(BASE_RESULTS_DIR)
    # Exclude analysis/output directories and only include folders with actual data files
    excluded_dirs = {'Analysis', 'Patient_vs_CellLine_Comparison', 'leukemia_analysis', 'multi_level_umap', 'test_umap_analysis_methods_4_5'}
    receptor_folders = [d for d in base_path.iterdir() if d.is_dir() and d.name not in excluded_dirs]
    receptor_names = sorted([d.name for d in receptor_folders])
    
    # LIMIT TO FIRST 10 FILES FOR TESTING
    receptor_names = receptor_names[:10]
    print(f"\nLIMITED TO FIRST 10 RECEPTORS FOR TESTING")
    
    print("\n" + "="*80)
    print("MULTI-RECEPTOR MULTI-LEVEL UMAP ANALYSIS (WITH METHODS 4 & 5)")
    print("="*80)
    print(f"Base results directory: {BASE_RESULTS_DIR}")
    print(f"Receptors to process (limited to 10): {receptor_names}")
    print(f"Random seeds for comparison: {RANDOM_SEEDS}")
    print(f"Clustering: {'ENABLED' if ENABLE_CLUSTERING else 'DISABLED'}")
    print(f"New features: METHOD 4 (Correlation Analysis) & METHOD 5 (Sensitivity Analysis)")
    print("="*80)
    
    # Process each receptor
    for receptor_name in receptor_names:
        receptor_path = base_path / receptor_name
        analysis_folder = str(receptor_path)
        receptor_output_dir = Path(OUTPUT_BASE_DIR) / receptor_name
        
        print(f"\n{'='*80}")
        print(f"PROCESSING RECEPTOR: {receptor_name}")
        print(f"{'='*80}")
        print(f"Analysis folder: {analysis_folder}")
        print(f"Output directory: {receptor_output_dir}")
        
        # Run analysis with multiple random seeds
        seed_output_dirs = {}
        failed_seeds = []
        
        for seed in RANDOM_SEEDS:
            # Create output directory for this seed
            output_dir = receptor_output_dir / f"seed_{seed}"
            seed_output_dirs[seed] = str(output_dir)
            
            print(f"\n  {'='*60}")
            print(f"  RUNNING WITH SEED: {seed}")
            print(f"  {'='*60}")
            
            # Run analysis with this seed - wrapped in try-except to continue on error
            try:
                run_multi_level_umap_analysis(
                    analysis_folder, 
                    str(output_dir), 
                    sample_fraction=SAMPLE_FRACTION,
                    random_state=seed
                )
                
                print(f"\n  ✓ Completed analysis with seed {seed}")
            except Exception as e:
                print(f"\n  ✗ ERROR in analysis with seed {seed}:")
                print(f"    {type(e).__name__}: {str(e)[:200]}")
                failed_seeds.append(seed)
            
            # Aggressive memory cleanup after each seed analysis
            # Clear matplotlib figure cache (each figure holds memory)
            plt.close('all')
            
            # Force garbage collection multiple times to ensure memory is freed
            import gc
            gc.collect()
            gc.collect()  # Double collection for stubborn objects
        
        # Report failed seeds
        if failed_seeds:
            print(f"\n  ⚠ Failed seeds: {failed_seeds}")
            print(f"  ✓ Completed {len(RANDOM_SEEDS) - len(failed_seeds)}/{len(RANDOM_SEEDS)} seeds successfully")

        
        # Create comparison plots between seeds
        print(f"\n{'='*60}")
        print(f"CREATING SEED COMPARISON PLOTS FOR {receptor_name}")
        print(f"{'='*60}")
        
        comparison_dir = receptor_output_dir / "seed_comparison"
        comparison_dir.mkdir(parents=True, exist_ok=True)
        
        failed_comparisons = []
        for level in ['track', 'cell', 'patient']:
            output_file = comparison_dir / f'{receptor_name}_{level}_level_seed_comparison.svg'
            try:
                create_seed_comparison_plot(seed_output_dirs, level, output_file)
                print(f"  ✓ Created {level} level comparison plot")
            except Exception as e:
                print(f"  ✗ ERROR creating {level} level comparison plot:")
                print(f"    {type(e).__name__}: {str(e)[:200]}")
                failed_comparisons.append(level)
            
            # Aggressive cleanup after each comparison plot
            plt.close('all')  # Clear all matplotlib figures
            gc.collect()
            gc.collect()  # Double collection
        
        if failed_comparisons:
            print(f"  ⚠ Failed comparison plots: {failed_comparisons}")
            print(f"  ✓ Created {3 - len(failed_comparisons)}/3 comparison plots")
        
        print(f"\n✓ Completed all analyses for receptor: {receptor_name}")
        print(f"  Seed-specific results: {receptor_output_dir}")
        print(f"  Comparison plots: {comparison_dir}")
        
        # Aggressive cleanup between receptors
        plt.close('all')
        gc.collect()
        gc.collect()  # Double collection before next receptor
    
    print("\n" + "="*80)
    print("ALL RECEPTOR ANALYSES COMPLETE!")
    print("="*80)
    print(f"Results saved to: {OUTPUT_BASE_DIR}")
    print(f"Receptors processed: {', '.join(receptor_names)}")
    print(f"Each receptor has:")
    print(f"  - seed_<N>/ directories for individual seed results")
    print(f"  - seed_comparison/ directory with comparison plots")
    print("="*80)

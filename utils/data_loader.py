"""
Unified Data Loading Module for Thesis Analysis Pipeline
=========================================================

This module provides standardized functions for loading tracking data from
various sources and formats:

1. Raw tracking data (CSV files from microscopy)
2. Fingerprint features (DeepSPT processed data)
3. ROI-level aggregated data
4. Track-level data with matched fingerprints

Supports multiple data formats:
- Cell Lines / Leukemia format (10 fixed columns, nm coordinates)
- Pleural Samples format
- Nanofitins format
- Standard format (auto-detect)

Usage:
    from utils.data_loader import (
        load_raw_tracking_data,
        load_fingerprint_data,
        load_patient_data,
        load_matched_track_fingerprint_data
    )
"""

import os
import re
import warnings
from pathlib import Path
from typing import Dict, List, Tuple, Optional, Union
import numpy as np
import pandas as pd
from tqdm import tqdm

from .constants import (
    FP_NAMES, TREATED_PATIENTS, UNTREATED_PATIENTS, ALL_PATIENTS,
    PATIENT_MUTATIONS, NM_TO_UM, PIXEL_SIZE_UM, MIN_TRACK_LENGTH,
    FINGERPRINT_FILE_PATTERN, METADATA_COLUMNS
)

warnings.filterwarnings('ignore')

# ============================================================================
# GLOBAL CACHE FOR LOADED DATA
# ============================================================================

_DATA_CACHE = {}
_TRACK_DATA_CACHE = {}


def _clean_track_level_features(
    df: pd.DataFrame,
    feature_cols: Optional[List[str]] = None,
    drop_constant_feature_columns: bool = True,
    verbose: bool = False,
) -> Tuple[pd.DataFrame, List[str]]:
    """
    Clean track-level fingerprint features before any aggregation/embedding.

    Steps:
    1. Replace +/-inf with NaN on feature columns.
    2. Drop track rows with NaN in feature columns.
    3. Remove feature columns with <= 1 unique finite value.
    """
    if feature_cols is None:
        feature_cols = [c for c in FP_NAMES if c in df.columns]
    else:
        feature_cols = [c for c in feature_cols if c in df.columns]

    if not feature_cols:
        return df.copy(), []

    out = df.copy()
    out[feature_cols] = out[feature_cols].replace([np.inf, -np.inf], np.nan)

    valid_row_mask = ~out[feature_cols].isna().any(axis=1)
    dropped_rows = int((~valid_row_mask).sum())
    out = out.loc[valid_row_mask].reset_index(drop=True)

    cleaned_feature_cols = feature_cols
    if drop_constant_feature_columns and len(out) > 0:
        nunique = out[feature_cols].nunique(dropna=True)
        cleaned_feature_cols = [c for c in feature_cols if nunique.get(c, 0) > 1]
        dropped_cols = len(feature_cols) - len(cleaned_feature_cols)
        if dropped_cols > 0:
            out = out.drop(columns=[c for c in feature_cols if c not in cleaned_feature_cols], errors='ignore')
            if verbose:
                print(f"  Removed {dropped_cols} constant feature columns")

    if verbose and dropped_rows > 0:
        print(f"  Dropped {dropped_rows} tracks with NaN/Inf feature values")

    return out, cleaned_feature_cols


def _normalize_roi_name(source_file: str) -> str:
    return source_file.replace('_all_tracks_features', '').replace('all_tracks_features', '').replace('.csv', '')


def clear_cache():
    """Clear all cached data."""
    global _DATA_CACHE, _TRACK_DATA_CACHE
    _DATA_CACHE.clear()
    _TRACK_DATA_CACHE.clear()
    print("✓ Data cache cleared")


def get_cache_status():
    """Get information about cached data."""
    return {
        'roi_cache_keys': list(_DATA_CACHE.keys()),
        'track_cache_keys': list(_TRACK_DATA_CACHE.keys()),
        'roi_cache_size': len(_DATA_CACHE),
        'track_cache_size': len(_TRACK_DATA_CACHE)
    }


# ============================================================================
# FORMAT DETECTION
# ============================================================================

def detect_data_format(file_path: Union[str, Path]) -> str:
    """
    Detect the data format based on file path and content.
    
    Parameters:
    -----------
    file_path : str or Path
        Path to the data file
        
    Returns:
    --------
    str : Format identifier ('cell_lines', 'leukemia', 'pleural', 'nanofitins', 'standard')
    """
    path_str = str(file_path).lower()
    
    if 'nanofitins' in path_str:
        return 'nanofitins'
    elif 'pleural' in path_str and 'samples' in path_str:
        return 'pleural'
    elif 'cell lines' in path_str or 'cell_lines' in path_str:
        return 'cell_lines'
    elif 'leukemia' in path_str:
        return 'leukemia'
    else:
        return 'standard'


# ============================================================================
# RAW TRACKING DATA LOADING
# ============================================================================

def load_raw_tracking_data(
    file_path: Union[str, Path],
    format_type: Optional[str] = None,
    include_photon_counts: bool = False,
    min_track_length: int = MIN_TRACK_LENGTH
) -> Union[pd.DataFrame, Tuple[pd.DataFrame, Dict]]:
    """
    Load raw tracking data from CSV file with automatic format detection.
    
    Handles multiple formats:
    - Cell Lines / Leukemia: 10 fixed columns, coordinates in nm
    - Pleural Samples: Variable columns, coordinates in nm
    - Nanofitins: Special column mapping
    - Standard: Auto-detect columns
    
    Parameters:
    -----------
    file_path : str or Path
        Path to raw CSV file with tracking data
    format_type : str, optional
        Force specific format ('cell_lines', 'leukemia', 'pleural', 'nanofitins', 'standard')
        If None, auto-detect based on file path
    include_photon_counts : bool
        If True, include photon count data
    min_track_length : int
        Minimum number of points per track (default: 3)
        
    Returns:
    --------
    pd.DataFrame : DataFrame with standardized columns (x, y, z, particle, frame)
                   Coordinates are in µm
    
    If include_photon_counts is True, also returns:
    dict : Dictionary with track_id -> photon_counts array
    """
    file_path = Path(file_path)
    
    if not file_path.exists():
        raise FileNotFoundError(f"File not found: {file_path}")
    
    # Auto-detect format if not specified
    if format_type is None:
        format_type = detect_data_format(file_path)
    
    try:
        df = _load_raw_data_by_format(file_path, format_type)
        
        # Validate required columns
        required_cols = ['x', 'y', 'particle']
        missing_cols = [col for col in required_cols if col not in df.columns]
        if missing_cols:
            raise ValueError(f"Missing required columns: {missing_cols}")
        
        # Add z coordinate if missing
        if 'z' not in df.columns:
            df['z'] = 0.0
        
        # Add frame column if missing
        if 'frame' not in df.columns:
            df['frame'] = df.groupby('particle').cumcount()
        
        # Sort by particle and frame
        df = df.sort_values(['particle', 'frame']).reset_index(drop=True)
        
        # Filter by minimum track length
        track_lengths = df.groupby('particle').size()
        valid_tracks = track_lengths[track_lengths >= min_track_length].index
        df = df[df['particle'].isin(valid_tracks)].reset_index(drop=True)
        
        if include_photon_counts and 'photon_count' in df.columns:
            photon_dict = {}
            for particle_id, group in df.groupby('particle'):
                photon_dict[particle_id] = group['photon_count'].values
            return df, photon_dict
        
        return df
        
    except Exception as e:
        print(f"  ✗ Error loading file: {e}")
        raise


def _load_raw_data_by_format(file_path: Path, format_type: str) -> pd.DataFrame:
    """
    Load raw data according to specific format.
    
    Parameters:
    -----------
    file_path : Path
        Path to data file
    format_type : str
        Format identifier
        
    Returns:
    --------
    pd.DataFrame : Standardized DataFrame with x, y, z, particle, frame columns (in µm)
    """
    if format_type in ('cell_lines', 'leukemia'):
        # Cell Lines / Leukemia format: 10 fixed columns
        columns = [
            'Channel Index', 'Frame', 'Track ID', 'Steps', 
            'X (nm)', 'Y (nm)', 'Z (nm)', 'Photon Count', 
            'Diffusion coeff. (um^2/s)', 'Total Displacement'
        ]
        df = pd.read_csv(file_path)
        df.columns = columns
        
        df = df.rename(columns={
            'X (nm)': 'x',
            'Y (nm)': 'y',
            'Z (nm)': 'z',
            'Track ID': 'particle',
            'Frame': 'frame',
            'Photon Count': 'photon_count'
        })
        
        # Convert nm to µm
        df['x'] = df['x'] / NM_TO_UM
        df['y'] = df['y'] / NM_TO_UM
        df['z'] = df['z'] / NM_TO_UM
        
    elif format_type == 'pleural':
        # Pleural Samples format
        df = pd.read_csv(file_path, header=None)
        df = df.rename(columns={
            4: 'x',
            5: 'y', 
            2: 'particle',
            1: 'frame',
            7: 'photon_count'
        })
        
        # Convert nm to µm
        df['x'] = df['x'] / NM_TO_UM
        df['y'] = df['y'] / NM_TO_UM
        
    elif format_type == 'nanofitins':
        # Nanofitins format
        df = pd.read_csv(file_path, header=None)
        df = df.rename(columns={
            4: 'x',
            5: 'y',
            2: 'particle',
            7: 'photon_count'
        })
        
        # Create synthetic frame column
        df['frame'] = df.groupby('particle').cumcount()
        
        # Convert using pixel size
        df['x'] = df['x'] * PIXEL_SIZE_UM
        df['y'] = df['y'] * PIXEL_SIZE_UM
        
    else:
        # Standard format - try to auto-detect columns
        df = pd.read_csv(file_path)
        
        # Try various column name patterns
        column_mapping = {}
        
        # X coordinate
        for col in ['x', 'X', 'x (um)', 'X (um)', 'x_position', 'X Position']:
            if col in df.columns:
                column_mapping[col] = 'x'
                break
        if 'X (nm)' in df.columns:
            column_mapping['X (nm)'] = 'x'
            
        # Y coordinate
        for col in ['y', 'Y', 'y (um)', 'Y (um)', 'y_position', 'Y Position']:
            if col in df.columns:
                column_mapping[col] = 'y'
                break
        if 'Y (nm)' in df.columns:
            column_mapping['Y (nm)'] = 'y'
            
        # Z coordinate
        for col in ['z', 'Z', 'z (um)', 'Z (um)', 'z_position', 'Z Position', 'Z (nm)']:
            if col in df.columns:
                column_mapping[col] = 'z'
                break
                
        # Particle/track ID
        for col in ['particle', 'Particle', 'track_id', 'Track ID', 'trajectory', 'Trajectory']:
            if col in df.columns:
                column_mapping[col] = 'particle'
                break
                
        # Frame
        for col in ['frame', 'Frame', 't', 'T', 'time', 'Time']:
            if col in df.columns:
                column_mapping[col] = 'frame'
                break
        
        # Photon count
        for col in ['photon_count', 'Photon Count', 'photons']:
            if col in df.columns:
                column_mapping[col] = 'photon_count'
                break
        
        df = df.rename(columns=column_mapping)
        
        # Convert nm to µm if detected
        if 'X (nm)' in df.columns or any('nm' in str(c).lower() for c in df.columns):
            if 'x' in df.columns:
                df['x'] = df['x'] / NM_TO_UM
            if 'y' in df.columns:
                df['y'] = df['y'] / NM_TO_UM
            if 'z' in df.columns:
                df['z'] = df['z'] / NM_TO_UM
    
    return df


def load_tracks_as_dict(
    file_path: Union[str, Path],
    format_type: Optional[str] = None,
    min_track_length: int = MIN_TRACK_LENGTH
) -> Dict[int, np.ndarray]:
    """
    Load raw tracking data and return as dictionary of track arrays.
    
    Parameters:
    -----------
    file_path : str or Path
        Path to raw CSV file
    format_type : str, optional
        Format type (auto-detect if None)
    min_track_length : int
        Minimum track length
        
    Returns:
    --------
    dict : {track_id: np.ndarray of shape (n_points, 3) with x, y, z coordinates}
    """
    df = load_raw_tracking_data(file_path, format_type, min_track_length=min_track_length)
    
    tracks_dict = {}
    for particle_id, group in df.groupby('particle'):
        coords = group[['x', 'y', 'z']].values
        tracks_dict[particle_id] = coords
    
    return tracks_dict


def compute_track_centroids(
    df: pd.DataFrame,
    x_col: str = 'x',
    y_col: str = 'y',
    z_col: str = 'z',
    track_col: str = 'particle'
) -> Dict[int, np.ndarray]:
    """
    Compute centroid position for each track.
    
    Parameters:
    -----------
    df : pd.DataFrame
        Raw tracking data
    x_col, y_col, z_col : str
        Column names for coordinates
    track_col : str
        Column name for track ID
        
    Returns:
    --------
    dict : track_id -> centroid position (x, y, z) as numpy array
    """
    centroids = {}
    for particle_id, group in df.groupby(track_col):
        x_mean = group[x_col].mean()
        y_mean = group[y_col].mean()
        z_mean = group[z_col].mean() if z_col in group.columns else 0.0
        centroids[particle_id] = np.array([x_mean, y_mean, z_mean])
    
    return centroids


# ============================================================================
# FINGERPRINT DATA LOADING
# ============================================================================

def load_fingerprint_data(
    file_path: Union[str, Path],
    validate_columns: bool = True
) -> pd.DataFrame:
    """
    Load fingerprint features from CSV file.
    
    Parameters:
    -----------
    file_path : str or Path
        Path to fingerprint CSV file (*_all_tracks_features.csv)
    validate_columns : bool
        If True, validate that expected FP_NAMES columns are present
        
    Returns:
    --------
    pd.DataFrame : DataFrame with fingerprint features
    """
    file_path = Path(file_path)
    
    if not file_path.exists():
        raise FileNotFoundError(f"Fingerprint file not found: {file_path}")
    
    print(f"Loading fingerprint data: {file_path.name}")
    
    try:
        df = pd.read_csv(file_path)
        
        if validate_columns:
            available_features = [col for col in FP_NAMES if col in df.columns]
            if len(available_features) == 0:
                print(f"  ⚠ Warning: No standard FP_NAMES columns found")
                print(f"    Available columns: {list(df.columns)[:10]}...")
            else:
                print(f"  Found {len(available_features)}/{len(FP_NAMES)} standard features")
        
        print(f"  Loaded {len(df)} tracks")
        
        return df
        
    except Exception as e:
        print(f"  ✗ Error loading fingerprints: {e}")
        raise


def load_fingerprints_from_folder(
    folder_path: Union[str, Path],
    file_pattern: str = FINGERPRINT_FILE_PATTERN,
    recursive: bool = True,
    clean_nan_inf: bool = True,
    drop_constant_feature_columns: bool = True,
    verbose: bool = False,
) -> pd.DataFrame:
    """
    Load and combine fingerprint data from all matching files in a folder.
    
    Parameters:
    -----------
    folder_path : str or Path
        Path to folder containing fingerprint files
    file_pattern : str
        Glob pattern for finding files
    recursive : bool
        If True, search recursively in subfolders
        
    Returns:
    --------
    pd.DataFrame : Combined DataFrame with all fingerprint data
    """
    folder_path = Path(folder_path)
    
    if not folder_path.exists():
        raise FileNotFoundError(f"Folder not found: {folder_path}")
    
    pattern = f"**/{file_pattern}" if recursive else file_pattern
    files = list(folder_path.glob(pattern))
    
    if not files:
        raise FileNotFoundError(f"No files matching '{file_pattern}' found in {folder_path}")
    
    print(f"Found {len(files)} fingerprint files")
    
    dfs = []
    for f in tqdm(files, desc="Loading fingerprints"):
        try:
            df = pd.read_csv(f)
            df['source_file'] = f.name
            df['source_path'] = str(f.parent)
            dfs.append(df)
        except Exception as e:
            print(f"  ⚠ Error loading {f.name}: {e}")
    
    if not dfs:
        raise ValueError("No files could be loaded successfully")
    
    combined = pd.concat(dfs, ignore_index=True)

    if clean_nan_inf:
        combined, _ = _clean_track_level_features(
            combined,
            drop_constant_feature_columns=drop_constant_feature_columns,
            verbose=verbose,
        )

    print(f"Combined {len(combined)} tracks from {len(dfs)} files")
    
    return combined


def load_track_fingerprints(
    folder_path: Union[str, Path],
    include_patients: Optional[List[str]] = None,
    exclude_patients: Optional[List[str]] = None,
    label_col: Optional[str] = None,
    filter_suffix: Optional[str] = None,
    file_pattern: str = FINGERPRINT_FILE_PATTERN,
    recursive: bool = True,
    drop_constant_feature_columns: bool = True,
    verbose: bool = False,
) -> pd.DataFrame:
    """
    Load track-level fingerprints with metadata and robust cleaning.

    This function enforces cleaning at track level before downstream
    cell/patient aggregation to avoid losing whole groups later.
    """
    folder = Path(folder_path)
    if not folder.exists():
        raise FileNotFoundError(f"Folder not found: {folder}")

    pattern = f"**/{file_pattern}" if recursive else file_pattern
    files = list(folder.glob(pattern))
    if not files:
        return pd.DataFrame()

    include_set = set(p.upper() for p in include_patients) if include_patients else None
    exclude_set = set(p.upper() for p in exclude_patients) if exclude_patients else set()

    dfs: List[pd.DataFrame] = []
    for f in files:
        try:
            df = pd.read_csv(f)
            patient_id = _extract_patient_id(f, folder)
            if patient_id is None:
                continue
            patient_id = patient_id.upper()

            if include_set is not None and patient_id not in include_set:
                continue
            if patient_id in exclude_set:
                continue
            if filter_suffix and not patient_id.endswith(filter_suffix.upper()):
                continue

            df['patient_id'] = patient_id
            df['patient'] = patient_id
            if label_col:
                df[label_col] = patient_id
            df['source_file'] = f.name
            df['source_path'] = str(f.parent)
            df['roi_name'] = _normalize_roi_name(f.name)
            df['roi_id'] = df['roi_name']
            dfs.append(df)
        except Exception as e:
            if verbose:
                print(f"  ⚠ Error loading {f}: {e}")

    if not dfs:
        return pd.DataFrame()

    combined = pd.concat(dfs, ignore_index=True)
    combined, _ = _clean_track_level_features(
        combined,
        drop_constant_feature_columns=drop_constant_feature_columns,
        verbose=verbose,
    )
    return combined


def load_track_fingerprints_minimal(
    folder_path: Union[str, Path],
    include_patients: Optional[List[str]] = None,
    exclude_patients: Optional[List[str]] = None,
    file_pattern: str = FINGERPRINT_FILE_PATTERN,
    recursive: bool = True,
    verbose: bool = False,
) -> pd.DataFrame:
    """Load only patient_id, track_length, and pval columns for memory-light plots."""
    return load_track_fingerprints_columns(
        folder_path,
        columns=['patient_id', 'track_length', 'pval'],
        include_patients=include_patients,
        exclude_patients=exclude_patients,
        file_pattern=file_pattern,
        recursive=recursive,
        verbose=verbose,
    )


def load_track_fingerprints_columns(
    folder_path: Union[str, Path],
    columns: List[str],
    include_patients: Optional[List[str]] = None,
    exclude_patients: Optional[List[str]] = None,
    file_pattern: str = FINGERPRINT_FILE_PATTERN,
    recursive: bool = True,
    verbose: bool = False,
) -> pd.DataFrame:
    """Load only the requested columns from track fingerprint files.

    The caller chooses the columns to keep. The loader still makes sure that
    patient identity and track length can be reconstructed when possible, but it
    avoids loading the full fingerprint table into memory.
    """
    folder = Path(folder_path)
    if not folder.exists():
        raise FileNotFoundError(f"Folder not found: {folder}")

    pattern = f"**/{file_pattern}" if recursive else file_pattern
    files = list(folder.glob(pattern))
    if not files:
        return pd.DataFrame(columns=list(dict.fromkeys(columns)))

    include_set = set(p.upper() for p in include_patients) if include_patients else None
    exclude_set = set(p.upper() for p in exclude_patients) if exclude_patients else set()

    dfs: List[pd.DataFrame] = []
    requested_cols = [str(col) for col in columns]
    requested_set = set(requested_cols)
    usecols = sorted(requested_set | {'patient_id', 'patient', 'track_length', 'n_frames'})

    for f in files:
        try:
            patient_id = _extract_patient_id(f, folder)
            if patient_id is None:
                continue
            patient_id = patient_id.upper()

            if include_set is not None and patient_id not in include_set:
                continue
            if patient_id in exclude_set:
                continue

            df = pd.read_csv(
                f,
                usecols=lambda col: col in usecols,
                dtype={col: 'float32' for col in requested_set if col == 'pval'},
                low_memory=False,
            )
            if df.empty:
                continue

            if 'patient_id' not in df.columns:
                df['patient_id'] = patient_id
            else:
                df['patient_id'] = df['patient_id'].fillna(patient_id)

            if 'roi_id' in requested_set and 'roi_id' not in df.columns:
                df['roi_id'] = _normalize_roi_name(f.name)
            if 'roi_name' in requested_set and 'roi_name' not in df.columns:
                df['roi_name'] = _normalize_roi_name(f.name)

            if 'track_length' not in df.columns:
                if 'n_frames' in df.columns:
                    df = df.rename(columns={'n_frames': 'track_length'})
                else:
                    continue

            keep_cols = [col for col in requested_cols if col in df.columns]
            if 'patient_id' not in keep_cols and 'patient_id' in df.columns:
                keep_cols = ['patient_id'] + keep_cols
            if 'track_length' in requested_set and 'track_length' in df.columns and 'track_length' not in keep_cols:
                keep_cols.append('track_length')
            if 'roi_id' in requested_set and 'roi_id' in df.columns and 'roi_id' not in keep_cols:
                keep_cols.append('roi_id')
            if 'roi_name' in requested_set and 'roi_name' in df.columns and 'roi_name' not in keep_cols:
                keep_cols.append('roi_name')

            df = df[keep_cols].copy()
            if 'patient_id' in df.columns:
                df['patient_id'] = df['patient_id'].astype('string')
            if 'track_length' in df.columns:
                df['track_length'] = pd.to_numeric(df['track_length'], errors='coerce', downcast='integer')
            if 'pval' in df.columns:
                df['pval'] = pd.to_numeric(df['pval'], errors='coerce', downcast='float')
            if 'roi_id' in df.columns:
                df['roi_id'] = df['roi_id'].astype('string')
            if 'roi_name' in df.columns:
                df['roi_name'] = df['roi_name'].astype('string')
            dfs.append(df)
        except Exception as e:
            if verbose:
                print(f"  ⚠ Error loading {f}: {e}")

    if not dfs:
        return pd.DataFrame(columns=list(dict.fromkeys(columns)))

    return pd.concat(dfs, ignore_index=True)


def load_receptor_roi_data(
    data_root: Union[str, Path],
    receptor: Optional[str] = None,
    patient_class_map: Optional[Dict[str, int]] = None,
    exclude_features: Optional[List[str]] = None,
    min_tracks_per_roi: int = 1,
    verbose: bool = True,
) -> Tuple[pd.DataFrame, List[str]]:
    """
    Compatibility loader used across cleaned scripts.

    Returns ROI-level aggregates with cleaned features and metadata.
    """
    root = Path(data_root)
    folder = root / receptor if receptor is not None else root

    tracks = load_track_fingerprints(
        folder,
        drop_constant_feature_columns=True,
        verbose=verbose,
    )
    if tracks.empty:
        return pd.DataFrame(), []

    feature_cols = [c for c in FP_NAMES if c in tracks.columns]
    if exclude_features:
        exclude_lower = {e.lower() for e in exclude_features}
        feature_cols = [c for c in feature_cols if c.lower() not in exclude_lower]

    if not feature_cols:
        return pd.DataFrame(), []

    grp = tracks.groupby(['patient_id', 'roi_name'], dropna=False)
    df_roi = grp[feature_cols].agg(['mean', 'median', 'std'])
    df_roi.columns = [f"{c}_{s}" for c, s in df_roi.columns]
    df_roi = df_roi.reset_index()
    df_roi['n_tracks'] = grp.size().values

    # Keep ROIs with sufficient tracks.
    df_roi = df_roi[df_roi['n_tracks'] >= int(min_tracks_per_roi)].reset_index(drop=True)

    # Track-level cleaning should prevent most NaN/Inf; keep this as a safeguard.
    agg_cols = [c for c in df_roi.columns if c.endswith(('_mean', '_median', '_std'))]
    if agg_cols:
        df_roi[agg_cols] = df_roi[agg_cols].replace([np.inf, -np.inf], np.nan)
        valid = ~df_roi[agg_cols].isna().any(axis=1)
        df_roi = df_roi.loc[valid].reset_index(drop=True)

    # Remove constant aggregated features before embedding/classification.
    if agg_cols and len(df_roi) > 0:
        nunique = df_roi[agg_cols].nunique(dropna=True)
        keep_agg_cols = [c for c in agg_cols if nunique.get(c, 0) > 1]
        remove_agg_cols = [c for c in agg_cols if c not in keep_agg_cols]
        if remove_agg_cols:
            df_roi = df_roi.drop(columns=remove_agg_cols, errors='ignore')
            if verbose:
                print(f"  Removed {len(remove_agg_cols)} constant ROI aggregate columns")

        # Only keep base features that still have at least one aggregate variant.
        valid_base = []
        for feat in feature_cols:
            if any(f"{feat}_{suffix}" in df_roi.columns for suffix in ('mean', 'median', 'std')):
                valid_base.append(feat)
        feature_cols = valid_base

    df_roi = df_roi.rename(columns={'patient_id': 'patient', 'roi_name': 'roi_id'})

    if patient_class_map is not None:
        class_map_norm = {str(k).upper(): int(v) for k, v in patient_class_map.items()}
        df_roi = df_roi[df_roi['patient'].str.upper().isin(class_map_norm)].copy()
        df_roi['is_healthy'] = df_roi['patient'].str.upper().map(class_map_norm)

    if verbose:
        print(f"  ROI rows: {len(df_roi)} | Features: {len(feature_cols)}")

    return df_roi, feature_cols


# ============================================================================
# PATIENT DATA LOADING
# ============================================================================

def load_patient_data(
    analysis_folder: Union[str, Path],
    include_track_level: bool = True,
    use_cache: bool = False,
    exclude_patients: Optional[List[str]] = None,
    receptor: str = 'FLT'
) -> Tuple[Dict, Optional[Dict]]:
    """
    Load data from all patients in an analysis folder.
    
    Loads raw track-level data and calculates ROI-level statistics.
    
    Parameters:
    -----------
    analysis_folder : str or Path
        Path to analysis folder containing patient subfolders
    include_track_level : bool
        If True, also return raw track-level data
    use_cache : bool
        If True, cache data in memory for faster subsequent calls
    exclude_patients : list, optional
        List of patient IDs to exclude
    receptor : str
        Receptor type (for logging purposes)
        
    Returns:
    --------
    tuple : (patient_data_roi_level, track_level_data)
        - patient_data_roi_level: dict with patient -> list of ROI statistics
        - track_level_data: dict with patient -> all raw track data (or None)
    """
    global _DATA_CACHE, _TRACK_DATA_CACHE
    
    analysis_path = Path(analysis_folder)
    cache_key = str(analysis_path.resolve())
    
    if exclude_patients is None:
        exclude_patients = []
    
    # Check cache
    if use_cache and cache_key in _DATA_CACHE:
        print("="*80)
        print(f"LOADING {receptor} RECEPTOR DATA (FROM CACHE)")
        print("="*80)
        patient_data = _DATA_CACHE[cache_key]
        track_data = _TRACK_DATA_CACHE.get(cache_key) if include_track_level else None
        
        print(f"Loaded {len(patient_data)} patients from cache:")
        for patient_id, roi_list in patient_data.items():
            print(f"  {patient_id}: {len(roi_list)} ROIs")
        
        return patient_data, track_data
    
    print("="*80)
    print(f"LOADING {receptor} RECEPTOR DATA")
    print("="*80)
    print(f"Excluding patients: {exclude_patients}")
    
    if not analysis_path.exists():
        raise FileNotFoundError(f"Analysis folder not found: {analysis_folder}")
    
    # Find all fingerprint files
    csv_files = list(analysis_path.glob(f"**/{FINGERPRINT_FILE_PATTERN}"))
    
    if not csv_files:
        raise FileNotFoundError(f"No fingerprint files found in {analysis_folder}")
    
    print(f"Found {len(csv_files)} CSV files")
    
    patient_data_roi = {}
    track_level_data = {} if include_track_level else None
    
    for csv_file in csv_files:
        try:
            # Extract patient ID from path
            patient_id = _extract_patient_id(csv_file, analysis_path)
            
            if patient_id is None:
                print(f"  ⚠ Could not extract patient ID from: {csv_file}")
                continue
            
            if patient_id in exclude_patients:
                continue
            
            # Extract ROI name
            roi_name = csv_file.stem.replace('_all_tracks_features', '').replace('all_tracks_features', '')
            if not roi_name:
                roi_name = f"ROI_{csv_file.stem}"
            
            # Load data
            roi_data = pd.read_csv(csv_file)
            
            if len(roi_data) == 0:
                print(f"    ⚠ Empty file: {csv_file.name}")
                continue
            
            # Get feature columns
            feature_cols = [col for col in FP_NAMES if col in roi_data.columns]
            
            if not feature_cols:
                print(f"    ⚠ No feature columns found in {csv_file.name}")
                continue
            
            # Track-level data
            if include_track_level and track_level_data is not None:
                if patient_id not in track_level_data:
                    track_level_data[patient_id] = []
                
                roi_data_with_meta = roi_data.copy()
                roi_data_with_meta['patient_id'] = patient_id
                roi_data_with_meta['roi_name'] = roi_name
                track_level_data[patient_id].append(roi_data_with_meta)
            
            # ROI-level statistics
            if patient_id not in patient_data_roi:
                patient_data_roi[patient_id] = []
            
            roi_stats = _compute_roi_statistics(roi_data, feature_cols, patient_id, roi_name)
            patient_data_roi[patient_id].append(roi_stats)
            
        except Exception as e:
            print(f"  ✗ Error processing {csv_file.name}: {e}")
            continue
    
    # Cache if requested
    if use_cache:
        _DATA_CACHE[cache_key] = patient_data_roi
        if track_level_data is not None:
            _TRACK_DATA_CACHE[cache_key] = track_level_data
    
    print(f"\nLoaded data for {len(patient_data_roi)} patients")
    for patient_id, roi_list in patient_data_roi.items():
        print(f"  {patient_id}: {len(roi_list)} ROIs")
    
    return patient_data_roi, track_level_data


def _extract_patient_id(file_path: Path, base_path: Path) -> Optional[str]:
    """
    Extract patient ID from file path.
    
    Parameters:
    -----------
    file_path : Path
        Path to data file
    base_path : Path
        Base analysis folder path
        
    Returns:
    --------
    str or None : Patient ID (e.g., '1A', '3B') or None if not found
    """
    try:
        relative_path = file_path.relative_to(base_path)
        path_parts = list(relative_path.parts)
        cell_line_tokens = {'HL60', 'JURKAT', 'KG1', 'THP1'}
        
        for part in path_parts:
            # Pattern: "Patient 1A" or "patient 3b"
            match = re.search(r'patient\s*(\d+[abh])', part, re.IGNORECASE)
            if match:
                return match.group(1).upper()

            # Pattern: "Cell line - HL60" and similar
            match = re.search(r'cell\s*line\s*[-_ ]\s*(hl60|jurkat|kg1|thp1)', part, re.IGNORECASE)
            if match:
                return match.group(1).upper()

            # Pattern: standalone cell-line directory/file token
            normalized = re.sub(r'[^A-Za-z0-9]', '', part).upper()
            if normalized in cell_line_tokens:
                return normalized
            
            # Pattern: standalone "1A", "3B"
            match = re.search(r'^(\d+[abh])$', part, re.IGNORECASE)
            if match:
                return match.group(1).upper()
            
            # Pattern: embedded "sample_1A_FLT"
            match = re.search(r'(\d+[abh])', part, re.IGNORECASE)
            if match:
                return match.group(1).upper()
        
        return None
        
    except Exception:
        return None


def _compute_roi_statistics(
    df: pd.DataFrame,
    feature_cols: List[str],
    patient_id: str,
    roi_name: str
) -> Dict:
    """
    Compute statistics for an ROI.
    
    Parameters:
    -----------
    df : pd.DataFrame
        ROI data
    feature_cols : list
        List of feature columns
    patient_id : str
        Patient ID
    roi_name : str
        ROI name
        
    Returns:
    --------
    dict : ROI statistics
    """
    stats = {
        'patient_id': patient_id,
        'roi_name': roi_name,
        'n_tracks': len(df)
    }
    
    # Add mutations if available
    stats['mutations'] = PATIENT_MUTATIONS.get(patient_id, [])
    
    # Compute statistics for each feature
    for col in feature_cols:
        if col in df.columns:
            values = df[col].dropna()
            values = values[np.isfinite(values)]
            if len(values) > 0:
                stats[f'{col}_mean'] = values.mean()
                stats[f'{col}_median'] = values.median()
                stats[f'{col}_std'] = values.std()
                stats[f'{col}_min'] = values.min()
                stats[f'{col}_max'] = values.max()
    
    return stats


# ============================================================================
# MATCHED TRACK-FINGERPRINT DATA LOADING
# ============================================================================

def load_matched_track_fingerprint_data(
    raw_file_path: Union[str, Path],
    fingerprint_file_path: Union[str, Path],
    format_type: Optional[str] = None
) -> Tuple[pd.DataFrame, pd.DataFrame, Dict]:
    """
    Load raw tracking data and fingerprints, returning matched data.
    
    This function is useful for analyses that need both raw position data
    and calculated fingerprint features for the same tracks.
    
    Parameters:
    -----------
    raw_file_path : str or Path
        Path to raw tracking CSV
    fingerprint_file_path : str or Path
        Path to fingerprint CSV
    format_type : str, optional
        Raw data format type (auto-detect if None)
        
    Returns:
    --------
    tuple : (raw_df, fingerprint_df, centroids_dict)
        - raw_df: Raw tracking DataFrame
        - fingerprint_df: Fingerprint features DataFrame
        - centroids_dict: {track_id: centroid_position}
    """
    # Load raw data
    raw_df = load_raw_tracking_data(raw_file_path, format_type)
    
    # Load fingerprints
    fingerprint_df = load_fingerprint_data(fingerprint_file_path)
    
    # Compute centroids
    centroids_dict = compute_track_centroids(raw_df)
    
    # Match track counts
    raw_tracks = set(raw_df['particle'].unique())
    fp_tracks = len(fingerprint_df)
    
    print(f"  Raw tracks: {len(raw_tracks)}, Fingerprint tracks: {fp_tracks}")
    
    if len(raw_tracks) != fp_tracks:
        print(f"  ⚠ Track count mismatch - some tracks may not have fingerprints")
    
    return raw_df, fingerprint_df, centroids_dict


# ============================================================================
# ROI-LEVEL AGGREGATION
# ============================================================================

def create_roi_level_dataframe(patient_data_roi: Dict) -> pd.DataFrame:
    """
    Create a DataFrame with ROI-level statistics from patient data.
    
    Parameters:
    -----------
    patient_data_roi : dict
        Dictionary with patient_id -> list of ROI statistics
        
    Returns:
    --------
    pd.DataFrame : DataFrame with one row per ROI
    """
    records = []
    
    for patient_id, roi_list in patient_data_roi.items():
        for roi_stats in roi_list:
            record = roi_stats.copy()
            records.append(record)
    
    if not records:
        return pd.DataFrame()
    
    df = pd.DataFrame(records)
    
    # Ensure numeric columns
    numeric_cols = [col for col in df.columns if any(
        col.endswith(suffix) for suffix in ['_mean', '_median', '_std', '_min', '_max']
    )]
    
    for col in numeric_cols:
        df[col] = pd.to_numeric(df[col], errors='coerce')
    
    return df


def aggregate_tracks_to_roi(
    track_df: pd.DataFrame,
    roi_col: str = 'source_file',
    feature_cols: Optional[List[str]] = None
) -> pd.DataFrame:
    """
    Aggregate track-level data to ROI level.
    
    Parameters:
    -----------
    track_df : pd.DataFrame
        Track-level DataFrame
    roi_col : str
        Column to group by (ROI identifier)
    feature_cols : list, optional
        Feature columns to aggregate (uses FP_NAMES if None)
        
    Returns:
    --------
    pd.DataFrame : ROI-level aggregated DataFrame
    """
    if feature_cols is None:
        feature_cols = [col for col in FP_NAMES if col in track_df.columns]
    
    if not feature_cols:
        raise ValueError("No feature columns found in DataFrame")
    
    # Aggregation functions
    agg_dict = {col: ['mean', 'median', 'std', 'min', 'max', 'count'] for col in feature_cols}
    
    df_agg = track_df.groupby(roi_col).agg(agg_dict)
    
    # Flatten column names
    df_agg.columns = ['_'.join(col).strip() for col in df_agg.columns.values]
    df_agg = df_agg.reset_index()
    
    return df_agg


# ============================================================================
# CONVENIENCE FUNCTIONS
# ============================================================================

def load_all_receptors_data(
    base_folder: Union[str, Path],
    receptors: Optional[List[str]] = None,
    include_track_level: bool = True,
    exclude_patients: Optional[List[str]] = None
) -> Dict[str, Tuple[Dict, Optional[Dict]]]:
    """
    Load data for all receptors in a base folder.
    
    Parameters:
    -----------
    base_folder : str or Path
        Base folder containing receptor subfolders (FLT, Tala, TIM, Vada)
    receptors : list, optional
        List of receptors to load (default: all)
    include_track_level : bool
        If True, include track-level data
    exclude_patients : list, optional
        Patients to exclude
        
    Returns:
    --------
    dict : {receptor: (patient_data_roi, track_level_data)}
    """
    from .constants import RECEPTORS
    
    base_path = Path(base_folder)
    
    if receptors is None:
        receptors = RECEPTORS
    
    all_data = {}
    
    for receptor in receptors:
        receptor_path = base_path / receptor
        
        if receptor_path.exists():
            print(f"\n{'='*60}")
            print(f"Loading {receptor} receptor data")
            print(f"{'='*60}")
            
            try:
                patient_data, track_data = load_patient_data(
                    receptor_path,
                    include_track_level=include_track_level,
                    exclude_patients=exclude_patients,
                    receptor=receptor
                )
                all_data[receptor] = (patient_data, track_data)
            except Exception as e:
                print(f"  ✗ Error loading {receptor}: {e}")
        else:
            print(f"  ⚠ Receptor folder not found: {receptor_path}")
    
    return all_data


def get_feature_columns_from_df(df: pd.DataFrame) -> List[str]:
    """
    Get list of feature columns from a DataFrame.
    
    Parameters:
    -----------
    df : pd.DataFrame
        DataFrame to extract feature columns from
        
    Returns:
    --------
    list : List of feature column names present in the DataFrame
    """
    return [col for col in FP_NAMES if col in df.columns]

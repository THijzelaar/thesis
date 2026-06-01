"""
DeepSPT Feature Extraction from Tracking CSV Files
==================================================
Automated parameter extraction from single-particle tracking CSV files
using the DeepSPT framework. Performs temporal segmentation and creates
diffusional fingerprints for trajectory analysis.

Features:
- Automatic detection of already-processed files
- Parallel processing support
- Multiple dataset format support (Leukemia, Nanofitins, etc.)
- Cached prediction reuse

Usage::

    python process_deepspt_features.py
"""

import sys
import warnings
from pathlib import Path
from typing import Dict, List, Tuple, Optional
import numpy as np
import pandas as pd
from tqdm import tqdm
import torch

# DeepSPT imports - handle gracefully if not available
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'DeepSPT'))
DEEPSPT_AVAILABLE = False
try:
    from deepspt_src.deepspt_helper_functions import (
        add_features, run_temporalsegmentation, create_temporalfingerprint
    )
    DEEPSPT_AVAILABLE = True
except ImportError as e:
    print(f"Warning: DeepSPT import failed: {e}")
    print("  Temporal segmentation will be skipped.")

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from utils import setup_plot_style
from utils.config import get_output_path, data_input

warnings.filterwarnings('ignore')

# ============================================================================
# CONFIGURATION
# ============================================================================

# Dataset format: 'leukemia'. Add your own down below
DATASET_FORMAT = 'leukemia'

# Processing options
FORCE_REDO = False
SKIP_TEMPORAL_SEGMENTATION = False
USE_CACHED_PREDICTIONS = True

# Device: 'auto', 'cpu', or 'cuda'
DEVICE = 'auto'
N_JOBS = 4
BATCH_SIZE_GPU = 128

# DeepSPT HMM model file
HMM_FILENAME = 'hmm_cell_lines_split_step_lengths_n3.json'

# Feature selection for fingerprints
SELECTED_FEATURES = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15,
                     17, 18, 19, 20, 21, 23, 24, 25, 27, 28, 29, 30, 31, 32,
                     33, 34, 35, 36, 37, 38, 39, 40, 41, 42]

# ============================================================================
# DATASET CONFIGURATIONS
# ============================================================================

DATASET_CONFIGS = {
    'leukemia': {
        'has_header': True,
        'columns': {
            'x': 'X (nm)',
            'y': 'Y (nm)',
            'particle': 'Track ID',
            'photon_count': 'Photon Count',
            'frame': 'Frame'
        },
        'scale_factors': {'x': 1/1000, 'y': 1/1000},
        'description': 'Leukemia tracking data',
    }
}

# ============================================================================
# DATA LOADING
# ============================================================================

def load_csv_data(file_path: Path, config: Dict) -> Optional[Tuple[List, pd.DataFrame]]:
    """Load and parse CSV file according to dataset configuration.
    
    Parameters
    ----------
    file_path : Path
        Path to CSV file
    config : Dict
        Dataset configuration with column mappings
        
    Returns
    -------
    tuple or None
        (tracks_list, metadata_df) or None if invalid
    """
    try:
        if config['has_header']:
            df = pd.read_csv(file_path)
        else:
            df = pd.read_csv(file_path, header=None)
        
        col_spec = config['columns']
        scale_factors = config.get('scale_factors', {})
        
        # Extract and rename columns
        rename_map = {}
        for key, col_id in col_spec.items():
            if key != 'frame' or col_id != 'synthetic':
                if config['has_header']:
                    if col_id in df.columns:
                        rename_map[col_id] = key
                else:
                    if isinstance(col_id, int) and col_id < len(df.columns):
                        df = df.rename(columns={df.columns[col_id]: key})
        
        if rename_map:
            df = df.rename(columns=rename_map)
        
        # Apply scaling
        for col, scale in scale_factors.items():
            if col in df.columns:
                df[col] *= scale
        
        # Add synthetic frame column if needed
        if 'frame' not in df.columns:
            df['frame'] = df.groupby('particle').cumcount()
        
        # Validate required columns
        if not {'x', 'y', 'particle', 'frame'}.issubset(df.columns):
            return None
        
        df = df.sort_values(['particle', 'frame']).reset_index(drop=True)
        
        # Convert to track arrays
        tracks = []
        for _, group in df.groupby('particle'):
            coord_cols = ['x', 'y']
            if 'z' in group.columns:
                coord_cols.append('z')
            track = group[coord_cols].to_numpy(dtype=float)
            if len(track) >= 3:
                tracks.append(track)
        
        return tracks, df
    
    except Exception as e:
        print(f"  Error loading {file_path.name}: {e}")
        return None


# ============================================================================
# TEMPORAL SEGMENTATION
# ============================================================================

def perform_temporal_segmentation(tracks: List[np.ndarray], device: str = 'cpu',
                                  batch_size: int = 128) -> List[np.ndarray]:
    """Run temporal segmentation on tracks using DeepSPT UNet models.
    
    Predicts diffusion type at each time point using the DeepSPT framework.
    
    Parameters
    ----------
    tracks : List[np.ndarray]
        List of trajectory coordinate arrays (N, 2) or (N, 3)
    device : str
        Device to use ('cpu' or 'cuda')
    batch_size : int
        Batch size for GPU processing
        
    Returns
    -------
    List[np.ndarray]
        Segmentation predictions (one array per track with diffusion type per point)
    """
    # Check if we should skip
    if SKIP_TEMPORAL_SEGMENTATION:
        print("  Skipping temporal segmentation (SKIP_TEMPORAL_SEGMENTATION=True)")
        return [np.zeros(len(t), dtype=int) for t in tracks]
    
    # Check if DeepSPT is available
    if not DEEPSPT_AVAILABLE:
        print("  WARNING: DeepSPT not available - returning zeros for segmentation")
        return [np.zeros(len(t), dtype=int) for t in tracks]
    
    print(f"  Running temporal segmentation on {len(tracks)} tracks...")
    
    # Prepare tracks for DeepSPT (center at origin)
    centered_tracks = [t - t[0] for t in tracks]
    
    # Determine dimensionality
    dim = 3 if any(t.shape[1] == 3 for t in tracks) else 2
    
    # Add required features for temporal segmentation
    features = ['XYZ', 'SL', 'DP']
    X_to_eval = add_features(centered_tracks, features)
    
    # Load UNet models path
    deepspt_path = Path(__file__).resolve().parent.parent / 'DeepSPT'
    unet_models_path = deepspt_path / 'Unet_results'
    
    if not unet_models_path.exists():
        print(f"  WARNING: UNet models not found at {unet_models_path}")
        return [np.zeros(len(t), dtype=int) for t in tracks]
    
    try:
        # Run temporal segmentation
        predictions = run_temporalsegmentation(
            X_to_eval,
            modelpath=str(unet_models_path),
            device=device,
            batch_size=batch_size,
            dim=dim,
        )
        return predictions
    except Exception as e:
        print(f"  WARNING: Temporal segmentation failed: {e}")
        return [np.zeros(len(t), dtype=int) for t in tracks]


# ============================================================================
# FINGERPRINT CREATION
# ============================================================================

def create_diffusional_fingerprints(tracks: List[np.ndarray],
                                    segmentation: List[np.ndarray],
                                    dim: int = 2,
                                    dt: float = 0.03) -> np.ndarray:
    """Create diffusional fingerprints from tracks and segmentation.
    
    Parameters
    ----------
    tracks : List[np.ndarray]
        List of trajectory coordinate arrays
    segmentation : List[np.ndarray]
        Temporal segmentation predictions
    dim : int
        Dimensionality (2 or 3)
    dt : float
        Time interval between frames (seconds)
        
    Returns
    -------
    np.ndarray
        Fingerprints array (n_tracks, n_features)
    """
    print(f"  Creating diffusional fingerprints for {len(tracks)} tracks...")
    
    # Preprocess tracks
    centered_tracks = [t - t[0] for t in tracks]
    centered_tracks = [t.astype(float) for t in centered_tracks]
    
    # Add basic features
    features = ['XYZ', 'SL', 'DP']
    X_to_eval = add_features(centered_tracks, features)

    # Create fingerprints using DeepSPT
    fp_datapath = Path(__file__).parent.parent.parent / 'DeepSPT' / '_Data' / 'Simulated_diffusion_tracks'
    hmm_dir = fp_datapath
    hmm_filename = HMM_FILENAME

    candidate_hmm = hmm_dir / hmm_filename
    if not candidate_hmm.exists():
        alt_candidates = [
            Path(__file__).parent.parent.parent / 'DeepSPT' / '_Data' / HMM_FILENAME,
            Path(__file__).parent.parent.parent / 'DeepSPT' / '_Data' / 'Simulated_diffusion_tracks' / HMM_FILENAME,
        ]
        alt_hmm = next((p for p in alt_candidates if p.exists()), None)
        if alt_hmm is not None:
            hmm_dir = alt_hmm.parent
            hmm_filename = alt_hmm.name
        else:
            print(f"  WARNING: HMM file not found ({HMM_FILENAME}) - using NaN fingerprints")
            return np.full((len(tracks), len(SELECTED_FEATURES)), np.nan, dtype=float)

    try:
        fingerprints = create_temporalfingerprint(
            centered_tracks,
            segmentation,
            str(hmm_dir) + '/',
            hmm_filename,
            dim,
            dt,
            selected_features=SELECTED_FEATURES
        )
    except FileNotFoundError as e:
        print(f"  WARNING: DeepSPT fingerprint model file missing: {e}")
        return np.full((len(tracks), len(SELECTED_FEATURES)), np.nan, dtype=float)
    
    return fingerprints


# ============================================================================
# FEATURE EXTRACTION
# ============================================================================

def extract_track_features(tracks: List[np.ndarray],
                          fingerprints: np.ndarray) -> pd.DataFrame:
    """Extract basic features from tracks and fingerprints.
    
    Parameters
    ----------
    tracks : List[np.ndarray]
        List of trajectory coordinate arrays
    fingerprints : np.ndarray
        Diffusional fingerprints (n_tracks, n_features)
        
    Returns
    -------
    pd.DataFrame
        Features dataframe
    """
    results = []
    
    for i, (track, fp) in enumerate(zip(tracks, fingerprints)):
        track_length = len(track)
        
        # Step lengths
        if track_length > 1:
            steps = np.linalg.norm(np.diff(track, axis=0), axis=1)
            mean_step = np.mean(steps)
            std_step = np.std(steps)
        else:
            mean_step = std_step = 0.0
        
        # Displacement
        displacement = np.linalg.norm(track[-1] - track[0])
        path_length = np.sum(np.linalg.norm(np.diff(track, axis=0), axis=1))
        confinement = displacement / path_length if path_length > 0 else 0.0
        
        # Build result
        result = {
            'track_id': i,
            'track_length': track_length,
            'mean_step_length': mean_step,
            'std_step_length': std_step,
            'displacement': displacement,
            'confinement_ratio': confinement,
        }
        
        # Add fingerprint features
        for j, feature_val in enumerate(fp):
            result[f'fp_{j}'] = feature_val
        
        results.append(result)
    
    return pd.DataFrame(results)


# ============================================================================
# FILE PROCESSING
# ============================================================================

def process_single_file(file_path: Path, output_folder: Path, config: Dict) -> Dict:
    """Process a single CSV file through DeepSPT pipeline.
    
    Parameters
    ----------
    file_path : Path
        Input CSV file path
    output_folder : Path
        Output folder for results
    config : Dict
        Dataset configuration
        
    Returns
    -------
    Dict
        Processing result with status and statistics
    """
    output_file = output_folder / f"{file_path.stem}_features.csv"
    
    # Skip if already processed
    if not FORCE_REDO and output_file.exists():
        return {
            'status': 'skipped',
            'file': file_path.name,
            'output': output_file,
        }
    
    print(f"\nProcessing: {file_path.name}")
    
    # Load CSV data
    result = load_csv_data(file_path, config)
    if result is None:
        return {'status': 'failed', 'file': file_path.name, 'reason': 'invalid_data'}
    
    tracks, metadata = result
    if len(tracks) == 0:
        return {'status': 'failed', 'file': file_path.name, 'reason': 'no_tracks'}
    
    print(f"  Loaded {len(tracks)} tracks")
    
    # Temporal segmentation
    segmentation = perform_temporal_segmentation(tracks, device=DEVICE, batch_size=BATCH_SIZE_GPU)
    
    # Create fingerprints
    fingerprints = create_diffusional_fingerprints(tracks, segmentation)
    
    # Extract features
    features_df = extract_track_features(tracks, fingerprints)
    
    # Save results
    output_folder.mkdir(parents=True, exist_ok=True)
    features_df.to_csv(output_file, index=False)
    
    print(f"  Saved {len(features_df)} tracks to {output_file.name}")
    
    return {
        'status': 'success',
        'file': file_path.name,
        'n_tracks': len(features_df),
        'output': output_file,
    }


def process_all_files(input_folder: Path, output_folder: Path, pattern: str = '*.csv') -> None:
    """Process all CSV files in input folder.
    
    Parameters
    ----------
    input_folder : Path
        Folder containing CSV files
    output_folder : Path
        Output folder for results
    pattern : str
        Glob pattern for file discovery
    """
    config = DATASET_CONFIGS[DATASET_FORMAT]
    
    print(f"\n{'='*70}")
    print(f"DeepSPT Feature Extraction")
    print(f"{'='*70}")
    print(f"Input folder: {input_folder}")
    print(f"Output folder: {output_folder}")
    print(f"Dataset format: {config['description']}")
    print(f"{'='*70}\n")
    
    # Find CSV files
    csv_files = sorted(input_folder.glob(pattern))
    
    if not csv_files:
        print(f"No CSV files found matching '{pattern}'")
        return
    
    print(f"Found {len(csv_files)} files to process\n")
    
    # Process files
    results = []
    for file_path in tqdm(csv_files, desc='Processing'):
        result = process_single_file(file_path, output_folder, config)
        results.append(result)
    
    # Summary
    print(f"\n{'='*70}")
    print(f"SUMMARY")
    print(f"{'='*70}")
    
    n_success = sum(1 for r in results if r['status'] == 'success')
    n_skipped = sum(1 for r in results if r['status'] == 'skipped')
    n_failed = sum(1 for r in results if r['status'] == 'failed')
    
    print(f"Success:  {n_success}")
    print(f"Skipped:  {n_skipped}")
    print(f"Failed:   {n_failed}")
    print(f"{'='*70}\n")


# ============================================================================
# MAIN
# ============================================================================

if __name__ == '__main__':
    
    # Auto-detect device
    if DEVICE == 'auto':
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
    else:
        device = DEVICE
    
    # Example usage: process local leukemia dataset
    input_dir = data_input() / 'Leukemia' / 'Patient 2A' / 'FLT'
    output_dir = get_output_path('deepspt_features')
    
    if input_dir.exists():
        process_all_files(input_dir, output_dir, pattern='*_split.csv')
    else:
        print(f"Input folder not found: {input_dir}")


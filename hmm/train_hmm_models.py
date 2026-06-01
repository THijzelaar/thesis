#!/usr/bin/env python3
"""
Train HMM models from CSV tracking data.

This script loads CSV files from a folder, converts tracks to step-length
sequences (sqrt(dx^2 + dy^2)), trains a pomegranate HiddenMarkovModel with
Normal emissions, and saves the model to a JSON file.

Features:
- Support for multiple dataset types (cell_lines, leukemia, mRNA, pleural_samples, nanofitins)
- Flexible configuration-based column mapping
- Automatic column detection (with or without headers)
- Configurable scale factors and file patterns

Usage example:
    python train_hmm_models.py --dataset mrna --input-folder ./data/mrna --output model_mrna.json --n-components 4

Available datasets:
    - tracking_software: Cell Lines/Leukemia with headers
    - mrna: mRNA dataset (2D, no headers)
    - pleural_samples: Pleural samples (no headers)
    - nanofitins: Nanofitins dataset (no headers)
"""

from pathlib import Path
import json
import numpy as np
import pandas as pd
from tqdm import tqdm
from pomegranate import HiddenMarkovModel, NormalDistribution


class DatasetConfig:
    """Dataset configuration handler."""
    
    @staticmethod
    def get_default_configs():
        """Get predefined dataset configurations."""
        return {
            'tracking_software': {
                'has_header': True,
                'columns': {
                    'x': 'X (nm)',
                    'y': 'Y (nm)',
                    'z': 'Z (nm)',
                    'particle': 'Track ID',
                    'frame': 'Frame'
                },
                'scale_factors': {'x': 1/1000, 'y': 1/1000, 'z': 1/1000},
                'file_patterns': ['*_split.csv'],
                'exclude_patterns': [],
                'description': 'ROIspotsred tracking software (Cell Lines/Leukemia)'
            },
            
            'nanofitins': {
                'has_header': False,
                'columns': {
                    'x': 4,
                    'y': 5,
                    'particle': 2,
                    'frame': 'synthetic'
                },
                'scale_factors': {'x': 0.117, 'y': 0.117},
                'file_patterns': ['ROIspots_*.csv'],
                'exclude_patterns': [],
                'description': 'Nanofitins dataset (no header, synthetic frame column)'
            },
            
            'pleural_samples': {
                'has_header': False,
                'columns': {
                    'x': 4,
                    'y': 5,
                    'particle': 2,
                    'frame': 1
                },
                'scale_factors': {'x': 1/1000, 'y': 1/1000},
                'file_patterns': ['ROI_C1_*.csv'],
                'exclude_patterns': ['*Track_Info.csv'],
                'description': 'Pleural samples dataset (no header)'
            },
            
            'mrna': {
                'has_header': False,
                'columns': {
                    'x': 4,
                    'y': 5,
                    'particle': 2,
                    'frame': 7
                },
                'scale_factors': {'x': 1, 'y': 1},
                'file_patterns': ['pos_*.csv'],
                'exclude_patterns': [],
                'description': 'mRNA dataset (2D, no header)'
            }
        }
    
    @classmethod
    def get_config(cls, dataset_name='tracking_software'):
        """Get configuration for specified dataset."""
        configs = cls.get_default_configs()
        if dataset_name not in configs:
            raise ValueError(f"Unknown dataset: {dataset_name}. Available: {list(configs.keys())}")
        return configs[dataset_name]


def process_csv_file_for_tracks(file_path, dataset_config):
    """
    Process a single CSV file and return list of track arrays.
    
    Parameters:
    -----------
    file_path : str or Path
        Path to CSV file
    dataset_config : dict
        Dataset configuration with columns, scale_factors, has_header
        
    Returns:
    --------
    list : List of (N, 2) numpy arrays representing tracks
    """
    from pathlib import Path as PathLib
    
    file_tracks = []
    file_path = PathLib(file_path).resolve()
    
    try:
        config = dataset_config
        
        # Load CSV with or without header
        if config['has_header']:
            df = pd.read_csv(file_path)
        else:
            df = pd.read_csv(file_path, header=None)
        
        # Extract columns
        col_spec = config['columns']
        scale_factors = config.get('scale_factors', {})
        
        # Get column data
        data_dict = {}
        frame_type = None
        
        for key in ['x', 'y', 'z', 'particle', 'frame']:
            if key not in col_spec:
                continue
            
            col_id = col_spec[key]
            
            # Handle synthetic frame
            if col_id == 'synthetic':
                frame_type = 'synthetic'
                continue
            
            # Get column by name or index
            if isinstance(col_id, str):
                if col_id in df.columns:
                    data_dict[key] = df[col_id].values
                else:
                    raise KeyError(f"Column '{col_id}' not found")
            else:  # Integer index
                if col_id < len(df.columns):
                    data_dict[key] = df.iloc[:, col_id].values
                else:
                    raise IndexError(f"Column index {col_id} out of range")
        
        # Build processed dataframe
        df_processed = pd.DataFrame()
        
        # Add coordinates with scaling
        if 'x' in data_dict:
            scale = scale_factors.get('x', 1.0)
            df_processed['x'] = data_dict['x'].astype(float) * scale
        
        if 'y' in data_dict:
            scale = scale_factors.get('y', 1.0)
            df_processed['y'] = data_dict['y'].astype(float) * scale
        
        if 'z' in data_dict:
            scale = scale_factors.get('z', 1.0)
            df_processed['z'] = data_dict['z'].astype(float) * scale
        
        # Add particle IDs
        if 'particle' in data_dict:
            df_processed['particle'] = data_dict['particle']
        else:
            raise ValueError("'particle' column not found")
        
        # Add frame information
        if frame_type == 'synthetic':
            df_processed['frame'] = df_processed.groupby('particle').cumcount()
        elif 'frame' in data_dict:
            df_processed['frame'] = data_dict['frame'].astype(int)
        else:
            df_processed['frame'] = df_processed.groupby('particle').cumcount()
        
        # Sort by particle and frame
        df_processed = df_processed.sort_values(by=['particle', 'frame']).reset_index(drop=True)
        
        # Extract tracks
        for pid, g in df_processed.groupby('particle'):
            # Use available coordinates
            coord_cols = ['x', 'y']
            if 'z' in df_processed.columns:
                coord_cols.append('z')
            
            coords = g[coord_cols].to_numpy(dtype=float)
            if coords.shape[0] >= 3:
                file_tracks.append(coords)
    
    except Exception as e:
        print(f"Skipping {file_path.name}: {e}")
    
    return file_tracks


def load_tracks_from_folder(folder: Path, dataset_name='tracking_software'):
    """
    Load tracks from CSV files in folder using dataset configuration.
    
    Parameters:
    -----------
    folder : Path
        Folder containing CSV files
    dataset_name : str
        Name of dataset configuration to use
        
    Returns:
    --------
    list : List of (N, 2) or (N, 3) numpy arrays representing tracks
    """
    # Get dataset configuration
    config = DatasetConfig.get_config(dataset_name)
    file_patterns = config.get('file_patterns', ['*.csv'])
    exclude_patterns = config.get('exclude_patterns', [])
    
    # Discover files using patterns
    csv_files = []
    for pattern in file_patterns:
        csv_files.extend(folder.glob(pattern))
    
    # Filter out excluded patterns
    if exclude_patterns:
        csv_files_filtered = []
        for file in csv_files:
            excluded = False
            for exclude_pattern in exclude_patterns:
                if file.match(exclude_pattern):
                    excluded = True
                    break
            if not excluded:
                csv_files_filtered.append(file)
        csv_files = csv_files_filtered
    
    csv_files = list(set(csv_files))
    
    if not csv_files:
        print(f"No CSV files found in {folder} with patterns {file_patterns}")
        return []
    
    print(f"Found {len(csv_files)} CSV files")
    print(f"Dataset configuration: {config['description']}")
    
    # Single-threaded processing for debugging
    tracks = []
    
    for file_path in tqdm(csv_files, desc="Loading CSV files"):
        file_result = process_csv_file_for_tracks(file_path, config)
        if file_result:
            tracks.extend(file_result)
    
    print(f"Loaded {len(tracks)} valid tracks from {folder}")
    return tracks


def build_steplength_sequences(tracks):
    """From list of tracks (Nx2 or Nx3 arrays) build step-length sequences.

    Returns list of arrays shaped (L, 1) suitable for pomegranate training.
    """
    sequences = []
    for t in tracks:
        # Compute step lengths (Euclidean distance)
        diffs = np.diff(t, axis=0)
        sl = np.sqrt(np.sum(diffs**2, axis=1))
        
        # Filter empty or nan sequences
        sl = sl[~np.isnan(sl)]
        if sl.size == 0:
            continue
        sequences.append(sl.reshape(-1, 1))
    
    print(f"Built {len(sequences)} step-length sequences")
    return sequences


def train_hmm(sequences, n_components=4, random_state=0):
    """Train HMM from step-length sequences."""
    if HiddenMarkovModel is None or NormalDistribution is None:
        raise RuntimeError("pomegranate not available. Please install pomegranate to train HMMs.")

    print(f"Training HMM with {n_components} components on {len(sequences)} sequences")
    model = HiddenMarkovModel.from_samples(
        NormalDistribution, 
        n_components=n_components, 
        X=sequences, 
        verbose=True, 
        random_state=random_state, 
        n_jobs=12, 
        max_iterations=100
    )
    model.bake()
    return model


def save_model_json(model, outpath: Path):
    """Save HMM model to JSON file."""
    outpath = Path(outpath)
    
    # Ensure parent directory exists
    try:
        outpath.parent.mkdir(parents=True, exist_ok=True)
    except PermissionError:
        print(f"Warning: Permission denied for directory {outpath.parent}")
        print(f"Attempting to save to current directory instead...")
        outpath = Path.cwd() / outpath.name
        outpath.parent.mkdir(parents=True, exist_ok=True)
    
    # Write JSON file
    try:
        s = model.to_json()
        with open(outpath, 'w') as f:
            f.write(s)
        print(f"Saved HMM model to {outpath}")
    except Exception as e:
        print(f"Error saving model: {e}")
        raise


def main(dataset_name='mrna', input_folder=None, output_file=None, n_components=4, random_state=42):
    """
    Train HMM from CSV tracking data.
    
    Parameters:
    -----------
    dataset_name : str
        Dataset type: 'tracking_software', 'mrna', 'pleural_samples', 'nanofitins'
    input_folder : Path or str
        Folder containing CSV files. If None, uses dataset defaults.
    output_file : Path or str
        Output path for HMM model JSON file
    n_components : int
        Number of HMM states
    random_state : int
        Random seed for reproducibility
    """
    # Set input folder defaults
    if input_folder is None:
        if dataset_name == 'mrna':
            input_folder = Path(r'D:\000 - Data Tijmen\mRNA_datasets\Test Sample')
        elif dataset_name == 'tracking_software':
            input_folder = Path(r'D:\000 - Data Tijmen\Cell lines')
        else:
            input_folder = Path(r'D:\000 - Data Tijmen')
    else:
        input_folder = Path(input_folder)
    
    # Require output file
    if output_file is None:
        raise ValueError("output_file parameter is required")
    output_file = Path(output_file)
    
    print("="*60)
    print(f"HMM Training Script - {dataset_name.upper()}")
    print("="*60)
    print(f"Input folder: {input_folder}")
    print(f"Output file: {output_file}")
    print(f"Components: {n_components}")
    print("="*60)
    
    # Load tracks
    tracks = load_tracks_from_folder(input_folder, dataset_name=dataset_name)
    if not tracks:
        print("No tracks loaded; aborting")
        return
    
    # Build step-length sequences
    sequences = build_steplength_sequences(tracks)
    if not sequences:
        print("No valid step-length sequences; aborting")
        return
    
    # Train HMM
    model = train_hmm(sequences, n_components=n_components, random_state=random_state)
    save_model_json(model, output_file)
    print("\nHMM training completed successfully!")


if __name__ == '__main__':
    main(output_file=r'C:\Users\20203080\OneDrive - TU Eindhoven\Documents\Uni\Thesis\Scripts\DeepSPT\_Data\Simulated_diffusion_tracks\mrna_test_hmm.json')


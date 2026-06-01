#!/usr/bin/env python3
"""
DeepSPT Automated Parameter Extraction for CSV Files
====================================================

This script automatically processes all CSV files in a specified folder using the DeepSPT framework
for single particle tracking analysis. It performs temporal segmentation, creates diffusional
fingerprints, and extracts comprehensive diffusional parameters for each trajectory.

Features:
- Automatic skip of already processed files (checks for existing output)
- Force redo option to reprocess all files
- Parallel processing for improved performance
- Comprehensive error handling and progress tracking

Requirements:
- DeepSPT framework (https://github.com/JKaestelHansen/DeepSPT)
- CSV files with columns: ['x', 'y', 'z', 'particle', 'frame'] for 3D or ['x', 'y', 'particle', 'frame'] for 2D

Usage:
    Fill in the hyperparameters in the main() function and run the script.
"""

import os
import sys
from utils.config import data_root
BASE_DATA_PATH = str(data_root())
import pickle
import pandas as pd
import numpy as np
import torch
import warnings
from pathlib import Path
from joblib import Parallel, delayed
from tqdm import tqdm
from pomegranate import HiddenMarkovModel
from multiprocessing import Pool
import shutil
from glob import glob
# Add DeepSPT to path
sys.path.append('../DeepSPT')

import deepspt_src
from deepspt_src.deepspt_helper_functions import add_features,  run_temporalsegmentation, create_temporalfingerprint
from deepspt_src.hypopt_temporal_segmentation import hypoptUNet

# Suppress warnings
warnings.filterwarnings("ignore")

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
                    'minSequence', 'stdSequence', 'simSeq'])

class DeepSPTProcessor:
    """High-performance DeepSPT processor for automated parameter extraction from CSV files."""
    
    def __init__(self, input_folder, output_folder, dim=3, dt=1.0, device='auto', n_jobs=4, dataset_config=None, force_redo=False, skip_temporal_segmentation=False, batch_size=128, use_cached_predictions=False, custom_patient_id_map=None, process_healthy_only=False):
        """
        Initialize the DeepSPT processor.
        
        Parameters:
        -----------
        input_folder : str
            Path to folder containing CSV files
        output_folder : str  
            Path to save extracted parameters
        dim : int
            Dimensionality (2 or 3)
        dt : float
            Frame rate in seconds
        device : str
            'auto', 'cpu', or 'cuda'
        n_jobs : int
            Number of parallel jobs for processing
        dataset_config : str or dict
            Dataset configuration. Can be a preset name ('standard', 'tracking_software', 
            'nanofitins', 'pleural_samples', 'mrna') or a custom dict.
        force_redo : bool
            If True, reprocess files even if output already exists
        skip_temporal_segmentation : bool
            If True, skip temporal segmentation and use fake ensemble predictions (much faster)
        batch_size : int
            Batch size for GPU processing (higher values = more constant GPU usage)
        use_cached_predictions : bool
            If True, use cached pickle files (ensemble_score.pkl, ensemble_pred.pkl) if they exist,
            skipping temporal segmentation for faster processing
        custom_patient_id_map : dict, optional
            Dictionary mapping file patterns to patient IDs. Example: {'*Healthy*.csv': '2H'}
            Useful for remapping healthy cell files to different patient IDs.
        process_healthy_only : bool
            If True, only process *Healthy*.csv files (ignore _split.csv files)
        """
        self.input_folder = Path(input_folder)
        self.output_folder = Path(output_folder)
        self.dim = dim
        self.dt = dt
        self.n_jobs = n_jobs
        self.force_redo = force_redo
        self.skip_temporal_segmentation = skip_temporal_segmentation
        self.use_cached_predictions = use_cached_predictions
        self.batch_size = batch_size
        self.custom_patient_id_map = custom_patient_id_map or {}
        self.process_healthy_only = process_healthy_only
        
        # Set up dataset configuration
        if dataset_config is None:
            dataset_config = 'tracking_software'
        
        if isinstance(dataset_config, str):
            self.set_dataset_config(dataset_config)
        else:
            self.set_dataset_config('custom', dataset_config)
        
        # Create output directory
        self.output_folder.mkdir(parents=True, exist_ok=True)
        
        # Set device
        if device == 'auto':
            self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        else:
            self.device = device
   # Use a relative path (relative to this script file)
        try:
            base_dir = Path(__file__).resolve().parent
        except NameError:
            # Running in interactive mode (e.g., Jupyter notebook)
            base_dir = Path.cwd()
        # DeepSPT is one folder up from this script file
        self.model_path = str(base_dir.parent / "DeepSPT" / "mlruns" / "3")

        print(f" DeepSPT Processor initialized:")
        print(f"  Input folder: {self.input_folder}")
        print(f"  Output folder: {self.output_folder}")
        print(f"  Dimensions: {self.dim}D")
        print(f"  Device: {self.device}")
        print(f"  Parallel jobs: {self.n_jobs}")
        print(f"  Batch size: {self.batch_size}")
        print(f"  Skip temporal segmentation: {self.skip_temporal_segmentation}")
        print(f"  Use cached predictions: {self.use_cached_predictions}")
        if self.skip_temporal_segmentation:
            print(f"  WARNING: Fast mode enabled - using fake temporal segmentation!")
        if self.use_cached_predictions:
            print(f"  INFO: Will use cached pickle files if available, skipping temporal segmentation!")
        
        # Initialize models only if we're doing real temporal segmentation
        if not self.skip_temporal_segmentation:
            self._load_models()
        else:
            print("Skipping model loading for fast mode")
        
    @staticmethod
    def get_default_dataset_configs():
        """
        Get predefined dataset configurations.
        
        Each config specifies:
        - has_header: Whether CSV has column headers
        - columns: Column identifiers (names if has_header=True, indices if has_header=False)
        - scale_factors: Optional scaling for coordinates
        - file_patterns: Glob patterns to find files in input folder
        - exclude_patterns: Glob patterns to exclude from file discovery
        - description: Dataset description
        
        Returns:
        --------
        dict : Dataset configuration dictionary
        """
        return {
            'standard': {
                'has_header': True,
                'columns': {
                    'x': 'x',
                    'y': 'y',
                    'z': 'z',
                    'particle': 'particle',
                    'photon_count': 'photon_count',
                    'frame': 'frame'
                },
                'scale_factors': {'x': 1.0, 'y': 1.0, 'z': 1.0},
                'file_patterns': ['*.csv'],
                'exclude_patterns': [],
                'description': 'Standard DeepSPT format'
            },
            
            'tracking_software': {
                'has_header': True,
                'columns': {
                    'x': 'X (nm)',
                    'y': 'Y (nm)',
                    'particle': 'Track ID',
                    'photon_count': 'Photon Count',
                    'frame': 'Frame'
                },
                'scale_factors': {'x': 1/1000, 'y': 1/1000, 'z': 1/1000},  # Convert nm to μm
                'file_patterns': ['*_split.csv', '*Healthy*.csv'],  # Include healthy cell files
                'exclude_patterns': [],
                'hmm_filename': 'hmm_cell_lines_split_step_lengths_n3.json',
                'description': 'ROIspotsred tracking software (Cell Lines/Leukemia)'
            },
            
            'nanofitins': {
                'has_header': False,
                'columns': {
                    'x': 4,
                    'y': 5,
                    'particle': 2,
                    'photon_count': 7,
                    'frame': 'synthetic'  # Generate synthetic frame from groupby
                },
                'scale_factors': {'x': 0.117, 'y': 0.117},
                'file_patterns': ['ROIspots_*.csv'],
                'exclude_patterns': [],
                'hmm_filename': 'hmm_cell_lines_split_step_lengths_n3.json',
                'description': 'Nanofitins dataset (no header, synthetic frame column)'
            },
            
            'pleural_samples': {
                'has_header': False,
                'columns': {
                    'x': 4,
                    'y': 5,
                    'particle': 2,
                    'photon_count': 7,
                    'frame': 1
                },
                'scale_factors': {'x': 1/1000, 'y': 1/1000},  # Convert to μm
                'file_patterns': ['ROI_C1_*.csv'],
                'exclude_patterns': ['*Track_Info.csv'],
                'hmm_filename': 'hmm_cell_lines_split_step_lengths_n3.json',
                'description': 'Pleural samples dataset (no header)'
            },

            'Cetuximab_EGF_Experiments': {
                'has_header': False,
                'columns': {
                    'x': 4,
                    'y': 5,
                    'particle': 2,
                    'photon_count': 7,
                    'frame': 1
                },
                'scale_factors': {'x': 1/1000, 'y': 1/1000},  # Convert to μm
                'file_patterns': ['ROI_C*.csv'],
                'exclude_patterns': ['*Track_Info.csv'],
                'hmm_filename': 'hmm_cell_lines_split_step_lengths_n3.json',
                'description': 'Cetuximab EGF Experiments dataset (no header)'
            },

            'Cetuximab_EGF_Experiments_header': {
                'has_header': True,
                'columns': {
                    'x': ' X (nm)',
                    'y': 'Y (nm)',
                    'particle': 'Track ID',
                    'photon_count': 'Photon Count',
                    'frame': 'Frame'
                },
                'scale_factors': {'x': 1/1000, 'y': 1/1000},  # Convert to μm
                'file_patterns': ['image_*_tracks.csv'],
                'exclude_patterns': ['*Track_Info.csv'],
                'hmm_filename': 'hmm_cell_lines_split_step_lengths_n3.json',
                'description': 'Cetuximab EGF Experiments dataset (header)'
            },
            
            
            'mrna': {
                'has_header': False,
                'columns': {
                    'x': 4,
                    'y': 5,
                    'particle': 2,
                    'photon_count': 12,
                    'frame': 7
                },
                'scale_factors': {'x': 1, 'y': 1},  
                'file_patterns': ['pos_*.csv'],
                'exclude_patterns': [],
                'hmm_filename': 'mrna_test_hmm.json',
                'description': 'mRNA dataset (2D, header with column names)'
            }
        }
    
    def set_dataset_config(self, config_name='tracking_software', custom_config=None):
        """
        Set dataset configuration for CSV parsing.
        
        Parameters:
        -----------
        config_name : str
            Name of predefined config: 'standard', 'tracking_software', 'nanofitins', 
            'pleural_samples', 'mrna', or 'custom'
        custom_config : dict
            Custom configuration if config_name='custom'
            Required keys: 'has_header', 'columns', 'scale_factors'
            
            Example:
            {
                'has_header': True,
                'columns': {
                    'x': 'Position X',
                    'y': 'Position Y',
                    'particle': 'Particle ID',
                    'frame': 'Time'
                },
                'scale_factors': {'x': 1.0, 'y': 1.0},
                'description': 'My custom dataset'
            }
        """
        if config_name == 'custom' and custom_config is not None:
            self.dataset_config = custom_config
        else:
            configs = self.get_default_dataset_configs()
            if config_name in configs:
                self.dataset_config = configs[config_name]
            else:
                raise ValueError(f"Unknown config_name: {config_name}. Available: {list(configs.keys())}")
        
        print(f"Dataset configuration set: {self.dataset_config.get('description', 'Custom config')}")
        print(f"  Has header: {self.dataset_config['has_header']}")
        print(f"  Columns: {self.dataset_config['columns']}")
        print(f"  Scale factors: {self.dataset_config.get('scale_factors', {})}")
        
    def _load_models(self):
        """Load pre-trained DeepSPT models."""

        # Allow the user to specify the model path
        model_path = self.model_path

        # Find all model files ending with '_UNETmodel.torch'
        model_files = sorted(glob(f"{model_path}/**/*_UNETmodel.torch", recursive=True))

        if model_files:
            self.unet_models = model_files
            print(f"Successfully found {len(model_files)} models in {model_path}")
        else:
            print(f"No valid models found in {model_path}")
            self.unet_models = []

    def load_csv_data(self, file_path):
        """
        Load and validate CSV data using the configured dataset config.
        
        Parameters:
        -----------
        file_path : str or Path
            Path to CSV file
            
        Returns:
        --------
        tuple : (tracks_array, track_metadata) or None if invalid
        """
        file_path = Path(file_path)
        print(f"\n{'='*60}")
        print(f"PROCESSING FILE: {file_path.name}")
        print(f"{'='*60}")
        
        try:
            config = self.dataset_config
            
            # Load CSV with or without header
            if config['has_header']:
                df = pd.read_csv(file_path)
                print(f"Loaded CSV with header. Columns: {list(df.columns)}")
            else:
                df = pd.read_csv(file_path, header=None)
                print(f"Loaded CSV without header. Shape: {df.shape}")
            
            print(f"Successfully read CSV with {len(df)} rows")
            
            # Extract column specifications
            col_spec = config['columns']
            scale_factors = config.get('scale_factors', {})
            
            # Get column data
            data_dict = {}
            frame_type = None  # Track whether frame is synthetic or from data
            
            for key in ['x', 'y', 'z', 'particle', 'frame', 'photon_count']:
                if key not in col_spec:
                    continue
                
                col_id = col_spec[key]
                
                # Handle synthetic frame column
                if col_id == 'synthetic':
                    # Mark that we need synthetic frame, don't store data yet
                    frame_type = 'synthetic'
                    continue
                
                # Get column data by name or index
                if isinstance(col_id, str):
                    if col_id in df.columns:
                        data_dict[key] = df[col_id].values
                    else:
                        raise KeyError(f"Column '{col_id}' not found. Available columns: {list(df.columns)}")
                else:  # Integer index
                    if col_id < len(df.columns):
                        data_dict[key] = df.iloc[:, col_id].values
                    else:
                        raise IndexError(f"Column index {col_id} out of range (max {len(df.columns)-1})")
            
            # Create DataFrame with standardized column names
            df_processed = pd.DataFrame()
            
            # Add spatial coordinates with scaling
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
                raise ValueError("'particle' column not specified in config")
            
            # Add frame information
            if frame_type == 'synthetic':
                # Generate synthetic frame column from groupby
                df_processed['frame'] = df_processed.groupby('particle').cumcount()
                print("Generated synthetic 'frame' column from particle groupby")
            elif 'frame' in data_dict:
                df_processed['frame'] = data_dict['frame'].astype(int)
            else:
                # If no frame column, generate one
                df_processed['frame'] = df_processed.groupby('particle').cumcount()
                print("Generated synthetic 'frame' column (not specified in config)")
            
            # Add photon count information if available
            if 'photon_count' in data_dict:
                df_processed['photon_count'] = data_dict['photon_count'].astype(float)
                print("Loaded photon count data")
            
            # Sort by particle and frame
            df_processed = df_processed.sort_values(by=['particle', 'frame']).reset_index(drop=True)
            print(f"Data sorted by particle and frame")
            
            # Convert to tracks format
            print(f"Converting to tracks format...")
            tracks_data = []
            track_metadata = []
            
            unique_particles = df_processed['particle'].unique()
            print(f"Found {len(unique_particles)} unique particles")
            
            valid_tracks = 0
            short_tracks = 0
            
            # Determine which coordinates to use (2D or 3D)
            coord_cols = ['x', 'y']
            if 'z' in df_processed.columns:
                coord_cols.append('z')
            
            for track_id, group in df_processed.groupby('particle'):
                coords = group[coord_cols].values.astype(float)
                frames = group['frame'].values.astype(int)
                
                # Filter valid tracks (minimum 3 points)
                if len(coords) >= 3:
                    tracks_data.append(coords)
                    
                    # Create metadata entry
                    metadata_entry = {
                        'track_id': track_id,
                        'length': len(coords),
                        'frames': frames
                    }
                    
                    # Add median photon count if available
                    if 'photon_count' in df_processed.columns:
                        photon_values = group['photon_count'].values.astype(float)
                        median_photon = np.median(photon_values)
                        metadata_entry['median_photon_count'] = median_photon
                    
                    track_metadata.append(metadata_entry)
                    valid_tracks += 1
                else:
                    short_tracks += 1
            
            print(f"Track statistics:")
            print(f"  Valid tracks (≥3 points): {valid_tracks}")
            print(f"  Short tracks (<3 points): {short_tracks}")
            
            if valid_tracks == 0:
                error_msg = "No valid tracks found (all tracks have <3 points)"
                print(f"{error_msg}")
                raise ValueError(error_msg)
            
            print(f"Successfully processed {len(tracks_data)} tracks")
            return np.array(tracks_data, dtype=object), track_metadata
            
        except Exception as e:
            print(f"Failed to read CSV file {file_path.name}. Error: {e}")
            import traceback
            traceback.print_exc()
            return None
    
    def load_cached_predictions(self, csv_folder):
        """
        Check if cached pickle files exist and load them.
        
        Parameters:
        -----------
        csv_folder : Path
            Path to the folder where pickle files should be located
            
        Returns:
        --------
        tuple : (ensemble_pred, ensemble_score) or (None, None) if files don't exist
        """
        csv_folder = Path(csv_folder)
        ensemble_pred_file = csv_folder / "ensemble_pred.pkl"
        ensemble_score_file = csv_folder / "ensemble_score.pkl"
        
        print(f"  Looking for cached predictions in: {csv_folder}")
        
        # Check if both files exist
        if ensemble_pred_file.exists() and ensemble_score_file.exists():
            try:
                print(f"  Found cached predictions in {csv_folder.name}")
                
                # Load the pickle files
                with open(ensemble_pred_file, 'rb') as f:
                    ensemble_pred = pickle.load(f)
                
                with open(ensemble_score_file, 'rb') as f:
                    ensemble_score = pickle.load(f)
                
                print(f"  Loaded cached predictions: {len(ensemble_pred)} tracks")
                return ensemble_pred, ensemble_score
                
            except Exception as e:
                print(f"  ✗ Error loading cached predictions: {e}")
                print("  Will recompute predictions instead")
                return None, None
        else:
            missing_files = []
            if not ensemble_pred_file.exists():
                missing_files.append(str(ensemble_pred_file))
            if not ensemble_score_file.exists():
                missing_files.append(str(ensemble_score_file))
            print(f"  ✗ Cached predictions not found:")
            for f in missing_files:
                print(f"    Missing: {f}")
            return None, None
            
    def perform_temporal_segmentation(self, tracks):
        """
        Perform temporal segmentation using the DeepSPT `run_temporalsegmentation` function.
        If skip_temporal_segmentation is True, return fake predictions (all zeros).

        Parameters:
        -----------
        tracks : array-like
            Array of trajectory coordinates

        Returns:
        --------
        array : Segmentation predictions (real or fake)
        """
        if self.skip_temporal_segmentation:
            print("Creating fake temporal segmentation (all zeros) for fast mode...")
            # Create fake ensemble predictions - all zeros with same shape as tracks
            fake_predictions = []
            for track in tracks:
                # Create zero predictions for each track
                fake_pred = np.zeros(len(track))
                fake_predictions.append(fake_pred)
            
            print(f"Created fake temporal segmentation for {len(tracks)} tracks")
            return fake_predictions
        
        # Original temporal segmentation code
        # Initialize variables to avoid UnboundLocalError
        ensemble_score, ensemble_pred = None, None
  
        try:
            # Center tracks at origin
            centered_tracks = [track - track[0] for track in tracks]

            # Add dummy labels for segmentation
            dummy_labels = [np.ones(len(track)) * 0.5 for track in centered_tracks]
            min_max_len = 601 #max(len(track) for track in centered_tracks) + 1
            X_padtoken = 0 #max(len(track) for track in centered_tracks) - min(len(track) for track in centered_tracks)
            y_padtoken = 10 #max(len(dummy_labels[i]) for i in range(len(dummy_labels))) - min(len(dummy_labels[i]) for i in range(len(dummy_labels)))

            centered_tracks = [track.astype(float) for track in centered_tracks]
            features = ['XYZ', 'SL', 'DP']
            X_to_eval = add_features(centered_tracks, features)


            
            # Run temporal segmentation using the DeepSPT function
            ensemble_score, ensemble_pred = run_temporalsegmentation(
                self.unet_models,
                X_to_eval,
                dummy_labels,
                use_mlflow=False,
                dir_name='',
                device=self.device,
                dim=self.dim,
                min_max_len=min_max_len,
                X_padtoken=X_padtoken,
                y_padtoken=y_padtoken,
                batch_size=self.batch_size,
                rerun_segmentaion=True,
                savename_score=f'{self.output_folder}/ensemble_score.pkl',
                savename_pred=f'{self.output_folder}/ensemble_pred.pkl',
                use_temperature=True
            )

            print("Temporal segmentation completed")

            return ensemble_pred
        
        except Exception as e:
            print(f"Error in temporal segmentation: {str(e)}")
            print("Falling back to fake temporal segmentation...")
            # Create fake ensemble predictions as fallback
            fake_predictions = []
            for track in tracks:
                fake_pred = np.zeros(len(track))
                fake_predictions.append(fake_pred)
            return fake_predictions

    def validate_and_filter_segmentation(self, tracks, segmentation, min_length=3):
        """
        Validate and filter temporal segmentation predictions.
        
        Removes tracks with predictions/length < min_length.
        Each track has N points, so predictions should have N values.
        
        Parameters:
        -----------
        tracks : list
            List of trajectory coordinate arrays
        segmentation : list
            List of prediction arrays (one per track)
        min_length : int
            Minimum track length to keep (default: 3)
            
        Returns:
        --------
        tuple : (filtered_tracks, filtered_segmentation, validation_results)
        """
        validation_results = {
            'total_tracks': len(tracks),
            'removed_short_tracks': 0,
            'removed_mismatched': 0,
            'kept_tracks': 0,
            'removed_indices': [],
            'errors': []
        }
        
        # Check if segmentation exists and has correct length
        if segmentation is None:
            raise ValueError("Segmentation predictions are None")
        
        if len(segmentation) != len(tracks):
            raise ValueError(
                f"Number of predictions ({len(segmentation)}) doesn't match number of tracks ({len(tracks)})"
            )
        
        # Filter tracks and predictions
        filtered_tracks = []
        filtered_segmentation = []
        
        for i, (track, pred) in enumerate(zip(tracks, segmentation)):
            track_length = len(track)
            pred_length = len(pred) if pred is not None else 0
            
            # Check if track meets minimum length requirement
            if track_length < min_length:
                validation_results['removed_short_tracks'] += 1
                validation_results['removed_indices'].append((i, 'short', track_length))
                continue
            
            # Check if prediction matches track length
            if pred is None or pred_length != track_length:
                validation_results['removed_mismatched'] += 1
                validation_results['removed_indices'].append((i, 'mismatch', f'{pred_length} vs {track_length}'))
                continue
            
            # Track and prediction are valid - keep them
            filtered_tracks.append(track)
            filtered_segmentation.append(pred)
            validation_results['kept_tracks'] += 1
        
        validation_results['is_valid'] = (
            validation_results['removed_short_tracks'] == 0 and 
            validation_results['removed_mismatched'] == 0 and
            len(validation_results['errors']) == 0
        )
        
        return filtered_tracks, filtered_segmentation, validation_results

    def create_diffusional_fingerprints(self, tracks, segmentation):
        """
        Create diffusional fingerprints using proper DeepSPT functions.
        Based on usage_example1.py - uses create_temporalfingerprint.
        
        Automatically filters out:
        - Tracks with length < 3
        - Predictions that don't match track length
        
        Parameters:
        -----------
        tracks : list
            List of trajectory coordinate arrays
        segmentation : array-like
            Temporal segmentation results (predictions per step for each track)
            
        Returns:
        --------
        tuple : (fingerprints_array, filtered_tracks, filtered_segmentation, validation_results)
            - fingerprints_array: Diffusional fingerprints array
            - filtered_tracks: Tracks that passed filtering
            - filtered_segmentation: Predictions that passed filtering
            - validation_results: Dictionary with filtering statistics
        """
        print(f"Creating diffusional fingerprints using DeepSPT for {len(tracks)} tracks...")

        # Validate and filter segmentation predictions (remove short tracks and mismatches)
        print("Validating and filtering temporal segmentation predictions...")
        filtered_tracks, filtered_segmentation, validation = self.validate_and_filter_segmentation(
            tracks, segmentation, min_length=3
        )
        
        print(f"  Total tracks: {validation['total_tracks']}")
        print(f"  Removed (short, length < 3): {validation['removed_short_tracks']}")
        print(f"  Removed (mismatched length): {validation['removed_mismatched']}")
        print(f"  Kept for fingerprinting: {validation['kept_tracks']}")
        
        if validation['errors']:
            print(f"  Errors encountered:")
            for error in validation['errors']:
                print(f"    - {error}")
        
        if not validation['is_valid'] and validation['removed_short_tracks'] == 0 and validation['removed_mismatched'] == 0:
            print(f"  WARNING: Segmentation issues detected")
        elif validation['is_valid']:
            print(f"  All predictions validated successfully")

        # Process tracks for DeepSPT format
        print("Preprocessing tracks for DeepSPT...")
        
        # Get HMM filename from dataset configuration
        hmm_filename = self.dataset_config.get('hmm_filename', 'hmm_cell_lines_split_step_lengths_n3.json')
        
        # Base path for fingerprint data
        fp_datapath = r'C:\Users\20203080\OneDrive - TU Eindhoven\Documents\Uni\Thesis\Scripts\DeepSPT\_Data\Simulated_diffusion_tracks\\'

        selected_features = [0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,17,18,
                                       19,20,21,23,24,25,27,28,29,30,31,32,33,34,35,36,37,38,39,40,41,42]
        filtered_tracks = [track.astype(float) for track in filtered_tracks]
        
        print(f"Using HMM file: {hmm_filename}")
        
        fingerprints_array = create_temporalfingerprint(
            filtered_tracks,
            filtered_segmentation,
            fp_datapath,
            hmm_filename,
            self.dim,
            self.dt,
            selected_features=selected_features

        )
        print(f"Created temporal fingerprints: {fingerprints_array.shape}")
        return fingerprints_array, filtered_tracks, filtered_segmentation, validation

    def extract_parameters(self, tracks, segmentation, fingerprints, track_metadata=None):
        """
        Extract diffusional parameters from tracks and fingerprints.
        
        Parameters:
        -----------
        tracks : list
            List of trajectory coordinate arrays
        segmentation : array-like
            Temporal segmentation results
        fingerprints : array-like
            Diffusional fingerprints
        track_metadata : list
            Metadata for each track (includes track_id)
            
        Returns:
        --------
        DataFrame : Extracted parameters for each track
        """
        print(f"Extracting parameters for {len(tracks)} tracks...")
        
        results = []
        
        for i, (track, seg, fp) in enumerate(zip(tracks, segmentation, fingerprints)):
            # Basic track properties
            track_length = len(track)
            
            # Get particle ID and photon count from metadata if available
            if track_metadata and i < len(track_metadata):
                track_id = track_metadata[i]['track_id']
                median_photon_count = track_metadata[i].get('median_photon_count', np.nan)
            else:
                track_id = i
                median_photon_count = np.nan
            
            # Step lengths
            if track_length > 1:
                try:
                    step_lengths = np.sqrt(np.sum(np.diff(track, axis=0)**2, axis=1))
                    mean_step_length = np.mean(step_lengths)
                    std_step_length = np.std(step_lengths)
                    total_path_length = np.sum(step_lengths)
                except Exception as e:
                    print(f"Error computing step lengths for track {track_id}: {e}")
                    mean_step_length = 0
                    std_step_length = 0
                    total_path_length = 0
            else:
                mean_step_length = 0
                std_step_length = 0
                total_path_length = 0
            
            # Displacement
            if len(track) > 0:
                displacement = np.sqrt(np.sum((track[-1] - track[0])**2))
            else:
                displacement = 0

            # Calculate confinement ratio = net displacement / total path length
            if displacement > 0 and total_path_length > 0:
                confinement_ratio = displacement / total_path_length
            else:
                confinement_ratio = np.nan

            # Create result dictionary with basic metadata
            result = {
                'track_id': track_id,
                'track_length': track_length,
                'mean_step_length': mean_step_length,
                'std_step_length': std_step_length,
                'displacement': displacement,
            }
            
            # Add fingerprint features with proper column names
            if fingerprints is not None and len(fp) > 0:
                for j, feature_val in enumerate(fp):
                    # Use proper feature names from FP_NAMES
                    if j < len(FP_NAMES):
                        result[FP_NAMES[j]] = feature_val
                    else:
                        # Fallback for any extra features
                        result[f'feature_{j}'] = feature_val
            
            # Add confinement ratio
            result['confinement_ratio'] = confinement_ratio
            
            # Add median photon count as the last column
            result['median_photon_count'] = median_photon_count
            
            results.append(result)
        
        return pd.DataFrame(results)
            
    def _compute_basic_features(self, x, y, z, step_lengths):
        """Compute basic diffusional features as fallback."""
        # Basic MSD analysis - simplified
        positions = np.column_stack([x, y, z]) if z is not None else np.column_stack([x, y])
        msd_values = []
        
        for lag in range(1, min(len(positions), 10)):  # Calculate MSD for first 10 lags
            displacements = []
            for i in range(len(positions) - lag):
                displacement = np.sum((positions[i + lag] - positions[i])**2)
                displacements.append(displacement)
            if displacements:
                msd_values.append(np.mean(displacements))

        # Basic parameters
        features = [
            np.mean(step_lengths),  # Mean step length
            np.std(step_lengths),   # Std step length
            len(x),                 # Track length
            np.mean(msd_values) if len(msd_values) > 0 else 0,  # Mean MSD
            np.max(np.sqrt((x - x[0])**2 + (y - y[0])**2 + (z - z[0] if z is not None else 0)**2)),  # Max displacement
            # Add more basic features as needed
        ]

        # Pad to expected length
        while len(features) < 43:
            features.append(0.0)

        return np.array(features[:43])
            
    def process_single_file(self, file_path, batch_sizes=None):
        """
        Process a single CSV file.
        
        Parameters:
        -----------
        file_path : str or Path
            Path to CSV file
            
        Returns:
        --------
        dict : Processing result with status and extracted data
        """
       
        file_path = Path(file_path)
        
        # The output_folder passed to this processor already has the complete path structure:
        # - For regular files: Leukemia_split/FLT/Patient 10A
        # - For healthy files: Leukemia_split/FLT/Patient 2H
        # So we just need to append the filename stem, not any patient folder names
        
        # Build relative path: filename only (since we're inside a receptor folder)
        relative_path = file_path.relative_to(self.input_folder)
        
        # Build output folder path: output_folder/filename_stem/
        # The output_folder already contains all necessary directory structure
        csv_folder = self.output_folder / relative_path.stem
        combined_file = csv_folder / f"{file_path.stem}_all_tracks_features.csv"
        
        # Debug output
        is_healthy_file = 'healthy' in file_path.name.lower()
        if is_healthy_file:
            print(f"  [Healthy file detected]")
            print(f"    Input folder: {self.input_folder}")
            print(f"    Output folder: {csv_folder}")
            print(f"    Checking for: {combined_file}")
        
        if not self.force_redo and combined_file.exists():
            return {
                'status': f"Skipped {file_path.name}: Already processed (output exists)",
                'success': True,
                'file_name': file_path.name,
                'results_df': None,
                'n_tracks': 0,
                'skipped': True
            }

        # Load data
        data_result = self.load_csv_data(file_path)
        tracks = data_result[0] if data_result is not None else None
        if data_result is None:
            return {
                'status': f"Skipped {file_path.name}: Invalid data format",
                'success': False,
                'file_name': file_path.name,
                'results_df': None,
                'n_tracks': 0
            }

        if len(tracks) == 0:
            return {
                'status': f"Skipped {file_path.name}: No valid tracks found",
                'success': False,
                'file_name': file_path.name,
                'results_df': None,
                'n_tracks': 0
            }

        # Create a folder for the current CSV file
        csv_folder.mkdir(parents=True, exist_ok=True)

        try:
            # Per-batch processing: run segmentation/fingerprinting per batch size and save per-batch outputs
            if batch_sizes is None:
                batch_sizes = [16, 128]

            batch_results = {}
            temp_dir = csv_folder / 'temp_fingerprints'
            temp_dir.mkdir(parents=True, exist_ok=True)

            any_real_fp = False
            chosen_fp_for_export = None
            chosen_filtered_tracks = None
            chosen_filtered_seg = None
            chosen_validation = None

            for bs in batch_sizes:
                print(f"  Running batch size: {bs}")
                prev_bs = getattr(self, 'batch_size', None)
                self.batch_size = bs

                # segmentation (may fallback internally)
                try:
                    segs = self.perform_temporal_segmentation(tracks)
                except Exception as e:
                    print(f"  Segmentation failed for bs={bs}: {e}")
                    segs = [np.zeros(len(t)) for t in tracks]

                # Try fingerprinting
                try:
                    fps, f_tracks, f_segs, validation = self.create_diffusional_fingerprints(tracks, segs)
                    real_fp = True
                except Exception as e:
                    print(f"  Error creating fingerprints for {file_path.name} at bs={bs}: {e}")
                    # attempt recompute once
                    try:
                        segs = self.perform_temporal_segmentation(tracks)
                        fps, f_tracks, f_segs, validation = self.create_diffusional_fingerprints(tracks, segs)
                        real_fp = True
                    except Exception as e2:
                        # fallback to basic features
                        print(f"  Fingerprint creation failed (recompute) for bs={bs}: {e2}")
                        try:
                            fallback_feats = []
                            for t in tracks:
                                if t.ndim == 1:
                                    t = t.reshape(-1, 1)
                                x = t[:, 0] if t.shape[1] > 0 else np.array([])
                                y = t[:, 1] if t.shape[1] > 1 else np.zeros_like(x)
                                z = t[:, 2] if t.shape[1] > 2 else np.zeros_like(x)
                                feats = self._compute_basic_features(x, y, z if z.size>0 else None, np.diff(t, axis=0) if len(t)>1 else np.array([]))
                                fallback_feats.append(feats)
                            fps = np.vstack(fallback_feats)
                            f_tracks = tracks
                            f_segs = segs
                            validation = {'kept_tracks': fps.shape[0]}
                            real_fp = False
                            print(f"  Fallback basic features computed for {fps.shape[0]} tracks (bs={bs})")
                        except Exception as e3:
                            print(f"  Fallback also failed for bs={bs}: {e3}")
                            batch_results[f'bs_{bs}'] = {'status': 'fingerprint_failed', 'error': str(e3)}
                            if prev_bs is not None:
                                self.batch_size = prev_bs
                            continue

                # Save fingerprints and pvals per-batch
                stem = file_path.stem
                fp_name = f"{stem}_fingerprints_bs_{bs}.npy"
                fp_path = temp_dir / fp_name
                if fp_path.exists():
                    base = fp_path.stem
                    idx = 1
                    while (temp_dir / f"{base}_{idx}.npy").exists():
                        idx += 1
                    fp_path = temp_dir / f"{base}_{idx}.npy"
                try:
                    np.save(fp_path, fps)
                except Exception as e:
                    print(f"  Failed to save fingerprints for bs={bs}: {e}")

                # try extract pvals
                pvals = None
                try:
                    arr = np.asarray(fps)
                    if isinstance(fps, dict) and 'pval' in fps:
                        pvals = np.asarray(fps['pval'])
                    elif arr.ndim == 2 and arr.shape[1] > 3:
                        pvals = arr[:, 3]
                except Exception:
                    pvals = None

                pval_name = f"{stem}_pvals_bs_{bs}.csv"
                pval_path = temp_dir / pval_name
                if pval_path.exists():
                    base = pval_path.stem
                    idx = 1
                    while (temp_dir / f"{base}_{idx}.csv").exists():
                        idx += 1
                    pval_path = temp_dir / f"{base}_{idx}.csv"
                if pvals is None:
                    n = validation.get('kept_tracks', 0)
                    pvals = np.full(n, np.nan)
                try:
                    pd.DataFrame({'track_idx': np.arange(len(pvals)), f'pval_bs_{bs}': pvals}).to_csv(pval_path, index=False)
                except Exception as e:
                    print(f"  Failed to save pvals CSV for bs={bs}: {e}")

                batch_results[f'bs_{bs}'] = {
                    'status': 'ok' if real_fp else 'ok_with_fallback',
                    'n_tracks_in': len(tracks),
                    'n_tracks_kept': validation.get('kept_tracks', 0),
                    'fingerprints_path': str(fp_path),
                    'pvals_path': str(pval_path)
                }

                # remember a real fingerprint run for final export
                if real_fp and not any_real_fp:
                    any_real_fp = True
                    chosen_fp_for_export = fps
                    chosen_filtered_tracks = f_tracks
                    chosen_filtered_seg = f_segs
                    chosen_validation = validation

                if prev_bs is not None:
                    self.batch_size = prev_bs

            # After per-batch processing, if a real fingerprint run exists use it to extract full parameters
            if any_real_fp and chosen_fp_for_export is not None:
                try:
                    filtered_metadata = data_result[1][:len(chosen_filtered_tracks)] if data_result[1] else None
                    results_df = self.extract_parameters(chosen_filtered_tracks, chosen_filtered_seg, chosen_fp_for_export, track_metadata=filtered_metadata)
                    results_df.to_csv(combined_file, index=False)
                    print(f"Saved results to: {combined_file}")
                except Exception as e:
                    print(f"  Failed to extract/save full parameters from chosen fingerprints: {e}")
            else:
                results_df = None

            return {
                'status': f"Processed {file_path.name}: per-batch results stored in {temp_dir}",
                'success': True,
                'file_name': file_path.name,
                'results_df': results_df,
                'n_tracks': len(tracks),
                'batch_results': batch_results
            }
            
        except Exception as e:
            print(f"Error processing {file_path.name}: {str(e)}")
            return {
                'status': f"Error processing {file_path.name}: {str(e)}",
                'success': False,
                'file_name': file_path.name,
                'results_df': None,
                'n_tracks': 0
            }


    def process_all_files(self):
        """Process all CSV files in the input folder based on dataset configuration."""
        # Get file patterns from configuration
        config = self.dataset_config
        file_patterns = config.get('file_patterns', ['*.csv'])
        exclude_patterns = config.get('exclude_patterns', [])
        
        # Discover files using patterns
        csv_files = []
        for pattern in file_patterns:
            csv_files.extend(self.input_folder.glob(pattern))
        
        # FILTER: Determine which files to process based on process_healthy_only flag
        if self.process_healthy_only:
            # Only process *Healthy*_split.csv files (not regular healthy files without _split)
            healthy_split_files = [f for f in csv_files if 'healthy' in f.name.lower() and f.name.endswith('_split.csv')]
            csv_files = healthy_split_files
            if not csv_files:
                print(f"No *Healthy*_split.csv files found in {self.input_folder}")
                return
        else:
            # Only process files ending with _split.csv, but only if there's at least one
            split_files = [f for f in csv_files if f.name.endswith('_split.csv')]
            if split_files:
                # If there are any _split.csv files, only process those (excluding healthy files)
                split_files = [f for f in split_files if 'healthy' not in f.name.lower()]
                csv_files = split_files if split_files else []
            # Otherwise, process all files as usual
            
            if not csv_files and split_files:
                # All split files were healthy - skip for regular processing
                print(f"No non-healthy _split.csv files found in {self.input_folder}")
                return
        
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
        
        # Remove duplicates and sort
        csv_files = list(set(csv_files))
        
        # Sort files numerically (1, 2, 3... instead of 1, 10, 100...)
        def extract_number(filename):
            import re
            # Try to extract number from filename
            match = re.search(r'(\d+)', filename.name)
            return int(match.group(1)) if match else 0
        
        csv_files.sort(key=extract_number)

        if not csv_files:
            print(f"No _split.csv files found in {self.input_folder}")
            print(f"Searched with patterns: {file_patterns}")
            if exclude_patterns:
                print(f"Excluded patterns: {exclude_patterns}")
            return
            
        print(f"Found {len(csv_files)} _split.csv files to process")
        
        # Process files individually
        print(f"Processing {len(csv_files)} files individually...")
        results = []
        
        for i, file_path in enumerate(csv_files):
            print(f"\nProcessing file {i+1}/{len(csv_files)}: {file_path.name}")
            result = self.process_single_file(file_path)
            results.append(result)
        
        # Print results summary
        print("\n" + "="*50)
        print("PROCESSING SUMMARY")
        print("="*50)
        
        # Count statistics
        processed = sum(1 for r in results if isinstance(r, dict) and r.get('success') and not r.get('skipped', False))
        skipped = sum(1 for r in results if isinstance(r, dict) and r.get('skipped', False))
        failed = sum(1 for r in results if isinstance(r, dict) and not r.get('success'))
        
        print(f"Total files: {len(csv_files)}")
        print(f"Processed: {processed}")
        print(f"Skipped (already done): {skipped}")
        print(f"Failed: {failed}")
        print("-" * 50)
        
        for result in results:
            if isinstance(result, dict):
                print(result['status'])
            else:
                print(str(result))  # Fallback for any string results
        print("="*50)
        
    def _create_combined_results(self, results):
        """
        Create combined results file from all processed CSV files.
        
        Parameters:
        -----------
        results : list
            List of processing results from each file
        """
        successful_results = []
        for r in results:
            if isinstance(r, dict) and r.get('success') and r.get('results_df') is not None:
                successful_results.append(r)
        
        if not successful_results:
            print("No successful results to combine.")
            return
            
        print(f"\nCombining results from {len(successful_results)} successful files...")
        
        # Combine all DataFrames
        combined_df_list = []
        summary_data = []
        
        for result in successful_results:
            df = result['results_df']
            file_name = result['file_name']
            n_tracks = result['n_tracks']
            
            # Add file source to the dataframe
            df = df.copy()
            df['source_file'] = file_name
            
            # Add to combined list
            combined_df_list.append(df)
            
            # Create summary entry
            summary_data.append({
                'source_file': file_name,
                'n_tracks': n_tracks,
                'mean_track_length': df['track_length'].mean() if 'track_length' in df.columns else 0,
                'std_track_length': df['track_length'].std() if 'track_length' in df.columns else 0,
                'min_track_length': df['track_length'].min() if 'track_length' in df.columns else 0,
                'max_track_length': df['track_length'].max() if 'track_length' in df.columns else 0,
            })
        
        # Create combined DataFrame
        if combined_df_list:
            combined_df = pd.concat(combined_df_list, ignore_index=True)
            
            # Save combined results
            combined_file = self.output_folder / "combined_deepspt_features.csv"
            combined_df.to_csv(combined_file, index=False)
            print(f"Combined results saved: {combined_file}")
            print(f"Total tracks in combined file: {len(combined_df)}")
            
            # Create and save summary
            summary_df = pd.DataFrame(summary_data)
            summary_file = self.output_folder / "processing_summary.csv"
            summary_df.to_csv(summary_file, index=False)
            print(f"Processing summary saved: {summary_file}")
            
            # Create overall statistics
            stats_file = self.output_folder / "overall_statistics.txt"
            with open(stats_file, 'w') as f:
                f.write("DeepSPT Analysis - Overall Statistics\n")
                f.write("="*50 + "\n\n")
                f.write(f"Number of processed files: {len(successful_results)}\n")
                f.write(f"Total number of tracks: {len(combined_df)}\n")
                f.write(f"Average tracks per file: {len(combined_df)/len(successful_results):.1f}\n\n")
                
                if 'track_length' in combined_df.columns:
                    f.write("Track Length Statistics:\n")
                    f.write(f"  Mean: {combined_df['track_length'].mean():.1f} points\n")
                    f.write(f"  Std:  {combined_df['track_length'].std():.1f} points\n")
                    f.write(f"  Min:  {combined_df['track_length'].min():.0f} points\n")
                    f.write(f"  Max:  {combined_df['track_length'].max():.0f} points\n\n")
                
                # Feature statistics (first few numerical features)
                numerical_cols = combined_df.select_dtypes(include=[np.number]).columns
                if len(numerical_cols) > 0:
                    f.write("Feature Statistics (first 5 features):\n")
                    for col in list(numerical_cols)[:5]:
                        if col not in ['track_length', 'track_id']:
                            f.write(f"  {col}: mean={combined_df[col].mean():.4f}, std={combined_df[col].std():.4f}\n")
            
            print(f"Overall statistics saved: {stats_file}")
        else:
            print("No data to combine.")


# ---------------------- TEMPORARY: quick-run fingerprints for two files ----------------------
# This section is intended to be commented/uncommented by the user for quick checks.
# It will NOT overwrite any of the standard output files created by the processor.
# To enable: set RUN_TEMP = True below and call the function with two CSV paths.

RUN_TEMP = True  # <- Set True to run the temporary two-file fingerprinting routine

def run_temp_predictions_for_two_files(processor: DeepSPTProcessor, file1: str, file2: str, save_fingerprints_only: bool = True, batch_sizes=None):
    """
    Temporary helper to run temporal segmentation + fingerprinting for two CSV files and
    print concise summaries. Saves only the fingerprints (npy) into a safe subfolder
    `temp_fingerprints/` inside the processor.output_folder so existing files are not
    overwritten.

    Parameters:
    - processor: an initialized DeepSPTProcessor instance
    - file1, file2: paths to the two CSV files to process
    - save_fingerprints_only: if True, only save the fingerprints arrays (no feature CSVs)

    Behavior:
    - Loads CSVs using processor.load_csv_data()
    - Performs (or simulates) temporal segmentation using processor.perform_temporal_segmentation()
    - Creates fingerprints via processor.create_diffusional_fingerprints()
    - Saves fingerprints as NumPy .npy files under output_folder/temp_fingerprints/<original_stem>_fingerprints.npy
    - Prints short summaries to stdout and returns a dict with results
    """
    temp_dir = Path(processor.output_folder) / 'temp_fingerprints'
    temp_dir.mkdir(parents=True, exist_ok=True)

    if batch_sizes is None:
        batch_sizes = [16, 128]

    results = {}
    for file_path in [file1, file2]:
        results[file_path] = {}
        try:
            print(f"\n--- TEMP RUN: {file_path} ---")
            # Force 2D processing for this temporary run to avoid 3D-related mismatches
            prev_dim = getattr(processor, 'dim', None)
            processor.dim = 2

            data = processor.load_csv_data(file_path)
            if data is None:
                print(f"  Failed to load {file_path}. Skipping.")
                results[file_path] = {'status': 'load_failed'}
                continue

            tracks, metadata = data[0], data[1] if len(data) > 1 else None
            if tracks is None or len(tracks) == 0:
                print(f"  No valid tracks found in {file_path}. Skipping.")
                results[file_path] = {'status': 'no_tracks'}
                continue

            # For each batch size, run segmentation/fingerprinting and save per-batch results
            for bs in batch_sizes:
                print(f"\n  Running batch size: {bs}")
                # temporarily set processor batch size
                prev_bs = getattr(processor, 'batch_size', None)
                processor.batch_size = bs

                # Do segmentation (will return fake predictions if skip_temporal_segmentation True)
                seg = processor.perform_temporal_segmentation(tracks)

                # Validate and create fingerprints (this also filters short/mismatched tracks)
                try:
                    fps, filtered_tracks, filtered_seg, validation = processor.create_diffusional_fingerprints(tracks, seg)
                    used_fps = fps
                    used_validation = validation
                    fallback = False
                except Exception as e:
                    # Diagnostic prints to help identify cause
                    print(f"  Error creating fingerprints for {file_path} at batch {bs}: {e}")
                    try:
                        print(f"  Sample track shape: {np.asarray(tracks[0]).shape if len(tracks)>0 else 'n/a'}")
                        print(f"  Sample seg shape: {np.asarray(seg[0]).shape if len(seg)>0 else 'n/a'}")
                    except Exception:
                        pass
                    # Try a simple fallback: compute basic features per track
                    try:
                        fallback_feats = []
                        for t in tracks:
                            # ensure 3 columns for z handling
                            if t.ndim == 1:
                                t = t.reshape(-1, 1)
                            x = t[:, 0] if t.shape[1] > 0 else np.array([])
                            y = t[:, 1] if t.shape[1] > 1 else np.zeros_like(x)
                            z = t[:, 2] if t.shape[1] > 2 else np.zeros_like(x)
                            feats = processor._compute_basic_features(x, y, z if z.size>0 else None, np.diff(t, axis=0) if len(t)>1 else np.array([]))
                            fallback_feats.append(feats)
                        used_fps = np.vstack(fallback_feats)
                        used_validation = {'kept_tracks': used_fps.shape[0]}
                        fallback = True
                        print(f"  Fallback basic features computed for {used_fps.shape[0]} tracks")
                    except Exception as e2:
                        print(f"  Fallback also failed: {e2}")
                        results[file_path][f'bs_{bs}'] = {'status': 'fingerprint_failed', 'error': str(e), 'fallback_error': str(e2)}
                        # restore previous batch_size
                        if prev_bs is not None:
                            processor.batch_size = prev_bs
                        continue

                # Save fingerprints per-batch (both .npy and .csv for full feature access)
                stem = Path(file_path).stem
                out_name = f"{stem}_fingerprints_bs_{bs}.npy"
                out_path = temp_dir / out_name
                csv_out_name = f"{stem}_all_tracks_features_bs_{bs}.csv"
                csv_out_path = temp_dir / csv_out_name
                
                # Avoid overwrites
                if out_path.exists():
                    base = out_path.stem
                    idx = 1
                    while (temp_dir / f"{base}_{idx}.npy").exists():
                        idx += 1
                    out_path = temp_dir / f"{base}_{idx}.npy"
                
                if csv_out_path.exists():
                    base = csv_out_path.stem
                    idx = 1
                    while (temp_dir / f"{base}_{idx}.csv").exists():
                        idx += 1
                    csv_out_path = temp_dir / f"{base}_{idx}.csv"

                # Save .npy fingerprint array
                try:
                    np.save(out_path, used_fps)
                    print(f"  Fingerprints (bs={bs}) saved: {out_path}")
                except Exception as e:
                    print(f"  Failed to save fingerprints for {file_path} bs={bs}: {e}")
                    results[file_path][f'bs_{bs}'] = {'status': 'save_failed', 'error': str(e)}
                    if prev_bs is not None:
                        processor.batch_size = prev_bs
                    continue

                # Attempt to extract pvals and prepare a CSV with all features
                pvals = None
                try:
                    # Convert fingerprints to DataFrame (handle dict/ndarray/etc.)
                    if isinstance(used_fps, dict):
                        df_fps = pd.DataFrame(used_fps)
                        pvals = df_fps.get('pval', None)
                        if pvals is not None:
                            pvals = pvals.values
                    else:
                        arr = np.asarray(used_fps)
                        if arr.ndim == 2:
                            df_fps = pd.DataFrame(arr)
                            # Try column 8 first (where pval should be in the 47-column CSV format)
                            if arr.shape[1] > 8:
                                pvals = arr[:, 8]
                            elif arr.shape[1] > 3:
                                # Fallback: use column 3
                                pvals = arr[:, 3]
                        else:
                            df_fps = pd.DataFrame()
                except Exception as e:
                    print(f"  Warning: could not extract pvals properly: {e}")
                    df_fps = pd.DataFrame()
                    pvals = None

                # Build comprehensive CSV: combine fingerprints + track metadata if available
                try:
                    if df_fps.empty:
                        # Minimal fallback: just pvals
                        n = used_validation.get('kept_tracks', 0)
                        if pvals is None:
                            pvals = np.full(n, np.nan)
                        df_to_save = pd.DataFrame({'pval': pvals})
                    else:
                        df_to_save = df_fps.copy()
                        # Ensure pval column is present
                        if 'pval' not in df_to_save.columns and pvals is not None:
                            if df_to_save.shape[0] == len(pvals):
                                df_to_save['pval'] = pvals

                    # Save CSV with all features
                    df_to_save.to_csv(csv_out_path, index=False)
                    print(f"  Feature CSV (bs={bs}) saved: {csv_out_path}")
                except Exception as e:
                    print(f"  Warning: failed to save feature CSV for bs={bs}: {e}")

                # Also save a pvals-only CSV for quick comparison (keep existing pvals file behavior)
                pval_name = f"{stem}_pvals_bs_{bs}.csv"
                pval_path = temp_dir / pval_name
                if pval_path.exists():
                    base = pval_path.stem
                    idx = 1
                    while (temp_dir / f"{base}_{idx}.csv").exists():
                        idx += 1
                    pval_path = temp_dir / f"{base}_{idx}.csv"

                try:
                    if pvals is None:
                        # write an empty CSV with NaNs sized to kept_tracks
                        n = used_validation.get('kept_tracks', 0)
                        pvals = np.full(n, np.nan)
                    pd.DataFrame({'track_idx': np.arange(len(pvals)), f'pval_bs_{bs}': pvals}).to_csv(pval_path, index=False)
                    print(f"  Pvals (bs={bs}) saved: {pval_path}")
                except Exception as e:
                    print(f"  Failed to save pvals CSV for bs={bs}: {e}")

                # Record results
                results[file_path][f'bs_{bs}'] = {
                    'status': 'ok' if not fallback else 'ok_with_fallback',
                    'n_tracks_in': len(tracks),
                    'n_tracks_kept': used_validation.get('kept_tracks', 0),
                    'fingerprints_path': str(out_path),
                    'pvals_path': str(pval_path)
                }

                # restore previous batch_size
                if prev_bs is not None:
                    processor.batch_size = prev_bs
                
            # restore previous dim after processing this file
            try:
                if prev_dim is not None:
                    processor.dim = prev_dim
                else:
                    # if no previous dim, keep as 2 (safe default)
                    processor.dim = 2
            except Exception:
                pass
        except Exception as e:
            print(f"  Unexpected error processing {file_path}: {e}")
            results[file_path] = {'status': 'error', 'error': str(e)}

    return results


# If the user has toggled RUN_TEMP, they can edit the two paths below and run this script.
if RUN_TEMP:
    # Automatic example run using the two ROI CSVs used in the analysis helper
    try:
        # Files used by analysis/compare_pval_two_bs.py
        file1 = r"BASE_DATA_PATH\Patient 2A\FLT\ROIspotsred_2_split.csv"
        file2 = r"BASE_DATA_PATH\Patient 2A\FLT\ROIspotsred_Healthy_12_split.csv"

        out_folder = r"C:\Users\20203080\OneDrive - TU Eindhoven\Documents\Uni\Thesis\Results\DeepSPT_Results_Example"

        print("RUN_TEMP enabled: running temp fingerprinting for two example files")
        # Create a processor using fast (skip) temporal segmentation so this runs without UNet models
        p = DeepSPTProcessor(input_folder=Path(file1).parent, output_folder=out_folder, dataset_config='tracking_software', skip_temporal_segmentation=False, use_cached_predictions=False)

        res = run_temp_predictions_for_two_files(p, file1, file2)
        print('\nRUN_TEMP results:')
        for k, v in res.items():
            print(f"  {k}: {v}")
    except Exception as e:
        print('RUN_TEMP automatic invocation failed:', e)
        import traceback
        traceback.print_exc()

# -------------------- END TEMPORARY BLOCK ------------------------------------------------------


def extract_patient_id_for_output(patient_folder_name, file_path):
    """
    Extract patient ID for output folder naming, handling healthy samples.
    
    For healthy files (ROIspotsred_Healthy_*.csv), appends 'H' to patient number.
    Example: Patient 2A with "ROIspotsred_Healthy_16.csv" -> output folder "Patient 2H"
    
    Parameters:
    -----------
    patient_folder_name : str
        Name of patient folder (e.g., "Patient 2A")
    file_path : Path
        Path to the CSV file
        
    Returns:
    --------
    str : Patient ID for output folder (e.g., "Patient 2A" or "Patient 2H")
    """
    import re
    
    # Check if this is a healthy cell file
    is_healthy_file = 'healthy' in file_path.name.lower()
    
    if is_healthy_file:
        # Extract patient number from folder name
        match = re.search(r'(\d+)', patient_folder_name)
        patient_num = match.group(1) if match else '0'
        # Return full folder name format with 'H' suffix for healthy
        return f"Patient {patient_num}H"
    else:
        # Return original folder name (which may contain 'A' or 'B')
        match_ab = re.search(r'(\d+[AB])', patient_folder_name)
        return match_ab.group(1) if match_ab else patient_folder_name


def extract_cell_line_from_foldername(folder_name):
    """
    Extract cell line from experiment folder name.
    Handles both formats:
    - With date prefix: '20250514_NCIH1975_Cetuximab_...' -> 'NCIH1975'
    - Without date prefix: 'NCIH1975_Cetuximab_...' -> 'NCIH1975'
    
    Assumes cell line is alphanumeric starting with letters (not just numbers).
    
    Parameters:
    -----------
    folder_name : str
        Folder name (e.g., 'NCIH1975_Cetuximab_001nM_EGF_025nM' or '20250514_NCIH1975_Cetuximab_EGF')
        
    Returns:
    --------
    str : Cell line name (e.g., 'NCIH1975')
    """
    parts = folder_name.split('_')
    
    # Find the first part that starts with a letter (not pure digits like date)
    for part in parts:
        if part and part[0].isalpha():
            return part
    
    # Fallback to first part if no alphabetic part found
    if len(parts) > 0:
        return parts[0]
    return 'Unknown'


def main():
    """Main function to run the automated parameter extraction for all cell lines and experiments."""

    # Base directory containing all cell line folders with date prefixes
    # Each folder contains experiment condition folders
    # Example configuration (EDIT THESE PATHS if you want to run on another dataset):
    # Use a small, local example folder so the script runs when you press Run.
    BASE_DATA_DIR = r"BASE_DATA_PATH\Patient 2A\FLT"

    DIMENSIONS = 2  # 2 or 3
    FRAME_RATE = 1.0 / 33.3  # seconds per frame
    N_JOBS = 4
    FORCE_REDO = False
    # FAST MODE: skip temporal segmentation and use fake ensemble predictions (much faster)
    # Enabled by default here so a quick Run works without pretrained UNet models.
    SKIP_TEMPORAL_SEGMENTATION = True
    # USE CACHED PREDICTIONS: if True, use cached pickle files if available, skipping temporal segmentation
    USE_CACHED_PREDICTIONS = False
    # Dataset configuration for the example tracking files (matches ROI CSVs used elsewhere)
    DATASET_CONFIG = 'tracking_software'
    # Batch size for first module (UNet models, so GPU memory dependent)
    BATCH_SIZE = 128
    # process healthy samples only
    PROCESS_HEALTHY_ONLY = False

    print("DeepSPT Automated Parameter Extraction - Multiple Cell Lines")
    print("=" * 80)
    print(f"Base data directory: {BASE_DATA_DIR}")
    
    if SKIP_TEMPORAL_SEGMENTATION:
        print("\n   FAST MODE ENABLED: Skipping temporal segmentation")
        print("     Using fake ensemble predictions (all zeros)")
    
    if USE_CACHED_PREDICTIONS:
        print("\n    CACHED PREDICTIONS MODE: Using cached pickle files if available")
    print("=" * 80)

    base_data_path = Path(BASE_DATA_DIR)
    
    if not base_data_path.exists():
        print(f"ERROR: Base data directory does not exist: {BASE_DATA_DIR}")
        return
    
    # Find all cell line folders (those with date prefix like 20250514_CELLLINE_...)
    cell_line_folders = sorted([f for f in base_data_path.iterdir() if f.is_dir()])
    
    if not cell_line_folders:
        print(f"  No cell line folders found in {BASE_DATA_DIR}")
        return
    
    print(f"\nFound {len(cell_line_folders)} cell line folders:")
    for i, folder in enumerate(cell_line_folders, 1):
        cell_line = extract_cell_line_from_foldername(folder.name)
        print(f"  {i}. {folder.name} ({cell_line})")
    
    print("\n" + "=" * 80)
    print("Processing All Cell Lines and Experiments")
    print("=" * 80)
    print("\nFolder structure:")
    print("  Z:\\...\\Cetuximab_EGF_Experiments\\")
    print("  ├── 20250514_NCIH1975_Cetuximab_EGF/")
    print("  │   ├── NCIH1975_Cetuximab_0001nM_EGF_025nM/")
    print("  │   │   ├── ROI_C0_*.csv")
    print("  │   │   └── ROI_C1_*.csv")
    print("  │   └── NCIH1975_Cetuximab_001nM_EGF_025nM/")
    print("  ├── 20250325_MDA468_Cetuximab_EGF/")
    print("  │   ├── MDA468_Cetuximab_*.csv")
    print("  │   └── ...")
    print("  └── ...")
    print("\nOutput structure:")
    print("  {BASE_DATA_DIR}/DeepSPT_Results/")
    print("  ├── NCIH1975/")
    print("  │   ├── NCIH1975_Cetuximab_0001nM_EGF_025nM/")
    print("  │   └── NCIH1975_Cetuximab_001nM_EGF_025nM/")
    print("  ├── MDA468/")
    print("  │   ├── MDA468_Cetuximab_.../")
    print("  │   └── ...")
    print("  └── ...")
    print("=" * 80)
    
    # Track overall statistics
    total_processed = 0
    total_skipped = 0
    results_by_cellline = {}
    
    # Process each cell line folder
    for cell_line_folder in cell_line_folders:
        cell_line = extract_cell_line_from_foldername(cell_line_folder.name)
        
        print(f"\n{'='*80}")
        print(f"CELL LINE: {cell_line} ({cell_line_folder.name})")
        print(f"{'='*80}")
        
        # Find all experiment condition folders within this cell line folder
        experiment_folders = sorted([f for f in cell_line_folder.iterdir() if f.is_dir()])
        
        if not experiment_folders:
            print(f"  No experiment folders found in {cell_line_folder.name}")
            results_by_cellline[cell_line] = {'processed': 0, 'skipped': 0}
            continue
        
        print(f"Found {len(experiment_folders)} experiments for {cell_line}:")
        for i, exp_folder in enumerate(experiment_folders, 1):
            print(f"  {i}. {exp_folder.name}")
        
        cell_line_processed = 0
        cell_line_skipped = 0
        
        # Process each experiment condition
        for exp_folder in [1]:
            input_folder = cell_line_folder
            exp_name = cell_line_folder.name
            
            print(f"\n{'─' * 80}")
            print(f"Processing: {exp_name}")
            print(f"{'─' * 80}")
            
            # Build organized output path
            # Output structure: Z:\9 - Receptor mobility perturbations\Paper\DeepSPT_Results\Cetuximab_EGF_Experiments\{CELLLINE}\{EXPERIMENT_NAME}\
            output_folder = Path(r"D:\Cetuximab") / cell_line 
            
            # Apply fast mode suffix if enabled
            if SKIP_TEMPORAL_SEGMENTATION:
                output_folder = output_folder.parent / f"{output_folder.name}_fast_mode"
            
            # Check what tracking files are available
            csv_files = list(input_folder.glob("*.csv"))
            roi_files = [f for f in csv_files if f.name.startswith("image")]
            
            print(f"Cell line: {cell_line}")
            print(f"Input folder: {input_folder.name}")
            print(f"Output folder: {output_folder}")
            
            if not roi_files:
                print(f"  No ROI_C*.csv tracking files found - skipping")
                cell_line_skipped += 1
                continue
            
            print(f"Found {len(roi_files)} tracking files (ROI_C*.csv)")
            
            # Process with DeepSPT
            try:
                processor = DeepSPTProcessor(
                    input_folder=str(input_folder),
                    output_folder=str(output_folder),
                    dim=DIMENSIONS,
                    dt=FRAME_RATE,
                    device='auto',
                    n_jobs=N_JOBS,
                    dataset_config=DATASET_CONFIG,
                    force_redo=FORCE_REDO,
                    skip_temporal_segmentation=SKIP_TEMPORAL_SEGMENTATION,
                    batch_size=BATCH_SIZE,
                    use_cached_predictions=USE_CACHED_PREDICTIONS
                )
                
                processor.process_all_files()
                cell_line_processed += 1
                print(f"✓ Completed: {exp_name}")
                
            except Exception as e:
                print(f"✗ Error processing {exp_name}: {str(e)}")
                cell_line_skipped += 1
        
        # Summary for this cell line
        print(f"\n{'─' * 80}")
        print(f"CELL LINE SUMMARY: {cell_line}")
        print(f"{'─' * 80}")
        print(f"Experiments processed: {cell_line_processed}/{len(experiment_folders)}")
        print(f"Experiments skipped/failed: {cell_line_skipped}")
        
        results_by_cellline[cell_line] = {'processed': cell_line_processed, 'skipped': cell_line_skipped}
        total_processed += cell_line_processed
        total_skipped += cell_line_skipped
    
    # Final comprehensive summary
    print("\n" + "=" * 80)
    print("PROCESSING COMPLETE - ALL CELL LINES")
    print("=" * 80)
    print(f"\nCell Line Summary:")
    print(f"{'Cell Line':<20} {'Processed':<15} {'Skipped/Failed':<15}")
    print(f"{'-'*50}")
    for cell_line in sorted(results_by_cellline.keys()):
        processed = results_by_cellline[cell_line]['processed']
        skipped = results_by_cellline[cell_line]['skipped']
        print(f"{cell_line:<20} {processed:<15} {skipped:<15}")
    
    print(f"{'-'*50}")
    print(f"{'TOTAL':<20} {total_processed:<15} {total_skipped:<15}")
    
    print(f"\nOutput base directory:")
    # Example output base for quick runs; fingerprints and temporary outputs will be written here
    output_base = Path(r"C:\Users\20203080\OneDrive - TU Eindhoven\Documents\Uni\Thesis\Results\DeepSPT_Results_Example")
    print(f"  {output_base}/")
    for cell_line in sorted(results_by_cellline.keys()):
        print(f"  ├── {cell_line}/")
        print(f"  │   ├── {cell_line}_Experiment_1/")
        print(f"  │   ├── {cell_line}_Experiment_2/")
        print(f"  │   └── ...")
    print("=" * 80)

    

if __name__ == "__main__":
    main()


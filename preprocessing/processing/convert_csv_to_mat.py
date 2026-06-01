#!/usr/bin/env python3
"""
Convert split CSV files to .mat format for analysis using multiprocessing for speed.

The .mat files will contain a 'trajectories' variable that is a cell array
where each element represents a trajectory as a matrix where:
- Rows define coordinates in subsequent timesteps
- Columns represent dimensions [x, y, timestep] for 3D analysis where:
  * x, y: spatial coordinates in micrometers
  * timestep: time interval between consecutive points (typically 1 for consecutive frames)

This follows the format expected by trajectory analysis tools.

Performance Features:
- Uses multiprocessing to load CSV files in parallel
- Automatically detects available CPU cores
- Can be configured for sequential processing for debugging
- Progress bars show real-time loading status
"""

import numpy as np
import pandas as pd
from pathlib import Path
import glob
from scipy.io import savemat
from tqdm import tqdm
import re
import multiprocessing as mp
from functools import partial
import time

def load_tracks_from_csv(csv_file):
    """Load tracks from a single CSV file and return as list of coordinate arrays."""
    try:
        df = pd.read_csv(csv_file)
        
        # Set column names for split files
        expected_columns = ['Channel Index', 'Frame', 'Track ID', 'Steps', 'X (nm)', 'Y (nm)', 
                          'Z (nm)', 'Photon Count', 'Diffusion coeff. (um^2/s)', 'Total Displacement']
        
        if len(df.columns) == len(expected_columns):
            df.columns = expected_columns
        else:
            print(f"Warning: {csv_file} has {len(df.columns)} columns, expected {len(expected_columns)}")
            return []
        
        tracks = []
        track_ids = df['Track ID'].unique()
        
        for track_id in track_ids:
            track_data = df[df['Track ID'] == track_id].copy()
            
            if len(track_data) < 2:  # Skip tracks with less than 2 points
                continue
            
            # Sort by frame to ensure temporal order
            track_data = track_data.sort_values('Frame')
            
            # Extract coordinates and convert nm to μm
            x_coords = track_data['X (nm)'].values / 1000.0  # Convert nm to μm
            y_coords = track_data['Y (nm)'].values / 1000.0
            frames = track_data['Frame'].values
            
            # Calculate timesteps (frame differences)
            if len(frames) > 1:
                timesteps = np.diff(frames)
                # Add a timestep of 1 for the first point (common convention)
                timesteps = np.concatenate([[1], timesteps])
            else:
                timesteps = np.array([1])
            
            # Create trajectory matrix: rows = timesteps, columns = [x, y, timestep]
            trajectory = np.column_stack([x_coords, y_coords, timesteps])
            tracks.append(trajectory)
        
        print(f"Loaded {len(tracks)} tracks from {Path(csv_file).name}")
        return tracks
        
    except Exception as e:
        print(f"Error reading {csv_file}: {e}")
        return []

def process_csv_file_for_multiprocessing(csv_file):
    """Wrapper function for multiprocessing - loads tracks from a CSV file."""
    try:
        tracks = load_tracks_from_csv(csv_file)
        file_info = {
            'file_path': csv_file,
            'file_name': Path(csv_file).name,
            'tracks': tracks,
            'num_tracks': len(tracks)
        }
        return file_info
    except Exception as e:
        return {
            'file_path': csv_file,
            'file_name': Path(csv_file).name,
            'tracks': [],
            'num_tracks': 0,
            'error': str(e)
        }

def convert_csv_to_mat(csv_file, output_dir):
    """Convert a single CSV file to .mat format."""
    
    # Load tracks from CSV
    tracks = load_tracks_from_csv(csv_file)
    
    if not tracks:
        print(f"No valid tracks found in {csv_file}")
        return None
    
    # Create output filename
    csv_path = Path(csv_file)
    mat_filename = csv_path.stem + '.mat'
    output_path = output_dir / mat_filename
    
    # Convert tracks to cell array format
    # In MATLAB/scipy.io, cell arrays are represented as object arrays
    trajectories = np.empty(len(tracks), dtype=object)
    for i, track in enumerate(tracks):
        trajectories[i] = track
    
    # Create the .mat file with 'trajectories' variable
    mat_data = {
        'trajectories': trajectories
    }
    
    # Save as .mat file
    try:
        savemat(output_path, mat_data, format='5')
        print(f"Saved {len(tracks)} trajectories to {output_path}")
        return output_path
    except Exception as e:
        print(f"Error saving {output_path}: {e}")
        return None

def convert_all_split_files_to_single_mat(n_processes=None):
    """Convert all split CSV files to a single .mat format file using multiprocessing.
    
    Args:
        n_processes: Number of processes to use. If None, uses all available CPU cores.
    """
    
    # Define paths
    data_folder = Path(r'C:\Users\20203080\OneDrive - TU Eindhoven\Documents\Uni\Thesis\000 - Data Tijmen')
    output_dir = Path(r'C:\Users\20203080\OneDrive - TU Eindhoven\Documents\Uni\Thesis\Scripts\mat_files')
    output_file = output_dir / "all_trajectories_split.mat"
    
    # Create output directory
    output_dir.mkdir(exist_ok=True)
    
    # Find all split CSV files
    pattern = str(data_folder / "Cell lines/**/FLT/ROIspotsred_*_split.csv")
    split_files = glob.glob(pattern, recursive=True)
    
    print(f"Found {len(split_files)} split CSV files")
    
    if not split_files:
        print("No split files found. Make sure the splitting process has been completed.")
        return
    
    # Determine number of processes
    if n_processes is None:
        n_processes = min(mp.cpu_count(), len(split_files))
    
    print(f"Using {n_processes} processes for parallel loading")
    
    # Process files in parallel
    start_time = time.time()
    
    # Collect all trajectories from all files using multiprocessing
    all_trajectories = []
    file_info = []
    successful_files = 0
    total_errors = 0
    
    if n_processes == 1:
        # Sequential processing for debugging
        print("Processing files sequentially...")
        file_results = []
        for csv_file in tqdm(split_files, desc="Loading trajectories from CSV files"):
            result = process_csv_file_for_multiprocessing(csv_file)
            file_results.append(result)
    else:
        # Parallel processing
        print("Processing files in parallel...")
        with mp.Pool(processes=n_processes) as pool:
            file_results = list(tqdm(
                pool.imap(process_csv_file_for_multiprocessing, split_files),
                total=len(split_files),
                desc="Loading trajectories from CSV files"
            ))
    
    # Collect results
    for result in file_results:
        if 'error' in result:
            print(f"Error processing {result['file_name']}: {result['error']}")
            total_errors += 1
            continue
            
        tracks = result['tracks']
        if tracks:
            all_trajectories.extend(tracks)
            successful_files += 1
            
            # Store file information for each trajectory
            csv_name = Path(result['file_path']).stem
            for _ in tracks:
                file_info.append(csv_name)
    
    loading_time = time.time() - start_time
    print(f"\nLoading completed in {loading_time:.2f} seconds")
    print(f"Successfully processed: {successful_files}/{len(split_files)} files")
    if total_errors > 0:
        print(f"Errors encountered: {total_errors} files")
    
    if not all_trajectories:
        print("No valid trajectories found in any file")
        return
    
    print(f"\nCombining {len(all_trajectories)} trajectories from {len(split_files)} files")
    
    # Convert to cell array format for MATLAB
    trajectories = np.empty(len(all_trajectories), dtype=object)
    for i, track in enumerate(all_trajectories):
        trajectories[i] = track
    
    # Create file info array
    file_names = np.empty(len(file_info), dtype=object)
    for i, name in enumerate(file_info):
        file_names[i] = name
    
    # Create the .mat file with trajectories and metadata
    mat_data = {
        'trajectories': trajectories,
        'file_names': file_names,
        'num_trajectories': len(all_trajectories),
        'num_source_files': len(split_files),
        'source_pattern': "Cell lines/**/FLT/ROIspotsred_*_split.csv"
    }
    
    # Save as .mat file
    try:
        savemat(output_file, mat_data, format='5')
        print(f"Saved {len(all_trajectories)} trajectories to {output_file}")
        
        # Print statistics
        trajectory_lengths = [len(traj) for traj in all_trajectories]
        print(f"\nTRAJECTORY STATISTICS:")
        print(f"Total trajectories: {len(all_trajectories)}")
        print(f"Source files: {len(split_files)}")
        print(f"Min trajectory length: {min(trajectory_lengths)} points")
        print(f"Max trajectory length: {max(trajectory_lengths)} points")
        print(f"Mean trajectory length: {np.mean(trajectory_lengths):.1f} points")
        print(f"Total data points: {sum(trajectory_lengths)}")
        
        # Check timestep statistics
        if len(all_trajectories) > 0 and all_trajectories[0].shape[1] >= 3:
            all_timesteps = []
            for traj in all_trajectories:
                if traj.shape[1] >= 3:
                    all_timesteps.extend(traj[:, 2])
            if all_timesteps:
                print(f"\nTIMESTEP STATISTICS:")
                print(f"Min timestep: {np.min(all_timesteps):.0f}")
                print(f"Max timestep: {np.max(all_timesteps):.0f}")
                print(f"Mean timestep: {np.mean(all_timesteps):.1f}")
                unique_timesteps = np.unique(all_timesteps)
                print(f"Unique timesteps: {unique_timesteps[:10]}{'...' if len(unique_timesteps) > 10 else ''}")
        
        # Create a summary file
        summary_file = output_dir / "combined_conversion_summary.txt"
        with open(summary_file, 'w') as f:
            f.write("Combined CSV to MAT Conversion Summary\n")
            f.write("=" * 50 + "\n")
            f.write(f"Date: {pd.Timestamp.now()}\n")
            f.write(f"Source directory: {data_folder}\n")
            f.write(f"Output file: {output_file}\n")
            f.write(f"Source files processed: {len(split_files)}\n")
            f.write(f"Total trajectories: {len(all_trajectories)}\n")
            f.write(f"Min trajectory length: {min(trajectory_lengths)} points\n")
            f.write(f"Max trajectory length: {max(trajectory_lengths)} points\n")
            f.write(f"Mean trajectory length: {np.mean(trajectory_lengths):.1f} points\n")
            f.write(f"Total data points: {sum(trajectory_lengths)}\n\n")
            
            f.write("Format Details:\n")
            f.write("- Single .mat file contains all trajectories\n")
            f.write("- 'trajectories' is a cell array (object array in Python)\n")
            f.write("- 'file_names' tracks which file each trajectory came from\n")
            f.write("- Each cell contains a matrix: rows=timesteps, columns=[x,y] in μm\n")
            f.write("- Coordinates converted from nm to μm\n")
            f.write("- Only tracks with ≥2 points included\n")
            f.write("- Tracks sorted by frame number within each file\n")
        
        print(f"📄 Summary saved to: {summary_file}")
        return output_file
        
    except Exception as e:
        print(f"Error saving {output_file}: {e}")
        return None

def test_mat_file(mat_file):
    """Test loading and inspecting a .mat file."""
    try:
        from scipy.io import loadmat
        
        print(f"\nTesting {mat_file.name}...")
        mat_data = loadmat(mat_file)
        
        print(f"Variables in file: {list(mat_data.keys())}")
        
        if 'trajectories' in mat_data:
            trajectories = mat_data['trajectories']
            print(f"Number of trajectories: {len(trajectories)}")
            
            # Show metadata if available
            if 'num_trajectories' in mat_data:
                print(f"Metadata - num_trajectories: {mat_data['num_trajectories'][0,0]}")
            if 'num_source_files' in mat_data:
                print(f"Metadata - num_source_files: {mat_data['num_source_files'][0,0]}")
            
            # Show details of first few trajectories
            for i in range(min(5, len(trajectories))):
                traj = trajectories[i]
                print(f"  Trajectory {i}: shape {traj.shape}, length {len(traj)} timesteps")
                if len(traj) > 0:
                    if traj.shape[1] >= 3:  # Check if timestep column exists
                        print(f"    First point: [{traj[0,0]:.3f}, {traj[0,1]:.3f}] μm, timestep: {traj[0,2]:.0f}")
                        print(f"    Last point:  [{traj[-1,0]:.3f}, {traj[-1,1]:.3f}] μm, timestep: {traj[-1,2]:.0f}")
                    else:
                        print(f"    First point: [{traj[0,0]:.3f}, {traj[0,1]:.3f}] μm")
                        print(f"    Last point:  [{traj[-1,0]:.3f}, {traj[-1,1]:.3f}] μm")
                    
                    # Show which file this came from if available
                    if 'file_names' in mat_data and i < len(mat_data['file_names']):
                        file_name = mat_data['file_names'][i]
                        # Handle different string formats from MATLAB
                        if hasattr(file_name, 'item'):
                            file_name = file_name.item()
                        print(f"    Source file: {file_name}")
        
        return True
    except Exception as e:
        print(f"Error testing {mat_file}: {e}")
        return False

if __name__ == '__main__':
    print("Converting all split CSV files to a single .mat format file...")
    print("=" * 60)
    
    # You can specify the number of processes here
    # Use None for automatic detection, 1 for sequential processing, or specify a number
    n_processes = None  # Use all available CPU cores
    # n_processes = 1    # Use for debugging or if multiprocessing causes issues
    # n_processes = 4    # Use specific number of processes
    
    print(f"Available CPU cores: {mp.cpu_count()}")
    
    output_file = convert_all_split_files_to_single_mat(n_processes=n_processes)
    
    # Test the converted file
    if output_file and output_file.exists():
        print(f"\nTesting converted file:")
        test_mat_file(output_file)
        
        print(f"\nConversion complete! Single .mat file created:")
        print(f" {output_file}")
        print(f"File is ready for trajectory analysis tools.")
    else:
        print("No .mat file was created.")

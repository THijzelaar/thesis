#!/usr/bin/env python3
"""
Track Splitting Utility
=======================

Split tracks at large step connections and re-cluster points.

Algorithm:
1. Identify connections (steps) that exceed threshold (default: 0.4 µm)
2. Remove only the problematic connections, keeping all points
3. Re-cluster points using remaining good connections
4. Create new tracks from connected components with ≥2 points

This preserves maximum data while removing tracking artifacts and noise.

Usage:
    python track_splitting.py

    # Or as a module:
    from track_splitting import split_tracks_in_file
    result = split_tracks_in_file(csv_path, threshold=0.4)
"""

import sys
import warnings
from pathlib import Path
from typing import Dict, List, Tuple, Optional
from multiprocessing import Pool, cpu_count

import numpy as np
import pandas as pd
from tqdm import tqdm

warnings.filterwarnings('ignore')

# ---------------------------------------------------------------------------
# Path setup
# ---------------------------------------------------------------------------
_HERE = Path(__file__).resolve().parent
_RESULTS_ROOT = _HERE.parent
_REPO_ROOT = _RESULTS_ROOT.parent

for _p in (_REPO_ROOT, _RESULTS_ROOT):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

# Import utilities
from utils import (
    data_input,
    results_base,
    NM_TO_UM,
)
from utils.track_processing import split_track_by_bad_connections_df as shared_split_track_by_bad_connections_df


# ============================================================================
# TRACK SPLITTING FUNCTIONS
# ============================================================================

def split_track_by_bad_connections(track_data: pd.DataFrame, 
                                    threshold: float = 0.4) -> List[pd.DataFrame]:
    """
    Split a track wherever step length exceeds threshold.
    
    Parameters
    ----------
    track_data : pd.DataFrame
        Track data with 'x', 'y', 'frame' columns
    threshold : float
        Maximum allowed step length in µm
    
    Returns
    -------
    List[pd.DataFrame] : List of sub-tracks
    """
    return shared_split_track_by_bad_connections_df(track_data, threshold=threshold)


def reconnect_tracks(sub_tracks: List[pd.DataFrame], 
                     threshold: float = 0.4,
                     max_frame_gap: int = 3) -> List[pd.DataFrame]:
    """
    Try to reconnect sub-tracks if their endpoints are within threshold.
    
    Parameters
    ----------
    sub_tracks : List[pd.DataFrame]
        List of sub-tracks from splitting
    threshold : float
        Maximum distance for reconnection in µm
    max_frame_gap : int
        Maximum frame gap allowed for reconnection
    
    Returns
    -------
    List[pd.DataFrame] : Potentially reconnected tracks
    """
    if len(sub_tracks) <= 1:
        return sub_tracks
    
    # Sort by start frame
    sub_tracks.sort(key=lambda track: track['frame'].iloc[0])
    
    connected_something = True
    iteration = 0
    max_iterations = 100
    
    while connected_something and len(sub_tracks) > 1 and iteration < max_iterations:
        connected_something = False
        iteration += 1
        
        best_connection = None
        best_frame_gap = float('inf')
        
        for i in range(len(sub_tracks)):
            if connected_something:
                break
            for j in range(len(sub_tracks)):
                if i == j:
                    continue
                
                track1 = sub_tracks[i]
                track2 = sub_tracks[j]
                
                last_point = track1.iloc[-1]
                first_point = track2.iloc[0]
                
                # Check temporal order
                if last_point['frame'] >= first_point['frame']:
                    continue
                
                # Check spatial distance
                distance = np.sqrt((first_point['x'] - last_point['x'])**2 + 
                                  (first_point['y'] - last_point['y'])**2)
                frame_gap = first_point['frame'] - last_point['frame']
                
                if distance <= threshold and frame_gap <= max_frame_gap:
                    if frame_gap < best_frame_gap:
                        best_frame_gap = frame_gap
                        best_connection = (i, j, distance, frame_gap)
        
        if best_connection:
            i, j, distance, frame_gap = best_connection
            connected_track = pd.concat([sub_tracks[i], sub_tracks[j]], ignore_index=True)
            
            # Remove originals (higher index first)
            for idx in sorted([i, j], reverse=True):
                sub_tracks.pop(idx)
            
            sub_tracks.append(connected_track)
            sub_tracks.sort(key=lambda track: track['frame'].iloc[0])
            connected_something = True
    
    # Filter out very short tracks
    return [track for track in sub_tracks if len(track) >= 2]


def process_single_track(track_data: pd.DataFrame, 
                         threshold: float = 0.4) -> List[pd.DataFrame]:
    """
    Two-step track processing:
    1. Split track by removing connections above threshold
    2. Reconnect resulting sub-tracks if endpoints are within threshold
    
    Parameters
    ----------
    track_data : pd.DataFrame
        Track data with 'x', 'y', 'frame' columns
    threshold : float
        Maximum step length in µm
    
    Returns
    -------
    List[pd.DataFrame] : Processed sub-tracks
    """
    if len(track_data) < 2:
        return [track_data]
    
    track_data = track_data.sort_values('frame').reset_index(drop=True)
    
    # Step 1: Split at bad connections
    split_tracks = split_track_by_bad_connections(track_data, threshold)
    
    # Step 2: Try to reconnect
    final_tracks = reconnect_tracks(split_tracks, threshold)
    
    return final_tracks


# ============================================================================
# FILE PROCESSING
# ============================================================================

def split_tracks_in_file(file_path: Path, threshold: float = 0.4) -> Dict:
    """
    Process one CSV file and split tracks at large steps.
    
    Parameters
    ----------
    file_path : Path
        Path to input CSV file
    threshold : float
        Maximum step length in µm
    
    Returns
    -------
    Dict : Processing results including statistics
    """
    file_path = Path(file_path)
    
    try:
        df = pd.read_csv(file_path)
        
        # Standard tracking software column names
        columns = ['Channel Index', 'Frame', 'Track ID', 'Steps', 'X (nm)', 'Y (nm)',
                  'Z (nm)', 'Photon Count', 'Diffusion coeff. (um^2/s)', 'Total Displacement']
        
        if len(df.columns) == len(columns):
            df.columns = columns
        
        # Normalize columns
        df = df.rename(columns={
            'X (nm)': 'x', 'Y (nm)': 'y',
            'Track ID': 'particle', 'Frame': 'frame'
        })
        
        # Convert to µm
        df['x'] = df['x'] / NM_TO_UM
        df['y'] = df['y'] / NM_TO_UM
        
        df = df.sort_values(by=['particle', 'frame']).reset_index(drop=True)
        
        # Process each track
        new_tracks = []
        next_track_id = df['particle'].max() + 1
        clusters_made = 0
        connections_removed = 0
        track_details = []
        
        for track_id, track_group in df.groupby('particle'):
            if len(track_group) < 2:
                new_tracks.append(track_group)
                continue
            
            original_connections = len(track_group) - 1
            clusters = process_single_track(track_group, threshold)
            
            clustered_connections = sum(len(c) - 1 for c in clusters if len(c) > 1)
            removed = original_connections - clustered_connections
            connections_removed += removed
            
            if len(clusters) > 1:
                clusters_made += len(clusters) - 1
                track_details.append({
                    'original_track_id': track_id,
                    'original_length': len(track_group),
                    'num_clusters': len(clusters),
                    'connections_removed': removed,
                    'cluster_lengths': [len(c) for c in clusters]
                })
            
            for i, cluster in enumerate(clusters):
                if i == 0:
                    new_tracks.append(cluster)
                else:
                    cluster = cluster.copy()
                    cluster['particle'] = next_track_id
                    new_tracks.append(cluster)
                    next_track_id += 1
        
        # Combine all tracks
        result_df = pd.concat(new_tracks, ignore_index=True) if new_tracks else df
        
        # Convert back to nm
        result_df['x'] = result_df['x'] * NM_TO_UM
        result_df['y'] = result_df['y'] * NM_TO_UM
        
        # Rename back to original format
        result_df = result_df.rename(columns={
            'x': 'X (nm)', 'y': 'Y (nm)',
            'particle': 'Track ID', 'frame': 'Frame'
        })
        
        # Reorder columns
        column_order = ['Channel Index', 'Frame', 'Track ID', 'Steps', 'X (nm)', 'Y (nm)',
                       'Z (nm)', 'Photon Count', 'Diffusion coeff. (um^2/s)', 'Total Displacement']
        result_df = result_df[column_order]
        
        # Save output
        output_path = file_path.parent / f"{file_path.stem}_split{file_path.suffix}"
        result_df.to_csv(output_path, index=False)
        
        return {
            'filename': file_path.name,
            'output_path': str(output_path),
            'success': True,
            'original_tracks': len(df['particle'].unique()),
            'final_tracks': len(result_df['Track ID'].unique()),
            'clusters_made': clusters_made,
            'connections_removed': connections_removed,
            'track_details': track_details
        }
        
    except Exception as e:
        return {
            'filename': file_path.name,
            'success': False,
            'error': str(e)
        }


def process_files_parallel(file_paths: List[Path], threshold: float = 0.4,
                           n_workers: int = None) -> List[Dict]:
    """Process multiple files in parallel."""
    if n_workers is None:
        n_workers = min(8, cpu_count())
    
    # Wrapper for multiprocessing
    def process_wrapper(fp):
        return split_tracks_in_file(fp, threshold)
    
    results = []
    with Pool(processes=n_workers) as pool:
        for result in tqdm(pool.imap(process_wrapper, file_paths),
                          total=len(file_paths), desc="Processing files"):
            results.append(result)
    
    return results


# ============================================================================
# MAIN
# ============================================================================

def main():
    """Main function to split tracks in cell line data."""
    print("\n" + "=" * 60)
    print("TRACK SPLITTING UTILITY")
    print("=" * 60)
    print("Algorithm: Remove large steps, re-cluster by connectivity")
    print("Threshold: 0.4 µm\n")
    
    # Resolve paths
    try:
        data_root = data_input()
    except Exception as exc:
        print(f"[ERROR] Could not resolve data_input: {exc}")
        return
    
    # Find CSV files
    patterns = [
        "Cell lines/**/FLT/ROIspotsred_*.csv",
        "Leukemia/**/FLT/ROIspotsred_*.csv",
    ]
    
    csv_files = []
    for pattern in patterns:
        found = list(data_root.glob(pattern))
        # Exclude already split and track info files
        found = [f for f in found 
                 if 'Track_Info' not in f.name and '_split' not in f.name]
        csv_files.extend(found)
    
    print(f"Found {len(csv_files)} CSV files to process")
    
    if not csv_files:
        print("No files found!")
        return
    
    # Process files
    results = process_files_parallel(csv_files, threshold=0.4)
    
    # Summary
    successful = sum(1 for r in results if r.get('success', False))
    total_clusters = sum(r.get('clusters_made', 0) for r in results)
    total_removed = sum(r.get('connections_removed', 0) for r in results)
    
    print(f"\n" + "=" * 60)
    print("SUMMARY")
    print("=" * 60)
    print(f"Successfully processed: {successful}/{len(results)} files")
    print(f"Total new tracks created: {total_clusters}")
    print(f"Total connections removed: {total_removed}")
    
    if successful > 0:
        print(f"Average new tracks per file: {total_clusters / successful:.1f}")
        print(f"Average connections removed per file: {total_removed / successful:.1f}")


if __name__ == '__main__':
    main()

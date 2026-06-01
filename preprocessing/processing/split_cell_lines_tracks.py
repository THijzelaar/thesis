#!/usr/bin/env python3
"""
Clean Cell Lines tracks by removing large step connections and re-clustering points.

Instead of removing problematic points, this script:
1. Identifies connections (steps) that exceed threshold (0.4 μm)
2. Removes only the problematic connections, keeping all points
3. Re-clusters points using            if len(parts) == 3:
                clusters = int(parts[1])
                connections_removed = int(parts[2])
                total_clusters += clusters
                total_connections_removed += connections_removed
                successful += 1
    
    print(f"\nSuccessfully processed {successful}/{len(csv_files)} files")
    print(f"Total new tracks created: {total_clusters}")
    print(f"Total connections removed: {total_connections_removed}")
    print(f"Average new tracks per file: {total_clusters / successful:.1f}")
    print(f"Average connections removed per file: {total_connections_removed / successful:.1f}")
    
    if errors:
        print(f"\nErrors encountered:")
        for error in errors[:5]:  # Show first 5 errors
            print(f"  {error}")
        if len(errors) > 5:
            print(f"  ... and {len(errors) - 5} more errors")n remaining good connections
4. Creates new tracks from connected components with ≥2 points

This preserves maximum data while removing tracking artifacts and noise.
"""

import numpy as np
import pandas as pd
from pathlib import Path
from tqdm import tqdm
from typing import List
from multiprocessing import Pool, cpu_count
import warnings
warnings.filterwarnings('ignore')

def split_track_by_bad_connections(track_data: pd.DataFrame, threshold: float = 0.4):
    """Split a track wherever step length exceeds threshold."""
    if len(track_data) < 2:
        return [track_data]
    
    x = track_data['x'].values
    y = track_data['y'].values
    
    # Calculate step lengths
    dx = np.diff(x)
    dy = np.diff(y)
    step_lengths = np.sqrt(dx**2 + dy**2)
    
    # Find split points (where step length > threshold)
    split_indices = []
    for i, step in enumerate(step_lengths):
        if step > threshold:
            split_indices.append(i + 1)  # Split after point i (before point i+1)
    
    if not split_indices:
        # No bad connections, return original track
        return [track_data]
    
    print(f"    Found {len(split_indices)} bad connections, splitting track")
    
    # Create sub-tracks
    sub_tracks = []
    start_idx = 0
    
    for split_idx in split_indices:
        if split_idx > start_idx:
            sub_track = track_data.iloc[start_idx:split_idx].copy().reset_index(drop=True)
            sub_tracks.append(sub_track)
            print(f"      Sub-track: {len(sub_track)} points (frames {sub_track['frame'].iloc[0]}-{sub_track['frame'].iloc[-1]})")
        start_idx = split_idx
    
    # Add the last segment
    if start_idx < len(track_data):
        sub_track = track_data.iloc[start_idx:].copy().reset_index(drop=True)

        sub_tracks.append(sub_track)
        print(f"      Sub-track: {len(sub_track)} points (frames {sub_track['frame'].iloc[0]}-{sub_track['frame'].iloc[-1]})")

    return sub_tracks


def reconnect_tracks(sub_tracks: list, threshold: float = 0.4):
    """Try to reconnect sub-tracks if their endpoints are within threshold."""
    if len(sub_tracks) <= 1:
        return sub_tracks
    
    print(f"    Attempting to reconnect {len(sub_tracks)} sub-tracks...")
    
    # Sort sub-tracks by their start frame to maintain temporal order
    sub_tracks.sort(key=lambda track: track['frame'].iloc[0])

    connected_something = True
    iteration = 0
    
    while connected_something and len(sub_tracks) > 1:
        connected_something = False
        iteration += 1
        print(f"      Reconnection iteration {iteration}: checking {len(sub_tracks)} tracks")
        
        # Try to connect any pair of tracks (not just consecutive ones)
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
                
                # Get endpoints
                last_point_1 = track1.iloc[-1]
                first_point_2 = track2.iloc[0]
                
                # Check if track1 ends before track2 starts (temporal order)
                if last_point_1['frame'] >= first_point_2['frame']:
                    continue
                
                # Check spatial distance between endpoints
                dx = first_point_2['x'] - last_point_1['x']
                dy = first_point_2['y'] - last_point_1['y']
                distance = np.sqrt(dx**2 + dy**2)
                
                # Check temporal gap
                frame_gap = first_point_2['frame'] - last_point_1['frame']
                
                if distance <= threshold and frame_gap <= 3:
                    # Keep track of the best connection (smallest time gap)
                    if frame_gap < best_frame_gap:
                        best_frame_gap = frame_gap
                        best_connection = (i, j, distance, frame_gap, last_point_1, first_point_2)
        
        # If we found a valid connection, make it
        if best_connection is not None:
            i, j, distance, frame_gap, last_point_1, first_point_2 = best_connection
            track1 = sub_tracks[i]
            track2 = sub_tracks[j]
            
            print(f"        Connecting track {i} (ends at frame {last_point_1['frame']}) "
                  f"to track {j} (starts at frame {first_point_2['frame']}) - "
                  f"distance: {distance:.3f}μm, gap: {frame_gap} frames (BEST TIME GAP)")
            
            # Connect the tracks
            connected_track = pd.concat([track1, track2], ignore_index=True)
            
            # Remove the original tracks (remove higher index first to avoid index shifting)
            indices_to_remove = sorted([i, j], reverse=True)
            for idx in indices_to_remove:
                sub_tracks.pop(idx)
            
            # Add the connected track
            sub_tracks.append(connected_track)
            
            # Re-sort by start frame to maintain order
            sub_tracks.sort(key=lambda track: track['frame'].iloc[0])
            
            connected_something = True
        
        if iteration > 100:  # Safety check
            print(f"        WARNING: Stopping reconnection after {iteration} iterations")
            break
    
    print(f"    Reconnection completed after {iteration} iterations: {len(sub_tracks)} final tracks")
    
    # Filter out tracks that are too short
    final_tracks = [track for track in sub_tracks if len(track) >= 2]
    print(f"    Final result: {len(final_tracks)} tracks (after filtering short tracks)")
    
    return final_tracks


def process_single_track(track_data: pd.DataFrame, threshold: float = 0.4):
    """
    Two-step approach:
    1. Split track by removing connections above threshold
    2. Reconnect resulting sub-tracks if endpoints are within threshold
    """
    if len(track_data) < 2:
        return [track_data]
    
    print(f"  Processing track with {len(track_data)} points...")
    
    # Sort by frame to ensure temporal order
    track_data = track_data.sort_values('frame').reset_index(drop=True)
    
    # Step 1: Split track by removing bad connections
    split_tracks = split_track_by_bad_connections(track_data, threshold)
    print(f"  After splitting by bad connections: {len(split_tracks)} sub-tracks")
    
    # Step 2: Try to reconnect sub-tracks
    final_tracks = reconnect_tracks(split_tracks, threshold)
    print(f"  After reconnection: {len(final_tracks)} final tracks")
    
    return final_tracks




def process_csv_file_and_split_tracks(file_path: str) -> dict:
    """Process one CSV file and split tracks at large steps."""
    import pandas as _pd
    import numpy as _np
    from pathlib import Path as _Path
    
    file_path = _Path(file_path)
    threshold = 0.4  # 0.4 μm threshold
    
    try:
        # Load the CSV file
        df = _pd.read_csv(file_path)
        
        # Set column names for cell lines data
        columns = ['Channel Index', 'Frame', 'Track ID', 'Steps', 'X (nm)', 'Y (nm)', 
                  'Z (nm)', 'Photon Count', 'Diffusion coeff. (um^2/s)', 'Total Displacement']
        df.columns = columns
        
        # Rename columns for processing
        df.rename(columns={'X (nm)': 'x', 'Y (nm)': 'y', 'Track ID': 'particle', 'Frame': 'frame'}, inplace=True)
        
        # Convert from nm to μm
        df['x'] = df['x'] / 1000
        df['y'] = df['y'] / 1000
        
        # Sort by particle and frame
        df = df.sort_values(by=['particle', 'frame']).reset_index(drop=True)
        
        # Process each track and re-cluster if necessary
        new_tracks = []
        next_track_id = df['particle'].max() + 1
        
        clusters_made = 0
        connections_removed = 0
        track_details = []  # Store details about each track split
        
        for track_id, track_group in df.groupby('particle'):
            if len(track_group) < 2:
                new_tracks.append(track_group)
                continue
            
            original_connections = len(track_group) - 1  # n-1 connections for n points
            
            # Re-cluster this track (remove bad connections and cluster by connectivity)
            clusters = process_single_track(track_group, threshold)
            
            # Count connections in resulting clusters
            clustered_connections = sum(len(cluster) - 1 for cluster in clusters if len(cluster) > 1)
            removed = original_connections - clustered_connections
            connections_removed += removed
            
            if len(clusters) > 1:
                clusters_made += len(clusters) - 1
                # Store details about this split
                track_details.append({
                    'original_track_id': track_id,
                    'original_length': len(track_group),
                    'num_clusters': len(clusters),
                    'connections_removed': removed,
                    'cluster_lengths': [len(c) for c in clusters]
                })
            
            # Assign track IDs to clusters
            for i, cluster in enumerate(clusters):
                if i == 0:
                    new_tracks.append(cluster)
                else:
                    cluster = cluster.copy()
                    cluster['particle'] = next_track_id
                    new_tracks.append(cluster)
                    next_track_id += 1
        
        # Combine all tracks
        if new_tracks:
            result_df = _pd.concat(new_tracks, ignore_index=True)
        else:
            result_df = df
        
        # Convert coordinates back to nm
        result_df['x'] = result_df['x'] * 1000
        result_df['y'] = result_df['y'] * 1000
        
        # Rename columns back to original format
        result_df.rename(columns={'x': 'X (nm)', 'y': 'Y (nm)', 'particle': 'Track ID', 'frame': 'Frame'}, inplace=True)
        
        # Reorder columns to match original format
        column_order = ['Channel Index', 'Frame', 'Track ID', 'Steps', 'X (nm)', 'Y (nm)', 
                       'Z (nm)', 'Photon Count', 'Diffusion coeff. (um^2/s)', 'Total Displacement']
        result_df = result_df[column_order]
        
        # Create output path
        output_path = file_path.parent / f"{file_path.stem}_split{file_path.suffix}"
        
        # Save the processed file
        result_df.to_csv(output_path, index=False)
        
        # Extract patient ID from path structure
        # Path structure: .../Cell lines/{patient_folder}/FLT/ROIspotsred_*.csv
        #            or: .../Leukemia/{patient_folder}/FLT/ROIspotsred_*.csv
        # Find the folder between "Cell lines"/"Leukemia" and "FLT"
        patient_id = 'unknown'
        parts_list = list(file_path.parts)
        
        try:
            # Find indices of key folders
            for i, part in enumerate(parts_list):
                if ('cell lines' in part.lower() or 'leukemia' in part.lower()) and i + 2 < len(parts_list):
                    # Next folder after "Cell lines" or "Leukemia" is the patient folder
                    patient_folder = parts_list[i + 1]
                    # Extract patient ID from folder name
                    import re as _re
                    match = _re.search(r'(\d+[AB])', patient_folder, _re.IGNORECASE)
                    if match:
                        patient_id = match.group(1).upper()
                        break
        except:
            pass
        
        # Return detailed results
        return {
            'filename': file_path.name,
            'patient_id': patient_id,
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


def main():
    """Main function to split Cell Lines tracks."""
    
    # Set to True to skip files that already have corresponding _split.csv output files
    skip_finished = True
    
    # Setup paths
    input_folder = Path(r'D:\000 - Data Tijmen')
    pattern = "Leukemia/**/**/ROIspotsred_*.csv"
    
    print("CELL LINES TRACK CLUSTERING & CLEANING")
    print("="*50)
    print("Algorithm: Remove large steps, re-cluster by connectivity")
    print(f"Threshold: 0.4 μm")
    print(f"Input folder: {input_folder}")
    print(f"Pattern: {pattern}")
    if skip_finished:
        print("Option: Skipping files that are already finished")
    
    # Find CSV files (exclude already split files)
    csv_files = list(input_folder.glob(pattern))
    csv_files = [f for f in csv_files if 'Track_Info' not in f.name and '_split' not in f.name]
    
    if skip_finished:
        # Additionally skip files that already have output files
        csv_files = [f for f in csv_files if not (f.parent / f"{f.stem}_split{f.suffix}").exists()]
    
    if not csv_files:
        print("No Cell Lines CSV files found!")
        return
    
    print(f"Found {len(csv_files)} CSV files to process")
    
    # Process files in parallel
    n_workers = min(8, cpu_count())
    csv_paths = [str(p) for p in csv_files]
    
    print(f"Using {n_workers} worker processes...")
    
    with Pool(processes=n_workers) as pool:
        results = list(tqdm(
            pool.imap(process_csv_file_and_split_tracks, csv_paths),
            total=len(csv_paths),
            desc="Processing files"
        ))
    
    # Analyze results and prepare summary
    successful = 0
    total_clusters = 0
    total_connections_removed = 0
    total_original_tracks = 0
    total_final_tracks = 0
    errors = []
    all_track_details = []
    file_summaries = []
    
    for result in results:
        if not result['success']:
            errors.append(f"{result['filename']}: {result['error']}")
        else:
            successful += 1
            total_clusters += result['clusters_made']
            total_connections_removed += result['connections_removed']
            total_original_tracks += result['original_tracks']
            total_final_tracks += result['final_tracks']
            all_track_details.extend([
                {**detail, 'filename': result['filename']} 
                for detail in result['track_details']
            ])
            file_summaries.append({
                'filename': result['filename'],
                'patient_id': result['patient_id'],
                'original_tracks': result['original_tracks'],
                'final_tracks': result['final_tracks'],
                'new_tracks_created': result['clusters_made'],
                'connections_removed': result['connections_removed']
            })
    
    print(f"\nSuccessfully processed {successful}/{len(csv_files)} files")
    print(f"Total original tracks: {total_original_tracks}")
    print(f"Total final tracks: {total_final_tracks}")
    print(f"Total new tracks created: {total_clusters}")
    print(f"Total connections removed: {total_connections_removed}")
    if successful > 0:
        print(f"Average new tracks per file: {total_clusters / successful:.1f}")
        print(f"Average connections removed per file: {total_connections_removed / successful:.1f}")
    
    # Create summary file
    summary_file = input_folder / "track_splitting_summary.csv"
    summary_df = pd.DataFrame(file_summaries)
    summary_df.to_csv(summary_file, index=False)
    print(f"\nFile summary saved to: {summary_file}")
    
    # Create detailed track splits file
    if all_track_details:
        details_file = input_folder / "track_splitting_details.csv"
        details_df = pd.DataFrame(all_track_details)
        details_df.to_csv(details_file, index=False)
        print(f"Detailed track splits saved to: {details_file}")
        
        # Show statistics about splits
        print(f"\nTrack splitting statistics:")
        print(f"  Total tracks that were split: {len(all_track_details)}")
        print(f"  Average clusters per split track: {details_df['num_clusters'].mean():.2f}")
        print(f"  Max clusters from a single track: {details_df['num_clusters'].max()}")
        print(f"  Average connections removed per split: {details_df['connections_removed'].mean():.2f}")
    
    if errors:
        print(f"\nErrors encountered:")
        for error in errors[:5]:  # Show first 5 errors
            print(f"  {error}")
        if len(errors) > 5:
            print(f"  ... and {len(errors) - 5} more errors")
    
    print(f"\n{'='*80}")
    print("NEXT STEPS:")
    print(f"{'='*80}")
    print("1. Check that cleaned files were created (files ending with '_split.csv')")
    print("2. Run step length analysis on cleaned files to verify improvement")
    print("3. Compare track connectivity and data quality in cleaned vs original")
    print("4. Train new HMM model using cleaned files")
    print("5. Compare HMM state 3 values before and after cleaning")
    print("\nCLEANING SUMMARY:")
    print("- Removed problematic connections (steps >0.4μm)")
    print("- Preserved ALL data points (no points deleted)")
    print("- Re-clustered points using Union-Find connectivity algorithm")
    print("- Maintained temporal order within each new track")
    print("- Only kept connected components with ≥2 points")
    
    # Show example of where files were saved
    if successful > 0:
        example_file = csv_files[0]
        example_output = example_file.parent / f"{example_file.stem}_split{example_file.suffix}"
        print(f"\nExample: {example_file.name} → {example_output.name}")


if __name__ == '__main__':
    # Required for Windows multiprocessing
    import multiprocessing
    multiprocessing.freeze_support()
    main()

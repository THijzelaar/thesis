#!/usr/bin/env python3
"""
Visualize individual tracks with HMM state predictions.
Creates two figures:
1. All tracks in uniform color (State 4 color from color_config)
2. Tracks colored by predicted HMM states (3-state model)

Shows diverse track characteristics:
- Short vs long tracks
- Confined vs directional movement
- Tracks with multiple state transitions
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from utils import setup_plot_style
setup_plot_style('paper')
from pathlib import Path
from pomegranate import HiddenMarkovModel
import warnings
warnings.filterwarnings('ignore')

# Import color configuration
from color_config import STATE_COLORS_1_BASED, get_state_color

# Import functions from the main script
from hmm_paper_figures_standalone import (
    build_step_length_sequences,
    GetStates,
    load_hmm_model_json
)


def process_csv_file_for_tracks_with_metadata(pth):
    """Process one CSV file and return list of track dictionaries with metadata."""
    import pandas as _pd
    from pathlib import Path as _Path
from thesis.utils.visualization import setup_plot_style, FONT_SIZES

    file_tracks = []
    file_path = _Path(pth).resolve()
    try:
        if 'nanofitins' in str(file_path).lower():
            x_col, y_col, particle_col = 4, 5, 2
            df = _pd.read_csv(file_path, header=None)
            df.rename(columns={x_col: 'x', y_col: 'y', particle_col: 'particle'}, inplace=True)
            df['frame'] = df.groupby('particle').cumcount()
            df['x'] = df['x'] * 0.117
            df['y'] = df['y'] * 0.117
        elif 'pleural samples' in str(file_path).lower() or 'cell lines' in str(file_path).lower() or 'leukemia' in str(file_path).lower():
            x_col, y_col, particle_col = 'X (nm)', 'Y (nm)', 'Track ID'
            df = _pd.read_csv(file_path)
            if 'cell lines' in str(file_path).lower() or 'leukemia' in str(file_path).lower():
                columns = ['Channel Index', 'Frame', 'Track ID', 'Steps', 'X (nm)', 'Y (nm)', 'Z (nm)', 'Photon Count', 'Diffusion coeff. (um^2/s)', 'Total Displacement']
            else:
                columns = ['Channel Index', 'Frame', 'Track ID', 'Steps', 'X (nm)', 'Y (nm)', 'Z (nm)', 'Photon Count', 'Diffusion coeff. (um^2/s)', 'Total Displacement', 'Duration (us)']
            df.columns = columns
            df.rename(columns={x_col: 'x', y_col: 'y', particle_col: 'particle', 'Frame': 'frame'}, inplace=True)
            df['x'] = df['x'] / 1000
            df['y'] = df['y'] / 1000
        else:
            df = _pd.read_csv(file_path)
            if 'Track ID' in df.columns:
                df = df.rename(columns={'Track ID': 'particle'})
            if 'X (nm)' in df.columns and 'x' not in df.columns:
                df = df.rename(columns={'X (nm)': 'x', 'Y (nm)': 'y'})

        if 'frame' not in df.columns:
            group_col = 'particle' if 'particle' in df.columns else df.columns[0]
            df['frame'] = df.groupby(group_col).cumcount()

        if not {'particle', 'x', 'y'}.issubset(set(df.columns)):
            return []

        df = df.sort_values(by=['particle', 'frame']).reset_index(drop=True)
        for pid, g in df.groupby('particle'):
            coords = g[['x', 'y']].to_numpy(dtype=float)
            if coords.shape[0] >= 3:
                file_tracks.append({
                    'track_id': pid,
                    'coords': coords,
                    'source_file': str(file_path)
                })
    except Exception as e:
        print(f"    Skipping {pth}: {e}")
    return file_tracks


def calculate_track_metrics(coords):
    """Calculate metrics to characterize track behavior."""
    if len(coords) < 2:
        return None
    
    # Calculate displacements
    dx = np.diff(coords[:, 0])
    dy = np.diff(coords[:, 1])
    step_lengths = np.sqrt(dx**2 + dy**2)
    
    # Track length (number of points)
    track_length = len(coords)
    
    # Total path length
    path_length = np.sum(step_lengths)
    
    # Net displacement (start to end)
    net_displacement = np.sqrt((coords[-1, 0] - coords[0, 0])**2 + 
                              (coords[-1, 1] - coords[0, 1])**2)
    
    # Confinement ratio (net displacement / path length)
    confinement_ratio = net_displacement / path_length if path_length > 0 else 0
    
    # Radius of gyration (measure of spatial extent)
    center = np.mean(coords, axis=0)
    rog = np.sqrt(np.mean(np.sum((coords - center)**2, axis=1)))
    
    # Mean step length
    mean_step = np.mean(step_lengths) if len(step_lengths) > 0 else 0
    
    # Directionality (how straight the track moves)
    # 1.0 = perfectly straight, 0.0 = highly confined
    directionality = confinement_ratio
    
    return {
        'track_length': track_length,
        'path_length': path_length,
        'net_displacement': net_displacement,
        'confinement_ratio': confinement_ratio,
        'radius_of_gyration': rog,
        'mean_step_length': mean_step,
        'directionality': directionality
    }


def predict_track_states(coords, model):
    """Predict HMM states for a single track."""
    if len(coords) < 2:
        return None
    
    # Calculate step lengths
    dx = np.diff(coords[:, 0])
    dy = np.diff(coords[:, 1])
    step_lengths = np.sqrt(dx**2 + dy**2)
    
    # Predict states
    try:
        states, _ = GetStates(step_lengths, model)
        return states
    except:
        return None


def count_state_transitions(states):
    """Count number of state transitions in a sequence."""
    if states is None or len(states) < 2:
        return 0
    
    transitions = 0
    for i in range(1, len(states)):
        if states[i] != states[i-1]:
            transitions += 1
    
    return transitions


def find_interesting_area(tracks, model, grid_size=5.0):
    """
    Find the most interesting area in the tracks by dividing space into grid cells
    and ranking them by track density and diversity.
    
    Returns dict with 'tracks', 'area_bounds', 'score', 'n_tracks'
    """
    print(f"  Finding most interesting area (grid size: {grid_size} μm)...")
    
    # First, predict states for all tracks
    all_track_info = []
    for idx, track_dict in enumerate(tracks):
        coords = track_dict['coords']
        
        if len(coords) < 10:
            continue
        
        metrics = calculate_track_metrics(coords)
        if metrics is None:
            continue
        
        states = predict_track_states(coords, model)
        if states is None or len(states) == 0:
            continue
        
        n_transitions = count_state_transitions(states)
        n_unique_states = len(set(states))
        
        all_track_info.append({
            'index': idx,
            'track_id': track_dict['track_id'],
            'coords': coords,
            'source_file': track_dict['source_file'],
            'states': states,
            'metrics': metrics,
            'n_transitions': n_transitions,
            'n_unique_states': n_unique_states
        })
    
    if len(all_track_info) == 0:
        print("  No valid tracks found!")
        return None
    
    print(f"  Processed {len(all_track_info)} valid tracks")
    
    # Get overall bounds
    all_coords = np.vstack([info['coords'] for info in all_track_info])
    x_min, x_max = all_coords[:, 0].min(), all_coords[:, 0].max()
    y_min, y_max = all_coords[:, 1].min(), all_coords[:, 1].max()
    
    # Create square grid cells
    x_bins = np.arange(x_min, x_max + grid_size, grid_size)
    y_bins = np.arange(y_min, y_max + grid_size, grid_size)
    
    print(f"  Grid: {len(x_bins)-1} x {len(y_bins)-1} cells (each {grid_size} x {grid_size} μm)")
    
    # Score each grid cell
    best_score = -1
    best_cell = None
    best_tracks = None
    
    for i in range(len(x_bins) - 1):
        for j in range(len(y_bins) - 1):
            cell_x_min, cell_x_max = x_bins[i], x_bins[i+1]
            cell_y_min, cell_y_max = y_bins[j], y_bins[j+1]
            
            # Find tracks that pass through this cell
            tracks_in_cell = []
            for info in all_track_info:
                coords = info['coords']
                # Check if any point is in this cell
                in_cell = ((coords[:, 0] >= cell_x_min) & (coords[:, 0] <= cell_x_max) &
                          (coords[:, 1] >= cell_y_min) & (coords[:, 1] <= cell_y_max))
                if np.any(in_cell):
                    tracks_in_cell.append(info)
            
            # Look for areas with 5-10 tracks for cleaner visualization
            if len(tracks_in_cell) < 5 or len(tracks_in_cell) > 15:
                continue
            
            # Calculate score
            n_tracks = len(tracks_in_cell)
            lengths = [info['metrics']['track_length'] for info in tracks_in_cell]
            all_states = []
            for info in tracks_in_cell:
                all_states.extend(info['states'])
            
            length_diversity = np.std(lengths) if len(lengths) > 1 else 0
            state_diversity = len(set(all_states)) if all_states else 0
            avg_transitions = np.mean([info['n_transitions'] for info in tracks_in_cell])
            
            # Score: weighted combination (prefer moderate density with high diversity)
            score = (n_tracks * 0.5 +           # Moderate track density
                    length_diversity * 0.8 +    # Length variety
                    state_diversity * 3.0 +     # State diversity (most important)
                    avg_transitions * 0.5)      # Dynamic behavior
            
            if score > best_score:
                best_score = score
                best_cell = (cell_x_min, cell_x_max, cell_y_min, cell_y_max)
                best_tracks = tracks_in_cell
    
    if best_tracks is None:
        print("  No suitable area found!")
        return None
    
    # Verify the area is square
    width = best_cell[1] - best_cell[0]
    height = best_cell[3] - best_cell[2]
    
    print(f"  Best area: {len(best_tracks)} tracks, score: {best_score:.2f}")
    print(f"  Area bounds: x=[{best_cell[0]:.2f}, {best_cell[1]:.2f}], y=[{best_cell[2]:.2f}, {best_cell[3]:.2f}]")
    print(f"  Area dimensions: {width:.2f} x {height:.2f} μm (square: {abs(width - height) < 0.01})")
    
    return {
        'tracks': best_tracks,
        'area_bounds': best_cell,
        'score': best_score,
        'n_tracks': len(best_tracks),
        'width': width,
        'height': height
    }


def plot_tracks_uniform_color(selected_tracks, output_path, uniform_color):
    """Plot all tracks in their original positions with uniform color (State 4 color)."""
    n_tracks = len(selected_tracks)
    
    # Create square plot showing all tracks in original positions
    fig, ax = plt.subplots(figsize=(12, 12))
    
    # Plot all tracks
    for info in selected_tracks:
        coords = info['coords']
        
        # Plot track
        ax.plot(coords[:, 0], coords[:, 1], '-', color=uniform_color, 
               linewidth=2.0, alpha=0.8, zorder=1)
    
    # Add legend
    from matplotlib.lines import Line2D
    legend_elements = [
        Line2D([0], [0], marker='o', color='w', markerfacecolor='green', 
               markersize=8, label='Track start'),
        Line2D([0], [0], marker='s', color='w', markerfacecolor='red', 
               markersize=8, label='Track end'),
        Line2D([0], [0], color=uniform_color, linewidth=2, label='Track path')
    ]
    # Remove legend since we removed markers
    ax.set_aspect('equal', adjustable='box')
    ax.axis('off')  # Turn off all axes, labels, ticks
    
    plt.tight_layout(pad=0)
    
    plt.savefig(output_path, dpi=300, bbox_inches='tight', pad_inches=0)
    print(f"  Saved uniform color plot: {output_path.name}")
    plt.close(fig)


def save_track_summary(selected_tracks, output_path):
    """Save a summary text file documenting which tracks were selected."""
    from pathlib import Path
    
    with open(output_path, 'w') as f:
        f.write("="*80 + "\n")
        f.write("TRACK SELECTION SUMMARY\n")
        f.write("="*80 + "\n\n")
        
        f.write(f"Total tracks selected: {len(selected_tracks)}\n")
        f.write(f"Model used: Cell Lines Split, Step Lengths, n=3\n\n")
        
        f.write("="*80 + "\n")
        f.write("TRACK DETAILS\n")
        f.write("="*80 + "\n\n")
        
        # Group by source file
        from collections import defaultdict
        tracks_by_file = defaultdict(list)
        for info in selected_tracks:
            source = Path(info['source_file']).name
            tracks_by_file[source].append(info)
        
        for source_file in sorted(tracks_by_file.keys()):
            tracks = tracks_by_file[source_file]
            f.write(f"\nSource File: {source_file}\n")
            f.write(f"Number of tracks from this file: {len(tracks)}\n")
            f.write("-"*80 + "\n")
            
            for info in tracks:
                f.write(f"\n  Track ID: {info['track_id']}\n")
                f.write(f"    Length: {info['metrics']['track_length']} points\n")
                f.write(f"    Directionality: {info['metrics']['directionality']:.4f}\n")
                f.write(f"    Path length: {info['metrics']['path_length']:.4f} μm\n")
                f.write(f"    Net displacement: {info['metrics']['net_displacement']:.4f} μm\n")
                f.write(f"    Mean step length: {info['metrics']['mean_step_length']:.4f} μm\n")
                f.write(f"    Unique HMM states: {info['n_unique_states']}\n")
                f.write(f"    State transitions: {info['n_transitions']}\n")
                f.write(f"    State sequence: {info['states'][:20]}{'...' if len(info['states']) > 20 else ''}\n")
        
        f.write("\n" + "="*80 + "\n")
        f.write("SUMMARY STATISTICS\n")
        f.write("="*80 + "\n\n")
        
        lengths = [info['metrics']['track_length'] for info in selected_tracks]
        directionalities = [info['metrics']['directionality'] for info in selected_tracks]
        unique_states = [info['n_unique_states'] for info in selected_tracks]
        transitions = [info['n_transitions'] for info in selected_tracks]
        
        f.write(f"Track length: min={min(lengths)}, max={max(lengths)}, mean={np.mean(lengths):.1f}\n")
        f.write(f"Directionality: min={min(directionalities):.4f}, max={max(directionalities):.4f}, mean={np.mean(directionalities):.4f}\n")
        f.write(f"Unique states: min={min(unique_states)}, max={max(unique_states)}, mean={np.mean(unique_states):.2f}\n")
        f.write(f"State transitions: min={min(transitions)}, max={max(transitions)}, mean={np.mean(transitions):.1f}\n")
        
        f.write("\n" + "="*80 + "\n")
    
    print(f"  Saved track summary: {output_path.name}")


def plot_tracks_state_colored(selected_tracks, output_path):
    """Plot all tracks in their original positions colored by predicted HMM states."""
    n_tracks = len(selected_tracks)
    
    # Create square plot showing all tracks in original positions
    fig, ax = plt.subplots(figsize=(12, 12))
    
    # Plot all tracks with state coloring
    for info in selected_tracks:
        coords = info['coords']
        states = info['states']
        
        # Plot track segments colored by state (offset by 1 to use State 1, 2, 3 colors)
        for i in range(len(states)):
            state = states[i]
            color = get_state_color(state + 1, one_based=True)  # Offset by 1
            
            # Plot segment
            if i < len(coords) - 1:
                ax.plot(coords[i:i+2, 0], coords[i:i+2, 1], '-', 
                       color=color, linewidth=2.0, alpha=0.9, zorder=1)
    
    # Add legend for states only (using 1-based labels and colors)
    from matplotlib.patches import Patch
    
    state_patches = [Patch(facecolor=get_state_color(i + 1, one_based=True), 
                          edgecolor='black', label=f'State {i + 1}', alpha=0.9)
                    for i in range(3)]
    
    ax.legend(handles=state_patches, fontsize=FONT_SIZES['subtitle'], loc='upper right', 
             frameon=True, shadow=True, ncol=1)
    ax.set_aspect('equal', adjustable='box')
    ax.axis('off')  # Turn off all axes, labels, ticks
    
    plt.tight_layout(pad=0)
    
    plt.savefig(output_path, dpi=300, bbox_inches='tight', pad_inches=0)
    print(f"  Saved state-colored plot: {output_path.name}")
    plt.close(fig)


def main():
    """Main function to generate track visualizations."""
    
    print("="*80)
    print("GENERATING INDIVIDUAL TRACK VISUALIZATIONS WITH HMM STATES")
    print("="*80)
    
    # Configuration
    BASE_DATA_FOLDER = Path(r"D:\000 - Data Tijmen")
    BASE_RESULTS_FOLDER = Path(r"C:\Users\20203080\OneDrive - TU Eindhoven\Documents\Uni\Thesis\Results")
    MODEL_DIR = Path(r"C:\Users\20203080\OneDrive - TU Eindhoven\Documents\Uni\Thesis\Scripts\DeepSPT\_Data\Simulated_diffusion_tracks")
    OUTPUT_DIR = BASE_RESULTS_FOLDER / "Paper_Figures" / "Individual_Track_Examples"
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    
    # Use Cell Lines Split 3-state model as general model
    model_path = MODEL_DIR / "hmm_cell_lines_split_step_lengths_n3.json"
    
    if not model_path.exists():
        print(f"ERROR: Model not found: {model_path}")
        return
    
    print(f"\nLoading model: {model_path.name}")
    model = load_hmm_model_json(model_path)
    
    # Get uniform color from State 4 (using 1-based indexing)
    uniform_color = get_state_color(4, one_based=True)  # State 4 color
    print(f"Using uniform color (State 4): {uniform_color}")
    
    # Try to load tracks from Leukemia dataset
    data_folder = BASE_DATA_FOLDER / "Leukemia"
    pattern = "**/FLT/ROIspotsred_*_split.csv"
    
    print(f"\nLoading tracks from: {data_folder}")
    print(f"Pattern: {pattern}")
    
    csv_files = list(data_folder.glob(pattern))
    csv_files = [f for f in csv_files if 'features' not in f.name.lower()]
    
    if not csv_files:
        print("ERROR: No CSV files found!")
        return
    
    print(f"Found {len(csv_files)} CSV files")
    
    # STEP 1: Rank all files by their most interesting area
    print(f"\n{'='*80}")
    print("STEP 1: RANKING FILES BY MOST INTERESTING AREA")
    print(f"{'='*80}")
    
    file_rankings = []
    files_to_rank = csv_files[0:750]  # Rank first 100 files
    
    for rank_idx, csv_file in enumerate(files_to_rank, 1):
        print(f"\nRanking file {rank_idx}/{len(files_to_rank)}: {csv_file.name}")
        
        try:
            tracks = process_csv_file_for_tracks_with_metadata(str(csv_file))
        except Exception as e:
            print(f"  ERROR loading file: {e}")
            continue
        
        if len(tracks) == 0:
            print("  No tracks loaded, skipping...")
            continue
        
        print(f"  Loaded {len(tracks)} tracks")
        
        # Find most interesting area (smaller grid for more focused regions)
        result = find_interesting_area(tracks, model, grid_size=3.0)
        
        if result is None:
            print("  No interesting area found, skipping...")
            continue
        
        file_rankings.append({
            'file': csv_file,
            'score': result['score'],
            'n_tracks': result['n_tracks'],
            'area_bounds': result['area_bounds'],
            'result': result
        })
        
        print(f"  File score: {result['score']:.2f} ({result['n_tracks']} tracks in best area)")
    
    if len(file_rankings) == 0:
        print("\nERROR: No files could be ranked!")
        return
    
    # Sort files by score (descending)
    file_rankings.sort(key=lambda x: x['score'], reverse=True)
    
    print(f"\n{'='*80}")
    print("TOP 10 FILES BY INTERESTING AREA SCORE:")
    print(f"{'='*80}")
    for i, ranking in enumerate(file_rankings[:10], 1):
        print(f"{i}. {ranking['file'].name}")
        print(f"   Score: {ranking['score']:.2f}, Tracks in area: {ranking['n_tracks']}")
    
    # STEP 2: Process top files
    print(f"\n{'='*80}")
    print("STEP 2: GENERATING VISUALIZATIONS FOR TOP FILES")
    print(f"{'='*80}")
    
    files_to_visualize = file_rankings[:150]  # Visualize top 5 files
    
    for file_idx, ranking in enumerate(files_to_visualize, 1):
        csv_file = ranking['file']
        result = ranking['result']
        
        print(f"\n{'='*80}")
        print(f"Processing File {file_idx}/{len(files_to_visualize)}: {csv_file.name}")
        print(f"Score: {ranking['score']:.2f}, Tracks: {ranking['n_tracks']}")
        print(f"{'='*80}")
        
        # Use the already-found interesting area
        selected_tracks = result['tracks']
        area_bounds = result['area_bounds']
        
        print(f"  Using pre-computed interesting area with {len(selected_tracks)} tracks")
        print(f"  Area: x=[{area_bounds[0]:.2f}, {area_bounds[1]:.2f}], y=[{area_bounds[2]:.2f}, {area_bounds[3]:.2f}]")
        
        # Print summary statistics
        print(f"\n  Tracks in interesting area:")
        print(f"    Total tracks: {len(selected_tracks)}")
        
        lengths = [info['metrics']['track_length'] for info in selected_tracks]
        directionalities = [info['metrics']['directionality'] for info in selected_tracks]
        unique_states = [info['n_unique_states'] for info in selected_tracks]
        transitions = [info['n_transitions'] for info in selected_tracks]
        
        print(f"    Track length range: {min(lengths)} - {max(lengths)} points")
        print(f"    Directionality range: {min(directionalities):.3f} - {max(directionalities):.3f}")
        print(f"    Unique states: {min(unique_states)} - {max(unique_states)}")
        print(f"    State transitions: {min(transitions)} - {max(transitions)}")
        
        # Generate figures for this file
        print(f"\n  Generating figures...")
        
        # Create safe filename from CSV name
        safe_name = csv_file.stem.replace(' ', '_').replace('(', '').replace(')', '')
        file_output_dir = OUTPUT_DIR / f"file_{file_idx}_{safe_name}"
        file_output_dir.mkdir(parents=True, exist_ok=True)
        
        # Save track summary
        summary_path = file_output_dir / "track_selection_summary.txt"
        save_track_summary(selected_tracks, summary_path)
        
        # Figure 1: Uniform color (State 4 color)
        uniform_path = file_output_dir / "individual_tracks_uniform_color.png"
        plot_tracks_uniform_color(selected_tracks, uniform_path, uniform_color)
        
        # Figure 2: State-colored
        state_colored_path = file_output_dir / "individual_tracks_state_colored.png"
        plot_tracks_state_colored(selected_tracks, state_colored_path)
        
        print(f"    Figures saved to: {file_output_dir}")
    
    print(f"\n{'='*80}")
    print("TRACK VISUALIZATION COMPLETE")
    print(f"All results saved to: {OUTPUT_DIR}")
    print(f"{'='*80}")


if __name__ == "__main__":
    main()
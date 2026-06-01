"""
Generate 3-plot visualizations for ROIspotsred_62_split.csv from each patient.
"""

import sys
from utils.config import data_root
BASE_DATA_PATH = str(data_root())
from pathlib import Path

# CRITICAL: Import these BEFORE anything else to avoid shadowing built-in modules
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from utils import setup_plot_style
setup_plot_style('paper')

# Add hmm folder to path to import HMM functions
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

# Do NOT add utils to path here - let track_level_diffusion_analysis handle it
# Import visualization functions
from track_level_diffusion_analysis import (
    find_interesting_spatial_areas,
    get_state_color,
    DIFFUSION_TYPE_COLORS,
    DIFFUSION_TYPE_NAMES,
    classify_track_diffusion_type
)

# Import HMM functions
from hmm_paper_figures_standalone import GetStates, load_hmm_model_json
from thesis.utils.visualization import setup_plot_style, FONT_SIZES

# Data folders
data_folder = Path(r"BASE_DATA_PATH")
output_base_dir = Path(r"C:\Users\20203080\OneDrive - TU Eindhoven\Documents\Uni\Thesis\Results\Leukemia_split\leukemia_analysis\individual_tracks_diff")

# Find all patients
print("\n" + "="*80)
print("GENERATING 3-PLOT VISUALIZATIONS FOR ROIspotsred_62_split.csv")
print("="*80)

patient_dirs = sorted([d for d in data_folder.glob("Patient*") if d.is_dir()])
print(f"Found {len(patient_dirs)} patients\n")
print(patient_dirs)
patient_dirs = [i for i in patient_dirs if 'Patient 3B' in i.name]
print(patient_dirs)
for patient_dir in patient_dirs:
    patient_name = patient_dir.name
    
    # Find ROIspotsred_62_split.csv in this patient's folder
    roi62_files = list(patient_dir.glob("**/ROIspotsred_62_split.csv"))
    
    if not roi62_files:
        print(f"⊘ {patient_name}: ROIspotsred_62_split.csv not found")
        continue
    
    roi62_file = roi62_files[0]
    print(f"✓ {patient_name}: {roi62_file.relative_to(data_folder)}")
    
    # Create output directory
    file_output_dir = output_base_dir / f"{patient_name}_ROIspotsred_62"
    file_output_dir.mkdir(parents=True, exist_ok=True)
    
    try:
        # Map raw data path to prediction folder path
        # Raw path: BASE_DATA_PATH\Patient 3B\FLT\ROIspotsred_62_split.csv
        # Pred path: C:\...\Leukemia_split\FLT\Patient 3B\ROIspotsred_62_split\ensemble_pred.pkl
        
        raw_path_str = str(roi62_file).replace("\\", "/")  # Normalize path separators
        
        # Extract parts: Patient name and channel/modality
        # Pattern: ...Leukemia/Patient X.*/CHANNEL/ROIspotsred_*_split.csv
        parts = raw_path_str.split("/")
        
        # Find indices
        leukemia_idx = next((i for i, p in enumerate(parts) if "Leukemia" in p), -1)
        if leukemia_idx < 0 or leukemia_idx + 2 >= len(parts):
            print(f"    ✗ SKIP - Could not parse path: {raw_path_str}")
            continue
        
        patient_name = parts[leukemia_idx + 1]  # e.g., "Patient 3B"
        channel = parts[leukemia_idx + 2]        # e.g., "FLT"
        roi_file_name = parts[-1]                # e.g., "ROIspotsred_62_split.csv"
        roi_folder_name = roi_file_name.replace(".csv", "")  # e.g., "ROIspotsred_62_split"
        
        # Build the predictions folder path: Leukemia_split/CHANNEL/Patient X/ROIspotsred_*_split
        pred_base = r"C:\Users\20203080\OneDrive - TU Eindhoven\Documents\Uni\Thesis\Results\Leukemia_split"
        ensemble_pred_folder = Path(pred_base) / channel / patient_name / roi_folder_name
        
        if not ensemble_pred_folder.exists():
            print(f"    ✗ SKIP - Predictions folder not found at: {ensemble_pred_folder}")
            continue
        
        print(f"    ✓ Found predictions: {ensemble_pred_folder}")
        
        # Find interesting areas in this file
        areas = find_interesting_spatial_areas(
            [roi62_file], 
            str(ensemble_pred_folder),
            nm_to_um_conversion=1000,
            grid_size=1.5,
            max_files_to_scan=1
        )
        
        if not areas:
            print(f"    ⚠ No interesting areas found")
            continue
        
        # Get the top area
        best_area = areas[0]
        print(f"    Score: {best_area['score']:.2f} | Tracks: {best_area['n_tracks']} | States: {best_area['state_distribution']}")
        
        # Get tracks from this area
        tracks_to_plot = best_area['tracks']
        
        # Debug: Show each track's details and validate track/step counts
        print(f"    Analyzing {len(tracks_to_plot)} tracks:")
        total_steps = 0
        validation_errors = []
        for idx, track_info in enumerate(tracks_to_plot[:3]):  # Show details for first 3 tracks
            n_points = len(track_info['coords'])
            total_steps += n_points
            print(f"      Track {idx + 1}:")
            print(f"        - n_points: {n_points}")
            
            # Validate HMM states: should have n_points - 1 values (one per step)
            states = track_info.get('states', [])
            if len(states) != n_points - 1:
                validation_errors.append(f"Track {idx+1}: HMM states length {len(states)} != n_points-1 ({n_points-1})")
            print(f"        - HMM states: {track_info.get('states', [])[:10]}")  # First 10 states
            print(f"        - HMM states length: {len(states)} (expected {n_points - 1})")
            
            diffusion_type = track_info.get('diffusion_type', 0)
            type_names = {0: 'ND (Normal Diffusion)', 1: 'DM (Directed Motion)', 
                         2: 'CD (Confined Diffusion)', 3: 'SD (Subdiffusive)'}
            print(f"        - Diffusion type: {diffusion_type} ({type_names.get(diffusion_type, 'Unknown')})")
            
            # Check if diffusion_type_array exists and validate it
            if 'diffusion_type_array' in track_info:
                diff_array = track_info['diffusion_type_array']
                print(f"        - Diffusion type array shape: {np.array(diff_array).shape if hasattr(diff_array, 'shape') else len(diff_array)}")
                print(f"        - Diffusion type array (first 10): {np.array(diff_array)[:10] if len(diff_array) > 0 else 'empty'}")
                if len(diff_array) != n_points - 1 and len(diff_array) != n_points:
                    validation_errors.append(f"Track {idx+1}: Diffusion array length {len(diff_array)} != n_points-1 ({n_points-1}) or n_points ({n_points})")
            else:
                print(f"        - Diffusion type array: NOT FOUND in track_info")
        
        if len(tracks_to_plot) > 3:
            print(f"      ... and {len(tracks_to_plot) - 3} more tracks")
        
        # Validate track filtering: all tracks should have >= 3 points (from process_csv_files filtering)
        all_track_lengths = [len(track_info['coords']) for track_info in tracks_to_plot]
        min_length = min(all_track_lengths) if all_track_lengths else 0
        max_length = max(all_track_lengths) if all_track_lengths else 0
        total_points = sum(all_track_lengths)
        
        print(f"    ✓ Track validation:")
        print(f"      - All tracks have >= 3 points: {all(l >= 3 for l in all_track_lengths)}")
        print(f"      - Min track length: {min_length}, Max track length: {max_length}")
        print(f"      - Total points across all tracks: {total_points}")
        
        # Validate HMM and ensemble predictions across all tracks
        print(f"    ✓ Prediction validation:")
        hmm_valid = True
        ensemble_valid = True
        
        for idx, track_info in enumerate(tracks_to_plot):
            n_points = len(track_info['coords'])
            states = track_info.get('states', [])
            
            # HMM states should have n_points - 1 values (one per step between points)
            if len(states) != n_points - 1:
                hmm_valid = False
                validation_errors.append(f"Track {idx}: HMM states {len(states)} != n_points-1 ({n_points-1})")
        
        print(f"      - HMM states valid (length = n_points - 1): {hmm_valid}")
        print(f"      - Ensemble diffusion types present: {all('diffusion_type' in t for t in tracks_to_plot)}")
        
        if validation_errors:
            print(f"    ✗ Validation errors found:")
            for error in validation_errors:
                print(f"      - {error}")
            continue
        
        if not all(l >= 3 for l in all_track_lengths):
            print(f"    ✗ ERROR: Found tracks with < 3 points! This means filtering mismatch with process_csv_files")
            continue
        
        # Calculate square figure extent
        all_x_vals = []
        all_y_vals = []
        
        for track_info in tracks_to_plot:
            coords = track_info['coords']
            all_x_vals.extend(coords[:, 0])
            all_y_vals.extend(coords[:, 1])
        
        # Calculate bounds
        x_min, x_max = min(all_x_vals), max(all_x_vals)
        y_min, y_max = min(all_y_vals), max(all_y_vals)
        
        x_range = x_max - x_min if x_max > x_min else 1
        y_range = y_max - y_min if y_max > y_min else 1
        
        # Make square
        max_range = max(x_range, y_range)
        x_center = (x_min + x_max) / 2
        y_center = (y_min + y_max) / 2
        half_width = max_range / 2.0 * 1.1
        
        # ========================================================================
        # PLOT 1: UNIFORM COLOR
        # ========================================================================
        fig, ax = plt.subplots(figsize=(12, 12))
        uniform_color = get_state_color(4, one_based=True)  # Mint green
        
        for track_info in tracks_to_plot:
            coords = track_info['coords']
            ax.plot(coords[:, 0], coords[:, 1], color=uniform_color, alpha=0.85, linewidth=2.5, solid_capstyle='round')
        
        ax.set_xlim(x_center - half_width, x_center + half_width)
        ax.set_ylim(y_center - half_width, y_center + half_width)
        ax.set_aspect('equal', adjustable='box')
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_visible(False)
        ax.set_facecolor('white')
        fig.patch.set_facecolor('white')
        
        plt.tight_layout(pad=0)
        output_file_1 = file_output_dir / 'plot1_uniform_color.svg'
        plt.savefig(output_file_1, format='svg', dpi=300, bbox_inches='tight', pad_inches=0)
        plt.close()
        
        # ========================================================================
        # PLOT 2: HMM STATE COLORED (using proper HMM model predictions)
        # ========================================================================
        fig, ax = plt.subplots(figsize=(12, 12))
        
        # Try to load HMM model for proper state predictions
        hmm_model = None
        # Try multiple possible paths
        hmm_paths = [
            Path(__file__).parent.parent / "DeepSPT" / "_Data" / "Simulated_diffusion_tracks" / "hmm_cell_lines_split_step_lengths_n3.json",
            Path(__file__).parent.parent / "DeepSPT" / "_Data" / "hmm_cell_lines_split_step_lengths_n3.json",
        ]
        
        for hmm_model_path in hmm_paths:
            print(f"    Checking HMM path: {hmm_model_path}")
            if hmm_model_path.exists():
                try:
                    hmm_model = load_hmm_model_json(str(hmm_model_path))
                    print(f"    ✓ Loaded HMM model from {hmm_model_path}")
                    print(f"    HMM model has {len(hmm_model.states)} states")
                    break
                except Exception as e:
                    print(f"    ⚠ Could not load HMM model from {hmm_model_path}: {e}")
                    hmm_model = None
        
        if hmm_model is None:
            print(f"    ⚠ HMM model not found at any checked path, using fallback state thresholding")
        
        hmm_colors = {
            0: get_state_color(1, one_based=True),
            1: get_state_color(2, one_based=True),
            2: get_state_color(3, one_based=True),
        }
        
        hmm_state_counts = {0: 0, 1: 0, 2: 0}
        for track_idx, track_info in enumerate(tracks_to_plot):
            coords = track_info['coords']
            
            # Predict HMM states using the proper model
            if hmm_model is not None:
                # Calculate step lengths in micrometers
                dx = np.diff(coords[:, 0])
                dy = np.diff(coords[:, 1])
                step_lengths = np.sqrt(dx**2 + dy**2)
                
                # Debug first track
                if track_idx == 0:
                    print(f"    DEBUG - First track step lengths (micrometers): min={step_lengths.min():.6f}, max={step_lengths.max():.6f}, mean={step_lengths.mean():.6f}")
                    print(f"    DEBUG - First track step lengths (first 10): {step_lengths[:10]}")
                
                try:
                    # GetStates expects a numpy array of step lengths directly
                    # It will convert zeros to 1e-15 internally
                    states, _ = GetStates(step_lengths, hmm_model)
                    states = np.array(states, dtype=int)
                    
                    # Debug first track
                    if track_idx == 0:
                        print(f"    DEBUG - HMM predictions for first track: {states[:10] if len(states) >= 10 else states}")
                        print(f"    DEBUG - Predictions length: {len(states)}, expected: {len(coords) - 1}")
                except Exception as e:
                    print(f"    ⚠ HMM prediction failed for track {track_idx}: {e}")
                    import traceback
                    traceback.print_exc()
                    # Fallback to simple thresholding
                    states = track_info.get('states', np.zeros(len(coords) - 1, dtype=int))
            else:
                # Use states from track_info (simple thresholding fallback)
                states = track_info.get('states', np.zeros(len(coords) - 1, dtype=int))
                if track_idx == 0:
                    print(f"    DEBUG - Using fallback states (simple thresholding)")
            
            # Ensure we have the right number of states
            if len(states) != len(coords) - 1:
                if len(states) < len(coords) - 1:
                    states = np.pad(states, (0, len(coords) - 1 - len(states)), constant_values=0)
                else:
                    states = states[:len(coords) - 1]
            
            # Plot each step with its HMM state color
            for i in range(len(coords) - 1):
                state = int(states[i]) % 3  # Ensure state is 0, 1, or 2
                hmm_state_counts[state] = hmm_state_counts.get(state, 0) + 1
                color = hmm_colors.get(state, '#808080')
                ax.plot(coords[i:i+2, 0], coords[i:i+2, 1], 
                       color=color, alpha=0.85, linewidth=2.5, solid_capstyle='round')
        
        print(f"    DEBUG - HMM state distribution: {hmm_state_counts}")
        
        ax.set_xlim(x_center - half_width, x_center + half_width)
        ax.set_ylim(y_center - half_width, y_center + half_width)
        ax.set_aspect('equal', adjustable='box')
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_visible(False)
        ax.set_facecolor('white')
        fig.patch.set_facecolor('white')
        
        legend_elements = []
        for state in sorted(hmm_colors.keys()):
            color = hmm_colors[state]
            legend_elements.append(plt.Line2D([0], [0], color=color, linewidth=4, label=f'State {state + 1}'))
        
        ax.legend(handles=legend_elements, loc='lower right', fontsize=FONT_SIZES['annotation'],
                 title='HMM State', title_fontsize=FONT_SIZES['tick'], frameon=True, framealpha=0.95)
        
        plt.tight_layout(pad=0)
        output_file_2 = file_output_dir / 'plot2_hmm_state_colored.svg'
        plt.savefig(output_file_2, format='svg', dpi=300, bbox_inches='tight', pad_inches=0)
        plt.close()
        
        # ========================================================================
        # PLOT 3: STEP-LEVEL DIFFUSION TYPE COLORED (from ensemble predictions)
        # ========================================================================
        fig, ax = plt.subplots(figsize=(12, 12))
        
        diffusion_colors = {
            0: DIFFUSION_TYPE_COLORS.get(0, '#C2B2D6'),
            1: DIFFUSION_TYPE_COLORS.get(1, '#F4A6A3'),
            2: DIFFUSION_TYPE_COLORS.get(2, '#ABD2A9'),
            3: DIFFUSION_TYPE_COLORS.get(3, '#D9E07A'),
        }
        
        # Color each step by its ensemble prediction (step-level diffusion type)
        diffusion_step_counts = {0: 0, 1: 0, 2: 0, 3: 0}
        for track_idx, track_info in enumerate(tracks_to_plot):
            coords = track_info['coords']
            # Get step-level diffusion predictions (one per step or one per point)
            step_diffusion_types = track_info.get('states', np.zeros(len(coords) - 1, dtype=int))
            
            # Check if we have the diffusion_type_array field
            if 'diffusion_type_array' in track_info and track_info['diffusion_type_array'] is not None:
                step_diffusion_types = track_info['diffusion_type_array']
                if track_idx == 0:
                    print(f"    DEBUG - Using diffusion_type_array from track_info")
                    print(f"    DEBUG - First track diffusion array shape: {np.array(step_diffusion_types).shape}")
                    print(f"    DEBUG - First track diffusion array (first 10): {np.array(step_diffusion_types)[:10]}")
            else:
                if track_idx == 0:
                    print(f"    WARNING - No diffusion_type_array in track_info, using states fallback")
            
            # Ensure we have the right number of predictions
            # Diffusion type array should have either n_points or n_points-1 values
            n_points = len(coords)
            n_expected = n_points - 1  # Steps between points
            
            if len(step_diffusion_types) == n_points:
                # If we have n_points predictions, use all but the last one (steps are between points)
                step_diffusion_types = step_diffusion_types[:-1]
                if track_idx == 0:
                    print(f"    DEBUG - Trimmed diffusion array from {n_points} to {n_expected} (removed last prediction)")
            elif len(step_diffusion_types) != n_expected:
                print(f"    ⚠ Track {track_idx}: Diffusion array length {len(step_diffusion_types)} != {n_expected}")
                # Pad or truncate if needed
                if len(step_diffusion_types) < n_expected:
                    step_diffusion_types = np.pad(step_diffusion_types, (0, n_expected - len(step_diffusion_types)), constant_values=0)
                else:
                    step_diffusion_types = step_diffusion_types[:n_expected]
            
            # Plot each step with its diffusion type color
            for i in range(len(coords) - 1):
                diff_type = int(step_diffusion_types[i])
                diffusion_step_counts[diff_type] = diffusion_step_counts.get(diff_type, 0) + 1
                color = diffusion_colors.get(diff_type, '#999999')
                ax.plot(coords[i:i+2, 0], coords[i:i+2, 1], 
                       color=color, alpha=0.85, linewidth=2.5, solid_capstyle='round')
        
        print(f"    DEBUG - Step-level diffusion type distribution: {diffusion_step_counts}")
        
        ax.set_xlim(x_center - half_width, x_center + half_width)
        ax.set_ylim(y_center - half_width, y_center + half_width)
        ax.set_aspect('equal', adjustable='box')
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_visible(False)
        ax.set_facecolor('white')
        fig.patch.set_facecolor('white')
        
        legend_elements = []
        for diff_type in sorted(diffusion_colors.keys()):
            color = diffusion_colors[diff_type]
            name = DIFFUSION_TYPE_NAMES.get(diff_type, f'Type {diff_type}')
            legend_elements.append(plt.Line2D([0], [0], color=color, linewidth=4, label=name))
        
        ax.legend(handles=legend_elements, loc='lower right', fontsize=FONT_SIZES['annotation'],
                 title='Diffusion Type (per step)', title_fontsize=FONT_SIZES['tick'], frameon=True, 
                 framealpha=0.95, shadow=False)
        
        plt.tight_layout(pad=0)
        output_file_3 = file_output_dir / 'plot3_step_diffusion_type_colored.svg'
        plt.savefig(output_file_3, format='svg', dpi=300, bbox_inches='tight', pad_inches=0)
        plt.close()
        
        print(f"    ✓ Saved 3 plots to: {file_output_dir.name}")
        print(f"      1. plot1_uniform_color.svg - All tracks in uniform color")
        print(f"      2. plot2_hmm_state_colored.svg - Colored by HMM state (step-level)")
        print(f"      3. plot3_step_diffusion_type_colored.svg - Colored by ensemble diffusion type (step-level)")
        
    except Exception as e:
        print(f"    ✗ Error: {e}")
        import traceback
        traceback.print_exc()
        continue

print(f"\n{'='*80}")
print(f"✓ COMPLETED: Generated plots for all patients")
print(f"  Output saved to: {output_base_dir}")
print(f"{'='*80}\n")
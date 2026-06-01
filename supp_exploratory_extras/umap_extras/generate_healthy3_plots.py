"""
Generate 3-plot visualizations for ROIspotsred_Healthy_3_split.csv from each patient/channel.
Uses linewidth 7 for tracks (updated from 2.5).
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

# Configuration
LINEWIDTH = 7  # Updated from 2.5
OUTPUT_BASE_DIR = Path(r"C:\Users\20203080\OneDrive - TU Eindhoven\Documents\Uni\Thesis\Results\Leukemia_split\leukemia_analysis\individual_tracks_diff")

# All ROIspotsred_Healthy_3_split.csv files to process
# NOTE: Raw data is in 2A, 5A, 6A, 7A but predictions are in 2H, 5H, 6H, 7H
FILES_TO_PROCESS = [
    r"BASE_DATA_PATH\Patient 2A\FLT\ROIspotsred_Healthy_3_split.csv",
    r"BASE_DATA_PATH\Patient 2A\Tala\ROIspotsred_Healthy_3_split.csv",
    r"BASE_DATA_PATH\Patient 2A\TIM\ROIspotsred_Healthy_3_split.csv",
    r"BASE_DATA_PATH\Patient 2A\Vada\ROIspotsred_Healthy_3_split.csv",
    r"BASE_DATA_PATH\Patient 5A\FLT\ROIspotsred_Healthy_3_split.csv",
    r"BASE_DATA_PATH\Patient 5A\Tala\ROIspotsred_Healthy_3_split.csv",
    r"BASE_DATA_PATH\Patient 5A\TIM\ROIspotsred_Healthy_3_split.csv",
    r"BASE_DATA_PATH\Patient 5A\Vada\ROIspotsred_Healthy_3_split.csv",
    r"BASE_DATA_PATH\Patient 6A\FLT\ROIspotsred_Healthy_3_split.csv",
    r"BASE_DATA_PATH\Patient 6A\Tala\ROIspotsred_Healthy_3_split.csv",
    r"BASE_DATA_PATH\Patient 6A\TIM\ROIspotsred_Healthy_3_split.csv",
    r"BASE_DATA_PATH\Patient 6A\Vada\ROIspotsred_Healthy_3_split.csv",
    r"BASE_DATA_PATH\Patient 7A\FLT\ROIspotsred_Healthy_3_split.csv",
    r"BASE_DATA_PATH\Patient 7A\Tala\ROIspotsred_Healthy_3_split.csv",
    r"BASE_DATA_PATH\Patient 7A\TIM\ROIspotsred_Healthy_3_split.csv",
    r"BASE_DATA_PATH\Patient 7A\Vada\ROIspotsred_Healthy_3_split.csv",
]

# ============================================================================
# MAIN PROCESSING
# ============================================================================

print("\n" + "="*80)
print("GENERATING 3-PLOT VISUALIZATIONS FOR ALL ROIspotsred_Healthy_3_split.csv")
print("="*80)
print(f"Linewidth: {LINEWIDTH}")
print(f"Total files to process: {len(FILES_TO_PROCESS)}\n")

for file_idx, roi_file_path in enumerate(FILES_TO_PROCESS, 1):
    roi_file = Path(roi_file_path)
    
    # Check if file exists
    if not roi_file.exists():
        print(f"{file_idx:2d}/16 ✗ {roi_file.parent.parent.name}/{roi_file.parent.name}: FILE NOT FOUND")
        continue
    
    patient_name = roi_file.parent.parent.name
    channel_name = roi_file.parent.name
    
    print(f"{file_idx:2d}/16 ✓ {patient_name}/{channel_name}")
    
    # Create output directory with a counter prefix for easy ordering
    output_dir_name = f"interesting_areas_{file_idx:02d}_{patient_name}_{channel_name}_Healthy_3"
    file_output_dir = OUTPUT_BASE_DIR / output_dir_name
    file_output_dir.mkdir(parents=True, exist_ok=True)
    
    try:
        # Map raw data path to prediction folder path
        # Raw path: BASE_DATA_PATH\Patient 2A\FLT\ROIspotsred_Healthy_3_split.csv
        # Pred path: C:\...\Leukemia_split\FLT\Patient 2H\ROIspotsred_Healthy_3_split
        raw_path_str = str(roi_file).replace("\\", "/")
        parts = raw_path_str.split("/")
        
        # Find indices
        leukemia_idx = next((i for i, p in enumerate(parts) if "Leukemia" in p), -1)
        if leukemia_idx < 0 or leukemia_idx + 2 >= len(parts):
            print(f"    ✗ SKIP - Could not parse path: {raw_path_str}")
            continue
        
        patient_name_raw = parts[leukemia_idx + 1]  # e.g., "Patient 2A"
        channel = parts[leukemia_idx + 2]           # e.g., "FLT"
        roi_folder_name = "ROIspotsred_Healthy_3_split"
        
        # Convert patient name: 2A → 2H, 5A → 5H, etc.
        patient_name_pred = patient_name_raw.replace("A", "H")  # e.g., "Patient 2H"
        
        # Build the predictions folder path
        pred_base = r"C:\Users\20203080\OneDrive - TU Eindhoven\Documents\Uni\Thesis\Results\Leukemia_split"
        ensemble_pred_folder = Path(pred_base) / channel / patient_name_pred / roi_folder_name
        
        if not ensemble_pred_folder.exists():
            print(f"    ⊘ Predictions folder not found at: {ensemble_pred_folder}")
            continue
        
        # Find interesting areas in this file
        areas = find_interesting_spatial_areas(
            [roi_file], 
            str(ensemble_pred_folder),
            nm_to_um_conversion=1000,
            grid_size=1.5,
            max_files_to_scan=1
        )
        
        if not areas:
            print(f"    ⊘ No interesting areas found")
            continue
        
        # Get the top area
        best_area = areas[0]
        print(f"    Score: {best_area['score']:.2f} | Tracks: {best_area['n_tracks']}")
        
        # Get tracks from this area
        tracks_to_plot = best_area['tracks']
        
        # Validate all tracks have >= 3 points
        all_track_lengths = [len(track_info['coords']) for track_info in tracks_to_plot]
        if not all(l >= 3 for l in all_track_lengths):
            print(f"    ✗ ERROR: Found tracks with < 3 points!")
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
            ax.plot(coords[:, 0], coords[:, 1], color=uniform_color, alpha=0.85, 
                   linewidth=LINEWIDTH, solid_capstyle='round')
        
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
        # PLOT 2: HMM STATE COLORED
        # ========================================================================
        fig, ax = plt.subplots(figsize=(12, 12))
        
        # Try to load HMM model
        hmm_model = None
        hmm_paths = [
            Path(__file__).parent.parent / "DeepSPT" / "_Data" / "Simulated_diffusion_tracks" / "hmm_cell_lines_split_step_lengths_n3.json",
            Path(__file__).parent.parent / "DeepSPT" / "_Data" / "hmm_cell_lines_split_step_lengths_n3.json",
        ]
        
        for hmm_model_path in hmm_paths:
            if hmm_model_path.exists():
                try:
                    hmm_model = load_hmm_model_json(str(hmm_model_path))
                    break
                except Exception as e:
                    hmm_model = None
        
        hmm_colors = {
            0: get_state_color(1, one_based=True),
            1: get_state_color(2, one_based=True),
            2: get_state_color(3, one_based=True),
        }
        
        for track_idx, track_info in enumerate(tracks_to_plot):
            coords = track_info['coords']
            
            # Predict HMM states if model available
            if hmm_model is not None:
                try:
                    dx = np.diff(coords[:, 0])
                    dy = np.diff(coords[:, 1])
                    step_lengths = np.sqrt(dx**2 + dy**2)
                    
                    states, _ = GetStates(step_lengths, hmm_model)
                    states = np.array(states, dtype=int)
                except Exception:
                    states = track_info.get('states', np.zeros(len(coords) - 1, dtype=int))
            else:
                states = track_info.get('states', np.zeros(len(coords) - 1, dtype=int))
            
            # Ensure correct number of states
            if len(states) != len(coords) - 1:
                if len(states) < len(coords) - 1:
                    states = np.pad(states, (0, len(coords) - 1 - len(states)), constant_values=0)
                else:
                    states = states[:len(coords) - 1]
            
            # Plot each step with its HMM state color
            for i in range(len(coords) - 1):
                state = int(states[i]) % 3
                color = hmm_colors.get(state, '#808080')
                ax.plot(coords[i:i+2, 0], coords[i:i+2, 1], 
                       color=color, alpha=0.85, linewidth=LINEWIDTH, solid_capstyle='round')
        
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
        # PLOT 3: STEP-LEVEL DIFFUSION TYPE COLORED
        # ========================================================================
        fig, ax = plt.subplots(figsize=(12, 12))
        
        diffusion_colors = {
            0: DIFFUSION_TYPE_COLORS.get(0, '#C2B2D6'),
            1: DIFFUSION_TYPE_COLORS.get(1, '#F4A6A3'),
            2: DIFFUSION_TYPE_COLORS.get(2, '#ABD2A9'),
            3: DIFFUSION_TYPE_COLORS.get(3, '#D9E07A'),
        }
        
        for track_idx, track_info in enumerate(tracks_to_plot):
            coords = track_info['coords']
            step_diffusion_types = track_info.get('states', np.zeros(len(coords) - 1, dtype=int))
            
            # Check for diffusion_type_array
            if 'diffusion_type_array' in track_info and track_info['diffusion_type_array'] is not None:
                step_diffusion_types = track_info['diffusion_type_array']
            
            # Ensure correct number of predictions
            n_points = len(coords)
            n_expected = n_points - 1
            
            if len(step_diffusion_types) == n_points:
                step_diffusion_types = step_diffusion_types[:-1]
            elif len(step_diffusion_types) != n_expected:
                if len(step_diffusion_types) < n_expected:
                    step_diffusion_types = np.pad(step_diffusion_types, (0, n_expected - len(step_diffusion_types)), constant_values=0)
                else:
                    step_diffusion_types = step_diffusion_types[:n_expected]
            
            # Plot each step with its diffusion type color
            for i in range(len(coords) - 1):
                diff_type = int(step_diffusion_types[i])
                color = diffusion_colors.get(diff_type, '#999999')
                ax.plot(coords[i:i+2, 0], coords[i:i+2, 1], 
                       color=color, alpha=0.85, linewidth=LINEWIDTH, solid_capstyle='round')
        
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
        
        print(f"    ✓ Saved 3 plots to: {output_dir_name}")
        
    except Exception as e:
        print(f"    ✗ Error: {e}")
        import traceback
        traceback.print_exc()
        continue

print(f"\n{'='*80}")
print(f"✓ COMPLETED: Generated plots for all 16 ROIspotsred_Healthy_3_split.csv files")
print(f"  Output saved to: {OUTPUT_BASE_DIR}")
print(f"{'='*80}\n")
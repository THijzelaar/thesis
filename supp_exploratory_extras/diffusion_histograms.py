"""
Instantaneous Diffusion Speed Histograms by Patient
====================================================

Creates professional histograms showing the distribution of instantaneous diffusion speeds
for each patient separately.

Calculates instantaneous diffusion from step displacements:
  D_inst = r²/(4*τ)
  where:
    - r² = squared displacement between consecutive frames
    - τ = time between frames = 1/frame_rate
    - frame_rate = 33.3 Hz (τ = 0.03003 seconds)

Output: One subplot per patient showing D_inst distribution with clean, minimal design.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from utils import setup_plot_style, FONT_SIZES
setup_plot_style('paper')
import seaborn as sns
from pathlib import Path
import sys
from utils.config import data_root
BASE_DATA_PATH = str(data_root())

for stream in (sys.stdout, sys.stderr):
    try:
        if hasattr(stream, 'reconfigure'):
            stream.reconfigure(encoding='utf-8', errors='replace')
    except Exception:
        pass

# Add utils to path
current_dir = Path(__file__).parent
thesis_root = current_dir.parent
if str(thesis_root) not in sys.path:
    sys.path.insert(0, str(thesis_root))

try:
    from utils.color_config import get_patient_colormap
    from utils.constants import TREATED_PATIENTS, UNTREATED_PATIENTS, ALL_PATIENTS
    from utils.config import output_diffusion_hist
except ImportError:
    # Fallback values
    TREATED_PATIENTS = []
    UNTREATED_PATIENTS = []
    ALL_PATIENTS = []
    output_diffusion_hist = None
    def get_patient_colormap(patients):
        return {p: f'C{i}' for i, p in enumerate(patients)}

try:
    from utils.data_loader import load_fingerprints_from_folder
except ImportError:
    def load_fingerprints_from_folder(*args, **kwargs):
        raise ImportError("data_loader module not available")


# Constants for diffusion calculation
FRAME_RATE = 33.3  # Hz
TAU = 1.0 / FRAME_RATE  # Time between frames in seconds (≈ 0.03003 s)
NM_TO_UM = 1000.0  # Conversion factor


def calculate_instantaneous_diffusion(track_data, nm_to_um=1000.0, frame_rate=33.3):
    """
    Calculate instantaneous diffusion speed from a track.
    
    D_inst = r²/(4*τ) where:
    - r² = squared displacement between consecutive points
    - τ = time between frames = 1/frame_rate
    
    Parameters:
    -----------
    track_data : pd.DataFrame or np.ndarray
        Track coordinates. If DataFrame, expects 'X (nm)' and 'Y (nm)' columns.
        If ndarray, expects shape (n_points, 2).
    nm_to_um : float
        Conversion factor from nanometers to micrometers (default: 1000)
    frame_rate : float
        Frame rate in Hz (default: 33.3)
        
    Returns:
    --------
    np.ndarray : Array of instantaneous diffusion values (µm²/s) for each step
    """
    # Extract coordinates
    if isinstance(track_data, pd.DataFrame):
        if 'X (nm)' in track_data.columns and 'Y (nm)' in track_data.columns:
            x = track_data['X (nm)'].values / nm_to_um
            y = track_data['Y (nm)'].values / nm_to_um
        elif 'x' in track_data.columns and 'y' in track_data.columns:
            x = track_data['x'].values
            y = track_data['y'].values
            if x.max() > 100:  # Likely in nanometers
                x = x / nm_to_um
                y = y / nm_to_um
        else:
            return np.array([])
    else:
        # Assume it's already in µm
        x = track_data[:, 0]
        y = track_data[:, 1]
    
    if len(x) < 2:
        return np.array([])
    
    # Calculate squared displacements
    dx = np.diff(x)
    dy = np.diff(y)
    r_squared = dx**2 + dy**2
    
    # Calculate time between frames (τ)
    tau = 1.0 / frame_rate
    
    # Calculate instantaneous diffusion: D = r²/(4τ)
    D_instantaneous = r_squared / (4.0 * tau)
    
    # Filter out invalid values
    D_instantaneous = D_instantaneous[np.isfinite(D_instantaneous)]
    D_instantaneous = D_instantaneous[D_instantaneous > 0]
    
    return D_instantaneous


def create_patient_histogram(patient_id, patient_data, output_dir, log_scale=False):
    """
    Create a histogram of instantaneous diffusion speeds for a single patient.
    
    Parameters:
    -----------
    patient_id : str
        Patient identifier
    patient_data : np.ndarray
        Array of instantaneous diffusion values
    output_dir : Path
        Directory to save the histogram
    log_scale : bool
        If True, use logarithmic scale for D_inst values
    """
    n_steps = len(patient_data)
    if n_steps == 0:
        return False
    
    try:
        # Calculate statistics
        mean_d = np.mean(patient_data)
        median_d = np.median(patient_data)
        
        # Create figure
        fig, ax = plt.subplots(figsize=(10, 6))
        
        # Get patient color
        color_map = get_patient_colormap([patient_id])
        patient_color = color_map.get(patient_id, 'C0')
        
        # Prepare data and plot
        if log_scale:
            plot_data = np.log10(patient_data)
            xlabel = r'log$_{10}$(D$_{inst}$) [log µm²/s]'
            mean_pos = np.log10(mean_d)
            median_pos = np.log10(median_d)
            scale_label = " (Log Scale)"
        else:
            plot_data = patient_data
            xlabel = r'D$_{inst}$ [µm²/s]'
            mean_pos = mean_d
            median_pos = median_d
            scale_label = ""
        
        # Create histogram
        ax.hist(plot_data, bins=30, color=patient_color, alpha=0.7, edgecolor='black', linewidth=0.8)
        
        # Add vertical lines for mean and median
        ax.axvline(mean_pos, color='red', linestyle='--', linewidth=2.5, alpha=0.8, 
                   label=f'Mean: {mean_d:.2e} µm²/s')
        ax.axvline(median_pos, color='darkblue', linestyle='--', linewidth=2.5, alpha=0.8, 
                   label=f'Median: {median_d:.2e} µm²/s')
        
        # Format
        ax.set_title(f"{patient_id}{scale_label}\nn = {n_steps} displacement steps", 
                    fontsize=FONT_SIZES['tick'], fontweight='bold')
        ax.set_xlabel(xlabel, fontsize=FONT_SIZES['label'], fontweight='bold')
        ax.set_ylabel('Number of Steps', fontsize=FONT_SIZES['label'], fontweight='bold')
        ax.legend(fontsize=FONT_SIZES['label'], loc='upper right', framealpha=0.95)
        ax.grid(True, alpha=0.2, linestyle='--', axis='y')
        ax.set_axisbelow(True)
        
        plt.tight_layout()
        
        # Save
        if log_scale:
            output_file = output_dir / f'diffusion_histogram_{patient_id}_log.svg'
        else:
            output_file = output_dir / f'diffusion_histogram_{patient_id}.svg'
        
        plt.savefig(output_file, format='svg', dpi=300, bbox_inches='tight')
        plt.close()
        
        return True
    
    except Exception as e:
        print(f"    ⚠ Error creating histogram: {e}")
        plt.close()
        return False


def create_boxplot_comparison(all_patient_data, output_dir):
    """
    Create a boxplot comparing D_inst distributions across all patients.
    
    Parameters:
    -----------
    all_patient_data : dict
        Dictionary with patient_id -> patient_stats
    output_dir : Path
        Output directory for plot
    """
    try:
        output_dir.mkdir(parents=True, exist_ok=True)
        
        # Prepare data for boxplot
        unique_patients = sorted(all_patient_data.keys())
        data_for_plot = [all_patient_data[pid]['data'] for pid in unique_patients]
        
        # Create figure
        fig, ax = plt.subplots(figsize=(12, 6))
        
        # Get color map
        color_map = get_patient_colormap(unique_patients)
        colors = [color_map[pid] for pid in unique_patients]
        
        # Create boxplot
        bp = ax.boxplot(data_for_plot, labels=unique_patients, patch_artist=True,
                       showmeans=True, meanline=False,
                       meanprops=dict(marker='D', markerfacecolor='red', markeredgecolor='red', markersize=6))
        
        # Color the boxes
        for patch, color in zip(bp['boxes'], colors):
            patch.set_facecolor(color)
            patch.set_alpha(0.7)
        
        # Format
        ax.set_ylabel(r'D$_{inst}$ [µm²/s]', fontsize=FONT_SIZES['label'], fontweight='bold')
        ax.set_xlabel('Patient', fontsize=FONT_SIZES['label'], fontweight='bold')
        ax.set_title('Instantaneous Diffusion Speed Distribution by Patient', fontsize=FONT_SIZES['tick'], fontweight='bold')
        ax.grid(True, alpha=0.2, linestyle='--', axis='y')
        ax.set_axisbelow(True)
        
        # Add legend
        from matplotlib.patches import Patch
        legend_elements = [Patch(facecolor='red', alpha=0.5, label='Mean'),
                          plt.Line2D([0], [0], color='orange', linewidth=2, label='Median')]
        ax.legend(handles=legend_elements, fontsize=FONT_SIZES['tick'], loc='upper right')
        
        plt.tight_layout()
        
        # Save
        output_file = output_dir / 'diffusion_boxplot_instantaneous.svg'
        plt.savefig(output_file, format='svg', dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"✓ Boxplot saved: {output_file.name}")
        return True
    
    except Exception as e:
        print(f"✗ Error creating boxplot: {e}")
        plt.close()
        return False


def save_patient_diffusion_data(patient_id, patient_d_inst, output_dir):
    """
    Save instantaneous diffusion speed data for a single patient.
    
    Creates a CSV file with columns: D_inst_value (µm²/s), Step_index
    
    Parameters:
    -----------
    patient_id : str
        Patient identifier
    patient_d_inst : np.ndarray
        Array of instantaneous diffusion values
    output_dir : Path
        Output directory for output
        
    Returns:
    --------
    bool : True if successful, False otherwise
    """
    try:
        output_dir.mkdir(parents=True, exist_ok=True)
        
        # Create rows for each diffusion value
        rows = []
        for step_idx, d_inst_val in enumerate(patient_d_inst):
            rows.append({
                'D_inst_value': d_inst_val,
                'Step_index': step_idx
            })
        
        # Create DataFrame
        df_patient = pd.DataFrame(rows)
        
        # Save as CSV
        output_file = output_dir / f'diffusion_data_{patient_id}.csv'
        df_patient.to_csv(output_file, index=False)
        
        return True, output_file
    
    except Exception as e:
        print(f"    ✗ Error saving data: {e}")
        return False, None


def save_raw_diffusion_data(all_patient_data, output_dir):
    """
    Save raw instantaneous diffusion speed data per patient.
    
    Creates individual CSV files for each patient with columns: D_inst_value (µm²/s), Step_index
    Each row represents one displacement step with its calculated D_inst value.
    
    Parameters:
    -----------
    all_patient_data : dict
        Dictionary with patient_id -> patient_stats
    output_dir : Path
        Output directory for output
    """
    try:
        output_dir.mkdir(parents=True, exist_ok=True)
        
        patient_files = []
        total_rows = 0
        
        for patient_id in sorted(all_patient_data.keys()):
            patient_vals = all_patient_data[patient_id]['data']
            
            # Create row for each diffusion value
            rows = []
            for step_idx, d_inst_val in enumerate(patient_vals):
                rows.append({
                    'D_inst_value': d_inst_val,
                    'Step_index': step_idx
                })
            
            # Create DataFrame
            df_patient = pd.DataFrame(rows)
            
            # Save as CSV
            output_file = output_dir / f'diffusion_data_{patient_id}.csv'
            df_patient.to_csv(output_file, index=False)
            
            patient_files.append(output_file.name)
            total_rows += len(df_patient)
            
            print(f"✓ {output_file.name}: {len(df_patient)} steps")
        
        print(f"\n✓ Raw data saved: {len(patient_files)} patient files, {total_rows} total steps")
        print(f"  Location: {output_dir}")
        print(f"  Format: D_inst_value (µm²/s), Step_index")
        
        return True
    
    except Exception as e:
        print(f"✗ Error saving raw data: {e}")
        return False


def create_summary_statistics_table(all_patient_data, output_dir):
    """
    Create a table with summary statistics for D_inst values per patient.
    
    Parameters:
    -----------
    all_patient_data : dict
        Dictionary with patient_id -> patient_stats
    output_dir : Path
        Output directory for output
    """
    try:
        output_dir.mkdir(parents=True, exist_ok=True)
        
        # Calculate statistics for each patient
        stats = []
        
        for patient_id in sorted(all_patient_data.keys()):
            patient_vals = all_patient_data[patient_id]['data']
            
            stats.append({
                'Patient': patient_id,
                'N_steps': len(patient_vals),
                'Mean': f"{np.mean(patient_vals):.2e}",
                'Median': f"{np.median(patient_vals):.2e}",
                'Std Dev': f"{np.std(patient_vals):.2e}",
                'Min': f"{np.min(patient_vals):.2e}",
                'Max': f"{np.max(patient_vals):.2e}",
                'Q1': f"{np.percentile(patient_vals, 25):.2e}",
                'Q3': f"{np.percentile(patient_vals, 75):.2e}"
            })
        
        df_stats = pd.DataFrame(stats)
        
        # Save as CSV
        output_file = output_dir / 'diffusion_statistics_instantaneous.csv'
        df_stats.to_csv(output_file, index=False)
        
        print(f"✓ Statistics table saved: {output_file.name}")
        print("\nSummary Statistics (Instantaneous Diffusion Speed):")
        print(f"Calculation: D_inst = r^2/(4*tau), where tau = 1/{FRAME_RATE} Hz = {TAU:.5f} s")
        print(df_stats.to_string(index=False))
        
        return True
    
    except Exception as e:
        print(f"✗ Error creating statistics: {e}")
        return False


def run_diffusion_speed_analysis(data_base_path, output_base_path=None):
    """
    Main function to run complete diffusion speed analysis.
    
    Creates organized output with:
    - histograms/ : Individual histogram per patient (both linear and log scale)
    - boxplot/ : Comparison boxplot across all patients
    - statistics/ : Summary statistics table (CSV)
    
    Parameters:
    -----------
    data_base_path : str or Path
        Path to data folder containing patient subfolders
    output_base_path : str or Path, optional
        Output directory. If None, creates in workspace Results folder
    """
    data_base_path = Path(data_base_path)
    
    if output_base_path is None:
        if callable(output_diffusion_hist):
            output_base_path = output_diffusion_hist()
        else:
            output_base_path = Path(__file__).parent.parent.parent / "Results" / "leukemia_analysis" / "diffusion_speed_analysis"
    
    output_base_path = Path(output_base_path)
    
    # Create subdirectories
    histogram_dir = output_base_path / "histograms"
    boxplot_dir = output_base_path / "boxplot"
    statistics_dir = output_base_path / "statistics"
    
    histogram_dir.mkdir(parents=True, exist_ok=True)
    boxplot_dir.mkdir(parents=True, exist_ok=True)
    statistics_dir.mkdir(parents=True, exist_ok=True)
    
    print("\n" + "="*120)
    print("INSTANTANEOUS DIFFUSION SPEED ANALYSIS")
    print("="*120)
    print(f"Frame rate: {FRAME_RATE} Hz | tau = {TAU:.5f} s | Formula: D_inst = r^2/(4*tau)")
    print(f"Output directory: {output_base_path}")
    print("="*120)
    
    try:
        # Find all patient directories
        patient_dirs = sorted([d for d in data_base_path.glob("Patient*") if d.is_dir()])
        
        if not patient_dirs:
            print(f"✗ No patient directories found in {data_base_path}")
            return False
        
        print(f"\nFound {len(patient_dirs)} patients\n")
        
        # Store all patient data for boxplot/statistics
        all_patient_data = {}
        total_steps = 0
        
        # Process each patient
        for patient_idx, patient_dir in enumerate(patient_dirs, 1):
            patient_name = patient_dir.name
            print(f"[{patient_idx}/{len(patient_dirs)}] Processing {patient_name}...")
            
            try:
                # Find track files for this patient
                track_files = list(patient_dir.glob("**/*_split.csv"))
                track_files = [f for f in track_files if 'features' not in f.name.lower() and '_Healthy' not in f.name]
                
                if not track_files:
                    print(f"  ⚠ No track files found")
                    continue
                
                patient_d_inst = []
                
                # Process all tracks for this patient
                for file_idx, track_file in enumerate(track_files):
                    try:
                        df_track = pd.read_csv(track_file)
                        
                        # Get track column
                        track_col = None
                        if 'Track ID' in df_track.columns:
                            track_col = 'Track ID'
                        elif 'particle' in df_track.columns:
                            track_col = 'particle'
                        
                        if not track_col:
                            continue
                        
                        # Get unique tracks
                        unique_tracks = df_track[track_col].unique()
                        
                        # Calculate D_inst for each track
                        for track_id in unique_tracks:
                            track_data = df_track[df_track[track_col] == track_id]
                            
                            if len(track_data) < 3:
                                continue
                            
                            # Calculate instantaneous diffusion
                            D_inst_values = calculate_instantaneous_diffusion(track_data, frame_rate=FRAME_RATE)
                            
                            if len(D_inst_values) > 0:
                                patient_d_inst.extend(D_inst_values.tolist())
                        
                        if (file_idx + 1) % 50 == 0:
                            print(f"    Processed {file_idx + 1}/{len(track_files)} files")
                    
                    except Exception as e:
                        print(f"    ⚠ Error processing {track_file.name}: {e}")
                        continue
                
                # Process patient data
                if patient_d_inst:
                    # Convert to numpy array and filter invalid values
                    patient_d_inst = np.array(patient_d_inst)
                    patient_d_inst = patient_d_inst[np.isfinite(patient_d_inst)]
                    patient_d_inst = patient_d_inst[patient_d_inst > 0]
                    
                    if len(patient_d_inst) > 0:
                        n_steps = len(patient_d_inst)
                        total_steps += n_steps
                        
                        # Store data for later boxplot/statistics
                        all_patient_data[patient_name] = {'data': patient_d_inst}
                        
                        print(f"  ✓ Calculated {n_steps} instantaneous diffusion values")
                        
                        # Create linear scale histogram
                        print(f"    Creating linear scale histogram...")
                        if create_patient_histogram(patient_name, patient_d_inst, histogram_dir, log_scale=False):
                            print(f"    ✓ Linear histogram saved")
                        
                        # Create log scale histogram
                        print(f"    Creating log scale histogram...")
                        if create_patient_histogram(patient_name, patient_d_inst, histogram_dir, log_scale=True):
                            print(f"    ✓ Log scale histogram saved")
                        
                        # Save raw data immediately for this patient
                        print(f"    Saving raw diffusion data...")
                        success, output_file = save_patient_diffusion_data(patient_name, patient_d_inst, statistics_dir)
                        if success:
                            print(f"    ✓ Raw data saved: {output_file.name} ({n_steps} steps)")
                    else:
                        print(f"  ⚠ No valid diffusion values after filtering")
                else:
                    print(f"  ⚠ No valid diffusion values calculated")
            
            except Exception as e:
                print(f"  ✗ Error processing {patient_name}: {e}")
                import traceback
                traceback.print_exc()
                continue
        
        if not all_patient_data:
            print("\n✗ No patient data collected")
            return False
        
        print("\n" + "="*120)
        print("CREATING COMPARISON PLOTS & EXPORTING DATA")
        print("="*120)
        
        # Save raw diffusion data
        print("\nExporting raw diffusion speed data...")
        save_raw_diffusion_data(all_patient_data, statistics_dir)
        
        # Create boxplot comparison
        print("\nCreating boxplot comparison...")
        create_boxplot_comparison(all_patient_data, boxplot_dir)
        
        # Create summary statistics
        print("\nCreating summary statistics...")
        create_summary_statistics_table(all_patient_data, statistics_dir)
        
        print("\n" + "="*120)
        print("ANALYSIS COMPLETE")
        print("="*120)
        print(f"Results saved to: {output_base_path}")
        print(f"  - Histograms: {histogram_dir}")
        print(f"  - Boxplot: {boxplot_dir}")
        print(f"  - Statistics & Raw Data: {statistics_dir}")
        print(f"    ├─ diffusion_data_[Patient].csv (D_inst values per patient)")
        print(f"    └─ diffusion_statistics_instantaneous.csv (summary statistics)")
        print(f"✓ Total: {total_steps} steps from {len(all_patient_data)} patients\n")
        
        return True
    
    except Exception as e:
        print(f"\n✗ Error during analysis: {e}")
        import traceback
        traceback.print_exc()
        return False


if __name__ == "__main__":
    # Configuration
    DATA_BASE_PATH = r"BASE_DATA_PATH"
    
    success = run_diffusion_speed_analysis(DATA_BASE_PATH)
    
    if not success:
        print("\n✗ Analysis failed")
        sys.exit(1)

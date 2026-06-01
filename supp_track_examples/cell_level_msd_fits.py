"""
Cell-level MSD fitting: aggregate tracks to cell/ROI level and fit power-law parameters.

Instead of aggregating just pval from individual tracks, this computes cell-level
(ROI-level) diffusion constants (D/alpha) by:
1. Grouping all tracks within a cell/ROI
2. Computing mean MSD across all tracks in that cell
3. Fitting a power-law to the cell-level mean MSD
4. Extracting alpha, D, and chi-squared pval for each cell

Produces:
- DataFrame with cell-level fitting metrics
- Violin plots of alpha, D, pval grouped by patient type or cell type
- Summary statistics

Usage:
    from cell_level_msd_fits import compute_cell_level_fits, plot_cell_level_violin
    df_fits = compute_cell_level_fits(tracks_base_folder, receptor)
    plot_cell_level_violin(df_fits, 'receptor_name', output_dir)
"""

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from utils import setup_plot_style, FONT_SIZES
setup_plot_style('paper')
import seaborn as sns
import sys
from utils.config import data_root
BASE_DATA_PATH = str(data_root())
import re
import warnings
import traceback
from scipy.stats import linregress
import importlib.util


for stream in (sys.stdout, sys.stderr):
    try:
        if hasattr(stream, 'reconfigure'):
            stream.reconfigure(encoding='utf-8', errors='replace')
    except Exception:
        pass

# Fallback to repo layout
base = Path(__file__).resolve().parents[1]
if str(base) not in sys.path:
    sys.path.insert(0, str(base))

try:
    from utils.config import data_input, output_msd
except Exception:
    data_input = None
    output_msd = None

fingerprint_module_path = base / 'DeepSPT' / 'deepspt_src' / 'Fingerprint_functions.py'

try:
    spec = importlib.util.spec_from_file_location('Fingerprint_functions', fingerprint_module_path)
    if spec is None or spec.loader is None:
        raise ImportError(f'Unable to load {fingerprint_module_path}')
    fingerprint_functions = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(fingerprint_functions)
    Scalings = getattr(fingerprint_functions, 'Scalings', None)
    ds_msd = getattr(fingerprint_functions, 'msd', None)
except Exception:
    Scalings = None
    ds_msd = None

warnings.filterwarnings("ignore")


# ============================================================================
# CSV LOADING - COPIED EXACTLY FROM plot_msd_fits.py FOR CONSISTENCY
# ============================================================================

def get_dataset_config(config_name='tracking_software'):
    """
    Get dataset configuration for CSV parsing.
    Matches the DeepSPTProcessor configurations from process_csv_files.py.
    
    Parameters
    ----------
    config_name : str
        'tracking_software' - ROIspotsred tracking software (Leukemia, Cell Lines)
        'nanofitins' - Nanofitins dataset (no header)
        'pleural_samples' - Pleural samples (no header)
        
    Returns
    -------
    dict : Configuration with keys: has_header, columns, scale_factors
    """
    configs = {
        'tracking_software': {
            'has_header': True,
            'columns': {
                'x': 'X (nm)',
                'y': 'Y (nm)',
                'particle': 'Track ID',
                'photon_count': 'Photon Count',
                'frame': 'Frame'
            },
            'scale_factors': {'x': 1/1000, 'y': 1/1000, 'z': 1/1000},  # nm to μm
            'description': 'ROIspotsred tracking software (Cell Lines/Leukemia)'
        },
        
        'nanofitins': {
            'has_header': False,
            'columns': {
                'x': 4,
                'y': 5,
                'particle': 2,
                'photon_count': 7,
                'frame': 'synthetic'
            },
            'scale_factors': {'x': 0.117, 'y': 0.117},
            'description': 'Nanofitins dataset (no header, synthetic frame)'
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
            'scale_factors': {'x': 1/1000, 'y': 1/1000},  # nm to μm
            'description': 'Pleural samples dataset (no header)'
        }
    }
    
    if config_name not in configs:
        raise ValueError(f"Unknown config: {config_name}. Available: {list(configs.keys())}")
    
    return configs[config_name]


def load_tracks_from_csv(csv_file, config_name='tracking_software', min_length=2):
    """
    Load track data from CSV using the SAME method as DeepSPTProcessor.load_csv_data.
    
    This ensures consistency with how process_csv_files.py loads data.
    
    Parameters
    ----------
    csv_file : str or Path
        Path to CSV file
    config_name : str
        Dataset configuration name
    min_length : int
        Minimum track length to keep (default 2 for MSD calculation)
        
    Returns
    -------
    dict : Map of track_id -> Nx2 or Nx3 numpy array (coordinates in micrometers)
    """
    csv_file = Path(csv_file)
    config = get_dataset_config(config_name)
    
    try:
        # Load CSV with or without header
        if config['has_header']:
            df = pd.read_csv(csv_file)
        else:
            df = pd.read_csv(csv_file, header=None)
        
        # Extract column specifications
        col_spec = config['columns']
        scale_factors = config.get('scale_factors', {})
        
        # Get column data
        data_dict = {}
        frame_type = None
        
        for key in ['x', 'y', 'z', 'particle', 'frame', 'photon_count']:
            if key not in col_spec:
                continue
            
            col_id = col_spec[key]
            
            # Handle synthetic frame column
            if col_id == 'synthetic':
                frame_type = 'synthetic'
                continue
            
            # Get column data by name or index
            if isinstance(col_id, str):
                if col_id in df.columns:
                    data_dict[key] = df[col_id].values
                else:
                    raise KeyError(f"Column '{col_id}' not found. Available: {list(df.columns)}")
            else:  # Integer index
                if col_id < len(df.columns):
                    data_dict[key] = df.iloc[:, col_id].values
                else:
                    raise IndexError(f"Column index {col_id} out of range")
        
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
        # Add particle IDs
        if 'particle' in data_dict:
            df_processed['particle'] = data_dict['particle']
        else:
            raise ValueError("'particle' column not specified in config")
        
        # Add frame information
        if frame_type == 'synthetic':
            df_processed['frame'] = df_processed.groupby('particle').cumcount()
        elif 'frame' in data_dict:
            df_processed['frame'] = data_dict['frame'].astype(int)
        else:
            df_processed['frame'] = df_processed.groupby('particle').cumcount()
        
        # Add photon count if available
        if 'photon_count' in data_dict:
            df_processed['photon_count'] = data_dict['photon_count'].astype(float)
        
        # Sort by particle and frame
        df_processed = df_processed.sort_values(by=['particle', 'frame']).reset_index(drop=True)
        
        # Determine coordinate columns
        coord_cols = ['x', 'y']
        if 'z' in df_processed.columns:
            coord_cols.append('z')
        
        # Convert to tracks dict
        tracks = {}
        for track_id, group in df_processed.groupby('particle'):
            coords = group[coord_cols].values.astype(float)
            
            # Keep tracks with minimum length
            if len(coords) >= min_length:
                tracks[str(track_id)] = coords
        
        return tracks
        
    except Exception as e:
        print(f"Error loading CSV {csv_file.name}: {e}")
        traceback.print_exc()
        return {}


# ============================================================================
# MSD COMPUTATION
# ============================================================================

def compute_msd(coords, frac=0.5):
    """Compute MSD for a single trajectory coords (Nx2 or Nx3).
    
    Returns lags (1..Nlags-1) and msd array of that length.
    """
    x = coords[:, 0]
    y = coords[:, 1] if coords.shape[1] > 1 else np.zeros_like(x)
    z = coords[:, 2] if coords.shape[1] > 2 else np.zeros_like(x)
    L = len(x)
    N = int(L * frac) if L > 20 else L
    msds = []
    for lag in range(1, max(2, N)):
        vals = []
        for j in range(0, L - lag):
            dx = x[j + lag] - x[j]
            dy = y[j + lag] - y[j]
            dz = z[j + lag] - z[j]
            vals.append(dx * dx + dy * dy + dz * dz)
        if len(vals) == 0:
            msds.append(np.nan)
        else:
            msds.append(np.mean(vals))
    lags = np.arange(1, len(msds) + 1)
    return lags, np.array(msds)


# ============================================================================
# POWER-LAW FITTING
# ============================================================================

def fit_power_law(lags, msd_vals, dt=1.0/33.3, dim=2):
    """Fit a power law ``msd ~ A * t**alpha + offset`` using DeepSPT's Scalings method.
    
    Returns dict with keys: alpha, A, D, offset, r2, pval
    or None if fit failed.
    """
    try:
        if Scalings is None:
            return None
        
        params, pval = Scalings(msd_vals, dt, dim=dim, difftype='Normal')
        
        D = float(params[0])
        alpha = float(params[1])
        offset = float(params[2]) if len(params) > 2 else 0.0
        
        A = 2.0 * dim * D
        
        arr_lags = np.asarray(lags)
        arr_msd = np.asarray(msd_vals)
        mask = np.isfinite(arr_msd) & (arr_msd > 0) & (arr_lags > 0)
        r2 = np.nan
        if mask.sum() >= 2:
            try:
                t = arr_lags[mask] * dt
                y = arr_msd[mask]
                lr = linregress(np.log(t), np.log(y))
                r2 = float(lr.rvalue**2)
            except Exception:
                r2 = np.nan
        
        return {
            'alpha': alpha,
            'A': A,
            'D': D,
            'offset': offset,
            'intercept': np.log(A),
            'r2': r2,
            'pval': float(pval)
        }
    except Exception as e:
        return None


# ============================================================================
# CELL-LEVEL FITTING
# ============================================================================

def compute_cell_level_fits(tracks_base: Path, receptor: str, config_name='tracking_software', 
                            dt=1.0/33.3, frac=0.5):
    """
    Compute cell-level (ROI-level) MSD fitting metrics.
    
    For each ROI CSV file:
    1. Load all tracks from the CSV
    2. Compute mean MSD across all tracks
    3. Fit power-law to cell-level mean MSD
    4. Extract alpha, D, pval for the cell
    
    Parameters
    ----------
    tracks_base : Path
        Base folder containing track CSVs organized as: tracks_base/Patient_X/receptor/*.csv
    receptor : str
        Receptor name (subfolder within tracks_base/Patient_X/)
    config_name : str
        Dataset configuration name
    dt : float
        Time interval per frame (default 1/33.3 s)
    frac : float
        Fraction of trajectory to use for MSD computation
        
    Returns
    -------
    pd.DataFrame
        Rows = cells/ROIs with columns:
        - receptor, patient, patient_num, patient_type, roi_file, roi_id
        - alpha, D, offset, r2, pval (fitting parameters)
        - n_tracks (number of tracks in that cell)
    """
    tracks_base = Path(tracks_base)
    rows = []
    
    # Helper to extract patient type from name
    def _extract_patient_type(pname, roi_folder_name=None):
        """Extract patient type from patient folder name (A=untreated, B=treated, H=healthy).
        
        If roi_folder_name contains 'Healthy', override and return 'healthy'.
        Otherwise extract from patient folder name using letter suffixes.
        """
        # First priority: check if ROI folder name contains "Healthy"
        # If so, override the patient type to 'healthy'
        if roi_folder_name:
            roi_name_str = str(roi_folder_name).upper()
            if 'HEALTHY' in roi_name_str:
                return 'healthy'
        
        # Fall back to extracting from patient folder name
        try:
            s = str(pname).strip()
            toks = re.split(r'[\s_\-\.]', s)
            for tok in reversed(toks):
                if tok and tok[-1].isalpha():
                    letter = tok[-1].upper()
                    m = {'A': 'untreated', 'B': 'treated', 'H': 'healthy'}
                    return m.get(letter, letter)
            if s and s[-1].isalpha():
                letter = s[-1].upper()
                m = {'A': 'untreated', 'B': 'treated', 'H': 'healthy'}
                return m.get(letter, letter)
        except Exception:
            pass
        return 'unknown'
    
    # Helper to extract patient number
    def _extract_patient_num(pname):
        """Extract numeric part from patient name."""
        try:
            match = re.search(r'(\d+)', str(pname))
            if match:
                return int(match.group(1))
        except Exception:
            pass
        return np.nan
    
    # Loop through all patient folders at the base level
    patient_folders = sorted([p for p in tracks_base.iterdir() if p.is_dir() and p.name.startswith('Patient')])
    
    for patient in patient_folders:
        pname = patient.name
        patient_num = _extract_patient_num(pname)
        patient_type_base = _extract_patient_type(pname)  # From patient folder name
        
        # Look for receptor subfolder
        receptor_path = patient / receptor
        if not receptor_path.exists():
            print(f"Receptor '{receptor}' not found in {pname}")
            continue
        
        # Look for CSV files that contain tracking data (*_split.csv files)
        csv_files = sorted([f for f in receptor_path.glob('*_split.csv')])
        
        if not csv_files:
            print(f"No *_split.csv files found in {pname}/{receptor}")
            continue
        
        print(f"Found {len(csv_files)} ROI files in {pname}/{receptor}")
        
        # Process each CSV file
        for csv_path in csv_files:
            roi_id = csv_path.stem  # e.g., "ROIspotsred_10_split" or "ROIspotsred_Healthy_100_split"
            roi_id_full = f"{pname}_{roi_id}"
            
            # Determine patient type: check ROI folder name first, then fall back to patient folder name
            patient_type = _extract_patient_type(pname, roi_folder_name=roi_id)
            
            try:
                # Load all tracks from this ROI
                tracks_map = load_tracks_from_csv(csv_path, config_name=config_name)
                if not tracks_map:
                    print(f"  No tracks loaded from {csv_path.name}")
                    continue
                
                # Compute per-track MSDs
                per_track_msds = []
                max_lag = 0
                for k, coords in tracks_map.items():
                    lags, msd_vals = compute_msd(coords, frac=frac)
                    per_track_msds.append((k, lags, msd_vals))
                    if len(msd_vals) > max_lag:
                        max_lag = len(msd_vals)
                
                if not per_track_msds:
                    print(f"  No per-track MSDs computed for {csv_path.name}")
                    continue
                
                # Compute cell-level mean MSD
                msd_matrix = np.full((len(per_track_msds), max_lag), np.nan)
                for i, (_, lags_t, msd_t) in enumerate(per_track_msds):
                    msd_matrix[i, :len(msd_t)] = msd_t
                
                cell_mean_msd = np.nanmean(msd_matrix, axis=0)
                lags = np.arange(1, max_lag + 1)
                
                # Fit power-law to cell-level mean MSD
                fit = fit_power_law(lags, cell_mean_msd, dt=dt, dim=2)
                
                if fit is None:
                    print(f"  Fit failed for {csv_path.name}")
                    alpha = np.nan
                    D = np.nan
                    offset = np.nan
                    r2 = np.nan
                    pval = np.nan
                else:
                    alpha = fit['alpha']
                    D = fit['D']
                    offset = fit['offset']
                    r2 = fit['r2']
                    pval = fit['pval']
                
                rows.append({
                    'receptor': receptor,
                    'patient': pname,
                    'patient_num': patient_num,
                    'patient_type': patient_type,
                    'roi_file': csv_path.name,
                    'roi_id': roi_id_full,
                    'alpha': alpha,
                    'D': D,
                    'offset': offset,
                    'r2': r2,
                    'pval': pval,
                    'n_tracks': len(per_track_msds)
                })
                
                print(f"  ✓ {roi_id}: alpha={alpha:.3g}, D={D:.3g}, pval={pval:.3g}, n_tracks={len(per_track_msds)}")
            
            except Exception as e:
                print(f"  X Error processing {csv_path.name}: {e}")
                continue
    
    return pd.DataFrame(rows)


# ============================================================================
# PLOTTING
# ============================================================================

def plot_cell_level_violin(df_fits, receptor_name, vis_out, label_col='patient_type'):
    """
    Create violin plots of alpha, D, pval grouped by label.
    
    Parameters
    ----------
    df_fits : pd.DataFrame
        Output from compute_cell_level_fits
    receptor_name : str
        Name for plot titles and filenames
    vis_out : str or Path
        Output directory
    label_col : str
        Column to group by (default 'patient_type')
    """
    vis_out = Path(vis_out)
    vis_out.mkdir(parents=True, exist_ok=True)
    
    # Verify label column exists
    if label_col not in df_fits.columns:
        print(f"Label column '{label_col}' not found in data. Available: {df_fits.columns.tolist()}")
        return
    
    # Metrics to plot
    metrics = ['alpha', 'D', 'pval']
    
    for metric in metrics:
        if metric not in df_fits.columns:
            print(f"Metric '{metric}' not found in data")
            continue
        
        try:
            # Prepare data
            series = pd.to_numeric(df_fits[metric], errors='coerce')
            sub = pd.DataFrame({
                label_col: df_fits[label_col].astype(str),
                metric: series
            })
            
            # Add patient column if available
            if 'patient' in df_fits.columns:
                sub['patient'] = df_fits['patient'].astype(str)
            
            # Drop NaN rows
            sub = sub.dropna(subset=[label_col, metric])
            
            if sub.empty or sub[metric].nunique() <= 1:
                print(f"Skipping {metric}: no variation")
                continue
            
            # Compute y-limits
            try:
                lo, hi = np.nanpercentile(sub[metric].values, [1, 99])
                range_margin = max(1e-8, (hi - lo) * 0.05)
                ylim = (lo - range_margin, hi + range_margin)
            except Exception:
                ylim = None
            
            # Create plot with larger size to accommodate legend
            labels = sorted(sub[label_col].unique())
            plt.figure(figsize=(16, 8))
            
            try:
                palette = sns.color_palette('Set2', n_colors=max(2, len(labels)))
                sns.violinplot(x=label_col, y=metric, data=sub, inner='quartile',
                              palette=palette, order=labels, scale='width', cut=0)
                
                ax = plt.gca()
                
                # Add swarmplot with patient hue
                group_counts = sub.groupby(label_col).size()
                max_group = int(group_counts.max()) if not group_counts.empty else 0
                
                if max_group <= 5000:
                    try:
                        # Use swarmplot with patient hue coloring
                        if 'patient' in sub.columns and sub['patient'].notna().any():
                            sns.swarmplot(x=label_col, y=metric, data=sub,
                                        hue='patient', palette='tab20', alpha=0.6,
                                        size=2, order=labels, dodge=False, ax=ax)
                        else:
                            sns.swarmplot(x=label_col, y=metric, data=sub,
                                        color='k', alpha=0.6, size=2, order=labels, ax=ax)
                    except Exception:
                        # Fallback to stripplot if swarmplot fails
                        if 'patient' in sub.columns and sub['patient'].notna().any():
                            sns.stripplot(x=label_col, y=metric, data=sub,
                                        hue='patient', palette='tab20', alpha=0.6,
                                        size=2, jitter=True, order=labels, dodge=False, ax=ax)
                        else:
                            sns.stripplot(x=label_col, y=metric, data=sub,
                                        color='k', alpha=0.6, size=2, jitter=True, order=labels, ax=ax)
                else:
                    # Sample points if too many
                    sampled = sub.groupby(label_col).apply(
                        lambda g: g.sample(n=min(len(g), 300), random_state=42)
                    ).reset_index(drop=True)
                    if 'patient' in sampled.columns and sampled['patient'].notna().any():
                        sns.stripplot(x=label_col, y=metric, data=sampled,
                                    hue='patient', palette='tab20', alpha=0.6,
                                    size=2, jitter=True, order=labels, dodge=False, ax=ax)
                    else:
                        sns.stripplot(x=label_col, y=metric, data=sampled,
                                    color='k', alpha=0.6, size=2, jitter=True, order=labels, ax=ax)
                
                # Handle legend: place outside if patient hue was used
                if 'patient' in sub.columns and sub['patient'].notna().any():
                    handles, labls = ax.get_legend_handles_labels()
                    if labls:
                        ax.legend(handles=handles, labels=labls, title='patient',
                                 bbox_to_anchor=(1.02, 1), loc='upper left',
                                 fontsize=FONT_SIZES['annotation'], title_fontsize=FONT_SIZES['annotation'], ncol=1)
                else:
                    try:
                        lg = ax.get_legend()
                        if lg is not None:
                            lg.remove()
                    except Exception:
                        pass
                
                if ylim is not None:
                    plt.ylim(ylim)
                
                plt.title(f'{receptor_name} - {metric} (cell-level fit) by {label_col} (n={len(sub)})')
                plt.xlabel(label_col)
                plt.ylabel(metric)
                plt.tight_layout()
                
                safe_metric = re.sub(r'[^0-9A-Za-z_\-]', '_', metric)
                out_file = vis_out / f'cell_level_{safe_metric}_violin.png'
                plt.savefig(out_file, dpi=150, bbox_inches='tight')
                plt.close()
                print(f"Saved {out_file.name}")
            
            except Exception as e:
                try:
                    plt.close()
                except Exception:
                    pass
                print(f"Failed plotting {metric}: {e}")
        
        except Exception as e:
            print(f"Error processing metric {metric}: {e}")


def plot_cell_level_combined(df_fits, receptor_name, vis_out, label_col='patient_type'):
    """Create a 3-panel figure with alpha, D, pval side-by-side with swarmplot."""
    vis_out = Path(vis_out)
    vis_out.mkdir(parents=True, exist_ok=True)
    
    if label_col not in df_fits.columns:
        print(f"Label column '{label_col}' not found")
        return
    
    metrics = ['alpha', 'D', 'pval']
    labels = sorted(df_fits[label_col].unique())
    
    fig, axes = plt.subplots(1, 3, figsize=(16, 8))
    
    for ax, metric in zip(axes, metrics):
        if metric not in df_fits.columns:
            ax.text(0.5, 0.5, f'{metric} not found', ha='center', va='center',
                   transform=ax.transAxes)
            continue
        
        try:
            series = pd.to_numeric(df_fits[metric], errors='coerce')
            sub = pd.DataFrame({
                label_col: df_fits[label_col].astype(str),
                metric: series
            })
            
            # Add patient column if available
            if 'patient' in df_fits.columns:
                sub['patient'] = df_fits['patient'].astype(str)
            
            sub = sub.dropna(subset=[label_col, metric])
            
            if sub.empty:
                ax.text(0.5, 0.5, f'No data for {metric}', ha='center', va='center',
                       transform=ax.transAxes)
                continue
            
            palette = sns.color_palette('Set2', n_colors=max(2, len(labels)))
            sns.violinplot(x=label_col, y=metric, data=sub, inner='quartile',
                          palette=palette, order=labels, scale='width', cut=0, ax=ax)
            
            # Add swarmplot with patient hue
            group_counts = sub.groupby(label_col).size()
            max_group = int(group_counts.max()) if not group_counts.empty else 0
            
            if max_group <= 5000:
                try:
                    # Use swarmplot with patient hue coloring
                    if 'patient' in sub.columns and sub['patient'].notna().any():
                        sns.swarmplot(x=label_col, y=metric, data=sub,
                                    hue='patient', palette='tab20', alpha=0.6,
                                    size=2, order=labels, dodge=False, ax=ax)
                    else:
                        sns.swarmplot(x=label_col, y=metric, data=sub,
                                    color='k', alpha=0.6, size=2, order=labels, ax=ax)
                except Exception:
                    # Fallback to stripplot if swarmplot fails
                    if 'patient' in sub.columns and sub['patient'].notna().any():
                        sns.stripplot(x=label_col, y=metric, data=sub,
                                    hue='patient', palette='tab20', alpha=0.6,
                                    size=2, jitter=True, order=labels, dodge=False, ax=ax)
                    else:
                        sns.stripplot(x=label_col, y=metric, data=sub,
                                    color='k', alpha=0.6, size=2, jitter=True, order=labels, ax=ax)
            else:
                # Sample points if too many
                sampled = sub.groupby(label_col).apply(
                    lambda g: g.sample(n=min(len(g), 300), random_state=42)
                ).reset_index(drop=True)
                if 'patient' in sampled.columns and sampled['patient'].notna().any():
                    sns.stripplot(x=label_col, y=metric, data=sampled,
                                hue='patient', palette='tab20', alpha=0.6,
                                size=2, jitter=True, order=labels, dodge=False, ax=ax)
                else:
                    sns.stripplot(x=label_col, y=metric, data=sampled,
                                color='k', alpha=0.6, size=2, jitter=True, order=labels, ax=ax)
            
            # Handle legend: place outside if patient hue was used
            if 'patient' in sub.columns and sub['patient'].notna().any():
                handles, labls = ax.get_legend_handles_labels()
                if labls:
                    ax.legend(handles=handles, labels=labls, title='patient',
                             bbox_to_anchor=(1.02, 1), loc='upper left',
                             fontsize=FONT_SIZES['annotation'], title_fontsize=FONT_SIZES['annotation'], ncol=1)
            else:
                try:
                    lg = ax.get_legend()
                    if lg is not None:
                        lg.remove()
                except Exception:
                    pass
            
            ax.set_title(f'{metric} (n={len(sub)})')
            ax.set_xlabel(label_col)
            ax.set_ylabel(metric)
        
        except Exception as e:
            ax.text(0.5, 0.5, f'Error: {str(e)[:20]}', ha='center', va='center',
                   transform=ax.transAxes, fontsize=FONT_SIZES['annotation'])
    
    fig.suptitle(f'{receptor_name} - Cell-level MSD Fits', fontsize=FONT_SIZES['subtitle'], y=1.02)
    plt.tight_layout()
    out_file = vis_out / f'cell_level_combined_violin.png'
    fig.savefig(out_file, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved {out_file.name}")


def diagnose_csv_files(tracks_base: Path):
    """
    Scan the tracks folder and report what types of CSV files are available.
    Helps diagnose data format issues.
    """
    print(f"\n{'='*70}")
    print(f"Scanning CSV files in {tracks_base}")
    print(f"{'='*70}\n")
    
    csv_files = list(tracks_base.rglob('*.csv'))
    print(f"Total CSV files found: {len(csv_files)}\n")
    
    # Categorize by filename pattern
    feature_files = [f for f in csv_files if '_all_tracks_features' in f.name or '_features.csv' in f.name]
    raw_coordinate_files = [f for f in csv_files if f not in feature_files and '_split.csv' in f.name]

    print(f"Aggregated feature files (*_all_tracks_features.csv): {len(feature_files)}")
    if feature_files:
        print(f"  Example: {feature_files[0].name}")
        # Load one to show columns
        try:
            df = pd.read_csv(feature_files[0])
            print(f"  Columns: {df.columns.tolist()[:5]}... ({len(df.columns)} total)")
            print(f"  Note: These contain AGGREGATED track metrics, not raw coordinates")
        except Exception as e:
            print(f"  Error reading: {e}")
    
    print(f"\nRaw coordinate files (other CSVs): {len(raw_coordinate_files)}")
    if raw_coordinate_files:
        print(f"  Example: {raw_coordinate_files[0].name}")
        # Load one to show columns
        try:
            df = pd.read_csv(raw_coordinate_files[0])
            print(f"  Columns: {df.columns.tolist()}")
            print(f"  Shape: {df.shape[0]} rows")
            print(f"  Note: These contain RAW tracking data (X, Y, Track ID, Frame)")
        except Exception as e:
            print(f"  Error reading: {e}")
    
    print(f"\n{'='*70}")
    if raw_coordinate_files:
        print("OK Raw coordinate files found - cell_level_msd_fits should work")
    else:
        print("X No raw coordinate files found!")
        print("   You may have only aggregated feature CSVs.")
        print("   You need the original tracking data with X, Y coordinates.")
    print(f"{'='*70}\n")


# ============================================================================
# MAIN EXECUTION
# ============================================================================

if __name__ == '__main__':
    # Configuration - change these paths as needed
    if callable(data_input):
        BASE_TRACKS_FOLDER = data_input() / 'Leukemia'
    else:
        BASE_TRACKS_FOLDER = Path(r"BASE_DATA_PATH")

    if callable(output_msd):
        OUT_DIR = output_msd() / 'cell_level_fits'
    else:
        OUT_DIR = Path(r'C:/Users/20203080/OneDrive - TU Eindhoven/Documents/Uni/Thesis/Results/cell_level_fits')

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    
    # First, diagnose available CSV files
    diagnose_csv_files(BASE_TRACKS_FOLDER)
    
    # Find available receptors by looking inside one patient folder
    # All patients should have the same receptor names
    sample_patient = next((p for p in BASE_TRACKS_FOLDER.iterdir() if p.is_dir() and p.name.startswith('Patient')), None)
    if sample_patient is None:
        print(f"No Patient folders found in {BASE_TRACKS_FOLDER}")
        sys.exit(1)
    
    receptors = sorted([d.name for d in sample_patient.iterdir() if d.is_dir()])
    print(f"Found {len(receptors)} receptors: {receptors}\n")
    
    completed = 0
    failed = []
    
    for receptor in receptors:
        print(f"\n{'='*70}")
        print(f"Processing receptor: {receptor}")
        print(f"{'='*70}")
        
        try:
            df_fits = compute_cell_level_fits(BASE_TRACKS_FOLDER, receptor)
            
            if df_fits.empty:
                print(f"  No data for receptor {receptor}")
                failed.append(receptor)
                continue
            
            # Save CSV
            csv_out = OUT_DIR / f'{receptor}_cell_level_fits.csv'
            df_fits.to_csv(csv_out, index=False)
            print(f"\n  ✓ Processed {len(df_fits)} cells")
            
            # Summary statistics
            for col in ['alpha', 'D', 'pval']:
                if col in df_fits.columns:
                    valid = df_fits[col].notna()
                    if valid.any():
                        data = df_fits.loc[valid, col]
                        print(f"    {col}: mean={data.mean():.3g}, median={data.median():.3g}, std={data.std():.3g}")
            
            print(f"  Saved: {csv_out.name}")
            
            # Create plots
            plot_dir = OUT_DIR / receptor
            print(f"  Creating plots...")
            plot_cell_level_violin(df_fits, receptor, plot_dir, label_col='patient_type')
            plot_cell_level_combined(df_fits, receptor, plot_dir, label_col='patient_type')
            print(f"  Plots saved to {plot_dir.name}/")
            
            completed += 1
        
        except Exception as e:
            print(f"  Error: {e}")
            failed.append(receptor)
            traceback.print_exc()
    
    # Summary
    print(f"\n{'='*70}")
    print(f"SUMMARY")
    print(f"{'='*70}")
    print(f"Completed: {completed}/{len(receptors)}")
    if failed:
        print(f"Failed: {', '.join(failed)}")
    else:
        print("All receptors processed successfully!")

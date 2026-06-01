"""
Compute MSDs per-track and fit a power-law (msd ~ A * t^alpha + offset) per file.

Produces:
- One plot per sampled ROI file: all individual track MSDs in color, file mean MSD and fitted curve in black.
- One combined plot overlaying the fitted curves for the healthy and non-healthy files (green/red).
- A CSV summary of fitted parameters per file with chi-squared p-values.
- Grid plots (5x5) showing all files with p-values from chi-squared fitting.

Usage:
    python plot_msd_fits.py

Notes:
- Uses the SAME CSV loading approach as process_csv_files.py for consistency across repo
- Fits power-law using DeepSPT's Scalings (chi-squared fitting with offset parameter)
- Default frame rate dt is 1/33.3 s (ROIspotsred tracking software)
- All p-values are chi-squared p-values (NOT log-log linear regression p-values)
"""

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from utils import setup_plot_style
setup_plot_style('paper')
import sys
from utils.config import data_root
BASE_DATA_PATH = str(data_root())
import re
import warnings
import traceback
from scipy.stats import linregress


# DeepSPT lives at Scripts/DeepSPT; thesis/ is at Scripts/thesis so repo root is parents[2].
_repo_root = Path(__file__).resolve().parents[2]
sys.path.append(str(_repo_root / 'DeepSPT'))

try:
    from deepspt_src.Fingerprint_functions import Scalings, msd as ds_msd
except ImportError:
    Scalings = None  # type: ignore
    ds_msd = None    # type: ignore
    print("[WARN] deepspt_src not importable; plot_msd_fits scaling panels will be skipped.")

# Suppress all warnings for this script
warnings.filterwarnings("ignore")


# ============================================================================
# CSV LOADING - IDENTICAL TO process_csv_files.py DeepSPTProcessor.load_csv_data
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
    
    Follows the DeepSPT convention: Nlags = int(len(coords)*frac) if len>20 else len
    Returns lags (1..Nlags-1) and msd array of that length.
    
    Parameters
    ----------
    coords : ndarray
        Trajectory coordinates (N x 2 or N x 3)
    frac : float
        Fraction of trajectory to use (default 0.5)
        
    Returns
    -------
    tuple : (lags, msd_vals) where lags is 1-indexed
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
# POWER-LAW FITTING - DeepSPT Scalings Method
# ============================================================================

def fit_power_law(lags, msd_vals, dt=1.0/33.3, dim=2):
    """Fit a power law ``msd ~ A * t**alpha + offset`` using DeepSPT's Scalings method.

    Uses chi-squared fitting with offset parameter (localization error), exactly
    matching the DeepSPT implementation.

    Parameters
    ----------
    lags : array-like
        Integer lag indices (1,2,3,...).
    msd_vals : array-like
        Mean-squared displacement values corresponding to the lags.
    dt : float
        Time interval per lag (seconds).
    dim : int
        Spatial dimension (default 2).

    Returns
    -------
    dict or None
        Dictionary with keys:
        - 'alpha': power law exponent
        - 'A': fitted amplitude (A = 2*dim*D)
        - 'D': generalized diffusion constant (from Scalings)
        - 'offset': localization error offset (from Scalings)
        - 'r2': R-squared of log-log fit
        - 'pval': chi-squared p-value from Scalings (NOT log-log regression)
        or None if fit failed.
    """
    try:
        if Scalings is None:
            return None
        
        # Use DeepSPT's Scalings for chi-squared fitting
        # Returns (params, pval) where params = [D, alpha, offset]
        params, pval = Scalings(msd_vals, dt, dim=dim, difftype='Normal')
        
        # Extract parameters
        D = float(params[0])
        alpha = float(params[1])
        offset = float(params[2]) if len(params) > 2 else 0.0
        
        # Compute A from the relationship: msd = A * t^alpha + offset
        # where A = 2 * dim * D
        A = 2.0 * dim * D
        
        # Compute R-squared for diagnostic purposes (log-log linear fit)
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
            'pval': float(pval)  # Chi-squared p-value from Scalings
        }
    except Exception as e:
        # Silently fail rather than crashing
        return None

    
# ============================================================================
# PLOTTING FUNCTIONS
# ============================================================================

def plot_file_msds(csv_path: Path, out_dir: Path, dt=1.0, frac=0.5):
    """Compute per-track MSDs, fit power-laws, and save per-file plots and per-track examples.

    Returns a summary dict with file, n_tracks, alpha, D, offset, r2, pval.
    """
    tracks_map = load_tracks_from_csv(csv_path)
    
    # normalize keys and order
    unique_keys = [k for k in tracks_map.keys() if isinstance(k, (str, int))]
    unique_keys = sorted(list({str(k): k for k in unique_keys}.values()), key=lambda k: str(k))

    per_track_msds = []
    max_lag = 0
    for k in unique_keys:
        coords = tracks_map.get(k)
        if coords is None:
            continue
        lags, msd_vals = compute_msd(coords, frac=frac)
        per_track_msds.append((k, lags, msd_vals))
        if len(msd_vals) > max_lag:
            max_lag = len(msd_vals)
    if not per_track_msds:
        print(f"No valid tracks in {csv_path}")
        return None

    # compute per-track fits and p-values for later selection of top/bottom pvals
    per_track_stats = []
    for idx, (k, lags_t, msd_t) in enumerate(per_track_msds):
        per_fit = None
        per_pval = np.nan
        try:
            per_fit = fit_power_law(lags_t, msd_t, dt=dt, dim=2)
            if per_fit is not None and 'pval' in per_fit:
                per_pval = per_fit['pval']
        except Exception:
            per_fit = None
            per_pval = np.nan
        per_track_stats.append({'idx': idx, 'track_id': k, 'pval': per_pval, 'fit': per_fit, 'lags': lags_t, 'msd': msd_t})

    # build mean msd per lag (average across tracks that have that lag)
    msd_matrix = np.full((len(per_track_msds), max_lag), np.nan)
    for i, (_, lags, msd_vals) in enumerate(per_track_msds):
        msd_matrix[i, :len(msd_vals)] = msd_vals
    mean_msd = np.nanmean(msd_matrix, axis=0)
    lags = np.arange(1, max_lag + 1)

    # fit power law to mean_msd using the same helper
    fit = fit_power_law(lags, mean_msd, dt=dt, dim=2)
    pval = fit['pval'] if (fit and 'pval' in fit) else np.nan

    # plotting
    file_out_dir = out_dir / csv_path.stem
    file_out_dir.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(10, 8))
    cmap = plt.get_cmap('tab20')
    ntracks = len(per_track_msds)

    rng = np.random.RandomState(1234)
    n_sample = min(250, len(per_track_msds))
    sample_idx = rng.choice(len(per_track_msds), size=n_sample, replace=False)
    # Plot per-track MSDs
    for rank, i in enumerate(sample_idx):
        k, lags_t, msd_t = per_track_msds[i]
        try:
            mask_t = (lags_t * dt > 0) & np.isfinite(msd_t) & (msd_t > 0)
            if mask_t.sum() > 0:
                xvals = lags_t[mask_t] * dt
                yvals = msd_t[mask_t]
                ax.loglog(xvals, yvals, color=cmap(rank % 20), alpha=0.25, linewidth=1.0)
        except Exception:
            pass

    # plot mean msd
    mask_mean = (lags * dt > 0) & np.isfinite(mean_msd) & (mean_msd > 0)
    if mask_mean.sum() > 0:
        x_mean = lags[mask_mean] * dt
        y_mean = mean_msd[mask_mean]
        ax.loglog(x_mean, y_mean, color='k', linewidth=2.2, label=f'mean MSD (α={fit["alpha"]:.3g} p={pval:.3g})' if fit else 'mean MSD')

    # normal diffusion reference
    first_pos = np.where(np.isfinite(mean_msd) & (mean_msd > 0))[0]
    if len(first_pos) > 0:
        t0_idx = first_pos[0]
        t0 = (lags[t0_idx] * dt) if len(lags) > t0_idx else dt
        D_ref = mean_msd[t0_idx] / (2.0 * 2.0 * t0) if t0 > 0 else None
        if D_ref is not None and np.isfinite(D_ref) and mask_mean.sum() > 0:
            tmin = max(np.min(x_mean), dt*1e-6)
            tmax = lags[-1] * dt
            if tmax > tmin:
                tfit_ref = np.logspace(np.log10(tmin), np.log10(tmax), 100)
                yref = 2.0 * 2.0 * D_ref * tfit_ref
                ax.loglog(tfit_ref, yref, color='gray', linestyle=':', linewidth=1.5, label='normal diffusion')

    if fit is not None and mask_mean.sum() > 0:
        tmin = max(np.min(x_mean), dt*1e-6)
        tmax = lags[-1] * dt
        if tmax > tmin:
            tfit = np.logspace(np.log10(tmin), np.log10(tmax), 100)
            yfit = fit['A'] * (tfit ** fit['alpha']) + fit['offset']
            ax.loglog(tfit, yfit, color='black', linestyle='--', linewidth=2.0, label=f"fit alpha={fit['alpha']:.3g} D={fit['D']:.3g} pval={pval:.3g}")

    ax.set_xscale('log')
    ax.set_yscale('log')
    ax.set_xlabel('lag time (s)')
    ax.set_ylabel('MSD (µm^2)')
    alpha_val = fit['alpha'] if (fit is not None and 'alpha' in fit) else np.nan
    pval_val = pval if np.isfinite(pval) else np.nan
    ax.set_title(f"MSD per-track: {csv_path.name} | alpha={alpha_val:.3g} pval={pval_val:.3g}")
    ax.legend()
    plt.tight_layout()
    out_file = file_out_dir / f"msd_{csv_path.stem}.png"
    fig.savefig(out_file, dpi=180)
    plt.close(fig)

    # per-track plots for extremes
    per_track_dir = file_out_dir / 'per_track_plots'
    low_dir = per_track_dir / 'lowest_pvals'
    high_dir = per_track_dir / 'highest_pvals'
    low_dir.mkdir(parents=True, exist_ok=True)
    high_dir.mkdir(parents=True, exist_ok=True)

    valid_stats = [s for s in per_track_stats if np.isfinite(s['pval'])]
    if valid_stats:
        lowest = sorted(valid_stats, key=lambda s: s['pval'])[:5]
        highest = sorted(valid_stats, key=lambda s: s['pval'], reverse=True)[:5]

        def _save_track_plot(stat, target_dir, tag):
            k = stat['track_id']
            lags_t = stat['lags']
            msd_t = stat['msd']
            per_fit = stat['fit']
            pval_t = stat['pval']
            fig_t, ax_t = plt.subplots(figsize=(6, 5))
            try:
                mask_pt = (lags_t * dt > 0) & np.isfinite(msd_t) & (msd_t > 0)
                if mask_pt.sum() > 0:
                    xvals = lags_t[mask_pt] * dt
                    yvals = msd_t[mask_pt]
                    ax_t.loglog(xvals, yvals, color='C0', alpha=0.8, linewidth=1.2, marker='o', markersize=3)
                else:
                    xvals = lags_t * dt
                    yvals = msd_t
                    ax_t.plot(xvals, yvals, color='C0', alpha=0.8, linewidth=1.2, marker='o', markersize=3)
            except Exception:
                ax_t.plot(lags_t * dt, msd_t, color='C0', alpha=0.8, linewidth=1.2, marker='o', markersize=3)
            if per_fit is not None:
                try:
                    tmin_pt = max(np.min(xvals[np.isfinite(xvals)]), dt*1e-6)
                    tmax_pt = (lags_t[-1] if len(lags_t)>0 else 1) * dt
                    if tmax_pt > tmin_pt:
                        tfit_pt = np.logspace(np.log10(tmin_pt), np.log10(tmax_pt), 50)
                        yfit_pt = per_fit['A'] * (tfit_pt ** per_fit['alpha']) + per_fit['offset']
                        ax_t.loglog(tfit_pt, yfit_pt, color='C1', linestyle='--', linewidth=1.6)
                except Exception:
                    pass
                title_fit = f"trk {k} | α={per_fit['alpha']:.3g} D={per_fit['D']:.3g} p={pval_t:.3g}"
            else:
                title_fit = f"trk {k} | no fit | p={pval_t:.3g}"
            ax_t.set_xlabel('lag time (s)')
            ax_t.set_ylabel('MSD (µm^2)')
            ax_t.set_xscale('log')
            ax_t.set_yscale('log')
            ax_t.set_title(title_fit)
            plt.tight_layout()
            fname = target_dir / f"trk_{str(k).replace(' ', '_')}_{tag}_p_{pval_t:.3g}.png"
            fig_t.savefig(fname, dpi=150)
            plt.close(fig_t)

        for s in lowest:
            _save_track_plot(s, low_dir, 'low')
        for s in highest:
            _save_track_plot(s, high_dir, 'high')

    return {'file': str(csv_path), 'n_tracks': ntracks, 'alpha': fit['alpha'] if fit else np.nan, 'D': fit['D'] if fit else np.nan, 'offset': fit['offset'] if fit else np.nan, 'r2': fit['r2'] if fit else np.nan, 'pval': float(fit['pval']) if (fit and np.isfinite(fit['pval'])) else np.nan}


def plot_msd_grid(csv_list, out_file: Path, dt=1.0, frac=0.5):
    """Draw a 5x5 grid of mean MSD curves with fitted power-law and normal diffusion line.
    Includes p-values from chi-squared fitting (via Scalings).
    
    Parameters
    ----------
    csv_list : list of Path
        List of CSV file paths (max 25; excess are ignored).
    out_file : Path
        Output path for the grid image.
    dt : float
        Time interval per frame (default 1/33.3 s).
    frac : float
        Fraction of trajectory to use for MSD computation.
    """
    n = len(csv_list)
    fig, axes = plt.subplots(5, 5, figsize=(20, 20))
    axes_flat = axes.flatten()
    for idx, ax in enumerate(axes_flat):
        if idx < n:
            csv = csv_list[idx]
            try:
                # reuse logic from plot_file_msds to compute mean msd and fit
                tracks_map = load_tracks_from_csv(csv)
                
                # compute per-track msds
                per_track_msds = []
                max_lag = 0
                for k, coords in tracks_map.items():
                    lags, msd_vals = compute_msd(coords, frac=frac)
                    per_track_msds.append((k, lags, msd_vals))
                    if len(msd_vals) > max_lag:
                        max_lag = len(msd_vals)
                if not per_track_msds:
                    ax.text(0.5, 0.5, 'no tracks', ha='center', va='center', 
                           transform=ax.transAxes)
                    ax.set_title(csv.name, fontsize=FONT_SIZES['annotation'])
                    continue
                # mean MSD
                msd_matrix = np.full((len(per_track_msds), max_lag), np.nan)
                for i, (_, lags, msd_vals) in enumerate(per_track_msds):
                    msd_matrix[i, :len(msd_vals)] = msd_vals
                mean_msd = np.nanmean(msd_matrix, axis=0)
                lags = np.arange(1, max_lag + 1)
                
                # Fit using chi-squared method (DeepSPT's Scalings)
                fit = fit_power_law(lags, mean_msd, dt=dt, dim=2)
                
                # Get p-value from chi-squared fit (or nan if fit failed)
                pval = fit['pval'] if (fit and 'pval' in fit) else np.nan
                
                # Normal diffusion line reference
                first_pos = np.where(np.isfinite(mean_msd) & (mean_msd > 0))[0]
                D_ref = None
                if len(first_pos) > 0:
                    t0_idx = first_pos[0]
                    t0 = (lags[t0_idx] * dt) if len(lags) > t0_idx else dt
                    if t0 > 0:
                        D_ref = mean_msd[t0_idx] / (2.0 * 2.0 * t0)
                
                # Plotting
                mask_plot = np.isfinite(mean_msd) & (mean_msd > 0)
                if mask_plot.sum() >= 2:
                    x_plot = np.concatenate(([0.0], lags[mask_plot] * dt))
                    y_plot = np.concatenate(([0.0], mean_msd[mask_plot]))
                    ax.plot(x_plot, y_plot, color='k', linewidth=1.5, label='mean MSD')
                
                # Normal diffusion reference line
                if D_ref is not None and np.isfinite(D_ref) and mask_plot.sum() >= 2:
                    tmax = lags[-1] * dt if len(lags) > 0 else 1.0
                    tfit_ref = np.linspace(0.0, tmax, 100)
                    yref = 2.0 * 2.0 * D_ref * tfit_ref
                    ax.plot(tfit_ref, yref, color='gray', linestyle=':', linewidth=1.0,
                           label='normal diffusion')
                
                # Power-law fit line
                if fit is not None and mask_plot.sum() >= 2:
                    tmax = lags[-1] * dt if len(lags) > 0 else 1.0
                    tfit = np.linspace(0.0, tmax, 100)
                    yfit = fit['A'] * (tfit ** fit['alpha']) + fit['offset']
                    ax.plot(tfit, yfit, color='blue', linestyle='--', linewidth=1.2,
                           label=f"fit (α={fit['alpha']:.2g})")
                    
                    # Build comprehensive title with p-value
                    pval_str = f"p={pval:.2g}" if np.isfinite(pval) else "p=NaN"
                    D_str = f"D={fit['D']:.2g}" if np.isfinite(fit['D']) else "D=NaN"
                    offset_str = f"σ={fit['offset']:.2g}" if np.isfinite(fit['offset']) else "σ=NaN"
                    title_fit = f"{csv.name}\nα={fit['alpha']:.2g} {D_str}\n{pval_str} {offset_str}"
                else:
                    # Fit failed, still show p-value if available
                    pval_str = f"p={pval:.2g}" if np.isfinite(pval) else "p=NaN"
                    title_fit = f"{csv.name}\n(no fit) {pval_str}"
                
                ax.set_title(title_fit, fontsize=FONT_SIZES['annotation'])
                ax.set_xscale('linear')
                ax.set_yscale('linear')
                ax.set_xlabel('time (s)', fontsize=FONT_SIZES['annotation'])
                ax.set_ylabel('MSD (µm²)', fontsize=FONT_SIZES['annotation'])
                ax.tick_params(labelsize=6)
                
            except Exception as e:
                ax.text(0.5, 0.5, f'Error:\n{str(e)[:30]}', ha='center', va='center',
                       transform=ax.transAxes, fontsize=FONT_SIZES['annotation'])
                ax.set_title(csv.name if idx < len(csv_list) else '', fontsize=FONT_SIZES['annotation'])
        else:
            ax.axis('off')
    
    plt.tight_layout()
    fig.savefig(out_file, dpi=150, bbox_inches='tight')
    plt.close(fig)


def compute_mean_msd_for_csv(csv_path: Path, frac=0.5):
    """Return (lags, mean_msd) for a single csv by averaging per-track MSDs."""
    tracks_map = load_tracks_from_csv(csv_path)
    
    per_track_msds = []
    max_lag = 0
    for k, coords in tracks_map.items():
        lags, msd_vals = compute_msd(coords, frac=frac)
        per_track_msds.append((k, lags, msd_vals))
        if len(msd_vals) > max_lag:
            max_lag = len(msd_vals)
    if not per_track_msds:
        return None, None
    msd_matrix = np.full((len(per_track_msds), max_lag), np.nan)
    for i, (_, lags, msd_vals) in enumerate(per_track_msds):
        msd_matrix[i, :len(msd_vals)] = msd_vals
    mean_msd = np.nanmean(msd_matrix, axis=0)
    lags = np.arange(1, max_lag + 1)
    return lags, mean_msd


def plot_group_averaged_msds(csv_list_h, csv_list_o, out_file: Path, dt=1.0, frac=0.5):
    """Average MSDs across each group's files (per-file mean first), fit power-law and plot both with p-values.
    Shows which curve is which and annotates p-values.
    """
    # compute per-file mean MSDs and then average across files by interpolating to common lag grid
    def _collect_group_mean(csv_list):
        group_means = []
        max_len = 0
        for csv in csv_list:
            lags, mean_msd = compute_mean_msd_for_csv(csv, frac=frac)
            if lags is None:
                continue
            group_means.append((lags, mean_msd))
            if len(mean_msd) > max_len:
                max_len = len(mean_msd)
        if not group_means:
            return None, None
        # align on integer lag indices 1..max_len
        common_lags = np.arange(1, max_len + 1)
        mat = np.full((len(group_means), len(common_lags)), np.nan)
        for i, (lags, msd) in enumerate(group_means):
            mat[i, :len(msd)] = msd
        mean_across_files = np.nanmean(mat, axis=0)
        return common_lags, mean_across_files

    lags_h, mean_h = _collect_group_mean(csv_list_h)
    lags_o, mean_o = _collect_group_mean(csv_list_o)

    fig, ax = plt.subplots(figsize=(8, 6))
    plotted = False
    if lags_h is not None:
        mask_h = (lags_h * dt > 0) & np.isfinite(mean_h) & (mean_h > 0)
        if mask_h.sum() > 0:
            xh = lags_h[mask_h] * dt
            yh = mean_h[mask_h]
            ax.loglog(xh, yh, color='green', label='healthy (avg of files)')
            fit_h = fit_power_law(lags_h, mean_h, dt=dt, dim=2)
            pval_h = np.nan
            try:
                if mask_h.sum() >= 3:
                    lr = linregress(np.log(xh), np.log(yh))
                    pval_h = float(lr.pvalue)
            except Exception:
                pval_h = np.nan
            if fit_h is not None and mask_h.sum() > 0:
                tmin = np.min(xh)
                tmax = np.max(xh)
                if tmax > tmin:
                    tfit = np.logspace(np.log10(tmin), np.log10(tmax), 100)
                    yfit = fit_h['A'] * (tfit ** fit_h['alpha']) + fit_h['offset']
                    ax.loglog(tfit, yfit, color='darkgreen', linestyle='--', label=f"healthy fit (α={fit_h['alpha']:.3g}, p={fit_h['pval']:.3g})")
            plotted = True
    if lags_o is not None:
        mask_o = (lags_o * dt > 0) & np.isfinite(mean_o) & (mean_o > 0)
        if mask_o.sum() > 0:
            xo = lags_o[mask_o] * dt
            yo = mean_o[mask_o]
            ax.loglog(xo, yo, color='red', label='other (avg of files)')
            fit_o = fit_power_law(lags_o, mean_o, dt=dt, dim=2)
            pval_o = np.nan
            try:
                if mask_o.sum() >= 3:
                    lr = linregress(np.log(xo), np.log(yo))
                    pval_o = float(lr.pvalue)
            except Exception:
                pval_o = np.nan
            if fit_o is not None and mask_o.sum() > 0:
                tmin = np.min(xo)
                tmax = np.max(xo)
                if tmax > tmin:
                    tfit = np.logspace(np.log10(tmin), np.log10(tmax), 100)
                    yfit = fit_o['A'] * (tfit ** fit_o['alpha']) + fit_o['offset']
                    ax.loglog(tfit, yfit, color='darkred', linestyle='--', label=f"other fit (α={fit_o['alpha']:.3g}, p={fit_o['pval']:.3g})")
            plotted = True

    if not plotted:
        ax.text(0.5, 0.5, 'no data', ha='center')
    else:
        ax.set_xscale('log')
        ax.set_yscale('log')
        ax.set_xlabel('lag time (s)')
        ax.set_ylabel('MSD (µm^2)')
        ax.set_title('Group-averaged MSDs and fits (mean over files)')
        ax.legend()
    plt.tight_layout()
    fig.savefig(out_file, dpi=180)
    plt.close(fig)


def main():
    # Hard-coded base options (no argparse) for simpler interactive debugging
    DATA_FOLDER = Path(r"BASE_DATA_PATH")
    PATTERN = r"Patient 2A/**/*_split.csv"
    OUT_BASE = Path(r"C:/Users/20203080/OneDrive - TU Eindhoven/Documents/Uni/Thesis/Results/msd_plots")
    N_PER_GROUP = 25
    DT = 1.0 / 33.3
    FRAC = 0.5
    DRY_RUN = False

    data_folder = Path(DATA_FOLDER)
    out_base = Path(OUT_BASE)
    out_base.mkdir(parents=True, exist_ok=True)

    # find CSVs using pattern similar to show_tracks_by_pval
    csvs = sorted(data_folder.glob(PATTERN))
    if not csvs:
        print(f"No CSVs found using pattern {PATTERN} under {data_folder}")
        return

    # restrict to channel 'FLT' only (keep paths that contain '/FLT/' segment)
    csvs = [p for p in csvs if '/FLT/' in str(p).replace('\\', '/')]
    if not csvs:
        print(f"No FLT CSVs found under {data_folder} using pattern {PATTERN}")
        return

    # classify healthy vs other by filename
    healthy = [p for p in csvs if 'healthy' in p.name.lower()]
    other = [p for p in csvs if p not in healthy]

    # sample up to N_PER_GROUP
    rng = np.random.RandomState(42)
    def _sample(lst, n):
        if not lst:
            return []
        k = min(n, len(lst))
        if k == len(lst):
            return list(lst)
        idx = rng.choice(len(lst), size=k, replace=False)
        return [lst[i] for i in idx]
    sampled_h = _sample(healthy, N_PER_GROUP)
    sampled_o = _sample(other, N_PER_GROUP)

    print(f"Found {len(healthy)} healthy files and {len(other)} other files.")
    print(f"Sampling {len(sampled_h)} healthy and {len(sampled_o)} other files.")

    if DRY_RUN:
        print("Dry run: listing sampled files")
        print("Healthy:")
        for p in sampled_h:
            print("  ", p)
        print("Other:")
        for p in sampled_o:
            print("  ", p)
        return

    # Process each sampled file and save per-file plots
    print(f"\nProcessing individual files (dt={DT:.6f}s, frac={FRAC})...")
    fits = []
    failed = []
    for i, csv in enumerate(sampled_h + sampled_o):
        try:
            out_dir = out_base / csv.parent.name
            res = plot_file_msds(csv, out_dir, dt=DT, frac=FRAC)
            if res:
                fits.append(res)
                status = "✓"
            else:
                failed.append((str(csv), "No result"))
                status = "✗"
            print(f"  [{i+1}/{len(sampled_h)+len(sampled_o)}] {status} {csv.name}")
        except Exception as e:
            print(f"  [{i+1}/{len(sampled_h)+len(sampled_o)}] ✗ {csv.name}: {str(e)[:60]}")
            failed.append((str(csv), str(e)))

    # save summary CSV
    if fits:
        df_summary = pd.DataFrame(fits)
        summary_path = out_base / 'msd_fits_summary.csv'
        df_summary.to_csv(summary_path, index=False)
        print(f"\n✓ Saved summary CSV with {len(fits)} files to {summary_path}")
        print(f"  Columns: {', '.join(df_summary.columns)}")
    
    if failed:
        print(f"\n⚠ {len(failed)} files failed:")
        for path, error in failed[:5]:
            print(f"    {Path(path).name}: {error[:40]}")
        if len(failed) > 5:
            print(f"    ... and {len(failed)-5} more")

    # Create grid plots
    print(f"\nCreating grid plots...")
    try:
        if len(sampled_h) > 0:
            grid_h = out_base / 'msd_grid_healthy.png'
            plot_msd_grid(sampled_h, grid_h, dt=DT, frac=FRAC)
            print(f"✓ Healthy grid: {grid_h}")
    except Exception as e:
        print(f"✗ Failed to create healthy grid: {str(e)[:60]}")
    
    try:
        if len(sampled_o) > 0:
            grid_o = out_base / 'msd_grid_other.png'
            plot_msd_grid(sampled_o, grid_o, dt=DT, frac=FRAC)
            print(f"✓ Other grid: {grid_o}")
    except Exception as e:
        print(f"✗ Failed to create other grid: {str(e)[:60]}")

    # Combined overlay of fitted curves per group
    print(f"\nCreating overlay plot...")
    try:
        fig, ax = plt.subplots(figsize=(12, 10))
        # collect diffusion constants to draw a normal-diffusion reference line
        Ds = []
        # Plot healthy fits in green (linear t sampling)
        for csv in sampled_h:
            try:
                # load summary fit if available
                name = str(csv)
                row = next((r for r in fits if r['file'] == name), None)
                if row is None:
                    continue
                alpha = row['alpha']
                D = row['D']
                if not (np.isfinite(alpha) and np.isfinite(D)):
                    continue
                A = 2 * 2 * D  # A = 2*dim*D with dim=2
                Ds.append(D)
                # use a fixed tmax (20 frames) to create a comparable overlay across files
                tmax = DT * 20
                tfit = np.linspace(0.0, tmax, 100)
                yfit = A * (tfit ** alpha)
                ax.plot(tfit, yfit, color='green', alpha=0.3, linewidth=1.5)
            except Exception:
                continue
        
        # Plot other fits in red
        for csv in sampled_o:
            try:
                name = str(csv)
                row = next((r for r in fits if r['file'] == name), None)
                if row is None:
                    continue
                alpha = row['alpha']
                D = row['D']
                if not (np.isfinite(alpha) and np.isfinite(D)):
                    continue
                A = 2 * 2 * D
                Ds.append(D)
                tmax = DT * 20
                tfit = np.linspace(0.0, tmax, 100)
                yfit = A * (tfit ** alpha)
                ax.plot(tfit, yfit, color='red', alpha=0.3, linewidth=1.5)
            except Exception:
                continue
        
        ax.set_xscale('linear')
        ax.set_yscale('linear')
        ax.set_xlabel('lag time (s)', fontsize=FONT_SIZES['label'])
        ax.set_ylabel('MSD (µm²)', fontsize=FONT_SIZES['label'])
        ax.set_title('Fitted MSD curves: healthy (green) vs other (red)', fontsize=FONT_SIZES['subtitle'])
        
        # normal diffusion reference using average D across all files
        if Ds:
            Dmean = np.nanmean(Ds)
            tline = np.linspace(0.0, DT * 20, 100)
            yline = 2.0 * 2.0 * Dmean * tline
            ax.plot(tline, yline, color='gray', linestyle=':', linewidth=2.0, 
                   label=f'normal diffusion (D={Dmean:.3g})')
            ax.legend(fontsize=FONT_SIZES['label'])
        
        plt.tight_layout()
        overlay_path = out_base / 'msd_fits_overlay.png'
        fig.savefig(overlay_path, dpi=180, bbox_inches='tight')
        plt.close(fig)
        print(f"✓ Overlay plot: {overlay_path}")
    except Exception as e:
        print(f"✗ Failed to create overlay plot: {str(e)[:60]}")

    # Also create group-averaged MSD plots (average across the sampled files per group)
    print(f"\nCreating group-averaged plot...")
    try:
        group_avg_path = out_base / 'msd_group_averages.png'
        plot_group_averaged_msds(sampled_h, sampled_o, group_avg_path, dt=DT, frac=FRAC)
        print(f"✓ Group averages: {group_avg_path}")
    except Exception as e:
        print(f"✗ Failed to create group-averaged MSD plot: {str(e)[:60]}")
    
    print(f"\n✓ All done! Results saved to {out_base}")


if __name__ == "__main__":
    main()

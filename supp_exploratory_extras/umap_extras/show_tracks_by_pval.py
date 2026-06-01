"""
Plot raw tracks grouped by pval values (or other pval-derived metrics).

The script finds raw ROI CSV files, maps them to the predictions/fingerprints
folder using the same path layout as `generate_roi62_plots.py`, loads a
fingerprints table (if present), bins tracks by the chosen pval metric and
plots a small sample of raw tracks per bin.

Usage (example):
    python show_tracks_by_pval.py --data-folder "BASE_DATA_PATH" \
        --pred-base "C:/.../Results/Leukemia_split" --metric pval_mean

The script is defensive: if fingerprint files are missing it will attempt
to load available prediction files and fall back to simple proxies.
"""

from pathlib import Path
import pickle
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from utils import setup_plot_style
setup_plot_style('paper')
import os
import warnings
from scipy import stats
import seaborn as sns
import re
from thesis.utils.visualization import setup_plot_style, FONT_SIZES

# Toggle: if True, normalize patient folders to 'Patient <num>' and set patient_num;
# if False, keep the full folder name (e.g. 'Patient 2A') and do not group A/H together.
NORMALIZE_PATIENT_NUM = False

def find_prediction_folder_for_csv(csv_path: Path, pred_base: Path):
    """Map a raw ROI CSV path to the predictions/fingerprints folder.

    This mirrors the logic in generate_roi62_plots.py: given a raw CSV like
    .../Leukemia/Patient 3B/FLT/ROIspotsred_62_split.csv it will return
    pred_base / FLT / Patient 3B / ROIspotsred_62_split
    """
    raw_path_str = str(csv_path).replace("\\", "/")
    parts = raw_path_str.split("/")
    leukemia_idx = next((i for i, p in enumerate(parts) if "Leukemia" in p), -1)
    if leukemia_idx < 0 or leukemia_idx + 2 >= len(parts):
        return None
    patient_name = parts[leukemia_idx + 1]
    channel = parts[leukemia_idx + 2]
    roi_file_name = parts[-1]
    roi_folder_name = roi_file_name.replace('.csv', '')
    # If the ROI filename or path indicates a Healthy sample (filename contains
    # 'Healthy' or similar), map predictions to the corresponding patient H
    # folder. Example: raw path Patient 2A + ROIspotsred_Healthy ->
    # predictions under Patient 2H.
    is_healthy = 'healthy' in roi_file_name.lower() or 'healthy' in str(csv_path).lower()
    if is_healthy:
        # Try to extract numeric patient id and construct Patient <num>H
        m = re.search(r'(?i)(?:patient[\s_-]*)([0-9]+)', patient_name)
        if m:
            patient_num = m.group(1)
            patient_name = f'Patient {patient_num}H'
        else:
            # fallback: if folder ends with a letter (e.g. 'Patient 2A'), replace it
            m2 = re.match(r'(?i)(.*?)([0-9]+)([A-Za-z])?$', patient_name)
            if m2:
                base = m2.group(1) or 'Patient '
                num = m2.group(2)
                patient_name = f'{base.strip()} {num}H'

    pred_folder = pred_base / channel / patient_name / roi_folder_name
    return pred_folder


def reconstruct_raw_csv_from_fp(fp_csv_path: Path, data_base: Path):
    """Given a fingerprint/prediction CSV path (or filename), try to find the
    original raw ROI CSV under `data_base`.

    Strategy:
    - Prefer exact filename matches (same basename) under `data_base`.
    - If multiple matches, prefer one whose path also contains the same channel
      folder name as the fingerprint path's parent (if available) and which
      contains the same patient number.
    - If no exact basename match is found, try relaxed matching by removing
      any leading patient token from the filename and searching again.

    Returns Path or None.
    """
    if fp_csv_path is None:
        return None
    data_base = Path(data_base)
    fname = fp_csv_path.name

    # helper to extract channel and patient num from fp path
    def _extract_meta(p: Path):
        parts = str(p).replace('\\', '/').split('/')
        channel = None
        patient_num = None
        # Attempt to infer a sensible "channel" or experiment token.
        # For legacy 'Leukemia' layout channel is often the folder after the dataset root.
        # For Cetuximab experiments the layout is like:
        #   .../DeepSPT_Results/Cetuximab_EGF_Experiments/A431/<experiment_folder>/...
        # so prefer the token after any '*_Experiments' folder if present.
        ds_idx = next((i for i, t in enumerate(parts) if t.lower().endswith('_experiments') or 'deepSPT_results'.lower() in t.lower()), -1)
        if ds_idx >= 0 and ds_idx + 1 < len(parts):
            channel = parts[ds_idx + 1]
        elif len(parts) >= 2:
            # fallback to parent folder name
            channel = parts[-2]

        # Try to extract a simple experiment/patient identifier: prefer known cell-line-like tokens
        tokens = re.split(r'[\\/\s_\-]+', str(p))
        for t in tokens:
            # common cell-line/experiment tokens: A431, HCC827, NCIH1975, etc. (alphanumeric, uppercase-heavy)
            if re.match(r'^[A-Z0-9]{2,8}$', t):
                patient_num = t
                break
        # fallback: look for numeric 'Patient <num>' tokens as before
        if patient_num is None:
            m = re.search(r'(?i)patient[\s_-]*([0-9]+)', str(p))
            if m:
                patient_num = m.group(1)
        return channel, patient_num

    channel, patient_num = _extract_meta(fp_csv_path)

    # 1) exact basename search
    matches = list(data_base.rglob(fname))
    if matches:
        if len(matches) == 1:
            return matches[0]
        # pick best match using heuristics
        for m in matches:
            mp = str(m).replace('\\', '/')
            if channel and f'/{channel}/' in mp:
                if patient_num and re.search(rf'patient[\s_-]*{patient_num}', mp, re.I):
                    return m
        # fallback: return first
        return matches[0]

    # 2) relaxed: try searching for files with same stem (ignore patient folder differences)
    stem = fp_csv_path.stem
    # Derive a core name: strip common fingerprint suffixes like '_all_tracks_features', '_all_tracks', '_features', etc.
    core = re.sub(r'(?i)(_all_tracks_features|_all_tracks|_all|_features)$', '', stem)
    # Also consider the parent folder name (many fingerprints are stored under a folder named after the ROI)
    parent_name = fp_csv_path.parent.name if fp_csv_path.parent is not None else ''

    candidate_matches = []
    # Try fast glob for core.csv and parent_name.csv
    search_names = set()
    if core:
        search_names.add(core + '.csv')
    if parent_name:
        search_names.add(parent_name + '.csv')

    if search_names:
        for name in search_names:
            for p in data_base.rglob(name):
                candidate_matches.append(p)

    # If still nothing, fall back to scanning for any CSV whose stem contains the core token
    if not candidate_matches and core:
        for p in data_base.rglob('*.csv'):
            if core.lower() in p.stem.lower():
                candidate_matches.append(p)

    if candidate_matches:
        # unique
        if len(candidate_matches) == 1:
            return candidate_matches[0]
        # prefer same channel / patient-like token in path
        for m in candidate_matches:
            mp = str(m).replace('\\', '/')
            if channel and f'/{channel}/' in mp:
                if patient_num and re.search(rf'{re.escape(patient_num)}', mp, re.I):
                    return m
                # match channel is already good enough
                return m
        # fallback: return first candidate
        return candidate_matches[0]

    # nothing found
    return None


def load_fingerprints_from_folder(folder: Path):
    """Attempt to load a fingerprints table from a folder.

    Checks for common filenames: fingerprints.csv, fingerprints.pkl,
    fingerprints.parquet. If none found, returns None.
    """
    if folder is None or not folder.exists():
        return None
    candidates = [
        folder / 'fingerprints.csv',
        folder / 'fingerprints.pkl',
        folder / 'fingerprints.parquet',
        folder / 'features.csv',
    ]
    for p in candidates:
        if p.exists():
            try:
                if p.suffix == '.csv':
                    return pd.read_csv(p)
                elif p.suffix == '.pkl':
                    with open(p, 'rb') as f:
                        return pickle.load(f)
                elif p.suffix == '.parquet':
                    return pd.read_parquet(p)
            except Exception as e:
                warnings.warn(f"Could not load fingerprints from {p}: {e}")
                continue

    # Try to load ensemble_pred.pkl as fallback (contains predictions but may
    # give an ordering that corresponds to track indices). Not a perfect
    # substitute for fingerprint pval but useful as fallback.
    ensemble_pkl = folder / 'ensemble_pred.pkl'
    if ensemble_pkl.exists():
        try:
            with open(ensemble_pkl, 'rb') as f:
                ensemble = pickle.load(f)
            # Construct a minimal dataframe with an index mapping to tracks
            df = pd.DataFrame({'ensemble_pred': ensemble})
            return df
        except Exception:
            pass

    return None


def guess_metric_column(df: pd.DataFrame, requested: str):
    """Return the column name to use for the pval-like metric.

    Tries the requested name, then common alternatives.
    """
    if df is None:
        return None
    candidates = [requested, 'pval_mean', 'pval_median', 'pval_std', 'pval']
    for c in candidates:
        if c in df.columns:
            return c
    # If ensemble_pred exists, use a proxy (length of prediction array)
    if 'ensemble_pred' in df.columns:
        return 'ensemble_pred'
    return None


def read_raw_tracks_from_csv(csv_file: Path):
    """Read raw CSV and return a mapping track_id -> coords (Nx2 numpy arrays).

    Supports common column patterns used in the project.
    """
    df = pd.read_csv(csv_file)

    # Identify track id column (try several common names)
    potential_track_cols = ['Track ID', 'track_id', 'particle', 'particle_id', 'cell_id', 'id', 'track']
    track_col = next((c for c in potential_track_cols if c in df.columns), None)
    if track_col is None:
        # fallback: use first column
        track_col = df.columns[0]

    # Identify X/Y columns flexibly
    def _find_coord_cols(columns):
        # common exact names first
        exact_x = ['x (nm)', 'x (um)', 'x (µm)', 'x_nm', 'x_um', 'x', 'X (nm)', 'X (um)', 'X', 'posx', 'center_x']
        exact_y = ['y (nm)', 'y (um)', 'y (µm)', 'y_nm', 'y_um', 'y', 'Y (nm)', 'Y (um)', 'Y', 'posy', 'center_y']
        cols_lower = {c: c.lower() for c in columns}
        for ex in exact_x:
            if ex in columns:
                # match exact
                xcand = ex
                # find corresponding y by index proximity or same suffix
                for ey in exact_y:
                    if ey in columns:
                        return xcand, ey
        # relaxed search: find any column name that contains 'x' and not noise
        bad = ['std', 'mean', 'median', 'count', 'per', 'ratio']
        xcols = [c for c in columns if ('x' in c.lower() or 'posx' in c.lower()) and not any(b in c.lower() for b in bad)]
        ycols = [c for c in columns if ('y' in c.lower() or 'posy' in c.lower()) and not any(b in c.lower() for b in bad)]
        if xcols and ycols:
            # pick the first sensible pair
            return xcols[0], ycols[0]
        return None, None

    xcol, ycol = _find_coord_cols(list(df.columns))
    if xcol is None or ycol is None:
        raise ValueError(f"Could not find X/Y columns in {csv_file}; available columns: {list(df.columns)}")

    # Determine scale: if the column name indicates nm or numeric values look large, convert nm->µm
    def _guess_scale(series, colname):
        lname = colname.lower()
        if 'nm' in lname:
            return lambda a: a / 1000.0
        if 'um' in lname or 'µm' in lname:
            return lambda a: a
        # heuristic based on magnitude
        try:
            vals = pd.to_numeric(series.dropna().sample(min(50, len(series.dropna()))), errors='coerce')
            if vals.abs().mean() > 1000:
                return lambda a: a / 1000.0
        except Exception:
            pass
        return lambda a: a

    coords_scale = _guess_scale(df[xcol], xcol)

    tracks = {}
    for tid, g in df.groupby(track_col):
        try:
            x = coords_scale(pd.to_numeric(g[xcol], errors='coerce').values.astype(float))
            y = coords_scale(pd.to_numeric(g[ycol], errors='coerce').values.astype(float))
        except Exception:
            continue
        coords = np.column_stack([x, y])
        if coords.shape[0] < 2:
            continue
        # store under multiple key forms to make lookup resilient
        try:
            tid_int = int(tid)
        except Exception:
            tid_int = None
        tracks_key = {}
        # primary key: original value
        tracks[str(tid)] = coords
        if tid_int is not None:
            tracks[tid_int] = coords
    return tracks


def plot_tracks_sample(tracks_map, selected_track_ids, title, out_path: Path):
    fig, ax = plt.subplots(figsize=(6, 6))
    for tid in selected_track_ids:
        coords = tracks_map.get(tid)
        if coords is None:
            continue
        ax.plot(coords[:, 0], coords[:, 1], linewidth=1.8, alpha=0.9)
    ax.set_title(title)
    ax.set_aspect('equal', 'box')
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(out_path, dpi=200, bbox_inches='tight')
    plt.close()


def plot_one_track_per_bin_subplot(tracks_map, df_metric, metric_col, out_path: Path, max_panels: int = 4):
    """Create a 2x2 subplot with one sample track from each of up to `max_panels` bins.

    df_metric must contain columns ['track_id', metric_col, 'bin'] as created earlier.
    """
    # choose up to max_panels unique bins in sorted order
    bins = sorted(df_metric['bin'].unique())[:max_panels]
    n = len(bins)
    if n == 0:
        return

    # prepare subplot layout (2x2)
    ncols = 2
    nrows = (n + 1) // 2
    fig, axes = plt.subplots(nrows=nrows, ncols=ncols, figsize=(6 * ncols, 6 * nrows))
    axes = np.array(axes).reshape(-1)

    for ax_idx, b in enumerate(bins):
        ax = axes[ax_idx]
        subset = df_metric[df_metric['bin'] == b]
        if subset.empty:
            ax.set_visible(False)
            continue
        # pick the median track id in this bin as representative
        selected_tid = int(subset['track_id'].iloc[len(subset) // 2])
        coords = tracks_map.get(selected_tid)
        if coords is None:
            ax.set_visible(False)
            continue
        ax.plot(coords[:, 0], coords[:, 1], linewidth=2.2)
        ax.set_title(f'Bin {b} | {metric_col} ~ {subset[metric_col].median():.3g}')
        ax.set_aspect('equal', adjustable='box')
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_visible(False)

    # hide any unused axes
    for i in range(len(bins), len(axes)):
        axes[i].set_visible(False)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.suptitle(f'Sample tracks per bin - {metric_col}', fontsize=FONT_SIZES['annotation'])
    plt.tight_layout()
    plt.savefig(out_path, dpi=180, bbox_inches='tight')
    plt.close()


def process_one_csv(csv_file: Path, pred_base: Path, metric: str, quantiles, n_per_bin: int, out_base: Path):
    print(f"Processing: {csv_file}")
    pred_folder = find_prediction_folder_for_csv(csv_file, pred_base)
    if pred_folder is None:
        print("  ✗ Could not map to prediction folder, skipping")
        return

    df_fp = load_fingerprints_from_folder(pred_folder)
    # If no fingerprint table found in predictions folder, try to load
    # per-track features from the ROI folder derived from the raw csv path.
    if df_fp is None:
        # Prefer finding the per-track features in the predictions/fingerprint folder
        if pred_folder is not None and pred_folder.exists():
            # explicit filename pattern: <roi_folder>_all_tracks_features.csv
            explicit = pred_folder / f"{csv_file.stem}_all_tracks_features.csv"
            if explicit.exists():
                try:
                    df_fp = pd.read_csv(explicit)
                    print(f"  ✓ Loaded per-track features from {explicit}")
                except Exception as e:
                    print(f"  ✗ Failed to load per-track features from {explicit}: {e}")
            else:
                feats = list(pred_folder.glob('*_all_tracks_features.csv'))
                if feats:
                    try:
                        df_fp = pd.read_csv(feats[0])
                        print(f"  ✓ Loaded per-track features from {feats[0]}")
                    except Exception as e:
                        print(f"  ✗ Failed to load per-track features from {feats[0]}: {e}")

        # Fallback: try ROI folder adjacent to raw CSV (older layout)
        if df_fp is None:
            roi_folder_candidate = csv_file.parent / csv_file.stem
            if roi_folder_candidate.exists() and roi_folder_candidate.is_dir():
                # look for per-track features file
                feats = list(roi_folder_candidate.glob('*_all_tracks_features.csv'))
                if not feats:
                    feats = list(roi_folder_candidate.glob('*.csv'))
                if feats:
                    try:
                        df_fp = pd.read_csv(feats[0])
                        print(f"  ✓ Loaded per-track features from {feats[0]}")
                    except Exception as e:
                        print(f"  ✗ Failed to load per-track features from {feats[0]}: {e}")

    metric_col = guess_metric_column(df_fp, metric)
    if metric_col is None:
        print(f"  ✗ No metric column found in fingerprints at {pred_folder}, skipping")
        return

    print(f"  ✓ Using metric column: {metric_col}")

    # read raw tracks
    try:
        tracks_map = read_raw_tracks_from_csv(csv_file)
    except Exception as e:
        print(f"  ✗ Could not read raw tracks: {e}")
        return

    # Create metric series aligned to positional track index if needed
    if metric_col == 'ensemble_pred':
        # ensemble_pred may contain a sequence per track (list/array) or a scalar per-row.
        # Prefer alignment by explicit 'track_id' column if present in df_fp. Otherwise,
        # align positionally up to the minimum available length to avoid mismatches.

        def _metric_from_cell(x):
            # avoid treating strings as sequences
            if isinstance(x, (str, bytes)):
                try:
                    return float(x)
                except Exception:
                    return np.nan
            # sequence-like (list, ndarray, Series)
            if hasattr(x, '__len__') and not isinstance(x, (str, bytes)):
                try:
                    return len(x)
                except Exception:
                    pass
            # fallback: try cast to float
            try:
                return float(x)
            except Exception:
                return np.nan

        metric_series = df_fp['ensemble_pred'].apply(_metric_from_cell)

        if 'track_id' in df_fp.columns:
            # Align by provided track_id values
            df_metric = df_fp[['track_id']].copy()
            df_metric[metric_col] = metric_series.values
            df_metric = df_metric.dropna(subset=[metric_col]).reset_index(drop=True)
        else:
            # Positional alignment: truncate to minimum length
            # sort keys by string form to avoid Python 3 comparing int and str
            available_ids = sorted(list(tracks_map.keys()), key=lambda k: str(k))
            n = min(len(available_ids), len(metric_series))
            if n == 0:
                print(f"  ✗ No available track ids or metric values to align for {csv_file}")
                return
            df_metric = pd.DataFrame({'track_id': available_ids[:n]})
            df_metric[metric_col] = metric_series.values[:n]
    else:
        # Try to get 'track_id' column from fingerprints
        if 'track_id' in df_fp.columns:
            df_metric = df_fp[['track_id', metric_col]].dropna()
        else:
            # If no track_id column, assume positional alignment with sorted track ids
            # sort keys by string form to avoid Python 3 comparing int and str
            available_ids = sorted(list(tracks_map.keys()), key=lambda k: str(k))
            vals = df_fp[metric_col].values
            n = min(len(vals), len(available_ids))
            df_metric = pd.DataFrame({'track_id': available_ids[:n], metric_col: vals[:n]})
    
    # Add file path for later retrieval
    df_metric['file_path'] = str(csv_file)

    # Attach patient and patient_type derived from the CSV path so aggregation works
    def extract_patient_info(path: Path):
        """Extract normalized patient label, patient type, and patient number from a path.

        This is more permissive than before: it accepts optional separators between the
        number and suffix (e.g. 'Patient 2 H', 'Patient_2-H', 'Patient2H', or
        'Patient 2H Filtered'). Returns (patient_label, patient_type, patient_num).
        """
        s = str(path).replace('\\', '/')
        # permissive pattern: allow optional separators between 'Patient', number and suffix
        m = re.search(r'(?i)\bpatient[\s_-]*([0-9]+)[\s_-]*([A-Za-z])?\b', s)
        if m:
            num = m.group(1)
            suf = m.group(2).upper() if m.group(2) else ''
            # If the filename/path mentions 'healthy', prefer that designation
            if 'healthy' in s.lower():
                suf = 'H'
            patient_label = f'Patient {num}'
            patient_type = suf
            return patient_label, patient_type, num

        # If the direct pattern didn't match, try scanning for patterns like '2H', '2 H', or '2_H' anywhere
        parts = re.split(r'[\\/\s_\-]+', s)
        for i, part in enumerate(parts):
            # match tokens like '2H' or '2'
            m2 = re.match(r'^([0-9]+)([A-Za-z]?)$', part)
            if m2:
                num = m2.group(1)
                suf = m2.group(2).upper() if m2.group(2) else ''
                # if suffix missing, look ahead for a single-letter token (A/H) or 'healthy'
                if not suf and i + 1 < len(parts):
                    nxt = parts[i+1]
                    if re.fullmatch(r'[AaHh]', nxt):
                        suf = nxt.upper()
                    elif nxt.lower().startswith('healthy'):
                        suf = 'H'
                return f'Patient {num}', suf, num

        return 'Unknown', '', 'Unknown'

    try:
        patient_name, patient_type, patient_num = extract_patient_info(csv_file)
        # also get the original patient folder segment in case user wants raw folder names
        raw = str(csv_file).replace('\\', '/')
        parts = raw.split('/')
        leukemia_idx = next((i for i, p in enumerate(parts) if 'Leukemia' in p), -1)
        original_patient_folder = parts[leukemia_idx + 1] if leukemia_idx >= 0 and leukemia_idx + 1 < len(parts) else patient_name

        if 'patient' not in df_metric.columns:
            if NORMALIZE_PATIENT_NUM:
                df_metric['patient'] = patient_name
            else:
                df_metric['patient'] = original_patient_folder
        if 'patient_type' not in df_metric.columns:
            df_metric['patient_type'] = patient_type
        if 'patient_num' not in df_metric.columns:
            df_metric['patient_num'] = patient_num
    except Exception:
        # ensure columns exist even on failure
        if 'patient' not in df_metric.columns:
            df_metric['patient'] = 'Unknown'
        if 'patient_type' not in df_metric.columns:
            df_metric['patient_type'] = ''
        if 'patient_num' not in df_metric.columns:
            df_metric['patient_num'] = 'Unknown'

    # Bin by quantiles
    vals = df_metric[metric_col].values.astype(float)
    bins = np.quantile(vals, quantiles)
    # Ensure unique bin edges
    bins = np.unique(bins)
    if len(bins) < 2:
        print("  ✗ Metric has insufficient variation to bin, skipping")
        return

    df_metric['bin'] = np.digitize(df_metric[metric_col].values, bins, right=False)

    # For each bin, select up to n_per_bin tracks and plot them as a grid
    for b in sorted(df_metric['bin'].unique()):
        subset = df_metric[df_metric['bin'] == b]
        if subset.empty:
            continue
        selected = subset['track_id'].tolist()[:n_per_bin]
        bin_min = subset[metric_col].min()
        bin_max = subset[metric_col].max()
        title = f"{csv_file.name} | {metric_col} bin {b} [{bin_min:.3g}..{bin_max:.3g}] ({len(subset)} tracks)"
        out_dir = out_base / csv_file.parent.name / csv_file.stem
        out_file = out_dir / f"tracks_{metric_col}_bin{b}_grid.png"
        try:
            # choose a grid with up to 5 columns
            plot_tracks_grid(tracks_map, selected, title, out_file, ncols=5, figsize=(3*5, 3*((len(selected)+4)//5)))
            print(f"  ✓ Saved grid {out_file}")
        except Exception as e:
            # fallback to single-sample plotting if grid fails
            selected_sample = selected[:min(4, len(selected))]
            try:
                sample_out = out_dir / f"tracks_{metric_col}_bin{b}.png"
                plot_tracks_sample(tracks_map, selected_sample, title, sample_out)
                print(f"  ✓ Saved fallback {sample_out}")
            except Exception as e2:
                print(f"  ✗ Failed to save plots for bin {b}: {e}; fallback: {e2}")

    # Create a 2x2 subplot with one representative track per bin (up to 4 bins)
    try:
        subplot_file = out_base / csv_file.parent.name / csv_file.stem / f"tracks_{metric_col}_subplot.png"
        plot_one_track_per_bin_subplot(tracks_map, df_metric, metric_col, subplot_file, max_panels=4)
        print(f"  ✓ Saved subplot {subplot_file}")
    except Exception as e:
        print(f"  ⚠ Failed to create subplot for {metric_col}: {e}")

    return df_metric


def plot_tracks_grid(tracks_map, selected_track_ids, title, out_path: Path, ncols: int = 5, figsize=None, center=True):
    """Plot selected tracks as a grid of small subplots (one track per cell)."""
    if not selected_track_ids:
        return
    n = len(selected_track_ids)
    ncols = max(1, ncols)
    nrows = (n + ncols - 1) // ncols
    if figsize is None:
        figsize = (3 * ncols, 3 * nrows)
    fig, axes = plt.subplots(nrows=nrows, ncols=ncols, figsize=figsize)
    if isinstance(axes, plt.Axes):
        axes = np.array([axes])
    axes = np.array(axes).reshape(-1)

    for idx, tid in enumerate(selected_track_ids):
        ax = axes[idx]
        coords = tracks_map.get(tid)
        if coords is None:
            ax.text(0.5, 0.5, 'N/A', ha='center')
            ax.axis('off')
            continue
        data = coords.copy()
        if center:
            data = data - data.mean(axis=0)
        ax.plot(data[:, 0], data[:, 1], linewidth=1.4)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_aspect('equal', adjustable='box')
        for spine in ax.spines.values():
            spine.set_visible(False)

    # hide any unused axes
    for i in range(n, len(axes)):
        axes[i].set_visible(False)

    plt.suptitle(title, fontsize=FONT_SIZES['label'])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(out_path, dpi=180, bbox_inches='tight')
    plt.close()


def match_and_compare(all_df: pd.DataFrame, primary_metric: str, secondary_candidates, out_dir: Path, max_pairs: int = 500):
    """Match Healthy tracks to nearest 'Other' tracks by primary_metric and optionally compare a secondary metric.

    Produces a CSV of matched pairs, a scatter comparing the secondary metric (if present),
    and side-by-side track images for the top pairs. If no secondary metric is available,
    the function will still perform nearest-neighbour matching and produce pair images.
    """
    out_dir = Path(out_dir) / 'matched_pairs'
    out_dir.mkdir(parents=True, exist_ok=True)

    # choose secondary metric available in dataframe (optional)
    secondary_metric = None
    for c in secondary_candidates:
        if c in all_df.columns and c != primary_metric:
            secondary_metric = c
            break
    if secondary_metric is None:
        # fallback: use primary metric as a placeholder so plotting titles remain informative
        print(f"No secondary metric found among {secondary_candidates}; proceeding without a separate secondary metric")
        secondary_metric = primary_metric

    healthy = all_df[all_df['patient_type_norm'] == 'Healthy'].copy()
    other = all_df[all_df['patient_type_norm'] != 'Healthy'].copy()
    if healthy.empty or other.empty:
        print('Not enough healthy/other samples for matching')
        return

    # prepare sorted array for fast nearest-neighbour by primary metric
    other_vals = other[primary_metric].astype(float).values
    other_idx = np.argsort(other_vals)
    other_vals_sorted = other_vals[other_idx]

    pairs = []
    for i, hrow in healthy.iterrows():
        try:
            hval = float(hrow[primary_metric])
        except Exception:
            continue
        # find nearest neighbour in 'other' using binary search on sorted values
        pos = np.searchsorted(other_vals_sorted, hval)
        candidates = []
        if pos < len(other_vals_sorted):
            candidates.append(pos)
        if pos - 1 >= 0:
            candidates.append(pos - 1)
        # pick best candidate by absolute difference
        best = None
        best_diff = None
        for cpos in candidates:
            diff = abs(other_vals_sorted[cpos] - hval)
            if best is None or diff < best_diff:
                best = cpos
                best_diff = diff
        if best is None:
            continue
        other_row = other.iloc[other_idx[best]]
        # also capture pval-like values if present (try pval_mean then pval)
        def _pick_pval(r):
            for k in ('pval_mean', 'pval', 'pval_median'):
                if k in r:
                    try:
                        return float(r.get(k))
                    except Exception:
                        return np.nan
            return np.nan

        pairs.append({
            'healthy_idx': i,
            'other_idx': other_row.name,
            'h_file': hrow.get('file_path', ''),
            'h_track': hrow.get('track_id', ''),
            'h_primary': hval,
            'h_secondary': hrow.get(secondary_metric, np.nan),
            'h_pval': _pick_pval(hrow),
            'o_file': other_row.get('file_path', ''),
            'o_track': other_row.get('track_id', ''),
            'o_primary': other_row.get(primary_metric, np.nan),
            'o_secondary': other_row.get(secondary_metric, np.nan),
            'o_pval': _pick_pval(other_row),
            'primary_diff': best_diff,
        })

    if not pairs:
        print('No matched pairs found')
        return

    pairs_df = pd.DataFrame(pairs)
    pairs_df = pairs_df.sort_values('primary_diff').reset_index(drop=True)

    # limit to requested max_pairs (closest matches)
    if max_pairs is not None and len(pairs_df) > max_pairs:
        pairs_df = pairs_df.head(max_pairs).copy()

    pairs_df.to_csv(out_dir / 'matched_pairs.csv', index=False)
    print(f"Saved matched pairs CSV to {out_dir / 'matched_pairs.csv'}")

    # Scatter: compare secondary metric Healthy vs Other (if applicable)
    try:
        plt.figure(figsize=(6, 6))
        x = pairs_df['h_secondary'].astype(float)
        y = pairs_df['o_secondary'].astype(float)
        sns.scatterplot(x=x, y=y)
        mn = np.nanmin([x.min(), y.min()])
        mx = np.nanmax([x.max(), y.max()])
        plt.plot([mn, mx], [mn, mx], color='gray', linestyle='--')
        plt.xlabel(f'Healthy {secondary_metric}')
        plt.ylabel(f'Other {secondary_metric}')
        plt.title(f'Paired comparison by {secondary_metric} (matched by {primary_metric})')
        plt.tight_layout()
        plt.savefig(out_dir / f'paired_scatter_{secondary_metric}_vs_{primary_metric}.png', dpi=150)
        plt.close()
        print(f"Saved paired scatter to {out_dir}")
    except Exception as e:
        print(f"Failed to create paired scatter: {e}")

    # Save side-by-side track images for top pairs: allow plotting up to 500 (or max_pairs)
    TOP_IMG = min(max_pairs if max_pairs is not None else 500, len(pairs_df), 500)
    for i in range(TOP_IMG):
        row = pairs_df.iloc[i]
        try:
            h_tracks = read_raw_tracks_from_csv(Path(row['h_file']))
            o_tracks = read_raw_tracks_from_csv(Path(row['o_file']))
            h_coords = h_tracks.get(row['h_track'])
            o_coords = o_tracks.get(row['o_track'])
            fig, axes = plt.subplots(1, 2, figsize=(8, 4))
            def _fmt(v):
                try:
                    if v is None or (isinstance(v, float) and np.isnan(v)):
                        return 'nan'
                    return f"{float(v):.3g}"
                except Exception:
                    return str(v)

            if h_coords is None:
                axes[0].text(0.5, 0.5, 'N/A', ha='center')
            else:
                axes[0].plot(h_coords[:, 0] - h_coords[:, 0].mean(), h_coords[:, 1] - h_coords[:, 1].mean(), color='g')
                axes[0].set_title(f"Healthy pri={_fmt(row.get('h_primary'))} pval={_fmt(row.get('h_pval'))}\nsec={_fmt(row.get('h_secondary'))}")
            if o_coords is None:
                axes[1].text(0.5, 0.5, 'N/A', ha='center')
            else:
                axes[1].plot(o_coords[:, 0] - o_coords[:, 0].mean(), o_coords[:, 1] - o_coords[:, 1].mean(), color='r')
                axes[1].set_title(f"Other pri={_fmt(row.get('o_primary'))} pval={_fmt(row.get('o_pval'))}\nsec={_fmt(row.get('o_secondary'))}")
            for ax in axes:
                ax.set_xticks([])
                ax.set_yticks([])
                ax.set_aspect('equal', adjustable='box')
            plt.suptitle(f'Pair {i+1} | Δprimary={row["primary_diff"]:.3g}')
            fn = out_dir / f'pair_{i+1:03d}_track_comp.png'
            plt.tight_layout()
            plt.savefig(fn, dpi=150, bbox_inches='tight')
            plt.close()
        except Exception as e:
            print(f"Failed saving pair {i+1} image: {e}")

    return pairs_df


def plot_global_quantile_tracks(all_df, metric_col, out_dir, n_samples=5):
    """Plot sample tracks for each global quantile, comparing Healthy vs Other."""
    out_dir = Path(out_dir) / 'global_comparison'
    out_dir.mkdir(parents=True, exist_ok=True)
    
    # Create global bins (quartiles)
    try:
        all_df['global_bin'] = pd.qcut(all_df[metric_col], q=4, labels=['Q1', 'Q2', 'Q3', 'Q4'])
    except ValueError:
        # Fallback if not enough unique values
        all_df['global_bin'] = pd.cut(all_df[metric_col], bins=4, labels=['Q1', 'Q2', 'Q3', 'Q4'])
        
    bins = sorted(all_df['global_bin'].unique())
    
    for b in bins:
        bin_df = all_df[all_df['global_bin'] == b]
        
        healthy_df = bin_df[bin_df['patient_type_norm'] == 'Healthy']
        other_df = bin_df[bin_df['patient_type_norm'] == 'Other']
        
        # Sample tracks
        h_samples = healthy_df.sample(n=min(n_samples, len(healthy_df)), random_state=42)
        o_samples = other_df.sample(n=min(n_samples, len(other_df)), random_state=42)
        
        # Helper to batch load
        def load_tracks_batch(samples_df):
            loaded_tracks = []
            # Group by file to minimize IO
            for fpath, group in samples_df.groupby('file_path'):
                try:
                    tracks_map = read_raw_tracks_from_csv(Path(fpath))
                    for _, row in group.iterrows():
                        tid = row['track_id']
                        if tid in tracks_map:
                            loaded_tracks.append({
                                'coords': tracks_map[tid],
                                'val': row[metric_col],
                                'patient': row.get('patient', 'Unknown')
                            })
                except Exception as e:
                    print(f"Error loading {fpath}: {e}")
            return loaded_tracks

        h_track_data = load_tracks_batch(h_samples)
        o_track_data = load_tracks_batch(o_samples)
        
        # Plot
        fig, axes = plt.subplots(2, n_samples, figsize=(3 * n_samples, 6))
        if n_samples == 1:
            axes = axes.reshape(2, 1)
            
        fig.suptitle(f'Global Quantile {b} - {metric_col}\nTop: Healthy, Bottom: Other', fontsize=FONT_SIZES['subtitle'])
        
        for row_idx, (track_data, label, color) in enumerate([(h_track_data, "Healthy", 'g'), (o_track_data, "Other", 'r')]):
            for i in range(n_samples):
                ax = axes[row_idx, i]
                if i < len(track_data):
                    d = track_data[i]
                    coords = d['coords']
                    # Center track
                    coords = coords - coords.mean(axis=0)
                    ax.plot(coords[:, 0], coords[:, 1], color=color, alpha=0.8, linewidth=1.5)
                    ax.set_title(f"{d['patient']}\n{d['val']:.3g}", fontsize=FONT_SIZES['annotation'])
                else:
                    ax.text(0.5, 0.5, "N/A", ha='center')
                
                ax.set_aspect('equal', 'box')
                ax.axis('off')
                if i == 0:
                    ax.text(-0.1, 0.5, label, transform=ax.transAxes, rotation=90, va='center', ha='right', fontsize=FONT_SIZES['label'], fontweight='bold')

        plt.tight_layout()
        plt.savefig(out_dir / f'tracks_comparison_{metric_col}_{b}.png', dpi=150)
        plt.close()
        print(f"Saved global comparison for bin {b} to {out_dir}")


def main():
    # Use the same paths as other scripts in this repo (no CLI)
    data_folder = Path(r"BASE_DATA_PATH")
    pred_base = Path(r"C:/Users/20203080/OneDrive - TU Eindhoven/Documents/Uni/Thesis/Results/Leukemia_split")
    out_base = Path(r"C:/Users/20203080/OneDrive - TU Eindhoven/Documents/Uni/Thesis/Results/track_samples_by_pval")

    metric = 'pval'     # options: pval_mean, pval_median, pval_std, pval
    quantiles = [0.0, 0.25, 0.5, 0.75, 1.0]
    n_per_bin = 20  # show up to 20 tracks per bin in a grid
    limit = 50  # process up to this many CSVs (adjust as needed)

    # Find ROI csv files. Also explicitly include files that have '_Healthy' in the
    # filename to ensure healthy samples are discovered even if folder naming is
    # inconsistent (e.g. 'Patient 2H Filtered'). We merge both sets and deduplicate.
    all_split = list(data_folder.glob('Patient 2A/**/*_split.csv'))
    healthy_split = list(data_folder.glob('Patient 2A/**/*_Healthy*_split.csv'))
    # merge while preserving deterministic order
    csv_set = {p.resolve() for p in all_split}
    for p in healthy_split:
        csv_set.add(p.resolve())
    # sort by path string for reproducibility
    csv_files = sorted((Path(p) for p in csv_set), key=lambda p: str(p).lower())
    if not csv_files:
        print(f"No ROI CSV files found under {data_folder}")
        return

    csv_files = sorted(csv_files)
    # Sample up to N files from each set: healthy (filename contains '_Healthy')
    # and 'other' (non-healthy). Use a deterministic RNG for reproducibility.
    SAMPLE_PER_TYPE = 25
    rng = np.random.RandomState(42)

    healthy_files = [p for p in csv_files if '_healthy' in str(p).lower()]
    other_files = [p for p in csv_files if p not in healthy_files]

    def _sample_list(lst, n):
        if not lst:
            return []
        k = min(n, len(lst))
        if k == len(lst):
            return list(lst)
        idx = rng.choice(len(lst), size=k, replace=False)
        return [lst[i] for i in idx]

    sampled_h = _sample_list(healthy_files, SAMPLE_PER_TYPE)
    sampled_o = _sample_list(other_files, SAMPLE_PER_TYPE)
    csv_files = sorted(sampled_h + sampled_o, key=lambda p: str(p).lower())
    print(f"Selected {len(sampled_o)} other files and {len(sampled_h)} healthy files (total {len(csv_files)})")

    aggregated = []
    for csv_file in csv_files:
        try:
            dfm = process_one_csv(csv_file, pred_base, metric, quantiles, n_per_bin, out_base)
            if dfm is not None and not dfm.empty:
                aggregated.append(dfm)
        except Exception as e:
            print(f"Error processing {csv_file}: {e}")

    if not aggregated:
        print('No metric data collected across CSVs')
        return

    all_df = pd.concat(aggregated, ignore_index=True, sort=False)
    # Standardize patient_type labels: treat 'H' or 'Healthy' as Healthy
    def normalize_pt(pt):
        if pd.isna(pt) or str(pt).strip()=='' :
            return 'Unknown'
        s = str(pt).strip()
        if s.lower() in ['h', 'healthy']:
            return 'Healthy'
        return 'Other'

    all_df['patient_type_norm'] = all_df['patient_type'].apply(normalize_pt)

    # Determine which metric column is actually present in the aggregated data.
    metric_candidates = [metric, 'pval_mean', 'pval_median', 'pval_std', 'pval', 'ensemble_pred']
    metric_col = None
    for c in metric_candidates:
        if c in all_df.columns:
            metric_col = c
            break

    if metric_col is None:
        print(f"No metric column found among {metric_candidates}; skipping global comparisons")
    else:
        # Plot global quantile tracks comparison
        try:
            plot_global_quantile_tracks(all_df, metric_col, out_base, n_samples=5)
        except Exception as e:
            print(f"Failed to plot global quantile tracks: {e}")
        # Try to match healthy tracks to similar 'Other' tracks by the chosen metric
        try:
            match_and_compare(all_df, metric_col, ['pval_mean', 'pval_median', 'pval_std', 'pval', 'ensemble_pred'], out_base, max_pairs=500)
        except Exception as e:
            print(f"Failed to run matching/comparison: {e}")
    stats_out = out_base / 'cross_sample_stats'
    stats_out.mkdir(parents=True, exist_ok=True)

if __name__ == '__main__':
    main()
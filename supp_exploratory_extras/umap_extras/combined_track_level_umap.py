"""Combined track-level UMAP

Loads track-level fingerprints from the multi-level analysis loader and
attempts to read any previously-saved selection lists from the UMAP
track selector. Combines the two sources, aligns numeric features, imputes
medians where needed, computes a single UMAP embedding on the combined
set, and clearly highlights selector tracks in the output plots.

Outputs:
- CSV: combined_tracks_with_umap.csv (contains source tag + umap coords)
- PNG: combined_umap_selector_highlight.png

Usage (from repository root):
    python -m umap_analysis.combined_track_level_umap --analysis-folder "<path>" --selector-folder "<path>"

If you prefer to import, call `run_combined_umap(analysis_folder, selector_folder, results_dir)`

Assumptions / notes:
- Tries to import `load_all_tracks_data` from `multi_level_umap_analysis.py` to load analysis data.
  If that fails, falls back to scanning CSVs matching '*all_tracks_features*.csv' in `analysis_folder`.
- For selector data it looks for 'selected_tracks.csv' or any CSV containing 'selected_tracks' under `selector_folder`.
- Numeric features are inferred as numeric dtype columns and metadata-like columns are excluded.
- Requires: pandas, numpy, scikit-learn, umap-learn, matplotlib
"""

from pathlib import Path
import warnings
import sys
import pandas as pd
import numpy as np
from typing import List, Optional
from sklearn.preprocessing import StandardScaler
from umap import UMAP
import matplotlib
matplotlib.use('Agg')  # non-interactive by default; change if you want GUI
import matplotlib.pyplot as plt
from utils import setup_plot_style
setup_plot_style('paper')
import matplotlib.patches as mpatches
import matplotlib.colors as mcolors
import joblib

# Metadata-like columns we should not treat as features
_METADATA_COLS = {
    'patient_id', 'cell_id', 'cell_name', 'source_path', 'source_file',
    'is_selected', 'umap_1', 'umap_2', 'channel', 'experiment_condition',
    'track_id', 'cell_line', 'original_index'
}


def _try_import_load_all_tracks():
    """Try to import load_all_tracks_data from local module if available."""
    try:
        # Import by module name (same folder)
        from .multi_level_umap_analysis import load_all_tracks_data
        return load_all_tracks_data
    except Exception:
        try:
            # Try absolute import fallback
            from multi_level_umap_analysis import load_all_tracks_data
            return load_all_tracks_data
        except Exception:
            return None


def load_analysis_tracks(analysis_folder: Path) -> pd.DataFrame:
    """Load track-level data using available loader or CSV fallback."""
    analysis_folder = Path(analysis_folder)
    loader = _try_import_load_all_tracks()
    if loader is not None:
        try:
            df = loader(analysis_folder)
            print(f"Loaded analysis tracks via loader: {len(df)} rows")
            return df
        except Exception as e:
            warnings.warn(f"Loader import found but failed: {e}. Falling back to CSV scan.")

    # Fallback: scan CSVs matching common patterns
    pattern = "**/*all_tracks_features*.csv"
    csvs = sorted(analysis_folder.glob(pattern))
    if len(csvs) == 0:
        pattern2 = "**/*tracks*.csv"
        csvs = sorted(analysis_folder.glob(pattern2))
    if len(csvs) == 0:
        raise FileNotFoundError(f"No candidate track CSV files found under {analysis_folder}")

    frames = []
    for p in csvs:
        try:
            dfp = pd.read_csv(p)
            dfp['source_file'] = p.name
            dfp['source_path'] = str(p)
            frames.append(dfp)
        except Exception as e:
            warnings.warn(f"Failed to read {p}: {e}")
    if not frames:
        raise RuntimeError("No CSVs could be read from analysis folder")
    df_all = pd.concat(frames, ignore_index=True)
    print(f"Loaded analysis CSV tracks: {len(df_all)} rows from {len(frames)} files")
    return df_all


def load_selector_tracks(selector_folder: Path) -> pd.DataFrame:
    """Load selector-provided selected track lists (if any).

    Searches for files named 'selected_tracks.csv' or containing
    'selected_tracks' under selector_folder. If none found, returns empty DataFrame.
    """
    selector_folder = Path(selector_folder)
    candidates = list(selector_folder.rglob('*selected_tracks*.csv'))
    if not candidates:
        # try common default results folder used by UMAPTrackSelector
        default = selector_folder / 'umap_selector_results' / 'selected_tracks.csv'
        if default.exists():
            candidates = [default]

    if not candidates:
        print(f"No selected_tracks CSV found under {selector_folder} (returning empty DataFrame)")
        return pd.DataFrame()

    frames = []
    for p in candidates:
        try:
            dfp = pd.read_csv(p)
            dfp['selection_source_file'] = str(p)
            frames.append(dfp)
        except Exception as e:
            warnings.warn(f"Failed to read selector CSV {p}: {e}")
    if not frames:
        return pd.DataFrame()
    df_sel = pd.concat(frames, ignore_index=True)
    print(f"Loaded selector CSV tracks: {len(df_sel)} rows from {len(frames)} files")
    return df_sel


def _infer_feature_columns(df: pd.DataFrame) -> list:
    """Infer numeric feature columns from dataframe, excluding metadata columns."""
    if df is None or df.empty:
        return []
    numeric_cols = [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c])]
    feature_cols = [c for c in numeric_cols if c not in _METADATA_COLS]
    return feature_cols


def combine_align_features(df_main: pd.DataFrame, df_selector: pd.DataFrame) -> (pd.DataFrame, list):
    """Combine two DataFrames, align on numeric features and impute medians.

    Returns combined_df and list of feature columns used.
    """
    # Mark source
    df_main = df_main.copy()
    df_main['__source'] = 'analysis'
    if not df_selector.empty:
        df_selector = df_selector.copy()
        df_selector['__source'] = 'selector'
    else:
        # create empty with same columns if needed
        df_selector = pd.DataFrame(columns=df_main.columns)

    # Concatenate only if selector has rows. Concatenating with an empty
    # DataFrame triggers a pandas FutureWarning about dtype inference.
    if df_selector is None or (isinstance(df_selector, pd.DataFrame) and df_selector.empty):
        combined = df_main.copy()
    else:
        combined = pd.concat([df_main, df_selector], ignore_index=True, sort=False)

    # Remove UMAP columns if present
    for c in ('umap_1', 'umap_2'):
        if c in combined.columns:
            combined = combined.drop(columns=[c])

    # Determine feature columns as numeric columns excluding metadata
    feature_cols = _infer_feature_columns(combined)

    if not feature_cols:
        # try to coerce common columns to numeric (some may be strings representing numbers)
        for c in combined.columns:
            if c in _METADATA_COLS:
                continue
            try:
                combined[c] = pd.to_numeric(combined[c], errors='coerce')
            except Exception:
                pass
        feature_cols = _infer_feature_columns(combined)

    if not feature_cols:
        raise RuntimeError('No numeric feature columns found to compute UMAP')

    # Impute median per feature
    for c in feature_cols:
        median = combined[c].median(skipna=True)
        combined[c] = combined[c].fillna(median)

    # Remove rows that still have non-finite values in features
    mask = np.isfinite(combined[feature_cols].values).all(axis=1)
    n_before = len(combined)
    combined = combined.loc[mask].reset_index(drop=True)
    n_after = len(combined)
    if n_after < n_before:
        print(f"Dropped {n_before-n_after} rows due to non-finite feature values after imputation")

    return combined, feature_cols


def compute_and_attach_umap(df: pd.DataFrame, feature_cols: list, n_neighbors=15, min_dist=0.1, random_state=42) -> np.ndarray:
    """Scale features, compute UMAP and attach coords to df (columns 'umap_1','umap_2')."""
    X = df[feature_cols].values
    scaler = StandardScaler()
    Xs = scaler.fit_transform(X)

    reducer = UMAP(n_neighbors=n_neighbors, min_dist=min_dist, n_components=2, random_state=random_state)
    coords = reducer.fit_transform(Xs)

    df['umap_1'] = coords[:, 0]
    df['umap_2'] = coords[:, 1]
    # return coords plus objects needed for caching
    return coords, scaler, reducer


# Simple in-memory cache for the last computed UMAP (per process)
UMAP_CACHE = {}


def load_tracks_from_folders(folder_paths: List[Path]) -> pd.DataFrame:
    """Load track CSVs from multiple folders and tag each row with folder labels.

    For each provided folder, attempts to load files matching the analysis
    loader patterns (delegates to `load_analysis_tracks`). Returns concatenated
    DataFrame with added columns: `folder_label` (basename of provided folder)
    and `subfolder_label` (first relative path component where the CSV was found,
    if available).
    """
    frames = []
    for p in folder_paths:
        p = Path(p)
        if not p.exists():
            warnings.warn(f"Provided folder does not exist: {p}; skipping")
            continue
        try:
            df = load_analysis_tracks(p)
        except Exception as e:
            warnings.warn(f"Failed to load tracks from {p}: {e}")
            continue

        if df is None or df.empty:
            continue

        folder_label = p.name
        df = df.copy()
        df['folder_label'] = folder_label

        # infer subfolder label from source_path if present
        if 'source_path' in df.columns:
            def _sub_label(sp):
                try:
                    rp = Path(sp)
                    rel = rp.relative_to(p)
                    parts = list(rel.parts)
                    return parts[0] if parts else rp.name
                except Exception:
                    return Path(sp).parent.name
            df['subfolder_label'] = df['source_path'].apply(_sub_label)
        else:
            df['subfolder_label'] = df.get('source_file', pd.Series([folder_label]*len(df))).apply(lambda s: Path(s).parent.name if isinstance(s, str) else folder_label)

        frames.append(df)

    if not frames:
        return pd.DataFrame()
    combined = pd.concat(frames, ignore_index=True, sort=False)
    return combined


def plot_umap_colored_by_label(df: pd.DataFrame, label_col: str, results_dir: Path, title: Optional[str] = None):
    results_dir = Path(results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)
    labels = df[label_col].fillna('NA').astype(str)
    unique = sorted(labels.unique())
    n = len(unique)
    # choose colormap
    cmap = plt.get_cmap('tab20' if n <= 20 else 'tab20b')
    color_idx = {lab: i for i, lab in enumerate(unique)}

    # Build per-point colors and draw a single scatter so draw order doesn't bias visibility
    color_array = [cmap(color_idx[lab] % cmap.N) for lab in labels]

    fig, ax = plt.subplots(figsize=(9, 7))
    # smaller markers and lower alpha to reduce overplot dominance
    marker_size = 4
    alpha = 0.25
    ax.scatter(df['umap_1'], df['umap_2'], s=marker_size, alpha=alpha, c=color_array, edgecolors='none', rasterized=True)

    ax.set_xlabel('UMAP 1')
    ax.set_ylabel('UMAP 2')
    ax.set_title(title or f'UMAP colored by {label_col}')

    # Create a compact legend (only up to 30 entries to avoid clutter)
    if n <= 30:
        patches = [mpatches.Patch(color=cmap(i % cmap.N), label=str(lab)) for lab, i in color_idx.items()]
        ax.legend(handles=patches, loc='best', fontsize='small')
    out = results_dir / f'umap_colored_by_{label_col}.png'
    fig.savefig(out, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f"Saved UMAP colored by {label_col} to: {out}")
    return out


def _safe_filename(s: str) -> str:
    return ''.join(c if c.isalnum() or c in (' ', '_', '-') else '_' for c in str(s)).strip().replace(' ', '_')


def plot_umap_highlight_folder(df: pd.DataFrame, folder_label: str, results_dir: Path, title: Optional[str] = None):
    """Plot UMAP where only `folder_label` is highlighted and others are grayed out.

    Saves a PNG named `umap_highlight_<folder_label>.png` in results_dir.
    """
    results_dir = Path(results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)
    if 'folder_label' not in df.columns:
        raise ValueError('Dataframe has no folder_label column')

    labels = df['folder_label'].fillna('NA').astype(str)
    target = str(folder_label)
    mask_target = labels == target
    if not mask_target.any():
        print(f"No points found for folder '{target}'; skipping highlight plot")
        return None

    # Plot background gray points first with low alpha
    fig, ax = plt.subplots(figsize=(9, 7))
    ax.scatter(df.loc[~mask_target, 'umap_1'], df.loc[~mask_target, 'umap_2'],
               s=3, alpha=0.08, c='lightgray', edgecolors='none', rasterized=True)

    # Overlay target folder in color
    cmap = plt.get_cmap('tab10')
    # map the target to a color based on its hash to be stable
    col_idx = abs(hash(target)) % cmap.N
    ax.scatter(df.loc[mask_target, 'umap_1'], df.loc[mask_target, 'umap_2'],
               s=20, alpha=0.9, c=[cmap(col_idx)], edgecolors='k', linewidths=0.2)

    ax.set_xlabel('UMAP 1')
    ax.set_ylabel('UMAP 2')
    ax.set_title(title or f'UMAP highlight: {target}')

    safe = _safe_filename(target)
    out = Path(results_dir) / f'umap_highlight_{safe}.png'
    fig.savefig(out, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f"Saved highlight UMAP for '{target}' to: {out}")
    return out


def _label_cetux_c0_c1(df: pd.DataFrame, folder_label: Optional[str] = None) -> pd.DataFrame:
    """Detect fingerprint files containing C0 or C1 within the specified folder_label.

    Adds a column `cetux_label` with values 'C0', 'C1', or '' (empty string) and
    returns the dataframe (a view/copy). Detection checks `source_file` and
    `source_path` for substrings 'finger' (fingerprint) and 'C0'/'C1' case-insensitively.
    If `folder_label` is provided, only rows where `folder_label` matches (case-insensitive)
    are considered; others get '' value.
    """
    df = df.copy()
    cetux_col = []
    fld = str(folder_label).lower() if folder_label is not None else None
    for _, row in df.iterrows():
        lab = ''
        # If folder_label supplied, skip rows not in that folder
        if fld is not None:
            if 'folder_label' not in df.columns or str(row.get('folder_label', '')).lower() != fld:
                cetux_col.append(lab)
                continue

        sf = str(row.get('source_file', '') or '')
        sp = str(row.get('source_path', '') or '')
        combined_name = (sf + '|' + sp).lower()
        # look for typical fingerprint substring
        if 'tracks' in combined_name:
            if 'c0' in combined_name:
                lab = 'C0'
            elif 'c1' in combined_name:
                lab = 'C1'
        cetux_col.append(lab)
    df['cetux_label'] = cetux_col
    return df


def plot_umap_cetux_c0_c1(df: pd.DataFrame, folder_label: str, results_dir: Path):
    """Create Cetuximab-specific UMAPs where only C0 or C1 (from fingerprint files)
    are highlighted and other points are grayed out. Also creates a combined plot
    coloring C0 vs C1 while graying others.
    """
    results_dir = Path(results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)

    df_labeled = _label_cetux_c0_c1(df, folder_label=folder_label)
    if 'cetux_label' not in df_labeled.columns or not df_labeled['cetux_label'].isin(['C0', 'C1']).any():
        print(f"No C0/C1 fingerprint files detected for folder '{folder_label}'")
        return []

    outs = []
    # C0 highlight
    mask_c0 = df_labeled['cetux_label'] == 'C0'
    if mask_c0.any():
        fig, ax = plt.subplots(figsize=(9, 7))
        ax.scatter(df_labeled.loc[~mask_c0, 'umap_1'], df_labeled.loc[~mask_c0, 'umap_2'],
                   s=3, alpha=0.08, c='lightgray', edgecolors='none', rasterized=True)
        ax.scatter(df_labeled.loc[mask_c0, 'umap_1'], df_labeled.loc[mask_c0, 'umap_2'],
                   s=30, alpha=0.9, c='tab:red', edgecolors='k', linewidths=0.2, label='C0')
        ax.set_title(f"UMAP: {folder_label} - C0 highlighted")
        ax.set_xlabel('UMAP 1')
        ax.set_ylabel('UMAP 2')
        out = results_dir / f'umap_{_safe_filename(folder_label)}_C0_highlight.png'
        fig.savefig(out, dpi=150, bbox_inches='tight')
        plt.close(fig)
        print(f"Saved Cetux C0 highlight plot to: {out}")
        outs.append(out)

    # C1 highlight
    mask_c1 = df_labeled['cetux_label'] == 'C1'
    if mask_c1.any():
        fig, ax = plt.subplots(figsize=(9, 7))
        ax.scatter(df_labeled.loc[~mask_c1, 'umap_1'], df_labeled.loc[~mask_c1, 'umap_2'],
                   s=3, alpha=0.08, c='lightgray', edgecolors='none', rasterized=True)
        ax.scatter(df_labeled.loc[mask_c1, 'umap_1'], df_labeled.loc[mask_c1, 'umap_2'],
                   s=30, alpha=0.9, c='tab:blue', edgecolors='k', linewidths=0.2, label='C1')
        ax.set_title(f"UMAP: {folder_label} - C1 highlighted")
        ax.set_xlabel('UMAP 1')
        ax.set_ylabel('UMAP 2')
        out = results_dir / f'umap_{_safe_filename(folder_label)}_C1_highlight.png'
        fig.savefig(out, dpi=150, bbox_inches='tight')
        plt.close(fig)
        print(f"Saved Cetux C1 highlight plot to: {out}")
        outs.append(out)

    # Combined colored (C0 vs C1) with others gray
    if mask_c0.any() or mask_c1.any():
        fig, ax = plt.subplots(figsize=(9, 7))
        other_mask = ~(mask_c0 | mask_c1)
        ax.scatter(df_labeled.loc[other_mask, 'umap_1'], df_labeled.loc[other_mask, 'umap_2'],
                   s=3, alpha=0.08, c='lightgray', edgecolors='none', rasterized=True)
        if mask_c0.any():
            ax.scatter(df_labeled.loc[mask_c0, 'umap_1'], df_labeled.loc[mask_c0, 'umap_2'],
                       s=20, alpha=0.9, c='tab:red', edgecolors='k', linewidths=0.2, label='C0')
        if mask_c1.any():
            ax.scatter(df_labeled.loc[mask_c1, 'umap_1'], df_labeled.loc[mask_c1, 'umap_2'],
                       s=20, alpha=0.9, c='tab:blue', edgecolors='k', linewidths=0.2, label='C1')
        ax.set_title(f"UMAP: {folder_label} - C0 vs C1 (others gray)")
        ax.set_xlabel('UMAP 1')
        ax.set_ylabel('UMAP 2')
        ax.legend(loc='best')
        out = results_dir / f'umap_{_safe_filename(folder_label)}_C0_C1_colored.png'
        fig.savefig(out, dpi=150, bbox_inches='tight')
        plt.close(fig)
        print(f"Saved Cetux C0 vs C1 colored plot to: {out}")
        outs.append(out)

    return outs


def run_umap_for_folder_list(folder_list: List[str], results_dir: Optional[str] = None, color_subfolders: bool = False, random_state: int = 42):
    """Load tracks from each folder in folder_list and compute a combined track-level UMAP.

    Produces:
    - combined CSV with umap coords
    - PNG colored by folder
    - PNG colored by subfolder (if color_subfolders=True)
    Returns the combined DataFrame.
    """
    paths = [Path(p) for p in folder_list]
    combined = load_tracks_from_folders(paths)
    if combined.empty:
        raise RuntimeError('No track data loaded from provided folders')

    # align features and impute like combine_align_features but no selector
    feature_cols = _infer_feature_columns(combined)
    if not feature_cols:
        # try coercion
        for c in combined.columns:
            if c in _METADATA_COLS:
                continue
            combined[c] = pd.to_numeric(combined[c], errors='coerce')
        feature_cols = _infer_feature_columns(combined)
    if not feature_cols:
        raise RuntimeError('No numeric feature columns found in provided folders')

    for c in feature_cols:
        median = combined[c].median(skipna=True)
        combined[c] = combined[c].fillna(median)

    # drop rows with non-finite feature values
    mask = np.isfinite(combined[feature_cols].values).all(axis=1)
    n_before = len(combined)
    combined = combined.loc[mask].reset_index(drop=True)
    n_after = len(combined)
    if n_after < n_before:
        print(f"Dropped {n_before-n_after} rows due to non-finite feature values after imputation")

    results_dir = Path(results_dir) if results_dir is not None else (Path.cwd() / 'results' / 'combined_umap_folders')
    results_dir.mkdir(parents=True, exist_ok=True)

    # Attempt to load cached UMAP if present
    cache_base = Path(results_dir) / 'umap_cache'
    cache_base.mkdir(parents=True, exist_ok=True)
    cache_meta = cache_base / 'cache_info.pkl'
    cache_model = cache_base / 'umap_model.joblib'
    cache_scaler = cache_base / 'umap_scaler.joblib'
    cache_coords = cache_base / 'umap_coords.npy'

    recompute = True
    # If cache exists and features match, try to load
    if cache_model.exists() and cache_scaler.exists() and cache_coords.exists():
        try:
            cached_coords = np.load(cache_coords)
            scaler = joblib.load(cache_scaler)
            reducer = joblib.load(cache_model)
            # attach cached coords
            combined['umap_1'] = cached_coords[:, 0]
            combined['umap_2'] = cached_coords[:, 1]
            recompute = False
            # update in-memory cache
            UMAP_CACHE['coords'] = cached_coords
            UMAP_CACHE['scaler'] = scaler
            UMAP_CACHE['reducer'] = reducer
            print('Loaded UMAP from cache')
        except Exception as e:
            print(f'Failed to load UMAP cache: {e}; will recompute')

    if recompute:
        coords, scaler, reducer = compute_and_attach_umap(combined, feature_cols, random_state=random_state)
        # save cache
        try:
            np.save(cache_coords, coords)
            joblib.dump(reducer, cache_model)
            joblib.dump(scaler, cache_scaler)
            UMAP_CACHE['coords'] = coords
            UMAP_CACHE['scaler'] = scaler
            UMAP_CACHE['reducer'] = reducer
            print(f'UMAP computed and cached to: {cache_base}')
        except Exception as e:
            print(f'Failed to write UMAP cache: {e}')

    out_csv = results_dir / 'combined_tracks_from_folders_with_umap.csv'
    combined.to_csv(out_csv, index=False)
    print(f"Saved combined tracks CSV to: {out_csv}")

    # plot colored by folder_label
    if 'folder_label' in combined.columns:
        plot_umap_colored_by_label(combined, 'folder_label', results_dir, title='Track-level UMAP colored by folder')

    if color_subfolders and 'subfolder_label' in combined.columns:
        plot_umap_colored_by_label(combined, 'subfolder_label', results_dir, title='Track-level UMAP colored by subfolder')

    # Create per-folder highlight plots (each folder highlighted, others grayed)
    if 'folder_label' in combined.columns:
        unique_folders = sorted(combined['folder_label'].fillna('NA').astype(str).unique())
        for fol in unique_folders:
            try:
                plot_umap_highlight_folder(combined, fol, results_dir)
                # If this folder looks like the Cetuximab experiment set, create C0/C1 specific plots
                try:
                    if 'cetux' in fol.lower():
                        plot_umap_cetux_c0_c1(combined, fol, results_dir)
                except Exception as e:
                    print(f"Failed to create Cetux-specific plots for {fol}: {e}")
            except Exception as e:
                print(f"Failed to create highlight plot for {fol}: {e}")

    return combined


def aggregate_cell_patient_levels(df: pd.DataFrame, feature_cols: list, analysis_folder: Path):
    """Aggregate track-level dataframe to cell and patient levels.

    Returns (df_cells, df_patients) where feature columns are suffixed with _mean/_median/_std.
    """
    df = df.copy()
    # determine cell id
    if 'cell_id' in df.columns:
        df['__cell_id'] = df['cell_id']
    elif 'source_file' in df.columns:
        df['__cell_id'] = df['source_file']
    else:
        # fallback to source_path filename
        df['__cell_id'] = df.get('source_path', pd.Series(['unknown'] * len(df))).apply(lambda p: Path(p).name if pd.notna(p) else 'unknown')

    # patient id
    if 'patient_id' in df.columns:
        df['__patient_id'] = df['patient_id']
    else:
        # attempt to infer from source_path relative to analysis_folder
        def _infer_patient(p):
            try:
                rp = Path(p)
                try:
                    rel = rp.relative_to(analysis_folder)
                    parts = rel.parts
                    return parts[0] if parts else str(rp.parent.name)
                except Exception:
                    parts = rp.parts
                    return parts[-2] if len(parts) >= 2 else parts[0]
            except Exception:
                return 'unknown'
        df['__patient_id'] = df.get('source_path', pd.Series(['unknown'] * len(df))).apply(_infer_patient)

    agg_funcs = {}
    for f in feature_cols:
        agg_funcs[f] = ['mean', 'median', 'std']

    # cell level
    grouped_cell = df.groupby('__cell_id')
    df_cells = grouped_cell.agg(agg_funcs)
    # flatten multiindex
    df_cells.columns = ['{}_{}'.format(c, stat) for c, stat in df_cells.columns]
    df_cells = df_cells.reset_index().rename(columns={'__cell_id': 'cell_id'})
    df_cells['n_tracks'] = grouped_cell.size().values

    # remove all-zero columns
    feature_agg_cols = [c for c in df_cells.columns if any(c.endswith(s) for s in ['_mean', '_median', '_std'])]
    non_zero = [c for c in feature_agg_cols if np.any(df_cells[c].values != 0)]
    removed = set(feature_agg_cols) - set(non_zero)
    if removed:
        # drop zeros
        df_cells = df_cells[['cell_id', 'n_tracks'] + non_zero]

    # patient level
    grouped_pat = df.groupby('__patient_id')
    df_pat = grouped_pat.agg(agg_funcs)
    df_pat.columns = ['{}_{}'.format(c, stat) for c, stat in df_pat.columns]
    df_pat = df_pat.reset_index().rename(columns={'__patient_id': 'patient_id'})
    df_pat['n_tracks'] = grouped_pat.size().values
    # n_cells per patient
    df_pat['n_cells'] = df.groupby('__patient_id')['__cell_id'].nunique().values

    feature_agg_cols_pat = [c for c in df_pat.columns if any(c.endswith(s) for s in ['_mean', '_median', '_std'])]
    non_zero_pat = [c for c in feature_agg_cols_pat if np.any(df_pat[c].values != 0)]
    if set(feature_agg_cols_pat) - set(non_zero_pat):
        df_pat = df_pat[['patient_id', 'n_cells', 'n_tracks'] + non_zero_pat]

    return df_cells, df_pat


def compute_umap_for_level(df_level: pd.DataFrame, level_name: str, results_dir: Path, n_neighbors=15, min_dist=0.1, random_state=42):
    """Compute UMAP for aggregated level dataframe and save CSV + simple plot."""
    results_dir = Path(results_dir) / f'umap_{level_name}_level'
    results_dir.mkdir(parents=True, exist_ok=True)

    # infer numeric features excluding metadata
    meta = {'cell_id', 'patient_id', 'n_tracks', 'n_cells'}
    feature_cols = [c for c in df_level.columns if pd.api.types.is_numeric_dtype(df_level[c]) and c not in meta]
    if not feature_cols:
        print(f"No numeric features found for {level_name} level; skipping UMAP")
        return df_level

    coords = compute_and_attach_umap(df_level, feature_cols, n_neighbors=n_neighbors, min_dist=min_dist, random_state=random_state)

    # save CSV
    out_csv = results_dir / f'{level_name}_level_with_umap.csv'
    df_level.to_csv(out_csv, index=False)
    print(f"Saved {level_name} level CSV with UMAP to: {out_csv}")

    # simple scatter plot
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.scatter(df_level['umap_1'], df_level['umap_2'], s=20, alpha=0.7)
    ax.set_title(f'{level_name.capitalize()}-level UMAP')
    ax.set_xlabel('UMAP 1')
    ax.set_ylabel('UMAP 2')
    out_png = results_dir / f'{level_name}_level_umap.png'
    fig.savefig(out_png, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f"Saved {level_name} level UMAP plot to: {out_png}")

    return df_level


def plot_combined_umap(df: pd.DataFrame, results_dir: Path, title: str = 'Combined track-level UMAP') -> Path:
    results_dir = Path(results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(8, 6))

    # Plot analysis points first (so selector overlays on top)
    analysis_mask = df['__source'] == 'analysis'
    sel_mask = df['__source'] == 'selector'

    ax.scatter(df.loc[analysis_mask, 'umap_1'], df.loc[analysis_mask, 'umap_2'],
               s=8, alpha=0.4, c='gray', label='analysis (all tracks)')

    if sel_mask.any():
        # If selector data contains 'is_selected' flag, highlight selected vs non-selected
        sel_df = df.loc[sel_mask]
        if 'is_selected' in sel_df.columns:
            sel_true = sel_df[sel_df['is_selected'] == True]
            sel_false = sel_df[sel_df['is_selected'] != True]
            if not sel_false.empty:
                ax.scatter(sel_false['umap_1'], sel_false['umap_2'], s=18, alpha=0.6, c='orange', marker='s', label='selector (not flagged)')
            if not sel_true.empty:
                ax.scatter(sel_true['umap_1'], sel_true['umap_2'], s=36, alpha=0.9, c='red', edgecolors='k', label='selector (is_selected)')
        else:
            ax.scatter(sel_df['umap_1'], sel_df['umap_2'], s=30, alpha=0.9, c='red', edgecolors='k', label='selector tracks')

    ax.set_xlabel('UMAP 1')
    ax.set_ylabel('UMAP 2')
    ax.set_title(title)
    ax.legend(loc='best')
    out = results_dir / 'combined_umap_selector_highlight.png'
    fig.savefig(out, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f"Saved combined UMAP plot to: {out}")
    # Also create metric-colored UMAPs for all inferred numeric features
    try:
        feature_cols = _infer_feature_columns(df)
        if feature_cols:
            try:
                plot_metrics_on_umap(df, feature_cols, results_dir)
            except Exception as e:
                print(f"Failed to create metric UMAPs: {e}")
    except Exception as e:
        print(f"Failed to infer feature columns for metric UMAPs: {e}")

    return out


def plot_metrics_on_umap(df: pd.DataFrame, feature_cols: list, results_dir: Path):
    """Create a subfolder 'metric_umaps' and plot each metric (feature) colored on the UMAP.

    Rules:
    - If metric contains any negative values -> plot using linear scale.
    - Else (non-negative): compute ratio of max/min among positive values; if ratio > 100 -> use log scale.
      Replace zeros with the smallest positive value when plotting on log scale.
    - Skip features not present or with no finite values.
    """
    out_base = Path(results_dir) / 'metric_umaps'
    out_base.mkdir(parents=True, exist_ok=True)

    if 'umap_1' not in df.columns or 'umap_2' not in df.columns:
        print(f"No UMAP coordinates found on dataframe; skipping metric plots")
        return []

    saved = []
    for feat in feature_cols:
        if feat not in df.columns:
            continue
        vals = pd.to_numeric(df[feat], errors='coerce')
        if vals.dropna().size == 0:
            continue

        has_neg = (vals < 0).any()
        # build mask of points that have finite coordinates and finite values
        coords_finite = np.isfinite(df['umap_1'].values) & np.isfinite(df['umap_2'].values)
        vals_fin = np.isfinite(vals.values)
        mask = coords_finite & vals_fin
        if not mask.any():
            continue

        vals_plot = vals.values.copy()

        scale_type = 'linear'
        norm = None
        cmap = plt.cm.viridis

        if has_neg:
            vmin = np.nanmin(vals_plot[mask])
            vmax = np.nanmax(vals_plot[mask])
            norm = mcolors.Normalize(vmin=vmin, vmax=vmax)
            scale_type = 'linear'
        else:
            pos = vals_plot[mask & (vals_plot > 0)]
            if pos.size == 0:
                # all zeros or NaN: linear with vmin=0, vmax small
                vmin = 0.0
                vmax = np.nanmax(vals_plot[mask]) if np.isfinite(np.nanmax(vals_plot[mask])) else 1.0
                norm = mcolors.Normalize(vmin=vmin, vmax=vmax)
                scale_type = 'linear'
            else:
                vmin_pos = float(np.nanmin(pos))
                vmax_pos = float(np.nanmax(pos))
                if vmax_pos / max(vmin_pos, 1e-300) > 100.0:
                    # use log scale; replace zeros with smallest positive
                    zeros = (vals_plot == 0)
                    if zeros.any():
                        vals_plot[zeros] = vmin_pos
                    norm = mcolors.LogNorm(vmin=vmin_pos, vmax=vmax_pos)
                    scale_type = 'log'
                else:
                    norm = mcolors.Normalize(vmin=vmin_pos, vmax=vmax_pos)
                    scale_type = 'linear'

        # construct scatter using masked indices
        x = df['umap_1'].values[mask]
        y = df['umap_2'].values[mask]
        c = vals_plot[mask]

        fig, ax = plt.subplots(figsize=(8, 6))
        sc = ax.scatter(x, y, c=c, cmap=cmap, norm=norm, s=8, alpha=0.8, edgecolors='none', rasterized=True)
        ax.set_title(f'{feat} ({scale_type})')
        ax.set_xlabel('UMAP 1')
        ax.set_ylabel('UMAP 2')
        cbar = plt.colorbar(sc, ax=ax)
        cbar.set_label(feat)
        safe = _safe_filename(feat)
        outpng = out_base / f'umap_metric_{safe}_{scale_type}.png'
        fig.savefig(outpng, dpi=150, bbox_inches='tight')
        plt.close(fig)
        saved.append(outpng)
        print(f"Saved metric UMAP for {feat} (scale={scale_type}) to: {outpng}")

    return saved


def run_combined_umap(analysis_folder: str, selector_folder: str, results_dir: str = None, random_state: int = 42):
    analysis_folder = Path(analysis_folder)
    selector_folder = Path(selector_folder)
    results_dir = Path(results_dir) if results_dir is not None else (Path.cwd() / 'results' / 'combined_umap')
    results_dir.mkdir(parents=True, exist_ok=True)

    df_main = load_analysis_tracks(analysis_folder)
    df_sel = load_selector_tracks(selector_folder)

    combined, feature_cols = combine_align_features(df_main, df_sel)

    compute_and_attach_umap(combined, feature_cols, random_state=random_state)

    # Plot each metric on UMAP
    try:
        plot_metrics_on_umap(combined, feature_cols, results_dir)
    except Exception as e:
        print(f"Failed to plot metric umaps: {e}")

    # Save combined CSV
    out_csv = results_dir / 'combined_tracks_with_umap.csv'
    combined.to_csv(out_csv, index=False)
    print(f"Saved combined CSV with UMAP coords to: {out_csv}")

    # Plot
    plot_combined_umap(combined, results_dir)

    # --- Multi-level: aggregate to cell and patient levels and compute UMAPs ---
    try:
        df_cells, df_patients = aggregate_cell_patient_levels(combined, feature_cols, analysis_folder)
        compute_umap_for_level(df_cells, 'cell', results_dir, random_state=random_state)
        compute_umap_for_level(df_patients, 'patient', results_dir, random_state=random_state)
    except Exception as e:
        print(f"Multi-level aggregation/UMAP failed: {e}")

    return combined


if __name__ == '__main__':
    # Run UMAP over a list of folders (track-level), colored per-folder and per-subfolder
    repo_root = Path(__file__).parent.parent

    # User-specified folders
    nas_folder = Path(r"\\nasroger.phys.tue.nl\Roger Riera\9 - Receptor mobility perturbations\Paper\DeepSPT_Results\Cetuximab_EGF_Experiments")
    pleural_folder = Path(r"C:\Users\20203080\OneDrive - TU Eindhoven\Documents\Uni\Thesis\Results\Pleural Samples\Analysis")

    # Results directory
    local_results = Path(r"C:\Users\20203080\OneDrive - TU Eindhoven\Documents\Uni\Thesis\Results")
    if local_results.exists():
        results_dir = local_results / 'combined_umap_from_selector_and_multilevel'
    else:
        results_dir = repo_root / 'results' / 'combined_umap_from_selector_and_multilevel'
    results_dir.mkdir(parents=True, exist_ok=True)

    # Additional user folder: Leukemia patient
    leukemia_folder = Path(r"C:\Users\20203080\OneDrive - TU Eindhoven\Documents\Uni\Thesis\Results\Leukemia_split\FLT\Patient 2A")

    sample_1_folder = Path(r"D:\Cetuximab\sample-1")

    folder_list = []
    # add NAS if accessible
    if nas_folder.exists():
        folder_list.append(str(nas_folder))
    else:
        print(f"NAS folder not found (will skip): {nas_folder}")

    # add pleural folder
    if pleural_folder.exists():
        folder_list.append(str(pleural_folder))
    else:
        print(f"Pleural analysis folder not found (will skip): {pleural_folder}")

    # add leukemia folder
    if leukemia_folder.exists():
        folder_list.append(str(leukemia_folder))
    else:
        print(f"Leukemia folder not found (will skip): {leukemia_folder}")

    # if sample_1_folder.exists():
    #     folder_list.append(str(sample_1_folder))
    # else:
    #     print(f"Sample 1 folder not found (will skip): {sample_1_folder}")

    if not folder_list:
        print("No valid folders found to load. Update paths or ensure network drive is mounted.")
    else:
        print(f"Running combined UMAP over folders: {folder_list}")
        # color_subfolders=True will also create a per-subfolder colored UMAP
        combined = run_umap_for_folder_list(folder_list, results_dir=str(results_dir), color_subfolders=True, random_state=42)

        # Create metric-colored UMAPs for inferred numeric features from the combined result
        try:
            feature_cols = _infer_feature_columns(combined)
            if not feature_cols:
                # attempt coercion to numeric for common columns
                for c in combined.columns:
                    if c in _METADATA_COLS:
                        continue
                    try:
                        combined[c] = pd.to_numeric(combined[c], errors='coerce')
                    except Exception:
                        pass
                feature_cols = _infer_feature_columns(combined)

            if feature_cols:
                try:
                    saved = plot_metrics_on_umap(combined, feature_cols, results_dir)
                    if saved:
                        print(f"Saved metric UMAPs to: {results_dir / 'metric_umaps'}")
                except Exception as e:
                    print(f"Failed to plot metric umaps from combined data: {e}")
            else:
                print("No numeric feature columns found in combined data; skipping metric UMAPs")
        except Exception as e:
            print(f"Error while preparing metric UMAPs: {e}")

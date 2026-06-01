"""
Channel-specific UMAP utilities

This module extracts the channel-specific UMAP logic from the KL-focused analysis
and provides two separate experiments:

1) Per-channel recomputed UMAPs (one UMAP per channel trained on that channel's rows)
2) C0-trained UMAP: fit UMAP on C0 (scaled) and transform C1 using the same scaler + reducer

Results (CSVs + PNGs) are written to an output folder. No argparse is used; call
run_channel_umaps(...) programmatically or run the module directly to use the
default example path used elsewhere in the repo.

"""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from utils import setup_plot_style
setup_plot_style('paper')
from matplotlib import colors as mcolors
from sklearn.preprocessing import StandardScaler
from umap import UMAP
from sklearn.decomposition import PCA
import seaborn as sns
from sklearn.neighbors import NearestNeighbors
import scipy.sparse as sp
import scipy.sparse.linalg as spla
from sklearn.manifold import SpectralEmbedding
try:
    import hdbscan as hdb_ext
except Exception:
    hdb_ext = None
import warnings
warnings.filterwarnings('ignore')
from datetime import datetime


def _now():
    return datetime.now().strftime('%Y-%m-%d %H:%M:%S')

# Try to reuse robust data loader and helpers from the KL analysis module when available
try:
    from kl_divergence_focused_analysis import robust_load_all_tracks, safe_extract_concentration, _safe_filename
except Exception:
    robust_load_all_tracks = None
    # Provide small fallback helpers
    def _safe_filename(s: str) -> str:
        if s is None:
            return 'unknown'
        return ''.join(c if c.isalnum() or c in (' ', '_', '-') else '_' for c in str(s)).strip().replace(' ', '_')

    def safe_extract_concentration(condition_str):
        try:
            if condition_str is None or condition_str == '':
                return np.nan
            s = str(condition_str)
            if s.endswith('_Experiment'):
                s = s[:-len('_Experiment')]
            parts = [p for p in s.split('_') if p]
            if not parts:
                return np.nan
            def _extract_from_token(token):
                digits = ''.join([c for c in token if c.isdigit()])
                return digits if digits != '' else None
            chosen_digits = None
            for p in parts:
                d = _extract_from_token(p)
                if d:
                    chosen_digits = d
                    break
            if not chosen_digits:
                return np.nan
            numeric_val = int(chosen_digits)
            if numeric_val == 0:
                return 0.0
            if chosen_digits[0] == '0' and len(chosen_digits) > 1:
                divisor = 10 ** (len(chosen_digits) - 1)
                return float(numeric_val) / float(divisor)
            else:
                return float(numeric_val)
        except Exception:
            return np.nan


def _infer_feature_columns(df):
    meta = {'experiment_condition', 'cell_line', 'cell_id', 'channel', 'source_file', 'source_path', 'source'}
    return [c for c in df.columns if c not in meta and pd.api.types.is_numeric_dtype(df[c])]


def _clean_and_impute(df, feature_cols):
    X = df[feature_cols].replace([np.inf, -np.inf], np.nan).copy()
    for col in feature_cols:
        med = X[col].median(skipna=True)
        X[col] = X[col].fillna(med)
    valid_mask = X.notna().all(axis=1)
    df_clean = df[valid_mask].copy().reset_index(drop=True)
    X_clean = X[valid_mask].values
    return X_clean, df_clean


def run_channel_umaps(base_folder, output_base_dir, random_state=42):
    """Run channel-specific UMAP analyses.

    Args:
        base_folder: path-like where cell-line folders or ROI CSVs live (same as used elsewhere)
        output_base_dir: path-like where results will be written
                    # Attempt HDBSCAN on full normalized data if small enough
                    labels = None
                    try:
                        if n_samples <= 30000:
                            # small enough to cluster directly
                            try:
                                # prefer external hdbscan package if available (often more stable/performance tuned)
                                import hdbscan as _hdb
                                clusterer = _hdb.HDBSCAN(min_cluster_size=min_cluster_size, metric='cosine', core_dist_n_jobs=4)
                                labels = clusterer.fit_predict(X_norm)
                            except Exception:
                                # fallback to sklearn HDBSCAN with tuned parameters to reduce memory
                                clusterer = HDBSCAN(min_cluster_size=min_cluster_size, metric='cosine', algorithm='kd_tree', leaf_size=80)
                                labels = clusterer.fit_predict(X_norm)
                        else:
                            # Large dataset: use landmark (MiniBatchKMeans) + cluster landmarks with HDBSCAN, then assign labels by NN
                            print(f"{_now()} - Large dataset ({n_samples}) - using landmark HDBSCAN strategy")
                            from sklearn.cluster import MiniBatchKMeans
                            n_landmarks = min(5000, max(1000, n_samples // 10))
                            print(f"{_now()} - Computing {n_landmarks} landmarks via MiniBatchKMeans")
                            mbk = MiniBatchKMeans(n_clusters=n_landmarks, random_state=0, batch_size=10000)
                            landmarks = mbk.fit_predict(X_norm)
                            centers = mbk.cluster_centers_
                            # normalize centers for cosine
                            cnorms = np.linalg.norm(centers, axis=1)
                            centers_norm = centers / (cnorms[:, np.newaxis] + 1e-12)

                            # cluster centers with hdbscan (external preferred)
                            try:
                                import hdbscan as _hdb
                                clusterer_cent = _hdb.HDBSCAN(min_cluster_size=max(5, min_cluster_size//10), metric='cosine', core_dist_n_jobs=4)
                                labels_cent = clusterer_cent.fit_predict(centers_norm)
                            except Exception:
                                clusterer_cent = HDBSCAN(min_cluster_size=max(5, min_cluster_size//10), metric='cosine', algorithm='kd_tree', leaf_size=80)
                                labels_cent = clusterer_cent.fit_predict(centers_norm)

                            # assign labels to full dataset by nearest center (cosine distance via sklearn NearestNeighbors)
                            from sklearn.neighbors import NearestNeighbors
                            nbr = NearestNeighbors(n_neighbors=1, algorithm='auto', metric='cosine').fit(centers_norm)
                            distances, indices = nbr.kneighbors(X_norm)
                            labels = labels_cent[indices[:, 0]]
                            print(f"{_now()} - Landmark HDBSCAN completed; assigned labels from centers")
                    except MemoryError as me:
                        print(f"{_now()} - HDBSCAN ran out of memory: {me}")
                        labels = None
                    except Exception as e:
                        print(f"{_now()} - HDBSCAN attempt failed: {e}")
                        labels = None
        random_state: int for reproducibility
    """
    base_folder = Path(base_folder)
    out_base = Path(output_base_dir)
    out_base.mkdir(parents=True, exist_ok=True)
    chan_dir = out_base / 'channel_umaps'
    chan_dir.mkdir(exist_ok=True)

    # Load all cell-line folders using robust loader when available, otherwise try a simple CSV scan
    cell_line_folders = [d for d in base_folder.glob('*') if d.is_dir()]
    all_dfs = []
    feature_cols = None

    print(f"{_now()} - Starting load of tracks from: {base_folder}")
    if robust_load_all_tracks is not None:
        for cl in cell_line_folders:
            try:
                print(f"{_now()} - Attempting robust load for folder: {cl.name}")
                df_tracks, feature_cols_local, _ = robust_load_all_tracks(cl)
                if df_tracks is None:
                    continue
                all_dfs.append(df_tracks)
                if feature_cols is None:
                    feature_cols = feature_cols_local
            except Exception:
                # fallback: try to read any CSVs under the folder
                print(f"{_now()} - Robust loader failed for {cl.name}, falling back to CSV scan")
                csvs = list(cl.glob('**/*tracks*.csv')) + list(cl.glob('**/ROI_*.csv'))
                for csv in csvs:
                    try:
                        print(f"{_now()} - Reading CSV: {csv}")
                        df = pd.read_csv(csv)
                        df['source_file'] = csv.name
                        df['source_path'] = str(csv)
                        # try to ensure channel is present
                        df = _ensure_channel_column(df)
                        all_dfs.append(df)
                    except Exception as e:
                        print(f"{_now()} - Failed to read {csv}: {e}")
    else:
        # naive scan for ROI CSVs or track feature CSVs
        csvs = list(base_folder.glob('**/*tracks*.csv')) + list(base_folder.glob('**/ROI_*.csv'))
        for csv in csvs:
            try:
                print(f"{_now()} - Reading CSV: {csv}")
                df = pd.read_csv(csv)
                df['source_file'] = csv.name
                df['source_path'] = str(csv)
                df = _ensure_channel_column(df)
                all_dfs.append(df)
            except Exception as e:
                print(f"{_now()} - Failed to read {csv}: {e}")

    if not all_dfs:
        raise FileNotFoundError(f'No track CSVs found under: {base_folder}')

    df_all = pd.concat(all_dfs, ignore_index=True)
    # ensure experiment_condition exists for concentration parsing
    if 'experiment_condition' not in df_all.columns:
        # try to infer from folder names (best-effort)
        df_all['experiment_condition'] = df_all.get('source_file', '').astype(str)

    df_all['concentration'] = df_all['experiment_condition'].apply(safe_extract_concentration)

    # split channels
    df_c0 = df_all[df_all['channel'] == 'C0'].copy()
    df_c1 = df_all[df_all['channel'] == 'C1'].copy()

    # infer feature columns if none provided
    if feature_cols is None:
        feature_cols = _infer_feature_columns(df_all)

    print(f"{_now()} - Loaded total rows: {len(df_all):,}; features: {len(feature_cols)}")

    # Clean and impute
    X_c0, df_c0_clean = _clean_and_impute(df_c0, feature_cols)
    X_c1, df_c1_clean = _clean_and_impute(df_c1, feature_cols)

    # PCA on the whole dataset and biplots for top features
    try:
        print(f"{_now()} - Starting PCA & biplot computation on full dataset")
        X_all, df_all_clean = _clean_and_impute(df_all, feature_cols)
        pca_out_dir = chan_dir / 'pca'
        pca_out_dir.mkdir(parents=True, exist_ok=True)
        compute_pca_and_biplots(df_all_clean, feature_cols, pca_out_dir)
        print(f"{_now()} - PCA & biplot completed and saved to: {pca_out_dir}")
    except Exception as e:
        print(f"{_now()} - PCA & biplot step failed: {e}")

    # Diffusion maps on whole dataset
    try:
        print(f"{_now()} - Starting diffusion map computation (SpectralEmbedding fallback)")
        Xs_all = StandardScaler().fit_transform(X_all)
        diff_out = chan_dir / 'diffusion_maps'
        diff_out.mkdir(parents=True, exist_ok=True)
        dm = compute_diffusion_map(Xs_all, n_components=3, k=min(64, max(10, int(len(Xs_all)/10))))
        # dm: dict with 'components' and 'eigenvalues'
        comps = dm['components']
        df_all_clean['diffu_1'] = comps[:, 0]
        df_all_clean['diffu_2'] = comps[:, 1]
        df_all_clean.to_csv(diff_out / 'df_all_with_diffusion_components.csv', index=False)

        # Plot first two diffusion components colored by concentration and by channel
        try:
            fig, ax = plt.subplots(figsize=(10, 8))
            ax.scatter(df_all_clean['diffu_1'], df_all_clean['diffu_2'], c='lightgray', s=6, alpha=0.5)
            # overlay channel colors
            if 'channel' in df_all_clean.columns:
                for ch, col in [('C0', 'tab:blue'), ('C1', 'tab:orange')]:
                    sub = df_all_clean[df_all_clean['channel'] == ch]
                    if not sub.empty:
                        ax.scatter(sub['diffu_1'], sub['diffu_2'], c=col, s=10, alpha=0.6, label=ch)
                ax.legend()
            ax.set_title('Diffusion Map: component 1 vs 2 (channels highlighted)')
            fig.savefig(diff_out / 'diffusion_components_by_channel.png', dpi=150, bbox_inches='tight')
            plt.close(fig)
        except Exception as e:
            print(f"Failed to plot diffusion components by channel: {e}")

        # run HDBSCAN with cosine metric on original imputed features
        print(f"{_now()} - Running HDBSCAN (cosine) on full dataset")
        hdb_out = diff_out / 'hdbscan'
        hdb_out.mkdir(parents=True, exist_ok=True)
        run_hdbscan_cosine(X_all, df_all_clean, hdb_out, min_cluster_size=50)
        print(f"{_now()} - HDBSCAN (cosine) on full dataset completed")
    except Exception as e:
        print(f"Diffusion map step failed: {e}")

    print(f"C0 valid: {len(X_c0):,}; C1 valid: {len(X_c1):,}")

    # 1) Per-channel recomputed UMAPs (train separate UMAPs per channel)
    perchan_out = chan_dir / 'per_channel'
    perchan_out.mkdir(parents=True, exist_ok=True)
    for label, X, df_chan in (('C0', X_c0, df_c0_clean), ('C1', X_c1, df_c1_clean)):
        try:
            print(f"{_now()} - Starting per-channel UMAP for {label} (rows: {len(X):,})")
            if X is None or len(X) < 10:
                print(f"{_now()} - Skipping per-channel UMAP for {label}: insufficient rows")
                continue
            Xs = StandardScaler().fit_transform(X)
            n_neighbors = min(30, max(5, int(len(Xs) / 50)))
            reducer = UMAP(n_neighbors=n_neighbors, min_dist=0.1, n_components=2, random_state=random_state)
            coords = reducer.fit_transform(Xs)
            df_chan['umap_all_1'] = coords[:, 0]
            df_chan['umap_all_2'] = coords[:, 1]
            csv_out = perchan_out / f'{label}_all_with_umap.csv'
            df_chan.to_csv(csv_out, index=False)

            # Plot colored by concentration if available
            fig, ax = plt.subplots(figsize=(10, 8))
            if 'concentration' in df_chan.columns and not df_chan['concentration'].isna().all():
                conc_vals = df_chan['concentration'].values
                pos = conc_vals[conc_vals > 0]
                cmap = plt.cm.viridis
                if len(pos) > 0:
                    vmin = max(pos.min(), 1e-6)
                    norm = mcolors.LogNorm(vmin=vmin * 0.1, vmax=max(conc_vals.max(), vmin))
                else:
                    norm = mcolors.Normalize(vmin=np.nanmin(conc_vals), vmax=np.nanmax(conc_vals))
                sc = ax.scatter(df_chan['umap_all_1'], df_chan['umap_all_2'], c=_safe_conc_array(df_chan['concentration'].values), cmap=cmap, norm=norm, s=12, alpha=0.8)
                plt.colorbar(sc, ax=ax, label='Concentration (nM)')
            else:
                ax.scatter(df_chan['umap_all_1'], df_chan['umap_all_2'], s=12, alpha=0.8)
            ax.set_title(f'Per-channel UMAP (recomputed) - {label}')
            ax.set_xlabel('UMAP 1')
            ax.set_ylabel('UMAP 2')
            outpng = perchan_out / f'umap_{label}_all_colored_by_conc.png'
            fig.savefig(outpng, dpi=150, bbox_inches='tight')
            plt.close(fig)
            print(f"{_now()} - Saved per-channel UMAP for {label}: {outpng}")
            # Run HDBSCAN on the original imputed features for this channel and overlay on the UMAP
            hdb_dir = perchan_out / 'hdbscan'
            hdb_dir.mkdir(parents=True, exist_ok=True)
            print(f"{_now()} - Running HDBSCAN (cosine) for per-channel {label}")
            run_hdbscan_cosine(X, df_chan, hdb_dir / label, min_cluster_size=50)
            print(f"{_now()} - HDBSCAN (cosine) per-channel {label} completed")
        except Exception as e:
            print(f"Per-channel UMAP failed for {label}: {e}")

    # 2) Train UMAP on C0-scaled and transform C1 (C0-trained UMAP)
    transform_out = chan_dir / 'c0_trained_transform'
    transform_out.mkdir(parents=True, exist_ok=True)
    try:
        if len(X_c0) < 10 or len(X_c1) < 1:
            print("Skipping C0-trained UMAP experiment: insufficient data")
        else:
            scaler = StandardScaler()
            scaler.fit(X_c0)
            X_c0_scaled = scaler.transform(X_c0)
            X_c1_scaled = scaler.transform(X_c1)

            # Fit UMAP on C0 only
            reducer_c0 = UMAP(n_neighbors=min(30, max(5, int(len(X_c0_scaled)/50))), min_dist=0.1, n_components=2, random_state=random_state, metric='cosine')
            coords_c0 = reducer_c0.fit_transform(X_c0_scaled)
            # Transform C1 using the same reducer
            coords_c1_trans = reducer_c0.transform(X_c1_scaled)

            # Assemble combined DataFrame
            df_c0_clean['umap_c0_trained_1'] = coords_c0[:, 0]
            df_c0_clean['umap_c0_trained_2'] = coords_c0[:, 1]
            df_c1_clean['umap_c0_trained_1'] = coords_c1_trans[:, 0]
            df_c1_clean['umap_c0_trained_2'] = coords_c1_trans[:, 1]

            combined = pd.concat([df_c0_clean.assign(channel_label='C0'), df_c1_clean.assign(channel_label='C1')], ignore_index=True)

            # Save CSV
            csv_out = transform_out / 'c0_trained_c0_and_c1_coords.csv'
            combined.to_csv(csv_out, index=False)

            # Plot colored by channel (categorical) and concentration (separate PNGs)
            fig, ax = plt.subplots(figsize=(10, 8))
            ax.scatter(df_c0_clean['umap_c0_trained_1'], df_c0_clean['umap_c0_trained_2'], c='tab:blue', s=18, alpha=0.25, label=f'C0 ({len(df_c0_clean):,})')
            ax.scatter(df_c1_clean['umap_c0_trained_1'], df_c1_clean['umap_c0_trained_2'], c='tab:orange', s=18, alpha=0.6, label=f'C1 ({len(df_c1_clean):,})')
            ax.set_title('C0-trained UMAP: C0 (train) and C1 (transformed) - colored by channel')
            ax.set_xlabel('UMAP 1')
            ax.set_ylabel('UMAP 2')
            ax.legend()
            outpng = transform_out / 'umap_c0_trained_by_channel.png'
            fig.savefig(outpng, dpi=150, bbox_inches='tight')
            plt.close(fig)

            # Color by concentration (single plot, colorbar shared)
            fig, ax = plt.subplots(figsize=(10, 8))
            cmap = plt.cm.viridis
            # combine concentrations with NaNs allowed
            conc_all = combined['concentration'].values
            if np.all(np.isnan(conc_all)):
                # no concentration info
                ax.scatter(combined['umap_c0_trained_1'], combined['umap_c0_trained_2'], s=14, alpha=0.8)
            else:
                pos = conc_all[~np.isnan(conc_all) & (conc_all > 0)]
                if len(pos) > 0:
                    vmin = max(pos.min(), 1e-6)
                    norm = mcolors.LogNorm(vmin=vmin * 0.1, vmax=max(conc_all[~np.isnan(conc_all)].max(), vmin))
                else:
                    norm = mcolors.Normalize(vmin=np.nanmin(conc_all), vmax=np.nanmax(conc_all))

                sc = ax.scatter(combined['umap_c0_trained_1'], combined['umap_c0_trained_2'], c=_safe_conc_array(combined['concentration'].values), cmap=cmap, norm=norm, s=14, alpha=0.8)
                plt.colorbar(sc, ax=ax, label='Concentration (nM)')

            ax.set_title('C0-trained UMAP colored by concentration (C0+C1)')
            ax.set_xlabel('UMAP 1')
            ax.set_ylabel('UMAP 2')
            outpng2 = transform_out / 'umap_c0_trained_colored_by_conc.png'
            fig.savefig(outpng2, dpi=150, bbox_inches='tight')
            plt.close(fig)

            print(f"{_now()} - Saved C0-trained transform outputs: {csv_out}, {outpng}, {outpng2}")
            # Run HDBSCAN on original combined features and overlay on the C0-trained UMAP
            hdb_dir = transform_out / 'hdbscan'
            hdb_dir.mkdir(parents=True, exist_ok=True)
            X_combined = np.vstack([X_c0, X_c1])
            print(f"{_now()} - Running HDBSCAN (cosine) on C0+C1 combined original features")
            run_hdbscan_cosine(X_combined, combined, hdb_dir, min_cluster_size=50)
            # save updated combined with labels
            combined.to_csv(transform_out / 'c0_trained_c0_and_c1_coords_with_hdbscan.csv', index=False)
            print(f"{_now()} - C0-trained HDBSCAN & save completed: {transform_out}")
    except Exception as e:
        print(f"C0-trained UMAP experiment failed: {e}")

    print("Channel-specific UMAP experiments completed.")


def _safe_conc_array(arr):
    arr = np.asarray(arr, dtype=float)
    # replace NaN with np.nan, zeros to small positive for log display
    arr_plot = arr.copy()
    arr_plot = np.where(np.isnan(arr_plot), np.nan, arr_plot)
    arr_plot = np.where(arr_plot == 0, np.nan, arr_plot)
    return arr_plot


def _ensure_channel_column(df: pd.DataFrame) -> pd.DataFrame:
    """Ensure a 'channel' column exists. If missing, try to infer from available
    source/file/folder strings. Normalizes to 'C0' or 'C1' where possible.
    """
    if 'channel' in df.columns:
        # normalize existing channel values
        try:
            df['channel'] = df['channel'].astype(str).str.upper().str.strip()
            df['channel'] = df['channel'].replace({'0': 'C0', '1': 'C1'})
        except Exception:
            pass
        return df

    import re
    # build a combined text field from likely columns
    cols = []
    for c in ('source_path', 'source_file', 'experiment_condition', 'source'):
        if c in df.columns:
            cols.append(df[c].fillna('').astype(str))
    if cols:
        combined = cols[0].copy()
        for c in cols[1:]:
            combined = combined + '|' + c
    else:
        combined = pd.Series([''] * len(df))

    def infer_channel_from_text(s: str):
        s = (s or '').upper()
        # common patterns: ROI_C0, ROI-C1, /C0/, \C1\, C0_ , _C1_
        if re.search(r'\bC0\b|ROI[_\-]?C0|\bC0[_\W]|[_\W]C0\b', s):
            return 'C0'
        if re.search(r'\bC1\b|ROI[_\-]?C1|\bC1[_\W]|[_\W]C1\b', s):
            return 'C1'
        # trailing _0 or _1
        m = re.search(r'[_\-]([01])($|[_\W])', s)
        if m:
            return 'C0' if m.group(1) == '0' else 'C1'
        return np.nan

    df['channel'] = combined.apply(infer_channel_from_text)
    return df



def compute_pca_and_biplots(df, feature_cols, out_dir: Path, n_components=5):
    """Compute PCA on the provided dataframe (using feature_cols) and create biplots
    for the top 5 features by absolute loading on PC1 and PC2.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    X = df[feature_cols].replace([np.inf, -np.inf], np.nan).copy()
    for col in feature_cols:
        med = X[col].median(skipna=True)
        X[col] = X[col].fillna(med)

    scaler = StandardScaler()
    Xs = scaler.fit_transform(X.values)

    pca = PCA(n_components=n_components, random_state=0)
    comps = pca.fit_transform(Xs)

    # Save explained variance
    evr = pca.explained_variance_ratio_
    pd.DataFrame({'pc': [f'PC{i+1}' for i in range(len(evr))], 'explained_variance_ratio': evr}).to_csv(out_dir / 'pca_explained_variance.csv', index=False)

    # Get loadings (features x components)
    loadings = pca.components_.T  # shape: n_features x n_components
    loading_df = pd.DataFrame(loadings, index=feature_cols, columns=[f'PC{i+1}' for i in range(loadings.shape[1])])
    loading_df.to_csv(out_dir / 'pca_loadings.csv')

    # Choose top features by absolute loading magnitude on PC1 (or combined PC1+PC2)
    # We'll select top 5 by sum of abs loadings on PC1 and PC2
    load_strength = np.abs(loading_df['PC1']).values + np.abs(loading_df['PC2']).values
    top_idx = np.argsort(load_strength)[::-1][:5]
    top_features = [feature_cols[i] for i in top_idx]

    # Save top features
    pd.DataFrame({'top_features': top_features}).to_csv(out_dir / 'pca_top5_features.csv', index=False)

    # Create biplots pairwise among the top features (PC-space with feature vectors)
    try:
        _plot_biplot(comps, loading_df, feature_cols, top_features, out_dir)
    except Exception as e:
        print(f"Failed to create biplots: {e}")


def _plot_biplot(pca_scores, loading_df, feature_cols, top_features, out_dir: Path):
    """Create biplots of PC1 vs PC2 and overlay vectors for top features.
    Also create pairwise scatter biplots for top features against each other (feature space projected onto PC axes).
    """
    out_dir = Path(out_dir)
    pc1 = pca_scores[:, 0]
    pc2 = pca_scores[:, 1]

    fig, ax = plt.subplots(figsize=(10, 8))
    ax.scatter(pc1, pc2, s=8, alpha=0.6)
    ax.set_xlabel('PC1')
    ax.set_ylabel('PC2')
    ax.set_title('PCA biplot: PC1 vs PC2 (all samples)')

    # Scale loadings for display
    for feat in top_features:
        vec = loading_df.loc[feat, ['PC1', 'PC2']].values
        ax.arrow(0, 0, vec[0] * max(pc1.std(), pc2.std()) * 3, vec[1] * max(pc1.std(), pc2.std()) * 3,
                 color='r', width=0.002, head_width=0.05)
        ax.text(vec[0] * max(pc1.std(), pc2.std()) * 3.2, vec[1] * max(pc1.std(), pc2.std()) * 3.2, feat, color='r')

    fig_file = out_dir / 'pca_biplot_pc1_pc2.png'
    fig.savefig(fig_file, dpi=200, bbox_inches='tight')
    plt.close(fig)

    # Pairwise biplots between top features: project feature axes into PC space and show scatter of samples colored by feature intensity
    for i in range(len(top_features)):
        for j in range(i+1, len(top_features)):
            f1 = top_features[i]
            f2 = top_features[j]
            fig, ax = plt.subplots(figsize=(9, 7))
            sc = ax.scatter(pca_scores[:, 0], pca_scores[:, 1], c=(loading_df.loc[f1, 'PC1'] * pca_scores[:, 0] + loading_df.loc[f1, 'PC2'] * pca_scores[:, 1]),
                            cmap='coolwarm', s=8, alpha=0.7)
            # overlay vectors for the two features
            v1 = loading_df.loc[f1, ['PC1', 'PC2']].values
            v2 = loading_df.loc[f2, ['PC1', 'PC2']].values
            ax.arrow(0, 0, v1[0] * 3, v1[1] * 3, color='lime', width=0.002, head_width=0.05)
            ax.text(v1[0] * 3.2, v1[1] * 3.2, f1, color='lime')
            ax.arrow(0, 0, v2[0] * 3, v2[1] * 3, color='magenta', width=0.002, head_width=0.05)
            ax.text(v2[0] * 3.2, v2[1] * 3.2, f2, color='magenta')
            ax.set_xlabel('PC1')
            ax.set_ylabel('PC2')
            ax.set_title(f'Biplot PC1 vs PC2 colored by projection on {f1} (with {f2} vector)')
            fig_file = out_dir / f'pca_biplot_{_safe_filename(f1)}_vs_{_safe_filename(f2)}.png'
            fig.savefig(fig_file, dpi=180, bbox_inches='tight')
            plt.close(fig)


def compute_diffusion_map(X, n_components=3, k=32, alpha=0.5, epsilon=None):
    """Fast diffusion-like embedding using SpectralEmbedding only.

    This function uses sklearn.manifold.SpectralEmbedding on a k-NN graph
    to produce a fast, sparse-friendly embedding that approximates diffusion-map
    geometry. The function intentionally avoids dense eigendecomposition fallbacks
    to remain fast on large datasets.

    Returns dict with 'components' (n_samples x n_components) and 'eigenvalues'
    approximated by per-component variance.
    """
    n_samples = X.shape[0]
    n_neighbors = min(k, max(5, int(n_samples / 10)))
    print(f"{_now()} - compute_diffusion_map: SpectralEmbedding n_neighbors={n_neighbors}, n_components={n_components}")

    se = SpectralEmbedding(n_components=n_components, n_neighbors=n_neighbors, random_state=0, n_jobs=-1)
    comps = se.fit_transform(X)
    eigs = np.var(comps, axis=0)
    print(f"{_now()} - compute_diffusion_map: SpectralEmbedding completed")
    return {'components': comps, 'eigenvalues': eigs}


def run_hdbscan_cosine(X_scaled, df_indexed, out_dir: Path, min_cluster_size=50):
    """Run HDBSCAN with cosine metric (via hdbscan package) and save labels/plot.

    If hdbscan package is not available, attempt sklearn-compatible fallback using AgglomerativeClustering.
    """
    out_dir = Path(out_dir)
    print(f"{_now()} - run_hdbscan_cosine: starting HDBSCAN (min_cluster_size={min_cluster_size}) -> {out_dir}")

    # HDBSCAN expects original features; cosine works on l2-normalized data
    n_samples = X_scaled.shape[0]
    n_features = X_scaled.shape[1] if X_scaled.ndim == 2 else 1

    # If dataset is large, reduce dimensionality first to avoid memory blowups.
    max_samples_for_full = 20000
    X_for_clustering = X_scaled
    used_pca = False
    if n_samples > max_samples_for_full:
        print(f"{_now()} - Large dataset detected ({n_samples} samples) — running PCA to reduce dimensionality before HDBSCAN")
        try:
            from sklearn.decomposition import PCA
            n_comp = min(50, max(10, n_features))
            pca = PCA(n_components=n_comp, random_state=0)
            X_for_clustering = pca.fit_transform(X_scaled)
            used_pca = True
            print(f"{_now()} - PCA reduced to {X_for_clustering.shape[1]} components")
        except Exception as e:
            print(f"{_now()} - PCA reduction failed: {e}; proceeding with original features (may fail)")

    # ensure rows are l2-normalized for cosine
    norms = np.linalg.norm(X_for_clustering, axis=1)
    X_norm = X_for_clustering / (norms[:, np.newaxis] + 1e-12)

    # Attempt HDBSCAN; if memory error, fall back to subsampling + label transfer
    try:
        clusterer = HDBSCAN(min_cluster_size=min_cluster_size, metric='cosine')
        labels = clusterer.fit_predict(X_norm)
    except MemoryError as me:
        print(f"{_now()} - HDBSCAN ran out of memory: {me}")
        labels = None
    except Exception as e:
        # some HDBSCAN implementations may attempt large allocations; capture any failure
        print(f"{_now()} - HDBSCAN failed: {e}")
        labels = None

    if labels is None:
        # fallback: cluster a random subsample and assign labels to remainder using nearest neighbor
        subsample_size = min(max_samples_for_full, n_samples)
        rng = np.random.RandomState(0)
        idx_sub = rng.choice(n_samples, size=subsample_size, replace=False)
        X_sub = X_norm[idx_sub]
        print(f"{_now()} - Falling back to subsample clustering on {subsample_size} points")
        try:
            clusterer_sub = HDBSCAN(min_cluster_size=min_cluster_size, metric='cosine')
            labels_sub = clusterer_sub.fit_predict(X_sub)
            # assign labels: for each full point, find nearest neighbor in subsample and inherit its label
            from sklearn.neighbors import NearestNeighbors
            nbr = NearestNeighbors(n_neighbors=1, algorithm='auto', metric='cosine').fit(X_sub)
            distances, indices = nbr.kneighbors(X_norm)
            labels = labels_sub[indices[:, 0]]
            print(f"{_now()} - Subsample HDBSCAN completed and labels transferred")
        except Exception as e:
            print(f"{_now()} - Subsample HDBSCAN fallback also failed: {e}; assigning noise labels (-1)")
            labels = np.array([-1] * n_samples)

    df_indexed['hdbscan_cosine'] = labels
    df_indexed.to_csv(out_dir / 'df_with_hdbscan_cosine.csv', index=False)

    # print summary counts
    unique, counts = np.unique(labels, return_counts=True)
    summary = dict(zip(unique.tolist(), counts.tolist()))
    print(f"{_now()} - HDBSCAN label counts: {summary} (used_pca={used_pca})")

    # plot using first two diffusion or PCA components if available
    # prefer UMAP coordinates for visualization if available
    xcol = None
    ycol = None
    for pref in [('umap_all_1','umap_all_2'), ('umap_c0_trained_1','umap_c0_trained_2'), ('diffu_1','diffu_2'), ('umap_all_1','umap_all_2')]:
        if pref[0] in df_indexed.columns and pref[1] in df_indexed.columns:
            xcol, ycol = pref
            break

    if xcol is not None and ycol is not None:
        fig, ax = plt.subplots(figsize=(10, 8))
        noise = labels == -1
        ax.scatter(df_indexed.loc[noise, xcol], df_indexed.loc[noise, ycol], c='lightgray', s=4, alpha=0.2, label='noise', rasterized=True)
        unique = [l for l in np.unique(labels) if l != -1]
        cmap = plt.get_cmap('tab20')
        for lab in unique:
            mask = labels == lab
            ax.scatter(df_indexed.loc[mask, xcol], df_indexed.loc[mask, ycol], s=8, alpha=0.8, c=[cmap(lab % cmap.N)], label=f'cluster {lab}', rasterized=True)
        ax.set_title('HDBSCAN (cosine) clusters on UMAP-like coordinates')
        ax.legend(fontsize='small')
        fig.savefig(out_dir / 'hdbscan_cosine_clusters_on_umap.png', dpi=180, bbox_inches='tight')
        plt.close(fig)

    print(f"{_now()} - Saved HDBSCAN (cosine) labels and plot to: {out_dir}")

if __name__ == '__main__':
    # Default example path used in other scripts; adjust if you want to run locally
    default_base = r"\\nasroger.phys.tue.nl\Roger Riera\9 - Receptor mobility perturbations\Paper\DeepSPT_Results\Cetuximab_EGF_Experiments"
    default_out = r"C:\Users\20203080\OneDrive - TU Eindhoven\Documents\Uni\Thesis\Results\channel_umaps"
    run_channel_umaps(default_base, default_out)

    # Also ensure PCA, diffusion maps and HDBSCAN are run on the full dataset from __main__
    try:
        base = Path(default_base)
        # load CSVs similarly to run_channel_umaps
        dfs = []
        if 'robust_load_all_tracks' in globals() and robust_load_all_tracks is not None:
            # try to load each top-level cell-line folder
            for cl in [d for d in base.glob('*') if d.is_dir()]:
                try:
                    df_tmp, feat_tmp, _ = robust_load_all_tracks(cl)
                    dfs.append(df_tmp)
                    feature_cols = feat_tmp if 'feature_cols' not in locals() else feature_cols
                except Exception:
                    # fallback to scanning CSVs
                    for csv in cl.glob('**/*tracks*.csv'):
                        try:
                            dfs.append(pd.read_csv(csv))
                        except Exception:
                            pass
        else:
            for csv in base.glob('**/*tracks*.csv'):
                try:
                    dfs.append(pd.read_csv(csv))
                except Exception:
                    pass

        if dfs:
            df_all_main = pd.concat(dfs, ignore_index=True)
            if 'feature_cols' not in locals():
                feature_cols = _infer_feature_columns(df_all_main)
            pca_dir = Path(default_out) / 'channel_umaps' / 'pca_main'
            pca_dir.mkdir(parents=True, exist_ok=True)
            try:
                compute_pca_and_biplots(df_all_main, feature_cols, pca_dir)
            except Exception as e:
                print(f"Main PCA run failed: {e}")

            # Diffusion maps + HDBSCAN
            try:
                X_all_main, _ = _clean_and_impute(df_all_main, feature_cols)
                Xs_all_main = StandardScaler().fit_transform(X_all_main)
                diff_dir = Path(default_out) / 'channel_umaps' / 'diffusion_maps_main'
                diff_dir.mkdir(parents=True, exist_ok=True)
                dm = compute_diffusion_map(Xs_all_main, n_components=3, k=min(64, max(10, int(len(Xs_all_main)/10))))
                comps = dm['components']
                df_all_main['diffu_1'] = comps[:, 0]
                df_all_main['diffu_2'] = comps[:, 1]
                df_all_main.to_csv(diff_dir / 'df_all_with_diffusion_components_main.csv', index=False)
                run_hdbscan_cosine(Xs_all_main, df_all_main, diff_dir / 'hdbscan_main', min_cluster_size=50)
            except Exception as e:
                print(f"Main diffusion/HDBSCAN run failed: {e}")
        else:
            print("Main: no CSVs found to run PCA/diffusion on")
    except Exception as e:
        print(f"__main__ post-run orchestration failed: {e}")

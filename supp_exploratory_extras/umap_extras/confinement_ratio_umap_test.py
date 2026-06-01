"""
Confinement Ratio UMAP Analysis
================================

UMAP clustering using all DeepSPT features including confinement ratio.
Saves figures to paper folder.

Confinement ratio is calculated as:
- Net displacement / total path length
- Higher values = more directed/ballistic motion
- Lower values = more confined/tortuous motion
"""

import sys
from utils.config import data_root
BASE_DATA_PATH = str(data_root())
import os
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
from sklearn.preprocessing import StandardScaler
import umap

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

# Import from utils
from utils import (
    FP_NAMES,
    PATIENT_MUTATIONS,
    load_fingerprint_data,
    load_fingerprints_from_folder,
    setup_plot_style
)
from utils.color_config import (
from thesis.utils.visualization import setup_plot_style, FONT_SIZES
    get_patient_color, 
    get_patient_colormap,
    sort_patients_by_config_order,
    PATIENT_COLORS
)

warnings.filterwarnings('ignore')
setup_plot_style('paper')


def load_cell_level_data(analysis_folder):
    """
    Load cell-level data from fingerprint CSV files.
    
    Parameters:
    -----------
    analysis_folder : str or Path
        Path to the analysis folder containing feature CSV files
        
    Returns:
    --------
    pd.DataFrame : Cell-level data with patient IDs
    """
    print("\n" + "="*80)
    print("LOADING CELL-LEVEL DATA FOR CONFINEMENT ANALYSIS")
    print("="*80)
    
    analysis_path = Path(analysis_folder)
    if not analysis_path.exists():
        raise FileNotFoundError(f"Analysis folder does not exist: {analysis_folder}")
    
    # Load fingerprints from all folders
    print(f"Loading fingerprints from: {analysis_path}")
    
    try:
        df_combined = load_fingerprints_from_folder(analysis_path, recursive=True)
    except Exception as e:
        print(f"Error loading fingerprints: {e}")
        raise
    
    # Extract patient ID from source path (e.g., "...\1A\..." -> "1A")
    # Use PATIENT_COLORS keys which define all valid patient IDs
    def extract_patient_id(source_path):
        parts = Path(source_path).parts
        for part in parts:
            if part in PATIENT_COLORS:
                return part
        return 'Unknown'
    
    if 'source_path' in df_combined.columns:
        df_combined['patient_id'] = df_combined['source_path'].apply(extract_patient_id)
    else:
        print("Warning: Could not extract patient IDs from source_path column")
        df_combined['patient_id'] = 'Unknown'
    
    # Select only features that are available in FP_NAMES
    feature_cols = [col for col in FP_NAMES if col in df_combined.columns]
    
    print(f"\n✓ Total tracks loaded: {len(df_combined)}")
    print(f"  Patients: {df_combined['patient_id'].nunique()}")
    print(f"  Features: {len(feature_cols)}")
    print(f"  Confinement ratio: {'Yes' if 'confinement_ratio' in df_combined.columns else 'No'}")
    
    return df_combined


def compute_umap_embedding(df, feature_cols, n_neighbors=15, min_dist=0.1, random_state=42):
    """
    Compute UMAP embedding for a specific set of features.
    
    Parameters:
    -----------
    df : pd.DataFrame
        Cell-level data
    feature_cols : list
        List of feature columns to use
    n_neighbors : int
        UMAP parameter
    min_dist : float
        UMAP parameter
    random_state : int
        Random seed
        
    Returns:
    --------
    tuple : (X_umap, df_clean)
    """
    print(f"\n  Computing UMAP with {len(feature_cols)} features...")
    
    # Extract features
    X = df[feature_cols].copy()
    
    # Clean data
    X_filled = X.fillna(X.median())
    X_filled = X_filled.replace([np.inf, -np.inf], np.nan)
    X_filled = X_filled.fillna(X_filled.median())
    
    X_clean = X_filled.select_dtypes(include=[np.number])
    finite_mask = np.isfinite(X_clean).all(axis=0)
    X_clean = X_clean.loc[:, finite_mask]
    
    row_finite_mask = np.isfinite(X_clean).all(axis=1)
    X_clean = X_clean.loc[row_finite_mask, :]
    df_clean = df.loc[X_clean.index].copy()
    
    print(f"  Data shape after cleaning: {X_clean.shape}")
    
    # Standardize
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_clean)
    
    # Compute UMAP
    print(f"  Computing UMAP (n_neighbors={n_neighbors}, min_dist={min_dist})...")
    umap_reducer = umap.UMAP(
        n_neighbors=n_neighbors,
        min_dist=min_dist,
        n_components=2,
        random_state=random_state,
        metric='euclidean',
        verbose=False
    )
    X_umap = umap_reducer.fit_transform(X_scaled)
    
    print(f"  ✓ UMAP computed")
    
    return X_umap, df_clean
    print("\n" + "="*80)
    print("LOADING CELL-LEVEL DATA FOR CONFINEMENT ANALYSIS")
    print("="*80)
    
    analysis_path = Path(analysis_folder)
    if not analysis_path.exists():
        raise FileNotFoundError(f"Analysis folder does not exist: {analysis_folder}")
    
    # Search for all all_tracks_features.csv files
    csv_files = list(analysis_path.glob("**/*all_tracks_features*.csv"))
    
    if not csv_files:
        raise FileNotFoundError("No all_tracks_features.csv files found!")
    
    print(f"Found {len(csv_files)} feature CSV files")
    
    # Infer raw data folder if not provided
    if raw_data_folder is None:
        # Try to infer from analysis folder structure
        # E.g., if analysis is .../Results/Leukemia_split/FLT/1A/...
        # then raw data might be in .../Cell lines/1A/FLT/...
        parts = analysis_path.parts
        if 'Results' in parts:
            results_idx = parts.index('Results')
            # Try to find the corresponding raw data folder
            base_path = Path(*parts[:results_idx])
            # Look for common patterns
            for potential_name in ['Leukemia', 'Cell Lines']:
                potential_raw = base_path / potential_name
                if potential_raw.exists():
                    raw_data_folder = potential_raw
                    print(f"Inferred raw data folder: {raw_data_folder}")
                    break
    
    if raw_data_folder:
        raw_data_path = Path(raw_data_folder)
    else:
        raw_data_path = None
        print("Warning: No raw data folder found. Will calculate confinement from features only.")
    
    cell_data = []
    track_level_data = {
        'confinement_ratios': [],  # List of all track confinement ratios
        'confinement_patient_ids': [],  # Patient ID for each track
        'efficiency_values': [],  # List of all track efficiency values
        'efficiency_patient_ids': [],  # Patient ID for each track
    }
    
    for csv_file in csv_files:
        # Extract patient ID and cell/ROI name
        patient_id = extract_patient_id_from_path(csv_file, analysis_path)
        
        # Extract ROI/cell name from filename
        cell_name = csv_file.stem.replace('_all_tracks_features', '').replace('all_tracks_features', '')
        if not cell_name:
            cell_name = f"cell_{csv_file.stem}"
        
        # Create unique cell identifier
        cell_id = f"{patient_id}_{cell_name}"
        
        print(f"Loading {patient_id}/{cell_name}...", end=" ")
        
        # Try to find corresponding raw CSV file
        raw_csv_file = None
        if raw_data_path:
            # Look for the raw CSV in the raw data folder
            # Pattern options:
            # - Leukemia: raw_data_folder/Leukemia/Patient {ID}/{Receptor}/{cell_name}.csv
            #   Example: BASE_DATA_PATH\Patient 1A\FLT\ROIspotsred_1_split.csv
            # - Cell lines: raw_data_folder/Cell lines/Cell line - {cell_line_name}/{Receptor}/{cell_name}.csv
            #   Example: D:\000 - Data Tijmen\Cell lines\Cell line - HL60\FLT\ROIspotsred_1_split.csv
            
            receptor = None
            if 'FLT' in str(csv_file):
                receptor = 'FLT'
            elif 'Tala' in str(csv_file):
                receptor = 'Tala'
            elif 'TIM' in str(csv_file):
                receptor = 'TIM'
            elif 'Vada' in str(csv_file):
                receptor = 'Vada'
            
            if receptor:
                # Get cell line name if patient is a cell line
                cell_line_name = PATIENT_TO_CELL_LINE.get(patient_id, None)
                
                # Try multiple patterns
                potential_paths = []
                
                # Pattern 1: Leukemia folder with Patient prefix
                potential_paths.append(raw_data_path / "Leukemia" / f"Patient {patient_id}" / receptor / f"{cell_name}.csv")
                
                # Pattern 2: Leukemia folder without Patient prefix
                potential_paths.append(raw_data_path / "Leukemia" / patient_id / receptor / f"{cell_name}.csv")
                
                # Pattern 3: Cell lines folder (if mapping exists)
                if cell_line_name:
                    potential_paths.append(raw_data_path / "Cell lines" / f"Cell line - {cell_line_name}" / receptor / f"{cell_name}.csv")
                    potential_paths.append(raw_data_path / "Cell lines" / f"Cell Line - {cell_line_name}" / receptor / f"{cell_name}.csv")
                    potential_paths.append(raw_data_path / "Cell lines" / cell_line_name / receptor / f"{cell_name}.csv")
                
                # Pattern 4: Direct patient/cell line folder
                potential_paths.append(raw_data_path / f"Patient {patient_id}" / receptor / f"{cell_name}.csv")
                potential_paths.append(raw_data_path / patient_id / receptor / f"{cell_name}.csv")
                
                for potential_path in potential_paths:
                    if potential_path.exists():
                        raw_csv_file = potential_path
                        break
        
        # Load the feature CSV
        df = pd.read_csv(csv_file)
        
        if len(df) == 0:
            print("EMPTY - skipping")
            continue
        
        # Check if columns are already named with FP_NAMES (new format)
        if any(col in df.columns for col in FP_NAMES[:5]):
            # New format: columns already named
            feature_cols = [col for col in FP_NAMES if col in df.columns]
            track_features = df[feature_cols].copy()
            
            # Check if confinement_ratio is already in the CSV
            if 'confinement_ratio' in df.columns:
                confinement_ratios = df['confinement_ratio'].values
                print(f"✓ {len(track_features)} tracks loaded with confinement from CSV")
            elif raw_csv_file:
                print(f"calculating confinement from raw data...", end=" ")
                confinement_ratios = load_raw_csv_and_calculate_confinement(raw_csv_file)
            else:
                print(f"using efficiency...", end=" ")
                # Fallback: use efficiency from features
                if 'Efficiency' in track_features.columns:
                    efficiency = track_features['Efficiency'].values
                    confinement_ratios = np.where(efficiency > 0, 1.0 / efficiency, np.nan)
                else:
                    confinement_ratios = np.ones(len(track_features)) * np.nan
            
            # Calculate cell-level statistics
            cell_stats = {
                'cell_id': cell_id,
                'patient_id': patient_id,
                'cell_name': cell_name,
                'n_tracks': len(track_features)
            }
            
            # Calculate mean, median, std for each feature
            for col in track_features.columns:
                clean_values = track_features[col].dropna()
                clean_values = clean_values[np.isfinite(clean_values)]
                
                if len(clean_values) > 0:
                    cell_stats[f'{col}_mean'] = float(clean_values.mean())
                    cell_stats[f'{col}_median'] = float(clean_values.median())
                    cell_stats[f'{col}_std'] = float(clean_values.std()) if len(clean_values) > 1 else 0.0
                else:
                    cell_stats[f'{col}_mean'] = np.nan
                    cell_stats[f'{col}_median'] = np.nan
                    cell_stats[f'{col}_std'] = np.nan
            
            # Add confinement ratio statistics
            clean_conf_ratios = confinement_ratios[np.isfinite(confinement_ratios)]
            if len(clean_conf_ratios) > 0:
                cell_stats['confinement_ratio_mean'] = float(clean_conf_ratios.mean())
                cell_stats['confinement_ratio_median'] = float(np.median(clean_conf_ratios))
                cell_stats['confinement_ratio_std'] = float(clean_conf_ratios.std()) if len(clean_conf_ratios) > 1 else 0.0
            else:
                cell_stats['confinement_ratio_mean'] = np.nan
                cell_stats['confinement_ratio_median'] = np.nan
                cell_stats['confinement_ratio_std'] = np.nan
            
            # Collect track-level confinement ratios
            clean_conf_mask = np.isfinite(confinement_ratios)
            track_level_data['confinement_ratios'].extend(confinement_ratios[clean_conf_mask])
            track_level_data['confinement_patient_ids'].extend([patient_id] * np.sum(clean_conf_mask))
            
            # Collect track-level efficiency values
            if 'Efficiency' in track_features.columns:
                efficiency_values = track_features['Efficiency'].values
                clean_eff_mask = np.isfinite(efficiency_values)
                track_level_data['efficiency_values'].extend(efficiency_values[clean_eff_mask])
                track_level_data['efficiency_patient_ids'].extend([patient_id] * np.sum(clean_eff_mask))
            
            cell_data.append(cell_stats)
            print(f"✓ {len(track_features)} tracks aggregated")
        else:
            print("No features - skipping")
    else:
        print(f"Not enough columns ({df.shape[1]}) - skipping")

    if not cell_data:
        raise ValueError("No valid cell data could be loaded!")
    
    df_cells = pd.DataFrame(cell_data)
    
    # Convert track-level lists to numpy arrays
    track_level_data['confinement_ratios'] = np.array(track_level_data['confinement_ratios'])
    track_level_data['confinement_patient_ids'] = np.array(track_level_data['confinement_patient_ids'])
    track_level_data['efficiency_values'] = np.array(track_level_data['efficiency_values'])
    track_level_data['efficiency_patient_ids'] = np.array(track_level_data['efficiency_patient_ids'])
    
    print(f"\n✓ Total cells loaded: {len(df_cells)}")
    print(f"  Patients: {df_cells['patient_id'].nunique()}")
    print(f"  Features: {len([col for col in df_cells.columns if any(col.endswith(suffix) for suffix in ['_mean', '_median', '_std'])])}")
    print(f"  Track-level confinement ratios: {len(track_level_data['confinement_ratios'])}")
    print(f"  Track-level efficiency values: {len(track_level_data['efficiency_values'])}")
    
    return df_cells, track_level_data


def compute_umap_with_features(df, feature_cols, feature_set_name, n_neighbors=15, min_dist=0.1):
    """
    Compute UMAP embedding for a specific set of features.
    
    Parameters:
    -----------
    df : pd.DataFrame
        Cell-level data
    feature_cols : list
        List of feature columns to use
    feature_set_name : str
        Name of the feature set (for logging)
    n_neighbors : int
        UMAP parameter
    min_dist : float
        UMAP parameter
        
    Returns:
    --------
    tuple : (X_umap, df_clean, feature_cols_used)
    """
    print(f"\n  Computing UMAP with {feature_set_name}...")
    print(f"  Using {len(feature_cols)} features")
    
    # Extract features
    X = df[feature_cols].copy()
    
    # Clean data
    X_filled = X.fillna(X.median())
    X_filled = X_filled.replace([np.inf, -np.inf], np.nan)
    X_filled = X_filled.fillna(X_filled.median())
    
    X_clean = X_filled.select_dtypes(include=[np.number])
    finite_mask = np.isfinite(X_clean).all(axis=0)
    X_clean = X_clean.loc[:, finite_mask]
    
    row_finite_mask = np.isfinite(X_clean).all(axis=1)
    X_clean = X_clean.loc[row_finite_mask, :]
    df_clean = df.loc[X_clean.index].copy()
    
    print(f"  Data shape after cleaning: {X_clean.shape}")
    
    # Standardize
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_clean)
    
    # Compute UMAP
    print(f"  Computing UMAP (n_neighbors={n_neighbors}, min_dist={min_dist})...")
    umap_reducer = umap.UMAP(
        n_neighbors=n_neighbors,
        min_dist=min_dist,
        n_components=2,
        random_state=42,
        metric='euclidean',
        verbose=False
    )
    X_umap = umap_reducer.fit_transform(X_scaled)
    
    print(f"  ✓ UMAP computed")
    
    return X_umap, df_clean, list(X_clean.columns)


def create_comparison_plot(X_umap_all, X_umap_no_conf, df_all, df_no_conf, track_level_data, output_dir=None):
    """
    Create comprehensive comparison plots and save them separately:
    - Set 1 (WITH confinement ratio): 5 plots
      1. UMAP colored by patient
      2. UMAP colored by mutation burden
      3. UMAP colored by confinement ratio values
      4. Histogram of track confinement ratio colored by patient
      5. KDE of track confinement ratio colored by patient
    
    - Set 2 (WITHOUT confinement ratio, using Efficiency instead): 5 plots
      1. UMAP colored by patient
      2. UMAP colored by mutation burden
      3. UMAP colored by efficiency values
      4. Histogram of track efficiency colored by patient
      5. KDE of track efficiency colored by patient
    
    Parameters:
    -----------
    X_umap_all : np.ndarray
        UMAP coordinates WITH confinement ratio
    X_umap_no_conf : np.ndarray
        UMAP coordinates WITHOUT confinement ratio
    df_all : pd.DataFrame
        Dataframe for all features (with metadata)
    df_no_conf : pd.DataFrame
        Dataframe without confinement ratio (with metadata)
    track_level_data : dict
        Dictionary with track-level confinement ratios and efficiency values
        Keys: 'confinement_ratios', 'confinement_patient_ids', 'efficiency_values', 'efficiency_patient_ids'
    output_dir : str or Path, optional
        Directory to save plots. If None, uses default location.
    """
    print("\n  Creating comprehensive comparison plots...")
    
    # Set output directory
    if output_dir is None:
        output_dir = Path(r"C:\Users\20203080\OneDrive - TU Eindhoven\Documents\Uni\Thesis\Results\Paper_Figures\Confinement_UMAPs")
    else:
        output_dir = Path(output_dir)
    
    output_dir.mkdir(parents=True, exist_ok=True)
    print(f"  Saving plots to: {output_dir}")
    
    # Get patient colors (sorted by config order, not alphabetically)
    unique_patients = sort_patients_by_config_order(df_all['patient_id'].unique())
    color_map = get_patient_colormap(unique_patients)
    
    # ========================================================================
    # SET 1: WITH CONFINEMENT RATIO (5 plots)
    # ========================================================================
    print("\n  Creating SET 1: WITH Confinement Ratio (5 plots)...")
    
    # Plot 1: UMAP colored by patient (WITH confinement ratio)
    fig = plt.figure(figsize=(10, 10))
    ax = plt.subplot(111)
    for patient_id in unique_patients:
        mask = df_all['patient_id'] == patient_id
        ax.scatter(
            X_umap_all[mask, 0],
            X_umap_all[mask, 1],
            c=[color_map[patient_id]],
            label=patient_id,
            alpha=0.7,
            s=60,
            edgecolors='black',
            linewidth=0.5
        )
    ax.set_title('Patients', fontsize=FONT_SIZES['subtitle'], fontweight='bold')
    ax.set_xlabel('UMAP 1', fontsize=FONT_SIZES['label'], fontweight='bold')
    ax.set_ylabel('UMAP 2', fontsize=FONT_SIZES['label'], fontweight='bold')
    ax.set_aspect('equal', adjustable='datalim')
    ax.set_xticks([])
    ax.set_yticks([])
    ax.legend(fontsize=FONT_SIZES['annotation'], loc='best', framealpha=0.9, ncol=2 if len(unique_patients) > 10 else 1)
    plt.tight_layout()
    plt.savefig(output_dir / '1_umap_with_conf_by_patient.svg', format='svg', bbox_inches='tight')
    plt.close()
    print("    ✓ Saved: 1_umap_with_conf_by_patient.svg")
    
    # Plot 2: UMAP colored by mutation burden (WITH confinement ratio)
    # Wider figure to accommodate colorbar while keeping plot square
    fig = plt.figure(figsize=(11, 10))
    ax = plt.subplot(111)
    # Get real mutation burden for each patient
    mutation_burden = np.zeros(len(df_all))
    for idx, patient_id in enumerate(df_all['patient_id']):
        if patient_id in PATIENT_MUTATIONS:
            # Count mutations (exclude 'Normal' and 'Post treatment' as these aren't mutations)
            mutations = [m for m in PATIENT_MUTATIONS[patient_id] if m not in ['Normal', 'Post treatment']]
            mutation_burden[idx] = len(mutations)
        else:
            mutation_burden[idx] = 0
    
    scatter = ax.scatter(
        X_umap_all[:, 0],
        X_umap_all[:, 1],
        c=mutation_burden,
        cmap='viridis',  
        alpha=0.7,
        s=60,
        edgecolors='black',
        linewidth=0.5,
        vmin=0,
        vmax=max(5, mutation_burden.max())
    )
    ax.set_title('Mutations', fontsize=FONT_SIZES['subtitle'], fontweight='bold')
    ax.set_xlabel('UMAP 1', fontsize=FONT_SIZES['label'], fontweight='bold')
    ax.set_ylabel('UMAP 2', fontsize=FONT_SIZES['label'], fontweight='bold')
    ax.set_aspect('equal', adjustable='datalim')
    ax.set_xticks([])
    ax.set_yticks([])
    cbar = plt.colorbar(scatter, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label('Count', fontsize=FONT_SIZES['tick'])
    plt.tight_layout()
    plt.savefig(output_dir / '2_umap_with_conf_by_mutations.svg', format='svg', bbox_inches='tight')
    plt.close()
    print("    ✓ Saved: 2_umap_with_conf_by_mutations.svg")
    
    # Plot 3: UMAP colored by confinement ratio (red=low, yellow=high)
    if 'confinement_ratio_mean' in df_all.columns:
        # Wider figure to accommodate colorbar while keeping plot square
        fig = plt.figure(figsize=(11, 10))
        ax = plt.subplot(111)
        conf_values = df_all['confinement_ratio_mean'].values
        # Clip extreme values for better visualization
        conf_values_clipped = np.clip(conf_values, np.nanpercentile(conf_values, 5), np.nanpercentile(conf_values, 95))
        scatter = ax.scatter(
            X_umap_all[:, 0],
            X_umap_all[:, 1],
            c=conf_values_clipped,
            cmap='viridis',  # Reversed: red=low, yellow=high
            alpha=0.7,
            s=60,
            edgecolors='black',
            linewidth=0.5
        )
        ax.set_title('Confinement', fontsize=FONT_SIZES['subtitle'], fontweight='bold')
        ax.set_xlabel('UMAP 1', fontsize=FONT_SIZES['label'], fontweight='bold')
        ax.set_ylabel('UMAP 2', fontsize=FONT_SIZES['label'], fontweight='bold')
        ax.set_aspect('equal', adjustable='datalim')
        ax.set_xticks([])
        ax.set_yticks([])
        cbar = plt.colorbar(scatter, ax=ax, fraction=0.046, pad=0.04)
        cbar.set_label('Ratio', fontsize=FONT_SIZES['tick'])
        plt.tight_layout()
        plt.savefig(output_dir / '3_umap_with_conf_by_confinement.svg', format='svg', bbox_inches='tight')
        plt.close()
        print("    ✓ Saved: 3_umap_with_conf_by_confinement.svg")
    
    # Plot 4: Histogram of track confinement ratio colored by patient (line histogram, normalized per patient)
    if len(track_level_data['confinement_ratios']) > 0:
        fig, ax = plt.subplots(figsize=(10, 10))
        for patient_id in unique_patients:
            patient_mask = track_level_data['confinement_patient_ids'] == patient_id
            patient_conf_data = track_level_data['confinement_ratios'][patient_mask]
            if len(patient_conf_data) > 0:
                counts, bins = np.histogram(patient_conf_data, bins=25)
                # Normalize to max = 1 for this patient
                max_count = counts.max()
                if max_count > 0:
                    counts = counts / max_count
                # Calculate bin centers for line plot
                bin_centers = (bins[:-1] + bins[1:]) / 2
                ax.plot(bin_centers, counts, label=patient_id, 
                       color=color_map[patient_id], linewidth=2.5, alpha=0.8, marker='o', markersize=4)
        ax.set_title('Confinement Ratio (Track-level)', fontsize=FONT_SIZES['subtitle'], fontweight='bold')
        ax.set_xlabel('Confinement Ratio', fontsize=FONT_SIZES['label'], fontweight='bold')
        ax.set_ylabel('Frequency (Normalized per Patient)', fontsize=FONT_SIZES['label'], fontweight='bold')
        ax.set_ylim(0, 1.05)
        ax.legend(fontsize=FONT_SIZES['annotation'], loc='best', framealpha=0.9)
        ax.grid(True, alpha=0.3, linestyle='--', axis='y')
        plt.tight_layout()
        plt.savefig(output_dir / '4_histogram_confinement.svg', format='svg', bbox_inches='tight')
        plt.close()
        print("    ✓ Saved: 4_histogram_confinement.svg")
    
    # Plot 5: KDE of track confinement ratio colored by patient
    if len(track_level_data['confinement_ratios']) > 0:
        fig, ax = plt.subplots(figsize=(10, 10))
        for patient_id in unique_patients:
            patient_mask = track_level_data['confinement_patient_ids'] == patient_id
            patient_conf_data = track_level_data['confinement_ratios'][patient_mask]
            if len(patient_conf_data) > 1:
                try:
                    kde = stats.gaussian_kde(patient_conf_data)
                    x_range = np.linspace(patient_conf_data.min(), patient_conf_data.max(), 200)
                    kde_values = kde(x_range)
                    ax.plot(x_range, kde_values, label=patient_id, 
                            color=color_map[patient_id], linewidth=2, alpha=0.8)
                    ax.fill_between(x_range, kde_values, alpha=0.3, color=color_map[patient_id])
                except:
                    pass
        ax.set_title('Confinement Ratio (Track-level)', fontsize=FONT_SIZES['subtitle'], fontweight='bold')
        ax.set_xlabel('Confinement Ratio', fontsize=FONT_SIZES['label'], fontweight='bold')
        ax.set_ylabel('Density', fontsize=FONT_SIZES['label'], fontweight='bold')
        ax.legend(fontsize=FONT_SIZES['annotation'], loc='best', framealpha=0.9)
        plt.tight_layout()
        plt.savefig(output_dir / '5_kde_confinement.svg', format='svg', bbox_inches='tight')
        plt.close()
        print("    ✓ Saved: 5_kde_confinement.svg")
    
    # ========================================================================
    # SET 2: WITHOUT CONFINEMENT RATIO (using Efficiency instead) (5 plots)
    # ========================================================================
    print("\n  Creating SET 2: WITHOUT Confinement Ratio (using Efficiency) (5 plots)...")
    
    # Plot 6: UMAP colored by patient (without confinement)
    fig = plt.figure(figsize=(10, 10))
    ax = plt.subplot(111)
    for patient_id in unique_patients:
        mask = df_no_conf['patient_id'] == patient_id
        ax.scatter(
            X_umap_no_conf[mask, 0],
            X_umap_no_conf[mask, 1],
            c=[color_map[patient_id]],
            label=patient_id,
            alpha=0.7,
            s=60,
            edgecolors='black',
            linewidth=0.5
        )
    ax.set_title('Patients', fontsize=FONT_SIZES['subtitle'], fontweight='bold')
    ax.set_xlabel('UMAP 1', fontsize=FONT_SIZES['label'], fontweight='bold')
    ax.set_ylabel('UMAP 2', fontsize=FONT_SIZES['label'], fontweight='bold')
    ax.set_aspect('equal', adjustable='datalim')
    ax.set_xticks([])
    ax.set_yticks([])
    ax.legend(fontsize=FONT_SIZES['annotation'], loc='best', framealpha=0.9, ncol=2 if len(unique_patients) > 10 else 1)
    plt.tight_layout()
    plt.savefig(output_dir / '6_umap_no_conf_by_patient.svg', format='svg', bbox_inches='tight')
    plt.close()
    print("    ✓ Saved: 6_umap_no_conf_by_patient.svg")
    
    # Plot 7: UMAP colored by mutation burden (without confinement)
    # Wider figure to accommodate colorbar while keeping plot square
    fig = plt.figure(figsize=(11, 10))
    ax = plt.subplot(111)
    # Get real mutation burden for each patient
    mutation_burden_no_conf = np.zeros(len(df_no_conf))
    for idx, patient_id in enumerate(df_no_conf['patient_id']):
        if patient_id in PATIENT_MUTATIONS:
            # Count mutations (exclude 'Normal' and 'Post treatment' as these aren't mutations)
            mutations = [m for m in PATIENT_MUTATIONS[patient_id] if m not in ['Normal', 'Post treatment']]
            mutation_burden_no_conf[idx] = len(mutations)
        else:
            mutation_burden_no_conf[idx] = 0
    
    scatter = ax.scatter(
        X_umap_no_conf[:, 0],
        X_umap_no_conf[:, 1],
        c=mutation_burden_no_conf,
        cmap='viridis',  # Reversed: red=low, yellow=high (same as confinement/efficiency)
        alpha=0.7,
        s=60,
        edgecolors='black',
        linewidth=0.5,
        vmin=0,
        vmax=max(5, mutation_burden_no_conf.max())
    )
    ax.set_title('Mutations', fontsize=FONT_SIZES['subtitle'], fontweight='bold')
    ax.set_xlabel('UMAP 1', fontsize=FONT_SIZES['label'], fontweight='bold')
    ax.set_ylabel('UMAP 2', fontsize=FONT_SIZES['label'], fontweight='bold')
    ax.set_aspect('equal', adjustable='datalim')
    ax.set_xticks([])
    ax.set_yticks([])
    cbar = plt.colorbar(scatter, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label('Count', fontsize=FONT_SIZES['tick'])
    plt.tight_layout()
    plt.savefig(output_dir / '7_umap_no_conf_by_mutations.svg', format='svg', bbox_inches='tight')
    plt.close()
    print("    ✓ Saved: 7_umap_no_conf_by_mutations.svg")
    
    # Plot 8: UMAP colored by efficiency (red=low, yellow=high)
    # Wider figure to accommodate colorbar while keeping plot square
    if 'Efficiency_mean' in df_no_conf.columns:
        fig = plt.figure(figsize=(11, 10))
        ax = plt.subplot(111)
        eff_values = df_no_conf['Efficiency_mean'].values
        # Clip extreme values for better visualization
        eff_values_clipped = np.clip(eff_values, np.nanpercentile(eff_values, 5), np.nanpercentile(eff_values, 95))
        scatter = ax.scatter(
            X_umap_no_conf[:, 0],
            X_umap_no_conf[:, 1],
            c=eff_values_clipped,
            cmap='viridis',  # Reversed: red=low, yellow=high
            alpha=0.7,
            s=60,
            edgecolors='black',
            linewidth=0.5
        )
        ax.set_title('Efficiency', fontsize=FONT_SIZES['subtitle'], fontweight='bold')
        ax.set_xlabel('UMAP 1', fontsize=FONT_SIZES['label'], fontweight='bold')
        ax.set_ylabel('UMAP 2', fontsize=FONT_SIZES['label'], fontweight='bold')
        ax.set_aspect('equal', adjustable='datalim')
        ax.set_xticks([])
        ax.set_yticks([])
        cbar = plt.colorbar(scatter, ax=ax, fraction=0.046, pad=0.04)
        cbar.set_label('Value', fontsize=FONT_SIZES['tick'])
        plt.tight_layout()
        plt.savefig(output_dir / '8_umap_no_conf_by_efficiency.svg', format='svg', bbox_inches='tight')
        plt.close()
        print("    ✓ Saved: 8_umap_no_conf_by_efficiency.svg")
    
    # Plot 9: Histogram of track efficiency colored by patient (line histogram, normalized per patient)
    if len(track_level_data['efficiency_values']) > 0:
        fig, ax = plt.subplots(figsize=(10, 10))
        for patient_id in unique_patients:
            patient_mask = track_level_data['efficiency_patient_ids'] == patient_id
            patient_eff_data = track_level_data['efficiency_values'][patient_mask]
            if len(patient_eff_data) > 0:
                counts, bins = np.histogram(patient_eff_data, bins=25)
                # Normalize to max = 1 for this patient
                max_count = counts.max()
                if max_count > 0:
                    counts = counts / max_count
                # Calculate bin centers for line plot
                bin_centers = (bins[:-1] + bins[1:]) / 2
                ax.plot(bin_centers, counts, label=patient_id, 
                       color=color_map[patient_id], linewidth=2.5, alpha=0.8, marker='o', markersize=4)
        ax.set_title('Efficiency (Track-level)', fontsize=FONT_SIZES['subtitle'], fontweight='bold')
        ax.set_xlabel('Efficiency', fontsize=FONT_SIZES['label'], fontweight='bold')
        ax.set_ylabel('Frequency (Normalized per Patient)', fontsize=FONT_SIZES['label'], fontweight='bold')
        ax.set_ylim(0, 1.05)
        ax.legend(fontsize=FONT_SIZES['annotation'], loc='best', framealpha=0.9)
        ax.grid(True, alpha=0.3, linestyle='--', axis='y')
        plt.tight_layout()
        plt.savefig(output_dir / '9_histogram_efficiency.svg', format='svg', bbox_inches='tight')
        plt.close()
        print("    ✓ Saved: 9_histogram_efficiency.svg")
    
    # Plot 10: KDE of track efficiency colored by patient
    if len(track_level_data['efficiency_values']) > 0:
        fig, ax = plt.subplots(figsize=(10, 10))
        for patient_id in unique_patients:
            patient_mask = track_level_data['efficiency_patient_ids'] == patient_id
            patient_eff_data = track_level_data['efficiency_values'][patient_mask]
            if len(patient_eff_data) > 1:
                try:
                    kde = stats.gaussian_kde(patient_eff_data)
                    x_range = np.linspace(patient_eff_data.min(), patient_eff_data.max(), 200)
                    kde_values = kde(x_range)
                    ax.plot(x_range, kde_values, label=patient_id, 
                            color=color_map[patient_id], linewidth=2, alpha=0.8)
                    ax.fill_between(x_range, kde_values, alpha=0.3, color=color_map[patient_id])
                except:
                    pass
        ax.set_title('Efficiency (Track-level)', fontsize=FONT_SIZES['subtitle'], fontweight='bold')
        ax.set_xlabel('Efficiency', fontsize=FONT_SIZES['label'], fontweight='bold')
        ax.set_ylabel('Density', fontsize=FONT_SIZES['label'], fontweight='bold')
        ax.legend(fontsize=FONT_SIZES['annotation'], loc='best', framealpha=0.9)
        plt.tight_layout()
        plt.savefig(output_dir / '10_kde_efficiency.svg', format='svg', bbox_inches='tight')
        plt.close()
        print("    ✓ Saved: 10_kde_efficiency.svg")
    
    print(f"\n  ✓ All 10 plots saved to: {output_dir}")
    
    # Print statistics
    print("\n" + "="*80)
    print("MUTATION BURDEN STATISTICS")
    print("="*80)
    
    for patient_id in unique_patients:
        if patient_id in PATIENT_MUTATIONS:
            mutations = [m for m in PATIENT_MUTATIONS[patient_id] if m not in ['Normal', 'Post treatment']]
            mutation_count = len(mutations)
            mutation_list = ', '.join(mutations) if mutations else 'None'
            print(f"{patient_id}: {mutation_count} mutations - {mutation_list}")
        else:
            print(f"{patient_id}: No mutation data available")
    
    print("\n" + "="*80)
    print("TRACK-LEVEL CONFINEMENT RATIO STATISTICS")
    print("="*80)
    
    if len(track_level_data['confinement_ratios']) > 0:
        for patient_id in unique_patients:
            patient_mask = track_level_data['confinement_patient_ids'] == patient_id
            patient_conf = track_level_data['confinement_ratios'][patient_mask]
            if len(patient_conf) > 0:
                mean_conf = patient_conf.mean()
                std_conf = patient_conf.std()
                n_tracks = len(patient_conf)
                print(f"{patient_id}: Mean={mean_conf:.3f}, Std={std_conf:.3f} (n={n_tracks} tracks)")
    
    print("\n" + "="*80)
    print("TRACK-LEVEL EFFICIENCY STATISTICS")
    print("="*80)
    
    if len(track_level_data['efficiency_values']) > 0:
        for patient_id in unique_patients:
            patient_mask = track_level_data['efficiency_patient_ids'] == patient_id
            patient_eff = track_level_data['efficiency_values'][patient_mask]
            if len(patient_eff) > 0:
                mean_eff = patient_eff.mean()
                std_eff = patient_eff.std()
                n_tracks = len(patient_eff)
                print(f"{patient_id}: Mean={mean_eff:.3f}, Std={std_eff:.3f} (n={n_tracks} tracks)")
    
    print("="*80)


def run_confinement_ratio_test(analysis_folder, raw_data_folder=None, cached_data=None):
    """
    Main function to test confinement ratio effects on UMAP.
    
    Parameters:
    -----------
    analysis_folder : str or Path
        Path to analysis folder with CSV files
    raw_data_folder : str or Path, optional
        Path to folder with raw tracking data CSVs
    cached_data : dict, optional
        Dictionary containing cached data from previous run to skip reloading
        Expected keys: 'df_cells', 'X_umap_with', 'X_umap_without', 'df_with_clean', 'df_without_clean', 'track_level_data'
    
    Returns:
    --------
    dict : Cached data that can be reused in subsequent calls
    """
    print("\n" + "="*80)
    print("CONFINEMENT RATIO UMAP TEST")
    print("="*80)
    print(f"Analysis folder: {analysis_folder}")
    if raw_data_folder:
        print(f"Raw data folder: {raw_data_folder}")
    print("\nThis test compares UMAP with vs without a single calculated confinement ratio metric")
    print("Confinement ratio = total path length / net displacement")
    print("(calculated directly from position data)")
    
    # Check if we can use cached data
    if cached_data is not None:
        print("\n" + "="*80)
        print("USING CACHED DATA - SKIPPING DATA LOADING AND UMAP COMPUTATION")
        print("="*80)
        df_cells = cached_data['df_cells']
        X_umap_with = cached_data['X_umap_with']
        X_umap_without = cached_data['X_umap_without']
        df_with_clean = cached_data['df_with_clean']
        df_without_clean = cached_data['df_without_clean']
        track_level_data = cached_data['track_level_data']
    else:
        # Load cell-level data (including calculated confinement ratio from raw data)
        # Also returns track-level data
        df_cells, track_level_data = load_cell_level_data(analysis_folder, raw_data_folder)
        
        # Get all feature columns (with _mean, _median, _std suffixes)
        all_feature_cols = [col for col in df_cells.columns 
                            if any(col.endswith(suffix) for suffix in ['_mean', '_median', '_std'])]
        
        print(f"\nTotal available features: {len(all_feature_cols)}")
        
        # Check if confinement ratio was calculated
        confinement_cols = [col for col in df_cells.columns if 'confinement_ratio' in col]
        print(f"Confinement ratio columns: {confinement_cols}")
        
        if not confinement_cols:
            print("ERROR: No confinement ratio calculated!")
            return None
        
        # Create feature set WITH confinement ratio (all features including it)
        features_with_conf = all_feature_cols.copy()
        
        # Create feature set WITHOUT confinement ratio (exclude it)
        features_without_conf = [col for col in all_feature_cols if 'confinement_ratio' not in col]
        
        print(f"\nFeatures WITH confinement ratio: {len(features_with_conf)}")
        print(f"Features WITHOUT confinement ratio: {len(features_without_conf)}")
        print(f"Difference: {len(features_with_conf) - len(features_without_conf)} confinement ratio features")
        
        # Compute UMAP WITH confinement ratio
        print("\n" + "="*80)
        print("COMPUTING UMAP WITH CONFINEMENT RATIO")
        print("="*80)
        X_umap_with, df_with_clean, _ = compute_umap_with_features(
            df_cells,
            features_with_conf,
            "WITH confinement ratio",
            n_neighbors=min(15, max(5, len(df_cells) // 10)),
            min_dist=0.1
        )
        
        # Compute UMAP WITHOUT confinement ratio
        print("\n" + "="*80)
        print("COMPUTING UMAP WITHOUT CONFINEMENT RATIO")
        print("="*80)
        X_umap_without, df_without_clean, _ = compute_umap_with_features(
            df_cells,
            features_without_conf,
            "WITHOUT confinement ratio",
            n_neighbors=min(15, max(5, len(df_cells) // 10)),
            min_dist=0.1
        )
    
    # Create comparison plots
    print("\n" + "="*80)
    print("CREATING COMPARISON PLOTS")
    print("="*80)
    create_comparison_plot(X_umap_with, X_umap_without, df_with_clean, df_without_clean, track_level_data)
    
    # Summary
    print("\n" + "="*80)
    print("ANALYSIS COMPLETE!")
    print("="*80)
    print("\nINTERPRETATION:")
    print("  - Compare the two UMAPs visually")
    print("  - If clusters change significantly → confinement ratio is important")
    print("  - If clusters stay similar → other features dominate")
    print("\nConfinement ratio measures:")
    print("  - How tortuous/winding a particle's path is")
    print("  - Higher values = more confined/restricted motion")
    print("  - Lower values = more ballistic/directed motion")
    print("="*80)
    
    # Return cached data for reuse
    return {
        'df_cells': df_cells,
        'X_umap_with': X_umap_with,
        'X_umap_without': X_umap_without,
        'df_with_clean': df_with_clean,
        'df_without_clean': df_without_clean,
        'track_level_data': track_level_data
    }


if __name__ == "__main__":
    # Configuration
    ANALYSIS_FOLDER = r"C:\Users\20203080\OneDrive - TU Eindhoven\Documents\Uni\Thesis\Results\Leukemia_split\FLT"
    RAW_DATA_FOLDER = r"D:\000 - Data Tijmen"  # Base folder with Leukemia and Cell lines subfolders
    
    # Global variable to store cached data
    # Set to None to force reload, or keep the returned value to reuse data
    #CACHED_DATA = None
    
    # Run test - first time loads data, subsequent times can reuse cached data
    # Confinement ratio will be calculated from raw position data
    CACHED_DATA = run_confinement_ratio_test(ANALYSIS_FOLDER, RAW_DATA_FOLDER, cached_data=CACHED_DATA)
    
    # To rerun with just plotting changes (no data reload), run again:
    # CACHED_DATA = run_confinement_ratio_test(ANALYSIS_FOLDER, RAW_DATA_FOLDER, cached_data=CACHED_DATA)
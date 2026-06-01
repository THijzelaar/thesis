"""
Per-Cell pval Analysis with Multiple Metric Colorings

This script focuses on individual cell scatter plots of track length vs pval, colored by various motion metrics.

Key Features:
- Load track-level CSV data with ROI/cell identifiers preserved
- Create scatter plots for 10 healthy and 10 unhealthy cells
- Color plots by: t0, t1, t2, perc_ND, perc_SD, perc_DM, perc_CD
- Compare motion patterns between healthy and disease cells
- Generate correlation statistics for each cell
"""

# ============================================================================
# IMPORTS
# ============================================================================
import os, sys, math, glob
from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from utils import setup_plot_style
setup_plot_style('paper')
import seaborn as sns
from scipy import stats
import warnings
import random

warnings.filterwarnings('ignore')
sns.set(style='whitegrid')

_THESIS_ROOT = Path(__file__).resolve().parents[1]
if str(_THESIS_ROOT) not in sys.path:
    sys.path.insert(0, str(_THESIS_ROOT))

try:
    from utils.config import get_output_path, leukemia_split_results
except Exception:
    get_output_path = None
    leukemia_split_results = None

for stream in (sys.stdout, sys.stderr):
    try:
        if hasattr(stream, 'reconfigure'):
            stream.reconfigure(encoding='utf-8', errors='replace')
    except Exception:
        pass


# ============================================================================
# CONFIGURATION
# ============================================================================
if callable(leukemia_split_results):
    BASE_TRACKS_FOLDER = leukemia_split_results()
else:
    BASE_TRACKS_FOLDER = Path(r'C:/Users/20203080/OneDrive - TU Eindhoven/Documents/Uni/Thesis/Results/Leukemia_split')

if callable(get_output_path):
    OUT_DIR = get_output_path('pval_per_cell_analysis')
else:
    OUT_DIR = Path(r'C:/Users/20203080/OneDrive - TU Eindhoven/Documents/Uni/Thesis/Results/pval_per_cell_analysis')

OUT_DIR.mkdir(parents=True, exist_ok=True)

print('Per-Cell pval Analysis Script')
print(f'Output directory: {OUT_DIR}')
print(f'Base tracks folder: {BASE_TRACKS_FOLDER}')


# ============================================================================
# LOAD ALL TRACK-LEVEL CSV FILES WITH ROI IDENTIFIERS PRESERVED
# ============================================================================
# This loads the actual *_all_tracks_features.csv files from the Results folder
# while preserving the ROI/cell identifier information from the folder structure

print('='*70)
print('LOADING TRACK-LEVEL CSV DATA WITH ROI IDENTIFIERS')
print('='*70)

base_folder = BASE_TRACKS_FOLDER

if base_folder.exists():
    print(f'\nScanning {base_folder} for track CSV files...')
    
    all_tracks_list = []
    healthy_tracks_list = []
    unhealthy_tracks_list = []
    
    # Walk through the folder structure: receptor -> Patient X -> ROI folder -> CSV files
    for receptor_folder in sorted(base_folder.glob('*')):
        if not receptor_folder.is_dir():
            continue
        
        receptor_name = receptor_folder.name
        print(f'\n  Receptor: {receptor_name}')
        
        for patient_folder in sorted(receptor_folder.glob('Patient *')):
            if not patient_folder.is_dir():
                continue
            
            patient_name = patient_folder.name
            # Extract patient type from name (last letter: A/B/H)
            patient_type = patient_name[-1] if patient_name and patient_name[-1] in ['A', 'B', 'H'] else '?'
            
            for roi_folder in sorted(patient_folder.glob('ROIspotsred_*_split')):
                if not roi_folder.is_dir():
                    continue
                
                roi_folder_name = roi_folder.name
                
                # Find all_tracks_features CSV files
                csv_files = list(roi_folder.glob('*_all_tracks_features.csv'))
                if not csv_files:
                    csv_files = list(roi_folder.glob('*.csv'))
                
                if not csv_files:
                    continue
                
                csv_file = csv_files[0]
                
                try:
                    # Load the CSV
                    df = pd.read_csv(csv_file)
                    
                    if df.empty:
                        continue
                    
                    # Add metadata columns
                    df['receptor'] = receptor_name
                    df['patient_name'] = patient_name
                    df['patient_type'] = patient_type
                    df['roi_folder'] = roi_folder_name
                    df['roi_id'] = f"{patient_name}_{roi_folder_name}"
                    df['cell_id'] = f"{receptor_name}_{patient_name}_{roi_folder_name}"
                    
                    # Add to appropriate list based on patient type
                    all_tracks_list.append(df)
                    
                    if patient_type == 'H':
                        healthy_tracks_list.append(df)
                    elif patient_type in ['A', 'B']:
                        unhealthy_tracks_list.append(df)
                    
                    print(f'    ✓ Loaded {roi_folder_name}: {len(df)} tracks')
                    
                except Exception as e:
                    print(f'    X Failed to load {csv_file.name}: {e}')
    
    # Concatenate all data
    if all_tracks_list:
        all_cell_data = pd.concat(all_tracks_list, ignore_index=True)
        print(f'\n✓ Total tracks loaded: {len(all_cell_data)}')
        print(f'  Columns: {list(all_cell_data.columns)[:15]}...')
    else:
        all_cell_data = None
        print('\nNo track data found')
    
    if healthy_tracks_list:
        healthy_tracks = pd.concat(healthy_tracks_list, ignore_index=True)
        print(f'\n✓ Healthy tracks: {len(healthy_tracks)} across {healthy_tracks["roi_id"].nunique()} cells')
    else:
        healthy_tracks = pd.DataFrame()
        print('\n⚠ No healthy tracks found')
    
    if unhealthy_tracks_list:
        unhealthy_tracks = pd.concat(unhealthy_tracks_list, ignore_index=True)
        print(f'✓ Unhealthy tracks: {len(unhealthy_tracks)} across {unhealthy_tracks["roi_id"].nunique()} cells')
    else:
        unhealthy_tracks = pd.DataFrame()
        print('⚠ No unhealthy tracks found')
    
    print('\n✓ Track data loading complete with ROI identifiers preserved')
    print(f'  You can now group tracks by "roi_id" or "cell_id" column')
else:
    print(f'Error: BASE_TRACKS_FOLDER does not exist: {base_folder}')
    print('Make sure to run the configuration section first')
    all_cell_data = None
    healthy_tracks = pd.DataFrame()
    unhealthy_tracks = pd.DataFrame()


# ============================================================================
# INDIVIDUAL CELL ANALYSIS: Track Length vs pval - Multi-metric coloring
# ============================================================================

print('='*70)
print('INDIVIDUAL CELL ANALYSIS: Track Length vs pval')
print('Multi-metric coloring')
print('='*70)

n_cells_to_show = 25  # Reduced from 10 to prevent memory issues

# Determine cell identifier column
cell_id_cols = ['roi_id', 'roi_folder', 'roi_name', 'cell_id']
cell_id_col = None

if healthy_tracks is not None and not healthy_tracks.empty:
    for col in cell_id_cols:
        if col in healthy_tracks.columns:
            cell_id_col = col
            break

if cell_id_col is None:
    print('Warning: Could not find ROI/cell identifier column.')
    print('Available columns:', healthy_tracks.columns.tolist() if healthy_tracks is not None else 'None')
else:
    print(f'Using "{cell_id_col}" to identify individual cells')
    
    # Group tracks by cell
    healthy_cell_groups = []
    unhealthy_cell_groups = []
    
    if healthy_tracks is not None and not healthy_tracks.empty:
        for roi_id, group in healthy_tracks.groupby(cell_id_col):
            if len(group) >= 2:
                healthy_cell_groups.append((roi_id, group))
    
    if unhealthy_tracks is not None and not unhealthy_tracks.empty:
        for roi_id, group in unhealthy_tracks.groupby(cell_id_col):
            if len(group) >= 2:
                unhealthy_cell_groups.append((roi_id, group))
    
    print(f'\nCells with 2+ tracks:')
    print(f'  Healthy: {len(healthy_cell_groups)}')
    print(f'  Unhealthy: {len(unhealthy_cell_groups)}')
    
    # Sample cells
    n_healthy_show = min(n_cells_to_show, len(healthy_cell_groups))
    n_unhealthy_show = min(n_cells_to_show, len(unhealthy_cell_groups))
    
    if n_healthy_show > 0:
        healthy_cells_to_plot = random.sample(healthy_cell_groups, n_healthy_show)
    else:
        healthy_cells_to_plot = []
    
    if n_unhealthy_show > 0:
        unhealthy_cells_to_plot = random.sample(unhealthy_cell_groups, n_unhealthy_show)
    else:
        unhealthy_cells_to_plot = []
    
    n_total = n_healthy_show + n_unhealthy_show
    print(f'Showing: {n_healthy_show} healthy + {n_unhealthy_show} unhealthy = {n_total} cells')
    
    # Define metrics to color by
    color_metrics = [
        ('t0', 'Time to First Quartile (t0)'),
        ('t1', 'Time to Median (t1)'),
        ('t2', 'Time to Third Quartile (t2)'),
        ('perc_ND', 'Percent Normal Diffusion'),
        ('perc_SD', 'Percent Subdiffusive'),
        ('perc_DM', 'Percent Directed Motion'),
        ('perc_CD', 'Percent Confined Diffusion'),
    ]
    
    # Check which metrics are available
    available_metrics = []
    if healthy_tracks is not None and not healthy_tracks.empty:
        sample_cols = set(healthy_tracks.columns)
    elif unhealthy_tracks is not None and not unhealthy_tracks.empty:
        sample_cols = set(unhealthy_tracks.columns)
    else:
        sample_cols = set()
    
    for metric_col, metric_label in color_metrics:
        if metric_col in sample_cols:
            available_metrics.append((metric_col, metric_label))
    
    print(f'\nAvailable coloring metrics: {len(available_metrics)}')
    for metric, label in available_metrics:
        print(f'  ✓ {label} ({metric})')
    
    if not available_metrics:
        print('\nWarning: No coloring metrics found!')
        available_metrics = color_metrics  # Use all as fallback


# ============================================================================
# CREATE PLOTS FOR EACH METRIC
# ============================================================================
# This may take a while depending on number of available metrics

for metric_col, metric_label in available_metrics:
    if n_total == 0:
        break
    
    print(f'\n{"="*70}')
    print(f'Creating plots colored by: {metric_label}')
    print(f'{"="*70}')
    
    n_cols = 5
    n_rows = (n_total + n_cols - 1) // n_cols
    
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(20, 4*n_rows))
    axes = axes.flatten()
    
    plot_idx = 0
    cell_stats = []
    
    # Plot healthy cells
    for roi_id, cell_tracks in healthy_cells_to_plot:
        try:
            # Check if metric column exists
            if metric_col not in cell_tracks.columns:
                print(f'  Skipping {roi_id}: {metric_col} not found')
                continue
            
            cell_data = cell_tracks[['track_length', 'pval', metric_col]].dropna()
            
            if len(cell_data) < 2:
                continue
            
            ax = axes[plot_idx]
            
            # Create scatter plot colored by metric
            scatter = ax.scatter(cell_data['track_length'], cell_data['pval'], 
                               c=cell_data[metric_col], cmap='viridis',
                               alpha=0.6, s=40, edgecolors='black', linewidth=0.8)
            
            # Add colorbar for first plot only
            if plot_idx == 0:
                cbar = plt.colorbar(scatter, ax=ax, label=metric_label)
                cbar.ax.tick_params(labelsize=7)
            
            # Add trend line if enough points
            if len(cell_data) >= 3:
                z = np.polyfit(cell_data['track_length'], cell_data['pval'], 1)
                p = np.poly1d(z)
                x_trend = np.linspace(cell_data['track_length'].min(), cell_data['track_length'].max(), 100)
                ax.plot(x_trend, p(x_trend), "w--", alpha=0.8, linewidth=2)
                
                r, p_val = stats.pearsonr(cell_data['track_length'], cell_data['pval'])
            else:
                r = np.nan
            
            roi_short = str(roi_id)[:25]
            ax.set_title(f'Healthy {roi_short}\n(n={len(cell_data)}, r={r:.3f})', 
                        fontsize=FONT_SIZES['annotation'], fontweight='bold', color='#2ecc71')
            ax.set_xlabel('Track Length', fontsize=FONT_SIZES['annotation'])
            ax.set_ylabel('pval', fontsize=FONT_SIZES['annotation'])
            ax.set_ylim([0, 1])
            ax.grid(alpha=0.3)
            ax.tick_params(labelsize=6)
            
            cell_stats.append({
                'group': 'Healthy',
                'roi_id': roi_id,
                'metric': metric_col,
                'n_tracks': len(cell_data),
                'correlation_r': r,
                'metric_mean': cell_data[metric_col].mean(),
                'metric_std': cell_data[metric_col].std()
            })
            
            plot_idx += 1
        except Exception as e:
            print(f'  Error with {roi_id}: {e}')
    
    # Plot unhealthy cells
    for roi_id, cell_tracks in unhealthy_cells_to_plot:
        try:
            if metric_col not in cell_tracks.columns:
                continue
            
            cell_data = cell_tracks[['track_length', 'pval', metric_col]].dropna()
            
            if len(cell_data) < 2:
                continue
            
            ax = axes[plot_idx]
            
            scatter = ax.scatter(cell_data['track_length'], cell_data['pval'], 
                               c=cell_data[metric_col], cmap='viridis',
                               alpha=0.6, s=40, edgecolors='black', linewidth=0.8)
            
            if plot_idx == n_healthy_show:
                cbar = plt.colorbar(scatter, ax=ax, label=metric_label)
                cbar.ax.tick_params(labelsize=7)
            
            if len(cell_data) >= 3:
                z = np.polyfit(cell_data['track_length'], cell_data['pval'], 1)
                p = np.poly1d(z)
                x_trend = np.linspace(cell_data['track_length'].min(), cell_data['track_length'].max(), 100)
                ax.plot(x_trend, p(x_trend), "w--", alpha=0.8, linewidth=2)
                
                r, p_val = stats.pearsonr(cell_data['track_length'], cell_data['pval'])
            else:
                r = np.nan
            
            roi_short = str(roi_id)[:25]
            ax.set_title(f'Unhealthy {roi_short}\n(n={len(cell_data)}, r={r:.3f})', 
                        fontsize=FONT_SIZES['annotation'], fontweight='bold', color='#e74c3c')
            ax.set_xlabel('Track Length', fontsize=FONT_SIZES['annotation'])
            ax.set_ylabel('pval', fontsize=FONT_SIZES['annotation'])
            ax.set_ylim([0, 1])
            ax.grid(alpha=0.3)
            ax.tick_params(labelsize=6)
            
            cell_stats.append({
                'group': 'Unhealthy',
                'roi_id': roi_id,
                'metric': metric_col,
                'n_tracks': len(cell_data),
                'correlation_r': r,
                'metric_mean': cell_data[metric_col].mean(),
                'metric_std': cell_data[metric_col].std()
            })
            
            plot_idx += 1
        except Exception as e:
            print(f'  Error with {roi_id}: {e}')
    
    # Hide unused subplots
    for i in range(plot_idx, len(axes)):
        axes[i].axis('off')
    
    safe_metric = metric_col.replace('_', ' ').replace('%', 'perc')
    plt.suptitle(f'Individual Cells: Track Length vs pval\nColored by {metric_label}\n(Healthy n={n_healthy_show}, Unhealthy n={n_unhealthy_show})', 
                fontsize=FONT_SIZES['subtitle'], fontweight='bold')
    plt.tight_layout()
    
    # Save figure
    safe_name = metric_col.replace('_', '_').replace('%', 'perc')
    fig_path = OUT_DIR / f'per_cell_scatter_{safe_name}.png'
    plt.savefig(fig_path, dpi=150, bbox_inches='tight')
    print(f'\n✓ Saved: {fig_path.name}')
    plt.show()
    plt.close()
    
    # Print summary statistics
    if cell_stats:
        df_stats = pd.DataFrame(cell_stats)
        healthy_stats = df_stats[df_stats['group'] == 'Healthy']
        unhealthy_stats = df_stats[df_stats['group'] == 'Unhealthy']
        
        print(f'\nSummary for {metric_label}:')
        if not healthy_stats.empty:
            print(f'\n  Healthy cells (n={len(healthy_stats)}):')
            print(f'    Mean correlation (r): {healthy_stats["correlation_r"].mean():.3f}')
            print(f'    Mean {metric_label}: {healthy_stats["metric_mean"].mean():.4f}')
            print(f'    Std {metric_label}: {healthy_stats["metric_std"].mean():.4f}')
        
        if not unhealthy_stats.empty:
            print(f'\n  Unhealthy cells (n={len(unhealthy_stats)}):')
            print(f'    Mean correlation (r): {unhealthy_stats["correlation_r"].mean():.3f}')
            print(f'    Mean {metric_label}: {unhealthy_stats["metric_mean"].mean():.4f}')
            print(f'    Std {metric_label}: {unhealthy_stats["metric_std"].mean():.4f}')
        
        # Save stats to CSV
        stats_path = OUT_DIR / f'cell_stats_{safe_name}.csv'
        df_stats.to_csv(stats_path, index=False)
        print(f'  Saved stats: {stats_path.name}')

print(f'\n✓ Per-cell analysis complete. Results saved to {OUT_DIR}')


# ============================================================================
# SINGLE CELL MULTI-METRIC ANALYSIS
# ============================================================================
# Create scatterplots of ALL available metrics vs pval for one selected cell

print('\n' + '='*70)
print('SINGLE CELL ANALYSIS: All Available Metrics vs pval')
print('='*70)

# Select a cell (using the first healthy cell for example)
if healthy_cells_to_plot:
    selected_roi_id, selected_cell_data = healthy_cells_to_plot[0]
    cell_type = 'Healthy'
elif unhealthy_cells_to_plot:
    selected_roi_id, selected_cell_data = unhealthy_cells_to_plot[0]
    cell_type = 'Unhealthy'
else:
    print('No cells available for analysis')
    selected_cell_data = None

if selected_cell_data is not None:
    print(f'\nSelected cell: {selected_roi_id} ({cell_type})')
    print(f'Number of tracks: {len(selected_cell_data)}')
    
    # Get ALL available metrics (exclude non-numeric and metadata columns)
    exclude_cols = {'track_length', 'pval', 'receptor', 'patient_name', 'patient_type', 
                    'roi_folder', 'roi_id', 'cell_id', 'Unnamed: 0', 'index'}
    
    all_metrics = []
    for col in selected_cell_data.columns:
        if col not in exclude_cols:
            try:
                # Try to convert to numeric to check if it's a numeric column
                pd.to_numeric(selected_cell_data[col], errors='coerce')
                all_metrics.append(col)
            except:
                pass
    
    # Sort metrics for consistent ordering
    all_metrics = sorted(all_metrics)
    
    print(f'\nFound {len(all_metrics)} numeric metrics:')
    for metric in all_metrics:
        print(f'  • {metric}')
    
    if all_metrics:
        # Create a subplot grid for metrics vs pval
        n_metrics = len(all_metrics)
        n_cols = 4
        n_rows = (n_metrics + n_cols - 1) // n_cols
        
        fig, axes = plt.subplots(n_rows, n_cols, figsize=(18, 5*n_rows), dpi=100)
        axes = axes.flatten() if n_metrics > 1 else [axes]
        
        print(f'\nCreating {n_metrics} scatter plots (all metrics vs pval)...')
        
        # Pre-compute correlations
        correlations = {}
        
        for idx, metric_col in enumerate(all_metrics):
            ax = axes[idx]
            
            # Prepare data
            plot_data = selected_cell_data[['pval', metric_col]].dropna()
            
            if len(plot_data) > 0:
                # Create scatter plot
                scatter = ax.scatter(plot_data[metric_col], plot_data['pval'], 
                                   alpha=0.6, s=50, edgecolors='black', linewidth=0.5,
                                   c=plot_data['pval'], cmap='plasma')
                
                # Add colorbar
                cbar = plt.colorbar(scatter, ax=ax, label='pval')
                cbar.ax.tick_params(labelsize=7)
                
                # Add trend line if enough points
                corr_text = f'n={len(plot_data)}'
                if len(plot_data) >= 3:
                    try:
                        z = np.polyfit(plot_data[metric_col], plot_data['pval'], 1)
                        p = np.poly1d(z)
                        x_trend = np.linspace(plot_data[metric_col].min(), plot_data[metric_col].max(), 50)
                        ax.plot(x_trend, p(x_trend), "r--", alpha=0.8, linewidth=1.5, label='Trend')
                        
                        # Calculate correlation
                        r, p_val = stats.pearsonr(plot_data[metric_col], plot_data['pval'])
                        corr_text = f'r={r:.3f}, p={p_val:.4f}'
                        correlations[metric_col] = (r, p_val)
                    except:
                        pass
                
                ax.set_xlabel(metric_col, fontsize=FONT_SIZES['annotation'], fontweight='bold')
                ax.set_ylabel('pval', fontsize=FONT_SIZES['annotation'], fontweight='bold')
                ax.set_ylim([0, 1])
                ax.set_title(f'{metric_col}\n({corr_text})', fontsize=FONT_SIZES['annotation'], fontweight='bold')
                ax.grid(alpha=0.3, linestyle='--')
                ax.tick_params(labelsize=7)
                
                if metric_col in correlations:
                    r_val = correlations[metric_col][0]
                    print(f'  ✓ {metric_col}: {len(plot_data)} tracks, r={r_val:.3f}')
                else:
                    print(f'  ✓ {metric_col}: {len(plot_data)} tracks')
            else:
                ax.text(0.5, 0.5, 'No data', ha='center', va='center', fontsize=FONT_SIZES['tick'])
                ax.set_title(metric_col, fontsize=FONT_SIZES['annotation'])
        
        # Hide unused subplots
        for i in range(n_metrics, len(axes)):
            axes[i].axis('off')
        
        plt.suptitle(f'Single Cell Analysis: All Metrics vs pval\n{selected_roi_id} ({cell_type}, n={len(selected_cell_data)} tracks)', 
                    fontsize=FONT_SIZES['label'], fontweight='bold', y=0.995)
        plt.tight_layout()
        
        # Save figure
        safe_cell_name = str(selected_roi_id).replace('_', '_').replace('/', '_')[:30]
        fig_path = OUT_DIR / f'single_cell_all_metrics_{safe_cell_name}.png'
        plt.savefig(fig_path, dpi=100, bbox_inches='tight')
        print(f'\n✓ Saved: {fig_path.name}')
        plt.show()
        plt.close()
        
        # Print correlation summary
        if correlations:
            print(f'\nCorrelation Summary:')
            for metric, (r, p_val) in sorted(correlations.items(), key=lambda x: abs(x[1][0]), reverse=True):
                sig = '***' if p_val < 0.001 else '**' if p_val < 0.01 else '*' if p_val < 0.05 else 'ns'
                print(f'  {metric:30s}: r={r:7.3f}, p={p_val:.4f} {sig}')
    else:
        print('No numeric metrics found in this cell')


# ============================================================================
# SINGLE CELL pval DISTRIBUTION HISTOGRAMS
# ============================================================================

print('\n' + '='*70)
print('SINGLE CELL pval DISTRIBUTION HISTOGRAMS')
print('='*70)

# Select cells to analyze
cells_to_analyze = []
if healthy_cells_to_plot:
    cells_to_analyze.extend([(roi_id, cell_data, 'Healthy', '#2ecc71') 
                             for roi_id, cell_data in healthy_cells_to_plot[:n_cells_to_show]])

if unhealthy_cells_to_plot:
    cells_to_analyze.extend([(roi_id, cell_data, 'Unhealthy', '#e74c3c') 
                             for roi_id, cell_data in unhealthy_cells_to_plot[:n_cells_to_show]])

print(f'\nAnalyzing pval distributions for {len(cells_to_analyze)} cells')

# Create histograms for each cell
if cells_to_analyze:
    n_cells = len(cells_to_analyze)
    n_cols = 5
    n_rows = (n_cells + n_cols - 1) // n_cols
    
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(20, 4*n_rows))
    axes = axes.flatten()
    
    hist_stats = []
    
    for plot_idx, (roi_id, cell_data, cell_type, color) in enumerate(cells_to_analyze):
        ax = axes[plot_idx]
        
        # Extract pval data
        pval_data = cell_data['pval'].dropna()
        
        if len(pval_data) > 0:
            # Create histogram
            counts, bins, patches = ax.hist(pval_data, bins=30, color=color, alpha=0.7, 
                                           edgecolor='black', linewidth=0.8)
            
            # Calculate statistics
            mean_pval = pval_data.mean()
            median_pval = pval_data.median()
            std_pval = pval_data.std()
            min_pval = pval_data.min()
            max_pval = pval_data.max()
            
            # Add vertical lines for mean and median
            ax.axvline(mean_pval, color='red', linestyle='--', linewidth=2, 
                      label=f'Mean: {mean_pval:.3f}', alpha=0.8)
            ax.axvline(median_pval, color='blue', linestyle='--', linewidth=2, 
                      label=f'Median: {median_pval:.3f}', alpha=0.8)
            
            # Calculate percentage of tracks with pval < 0.05
            n_significant = (pval_data < 0.05).sum()
            pct_significant = (n_significant / len(pval_data)) * 100
            
            # Title
            roi_short = str(roi_id)[:20]
            ax.set_title(f'{cell_type}: {roi_short}\n(n={len(pval_data)}, sig={pct_significant:.1f}%)', 
                        fontsize=FONT_SIZES['annotation'], fontweight='bold', color=color)
            
            # Labels and formatting
            ax.set_xlabel('pval', fontsize=FONT_SIZES['annotation'])
            ax.set_ylabel('Frequency', fontsize=FONT_SIZES['annotation'])
            ax.set_xlim([0, 1])
            ax.legend(fontsize=FONT_SIZES['annotation'], loc='upper right')
            ax.grid(alpha=0.3, axis='y')
            ax.tick_params(labelsize=7)
            
            # Add significance threshold line
            ax.axvline(0.05, color='orange', linestyle=':', linewidth=2, alpha=0.6, 
                      label='p=0.05')
            
            hist_stats.append({
                'roi_id': roi_id,
                'cell_type': cell_type,
                'n_tracks': len(pval_data),
                'mean_pval': mean_pval,
                'median_pval': median_pval,
                'std_pval': std_pval,
                'min_pval': min_pval,
                'max_pval': max_pval,
                'n_significant': n_significant,
                'pct_significant': pct_significant
            })
            
            print(f'  ✓ {roi_id}: mean={mean_pval:.4f}, median={median_pval:.4f}, {pct_significant:.1f}% p<0.05')
        else:
            ax.text(0.5, 0.5, 'No pval data', ha='center', va='center', fontsize=FONT_SIZES['tick'])
            ax.set_title(f'{cell_type}: {roi_id}', fontsize=FONT_SIZES['annotation'])
    
    # Hide unused subplots
    for i in range(len(cells_to_analyze), len(axes)):
        axes[i].axis('off')
    
    plt.suptitle('Single Cell pval Distribution Histograms', fontsize=FONT_SIZES['subtitle'], fontweight='bold', y=0.995)
    plt.tight_layout()
    
    # Save figure
    fig_path = OUT_DIR / 'pval_distribution_histograms.png'
    plt.savefig(fig_path, dpi=150, bbox_inches='tight')
    print(f'\n✓ Saved: {fig_path.name}')
    plt.show()
    plt.close()
    
    # Save statistics to CSV
    if hist_stats:
        df_hist_stats = pd.DataFrame(hist_stats)
        stats_path = OUT_DIR / 'pval_histogram_statistics.csv'
        df_hist_stats.to_csv(stats_path, index=False)
        print(f'✓ Saved statistics: {stats_path.name}')
        
        # Print summary
        print(f'\n{"="*70}')
        print('pval DISTRIBUTION SUMMARY')
        print(f'{"="*70}')
        
        healthy_stats = df_hist_stats[df_hist_stats['cell_type'] == 'Healthy']
        unhealthy_stats = df_hist_stats[df_hist_stats['cell_type'] == 'Unhealthy']
        
        if not healthy_stats.empty:
            print(f'\nHealthy cells (n={len(healthy_stats)}):')
            print(f'  Mean pval: {healthy_stats["mean_pval"].mean():.4f} ± {healthy_stats["mean_pval"].std():.4f}')
            print(f'  Mean median pval: {healthy_stats["median_pval"].mean():.4f}')
            print(f'  Mean % significant (p<0.05): {healthy_stats["pct_significant"].mean():.2f}%')
            print(f'  Range: {healthy_stats["mean_pval"].min():.4f} - {healthy_stats["mean_pval"].max():.4f}')
        
        if not unhealthy_stats.empty:
            print(f'\nUnhealthy cells (n={len(unhealthy_stats)}):')
            print(f'  Mean pval: {unhealthy_stats["mean_pval"].mean():.4f} ± {unhealthy_stats["mean_pval"].std():.4f}')
            print(f'  Mean median pval: {unhealthy_stats["median_pval"].mean():.4f}')
            print(f'  Mean % significant (p<0.05): {unhealthy_stats["pct_significant"].mean():.2f}%')
            print(f'  Range: {unhealthy_stats["mean_pval"].min():.4f} - {unhealthy_stats["mean_pval"].max():.4f}')
        
        # Statistical test if both groups exist
        if not healthy_stats.empty and not unhealthy_stats.empty:
            t_stat, t_pval = stats.ttest_ind(healthy_stats['mean_pval'], unhealthy_stats['mean_pval'])
            print(f'\nT-test comparing mean pval between groups:')
            print(f'  t-statistic: {t_stat:.4f}')
            print(f'  p-value: {t_pval:.4f}')
            if t_pval < 0.05:
                print(f'  ✓ Significant difference (p < 0.05)')
            else:
                print(f'  No significant difference')
else:
    print('No cells available for histogram analysis')


# ============================================================================
# ALL CELLS ANALYSIS: Tracks of All Cells Against pval
# ============================================================================

print('\n' + '='*70)
print('ALL CELLS ANALYSIS: Tracks of All Cells Against pval')
print('='*70)

# Use all loaded data instead of just sampled cells
if all_cell_data is not None and not all_cell_data.empty:
    print(f'\nAnalyzing all {len(all_cell_data)} tracks across all cells')
    
    # Create plots for each coloring metric
    for metric_col, metric_label in available_metrics:
        print(f'\nCreating plot colored by: {metric_label}')
        
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))
        
        # Prepare healthy cell data
        if healthy_tracks is not None and not healthy_tracks.empty:
            healthy_data = healthy_tracks[['track_length', 'pval', metric_col]].dropna()
        else:
            healthy_data = pd.DataFrame()
        
        # Prepare unhealthy cell data
        if unhealthy_tracks is not None and not unhealthy_tracks.empty:
            unhealthy_data = unhealthy_tracks[['track_length', 'pval', metric_col]].dropna()
        else:
            unhealthy_data = pd.DataFrame()
        
        # Plot healthy cells
        if len(healthy_data) > 0:
            scatter1 = ax1.scatter(healthy_data['track_length'], healthy_data['pval'],
                                  c=healthy_data[metric_col], cmap='viridis',
                                  alpha=0.5, s=30, edgecolors='none')
            cbar1 = plt.colorbar(scatter1, ax=ax1, label=metric_label)
            cbar1.ax.tick_params(labelsize=8)
            
            # Add trend line
            if len(healthy_data) >= 3:
                try:
                    z = np.polyfit(healthy_data['track_length'], healthy_data['pval'], 1)
                    p = np.poly1d(z)
                    x_trend = np.linspace(healthy_data['track_length'].min(), 
                                        healthy_data['track_length'].max(), 100)
                    ax1.plot(x_trend, p(x_trend), "r--", alpha=0.8, linewidth=2.5)
                    
                    r, p_val = stats.pearsonr(healthy_data['track_length'], healthy_data['pval'])
                    corr_text_h = f'r={r:.3f}, p={p_val:.4f}, n={len(healthy_data)}'
                except:
                    corr_text_h = f'n={len(healthy_data)}'
            else:
                corr_text_h = f'n={len(healthy_data)}'
            
            ax1.set_title(f'Healthy Cells: Track Length vs pval\nColored by {metric_label}\n({corr_text_h})',
                         fontsize=FONT_SIZES['label'], fontweight='bold', color='#2ecc71')
        else:
            ax1.text(0.5, 0.5, 'No healthy cell data', ha='center', va='center', fontsize=FONT_SIZES['label'])
            ax1.set_title('Healthy Cells: No Data', fontsize=FONT_SIZES['label'], fontweight='bold')
        
        ax1.set_xlabel('Track Length', fontsize=FONT_SIZES['tick'], fontweight='bold')
        ax1.set_ylabel('pval', fontsize=FONT_SIZES['tick'], fontweight='bold')
        ax1.set_ylim([0, 1])
        ax1.grid(alpha=0.3, linestyle='--')
        ax1.tick_params(labelsize=9)
        
        # Plot unhealthy cells
        if len(unhealthy_data) > 0:
            scatter2 = ax2.scatter(unhealthy_data['track_length'], unhealthy_data['pval'],
                                  c=unhealthy_data[metric_col], cmap='viridis',
                                  alpha=0.5, s=30, edgecolors='none')
            cbar2 = plt.colorbar(scatter2, ax=ax2, label=metric_label)
            cbar2.ax.tick_params(labelsize=8)
            
            # Add trend line
            if len(unhealthy_data) >= 3:
                try:
                    z = np.polyfit(unhealthy_data['track_length'], unhealthy_data['pval'], 1)
                    p = np.poly1d(z)
                    x_trend = np.linspace(unhealthy_data['track_length'].min(), 
                                        unhealthy_data['track_length'].max(), 100)
                    ax2.plot(x_trend, p(x_trend), "r--", alpha=0.8, linewidth=2.5)
                    
                    r, p_val = stats.pearsonr(unhealthy_data['track_length'], unhealthy_data['pval'])
                    corr_text_u = f'r={r:.3f}, p={p_val:.4f}, n={len(unhealthy_data)}'
                except:
                    corr_text_u = f'n={len(unhealthy_data)}'
            else:
                corr_text_u = f'n={len(unhealthy_data)}'
            
            ax2.set_title(f'Unhealthy Cells: Track Length vs pval\nColored by {metric_label}\n({corr_text_u})',
                         fontsize=FONT_SIZES['label'], fontweight='bold', color='#e74c3c')
        else:
            ax2.text(0.5, 0.5, 'No unhealthy cell data', ha='center', va='center', fontsize=FONT_SIZES['label'])
            ax2.set_title('Unhealthy Cells: No Data', fontsize=FONT_SIZES['label'], fontweight='bold')
        
        ax2.set_xlabel('Track Length', fontsize=FONT_SIZES['tick'], fontweight='bold')
        ax2.set_ylabel('pval', fontsize=FONT_SIZES['tick'], fontweight='bold')
        ax2.set_ylim([0, 1])
        ax2.grid(alpha=0.3, linestyle='--')
        ax2.tick_params(labelsize=9)
        
        plt.tight_layout()
        
        # Save figure
        safe_metric = metric_col.replace('_', '_').replace('%', 'perc')
        fig_path = OUT_DIR / f'all_cells_track_length_vs_pval_{safe_metric}.png'
        plt.savefig(fig_path, dpi=150, bbox_inches='tight')
        print(f'  ✓ Saved: {fig_path.name}')
        plt.show()
        plt.close()
    
    print(f'\n✓ All cells analysis complete. Plots saved to {OUT_DIR}')
else:
    print('No data available for all cells analysis')

print(f'\n✓ Analysis complete. Results saved to {OUT_DIR}')

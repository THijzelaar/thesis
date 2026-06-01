#!/usr/bin/env python3
"""
Generate publication-quality SVG visualizations of track splitting statistics.

Creates:
1. Splits per patient barplot (SVG)
2. Track statistics summary figure with multiple subplots (SVG)
3. Distribution of connections removed (PNG - optimized for data-intensive plots)
"""

import pandas as pd
import numpy as np
from pathlib import Path
import matplotlib.pyplot as plt
from utils import setup_plot_style
setup_plot_style('paper')
import matplotlib.patches as mpatches
from matplotlib.backends.backend_svg import FigureCanvasSVG
import seaborn as sns
from thesis.utils.visualization import setup_plot_style, FONT_SIZES

# Use centralized style from utils (setup_plot_style called above)


def load_summary_data(input_folder):
    """Load the summary and details CSV files."""
    input_folder = Path(input_folder)
    
    summary_file = input_folder / "track_splitting_summary.csv"
    details_file = input_folder / "track_splitting_details.csv"
    
    if not summary_file.exists():
        raise FileNotFoundError(f"Summary file not found: {summary_file}")
    
    summary_df = pd.read_csv(summary_file)
    
    details_df = None
    if details_file.exists():
        details_df = pd.read_csv(details_file)
    
    return summary_df, details_df


def assess_split_quality(summary_df, details_df):
    """
    Assess whether splits were "good" (artifacts removed) or "bad" (fast tracks split incorrectly).
    
    Logic:
    - GOOD split: Track split into 2+ pieces. If reconnection didn't happen, it means endpoints
      were far apart or had large time gaps. Suggests artifact/noise.
    - BAD split: Unlikely given the reconnection logic attempts to fix this, but if a track
      with many points becomes many small tracks with few points each, it might be over-split.
    
    Heuristics:
    1. If num_clusters == 2: Likely good (clear separation point)
    2. If num_clusters > 3 and mean_cluster_size < 5: Likely over-split (too fragmented)
    3. If connections_removed > original_length * 0.3: Likely good (significant cleanup)
    4. If mean_cluster_size > 10: Better quality split (preserves tracks)
    """
    
    if details_df is None or len(details_df) == 0:
        return None
    
    quality_scores = []
    
    for idx, row in details_df.iterrows():
        original_length = row['original_length']
        num_clusters = row['num_clusters']
        connections_removed = row['connections_removed']
        
        # Calculate mean cluster size
        import ast
        try:
            cluster_lengths = ast.literal_eval(str(row['cluster_lengths']))
            mean_cluster_size = np.mean(cluster_lengths)
        except:
            mean_cluster_size = original_length / num_clusters
        
        # Scoring: higher is better (good split)
        score = 0
        reasons = []
        
        # Criterion 1: Clear separation (2 clusters)
        if num_clusters == 2:
            score += 2
            reasons.append("clear_separation")
        elif 2 < num_clusters <= 3:
            score += 1
            reasons.append("moderate_separation")
        elif num_clusters > 3:
            score -= 1
            reasons.append("high_fragmentation")
        
        # Criterion 2: Cluster size (mean > 10 is good)
        if mean_cluster_size >= 10:
            score += 2
            reasons.append("large_clusters")
        elif mean_cluster_size >= 5:
            score += 1
            reasons.append("medium_clusters")
        else:
            score -= 1
            reasons.append("small_clusters")
        
        # Criterion 3: Connections removed ratio
        if original_length > 0:
            conn_ratio = connections_removed / original_length
            if conn_ratio > 0.3:
                score += 2
                reasons.append("significant_cleanup")
            elif conn_ratio > 0.1:
                score += 1
                reasons.append("moderate_cleanup")
            else:
                score -= 1
                reasons.append("minimal_cleanup")
        
        # Determine quality category
        if score >= 4:
            quality = "GOOD"
        elif score >= 1:
            quality = "ACCEPTABLE"
        else:
            quality = "BAD"
        
        quality_scores.append({
            'original_track_id': row['original_track_id'],
            'filename': row['filename'],
            'original_length': original_length,
            'num_clusters': num_clusters,
            'mean_cluster_size': mean_cluster_size,
            'connections_removed': connections_removed,
            'quality_score': score,
            'quality': quality,
            'reasons': ','.join(reasons)
        })
    
    return pd.DataFrame(quality_scores)


def plot_percentage_splits_per_patient(summary_df, output_path):
    """Create barplot showing percentage of tracks split per patient."""
    
    # Calculate percentages per patient
    patient_data = summary_df.groupby('patient_id').agg({
        'original_tracks': 'sum',
        'new_tracks_created': 'sum',
    }).reset_index()
    patient_data['pct_splits'] = (patient_data['new_tracks_created'] / patient_data['original_tracks']) * 100
    patient_data = patient_data.sort_values('pct_splits', ascending=False)
    
    # Create figure
    fig, ax = plt.subplots(figsize=(12, 6))
    
    # Create barplot
    colors = ['#FF6B6B' if x > 15 else '#FFD93D' if x > 10 else '#6BCB77' for x in patient_data['pct_splits']]
    bars = ax.bar(range(len(patient_data)), patient_data['pct_splits'], color=colors, edgecolor='black', linewidth=1.5)
    
    # Customize plot
    ax.set_xlabel('Patient ID', fontsize=FONT_SIZES['label'], fontweight='bold')
    ax.set_ylabel('Percentage of Tracks Split (%)', fontsize=FONT_SIZES['label'], fontweight='bold')
    ax.set_title('Track Splitting Percentage per Patient', fontsize=FONT_SIZES['subtitle'], fontweight='bold', pad=20)
    ax.set_xticks(range(len(patient_data)))
    ax.set_xticklabels(patient_data['patient_id'], rotation=45, ha='right')
    ax.set_ylim(0, max(patient_data['pct_splits']) * 1.15)
    
    # Add reference line at mean
    mean_pct = patient_data['pct_splits'].mean()
    ax.axhline(mean_pct, color='red', linestyle='--', linewidth=2, alpha=0.7, label=f'Mean: {mean_pct:.1f}%')
    
    # Add value labels on bars
    for i, (bar, val) in enumerate(zip(bars, patient_data['pct_splits'])):
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height,
                f'{val:.1f}%',
                ha='center', va='bottom', fontsize=FONT_SIZES['annotation'], fontweight='bold')
        
        # Add counts below percentage
        counts = patient_data.iloc[i]
        ax.text(bar.get_x() + bar.get_width()/2., height/2,
                f"{int(counts['new_tracks_created'])}/{int(counts['original_tracks'])}",
                ha='center', va='center', fontsize=FONT_SIZES['annotation'], color='white', fontweight='bold')
    
    # Add grid
    ax.grid(axis='y', alpha=0.3, linestyle='--')
    ax.set_axisbelow(True)
    ax.legend(fontsize=FONT_SIZES['tick'], loc='upper right')
    
    # Add color legend
    from matplotlib.patches import Patch
    legend_elements = [
        Patch(facecolor='#FF6B6B', edgecolor='black', label='High (>15%)'),
        Patch(facecolor='#FFD93D', edgecolor='black', label='Medium (10-15%)'),
        Patch(facecolor='#6BCB77', edgecolor='black', label='Low (<10%)')
    ]
    ax.legend(handles=legend_elements, loc='upper right', fontsize=FONT_SIZES['annotation'])
    
    plt.tight_layout()
    plt.savefig(output_path, format='svg', dpi=300, bbox_inches='tight')
    print(f"✓ Saved: {output_path}")
    plt.close()
    
    return patient_data


def plot_split_quality_assessment(quality_df, output_path):
    """Create visualization of split quality assessment."""
    
    if quality_df is None or len(quality_df) == 0:
        print("⚠ No quality data available")
        return
    
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    
    # ========== A: Quality distribution pie chart ==========
    ax_a = axes[0, 0]
    quality_counts = quality_df['quality'].value_counts()
    colors_pie = {'GOOD': '#6BCB77', 'ACCEPTABLE': '#FFD93D', 'BAD': '#FF6B6B'}
    colors = [colors_pie.get(q, '#999999') for q in quality_counts.index]
    wedges, texts, autotexts = ax_a.pie(quality_counts.values, labels=quality_counts.index, 
                                         autopct='%1.1f%%', colors=colors, startangle=90,
                                         textprops={'fontweight': 'bold', 'fontsize': 10})
    ax_a.set_title('A: Split Quality Distribution', fontsize=FONT_SIZES['label'], fontweight='bold')
    
    # ========== B: Quality vs Original Track Length ==========
    ax_b = axes[0, 1]
    for quality_type in ['GOOD', 'ACCEPTABLE', 'BAD']:
        data = quality_df[quality_df['quality'] == quality_type]
        color = colors_pie.get(quality_type, '#999999')
        ax_b.scatter(data['original_length'], data['num_clusters'], 
                    label=quality_type, s=80, alpha=0.6, color=color, edgecolor='black', linewidth=1)
    ax_b.set_xlabel('Original Track Length (points)', fontsize=FONT_SIZES['label'], fontweight='bold')
    ax_b.set_ylabel('Number of Clusters', fontsize=FONT_SIZES['label'], fontweight='bold')
    ax_b.set_title('B: Split Quality vs Track Characteristics', fontsize=FONT_SIZES['label'], fontweight='bold')
    ax_b.legend(fontsize=FONT_SIZES['annotation'])
    ax_b.grid(alpha=0.3, linestyle='--')
    ax_b.set_axisbelow(True)
    
    # ========== C: Mean Cluster Size by Quality ==========
    ax_c = axes[1, 0]
    quality_stats = quality_df.groupby('quality').agg({
        'mean_cluster_size': 'mean',
        'quality_score': 'mean'
    }).reindex(['GOOD', 'ACCEPTABLE', 'BAD'])
    colors_bar = [colors_pie.get(q, '#999999') for q in quality_stats.index]
    bars = ax_c.bar(range(len(quality_stats)), quality_stats['mean_cluster_size'], 
                   color=colors_bar, edgecolor='black', linewidth=1.5)
    ax_c.set_ylabel('Mean Cluster Size (points)', fontsize=FONT_SIZES['label'], fontweight='bold')
    ax_c.set_title('C: Average Cluster Size by Quality', fontsize=FONT_SIZES['label'], fontweight='bold')
    ax_c.set_xticks(range(len(quality_stats)))
    ax_c.set_xticklabels(quality_stats.index)
    ax_c.grid(axis='y', alpha=0.3, linestyle='--')
    ax_c.set_axisbelow(True)
    for bar, val in zip(bars, quality_stats['mean_cluster_size']):
        height = bar.get_height()
        ax_c.text(bar.get_x() + bar.get_width()/2., height,
                f'{val:.1f}', ha='center', va='bottom', fontsize=FONT_SIZES['tick'], fontweight='bold')
    
    # ========== D: Summary statistics ==========
    ax_d = axes[1, 1]
    ax_d.axis('off')
    
    total_splits = len(quality_df)
    good_pct = (quality_df['quality'] == 'GOOD').sum() / total_splits * 100
    acceptable_pct = (quality_df['quality'] == 'ACCEPTABLE').sum() / total_splits * 100
    bad_pct = (quality_df['quality'] == 'BAD').sum() / total_splits * 100
    
    stats_text = [
        ['Metric', 'Value'],
        ['Total Splits Assessed', f"{total_splits}"],
        ['GOOD Splits', f"{(quality_df['quality'] == 'GOOD').sum()} ({good_pct:.1f}%)"],
        ['ACCEPTABLE Splits', f"{(quality_df['quality'] == 'ACCEPTABLE').sum()} ({acceptable_pct:.1f}%)"],
        ['BAD Splits', f"{(quality_df['quality'] == 'BAD').sum()} ({bad_pct:.1f}%)"],
        ['', ''],
        ['Avg Cluster Size (GOOD)', f"{quality_df[quality_df['quality']=='GOOD']['mean_cluster_size'].mean():.1f} pts"],
        ['Avg Cluster Size (BAD)', f"{quality_df[quality_df['quality']=='BAD']['mean_cluster_size'].mean():.1f} pts"],
    ]
    
    table = ax_d.table(cellText=stats_text, cellLoc='left', loc='center',
                      colWidths=[0.55, 0.45])
    table.auto_set_font_size(False)
    table.set_fontsize(9)
    table.scale(1, 2)
    
    # Style header row
    for i in range(2):
        table[(0, i)].set_facecolor('#40466e')
        table[(0, i)].set_text_props(weight='bold', color='white')
    
    # Style alternating rows
    for i in range(1, len(stats_text)):
        for j in range(2):
            if i % 2 == 0 and i > 0:
                table[(i, j)].set_facecolor('#f0f0f0')
            table[(i, j)].set_edgecolor('black')
            table[(i, j)].set_linewidth(1)
    
    ax_d.set_title('D: Quality Summary Statistics', fontsize=FONT_SIZES['label'], fontweight='bold', pad=20)
    
    fig.suptitle('Track Splitting Quality Assessment', fontsize=FONT_SIZES['annotation'], fontweight='bold', y=0.995)
    
    plt.tight_layout()
    # Save as PNG instead of SVG for better compression
    output_path_png = str(output_path).replace('.svg', '.png')
    plt.savefig(output_path_png, format='png', dpi=150, bbox_inches='tight')
    print(f"✓ Saved: {output_path_png}")
    plt.close()


def plot_example_tracks(quality_df, details_df, input_folder, output_path, num_examples=3):
    """
    Visualize example tracks from each quality category (GOOD, ACCEPTABLE, BAD).
    Shows original track and where it was split.
    """
    
    if quality_df is None or len(quality_df) == 0:
        print("⚠ No quality data available for track visualization")
        return
    
    input_folder = Path(input_folder)
    
    # Create a figure with subplots for each quality category
    fig = plt.figure(figsize=(16, 12))
    gs = fig.add_gridspec(3, num_examples, hspace=0.4, wspace=0.3)
    
    quality_colors = {'GOOD': '#6BCB77', 'ACCEPTABLE': '#FFD93D', 'BAD': '#FF6B6B'}
    
    row_idx = 0
    for quality_type in ['GOOD', 'ACCEPTABLE', 'BAD']:
        # Get examples of this quality
        examples = quality_df[quality_df['quality'] == quality_type].head(num_examples)
        
        for col_idx, (idx, example) in enumerate(examples.iterrows()):
            ax = fig.add_subplot(gs[row_idx, col_idx])
            
            filename = example['filename']
            original_track_id = example['original_track_id']
            
            # Try to load the original CSV file to get track data
            try:
                # Find the CSV file in the input folder
                csv_files = list(input_folder.glob(f"**/{filename}"))
                if not csv_files:
                    # Try without _split suffix
                    base_name = filename.replace('_split', '')
                    csv_files = list(input_folder.glob(f"**/{base_name}"))
                
                if csv_files:
                    csv_file = csv_files[0]
                    df = pd.read_csv(csv_file)
                    
                    # Map column names to standard format
                    col_mapping = {}
                    
                    # Find particle/track ID column
                    particle_col = None
                    for col in ['Track ID', 'particle', 'Particle ID']:
                        if col in df.columns:
                            particle_col = col
                            col_mapping[col] = 'particle'
                            break
                    
                    # Find frame/time column
                    for col in ['Frame', 'frame', 'Time']:
                        if col in df.columns:
                            col_mapping[col] = 'frame'
                            break
                    
                    # Find x coordinate column
                    for col in ['X (nm)', 'x', 'X']:
                        if col in df.columns:
                            col_mapping[col] = 'x'
                            break
                    
                    # Find y coordinate column
                    for col in ['Y (nm)', 'y', 'Y']:
                        if col in df.columns:
                            col_mapping[col] = 'y'
                            break
                    
                    # Rename columns
                    df = df.rename(columns=col_mapping)
                    
                    # Filter to this track
                    if particle_col and 'particle' in df.columns:
                        track_data = df[df['particle'] == original_track_id].copy()
                        
                        if len(track_data) > 0 and 'x' in track_data.columns and 'y' in track_data.columns:
                            # Convert nm to μm if needed
                            if track_data['x'].max() > 100:
                                track_data['x'] = track_data['x'] / 1000
                                track_data['y'] = track_data['y'] / 1000
                            
                            # Plot the track
                            x = track_data['x'].values
                            y = track_data['y'].values
                            
                            # Color by position in sequence
                            colors_track = np.arange(len(x))
                            scatter = ax.scatter(x, y, c=colors_track, cmap='viridis', s=50, edgecolor='black', linewidth=0.5, alpha=0.7)
                            ax.plot(x, y, 'k-', alpha=0.3, linewidth=1)
                            
                            # Highlight start and end
                            ax.plot(x[0], y[0], 'go', markersize=10, label='Start', markeredgecolor='black', markeredgewidth=1)
                            ax.plot(x[-1], y[-1], 'r*', markersize=15, label='End', markeredgecolor='black', markeredgewidth=1)
                            
                            # Calculate and mark split points (large steps)
                            dx = np.diff(x)
                            dy = np.diff(y)
                            step_lengths = np.sqrt(dx**2 + dy**2)
                            threshold = 0.4  # μm
                            split_indices = np.where(step_lengths > threshold)[0] + 1
                            
                            if len(split_indices) > 0:
                                ax.plot(x[split_indices], y[split_indices], 'rx', markersize=12, markeredgewidth=2, label='Split points')
                        
                            ax.set_xlabel('X (μm)', fontsize=FONT_SIZES['annotation'], fontweight='bold')
                            ax.set_ylabel('Y (μm)', fontsize=FONT_SIZES['annotation'], fontweight='bold')
                            
                            title = f"{quality_type} Split\n"
                            title += f"Track ID: {int(original_track_id)}\n"
                            title += f"Length: {example['original_length']} pts → {example['num_clusters']} clusters\n"
                            title += f"Avg cluster: {example['mean_cluster_size']:.1f} pts"
                            
                            ax.set_title(title, fontsize=FONT_SIZES['annotation'], fontweight='bold', 
                                       bbox=dict(boxstyle='round', facecolor=quality_colors[quality_type], alpha=0.3))
                            
                            ax.grid(alpha=0.3, linestyle='--')
                            ax.set_aspect('equal', adjustable='box')
                            
                            if col_idx == num_examples - 1:
                                ax.legend(fontsize=FONT_SIZES['annotation'], loc='upper right')
                        else:
                            ax.text(0.5, 0.5, f'Track {int(original_track_id)}\nnot found', 
                                   ha='center', va='center', transform=ax.transAxes)
                            ax.set_title(f"{quality_type} - Data Error", fontsize=FONT_SIZES['annotation'])
                    else:
                        ax.text(0.5, 0.5, f'File not found:\n{filename}', 
                               ha='center', va='center', transform=ax.transAxes, fontsize=FONT_SIZES['annotation'])
                        ax.set_title(f"{quality_type} - File Error", fontsize=FONT_SIZES['annotation'])
            except Exception as e:
                ax.text(0.5, 0.5, f'Error:\n{str(e)[:50]}', 
                       ha='center', va='center', transform=ax.transAxes, fontsize=FONT_SIZES['annotation'])
                ax.set_title(f"{quality_type} - Error", fontsize=FONT_SIZES['annotation'])
        
        row_idx += 1
    
    fig.suptitle('Example Tracks from Each Quality Category\n(Green=Start, Red*=End, Red X=Split Points)', 
                fontsize=FONT_SIZES['subtitle'], fontweight='bold', y=0.995)
    
    plt.savefig(output_path, format='png', dpi=150, bbox_inches='tight')
    print(f"✓ Saved: {output_path}")
    plt.close()

def plot_splits_per_patient(summary_df, output_path):
    """Create barplot of splits per patient."""
    
    # Extract patient IDs and count splits per patient
    patient_data = summary_df.groupby('patient_id').agg({
        'new_tracks_created': 'sum',
        'filename': 'count'
    }).reset_index()
    patient_data.columns = ['patient_id', 'total_splits', 'num_files']
    patient_data = patient_data.sort_values('total_splits', ascending=False)
    
    # Create figure
    fig, ax = plt.subplots(figsize=(12, 6))
    
    # Create barplot
    colors = plt.cm.Set3(np.linspace(0, 1, len(patient_data)))
    bars = ax.bar(range(len(patient_data)), patient_data['total_splits'], color=colors, edgecolor='black', linewidth=1.5)
    
    # Customize plot
    ax.set_xlabel('Patient ID', fontsize=FONT_SIZES['label'], fontweight='bold')
    ax.set_ylabel('Number of Track Splits', fontsize=FONT_SIZES['label'], fontweight='bold')
    ax.set_title('Track Splitting Statistics per Patient', fontsize=FONT_SIZES['subtitle'], fontweight='bold', pad=20)
    ax.set_xticks(range(len(patient_data)))
    ax.set_xticklabels(patient_data['patient_id'], rotation=45, ha='right')
    
    # Add value labels on bars
    for i, (bar, val) in enumerate(zip(bars, patient_data['total_splits'])):
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height,
                f'{int(val)}',
                ha='center', va='bottom', fontsize=FONT_SIZES['annotation'], fontweight='bold')
        
        # Add number of files below value
        num_files = patient_data.iloc[i]['num_files']
        ax.text(bar.get_x() + bar.get_width()/2., height/2,
                f'({int(num_files)} files)',
                ha='center', va='center', fontsize=FONT_SIZES['annotation'], color='white', fontweight='bold')
    
    # Add grid
    ax.grid(axis='y', alpha=0.3, linestyle='--')
    ax.set_axisbelow(True)
    
    # Add statistics text box
    total_splits = patient_data['total_splits'].sum()
    avg_splits = patient_data['total_splits'].mean()
    stats_text = f'Total Splits: {int(total_splits)}\nAverage per Patient: {avg_splits:.1f}\nNum Patients: {len(patient_data)}'
    ax.text(0.98, 0.97, stats_text, transform=ax.transAxes,
            fontsize=FONT_SIZES['tick'], verticalalignment='top', horizontalalignment='right',
            bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))
    
    plt.tight_layout()
    plt.savefig(output_path, format='svg', dpi=300, bbox_inches='tight')
    print(f"✓ Saved: {output_path}")
    plt.close()
    
    return patient_data


def plot_comprehensive_statistics(summary_df, details_df, output_path):
    """Create comprehensive figure with multiple subplots."""
    
    fig = plt.figure(figsize=(16, 12))
    gs = fig.add_gridspec(3, 3, hspace=0.35, wspace=0.3)
    
    # Calculate overall statistics
    total_original = summary_df['original_tracks'].sum()
    total_final = summary_df['final_tracks'].sum()
    pct_increase_overall = ((total_final - total_original) / total_original) * 100
    
    # ========== A: Original vs Final Tracks ==========
    ax_a = fig.add_subplot(gs[0, 0])
    data_a = pd.DataFrame({
        'Original Tracks': [summary_df['original_tracks'].sum()],
        'Final Tracks': [summary_df['final_tracks'].sum()]
    })
    x_pos = np.arange(len(data_a.columns))
    colors_a = ['#FF6B6B', '#4ECDC4']
    bars_a = ax_a.bar(x_pos, data_a.values[0], color=colors_a, edgecolor='black', linewidth=1.5)
    ax_a.set_ylabel('Number of Tracks', fontsize=FONT_SIZES['label'], fontweight='bold')
    ax_a.set_title('A: Original vs Final Track Count', fontsize=FONT_SIZES['label'], fontweight='bold')
    ax_a.set_xticks(x_pos)
    ax_a.set_xticklabels(data_a.columns)
    ax_a.grid(axis='y', alpha=0.3, linestyle='--')
    ax_a.set_axisbelow(True)
    for bar in bars_a:
        height = bar.get_height()
        ax_a.text(bar.get_x() + bar.get_width()/2., height,
                f'{int(height)}',
                ha='center', va='bottom', fontsize=FONT_SIZES['tick'], fontweight='bold')
    # Add percentage increase
    ax_a.text(0.5, 0.05, f'Increase: {pct_increase_overall:.2f}%', 
             transform=ax_a.transAxes, ha='center', fontsize=FONT_SIZES['annotation'], 
             bbox=dict(boxstyle='round', facecolor='yellow', alpha=0.7), fontweight='bold')
    
    # ========== B: Total Splits and Connections Removed ==========
    ax_b = fig.add_subplot(gs[0, 1])
    total_splits = summary_df['new_tracks_created'].sum()
    total_connections = summary_df['connections_removed'].sum()
    pct_splits = (total_splits / total_original) * 100
    data_b = pd.DataFrame({
        'New Splits': [total_splits],
        'Connections Removed': [total_connections]
    })
    x_pos_b = np.arange(len(data_b.columns))
    colors_b = ['#95E1D3', '#F38181']
    bars_b = ax_b.bar(x_pos_b, data_b.values[0], color=colors_b, edgecolor='black', linewidth=1.5)
    ax_b.set_ylabel('Count', fontsize=FONT_SIZES['label'], fontweight='bold')
    ax_b.set_title('B: Track Splits and Removed Connections', fontsize=FONT_SIZES['label'], fontweight='bold')
    ax_b.set_xticks(x_pos_b)
    ax_b.set_xticklabels(data_b.columns, rotation=15, ha='right')
    ax_b.grid(axis='y', alpha=0.3, linestyle='--')
    ax_b.set_axisbelow(True)
    for bar in bars_b:
        height = bar.get_height()
        ax_b.text(bar.get_x() + bar.get_width()/2., height,
                f'{int(height)}',
                ha='center', va='bottom', fontsize=FONT_SIZES['tick'], fontweight='bold')
    # Add percentage
    ax_b.text(0.5, 0.05, f'Splits: {pct_splits:.2f}% of original', 
             transform=ax_b.transAxes, ha='center', fontsize=FONT_SIZES['annotation'], 
             bbox=dict(boxstyle='round', facecolor='yellow', alpha=0.7), fontweight='bold')
    
    # ========== C: Per-file statistics ==========
    ax_c = fig.add_subplot(gs[0, 2])
    ax_c.hist(summary_df['new_tracks_created'], bins=20, color='#A8D8EA', edgecolor='black', linewidth=1.5)
    ax_c.set_xlabel('Splits per File', fontsize=FONT_SIZES['label'], fontweight='bold')
    ax_c.set_ylabel('Frequency', fontsize=FONT_SIZES['label'], fontweight='bold')
    ax_c.set_title('C: Distribution of Splits per File', fontsize=FONT_SIZES['label'], fontweight='bold')
    ax_c.axvline(summary_df['new_tracks_created'].mean(), color='red', linestyle='--', linewidth=2, label=f"Mean: {summary_df['new_tracks_created'].mean():.1f}")
    ax_c.axvline(summary_df['new_tracks_created'].median(), color='green', linestyle='--', linewidth=2, label=f"Median: {summary_df['new_tracks_created'].median():.1f}")
    ax_c.legend(fontsize=FONT_SIZES['annotation'])
    ax_c.grid(axis='y', alpha=0.3, linestyle='--')
    ax_c.set_axisbelow(True)
    
    # ========== D: Files processed per patient ==========
    ax_d = fig.add_subplot(gs[1, 0])
    patient_counts = summary_df.groupby('patient_id').size().sort_values(ascending=False)
    ax_d.barh(range(len(patient_counts)), patient_counts.values, color='#FFD93D', edgecolor='black', linewidth=1.5)
    ax_d.set_yticks(range(len(patient_counts)))
    ax_d.set_yticklabels(patient_counts.index)
    ax_d.set_xlabel('Number of Files', fontsize=FONT_SIZES['label'], fontweight='bold')
    ax_d.set_title('D: Files Processed per Patient', fontsize=FONT_SIZES['label'], fontweight='bold')
    ax_d.grid(axis='x', alpha=0.3, linestyle='--')
    ax_d.set_axisbelow(True)
    for i, val in enumerate(patient_counts.values):
        ax_d.text(val, i, f' {int(val)}', va='center', fontsize=FONT_SIZES['annotation'], fontweight='bold')
    
    # ========== E: Connections removed per file ==========
    ax_e = fig.add_subplot(gs[1, 1])
    ax_e.scatter(summary_df['original_tracks'], summary_df['connections_removed'], 
                s=100, alpha=0.6, color='#6BCB77', edgecolor='black', linewidth=1)
    ax_e.set_xlabel('Original Tracks', fontsize=FONT_SIZES['label'], fontweight='bold')
    ax_e.set_ylabel('Connections Removed', fontsize=FONT_SIZES['label'], fontweight='bold')
    ax_e.set_title('E: Connections Removed vs Original Tracks', fontsize=FONT_SIZES['label'], fontweight='bold')
    # Add trend line
    z = np.polyfit(summary_df['original_tracks'], summary_df['connections_removed'], 1)
    p = np.poly1d(z)
    ax_e.plot(summary_df['original_tracks'].sort_values(), 
             p(summary_df['original_tracks'].sort_values()), 
             "r--", alpha=0.8, linewidth=2, label='Trend')
    ax_e.legend(fontsize=FONT_SIZES['annotation'])
    ax_e.grid(alpha=0.3, linestyle='--')
    ax_e.set_axisbelow(True)
    
    # ========== F: Track increase ratio ==========
    ax_f = fig.add_subplot(gs[1, 2])
    track_increase = (summary_df['final_tracks'] - summary_df['original_tracks']) / summary_df['original_tracks'] * 100
    ax_f.hist(track_increase, bins=20, color='#FF8B94', edgecolor='black', linewidth=1.5)
    ax_f.set_xlabel('Track Increase (%)', fontsize=FONT_SIZES['label'], fontweight='bold')
    ax_f.set_ylabel('Frequency', fontsize=FONT_SIZES['label'], fontweight='bold')
    ax_f.set_title('F: Distribution of Track Increase', fontsize=FONT_SIZES['label'], fontweight='bold')
    ax_f.axvline(track_increase.mean(), color='blue', linestyle='--', linewidth=2, label=f"Mean: {track_increase.mean():.1f}%")
    ax_f.legend(fontsize=FONT_SIZES['annotation'])
    ax_f.grid(axis='y', alpha=0.3, linestyle='--')
    ax_f.set_axisbelow(True)
    
    # ========== G: Splits per patient (bar) ==========
    ax_g = fig.add_subplot(gs[2, :2])
    patient_splits = summary_df.groupby('patient_id')['new_tracks_created'].sum().sort_values(ascending=False)
    colors_g = plt.cm.Set2(np.linspace(0, 1, len(patient_splits)))
    ax_g.bar(range(len(patient_splits)), patient_splits.values, color=colors_g, edgecolor='black', linewidth=1.5)
    ax_g.set_xticks(range(len(patient_splits)))
    ax_g.set_xticklabels(patient_splits.index, rotation=45, ha='right')
    ax_g.set_ylabel('Total Splits', fontsize=FONT_SIZES['label'], fontweight='bold')
    ax_g.set_title('G: Total Track Splits per Patient', fontsize=FONT_SIZES['label'], fontweight='bold')
    ax_g.grid(axis='y', alpha=0.3, linestyle='--')
    ax_g.set_axisbelow(True)
    for i, val in enumerate(patient_splits.values):
        ax_g.text(i, val, f'{int(val)}', ha='center', va='bottom', fontsize=FONT_SIZES['annotation'], fontweight='bold')
    
    # ========== H: Summary statistics table ==========
    ax_h = fig.add_subplot(gs[2, 2])
    ax_h.axis('off')
    
    stats_summary = [
        ['Metric', 'Value'],
        ['Total Files Processed', f"{len(summary_df)}"],
        ['Total Patients', f"{summary_df['patient_id'].nunique()}"],
        ['Total Original Tracks', f"{summary_df['original_tracks'].sum()}"],
        ['Total Final Tracks', f"{summary_df['final_tracks'].sum()}"],
        ['Total Splits', f"{summary_df['new_tracks_created'].sum()}"],
        ['Track Increase %', f"{pct_increase_overall:.2f}%"],
        ['Splits % of Original', f"{pct_splits:.2f}%"],
        ['Avg Increase % per File', f"{track_increase.mean():.2f}%"],
    ]
    
    table = ax_h.table(cellText=stats_summary, cellLoc='left', loc='center',
                       colWidths=[0.5, 0.5])
    table.auto_set_font_size(False)
    table.set_fontsize(9)
    table.scale(1, 2)
    
    # Style header row
    for i in range(2):
        table[(0, i)].set_facecolor('#40466e')
        table[(0, i)].set_text_props(weight='bold', color='white')
    
    # Style alternating rows
    for i in range(1, len(stats_summary)):
        for j in range(2):
            if i % 2 == 0:
                table[(i, j)].set_facecolor('#f0f0f0')
            table[(i, j)].set_edgecolor('black')
            table[(i, j)].set_linewidth(1)
    
    ax_h.set_title('H: Summary Statistics', fontsize=FONT_SIZES['label'], fontweight='bold', pad=20)
    
    # Main title
    fig.suptitle('Track Splitting Analysis - Comprehensive Statistics', 
                fontsize=FONT_SIZES['annotation'], fontweight='bold', y=0.995)
    
    plt.savefig(output_path, format='svg', dpi=300, bbox_inches='tight')
    print(f"✓ Saved: {output_path}")
    plt.close()


def plot_cluster_distribution(details_df, output_path):
    """Create visualization of cluster distribution from split tracks with rasterized data-intensive parts."""
    
    if details_df is None or len(details_df) == 0:
        print("⚠ No details data available for cluster distribution plot")
        return
    
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    
    # ========== A: Histogram of clusters per split ==========
    ax_a = axes[0, 0]
    ax_a.hist(details_df['num_clusters'], bins=range(2, int(details_df['num_clusters'].max()) + 2), 
             color='#A8E6CF', edgecolor='black', linewidth=1.5, align='left')
    ax_a.set_xlabel('Number of Clusters', fontsize=FONT_SIZES['label'], fontweight='bold')
    ax_a.set_ylabel('Frequency', fontsize=FONT_SIZES['label'], fontweight='bold')
    ax_a.set_title('A: Distribution of Clusters per Split Track', fontsize=FONT_SIZES['label'], fontweight='bold')
    ax_a.axvline(details_df['num_clusters'].mean(), color='red', linestyle='--', linewidth=2, 
                 label=f"Mean: {details_df['num_clusters'].mean():.2f}")
    ax_a.legend(fontsize=FONT_SIZES['annotation'])
    ax_a.grid(axis='y', alpha=0.3, linestyle='--')
    ax_a.set_axisbelow(True)
    
    # ========== B: Original track length vs number of clusters (RASTERIZED) ==========
    ax_b = axes[0, 1]
    scatter = ax_b.scatter(details_df['original_length'], details_df['num_clusters'], 
                s=100, alpha=0.6, color='#FFD3B6', edgecolor='black', linewidth=1, rasterized=True)
    ax_b.set_xlabel('Original Track Length (points)', fontsize=FONT_SIZES['label'], fontweight='bold')
    ax_b.set_ylabel('Number of Clusters Created', fontsize=FONT_SIZES['label'], fontweight='bold')
    ax_b.set_title('B: Track Length vs Clusters Created', fontsize=FONT_SIZES['label'], fontweight='bold')
    
    # Add trend line (keep as vector)
    z = np.polyfit(details_df['original_length'], details_df['num_clusters'], 1)
    p = np.poly1d(z)
    ax_b.plot(details_df['original_length'].sort_values(), 
             p(details_df['original_length'].sort_values()), 
             "r--", alpha=0.8, linewidth=2, label='Trend', rasterized=False)
    ax_b.legend(fontsize=FONT_SIZES['annotation'])
    ax_b.grid(alpha=0.3, linestyle='--')
    ax_b.set_axisbelow(True)
    
    # ========== C: Connections removed per split ==========
    ax_c = axes[1, 0]
    ax_c.hist(details_df['connections_removed'], bins=20, color='#FFCCB2', edgecolor='black', linewidth=1.5)
    ax_c.set_xlabel('Connections Removed', fontsize=FONT_SIZES['label'], fontweight='bold')
    ax_c.set_ylabel('Frequency', fontsize=FONT_SIZES['label'], fontweight='bold')
    ax_c.set_title('C: Distribution of Connections Removed per Split', fontsize=FONT_SIZES['label'], fontweight='bold')
    ax_c.axvline(details_df['connections_removed'].mean(), color='red', linestyle='--', linewidth=2,
                label=f"Mean: {details_df['connections_removed'].mean():.2f}")
    ax_c.legend(fontsize=FONT_SIZES['annotation'])
    ax_c.grid(axis='y', alpha=0.3, linestyle='--')
    ax_c.set_axisbelow(True)
    
    # ========== D: Summary statistics ==========
    ax_d = axes[1, 1]
    ax_d.axis('off')
    
    # Calculate cluster size statistics
    all_cluster_sizes = []
    for cluster_list_str in details_df['cluster_lengths']:
        if isinstance(cluster_list_str, str):
            # Parse the string representation of list
            import ast
            try:
                sizes = ast.literal_eval(cluster_list_str)
                all_cluster_sizes.extend(sizes)
            except:
                pass
    
    stats_text = [
        ['Metric', 'Value'],
        ['Total Tracks Split', f"{len(details_df)}"],
        ['Mean Clusters/Split', f"{details_df['num_clusters'].mean():.2f}"],
        ['Max Clusters/Split', f"{int(details_df['num_clusters'].max())}"],
        ['Mean Connections Removed', f"{details_df['connections_removed'].mean():.2f}"],
        ['Total Connections Removed', f"{int(details_df['connections_removed'].sum())}"],
        ['Mean Original Length', f"{details_df['original_length'].mean():.1f} pts"],
        ['Median Original Length', f"{details_df['original_length'].median():.0f} pts"],
    ]
    
    table = ax_d.table(cellText=stats_text, cellLoc='left', loc='center',
                      colWidths=[0.55, 0.45])
    table.auto_set_font_size(False)
    table.set_fontsize(9)
    table.scale(1, 2)
    
    # Style header row
    for i in range(2):
        table[(0, i)].set_facecolor('#40466e')
        table[(0, i)].set_text_props(weight='bold', color='white')
    
    # Style alternating rows
    for i in range(1, len(stats_text)):
        for j in range(2):
            if i % 2 == 0:
                table[(i, j)].set_facecolor('#f0f0f0')
            table[(i, j)].set_edgecolor('black')
            table[(i, j)].set_linewidth(1)
    
    ax_d.set_title('D: Cluster Statistics', fontsize=FONT_SIZES['label'], fontweight='bold', pad=20)
    
    fig.suptitle('Track Splitting Details - Cluster Analysis', 
                fontsize=FONT_SIZES['annotation'], fontweight='bold', y=0.995)
    
    plt.tight_layout()
    # Save as PNG instead of SVG (SVG doesn't support rasterization parameter)
    # Change output extension to .png for better compression of data-intensive plots
    output_path_png = str(output_path).replace('.svg', '.png')
    plt.savefig(output_path_png, format='png', dpi=150, bbox_inches='tight')
    print(f"✓ Saved: {output_path_png}")
    plt.close()


def main():
    """Generate all visualizations."""
    
    # Input folder (where the track_splitting_summary.csv and details are)
    input_folder = Path(r'BASE_DATA_PATH')
    output_folder = Path(r"C:\\Users\\20203080\\OneDrive - TU Eindhoven\\Documents\\Uni\\Thesis\\Results\\Splitting Visualizations\\Leukemia")
    output_folder.mkdir(parents=True, exist_ok=True)
    
    print("\n" + "="*70)
    print("TRACK SPLITTING STATISTICS - VISUALIZATION GENERATION")
    print("="*70)
    
    try:
        # Load data
        print("\nLoading data...")
        summary_df, details_df = load_summary_data(input_folder)
        print(f"✓ Loaded {len(summary_df)} file summaries")
        if details_df is not None:
            print(f"✓ Loaded {len(details_df)} track split details")
        
        # Generate visualizations
        print("\nGenerating visualizations...\n")
        
        # 1. Splits per patient barplot
        print("1. Generating splits per patient barplot...")
        plot_splits_per_patient(summary_df, output_folder / "01_splits_per_patient.svg")
        
        # 2. Percentage splits per patient
        print("2. Generating percentage splits per patient...")
        pct_patient_data = plot_percentage_splits_per_patient(summary_df, output_folder / "02_percentage_splits_per_patient.svg")
        
        # 3. Comprehensive statistics figure
        print("3. Generating comprehensive statistics figure...")
        plot_comprehensive_statistics(summary_df, details_df, output_folder / "03_comprehensive_statistics.svg")
        
        # 4. Split quality assessment (if details available)
        if details_df is not None and len(details_df) > 0:
            print("4. Assessing split quality...")
            quality_df = assess_split_quality(summary_df, details_df)
            
            # Save quality assessment to CSV
            quality_output = output_folder / "split_quality_assessment.csv"
            quality_df.to_csv(quality_output, index=False)
            print(f"   ✓ Quality assessment saved to: {quality_output}")
            
            # Create visualization
            print("5. Generating split quality visualization...")
            plot_split_quality_assessment(quality_df, output_folder / "04_split_quality_assessment.png")
            
            # Create example track visualizations
            print("6. Visualizing example tracks from each quality category...")
            plot_example_tracks(quality_df, details_df, input_folder, output_folder / "06_example_tracks_by_quality.png", num_examples=3)
        
        # 5. Cluster distribution (if details available)
        if details_df is not None and len(details_df) > 0:
            print("7. Generating cluster distribution analysis...")
            plot_cluster_distribution(details_df, output_folder / "07_cluster_distribution.png")
        
        print("\n" + "="*70)
        print("✓ ALL VISUALIZATIONS GENERATED SUCCESSFULLY")
        print("="*70)
        print(f"\nOutput folder: {output_folder}")
        print("\nGenerated files:")
        print("  • 01_splits_per_patient.svg - Bar chart of absolute splits per patient")
        print("  • 02_percentage_splits_per_patient.svg - Percentage of tracks split per patient")
        print("  • 03_comprehensive_statistics.svg - Multi-panel overview with percentages")
        print("  • 04_split_quality_assessment.png - Quality assessment (GOOD/ACCEPTABLE/BAD)")
        if details_df is not None and len(details_df) > 0:
            print("  • 06_example_tracks_by_quality.png - Visual examples of each quality category")
            print("  • 07_cluster_distribution.png - Detailed cluster analysis")
        print("  • split_quality_assessment.csv - Detailed quality metrics per split")
        
    except FileNotFoundError as e:
        print(f"✗ Error: {e}")
        print(f"\nMake sure you have run split_cell_lines_tracks.py first to generate the summary files.")
        return
    except Exception as e:
        print(f"✗ Error: {e}")
        import traceback
        traceback.print_exc()
        return


if __name__ == '__main__':
    main()
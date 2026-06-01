"""
Quick script to remake the clustered track-level UMAP plot without black borders.
Loads pre-computed UMAP coordinates and cluster labels from CSV.
Only runs if cluster labels are present.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from utils import setup_plot_style
setup_plot_style('paper')
from pathlib import Path
import sys

# Add utils to path
current_dir = Path(__file__).parent
utils_path = current_dir.parent / "utils"
if str(utils_path) not in sys.path:
    sys.path.insert(0, str(utils_path))

try:
    from color_config import get_state_color
from thesis.utils.visualization import setup_plot_style, FONT_SIZES
except ImportError:
    def get_state_color(state, one_based=False):
        """Get color for HMM state."""
        state_colors = {
            0: '#FF6B6B',  # Red - State 0
            1: '#4ECDC4',  # Teal - State 1
            2: '#45B7D1',  # Blue - State 2
            3: '#FFA07A',  # Light salmon - State 3
            4: '#98D8C8'   # Mint - State 4 (neutral)
        }
        if one_based and state > 0:
            state = state - 1
        return state_colors.get(state, '#808080')


def remake_track_cluster_plot(csv_path, output_dir=None):
    """
    Load track-level UMAP data with cluster labels and create cluster-colored plot without borders.
    
    Parameters:
    -----------
    csv_path : str or Path
        Path to CSV file with umap_1, umap_2, and cluster_label columns
    output_dir : str or Path, optional
        Output directory for plot. If None, uses parent directory of CSV.
        
    Returns:
    --------
    bool : True if plot was created successfully, False otherwise
    """
    csv_path = Path(csv_path)
    
    if not csv_path.exists():
        print(f"✗ CSV file not found: {csv_path}")
        return False
    
    print(f"\nLoading: {csv_path.name}")
    
    # Load CSV
    try:
        df = pd.read_csv(csv_path)
        print(f"✓ Loaded {len(df)} rows")
    except Exception as e:
        print(f"✗ Error loading CSV: {e}")
        return False
    
    # Check for required columns
    required_cols = ['umap_1', 'umap_2']
    missing_cols = [col for col in required_cols if col not in df.columns]
    if missing_cols:
        print(f"✗ Missing required columns: {missing_cols}")
        return False
    
    print(f"✓ Found UMAP coordinates")
    
    # Check for cluster labels
    cluster_col = None
    for col_name in ['cluster_label', 'cluster', 'hdbscan_cluster']:
        if col_name in df.columns:
            cluster_col = col_name
            break
    
    if cluster_col is None:
        print(f"✗ No cluster labels found (checked: cluster_label, cluster, hdbscan_cluster)")
        print(f"  Available columns: {list(df.columns)}")
        return False
    
    print(f"✓ Found cluster labels in column: {cluster_col}")
    
    # Extract data
    X_umap = df[['umap_1', 'umap_2']].values
    cluster_labels = df[cluster_col].values
    
    # Get unique clusters (excluding noise which is -1)
    unique_clusters = sorted([c for c in set(cluster_labels) if c != -1])
    n_clusters = len(unique_clusters)
    n_noise = np.sum(cluster_labels == -1)
    
    print(f"✓ Clusters found: {n_clusters}")
    print(f"  Noise points (-1): {n_noise} ({n_noise/len(df)*100:.1f}%)")
    print(f"  Cluster IDs: {unique_clusters}")
    
    # Set output directory
    if output_dir is None:
        output_dir = csv_path.parent
    else:
        output_dir = Path(output_dir)
    
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Create cluster-colored plot without borders
    print(f"\nCreating cluster-colored UMAP plot...")
    
    fig, ax = plt.subplots(figsize=(10, 10))
    
    # Generate colors for clusters
    if n_clusters <= 4:
        cluster_colors = {0: get_state_color(0), 1: get_state_color(1), 
                         2: get_state_color(2), 3: get_state_color(3)}
    else:
        # Use tab20 colormap for more clusters
        cmap = plt.cm.get_cmap('tab20', n_clusters)
        cluster_colors = {cluster: cmap(i) for i, cluster in enumerate(unique_clusters)}
    
    # Plot each cluster
    for cluster_id in unique_clusters:
        mask = cluster_labels == cluster_id
        color = cluster_colors.get(cluster_id, '#808080')
        
        ax.scatter(
            X_umap[mask, 0],
            X_umap[mask, 1],
            c=[color],
            alpha=0.7,
            s=20,
            edgecolors='none',  # No black borders for clean look
            label=f'Cluster {cluster_id}',
            rasterized=True
        )
    
    # Plot noise points if any
    if n_noise > 0:
        noise_mask = cluster_labels == -1
        ax.scatter(
            X_umap[noise_mask, 0],
            X_umap[noise_mask, 1],
            c='#808080',
            alpha=0.3,
            s=10,
            edgecolors='none',
            label='Noise',
            rasterized=True
        )
    
    ax.set_title(f'Track Level UMAP - Clustered (HDBSCAN)', 
                fontsize=FONT_SIZES['annotation'], fontweight='bold')
    ax.set_xlabel('UMAP 1', fontsize=FONT_SIZES['subtitle'], fontweight='bold')
    ax.set_ylabel('UMAP 2', fontsize=FONT_SIZES['subtitle'], fontweight='bold')
    ax.set_aspect('equal', adjustable='datalim')
    ax.set_xticks([])
    ax.set_yticks([])
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.spines['left'].set_linewidth(1.5)
    ax.spines['bottom'].set_linewidth(1.5)
    
    # Add legend
    if n_clusters > 0:
        ax.legend(fontsize=FONT_SIZES['tick'], loc='best', framealpha=0.9, ncol=2 if n_clusters > 5 else 1)
    
    plt.tight_layout()
    
    output_file = output_dir / 'track_level_umap_clustered_no_borders.svg'
    plt.savefig(output_file, format='svg', dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"✓ Saved: {output_file.name}")
    
    return True


if __name__ == "__main__":
    """
    Usage:
        python quick_remake_track_clusters.py <path_to_csv> [output_dir]
    
    Examples:
        python quick_remake_track_clusters.py "path/to/track_level_data_with_umap.csv"
        python quick_remake_track_clusters.py "path/to/track_level_data_with_umap.csv" "path/to/output"
    """
    
    if len(sys.argv) < 2:
        print("\n" + "="*80)
        print("QUICK TRACK-LEVEL CLUSTER UMAP REMAKE")
        print("="*80)
        print("\nUsage:")
        print("  python quick_remake_track_clusters.py <csv_path> [output_dir]")
        print("\nArguments:")
        print("  <csv_path>    : Path to CSV file with umap_1, umap_2, and cluster columns")
        print("  [output_dir]  : (Optional) Output directory for plot (default: CSV parent directory)")
        print("\nThe script will:")
        print("  1. Load the CSV file")
        print("  2. Check for UMAP coordinates (umap_1, umap_2)")
        print("  3. Check for cluster labels (cluster_label, cluster, or hdbscan_cluster)")
        print("  4. If found, create a cluster-colored plot WITHOUT black borders")
        print("  5. If not found, exit without creating anything")
        print("\nExample:")
        print("  python quick_remake_track_clusters.py results/track_level_data_with_umap.csv")
        print("="*80 + "\n")
        sys.exit(1)

    csv_path = r"C:\Users\20203080\OneDrive - TU Eindhoven\Documents\Uni\Thesis\Results\Leukemia_split\leukemia_analysis\multi_level_umap\FLT\seed_42\track_level_data_with_umap.csv"
    output_dir = r"C:\Users\20203080\OneDrive - TU Eindhoven\Documents\Uni\Thesis\Results\Leukemia_split\leukemia_analysis\multi_level_umap\FLT\seed_42\output"

    print("\n" + "="*80)
    print("QUICK TRACK-LEVEL CLUSTER UMAP REMAKE")
    print("="*80)
    
    success = remake_track_cluster_plot(csv_path, output_dir)
    
    if success:
        print("\n" + "="*80)
        print("✓ PLOT CREATED SUCCESSFULLY")
        print("="*80 + "\n")
    else:
        print("\n" + "="*80)
        print("✗ NO CLUSTER LABELS FOUND - SKIPPING PLOT CREATION")
        print("="*80 + "\n")
        sys.exit(1)
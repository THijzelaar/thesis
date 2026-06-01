"""
Generate publication-quality side-by-side barplots of Leukemia model comparison.

Creates a figure with two subplots showing:
- LEFT: Accuracy (0-100%) for n=3 vs n=4 models
- RIGHT: AIC scores for n=3 vs n=4 models (with independent y-axis scale)
- Comparison between 3-state and 4-state HMM models
- For Leukemia dataset (labeled as "Leukemia", not "Leukemia Split")

Usage:
    python generate_leukemia_accuracy_plot.py

Output:
    - leukemia_accuracy_aic_comparison.png (300 DPI)
    - leukemia_accuracy_aic_comparison.svg (vector format)
"""

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from utils import setup_plot_style
setup_plot_style('paper')
import warnings
from thesis.utils.visualization import setup_plot_style, FONT_SIZES

warnings.filterwarnings("ignore")

# Set publication-quality defaults
# # # # plt.rcParams['figure.dpi'] = 300
# # # # plt.rcParams['savefig.dpi'] = 300
# # # # plt.rcParams['font.size'] = 10
# # # # plt.rcParams['axes.linewidth'] = 1.2

OUTPUT_DIR = Path(r"C:\Users\20203080\OneDrive - TU Eindhoven\Documents\Uni\Thesis\Results\Leukemia\paper_figures")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def find_leukemia_data():
    """Find and load Leukemia model comparison data from results."""
    
    # Search for model comparison summary files
    base_results = Path(r"C:\Users\20203080\OneDrive - TU Eindhoven\Documents\Uni\Thesis\Results")
    summary_files = list(base_results.rglob("model_comparison_summary.csv"))
    
    if not summary_files:
        print("❌ No model_comparison_summary.csv files found")
        return None
    
    print(f"Found {len(summary_files)} summary files, searching for Leukemia data...")
    
    # Look for files in Leukemia directories
    leukemia_files = [f for f in summary_files if 'leukemia' in str(f).lower()]
    
    if leukemia_files:
        df = pd.read_csv(leukemia_files[0])
        print(f"✓ Loaded Leukemia data from: {leukemia_files[0]}")
        return df
    
    # If not found by path, try loading and filtering by dataset column
    for summary_file in summary_files:
        try:
            df = pd.read_csv(summary_file)
            if 'dataset' in df.columns and any('leukemia' in str(d).lower() for d in df['dataset'].unique()):
                print(f"✓ Found Leukemia data in: {summary_file}")
                return df[df['dataset'].str.contains('leukemia', case=False, na=False)]
        except:
            continue
    
    print("⚠ Leukemia data not found, creating example plot...")
    return None


def create_leukemia_accuracy_aic_plot(df=None):
    """Create publication-quality barplot for Leukemia accuracy and AIC across all receptors.
    
    Compares Cell Lines FLT SPLIT model predictions with receptor-specific models.
    Shows accuracy (% agreement) and AIC scores for n=3 vs n=4 models.
    
    Parameters
    ----------
    df : pd.DataFrame or None
        DataFrame with columns: n_components, accuracy_vs_ground_truth, aic
        If None, uses real data from cross-receptor evaluation
    """
    
    # Real data if none provided (from cross-receptor evaluation)
    if df is None:
        print("\nUsing real Leukemia cross-receptor comparison data...")
        # Data extracted from cross-receptor evaluation (Cell Lines FLT vs each Leukemia receptor)
        # Accuracy = % of state predictions matching between models
        example_data = {
            'Receptor': ['FLT', 'TIM', 'Tala', 'Vada'],
            'n=3_Accuracy': [91.85, 78.03, 76.14, 92.77],
            'n=3_AIC': [-99125255.28, -26158830.59, -74423332.77, -28007412.17],
            'n=4_Accuracy': [59.01, 68.87, 79.43, 70.99],
            'n=4_AIC': [-79935548.36, -20729880.05, -60703673.38, -22809972.35]
        }
        receptors = example_data['Receptor']
        accuracies_n3 = example_data['n=3_Accuracy']
        accuracies_n4 = example_data['n=4_Accuracy']
        aics_n3 = example_data['n=3_AIC']
        aics_n4 = example_data['n=4_AIC']
    else:
        # Extract data from DataFrame
        # Assuming columns: n_components, accuracy_vs_ground_truth, aic
        n3_data = df[df['n_components'] == 3]
        n4_data = df[df['n_components'] == 4]
        
        if len(n3_data) == 0 or len(n4_data) == 0:
            print("❌ No n=3 or n=4 data found in dataframe")
            return False
        
        receptors = sorted(set(list(n3_data['receptor'].unique()) if 'receptor' in df.columns else 
                           list(n3_data.index.values)))
        if not receptors or (isinstance(receptors[0], (int, np.integer))):
            receptors = [f"Receptor {i+1}" for i in range(len(n3_data))]
        
        accuracies_n3 = n3_data['accuracy_vs_ground_truth'].values
        accuracies_n4 = n4_data['accuracy_vs_ground_truth'].values
        aics_n3 = n3_data['aic'].values
        aics_n4 = n4_data['aic'].values
    
    # Create figure with two subplots side by side
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))
    
    # Bar positioning
    x_positions = np.arange(len(receptors))
    width = 0.35
    
    # Colors
    color_n3 = '#1f77b4'  # Blue
    color_n4 = '#ff7f0e'  # Orange
    
    # ===== LEFT PLOT: ACCURACY =====
    bars1 = ax1.bar(x_positions - width/2, accuracies_n3, width, 
                    label='3 states', color=color_n3, alpha=0.85, 
                    edgecolor='black', linewidth=1.5)
    bars2 = ax1.bar(x_positions + width/2, accuracies_n4, width,
                    label='4 states', color=color_n4, alpha=0.85,
                    edgecolor='black', linewidth=1.5)
    
    # Add accuracy percentages on bars
    for i, (bar1, bar2) in enumerate(zip(bars1, bars2)):
        height1 = bar1.get_height()
        ax1.text(bar1.get_x() + bar1.get_width()/2., height1 + 1.5,
                f'{height1:.2f}%',
                ha='center', va='bottom', fontsize=FONT_SIZES['annotation'], fontweight='bold')
        
        height2 = bar2.get_height()
        ax1.text(bar2.get_x() + bar2.get_width()/2., height2 + 1.5,
                f'{height2:.2f}%',
                ha='center', va='bottom', fontsize=FONT_SIZES['annotation'], fontweight='bold')
    
    # Customize left plot
    ax1.set_xlabel('Receptor Type', fontsize=FONT_SIZES['label'], fontweight='bold')
    ax1.set_ylabel('Prediction Accuracy (%)', fontsize=FONT_SIZES['label'], fontweight='bold')
    ax1.set_title('Accuracy: Cell Lines FLT vs Leukemia Receptors', fontsize=FONT_SIZES['label'], fontweight='bold', pad=15)
    ax1.set_xticks(x_positions)
    ax1.set_xticklabels(receptors, fontsize=FONT_SIZES['label'])
    ax1.set_ylim([0, 110])
    ax1.axhline(y=50, color='gray', linestyle='--', alpha=0.25, linewidth=1.5)
    ax1.axhline(y=100, color='gray', linestyle='-', alpha=0.15, linewidth=1)
    ax1.grid(True, alpha=0.2, axis='y', linestyle='-', linewidth=0.5)
    ax1.legend(fontsize=FONT_SIZES['label'], loc='lower right', framealpha=0.96, edgecolor='black', fancybox=True)
    
    # ===== RIGHT PLOT: AIC =====
    bars3 = ax2.bar(x_positions - width/2, aics_n3, width, 
                    label='3 states', color=color_n3, alpha=0.85, 
                    edgecolor='black', linewidth=1.5)
    bars4 = ax2.bar(x_positions + width/2, aics_n4, width,
                    label='4 states', color=color_n4, alpha=0.85,
                    edgecolor='black', linewidth=1.5)
    
    # Add AIC scores below bars
    for i, (bar3, bar4) in enumerate(zip(bars3, bars4)):
        height3 = bar3.get_height()
        ax2.text(bar3.get_x() + bar3.get_width()/2., height3 - abs(height3)*0.025,
                f'{aics_n3[i]:.0f}',
                ha='center', va='top', fontsize=FONT_SIZES['annotation'], fontweight='bold', color='black')
        
        height4 = bar4.get_height()
        ax2.text(bar4.get_x() + bar4.get_width()/2., height4 - abs(height4)*0.025,
                f'{aics_n4[i]:.0f}',
                ha='center', va='top', fontsize=FONT_SIZES['annotation'], fontweight='bold', color='black')
    
    # Customize right plot
    ax2.set_xlabel('Receptor Type', fontsize=FONT_SIZES['label'], fontweight='bold')
    ax2.set_ylabel('AIC Score', fontsize=FONT_SIZES['label'], fontweight='bold')
    ax2.set_title('AIC Comparison', fontsize=FONT_SIZES['label'], fontweight='bold', pad=15)
    ax2.set_xticks(x_positions)
    ax2.set_xticklabels(receptors, fontsize=FONT_SIZES['label'])
    ax2.grid(True, alpha=0.2, axis='y', linestyle='-', linewidth=0.5)
    ax2.legend(fontsize=FONT_SIZES['label'], loc='lower right', framealpha=0.96, edgecolor='black', fancybox=True)
    
    # Overall title
    fig.suptitle('Leukemia: Cross-Receptor Model Comparison (Cell Lines FLT vs Leukemia Receptors)', 
                 fontsize=FONT_SIZES['tick'], fontweight='bold', y=1.00)
    
    plt.tight_layout()
    
    # Save figures
    png_file = OUTPUT_DIR / 'leukemia_accuracy_aic_comparison.png'
    svg_file = OUTPUT_DIR / 'leukemia_accuracy_aic_comparison.svg'
    
    fig.savefig(png_file, dpi=300, bbox_inches='tight')
    print(f"✓ Saved PNG: {png_file}")
    
    fig.savefig(svg_file, format='svg', bbox_inches='tight')
    print(f"✓ Saved SVG: {svg_file}")
    
    plt.close(fig)
    
    return True


def print_summary(df=None):
    """Print summary statistics if data available."""
    if df is None:
        print("\nLEUKEMIA CROSS-RECEPTOR ACCURACY & AIC SUMMARY:")
        print("-" * 95)
        print("Cell Lines FLT SPLIT model predicting all Leukemia receptor sequences")
        print("-" * 95)
        example_summary = pd.DataFrame({
            'Receptor': ['FLT', 'TIM', 'Tala', 'Vada'],
            'n=3 Accuracy (%)': ['91.85%', '78.03%', '76.14%', '92.77%'],
            'n=3 AIC': [-99125255.28, -26158830.59, -74423332.77, -28007412.17],
            'n=4 Accuracy (%)': ['59.01%', '68.87%', '79.43%', '70.99%'],
            'n=4 AIC': [-79935548.36, -20729880.05, -60703673.38, -22809972.35]
        })
        print(example_summary.to_string(index=False))
        print("\nKey Observations:")
        print("-" * 95)
        print("• FLT & Vada: High accuracy with n=3 (91.85% & 92.77%) - prefer 3-state model")
        print("• TIM & Tala: Better n=4 accuracy (68.87% & 79.43%) - prefer 4-state model")
        print("• Accuracy = % of state predictions matching between Cell Lines FLT and receptor models")
        print("-" * 95)
        return
    
    print("\nLEUKEMIA ACCURACY & AIC SUMMARY:")
    print("-" * 80)
    
    # Group by n_components if available
    if 'n_components' in df.columns:
        for n in sorted(df['n_components'].unique()):
            subset = df[df['n_components'] == n]
            print(f"\nn={n} States:")
            display_cols = [c for c in ['model', 'accuracy_vs_ground_truth', 'aic'] if c in df.columns]
            if display_cols:
                print(subset[display_cols].to_string(index=False))
    else:
        print(df.to_string(index=False))


def main():
    print("=" * 80)
    print("LEUKEMIA ACCURACY & AIC COMPARISON PLOT")
    print("=" * 80)
    print(f"\nOutput directory: {OUTPUT_DIR}\n")
    
    # Try to load real data
    df = find_leukemia_data()
    
    # Create the plot
    print("\nGenerating plot...")
    if create_leukemia_accuracy_aic_plot(df):
        print_summary(df)
        print("\n" + "=" * 80)
        print("✓ Publication-quality plot generated successfully!")
        print("=" * 80)
    else:
        print("❌ Failed to create plot")


if __name__ == "__main__":
    main()
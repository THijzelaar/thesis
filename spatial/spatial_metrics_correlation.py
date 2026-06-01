#!/usr/bin/env python3
"""
Spatial Metrics Correlation Analysis
=====================================

This script correlates track positions with calculated diffusional metrics for both
pleural samples and leukemia datasets. It analyzes spatial patterns in track behavior
and identifies regions with distinct diffusional characteristics.

Features:
- Loads original track position data and calculated metrics
- Filters regions of interest by track count (configurable threshold)
- Performs spatial correlation analysis between positions and metrics
- Creates visualizations of position-metric relationships
- Supports both pleural samples and leukemia split datasets

Usage:
Modify MIN_TRACKS_PER_ROI to change the minimum track count threshold.
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
import warnings

warnings.filterwarnings("ignore")

# Import from utils
from utils import (
from thesis.utils.visualization import setup_plot_style, FONT_SIZES
    FP_NAMES, load_patient_data, load_matched_track_fingerprint_data,
    plot_spatial_tracks, plot_distribution_comparison, setup_plot_style,
    compute_correlation_matrix
)
from utils.config import output_spatial_corr

setup_plot_style('paper')

# Configuration
MIN_TRACKS_PER_ROI = 50  # Minimum tracks per ROI to include in analysis
OUTPUT_DIR = output_spatial_corr()

class PositionMetricsCorrelator:
    """Analyzes correlations between track positions and diffusional metrics."""

    def __init__(self, min_tracks_per_roi=50):
        """
        Initialize the correlator.

        Parameters:
        -----------
        min_tracks_per_roi : int
            Minimum number of tracks required for an ROI to be included
        """
        self.min_tracks_per_roi = min_tracks_per_roi
        self.output_dir = Path(OUTPUT_DIR)
        self.output_dir.mkdir(exist_ok=True)

        # Dataset configurations
        self.dataset_configs = {
            'pleural': {
                'input_base': r"C:\Users\20203080\OneDrive - TU Eindhoven\Documents\Uni\Thesis\000 - Data Tijmen\Pleural Samples\Analysis",
                'results_base': r"C:\Users\20203080\OneDrive - TU Eindhoven\Documents\Uni\Thesis\Results\Pleural Samples\data_analysis",
                'data_loader': self._load_pleural_data,
                'name': 'Pleural Samples'
            },
            'leukemia': {
                'input_base': r"C:\Users\20203080\OneDrive - TU Eindhoven\Documents\Uni\Thesis\000 - Data Tijmen\Leukemia",
                'results_base': r"C:\Users\20203080\OneDrive - TU Eindhoven\Documents\Uni\Thesis\Results\Leukemia_split",
                'data_loader': self._load_leukemia_data,
                'name': 'Leukemia Split'
            }
        }

    def _load_pleural_data(self, file_path):
        """Load pleural samples track data."""
        try:
            # Pleural samples format: columns 4=x, 5=y, 2=particle, 1=frame
            df = pd.read_csv(file_path, header=None)
            df.columns = ['col0', 'frame', 'col2', 'col3', 'x', 'y'] + [f'col{i}' for i in range(6, len(df.columns))]

            # Convert pixels to μm (assuming 0.117 μm/pixel based on process_csv_files.py)
            df['x'] = df['x'] * 0.117  # Convert to μm
            df['y'] = df['y'] * 0.117  # Convert to μm

            return df[['frame', 'x', 'y', 'col2']].rename(columns={'col2': 'particle'})

        except Exception as e:
            print(f"Error loading pleural data from {file_path}: {e}")
            return None

    def _load_leukemia_data(self, file_path):
        """Load leukemia track data."""
        try:
            # Leukemia format: standard CSV with specific columns
            df = pd.read_csv(file_path)

            # Set proper column names for leukemia files
            if len(df.columns) >= 10:
                df.columns = ['Channel Index', 'Frame', 'Track ID', 'Steps', 'X (nm)', 'Y (nm)', 'Z (nm)',
                             'Photon Count', 'Diffusion coeff. (um^2/s)', 'Total Displacement'] + \
                             [f'col{i}' for i in range(10, len(df.columns))]

            # Convert nm to μm
            df['x'] = df['X (nm)'] / 1000
            df['y'] = df['Y (nm)'] / 1000

            return df[['Frame', 'x', 'y', 'Track ID']].rename(columns={
                'Frame': 'frame',
                'Track ID': 'particle'
            })

        except Exception as e:
            print(f"Error loading leukemia data from {file_path}: {e}")
            return None

    def load_roi_data(self, dataset_type, roi_file):
        """
        Load track data and metrics for a single ROI.

        Parameters:
        -----------
        dataset_type : str
            'pleural' or 'leukemia'
        roi_file : str or Path
            Path to the ROI file

        Returns:
        --------
        dict : Track positions and metrics data
        """
        roi_path = Path(roi_file)
        config = self.dataset_configs[dataset_type]

        # Load original track data
        track_df = config['data_loader'](roi_path)
        if track_df is None or len(track_df) == 0:
            return None

        # Load processed metrics
        roi_name = roi_path.stem
        results_base_path = str(roi_path.parent).replace("000 - Data Tijmen", "Results")
        if dataset_type == 'leukemia':
            results_base_path = results_base_path.replace("Leukemia", "Leukemia_split").replace("\FLT", "").replace("\\FLT", "")

        metrics_file = Path(results_base_path) / roi_name / f"{roi_name}_all_tracks_features.csv"

        if not metrics_file.exists():
            print(f"Metrics file not found: {metrics_file}")
            return None

        try:
            metrics_df = pd.read_csv(metrics_file)
            
            # Rename columns: skip first 5, use FP_NAMES for the rest
            if len(metrics_df.columns) > 5:
                new_columns = list(metrics_df.columns[:5]) + FP_NAMES[:len(metrics_df.columns)-5].tolist()
                metrics_df.columns = new_columns
            
        except Exception as e:
            print(f"Error loading metrics from {metrics_file}: {e}")
            return None

        # Combine track positions with metrics
        track_positions = []
        track_metrics = []

        for particle_id in track_df['particle'].unique():
            particle_tracks = track_df[track_df['particle'] == particle_id]
            particle_metrics = metrics_df[metrics_df['track_id'] == particle_id]

            if len(particle_tracks) >= 3 and len(particle_metrics) > 0:  # Valid track
                # Calculate track position statistics
                positions = particle_tracks[['x', 'y']].values

                # Track position features
                start_pos = positions[0]
                end_pos = positions[-1]
                mean_pos = np.mean(positions, axis=0)
                track_length_pixels = np.sum(np.sqrt(np.sum(np.diff(positions, axis=0)**2, axis=1)))

                track_info = {
                    'particle_id': particle_id,
                    'start_x': start_pos[0],
                    'start_y': start_pos[1],
                    'end_x': end_pos[0],
                    'end_y': end_pos[1],
                    'mean_x': mean_pos[0],
                    'mean_y': mean_pos[1],
                    'track_length_pixels': track_length_pixels,
                    'n_points': len(positions)
                }

                # Add metrics
                metrics = particle_metrics.iloc[0].to_dict()
                track_info.update(metrics)

                track_positions.append(track_info)

        if len(track_positions) < self.min_tracks_per_roi:
            print(f"ROI {roi_name} has only {len(track_positions)} tracks, skipping (min: {self.min_tracks_per_roi})")
            return None

        return {
            'roi_name': roi_name,
            'dataset': dataset_type,
            'tracks': track_positions,
            'n_tracks': len(track_positions)
        }

    def analyze_position_metrics_correlations(self, roi_data):
        """
        Analyze correlations between track positions and metrics.

        Parameters:
        -----------
        roi_data : dict
            ROI data from load_roi_data
        """
        if not isinstance(roi_data, dict):
            print(f"Skipping ROI: unexpected roi_data type {type(roi_data)}")
            return None

        tracks_df = pd.DataFrame(roi_data.get('tracks', []))
        roi_name = roi_data.get('roi_name', 'unknown_roi')
        dataset = roi_data.get('dataset', 'unknown')

        if tracks_df.empty:
            print(f"Skipping {roi_name}: no track data")
            return None

        print(f"\nAnalyzing {roi_name} ({dataset}) - {len(tracks_df)} tracks")

        # Position columns
        position_cols = ['start_x', 'start_y', 'end_x', 'end_y', 'mean_x', 'mean_y']

        # Metric columns (exclude non-numeric and position columns)
        exclude_cols = position_cols + ['particle_id', 'track_id', 'source_file', 'roi_name', 'dataset']
        metric_cols = [col for col in tracks_df.columns
                      if col not in exclude_cols and
                      tracks_df[col].dtype in ['float64', 'int64'] and
                      not tracks_df[col].isna().all()]

        print(f"Position features: {len(position_cols)}")
        print(f"Metric features: {len(metric_cols)}")

        # Calculate correlations
        correlations = {}
        for pos_col in position_cols:
            for metric_col in metric_cols:
                if tracks_df[pos_col].var() > 0 and tracks_df[metric_col].var() > 0:
                    corr, p_value = stats.pearsonr(tracks_df[pos_col], tracks_df[metric_col])
                    correlations[f"{pos_col}_vs_{metric_col}"] = {
                        'correlation': corr,
                        'p_value': p_value,
                        'significant': p_value < 0.05
                    }

        # Find strongest correlations, prioritizing t0, t1, t2
        significant_corrs = {k: v for k, v in correlations.items() if v['significant']}
        
        # Separate temporal features (t0, t1, t2) from others
        temporal_keys = [k for k in significant_corrs.keys() if any(f'_vs_{t}' in k for t in ['t0', 't1', 't2'])]
        other_keys = [k for k in significant_corrs.keys() if k not in temporal_keys]
        
        # Sort temporal correlations first, then others
        temporal_corrs = sorted([(k, significant_corrs[k]) for k in temporal_keys],
                               key=lambda x: abs(x[1]['correlation']), reverse=True)
        other_corrs = sorted([(k, significant_corrs[k]) for k in other_keys],
                           key=lambda x: abs(x[1]['correlation']), reverse=True)
        
        sorted_corrs = temporal_corrs + other_corrs

        print(f"Found {len(significant_corrs)} significant correlations (p < 0.05)")
        if temporal_keys:
            print(f"  Including {len(temporal_keys)} correlations with temporal features (t0, t1, t2)")

        # Create correlation matrix for position vs metrics
        corr_matrix_data = []
        for pos_col in position_cols:
            row = []
            for metric_col in metric_cols:
                key = f"{pos_col}_vs_{metric_col}"
                if key in correlations:
                    row.append(correlations[key]['correlation'])
                else:
                    row.append(0)
            corr_matrix_data.append(row)

        corr_matrix = pd.DataFrame(
            corr_matrix_data,
            index=position_cols,
            columns=metric_cols
        )

        # Create visualizations
        self._create_correlation_plots(tracks_df, corr_matrix, roi_name, dataset, sorted_corrs[:10])

        return {
            'roi_name': roi_name,
            'dataset': dataset,
            'n_tracks': len(tracks_df),
            'correlations': correlations,
            'significant_count': len(significant_corrs),
            'top_correlations': sorted_corrs[:10]
        }

    def _create_correlation_plots(self, tracks_df, corr_matrix, roi_name, dataset, top_correlations):
        """Create correlation visualization plots."""

        # Create output directory for this ROI
        roi_output_dir = self.output_dir / dataset / roi_name
        roi_output_dir.mkdir(parents=True, exist_ok=True)

        # 1. Correlation heatmap
        plt.figure(figsize=(12, 8))
        mask = np.abs(corr_matrix) < 0.1  # Mask weak correlations
        sns.heatmap(corr_matrix, annot=False, cmap='RdBu_r', center=0,
                   mask=mask, square=True, cbar_kws={'shrink': 0.8})
        plt.title(f'Position-Metrics Correlations\n{roi_name} ({dataset})')
        plt.xticks(rotation=45, ha='right')
        plt.tight_layout()
        plt.savefig(roi_output_dir / 'correlation_heatmap.png', dpi=300, bbox_inches='tight')
        plt.close()

        # 2. Top correlations scatter plots
        n_top = min(6, len(top_correlations))
        if n_top > 0:
            fig, axes = plt.subplots(2, 3, figsize=(15, 10))
            axes = axes.flatten()

            for i, (corr_key, corr_data) in enumerate(top_correlations[:n_top]):
                pos_col, metric_col = corr_key.split('_vs_')
                corr_val = corr_data['correlation']

                axes[i].scatter(tracks_df[pos_col], tracks_df[metric_col],
                               alpha=0.6, s=30, edgecolors='k', linewidth=0.5)
                axes[i].set_xlabel(pos_col.replace('_', ' ').title())
                axes[i].set_ylabel(metric_col.replace('_', ' ').title())
                axes[i].set_title('.3f')
                axes[i].grid(True, alpha=0.3)

            # Hide unused subplots
            for i in range(n_top, 6):
                axes[i].set_visible(False)

            plt.suptitle(f'Top Position-Metrics Correlations\n{roi_name} ({dataset})', fontsize=FONT_SIZES['subtitle'])
            plt.tight_layout()
            plt.savefig(roi_output_dir / 'top_correlations_scatter.png', dpi=300, bbox_inches='tight')
            plt.close()

        # 3. Spatial distribution of tracks colored by top metric
        if len(top_correlations) > 0:
            top_corr_key = top_correlations[0][0]
            _, top_metric = top_corr_key.split('_vs_')

            plt.figure(figsize=(10, 8))
            scatter = plt.scatter(tracks_df['mean_x'], tracks_df['mean_y'],
                                c=tracks_df[top_metric], cmap='viridis',
                                s=50, alpha=0.7, edgecolors='k', linewidth=0.5)
            plt.colorbar(scatter, label=top_metric.replace('_', ' ').title())
            plt.xlabel('Mean X Position (μm)')
            plt.ylabel('Mean Y Position (μm)')
            plt.title(f'Spatial Distribution Colored by {top_metric.replace("_", " ").title()}\n{roi_name} ({dataset})')
            plt.axis('equal')
            plt.grid(True, alpha=0.3)
            plt.tight_layout()
            plt.savefig(roi_output_dir / 'spatial_distribution.png', dpi=300, bbox_inches='tight')
            plt.close()

        # 4. Specific plots for t0, t1, and t2 temporal features
        temporal_features = ['t0', 't1', 't2']
        available_temporal = [f for f in temporal_features if f in tracks_df.columns and not tracks_df[f].isna().all()]

        if available_temporal:
            fig, axes = plt.subplots(1, len(available_temporal), figsize=(6*len(available_temporal), 5))

            if len(available_temporal) == 1:
                axes = [axes]

            for i, feature in enumerate(available_temporal):
                scatter = axes[i].scatter(tracks_df['mean_x'], tracks_df['mean_y'],
                                        c=tracks_df[feature], cmap='plasma',
                                        s=50, alpha=0.7, edgecolors='k', linewidth=0.5)
                plt.colorbar(scatter, ax=axes[i], label=feature)
                axes[i].set_xlabel('Mean X Position (μm)')
                axes[i].set_ylabel('Mean Y Position (μm)')
                axes[i].set_title(f'Spatial Distribution of {feature}\n{roi_name} ({dataset})')
                axes[i].axis('equal')
                axes[i].grid(True, alpha=0.3)

            plt.tight_layout()
            plt.savefig(roi_output_dir / 'temporal_features_spatial.png', dpi=300, bbox_inches='tight')
            plt.close()

            # Individual plots for each temporal feature
            for feature in available_temporal:
                plt.figure(figsize=(8, 6))
                scatter = plt.scatter(tracks_df['mean_x'], tracks_df['mean_y'],
                                    c=tracks_df[feature], cmap='plasma',
                                    s=60, alpha=0.8, edgecolors='k', linewidth=0.5)
                plt.colorbar(scatter, label=feature)
                plt.xlabel('Mean X Position (μm)')
                plt.ylabel('Mean Y Position (μm)')
                plt.title(f'Spatial Distribution of {feature}\n{roi_name} ({dataset})')
                plt.axis('equal')
                plt.grid(True, alpha=0.3)
                plt.tight_layout()
                plt.savefig(roi_output_dir / f'{feature}_spatial_distribution.png', dpi=300, bbox_inches='tight')
                plt.close()

    def run_analysis(self):
        """Run the complete position-metrics correlation analysis."""
        print("Track Position-Metrics Correlation Analysis")
        print("=" * 60)
        print(f"Minimum tracks per ROI: {self.min_tracks_per_roi}")
        print(f"Output directory: {self.output_dir}")
        print()

        all_results = []

        for dataset_type, config in self.dataset_configs.items():
            print(f"\nProcessing {config['name']} dataset...")
            print("-" * 40)

            input_base = Path(config['input_base'])
            results_base = Path(config['results_base'])

            if not input_base.exists():
                print(f"Input directory not found: {input_base}")
                continue

            # Find ROI files
            if dataset_type == 'pleural':
                roi_files = list(input_base.glob("**/ROI_C1_*.csv"))
                # remove track_info files if present
                roi_files = [f for f in roi_files if "Track_Info" not in f.name]
            else:  # leukemia
                flt_dir = input_base
                if flt_dir.exists():
                    roi_files = list(flt_dir.glob("**/FLT/*_split.csv"))
                else:
                    roi_files = []

            print(f"Found {len(roi_files)} ROI files")

            dataset_results = []

            for roi_file in roi_files:
                roi_data = self.load_roi_data(dataset_type, roi_file)
                if roi_data is not None:
                    result = self.analyze_position_metrics_correlations(roi_data)
                    if result is not None:
                        dataset_results.append(result)

            all_results.extend(dataset_results)

            print(f"\nCompleted {config['name']}: {len(dataset_results)} ROIs analyzed")

        # Create summary report
        self._create_summary_report(all_results)

        print(f"\nAnalysis complete! Results saved to {self.output_dir}")

    def _create_summary_report(self, all_results):
        """Create a summary report of all correlation analyses."""

        if not all_results:
            summary_file = self.output_dir / 'correlation_summary.csv'
            pd.DataFrame(columns=['dataset', 'roi_name', 'n_tracks', 'significant_correlations', 'top_correlation', 'top_correlation_value']).to_csv(summary_file, index=False)
            with open(self.output_dir / 'analysis_summary.txt', 'w', encoding='utf-8') as f:
                f.write("Track Position-Metrics Correlation Analysis Summary\n")
                f.write("=" * 60 + "\n\n")
                f.write("No ROIs were analyzed.\n")
            return

        summary_data = []
        for result in all_results:
            summary_data.append({
                'dataset': result['dataset'],
                'roi_name': result['roi_name'],
                'n_tracks': result['n_tracks'],
                'significant_correlations': result['significant_count'],
                'top_correlation': result['top_correlations'][0][0] if result['top_correlations'] else 'None',
                'top_correlation_value': result['top_correlations'][0][1]['correlation'] if result['top_correlations'] else 0
            })

        summary_df = pd.DataFrame(summary_data)
        summary_file = self.output_dir / 'correlation_summary.csv'
        summary_df.to_csv(summary_file, index=False)

        # Create summary statistics
        with open(self.output_dir / 'analysis_summary.txt', 'w', encoding='utf-8') as f:
            f.write("Track Position-Metrics Correlation Analysis Summary\n")
            f.write("=" * 60 + "\n\n")

            f.write(f"Total ROIs analyzed: {len(all_results)}\n")
            f.write(f"Datasets: {', '.join(summary_df['dataset'].unique())}\n\n")

            for dataset in summary_df['dataset'].unique():
                dataset_data = summary_df[summary_df['dataset'] == dataset]
                f.write(f"{dataset.upper()} Dataset:\n")
                f.write(f"  ROIs: {len(dataset_data)}\n")
                f.write(f"  Total tracks: {dataset_data['n_tracks'].sum()}\n")
                f.write(f"  Average tracks per ROI: {dataset_data['n_tracks'].mean():.1f}\n")
                f.write(f"  Average significant correlations: {dataset_data['significant_correlations'].mean():.1f}\n")

                if dataset_data['significant_correlations'].sum() > 0:
                    top_corr = dataset_data.loc[dataset_data['top_correlation_value'].abs().idxmax()]
                    f.write(f"  Strongest correlation: {top_corr['top_correlation']} ({top_corr['top_correlation_value']:.3f})\n")

                f.write("\n")

def main():
    """Main function."""
    # You can easily change this value
    min_tracks_threshold = MIN_TRACKS_PER_ROI

    correlator = PositionMetricsCorrelator(min_tracks_per_roi=min_tracks_threshold)
    correlator.run_analysis()

if __name__ == "__main__":
    main()

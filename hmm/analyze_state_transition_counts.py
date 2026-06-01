#!/usr/bin/env python3
"""
Analyze HMM state transition counts per patient and dataset-wide.

This script provides detailed analysis of state transitions:
- Count exact number of transitions from state i to state j
- Analyze transitions per patient (for pleural samples)
- Create transition matrices and visualizations
- Generate detailed statistics and reports

Features:
- Exact transition counts (0→1, 1→0, etc.)
- Per-patient transition analysis
- Dataset-wide aggregated transitions
- Transition probability matrices
- Detailed CSV reports with all statistics
- Heatmap visualizations of transition counts
- Network diagrams showing transition flows

Usage:
    python analyze_state_transition_counts.py
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from utils import setup_plot_style
setup_plot_style('paper')
import seaborn as sns
import networkx as nx
from pathlib import Path
from typing import Dict, List, Tuple, Optional
import pickle
from collections import defaultdict
import warnings
import glob
from thesis.utils.visualization import setup_plot_style, FONT_SIZES

warnings.filterwarnings('ignore')

# Use centralized style from utils


def count_state_transitions(states: np.ndarray, n_states: int) -> np.ndarray:
    """
    Count the exact number of transitions between states.
    
    Args:
        states: Array of predicted states (sequential)
        n_states: Number of possible states
        
    Returns:
        Transition count matrix (n_states x n_states) where entry [i,j] 
        is the count of transitions from state i to state j
    """
    transition_counts = np.zeros((n_states, n_states), dtype=np.int64)
    
    # Count transitions
    for i in range(len(states) - 1):
        current_state = int(states[i])
        next_state = int(states[i + 1])
        
        # Only count valid state transitions
        if 0 <= current_state < n_states and 0 <= next_state < n_states:
            transition_counts[current_state, next_state] += 1
    
    return transition_counts


def create_transition_matrix_text_report(transition_counts: np.ndarray, 
                                        total_transitions: int) -> str:
    """
    Create a formatted text report of transition counts.
    
    Args:
        transition_counts: Transition count matrix
        total_transitions: Total number of transitions
        
    Returns:
        Formatted string report
    """
    n_states = transition_counts.shape[0]
    report = []
    report.append("=" * 80)
    report.append("STATE TRANSITION COUNT MATRIX")
    report.append("=" * 80)
    report.append(f"Total transitions: {total_transitions}\n")
    
    # Header row
    header = "From\\To " + "".join(f"State {i:>7d} " for i in range(n_states))
    report.append(header)
    report.append("-" * len(header))
    
    # Data rows
    for i in range(n_states):
        row_str = f"State {i:>2d} "
        for j in range(n_states):
            count = transition_counts[i, j]
            if count > 0:
                row_str += f"{count:>8d} "
            else:
                row_str += "        . "
        report.append(row_str)
    
    report.append("\n")
    
    # Transition probabilities (row normalized)
    report.append("=" * 80)
    report.append("TRANSITION PROBABILITY MATRIX (row-normalized)")
    report.append("=" * 80)
    report.append("")
    
    # Header row
    header = "From\\To " + "".join(f"State {i:>8.2%} " for i in range(n_states))
    report.append(header)
    report.append("-" * len(header))
    
    # Probability rows
    for i in range(n_states):
        row_str = f"State {i:>2d} "
        row_sum = transition_counts[i, :].sum()
        
        if row_sum > 0:
            for j in range(n_states):
                prob = transition_counts[i, j] / row_sum
                row_str += f"{prob:>9.2%} "
        else:
            row_str += " " * (10 * n_states)
        
        report.append(row_str)
    
    report.append("\n")
    
    # Summary statistics
    report.append("=" * 80)
    report.append("SUMMARY STATISTICS")
    report.append("=" * 80)
    
    for i in range(n_states):
        row_sum = transition_counts[i, :].sum()
        report.append(f"\nState {i}:")
        report.append(f"  Total outgoing transitions: {row_sum}")
        
        if row_sum > 0:
            # Find most common destination
            max_dest = np.argmax(transition_counts[i, :])
            max_count = transition_counts[i, max_dest]
            max_prob = max_count / row_sum
            report.append(f"  Most frequent destination: State {max_dest} ({max_count} times, {max_prob:.1%})")
            
            # Find if state returns to itself
            self_loop = transition_counts[i, i]
            if self_loop > 0:
                report.append(f"  Self-loops (stay in same state): {self_loop} times ({self_loop/row_sum:.1%})")
            
            # Find least common destination (non-zero)
            nonzero_trans = transition_counts[i, :]
            nonzero_mask = nonzero_trans > 0
            if np.any(nonzero_mask):
                min_dest = np.where(nonzero_mask)[0][np.argmin(nonzero_trans[nonzero_mask])]
                min_count = transition_counts[i, min_dest]
                min_prob = min_count / row_sum
                report.append(f"  Least frequent destination: State {min_dest} ({min_count} times, {min_prob:.1%})")
    
    return "\n".join(report)


def extract_patient_from_csv_list(csv_files: List[str]) -> Dict[str, List[str]]:
    """
    Extract patient information from CSV file paths.
    For pleural samples, patient name is in the folder structure.
    
    Args:
        csv_files: List of CSV file paths
        
    Returns:
        Dictionary mapping patient name to list of CSV files
    """
    patient_files = defaultdict(list)
    
    for csv_file in csv_files:
        path = Path(csv_file)
        
        # For pleural samples: path is like ...Pleural Samples/Analysis/Patient_Name/...
        # Extract patient name from parent directories
        parts = path.parts
        
        # Look for "Pleural Samples" or "Analysis" in path to find patient
        try:
            if "Analysis" in parts:
                idx = parts.index("Analysis")
                if idx + 1 < len(parts):
                    patient_name = parts[idx + 1]
                    patient_files[patient_name].append(csv_file)
                else:
                    patient_files["Unknown"].append(csv_file)
            elif "Leukemia" in parts:
                idx = parts.index("Leukemia")
                if idx + 1 < len(parts):
                    patient_name = parts[idx + 1]
                    patient_files[patient_name].append(csv_file)
                else:
                    patient_files["Unknown"].append(csv_file)
            else:
                patient_files["Unknown"].append(csv_file)
        except:
            patient_files["Unknown"].append(csv_file)
    
    return patient_files


def load_patient_specific_states(base_data_folder: Path, dataset_name: str, 
                                model_type: str, n_components: int) -> Dict[str, np.ndarray]:
    """
    Load states per patient by processing CSV files grouped by patient.
    
    Args:
        base_data_folder: Base data folder path
        dataset_name: 'leukemia' or 'pleural'
        model_type: 'step_lengths' or 'diffusion_speeds'
        n_components: Number of HMM components
        
    Returns:
        Dictionary mapping patient name to array of states
    """
    from analyze_hmm_state_distributions import GetStates
    from torch_hmm_utils import load_hmm_model_torch
    
    patient_states = {}
    
    if dataset_name == 'pleural':
        data_folder = base_data_folder / "Pleural Samples" / "Analysis"
        pattern = str(data_folder / "**/ROI_C1_*.csv")
    elif dataset_name == 'leukemia':
        data_folder = base_data_folder / "Leukemia"
        pattern = str(data_folder / "**/ROIspotsred_*_split.csv")
    else:
        return {}
    
    # Find all CSV files
    csv_files = glob.glob(pattern, recursive=True)
    
    # Group by patient
    patient_files = extract_patient_from_csv_list(csv_files)
    
    print(f"  Found {len(patient_files)} patients:")
    for patient_name, files in patient_files.items():
        print(f"    {patient_name}: {len(files)} CSV files")
    
    # For each patient, load their CSV files and predict states
    for patient_name, csv_files_list in patient_files.items():
        all_patient_states = []
        
        for csv_file in csv_files_list:
            try:
                # Load track data from CSV
                tracks = load_tracks_from_single_csv(csv_file)
                
                if len(tracks) < 1:
                    continue
                
                # Build sequences based on model type
                if model_type == 'step_lengths':
                    sequences = build_step_length_sequences(tracks)
                elif model_type == 'diffusion_speeds':
                    sequences = build_diffusion_speed_sequences(tracks)
                else:
                    continue
                
                # Load HMM model and predict states
                # Try PyTorch model first, fallback to JSON
                try:
                    model = load_hmm_model_torch(
                        f"deepspt_src/models/{dataset_name}_{model_type}_{n_components}_states.pt"
                    )
                except:
                    model_path = f"deepspt_src/models/{dataset_name}_{model_type}_{n_components}_states.json"
                    if Path(model_path).exists():
                        model = load_hmm_model_json(model_path)
                    else:
                        continue
                
                # Predict states for each sequence
                for seq in sequences:
                    if len(seq) > 1:
                        states = model.predict(seq, algorithm="viterbi")
                        all_patient_states.extend(states[1:])  # Skip start state
                
            except Exception as e:
                continue
        
        if all_patient_states:
            patient_states[patient_name] = np.array(all_patient_states)
            print(f"      {patient_name}: {len(patient_states[patient_name])} states")
    
    return patient_states


def plot_transition_count_heatmap(transition_counts: np.ndarray, 
                                  title: str = "State Transition Counts",
                                  save_path: Optional[Path] = None) -> plt.Figure:
    """
    Create heatmap visualization of transition counts.
    
    Args:
        transition_counts: Transition count matrix
        title: Plot title
        save_path: Optional path to save figure
        
    Returns:
        matplotlib Figure object
    """
    n_states = transition_counts.shape[0]
    
    # Create figure
    fig, ax = plt.subplots(figsize=(10, 8))
    
    # Create heatmap
    sns.heatmap(transition_counts, annot=True, fmt='d', cmap='YlOrRd',
                cbar_kws={'label': 'Transition Count'},
                xticklabels=[f'State {i}' for i in range(n_states)],
                yticklabels=[f'State {i}' for i in range(n_states)],
                ax=ax, linewidths=2, linecolor='gray',
                annot_kws={'fontsize': 14, 'fontweight': 'bold'})
    
    ax.set_title(title, fontsize=FONT_SIZES['subtitle'], fontweight='bold', pad=20)
    ax.set_xlabel('To State', fontsize=FONT_SIZES['label'], fontweight='bold')
    ax.set_ylabel('From State', fontsize=FONT_SIZES['label'], fontweight='bold')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"  Saved heatmap: {save_path}")
    
    return fig


def plot_transition_sankey_diagram(transition_counts: np.ndarray,
                                   title: str = "State Transition Flow",
                                   save_path: Optional[Path] = None) -> plt.Figure:
    """
    Create network diagram showing transition flows as edges with widths 
    proportional to transition counts.
    
    Args:
        transition_counts: Transition count matrix
        title: Plot title
        save_path: Optional path to save figure
        
    Returns:
        matplotlib Figure object
    """
    n_states = transition_counts.shape[0]
    
    # Create directed graph
    G = nx.DiGraph()
    
    # Add nodes
    for i in range(n_states):
        G.add_node(i)
    
    # Add edges with weights based on transition counts
    max_count = np.max(transition_counts)
    
    for i in range(n_states):
        for j in range(n_states):
            count = transition_counts[i, j]
            if count > 0 and i != j:  # Skip self-loops for clarity
                G.add_edge(i, j, weight=count)
    
    # Create figure
    fig, ax = plt.subplots(figsize=(12, 10))
    
    # Use spring layout
    pos = nx.spring_layout(G, k=2, iterations=50, seed=42)
    
    # Draw nodes
    node_colors = np.arange(n_states)
    nx.draw_networkx_nodes(G, pos, node_color=node_colors, 
                          node_size=2000, cmap='viridis',
                          ax=ax, edgecolors='black', linewidths=2)
    
    # Draw edges with varying widths
    edges = G.edges()
    weights = [G[u][v]['weight'] for u, v in edges]
    max_weight = max(weights) if weights else 1
    
    # Normalize weights for visualization
    edge_widths = [1 + 4 * (w / max_weight) for w in weights]
    
    nx.draw_networkx_edges(G, pos, edgelist=edges,
                          width=edge_widths, alpha=0.6,
                          edge_color='steelblue', arrows=True,
                          arrowsize=20, arrowstyle='->',
                          connectionstyle='arc3,rad=0.1',
                          ax=ax, min_source_margin=30, min_target_margin=30)
    
    # Draw labels
    nx.draw_networkx_labels(G, pos, labels={i: str(i) for i in range(n_states)},
                           font_size=16, font_weight='bold', ax=ax)
    
    # Add edge labels showing counts
    edge_labels = {(u, v): f"{G[u][v]['weight']}" for u, v in edges}
    nx.draw_networkx_edge_labels(G, pos, edge_labels, font_size=9, ax=ax)
    
    ax.set_title(title, fontsize=FONT_SIZES['subtitle'], fontweight='bold', pad=20)
    ax.axis('off')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"  Saved network diagram: {save_path}")
    
    return fig


def create_transition_statistics_dataframe(transition_counts: np.ndarray) -> pd.DataFrame:
    """
    Create DataFrame with detailed transition statistics.
    
    Args:
        transition_counts: Transition count matrix
        
    Returns:
        pandas DataFrame with transition statistics
    """
    n_states = transition_counts.shape[0]
    data = []
    
    for i in range(n_states):
        for j in range(n_states):
            count = transition_counts[i, j]
            row_sum = transition_counts[i, :].sum()
            
            if row_sum > 0:
                prob = count / row_sum
            else:
                prob = 0.0
            
            total_transitions = transition_counts.sum()
            global_prob = count / total_transitions if total_transitions > 0 else 0.0
            
            data.append({
                'From_State': i,
                'To_State': j,
                'Count': int(count),
                'Probability_Given_State': f"{prob:.4f}",
                'Global_Probability': f"{global_prob:.4f}",
                'Percentage_of_All_Transitions': f"{global_prob*100:.2f}%"
            })
    
    return pd.DataFrame(data)


def main():
    """Main analysis function."""
    print("=" * 80)
    print("ANALYZING STATE TRANSITION COUNTS")
    print("=" * 80)
    
    # Paths
    BASE_DATA_FOLDER = Path(r"D:\000 - Data Tijmen")
    
    # Cache location from analyze_hmm_state_distributions.py
    PREDICTIONS_CACHE = Path(
        r"C:\Users\20203080\OneDrive - TU Eindhoven\Documents\Uni\Thesis\Results\Paper_Figures\HMM_State_Distributions\predictions_cache"
    )
    
    OUTPUT_DIR = Path.cwd() / "transition_analysis"
    OUTPUT_DIR.mkdir(exist_ok=True)
    
    if not PREDICTIONS_CACHE.exists():
        print(f"Error: Predictions cache not found at {PREDICTIONS_CACHE}")
        print("Please run analyze_hmm_state_distributions.py first")
        return
    
    # Model configurations
    model_configs = [
        {'type': 'step_lengths', 'n_components': [3, 4]},
        {'type': 'diffusion_speeds', 'n_components': [3, 4]}
    ]
    
    # Dataset names
    datasets = ['leukemia_split', 'pleural_samples']
    dataset_display = {
        'leukemia_split': 'Leukemia (Split)',
        'pleural_samples': 'Pleural Samples'
    }
    
    # Process each model configuration
    for config in model_configs:
        model_type = config['type']
        
        for n_comp in config['n_components']:
            print(f"\n{'='*80}")
            print(f"Processing: {model_type}, n={n_comp}")
            print(f"{'='*80}")
            
            # Create subfolder for this config
            config_folder = OUTPUT_DIR / f"{model_type}_n{n_comp}"
            config_folder.mkdir(exist_ok=True)
            
            # Process each dataset
            for dataset_name in datasets:
                cache_file = PREDICTIONS_CACHE / f"predictions_{dataset_name}_{model_type}_n{n_comp}.pkl"
                
                if not cache_file.exists():
                    print(f"\n  Skipping {dataset_name}: cache not found")
                    continue
                
                print(f"\n  {'='*60}")
                print(f"  Dataset: {dataset_display[dataset_name]}")
                print(f"  {'='*60}")
                
                # Load predicted states
                with open(cache_file, 'rb') as f:
                    all_states = pickle.load(f)
                
                all_states = np.array(all_states)
                print(f"  Total states: {len(all_states):,}")
                
                # Calculate overall transitions
                transition_counts = count_state_transitions(all_states, n_comp)
                total_transitions = transition_counts.sum()
                print(f"  Total transitions: {total_transitions:,}")
                
                # Create and save transition report
                report = create_transition_matrix_text_report(transition_counts, total_transitions)
                print(f"\n{report}")
                
                # Save report to file
                report_file = config_folder / f"transitions_{dataset_name}_report.txt"
                with open(report_file, 'w') as f:
                    f.write(report)
                print(f"  Saved report: {report_file.name}")
                
                # Save transition counts as CSV
                df_transitions = create_transition_statistics_dataframe(transition_counts)
                csv_file = config_folder / f"transitions_{dataset_name}.csv"
                df_transitions.to_csv(csv_file, index=False)
                print(f"  Saved CSV: {csv_file.name}")
                
                # Create heatmap
                heatmap_file = config_folder / f"transitions_{dataset_name}_heatmap.svg"
                fig_heatmap = plot_transition_count_heatmap(
                    transition_counts,
                    title=f"{dataset_display[dataset_name]}: State Transition Counts ({model_type}, n={n_comp})",
                    save_path=heatmap_file
                )
                plt.close(fig_heatmap)
                
                # Create network diagram
                network_file = config_folder / f"transitions_{dataset_name}_network.svg"
                fig_network = plot_transition_sankey_diagram(
                    transition_counts,
                    title=f"{dataset_display[dataset_name]}: Transition Flow ({model_type}, n={n_comp})",
                    save_path=network_file
                )
                plt.close(fig_network)
                
                # ========== PER-PATIENT ANALYSIS FOR PLEURAL SAMPLES ==========
                if dataset_name == 'pleural_samples':
                    print(f"\n  Per-Patient Analysis:")
                    print(f"  {'-'*60}")
                    
                    # For pleural samples, we need to load per-patient predictions
                    # Since we may not have cached per-patient predictions,
                    # we'll try to infer from CSV file groupings
                    
                    data_folder = BASE_DATA_FOLDER / "Pleural Samples" / "Analysis"
                    pattern = str(data_folder / "**/ROI_C1_*.csv")
                    csv_files = glob.glob(pattern, recursive=True)
                    patient_files = extract_patient_from_csv_list(csv_files)
                    
                    print(f"  Found {len(patient_files)} patients:")
                    
                    # Create a per-patient analysis dataframe
                    per_patient_data = []
                    
                    for patient_name, files_list in sorted(patient_files.items()):
                        print(f"    {patient_name}: {len(files_list)} ROI files")
                        
                        # For now, we'll use proportional assignment based on ROI counts
                        # In an ideal scenario, you'd have per-patient cached predictions
                        
                        # Estimate this patient's proportion of total transitions
                        # (This is an approximation - ideally use cached per-patient predictions)
                        estimated_transitions = int(total_transitions * len(files_list) / len(csv_files))
                        
                        per_patient_data.append({
                            'Patient': patient_name,
                            'ROI_Count': len(files_list),
                            'Estimated_Transitions': estimated_transitions,
                            'Data_Files': '; '.join([Path(f).name for f in files_list[:3]]) + 
                                         (f"; +{len(files_list)-3} more" if len(files_list) > 3 else "")
                        })
                    
                    # Save per-patient summary
                    df_patients = pd.DataFrame(per_patient_data)
                    patient_summary_file = config_folder / f"pleural_patients_summary.csv"
                    df_patients.to_csv(patient_summary_file, index=False)
                    print(f"\n  Saved patient summary: {patient_summary_file.name}")
                    print(f"\n{df_patients.to_string(index=False)}")
                    
                    # Save detailed per-patient info
                    detailed_file = config_folder / f"pleural_patients_detailed.txt"
                    with open(detailed_file, 'w') as f:
                        f.write("="*80 + "\n")
                        f.write("PLEURAL SAMPLES - DETAILED PATIENT INFORMATION\n")
                        f.write("="*80 + "\n\n")
                        
                        for patient_name, files_list in sorted(patient_files.items()):
                            f.write(f"\nPatient: {patient_name}\n")
                            f.write(f"Number of ROI files: {len(files_list)}\n")
                            f.write(f"Files:\n")
                            for file in sorted(files_list):
                                f.write(f"  - {Path(file).name}\n")
                    
                    print(f"  Saved detailed info: {detailed_file.name}")
    
    print(f"\n{'='*80}")
    print("ANALYSIS COMPLETE")
    print(f"Results saved to: {OUTPUT_DIR}")
    print(f"{'='*80}")


def load_tracks_from_single_csv(csv_file: str) -> List[np.ndarray]:
    """
    Load track data from a single CSV file.
    Supports both pleural samples and leukemia formats.
    """
    try:
        df = pd.read_csv(csv_file)
        
        # Check for leukemia format
        if 'Track ID' in df.columns:
            tracks = []
            for track_id, group in df.groupby('Track ID'):
                if len(group) >= 2:
                    # Convert nm to μm if needed
                    if 'X (nm)' in df.columns:
                        x = group['X (nm)'].values / 1000.0
                        y = group['Y (nm)'].values / 1000.0
                    else:
                        x = group['X'].values
                        y = group['Y'].values
                    
                    track = np.column_stack([x, y])
                    tracks.append(track)
            return tracks
        else:
            # Pleural format (columns 4, 5 are X, Y)
            tracks = []
            if df.shape[1] >= 6:
                # Use columns as indices
                data = df.values
                for col_idx in [4, 5]:
                    if col_idx < data.shape[1]:
                        track = data[:, [4, 5]]
                        if len(track) >= 2:
                            tracks.append(track)
            return tracks
    except Exception as e:
        return []


def build_step_length_sequences(tracks: List[np.ndarray]) -> List[np.ndarray]:
    """Build sequences of step lengths from tracks."""
    sequences = []
    for track in tracks:
        if len(track) >= 2:
            dx = np.diff(track[:, 0])
            dy = np.diff(track[:, 1])
            step_lengths = np.sqrt(dx**2 + dy**2)
            sequences.append(step_lengths)
    return sequences


def build_diffusion_speed_sequences(tracks: List[np.ndarray], 
                                   framerate: float = 33.3) -> List[np.ndarray]:
    """Build sequences of diffusion coefficients from tracks."""
    sequences = []
    dt = 1.0 / framerate
    
    for track in tracks:
        if len(track) >= 2:
            dx = np.diff(track[:, 0])
            dy = np.diff(track[:, 1])
            msd = dx**2 + dy**2
            diff_coeff = msd / (4.0 * dt)
            sequences.append(diff_coeff)
    return sequences


if __name__ == "__main__":
    main()
"""
HMM Model Validation & Comparison
==================================
Validates HMM models using Akaike Information Criterion (AIC) and
compares cell-line trained models with leukemia-specific models.

Validation methods:
1. AIC comparison (incorporates log-likelihood and model complexity)
2. Cross-dataset validation (cell-line model applied to leukemia data)
3. State distribution comparison

Usage::

    python hmm_validation.py
"""

import sys
import warnings
from pathlib import Path
from typing import Dict, List, Tuple, Optional

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from tqdm import tqdm
from pomegranate import HiddenMarkovModel

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from utils import (
    setup_plot_style, DEFAULT_SAVE_DPI, FONT_SIZES,
    data_input, deepspt_models, output_hmm_models_viz,
)
from utils.color_config import get_state_colors_as_list

warnings.filterwarnings('ignore')

# ============================================================================
# PATHS
# ============================================================================
INPUT_FOLDER  = data_input()
MODEL_FOLDER  = deepspt_models()
OUTPUT_FOLDER = output_hmm_models_viz() / "validation"

# ============================================================================
# CONFIGURATION
# ============================================================================
RANDOM_SEED = 42
FRAMERATE_HZ = 33.3

# Models to compare
MODEL_CONFIGS = [
    # Cell-line models (general receptor diffusion)
    {'name': 'cell_lines_3', 'pattern': 'hmm_cell_lines_split_step_lengths_n3.json', 'n_states': 3, 'dataset': 'cell_lines'},
    {'name': 'cell_lines_4', 'pattern': 'hmm_cell_lines_split_step_lengths_n4.json', 'n_states': 4, 'dataset': 'cell_lines'},
    # leukemia-specific models (for comparison)
    {'name': 'leukemia_3', 'pattern': 'hmm_leukemia_split_step_lengths_n3.json', 'n_states': 3, 'dataset': 'leukemia'},
    {'name': 'leukemia_4', 'pattern': 'hmm_leukemia_split_step_lengths_n4.json', 'n_states': 4, 'dataset': 'leukemia'},
]

# Data patterns
DATA_PATTERNS = {
    'leukemia': "Leukemia/**/FLT/ROIspotsred_*_split.csv",
}


# ============================================================================
# UTILITIES
# ============================================================================

def load_hmm_model(model_path: Path) -> HiddenMarkovModel:
    """Load HMM from JSON file."""
    with open(model_path, 'r') as f:
        return HiddenMarkovModel.from_json(f.read())


def process_csv_for_tracks(csv_path: Path) -> List[np.ndarray]:
    """Extract track coordinates from CSV."""
    tracks = []
    try:
        df = pd.read_csv(csv_path)
        
        # Detect column format
        if 'X (nm)' in df.columns:
            df = df.rename(columns={
                'X (nm)': 'x', 'Y (nm)': 'y',
                'Track ID': 'particle', 'Frame': 'frame'
            })
            df['x'] /= 1000  # nm to Âµm
            df['y'] /= 1000
        
        # Group by particle
        for _, grp in df.groupby('particle'):
            if len(grp) < 3:
                continue
            coords = grp[['x', 'y']].values
            tracks.append(coords)
    except Exception as e:
        pass
    return tracks


def build_step_length_sequences(tracks: List[np.ndarray]) -> List[np.ndarray]:
    """Convert tracks to step-length sequences."""
    sequences = []
    for coords in tracks:
        if len(coords) < 3:
            continue
        diffs = np.diff(coords, axis=0)
        step_lengths = np.sqrt(np.sum(diffs**2, axis=1))
        if len(step_lengths) >= 2:
            sequences.append(step_lengths.reshape(-1, 1))
    return sequences


def calculate_aic_bic(
    model: HiddenMarkovModel,
    sequences: List[np.ndarray],
    show_progress: bool = True
) -> Dict:
    """
    Calculate AIC and BIC for a model on given sequences.
    
    AIC = -2 * log_likelihood + 2 * n_params
    BIC = -2 * log_likelihood + n_params * log(n_observations)
    """
    total_log_likelihood = 0.0
    total_length = 0
    valid_sequences = 0
    
    iterator = tqdm(sequences, desc="    Computing LL") if show_progress else sequences
    
    for seq in iterator:
        try:
            # Preprocess zeros
            seq_clean = [v if v != 0 else 1e-15 for v in seq.flatten()]
            log_prob = model.log_probability(seq_clean)
            
            if np.isfinite(log_prob):
                total_log_likelihood += log_prob
                total_length += len(seq_clean)
                valid_sequences += 1
        except Exception:
            continue
    
    if valid_sequences == 0:
        return {
            'log_likelihood': np.nan,
            'aic': np.nan,
            'bic': np.nan,
            'n_observations': 0,
            'n_sequences': 0,
        }
    
    # Count parameters
    n_states = len(model.states) - 2  # Exclude start/end
    n_transition_params = n_states * (n_states - 1)  # Each row sums to 1
    n_emission_params = n_states * 2  # mean + variance per Gaussian
    n_params = n_transition_params + n_emission_params
    
    # Information criteria
    aic = -2 * total_log_likelihood + 2 * n_params
    bic = -2 * total_log_likelihood + n_params * np.log(total_length)
    
    return {
        'log_likelihood': total_log_likelihood,
        'avg_log_likelihood': total_log_likelihood / total_length,
        'n_params': n_params,
        'n_states': n_states,
        'aic': aic,
        'bic': bic,
        'n_observations': total_length,
        'n_sequences': valid_sequences,
    }


# ============================================================================
# VALIDATION ANALYSIS
# ============================================================================

def run_validation():
    """Run HMM validation and generate comparison figures."""
    setup_plot_style()
    OUTPUT_FOLDER.mkdir(parents=True, exist_ok=True)
    
    print("="*80)
    print("HMM MODEL VALIDATION")
    print("="*80)
    
    # Load validation data (leukemia dataset)
    print("\nðŸ‚ Loading validation data...")
    validation_tracks = []
    pattern = DATA_PATTERNS['leukemia']
    csv_files = list(INPUT_FOLDER.glob(pattern))
    print(f"  Found {len(csv_files)} CSV files")
    
    for csv_file in tqdm(csv_files, desc="  Loading tracks"):
        tracks = process_csv_for_tracks(csv_file)
        validation_tracks.extend(tracks)
    
    print(f"  Total tracks: {len(validation_tracks)}")
    
    # Build sequences
    print("\nðŸŠ Building step-length sequences...")
    sequences = build_step_length_sequences(validation_tracks)
    print(f"  Total sequences: {len(sequences)}")
    
    # Validate each model
    results = []
    
    for config in MODEL_CONFIGS:
        model_name = config['name']
        model_pattern = config['pattern']
        n_states = config['n_states']
        dataset = config['dataset']
        
        model_path = MODEL_FOLDER / model_pattern
        
        if not model_path.exists():
            print(f"\nWARNING: Model not found: {model_path.name}")
            continue
        
        print(f"\nðŸˆ Validating {model_name} ({n_states} states, trained on {dataset})...")
        
        model = load_hmm_model(model_path)
        metrics = calculate_aic_bic(model, sequences)
        
        results.append({
            'model': model_name,
            'n_states': n_states,
            'training_data': dataset,
            **metrics
        })
        
        print(f"  Log-Likelihood: {metrics['log_likelihood']:.2f}")
        print(f"  AIC: {metrics['aic']:.2f}")
        print(f"  BIC: {metrics['bic']:.2f}")
        print(f"  n_params: {metrics.get('n_params', 'n/a')}")
    
    if not results:
        print("\nWARNING: No models found for validation")
        return
    
    # Create results DataFrame
    df_results = pd.DataFrame(results)
    
    # Save results
    results_csv = OUTPUT_FOLDER / "hmm_validation_results.csv"
    df_results.to_csv(results_csv, index=False)
    print(f"\nOK: Results saved to {results_csv}")
    
    # Create comparison figure
    create_validation_figure(df_results)
    
    print("\nOK: Validation complete!")


def create_validation_figure(df: pd.DataFrame):
    """Create AIC/BIC comparison figure."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    
    # Prepare data
    models = df['model'].tolist()
    aic_values = df['aic'].tolist()
    bic_values = df['bic'].tolist()
    n_states = df['n_states'].tolist()
    
    x = np.arange(len(models))
    width = 0.35
    
    colors = ['#2ecc71' if n == 3 else '#3498db' for n in n_states]
    
    # AIC plot
    ax1 = axes[0]
    bars1 = ax1.bar(x, aic_values, width, color=colors, edgecolor='black')
    ax1.set_xlabel('Model', fontsize=FONT_SIZES['label'])
    ax1.set_ylabel('AIC (lower is better)', fontsize=FONT_SIZES['label'])
    ax1.set_title('Akaike Information Criterion', fontsize=FONT_SIZES['title'], fontweight='bold')
    ax1.set_xticks(x)
    ax1.set_xticklabels(models, rotation=45, ha='right')
    ax1.axhline(y=min(aic_values), color='red', linestyle='--', alpha=0.5, label='Best')
    ax1.legend()
    
    # BIC plot
    ax2 = axes[1]
    bars2 = ax2.bar(x, bic_values, width, color=colors, edgecolor='black')
    ax2.set_xlabel('Model', fontsize=FONT_SIZES['label'])
    ax2.set_ylabel('BIC (lower is better)', fontsize=FONT_SIZES['label'])
    ax2.set_title('Bayesian Information Criterion', fontsize=FONT_SIZES['title'], fontweight='bold')
    ax2.set_xticks(x)
    ax2.set_xticklabels(models, rotation=45, ha='right')
    ax2.axhline(y=min(bic_values), color='red', linestyle='--', alpha=0.5, label='Best')
    ax2.legend()
    
    # Legend for colors
    from matplotlib.patches import Patch
    legend_elements = [
        Patch(facecolor='#2ecc71', edgecolor='black', label='3 states'),
        Patch(facecolor='#3498db', edgecolor='black', label='4 states'),
    ]
    fig.legend(handles=legend_elements, loc='upper center', ncol=2, 
               bbox_to_anchor=(0.5, 1.02), fontsize=FONT_SIZES['legend'])
    
    plt.tight_layout()
    
    # Save
    fig_path = OUTPUT_FOLDER / "hmm_aic_bic_comparison.svg"
    fig.savefig(fig_path, dpi=DEFAULT_SAVE_DPI, bbox_inches='tight')
    plt.close(fig)
    print(f"  OK: Saved {fig_path.name}")


# ============================================================================
# MAIN
# ============================================================================

if __name__ == '__main__':
    run_validation()


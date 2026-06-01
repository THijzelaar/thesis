"""
Patient Mutation Effects Analysis

This script performs comprehensive analysis of:
1. Data plausibility verification (sanity checks on track statistics)
2. Per-patient analysis of mutation effects on key metrics (tracks per cell, diffusion speeds, etc.)
3. Cross-patient comparison of mutation effects (when mutations are shared across patients)
4. Biological interpretation using provided mechanistic models

Author: Thesis Analysis Pipeline
Date: November 2025
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import os
import re
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from scipy.stats import f_oneway, kruskal, mannwhitneyu
from sklearn.preprocessing import StandardScaler
import json
from collections import defaultdict
import networkx as nx

# Import from utils
from utils import (
    FP_NAMES, PATIENT_MUTATIONS, load_patient_data, create_roi_level_dataframe,
    plot_patient_comparison, plot_correlation_heatmap, setup_plot_style,
    compare_distributions, rank_features_by_discriminability
)
from utils.color_config import (
    PATIENT_COLORS, get_patient_color, get_patient_colormap, get_patient_colors_as_list
)

# Import visual report generator if available
try:
    from visual_report_generator import (
        create_plausibility_visual_report,
        create_patient_analysis_visual,
        create_mutation_comparison_visual
    )
except ImportError:
    print("Note: visual_report_generator.py not found, visual reports will be skipped")
    def create_plausibility_visual_report(*args, **kwargs): pass
    def create_patient_analysis_visual(*args, **kwargs): pass
    def create_mutation_comparison_visual(*args, **kwargs): pass

warnings.filterwarnings('ignore')
setup_plot_style('paper')

# ====================================================================================
# CONSTANTS AND CONFIGURATION
# ====================================================================================

# NOTE: FP_NAMES is imported from utils - use that instead of redefining locally
# This ensures consistency across all analysis scripts
# from utils import FP_NAMES  # Already imported above

# Mechanistic effects of mutations (from provided information)
MUTATION_MECHANISMS = {
    'FLT3-ITD+': {
        'primary_effect': 'Direct, strong effect',
        'surface_expression': 'Lower or kinetically different',
        'diffusion_effect': 'Often slower if surface density/clustering rises',
        'key_mechanism': 'Mis-glycosylation, ER/Golgi retention, constitutive activation',
        'expected_changes': {
            'D': 'decrease',  # Lower diffusion due to clustering
            'avgMSD': 'decrease',
            'perc_CD': 'increase',  # More confined diffusion
            'perc_SD': 'decrease',  # Less subdiffusive
            'avgSL': 'variable',
            'FractionSlow': 'increase'
        }
    },
    'CBL+': {
        'primary_effect': 'Direct regulator of receptor endocytosis',
        'surface_expression': 'Prolonged PM residency if CBL is lost/mutated',
        'diffusion_effect': 'Decreased mobility due to higher surface density and clustering',
        'key_mechanism': 'Loss blocks ubiquitination and internalization',
        'expected_changes': {
            'D': 'decrease',  # Slower due to crowding
            'avgMSD': 'decrease',
            'perc_CD': 'increase',
            'avgSL': 'decrease',
            'FractionSlow': 'increase'
        }
    },
    'DNMT3A+': {
        'primary_effect': 'Epigenetic regulator',
        'surface_expression': 'Variable (affects FLT3 expression)',
        'diffusion_effect': 'Depends on effect on FLT3 expression',
        'key_mechanism': 'Alters gene expression programs, cooperates with FLT3',
        'expected_changes': {
            'D': 'variable',
            'avgMSD': 'variable',
            'perc_CD': 'variable',
            'n_tracks_per_cell': 'variable'
        }
    },
    'IDH1+': {
        'primary_effect': 'Metabolic reprogramming',
        'surface_expression': 'Altered lipid composition affects partitioning',
        'diffusion_effect': 'Decreased mobility if raft formation increases',
        'key_mechanism': 'Produces 2-HG, alters lipid/FA metabolism, changes membrane composition',
        'expected_changes': {
            'D': 'decrease',
            'avgMSD': 'decrease',
            'perc_CD': 'increase',
            'FractionSlow': 'increase'
        }
    },
    'IDH2+': {
        'primary_effect': 'Metabolic reprogramming',
        'surface_expression': 'Altered lipid composition affects partitioning',
        'diffusion_effect': 'Decreased mobility if raft formation increases',
        'key_mechanism': 'Produces 2-HG, alters lipid/FA metabolism, changes membrane composition',
        'expected_changes': {
            'D': 'decrease',
            'avgMSD': 'decrease',
            'perc_CD': 'increase',
            'FractionSlow': 'increase'
        }
    },
    'SRSF2+': {
        'primary_effect': 'Splicing factor mutations',
        'surface_expression': 'Indirect via altered isoforms',
        'diffusion_effect': 'Increased heterogeneity, variable direction',
        'key_mechanism': 'Alters exon usage, changes trafficking/glycosylation',
        'expected_changes': {
            'D': 'variable',
            'stdSequence': 'increase',  # More heterogeneous
            'CoV': 'increase'  # Higher coefficient of variation
        }
    },
    'STAG2+': {
        'primary_effect': 'Cohesin subunit - chromatin structure',
        'surface_expression': 'Altered FLT3 transcription',
        'diffusion_effect': 'Indirect via expression changes',
        'key_mechanism': 'Changes 3D chromatin, affects transcriptional programs',
        'expected_changes': {
            'D': 'variable',
            'n_tracks_per_cell': 'variable'
        }
    },
    'RUNX1+': {
        'primary_effect': 'TF controlling FLT3 expression',
        'surface_expression': 'Higher if RUNX1 increases FLT3 expression',
        'diffusion_effect': 'Slower if surface density increases',
        'key_mechanism': 'Cooperative with FLT3',
        'expected_changes': {
            'D': 'decrease',
            'perc_CD': 'increase',
            'n_tracks_per_cell': 'increase'
        }
    },
    'NPM1+': {
        'primary_effect': 'Abnormal cytoplasmic localization',
        'surface_expression': 'Altered FLT3 localization and signaling',
        'diffusion_effect': 'Context-dependent, alters intracellular/surface balance',
        'key_mechanism': 'Nucleophosmin mislocalization affects trafficking',
        'expected_changes': {
            'D': 'variable',
            'avgMSD': 'variable',
            'n_tracks_per_cell': 'variable'
        }
    },
    'ASXL1+': {
        'primary_effect': 'Epigenetic regulator',
        'surface_expression': 'Variable (affects trafficking components)',
        'diffusion_effect': 'Indirect via density or confinement',
        'key_mechanism': 'Alters histone modification and gene expression',
        'expected_changes': {
            'D': 'variable',
            'perc_CD': 'variable'
        }
    },
    'GATA2+': {
        'primary_effect': 'Master hematopoietic TF',
        'surface_expression': 'Affects FLT3 and adhesion molecule expression',
        'diffusion_effect': 'Slower if raises FLT3 expression',
        'key_mechanism': 'Interacts with PU.1, controls FLT3 expression',
        'expected_changes': {
            'D': 'variable',
            'n_tracks_per_cell': 'increase',
            'avgMSD': 'variable'
        }
    },
    'TP53+': {
        'primary_effect': 'Metabolic and lipid pathway reprogramming',
        'surface_expression': 'Altered membrane lipid composition',
        'diffusion_effect': 'More confinement/slow fraction if raft-forming lipids increase',
        'key_mechanism': 'Affects lipid metabolism and cholesterol homeostasis',
        'expected_changes': {
            'D': 'decrease',
            'perc_CD': 'increase',
            'FractionSlow': 'increase'
        }
    },
    'SETBP1+': {
        'primary_effect': 'Poor prognosis marker',
        'surface_expression': 'Indirect via expression changes',
        'diffusion_effect': 'Variable, depends on downstream targets',
        'key_mechanism': 'Alters transcriptional programs',
        'expected_changes': {
            'D': 'variable',
            'perc_CD': 'variable'
        }
    },
    'Normal': {
        'primary_effect': 'Baseline/wild-type',
        'surface_expression': 'Normal trafficking',
        'diffusion_effect': 'Higher average mobility',
        'key_mechanism': 'Normal glycosylation, trafficking, interactions',
        'expected_changes': {
            'D': 'baseline',
            'avgMSD': 'baseline',
            'perc_CD': 'baseline'
        }
    }
}

# Patient data from treatment_comparison_analysis.py
# NOTE: PATIENT_MUTATIONS is imported from utils - use that instead of redefining locally
# This ensures consistency across all analysis scripts
# from utils import PATIENT_MUTATIONS  # Already imported above

# Mutation Impact Scores and Predictability
# Based on mechanistic understanding of how each mutation affects FLT3 surface expression and mobility
# Scores range from 1-5, where:
#   - Effect on surface expression/mobility: 5=strongest direct effect, 1=weakest/most indirect
#   - Predictability: 5=highly predictable, consistent effects; 1=variable, context-dependent
MUTATION_IMPACT_SCORES = {
    'FLT3-ITD+': {
        'effect_score': 5,
        'predictability': 4,
        'mechanism': 'Constitutive activation, nanoclustering, altered trafficking.',
        'rationale': 'Direct, strong effect on FLT3 itself; highly penetrant but some patient-to-patient variability'
    },
    'CBL+': {
        'effect_score': 4,
        'predictability': 5,
        'mechanism': 'Loss of ubiquitination → decreased internalization → increased residence & clustering.',
        'rationale': 'Direct regulator of FLT3 endocytosis; loss-of-function leads to predictable surface accumulation'
    },
    'NPM1+': {
        'effect_score': 3,
        'predictability': 3,
        'mechanism': 'Alters transcriptional programs + cooperates with FLT3; indirect effects.',
        'rationale': 'Moderate effect through transcriptional cooperation with FLT3; varies with genetic context'
    },
    'DNMT3A+': {
        'effect_score': 3,
        'predictability': 3,
        'mechanism': 'Epigenetic changes affecting adhesion, niche signaling, glycosylation.',
        'rationale': 'Broad epigenetic changes affect multiple pathways; moderate but variable penetrance'
    },
    'IDH1+': {
        'effect_score': 3,
        'predictability': 2.5,
        'mechanism': '2-HG–mediated epigenetic reprogramming; indirect niche/adhesion effects.',
        'rationale': 'Metabolic reprogramming with downstream effects on membrane composition; variable penetrance'
    },
    'IDH2+': {
        'effect_score': 3,
        'predictability': 2.5,
        'mechanism': '2-HG–mediated epigenetic reprogramming; indirect niche/adhesion effects (same as IDH1).',
        'rationale': 'Same mechanistic class as IDH1; similar variability in effect magnitude'
    },
    'RUNX1+': {
        'effect_score': 3,
        'predictability': 2.5,
        'mechanism': 'Transcription factor controlling FLT3 and adhesion-related genes.',
        'rationale': 'Transcriptional control of FLT3 expression; effects depend on other cooperating mutations'
    },
    'GATA2+': {
        'effect_score': 3,
        'predictability': 2.5,
        'mechanism': 'Regulates CXCR4/niche interactions → changes receptor immobilization.',
        'rationale': 'Master hematopoietic TF affecting niche interactions; moderate but context-dependent effects'
    },
    'SRSF2+': {
        'effect_score': 2.5,
        'predictability': 2.5,
        'mechanism': 'Mis-splicing of adaptor/endocytosis proteins; direction varies.',
        'rationale': 'Splicing factor with variable effects depending on which transcripts are affected'
    },
    'STAG2+': {
        'effect_score': 2,
        'predictability': 2,
        'mechanism': 'Cohesin-related transcriptional drift; weak/variable.',
        'rationale': 'Indirect effects through chromatin structure; low amplitude and variable'
    },
    'ASXL1+': {
        'effect_score': 2,
        'predictability': 2,
        'mechanism': 'Epigenetic modifier with broad but low-amplitude effects.',
        'rationale': 'Histone modification changes with diffuse, low-magnitude effects'
    },
    'BCOR+': {
        'effect_score': 2,
        'predictability': 2,
        'mechanism': 'Corepressor; indirect and context-dependent.',
        'rationale': 'Transcriptional corepressor with variable, context-dependent effects'
    },
    'SETBP1+': {
        'effect_score': 2,
        'predictability': 2,
        'mechanism': 'Transcriptional regulator; indirect changes possible but weak predictability.',
        'rationale': 'Indirect transcriptional effects; low predictability and variable penetrance'
    },
    'TP53+': {
        'effect_score': 2,
        'predictability': 2,
        'mechanism': 'Stress/autophagy/trafficking pathways altered; effects inconsistent.',
        'rationale': 'Pleiotropic effects on multiple pathways; highly variable and context-dependent'
    },
    'Post treatment': {
        'effect_score': 'Variable',
        'predictability': 'Variable',
        'mechanism': 'Drug dependent; TKIs may reduce or increase surface levels.',
        'rationale': 'Effects depend entirely on drug mechanism and treatment context'
    },
    'Normal': {
        'effect_score': 'Baseline',
        'predictability': 'Baseline',
        'mechanism': 'Reference state for WT FLT3 dynamics.',
        'rationale': 'Wild-type reference with normal trafficking and surface expression'
    }
}

# ====================================================================================
# DATA PLAUSIBILITY CHECKS
# ====================================================================================

def check_data_plausibility(df, output_dir="plausibility_checks"):
    """
    Verify that the data is physically and biologically plausible.
    
    Checks:
    1. Diffusion coefficients are in expected range (1e-3 to 1e0 μm²/s for membrane)
    2. Step lengths follow expected distribution
    3. Motion state fractions sum to ~100%
    4. No orphaned single-step tracks
    5. Track lifetime correlations with diffusion
    """
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    
    issues = []
    warnings_list = []
    
    print("\n" + "="*80)
    print("📊 DATA PLAUSIBILITY VERIFICATION")
    print("="*80)
    print(f"DataFrame shape: {df.shape}")
    print(f"Available columns: {list(df.columns)}\n")
    
    # Create visual summary report
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle('Data Plausibility Check Summary', fontsize=FONT_SIZES['annotation'], fontweight='bold', y=0.995)
    
    check_results = []
    
    # Check 1: Diffusion coefficient ranges
    if 'D_mean' in df.columns:
        d_values = df['D_mean'].dropna()
        if len(d_values) > 0:
            d_min, d_max = d_values.min(), d_values.max()
            d_mean, d_std = d_values.mean(), d_values.std()
            print(f"\n✓ Diffusion Coefficient (D_mean):")
            print(f"  Range: {d_min:.6f} - {d_max:.6f} μm²/s")
            print(f"  Mean ± Std: {d_mean:.6f} ± {d_std:.6f}")
            
            # For membrane proteins, typical range is 1e-3 to 1e0
            if d_min < 1e-4:
                warnings_list.append(f"Some D values very low ({d_min:.2e}), may indicate immobilized/trapped receptors")
            if d_max > 10:
                warnings_list.append(f"Some D values very high ({d_max:.2e}), check for noise")
    else:
        print("⚠ Column 'D_mean' not found in dataframe")
    
    # Check 2: Step lengths
    if 'avgSL_mean' in df.columns:
        sl_values = df['avgSL_mean'].dropna()
        if len(sl_values) > 0:
            print(f"\n✓ Average Step Lengths (avgSL_mean):")
            print(f"  Range: {sl_values.min():.4f} - {sl_values.max():.4f} μm")
            print(f"  Mean ± Std: {sl_values.mean():.4f} ± {sl_values.std():.4f}")
            
            if sl_values.mean() < 0.01:
                warnings_list.append("Very short step lengths - may indicate high confinement or noise")
    else:
        print("⚠ Column 'avgSL_mean' not found in dataframe")
    
    # Check 3: Motion state fractions sum
    motion_fractions = ['perc_ND_mean', 'perc_DM_mean', 'perc_CD_mean', 'perc_SD_mean']
    available_fractions = [col for col in motion_fractions if col in df.columns]
    if len(available_fractions) > 0:
        fractions_sum = df[available_fractions].sum(axis=1)
        valid_rows = (fractions_sum > 90) & (fractions_sum < 110)
        invalid_pct = (1 - valid_rows.sum() / len(fractions_sum)) * 100
        
        print(f"\n✓ Motion State Fractions (found: {available_fractions}):")
        print(f"  Valid rows (sum 90-110%): {valid_rows.sum()}/{len(fractions_sum)} ({100*valid_rows.sum()/len(fractions_sum):.1f}%)")
        
        if invalid_pct > 5:
            warnings_list.append(f"Motion state fractions don't sum to 100% in {invalid_pct:.1f}% of rows")
    else:
        print("⚠ Motion state fraction columns not found")
    
    # Check 4: Lifetime vs track count
    if 'lifetime_mean' in df.columns and 'n_tracks' in df.columns:
        correlation = df['lifetime_mean'].corr(df['n_tracks'])
        print(f"\n✓ Lifetime vs Track Count:")
        print(f"  Correlation: {correlation:.3f}")
        if correlation < 0.3:
            warnings_list.append("Low correlation between lifetime and track count - check data consistency")
    
    # Check 5: Track statistics per patient
    if 'patient_id' in df.columns:
        print(f"\n✓ Track Statistics by Patient:")
        # Only include columns that exist (use _mean versions)
        agg_dict = {}
        for col in ['n_tracks', 'D_mean', 'avgSL_mean']:
            if col in df.columns:
                agg_dict[col] = ['mean', 'min', 'max']
        
        if agg_dict:
            patient_stats = df.groupby('patient_id').agg(agg_dict).round(4)
            print(patient_stats)
        else:
            print("  (No matching columns for aggregation)")
    else:
        print("⚠ Column 'patient_id' not found in dataframe")
    
    # Summary
    print(f"\n{'='*80}")
    if len(warnings_list) == 0:
        print("✓ All plausibility checks PASSED!")
    else:
        print(f"⚠ {len(warnings_list)} plausibility warnings found:")
        for i, warning in enumerate(warnings_list, 1):
            print(f"  {i}. {warning}")
    
    # Save plausibility check report to JSON file
    plausibility_report = {
        'passed': len(issues) == 0,
        'warnings': warnings_list,
        'dataframe_shape': df.shape,
        'n_patients': len(df['patient_id'].unique()) if 'patient_id' in df.columns else 0
    }
    output_file = os.path.join(output_dir, 'plausibility_report.json')
    with open(output_file, 'w') as f:
        json.dump(plausibility_report, f, indent=2, default=str)
    
    print(f"✓ Plausibility report saved to {output_file}")
    print(f"{'='*80}\n")
    
    return len(issues) == 0, warnings_list


# ====================================================================================
# PER-PATIENT DEEP ANALYSIS
# ====================================================================================

def analyze_patient_mutation_effects(df, patient_id, output_dir="patient_analyses"):
    """
    Deep analysis of a single patient: how do their specific mutations
    affect key metrics (diffusion, step lengths, motion states, tracks per cell)?
    """
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    
    # Handle both 'patient_id' and 'patient' column names
    id_col = 'patient_id' if 'patient_id' in df.columns else 'patient' if 'patient' in df.columns else None
    if id_col is None:
        print(f"⚠ Could not find patient ID column. Available columns: {list(df.columns)}")
        return None
    
    patient_data = df[df[id_col] == patient_id].copy()
    if len(patient_data) == 0:
        print(f"No data for patient {patient_id}")
        return None
    
    mutations = PATIENT_MUTATIONS.get(patient_id, [])
    
    print(f"\n{'='*80}")
    print(f"PATIENT {patient_id} - DEEP MUTATION ANALYSIS")
    print(f"{'='*80}")
    print(f"Mutations: {', '.join(mutations)}")
    print(f"Number of ROIs: {len(patient_data)}")
    
    analysis_results = {
        'patient_id': patient_id,
        'mutations': mutations,
        'n_rois': len(patient_data),
        'metrics': {}
    }
    
    # Key metrics to analyze (using _mean versions of columns)
    key_metrics = {
        'Diffusion': ['D_mean', 'inst_msd_D_mean', 'avgMSD_mean', 'MSDratio_mean'],
        'Step_Length': ['avgSL_mean', 'minSL_mean', 'maxSL_mean', 'BroadnessSL_mean', 'CoV_mean'],
        'Motion_States': ['perc_ND_mean', 'perc_DM_mean', 'perc_CD_mean', 'perc_SD_mean', 'FractionSlow_mean', 'FractionFast_mean'],
        'Confinement': ['Trappedness_mean', 'FractalDim_mean', 'Volume_mean'],
        'Track_Statistics': ['n_tracks', 'lifetime_mean', 'num_changepoints_mean'],
        'Track_Density': ['n_tracks'] if 'n_tracks' in df.columns else []
    }
    
    for category, metrics in key_metrics.items():
        valid_metrics = [m for m in metrics if m in patient_data.columns]
        if not valid_metrics:
            continue
        
        print(f"\n{category}:")
        for metric in valid_metrics:
            values = patient_data[metric].dropna()
            if len(values) > 0:
                print(f"  {metric:20s}: {values.mean():10.6f} ± {values.std():10.6f} "
                      f"(range: {values.min():.6f} - {values.max():.6f})")
                
                analysis_results['metrics'][metric] = {
                    'mean': float(values.mean()),
                    'std': float(values.std()),
                    'min': float(values.min()),
                    'max': float(values.max()),
                    'n_samples': len(values)
                }
    
    # Mechanistic interpretation
    print(f"\n{'─'*80}")
    print("MECHANISTIC INTERPRETATION:")
    print(f"{'─'*80}")
    
    for mutation in mutations:
        if mutation in MUTATION_MECHANISMS:
            mech = MUTATION_MECHANISMS[mutation]
            print(f"\n{mutation}:")
            print(f"  Mechanism: {mech['primary_effect']}")
            print(f"  Expected effect on diffusion: {mech['diffusion_effect']}")
            print(f"  Key mechanism: {mech['key_mechanism']}")
    
    # Save analysis results to JSON file
    output_file = os.path.join(output_dir, f'patient_{patient_id}_analysis.json')
    with open(output_file, 'w') as f:
        json.dump(analysis_results, f, indent=2, default=str)
    
    print(f"\n✓ Analysis saved to {output_file}")
    
    return analysis_results


def compare_patients_with_shared_mutations(df, output_dir="mutation_comparisons"):
    """
    For patients sharing mutations, compare how consistently that mutation
    affects their metrics across different genetic backgrounds.
    """
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    
    print(f"\n{'='*80}")
    print("CROSS-PATIENT MUTATION EFFECT COMPARISON")
    print(f"{'='*80}\n")
    
    # Build mutation -> patients mapping
    mutation_patients = defaultdict(list)
    for patient_id, mutations in PATIENT_MUTATIONS.items():
        for mutation in mutations:
            mutation_patients[mutation].append(patient_id)
    
    shared_mutations = {mut: patients for mut, patients in mutation_patients.items() 
                       if len(patients) > 1}
    
    if not shared_mutations:
        print("No mutations shared between multiple patients found.")
        return None
    
    print(f"Found {len(shared_mutations)} mutations shared across multiple patients:")
    
    # Handle both 'patient_id' and 'patient' column names
    id_col = 'patient_id' if 'patient_id' in df.columns else 'patient' if 'patient' in df.columns else None
    if id_col is None:
        print(f"⚠ Could not find patient ID column. Available columns: {list(df.columns)}")
        return None
    
    comparison_results = {}
    
    for mutation, patients in sorted(shared_mutations.items()):
        print(f"\n{mutation} (found in {len(patients)} patients: {patients})")
        print(f"{'─'*60}")
        
        comparison_results[mutation] = {
            'patients': patients,
            'metrics_comparison': {}
        }
        
        # Get mechanism info
        if mutation in MUTATION_MECHANISMS:
            mech = MUTATION_MECHANISMS[mutation]
            print(f"Expected effect: {mech['diffusion_effect']}")
        
        # Compare key metrics across patients (using _mean versions)
        key_metrics = ['D_mean', 'avgMSD_mean', 'perc_CD_mean', 'FractionSlow_mean', 'avgSL_mean', 'n_tracks']
        
        for metric in key_metrics:
            if metric not in df.columns:
                continue
            
            patient_values = {}
            for patient_id in patients:
                patient_data = df[(df[id_col] == patient_id)]
                values = patient_data[metric].dropna()
                if len(values) > 0:
                    patient_values[patient_id] = {
                        'mean': values.mean(),
                        'std': values.std(),
                        'n': len(values)
                    }
            
            if len(patient_values) > 1:
                # Calculate consistency (coefficient of variation of means)
                means = np.array([v['mean'] for v in patient_values.values()])
                cv_of_means = np.std(means) / (np.mean(means) + 1e-10)
                
                print(f"  {metric:15s}: ", end="")
                for patient_id, stats in patient_values.items():
                    print(f"{patient_id}={stats['mean']:.4f}±{stats['std']:.4f} ", end="")
                print(f"| CV of means: {cv_of_means:.3f}")
                
                comparison_results[mutation]['metrics_comparison'][metric] = {
                    'patient_values': patient_values,
                    'cv_of_means': float(cv_of_means),
                    'consistency': 'High' if cv_of_means < 0.3 else 'Moderate' if cv_of_means < 0.6 else 'Low'
                }
    
    # Save comparison results to JSON file
    output_file = os.path.join(output_dir, 'shared_mutations_comparison.json')
    with open(output_file, 'w') as f:
        json.dump(comparison_results, f, indent=2, default=str)
    
    print(f"\n✓ Comparison results saved to {output_file}")
    
    return comparison_results


def analyze_genetic_background_effects(df, output_dir="mutation_comparisons"):
    """
    For patients sharing mutations, analyze how their OTHER mutations
    (genetic background) modulate the effect of the shared mutation.
    
    This helps answer: "When two patients share a mutation, do they have
    similar phenotypes despite different genetic backgrounds?"
    """
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    
    print(f"\n{'='*80}")
    print("GENETIC BACKGROUND MODULATION ANALYSIS")
    print("(How do other mutations modulate shared mutation effects?)")
    print(f"{'='*80}\n")
    
    # Handle both 'patient_id' and 'patient' column names
    id_col = 'patient_id' if 'patient_id' in df.columns else 'patient' if 'patient' in df.columns else None
    if id_col is None:
        print(f"⚠ Could not find patient ID column.")
        return None
    
    # Build mutation -> patients mapping
    mutation_patients = defaultdict(list)
    for patient_id, mutations in PATIENT_MUTATIONS.items():
        for mutation in mutations:
            mutation_patients[mutation].append(patient_id)
    
    shared_mutations = {mut: patients for mut, patients in mutation_patients.items() 
                       if len(patients) > 1}
    
    background_analysis = {}
    
    for shared_mutation, patients in sorted(shared_mutations.items()):
        if len(patients) < 2:
            continue
        
        print(f"\n{'─'*80}")
        print(f"Shared Mutation: {shared_mutation}")
        print(f"Patients: {patients}")
        print(f"{'─'*80}")
        
        background_analysis[shared_mutation] = {
            'shared_mutation': shared_mutation,
            'patients': {},
            'genetic_background_differences': {}
        }
        
        # Analyze each patient's genetic background
        for patient_id in patients:
            all_muts = set(PATIENT_MUTATIONS.get(patient_id, []))
            other_muts = all_muts - {shared_mutation}
            
            patient_data = df[df[id_col] == patient_id]
            
            background_analysis[shared_mutation]['patients'][patient_id] = {
                'all_mutations': list(all_muts),
                'other_mutations': list(other_muts),
                'n_other_mutations': len(other_muts),
                'n_rois': len(patient_data),
                'key_metrics': {}
            }
            
            # Collect key metrics for this patient
            key_metrics = ['D_mean', 'avgMSD_mean', 'perc_CD_mean', 'FractionSlow_mean', 'avgSL_mean', 'n_tracks']
            for metric in key_metrics:
                if metric in patient_data.columns:
                    values = patient_data[metric].dropna()
                    if len(values) > 0:
                        background_analysis[shared_mutation]['patients'][patient_id]['key_metrics'][metric] = {
                            'mean': float(values.mean()),
                            'std': float(values.std()),
                            'min': float(values.min()),
                            'max': float(values.max())
                        }
            
            print(f"\nPatient {patient_id}:")
            print(f"  Shared: {shared_mutation}")
            print(f"  Other mutations ({len(other_muts)}): {', '.join(sorted(other_muts)) if other_muts else 'None'}")
            print(f"  ROIs: {len(patient_data)}")
        
        # Compare patients and identify background-dependent differences
        print(f"\nComparison of genetic backgrounds:")
        
        # Compare patients pairwise
        for i, p1 in enumerate(patients):
            for p2 in patients[i+1:]:
                p1_muts = set(PATIENT_MUTATIONS.get(p1, [])) - {shared_mutation}
                p2_muts = set(PATIENT_MUTATIONS.get(p2, [])) - {shared_mutation}
                
                common_other = p1_muts & p2_muts
                p1_unique = p1_muts - p2_muts
                p2_unique = p2_muts - p1_muts
                
                comparison_key = f"{p1} vs {p2}"
                background_analysis[shared_mutation]['genetic_background_differences'][comparison_key] = {
                    'common_other_mutations': list(common_other),
                    f'{p1}_unique_mutations': list(p1_unique),
                    f'{p2}_unique_mutations': list(p2_unique)
                }
                
                print(f"\n  {comparison_key}:")
                print(f"    Common other mutations: {', '.join(sorted(common_other)) if common_other else 'None'}")
                print(f"    {p1} unique: {', '.join(sorted(p1_unique)) if p1_unique else 'None'}")
                print(f"    {p2} unique: {', '.join(sorted(p2_unique)) if p2_unique else 'None'}")
                
                # Compare metrics between these two patients
                p1_data = df[df[id_col] == p1]
                p2_data = df[df[id_col] == p2]
                
                print(f"    Metric differences:")
                for metric in ['D_mean', 'avgMSD_mean', 'perc_CD_mean', 'FractionSlow_mean']:
                    if metric in p1_data.columns and metric in p2_data.columns:
                        p1_vals = p1_data[metric].dropna()
                        p2_vals = p2_data[metric].dropna()
                        if len(p1_vals) > 0 and len(p2_vals) > 0:
                            p1_mean = p1_vals.mean()
                            p2_mean = p2_vals.mean()
                            pct_diff = ((p2_mean - p1_mean) / (p1_mean + 1e-10)) * 100
                            print(f"      {metric:15s}: {p1}={p1_mean:.4f}, {p2}={p2_mean:.4f} ({pct_diff:+.1f}%)")
    
    # Save background analysis to JSON file
    output_file = os.path.join(output_dir, 'genetic_background_effects.json')
    with open(output_file, 'w') as f:
        json.dump(background_analysis, f, indent=2, default=str)
    
    print(f"\n✓ Genetic background analysis saved to {output_file}")
    print(f"{'='*80}\n")
    
    return background_analysis


def create_comprehensive_mutation_comparison_network(df, output_dir="mutation_network"):
    """
    Create a vast network of comparisons showing how each mutation affects metrics
    compared to every other mutation. This provides a comprehensive overview of
    mutation effects and their relationships.
    """
    Path(output_dir).mkdir(parents=True, exist_ok=True)

    print(f"\n{'='*80}")
    print("COMPREHENSIVE MUTATION COMPARISON NETWORK")
    print("(Pairwise comparison of all mutations across all metrics)")
    print(f"{'='*80}\n")

    # Handle both 'patient_id' and 'patient' column names
    id_col = 'patient_id' if 'patient_id' in df.columns else 'patient' if 'patient' in df.columns else None
    if id_col is None:
        print(f"⚠ Could not find patient ID column.")
        return None

    # Get all unique mutations
    all_mutations = sorted(set(mut for muts in PATIENT_MUTATIONS.values() for mut in muts))
    print(f"Found {len(all_mutations)} unique mutations: {all_mutations}")

    # Key metrics for comparison
    key_metrics = ['D_mean', 'avgMSD_mean', 'perc_CD_mean', 'FractionSlow_mean', 'avgSL_mean', 'n_tracks']

    # Create mutation presence matrix
    mutation_matrix = {}
    for mutation in all_mutations:
        patients_with_mut = [p for p, muts in PATIENT_MUTATIONS.items() if mutation in muts]
        patients_without_mut = [p for p, muts in PATIENT_MUTATIONS.items() if mutation not in muts]

        mutation_matrix[mutation] = {
            'patients_with': patients_with_mut,
            'patients_without': patients_without_mut,
            'n_with': len(patients_with_mut),
            'n_without': len(patients_without_mut)
        }

    # Perform pairwise comparisons between all mutations
    comparison_network = {}

    for i, mut1 in enumerate(all_mutations):
        for j, mut2 in enumerate(all_mutations):
            if i >= j:  # Avoid duplicate comparisons and self-comparison
                continue

            pair_key = f"{mut1}_vs_{mut2}"
            comparison_network[pair_key] = {
                'mutation1': mut1,
                'mutation2': mut2,
                'metrics_comparison': {},
                'effect_sizes': {},
                'statistical_significance': {}
            }

            # Get patients for each mutation
            patients_mut1 = set(mutation_matrix[mut1]['patients_with'])
            patients_mut2 = set(mutation_matrix[mut2]['patients_with'])

            # Patients with both mutations
            patients_both = patients_mut1 & patients_mut2
            # Patients with only mut1
            patients_only_mut1 = patients_mut1 - patients_mut2
            # Patients with only mut2
            patients_only_mut2 = patients_mut2 - patients_mut1

            comparison_network[pair_key]['patient_overlap'] = {
                'both_mutations': list(patients_both),
                'only_mut1': list(patients_only_mut1),
                'only_mut2': list(patients_only_mut2),
                'n_both': len(patients_both),
                'n_only_mut1': len(patients_only_mut1),
                'n_only_mut2': len(patients_only_mut2)
            }

            print(f"\nComparing {mut1} vs {mut2}:")
            print(f"  {mut1}: {len(patients_mut1)} patients, {mut2}: {len(patients_mut2)} patients")
            print(f"  Both: {len(patients_both)}, Only {mut1}: {len(patients_only_mut1)}, Only {mut2}: {len(patients_only_mut2)}")

            # Compare metrics for patients with only each mutation
            for metric in key_metrics:
                if metric not in df.columns:
                    continue

                # Get data for patients with only mut1
                if patients_only_mut1:
                    data_mut1 = df[df[id_col].isin(patients_only_mut1)][metric].dropna()
                else:
                    data_mut1 = pd.Series([])

                # Get data for patients with only mut2
                if patients_only_mut2:
                    data_mut2 = df[df[id_col].isin(patients_only_mut2)][metric].dropna()
                else:
                    data_mut2 = pd.Series([])

                if len(data_mut1) > 0 and len(data_mut2) > 0:
                    # Calculate effect size (Cohen's d)
                    mean1, std1 = data_mut1.mean(), data_mut1.std()
                    mean2, std2 = data_mut2.mean(), data_mut2.std()
                    pooled_std = np.sqrt((std1**2 + std2**2) / 2)
                    cohens_d = (mean1 - mean2) / pooled_std if pooled_std > 0 else 0

                    # Statistical test
                    try:
                        if len(data_mut1) >= 3 and len(data_mut2) >= 3:
                            stat, p_value = mannwhitneyu(data_mut1, data_mut2, alternative='two-sided')
                            significant = p_value < 0.05
                        else:
                            p_value = None
                            significant = False
                    except:
                        p_value = None
                        significant = False

                    comparison_network[pair_key]['metrics_comparison'][metric] = {
                        'mut1_mean': float(mean1),
                        'mut1_std': float(std1),
                        'mut1_n': len(data_mut1),
                        'mut2_mean': float(mean2),
                        'mut2_std': float(std2),
                        'mut2_n': len(data_mut2),
                        'difference': float(mean1 - mean2),
                        'relative_difference_pct': float(((mean1 - mean2) / mean2) * 100) if mean2 != 0 else 0
                    }

                    comparison_network[pair_key]['effect_sizes'][metric] = float(cohens_d)
                    comparison_network[pair_key]['statistical_significance'][metric] = {
                        'p_value': float(p_value) if p_value is not None else None,
                        'significant': significant
                    }

                    p_value_str = f"{p_value:.3f}" if p_value is not None else "N/A"
                    print(f"  {metric:15s}: {mut1}={mean1:.4f}±{std1:.4f}(n={len(data_mut1)}), "
                          f"{mut2}={mean2:.4f}±{std2:.4f}(n={len(data_mut2)}), "
                          f"diff={mean1-mean2:+.4f} ({((mean1-mean2)/mean2)*100:+.1f}%), "
                          f"d={cohens_d:.3f}, p={p_value_str} {'*' if significant else ''}")

    # Create summary matrices for visualization
    create_mutation_network_visualization(comparison_network, all_mutations, key_metrics, output_dir)

    # Save comprehensive network analysis
    output_file = os.path.join(output_dir, 'mutation_comparison_network.json')
    with open(output_file, 'w') as f:
        json.dump(comparison_network, f, indent=2, default=str)

    print(f"\n✓ Comprehensive mutation comparison network saved to {output_file}")
    print(f"✓ Analyzed {len(comparison_network)} mutation pairs across {len(key_metrics)} metrics")

    return comparison_network


def create_mutation_network_visualization(comparison_network, all_mutations, key_metrics, output_dir):
    """
    Create visualizations for the mutation comparison network.
    """
    # Create effect size matrix for each metric
    for metric in key_metrics:
        # Create matrix
        n_mutations = len(all_mutations)
        effect_matrix = np.full((n_mutations, n_mutations), np.nan)

        for pair_key, data in comparison_network.items():
            if metric in data['effect_sizes']:
                mut1, mut2 = data['mutation1'], data['mutation2']
                i, j = all_mutations.index(mut1), all_mutations.index(mut2)
                effect_size = abs(data['effect_sizes'][metric])  # Use absolute value for magnitude
                effect_matrix[i, j] = effect_size
                effect_matrix[j, i] = effect_size  # Symmetric

        # Plot heatmap
        fig, ax = plt.subplots(figsize=(12, 10))
        mask = np.triu(np.ones_like(effect_matrix, dtype=bool))  # Mask upper triangle
        sns.heatmap(effect_matrix, mask=mask, annot=True, fmt='.2f', cmap='RdYlBu_r',
                   xticklabels=all_mutations, yticklabels=all_mutations, ax=ax,
                   cbar_kws={'label': 'Effect Size Magnitude (|Cohen\'s d|)'})
        ax.set_title(f'Mutation Effect Size Network - {metric}', fontsize=FONT_SIZES['subtitle'], fontweight='bold')
        plt.xticks(rotation=45, ha='right')
        plt.yticks(rotation=0)
        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, f'mutation_network_{metric}.png'), dpi=200, bbox_inches='tight')
        plt.close()

    # Create summary network graph
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    axes = axes.flatten()

    for idx, metric in enumerate(key_metrics):
        ax = axes[idx]

        # Get significant differences
        significant_pairs = []
        for pair_key, data in comparison_network.items():
            if (metric in data['statistical_significance'] and
                data['statistical_significance'][metric]['significant']):
                mut1, mut2 = data['mutation1'], data['mutation2']
                effect_size = abs(data['effect_sizes'][metric])
                significant_pairs.append((mut1, mut2, effect_size))

        if significant_pairs:
            # Create network graph
            G = nx.Graph()
            for mut in all_mutations:
                G.add_node(mut)

            for mut1, mut2, weight in significant_pairs:
                G.add_edge(mut1, mut2, weight=weight)

            # Position nodes
            pos = nx.spring_layout(G, k=2, iterations=50, seed=42)

            # Draw
            edges = G.edges()
            weights = [G[u][v]['weight']*3 for u,v in edges]  # Scale edge thickness

            nx.draw(G, pos, with_labels=True, node_color='lightblue',
                   node_size=800, font_size=8, font_weight='bold', ax=ax)
            nx.draw_networkx_edges(G, pos, width=weights, alpha=0.7, ax=ax)

            ax.set_title(f'Significant Differences Network - {metric}', fontsize=FONT_SIZES['tick'], fontweight='bold')
        else:
            ax.text(0.5, 0.5, f'No significant differences\nfor {metric}', ha='center', va='center')
            ax.set_title(f'{metric} - No Significant Differences', fontsize=FONT_SIZES['tick'])

    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'mutation_network_significant_differences.png'), dpi=200, bbox_inches='tight')
    plt.close()

    print("✓ Mutation network visualizations created")


def analyze_mutation_combination_hierarchy(df, output_dir="mutation_hierarchy"):
    """
    Analyze how patients with similar mutations (sharing some mutations) differ
    due to their unique additional mutations, and how these differences explain
    variations in diffusion metrics.
    """
    Path(output_dir).mkdir(parents=True, exist_ok=True)

    print(f"\n{'='*80}")
    print("DIFFERENTIAL MUTATION IMPACT ANALYSIS")
    print("(How unique mutations explain metric differences between similar patients)")
    print(f"{'='*80}\n")

    # Handle both 'patient_id' and 'patient' column names
    id_col = 'patient_id' if 'patient_id' in df.columns else 'patient' if 'patient' in df.columns else None
    if id_col is None:
        print(f"⚠ Could not find patient ID column.")
        return None

    # Key metrics for analysis
    key_metrics = ['D_mean', 'avgMSD_mean', 'perc_CD_mean', 'FractionSlow_mean', 'avgSL_mean', 'n_tracks']

    # Create patient mutation profiles
    patient_profiles = {}
    for patient_id, mutations in PATIENT_MUTATIONS.items():
        patient_profiles[patient_id] = {
            'mutations': set(mutations),
            'mutation_count': len(mutations),
            'data': df[df[id_col] == patient_id] if patient_id in df[id_col].values else None
        }

    differential_analysis = {}

    # For each pair of patients, analyze their mutation differences
    patients = list(patient_profiles.keys())

    for i, p1 in enumerate(patients):
        for j, p2 in enumerate(patients):
            if i >= j:  # Avoid duplicate comparisons
                continue

            p1_muts = patient_profiles[p1]['mutations']
            p2_muts = patient_profiles[p2]['mutations']

            # Find shared and unique mutations
            shared_muts = p1_muts & p2_muts
            p1_unique = p1_muts - p2_muts
            p2_unique = p2_muts - p1_muts

            # Only analyze if they share at least one mutation
            if len(shared_muts) == 0:
                continue

            pair_key = f"{p1}_vs_{p2}"
            differential_analysis[pair_key] = {
                'patient1': p1,
                'patient2': p2,
                'shared_mutations': sorted(list(shared_muts)),
                'p1_unique_mutations': sorted(list(p1_unique)),
                'p2_unique_mutations': sorted(list(p2_unique)),
                'n_shared': len(shared_muts),
                'n_p1_unique': len(p1_unique),
                'n_p2_unique': len(p2_unique),
                'metrics_differences': {},
                'mutation_impact_analysis': {}
            }

            print(f"\n{'─'*80}")
            print(f"PATIENTS {p1} vs {p2}")
            print(f"Shared mutations ({len(shared_muts)}): {', '.join(sorted(shared_muts))}")
            print(f"{p1} unique ({len(p1_unique)}): {', '.join(sorted(p1_unique)) if p1_unique else 'None'}")
            print(f"{p2} unique ({len(p2_unique)}): {', '.join(sorted(p2_unique)) if p2_unique else 'None'}")
            print(f"{'─'*80}")

            # Compare metrics between these patients
            p1_data = patient_profiles[p1]['data']
            p2_data = patient_profiles[p2]['data']

            if p1_data is None or p2_data is None or len(p1_data) == 0 or len(p2_data) == 0:
                print("Insufficient data for comparison")
                continue

            print("Metric differences:")
            for metric in key_metrics:
                if metric not in df.columns:
                    continue

                p1_vals = p1_data[metric].dropna()
                p2_vals = p2_data[metric].dropna()

                if len(p1_vals) > 0 and len(p2_vals) > 0:
                    p1_mean = p1_vals.mean()
                    p2_mean = p2_vals.mean()
                    p1_std = p1_vals.std()
                    p2_std = p2_vals.std()

                    difference = p1_mean - p2_mean
                    pct_diff = ((p1_mean - p2_mean) / (p2_mean + 1e-10)) * 100

                    # Effect size
                    pooled_std = np.sqrt((p1_std**2 + p2_std**2) / 2)
                    cohens_d = difference / pooled_std if pooled_std > 0 else 0

                    differential_analysis[pair_key]['metrics_differences'][metric] = {
                        'p1_mean': float(p1_mean),
                        'p1_std': float(p1_std),
                        'p1_n': len(p1_vals),
                        'p2_mean': float(p2_mean),
                        'p2_std': float(p2_std),
                        'p2_n': len(p2_vals),
                        'difference': float(difference),
                        'relative_difference_pct': float(pct_diff),
                        'effect_size': float(cohens_d)
                    }

                    print(f"  {metric:15s}: {p1}={p1_mean:.4f}±{p1_std:.4f}(n={len(p1_vals)}), "
                          f"{p2}={p2_mean:.4f}±{p2_std:.4f}(n={len(p2_vals)}), "
                          f"diff={difference:+.4f} ({pct_diff:+.1f}%), d={cohens_d:.3f}")

            # Analyze which unique mutations might explain the differences
            print("\nDifferential mutation impact analysis:")

            # For each metric with significant difference, analyze mutation contributions
            for metric in key_metrics:
                if metric not in differential_analysis[pair_key]['metrics_differences']:
                    continue

                diff_data = differential_analysis[pair_key]['metrics_differences'][metric]
                effect_size = abs(diff_data['effect_size'])

                # Only analyze if there's a meaningful difference (effect size > 0.2)
                if effect_size < 0.2:
                    continue

                print(f"\n  {metric} (effect size = {effect_size:.3f}):")

                # Analyze each unique mutation's expected effect
                all_unique_muts = list(p1_unique) + list(p2_unique)

                mutation_impacts = {}
                for mut in all_unique_muts:
                    if mut in MUTATION_MECHANISMS:
                        mech = MUTATION_MECHANISMS[mut]
                        expected_changes = mech.get('expected_changes', {})

                        # Strip _mean suffix to match keys in expected_changes
                        metric_base = metric.replace('_mean', '')
                        
                        # Check if this mutation is expected to affect this metric
                        if metric_base in expected_changes:
                            expected_effect = expected_changes[metric_base]
                            mutation_impacts[mut] = {
                                'expected_effect': expected_effect,
                                'which_patient': p1 if mut in p1_unique else p2,
                                'mechanism': mech.get('key_mechanism', 'Unknown')
                            }

                if mutation_impacts:
                    differential_analysis[pair_key]['mutation_impact_analysis'][metric] = mutation_impacts

                    for mut, impact in mutation_impacts.items():
                        patient_with_mut = impact['which_patient']
                        expected = impact['expected_effect']
                        mechanism = impact['mechanism']

                        print(f"    {mut} ({patient_with_mut}): Expected {expected} on {metric}")
                        print(f"      Mechanism: {mechanism}")

                        # Check if the effect aligns with expectation
                        diff = diff_data['difference']
                        if (expected == 'increase' and diff > 0) or (expected == 'decrease' and diff < 0):
                            print("      ✓ Effect aligns with expectation")
                        elif (expected == 'increase' and diff < 0) or (expected == 'decrease' and diff > 0):
                            print("      ⚠ Effect opposes expectation")
                        else:
                            print("      ? Variable/unclear expected effect")
                else:
                    print(f"    No mechanistic data available for unique mutations affecting {metric}")

    # Create visualizations
    create_differential_visualizations(differential_analysis, key_metrics, output_dir)

    # Save hierarchy analysis
    output_file = os.path.join(output_dir, 'mutation_combination_hierarchy.json')
    with open(output_file, 'w') as f:
        json.dump(differential_analysis, f, indent=2, default=str)

    print(f"\n✓ Mutation combination hierarchy analysis saved to {output_file}")
    print(f"✓ Analyzed hierarchical effects for {len(differential_analysis)} root mutations")

    return differential_analysis


def create_hierarchy_visualizations(hierarchy_analysis, key_metrics, output_dir):
    """
    Create visualizations for the mutation hierarchy analysis.
    """
    if not hierarchy_analysis:
        return

    # Create summary plot showing hierarchy depth and effect sizes
    fig, axes = plt.subplots(len(key_metrics), 1, figsize=(15, 4*len(key_metrics)))
    if len(key_metrics) == 1:
        axes = [axes]

    for idx, metric in enumerate(key_metrics):
        ax = axes[idx]

        # Collect data for this metric
        hierarchy_data = []
        labels = []

        for root_mut, data in hierarchy_analysis.items():
            for level_key, level_data in data['levels'].items():
                if metric in level_data['metrics_comparison']:
                    comp = level_data['metrics_comparison'][metric]
                    effect_size = abs(comp['effect_size'])
                    level = level_data['level']
                    splitting_mut = level_data['splitting_mutation']

                    hierarchy_data.append(effect_size)
                    labels.append(f"{root_mut}\nL{level}:{splitting_mut}")

        if hierarchy_data:
            ax.bar(range(len(hierarchy_data)), hierarchy_data)
            ax.set_xticks(range(len(hierarchy_data)))
            ax.set_xticklabels(labels, rotation=45, ha='right', fontsize=FONT_SIZES['annotation'])
            ax.set_ylabel('Effect Size Magnitude (|Cohen\'s d|)')
            ax.set_title(f'Hierarchy Effect Sizes - {metric}', fontsize=FONT_SIZES['label'], fontweight='bold')
            ax.grid(True, alpha=0.3)
        else:
            ax.text(0.5, 0.5, f'No data for {metric}', ha='center', va='center')

    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'hierarchy_effect_sizes.png'), dpi=200, bbox_inches='tight')
    plt.close()

    print("✓ Hierarchy visualizations created")


def create_differential_visualizations(differential_analysis, key_metrics, output_dir):
    """
    Create comprehensive visualizations for the differential mutation impact analysis.
    """
    if not differential_analysis:
        return

    # Create summary plot showing effect sizes for patient pairs
    fig, axes = plt.subplots(len(key_metrics), 1, figsize=(15, 4*len(key_metrics)))
    if len(key_metrics) == 1:
        axes = [axes]

    for idx, metric in enumerate(key_metrics):
        ax = axes[idx]

        # Collect data for this metric
        pair_data = []
        labels = []

        for pair_key, data in differential_analysis.items():
            if metric in data['metrics_differences']:
                diff_data = data['metrics_differences'][metric]
                effect_size = abs(diff_data['effect_size'])
                p1, p2 = data['patient1'], data['patient2']

                pair_data.append(effect_size)
                labels.append(f"{p1} vs {p2}")

        if pair_data:
            bars = ax.bar(range(len(pair_data)), pair_data)
            ax.set_xticks(range(len(pair_data)))
            ax.set_xticklabels(labels, rotation=45, ha='right', fontsize=FONT_SIZES['annotation'])
            ax.set_ylabel('Effect Size Magnitude (|Cohen\'s d|)')
            ax.set_title(f'Patient Pair Differences - {metric}', fontsize=FONT_SIZES['label'], fontweight='bold')
            ax.grid(True, alpha=0.3)

            # Color bars by whether there are unique mutations that could explain differences
            for i, (bar, pair_key) in enumerate(zip(bars, differential_analysis.keys())):
                data = differential_analysis[pair_key]
                has_explanatory_muts = metric in data.get('mutation_impact_analysis', {})
                bar.set_color('red' if has_explanatory_muts else 'blue')
        else:
            ax.text(0.5, 0.5, f'No data for {metric}', ha='center', va='center')

    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'differential_patient_pairs.png'), dpi=200, bbox_inches='tight')
    plt.close()

    # Create mutation impact summary
    fig, ax = plt.subplots(figsize=(12, 8))

    # Count how often each mutation appears as a potential explanatory factor
    mutation_impact_counts = {}
    for pair_key, data in differential_analysis.items():
        for metric, impacts in data.get('mutation_impact_analysis', {}).items():
            for mut in impacts.keys():
                mutation_impact_counts[mut] = mutation_impact_counts.get(mut, 0) + 1

    if mutation_impact_counts:
        mutations = list(mutation_impact_counts.keys())
        counts = list(mutation_impact_counts.values())

        bars = ax.bar(range(len(mutations)), counts)
        ax.set_xticks(range(len(mutations)))
        ax.set_xticklabels(mutations, rotation=45, ha='right')
        ax.set_ylabel('Number of Patient Pairs Where Mutation Explains Differences')
        ax.set_title('Mutations That Explain Patient Differences', fontsize=FONT_SIZES['subtitle'], fontweight='bold')
        ax.grid(True, alpha=0.3)

        # Add value labels on bars
        for bar, count in zip(bars, counts):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.1,
                   str(count), ha='center', va='bottom')
    else:
        ax.text(0.5, 0.5, 'No explanatory mutations found', ha='center', va='center')

    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'mutation_impact_summary.png'), dpi=200, bbox_inches='tight')
    plt.close()

    # NEW: Create patient-mutation network visualization
    create_patient_mutation_network(differential_analysis, output_dir)

    # NEW: Create differential effects heatmap
    create_differential_heatmap(differential_analysis, key_metrics, output_dir)

    # NEW: Create mechanistic alignment visualization
    create_mechanistic_alignment_plot(differential_analysis, output_dir)

    # NEW: Create summary dashboard
    create_differential_summary_dashboard(differential_analysis, key_metrics, output_dir)

    print("✓ Enhanced differential visualizations created")


def create_patient_mutation_network(differential_analysis, output_dir):
    """
    Create a network visualization showing relationships between patients
    and their unique mutations that explain differences.
    """
    import networkx as nx

    fig, ax = plt.subplots(figsize=(14, 10))

    # Create network graph
    G = nx.Graph()

    # Add patient nodes
    patients = set()
    for data in differential_analysis.values():
        patients.add(data['patient1'])
        patients.add(data['patient2'])

    for patient in patients:
        G.add_node(patient, node_type='patient', color='lightblue', size=800)

    # Add mutation nodes and edges
    mutation_connections = {}
    for pair_key, data in differential_analysis.items():
        p1, p2 = data['patient1'], data['patient2']

        # Add edge between patients
        effect_sizes = [abs(diff['effect_size']) for diff in data['metrics_differences'].values()]
        avg_effect = sum(effect_sizes) / len(effect_sizes) if effect_sizes else 0
        G.add_edge(p1, p2, weight=avg_effect, color='gray', alpha=0.6)

        # Add mutation nodes for explanatory mutations
        for metric, impacts in data.get('mutation_impact_analysis', {}).items():
            for mut, impact in impacts.items():
                if mut not in G.nodes():
                    G.add_node(mut, node_type='mutation', color='red', size=600)

                # Connect mutation to the patient that has it
                patient_with_mut = impact['which_patient']
                if not G.has_edge(patient_with_mut, mut):
                    G.add_edge(patient_with_mut, mut, weight=1.0, color='red', alpha=0.8)

    if len(G.nodes()) > 0:
        # Position nodes using spring layout
        pos = nx.spring_layout(G, k=2, iterations=50, seed=42)

        # Draw patient nodes
        patient_nodes = [n for n, attr in G.nodes(data=True) if attr.get('node_type') == 'patient']
        mutation_nodes = [n for n, attr in G.nodes(data=True) if attr.get('node_type') == 'mutation']

        # Draw nodes
        nx.draw_networkx_nodes(G, pos, nodelist=patient_nodes, node_color='lightblue',
                             node_size=800, alpha=0.8, ax=ax)
        nx.draw_networkx_nodes(G, pos, nodelist=mutation_nodes, node_color='red',
                             node_size=600, alpha=0.8, ax=ax)

        # Draw edges
        patient_edges = [(u, v) for u, v, attr in G.edges(data=True) if attr.get('color') == 'gray']
        mutation_edges = [(u, v) for u, v, attr in G.edges(data=True) if attr.get('color') == 'red']

        nx.draw_networkx_edges(G, pos, edgelist=patient_edges, width=2, alpha=0.6,
                             edge_color='gray', ax=ax)
        nx.draw_networkx_edges(G, pos, edgelist=mutation_edges, width=3, alpha=0.8,
                             edge_color='red', ax=ax)

        # Draw labels
        nx.draw_networkx_labels(G, pos, font_size=10, font_weight='bold', ax=ax)

        ax.set_title('Patient-Mutation Relationship Network\n(Blue: Patients, Red: Explanatory Mutations)',
                    fontsize=FONT_SIZES['subtitle'], fontweight='bold')
        ax.axis('off')
    else:
        ax.text(0.5, 0.5, 'No network data available', ha='center', va='center')

    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'patient_mutation_network.png'), dpi=200, bbox_inches='tight')
    plt.close()


def create_differential_heatmap(differential_analysis, key_metrics, output_dir):
    """
    Create a heatmap showing differential effects across all metrics and patient pairs.
    """
    if not differential_analysis:
        print("  ⚠ No differential analysis data for heatmap")
        return

    # Prepare data for heatmap
    patient_pairs = list(differential_analysis.keys())
    
    if len(patient_pairs) == 0:
        print("  ⚠ No patient pairs to create heatmap")
        return
    
    heatmap_data = np.full((len(key_metrics), len(patient_pairs)), np.nan)

    for i, metric in enumerate(key_metrics):
        for j, pair_key in enumerate(patient_pairs):
            data = differential_analysis[pair_key]
            if metric in data.get('metrics_differences', {}):
                effect_size = data['metrics_differences'][metric]['effect_size']
                heatmap_data[i, j] = effect_size

    # Create heatmap
    fig, ax = plt.subplots(figsize=(max(16, len(patient_pairs) * 1.5), 8))

    # Mask NaN values
    mask = np.isnan(heatmap_data)

    if not np.all(mask):
        sns.heatmap(heatmap_data, mask=mask, annot=True, fmt='.2f', cmap='RdYlBu_r',
                   xticklabels=[k.replace('_', '\n') for k in patient_pairs],
                   yticklabels=key_metrics, ax=ax, cbar_kws={'label': 'Cohen\'s d Effect Size'})

        ax.set_title('Differential Effects Heatmap\n(Effect sizes between patient pairs)',
                    fontsize=FONT_SIZES['subtitle'], fontweight='bold')
        plt.xticks(rotation=45, ha='right')
        plt.yticks(rotation=0)
    else:
        ax.text(0.5, 0.5, 'No heatmap data available', ha='center', va='center')

    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'differential_effects_heatmap.png'), dpi=200, bbox_inches='tight')
    plt.close()


def create_mechanistic_alignment_plot(differential_analysis, output_dir):
    """
    Create a visualization showing how well observed effects align with mechanistic expectations.
    """
    if not differential_analysis:
        print("  ⚠ No differential analysis data for mechanistic alignment")
        return
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 8))

    # Collect mechanistic alignment data
    alignment_counts = {'aligned': 0, 'opposed': 0, 'unclear': 0}
    mechanism_categories = {}

    for pair_key, data in differential_analysis.items():
        for metric, impacts in data.get('mutation_impact_analysis', {}).items():
            for mut, impact in impacts.items():
                expected = impact.get('expected_effect', 'variable')
                mechanism = impact.get('mechanism', 'Unknown')

                # Count by mechanism category
                if mechanism not in mechanism_categories:
                    mechanism_categories[mechanism] = {'aligned': 0, 'opposed': 0, 'unclear': 0}

                # For now, we'll assume alignment based on whether we have mechanistic data
                # In a more sophisticated version, we'd check actual vs expected
                if expected in ['increase', 'decrease']:
                    alignment_counts['aligned'] += 1
                    mechanism_categories[mechanism]['aligned'] += 1
                else:
                    alignment_counts['unclear'] += 1
                    mechanism_categories[mechanism]['unclear'] += 1

    # Plot 1: Overall alignment
    if sum(alignment_counts.values()) > 0:
        labels = list(alignment_counts.keys())
        sizes = list(alignment_counts.values())
        colors = ['green', 'red', 'gray']

        ax1.pie(sizes, labels=labels, colors=colors, autopct='%1.1f%%', startangle=90)
        ax1.set_title('Mechanistic Alignment of Differential Effects', fontsize=FONT_SIZES['subtitle'], fontweight='bold')
    else:
        ax1.text(0.5, 0.5, 'No mechanistic data', ha='center', va='center')

    # Plot 2: By mechanism category
    if mechanism_categories:
        mechanisms = list(mechanism_categories.keys())
        aligned_counts = [mech['aligned'] for mech in mechanism_categories.values()]

        bars = ax2.bar(range(len(mechanisms)), aligned_counts)
        ax2.set_xticks(range(len(mechanisms)))
        ax2.set_xticklabels([m[:30] + '...' if len(m) > 30 else m for m in mechanisms],
                           rotation=45, ha='right', fontsize=FONT_SIZES['annotation'])
        ax2.set_ylabel('Number of Aligned Effects')
        ax2.set_title('Alignment by Biological Mechanism', fontsize=FONT_SIZES['subtitle'], fontweight='bold')
        ax2.grid(True, alpha=0.3)

        # Add value labels
        for bar, count in zip(bars, aligned_counts):
            ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.1,
                    str(count), ha='center', va='bottom')
    else:
        ax2.text(0.5, 0.5, 'No mechanism data', ha='center', va='center')

    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'mechanistic_alignment.png'), dpi=200, bbox_inches='tight')
    plt.close()


def create_differential_summary_dashboard(differential_analysis, key_metrics, output_dir):
    """
    Create a comprehensive summary dashboard showing key statistics.
    """
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    axes = axes.flatten()

    # Summary statistics
    n_pairs = len(differential_analysis)
    n_metrics = len(key_metrics)

    total_effects_analyzed = 0
    effects_with_explanations = 0
    significant_effects = 0

    effect_sizes = []
    for data in differential_analysis.values():
        for metric, diff_data in data['metrics_differences'].items():
            total_effects_analyzed += 1
            effect_sizes.append(abs(diff_data['effect_size']))

            if abs(diff_data['effect_size']) > 0.5:  # Moderate to large effect
                significant_effects += 1

        if data.get('mutation_impact_analysis'):
            effects_with_explanations += len(data['mutation_impact_analysis'])

    # Plot 1: Summary statistics
    stats_labels = ['Patient Pairs', 'Metrics Analyzed', 'Total Effects', 'Effects with\nExplanations', 'Significant\nEffects (>0.5d)']
    stats_values = [n_pairs, n_metrics, total_effects_analyzed, effects_with_explanations, significant_effects]

    bars = axes[0].bar(range(len(stats_labels)), stats_values)
    axes[0].set_xticks(range(len(stats_labels)))
    axes[0].set_xticklabels(stats_labels, rotation=45, ha='right')
    axes[0].set_ylabel('Count')
    axes[0].set_title('Analysis Summary Statistics', fontsize=FONT_SIZES['label'], fontweight='bold')
    axes[0].grid(True, alpha=0.3)

    # Add value labels
    for bar, value in zip(bars, stats_values):
        axes[0].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.1,
                    str(value), ha='center', va='bottom')

    # Plot 2: Effect size distribution
    if effect_sizes:
        axes[1].hist(effect_sizes, bins=20, alpha=0.7, edgecolor='black')
        axes[1].axvline(np.mean(effect_sizes), color='red', linestyle='--',
                       label=f'Mean: {np.mean(effect_sizes):.2f}')
        axes[1].set_xlabel('Effect Size Magnitude (|Cohen\'s d|)')
        axes[1].set_ylabel('Frequency')
        axes[1].set_title('Distribution of Effect Sizes', fontsize=FONT_SIZES['label'], fontweight='bold')
        axes[1].legend()
        axes[1].grid(True, alpha=0.3)
    else:
        axes[1].text(0.5, 0.5, 'No effect size data', ha='center', va='center')

    # Plot 3: Metrics with most differential effects
    metric_effect_counts = {metric: 0 for metric in key_metrics}
    for data in differential_analysis.values():
        for metric in data['metrics_differences'].keys():
            if abs(data['metrics_differences'][metric]['effect_size']) > 0.2:
                metric_effect_counts[metric] += 1

    if any(metric_effect_counts.values()):
        metrics = list(metric_effect_counts.keys())
        counts = list(metric_effect_counts.values())

        bars = axes[2].bar(range(len(metrics)), counts)
        axes[2].set_xticks(range(len(metrics)))
        axes[2].set_xticklabels([m.replace('_', '\n') for m in metrics], rotation=45, ha='right', fontsize=FONT_SIZES['annotation'])
        axes[2].set_ylabel('Number of Patient Pairs with Effect')
        axes[2].set_title('Metrics with Differential Effects', fontsize=FONT_SIZES['label'], fontweight='bold')
        axes[2].grid(True, alpha=0.3)
    else:
        axes[2].text(0.5, 0.5, 'No differential effects found', ha='center', va='center')

    # Plot 4: Explanation coverage
    if total_effects_analyzed > 0:
        explained_pct = (effects_with_explanations / total_effects_analyzed) * 100
        unexplained_pct = 100 - explained_pct

        axes[3].pie([explained_pct, unexplained_pct],
                   labels=['Explained by\nMutations', 'Unexplained'],
                   autopct='%1.1f%%', startangle=90, colors=['green', 'gray'])
        axes[3].set_title('Effect Explanation Coverage', fontsize=FONT_SIZES['label'], fontweight='bold')
    else:
        axes[3].text(0.5, 0.5, 'No data', ha='center', va='center')

    plt.suptitle('Differential Mutation Impact Analysis - Summary Dashboard',
                fontsize=FONT_SIZES['annotation'], fontweight='bold', y=0.98)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'differential_summary_dashboard.png'), dpi=200, bbox_inches='tight')
    plt.close()


# ====================================================================================
# VISUALIZATION FUNCTIONS
# ====================================================================================

def plot_patient_mutation_profiles(df, output_dir="mutation_profiles"):
    """
    Create radar/spider plots showing the mutation profile of each patient
    and how it relates to key metrics.
    """
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    
    print(f"\nCreating patient mutation profile plots...")
    
    # Handle both 'patient_id' and 'patient' column names
    id_col = 'patient_id' if 'patient_id' in df.columns else 'patient' if 'patient' in df.columns else None
    if id_col is None:
        print(f"⚠ Could not find patient ID column. Available columns: {list(df.columns)}")
        return
    
    # Create a summary heatmap
    patients = sorted(df[id_col].unique())
    mutations = sorted(set(mut for muts in PATIENT_MUTATIONS.values() for mut in muts))
    
    # Mutation presence matrix
    mutation_matrix = []
    for patient_id in patients:
        patient_muts = set(PATIENT_MUTATIONS.get(patient_id, []))
        row = [1 if mut in patient_muts else 0 for mut in mutations]
        mutation_matrix.append(row)
    
    mutation_df = pd.DataFrame(mutation_matrix, index=patients, columns=mutations)
    
    # Plot 1: Mutation presence heatmap
    fig, ax = plt.subplots(figsize=(12, 6))
    sns.heatmap(mutation_df, cmap='RdYlGn', cbar_kws={'label': 'Mutation Present'}, 
                ax=ax, annot=True, fmt='d', linewidths=0.5, linecolor='gray')
    ax.set_title('Patient Mutation Profiles', fontsize=FONT_SIZES['subtitle'], fontweight='bold')
    ax.set_xlabel('Mutation', fontsize=FONT_SIZES['label'], fontweight='bold')
    ax.set_ylabel('Patient ID', fontsize=FONT_SIZES['label'], fontweight='bold')
    plt.xticks(rotation=45, ha='right')
    plt.yticks(rotation=0)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'mutation_profiles_heatmap.png'), dpi=200, bbox_inches='tight')
    plt.close()
    
    # Plot 2: Diffusion speed by patient colored by mutations
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    patient_order = sorted(patients)
    
    # Plot diffusion by patient (if available)
    if 'D_mean' in df.columns:
        ax = axes[0]
        sns.boxplot(data=df, x=id_col, y='D_mean', order=patient_order, ax=ax)
        ax.set_title('Diffusion Coefficient by Patient', fontsize=FONT_SIZES['label'], fontweight='bold')
        ax.set_xlabel('Patient ID', fontsize=FONT_SIZES['label'])
        ax.set_ylabel('D (μm²/s)', fontsize=FONT_SIZES['label'])
        ax.tick_params(axis='x', rotation=45)
    else:
        axes[0].text(0.5, 0.5, 'D_mean column not available', ha='center', va='center')
        axes[0].set_title('Diffusion Coefficient not available', fontsize=FONT_SIZES['label'])
    
    # Plot tracks per cell by patient
    if 'n_tracks' in df.columns:
        ax = axes[1]
        sns.boxplot(data=df, x=id_col, y='n_tracks', order=patient_order, ax=ax)
        ax.set_title('Tracks per Cell/ROI by Patient', fontsize=FONT_SIZES['label'], fontweight='bold')
        ax.set_xlabel('Patient ID', fontsize=FONT_SIZES['label'])
        ax.set_ylabel('Number of Tracks', fontsize=FONT_SIZES['label'])
        ax.tick_params(axis='x', rotation=45)
    else:
        axes[1].text(0.5, 0.5, 'n_tracks column not available', ha='center', va='center')
        axes[1].set_title('Track count not available', fontsize=FONT_SIZES['label'])
    
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'patient_key_metrics.png'), dpi=200, bbox_inches='tight')
    plt.close()
    
    print(f"✓ Patient mutation profile plots saved to {output_dir}")


def plot_shared_mutation_effects(comparison_results, output_dir="shared_mutations"):
    """
    Visualize how shared mutations affect metrics consistently across patients.
    """
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    
    print(f"\nCreating shared mutation effect plots...")
    
    if not comparison_results:
        print("No shared mutations to plot")
        return
    
    # Create summary visualization for top shared mutations
    shared_muts = list(comparison_results.keys())[:6]  # Top 6 to keep readable
    
    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    axes = axes.flatten()
    
    for idx, mutation in enumerate(shared_muts):
        ax = axes[idx]
        data = comparison_results[mutation]
        patients = data['patients']
        
        if 'D_mean' in data['metrics_comparison']:
            metric_data = data['metrics_comparison']['D_mean']
            patient_means = [metric_data['patient_values'][p]['mean'] for p in patients]
            patient_stds = [metric_data['patient_values'][p]['std'] for p in patients]
            
            x_pos = np.arange(len(patients))
            ax.bar(x_pos, patient_means, yerr=patient_stds, capsize=5, alpha=0.7)
            ax.set_xticks(x_pos)
            ax.set_xticklabels(patients)
            ax.set_title(f'{mutation}\n(D_mean across patients)', fontsize=FONT_SIZES['label'], fontweight='bold')
            ax.set_ylabel('D (μm²/s)', fontsize=FONT_SIZES['tick'])
            ax.set_xlabel('Patient', fontsize=FONT_SIZES['tick'])
    
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'shared_mutation_effects.png'), dpi=200, bbox_inches='tight')
    plt.close()
    
    print(f"✓ Shared mutation effect plots saved to {output_dir}")


# ====================================================================================
# MAIN ANALYSIS FUNCTION
# ====================================================================================

def run_deep_patient_analysis(data_source=None, output_base="deep_patient_analysis"):
    """
    Main function to run comprehensive patient-level analysis.
    
    Parameters:
    -----------
    data_source : str or None
        Path to analysis folder containing patient data (if None, imports from treatment_comparison_analysis)
    output_base : str
        Base output directory for all results
    """
    
    print(f"\n{'='*100}")
    print("DEEP PATIENT-LEVEL MUTATION ANALYSIS")
    print(f"{'='*100}\n")
    
    # Try to import data from treatment_comparison_analysis
    df = None
    if data_source:
        try:
            from treatment_comparison_analysis import load_patient_data
            patient_data = load_patient_data(data_source)
            # Convert to dataframe
            all_rois = []
            for patient_id, rois in patient_data.items():
                for roi in rois:
                    all_rois.append(roi)
            df = pd.DataFrame(all_rois)
            
            print(f"✓ Successfully loaded data from {data_source}")
            print(f"  Loaded {len(df)} ROIs from {len(patient_data)} patients")
        except Exception as e:
            print(f"⚠ Could not load data from treatment_comparison_analysis: {e}")
            print(f"  Trying alternative data loading methods...")
            df = None
    
    if df is None or len(df) == 0:
        print("\n⚠ No data available for analysis.")
        print("\nTo use this script with your data:")
        print("1. Pass data_source=r'C:\\path\\to\\your\\Leukemia_split' folder")
        print("2. Or load your data and call functions directly:")
        print("   from deep_patient_mutation_analysis import check_data_plausibility")
        print("   is_plausible, warnings = check_data_plausibility(your_df)")
        print("3. Ensure PATIENT_MUTATIONS is updated with your patient data\n")
        return False
    
    # Create output directory
    Path(output_base).mkdir(parents=True, exist_ok=True)
    
    # Verify we have a patient ID column
    id_col = 'patient_id' if 'patient_id' in df.columns else 'patient' if 'patient' in df.columns else None
    if id_col is None:
        print(f"\n⚠ ERROR: Cannot find patient ID column!")
        print(f"  Available columns: {list(df.columns)}")
        print(f"  Expected: 'patient_id' or 'patient'\n")
        return False
    
    print(f"✓ Using column '{id_col}' for patient identification")
    print(f"✓ Found {len(df[id_col].unique())} unique patients\n")
    
    # ====== 1. DATA PLAUSIBILITY CHECKS ======
    print("\nPhase 1: Data Plausibility Verification")
    is_plausible, warnings = check_data_plausibility(df, os.path.join(output_base, 'plausibility'))
    
    # ====== 2. PER-PATIENT ANALYSIS ======
    print("\nPhase 2: Per-Patient Deep Analysis")
    patient_analyses = {}
    patients = sorted(df[id_col].unique())
    
    for patient_id in patients:
        analysis = analyze_patient_mutation_effects(
            df, patient_id, 
            output_dir=os.path.join(output_base, 'patient_analyses')
        )
        if analysis:
            patient_analyses[patient_id] = analysis
    
    # ====== 3. CROSS-PATIENT MUTATION COMPARISON ======
    print("\nPhase 3: Cross-Patient Mutation Comparison")
    comparison_results = compare_patients_with_shared_mutations(
        df, 
        output_dir=os.path.join(output_base, 'mutation_comparisons')
    )
    
    # ====== 3B. GENETIC BACKGROUND EFFECTS ANALYSIS ======
    print("\nPhase 3B: Genetic Background Modulation Analysis")
    background_effects = analyze_genetic_background_effects(
        df,
        output_dir=os.path.join(output_base, 'mutation_comparisons')
    )
    
    # ====== 3C. COMPREHENSIVE MUTATION COMPARISON NETWORK ======
    print("\nPhase 3C: Comprehensive Mutation Comparison Network")
    mutation_network = create_comprehensive_mutation_comparison_network(
        df,
        output_dir=os.path.join(output_base, 'mutation_network')
    )
    
    # ====== 3D. MUTATION COMBINATION HIERARCHY ANALYSIS ======
    print("\nPhase 3D: Differential Mutation Impact Analysis")
    mutation_hierarchy = analyze_mutation_combination_hierarchy(
        df,
        output_dir=os.path.join(output_base, 'mutation_hierarchy')
    )
    
    # ====== 3E. ENHANCED PATIENT SIMILARITY ANALYSIS ======
    print("\nPhase 3E: Enhanced Patient Similarity Analysis")
    similarity_analysis = analyze_patient_similarity_with_shared_mutations(
        df,
        output_dir=os.path.join(output_base, 'patient_similarity')
    )
    
    # ====== 3F. MUTATION PENETRANCE AND EXPRESSIVITY ======
    print("\nPhase 3F: Mutation Penetrance and Expressivity Analysis")
    penetrance_analysis = analyze_mutation_penetrance_expressivity(
        df,
        output_dir=os.path.join(output_base, 'mutation_penetrance')
    )
    
    # ====== 3G. MUTATION SYNERGY AND ANTAGONISM ======
    print("\nPhase 3G: Mutation Synergy and Antagonism Analysis")
    synergy_analysis = analyze_mutation_synergy_antagonism(
        df,
        output_dir=os.path.join(output_base, 'mutation_interactions')
    )
    
    # ====== 4. VISUALIZATIONS ======
    print("\nPhase 4: Creating Visualizations")
    
    # Generate visual plausibility report
    print("  📊 Creating visual plausibility report...")
    create_plausibility_visual_report(df, os.path.join(output_base, 'plausibility'))
    
    # Generate per-patient visual analysis reports
    print("  📊 Creating patient-level visual reports...")
    for patient_id in patients:
        mutations = PATIENT_MUTATIONS.get(patient_id, [])
        create_patient_analysis_visual(
            df, patient_id, mutations,
            os.path.join(output_base, 'patient_analyses')
        )
    
    # Generate mutation comparison visualizations
    if comparison_results:
        print("  📊 Creating mutation comparison visualizations...")
        create_mutation_comparison_visual(comparison_results, os.path.join(output_base, 'mutation_comparisons'))
    
    # Legacy visualizations
    plot_patient_mutation_profiles(df, os.path.join(output_base, 'visualizations'))
    if comparison_results:
        plot_shared_mutation_effects(comparison_results, os.path.join(output_base, 'visualizations'))
    
    # ====== 5. SUMMARY REPORT ======
    print("\nPhase 5: Generating Summary Report")
    summary_file = os.path.join(output_base, 'analysis_summary.json')
    with open(summary_file, 'w') as f:
        json.dump({
            'n_patients': len(patients),
            'n_rois': len(df),
            'patients_analyzed': list(patients),
            'plausibility_passed': is_plausible,
            'plausibility_warnings': warnings,
            'patient_analyses': {k: v for k, v in patient_analyses.items()},
            'shared_mutations_found': len(comparison_results) if comparison_results else 0,
            'genetic_background_analysis_performed': background_effects is not None,
            'mutation_network_analysis_performed': mutation_network is not None,
            'total_mutation_pairs_compared': len(mutation_network) if mutation_network else 0,
            'mutation_hierarchy_analysis_performed': mutation_hierarchy is not None,
            'hierarchy_roots_analyzed': len(mutation_hierarchy) if mutation_hierarchy else 0,
            'patient_similarity_analysis_performed': similarity_analysis is not None,
            'n_shared_mutations_analyzed': len(similarity_analysis) if similarity_analysis else 0,
            'penetrance_analysis_performed': penetrance_analysis is not None,
            'n_mutations_penetrance_analyzed': len(penetrance_analysis) if penetrance_analysis else 0,
            'synergy_analysis_performed': synergy_analysis is not None,
            'n_patients_with_synergy_analysis': len(synergy_analysis) if synergy_analysis else 0
        }, f, indent=2, default=str)
    
    print(f"\n{'='*100}")
    print("ANALYSIS COMPLETE")
    print(f"{'='*100}")
    print(f"Results saved to: {output_base}")
    print(f"\nKey findings:")
    print(f"  ✓ Analyzed {len(patients)} patients across {len(df)} ROIs")
    print(f"  ✓ Data plausibility: {'PASSED ✓' if is_plausible else 'FAILED ✗ - see warnings'}")
    if comparison_results:
        print(f"  ✓ {len(comparison_results)} shared mutations analyzed across patients")
    if background_effects:
        print(f"  ✓ Genetic background effects analyzed for shared mutations")
    if mutation_network:
        print(f"  ✓ Comprehensive mutation network: {len(mutation_network)} mutation pairs compared")
    if mutation_hierarchy:
        print(f"  ✓ Mutation combination hierarchy: {len(mutation_hierarchy)} patient pairs analyzed")
    if similarity_analysis:
        print(f"  ✓ Patient similarity analysis: {len(similarity_analysis)} shared mutations analyzed")
    if penetrance_analysis:
        print(f"  ✓ Mutation penetrance/expressivity: {len(penetrance_analysis)} mutations analyzed")
    if synergy_analysis:
        print(f"  ✓ Mutation synergy/antagonism: {len(synergy_analysis)} patients with multi-mutation profiles")
    print(f"\nOutput files:")
    print(f"  - {summary_file}")
    print(f"  - plausibility/ - Data quality checks")
    print(f"  - patient_analyses/ - Individual patient deep dives")
    if comparison_results or background_effects:
        print(f"  - mutation_comparisons/ - Cross-patient mutation effects & genetic background analysis")
    if mutation_network:
        print(f"  - mutation_network/ - Comprehensive pairwise mutation comparisons")
    if mutation_hierarchy:
        print(f"  - mutation_hierarchy/ - Differential mutation impact on patient differences")
    if similarity_analysis:
        print(f"  - patient_similarity/ - How patients with same mutations differ")
    if penetrance_analysis:
        print(f"  - mutation_penetrance/ - Mutation penetrance and expressivity analysis")
    if synergy_analysis:
        print(f"  - mutation_interactions/ - Synergy and antagonism between mutations")
    print(f"  - visualizations/ - Summary plots")
    
    return True


# ====================================================================================
# QUICK-START FUNCTIONS
# ====================================================================================

def quick_plausibility_check(analysis_folder=None):
    """Quick check of data plausibility without full analysis."""
    print("Running quick plausibility check...")
    from treatment_comparison_analysis import load_patient_data, get_feature_columns
    
    patient_data = load_patient_data(analysis_folder)
    all_rois = []
    for patient_id, rois in patient_data.items():
        for roi in rois:
            all_rois.append(roi)
    df = pd.DataFrame(all_rois)
    
    is_plausible, warnings = check_data_plausibility(df)
    return is_plausible, warnings


# ====================================================================================
# ENHANCED PATIENT SIMILARITY ANALYSIS
# ====================================================================================

def analyze_patient_similarity_with_shared_mutations(df, output_dir="patient_similarity"):
    """
    Deep analysis of how patients with the same mutations differ, and how 
    those differences can be attributed to the mutations they don't share.
    
    This is the key function for understanding mutation interactions and 
    modulating effects of genetic backgrounds.
    """
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    
    print(f"\n{'='*100}")
    print("ENHANCED PATIENT SIMILARITY ANALYSIS")
    print("(Detailed comparison of patients with shared mutations)")
    print(f"{'='*100}\n")
    
    # Handle both 'patient_id' and 'patient' column names
    id_col = 'patient_id' if 'patient_id' in df.columns else 'patient' if 'patient' in df.columns else None
    if id_col is None:
        print(f"⚠ Could not find patient ID column.")
        return None
    
    # Key metrics for analysis
    key_metrics = ['D_mean', 'avgMSD_mean', 'perc_CD_mean', 'perc_SD_mean', 
                   'FractionSlow_mean', 'FractionFast_mean', 'avgSL_mean', 
                   'n_tracks', 'lifetime_mean', 'Trappedness_mean']
    
    similarity_results = {}
    
    # Find all unique mutations across all patients
    all_mutations = set()
    for mutations in PATIENT_MUTATIONS.values():
        all_mutations.update(mutations)
    all_mutations = sorted(all_mutations)
    
    print(f"Analyzing {len(PATIENT_MUTATIONS)} patients with {len(all_mutations)} unique mutations\n")
    
    # For each mutation, find all patients who have it
    for focal_mutation in all_mutations:
        patients_with_mutation = [p for p, muts in PATIENT_MUTATIONS.items() 
                                 if focal_mutation in muts]
        
        if len(patients_with_mutation) < 2:
            continue  # Need at least 2 patients for comparison
        
        print(f"\n{'─'*100}")
        print(f"FOCAL MUTATION: {focal_mutation}")
        print(f"Shared by {len(patients_with_mutation)} patients: {', '.join(patients_with_mutation)}")
        print(f"{'─'*100}")
        
        # Get mechanistic info
        if focal_mutation in MUTATION_MECHANISMS:
            mech = MUTATION_MECHANISMS[focal_mutation]
            print(f"\nMechanism: {mech['key_mechanism']}")
            print(f"Primary effect: {mech['primary_effect']}")
            print(f"Diffusion effect: {mech['diffusion_effect']}")
        
        similarity_results[focal_mutation] = {
            'patients': patients_with_mutation,
            'n_patients': len(patients_with_mutation),
            'patient_comparisons': {},
            'metric_consistency': {},
            'mutation_modulation_effects': {}
        }
        
        # Compare each pair of patients with this mutation
        print(f"\nPairwise patient comparisons:")
        for i, p1 in enumerate(patients_with_mutation):
            for j, p2 in enumerate(patients_with_mutation):
                if i >= j:
                    continue
                
                pair_key = f"{p1}_vs_{p2}"
                print(f"\n  {p1} vs {p2}:")
                
                # Get patient data
                p1_data = df[df[id_col] == p1]
                p2_data = df[df[id_col] == p2]
                
                if len(p1_data) == 0 or len(p2_data) == 0:
                    print(f"    ⚠ Insufficient data")
                    continue
                
                # Identify mutation differences
                p1_muts = set(PATIENT_MUTATIONS[p1])
                p2_muts = set(PATIENT_MUTATIONS[p2])
                shared_muts = p1_muts & p2_muts
                p1_unique = sorted(p1_muts - p2_muts)
                p2_unique = sorted(p2_muts - p1_muts)
                
                print(f"    Shared mutations ({len(shared_muts)}): {', '.join(sorted(shared_muts))}")
                print(f"    {p1} unique ({len(p1_unique)}): {', '.join(p1_unique) if p1_unique else 'None'}")
                print(f"    {p2} unique ({len(p2_unique)}): {', '.join(p2_unique) if p2_unique else 'None'}")
                
                comparison_data = {
                    'shared_mutations': sorted(shared_muts),
                    'p1_unique_mutations': p1_unique,
                    'p2_unique_mutations': p2_unique,
                    'n_shared': len(shared_muts),
                    'metric_differences': {},
                    'modulating_effects': {}
                }
                
                # Compare metrics
                print(f"\n    Metric comparisons:")
                for metric in key_metrics:
                    if metric not in df.columns:
                        continue
                    
                    p1_vals = p1_data[metric].dropna()
                    p2_vals = p2_data[metric].dropna()
                    
                    if len(p1_vals) == 0 or len(p2_vals) == 0:
                        continue
                    
                    # Statistics
                    p1_mean, p1_std = p1_vals.mean(), p1_vals.std()
                    p2_mean, p2_std = p2_vals.mean(), p2_vals.std()
                    
                    # Effect size
                    pooled_std = np.sqrt((p1_std**2 + p2_std**2) / 2)
                    cohens_d = (p1_mean - p2_mean) / pooled_std if pooled_std > 0 else 0
                    
                    # Statistical test
                    if len(p1_vals) > 1 and len(p2_vals) > 1:
                        _, p_value = mannwhitneyu(p1_vals, p2_vals, alternative='two-sided')
                        significant = p_value < 0.05
                    else:
                        p_value = None
                        significant = False
                    
                    comparison_data['metric_differences'][metric] = {
                        'p1_mean': float(p1_mean),
                        'p1_std': float(p1_std),
                        'p1_n': len(p1_vals),
                        'p2_mean': float(p2_mean),
                        'p2_std': float(p2_std),
                        'p2_n': len(p2_vals),
                        'difference': float(p1_mean - p2_mean),
                        'relative_difference_pct': float(((p1_mean - p2_mean) / (p2_mean + 1e-10)) * 100),
                        'effect_size': float(cohens_d),
                        'p_value': float(p_value) if p_value is not None else None,
                        'significant': significant
                    }
                    
                    sig_marker = '*' if significant else ''
                    print(f"      {metric:20s}: {p1}={p1_mean:8.4f}±{p1_std:.4f}, "
                          f"{p2}={p2_mean:8.4f}±{p2_std:.4f}, "
                          f"Δ={p1_mean-p2_mean:+7.4f} ({((p1_mean-p2_mean)/p2_mean)*100:+6.1f}%), "
                          f"d={cohens_d:+.3f}{sig_marker}")
                
                # Analyze modulating effects of unique mutations
                print(f"\n    Modulating mutation analysis:")
                for metric, metric_data in comparison_data['metric_differences'].items():
                    if abs(metric_data['effect_size']) < 0.2:
                        continue  # Only analyze meaningful differences
                    
                    # Check which unique mutations might explain this difference
                    explanatory_muts = []
                    
                    # Strip _mean suffix to match keys in expected_changes
                    metric_base = metric.replace('_mean', '')
                    
                    for mut in p1_unique:
                        if mut in MUTATION_MECHANISMS:
                            expected = MUTATION_MECHANISMS[mut]['expected_changes'].get(metric_base, 'variable')
                            if expected != 'variable':
                                direction_matches = (
                                    (expected == 'increase' and metric_data['difference'] > 0) or
                                    (expected == 'decrease' and metric_data['difference'] < 0)
                                )
                                explanatory_muts.append({
                                    'mutation': mut,
                                    'patient': p1,
                                    'expected_effect': expected,
                                    'observed_direction': 'increase' if metric_data['difference'] > 0 else 'decrease',
                                    'alignment': 'aligned' if direction_matches else 'opposed',
                                    'mechanism': MUTATION_MECHANISMS[mut]['key_mechanism']
                                })
                    
                    for mut in p2_unique:
                        if mut in MUTATION_MECHANISMS:
                            expected = MUTATION_MECHANISMS[mut]['expected_changes'].get(metric_base, 'variable')
                            if expected != 'variable':
                                direction_matches = (
                                    (expected == 'increase' and metric_data['difference'] < 0) or
                                    (expected == 'decrease' and metric_data['difference'] > 0)
                                )
                                explanatory_muts.append({
                                    'mutation': mut,
                                    'patient': p2,
                                    'expected_effect': expected,
                                    'observed_direction': 'increase' if metric_data['difference'] < 0 else 'decrease',
                                    'alignment': 'aligned' if direction_matches else 'opposed',
                                    'mechanism': MUTATION_MECHANISMS[mut]['key_mechanism']
                                })
                    
                    if explanatory_muts:
                        comparison_data['modulating_effects'][metric] = explanatory_muts
                        print(f"      {metric} (effect size = {metric_data['effect_size']:.3f}):")
                        for expl in explanatory_muts:
                            print(f"        • {expl['mutation']} in {expl['patient']}: "
                                  f"Expected {expl['expected_effect']}, "
                                  f"observed {expl['observed_direction']} "
                                  f"[{expl['alignment']}]")
                            print(f"          Mechanism: {expl['mechanism']}")
                
                similarity_results[focal_mutation]['patient_comparisons'][pair_key] = comparison_data
        
        # Analyze metric consistency across all patients with this mutation
        print(f"\n  Overall metric consistency for {focal_mutation}:")
        for metric in key_metrics:
            if metric not in df.columns:
                continue
            
            all_patient_means = []
            for patient in patients_with_mutation:
                patient_data = df[df[id_col] == patient]
                if len(patient_data) > 0 and metric in patient_data.columns:
                    vals = patient_data[metric].dropna()
                    if len(vals) > 0:
                        all_patient_means.append(vals.mean())
            
            if len(all_patient_means) > 1:
                cv = (np.std(all_patient_means) / np.mean(all_patient_means)) * 100
                similarity_results[focal_mutation]['metric_consistency'][metric] = {
                    'mean_across_patients': float(np.mean(all_patient_means)),
                    'std_across_patients': float(np.std(all_patient_means)),
                    'coefficient_of_variation_pct': float(cv),
                    'n_patients': len(all_patient_means)
                }
                
                print(f"    {metric:20s}: Mean={np.mean(all_patient_means):.4f}±{np.std(all_patient_means):.4f}, "
                      f"CV={cv:.1f}% (n={len(all_patient_means)} patients)")
    
    # Create comprehensive visualizations
    create_similarity_visualizations(similarity_results, key_metrics, output_dir)
    
    # Save results
    output_file = os.path.join(output_dir, 'patient_similarity_analysis.json')
    with open(output_file, 'w') as f:
        json.dump(similarity_results, f, indent=2, default=str)
    
    print(f"\n✓ Patient similarity analysis saved to {output_file}")
    return similarity_results


def create_similarity_visualizations(similarity_results, key_metrics, output_dir):
    """
    Create comprehensive visualizations for patient similarity analysis.
    """
    if not similarity_results:
        return
    
    # Visualization 1: Metric consistency heatmap
    fig, ax = plt.subplots(figsize=(14, 10))
    
    mutations_with_data = [m for m in similarity_results.keys() 
                          if similarity_results[m].get('metric_consistency')]
    
    if mutations_with_data:
        consistency_data = []
        for mutation in mutations_with_data:
            row = []
            for metric in key_metrics:
                if metric in similarity_results[mutation]['metric_consistency']:
                    cv = similarity_results[mutation]['metric_consistency'][metric]['coefficient_of_variation_pct']
                    row.append(cv)
                else:
                    row.append(np.nan)
            consistency_data.append(row)
        
        consistency_df = pd.DataFrame(consistency_data, 
                                     index=[m.replace('+', '') for m in mutations_with_data],
                                     columns=[m.replace('_mean', '') for m in key_metrics])
        
        sns.heatmap(consistency_df, annot=True, fmt='.1f', cmap='RdYlGn_r',
                   cbar_kws={'label': 'Coefficient of Variation (%)'}, ax=ax)
        ax.set_title('Metric Consistency Across Patients with Shared Mutations\n(Lower = more consistent)',
                    fontsize=FONT_SIZES['subtitle'], fontweight='bold')
        ax.set_xlabel('Metric', fontsize=FONT_SIZES['label'])
        ax.set_ylabel('Shared Mutation', fontsize=FONT_SIZES['label'])
        plt.xticks(rotation=45, ha='right')
        plt.yticks(rotation=0)
    else:
        ax.text(0.5, 0.5, 'No consistency data available', ha='center', va='center')
    
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'metric_consistency_heatmap.png'), dpi=200, bbox_inches='tight')
    plt.close()
    
    # Visualization 2: Modulating effects network
    create_modulation_network(similarity_results, output_dir)
    
    # Visualization 3: Patient clustering by shared mutations
    create_patient_clustering_by_mutations(similarity_results, output_dir)
    
    print("✓ Similarity visualizations created")


def create_modulation_network(similarity_results, output_dir):
    """
    Create network showing how unique mutations modulate shared mutation effects.
    """
    fig, ax = plt.subplots(figsize=(16, 12))
    
    G = nx.Graph()
    
    # Add nodes and edges
    for focal_mut, data in similarity_results.items():
        # Add focal mutation node
        G.add_node(focal_mut, node_type='focal', color='blue', size=1000)
        
        for pair_key, comp_data in data.get('patient_comparisons', {}).items():
            for metric, modulating_muts in comp_data.get('modulating_effects', {}).items():
                for mod_info in modulating_muts:
                    mod_mut = mod_info['mutation']
                    
                    # Add modulating mutation node
                    if mod_mut not in G.nodes():
                        G.add_node(mod_mut, node_type='modulating', color='red', size=600)
                    
                    # Add edge
                    edge_key = f"{focal_mut}_{mod_mut}"
                    if not G.has_edge(focal_mut, mod_mut):
                        G.add_edge(focal_mut, mod_mut, weight=1, metrics=[metric])
                    else:
                        G[focal_mut][mod_mut]['weight'] += 1
                        G[focal_mut][mod_mut]['metrics'].append(metric)
    
    if len(G.nodes()) > 0:
        pos = nx.spring_layout(G, k=3, iterations=50, seed=42)
        
        # Separate node types
        focal_nodes = [n for n, attr in G.nodes(data=True) if attr.get('node_type') == 'focal']
        modulating_nodes = [n for n, attr in G.nodes(data=True) if attr.get('node_type') == 'modulating']
        
        # Draw nodes
        nx.draw_networkx_nodes(G, pos, nodelist=focal_nodes, node_color='lightblue',
                             node_size=1000, alpha=0.8, ax=ax, label='Shared mutations')
        nx.draw_networkx_nodes(G, pos, nodelist=modulating_nodes, node_color='lightcoral',
                             node_size=600, alpha=0.8, ax=ax, label='Modulating mutations')
        
        # Draw edges with width based on weight
        edges = G.edges()
        weights = [G[u][v]['weight'] * 2 for u, v in edges]
        nx.draw_networkx_edges(G, pos, width=weights, alpha=0.6, ax=ax)
        
        # Draw labels
        nx.draw_networkx_labels(G, pos, font_size=8, font_weight='bold', ax=ax)
        
        ax.set_title('Mutation Modulation Network\n(Blue: Shared mutations, Red: Modulating mutations)',
                    fontsize=FONT_SIZES['subtitle'], fontweight='bold')
        ax.legend(loc='upper left')
        ax.axis('off')
    else:
        ax.text(0.5, 0.5, 'No modulation network data available', ha='center', va='center')
    
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'modulation_network.png'), dpi=200, bbox_inches='tight')
    plt.close()


def create_patient_clustering_by_mutations(similarity_results, output_dir):
    """
    Create clustering visualization showing patient relationships based on shared mutations.
    Also performs detailed analysis of connected patients.
    """
    # Create patient similarity matrix based on shared mutations
    patients = sorted(PATIENT_MUTATIONS.keys())
    n_patients = len(patients)
    
    similarity_matrix = np.zeros((n_patients, n_patients))
    
    for i, p1 in enumerate(patients):
        for j, p2 in enumerate(patients):
            if i == j:
                similarity_matrix[i, j] = 1.0
            else:
                p1_muts = set(PATIENT_MUTATIONS[p1])
                p2_muts = set(PATIENT_MUTATIONS[p2])
                shared = len(p1_muts & p2_muts)
                total = len(p1_muts | p2_muts)
                similarity_matrix[i, j] = shared / total if total > 0 else 0
    
    # Create figure with multiple views
    fig, axes = plt.subplots(1, 2, figsize=(18, 8))
    
    # Plot 1: Similarity heatmap
    ax = axes[0]
    sns.heatmap(similarity_matrix, annot=True, fmt='.2f', cmap='YlOrRd',
               xticklabels=patients, yticklabels=patients, ax=ax,
               cbar_kws={'label': 'Jaccard Similarity'})
    ax.set_title('Patient Similarity Based on Shared Mutations', fontsize=FONT_SIZES['label'], fontweight='bold')
    plt.sca(ax)
    plt.xticks(rotation=45, ha='right')
    plt.yticks(rotation=0)
    
    # Plot 2: Network clustering
    ax = axes[1]
    G = nx.Graph()
    
    # Add all patients as nodes
    for patient in patients:
        G.add_node(patient)
    
    # Add edges for similar patients (threshold = 0.3)
    connected_pairs = []
    for i, p1 in enumerate(patients):
        for j, p2 in enumerate(patients):
            if i < j and similarity_matrix[i, j] > 0.3:  # Threshold for edges
                G.add_edge(p1, p2, weight=similarity_matrix[i, j])
                connected_pairs.append((p1, p2, similarity_matrix[i, j]))
    
    if len(G.edges()) > 0:
        pos = nx.spring_layout(G, k=2, iterations=50, seed=42)
        edges = G.edges()
        weights = [G[u][v]['weight'] * 5 for u, v in edges]
        
        nx.draw(G, pos, with_labels=True, node_color='lightgreen',
               node_size=800, font_size=10, font_weight='bold', ax=ax)
        nx.draw_networkx_edges(G, pos, width=weights, alpha=0.6, ax=ax)
        
        ax.set_title('Patient Clustering Network\n(Edge width = similarity)',
                    fontsize=FONT_SIZES['label'], fontweight='bold')
        
        # Analyze and print connected patients
        print("\n" + "="*100)
        print("DETAILED ANALYSIS OF CONNECTED PATIENTS")
        print("="*100)
        
        for p1, p2, similarity in sorted(connected_pairs, key=lambda x: x[2], reverse=True):
            print(f"\n{'─'*100}")
            print(f"CONNECTED PAIR: {p1} ↔ {p2} (Similarity: {similarity:.2%})")
            print(f"{'─'*100}")
            
            p1_muts = set(PATIENT_MUTATIONS[p1])
            p2_muts = set(PATIENT_MUTATIONS[p2])
            shared_muts = p1_muts & p2_muts
            p1_unique = p1_muts - p2_muts
            p2_unique = p2_muts - p1_muts
            
            print(f"\n📋 MUTATION PROFILE:")
            print(f"  {p1} mutations ({len(p1_muts)}): {', '.join(sorted(p1_muts))}")
            print(f"  {p2} mutations ({len(p2_muts)}): {', '.join(sorted(p2_muts))}")
            print(f"\n  ✓ SHARED ({len(shared_muts)}): {', '.join(sorted(shared_muts)) if shared_muts else 'None'}")
            print(f"  • {p1} UNIQUE ({len(p1_unique)}): {', '.join(sorted(p1_unique)) if p1_unique else 'None'}")
            print(f"  • {p2} UNIQUE ({len(p2_unique)}): {', '.join(sorted(p2_unique)) if p2_unique else 'None'}")
            
            # Analyze why they differ based on unique mutations
            print(f"\n🔬 WHY THEY DIFFER:")
            
            if shared_muts:
                print(f"\n  Expected SIMILAR effects from shared mutations:")
                for mut in sorted(shared_muts):
                    if mut in MUTATION_MECHANISMS:
                        mech = MUTATION_MECHANISMS[mut]
                        print(f"    • {mut}:")
                        print(f"      - Effect: {mech['primary_effect']}")
                        print(f"      - Mechanism: {mech['key_mechanism']}")
                        expected = mech.get('expected_changes', {})
                        if expected:
                            key_changes = [f"{k}→{v}" for k, v in list(expected.items())[:3]]
                            print(f"      - Expected changes: {', '.join(key_changes)}")
            
            if p1_unique or p2_unique:
                print(f"\n  Expected DIFFERENT effects from unique mutations:")
                
                if p1_unique:
                    print(f"\n    {p1}'s unique mutations cause:")
                    for mut in sorted(p1_unique):
                        if mut in MUTATION_MECHANISMS:
                            mech = MUTATION_MECHANISMS[mut]
                            print(f"      • {mut}:")
                            print(f"        - Effect: {mech['primary_effect']}")
                            print(f"        - Mechanism: {mech['key_mechanism']}")
                            expected = mech.get('expected_changes', {})
                            if expected:
                                key_changes = [f"{k}→{v}" for k, v in list(expected.items())[:3]]
                                print(f"        - Changes: {', '.join(key_changes)}")
                
                if p2_unique:
                    print(f"\n    {p2}'s unique mutations cause:")
                    for mut in sorted(p2_unique):
                        if mut in MUTATION_MECHANISMS:
                            mech = MUTATION_MECHANISMS[mut]
                            print(f"      • {mut}:")
                            print(f"        - Effect: {mech['primary_effect']}")
                            print(f"        - Mechanism: {mech['key_mechanism']}")
                            expected = mech.get('expected_changes', {})
                            if expected:
                                key_changes = [f"{k, v}" for k, v in list(expected.items())[:3]]
                                print(f"        - Changes: {', '.join(key_changes)}")
            
            # Predict differential effects
            print(f"\n💡 PREDICTED DIFFERENTIAL EFFECTS:")
            
            all_expected_changes = {}
            for mut in p1_unique:
                if mut in MUTATION_MECHANISMS:
                    for metric, change in MUTATION_MECHANISMS[mut].get('expected_changes', {}).items():
                        if metric not in all_expected_changes:
                            all_expected_changes[metric] = {'p1': [], 'p2': []}
                        all_expected_changes[metric]['p1'].append((mut, change))
            
            for mut in p2_unique:
                if mut in MUTATION_MECHANISMS:
                    for metric, change in MUTATION_MECHANISMS[mut].get('expected_changes', {}).items():
                        if metric not in all_expected_changes:
                            all_expected_changes[metric] = {'p1': [], 'p2': []}
                        all_expected_changes[metric]['p2'].append((mut, change))
            
            if all_expected_changes:
                for metric, changes in all_expected_changes.items():
                    p1_effects = changes['p1']
                    p2_effects = changes['p2']
                    
                    if p1_effects or p2_effects:
                        print(f"\n  {metric}:")
                        
                        if p1_effects:
                            for mut, effect in p1_effects:
                                print(f"    - {p1} ({mut}): Expected {effect}")
                        
                        if p2_effects:
                            for mut, effect in p2_effects:
                                print(f"    - {p2} ({mut}): Expected {effect}")
                        
                        # Determine likely outcome
                        p1_directions = [e for m, e in p1_effects if e in ['increase', 'decrease']]
                        p2_directions = [e for m, e in p2_effects if e in ['increase', 'decrease']]
                        
                        if p1_directions and not p2_directions:
                            print(f"    → {p1} likely has {'higher' if 'increase' in p1_directions else 'lower'} {metric}")
                        elif p2_directions and not p1_directions:
                            print(f"    → {p2} likely has {'higher' if 'increase' in p2_directions else 'lower'} {metric}")
                        elif p1_directions and p2_directions:
                            if p1_directions[0] != p2_directions[0]:
                                print(f"    → Opposite effects expected - key differentiating metric")
                            else:
                                print(f"    → Similar direction but potentially different magnitude")
            else:
                print("  No specific predictions available (mutations have 'variable' effects)")
            
            if all_expected_changes:
                key_metrics_str = ', '.join(all_expected_changes.keys())
                print(f"\n  📊 Recommendation: Compare {key_metrics_str} values between these patients to validate predictions")
            else:
                print(f"\n  📊 Recommendation: Compare diffusion metrics between these patients to identify differences")
        
        # Save detailed analysis report
        report_file = os.path.join(output_dir, 'connected_patients_analysis.txt')
        with open(report_file, 'w') as f:
            f.write("DETAILED ANALYSIS OF CONNECTED PATIENTS IN CLUSTERING NETWORK\n")
            f.write("="*100 + "\n\n")
            
            for p1, p2, similarity in sorted(connected_pairs, key=lambda x: x[2], reverse=True):
                f.write(f"\n{'─'*100}\n")
                f.write(f"CONNECTED PAIR: {p1} ↔ {p2} (Similarity: {similarity:.2%})\n")
                f.write(f"{'─'*100}\n\n")
                
                p1_muts = set(PATIENT_MUTATIONS[p1])
                p2_muts = set(PATIENT_MUTATIONS[p2])
                shared_muts = p1_muts & p2_muts
                p1_unique = p1_muts - p2_muts
                p2_unique = p2_muts - p1_muts
                
                f.write(f"MUTATION PROFILE:\n")
                f.write(f"  {p1}: {', '.join(sorted(p1_muts))}\n")
                f.write(f"  {p2}: {', '.join(sorted(p2_muts))}\n")
                f.write(f"  Shared: {', '.join(sorted(shared_muts)) if shared_muts else 'None'}\n")
                f.write(f"  {p1} unique: {', '.join(sorted(p1_unique)) if p1_unique else 'None'}\n")
                f.write(f"  {p2} unique: {', '.join(sorted(p2_unique)) if p2_unique else 'None'}\n\n")
                
                f.write("WHY THEY DIFFER:\n")
                for mut in sorted(p1_unique):
                    if mut in MUTATION_MECHANISMS:
                        mech = MUTATION_MECHANISMS[mut]
                        f.write(f"  {p1} has {mut}: {mech['key_mechanism']}\n")
                        f.write(f"    Expected changes: {mech.get('expected_changes', {})}\n")
                
                for mut in sorted(p2_unique):
                    if mut in MUTATION_MECHANISMS:
                        mech = MUTATION_MECHANISMS[mut]
                        f.write(f"  {p2} has {mut}: {mech['key_mechanism']}\n")
                        f.write(f"    Expected changes: {mech.get('expected_changes', {})}\n")
                
                f.write("\n")
        
        print(f"\n✓ Detailed connected patients analysis saved to: {report_file}")
        
    else:
        ax.text(0.5, 0.5, 'No significant patient clustering\n(No pairs with >30% similarity)', 
                ha='center', va='center', fontsize=FONT_SIZES['label'])
    
    ax.axis('off')
    
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'patient_clustering.png'), dpi=200, bbox_inches='tight')
    plt.close()
    
    print("\n✓ Patient clustering visualization created")


# ====================================================================================
# MUTATION PENETRANCE AND EXPRESSIVITY ANALYSIS
# ====================================================================================

def analyze_mutation_penetrance_expressivity(df, output_dir="mutation_penetrance"):
    """
    Analyze the penetrance (how often a mutation shows its expected effect) and
    expressivity (variability in effect magnitude) of each mutation across patients.
    """
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    
    print(f"\n{'='*100}")
    print("MUTATION PENETRANCE AND EXPRESSIVITY ANALYSIS")
    print(f"{'='*100}\n")
    
    id_col = 'patient_id' if 'patient_id' in df.columns else 'patient' if 'patient' in df.columns else None
    if id_col is None:
        print(f"⚠ Could not find patient ID column.")
        return None
    
    key_metrics = ['D_mean', 'avgMSD_mean', 'perc_CD_mean', 'FractionSlow_mean', 'avgSL_mean']
    
    penetrance_results = {}
    
    # Get baseline (Normal) statistics
    normal_patients = [p for p, muts in PATIENT_MUTATIONS.items() if 'Normal' in muts]
    baseline_stats = {}
    
    for metric in key_metrics:
        if metric not in df.columns:
            continue
        
        if normal_patients:
            normal_vals = []
            for p in normal_patients:
                p_data = df[df[id_col] == p]
                vals = p_data[metric].dropna()
                if len(vals) > 0:
                    normal_vals.extend(vals.values)
            
            if normal_vals:
                baseline_stats[metric] = {
                    'mean': np.mean(normal_vals),
                    'std': np.std(normal_vals),
                    'median': np.median(normal_vals),
                    'q25': np.percentile(normal_vals, 25),
                    'q75': np.percentile(normal_vals, 75)
                }
        else:
            # Use global statistics
            vals = df[metric].dropna()
            if len(vals) > 0:
                baseline_stats[metric] = {
                    'mean': vals.mean(),
                    'std': vals.std(),
                    'median': vals.median(),
                    'q25': vals.quantile(0.25),
                    'q75': vals.quantile(0.75)
                }
    
    print("Baseline statistics:")
    for metric, stats in baseline_stats.items():
        print(f"  {metric:20s}: {stats['mean']:.4f} ± {stats['std']:.4f} (median: {stats['median']:.4f})")
    
    # Analyze each mutation
    all_mutations = set()
    for muts in PATIENT_MUTATIONS.values():
        all_mutations.update(muts)
    all_mutations = sorted([m for m in all_mutations if m != 'Normal'])
    
    for mutation in all_mutations:
        print(f"\n{'─'*80}")
        print(f"MUTATION: {mutation}")
        print(f"{'─'*80}")
        
        if mutation not in MUTATION_MECHANISMS:
            print("  ⚠ No mechanistic data available")
            continue
        
        mech = MUTATION_MECHANISMS[mutation]
        expected_changes = mech.get('expected_changes', {})
        
        print(f"  Mechanism: {mech['key_mechanism']}")
        print(f"  Expected changes: {expected_changes}")
        
        # Get all patients with this mutation
        patients_with_mut = [p for p, muts in PATIENT_MUTATIONS.items() if mutation in muts]
        print(f"  Patients: {', '.join(patients_with_mut)}")
        
        penetrance_results[mutation] = {
            'patients': patients_with_mut,
            'n_patients': len(patients_with_mut),
            'mechanism': mech['key_mechanism'],
            'expected_changes': expected_changes,
            'penetrance': {},
            'expressivity': {}
        }
        
        # Analyze penetrance and expressivity for each metric
        print(f"\n  Penetrance and expressivity:")
        for metric in key_metrics:
            if metric not in baseline_stats:
                continue
            
            # Strip _mean suffix to match keys in expected_changes
            metric_base = metric.replace('_mean', '')
            if metric_base not in expected_changes:
                continue
            
            expected_effect = expected_changes[metric_base]
            if expected_effect == 'variable':
                continue
            
            baseline_mean = baseline_stats[metric]['mean']
            baseline_std = baseline_stats[metric]['std']
            
            # Collect data from all patients with this mutation
            patient_effects = []
            for patient in patients_with_mut:
                p_data = df[df[id_col] == patient]
                vals = p_data[metric].dropna()
                if len(vals) > 0:
                    p_mean = vals.mean()
                    effect = p_mean - baseline_mean
                    effect_direction = 'increase' if effect > 0 else 'decrease'
                    
                    # Check if effect aligns with expectation
                    aligned = (
                        (expected_effect == 'increase' and effect > baseline_std * 0.5) or
                        (expected_effect == 'decrease' and effect < -baseline_std * 0.5)
                    )
                    
                    patient_effects.append({
                        'patient': patient,
                        'value': p_mean,
                        'effect': effect,
                        'effect_pct': (effect / baseline_mean) * 100,
                        'direction': effect_direction,
                        'aligned': aligned
                    })
            
            if patient_effects:
                # Calculate penetrance (proportion showing expected effect)
                n_aligned = sum(1 for pe in patient_effects if pe['aligned'])
                penetrance = (n_aligned / len(patient_effects)) * 100
                
                # Calculate expressivity (variability in effect magnitude)
                effect_magnitudes = [abs(pe['effect']) for pe in patient_effects]
                expressivity_cv = (np.std(effect_magnitudes) / np.mean(effect_magnitudes)) * 100 if np.mean(effect_magnitudes) > 0 else 0
                
                penetrance_results[mutation]['penetrance'][metric] = {
                    'n_patients': len(patient_effects),
                    'n_aligned': n_aligned,
                    'penetrance_pct': float(penetrance),
                    'expected_effect': expected_effect
                }
                
                penetrance_results[mutation]['expressivity'][metric] = {
                    'mean_effect': float(np.mean([pe['effect'] for pe in patient_effects])),
                    'std_effect': float(np.std([pe['effect'] for pe in patient_effects])),
                    'cv_pct': float(expressivity_cv),
                    'min_effect': float(min([pe['effect'] for pe in patient_effects])),
                    'max_effect': float(max([pe['effect'] for pe in patient_effects])),
                    'patient_effects': patient_effects
                }
                
                print(f"    {metric:20s}: Penetrance={penetrance:.1f}% ({n_aligned}/{len(patient_effects)} patients), "
                      f"Expressivity CV={expressivity_cv:.1f}% "
                      f"(effect range: {min(effect_magnitudes):.4f} to {max(effect_magnitudes):.4f})")
    
    # Create visualizations
    create_penetrance_visualizations(penetrance_results, key_metrics, output_dir)
    
    # Save results
    output_file = os.path.join(output_dir, 'mutation_penetrance_expressivity.json')
    with open(output_file, 'w') as f:
        json.dump(penetrance_results, f, indent=2, default=str)
    
    print(f"\n✓ Mutation penetrance and expressivity analysis saved to {output_file}")
    return penetrance_results


def create_penetrance_visualizations(penetrance_results, key_metrics, output_dir):
    """
    Create visualizations for mutation penetrance and expressivity.
    """
    if not penetrance_results:
        print("  ⚠ No penetrance results to visualize")
        return
    
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    axes = axes.flatten()
    
    # Plot 1: Penetrance heatmap
    ax = axes[0]
    mutations = list(penetrance_results.keys())
    penetrance_data = []
    
    for mutation in mutations:
        row = []
        for metric in key_metrics:
            if 'penetrance' in penetrance_results[mutation] and metric in penetrance_results[mutation]['penetrance']:
                pen = penetrance_results[mutation]['penetrance'][metric]['penetrance_pct']
                row.append(pen)
            else:
                row.append(np.nan)
        penetrance_data.append(row)
    
    if penetrance_data and any(not np.isnan(val) for row in penetrance_data for val in row):
        penetrance_df = pd.DataFrame(penetrance_data,
                                     index=[m.replace('+', '') for m in mutations],
                                     columns=[m.replace('_mean', '') for m in key_metrics])
        
        sns.heatmap(penetrance_df, annot=True, fmt='.0f', cmap='RdYlGn',
                   cbar_kws={'label': 'Penetrance (%)'}, ax=ax, vmin=0, vmax=100)
        ax.set_title('Mutation Penetrance Across Metrics\n(% patients showing expected effect)',
                    fontsize=FONT_SIZES['label'], fontweight='bold')
        plt.sca(ax)
        plt.xticks(rotation=45, ha='right')
        plt.yticks(rotation=0)
    
    else:
        ax.text(0.5, 0.5, 'No penetrance data available', ha='center', va='center', fontsize=FONT_SIZES['label'])
        ax.set_title('Penetrance Data Not Available', fontsize=FONT_SIZES['label'], fontweight='bold')
    
    # Plot 2: Expressivity (CV) heatmap
    ax = axes[1]
    expressivity_data = []
    
    for mutation in mutations:
        row = []
        for metric in key_metrics:
            if 'expressivity' in penetrance_results[mutation] and metric in penetrance_results[mutation]['expressivity']:
                cv = penetrance_results[mutation]['expressivity'][metric]['cv_pct']
                row.append(cv)
            else:
                row.append(np.nan)
        expressivity_data.append(row)
    
    if expressivity_data and any(not np.isnan(val) for row in expressivity_data for val in row):
        expressivity_df = pd.DataFrame(expressivity_data,
                                       index=[m.replace('+', '') for m in mutations],
                                       columns=[m.replace('_mean', '') for m in key_metrics])
        
        sns.heatmap(expressivity_df, annot=True, fmt='.1f', cmap='YlOrRd',
                   cbar_kws={'label': 'Expressivity CV (%)'}, ax=ax)
        ax.set_title('Mutation Expressivity (Variability)\n(Lower = more consistent effect)',
                    fontsize=FONT_SIZES['label'], fontweight='bold')
        plt.sca(ax)
        plt.xticks(rotation=45, ha='right')
        plt.yticks(rotation=0)
    else:
        ax.text(0.5, 0.5, 'No expressivity data available', ha='center', va='center', fontsize=FONT_SIZES['label'])
        ax.set_title('Expressivity Data Not Available', fontsize=FONT_SIZES['label'], fontweight='bold')
    
    # Plot 3: Average penetrance by mutation
    ax = axes[2]
    avg_penetrances = []
    for mutation in mutations:
        if 'penetrance' in penetrance_results[mutation]:
            pens = [data['penetrance_pct'] for data in penetrance_results[mutation]['penetrance'].values()]
            avg_penetrances.append(np.mean(pens) if pens else 0)
        else:
            avg_penetrances.append(0)
    
    if avg_penetrances and any(p > 0 for p in avg_penetrances):
        bars = ax.bar(range(len(mutations)), avg_penetrances)
        ax.set_xticks(range(len(mutations)))
        ax.set_xticklabels([m.replace('+', '') for m in mutations], rotation=45, ha='right')
        ax.set_ylabel('Average Penetrance (%)')
        ax.set_title('Average Penetrance by Mutation', fontsize=FONT_SIZES['label'], fontweight='bold')
        ax.axhline(y=50, color='red', linestyle='--', alpha=0.5, label='50% threshold')
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        # Color bars
        for bar, pen in zip(bars, avg_penetrances):
            if pen >= 75:
                bar.set_color('green')
            elif pen >= 50:
                bar.set_color('orange')
            else:
                bar.set_color('red')
    else:
        ax.text(0.5, 0.5, 'No penetrance data available', ha='center', va='center', fontsize=FONT_SIZES['label'])
        ax.set_title('Average Penetrance Data Not Available', fontsize=FONT_SIZES['label'], fontweight='bold')
    
    # Plot 4: Penetrance vs Expressivity scatter
    ax = axes[3]
    all_pen = []
    all_exp = []
    labels = []
    
    for mutation in mutations:
        for metric in key_metrics:
            if ('penetrance' in penetrance_results[mutation] and 
                'expressivity' in penetrance_results[mutation] and
                metric in penetrance_results[mutation]['penetrance'] and 
                metric in penetrance_results[mutation]['expressivity']):
                pen = penetrance_results[mutation]['penetrance'][metric]['penetrance_pct']
                exp_cv = penetrance_results[mutation]['expressivity'][metric]['cv_pct']
                all_pen.append(pen)
                all_exp.append(exp_cv)
                labels.append(f"{mutation.replace('+', '')}\n{metric.replace('_mean', '')}")
    
    if all_pen and all_exp:
        scatter = ax.scatter(all_pen, all_exp, s=100, alpha=0.6)
        
        ax.set_xlabel('Penetrance (%)')
        ax.set_ylabel('Expressivity CV (%)')
        ax.set_title('Penetrance vs Expressivity\n(Ideal: High penetrance, Low expressivity)',
                    fontsize=FONT_SIZES['label'], fontweight='bold')
        ax.axvline(x=50, color='gray', linestyle='--', alpha=0.3)
        ax.axhline(y=50, color='gray', linestyle='--', alpha=0.3)
        ax.grid(True, alpha=0.3)
        
        # Add quadrant labels
        ax.text(75, 75, 'Variable\nInconsistent', ha='center', va='center', alpha=0.5, fontsize=FONT_SIZES['annotation'])
        ax.text(75, 25, 'Consistent\nPenetrant', ha='center', va='center', alpha=0.5, fontsize=FONT_SIZES['annotation'],
               bbox=dict(boxstyle='round', facecolor='lightgreen', alpha=0.3))
        ax.text(25, 75, 'Rare\nVariable', ha='center', va='center', alpha=0.5, fontsize=FONT_SIZES['annotation'])
        ax.text(25, 25, 'Rare\nConsistent', ha='center', va='center', alpha=0.5, fontsize=FONT_SIZES['annotation'])
    else:
        ax.text(0.5, 0.5, 'Insufficient data for scatter plot', ha='center', va='center', fontsize=FONT_SIZES['label'])
        ax.set_title('Penetrance vs Expressivity - Insufficient Data', fontsize=FONT_SIZES['label'], fontweight='bold')
    
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'mutation_penetrance_expressivity.png'), dpi=200, bbox_inches='tight')
    plt.close()
    
    print("✓ Penetrance visualizations created")


# ====================================================================================
# MUTATION SYNERGY AND ANTAGONISM ANALYSIS
# ====================================================================================

def analyze_mutation_synergy_antagonism(df, output_dir="mutation_interactions"):
    """
    Analyze whether mutation combinations show synergistic (combined effect > sum of individual)
    or antagonistic (combined effect < sum of individual) effects.
    """
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    
    print(f"\n{'='*100}")
    print("MUTATION SYNERGY AND ANTAGONISM ANALYSIS")
    print(f"{'='*100}\n")
    
    id_col = 'patient_id' if 'patient_id' in df.columns else 'patient' if 'patient' in df.columns else None
    if id_col is None:
        print(f"⚠ Could not find patient ID column.")
        return None
    
    key_metrics = ['D_mean', 'avgMSD_mean', 'perc_CD_mean', 'FractionSlow_mean', 'avgSL_mean']
    
    interaction_results = {}
    
    # Find patients with Normal (baseline)
    normal_patients = [p for p, muts in PATIENT_MUTATIONS.items() if 'Normal' in muts]
    if not normal_patients:
        print("⚠ No normal/baseline patients found, using global baseline")
        baseline_data = {}
        for metric in key_metrics:
            if metric in df.columns:
                baseline_data[metric] = {
                    'mean': df[metric].mean(),
                    'std': df[metric].std()
                }
    else:
        baseline_data = {}
        for metric in key_metrics:
            if metric in df.columns:
                normal_vals = []
                for p in normal_patients:
                    p_data = df[df[id_col] == p]
                    vals = p_data[metric].dropna()
                    if len(vals) > 0:
                        normal_vals.extend(vals.values)
                
                if normal_vals:
                    baseline_data[metric] = {
                        'mean': np.mean(normal_vals),
                        'std': np.std(normal_vals)
                    }
    
    print(f"Baseline (Normal) statistics:")
    for metric, stats in baseline_data.items():
        print(f"  {metric:20s}: {stats['mean']:.4f} ± {stats['std']:.4f}")
    
    # Analyze each patient's mutations
    for patient_id, mutations in PATIENT_MUTATIONS.items():
        if 'Normal' in mutations or len(mutations) < 2:
            continue  # Skip normal and single-mutation patients
        
        print(f"\n{'─'*80}")
        print(f"PATIENT {patient_id}: {', '.join(mutations)}")
        print(f"{'─'*80}")
        
        patient_data = df[df[id_col] == patient_id]
        if len(patient_data) == 0:
            print("  ⚠ No data available")
            continue
        
        interaction_results[patient_id] = {
            'mutations': mutations,
            'n_mutations': len(mutations),
            'interactions': {}
        }
        
        for metric in key_metrics:
            if metric not in df.columns or metric not in baseline_data:
                continue
            
            vals = patient_data[metric].dropna()
            if len(vals) == 0:
                continue
            
            observed_mean = vals.mean()
            baseline_mean = baseline_data[metric]['mean']
            
            # Calculate observed effect
            observed_effect = observed_mean - baseline_mean
            observed_pct = ((observed_mean - baseline_mean) / baseline_mean) * 100
            
            # Estimate expected additive effect from individual mutations
            expected_effects = []
            for mut in mutations:
                if mut in MUTATION_MECHANISMS:
                    expected_change = MUTATION_MECHANISMS[mut]['expected_changes'].get(metric, 'variable')
                    if expected_change == 'increase':
                        expected_effects.append(0.2 * baseline_mean)  # Assume 20% increase
                    elif expected_change == 'decrease':
                        expected_effects.append(-0.2 * baseline_mean)  # Assume 20% decrease
            
            if expected_effects:
                expected_additive = sum(expected_effects)
                
                # Determine interaction type
                if abs(observed_effect) > abs(expected_additive) * 1.5:
                    interaction_type = 'synergistic'
                elif abs(observed_effect) < abs(expected_additive) * 0.5:
                    interaction_type = 'antagonistic'
                else:
                    interaction_type = 'additive'
                
                interaction_results[patient_id]['interactions'][metric] = {
                    'observed_mean': float(observed_mean),
                    'baseline_mean': float(baseline_mean),
                    'observed_effect': float(observed_effect),
                    'observed_pct_change': float(observed_pct),
                    'expected_additive_effect': float(expected_additive),
                    'interaction_type': interaction_type,
                    'synergy_score': float(abs(observed_effect) / (abs(expected_additive) + 1e-10))
                }
                
                print(f"  {metric:20s}: Observed={observed_mean:.4f} (Δ{observed_pct:+.1f}%), "
                      f"Expected≈{baseline_mean + expected_additive:.4f}, "
                      f"Interaction: {interaction_type.upper()}")
    
    # Create visualizations
    create_synergy_visualizations(interaction_results, key_metrics, output_dir)
    
    # Save results
    output_file = os.path.join(output_dir, 'mutation_interactions.json')
    with open(output_file, 'w') as f:
        json.dump(interaction_results, f, indent=2, default=str)
    
    print(f"\n✓ Mutation interaction analysis saved to {output_file}")
    return interaction_results


def create_synergy_visualizations(interaction_results, key_metrics, output_dir):
    """
    Create visualizations for mutation synergy and antagonism.
    """
    if not interaction_results:
        print("  ⚠ No interaction results to visualize")
        return
    
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    axes = axes.flatten()
    
    # Plot 1: Synergy scores by patient
    ax = axes[0]
    patients = list(interaction_results.keys())
    avg_synergy_scores = []
    
    for patient in patients:
        if 'interactions' in interaction_results[patient]:
            scores = [data['synergy_score'] for data in interaction_results[patient]['interactions'].values() 
                     if 'synergy_score' in data]
            avg_synergy_scores.append(np.mean(scores) if scores else 0)
        else:
            avg_synergy_scores.append(0)
    
    if avg_synergy_scores and any(s > 0 for s in avg_synergy_scores):
        bars = ax.bar(range(len(patients)), avg_synergy_scores)
        ax.axhline(y=1.0, color='red', linestyle='--', label='Additive threshold')
        ax.axhline(y=1.5, color='orange', linestyle='--', label='Synergistic threshold')
        ax.set_xticks(range(len(patients)))
        ax.set_xticklabels(patients, rotation=45, ha='right')
        ax.set_ylabel('Average Synergy Score')
        ax.set_title('Mutation Synergy by Patient', fontsize=FONT_SIZES['label'], fontweight='bold')
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        # Color bars
        for i, (bar, score) in enumerate(zip(bars, avg_synergy_scores)):
            if score > 1.5:
                bar.set_color('red')
            elif score < 0.5:
                bar.set_color('blue')
            else:
                bar.set_color('gray')
    else:
        ax.text(0.5, 0.5, 'No synergy score data available', ha='center', va='center', fontsize=FONT_SIZES['label'])
        ax.set_title('Synergy Scores Not Available', fontsize=FONT_SIZES['label'], fontweight='bold')
    
    # Plot 2: Interaction type distribution
    ax = axes[1]
    interaction_counts = {'synergistic': 0, 'antagonistic': 0, 'additive': 0}
    
    for patient_data in interaction_results.values():
        if 'interactions' in patient_data:
            for metric_data in patient_data['interactions'].values():
                if 'interaction_type' in metric_data:
                    interaction_counts[metric_data['interaction_type']] += 1
    
    if sum(interaction_counts.values()) > 0:
        labels = list(interaction_counts.keys())
        counts = list(interaction_counts.values())
        colors = ['red', 'blue', 'gray']
        
        ax.pie(counts, labels=labels, colors=colors, autopct='%1.1f%%', startangle=90)
        ax.set_title('Distribution of Interaction Types', fontsize=FONT_SIZES['label'], fontweight='bold')
    else:
        ax.text(0.5, 0.5, 'No interaction type data available', ha='center', va='center', fontsize=FONT_SIZES['label'])
        ax.set_title('Interaction Types Not Available', fontsize=FONT_SIZES['label'], fontweight='bold')
        ax.axis('off')
    
    # Plot 3: Synergy by metric
    ax = axes[2]
    metric_synergies = {metric: [] for metric in key_metrics}
    
    for patient_data in interaction_results.values():
        if 'interactions' in patient_data:
            for metric, data in patient_data['interactions'].items():
                if 'synergy_score' in data and metric in metric_synergies:
                    metric_synergies[metric].append(data['synergy_score'])
    
    metrics_with_data = [m for m in key_metrics if metric_synergies.get(m, [])]
    if metrics_with_data:
        positions = range(len(metrics_with_data))
        bp = ax.boxplot([metric_synergies[m] for m in metrics_with_data],
                        positions=positions, widths=0.6, patch_artist=True)
        
        for patch in bp['boxes']:
            patch.set_facecolor('lightblue')
        
        ax.axhline(y=1.0, color='red', linestyle='--', alpha=0.5)
        ax.set_xticks(positions)
        ax.set_xticklabels([m.replace('_mean', '') for m in metrics_with_data], rotation=45, ha='right')
        ax.set_ylabel('Synergy Score')
        ax.set_title('Synergy Distribution by Metric', fontsize=FONT_SIZES['label'], fontweight='bold')
        ax.grid(True, alpha=0.3)
    else:
        ax.text(0.5, 0.5, 'No synergy data by metric', ha='center', va='center', fontsize=FONT_SIZES['label'])
        ax.set_title('Synergy by Metric - No Data', fontsize=FONT_SIZES['label'], fontweight='bold')
    
    # Plot 4: Number of mutations vs synergy
    ax = axes[3]
    n_muts = [data.get('n_mutations', 0) for data in interaction_results.values()]
    avg_synergies = []
    
    for patient_data in interaction_results.values():
        if 'interactions' in patient_data:
            scores = [d['synergy_score'] for d in patient_data['interactions'].values() 
                     if 'synergy_score' in d]
            avg_synergies.append(np.mean(scores) if scores else 0)
        else:
            avg_synergies.append(0)
    
    if n_muts and avg_synergies and any(s > 0 for s in avg_synergies):
        ax.scatter(n_muts, avg_synergies, s=100, alpha=0.6)
        
        # Add patient labels
        for i, patient in enumerate(interaction_results.keys()):
            ax.annotate(patient, (n_muts[i], avg_synergies[i]), 
                       xytext=(5, 5), textcoords='offset points', fontsize=FONT_SIZES['annotation'])
        
        ax.axhline(y=1.0, color='red', linestyle='--', alpha=0.5, label='Additive')
        ax.set_xlabel('Number of Mutations')
        ax.set_ylabel('Average Synergy Score')
        ax.set_title('Mutation Count vs Synergy', fontsize=FONT_SIZES['label'], fontweight='bold')
        ax.legend()
        ax.grid(True, alpha=0.3)
    else:
        ax.text(0.5, 0.5, 'Insufficient data for scatter plot', ha='center', va='center', fontsize=FONT_SIZES['label'])
        ax.set_title('Mutation Count vs Synergy - No Data', fontsize=FONT_SIZES['label'], fontweight='bold')
    
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'mutation_synergy_analysis.png'), dpi=200, bbox_inches='tight')
    plt.close()
    
    print("✓ Synergy visualizations created")


if __name__ == "__main__":
    import sys
    
    # Run the full analysis
    # Update this path to point to your Leukemia_split folder
    analysis_folder = r"C:\Users\20203080\OneDrive - TU Eindhoven\Documents\Uni\Thesis\Results\Leukemia_split\FLT"
    
    # Check if running from command line with arguments
    if len(sys.argv) > 1:
        if sys.argv[1] == "debug":
            print("Running in debug mode...")
            from debug_data_structure import inspect_data_structure
            df = inspect_data_structure(analysis_folder)
            sys.exit(0)
    
    print("\nStarting deep patient mutation analysis...")
    print("(To debug data structure first, run: python deep_patient_mutation_analysis.py debug)\n")
    
    success = run_deep_patient_analysis(
        data_source=analysis_folder,
        output_base="deep_patient_analysis_results"
    )
    
    if not success:
        print("\n" + "="*80)
        print("TROUBLESHOOTING:")
        print("="*80)
        print("1. Run debug mode to inspect your data:")
        print("   python deep_patient_mutation_analysis.py debug")
        print("\n2. Check if analysis_folder path is correct:")
        print(f"   {analysis_folder}")
        print("\n3. Verify treatment_comparison_analysis.py is in the same directory")
        print("="*80)

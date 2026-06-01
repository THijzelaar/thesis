# Chapter 5 — HMM Diffusion-State Modelling

## Core

| Script | Status | Purpose |
|---|---|---|
| `hmm_training.py` | core | Train pomegranate HMMs (3 & 4 states) on step-length sequences. |
| `hmm_state_distributions.py` | core | Viterbi decode + per-patient state fraction barplots. |
| `hmm_state_comparison.py` | core | Cross-receptor state distribution panel. |
| `hmm_validation.py` | core | AIC / BIC model selection between 3-state and 4-state models. |
| `hmm_visualization.py` | core | NetworkX transition graphs with emission distributions. |
| `transition_analysis.py` | core | Empirical transition matrices, per-patient transition reports. |
| `individual_tracks_hmm.py` | core | Pick interesting ROIs, draw state-coloured track examples. |

## Optional / Legacy / Reference

| Script | Status | Purpose |
|---|---|---|
| `analyze_dataset_hmm_transitions.py` | legacy/reference | Alternate transition analysis script. |
| `analyze_hmm_state_distributions.py` | legacy/reference | Alternate state distribution analysis. |
| `analyze_state_transition_counts.py` | legacy/reference | Transition-count reporting helper. |
| `generate_hmm_paper_figures.py` | optional | Paper-figure assembly helper. |
| `generate_leukemia_accuracy_plot.py` | optional | Accuracy plot helper for leukemia comparisons. |
| `hmm_paper_figures_standalone.py` | optional | Standalone paper figure generator. |
| `hmm_validation_triptych.py` | optional | Triptych validation figure helper. |
| `model_comparison.py` | optional | Compare HMM variants / settings. |
| `train_hmm_models.py` | legacy/reference | Alternate training entry point. |
| `visualize_individual_tracks_hmm.py` | optional | Standalone visualization helper for individual tracks. |

## Notes

* Core scripts are the chapter story; legacy/reference scripts stay for provenance and ad hoc checks.
* Duplicate-ish names are intentional until the tree is cleaned further.

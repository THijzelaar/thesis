"""
Thesis Analysis Utilities
==========================

Self-contained utility package shared across every chapter script.
No cross-imports to ``paper/utils`` or the cleaned-version utils.
"""

from __future__ import annotations

import sys


def _configure_console_encoding() -> None:
    """Keep Windows terminals from crashing on unicode status output."""
    for stream in (sys.stdout, sys.stderr):
        try:
            if hasattr(stream, 'reconfigure'):
                stream.reconfigure(encoding='utf-8', errors='replace')
        except Exception:
            pass


_configure_console_encoding()


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
from .constants import (
    FP_NAMES,
    FP_NAMES_LIST,
    METADATA_COLUMNS,
    EXCLUDE_FEATURES_FROM_PLOTS,
    TREATED_PATIENTS,
    UNTREATED_PATIENTS,
    HEALTHY_SAMPLES,
    ALL_PATIENTS,
    TREATMENT_PAIRS,
    EXCLUDE_PATIENTS,
    RECEPTORS,
    RECEPTOR_DISPLAY_NAMES,
    DEFAULT_RECEPTOR,
    CELL_LINES,
    ALL_CELL_TYPES,
    PATIENT_CELL_TYPES,
    PATIENT_MUTATIONS,
    PATIENT_LEUKEMIA_SUBTYPES,
    ALL_MUTATIONS,
    ALL_LEUKEMIA_SUBTYPES,
    DIFFUSION_TYPES,
    DIFFUSION_TYPE_NAMES,
    DIFFUSION_TYPE_COLORS,
    PIXEL_SIZE_UM,
    NM_TO_UM,
    FRAME_RATE_HZ,
    MIN_TRACK_LENGTH,
    MIN_TRACKS_PER_ROI,
    FINGERPRINT_FILE_PATTERN,
    RAW_TRACKING_FILE_PATTERN,
    TRACK_INFO_FILE_PATTERN,
    DEPTH_PERCENTILE_EDGES,
    GRID_RESOLUTION,
    DENSITY_RADIUS,
    KDE_BANDWIDTH,
    N_KDE_HOTSPOTS,
    KDE_CONTOUR_LEVELS,
    DBSCAN_EPS,
    DBSCAN_MIN_SAMPLES,
    N_SPATIAL_CLUSTERS,
    MIN_TRACKS_PER_REGION,
    get_feature_columns,
    get_patient_mutations,
    get_patient_subtype,
    is_treated_patient,
    get_treatment_pair,
)

# ---------------------------------------------------------------------------
# Colour configuration
# ---------------------------------------------------------------------------
from .color_config import (
    PATIENT_COLORS,
    STATE_COLORS,
    STATE_COLORS_1_BASED,
    DIFFUSION_TYPE_COLORS as DT_COLORS,  # avoid name clash with constants
    get_patient_color,
    get_state_color,
    sort_patients_by_config_order,
    get_patient_colors_as_list,
    get_state_colors_as_list,
    get_patient_colormap,
    get_state_colormap,
    create_patient_cmap,
    create_state_cmap,
)

# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------
from .data_loader import (
    clear_cache,
    get_cache_status,
    detect_data_format,
    load_raw_tracking_data,
    load_tracks_as_dict,
    compute_track_centroids,
    load_fingerprint_data,
    load_fingerprints_from_folder,
    load_track_fingerprints,
    load_track_fingerprints_minimal,
    load_track_fingerprints_columns,
    load_patient_data,
    load_matched_track_fingerprint_data,
    load_all_receptors_data,
    create_roi_level_dataframe,
    aggregate_tracks_to_roi,
    load_receptor_roi_data,
    get_feature_columns_from_df,
)

# ``load_fingerprints_from_folder_parallel`` exists only in the paper data_loader
# variant.  Make it optional so the cleaned-superset loader still works.
try:
    from .data_loader import load_fingerprints_from_folder_parallel  # noqa: F401
except ImportError:
    pass

# ---------------------------------------------------------------------------
# Visualization
# ---------------------------------------------------------------------------
from .visualization import (
    setup_plot_style,
    get_cluster_colors,
    FONT_SIZES,
    DEFAULT_FIG_DPI,
    DEFAULT_SAVE_DPI,
    PROFESSIONAL_COLORS,
)

# Optional plot helpers carried over from the cleaned-version util.  They are
# wrapped in try/except because a few depend on seaborn features that are
# version-sensitive; scripts that need them fail loudly at call site.
try:
    from .visualization import (
        plot_distribution_comparison,
        plot_feature_distributions,
        plot_correlation_heatmap,
        plot_comparison_heatmap,
        plot_umap_clustering,
        plot_umap_feature,
        plot_patient_comparison,
        plot_multi_feature_patient_comparison,
        plot_spatial_tracks,
        plot_depth_analysis,
        save_all_figures,
        close_all_figures,
    )
except ImportError:
    pass

# ---------------------------------------------------------------------------
# Statistics
# ---------------------------------------------------------------------------
from .statistics import (
    compare_distributions,
    calculate_wasserstein_matrix,
    calculate_multidimensional_wasserstein,
    calculate_cohens_d,
    calculate_effect_size,
    interpret_effect_size,
    run_group_comparison,
    run_pairwise_comparisons,
    compute_correlation_matrix,
    find_significant_correlations,
    compute_feature_variability,
    rank_features_by_discriminability,
    calculate_comprehensive_statistics,
)

# ---------------------------------------------------------------------------
# Dimensionality reduction / clustering
# ---------------------------------------------------------------------------
try:
    from .dr_clustering import run_umap, run_tsne, sanitize_matrix
except Exception as _e:  # pragma: no cover - UMAP optional
    def run_umap(*args, **kwargs):
        raise ImportError("umap-learn is not installed") from _e

    def run_tsne(*args, **kwargs):
        raise ImportError("scikit-learn t-SNE import failed") from _e

    def sanitize_matrix(X):
        raise ImportError("sanitize_matrix requires numpy") from _e

# ---------------------------------------------------------------------------
# Track processing
# ---------------------------------------------------------------------------
from .track_processing import (
    split_track_by_bad_connections_array,
    split_track_by_bad_connections_df,
)

# ---------------------------------------------------------------------------
# I/O helpers
# ---------------------------------------------------------------------------
from .io_helpers import (
    ensure_dir,
    savefig_consistent,
    stem_with_suffix,
    find_first_existing,
    rasterize_figure_collections,
    enable_svg_auto_rasterization,
)

# ---------------------------------------------------------------------------
# Config / paths
# ---------------------------------------------------------------------------
from .config import (
    results_base,
    data_input,
    deepspt_models,
    cellline_results,
    leukemia_split_results,
    pleural_analysis_results,
    output_root,
    output_base,
    get_output_path,
    output_segmentation,
    output_umap,
    output_dendrograms,
    output_cellline_comp,
    output_classification,
    output_feature_importance,
    output_hmm_training,
    output_hmm_state,
    output_hmm_models_viz,
    output_hmm_validation,
    output_hmm_transitions,
    output_individual_tracks,
    output_treatment,
    output_mutation,
    output_edge_center,
    output_spatial,
    output_spatial_corr,
    output_pleural_depth,
    output_photon,
    output_pval_threshold,
    output_dataset_composition,
    output_track_examples,
    output_msd,
    output_steplength,
    output_diffusion_hist,
    output_pleural_analysis,
    reload_config,
)

# Auto-enable SVG rasterization for dense scatter plots.
enable_svg_auto_rasterization()

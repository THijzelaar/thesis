"""
Constants for Thesis Analysis Pipeline
=======================================
Superset of paper/utils/constants.py: adds EXCLUDE_PATIENTS, spatial/KDE
parameters, and extra helpers needed by chapters absent from the paper.
"""

import numpy as np

# ============================================================================
# DEEPSPT FINGERPRINT FEATURE NAMES
# ============================================================================

FP_NAMES = np.array([
    'Alpha',            # Anomalous diffusion exponent
    'D',                # Diffusion coefficient
    'extra',            # Extra parameter from MSD fitting
    'pval',             # P-value from MSD fit
    'Efficiency',       # Linearity / efficiency of motion
    'logEfficiency',    # Log of efficiency
    'FractalDim',       # Fractal dimension of trajectory
    'Gaussianity',      # Gaussianity of step distribution
    'Kurtosis',         # Kurtosis of step distribution
    'MSDratio',         # MSD scaling ratio
    'Trappedness',      # Probability of being trapped
    't0', 't1', 't2', 't3',  # HMM state distribution
    'lifetime',         # Track lifetime
    'avgSL',            # Average step length
    'avgMSD',           # Average MSD
    'AvgDP',            # Average dot product
    'corrDP',           # Correlation of dot products
    'signDP',           # Sign of dot product
    'minSL',            # Minimum step length
    'maxSL',            # Maximum step length
    'BroadnessSL',      # Broadness of step length distribution
    'CoV',              # Coefficient of variation
    'FractionSlow',     # Fraction of slow steps
    'FractionFast',     # Fraction of fast steps
    'Volume',           # Volume of trajectory
    'perc_ND',          # Percentage normal diffusion
    'perc_DM',          # Percentage directed motion
    'perc_CD',          # Percentage confined diffusion
    'perc_SD',          # Percentage subdiffusive
    'num_changepoints', # Number of changepoints
    'inst_msd_D',       # Instantaneous MSD-derived D
    'meanSequence',     # Mean sequence encoding
    'medianSequence',   # Median sequence encoding
    'maxSequence',      # Max sequence encoding
    'minSequence',      # Min sequence encoding
    'stdSequence',      # Std of sequence encoding
    'simSeq',           # Similarity sequence
    'confinement_ratio',# Confinement ratio
    'median_photon_count',  # Median photon count
])

FP_NAMES_LIST = FP_NAMES.tolist()

# Columns that are not fingerprint features (metadata).
METADATA_COLUMNS = [
    'particle', 'frame', 'x', 'y', 'z', 'source_file', 'source_path',
    'patient_id', 'roi_name', 'roi_id', 'receptor', 'dataset',
    'n_tracks', 'is_healthy', 'mutations',
]

# Features commonly excluded from classification / UMAP plots due to leakage
# or heavy technical correlation with acquisition quality.
EXCLUDE_FEATURES_FROM_PLOTS = ['pval']

# ============================================================================
# PATIENT GROUPINGS
# ============================================================================

TREATED_PATIENTS = ['3B', '4B', '9B', '10B']
UNTREATED_PATIENTS = [
    '1A', '2A', '3A', '4A', '5A', '6A', '7A', '8A',
    '9A', '10A', '11A', '12A',
]
HEALTHY_SAMPLES = ['2H', '5H', '6H', '7H']
ALL_PATIENTS = UNTREATED_PATIENTS + TREATED_PATIENTS + HEALTHY_SAMPLES

TREATMENT_PAIRS = {
    '3A': '3B', '3B': '3A',
    '4A': '4B', '4B': '4A',
    '9A': '9B', '9B': '9A',
    '10A': '10B', '10B': '10A',
}

# Patients excluded from many analyses (1A: poor data quality and outlier; 5A: outlier).
EXCLUDE_PATIENTS = ['1A', '5A']

RECEPTORS = ['FLT', 'Tala', 'TIM', 'Vada']
RECEPTOR_DISPLAY_NAMES = {
    'FLT': 'FLT3',
    'TIM': 'TIM-3',
    'Tala': 'CD123',
    'Vada': 'CD33',
}
DEFAULT_RECEPTOR = 'FLT'

# Cell lines used in comparison analyses.
CELL_LINES = ['HL60', 'JURKAT', 'KG1', 'THP1']
ALL_CELL_TYPES = CELL_LINES + ALL_PATIENTS

# Shorthand for which patients correspond to which cell population labels.
PATIENT_CELL_TYPES = {
    'HL60': 'cell_line', 'JURKAT': 'cell_line',
    'KG1': 'cell_line', 'THP1': 'cell_line',
    **{p: 'patient' for p in UNTREATED_PATIENTS + TREATED_PATIENTS},
    **{p: 'healthy' for p in HEALTHY_SAMPLES},
}

# ============================================================================
# MUTATION DATA  (anonymised for public release)
# ============================================================================

PATIENT_MUTATIONS = {
    '1A':  ['Mutation_2', 'Mutation_5', 'Mutation_10', 'Mutation_14', 'Mutation_15'],
    '2A':  ['Mutation_6', 'Mutation_10', 'Mutation_12', 'Mutation_14'],
    '3A':  ['Mutation_5', 'Mutation_9', 'Mutation_11'],
    '3B':  [],
    '4A':  ['Mutation_11', 'Mutation_1', 'Mutation_3', 'Mutation_8'],
    '4B':  [],
    '5A':  ['Mutation_1', 'Mutation_5', 'Mutation_16', 'Mutation_12', 'Mutation_13'],
    '6A':  [],
    '7A':  ['Mutation_6', 'Mutation_10', 'Mutation_12', 'Mutation_14'],
    '8A':  ['Mutation_1', 'Mutation_9', 'Mutation_14', 'Mutation_15'],
    '9A':  ['Mutation_1', 'Mutation_8', 'Mutation_5'],
    '9B':  [],
    '10A': ['Mutation_7', 'Mutation_12'],
    '10B': [],
    '11A': ['Mutation_16'],
    '12A': ['Mutation_4', 'Mutation_10', 'Mutation_12', 'Mutation_14'],
    '2H':  [], '5H':  [], '6H':  [], '7H':  [],
}

PATIENT_LEUKEMIA_SUBTYPES = {
    '1A':  'Subtype_2',  '2A':  'Subtype_5',
    '3A':  'Subtype_3',  '3B':  'Subtype_3',
    '4A':  'Subtype_2',  '4B':  'Subtype_2',
    '5A':  'Subtype_2',  '6A':  'Subtype_4',  '7A':  'Subtype_1',
    '8A':  'Subtype_2',  '9A':  'Subtype_3',
    '10A': 'Subtype_7',  '10B': 'Subtype_7',
    '11A': 'Subtype_8',  '12A': 'Subtype_6',
    '2H': 'Healthy', '5H': 'Healthy', '6H': 'Healthy', '7H': 'Healthy',
}

ALL_MUTATIONS = sorted({m for muts in PATIENT_MUTATIONS.values() for m in muts})
ALL_LEUKEMIA_SUBTYPES = sorted(set(PATIENT_LEUKEMIA_SUBTYPES.values()))

# ============================================================================
# DIFFUSION TYPE DEFINITIONS
# ============================================================================

DIFFUSION_TYPES = [0, 1, 2, 3]

DIFFUSION_TYPE_NAMES = {
    0: 'Normal Diffusion',
    1: 'Directed Motion',
    2: 'Confined Diffusion',
    3: 'Sub-diffusion',
}

DIFFUSION_TYPE_COLORS = {
    0: '#1f77b4',   # Blue   – Normal
    1: '#ff7f0e',   # Orange – Directed
    2: '#2ca02c',   # Green  – Confined
    3: '#d62728',   # Red    – Sub-diffusion
}

# ============================================================================
# PHYSICAL PARAMETERS
# ============================================================================

PIXEL_SIZE_UM = 0.117         # µm per pixel
NM_TO_UM = 1000.0             # nm -> µm
FRAME_RATE_HZ = 33.3          # Hz

# ============================================================================
# TRACK / ROI ANALYSIS PARAMETERS
# ============================================================================

MIN_TRACK_LENGTH = 3
MIN_TRACKS_PER_ROI = 5

FINGERPRINT_FILE_PATTERN = '*_all_tracks_features.csv'
RAW_TRACKING_FILE_PATTERN = '*.csv'
TRACK_INFO_FILE_PATTERN = '*_track_info.csv'

# ============================================================================
# SPATIAL ANALYSIS PARAMETERS
# ============================================================================

# Edge-vs-center classification.
DEPTH_PERCENTILE_EDGES = 0.25     # tracks in outer 25 % convex-hull band = "edge"

# KDE / hotspot detection.
GRID_RESOLUTION = 200             # pixels per axis on KDE grid
DENSITY_RADIUS = 0.5              # µm search radius for density
KDE_BANDWIDTH = 'scott'
N_KDE_HOTSPOTS = 10
KDE_CONTOUR_LEVELS = 10

# DBSCAN clustering of track positions.
DBSCAN_EPS = 0.4                  # µm
DBSCAN_MIN_SAMPLES = 5

N_SPATIAL_CLUSTERS = 8
MIN_TRACKS_PER_REGION = 20


# ============================================================================
# HELPER FUNCTIONS
# ============================================================================

def get_feature_columns(df=None):
    """Return FP_NAMES (or those present in *df*)."""
    if df is None:
        return list(FP_NAMES)
    return [c for c in FP_NAMES if c in df.columns]


def get_patient_mutations(patient_id):
    return PATIENT_MUTATIONS.get(patient_id.upper(), [])


def get_patient_subtype(patient_id):
    return PATIENT_LEUKEMIA_SUBTYPES.get(patient_id.upper(), 'Unknown')


def is_treated_patient(patient_id):
    return patient_id.upper() in TREATED_PATIENTS


def get_treatment_pair(patient_id):
    return TREATMENT_PAIRS.get(patient_id.upper())

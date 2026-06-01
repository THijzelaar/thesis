"""
Centralised Color Configuration
================================
Single source of truth for patient, HMM state and diffusion-type colours
used across every thesis figure.
"""

import matplotlib.colors as mcolors
from typing import Dict

# ============================================================================
# PATIENT COLOURS  (consistent across every figure)
# ============================================================================

PATIENT_COLORS: Dict[str, str] = {
    # Untreated AML patients
    '1A': '#ABD2A9',  # Light green
    '2A': '#E2BB60',  # Gold
    '3A': '#C2B2D6',  # Light purple
    '4A': '#F4A6A3',  # Light coral
    '5A': '#7E9FAA',  # Blue-gray
    '6A': '#9A9E7C',  # Olive
    '7A': '#A2B7E0',  # Light blue
    '8A': '#6FA6B8',  # Light steel-teal blue
    '9A': '#E29A6B',  # Light peach
    '10A': '#8FC7B8', # Light teal-mint
    '11A': '#F2C6D6', # Light rose-pink
    '12A': '#D9E07A', # Soft yellow-green

    # Treated AML patients
    '3B': '#A48FC5',  # Medium purple
    '4B': '#D98681',  # Medium coral
    '9B': '#C87A4F',  # Warm brown
    '10B': '#6FB8A4', # Medium teal

    # Pleural Samples
    '20241018_SAMPLE_3': '#D3A4CB', # Soft magenta
    '20241107_SAMPLE_1': '#88B2CC', # Soft slate blue
    '20241107_SAMPLE_2': '#C1D3A4', # Soft pale lime
    '20241118_SAMPLE_2': '#D38E8E', # Soft brick red

    # Healthy samples
    '2H': '#ffc107',
    '5H': '#2e88ff',
    '6H': '#c5c84d',
    '7H': '#4c9bff',

    # Cell lines
    'HL60':   '#2a9d8f',
    'JURKAT': '#e76f51',
    'KG1':    '#e9c46a',
    'THP1':   '#264653',
}

# ============================================================================
# HMM STATE COLOURS
# ============================================================================

STATE_COLORS: Dict[int, str] = {
    0: '#C6E0C5',  # State 0 - Light green
    1: '#FFEE9C',  # State 1 - Light yellow
    2: '#CFA7CE',  # State 2 - Light purple
    3: '#F3A6A4',  # State 3 - Light coral
}

STATE_COLORS_1_BASED: Dict[int, str] = {
    1: '#C6E0C5',
    2: '#FFEE9C',
    3: '#CFA7CE',
    4: '#F3A6A4',
}

# ============================================================================
# DIFFUSION TYPE COLOURS (matches constants.DIFFUSION_TYPE_COLORS)
# ============================================================================

DIFFUSION_TYPE_COLORS: Dict[int, str] = {
    0: '#1f77b4',   # Normal
    1: '#ff7f0e',   # Directed
    2: '#2ca02c',   # Confined
    3: '#d62728',   # Sub-diffusive
}

# ============================================================================
# ACCESSORS
# ============================================================================

def get_patient_color(patient_id: str) -> str:
    return PATIENT_COLORS.get(patient_id.upper(), '#808080')


def get_state_color(state_idx: int, one_based: bool = False) -> str:
    src = STATE_COLORS_1_BASED if one_based else STATE_COLORS
    return src.get(state_idx, '#808080')


def sort_patients_by_config_order(patient_ids):
    order = list(PATIENT_COLORS.keys())

    def _key(pid):
        pid_upper = pid.upper()
        return order.index(pid_upper) if pid_upper in order else len(order)

    return sorted(patient_ids, key=_key)


# ============================================================================
# COLOUR LISTS / COLORMAPS
# ============================================================================

def get_patient_colors_as_list(patient_ids) -> list:
    return [get_patient_color(pid) for pid in patient_ids]


def get_state_colors_as_list(n_states: int, one_based: bool = False) -> list:
    return [get_state_color(i + (1 if one_based else 0), one_based) for i in range(n_states)]


def get_state_colormap(n_states: int, one_based: bool = False) -> dict:
    """Return ``{state_idx: hex_color}`` dict (not ListedColormap).

    Mirrors ``get_patient_colormap`` shape so callers can subscript by state.
    """
    if one_based:
        return {i: get_state_color(i, one_based=True) for i in range(1, n_states + 1)}
    return {i: get_state_color(i, one_based=False) for i in range(n_states)}


def get_patient_colormap(patient_ids=None) -> dict:
    """Return ``{patient_id: hex_color}`` (dict, not ListedColormap).

    The cleaned-version utils previously returned a ListedColormap here, which
    broke call sites that did ``cmap[patient_id]``.  We return a dict so both
    ``cmap[patient_id]`` and ``ListedColormap(list(cmap.values()))`` work.
    """
    if patient_ids is None:
        patient_ids = list(PATIENT_COLORS.keys())
    return {pid: get_patient_color(pid) for pid in patient_ids}


def create_patient_cmap(patient_ids=None) -> mcolors.ListedColormap:
    """Return a proper ListedColormap (positional, no dict access)."""
    d = get_patient_colormap(patient_ids)
    return mcolors.ListedColormap(list(d.values()))


def create_state_cmap(n_states: int = 3, one_based: bool = False) -> mcolors.ListedColormap:
    colors = get_state_colors_as_list(n_states, one_based)
    return mcolors.ListedColormap(colors)

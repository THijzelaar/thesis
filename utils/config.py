"""
Configuration Management (JSON-backed)
========================================
Loads paths from ``thesis/config.json`` with environment-variable overrides.

Config file schema (see ``thesis/config.example.json``)::

    {
      "paths": {
        "results_base":              "<fingerprint CSV root (per-receptor)>",
        "data_input":                "<raw tracking CSV root>",
        "deepspt_models":            "<DeepSPT model folder>",
        "cellline_results":          "<cell-line split fingerprint root>",
        "leukemia_split_results":    "<leukemia split fingerprint root>",
        "pleural_analysis_results":  "<pleural analysis root>",
        "thesis_outputs":            "<figures output root>"
      },
      "outputs": {
        "<key>": "<subfolder name relative to thesis_outputs>"
      }
    }

Environment variables override file values (uppercase key prefixed with
``THESIS_``, e.g. ``THESIS_RESULTS_BASE``).
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from pathlib import PureWindowsPath
from typing import Dict, Optional


# ============================================================================
# DEFAULTS  (used when a key is missing from config.json AND env)
# ============================================================================

_DEFAULT_OUTPUTS = {
    'segmentation':       'Segmentation',
    'umap':               'UMAP',
    'dendrograms':        'Dendrograms',
    'cellline_comp':      'CellLine_Comparison',
    'classification':     'Classification',
    'feature_importance': 'Feature_Importance',
    'hmm_training':       'HMM_Training',
    'hmm_state_dist':     'HMM_State_Distributions',
    'hmm_models_viz':     'HMM_Models',
    'hmm_validation':     'HMM_Validation',
    'hmm_transitions':    'HMM_Transitions',
    'individual_tracks':  'Individual_Track_Examples',
    'treatment':          'Treatment_Comparison',
    'mutation':           'Mutation_Effects',
    'edge_center':        'Edge_vs_Center',
    'spatial':            'Spatial_Fingerprint',
    'spatial_corr':       'Spatial_Metrics_Correlation',
    'pleural_depth':      'Pleural_Track_Depth',
    'photon':             'Photon_Count',
    'pval_threshold':     'Pval_Threshold',
    'dataset_composition':'Dataset_Composition',
    'track_examples':     'Track_Examples',
    'msd':                'MSD_Analysis',
    'steplength':         'Step_Length',
    'diffusion_hist':     'Diffusion_Histograms',
    'pleural_analysis':   'Pleural_Analysis',
}


# ============================================================================
# CONFIG LOADER
# ============================================================================

_CONFIG_CACHE: Optional[dict] = None


def _thesis_root() -> Path:
    return Path(__file__).resolve().parent.parent


def _config_file() -> Path:
    return _thesis_root() / 'config.json'


def _load_config() -> dict:
    global _CONFIG_CACHE
    if _CONFIG_CACHE is not None:
        return _CONFIG_CACHE
    cfg_path = _config_file()
    if not cfg_path.exists():
        raise FileNotFoundError(
            f"thesis config not found: {cfg_path}\n"
            f"Copy config.example.json -> config.json and edit paths."
        )
    with open(cfg_path, 'r', encoding='utf-8') as f:
        _CONFIG_CACHE = json.load(f)
    return _CONFIG_CACHE


def reload_config() -> dict:
    """Force re-read of config.json (useful in notebooks)."""
    global _CONFIG_CACHE
    _CONFIG_CACHE = None
    return _load_config()


def _resolve(path_str: str) -> Path:
    raw = os.path.expandvars(os.path.expanduser(path_str))

    if os.name != "nt" and len(raw) >= 2 and raw[1] == ":" and raw[0].isalpha():
        windows_path = PureWindowsPath(raw)
        drive = windows_path.drive.rstrip(":").lower()
        parts = [part for part in windows_path.parts[1:] if part not in ("\\", "/")]
        p = Path("/mnt") / drive / Path(*parts)
    else:
        p = Path(raw)

    if not p.is_absolute():
        p = _thesis_root() / p
    return p.resolve()


def _get_path(key: str) -> Path:
    """Resolve a ``paths.<key>`` from env var first, then config.json."""
    env_name = f"THESIS_{key.upper()}"
    env_val = os.environ.get(env_name)
    if env_val:
        return _resolve(env_val)

    cfg = _load_config()
    paths = cfg.get('paths', {})
    if key not in paths:
        raise KeyError(
            f"Missing paths.{key!r} in {_config_file()} "
            f"(or set {env_name} environment variable)."
        )
    return _resolve(paths[key])


# ============================================================================
# INPUT PATH ACCESSORS
# ============================================================================

def results_base() -> Path:
    """Per-receptor fingerprint root (split/leukemia)."""
    return _get_path('results_base')


def data_input() -> Path:
    """Raw tracking CSV root."""
    return _get_path('data_input')

def results_base_pleural() -> Path:
    """Fingerprint root for pleural samples"""
    return _get_path('results_base_pleural')

def data_input_pleural() -> Path:
    """Raw pleural tracking root."""
    return _get_path('data_input_pleural')  

def deepspt_models() -> Path:
    """DeepSPT trained-HMM model folder."""
    return _get_path('deepspt_models')


def cellline_results() -> Path:
    """Cell-line split fingerprint root."""
    return _get_path('cellline_results')


def leukemia_split_results() -> Path:
    """leukemia split fingerprint root (== results_base in most setups)."""
    try:
        return _get_path('leukemia_split_results')
    except KeyError:
        return results_base()


def pleural_analysis_results() -> Path:
    return _get_path('pleural_analysis_results')


# ============================================================================
# OUTPUT PATH ACCESSORS
# ============================================================================

def output_root() -> Path:
    """Root folder for all thesis outputs."""
    return _get_path('thesis_outputs')


# Back-compat alias used by some scripts.
output_base = output_root


def get_output_path(key: str) -> Path:
    """Return an output subfolder path under ``output_root()``.

    *key* maps through ``cfg['outputs']`` (file overrides) and then through
    the DEFAULT_OUTPUTS table.  Unknown keys use *key* itself as subfolder name.
    """
    cfg = _load_config()
    overrides: Dict[str, str] = cfg.get('outputs', {})
    subdir = overrides.get(key) or _DEFAULT_OUTPUTS.get(key, key)
    return output_root() / subdir


# Convenience wrappers (stable names used by chapter scripts).
def output_segmentation():       return get_output_path('segmentation')
def output_umap():               return get_output_path('umap')
def output_dendrograms():        return get_output_path('dendrograms')
def output_cellline_comp():      return get_output_path('cellline_comp')
def output_classification():     return get_output_path('classification')
def output_feature_importance(): return get_output_path('feature_importance')
def output_hmm_training():       return get_output_path('hmm_training')
def output_hmm_state():          return get_output_path('hmm_state_dist')
def output_hmm_models_viz():     return get_output_path('hmm_models_viz')
def output_hmm_validation():     return get_output_path('hmm_validation')
def output_hmm_transitions():    return get_output_path('hmm_transitions')
def output_individual_tracks():  return get_output_path('individual_tracks')
def output_treatment():          return get_output_path('treatment')
def output_mutation():           return get_output_path('mutation')
def output_edge_center():        return get_output_path('edge_center')
def output_spatial():            return get_output_path('spatial')
def output_spatial_corr():       return get_output_path('spatial_corr')
def output_pleural_depth():      return get_output_path('pleural_depth')
def output_photon():             return get_output_path('photon')
def output_pval_threshold():     return get_output_path('pval_threshold')
def output_dataset_composition():return get_output_path('dataset_composition')
def output_track_examples():     return get_output_path('track_examples')
def output_msd():                return get_output_path('msd')
def output_steplength():         return get_output_path('steplength')
def output_diffusion_hist():     return get_output_path('diffusion_hist')
def output_pleural_analysis():   return get_output_path('pleural_analysis')


# ============================================================================
# CLI: verify configuration
# ============================================================================

def _print_paths():
    print("Thesis Path Configuration")
    print("=" * 60)
    print(f"Config file: {_config_file()}")
    print()
    print("Inputs:")
    for fn in (results_base, data_input, deepspt_models, cellline_results,
               leukemia_split_results, pleural_analysis_results):
        try:
            p = fn()
            exists = ' (OK)' if p.exists() else ' (MISSING)'
        except KeyError as e:
            p, exists = f"<not set: {e}>", ''
        print(f"  {fn.__name__:<28} {p}{exists}")
    print()
    print("Outputs (root):")
    try:
        print(f"  output_root                 {output_root()}")
    except KeyError as e:
        print(f"  output_root                 <not set: {e}>")


if __name__ == '__main__':
    _print_paths()

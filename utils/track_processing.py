"""
Track splitting helpers.

Used to split trajectories at bad single-step jumps (usually linker/tracking
errors visible as abnormally large displacements).
"""

from __future__ import annotations

from typing import List

import numpy as np
import pandas as pd


def split_track_by_bad_connections_array(
    track_coords: np.ndarray,
    threshold: float = 0.4,
) -> List[np.ndarray]:
    """Split an ``(N, 2|3)`` coords array at any step > *threshold* µm."""
    if len(track_coords) < 2:
        return [track_coords]

    d = np.diff(track_coords, axis=0)
    step_lengths = np.sqrt((d ** 2).sum(axis=1))
    split_indices = [i + 1 for i, step in enumerate(step_lengths) if step > threshold]
    if not split_indices:
        return [track_coords]

    sub_tracks: List[np.ndarray] = []
    start_idx = 0
    for split_idx in split_indices:
        if split_idx > start_idx:
            sub_tracks.append(track_coords[start_idx:split_idx])
        start_idx = split_idx
    if start_idx < len(track_coords):
        sub_tracks.append(track_coords[start_idx:])
    return sub_tracks


def split_track_by_bad_connections_df(
    track_data: pd.DataFrame,
    threshold: float = 0.4,
) -> List[pd.DataFrame]:
    """DataFrame version: splits rows at any step > *threshold* µm.

    Expects ``x`` and ``y`` columns in µm.
    """
    if len(track_data) < 2:
        return [track_data]

    x = track_data['x'].values
    y = track_data['y'].values
    step_lengths = np.sqrt(np.diff(x) ** 2 + np.diff(y) ** 2)
    split_indices = [i + 1 for i, step in enumerate(step_lengths) if step > threshold]
    if not split_indices:
        return [track_data]

    sub_tracks: List[pd.DataFrame] = []
    start_idx = 0
    for split_idx in split_indices:
        if split_idx > start_idx:
            sub_tracks.append(track_data.iloc[start_idx:split_idx].copy().reset_index(drop=True))
        start_idx = split_idx
    if start_idx < len(track_data):
        sub_tracks.append(track_data.iloc[start_idx:].copy().reset_index(drop=True))
    return sub_tracks

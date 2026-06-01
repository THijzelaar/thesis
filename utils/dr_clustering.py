"""
Deterministic dimensionality-reduction helpers (UMAP / t-SNE).

Guarantees NaN/Inf-safe inputs and a fixed random_state.
"""

from __future__ import annotations

from typing import Optional

import numpy as np
from sklearn.manifold import TSNE
import umap  

def sanitize_matrix(X: np.ndarray, drop_constant_cols: bool = False) -> np.ndarray:
    """Drop rows with NaN/Inf. Optionally drop constant-variance columns.
    
    Parameters:
    -----------
    X : np.ndarray
        Input matrix
    drop_constant_cols : bool
        If True, remove columns with constant values (zero variance).
        If False, keep all columns.
    
    Returns:
    --------
    np.ndarray : Cleaned matrix with rows containing NaN/Inf removed
    """
    # Use float32 to reduce memory pressure where possible.
    arr = np.asarray(X, dtype=np.float32)
    if arr.ndim != 2 or arr.shape[0] == 0:
        return arr

    # Drop rows with any NaN or Inf values
    finite_rows = np.isfinite(arr).all(axis=1)
    arr = arr[finite_rows, :]
    
    # Optionally remove constant-variance columns
    if drop_constant_cols and arr.shape[1] > 1:
        col_var = np.var(arr, axis=0)
        # Keep columns with variance > 1e-10 (strict threshold for constant detection)
        keep = col_var > 1e-10
        if keep.any() and (~keep).any():
            arr = arr[:, keep]

    # If the matrix is extremely large, try a safe downsampling to avoid
    # triggering system-wide memory errors. We pick a conservative row
    # limit (300k rows) and randomly sample if exceeded. This keeps the
    # pipeline usable on limited-memory machines; callers that require the
    # full matrix should handle this explicitly.
    max_rows = 300_000
    if arr.shape[0] > max_rows:
        import warnings
        warnings.warn(
            f"Input matrix has {arr.shape[0]} rows; downsampling to {max_rows} "
            "rows to avoid excessive memory use. For full data, run on a machine "
            "with more RAM or implement a streaming approach.",
            RuntimeWarning,
        )
        rng = np.random.default_rng(42)
        idx = rng.choice(arr.shape[0], size=max_rows, replace=False)
        arr = arr[idx]
    
    return arr


def run_umap(X: np.ndarray, random_state: int = 42, drop_constant_cols: bool = True, **kwargs) -> Optional[np.ndarray]:
    """Fit UMAP with NaN-safe inputs. Drops rows with NaN/Inf.
    
    Parameters:
    -----------
    X : np.ndarray
        Input feature matrix
    random_state : int
        Random seed
    drop_constant_cols : bool
        Whether to remove constant-variance columns (default: True)
    **kwargs : dict
        Additional UMAP parameters
        
    Returns:
    --------
    np.ndarray : 2-D UMAP embedding, or None if fitting failed
    """
    X_clean = sanitize_matrix(X, drop_constant_cols=drop_constant_cols)
    if X_clean.shape[0] == 0 or X_clean.shape[1] == 0:
        return None
    model = umap.UMAP(random_state=random_state, **kwargs)
    return model.fit_transform(X_clean)


def run_tsne(X: np.ndarray, random_state: int = 42, drop_constant_cols: bool = True, **kwargs) -> np.ndarray:
    """Fit t-SNE with NaN-safe inputs. Drops rows with NaN/Inf.
    
    Parameters:
    -----------
    X : np.ndarray
        Input feature matrix
    random_state : int
        Random seed
    drop_constant_cols : bool
        Whether to remove constant-variance columns (default: True)
    **kwargs : dict
        Additional t-SNE parameters
        
    Returns:
    --------
    np.ndarray : 2-D t-SNE embedding
    """
    X_clean = sanitize_matrix(X, drop_constant_cols=drop_constant_cols)
    model = TSNE(random_state=random_state, **kwargs)
    return model.fit_transform(X_clean)

"""
I/O and figure-saving helpers used across thesis analysis scripts.
"""

from __future__ import annotations

from functools import wraps
from pathlib import Path
from typing import Optional, Union


_SVG_PATCHED = False


def ensure_dir(path: Union[Path, str]) -> Path:
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p


def savefig_consistent(
    fig,
    out_path: Union[Path, str],
    dpi: int = 300,
    tight: bool = True,
    also_png: bool = True,
) -> None:
    """Save ``fig`` to *out_path* and (by default) a sibling PNG.

    Use this everywhere instead of ``fig.savefig`` so every figure has an
    identical look + a rasterized PNG next to the SVG for quick previews.
    """
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    kwargs = {'dpi': dpi}
    if tight:
        kwargs['bbox_inches'] = 'tight'
    fig.savefig(out, **kwargs)
    if also_png and out.suffix.lower() == '.svg':
        fig.savefig(out.with_suffix('.png'), **kwargs)


def stem_with_suffix(path: Union[Path, str], suffix: str) -> Path:
    p = Path(path)
    return p.with_name(f"{p.stem}{suffix}{p.suffix}")


def find_first_existing(*paths: Union[Path, str]) -> Optional[Path]:
    for p in paths:
        pp = Path(p)
        if pp.exists():
            return pp
    return None


def rasterize_figure_collections(fig, min_points: int = 1000) -> None:
    """Rasterize dense scatter-like collections so SVG output stays small."""
    for ax in fig.axes:
        for coll in ax.collections:
            n_points = None
            if hasattr(coll, 'get_offsets'):
                try:
                    offsets = coll.get_offsets()
                    n_points = 0 if offsets is None else len(offsets)
                except Exception:
                    n_points = None
            if n_points is None or n_points >= min_points:
                try:
                    coll.set_rasterized(True)
                except Exception:
                    pass


def enable_svg_auto_rasterization(min_points: int = 1000) -> None:
    """Monkey-patch ``Figure.savefig`` to auto-rasterize dense collections
    whenever the output format is SVG."""
    global _SVG_PATCHED
    if _SVG_PATCHED:
        return

    from matplotlib.figure import Figure
    original_savefig = Figure.savefig

    @wraps(original_savefig)
    def _patched_savefig(self, *args, **kwargs):
        fmt = kwargs.get('format')
        target = args[0] if args else kwargs.get('fname')
        suffix = Path(str(target)).suffix.lower() if target is not None else ''
        is_svg = (fmt == 'svg') or (suffix == '.svg')
        if is_svg:
            rasterize_figure_collections(self, min_points=min_points)
        return original_savefig(self, *args, **kwargs)

    Figure.savefig = _patched_savefig
    _SVG_PATCHED = True

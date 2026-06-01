#!/usr/bin/env python3
"""Compatibility wrapper for the HL60 track 139467 example.

The implementation lives in [analysis/analyze_hl60_track_139467.py](../analysis/analyze_hl60_track_139467.py).
This wrapper preserves the historical runner path used by ``run_all.py``.
"""

from __future__ import annotations

from pathlib import Path
import runpy


if __name__ == '__main__':
    target = Path(__file__).resolve().parents[2] / 'analysis' / 'analyze_hl60_track_139467.py'
    runpy.run_path(str(target), run_name='__main__')

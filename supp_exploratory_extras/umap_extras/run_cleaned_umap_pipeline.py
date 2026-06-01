"""Adapter entrypoint for cleaned UMAP analysis script."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path


def main() -> int:
    root = Path(__file__).resolve().parent.parent
    target = root / "cleaned version" / "exploratory_analysis" / "multi_level_umap.py"
    cmd = [sys.executable, str(target)]
    print("Running cleaned UMAP workflow:", " ".join(cmd))
    return subprocess.call(cmd)


if __name__ == "__main__":
    raise SystemExit(main())

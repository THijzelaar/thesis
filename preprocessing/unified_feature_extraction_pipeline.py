"""Unified preprocessing pipeline for cleaned thesis analyses.

This orchestrator replaces patch-style ad-hoc execution order by a canonical flow:
1) Optional segmentation
2) Optional track splitting
3) DeepSPT feature extraction
4) Optional confinement-ratio recomputation

The default mode is parity-safe: it only runs steps explicitly requested.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import List


@dataclass
class PipelineConfig:
    run_segmentation: bool = False
    run_track_splitting: bool = False
    run_feature_extraction: bool = True
    run_recompute_confinement: bool = False


def _run_script(script_path: Path, args: List[str] | None = None) -> int:
    cmd = [sys.executable, str(script_path)]
    if args:
        cmd.extend(args)
    print("[PIPELINE] Running:", " ".join(cmd))
    proc = subprocess.run(cmd, check=False)
    return proc.returncode


def run_pipeline(config: PipelineConfig) -> int:
    here = Path(__file__).resolve().parent

    if config.run_segmentation:
        rc = _run_script(here / "segmentation_pipeline.py")
        if rc != 0:
            return rc

    if config.run_track_splitting:
        rc = _run_script(here / "track_splitting.py")
        if rc != 0:
            return rc

    if config.run_feature_extraction:
        rc = _run_script(here / "process_deepspt_features.py")
        if rc != 0:
            return rc

    if config.run_recompute_confinement:
        # Canonical location of the legacy recomputation utility.
        # Kept as an optional post-step for backwards compatibility.
        legacy = here.parent.parent / "processing" / "add_confinement_ratio_to_existing_csvs.py"
        if legacy.exists():
            rc = _run_script(legacy)
            if rc != 0:
                return rc
        else:
            print(f"[PIPELINE] Skipping confinement recomputation. Not found: {legacy}")

    print("[PIPELINE] Completed successfully.")
    return 0


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Run unified cleaned preprocessing pipeline")
    p.add_argument("--segmentation", action="store_true", help="Run segmentation step")
    p.add_argument("--split", action="store_true", help="Run track-splitting step")
    p.add_argument("--no-features", action="store_true", help="Skip DeepSPT feature extraction")
    p.add_argument("--recompute-confinement", action="store_true", help="Run confinement-ratio recomputation")
    return p.parse_args()


def main() -> int:
    args = _parse_args()
    config = PipelineConfig(
        run_segmentation=args.segmentation,
        run_track_splitting=args.split,
        run_feature_extraction=not args.no_features,
        run_recompute_confinement=args.recompute_confinement,
    )
    return run_pipeline(config)


if __name__ == "__main__":
    raise SystemExit(main())

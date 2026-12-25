#!/usr/bin/env python
"""Extract GeoConceptNet spectral, spatial, and fused features to disk."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
for import_root in (PROJECT_ROOT, PROJECT_ROOT / "src"):
    if str(import_root) not in sys.path:
        sys.path.insert(0, str(import_root))

from geoconcept_xai.concepts.feature_extraction import run_feature_extraction


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--checkpoint",
        type=Path,
        required=True,
        help="Trained GeoConceptNet checkpoint supplied by Member 1",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PROJECT_ROOT
        / "reports"
        / "concept_discovery"
        / "geoconceptnet_features",
    )
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--cpu-threads", type=int, default=4)
    parser.add_argument("--seed", type=int, default=20261214)
    args = parser.parse_args()

    run_feature_extraction(
        checkpoint_path=args.checkpoint,
        model_config_path=PROJECT_ROOT / "configs" / "geoconceptnet.json",
        output_dir=args.output_dir,
        batch_size=args.batch_size,
        cpu_threads=args.cpu_threads,
        seed=args.seed,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python
"""Select and interpret training-only concept prototypes."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
for import_root in (PROJECT_ROOT, PROJECT_ROOT / "src"):
    if str(import_root) not in sys.path:
        sys.path.insert(0, str(import_root))

from geoconcept_xai.concepts.prototypes import run_prototype_selection


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--feature-dir",
        type=Path,
        required=True,
        help="Phase 5 feature-extraction output directory",
    )
    parser.add_argument(
        "--clustering-dir",
        type=Path,
        required=True,
        help="Phase 6 clustering output directory",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PROJECT_ROOT
        / "reports"
        / "concept_discovery"
        / "prototypes",
    )
    parser.add_argument(
        "--representation",
        choices=[
            "fused",
            "spectral_embeddings",
            "aligned_spatial_tokens",
            "spatial_features",
            "spectral_features",
            "transformer_features",
            "band_attention",
            "spatial_attention",
        ],
        default="fused",
    )
    parser.add_argument("--prototype-count", type=int, default=5)
    args = parser.parse_args()

    run_prototype_selection(
        feature_dir=args.feature_dir,
        clustering_dir=args.clustering_dir,
        output_dir=args.output_dir,
        representation=args.representation,
        prototype_count=args.prototype_count,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

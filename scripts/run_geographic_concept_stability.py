#!/usr/bin/env python
"""Analyze concept stability across seeds and verified spatial groups."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
for import_root in (PROJECT_ROOT, PROJECT_ROOT / "src"):
    if str(import_root) not in sys.path:
        sys.path.insert(0, str(import_root))

from geoconcept_xai.concepts.geographic_stability import run_geographic_stability


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--feature-dir",
        type=Path,
        required=True,
        help="Verified Phase 5 feature output directory",
    )
    parser.add_argument(
        "--clustering-dir",
        type=Path,
        required=True,
        help="Selected Phase 6 K-Means artifact directory",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PROJECT_ROOT
        / "reports"
        / "concept_discovery"
        / "geographic_stability",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=PROJECT_ROOT / "configs" / "geographic_concept_stability.json",
    )
    parser.add_argument(
        "--representation",
        default="fused",
        help="Feature representation; must match Phase 6 clustering metadata",
    )
    args = parser.parse_args()

    report = run_geographic_stability(
        feature_dir=args.feature_dir,
        clustering_dir=args.clustering_dir,
        output_dir=args.output_dir,
        config_path=args.config,
        representation=args.representation,
    )
    print(
        f"Mean seed ARI: "
        f"{report['random_seed_stability']['pairwise_common_sample_metrics']['mean_adjusted_rand_index']:.4f}"
    )
    print(
        f"Mean spatial-resample ARI: "
        f"{report['spatial_group_resampling']['pairwise_common_sample_metrics']['mean_adjusted_rand_index']:.4f}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

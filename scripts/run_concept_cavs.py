#!/usr/bin/env python
"""Fit training-only concept activation vectors and score GeoConceptNet gradients."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
for import_root in (PROJECT_ROOT, PROJECT_ROOT / "src"):
    if str(import_root) not in sys.path:
        sys.path.insert(0, str(import_root))

from geoconcept_xai.concepts.cav import run_cav_analysis


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--feature-dir",
        type=Path,
        required=True,
        help="Strictly validated Phase 5 feature-extraction output directory",
    )
    parser.add_argument(
        "--clustering-dir",
        type=Path,
        required=True,
        help="Phase 6 K-Means clustering output directory",
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        required=True,
        help="Member 1's verified trained GeoConceptNet checkpoint",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=PROJECT_ROOT / "configs" / "concept_cav.json",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PROJECT_ROOT / "reports" / "concept_discovery" / "cavs",
    )
    args = parser.parse_args()
    report = run_cav_analysis(
        feature_dir=args.feature_dir,
        clustering_dir=args.clustering_dir,
        checkpoint_path=args.checkpoint,
        output_dir=args.output_dir,
        config_path=args.config,
    )
    print(
        f"CAV analysis status: {report['status']}; "
        f"report: {args.output_dir.resolve() / 'cav_report.json'}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

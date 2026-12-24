#!/usr/bin/env python
"""Verify trained-checkpoint and concept-discovery integration readiness."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
for import_root in (PROJECT_ROOT, PROJECT_ROOT / "src"):
    if str(import_root) not in sys.path:
        sys.path.insert(0, str(import_root))

from geoconcept_xai.concepts.integration import (
    verify_checkpoint_readiness,
    verify_phase_artifact_contract,
)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--checkpoint",
        type=Path,
        help="Member 1 trained GeoConceptNet best_checkpoint.pt",
    )
    parser.add_argument(
        "--feature-dir",
        type=Path,
        default=PROJECT_ROOT
        / "reports"
        / "concept_discovery"
        / "geoconceptnet_features",
    )
    parser.add_argument(
        "--clustering-dir",
        type=Path,
        default=PROJECT_ROOT
        / "reports"
        / "concept_discovery"
        / "kmeans",
    )
    parser.add_argument(
        "--prototype-dir",
        type=Path,
        default=PROJECT_ROOT
        / "reports"
        / "concept_discovery"
        / "prototypes",
    )
    args = parser.parse_args()

    report: dict[str, object] = {
        "real_experiment_artifacts": verify_phase_artifact_contract(
            args.feature_dir,
            args.clustering_dir,
            args.prototype_dir,
        )
    }
    if args.checkpoint is not None:
        report["checkpoint"] = verify_checkpoint_readiness(
            args.checkpoint,
            PROJECT_ROOT / "configs" / "geoconceptnet.json",
            require_training_metadata=True,
        )
    else:
        report["checkpoint"] = {
            "ready": False,
            "reason": "No trained checkpoint was supplied.",
        }

    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python
"""Run deterministic training-only K-Means concept clustering."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
for import_root in (PROJECT_ROOT, PROJECT_ROOT / "src"):
    if str(import_root) not in sys.path:
        sys.path.insert(0, str(import_root))

from geoconcept_xai.concepts.clustering import run_clustering


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--feature-dir",
        type=Path,
        required=True,
        help="Phase 5 feature-extraction output directory",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PROJECT_ROOT
        / "reports"
        / "concept_discovery"
        / "kmeans",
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
    parser.add_argument(
        "--cluster-counts",
        type=int,
        nargs="+",
        default=[4, 6, 8, 10, 12, 16],
    )
    parser.add_argument(
        "--pca-components",
        type=int,
        nargs="+",
        default=[32, 48, 64],
    )
    parser.add_argument(
        "--stability-seeds",
        type=int,
        nargs="+",
        default=[20261214, 20261215, 20261216],
    )
    parser.add_argument("--seed", type=int, default=20261214)
    parser.add_argument("--n-init", type=int, default=20)
    parser.add_argument("--max-iter", type=int, default=300)
    parser.add_argument("--metric-sample-size", type=int, default=5000)
    args = parser.parse_args()

    run_clustering(
        feature_dir=args.feature_dir,
        output_dir=args.output_dir,
        representation=args.representation,
        cluster_counts=args.cluster_counts,
        pca_components=args.pca_components,
        stability_seeds=args.stability_seeds,
        seed=args.seed,
        n_init=args.n_init,
        max_iter=args.max_iter,
        metric_sample_size=args.metric_sample_size,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

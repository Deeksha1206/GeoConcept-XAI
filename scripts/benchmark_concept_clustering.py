#!/usr/bin/env python
"""Synthetic CPU benchmark for concept clustering."""

from __future__ import annotations

import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
for import_root in (PROJECT_ROOT, PROJECT_ROOT / "src"):
    if str(import_root) not in sys.path:
        sys.path.insert(0, str(import_root))

import numpy as np

from geoconcept_xai.concepts.clustering import (
    ConceptGMM,
    ConceptHDBSCAN,
    ConceptKMeans,
    validate_features,
)


def main() -> int:
    rng = np.random.default_rng(20261214)
    large_features = rng.normal(
        size=(18796, 64),
    ).astype(np.float32)
    start = time.perf_counter()
    validate_features(large_features, "benchmark_training_features")
    validation_elapsed = time.perf_counter() - start
    print(
        "Training-degeneracy validation: "
        f"18796x64 float32, measured={validation_elapsed:.4f}s"
    )
    print(
        "Memory estimate: "
        f"{large_features.nbytes / 1024 / 1024:.2f} MiB for one float32 array"
    )

    rng = np.random.default_rng(20261214)
    samples = []
    for center in (-3.0, 0.0, 3.0):
        samples.append(
            np.column_stack(
                (
                    rng.normal(center, 0.35, 300),
                    rng.normal(-center / 2, 0.35, 300),
                    rng.normal(center / 3, 0.35, 300),
                )
            )
        )
    features = np.vstack(samples).astype(np.float32)

    for k in (3, 6):
        model = ConceptKMeans(
            k=k,
            pca_components=3,
            seed=20261214,
            n_init=10,
            sample_metric_size=500,
        )
        start = time.perf_counter()
        fitted = model.fit(features)
        elapsed = time.perf_counter() - start
        labels, confidence = model.predict(features[:50])
        print(f"k={k}: elapsed={elapsed:.3f}s")
        print(f"k={k}: silhouette={fitted['metrics']['silhouette']:.4f}")
        print(f"k={k}: assignments={labels.shape[0]}, confidence finite={np.isfinite(confidence).all()}")
    gmm = ConceptGMM(
        k=3,
        pca_components=3,
        seed=20261214,
        covariance_type="full",
        n_init=5,
    )
    start = time.perf_counter()
    gmm_fitted = gmm.fit(features)
    gmm_elapsed = time.perf_counter() - start
    gmm_labels, gmm_confidence = gmm.predict(features[:50])
    print(
        f"GMM: elapsed={gmm_elapsed:.3f}s, bic={gmm_fitted['metrics']['bic']:.1f}, "
        f"assignments={gmm_labels.shape[0]}, confidence finite="
        f"{np.isfinite(gmm_confidence).all()}"
    )
    hdbscan = ConceptHDBSCAN(
        pca_components=3,
        seed=20261214,
        min_cluster_size=30,
    )
    start = time.perf_counter()
    hdbscan_fitted = hdbscan.fit(features)
    hdbscan_elapsed = time.perf_counter() - start
    hdbscan_labels, hdbscan_confidence = hdbscan.predict(features[:50])
    print(
        f"HDBSCAN: elapsed={hdbscan_elapsed:.3f}s, "
        f"clusters={hdbscan_fitted['metrics']['cluster_count']}, "
        f"noise_rate={hdbscan_fitted['metrics']['noise_rate']:.4f}, "
        f"assignments={hdbscan_labels.shape[0]}, confidence finite="
        f"{np.isfinite(hdbscan_confidence).all()}"
    )
    print("Synthetic benchmark only; not learned research evidence.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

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

from geoconcept_xai.concepts.clustering import ConceptKMeans


def main() -> int:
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
    print("Synthetic benchmark only; not learned research evidence.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

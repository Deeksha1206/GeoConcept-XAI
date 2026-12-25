#!/usr/bin/env python
"""Synthetic benchmark for concept prototype ranking and visualization helpers."""

from __future__ import annotations

import sys
import time
import tempfile
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
for import_root in (PROJECT_ROOT, PROJECT_ROOT / "src"):
    if str(import_root) not in sys.path:
        sys.path.insert(0, str(import_root))

import numpy as np

from geoconcept_xai.concepts.prototypes import (
    data_spatial_variance_map,
    percentiles_to_rgb,
    rank_prototypes,
)


def main() -> int:
    rng = np.random.default_rng(20261214)
    projected = np.vstack(
        (
            rng.normal(-3.0, 0.2, (100, 3)),
            rng.normal(3.0, 0.2, (100, 3)),
        )
    )
    labels = np.repeat([0, 1], 100)
    metadata = [
        {
            "feature_row_index": str(index),
            "relative_tiff_path": f"class/{index}.tif",
            "class_label": "synthetic",
            "split_name": "train",
            "source_sha256": "a" * 64,
            "component_id": f"cmp_{index}",
        }
        for index in range(200)
    ]
    center = np.array([[-3.0, 0.0, 0.0], [3.0, 0.0, 0.0]])

    start = time.perf_counter()
    prototypes = rank_prototypes(
        projected,
        center,
        labels,
        metadata,
        cluster_id=0,
        count=5,
    )
    elapsed = time.perf_counter() - start
    synthetic_pixels = rng.integers(
        0,
        3000,
        size=(13, 64, 64),
        dtype=np.uint16,
    )
    rgb = percentiles_to_rgb(synthetic_pixels)
    spatial = data_spatial_variance_map(synthetic_pixels)
    print(f"Ranked prototypes: {len(prototypes)}")
    print(f"Elapsed: {elapsed:.6f}s")
    print(f"RGB shape: {rgb.shape}, finite={np.isfinite(rgb).all()}")
    print(f"Spatial map shape: {spatial.shape}, finite={np.isfinite(spatial).all()}")
    print("Synthetic benchmark only; not learned research evidence.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

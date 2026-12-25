#!/usr/bin/env python
"""Small CPU benchmark for GeoConceptNet feature extraction interfaces."""

from __future__ import annotations

import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
for import_root in (PROJECT_ROOT, PROJECT_ROOT / "src"):
    if str(import_root) not in sys.path:
        sys.path.insert(0, str(import_root))

import torch

from geoconcept_xai.concepts.feature_extraction import (
    extract_representations,
    index_manifest_rows,
)
from geoconcept_xai.models.geoconceptnet import (
    GeoConceptNet,
    GeoConceptNetConfig,
)
from scripts import preprocess_eurosat


def main() -> int:
    torch.set_num_threads(4)
    torch.manual_seed(20261214)
    model = GeoConceptNet(
        GeoConceptNetConfig(
            input_channels=13,
            num_classes=10,
            embedding_dim=64,
            attention_heads=4,
            transformer_depth=2,
            dropout=0.1,
            spectral_channels=16,
            spatial_widths=(16, 32, 64, 96),
        )
    ).cpu().eval()

    rows, _, _, _ = preprocess_eurosat.load_verified_manifest()
    normalization = __import__("json").loads(
        preprocess_eurosat.OUTPUT_PATH.read_text(encoding="utf-8-sig")
    )
    index_start = time.perf_counter()
    rows_by_split = index_manifest_rows(rows)
    index_elapsed = time.perf_counter() - index_start
    train_rows = rows_by_split["train"]
    print(
        "Manifest split indexing: "
        f"27000 rows, measured={index_elapsed:.4f}s"
    )
    real_images_np, _, real_paths = next(
        preprocess_eurosat.iter_normalized_batches(
            train_rows,
            "train",
            normalization,
            batch_size=8,
        )
    )
    real_images = torch.from_numpy(real_images_np)
    print(
        f"Real preprocessed batch: {len(real_paths)} samples "
        f"from data/raw/eurosat_ms/EuroSAT_MS",
    )

    for batch_size in (1, 2, 8):
        inputs = real_images[:batch_size]
        warmup_start = time.perf_counter()
        extract_representations(model, inputs)
        warmup_elapsed = time.perf_counter() - warmup_start

        timings = []
        for _ in range(3):
            start = time.perf_counter()
            extract_representations(model, inputs)
            timings.append(time.perf_counter() - start)
        average = sum(timings) / len(timings)
        throughput = batch_size / average

        print(f"Batch size: {batch_size}")
        print(f"Warm-up: {warmup_elapsed:.3f}s")
        print(f"Measured: {[round(value, 3) for value in timings]}")
        print(f"Average: {average:.3f}s")
        print(f"Throughput: {throughput:.2f} samples/s")
        print(f"Projected 27,000-sample time: {27000 / throughput:.1f}s")

    print("Benchmark uses real preprocessed EuroSAT-MS samples and an untrained synthetic model.")
    print("It is only an interface/CPU feasibility benchmark, not learned-feature evidence.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

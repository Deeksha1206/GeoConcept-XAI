
from pathlib import Path
import sys

import numpy as np

# Add project root to Python path
PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.preprocess_eurosat import (
    load_verified_manifest,
    iter_normalized_batches,
    read_tiff_pixels,
)

# Original dataset location
DATASET_ROOT = PROJECT_ROOT / "data" / "raw" / "eurosat_ms" / "EuroSAT_MS"


def load_xai_batches(split_name="test", batch_size=1):
    """
    Load normalized EuroSAT-MS batches using the existing
    manifest, geographic split and normalization statistics.
    """

    rows, metadata, manifest_hash, split_hash = load_verified_manifest()

    # Read the existing normalization configuration
    from scripts.preprocess_eurosat import OUTPUT_PATH
    import json

    config = json.loads(OUTPUT_PATH.read_text(encoding="utf-8"))

    def sample_reader(row):
        prefix = "data/raw/eurosat_ms/EuroSAT_MS/"
        relative_path = row["relative_tiff_path"]

        if not relative_path.startswith(prefix):
            raise ValueError(f"Unexpected dataset path: {relative_path}")

        image_path = DATASET_ROOT / relative_path[len(prefix):]

        return read_tiff_pixels(
            image_path,
            row["source_sha256"],
        )

    yield from iter_normalized_batches(
        rows=rows,
        split_name=split_name,
        config=config,
        batch_size=batch_size,
        sample_reader=sample_reader,
    )

#!/usr/bin/env python
"""Fit train-only EuroSAT-MS normalization and stream normalized batches."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import sys
import tempfile
from collections import Counter, defaultdict
from pathlib import Path, PurePosixPath
from typing import Any, Callable, Iterator

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.verify_eurosat_split import (
    ARCHIVE_MD5,
    EXPECTED_CLASSES,
    EXPECTED_SPLIT_COUNTS,
    PROJECT_ROOT,
    SPLIT_NAMES,
    _read_tiff_tags,
)


OUTPUT_PATH = PROJECT_ROOT / "data" / "processed" / "preprocessing" / "normalization.json"
EXPECTED_TIFF_COUNT = sum(EXPECTED_SPLIT_COUNTS)
DEFAULT_BATCH_SIZE = 32
PREPROCESSING_VERSION = 1
BAND_ORDER = (
    "B01",
    "B02",
    "B03",
    "B04",
    "B05",
    "B06",
    "B07",
    "B08",
    "B8A",
    "B09",
    "B10",
    "B11",
    "B12",
)
REQUIRED_MANIFEST_FIELDS = {
    "relative_tiff_path",
    "class_label",
    "split_name",
    "component_id",
    "raster_width",
    "raster_height",
    "band_count",
    "source_sha256",
}


def fail(message: str) -> None:
    raise RuntimeError(message)


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def validate_manifest_rows(
    rows: list[dict[str, str]],
    *,
    expected_count: int | None = EXPECTED_TIFF_COUNT,
    class_names: tuple[str, ...] = EXPECTED_CLASSES,
) -> dict[str, Any]:
    if not rows:
        fail("Split manifest is empty")
    if not REQUIRED_MANIFEST_FIELDS.issubset(rows[0]):
        fail(
            "Split manifest is missing fields: "
            f"{sorted(REQUIRED_MANIFEST_FIELDS.difference(rows[0]))}"
        )

    paths: set[str] = set()
    counts: Counter[str] = Counter()
    per_class: dict[str, Counter[str]] = defaultdict(Counter)
    component_splits: dict[str, set[str]] = defaultdict(set)
    expected_classes = set(class_names)
    for row in rows:
        relative = PurePosixPath(row["relative_tiff_path"])
        if relative.is_absolute() or ".." in relative.parts:
            fail(f"Unsafe manifest path: {row['relative_tiff_path']}")
        if row["relative_tiff_path"] in paths:
            fail(f"Duplicate manifest path: {row['relative_tiff_path']}")
        paths.add(row["relative_tiff_path"])

        split_name = row["split_name"]
        class_label = row["class_label"]
        if split_name not in SPLIT_NAMES:
            fail(f"Unexpected split name {split_name!r}")
        if class_label not in expected_classes:
            fail(f"Unexpected class label {class_label!r}")
        if (
            row["raster_width"] != "64"
            or row["raster_height"] != "64"
            or row["band_count"] != "13"
        ):
            fail(f"Unexpected raster shape in manifest: {row['relative_tiff_path']}")
        source_hash = row["source_sha256"]
        if len(source_hash) != 64 or any(
            character not in "0123456789abcdef" for character in source_hash.lower()
        ):
            fail(f"Invalid source SHA-256: {row['relative_tiff_path']}")

        counts[split_name] += 1
        per_class[split_name][class_label] += 1
        component_splits[row["component_id"]].add(split_name)

    if expected_count is not None and len(rows) != expected_count:
        fail(f"Expected {expected_count} manifest rows, found {len(rows)}")
    if set(counts) != set(SPLIT_NAMES):
        fail(f"Manifest must contain all splits: {dict(counts)}")
    divided = [
        component for component, splits in component_splits.items() if len(splits) != 1
    ]
    if divided:
        fail(f"Components divided across splits: {divided[:5]}")
    if any(set(per_class[name]) != expected_classes for name in SPLIT_NAMES):
        fail("Every split must contain every expected class")

    return {
        "sample_count": len(rows),
        "split_counts": {name: counts[name] for name in SPLIT_NAMES},
        "per_class_counts": {
            name: {label: per_class[name][label] for label in class_names}
            for name in SPLIT_NAMES
        },
        "component_count": len(component_splits),
        "component_split_errors": 0,
    }


def load_verified_manifest(
    project_root: Path = PROJECT_ROOT,
) -> tuple[list[dict[str, str]], dict[str, Any], str, str]:
    manifest_path = project_root / "data" / "processed" / "splits" / "split_manifest.csv"
    metadata_path = project_root / "data" / "processed" / "splits" / "split_metadata.json"
    if not manifest_path.is_file() or not metadata_path.is_file():
        fail("Approved split manifest and metadata must exist before preprocessing")

    manifest_bytes = manifest_path.read_bytes()
    metadata_bytes = metadata_path.read_bytes()
    manifest_digest = sha256_bytes(manifest_bytes)
    metadata_digest = sha256_bytes(metadata_bytes)
    metadata = json.loads(metadata_bytes.decode("utf-8"))
    split_metadata = metadata.get("split", {})
    if split_metadata.get("manifest_sha256") != manifest_digest:
        fail("Split manifest SHA-256 does not match split_metadata.json")
    if metadata.get("dataset", {}).get("tiff_count") != EXPECTED_TIFF_COUNT:
        fail("Split metadata reports an unexpected source TIFF count")
    if metadata.get("dataset", {}).get("archive_md5_verified") != ARCHIVE_MD5:
        fail("Split metadata does not contain the verified official archive checksum")
    if split_metadata.get("designation") != "spatially_separated_sample_level":
        fail("Unexpected split designation")
    if split_metadata.get("verification", {}).get("pass") is not True:
        fail("The approved split metadata does not contain a passing verification")

    with manifest_path.open(encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        rows = list(reader)
    summary = validate_manifest_rows(rows)
    if summary["split_counts"] != {
        name: split_metadata["split_counts"][name] for name in SPLIT_NAMES
    }:
        fail("Manifest split counts differ from the approved split metadata")
    if summary["per_class_counts"] != split_metadata["per_class_counts"]:
        fail("Manifest per-class counts differ from the approved split metadata")

    dataset_root = project_root / "data" / "raw" / "eurosat_ms" / "EuroSAT_MS"
    if not dataset_root.is_dir():
        fail(f"Dataset directory not found: {dataset_root}")
    expected_dataset_paths: set[str] = set()
    dataset_prefix = dataset_root.relative_to(project_root).as_posix() + "/"
    for row in rows:
        relative = row["relative_tiff_path"]
        if not relative.startswith(dataset_prefix):
            fail(f"Manifest path is outside the expected dataset: {relative}")
        expected_dataset_paths.add(relative[len(dataset_prefix) :])
    actual_files = [
        path for path in dataset_root.rglob("*") if path.is_file()
    ]
    unexpected_types = [path for path in actual_files if path.suffix.lower() != ".tif"]
    actual_dataset_paths = {
        path.relative_to(dataset_root).as_posix()
        for path in actual_files
        if path.suffix.lower() == ".tif"
    }
    if unexpected_types:
        fail(f"Unexpected non-TIFF files under dataset root: {unexpected_types[:5]}")
    if actual_dataset_paths != expected_dataset_paths:
        missing = sorted(expected_dataset_paths - actual_dataset_paths)
        unexpected = sorted(actual_dataset_paths - expected_dataset_paths)
        fail(
            "Dataset file inventory differs from the split manifest; "
            f"missing={missing[:5]}, unexpected={unexpected[:5]}"
        )
    return rows, metadata, manifest_digest, metadata_digest


def read_tiff_pixels(path: Path, expected_sha256: str) -> np.ndarray:
    """Read the audited classic-TIFF, uncompressed, pixel-interleaved uint16 layout."""
    data = path.read_bytes()
    actual_sha256 = sha256_bytes(data)
    if actual_sha256 != expected_sha256:
        fail(f"Source TIFF SHA-256 changed: {path}")
    if len(data) < 8 or data[:2] not in (b"II", b"MM"):
        fail(f"Invalid TIFF header: {path}")
    endian = "<" if data[:2] == b"II" else ">"
    if int.from_bytes(data[2:4], byteorder="little" if endian == "<" else "big") != 42:
        fail(f"Unsupported TIFF format (expected classic TIFF): {path}")

    tags = _read_tiff_tags(path)

    def scalar(tag: int, default: int | None = None) -> int | None:
        value = tags.get(tag, default)
        if isinstance(value, list):
            return value[0] if value else default
        return value

    width, height, samples = scalar(256), scalar(257), scalar(277)
    if (width, height, samples) != (64, 64, 13):
        fail(f"Unexpected TIFF dimensions or band count in {path}")
    if tags.get(258) != [16] * 13:
        fail(f"Expected thirteen unsigned 16-bit channels in {path}")
    if scalar(259) != 1 or scalar(284, 1) != 1:
        fail(f"Expected uncompressed, pixel-interleaved TIFF data in {path}")
    if tags.get(339, [1] * 13) != [1] * 13:
        fail(f"Expected unsigned integer samples in {path}")
    if 42113 in tags:
        fail(f"Unexpected explicit NoData tag in {path}")

    offsets, byte_counts = tags.get(273), tags.get(279)
    rows_per_strip = scalar(278)
    if (
        not isinstance(offsets, list)
        or not isinstance(byte_counts, list)
        or len(offsets) != len(byte_counts)
        or not offsets
        or rows_per_strip is None
        or rows_per_strip <= 0
    ):
        fail(f"Invalid TIFF strip metadata in {path}")

    result = np.empty((13, 64, 64), dtype=np.uint16)
    row_start = 0
    byte_order = "little" if endian == "<" else "big"
    for offset, byte_count in zip(offsets, byte_counts):
        rows_here = min(rows_per_strip, 64 - row_start)
        expected_count = rows_here * 64 * 13
        expected_bytes = expected_count * 2
        if byte_count != expected_bytes or offset + byte_count > len(data):
            fail(f"Invalid TIFF strip size or offset in {path}")
        strip = np.frombuffer(
            data,
            dtype=np.dtype(endian + "u2"),
            count=expected_count,
            offset=offset,
        )
        strip = strip.reshape(rows_here, 64, 13).transpose(2, 0, 1)
        result[:, row_start : row_start + rows_here] = strip
        row_start += rows_here
    if row_start != 64:
        fail(f"TIFF strips do not cover all raster rows in {path}")
    return result


def compute_training_statistics(
    rows: list[dict[str, str]],
    sample_reader: Callable[[dict[str, str]], np.ndarray],
) -> dict[str, Any]:
    training_rows = [row for row in rows if row["split_name"] == "train"]
    if not training_rows:
        fail("No training samples available to fit normalization")

    pixel_count = 0
    minimum = np.full(13, np.iinfo(np.uint16).max, dtype=np.uint64)
    maximum = np.zeros(13, dtype=np.uint64)
    zero_count = np.zeros(13, dtype=np.uint64)
    nonfinite_count = np.zeros(13, dtype=np.uint64)
    negative_count = np.zeros(13, dtype=np.uint64)
    sums = np.zeros(13, dtype=np.float64)
    sums_of_squares = np.zeros(13, dtype=np.float64)

    for row in rows:
        pixels = sample_reader(row)
        if pixels.shape != (13, 64, 64) or pixels.dtype != np.uint16:
            fail(f"Unexpected pixel array for {row['relative_tiff_path']}")
        if row["split_name"] != "train":
            continue
        pixel_count += pixels.shape[1] * pixels.shape[2]
        minimum = np.minimum(minimum, pixels.min(axis=(1, 2)))
        maximum = np.maximum(maximum, pixels.max(axis=(1, 2)))
        zero_count += np.count_nonzero(pixels == 0, axis=(1, 2)).astype(np.uint64)
        as_float = pixels.astype(np.float64)
        nonfinite_count += np.count_nonzero(
            ~np.isfinite(as_float), axis=(1, 2)
        ).astype(np.uint64)
        negative_count += np.count_nonzero(as_float < 0, axis=(1, 2)).astype(
            np.uint64
        )
        sums += as_float.sum(axis=(1, 2))
        sums_of_squares += np.square(as_float).sum(axis=(1, 2))

    means = sums / pixel_count
    variances = np.maximum(0.0, sums_of_squares / pixel_count - np.square(means))
    standard_deviations = np.sqrt(variances)
    if not np.all(np.isfinite(standard_deviations)) or np.any(standard_deviations <= 0):
        fail("Training data has a non-finite or zero per-band standard deviation")

    bands = []
    for index, band_id in enumerate(BAND_ORDER):
        bands.append(
            {
                "index_1_based": index + 1,
                "sentinel_2_band_id": band_id,
                "minimum": int(minimum[index]),
                "maximum": int(maximum[index]),
                "zero_count": int(zero_count[index]),
                "mean": float(means[index]),
                "population_std": float(standard_deviations[index]),
                "nonfinite_count": int(nonfinite_count[index]),
                "negative_count": int(negative_count[index]),
            }
        )
    return {
        "fit_split": "train",
        "fit_sample_count": len(training_rows),
        "fit_pixel_count_per_band": pixel_count,
        "fit_method": "per-band global z-score over training pixels; population standard deviation (ddof=0)",
        "zero_handling": (
            "Retain zero-valued samples as data. The TIFFs contain no explicit "
            "NoData tag or mask, so zero is not treated as NoData."
        ),
        "bands": bands,
    }


def build_preprocessing_config(
    rows: list[dict[str, str]],
    dataset_metadata: dict[str, Any],
    manifest_sha256: str,
    split_metadata_sha256: str,
    sample_reader: Callable[[dict[str, str]], np.ndarray],
    script_sha256: str,
) -> dict[str, Any]:
    summary = validate_manifest_rows(rows)
    training_statistics = compute_training_statistics(rows, sample_reader)
    return {
        "preprocessing_version": PREPROCESSING_VERSION,
        "dataset": {
            "name": dataset_metadata["dataset"]["name"],
            "source": dataset_metadata["dataset"]["source"],
            "version": dataset_metadata["dataset"]["version"],
            "archive_md5": dataset_metadata["dataset"]["archive_md5_verified"],
            "dataset_content_inventory_sha256": dataset_metadata["dataset"][
                "dataset_content_inventory_sha256"
            ],
            "manifest_sha256": manifest_sha256,
            "split_metadata_sha256": split_metadata_sha256,
            "source_tiff_count": summary["sample_count"],
            "split_counts": summary["split_counts"],
            "per_class_counts": summary["per_class_counts"],
            "split_designation": dataset_metadata["split"]["designation"],
        },
        "input": {
            "raster_height": 64,
            "raster_width": 64,
            "channel_count": 13,
            "array_layout": "NCHW batches; channel-first (13, 64, 64) per sample",
            "source_dtype": "uint16",
            "channel_order": list(BAND_ORDER),
            "channel_order_evidence": (
                "The TIFFs do not embed per-band descriptions. This channel mapping "
                "uses the ordered Sentinel-2 MSI band sequence described by the "
                "EuroSAT paper; the official EuroSAT README independently documents "
                "RGB extraction as TIFF bands 4, 3, 2. See the references below."
            ),
            "label_encoding": {
                "target": "class_label",
                "classes_in_index_order": list(EXPECTED_CLASSES),
            },
        },
        "normalization": {
            "method": training_statistics["fit_method"],
            "formula": "(value - training_mean[channel]) / training_population_std[channel]",
            "output_dtype": "float32",
            "fit_split": training_statistics["fit_split"],
            "fit_sample_count": training_statistics["fit_sample_count"],
            "fit_pixel_count_per_band": training_statistics["fit_pixel_count_per_band"],
            "fit_statistics": training_statistics["bands"],
            "zero_handling": training_statistics["zero_handling"],
            "nodata_handling": (
                "No explicit TIFF NoData tags or masks were found. No value is "
                "excluded from fitting as NoData."
            ),
            "scale_assumption": (
                "No fixed reflectance scale factor is assumed. The Zenodo record "
                "describes EuroSAT_MS as retaining the original value range."
            ),
            "validation_test_policy": (
                "Validation and test TIFFs are read only to verify source hashes and "
                "raster layout during fitting; they do not contribute to fit "
                "statistics or normalization choices."
            ),
        },
        "streaming": {
            "persistent_processed_arrays": False,
            "batch_size_default": DEFAULT_BATCH_SIZE,
            "batch_array_layout": "NCHW",
            "batch_output_dtype": "float32",
            "default_batch_output_bytes": DEFAULT_BATCH_SIZE * 13 * 64 * 64 * 4,
            "policy": (
                "Read TIFFs on demand in manifest order, normalize in memory, and "
                "yield batches. Original TIFFs and the split manifest are unchanged."
            ),
        },
        "verification": {
            "manifest_rows_and_source_path_inventory_checked": True,
            "component_split_errors": summary["component_split_errors"],
            "all_source_tiff_sha256_checked_during_fit": True,
            "train_only_fit": True,
        },
        "provenance": {
            "python": sys.version.split()[0],
            "numpy": np.__version__,
            "split_generation_pyproj": dataset_metadata["software"]["pyproj"],
            "split_generation_shapely": dataset_metadata["software"]["shapely"],
            "preprocessing_script_sha256": script_sha256,
            "references": [
                "https://zenodo.org/records/7711810",
                "https://github.com/phelber/eurosat/blob/master/README.md",
                "https://arxiv.org/abs/1709.00029",
            ],
            "limitations": [
                "Band identities are not embedded in TIFF descriptions; the channel mapping is based on the public EuroSAT/Sentinel-2 source convention.",
                "This split is spatially separated at sample level, not source-scene-independent or a contiguous unseen-region holdout.",
            ],
        },
    }


def iter_normalized_batches(
    rows: list[dict[str, str]],
    split_name: str,
    config: dict[str, Any],
    batch_size: int = DEFAULT_BATCH_SIZE,
    sample_reader: Callable[[dict[str, str]], np.ndarray] | None = None,
) -> Iterator[tuple[np.ndarray, np.ndarray, list[str]]]:
    if split_name not in SPLIT_NAMES:
        fail(f"Unknown split: {split_name}")
    if batch_size <= 0:
        fail("batch_size must be positive")
    if sample_reader is None:
        sample_reader = lambda row: read_tiff_pixels(
            PROJECT_ROOT / Path(row["relative_tiff_path"]), row["source_sha256"]
        )

    selected = [row for row in rows if row["split_name"] == split_name]
    means = np.asarray(
        [band["mean"] for band in config["normalization"]["fit_statistics"]],
        dtype=np.float32,
    )
    stds = np.asarray(
        [band["population_std"] for band in config["normalization"]["fit_statistics"]],
        dtype=np.float32,
    )
    if means.shape != (13,) or stds.shape != (13,) or np.any(stds <= 0):
        fail("Invalid or incompatible normalization parameters")
    class_to_index = {name: index for index, name in enumerate(EXPECTED_CLASSES)}

    for start in range(0, len(selected), batch_size):
        batch_rows = selected[start : start + batch_size]
        images = np.empty((len(batch_rows), 13, 64, 64), dtype=np.float32)
        labels = np.empty(len(batch_rows), dtype=np.int64)
        for index, row in enumerate(batch_rows):
            pixels = sample_reader(row)
            if pixels.shape != (13, 64, 64) or pixels.dtype != np.uint16:
                fail(f"Unexpected pixel array for {row['relative_tiff_path']}")
            images[index] = pixels
            images[index] -= means[:, None, None]
            images[index] /= stds[:, None, None]
            labels[index] = class_to_index[row["class_label"]]
        yield (
            images,
            labels,
            [row["relative_tiff_path"] for row in batch_rows],
        )


def iter_eurosat_batches(
    split_name: str,
    batch_size: int = DEFAULT_BATCH_SIZE,
) -> Iterator[tuple[np.ndarray, np.ndarray, list[str]]]:
    rows, metadata, manifest_sha256, split_metadata_sha256 = load_verified_manifest()
    if not OUTPUT_PATH.is_file():
        fail(f"Fit preprocessing parameters before loading batches: {OUTPUT_PATH}")
    config = json.loads(OUTPUT_PATH.read_text(encoding="utf-8"))
    if config.get("preprocessing_version") != PREPROCESSING_VERSION:
        fail("Unsupported preprocessing configuration version")
    if config.get("dataset", {}).get("manifest_sha256") != manifest_sha256:
        fail("Preprocessing parameters were fit against a different split manifest")
    if (
        config.get("dataset", {}).get("split_metadata_sha256")
        != split_metadata_sha256
    ):
        fail("Preprocessing parameters were fit against different split metadata")
    if (
        config.get("dataset", {}).get("dataset_content_inventory_sha256")
        != metadata["dataset"]["dataset_content_inventory_sha256"]
    ):
        fail("Preprocessing parameters were fit against a different dataset inventory")
    if config.get("provenance", {}).get("preprocessing_script_sha256") != sha256_file(
        Path(__file__).resolve()
    ):
        fail("Preprocessing script changed since parameters were fitted")

    def sample_reader(row: dict[str, str]) -> np.ndarray:
        return read_tiff_pixels(
            PROJECT_ROOT / Path(row["relative_tiff_path"]),
            row["source_sha256"],
        )

    yield from iter_normalized_batches(
        rows, split_name, config, batch_size, sample_reader
    )


def _canonical_json(config: dict[str, Any]) -> str:
    return json.dumps(config, indent=2, sort_keys=True, allow_nan=False) + "\n"


def run(action: str, output_path: Path = OUTPUT_PATH) -> None:
    rows, metadata, manifest_sha256, split_metadata_sha256 = load_verified_manifest()
    script_sha256 = sha256_file(Path(__file__).resolve())

    def sample_reader(row: dict[str, str]) -> np.ndarray:
        return read_tiff_pixels(
            PROJECT_ROOT / Path(row["relative_tiff_path"]),
            row["source_sha256"],
        )

    config = build_preprocessing_config(
        rows,
        metadata,
        manifest_sha256,
        split_metadata_sha256,
        sample_reader,
        script_sha256,
    )
    expected_text = _canonical_json(config)
    if action == "verify":
        if not output_path.is_file():
            fail(f"Preprocessing configuration not found: {output_path}")
        actual_text = output_path.read_text(encoding="utf-8")
        if actual_text != expected_text:
            fail(
                "Recomputed preprocessing provenance differs from the saved "
                "configuration; source data, manifest, or code may have changed."
            )
        print(f"PASS: preprocessing config and source inventory verified: {output_path}")
        return

    if output_path.exists():
        if output_path.read_text(encoding="utf-8") != expected_text:
            fail(
                f"Existing config differs; refusing to overwrite it: {output_path}"
            )
        print(f"PASS: existing preprocessing config reproduced exactly: {output_path}")
        return

    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            newline="\n",
            dir=output_path.parent,
            prefix=output_path.name + ".",
            suffix=".tmp",
            delete=False,
        ) as stream:
            temporary_path = Path(stream.name)
            stream.write(expected_text)
        os.replace(temporary_path, output_path)
    finally:
        if temporary_path is not None and temporary_path.exists():
            temporary_path.unlink()
    print(f"PASS: wrote train-only preprocessing config: {output_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "action",
        choices=("fit", "verify"),
        help="fit creates the small provenance JSON; verify recomputes and compares it",
    )
    args = parser.parse_args()
    run(args.action)


if __name__ == "__main__":
    main()

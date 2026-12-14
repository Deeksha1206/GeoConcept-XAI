#!/usr/bin/env python
"""Generate or verify the approved EuroSAT-MS spatially separated split."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import random
import struct
import sys
from collections import Counter, defaultdict
from pathlib import Path
from statistics import median
from typing import Any

import numpy as np
import pyproj
import shapely
from pyproj import CRS, Transformer
from shapely.geometry import Polygon
from shapely.strtree import STRtree


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATASET_ROOT = PROJECT_ROOT / "data" / "raw" / "eurosat_ms" / "EuroSAT_MS"
ARCHIVE_PATH = PROJECT_ROOT / "data" / "raw" / "EuroSAT_MS.zip"
OUTPUT_DIR = PROJECT_ROOT / "data" / "processed" / "splits"
MANIFEST_PATH = OUTPUT_DIR / "split_manifest.csv"
METADATA_PATH = OUTPUT_DIR / "split_metadata.json"

DATASET_SOURCE = "https://zenodo.org/records/7711810"
DATASET_VERSION = "v2"
ARCHIVE_MD5 = "091174add3c8e680a49244acf185b9f0"
EXPECTED_TIFF_COUNT = 27_000
EXPECTED_CLASSES = (
    "AnnualCrop",
    "Forest",
    "HerbaceousVegetation",
    "Highway",
    "Industrial",
    "Pasture",
    "PermanentCrop",
    "Residential",
    "River",
    "SeaLake",
)
SPLIT_NAMES = ("train", "validation", "test")
TARGET_PROPORTIONS = (0.70, 0.15, 0.15)
ALLOCATION_SEED = 20_261_248
DISTANCE_THRESHOLD_M = 1_280.0
MAX_SOURCE_EDGE_STEP_M = 5.0
TARGET_CRS_PROJ4 = (
    "+proj=laea +lat_0=50 +lon_0=10 +datum=WGS84 "
    "+units=m +no_defs +type=crs"
)
TARGET_CRS_NAME = "WGS84 Lambert Azimuthal Equal Area, centered at 50N 10E"

# The allocation was approved after the exact-geometry rerun with the following
# reproducible environment and counts. A changed environment or input must fail
# verification instead of silently generating a different split.
EXPECTED_SPLIT_COUNTS = (18_796, 4_103, 4_101)
EXPECTED_COMPONENT_COUNT = 9_442
EXPECTED_EDGE_COUNT = 52_582
EXPECTED_CROSS_UTM_EDGE_COUNT = 7
EXPECTED_MAX_COMPONENT_SIZE = 338
EXPECTED_PER_CLASS_COUNTS = {
    "train": {
        "AnnualCrop": 2100,
        "Forest": 2100,
        "HerbaceousVegetation": 2097,
        "Highway": 1750,
        "Industrial": 1750,
        "Pasture": 1400,
        "PermanentCrop": 1684,
        "Residential": 2100,
        "River": 1750,
        "SeaLake": 2065,
    },
    "validation": {
        "AnnualCrop": 450,
        "Forest": 450,
        "HerbaceousVegetation": 452,
        "Highway": 375,
        "Industrial": 375,
        "Pasture": 300,
        "PermanentCrop": 410,
        "Residential": 450,
        "River": 375,
        "SeaLake": 466,
    },
    "test": {
        "AnnualCrop": 450,
        "Forest": 450,
        "HerbaceousVegetation": 451,
        "Highway": 375,
        "Industrial": 375,
        "Pasture": 300,
        "PermanentCrop": 406,
        "Residential": 450,
        "River": 375,
        "SeaLake": 469,
    },
}

TIFF_TYPE_SIZES = {
    1: 1,
    2: 1,
    3: 2,
    4: 4,
    5: 8,
    6: 1,
    7: 1,
    8: 2,
    9: 4,
    10: 8,
    11: 4,
    12: 8,
}
TIFF_TYPE_FORMATS = {
    1: "B",
    3: "H",
    4: "I",
    6: "b",
    8: "h",
    9: "i",
    11: "f",
    12: "d",
}
MANIFEST_FIELDS = (
    "relative_tiff_path",
    "class_label",
    "split_name",
    "component_id",
    "source_epsg",
    "utm_zone",
    "raster_width",
    "raster_height",
    "band_count",
    "pixel_scale_x_m",
    "pixel_scale_y_m",
    "source_bounds_minx",
    "source_bounds_miny",
    "source_bounds_maxx",
    "source_bounds_maxy",
    "footprint_crs",
    "footprint_bounds_minx",
    "footprint_bounds_miny",
    "footprint_bounds_maxx",
    "footprint_bounds_maxy",
    "footprint_area_m2",
    "source_sha256",
)


def fail(message: str) -> None:
    raise RuntimeError(message)


def _read_tiff_tags(path: Path) -> dict[int, Any]:
    """Read required classic-TIFF/GeoTIFF tags without modifying the file."""
    with path.open("rb") as stream:
        header = stream.read(8)
        if len(header) != 8:
            fail(f"Truncated TIFF header: {path}")
        if header[:2] == b"II":
            endian = "<"
        elif header[:2] == b"MM":
            endian = ">"
        else:
            fail(f"Invalid TIFF byte-order marker: {path}")

        magic = struct.unpack(endian + "H", header[2:4])[0]
        if magic != 42:
            fail(f"Unsupported TIFF format/magic {magic}: {path}")
        ifd_offset = struct.unpack(endian + "I", header[4:8])[0]
        stream.seek(ifd_offset)
        count_bytes = stream.read(2)
        if len(count_bytes) != 2:
            fail(f"Missing TIFF IFD: {path}")
        entry_count = struct.unpack(endian + "H", count_bytes)[0]
        entries = stream.read(entry_count * 12)
        if len(entries) != entry_count * 12:
            fail(f"Truncated TIFF IFD: {path}")

        tags: dict[int, Any] = {}
        for index in range(entry_count):
            entry = entries[index * 12 : (index + 1) * 12]
            tag, field_type, value_count = struct.unpack(endian + "HHI", entry[:8])
            if field_type not in TIFF_TYPE_SIZES:
                continue
            byte_count = TIFF_TYPE_SIZES[field_type] * value_count
            if byte_count <= 4:
                raw_value = entry[8:12][:byte_count]
            else:
                value_offset = struct.unpack(endian + "I", entry[8:12])[0]
                return_position = stream.tell()
                stream.seek(value_offset)
                raw_value = stream.read(byte_count)
                stream.seek(return_position)
                if len(raw_value) != byte_count:
                    fail(f"Truncated TIFF tag {tag}: {path}")

            if field_type == 2:
                value: Any = raw_value.rstrip(b"\0").decode("utf-8", "replace")
            elif field_type in TIFF_TYPE_FORMATS:
                fmt = TIFF_TYPE_FORMATS[field_type]
                item_size = TIFF_TYPE_SIZES[field_type]
                value = [
                    struct.unpack(endian + fmt, raw_value[offset : offset + item_size])[0]
                    for offset in range(0, len(raw_value), item_size)
                ][:value_count]
            else:
                continue
            tags[tag] = value
    return tags


def _geo_key_value(geo_keys: list[int], key_id: int) -> int | None:
    if len(geo_keys) < 4:
        return None
    for offset in range(4, 4 + geo_keys[3] * 4, 4):
        if geo_keys[offset] == key_id:
            location, count, value = geo_keys[offset + 1 : offset + 4]
            if location == 0 and count == 1:
                return value
    return None


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def _md5_file(path: Path) -> str:
    digest = hashlib.md5()
    with path.open("rb") as stream:
        while chunk := stream.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def _number(value: float) -> str:
    return format(float(value), ".15g")


def _make_footprint(
    width: int,
    height: int,
    scale: list[float],
    tiepoint: list[float],
    transformer: Transformer,
) -> tuple[Polygon, tuple[float, float, float, float]]:
    """Build the full pixel-area footprint, densify, and transform its polygon."""
    raster_i, raster_j = float(tiepoint[0]), float(tiepoint[1])
    model_x, model_y = float(tiepoint[3]), float(tiepoint[4])
    scale_x, scale_y = float(scale[0]), float(scale[1])
    left = model_x - raster_i * scale_x
    top = model_y + raster_j * scale_y
    right = left + width * scale_x
    bottom = top - height * scale_y

    corners = ((left, top), (right, top), (right, bottom), (left, bottom))
    xs: list[np.ndarray] = []
    ys: list[np.ndarray] = []
    for index, (x_start, y_start) in enumerate(corners):
        x_end, y_end = corners[(index + 1) % len(corners)]
        edge_length = math.hypot(x_end - x_start, y_end - y_start)
        steps = max(1, math.ceil(edge_length / MAX_SOURCE_EDGE_STEP_M))
        fractions = np.arange(steps, dtype=np.float64) / steps
        xs.append(x_start + (x_end - x_start) * fractions)
        ys.append(y_start + (y_end - y_start) * fractions)

    target_x, target_y = transformer.transform(
        np.concatenate(xs), np.concatenate(ys), errcheck=True
    )
    footprint = Polygon(np.column_stack((target_x, target_y)))
    if footprint.is_empty or not footprint.is_valid or footprint.area <= 0:
        fail("Invalid or empty transformed TIFF footprint")
    return footprint, (left, bottom, right, top)


def _inventory_and_geometry() -> tuple[list[dict[str, Any]], list[Polygon], str]:
    if not DATASET_ROOT.is_dir():
        fail(f"Dataset directory not found: {DATASET_ROOT}")
    if not ARCHIVE_PATH.is_file():
        fail(f"Expected original archive not found: {ARCHIVE_PATH}")
    archive_md5 = _md5_file(ARCHIVE_PATH)
    if archive_md5.lower() != ARCHIVE_MD5:
        fail(f"Archive MD5 mismatch: expected {ARCHIVE_MD5}, got {archive_md5}")

    all_files = [path for path in DATASET_ROOT.rglob("*") if path.is_file()]
    unexpected_files = [
        path for path in all_files if path.suffix.lower() != ".tif"
    ]
    if unexpected_files:
        fail(f"Unexpected non-TIFF dataset files: {unexpected_files[:5]}")
    paths = sorted(
        (path for path in all_files if path.suffix.lower() == ".tif"),
        key=lambda path: path.relative_to(DATASET_ROOT).as_posix(),
    )
    if len(paths) != EXPECTED_TIFF_COUNT:
        fail(f"Expected {EXPECTED_TIFF_COUNT} TIFFs, found {len(paths)}")
    observed_classes = sorted({path.parent.name for path in paths})
    if tuple(observed_classes) != EXPECTED_CLASSES:
        fail(f"Unexpected class directories: {observed_classes}")

    target_crs = CRS.from_proj4(TARGET_CRS_PROJ4)
    transformers: dict[int, Transformer] = {}
    records: list[dict[str, Any]] = []
    geometries: list[Polygon] = []
    inventory_digest = hashlib.sha256()

    for index, path in enumerate(paths):
        tags = _read_tiff_tags(path)
        try:
            width = tags[256][0]
            height = tags[257][0]
            band_count = tags[277][0]
            pixel_scale = tags[33550]
            tiepoint = tags[33922]
            geo_keys = tags[34735]
        except (KeyError, IndexError) as error:
            fail(f"Missing required GeoTIFF metadata in {path}: {error}")

        if (width, height, band_count) != (64, 64, 13):
            fail(f"Unexpected raster shape in {path}: {width}x{height}x{band_count}")
        if len(pixel_scale) < 2 or len(tiepoint) < 6:
            fail(f"Invalid pixel scale or tie point in {path}")
        if 34264 in tags:
            fail(f"Unexpected ModelTransformation tag requires review: {path}")
        epsg = _geo_key_value(geo_keys, 3072)
        raster_type = _geo_key_value(geo_keys, 1025)
        if epsg is None or not 32601 <= epsg <= 32660:
            fail(f"Unsupported or missing projected CRS in {path}: {epsg}")
        if raster_type != 1:
            fail(f"Expected RasterPixelIsArea GeoKey value 1 in {path}")

        if epsg not in transformers:
            transformer = Transformer.from_crs(
                CRS.from_epsg(epsg), target_crs, always_xy=True
            )
            # Force operation selection, then reject ballpark datum operations.
            transformer.transform(500_000.0, 5_000_000.0, errcheck=True)
            if any(
                operation.has_ballpark_transformation
                for operation in transformer.operations
            ):
                fail(f"Ballpark datum operation selected for EPSG:{epsg}")
            transformers[epsg] = transformer

        footprint, source_bounds = _make_footprint(
            width, height, pixel_scale, tiepoint, transformers[epsg]
        )
        relative_dataset_path = path.relative_to(DATASET_ROOT).as_posix()
        relative_project_path = path.relative_to(PROJECT_ROOT).as_posix()
        source_hash = _sha256_file(path)
        inventory_digest.update(relative_project_path.encode("utf-8"))
        inventory_digest.update(b"\0")
        inventory_digest.update(source_hash.encode("ascii"))
        inventory_digest.update(b"\n")
        record = {
            "index": index,
            "relative_tiff_path": relative_project_path,
            "dataset_relative_path": relative_dataset_path,
            "class_label": path.parent.name,
            "source_epsg": epsg,
            "utm_zone": epsg - 32600,
            "raster_width": width,
            "raster_height": height,
            "band_count": band_count,
            "pixel_scale_x_m": float(pixel_scale[0]),
            "pixel_scale_y_m": float(pixel_scale[1]),
            "source_bounds": source_bounds,
            "footprint": footprint,
            "source_sha256": source_hash,
        }
        records.append(record)
        geometries.append(footprint)
        if (index + 1) % 5_000 == 0:
            print(f"Reconstructed {index + 1:,} TIFF footprints", flush=True)

    return records, geometries, inventory_digest.hexdigest()


def _near_pairs(
    geometries: list[Polygon], threshold_m: float
) -> list[tuple[int, int, float]]:
    tree = STRtree(geometries)
    pairs: list[tuple[int, int, float]] = []
    for left_index, geometry in enumerate(geometries):
        for right_value in tree.query(
            geometry, predicate="dwithin", distance=threshold_m
        ):
            right_index = int(right_value)
            if right_index <= left_index:
                continue
            distance = float(geometry.distance(geometries[right_index]))
            if distance <= threshold_m:
                pairs.append((left_index, right_index, distance))
    pairs.sort(key=lambda pair: (pair[0], pair[1]))
    return pairs


def _components(
    record_count: int, pairs: list[tuple[int, int, float]]
) -> list[list[int]]:
    parent = list(range(record_count))

    def find(value: int) -> int:
        while parent[value] != value:
            parent[value] = parent[parent[value]]
            value = parent[value]
        return value

    for left_index, right_index, _ in pairs:
        left_root = find(left_index)
        right_root = find(right_index)
        if left_root != right_root:
            parent[right_root] = left_root

    by_root: dict[int, list[int]] = defaultdict(list)
    for index in range(record_count):
        by_root[find(index)].append(index)
    return sorted(by_root.values(), key=lambda group: min(group))


def _component_ids(
    groups: list[list[int]], records: list[dict[str, Any]]
) -> dict[int, str]:
    identifiers: dict[int, str] = {}
    for group in groups:
        member_paths = sorted(records[index]["relative_tiff_path"] for index in group)
        digest = hashlib.sha256("\n".join(member_paths).encode("utf-8")).hexdigest()
        component_id = f"cmp_{digest}"
        for index in group:
            identifiers[index] = component_id
    return identifiers


def _allocate(
    groups: list[list[int]], records: list[dict[str, Any]]
) -> tuple[dict[int, str], list[int], list[Counter[str]]]:
    rng = random.Random(ALLOCATION_SEED)
    classes = sorted({record["class_label"] for record in records})
    class_totals = Counter(record["class_label"] for record in records)
    group_vectors = []
    for group in groups:
        vector = Counter(records[index]["class_label"] for index in group)
        group_vectors.append((group, vector, len(group), rng.random()))
    group_vectors.sort(key=lambda item: (-item[2], item[3]))

    split_counts = [Counter() for _ in SPLIT_NAMES]
    split_sizes = [0 for _ in SPLIT_NAMES]
    class_targets = [
        {
            class_name: class_totals[class_name] * TARGET_PROPORTIONS[split_index]
            for class_name in classes
        }
        for split_index in range(len(SPLIT_NAMES))
    ]
    size_targets = [
        len(records) * proportion for proportion in TARGET_PROPORTIONS
    ]
    assignment: dict[int, str] = {}

    def score_delta(
        split_index: int, vector: Counter[str], group_size: int
    ) -> float:
        score = 0.0
        for class_name in classes:
            old_count = split_counts[split_index][class_name]
            new_count = old_count + vector[class_name]
            target = max(class_targets[split_index][class_name], 1.0)
            score += ((new_count - target) / target) ** 2
            score -= ((old_count - target) / target) ** 2
        old_size = split_sizes[split_index]
        new_size = old_size + group_size
        target_size = size_targets[split_index]
        score += 0.7 * ((new_size - target_size) / target_size) ** 2
        score -= 0.7 * ((old_size - target_size) / target_size) ** 2
        return score

    for group, vector, group_size, _ in group_vectors:
        deltas = [
            score_delta(split_index, vector, group_size)
            for split_index in range(len(SPLIT_NAMES))
        ]
        best_delta = min(deltas)
        tied_splits = [
            split_index
            for split_index, delta in enumerate(deltas)
            if abs(delta - best_delta) < 1e-12
        ]
        selected_split = rng.choice(tied_splits)
        split_counts[selected_split].update(vector)
        split_sizes[selected_split] += group_size
        for index in group:
            assignment[index] = SPLIT_NAMES[selected_split]

    return assignment, split_sizes, split_counts


def find_cross_split_leaks(
    geometries: list[Polygon],
    assignments: list[str],
    threshold_m: float,
) -> list[tuple[int, int, float]]:
    """Return all cross-split pairs whose Shapely footprint distance is in range."""
    tree = STRtree(geometries)
    leaks = []
    for left_index, geometry in enumerate(geometries):
        for right_value in tree.query(
            geometry, predicate="dwithin", distance=threshold_m
        ):
            right_index = int(right_value)
            if right_index <= left_index:
                continue
            if assignments[left_index] == assignments[right_index]:
                continue
            distance = float(geometry.distance(geometries[right_index]))
            if distance <= threshold_m:
                leaks.append((left_index, right_index, distance))
    return leaks


def _minimum_cross_split_distance(
    geometries: list[Polygon],
    assignments: list[str],
    records: list[dict[str, Any]],
) -> dict[str, Any]:
    split_indices = {
        split_name: [
            index
            for index, assignment in enumerate(assignments)
            if assignment == split_name
        ]
        for split_name in SPLIT_NAMES
    }
    split_trees = {
        split_name: STRtree([geometries[index] for index in indices])
        for split_name, indices in split_indices.items()
    }
    minimum = math.inf
    pair_paths: tuple[str, str] | None = None
    for left_split_index, left_split in enumerate(SPLIT_NAMES):
        for right_split in SPLIT_NAMES[left_split_index + 1 :]:
            right_indices = split_indices[right_split]
            query_geometries = [
                geometries[index] for index in split_indices[left_split]
            ]
            tree_indices, distances = split_trees[right_split].query_nearest(
                query_geometries,
                return_distance=True,
                all_matches=True,
            )
            for query_index, tree_index, distance in zip(
                tree_indices[0], tree_indices[1], distances
            ):
                distance_value = float(distance)
                if distance_value < minimum:
                    minimum = distance_value
                    pair_paths = (
                        records[split_indices[left_split][int(query_index)]][
                            "relative_tiff_path"
                        ],
                        records[right_indices[int(tree_index)]]["relative_tiff_path"],
                    )
    if not math.isfinite(minimum) or pair_paths is None:
        fail("Could not calculate minimum cross-split footprint distance")
    return {
        "distance_m": minimum,
        "pair_paths": list(pair_paths),
    }


def _validate(
    records: list[dict[str, Any]],
    geometries: list[Polygon],
    groups: list[list[int]],
    assignments_by_index: dict[int, str],
    split_sizes: list[int],
    split_counts: list[Counter[str]],
    pairs: list[tuple[int, int, float]],
) -> dict[str, Any]:
    if len(records) != EXPECTED_TIFF_COUNT:
        fail(f"Unexpected sample count: {len(records)}")
    paths = [record["relative_tiff_path"] for record in records]
    if len(set(paths)) != EXPECTED_TIFF_COUNT:
        fail("Duplicate source TIFF paths detected")
    if set(assignments_by_index) != set(range(EXPECTED_TIFF_COUNT)):
        fail("Missing or unexpected allocation indices")
    if tuple(split_sizes) != EXPECTED_SPLIT_COUNTS:
        fail(
            "Reproduced allocation differs from approved WGS84 geometry counts: "
            f"expected {EXPECTED_SPLIT_COUNTS}, got {tuple(split_sizes)}"
        )
    if len(groups) != EXPECTED_COMPONENT_COUNT:
        fail(
            f"Component count changed: expected {EXPECTED_COMPONENT_COUNT}, "
            f"got {len(groups)}"
        )
    if max(map(len, groups)) != EXPECTED_MAX_COMPONENT_SIZE:
        fail("Maximum component size changed unexpectedly")
    if len(pairs) != EXPECTED_EDGE_COUNT:
        fail(f"Proximity edge count changed: expected {EXPECTED_EDGE_COUNT}, got {len(pairs)}")

    component_split_errors = sum(
        len({assignments_by_index[index] for index in group}) != 1
        for group in groups
    )
    if component_split_errors:
        fail(f"{component_split_errors} components are divided across splits")

    assignments = [assignments_by_index[index] for index in range(len(records))]
    leaks = find_cross_split_leaks(geometries, assignments, DISTANCE_THRESHOLD_M)
    if leaks:
        fail(f"Found {len(leaks)} cross-split pairs within threshold: {leaks[:5]}")
    cross_split_overlaps = sum(
        geometries[left].intersects(geometries[right])
        for left, right, _ in leaks
    )
    if cross_split_overlaps:
        fail(f"Found {cross_split_overlaps} cross-split overlapping footprints")

    class_names = sorted({record["class_label"] for record in records})
    if tuple(class_names) != EXPECTED_CLASSES:
        fail(f"Unexpected class labels: {class_names}")
    if any(split_counts[split][label] == 0 for split in range(3) for label in class_names):
        fail("One or more classes are absent from a split")
    for split_index, split_name in enumerate(SPLIT_NAMES):
        actual = dict(split_counts[split_index])
        if actual != EXPECTED_PER_CLASS_COUNTS[split_name]:
            fail(f"Per-class allocation changed for {split_name}: {actual}")

    split_counter = Counter(assignments)
    if any(split_counter[name] != EXPECTED_SPLIT_COUNTS[index] for index, name in enumerate(SPLIT_NAMES)):
        fail(f"Assignment totals do not match split sizes: {dict(split_counter)}")

    minimum_distance = _minimum_cross_split_distance(
        geometries, assignments, records
    )
    if minimum_distance["distance_m"] <= DISTANCE_THRESHOLD_M:
        fail(
            "Independent nearest-distance check failed: "
            f"{minimum_distance['distance_m']} m"
        )
    cross_utm_edges = sum(
        records[left]["source_epsg"] != records[right]["source_epsg"]
        for left, right, _ in pairs
    )
    verification = {
        "source_tiff_count": len(records),
        "unique_source_paths": len(set(paths)),
        "missing_source_paths": 0,
        "duplicate_source_paths": 0,
        "unexpected_source_paths": 0,
        "components": len(groups),
        "component_split_errors": component_split_errors,
        "proximity_pairs_within_threshold": len(pairs),
        "cross_utm_proximity_pairs_within_threshold": cross_utm_edges,
        "cross_split_pairs_within_threshold": len(leaks),
        "cross_split_overlaps": cross_split_overlaps,
        "all_classes_in_each_split": True,
        "split_counts": dict(zip(SPLIT_NAMES, split_sizes)),
        "per_class_counts": {
            split_name: dict(split_counts[index])
            for index, split_name in enumerate(SPLIT_NAMES)
        },
        "minimum_cross_split_distance": minimum_distance,
        "pass": True,
    }
    return verification


def _csv_text(
    records: list[dict[str, Any]],
    assignments: dict[int, str],
    component_ids: dict[int, str],
) -> str:
    from io import StringIO

    output = StringIO(newline="")
    writer = csv.DictWriter(output, fieldnames=MANIFEST_FIELDS, lineterminator="\n")
    writer.writeheader()
    for record in records:
        index = record["index"]
        minx, miny, maxx, maxy = record["footprint"].bounds
        source_minx, source_miny, source_maxx, source_maxy = record["source_bounds"]
        writer.writerow(
            {
                "relative_tiff_path": record["relative_tiff_path"],
                "class_label": record["class_label"],
                "split_name": assignments[index],
                "component_id": component_ids[index],
                "source_epsg": record["source_epsg"],
                "utm_zone": record["utm_zone"],
                "raster_width": record["raster_width"],
                "raster_height": record["raster_height"],
                "band_count": record["band_count"],
                "pixel_scale_x_m": _number(record["pixel_scale_x_m"]),
                "pixel_scale_y_m": _number(record["pixel_scale_y_m"]),
                "source_bounds_minx": _number(source_minx),
                "source_bounds_miny": _number(source_miny),
                "source_bounds_maxx": _number(source_maxx),
                "source_bounds_maxy": _number(source_maxy),
                "footprint_crs": "WGS84_LAEA_50N_10E",
                "footprint_bounds_minx": _number(minx),
                "footprint_bounds_miny": _number(miny),
                "footprint_bounds_maxx": _number(maxx),
                "footprint_bounds_maxy": _number(maxy),
                "footprint_area_m2": _number(record["footprint"].area),
                "source_sha256": record["source_sha256"],
            }
        )
    return output.getvalue()


def _metadata(
    records: list[dict[str, Any]],
    groups: list[list[int]],
    assignments: dict[int, str],
    split_sizes: list[int],
    verification: dict[str, Any],
    inventory_digest: str,
    archive_md5: str,
    manifest_digest: str,
    script_digest: str,
) -> dict[str, Any]:
    component_sizes = [len(group) for group in groups]
    split_group_counts = {
        name: sum(assignments[group[0]] == name for group in groups)
        for name in SPLIT_NAMES
    }
    split_proportions = {
        name: split_sizes[index] / len(records)
        for index, name in enumerate(SPLIT_NAMES)
    }
    return {
        "dataset": {
            "name": "EuroSAT Multispectral",
            "source": DATASET_SOURCE,
            "version": DATASET_VERSION,
            "archive": ARCHIVE_PATH.relative_to(PROJECT_ROOT).as_posix(),
            "archive_md5_expected": ARCHIVE_MD5,
            "archive_md5_verified": archive_md5,
            "tiff_count": len(records),
            "class_labels": list(EXPECTED_CLASSES),
            "dataset_content_inventory_sha256": inventory_digest,
        },
        "split": {
            "designation": "spatially_separated_sample_level",
            "target_proportions": dict(zip(SPLIT_NAMES, TARGET_PROPORTIONS)),
            "seed": ALLOCATION_SEED,
            "threshold_m": DISTANCE_THRESHOLD_M,
            "allocation_algorithm": (
                "Form connected components from Shapely footprint pairs at distance "
                "<= 1280 m; sort components by descending size and a seeded random "
                "tie-break; greedily assign each indivisible component to the split "
                "minimizing the change in normalized squared per-class target error "
                "plus 0.7 times normalized squared total-size target error; use the "
                "same seeded RNG for tie-breaking."
            ),
            "geometry_method": (
                "Read each TIFF ModelPixelScale, ModelTiepoint, GeoKeyDirectory, "
                "dimensions and RasterPixelIsArea flag. Construct the full affine "
                "pixel-area rectangle in its source WGS84 UTM CRS; densify each "
                "source edge to segments no longer than 5 m; transform vertices "
                "with PyProj into the common WGS84-based Lambert Azimuthal Equal "
                "Area CRS centered at 50N, 10E; use Shapely/GEOS polygon-to-polygon "
                "distance and STRtree dwithin queries. Distances are planar metres "
                "in the stated projected CRS."
            ),
            "target_crs_proj4": TARGET_CRS_PROJ4,
            "target_crs_name": TARGET_CRS_NAME,
            "boundary_densification_max_source_segment_m": MAX_SOURCE_EDGE_STEP_M,
            "components": {
                "count": len(groups),
                "median_size": median(component_sizes),
                "maximum_size": max(component_sizes),
                "multi_sample_components": sum(size > 1 for size in component_sizes),
                "samples_in_multi_sample_components": sum(
                    size for size in component_sizes if size > 1
                ),
                "multi_class_components": sum(
                    len({records[index]["class_label"] for index in group}) > 1
                    for group in groups
                ),
                "cross_utm_zone_components": sum(
                    len({records[index]["source_epsg"] for index in group}) > 1
                    for group in groups
                ),
                "split_group_counts": split_group_counts,
            },
            "split_counts": dict(zip(SPLIT_NAMES, split_sizes)),
            "split_proportions": split_proportions,
            "per_class_counts": verification["per_class_counts"],
            "verification": verification,
            "manifest_sha256": manifest_digest,
            "verification_script_sha256": script_digest,
            "limitations": [
                "This is NOT a source-scene-independent split; source-scene IDs are unavailable.",
                "This is NOT a contiguous unseen-region holdout.",
                "The designation spatially_separated_sample_level describes the enforced "
                "1,280 m minimum projected footprint distance between samples in different splits.",
                "Distances are planar in the stated WGS84-based LAEA projection, not "
                "ellipsoidal geodesic distances.",
                "Footprint boundaries are densified at a maximum 5 m source-CRS step "
                "before reprojection to represent transformed edges closely.",
                "No acquisition dates or source-scene provenance are available.",
            ],
        },
        "software": {
            "python": sys.version.split()[0],
            "pyproj": pyproj.__version__,
            "proj": pyproj.proj_version_str,
            "shapely": shapely.__version__,
            "geos": shapely.geos_version_string,
            "numpy": np.__version__,
        },
    }


def build_outputs() -> tuple[str, str, dict[str, Any]]:
    records, geometries, inventory_digest = _inventory_and_geometry()
    pairs = _near_pairs(geometries, DISTANCE_THRESHOLD_M)
    if sum(geometries[left].intersects(geometries[right]) for left, right, _ in pairs) != 754:
        fail("Expected 754 intersecting/touching footprint pairs; source geometry changed")
    if sum(records[left]["source_epsg"] != records[right]["source_epsg"] for left, right, _ in pairs) != EXPECTED_CROSS_UTM_EDGE_COUNT:
        fail("Cross-UTM proximity-pair count changed unexpectedly")

    groups = _components(len(records), pairs)
    component_ids = _component_ids(groups, records)
    assignments, split_sizes, split_counts = _allocate(groups, records)
    verification = _validate(
        records,
        geometries,
        groups,
        assignments,
        split_sizes,
        split_counts,
        pairs,
    )
    archive_md5 = _md5_file(ARCHIVE_PATH)
    if archive_md5.lower() != ARCHIVE_MD5:
        fail(f"Archive MD5 changed during verification: {archive_md5}")

    csv_contents = _csv_text(records, assignments, component_ids)
    manifest_digest = hashlib.sha256(csv_contents.encode("utf-8")).hexdigest()
    script_digest = _sha256_file(Path(__file__).resolve())
    metadata = _metadata(
        records,
        groups,
        assignments,
        split_sizes,
        verification,
        inventory_digest,
        archive_md5,
        manifest_digest,
        script_digest,
    )
    json_contents = json.dumps(
        metadata, indent=2, sort_keys=True, ensure_ascii=False
    ) + "\n"
    return csv_contents, json_contents, verification


def _write_outputs(csv_contents: str, json_contents: str) -> None:
    if MANIFEST_PATH.exists() or METADATA_PATH.exists():
        fail("Manifest or metadata already exists; refusing to overwrite")
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    csv_temp = MANIFEST_PATH.with_suffix(".csv.tmp")
    json_temp = METADATA_PATH.with_suffix(".json.tmp")
    csv_temp.write_text(csv_contents, encoding="utf-8", newline="")
    json_temp.write_text(json_contents, encoding="utf-8", newline="")
    os.replace(csv_temp, MANIFEST_PATH)
    os.replace(json_temp, METADATA_PATH)


def _verify_outputs(csv_contents: str, json_contents: str) -> None:
    if not MANIFEST_PATH.is_file() or not METADATA_PATH.is_file():
        fail("Expected split manifest and metadata are missing")
    actual_csv = MANIFEST_PATH.read_text(encoding="utf-8")
    actual_json = METADATA_PATH.read_text(encoding="utf-8")
    if actual_csv != csv_contents:
        fail("Manifest differs from the deterministic source reconstruction")
    if actual_json != json_contents:
        fail("Metadata differs from the deterministic source reconstruction")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--write", action="store_true", help="Create manifests if absent")
    mode.add_argument("--verify", action="store_true", help="Recompute and verify outputs")
    arguments = parser.parse_args()

    csv_contents, json_contents, verification = build_outputs()
    if arguments.write:
        _write_outputs(csv_contents, json_contents)
        print(f"Created {MANIFEST_PATH}")
        print(f"Created {METADATA_PATH}")
    else:
        _verify_outputs(csv_contents, json_contents)
        print("Manifest and metadata match deterministic source reconstruction")
    print(json.dumps(verification, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

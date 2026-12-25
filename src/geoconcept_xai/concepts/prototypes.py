"""Deterministic prototype selection and concept interpretation for GeoConcept-XAI."""

from __future__ import annotations

import csv
import hashlib
import html
import json
import os
import shutil
import tempfile
import time
import xml.sax.saxutils as saxutils
from pathlib import Path
from typing import Any, Iterable

import numpy as np

from geoconcept_xai.concepts.integration import (
    require_matching_artifact_origin,
    validate_feature_artifact_provenance,
)
from scripts import preprocess_eurosat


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


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def validate_feature_matrix(features: np.ndarray, name: str) -> np.ndarray:
    values = np.asarray(features)
    if values.ndim != 2:
        raise ValueError(f"{name} must be a two-dimensional array")
    if values.shape[0] < 1 or values.shape[1] < 1:
        raise ValueError(f"{name} must have at least one sample and feature")
    if not np.isfinite(values).all():
        raise ValueError(f"{name} contains nonfinite values")
    return np.array(values, dtype=np.float32, copy=True)


def load_manifest_geometry() -> dict[str, dict[str, str]]:
    manifest = preprocess_eurosat.PROJECT_ROOT / "data" / "processed" / "splits" / "split_manifest.csv"
    if not manifest.is_file():
        raise FileNotFoundError(f"Split manifest not found: {manifest}")
    with manifest.open("r", newline="", encoding="utf-8") as stream:
        return {
            row["relative_tiff_path"]: row
            for row in csv.DictReader(stream)
        }


def transform_training_features(
    training_features: np.ndarray,
    fitted: np.lib.npyio.NpzFile,
) -> np.ndarray:
    training_features = validate_feature_matrix(training_features, "training_features")
    required = (
        "scaler_mean",
        "scaler_scale",
        "pca_components",
        "pca_mean",
        "cluster_centers",
    )
    missing = [name for name in required if name not in fitted.files]
    if missing:
        raise ValueError(f"Fitted clustering artifact missing fields: {missing}")

    scaler_mean = np.asarray(fitted["scaler_mean"], dtype=np.float32)
    scaler_scale = np.asarray(fitted["scaler_scale"], dtype=np.float32)
    pca_components = np.asarray(fitted["pca_components"], dtype=np.float32)
    pca_mean = np.asarray(fitted["pca_mean"], dtype=np.float32)
    cluster_centers = np.asarray(fitted["cluster_centers"], dtype=np.float32)

    if training_features.shape[1] != scaler_mean.shape[0]:
        raise ValueError(
            "Training feature dimensions do not match fitted scaler dimensions"
        )
    if not np.isfinite(scaler_scale).all() or np.any(scaler_scale <= 0):
        raise ValueError("Fitted scaler contains invalid scales")
    if pca_components.ndim != 2 or pca_components.shape[1] != training_features.shape[1]:
        raise ValueError("Fitted PCA components have incompatible dimensions")
    if pca_components.shape[0] != cluster_centers.shape[1]:
        raise ValueError("PCA and cluster-center dimensions are inconsistent")

    scaled = (training_features - scaler_mean) / scaler_scale
    projected = (scaled - pca_mean) @ pca_components.T
    return validate_feature_matrix(projected, "projected_training_features")


def rank_prototypes(
    projected_features: np.ndarray,
    cluster_centers: np.ndarray,
    cluster_labels: np.ndarray,
    sample_metadata: list[dict[str, str]],
    cluster_id: int,
    count: int,
) -> list[dict[str, Any]]:
    projected_features = validate_feature_matrix(
        projected_features,
        "projected_training_features",
    )
    cluster_centers = np.asarray(cluster_centers, dtype=np.float32)
    cluster_labels = np.asarray(cluster_labels)
    if cluster_labels.ndim != 1:
        raise ValueError("Cluster labels must be one-dimensional")
    if count < 1:
        raise ValueError("prototype_count must be positive")
    if cluster_id < 0:
        raise ValueError("cluster_id must be nonnegative")
    if projected_features.shape[0] != len(sample_metadata):
        raise ValueError("Projected features and sample metadata lengths differ")
    if cluster_labels.shape[0] != len(sample_metadata):
        raise ValueError("Cluster labels and sample metadata lengths differ")
    if cluster_centers.ndim != 2:
        raise ValueError("Cluster centers must be a two-dimensional array")
    if not np.isfinite(projected_features).all():
        raise ValueError("Projected training features contain nonfinite values")
    if not np.isfinite(cluster_centers).all():
        raise ValueError("Cluster centers contain nonfinite values")
    if cluster_id >= cluster_centers.shape[0]:
        raise ValueError(
            f"cluster_id {cluster_id} exceeds available clusters "
            f"{cluster_centers.shape[0]}"
        )

    members = [
        index
        for index, label in enumerate(cluster_labels)
        if int(label) == cluster_id
    ]
    if not members:
        raise ValueError(f"Cluster {cluster_id} has no training prototypes")

    ranked: list[dict[str, Any]] = []
    center = cluster_centers[cluster_id]
    for index in members:
        distance = float(np.linalg.norm(projected_features[index] - center))
        metadata = sample_metadata[index]
        ranked.append(
            {
                "cluster_id": cluster_id,
                "distance_to_center": distance,
                "feature_row_index": int(metadata["feature_row_index"]),
                "relative_tiff_path": metadata["relative_tiff_path"],
                "class_label": metadata["class_label"],
                "split_name": metadata["split_name"],
                "source_sha256": metadata["source_sha256"],
                "component_id": metadata["component_id"],
            }
        )
    ranked.sort(
        key=lambda item: (
            item["distance_to_center"],
            item["feature_row_index"],
            item["relative_tiff_path"],
        )
    )
    ranked = ranked[:count]
    for rank, item in enumerate(ranked, start=1):
        item["representative_rank"] = rank
        item["selection_score"] = float(
            1.0 / (1.0 + item["distance_to_center"])
        )
    return ranked


def concept_class_association(
    cluster_labels: np.ndarray,
    sample_metadata: list[dict[str, str]],
    class_names: Iterable[str],
    cluster_id: int,
) -> dict[str, Any]:
    """Compute descriptive class counts for one discovered concept."""
    labels = np.asarray(cluster_labels)
    names = list(class_names)
    if labels.ndim != 1:
        raise ValueError("Cluster labels must be one-dimensional")
    if labels.shape[0] != len(sample_metadata):
        raise ValueError("Cluster labels and sample metadata lengths differ")
    if cluster_id < 0:
        raise ValueError("cluster_id must be nonnegative")
    if not names:
        raise ValueError("class_names must not be empty")

    members = np.flatnonzero(labels == cluster_id)
    if members.size == 0:
        raise ValueError(f"Cluster {cluster_id} has no training samples")
    counts = {name: 0 for name in names}
    for index in members:
        class_label = sample_metadata[int(index)].get("class_label")
        if class_label not in counts:
            raise ValueError(
                f"Unknown or missing class label in concept {cluster_id}: "
                f"{class_label}"
            )
        counts[class_label] += 1
    total = int(members.size)
    proportions = {
        name: float(counts[name] / total)
        for name in names
    }
    dominant = max(names, key=lambda name: (counts[name], name))
    purity = float(counts[dominant] / total)
    return {
        "cluster_id": cluster_id,
        "sample_count": total,
        "class_counts": counts,
        "class_proportions": proportions,
        "dominant_class": dominant,
        "dominant_class_count": int(counts[dominant]),
        "class_purity": purity,
        "interpretation": (
            "Descriptive class association only; not evidence that the "
            "unsupervised concept has semantic or causal meaning."
        ),
    }


def prototype_consistency(
    projected_features: np.ndarray,
    cluster_labels: np.ndarray,
    cluster_centers: np.ndarray,
    representative_rows: list[dict[str, Any]],
    cluster_id: int,
) -> dict[str, Any]:
    """Quantify within-concept dispersion and representative consistency."""
    projected = np.asarray(projected_features, dtype=np.float32)
    labels = np.asarray(cluster_labels)
    centers = np.asarray(cluster_centers, dtype=np.float32)
    if projected.ndim != 2 or labels.ndim != 1:
        raise ValueError("Projected features and labels have incompatible dimensions")
    if projected.shape[0] != labels.shape[0]:
        raise ValueError("Projected features and cluster labels differ in length")
    if cluster_id < 0:
        raise ValueError("Cluster_id must be nonnegative")
    if centers.ndim != 2:
        raise ValueError("Cluster center or cluster_id is invalid")

    member_indices = np.flatnonzero(labels == cluster_id)
    if member_indices.size == 0:
        raise ValueError(f"Cluster {cluster_id} has no training samples")
    if cluster_id >= centers.shape[0]:
        raise ValueError("Cluster center or cluster_id is invalid")
    member_vectors = projected[member_indices]
    center = centers[cluster_id]
    center_distances = np.linalg.norm(member_vectors - center, axis=1)
    mean_vector = member_vectors.mean(axis=0)
    dispersion = np.linalg.norm(member_vectors - mean_vector, axis=1)
    representative_indices = [
        int(row["feature_row_index"])
        for row in representative_rows
    ]
    representative_pairs = [
        float(np.linalg.norm(projected[left] - projected[right]))
        for left_index, left in enumerate(representative_indices)
        for right in representative_indices[left_index + 1:]
    ]
    coverage = float(member_indices.size / labels.size)
    return {
        "cluster_id": cluster_id,
        "member_count": int(member_indices.size),
        "cluster_sample_coverage": coverage,
        "feature_mean_distance_to_center": float(center_distances.mean()),
        "feature_median_distance_to_center": float(np.median(center_distances)),
        "feature_std_distance_to_center": float(center_distances.std()),
        "feature_mean_member_dispersion": float(dispersion.mean()),
        "representative_pairwise_distance_mean": (
            float(np.mean(representative_pairs))
            if representative_pairs
            else None
        ),
        "representative_pairwise_distance_std": (
            float(np.std(representative_pairs))
            if representative_pairs
            else None
        ),
        "representative_count": len(representative_indices),
        "interpretation": (
            "Lower within-concept distances indicate tighter dispersion in the "
            "fixed fitted representation; this does not establish semantic "
            "validity or causal model dependence."
        ),
    }


def retrieve_representative_patch(
    relative_path: str,
    expected_sha256: str,
) -> tuple[np.ndarray | None, str | None]:
    """Retrieve one verified patch and return an explicit missing/error report."""
    try:
        pixels = read_source_pixel_spectra(relative_path, expected_sha256)
        return pixels, None
    except (FileNotFoundError, RuntimeError, ValueError) as error:
        return None, str(error)


def read_source_pixel_spectra(
    relative_path: str,
    expected_sha256: str,
) -> np.ndarray:
    root = preprocess_eurosat.PROJECT_ROOT
    path = root / Path(relative_path)
    if not path.is_file():
        raise FileNotFoundError(f"Prototype TIFF not found: {path}")
    pixels = preprocess_eurosat.read_tiff_pixels(path, expected_sha256)
    if pixels.shape != (13, 64, 64):
        raise ValueError(f"Unexpected prototype TIFF shape: {pixels.shape}")
    return pixels


def spectral_summary(pixels: Iterable[np.ndarray], normalization: dict[str, Any]) -> dict[str, Any]:
    arrays = [np.asarray(pixels_value, dtype=np.float32) for pixels_value in pixels]
    if not arrays:
        raise ValueError("At least one prototype TIFF is required")
    stack = np.stack(arrays)
    if stack.shape[1:] != (13, 64, 64):
        raise ValueError("Prototype spectral arrays must have shape (13,64,64)")

    means = stack.mean(axis=(0, 2, 3))
    stds = stack.std(axis=(0, 2, 3))
    minima = stack.min(axis=(0, 2, 3))
    maxima = stack.max(axis=(0, 2, 3))

    stats = normalization["normalization"]["fit_statistics"]
    norm_means = np.asarray([band["mean"] for band in stats], dtype=np.float32)
    norm_stds = np.asarray([band["population_std"] for band in stats], dtype=np.float32)
    normalized = (arrays[0].astype(np.float64) - norm_means[:, None, None]) / norm_stds[:, None, None]
    normalized_pixel_mean = normalized.mean(axis=(1, 2)).astype(np.float32)

    return {
        "band_order": list(BAND_ORDER),
        "value_type": "original_uint16_pixel_values",
        "original_pixel_mean": [float(value) for value in means],
        "original_pixel_std": [float(value) for value in stds],
        "original_pixel_min": [float(value) for value in minima],
        "original_pixel_max": [float(value) for value in maxima],
        "original_pixel_per_band_std": [float(value) for value in stds],
        "variability_basis": (
            "Population standard deviation over prototype samples, spatial pixels, "
            "and sample pixels are pooled by band"
        ),
        "prototype_sample_count": int(stack.shape[0]),
        "pixel_count_per_band": int(stack.shape[0] * stack.shape[2] * stack.shape[3]),
        "normalized_mean_for_first_prototype": [
            float(value) for value in normalized_pixel_mean
        ],
        "normalization": "train_only_per_band_z_score",
        "normalized_values_are_not_original_pixels": True,
    }


def percentiles_to_rgb(pixels: np.ndarray) -> np.ndarray:
    if pixels.shape != (13, 64, 64):
        raise ValueError("RGB visualization requires a (13,64,64) array")
    rgb_original = pixels[(3, 2, 1), :, :]
    rgb = np.empty((64, 64, 3), dtype=np.uint8)
    for channel in range(3):
        band = rgb_original[channel].astype(np.float32)
        low, high = np.percentile(band, (2.0, 98.0))
        if high <= low:
            high = low + np.finfo(np.float32).eps
        scaled = np.clip((band - low) * 255.0 / (high - low), 0, 255)
        rgb[:, :, channel] = scaled.astype(np.uint8)
    return rgb


def data_spatial_variance_map(pixels: np.ndarray) -> np.ndarray:
    if pixels.shape != (13, 64, 64):
        raise ValueError("Spatial map requires a (13,64,64) array")
    variance = pixels.astype(np.float32).var(axis=0)
    low, high = np.percentile(variance, (2.0, 98.0))
    if high <= low:
        return np.zeros((64, 64), dtype=np.float32)
    return np.clip((variance - low) / (high - low), 0.0, 1.0)


def write_ppm(path: Path, rgb: np.ndarray) -> None:
    if rgb.shape != (64, 64, 3):
        raise ValueError("PPM writer requires 64x64 RGB data")
    header = f"P6\n64 64\n255\n".encode("ascii")
    path.write_bytes(header + rgb.tobytes())


def write_svg(
    path: Path,
    content: str,
    width: int,
    height: int,
) -> None:
    svg = (
        f'<svg xmlns="http://www.w3.org/2000/svg" '
        f'width="{width}" height="{height}" viewBox="0 0 {width} {height}">\n'
        f"{content}\n</svg>\n"
    )
    path.write_text(svg, encoding="utf-8")


def write_prototype_grid(
    output_dir: Path,
    prototypes: list[dict[str, Any]],
    cluster_id: int | None = None,
) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    cell_width = 180
    cell_height = 210
    columns = min(4, max(1, len(prototypes)))
    rows = (len(prototypes) + columns - 1) // columns
    width = columns * cell_width
    height = rows * cell_height
    parts = [
        '<rect width="100%" height="100%" fill="white"/>',
        '<text x="12" y="22" font-family="sans-serif" font-size="16">'
        "Synthetic or real concept prototype grid; synthetic label shown in metadata",
        "</text>",
    ]
    for index, prototype in enumerate(prototypes):
        column = index % columns
        row = index // columns
        x = column * cell_width
        y = row * cell_height + 28
        rgb = prototype["_rgb"]
        small = rgb[::4, ::4]
        block_width = 4
        for py in range(small.shape[0]):
            for px in range(small.shape[1]):
                red, green, blue = (int(value) for value in small[py, px])
                parts.append(
                    f'<rect x="{x + 10 + px * block_width}" '
                    f'y="{y + py * block_width}" '
                    f'width="{block_width}" height="{block_width}" '
                    f'fill="rgb({red},{green},{blue})"/>'
                )
        label = saxutils.escape(
            f"{prototype['relative_tiff_path']} | d={prototype['distance_to_center']:.4f}"
        )
        parts.append(
            f'<text x="{x + 10}" y="{y + 74}" '
            f'font-family="sans-serif" font-size="9">{label}</text>'
        )
    name = (
        f"cluster_{cluster_id}_prototype_grid.svg"
        if cluster_id is not None
        else "prototype_grid.svg"
    )
    path = output_dir / name
    write_svg(path, "\n".join(parts), width, height)
    return path


def write_spectral_profile(
    output_dir: Path,
    cluster_id: int,
    summary: dict[str, Any],
) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    values = np.asarray(summary["original_pixel_mean"], dtype=np.float64)
    stds = np.asarray(
        summary.get(
            "original_pixel_per_band_std",
            [0.0] * len(values),
        ),
        dtype=np.float64,
    )
    left = 55
    right = 35
    top = 30
    bottom = 55
    width = 760
    height = 420
    plot_width = width - left - right
    plot_height = height - top - bottom
    minimum = float((values - stds).min())
    maximum = float((values + stds).max())
    if maximum <= minimum:
        maximum = minimum + 1.0

    points = []
    for index, value in enumerate(values):
        x = left + plot_width * index / (len(values) - 1)
        y = top + plot_height * (1.0 - (value - minimum) / (maximum - minimum))
        points.append(f"{x:.1f},{y:.1f}")
    parts = [
        '<rect width="100%" height="100%" fill="white"/>',
        f'<text x="55" y="20" font-family="sans-serif" font-size="16">'
        f"Cluster {cluster_id}: original mean reflectance per Sentinel-2 band</text>",
    ]
    for index, band in enumerate(BAND_ORDER):
        x = left + plot_width * index / (len(BAND_ORDER) - 1)
        parts.append(
            f'<text x="{x:.1f}" y="{height - 25}" text-anchor="middle" '
            f'font-family="sans-serif" font-size="9">{band}</text>'
        )
    parts.append(
        f'<polyline points="{" ".join(points)}" fill="none" '
        f'stroke="#1f77b4" stroke-width="3"/>'
    )
    for index, (value, std) in enumerate(zip(values, stds)):
        x = left + plot_width * index / (len(values) - 1)
        y_mean = top + plot_height * (
            1.0 - (value - minimum) / (maximum - minimum)
        )
        y_low = top + plot_height * (
            1.0 - (value - std - minimum) / (maximum - minimum)
        )
        y_high = top + plot_height * (
            1.0 - (value + std - minimum) / (maximum - minimum)
        )
        parts.append(
            f'<line x1="{x:.1f}" y1="{y_low:.1f}" '
            f'x2="{x:.1f}" y2="{y_high:.1f}" '
            f'stroke="#ff7f0e" stroke-width="2" opacity="0.8"/>'
        )
        parts.append(
            f'<circle cx="{x:.1f}" cy="{y_mean:.1f}" r="3" '
            f'fill="#1f77b4"/>'
        )
    for index, point in enumerate(points):
        x, y = (float(value) for value in point.split(","))
        parts.append(
            f'<circle cx="{x:.1f}" cy="{y:.1f}" r="4" fill="#1f77b4"/>'
        )
    path = output_dir / f"cluster_{cluster_id}_spectral_profile.svg"
    write_svg(path, "\n".join(parts), width, height)
    return path


def write_class_association_heatmap(
    output_dir: Path,
    associations: list[dict[str, Any]],
) -> Path:
    """Write a no-dependency SVG concept-by-class proportion heatmap."""
    output_dir.mkdir(parents=True, exist_ok=True)
    if not associations:
        raise ValueError("At least one concept association is required")
    class_names = list(associations[0]["class_proportions"].keys())
    if not class_names:
        raise ValueError("Concept associations contain no class names")
    cell_width = 72
    cell_height = 34
    left = 110
    top = 55
    width = left + cell_width * len(class_names) + 20
    height = top + cell_height * len(associations) + 40
    parts = [
        '<rect width="100%" height="100%" fill="white"/>',
        '<text x="110" y="25" font-family="sans-serif" font-size="16">'
        "Concept-to-class proportions (descriptive only)</text>",
    ]
    for column, name in enumerate(class_names):
        x = left + column * cell_width
        parts.append(
            f'<text x="{x + cell_width / 2:.1f}" y="45" '
            f'text-anchor="middle" font-family="sans-serif" '
            f'font-size="8">{html.escape(name)}</text>'
        )
    for row, association in enumerate(associations):
        y = top + row * cell_height
        cluster_id = association["cluster_id"]
        parts.append(
            f'<text x="8" y="{y + 22}" font-family="sans-serif" '
            f'font-size="10">concept {cluster_id}</text>'
        )
        for column, name in enumerate(class_names):
            proportion = float(
                association["class_proportions"][name]
            )
            intensity = int(255 * (1.0 - proportion))
            parts.append(
                f'<rect x="{left + column * cell_width}" y="{y}" '
                f'width="{cell_width}" height="{cell_height}" '
                f'fill="rgb({intensity},{intensity},{int(120 + 135 * proportion)})" '
                f'stroke="white"/>'
            )
            parts.append(
                f'<text x="{left + column * cell_width + cell_width / 2:.1f}" '
                f'y="{y + 22}" text-anchor="middle" '
                f'font-family="sans-serif" font-size="9">'
                f"{proportion:.2f}</text>"
            )
    path = output_dir / "concept_class_association_heatmap.svg"
    write_svg(path, "\n".join(parts), width, height)
    return path


def write_consistency_chart(
    output_dir: Path,
    consistency: list[dict[str, Any]],
) -> Path:
    """Write a no-dependency SVG prototype consistency comparison."""
    output_dir.mkdir(parents=True, exist_ok=True)
    width = 760
    height = 420
    left = 70
    bottom = 55
    top = 30
    plot_height = height - top - bottom
    plot_width = width - left - 40
    values = [
        float(item["feature_mean_distance_to_center"])
        for item in consistency
    ]
    maximum = max(values) if values else 1.0
    if maximum <= 0:
        maximum = 1.0
    bar_width = plot_width / max(1, len(consistency))
    parts = [
        '<rect width="100%" height="100%" fill="white"/>',
        '<text x="70" y="20" font-family="sans-serif" font-size="16">'
        "Prototype consistency: mean feature distance to cluster center</text>",
    ]
    for index, item in enumerate(consistency):
        value = values[index]
        bar_height = plot_height * value / maximum
        x = left + index * bar_width
        y = height - bottom - bar_height
        parts.append(
            f'<rect x="{x + 8:.1f}" y="{y:.1f}" '
            f'width="{bar_width - 16:.1f}" height="{bar_height:.1f}" '
            f'fill="#59a14f"/>'
        )
        parts.append(
            f'<text x="{x + bar_width / 2:.1f}" y="{height - 28}" '
            f'text-anchor="middle" font-family="sans-serif" '
            f'font-size="10">concept {item["cluster_id"]}</text>'
        )
        parts.append(
            f'<text x="{x + bar_width / 2:.1f}" y="{y - 5:.1f}" '
            f'text-anchor="middle" font-family="sans-serif" '
            f'font-size="9">{value:.3f}</text>'
        )
    path = output_dir / "prototype_consistency.svg"
    write_svg(path, "\n".join(parts), width, height)
    return path


def write_cluster_size_chart(
    output_dir: Path,
    cluster_sizes: dict[int, int],
) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    width = 760
    height = 420
    left = 70
    bottom = 55
    top = 30
    plot_height = height - top - bottom
    plot_width = width - left - 40
    maximum = max(cluster_sizes.values()) if cluster_sizes else 1
    bar_width = plot_width / max(1, len(cluster_sizes))
    parts = [
        '<rect width="100%" height="100%" fill="white"/>',
        '<text x="70" y="20" font-family="sans-serif" font-size="16">'
        "Training cluster sizes</text>",
    ]
    for index, cluster_id in enumerate(sorted(cluster_sizes)):
        count = cluster_sizes[cluster_id]
        bar_height = plot_height * count / maximum
        x = left + index * bar_width
        y = height - bottom - bar_height
        parts.append(
            f'<rect x="{x + 8:.1f}" y="{y:.1f}" '
            f'width="{bar_width - 16:.1f}" height="{bar_height:.1f}" '
            f'fill="#4c78a8"/>'
        )
        parts.append(
            f'<text x="{x + bar_width / 2:.1f}" y="{height - 28}" '
            f'text-anchor="middle" font-family="sans-serif" font-size="10">'
            f"{cluster_id}</text>"
        )
        parts.append(
            f'<text x="{x + bar_width / 2:.1f}" y="{y - 5:.1f}" '
            f'text-anchor="middle" font-family="sans-serif" font-size="9">'
            f"{count}</text>"
        )
    path = output_dir / "cluster_sizes.svg"
    write_svg(path, "\n".join(parts), width, height)
    return path


def write_spatial_variance_map(
    output_dir: Path,
    cluster_id: int,
    prototype_index: int,
    variance_map: np.ndarray,
) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    parts = [
        '<rect width="100%" height="100%" fill="white"/>',
        f'<text x="8" y="14" font-family="sans-serif" font-size="10">'
        f"Data-derived spectral variance proxy, cluster {cluster_id}</text>",
    ]
    block = 4
    for py in range(variance_map.shape[0]):
        for px in range(variance_map.shape[1]):
            intensity = int(255 * (1.0 - variance_map[py, px]))
            parts.append(
                f'<rect x="{px * block}" y="{20 + py * block}" '
                f'width="{block}" height="{block}" '
                f'fill="rgb({intensity},{intensity},255)"/>'
            )
    path = output_dir / f"cluster_{cluster_id}_prototype_{prototype_index}_spatial.svg"
    write_svg(path, "\n".join(parts), 256, 276)
    return path


def run_prototype_selection(
    *,
    feature_dir: Path,
    clustering_dir: Path,
    output_dir: Path,
    representation: str,
    prototype_count: int = 5,
) -> dict[str, Any]:
    feature_dir = feature_dir.resolve()
    clustering_dir = clustering_dir.resolve()
    output_dir = output_dir.resolve()
    if prototype_count < 1:
        raise ValueError("prototype_count must be positive")
    if output_dir.exists():
        raise FileExistsError(f"Refusing to overwrite output directory: {output_dir}")
    feature_report, _ = validate_feature_artifact_provenance(feature_dir)
    for required in (
        feature_dir,
        clustering_dir,
    ):
        if not required.is_dir():
            raise FileNotFoundError(f"Required artifact directory missing: {required}")

    train_feature_path = feature_dir / "train" / f"{representation}.npy"
    train_metadata_path = feature_dir / "train" / "sample_metadata.csv"
    assignment_path = clustering_dir / "train_cluster_assignments.npy"
    assignment_csv_path = clustering_dir / "train_cluster_assignments.csv"
    fitted_path = clustering_dir / "fitted_clustering.npz"
    metadata_path = clustering_dir / "clustering_metadata.json"
    for path in (
        train_feature_path,
        train_metadata_path,
        assignment_path,
        assignment_csv_path,
        fitted_path,
        metadata_path,
    ):
        if not path.is_file():
            raise FileNotFoundError(f"Required Phase 5/6 artifact missing: {path}")

    training_features = validate_feature_matrix(
        np.load(train_feature_path, mmap_mode="r"),
        "training_features",
    )
    cluster_labels = np.load(assignment_path)
    if cluster_labels.ndim != 1:
        raise ValueError("Training cluster assignments must be one-dimensional")
    if not np.issubdtype(cluster_labels.dtype, np.integer):
        raise ValueError("Training cluster assignments must contain integers")

    with train_metadata_path.open("r", newline="", encoding="utf-8") as stream:
        train_metadata = list(csv.DictReader(stream))
    with assignment_csv_path.open("r", newline="", encoding="utf-8") as stream:
        assignment_rows = list(csv.DictReader(stream))

    if len(train_metadata) != training_features.shape[0]:
        raise ValueError("Training feature and metadata row counts differ")
    if len(assignment_rows) != cluster_labels.shape[0]:
        raise ValueError("Training assignment CSV and NPY row counts differ")
    for index, (metadata, assignment) in enumerate(
        zip(train_metadata, assignment_rows)
    ):
        if int(metadata["feature_row_index"]) != index:
            raise ValueError(f"Training metadata index mismatch at row {index}")
        if int(assignment["feature_row_index"]) != index:
            raise ValueError(f"Training assignment index mismatch at row {index}")
        if int(assignment["cluster_id"]) != int(cluster_labels[index]):
            raise ValueError(f"Training assignment disagreement at row {index}")

    clustering_metadata = json.loads(metadata_path.read_text(encoding="utf-8-sig"))
    algorithm = clustering_metadata.get("algorithm", "kmeans")
    noise_label = clustering_metadata.get("noise_label")
    if algorithm not in {"kmeans", "gmm", "hdbscan"}:
        raise RuntimeError("Unsupported clustering algorithm in Phase 6 metadata")
    if noise_label is not None and algorithm != "hdbscan":
        raise RuntimeError("Only HDBSCAN may declare a noise label")
    if algorithm == "hdbscan":
        if noise_label != -1:
            raise RuntimeError("HDBSCAN noise_label must be -1")
    is_synthetic = require_matching_artifact_origin(
        feature_report,
        clustering_metadata,
        parent_stage="Phase 5",
        child_stage="Phase 6",
    )
    if clustering_metadata.get("representation") != representation:
        raise ValueError(
            "Clustering and prototype representations do not match"
        )
    if clustering_metadata.get("train_only") is not True:
        raise RuntimeError("Phase 6 metadata does not declare training-only fitting")
    if clustering_metadata.get("test_used_only_for_assignment") is not True:
        raise RuntimeError("Phase 6 metadata does not restrict test use to assignment")
    clustering_provenance = clustering_metadata.get("provenance")
    if not isinstance(clustering_provenance, dict):
        raise RuntimeError("Phase 6 metadata is missing artifact provenance")
    expected_clustering_inputs = {
        "feature_metadata_sha256": sha256_file(
            feature_dir / "feature_metadata.json"
        ),
        "training_features_sha256": sha256_file(train_feature_path),
    }
    for field, expected in expected_clustering_inputs.items():
        if clustering_provenance.get(field) != expected:
            raise RuntimeError(
                f"Phase 6 artifact provenance mismatch for {field}"
            )

    fitted = np.load(fitted_path, allow_pickle=False)
    try:
        projected = transform_training_features(training_features, fitted)
        cluster_centers = np.asarray(fitted["cluster_centers"], dtype=np.float32)
    finally:
        fitted.close()

    normalization_path = preprocess_eurosat.OUTPUT_PATH
    if not normalization_path.is_file():
        raise FileNotFoundError(
            f"Normalization metadata missing: {normalization_path}"
        )
    normalization = json.loads(normalization_path.read_text(encoding="utf-8-sig"))
    geometry = load_manifest_geometry()

    output_dir.parent.mkdir(parents=True, exist_ok=True)
    temporary = Path(
        tempfile.mkdtemp(prefix=f".{output_dir.name}.", dir=output_dir.parent)
    )
    temporary.mkdir(exist_ok=True)
    started = time.perf_counter()
    try:
        cluster_sizes = {
            int(cluster_id): int(np.count_nonzero(cluster_labels == cluster_id))
            for cluster_id in np.unique(cluster_labels)
            if int(cluster_id) >= 0
        }
        noise_count = int(np.count_nonzero(cluster_labels < 0))
        noise_rate = float(noise_count / cluster_labels.size)
        if not cluster_sizes:
            raise RuntimeError(
                "HDBSCAN has no non-noise training concepts; prototype generation "
                "cannot proceed."
            )
        concept_records: list[dict[str, Any]] = []
        class_associations: list[dict[str, Any]] = []
        consistency_records: list[dict[str, Any]] = []
        for cluster_id in sorted(cluster_sizes):
            prototypes = rank_prototypes(
                projected,
                cluster_centers,
                cluster_labels,
                train_metadata,
                cluster_id,
                prototype_count,
            )
            prototype_pixels = []
            missing_representatives: list[dict[str, str]] = []
            for rank, prototype in enumerate(prototypes):
                relative = prototype["relative_tiff_path"]
                pixels, retrieval_error = retrieve_representative_patch(
                    relative,
                    prototype["source_sha256"],
                )
                if pixels is None:
                    missing_representatives.append(
                        {
                            "relative_tiff_path": relative,
                            "feature_row_index": str(
                                prototype["feature_row_index"]
                            ),
                            "reason": retrieval_error or "Satellite patch unavailable",
                        }
                    )
                    prototype["image_status"] = "missing_or_invalid"
                    continue
                prototype_pixels.append(pixels)
                rgb = percentiles_to_rgb(pixels)
                prototype["_rgb"] = rgb
                prototype["_spatial_map"] = data_spatial_variance_map(pixels)
                prototype["rgb_ppm"] = f"cluster_{cluster_id}_prototype_{rank + 1}.ppm"
                prototype["image_status"] = "available"
                write_ppm(
                    temporary / prototype["rgb_ppm"],
                    rgb,
                )
                geometry_row = geometry.get(relative)
                if geometry_row:
                    for field in (
                        "source_epsg",
                        "footprint_bounds_minx",
                        "footprint_bounds_miny",
                        "footprint_bounds_maxx",
                        "footprint_bounds_maxy",
                        "footprint_crs",
                        "pixel_scale_x_m",
                        "pixel_scale_y_m",
                    ):
                        if field in geometry_row:
                            prototype[field] = geometry_row[field]

            available_prototypes = [
                prototype
                for prototype in prototypes
                if "_rgb" in prototype
            ]
            summary = (
                spectral_summary(prototype_pixels, normalization)
                if prototype_pixels
                else None
            )
            for rank, prototype in enumerate(available_prototypes):
                write_spatial_variance_map(
                    temporary,
                    cluster_id,
                    rank + 1,
                    prototype["_spatial_map"],
                )

            visualizations: dict[str, str] = {}
            if available_prototypes:
                grid_path = write_prototype_grid(
                    temporary,
                    available_prototypes,
                    cluster_id=cluster_id,
                )
                visualizations["prototype_grid"] = grid_path.name
            if summary is not None:
                profile_path = write_spectral_profile(
                    temporary,
                    cluster_id,
                    summary,
                )
                visualizations["spectral_profile"] = profile_path.name
            for prototype in prototypes:
                prototype.pop("_rgb", None)
                prototype.pop("_spatial_map", None)
            class_association = concept_class_association(
                cluster_labels,
                train_metadata,
                (
                    preprocess_eurosat.EXPECTED_CLASSES
                    if all(
                        row["class_label"] in preprocess_eurosat.EXPECTED_CLASSES
                        for row in train_metadata
                    )
                    else sorted(
                        set(row["class_label"] for row in train_metadata)
                    )
                ),
                cluster_id,
            )
            consistency = prototype_consistency(
                projected,
                cluster_labels,
                cluster_centers,
                available_prototypes,
                cluster_id,
            )
            class_associations.append(class_association)
            consistency_records.append(consistency)
            concept_records.append(
                {
                    "cluster_id": cluster_id,
                    "cluster_size": cluster_sizes[cluster_id],
                    "prototype_count": len(prototypes),
                    "available_satellite_patch_count": len(
                        available_prototypes
                    ),
                    "missing_satellite_patch_count": len(
                        missing_representatives
                    ),
                    "missing_satellite_patches": missing_representatives,
                    "prototypes": prototypes,
                    "spectral_summary": summary,
                    "class_association": class_association,
                    "prototype_consistency": consistency,
                    "visualizations": visualizations,
                    "semantic_label": None,
                    "interpretation_status": "unassigned; descriptive statistics only",
                }
            )

        cluster_sizes_path = temporary / "cluster_sizes.csv"
        with cluster_sizes_path.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(
                stream,
                fieldnames=["cluster_id", "training_sample_count"],
            )
            writer.writeheader()
            for cluster_id, count in sorted(cluster_sizes.items()):
                writer.writerow(
                    {
                        "cluster_id": cluster_id,
                        "training_sample_count": count,
                    }
                )
        cluster_sizes_plot = write_cluster_size_chart(
            temporary,
            cluster_sizes,
        )
        class_heatmap = write_class_association_heatmap(
            temporary,
            class_associations,
        )
        consistency_plot = write_consistency_chart(
            temporary,
            consistency_records,
        )

        prototype_report = {
            "experiment_name": "concept_prototype_selection",
            "representation": representation,
            "prototype_count": prototype_count,
            "seed": clustering_metadata.get("seed"),
            "train_only": True,
            "algorithm": algorithm,
            "noise_label": noise_label,
            "noise_count": noise_count,
            "noise_rate": noise_rate,
            "synthetic_output": is_synthetic,
            "semantic_labels": "none; human interpretation required",
            "band_order": list(BAND_ORDER),
            "rgb_mapping": "Sentinel-2 TIFF bands 4,3,2 as R,G,B",
            "rgb_display": "per-band 2-98 percentile scaling",
            "spatial_localization": "data-derived spectral variance proxy; not model attribution",
            "feature_dir": str(feature_dir),
            "clustering_dir": str(clustering_dir),
            "provenance": {
                "feature_metadata_sha256": expected_clustering_inputs[
                    "feature_metadata_sha256"
                ],
                "training_features_sha256": expected_clustering_inputs[
                    "training_features_sha256"
                ],
                "phase6_metadata_sha256": sha256_file(metadata_path),
                "phase6_assignments_sha256": sha256_file(assignment_path),
                "phase6_fitted_model_sha256": sha256_file(fitted_path),
            },
            "clustering_metadata": clustering_metadata,
            "normalization_sha256": sha256_file(normalization_path),
            "dataset_manifest_sha256": sha256_file(
                preprocess_eurosat.PROJECT_ROOT
                / "data"
                / "processed"
                / "splits"
                / "split_manifest.csv"
            ),
            "elapsed_seconds": time.perf_counter() - started,
            "clusters": concept_records,
            "cluster_sizes_visualization": cluster_sizes_plot.name,
            "visualization_outputs": {
                "cluster_sizes": cluster_sizes_plot.name,
                "concept_class_association": class_heatmap.name,
                "prototype_consistency": consistency_plot.name,
            },
            "class_associations": class_associations,
            "prototype_consistency": consistency_records,
        }
        if is_synthetic:
            prototype_report["synthetic_reason"] = feature_report[
                "synthetic_reason"
            ]
        with (temporary / "prototypes.json").open(
            "w",
            encoding="utf-8",
            newline="\n",
        ) as stream:
            json.dump(
                prototype_report,
                stream,
                indent=2,
                sort_keys=True,
                allow_nan=False,
            )
            stream.write("\n")

        output_dir.parent.mkdir(parents=True, exist_ok=True)
        os.replace(temporary, output_dir)
    except Exception:
        if temporary.exists():
            shutil.rmtree(temporary)
        raise

    output_label = "Synthetic prototypes" if is_synthetic else "Concept prototypes"
    print(f"{output_label} complete: {output_dir}", flush=True)
    return json.loads(
        (output_dir / "prototypes.json").read_text(encoding="utf-8")
    )

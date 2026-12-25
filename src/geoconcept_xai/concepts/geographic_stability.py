"""Training-only seed and spatial-group stability for discovered concepts."""

from __future__ import annotations

import csv
import hashlib
import json
import os
import platform
import shutil
import tempfile
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import scipy
import sklearn
from sklearn.decomposition import PCA
from scipy.optimize import linear_sum_assignment
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score
from sklearn.preprocessing import StandardScaler

from geoconcept_xai.concepts.clustering import (
    hdbscan_downstream_assignment,
    validate_features,
)
from geoconcept_xai.concepts.integration import (
    require_matching_artifact_origin,
    sha256_file,
    validate_feature_artifact_provenance,
)
from geoconcept_xai.concepts.prototypes import transform_training_features
from scripts import preprocess_eurosat


def _read_json(path: Path, label: str) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(f"{label} not found: {path}")
    document = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(document, dict):
        raise ValueError(f"{label} must contain a JSON object")
    return document


def _read_csv(path: Path, label: str) -> list[dict[str, str]]:
    if not path.is_file():
        raise FileNotFoundError(f"{label} not found: {path}")
    with path.open("r", newline="", encoding="utf-8-sig") as stream:
        rows = list(csv.DictReader(stream))
    if not rows:
        raise ValueError(f"{label} contains no rows")
    return rows


def _require_fields(
    rows: Sequence[Mapping[str, str]],
    fields: set[str],
    label: str,
) -> None:
    if not rows:
        raise ValueError(f"{label} contains no rows")
    missing = {
        field
        for row in rows
        for field in fields
        if field not in row
    }
    if missing:
        raise ValueError(
            f"{label} is missing required fields: {', '.join(sorted(missing))}"
        )


def _validate_config(config: Mapping[str, Any]) -> dict[str, Any]:
    experiment_name = config.get("experiment_name")
    if not isinstance(experiment_name, str) or not experiment_name.strip():
        raise ValueError("experiment_name must be a nonempty string")
    if config.get("device") != "cpu":
        raise ValueError("Geographic stability analysis is CPU-only")
    seeds = config.get("random_seeds")
    if (
        not isinstance(seeds, list)
        or len(seeds) < 2
        or any(
            not isinstance(seed, int)
            or isinstance(seed, bool)
            or not 0 <= seed < 2**32
            for seed in seeds
        )
        or len(set(seeds)) != len(seeds)
    ):
        raise ValueError(
            "random_seeds must contain at least two unique 32-bit nonnegative integers"
        )

    resampling = config.get("spatial_group_resampling")
    if not isinstance(resampling, dict):
        raise ValueError("spatial_group_resampling must be an object")
    replicates = resampling.get("replicates")
    group_fraction = resampling.get("group_fraction")
    seed = resampling.get("seed")
    if (
        not isinstance(replicates, int)
        or isinstance(replicates, bool)
        or replicates < 2
    ):
        raise ValueError("spatial resampling requires at least two replicates")
    if (
        not isinstance(group_fraction, (int, float))
        or isinstance(group_fraction, bool)
        or not 0 < group_fraction < 1
    ):
        raise ValueError("group_fraction must be strictly between zero and one")
    if (
        not isinstance(seed, int)
        or isinstance(seed, bool)
        or not 0 <= seed < 2**32
    ):
        raise ValueError("spatial resampling seed must be a 32-bit nonnegative integer")

    thresholds = config.get("thresholds")
    if not isinstance(thresholds, dict):
        raise ValueError("thresholds must be an object")
    minimum_concept_samples = thresholds.get("minimum_concept_samples")
    minimum_concept_fraction = thresholds.get("minimum_concept_fraction")
    minimum_region_samples = thresholds.get("minimum_region_samples")
    jaccard_threshold = thresholds.get("unstable_mean_jaccard")
    if (
        not isinstance(minimum_concept_samples, int)
        or isinstance(minimum_concept_samples, bool)
        or minimum_concept_samples < 1
    ):
        raise ValueError("minimum_concept_samples must be positive")
    if (
        not isinstance(minimum_concept_fraction, (int, float))
        or isinstance(minimum_concept_fraction, bool)
        or not 0 <= minimum_concept_fraction <= 1
    ):
        raise ValueError("minimum_concept_fraction must be between zero and one")
    if (
        not isinstance(minimum_region_samples, int)
        or isinstance(minimum_region_samples, bool)
        or minimum_region_samples < 1
    ):
        raise ValueError("minimum_region_samples must be positive")
    if (
        not isinstance(jaccard_threshold, (int, float))
        or isinstance(jaccard_threshold, bool)
        or not 0 <= jaccard_threshold <= 1
    ):
        raise ValueError("unstable_mean_jaccard must be between zero and one")
    if config.get("nmi_average_method") not in {
        "min",
        "geometric",
        "arithmetic",
        "max",
    }:
        raise ValueError("Unsupported NMI average method")
    return dict(config)


def align_cluster_labels(
    reference: np.ndarray,
    candidate: np.ndarray,
    cluster_count: int,
) -> tuple[np.ndarray, dict[int, int]]:
    """Align arbitrary candidate IDs to reference IDs by maximum overlap."""
    reference = np.asarray(reference)
    candidate = np.asarray(candidate)
    if (
        reference.ndim != 1
        or candidate.ndim != 1
        or reference.shape != candidate.shape
        or reference.size == 0
    ):
        raise ValueError("Cluster assignments must be nonempty aligned vectors")
    if (
        not isinstance(cluster_count, int)
        or cluster_count < 2
        or not np.issubdtype(reference.dtype, np.integer)
        or not np.issubdtype(candidate.dtype, np.integer)
        or np.any(reference < 0)
        or np.any(candidate < 0)
        or np.any(reference >= cluster_count)
        or np.any(candidate >= cluster_count)
    ):
        raise ValueError("Cluster assignments contain invalid cluster IDs")

    contingency = np.zeros((cluster_count, cluster_count), dtype=np.int64)
    np.add.at(contingency, (reference, candidate), 1)
    reference_ids, candidate_ids = linear_sum_assignment(-contingency)
    mapping = {
        int(candidate_id): int(reference_id)
        for reference_id, candidate_id in zip(reference_ids, candidate_ids)
    }
    aligned = np.fromiter(
        (mapping[int(label)] for label in candidate),
        dtype=np.int64,
        count=candidate.size,
    )
    return aligned, mapping


def per_concept_jaccard(
    reference: np.ndarray,
    candidate: np.ndarray,
    cluster_count: int,
) -> dict[int, float]:
    reference = np.asarray(reference)
    candidate = np.asarray(candidate)
    if reference.ndim != 1 or reference.shape != candidate.shape:
        raise ValueError("Cluster assignments must be aligned one-dimensional vectors")
    scores: dict[int, float] = {}
    for cluster_id in range(cluster_count):
        reference_mask = reference == cluster_id
        candidate_mask = candidate == cluster_id
        union = np.count_nonzero(reference_mask | candidate_mask)
        scores[cluster_id] = (
            float(np.count_nonzero(reference_mask & candidate_mask) / union)
            if union
            else 0.0
        )
    return scores


def partition_metrics(
    reference: np.ndarray,
    candidate: np.ndarray,
    *,
    nmi_average_method: str = "arithmetic",
) -> dict[str, float]:
    reference = np.asarray(reference)
    candidate = np.asarray(candidate)
    if (
        reference.ndim != 1
        or candidate.ndim != 1
        or reference.shape != candidate.shape
        or reference.size < 2
    ):
        raise ValueError("Metric inputs must be aligned vectors with at least two rows")
    return {
        "adjusted_rand_index": float(adjusted_rand_score(reference, candidate)),
        "normalized_mutual_information": float(
            normalized_mutual_info_score(
                reference,
                candidate,
                average_method=nmi_average_method,
            )
        ),
    }


def _pairwise_summary(
    assignments: Sequence[tuple[str, np.ndarray]],
    *,
    nmi_average_method: str,
) -> dict[str, Any]:
    pairs: list[dict[str, Any]] = []
    for left_index, (left_name, left_labels) in enumerate(assignments):
        for right_name, right_labels in assignments[left_index + 1 :]:
            pairs.append(
                {
                    "left": left_name,
                    "right": right_name,
                    **partition_metrics(
                        left_labels,
                        right_labels,
                        nmi_average_method=nmi_average_method,
                    ),
                }
            )
    if not pairs:
        raise ValueError("At least two assignments are required for pairwise metrics")
    return {
        "pair_count": len(pairs),
        "mean_adjusted_rand_index": float(
            np.mean([pair["adjusted_rand_index"] for pair in pairs])
        ),
        "minimum_adjusted_rand_index": float(
            np.min([pair["adjusted_rand_index"] for pair in pairs])
        ),
        "mean_normalized_mutual_information": float(
            np.mean(
                [pair["normalized_mutual_information"] for pair in pairs]
            )
        ),
        "minimum_normalized_mutual_information": float(
            np.min(
                [pair["normalized_mutual_information"] for pair in pairs]
            )
        ),
        "pairs": pairs,
    }


def _compare_to_reference(
    reference: np.ndarray,
    candidate: np.ndarray,
    cluster_count: int,
    nmi_average_method: str,
) -> dict[str, Any]:
    aligned, mapping = align_cluster_labels(reference, candidate, cluster_count)
    return {
        **partition_metrics(
            reference,
            candidate,
            nmi_average_method=nmi_average_method,
        ),
        "candidate_to_reference_cluster_id": {
            str(key): value for key, value in sorted(mapping.items())
        },
        "per_concept_jaccard": {
            str(key): value
            for key, value in per_concept_jaccard(
                reference,
                aligned,
                cluster_count,
            ).items()
        },
    }


def _fit_seeded_pipeline(
    training_features: np.ndarray,
    fit_indices: np.ndarray,
    *,
    cluster_count: int,
    pca_components: int,
    seed: int,
    n_init: int,
    max_iter: int,
) -> np.ndarray:
    fit_features = validate_features(
        training_features[fit_indices],
        "stability_fit_features",
    )
    if fit_features.shape[0] <= cluster_count:
        raise ValueError(
            "Stability fit rows must exceed the selected cluster count"
        )
    if pca_components > min(fit_features.shape):
        raise ValueError(
            "Stability fit rows/features cannot support selected PCA dimensions"
        )
    scaler = StandardScaler(copy=True)
    fit_scaled = scaler.fit_transform(fit_features)
    if not np.isfinite(fit_scaled).all():
        raise ValueError("Stability scaler produced nonfinite training values")
    pca = PCA(
        n_components=pca_components,
        svd_solver="full",
        random_state=seed,
    )
    fit_projected = pca.fit_transform(fit_scaled).astype(np.float32)
    if (
        not np.isfinite(fit_projected).all()
        or float(fit_projected.var()) <= np.finfo(np.float32).eps
    ):
        raise ValueError("Stability PCA produced degenerate training features")
    all_scaled = scaler.transform(training_features)
    all_projected = pca.transform(all_scaled).astype(np.float32)
    if not np.isfinite(all_projected).all():
        raise ValueError("Stability PCA produced nonfinite common-sample features")

    estimator = KMeans(
        n_clusters=cluster_count,
        init="k-means++",
        n_init=n_init,
        max_iter=max_iter,
        random_state=seed,
        algorithm="lloyd",
    )
    fit_labels = estimator.fit_predict(fit_projected)
    if np.unique(fit_labels).size != cluster_count:
        raise RuntimeError(
            "K-Means produced an empty concept during stability analysis"
        )
    return estimator.predict(all_projected).astype(np.int64)


def _geographic_group_summaries(
    group_ids: Sequence[str],
    labels: np.ndarray,
    cluster_count: int,
    minimum_samples: int,
) -> list[dict[str, Any]]:
    groups = np.asarray(group_ids, dtype=str)
    if groups.ndim != 1 or groups.shape[0] != labels.shape[0]:
        raise ValueError("Geographic groups are not aligned with cluster assignments")
    if np.any(groups == ""):
        raise ValueError("Geographic metadata contains an empty group identifier")
    unique_groups, inverse = np.unique(groups, return_inverse=True)
    sample_counts = np.bincount(inverse, minlength=unique_groups.size)
    cluster_counts = np.vstack(
        [
            np.bincount(
                inverse[labels == cluster_id],
                minlength=unique_groups.size,
            )
            for cluster_id in range(cluster_count)
        ]
    )
    summaries: list[dict[str, Any]] = []
    for group_index, group_id in enumerate(unique_groups.tolist()):
        total = int(sample_counts[group_index])
        summary: dict[str, Any] = {
            "group_id": group_id,
            "sample_count": total,
            "low_support": total < minimum_samples,
        }
        for cluster_id in range(cluster_count):
            count = int(cluster_counts[cluster_id, group_index])
            summary[f"cluster_{cluster_id}_count"] = int(count)
            summary[f"cluster_{cluster_id}_fraction"] = float(count / total)
        summaries.append(summary)
    return summaries


def _concept_stability_summaries(
    reference: np.ndarray,
    component_ids: Sequence[str],
    utm_zones: Sequence[str],
    seed_comparisons: Sequence[Mapping[str, Any]],
    spatial_comparisons: Sequence[Mapping[str, Any]],
    thresholds: Mapping[str, Any],
) -> list[dict[str, Any]]:
    cluster_count = int(np.max(reference)) + 1
    summaries: list[dict[str, Any]] = []
    for cluster_id in range(cluster_count):
        reference_mask = reference == cluster_id
        sample_count = int(reference_mask.sum())
        seed_scores = [
            float(comparison["per_concept_jaccard"][str(cluster_id)])
            for comparison in seed_comparisons
        ]
        spatial_scores = [
            float(comparison["per_concept_jaccard"][str(cluster_id)])
            for comparison in spatial_comparisons
        ]
        mean_seed_jaccard = float(np.mean(seed_scores))
        mean_spatial_jaccard = float(np.mean(spatial_scores))
        concept_indices = np.flatnonzero(reference_mask)
        summaries.append(
            {
                "cluster_id": cluster_id,
                "sample_count": sample_count,
                "sample_fraction": float(sample_count / reference.size),
                "component_coverage": len(
                    {component_ids[index] for index in concept_indices}
                ),
                "utm_zone_coverage": len(
                    {utm_zones[index] for index in concept_indices}
                ),
                "mean_seed_jaccard": mean_seed_jaccard,
                "minimum_seed_jaccard": float(np.min(seed_scores)),
                "mean_spatial_resample_jaccard": mean_spatial_jaccard,
                "minimum_spatial_resample_jaccard": float(
                    np.min(spatial_scores)
                ),
                "unstable": min(mean_seed_jaccard, mean_spatial_jaccard)
                < thresholds["unstable_mean_jaccard"],
                "underrepresented": (
                    sample_count < thresholds["minimum_concept_samples"]
                    or sample_count / reference.size
                    < thresholds["minimum_concept_fraction"]
                ),
            }
        )
    return summaries


def _validate_and_load_inputs(
    feature_dir: Path,
    clustering_dir: Path,
    representation: str,
) -> dict[str, Any]:
    feature_dir = feature_dir.resolve()
    clustering_dir = clustering_dir.resolve()
    if not feature_dir.is_dir():
        raise FileNotFoundError(f"Feature directory not found: {feature_dir}")
    if not clustering_dir.is_dir():
        raise FileNotFoundError(f"Clustering directory not found: {clustering_dir}")

    manifest_rows, split_metadata, manifest_sha256, split_metadata_sha256 = (
        preprocess_eurosat.load_verified_manifest()
    )
    normalization_path = preprocess_eurosat.OUTPUT_PATH
    model_config_path = (
        preprocess_eurosat.PROJECT_ROOT / "configs" / "geoconceptnet.json"
    )
    if not normalization_path.is_file():
        raise FileNotFoundError(
            f"Verified normalization configuration not found: {normalization_path}"
        )
    if not model_config_path.is_file():
        raise FileNotFoundError(f"Model configuration not found: {model_config_path}")

    feature_report_path = feature_dir / "feature_metadata.json"
    feature_report, feature_is_synthetic = validate_feature_artifact_provenance(
        feature_dir
    )
    expected_provenance = {
        "manifest_sha256": manifest_sha256,
        "split_metadata_sha256": split_metadata_sha256,
        "normalization_sha256": sha256_file(normalization_path),
        "model_config_sha256": sha256_file(model_config_path),
    }
    for field, expected in expected_provenance.items():
        if feature_report.get(field) != expected:
            raise RuntimeError(
                f"Phase 5 feature provenance mismatch for {field}"
            )
    if feature_report.get("normalization_fit_split") != "train":
        raise RuntimeError("Phase 5 features do not declare train-only normalization")

    clustering_report = _read_json(
        clustering_dir / "clustering_metadata.json",
        "Phase 6 clustering metadata",
    )
    is_synthetic = require_matching_artifact_origin(
        feature_report,
        clustering_report,
        parent_stage="Phase 5",
        child_stage="Phase 6",
    )
    if is_synthetic != feature_is_synthetic:
        raise RuntimeError("Phase 5 origin validation produced inconsistent results")
    if clustering_report.get("train_only") is not True:
        raise RuntimeError("Phase 6 clustering does not declare training-only fitting")
    if clustering_report.get("test_used_only_for_assignment") is not True:
        raise RuntimeError("Phase 6 clustering does not declare test-only assignment")
    if clustering_report.get("representation") != representation:
        raise RuntimeError(
            "Requested representation differs from Phase 6 clustering metadata"
        )
    clustering_split_counts = clustering_report.get("split_counts")
    if not isinstance(clustering_split_counts, dict):
        raise RuntimeError("Phase 6 metadata is missing split counts")
    selected = clustering_report.get("selected")
    if not isinstance(selected, dict) or selected.get("selection_status") != "valid":
        raise RuntimeError("Phase 6 metadata has no valid selected clustering")
    cluster_count = selected.get("k")
    pca_components = selected.get("pca_components")
    n_init = clustering_report.get("n_init")
    max_iter = clustering_report.get("max_iter")
    for name, value in (
        ("selected k", cluster_count),
        ("selected PCA components", pca_components),
        ("Phase 6 n_init", n_init),
        ("Phase 6 max_iter", max_iter),
    ):
        if not isinstance(value, int) or isinstance(value, bool) or value < 1:
            raise RuntimeError(f"Invalid {name} in Phase 6 metadata")
    if cluster_count < 2:
        raise RuntimeError("Phase 6 selected fewer than two concepts")

    representation_metadata = feature_report.get("representations")
    representation_contract = (
        representation_metadata.get(representation)
        if isinstance(representation_metadata, dict)
        else None
    )
    dimensions = (
        representation_contract.get("shape")
        if isinstance(representation_contract, dict)
        else None
    )
    if (
        not isinstance(dimensions, list)
        or len(dimensions) != 1
        or not isinstance(dimensions[0], int)
        or isinstance(dimensions[0], bool)
        or dimensions[0] < 1
    ):
        raise RuntimeError("Phase 5 representation dimensions are missing")

    train_manifest_rows = [
        row for row in manifest_rows if row["split_name"] == "train"
    ]
    _require_fields(
        train_manifest_rows,
        {"relative_tiff_path", "component_id", "utm_zone", "source_sha256"},
        "Verified training manifest",
    )
    train_metadata = _read_csv(
        feature_dir / "train" / "sample_metadata.csv",
        "Phase 5 training sample metadata",
    )
    _require_fields(
        train_metadata,
        {
            "feature_row_index",
            "relative_tiff_path",
            "split_name",
            "source_sha256",
            "component_id",
        },
        "Phase 5 training sample metadata",
    )
    if len(train_metadata) != len(train_manifest_rows):
        raise RuntimeError("Phase 5 training rows do not match verified manifest count")
    if clustering_split_counts.get("train") != len(train_manifest_rows):
        raise RuntimeError("Phase 6 training count differs from the verified manifest")
    seen_paths: set[str] = set()
    for index, (feature_row, manifest_row) in enumerate(
        zip(train_metadata, train_manifest_rows)
    ):
        if (
            feature_row["feature_row_index"] != str(index)
            or feature_row["split_name"] != "train"
            or feature_row["relative_tiff_path"] != manifest_row["relative_tiff_path"]
            or feature_row["source_sha256"] != manifest_row["source_sha256"]
            or feature_row["component_id"] != manifest_row["component_id"]
            or not manifest_row["component_id"]
            or not manifest_row["utm_zone"]
            or feature_row["relative_tiff_path"] in seen_paths
        ):
            raise RuntimeError(
                f"Phase 5 training metadata is misaligned with the verified "
                f"geographic manifest at row {index}"
            )
        seen_paths.add(feature_row["relative_tiff_path"])

    feature_path = feature_dir / "train" / f"{representation}.npy"
    if not feature_path.is_file():
        raise FileNotFoundError(f"Training feature array not found: {feature_path}")
    clustering_provenance = clustering_report.get("provenance")
    if not isinstance(clustering_provenance, dict):
        raise RuntimeError("Phase 6 metadata is missing artifact provenance")
    for field, expected in {
        "feature_metadata_sha256": sha256_file(feature_report_path),
        "training_features_sha256": sha256_file(feature_path),
    }.items():
        if clustering_provenance.get(field) != expected:
            raise RuntimeError(f"Phase 6 artifact provenance mismatch for {field}")
    feature_memmap = np.load(feature_path, mmap_mode="r", allow_pickle=False)
    train_features = validate_features(
        np.asarray(feature_memmap),
        "training_features",
    )
    if (
        train_features.shape[0] != len(train_metadata)
        or train_features.shape[1] != dimensions[0]
    ):
        raise RuntimeError(
            "Phase 5 training feature dimensions differ from metadata"
        )
    split_reports = feature_report.get("splits")
    if not isinstance(split_reports, dict):
        raise RuntimeError("Phase 5 metadata is missing split reports")
    train_split_report = split_reports.get("train")
    if (
        not isinstance(train_split_report, dict)
        or train_split_report.get("sample_count") != train_features.shape[0]
    ):
        raise RuntimeError("Phase 5 training split count is inconsistent")

    assignment_path = clustering_dir / "train_cluster_assignments.npy"
    if not assignment_path.is_file():
        raise FileNotFoundError(f"Phase 6 training assignments not found: {assignment_path}")
    reference_labels = np.load(assignment_path, allow_pickle=False)
    algorithm = clustering_report.get("algorithm", "kmeans")
    hdbscan_noise_count = 0
    hdbscan_noise_rate = 0.0
    if algorithm not in {"kmeans", "gmm", "hdbscan"}:
        raise RuntimeError("Unsupported clustering algorithm in Phase 6 metadata")
    if algorithm == "hdbscan":
        if clustering_report.get("noise_label") != -1:
            raise RuntimeError("HDBSCAN Phase 6 metadata must declare noise_label=-1")
        reference_labels, _hdbscan_mapping, non_noise_indices = (
            hdbscan_downstream_assignment(reference_labels)
        )
        hdbscan_noise_count = int(np.count_nonzero(reference_labels == -1))
        hdbscan_noise_rate = float(hdbscan_noise_count / reference_labels.size)
        if non_noise_indices.size == 0:
            raise RuntimeError(
                "HDBSCAN training assignments contain only noise; "
                "geographic stability requires at least one non-noise concept."
            )
    else:
        if np.any(reference_labels < 0):
            raise RuntimeError(
                f"{algorithm} assignments contain invalid negative cluster IDs"
            )
    if (
        reference_labels.ndim != 1
        or reference_labels.shape[0] != train_features.shape[0]
        or not np.issubdtype(reference_labels.dtype, np.integer)
        or np.any(reference_labels >= cluster_count)
        or (
            algorithm != "hdbscan"
            and (
                np.any(reference_labels < 0)
                or set(np.unique(reference_labels).tolist())
                != set(range(cluster_count))
            )
        )
        or (
            algorithm == "hdbscan"
            and set(
                np.unique(reference_labels).tolist()
            ) - {-1}
            != set(range(cluster_count))
        )
    ):
        raise RuntimeError("Phase 6 training assignments are invalid or misaligned")

    assignment_rows = _read_csv(
        clustering_dir / "train_cluster_assignments.csv",
        "Phase 6 training assignment metadata",
    )
    _require_fields(
        assignment_rows,
        {
            "cluster_id",
            "feature_row_index",
            "relative_tiff_path",
            "split_name",
            "source_sha256",
            "component_id",
        },
        "Phase 6 training assignment metadata",
    )
    if len(assignment_rows) != len(train_metadata):
        raise RuntimeError("Phase 6 assignment metadata row count is inconsistent")
    for index, (assignment_row, feature_row) in enumerate(
        zip(assignment_rows, train_metadata)
    ):
        if (
            assignment_row["feature_row_index"] != str(index)
            or assignment_row["cluster_id"] != str(int(reference_labels[index]))
            or assignment_row["relative_tiff_path"]
            != feature_row["relative_tiff_path"]
            or assignment_row["split_name"] != "train"
            or assignment_row["source_sha256"] != feature_row["source_sha256"]
            or assignment_row["component_id"] != feature_row["component_id"]
        ):
            raise RuntimeError(
                f"Phase 6 training assignments are misaligned at row {index}"
            )

    fitted_path = clustering_dir / "fitted_clustering.npz"
    if not fitted_path.is_file():
        raise FileNotFoundError(f"Fitted Phase 6 model not found: {fitted_path}")
    with np.load(fitted_path, allow_pickle=False) as fitted:
        phase6_projected = transform_training_features(train_features, fitted)
        centers = np.asarray(fitted["cluster_centers"], dtype=np.float32)
        if (
            centers.shape != (cluster_count, pca_components)
            or phase6_projected.shape
            != (train_features.shape[0], pca_components)
        ):
            raise RuntimeError(
                "Phase 6 fitted transformations differ from selected configuration"
            )

    component_ids = [row["component_id"] for row in train_manifest_rows]
    utm_zones = [row["utm_zone"] for row in train_manifest_rows]
    unique_components = sorted(set(component_ids))
    if len(unique_components) < 3:
        raise ValueError(
            "Spatial resampling requires at least three verified training components"
        )
    return {
        "feature_dir": feature_dir,
        "clustering_dir": clustering_dir,
        "feature_report": feature_report,
        "synthetic_output": is_synthetic,
        "clustering_report": clustering_report,
        "algorithm": algorithm,
        "noise_label": -1 if algorithm == "hdbscan" else None,
        "hdbscan_noise_count": hdbscan_noise_count,
        "hdbscan_noise_rate": hdbscan_noise_rate,
        "selected": selected,
        "cluster_count": cluster_count,
        "pca_components": pca_components,
        "n_init": n_init,
        "max_iter": max_iter,
        "train_features": train_features,
        "reference_labels": reference_labels.astype(np.int64),
        "train_metadata": train_metadata,
        "component_ids": component_ids,
        "utm_zones": utm_zones,
        "unique_components": unique_components,
        "manifest_sha256": manifest_sha256,
        "split_metadata_sha256": split_metadata_sha256,
        "normalization_sha256": expected_provenance["normalization_sha256"],
        "model_config_sha256": expected_provenance["model_config_sha256"],
        "split_designation": split_metadata["split"]["designation"],
        "component_distance_threshold_m": split_metadata["split"]["threshold_m"],
        "geographic_target_crs": split_metadata["split"]["target_crs_name"],
        "feature_report_path": feature_report_path,
        "feature_path": feature_path,
        "assignment_path": assignment_path,
        "assignment_csv_path": clustering_dir / "train_cluster_assignments.csv",
        "fitted_path": fitted_path,
    }


def _write_group_distribution(
    path: Path,
    summaries: list[dict[str, Any]],
    *,
    group_field: str,
    cluster_count: int,
    extra_fields: Sequence[str] = (),
) -> None:
    fields = [group_field, *extra_fields, "sample_count", "low_support"]
    for cluster_id in range(cluster_count):
        fields.extend(
            (
                f"cluster_{cluster_id}_count",
                f"cluster_{cluster_id}_fraction",
            )
        )
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for summary in summaries:
            row = {field: summary[field] for field in fields if field in summary}
            writer.writerow(row)


def run_geographic_stability(
    *,
    feature_dir: Path,
    clustering_dir: Path,
    output_dir: Path,
    config_path: Path,
    representation: str = "fused",
) -> dict[str, Any]:
    """Compare selected Phase 6 assignments across seeds and spatial groups."""
    output_dir = output_dir.resolve()
    config_path = config_path.resolve()
    if output_dir.exists():
        raise FileExistsError(f"Refusing to overwrite output directory: {output_dir}")
    config = _validate_config(_read_json(config_path, "Geographic stability config"))
    data = _validate_and_load_inputs(
        feature_dir,
        clustering_dir,
        representation,
    )
    cluster_count = data["cluster_count"]
    training_features = data["train_features"]
    reference = data["reference_labels"]
    nmi_average_method = config["nmi_average_method"]
    seeds = config["random_seeds"]
    resampling = config["spatial_group_resampling"]
    thresholds = config["thresholds"]
    if data["algorithm"] == "hdbscan":
        non_noise_indices = np.flatnonzero(reference >= 0)
        if non_noise_indices.size == 0:
            raise RuntimeError(
                "HDBSCAN has no non-noise samples for geographic stability"
            )
        training_features = training_features[non_noise_indices]
        reference = reference[non_noise_indices]
        data["train_metadata"] = [
            row
            for index, row in enumerate(data["train_metadata"])
            if index in set(non_noise_indices.tolist())
        ]
        data["component_ids"] = [
            value
            for index, value in enumerate(data["component_ids"])
            if index in set(non_noise_indices.tolist())
        ]
        data["utm_zones"] = [
            value
            for index, value in enumerate(data["utm_zones"])
            if index in set(non_noise_indices.tolist())
        ]
        data["unique_components"] = sorted(set(data["component_ids"]))
        if len(data["unique_components"]) < 3:
            raise ValueError(
                "Spatial resampling requires at least three non-noise "
                "HDBSCAN training components"
            )
    n_samples = training_features.shape[0]
    all_indices = np.arange(n_samples, dtype=np.int64)
    started = time.perf_counter()

    seed_predictions: list[np.ndarray] = []
    seed_records: list[dict[str, Any]] = []
    seed_comparisons: list[dict[str, Any]] = []
    for seed in seeds:
        labels = _fit_seeded_pipeline(
            training_features,
            all_indices,
            cluster_count=cluster_count,
            pca_components=data["pca_components"],
            seed=seed,
            n_init=data["n_init"],
            max_iter=data["max_iter"],
        )
        comparison = _compare_to_reference(
            reference,
            labels,
            cluster_count,
            nmi_average_method,
        )
        seed_predictions.append(labels)
        seed_comparisons.append(comparison)
        seed_records.append(
            {
                "run_id": f"seed_{seed}",
                "seed": seed,
                "fit_sample_count": n_samples,
                "fit_component_count": len(data["unique_components"]),
                "selected_component_ids_sha256": "",
                **comparison,
            }
        )

    component_ids = np.asarray(data["component_ids"], dtype=str)
    unique_components = np.asarray(data["unique_components"], dtype=str)
    component_count = unique_components.size
    selected_component_count = max(
        1,
        min(
            component_count - 1,
            int(np.ceil(component_count * resampling["group_fraction"])),
        ),
    )
    if selected_component_count < 2:
        raise ValueError(
            "Each spatial resample must include at least two geographic components"
        )

    spatial_predictions: list[np.ndarray] = []
    spatial_records: list[dict[str, Any]] = []
    spatial_comparisons: list[dict[str, Any]] = []
    for replicate in range(resampling["replicates"]):
        selection_rng = np.random.default_rng(
            np.random.SeedSequence([resampling["seed"], replicate])
        )
        selected_indices = np.sort(
            selection_rng.choice(
                component_count,
                size=selected_component_count,
                replace=False,
            )
        )
        selected_ids = unique_components[selected_indices]
        fit_mask = np.isin(component_ids, selected_ids)
        fit_indices = np.flatnonzero(fit_mask)
        run_seed = (resampling["seed"] + replicate) % 2**32
        labels = _fit_seeded_pipeline(
            training_features,
            fit_indices,
            cluster_count=cluster_count,
            pca_components=data["pca_components"],
            seed=run_seed,
            n_init=data["n_init"],
            max_iter=data["max_iter"],
        )
        comparison = _compare_to_reference(
            reference,
            labels,
            cluster_count,
            nmi_average_method,
        )
        selected_id_digest = hashlib.sha256(
            "\n".join(selected_ids.tolist()).encode("utf-8")
        ).hexdigest()
        spatial_predictions.append(labels)
        spatial_comparisons.append(comparison)
        spatial_records.append(
            {
                "run_id": f"spatial_{replicate:03d}",
                "replicate": replicate,
                "seed": run_seed,
                "fit_sample_count": int(fit_indices.size),
                "fit_component_count": int(selected_component_count),
                "selected_component_ids_sha256": selected_id_digest,
                **comparison,
            }
        )

    seed_named = [
        (record["run_id"], labels)
        for record, labels in zip(seed_records, seed_predictions)
    ]
    spatial_named = [
        (record["run_id"], labels)
        for record, labels in zip(spatial_records, spatial_predictions)
    ]
    seed_pairwise = _pairwise_summary(
        seed_named,
        nmi_average_method=nmi_average_method,
    )
    spatial_pairwise = _pairwise_summary(
        spatial_named,
        nmi_average_method=nmi_average_method,
    )

    minimum_region_samples = thresholds["minimum_region_samples"]
    component_summaries = _geographic_group_summaries(
        data["component_ids"],
        reference,
        cluster_count,
        minimum_region_samples,
    )
    for summary in component_summaries:
        component_id = summary.pop("group_id")
        summary["component_id"] = component_id
    zone_summaries = _geographic_group_summaries(
        data["utm_zones"],
        reference,
        cluster_count,
        minimum_region_samples,
    )
    for summary in zone_summaries:
        zone_id = summary.pop("group_id")
        summary["utm_zone"] = zone_id
        summary["component_count"] = len(
            {
                component_id
                for component_id, zone in zip(data["component_ids"], data["utm_zones"])
                if zone == zone_id
            }
        )
    component_path = Path("component_cluster_distribution.csv")
    zone_path = Path("utm_zone_cluster_distribution.csv")
    seed_runs_path = Path("random_seed_runs.csv")
    spatial_runs_path = Path("spatial_resampling_runs.csv")
    assignments_path = Path("common_training_assignments.npz")
    sample_ids_path = Path("common_training_sample_ids.csv")
    concept_path = Path("concept_stability.csv")

    concept_summaries = _concept_stability_summaries(
        reference,
        data["component_ids"],
        data["utm_zones"],
        seed_comparisons,
        spatial_comparisons,
        thresholds,
    )

    output_dir.parent.mkdir(parents=True, exist_ok=True)
    temporary = Path(
        tempfile.mkdtemp(prefix=f".{output_dir.name}.", dir=output_dir.parent)
    )
    report: dict[str, Any] = {}
    try:
        _write_group_distribution(
            temporary / component_path,
            component_summaries,
            group_field="component_id",
            cluster_count=cluster_count,
        )
        _write_group_distribution(
            temporary / zone_path,
            zone_summaries,
            group_field="utm_zone",
            cluster_count=cluster_count,
            extra_fields=("component_count",),
        )
        with (temporary / seed_runs_path).open(
            "w", newline="", encoding="utf-8"
        ) as stream:
            writer = csv.DictWriter(
                stream,
                fieldnames=[
                    "run_id",
                    "seed",
                    "fit_sample_count",
                    "fit_component_count",
                    "selected_component_ids_sha256",
                    "adjusted_rand_index",
                    "normalized_mutual_information",
                    "candidate_to_reference_cluster_id",
                    "per_concept_jaccard",
                ],
            )
            writer.writeheader()
            for record in seed_records:
                writer.writerow(
                    {
                        **record,
                        "candidate_to_reference_cluster_id": json.dumps(
                            record["candidate_to_reference_cluster_id"],
                            sort_keys=True,
                        ),
                        "per_concept_jaccard": json.dumps(
                            record["per_concept_jaccard"],
                            sort_keys=True,
                        ),
                    }
                )
        with (temporary / spatial_runs_path).open(
            "w", newline="", encoding="utf-8"
        ) as stream:
            writer = csv.DictWriter(
                stream,
                fieldnames=[
                    "run_id",
                    "replicate",
                    "seed",
                    "fit_sample_count",
                    "fit_component_count",
                    "selected_component_ids_sha256",
                    "adjusted_rand_index",
                    "normalized_mutual_information",
                    "candidate_to_reference_cluster_id",
                    "per_concept_jaccard",
                ],
            )
            writer.writeheader()
            for record in spatial_records:
                writer.writerow(
                    {
                        **record,
                        "candidate_to_reference_cluster_id": json.dumps(
                            record["candidate_to_reference_cluster_id"],
                            sort_keys=True,
                        ),
                        "per_concept_jaccard": json.dumps(
                            record["per_concept_jaccard"],
                            sort_keys=True,
                        ),
                    }
                )
        with (temporary / concept_path).open(
            "w", newline="", encoding="utf-8"
        ) as stream:
            writer = csv.DictWriter(
                stream,
                fieldnames=list(concept_summaries[0]),
            )
            writer.writeheader()
            writer.writerows(concept_summaries)
        with (temporary / sample_ids_path).open(
            "w", newline="", encoding="utf-8"
        ) as stream:
            writer = csv.DictWriter(
                stream,
                fieldnames=[
                    "feature_row_index",
                    "relative_tiff_path",
                    "source_sha256",
                    "component_id",
                    "utm_zone",
                ],
            )
            writer.writeheader()
            for index, row in enumerate(data["train_metadata"]):
                writer.writerow(
                    {
                        "feature_row_index": index,
                        "relative_tiff_path": row["relative_tiff_path"],
                        "source_sha256": row["source_sha256"],
                        "component_id": data["component_ids"][index],
                        "utm_zone": data["utm_zones"][index],
                    }
                )
        np.savez_compressed(
            temporary / assignments_path,
            phase6_reference=reference,
            random_seed_predictions=np.stack(seed_predictions),
            spatial_resample_predictions=np.stack(spatial_predictions),
        )

        report = {
            "schema_version": 1,
            "experiment_name": config["experiment_name"],
            "synthetic_output": data["synthetic_output"],
            "device": "cpu",
            "representation": representation,
            "selected_clustering": {
                "cluster_count": cluster_count,
                "pca_components": data["pca_components"],
                "n_init": data["n_init"],
                "max_iter": data["max_iter"],
                "selection_source": "fixed Phase 6 training-selected configuration",
            },
            "sample_scope": {
                "split": "train",
                "sample_count": n_samples,
                "algorithm": data["algorithm"],
                "noise_label": data["noise_label"],
                "hdbscan_noise_count": data["hdbscan_noise_count"],
                "hdbscan_noise_rate": data["hdbscan_noise_rate"],
                "common_sample_comparison": True,
                "validation_features_loaded": False,
                "test_features_loaded": False,
                "fitted_scaler_and_pca_source": (
                    "Phase 6 artifacts fitted only on all training features"
                ),
                "random_seed_fit_scope": (
                    "StandardScaler, PCA, and K-Means are refitted on all "
                    "training features for each seed."
                ),
                "group_resampling_fit_scope": (
                    "Scaler, PCA, and K-Means are refitted on selected training "
                    "components for each replicate"
                ),
            },
            "geographic_metadata": {
                "grouping_unit": "verified manifest component_id",
                "descriptive_stratum": "verified manifest utm_zone",
                "training_component_count": len(data["unique_components"]),
                "component_distance_threshold_m": (
                    data["component_distance_threshold_m"]
                ),
                "target_crs": data["geographic_target_crs"],
                "utm_zone_count": len(zone_summaries),
                "low_support_component_count": sum(
                    summary["low_support"]
                    for summary in component_summaries
                ),
                "low_support_utm_zones": [
                    summary["utm_zone"]
                    for summary in zone_summaries
                    if summary["sample_count"] < minimum_region_samples
                ],
                "interpretation": (
                    "UTM-zone cluster distributions are descriptive composition "
                    "differences, not evidence of instability or formal ecological "
                    "regions. Component groups are the verified split-connectivity "
                    "units, not independent source scenes."
                ),
            },
            "metrics": {
                "adjusted_rand_index": (
                    "Permutation-invariant agreement adjusted for chance; 1 is "
                    "identical partitions, approximately 0 is chance-level, and "
                    "negative values indicate less agreement than chance."
                ),
                "normalized_mutual_information": (
                    "Permutation-invariant shared information normalized to [0,1]; "
                    "1 is identical partitions and 0 indicates no shared information."
                ),
                "per_concept_jaccard": (
                    "Cluster IDs are Hungarian-aligned to Phase 6 reference labels "
                    "on the common training samples; each value is intersection "
                    "over union for that aligned concept."
                ),
                "alignment": "maximum-overlap Hungarian assignment; ARI/NMI need no alignment",
                "nmi_average_method": nmi_average_method,
            },
            "random_seed_stability": {
                "seeds": seeds,
                "pairwise_common_sample_metrics": seed_pairwise,
                "comparisons_to_phase6_reference": seed_records,
            },
            "spatial_group_resampling": {
                "replicates": resampling["replicates"],
                "group_fraction": resampling["group_fraction"],
                "seed": resampling["seed"],
                "sampling": (
                    "Deterministic component subsampling without replacement; "
                    "each fitted run predicts the same complete training sample set."
                ),
                "fit_component_count_per_replicate": selected_component_count,
                "pairwise_common_sample_metrics": spatial_pairwise,
                "comparisons_to_phase6_reference": spatial_records,
            },
            "thresholds": thresholds,
            "concepts": concept_summaries,
            "artifacts": {
                "random_seed_runs": str(seed_runs_path),
                "spatial_resampling_runs": str(spatial_runs_path),
                "concept_stability": str(concept_path),
                "component_distribution": str(component_path),
                "utm_zone_distribution": str(zone_path),
                "common_training_sample_ids": str(sample_ids_path),
                "common_training_assignments": str(assignments_path),
            },
            "provenance": {
                "checkpoint": data["feature_report"].get("checkpoint"),
                "manifest_sha256": data["manifest_sha256"],
                "split_metadata_sha256": data["split_metadata_sha256"],
                "normalization_sha256": data["normalization_sha256"],
                "model_config_sha256": data["model_config_sha256"],
                "feature_metadata_sha256": sha256_file(
                    data["feature_report_path"]
                ),
                "training_features_sha256": sha256_file(data["feature_path"]),
                "phase6_assignment_sha256": sha256_file(data["assignment_path"]),
                "phase6_assignment_metadata_sha256": sha256_file(
                    data["assignment_csv_path"]
                ),
                "phase6_fitted_clustering_sha256": sha256_file(data["fitted_path"]),
                "stability_config_sha256": sha256_file(config_path),
            },
            "software": {
                "python": platform.python_version(),
                "numpy": np.__version__,
                "scipy": scipy.__version__,
                "scikit_learn": sklearn.__version__,
            },
            "elapsed_seconds": time.perf_counter() - started,
        }
        if data["synthetic_output"]:
            report["synthetic_reason"] = data["feature_report"][
                "synthetic_reason"
            ]
        with (temporary / "geographic_stability_report.json").open(
            "w",
            encoding="utf-8",
            newline="\n",
        ) as stream:
            json.dump(report, stream, indent=2, sort_keys=True, allow_nan=False)
            stream.write("\n")
        os.replace(temporary, output_dir)
    except Exception:
        if temporary.exists():
            shutil.rmtree(temporary)
        raise

    print(
        f"Geographic concept stability complete: {output_dir}",
        flush=True,
    )
    return report

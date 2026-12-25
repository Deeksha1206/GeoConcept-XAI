"""Readiness and compatibility checks for trained GeoConceptNet concept discovery."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Mapping

from geoconcept_xai.checkpoint_utils import sha256_file
from geoconcept_xai.models.geoconceptnet import (
    GeoConceptNet,
    GeoConceptNetConfig,
    count_trainable_parameters,
    load_geoconceptnet_checkpoint,
)
from scripts import preprocess_eurosat


EXPECTED_BAND_ORDER = (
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


def ensure_output_parent(output_dir: Path) -> Path:
    """Create only the output parent and preserve atomic output replacement."""
    output_dir = output_dir.resolve()
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    return output_dir


def artifact_is_synthetic(report: Mapping[str, Any], stage: str) -> bool:
    marker = report.get("synthetic_output")
    reason = report.get("synthetic_reason")

    if type(marker) is not bool:
        raise RuntimeError(
            f"{stage} metadata must declare a boolean synthetic_output marker"
        )

    if marker:
        if not isinstance(reason, str) or not reason.strip():
            raise RuntimeError(
                f"{stage} synthetic output must include a nonempty synthetic_reason"
            )
    elif reason is not None:
        raise RuntimeError(
            f"{stage} real-output metadata contradicts its synthetic_reason"
        )

    return marker


def require_matching_artifact_origin(
    parent_report: Mapping[str, Any],
    child_report: Mapping[str, Any],
    *,
    parent_stage: str,
    child_stage: str,
) -> bool:
    parent_synthetic = artifact_is_synthetic(parent_report, parent_stage)
    child_synthetic = artifact_is_synthetic(child_report, child_stage)

    if parent_synthetic != child_synthetic:
        raise RuntimeError(
            f"{child_stage} synthetic_output does not match {parent_stage} provenance"
        )

    if parent_synthetic and (
        parent_report["synthetic_reason"] != child_report["synthetic_reason"]
    ):
        raise RuntimeError(
            f"{child_stage} synthetic_reason does not propagate {parent_stage} provenance"
        )

    return parent_synthetic


def validate_feature_artifact_provenance(
    feature_dir: Path,
) -> tuple[dict[str, Any], bool]:
    feature_dir = feature_dir.resolve()
    report_path = feature_dir / "feature_metadata.json"

    if not report_path.is_file():
        raise FileNotFoundError(f"Phase 5 feature metadata not found: {report_path}")

    report = json.loads(report_path.read_text(encoding="utf-8-sig"))

    if not isinstance(report, dict):
        raise RuntimeError("Phase 5 feature metadata must be a JSON object")

    is_synthetic = artifact_is_synthetic(report, "Phase 5")

    if is_synthetic:
        return report, True

    _, _, manifest_sha256, split_metadata_sha256 = (
        preprocess_eurosat.load_verified_manifest()
    )

    normalization_path = preprocess_eurosat.OUTPUT_PATH
    model_config_path = (
        preprocess_eurosat.PROJECT_ROOT / "configs" / "geoconceptnet.json"
    )

    for path, label in (
        (normalization_path, "normalization configuration"),
        (model_config_path, "GeoConceptNet configuration"),
    ):
        if not path.is_file():
            raise FileNotFoundError(f"Required {label} not found: {path}")

    expected_hashes = {
        "manifest_sha256": manifest_sha256,
        "split_metadata_sha256": split_metadata_sha256,
        "normalization_sha256": sha256_file(normalization_path),
        "model_config_sha256": sha256_file(model_config_path),
    }

    for field, expected in expected_hashes.items():
        if report.get(field) != expected:
            raise RuntimeError(f"Phase 5 feature provenance mismatch for {field}")

    if report.get("normalization_fit_split") != "train":
        raise RuntimeError("Phase 5 features do not declare train-only normalization")

    representations = report.get("representations")
    artifact_hashes = report.get("artifact_sha256")

    if not isinstance(representations, dict) or not representations:
        raise RuntimeError("Real Phase 5 metadata is missing representation definitions")

    if not isinstance(artifact_hashes, dict):
        raise RuntimeError("Real Phase 5 metadata is missing artifact hashes")

    required_artifacts = [
        f"{split_name}/{representation_name}.npy"
        for split_name in ("train", "validation", "test")
        for representation_name in representations
        if isinstance(representation_name, str)
        and representation_name
        and Path(representation_name).name == representation_name
    ]

    if len(required_artifacts) != 3 * len(representations):
        raise RuntimeError("Phase 5 metadata contains an invalid representation name")

    required_artifacts.extend(
        f"{split_name}/sample_metadata.csv"
        for split_name in ("train", "validation", "test")
    )

    missing_hashes = sorted(set(required_artifacts) - artifact_hashes.keys())

    if missing_hashes:
        raise RuntimeError(
            "Real Phase 5 metadata is missing artifact hashes: "
            + ", ".join(missing_hashes)
        )

    for relative_path in required_artifacts:
        expected_hash = artifact_hashes[relative_path]

        if (
            not isinstance(expected_hash, str)
            or len(expected_hash) != 64
            or any(character not in "0123456789abcdef" for character in expected_hash)
        ):
            raise RuntimeError(
                f"Real Phase 5 metadata has an invalid hash for {relative_path}"
            )

        artifact_path = feature_dir / relative_path

        if not artifact_path.is_file():
            raise FileNotFoundError(f"Phase 5 feature artifact not found: {artifact_path}")

        if sha256_file(artifact_path) != expected_hash:
            raise RuntimeError(
                f"Phase 5 feature artifact hash mismatch for {relative_path}"
            )

    checkpoint_identity = report.get("checkpoint")

    if not isinstance(checkpoint_identity, dict):
        raise RuntimeError("Real Phase 5 metadata is missing checkpoint identity")

    checkpoint_path_value = checkpoint_identity.get("path")
    checkpoint_sha256 = checkpoint_identity.get("sha256")

    if not isinstance(checkpoint_path_value, str) or not checkpoint_path_value:
        raise RuntimeError("Real Phase 5 metadata is missing checkpoint path")

    if (
        not isinstance(checkpoint_sha256, str)
        or len(checkpoint_sha256) != 64
        or any(character not in "0123456789abcdef" for character in checkpoint_sha256)
    ):
        raise RuntimeError("Real Phase 5 metadata has an invalid checkpoint hash")

    checkpoint_path = Path(checkpoint_path_value).resolve()

    if not checkpoint_path.is_file():
        raise FileNotFoundError(
            f"Phase 5 checkpoint required for real-artifact validation is missing: "
            f"{checkpoint_path}"
        )

    if sha256_file(checkpoint_path) != checkpoint_sha256:
        raise RuntimeError("Phase 5 checkpoint hash differs from feature metadata")

    _, _, checkpoint_report = load_validated_checkpoint(
        checkpoint_path,
        model_config_path,
        require_training_metadata=True,
    )

    if checkpoint_report["checkpoint"]["sha256"] != checkpoint_sha256:
        raise RuntimeError("Strict checkpoint validation returned a different identity")

    for field, expected in expected_hashes.items():
        if checkpoint_report.get(field) != report.get(field):
            raise RuntimeError(
                f"Phase 5 feature metadata disagrees with strict checkpoint "
                f"validation for {field}"
            )

    if report.get("model_config") != checkpoint_report["model"]:
        raise RuntimeError("Phase 5 model configuration differs from its checkpoint")

    return report, False


def verify_checkpoint_readiness(
    checkpoint_path: Path,
    model_config_path: Path,
    *,
    require_training_metadata: bool = True,
) -> dict[str, Any]:
    _model, _checkpoint, report = load_validated_checkpoint(
        checkpoint_path,
        model_config_path,
        require_training_metadata=require_training_metadata,
    )
    return report


def load_validated_checkpoint(
    checkpoint_path: Path,
    model_config_path: Path,
    *,
    require_training_metadata: bool = True,
) -> tuple[GeoConceptNet, dict[str, Any], dict[str, Any]]:
    checkpoint_path = checkpoint_path.resolve()
    model_config_path = model_config_path.resolve()

    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

    if not model_config_path.is_file():
        raise FileNotFoundError(f"Model configuration not found: {model_config_path}")

    rows, split_metadata, manifest_sha256, split_metadata_sha256 = (
        preprocess_eurosat.load_verified_manifest()
    )

    normalization_path = preprocess_eurosat.OUTPUT_PATH

    if not normalization_path.is_file():
        raise FileNotFoundError(
            f"Normalization configuration not found: {normalization_path}"
        )

    normalization = json.loads(
        normalization_path.read_text(encoding="utf-8-sig")
    )

    normalization_sha256 = sha256_file(normalization_path)

    if not isinstance(normalization, dict):
        raise RuntimeError("Normalization configuration must be an object")

    normalization_dataset = normalization.get("dataset")

    if not isinstance(normalization_dataset, dict):
        raise RuntimeError("Normalization configuration is missing dataset provenance")

    if normalization_dataset.get("manifest_sha256") != manifest_sha256:
        raise RuntimeError(
            "Normalization statistics reference a different split manifest"
        )

    if normalization_dataset.get("split_metadata_sha256") != split_metadata_sha256:
        raise RuntimeError(
            "Normalization statistics reference different split metadata. "
            f"Expected verified hash: {split_metadata_sha256}; "
            f"found in normalization config: "
            f"{normalization_dataset.get('split_metadata_sha256')}"
        )

    split_designation = split_metadata.get("split", {}).get("designation")
    normalization_stats = normalization.get("normalization")

    if (
        normalization_dataset.get("split_designation") != split_designation
        or not isinstance(normalization_stats, dict)
        or normalization_stats.get("fit_split") != "train"
    ):
        raise RuntimeError(
            "Normalization provenance is incompatible with the verified training split"
        )

    model_document = json.loads(
        model_config_path.read_text(encoding="utf-8-sig")
    )

    if not isinstance(model_document, dict):
        raise RuntimeError("Model configuration must be an object")

    architecture = model_document.get("architecture")

    if not isinstance(architecture, dict):
        raise RuntimeError("Model configuration is missing architecture")

    expected_config = GeoConceptNetConfig.from_dict(architecture).to_dict()
    model_config_sha256 = sha256_file(model_config_path)

    input_config = normalization.get("input")

    if not isinstance(input_config, dict):
        raise RuntimeError("Normalization configuration is missing input metadata")

    model, checkpoint = load_geoconceptnet_checkpoint(checkpoint_path)

    if not isinstance(checkpoint, dict):
        raise RuntimeError("Checkpoint must contain a dictionary")

    if model.model_config() != expected_config:
        raise RuntimeError(
            "Checkpoint model_config does not match geoconceptnet.json"
        )

    if model.config.input_channels != 13 or model.config.num_classes != 10:
        raise RuntimeError(
            "Checkpoint architecture is incompatible with EuroSAT-MS"
        )

    channel_order = tuple(input_config.get("channel_order", ()))

    if (
        input_config.get("channel_count") != len(EXPECTED_BAND_ORDER)
        or channel_order != EXPECTED_BAND_ORDER
    ):
        raise RuntimeError(
            "Normalization channel order differs from Sentinel-2 convention"
        )

    fit_statistics = normalization_stats.get("fit_statistics")

    if (
        not isinstance(fit_statistics, list)
        or tuple(
            entry.get("sentinel_2_band_id")
            for entry in fit_statistics
            if isinstance(entry, dict)
        )
        != EXPECTED_BAND_ORDER
    ):
        raise RuntimeError(
            "Normalization statistics are missing or out of Sentinel-2 band order"
        )

    label_encoding = input_config.get("label_encoding")

    if not isinstance(label_encoding, dict):
        raise RuntimeError("Normalization configuration is missing label encoding")

    class_names = tuple(label_encoding.get("classes_in_index_order", ()))

    if (
        len(class_names) != 10
        or class_names != tuple(preprocess_eurosat.EXPECTED_CLASSES)
    ):
        raise RuntimeError("Normalization class order differs from EuroSAT-MS")

    metadata = checkpoint.get("metadata")

    if require_training_metadata:
        if not isinstance(metadata, Mapping):
            raise RuntimeError(
                "Trained checkpoint is missing training metadata"
            )

        expected_metadata = {
            "manifest_sha256": manifest_sha256,
            "split_metadata_sha256": split_metadata_sha256,
            "normalization_sha256": normalization_sha256,
            "model_config_sha256": model_config_sha256,
        }

        required_fields = {
            "experiment_name",
            "seed",
            "split_designation",
            "geographic_split_caveat",
            "parameter_count",
            "class_names",
            *expected_metadata,
        }

        missing_fields = sorted(required_fields - metadata.keys())

        if missing_fields:
            raise RuntimeError(
                "Trained checkpoint metadata is incomplete; missing "
                + ", ".join(missing_fields)
            )

        for key, expected in expected_metadata.items():
            if metadata[key] != expected:
                raise RuntimeError(
                    f"Checkpoint provenance mismatch for {key}: "
                    f"expected {expected}, got {metadata[key]}"
                )

        if (
            not isinstance(metadata["class_names"], (list, tuple))
            or tuple(metadata["class_names"]) != class_names
        ):
            raise RuntimeError(
                "Checkpoint class names differ from preprocessing class order"
            )

        if metadata["split_designation"] != split_designation:
            raise RuntimeError(
                "Checkpoint split designation differs from verified split metadata"
            )

        if (
            not isinstance(metadata["experiment_name"], str)
            or not metadata["experiment_name"].strip()
            or not isinstance(metadata["seed"], int)
            or isinstance(metadata["seed"], bool)
            or not isinstance(metadata["geographic_split_caveat"], str)
            or not metadata["geographic_split_caveat"].strip()
            or not isinstance(metadata["parameter_count"], int)
            or isinstance(metadata["parameter_count"], bool)
            or metadata["parameter_count"] != count_trainable_parameters(model)
        ):
            raise RuntimeError(
                "Checkpoint training metadata contains invalid training fields"
            )

        if (
            not isinstance(checkpoint.get("epoch"), int)
            or isinstance(checkpoint.get("epoch"), bool)
            or checkpoint["epoch"] < 1
            or not isinstance(checkpoint.get("validation"), Mapping)
        ):
            raise RuntimeError(
                "Trained checkpoint is missing epoch or validation results"
            )

        validation = checkpoint["validation"]

        if not {"loss", "macro_f1", "accuracy"}.issubset(validation):
            raise RuntimeError(
                "Trained checkpoint validation results are incomplete"
            )

        for key in ("loss", "macro_f1", "accuracy"):
            value = validation[key]

            if (
                not isinstance(value, (int, float))
                or isinstance(value, bool)
                or not math.isfinite(float(value))
                or value < 0
                or (key != "loss" and value > 1)
            ):
                raise RuntimeError(
                    f"Trained checkpoint validation result {key} is invalid"
                )

    split_counts = {
        split_name: sum(
            row["split_name"] == split_name
            for row in rows
        )
        for split_name in ("train", "validation", "test")
    }

    report = {
        "checkpoint": {
            "path": str(checkpoint_path),
            "sha256": sha256_file(checkpoint_path),
            "model_name": checkpoint.get("model_name"),
            "epoch": checkpoint.get("epoch"),
            "validation": checkpoint.get("validation"),
        },
        "model": model.model_config(),
        "model_config_sha256": model_config_sha256,
        "manifest_sha256": manifest_sha256,
        "split_metadata_sha256": split_metadata_sha256,
        "normalization_sha256": normalization_sha256,
        "band_order": list(EXPECTED_BAND_ORDER),
        "class_names": list(class_names),
        "split_counts": split_counts,
        "training_metadata_present": isinstance(metadata, dict),
        "cpu_load": True,
        "state_dict_strict": True,
    }

    return model, checkpoint, report


def verify_phase_artifact_contract(
    feature_dir: Path,
    clustering_dir: Path,
    prototype_dir: Path,
) -> dict[str, Any]:
    feature_dir = feature_dir.resolve()
    clustering_dir = clustering_dir.resolve()
    prototype_dir = prototype_dir.resolve()

    missing: list[str] = []

    feature_paths = [
        feature_dir / split_name / "sample_metadata.csv"
        for split_name in ("train", "validation", "test")
    ]

    feature_paths.append(feature_dir / "feature_metadata.json")

    feature_paths += [
        feature_dir / split_name / "fused.npy"
        for split_name in ("train", "validation", "test")
    ]

    clustering_paths = [
        clustering_dir / "train_cluster_assignments.npy",
        clustering_dir / "train_cluster_assignments.csv",
        clustering_dir / "fitted_clustering.npz",
        clustering_dir / "clustering_metadata.json",
    ]

    prototype_paths = [
        prototype_dir / "prototypes.json",
        prototype_dir / "cluster_sizes.csv",
    ]

    for path in feature_paths + clustering_paths + prototype_paths:
        if not path.is_file():
            missing.append(str(path))

    if missing:
        return {
            "ready": False,
            "missing": missing,
            "note": "Real experiment artifacts are absent or incomplete.",
        }

    feature_report, feature_is_synthetic = validate_feature_artifact_provenance(
        feature_dir
    )

    clustering_metadata = json.loads(
        (clustering_dir / "clustering_metadata.json").read_text(
            encoding="utf-8-sig"
        )
    )

    prototype_report = json.loads(
        (prototype_dir / "prototypes.json").read_text(
            encoding="utf-8-sig"
        )
    )

    clustering_is_synthetic = require_matching_artifact_origin(
        feature_report,
        clustering_metadata,
        parent_stage="Phase 5",
        child_stage="Phase 6",
    )

    prototype_is_synthetic = require_matching_artifact_origin(
        clustering_metadata,
        prototype_report,
        parent_stage="Phase 6",
        child_stage="Phase 7",
    )

    if feature_is_synthetic or clustering_is_synthetic or prototype_is_synthetic:
        return {
            "ready": False,
            "missing": [],
            "note": "Synthetic artifacts are implementation tests, not real experiment inputs.",
        }

    if clustering_metadata.get("test_used_only_for_assignment") is not True:
        raise RuntimeError(
            "Phase 6 artifact does not declare test assignment-only usage"
        )

    algorithm = clustering_metadata.get("algorithm", "kmeans")

    if algorithm not in {"kmeans", "gmm", "hdbscan"}:
        raise RuntimeError("Phase 6 artifact declares an unsupported clustering algorithm")

    if algorithm == "hdbscan":
        if clustering_metadata.get("noise_label") != -1:
            raise RuntimeError("HDBSCAN artifact must declare noise_label=-1")

    if clustering_metadata.get("selection_data_scope") != "training features only":
        raise RuntimeError("Phase 6 selection is not declared training-only")

    clustering_provenance = clustering_metadata.get("provenance")

    if not isinstance(clustering_provenance, dict):
        raise RuntimeError("Phase 6 metadata is missing artifact provenance")

    for field, expected in {
        "feature_metadata_sha256": sha256_file(
            feature_dir / "feature_metadata.json"
        ),
        "training_features_sha256": sha256_file(
            feature_dir / "train" / "fused.npy"
        ),
    }.items():
        if clustering_provenance.get(field) != expected:
            raise RuntimeError(f"Phase 6 provenance mismatch for {field}")

    if prototype_report.get("train_only") is not True:
        raise RuntimeError(
            "Phase 7 artifact does not declare training-only prototypes"
        )

    prototype_provenance = prototype_report.get("provenance")

    if not isinstance(prototype_provenance, dict):
        raise RuntimeError("Phase 7 metadata is missing artifact provenance")

    for field, expected in {
        "feature_metadata_sha256": sha256_file(
            feature_dir / "feature_metadata.json"
        ),
        "training_features_sha256": sha256_file(
            feature_dir / "train" / "fused.npy"
        ),
        "phase6_metadata_sha256": sha256_file(
            clustering_dir / "clustering_metadata.json"
        ),
        "phase6_assignments_sha256": sha256_file(
            clustering_dir / "train_cluster_assignments.npy"
        ),
        "phase6_fitted_model_sha256": sha256_file(
            clustering_dir / "fitted_clustering.npz"
        ),
    }.items():
        if prototype_provenance.get(field) != expected:
            raise RuntimeError(f"Phase 7 provenance mismatch for {field}")

    return {
        "ready": True,
        "feature_dir": str(feature_dir),
        "clustering_dir": str(clustering_dir),
        "prototype_dir": str(prototype_dir),
        "test_assignment_only": True,
        "prototype_train_only": True,
    }
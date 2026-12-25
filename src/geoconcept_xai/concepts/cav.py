"""Training-only concept activation vectors and GeoConceptNet sensitivities."""

from __future__ import annotations

import csv
import inspect
import json
import os
import platform
import shutil
import tempfile
import time
from itertools import combinations
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import sklearn
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import GroupShuffleSplit
from sklearn.preprocessing import StandardScaler

from geoconcept_xai.concepts.clustering import validate_features
from geoconcept_xai.concepts.feature_extraction import (
    load_trained_geoconceptnet,
    sha256_file,
)
from geoconcept_xai.concepts.geographic_stability import (
    _read_json,
    _validate_and_load_inputs,
)
from scripts import preprocess_eurosat


class InsufficientSamplesError(ValueError):
    """Raised when geographic holdout cannot retain both binary classes."""


def exclude_hdbscan_noise(
    labels: np.ndarray,
    activations: np.ndarray,
    groups: Sequence[str],
    train_metadata: Sequence[Mapping[str, str]],
) -> tuple[np.ndarray, np.ndarray, list[str], list[dict[str, str]], int]:
    """Exclude HDBSCAN -1 noise and retain contiguous non-noise concept IDs."""
    labels = np.asarray(labels)
    activations = np.asarray(activations)
    if labels.ndim != 1:
        raise ValueError("HDBSCAN labels must be one-dimensional")
    if activations.ndim != 2 or activations.shape[0] != labels.shape[0]:
        raise ValueError("CAV activations and HDBSCAN labels are misaligned")
    if len(groups) != labels.shape[0] or len(train_metadata) != labels.shape[0]:
        raise ValueError("CAV geographic/sample metadata is misaligned")
    if not np.issubdtype(labels.dtype, np.integer):
        raise ValueError("HDBSCAN labels must be integers")
    original_ids = sorted(
        int(value)
        for value in np.unique(labels).tolist()
        if value >= 0
    )
    if not original_ids:
        raise RuntimeError("HDBSCAN has no non-noise concepts for CAV training")
    mapping = {
        original_id: contiguous_id
        for contiguous_id, original_id in enumerate(original_ids)
    }
    noise_mask = labels == -1
    non_noise_mask = labels >= 0
    remapped = np.asarray(
        [mapping[int(value)] for value in labels[non_noise_mask]],
        dtype=np.int64,
    )
    filtered_activations = activations[non_noise_mask]
    filtered_groups = [
        str(group)
        for index, group in enumerate(groups)
        if non_noise_mask[index]
    ]
    filtered_metadata = [
        dict(row)
        for index, row in enumerate(train_metadata)
        if non_noise_mask[index]
    ]
    return (
        remapped,
        filtered_activations,
        filtered_groups,
        filtered_metadata,
        int(np.count_nonzero(noise_mask)),
    )


def _validate_config(config: Mapping[str, Any]) -> dict[str, Any]:
    name = config.get("experiment_name")
    if not isinstance(name, str) or not name.strip():
        raise ValueError("experiment_name must be a nonempty string")
    if config.get("device") != "cpu":
        raise ValueError("CAV analysis is CPU-only")
    cpu_threads = config.get("cpu_threads")
    if (
        not isinstance(cpu_threads, int)
        or isinstance(cpu_threads, bool)
        or cpu_threads < 1
    ):
        raise ValueError("cpu_threads must be a positive integer")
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
    fraction = config.get("evaluation_component_fraction")
    if (
        not isinstance(fraction, (int, float))
        or isinstance(fraction, bool)
        or not 0 < fraction < 1
    ):
        raise ValueError("evaluation_component_fraction must be between zero and one")
    minimum = config.get("minimum_samples_per_class")
    if not isinstance(minimum, int) or isinstance(minimum, bool) or minimum < 2:
        raise ValueError("minimum_samples_per_class must be an integer of at least two")
    attempts = config.get("group_split_attempts")
    if not isinstance(attempts, int) or isinstance(attempts, bool) or attempts < 1:
        raise ValueError("group_split_attempts must be a positive integer")
    controls = config.get("random_control_repeats")
    if not isinstance(controls, int) or isinstance(controls, bool) or controls < 1:
        raise ValueError("random_control_repeats must be a positive integer")
    batch_size = config.get("gradient_batch_size")
    if not isinstance(batch_size, int) or isinstance(batch_size, bool) or batch_size < 1:
        raise ValueError("gradient_batch_size must be a positive integer")
    classifier = config.get("classifier")
    if not isinstance(classifier, dict):
        raise ValueError("classifier must be an object")
    regularization = classifier.get("C")
    max_iter = classifier.get("max_iter")
    if (
        not isinstance(regularization, (int, float))
        or isinstance(regularization, bool)
        or not np.isfinite(regularization)
        or regularization <= 0
    ):
        raise ValueError("classifier.C must be finite and positive")
    if not isinstance(max_iter, int) or isinstance(max_iter, bool) or max_iter < 1:
        raise ValueError("classifier.max_iter must be a positive integer")
    thresholds = config.get("reliability_thresholds")
    if not isinstance(thresholds, dict):
        raise ValueError("reliability_thresholds must be an object")
    for key in ("minimum_mean_balanced_accuracy", "minimum_mean_direction_cosine"):
        value = thresholds.get(key)
        if (
            not isinstance(value, (int, float))
            or isinstance(value, bool)
            or not 0 <= value <= 1
        ):
            raise ValueError(f"{key} must be between zero and one")
    cluster_ids = config.get("cluster_ids")
    if cluster_ids is not None and (
        not isinstance(cluster_ids, list)
        or not cluster_ids
        or any(
            not isinstance(cluster_id, int)
            or isinstance(cluster_id, bool)
            or cluster_id < 0
            for cluster_id in cluster_ids
        )
        or len(set(cluster_ids)) != len(cluster_ids)
    ):
        raise ValueError("cluster_ids must be null or unique nonnegative integers")
    return dict(config)


def normalize_cav(direction: np.ndarray) -> np.ndarray:
    """Normalize a finite, nonzero CAV direction."""
    vector = np.asarray(direction, dtype=np.float64)
    if vector.ndim != 1 or vector.size < 1:
        raise ValueError("CAV direction must be a nonempty one-dimensional vector")
    if not np.isfinite(vector).all():
        raise ValueError("CAV direction contains nonfinite values")
    norm = float(np.linalg.norm(vector))
    if not np.isfinite(norm) or norm <= np.finfo(np.float64).eps:
        raise ValueError("CAV direction has zero or numerically negligible norm")
    return (vector / norm).astype(np.float32)


def split_component_holdout(
    labels: np.ndarray,
    component_ids: Sequence[str],
    *,
    evaluation_fraction: float,
    seed: int,
    minimum_samples_per_class: int,
    attempts: int = 128,
) -> tuple[np.ndarray, np.ndarray, int]:
    """Split by verified geographic component, requiring both classes per fold."""
    labels = np.asarray(labels)
    raw_groups = list(component_ids)
    if any(not isinstance(group, str) or not group.strip() for group in raw_groups):
        raise ValueError("component_ids must contain nonempty strings")
    groups = np.asarray(raw_groups, dtype=str)
    if (
        labels.ndim != 1
        or groups.ndim != 1
        or labels.size != groups.size
        or labels.size < 4
        or not np.issubdtype(labels.dtype, np.integer)
        or set(np.unique(labels).tolist()) != {0, 1}
    ):
        raise ValueError("labels and component_ids must be aligned binary vectors")
    if (
        not isinstance(evaluation_fraction, (int, float))
        or isinstance(evaluation_fraction, bool)
        or not np.isfinite(evaluation_fraction)
        or not 0 < evaluation_fraction < 1
        or not isinstance(minimum_samples_per_class, int)
        or isinstance(minimum_samples_per_class, bool)
        or minimum_samples_per_class < 1
    ):
        raise ValueError("Invalid grouped holdout fraction or minimum sample count")
    if (
        not isinstance(attempts, int)
        or isinstance(attempts, bool)
        or attempts < 1
        or not isinstance(seed, int)
        or isinstance(seed, bool)
        or not 0 <= seed < 2**32
    ):
        raise ValueError("Invalid grouped holdout seed or attempt count")

    last_counts: tuple[int, int, int, int] | None = None
    dummy = np.zeros((labels.size, 1), dtype=np.float32)
    for attempt in range(attempts):
        splitter = GroupShuffleSplit(
            n_splits=1,
            test_size=evaluation_fraction,
            random_state=(seed + attempt) % 2**32,
        )
        train_indices, evaluation_indices = next(
            splitter.split(dummy, labels, groups)
        )
        train_counts = tuple(
            int(np.count_nonzero(labels[train_indices] == label))
            for label in (0, 1)
        )
        evaluation_counts = tuple(
            int(np.count_nonzero(labels[evaluation_indices] == label))
            for label in (0, 1)
        )
        last_counts = (*train_counts, *evaluation_counts)
        if min(last_counts) < minimum_samples_per_class:
            continue
        train_groups = set(groups[train_indices])
        evaluation_groups = set(groups[evaluation_indices])
        if train_groups & evaluation_groups:
            raise RuntimeError("Geographic component leakage in grouped holdout")
        return train_indices, evaluation_indices, attempt + 1

    raise InsufficientSamplesError(
        "Could not create component-disjoint fit/evaluation folds with at least "
        f"{minimum_samples_per_class} samples per class after {attempts} attempts; "
        f"last fit-positive/negative and evaluation-positive/negative counts: "
        f"{last_counts}"
    )


def _balanced_sample(
    indices: np.ndarray,
    labels: np.ndarray,
    *,
    seed: int,
    minimum_samples_per_class: int,
) -> tuple[np.ndarray, np.ndarray]:
    positive = indices[labels[indices] == 1]
    negative = indices[labels[indices] == 0]
    count = min(positive.size, negative.size)
    if count < minimum_samples_per_class:
        raise InsufficientSamplesError(
            "Balanced sample has fewer than "
            f"{minimum_samples_per_class} examples in at least one class "
            f"(positive={positive.size}, negative={negative.size})"
        )
    rng = np.random.default_rng(seed)
    selected = np.concatenate(
        (
            rng.choice(positive, size=count, replace=False),
            rng.choice(negative, size=count, replace=False),
        )
    )
    selected_labels = labels[selected].astype(np.int64, copy=True)
    order = rng.permutation(selected.size)
    return selected[order], selected_labels[order]


def _random_control_sample(
    indices: np.ndarray,
    *,
    samples_per_class: int,
    seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    if samples_per_class < 1 or indices.size < 2 * samples_per_class:
        raise InsufficientSamplesError(
            "Random control fold does not contain enough unique samples "
            f"for {samples_per_class} per pseudo-class"
        )
    rng = np.random.default_rng(seed)
    selected = rng.choice(
        indices,
        size=2 * samples_per_class,
        replace=False,
    )
    labels = np.concatenate(
        (
            np.ones(samples_per_class, dtype=np.int64),
            np.zeros(samples_per_class, dtype=np.int64),
        )
    )
    order = rng.permutation(selected.size)
    return selected[order], labels[order]


def fit_linear_cav(
    fit_features: np.ndarray,
    fit_labels: np.ndarray,
    *,
    C: float = 1.0,
    max_iter: int = 1000,
    seed: int = 0,
) -> tuple[np.ndarray, StandardScaler, LogisticRegression]:
    """Fit a standardized linear classifier and return its original-space CAV."""
    features = validate_features(fit_features, "CAV fit features")
    labels = np.asarray(fit_labels)
    if (
        labels.ndim != 1
        or labels.size != features.shape[0]
        or not np.issubdtype(labels.dtype, np.integer)
        or set(np.unique(labels).tolist()) != {0, 1}
    ):
        raise ValueError("CAV fit labels must contain aligned binary values 0 and 1")
    if not np.isfinite(C) or C <= 0 or max_iter < 1 or seed < 0:
        raise ValueError("Invalid logistic-regression configuration")
    scaler = StandardScaler()
    scaled = scaler.fit_transform(features)
    classifier_parameters = {
        "max_iter": max_iter,
        "solver": "lbfgs",
        "random_state": seed,
    }
    if "alpha" in inspect.signature(LogisticRegression).parameters:
        classifier_parameters["alpha"] = 1.0 / C
    else:
        classifier_parameters["C"] = C
    classifier = LogisticRegression(**classifier_parameters)
    classifier.fit(scaled, labels)
    if classifier.classes_.tolist() != [0, 1]:
        raise RuntimeError("CAV classifier did not preserve positive class ordering")
    original_space_direction = classifier.coef_[0] / scaler.scale_
    direction = normalize_cav(original_space_direction)
    return direction, scaler, classifier


def evaluate_linear_cav(
    features: np.ndarray,
    labels: np.ndarray,
    scaler: StandardScaler,
    classifier: LogisticRegression,
) -> dict[str, float]:
    values = validate_features(features, "CAV evaluation features")
    truth = np.asarray(labels)
    if (
        truth.ndim != 1
        or truth.size != values.shape[0]
        or set(np.unique(truth).tolist()) != {0, 1}
    ):
        raise ValueError("CAV evaluation labels must contain both binary classes")
    scaled = scaler.transform(values)
    predictions = classifier.predict(scaled)
    positive_probabilities = classifier.predict_proba(scaled)[:, 1]
    return {
        "accuracy": float(accuracy_score(truth, predictions)),
        "balanced_accuracy": float(balanced_accuracy_score(truth, predictions)),
        "precision": float(precision_score(truth, predictions, zero_division=0)),
        "recall": float(recall_score(truth, predictions, zero_division=0)),
        "f1": float(f1_score(truth, predictions, zero_division=0)),
        "roc_auc": float(roc_auc_score(truth, positive_probabilities)),
    }


def compute_tcav_directional_derivatives(
    model: torch.nn.Module,
    inputs: torch.Tensor,
    cav_directions: np.ndarray | torch.Tensor,
    class_indices: Sequence[int],
) -> tuple[np.ndarray, np.ndarray]:
    """Compute logit derivatives along pooled post-Transformer CAV directions.

    The model returns token activations used to form its classifier input by
    mean pooling. Summing token gradients is the exact derivative for applying
    the same CAV displacement to every token before that mean.
    """
    if (
        not isinstance(inputs, torch.Tensor)
        or inputs.ndim < 2
        or inputs.shape[0] < 1
        or inputs.dtype != torch.float32
        or not bool(torch.isfinite(inputs).all())
    ):
        raise ValueError("inputs must be a nonempty finite float32 tensor batch")
    directions = torch.as_tensor(cav_directions, dtype=torch.float32)
    if directions.ndim == 1:
        directions = directions.unsqueeze(0)
    if (
        directions.ndim != 2
        or directions.shape[0] < 1
        or directions.shape[1] < 1
        or not bool(torch.isfinite(directions).all())
    ):
        raise ValueError("CAV directions must be a finite vector or matrix")
    norms = torch.linalg.vector_norm(directions, dim=1)
    if bool(torch.any(norms <= torch.finfo(directions.dtype).eps)):
        raise ValueError("CAV directions contain a zero-norm vector")
    directions = directions / norms[:, None]
    classes = list(class_indices)
    if (
        not classes
        or len(set(classes)) != len(classes)
        or any(
            not isinstance(class_index, int)
            or isinstance(class_index, bool)
            or class_index < 0
            for class_index in classes
        )
    ):
        raise ValueError("class_indices must be unique nonnegative integers")

    was_training = model.training
    model.eval()
    try:
        with torch.enable_grad():
            model_inputs = inputs.detach().requires_grad_(True)
            output = model(model_inputs, return_features=True)
            logits = getattr(output, "logits", None)
            features = getattr(output, "features", None)
            if not isinstance(logits, torch.Tensor) or not isinstance(features, dict):
                raise RuntimeError(
                    "Model must return logits and intermediate features on request"
                )
            tokens = features.get("spatial_tokens")
            if (
                not isinstance(tokens, torch.Tensor)
                or tokens.ndim != 3
                or tokens.shape[0] != inputs.shape[0]
                or tokens.shape[2] != directions.shape[1]
                or logits.ndim != 2
                or logits.shape[0] != inputs.shape[0]
                or not bool(torch.isfinite(tokens).all())
                or not bool(torch.isfinite(logits).all())
            ):
                raise RuntimeError(
                    "Model post-Transformer activations or logits are incompatible "
                    "with the supplied CAVs"
                )
            if any(class_index >= logits.shape[1] for class_index in classes):
                raise ValueError("class_indices contain an out-of-range model class")
            derivatives = torch.empty(
                (inputs.shape[0], directions.shape[0], len(classes)),
                dtype=torch.float32,
                device=logits.device,
            )
            for class_position, class_index in enumerate(classes):
                token_gradient = torch.autograd.grad(
                    logits[:, class_index].sum(),
                    tokens,
                    retain_graph=class_position < len(classes) - 1,
                    create_graph=False,
                )[0]
                pooled_gradient = token_gradient.sum(dim=1)
                derivatives[:, :, class_position] = pooled_gradient @ directions.T
            pooled_activations = tokens.mean(dim=1).detach().cpu().numpy()
            return derivatives.detach().cpu().numpy(), pooled_activations
    finally:
        model.train(was_training)


def _score_tcav_on_rows(
    *,
    model: torch.nn.Module,
    directions: np.ndarray,
    sample_indices: np.ndarray,
    train_metadata: Sequence[Mapping[str, str]],
    expected_activations: np.ndarray,
    normalization: dict[str, Any],
    class_names: Sequence[str],
    batch_size: int,
) -> list[dict[str, Any]]:
    selected_rows = [dict(train_metadata[int(index)]) for index in sample_indices]
    derivative_batches: list[np.ndarray] = []
    seen = 0
    for images_np, _labels, paths in preprocess_eurosat.iter_normalized_batches(
        selected_rows,
        "train",
        normalization,
        batch_size=batch_size,
    ):
        count = len(paths)
        batch_indices = sample_indices[seen : seen + count]
        expected_paths = [
            train_metadata[int(index)]["relative_tiff_path"]
            for index in batch_indices
        ]
        if paths != expected_paths:
            raise RuntimeError("Normalized image rows differ from selected training IDs")
        derivatives, pooled_activations = compute_tcav_directional_derivatives(
            model,
            torch.from_numpy(images_np),
            directions,
            list(range(len(class_names))),
        )
        if not np.allclose(
            pooled_activations,
            expected_activations[batch_indices],
            rtol=1e-4,
            atol=1e-5,
        ):
            raise RuntimeError(
                "Checkpoint forward activations differ from Phase 5 "
                "transformer_features for held-out training samples"
            )
        derivative_batches.append(derivatives)
        seen += count
    if seen != sample_indices.size:
        raise RuntimeError(
            f"Read {seen} held-out training images; expected {sample_indices.size}"
        )
    all_derivatives = np.concatenate(derivative_batches, axis=0)
    summaries = []
    for class_position, class_name in enumerate(class_names):
        concept_values = all_derivatives[:, 0, class_position]
        control_values = all_derivatives[:, 1:, class_position]
        summaries.append(
            {
                "class_index": class_position,
                "class_name": class_name,
                "tcav_score": float(np.mean(concept_values > 0)),
                "mean_directional_derivative": float(np.mean(concept_values)),
                "random_control_tcav_scores": [
                    float(np.mean(control_values[:, control] > 0))
                    for control in range(control_values.shape[1])
                ],
                "random_control_mean_directional_derivatives": [
                    float(np.mean(control_values[:, control]))
                    for control in range(control_values.shape[1])
                ],
                "evaluation_positive_count": int(all_derivatives.shape[0]),
            }
        )
    return summaries


def _pairwise_direction_cosines(directions: Sequence[np.ndarray]) -> dict[str, Any]:
    if len(directions) < 2:
        return {"pair_count": 0, "mean": None, "minimum": None}
    cosines = [
        float(np.clip(np.dot(left, right), -1.0, 1.0))
        for left, right in combinations(directions, 2)
    ]
    return {
        "pair_count": len(cosines),
        "mean": float(np.mean(cosines)),
        "minimum": float(np.min(cosines)),
    }


def _write_sample_rows(
    writer: csv.DictWriter,
    *,
    concept_id: int,
    seed: int,
    kind: str,
    partition: str,
    selected_indices: np.ndarray,
    labels: np.ndarray,
    train_metadata: Sequence[Mapping[str, str]],
) -> None:
    for sample_index, label in zip(selected_indices.tolist(), labels.tolist()):
        row = train_metadata[sample_index]
        writer.writerow(
            {
                "concept_id": concept_id,
                "seed": seed,
                "kind": kind,
                "partition": partition,
                "assigned_label": "positive" if label == 1 else "negative",
                "feature_row_index": sample_index,
                "relative_tiff_path": row["relative_tiff_path"],
                "component_id": row["component_id"],
                "source_sha256": row["source_sha256"],
                "split_name": row["split_name"],
            }
        )


def run_cav_analysis(
    *,
    feature_dir: Path,
    clustering_dir: Path,
    checkpoint_path: Path,
    output_dir: Path,
    config_path: Path,
) -> dict[str, Any]:
    """Fit CAVs on training components and score held-out training gradients."""
    output_dir = output_dir.resolve()
    config_path = config_path.resolve()
    if output_dir.exists():
        raise FileExistsError(f"Refusing to overwrite output directory: {output_dir}")
    config = _validate_config(_read_json(config_path, "CAV configuration"))
    torch.manual_seed(min(config["random_seeds"]))
    torch.set_num_threads(config["cpu_threads"])
    torch.use_deterministic_algorithms(True)
    clustering_report = _read_json(
        clustering_dir.resolve() / "clustering_metadata.json",
        "Phase 6 clustering metadata",
    )
    clustering_representation = clustering_report.get("representation")
    if not isinstance(clustering_representation, str) or not clustering_representation:
        raise RuntimeError("Phase 6 metadata is missing its feature representation")
    data = _validate_and_load_inputs(
        feature_dir,
        clustering_dir,
        clustering_representation,
    )
    if data["synthetic_output"]:
        raise RuntimeError(
            "CAV experiments require real checkpoint-backed Phase 5/6 artifacts; "
            "synthetic fixtures are implementation tests only"
        )

    feature_report = data["feature_report"]
    feature_path = data["feature_dir"] / "train" / "transformer_features.npy"
    if not feature_path.is_file():
        raise FileNotFoundError(f"Phase 5 CAV activation file not found: {feature_path}")
    activations = validate_features(
        np.asarray(np.load(feature_path, mmap_mode="r", allow_pickle=False)),
        "training transformer_features",
    )
    if activations.shape != (len(data["train_metadata"]), 64):
        raise RuntimeError(
            "Phase 5 transformer_features must be row-aligned 64-dimensional "
            "post-Transformer pooled activations"
        )
    representations = feature_report.get("representations")
    transformer_contract = (
        representations.get("transformer_features")
        if isinstance(representations, dict)
        else None
    )
    if (
        not isinstance(transformer_contract, dict)
        or transformer_contract.get("shape") != [64]
    ):
        raise RuntimeError("Phase 5 metadata does not declare 64D transformer_features")

    model_config_path = (
        preprocess_eurosat.PROJECT_ROOT / "configs" / "geoconceptnet.json"
    )
    model, _checkpoint, checkpoint_identity = load_trained_geoconceptnet(
        Path(checkpoint_path),
        model_config_path,
        manifest_sha256=data["manifest_sha256"],
        split_metadata_sha256=data["split_metadata_sha256"],
        normalization_sha256=data["normalization_sha256"],
    )
    feature_checkpoint = feature_report.get("checkpoint")
    if (
        not isinstance(feature_checkpoint, dict)
        or feature_checkpoint.get("sha256") != checkpoint_identity["sha256"]
    ):
        raise RuntimeError(
            "Supplied checkpoint identity differs from the Phase 5 feature checkpoint"
        )

    labels = data["reference_labels"]
    hdbscan_noise_count = 0
    hdbscan_noise_rate = 0.0
    if data["algorithm"] == "hdbscan":
        labels, activations, groups, train_metadata, hdbscan_noise_count = (
            exclude_hdbscan_noise(
                labels,
                activations,
                groups,
                train_metadata,
            )
        )
        hdbscan_noise_rate = (
            float(hdbscan_noise_count / data["reference_labels"].size)
        )
        original_cluster_count = data["cluster_count"]
        if np.unique(labels).size != original_cluster_count:
            raise RuntimeError(
                "HDBSCAN non-noise concepts are missing after noise exclusion"
            )
    cluster_ids = config["cluster_ids"]
    if cluster_ids is None:
        cluster_ids = list(range(data["cluster_count"]))
    if any(cluster_id >= data["cluster_count"] for cluster_id in cluster_ids):
        raise ValueError("Configured cluster_ids exceed Phase 6 cluster count")
    groups = data["component_ids"]
    train_metadata = data["train_metadata"]
    normalization = json.loads(
        preprocess_eurosat.OUTPUT_PATH.read_text(encoding="utf-8-sig")
    )
    class_names = tuple(preprocess_eurosat.EXPECTED_CLASSES)
    if len(class_names) != model.config.num_classes:
        raise RuntimeError("Model output classes differ from verified class ordering")

    output_dir.parent.mkdir(parents=True, exist_ok=True)
    temporary = Path(
        tempfile.mkdtemp(prefix=f".{output_dir.name}.", dir=output_dir.parent)
    )
    started = time.perf_counter()
    direction_records: list[tuple[int, int, np.ndarray, np.ndarray]] = []
    run_summaries: list[dict[str, Any]] = []
    concept_summaries: list[dict[str, Any]] = []
    sample_csv = temporary / "cav_sample_membership.csv"
    try:
        with sample_csv.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(
                stream,
                fieldnames=[
                    "concept_id",
                    "seed",
                    "kind",
                    "partition",
                    "assigned_label",
                    "feature_row_index",
                    "relative_tiff_path",
                    "component_id",
                    "source_sha256",
                    "split_name",
                ],
            )
            writer.writeheader()
            for concept_id in cluster_ids:
                concept_directions: list[np.ndarray] = []
                concept_seed_metrics: list[float] = []
                failed_seeds: list[dict[str, Any]] = []
                concept_positive_count = int(np.count_nonzero(labels == concept_id))
                binary_labels = (labels == concept_id).astype(np.int64)
                if np.unique(binary_labels).size != 2:
                    raise RuntimeError(
                        f"Phase 6 concept {concept_id} lacks positive or negative samples"
                    )

                for seed in config["random_seeds"]:
                    try:
                        fit_group_indices, evaluation_group_indices, attempt_count = (
                            split_component_holdout(
                                binary_labels,
                                groups,
                                evaluation_fraction=config[
                                    "evaluation_component_fraction"
                                ],
                                seed=seed,
                                minimum_samples_per_class=config[
                                    "minimum_samples_per_class"
                                ],
                                attempts=config["group_split_attempts"],
                            )
                        )
                        fit_indices, fit_labels = _balanced_sample(
                            fit_group_indices,
                            binary_labels,
                            seed=seed + 11,
                            minimum_samples_per_class=config[
                                "minimum_samples_per_class"
                            ],
                        )
                        eval_indices, eval_labels = _balanced_sample(
                            evaluation_group_indices,
                            binary_labels,
                            seed=seed + 23,
                            minimum_samples_per_class=config[
                                "minimum_samples_per_class"
                            ],
                        )
                    except InsufficientSamplesError as error:
                        failed_seeds.append(
                            {
                                "seed": seed,
                                "status": "insufficient_samples",
                                "reason": str(error),
                            }
                        )
                        continue

                    classifier_seed = (seed + concept_id * 1009) % 2**32
                    cav, scaler, classifier = fit_linear_cav(
                        activations[fit_indices],
                        fit_labels,
                        C=float(config["classifier"]["C"]),
                        max_iter=int(config["classifier"]["max_iter"]),
                        seed=classifier_seed,
                    )
                    evaluation_metrics = evaluate_linear_cav(
                        activations[eval_indices],
                        eval_labels,
                        scaler,
                        classifier,
                    )
                    concept_seed_metrics.append(
                        evaluation_metrics["balanced_accuracy"]
                    )
                    concept_directions.append(cav)

                    control_directions: list[np.ndarray] = []
                    control_runs: list[dict[str, Any]] = []
                    for control_repeat in range(config["random_control_repeats"]):
                        control_seed = (
                            seed
                            + concept_id * 65537
                            + control_repeat * 104729
                            + 31
                        ) % 2**32
                        control_fit_indices, control_fit_labels = _random_control_sample(
                            fit_group_indices,
                            samples_per_class=int(np.count_nonzero(fit_labels == 1)),
                            seed=control_seed,
                        )
                        control_eval_indices, control_eval_labels = _random_control_sample(
                            evaluation_group_indices,
                            samples_per_class=int(np.count_nonzero(eval_labels == 1)),
                            seed=(control_seed + 1) % 2**32,
                        )
                        control_cav, control_scaler, control_classifier = fit_linear_cav(
                            activations[control_fit_indices],
                            control_fit_labels,
                            C=float(config["classifier"]["C"]),
                            max_iter=int(config["classifier"]["max_iter"]),
                            seed=control_seed,
                        )
                        control_metrics = evaluate_linear_cav(
                            activations[control_eval_indices],
                            control_eval_labels,
                            control_scaler,
                            control_classifier,
                        )
                        control_directions.append(control_cav)
                        control_runs.append(
                            {
                                "repeat": control_repeat,
                                "seed": control_seed,
                                "classifier_metrics": control_metrics,
                            }
                        )
                        _write_sample_rows(
                            writer,
                            concept_id=concept_id,
                            seed=seed,
                            kind=f"random_control_{control_repeat}",
                            partition="fit",
                            selected_indices=control_fit_indices,
                            labels=control_fit_labels,
                            train_metadata=train_metadata,
                        )
                        _write_sample_rows(
                            writer,
                            concept_id=concept_id,
                            seed=seed,
                            kind=f"random_control_{control_repeat}",
                            partition="evaluation",
                            selected_indices=control_eval_indices,
                            labels=control_eval_labels,
                            train_metadata=train_metadata,
                        )

                    evaluation_positive_indices = eval_indices[eval_labels == 1]
                    tcav_summaries = _score_tcav_on_rows(
                        model=model,
                        directions=np.stack([cav, *control_directions]),
                        sample_indices=evaluation_positive_indices,
                        train_metadata=train_metadata,
                        expected_activations=activations,
                        normalization=normalization,
                        class_names=class_names,
                        batch_size=config["gradient_batch_size"],
                    )
                    fit_components = sorted(
                        {groups[int(index)] for index in fit_group_indices}
                    )
                    evaluation_components = sorted(
                        {groups[int(index)] for index in evaluation_group_indices}
                    )
                    run_summaries.append(
                        {
                            "concept_id": concept_id,
                            "seed": seed,
                            "status": "complete",
                            "group_split_attempt": attempt_count,
                            "fit_component_ids": fit_components,
                            "evaluation_component_ids": evaluation_components,
                            "fit_positive_count": int(np.count_nonzero(fit_labels == 1)),
                            "fit_negative_count": int(np.count_nonzero(fit_labels == 0)),
                            "evaluation_positive_count": int(
                                np.count_nonzero(eval_labels == 1)
                            ),
                            "evaluation_negative_count": int(
                                np.count_nonzero(eval_labels == 0)
                            ),
                            "classifier_metrics": evaluation_metrics,
                            "random_control_classifiers": control_runs,
                            "tcav_by_model_class": tcav_summaries,
                        }
                    )
                    direction_records.append(
                        (concept_id, seed, cav, np.stack(control_directions))
                    )
                    _write_sample_rows(
                        writer,
                        concept_id=concept_id,
                        seed=seed,
                        kind="concept",
                        partition="fit",
                        selected_indices=fit_indices,
                        labels=fit_labels,
                        train_metadata=train_metadata,
                    )
                    _write_sample_rows(
                        writer,
                        concept_id=concept_id,
                        seed=seed,
                        kind="concept",
                        partition="evaluation",
                        selected_indices=eval_indices,
                        labels=eval_labels,
                        train_metadata=train_metadata,
                    )

                direction_cosines = _pairwise_direction_cosines(concept_directions)
                mean_accuracy = (
                    float(np.mean(concept_seed_metrics))
                    if concept_seed_metrics
                    else None
                )
                thresholds = config["reliability_thresholds"]
                reliable = (
                    mean_accuracy is not None
                    and direction_cosines["mean"] is not None
                    and mean_accuracy
                    >= thresholds["minimum_mean_balanced_accuracy"]
                    and direction_cosines["mean"]
                    >= thresholds["minimum_mean_direction_cosine"]
                )
                concept_summaries.append(
                    {
                        "concept_id": concept_id,
                        "training_sample_count": concept_positive_count,
                        "training_sample_fraction": float(
                            concept_positive_count / labels.size
                        ),
                        "completed_seed_count": len(concept_directions),
                        "failed_seeds": failed_seeds,
                        "mean_heldout_balanced_accuracy": mean_accuracy,
                        "direction_cosine_stability": direction_cosines,
                        "random_control_mean_balanced_accuracy": (
                            float(
                                np.mean(
                                    [
                                        control["classifier_metrics"][
                                            "balanced_accuracy"
                                        ]
                                        for run in run_summaries
                                        if run["concept_id"] == concept_id
                                        for control in run["random_control_classifiers"]
                                    ]
                                )
                            )
                            if any(run["concept_id"] == concept_id for run in run_summaries)
                            else None
                        ),
                        "reliability_status": (
                            "meets_configured_thresholds"
                            if reliable
                            else "below_threshold_or_insufficient_repeats"
                        ),
                    }
                )

        if direction_records:
            np.savez(
                temporary / "cav_directions.npz",
                concept_ids=np.asarray(
                    [record[0] for record in direction_records],
                    dtype=np.int64,
                ),
                seeds=np.asarray(
                    [record[1] for record in direction_records],
                    dtype=np.int64,
                ),
                directions=np.stack([record[2] for record in direction_records]),
                random_control_directions=np.stack(
                    [record[3] for record in direction_records]
                ),
                activation_representation=np.asarray("transformer_features"),
            )

        report = {
            "experiment_name": config["experiment_name"],
            "status": "complete" if direction_records else "no_valid_cavs",
            "synthetic_output": False,
            "input_artifacts": "strictly validated trained checkpoint and Phase 5/6 artifacts",
            "device": "cpu",
            "activation_representation": "transformer_features",
            "activation_definition": (
                "Mean of GeoConceptNet post-Transformer spatial_tokens; this is "
                "the pooled vector passed directly to classifier in eval mode."
            ),
            "concept_source": (
                "Phase 6 training cluster assignments; these may have been "
                "discovered in the Phase 6 configured representation."
            ),
            "training_only": True,
            "classifier_evaluation_partition": (
                "Disjoint verified training component_id groups only"
            ),
            "algorithm": data["algorithm"],
            "hdbscan_noise_count": hdbscan_noise_count,
            "hdbscan_noise_rate": hdbscan_noise_rate,
            "validation_or_test_used": False,
            "positive_class_definition": (
                "Training samples assigned to the requested Phase 6 cluster ID"
            ),
            "negative_class_definition": (
                "Balanced training samples assigned to any other Phase 6 cluster"
            ),
            "random_control_definition": (
                "Size-matched random pseudo-label partitions sampled without "
                "replacement within the same spatially disjoint fit/evaluation folds"
            ),
            "directional_derivative": (
                "For each output logit, sum gradients over post-Transformer tokens "
                "and dot with the pooled-activation CAV. The derivative corresponds "
                "to shifting every token by the same CAV before mean pooling."
            ),
            "tcav_definition": (
                "Fraction of held-out concept-positive training samples with a "
                "positive logit directional derivative, reported per model class."
            ),
            "interpretation_limitations": [
                "CAV classifier quality is not proof of semantic validity or causality.",
                "TCAV scores are sensitivity measurements, not causal explanations.",
                "Random controls are finite-sample checks and do not establish significance.",
                "Concept labels inherit the meaning and limitations of Phase 6 clusters.",
                "Only verified training samples are used; no validation or test rows are read.",
                "This command has not been run as part of implementation testing.",
            ],
            "config": config,
            "concepts": concept_summaries,
            "runs": run_summaries,
            "provenance": {
                "checkpoint": checkpoint_identity,
                "phase5_feature_metadata_sha256": sha256_file(
                    data["feature_report_path"]
                ),
                "transformer_features_sha256": sha256_file(feature_path),
                "phase6_assignment_sha256": sha256_file(data["assignment_path"]),
                "phase6_assignment_metadata_sha256": sha256_file(
                    data["assignment_csv_path"]
                ),
                "phase6_fitted_clustering_sha256": sha256_file(data["fitted_path"]),
                "manifest_sha256": data["manifest_sha256"],
                "split_metadata_sha256": data["split_metadata_sha256"],
                "normalization_sha256": data["normalization_sha256"],
                "model_config_sha256": data["model_config_sha256"],
                "config_sha256": sha256_file(config_path),
            },
            "software": {
                "python": platform.python_version(),
                "numpy": np.__version__,
                "scikit_learn": sklearn.__version__,
                "torch": torch.__version__,
            },
            "elapsed_seconds": time.perf_counter() - started,
        }
        with (temporary / "cav_report.json").open(
            "w",
            encoding="utf-8",
            newline="\n",
        ) as stream:
            json.dump(report, stream, indent=2, sort_keys=True, allow_nan=False)
            stream.write("\n")
        os.replace(temporary, output_dir)
        return report
    except Exception:
        if temporary.exists():
            shutil.rmtree(temporary)
        raise

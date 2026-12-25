
"""Geographic reliability metrics for spatially grouped predictions."""

from __future__ import annotations

from collections import Counter, defaultdict
from typing import Any, Sequence

import numpy as np
from sklearn.metrics import accuracy_score, f1_score

from geoconcept_xai.geographic.calibration import (
    compute_calibration_metrics,
    compute_predictive_uncertainty,
)


def compute_component_reliability(
    y_true: Sequence[str],
    y_pred: Sequence[str],
    component_ids: Sequence[str],
    class_labels: Sequence[str],
    min_samples: int = 10,
    probabilities: np.ndarray | None = None,
) -> list[dict[str, Any]]:
    """Calculate classification reliability for each geographic component.

    Components below ``min_samples`` are retained in the output but their
    metrics are set to None to avoid presenting unstable estimates as reliable.

    Args:
        y_true: Ground-truth class labels.
        y_pred: Predicted class labels.
        component_ids: Spatial component ID for each sample.
        class_labels: Complete ordered set of dataset class labels.
        min_samples: Minimum samples required to report metrics.

    Returns:
        One result dictionary per component, sorted by component ID.
    """
    if not (
        len(y_true) == len(y_pred) == len(component_ids)
    ):
        raise ValueError(
            "y_true, y_pred and component_ids must have equal lengths"
        )

    if not class_labels:
        raise ValueError("class_labels must not be empty")

    if len(set(class_labels)) != len(class_labels):
        raise ValueError("class_labels must not contain duplicates")

    if min_samples < 1:
        raise ValueError("min_samples must be at least 1")

    if not y_true:
        raise ValueError("At least one sample is required")

    allowed_labels = set(class_labels)

    unknown_labels = (
        set(y_true) | set(y_pred)
    ) - allowed_labels

    if unknown_labels:
        raise ValueError(
            f"Unknown class labels: {sorted(unknown_labels)}"
        )

    if any(not component_id for component_id in component_ids):
        raise ValueError("component_ids must not contain empty values")

    probability_array = None
    uncertainty = None
    class_to_index = {label: index for index, label in enumerate(class_labels)}
    if probabilities is not None:
        probability_array = np.asarray(probabilities, dtype=np.float64)
        if probability_array.shape != (len(y_true), len(class_labels)):
            raise ValueError(
                "probabilities must have one row per sample and one column per class"
            )
        uncertainty = compute_predictive_uncertainty(probability_array)

    grouped: dict[str, list[int]] = defaultdict(list)

    for index, component_id in enumerate(component_ids):
        grouped[component_id].append(index)

    results = []

    for component_id, indices in sorted(grouped.items()):
        actual = [y_true[index] for index in indices]
        predicted = [y_pred[index] for index in indices]
        sample_count = len(actual)
        support = Counter(actual)
        represented_classes = [
            label for label in class_labels if support.get(label, 0) > 0
        ]

        if sample_count < min_samples:
            accuracy = None
            macro_f1 = None
            error_rate = None
            status = "insufficient_samples"
        else:
            accuracy = float(accuracy_score(actual, predicted))
            macro_f1 = float(
                f1_score(
                    actual,
                    predicted,
                    labels=represented_classes,
                    average="macro",
                    zero_division=0,
                )
            )
            error_rate = 1.0 - accuracy
            status = "sufficient_samples"

        mean_confidence = None
        mean_entropy = None
        mean_normalized_entropy = None
        calibration = None
        if uncertainty is not None and sample_count >= min_samples:
            component_uncertainty = [uncertainty[index] for index in indices]
            mean_confidence = float(
                np.mean([item["confidence"] for item in component_uncertainty])
            )
            mean_entropy = float(
                np.mean(
                    [item["predictive_entropy"] for item in component_uncertainty]
                )
            )
            mean_normalized_entropy = float(
                np.mean(
                    [item["normalized_entropy"] for item in component_uncertainty]
                )
            )
            component_targets = np.asarray(
                [class_to_index[actual[index]] for index in range(sample_count)],
                dtype=np.int64,
            )
            calibration = compute_calibration_metrics(
                component_targets,
                probability_array[indices],
            )

        results.append({
            "component_id": component_id,
            "sample_count": sample_count,
            "component_sample_count": sample_count,
            "class_support": {
                label: support.get(label, 0) for label in class_labels
            },
            "represented_classes": represented_classes,
            "accuracy": accuracy,
            "macro_f1": macro_f1,
            "mean_confidence": mean_confidence,
            "mean_predictive_entropy": mean_entropy,
            "mean_normalized_entropy": mean_normalized_entropy,
            "error_rate": error_rate,
            "calibration": calibration,
            "status": status,
        })

    return results

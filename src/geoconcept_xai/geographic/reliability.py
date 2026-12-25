
"""Geographic reliability metrics for spatially grouped predictions."""

from __future__ import annotations

from collections import defaultdict
from typing import Any, Sequence

from sklearn.metrics import accuracy_score, f1_score


def compute_component_reliability(
    y_true: Sequence[str],
    y_pred: Sequence[str],
    component_ids: Sequence[str],
    class_labels: Sequence[str],
    min_samples: int = 10,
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

    grouped: dict[str, dict[str, list[str]]] = defaultdict(
        lambda: {"y_true": [], "y_pred": []}
    )

    for actual, predicted, component_id in zip(
        y_true, y_pred, component_ids
    ):
        grouped[component_id]["y_true"].append(actual)
        grouped[component_id]["y_pred"].append(predicted)

    results = []

    for component_id in sorted(grouped):
        actual = grouped[component_id]["y_true"]
        predicted = grouped[component_id]["y_pred"]
        sample_count = len(actual)

        if sample_count < min_samples:
            accuracy = None
            macro_f1 = None
            status = "insufficient_samples"
        else:
            accuracy = float(accuracy_score(actual, predicted))
            macro_f1 = float(
                f1_score(
                    actual,
                    predicted,
                    labels=list(class_labels),
                    average="macro",
                    zero_division=0,
                )
            )
            status = "sufficient_samples"

        results.append(
            {
                "component_id": component_id,
                "sample_count": sample_count,
                "accuracy": accuracy,
                "macro_f1": macro_f1,
                "status": status,
            }
        )

    return results

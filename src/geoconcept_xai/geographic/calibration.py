
"""Probability calibration and predictive uncertainty metrics."""

from __future__ import annotations

from typing import Any

import numpy as np


def _validate_probabilities(
    probabilities: np.ndarray,
) -> np.ndarray:
    """Validate and normalize the expected probability input format."""
    probabilities = np.asarray(probabilities, dtype=np.float64)

    if probabilities.ndim != 2:
        raise ValueError("Probabilities must be a 2D array")

    if probabilities.shape[0] == 0 or probabilities.shape[1] < 2:
        raise ValueError("At least one sample and two classes are required")

    if not np.all(np.isfinite(probabilities)):
        raise ValueError("Probabilities must contain only finite values")

    if np.any(probabilities < 0) or np.any(probabilities > 1):
        raise ValueError("Probabilities must be between 0 and 1")

    row_sums = probabilities.sum(axis=1)

    if not np.allclose(row_sums, 1.0, atol=1e-6):
        raise ValueError("Each probability row must sum to 1")

    return probabilities


def _validate_targets(
    y_true: np.ndarray,
    sample_count: int,
    class_count: int,
) -> np.ndarray:
    """Validate integer-encoded ground-truth class indices."""
    y_true = np.asarray(y_true)

    if y_true.ndim != 1 or len(y_true) != sample_count:
        raise ValueError("Targets must match the number of samples")

    if not np.issubdtype(y_true.dtype, np.integer):
        raise ValueError("Targets must contain integer class indices")

    if np.any(y_true < 0) or np.any(y_true >= class_count):
        raise ValueError("Target class index is out of range")

    return y_true.astype(np.int64, copy=False)


def compute_calibration_metrics(
    y_true: np.ndarray,
    probabilities: np.ndarray,
    num_bins: int = 15,
) -> dict[str, Any]:
    """Calculate Expected Calibration Error and multiclass Brier score.

    ECE uses maximum predicted probability and accuracy within equal-width
    confidence bins. The multiclass Brier score is the mean sum of squared
    differences between predicted probabilities and one-hot targets.
    """
    probabilities = _validate_probabilities(probabilities)

    y_true = _validate_targets(
        y_true,
        sample_count=probabilities.shape[0],
        class_count=probabilities.shape[1],
    )

    if num_bins < 1:
        raise ValueError("num_bins must be at least 1")

    predictions = probabilities.argmax(axis=1)
    confidence = probabilities.max(axis=1)
    correct = predictions == y_true

    bin_edges = np.linspace(0.0, 1.0, num_bins + 1)
    ece = 0.0
    bin_results = []

    for bin_index in range(num_bins):
        lower = bin_edges[bin_index]
        upper = bin_edges[bin_index + 1]

        if bin_index == 0:
            in_bin = (confidence >= lower) & (confidence <= upper)
        else:
            in_bin = (confidence > lower) & (confidence <= upper)

        count = int(in_bin.sum())

        if count == 0:
            continue

        mean_confidence = float(confidence[in_bin].mean())
        mean_accuracy = float(correct[in_bin].mean())

        ece += (count / len(y_true)) * abs(
            mean_accuracy - mean_confidence
        )

        bin_results.append(
            {
                "bin_index": bin_index,
                "lower_bound": float(lower),
                "upper_bound": float(upper),
                "sample_count": count,
                "mean_confidence": mean_confidence,
                "accuracy": mean_accuracy,
            }
        )

    one_hot = np.eye(probabilities.shape[1])[y_true]
    brier_score = float(
        np.mean(np.sum((probabilities - one_hot) ** 2, axis=1))
    )

    return {
        "ece": float(ece),
        "brier_score": brier_score,
        "num_bins": num_bins,
        "sample_count": len(y_true),
        "calibration_bins": bin_results,
    }


def compute_predictive_uncertainty(
    probabilities: np.ndarray,
) -> list[dict[str, float]]:
    """Calculate confidence and entropy for each prediction."""
    probabilities = _validate_probabilities(probabilities)

    epsilon = np.finfo(np.float64).eps
    clipped = np.clip(probabilities, epsilon, 1.0)

    entropy = -np.sum(clipped * np.log(clipped), axis=1)
    max_entropy = float(np.log(probabilities.shape[1]))

    normalized_entropy = entropy / max_entropy

    results = []

    for index in range(len(probabilities)):
        results.append(
            {
                "confidence": float(probabilities[index].max()),
                "predictive_entropy": float(entropy[index]),
                "normalized_entropy": float(normalized_entropy[index]),
                "predicted_class_index": int(
                    probabilities[index].argmax()
                ),
            }
        )

    return results

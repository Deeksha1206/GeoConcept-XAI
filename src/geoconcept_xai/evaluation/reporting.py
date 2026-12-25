"""Detailed evaluation summaries for saved or newly computed predictions."""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score

from geoconcept_xai.geographic.calibration import (
    compute_calibration_metrics,
    compute_predictive_uncertainty,
)
from geoconcept_xai.geographic.reliability import compute_component_reliability


def _distribution(values: Sequence[float]) -> dict[str, float | None]:
    array = np.asarray(values, dtype=np.float64)
    if array.size == 0:
        return {
            "mean": None,
            "median": None,
            "minimum": None,
            "maximum": None,
        }
    return {
        "mean": float(array.mean()),
        "median": float(np.median(array)),
        "minimum": float(array.min()),
        "maximum": float(array.max()),
    }


def _per_class_calibration(
    targets: np.ndarray,
    probabilities: np.ndarray,
    class_names: Sequence[str],
    num_bins: int,
    min_support: int,
) -> list[dict[str, Any]]:
    class_results = []
    bin_edges = np.linspace(0.0, 1.0, num_bins + 1)
    for class_index, class_name in enumerate(class_names):
        positive = targets == class_index
        positive_count = int(positive.sum())
        negative_count = int((~positive).sum())
        if positive_count < min_support or negative_count < min_support:
            class_results.append({
                "class_name": class_name,
                "support": positive_count,
                "negative_support": negative_count,
                "status": "insufficient_class_support",
                "calibration": None,
            })
            continue

        scores = probabilities[:, class_index]
        bins = []
        ece = 0.0
        for bin_index, (lower, upper) in enumerate(
            zip(bin_edges[:-1], bin_edges[1:])
        ):
            in_bin = (
                (scores >= lower) & (scores <= upper)
                if bin_index == 0
                else (scores > lower) & (scores <= upper)
            )
            count = int(in_bin.sum())
            if count == 0:
                continue
            mean_probability = float(scores[in_bin].mean())
            observed_frequency = float(positive[in_bin].mean())
            ece += (count / len(targets)) * abs(
                observed_frequency - mean_probability
            )
            bins.append({
                "bin_index": bin_index,
                "lower_bound": float(lower),
                "upper_bound": float(upper),
                "sample_count": count,
                "mean_confidence": mean_probability,
                "accuracy": observed_frequency,
            })
        one_vs_rest_brier = float(
            np.mean((scores - positive.astype(np.float64)) ** 2)
        )
        class_results.append({
            "class_name": class_name,
            "support": positive_count,
            "negative_support": negative_count,
            "status": "sufficient_samples",
            "calibration": {
                "ece": float(ece),
                "brier_score": one_vs_rest_brier,
                "one_vs_rest_brier_score": one_vs_rest_brier,
                "num_bins": num_bins,
                "sample_count": len(targets),
                "calibration_bins": bins,
            },
        })
    return class_results


def build_evaluation_analysis(
    y_true: Sequence[int],
    probabilities: np.ndarray,
    class_names: Sequence[str],
    component_ids: Sequence[str],
    *,
    min_component_samples: int = 10,
    num_bins: int = 15,
    min_class_support: int = 10,
) -> dict[str, Any]:
    """Create overall, component, calibration, and uncertainty result sections."""
    probabilities = np.asarray(probabilities, dtype=np.float64)
    targets = np.asarray(y_true)
    if probabilities.ndim != 2:
        raise ValueError("Probabilities must be a 2D array")
    if targets.ndim != 1 or len(targets) != len(probabilities):
        raise ValueError("Targets must match the probability sample count")
    if len(component_ids) != len(targets):
        raise ValueError("Component IDs must match the probability sample count")
    if probabilities.shape[1] != len(class_names):
        raise ValueError("Class names must match the probability class count")
    if not np.issubdtype(targets.dtype, np.integer):
        raise ValueError("Targets must contain integer class indices")
    if np.any(targets < 0) or np.any(targets >= len(class_names)):
        raise ValueError("Target class index is out of range")

    predictions = probabilities.argmax(axis=1)
    correct = predictions == targets
    uncertainties = compute_predictive_uncertainty(probabilities)
    confidence = probabilities.max(axis=1)
    entropy = np.asarray(
        [item["predictive_entropy"] for item in uncertainties],
        dtype=np.float64,
    )
    normalized_entropy = np.asarray(
        [item["normalized_entropy"] for item in uncertainties],
        dtype=np.float64,
    )
    calibration = compute_calibration_metrics(
        targets,
        probabilities,
        num_bins=num_bins,
    )
    calibration["per_class"] = _per_class_calibration(
        targets,
        probabilities,
        class_names,
        num_bins,
        min_class_support,
    )

    classwise_uncertainty = []
    for class_index, class_name in enumerate(class_names):
        class_mask = targets == class_index
        if not np.any(class_mask):
            classwise_uncertainty.append({
                "class_name": class_name,
                "support": 0,
                "accuracy": None,
                "mean_maximum_softmax_probability": None,
                "mean_predictive_entropy": None,
                "mean_normalized_entropy": None,
            })
            continue
        classwise_uncertainty.append({
            "class_name": class_name,
            "support": int(class_mask.sum()),
            "accuracy": float(correct[class_mask].mean()),
            "mean_maximum_softmax_probability": float(
                confidence[class_mask].mean()
            ),
            "mean_predictive_entropy": float(entropy[class_mask].mean()),
            "mean_normalized_entropy": float(
                normalized_entropy[class_mask].mean()
            ),
        })

    confidence_correctness = []
    bin_edges = np.linspace(0.0, 1.0, num_bins + 1)
    for bin_index, (lower, upper) in enumerate(
        zip(bin_edges[:-1], bin_edges[1:])
    ):
        in_bin = (
            (confidence >= lower) & (confidence <= upper)
            if bin_index == 0
            else (confidence > lower) & (confidence <= upper)
        )
        count = int(in_bin.sum())
        if count:
            confidence_correctness.append({
                "bin_index": bin_index,
                "lower_bound": float(lower),
                "upper_bound": float(upper),
                "sample_count": count,
                "mean_maximum_softmax_probability": float(
                    confidence[in_bin].mean()
                ),
                "accuracy": float(correct[in_bin].mean()),
            })

    true_names = [class_names[index] for index in targets]
    predicted_names = [class_names[index] for index in predictions]
    component_metrics = compute_component_reliability(
        true_names,
        predicted_names,
        component_ids,
        class_names,
        min_samples=min_component_samples,
        probabilities=probabilities,
    )

    sufficient = [
        item for item in component_metrics
        if item["status"] == "sufficient_samples"
    ]
    return {
        "overall_metrics": {
            "sample_count": int(len(targets)),
            "accuracy": float(accuracy_score(targets, predictions)),
            "balanced_accuracy": float(
                balanced_accuracy_score(targets, predictions)
            ),
            "macro_f1": float(f1_score(
                targets,
                predictions,
                labels=list(range(len(class_names))),
                average="macro",
                zero_division=0,
            )),
        },
        "geographic_reliability": {
            "minimum_component_samples": min_component_samples,
            "component_count": len(component_metrics),
            "sufficient_component_count": len(sufficient),
            "insufficient_component_count": (
                len(component_metrics) - len(sufficient)
            ),
            "components": component_metrics,
        },
        "calibration": {
            **calibration,
            "method": (
                "Raw maximum-softmax confidence with equal-width bins over [0, 1]; "
                "first bin is [0, upper], later bins are (lower, upper]. "
                "Multiclass Brier is mean per-sample sum of squared one-hot errors."
            ),
            "calibration_fit": {
                "performed": False,
                "fit_split": None,
                "note": "No post-hoc calibration was fitted.",
            },
            "confidence_correctness_bins": confidence_correctness,
        },
        "uncertainty": {
            "maximum_softmax_probability_label": (
                "Uncalibrated maximum softmax probability; not calibrated confidence."
            ),
            "mean_maximum_softmax_probability": float(confidence.mean()),
            "maximum_softmax_probability": _distribution(confidence),
            "predictive_entropy": _distribution(entropy),
            "normalized_entropy": _distribution(normalized_entropy),
            "correct_predictions": {
                "sample_count": int(correct.sum()),
                "maximum_softmax_probability": _distribution(confidence[correct]),
                "predictive_entropy": _distribution(entropy[correct]),
                "normalized_entropy": _distribution(
                    normalized_entropy[correct]
                ),
            },
            "incorrect_predictions": {
                "sample_count": int((~correct).sum()),
                "maximum_softmax_probability": _distribution(
                    confidence[~correct]
                ),
                "predictive_entropy": _distribution(entropy[~correct]),
                "normalized_entropy": _distribution(
                    normalized_entropy[~correct]
                ),
            },
            "classwise": classwise_uncertainty,
            "by_geographic_component": [
                {
                    "component_id": item["component_id"],
                    "sample_count": item["sample_count"],
                    "status": item["status"],
                    "accuracy": item["accuracy"],
                    "error_rate": item["error_rate"],
                    "mean_maximum_softmax_probability": item[
                        "mean_confidence"
                    ],
                    "mean_predictive_entropy": item[
                        "mean_predictive_entropy"
                    ],
                    "mean_normalized_entropy": item[
                        "mean_normalized_entropy"
                    ],
                }
                for item in component_metrics
            ],
        },
    }

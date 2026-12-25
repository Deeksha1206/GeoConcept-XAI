
from typing import Dict, List

import torch


SENTINEL2_BANDS = [
    "B01", "B02", "B03", "B04", "B05",
    "B06", "B07", "B08", "B8A", "B09",
    "B10", "B11", "B12",
]

CLASS_NAMES = [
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
]


def _summarize(values: torch.Tensor) -> Dict:
    """Return mean, standard deviation, minimum, and maximum."""
    values = values.float()

    if values.numel() == 0:
        return {
            "count": 0,
            "mean": None,
            "std": None,
            "min": None,
            "max": None,
        }

    return {
        "count": values.numel(),
        "mean": values.mean().item(),
        "std": values.std(unbiased=False).item(),
        "min": values.min().item(),
        "max": values.max().item(),
    }


def evaluate_spectral_ablation(
    model,
    images: torch.Tensor,
    labels: torch.Tensor,
) -> Dict:
    """
    Evaluate GeoConceptNet sensitivity to individual Sentinel-2 bands.

    Args:
        model: Trained GeoConceptNet model.
        images: Normalized input tensor (N, 13, H, W).
        labels: Ground-truth class indices (N,).

    Returns:
        Baseline metrics, per-band metrics, class-wise results,
        correctness-group results, and sample-level results.

    Scientific notes:
        - Zero masking represents the training mean in normalized
          z-score space.
        - Ablation measures model sensitivity, not unique causality.
        - Results should be evaluated on the approved split.
        - This function does not modify model parameters.
    """

    if images.ndim != 4:
        raise ValueError("Images must have shape (N, 13, H, W).")

    if images.shape[0] == 0:
        raise ValueError("Images must not be empty.")

    if images.shape[1] != len(SENTINEL2_BANDS):
        raise ValueError("Expected 13 Sentinel-2 spectral bands.")

    labels = labels.reshape(-1).long()

    if len(images) != len(labels):
        raise ValueError("Number of images and labels must match.")

    if torch.any(labels < 0) or torch.any(labels >= len(CLASS_NAMES)):
        raise ValueError("Labels must be between 0 and 9.")

    model.eval()

    with torch.no_grad():
        original_output = model(images)
        original_logits = original_output.logits

        if original_logits.ndim != 2:
            raise ValueError("Expected model logits with shape (N, 10).")

        if original_logits.shape[1] != len(CLASS_NAMES):
            raise ValueError("Expected model to output 10 classes.")

        original_probabilities = torch.softmax(
            original_logits,
            dim=1,
        )

        original_predictions = original_logits.argmax(dim=1)

        original_confidence = original_probabilities.gather(
            1,
            original_predictions.unsqueeze(1),
        ).squeeze(1)

        baseline_correct = original_predictions == labels

        baseline_accuracy = baseline_correct.float().mean().item()

        baseline_class_accuracy = {}

        for class_index, class_name in enumerate(CLASS_NAMES):
            class_mask = labels == class_index

            baseline_class_accuracy[class_name] = (
                (original_predictions[class_mask] == labels[class_mask])
                .float()
                .mean()
                .item()
                if class_mask.any()
                else None
            )

    band_results: List[Dict] = []
    sample_results: List[Dict] = []

    for band_index, band_name in enumerate(SENTINEL2_BANDS):

        ablated_images = images.clone()

        # Zero is the training mean in normalized z-score space.
        ablated_images[:, band_index, :, :] = 0.0

        with torch.no_grad():
            output = model(ablated_images)
            logits = output.logits

            probabilities = torch.softmax(logits, dim=1)

            predictions = logits.argmax(dim=1)

            # Confidence of the original predicted class,
            # even if ablation changes the predicted class.
            target_confidence = probabilities.gather(
                1,
                original_predictions.unsqueeze(1),
            ).squeeze(1)

            ablated_correct = predictions == labels

            accuracy = ablated_correct.float().mean().item()

            prediction_change = (
                predictions != original_predictions
            )

            prediction_change_rate = (
                prediction_change.float().mean().item()
            )

            confidence_drop = (
                original_confidence - target_confidence
            )

            accuracy_drop = baseline_accuracy - accuracy

            per_class_results = {}

            for class_index, class_name in enumerate(CLASS_NAMES):
                class_mask = labels == class_index

                if not class_mask.any():
                    per_class_results[class_name] = {
                        "sample_count": 0,
                        "accuracy": None,
                        "accuracy_drop": None,
                        "mean_confidence_drop": None,
                        "prediction_change_rate": None,
                    }
                    continue

                class_accuracy = (
                    ablated_correct[class_mask]
                    .float()
                    .mean()
                    .item()
                )

                class_confidence_drop = (
                    confidence_drop[class_mask]
                    .mean()
                    .item()
                )

                class_change_rate = (
                    prediction_change[class_mask]
                    .float()
                    .mean()
                    .item()
                )

                per_class_results[class_name] = {
                    "sample_count": int(class_mask.sum().item()),
                    "accuracy": class_accuracy,
                    "accuracy_drop": (
                        baseline_class_accuracy[class_name]
                        - class_accuracy
                    ),
                    "mean_confidence_drop": class_confidence_drop,
                    "prediction_change_rate": class_change_rate,
                }

            correctness_groups = {}

            for group_name, group_mask in [
                ("originally_correct", baseline_correct),
                ("originally_incorrect", ~baseline_correct),
            ]:
                group_confidence_drop = confidence_drop[group_mask]

                group_change_rate = (
                    prediction_change[group_mask]
                    .float()
                    .mean()
                    .item()
                    if group_mask.any()
                    else None
                )
                group_accuracy_drop = (
                    baseline_correct[group_mask].float().mean().item()
                    - ablated_correct[group_mask].float().mean().item()
                    if group_mask.any()
                    else None
                )

                correctness_groups[group_name] = {
                    "sample_count": int(group_mask.sum().item()),
                    "accuracy_drop": group_accuracy_drop,
                    "confidence_drop": _summarize(
                        group_confidence_drop
                    ),
                    "prediction_change_rate": group_change_rate,
                }

            band_results.append({
                "band": band_name,
                "band_index": band_index,
                "ablated_accuracy": accuracy,
                "accuracy_drop": accuracy_drop,
                "confidence_drop": _summarize(confidence_drop),
                "prediction_change_rate": prediction_change_rate,
                "per_class": per_class_results,
                "correctness_groups": correctness_groups,
            })

            for sample_index in range(len(images)):
                sample_results.append({
                    "sample_index": sample_index,
                    "true_class": int(labels[sample_index].item()),
                    "original_prediction": int(
                        original_predictions[sample_index].item()
                    ),
                    "ablated_prediction": int(
                        predictions[sample_index].item()
                    ),
                    "originally_correct": bool(
                        baseline_correct[sample_index].item()
                    ),
                    "ablated_correct": bool(
                        ablated_correct[sample_index].item()
                    ),
                    "band": band_name,
                    "confidence_drop": float(
                        confidence_drop[sample_index].item()
                    ),
                    "prediction_changed": bool(
                        prediction_change[sample_index].item()
                    ),
                })

    return {
        "sample_count": len(images),
        "class_count": len(CLASS_NAMES),
        "band_count": len(SENTINEL2_BANDS),
        "baseline_accuracy": baseline_accuracy,
        "baseline_confidence": _summarize(original_confidence),
        "baseline_class_accuracy": baseline_class_accuracy,
        "band_results": band_results,
        "sample_results": sample_results,
    }

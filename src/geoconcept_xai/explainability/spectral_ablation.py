
from typing import Dict, List

import torch


SENTINEL2_BANDS = [
    "B01", "B02", "B03", "B04", "B05",
    "B06", "B07", "B08", "B8A", "B09",
    "B10", "B11", "B12",
]


def evaluate_spectral_ablation(
    model,
    images: torch.Tensor,
    labels: torch.Tensor,
) -> Dict:
    """
    Evaluate model sensitivity by masking one spectral band at a time.

    Args:
        model: Trained GeoConceptNet model.
        images: Input tensor (N, 13, H, W).
        labels: Ground-truth labels (N,).

    Returns:
        Baseline and per-band ablation results.

    Note:
        Inputs are assumed to be normalized using the existing
        preprocessing pipeline. A zero-valued band represents
        the training mean in normalized z-score space.
    """

    if images.ndim != 4:
        raise ValueError(
            "Images must have shape (N, C, H, W)."
        )

    if images.shape[1] != len(SENTINEL2_BANDS):
        raise ValueError(
            "Expected 13 Sentinel-2 spectral bands."
        )

    if labels.ndim != 1:
        labels = labels.reshape(-1)

    if len(images) != len(labels):
        raise ValueError(
            "Number of images and labels must match."
        )

    model.eval()

    with torch.no_grad():
        original_output = model(images)
        original_logits = original_output.logits

        original_probabilities = torch.softmax(
            original_logits,
            dim=1,
        )

        original_predictions = original_logits.argmax(
            dim=1
        )

        original_confidence = original_probabilities.gather(
            1,
            original_predictions.unsqueeze(1),
        ).squeeze(1)

        baseline_accuracy = (
            original_predictions == labels
        ).float().mean().item()

    band_results: List[Dict] = []

    for band_index, band_name in enumerate(
        SENTINEL2_BANDS
    ):

        ablated_images = images.clone()

        # Mask the selected normalized band with zero.
        ablated_images[:, band_index, :, :] = 0.0

        with torch.no_grad():
            output = model(ablated_images)
            logits = output.logits

            probabilities = torch.softmax(
                logits,
                dim=1,
            )

            predictions = logits.argmax(dim=1)

            # Confidence of original predicted class.
            target_confidence = probabilities.gather(
                1,
                original_predictions.unsqueeze(1),
            ).squeeze(1)

            accuracy = (
                predictions == labels
            ).float().mean().item()

            prediction_change_rate = (
                predictions != original_predictions
            ).float().mean().item()

            confidence_drop = (
                original_confidence - target_confidence
            ).mean().item()

            accuracy_drop = (
                baseline_accuracy - accuracy
            )

        band_results.append({
            "band": band_name,
            "band_index": band_index,
            "ablated_accuracy": accuracy,
            "accuracy_drop": accuracy_drop,
            "mean_original_class_confidence": (
                target_confidence.mean().item()
            ),
            "mean_confidence_drop": confidence_drop,
            "prediction_change_rate": (
                prediction_change_rate
            ),
        })

    return {
        "baseline_accuracy": baseline_accuracy,
        "baseline_confidence": (
            original_confidence.mean().item()
        ),
        "band_results": band_results,
    }

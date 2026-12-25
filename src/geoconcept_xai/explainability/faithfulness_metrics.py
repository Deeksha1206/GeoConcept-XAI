
from typing import Dict, Optional

import numpy as np
import torch


def _get_logits(model, inputs: torch.Tensor) -> torch.Tensor:
    """Return class logits from GeoConceptNet."""
    output = model(inputs)

    if hasattr(output, "logits"):
        return output.logits

    if isinstance(output, dict) and "logits" in output:
        return output["logits"]

    raise TypeError("Model output must contain logits.")


def _get_target_class(
    model,
    image: torch.Tensor,
    class_idx: Optional[int] = None,
) -> int:
    """Use predicted class unless a target class is provided."""
    if class_idx is not None:
        return int(class_idx)

    with torch.no_grad():
        logits = _get_logits(model, image)

    return int(logits.argmax(dim=1).item())


def _get_confidence(
    model,
    image: torch.Tensor,
    class_idx: int,
) -> float:
    """Get target-class softmax confidence."""
    with torch.no_grad():
        logits = _get_logits(model, image)
        probabilities = torch.softmax(logits, dim=1)

    return float(probabilities[0, class_idx].item())


def _spatial_importance(attributions: torch.Tensor) -> torch.Tensor:
    """
    Convert attribution maps to a spatial importance map.

    Input:
        (1, C, H, W) or (C, H, W) or (H, W)

    Output:
        (H, W)
    """
    if attributions.ndim == 4:
        attributions = attributions[0]

    if attributions.ndim == 3:
        return attributions.abs().mean(dim=0)

    if attributions.ndim == 2:
        return attributions.abs()

    raise ValueError(
        "Attributions must have shape (1,C,H,W), (C,H,W), or (H,W)."
    )


def evaluate_deletion_insertion(
    model,
    image: torch.Tensor,
    attributions: torch.Tensor,
    class_idx: Optional[int] = None,
    baseline: Optional[torch.Tensor] = None,
    steps: int = 20,
) -> Dict:
    """
    Evaluate deletion and insertion faithfulness.

    Args:
        model: Trained GeoConceptNet model.
        image: Input image with shape (1, 13, 64, 64).
        attributions: Attribution tensor matching image dimensions.
        class_idx: Target class; defaults to predicted class.
        baseline: Replacement image; defaults to zero baseline.
        steps: Number of progressive perturbation steps.

    Returns:
        Dictionary containing confidence curves and AUC scores.
    """
    if image.ndim != 4 or image.shape[0] != 1:
        raise ValueError("Image must have shape (1, C, H, W).")

    if image.shape[1] != 13:
        raise ValueError("GeoConceptNet faithfulness requires all 13 bands.")

    if steps < 1:
        raise ValueError("steps must be at least 1.")

    model.eval()

    if baseline is None:
        baseline = torch.zeros_like(image)

    if baseline.shape != image.shape:
        raise ValueError("Baseline shape must match image shape.")

    class_idx = _get_target_class(model, image, class_idx)

    importance = _spatial_importance(attributions)

    if importance.shape != image.shape[-2:]:
        raise ValueError("Attribution spatial dimensions must match image.")

    importance = importance.to(image.device)

    height, width = importance.shape
    total_pixels = height * width

    ranking = torch.argsort(
        importance.reshape(-1),
        descending=True,
    )

    deletion_curve = []
    insertion_curve = []

    deletion_image = image.clone()
    insertion_image = baseline.clone()

    deletion_curve.append(
        _get_confidence(model, deletion_image, class_idx)
    )

    insertion_curve.append(
        _get_confidence(model, insertion_image, class_idx)
    )

    for step in range(1, steps + 1):
        pixels_to_change = int(
            round(total_pixels * step / steps)
        )

        selected = ranking[:pixels_to_change]

        mask = torch.zeros(
            total_pixels,
            dtype=torch.bool,
            device=image.device,
        )

        mask[selected] = True
        mask = mask.reshape(height, width)

        mask = mask.unsqueeze(0).unsqueeze(0)

        # Apply same spatial mask to all 13 spectral bands.
        deletion_image = torch.where(
            mask,
            baseline,
            image,
        )

        insertion_image = torch.where(
            mask,
            image,
            baseline,
        )

        deletion_curve.append(
            _get_confidence(
                model,
                deletion_image,
                class_idx,
            )
        )

        insertion_curve.append(
            _get_confidence(
                model,
                insertion_image,
                class_idx,
            )
        )

    deletion_auc = float(
        np.trapezoid(deletion_curve)
        / steps
    )

    insertion_auc = float(
        np.trapezoid(insertion_curve)
        / steps
    )

    return {
        "class_idx": class_idx,
        "deletion_curve": deletion_curve,
        "insertion_curve": insertion_curve,
        "deletion_auc": deletion_auc,
        "insertion_auc": insertion_auc,
        "initial_confidence": deletion_curve[0],
        "final_deletion_confidence": deletion_curve[-1],
        "final_insertion_confidence": insertion_curve[-1],
    }

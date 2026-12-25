
from typing import Dict, Optional

import torch
import torch.nn.functional as F


def normalize_attribution(attributions: torch.Tensor) -> torch.Tensor:
    """Normalize absolute attribution values to [0, 1]."""

    attr = attributions.detach().abs()

    minimum = attr.min()
    maximum = attr.max()

    if (maximum - minimum).item() < 1e-12:
        return torch.zeros_like(attr)

    return (attr - minimum) / (maximum - minimum)


def explanation_similarity(
    original_attributions: torch.Tensor,
    perturbed_attributions: torch.Tensor,
) -> Dict[str, float]:
    """
    Compare original and perturbed attribution maps.

    Returns cosine similarity and normalized attribution difference.
    """

    original = normalize_attribution(
        original_attributions
    )

    perturbed = normalize_attribution(
        perturbed_attributions
    )

    if original.shape != perturbed.shape:
        raise ValueError(
            "Attribution maps must have matching shapes."
        )

    original_flat = original.reshape(-1)
    perturbed_flat = perturbed.reshape(-1)

    cosine = F.cosine_similarity(
        original_flat.unsqueeze(0),
        perturbed_flat.unsqueeze(0),
        dim=1,
        eps=1e-8,
    )

    difference = torch.mean(
        torch.abs(original_flat - perturbed_flat)
    )

    return {
        "cosine_similarity": float(cosine.item()),
        "attribution_difference": float(
            difference.item()
        ),
    }


def evaluate_perturbation_sensitivity(
    model,
    image: torch.Tensor,
    explainer,
    class_idx: Optional[int] = None,
    noise_std: float = 0.01,
    n_steps: int = 50,
) -> Dict:
    """
    Evaluate explanation stability under small Gaussian perturbations.

    Args:
        model: Trained GeoConceptNet model.
        image: Input tensor shaped (1, C, H, W).
        explainer: GeoConceptIntegratedGradients instance.
        class_idx: Target class. Defaults to original prediction.
        noise_std: Standard deviation of added Gaussian noise.
        n_steps: Integrated Gradients steps.

    Returns:
        Stability metrics and prediction consistency.
    """

    if image.ndim != 4 or image.shape[0] != 1:
        raise ValueError(
            "Image must have shape (1, C, H, W)."
        )

    if noise_std < 0:
        raise ValueError(
            "noise_std cannot be negative."
        )

    model.eval()

    with torch.no_grad():
        original_logits = model(image).logits

    original_prediction = int(
        original_logits.argmax(dim=1).item()
    )

    if class_idx is None:
        class_idx = original_prediction

    original_attr, _, original_delta = explainer.generate(
        image,
        class_idx=class_idx,
        n_steps=n_steps,
    )

    noise = torch.randn_like(image) * noise_std

    perturbed_image = image + noise

    with torch.no_grad():
        perturbed_logits = model(perturbed_image).logits

    perturbed_prediction = int(
        perturbed_logits.argmax(dim=1).item()
    )

    perturbed_attr, _, perturbed_delta = explainer.generate(
        perturbed_image,
        class_idx=class_idx,
        n_steps=n_steps,
    )

    similarity = explanation_similarity(
        original_attr,
        perturbed_attr,
    )

    prediction_consistent = (
        original_prediction == perturbed_prediction
    )

    return {
        "original_prediction": original_prediction,
        "perturbed_prediction": perturbed_prediction,
        "prediction_consistent": prediction_consistent,
        "cosine_similarity": similarity[
            "cosine_similarity"
        ],
        "attribution_difference": similarity[
            "attribution_difference"
        ],
        "original_ig_delta": float(
            original_delta.reshape(-1)[0].item()
        ),
        "perturbed_ig_delta": float(
            perturbed_delta.reshape(-1)[0].item()
        ),
        "noise_std": noise_std,
    }

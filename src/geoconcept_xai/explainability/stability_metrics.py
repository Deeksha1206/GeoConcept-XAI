
from typing import Dict, Optional

import torch
import torch.nn.functional as F


def normalize_attribution(attributions: torch.Tensor) -> torch.Tensor:
    """
    Normalize absolute attribution values to [0, 1].

    A constant attribution map returns zeros to avoid division by zero.
    """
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

    Metrics:
        cosine_similarity: Similarity between normalized maps.
        attribution_difference: Mean absolute difference.
    """
    if original_attributions.shape != perturbed_attributions.shape:
        raise ValueError(
            "Attribution maps must have matching shapes."
        )

    original = normalize_attribution(
        original_attributions
    )

    perturbed = normalize_attribution(
        perturbed_attributions
    )

    original_flat = original.reshape(-1)
    perturbed_flat = perturbed.reshape(-1)

    if not torch.count_nonzero(original_flat) and not torch.count_nonzero(
        perturbed_flat
    ):
        cosine_similarity = 1.0
    else:
        cosine = F.cosine_similarity(
            original_flat.unsqueeze(0),
            perturbed_flat.unsqueeze(0),
            dim=1,
            eps=1e-8,
        )
        cosine_similarity = float(cosine.item())

    difference = torch.mean(
        torch.abs(original_flat - perturbed_flat)
    )

    return {
        "cosine_similarity": cosine_similarity,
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
    n_perturbations: int = 20,
    seed: int = 2026,
    label: Optional[int] = None,
) -> Dict:
    """
    Evaluate explanation stability under repeated Gaussian perturbations.

    Args:
        model: Trained GeoConceptNet model.
        image: Normalized input tensor shaped (1, 13, H, W).
        explainer: GeoConceptIntegratedGradients instance.
        class_idx: Fixed explanation target class (0-9).
                    Defaults to original predicted class.
        noise_std: Gaussian noise standard deviation in normalized space.
        n_steps: Integrated Gradients steps.
        n_perturbations: Number of noisy input samples.
        seed: Random seed for reproducibility.
        label: Optional ground-truth class for correctness reporting.

    Returns:
        Dictionary containing experiment configuration,
        individual perturbation results, and summary metrics.

    Notes:
        - All 13 normalized Sentinel-2 bands are retained.
        - The same target class is used for all explanations.
        - Prediction consistency is measured separately.
        - Gaussian noise is applied in normalized input space.
        - Stability is evaluated for one original sample at a time.
    """

    if not isinstance(image, torch.Tensor):
        raise TypeError(
            "image must be a torch.Tensor."
        )

    if image.ndim != 4 or image.shape[0] != 1:
        raise ValueError(
            "Image must have shape (1, 13, H, W)."
        )

    if image.shape[1] != 13:
        raise ValueError(
            "Expected all 13 Sentinel-2 bands."
        )

    if noise_std < 0:
        raise ValueError(
            "noise_std cannot be negative."
        )

    if n_perturbations < 1:
        raise ValueError(
            "n_perturbations must be at least 1."
        )

    if n_steps < 1:
        raise ValueError(
            "n_steps must be at least 1."
        )

    model.eval()

    with torch.no_grad():
        original_logits = model(image).logits

    original_prediction = int(
        original_logits.argmax(dim=1).item()
    )

    if class_idx is None:
        class_idx = original_prediction

    if not isinstance(class_idx, int) or not 0 <= class_idx < 10:
        raise ValueError(
            "class_idx must be an integer between 0 and 9."
        )

    original_attr, _, original_delta = explainer.generate(
        image,
        class_idx=class_idx,
        n_steps=n_steps,
    )

    generator = torch.Generator(
        device=image.device
    )
    generator.manual_seed(seed)

    perturbation_results = []

    for perturbation_index in range(n_perturbations):

        noise = torch.randn(
            image.shape,
            dtype=image.dtype,
            device=image.device,
            generator=generator,
        ) * noise_std

        perturbed_image = image + noise

        with torch.no_grad():
            perturbed_logits = model(
                perturbed_image
            ).logits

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

        perturbation_results.append({
            "perturbation_index": perturbation_index,
            "original_prediction": original_prediction,
            "perturbed_prediction": perturbed_prediction,
            "prediction_consistent": (
                original_prediction == perturbed_prediction
            ),
            "target_class": class_idx,
            "cosine_similarity": similarity[
                "cosine_similarity"
            ],
            "attribution_difference": similarity[
                "attribution_difference"
            ],
            "perturbed_ig_delta": float(
                perturbed_delta.reshape(-1)[0].item()
            ),
        })

    cosine_values = torch.tensor([
        item["cosine_similarity"]
        for item in perturbation_results
    ])

    difference_values = torch.tensor([
        item["attribution_difference"]
        for item in perturbation_results
    ])

    consistency_values = torch.tensor([
        item["prediction_consistent"]
        for item in perturbation_results
    ], dtype=torch.float32)

    result = {
        "sample_count": 1,
        "perturbation_count": n_perturbations,
        "noise_std": noise_std,
        "seed": seed,
        "ig_steps": n_steps,
        "target_class": class_idx,
        "original_prediction": original_prediction,
        "original_ig_delta": float(
            original_delta.reshape(-1)[0].item()
        ),
        "prediction_consistency_rate": (
            consistency_values.mean().item()
        ),
        "cosine_similarity_mean": (
            cosine_values.mean().item()
        ),
        "cosine_similarity_std": (
            cosine_values.std(unbiased=False).item()
        ),
        "attribution_difference_mean": (
            difference_values.mean().item()
        ),
        "attribution_difference_std": (
            difference_values.std(unbiased=False).item()
        ),
        "perturbations": perturbation_results,
    }

    if label is not None:
        result["true_label"] = int(label)
        result["originally_correct"] = (
            original_prediction == int(label)
        )

    return result

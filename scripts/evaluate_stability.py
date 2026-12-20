
import csv
from pathlib import Path

import torch

from geoconcept_xai.models.geoconceptnet import (
    load_geoconceptnet_checkpoint,
)
from geoconcept_xai.explainability.data_loader import (
    load_xai_batches,
)
from geoconcept_xai.explainability.integrated_gradients import (
    GeoConceptIntegratedGradients,
)
from geoconcept_xai.explainability.stability_metrics import (
    evaluate_perturbation_sensitivity,
)


CHECKPOINT_PATH = (
    r"C:\Users\Meghana SH\Downloads\GeoConceptNet_Release"
    r"\GeoConceptNet_Release\best_checkpoint.pt"
)

OUTPUT_PATH = Path(
    "reports/explainability/stability_evaluation.csv"
)

NUM_IMAGES = 5
IG_STEPS = 30
NOISE_STD = 0.01


def extract_batch(batch):
    if isinstance(batch, dict):
        images = batch.get("images", batch.get("image"))
        labels = batch.get("labels", batch.get("label"))
    else:
        images = batch[0]
        labels = batch[1]

    return images, labels


def main():
    print("Loading GeoConceptNet checkpoint...")

    model, checkpoint = load_geoconceptnet_checkpoint(
        CHECKPOINT_PATH
    )

    model.eval()

    device = next(model.parameters()).device

    print("Loading validation samples...")

    loader = load_xai_batches(
        split_name="validation",
        batch_size=1,
    )

    explainer = GeoConceptIntegratedGradients(model)

    results = []

    print("Evaluating explanation stability...")

    for image_index, batch in enumerate(loader):

        if image_index >= NUM_IMAGES:
            break

        images, labels = extract_batch(batch)

        images = torch.as_tensor(
            images,
            dtype=torch.float32,
            device=device,
        )

        labels = torch.as_tensor(
            labels,
            dtype=torch.long,
            device=device,
        )

        if images.ndim == 3:
            images = images.unsqueeze(0)

        if labels.ndim == 0:
            labels = labels.unsqueeze(0)

        image = images[:1]

        true_class = int(labels[0].item())

        metrics = evaluate_perturbation_sensitivity(
            model=model,
            image=image,
            explainer=explainer,
            noise_std=NOISE_STD,
            n_steps=IG_STEPS,
        )

        results.append({
            "image_index": image_index + 1,
            "true_class": true_class,
            "original_prediction": metrics[
                "original_prediction"
            ],
            "perturbed_prediction": metrics[
                "perturbed_prediction"
            ],
            "prediction_consistent": metrics[
                "prediction_consistent"
            ],
            "cosine_similarity": metrics[
                "cosine_similarity"
            ],
            "attribution_difference": metrics[
                "attribution_difference"
            ],
            "original_ig_delta": metrics[
                "original_ig_delta"
            ],
            "perturbed_ig_delta": metrics[
                "perturbed_ig_delta"
            ],
            "noise_std": metrics["noise_std"],
        })

        print(
            f"Image {image_index + 1}: "
            f"True={true_class}, "
            f"Original={metrics['original_prediction']}, "
            f"Perturbed={metrics['perturbed_prediction']}, "
            f"Similarity={metrics['cosine_similarity']:.4f}, "
            f"Difference={metrics['attribution_difference']:.4f}"
        )

    if not results:
        raise RuntimeError(
            "No validation images were evaluated."
        )

    OUTPUT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with OUTPUT_PATH.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=results[0].keys(),
        )

        writer.writeheader()
        writer.writerows(results)

    mean_similarity = sum(
        row["cosine_similarity"]
        for row in results
    ) / len(results)

    mean_difference = sum(
        row["attribution_difference"]
        for row in results
    ) / len(results)

    prediction_consistency = sum(
        row["prediction_consistent"]
        for row in results
    ) / len(results)

    print("\nStability Evaluation Summary")
    print("---------------------------")
    print(f"Images Evaluated: {len(results)}")
    print(f"Mean Cosine Similarity: {mean_similarity:.4f}")
    print(f"Mean Attribution Difference: {mean_difference:.4f}")
    print(f"Prediction Consistency: {prediction_consistency:.2%}")

    print(f"\nSaved results to: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()

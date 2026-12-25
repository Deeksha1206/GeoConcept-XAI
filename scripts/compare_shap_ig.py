
from pathlib import Path
import csv

import torch
import numpy as np

from geoconcept_xai.models.geoconceptnet import (
    load_geoconceptnet_checkpoint
)

from geoconcept_xai.explainability.data_loader import (
    load_xai_batches
)

from geoconcept_xai.explainability.shap_explainer import (
    GeoConceptSHAP
)

from geoconcept_xai.explainability.integrated_gradients import (
    GeoConceptIntegratedGradients
)


CHECKPOINT_PATH = (
    r"C:\Users\Meghana SH\Downloads\GeoConceptNet_Release"
    r"\GeoConceptNet_Release\best_checkpoint.pt"
)

OUTPUT_DIR = Path("reports/explainability")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

BAND_NAMES = [
    "B01", "B02", "B03", "B04", "B05",
    "B06", "B07", "B08", "B8A", "B09",
    "B10", "B11", "B12"
]

NUM_IMAGES = 5
BACKGROUND_SAMPLES = 4


def extract_image_and_label(batch):

    if isinstance(batch, dict):
        images = batch.get("images", batch.get("image"))
        labels = batch.get("labels", batch.get("label"))

        if images is None or labels is None:
            raise ValueError(
                f"Unexpected batch dictionary keys: {batch.keys()}"
            )

        return images, labels

    if isinstance(batch, (tuple, list)) and len(batch) >= 2:
        return batch[0], batch[1]

    raise ValueError(
        f"Unsupported batch structure: {type(batch)}"
    )


def rank_values(values):
    """
    Convert values into ascending ranks.
    """

    values = np.asarray(values)

    order = np.argsort(values)

    ranks = np.empty_like(order, dtype=np.float64)

    ranks[order] = np.arange(len(values), dtype=np.float64)

    return ranks


def spearman_correlation(values1, values2):
    """
    Calculate Spearman rank correlation between two band rankings.
    """

    ranks1 = rank_values(values1)
    ranks2 = rank_values(values2)

    correlation = np.corrcoef(ranks1, ranks2)[0, 1]

    return float(correlation)


def main():

    print("Loading GeoConceptNet checkpoint...")

    model, _ = load_geoconceptnet_checkpoint(
        CHECKPOINT_PATH
    )

    model.eval()

    device = next(model.parameters()).device

    print("Loading validation samples...")

    samples = []

    for batch in load_xai_batches(
        split_name="validation",
        batch_size=1
    ):

        images, labels = extract_image_and_label(batch)

        images = torch.as_tensor(
            images,
            dtype=torch.float32
        )

        labels = torch.as_tensor(labels)

        if images.ndim == 3:
            images = images.unsqueeze(0)

        samples.append((images, labels))

        if len(samples) >= NUM_IMAGES + BACKGROUND_SAMPLES:
            break

    if len(samples) <= BACKGROUND_SAMPLES:
        raise RuntimeError(
            "Not enough validation samples."
        )

    background_tensor = torch.cat(
        [sample[0] for sample in samples[:BACKGROUND_SAMPLES]],
        dim=0
    ).to(device)

    shap_explainer = GeoConceptSHAP(
        model,
        background_samples=BACKGROUND_SAMPLES
    )

    ig_explainer = GeoConceptIntegratedGradients(
        model
    )

    shap_scores_all = []
    ig_scores_all = []

    print("Comparing SHAP and Integrated Gradients...")

    for index in range(
        BACKGROUND_SAMPLES,
        len(samples)
    ):

        input_tensor, label = samples[index]

        input_tensor = input_tensor.to(device)

        with torch.no_grad():
            prediction = model(input_tensor).logits.argmax(
                dim=1
            ).item()

        shap_values, class_idx = shap_explainer.generate(
            input_tensor,
            background_tensor,
            class_idx=prediction
        )

        shap_scores = shap_explainer.band_importance(
            shap_values
        )

        ig_attributions, ig_class, convergence_delta = (
            ig_explainer.generate(
                input_tensor,
                class_idx=prediction,
                n_steps=100
            )
        )

        ig_scores = torch.mean(
            torch.abs(ig_attributions),
            dim=(0, 2, 3)
        ).cpu().numpy()

        shap_scores_all.append(shap_scores)
        ig_scores_all.append(ig_scores)

        correlation = spearman_correlation(
            shap_scores,
            ig_scores
        )

        print(
            f"Image {index - BACKGROUND_SAMPLES + 1}: "
            f"True={label.item()}, Predicted={prediction}, "
            f"SHAP-IG Rank Correlation={correlation:.4f}, "
            f"IG Delta={convergence_delta.item():.6f}"
        )

    mean_shap = np.mean(
        shap_scores_all,
        axis=0
    )

    mean_ig = np.mean(
        ig_scores_all,
        axis=0
    )

    overall_correlation = spearman_correlation(
        mean_shap,
        mean_ig
    )

    print("\nAverage Band Importance Comparison:")

    for band, shap_score, ig_score in zip(
        BAND_NAMES,
        mean_shap,
        mean_ig
    ):
        print(
            f"{band}: SHAP={shap_score:.8f}, "
            f"IG={ig_score:.8f}"
        )

    print(
        "\nOverall SHAP-IG Rank Correlation:",
        round(overall_correlation, 4)
    )

    output_file = (
        OUTPUT_DIR / "shap_ig_band_comparison.csv"
    )

    with open(
        output_file,
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.writer(file)

        writer.writerow([
            "Band",
            "Mean_SHAP_Importance",
            "Mean_IG_Importance"
        ])

        for band, shap_score, ig_score in zip(
            BAND_NAMES,
            mean_shap,
            mean_ig
        ):
            writer.writerow([
                band,
                float(shap_score),
                float(ig_score)
            ])

    print("\nSaved comparison to:", output_file)


if __name__ == "__main__":
    main()

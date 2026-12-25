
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

NUM_IMAGES = 10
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

    explainer = GeoConceptSHAP(
        model,
        background_samples=BACKGROUND_SAMPLES
    )

    all_band_scores = []

    print("Generating SHAP explanations...")

    for index in range(
        BACKGROUND_SAMPLES,
        len(samples)
    ):

        input_tensor, label = samples[index]

        input_tensor = input_tensor.to(device)

        shap_values, class_idx = explainer.generate(
            input_tensor,
            background_tensor
        )

        band_scores = explainer.band_importance(
            shap_values
        )

        all_band_scores.append(band_scores)

        print(
            f"Image {index - BACKGROUND_SAMPLES + 1}: "
            f"True={label.item()}, Predicted={class_idx}"
        )

    all_band_scores = np.asarray(all_band_scores)

    mean_scores = np.mean(
        all_band_scores,
        axis=0
    )

    std_scores = np.std(
        all_band_scores,
        axis=0
    )

    print("\nAverage SHAP Band Importance:")

    for band, mean, std in zip(
        BAND_NAMES,
        mean_scores,
        std_scores
    ):
        print(
            f"{band}: Mean={mean:.8f}, Std={std:.8f}"
        )

    output_file = (
        OUTPUT_DIR / "shap_validation_band_importance.csv"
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
            "Std_SHAP_Importance"
        ])

        for band, mean, std in zip(
            BAND_NAMES,
            mean_scores,
            std_scores
        ):
            writer.writerow([
                band,
                float(mean),
                float(std)
            ])

    print("\nAnalyzed images:", len(all_band_scores))
    print("Saved results to:", output_file)


if __name__ == "__main__":
    main()


from pathlib import Path

import torch
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from geoconcept_xai.models.geoconceptnet import (
    load_geoconceptnet_checkpoint,
)
from geoconcept_xai.explainability.data_loader import load_xai_batches
from geoconcept_xai.explainability.gradcam import GeoConceptGradCAM


CHECKPOINT_PATH = Path(
    r"C:\Users\Meghana SH\Downloads\GeoConceptNet_Release"
    r"\GeoConceptNet_Release\best_checkpoint.pt"
)

OUTPUT_DIR = Path("reports/gradcam")
OUTPUT_IMAGE = OUTPUT_DIR / "correct_vs_incorrect_validation.png"
OUTPUT_CSV = OUTPUT_DIR / "correct_vs_incorrect_validation.csv"


def make_rgb(image):
    rgb = image[[3, 2, 1]].transpose(1, 2, 0).copy()

    for channel in range(3):
        low = np.percentile(rgb[:, :, channel], 2)
        high = np.percentile(rgb[:, :, channel], 98)

        rgb[:, :, channel] = np.clip(
            (rgb[:, :, channel] - low) / (high - low + 1e-8),
            0,
            1,
        )

    return rgb


def main():
    print("Loading trained GeoConceptNet checkpoint...")

    model, checkpoint = load_geoconceptnet_checkpoint(
        CHECKPOINT_PATH
    )

    class_names = checkpoint["metadata"]["class_names"]

    model.eval()
    gradcam = GeoConceptGradCAM(model)

    correct_sample = None
    incorrect_sample = None

    sample_count = 0

    try:
        print("Searching validation split...")

        for images, labels, paths in load_xai_batches(
            split_name="validation",
            batch_size=1,
        ):
            input_tensor = torch.from_numpy(images).float()
            true_class = int(labels[0])

            with torch.no_grad():
                output = model(input_tensor)
                predicted_class = int(
                    output.logits.argmax(dim=1).item()
                )

            sample_count += 1

            if predicted_class == true_class and correct_sample is None:
                print("Found correctly classified sample")

                correct_sample = {
                    "image": images[0].copy(),
                    "label": true_class,
                    "prediction": predicted_class,
                    "path": str(paths[0]),
                }

            elif predicted_class != true_class and incorrect_sample is None:
                print("Found incorrectly classified sample")

                incorrect_sample = {
                    "image": images[0].copy(),
                    "label": true_class,
                    "prediction": predicted_class,
                    "path": str(paths[0]),
                }

            if correct_sample is not None and incorrect_sample is not None:
                break

    finally:
        gradcam.remove_hooks()

    print("Validation samples checked:", sample_count)

    if correct_sample is None:
        print("No correct prediction found.")
        return

    if incorrect_sample is None:
        print("No incorrect prediction found in scanned validation data.")
        return

    # Generate Grad-CAM maps with a fresh hook instance
    gradcam = GeoConceptGradCAM(model)

    try:
        correct_tensor = torch.from_numpy(
            correct_sample["image"][None, ...]
        ).float()

        incorrect_tensor = torch.from_numpy(
            incorrect_sample["image"][None, ...]
        ).float()

        correct_heatmap, _ = gradcam.generate(
            correct_tensor,
            class_idx=correct_sample["prediction"],
        )

        incorrect_heatmap, _ = gradcam.generate(
            incorrect_tensor,
            class_idx=incorrect_sample["prediction"],
        )

    finally:
        gradcam.remove_hooks()

    correct_heatmap = correct_heatmap[0, 0].cpu().numpy()
    incorrect_heatmap = incorrect_heatmap[0, 0].cpu().numpy()

    correct_rgb = make_rgb(correct_sample["image"])
    incorrect_rgb = make_rgb(incorrect_sample["image"])

    fig, axes = plt.subplots(2, 2, figsize=(12, 10))

    axes[0, 0].imshow(correct_rgb)
    axes[0, 0].set_title(
        f"Correct Prediction\nTrue: "
        f"{class_names[correct_sample['label']]}"
    )

    axes[0, 1].imshow(correct_rgb)
    axes[0, 1].imshow(correct_heatmap, cmap="jet", alpha=0.45)
    axes[0, 1].set_title(
        f"Grad-CAM\nPredicted: "
        f"{class_names[correct_sample['prediction']]}"
    )

    axes[1, 0].imshow(incorrect_rgb)
    axes[1, 0].set_title(
        f"Incorrect Prediction\nTrue: "
        f"{class_names[incorrect_sample['label']]}"
    )

    axes[1, 1].imshow(incorrect_rgb)
    axes[1, 1].imshow(incorrect_heatmap, cmap="jet", alpha=0.45)
    axes[1, 1].set_title(
        f"Grad-CAM\nPredicted: "
        f"{class_names[incorrect_sample['prediction']]}"
    )

    for ax in axes.flat:
        ax.axis("off")

    plt.tight_layout()

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    plt.savefig(OUTPUT_IMAGE, dpi=300, bbox_inches="tight")
    plt.close()

    records = []

    for sample_type, sample in [
        ("correct", correct_sample),
        ("incorrect", incorrect_sample),
    ]:
        records.append({
            "sample_type": sample_type,
            "image_path": sample["path"],
            "true_class": class_names[sample["label"]],
            "predicted_class": class_names[sample["prediction"]],
            "true_class_index": sample["label"],
            "predicted_class_index": sample["prediction"],
        })

    pd.DataFrame(records).to_csv(OUTPUT_CSV, index=False)

    print("\nGRAD-CAM COMPARISON COMPLETE")
    print("Correct sample:", correct_sample["path"])
    print("True:", class_names[correct_sample["label"]])
    print("Predicted:", class_names[correct_sample["prediction"]])

    print("\nIncorrect sample:", incorrect_sample["path"])
    print("True:", class_names[incorrect_sample["label"]])
    print("Predicted:", class_names[incorrect_sample["prediction"]])

    print("\nSaved visualization:", OUTPUT_IMAGE)
    print("Saved sample details:", OUTPUT_CSV)


if __name__ == "__main__":
    main()

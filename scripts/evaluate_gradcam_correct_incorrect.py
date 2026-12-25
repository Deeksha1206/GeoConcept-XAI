
import os
import argparse
from pathlib import Path

import torch
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from geoconcept_xai.checkpoint_utils import sha256_file
from geoconcept_xai.models.geoconceptnet import (
    load_geoconceptnet_checkpoint,
)
from geoconcept_xai.explainability.data_loader import (
    load_xai_batches,
)
from geoconcept_xai.explainability.gradcam import (
    GeoConceptGradCAM,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DEFAULT_CHECKPOINT = (
    PROJECT_ROOT / "checkpoints" / "best_checkpoint.pt"
)


def make_rgb(image):
    # Sentinel-2 visible bands: R=B04, G=B03, B=B02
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
    parser = argparse.ArgumentParser(
        description="Compare Grad-CAM for correct and incorrect validation predictions."
    )

    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=Path(
            os.environ.get(
                "GEOCONCEPTNET_CHECKPOINT",
                str(DEFAULT_CHECKPOINT),
            )
        ),
    )

    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PROJECT_ROOT / "reports" / "gradcam",
    )

    parser.add_argument(
        "--max-samples",
        type=int,
        default=1000,
        help="Maximum validation samples to scan for correct and incorrect examples.",
    )

    args = parser.parse_args()

    if not args.checkpoint.exists():
        raise FileNotFoundError(
            f"Checkpoint not found: {args.checkpoint}"
        )

    if args.max_samples < 1:
        raise ValueError("max-samples must be positive.")

    checkpoint_sha256 = sha256_file(args.checkpoint)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    output_image = (
        args.output_dir / "correct_vs_incorrect_validation.png"
    )

    output_csv = (
        args.output_dir / "correct_vs_incorrect_validation.csv"
    )

    print("Loading trained GeoConceptNet checkpoint...")

    model, checkpoint = load_geoconceptnet_checkpoint(
        str(args.checkpoint)
    )

    class_names = checkpoint["metadata"]["class_names"]

    model.eval()

    correct_sample = None
    incorrect_sample = None
    sample_count = 0

    print("Searching validation split...")

    for images, labels, paths in load_xai_batches(
        split_name="validation",
        batch_size=1,
    ):
        if sample_count >= args.max_samples:
            break

        input_tensor = torch.as_tensor(
            images,
            dtype=torch.float32,
        )

        true_class = int(labels[0])

        with torch.no_grad():
            output = model(input_tensor)
            predicted_class = int(
                output.logits.argmax(dim=1).item()
            )

        sample_count += 1

        sample = {
            "image": images[0].copy(),
            "label": true_class,
            "prediction": predicted_class,
            "path": str(paths[0]),
        }

        if predicted_class == true_class and correct_sample is None:
            print("Found correctly classified sample.")
            correct_sample = sample

        elif predicted_class != true_class and incorrect_sample is None:
            print("Found incorrectly classified sample.")
            incorrect_sample = sample

        if correct_sample is not None and incorrect_sample is not None:
            break

    print("Validation samples checked:", sample_count)

    if correct_sample is None or incorrect_sample is None:
        raise RuntimeError(
            "Could not find both correct and incorrect predictions "
            f"within {args.max_samples} validation samples."
        )

    gradcam = GeoConceptGradCAM(model)

    try:
        correct_tensor = torch.as_tensor(
            correct_sample["image"][None, ...],
            dtype=torch.float32,
        )

        incorrect_tensor = torch.as_tensor(
            incorrect_sample["image"][None, ...],
            dtype=torch.float32,
        )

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

    correct_heatmap = correct_heatmap[0, 0].detach().cpu().numpy()
    incorrect_heatmap = incorrect_heatmap[0, 0].detach().cpu().numpy()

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
    plt.savefig(output_image, dpi=300, bbox_inches="tight")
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
            "checkpoint": args.checkpoint.name,
            "checkpoint_sha256": checkpoint_sha256,
            "split": "validation",
            "samples_scanned": sample_count,
        })

    pd.DataFrame(records).to_csv(output_csv, index=False)

    print("\nGRAD-CAM COMPARISON COMPLETE")
    print("Correct sample:", correct_sample["path"])
    print("Incorrect sample:", incorrect_sample["path"])
    print("Checkpoint:", args.checkpoint)
    print("Saved visualization:", output_image)
    print("Saved sample details:", output_csv)


if __name__ == "__main__":
    main()

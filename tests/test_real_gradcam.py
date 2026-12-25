import argparse
import os
from pathlib import Path

import torch
import matplotlib.pyplot as plt
import numpy as np

from geoconcept_xai.models.geoconceptnet import (
    load_geoconceptnet_checkpoint,
)
from geoconcept_xai.explainability.data_loader import load_xai_batches
from geoconcept_xai.explainability.gradcam import GeoConceptGradCAM


ROOT = Path(__file__).resolve().parents[1]


def parse_args():
    parser = argparse.ArgumentParser(
        description="Generate Grad-CAM for a real EuroSAT-MS test image."
    )

    default_checkpoint = os.environ.get(
        "GEOCONCEPTNET_CHECKPOINT",
        str(ROOT / "checkpoints" / "best_checkpoint.pt"),
    )

    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=Path(default_checkpoint),
        help="Path to trained GeoConceptNet checkpoint.",
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "reports" / "gradcam" / "real_test_gradcam.png",
        help="Output visualization path.",
    )

    parser.add_argument(
        "--split",
        choices=["test", "validation"],
        default="test",
        help="Approved dataset split to use.",
    )

    return parser.parse_args()


def main():
    args = parse_args()

    if not args.checkpoint.exists():
        raise FileNotFoundError(
            f"Checkpoint not found: {args.checkpoint}\n"
            "Provide the correct path using --checkpoint."
        )

    # Load one image from the approved dataset split.
    images, labels, paths = next(
        load_xai_batches(
            split_name=args.split,
            batch_size=1,
        )
    )

    input_tensor = torch.from_numpy(images).float()

    # Load the trained GeoConceptNet model.
    model, checkpoint = load_geoconceptnet_checkpoint(
        str(args.checkpoint)
    )

    model.eval()

    # Generate class-specific Grad-CAM.
    gradcam = GeoConceptGradCAM(model)

    try:
        heatmap, predicted_class = gradcam.generate(input_tensor)
    finally:
        gradcam.remove_hooks()

    # Read class names from checkpoint metadata.
    class_names = checkpoint["metadata"]["class_names"]

    true_class = int(labels[0])
    predicted_name = class_names[predicted_class]
    true_name = class_names[true_class]

    # Sentinel-2 visible RGB bands:
    # Red = B04, Green = B03, Blue = B02.
    # The model still receives all 13 spectral bands.
    rgb = images[0, [3, 2, 1]].transpose(1, 2, 0).copy()

    # Normalize RGB only for visualization.
    for channel in range(3):
        low = np.percentile(rgb[:, :, channel], 2)
        high = np.percentile(rgb[:, :, channel], 98)

        rgb[:, :, channel] = np.clip(
            (rgb[:, :, channel] - low) / (high - low + 1e-8),
            0,
            1,
        )

    heatmap = heatmap[0, 0].detach().cpu().numpy()

    # Plot original image and Grad-CAM overlay.
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    axes[0].imshow(rgb)
    axes[0].set_title(
        f"Original RGB\nTrue: {true_name}"
    )
    axes[0].axis("off")

    axes[1].imshow(rgb)
    axes[1].imshow(
        heatmap,
        cmap="jet",
        alpha=0.45,
    )
    axes[1].set_title(
        f"Grad-CAM\nPredicted: {predicted_name}"
    )
    axes[1].axis("off")

    plt.tight_layout()

    args.output.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    plt.savefig(
        args.output,
        dpi=300,
        bbox_inches="tight",
    )

    plt.close(fig)

    print("REAL GRAD-CAM GENERATED SUCCESSFULLY")
    print("Checkpoint:", args.checkpoint)
    print("Split:", args.split)
    print("Image:", paths[0])
    print("True class:", true_name)
    print("Predicted class:", predicted_name)
    print("Correct prediction:", true_class == predicted_class)
    print("Heatmap shape:", heatmap.shape)
    print("Saved to:", args.output)


if __name__ == "__main__":
    main()
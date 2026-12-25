
import sys
from pathlib import Path

import torch
import matplotlib.pyplot as plt
import numpy as np

from geoconcept_xai.models.geoconceptnet import (
    load_geoconceptnet_checkpoint,
)
from geoconcept_xai.explainability.data_loader import load_xai_batches
from geoconcept_xai.explainability.gradcam import GeoConceptGradCAM


CHECKPOINT_PATH = Path(
    r"C:\Users\Meghana SH\Downloads\GeoConceptNet_Release"
    r"\GeoConceptNet_Release\best_checkpoint.pt"
)

OUTPUT_PATH = Path("reports/gradcam/real_test_gradcam.png")


def main():
    # Load one real image from the existing test split
    images, labels, paths = next(
        load_xai_batches(split_name="test", batch_size=1)
    )

    input_tensor = torch.from_numpy(images).float()

    # Load the trained GeoConceptNet model
    model, checkpoint = load_geoconceptnet_checkpoint(
        CHECKPOINT_PATH
    )

    # Generate Grad-CAM
    gradcam = GeoConceptGradCAM(model)

    try:
        heatmap, predicted_class = gradcam.generate(input_tensor)
    finally:
        gradcam.remove_hooks()

    # Get class names from checkpoint metadata
    class_names = checkpoint["metadata"]["class_names"]

    true_class = int(labels[0])
    predicted_name = class_names[predicted_class]
    true_name = class_names[true_class]

    # Create RGB visualization from Sentinel-2 bands
    rgb = images[0, [3, 2, 1]].transpose(1, 2, 0)

    for channel in range(3):
        low = np.percentile(rgb[:, :, channel], 2)
        high = np.percentile(rgb[:, :, channel], 98)
        rgb[:, :, channel] = np.clip(
            (rgb[:, :, channel] - low) / (high - low + 1e-8),
            0,
            1,
        )

    heatmap = heatmap[0, 0].cpu().numpy()

    # Plot original RGB and Grad-CAM overlay
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    axes[0].imshow(rgb)
    axes[0].set_title(f"Original RGB\nTrue: {true_name}")
    axes[0].axis("off")

    axes[1].imshow(rgb)
    axes[1].imshow(heatmap, cmap="jet", alpha=0.45)
    axes[1].set_title(f"Grad-CAM\nPredicted: {predicted_name}")
    axes[1].axis("off")

    plt.tight_layout()

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(OUTPUT_PATH, dpi=300, bbox_inches="tight")
    plt.close()

    print("REAL GRAD-CAM GENERATED SUCCESSFULLY")
    print("Image:", paths[0])
    print("True class:", true_name)
    print("Predicted class:", predicted_name)
    print("Heatmap shape:", heatmap.shape)
    print("Saved to:", OUTPUT_PATH)


if __name__ == "__main__":
    main()

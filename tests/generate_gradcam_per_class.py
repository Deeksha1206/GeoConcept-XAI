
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

OUTPUT_DIR = Path("reports/gradcam/per_class")


def main():
    model, checkpoint = load_geoconceptnet_checkpoint(CHECKPOINT_PATH)
    class_names = checkpoint["metadata"]["class_names"]

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    gradcam = GeoConceptGradCAM(model)
    found_classes = set()

    try:
        for images, labels, paths in load_xai_batches(
            split_name="test",
            batch_size=32,
        ):
            for index in range(len(labels)):
                true_class = int(labels[index])
                class_name = class_names[true_class]

                if class_name in found_classes:
                    continue

                input_tensor = torch.from_numpy(
                    images[index:index + 1]
                ).float()

                heatmap, predicted_class = gradcam.generate(input_tensor)

                rgb = images[index, [3, 2, 1]].transpose(1, 2, 0).copy()

                for channel in range(3):
                    low = np.percentile(rgb[:, :, channel], 2)
                    high = np.percentile(rgb[:, :, channel], 98)
                    rgb[:, :, channel] = np.clip(
                        (rgb[:, :, channel] - low) /
                        (high - low + 1e-8),
                        0,
                        1,
                    )

                heatmap = heatmap[0, 0].cpu().numpy()
                predicted_name = class_names[predicted_class]

                fig, axes = plt.subplots(1, 2, figsize=(10, 5))

                axes[0].imshow(rgb)
                axes[0].set_title(f"Original RGB\nTrue: {class_name}")
                axes[0].axis("off")

                axes[1].imshow(rgb)
                axes[1].imshow(heatmap, cmap="jet", alpha=0.45)
                axes[1].set_title(f"Grad-CAM\nPredicted: {predicted_name}")
                axes[1].axis("off")

                plt.tight_layout()

                output_file = OUTPUT_DIR / f"{class_name}_gradcam.png"
                plt.savefig(output_file, dpi=300, bbox_inches="tight")
                plt.close(fig)

                found_classes.add(class_name)

                print(
                    f"Generated: {class_name} | "
                    f"Prediction: {predicted_name} | "
                    f"Image: {paths[index]}"
                )

            if len(found_classes) == len(class_names):
                break

    finally:
        gradcam.remove_hooks()

    print("\nCompleted classes:", len(found_classes))
    print("Output directory:", OUTPUT_DIR)

    if len(found_classes) != len(class_names):
        print("WARNING: Some classes were not found in the test split.")


if __name__ == "__main__":
    main()

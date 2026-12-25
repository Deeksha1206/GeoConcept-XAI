
import torch
import matplotlib.pyplot as plt
import numpy as np

from geoconcept_xai.models.geoconceptnet import (
    load_geoconceptnet_checkpoint,
)
from geoconcept_xai.explainability.data_loader import load_xai_batches
from geoconcept_xai.explainability.integrated_gradients import (
    GeoConceptIntegratedGradients,
)


CHECKPOINT_PATH = (
    r"C:\Users\Meghana SH\Downloads\GeoConceptNet_Release"
    r"\GeoConceptNet_Release\best_checkpoint.pt"
)

OUTPUT_PATH = "reports/integrated_gradients/annualcrop_ig.png"


def main():
    images, labels, paths = next(
        load_xai_batches(split_name="test", batch_size=1)
    )

    input_tensor = torch.from_numpy(images).float()

    model, checkpoint = load_geoconceptnet_checkpoint(
        CHECKPOINT_PATH
    )

    ig = GeoConceptIntegratedGradients(model)

    attributions, predicted_class, delta = ig.generate(
        input_tensor,
        n_steps=50,
    )

    class_names = checkpoint["metadata"]["class_names"]

    true_name = class_names[int(labels[0])]
    predicted_name = class_names[predicted_class]

    # Aggregate attribution across the 13 spectral bands
    attribution_map = (
        attributions.abs().sum(dim=1)[0].cpu().numpy()
    )

    rgb = images[0, [3, 2, 1]].transpose(1, 2, 0).copy()

    for channel in range(3):
        low = np.percentile(rgb[:, :, channel], 2)
        high = np.percentile(rgb[:, :, channel], 98)
        rgb[:, :, channel] = np.clip(
            (rgb[:, :, channel] - low) /
            (high - low + 1e-8),
            0,
            1,
        )

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    axes[0].imshow(rgb)
    axes[0].set_title(f"Original RGB\nTrue: {true_name}")
    axes[0].axis("off")

    im = axes[1].imshow(attribution_map, cmap="hot")
    axes[1].set_title(f"Integrated Gradients\nPredicted: {predicted_name}")
    axes[1].axis("off")
    fig.colorbar(im, ax=axes[1], fraction=0.046)

    plt.tight_layout()

    from pathlib import Path
    output = Path(OUTPUT_PATH)
    output.parent.mkdir(parents=True, exist_ok=True)

    plt.savefig(output, dpi=300, bbox_inches="tight")
    plt.close(fig)

    print("INTEGRATED GRADIENTS GENERATED SUCCESSFULLY")
    print("Image:", paths[0])
    print("True class:", true_name)
    print("Predicted class:", predicted_name)
    print("Attribution shape:", tuple(attributions.shape))
    print("Convergence delta:", delta.detach().cpu().tolist())
    print("Saved to:", output)


if __name__ == "__main__":
    main()

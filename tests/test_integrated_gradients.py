
import argparse
from pathlib import Path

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


PROJECT_ROOT = Path(__file__).resolve().parents[1]

DEFAULT_CHECKPOINT = (
    PROJECT_ROOT
    / "checkpoints"
    / "best_checkpoint.pt"
)

DEFAULT_OUTPUT = (
    PROJECT_ROOT
    / "reports"
    / "integrated_gradients"
    / "annualcrop_ig.png"
)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Generate Integrated Gradients visualization."
    )

    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=DEFAULT_CHECKPOINT,
        help="Path to GeoConceptNet checkpoint.",
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT,
        help="Output image path.",
    )

    parser.add_argument(
        "--split",
        default="test",
        choices=["train", "validation", "test"],
        help="Dataset split to explain.",
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=1,
        help="Batch size for dataset loading.",
    )

    parser.add_argument(
        "--n-steps",
        type=int,
        default=50,
        help="Integrated Gradients integration steps.",
    )

    parser.add_argument(
        "--class-idx",
        type=int,
        default=None,
        help="Optional target class index.",
    )

    return parser.parse_args()


def main():
    args = parse_args()

    if not args.checkpoint.exists():
        raise FileNotFoundError(
            f"Checkpoint not found: {args.checkpoint}\n"
            "Provide the path using --checkpoint."
        )

    images, labels, paths = next(
        load_xai_batches(
            split_name=args.split,
            batch_size=args.batch_size,
        )
    )

    input_tensor = torch.from_numpy(images).float()

    model, checkpoint = load_geoconceptnet_checkpoint(
        str(args.checkpoint)
    )

    ig = GeoConceptIntegratedGradients(model)

    attributions, predicted_class, delta = ig.generate(
        input_tensor,
        class_idx=args.class_idx,
        n_steps=args.n_steps,
    )

    class_names = checkpoint["metadata"]["class_names"]

    true_name = class_names[int(labels[0])]
    predicted_name = class_names[predicted_class]

    # Absolute attribution summed over the 13 spectral bands.
    attribution_map = (
        attributions.abs().sum(dim=1)[0].cpu().numpy()
    )

    # Visible RGB display order: B04, B03, B02.
    rgb = images[0, [3, 2, 1]].transpose(1, 2, 0).copy()

    for channel in range(3):
        low = np.percentile(rgb[:, :, channel], 2)
        high = np.percentile(rgb[:, :, channel], 98)

        rgb[:, :, channel] = np.clip(
            (rgb[:, :, channel] - low)
            / (high - low + 1e-8),
            0,
            1,
        )

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    axes[0].imshow(rgb)
    axes[0].set_title(f"Original RGB\nTrue: {true_name}")
    axes[0].axis("off")

    im = axes[1].imshow(attribution_map, cmap="hot")
    axes[1].set_title(
        f"Integrated Gradients\nTarget: {predicted_name}"
    )
    axes[1].axis("off")

    fig.colorbar(im, ax=axes[1], fraction=0.046)

    plt.tight_layout()

    args.output.parent.mkdir(parents=True, exist_ok=True)

    plt.savefig(
        args.output,
        dpi=300,
        bbox_inches="tight",
    )

    plt.close(fig)

    print("INTEGRATED GRADIENTS GENERATED SUCCESSFULLY")
    print("Image:", paths[0])
    print("True class:", true_name)
    print("Target class:", predicted_name)
    print("Attribution shape:", tuple(attributions.shape))
    print("Convergence delta:", delta.detach().cpu().tolist())
    print("Saved to:", args.output)


if __name__ == "__main__":
    main()


import argparse
import csv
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

DEFAULT_CHECKPOINT = Path(
    os.environ.get(
        "GEOCONCEPTNET_CHECKPOINT",
        ROOT / "checkpoints" / "best_checkpoint.pt",
    )
)

DEFAULT_OUTPUT_DIR = ROOT / "reports" / "gradcam" / "per_class"


def parse_args():
    parser = argparse.ArgumentParser(
        description="Generate one Grad-CAM visualization per EuroSAT-MS class."
    )

    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=DEFAULT_CHECKPOINT,
    )

    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
    )

    parser.add_argument(
        "--split",
        choices=["validation", "test"],
        default="test",
    )

    parser.add_argument(
        "--device",
        choices=["auto", "cpu", "cuda"],
        default="auto",
    )

    return parser.parse_args()


def resolve_device(device_name):
    if device_name == "auto":
        return torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )

    if device_name == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable.")

    return torch.device(device_name)


def normalize_rgb(rgb):
    rgb = rgb.astype(np.float32).copy()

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
    args = parse_args()

    if not args.checkpoint.exists():
        raise FileNotFoundError(
            f"Checkpoint not found: {args.checkpoint}\n"
            "Provide --checkpoint or set GEOCONCEPTNET_CHECKPOINT."
        )

    device = resolve_device(args.device)

    print(f"Checkpoint: {args.checkpoint}")
    print(f"Device: {device}")
    print(f"Dataset split: {args.split}")

    model, checkpoint = load_geoconceptnet_checkpoint(
        str(args.checkpoint)
    )

    model = model.to(device)
    model.eval()

    class_names = checkpoint["metadata"]["class_names"]

    args.output_dir.mkdir(parents=True, exist_ok=True)

    gradcam = GeoConceptGradCAM(model)
    found_classes = set()
    summary_rows = []

    try:
        for images, labels, paths in load_xai_batches(
            split_name=args.split,
            batch_size=32,
        ):
            for index in range(len(labels)):
                true_class = int(labels[index])
                class_name = class_names[true_class]

                if class_name in found_classes:
                    continue

                input_tensor = torch.from_numpy(
                    images[index:index + 1]
                ).float().to(device)

                heatmap, predicted_class = gradcam.generate(
                    input_tensor
                )

                predicted_class = int(predicted_class)
                predicted_name = class_names[predicted_class]

                confidence = None

                with torch.no_grad():
                    logits = model(input_tensor).logits
                    probabilities = torch.softmax(logits, dim=1)
                    confidence = probabilities[
                        0, predicted_class
                    ].item()

                rgb = images[index, [3, 2, 1]].transpose(
                    1, 2, 0
                ).copy()

                rgb = normalize_rgb(rgb)

                heatmap = heatmap[0, 0].detach().cpu().numpy()

                fig, axes = plt.subplots(
                    1,
                    2,
                    figsize=(10, 5),
                )

                axes[0].imshow(rgb)
                axes[0].set_title(
                    f"Original RGB\nTrue: {class_name}"
                )
                axes[0].axis("off")

                axes[1].imshow(rgb)
                axes[1].imshow(
                    heatmap,
                    cmap="jet",
                    alpha=0.45,
                )
                axes[1].set_title(
                    f"Class-specific Grad-CAM\n"
                    f"Predicted: {predicted_name}\n"
                    f"Confidence: {confidence:.4f}"
                )
                axes[1].axis("off")

                plt.tight_layout()

                output_file = args.output_dir / (
                    f"{class_name}_gradcam.png"
                )

                plt.savefig(
                    output_file,
                    dpi=300,
                    bbox_inches="tight",
                )

                plt.close(fig)

                is_correct = true_class == predicted_class

                summary_rows.append({
                    "true_class": class_name,
                    "predicted_class": predicted_name,
                    "confidence": confidence,
                    "correct": is_correct,
                    "image_path": str(paths[index]),
                    "visualization_path": str(output_file),
                })

                found_classes.add(class_name)

                print(
                    f"Generated: {class_name} | "
                    f"Prediction: {predicted_name} | "
                    f"Correct: {is_correct} | "
                    f"Image: {paths[index]}"
                )

            if len(found_classes) == len(class_names):
                break

    finally:
        gradcam.remove_hooks()

    summary_path = args.output_dir / "gradcam_per_class_summary.csv"

    if summary_rows:
        with summary_path.open(
            "w",
            newline="",
            encoding="utf-8",
        ) as file:
            writer = csv.DictWriter(
                file,
                fieldnames=summary_rows[0].keys(),
            )
            writer.writeheader()
            writer.writerows(summary_rows)

    print("\nCompleted classes:", len(found_classes))
    print("Output directory:", args.output_dir)
    print("Summary CSV:", summary_path)

    missing_classes = set(class_names) - found_classes

    if missing_classes:
        print("WARNING: Some classes were not found:")
        for class_name in sorted(missing_classes):
            print(f"  - {class_name}")


if __name__ == "__main__":
    main()

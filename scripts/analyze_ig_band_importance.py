
import os
import csv
import argparse
from pathlib import Path

import torch
import matplotlib.pyplot as plt

from geoconcept_xai.models.geoconceptnet import (
    load_geoconceptnet_checkpoint,
)
from geoconcept_xai.explainability.data_loader import load_xai_batches
from geoconcept_xai.explainability.integrated_gradients import (
    GeoConceptIntegratedGradients,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DEFAULT_CHECKPOINT = (
    PROJECT_ROOT / "checkpoints" / "best_checkpoint.pt"
)

BANDS = [
    "B01", "B02", "B03", "B04", "B05",
    "B06", "B07", "B08", "B8A", "B09",
    "B10", "B11", "B12",
]

CLASS_NAMES = [
    "AnnualCrop",
    "Forest",
    "HerbaceousVegetation",
    "Highway",
    "Industrial",
    "Pasture",
    "PermanentCrop",
    "Residential",
    "River",
    "SeaLake",
]


def main():
    parser = argparse.ArgumentParser(
        description="Analyze Sentinel-2 spectral band importance using Integrated Gradients."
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
        help="Path to trained GeoConceptNet checkpoint.",
    )

    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PROJECT_ROOT / "reports" / "explainability",
    )

    parser.add_argument(
        "--num-images",
        type=int,
        default=50,
    )

    parser.add_argument(
        "--ig-steps",
        type=int,
        default=100,
    )

    args = parser.parse_args()

    if not args.checkpoint.exists():
        raise FileNotFoundError(
            f"Checkpoint not found: {args.checkpoint}"
        )

    if args.num_images < 1 or args.ig_steps < 1:
        raise ValueError(
            "num-images and ig-steps must be positive."
        )

    args.output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    model, checkpoint = load_geoconceptnet_checkpoint(
        str(args.checkpoint)
    )

    model.eval()

    ig_explainer = GeoConceptIntegratedGradients(model)

    validation_batches = load_xai_batches(
        split_name="validation",
        batch_size=1,
    )

    band_scores = torch.zeros(13)
    processed_images = 0

    print("Starting IG band importance analysis...")

    for inputs, labels, paths in validation_batches:

        if processed_images >= args.num_images:
            break

        inputs = torch.as_tensor(inputs).float()
        labels = torch.as_tensor(labels)

        # Explain the model's predicted class consistently.
        attributions, class_idx, delta = (
            ig_explainer.generate(
                input_tensor=inputs,
                class_idx=None,
                n_steps=args.ig_steps,
            )
        )

        image_band_scores = attributions.abs().mean(
            dim=(0, 2, 3)
        )

        band_scores += image_band_scores.cpu()
        processed_images += 1

        true_label = int(labels[0])

        print(
            f"Image {processed_images}/{args.num_images}: "
            f"{Path(paths[0]).name} | "
            f"True: {CLASS_NAMES[true_label]} | "
            f"Explained: {CLASS_NAMES[class_idx]} | "
            f"IG delta: {delta.item():.6f}"
        )

    if processed_images == 0:
        raise RuntimeError(
            "No validation images were processed."
        )

    band_scores /= processed_images

    ranking = sorted(
        zip(BANDS, band_scores.tolist()),
        key=lambda item: item[1],
        reverse=True,
    )

    csv_path = args.output_dir / "ig_band_importance.csv"

    with open(csv_path, "w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)

        writer.writerow([
            "Rank",
            "Band",
            "Mean_Absolute_Attribution",
            "Num_Images",
            "IG_Steps",
        ])

        for rank, (band, score) in enumerate(
            ranking,
            start=1,
        ):
            writer.writerow([
                rank,
                band,
                score,
                processed_images,
                args.ig_steps,
            ])

    bands_sorted = [item[0] for item in ranking]
    scores_sorted = [item[1] for item in ranking]

    plt.figure(figsize=(12, 6))
    plt.bar(bands_sorted, scores_sorted)

    plt.xlabel("Sentinel-2 Spectral Bands")
    plt.ylabel("Mean Absolute IG Attribution")
    plt.title(
        "Integrated Gradients: Spectral Band Importance"
    )

    plt.xticks(rotation=45)
    plt.tight_layout()

    chart_path = args.output_dir / "ig_band_importance.png"

    plt.savefig(chart_path, dpi=300)
    plt.close()

    print("\nBand Importance Ranking:")

    for rank, (band, score) in enumerate(
        ranking,
        start=1,
    ):
        print(f"{rank}. {band}: {score:.6f}")

    print("\nAnalysis completed.")
    print("Images processed:", processed_images)
    print("Checkpoint:", args.checkpoint)
    print("CSV:", csv_path)
    print("Chart:", chart_path)


if __name__ == "__main__":
    main()


import os
import csv
import argparse
from pathlib import Path

import torch
import numpy as np

from geoconcept_xai.models.geoconceptnet import (
    load_geoconceptnet_checkpoint,
)
from geoconcept_xai.explainability.data_loader import (
    load_xai_batches,
)
from geoconcept_xai.explainability.shap_explainer import (
    GeoConceptSHAP,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DEFAULT_CHECKPOINT = (
    PROJECT_ROOT / "checkpoints" / "best_checkpoint.pt"
)

BAND_NAMES = [
    "B01", "B02", "B03", "B04", "B05",
    "B06", "B07", "B08", "B8A", "B09",
    "B10", "B11", "B12",
]


def main():
    parser = argparse.ArgumentParser(
        description="Evaluate SHAP spectral band importance on EuroSAT-MS validation data."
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
        help="Path to GeoConceptNet checkpoint.",
    )

    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PROJECT_ROOT / "reports" / "explainability",
    )

    parser.add_argument(
        "--num-images",
        type=int,
        default=10,
    )

    parser.add_argument(
        "--background-samples",
        type=int,
        default=4,
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=2026,
        help="Seed for stochastic SHAP sampling.",
    )

    args = parser.parse_args()

    if not args.checkpoint.exists():
        raise FileNotFoundError(
            f"Checkpoint not found: {args.checkpoint}"
        )

    if args.num_images < 1 or args.background_samples < 1:
        raise ValueError(
            "num-images and background-samples must be positive."
        )

    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    args.output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    print("Loading GeoConceptNet checkpoint...")

    model, checkpoint = load_geoconceptnet_checkpoint(
        str(args.checkpoint)
    )

    model.eval()
    device = next(model.parameters()).device

    class_names = checkpoint["metadata"]["class_names"]

    print("Loading validation samples...")

    samples = []

    for images, labels, paths in load_xai_batches(
        split_name="validation",
        batch_size=1,
    ):
        images = torch.as_tensor(
            images,
            dtype=torch.float32,
        )

        labels = torch.as_tensor(labels)

        if images.ndim == 3:
            images = images.unsqueeze(0)

        samples.append((images, labels, paths))

        if len(samples) >= args.num_images + args.background_samples:
            break

    if len(samples) <= args.background_samples:
        raise RuntimeError(
            "Not enough validation samples for SHAP background and evaluation."
        )

    background_tensor = torch.cat(
        [
            sample[0]
            for sample in samples[:args.background_samples]
        ],
        dim=0,
    ).to(device)

    explainer = GeoConceptSHAP(
        model,
        background_samples=args.background_samples,
    )

    all_band_scores = []

    print("Generating SHAP explanations...")

    evaluation_samples = samples[args.background_samples:]

    for index, (input_tensor, label, paths) in enumerate(
        evaluation_samples,
        start=1,
    ):
        input_tensor = input_tensor.to(device)

        shap_values, class_idx = explainer.generate(
            input_tensor,
            background_tensor,
        )

        band_scores = explainer.band_importance(
            shap_values,
            class_idx,
        )

        all_band_scores.append(band_scores)

        print(
            f"Image {index}: {Path(paths[0]).name} | "
            f"True={class_names[int(label[0])]} | "
            f"Explained class={class_names[class_idx]}"
        )

    all_band_scores = np.asarray(all_band_scores)

    mean_scores = np.mean(
        all_band_scores,
        axis=0,
    )

    std_scores = np.std(
        all_band_scores,
        axis=0,
    )

    print("\nAverage SHAP Band Importance:")

    for band, mean, std in zip(
        BAND_NAMES,
        mean_scores,
        std_scores,
    ):
        print(
            f"{band}: Mean={mean:.8f}, Std={std:.8f}"
        )

    output_file = (
        args.output_dir / "shap_validation_band_importance.csv"
    )

    with open(
        output_file,
        "w",
        newline="",
        encoding="utf-8",
    ) as file:
        writer = csv.writer(file)

        writer.writerow([
            "Band",
            "Mean_SHAP_Importance",
            "Std_SHAP_Importance",
            "Num_Images",
            "Background_Samples",
            "Seed",
        ])

        for band, mean, std in zip(
            BAND_NAMES,
            mean_scores,
            std_scores,
        ):
            writer.writerow([
                band,
                float(mean),
                float(std),
                len(all_band_scores),
                args.background_samples,
                args.seed,
            ])

    print("\nAnalyzed images:", len(all_band_scores))
    print("Checkpoint:", args.checkpoint)
    print("Saved results to:", output_file)


if __name__ == "__main__":
    main()

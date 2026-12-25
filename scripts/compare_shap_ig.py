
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
from geoconcept_xai.explainability.integrated_gradients import (
    GeoConceptIntegratedGradients,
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


def spearman_correlation(values1, values2):
    """Calculate Spearman rank correlation between band importances."""
    values1 = np.asarray(values1).flatten()
    values2 = np.asarray(values2).flatten()

    if len(values1) != len(values2):
        raise ValueError("Importance vectors must have equal lengths.")

    if len(values1) < 2:
        return float("nan")

    ranks1 = np.argsort(np.argsort(values1))
    ranks2 = np.argsort(np.argsort(values2))

    if np.std(ranks1) == 0 or np.std(ranks2) == 0:
        return float("nan")

    return float(np.corrcoef(ranks1, ranks2)[0, 1])


def main():
    parser = argparse.ArgumentParser(
        description="Compare SHAP and Integrated Gradients band importance."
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
        default=PROJECT_ROOT / "reports" / "explainability",
    )

    parser.add_argument("--num-images", type=int, default=5)
    parser.add_argument("--background-samples", type=int, default=4)
    parser.add_argument("--ig-steps", type=int, default=100)
    parser.add_argument("--seed", type=int, default=2026)

    args = parser.parse_args()

    if not args.checkpoint.exists():
        raise FileNotFoundError(
            f"Checkpoint not found: {args.checkpoint}"
        )

    if min(
        args.num_images,
        args.background_samples,
        args.ig_steps,
    ) < 1:
        raise ValueError("All evaluation counts must be positive.")

    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    args.output_dir.mkdir(parents=True, exist_ok=True)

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
        images = torch.as_tensor(images, dtype=torch.float32)
        labels = torch.as_tensor(labels)

        if images.ndim == 3:
            images = images.unsqueeze(0)

        samples.append((images, labels, paths))

        if len(samples) >= args.num_images + args.background_samples:
            break

    if len(samples) <= args.background_samples:
        raise RuntimeError("Not enough validation samples.")

    background_tensor = torch.cat(
        [
            sample[0]
            for sample in samples[:args.background_samples]
        ],
        dim=0,
    ).to(device)

    shap_explainer = GeoConceptSHAP(
        model,
        background_samples=args.background_samples,
    )

    ig_explainer = GeoConceptIntegratedGradients(model)

    shap_scores_all = []
    ig_scores_all = []
    sample_correlations = []

    evaluation_samples = samples[args.background_samples:]

    print("Comparing SHAP and Integrated Gradients...")

    for index, (input_tensor, label, paths) in enumerate(
        evaluation_samples,
        start=1,
    ):
        input_tensor = input_tensor.to(device)

        with torch.no_grad():
            prediction = model(input_tensor).logits.argmax(
                dim=1
            ).item()

        # Both explainers target the same model prediction.
        shap_values, shap_class = shap_explainer.generate(
            input_tensor,
            background_tensor,
            class_idx=prediction,
        )

        shap_scores = shap_explainer.band_importance(
            shap_values,
            shap_class,
        )

        ig_attributions, _, delta = ig_explainer.generate(
            input_tensor,
            class_idx=prediction,
            n_steps=args.ig_steps,
        )

        ig_scores = (
            ig_attributions.abs()
            .mean(dim=(0, 2, 3))
            .cpu()
            .numpy()
        )

        shap_scores_all.append(shap_scores)
        ig_scores_all.append(ig_scores)

        correlation = spearman_correlation(
            shap_scores,
            ig_scores,
        )
        sample_correlations.append(correlation)

        print(
            f"Image {index}: {Path(paths[0]).name} | "
            f"True={class_names[int(label[0])]} | "
            f"Predicted={class_names[prediction]} | "
            f"SHAP-IG correlation={correlation:.4f} | "
            f"IG delta={delta.item():.6f}"
        )

    mean_shap = np.mean(shap_scores_all, axis=0)
    mean_ig = np.mean(ig_scores_all, axis=0)

    overall_correlation = spearman_correlation(
        mean_shap,
        mean_ig,
    )

    mean_sample_correlation = float(
        np.nanmean(sample_correlations)
    )

    print("\nAverage Band Importance Comparison:")

    for band, shap_score, ig_score in zip(
        BAND_NAMES,
        mean_shap,
        mean_ig,
    ):
        print(
            f"{band}: SHAP={shap_score:.8f}, "
            f"IG={ig_score:.8f}"
        )

    print("Overall pooled correlation:", overall_correlation)
    print("Mean per-sample correlation:", mean_sample_correlation)

    output_file = (
        args.output_dir / "shap_ig_band_comparison.csv"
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
            "Mean_IG_Importance",
            "Num_Images",
            "Background_Samples",
            "IG_Steps",
            "Overall_Pooled_Spearman",
            "Mean_Per_Sample_Spearman",
            "Seed",
        ])

        for band, shap_score, ig_score in zip(
            BAND_NAMES,
            mean_shap,
            mean_ig,
        ):
            writer.writerow([
                band,
                float(shap_score),
                float(ig_score),
                len(shap_scores_all),
                args.background_samples,
                args.ig_steps,
                overall_correlation,
                mean_sample_correlation,
                args.seed,
            ])

    print("\nCheckpoint:", args.checkpoint)
    print("Analyzed images:", len(shap_scores_all))
    print("Saved comparison to:", output_file)


if __name__ == "__main__":
    main()

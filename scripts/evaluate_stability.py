
import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch

from geoconcept_xai.checkpoint_utils import sha256_file
from geoconcept_xai.models.geoconceptnet import (
    load_geoconceptnet_checkpoint,
)
from geoconcept_xai.explainability.data_loader import (
    load_xai_batches,
)
from geoconcept_xai.explainability.integrated_gradients import (
    GeoConceptIntegratedGradients,
)
from geoconcept_xai.explainability.stability_metrics import (
    evaluate_perturbation_sensitivity,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]

DEFAULT_CHECKPOINT = (
    PROJECT_ROOT / "checkpoints" / "best_checkpoint.pt"
)

DEFAULT_OUTPUT = (
    PROJECT_ROOT / "reports" / "explainability" / "stability"
)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Evaluate Integrated Gradients stability "
        "on EuroSAT-MS samples using repeated perturbations."
    )

    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=DEFAULT_CHECKPOINT,
        help="Path to trained GeoConceptNet checkpoint.",
    )

    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT,
        help="Directory for CSV and JSON results.",
    )

    parser.add_argument(
        "--split",
        default="validation",
        choices=["train", "validation", "test"],
        help="Dataset split to evaluate.",
    )

    parser.add_argument(
        "--samples",
        type=int,
        default=20,
        help="Number of samples to evaluate.",
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=1,
        help="Dataset loading batch size.",
    )

    parser.add_argument(
        "--perturbations",
        type=int,
        default=20,
        help="Number of noisy versions per image.",
    )

    parser.add_argument(
        "--noise-std",
        type=float,
        default=0.01,
        help="Gaussian noise standard deviation.",
    )

    parser.add_argument(
        "--ig-steps",
        type=int,
        default=50,
        help="Integrated Gradients steps.",
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=2026,
        help="Random seed.",
    )

    return parser.parse_args()


def main():
    args = parse_args()

    if not args.checkpoint.exists():
        raise FileNotFoundError(
            f"Checkpoint not found: {args.checkpoint}\n"
            "Use --checkpoint to provide the checkpoint path."
        )
    checkpoint_sha256 = sha256_file(args.checkpoint)

    if args.samples < 1:
        raise ValueError("--samples must be at least 1.")

    if args.batch_size < 1:
        raise ValueError("--batch-size must be at least 1.")

    if args.perturbations < 1:
        raise ValueError("--perturbations must be at least 1.")

    if args.noise_std < 0:
        raise ValueError("--noise-std cannot be negative.")

    if args.ig_steps < 1:
        raise ValueError("--ig-steps must be at least 1.")

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    model, _ = load_geoconceptnet_checkpoint(
        str(args.checkpoint)
    )

    model.eval()

    class_names = checkpoint["metadata"]["class_names"]

    ig = GeoConceptIntegratedGradients(model)

    detailed_results = []
    sample_count = 0

    print("Starting stability evaluation")
    print("Checkpoint:", args.checkpoint)
    print("Split:", args.split)
    print("Samples requested:", args.samples)
    print("Perturbations per sample:", args.perturbations)
    print("IG steps:", args.ig_steps)
    print("Seed:", args.seed)

    for images, labels, paths in load_xai_batches(
        split_name=args.split,
        batch_size=args.batch_size,
    ):

        for index in range(len(images)):

            if sample_count >= args.samples:
                break

            image = torch.from_numpy(
                images[index:index + 1]
            ).float()

            label = int(labels[index])

            with torch.no_grad():
                logits = model(image).logits

            predicted_class = int(
                logits.argmax(dim=1).item()
            )

            # Explain the original model prediction.
            target_class = predicted_class

            result = evaluate_perturbation_sensitivity(
                model=model,
                image=image,
                explainer=ig,
                class_idx=target_class,
                noise_std=args.noise_std,
                n_steps=args.ig_steps,
                n_perturbations=args.perturbations,
                seed=args.seed + sample_count,
                label=label,
            )

            sample_record = {
                "sample_index": sample_count,
                "image_path": str(paths[index]),
                "split": args.split,
                "true_label": label,
                "true_class": class_names[label],
                "predicted_label": predicted_class,
                "predicted_class": class_names[predicted_class],
                "correct_prediction": predicted_class == label,
                "target_class": target_class,
                "target_class_name": class_names[target_class],
                "perturbation_count": args.perturbations,
                "noise_std": args.noise_std,
                "ig_steps": args.ig_steps,
                "seed": args.seed + sample_count,
                "prediction_consistency_rate": (
                    result["prediction_consistency_rate"]
                ),
                "cosine_similarity_mean": (
                    result["cosine_similarity_mean"]
                ),
                "cosine_similarity_std": (
                    result["cosine_similarity_std"]
                ),
                "attribution_difference_mean": (
                    result["attribution_difference_mean"]
                ),
                "attribution_difference_std": (
                    result["attribution_difference_std"]
                ),
                "original_ig_delta": result["original_ig_delta"],
            }

            detailed_results.append(sample_record)

            print(
                f"[{sample_count + 1}/{args.samples}] "
                f"{class_names[label]} -> "
                f"{class_names[predicted_class]} | "
                f"Correct: {predicted_class == label} | "
                f"Cosine: "
                f"{result['cosine_similarity_mean']:.4f} | "
                f"Consistency: "
                f"{result['prediction_consistency_rate']:.4f}"
            )

            sample_count += 1

        if sample_count >= args.samples:
            break

    if not detailed_results:
        raise RuntimeError(
            "No samples were evaluated. Check dataset and split."
        )

    args.output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    csv_path = args.output_dir / "stability_results.csv"
    json_path = args.output_dir / "stability_summary.json"

    fieldnames = list(detailed_results[0].keys())

    with csv_path.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=fieldnames,
        )

        writer.writeheader()
        writer.writerows(detailed_results)

    cosine_values = np.array([
        row["cosine_similarity_mean"]
        for row in detailed_results
    ])

    difference_values = np.array([
        row["attribution_difference_mean"]
        for row in detailed_results
    ])

    consistency_values = np.array([
        row["prediction_consistency_rate"]
        for row in detailed_results
    ])

    correct_rows = [
        row for row in detailed_results
        if row["correct_prediction"]
    ]

    incorrect_rows = [
        row for row in detailed_results
        if not row["correct_prediction"]
    ]

    def group_summary(rows):
        if not rows:
            return {
                "sample_count": 0,
                "cosine_similarity_mean": None,
                "attribution_difference_mean": None,
                "prediction_consistency_mean": None,
            }

        return {
            "sample_count": len(rows),
            "cosine_similarity_mean": float(
                np.mean([
                    row["cosine_similarity_mean"]
                    for row in rows
                ])
            ),
            "attribution_difference_mean": float(
                np.mean([
                    row["attribution_difference_mean"]
                    for row in rows
                ])
            ),
            "prediction_consistency_mean": float(
                np.mean([
                    row["prediction_consistency_rate"]
                    for row in rows
                ])
            ),
        }

    summary = {
        "experiment": "Integrated Gradients Stability Evaluation",
        "checkpoint": args.checkpoint.name,
        "checkpoint_sha256": checkpoint_sha256,
        "split": args.split,
        "sample_count": len(detailed_results),
        "perturbations_per_sample": args.perturbations,
        "noise_std": args.noise_std,
        "ig_steps": args.ig_steps,
        "seed": args.seed,
        "accuracy": float(
            np.mean([
                row["correct_prediction"]
                for row in detailed_results
            ])
        ),
        "cosine_similarity_mean": float(
            cosine_values.mean()
        ),
        "cosine_similarity_std": float(
            cosine_values.std()
        ),
        "attribution_difference_mean": float(
            difference_values.mean()
        ),
        "attribution_difference_std": float(
            difference_values.std()
        ),
        "prediction_consistency_mean": float(
            consistency_values.mean()
        ),
        "correct_prediction_group": group_summary(
            correct_rows
        ),
        "incorrect_prediction_group": group_summary(
            incorrect_rows
        ),
    }

    with json_path.open(
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            summary,
            file,
            indent=4,
        )

    print("\nSTABILITY EVALUATION COMPLETED")
    print("Evaluated samples:", len(detailed_results))
    print("Accuracy:", summary["accuracy"])
    print(
        "Mean cosine similarity:",
        summary["cosine_similarity_mean"],
    )
    print(
        "Mean attribution difference:",
        summary["attribution_difference_mean"],
    )
    print(
        "Mean prediction consistency:",
        summary["prediction_consistency_mean"],
    )
    print("CSV saved:", csv_path)
    print("JSON saved:", json_path)


if __name__ == "__main__":
    main()

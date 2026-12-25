import argparse
import ast
import json
import sys
from pathlib import Path
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from geoconcept_xai.checkpoint_utils import sha256_file
from geoconcept_xai.models.geoconceptnet import (
    load_geoconceptnet_checkpoint,
)
from geoconcept_xai.explainability.data_loader import load_xai_batches
from geoconcept_xai.explainability.spectral_ablation import (
    evaluate_spectral_ablation,
)


DEFAULT_CHECKPOINT = ROOT / "checkpoints" / "best_checkpoint.pt"
DEFAULT_OUTPUT = ROOT / "reports" / "explainability"


def parse_args():
    parser = argparse.ArgumentParser(
        description="Evaluate 13-band spectral ablation on EuroSAT-MS."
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
        help="Directory to save evaluation results.",
    )

    parser.add_argument(
        "--split",
        choices=["validation", "test"],
        default="validation",
        help="Dataset split to evaluate.",
    )

    parser.add_argument(
        "--samples",
        type=int,
        default=100,
        help="Maximum number of samples to evaluate.",
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=1,
        choices=[1],
        help="Sample-level reporting uses batch size 1.",
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=2026,
        help="Random seed for reproducibility.",
    )

    parser.add_argument(
        "--device",
        choices=["cpu", "cuda"],
        default="cpu",
        help="Evaluation device.",
    )

    return parser.parse_args()


def extract_confidence_mean(value):
    """Extract mean confidence drop from the result dictionary."""

    if isinstance(value, dict):
        return value.get("mean", np.nan)

    if isinstance(value, str):
        try:
            parsed = ast.literal_eval(value)

            if isinstance(parsed, dict):
                return parsed.get("mean", np.nan)

        except (ValueError, SyntaxError):
            return np.nan

    return np.nan


def main():
    args = parse_args()

    if args.samples < 1:
        raise ValueError("--samples must be at least 1.")

    if not args.checkpoint.exists():
        raise FileNotFoundError(
            f"Checkpoint not found: {args.checkpoint}"
        )
    checkpoint_sha256 = sha256_file(args.checkpoint)

    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA requested but unavailable."
        )

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    device = torch.device(args.device)

    args.output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    print("Loading GeoConceptNet checkpoint...")

    model, _ = load_geoconceptnet_checkpoint(
        str(args.checkpoint)
    )

    model = model.to(device)
    model.eval()

    print(f"Checkpoint: {args.checkpoint}")
    print(f"Device: {device}")
    print(f"Split: {args.split}")
    print(f"Sample limit: {args.samples}")
    print(f"Seed: {args.seed}")

    print("\nLoading dataset...")

    batches = load_xai_batches(
        split_name=args.split,
        batch_size=1,
    )

    all_results = []
    sample_count = 0

    for batch in batches:

        images, labels = batch[0], batch[1]

        images = torch.as_tensor(
            images,
            dtype=torch.float32,
            device=device,
        )

        labels = torch.as_tensor(
            labels,
            dtype=torch.long,
            device=device,
        )

        if images.ndim == 3:
            images = images.unsqueeze(0)

        if labels.ndim == 0:
            labels = labels.unsqueeze(0)

        if sample_count >= args.samples:
            break

        with torch.no_grad():
            baseline_logits = model(images).logits

            baseline_predictions = (
                baseline_logits.argmax(dim=1)
            )

            baseline_confidences = (
                torch.softmax(baseline_logits, dim=1)
                .max(dim=1)
                .values
            )

        baseline_correct = (
            baseline_predictions == labels
        ).cpu().numpy()

        result = evaluate_spectral_ablation(
            model=model,
            images=images,
            labels=labels,
        )

        # One input sample produces one result for each band.
        for band_result in result["band_results"]:

            row = {
                "sample_index": sample_count,
                "true_label": int(labels[0].item()),
                "baseline_prediction": int(
                    baseline_predictions[0].item()
                ),
                "baseline_correct": bool(
                    baseline_correct[0]
                ),
                "baseline_confidence": float(
                    baseline_confidences[0].item()
                ),
                "split": args.split,
                "seed": args.seed,
            }

            row.update(band_result)
            all_results.append(row)

        sample_count += 1

        if sample_count % 10 == 0:
            print(
                f"Processed {sample_count}/{args.samples} samples"
            )

        if sample_count >= args.samples:
            break

    if not all_results:
        raise RuntimeError(
            "No spectral ablation results were generated."
        )

    df = pd.DataFrame(all_results)

    # Extract the mean confidence drop from the nested
    # confidence_drop result dictionary.
    df["mean_confidence_drop"] = (
        df["confidence_drop"].apply(
            extract_confidence_mean
        )
    )

    # Save detailed per-sample, per-band results.
    csv_path = (
        args.output_dir
        / "spectral_ablation_results.csv"
    )

    df.to_csv(csv_path, index=False)

    print(f"\nDetailed results saved: {csv_path}")

    # Aggregate results for each spectral band.
    summary = (
        df.groupby("band")
        .agg(
            mean_ablated_accuracy=(
                "ablated_accuracy",
                "mean",
            ),
            mean_accuracy_drop=(
                "accuracy_drop",
                "mean",
            ),
            mean_confidence_drop=(
                "mean_confidence_drop",
                "mean",
            ),
            mean_prediction_change_rate=(
                "prediction_change_rate",
                "mean",
            ),
        )
        .reset_index()
    )

    summary_path = (
        args.output_dir
        / "spectral_ablation_summary.csv"
    )

    summary.to_csv(summary_path, index=False)

    print(f"Band summary saved: {summary_path}")

    # Correct vs incorrect baseline prediction analysis.
    correctness_records = []
    for row in all_results:
        for group_name, group_metrics in row[
            "correctness_groups"
        ].items():
            if group_metrics["sample_count"] == 0:
                continue

            correctness_records.append({
                "baseline_correct": (
                    group_name == "originally_correct"
                ),
                "band": row["band"],
                "accuracy_drop": group_metrics["accuracy_drop"],
                "mean_confidence_drop": (
                    group_metrics["confidence_drop"]["mean"]
                ),
                "mean_prediction_change_rate": (
                    group_metrics["prediction_change_rate"]
                ),
                "sample_count": group_metrics["sample_count"],
            })

    correctness_summary = (
        pd.DataFrame(correctness_records)
        .groupby(["baseline_correct", "band"])
        .agg(
            mean_accuracy_drop=(
                "accuracy_drop",
                "mean",
            ),
            mean_confidence_drop=(
                "mean_confidence_drop",
                "mean",
            ),
            mean_prediction_change_rate=(
                "mean_prediction_change_rate",
                "mean",
            ),
            sample_count=(
                "sample_count",
                "sum",
            ),
        )
        .reset_index()
    )

    correctness_path = (
        args.output_dir
        / "spectral_ablation_correctness_summary.csv"
    )

    correctness_summary.to_csv(
        correctness_path,
        index=False,
    )

    print(
        f"Correctness summary saved: {correctness_path}"
    )

    # Save experiment configuration and summaries.
    config = {
        "checkpoint": args.checkpoint.name,
        "checkpoint_sha256": checkpoint_sha256,
        "split": args.split,
        "sample_limit": args.samples,
        "samples_evaluated": sample_count,
        "batch_size": 1,
        "device": str(device),
        "seed": args.seed,
        "timestamp_utc": datetime.now(
            timezone.utc
        ).isoformat(),
        "method": (
            "13-band single-band spectral ablation"
        ),
        "baseline_correct_samples": int(
            df[df["baseline_correct"]][
                "sample_index"
            ].nunique()
        ),
        "baseline_incorrect_samples": int(
            df[~df["baseline_correct"]][
                "sample_index"
            ].nunique()
        ),
        "interpretation_note": (
            "Ablation measures model sensitivity to removing "
            "a band. It does not establish unique causal "
            "importance. Zero in normalized input space "
            "corresponds to the training mean for that band."
        ),
    }

    json_path = (
        args.output_dir
        / "spectral_ablation_config_summary.json"
    )

    with json_path.open(
        "w",
        encoding="utf-8",
    ) as f:
        json.dump(
            {
                "experiment_config": config,
                "band_summary": summary.to_dict(
                    orient="records"
                ),
                "correctness_summary": (
                    correctness_summary.to_dict(
                        orient="records"
                    )
                ),
            },
            f,
            indent=4,
        )

    print(f"JSON summary saved: {json_path}")

    print("\n" + "=" * 60)
    print("SPECTRAL BAND ABLATION EVALUATION")
    print("=" * 60)

    print(f"Samples evaluated: {sample_count}")
    print(
        f"Spectral bands evaluated: "
        f"{df['band'].nunique()}"
    )

    print("\nBand-wise summary:")
    print(summary.to_string(index=False))

    print("\nCorrectness summary:")
    print(
        correctness_summary.to_string(
            index=False
        )
    )

    print("\nEvaluation completed successfully.")


if __name__ == "__main__":
    main()

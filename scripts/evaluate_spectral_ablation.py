
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from geoconcept_xai.models.geoconceptnet import (
    load_geoconceptnet_checkpoint,
)
from geoconcept_xai.explainability.data_loader import load_xai_batches
from geoconcept_xai.explainability.spectral_ablation import (
    evaluate_spectral_ablation,
)

CHECKPOINT_PATH = Path(
    r"C:\Users\Meghana SH\Downloads\GeoConceptNet_Release"
    r"\GeoConceptNet_Release\best_checkpoint.pt"
)

OUTPUT_PATH = ROOT / "reports" / "explainability"
OUTPUT_PATH.mkdir(parents=True, exist_ok=True)

MAX_SAMPLES = 100
DEVICE = torch.device("cpu")


def extract_batch(batch):
    """Extract images and labels from the loader batch."""

    if isinstance(batch, dict):
        images = batch.get("images", batch.get("image"))
        labels = batch.get("labels", batch.get("label"))
    else:
        images, labels = batch[0], batch[1]

    return images, labels


def main():
    print("Loading GeoConceptNet checkpoint...")

    model, checkpoint = load_geoconceptnet_checkpoint(
        str(CHECKPOINT_PATH)
    )

    model = model.to(DEVICE)
    model.eval()

    print("Loading validation data...")

    batches = load_xai_batches(
        split_name="validation",
        batch_size=1,
    )

    all_results = []
    sample_count = 0

    for batch in batches:
        images, labels = extract_batch(batch)

        images = torch.as_tensor(
            images,
            dtype=torch.float32,
            device=DEVICE,
        )

        labels = torch.as_tensor(
            labels,
            dtype=torch.long,
            device=DEVICE,
        )

        if images.ndim == 3:
            images = images.unsqueeze(0)

        if labels.ndim == 0:
            labels = labels.unsqueeze(0)

        # Evaluate baseline and remove one spectral band at a time.
        result = evaluate_spectral_ablation(
            model=model,
            images=images,
            labels=labels,
        )

        for band_result in result["band_results"]:
            row = {
                "sample_index": sample_count,
                "baseline_accuracy": result["baseline_accuracy"],
                "baseline_confidence": result["baseline_confidence"],
            }

            row.update(band_result)
            all_results.append(row)

        sample_count += len(labels)

        if sample_count % 10 == 0:
            print(f"Processed {sample_count} validation samples")

        if sample_count >= MAX_SAMPLES:
            break

    if not all_results:
        raise RuntimeError(
            "No spectral ablation results were generated."
        )

    # Save detailed per-sample, per-band results.
    df = pd.DataFrame(all_results)

    csv_path = OUTPUT_PATH / "spectral_ablation_validation.csv"
    df.to_csv(csv_path, index=False)

    print(f"\nDetailed results saved: {csv_path}")

    # Aggregate results across validation samples for each band.
    summary = (
        df.groupby("band")
        .agg(
            mean_ablated_accuracy=("ablated_accuracy", "mean"),
            mean_accuracy_drop=("accuracy_drop", "mean"),
            mean_confidence_drop=("mean_confidence_drop", "mean"),
            mean_prediction_change_rate=(
                "prediction_change_rate",
                "mean",
            ),
        )
        .reset_index()
    )

    summary_path = OUTPUT_PATH / "spectral_ablation_summary.csv"
    summary.to_csv(summary_path, index=False)

    print(f"Band summary saved: {summary_path}")

    print("\n" + "=" * 60)
    print("SPECTRAL BAND ABLATION EVALUATION")
    print("=" * 60)

    print(f"Validation samples evaluated: {sample_count}")
    print(f"Spectral bands evaluated: {df['band'].nunique()}")

    print("\nBand-wise summary:")
    print(summary.to_string(index=False))

    print("\nEvaluation completed successfully.")


if __name__ == "__main__":
    main()

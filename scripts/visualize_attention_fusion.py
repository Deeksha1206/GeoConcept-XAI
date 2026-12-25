
import argparse
import csv
import json
import os
from pathlib import Path

import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt

from geoconcept_xai.checkpoint_utils import sha256_file
from geoconcept_xai.models.geoconceptnet import (
    load_geoconceptnet_checkpoint,
)
from geoconcept_xai.explainability.data_loader import (
    load_xai_batches,
)


ROOT = Path(__file__).resolve().parents[1]

DEFAULT_CHECKPOINT = Path(
    os.environ.get(
        "GEOCONCEPTNET_CHECKPOINT",
        ROOT / "checkpoints" / "best_checkpoint.pt",
    )
)

DEFAULT_OUTPUT_DIR = ROOT / "reports" / "explainability" / "attention_fusion"

BAND_NAMES = [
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


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Visualize GeoConceptNet spectral attention, spatial "
            "attention, fusion gates, and cross-attention."
        )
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
        "--samples-per-class",
        type=int,
        default=3,
    )

    parser.add_argument(
        "--split",
        choices=["validation", "test"],
        default="validation",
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
        raise RuntimeError(
            "CUDA was requested, but it is not available."
        )

    return torch.device(device_name)


def extract_batch(batch, device):
    if isinstance(batch, dict):
        images = batch.get("images", batch.get("image"))
        labels = batch.get("labels", batch.get("label"))
    else:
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

    if images.ndim != 4 or images.shape[1] != 13:
        raise ValueError(
            f"Expected images shaped (N,13,H,W), got {images.shape}"
        )

    return images, labels


def visualize_features(
    model,
    image,
    label,
    sample_index,
    output_dir,
):
    model.eval()

    with torch.no_grad():
        output = model(image, return_features=True)

    features = output.features

    if features is None:
        raise RuntimeError(
            "Model did not return intermediate features."
        )

    prediction = output.logits.argmax(dim=1).item()

    probabilities = torch.softmax(output.logits, dim=1)

    confidence = probabilities[0, prediction].item()

    # --------------------------------------------------
    # 1. Spectral band attention
    # --------------------------------------------------

    band_attention = features["band_attention"][0]

    band_scores = (
        band_attention.mean(dim=(1, 2))
        .detach()
        .cpu()
        .numpy()
    )

    if len(band_scores) != len(BAND_NAMES):
        raise ValueError(
            "Band attention length does not match the 13 Sentinel-2 bands."
        )

    # --------------------------------------------------
    # 2. Spatial attention
    # --------------------------------------------------

    spatial_attention = features["spatial_attention"][0, 0]

    spatial_map = F.interpolate(
        spatial_attention.unsqueeze(0).unsqueeze(0),
        size=(64, 64),
        mode="bilinear",
        align_corners=False,
    )[0, 0].detach().cpu().numpy()

    # --------------------------------------------------
    # 3. Fusion gate
    # --------------------------------------------------

    fusion_gate = features["fusion_gate"][0]

    fusion_map = fusion_gate.mean(dim=-1).reshape(16, 16)

    fusion_map = F.interpolate(
        fusion_map.unsqueeze(0).unsqueeze(0),
        size=(64, 64),
        mode="bilinear",
        align_corners=False,
    )[0, 0].detach().cpu().numpy()

    # --------------------------------------------------
    # 4. Cross-attention
    # --------------------------------------------------

    cross_attention = features[
        "fusion_attention_spectral_queries_spatial"
    ][0]

    # Average over attention heads and spectral query tokens.
    attention_map = (
        cross_attention.mean(dim=0).mean(dim=0)
    )

    attention_map = attention_map.reshape(16, 16)

    attention_map = F.interpolate(
        attention_map.unsqueeze(0).unsqueeze(0),
        size=(64, 64),
        mode="bilinear",
        align_corners=False,
    )[0, 0].detach().cpu().numpy()

    # --------------------------------------------------
    # 5. Plot visualizations
    # --------------------------------------------------

    is_correct = label == prediction

    prediction_status = (
        "CORRECT" if is_correct else "INCORRECT"
    )

    fig, axes = plt.subplots(
        2,
        2,
        figsize=(14, 10),
    )

    fig.suptitle(
        f"GeoConceptNet Attention and Fusion\n"
        f"Sample {sample_index} | "
        f"True: {CLASS_NAMES[label]} | "
        f"Predicted: {CLASS_NAMES[prediction]} | "
        f"{prediction_status} | "
        f"Confidence: {confidence:.4f}",
        fontsize=13,
    )

    axes[0, 0].bar(
        BAND_NAMES,
        band_scores,
    )

    axes[0, 0].set_title(
        "Spectral Band Attention"
    )

    axes[0, 0].set_ylabel(
        "Mean Attention"
    )

    axes[0, 0].tick_params(
        axis="x",
        rotation=45,
    )

    axes[0, 1].imshow(
        spatial_map,
        cmap="hot",
    )

    axes[0, 1].set_title(
        "Spatial Attention Map"
    )

    axes[0, 1].axis("off")

    axes[1, 0].imshow(
        fusion_map,
        cmap="viridis",
    )

    axes[1, 0].set_title(
        "Spectral-Spatial Fusion Gate"
    )

    axes[1, 0].axis("off")

    axes[1, 1].imshow(
        attention_map,
        cmap="magma",
    )

    axes[1, 1].set_title(
        "Spectral Queries -> Spatial Keys"
    )

    axes[1, 1].axis("off")

    plt.tight_layout()

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    output_path = output_dir / (
        f"sample_{sample_index:03d}.png"
    )

    plt.savefig(
        output_path,
        dpi=200,
        bbox_inches="tight",
    )

    plt.close(fig)

    print(f"Saved visualization: {output_path}")

    return {
        "sample_index": sample_index,
        "true_class": CLASS_NAMES[label],
        "predicted_class": CLASS_NAMES[prediction],
        "confidence": confidence,
        "correct": is_correct,
        "visualization_path": str(output_path),
    }


def collect_class_balanced_samples(
    model,
    batches,
    samples_per_class,
    device,
):
    selected_samples = {
        class_index: []
        for class_index in range(len(CLASS_NAMES))
    }

    sample_index = 0

    for batch in batches:
        images, labels = extract_batch(batch, device)

        for i in range(images.shape[0]):
            image = images[i:i + 1]

            label = int(labels[i].item())

            if label not in selected_samples:
                sample_index += 1
                continue

            if len(selected_samples[label]) >= samples_per_class:
                sample_index += 1
                continue

            with torch.no_grad():
                output = model(image)

            prediction = output.logits.argmax(
                dim=1
            ).item()

            probabilities = torch.softmax(
                output.logits,
                dim=1,
            )

            confidence = probabilities[
                0, prediction
            ].item()

            selected_samples[label].append({
                "image": image,
                "sample_index": sample_index,
                "true_class": label,
                "prediction": prediction,
                "confidence": confidence,
            })

            sample_index += 1

        if all(
            len(selected_samples[class_index]) >= samples_per_class
            for class_index in selected_samples
        ):
            break

    return selected_samples


def save_summary(summary_rows, output_dir):
    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    summary_path = output_dir / "class_balanced_summary.csv"

    fieldnames = [
        "sample_index",
        "true_class",
        "predicted_class",
        "confidence",
        "correct",
        "visualization_path",
    ]

    with summary_path.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=fieldnames,
        )

        writer.writeheader()
        writer.writerows(summary_rows)

    print(f"Summary CSV saved: {summary_path}")


def main():
    args = parse_args()

    if args.samples_per_class < 1:
        raise ValueError(
            "--samples-per-class must be at least 1."
        )

    checkpoint_sha256 = sha256_file(args.checkpoint)

    if not args.checkpoint.exists():
        raise FileNotFoundError(
            f"Checkpoint not found: {args.checkpoint}\n"
            "Provide --checkpoint or set GEOCONCEPTNET_CHECKPOINT."
        )

    device = resolve_device(args.device)

    print(f"Checkpoint: {args.checkpoint}")
    print(f"Device: {device}")
    print(f"Split: {args.split}")
    print(f"Samples per class: {args.samples_per_class}")

    print("\nLoading trained GeoConceptNet checkpoint...")

    model, checkpoint = load_geoconceptnet_checkpoint(
        str(args.checkpoint)
    )

    model = model.to(device)
    model.eval()

    print("Model loaded successfully.")
    print("Loading approved dataset split...")

    batches = load_xai_batches(
        split_name=args.split,
        batch_size=1,
    )

    print("Collecting class-balanced samples...")

    selected_samples = collect_class_balanced_samples(
        model=model,
        batches=batches,
        samples_per_class=args.samples_per_class,
        device=device,
    )

    summary_rows = []
    total_samples = 0

    print("\nGenerating attention and fusion visualizations...")

    for class_index, samples in selected_samples.items():
        print(
            f"{CLASS_NAMES[class_index]}: "
            f"{len(samples)} samples selected"
        )

        for sample in samples:
            summary = visualize_features(
                model=model,
                image=sample["image"],
                label=sample["true_class"],
                sample_index=sample["sample_index"],
                output_dir=args.output_dir,
            )

            summary_rows.append(summary)
            total_samples += 1

    save_summary(
        summary_rows,
        args.output_dir,
    )

    config = {
        "checkpoint": args.checkpoint.name,
        "checkpoint_sha256": checkpoint_sha256,
        "split": args.split,
        "samples_per_class": args.samples_per_class,
        "device": str(device),
        "total_samples": total_samples,
        "class_names": CLASS_NAMES,
        "band_names": BAND_NAMES,
        "visualization_type": (
            "Model-internal spectral attention, spatial attention, "
            "fusion gate, and cross-attention visualization. "
            "These are not independently validated causal explanations."
        ),
    }

    config_path = args.output_dir / "experiment_config.json"

    config_path.write_text(
        json.dumps(config, indent=2),
        encoding="utf-8",
    )

    print("\nVisualization completed.")
    print(f"Total samples processed: {total_samples}")
    print(f"Images saved in: {args.output_dir}")
    print(f"Experiment config saved: {config_path}")


if __name__ == "__main__":
    main()

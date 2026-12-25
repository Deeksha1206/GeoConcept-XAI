
from pathlib import Path
import csv

import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt

from geoconcept_xai.models.geoconceptnet import (
    load_geoconceptnet_checkpoint,
)
from geoconcept_xai.explainability.data_loader import load_xai_batches


# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

CHECKPOINT_PATH = Path(
    r"C:\Users\Meghana SH\Downloads\GeoConceptNet_Release"
    r"\GeoConceptNet_Release\best_checkpoint.pt"
)

OUTPUT_DIR = Path("reports/explainability/attention_fusion")

DEVICE = torch.device("cpu")

SAMPLES_PER_CLASS = 3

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


# --------------------------------------------------
# DATA EXTRACTION
# --------------------------------------------------

def extract_batch(batch):
    if isinstance(batch, dict):
        images = batch.get("images", batch.get("image"))
        labels = batch.get("labels", batch.get("label"))
    else:
        images, labels = batch[0], batch[1]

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

    return images, labels


# --------------------------------------------------
# ATTENTION AND FUSION VISUALIZATION
# --------------------------------------------------

def visualize_features(
    model,
    image,
    label,
    sample_index,
    prediction=None,
    confidence=None,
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

    confidence = output.probabilities[
        0, prediction
    ].item()

    # ----------------------------------------------
    # 1. Spectral band attention
    # ----------------------------------------------

    band_attention = features["band_attention"][0]

    band_scores = band_attention.mean(
        dim=(1, 2)
    ).cpu().numpy()

    # ----------------------------------------------
    # 2. Spatial attention map
    # ----------------------------------------------

    spatial_attention = features[
        "spatial_attention"
    ][0, 0]

    spatial_map = F.interpolate(
        spatial_attention.unsqueeze(0).unsqueeze(0),
        size=(64, 64),
        mode="bilinear",
        align_corners=False,
    )[0, 0].cpu().numpy()

    # ----------------------------------------------
    # 3. Fusion gate visualization
    # ----------------------------------------------

    fusion_gate = features["fusion_gate"][0]

    fusion_map = fusion_gate.mean(
        dim=-1
    ).reshape(16, 16)

    fusion_map = F.interpolate(
        fusion_map.unsqueeze(0).unsqueeze(0),
        size=(64, 64),
        mode="bilinear",
        align_corners=False,
    )[0, 0].cpu().numpy()

    # ----------------------------------------------
    # 4. Cross-attention visualization
    # ----------------------------------------------

    cross_attention = features[
        "fusion_attention_spectral_queries_spatial"
    ][0]

    # Average across heads and query tokens.
    attention_map = (
        cross_attention.mean(dim=0).mean(dim=0)
    )

    attention_map = attention_map.reshape(16, 16)

    attention_map = F.interpolate(
        attention_map.unsqueeze(0).unsqueeze(0),
        size=(64, 64),
        mode="bilinear",
        align_corners=False,
    )[0, 0].cpu().numpy()

    # ----------------------------------------------
    # 5. Plot all visualizations
    # ----------------------------------------------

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

    # Spectral attention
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

    # Spatial attention
    axes[0, 1].imshow(
        spatial_map,
        cmap="hot",
    )

    axes[0, 1].set_title(
        "Spatial Attention Map"
    )

    axes[0, 1].axis("off")

    # Fusion gate
    axes[1, 0].imshow(
        fusion_map,
        cmap="viridis",
    )

    axes[1, 0].set_title(
        "Spectral-Spatial Fusion Gate"
    )

    axes[1, 0].axis("off")

    # Cross-attention
    axes[1, 1].imshow(
        attention_map,
        cmap="magma",
    )

    axes[1, 1].set_title(
        "Spectral Queries → Spatial Keys"
    )

    axes[1, 1].axis("off")

    plt.tight_layout()

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    output_path = OUTPUT_DIR / (
        f"sample_{sample_index:03d}.png"
    )

    plt.savefig(
        output_path,
        dpi=200,
        bbox_inches="tight",
    )

    plt.close(fig)

    print(
        f"Saved visualization: {output_path}"
    )


# --------------------------------------------------
# CLASS-BALANCED VALIDATION SAMPLING
# --------------------------------------------------

def collect_class_balanced_samples(
    model,
    batches,
    samples_per_class,
):
    selected_samples = {
        class_index: []
        for class_index in range(len(CLASS_NAMES))
    }

    sample_index = 0

    for batch in batches:
        images, labels = extract_batch(batch)

        for i in range(images.shape[0]):

            image = images[i:i + 1]

            label = labels[i].item()

            if label not in selected_samples:
                sample_index += 1
                continue

            if (
                len(selected_samples[label])
                >= samples_per_class
            ):
                sample_index += 1
                continue

            with torch.no_grad():
                output = model(image)

            prediction = output.logits.argmax(
                dim=1
            ).item()

            confidence = output.probabilities[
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
            len(selected_samples[class_index])
            >= samples_per_class
            for class_index in selected_samples
        ):
            break

    return selected_samples


# --------------------------------------------------
# SAVE CSV SUMMARY
# --------------------------------------------------

def save_summary(summary_rows):

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    summary_path = OUTPUT_DIR / (
        "class_balanced_summary.csv"
    )

    fieldnames = [
        "sample_index",
        "true_class",
        "predicted_class",
        "confidence",
        "correct",
    ]

    with open(
        summary_path,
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

    print(
        f"Summary CSV saved: {summary_path}"
    )


# --------------------------------------------------
# MAIN
# --------------------------------------------------

def main():

    print(
        "Loading trained GeoConceptNet checkpoint..."
    )

    model, checkpoint = (
        load_geoconceptnet_checkpoint(
            CHECKPOINT_PATH
        )
    )

    model = model.to(DEVICE)

    model.eval()

    print(
        "Model loaded successfully."
    )

    print(
        "Loading validation samples..."
    )

    batches = load_xai_batches(
        split_name="validation",
        batch_size=1,
    )

    print(
        "Collecting class-balanced samples..."
    )

    selected_samples = (
        collect_class_balanced_samples(
            model,
            batches,
            SAMPLES_PER_CLASS,
        )
    )

    summary_rows = []

    total_samples = 0

    print(
        "\nGenerating visualizations..."
    )

    for class_index, samples in (
        selected_samples.items()
    ):

        print(
            f"{CLASS_NAMES[class_index]}: "
            f"{len(samples)} samples"
        )

        for sample in samples:

            visualize_features(
                model=model,
                image=sample["image"],
                label=sample["true_class"],
                sample_index=sample["sample_index"],
                prediction=sample["prediction"],
                confidence=sample["confidence"],
            )

            summary_rows.append({
                "sample_index": sample["sample_index"],
                "true_class": CLASS_NAMES[
                    sample["true_class"]
                ],
                "predicted_class": CLASS_NAMES[
                    sample["prediction"]
                ],
                "confidence": sample["confidence"],
                "correct": (
                    sample["true_class"]
                    == sample["prediction"]
                ),
            })

            total_samples += 1

    save_summary(summary_rows)

    print(
        "\nClass-balanced visualization completed."
    )

    print(
        f"Total samples processed: {total_samples}"
    )

    print(
        f"Images saved in: {OUTPUT_DIR}"
    )


if __name__ == "__main__":
    main()

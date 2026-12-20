
from pathlib import Path
import csv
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

# Project paths
PROJECT_ROOT = Path(__file__).resolve().parents[1]

CHECKPOINT_PATH = Path(
    r"C:\Users\Meghana SH\Downloads\GeoConceptNet_Release"
    r"\GeoConceptNet_Release\best_checkpoint.pt"
)

OUTPUT_DIR = PROJECT_ROOT / "reports" / "explainability"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Sentinel-2 band order
BANDS = [
    "B01", "B02", "B03", "B04", "B05",
    "B06", "B07", "B08", "B8A", "B09",
    "B10", "B11", "B12",
]

NUM_IMAGES = 50
IG_STEPS = 100

# Load trained model
model, checkpoint = load_geoconceptnet_checkpoint(
    CHECKPOINT_PATH
)
model.eval()

# Initialize Integrated Gradients
ig_explainer = GeoConceptIntegratedGradients(model)

# Load validation images only
validation_batches = load_xai_batches(
    split_name="validation",
    batch_size=1,
)

band_scores = torch.zeros(13)
processed_images = 0

print("Starting IG band importance analysis...")

class_names = [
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

selected_classes = set()

for inputs, labels, paths in validation_batches:

    label = int(labels[0])

    if label in selected_classes:
        continue

    inputs = torch.as_tensor(inputs).float()
    labels = torch.as_tensor(labels)

    attributions, class_idx, delta = ig_explainer.generate(
        input_tensor=inputs,
        class_idx=None,
        n_steps=IG_STEPS,
    )

    image_band_scores = attributions.abs().mean(
        dim=(0, 2, 3)
    )

    band_scores += image_band_scores.cpu()
    selected_classes.add(label)

    print(
        f"Class: {class_names[label]} | "
        f"Image: {Path(paths[0]).name} | "
        f"Predicted: {class_names[class_idx]} | "
        f"IG delta: {delta.item():.6f}"
    )

    if len(selected_classes) == 10:
        break

    processed_images = len(selected_classes)

    inputs = torch.as_tensor(inputs).float()
    labels = torch.as_tensor(labels)

    # Explain the model's predicted class
    attributions, class_idx, delta = ig_explainer.generate(
        input_tensor=inputs,
        class_idx=None,
        n_steps=IG_STEPS,
    )

    # Average absolute attribution over spatial dimensions
    # Result shape: (13,)
    image_band_scores = attributions.abs().mean(
        dim=(0, 2, 3)
    )

    band_scores += image_band_scores.cpu()

    processed_images += 1

    print(
        f"Image {processed_images}/{NUM_IMAGES}: "
        f"{Path(paths[0]).name} | "
        f"True label: {labels[0]} | "
        f"Explained class: {class_idx} | "
        f"IG delta: {delta.item():.6f}"
    )

# Average importance across processed images
band_scores /= processed_images

# Sort bands by importance
ranking = sorted(
    zip(BANDS, band_scores.tolist()),
    key=lambda item: item[1],
    reverse=True,
)

# Save CSV
csv_path = OUTPUT_DIR / "ig_band_importance.csv"

with open(csv_path, "w", newline="") as file:
    writer = csv.writer(file)

    writer.writerow([
        "Rank",
        "Band",
        "Mean_Absolute_Attribution",
    ])

    for rank, (band, score) in enumerate(
        ranking, start=1
    ):
        writer.writerow([rank, band, score])

# Generate bar chart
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

chart_path = OUTPUT_DIR / "ig_band_importance.png"
plt.savefig(chart_path, dpi=300)
plt.close()

print("\nBand Importance Ranking:")

for rank, (band, score) in enumerate(
    ranking, start=1
):
    print(f"{rank}. {band}: {score:.6f}")

print("\nAnalysis completed.")
print("CSV:", csv_path)
print("Chart:", chart_path)

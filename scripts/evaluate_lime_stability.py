
import csv
from pathlib import Path

import numpy as np
import torch
from scipy.stats import spearmanr
from skimage.segmentation import slic

from geoconcept_xai.models.geoconceptnet import (
    load_geoconceptnet_checkpoint,
)
from geoconcept_xai.explainability.data_loader import (
    load_xai_batches,
)
from geoconcept_xai.explainability.lime_explainer import (
    GeoConceptLIME,
)


# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

CHECKPOINT_PATH = (
    r"C:\Users\Meghana SH\Downloads\GeoConceptNet_Release"
    r"\GeoConceptNet_Release\best_checkpoint.pt"
)

OUTPUT_PATH = Path(
    "reports/explainability/lime_stability_evaluation.csv"
)

NUM_IMAGES = 5
LIME_SAMPLES = 500
LIME_RUNS = 3
NOISE_STD = 0.01
NUM_SEGMENTS = 50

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

    return images, labels


# --------------------------------------------------
# MODEL PREDICTION
# --------------------------------------------------

def get_prediction(model, image):
    model.eval()

    with torch.no_grad():
        output = model(image)
        probabilities = output.probabilities

        prediction = probabilities.argmax(dim=1).item()
        confidence = probabilities[0, prediction].item()

    return prediction, confidence


# --------------------------------------------------
# FIXED SLIC SEGMENTATION
# --------------------------------------------------

def create_fixed_segmentation(image):
    """
    Create one segmentation from the original image.
    The same segmentation will be reused for original
    and noisy LIME explanations.
    """

    image_array = image.detach().cpu().numpy()[0]
    image_array = np.transpose(image_array, (1, 2, 0))

    segments = slic(
        image_array[:, :, :3],
        n_segments=NUM_SEGMENTS,
        compactness=10,
        start_label=0,
        channel_axis=-1,
    )

    return segments.astype(np.int32)


# --------------------------------------------------
# EXTRACT SUPERPIXEL WEIGHTS
# --------------------------------------------------

def extract_lime_weights(
    explainer,
    image,
    class_idx,
    segments,
):
    explanation, local_map, returned_segments, explained_class = (
        explainer.generate(
            image,
            class_idx=class_idx,
            segments=segments,
        )
    )

    # Number of segments in the fixed segmentation.
    num_segments = int(np.max(segments)) + 1

    local_weights = explanation.local_exp[explained_class]

    weights = np.zeros(
        num_segments,
        dtype=np.float32,
    )

    for segment_id, importance in local_weights:
        if 0 <= segment_id < num_segments:
            weights[segment_id] = importance

    return weights


# --------------------------------------------------
# SIMILARITY METRICS
# --------------------------------------------------

def cosine_similarity(vector_a, vector_b):
    norm_a = np.linalg.norm(vector_a)
    norm_b = np.linalg.norm(vector_b)

    if norm_a == 0 or norm_b == 0:
        return 0.0

    return float(
        np.dot(vector_a, vector_b) / (norm_a * norm_b)
    )


def spearman_similarity(vector_a, vector_b):
    result = spearmanr(vector_a, vector_b)
    correlation = result.statistic

    if not np.isfinite(correlation):
        return 0.0

    return float(correlation)


# --------------------------------------------------
# LIME STABILITY EVALUATION
# --------------------------------------------------

def evaluate_lime_stability(
    model,
    image,
    true_class,
    image_index,
    device,
):
    model.eval()

    original_prediction, original_confidence = get_prediction(
        model,
        image,
    )

    # Add small Gaussian noise to all 13 spectral bands.
    torch.manual_seed(2026 + image_index)

    noise = torch.randn_like(image) * NOISE_STD
    perturbed_image = image + noise

    perturbed_prediction, perturbed_confidence = get_prediction(
        model,
        perturbed_image,
    )

    target_class = original_prediction

    # IMPORTANT:
    # Generate segmentation once from original image.
    # Reuse it for all explanations.
    fixed_segments = create_fixed_segmentation(image)

    num_actual_segments = len(np.unique(fixed_segments))

    print(
        f"Image {image_index}: Fixed segmentation created "
        f"with {num_actual_segments} regions."
    )

    lime_original = GeoConceptLIME(
        model,
        num_samples=LIME_SAMPLES,
    )

    lime_perturbed = GeoConceptLIME(
        model,
        num_samples=LIME_SAMPLES,
    )

    original_weight_runs = []
    perturbed_weight_runs = []

    print(
        f"Image {image_index}: Generating "
        f"{LIME_RUNS} original explanations..."
    )

    for run in range(LIME_RUNS):
        weights = extract_lime_weights(
            lime_original,
            image,
            target_class,
            fixed_segments,
        )

        original_weight_runs.append(weights)

    print(
        f"Image {image_index}: Generating "
        f"{LIME_RUNS} perturbed explanations..."
    )

    for run in range(LIME_RUNS):
        weights = extract_lime_weights(
            lime_perturbed,
            perturbed_image,
            target_class,
            fixed_segments,
        )

        perturbed_weight_runs.append(weights)

    cosine_scores = []
    spearman_scores = []

    # Compare each original explanation with each noisy explanation.
    for original_weights in original_weight_runs:
        for perturbed_weights in perturbed_weight_runs:

            cosine_scores.append(
                cosine_similarity(
                    original_weights,
                    perturbed_weights,
                )
            )

            spearman_scores.append(
                spearman_similarity(
                    original_weights,
                    perturbed_weights,
                )
            )

    mean_original_weights = np.mean(
        original_weight_runs,
        axis=0,
    )

    mean_perturbed_weights = np.mean(
        perturbed_weight_runs,
        axis=0,
    )

    return {
        "image_index": image_index,
        "true_class": true_class,
        "original_prediction": original_prediction,
        "perturbed_prediction": perturbed_prediction,
        "original_confidence": original_confidence,
        "perturbed_confidence": perturbed_confidence,
        "prediction_consistent": (
            original_prediction == perturbed_prediction
        ),
        "mean_cosine_similarity": float(
            np.mean(cosine_scores)
        ),
        "mean_spearman_correlation": float(
            np.mean(spearman_scores)
        ),
        "noise_std": NOISE_STD,
        "lime_samples": LIME_SAMPLES,
        "lime_runs": LIME_RUNS,
        "superpixel_count": num_actual_segments,
    }


# --------------------------------------------------
# MAIN
# --------------------------------------------------

def main():
    print("Loading trained GeoConceptNet checkpoint...")

    model, checkpoint = load_geoconceptnet_checkpoint(
        CHECKPOINT_PATH
    )

    model.eval()

    device = next(model.parameters()).device

    print("Model loaded successfully.")
    print("Loading validation samples...")

    loader = load_xai_batches(
        split_name="validation",
        batch_size=1,
    )

    results = []

    print("\nStarting LIME stability evaluation...")

    for image_index, batch in enumerate(loader):

        if image_index >= NUM_IMAGES:
            break

        images, labels = extract_batch(batch)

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

        image = images[:1]
        true_class = int(labels[0].item())

        print(f"\nEvaluating image {image_index + 1}")

        metrics = evaluate_lime_stability(
            model=model,
            image=image,
            true_class=true_class,
            image_index=image_index + 1,
            device=device,
        )

        results.append(metrics)

        print(f"True Class: {CLASS_NAMES[true_class]}")

        print(
            f"Original Prediction: "
            f"{CLASS_NAMES[metrics['original_prediction']]}"
        )

        print(
            f"Perturbed Prediction: "
            f"{CLASS_NAMES[metrics['perturbed_prediction']]}"
        )

        print(
            f"Cosine Similarity: "
            f"{metrics['mean_cosine_similarity']:.4f}"
        )

        print(
            f"Spearman Correlation: "
            f"{metrics['mean_spearman_correlation']:.4f}"
        )

        print(
            f"Prediction Consistent: "
            f"{metrics['prediction_consistent']}"
        )

    if not results:
        raise RuntimeError(
            "No validation images were evaluated."
        )

    # --------------------------------------------------
    # SAVE CSV
    # --------------------------------------------------

    OUTPUT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with OUTPUT_PATH.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=results[0].keys(),
        )

        writer.writeheader()
        writer.writerows(results)

    # --------------------------------------------------
    # SUMMARY
    # --------------------------------------------------

    mean_cosine = np.mean([
        row["mean_cosine_similarity"]
        for row in results
    ])

    mean_spearman = np.mean([
        row["mean_spearman_correlation"]
        for row in results
    ])

    prediction_consistency = np.mean([
        row["prediction_consistent"]
        for row in results
    ])

    print("\nLIME Stability Evaluation Summary")
    print("---------------------------------")
    print(f"Images Evaluated: {len(results)}")
    print(f"Mean Cosine Similarity: {mean_cosine:.4f}")
    print(
        f"Mean Spearman Correlation: "
        f"{mean_spearman:.4f}"
    )
    print(
        f"Prediction Consistency: "
        f"{prediction_consistency:.2%}"
    )

    print(f"\nSaved results to: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()

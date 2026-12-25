
import csv
from pathlib import Path

import numpy as np
import torch

from geoconcept_xai.models.geoconceptnet import (
    load_geoconceptnet_checkpoint,
)

from geoconcept_xai.explainability.data_loader import (
    load_xai_batches,
)

from geoconcept_xai.explainability.integrated_gradients import (
    GeoConceptIntegratedGradients,
)


# ============================================================
# CONFIGURATION
# ============================================================

CHECKPOINT_PATH = (
    r"C:\Users\Meghana SH\Downloads\GeoConceptNet_Release"
    r"\GeoConceptNet_Release\best_checkpoint.pt"
)

OUTPUT_PATH = Path(
    "reports/explainability/faithfulness_evaluation.csv"
)

SAMPLES_PER_CLASS = 3
NUM_CLASSES = 10

IG_STEPS = 30
EVALUATION_STEPS = 20
RANDOM_RUNS = 5

BASELINE_VALUE = 0.0
RANDOM_SEED = 2026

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


# ============================================================
# DATA EXTRACTION
# ============================================================

def extract_batch(batch):

    if isinstance(batch, dict):

        images = batch.get(
            "images",
            batch.get("image"),
        )

        labels = batch.get(
            "labels",
            batch.get("label"),
        )

    else:

        images = batch[0]
        labels = batch[1]

    return images, labels


def convert_batch(images, labels, device):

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

    return images, labels


# ============================================================
# MODEL PREDICTION
# ============================================================

def get_target_confidence(
    model,
    image,
    target_class,
):

    model.eval()

    with torch.no_grad():

        output = model(image)

        probabilities = output.probabilities

        confidence = probabilities[
            0,
            target_class,
        ].item()

    return float(confidence)


def get_prediction(
    model,
    image,
):

    model.eval()

    with torch.no_grad():

        output = model(image)

        probabilities = output.probabilities

        predicted_class = probabilities.argmax(
            dim=1
        ).item()

        confidence = probabilities[
            0,
            predicted_class,
        ].item()

    return predicted_class, float(confidence)


# ============================================================
# ATTRIBUTION TO SPATIAL IMPORTANCE
# ============================================================

def attribution_to_pixel_scores(
    attributions,
):

    # Attribution shape: [1, 13, 64, 64]
    # Average absolute attribution across spectral bands.

    scores = attributions.abs().mean(
        dim=1
    )

    # Shape: [1, 64, 64]
    scores = scores.squeeze(0)

    scores = scores.detach().cpu().numpy()

    return scores.reshape(-1)


# ============================================================
# DELETION AND INSERTION CURVES
# ============================================================

def evaluate_curve(
    model,
    image,
    pixel_order,
    target_class,
    mode,
):

    image = image.detach()

    # Original image shape: [1, 13, 64, 64]
    _, channels, height, width = image.shape

    total_pixels = height * width

    step_size = max(
        1,
        total_pixels // EVALUATION_STEPS,
    )

    baseline = torch.full_like(
        image,
        BASELINE_VALUE,
    )

    if mode == "deletion":

        modified_image = image.clone()

    elif mode == "insertion":

        modified_image = baseline.clone()

    else:

        raise ValueError(
            "mode must be deletion or insertion"
        )

    confidence_curve = []

    # Initial confidence.
    confidence_curve.append(
        get_target_confidence(
            model,
            modified_image,
            target_class,
        )
    )

    for step in range(
        EVALUATION_STEPS
    ):

        start = step * step_size

        end = min(
            start + step_size,
            total_pixels,
        )

        if start >= total_pixels:
            break

        selected_pixels = pixel_order[
            start:end
        ]

        mask = torch.zeros(
            total_pixels,
            dtype=torch.bool,
            device=image.device,
        )

        selected_pixels = np.asarray(selected_pixels).copy()
        mask[selected_pixels] = True

        mask = mask.reshape(
            1,
            1,
            height,
            width,
        )

        mask = mask.expand(
            1,
            channels,
            height,
            width,
        )

        if mode == "deletion":

            modified_image = torch.where(
                mask,
                baseline,
                modified_image,
            )

        else:

            modified_image = torch.where(
                mask,
                image,
                modified_image,
            )

        confidence = get_target_confidence(
            model,
            modified_image,
            target_class,
        )

        confidence_curve.append(
            confidence
        )

    # Ensure the final step covers all pixels.
    if len(confidence_curve) < EVALUATION_STEPS + 1:

        if mode == "deletion":

            modified_image = baseline.clone()

        else:

            modified_image = image.clone()

        confidence_curve.append(
            get_target_confidence(
                model,
                modified_image,
                target_class,
            )
        )

    confidence_curve = np.asarray(
        confidence_curve,
        dtype=np.float64,
    )

    auc = np.trapezoid(
        confidence_curve
    ) / (
        len(confidence_curve) - 1
    )

    return float(auc), confidence_curve


# ============================================================
# RANDOM BASELINE
# ============================================================

def evaluate_random_baseline(
    model,
    image,
    target_class,
    total_pixels,
    image_index,
):

    random_deletion_aucs = []

    random_insertion_aucs = []

    for run in range(
        RANDOM_RUNS
    ):

        rng = np.random.default_rng(
            RANDOM_SEED
            + image_index
            + run
        )

        random_order = rng.permutation(
            total_pixels
        )

        deletion_auc, _ = evaluate_curve(
            model=model,
            image=image,
            pixel_order=random_order,
            target_class=target_class,
            mode="deletion",
        )

        insertion_auc, _ = evaluate_curve(
            model=model,
            image=image,
            pixel_order=random_order,
            target_class=target_class,
            mode="insertion",
        )

        random_deletion_aucs.append(
            deletion_auc
        )

        random_insertion_aucs.append(
            insertion_auc
        )

    return (
        float(np.mean(random_deletion_aucs)),
        float(np.mean(random_insertion_aucs)),
        float(np.std(random_deletion_aucs)),
        float(np.std(random_insertion_aucs)),
    )


# ============================================================
# EVALUATE ONE IMAGE
# ============================================================

def evaluate_image(
    model,
    ig_explainer,
    image,
    true_class,
    image_index,
):

    predicted_class, original_confidence = (
        get_prediction(
            model,
            image,
        )
    )

    # Explain the class predicted by the model.
    attributions, target_class, convergence_delta = (
        ig_explainer.generate(
            image,
            class_idx=predicted_class,
            n_steps=IG_STEPS,
        )
    )

    pixel_scores = attribution_to_pixel_scores(
        attributions
    )

    # High importance pixels first.
    ig_order = np.argsort(
        pixel_scores
    )[::-1]

    total_pixels = image.shape[-2] * image.shape[-1]

    # IG deletion.
    ig_deletion_auc, ig_deletion_curve = (
        evaluate_curve(
            model=model,
            image=image,
            pixel_order=ig_order,
            target_class=target_class,
            mode="deletion",
        )
    )

    # IG insertion.
    ig_insertion_auc, ig_insertion_curve = (
        evaluate_curve(
            model=model,
            image=image,
            pixel_order=ig_order,
            target_class=target_class,
            mode="insertion",
        )
    )

    # Random baseline.
    (
        random_deletion_auc,
        random_insertion_auc,
        random_deletion_std,
        random_insertion_std,
    ) = evaluate_random_baseline(
        model=model,
        image=image,
        target_class=target_class,
        total_pixels=total_pixels,
        image_index=image_index,
    )

    return {
        "image_index": image_index,
        "true_class": true_class,
        "true_class_name": CLASS_NAMES[true_class],
        "predicted_class": predicted_class,
        "predicted_class_name": CLASS_NAMES[predicted_class],
        "prediction_correct": (
            predicted_class == true_class
        ),
        "original_confidence": original_confidence,
        "ig_deletion_auc": ig_deletion_auc,
        "random_deletion_auc": random_deletion_auc,
        "random_deletion_std": random_deletion_std,
        "ig_insertion_auc": ig_insertion_auc,
        "random_insertion_auc": random_insertion_auc,
        "random_insertion_std": random_insertion_std,
        "ig_deletion_advantage": (
            random_deletion_auc
            - ig_deletion_auc
        ),
        "ig_insertion_advantage": (
            random_insertion_auc
            - ig_insertion_auc
        ),
        "ig_convergence_delta": float(
            convergence_delta.reshape(-1)[0].item()
        ),
        "ig_steps": IG_STEPS,
        "evaluation_steps": EVALUATION_STEPS,
        "random_runs": RANDOM_RUNS,
    }


# ============================================================
# MAIN
# ============================================================

def main():

    print(
        "Loading trained GeoConceptNet checkpoint..."
    )

    model, checkpoint = (
        load_geoconceptnet_checkpoint(
            CHECKPOINT_PATH
        )
    )

    model.eval()

    device = next(
        model.parameters()
    ).device

    print(
        "Model loaded successfully."
    )

    print(
        "Device:",
        device,
    )

    print(
        "\nLoading validation samples..."
    )

    loader = load_xai_batches(
        split_name="validation",
        batch_size=1,
    )

    # Collect equal number of samples from each class.
    class_samples = {
        class_idx: []
        for class_idx in range(NUM_CLASSES)
    }

    for batch in loader:

        images, labels = extract_batch(
            batch
        )

        images, labels = convert_batch(
            images,
            labels,
            device,
        )

        for i in range(
            images.shape[0]
        ):

            class_idx = int(
                labels[i].item()
            )

            if class_idx not in class_samples:
                continue

            if len(
                class_samples[class_idx]
            ) < SAMPLES_PER_CLASS:

                class_samples[class_idx].append(
                    images[i:i + 1].detach()
                )

        if all(
            len(class_samples[class_idx])
            >= SAMPLES_PER_CLASS
            for class_idx in range(NUM_CLASSES)
        ):

            break

    print(
        "\nClass-balanced sample selection:"
    )

    for class_idx in range(
        NUM_CLASSES
    ):

        print(
            f"{CLASS_NAMES[class_idx]}: "
            f"{len(class_samples[class_idx])} images"
        )

    if any(
        len(class_samples[class_idx])
        < SAMPLES_PER_CLASS
        for class_idx in range(NUM_CLASSES)
    ):

        raise RuntimeError(
            "Not enough validation samples in one or more classes."
        )

    ig_explainer = (
        GeoConceptIntegratedGradients(
            model
        )
    )

    results = []

    image_index = 0

    print(
        "\nStarting class-balanced faithfulness evaluation..."
    )

    for class_idx in range(
        NUM_CLASSES
    ):

        print(
            f"\nEvaluating class: "
            f"{CLASS_NAMES[class_idx]}"
        )

        for image in class_samples[class_idx]:

            image_index += 1

            # True label corresponds to the selected validation class.
            true_class = class_idx

            metrics = evaluate_image(
                model=model,
                ig_explainer=ig_explainer,
                image=image,
                true_class=true_class,
                image_index=image_index,
            )

            results.append(
                metrics
            )

            print(
                f"Image {image_index}: "
                f"True={metrics['true_class_name']}, "
                f"Predicted={metrics['predicted_class_name']}, "
                f"IG Del={metrics['ig_deletion_auc']:.4f}, "
                f"Random Del={metrics['random_deletion_auc']:.4f}, "
                f"IG Ins={metrics['ig_insertion_auc']:.4f}, "
                f"Random Ins={metrics['random_insertion_auc']:.4f}"
            )

    # --------------------------------------------------------
    # SAVE CSV
    # --------------------------------------------------------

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

        writer.writerows(
            results
        )

    # --------------------------------------------------------
    # SUMMARY
    # --------------------------------------------------------

    mean_ig_deletion = np.mean([
        row["ig_deletion_auc"]
        for row in results
    ])

    mean_random_deletion = np.mean([
        row["random_deletion_auc"]
        for row in results
    ])

    mean_ig_insertion = np.mean([
        row["ig_insertion_auc"]
        for row in results
    ])

    mean_random_insertion = np.mean([
        row["random_insertion_auc"]
        for row in results
    ])

    mean_deletion_advantage = np.mean([
        row["ig_deletion_advantage"]
        for row in results
    ])

    mean_insertion_advantage = np.mean([
        row["ig_insertion_advantage"]
        for row in results
    ])

    prediction_accuracy = np.mean([
        row["prediction_correct"]
        for row in results
    ])

    print(
        "\nClass-Balanced Faithfulness Summary"
    )

    print(
        "----------------------------------"
    )

    print(
        f"Images Evaluated: {len(results)}"
    )

    print(
        f"Classes Evaluated: {NUM_CLASSES}"
    )

    print(
        f"Images Per Class: {SAMPLES_PER_CLASS}"
    )

    print(
        f"Prediction Accuracy: {prediction_accuracy:.2%}"
    )

    print(
        f"Mean IG Deletion AUC: "
        f"{mean_ig_deletion:.4f}"
    )

    print(
        f"Mean Random Deletion AUC: "
        f"{mean_random_deletion:.4f}"
    )

    print(
        f"Mean Deletion Advantage: "
        f"{mean_deletion_advantage:.4f}"
    )

    print(
        f"Mean IG Insertion AUC: "
        f"{mean_ig_insertion:.4f}"
    )

    print(
        f"Mean Random Insertion AUC: "
        f"{mean_random_insertion:.4f}"
    )

    print(
        f"Mean Insertion Advantage: "
        f"{mean_insertion_advantage:.4f}"
    )

    print(
        f"\nSaved results to: {OUTPUT_PATH}"
    )


if __name__ == "__main__":
    main()


import argparse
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

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DEFAULT_CHECKPOINT = (
    PROJECT_ROOT / "checkpoints" / "best_checkpoint.pt"
)

DEFAULT_OUTPUT = (
    PROJECT_ROOT
    / "reports"
    / "explainability"
    / "faithfulness_evaluation.csv"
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


def parse_args():
    parser = argparse.ArgumentParser(
        description="Evaluate Integrated Gradients faithfulness."
    )

    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=DEFAULT_CHECKPOINT,
        help="Path to trained GeoConceptNet checkpoint.",
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT,
        help="Path for evaluation CSV.",
    )

    parser.add_argument(
        "--samples-per-class",
        type=int,
        default=SAMPLES_PER_CLASS,
    )

    parser.add_argument(
        "--ig-steps",
        type=int,
        default=IG_STEPS,
    )

    parser.add_argument(
        "--evaluation-steps",
        type=int,
        default=EVALUATION_STEPS,
    )

    parser.add_argument(
        "--random-runs",
        type=int,
        default=RANDOM_RUNS,
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=RANDOM_SEED,
    )

    return parser.parse_args()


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
    # Mean absolute attribution across spectral bands.
    scores = attributions.abs().mean(dim=1)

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
    evaluation_steps,
):
    image = image.detach()

    _, channels, height, width = image.shape

    total_pixels = height * width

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

    confidence_curve.append(
        get_target_confidence(
            model,
            modified_image,
            target_class,
        )
    )

    for step in range(evaluation_steps):
        start = step * total_pixels // evaluation_steps
        end = (step + 1) * total_pixels // evaluation_steps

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

        selected_pixels = np.asarray(
            selected_pixels
        ).copy()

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

        confidence_curve.append(confidence)

    confidence_curve = np.asarray(
        confidence_curve,
        dtype=np.float64,
    )

    # Normalize AUC to the number of curve intervals.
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
    random_runs,
    random_seed,
    evaluation_steps,
):
    random_deletion_aucs = []
    random_insertion_aucs = []

    for run in range(random_runs):
        rng = np.random.default_rng(
            random_seed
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
            evaluation_steps=evaluation_steps,
        )

        insertion_auc, _ = evaluate_curve(
            model=model,
            image=image,
            pixel_order=random_order,
            target_class=target_class,
            mode="insertion",
            evaluation_steps=evaluation_steps,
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
    ig_steps,
    evaluation_steps,
    random_runs,
    random_seed,
):
    predicted_class, original_confidence = (
        get_prediction(
            model,
            image,
        )
    )

    # Explain the model's predicted class.
    attributions, target_class, convergence_delta = (
        ig_explainer.generate(
            image,
            class_idx=predicted_class,
            n_steps=ig_steps,
        )
    )

    pixel_scores = attribution_to_pixel_scores(
        attributions
    )

    # Highest absolute importance first.
    ig_order = np.argsort(
        pixel_scores
    )[::-1]

    total_pixels = (
        image.shape[-2]
        * image.shape[-1]
    )

    ig_deletion_auc, _ = (
        evaluate_curve(
            model=model,
            image=image,
            pixel_order=ig_order,
            target_class=target_class,
            mode="deletion",
            evaluation_steps=evaluation_steps,
        )
    )

    ig_insertion_auc, _ = (
        evaluate_curve(
            model=model,
            image=image,
            pixel_order=ig_order,
            target_class=target_class,
            mode="insertion",
            evaluation_steps=evaluation_steps,
        )
    )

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
        random_runs=random_runs,
        random_seed=random_seed,
        evaluation_steps=evaluation_steps,
    )

    return {
        "image_index": image_index,
        "true_class": true_class,
        "true_class_name": CLASS_NAMES[true_class],
        "predicted_class": predicted_class,
        "predicted_class_name": CLASS_NAMES[predicted_class],
        "prediction_correct": predicted_class == true_class,
        "original_confidence": original_confidence,
        "ig_deletion_auc": ig_deletion_auc,
        "random_deletion_auc": random_deletion_auc,
        "random_deletion_std": random_deletion_std,
        "ig_insertion_auc": ig_insertion_auc,
        "random_insertion_auc": random_insertion_auc,
        "random_insertion_std": random_insertion_std,
        "ig_deletion_advantage": (
            random_deletion_auc - ig_deletion_auc
        ),
        "ig_insertion_advantage": (
            random_insertion_auc - ig_insertion_auc
        ),
        "ig_convergence_delta": float(
            convergence_delta.reshape(-1)[0].item()
        ),
        "ig_steps": ig_steps,
        "evaluation_steps": evaluation_steps,
        "random_runs": random_runs,
    }


# ============================================================
# MAIN
# ============================================================

def main():
    args = parse_args()

    if not args.checkpoint.exists():
        raise FileNotFoundError(
            f"Checkpoint not found: {args.checkpoint}"
        )

    if args.samples_per_class < 1:
        raise ValueError(
            "samples-per-class must be at least 1"
        )

    if args.ig_steps < 1:
        raise ValueError(
            "ig-steps must be at least 1"
        )

    if args.evaluation_steps < 1:
        raise ValueError(
            "evaluation-steps must be at least 1"
        )

    if args.random_runs < 1:
        raise ValueError(
            "random-runs must be at least 1"
        )

    print(
        "Loading trained GeoConceptNet checkpoint..."
    )

    model, checkpoint = (
        load_geoconceptnet_checkpoint(
            str(args.checkpoint)
        )
    )

    model.eval()

    device = next(
        model.parameters()
    ).device

    class_names = checkpoint["metadata"]["class_names"]

    if len(class_names) != NUM_CLASSES:
        raise ValueError(
            f"Expected {NUM_CLASSES} classes, "
            f"found {len(class_names)}"
        )

    print("Model loaded successfully.")
    print("Device:", device)
    print("Class order:", class_names)

    print("\nLoading validation samples...")

    loader = load_xai_batches(
        split_name="validation",
        batch_size=1,
    )

    class_samples = {
        class_idx: []
        for class_idx in range(NUM_CLASSES)
    }

    for batch in loader:
        images, labels = extract_batch(batch)

        images, labels = convert_batch(
            images,
            labels,
            device,
        )

        for i in range(images.shape[0]):
            class_idx = int(
                labels[i].item()
            )

            if class_idx not in class_samples:
                continue

            if len(class_samples[class_idx]) < args.samples_per_class:
                class_samples[class_idx].append(
                    images[i:i + 1].detach()
                )

        if all(
            len(class_samples[class_idx])
            >= args.samples_per_class
            for class_idx in range(NUM_CLASSES)
        ):
            break

    print("\nClass-balanced sample selection:")

    for class_idx in range(NUM_CLASSES):
        print(
            f"{class_names[class_idx]}: "
            f"{len(class_samples[class_idx])} images"
        )

    if any(
        len(class_samples[class_idx])
        < args.samples_per_class
        for class_idx in range(NUM_CLASSES)
    ):
        raise RuntimeError(
            "Not enough validation samples in one or more classes."
        )

    ig_explainer = GeoConceptIntegratedGradients(
        model
    )

    results = []
    image_index = 0

    print(
        "\nStarting class-balanced faithfulness evaluation..."
    )

    for class_idx in range(NUM_CLASSES):
        print(
            f"\nEvaluating class: "
            f"{class_names[class_idx]}"
        )

        for image in class_samples[class_idx]:
            image_index += 1

            true_class = class_idx

            metrics = evaluate_image(
                model=model,
                ig_explainer=ig_explainer,
                image=image,
                true_class=true_class,
                image_index=image_index,
                ig_steps=args.ig_steps,
                evaluation_steps=args.evaluation_steps,
                random_runs=args.random_runs,
                random_seed=args.seed,
            )

            metrics["true_class_name"] = class_names[
                metrics["true_class"]
            ]

            metrics["predicted_class_name"] = class_names[
                metrics["predicted_class"]
            ]

            results.append(metrics)

            print(
                f"Image {image_index}: "
                f"True={metrics['true_class_name']}, "
                f"Predicted={metrics['predicted_class_name']}, "
                f"IG Del={metrics['ig_deletion_auc']:.4f}, "
                f"Random Del={metrics['random_deletion_auc']:.4f}, "
                f"IG Ins={metrics['ig_insertion_auc']:.4f}, "
                f"Random Ins={metrics['random_insertion_auc']:.4f}"
            )

    # ========================================================
    # SAVE CSV
    # ========================================================

    args.output.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with args.output.open(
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

    # ========================================================
    # SUMMARY
    # ========================================================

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

    print("\nClass-Balanced Faithfulness Summary")
    print("----------------------------------")
    print(f"Images Evaluated: {len(results)}")
    print(f"Classes Evaluated: {NUM_CLASSES}")
    print(f"Images Per Class: {args.samples_per_class}")
    print(f"Prediction Accuracy: {prediction_accuracy:.2%}")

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

    print(f"\nSaved results to: {args.output}")


if __name__ == "__main__":
    main()

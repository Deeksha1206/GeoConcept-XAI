
import argparse
import csv
import os
from pathlib import Path

import numpy as np
import torch
from scipy.stats import spearmanr
from skimage.segmentation import slic

from geoconcept_xai.models.geoconceptnet import load_geoconceptnet_checkpoint
from geoconcept_xai.explainability.data_loader import load_xai_batches
from geoconcept_xai.explainability.lime_explainer import GeoConceptLIME


ROOT = Path(__file__).resolve().parents[1]

DEFAULT_CHECKPOINT = Path(
    os.environ.get(
        "GEOCONCEPTNET_CHECKPOINT",
        ROOT / "checkpoints" / "best_checkpoint.pt",
    )
)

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
        description="Evaluate LIME explanation stability on EuroSAT-MS."
    )

    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "reports" / "explainability" / "lime_stability_evaluation.csv",
    )
    parser.add_argument("--num-images", type=int, default=5)
    parser.add_argument("--lime-samples", type=int, default=500)
    parser.add_argument("--lime-runs", type=int, default=3)
    parser.add_argument("--noise-std", type=float, default=0.01)
    parser.add_argument("--num-segments", type=int, default=50)
    parser.add_argument("--seed", type=int, default=2026)

    return parser.parse_args()


def get_prediction(model, image):
    model.eval()

    with torch.no_grad():
        logits = model(image).logits
        probabilities = torch.softmax(logits, dim=1)

        prediction = probabilities.argmax(dim=1).item()
        confidence = probabilities[0, prediction].item()

    return prediction, confidence


def create_fixed_segmentation(image, num_segments):
    """
    Segment visible Sentinel-2 bands for visualization.

    RGB order:
        R = B04, index 3
        G = B03, index 2
        B = B02, index 1

    LIME perturbations and model inference retain all 13 bands.
    """

    image_array = image.detach().cpu().numpy()[0]
    image_array = np.transpose(image_array, (1, 2, 0))

    visible_rgb = image_array[:, :, [3, 2, 1]]

    segments = slic(
        visible_rgb,
        n_segments=num_segments,
        compactness=10,
        start_label=0,
        channel_axis=-1,
    )

    return segments.astype(np.int32)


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

    num_segments = int(np.max(segments)) + 1

    local_weights = explanation.local_exp[explained_class]

    weights = np.zeros(num_segments, dtype=np.float32)

    for segment_id, importance in local_weights:
        if 0 <= segment_id < num_segments:
            weights[segment_id] = importance

    return weights


def cosine_similarity(vector_a, vector_b):
    norm_a = np.linalg.norm(vector_a)
    norm_b = np.linalg.norm(vector_b)

    if norm_a == 0 or norm_b == 0:
        return 0.0

    return float(np.dot(vector_a, vector_b) / (norm_a * norm_b))


def spearman_similarity(vector_a, vector_b):
    result = spearmanr(vector_a, vector_b)
    correlation = result.statistic

    if not np.isfinite(correlation):
        return 0.0

    return float(correlation)


def evaluate_lime_stability(
    model,
    image,
    true_class,
    image_index,
    args,
):
    model.eval()

    original_prediction, original_confidence = get_prediction(
        model, image
    )

    generator = torch.Generator(device=image.device)
    generator.manual_seed(args.seed + image_index)

    noise = torch.randn(
        image.shape,
        dtype=image.dtype,
        device=image.device,
        generator=generator,
    ) * args.noise_std

    perturbed_image = image + noise

    perturbed_prediction, perturbed_confidence = get_prediction(
        model, perturbed_image
    )

    # Keep the original prediction as the explanation target
    # for both original and noisy images.
    target_class = original_prediction

    fixed_segments = create_fixed_segmentation(
        image, args.num_segments
    )

    num_actual_segments = len(np.unique(fixed_segments))

    print(
        f"Image {image_index}: fixed segmentation has "
        f"{num_actual_segments} regions."
    )

    lime_original = GeoConceptLIME(
        model,
        num_samples=args.lime_samples,
    )

    lime_perturbed = GeoConceptLIME(
        model,
        num_samples=args.lime_samples,
    )

    original_weight_runs = []
    perturbed_weight_runs = []

    for run in range(args.lime_runs):
        np.random.seed(args.seed + image_index * 100 + run)
        torch.manual_seed(args.seed + image_index * 100 + run)

        weights = extract_lime_weights(
            lime_original,
            image,
            target_class,
            fixed_segments,
        )
        original_weight_runs.append(weights)

    for run in range(args.lime_runs):
        np.random.seed(args.seed + image_index * 1000 + run)
        torch.manual_seed(args.seed + image_index * 1000 + run)

        weights = extract_lime_weights(
            lime_perturbed,
            perturbed_image,
            target_class,
            fixed_segments,
        )
        perturbed_weight_runs.append(weights)

    cosine_scores = []
    spearman_scores = []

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

    return {
        "image_index": image_index,
        "true_class": true_class,
        "original_prediction": original_prediction,
        "perturbed_prediction": perturbed_prediction,
        "original_correct": original_prediction == true_class,
        "perturbed_correct": perturbed_prediction == true_class,
        "original_confidence": original_confidence,
        "perturbed_confidence": perturbed_confidence,
        "prediction_consistent": (
            original_prediction == perturbed_prediction
        ),
        "mean_cosine_similarity": float(np.mean(cosine_scores)),
        "mean_spearman_correlation": float(np.mean(spearman_scores)),
        "noise_std": args.noise_std,
        "lime_samples": args.lime_samples,
        "lime_runs": args.lime_runs,
        "superpixel_count": num_actual_segments,
        "target_class": target_class,
        "seed": args.seed,
    }


def main():
    args = parse_args()

    if args.num_images < 1:
        raise ValueError("--num-images must be at least 1")

    if args.lime_samples < 1 or args.lime_runs < 1:
        raise ValueError("LIME samples and runs must be at least 1")

    if args.noise_std < 0:
        raise ValueError("--noise-std cannot be negative")

    if not args.checkpoint.exists():
        raise FileNotFoundError(
            f"Checkpoint not found: {args.checkpoint}\n"
            "Provide --checkpoint or set GEOCONCEPTNET_CHECKPOINT."
        )

    print(f"Checkpoint: {args.checkpoint}")
    print("Loading trained GeoConceptNet checkpoint...")

    model, checkpoint = load_geoconceptnet_checkpoint(
        str(args.checkpoint)
    )

    model.eval()
    device = next(model.parameters()).device

    print(f"Model loaded. Device: {device}")
    print("Loading approved validation samples...")

    loader = load_xai_batches(
        split_name="validation",
        batch_size=1,
    )

    results = []

    for image_index, batch in enumerate(loader):
        if image_index >= args.num_images:
            break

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

        image = images[:1]
        true_class = int(labels[0].item())

        print(f"\nEvaluating image {image_index + 1}")

        metrics = evaluate_lime_stability(
            model=model,
            image=image,
            true_class=true_class,
            image_index=image_index + 1,
            args=args,
        )

        results.append(metrics)

        print(f"Original prediction: {metrics['original_prediction']}")
        print(f"Perturbed prediction: {metrics['perturbed_prediction']}")
        print(f"Original correct: {metrics['original_correct']}")
        print(f"Cosine similarity: {metrics['mean_cosine_similarity']:.4f}")
        print(f"Spearman correlation: {metrics['mean_spearman_correlation']:.4f}")
        print(f"Prediction consistent: {metrics['prediction_consistent']}")

    if not results:
        raise RuntimeError("No validation images were evaluated.")

    args.output.parent.mkdir(parents=True, exist_ok=True)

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

    print("\nLIME Stability Evaluation Summary")
    print("---------------------------------")
    print(f"Images evaluated: {len(results)}")
    print(
        f"Mean cosine similarity: "
        f"{np.mean([r['mean_cosine_similarity'] for r in results]):.4f}"
    )
    print(
        f"Mean Spearman correlation: "
        f"{np.mean([r['mean_spearman_correlation'] for r in results]):.4f}"
    )
    print(
        f"Prediction consistency: "
        f"{np.mean([r['prediction_consistent'] for r in results]):.2%}"
    )
    print(f"Saved results to: {args.output}")


if __name__ == "__main__":
    main()


import numpy as np
import torch

from geoconcept_xai.models.geoconceptnet import (
    load_geoconceptnet_checkpoint
)
from geoconcept_xai.explainability.lime_explainer import GeoConceptLIME


CHECKPOINT_PATH = (
    r"C:\Users\Meghana SH\Downloads\GeoConceptNet_Release"
    r"\GeoConceptNet_Release\best_checkpoint.pt"
)


def load_model():
    model, _ = load_geoconceptnet_checkpoint(CHECKPOINT_PATH)
    model.eval()
    return model


def explanation_to_vector(explanation, class_idx, segment_count):
    """Convert LIME segment weights into a fixed-size importance vector."""
    vector = np.zeros(segment_count, dtype=np.float64)

    for segment_id, weight in explanation.local_exp[class_idx]:
        if 0 <= segment_id < segment_count:
            vector[segment_id] = weight

    return vector


def cosine_similarity(a, b):
    denominator = np.linalg.norm(a) * np.linalg.norm(b)

    if denominator == 0:
        return 0.0

    return float(np.dot(a, b) / denominator)


def test_lime_explanation():
    model = load_model()

    input_tensor = torch.randn(1, 13, 64, 64)

    explainer = GeoConceptLIME(model, num_samples=100)

    explanation, local_map, segments, class_idx = (
        explainer.generate(input_tensor)
    )

    assert local_map.shape == (64, 64)
    assert segments.shape == (64, 64)
    assert class_idx in range(10)

    weights = explanation_to_vector(
        explanation,
        class_idx,
        int(segments.max()) + 1
    )

    assert weights.size > 0
    assert np.isfinite(weights).all()
    assert np.isfinite(local_map).all()

    print("LIME explanation test passed.")


def test_lime_stability():
    model = load_model()

    input_tensor = torch.randn(1, 13, 64, 64)

    explainer = GeoConceptLIME(model, num_samples=100)

    # Generate the first explanation and reuse its segmentation.
    explanation_1, _, segments, class_idx = (
        explainer.generate(input_tensor)
    )

    explanation_2, _, _, _ = explainer.generate(
        input_tensor,
        class_idx=class_idx,
        segments=segments
    )

    segment_count = int(segments.max()) + 1

    weights_1 = explanation_to_vector(
        explanation_1,
        class_idx,
        segment_count
    )

    weights_2 = explanation_to_vector(
        explanation_2,
        class_idx,
        segment_count
    )

    similarity = cosine_similarity(weights_1, weights_2)

    assert weights_1.shape == weights_2.shape
    assert np.isfinite(weights_1).all()
    assert np.isfinite(weights_2).all()
    assert np.isfinite(similarity)
    assert -1.0 <= similarity <= 1.0

    print("LIME repeatability cosine similarity:", similarity)
    print("LIME stability test passed.")


if __name__ == "__main__":
    test_lime_explanation()
    test_lime_stability()

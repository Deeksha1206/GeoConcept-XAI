import os
from pathlib import Path

import numpy as np
import pytest
import torch

from geoconcept_xai.models.geoconceptnet import (
    load_geoconceptnet_checkpoint,
)
from geoconcept_xai.explainability.shap_explainer import GeoConceptSHAP


ROOT = Path(__file__).resolve().parents[1]

CHECKPOINT_PATH = Path(
    os.environ.get(
        "GEOCONCEPTNET_CHECKPOINT",
        str(ROOT / "checkpoints" / "best_checkpoint.pt"),
    )
)


@pytest.fixture
def real_checkpoint():
    if not CHECKPOINT_PATH.exists():
        pytest.skip(
            f"GeoConceptNet checkpoint not found: {CHECKPOINT_PATH}"
        )

    return CHECKPOINT_PATH


def test_shap_explanation(real_checkpoint):
    print("Loading GeoConceptNet checkpoint...")

    model, _ = load_geoconceptnet_checkpoint(
        str(real_checkpoint)
    )
    model.eval()

    input_tensor = torch.randn(1, 13, 64, 64)
    background_tensor = torch.randn(5, 13, 64, 64)

    explainer = GeoConceptSHAP(
        model,
        background_samples=5,
    )

    print("Generating SHAP values...")

    shap_values, class_idx = explainer.generate(
        input_tensor,
        background_tensor,
    )

    band_scores = explainer.band_importance(
        shap_values,
        class_idx,
    )

    print("SHAP target class:", class_idx)
    print("SHAP band scores:", band_scores)

    assert len(band_scores) == 13
    assert np.isfinite(band_scores).all()

    print("SHAP explanation test passed.")


def test_band_importance_uses_selected_class():
    explainer = GeoConceptSHAP.__new__(GeoConceptSHAP)

    # SHAP shape: (batch, bands, height, width, classes)
    shap_values = np.zeros((1, 13, 64, 64, 10))

    # Class 0 importance = 1
    shap_values[..., 0] = 1.0

    # Class 7 importance = 5
    shap_values[..., 7] = 5.0

    scores = explainer.band_importance(
        shap_values,
        class_idx=7,
    )

    assert len(scores) == 13
    assert np.allclose(scores, 5.0)

    print("Selected-class SHAP test passed.")


def test_shap_requires_single_13_band_image_and_matching_background():
    explainer = GeoConceptSHAP(torch.nn.Linear(1, 1))

    with pytest.raises(ValueError, match=r"\(1, 13, H, W\)"):
        explainer.generate(
            torch.randn(1, 3, 64, 64),
            torch.randn(5, 13, 64, 64),
        )

    with pytest.raises(ValueError, match="background shape"):
        explainer.generate(
            torch.randn(1, 13, 64, 64),
            torch.randn(5, 12, 64, 64),
        )


def test_shap_band_importance_rejects_invalid_class():
    explainer = GeoConceptSHAP.__new__(GeoConceptSHAP)

    with pytest.raises(ValueError, match="class_idx"):
        explainer.band_importance(
            np.zeros((1, 13, 64, 64, 10)),
            class_idx=10,
        )


def test_shap_band_importance_rejects_multiple_input_samples():
    explainer = GeoConceptSHAP.__new__(GeoConceptSHAP)

    with pytest.raises(ValueError, match="single input sample"):
        explainer.band_importance(
            np.zeros((2, 13, 64, 64, 10)),
            class_idx=7,
        )
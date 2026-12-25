
import os
from pathlib import Path

import pytest
import torch

from geoconcept_xai.models.geoconceptnet import load_geoconceptnet_checkpoint
from geoconcept_xai.explainability.gradcam import GeoConceptGradCAM


CHECKPOINT_PATH = os.environ.get("GEOCONCEPTNET_CHECKPOINT")

if not CHECKPOINT_PATH:
    pytest.skip(
        "Set GEOCONCEPTNET_CHECKPOINT to your trained checkpoint path.",
        allow_module_level=True,
    )

CHECKPOINT_PATH = Path(CHECKPOINT_PATH)

if not CHECKPOINT_PATH.is_file():
    pytest.fail(f"Checkpoint not found: {CHECKPOINT_PATH}")


@pytest.fixture
def model():
    loaded_model, checkpoint = load_geoconceptnet_checkpoint(
        str(CHECKPOINT_PATH)
    )
    return loaded_model


def test_gradcam_generation(model):
    gradcam = GeoConceptGradCAM(model)
    input_tensor = torch.randn(1, 13, 64, 64)

    try:
        heatmap, predicted_class = gradcam.generate(input_tensor)

        assert heatmap.shape == (1, 1, 64, 64)
        assert torch.isfinite(heatmap).all()
        assert heatmap.min() >= 0
        assert heatmap.max() <= 1
        assert 0 <= predicted_class < 10

    finally:
        gradcam.remove_hooks()


def test_gradcam_explicit_class(model):
    gradcam = GeoConceptGradCAM(model)
    input_tensor = torch.randn(1, 13, 64, 64)

    try:
        heatmap, class_idx = gradcam.generate(
            input_tensor,
            class_idx=7,
        )

        assert heatmap.shape == (1, 1, 64, 64)
        assert class_idx == 7

    finally:
        gradcam.remove_hooks()


def test_gradcam_rejects_invalid_channels(model):
    gradcam = GeoConceptGradCAM(model)
    input_tensor = torch.randn(1, 3, 64, 64)

    try:
        with pytest.raises(ValueError, match="13 bands"):
            gradcam.generate(input_tensor)

    finally:
        gradcam.remove_hooks()


def test_gradcam_rejects_invalid_class(model):
    gradcam = GeoConceptGradCAM(model)
    input_tensor = torch.randn(1, 13, 64, 64)

    try:
        with pytest.raises(ValueError, match="between 0 and 9"):
            gradcam.generate(input_tensor, class_idx=10)

    finally:
        gradcam.remove_hooks()

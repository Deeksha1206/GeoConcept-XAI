from types import SimpleNamespace

import numpy as np
import pytest
import torch

from geoconcept_xai.explainability.lime_explainer import GeoConceptLIME


class DummyModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.parameter = torch.nn.Parameter(torch.zeros(()))
        self.input_shape = None

    def forward(self, images):
        self.input_shape = tuple(images.shape)
        logits = torch.zeros(images.shape[0], 10, device=images.device)
        logits[:, 7] = self.parameter + 1
        return SimpleNamespace(logits=logits)


class FakeExplanation:
    def __init__(self, image):
        self.image = image

    def get_image_and_mask(self, label, **_kwargs):
        return self.image, np.zeros(self.image.shape[:2], dtype=np.int32)


class FakeLimeImageExplainer:
    def explain_instance(
        self,
        image,
        classifier_fn,
        labels,
        segmentation_fn,
        **_kwargs,
    ):
        self.labels = labels
        self.probabilities = classifier_fn([image])
        self.segments = segmentation_fn(image)
        return FakeExplanation(image)


def test_lime_perturbations_keep_all_13_bands_and_target_requested_class():
    model = DummyModel()
    explainer = GeoConceptLIME(model, num_samples=4)
    fake_lime = FakeLimeImageExplainer()
    explainer.explainer = fake_lime
    image = torch.zeros(1, 13, 8, 8)
    segments = np.zeros((8, 8), dtype=np.int32)

    explanation, local_map, returned_segments, target_class = (
        explainer.generate(
            image,
            class_idx=7,
            segments=segments,
        )
    )

    assert model.input_shape == (1, 13, 8, 8)
    assert fake_lime.labels == (7,)
    assert fake_lime.probabilities.shape == (1, 10)
    assert explanation is not None
    assert local_map.shape == (8, 8)
    assert returned_segments is segments
    assert target_class == 7


def test_lime_rejects_inputs_that_do_not_match_13_band_single_image_contract():
    explainer = GeoConceptLIME(DummyModel())

    with pytest.raises(ValueError, match=r"\(1, 13, H, W\)"):
        explainer.generate(torch.zeros(1, 3, 8, 8), class_idx=7)

    with pytest.raises(ValueError, match=r"\(1, 13, H, W\)"):
        explainer.generate(torch.zeros(2, 13, 8, 8), class_idx=7)


def test_lime_rejects_non_13_band_perturbations():
    explainer = GeoConceptLIME(DummyModel())

    with pytest.raises(ValueError, match=r"\(N, H, W, 13\)"):
        explainer._predict(np.zeros((1, 8, 8, 3), dtype=np.float32))

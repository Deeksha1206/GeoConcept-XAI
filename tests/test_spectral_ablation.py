
import pytest
import torch
import torch.nn as nn

from geoconcept_xai.explainability.spectral_ablation import (
    SENTINEL2_BANDS,
    evaluate_spectral_ablation,
)


class DummyOutput:
    def __init__(self, logits):
        self.logits = logits


class DummyModel(nn.Module):
    """Simple deterministic model for spectral ablation tests."""

    def forward(self, images):
        # Use the first band to produce predictable class scores.
        score = images[:, 0].mean(dim=(1, 2))

        logits = torch.zeros(
            images.shape[0],
            10,
            device=images.device,
        )

        logits[:, 0] = score + 2.0
        logits[:, 1] = 1.0 - score

        return DummyOutput(logits)


class ThresholdModel(nn.Module):
    def forward(self, images):
        score = images[:, 0].mean(dim=(1, 2))
        logits = torch.zeros(images.shape[0], 10, device=images.device)
        logits[:, 0] = score
        logits[:, 1] = -score
        return DummyOutput(logits)


def test_spectral_ablation_returns_all_13_bands():
    model = DummyModel()

    images = torch.randn(4, 13, 64, 64)
    labels = torch.tensor([0, 1, 0, 1])

    results = evaluate_spectral_ablation(
        model,
        images,
        labels,
    )

    assert results["band_count"] == 13
    assert len(results["band_results"]) == 13

    assert [
        item["band"] for item in results["band_results"]
    ] == SENTINEL2_BANDS


def test_spectral_ablation_returns_per_class_results():
    model = DummyModel()

    images = torch.randn(4, 13, 64, 64)
    labels = torch.tensor([0, 1, 0, 1])

    results = evaluate_spectral_ablation(
        model,
        images,
        labels,
    )

    first_band = results["band_results"][0]

    assert "per_class" in first_band
    assert "AnnualCrop" in first_band["per_class"]
    assert "Forest" in first_band["per_class"]


def test_spectral_ablation_returns_correctness_groups():
    model = DummyModel()

    images = torch.randn(4, 13, 64, 64)
    labels = torch.tensor([0, 1, 0, 1])

    results = evaluate_spectral_ablation(
        model,
        images,
        labels,
    )

    first_band = results["band_results"][0]

    groups = first_band["correctness_groups"]

    assert "originally_correct" in groups
    assert "originally_incorrect" in groups
    assert "accuracy_drop" in groups["originally_correct"]


def test_correctness_group_accuracy_drop_uses_group_baseline():
    images = torch.zeros(3, 13, 2, 2)
    images[0, 0] = 1
    images[1, 0] = -1
    images[2, 0] = 1
    labels = torch.tensor([0, 1, 1])

    result = evaluate_spectral_ablation(
        ThresholdModel(),
        images,
        labels,
    )

    groups = result["band_results"][0]["correctness_groups"]

    assert groups["originally_correct"]["accuracy_drop"] == pytest.approx(0.5)
    assert groups["originally_incorrect"]["accuracy_drop"] == pytest.approx(0.0)


def test_spectral_ablation_returns_sample_level_results():
    model = DummyModel()

    images = torch.randn(3, 13, 64, 64)
    labels = torch.tensor([0, 1, 0])

    results = evaluate_spectral_ablation(
        model,
        images,
        labels,
    )

    assert len(results["sample_results"]) == 3 * 13

    sample = results["sample_results"][0]

    assert "confidence_drop" in sample
    assert "prediction_changed" in sample
    assert "originally_correct" in sample


def test_spectral_ablation_rejects_wrong_band_count():
    model = DummyModel()

    images = torch.randn(2, 3, 64, 64)
    labels = torch.tensor([0, 1])

    with pytest.raises(ValueError, match="13 Sentinel-2"):
        evaluate_spectral_ablation(
            model,
            images,
            labels,
        )


def test_spectral_ablation_rejects_mismatched_labels():
    model = DummyModel()

    images = torch.randn(3, 13, 64, 64)
    labels = torch.tensor([0, 1])

    with pytest.raises(ValueError, match="must match"):
        evaluate_spectral_ablation(
            model,
            images,
            labels,
        )


def test_spectral_ablation_rejects_invalid_labels():
    model = DummyModel()

    images = torch.randn(2, 13, 64, 64)
    labels = torch.tensor([0, 10])

    with pytest.raises(ValueError, match="between 0 and 9"):
        evaluate_spectral_ablation(
            model,
            images,
            labels,
        )


import pytest
import torch
from types import SimpleNamespace

from src.geoconcept_xai.explainability.stability_metrics import (
    normalize_attribution,
    explanation_similarity,
    evaluate_perturbation_sensitivity,
)


class DummyModel(torch.nn.Module):
    def forward(self, x):
        batch_size = x.shape[0]
        logits = torch.zeros(batch_size, 10, device=x.device)
        logits[:, 2] = x.mean(dim=(1, 2, 3))
        logits[:, 4] = 1.0
        return SimpleNamespace(logits=logits)


class DummyIG:
    def generate(self, image, class_idx=None, n_steps=50):
        attribution = image * (class_idx + 1)
        delta = torch.tensor([0.0], device=image.device)
        return attribution, class_idx, delta


def test_normalize_attribution():
    attribution = torch.tensor([[[[1.0, 2.0], [3.0, 4.0]]]])
    normalized = normalize_attribution(attribution)

    assert normalized.shape == attribution.shape
    assert torch.all(normalized >= 0)
    assert torch.all(normalized <= 1)
    assert normalized.max().item() == pytest.approx(1.0)


def test_normalize_zero_attribution():
    attribution = torch.zeros(1, 13, 64, 64)
    normalized = normalize_attribution(attribution)

    assert torch.all(normalized == 0)


def test_explanation_similarity_identical():
    attribution = torch.rand(1, 13, 64, 64)

    result = explanation_similarity(attribution, attribution)

    assert result["cosine_similarity"] == pytest.approx(1.0, abs=1e-5)
    assert result["attribution_difference"] == pytest.approx(0.0, abs=1e-5)


def test_identical_zero_attributions_have_perfect_similarity():
    attribution = torch.zeros(1, 13, 64, 64)

    result = explanation_similarity(attribution, attribution)

    assert result["cosine_similarity"] == pytest.approx(1.0)
    assert result["attribution_difference"] == pytest.approx(0.0)


def test_explanation_similarity_different():
    attribution1 = torch.ones(1, 13, 64, 64)
    attribution2 = torch.zeros(1, 13, 64, 64)

    result = explanation_similarity(attribution1, attribution2)

    assert "cosine_similarity" in result
    assert "attribution_difference" in result
    assert result["attribution_difference"] >= 0


def test_similarity_shape_mismatch():
    attribution1 = torch.rand(1, 13, 64, 64)
    attribution2 = torch.rand(1, 3, 64, 64)

    with pytest.raises(ValueError):
        explanation_similarity(attribution1, attribution2)


def test_perturbation_sensitivity_runs():
    model = DummyModel()
    explainer = DummyIG()
    image = torch.rand(1, 13, 64, 64)

    result = evaluate_perturbation_sensitivity(
        model=model,
        image=image,
        explainer=explainer,
        class_idx=2,
        noise_std=0.01,
        n_perturbations=5,
        n_steps=10,
        seed=2026,
        label=2,
    )

    assert result["sample_count"] == 1
    assert result["perturbation_count"] == 5
    assert len(result["perturbations"]) == 5
    assert "cosine_similarity_mean" in result
    assert "cosine_similarity_std" in result
    assert "attribution_difference_mean" in result
    assert "prediction_consistency_rate" in result
    assert result["true_label"] == 2
    assert "originally_correct" in result


def test_perturbation_sensitivity_reproducible():
    model = DummyModel()
    explainer = DummyIG()
    image = torch.rand(1, 13, 64, 64)

    result1 = evaluate_perturbation_sensitivity(
        model, image, explainer,
        class_idx=2, n_perturbations=5, seed=2026,
    )

    result2 = evaluate_perturbation_sensitivity(
        model, image, explainer,
        class_idx=2, n_perturbations=5, seed=2026,
    )

    assert result1["cosine_similarity_mean"] == pytest.approx(
        result2["cosine_similarity_mean"]
    )
    assert result1["attribution_difference_mean"] == pytest.approx(
        result2["attribution_difference_mean"]
    )


def test_invalid_input_channels():
    with pytest.raises(ValueError):
        evaluate_perturbation_sensitivity(
            DummyModel(), torch.rand(1, 3, 64, 64), DummyIG()
        )


def test_invalid_number_of_perturbations():
    with pytest.raises(ValueError):
        evaluate_perturbation_sensitivity(
            DummyModel(), torch.rand(1, 13, 64, 64), DummyIG(),
            n_perturbations=0,
        )


def test_invalid_noise_std():
    with pytest.raises(ValueError):
        evaluate_perturbation_sensitivity(
            DummyModel(), torch.rand(1, 13, 64, 64), DummyIG(),
            noise_std=-0.1,
        )


def test_invalid_class_index():
    with pytest.raises(ValueError):
        evaluate_perturbation_sensitivity(
            DummyModel(), torch.rand(1, 13, 64, 64), DummyIG(),
            class_idx=10,
        )

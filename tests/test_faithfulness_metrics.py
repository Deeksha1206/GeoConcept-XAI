from types import SimpleNamespace

import numpy as np
import pytest
import torch

from scripts.evaluate_faithfulness import evaluate_curve
from geoconcept_xai.explainability.faithfulness_metrics import (
    evaluate_deletion_insertion,
)


class MeanLogitModel(torch.nn.Module):
    def forward(self, images):
        mean = images.mean(dim=(1, 2, 3))
        return SimpleNamespace(
            probabilities=torch.softmax(
                torch.stack((mean, -mean), dim=1),
                dim=1,
            )
        )


def test_deletion_and_insertion_curves_reach_full_perturbation_endpoint():
    model = MeanLogitModel()
    image = torch.ones(1, 13, 2, 2)
    pixel_order = np.arange(4)

    _, deletion_curve = evaluate_curve(
        model,
        image,
        pixel_order,
        target_class=0,
        mode="deletion",
        evaluation_steps=3,
    )
    _, insertion_curve = evaluate_curve(
        model,
        image,
        pixel_order,
        target_class=0,
        mode="insertion",
        evaluation_steps=3,
    )

    assert len(deletion_curve) == 4
    assert len(insertion_curve) == 4
    assert deletion_curve[-1] == pytest.approx(0.5)
    assert insertion_curve[-1] == pytest.approx(
        torch.softmax(torch.tensor([1.0, -1.0]), dim=0)[0].item()
    )


def test_faithfulness_metric_rejects_non_13_band_input():
    with pytest.raises(ValueError, match="13 bands"):
        evaluate_deletion_insertion(
            MeanLogitModel(),
            torch.zeros(1, 3, 2, 2),
            torch.zeros(1, 3, 2, 2),
        )

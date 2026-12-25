
import torch

from geoconcept_xai.models.geoconceptnet import (
    load_geoconceptnet_checkpoint
)
from geoconcept_xai.explainability.shap_explainer import GeoConceptSHAP


CHECKPOINT_PATH = (
    r"C:\Users\Meghana SH\Downloads\GeoConceptNet_Release"
    r"\GeoConceptNet_Release\best_checkpoint.pt"
)


def test_shap_explanation():
    print("Loading GeoConceptNet checkpoint...")

    model, _ = load_geoconceptnet_checkpoint(CHECKPOINT_PATH)
    model.eval()

    input_tensor = torch.randn(1, 13, 64, 64)
    background_tensor = torch.randn(5, 13, 64, 64)

    explainer = GeoConceptSHAP(model, background_samples=5)

    print("Generating SHAP values...")

    shap_values, class_idx = explainer.generate(
        input_tensor,
        background_tensor
    )

    band_scores = explainer.band_importance(shap_values)

    print("SHAP target class:", class_idx)
    print("SHAP band scores:", band_scores)

    assert len(band_scores) == 13

    print("SHAP explanation test passed.")


if __name__ == "__main__":
    test_shap_explanation()

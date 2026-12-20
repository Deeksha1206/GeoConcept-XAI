
import torch

from geoconcept_xai.models.geoconceptnet import load_geoconceptnet_checkpoint
from geoconcept_xai.explainability.gradcam import GeoConceptGradCAM


CHECKPOINT_PATH = (
    r"C:\Users\Meghana SH\Downloads\GeoConceptNet_Release"
    r"\GeoConceptNet_Release\best_checkpoint.pt"
)


def test_gradcam_generation():
    model, checkpoint = load_geoconceptnet_checkpoint(CHECKPOINT_PATH)

    gradcam = GeoConceptGradCAM(model)

    input_tensor = torch.randn(1, 13, 64, 64)

    try:
        heatmap, predicted_class = gradcam.generate(input_tensor)

        assert heatmap.shape == (1, 1, 64, 64)
        assert torch.isfinite(heatmap).all()
        assert heatmap.min() >= 0
        assert heatmap.max() <= 1
        assert 0 <= predicted_class < 10

        print("Grad-CAM test passed!")
        print("Predicted class:", predicted_class)
        print("Heatmap shape:", tuple(heatmap.shape))

    finally:
        gradcam.remove_hooks()


if __name__ == "__main__":
    test_gradcam_generation()

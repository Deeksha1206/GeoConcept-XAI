
import torch
import shap
import numpy as np


class LogitsWrapper(torch.nn.Module):
    """
    Wrapper that returns tensor logits for SHAP.
    """

    def __init__(self, original_model):
        super().__init__()
        self.original_model = original_model

    def forward(self, inputs):
        outputs = self.original_model(inputs)
        return outputs.logits


class GeoConceptSHAP:
    """
    SHAP-based spectral band contribution analysis
    for 13-band GeoConceptNet.
    """

    def __init__(self, model, background_samples=5):
        self.model = model
        self.model.eval()
        self.background_samples = background_samples

    def generate(self, input_tensor, background_tensor, class_idx=None):
        """
        Generate SHAP values for a 13-band multispectral image.

        Input shape: (1, 13, 64, 64)
        Background shape: (N, 13, 64, 64)
        """

        device = next(self.model.parameters()).device

        input_tensor = input_tensor.to(device)
        background_tensor = background_tensor.to(device)

        if class_idx is None:
            with torch.no_grad():
                output = self.model(input_tensor)
                class_idx = output.logits.argmax(dim=1).item()

        background = background_tensor[:self.background_samples]

        wrapper = LogitsWrapper(self.model)
        wrapper.eval()

        explainer = shap.GradientExplainer(
            wrapper,
            background
        )

        shap_values = explainer.shap_values(
            input_tensor,
            nsamples=100
        )

        return shap_values, class_idx

    def band_importance(self, shap_values):
        """
        Calculate mean absolute contribution for each spectral band.
        Returns 13 band importance scores.
        """

        if isinstance(shap_values, list):
            values = np.asarray(shap_values[0])
        else:
            values = np.asarray(shap_values)

        # Remove batch dimension if present
        if values.ndim == 5:
            values = values[0]

        # Shape: (13, 64, 64, classes)
        if values.ndim == 4 and values.shape[0] == 13:
            values = values[..., 0]
            band_scores = np.mean(
                np.abs(values),
                axis=(1, 2)
            )

        # Shape: (classes, 13, 64, 64)
        elif values.ndim == 4 and values.shape[1] == 13:
            band_scores = np.mean(
                np.abs(values),
                axis=(0, 2, 3)
            )

        # Shape: (13, 64, 64)
        elif values.ndim == 3 and values.shape[0] == 13:
            band_scores = np.mean(
                np.abs(values),
                axis=(1, 2)
            )

        else:
            raise ValueError(
                f"Unexpected SHAP output shape: {values.shape}"
            )

        return band_scores

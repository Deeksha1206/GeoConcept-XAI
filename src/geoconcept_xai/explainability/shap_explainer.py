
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
        if background_samples < 1:
            raise ValueError("background_samples must be at least 1")

        self.model = model
        self.model.eval()
        self.background_samples = background_samples

    def generate(self, input_tensor, background_tensor, class_idx=None):
        """
        Generate SHAP values for a 13-band multispectral image.

        Input shape: (1, 13, 64, 64)
        Background shape: (N, 13, 64, 64)

        SHAP 0.54.1 output shape:
        (1, 13, 64, 64, 10)
        """
        if (
            input_tensor.ndim != 4
            or input_tensor.shape[0] != 1
            or input_tensor.shape[1] != 13
        ):
            raise ValueError(
                "Expected input shape (1, 13, H, W)"
            )

        if (
            background_tensor.ndim != 4
            or background_tensor.shape[0] < 1
            or background_tensor.shape[1] != 13
            or background_tensor.shape[2:] != input_tensor.shape[2:]
        ):
            raise ValueError(
                "Expected background shape (N, 13, H, W) matching input dimensions"
            )

        device = next(self.model.parameters()).device

        input_tensor = input_tensor.to(device)
        background_tensor = background_tensor.to(device)

        # Select the model-predicted class if no target is provided.
        if class_idx is None:
            with torch.no_grad():
                output = self.model(input_tensor)
                class_idx = output.logits.argmax(dim=1).item()

        # Validate class index for GeoConceptNet's 10 classes.
        if (
            not isinstance(class_idx, (int, np.integer))
            or isinstance(class_idx, bool)
            or not 0 <= class_idx < 10
        ):
            raise ValueError(
                f"Invalid class_idx {class_idx}; expected an integer from 0 to 9"
            )
        class_idx = int(class_idx)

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

    def band_importance(self, shap_values, class_idx):
        """
        Calculate mean absolute SHAP contribution
        for the selected target class.

        SHAP output shape:
        (1, 13, 64, 64, 10)

        Returns:
        13 band importance scores.
        """

        values = np.asarray(shap_values)
        if (
            not isinstance(class_idx, (int, np.integer))
            or isinstance(class_idx, bool)
            or not 0 <= class_idx < 10
        ):
            raise ValueError("class_idx must be an integer between 0 and 9")

        # Remove batch dimension.
        if values.ndim == 5:
            if values.shape[0] != 1:
                raise ValueError(
                    "Expected SHAP values for a single input sample"
                )
            values = values[0]

        # SHAP shape: (13, 64, 64, 10)
        if values.ndim == 4 and values.shape[0] == 13:

            if not 0 <= class_idx < values.shape[-1]:
                raise ValueError(
                    f"Invalid class_idx {class_idx}; "
                    f"expected 0 to {values.shape[-1] - 1}"
                )

            # Select the intended class explicitly.
            values = values[..., class_idx]

            # Mean absolute attribution across spatial pixels.
            band_scores = np.mean(
                np.abs(values),
                axis=(1, 2)
            )

        # Already class-specific SHAP values:
        # (13, 64, 64)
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

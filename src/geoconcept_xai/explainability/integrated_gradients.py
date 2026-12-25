
import torch
from captum.attr import IntegratedGradients


class GeoConceptIntegratedGradients:
    """
    Integrated Gradients for GeoConceptNet.

    Input:
        Normalized multispectral Sentinel-2 tensor
        Shape: (batch, 13, 64, 64)

    Baseline:
        Zero baseline in normalized input space.
        Since inputs are globally z-score normalized using
        training-set statistics, zero corresponds to the
        training mean for each spectral band.

    Target:
        The requested class, or the model's predicted class
        when class_idx is None.
    """

    NUM_CLASSES = 10

    def __init__(self, model):
        self.model = model
        self.model.eval()

        self.ig = IntegratedGradients(self._forward)

    def _forward(self, inputs):
        output = self.model(inputs)
        return output.logits

    def generate(
        self,
        input_tensor,
        class_idx=None,
        n_steps=50,
    ):
        self.model.eval()

        if input_tensor.ndim != 4:
            raise ValueError(
                "Expected input shape (batch, 13, 64, 64)"
            )

        if input_tensor.shape[1] != 13:
            raise ValueError(
                "Expected 13 Sentinel-2 spectral bands"
            )

        if class_idx is None:
            with torch.no_grad():
                output = self.model(input_tensor)
                class_idx = output.logits.argmax(dim=1).item()

        if not isinstance(class_idx, int):
            raise ValueError("class_idx must be an integer")

        if not 0 <= class_idx < self.NUM_CLASSES:
            raise ValueError(
                f"class_idx must be between 0 and "
                f"{self.NUM_CLASSES - 1}"
            )

        if n_steps < 1:
            raise ValueError("n_steps must be at least 1")

        # Zero in normalized space represents the training mean.
        baseline = torch.zeros_like(input_tensor)

        attributions, convergence_delta = self.ig.attribute(
            input_tensor,
            baselines=baseline,
            target=class_idx,
            n_steps=n_steps,
            return_convergence_delta=True,
        )

        return (
            attributions.detach(),
            class_idx,
            convergence_delta.detach(),
        )

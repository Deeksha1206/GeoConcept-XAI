
import torch
from captum.attr import IntegratedGradients


class GeoConceptIntegratedGradients:
    """
    Integrated Gradients implementation for GeoConceptNet.
    """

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

        if class_idx is None:
            with torch.no_grad():
                output = self.model(input_tensor)
                class_idx = output.logits.argmax(dim=1).item()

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

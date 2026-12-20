
import torch
import torch.nn.functional as F


class GeoConceptGradCAM:
    """
    Grad-CAM implementation for GeoConceptNet.

    Target layer:
    model.spatial_branch.stages[3][1].conv2
    """

    def __init__(self, model):
        self.model = model
        self.activations = None
        self.gradients = None

        self.target_layer = model.spatial_branch.stages[3][1].conv2

        self.forward_hook = self.target_layer.register_forward_hook(
            self._save_activations
        )

        self.backward_hook = self.target_layer.register_full_backward_hook(
            self._save_gradients
        )

    def _save_activations(self, module, inputs, output):
        self.activations = output

    def _save_gradients(self, module, grad_input, grad_output):
        self.gradients = grad_output[0]

    def generate(self, input_tensor, class_idx=None):
        self.model.eval()
        self.model.zero_grad(set_to_none=True)

        output = self.model(input_tensor)

        if class_idx is None:
            class_idx = output.logits.argmax(dim=1).item()

        score = output.logits[:, class_idx].sum()
        score.backward()

        weights = self.gradients.mean(dim=(2, 3), keepdim=True)

        cam = (weights * self.activations).sum(dim=1, keepdim=True)
        cam = F.relu(cam)

        cam = F.interpolate(
            cam,
            size=input_tensor.shape[-2:],
            mode="bilinear",
            align_corners=False
        )

        cam_min = cam.amin(dim=(2, 3), keepdim=True)
        cam_max = cam.amax(dim=(2, 3), keepdim=True)

        cam = (cam - cam_min) / (cam_max - cam_min + 1e-8)

        return cam.detach(), class_idx

    def remove_hooks(self):
        self.forward_hook.remove()
        self.backward_hook.remove()

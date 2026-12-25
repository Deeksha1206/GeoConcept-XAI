
import torch
import torch.nn.functional as F


class GeoConceptGradCAM:
    """
    Class-specific Grad-CAM for GeoConceptNet.

    Target layer:
        model.spatial_branch.stages[3][1].conv2

    This layer produces the final spatial convolutional feature map
    before spatial attention. Grad-CAM is a spatial feature attribution
    method and is distinct from the model's learned attention maps.
    """

    NUM_CLASSES = 10
    INPUT_CHANNELS = 13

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
        """
        Generate a class-specific Grad-CAM.

        Args:
            input_tensor: Normalized Sentinel-2 tensor (B, 13, H, W).
            class_idx: Target class index (0-9), or None to use each
                       sample's predicted class.

        Returns:
            cam: Normalized heatmaps of shape (B, 1, H, W).
            class_idx: Integer for a single target, or list of targets
                       when class_idx=None and batch size > 1.
        """
        if not isinstance(input_tensor, torch.Tensor):
            raise TypeError("input_tensor must be a torch.Tensor")

        if input_tensor.ndim != 4:
            raise ValueError("Expected input shape (B, 13, H, W)")

        if input_tensor.shape[1] != self.INPUT_CHANNELS:
            raise ValueError("GeoConceptNet Grad-CAM requires all 13 bands")

        if input_tensor.shape[0] < 1:
            raise ValueError("Input batch must not be empty")

        self.model.eval()
        self.model.zero_grad(set_to_none=True)

        self.activations = None
        self.gradients = None

        output = self.model(input_tensor)
        logits = output.logits

        if logits.ndim != 2 or logits.shape[1] != self.NUM_CLASSES:
            raise ValueError("Expected model logits with shape (B, 10)")

        batch_size = logits.shape[0]

        if class_idx is None:
            target_classes = logits.argmax(dim=1)
            returned_class_idx = (
                target_classes.item()
                if batch_size == 1
                else target_classes.tolist()
            )
        elif isinstance(class_idx, int):
            if not 0 <= class_idx < self.NUM_CLASSES:
                raise ValueError("class_idx must be between 0 and 9")
            target_classes = torch.full(
                (batch_size,),
                class_idx,
                dtype=torch.long,
                device=logits.device,
            )
            returned_class_idx = class_idx
        else:
            target_classes = torch.as_tensor(
                class_idx,
                dtype=torch.long,
                device=logits.device,
            )
            if target_classes.ndim != 1 or len(target_classes) != batch_size:
                raise ValueError("class_idx list must contain one target per sample")
            if torch.any(target_classes < 0) or torch.any(
                target_classes >= self.NUM_CLASSES
            ):
                raise ValueError("Every target class must be between 0 and 9")
            returned_class_idx = target_classes.tolist()

        score = logits.gather(1, target_classes.unsqueeze(1)).sum()
        score.backward()

        if self.activations is None or self.gradients is None:
            raise RuntimeError("Grad-CAM hooks did not capture activations/gradients")

        weights = self.gradients.mean(dim=(2, 3), keepdim=True)
        cam = (weights * self.activations).sum(dim=1, keepdim=True)
        cam = F.relu(cam)

        cam = F.interpolate(
            cam,
            size=input_tensor.shape[-2:],
            mode="bilinear",
            align_corners=False,
        )

        cam_min = cam.amin(dim=(2, 3), keepdim=True)
        cam_max = cam.amax(dim=(2, 3), keepdim=True)
        denominator = cam_max - cam_min

        cam = torch.where(
            denominator > 1e-8,
            (cam - cam_min) / denominator.clamp_min(1e-8),
            torch.zeros_like(cam),
        )

        return cam.detach(), returned_class_idx

    def remove_hooks(self):
        """Remove registered hooks safely."""
        if self.forward_hook is not None:
            self.forward_hook.remove()
            self.forward_hook = None

        if self.backward_hook is not None:
            self.backward_hook.remove()
            self.backward_hook = None

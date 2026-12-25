
import numpy as np
import torch
from lime.lime_image import LimeImageExplainer
from skimage.segmentation import slic


class GeoConceptLIME:
    def __init__(self, model, num_samples=1000):
        self.model = model
        self.model.eval()
        self.num_samples = num_samples
        self.explainer = LimeImageExplainer()

    def _predict(self, perturbed_images):
        images = np.asarray(perturbed_images, dtype=np.float32)
        if images.ndim != 4 or images.shape[-1] != 13:
            raise ValueError(
                "Expected LIME images with shape (N, H, W, 13)"
            )

        images = torch.from_numpy(images).permute(0, 3, 1, 2)

        device = next(self.model.parameters()).device
        images = images.to(device)

        with torch.no_grad():
            outputs = self.model(images)
            probabilities = torch.softmax(outputs.logits, dim=1)

        return probabilities.cpu().numpy()

    def generate(self, input_tensor, class_idx=None, segments=None):
        self.model.eval()

        if (
            not isinstance(input_tensor, torch.Tensor)
            or input_tensor.ndim != 4
            or input_tensor.shape[0] != 1
            or input_tensor.shape[1] != 13
        ):
            raise ValueError(
                "Expected input shape (1, 13, H, W)"
            )

        image = input_tensor.detach().cpu().numpy()[0]
        image = np.transpose(image, (1, 2, 0))

        if class_idx is None:
            with torch.no_grad():
                output = self.model(input_tensor)
                class_idx = output.logits.argmax(dim=1).item()

        if (
            not isinstance(class_idx, int)
            or isinstance(class_idx, bool)
            or not 0 <= class_idx < 10
        ):
            raise ValueError("class_idx must be an integer between 0 and 9")

        # Create segmentation only if one was not provided.
        # Passing the same segments allows consistent comparison
        # between original and perturbed explanations.
        if segments is None:
            segments = slic(
                image[:, :, [3, 2, 1]],
                n_segments=50,
                compactness=10,
                start_label=0
            )

        if np.asarray(segments).shape != input_tensor.shape[-2:]:
            raise ValueError("segments must match the input spatial dimensions")

        explanation = self.explainer.explain_instance(
            image=image,
            classifier_fn=self._predict,
            labels=(class_idx,),
            hide_color=0,
            num_samples=self.num_samples,
            segmentation_fn=lambda _: segments
        )

        local_map = explanation.get_image_and_mask(
            label=class_idx,
            positive_only=False,
            num_features=10,
            hide_rest=False
        )[1]

        return explanation, local_map, segments, class_idx

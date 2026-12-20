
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

        images = torch.from_numpy(images).permute(0, 3, 1, 2)

        device = next(self.model.parameters()).device
        images = images.to(device)

        with torch.no_grad():
            outputs = self.model(images)
            probabilities = torch.softmax(outputs.logits, dim=1)

        return probabilities.cpu().numpy()

    def generate(self, input_tensor, class_idx=None, segments=None):
        self.model.eval()

        image = input_tensor.detach().cpu().numpy()[0]
        image = np.transpose(image, (1, 2, 0))

        if class_idx is None:
            with torch.no_grad():
                output = self.model(input_tensor)
                class_idx = output.logits.argmax(dim=1).item()

        # Create segmentation only if one was not provided.
        # Passing the same segments allows consistent comparison
        # between original and perturbed explanations.
        if segments is None:
            segments = slic(
                image[:, :, :3],
                n_segments=50,
                compactness=10,
                start_label=0
            )

        explanation = self.explainer.explain_instance(
            image=image,
            classifier_fn=self._predict,
            labels=(class_idx,),
            hide_color=0,
            num_samples=self.num_samples,
            segmentation_fn=lambda x: segments
        )

        local_map = explanation.get_image_and_mask(
            label=class_idx,
            positive_only=False,
            num_features=10,
            hide_rest=False
        )[1]

        return explanation, local_map, segments, class_idx

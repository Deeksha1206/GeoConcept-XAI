import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from geoconcept_xai.models.baseline_cnn import (  # noqa: E402
    EuroSATCNNBaseline,
    count_trainable_parameters,
    load_baseline_checkpoint,
)
from geoconcept_xai.training.baseline import (  # noqa: E402
    class_index_mapping,
    classification_metrics,
    set_reproducible_seed,
)
from scripts.verify_eurosat_split import EXPECTED_CLASSES  # noqa: E402


class BaselineCNNTests(unittest.TestCase):
    def test_model_input_and_output_shapes(self):
        model = EuroSATCNNBaseline()
        logits = model(torch.zeros(2, 13, 64, 64))
        self.assertEqual(tuple(logits.shape), (2, 10))
        self.assertGreater(count_trainable_parameters(model), 0)

    def test_model_rejects_wrong_input_shape(self):
        model = EuroSATCNNBaseline()
        with self.assertRaisesRegex(ValueError, "Expected input shape"):
            model(torch.zeros(2, 12, 64, 64))

    def test_class_mapping_matches_preprocessing_order(self):
        mapping = class_index_mapping(list(EXPECTED_CLASSES))
        self.assertEqual(mapping["AnnualCrop"], 0)
        self.assertEqual(mapping["SeaLake"], 9)
        with self.assertRaisesRegex(RuntimeError, "Class order"):
            class_index_mapping(list(reversed(EXPECTED_CLASSES)))

    def test_initialization_is_reproducible_for_fixed_seed(self):
        set_reproducible_seed(731)
        first = EuroSATCNNBaseline()
        set_reproducible_seed(731)
        second = EuroSATCNNBaseline()
        for first_value, second_value in zip(
            first.state_dict().values(), second.state_dict().values()
        ):
            torch.testing.assert_close(first_value, second_value, rtol=0, atol=0)

    def test_metrics_keep_fixed_class_order(self):
        result = classification_metrics(
            targets=[0, 0, 1, 1],
            predictions=[0, 1, 1, 1],
            class_names=["AnnualCrop", "Forest"],
        )
        self.assertEqual(result["accuracy"], 0.75)
        self.assertEqual(result["balanced_accuracy"], 0.75)
        self.assertEqual(result["confusion_matrix"], [[1, 1], [0, 2]])
        self.assertEqual(result["per_class"]["AnnualCrop"]["support"], 2)

    def test_checkpoint_round_trip_loads_identical_logits(self):
        set_reproducible_seed(991)
        model = EuroSATCNNBaseline().eval()
        checkpoint = {
            "model_name": "EuroSATCNNBaseline",
            "model_config": model.model_config(),
            "model_state_dict": model.state_dict(),
        }
        inputs = torch.randn(1, 13, 64, 64)
        expected = model(inputs)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "baseline.pt"
            torch.save(checkpoint, path)
            restored, _ = load_baseline_checkpoint(path)
        torch.testing.assert_close(restored(inputs), expected, rtol=0, atol=0)


if __name__ == "__main__":
    unittest.main()

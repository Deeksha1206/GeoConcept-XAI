import sys
import tempfile
import unittest
from pathlib import Path

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from geoconcept_xai.models.geoconceptnet import (
    GeoConceptNet,
    GeoConceptNetConfig,
    count_trainable_parameters,
    load_geoconceptnet_checkpoint,
    parameter_count_by_module,
    save_geoconceptnet_checkpoint,
)


class GeoConceptNetTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def test_output_shapes_and_finite_values(self):
        model = GeoConceptNet().eval()
        inputs = torch.randn(2, 13, 64, 64)
        with torch.inference_mode():
            outputs = model(inputs)
        self.assertEqual(tuple(outputs.logits.shape), (2, 10))
        self.assertEqual(tuple(outputs.probabilities.shape), (2, 10))
        self.assertIsNone(outputs.features)
        self.assertTrue(torch.isfinite(outputs.logits).all())
        self.assertTrue(torch.isfinite(outputs.probabilities).all())
        torch.testing.assert_close(
            outputs.probabilities.sum(dim=-1),
            torch.ones(2),
            rtol=1e-5,
            atol=1e-6,
        )

    def test_intermediate_tensor_dimensions_and_attention_normalization(self):
        model = GeoConceptNet().eval()
        with torch.inference_mode():
            outputs = model(torch.randn(1, 13, 64, 64), return_features=True)
        self.assertIsNotNone(outputs.features)
        features = outputs.features
        self.assertEqual(tuple(features["spectral_features"].shape), (1, 16, 13, 16, 16))
        self.assertEqual(tuple(features["spectral_embeddings"].shape), (1, 256, 64))
        self.assertEqual(tuple(features["band_attention"].shape), (1, 13, 16, 16))
        self.assertEqual(tuple(features["spatial_features"].shape), (1, 96, 16, 16))
        self.assertEqual(tuple(features["spatial_attention"].shape), (1, 1, 16, 16))
        self.assertEqual(tuple(features["aligned_spatial_tokens"].shape), (1, 256, 64))
        self.assertEqual(tuple(features["fusion_gate"].shape), (1, 256, 64))
        self.assertEqual(tuple(features["fused_tokens"].shape), (1, 256, 64))
        self.assertEqual(tuple(features["spatial_tokens"].shape), (1, 256, 64))
        self.assertEqual(
            tuple(features["fusion_attention_spectral_queries_spatial"].shape),
            (1, 4, 256, 256),
        )
        self.assertEqual(
            tuple(features["fusion_attention_spatial_queries_spectral"].shape),
            (1, 4, 256, 256),
        )
        torch.testing.assert_close(
            features["band_attention"].sum(dim=1),
            torch.ones(1, 16, 16),
            rtol=1e-5,
            atol=1e-6,
        )
        for key in features:
            self.assertTrue(torch.isfinite(features[key]).all(), msg=key)

    def test_gradient_flows_through_all_branches_and_fusion(self):
        model = GeoConceptNet().train()
        inputs = torch.randn(2, 13, 64, 64)
        labels = torch.tensor([2, 7])
        torch.nn.functional.cross_entropy(model(inputs).logits, labels).backward()
        parameters = dict(model.named_parameters())
        for name in (
            "spectral_branch.encoder.0.weight",
            "spectral_branch.band_score.weight",
            "spatial_branch.stem.0.weight",
            "spatial_branch.spatial_attention.score.weight",
            "spatial_projection.weight",
            "fusion.spectral_queries_spatial.in_proj_weight",
            "fusion.spatial_queries_spectral.in_proj_weight",
            "fusion.gate.weight",
            "position_embedding",
            "transformer.layers.0.linear1.weight",
            "classifier.1.weight",
        ):
            gradient = parameters[name].grad
            self.assertIsNotNone(gradient, msg=name)
            self.assertTrue(torch.isfinite(gradient).all(), msg=name)
            self.assertGreater(float(gradient.abs().sum()), 0.0, msg=name)

    def test_initialization_is_deterministic_for_fixed_seed(self):
        torch.manual_seed(3264)
        first = GeoConceptNet()
        torch.manual_seed(3264)
        second = GeoConceptNet()
        for first_value, second_value in zip(
            first.state_dict().values(), second.state_dict().values()
        ):
            torch.testing.assert_close(first_value, second_value, rtol=0, atol=0)

    def test_parameter_count_breakdown_matches_trainable_total(self):
        model = GeoConceptNet()
        breakdown = parameter_count_by_module(model)
        total = count_trainable_parameters(model)
        self.assertGreater(total, 0)
        self.assertEqual(sum(breakdown.values()), total)
        self.assertTrue(
            {
                "spectral_branch",
                "spatial_branch",
                "spatial_projection",
                "fusion",
                "transformer",
                "classifier",
            }.issubset(breakdown)
        )

    def test_configuration_validates_attention_dimensions(self):
        with self.assertRaisesRegex(ValueError, "divisible"):
            GeoConceptNetConfig(embedding_dim=63, attention_heads=4)
        with self.assertRaisesRegex(ValueError, "13 input bands"):
            GeoConceptNetConfig(input_channels=12)

    def test_checkpoint_round_trip_preserves_logits_and_configuration(self):
        torch.manual_seed(84)
        model = GeoConceptNet().eval()
        inputs = torch.randn(1, 13, 64, 64)
        with torch.inference_mode():
            expected = model(inputs)
        with tempfile.TemporaryDirectory() as directory:
            checkpoint_path = Path(directory) / "geoconceptnet.pt"
            save_geoconceptnet_checkpoint(model, checkpoint_path)
            restored, checkpoint = load_geoconceptnet_checkpoint(checkpoint_path)
            with torch.inference_mode():
                actual = restored(inputs)
        self.assertEqual(checkpoint["model_name"], "GeoConceptNet")
        self.assertEqual(restored.model_config(), model.model_config())
        torch.testing.assert_close(actual.logits, expected.logits, rtol=0, atol=0)
        torch.testing.assert_close(
            actual.probabilities,
            expected.probabilities,
            rtol=0,
            atol=0,
        )

    def test_checkpoint_refuses_to_overwrite_an_existing_file(self):
        model = GeoConceptNet()
        with tempfile.TemporaryDirectory() as directory:
            checkpoint_path = Path(directory) / "geoconceptnet.pt"
            checkpoint_path.write_bytes(b"keep")
            with self.assertRaises(FileExistsError):
                save_geoconceptnet_checkpoint(model, checkpoint_path)
            self.assertEqual(checkpoint_path.read_bytes(), b"keep")


if __name__ == "__main__":
    unittest.main()

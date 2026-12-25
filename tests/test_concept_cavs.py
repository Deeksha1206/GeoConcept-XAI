import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from geoconcept_xai.concepts.cav import (
    InsufficientSamplesError,
    _validate_config,
    compute_tcav_directional_derivatives,
    evaluate_linear_cav,
    exclude_hdbscan_noise,
    fit_linear_cav,
    normalize_cav,
    run_cav_analysis,
    split_component_holdout,
)
from geoconcept_xai.concepts.feature_extraction import extract_representations
from geoconcept_xai.models.geoconceptnet import GeoConceptNet
from geoconcept_xai.models.geoconceptnet import GeoConceptNetOutput


class _AnalyticActivationModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.classifier = torch.nn.Linear(2, 2, bias=False)
        with torch.no_grad():
            self.classifier.weight.copy_(
                torch.tensor([[2.0, -1.0], [-0.5, 3.0]])
            )

    def forward(self, inputs, *, return_features=False):
        tokens = inputs[:, :2].unsqueeze(1).expand(-1, 4, -1)
        logits = self.classifier(tokens.mean(dim=1))
        return GeoConceptNetOutput(
            logits=logits,
            probabilities=torch.softmax(logits, dim=-1),
            features={"spatial_tokens": tokens} if return_features else None,
        )


class ConceptActivationVectorTests(unittest.TestCase):
    def test_hdbscan_noise_is_excluded_before_cav_training(self):
        labels = np.asarray([3, -1, 7, -1, 3], dtype=np.int64)
        activations = np.asarray(
            [[1.0, 0.0], [99.0, 99.0], [0.0, 1.0], [88.0, 88.0], [1.0, 0.0]],
            dtype=np.float32,
        )
        groups = ["g1", "g2", "g3", "g4", "g1"]
        metadata = [
            {"feature_row_index": str(index)}
            for index in range(labels.size)
        ]
        filtered_labels, filtered_activations, filtered_groups, filtered_metadata, noise_count = (
            exclude_hdbscan_noise(
                labels,
                activations,
                groups,
                metadata,
            )
        )
        np.testing.assert_array_equal(filtered_labels, np.asarray([0, 1, 0]))
        np.testing.assert_array_equal(
            filtered_activations,
            np.asarray([[1.0, 0.0], [0.0, 1.0], [1.0, 0.0]], dtype=np.float32),
        )
        self.assertEqual(filtered_groups, ["g1", "g3", "g1"])
        self.assertEqual([row["feature_row_index"] for row in filtered_metadata], ["0", "2", "4"])
        self.assertEqual(noise_count, 2)

        with self.assertRaisesRegex(RuntimeError, "no non-noise"):
            exclude_hdbscan_noise(
                np.asarray([-1, -1], dtype=np.int64),
                np.zeros((2, 2), dtype=np.float32),
                ["g1", "g2"],
                [{"feature_row_index": "0"}, {"feature_row_index": "1"}],
            )

    def test_cav_execution_rejects_synthetic_phase_artifacts(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            clustering_dir = root / "clustering"
            clustering_dir.mkdir()
            (clustering_dir / "clustering_metadata.json").write_text(
                json.dumps({"representation": "transformer_features"}),
                encoding="utf-8",
            )
            with patch(
                "geoconcept_xai.concepts.cav._validate_and_load_inputs",
                return_value={"synthetic_output": True},
            ):
                with self.assertRaisesRegex(RuntimeError, "synthetic fixtures"):
                    run_cav_analysis(
                        feature_dir=root / "features",
                        clustering_dir=clustering_dir,
                        checkpoint_path=root / "checkpoint.pt",
                        output_dir=root / "cav",
                        config_path=PROJECT_ROOT / "configs" / "concept_cav.json",
                    )

    def test_configuration_rejects_duplicate_seeds_and_invalid_thread_count(self):
        config = {
            "experiment_name": "synthetic_cav_test",
            "device": "cpu",
            "cpu_threads": 2,
            "random_seeds": [4, 4],
            "evaluation_component_fraction": 0.25,
            "minimum_samples_per_class": 2,
            "group_split_attempts": 10,
            "random_control_repeats": 1,
            "gradient_batch_size": 2,
            "classifier": {"C": 1.0, "max_iter": 100},
            "reliability_thresholds": {
                "minimum_mean_balanced_accuracy": 0.6,
                "minimum_mean_direction_cosine": 0.8,
            },
            "cluster_ids": None,
        }
        with self.assertRaisesRegex(ValueError, "random_seeds"):
            _validate_config(config)
        config["random_seeds"] = [4, 5]
        config["cpu_threads"] = 0
        with self.assertRaisesRegex(ValueError, "cpu_threads"):
            _validate_config(config)

    def test_separable_cav_is_unit_length_and_oriented_to_positive_concept(self):
        rng = np.random.default_rng(42)
        negative = rng.normal((-2.5, 0.0, 0.0), 0.25, size=(80, 3))
        positive = rng.normal((2.5, 0.0, 0.0), 0.25, size=(80, 3))
        features = np.concatenate((negative, positive)).astype(np.float32)
        labels = np.concatenate(
            (np.zeros(80, dtype=np.int64), np.ones(80, dtype=np.int64))
        )

        fit_indices = np.concatenate((np.arange(60), np.arange(80, 140)))
        evaluation_indices = np.concatenate((np.arange(60, 80), np.arange(140, 160)))
        direction, scaler, classifier = fit_linear_cav(
            features[fit_indices],
            labels[fit_indices],
            seed=17,
        )
        metrics = evaluate_linear_cav(
            features[evaluation_indices],
            labels[evaluation_indices],
            scaler,
            classifier,
        )

        self.assertAlmostEqual(float(np.linalg.norm(direction)), 1.0, places=6)
        self.assertGreater(float(direction[0]), 0.9)
        self.assertGreater(metrics["balanced_accuracy"], 0.95)

    def test_nonseparable_concept_reports_heldout_quality_without_claiming_success(self):
        rng = np.random.default_rng(202)
        features = rng.normal(size=(240, 5)).astype(np.float32)
        labels = rng.integers(0, 2, size=240, dtype=np.int64)
        direction, scaler, classifier = fit_linear_cav(
            features[:160],
            labels[:160],
            seed=99,
        )
        metrics = evaluate_linear_cav(
            features[160:],
            labels[160:],
            scaler,
            classifier,
        )

        self.assertTrue(np.isfinite(direction).all())
        self.assertGreaterEqual(metrics["balanced_accuracy"], 0.0)
        self.assertLess(metrics["balanced_accuracy"], 0.75)
        self.assertGreaterEqual(metrics["roc_auc"], 0.0)

    def test_component_holdout_is_reproducible_and_geographically_disjoint(self):
        labels = np.tile(np.asarray([0, 0, 1, 1], dtype=np.int64), 20)
        groups = np.repeat([f"component-{i}" for i in range(20)], 4)
        first = split_component_holdout(
            labels,
            groups,
            evaluation_fraction=0.25,
            seed=71,
            minimum_samples_per_class=4,
        )
        second = split_component_holdout(
            labels,
            groups,
            evaluation_fraction=0.25,
            seed=71,
            minimum_samples_per_class=4,
        )

        np.testing.assert_array_equal(first[0], second[0])
        np.testing.assert_array_equal(first[1], second[1])
        self.assertFalse(set(groups[first[0]]) & set(groups[first[1]]))
        self.assertEqual(first[2], second[2])

    def test_component_holdout_fails_when_both_folds_cannot_contain_both_classes(self):
        labels = np.asarray([1, 1, 1, 1, 0, 0, 0, 0], dtype=np.int64)
        groups = np.asarray(
            ["positive-only"] * 4 + ["negative-only"] * 4,
            dtype=str,
        )
        with self.assertRaises(InsufficientSamplesError):
            split_component_holdout(
                labels,
                groups,
                evaluation_fraction=0.5,
                seed=3,
                minimum_samples_per_class=1,
                attempts=12,
            )

    def test_component_holdout_rejects_missing_geographic_metadata(self):
        labels = np.asarray([0, 1, 0, 1], dtype=np.int64)
        with self.assertRaisesRegex(ValueError, "component_ids"):
            split_component_holdout(
                labels,
                ["component-a", "", "component-b", "component-c"],
                evaluation_fraction=0.5,
                seed=3,
                minimum_samples_per_class=1,
            )

    def test_cav_and_random_control_sampling_are_reproducible(self):
        from geoconcept_xai.concepts.cav import _random_control_sample

        indices = np.arange(60, dtype=np.int64)
        first = _random_control_sample(indices, samples_per_class=12, seed=8)
        second = _random_control_sample(indices, samples_per_class=12, seed=8)
        np.testing.assert_array_equal(first[0], second[0])
        np.testing.assert_array_equal(first[1], second[1])
        self.assertEqual(np.unique(first[0]).size, first[0].size)
        self.assertEqual(np.count_nonzero(first[1] == 1), 12)
        self.assertEqual(np.count_nonzero(first[1] == 0), 12)

    def test_zero_norm_and_nonfinite_cavs_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "zero"):
            normalize_cav(np.zeros(4, dtype=np.float32))
        with self.assertRaisesRegex(ValueError, "nonfinite"):
            normalize_cav(np.asarray([1.0, np.nan], dtype=np.float32))

    def test_invalid_activation_dimensions_and_nonfinite_values_are_rejected(self):
        labels = np.asarray([0, 0, 1, 1], dtype=np.int64)
        with self.assertRaisesRegex(ValueError, "two-dimensional"):
            fit_linear_cav(np.ones(4), labels)
        with self.assertRaisesRegex(ValueError, "nonfinite"):
            fit_linear_cav(
                np.asarray([[0.0], [1.0], [np.inf], [2.0]], dtype=np.float32),
                labels,
            )

    def test_directional_derivative_matches_analytic_model_gradient(self):
        model = _AnalyticActivationModel().eval()
        inputs = torch.tensor(
            [[0.2, 0.4], [-1.0, 3.0]],
            dtype=torch.float32,
        )
        direction = np.asarray([1.0, 0.0], dtype=np.float32)

        derivatives, pooled = compute_tcav_directional_derivatives(
            model,
            inputs,
            direction,
            [0, 1],
        )

        np.testing.assert_allclose(
            derivatives[:, 0, :],
            np.asarray([[2.0, -0.5], [2.0, -0.5]], dtype=np.float32),
            rtol=1e-6,
            atol=1e-6,
        )
        np.testing.assert_allclose(pooled, inputs.numpy(), rtol=0, atol=0)

    def test_directional_derivative_rejects_dimension_mismatch_and_zero_direction(self):
        model = _AnalyticActivationModel().eval()
        inputs = torch.ones((2, 2), dtype=torch.float32)
        with self.assertRaisesRegex(RuntimeError, "incompatible"):
            compute_tcav_directional_derivatives(
                model,
                inputs,
                np.ones(3, dtype=np.float32),
                [0],
            )
        with self.assertRaisesRegex(ValueError, "zero-norm"):
            compute_tcav_directional_derivatives(
                model,
                inputs,
                np.zeros(2, dtype=np.float32),
                [0],
            )

    def test_phase5_transformer_representation_matches_live_model_activation(self):
        torch.manual_seed(2026)
        model = GeoConceptNet().eval()
        inputs = torch.randn((1, 13, 64, 64), dtype=torch.float32)
        representations = extract_representations(model, inputs)

        derivatives, pooled = compute_tcav_directional_derivatives(
            model,
            inputs,
            np.ones(64, dtype=np.float32),
            [0],
        )

        self.assertEqual(representations["transformer_features"].shape, (1, 64))
        np.testing.assert_allclose(
            pooled,
            representations["transformer_features"],
            rtol=1e-4,
            atol=1e-5,
        )
        self.assertEqual(derivatives.shape, (1, 1, 1))


if __name__ == "__main__":
    unittest.main()

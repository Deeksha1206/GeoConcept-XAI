import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from geoconcept_xai.concepts.feature_extraction import (
    REPRESENTATION_DIMENSIONS,
    checkpoint_identity,
    extract_representations,
    index_manifest_rows,
    load_trained_geoconceptnet,
    sha256_file,
)
from geoconcept_xai.models.geoconceptnet import (
    GeoConceptNet,
    GeoConceptNetConfig,
    save_geoconceptnet_checkpoint,
)
from scripts import preprocess_eurosat


def _write_synthetic_checkpoint(path, model, include_metadata=True):
    save_geoconceptnet_checkpoint(model, path)
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    checkpoint["epoch"] = 1
    checkpoint["validation"] = {
        "loss": 1.0,
        "macro_f1": 0.5,
        "accuracy": 0.5,
    }
    if include_metadata:
        _, split_metadata, manifest_sha256, split_metadata_sha256 = (
            preprocess_eurosat.load_verified_manifest()
        )
        normalization_path = preprocess_eurosat.OUTPUT_PATH
        normalization = json.loads(
            normalization_path.read_text(encoding="utf-8-sig")
        )
        checkpoint["metadata"] = {
            "experiment_name": "synthetic-unit-test-only",
            "seed": 84,
            "manifest_sha256": manifest_sha256,
            "split_metadata_sha256": split_metadata_sha256,
            "normalization_sha256": sha256_file(normalization_path),
            "model_config_sha256": sha256_file(
                PROJECT_ROOT / "configs" / "geoconceptnet.json"
            ),
            "split_designation": split_metadata["split"]["designation"],
            "geographic_split_caveat": (
                "Synthetic test fixture; not training evidence."
            ),
            "class_names": normalization["input"]["label_encoding"][
                "classes_in_index_order"
            ],
            "parameter_count": sum(
                parameter.numel() for parameter in model.parameters()
            ),
        }
    torch.save(checkpoint, path)


class FeatureExtractionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        cls.model_config_path = PROJECT_ROOT / "configs" / "geoconceptnet.json"

    def test_untrained_synthetic_representations_have_expected_shapes_and_finite_values(self):
        model = GeoConceptNet().cpu().eval()
        inputs = torch.randn(2, 13, 64, 64)
        representations = extract_representations(model, inputs)
        self.assertEqual(set(representations), set(REPRESENTATION_DIMENSIONS))
        for name, values in representations.items():
            self.assertEqual(
                values.shape,
                (2, REPRESENTATION_DIMENSIONS[name]),
            )
            self.assertEqual(values.dtype, np.float32)
            self.assertTrue(np.isfinite(values).all(), msg=name)

    def test_extract_representations_is_deterministic_for_fixed_seed(self):
        torch.manual_seed(600)
        model = GeoConceptNet().cpu().eval()
        inputs = torch.randn(1, 13, 64, 64)
        first = extract_representations(model, inputs)
        torch.manual_seed(600)
        model = GeoConceptNet().cpu().eval()
        second = extract_representations(model, inputs)
        for name in first:
            np.testing.assert_array_equal(first[name], second[name])

    def test_invalid_input_shape_and_dtype_are_rejected(self):
        model = GeoConceptNet().cpu().eval()
        with self.assertRaisesRegex(ValueError, "Expected input shape"):
            extract_representations(model, torch.zeros(1, 12, 64, 64))
        with self.assertRaisesRegex(ValueError, "Expected float32"):
            extract_representations(model, torch.zeros(1, 13, 64, 64, dtype=torch.float64))

    def test_manifest_and_first_batch_paths_align_in_training_split(self):
        rows, _, _, _ = preprocess_eurosat.load_verified_manifest()
        norm = preprocess_eurosat.OUTPUT_PATH
        normalization = __import__("json").loads(
            norm.read_text(encoding="utf-8-sig")
        )
        train_rows = [row for row in rows if row["split_name"] == "train"]
        _, _, batch_paths = next(
            preprocess_eurosat.iter_normalized_batches(
                train_rows,
                "train",
                normalization,
                batch_size=8,
            )
        )
        manifest_paths = [
            row["relative_tiff_path"]
            for row in train_rows[:8]
        ]
        self.assertEqual(batch_paths, manifest_paths)

    def test_manifest_split_index_preserves_order_and_rejects_duplicates(self):
        rows, _, _, _ = preprocess_eurosat.load_verified_manifest()
        indexed = index_manifest_rows(rows)
        train_paths = [
            row["relative_tiff_path"]
            for row in indexed["train"]
        ]
        original_train_paths = [
            row["relative_tiff_path"]
            for row in rows
            if row["split_name"] == "train"
        ]
        self.assertEqual(train_paths, original_train_paths)
        duplicate = [dict(rows[0]), dict(rows[0])]
        with self.assertRaisesRegex(RuntimeError, "Duplicate manifest"):
            index_manifest_rows(duplicate)
        missing_split = [dict(row) for row in rows if row["split_name"] != "test"]
        with self.assertRaisesRegex(RuntimeError, "missing split entries"):
            index_manifest_rows(missing_split)

    def test_synthetic_checkpoint_load_and_architecture_validation(self):
        torch.manual_seed(84)
        model = GeoConceptNet().eval()
        _, _, manifest_sha256, split_metadata_sha256 = (
            preprocess_eurosat.load_verified_manifest()
        )
        norm = preprocess_eurosat.OUTPUT_PATH
        with tempfile.TemporaryDirectory() as directory:
            checkpoint_path = Path(directory) / "synthetic.pt"
            _write_synthetic_checkpoint(checkpoint_path, model)
            restored, checkpoint, identity = load_trained_geoconceptnet(
                checkpoint_path,
                self.model_config_path,
                manifest_sha256=manifest_sha256,
                split_metadata_sha256=split_metadata_sha256,
                normalization_sha256=__import__(
                    "geoconcept_xai.concepts.feature_extraction",
                    fromlist=["sha256_file"],
                ).sha256_file(norm),
            )
            self.assertIsInstance(restored, GeoConceptNet)
            self.assertEqual(checkpoint["model_name"], "GeoConceptNet")
            self.assertEqual(identity["sha256"], checkpoint_identity(checkpoint_path)["sha256"])

    def test_real_extraction_loader_rejects_missing_checkpoint_metadata(self):
        model = GeoConceptNet().eval()
        _, _, manifest_sha256, split_metadata_sha256 = (
            preprocess_eurosat.load_verified_manifest()
        )
        with tempfile.TemporaryDirectory() as directory:
            checkpoint_path = Path(directory) / "synthetic_missing_metadata.pt"
            _write_synthetic_checkpoint(
                checkpoint_path,
                model,
                include_metadata=False,
            )
            with self.assertRaisesRegex(RuntimeError, "missing training metadata"):
                load_trained_geoconceptnet(
                    checkpoint_path,
                    self.model_config_path,
                    manifest_sha256=manifest_sha256,
                    split_metadata_sha256=split_metadata_sha256,
                    normalization_sha256=sha256_file(
                        preprocess_eurosat.OUTPUT_PATH
                    ),
                )

    def test_checkpoint_architecture_mismatch_is_rejected(self):
        model = GeoConceptNet(
            GeoConceptNetConfig(embedding_dim=32, attention_heads=4)
        )
        _, _, manifest_sha256, split_metadata_sha256 = (
            preprocess_eurosat.load_verified_manifest()
        )
        with tempfile.TemporaryDirectory() as directory:
            checkpoint_path = Path(directory) / "wrong_config.pt"
            save_geoconceptnet_checkpoint(model, checkpoint_path)
            with self.assertRaisesRegex(RuntimeError, "does not match"):
                load_trained_geoconceptnet(
                    checkpoint_path,
                    self.model_config_path,
                    manifest_sha256=manifest_sha256,
                    split_metadata_sha256=split_metadata_sha256,
                    normalization_sha256=(
                        __import__(
                            "geoconcept_xai.concepts.feature_extraction",
                            fromlist=["sha256_file"],
                        ).sha256_file(preprocess_eurosat.OUTPUT_PATH)
                    ),
                )


if __name__ == "__main__":
    unittest.main()

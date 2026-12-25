import json
import sys
import tempfile
import unittest
from pathlib import Path

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from geoconcept_xai.concepts.integration import (
    artifact_is_synthetic,
    ensure_output_parent,
    require_matching_artifact_origin,
    validate_feature_artifact_provenance,
    verify_checkpoint_readiness,
    verify_phase_artifact_contract,
)
from geoconcept_xai.models.geoconceptnet import (
    GeoConceptNet,
    save_geoconceptnet_checkpoint,
)
from geoconcept_xai.concepts.feature_extraction import sha256_file
from scripts import preprocess_eurosat


def _checkpoint_metadata(model):
    _, split_metadata, manifest_sha256, split_metadata_sha256 = (
        preprocess_eurosat.load_verified_manifest()
    )
    normalization_path = preprocess_eurosat.OUTPUT_PATH
    normalization = json.loads(normalization_path.read_text(encoding="utf-8-sig"))
    model_config_path = PROJECT_ROOT / "configs" / "geoconceptnet.json"
    return {
        "experiment_name": "synthetic-unit-test-only",
        "seed": 20261214,
        "manifest_sha256": manifest_sha256,
        "split_metadata_sha256": split_metadata_sha256,
        "normalization_sha256": sha256_file(normalization_path),
        "model_config_sha256": sha256_file(model_config_path),
        "split_designation": split_metadata["split"]["designation"],
        "geographic_split_caveat": "Synthetic test fixture; not training evidence.",
        "class_names": normalization["input"]["label_encoding"][
            "classes_in_index_order"
        ],
        "parameter_count": sum(parameter.numel() for parameter in model.parameters()),
    }


def _save_checkpoint(path, model, metadata):
    save_geoconceptnet_checkpoint(model, path)
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    checkpoint["epoch"] = 1
    checkpoint["validation"] = {
        "loss": 1.0,
        "macro_f1": 0.5,
        "accuracy": 0.5,
    }
    if metadata is not None:
        checkpoint["metadata"] = metadata
    torch.save(checkpoint, path)


class ConceptIntegrationTests(unittest.TestCase):
    def test_atomic_output_parent_is_created_without_writing_output(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            output = root / "missing" / "nested" / "artifact"
            resolved = ensure_output_parent(output)
            self.assertEqual(resolved, output.resolve())
            self.assertTrue(output.parent.is_dir())
            self.assertFalse(output.exists())

    def test_synthetic_checkpoint_passes_architecture_and_provenance_shape(self):
        torch.manual_seed(20261214)
        model = GeoConceptNet().eval()
        with tempfile.TemporaryDirectory() as directory:
            checkpoint = Path(directory) / "synthetic.pt"
            save_geoconceptnet_checkpoint(model, checkpoint)
            report = verify_checkpoint_readiness(
                checkpoint,
                PROJECT_ROOT / "configs" / "geoconceptnet.json",
                require_training_metadata=False,
            )
            self.assertTrue(report["cpu_load"])
            self.assertTrue(report["state_dict_strict"])
            self.assertEqual(report["split_counts"]["train"], 18796)
            self.assertEqual(report["split_counts"]["validation"], 4103)
            self.assertEqual(report["split_counts"]["test"], 4101)
            self.assertEqual(len(report["band_order"]), 13)
            self.assertEqual(len(report["class_names"]), 10)

    def test_missing_real_checkpoint_is_reported_without_loading(self):
        with tempfile.TemporaryDirectory() as directory:
            missing = Path(directory) / "missing.pt"
            with self.assertRaisesRegex(FileNotFoundError, "Checkpoint"):
                verify_checkpoint_readiness(
                    missing,
                    PROJECT_ROOT / "configs" / "geoconceptnet.json",
                )

    def test_strict_checkpoint_validation_rejects_missing_metadata(self):
        model = GeoConceptNet().eval()
        with tempfile.TemporaryDirectory() as directory:
            checkpoint = Path(directory) / "synthetic_missing_metadata.pt"
            _save_checkpoint(checkpoint, model, metadata=None)
            with self.assertRaisesRegex(RuntimeError, "missing training metadata"):
                verify_checkpoint_readiness(
                    checkpoint,
                    PROJECT_ROOT / "configs" / "geoconceptnet.json",
                )

    def test_strict_checkpoint_validation_rejects_incomplete_metadata(self):
        model = GeoConceptNet().eval()
        metadata = _checkpoint_metadata(model)
        metadata.pop("normalization_sha256")
        with tempfile.TemporaryDirectory() as directory:
            checkpoint = Path(directory) / "synthetic_incomplete_metadata.pt"
            _save_checkpoint(checkpoint, model, metadata)
            with self.assertRaisesRegex(RuntimeError, "metadata is incomplete"):
                verify_checkpoint_readiness(
                    checkpoint,
                    PROJECT_ROOT / "configs" / "geoconceptnet.json",
                )

    def test_strict_checkpoint_validation_rejects_incompatible_provenance(self):
        model = GeoConceptNet().eval()
        metadata = _checkpoint_metadata(model)
        metadata["manifest_sha256"] = "0" * 64
        with tempfile.TemporaryDirectory() as directory:
            checkpoint = Path(directory) / "synthetic_incompatible_metadata.pt"
            _save_checkpoint(checkpoint, model, metadata)
            with self.assertRaisesRegex(RuntimeError, "provenance mismatch"):
                verify_checkpoint_readiness(
                    checkpoint,
                    PROJECT_ROOT / "configs" / "geoconceptnet.json",
                )

    def test_strict_checkpoint_validation_accepts_complete_metadata(self):
        model = GeoConceptNet().eval()
        with tempfile.TemporaryDirectory() as directory:
            checkpoint = Path(directory) / "synthetic_valid_metadata.pt"
            _save_checkpoint(checkpoint, model, _checkpoint_metadata(model))
            report = verify_checkpoint_readiness(
                checkpoint,
                PROJECT_ROOT / "configs" / "geoconceptnet.json",
            )
            self.assertTrue(report["training_metadata_present"])
            self.assertTrue(report["state_dict_strict"])

    def test_missing_phase_artifacts_are_reported_not_fabricated(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            report = verify_phase_artifact_contract(
                root / "features",
                root / "clustering",
                root / "prototypes",
            )
            self.assertFalse(report["ready"])
            self.assertGreater(len(report["missing"]), 0)

    def test_synthetic_provenance_requires_and_propagates_explicit_origin(self):
        synthetic = {
            "synthetic_output": True,
            "synthetic_reason": "Synthetic unit-test artifact only.",
        }
        self.assertTrue(artifact_is_synthetic(synthetic, "Phase 5"))
        self.assertTrue(
            require_matching_artifact_origin(
                synthetic,
                synthetic.copy(),
                parent_stage="Phase 5",
                child_stage="Phase 6",
            )
        )
        with self.assertRaisesRegex(RuntimeError, "boolean synthetic_output"):
            artifact_is_synthetic({}, "Phase 5")
        with self.assertRaisesRegex(RuntimeError, "nonempty synthetic_reason"):
            artifact_is_synthetic({"synthetic_output": True}, "Phase 5")
        with self.assertRaisesRegex(RuntimeError, "contradicts"):
            artifact_is_synthetic(
                {
                    "synthetic_output": False,
                    "synthetic_reason": "Synthetic source",
                },
                "Phase 5",
            )
        with self.assertRaisesRegex(RuntimeError, "does not match"):
            require_matching_artifact_origin(
                synthetic,
                {"synthetic_output": False},
                parent_stage="Phase 5",
                child_stage="Phase 6",
            )

    def test_real_feature_provenance_rejects_missing_or_incompatible_hashes(self):
        with tempfile.TemporaryDirectory() as directory:
            feature_dir = Path(directory)
            (feature_dir / "feature_metadata.json").write_text(
                json.dumps({"synthetic_output": False}),
                encoding="utf-8",
            )
            with self.assertRaisesRegex(RuntimeError, "provenance mismatch"):
                validate_feature_artifact_provenance(feature_dir)
            _, _, manifest_sha256, split_metadata_sha256 = (
                preprocess_eurosat.load_verified_manifest()
            )
            normalization_path = preprocess_eurosat.OUTPUT_PATH
            model_config_path = PROJECT_ROOT / "configs" / "geoconceptnet.json"
            artifact_hashes = {}
            for split_name in ("train", "validation", "test"):
                split_dir = feature_dir / split_name
                split_dir.mkdir()
                representation_path = split_dir / "fused.npy"
                representation_path.write_bytes(b"synthetic-only fixture")
                metadata_path = split_dir / "sample_metadata.csv"
                metadata_path.write_bytes(b"synthetic-only fixture")
                artifact_hashes[f"{split_name}/fused.npy"] = sha256_file(
                    representation_path
                )
                artifact_hashes[f"{split_name}/sample_metadata.csv"] = sha256_file(
                    metadata_path
                )
            artifact_hashes["train/fused.npy"] = "0" * 64
            report = {
                "synthetic_output": False,
                "manifest_sha256": manifest_sha256,
                "split_metadata_sha256": split_metadata_sha256,
                "normalization_sha256": sha256_file(normalization_path),
                "model_config_sha256": sha256_file(model_config_path),
                "normalization_fit_split": "train",
                "representations": {"fused": {"shape": [4]}},
                "artifact_sha256": artifact_hashes,
                "checkpoint": {"path": "missing.pt", "sha256": "a" * 64},
            }
            (feature_dir / "feature_metadata.json").write_text(
                json.dumps(report),
                encoding="utf-8",
            )
            with self.assertRaisesRegex(RuntimeError, "artifact hash mismatch"):
                validate_feature_artifact_provenance(feature_dir)

    def test_synthetic_artifacts_cannot_pass_real_integration_readiness(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            feature_dir = root / "features"
            clustering_dir = root / "clustering"
            prototype_dir = root / "prototypes"
            for split in ("train", "validation", "test"):
                split_dir = feature_dir / split
                split_dir.mkdir(parents=True)
                (split_dir / "sample_metadata.csv").write_text("x\n", encoding="utf-8")
                (split_dir / "fused.npy").write_bytes(b"synthetic fixture")
            clustering_dir.mkdir()
            prototype_dir.mkdir()
            for name in (
                "train_cluster_assignments.npy",
                "train_cluster_assignments.csv",
                "fitted_clustering.npz",
            ):
                (clustering_dir / name).write_bytes(b"synthetic fixture")
            origin = {
                "synthetic_output": True,
                "synthetic_reason": "Synthetic unit-test artifact only.",
            }
            (feature_dir / "feature_metadata.json").write_text(
                json.dumps(origin),
                encoding="utf-8",
            )
            (clustering_dir / "clustering_metadata.json").write_text(
                json.dumps(origin),
                encoding="utf-8",
            )
            (prototype_dir / "prototypes.json").write_text(
                json.dumps(origin),
                encoding="utf-8",
            )
            (prototype_dir / "cluster_sizes.csv").write_text(
                "cluster_id,count\n",
                encoding="utf-8",
            )
            _report, is_synthetic = validate_feature_artifact_provenance(feature_dir)
            self.assertTrue(is_synthetic)
            readiness = verify_phase_artifact_contract(
                feature_dir,
                clustering_dir,
                prototype_dir,
            )
            self.assertFalse(readiness["ready"])
            self.assertIn("Synthetic artifacts", readiness["note"])


if __name__ == "__main__":
    unittest.main()

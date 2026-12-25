import csv
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from geoconcept_xai.concepts.clustering import ConceptKMeans
from geoconcept_xai.concepts.geographic_stability import (
    _concept_stability_summaries,
    _geographic_group_summaries,
    _validate_config,
    align_cluster_labels,
    partition_metrics,
    per_concept_jaccard,
    run_geographic_stability,
)
from geoconcept_xai.concepts.integration import sha256_file
from scripts import preprocess_eurosat


def _synthetic_config(path: Path) -> Path:
    config = {
        "experiment_name": "synthetic_geographic_stability_test",
        "device": "cpu",
        "random_seeds": [41, 42, 43],
        "spatial_group_resampling": {
            "replicates": 3,
            "group_fraction": 0.5,
            "seed": 71,
        },
        "thresholds": {
            "minimum_concept_samples": 3,
            "minimum_concept_fraction": 0.05,
            "minimum_region_samples": 2,
            "unstable_mean_jaccard": 0.5,
        },
        "nmi_average_method": "arithmetic",
    }
    path.write_text(json.dumps(config), encoding="utf-8")
    return path


def _build_synthetic_artifacts(root: Path, manifest_bundle, group_limit=12):
    rows, _split_metadata, manifest_sha256, split_metadata_sha256 = manifest_bundle
    by_component = {}
    for row in rows:
        if row["split_name"] == "train":
            by_component.setdefault(row["component_id"], []).append(row)
    selected_groups = [
        (component_id, group_rows[:3])
        for component_id, group_rows in by_component.items()
        if len(group_rows) >= 3
    ][:group_limit]
    if len(selected_groups) != group_limit:
        raise AssertionError("Verified manifest lacks enough multi-sample groups")

    rng = np.random.default_rng(20261224)
    centers = np.asarray(
        [
            [-6.0, -4.0, 0.0, 1.0],
            [0.0, 6.0, 2.0, -1.0],
            [6.0, -2.0, -3.0, 2.0],
        ],
        dtype=np.float32,
    )
    train_features = []
    train_rows = []
    for component_id, component_rows in selected_groups:
        for concept_id, manifest_row in enumerate(component_rows):
            train_features.append(
                centers[concept_id]
                + rng.normal(0.0, 0.04, size=centers.shape[1]).astype(np.float32)
            )
            train_rows.append(
                {
                    "feature_row_index": str(len(train_rows)),
                    "relative_tiff_path": manifest_row["relative_tiff_path"],
                    "class_label": manifest_row["class_label"],
                    "class_index": "0",
                    "split_name": "train",
                    "source_sha256": manifest_row["source_sha256"],
                    "component_id": component_id,
                }
            )
    features = np.asarray(train_features, dtype=np.float32)

    feature_dir = root / "features"
    train_dir = feature_dir / "train"
    train_dir.mkdir(parents=True)
    np.save(train_dir / "fused.npy", features)
    with (train_dir / "sample_metadata.csv").open(
        "w", newline="", encoding="utf-8"
    ) as stream:
        writer = csv.DictWriter(stream, fieldnames=list(train_rows[0]))
        writer.writeheader()
        writer.writerows(train_rows)

    model_config_path = PROJECT_ROOT / "configs" / "geoconceptnet.json"
    normalization_path = preprocess_eurosat.OUTPUT_PATH
    feature_report = {
        "experiment_name": "synthetic_unit_test_only",
        "synthetic_output": True,
        "synthetic_reason": "Synthetic geographic stability unit-test artifacts only.",
        "manifest_sha256": manifest_sha256,
        "split_metadata_sha256": split_metadata_sha256,
        "normalization_sha256": sha256_file(normalization_path),
        "model_config_sha256": sha256_file(model_config_path),
        "normalization_fit_split": "train",
        "representations": {
            "fused": {"shape": [features.shape[1]], "dtype": "float32"}
        },
        "splits": {"train": {"sample_count": features.shape[0]}},
    }
    (feature_dir / "feature_metadata.json").write_text(
        json.dumps(feature_report),
        encoding="utf-8",
    )

    model = ConceptKMeans(
        k=3,
        pca_components=3,
        seed=17,
        n_init=5,
        max_iter=100,
        sample_metric_size=features.shape[0],
    )
    fitted = model.fit(features)
    clustering_dir = root / "clustering"
    clustering_dir.mkdir()
    np.save(clustering_dir / "train_cluster_assignments.npy", fitted["labels"])
    np.savez(clustering_dir / "fitted_clustering.npz", **model.state_dict())
    with (clustering_dir / "train_cluster_assignments.csv").open(
        "w", newline="", encoding="utf-8"
    ) as stream:
        fields = [
            "cluster_id",
            "assignment_confidence",
            "feature_row_index",
            "relative_tiff_path",
            "class_label",
            "split_name",
            "source_sha256",
            "component_id",
        ]
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for index, row in enumerate(train_rows):
            writer.writerow(
                {
                    "cluster_id": int(fitted["labels"][index]),
                    "assignment_confidence": 1.0,
                    "feature_row_index": index,
                    "relative_tiff_path": row["relative_tiff_path"],
                    "class_label": row["class_label"],
                    "split_name": "train",
                    "source_sha256": row["source_sha256"],
                    "component_id": row["component_id"],
                }
            )
    (clustering_dir / "clustering_metadata.json").write_text(
        json.dumps(
            {
                "experiment_name": "synthetic_unit_test_only",
                "representation": "fused",
                "train_only": True,
                "test_used_only_for_assignment": True,
                "synthetic_output": True,
                "synthetic_reason": feature_report["synthetic_reason"],
                "n_init": 5,
                "max_iter": 100,
                "split_counts": {"train": features.shape[0]},
                "selected": {
                    "selection_status": "valid",
                    "k": 3,
                    "pca_components": 3,
                    "seed": 17,
                },
                "provenance": {
                    "feature_metadata_sha256": sha256_file(
                        feature_dir / "feature_metadata.json"
                    ),
                    "training_features_sha256": sha256_file(
                        train_dir / "fused.npy"
                    ),
                },
            }
        ),
        encoding="utf-8",
    )
    synthetic_manifest_rows = [
        row
        for _component_id, group_rows in selected_groups
        for row in group_rows
    ]
    synthetic_manifest_bundle = (
        synthetic_manifest_rows,
        _split_metadata,
        manifest_sha256,
        split_metadata_sha256,
    )
    return feature_dir, clustering_dir, train_rows, synthetic_manifest_bundle


class GeographicConceptStabilityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.manifest_bundle = preprocess_eurosat.load_verified_manifest()

    def _run(
        self,
        feature_dir,
        clustering_dir,
        output_dir,
        config_path,
        manifest_bundle=None,
    ):
        with mock.patch(
            "geoconcept_xai.concepts.geographic_stability."
            "preprocess_eurosat.load_verified_manifest",
            return_value=manifest_bundle or self.manifest_bundle,
        ):
            return run_geographic_stability(
                feature_dir=feature_dir,
                clustering_dir=clustering_dir,
                output_dir=output_dir,
                config_path=config_path,
            )

    def test_seed_and_spatial_runs_are_stable_and_write_machine_report(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            feature_dir, clustering_dir, _, fixture_manifest = _build_synthetic_artifacts(
                root,
                self.manifest_bundle,
            )
            config_path = _synthetic_config(root / "config.json")
            report = self._run(
                feature_dir,
                clustering_dir,
                root / "stability",
                config_path,
                manifest_bundle=fixture_manifest,
            )
            self.assertTrue(
                (
                    root
                    / "stability"
                    / "geographic_stability_report.json"
                ).is_file()
            )
            self.assertTrue(report["synthetic_output"])
            self.assertEqual(
                report["synthetic_reason"],
                "Synthetic geographic stability unit-test artifacts only.",
            )
            self.assertTrue(
                all(
                    not concept["unstable"] and not concept["underrepresented"]
                    for concept in report["concepts"]
                )
            )
            self.assertEqual(
                report["sample_scope"]["validation_features_loaded"],
                False,
            )
            self.assertEqual(
                report["sample_scope"]["test_features_loaded"],
                False,
            )
            self.assertEqual(
                report["random_seed_stability"]["pairwise_common_sample_metrics"][
                    "mean_adjusted_rand_index"
                ],
                1.0,
            )
            self.assertEqual(
                report["spatial_group_resampling"][
                    "pairwise_common_sample_metrics"
                ]["mean_adjusted_rand_index"],
                1.0,
            )
            self.assertTrue(
                (
                    root
                    / "stability"
                    / "utm_zone_cluster_distribution.csv"
                ).is_file()
            )

    def test_analysis_is_reproducible_for_fixed_inputs_and_seeds(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            feature_dir, clustering_dir, _, fixture_manifest = _build_synthetic_artifacts(
                root,
                self.manifest_bundle,
            )
            config_path = _synthetic_config(root / "config.json")
            first = self._run(
                feature_dir,
                clustering_dir,
                root / "first",
                config_path,
                manifest_bundle=fixture_manifest,
            )
            second = self._run(
                feature_dir,
                clustering_dir,
                root / "second",
                config_path,
                manifest_bundle=fixture_manifest,
            )
            self.assertEqual(
                first["random_seed_stability"],
                second["random_seed_stability"],
            )
            self.assertEqual(
                first["spatial_group_resampling"],
                second["spatial_group_resampling"],
            )
            with np.load(
                root / "first" / "common_training_assignments.npz",
                allow_pickle=False,
            ) as first_assignments:
                with np.load(
                    root / "second" / "common_training_assignments.npz",
                    allow_pickle=False,
                ) as second_assignments:
                    for key in first_assignments.files:
                        np.testing.assert_array_equal(
                            first_assignments[key],
                            second_assignments[key],
                        )

    def test_permutation_invariant_metrics_and_hungarian_alignment(self):
        reference = np.tile(np.asarray([0, 1, 2], dtype=np.int64), 100)
        candidate = np.where(reference == 0, 2, np.where(reference == 2, 1, 0))
        metrics = partition_metrics(reference, candidate)
        aligned, mapping = align_cluster_labels(reference, candidate, 3)
        self.assertEqual(metrics["adjusted_rand_index"], 1.0)
        self.assertEqual(metrics["normalized_mutual_information"], 1.0)
        np.testing.assert_array_equal(aligned, reference)
        self.assertEqual(mapping, {0: 1, 1: 2, 2: 0})
        self.assertEqual(
            per_concept_jaccard(reference, aligned, 3),
            {0: 1.0, 1: 1.0, 2: 1.0},
        )

    def test_unstable_partitions_receive_low_agreement_and_jaccard(self):
        reference = np.tile(np.asarray([0, 1, 2], dtype=np.int64), 400)
        candidate = np.random.default_rng(11).integers(0, 3, size=reference.size)
        aligned, _ = align_cluster_labels(reference, candidate, 3)
        metrics = partition_metrics(reference, candidate)
        scores = per_concept_jaccard(reference, aligned, 3)
        self.assertLess(metrics["adjusted_rand_index"], 0.05)
        self.assertLess(metrics["normalized_mutual_information"], 0.1)
        self.assertLess(float(np.mean(list(scores.values()))), 0.25)

    def test_unstable_and_underrepresented_concepts_are_flagged(self):
        reference = np.asarray([0] * 70 + [1] * 25 + [2] * 5, dtype=np.int64)
        candidate = np.random.default_rng(18).integers(
            0,
            3,
            size=reference.size,
        )
        aligned, _ = align_cluster_labels(reference, candidate, 3)
        comparison = {
            "per_concept_jaccard": {
                str(key): value
                for key, value in per_concept_jaccard(reference, aligned, 3).items()
            }
        }
        summaries = _concept_stability_summaries(
            reference,
            [f"component_{index % 10}" for index in range(reference.size)],
            [str(index % 2 + 30) for index in range(reference.size)],
            [comparison, comparison],
            [comparison, comparison],
            {
                "minimum_concept_samples": 10,
                "minimum_concept_fraction": 0.1,
                "unstable_mean_jaccard": 0.9,
            },
        )
        self.assertTrue(summaries[2]["underrepresented"])
        self.assertTrue(any(summary["unstable"] for summary in summaries))

    def test_geographic_distribution_counts_components_and_zones(self):
        labels = np.asarray([0, 1, 1, 1, 0], dtype=np.int64)
        component_summary = _geographic_group_summaries(
            ["c1", "c1", "c2", "c2", "c2"],
            labels,
            cluster_count=2,
            minimum_samples=2,
        )
        zone_summary = _geographic_group_summaries(
            ["31", "31", "32", "32", "32"],
            labels,
            cluster_count=2,
            minimum_samples=2,
        )
        self.assertEqual(component_summary[0]["sample_count"], 2)
        self.assertEqual(component_summary[0]["cluster_0_count"], 1)
        self.assertEqual(zone_summary[1]["sample_count"], 3)
        self.assertTrue(zone_summary[1]["low_support"] is False)

    def test_missing_geographic_metadata_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            feature_dir, clustering_dir, _, fixture_manifest = _build_synthetic_artifacts(
                root,
                self.manifest_bundle,
            )
            config_path = _synthetic_config(root / "config.json")
            rows, split_metadata, manifest_hash, split_hash = fixture_manifest
            incomplete_rows = [dict(row) for row in rows]
            for row in incomplete_rows:
                if row["split_name"] == "train":
                    row.pop("utm_zone", None)
            incomplete_bundle = (
                incomplete_rows,
                split_metadata,
                manifest_hash,
                split_hash,
            )
            with mock.patch(
                "geoconcept_xai.concepts.geographic_stability."
                "preprocess_eurosat.load_verified_manifest",
                return_value=incomplete_bundle,
            ):
                with self.assertRaisesRegex(ValueError, "utm_zone"):
                    run_geographic_stability(
                        feature_dir=feature_dir,
                        clustering_dir=clustering_dir,
                        output_dir=root / "stability",
                        config_path=config_path,
                    )

    def test_insufficient_spatial_groups_and_invalid_config_are_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            feature_dir, clustering_dir, _, fixture_manifest = _build_synthetic_artifacts(
                root,
                self.manifest_bundle,
                group_limit=2,
            )
            config_path = _synthetic_config(root / "config.json")
            with self.assertRaisesRegex(ValueError, "at least three"):
                self._run(
                    feature_dir,
                    clustering_dir,
                    root / "stability",
                    config_path,
                    manifest_bundle=fixture_manifest,
                )

        invalid_config = {
            "experiment_name": "invalid-test",
            "device": "cpu",
            "random_seeds": [1],
            "spatial_group_resampling": {
                "replicates": 1,
                "group_fraction": 1.0,
                "seed": 1,
            },
            "thresholds": {
                "minimum_concept_samples": 1,
                "minimum_concept_fraction": 0.0,
                "minimum_region_samples": 1,
                "unstable_mean_jaccard": 0.5,
            },
            "nmi_average_method": "arithmetic",
        }
        with self.assertRaisesRegex(ValueError, "random_seeds"):
            _validate_config(invalid_config)


if __name__ == "__main__":
    unittest.main()

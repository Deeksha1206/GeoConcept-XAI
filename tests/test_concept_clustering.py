import csv
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
from sklearn.cluster import HDBSCAN

import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from geoconcept_xai.concepts.clustering import (
    ConceptGMM,
    ConceptHDBSCAN,
    ConceptKMeans,
    clustering_distance_confidence,
    hdbscan_downstream_assignment,
    load_feature_dir,
    load_phase5_feature_set,
    run_clustering,
    run_clustering_comparison,
    stability_across_seeds,
)


def synthetic_features(samples=240, seed=20261214):
    rng = np.random.default_rng(seed)
    parts = []
    labels = []
    for label, center in enumerate((-4.0, 0.0, 4.0)):
        count = samples // 3
        parts.append(
            np.column_stack(
                (
                    rng.normal(center, 0.4, count),
                    rng.normal(-center, 0.4, count),
                    rng.normal(center / 2, 0.4, count),
                    rng.normal(0.0, 0.2, count),
                )
            )
        )
        labels.extend([label] * count)
    order = np.arange(len(labels))
    np.random.default_rng(seed + 1).shuffle(order)
    values = np.vstack(parts).astype(np.float32)
    return values[order], np.asarray(labels)[order]


def write_phase5_fixture(directory: Path, *, validation_offset=0.0, test_offset=0.0):
    train, train_labels = synthetic_features(240, 1)
    validation, validation_labels = synthetic_features(90, 2)
    test, test_labels = synthetic_features(60, 3)
    if validation_offset:
        validation = validation + np.random.default_rng(202).normal(
            validation_offset,
            0.1,
            validation.shape,
        ).astype(np.float32)
    if test_offset:
        test = test + np.random.default_rng(303).normal(
            test_offset,
            0.1,
            test.shape,
        ).astype(np.float32)
    splits = {
        "train": (train, train_labels),
        "validation": (validation, validation_labels),
        "test": (test, test_labels),
    }
    for split_name, (features, labels) in splits.items():
        split_dir = directory / split_name
        split_dir.mkdir(parents=True)
        np.save(split_dir / "fused.npy", features)
        with (split_dir / "sample_metadata.csv").open(
            "w", newline="", encoding="utf-8"
        ) as stream:
            writer = csv.DictWriter(
                stream,
                fieldnames=[
                    "feature_row_index",
                    "relative_tiff_path",
                    "class_label",
                    "split_name",
                    "source_sha256",
                    "component_id",
                ],
            )
            writer.writeheader()
            for index, label in enumerate(labels):
                writer.writerow(
                    {
                        "feature_row_index": index,
                        "relative_tiff_path": f"{split_name}/{index}.tif",
                        "class_label": f"class_{label}",
                        "split_name": split_name,
                        "source_sha256": "a" * 64,
                        "component_id": f"cmp_{index % 10}",
                    }
                )
    (directory / "feature_metadata.json").write_text(
        json.dumps(
            {
                "synthetic_output": True,
                "synthetic_reason": "Synthetic unit-test features only.",
            }
        ),
        encoding="utf-8",
    )


class ConceptClusteringTests(unittest.TestCase):
    def test_installed_hdbscan_has_no_native_out_of_sample_prediction(self):
        estimator = HDBSCAN()
        self.assertFalse(hasattr(estimator, "approximate_predict"))
        self.assertFalse(hasattr(estimator, "prediction_data"))
        try:
            HDBSCAN(prediction_data=True)
        except TypeError as error:
            self.assertIn("prediction_data", str(error))
        else:
            self.fail("This HDBSCAN implementation unexpectedly supports prediction_data")

    def test_hdbscan_noise_is_preserved_and_downstream_ids_are_contiguous(self):
        labels = np.asarray([3, -1, 7, 3, -1, 7], dtype=np.int64)
        remapped, mapping, non_noise = hdbscan_downstream_assignment(labels)
        np.testing.assert_array_equal(
            remapped,
            np.asarray([0, -1, 1, 0, -1, 1], dtype=np.int64),
        )
        self.assertEqual(mapping, {3: 0, 7: 1})
        np.testing.assert_array_equal(
            non_noise,
            np.asarray([0, 2, 3, 5]),
        )

    def test_hdbscan_all_noise_returns_no_concepts_safely(self):
        remapped, mapping, non_noise = hdbscan_downstream_assignment(
            np.asarray([-1, -1, -1], dtype=np.int64)
        )
        np.testing.assert_array_equal(
            remapped,
            np.asarray([-1, -1, -1], dtype=np.int64),
        )
        self.assertEqual(mapping, {})
        self.assertEqual(non_noise.size, 0)

    def test_gmm_is_training_only_reproducible_and_predicts_out_of_sample(self):
        features, _ = synthetic_features()
        train = features[:180]
        heldout = features[180:]
        first = ConceptGMM(
            k=3,
            pca_components=3,
            seed=23,
            covariance_type="full",
            n_init=3,
        )
        second = ConceptGMM(
            k=3,
            pca_components=3,
            seed=23,
            covariance_type="full",
            n_init=3,
        )
        first_fit = first.fit(train)
        second_fit = second.fit(train)
        np.testing.assert_array_equal(first_fit["labels"], second_fit["labels"])
        first_labels, first_confidence = first.predict(heldout)
        second_labels, second_confidence = second.predict(heldout)
        np.testing.assert_array_equal(first_labels, second_labels)
        np.testing.assert_array_equal(first_confidence, second_confidence)
        self.assertTrue(np.isfinite(first_confidence).all())
        self.assertGreaterEqual(float(first_confidence.min()), 0.0)
        self.assertLessEqual(float(first_confidence.max()), 1.0)

    def test_hdbscan_separates_noise_and_supports_deterministic_training_fit(self):
        rng = np.random.default_rng(20261214)
        dense = np.vstack(
            (
                rng.normal((-4.0, 0.0, 0.0), 0.25, size=(80, 3)),
                rng.normal((4.0, 0.0, 0.0), 0.25, size=(80, 3)),
            )
        ).astype(np.float32)
        outliers = np.asarray([[20.0, 20.0, 20.0]], dtype=np.float32)
        features = np.vstack((dense, outliers))
        first = ConceptHDBSCAN(
            pca_components=3,
            seed=31,
            min_cluster_size=10,
        )
        second = ConceptHDBSCAN(
            pca_components=3,
            seed=31,
            min_cluster_size=10,
        )
        first_fit = first.fit(features)
        second_fit = second.fit(features)
        np.testing.assert_array_equal(first_fit["labels"], second_fit["labels"])
        self.assertFalse(hasattr(first.model, "approximate_predict"))
        self.assertGreaterEqual(
            int(first_fit["metrics"]["cluster_count"]),
            2,
        )
        self.assertGreaterEqual(
            int(first_fit["metrics"]["noise_count"]),
            0,
        )
        labels, confidence = first.predict(features)
        self.assertEqual(labels.shape, (features.shape[0],))
        self.assertTrue(np.isfinite(confidence).all())

    def test_gmm_and_hdbscan_reject_insufficient_or_invalid_configuration(self):
        features, _ = synthetic_features()
        with self.assertRaisesRegex(ValueError, "k must be at least"):
            ConceptGMM(k=1, pca_components=3, seed=1).fit(features)
        with self.assertRaisesRegex(ValueError, "covariance_type"):
            ConceptGMM(
                k=2,
                pca_components=3,
                seed=1,
                covariance_type="invalid",
            )
        with self.assertRaisesRegex(ValueError, "min_cluster_size"):
            ConceptHDBSCAN(
                pca_components=3,
                seed=1,
                min_cluster_size=1,
            )

    def test_distance_confidence_orders_relative_separation(self):
        close = clustering_distance_confidence(
            np.asarray([1.0, 1.1, 4.0], dtype=np.float32),
            0,
        )
        separated = clustering_distance_confidence(
            np.asarray([1.0, 3.0, 5.0], dtype=np.float32),
            0,
        )
        self.assertGreater(separated, close)
        self.assertGreaterEqual(separated, 0.0)
        self.assertLessEqual(separated, 1.0)
        self.assertAlmostEqual(
            clustering_distance_confidence(
                np.asarray([1.0, 1.0, 4.0], dtype=np.float32),
                0,
            ),
            0.0,
        )
        self.assertAlmostEqual(
            clustering_distance_confidence(
                np.asarray([0.0, 2.0, 5.0], dtype=np.float32),
                0,
            ),
            1.0,
        )
        self.assertEqual(
            clustering_distance_confidence(
                np.asarray([0.0, 0.0], dtype=np.float32),
                0,
            ),
            0.0,
        )

    def test_distance_confidence_rejects_invalid_edge_cases(self):
        with self.assertRaisesRegex(ValueError, "at least two"):
            clustering_distance_confidence(np.asarray([1.0]), 0)
        with self.assertRaisesRegex(ValueError, "nonfinite"):
            clustering_distance_confidence(np.asarray([1.0, np.nan]), 0)
        with self.assertRaisesRegex(ValueError, "negative"):
            clustering_distance_confidence(np.asarray([1.0, -1.0]), 0)
        with self.assertRaisesRegex(ValueError, "outside"):
            clustering_distance_confidence(np.asarray([1.0, 2.0]), 2)

    def test_known_clusters_recover_three_groups(self):
        features, labels = synthetic_features()
        model = ConceptKMeans(k=3, pca_components=3, seed=20261214, n_init=10)
        fitted = model.fit(features)
        self.assertEqual(len(np.unique(fitted["labels"])), 3)
        predicted, confidence = model.predict(features)
        np.testing.assert_array_equal(predicted, fitted["labels"])
        self.assertTrue(np.isfinite(confidence).all())
        self.assertGreater(fitted["metrics"]["silhouette"], 0.45)

    def test_reproducible_fitting(self):
        features, _ = synthetic_features()
        first = ConceptKMeans(k=3, pca_components=3, seed=77, n_init=10)
        second = ConceptKMeans(k=3, pca_components=3, seed=77, n_init=10)
        first_fit = first.fit(features)
        second_fit = second.fit(features)
        np.testing.assert_array_equal(first_fit["labels"], second_fit["labels"])
        np.testing.assert_array_equal(
            first.model.cluster_centers_,
            second.model.cluster_centers_,
        )

    def test_fit_is_training_only_and_validation_predict_only(self):
        features, _ = synthetic_features()
        train = features[:180]
        validation = features[180:]
        model = ConceptKMeans(k=3, pca_components=3, seed=9, n_init=10)
        model.fit(train)
        train_mean = model.scaler.mean_.copy()
        train_scale = model.scaler.scale_.copy()
        model.predict(validation)
        np.testing.assert_array_equal(train_mean, model.scaler.mean_)
        np.testing.assert_array_equal(train_scale, model.scaler.scale_)

    def test_invalid_inputs_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "at least 2"):
            ConceptKMeans(k=1, pca_components=3, seed=1)
        with self.assertRaisesRegex(ValueError, "two-dimensional"):
            ConceptKMeans(k=2, pca_components=2, seed=1).fit(np.ones(10))
        with self.assertRaisesRegex(ValueError, "nonfinite"):
            ConceptKMeans(k=2, pca_components=2, seed=1).fit(
                np.array([[0.0, 1.0], [np.nan, 2.0]])
            )
        with self.assertRaisesRegex(ValueError, "degenerate"):
            ConceptKMeans(k=2, pca_components=2, seed=1).fit(
                np.ones((4, 2), dtype=np.float32)
            )
        with self.assertRaisesRegex(ValueError, "k=3"):
            ConceptKMeans(k=3, pca_components=2, seed=1).fit(
                np.ones((3, 2), dtype=np.float32)
                + np.array([[0.0, 1.0], [1.0, 0.0], [2.0, 1.0]])
            )

    def test_insufficient_or_empty_clusters_are_rejected(self):
        features = np.arange(12, dtype=np.float32).reshape(4, 3)
        with self.assertRaisesRegex(ValueError, "k"):
            ConceptKMeans(k=4, pca_components=2, seed=1).fit(features)

    def test_phase5_fixture_alignment_and_assignment(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            feature_dir = root / "features"
            write_phase5_fixture(feature_dir)
            data = load_phase5_feature_set(feature_dir, "fused")
            self.assertEqual(data["train_features"].shape[0], 240)
            self.assertEqual(data["validation_features"].shape[0], 90)
            self.assertEqual(data["test_features"].shape[0], 60)
            features, rows = load_feature_dir(
                feature_dir / "train",
                "fused",
            )
            self.assertEqual(features.shape[0], len(rows))

    def test_artifact_round_trip_and_test_assignment(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            feature_dir = root / "features"
            output_dir = root / "clustering"
            write_phase5_fixture(feature_dir)
            metadata = run_clustering(
                feature_dir=feature_dir,
                output_dir=output_dir,
                representation="fused",
                cluster_counts=[3],
                pca_components=[3],
                stability_seeds=[101, 102, 103],
                seed=20261214,
                n_init=10,
                metric_sample_size=120,
            )
            self.assertTrue((output_dir / "fitted_clustering.npz").is_file())
            self.assertTrue(
                (output_dir / "clustering_metadata.json").is_file()
            )
            assignments = np.load(output_dir / "test_cluster_assignments.npy")
            confidence = np.load(output_dir / "test_cluster_confidence.npy")
            self.assertEqual(assignments.shape, (60,))
            self.assertEqual(confidence.shape, (60,))
            np.testing.assert_array_equal(
                np.load(output_dir / "train_cluster_assignments.npy").shape,
                (240,),
            )
            np.load(output_dir / "fitted_clustering.npz")
            self.assertEqual(
                metadata["split_counts"],
                {"train": 240, "validation": 90, "test": 60},
            )
            self.assertTrue(metadata["synthetic_output"])
            self.assertEqual(metadata["synthetic_reason"], "Synthetic unit-test features only.")
            self.assertEqual(metadata["selection_data_scope"], "training features only")
            self.assertTrue(
                all("validation_metrics" not in candidate for candidate in metadata["candidate_results"])
            )

    def test_stability_across_seeds(self):
        features, _ = synthetic_features()
        result = stability_across_seeds(
            features,
            k=3,
            pca_components=3,
            seeds=[10, 11, 12],
            n_init=10,
            sample_metric_size=500,
        )
        self.assertGreaterEqual(result["mean_adjusted_rand"], 0.95)
        self.assertGreaterEqual(result["minimum_adjusted_rand"], 0.95)

    def test_clustering_comparison_writes_gmm_hdbscan_synthetic_reports(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            feature_dir = root / "features"
            output_dir = root / "comparison"
            write_phase5_fixture(feature_dir)
            report = run_clustering_comparison(
                feature_dir=feature_dir,
                output_dir=output_dir,
                representations=["fused"],
                algorithms=["gmm", "hdbscan"],
                cluster_counts=[3],
                pca_components=[3],
                stability_seeds=[101, 102, 103],
                seed=20261214,
                n_init=5,
                metric_sample_size=120,
                hdbscan_min_cluster_sizes=[5, 10],
            )
            self.assertTrue(report["synthetic_output"])
            self.assertTrue(report["training_only"])
            self.assertIn("gmm", report["results"]["fused"])
            self.assertIn("hdbscan", report["results"]["fused"])
            self.assertTrue(
                (output_dir / "clustering_comparison_report.json").is_file()
            )
            for algorithm in ("gmm", "hdbscan"):
                algorithm_report = report["results"]["fused"][algorithm]
                self.assertIn(
                    algorithm_report["selection_status"],
                    ("valid", "no_valid_candidate"),
                )
                if algorithm_report["selection_status"] == "valid":
                    artifact_dir = Path(algorithm_report["output_dir"])
                    self.assertTrue(artifact_dir.is_dir())
            hdbscan_report = report["results"]["fused"]["hdbscan"]
            if hdbscan_report["selection_status"] == "valid":
                hdbscan_dir = Path(hdbscan_report["output_dir"])
                training_labels = np.load(
                    hdbscan_dir / "train_cluster_assignments.npy"
                )
                training_confidence = np.load(
                    hdbscan_dir / "train_cluster_confidence.npy"
                )
                self.assertEqual(training_labels.shape, training_confidence.shape)
                noise_mask = training_labels == -1
                np.testing.assert_array_equal(
                    training_confidence[noise_mask],
                    np.zeros(
                        int(noise_mask.sum()),
                        dtype=np.float32,
                    ),
                )

    def test_invalid_cluster_counts_and_missing_representation(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            feature_dir = root / "features"
            write_phase5_fixture(feature_dir)
            with self.assertRaisesRegex(ValueError, "at least 2"):
                run_clustering(
                    feature_dir=feature_dir,
                    output_dir=root / "bad",
                    representation="fused",
                    cluster_counts=[1],
                    pca_components=[3],
                    stability_seeds=[1, 2],
                    seed=1,
                )
            with self.assertRaisesRegex(FileNotFoundError, "missing"):
                load_feature_dir(feature_dir / "train", "missing")

    def test_validation_and_test_changes_cannot_change_selected_training_model(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            runs = {
                "baseline": (0.0, 0.0),
                "validation_changed": (1000.0, 0.0),
                "test_changed": (0.0, -1000.0),
            }
            reports = {}
            for name, (validation_offset, test_offset) in runs.items():
                feature_dir = root / name / "features"
                output_dir = root / name / "clustering"
                feature_dir.parent.mkdir()
                write_phase5_fixture(
                    feature_dir,
                    validation_offset=validation_offset,
                    test_offset=test_offset,
                )
                reports[name] = run_clustering(
                    feature_dir=feature_dir,
                    output_dir=output_dir,
                    representation="fused",
                    cluster_counts=[2, 3],
                    pca_components=[2, 3],
                    stability_seeds=[11, 12],
                    seed=17,
                    n_init=5,
                    metric_sample_size=120,
                )

            baseline_selected = reports["baseline"]["selected"]
            baseline_train = np.load(
                root / "baseline" / "clustering" / "train_cluster_assignments.npy"
            )
            with np.load(
                root / "baseline" / "clustering" / "fitted_clustering.npz",
                allow_pickle=False,
            ) as baseline_model:
                baseline_state = {
                    key: baseline_model[key].copy()
                    for key in baseline_model.files
                }

            for name in ("validation_changed", "test_changed"):
                self.assertEqual(reports[name]["selected"], baseline_selected)
                np.testing.assert_array_equal(
                    np.load(root / name / "clustering" / "train_cluster_assignments.npy"),
                    baseline_train,
                )
                with np.load(
                    root / name / "clustering" / "fitted_clustering.npz",
                    allow_pickle=False,
                ) as changed_model:
                    for key, expected in baseline_state.items():
                        np.testing.assert_array_equal(changed_model[key], expected)

    def test_run_clustering_creates_nonexistent_output_parent(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            feature_dir = root / "features"
            write_phase5_fixture(feature_dir)
            output_dir = root / "missing" / "nested" / "clustering"
            metadata = run_clustering(
                feature_dir=feature_dir,
                output_dir=output_dir,
                representation="fused",
                cluster_counts=[3],
                pca_components=[3],
                stability_seeds=[101, 102],
                seed=20261214,
                n_init=5,
                metric_sample_size=60,
            )
            self.assertTrue(output_dir.is_dir())
            self.assertEqual(metadata["selected"]["k"], 3)


if __name__ == "__main__":
    unittest.main()

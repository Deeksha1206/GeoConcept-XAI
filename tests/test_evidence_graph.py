"""Tests for the SQLite evidence graph schema."""

import sqlite3
import tempfile
import unittest

from pathlib import Path
from contextlib import closing
import json

from sklearn import metrics
from src.geoconcept_xai.evidence.store import (
    initialize_database,
    register_dataset,
    register_split,
    register_model,
    register_run,
    register_artifact,
    register_metric,
    register_geographic_result,
    get_geographic_results,
    get_run_metrics,
    get_run_artifacts,
)


class EvidenceGraphTests(unittest.TestCase):

    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.database_path = Path(self.temp_dir.name) / "evidence.db"
        initialize_database(self.database_path)

    def tearDown(self):
        self.temp_dir.cleanup()

    def test_all_application_tables_are_created(self):
        expected_tables = {
            "datasets",
            "splits",
            "models",
            "runs",
            "artifacts",
            "metrics",
            "training_epochs",
            "geographic_results",
            "evidence_links",
        }

        with closing(sqlite3.connect(self.database_path)) as connection:
            actual_tables = {
                row[0]
                for row in connection.execute(
                    "SELECT name FROM sqlite_master WHERE type = 'table'"
                )
            }

        self.assertTrue(expected_tables.issubset(actual_tables))

    def test_foreign_key_rejects_unknown_dataset(self):
        with closing(sqlite3.connect(self.database_path)) as connection:
            connection.execute("PRAGMA foreign_keys = ON")

            with self.assertRaises(sqlite3.IntegrityError):
                connection.execute(
                    """
                    INSERT INTO splits (split_id, dataset_id, designation)
                    VALUES (?, ?, ?)
                    """,
                    ("split_1", "missing_dataset", "spatial_test"),
                )

    def test_invalid_run_status_is_rejected(self):
        with closing(sqlite3.connect(self.database_path)) as connection:
            with self.assertRaises(sqlite3.IntegrityError):
                connection.execute(
                    """
                    INSERT INTO runs (run_id, experiment_name, status)
                    VALUES (?, ?, ?)
                    """,
                    ("run_1", "test_experiment", "invalid_status"),
                )

    def test_dataset_registration(self):
        register_dataset(
            self.database_path,
            "eurosat_ms_v2",
            "EuroSAT Multispectral",
            "v2",
            "https://zenodo.org/records/7711810",
            {"archive_md5": "091174add3c8e680a49244acf185b9f0"},
        )

        with closing(sqlite3.connect(self.database_path)) as connection:
            row = connection.execute(
                """
                SELECT dataset_id, name, version, source, provenance_json
                FROM datasets
                WHERE dataset_id = ?
                """,
                ("eurosat_ms_v2",),
            ).fetchone()

        self.assertIsNotNone(row)
        self.assertEqual(
            row[:4],
            (
                "eurosat_ms_v2",
                "EuroSAT Multispectral",
                "v2",
                "https://zenodo.org/records/7711810",
            ),
        )
        self.assertIn("091174add3c8e680a49244acf185b9f0", row[4])

    def test_split_registration(self):
        register_dataset(
            self.database_path,
            "eurosat_ms_v2",
            "EuroSAT Multispectral",
            "v2",
            "https://zenodo.org/records/7711810",
            {"archive_md5": "091174add3c8e680a49244acf185b9f0"},
        )

        register_split(
            self.database_path,
            "eurosat_spatial_v1",
            "eurosat_ms_v2",
            "spatially_separated_sample_level",
            "f0de68e0edd3873b9a909f1f29e0ab925debcadfbdc8546ee7aae21158453988",
            "d91f694bca8ed1c7ad6876f66014eb4dd686ccd533141244c1ce07330f23fe79",
        )

        with closing(sqlite3.connect(self.database_path)) as connection:
            row = connection.execute(
                """
                SELECT split_id, dataset_id, designation,
                       manifest_sha256, metadata_sha256
                FROM splits
                WHERE split_id = ?
                """,
                ("eurosat_spatial_v1",),
            ).fetchone()

        self.assertIsNotNone(row)
        self.assertEqual(row[0], "eurosat_spatial_v1")
        self.assertEqual(row[1], "eurosat_ms_v2")
        self.assertEqual(row[2], "spatially_separated_sample_level")
        self.assertEqual(
            row[3],
            "f0de68e0edd3873b9a909f1f29e0ab925debcadfbdc8546ee7aae21158453988",
        )
        self.assertEqual(
            row[4],
            "d91f694bca8ed1c7ad6876f66014eb4dd686ccd533141244c1ce07330f23fe79",
        )
    def test_model_registration(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            database_path = Path(temp_dir) / "evidence.db"
            initialize_database(database_path)

            register_model(
                database_path,
                model_id="baseline_cnn_v1",
                name="EuroSATCNNBaseline",
                architecture={"input_channels": 13, "num_classes": 10},
                config_sha256="test-config-hash",
            )

            with closing(sqlite3.connect(database_path)) as connection:
                row = connection.execute(
                    "SELECT model_id, name, architecture_json, config_sha256 "
                    "FROM models"
                ).fetchone()

            self.assertEqual(row[0], "baseline_cnn_v1")
            self.assertEqual(row[1], "EuroSATCNNBaseline")
            self.assertEqual(
                json.loads(row[2]),
                {"input_channels": 13, "num_classes": 10},
            )
            self.assertEqual(row[3], "test-config-hash")
    def test_run_registration(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            database_path = Path(temp_dir) / "evidence.db"
            initialize_database(database_path)

            register_dataset(
                database_path,
                dataset_id="eurosat_v2",
                name="EuroSAT-MS",
                version="v2",
                source="Zenodo",
                provenance={"channels": 13},
            )

            register_split(
                database_path,
                split_id="spatial_split_v1",
                dataset_id="eurosat_v2",
                designation="spatially_separated_sample_level",
                manifest_sha256="manifest-hash",
                metadata_sha256="metadata-hash",
            )

            register_model(
                database_path,
                model_id="baseline_cnn_v1",
                name="EuroSATCNNBaseline",
                architecture={"input_channels": 13, "num_classes": 10},
                config_sha256="model-config-hash",
            )

            register_run(
                database_path,
                run_id="run_test_001",
                experiment_name="baseline_test",
                status="completed",
                dataset_id="eurosat_v2",
                split_id="spatial_split_v1",
                model_id="baseline_cnn_v1",
                seed=42,
                environment={"python": "3.12"},
                config={"batch_size": 32},
                started_at="2026-12-20T10:00:00",
                completed_at="2026-12-20T10:10:00",
                interpretation_limits="Test run only",
            )

            with closing(sqlite3.connect(database_path)) as connection:
                row = connection.execute(
                    """
                    SELECT run_id, experiment_name, status, seed,
                           environment_json, config_json
                    FROM runs
                    """
                ).fetchone()

            self.assertEqual(row[0], "run_test_001")
            self.assertEqual(row[1], "baseline_test")
            self.assertEqual(row[2], "completed")
            self.assertEqual(row[3], 42)
            self.assertEqual(json.loads(row[4]), {"python": "3.12"})
            self.assertEqual(json.loads(row[5]), {"batch_size": 32})

    def test_artifact_registration(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            database_path = Path(temp_dir) / "evidence.db"
            initialize_database(database_path)

            register_artifact(
                database_path,
                artifact_id="artifact_test_001",
                run_id=None,
                artifact_type="evaluation_report",
                path="reports/test/evaluation.json",
                sha256="test-artifact-hash",
                metadata={"format": "json"},
            )

            with closing(sqlite3.connect(database_path)) as connection:
                row = connection.execute(
                    """
                    SELECT artifact_id, artifact_type, path,
                           sha256, metadata_json
                    FROM artifacts
                    """
                ).fetchone()

            self.assertEqual(row[0], "artifact_test_001")
            self.assertEqual(row[1], "evaluation_report")
            self.assertEqual(row[2], "reports/test/evaluation.json")
            self.assertEqual(row[3], "test-artifact-hash")
            self.assertEqual(json.loads(row[4]), {"format": "json"})
    def test_metric_registration(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            database_path = Path(temp_dir) / "evidence.db"
            initialize_database(database_path)

            register_dataset(
                database_path,
                dataset_id="eurosat_v2",
                name="EuroSAT-MS",
                version="v2",
                source="Zenodo",
                provenance={"channels": 13},
            )

            register_split(
                database_path,
                split_id="spatial_split_v1",
                dataset_id="eurosat_v2",
                designation="spatially_separated_sample_level",
                manifest_sha256="manifest-hash",
                metadata_sha256="metadata-hash",
            )

            register_model(
                database_path,
                model_id="baseline_cnn_v1",
                name="EuroSATCNNBaseline",
                architecture={"input_channels": 13, "num_classes": 10},
                config_sha256="model-config-hash",
            )

            register_run(
                database_path,
                run_id="run_test_001",
                experiment_name="baseline_test",
                status="completed",
                dataset_id="eurosat_v2",
                split_id="spatial_split_v1",
                model_id="baseline_cnn_v1",
                seed=42,
                environment={"python": "3.12"},
                config={"batch_size": 32},
            )

            register_metric(
                database_path,
                run_id="run_test_001",
                metric_name="accuracy",
                metric_value=0.91,
                evaluation_split="test",
            )

            with closing(sqlite3.connect(database_path)) as connection:
                row = connection.execute(
                    """
                    SELECT run_id, metric_name, metric_value,
                           evaluation_split, class_label
                    FROM metrics
                    """
                ).fetchone()

            self.assertEqual(row[0], "run_test_001")
            self.assertEqual(row[1], "accuracy")
            self.assertAlmostEqual(row[2], 0.91)
            self.assertEqual(row[3], "test")
            self.assertIsNone(row[4])
    def test_geographic_result_registration(self):
        register_dataset(
            self.database_path,
            "dataset-1",
            "EuroSAT-MS",
            "v2",
            "test-source",
            {},
        )
        register_split(
            self.database_path,
            "split-1",
            "dataset-1",
            "spatially_separated_sample_level",
            "manifest-hash",
            "metadata-hash",
        )
        register_model(
            self.database_path,
            "model-1",
            "BaselineCNN",
            {},
            "config-hash",
        )
        register_run(
            self.database_path,
            "run-1",
            "test-run",
            "completed",
            "dataset-1",
            "split-1",
            "model-1",
            42,
            {},
            {},
        )

        register_geographic_result(
            self.database_path,
            "run-1",
            "component-1",
            100,
            0.91,
            0.89,
            "reliable",
        )

        with closing(sqlite3.connect(self.database_path)) as connection:
            row = connection.execute(
                "SELECT component_id, sample_count, accuracy, macro_f1, status "
                "FROM geographic_results"
            ).fetchone()

        self.assertEqual(row, ("component-1", 100, 0.91, 0.89, "reliable"))

    def test_geographic_result_rejects_negative_sample_count(self):
        with self.assertRaises(ValueError):
            register_geographic_result(
                self.database_path,
                "run-1",
                "component-1",
                -1,
                0.91,
                0.89,
                "reliable",
            )

    def test_geographic_result_rejects_invalid_status(self):
        with self.assertRaises(ValueError):
            register_geographic_result(
                self.database_path,
                "run-1",
                "component-1",
                100,
                0.91,
                0.89,
                "unknown",
            )

    def test_get_geographic_results(self):
            register_dataset(
            self.database_path,
            "dataset-1",
            "EuroSAT-MS",
            "v2",
            "test-source",
            {},
        )
            register_split(
                self.database_path,
                "split-1",
                "dataset-1",
                "spatially_separated_sample_level",
                "manifest-hash",
                "metadata-hash",
            )
            register_model(
                self.database_path,
                "model-1",
                "BaselineCNN",
                {},
                "config-hash",
            )
            register_run(
                self.database_path,
                "run-1",
                "test-run",
                "completed",
                "dataset-1",
                "split-1",
                "model-1",
                42,
                {},
                {},
            )
            register_geographic_result(
                self.database_path,
                "run-1",
                "component-1",
                100,
                0.91,
                0.89,
                "reliable",
            )

            results = get_geographic_results(self.database_path, "run-1")

            self.assertEqual(len(results), 1)
            self.assertEqual(results[0]["component_id"], "component-1")
            self.assertEqual(results[0]["sample_count"], 100)
            self.assertAlmostEqual(results[0]["accuracy"], 0.91)
            self.assertAlmostEqual(results[0]["macro_f1"], 0.89)
            self.assertEqual(results[0]["status"], "reliable")

    def test_get_geographic_results_for_unknown_run(self):
        results = get_geographic_results(
        self.database_path,
        "unknown-run",
    )

        self.assertEqual(results, [])
    def test_get_geographic_results_rejects_empty_run_id(self):
        with self.assertRaises(ValueError):
            get_geographic_results(
                self.database_path,
                "",
            )

    def test_get_run_metrics(self):
        register_dataset(
            self.database_path,
            "dataset-1",
            "EuroSAT-MS",
            "v2",
            "test-source",
            {},
        )
        register_split(
            self.database_path,
            "split-1",
            "dataset-1",
            "spatially_separated_sample_level",
            "manifest-hash",
            "metadata-hash",
        )
        register_model(
            self.database_path,
            "model-1",
            "BaselineCNN",
            {},
            "config-hash",
        )
        register_run(
            self.database_path,
            "run-1",
            "test-run",
            "completed",
            "dataset-1",
            "split-1",
            "model-1",
            42,
            {},
            {},
        )
        register_metric(
            self.database_path,
            "run-1",
            "accuracy",
            0.91,
            "test",
        )

        metrics = get_run_metrics(self.database_path, "run-1")

        self.assertEqual(len(metrics), 1)
        self.assertEqual(metrics[0]["metric_name"], "accuracy")
        self.assertAlmostEqual(metrics[0]["metric_value"], 0.91)
        self.assertEqual(metrics[0]["evaluation_split"], "test")
        self.assertIsNone(metrics[0]["class_label"])

    def test_get_run_metrics_for_unknown_run(self):
        metrics = get_run_metrics(self.database_path, "unknown_run")
        self.assertEqual(metrics, [])

 

    def test_get_run_artifacts(self):
            with tempfile.TemporaryDirectory() as temp_dir:
                database_path = Path(temp_dir) / "evidence.db"
            initialize_database(database_path)

            register_dataset(
                database_path,
                dataset_id="eurosat_v2",
                name="EuroSAT-MS",
                version="v2",
                source="Zenodo",
                provenance={"channels": 13},
            )

            register_split(
                database_path,
                split_id="spatial_split_v1",
                dataset_id="eurosat_v2",
                designation="spatially_separated_sample_level",
                manifest_sha256="manifest-hash",
                metadata_sha256="metadata-hash",
            )

            register_model(
                database_path,
                model_id="baseline_cnn_v1",
                name="EuroSATCNNBaseline",
                architecture={"input_channels": 13, "num_classes": 10},
                config_sha256="model-config-hash",
            )

            register_run(
                database_path,
                run_id="run_1",
                experiment_name="baseline_test",
                status="completed",
                dataset_id="eurosat_v2",
                split_id="spatial_split_v1",
                model_id="baseline_cnn_v1",
                seed=42,
                environment={"python": "3.12"},
                config={"batch_size": 32},
                started_at="2026-12-20T10:00:00",
                completed_at="2026-12-20T10:10:00",
                interpretation_limits="Test run only",
            )

            register_artifact(
                database_path,
                artifact_id="artifact_1",
                run_id="run_1",
                artifact_type="evaluation",
                path="reports/evaluation.json",
                sha256="abc123",
                metadata={"source": "test"},
            )

            artifacts = get_run_artifacts(database_path, "run_1")

            self.assertEqual(len(artifacts), 1)
            self.assertEqual(artifacts[0]["artifact_id"], "artifact_1")
            self.assertEqual(artifacts[0]["artifact_type"], "evaluation")
            self.assertEqual(artifacts[0]["metadata"], {"source": "test"})
    def test_get_run_artifacts_for_run_without_artifacts(self):
            with tempfile.TemporaryDirectory() as temp_dir:
                database_path = Path(temp_dir) / "evidence.db"
            initialize_database(database_path)

            artifacts = get_run_artifacts(database_path, "run_without_artifacts")

            self.assertEqual(artifacts, [])
if __name__ == "__main__":
    unittest.main()
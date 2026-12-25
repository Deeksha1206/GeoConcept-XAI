
"""Tests for the GeoConcept-XAI FastAPI application."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient

import geoconcept_xai.api.app as api_module
from geoconcept_xai.api.app import app
from geoconcept_xai.evidence.store import (
    initialize_database,
    register_dataset,
    register_split,
    register_model,
    register_run,
    register_geographic_result,
    register_metric,
    register_artifact,
)


class GeoConceptXAITests(unittest.TestCase):
    def setUp(self):
        self.client = TestClient(app)

    def get_from_database(self, database_path, path, **kwargs):
        with patch.object(api_module, "DATABASE_PATH", str(database_path)):
            return self.client.get(path, **kwargs)

    def test_root_endpoint(self):
        response = self.client.get("/")

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["project"], "GeoConcept-XAI")
        self.assertEqual(response.json()["status"], "running")

    def test_health_endpoint(self):
        response = self.client.get("/health")

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json(), {"status": "healthy"})

    def test_geographic_endpoint_returns_saved_results(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            database_path = Path(temp_dir) / "test.db"
            initialize_database(database_path)

            register_dataset(
                database_path,
                "test_dataset",
                "Test Dataset",
                "1.0",
                "test_source",
                {},
            )

            register_split(
                database_path,
                "test_split",
                "test_dataset",
                "test_designation",
                "test_manifest_hash",
                "test_metadata_hash",
            )

            register_model(
                database_path,
                "test_model",
                "Test Model",
                {},
                "test_config_hash",
            )

            register_run(
                database_path,
                "test_run",
                "API Test Run",
                "completed",
                "test_dataset",
                "test_split",
                "test_model",
                42,
                {},
                {},
            )

            register_geographic_result(
                database_path=database_path,
                run_id="test_run",
                component_id="region_01",
                sample_count=25,
                accuracy=0.92,
                macro_f1=0.90,
                status="reliable",
            )

            response = self.get_from_database(database_path, "/geographic/test_run")

            self.assertEqual(response.status_code, 200)
            data = response.json()
            self.assertEqual(data["run_id"], "test_run")
            self.assertEqual(data["component_count"], 1)
            self.assertEqual(data["results"][0]["component_id"], "region_01")
            self.assertEqual(data["results"][0]["accuracy"], 0.92)

    def test_missing_run_overview_returns_404(self):
        response = self.get_from_database(
            Path(__file__).resolve().parents[1] / "data" / "geoconcept_xai.db",
            "/runs/missing_run",
        )
        self.assertEqual(response.status_code, 404)

    def test_unknown_run_endpoints_return_404(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            database_path = Path(temp_dir) / "test.db"
            initialize_database(database_path)

            for path in (
                "/metrics/missing_run",
                "/geographic/missing_run",
                "/calibration/missing_run",
                "/uncertainty/missing_run",
                "/evidence/missing_run",
            ):
                response = self.get_from_database(database_path, path)
                self.assertEqual(response.status_code, 404)

    def test_metrics_endpoint_returns_saved_metrics(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            database_path = Path(temp_dir) / "test.db"
            initialize_database(database_path)

            register_dataset(
                database_path,
                "test_dataset",
                "Test Dataset",
                "1.0",
                "test_source",
                {},
            )

            register_split(
                database_path,
                "test_split",
                "test_dataset",
                "test_designation",
                "test_manifest_hash",
                "test_metadata_hash",
            )

            register_model(
                database_path,
                "test_model",
                "Test Model",
                {},
                "test_config_hash",
            )

            register_run(
                database_path,
                "test_run",
                "API Test Run",
                "completed",
                "test_dataset",
                "test_split",
                "test_model",
                42,
                {},
                {},
            )

            register_metric(
                database_path,
                "test_run",
                "accuracy",
                0.92,
                "test",
            )

            response = self.get_from_database(database_path, "/metrics/test_run")

            self.assertEqual(response.status_code, 200)
            data = response.json()
            self.assertEqual(data["run_id"], "test_run")
            self.assertEqual(data["metric_count"], 1)
            self.assertEqual(data["metrics"][0]["metric_name"], "accuracy")

    def test_final_member4_run_endpoints_match_database(self):
        base_database = str(Path(__file__).resolve().parents[1] / "data" / "geoconcept_xai.db")
        run_id = "member4_run_seed_20261214_final"

        metrics = self.get_from_database(base_database, f"/metrics/{run_id}")
        geographic = self.get_from_database(base_database, f"/geographic/{run_id}")
        calibration = self.get_from_database(base_database, f"/calibration/{run_id}")
        uncertainty = self.get_from_database(base_database, f"/uncertainty/{run_id}")
        evidence = self.get_from_database(base_database, f"/evidence/{run_id}")

        self.assertEqual(metrics.status_code, 200)
        self.assertEqual(geographic.status_code, 200)
        self.assertEqual(calibration.status_code, 200)
        self.assertEqual(uncertainty.status_code, 200)
        self.assertEqual(evidence.status_code, 200)
        self.assertEqual(metrics.json()["metric_count"], 3)
        self.assertEqual(geographic.json()["component_count"], 473)
        self.assertEqual(calibration.json()["results"][0]["sample_count"], 4101)
        self.assertEqual(uncertainty.json()["results"][0]["evaluation_split"], "test")

    def test_database_query_cannot_select_an_arbitrary_file(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            configured = Path(temp_dir) / "configured.db"
            alternate = Path(temp_dir) / "alternate.db"
            for database_path, run_id in (
                (configured, "configured_run"),
                (alternate, "alternate_run"),
            ):
                initialize_database(database_path)
                register_dataset(database_path, "dataset", "Test", "1", "source", {})
                register_split(database_path, "split", "dataset", "test", "manifest", "metadata")
                register_model(database_path, "model", "Test Model", {}, "config")
                register_run(
                    database_path,
                    run_id,
                    "Test run",
                    "completed",
                    "dataset",
                    "split",
                    "model",
                    1,
                    {},
                    {},
                )
            response = self.get_from_database(
                configured,
                "/runs/configured_run",
                params={"database_path": str(alternate)},
            )
            self.assertEqual(response.status_code, 200)
            self.assertEqual(response.json()["run_id"], "configured_run")

    def test_run_list_can_filter_by_model(self):
        database_path = Path(__file__).resolve().parents[1] / "data" / "geoconcept_xai.db"
        response = self.get_from_database(
            database_path,
            "/runs",
            params={"model_id": "baseline_cnn_v1"},
        )
        self.assertEqual(response.status_code, 200)
        self.assertTrue(response.json()["runs"])
        self.assertTrue(
            all(run["model_id"] == "baseline_cnn_v1" for run in response.json()["runs"])
        )

    def test_missing_report_and_path_traversal_are_safe(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            database_path = Path(temp_dir) / "test.db"
            initialize_database(database_path)
            register_dataset(database_path, "dataset", "Test", "1", "source", {})
            register_split(database_path, "split", "dataset", "test", "manifest", "metadata")
            register_model(database_path, "model", "Test Model", {}, "config")
            register_run(
                database_path,
                "test_run",
                "Test run",
                "completed",
                "dataset",
                "split",
                "model",
                1,
                {},
                {},
            )
            missing = self.get_from_database(database_path, "/reports/test_run")
            self.assertEqual(missing.status_code, 404)
            register_artifact(
                database_path,
                "unsafe_report",
                "test_run",
                "evaluation_report_json",
                "../../outside.json",
                "hash",
                {},
            )
            unsafe = self.get_from_database(database_path, "/reports/test_run")
            self.assertEqual(unsafe.status_code, 400)

    def test_report_and_visualization_artifacts_are_served_from_project_root(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            project_root = Path(temp_dir)
            database_path = project_root / "test.db"
            initialize_database(database_path)
            register_dataset(database_path, "dataset", "Test", "1", "source", {})
            register_split(database_path, "split", "dataset", "test", "manifest", "metadata")
            register_model(database_path, "model", "Test Model", {}, "config")
            register_run(
                database_path,
                "test_run",
                "Test run",
                "completed",
                "dataset",
                "split",
                "model",
                1,
                {},
                {},
            )
            reports_dir = project_root / "reports"
            reports_dir.mkdir()
            report_path = reports_dir / "summary.json"
            plot_path = reports_dir / "reliability.svg"
            report_path.write_text(
                json.dumps({
                    "evaluation_split": "test",
                    "calibration": {"ece": 0.1},
                    "uncertainty": {"mean_predictive_entropy": 0.4},
                    "artifacts": {"reliability_diagram": "reports/reliability.svg"},
                }),
                encoding="utf-8",
            )
            plot_path.write_text("<svg></svg>", encoding="utf-8")
            register_artifact(
                database_path,
                "report",
                "test_run",
                "evaluation_report_json",
                "reports/summary.json",
                "report-hash",
                {},
            )
            with patch.object(api_module, "PROJECT_ROOT", project_root):
                report = self.get_from_database(database_path, "/reports/test_run")
                plot = self.get_from_database(
                    database_path,
                    "/reports/test_run/visualizations/reliability_diagram",
                )
                calibration = self.get_from_database(
                    database_path,
                    "/calibration/test_run",
                )
                uncertainty = self.get_from_database(
                    database_path,
                    "/uncertainty/test_run",
                )
            self.assertEqual(report.status_code, 200)
            self.assertEqual(report.json()["artifacts"]["reliability_diagram"], "reports/reliability.svg")
            self.assertEqual(plot.status_code, 200)
            self.assertEqual(plot.headers["content-type"], "image/svg+xml")
            self.assertEqual(calibration.json()["results"][0]["evaluation_split"], "test")
            self.assertEqual(uncertainty.json()["results"][0]["evaluation_split"], "test")


if __name__ == "__main__":
    unittest.main()

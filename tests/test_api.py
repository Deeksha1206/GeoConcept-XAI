
"""Tests for the GeoConcept-XAI FastAPI application."""

import tempfile
import unittest
from pathlib import Path

from fastapi.testclient import TestClient

from geoconcept_xai.api.app import app
from geoconcept_xai.evidence.store import (
    initialize_database,
    register_dataset,
    register_split,
    register_model,
    register_run,
    register_geographic_result,
    register_metric,
)


class GeoConceptXAITests(unittest.TestCase):
    def setUp(self):
        self.client = TestClient(app)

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

            response = self.client.get(
                "/geographic/test_run",
                params={"database_path": str(database_path)},
            )

            self.assertEqual(response.status_code, 200)
            data = response.json()
            self.assertEqual(data["run_id"], "test_run")
            self.assertEqual(data["component_count"], 1)
            self.assertEqual(data["results"][0]["component_id"], "region_01")
            self.assertEqual(data["results"][0]["accuracy"], 0.92)

    def test_missing_run_overview_returns_404(self):
        response = self.client.get(
            "/runs/missing_run",
            params={"database_path": "data/geoconcept_xai.db"},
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
                response = self.client.get(
                    path,
                    params={"database_path": str(database_path)},
                )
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

            response = self.client.get(
                "/metrics/test_run",
                params={"database_path": str(database_path)},
            )

            self.assertEqual(response.status_code, 200)
            data = response.json()
            self.assertEqual(data["run_id"], "test_run")
            self.assertEqual(data["metric_count"], 1)
            self.assertEqual(data["metrics"][0]["metric_name"], "accuracy")

    def test_final_member4_run_endpoints_match_database(self):
        base_database = str(Path(__file__).resolve().parents[1] / "data" / "geoconcept_xai.db")
        run_id = "member4_run_seed_20261214_final"

        metrics = self.client.get(
            f"/metrics/{run_id}", params={"database_path": base_database}
        )
        geographic = self.client.get(
            f"/geographic/{run_id}", params={"database_path": base_database}
        )
        calibration = self.client.get(
            f"/calibration/{run_id}", params={"database_path": base_database}
        )
        uncertainty = self.client.get(
            f"/uncertainty/{run_id}", params={"database_path": base_database}
        )
        evidence = self.client.get(
            f"/evidence/{run_id}", params={"database_path": base_database}
        )

        self.assertEqual(metrics.status_code, 200)
        self.assertEqual(geographic.status_code, 200)
        self.assertEqual(calibration.status_code, 200)
        self.assertEqual(uncertainty.status_code, 200)
        self.assertEqual(evidence.status_code, 200)
        self.assertEqual(metrics.json()["metric_count"], 3)
        self.assertEqual(geographic.json()["component_count"], 473)
        self.assertEqual(calibration.json()["results"][0]["sample_count"], 4101)
        self.assertEqual(uncertainty.json()["results"][0]["evaluation_split"], "test")


if __name__ == "__main__":
    unittest.main()

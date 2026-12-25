import sqlite3
import tempfile
import unittest
from pathlib import Path

from scripts.evaluate_geoconceptnet import register_new_evaluation
from geoconcept_xai.evidence.store import (
    initialize_database,
    register_dataset,
    register_metric,
    register_model,
    register_run,
    register_split,
)


class EvaluationPipelineDatabaseTests(unittest.TestCase):
    def test_registration_adds_run_and_preserves_baseline_records(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            database_path = root / "evaluation.db"
            initialize_database(database_path)
            register_dataset(
                database_path, "eurosat_ms_v2", "EuroSAT Multispectral",
                "v2", "source", {},
            )
            register_split(
                database_path, "existing_split", "eurosat_ms_v2",
                "spatially_separated_sample_level", "old-manifest", "old-metadata",
            )
            register_model(
                database_path, "baseline_cnn_v1", "EuroSATCNNBaseline", {}, "baseline",
            )
            register_run(
                database_path, "member4", "Member 4", "completed",
                "eurosat_ms_v2", "existing_split", "baseline_cnn_v1",
                20261214, {}, {},
            )
            register_metric(database_path, "member4", "accuracy", 0.904, "test")
            report_path = root / "geo-report.json"
            baseline_report_path = root / "baseline-report.json"
            comparison_path = root / "comparison.json"
            for path in (report_path, baseline_report_path, comparison_path):
                path.write_text("{}", encoding="utf-8")
            report = {
                "provenance": {
                    "mismatches": ["split hash mismatch"],
                    "training_seed": 20261214,
                    "checkpoint_sha256": "checkpoint-hash",
                    "evaluation_status": "unverified_provenance_mismatch",
                    "interpretation": "unverified",
                },
                "overall_metrics": {
                    "sample_count": 1,
                    "accuracy": 1.0,
                    "balanced_accuracy": 1.0,
                    "macro_f1": 1.0,
                },
                "geographic_reliability": {
                    "components": [{
                        "component_id": "component",
                        "sample_count": 1,
                        "accuracy": None,
                        "macro_f1": None,
                        "status": "insufficient_samples",
                    }],
                },
                "calibration": {
                    "ece": 0.0,
                    "brier_score": 0.0,
                    "num_bins": 15,
                    "sample_count": 1,
                    "calibration_bins": [],
                },
                "uncertainty": {
                    "maximum_softmax_probability": {
                        "mean": 1.0,
                        "median": 1.0,
                        "minimum": 1.0,
                        "maximum": 1.0,
                    },
                    "predictive_entropy": {"mean": 0.0},
                    "normalized_entropy": {"mean": 0.0},
                },
            }
            checkpoint = {
                "model_config": {"input_channels": 13, "num_classes": 10},
            }
            outputs = {
                "evaluation_report_json": report_path,
                "model_comparison_json": comparison_path,
            }
            split_id = register_new_evaluation(
                database_path,
                "geo_run",
                "member4",
                report,
                baseline_report_path,
                outputs,
                checkpoint,
                "current-manifest",
                "current-metadata",
                "model-config-hash",
            )
            self.assertEqual(split_id, "eurosat_spatial_current-mani")

            connection = sqlite3.connect(database_path)
            try:
                baseline_metric = connection.execute(
                    """
                    SELECT metric_value FROM metrics
                    WHERE run_id = 'member4' AND metric_name = 'accuracy'
                    """
                ).fetchone()[0]
                new_run = connection.execute(
                    "SELECT status, split_id FROM runs WHERE run_id = 'geo_run'"
                ).fetchone()
                report_artifacts = connection.execute(
                    """
                    SELECT COUNT(*) FROM artifacts
                    WHERE run_id = 'member4' AND artifact_type = 'evaluation_report_json'
                    """
                ).fetchone()[0]
            finally:
                connection.close()
            self.assertEqual(baseline_metric, 0.904)
            self.assertEqual(new_run, ("unverified", split_id))
            self.assertEqual(report_artifacts, 1)

            with self.assertRaisesRegex(RuntimeError, "Refusing to overwrite"):
                register_new_evaluation(
                    database_path,
                    "geo_run",
                    "member4",
                    report,
                    baseline_report_path,
                    outputs,
                    checkpoint,
                    "current-manifest",
                    "current-metadata",
                    "model-config-hash",
                )


if __name__ == "__main__":
    unittest.main()

import csv
import json
import sqlite3
import unittest
from pathlib import Path

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]
MANIFEST_PATH = PROJECT_ROOT / "data" / "processed" / "splits" / "split_manifest.csv"
PREDICTIONS_PATH = PROJECT_ROOT / "reports" / "member4" / "test_predictions.csv"
SUMMARY_PATH = PROJECT_ROOT / "reports" / "member4" / "evaluation_summary.json"
DATABASE_PATH = PROJECT_ROOT / "data" / "geoconcept_xai.db"
CANONICAL_RUN_ID = "member4_run_seed_20261214_final"
CLASSES = [
    "AnnualCrop",
    "Forest",
    "HerbaceousVegetation",
    "Highway",
    "Industrial",
    "Pasture",
    "PermanentCrop",
    "Residential",
    "River",
    "SeaLake",
]


class Member4ArtifactTests(unittest.TestCase):
    def setUp(self):
        with MANIFEST_PATH.open("r", encoding="utf-8", newline="") as stream:
            manifest = list(csv.DictReader(stream))
        self.test_manifest = [row for row in manifest if row["split_name"] == "test"]

        with PREDICTIONS_PATH.open("r", encoding="utf-8", newline="") as stream:
            self.predictions = list(csv.DictReader(stream))

        self.summary = json.loads(SUMMARY_PATH.read_text(encoding="utf-8"))

    def test_prediction_count_paths_and_manifest_alignment(self):
        self.assertEqual(len(self.test_manifest), 4101)
        self.assertEqual(len(self.predictions), 4101)

        manifest_paths = [row["relative_tiff_path"] for row in self.test_manifest]
        prediction_paths = [row["relative_tiff_path"] for row in self.predictions]

        self.assertEqual(len(set(prediction_paths)), 4101)
        self.assertEqual(prediction_paths, manifest_paths)

        for manifest_row, prediction_row in zip(self.test_manifest, self.predictions):
            self.assertEqual(manifest_row["class_label"], prediction_row["ground_truth_class"])
            self.assertEqual(manifest_row["component_id"], prediction_row["geographic_component_id"])

    def test_probabilities_accuracy_and_uncertainty(self):
        probabilities = np.array([
            [float(row[f"probability_{name}"]) for name in CLASSES]
            for row in self.predictions
        ], dtype=np.float64)

        self.assertEqual(probabilities.shape, (4101, 10))
        self.assertTrue(np.all(np.isfinite(probabilities)))
        self.assertTrue(np.all(probabilities >= 0.0))
        self.assertTrue(np.all(probabilities <= 1.0))
        self.assertTrue(np.allclose(probabilities.sum(axis=1), 1.0, atol=1e-6))

        class_indexes = {name: index for index, name in enumerate(CLASSES)}
        targets = np.array([
            class_indexes[row["ground_truth_class"]]
            for row in self.predictions
        ], dtype=np.int64)
        predictions = probabilities.argmax(axis=1)
        accuracy = float(np.mean(predictions == targets))

        self.assertAlmostEqual(
            accuracy,
            self.summary["overall_metrics"]["accuracy"],
            places=12,
        )

        confidence = probabilities.max(axis=1)
        mean_confidence = float(confidence.mean())
        mean_stored_confidence = float(np.mean([
            float(row["confidence"])
            for row in self.predictions
        ]))
        self.assertAlmostEqual(mean_confidence, mean_stored_confidence, places=12)

    def test_sqlite_matches_summary_and_evidence_links_exist(self):
        with sqlite3.connect(DATABASE_PATH) as connection:
            connection.row_factory = sqlite3.Row

            run = connection.execute(
                "SELECT * FROM runs WHERE run_id = ?", (CANONICAL_RUN_ID,)
            ).fetchone()
            self.assertIsNotNone(run)
            self.assertEqual(run["status"], "completed")

            metrics = {
                row["metric_name"]: row["metric_value"]
                for row in connection.execute(
                    "SELECT metric_name, metric_value FROM metrics WHERE run_id = ?",
                    (CANONICAL_RUN_ID,),
                )
            }
            self.assertAlmostEqual(
                metrics["accuracy"],
                self.summary["overall_metrics"]["accuracy"],
                places=12,
            )

            calibration = connection.execute(
                "SELECT ece, brier_score, sample_count FROM calibration_results WHERE run_id = ?",
                (CANONICAL_RUN_ID,),
            ).fetchone()
            self.assertIsNotNone(calibration)
            self.assertEqual(calibration["sample_count"], 4101)
            self.assertAlmostEqual(calibration["ece"], self.summary["calibration"]["ece"], places=12)
            self.assertAlmostEqual(calibration["brier_score"], self.summary["calibration"]["brier_score"], places=12)

            geographic_count = connection.execute(
                "SELECT COUNT(*) FROM geographic_results WHERE run_id = ?",
                (CANONICAL_RUN_ID,),
            ).fetchone()[0]
            self.assertEqual(geographic_count, 473)

            link_count = connection.execute("SELECT COUNT(*) FROM evidence_links").fetchone()[0]
            self.assertGreater(link_count, 0)

            foreign_key_errors = connection.execute("PRAGMA foreign_key_check").fetchall()
            self.assertEqual(foreign_key_errors, [])


if __name__ == "__main__":
    unittest.main()

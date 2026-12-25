import tempfile
import unittest
from pathlib import Path

import numpy as np

from geoconcept_xai.evaluation.reporting import build_evaluation_analysis
from geoconcept_xai.evaluation.visualization import (
    write_confidence_calibration_plot,
    write_per_class_reliability,
    write_reliability_diagram,
)
from geoconcept_xai.geographic.reliability import compute_component_reliability


class EvaluationReportingTests(unittest.TestCase):
    def test_component_metrics_use_represented_classes_and_probabilities(self):
        result = compute_component_reliability(
            ["A", "A", "B"],
            ["A", "B", "B"],
            ["region", "region", "region"],
            ["A", "B", "C"],
            min_samples=2,
            probabilities=np.array([
                [0.8, 0.1, 0.1],
                [0.2, 0.7, 0.1],
                [0.1, 0.8, 0.1],
            ]),
        )[0]
        self.assertEqual(result["represented_classes"], ["A", "B"])
        self.assertEqual(result["class_support"], {"A": 2, "B": 1, "C": 0})
        self.assertAlmostEqual(result["macro_f1"], 2 / 3)
        self.assertAlmostEqual(result["error_rate"], 1 / 3)
        self.assertIsNotNone(result["mean_confidence"])
        self.assertIsNotNone(result["calibration"])

    def test_insufficient_component_retains_support_but_withholds_metrics(self):
        result = compute_component_reliability(
            ["A"],
            ["A"],
            ["small"],
            ["A", "B"],
            min_samples=2,
            probabilities=np.array([[0.9, 0.1]]),
        )[0]
        self.assertEqual(result["class_support"], {"A": 1, "B": 0})
        self.assertEqual(result["represented_classes"], ["A"])
        self.assertIsNone(result["accuracy"])
        self.assertIsNone(result["mean_confidence"])
        self.assertIsNone(result["calibration"])
        self.assertEqual(result["status"], "insufficient_samples")

    def test_analysis_separates_sections_and_marks_msp_uncalibrated(self):
        result = build_evaluation_analysis(
            [0, 1, 0, 1],
            np.array([
                [0.8, 0.2],
                [0.3, 0.7],
                [0.4, 0.6],
                [0.6, 0.4],
            ]),
            ["A", "B"],
            ["region-1"] * 4,
            min_component_samples=2,
            num_bins=2,
        )
        self.assertIn("overall_metrics", result)
        self.assertIn("geographic_reliability", result)
        self.assertEqual(result["calibration"]["calibration_fit"]["performed"], False)
        self.assertIn("not calibrated", result["uncertainty"]["maximum_softmax_probability_label"])
        self.assertEqual(len(result["calibration"]["per_class"]), 2)
        self.assertEqual(result["uncertainty"]["correct_predictions"]["sample_count"], 2)

    def test_svg_outputs_are_created_for_calibration_views(self):
        analysis = build_evaluation_analysis(
            [0, 1, 0, 1],
            np.array([
                [0.8, 0.2],
                [0.3, 0.7],
                [0.4, 0.6],
                [0.6, 0.4],
            ]),
            ["A", "B"],
            ["region-1"] * 4,
            min_component_samples=2,
            num_bins=2,
        )
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            paths = [
                root / "reliability.svg",
                root / "confidence.svg",
                root / "per-class.svg",
            ]
            write_reliability_diagram(
                paths[0], analysis["calibration"], "Reliability"
            )
            write_confidence_calibration_plot(
                paths[1], [0.8, 0.7, 0.6, 0.6], [True, True, False, False],
                "Confidence",
                num_bins=2,
            )
            write_per_class_reliability(
                paths[2], analysis["calibration"]["per_class"], "Classes"
            )
            for path in paths:
                self.assertIn("<svg", path.read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()

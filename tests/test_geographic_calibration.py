
import unittest

import numpy as np

from src.geoconcept_xai.geographic.calibration import (
    compute_calibration_metrics,
    compute_predictive_uncertainty,
)


class GeographicCalibrationTests(unittest.TestCase):

    def test_perfect_predictions_have_zero_brier_score(self):
        y_true = np.array([0, 1, 2])
        probabilities = np.array([
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
        ])

        result = compute_calibration_metrics(y_true, probabilities)

        self.assertAlmostEqual(result["ece"], 0.0)
        self.assertAlmostEqual(result["brier_score"], 0.0)

    def test_brier_score_for_known_probabilities(self):
        y_true = np.array([0])
        probabilities = np.array([[0.8, 0.2]])

        result = compute_calibration_metrics(y_true, probabilities)

        self.assertAlmostEqual(result["brier_score"], 0.08)

    def test_uncertainty_for_uniform_probabilities(self):
        probabilities = np.array([[0.5, 0.5]])

        result = compute_predictive_uncertainty(probabilities)

        self.assertAlmostEqual(result[0]["confidence"], 0.5)
        self.assertAlmostEqual(result[0]["normalized_entropy"], 1.0)
        self.assertEqual(result[0]["predicted_class_index"], 0)

    def test_uncertainty_for_certain_prediction(self):
        probabilities = np.array([[1.0, 0.0]])

        result = compute_predictive_uncertainty(probabilities)

        self.assertAlmostEqual(result[0]["confidence"], 1.0)
        self.assertAlmostEqual(result[0]["normalized_entropy"], 0.0)

    def test_invalid_probability_dimensions_raise_error(self):
        with self.assertRaises(ValueError):
            compute_calibration_metrics(
                np.array([0, 1]),
                np.array([0.8, 0.2]),
            )

    def test_probability_rows_must_sum_to_one(self):
        with self.assertRaises(ValueError):
            compute_calibration_metrics(
                np.array([0]),
                np.array([[0.6, 0.6]]),
            )

    def test_invalid_target_index_raises_error(self):
        with self.assertRaises(ValueError):
            compute_calibration_metrics(
                np.array([2]),
                np.array([[0.8, 0.2]]),
            )

    def test_zero_bins_raise_error(self):
        with self.assertRaises(ValueError):
            compute_calibration_metrics(
                np.array([0]),
                np.array([[0.8, 0.2]]),
                num_bins=0,
            )


if __name__ == "__main__":
    unittest.main()

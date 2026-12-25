
import unittest

from src.geoconcept_xai.geographic.reliability import (
    compute_component_reliability,
)


CLASS_LABELS = ["Forest", "River", "Highway"]


class GeographicReliabilityTests(unittest.TestCase):

    def test_component_accuracy_and_macro_f1(self):
        results = compute_component_reliability(
            y_true=["Forest", "Forest", "River", "River"],
            y_pred=["Forest", "River", "River", "River"],
            component_ids=["cmp_a", "cmp_a", "cmp_b", "cmp_b"],
            class_labels=CLASS_LABELS,
            min_samples=2,
        )

        self.assertEqual(len(results), 2)
        self.assertEqual(results[0]["component_id"], "cmp_a")
        self.assertEqual(results[0]["sample_count"], 2)
        self.assertAlmostEqual(results[0]["accuracy"], 0.5)
        self.assertEqual(results[0]["status"], "sufficient_samples")

        self.assertEqual(results[1]["component_id"], "cmp_b")
        self.assertAlmostEqual(results[1]["accuracy"], 1.0)

    def test_small_component_is_flagged(self):
        results = compute_component_reliability(
            y_true=["Forest", "River", "Forest"],
            y_pred=["Forest", "Forest", "Forest"],
            component_ids=["cmp_a", "cmp_a", "cmp_b"],
            class_labels=CLASS_LABELS,
            min_samples=2,
        )

        small_component = results[1]

        self.assertEqual(small_component["component_id"], "cmp_b")
        self.assertEqual(small_component["sample_count"], 1)
        self.assertIsNone(small_component["accuracy"])
        self.assertIsNone(small_component["macro_f1"])
        self.assertEqual(
            small_component["status"],
            "insufficient_samples",
        )

    def test_mismatched_input_lengths_raise_error(self):
        with self.assertRaises(ValueError):
            compute_component_reliability(
                y_true=["Forest"],
                y_pred=["Forest", "River"],
                component_ids=["cmp_a"],
                class_labels=CLASS_LABELS,
            )

    def test_unknown_class_label_raises_error(self):
        with self.assertRaises(ValueError):
            compute_component_reliability(
                y_true=["Unknown"],
                y_pred=["Forest"],
                component_ids=["cmp_a"],
                class_labels=CLASS_LABELS,
            )

    def test_empty_input_raises_error(self):
        with self.assertRaises(ValueError):
            compute_component_reliability(
                y_true=[],
                y_pred=[],
                component_ids=[],
                class_labels=CLASS_LABELS,
            )


if __name__ == "__main__":
    unittest.main()

import csv
import json
import sys
import unittest
from collections import Counter, defaultdict
from pathlib import Path

from shapely.geometry import box

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from scripts.verify_eurosat_split import (  # noqa: E402
    DISTANCE_THRESHOLD_M,
    EXPECTED_CLASSES,
    EXPECTED_SPLIT_COUNTS,
    MANIFEST_PATH,
    METADATA_PATH,
    find_cross_split_leaks,
)


class SplitManifestTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not MANIFEST_PATH.is_file() or not METADATA_PATH.is_file():
            raise RuntimeError(
                "Run scripts/verify_eurosat_split.py --write before this test"
            )
        with MANIFEST_PATH.open(encoding="utf-8", newline="") as stream:
            cls.rows = list(csv.DictReader(stream))
        cls.metadata = json.loads(METADATA_PATH.read_text(encoding="utf-8"))

    def test_inventory_and_split_totals(self):
        paths = [row["relative_tiff_path"] for row in self.rows]
        self.assertEqual(len(self.rows), 27_000)
        self.assertEqual(len(set(paths)), 27_000)
        counts = Counter(row["split_name"] for row in self.rows)
        self.assertEqual(
            tuple(counts[name] for name in ("train", "validation", "test")),
            EXPECTED_SPLIT_COUNTS,
        )
        self.assertEqual(
            self.metadata["split"]["designation"],
            "spatially_separated_sample_level",
        )

    def test_per_class_coverage_and_manifest_counts(self):
        counts = defaultdict(Counter)
        for row in self.rows:
            counts[row["split_name"]][row["class_label"]] += 1
            self.assertTrue(row["component_id"].startswith("cmp_"))
            self.assertEqual(row["footprint_crs"], "WGS84_LAEA_50N_10E")
            self.assertEqual(len(row["source_sha256"]), 64)
        for split_name in ("train", "validation", "test"):
            self.assertEqual(set(counts[split_name]), set(EXPECTED_CLASSES))
            self.assertEqual(
                dict(counts[split_name]),
                self.metadata["split"]["per_class_counts"][split_name],
            )

    def test_components_are_not_divided(self):
        split_by_component = defaultdict(set)
        for row in self.rows:
            split_by_component[row["component_id"]].add(row["split_name"])
        self.assertTrue(all(len(splits) == 1 for splits in split_by_component.values()))
        self.assertEqual(
            len(split_by_component), self.metadata["split"]["components"]["count"]
        )

    def test_geometry_leak_check_detects_near_and_overlapping_pairs(self):
        geometries = [
            box(0, 0, 10, 10),
            box(100, 0, 110, 10),
            box(2000, 0, 2010, 10),
        ]
        assignments = ["train", "test", "validation"]
        leaks = find_cross_split_leaks(
            geometries, assignments, DISTANCE_THRESHOLD_M
        )
        self.assertEqual(len(leaks), 1)
        self.assertAlmostEqual(leaks[0][2], 90.0)

    def test_geometry_leak_check_includes_threshold_boundary(self):
        geometries = [box(0, 0, 10, 10), box(1290, 0, 1300, 10)]
        leaks = find_cross_split_leaks(
            geometries, ["train", "test"], DISTANCE_THRESHOLD_M
        )
        self.assertEqual(len(leaks), 1)
        self.assertEqual(leaks[0][2], DISTANCE_THRESHOLD_M)

    def test_geometry_leak_check_accepts_distance_above_threshold(self):
        geometries = [box(0, 0, 10, 10), box(1290.01, 0, 1300.01, 10)]
        leaks = find_cross_split_leaks(
            geometries, ["train", "test"], DISTANCE_THRESHOLD_M
        )
        self.assertEqual(leaks, [])


if __name__ == "__main__":
    unittest.main()

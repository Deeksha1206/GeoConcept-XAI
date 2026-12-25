import csv
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from geoconcept_xai.concepts.prototypes import (
    BAND_ORDER,
    concept_class_association,
    data_spatial_variance_map,
    percentiles_to_rgb,
    prototype_consistency,
    rank_prototypes,
    retrieve_representative_patch,
    spectral_summary,
)
from geoconcept_xai.concepts.integration import sha256_file


class ConceptPrototypeTests(unittest.TestCase):
    def test_concept_class_association_is_descriptive_and_normalized(self):
        labels = np.asarray([0, 0, 1, 1, 1], dtype=np.int64)
        metadata = [
            {"class_label": "Forest"},
            {"class_label": "Forest"},
            {"class_label": "River"},
            {"class_label": "Forest"},
            {"class_label": "River"},
        ]
        association = concept_class_association(
            labels,
            metadata,
            ("Forest", "River"),
            0,
        )
        self.assertEqual(association["sample_count"], 2)
        self.assertEqual(association["class_counts"], {"Forest": 2, "River": 0})
        self.assertEqual(association["class_proportions"]["Forest"], 1.0)
        self.assertEqual(association["dominant_class"], "Forest")
        self.assertEqual(association["class_purity"], 1.0)

    def test_missing_representative_patch_is_reported_explicitly(self):
        with patch(
            "geoconcept_xai.concepts.prototypes.read_source_pixel_spectra",
            side_effect=FileNotFoundError("missing synthetic TIFF"),
        ):
            pixels, error = retrieve_representative_patch(
                "missing.tif",
                "a" * 64,
            )
        self.assertIsNone(pixels)
        self.assertIn("missing synthetic TIFF", error)

    def test_prototype_consistency_and_missing_samples_are_safe(self):
        projected = np.asarray(
            [[0.0, 0.0], [1.0, 0.0], [10.0, 10.0]],
            dtype=np.float32,
        )
        labels = np.asarray([0, 0, 1], dtype=np.int64)
        centers = np.asarray([[0.5, 0.0], [10.0, 10.0]], dtype=np.float32)
        representatives = [
            {"feature_row_index": 0, "distance_to_center": 0.5},
            {"feature_row_index": 1, "distance_to_center": 0.5},
        ]
        consistency = prototype_consistency(
            projected,
            labels,
            centers,
            representatives,
            0,
        )
        self.assertEqual(consistency["member_count"], 2)
        self.assertGreaterEqual(consistency["cluster_sample_coverage"], 0.0)
        self.assertLessEqual(consistency["cluster_sample_coverage"], 1.0)
        self.assertAlmostEqual(
            consistency["representative_pairwise_distance_mean"],
            1.0,
        )
        self.assertTrue(
            np.isfinite(
                consistency["feature_mean_distance_to_center"]
            )
        )
        with self.assertRaisesRegex(ValueError, "no training"):
            prototype_consistency(
                projected,
                labels,
                centers,
                representatives,
                2,
            )

    def test_band_order_is_correct(self):
        self.assertEqual(
            BAND_ORDER,
            ("B01", "B02", "B03", "B04", "B05", "B06", "B07", "B08", "B8A", "B09", "B10", "B11", "B12"),
        )

    def test_rank_prototypes_is_deterministic_and_nearest_first(self):
        projected = np.array(
            [
                [0.0, 0.0],
                [2.0, 0.0],
                [1.0, 0.0],
                [10.0, 0.0],
            ],
            dtype=np.float32,
        )
        centers = np.array([[1.0, 0.0], [10.0, 0.0]], dtype=np.float32)
        labels = np.array([0, 0, 0, 1])
        metadata = [
            {
                "feature_row_index": str(index),
                "relative_tiff_path": f"{index}.tif",
                "class_label": "synthetic",
                "split_name": "train",
                "source_sha256": "a" * 64,
                "component_id": f"cmp_{index}",
            }
            for index in range(4)
        ]
        first = rank_prototypes(projected, centers, labels, metadata, 0, 3)
        second = rank_prototypes(projected, centers, labels, metadata, 0, 3)
        self.assertEqual([row["feature_row_index"] for row in first], [2, 0, 1])
        self.assertEqual(first, second)
        self.assertEqual(
            [row["representative_rank"] for row in first],
            [1, 2, 3],
        )
        self.assertGreater(
            first[0]["selection_score"],
            first[-1]["selection_score"],
        )

    def test_rank_rejects_invalid_count_and_missing_cluster(self):
        projected = np.array([[0.0, 0.0], [1.0, 0.0]])
        centers = np.array([[0.0, 0.0]])
        labels = np.array([0, 0])
        metadata = [
            {
                "feature_row_index": str(index),
                "relative_tiff_path": f"{index}.tif",
                "class_label": "synthetic",
                "split_name": "train",
                "source_sha256": "a" * 64,
                "component_id": f"cmp_{index}",
            }
            for index in range(2)
        ]
        with self.assertRaisesRegex(ValueError, "prototype_count"):
            rank_prototypes(projected, centers, labels, metadata, 0, 0)
        with self.assertRaisesRegex(ValueError, "exceeds"):
            rank_prototypes(projected, centers, labels, metadata, 1, 1)

    def test_rgb_mapping_and_visualizations_are_finite(self):
        rng = np.random.default_rng(20261214)
        pixels = rng.integers(
            0,
            3000,
            size=(13, 64, 64),
            dtype=np.uint16,
        )
        rgb = percentiles_to_rgb(pixels)
        spatial = data_spatial_variance_map(pixels)
        self.assertEqual(rgb.shape, (64, 64, 3))
        self.assertEqual(rgb.dtype, np.uint8)
        self.assertTrue(np.isfinite(rgb).all())
        self.assertEqual(spatial.shape, (64, 64))
        self.assertGreaterEqual(float(spatial.min()), 0.0)
        self.assertLessEqual(float(spatial.max()), 1.0)

    def test_spectral_summary_distinguishes_normalized_from_original(self):
        rng = np.random.default_rng(42)
        pixels = rng.integers(
            100,
            3000,
            size=(13, 64, 64),
            dtype=np.uint16,
        )
        normalization = {
            "normalization": {
                "fit_statistics": [
                    {"mean": 1000.0 + index, "population_std": 100.0 + index}
                    for index in range(13)
                ]
            }
        }
        summary = spectral_summary([pixels], normalization)
        self.assertEqual(len(summary["original_pixel_mean"]), 13)
        self.assertEqual(len(summary["normalized_mean_for_first_prototype"]), 13)
        self.assertTrue(summary["normalized_values_are_not_original_pixels"])
        self.assertEqual(summary["band_order"], list(BAND_ORDER))

    def test_synthetic_svg_and_ppm_writers_generate_artifacts(self):
        from geoconcept_xai.concepts.prototypes import (
            write_ppm,
            write_prototype_grid,
            write_spectral_profile,
            write_cluster_size_chart,
        )
        rng = np.random.default_rng(20261214)
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            rgb = rng.integers(
                0,
                256,
                size=(64, 64, 3),
                dtype=np.uint8,
            )
            write_ppm(output / "synthetic.ppm", rgb)
            prototypes = [
                {
                    "relative_tiff_path": "synthetic/one.tif",
                    "distance_to_center": 0.25,
                    "_rgb": rgb,
                }
            ]
            grid = write_prototype_grid(output, prototypes)
            profile = write_spectral_profile(
                output,
                0,
                {
                    "original_pixel_mean": [
                        1000.0 + index * 100
                        for index in range(13)
                    ]
                },
            )
            chart = write_cluster_size_chart(output, {0: 10, 1: 8})
            self.assertTrue((output / "synthetic.ppm").is_file())
            self.assertTrue(grid.is_file())
            self.assertTrue(profile.is_file())
            self.assertTrue(chart.is_file())
            self.assertIn("<svg", grid.read_text(encoding="utf-8"))

    def test_class_heatmap_and_consistency_visualizations_are_generated(self):
        from geoconcept_xai.concepts.prototypes import (
            write_class_association_heatmap,
            write_consistency_chart,
        )
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            heatmap = write_class_association_heatmap(
                output,
                [
                    {
                        "cluster_id": 0,
                        "class_proportions": {
                            "Forest": 0.8,
                            "River": 0.2,
                        },
                    }
                ],
            )
            chart = write_consistency_chart(
                output,
                [
                    {
                        "cluster_id": 0,
                        "feature_mean_distance_to_center": 0.25,
                    }
                ],
            )
            self.assertTrue(heatmap.is_file())
            self.assertTrue(chart.is_file())
            self.assertIn("<svg", heatmap.read_text(encoding="utf-8"))
            self.assertIn("<svg", chart.read_text(encoding="utf-8"))

    def test_invalid_dimensions_and_nonfinite_values_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "two-dimensional"):
            rank_prototypes(
                np.array([1.0]),
                np.array([[0.0]]),
                np.array([0]),
                [{"feature_row_index": "0", "relative_tiff_path": "x.tif"}],
                0,
                1,
            )

    def test_end_to_end_synthetic_artifacts_are_train_only_and_round_trip(self):
        from geoconcept_xai.concepts.prototypes import run_prototype_selection

        rng = np.random.default_rng(20261214)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            feature_dir = root / "features"
            clustering_dir = root / "clustering"
            output_dir = root / "prototypes"
            for split_name in ("train", "validation", "test"):
                split_dir = feature_dir / split_name
                split_dir.mkdir(parents=True)
                np.save(
                    split_dir / "fused.npy",
                    rng.normal(0.0, 1.0, (4 if split_name == "train" else 2, 8)).astype(np.float32),
                )
                with (split_dir / "sample_metadata.csv").open(
                    "w", newline="", encoding="utf-8"
                ) as stream:
                    count = 4 if split_name == "train" else 2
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
                    for index in range(count):
                        writer.writerow(
                            {
                                "feature_row_index": index,
                                "relative_tiff_path": f"{split_name}/{index}.tif",
                                "class_label": "synthetic",
                                "split_name": split_name,
                                "source_sha256": "a" * 64,
                                "component_id": f"cmp_{index}",
                            }
                        )

            feature_report = {
                "synthetic_output": True,
                "synthetic_reason": "Synthetic prototype unit-test artifacts only.",
            }
            (feature_dir / "feature_metadata.json").write_text(
                json.dumps(feature_report),
                encoding="utf-8",
            )
            clustering_dir.mkdir()
            np.save(clustering_dir / "train_cluster_assignments.npy", np.array([0, 0, 1, 1]))
            with (clustering_dir / "train_cluster_assignments.csv").open(
                "w", newline="", encoding="utf-8"
            ) as stream:
                writer = csv.DictWriter(
                    stream,
                    fieldnames=[
                        "cluster_id",
                        "assignment_confidence",
                        "feature_row_index",
                        "relative_tiff_path",
                        "class_label",
                        "split_name",
                        "source_sha256",
                        "component_id",
                    ],
                )
                writer.writeheader()
                for index in range(4):
                    writer.writerow(
                        {
                            "cluster_id": 0 if index < 2 else 1,
                            "assignment_confidence": 1.0,
                            "feature_row_index": index,
                            "relative_tiff_path": f"train/{index}.tif",
                            "class_label": "synthetic",
                            "split_name": "train",
                            "source_sha256": "a" * 64,
                            "component_id": f"cmp_{index}",
                        }
                    )
            np.savez(
                clustering_dir / "fitted_clustering.npz",
                scaler_mean=np.zeros(8, dtype=np.float32),
                scaler_scale=np.ones(8, dtype=np.float32),
                pca_components=np.eye(8, dtype=np.float32),
                pca_mean=np.zeros(8, dtype=np.float32),
                pca_explained_variance=np.ones(8, dtype=np.float32),
                pca_explained_variance_ratio=np.ones(8, dtype=np.float32) / 8,
                cluster_centers=np.array(
                    [[-0.5] * 8, [0.5] * 8],
                    dtype=np.float32,
                ),
            )
            (clustering_dir / "clustering_metadata.json").write_text(
                json.dumps(
                    {
                        "representation": "fused",
                        "train_only": True,
                        "test_used_only_for_assignment": True,
                        "synthetic_output": True,
                        "synthetic_reason": feature_report["synthetic_reason"],
                        "provenance": {
                            "feature_metadata_sha256": sha256_file(
                                feature_dir / "feature_metadata.json"
                            ),
                            "training_features_sha256": sha256_file(
                                feature_dir / "train" / "fused.npy"
                            ),
                        },
                    }
                ),
                encoding="utf-8",
            )

            synthetic_pixels = rng.integers(
                100,
                3000,
                size=(13, 64, 64),
                dtype=np.uint16,
            )
            with patch(
                "geoconcept_xai.concepts.prototypes.read_source_pixel_spectra",
                return_value=synthetic_pixels,
            ), patch(
                "geoconcept_xai.concepts.prototypes.load_manifest_geometry",
                return_value={},
            ):
                report = run_prototype_selection(
                    feature_dir=feature_dir,
                    clustering_dir=clustering_dir,
                    output_dir=output_dir,
                    representation="fused",
                    prototype_count=2,
                )

            self.assertTrue((output_dir / "prototypes.json").is_file())
            self.assertTrue((output_dir / "cluster_sizes.csv").is_file())
            self.assertTrue(report["train_only"])
            self.assertTrue(report["synthetic_output"])
            self.assertEqual(
                report["synthetic_reason"],
                "Synthetic prototype unit-test artifacts only.",
            )
            self.assertEqual(len(report["clusters"]), 2)
            for cluster in report["clusters"]:
                for prototype in cluster["prototypes"]:
                    self.assertEqual(prototype["split_name"], "train")
                    self.assertTrue(prototype["relative_tiff_path"].startswith("train/"))
        with self.assertRaisesRegex(ValueError, "RGB"):
            percentiles_to_rgb(np.ones((12, 64, 64), dtype=np.uint16))
        with self.assertRaisesRegex(ValueError, "nonfinite"):
            rank_prototypes(
                np.array([[np.nan, 0.0]]),
                np.array([[0.0, 0.0]]),
                np.array([0]),
                [{
                    "feature_row_index": "0",
                    "relative_tiff_path": "x.tif",
                    "class_label": "x",
                    "split_name": "train",
                    "source_sha256": "a" * 64,
                    "component_id": "cmp_0",
                }],
                0,
                1,
            )


if __name__ == "__main__":
    unittest.main()

import hashlib
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from scripts import preprocess_eurosat as preprocessing  # noqa: E402


def make_row(path, split, label, component="cmp_1"):
    return {
        "relative_tiff_path": path,
        "class_label": label,
        "split_name": split,
        "component_id": component,
        "raster_width": "64",
        "raster_height": "64",
        "band_count": "13",
        "source_sha256": "a" * 64,
    }


class PreprocessingTests(unittest.TestCase):
    def test_tiff_reader_preserves_channel_order_and_shape(self):
        source = np.empty((64, 64, 13), dtype="<u2")
        for channel in range(13):
            source[:, :, channel] = channel * 100
        payload = source.tobytes()
        tags = {
            256: [64],
            257: [64],
            258: [16] * 13,
            259: [1],
            273: [8],
            277: [13],
            278: [64],
            279: [len(payload)],
            284: [1],
            339: [1] * 13,
        }
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "sample.tif"
            path.write_bytes(b"II*\x00\x08\x00\x00\x00" + payload)
            with patch.object(preprocessing, "_read_tiff_tags", return_value=tags):
                result = preprocessing.read_tiff_pixels(
                    path, hashlib.sha256(path.read_bytes()).hexdigest()
                )
        self.assertEqual(result.shape, (13, 64, 64))
        self.assertEqual(result.dtype, np.uint16)
        np.testing.assert_array_equal(result[:, 0, 0], np.arange(13) * 100)

    def test_tiff_reader_rejects_wrong_band_count_or_dimensions(self):
        tags = {
            256: [64],
            257: [64],
            258: [16] * 13,
            259: [1],
            273: [8],
            277: [12],
            278: [64],
            279: [64 * 64 * 13 * 2],
            284: [1],
            339: [1] * 13,
        }
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "sample.tif"
            path.write_bytes(b"II*\x00\x08\x00\x00\x00" + bytes(64 * 64 * 13 * 2))
            with patch.object(preprocessing, "_read_tiff_tags", return_value=tags):
                with self.assertRaisesRegex(RuntimeError, "dimensions or band count"):
                    preprocessing.read_tiff_pixels(
                        path, hashlib.sha256(path.read_bytes()).hexdigest()
                    )
            tags[277] = [13]
            tags[256] = [63]
            with patch.object(preprocessing, "_read_tiff_tags", return_value=tags):
                with self.assertRaisesRegex(RuntimeError, "dimensions or band count"):
                    preprocessing.read_tiff_pixels(
                        path, hashlib.sha256(path.read_bytes()).hexdigest()
                    )

    def test_tiff_reader_rejects_changed_source_hash(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "changed.tif"
            path.write_bytes(b"not-the-manifested-source")
            with self.assertRaisesRegex(RuntimeError, "SHA-256 changed"):
                preprocessing.read_tiff_pixels(path, "0" * 64)

    def test_train_only_statistics_and_fixed_validation_normalization(self):
        train_a = np.empty((13, 64, 64), dtype=np.uint16)
        train_b = np.empty_like(train_a)
        validation = np.empty_like(train_a)
        train_a.fill(10)
        train_b.fill(12)
        validation.fill(1000)
        rows = [
            make_row("train.tif", "train", "AnnualCrop"),
            make_row("train2.tif", "train", "AnnualCrop", "cmp_2"),
            make_row("validation.tif", "validation", "Forest"),
            make_row("test.tif", "test", "River"),
        ]
        reads = []

        def reader(row):
            reads.append(row["split_name"])
            return {
                "train": train_a if row["relative_tiff_path"] == "train.tif" else train_b,
                "validation": validation,
                "test": validation,
            }[row["split_name"]]

        stats = preprocessing.compute_training_statistics(rows, reader)
        self.assertEqual(reads, ["train", "train", "validation", "test"])
        self.assertEqual(stats["fit_sample_count"], 2)
        self.assertEqual(stats["bands"][0]["mean"], 11.0)
        self.assertEqual(stats["bands"][0]["population_std"], 1.0)
        validation_batch = next(
            preprocessing.iter_normalized_batches(
                rows,
                "validation",
                {"normalization": {"fit_statistics": stats["bands"]}},
                batch_size=1,
                sample_reader=reader,
            )
        )
        images, labels, _ = validation_batch
        self.assertEqual(labels.tolist(), [1])
        self.assertEqual(float(images[0, 0, 0, 0]), 989.0)

    def test_train_only_fit_raises_on_zero_training_variance(self):
        constant = np.ones((13, 64, 64), dtype=np.uint16)
        rows = [make_row("train.tif", "train", "AnnualCrop")]
        with self.assertRaisesRegex(RuntimeError, "zero per-band"):
            preprocessing.compute_training_statistics(rows, lambda _row: constant)

    def test_manifest_validation_rejects_duplicates_and_divided_components(self):
        rows = [
            make_row("one.tif", "train", "AnnualCrop", "cmp_shared"),
            make_row("two.tif", "validation", "Forest", "cmp_shared"),
            make_row("three.tif", "test", "River", "cmp_test"),
        ]
        with self.assertRaisesRegex(RuntimeError, "Components divided"):
            preprocessing.validate_manifest_rows(
                rows,
                expected_count=3,
                class_names=("AnnualCrop", "Forest", "River"),
            )
        rows[1] = make_row("one.tif", "validation", "Forest", "cmp_other")
        with self.assertRaisesRegex(RuntimeError, "Duplicate manifest path"):
            preprocessing.validate_manifest_rows(
                rows,
                expected_count=3,
                class_names=("AnnualCrop", "Forest", "River"),
            )

    def test_batches_preserve_labels_and_apply_saved_training_parameters(self):
        train_a = np.empty((13, 64, 64), dtype=np.uint16)
        train_b = np.empty_like(train_a)
        train_a.fill(8)
        train_b.fill(12)
        rows = [
            make_row("a.tif", "train", "AnnualCrop"),
            make_row("b.tif", "train", "Forest"),
        ]
        band_stats = [
            {
                "mean": 10.0,
                "population_std": 2.0,
            }
            for _ in range(13)
        ]
        config = {"normalization": {"fit_statistics": band_stats}}
        samples = {"a.tif": train_a, "b.tif": train_b}
        batches = list(
            preprocessing.iter_normalized_batches(
                rows,
                "train",
                config,
                batch_size=2,
                sample_reader=lambda row: samples[row["relative_tiff_path"]],
            )
        )
        self.assertEqual(len(batches), 1)
        images, labels, paths = batches[0]
        self.assertEqual(images.shape, (2, 13, 64, 64))
        self.assertEqual(images.dtype, np.float32)
        np.testing.assert_array_equal(labels, [0, 1])
        self.assertEqual(paths, ["a.tif", "b.tif"])
        self.assertAlmostEqual(float(images[0, 0, 0, 0]), -1.0)
        self.assertAlmostEqual(float(images[1, 0, 0, 0]), 1.0)


if __name__ == "__main__":
    unittest.main()

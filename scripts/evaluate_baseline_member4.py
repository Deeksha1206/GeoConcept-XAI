#!/usr/bin/env python
"""Generate real baseline predictions and Member 4 geographic evaluation artifacts."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sqlite3
import sys
from datetime import datetime, timezone
from pathlib import Path
from contextlib import closing

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
for import_root in (PROJECT_ROOT, SRC_ROOT):
    if str(import_root) not in sys.path:
        sys.path.insert(0, str(import_root))

from geoconcept_xai.evidence.store import (  # noqa: E402
    initialize_database,
    register_artifact,
    register_calibration_result,
    register_dataset,
    register_geographic_result,
    register_metric,
    register_model,
    register_run,
    register_split,
    register_uncertainty_result,
)
from geoconcept_xai.geographic.calibration import (  # noqa: E402
    compute_calibration_metrics,
    compute_predictive_uncertainty,
)
from geoconcept_xai.geographic.reliability import (  # noqa: E402
    compute_component_reliability,
)
from geoconcept_xai.models.baseline_cnn import load_baseline_checkpoint  # noqa: E402
from scripts import preprocess_eurosat  # noqa: E402


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def write_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")


def run_id_exists(database_path: Path, run_id: str) -> bool:
    with closing(sqlite3.connect(database_path)) as connection:
        row = connection.execute("SELECT 1 FROM runs WHERE run_id = ?", (run_id,)).fetchone()
    return row is not None


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=PROJECT_ROOT / "reports/baseline_cnn/run_seed_20261214/best_checkpoint.pt")
    parser.add_argument("--manifest", type=Path, default=PROJECT_ROOT / "data/processed/splits/split_manifest.csv")
    parser.add_argument("--normalization", type=Path, default=PROJECT_ROOT / "data/processed/preprocessing/normalization.json")
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "reports/member4")
    parser.add_argument("--database", type=Path, default=PROJECT_ROOT / "data/geoconcept_xai.db")
    parser.add_argument("--run-id", default="member4_run_seed_20261214")
    parser.add_argument("--batch-size", type=int, default=128)
    args = parser.parse_args()

    checkpoint = args.checkpoint.resolve()
    if not checkpoint.is_file():
        raise FileNotFoundError(
            f"No trained checkpoint found at {checkpoint}. "
            "Train it once with: .\\.venv\\Scripts\\python.exe scripts\\train_baseline.py"
        )

    manifest_path = args.manifest.resolve()
    normalization_path = args.normalization.resolve()
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    with manifest_path.open("r", encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    test_rows = [row for row in rows if row["split_name"] == "test"]
    if len(test_rows) != 4101:
        raise RuntimeError(f"Expected 4101 test manifest rows, found {len(test_rows)}")

    with normalization_path.open("r", encoding="utf-8") as stream:
        preprocessing = json.load(stream)

    classes = preprocessing["input"]["label_encoding"]["classes_in_index_order"]
    if classes != list(preprocess_eurosat.EXPECTED_CLASSES):
        raise RuntimeError("Normalization class order differs from the preprocessing contract")

    model, checkpoint_data = load_baseline_checkpoint(checkpoint)
    if checkpoint_data.get("manifest_sha256") and checkpoint_data["manifest_sha256"] != sha256_file(manifest_path):
        raise RuntimeError("Checkpoint manifest hash differs from the current verified manifest")
    if checkpoint_data.get("normalization_config_sha256") and checkpoint_data["normalization_config_sha256"] != sha256_file(normalization_path):
        raise RuntimeError("Checkpoint normalization hash differs from the current preprocessing config")

    model_probabilities: list[np.ndarray] = []
    model_predictions: list[int] = []
    targets: list[int] = []

    class_to_index = {name: index for index, name in enumerate(classes)}
    with torch.inference_mode():
        batches = preprocess_eurosat.iter_normalized_batches(
            test_rows,
            "test",
            preprocessing,
            batch_size=args.batch_size,
        )
        for images, labels, _paths in batches:
            logits = model(torch.from_numpy(images))
            probabilities = torch.softmax(logits, dim=1).cpu().numpy()
            model_probabilities.append(probabilities)
            model_predictions.extend(probabilities.argmax(axis=1).tolist())
            targets.extend(labels.tolist())

    probability_array = np.vstack(model_probabilities)
    y_true = np.asarray(targets, dtype=np.int64)
    y_pred = np.asarray(model_predictions, dtype=np.int64)
    if probability_array.shape != (len(test_rows), len(classes)):
        raise RuntimeError("Prediction probability shape does not match test manifest alignment")
    if len(y_true) != len(test_rows):
        raise RuntimeError("Prediction and manifest sample counts differ")

    uncertainty = compute_predictive_uncertainty(probability_array)
    calibration = compute_calibration_metrics(y_true, probability_array, num_bins=15)

    from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score

    overall_accuracy = float(accuracy_score(y_true, y_pred))
    overall_balanced_accuracy = float(balanced_accuracy_score(y_true, y_pred))
    overall_macro_f1 = float(f1_score(y_true, y_pred, labels=list(range(len(classes))), average="macro", zero_division=0))

    component_ids = [row["component_id"] for row in test_rows]
    ground_truth_names = [classes[index] for index in y_true]
    predicted_names = [classes[index] for index in y_pred]
    component_results = compute_component_reliability(
        ground_truth_names,
        predicted_names,
        component_ids,
        classes,
        min_samples=10,
    )

    predictions_path = output_dir / "test_predictions.csv"
    fieldnames = [
        "sample_id",
        "relative_tiff_path",
        "ground_truth_class",
        "predicted_class",
        "prediction_correct",
        "confidence",
        "predictive_entropy",
        "normalized_entropy",
        "geographic_component_id",
    ] + [f"probability_{name}" for name in classes]
    with predictions_path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        for index, row in enumerate(test_rows):
            record = {
                "sample_id": row["source_sha256"],
                "relative_tiff_path": row["relative_tiff_path"],
                "ground_truth_class": classes[y_true[index]],
                "predicted_class": classes[y_pred[index]],
                "prediction_correct": bool(y_true[index] == y_pred[index]),
                "confidence": uncertainty[index]["confidence"],
                "predictive_entropy": uncertainty[index]["predictive_entropy"],
                "normalized_entropy": uncertainty[index]["normalized_entropy"],
                "geographic_component_id": row["component_id"],
            }
            for class_index, name in enumerate(classes):
                record[f"probability_{name}"] = float(probability_array[index, class_index])
            writer.writerow(record)

    confidence_values = probability_array.max(axis=1)
    entropy_values = np.asarray([item["predictive_entropy"] for item in uncertainty], dtype=np.float64)
    normalized_entropy_values = np.asarray([item["normalized_entropy"] for item in uncertainty], dtype=np.float64)

    summary = {
        "run_id": args.run_id,
        "checkpoint": str(checkpoint.relative_to(PROJECT_ROOT)) if checkpoint.is_relative_to(PROJECT_ROOT) else str(checkpoint),
        "dataset_split": "test",
        "sample_count": len(test_rows),
        "split_designation": "spatially_separated_sample_level",
        "limitations": [
            "This is sample-level spatial separation, not source-scene-independent holdout validation.",
            "It is not a contiguous unseen-region geographic holdout.",
            "Calibration values are test-set estimates and were not tuned on the test set.",
        ],
        "overall_metrics": {
            "accuracy": overall_accuracy,
            "balanced_accuracy": overall_balanced_accuracy,
            "macro_f1": overall_macro_f1,
        },
        "component_count": len(component_results),
        "geographic_results": component_results,
        "calibration": calibration,
        "uncertainty_summary": {
            "mean_confidence": float(confidence_values.mean()),
            "median_confidence": float(np.median(confidence_values)),
            "mean_predictive_entropy": float(entropy_values.mean()),
            "mean_normalized_entropy": float(normalized_entropy_values.mean()),
            "minimum_confidence": float(confidence_values.min()),
            "maximum_confidence": float(confidence_values.max()),
        },
        "artifacts": {
            "predictions_csv": str(predictions_path.relative_to(PROJECT_ROOT)),
            "summary_json": str((output_dir / "evaluation_summary.json").relative_to(PROJECT_ROOT)),
        },
    }
    summary_path = output_dir / "evaluation_summary.json"
    write_json(summary_path, summary)

    manifest_hash = sha256_file(manifest_path)
    metadata_path = PROJECT_ROOT / "data/processed/splits/split_metadata.json"
    database_path = args.database.resolve()
    initialize_database(database_path)
    if run_id_exists(database_path, args.run_id):
        raise RuntimeError(f"Refusing to overwrite existing evidence run: {args.run_id}")

    config_path = PROJECT_ROOT / "configs" / "baseline_cnn.json"
    completed_at = datetime.now(timezone.utc).isoformat()
    with closing(sqlite3.connect(database_path)) as connection:
        connection.execute("PRAGMA foreign_keys = ON")
        if connection.execute("SELECT 1 FROM datasets WHERE dataset_id = ?", ("eurosat_ms_v2",)).fetchone() is None:
            register_dataset(database_path, "eurosat_ms_v2", "EuroSAT Multispectral", "v2", "https://zenodo.org/records/7711810", {"archive_md5": "091174add3c8e680a49244acf185b9f0", "channel_count": 13, "image_size": "64x64", "sample_count": 27000, "classes": 10})
        else:
            connection.execute("UPDATE datasets SET name=?, version=?, source=?, provenance_json=? WHERE dataset_id=?", ("EuroSAT Multispectral", "v2", "https://zenodo.org/records/7711810", json.dumps({"archive_md5": "091174add3c8e680a49244acf185b9f0", "channel_count": 13, "image_size": "64x64", "sample_count": 27000, "classes": 10}, sort_keys=True), "eurosat_ms_v2"))
        if connection.execute("SELECT 1 FROM splits WHERE split_id = ?", ("eurosat_spatial_v1",)).fetchone() is None:
            register_split(database_path, "eurosat_spatial_v1", "eurosat_ms_v2", "spatially_separated_sample_level", manifest_hash, sha256_file(metadata_path))
        else:
            connection.execute("UPDATE splits SET designation=?, manifest_sha256=?, metadata_sha256=? WHERE split_id=?", ("spatially_separated_sample_level", manifest_hash, sha256_file(metadata_path), "eurosat_spatial_v1"))
        model_architecture = checkpoint_data.get("model_config", {})
        model_config_hash = sha256_file(config_path)
        if connection.execute("SELECT 1 FROM models WHERE model_id = ?", ("baseline_cnn_v1",)).fetchone() is None:
            register_model(database_path, "baseline_cnn_v1", "EuroSATCNNBaseline", model_architecture, model_config_hash)
        else:
            connection.execute("UPDATE models SET name=?, architecture_json=?, config_sha256=? WHERE model_id=?", ("EuroSATCNNBaseline", json.dumps(model_architecture, sort_keys=True), model_config_hash, "baseline_cnn_v1"))
        connection.commit()
    register_run(database_path, args.run_id, "Member 4 baseline geographic reliability and calibration evaluation", "completed", "eurosat_ms_v2", "eurosat_spatial_v1", "baseline_cnn_v1", int(checkpoint_data.get("training_config", {}).get("seed", 20261214)), {"platform": sys.platform, "torch": torch.__version__, "numpy": np.__version__}, {"checkpoint": str(checkpoint.relative_to(PROJECT_ROOT)), "normalization_fit_split": "train", "min_component_samples": 10}, started_at=completed_at, completed_at=completed_at, interpretation_limits="Sample-level spatial separation; test-set calibration estimates; not a contiguous region holdout.")

    for name, value in summary["overall_metrics"].items():
        register_metric(database_path, args.run_id, name, value, "test")
    for item in component_results:
        register_geographic_result(database_path, args.run_id, item["component_id"], item["sample_count"], item["accuracy"], item["macro_f1"], item["status"])
    register_calibration_result(database_path, args.run_id, "test", calibration["ece"], calibration["brier_score"], calibration["num_bins"], calibration["sample_count"], calibration["calibration_bins"])
    register_uncertainty_result(database_path, args.run_id, "test", summary["uncertainty_summary"])

    for artifact_path, artifact_type in (
        (predictions_path, "test_predictions_csv"),
        (summary_path, "member4_evaluation_summary"),
        (checkpoint, "baseline_checkpoint"),
        (manifest_path, "split_manifest"),
        (normalization_path, "normalization_config"),
    ):
        artifact_id = f"{args.run_id}_{artifact_type}"
        register_artifact(database_path, artifact_id, args.run_id, artifact_type, str(artifact_path.relative_to(PROJECT_ROOT)) if artifact_path.is_relative_to(PROJECT_ROOT) else str(artifact_path), sha256_file(artifact_path), {"format": artifact_type.split("_")[-1]})

    print(json.dumps(summary["overall_metrics"], sort_keys=True))
    print(f"wrote {predictions_path}")
    print(f"wrote {summary_path}")
    print(f"registered run {args.run_id}")


if __name__ == "__main__":
    main()

#!/usr/bin/env python
"""Evaluate the released GeoConceptNet checkpoint without changing baseline outputs."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sqlite3
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
for import_root in (PROJECT_ROOT, PROJECT_ROOT / "src"):
    if str(import_root) not in sys.path:
        sys.path.insert(0, str(import_root))

from geoconcept_xai.evaluation.reporting import build_evaluation_analysis  # noqa: E402
from geoconcept_xai.evaluation.visualization import (  # noqa: E402
    write_confidence_calibration_plot,
    write_per_class_reliability,
    write_reliability_diagram,
)
from geoconcept_xai.models.geoconceptnet import (  # noqa: E402
    count_trainable_parameters,
    load_geoconceptnet_checkpoint,
)
from scripts import preprocess_eurosat  # noqa: E402


DEFAULT_CHECKPOINT = (
    PROJECT_ROOT
    / "artifacts"
    / "geoconceptnet_release"
    / "GeoConceptNet_Release"
    / "best_checkpoint.pt"
)
DEFAULT_OUTPUT = (
    PROJECT_ROOT
    / "reports"
    / "geoconceptnet"
    / "release_evaluation_current_member4"
)
DEFAULT_BASELINE_RUN_ID = "member4_run_seed_20261214_final"
DEFAULT_RUN_ID = "geoconceptnet_release_current_member4"
DATASET_ID = "eurosat_ms_v2"
MODEL_ID = "geoconceptnet_release_v1"
MIN_COMPONENT_SAMPLES = 10
CALIBRATION_BINS = 15


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def project_relative(path: Path) -> str:
    resolved = path.resolve()
    try:
        return resolved.relative_to(PROJECT_ROOT).as_posix()
    except ValueError:
        return path.name


def read_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8-sig") as stream:
        value = json.load(stream)
    if not isinstance(value, dict):
        raise ValueError(f"Expected a JSON object in {path}")
    return value


def write_json(path: Path, value: dict[str, Any]) -> None:
    path.write_text(
        json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def load_baseline_predictions(
    path: Path,
    test_rows: list[dict[str, str]],
    class_names: list[str],
) -> np.ndarray:
    with path.open("r", encoding="utf-8", newline="") as stream:
        prediction_rows = list(csv.DictReader(stream))
    if len(prediction_rows) != len(test_rows):
        raise ValueError(
            f"Baseline prediction count differs from the current test manifest: "
            f"{len(prediction_rows)} != {len(test_rows)}"
        )

    probabilities = np.empty((len(test_rows), len(class_names)), dtype=np.float64)
    for index, (prediction, manifest) in enumerate(zip(prediction_rows, test_rows)):
        if prediction.get("relative_tiff_path") != manifest["relative_tiff_path"]:
            raise ValueError(
                f"Baseline predictions are not aligned with the current test manifest "
                f"at row {index}"
            )
        if prediction.get("ground_truth_class") != manifest["class_label"]:
            raise ValueError(
                f"Baseline target differs from the current manifest at row {index}"
            )
        if prediction.get("geographic_component_id") != manifest["component_id"]:
            raise ValueError(
                f"Baseline component differs from the current manifest at row {index}"
            )
        if prediction.get("sample_id") != manifest["source_sha256"]:
            raise ValueError(
                f"Baseline source hash differs from the current manifest at row {index}"
            )
        for class_index, class_name in enumerate(class_names):
            probabilities[index, class_index] = float(
                prediction[f"probability_{class_name}"]
            )
    return probabilities


def infer_geoconceptnet(
    checkpoint_path: Path,
    test_rows: list[dict[str, str]],
    preprocessing: dict[str, Any],
    batch_size: int,
    cpu_threads: int,
) -> tuple[np.ndarray, dict[str, Any]]:
    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    torch.set_num_threads(cpu_threads)
    model, checkpoint = load_geoconceptnet_checkpoint(checkpoint_path)
    class_count = int(model.config.num_classes)
    probability_batches = []
    seen_paths: list[str] = []
    with torch.inference_mode():
        for images, _labels, paths in preprocess_eurosat.iter_normalized_batches(
            test_rows,
            "test",
            preprocessing,
            batch_size=batch_size,
        ):
            output = model(torch.from_numpy(images))
            probability_batches.append(output.probabilities.cpu().numpy())
            seen_paths.extend(paths)
    probabilities = np.vstack(probability_batches)
    expected_paths = [row["relative_tiff_path"] for row in test_rows]
    if seen_paths != expected_paths:
        raise RuntimeError("GeoConceptNet inference order differs from the test manifest")
    if probabilities.shape != (len(test_rows), class_count):
        raise RuntimeError(
            f"Unexpected GeoConceptNet probabilities shape: {probabilities.shape}"
        )
    return probabilities, checkpoint


def create_prediction_csv(
    path: Path,
    rows: list[dict[str, str]],
    class_names: list[str],
    probabilities: np.ndarray,
) -> None:
    fields = [
        "sample_id",
        "relative_tiff_path",
        "ground_truth_class",
        "predicted_class",
        "prediction_correct",
        "maximum_softmax_probability",
        "predictive_entropy",
        "normalized_entropy",
        "geographic_component_id",
    ] + [f"probability_{name}" for name in class_names]
    predicted = probabilities.argmax(axis=1)
    from geoconcept_xai.geographic.calibration import compute_predictive_uncertainty

    uncertainty = compute_predictive_uncertainty(probabilities)
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for index, row in enumerate(rows):
            record = {
                "sample_id": row["source_sha256"],
                "relative_tiff_path": row["relative_tiff_path"],
                "ground_truth_class": row["class_label"],
                "predicted_class": class_names[int(predicted[index])],
                "prediction_correct": bool(
                    class_names[int(predicted[index])] == row["class_label"]
                ),
                "maximum_softmax_probability": uncertainty[index]["confidence"],
                "predictive_entropy": uncertainty[index]["predictive_entropy"],
                "normalized_entropy": uncertainty[index]["normalized_entropy"],
                "geographic_component_id": row["component_id"],
            }
            record.update({
                f"probability_{name}": float(probabilities[index, class_index])
                for class_index, name in enumerate(class_names)
            })
            writer.writerow(record)


def _legacy_statistics_match(preprocessing: dict[str, Any]) -> bool | None:
    legacy_path = (
        PROJECT_ROOT
        / "data"
        / "processed"
        / "preprocessing"
        / "normalization_original_f0de68.json"
    )
    if not legacy_path.is_file():
        return None
    legacy = read_json(legacy_path)
    current_stats = preprocessing.get("normalization", {}).get("fit_statistics")
    legacy_stats = legacy.get("normalization", {}).get("fit_statistics")
    return current_stats == legacy_stats


def build_provenance(
    checkpoint_path: Path,
    checkpoint: dict[str, Any],
    run_config_path: Path,
    evaluation_path: Path,
    manifest_sha256: str,
    split_metadata_sha256: str,
    split_metadata: dict[str, Any],
    preprocessing: dict[str, Any],
    normalization_path: Path,
    model_config_path: Path,
) -> dict[str, Any]:
    release_metadata = checkpoint.get("metadata", {})
    expected_manifest = release_metadata.get("manifest_sha256")
    expected_split_metadata = release_metadata.get("split_metadata_sha256")
    expected_normalization = release_metadata.get("normalization_sha256")
    actual_normalization = sha256_file(normalization_path)
    comparisons = {
        "manifest_sha256_matches": expected_manifest == manifest_sha256,
        "split_metadata_sha256_matches": (
            expected_split_metadata == split_metadata_sha256
        ),
        "normalization_sha256_matches": (
            expected_normalization == actual_normalization
        ),
        "split_designation_matches": (
            release_metadata.get("split_designation")
            == preprocessing["dataset"]["split_designation"]
        ),
        "class_order_matches": (
            release_metadata.get("class_names")
            == preprocessing["input"]["label_encoding"]["classes_in_index_order"]
        ),
        "retained_legacy_normalization_statistics_match": (
            _legacy_statistics_match(preprocessing)
        ),
    }
    mismatch_descriptions = []
    if not comparisons["manifest_sha256_matches"]:
        mismatch_descriptions.append(
            "Checkpoint manifest SHA-256 differs from current verified manifest."
        )
    if not comparisons["split_metadata_sha256_matches"]:
        mismatch_descriptions.append(
            "Checkpoint split-metadata SHA-256 differs from current verified metadata."
        )
    if not comparisons["normalization_sha256_matches"]:
        mismatch_descriptions.append(
            "Checkpoint normalization SHA-256 differs from current normalization config."
        )
    if not comparisons["split_designation_matches"]:
        mismatch_descriptions.append(
            "Checkpoint split designation differs from current split designation."
        )
    if not comparisons["class_order_matches"]:
        mismatch_descriptions.append(
            "Checkpoint class order differs from current normalization class order."
        )

    current_split = split_metadata["split"]
    source_report = read_json(evaluation_path) if evaluation_path.is_file() else {}
    source_run_config = read_json(run_config_path) if run_config_path.is_file() else {}
    current_checkpoint_hash = sha256_file(checkpoint_path)
    return {
        "evaluation_run_id": DEFAULT_RUN_ID,
        "experiment_name": release_metadata.get("experiment_name"),
        "training_seed": release_metadata.get("seed"),
        "checkpoint_epoch": checkpoint.get("epoch"),
        "checkpoint_sha256": current_checkpoint_hash,
        "checkpoint_path": project_relative(checkpoint_path),
        "release_run_config_sha256": (
            sha256_file(run_config_path) if run_config_path.is_file() else None
        ),
        "release_evaluation_sha256": (
            sha256_file(evaluation_path) if evaluation_path.is_file() else None
        ),
        "dataset": {
            "dataset_id": DATASET_ID,
            "name": preprocessing["dataset"]["name"],
            "version": preprocessing["dataset"]["version"],
            "source": preprocessing["dataset"]["source"],
            "archive_md5": split_metadata["dataset"]["archive_md5_verified"],
            "dataset_content_inventory_sha256": (
                split_metadata["dataset"]["dataset_content_inventory_sha256"]
            ),
            "current_manifest_sha256": manifest_sha256,
            "release_manifest_sha256": expected_manifest,
        },
        "split": {
            "split_id": None,
            "designation": current_split["designation"],
            "current_manifest_sha256": manifest_sha256,
            "release_manifest_sha256": expected_manifest,
            "current_metadata_sha256": split_metadata_sha256,
            "release_metadata_sha256": expected_split_metadata,
            "seed": current_split.get("seed"),
            "proximity_threshold_m": current_split.get("threshold_m"),
            "protocol": current_split.get("allocation_algorithm"),
            "protocol_summary": (
                "Footprints within 1,280 m are connected into indivisible components; "
                "components are assigned to splits. Sample-level spatial separation "
                "does not guarantee source-scene or contiguous-region holdout."
            ),
        },
        "normalization": {
            "fit_split": preprocessing["normalization"]["fit_split"],
            "fit_sample_count": preprocessing["normalization"]["fit_sample_count"],
            "current_sha256": actual_normalization,
            "release_sha256": expected_normalization,
            "formula": preprocessing["normalization"]["formula"],
            "method": preprocessing["normalization"]["method"],
            "retained_legacy_stats_match_current": (
                comparisons["retained_legacy_normalization_statistics_match"]
            ),
            "release_hash_reproduced_from_retained_legacy_file": False,
        },
        "model": {
            "name": checkpoint.get("model_name"),
            "model_id": MODEL_ID,
            "configuration": checkpoint.get("model_config"),
            "parameter_count": release_metadata.get("parameter_count"),
            "release_config_sha256": release_metadata.get(
                "model_config_sha256"
            ),
            "current_config_sha256": sha256_file(model_config_path),
        },
        "identifiers": {
            "run_id": DEFAULT_RUN_ID,
            "dataset_id": DATASET_ID,
            "split_id": None,
            "model_id": MODEL_ID,
            "release_experiment_name": release_metadata.get("experiment_name"),
        },
        "release_reported_test_metrics": {
            key: source_report.get(key)
            for key in (
                "test_samples",
                "test_loss",
                "accuracy",
                "macro_f1",
                "balanced_accuracy",
            )
            if key in source_report
        },
        "release_training_configuration": source_run_config.get(
            "experiment", {}
        ).get("training"),
        "comparison": comparisons,
        "mismatches": mismatch_descriptions,
        "evaluation_status": (
            "unverified_provenance_mismatch"
            if mismatch_descriptions
            else "verified"
        ),
        "interpretation": (
            "The supplied checkpoint was evaluated against the current test manifest, "
            "but its recorded training manifest and normalization hashes do not match. "
            "The checkpoint may have seen samples in this current test split; these "
            "results are not a verified held-out estimate and must not be compared as "
            "an equivalent Member 4 experiment."
            if mismatch_descriptions
            else "The checkpoint provenance matches the current verified data artifacts."
        ),
        "split_limitations": [
            "Spatially separated sample-level split using the 1,280 m proximity-connected component protocol.",
            "Not source-scene-independent.",
            "Not a contiguous unseen-region holdout.",
        ],
    }


def resolve_current_split_id(
    database_path: Path,
    manifest_sha256: str,
    split_metadata_sha256: str,
) -> str:
    connection = sqlite3.connect(database_path)
    try:
        row = connection.execute(
            """
            SELECT split_id FROM splits
            WHERE dataset_id = ? AND manifest_sha256 = ? AND metadata_sha256 = ?
            """,
            (DATASET_ID, manifest_sha256, split_metadata_sha256),
        ).fetchone()
        if row:
            return str(row[0])
        split_id = f"eurosat_spatial_{manifest_sha256[:12]}"
        conflict = connection.execute(
            "SELECT manifest_sha256, metadata_sha256 FROM splits WHERE split_id = ?",
            (split_id,),
        ).fetchone()
        if conflict and tuple(conflict) != (
            manifest_sha256,
            split_metadata_sha256,
        ):
            raise RuntimeError(
                "The derived split identifier is already registered with different hashes"
            )
        return split_id
    finally:
        connection.close()


def _ensure_database_references(
    connection: sqlite3.Connection,
    manifest_sha256: str,
    split_metadata_sha256: str,
    model_config: dict[str, Any],
    model_config_sha256: str,
) -> tuple[str, str]:
    dataset = connection.execute(
        "SELECT name, version FROM datasets WHERE dataset_id = ?",
        (DATASET_ID,),
    ).fetchone()
    if dataset is None:
        connection.execute(
            """
            INSERT INTO datasets(dataset_id, name, version, source, provenance_json)
            VALUES (?, ?, ?, ?, ?)
            """,
            (
                DATASET_ID,
                "EuroSAT Multispectral",
                "v2",
                "https://zenodo.org/records/7711810",
                json.dumps({"archive_md5": "091174add3c8e680a49244acf185b9f0"}),
            ),
        )
    elif tuple(dataset) != ("EuroSAT Multispectral", "v2"):
        raise RuntimeError("Existing dataset registration conflicts; refusing to update it")

    split = connection.execute(
        """
        SELECT split_id FROM splits
        WHERE dataset_id = ? AND manifest_sha256 = ? AND metadata_sha256 = ?
        """,
        (DATASET_ID, manifest_sha256, split_metadata_sha256),
    ).fetchone()
    if split is None:
        split_id = f"eurosat_spatial_{manifest_sha256[:12]}"
        if connection.execute(
            "SELECT 1 FROM splits WHERE split_id = ?", (split_id,)
        ).fetchone():
            raise RuntimeError("Split identifier is already used for different provenance")
        connection.execute(
            """
            INSERT INTO splits(
                split_id, dataset_id, designation, manifest_sha256, metadata_sha256
            ) VALUES (?, ?, ?, ?, ?)
            """,
            (
                split_id,
                DATASET_ID,
                "spatially_separated_sample_level",
                manifest_sha256,
                split_metadata_sha256,
            ),
        )
    else:
        split_id = split[0]

    model = connection.execute(
        """
        SELECT name, architecture_json, config_sha256 FROM models
        WHERE model_id = ?
        """,
        (MODEL_ID,),
    ).fetchone()
    architecture_json = json.dumps(model_config, sort_keys=True)
    if model is None:
        connection.execute(
            """
            INSERT INTO models(model_id, name, architecture_json, config_sha256)
            VALUES (?, ?, ?, ?)
            """,
            (MODEL_ID, "GeoConceptNet", architecture_json, model_config_sha256),
        )
    elif (
        model[0] != "GeoConceptNet"
        or model[1] != architecture_json
        or model[2] != model_config_sha256
    ):
        raise RuntimeError("Existing model registration conflicts; refusing to update it")
    return DATASET_ID, split_id


def register_new_evaluation(
    database_path: Path,
    run_id: str,
    baseline_run_id: str,
    report: dict[str, Any],
    baseline_report_path: Path,
    output_files: dict[str, Path],
    checkpoint_data: dict[str, Any],
    manifest_sha256: str,
    split_metadata_sha256: str,
    model_config_sha256: str,
) -> str:
    connection = sqlite3.connect(database_path)
    try:
        connection.execute("PRAGMA foreign_keys = ON")
        connection.execute("BEGIN IMMEDIATE")
        if connection.execute(
            "SELECT 1 FROM runs WHERE run_id = ?", (run_id,)
        ).fetchone():
            raise RuntimeError(f"Refusing to overwrite existing run: {run_id}")
        baseline = connection.execute(
            """
            SELECT r.model_id, r.status
            FROM runs r WHERE r.run_id = ?
            """,
            (baseline_run_id,),
        ).fetchone()
        if baseline != ("baseline_cnn_v1", "completed"):
            raise RuntimeError(
                f"Expected completed Member 4 baseline run {baseline_run_id}"
            )
        dataset_id, split_id = _ensure_database_references(
            connection,
            manifest_sha256,
            split_metadata_sha256,
            checkpoint_data["model_config"],
            model_config_sha256,
        )
        now = datetime.now(timezone.utc).isoformat()
        status = (
            "unverified"
            if report["provenance"]["mismatches"]
            else "completed"
        )
        connection.execute(
            """
            INSERT INTO runs(
                run_id, experiment_name, status, dataset_id, split_id, model_id,
                seed, environment_json, config_json, started_at, completed_at,
                interpretation_limits
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                run_id,
                "GeoConceptNet release evaluation on current Member 4 split",
                status,
                dataset_id,
                split_id,
                MODEL_ID,
                report["provenance"]["training_seed"],
                json.dumps({"torch": torch.__version__, "numpy": np.__version__}),
                json.dumps({
                    "checkpoint_sha256": report["provenance"]["checkpoint_sha256"],
                    "split_id": split_id,
                    "normalization_fit_split": "train",
                    "min_component_samples": MIN_COMPONENT_SAMPLES,
                    "provenance_status": report["provenance"]["evaluation_status"],
                }, sort_keys=True),
                now,
                now,
                report["provenance"]["interpretation"],
            ),
        )
        for metric_name, metric_value in report["overall_metrics"].items():
            if isinstance(metric_value, (int, float)) and metric_name != "sample_count":
                connection.execute(
                    """
                    INSERT INTO metrics(run_id, metric_name, metric_value, evaluation_split)
                    VALUES (?, ?, ?, 'test')
                    """,
                    (run_id, metric_name, float(metric_value)),
                )
        for component in report["geographic_reliability"]["components"]:
            connection.execute(
                """
                INSERT INTO geographic_results(
                    run_id, component_id, sample_count, accuracy, macro_f1, status
                ) VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    run_id,
                    component["component_id"],
                    component["sample_count"],
                    component["accuracy"],
                    component["macro_f1"],
                    component["status"],
                ),
            )
        calibration = report["calibration"]
        connection.execute(
            """
            INSERT INTO calibration_results(
                run_id, evaluation_split, ece, brier_score, num_bins,
                sample_count, calibration_bins_json
            ) VALUES (?, 'test', ?, ?, ?, ?, ?)
            """,
            (
                run_id,
                calibration["ece"],
                calibration["brier_score"],
                calibration["num_bins"],
                calibration["sample_count"],
                json.dumps(calibration["calibration_bins"], sort_keys=True),
            ),
        )
        uncertainty = report["uncertainty"]
        connection.execute(
            """
            INSERT INTO uncertainty_results(
                run_id, evaluation_split, mean_confidence, median_confidence,
                minimum_confidence, maximum_confidence, mean_predictive_entropy,
                mean_normalized_entropy
            ) VALUES (?, 'test', ?, ?, ?, ?, ?, ?)
            """,
            (
                run_id,
                uncertainty["maximum_softmax_probability"]["mean"],
                uncertainty["maximum_softmax_probability"]["median"],
                uncertainty["maximum_softmax_probability"]["minimum"],
                uncertainty["maximum_softmax_probability"]["maximum"],
                uncertainty["predictive_entropy"]["mean"],
                uncertainty["normalized_entropy"]["mean"],
            ),
        )
        artifact_entries = [
            (f"{run_id}_{key}", run_id, key, path)
            for key, path in output_files.items()
        ]
        artifact_entries.append((
            f"{baseline_run_id}_supplemental_{run_id}",
            baseline_run_id,
            "evaluation_report_json",
            baseline_report_path,
        ))
        for artifact_id, artifact_run, artifact_type, path in artifact_entries:
            if connection.execute(
                "SELECT 1 FROM artifacts WHERE artifact_id = ?", (artifact_id,)
            ).fetchone():
                raise RuntimeError(
                    f"Refusing to overwrite existing artifact registration: {artifact_id}"
                )
            connection.execute(
                """
                INSERT INTO artifacts(
                    artifact_id, run_id, artifact_type, path, sha256, metadata_json
                ) VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    artifact_id,
                    artifact_run,
                    artifact_type,
                    project_relative(path),
                    sha256_file(path),
                    json.dumps({"format": path.suffix.lstrip(".")}),
                ),
            )
        connection.commit()
        return split_id
    except Exception:
        connection.rollback()
        raise
    finally:
        connection.close()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument(
        "--manifest",
        type=Path,
        default=PROJECT_ROOT / "data" / "processed" / "splits" / "split_manifest.csv",
    )
    parser.add_argument(
        "--normalization",
        type=Path,
        default=PROJECT_ROOT
        / "data"
        / "processed"
        / "preprocessing"
        / "normalization.json",
    )
    parser.add_argument(
        "--baseline-predictions",
        type=Path,
        default=PROJECT_ROOT / "reports" / "member4" / "test_predictions.csv",
    )
    parser.add_argument(
        "--baseline-checkpoint",
        type=Path,
        default=PROJECT_ROOT
        / "reports"
        / "baseline_cnn"
        / "run_seed_20261214_member4"
        / "best_checkpoint.pt",
    )
    parser.add_argument("--baseline-run-id", default=DEFAULT_BASELINE_RUN_ID)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument(
        "--database",
        type=Path,
        default=PROJECT_ROOT / "data" / "geoconcept_xai.db",
    )
    parser.add_argument("--run-id", default=DEFAULT_RUN_ID)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--cpu-threads", type=int, default=4)
    parser.add_argument("--skip-database-registration", action="store_true")
    args = parser.parse_args()

    checkpoint_path = args.checkpoint.resolve()
    manifest_path = args.manifest.resolve()
    normalization_path = args.normalization.resolve()
    baseline_predictions_path = args.baseline_predictions.resolve()
    baseline_checkpoint_path = args.baseline_checkpoint.resolve()
    output_dir = args.output_dir.resolve()
    database_path = args.database.resolve()

    for path, label in (
        (checkpoint_path, "GeoConceptNet checkpoint"),
        (manifest_path, "split manifest"),
        (normalization_path, "normalization config"),
        (baseline_predictions_path, "baseline predictions"),
        (baseline_checkpoint_path, "baseline checkpoint"),
    ):
        if not path.is_file():
            raise FileNotFoundError(f"{label} not found: {path}")
    if not args.skip_database_registration and not database_path.is_file():
        raise FileNotFoundError(
            f"Configured database not found: {database_path}; refusing to create a new one"
        )
    if output_dir.exists():
        raise FileExistsError(
            f"Output directory already exists; refusing to overwrite it: {output_dir}"
        )
    if args.cpu_threads < 1:
        raise ValueError("cpu-threads must be positive")

    rows, split_metadata, manifest_sha256, split_metadata_sha256 = (
        preprocess_eurosat.load_verified_manifest()
    )
    if manifest_path != (
        PROJECT_ROOT / "data" / "processed" / "splits" / "split_manifest.csv"
    ).resolve():
        raise ValueError(
            "Evaluation must use the current verified split manifest; custom splits are not supported"
        )
    if normalization_path != preprocess_eurosat.OUTPUT_PATH.resolve():
        raise ValueError(
            "Evaluation must use the current normalization config; custom preprocessing is not supported"
        )
    preprocessing = read_json(normalization_path)
    if preprocessing["dataset"]["manifest_sha256"] != manifest_sha256:
        raise ValueError("Normalization config does not match the current manifest")
    class_names = preprocessing["input"]["label_encoding"]["classes_in_index_order"]
    if class_names != list(preprocess_eurosat.EXPECTED_CLASSES):
        raise ValueError("Normalization class order differs from the preprocessing contract")
    test_rows = [row for row in rows if row["split_name"] == "test"]
    if not test_rows:
        raise ValueError("The verified split has no test rows")

    run_config_path = checkpoint_path.parent / "run_config.json"
    release_evaluation_path = checkpoint_path.parent / "evaluation.json"
    model_config_path = (
        PROJECT_ROOT / "configs" / "geoconceptnet.json"
    ).resolve()
    if not args.skip_database_registration and not output_dir.is_relative_to(
        PROJECT_ROOT
    ):
        raise ValueError(
            "Database-registered evaluation artifacts must be inside the project root"
        )
    if not model_config_path.is_file():
        raise FileNotFoundError(f"Model configuration not found: {model_config_path}")
    geo_probabilities, checkpoint = infer_geoconceptnet(
        checkpoint_path,
        test_rows,
        preprocessing,
        args.batch_size,
        args.cpu_threads,
    )
    if checkpoint.get("model_name") != "GeoConceptNet":
        raise ValueError("Checkpoint is not a GeoConceptNet checkpoint")
    if count_trainable_parameters_from_config(checkpoint) != checkpoint.get(
        "metadata", {}
    ).get("parameter_count"):
        raise ValueError("Checkpoint parameter count differs from its metadata")

    baseline_probabilities = load_baseline_predictions(
        baseline_predictions_path,
        test_rows,
        class_names,
    )
    targets = np.asarray(
        [class_names.index(row["class_label"]) for row in test_rows],
        dtype=np.int64,
    )
    component_ids = [row["component_id"] for row in test_rows]
    baseline_analysis = build_evaluation_analysis(
        targets,
        baseline_probabilities,
        class_names,
        component_ids,
        min_component_samples=MIN_COMPONENT_SAMPLES,
        num_bins=CALIBRATION_BINS,
    )
    geo_analysis = build_evaluation_analysis(
        targets,
        geo_probabilities,
        class_names,
        component_ids,
        min_component_samples=MIN_COMPONENT_SAMPLES,
        num_bins=CALIBRATION_BINS,
    )
    baseline_provenance = {
        "evaluation_run_id": args.baseline_run_id,
        "experiment_name": "Member 4 verified baseline CNN evaluation",
        "checkpoint_sha256": sha256_file(baseline_checkpoint_path),
        "checkpoint_path": project_relative(baseline_checkpoint_path),
        "dataset": {
            "dataset_id": DATASET_ID,
            "manifest_sha256": manifest_sha256,
        },
        "split": {
            "designation": split_metadata["split"]["designation"],
            "manifest_sha256": manifest_sha256,
            "metadata_sha256": split_metadata_sha256,
        },
        "normalization": {
            "sha256": sha256_file(normalization_path),
            "fit_split": preprocessing["normalization"]["fit_split"],
        },
        "evaluation_status": "verified_member4_artifact_alignment",
        "source_predictions_sha256": sha256_file(baseline_predictions_path),
    }
    release_provenance = build_provenance(
        checkpoint_path,
        checkpoint,
        run_config_path,
        release_evaluation_path,
        manifest_sha256,
        split_metadata_sha256,
        split_metadata,
        preprocessing,
        normalization_path,
        model_config_path,
    )
    selected_split_id = None
    if not args.skip_database_registration:
        selected_split_id = resolve_current_split_id(
            database_path,
            manifest_sha256,
            split_metadata_sha256,
        )
    geo_provenance = {
        **release_provenance,
        "evaluation_run_id": args.run_id,
        "split": {
            **release_provenance["split"],
            "split_id": selected_split_id,
        },
        "identifiers": {
            **release_provenance["identifiers"],
            "run_id": args.run_id,
            "split_id": selected_split_id,
        },
    }
    baseline_report = {
        "schema_version": 1,
        "run_id": args.baseline_run_id,
        "model_name": "EuroSATCNNBaseline",
        "evaluation_split": "test",
        **baseline_analysis,
        "provenance": baseline_provenance,
        "split_limitations": release_provenance["split_limitations"],
    }
    geo_report = {
        "schema_version": 1,
        "run_id": args.run_id,
        "model_name": "GeoConceptNet",
        "evaluation_split": "test",
        **geo_analysis,
        "provenance": geo_provenance,
        "split_limitations": release_provenance["split_limitations"],
    }

    output_dir.mkdir(parents=True)
    baseline_report_path = output_dir / "baseline_analysis.json"
    geo_report_path = output_dir / "evaluation_report.json"
    comparison_path = output_dir / "model_comparison.json"
    prediction_path = output_dir / "geoconceptnet_test_predictions.csv"
    write_json(baseline_report_path, baseline_report)
    write_json(geo_report_path, geo_report)
    create_prediction_csv(prediction_path, test_rows, class_names, geo_probabilities)
    comparison = {
        "schema_version": 1,
        "evaluation_split": "test",
        "baseline_run_id": args.baseline_run_id,
        "geoconceptnet_run_id": args.run_id,
        "metrics_are_independently_scoped": True,
        "models": {
            "baseline_cnn": baseline_report,
            "geoconceptnet": geo_report,
        },
        "warning": (
            "GeoConceptNet checkpoint provenance does not match the current split "
            "and normalization hashes. Its results may not be an out-of-sample "
            "estimate; do not interpret the metric difference as a controlled model comparison."
        ),
    }
    write_json(comparison_path, comparison)

    outputs: dict[str, Path] = {
        "evaluation_report_json": geo_report_path,
        "model_comparison_json": comparison_path,
        "test_predictions_csv": prediction_path,
    }
    for model_key, report, probabilities, analysis in (
        ("baseline_cnn", baseline_report, baseline_probabilities, baseline_analysis),
        ("geoconceptnet", geo_report, geo_probabilities, geo_analysis),
    ):
        prefix = output_dir / model_key
        y_true_bool = targets == probabilities.argmax(axis=1)
        reliability_path = Path(f"{prefix}_reliability.svg")
        confidence_path = Path(f"{prefix}_confidence.svg")
        class_calibration_path = Path(f"{prefix}_per_class_calibration.svg")
        write_reliability_diagram(
            reliability_path,
            analysis["calibration"],
            f"{report['model_name']} reliability diagram",
        )
        write_confidence_calibration_plot(
            confidence_path,
            probabilities.max(axis=1),
            y_true_bool,
            f"{report['model_name']} maximum-softmax distribution",
            num_bins=CALIBRATION_BINS,
        )
        write_per_class_reliability(
            class_calibration_path,
            analysis["calibration"]["per_class"],
            f"{report['model_name']} per-class reliability",
        )
        report["artifacts"] = {
            "reliability_diagram": project_relative(reliability_path),
            "confidence_calibration_plot": project_relative(confidence_path),
            "per_class_calibration_plot": project_relative(class_calibration_path),
        }
        outputs[f"{model_key}_reliability_svg"] = reliability_path
        outputs[f"{model_key}_confidence_svg"] = confidence_path
        outputs[f"{model_key}_per_class_calibration_svg"] = class_calibration_path
    write_json(baseline_report_path, baseline_report)
    write_json(geo_report_path, geo_report)
    comparison["models"]["baseline_cnn"] = baseline_report
    comparison["models"]["geoconceptnet"] = geo_report
    write_json(comparison_path, comparison)

    if not args.skip_database_registration:
        split_id = register_new_evaluation(
            database_path,
            args.run_id,
            args.baseline_run_id,
            geo_report,
            baseline_report_path,
            outputs,
            checkpoint,
            manifest_sha256,
            split_metadata_sha256,
            sha256_file(model_config_path),
        )
        if split_id != selected_split_id:
            raise RuntimeError("Database split registration changed after preflight")
        print(f"registered additive run {args.run_id} (status=unverified)")
    print(json.dumps({
        "run_id": args.run_id,
        "status": geo_provenance["evaluation_status"],
        "output_dir": project_relative(output_dir),
        "overall_metrics": geo_analysis["overall_metrics"],
        "component_count": geo_analysis["geographic_reliability"]["component_count"],
        "mismatches": geo_provenance["mismatches"],
    }, indent=2))


def count_trainable_parameters_from_config(checkpoint: dict[str, Any]) -> int:
    from geoconcept_xai.models.geoconceptnet import (
        GeoConceptNet,
        GeoConceptNetConfig,
    )

    config = GeoConceptNetConfig.from_dict(checkpoint["model_config"])
    return count_trainable_parameters(GeoConceptNet(config))


if __name__ == "__main__":
    main()

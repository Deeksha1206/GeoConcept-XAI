"""Reproducible CPU training and evaluation for the conventional CNN baseline."""

from __future__ import annotations

import csv
import ctypes
import hashlib
import json
import math
import os
import platform
import random
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    precision_recall_fscore_support,
)

PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
if str(PROJECT_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "src"))

from geoconcept_xai.models.baseline_cnn import (  # noqa: E402
    EuroSATCNNBaseline,
    count_trainable_parameters,
    load_baseline_checkpoint,
)
from scripts import preprocess_eurosat  # noqa: E402


DEFAULT_CONFIG_PATH = PROJECT_ROOT / "configs" / "baseline_cnn.json"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "reports" / "baseline_cnn" / "run_seed_20261214"
HISTORY_FIELDS = (
    "epoch",
    "train_loss",
    "train_accuracy",
    "validation_loss",
    "validation_accuracy",
    "validation_macro_f1",
    "validation_balanced_accuracy",
    "epoch_seconds",
    "working_set_bytes",
    "peak_working_set_bytes",
    "learning_rate",
    "selected_as_best",
)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def set_reproducible_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True)


def process_memory_bytes() -> dict[str, int | str | None]:
    if os.name != "nt":
        return {
            "method": "Windows GetProcessMemoryInfo unavailable",
            "working_set_bytes": None,
            "peak_working_set_bytes": None,
        }

    from ctypes import wintypes

    class ProcessMemoryCountersEx(ctypes.Structure):
        _fields_ = [
            ("cb", wintypes.DWORD),
            ("PageFaultCount", wintypes.DWORD),
            ("PeakWorkingSetSize", ctypes.c_size_t),
            ("WorkingSetSize", ctypes.c_size_t),
            ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
            ("QuotaPagedPoolUsage", ctypes.c_size_t),
            ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
            ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
            ("PagefileUsage", ctypes.c_size_t),
            ("PeakPagefileUsage", ctypes.c_size_t),
            ("PrivateUsage", ctypes.c_size_t),
        ]

    psapi = ctypes.WinDLL("psapi.dll", use_last_error=True)
    kernel32 = ctypes.WinDLL("kernel32.dll", use_last_error=True)
    get_process = kernel32.GetCurrentProcess
    get_process.restype = wintypes.HANDLE
    get_memory = psapi.GetProcessMemoryInfo
    get_memory.argtypes = [
        wintypes.HANDLE,
        ctypes.POINTER(ProcessMemoryCountersEx),
        wintypes.DWORD,
    ]
    get_memory.restype = wintypes.BOOL
    counters = ProcessMemoryCountersEx()
    counters.cb = ctypes.sizeof(counters)
    if not get_memory(get_process(), ctypes.byref(counters), counters.cb):
        raise ctypes.WinError(ctypes.get_last_error())
    return {
        "method": "Windows GetProcessMemoryInfo",
        "working_set_bytes": int(counters.WorkingSetSize),
        "peak_working_set_bytes": int(counters.PeakWorkingSetSize),
    }


def classification_metrics(
    targets: list[int],
    predictions: list[int],
    class_names: list[str],
) -> dict[str, Any]:
    labels = list(range(len(class_names)))
    precision, recall, f1, support = precision_recall_fscore_support(
        targets,
        predictions,
        labels=labels,
        average=None,
        zero_division=0,
    )
    return {
        "accuracy": float(accuracy_score(targets, predictions)),
        "macro_f1": float(np.mean(f1)),
        "balanced_accuracy": float(balanced_accuracy_score(targets, predictions)),
        "per_class": {
            class_name: {
                "precision": float(precision[index]),
                "recall": float(recall[index]),
                "f1": float(f1[index]),
                "support": int(support[index]),
            }
            for index, class_name in enumerate(class_names)
        },
        "confusion_matrix": confusion_matrix(
            targets, predictions, labels=labels
        ).tolist(),
    }


def class_index_mapping(class_names: list[str]) -> dict[str, int]:
    if class_names != list(preprocess_eurosat.EXPECTED_CLASSES):
        raise RuntimeError("Class order must match the preprocessing label contract")
    return {class_name: index for index, class_name in enumerate(class_names)}


def _validate_contract(
    config: dict[str, Any],
    preprocessing_config: dict[str, Any],
    rows: list[dict[str, str]],
    manifest_sha256: str,
    split_metadata_sha256: str,
) -> list[str]:
    classes = preprocessing_config["input"]["label_encoding"][
        "classes_in_index_order"
    ]
    class_index_mapping(classes)
    if preprocessing_config["input"]["channel_count"] != 13:
        raise RuntimeError("Preprocessing config does not describe 13 input bands")
    if preprocessing_config["input"]["channel_order"] != list(
        preprocess_eurosat.BAND_ORDER
    ):
        raise RuntimeError("Preprocessing channel order does not match the loader")
    if preprocessing_config["dataset"]["manifest_sha256"] != manifest_sha256:
        raise RuntimeError("Normalization parameters reference a different manifest")
    if (
        preprocessing_config["dataset"]["split_metadata_sha256"]
        != split_metadata_sha256
    ):
        raise RuntimeError("Normalization parameters reference different split metadata")
    if (
        preprocessing_config["provenance"]["preprocessing_script_sha256"]
        != sha256_file(Path(preprocess_eurosat.__file__).resolve())
    ):
        raise RuntimeError("Preprocessing code changed since normalization was fit")
    if config["model"]["input_channels"] != 13:
        raise RuntimeError("CNN config must use all 13 input channels")
    if config["model"]["num_classes"] != len(classes):
        raise RuntimeError("CNN output count differs from preprocessing label mapping")
    observed_labels = {row["class_label"] for row in rows}
    if observed_labels != set(classes):
        raise RuntimeError("Manifest labels differ from preprocessing class mapping")
    return classes


def _write_json(path: Path, value: dict[str, Any]) -> None:
    text = json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n"
    with tempfile.NamedTemporaryFile(
        mode="w",
        encoding="utf-8",
        newline="\n",
        dir=path.parent,
        prefix=path.name + ".",
        suffix=".tmp",
        delete=False,
    ) as stream:
        temporary_path = Path(stream.name)
        stream.write(text)
    try:
        os.replace(temporary_path, path)
    finally:
        if temporary_path.exists():
            temporary_path.unlink()


def _save_checkpoint(path: Path, checkpoint: dict[str, Any]) -> None:
    with tempfile.NamedTemporaryFile(
        mode="wb",
        dir=path.parent,
        prefix=path.name + ".",
        suffix=".tmp",
        delete=False,
    ) as stream:
        temporary_path = Path(stream.name)
    try:
        torch.save(checkpoint, temporary_path)
        os.replace(temporary_path, path)
    finally:
        if temporary_path.exists():
            temporary_path.unlink()


def _run_epoch(
    model: EuroSATCNNBaseline,
    rows: list[dict[str, str]],
    split_name: str,
    preprocessing_config: dict[str, Any],
    class_names: list[str],
    batch_size: int,
    *,
    training: bool,
    optimizer: torch.optim.Optimizer | None = None,
    shuffle_seed: int | None = None,
) -> dict[str, Any]:
    if training and optimizer is None:
        raise ValueError("An optimizer is required for a training epoch")
    selected_rows = [row for row in rows if row["split_name"] == split_name]
    if training and shuffle_seed is not None:
        order = np.random.default_rng(shuffle_seed).permutation(len(selected_rows))
        selected_rows = [selected_rows[index] for index in order]

    model.train(training)
    criterion = torch.nn.CrossEntropyLoss()
    targets: list[int] = []
    predictions: list[int] = []
    total_loss = 0.0
    sample_count = 0
    batches = preprocess_eurosat.iter_normalized_batches(
        selected_rows,
        split_name,
        preprocessing_config,
        batch_size=batch_size,
    )
    context = torch.enable_grad() if training else torch.inference_mode()
    with context:
        for images_array, labels_array, _paths in batches:
            images = torch.from_numpy(images_array)
            labels = torch.from_numpy(labels_array)
            if training:
                optimizer.zero_grad(set_to_none=True)
            logits = model(images)
            loss = criterion(logits, labels)
            if training:
                loss.backward()
                optimizer.step()

            batch_count = labels.shape[0]
            total_loss += float(loss.detach()) * batch_count
            sample_count += batch_count
            predictions.extend(logits.argmax(dim=1).cpu().tolist())
            targets.extend(labels.cpu().tolist())

    if sample_count != len(selected_rows):
        raise RuntimeError(
            f"{split_name} loader yielded {sample_count} samples, expected "
            f"{len(selected_rows)}"
        )
    metrics = classification_metrics(targets, predictions, class_names)
    return {
        "loss": total_loss / sample_count,
        "sample_count": sample_count,
        **metrics,
    }


def _write_history(path: Path, history: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=HISTORY_FIELDS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(history)


def run_training(
    config_path: Path = DEFAULT_CONFIG_PATH,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
) -> dict[str, Any]:
    config = json.loads(config_path.read_text(encoding="utf-8"))
    if config["device"] != "cpu":
        raise RuntimeError("This approved run is configured for CPU only")
    if not config["deterministic_algorithms"]:
        raise RuntimeError("Deterministic algorithms must remain enabled")
    torch.set_num_threads(int(config["cpu_threads"]))
    torch.set_num_interop_threads(1)
    set_reproducible_seed(int(config["seed"]))

    rows, _split_metadata, manifest_sha256, split_metadata_sha256 = (
        preprocess_eurosat.load_verified_manifest()
    )
    normalization_path = preprocess_eurosat.OUTPUT_PATH
    preprocessing_config = json.loads(
        normalization_path.read_text(encoding="utf-8")
    )
    class_names = _validate_contract(
        config,
        preprocessing_config,
        rows,
        manifest_sha256,
        split_metadata_sha256,
    )
    train_count = sum(row["split_name"] == "train" for row in rows)
    validation_count = sum(row["split_name"] == "validation" for row in rows)
    if train_count == 0 or validation_count == 0:
        raise RuntimeError("Training and validation splits must be non-empty")
    if output_dir.exists():
        raise FileExistsError(
            f"Refusing to overwrite existing baseline output directory: {output_dir}"
        )
    output_dir.mkdir(parents=True)

    model_config = {
        "input_channels": config["model"]["input_channels"],
        "num_classes": config["model"]["num_classes"],
        "channels": tuple(config["model"]["channels"]),
        "dropout": config["model"]["dropout"],
    }
    model = EuroSATCNNBaseline(**model_config)
    parameter_count = count_trainable_parameters(model)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(config["training"]["learning_rate"]),
        weight_decay=float(config["training"]["weight_decay"]),
    )
    run_config = {
        "training_config": config,
        "model_config": model.model_config(),
        "trainable_parameter_count": parameter_count,
        "class_mapping": class_index_mapping(class_names),
        "data_provenance": {
            "dataset": preprocessing_config["dataset"]["name"],
            "source": preprocessing_config["dataset"]["source"],
            "version": preprocessing_config["dataset"]["version"],
            "archive_md5": preprocessing_config["dataset"]["archive_md5"],
            "split_designation": preprocessing_config["dataset"]["split_designation"],
            "manifest_sha256": manifest_sha256,
            "split_metadata_sha256": split_metadata_sha256,
            "normalization_config_sha256": sha256_file(normalization_path),
            "normalization_fit_split": preprocessing_config["normalization"][
                "fit_split"
            ],
            "split_counts": preprocessing_config["dataset"]["split_counts"],
            "per_class_counts": preprocessing_config["dataset"]["per_class_counts"],
        },
        "environment": {
            "python": sys.version.split()[0],
            "torch": torch.__version__,
            "numpy": np.__version__,
            "scikit_learn": __import__("sklearn").__version__,
            "platform": platform.platform(),
            "processor": platform.processor(),
            "logical_cpu_count": os.cpu_count(),
            "torch_cpu_threads": torch.get_num_threads(),
            "cuda_available": torch.cuda.is_available(),
        },
        "code_sha256": {
            "training_module": sha256_file(Path(__file__).resolve()),
            "model_module": sha256_file(
                PROJECT_ROOT
                / "src"
                / "geoconcept_xai"
                / "models"
                / "baseline_cnn.py"
            ),
            "training_script": sha256_file(
                PROJECT_ROOT / "scripts" / "train_baseline.py"
            ),
        },
        "protocol": {
            "model_selection": "highest validation macro-F1; lower validation loss breaks ties within min_delta",
            "test_evaluation": "Only after training/early stopping, by reloading the best-validation checkpoint exactly once.",
        },
    }
    _write_json(output_dir / "run_config.json", run_config)

    best_checkpoint_path = output_dir / "best_checkpoint.pt"
    history_path = output_dir / "training_history.csv"
    history: list[dict[str, Any]] = []
    best_macro_f1 = -1.0
    best_validation_loss = math.inf
    best_epoch = 0
    epochs_without_improvement = 0
    training_started = time.perf_counter()
    max_epochs = int(config["training"]["max_epochs"])
    patience = int(config["training"]["early_stopping_patience"])
    min_delta = float(config["training"]["early_stopping_min_delta"])
    batch_size = int(config["training"]["batch_size"])

    for epoch in range(1, max_epochs + 1):
        epoch_started = time.perf_counter()
        train_result = _run_epoch(
            model,
            rows,
            "train",
            preprocessing_config,
            class_names,
            batch_size,
            training=True,
            optimizer=optimizer,
            shuffle_seed=int(config["seed"]) + epoch,
        )
        validation_result = _run_epoch(
            model,
            rows,
            "validation",
            preprocessing_config,
            class_names,
            batch_size,
            training=False,
        )
        val_macro_f1 = validation_result["macro_f1"]
        val_loss = validation_result["loss"]
        improved = val_macro_f1 > best_macro_f1 + min_delta or (
            abs(val_macro_f1 - best_macro_f1) <= min_delta
            and val_loss < best_validation_loss
        )
        if improved:
            best_macro_f1 = val_macro_f1
            best_validation_loss = val_loss
            best_epoch = epoch
            epochs_without_improvement = 0
            checkpoint = {
                "model_name": "EuroSATCNNBaseline",
                "model_config": model.model_config(),
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "epoch": epoch,
                "best_validation_macro_f1": best_macro_f1,
                "best_validation_loss": best_validation_loss,
                "class_names": class_names,
                "manifest_sha256": manifest_sha256,
                "normalization_config_sha256": sha256_file(normalization_path),
                "training_config": config,
            }
            _save_checkpoint(best_checkpoint_path, checkpoint)
        else:
            epochs_without_improvement += 1

        memory = process_memory_bytes()
        epoch_record = {
            "epoch": epoch,
            "train_loss": train_result["loss"],
            "train_accuracy": train_result["accuracy"],
            "validation_loss": validation_result["loss"],
            "validation_accuracy": validation_result["accuracy"],
            "validation_macro_f1": val_macro_f1,
            "validation_balanced_accuracy": validation_result["balanced_accuracy"],
            "epoch_seconds": time.perf_counter() - epoch_started,
            "working_set_bytes": memory["working_set_bytes"],
            "peak_working_set_bytes": memory["peak_working_set_bytes"],
            "learning_rate": optimizer.param_groups[0]["lr"],
            "selected_as_best": improved,
        }
        history.append(epoch_record)
        _write_history(history_path, history)
        print(
            f"epoch={epoch:02d} train_loss={train_result['loss']:.4f} "
            f"val_macro_f1={val_macro_f1:.4f} val_loss={val_loss:.4f} "
            f"seconds={epoch_record['epoch_seconds']:.1f} "
            f"best_epoch={best_epoch}",
            flush=True,
        )
        if epochs_without_improvement >= patience:
            break

    if not best_checkpoint_path.is_file():
        raise RuntimeError("Training ended without a best-validation checkpoint")
    training_validation_wall_seconds = time.perf_counter() - training_started
    model, checkpoint = load_baseline_checkpoint(best_checkpoint_path)
    if checkpoint["manifest_sha256"] != manifest_sha256:
        raise RuntimeError("Best checkpoint references a different split manifest")
    if checkpoint["class_names"] != class_names:
        raise RuntimeError("Best checkpoint class order differs from preprocessing")

    test_result = _run_epoch(
        model,
        rows,
        "test",
        preprocessing_config,
        class_names,
        batch_size,
        training=False,
    )
    evaluation = {
        "dataset_split": "test",
        "test_evaluation_after_best_validation_checkpoint": True,
        "test_evaluated_once": True,
        "best_checkpoint": {
            "path": best_checkpoint_path.name,
            "epoch": checkpoint["epoch"],
            "validation_macro_f1": checkpoint["best_validation_macro_f1"],
            "validation_loss": checkpoint["best_validation_loss"],
        },
        "test_sample_count": test_result["sample_count"],
        "accuracy": test_result["accuracy"],
        "macro_f1": test_result["macro_f1"],
        "balanced_accuracy": test_result["balanced_accuracy"],
        "per_class": test_result["per_class"],
        "confusion_matrix": {
            "class_order": class_names,
            "rows_true_columns_predicted": test_result["confusion_matrix"],
        },
        "profile": {
            "training_epochs_completed": len(history),
            "best_epoch": best_epoch,
            "training_validation_wall_seconds": training_validation_wall_seconds,
            "mean_epoch_seconds": float(
                np.mean([record["epoch_seconds"] for record in history])
            ),
            "model_trainable_parameters": parameter_count,
            "memory_method": process_memory_bytes()["method"],
            "peak_working_set_bytes": max(
                record["peak_working_set_bytes"] or 0 for record in history
            ),
        },
        "limitations": [
            "Evaluation is on the approved spatially_separated_sample_level split; it is not source-scene-independent or a contiguous unseen-region holdout.",
            "The CNN is a conventional baseline; it does not implement GeoConceptNet, concept discovery, explanations, or counterfactuals.",
            "Deterministic settings and fixed seeds support repeatability on the recorded software/hardware stack; bitwise identity across different platforms is not guaranteed.",
        ],
    }
    _write_json(output_dir / "evaluation.json", evaluation)
    run_config["training_summary"] = {
        "epochs_completed": len(history),
        "best_epoch": best_epoch,
        "best_validation_macro_f1": checkpoint["best_validation_macro_f1"],
        "best_validation_loss": checkpoint["best_validation_loss"],
    }
    _write_json(output_dir / "run_config.json", run_config)
    print(
        f"test_accuracy={evaluation['accuracy']:.4f} "
        f"test_macro_f1={evaluation['macro_f1']:.4f} "
        f"test_balanced_accuracy={evaluation['balanced_accuracy']:.4f}",
        flush=True,
    )
    return evaluation

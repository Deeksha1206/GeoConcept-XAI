from __future__ import annotations

import csv
import hashlib
import json
import os
import random
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from sklearn.metrics import accuracy_score, balanced_accuracy_score, classification_report, confusion_matrix, f1_score
from torch import nn

from scripts import preprocess_eurosat
from geoconcept_xai.models.geoconceptnet import GeoConceptNet, GeoConceptNetConfig, count_trainable_parameters


PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "configs" / "geoconceptnet_training.json"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "reports" / "geoconceptnet" / "run_seed_20261214"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True)


def atomic_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def save_checkpoint(path: Path, model: GeoConceptNet, optimizer: torch.optim.Optimizer,
                    epoch: int, validation: dict[str, Any], metadata: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="wb", dir=path.parent, suffix=".tmp", delete=False) as stream:
        temporary = Path(stream.name)
    try:
        torch.save({
            "model_name": "GeoConceptNet",
            "model_config": model.model_config(),
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "epoch": epoch,
            "validation": validation,
            "metadata": metadata,
        }, temporary)
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()



def run_batches(model: GeoConceptNet, rows: list[dict[str, str]], split: str,
                norm: dict[str, Any], batch_size: int, optimizer=None) -> dict[str, Any]:
    training = optimizer is not None
    model.train(training)
    criterion = nn.CrossEntropyLoss()
    total_loss = 0.0
    total = 0
    targets_all: list[int] = []
    predictions_all: list[int] = []

    selected_rows = [row for row in rows if row["split_name"] == split]
    total_batches = (len(selected_rows) + batch_size - 1) // batch_size
    started = time.perf_counter()
    last_report = started

    context = torch.enable_grad() if training else torch.no_grad()
    with context:
        for batch_index, (images_np, labels_np, _paths) in enumerate(
            preprocess_eurosat.iter_normalized_batches(
                rows, split, norm, batch_size=batch_size
            ), start=1
        ):
            images = torch.from_numpy(images_np)
            labels = torch.from_numpy(labels_np)

            if training:
                optimizer.zero_grad(set_to_none=True)

            output = model(images)
            loss = criterion(output.logits, labels)

            if training:
                loss.backward()
                optimizer.step()

            count = int(labels.shape[0])
            total_loss += float(loss.detach()) * count
            total += count
            predictions = output.logits.detach().argmax(dim=1)
            targets_all.extend(labels.tolist())
            predictions_all.extend(predictions.tolist())

            if batch_index % 100 == 0 or batch_index == total_batches:
                now = time.perf_counter()
                elapsed = now - started
                interval = now - last_report
                rate = (batch_index * batch_size) / elapsed
                print(
                    f"[{split}] batch {batch_index}/{total_batches} "
                    f"| samples {total}/{len(selected_rows)} "
                    f"| elapsed {elapsed / 60:.1f} min "
                    f"| throughput {rate:.2f} samples/sec "
                    f"| last 100 batches {interval / 60:.1f} min",
                    flush=True,
                )
                last_report = now

    if total == 0:
        raise RuntimeError(f"No samples found for {split}")

    return {
        "loss": total_loss / total,
        "accuracy": float(accuracy_score(targets_all, predictions_all)),
        "macro_f1": float(f1_score(
            targets_all, predictions_all, average="macro", zero_division=0
        )),
        "balanced_accuracy": float(balanced_accuracy_score(
            targets_all, predictions_all
        )),
        "targets": targets_all,
        "predictions": predictions_all,
        "samples": total,
    }



def run_training(config_path: Path = DEFAULT_CONFIG_PATH,
                 output_dir: Path = DEFAULT_OUTPUT_DIR) -> None:
    config_path = config_path.resolve()
    output_dir = output_dir.resolve()
    if output_dir.exists():
        raise FileExistsError(f"Output directory already exists; refusing to overwrite: {output_dir}")

    config = json.loads(config_path.read_text(encoding="utf-8-sig"))
    training = config["training"]
    if config["device"] != "cpu" or not config["deterministic_algorithms"]:
        raise ValueError("This experiment is configured for deterministic CPU training only")
    if training["optimizer"] != "AdamW" or training["loss"] != "CrossEntropyLoss":
        raise ValueError("Unsupported optimizer or loss in experiment configuration")

    set_seed(int(config["seed"]))
    torch.set_num_threads(int(config["cpu_threads"]))

    model_config_path = (PROJECT_ROOT / config["model_config_path"]).resolve()
    model_document = json.loads(model_config_path.read_text(encoding="utf-8-sig"))
    architecture = GeoConceptNetConfig.from_dict(model_document["architecture"])

    rows, split_metadata, manifest_hash, split_metadata_hash = preprocess_eurosat.load_verified_manifest()
    norm_path = preprocess_eurosat.OUTPUT_PATH
    if not norm_path.is_file():
        raise FileNotFoundError(f"Train-only normalization file missing: {norm_path}")
    norm = json.loads(norm_path.read_text(encoding="utf-8-sig"))

    if norm.get("dataset", {}).get("manifest_sha256") != manifest_hash:
        raise ValueError("Normalization statistics do not match the verified split manifest")
    if norm.get("normalization", {}).get("fit_split") != "train":
        raise ValueError("Normalization statistics were not fitted on the training split")
    if len(norm["normalization"]["fit_statistics"]) != 13:
        raise ValueError("Expected normalization statistics for all 13 bands")
    if architecture.input_channels != 13 or architecture.num_classes != 10:
        raise ValueError("Model architecture does not match EuroSAT-MS input/classes")

    classes = list(preprocess_eurosat.EXPECTED_CLASSES)
    train_rows = [row for row in rows if row["split_name"] == "train"]
    val_rows = [row for row in rows if row["split_name"] == "validation"]
    test_rows = [row for row in rows if row["split_name"] == "test"]
    if not train_rows or not val_rows or not test_rows:
        raise ValueError("Train, validation, and test splits must all be non-empty")

    model = GeoConceptNet(architecture)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(training["learning_rate"]),
        weight_decay=float(training["weight_decay"]),
    )
    checkpoint_path = output_dir / "best_checkpoint.pt"
    metadata = {
        "experiment_name": config["experiment_name"],
        "seed": config["seed"],
        "manifest_sha256": manifest_hash,
        "split_metadata_sha256": split_metadata_hash,
        "normalization_sha256": sha256_file(norm_path),
        "model_config_sha256": sha256_file(model_config_path),
        "split_designation": norm["dataset"]["split_designation"],
        "geographic_split_caveat": "Spatially separated at sample level; not source-scene-independent or a contiguous unseen-region holdout.",
        "class_names": classes,
        "parameter_count": count_trainable_parameters(model),
    }

    output_dir.mkdir(parents=True)
    atomic_json(output_dir / "run_config.json", {
        "experiment": config,
        "model": model.model_config(),
        "metadata": metadata,
        "training_protocol": "Validation macro-F1 checkpoint selection; test evaluated once after selection.",
    })

    history = []
    best_f1 = -1.0
    best_loss = float("inf")
    best_epoch = 0
    stale_epochs = 0
    started = time.time()

    for epoch in range(1, int(training["max_epochs"]) + 1):
        epoch_start = time.time()
        order = np.random.default_rng(int(config["seed"]) + epoch).permutation(len(train_rows))
        shuffled_rows = [train_rows[int(i)] for i in order]

        train_metrics = run_batches(
            model, shuffled_rows, "train", norm, int(training["batch_size"]), optimizer
        )
        val_metrics = run_batches(
            model, val_rows, "validation", norm, int(training["batch_size"])
        )
        record = {
            "epoch": epoch,
            "train_loss": train_metrics["loss"],
            "train_accuracy": train_metrics["accuracy"],
            "train_macro_f1": train_metrics["macro_f1"],
            "validation_loss": val_metrics["loss"],
            "validation_accuracy": val_metrics["accuracy"],
            "validation_macro_f1": val_metrics["macro_f1"],
            "epoch_seconds": time.time() - epoch_start,
        }
        history.append(record)
        print(
            f"Epoch {epoch:02d}: train loss={record['train_loss']:.4f}, "
            f"train F1={record['train_macro_f1']:.4f}, "
            f"val loss={record['validation_loss']:.4f}, "
            f"val macro-F1={record['validation_macro_f1']:.4f}, "
            f"time={record['epoch_seconds']:.1f}s",
            flush=True,
        )

        improved = val_metrics["macro_f1"] > best_f1 + float(training["early_stopping_min_delta"])
        tied_better_loss = (
            best_f1 >= 0
            and abs(val_metrics["macro_f1"] - best_f1) <= float(training["early_stopping_min_delta"])
            and val_metrics["loss"] < best_loss
        )
        if improved or tied_better_loss:
            best_f1 = val_metrics["macro_f1"]
            best_loss = val_metrics["loss"]
            best_epoch = epoch
            stale_epochs = 0
            save_checkpoint(checkpoint_path, model, optimizer, epoch, {
                "loss": best_loss, "macro_f1": best_f1,
                "accuracy": val_metrics["accuracy"],
            }, metadata)
        else:
            stale_epochs += 1

        with (output_dir / "training_history.csv").open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(history[0]))
            writer.writeheader()
            writer.writerows(history)

        if stale_epochs >= int(training["early_stopping_patience"]):
            print("Early stopping triggered.", flush=True)
            break

    if not checkpoint_path.is_file():
        raise RuntimeError("Training ended without a selected validation checkpoint")

    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    model.eval()

    # The test set is evaluated exactly once, after validation-based selection.
    test_metrics = run_batches(model, test_rows, "test", norm, int(training["batch_size"]))
    report = classification_report(
        test_metrics["targets"], test_metrics["predictions"],
        labels=list(range(len(classes))), target_names=classes,
        output_dict=True, zero_division=0,
    )
    evaluation = {
        "experiment_name": config["experiment_name"],
        "best_epoch": best_epoch,
        "test_samples": test_metrics["samples"],
        "test_loss": test_metrics["loss"],
        "accuracy": test_metrics["accuracy"],
        "macro_f1": test_metrics["macro_f1"],
        "balanced_accuracy": test_metrics["balanced_accuracy"],
        "confusion_matrix": confusion_matrix(
            test_metrics["targets"], test_metrics["predictions"],
            labels=list(range(len(classes))),
        ).tolist(),
        "classification_report": report,
        "total_training_seconds": time.time() - started,
        "geographic_split_caveat": metadata["geographic_split_caveat"],
    }
    atomic_json(output_dir / "evaluation.json", evaluation)
    print(json.dumps({
        "best_epoch": best_epoch,
        "test_accuracy": evaluation["accuracy"],
        "test_macro_f1": evaluation["macro_f1"],
        "test_balanced_accuracy": evaluation["balanced_accuracy"],
        "output_dir": str(output_dir),
    }, indent=2), flush=True)

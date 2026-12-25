"""Deterministic CPU feature extraction for GeoConceptNet concept discovery."""

from __future__ import annotations

import csv
import hashlib
import json
import os
import shutil
import tempfile
import time
from pathlib import Path
from typing import Any, Iterator

import numpy as np
import torch

from geoconcept_xai.models.geoconceptnet import (
    GeoConceptNet,
)
from geoconcept_xai.concepts.integration import (
    ensure_output_parent,
    load_validated_checkpoint,
)
from scripts import preprocess_eurosat


REPRESENTATION_DIMENSIONS = {
    "fused": 64,
    "spectral_embeddings": 64,
    "aligned_spatial_tokens": 64,
    "spatial_features": 96,
    "spectral_features": 208,
    "transformer_features": 64,
    "band_attention": 13,
    "spatial_attention": 1,
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def checkpoint_identity(checkpoint_path: Path) -> dict[str, str]:
    path = checkpoint_path.resolve()
    if not path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {path}")
    return {
        "path": str(path),
        "sha256": sha256_file(path),
        "name": path.name,
    }


def load_trained_geoconceptnet(
    checkpoint_path: Path,
    model_config_path: Path,
    *,
    manifest_sha256: str,
    split_metadata_sha256: str,
    normalization_sha256: str,
) -> tuple[GeoConceptNet, dict[str, Any], dict[str, str]]:
    checkpoint_path = checkpoint_path.resolve()
    model_config_path = model_config_path.resolve()
    model, checkpoint, validation = load_validated_checkpoint(
        checkpoint_path,
        model_config_path,
        require_training_metadata=True,
    )
    expected_hashes = {
        "manifest_sha256": manifest_sha256,
        "split_metadata_sha256": split_metadata_sha256,
        "normalization_sha256": normalization_sha256,
    }
    for key, expected in expected_hashes.items():
        if validation[key] != expected:
            raise RuntimeError(
                f"Feature extraction provenance changed for {key}: "
                f"expected {expected}, got {validation[key]}"
            )

    model.cpu()
    model.eval()
    identity = checkpoint_identity(checkpoint_path)
    if identity["sha256"] != validation["checkpoint"]["sha256"]:
        raise RuntimeError("Checkpoint changed during strict validation")
    return model, checkpoint, identity


def extract_representations(
    model: GeoConceptNet,
    inputs: torch.Tensor,
) -> dict[str, np.ndarray]:
    if inputs.ndim != 4 or tuple(inputs.shape[1:]) != (13, 64, 64):
        raise ValueError(
            f"Expected input shape (N, 13, 64, 64), got {tuple(inputs.shape)}"
        )
    if inputs.dtype != torch.float32:
        raise ValueError(f"Expected float32 input, got {inputs.dtype}")

    model.eval()
    with torch.inference_mode():
        output = model(inputs.cpu(), return_features=True)
    features = output.features
    if features is None:
        raise RuntimeError("GeoConceptNet did not return intermediate features")

    representations = {
        "fused": features["fused_tokens"].mean(dim=1).cpu().numpy().astype(np.float32),
        "spectral_embeddings": features["spectral_embeddings"].mean(dim=1).cpu().numpy().astype(np.float32),
        "aligned_spatial_tokens": features["aligned_spatial_tokens"].mean(dim=1).cpu().numpy().astype(np.float32),
        "spatial_features": features["spatial_features"].mean(dim=(-2, -1)).cpu().numpy().astype(np.float32),
        "spectral_features": features["spectral_features"].mean(dim=(-2, -1)).reshape(inputs.shape[0], -1).cpu().numpy().astype(np.float32),
        "transformer_features": features["spatial_tokens"].mean(dim=1).cpu().numpy().astype(np.float32),
        "band_attention": features["band_attention"].mean(dim=(-2, -1)).cpu().numpy().astype(np.float32),
        "spatial_attention": features["spatial_attention"].mean(dim=(-2, -1)).cpu().numpy().astype(np.float32),
    }

    for name, values in representations.items():
        expected = (inputs.shape[0], REPRESENTATION_DIMENSIONS[name])
        if values.shape != expected:
            raise RuntimeError(
                f"Unexpected {name} shape {values.shape}; expected {expected}"
            )
        if not np.isfinite(values).all():
            raise RuntimeError(f"Non-finite values found in {name}")
    return representations


def iter_split_rows(
    rows: list[dict[str, str]],
    split_name: str,
) -> Iterator[dict[str, str]]:
    for row in rows:
        if row["split_name"] == split_name:
            yield row


def index_manifest_rows(
    rows: list[dict[str, str]],
) -> dict[str, list[dict[str, str]]]:
    """Build one split index and reject duplicate or ambiguous manifest entries."""
    if not rows:
        raise ValueError("Manifest rows must not be empty")
    indexed: dict[str, list[dict[str, str]]] = {
        "train": [],
        "validation": [],
        "test": [],
    }
    seen_paths: set[str] = set()
    seen_components: dict[str, str] = {}
    for row_index, row in enumerate(rows):
        split_name = row.get("split_name")
        relative_path = row.get("relative_tiff_path")
        component_id = row.get("component_id")
        if split_name not in indexed:
            raise ValueError(
                f"Manifest row {row_index} has unexpected split: {split_name}"
            )
        if not relative_path:
            raise ValueError(f"Manifest row {row_index} is missing relative_tiff_path")
        if relative_path in seen_paths:
            raise RuntimeError(f"Duplicate manifest relative_tiff_path: {relative_path}")
        seen_paths.add(relative_path)
        if not component_id:
            raise ValueError(f"Manifest row {row_index} is missing component_id")
        prior_split = seen_components.get(component_id)
        if prior_split is not None and prior_split != split_name:
            raise RuntimeError(
                f"Manifest component {component_id} is divided across splits"
            )
        seen_components[component_id] = split_name
        indexed[split_name].append(row)
    missing = [name for name, split_rows in indexed.items() if not split_rows]
    if missing:
        raise RuntimeError(
            "Manifest is missing split entries: " + ", ".join(missing)
        )
    return indexed


def run_feature_extraction(
    *,
    checkpoint_path: Path,
    model_config_path: Path,
    output_dir: Path,
    batch_size: int = 8,
    cpu_threads: int = 4,
    seed: int = 20261214,
    splits: tuple[str, ...] = ("train", "validation", "test"),
) -> dict[str, Any]:
    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    if cpu_threads < 1:
        raise ValueError("cpu_threads must be positive")
    if tuple(splits) != ("train", "validation", "test"):
        raise ValueError("splits must be the ordered train, validation, test partitions")

    project_root = preprocess_eurosat.PROJECT_ROOT
    output_dir = ensure_output_parent(output_dir)
    if output_dir.exists():
        raise FileExistsError(f"Refusing to overwrite output directory: {output_dir}")
    output_dir.parent.mkdir(parents=True, exist_ok=True)

    torch.manual_seed(seed)
    torch.set_num_threads(cpu_threads)
    torch.use_deterministic_algorithms(True)

    rows, split_metadata, manifest_sha256, split_metadata_sha256 = (
        preprocess_eurosat.load_verified_manifest(project_root)
    )
    rows_by_split = index_manifest_rows(rows)
    normalization_path = preprocess_eurosat.OUTPUT_PATH
    if not normalization_path.is_file():
        raise FileNotFoundError(
            f"Train-only normalization file missing: {normalization_path}"
        )
    normalization = json.loads(normalization_path.read_text(encoding="utf-8-sig"))
    normalization_sha256 = sha256_file(normalization_path)

    model, checkpoint, identity = load_trained_geoconceptnet(
        checkpoint_path,
        model_config_path,
        manifest_sha256=manifest_sha256,
        split_metadata_sha256=split_metadata_sha256,
        normalization_sha256=normalization_sha256,
    )

    temporary = Path(
        tempfile.mkdtemp(prefix=f".{output_dir.name}.", dir=output_dir.parent)
    )
    started = time.perf_counter()
    report: dict[str, Any] = {
        "experiment_name": "geoconceptnet_feature_extraction",
        "synthetic_output": False,
        "seed": seed,
        "device": "cpu",
        "cpu_threads": cpu_threads,
        "batch_size": batch_size,
        "checkpoint": identity,
        "checkpoint_epoch": checkpoint.get("epoch"),
        "checkpoint_validation": checkpoint.get("validation"),
        "model_config": model.model_config(),
        "model_config_sha256": sha256_file(model_config_path.resolve()),
        "manifest_sha256": manifest_sha256,
        "split_metadata_sha256": split_metadata_sha256,
        "normalization_sha256": normalization_sha256,
        "preprocessing_version": normalization.get("preprocessing_version"),
        "normalization_fit_split": normalization.get("normalization", {}).get(
            "fit_split"
        ),
        "representations": {
            name: {"shape": [dimension], "dtype": "float32"}
            for name, dimension in REPRESENTATION_DIMENSIONS.items()
        },
        "splits": {},
    }

    try:
        split_counts: dict[str, int] = {}
        for split_name in splits:
            selected_rows = rows_by_split[split_name]
            if not selected_rows:
                raise RuntimeError(f"No manifest rows found for split {split_name}")
            split_counts[split_name] = len(selected_rows)

            memmaps: dict[str, np.memmap] = {}
            split_dir = temporary / split_name
            split_dir.mkdir()
            for name, dimension in REPRESENTATION_DIMENSIONS.items():
                memmaps[name] = np.lib.format.open_memmap(
                    split_dir / f"{name}.npy",
                    mode="w+",
                    dtype=np.float32,
                    shape=(len(selected_rows), dimension),
                )

            offset = 0
            total_batches = (len(selected_rows) + batch_size - 1) // batch_size
            split_started = time.perf_counter()
            metadata_rows: list[dict[str, Any]] = []

            for batch_index, (images_np, labels_np, paths) in enumerate(
                preprocess_eurosat.iter_normalized_batches(
                    selected_rows,
                    split_name,
                    normalization,
                    batch_size=batch_size,
                ),
                start=1,
            ):
                images = torch.from_numpy(images_np)
                batch_representations = extract_representations(model, images)
                count = int(labels_np.shape[0])
                if count != len(paths):
                    raise RuntimeError("Feature batch, labels, and paths are misaligned")

                batch_rows = selected_rows[offset : offset + count]
                if [row["relative_tiff_path"] for row in batch_rows] != paths:
                    raise RuntimeError(
                        f"Manifest order differs from preprocessing order in split {split_name}"
                    )

                for name, values in batch_representations.items():
                    memmaps[name][offset : offset + count] = values
                for relative_index, (label, path) in enumerate(zip(labels_np.tolist(), paths)):
                    manifest_row = batch_rows[relative_index]
                    metadata_rows.append(
                        {
                            "feature_row_index": offset + relative_index,
                            "relative_tiff_path": path,
                            "class_label": manifest_row["class_label"],
                            "class_index": label,
                            "split_name": split_name,
                            "source_sha256": manifest_row["source_sha256"],
                            "component_id": manifest_row["component_id"],
                        }
                    )

                offset += count
                elapsed = time.perf_counter() - split_started
                throughput = offset / elapsed if elapsed > 0 else 0.0
                remaining = len(selected_rows) - offset
                eta = remaining / throughput if throughput > 0 else 0.0
                print(
                    f"[{split_name}] batch {batch_index}/{total_batches} "
                    f"| samples {offset}/{len(selected_rows)} "
                    f"| elapsed {elapsed:.1f}s "
                    f"| throughput {throughput:.2f} samples/s "
                    f"| ETA {eta:.1f}s",
                    flush=True,
                )

            if offset != len(selected_rows):
                raise RuntimeError(
                    f"Extracted {offset} rows for {split_name}, "
                    f"expected {len(selected_rows)}"
                )
            for memmap in memmaps.values():
                memmap.flush()

            metadata_path = split_dir / "sample_metadata.csv"
            fieldnames = list(metadata_rows[0])
            with metadata_path.open("w", newline="", encoding="utf-8") as stream:
                writer = csv.DictWriter(stream, fieldnames=fieldnames)
                writer.writeheader()
                writer.writerows(metadata_rows)

            report["splits"][split_name] = {
                "sample_count": offset,
                "metadata": "sample_metadata.csv",
                "representations": {
                    name: {
                        "file": f"{name}.npy",
                        "shape": [offset, dimension],
                        "dtype": "float32",
                    }
                    for name, dimension in REPRESENTATION_DIMENSIONS.items()
                },
            }

        report["artifact_sha256"] = {}
        for split_name in splits:
            for name in REPRESENTATION_DIMENSIONS:
                relative_path = f"{split_name}/{name}.npy"
                report["artifact_sha256"][relative_path] = sha256_file(
                    temporary / relative_path
                )
            relative_metadata_path = f"{split_name}/sample_metadata.csv"
            report["artifact_sha256"][relative_metadata_path] = sha256_file(
                temporary / relative_metadata_path
            )

        report["elapsed_seconds"] = time.perf_counter() - started
        report["split_counts"] = split_counts
        report["software"] = {
            "python": __import__("sys").version.split()[0],
            "numpy": np.__version__,
            "torch": torch.__version__,
        }
        with (temporary / "feature_metadata.json").open(
            "w", encoding="utf-8", newline="\n"
        ) as stream:
            json.dump(report, stream, indent=2, sort_keys=True, allow_nan=False)
            stream.write("\n")

        os.replace(temporary, output_dir)
    except Exception:
        if temporary.exists():
            shutil.rmtree(temporary)
        raise

    print(
        f"Feature extraction complete: {output_dir} "
        f"in {report['elapsed_seconds']:.1f}s",
        flush=True,
    )
    return report

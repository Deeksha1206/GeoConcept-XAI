"""Training-only scaling, PCA, and K-Means clustering for GeoConcept-XAI."""

from __future__ import annotations

import csv
import hashlib
import json
import os
import shutil
import tempfile
import time
from pathlib import Path
from typing import Any, Iterable

import numpy as np
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import (
    adjusted_rand_score,
    calinski_harabasz_score,
    davies_bouldin_score,
    silhouette_score,
)
from sklearn.preprocessing import StandardScaler

from geoconcept_xai.concepts.integration import validate_feature_artifact_provenance


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def validate_features(features: np.ndarray, name: str) -> np.ndarray:
    values = np.asarray(features)
    if values.ndim != 2:
        raise ValueError(f"{name} must be a two-dimensional array")
    if values.shape[0] < 2:
        raise ValueError(f"{name} must contain at least two samples")
    if values.shape[1] < 1:
        raise ValueError(f"{name} must contain at least one feature")
    if not np.isfinite(values).all():
        raise ValueError(f"{name} contains nonfinite values")
    if np.linalg.matrix_rank(values - values.mean(axis=0)) < 1:
        raise ValueError(f"{name} has a degenerate all-constant distribution")
    return np.array(values, dtype=np.float32, copy=True)


def load_feature_dir(
    feature_dir: Path,
    representation: str,
) -> tuple[np.ndarray, list[dict[str, str]]]:
    feature_dir = feature_dir.resolve()
    feature_path = feature_dir / f"{representation}.npy"
    metadata_path = feature_dir / "sample_metadata.csv"
    if not feature_path.is_file():
        raise FileNotFoundError(f"Feature array not found: {feature_path}")
    if not metadata_path.is_file():
        raise FileNotFoundError(f"Sample metadata not found: {metadata_path}")

    features = np.load(feature_path, mmap_mode="r")
    with metadata_path.open("r", newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    if features.ndim != 2:
        raise ValueError(f"Feature array must be two-dimensional: {feature_path}")
    if features.shape[0] != len(rows):
        raise ValueError(
            f"Feature row count {features.shape[0]} does not match metadata "
            f"row count {len(rows)}"
        )
    validate_features(np.asarray(features), representation)
    return np.array(features, dtype=np.float32, copy=True), rows


def deterministic_sample_indices(
    sample_count: int,
    sample_size: int,
    seed: int,
) -> np.ndarray:
    if sample_count < 1:
        raise ValueError("sample_count must be positive")
    if sample_size < 2:
        raise ValueError("metric sample_size must be at least 2")
    size = min(sample_count, sample_size)
    if size == sample_count:
        return np.arange(sample_count)
    return np.random.default_rng(seed).choice(
        sample_count,
        size=size,
        replace=False,
    )


class ConceptKMeans:
    """Fit K-Means and PCA solely on training features."""

    def __init__(
        self,
        *,
        k: int,
        pca_components: int,
        seed: int,
        n_init: int = 20,
        max_iter: int = 300,
        sample_metric_size: int = 5000,
    ) -> None:
        if k < 2:
            raise ValueError("k must be at least 2")
        if pca_components < 2:
            raise ValueError("pca_components must be at least 2")
        if n_init < 1:
            raise ValueError("n_init must be positive")
        if max_iter < 1:
            raise ValueError("max_iter must be positive")
        self.k = k
        self.pca_components = pca_components
        self.seed = seed
        self.n_init = n_init
        self.max_iter = max_iter
        self.sample_metric_size = sample_metric_size
        self.scaler: StandardScaler | None = None
        self.pca: PCA | None = None
        self.model: KMeans | None = None
        self.train_projected: np.ndarray | None = None

    def fit(self, train_features: np.ndarray) -> dict[str, Any]:
        train_features = validate_features(train_features, "training_features")
        if self.k >= train_features.shape[0]:
            raise ValueError(
                f"k={self.k} must be less than training sample count "
                f"{train_features.shape[0]}"
            )

        self.scaler = StandardScaler(copy=True)
        scaled = self.scaler.fit_transform(train_features)
        if not np.isfinite(scaled).all():
            raise ValueError("Scaled training features contain nonfinite values")

        max_components = min(scaled.shape)
        if self.pca_components > max_components:
            raise ValueError(
                f"pca_components={self.pca_components} exceeds "
                f"the fit limit {max_components}"
            )
        self.pca = PCA(
            n_components=self.pca_components,
            svd_solver="full",
            random_state=self.seed,
        )
        projected = self.pca.fit_transform(scaled).astype(np.float32)
        if not np.isfinite(projected).all():
            raise ValueError("PCA training output contains nonfinite values")
        if float(projected.var()) <= np.finfo(np.float32).eps:
            raise ValueError("PCA training output has no usable variance")
        self.train_projected = projected

        self.model = KMeans(
            n_clusters=self.k,
            init="k-means++",
            n_init=self.n_init,
            max_iter=self.max_iter,
            random_state=self.seed,
            algorithm="lloyd",
        )
        labels = self.model.fit_predict(projected)
        unique_labels = np.unique(labels)
        if unique_labels.size != self.k:
            raise RuntimeError(
                f"K-Means produced {unique_labels.size} nonempty clusters; "
                f"expected {self.k}"
            )

        metric_indices = deterministic_sample_indices(
            projected.shape[0],
            self.sample_metric_size,
            self.seed,
        )
        metric_features = projected[metric_indices]
        metric_labels = labels[metric_indices]
        if np.unique(metric_labels).size < 2:
            raise RuntimeError("Silhouette/evaluation sample is degenerate")

        metrics = {
            "inertia": float(self.model.inertia_),
            "silhouette": float(
                silhouette_score(
                    metric_features,
                    metric_labels,
                    metric="euclidean",
                )
            ),
            "davies_bouldin": float(
                davies_bouldin_score(metric_features, metric_labels)
            ),
            "calinski_harabasz": float(
                calinski_harabasz_score(metric_features, metric_labels)
            ),
            "metric_sample_count": int(metric_features.shape[0]),
            "metric_sample_seed": self.seed,
        }
        return {
            "labels": labels,
            "metrics": metrics,
            "n_iter": int(self.model.n_iter_),
        }

    def transform(self, features: np.ndarray) -> np.ndarray:
        if self.scaler is None or self.pca is None:
            raise RuntimeError("Fit training features before calling transform")
        features = validate_features(features, "features")
        scaled = self.scaler.transform(features)
        projected = self.pca.transform(scaled).astype(np.float32)
        if not np.isfinite(projected).all():
            raise ValueError("PCA output contains nonfinite values")
        return projected

    def predict(self, features: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        if self.model is None:
            raise RuntimeError("Fit training features before calling predict")
        projected = self.transform(features)
        labels = self.model.predict(projected)
        distances = self.model.transform(projected)
        confidence = np.zeros(labels.shape[0], dtype=np.float32)
        for row, label in enumerate(labels):
            row_distances = distances[row]
            nearest = row_distances[label]
            sorted_distances = np.sort(row_distances)
            margin = sorted_distances[1] - nearest
            confidence[row] = max(
                0.0,
                1.0 / (1.0 + float(margin)),
            )
        return labels.astype(np.int64), confidence

    def state_dict(self) -> dict[str, np.ndarray]:
        if self.scaler is None or self.pca is None or self.model is None:
            raise RuntimeError("Cannot serialize an unfitted model")
        return {
            "scaler_mean": self.scaler.mean_.astype(np.float32),
            "scaler_scale": self.scaler.scale_.astype(np.float32),
            "pca_components": self.pca.components_.astype(np.float32),
            "pca_mean": self.pca.mean_.astype(np.float32),
            "pca_explained_variance": self.pca.explained_variance_.astype(
                np.float32
            ),
            "pca_explained_variance_ratio": self.pca.explained_variance_ratio_.astype(
                np.float32
            ),
            "cluster_centers": self.model.cluster_centers_.astype(np.float32),
        }


def stability_across_seeds(
    train_features: np.ndarray,
    *,
    k: int,
    pca_components: int,
    seeds: Iterable[int],
    n_init: int,
    sample_metric_size: int,
) -> dict[str, Any]:
    train_features = validate_features(train_features, "training_features")
    seed_list = sorted(set(int(seed) for seed in seeds))
    if len(seed_list) < 2:
        raise ValueError("stability requires at least two seeds")

    label_sets: list[np.ndarray] = []
    results: list[dict[str, Any]] = []
    for seed in seed_list:
        model = ConceptKMeans(
            k=k,
            pca_components=pca_components,
            seed=seed,
            n_init=n_init,
            sample_metric_size=sample_metric_size,
        )
        fitted = model.fit(train_features)
        label_sets.append(fitted["labels"])
        results.append(
            {
                "seed": seed,
                "inertia": fitted["metrics"]["inertia"],
                "silhouette": fitted["metrics"]["silhouette"],
                "n_iter": fitted["n_iter"],
            }
        )

    pairwise: list[float] = []
    for left in range(len(label_sets)):
        for right in range(left + 1, len(label_sets)):
            pairwise.append(
                float(adjusted_rand_score(label_sets[left], label_sets[right]))
            )
    return {
        "seeds": seed_list,
        "pairwise_adjusted_rand": pairwise,
        "mean_adjusted_rand": float(np.mean(pairwise)),
        "minimum_adjusted_rand": float(np.min(pairwise)),
        "runs": results,
    }


def _assignment_metrics(
    projected_features: np.ndarray,
    labels: np.ndarray,
    *,
    seed: int,
    sample_size: int,
) -> dict[str, Any]:
    indices = deterministic_sample_indices(
        projected_features.shape[0],
        sample_size,
        seed,
    )
    metric_features = projected_features[indices]
    metric_labels = labels[indices]
    cluster_count = np.unique(metric_labels).size
    if cluster_count < 2 or cluster_count >= metric_labels.size:
        return {
            "status": "undefined",
            "reason": (
                "The post-selection evaluation sample does not contain between "
                "two and sample_count - 1 assigned clusters."
            ),
            "metric_sample_count": int(metric_features.shape[0]),
            "metric_sample_seed": seed,
        }
    return {
        "status": "available",
        "silhouette": float(
            silhouette_score(metric_features, metric_labels, metric="euclidean")
        ),
        "davies_bouldin": float(
            davies_bouldin_score(metric_features, metric_labels)
        ),
        "calinski_harabasz": float(
            calinski_harabasz_score(metric_features, metric_labels)
        ),
        "metric_sample_count": int(metric_features.shape[0]),
        "metric_sample_seed": seed,
    }


def load_phase5_feature_set(feature_dir: Path, representation: str) -> dict[str, Any]:
    feature_dir = feature_dir.resolve()
    splits: dict[str, tuple[np.ndarray, list[dict[str, str]]]] = {}
    for split_name in ("train", "validation", "test"):
        split_dir = feature_dir / split_name
        splits[split_name] = load_feature_dir(split_dir, representation)

    train_features = splits["train"][0]
    train_rows = splits["train"][1]
    validation_features = splits["validation"][0]
    validation_rows = splits["validation"][1]
    test_features = splits["test"][0]
    test_rows = splits["test"][1]

    for split_name, (features, rows) in splits.items():
        if features.shape[1] == 0:
            raise ValueError(f"{split_name} features are empty")
        for index, row in enumerate(rows):
            if int(row["feature_row_index"]) != index:
                raise ValueError(
                    f"{split_name} sample metadata index mismatch at row {index}"
                )
    return {
        "train_features": train_features,
        "train_rows": train_rows,
        "validation_features": validation_features,
        "validation_rows": validation_rows,
        "test_features": test_features,
        "test_rows": test_rows,
    }


def run_clustering(
    *,
    feature_dir: Path,
    output_dir: Path,
    representation: str,
    cluster_counts: list[int],
    pca_components: list[int],
    stability_seeds: list[int],
    seed: int,
    n_init: int = 20,
    max_iter: int = 300,
    metric_sample_size: int = 5000,
) -> dict[str, Any]:
    feature_dir = feature_dir.resolve()
    output_dir = output_dir.resolve()
    if output_dir.exists():
        raise FileExistsError(f"Refusing to overwrite output directory: {output_dir}")
    if not feature_dir.is_dir():
        raise FileNotFoundError(f"Feature directory not found: {feature_dir}")
    if not cluster_counts:
        raise ValueError("cluster_counts must not be empty")
    if len(set(cluster_counts)) != len(cluster_counts):
        raise ValueError("cluster_counts must contain unique values")
    if any(k < 2 for k in cluster_counts):
        raise ValueError("All cluster counts must be at least 2")
    if not pca_components:
        raise ValueError("pca_components must not be empty")

    feature_report, is_synthetic = validate_feature_artifact_provenance(feature_dir)
    train_features, train_rows = load_feature_dir(
        feature_dir / "train",
        representation,
    )
    for index, row in enumerate(train_rows):
        if (
            int(row["feature_row_index"]) != index
            or row.get("split_name") != "train"
        ):
            raise ValueError(f"Training sample metadata is invalid at row {index}")
    validate_features(train_features, "training_features")

    temporary = Path(
        tempfile.mkdtemp(prefix=f".{output_dir.name}.", dir=output_dir.parent)
    )
    temporary.mkdir(exist_ok=True)
    started = time.perf_counter()
    candidate_results: list[dict[str, Any]] = []

    try:
        for components in pca_components:
            for k in sorted(cluster_counts):
                try:
                    model = ConceptKMeans(
                        k=k,
                        pca_components=components,
                        seed=seed,
                        n_init=n_init,
                        max_iter=max_iter,
                        sample_metric_size=metric_sample_size,
                    )
                    fitted = model.fit(train_features)
                    stability = stability_across_seeds(
                        train_features,
                        k=k,
                        pca_components=components,
                        seeds=stability_seeds,
                        n_init=n_init,
                        sample_metric_size=metric_sample_size,
                    )
                    candidate_results.append(
                        {
                            "k": k,
                            "pca_components": components,
                            "seed": seed,
                            "n_iter": fitted["n_iter"],
                            "metrics": fitted["metrics"],
                            "stability": stability,
                            "selection_status": "valid",
                        }
                    )
                except (ValueError, RuntimeError) as error:
                    candidate_results.append(
                        {
                            "k": k,
                            "pca_components": components,
                            "seed": seed,
                            "selection_status": "invalid",
                            "error": str(error),
                        }
                    )

        valid = [candidate for candidate in candidate_results if candidate["selection_status"] == "valid"]
        if not valid:
            raise RuntimeError("No valid clustering candidate was produced")
        selected = max(
            valid,
            key=lambda candidate: (
                candidate["metrics"]["silhouette"],
                candidate["stability"]["mean_adjusted_rand"],
                -candidate["metrics"]["davies_bouldin"],
            ),
        )
        selected["selection_basis"] = (
            "training silhouette, training seed-stability ARI, then inverse "
            "training Davies-Bouldin index"
        )

        model = ConceptKMeans(
            k=int(selected["k"]),
            pca_components=int(selected["pca_components"]),
            seed=seed,
            n_init=n_init,
            max_iter=max_iter,
            sample_metric_size=metric_sample_size,
        )
        train_fitted = model.fit(train_features)

        validation_features, validation_rows = load_feature_dir(
            feature_dir / "validation",
            representation,
        )
        for index, row in enumerate(validation_rows):
            if (
                int(row["feature_row_index"]) != index
                or row.get("split_name") != "validation"
            ):
                raise ValueError(
                    f"Validation sample metadata is invalid at row {index}"
                )
        validation_labels, validation_confidence = model.predict(validation_features)
        validation_metrics = _assignment_metrics(
            model.transform(validation_features),
            validation_labels,
            seed=seed,
            sample_size=metric_sample_size,
        )

        test_features, test_rows = load_feature_dir(
            feature_dir / "test",
            representation,
        )
        for index, row in enumerate(test_rows):
            if int(row["feature_row_index"]) != index or row.get("split_name") != "test":
                raise ValueError(f"Test sample metadata is invalid at row {index}")

        split_assignments: dict[str, dict[str, np.ndarray]] = {}
        split_assignments["train"] = {
            "labels": train_fitted["labels"].astype(np.int64),
            "confidence": np.ones(
                train_features.shape[0],
                dtype=np.float32,
            ),
        }
        split_assignments["validation"] = {
            "labels": validation_labels,
            "confidence": validation_confidence,
        }
        test_labels, test_confidence = model.predict(test_features)
        split_assignments["test"] = {
            "labels": test_labels,
            "confidence": test_confidence,
        }
        rows_by_split = {
            "train": train_rows,
            "validation": validation_rows,
            "test": test_rows,
        }

        for split_name, assignments in split_assignments.items():
            np.save(
                temporary / f"{split_name}_cluster_assignments.npy",
                assignments["labels"],
            )
            np.save(
                temporary / f"{split_name}_cluster_confidence.npy",
                assignments["confidence"],
            )
            csv_path = temporary / f"{split_name}_cluster_assignments.csv"
            with csv_path.open("w", newline="", encoding="utf-8") as stream:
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
                for index, row in enumerate(rows_by_split[split_name]):
                    writer.writerow(
                        {
                            "cluster_id": int(assignments["labels"][index]),
                            "assignment_confidence": float(
                                assignments["confidence"][index]
                            ),
                            "feature_row_index": int(row["feature_row_index"]),
                            "relative_tiff_path": row["relative_tiff_path"],
                            "class_label": row["class_label"],
                            "split_name": row["split_name"],
                            "source_sha256": row["source_sha256"],
                            "component_id": row["component_id"],
                        }
                    )

        np.savez(
            temporary / "fitted_clustering.npz",
            **model.state_dict(),
        )
        metadata = {
            "experiment_name": "kmeans_concept_clustering",
            "device": "cpu",
            "seed": seed,
            "n_init": n_init,
            "max_iter": max_iter,
            "representation": representation,
            "feature_dir": str(feature_dir),
            "candidate_cluster_counts": sorted(cluster_counts),
            "candidate_pca_components": pca_components,
            "stability_seeds": stability_seeds,
            "metric_sample_size": metric_sample_size,
            "metric_sampling": "deterministic RNG seed=metric seed, without replacement",
            "train_only": True,
            "selection_data_scope": "training features only",
            "validation_usage": (
                "Loaded after the selected training-fitted model is fixed; "
                "post-selection assignment and descriptive metric reporting only"
            ),
            "test_used_only_for_assignment": True,
            "test_usage": (
                "Loaded after selection and final training fit; assignment only"
            ),
            "selected": selected,
            "candidate_results": candidate_results,
            "selected_validation_metrics": validation_metrics,
            "split_counts": {
                "train": len(train_rows),
                "validation": len(validation_rows),
                "test": len(test_rows),
            },
            "synthetic_output": is_synthetic,
            "provenance": {
                "feature_metadata_sha256": sha256_file(
                    feature_dir / "feature_metadata.json"
                ),
                "training_features_sha256": sha256_file(
                    feature_dir / "train" / f"{representation}.npy"
                ),
                "manifest_sha256": feature_report.get("manifest_sha256"),
                "split_metadata_sha256": feature_report.get(
                    "split_metadata_sha256"
                ),
                "normalization_sha256": feature_report.get("normalization_sha256"),
                "model_config_sha256": feature_report.get("model_config_sha256"),
            },
            "elapsed_seconds": time.perf_counter() - started,
        }
        if is_synthetic:
            metadata["synthetic_reason"] = feature_report["synthetic_reason"]
        with (temporary / "clustering_metadata.json").open(
            "w",
            encoding="utf-8",
            newline="\n",
        ) as stream:
            json.dump(metadata, stream, indent=2, sort_keys=True, allow_nan=False)
            stream.write("\n")

        output_dir.parent.mkdir(parents=True, exist_ok=True)
        os.replace(temporary, output_dir)
    except Exception:
        if temporary.exists():
            shutil.rmtree(temporary)
        raise
    output_label = "Synthetic clustering" if is_synthetic else "Clustering"
    print(f"{output_label} complete: {output_dir}", flush=True)
    return metadata

"""Training-only scaling, PCA, and K-Means clustering for GeoConcept-XAI."""

from __future__ import annotations

import csv
import hashlib
import json
import os
import shutil
import tempfile
import time
import tracemalloc
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import sklearn
from sklearn.cluster import HDBSCAN, KMeans
from sklearn.decomposition import PCA
from sklearn.mixture import GaussianMixture
from sklearn.metrics import (
    adjusted_rand_score,
    calinski_harabasz_score,
    davies_bouldin_score,
    silhouette_score,
)
from sklearn.preprocessing import StandardScaler

from geoconcept_xai.concepts.integration import (
    ensure_output_parent,
    validate_feature_artifact_provenance,
)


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
    # This check is about the same degenerate case as the former matrix_rank
    # check: every row is identical across every feature. It is exact for
    # float32 column ranges and avoids an SVD of the full 18,796 x D matrix.
    if not np.any(np.ptp(values, axis=0) > 0):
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
    return validate_features(np.asarray(features), representation), rows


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


def clustering_metrics(
    projected_features: np.ndarray,
    labels: np.ndarray,
    *,
    seed: int,
    sample_size: int,
) -> dict[str, Any]:
    """Compute available Euclidean partition metrics without fitting on held-out data."""
    projected_features = validate_features(projected_features, "metric_features")
    labels = np.asarray(labels)
    if labels.ndim != 1 or labels.shape[0] != projected_features.shape[0]:
        raise ValueError("Metric labels must align with metric features")
    if np.any(labels < 0):
        raise ValueError("clustering_metrics requires noise-free labels")
    cluster_count = int(np.unique(labels).size)
    if cluster_count < 2 or cluster_count >= projected_features.shape[0]:
        return {
            "status": "undefined",
            "reason": (
                "Metrics require at least two clusters and fewer clusters "
                "than samples"
            ),
            "cluster_count": cluster_count,
            "metric_sample_count": 0,
        }
    indices = deterministic_sample_indices(
        projected_features.shape[0],
        sample_size,
        seed,
    )
    metric_features = projected_features[indices]
    metric_labels = labels[indices]
    metric_cluster_count = int(np.unique(metric_labels).size)
    if metric_cluster_count < 2 or metric_cluster_count >= metric_labels.size:
        return {
            "status": "undefined",
            "reason": "The deterministic metric sample is degenerate",
            "cluster_count": cluster_count,
            "metric_sample_count": int(metric_labels.size),
        }
    return {
        "status": "available",
        "cluster_count": cluster_count,
        "cluster_sizes": {
            int(cluster_id): int(np.count_nonzero(labels == cluster_id))
            for cluster_id in np.unique(labels).tolist()
        },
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


def clustering_distance_confidence(
    row_distances: np.ndarray,
    predicted_label: int,
) -> float:
    """Return a bounded relative-distance heuristic, not a calibrated probability.

    The score is
    ``(d2 - d1) / d2`` where d1 is the nearest cluster distance and d2 is
    the second-nearest cluster distance. It increases when the nearest cluster
    is relatively separated from the next cluster. Equal distances score 0.
    """
    distances = np.asarray(row_distances, dtype=np.float64)
    if distances.ndim != 1:
        raise ValueError("row_distances must be one-dimensional")
    if distances.shape[0] < 2:
        raise ValueError("confidence requires at least two cluster distances")
    if not np.isfinite(distances).all():
        raise ValueError("row_distances contains nonfinite values")
    if np.any(distances < 0):
        raise ValueError("row_distances cannot contain negative values")
    if (
        not isinstance(predicted_label, (int, np.integer))
        or isinstance(predicted_label, (bool, np.bool_))
        or predicted_label < 0
        or predicted_label >= distances.shape[0]
    ):
        raise ValueError("predicted_label is outside the cluster distance vector")

    sorted_distances = np.sort(distances)
    d1 = float(sorted_distances[0])
    d2 = float(sorted_distances[1])
    if d2 <= d1:
        return 0.0
    if d1 == d2:
        return 0.0
    if d2 <= 0:
        raise RuntimeError("second-nearest distance must be positive")
    confidence = (d2 - d1) / d2
    if not np.isfinite(confidence):
        raise RuntimeError("distance confidence is nonfinite")
    return float(np.clip(confidence, 0.0, 1.0))


def hdbscan_downstream_assignment(
    labels: np.ndarray,
) -> tuple[np.ndarray, dict[int, int], np.ndarray]:
    """Prepare non-noise HDBSCAN concepts for downstream algorithms.

    Noise stays as -1 in the full remapped vector. Non-noise sample indices
    are returned separately for callers that require contiguous concept IDs.
    """
    labels = np.asarray(labels)
    if labels.ndim != 1:
        raise ValueError("HDBSCAN labels must be one-dimensional")
    if not np.issubdtype(labels.dtype, np.integer):
        raise ValueError("HDBSCAN labels must be integers")
    original_ids = sorted(int(value) for value in np.unique(labels).tolist() if value >= 0)
    mapping = {
        original_id: contiguous_id
        for contiguous_id, original_id in enumerate(original_ids)
    }
    remapped = np.full(labels.shape, -1, dtype=np.int64)
    for original_id, contiguous_id in mapping.items():
        remapped[labels == original_id] = contiguous_id
    non_noise_indices = np.flatnonzero(remapped >= 0)
    return remapped, mapping, non_noise_indices


class ConceptGMM:
    """Fit a Gaussian mixture and PCA solely on training features."""

    def __init__(
        self,
        *,
        k: int,
        pca_components: int,
        seed: int,
        covariance_type: str = "full",
        max_iter: int = 200,
        n_init: int = 5,
        sample_metric_size: int = 5000,
    ) -> None:
        if k < 2:
            raise ValueError("k must be at least 2")
        if pca_components < 2:
            raise ValueError("pca_components must be at least 2")
        if covariance_type not in {"full", "tied", "diag", "spherical"}:
            raise ValueError("covariance_type is unsupported")
        if max_iter < 1 or n_init < 1:
            raise ValueError("GMM max_iter and n_init must be positive")
        self.k = k
        self.pca_components = pca_components
        self.seed = seed
        self.covariance_type = covariance_type
        self.max_iter = max_iter
        self.n_init = n_init
        self.sample_metric_size = sample_metric_size
        self.scaler: StandardScaler | None = None
        self.pca: PCA | None = None
        self.model: GaussianMixture | None = None

    def fit(self, train_features: np.ndarray) -> dict[str, Any]:
        train_features = validate_features(train_features, "training_features")
        if self.k >= train_features.shape[0]:
            raise ValueError(
                f"k={self.k} must be less than training sample count "
                f"{train_features.shape[0]}"
            )
        self.scaler = StandardScaler(copy=True)
        scaled = self.scaler.fit_transform(train_features)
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
        self.model = GaussianMixture(
            n_components=self.k,
            covariance_type=self.covariance_type,
            max_iter=self.max_iter,
            n_init=self.n_init,
            reg_covar=1e-6,
            random_state=self.seed,
        )
        labels = self.model.fit_predict(projected)
        if np.unique(labels).size != self.k:
            raise RuntimeError(
                f"GMM produced {np.unique(labels).size} occupied components; "
                f"expected {self.k}"
            )
        metrics = clustering_metrics(
            projected,
            labels,
            seed=self.seed,
            sample_size=self.sample_metric_size,
        )
        metrics["converged"] = bool(self.model.converged_)
        metrics["n_iter"] = int(self.model.n_iter_)
        metrics["bic"] = float(self.model.bic(projected))
        metrics["aic"] = float(self.model.aic(projected))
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
        return self.pca.transform(scaled).astype(np.float32)

    def predict(self, features: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        if self.model is None:
            raise RuntimeError("Fit training features before calling predict")
        projected = self.transform(features)
        labels = self.model.predict(projected)
        probabilities = self.model.predict_proba(projected)
        confidence = np.max(probabilities, axis=1).astype(np.float32)
        if not np.isfinite(confidence).all():
            raise RuntimeError("GMM confidence contains nonfinite values")
        return labels.astype(np.int64), confidence

    def state_dict(self) -> dict[str, np.ndarray]:
        if self.scaler is None or self.pca is None or self.model is None:
            raise RuntimeError("Cannot serialize an unfitted GMM")
        return {
            "scaler_mean": self.scaler.mean_.astype(np.float32),
            "scaler_scale": self.scaler.scale_.astype(np.float32),
            "pca_components": self.pca.components_.astype(np.float32),
            "pca_mean": self.pca.mean_.astype(np.float32),
            "gmm_means": self.model.means_.astype(np.float32),
            "gmm_weights": self.model.weights_.astype(np.float32),
            "cluster_centers": self.model.means_.astype(np.float32),
        }


class ConceptHDBSCAN:
    """Fit HDBSCAN solely on training features and expose centroid-based assignment."""

    def __init__(
        self,
        *,
        pca_components: int,
        seed: int,
        min_cluster_size: int = 5,
        min_samples: int | None = None,
        sample_metric_size: int = 5000,
    ) -> None:
        if pca_components < 2:
            raise ValueError("pca_components must be at least 2")
        if min_cluster_size < 2:
            raise ValueError("min_cluster_size must be at least 2")
        if min_samples is not None and min_samples < 1:
            raise ValueError("min_samples must be positive")
        self.pca_components = pca_components
        self.seed = seed
        self.min_cluster_size = min_cluster_size
        self.min_samples = min_samples
        self.sample_metric_size = sample_metric_size
        self.scaler: StandardScaler | None = None
        self.pca: PCA | None = None
        self.model: HDBSCAN | None = None
        self.cluster_centers_: np.ndarray | None = None
        self.cluster_ids_: np.ndarray | None = None

    def fit(self, train_features: np.ndarray) -> dict[str, Any]:
        train_features = validate_features(train_features, "training_features")
        self.scaler = StandardScaler(copy=True)
        scaled = self.scaler.fit_transform(train_features)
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
        self.model = HDBSCAN(
            min_cluster_size=self.min_cluster_size,
            min_samples=self.min_samples,
            metric="euclidean",
            cluster_selection_method="eom",
        )
        labels = self.model.fit_predict(projected)
        cluster_ids = np.asarray(
            sorted(label for label in np.unique(labels).tolist() if int(label) >= 0),
            dtype=np.int64,
        )
        if cluster_ids.size < 2:
            raise RuntimeError(
                "HDBSCAN produced fewer than two non-noise clusters"
            )
        centers = np.vstack(
            [projected[labels == cluster_id].mean(axis=0) for cluster_id in cluster_ids]
        ).astype(np.float32)
        self.cluster_ids_ = cluster_ids
        self.cluster_centers_ = centers
        non_noise = labels >= 0
        metrics = clustering_metrics(
            projected[non_noise],
            labels[non_noise],
            seed=self.seed,
            sample_size=self.sample_metric_size,
        )
        noise_count = int(np.count_nonzero(labels == -1))
        metrics["noise_count"] = noise_count
        metrics["noise_rate"] = float(noise_count / labels.shape[0])
        metrics["non_noise_count"] = int(np.count_nonzero(non_noise))
        if hasattr(self.model, "probabilities_"):
            probabilities = np.asarray(self.model.probabilities_)
            metrics["mean_training_membership_probability"] = float(
                probabilities[non_noise].mean()
                if np.any(non_noise)
                else 0.0
            )
        return {
            "labels": labels,
            "metrics": metrics,
            "n_iter": None,
        }

    def transform(self, features: np.ndarray) -> np.ndarray:
        if self.scaler is None or self.pca is None:
            raise RuntimeError("Fit training features before calling transform")
        features = validate_features(features, "features")
        return self.pca.transform(
            self.scaler.transform(features)
        ).astype(np.float32)

    def predict(self, features: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        if self.cluster_centers_ is None or self.cluster_ids_ is None:
            raise RuntimeError("Fit training features before calling predict")
        projected = self.transform(features)
        distances = np.linalg.norm(
            projected[:, None, :] - self.cluster_centers_[None, :, :],
            axis=2,
        )
        nearest_positions = np.argmin(distances, axis=1)
        labels = self.cluster_ids_[nearest_positions]
        confidence = np.asarray(
            [
                clustering_distance_confidence(row, int(cluster_id))
                for row, cluster_id in zip(distances, nearest_positions)
            ],
            dtype=np.float32,
        )
        return labels.astype(np.int64), confidence

    def state_dict(self) -> dict[str, np.ndarray]:
        if self.scaler is None or self.pca is None:
            raise RuntimeError("Cannot serialize an unfitted HDBSCAN")
        if self.cluster_centers_ is None or self.cluster_ids_ is None:
            raise RuntimeError("Cannot serialize HDBSCAN without fitted centers")
        return {
            "scaler_mean": self.scaler.mean_.astype(np.float32),
            "scaler_scale": self.scaler.scale_.astype(np.float32),
            "pca_components": self.pca.components_.astype(np.float32),
            "pca_mean": self.pca.mean_.astype(np.float32),
            "cluster_centers": self.cluster_centers_.astype(np.float32),
            "cluster_ids": self.cluster_ids_.astype(np.int64),
        }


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
            "cluster_sizes": {
                int(cluster_id): int(np.count_nonzero(labels == cluster_id))
                for cluster_id in np.unique(labels).tolist()
            },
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
        confidence = np.asarray(
            [
                clustering_distance_confidence(row_distances, int(label))
                for row_distances, label in zip(distances, labels)
            ],
            dtype=np.float32,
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


def gmm_stability_across_seeds(
    train_features: np.ndarray,
    *,
    k: int,
    pca_components: int,
    seeds: Iterable[int],
    covariance_type: str,
    n_init: int,
    sample_metric_size: int,
) -> dict[str, Any]:
    train_features = validate_features(train_features, "training_features")
    seed_list = sorted(set(int(seed) for seed in seeds))
    if len(seed_list) < 2:
        raise ValueError("stability requires at least two seeds")
    label_sets: list[np.ndarray] = []
    runs: list[dict[str, Any]] = []
    for seed in seed_list:
        model = ConceptGMM(
            k=k,
            pca_components=pca_components,
            seed=seed,
            covariance_type=covariance_type,
            n_init=n_init,
            sample_metric_size=sample_metric_size,
        )
        fitted = model.fit(train_features)
        label_sets.append(fitted["labels"])
        runs.append(
            {
                "seed": seed,
                "bic": fitted["metrics"]["bic"],
                "aic": fitted["metrics"]["aic"],
                "converged": fitted["metrics"]["converged"],
            }
        )
    pairwise = [
        float(adjusted_rand_score(label_sets[left], label_sets[right]))
        for left in range(len(label_sets))
        for right in range(left + 1, len(label_sets))
    ]
    return {
        "seeds": seed_list,
        "pairwise_adjusted_rand": pairwise,
        "mean_adjusted_rand": float(np.mean(pairwise)),
        "minimum_adjusted_rand": float(np.min(pairwise)),
        "runs": runs,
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


def write_algorithm_assignment_artifacts(
    algorithm_dir: Path,
    *,
    feature_dir: Path,
    representation: str,
    algorithm: str,
    train_features: np.ndarray,
    train_rows: list[dict[str, str]],
    validation_features: np.ndarray,
    validation_rows: list[dict[str, str]],
    test_features: np.ndarray,
    test_rows: list[dict[str, str]],
    split_assignments: dict[str, tuple[np.ndarray, np.ndarray]],
    fitted_state: dict[str, np.ndarray],
    selected: dict[str, Any],
    feature_report: dict[str, Any],
    is_synthetic: bool,
    synthetic_reason: str | None,
    noise_label: int | None = None,
    assignment_method: str = "fitted model predict",
) -> None:
    """Write a backward-compatible Phase 6 artifact directory for all algorithms."""
    algorithm_dir.mkdir(parents=True, exist_ok=True)
    np.savez(
        algorithm_dir / "fitted_clustering.npz",
        **fitted_state,
    )
    rows_by_split = {
        "train": train_rows,
        "validation": validation_rows,
        "test": test_rows,
    }
    for split_name, (labels, confidence) in split_assignments.items():
        np.save(
            algorithm_dir / f"{split_name}_cluster_assignments.npy",
            labels,
        )
        np.save(
            algorithm_dir / f"{split_name}_cluster_confidence.npy",
            confidence,
        )
        csv_path = algorithm_dir / f"{split_name}_cluster_assignments.csv"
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
                        "cluster_id": int(labels[index]),
                        "assignment_confidence": float(confidence[index]),
                        "feature_row_index": int(row["feature_row_index"]),
                        "relative_tiff_path": row["relative_tiff_path"],
                        "class_label": row["class_label"],
                        "split_name": row["split_name"],
                        "source_sha256": row["source_sha256"],
                        "component_id": row["component_id"],
                    }
                )

    train_labels = split_assignments["train"][0]
    if noise_label is None:
        concept_labels = train_labels
        concept_count = int(np.unique(concept_labels).size)
        noise_count = 0
        noise_rate = 0.0
    else:
        concept_labels = train_labels[train_labels != noise_label]
        concept_count = int(np.unique(concept_labels).size)
        noise_count = int(np.count_nonzero(train_labels == noise_label))
        noise_rate = float(noise_count / train_labels.size)
    cluster_sizes = {
        int(cluster_id): int(np.count_nonzero(train_labels == cluster_id))
        for cluster_id in np.unique(train_labels).tolist()
        if noise_label is None or int(cluster_id) != noise_label
    }
    metadata = {
        "experiment_name": f"{algorithm}_concept_clustering",
        "algorithm": algorithm,
        "representation": representation,
        "device": "cpu",
        "seed": selected.get("seed"),
        "n_init": selected.get("n_init", 1),
        "max_iter": selected.get("max_iter", 200),
        "train_only": True,
        "selection_data_scope": "training features only",
        "test_used_only_for_assignment": True,
        "validation_usage": "post-selection assignment and reporting only",
        "test_usage": "assignment only after model selection",
        "selected": {
            "selection_status": "valid",
            "k": concept_count,
            "pca_components": int(selected["pca_components"]),
            "seed": selected.get("seed"),
        },
        "noise_label": noise_label,
        "noise_count": noise_count,
        "noise_rate": noise_rate,
        "cluster_sizes": cluster_sizes,
        "assignment_method": assignment_method,
        "confidence_type": (
            "gmm_posterior"
            if algorithm == "gmm"
            else "hdbscan_membership_or_centroid_approximation"
            if algorithm == "hdbscan"
            else "kmeans_relative_distance"
        ),
        "synthetic_output": is_synthetic,
        "provenance": {
            "feature_metadata_sha256": sha256_file(
                feature_dir / "feature_metadata.json"
            ),
            "training_features_sha256": sha256_file(
                feature_dir / "train" / f"{representation}.npy"
            ),
        },
        "split_counts": {
            "train": int(train_labels.size),
            "validation": int(validation_features.shape[0]),
            "test": int(test_features.shape[0]),
        },
    }
    if is_synthetic:
        metadata["synthetic_reason"] = synthetic_reason
    with (algorithm_dir / "clustering_metadata.json").open(
        "w",
        encoding="utf-8",
        newline="\n",
    ) as stream:
        json.dump(metadata, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")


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
    output_dir = ensure_output_parent(output_dir)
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
            "algorithm": "kmeans",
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
            "noise_label": None,
            "noise_count": 0,
            "noise_rate": 0.0,
            "assignment_method": "euclidean nearest fitted K-Means center",
            "confidence_type": "relative nearest-second-nearest distance margin",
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


def run_clustering_comparison(
    *,
    feature_dir: Path,
    output_dir: Path,
    representations: list[str],
    algorithms: list[str] | None = None,
    cluster_counts: list[int] | None = None,
    pca_components: list[int] | None = None,
    stability_seeds: list[int] | None = None,
    seed: int = 20261214,
    n_init: int = 5,
    max_iter: int = 200,
    metric_sample_size: int = 5000,
    hdbscan_min_cluster_sizes: list[int] | None = None,
) -> dict[str, Any]:
    """Compare supported clustering algorithms on training-fitted representations."""
    feature_dir = ensure_output_parent(feature_dir)
    output_dir = ensure_output_parent(output_dir)
    if output_dir.exists():
        raise FileExistsError(f"Refusing to overwrite output directory: {output_dir}")
    if not feature_dir.is_dir():
        raise FileNotFoundError(f"Feature directory not found: {feature_dir}")
    if not representations:
        raise ValueError("representations must not be empty")
    if len(set(representations)) != len(representations):
        raise ValueError("representations must contain unique values")
    algorithms = algorithms or ["kmeans", "gmm", "hdbscan"]
    supported_algorithms = {"kmeans", "gmm", "hdbscan"}
    unsupported = sorted(set(algorithms) - supported_algorithms)
    if unsupported:
        raise ValueError(
            "Unsupported clustering algorithms: " + ", ".join(unsupported)
        )
    cluster_counts = cluster_counts or [4, 6, 8, 10, 12, 16]
    pca_components = pca_components or [32, 48, 64]
    stability_seeds = stability_seeds or [20261214, 20261215, 20261216]
    hdbscan_min_cluster_sizes = hdbscan_min_cluster_sizes or [5, 10, 20]

    feature_report, is_synthetic = validate_feature_artifact_provenance(feature_dir)
    metadata_contract = feature_report.get("representations")
    if not isinstance(metadata_contract, dict):
        if is_synthetic:
            metadata_contract = {
                name: {"shape": [0]}
                for name in representations
                if (feature_dir / "train" / f"{name}.npy").is_file()
            }
        else:
            raise RuntimeError("Phase 5 metadata is missing representation contracts")
    missing_representations = [
        name for name in representations if name not in metadata_contract
    ]
    if missing_representations:
        raise RuntimeError(
            "Unavailable Phase 5 representations: "
            + ", ".join(missing_representations)
        )

    temporary = Path(
        tempfile.mkdtemp(prefix=f".{output_dir.name}.", dir=output_dir.parent)
    )
    temporary.mkdir(exist_ok=True)
    started = time.perf_counter()
    report: dict[str, Any] = {
        "experiment_name": "concept_clustering_comparison",
        "device": "cpu",
        "software": {
            "python": __import__("platform").python_version(),
            "numpy": np.__version__,
            "scikit_learn": sklearn.__version__,
        },
        "seed": seed,
        "representations": representations,
        "algorithms": algorithms,
        "training_only": True,
        "selection_data_scope": "training features only",
        "validation_usage": "post-selection assignment and reporting only",
        "test_usage": "assignment only after model selection",
        "synthetic_output": is_synthetic,
        "results": {},
        "downstream_compatibility": {
            "kmeans": (
                "Existing prototype, geographic stability and CAV/TCAV paths "
                "consume non-noise K-Means assignments."
            ),
            "gmm": (
                "GMM assignments can be integrated by remapping posterior "
                "components and preserving existing no-noise assumptions."
            ),
            "hdbscan": (
                "Training noise is preserved as label -1 and must be excluded "
                "before prototype, stability, or CAV concept selection. Cluster "
                "IDs must be remapped to contiguous concepts. No native "
                "HDBSCAN out-of-sample predict API is available in this "
                "scikit-learn version; validation/test assignments are "
                "centroid approximations only."
            ),
        },
    }
    if is_synthetic:
        report["synthetic_reason"] = feature_report["synthetic_reason"]

    try:
        for representation in representations:
            data = load_phase5_feature_set(feature_dir, representation)
            train_features = data["train_features"]
            train_rows = data["train_rows"]
            validation_features = data["validation_features"]
            validation_rows = data["validation_rows"]
            test_features = data["test_features"]
            test_rows = data["test_rows"]
            representation_result: dict[str, Any] = {}

            if "kmeans" in algorithms:
                kmeans_dir = temporary / representation / "kmeans"
                kmeans_dir.parent.mkdir(parents=True, exist_ok=True)
                kmeans_report = run_clustering(
                    feature_dir=feature_dir,
                    output_dir=kmeans_dir,
                    representation=representation,
                    cluster_counts=cluster_counts,
                    pca_components=pca_components,
                    stability_seeds=stability_seeds,
                    seed=seed,
                    n_init=n_init,
                    max_iter=max_iter,
                    metric_sample_size=metric_sample_size,
                )
                representation_result["kmeans"] = kmeans_report

            if "gmm" in algorithms:
                gmm_candidates: list[dict[str, Any]] = []
                for components in pca_components:
                    for k in sorted(cluster_counts):
                        try:
                            tracemalloc.start()
                            fit_started = time.perf_counter()
                            model = ConceptGMM(
                                k=k,
                                pca_components=components,
                                seed=seed,
                                covariance_type="full",
                                max_iter=max_iter,
                                n_init=n_init,
                                sample_metric_size=metric_sample_size,
                            )
                            fitted = model.fit(train_features)
                            fit_elapsed = time.perf_counter() - fit_started
                            _, peak_bytes = tracemalloc.get_traced_memory()
                            tracemalloc.stop()
                            stability = gmm_stability_across_seeds(
                                train_features,
                                k=k,
                                pca_components=components,
                                seeds=stability_seeds,
                                covariance_type="full",
                                n_init=n_init,
                                sample_metric_size=metric_sample_size,
                            )
                            gmm_candidates.append(
                                {
                                    "k": k,
                                    "pca_components": components,
                                    "seed": seed,
                                    "metrics": fitted["metrics"],
                                    "stability": stability,
                                    "fit_elapsed_seconds": float(fit_elapsed),
                                    "peak_traced_bytes": int(peak_bytes),
                                    "selection_status": "valid",
                                }
                            )
                        except (ValueError, RuntimeError):
                            tracemalloc.stop()
                            gmm_candidates.append(
                                {
                                    "k": k,
                                    "pca_components": components,
                                    "seed": seed,
                                    "selection_status": "invalid",
                                }
                            )
                valid_gmm = [
                    candidate
                    for candidate in gmm_candidates
                    if candidate["selection_status"] == "valid"
                ]
                if not valid_gmm:
                    representation_result["gmm"] = {
                        "selection_status": "no_valid_candidate",
                        "candidate_results": gmm_candidates,
                    }
                else:
                    selected_gmm = max(
                        valid_gmm,
                        key=lambda candidate: (
                            candidate["metrics"].get("silhouette", float("-inf")),
                            candidate["stability"]["mean_adjusted_rand"],
                            -candidate["metrics"].get(
                                "davies_bouldin",
                                float("inf"),
                            ),
                            -candidate["metrics"]["bic"],
                        ),
                    )
                    gmm_model = ConceptGMM(
                        k=int(selected_gmm["k"]),
                        pca_components=int(selected_gmm["pca_components"]),
                        seed=seed,
                        covariance_type="full",
                        max_iter=max_iter,
                        n_init=n_init,
                        sample_metric_size=metric_sample_size,
                    )
                    gmm_fitted = gmm_model.fit(train_features)
                    train_labels_gmm, train_confidence_gmm = gmm_model.predict(
                        train_features
                    )
                    split_assignments: dict[str, tuple[np.ndarray, np.ndarray]] = {}
                    split_assignments["train"] = (
                        train_labels_gmm,
                        train_confidence_gmm,
                    )
                    split_assignments["validation"] = gmm_model.predict(
                        validation_features
                    )
                    split_assignments["test"] = gmm_model.predict(test_features)
                    gmm_dir = temporary / representation / "gmm"
                    rows_by_split = {
                        "train": train_rows,
                        "validation": validation_rows,
                        "test": test_rows,
                    }
                    gmm_state = gmm_model.state_dict()
                    write_algorithm_assignment_artifacts(
                        gmm_dir,
                        feature_dir=feature_dir,
                        representation=representation,
                        algorithm="gmm",
                        train_features=train_features,
                        train_rows=train_rows,
                        validation_features=validation_features,
                        validation_rows=validation_rows,
                        test_features=test_features,
                        test_rows=test_rows,
                        split_assignments=split_assignments,
                        fitted_state=gmm_state,
                        selected={
                            **selected_gmm,
                            "n_init": n_init,
                            "max_iter": max_iter,
                        },
                        feature_report=feature_report,
                        is_synthetic=is_synthetic,
                        synthetic_reason=(
                            feature_report.get("synthetic_reason")
                            if is_synthetic
                            else None
                        ),
                        assignment_method="gmm posterior predict; training-only fitted model",
                    )
                    representation_result["gmm"] = {
                        "selection_status": "valid",
                        "selected": selected_gmm,
                        "candidate_results": gmm_candidates,
                        "assignment_confidence": (
                            "Maximum posterior component probability; "
                            "not calibrated class probability."
                        ),
                        "output_dir": str(output_dir / representation / "gmm"),
                    }

            if "hdbscan" in algorithms:
                hdb_candidates: list[dict[str, Any]] = []
                for components in pca_components:
                    for min_cluster_size in hdbscan_min_cluster_sizes:
                        try:
                            tracemalloc.start()
                            fit_started = time.perf_counter()
                            model = ConceptHDBSCAN(
                                pca_components=components,
                                seed=seed,
                                min_cluster_size=min_cluster_size,
                                sample_metric_size=metric_sample_size,
                            )
                            fitted = model.fit(train_features)
                            fit_elapsed = time.perf_counter() - fit_started
                            _, peak_bytes = tracemalloc.get_traced_memory()
                            tracemalloc.stop()
                            hdb_candidates.append(
                                {
                                    "pca_components": components,
                                    "min_cluster_size": min_cluster_size,
                                    "seed": seed,
                                    "metrics": fitted["metrics"],
                                    "fit_elapsed_seconds": float(fit_elapsed),
                                    "peak_traced_bytes": int(peak_bytes),
                                    "selection_status": "valid",
                                }
                            )
                        except (ValueError, RuntimeError):
                            tracemalloc.stop()
                            hdb_candidates.append(
                                {
                                    "pca_components": components,
                                    "min_cluster_size": min_cluster_size,
                                    "seed": seed,
                                    "selection_status": "invalid",
                                }
                            )
                valid_hdb = [
                    candidate
                    for candidate in hdb_candidates
                    if candidate["selection_status"] == "valid"
                ]
                if not valid_hdb:
                    representation_result["hdbscan"] = {
                        "selection_status": "no_valid_candidate",
                        "candidate_results": hdb_candidates,
                    }
                else:
                    selected_hdb = max(
                        valid_hdb,
                        key=lambda candidate: (
                            candidate["metrics"].get("silhouette", float("-inf")),
                            -candidate["metrics"].get(
                                "davies_bouldin",
                                float("inf"),
                            ),
                            -candidate["metrics"]["noise_rate"],
                            -candidate["metrics"]["cluster_count"],
                        ),
                    )
                    hdb_model = ConceptHDBSCAN(
                        pca_components=int(selected_hdb["pca_components"]),
                        seed=seed,
                        min_cluster_size=int(selected_hdb["min_cluster_size"]),
                        sample_metric_size=metric_sample_size,
                    )
                    hdb_fitted = hdb_model.fit(train_features)
                    hdb_dir = temporary / representation / "hdbscan"
                    raw_training_labels = hdb_fitted["labels"].astype(np.int64)
                    remapped_training_labels, hdb_mapping, _ = (
                        hdbscan_downstream_assignment(raw_training_labels)
                    )
                    training_membership = (
                        np.asarray(
                            hdb_model.model.probabilities_,
                            dtype=np.float32,
                        )
                        if hasattr(hdb_model.model, "probabilities_")
                        else np.zeros(train_features.shape[0], dtype=np.float32)
                    )
                    training_membership[raw_training_labels == -1] = 0.0
                    validation_labels, validation_confidence = hdb_model.predict(
                        validation_features
                    )
                    test_labels, test_confidence = hdb_model.predict(test_features)
                    validation_labels = np.asarray(
                        [
                            hdb_mapping.get(int(label), -1)
                            for label in validation_labels
                        ],
                        dtype=np.int64,
                    )
                    test_labels = np.asarray(
                        [
                            hdb_mapping.get(int(label), -1)
                            for label in test_labels
                        ],
                        dtype=np.int64,
                    )
                    hdb_state = hdb_model.state_dict()
                    hdb_state["cluster_ids"] = np.asarray(
                        sorted(hdb_mapping.values()),
                        dtype=np.int64,
                    )
                    hdb_split_assignments = {
                        "train": (
                            remapped_training_labels,
                            training_membership,
                        ),
                        "validation": (
                            validation_labels,
                            validation_confidence,
                        ),
                        "test": (
                            test_labels,
                            test_confidence,
                        ),
                    }
                    write_algorithm_assignment_artifacts(
                        hdb_dir,
                        feature_dir=feature_dir,
                        representation=representation,
                        algorithm="hdbscan",
                        train_features=train_features,
                        train_rows=train_rows,
                        validation_features=validation_features,
                        validation_rows=validation_rows,
                        test_features=test_features,
                        test_rows=test_rows,
                        split_assignments=hdb_split_assignments,
                        fitted_state=hdb_state,
                        selected={
                            **selected_hdb,
                            "n_init": 1,
                            "max_iter": 1,
                        },
                        feature_report=feature_report,
                        is_synthetic=is_synthetic,
                        synthetic_reason=(
                            feature_report.get("synthetic_reason")
                            if is_synthetic
                            else None
                        ),
                        noise_label=-1,
                        assignment_method=(
                            "nearest fitted non-noise HDBSCAN centroid "
                            "for out-of-sample rows; native "
                            "approximate_predict unavailable"
                        ),
                    )
                    representation_result["hdbscan"] = {
                        "selection_status": "valid",
                        "selected": selected_hdb,
                        "candidate_results": hdb_candidates,
                        "noise_label": -1,
                        "confidence": (
                            "Training membership probabilities from HDBSCAN "
                            "when available; out-of-sample confidence is the "
                            "nearest-centroid relative distance heuristic."
                        ),
                        "output_dir": str(output_dir / representation / "hdbscan"),
                    }

            report["results"][representation] = representation_result

        report["elapsed_seconds"] = time.perf_counter() - started
        report["provenance"] = {
            "feature_metadata_sha256": sha256_file(
                feature_dir / "feature_metadata.json"
            ),
            "manifest_sha256": feature_report.get("manifest_sha256"),
            "split_metadata_sha256": feature_report.get("split_metadata_sha256"),
            "normalization_sha256": feature_report.get("normalization_sha256"),
            "model_config_sha256": feature_report.get("model_config_sha256"),
        }
        with (temporary / "clustering_comparison_report.json").open(
            "w",
            encoding="utf-8",
            newline="\n",
        ) as stream:
            json.dump(report, stream, indent=2, sort_keys=True, allow_nan=False)
            stream.write("\n")
        os.replace(temporary, output_dir)
    except Exception:
        if temporary.exists():
            shutil.rmtree(temporary)
        raise
    print(f"Clustering comparison complete: {output_dir}", flush=True)
    return report

# Concept Discovery Clustering

## Purpose

This pipeline consumes the float32 NPY arrays and CSV sample metadata produced by
Phase 5. It performs only unsupervised training-only scaling, PCA, and K-Means.

It does not extract features, train GeoConceptNet, evaluate test-set hyperparameters,
select prototypes, or fabricate concept names.

Feature extraction and clustering implementations are present in the repository.
Member 2's results record reports real clustering experiments, but the raw
Phase 5–8 artifacts are not present under `reports/concept_discovery` in this
checkout. The reported findings are therefore not independently reproducible
here and do not establish semantic concept validity. The synthetic tests below
verify implementation behavior only.

## Data leakage prevention

The implementation always:

1. Loads only the `train` split for `StandardScaler.fit`.
2. Fits PCA only on the scaled training features.
3. Fits K-Means only on the PCA-transformed training features.
4. Selects candidate configurations using training silhouette, training seed-stability
   ARI, and training Davies-Bouldin index only.
5. Loads validation features only after the selected training-fitted model is fixed;
   validation metrics are post-selection descriptive evaluation.
6. Loads test features only after selection and uses them for assignment only.
7. Never calls `.fit`, `.fit_transform`, or `.fit_predict` on validation or test rows.

Validation and test feature arrays are not loaded until the model configuration is
selected and refitted on training features. Test assignments are written only after
that point; test features are not passed to clustering metrics or stability fitting.

## Assignment confidence

The assignment-confidence column is a heuristic distance margin, not a calibrated
probability. It is computed as `(d2 - d1) / d2`, where `d1` is the nearest cluster
center distance and `d2` is the second-nearest. Equal or zero distances score `0`;
zero nearest distance with a positive second distance scores `1`. Nonfinite,
negative, or insufficient cluster distances raise explicit errors. The score is
bounded to `[0,1]` and is not evidence of class probability or semantic validity.

## Algorithm scope

The current implementation provides K-Means. The implementation supports K-Means, Gaussian Mixture Models, and HDBSCAN.
Member 2's final results record reports an algorithm comparison and a downstream
K-Means configuration. The raw comparison artifacts are not included in this
checkout, so those results are recorded as reported rather than independently
reproduced or newly validated here.

## Metrics

Training-fitted candidates report:

- inertia;
- silhouette score;
- Davies-Bouldin index;
- Calinski-Harabasz score;
- deterministic sample count used for metric evaluation;
- stability across multiple seeds using mean/minimum Adjusted Rand Index.

The training-only selection order is highest training silhouette, then highest
mean training seed-stability ARI, then lowest training Davies-Bouldin index.
Validation metrics are recorded once for the selected model and cannot change
candidate validity or selection. Test data do not contribute metrics or selection.

Silhouette uses a deterministic sample of at most 5,000 rows by default. The sample
is selected without replacement with the candidate seed. Davies-Bouldin and
Calinski-Harabasz currently use the same deterministic metric sample for consistency.

## Synthetic tests

Unit tests use known three-cluster synthetic arrays only. They verify shapes,
reproducibility, training-only fitting, invalid input handling, alignment, assignment,
and artifact round trips. Synthetic outputs are implementation tests, not learned
concept evidence.

## Real clustering command

The extraction and clustering code is implemented. A new real run requires
provenance-compatible feature artifacts; the supplied release checkpoint's
manifest/split/normalization hashes currently mismatch the verified artifacts.
Do not use that checkpoint for a current-data concept run without resolving the
mismatch and validating the feature provenance.

```powershell
.\.venv\Scripts\python.exe .\scripts\run_concept_clustering.py --feature-dir .\reports\concept_discovery\geoconceptnet_features --output-dir .\reports\concept_discovery\kmeans --representation fused --cluster-counts 4 6 8 10 12 16 --pca-components 32 48 64 --stability-seeds 20261214 20261215 20261216 --seed 20261214 --n-init 20 --metric-sample-size 5000
```

## Synthetic benchmark

```powershell
.\.venv\Scripts\python.exe .\scripts\benchmark_concept_clustering.py
```

## Phase 9B algorithm comparison

The Phase 9B comparison supports K-Means, Gaussian Mixture Models (GMM), and
scikit-learn's HDBSCAN implementation. No additional dependency is required:
scikit-learn 1.10 exposes `sklearn.cluster.HDBSCAN`.

All three models fit only the training features. Scaling and PCA are fit only
on training rows. K-Means and GMM predict validation/test rows without refitting.
HDBSCAN has no standard out-of-sample predict API in this environment, so
validation/test assignment uses the nearest fitted non-noise training centroid.
That HDBSCAN assignment is a deterministic extension, not a calibrated HDBSCAN
noise probability.

The installed scikit-learn 1.10 `HDBSCAN` constructor has no `prediction_data`
option and the fitted estimator exposes `fit`/`fit_predict` only, not
`approximate_predict`. Therefore native HDBSCAN out-of-sample prediction could
not be implemented. Centroid assignment is explicitly reported as an
approximation. Training HDBSCAN labels retain `-1` as the noise label.

HDBSCAN label `-1` means training noise. Training noise rate and membership
probabilities are reported. Out-of-sample HDBSCAN confidence is the centroid
relative-distance heuristic and must not be interpreted as cluster probability
or semantic validity.

GMM maximum posterior component probability is reported as confidence. It is a
model posterior, not an experimentally calibrated probability or a measure of
concept meaning.

Comparison execution:

```powershell
.\.venv\Scripts\python.exe .\scripts\run_concept_clustering_comparison.py --feature-dir .\reports\concept_discovery\geoconceptnet_features --output-dir .\reports\concept_discovery\clustering_comparison --representations fused spectral_embeddings aligned_spatial_tokens spatial_features spectral_features transformer_features band_attention spatial_attention --algorithms kmeans gmm hdbscan --cluster-counts 4 6 8 10 12 16 --pca-components 32 48 64 --stability-seeds 20261214 20261215 20261216 --hdbscan-min-cluster-sizes 5 10 20 --seed 20261214
```

Synthetic fixtures may use this command only for implementation verification.
Real output requires Member 1's strict checkpoint, real Phase 5 feature artifacts,
and approved provenance.

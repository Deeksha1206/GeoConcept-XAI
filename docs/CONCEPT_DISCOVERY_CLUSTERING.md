# Concept Discovery Clustering

## Purpose

This pipeline consumes the float32 NPY arrays and CSV sample metadata produced by
Phase 5. It performs only unsupervised training-only scaling, PCA, and K-Means.

It does not extract features, train GeoConceptNet, evaluate test-set hyperparameters,
select prototypes, or fabricate concept names.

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

## Algorithm scope

The current implementation provides K-Means. The repository methodology
(`RESEARCH_METHODOLOGY.md`, section 4, “Discover and validate concepts”) asks the
team to choose an approach after inspecting data and representations and does not
name Gaussian Mixture Models or HDBSCAN. The Member 2 responsibility brief did list
both as requested methods. Whether they are mandatory comparisons or optional
experiments therefore remains a team decision; neither is silently treated as
completed or removed from the research scope here.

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

After real Phase 5 feature extraction exists:

```powershell
.\.venv\Scripts\python.exe .\scripts\run_concept_clustering.py --feature-dir .\reports\concept_discovery\geoconceptnet_features --output-dir .\reports\concept_discovery\kmeans --representation fused --cluster-counts 4 6 8 10 12 16 --pca-components 32 48 64 --stability-seeds 20261214 20261215 20261216 --seed 20261214 --n-init 20 --metric-sample-size 5000
```

## Synthetic benchmark

```powershell
.\.venv\Scripts\python.exe .\scripts\benchmark_concept_clustering.py
```

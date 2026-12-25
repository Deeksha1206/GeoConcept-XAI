# Concept Discovery Prototype Selection

## Purpose

This pipeline consumes Phase 5 float32 feature arrays and Phase 6 clustering artifacts.
It ranks training samples by Euclidean distance to fitted K-Means centers in the fitted
PCA feature space, generates descriptive spectral and spatial summaries, and writes
machine-readable prototype metadata.

It does not assign semantic concept labels. Any future labels require an explicit
human annotation protocol and disagreement/confidence recording.

## Prototype selection

Training features are transformed using the fitted training-only StandardScaler and
PCA parameters stored in `fitted_clustering.npz`. The ranking is:

1. Select only rows whose training cluster assignment equals the target cluster.
2. Compute Euclidean distance to the fitted cluster center.
3. Sort by distance ascending.
4. Break ties by `feature_row_index`, then relative TIFF path.
5. Return the configured number of prototypes.

Validation and test samples are never considered by prototype ranking.

## Algorithm compatibility

Prototype selection accepts backward-compatible K-Means artifacts and the
algorithm-aware GMM/HDBSCAN artifact contract. GMM component means and HDBSCAN
non-noise centroid centers are transformed through the same training-fitted
scaler/PCA state. HDBSCAN label `-1` is treated as noise and is excluded from
concept prototypes, class associations, spectral summaries and consistency
metrics. All-noise HDBSCAN artifacts stop safely with an explicit error.

## Interpretation enhancements

Each concept record includes:

- representative rank and `1 / (1 + distance_to_center)` selection score;
- original TIFF row identifiers and source SHA-256;
- RGB pseudoimage metadata;
- raw mean, standard deviation, minimum and maximum per approved band;
- training-fitted normalized mean for the first prototype;
- class counts, proportions, dominant class and class purity;
- feature dispersion and representative pairwise distance metrics;
- prototype cluster coverage;
- missing or invalid satellite patch records.

Class associations are descriptive and do not make an unsupervised concept
semantically meaningful. A dominant class is not evidence of causality or
semantic validity.

The prototype consistency formulae are:

- center dispersion mean: mean Euclidean distance from cluster members to the
  fitted algorithm reference center;
- representative pairwise distance mean: mean Euclidean distance between
  selected representative vectors in the fitted PCA representation;
- cluster sample coverage: concept training sample count divided by all
  training sample count;
- spectral variability: population standard deviation over prototype samples
  and spatial pixels, reported separately for each band.

## Visualization outputs

SVG outputs require no additional plotting dependency:

- representative RGB patch grid;
- spectral mean with per-band variability lines;
- concept-to-class proportion heatmap;
- cluster size chart;
- prototype consistency chart;
- data-derived spatial variance map.

## Spectral summaries

The Sentinel-2 band order is fixed as:

`B01, B02, B03, B04, B05, B06, B07, B08, B8A, B09, B10, B11, B12`

Original TIFF values are reported in their original uint16 pixel scale. Normalized
values are reported separately using the saved training-fitted per-band z-score
parameters. Original and normalized values are never presented as interchangeable.

RGB pseudoimages use TIFF bands 4, 3, 2 as R, G, B. Display colors use independent
2nd/98th percentile clipping per band.

## Spatial localization

The implementation writes a data-derived spectral-variance spatial map using the 13
source bands. It is a descriptive proxy and not model attention or a learned
attribution map.

## Outputs

The run produces:

- `prototypes.json`: machine-readable cluster/prototype/spectral metadata;
- `cluster_sizes.csv`;
- `prototype_grid.svg`;
- `cluster_<id>_spectral_profile.svg`;
- `cluster_sizes.svg`;
- `cluster_<id>_prototype_<n>.ppm`;
- `cluster_<id>_prototype_<n>_spatial.svg`.

## Synthetic benchmark

```powershell
.\.venv\Scripts\python.exe .\scripts\benchmark_concept_prototypes.py
```

## Real prototype command

After real Phase 5 feature extraction and Phase 6 clustering are available:

```powershell
.\.venv\Scripts\python.exe .\scripts\run_concept_prototypes.py --feature-dir .\reports\concept_discovery\geoconceptnet_features --clustering-dir .\reports\concept_discovery\kmeans --output-dir .\reports\concept_discovery\prototypes --representation fused --prototype-count 5
```

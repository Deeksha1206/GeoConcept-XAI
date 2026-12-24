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

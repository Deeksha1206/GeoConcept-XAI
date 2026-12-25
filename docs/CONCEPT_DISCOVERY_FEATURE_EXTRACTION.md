# Concept Discovery Feature Extraction

## Purpose

This interface extracts model representations from a trained GeoConceptNet checkpoint.
It does not cluster features, discover concepts, or inspect the test split for method
selection.

The supplied release checkpoint evaluated for this project had recorded
manifest, split-metadata, and normalization hashes that do not match the current
verified data. The strict concept-integration loader must not treat it as a
provenance-compatible real feature source. Checkpoint weights are excluded from
Git; the release path exists only when the archive is locally extracted. No
Phase 5 feature arrays are present in this checkout. Member 2's reported
experiments are documented separately, but their raw outputs are not available
here for independent reproduction.

An untrained or synthetic checkpoint is valid only for shape, determinism, and CPU
smoke tests. It must not be presented as learned concept evidence.

## Representations

The forward pass is requested with `return_features=True`. The implementation exports:

| Name | Construction | Shape per sample |
|---|---|---:|
| `fused` | mean of fused token embeddings | 64 |
| `spectral_embeddings` | mean of spectral token embeddings | 64 |
| `aligned_spatial_tokens` | mean of aligned spatial token embeddings | 64 |
| `spatial_features` | global mean of 96-channel spatial feature maps | 96 |
| `spectral_features` | spatial mean and flatten of the 16x13 grid | 208 |
| `transformer_features` | mean of post-Transformer token embeddings | 64 |
| `band_attention` | spatial mean of band attention | 13 |
| `spatial_attention` | spatial mean of spatial attention | 1 |

Band and spatial attention tensors are diagnostic metadata, not validated explanations.

## Real execution

First obtain a trained GeoConceptNet `.pt` checkpoint whose architecture,
manifest, split-metadata, and normalization provenance pass the strict
integration checks. The currently supplied release checkpoint does not meet
the current data-provenance checks. After a compatible checkpoint is available,
run:

```powershell
.\.venv\Scripts\python.exe .\scripts\extract_geoconceptnet_features.py --checkpoint C:\path\to\member1\best_checkpoint.pt --batch-size 8 --cpu-threads 4 --seed 20261214
```

Do not begin real extraction until preprocessing verification passes and the checkpoint
architecture/provenance checks succeed. The current default output directory is:

`reports/concept_discovery/geoconceptnet_features/`

## Output contract

Each split receives a directory containing one float32 `N x D` NPY memmap per
representation and a `sample_metadata.csv` mapping every row to the manifest path,
class label, split name, source SHA-256, and component ID.

`feature_metadata.json` records:

- checkpoint path and SHA-256;
- checkpoint epoch and validation metadata;
- model and model-config SHA-256;
- manifest, split metadata, and normalization SHA-256;
- seed, threads, batch size, software versions;
- split counts and each tensor shape.

## Phase 9A efficiency and validation

Real extraction builds one manifest index keyed by split before batching. This avoids
repeated filtering of the 27,000-row manifest and repeated slicing of a full
manifest for every batch. The index preserves manifest order, rejects duplicate
sample paths, missing split entries, and divided geographic components.

Feature loading uses NumPy memory mapping and copies an array once only when a
materialized float32 array is required. The training/development degeneracy check
uses exact float32 column range checks instead of a full SVD-based matrix rank.
For the former rank check, the scientifically relevant 0 `< rank` condition was
only the all-equal-row case; the exact per-column range check rejects that case
without a large SVD. It does not verify full column rank and does not replace PCA
or dimensionality analysis.

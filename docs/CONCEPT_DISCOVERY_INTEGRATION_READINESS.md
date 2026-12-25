# Concept Discovery Checkpoint Integration Readiness

## Checkpoint and current availability

Real concept extraction requires a selected validation checkpoint written by
`save_checkpoint()` in `src/geoconcept_xai/training/geoconceptnet.py`, with
metadata matching the current verified data.

Expected file name:

`best_checkpoint.pt`

Preferred location:

`reports/geoconceptnet/<member_1_run_directory>/best_checkpoint.pt`

The supplied release checkpoint evaluated for this project was located at
`artifacts/geoconceptnet_release/GeoConceptNet_Release/best_checkpoint.pt`.
Its weights are excluded from Git and are present only when the release archive
is locally extracted. It loads strictly into the current architecture, but its
manifest, split-metadata, and normalization hashes mismatch the current
verified artifacts. It is not provenance-compatible input for the strict
concept integration path. The latest known attempt report is under
`reports/geoconceptnet/run_seed_20261214_attempt3/`; the complete source run
directory and a matching checkpoint must be supplied before real feature
extraction can pass readiness.

The checkpoint must contain:

- `model_name == "GeoConceptNet"`;
- exact `model_config`;
- a strict-compatible `model_state_dict`;
- positive `epoch` and validation results;
- training metadata matching Member 1's `save_checkpoint()` schema, including:
  - non-empty `experiment_name`;
  - integer `seed`;
  - `manifest_sha256`;
  - `split_metadata_sha256`;
  - `normalization_sha256`;
  - `model_config_sha256`;
  - `split_designation`;
  - non-empty `geographic_split_caveat`;
  - fixed `class_names` order;
  - `parameter_count` matching the loaded architecture.

The feature-extraction loader calls the same strict validator used by the
readiness command. It rejects absent or incomplete training metadata and any
provenance, architecture, normalization, class-order, or Sentinel-2 band-order
mismatch. The extraction command has no option to disable these checks.

Unit tests build temporary synthetic checkpoint fixtures with explicit
`synthetic-unit-test-only` metadata. Those fixtures test validation behavior
only; they are not written to experiment output directories and are not trained
models or research evidence. The readiness verifier retains an explicit
metadata-free test mode for isolated synthetic tests; the feature-extraction
loader never enables it.

## Compatibility checks

The integration verifier checks:

1. checkpoint path and SHA-256;
2. strict CPU checkpoint loading;
3. exact GeoConceptNet architecture compatibility;
4. 13 input bands and 10 classes;
5. Sentinel-2 channel order;
6. EuroSAT-MS class order;
7. manifest and split counts;
8. normalization provenance;
9. model configuration provenance;
10. presence of real Phase 5/6/7 artifacts.

## End-to-end procedure

The real procedure is intentionally staged:

```powershell
.\.venv\Scripts\python.exe .\scripts\verify_concept_checkpoint_integration.py --checkpoint C:\path\to\member1\best_checkpoint.pt
```

Then, after readiness passes and real feature output is explicitly authorized:

```powershell
.\.venv\Scripts\python.exe .\scripts\extract_geoconceptnet_features.py --checkpoint C:\path\to\member1\best_checkpoint.pt --batch-size 8 --cpu-threads 4 --seed 20261214
```

Then:

```powershell
.\.venv\Scripts\python.exe .\scripts\run_concept_clustering.py --feature-dir .\reports\concept_discovery\geoconceptnet_features --output-dir .\reports\concept_discovery\kmeans --representation fused --cluster-counts 4 6 8 10 12 16 --pca-components 32 48 64 --stability-seeds 20261214 20261215 20261216 --seed 20261214 --n-init 20 --metric-sample-size 5000
```

Then:

```powershell
.\.venv\Scripts\python.exe .\scripts\run_concept_prototypes.py --feature-dir .\reports\concept_discovery\geoconceptnet_features --clustering-dir .\reports\concept_discovery\kmeans --output-dir .\reports\concept_discovery\prototypes --representation fused --prototype-count 5
```

## Leakage controls

- Feature extraction reads the approved manifest and fixed train-fitted normalization.
- Scaling and PCA fit only on training features.
- K-Means fits only on training features.
- Candidate selection uses training-only metrics and training-only seed stability.
- Validation features are loaded after selection for reporting/evaluation only.
- Test features are loaded after selection for assignment only.
- Prototype selection reads only training cluster assignments.

## Status at Phase 8

Real downstream stages require explicit `synthetic_output` provenance. Synthetic
fixtures carry a nonempty `synthetic_reason`, propagate that origin through Phases 6–8B,
and are rejected by real integration readiness and CAV execution. Real Phase 5 artifacts
are rechecked against the current verified manifest, train-only normalization, model
configuration, and strict checkpoint metadata before downstream processing.

The implementation is ready for provenance-compatible inputs. The supplied
release checkpoint is not compatible with the current verified manifest and
normalization. No real Phase 5 feature arrays, Phase 6 clustering artifacts, or
prototype artifacts are present under `reports/concept_discovery` in this
checkout. Member 2's results document prior experiments, but their raw outputs
are unavailable here for independent reproduction. Real integration remains
blocked until a matching checkpoint and the required provenance-verified
artifacts are available.

The known floating-point geometry serialization discrepancy must remain documented.
It does not change split assignments, source TIFF inventories, or preprocessing hashes,
and neither the split nor normalization artifacts should be regenerated.

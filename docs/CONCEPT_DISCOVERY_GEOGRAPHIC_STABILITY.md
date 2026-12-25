# Geographic Concept Stability

## Scope and input contract

This Phase 8B analysis consumes the Phase 5 training representation and the
selected Phase 6 K-Means artifacts. It verifies the feature provenance hashes,
training-row alignment against the approved split manifest, assignment-row
alignment, and the saved Phase 6 scaler/PCA contract before analysis. It loads
training features only. Validation and test feature arrays are not read.

The K-Means count and PCA dimension are fixed from the Phase 6
training-selected configuration. Phase 8B does not search candidates or tune
against validation/test data. For each seed run, the scaler, PCA, and K-Means
are fit on all training features. Spatial resampling selects whole verified
`component_id` groups without replacement, refits all three transformations
only on those training groups, then predicts the same complete training sample
set in every run.

The existing geographic metadata does not define named ecological regions or
independent source scenes. Accordingly:

- `component_id` is reported as the approved split's connected spatial-group
  unit, not as an independent scene or a formal region.
- `utm_zone` is used as a descriptive geographic stratum. It is a projection
  zone, not a semantically uniform region.
- Missing identifiers, row mismatches, empty groups, and unusable resamples
  raise explicit errors. Low-support geographic strata are reported rather
  than omitted.

## Metrics

- **Adjusted Rand Index (ARI):** permutation-invariant pairwise partition
  agreement adjusted for chance. `1` means identical partitions; values near
  `0` are chance-level agreement; negative values are below chance.
- **Normalized Mutual Information (NMI):** permutation-invariant shared
  information normalized to `[0, 1]`; `1` means identical partitions and `0`
  means no shared information. The averaging rule is recorded in the report.
- **Hungarian-aligned per-concept Jaccard:** cluster IDs have no fixed meaning
  across runs. A maximum-overlap assignment maps each run's IDs to Phase 6
  reference IDs on the common training samples. Per-concept intersection over
  union then identifies concepts that may be unstable even when aggregate
  agreement is high. ARI and NMI themselves require no label alignment.

The configured Jaccard threshold flags candidate instability; the configured
minimum sample count/fraction flags underrepresented candidate concepts.
Threshold flags are diagnostics, not significance tests or scientific
acceptance criteria.

## Geographic distribution versus instability

`utm_zone_cluster_distribution.csv` and
`component_cluster_distribution.csv` describe the Phase 6 reference assignment
composition by existing geographic metadata. Differences between strata may
reflect class/sample composition, unequal support, or projection-zone
boundaries; they are not, on their own, evidence that the learned concepts
changed. Seed and spatial-resampling ARI/NMI/Jaccard measure assignment
stability separately. This analysis does not establish unseen-region
generalization or source-scene independence.

## Outputs

The output directory contains:

- `geographic_stability_report.json`: config, provenance, split scope,
  aggregate metrics, thresholds, flags, and software versions.
- `random_seed_runs.csv` and `spatial_resampling_runs.csv`: per-run agreement,
  alignment, and sample/group counts.
- `concept_stability.csv`: per-concept size, geographic coverage, Jaccard
  summaries, and diagnostic flags.
- `utm_zone_cluster_distribution.csv` and
  `component_cluster_distribution.csv`: full descriptive composition,
  including low-support flags.
- `common_training_assignments.npz` and
  `common_training_sample_ids.csv`: predictions and their ordered sample IDs
  for auditing common-sample comparisons.

Output creation is deterministic for fixed inputs, config, and software
environment. Existing output directories are never overwritten.

## Synthetic tests

Tests use temporary generated features and the verified manifest only to
exercise row alignment and geography fields. They do not use a trained
GeoConceptNet checkpoint or produce research findings. Synthetic reports are
implementation checks, not scientific evidence.

## Real-run status and command

Member 2's results record reports geographic concept-stability experiments.
The underlying Phase 5/6 outputs are not present under
`reports/concept_discovery` in this checkout, so those results are not
independently reproducible here. A new real run requires provenance-compatible
feature and clustering artifacts; the supplied release checkpoint currently
has mismatched manifest/split/normalization hashes and must not be treated as
validated input for the current data.

```powershell
.\.venv\Scripts\python.exe .\scripts\run_geographic_concept_stability.py --feature-dir .\reports\concept_discovery\geoconceptnet_features --clustering-dir .\reports\concept_discovery\kmeans --output-dir .\reports\concept_discovery\geographic_stability --config .\configs\geographic_concept_stability.json --representation fused
```

The default analysis performs three full-training seed fits and five 80%
component-subset fits (each followed by prediction over the same training
samples). On a CPU laptop, allow roughly 1–5 minutes for the default 18,796
training rows and a few hundred MB of peak working memory; actual runtime
depends on selected `k`, PCA dimension, number of training components,
scikit-learn/BLAS build, and CPU.

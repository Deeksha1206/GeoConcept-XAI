# Concept Activation Vectors

Phase 8C implements training-only CAV fitting and logit directional-derivative
measurement. It requires the real, strictly validated trained GeoConceptNet
checkpoint and matching Phase 5 and Phase 6 artifacts. Synthetic unit fixtures
exercise only the classifiers, component split, and analytical gradient
contract; no synthetic checkpoint is accepted by the execution command.

## Representation and prediction pathway

The CAV activation is `transformer_features`: Phase 5 stores the mean of
GeoConceptNet's post-Transformer `spatial_tokens`. The model uses that same
mean-pooled 64-dimensional tensor as the input to its classifier in evaluation
mode. Phase 6 assignments select positive training samples; Phase 6 may have
clustered a different configured representation, but the selected samples'
CAVs are fit in `transformer_features` and retain their verified sample IDs.

For a discovered cluster, positives are its Phase 6 training assignments and
negatives are other training assignments. Each seed divides verified
`component_id` groups into disjoint fit and evaluation partitions. A balanced
subset is sampled within each partition. Standardization and the logistic
classifier are fit on the fit components only; evaluation components do not
overlap geographically or by sample identity. Insufficient partitions are
reported with an explicit reason.

The binary linear classifier is

`z = w_s^T ((a - mu) / sigma) + b`,

where `a` is the pooled activation. Its direction in the original activation
coordinates is `w = w_s / sigma`; the output CAV is the unit vector `w / ||w||`,
oriented toward the positive cluster class. Held-out balanced accuracy,
accuracy, precision, recall, F1, and ROC-AUC describe classifier separability;
they do not establish that a cluster is semantically valid.

## Directional derivatives and TCAV-style score

For model logit `f_c` and pooled activation `a`, the directional derivative is
`D_v f_c(a) = grad_a f_c(a) dot v`. The implementation obtains gradients from
the actual GeoConceptNet forward pass with `return_features=True`. Since
`a = mean_t z_t` for post-Transformer tokens `z_t`, the derivative with respect
to a common shift of every token is
`sum_t grad_{z_t} f_c dot v`, which is the same pooled-activation derivative.
The actual forward pooled activation is checked against the selected Phase 5
`transformer_features` before reporting a derivative.

The per-class TCAV-style sensitivity is the fraction of held-out, concept-
positive training samples whose logit directional derivative is positive.
Scores are reported for all model output classes and are accompanied by
directional-derivative means. Matched-size random pseudo-label controls are
fit on the same fit/evaluation component partitions and scored on the same
held-out concept-positive images. They are descriptive controls, not a
significance test.

Multiple deterministic seeds produce independent CAV fits. Mean and minimum
pairwise cosine similarities measure direction agreement; these values are
undefined if fewer than two CAVs were successfully fit. Configured reliability
thresholds are screening flags, not validated scientific criteria.

## Leakage and limitations

- The module reuses Phase 8B's manifest, provenance, sample identity, and
  training-assignment validation. The supplied checkpoint is strictly loaded
  with required training metadata and must match the Phase 5 checkpoint hash.
- Only Phase 5 training activations, Phase 6 training assignments, and images
  from held-out geographic groups within the training partition are used.
  Validation and test feature arrays and samples are not used.
- Geographic groups derive from the approved manifest's `component_id`.
  Reusing a different spatial unit or making a group split is not allowed.
- CAV separability and TCAV sensitivity are neither causal effects nor proof
  of explanation faithfulness. Results can vary with clusters, seed, sample
  selection, and the checkpoint. Random controls do not establish statistical
  significance, and class logits are not probabilities.
- The supplied release checkpoint is not provenance-compatible with the
  current verified manifest and normalization, and no Phase 5/6 feature or
  clustering artifacts are present in this checkout. Member 2's results record
  reports CAV experiments, but the raw outputs are unavailable here for
  independent reproduction. Those reported results do not establish semantic
  validity, causality, or general explanation faithfulness.

## Configuration and execution

The default configuration is [concept_cav.json](../configs/concept_cav.json).
It specifies three seeds, component-held-out evaluation, a minimum class
support, two random controls per seed, CPU gradient batch size, classifier
thread count and deterministic PyTorch execution, classifier regularization,
and descriptive reliability thresholds. A concept subset can
be requested with `cluster_ids`; by default all Phase 6 clusters are handled.

After a provenance-compatible trained checkpoint and Phase 5/6 artifacts pass
the strict integration checks, execute from the repository root in PowerShell:

```powershell
.\.venv\Scripts\python.exe scripts\run_concept_cavs.py `
  --feature-dir reports\concept_discovery\features `
  --clustering-dir reports\concept_discovery\clusters `
  --checkpoint checkpoints\geoconceptnet_best.pt `
  --config configs\concept_cav.json `
  --output-dir reports\concept_discovery\cavs
```

The command refuses to overwrite an existing output directory. It writes:

- `cav_report.json`: strict provenance, per-seed classifier metrics, geographic
  fold IDs, TCAV-style sensitivity, controls, stability, and limitations.
- `cav_directions.npz`: normalized CAVs and random-control CAVs, indexed by
  concept and seed.
- `cav_sample_membership.csv`: sample identities, source hashes, component
  IDs, split roles, and positive/negative or random-control assignment.

Runtime depends on the number of clusters and seeds, evaluation-positive
counts, gradient batch size, and CPU. Gradient work scales approximately with
the number of held-out concept-positive samples times the number of output
classes; the implementation runs a gradient pass per class for each batch.

A synthetic architecture-only benchmark on the current CPU, using an
untrained GeoConceptNet, random inputs, four samples per batch, three
directions, ten output classes, and four PyTorch threads, measured a median of
0.074 seconds per batch. With the verified manifest's 18,796 training rows,
three seeds, and a 25% component holdout, linear extrapolation estimates about
4.4 minutes for gradient computation alone. This is not a checkpoint-backed
measurement; TIFF reads, artifact validation, classifier fitting, differences
in component sizes, and hardware load are excluded. Treat it as a rough lower
bound, not a runtime guarantee; measure a small real run before planning the
full experiment.

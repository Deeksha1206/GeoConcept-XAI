# Proposed research methodology

## Status

This document defines the research workflow. Dataset auditing, the approved spatially separated sample-level split, train-only preprocessing, and the conventional CNN baseline are implemented and recorded. GeoConceptNet's architecture and training pipeline are implemented; a supplied trained release checkpoint has also been evaluated against the current test rows without retraining. Its manifest, split-metadata, and normalization hashes mismatch current verified artifacts, so those metrics are unverified and are not a verified held-out estimate or controlled comparison. Concept-discovery and explanation components are implemented, and Member 2/selected explainability experiments are documented; raw concept artifacts are absent from this checkout, and these experiments do not establish semantic concept validity or general explanation faithfulness. Counterfactual generation remains unimplemented.

## Research questions

1. Does a compact spectral-spatial classifier improve on an appropriate simple baseline under geographically separated evaluation?
2. Can candidate model concepts be identified and shown to be coherent and stable across runs and regions?
3. Do model explanations reflect behavior under carefully designed perturbation or ablation checks?
4. Can counterfactual examples change model outputs while remaining valid and plausible under task-specific constraints?
5. How do predictive and explanatory properties vary across held-out geographic areas?

These are questions, not assumed outcomes.

## Candidate workflow

### 1. Audit and define the task

Select a dataset only after reviewing source, access terms, spatial and spectral metadata, labels, coverage, and known limitations. Define prediction unit, target classes or outputs, exclusions, and geographic unit. See [Dataset audit plan](DATASET_AUDIT_PLAN.md).

### 2. Establish split and preprocessing before fitting

Create train/validation/test partitions by geographic groups or spatial blocks suitable for the data, with a documented buffer or separation strategy where appropriate. Keep nearby or overlapping patches from crossing partitions. Fit learned preprocessing statistics on training data only, then apply those fixed parameters to validation and test data. Save split IDs and preprocessing provenance.

For the current EuroSAT-MS workflow, use the approved manifest, never recreate the assignments. Stream the original 64x64x13 uint16 TIFFs and apply per-band global z-score normalization using training-pixel means and population standard deviations only. Preserve zeros because no explicit NoData tags or masks were found. Apply the saved training parameters unchanged to validation and test. Do not assume the TIFFs embed spectral band names or a fixed reflectance scale.

The split is designated `spatially_separated_sample_level`; it is not source-scene-independent and is not a contiguous unseen-region holdout. Random pixel or patch splits alone are not sufficient evidence of geographic generalization when spatial autocorrelation is present.

### 3. Train compact baselines

Begin with a simple reference method and a small spectral-spatial candidate. The conventional EuroSAT-MS CNN baseline uses all 13 channels, three Conv-BatchNorm-ReLU-MaxPool stages with widths 8/16/32, global average pooling, dropout, and a 10-class linear head. Its seed, batch size, AdamW and cross-entropy settings, CPU thread count, epoch limit, and early-stopping rule are recorded in [baseline_cnn.json](../configs/baseline_cnn.json). The separate GeoConceptNet architecture is defined in [geoconceptnet.json](../configs/geoconceptnet.json) and described in [System architecture](SYSTEM_ARCHITECTURE.md). It combines a per-pixel 1D spectral CNN with band attention, a lightweight residual spatial encoder with spatial attention, gated bidirectional cross-attention, and a Transformer encoder over aligned 16x16 spatial tokens. A supplied release checkpoint has weights for this architecture, but it was not retrained for the current evaluation. The synthetic forward/backward benchmark is not a training result. Attention weights are not treated as validated explanations.

Record seeds, configuration, software versions, hardware, runtime, and model-selection rule. For future GeoConceptNet experiments, use the same approved split and train-only normalization, select checkpoints using validation only, and reserve the test split for one final evaluation after model selection. Do not tune against test results. The supplied release checkpoint has a current-row evaluation documented in [GeoConceptNet evaluation](GEOCONCEPTNET_EVALUATION.md), but its provenance mismatches prevent interpreting those metrics as verified held-out performance.

### 4. Discover and validate concepts (implementation present; evidence limited)

Feature extraction, clustering, prototype selection, CAV/TCAV-style analysis, and geographic stability components are implemented. [Member 2's final results](MEMBER2_FINAL_RESULTS.md) records real experimental findings, but the raw Phase 5–8 outputs are not present in this checkout and have not been independently reproduced here. Treat groups as candidate concepts: the reported metrics do not establish semantic validity or causality. Follow-up work should evaluate coherence, coverage, seed/sample sensitivity, and geographic stability from provenance-compatible artifacts. Where human naming is used, record the annotation procedure and disagreement rather than presenting labels as objective ground truth.

### 5. Generate and evaluate explanations

Choose explanation methods suited to the model and prediction task. Define what evidence a method is intended to explain. Assess faithfulness with suitable deletion/insertion, ablation, or controlled perturbation tests, while noting that perturbations can create out-of-distribution inputs. Compare methods only under a consistent evaluation protocol; do not infer faithfulness from attractive visualizations.

### 6. Study counterfactuals

Define the counterfactual target and distance/minimality measure before evaluation. Enforce data validity and task-specific spectral and spatial constraints; state which constraints are empirical versus assumed. Measure target-change success, magnitude of change, validity, and plausibility using declared checks. Include failed or infeasible cases to avoid selection bias. A model counterfactual is not automatically a causal or actionable real-world intervention.

### 7. Preserve evidence in the graph (storage implemented; completeness unvalidated)

The repository implements SQLite tables and registration functions for datasets, splits, models, runs, artifacts, metrics, geographic results, calibration, uncertainty, and typed evidence links. The API exposes run/evidence records. This provides provenance storage, not proof that every research claim is completely or correctly represented. Audit graph coverage and relationship semantics before treating the graph as a validated knowledge representation; retain portable exports where feasible.

### 8. Assess geographic reliability

Report test performance by geographic holdout and relevant subgroups, with uncertainty intervals or repeated-region estimates where the sample design supports them. Examine prediction confidence/calibration only with a declared method. Evaluate explanation/concept stability across regions separately from predictive performance. Do not pool all regions in a way that hides failures or unequal sample support.

## Reproducibility record

For each experiment, preserve dataset source/version and license, split manifest, preprocessing settings, code revision, dependency versions, configuration, random seeds, hardware, runtime, checkpoint identity, evaluation scripts, and outputs. Protect private data and secrets. Keep test-set use auditable.

## Research risks and mitigations

| Risk | Why it matters | Planned mitigation |
|---|---|---|
| Geographic leakage | Neighboring or overlapping samples can make evaluation optimistic | Split by spatial groups/blocks; inspect overlap and buffers; document split IDs |
| Concept instability | Concepts may depend on seed, region, or selected examples | Repeat discovery across seeds/splits; quantify consistency; label uncertainty |
| Counterfactual implausibility | Optimization may produce invalid spectra or unnatural spatial patterns | Define constraints and validity checks; include human/domain review if feasible; report failures |
| Explanation unfaithfulness | Plausible-looking attributions may not reflect model dependence | Use controlled perturbation/ablation checks and discuss their limitations |
| Preprocessing leakage or misregistration | Test statistics or misaligned bands distort findings | Fit transforms on training only; audit geospatial alignment and resampling |
| Dataset/label bias | Coverage and annotation may not represent the intended deployment region | Audit label provenance and geographic coverage; bound claims to observed data |
| CPU and memory limits | Large models or rasters can prevent reproducible runs | Start small; process windows/patches; profile and record resource use |

## Interpretation rule

Report negative, inconclusive, and failed experiments. Separate measured observations from interpretations and proposed future work. Do not claim causal explanation, geographic robustness, or real-world reliability unless the study design and evidence support that specific claim.

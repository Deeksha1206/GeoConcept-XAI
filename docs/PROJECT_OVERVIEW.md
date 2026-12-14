# Project overview

## Project identity

**GeoConcept-XAI** investigates explainable multispectral remote sensing through concept-based interpretation, counterfactual analysis, and geographic reliability assessment. The repository currently contains the audited EuroSAT-MS data protocol, a reproducible preprocessing pipeline, and a conventional CNN baseline; the proposed explainability system remains future work.

## Problem and motivation

Remote-sensing classifiers can use spectral measurements and spatial context in ways that are difficult to inspect. A prediction alone does not establish which evidence mattered, whether an explanation reflects the model's actual behavior, whether a proposed alternative is physically or contextually plausible, or whether the prediction generalizes to a new region. This project proposes a reproducible investigation of those questions.

## Objectives

1. Audit data and establish spatially defensible evaluation splits before model development.
2. Evaluate a compact spectral-spatial baseline with an intended 13-channel multispectral input, subject to dataset and sensor verification.
3. Explore concept discovery and measure semantic coherence and stability.
4. Study explanation faithfulness using suitable perturbation or ablation-based checks.
5. Generate or evaluate counterfactuals subject to validity, plausibility, and minimal-change constraints.
6. Connect claims to source samples and model versions through a provenance-aware evidence graph.
7. Assess predictive and explanatory reliability across geographic areas and relevant data subgroups.
8. Keep procedures and decisions reproducible on CPU-constrained hardware.

## Proposed modules and deliverables

| Module | Responsibility | Current status |
|---|---|---|
| Data audit and split | Verify source, bands, labels, geospatial metadata, and split feasibility | EuroSAT-MS v2 audited; approved spatially separated sample-level split and verification script are recorded |
| Data preparation | Preserve data lineage and fit normalization without leakage | Manifest-driven streaming loader and train-only per-band z-score configuration implemented |
| Classifier | Establish a conventional reference model | 13-band CNN baseline implemented, trained, and evaluated; it is not GeoConceptNet |
| Concept discovery | Find candidate model-relevant concepts and test stability | Proposed; not implemented |
| Explanations | Produce candidate explanations and evaluate faithfulness | Proposed; not implemented |
| Counterfactuals | Explore constrained changes and test plausibility | Proposed; not implemented |
| Evidence graph | Preserve relationships and provenance among evidence artifacts | Proposed; not implemented |
| Geographic reliability | Evaluate region-level generalization and uncertainty | Split limits are documented; broad unseen-region generalization is not established |

## Proposed input and model, in brief

The selected EuroSAT-MS v2 samples are 13-band, 64x64 TIFFs. The project uses the documented Sentinel-2 MSI channel sequence, while noting that TIFF band descriptions do not embed band identities. The current reference model is a conventional CNN. A separate spectral encoder followed by spatial feature extraction remains the proposed GeoConceptNet direction; design alternatives and safeguards are described in [System architecture](SYSTEM_ARCHITECTURE.md).

## Scope boundaries

The current implementation covers data verification, manifest-driven normalization, and a conventional CNN baseline. It does not implement concept discovery, explainability, counterfactual intelligence, an evidence graph, or a validated broad geographic generalization study. Baseline measurements are specific to the recorded split and run.

## Constraints

- Development target: Windows, Python 3.14, CPU-only environment with approximately 15 GB RAM.
- Prefer small models, modest image patches, controlled data loading, and staged experiments.
- Record the actual runtime platform and hardware for each run; the baseline environment record reports an Intel processor and no CUDA device.
- Retain the source archive and original imagery locally; do not commit them.

## Open decisions

Future decisions include the GeoConceptNet model variant, concept discovery approach, counterfactual representation and constraints, graph schema/storage, explanation and reliability metrics, compute/time budget, and acceptance thresholds. The current dataset, task labels, channel convention, spatial split, and preprocessing are recorded in the corresponding artifacts.

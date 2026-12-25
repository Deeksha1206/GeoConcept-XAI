# Project overview

## Project identity

**GeoConcept-XAI** investigates explainable multispectral remote sensing through concept-based interpretation, counterfactual analysis, and geographic reliability assessment. The repository includes the audited EuroSAT-MS protocol, reproducible preprocessing, a conventional CNN baseline, GeoConceptNet, concept-discovery and explanation implementations, and SQLite evidence-graph storage. Their empirical evidence and validation limits are distinguished below; not every research capability is validated.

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

## Modules and evidence status

| Module | Responsibility | Current status |
|---|---|---|
| Data audit and split | Verify source, bands, labels, geospatial metadata, and split feasibility | EuroSAT-MS v2 audited; approved spatially separated sample-level split and verification script are recorded |
| Data preparation | Preserve data lineage and fit normalization without leakage | Manifest-driven streaming loader and train-only per-band z-score configuration implemented |
| Classifier | Establish a conventional reference model | 13-band CNN baseline implemented, trained, and evaluated; it is not GeoConceptNet |
| GeoConceptNet | Build a spectral-spatial model and evaluate it | Architecture/training pipeline implemented. A supplied release checkpoint was evaluated on current rows, but provenance mismatches make those metrics unverified and not a controlled comparison |
| Concept discovery | Extract representations, cluster candidate concepts, select prototypes, and assess stability/CAVs | Implemented. Member 2's results document real experiments; raw Phase 5–8 artifacts are absent from this checkout, so those findings are not independently reproduced here and do not validate semantic meaning |
| Explanations | Generate candidate attributions and evaluate faithfulness/stability | Integrated Gradients, Grad-CAM, LIME, SHAP, and evaluation code are implemented; selected small-sample experiments are recorded, but general faithfulness is unvalidated |
| Counterfactuals | Explore constrained changes and test plausibility | Proposed; no counterfactual generation/validation implementation is present |
| Evidence graph | Preserve relationships and provenance among evidence artifacts | SQLite schema and relationship registration/storage are implemented and tested; completeness and semantic adequacy are not established |
| Geographic reliability | Evaluate reliability by connected spatial component | Member 4 baseline and separate GeoConceptNet reports exist. The release model evaluation is unverified; broad source-scene-independent or unseen-region generalization is not established |

## Proposed input and model, in brief

The selected EuroSAT-MS v2 samples are 13-band, 64x64 TIFFs. The project uses the documented Sentinel-2 MSI channel sequence, while noting that TIFF band descriptions do not embed band identities. The conventional CNN is the reference model; GeoConceptNet is implemented separately with spectral and spatial branches, cross-attention, and a Transformer. A supplied release checkpoint is evaluated only with an explicit provenance warning. Design details and safeguards are described in [System architecture](SYSTEM_ARCHITECTURE.md).

## Scope boundaries

Implementation, experimentation, and validation are separate claims. Concept discovery, explanation methods/evaluators, and SQLite evidence-graph storage are implemented. Member 2 and explainability reports document experiments, but the absent raw concept artifacts limit independent reproduction; concept semantics and general explanation faithfulness remain unvalidated. Counterfactual generation is not implemented. The supplied GeoConceptNet results are unverified because checkpoint provenance mismatches current artifacts. Baseline measurements are specific to their recorded run and split.

## Constraints

- Development target: Windows, Python 3.14, CPU-only environment with approximately 15 GB RAM.
- Prefer small models, modest image patches, controlled data loading, and staged experiments.
- Record the actual runtime platform and hardware for each run; the baseline environment record reports an Intel processor and no CUDA device.
- Retain the source archive and original imagery locally; do not commit them.

## Open decisions

Future decisions include counterfactual representation and constraints, concept/explanation acceptance criteria, evidence-graph coverage and query/visualization needs, broader geographic study design, compute/time budget, and thresholds for follow-up experiments. The current dataset, task labels, channel convention, spatial split, and preprocessing are recorded in the corresponding artifacts.

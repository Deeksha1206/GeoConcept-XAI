# GeoConcept-XAI

**Spectral-Spatial Explainable Remote Sensing Using Concept-Based Counterfactual Intelligence and Geographic Reliability Assessment**

GeoConcept-XAI is a B.Tech major project investigating how multispectral remote-sensing image classifiers can be explained in terms of human-interpretable concepts, how their predictions might change under plausible input changes, and how explanation and prediction reliability vary across geographic regions.

> **Project status:** The data pipeline, conventional baseline, GeoConceptNet architecture/training pipeline, concept-discovery components, candidate explanation methods, and SQLite evidence-graph storage are implemented. Their experimental and validation status differs; see the table below. The supplied GeoConceptNet release checkpoint was evaluated without retraining, but its split and normalization provenance hashes do not match the current verified artifacts. Its current-split metrics are explicitly unverified, not a verified held-out result or controlled comparison. See the [research methodology](docs/RESEARCH_METHODOLOGY.md), [Member 2 experiment record](docs/MEMBER2_FINAL_RESULTS.md), and [GeoConceptNet evaluation guide](docs/GEOCONCEPTNET_EVALUATION.md).

## Objectives

- Establish an auditable workflow for preparing and evaluating multispectral image data.
- Investigate a compact spectral-spatial classifier suitable for a CPU-only development machine.
- Explore concept discovery and test whether discovered concepts are stable and useful.
- Investigate faithful explanations and plausible, constrained counterfactual examples.
- Represent links among inputs, predictions, concepts, explanations, and counterfactuals in an evidence graph.
- Assess geographic reliability without leaking spatially related samples across evaluation splits.
- Record decisions, configurations, limitations, and experiment outputs for reproducibility.

## Research modules and evidence status

1. **Dataset audit and preparation — implemented for the current dataset.** The selected source is EuroSAT Multispectral v2. Its TIFFs have 13 bands and 64x64 pixels. The channel sequence follows the documented Sentinel-2 MSI order (B01, B02, B03, B04, B05, B06, B07, B08, B8A, B09, B10, B11, B12); individual band names are not embedded in the TIFFs. The approved split is `spatially_separated_sample_level`, not a source-scene-independent or contiguous unseen-region holdout.
2. **Conventional classification baseline — implemented and evaluated.** A compact CPU CNN uses all 13 channels as input. It is a reference model, not the proposed GeoConceptNet or spectral-spatial fusion model.
3. **GeoConceptNet — architecture and training pipeline implemented; release checkpoint experimentally evaluated.** The model contains spectral and spatial branches, gated cross-attention, and a Transformer. The supplied checkpoint loads in the current architecture and has a separate evaluation report. Its manifest, split-metadata, and normalization hashes mismatch current verified artifacts, so that evaluation is unverified and cannot establish held-out performance or a controlled comparison.
4. **Concept discovery — pipeline implemented; experiments reported.** Feature extraction, clustering, prototypes, CAV/TCAV-style analysis, and geographic stability components are present. [Member 2's results record](docs/MEMBER2_FINAL_RESULTS.md) reports real experiments, but their raw Phase 5–8 outputs are not present in this checkout. The reported results are therefore not independently reproducible here, and they do not establish semantic validity or causality of the discovered concepts.
5. **Explanations — methods and evaluation code implemented; experiments are preliminary.** Integrated Gradients, Grad-CAM, LIME, SHAP, and faithfulness/stability analyses have code and recorded small-sample experiments in the [explainability report](reports/explainability/unified_xai_evaluation_report.md). These results do not establish general explanation faithfulness. Attention maps remain diagnostic, not validated explanations.
6. **Evidence graph — SQLite schema and relationship storage implemented.** The database stores run, dataset, split, model, artifact, metric, and evidence-link records. Schema and API behavior have tests, but graph completeness and semantic adequacy are not established by implementation or stored links alone.
7. **Counterfactual analysis — proposed, not implemented.** Generation and evaluation of valid, plausible counterfactuals remain future work.
8. **Geographic reliability — evaluated only within stated limits.** Member 4 baseline results are measured on the approved sample-level split. The GeoConceptNet release evaluation is separately reported but unverified; neither result establishes source-scene-independent or broad unseen-region generalization.

The [dataset audit plan](docs/DATASET_AUDIT_PLAN.md), [experiment plan](docs/EXPERIMENT_PLAN.md), and [research methodology](docs/RESEARCH_METHODOLOGY.md) distinguish implementation, reported experiments, and claims that remain unvalidated.

## Current baseline result

The selected validation checkpoint was epoch 8. On the held-out test split of 4,101 samples, the conventional CNN achieved **0.9042 accuracy**, **0.9011 macro-F1**, and **0.9039 balanced accuracy**. These are measured results for this run and split, not evidence of source-scene-independent or broad geographic generalization. Full per-class metrics, confusion matrix, training history, configuration, and environment record are in [`reports/baseline_cnn/run_seed_20261214/`](reports/baseline_cnn/run_seed_20261214/).

## Repository layout

- `data/` — data-handling guidance and local dataset stages; data files are not committed by default.
- `docs/` — project, architecture, methodology, audit, experiment, and team plans.
- `configs/` — versioned preprocessing and experiment settings.
- `notebooks/` — location for focused exploratory analyses.
- `src/` — reusable preprocessing, model, and training modules.
- `tests/` — automated checks for preprocessing and baseline behavior.
- `reports/` — preprocessing provenance and baseline run outputs.

## Setup

The project uses Python 3.14 and the repository's `.venv`. Runtime dependencies are listed in `requirements.txt`; the recorded baseline used CPU-only PyTorch and scikit-learn.

In PowerShell, from the repository root:

```powershell
py -3.14 -m venv .venv
.\.venv\Scripts\Activate.ps1
python --version
```

Install the declared dependencies in the activated environment with:

```powershell
python -m pip install -r requirements.txt
```

The PyTorch CPU wheel may require the official PyTorch CPU package index on Windows, as noted in `requirements.txt`. The baseline entry point is `python scripts/train_baseline.py`; it uses the existing split manifest and train-fitted normalization configuration. Training outputs are written under `reports/baseline_cnn/`.

## Data and reproducibility

The dataset is EuroSAT Multispectral v2 from [Zenodo record 7711810](https://zenodo.org/records/7711810). Raw and processed imagery, temporary outputs, and model-weight files are excluded by `.gitignore`; reports and release metadata may be retained where appropriate. A checkpoint not present in Git must be obtained separately and checked against the recorded provenance before its metrics are treated as held-out evidence. The split and preprocessing artifacts record dataset provenance, assignments, normalization parameters, and integrity information. Do not place credentials or private data in the repository.

## Plans and open decisions

See [Project overview](docs/PROJECT_OVERVIEW.md), [System architecture](docs/SYSTEM_ARCHITECTURE.md), [Research methodology](docs/RESEARCH_METHODOLOGY.md), [Dataset audit plan](docs/DATASET_AUDIT_PLAN.md), [Experiment plan](docs/EXPERIMENT_PLAN.md), and [Team roles](docs/TEAM_ROLES.md). The conventional CNN is not GeoConceptNet. The supplied GeoConceptNet checkpoint and Member 4 baseline have separate run IDs and reports. Concept-discovery and evidence-graph implementations exist, while semantic concept validity, general explanation faithfulness, counterfactual validity/plausibility, and broader geographic generalization remain unvalidated or unimplemented. The release checkpoint's metric report must be interpreted with its split and normalization provenance warning.

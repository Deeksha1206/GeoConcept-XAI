# GeoConcept-XAI

**Spectral-Spatial Explainable Remote Sensing Using Concept-Based Counterfactual Intelligence and Geographic Reliability Assessment**

GeoConcept-XAI is a B.Tech major project investigating how multispectral remote-sensing image classifiers can be explained in terms of human-interpretable concepts, how their predictions might change under plausible input changes, and how explanation and prediction reliability vary across geographic regions.

> **Project status:** Project foundation, EuroSAT-MS audit and spatially separated sample-level split, reproducible preprocessing, the conventional CNN baseline, and the GeoConceptNet architecture/training pipeline are implemented. A supplied GeoConceptNet release checkpoint has been evaluated separately, but its recorded split and normalization hashes do not match the current verified artifacts; that evaluation is marked unverified. No retraining was performed for it. Concept discovery, validated explanations, counterfactuals, and evidence-graph work remain future work. See the [methodology](docs/RESEARCH_METHODOLOGY.md) and [GeoConceptNet evaluation guide](docs/GEOCONCEPTNET_EVALUATION.md) for scope and limitations.

## Objectives

- Establish an auditable workflow for preparing and evaluating multispectral image data.
- Investigate a compact spectral-spatial classifier suitable for a CPU-only development machine.
- Explore concept discovery and test whether discovered concepts are stable and useful.
- Investigate faithful explanations and plausible, constrained counterfactual examples.
- Represent links among inputs, predictions, concepts, explanations, and counterfactuals in an evidence graph.
- Assess geographic reliability without leaking spatially related samples across evaluation splits.
- Record decisions, configurations, limitations, and experiment outputs for reproducibility.

## Research modules and status

1. **Dataset audit and preparation — implemented for the current dataset.** The selected source is EuroSAT Multispectral v2. Its TIFFs have 13 bands and 64x64 pixels. The channel sequence follows the documented Sentinel-2 MSI order (B01, B02, B03, B04, B05, B06, B07, B08, B8A, B09, B10, B11, B12); individual band names are not embedded in the TIFFs. The approved split is `spatially_separated_sample_level`, not a source-scene-independent or contiguous unseen-region holdout.
2. **Conventional classification baseline — implemented and evaluated.** A compact CPU CNN uses all 13 channels as input. It is a reference model, not the proposed GeoConceptNet or spectral-spatial fusion model.
3. **GeoConceptNet — architecture and training pipeline implemented.** The separate model contains a 1D spectral branch with band attention, a lightweight ResNet-18-inspired spatial branch with spatial attention, gated cross-attention, and a Transformer over aligned spatial tokens. The supplied release checkpoint loads in the current architecture; its current-split evaluation is not a verified held-out estimate because checkpoint provenance hashes mismatch.
4. **Concept discovery, explanation evaluation, and counterfactual analysis — proposed.** Candidate concepts must be tested for coherence and stability; explanations for faithfulness; and counterfactuals for validity and plausibility.
5. **Evidence graph — proposed.** The intended graph will link samples, model versions, predictions, concepts, explanations, counterfactuals, and evaluation evidence.
6. **Geographic reliability — partially supported by the split design, not yet established as a generalization result.** Performance may be reported for this sample-level spatial separation, but source-scene independence and broad unseen-region generalization are not established.

The [dataset audit plan](docs/DATASET_AUDIT_PLAN.md), [experiment plan](docs/EXPERIMENT_PLAN.md), and [research methodology](docs/RESEARCH_METHODOLOGY.md) distinguish completed work from proposed experiments.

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

The dataset is EuroSAT Multispectral v2 from [Zenodo record 7711810](https://zenodo.org/records/7711810). Raw and processed imagery and temporary outputs are excluded by `.gitignore`; experiment reports and checkpoints are retained for reproducibility. The split and preprocessing artifacts record dataset provenance, assignments, normalization parameters, and integrity information. Do not place credentials or private data in the repository.

## Plans and open decisions

See [Project overview](docs/PROJECT_OVERVIEW.md), [System architecture](docs/SYSTEM_ARCHITECTURE.md), [Research methodology](docs/RESEARCH_METHODOLOGY.md), [Dataset audit plan](docs/DATASET_AUDIT_PLAN.md), [Experiment plan](docs/EXPERIMENT_PLAN.md), and [Team roles](docs/TEAM_ROLES.md). The conventional CNN is not GeoConceptNet. The supplied GeoConceptNet checkpoint and Member 4 baseline have separate run IDs and reports. The release checkpoint's metric report must be interpreted with its split and normalization provenance warning. Concept discovery, explanation and counterfactual protocols, evidence-graph design, and broader geographic-reliability evaluation remain to be developed and validated.

# GeoConceptNet — Trained Model Release

## Project
**GeoConcept-XAI: Spectral-Spatial Explainable Remote Sensing Using Concept-Based Counterfactual Intelligence and Geographic Reliability Assessment**

## Model Information

- Model: GeoConceptNet
- Dataset: EuroSAT Multispectral (EuroSAT-MS)
- Input dimensions: 13 × 64 × 64
- Number of classes: 10
- Trainable parameters: 666,525
- Training device: CPU
- Random seed: 20261214
- Best checkpoint epoch: 7

## Test Results

| Metric | Result |
|---|---:|
| Test accuracy | 95.22% |
| Test macro-F1 | 95.10% |
| Balanced accuracy | 95.16% |
| Test samples | 4,101 |

The checkpoint was selected using validation macro-F1. The test set was evaluated after checkpoint selection.

## Included Files

- `best_checkpoint.pt` — trained GeoConceptNet model weights and configuration.
- `evaluation.json` — final test evaluation metrics and classification report.
- `run_config.json` — training configuration and experiment metadata.
- `training_history.csv` — epoch-wise training and validation results.

## Loading the Model

Use the project's existing Python environment and repository source code.

```python
from pathlib import Path
from geoconcept_xai.models.geoconceptnet import (
    load_geoconceptnet_checkpoint
)

checkpoint_path = Path("best_checkpoint.pt")

model, checkpoint = load_geoconceptnet_checkpoint(
    checkpoint_path
)

model.eval()

print("Model loaded successfully")
print("Best epoch:", checkpoint["epoch"])
```

Set `PYTHONPATH=src` when running from the repository root if required.

## Important Requirements

1. Use the exact preprocessing pipeline and normalization statistics from the original project.
2. Preserve the original 13-band channel ordering.
3. Use the existing class ordering.
4. Input tensors must be float32 and have shape `(N, 13, 64, 64)`.
5. Do not fit normalization statistics again using validation or test data.
6. Do not modify the original checkpoint.

## Research Evaluation Limitation

The geographic split is spatially separated at sample level. It is not source-scene-independent and is not a contiguous unseen-region holdout.

The reported performance must not be interpreted as proof of global geographic generalization.

## Team Usage

This checkpoint is provided for:

- Concept discovery and clustering.
- Concept prototype generation.
- Grad-CAM.
- Integrated Gradients.
- LIME and SHAP.
- Concept-based explanations.
- Further research evaluation.

Do not report experiments as completed until they have actually been executed and evaluated.

## Provenance

Repository:
https://github.com/Deeksha1206/GeoConcept-XAI

Training configuration and results are included in this release folder.
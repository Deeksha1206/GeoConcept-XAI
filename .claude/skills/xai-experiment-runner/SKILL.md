---
name: xai-experiment-runner
description: Run and validate real GeoConcept-XAI explanation experiments.
---
# XAI experiment runner
- Confirm checkpoint identity, model configuration, input preprocessing and target class before running an explainer.
- Use the implemented Grad-CAM, Integrated Gradients, LIME and SHAP modules only with compatible inputs and dependencies.
- Record explainer settings, random seeds, outputs, runtime and artifact hashes.
- Evaluate faithfulness/stability where supported; do not equate a visually plausible heatmap with a faithful explanation.
- Do not display mock maps or placeholder scores as experimental results.

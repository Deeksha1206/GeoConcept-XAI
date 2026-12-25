# Unified Explainability Evaluation Report

## 1. Overview

This report consolidates the explainability experiments conducted for the GeoConcept-XAI project using the GeoConceptNet model trained on the EuroSAT Multispectral dataset.

The experiments evaluate different explainability methods and examine explanation faithfulness, stability, spectral attribution consistency, and model sensitivity to individual spectral bands.

The report includes:
- Integrated Gradients (IG) faithfulness evaluation
- Integrated Gradients explanation stability
- LIME explanation stability
- SHAP and IG spectral attribution comparison
- SHAP spectral band importance
- Spectral band ablation
- Correct vs Incorrect Grad-CAM comparison

## Provenance Status

The normalization configuration now records the SHA-256 of the current approved split metadata (`67fcdc52db2ea3adc45525b6d9c2e81f38bb4de113111cc7a136718858d9fba7`) and the unchanged manifest (`bb8093724e0459bf351789e9772d14d8e73799cbb9a0bd568898b1045a1586a0`). The train-only statistics for 18,796 samples and 76,988,416 pixels per band were recomputed from the TIFFs and match the saved values exactly. Strict `verify` still reports a difference because the saved provenance records Python 3.12.10 while the available runtime is Python 3.12.0; the field-by-field comparison found no other differences.

The checkpoint identified in the current stability and ablation configs (SHA-256 `e61a0465a39446ef0895b0d87148c8ac7cd19ea859843330825deada1a030669`) has different embedded manifest and split-metadata hashes (`f0de68e0...` and `d91f694b...`). Strict readiness validation rejects it against the approved manifest. Accordingly, the saved explainability outputs below are archived exploratory results, not verified results for the approved split. Do not update checkpoint hashes to bypass this check; run preprocessing verification, use a checkpoint trained with the approved provenance, and regenerate the evaluations before submission.

## 2. Integrated Gradients Faithfulness Evaluation

The Integrated Gradients method was evaluated using deletion and insertion experiments to measure how important features influence the model prediction.

### Results

- Number of evaluated images: 10
- Number of represented classes: 10
- IG deletion AUC: 0.4659
- Random deletion AUC: 0.7596
- IG insertion AUC: 0.7043
- Random insertion AUC: 0.7584
- Configuration: 10 IG steps, 10 evaluation steps, and 2 random runs.

These values are copied from the checked-in CSV. That CSV predates the corrected perturbation-step boundaries in the evaluator, so its faithfulness metrics must be regenerated before they are cited as final results.

### Interpretation

The deletion and insertion experiments provide an initial assessment of whether the features highlighted by Integrated Gradients influence the model prediction.

The results show that the IG deletion score is lower than the random deletion score. However, the insertion score does not outperform the random baseline.

These results suggest that IG explanations require further faithfulness evaluation and should not yet be considered fully validated.

## 3. Integrated Gradients Stability Evaluation

The stability of Integrated Gradients explanations was evaluated by applying small perturbations to the input images and comparing the resulting explanations.

### Results

- Number of evaluated images: 2
- Perturbations per image: 3
- IG steps: 10
- Explanation cosine similarity: 0.9995
- Mean attribution difference: 0.0003
- Prediction consistency: 1.0
- Noise level: 0.01
- Seed: 2026

### Interpretation

The high cosine similarity and low mean attribution difference indicate that the Integrated Gradients explanations remained highly similar under the tested perturbations.

Prediction consistency was maintained for all evaluated samples.

However, the evaluation was conducted on a small number of images and under a limited perturbation setting. Therefore, the results indicate preliminary stability rather than general explanation reliability.

## 4. LIME Explanation Stability Evaluation

LIME explanation stability was evaluated by generating explanations multiple times and comparing the resulting feature importance patterns.

### Results

- Number of evaluated images: 5
- Cosine similarity: 0.9663
- Spearman correlation: 0.8301
- Prediction consistency: 1.0
- Samples per explanation: 500
- Number of runs: 3

### Interpretation

The results indicate that LIME explanations showed relatively high similarity across repeated runs.

The cosine similarity and Spearman correlation suggest that the overall feature importance patterns remained reasonably consistent.

Prediction consistency was maintained across the evaluated runs.

However, the experiment was limited to five images and three runs. Additional testing across more samples and perturbation settings is required to establish stronger stability evidence.

## 5. SHAP and Integrated Gradients Spectral Attribution Comparison

SHAP and Integrated Gradients were compared to examine whether the two explainability methods identify similar spectral bands as important for model predictions.

### Results

- Number of spectral bands: 13
- Spearman correlation between SHAP and IG band importance: 0.9451
- Top-ranked band for both methods: B02

### Interpretation

The high Spearman correlation indicates that SHAP and Integrated Gradients produced similar spectral band importance rankings in the evaluated experiment.

Both methods identified B02 as the most important spectral band.

This agreement provides preliminary evidence that the two attribution methods identify similar spectral information.

However, agreement between explanation methods does not automatically establish that the explanations are faithful to the model's actual decision-making process.

## 6. SHAP Spectral Band Importance

SHAP was used to analyze the contribution of individual spectral bands to model predictions.

### Top Important Spectral Bands

The most important bands identified by SHAP were:

1. B02
2. B04
3. B03
4. B11
5. B05

The analysis also included importance values and standard deviations for the individual spectral bands.

### Interpretation

The results indicate that the model relies on multiple spectral bands rather than a single spectral input.

The importance ranking provides an initial understanding of the spectral information contributing to the model predictions.

The standard deviation values provide information about variation in the estimated importance.

These results should be interpreted within the scope of the evaluated samples and the selected SHAP configuration.

## 7. Spectral Band Ablation Evaluation

Spectral band ablation was performed to examine the model's sensitivity to individual spectral bands.

In this experiment, individual bands were removed or ablated, and the corresponding change in model performance was measured.

### Results

The largest performance drops were observed for:

| Spectral Band | Performance Drop |
|---|---:|
| B03 | 0.74 |
| B02 | 0.66 |
| B05 | 0.34 |
| B07 | 0.16 |
| B08 | 0.15 |

### Interpretation

These results were computed on 100 validation samples. B03 and B02 had the largest observed influence on model performance among the evaluated bands.

B05 also showed a noticeable contribution.

The results provide an additional model-sensitivity perspective that can be compared with the SHAP and Integrated Gradients attribution results.

However, ablation measures model sensitivity to removing information and does not independently prove that a band is causally responsible for a prediction.

## 8. Experimental Limitations

The explainability experiments provide preliminary evidence, but several limitations must be considered.

- Some experiments were conducted using small evaluation subsets.
- Certain experiments involved limited class representation.
- Faithfulness evaluation used one sample per class (10 samples total).
- Stability experiments used a small number of images and restricted perturbation settings.
- The checked-in SHAP result CSVs do not retain the original random seed and full sampling configuration; rerun them with the current scripts to obtain seed-recorded outputs.
- Explanation results may depend on the baseline, perturbation strategy, sampling method, and configuration of each explainability technique.
- Agreement between attribution methods does not automatically guarantee explanation faithfulness.
- Attention visualization does not automatically establish that attention maps are faithful explanations.
- Validation data was used for explanation method development and evaluation.
- The test dataset was reserved for final model evaluation.

Further experiments using larger and more diverse sample sets, multiple perturbation configurations, and additional faithfulness metrics are required to establish stronger explanation reliability.

## 9. Correct vs Incorrect Grad-CAM Comparison

The Grad-CAM comparison was performed to visualize model activation regions for a correctly classified validation sample and an incorrectly classified validation sample.

### Results

- Validation samples visualized: 2
- Correctly classified sample:
  - True class: AnnualCrop
  - Predicted class: AnnualCrop
- Incorrectly classified sample:
  - True class: AnnualCrop
  - Predicted class: Pasture
- Explanation method: Grad-CAM
- Target: Model-predicted class

### Generated Files

- Visualization: `reports/gradcam/correct_vs_incorrect_validation.png`
- Sample details: `reports/gradcam/correct_vs_incorrect_validation.csv`

### Interpretation

This qualitative comparison visualizes Grad-CAM activation regions for one correctly classified and one incorrectly classified validation sample.

It illustrates how model activation patterns can differ between correct and incorrect predictions.

Since only two examples were examined, this experiment does not establish general explanation reliability or error patterns across the dataset.

## 10. Overall Conclusion

The explainability experiments conducted for GeoConcept-XAI provide an initial understanding of the GeoConceptNet model's behavior on the EuroSAT Multispectral dataset.

Integrated Gradients and LIME showed preliminary explanation stability under the tested conditions.

SHAP and Integrated Gradients produced similar spectral attribution rankings, with B02 identified as an important band by both methods.

SHAP importance analysis and spectral band ablation further highlighted the contribution of multiple spectral bands to model predictions.

The Grad-CAM correct-versus-incorrect comparison provides a qualitative visualization of model activation regions for different prediction outcomes.

However, the experiments remain preliminary and have limitations related to sample size, perturbation settings, and explanation faithfulness.

Further evaluation using larger datasets, broader perturbation settings, and additional quantitative metrics is necessary before making strong claims about explanation reliability.

## 11. Source Result Files

The following files contain the outputs used to prepare this report:

- `reports/explainability/faithfulness_evaluation.csv`
- `reports/explainability/stability/stability_results.csv`
- `reports/explainability/stability/stability_summary.json`
- `reports/explainability/lime_stability_evaluation.csv`
- `reports/explainability/shap_ig_band_comparison.csv`
- `reports/explainability/shap_validation_band_importance.csv`
- `reports/explainability/spectral_ablation_summary.csv`
- `reports/gradcam/correct_vs_incorrect_validation.png`
- `reports/gradcam/correct_vs_incorrect_validation.csv`

SHAP outputs should be regenerated with a recorded seed before using their values as a fully reproducible result.
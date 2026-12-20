# GeoConcept-XAI: Unified Explainability Evaluation Report

## 1. Overview

This report consolidates preliminary explainability experiments for the trained GeoConceptNet model on EuroSAT Multispectral data.

The evaluated methods include Integrated Gradients (IG), LIME, SHAP, deletion/insertion faithfulness, attribution stability, and spectral band ablation.


## 2. IG Faithfulness Evaluation

- Images evaluated: 30
- Classes represented: 10
- Initial prediction accuracy: 1.0000
- Mean IG deletion AUC: 0.4596
- Mean random deletion AUC: 0.7707
- Mean IG deletion advantage: 0.3111
- Mean IG insertion AUC: 0.6834
- Mean random insertion AUC: 0.7692
- Mean IG insertion advantage: 0.0858

Interpretation: Compare IG-guided perturbation curves with random baselines. Results provide evidence about attribution faithfulness under the chosen masking and scoring procedure, not a universal proof.


## 3. Integrated Gradients Stability

- Images evaluated: 5
- Mean attribution cosine similarity: 0.9996
- Mean attribution difference: 0.0002
- Prediction consistency: 1.0000
- Noise levels used: [0.01]

Interpretation: High attribution similarity and prediction consistency indicate stability under the evaluated perturbation setting. Additional noise levels and a broader sample are needed for stronger conclusions.


## 4. LIME Explanation Stability

- Images evaluated: 5
- Mean explanation cosine similarity: 0.9663
- Mean explanation Spearman correlation: 0.8301
- Prediction consistency: 1.0000
- LIME samples per explanation: [500]
- Repeated runs: [3]

Interpretation: Similarity scores summarize the repeatability of the tested local explanations. LIME remains sensitive to segmentation, perturbation design, and sampling choices.


## 5. SHAP and IG Spectral Attribution Comparison

- Bands compared: 13
- Spearman rank correlation: 0.9451
- Highest mean SHAP band: B02
- Highest mean IG band: B02

Interpretation: Rank correlation indicates agreement between the two attribution methods in this experiment. It does not establish that either method is intrinsically correct.


## 6. SHAP Band Importance

- Bands summarized: 13
- Top 5 bands by mean SHAP importance:

  - B02: importance 0.003222, standard deviation 0.001468
  - B04: importance 0.002082, standard deviation 0.000807
  - B03: importance 0.001900, standard deviation 0.000695
  - B11: importance 0.001251, standard deviation 0.000485
  - B05: importance 0.001134, standard deviation 0.000399

Interpretation: These values describe attribution magnitude for the evaluated sample and class distribution. They should not be interpreted as universal physical importance of Sentinel-2 bands.


## 7. Spectral Band Ablation

- Bands evaluated: 13
- Top 5 bands by mean accuracy drop after ablation:

  - B03: accuracy drop 0.7400, ablated accuracy 0.2400
  - B02: accuracy drop 0.6600, ablated accuracy 0.3200
  - B05: accuracy drop 0.3400, ablated accuracy 0.6400
  - B07: accuracy drop 0.1600, ablated accuracy 0.8200
  - B08: accuracy drop 0.1500, ablated accuracy 0.8300

Interpretation: Ablation measures model dependence on each input band under the chosen zero-normalized-value replacement. It does not directly measure intrinsic environmental or physical relevance.


## 8. Experimental Limitations

- Results are preliminary and depend on the evaluated sample subsets.
- Some explanation experiments use small samples and may be concentrated in particular classes.
- The class-balanced faithfulness experiment evaluates 3 images per class.
- Explanation stability was tested under selected noise conditions only.
- Attribution methods can be sensitive to baseline, perturbation, segmentation, and sampling choices.
- Attention visualizations are not automatically faithful explanations.
- The validation split was used for method development and evaluation; the held-out test split should remain reserved for final evaluation.


## 9. Overall Conclusion

The explainability pipeline provides multiple complementary views of GeoConceptNet predictions, including spatial attribution, spectral importance, local explanations, perturbation stability, and quantitative faithfulness evaluation. Initial results show promising evidence that some explanation methods identify influential input regions and bands. Further class-balanced, multi-condition validation is required before making broad claims about explanation reliability.

## 10. Source Result Files

- faithfulness_evaluation.csv
- stability_evaluation.csv
- lime_stability_evaluation.csv
- shap_ig_band_comparison.csv
- spectral_ablation_summary.csv
- spectral_ablation_validation.csv
- shap_validation_band_importance.csv

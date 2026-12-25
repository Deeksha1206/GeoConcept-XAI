# Proposed experiment plan

## Status

This plan distinguishes implementation, reported experiments, and unvalidated claims. EuroSAT-MS v2, the approved split, preprocessing, the conventional CNN baseline, GeoConceptNet training/evaluation code, concept-discovery components, explanation evaluators, and SQLite evidence-graph storage are implemented. Member 2 and explainability experiment results are documented, but raw concept artifacts are absent from this checkout and selected explanation results are preliminary. Counterfactual generation and broader geographic generalization remain planned. The supplied GeoConceptNet current-split evaluation is unverified because checkpoint provenance hashes mismatch.

## Completed Phase 3 baseline

- Model: conventional three-stage CNN using all 13 channels, with 7,138 trainable parameters.
- Training: CPU-only, AdamW and cross-entropy, deterministic settings, training split for fitting, validation macro-F1 for checkpoint selection, and a single final test evaluation after selection.
- Measured test results on 4,101 samples: accuracy 0.9042, macro-F1 0.9011, and balanced accuracy 0.9039. The selected checkpoint was epoch 8.
- The run configuration, per-class results, confusion matrix, training history, and resource profile are stored in the baseline run directory.
- This is a sample-level spatially separated evaluation, not a source-scene-independent or contiguous unseen-region holdout. It does not establish broad geographic generalization.

## Compute-aware sequence

1. **Completed: data feasibility and audit** — EuroSAT-MS source, raster properties, labels, and available geography have been audited.
2. **Completed: split and leakage checks** — the approved manifest is reproducibly generated and verified using transformed TIFF footprint geometry.
3. **Completed: train-only preprocessing** — train-pixel normalization parameters are recorded and applied unchanged to validation/test.
4. **Completed: conventional reference baseline** — one CPU run was trained, validation-selected, and evaluated on the held-out test samples.
5. **Implemented and reported: concept discovery** — feature extraction, clustering, prototypes, CAV/TCAV-style analysis, and geographic stability code exist. Member 2 reports real runs; raw Phase 5–8 outputs are absent here, so findings are not independently reproduced and do not establish semantic validity.
6. **Implemented, preliminary: explanation analysis** — Integrated Gradients, Grad-CAM, LIME, SHAP, faithfulness, and stability code and selected results exist. Small samples and limited perturbations do not establish general faithfulness.
7. **Future: counterfactual study** — implement and evaluate target change, magnitude, data validity, and plausibility; report failures as well as successes.
8. **Future: controlled model comparison** — the current GeoConceptNet checkpoint has mismatched provenance, so its scores cannot support a controlled comparison with the baseline. A future comparison requires provenance-compatible checkpoints and a frozen protocol.
9. **Future: broader geographic analysis** — require a design and provenance that support claims beyond the current sample-level spatial separation.

## Planned comparisons and ablations

To be finalized after task definition:

- simple baseline versus compact spectral-spatial model;
- spectral-only versus spatial-context variant, if valid for the selected data;
- selected model components or preprocessing choices, changed one at a time where feasible;
- follow-up concept/explanation stability across seeds or geographic folds, with reproducible raw outputs;
- counterfactual constraints or generation approaches under a common validity protocol.

Avoid an unnecessarily large hyperparameter search on CPU. Record why a comparison is included and which conclusion it can support.

## Metrics to specify before runs

Choose task-appropriate predictive metrics after label/task audit; include per-class and aggregate summaries where relevant. Define geographic aggregation and uncertainty reporting. For explanation work, choose faithfulness checks and perturbation limitations. For concepts, define coherence/coverage/stability procedures. For counterfactuals, specify target-change success, change magnitude, validity, and plausibility checks. Metrics and thresholds are deliberately not assigned here because the task and data are unknown.

## Experimental controls

- Keep test regions isolated from model selection, normalization fitting, and threshold tuning.
- Record split manifests, seed values, configuration, code revision, dependency versions, hardware, runtime, and checkpoint IDs.
- Use identical evaluation conditions for compared models.
- Separate pilot, validation, and final test results in stored outputs and reports.
- Repeat runs where feasible to expose stochastic variability; specify repetitions when the compute budget is known.
- Do not report only the best seed or successful counterfactuals.

## Proposed run record

For each run, capture: run identifier; question; dataset/version and permitted-use note; split version; preprocessing version; model and configuration; random seed; environment/software versions; hardware; start/end/runtime; checkpoint; metrics by region/class as appropriate; explanation/concept/counterfactual protocol; failures; and interpretation limits.

## CPU feasibility

Use patch/window-based reading rather than loading large rasters wholesale. Begin with shallow models, small batches, and a small pilot. Measure memory/runtime before increasing patch size or model capacity. Any accelerator use would require an explicit environment change and is outside the present CPU-only assumption.

## Decision gates

- **Before implementation:** confirm data access, task, band mapping, split feasibility, and Python-compatible dependencies.
- **Before main runs:** demonstrate reliable data loading, no evident split leakage, and a completed resource pilot.
- **Before test evaluation:** freeze model-selection and analysis protocols.
- **Before conclusions:** inspect failures, geographic variation, uncertainty, explanation limitations, and counterfactual validity.

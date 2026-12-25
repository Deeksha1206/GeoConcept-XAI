# Member 4 Report: Geographic Reliability and Uncertainty Evaluation

## Objectives

Member 4 delivers component-linked geographic reliability, test-set calibration, predictive uncertainty, evidence/provenance storage, API integration, dashboard integration, tests, and reproducible evaluation artifacts for GeoConcept-XAI.

## Implementation Status

The Member 4 implementation and real evaluation pipeline are complete. The canonical demonstration/reporting run is `member4_run_seed_20261214_final`. Historical Member 4 runs `member4_run_seed_20261214` and `member4_run_seed_20261214_v2` are preserved for provenance rather than deleted.

## Final Training and Test Results

- Training completed normally for 10 epochs.
- Best epoch: 8
- Best validation macro-F1: 0.9063424579753538
- Final checkpoint: `reports/baseline_cnn/run_seed_20261214_member4/best_checkpoint.pt`
- Test sample count: 4101
- Accuracy: 0.9041697147037308
- Balanced accuracy: 0.9038871488895891
- Macro-F1: 0.9010685231749495
- ECE: 0.04344110072778218
- Multiclass Brier score: 0.1508065892975247
- Mean confidence: 0.8611500859260559
- Median confidence: 0.9389488101005554
- Mean predictive entropy: 0.4239672690633875
- Mean normalized entropy: 0.18412664546182045

## Geographic Reliability Summary

- Geographic components: 473
- Components with at least 10 test samples: 89
- Components below 10 test samples: 384
- Component metrics are withheld for insufficient components.
- The 10-sample threshold is project-defined for this project; it is not an external scientific reliability standard.
- `member4_run_seed_20261214_final` is the canonical run for demonstration and final reporting.

These values describe the spatially separated sample-level split. They do not establish source-scene-independent or contiguous unseen-region generalization.

## Recorded Baseline and Legacy Provenance

The legacy baseline run `run_seed_20261214` is preserved as historical evidence and is not rewritten. It is labeled incomplete because SQLite contains placeholder split hashes and seed `42`, while the verified completed experiment uses seed `20261214`. It contains the following test metrics:

- Accuracy: 0.9041697147037308
- Balanced accuracy: 0.9038871488895891
- Macro F1: 0.9010685231749495
- Test sample count: 4101

These are previously recorded results. They are not recalculated as Member 4 results until a checkpoint and component-linked test predictions exist.

## Dataset and Split Limitations

- Dataset: EuroSAT-MS v2
- 13 spectral bands and 64x64 TIFF samples
- 10 classes
- Test samples: 4101
- Split designation: `spatially_separated_sample_level`
- The split is sample-level spatial separation, not source-scene-independent holdout validation.
- It is not a contiguous unseen-region geographic holdout.
- Calibration values are test-set estimates and must not be tuned on the test set.

## Architecture

The component pipeline joins test manifest rows to model predictions by exact relative TIFF path and manifest row identity, and uses the manifest `component_id` column for geographic grouping. It computes overall metrics, component reliability, calibration, uncertainty, SQLite evidence records, and API/dashboard views.

## Reproduction

```powershell
Set-Location C:\Users\manoj\GeoConcept-XAI
C:\Users\manoj\GeoConcept-XAI\.venv\Scripts\python.exe scripts\evaluate_baseline_member4.py --checkpoint reports\baseline_cnn\run_seed_20261214_member4\best_checkpoint.pt --run-id member4_run_seed_20261214_final
C:\Users\manoj\GeoConcept-XAI\.venv\Scripts\python.exe scripts\register_member4_evidence_links.py
C:\Users\manoj\GeoConcept-XAI\.venv\Scripts\python.exe -m unittest discover -s tests -p "test_*.py"
cd react-dashboard
npm run build
```

Do not rerun training for this evaluation. The checkpoint and 4101 test artifacts are already complete.

Backend:

```powershell
$env:PYTHONPATH="C:\Users\manoj\GeoConcept-XAI\src"
C:\Users\manoj\GeoConcept-XAI\.venv\Scripts\python.exe -m uvicorn geoconcept_xai.api.app:app --host 127.0.0.1 --port 8000
```

Frontend:

```powershell
cd react-dashboard
npm run dev -- --host 127.0.0.1
```

## Files

- `scripts/evaluate_baseline_member4.py`: real test prediction, reliability, calibration, uncertainty, artifact, and SQLite pipeline.
- `scripts/register_member4_evidence_links.py`: registers verified evidence relationships for the canonical final run.
- `src/geoconcept_xai/evidence/store.py`: geographic, calibration, uncertainty, run overview, and artifact storage/retrieval.
- `src/geoconcept_xai/api/app.py`: run overview, metrics, geographic, calibration, uncertainty, and evidence API endpoints.
- `react-dashboard/src/App.jsx`: API-backed dashboard views and data states.
- `react-dashboard/src/App.css`: dashboard geographic and evidence result styling.
- `tests/test_api.py`: API health, metrics, geographic, missing-run, and empty-data tests.

## Artifacts

- Training run: `reports/baseline_cnn/run_seed_20261214_member4`
- Final checkpoint: `reports/baseline_cnn/run_seed_20261214_member4/best_checkpoint.pt`
- Evaluation report: `reports/baseline_cnn/run_seed_20261214_member4/evaluation.json`
- Per-sample predictions: `reports/member4/test_predictions.csv`
- Member 4 summary: `reports/member4/evaluation_summary.json`
- SQLite database: `data/geoconcept_xai.db`
- Final evidence run ID: `member4_run_seed_20261214_final`

## Validation

- Python suite: 65 tests passing.
- React dashboard production build: successful.
- Live API health: healthy.
- Per-sample CSV: 4101 rows, 10 valid probability columns, all rows sum to one, finite values, and explicit correctness field.
- SQLite final run: completed with overall metrics, 473 geographic components, calibration, uncertainty, and artifacts.

# GeoConceptNet and Member 4 Evaluation

## Evaluation semantics

The GeoConceptNet release checkpoint is evaluated without training against the
current, verified `test` rows and the existing train-fitted normalization. The
script also derives a detailed baseline analysis from the saved Member 4
prediction CSV after checking exact manifest order, labels, component IDs, and
source hashes. It does not rewrite the baseline predictions or summary.

The checkpoint metadata contains split and normalization hashes that differ
from the current verified artifacts. GeoConceptNet results therefore receive
`unverified` database status and explicitly warn that samples in the current
test set may have been seen during checkpoint training. Do not treat this as a
verified held-out result or as a controlled performance comparison with the
Member 4 baseline.

The approved designation is `spatially_separated_sample_level`; components are
formed using the 1,280 m proximity-connected footprint protocol before
assignment to splits. It is neither source-scene-independent nor a contiguous
unseen-region holdout.

No calibration fit is performed. ECE uses 15 equal-width bins over [0, 1],
with the first bin including both endpoints and subsequent bins using
`(lower, upper]`. Multiclass Brier is the mean per-sample sum of squared
differences from one-hot targets. Per-class calibration is one-vs-rest and is
reported only with at least 10 positive and 10 negative examples.
Geographic components retain the existing 10-sample minimum; below-threshold
components remain in the report with status `insufficient_samples` and
unreported performance/calibration fields. Macro-F1 uses only classes
represented by component ground truth.

Maximum softmax probability is labeled as an uncalibrated score, not calibrated
confidence. Reports include correctness-conditioned and classwise uncertainty,
component-level uncertainty/performance, and SVG calibration visualizations.

## Reproduce evaluation

Run from the repository root in the existing Python environment:

```powershell
$env:PYTHONPATH = "src"
.\.venv\Scripts\python.exe scripts\evaluate_geoconceptnet.py
```

Defaults use the extracted release checkpoint, current verified split and
normalization, saved Member 4 predictions, and the configured project
database. Outputs go to the new directory
`reports\geoconceptnet\release_evaluation_current_member4`; the script refuses
to overwrite that directory or an existing run ID. It adds a new, unverified
GeoConceptNet run and supplemental baseline analysis artifact in SQLite using
insert-only registration. Existing baseline metrics, reports, and records are
not updated. To generate artifacts without database registration, add
`--skip-database-registration`.

To rerun intentionally, choose a new run ID and output directory, for example:

```powershell
.\.venv\Scripts\python.exe scripts\evaluate_geoconceptnet.py `
  --run-id geoconceptnet_release_current_member4_repeat1 `
  --output-dir reports\geoconceptnet\release_evaluation_current_member4_repeat1
```

The script does not invoke either training script. Do not run baseline
evaluation or training as a prerequisite; the saved Member 4 predictions are
the input for baseline-side calibration and uncertainty analysis.

## API and dashboard

The API uses only its configured database (`GEOCONCEPT_XAI_DB`, or the project
database by default); endpoints do not accept a database filesystem path.

```powershell
$env:PYTHONPATH = "src"
.\.venv\Scripts\python.exe -m uvicorn geoconcept_xai.api.app:app --host 127.0.0.1 --port 8000
```

Check `http://127.0.0.1:8000/health`. `GET /runs` lists registered run IDs;
use explicit IDs such as `GET /reports/geoconceptnet_release_current_member4`
and `GET /reports/member4_run_seed_20261214_final`.

The API-backed dashboard is `react-dashboard`:

```powershell
Push-Location react-dashboard
npm run dev -- --host 127.0.0.1
```

Set `VITE_API_BASE_URL` at build time or edit the dashboard's API base URL. The
dashboard also saves the selected URL in browser local storage and provides
separate model and run selectors. The root `dashboard` directory is a distinct
TypeScript/Vite starter; both dashboard directories are retained.

## Validation commands

```powershell
$env:PYTHONPATH = "src"
.\.venv\Scripts\python.exe -m unittest discover -s tests -p "test_*.py"
.\.venv\Scripts\python.exe -c "import sqlite3; c=sqlite3.connect('file:data/geoconcept_xai.db?mode=ro', uri=True); print(c.execute('PRAGMA integrity_check').fetchone()[0]); c.close()"
Push-Location react-dashboard
npm run lint
npm run build
Pop-Location
```

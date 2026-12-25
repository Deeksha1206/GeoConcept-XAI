# GeoConcept-XAI evaluation dashboard

This React/Vite dashboard reads registered model runs from the GeoConcept-XAI
API. It provides model and run selectors, overall metrics, geographic
component reliability, calibration, uncertainty, and run provenance.

## Run locally

From the repository root, start the API in one PowerShell session:

```powershell
$env:PYTHONPATH = "src"
.\.venv\Scripts\python.exe -m uvicorn geoconcept_xai.api.app:app --host 127.0.0.1 --port 8000
```

Then start the dashboard:

```powershell
Push-Location react-dashboard
npm run dev -- --host 127.0.0.1
```

Open the Vite URL shown in the terminal. The API URL defaults to
`http://127.0.0.1:8000`; edit the dashboard's API base URL to connect to another
API instance. The selection is saved in browser local storage. A build-time
default can be set with `VITE_API_BASE_URL`.

The API reads only its configured database (`GEOCONCEPT_XAI_DB`, or the
repository database by default). Evaluation results are selected by explicit
run ID. GeoConceptNet release results whose provenance does not match the
current split are marked unverified in the dashboard.

Build and lint:

```powershell
npm run lint
npm run build
```

See [the evaluation guide](../docs/GEOCONCEPTNET_EVALUATION.md) for no-retrain
evaluation and artifact reproduction commands.

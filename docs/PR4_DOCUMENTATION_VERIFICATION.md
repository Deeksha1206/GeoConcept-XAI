# PR #4 Documentation Verification

## Scope and revision

- PR: [#4](https://github.com/Deeksha1206/GeoConcept-XAI/pull/4)
- Branch: `feature/geoconceptnet-evaluation`
- Branch commit tested: `9f1e0512f3630e9f756830b7f44cf7052e324aaf`
- PR base: `main`, `origin/main` at `249ea1896b45e99654e3171708098b1f3249052f`
- Verification date: 2026-12-26 (local time, UTC+05:30)
- No commit or push was made. Tests ran against the branch commit plus the
  uncommitted documentation corrections listed below. This log was added after
  the test runs; tracked documentation changes passed `git diff --check`, and
  this log passed a trailing-whitespace check after creation.

The PR review state contained no unresolved inline review threads. The only
timeline note stated that an automated review could not run because of quota.

## Documentation changes

Updated `README.md`, `src/README.md`, and these documents:

- `docs/CONCEPT_DISCOVERY_CAVS.md`
- `docs/CONCEPT_DISCOVERY_CLUSTERING.md`
- `docs/CONCEPT_DISCOVERY_FEATURE_EXTRACTION.md`
- `docs/CONCEPT_DISCOVERY_GEOGRAPHIC_STABILITY.md`
- `docs/CONCEPT_DISCOVERY_INTEGRATION_READINESS.md`
- `docs/EXPERIMENT_PLAN.md`
- `docs/MEMBER2_FINAL_RESULTS.md`
- `docs/PROJECT_OVERVIEW.md`
- `docs/RESEARCH_METHODOLOGY.md`
- `docs/SYSTEM_ARCHITECTURE.md`

The corrections distinguish implemented code, reported experiments, and
unvalidated claims. They describe concept discovery and evidence-graph storage
as implemented, while stating that raw Member 2 artifacts are unavailable here
for independent reproduction, concept semantics and general explanation
faithfulness are not established, and counterfactual generation is not
implemented. They retain the GeoConceptNet checkpoint provenance warning and
clarify that the checkpoint weights are not committed.

## Main-branch preservation

Protected-path comparison:

```powershell
git rev-parse origin/main
git diff --name-only origin/main...HEAD
$changed = git --no-pager diff --name-only origin/main...HEAD
$protected = $changed | Where-Object {
    $_ -match '^(data/processed/|configs/|reports/member4/|src/geoconcept_xai/models/geoconceptnet\.py$|scripts/preprocess|scripts/create.*split|src/geoconcept_xai/data/)'
}
if ($protected) { $protected } else { 'PROTECTED_BRANCH_CHANGES: none' }
git diff --check
```

The baseline database comparison used these read-only commands:

```powershell
@'
import collections
import pathlib
import sqlite3
import subprocess
import tempfile
blob = subprocess.check_output(['git', 'show', 'origin/main:data/geoconcept_xai.db'])
with tempfile.TemporaryDirectory(prefix='geoconcept-main-db-') as tmp:
    path = pathlib.Path(tmp) / 'main.sqlite'
    path.write_bytes(blob)
    main = sqlite3.connect(f'file:{path}?mode=ro', uri=True)
    current = sqlite3.connect('file:data/geoconcept_xai.db?mode=ro', uri=True)
    run_ids = [r[0] for r in main.execute("SELECT run_id FROM runs WHERE model_id='baseline_cnn_v1'")]
    print('BASELINE_RUN_IDS=', run_ids)
    checks = [
        ('datasets', "dataset_id IN (SELECT dataset_id FROM runs WHERE model_id='baseline_cnn_v1')"),
        ('splits', "split_id IN (SELECT split_id FROM runs WHERE model_id='baseline_cnn_v1')"),
        ('models', "model_id='baseline_cnn_v1'"),
        ('runs', "model_id='baseline_cnn_v1'"),
    ]
    for table in ('metrics', 'artifacts', 'geographic_results', 'calibration_results',
                  'uncertainty_results', 'training_epochs'):
        checks.append((table, f"run_id IN ({','.join(repr(x) for x in run_ids)})"))
    all_preserved = True
    for table, where in checks:
        old = collections.Counter(tuple(r) for r in main.execute(f'SELECT * FROM {table} WHERE {where}'))
        new = collections.Counter(tuple(r) for r in current.execute(f'SELECT * FROM {table} WHERE {where}'))
        preserved = not (old - new)
        identical = old == new
        print(f'{table}: origin={sum(old.values())} current={sum(new.values())} original_rows_preserved={preserved} identical={identical}')
        all_preserved &= preserved
    print('ALL_ORIGIN_BASELINE_ROWS_PRESERVED=', all_preserved)
    main.close()
    current.close()
'@ | .\.venv\Scripts\python.exe -
```

Results:

- `origin/main`: `249ea1896b45e99654e3171708098b1f3249052f`; GitHub reports PR #4
  base `main` at that same SHA.
- `PROTECTED_BRANCH_CHANGES: none`; no branch changes were present under
  `data/processed`, `configs`, `reports/member4`, the GeoConceptNet model
  architecture, preprocessing/split-generation paths, or `src/geoconcept_xai/data/`.
- No protected files were modified in the working tree.
- A read-only comparison against the `origin/main` SQLite database found all
  original baseline dataset, split, model, run, metric, geographic,
  calibration, uncertainty, and training-epoch rows unchanged. All 15 original
  baseline artifact rows were preserved. The feature branch adds one
  supplemental `evaluation_report_json` artifact to
  `member4_run_seed_20261214_final`, pointing to
  `reports/geoconceptnet/release_evaluation_current_member4/baseline_analysis.json`;
  it does not replace baseline metrics or reports.
- The registered GeoConceptNet run remains `unverified`:
  `geoconceptnet_release_current_member4` / `geoconceptnet_release_v1`.
  Its report identifies manifest, split-metadata, and normalization hash
  mismatches and explicitly says it is not verified held-out performance or an
  equivalent Member 4 comparison.
- The report and docs state that the split is spatially separated at sample
  level using the 1,280 m proximity-connected component protocol; it is not
  source-scene-independent or a contiguous unseen-region holdout.

The main-branch check does not claim that the complete feature branch is
documentation-only: its already-approved implementation adds the separate
GeoConceptNet evaluation and its run registration. The changes made for this
review request are documentation-only.

## Verification commands and results

### Python unit tests

Started `2026-12-26T01:36:12.4220385+05:30`; finished
`2026-12-26T01:40:27.4017487+05:30`.

```powershell
$env:PYTHONPATH = "src"
$env:PYTHONDONTWRITEBYTECODE = "1"
.\.venv\Scripts\python.exe -m unittest discover -s tests -p "test_*.py"
```

```text
Ran 151 tests in 215.918s
OK
EXIT_CODE=0
```

### React lint

Started `2026-12-26T01:36:11.9923274+05:30`; finished
`2026-12-26T01:36:26.4108858+05:30`.

```powershell
Push-Location react-dashboard
npm run lint
Pop-Location
```

```text
> react-dashboard@0.0.0 lint
> eslint .
EXIT_CODE=0
```

### React production build

The final isolated build started `2026-12-26T01:41:02.9279580+05:30` and
finished `2026-12-26T01:41:05.2767150+05:30`.

```powershell
Push-Location react-dashboard
.\node_modules\.bin\vite.cmd build "--outDir=dist-verify-96cd44cb7ba4496f9603c53066fa940f"
Pop-Location
```

```text
vite v8.4.5 building client environment for production...
✓ 17 modules transformed.
dist-verify-96cd44cb7ba4496f9603c53066fa940f/index.html
dist-verify-96cd44cb7ba4496f9603c53066fa940f/assets/index-RYxE_T1u.css
dist-verify-96cd44cb7ba4496f9603c53066fa940f/assets/index-CnHHIn0Z.js
✓ built in 467ms
TEMP_BUILD_OUTPUT_FILES=5
TEMP_BUILD_CLEANED=1
EXIT_CODE=0
```

An initial attempt to pass an absolute `--outDir` through `npm run build` failed
because Vite treated that path as the project root and could not resolve
`index.html`. A subsequent `npm run build` succeeded but npm did not forward
the requested output-directory option, so it regenerated the pre-existing,
ignored `react-dashboard/dist`. The direct Vite CLI command above then
successfully built to a unique relative directory; that temporary directory
was removed. No build output was staged.

### API health and report/SVG serving

Started `2026-12-26T01:42:51` on `127.0.0.1:8765`; endpoint checks ran from
`2026-12-26T01:42:58.7738442+05:30` to
`2026-12-26T01:42:59.9104287+05:30`. The temporary API process was stopped
afterward.

```powershell
$env:PYTHONPATH = "src"
.\.venv\Scripts\python.exe -m uvicorn geoconcept_xai.api.app:app --host 127.0.0.1 --port 8765

Invoke-RestMethod http://127.0.0.1:8765/health
Invoke-RestMethod http://127.0.0.1:8765/runs/geoconceptnet_release_current_member4
Invoke-RestMethod http://127.0.0.1:8765/reports/geoconceptnet_release_current_member4
Invoke-WebRequest http://127.0.0.1:8765/reports/geoconceptnet_release_current_member4/visualizations/reliability_diagram -UseBasicParsing
Invoke-RestMethod http://127.0.0.1:8765/reports/member4_run_seed_20261214_final
```

```text
HEALTH=healthy
RUN_ID=geoconceptnet_release_current_member4 STATUS=unverified MODEL_ID=geoconceptnet_release_v1
REPORT_RUN_ID=geoconceptnet_release_current_member4 EVALUATION_STATUS=unverified_provenance_mismatch
SVG_STATUS=200 CONTENT_TYPE=image/svg+xml SVG_MARKUP=True
BASELINE_REPORT_RUN_ID=member4_run_seed_20261214_final
EXIT_CODE=0
```

### SQLite integrity

Started `2026-12-26T01:36:12.1253856+05:30`; finished
`2026-12-26T01:36:12.6037141+05:30`.

```powershell
.\.venv\Scripts\python.exe -c "import sqlite3; c=sqlite3.connect('file:data/geoconcept_xai.db?mode=ro', uri=True); print(c.execute('PRAGMA integrity_check').fetchone()[0]); c.close()"
```

```text
INTEGRITY=ok
EXIT_CODE=0
```

Checkpoint loading was not repeated: the prior checkpoint validation and
strict-load evidence remain unchanged, and this documentation-only request did
not require reloading or retraining.

## Worktree notes

At verification time the branch was `feature/geoconceptnet-evaluation` at
`9f1e0512f3630e9f756830b7f44cf7052e324aaf`. The documentation changes were
uncommitted. Three unrelated local files remained untracked and untouched:
`GeoConceptNet_Release.zip`,
`artifacts/geoconceptnet_release/GeoConceptNet_Release/training_history.csv`,
and `data/geoconcept_xai.db.audit_backup_20261225.db`. The documentation diff
contained no user-profile absolute paths. No secrets were added. The unique
temporary Vite build directory and failed empty temporary output directory
were removed.

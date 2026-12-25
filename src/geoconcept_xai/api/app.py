"""FastAPI application for GeoConcept-XAI."""

import json
import os
import sqlite3
from pathlib import Path

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import Response

from geoconcept_xai.evidence.store import (
    get_calibration_results,
    get_geographic_results,
    get_run_artifacts,
    get_run_metrics,
    get_run_overview,
    get_runs,
    get_uncertainty_results,
)

app = FastAPI(
    title="GeoConcept-XAI API",
    description="Geographic reliability, uncertainty, calibration, and evidence services.",
    version="0.2.0",
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173",
        "http://localhost:5174",
        "http://127.0.0.1:5174",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)
PROJECT_ROOT = Path(__file__).resolve().parents[3]
DATABASE_PATH = os.getenv(
    "GEOCONCEPT_XAI_DB",
    str(PROJECT_ROOT / "data" / "geoconcept_xai.db"),
)


def _require_run(run_id: str) -> dict:
    try:
        run = get_run_overview(DATABASE_PATH, run_id)
    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error)) from error
    except (OSError, sqlite3.Error) as error:
        raise HTTPException(status_code=500, detail=str(error)) from error
    if run is None:
        raise HTTPException(status_code=404, detail=f"Run not found: {run_id}")
    return run


def _report_path(run_id: str) -> tuple[dict | None, Path | None]:
    try:
        artifacts = get_run_artifacts(DATABASE_PATH, run_id)
    except (OSError, sqlite3.Error, ValueError) as error:
        raise HTTPException(status_code=500, detail=str(error)) from error
    report_artifact = next(
        (
            artifact for artifact in artifacts
            if artifact["artifact_type"] == "evaluation_report_json"
        ),
        None,
    )
    if report_artifact is None:
        return None, None
    artifact_path = Path(report_artifact["path"])
    if artifact_path.is_absolute():
        raise HTTPException(status_code=400, detail="Report artifact path must be relative")
    resolved = (PROJECT_ROOT / artifact_path).resolve()
    if not resolved.is_relative_to(PROJECT_ROOT):
        raise HTTPException(status_code=400, detail="Report artifact path is outside the project")
    if not resolved.is_file():
        raise HTTPException(status_code=404, detail="Evaluation report artifact is missing")
    try:
        with resolved.open("r", encoding="utf-8") as stream:
            report = json.load(stream)
    except json.JSONDecodeError as error:
        raise HTTPException(status_code=500, detail="Evaluation report is invalid JSON") from error
    except OSError as error:
        raise HTTPException(status_code=500, detail="Unable to read evaluation report") from error
    if not isinstance(report, dict):
        raise HTTPException(status_code=500, detail="Evaluation report must be a JSON object")
    return report, resolved


def _report_for_run(run_id: str) -> dict | None:
    report, _ = _report_path(run_id)
    return report


@app.get("/", tags=["Health"])
def root():
    return {
        "project": "GeoConcept-XAI",
        "status": "running",
        "message": "GeoConcept-XAI API is ready",
    }


@app.get("/health", tags=["Health"])
def health_check():
    return {"status": "healthy"}


@app.get("/runs", tags=["Run Overview"])
def list_runs(model_id: str | None = Query(default=None)):
    try:
        results = get_runs(DATABASE_PATH, model_id=model_id)
    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error)) from error
    except (OSError, sqlite3.Error) as error:
        raise HTTPException(status_code=500, detail=str(error)) from error
    return {"run_count": len(results), "runs": results}


@app.get("/runs/{run_id}", tags=["Run Overview"])
def run_overview(run_id: str):
    return _require_run(run_id)


@app.get("/reports/{run_id}", tags=["Evaluation Reports"])
def evaluation_report(run_id: str):
    _require_run(run_id)
    report = _report_for_run(run_id)
    if report is None:
        raise HTTPException(
            status_code=404,
            detail=f"Evaluation report not registered for run: {run_id}",
        )
    return report


@app.get(
    "/reports/{run_id}/visualizations/{name}",
    tags=["Evaluation Reports"],
    response_class=Response,
)
def report_visualization(run_id: str, name: str):
    _require_run(run_id)
    report, _ = _report_path(run_id)
    if report is None:
        raise HTTPException(
            status_code=404,
            detail=f"Evaluation report not registered for run: {run_id}",
        )
    artifacts = report.get("artifacts", {})
    relative_path = artifacts.get(name)
    if not isinstance(relative_path, str):
        raise HTTPException(status_code=404, detail=f"Visualization not found: {name}")
    path = Path(relative_path)
    if path.is_absolute() or path.suffix.lower() != ".svg":
        raise HTTPException(status_code=400, detail="Invalid visualization artifact path")
    resolved = (PROJECT_ROOT / path).resolve()
    if not resolved.is_relative_to(PROJECT_ROOT):
        raise HTTPException(status_code=400, detail="Visualization path is outside the project")
    if not resolved.is_file():
        raise HTTPException(status_code=404, detail="Visualization artifact is missing")
    try:
        content = resolved.read_text(encoding="utf-8")
    except OSError as error:
        raise HTTPException(status_code=500, detail="Unable to read visualization artifact") from error
    return Response(content=content, media_type="image/svg+xml")


@app.get("/geographic/{run_id}", tags=["Geographic Reliability"])
def geographic_reliability(run_id: str):
    _require_run(run_id)
    report = _report_for_run(run_id)
    if report is not None:
        results = report.get("geographic_reliability", {})
        components = results.get("components", [])
        return {
            "run_id": run_id,
            "component_count": results.get("component_count", len(components)),
            "results": components,
        }
    try:
        results = get_geographic_results(DATABASE_PATH, run_id)
    except (ValueError, OSError, sqlite3.Error) as error:
        raise HTTPException(status_code=500, detail=str(error)) from error
    return {
        "run_id": run_id,
        "component_count": len(results),
        "results": results,
    }


@app.get("/calibration/{run_id}", tags=["Calibration"])
def calibration_summary(run_id: str):
    _require_run(run_id)
    report = _report_for_run(run_id)
    if report is not None:
        return {
            "run_id": run_id,
            "results": [{
                "evaluation_split": report.get("evaluation_split"),
                **report.get("calibration", {}),
            }],
        }
    try:
        return {
            "run_id": run_id,
            "results": get_calibration_results(DATABASE_PATH, run_id),
        }
    except (ValueError, OSError, sqlite3.Error) as error:
        raise HTTPException(status_code=500, detail=str(error)) from error


@app.get("/uncertainty/{run_id}", tags=["Predictive Uncertainty"])
def uncertainty_summary(run_id: str):
    _require_run(run_id)
    report = _report_for_run(run_id)
    if report is not None:
        return {
            "run_id": run_id,
            "results": [{
                "evaluation_split": report.get("evaluation_split"),
                **report.get("uncertainty", {}),
            }],
        }
    try:
        return {
            "run_id": run_id,
            "results": get_uncertainty_results(DATABASE_PATH, run_id),
        }
    except (ValueError, OSError, sqlite3.Error) as error:
        raise HTTPException(status_code=500, detail=str(error)) from error


@app.get("/evidence/{run_id}", tags=["Evidence and Provenance"])
def evidence_summary(run_id: str):
    run = _require_run(run_id)
    try:
        artifacts = get_run_artifacts(DATABASE_PATH, run_id)
    except (ValueError, OSError, sqlite3.Error) as error:
        raise HTTPException(status_code=500, detail=str(error)) from error
    return {"run_id": run_id, "run": run, "artifacts": artifacts}


@app.get("/metrics/{run_id}", tags=["Model Evaluation Metrics"])
def model_evaluation_metrics(run_id: str):
    _require_run(run_id)
    try:
        metrics = get_run_metrics(DATABASE_PATH, run_id)
    except (ValueError, OSError, sqlite3.Error) as error:
        raise HTTPException(status_code=500, detail=str(error)) from error
    return {
        "run_id": run_id,
        "metric_count": len(metrics),
        "metrics": metrics,
    }

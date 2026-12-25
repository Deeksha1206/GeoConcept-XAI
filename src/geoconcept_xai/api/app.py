
"""FastAPI application for GeoConcept-XAI."""

import os
import sqlite3
from pathlib import Path

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from geoconcept_xai.evidence.store import (
    get_calibration_results,
    get_geographic_results,
    get_run_artifacts,
    get_run_overview,
    get_run_metrics,
    get_uncertainty_results,
)
app = FastAPI(
    title="GeoConcept-XAI API",
    description="Geographic reliability, uncertainty, calibration, and evidence services.",
    version="0.1.0",
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173", "http://localhost:5174", "http://127.0.0.1:5174"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)
PROJECT_ROOT = Path(__file__).resolve().parents[3]
DATABASE_PATH = os.getenv(
    "GEOCONCEPT_XAI_DB",
    str(PROJECT_ROOT / "data" / "geoconcept_xai.db"),
)


@app.get("/", tags=["Health"])
def root():
    return {
        "project": "GeoConcept-XAI",
        "status": "running",
        "message": "GeoConcept-XAI API is ready",
    }


@app.get("/health", tags=["Health"])
def health_check():
    return {
        "status": "healthy",
    }


@app.get("/runs/{run_id}", tags=["Run Overview"])
def run_overview(run_id: str, database_path: str = Query(default=DATABASE_PATH)):
    try:
        run = get_run_overview(database_path, run_id)
    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error)) from error
    except (OSError, sqlite3.Error) as error:
        raise HTTPException(status_code=500, detail=str(error)) from error
    if run is None:
        raise HTTPException(status_code=404, detail=f"Run not found: {run_id}")
    return run


@app.get("/geographic/{run_id}", tags=["Geographic Reliability"])
def geographic_reliability(
    run_id: str,
    database_path: str = Query(default=DATABASE_PATH),
):
    """Return saved geographic reliability results for an experiment run."""
    try:
        if get_run_overview(database_path, run_id) is None:
            raise HTTPException(status_code=404, detail=f"Run not found: {run_id}")
        results = get_geographic_results(database_path, run_id)
    except (ValueError, OSError) as error:
        raise HTTPException(
            status_code=400,
            detail=str(error),
        ) from error

    return {
        "run_id": run_id,
        "database": database_path,
        "component_count": len(results),
        "results": results,
    }
@app.get("/calibration/{run_id}", tags=["Calibration"])
def calibration_summary(run_id: str, database_path: str = Query(default=DATABASE_PATH)):
    try:
        if get_run_overview(database_path, run_id) is None:
            raise HTTPException(status_code=404, detail=f"Run not found: {run_id}")
        return {"run_id": run_id, "results": get_calibration_results(database_path, run_id)}
    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error)) from error
    except (OSError, sqlite3.Error) as error:
        raise HTTPException(status_code=500, detail=str(error)) from error


@app.get("/uncertainty/{run_id}", tags=["Predictive Uncertainty"])
def uncertainty_summary(run_id: str, database_path: str = Query(default=DATABASE_PATH)):
    try:
        if get_run_overview(database_path, run_id) is None:
            raise HTTPException(status_code=404, detail=f"Run not found: {run_id}")
        return {"run_id": run_id, "results": get_uncertainty_results(database_path, run_id)}
    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error)) from error
    except (OSError, sqlite3.Error) as error:
        raise HTTPException(status_code=500, detail=str(error)) from error


@app.get("/evidence/{run_id}", tags=["Evidence and Provenance"])
def evidence_summary(run_id: str, database_path: str = Query(default=DATABASE_PATH)):
    try:
        run = get_run_overview(database_path, run_id)
        if run is None:
            raise HTTPException(status_code=404, detail=f"Run not found: {run_id}")
        return {"run_id": run_id, "run": run, "artifacts": get_run_artifacts(database_path, run_id)}
    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error)) from error
    except (OSError, sqlite3.Error) as error:
        raise HTTPException(status_code=500, detail=str(error)) from error


@app.get("/metrics/{run_id}", tags=["Model Evaluation Metrics"])
def model_evaluation_metrics(
    run_id: str,
    database_path: str = Query(default=DATABASE_PATH),
):
    """Return saved model evaluation metrics for an experiment run."""
    try:
        if get_run_overview(database_path, run_id) is None:
            raise HTTPException(status_code=404, detail=f"Run not found: {run_id}")
        metrics = get_run_metrics(database_path, run_id)
    except (ValueError, OSError) as error:
        raise HTTPException(
            status_code=400,
            detail=str(error),
        ) from error

    return {
        "run_id": run_id,
        "database": database_path,
        "metric_count": len(metrics),
        "metrics": metrics,
    }
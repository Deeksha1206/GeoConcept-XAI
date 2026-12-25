#!/usr/bin/env python
"""Register verified evidence links for the canonical Member 4 run."""

from __future__ import annotations

import sqlite3
import sys
from contextlib import closing
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from geoconcept_xai.evidence.store import register_evidence_link

DATABASE_PATH = PROJECT_ROOT / "data" / "geoconcept_xai.db"
CANONICAL_RUN_ID = "member4_run_seed_20261214_final"


def main() -> None:
    artifact_ids: list[str]
    metric_ids: list[tuple[str, str]]
    geographic_ids: list[str]
    calibration_ids: list[str]
    uncertainty_ids: list[str]

    with closing(sqlite3.connect(DATABASE_PATH)) as connection:
        connection.row_factory = sqlite3.Row

        if connection.execute(
            "SELECT 1 FROM runs WHERE run_id = ?", (CANONICAL_RUN_ID,)
        ).fetchone() is None:
            raise RuntimeError(f"Canonical run is missing: {CANONICAL_RUN_ID}")

        artifact_ids = [row["artifact_id"] for row in connection.execute(
            "SELECT artifact_id FROM artifacts WHERE run_id = ?", (CANONICAL_RUN_ID,)
        )]
        metric_ids = [(str(row["metric_id"]), row["metric_name"]) for row in connection.execute(
            "SELECT metric_id, metric_name FROM metrics WHERE run_id = ?", (CANONICAL_RUN_ID,)
        )]
        geographic_ids = [str(row["result_id"]) for row in connection.execute(
            "SELECT result_id FROM geographic_results WHERE run_id = ?", (CANONICAL_RUN_ID,)
        )]
        calibration_ids = [str(row["calibration_id"]) for row in connection.execute(
            "SELECT calibration_id FROM calibration_results WHERE run_id = ?", (CANONICAL_RUN_ID,)
        )]
        uncertainty_ids = [str(row["uncertainty_id"]) for row in connection.execute(
            "SELECT uncertainty_id FROM uncertainty_results WHERE run_id = ?", (CANONICAL_RUN_ID,)
        )]

    register_evidence_link(
        DATABASE_PATH,
        "dataset",
        "eurosat_ms_v2",
        "contains_split",
        "split",
        "eurosat_spatial_v1",
        {"designation": "spatially_separated_sample_level"},
    )
    register_evidence_link(
        DATABASE_PATH, "run", CANONICAL_RUN_ID, "uses_dataset",
        "dataset", "eurosat_ms_v2", {"role": "evaluation"}
    )
    register_evidence_link(
        DATABASE_PATH, "run", CANONICAL_RUN_ID, "uses_split",
        "split", "eurosat_spatial_v1", {"role": "test_split"}
    )
    register_evidence_link(
        DATABASE_PATH, "run", CANONICAL_RUN_ID, "uses_model",
        "model", "baseline_cnn_v1", {"checkpoint_epoch": 8}
    )

    for artifact_id in artifact_ids:
        register_evidence_link(
            DATABASE_PATH, "run", CANONICAL_RUN_ID, "has_artifact",
            "artifact", artifact_id, {}
        )

    for metric_id, metric_name in metric_ids:
        register_evidence_link(
            DATABASE_PATH, "run", CANONICAL_RUN_ID, "reports_metric",
            "metric", metric_id, {"metric_name": metric_name}
        )

    for geographic_id in geographic_ids:
        register_evidence_link(
            DATABASE_PATH, "run", CANONICAL_RUN_ID, "reports_geographic_result",
            "geographic_result", geographic_id, {}
        )

    for calibration_id in calibration_ids:
        register_evidence_link(
            DATABASE_PATH, "run", CANONICAL_RUN_ID, "reports_calibration",
            "calibration_result", calibration_id, {}
        )

    for uncertainty_id in uncertainty_ids:
        register_evidence_link(
            DATABASE_PATH, "run", CANONICAL_RUN_ID, "reports_uncertainty",
            "uncertainty_result", uncertainty_id, {}
        )

    with closing(sqlite3.connect(DATABASE_PATH)) as connection:
        link_count = connection.execute("SELECT COUNT(*) FROM evidence_links").fetchone()[0]
        foreign_key_errors = connection.execute("PRAGMA foreign_key_check").fetchall()

    print(f"canonical_run={CANONICAL_RUN_ID}")
    print(f"evidence_links={link_count}")
    print(f"foreign_key_errors={len(foreign_key_errors)}")


if __name__ == "__main__":
    main()

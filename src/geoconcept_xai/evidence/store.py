
"""SQLite storage for the GeoConcept-XAI evidence graph."""

from __future__ import annotations

import json
import sqlite3
from contextlib import closing
from pathlib import Path
SCHEMA = """
PRAGMA foreign_keys = ON;

CREATE TABLE IF NOT EXISTS datasets (
    dataset_id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    version TEXT,
    source TEXT,
    provenance_json TEXT NOT NULL DEFAULT '{}'
);

CREATE TABLE IF NOT EXISTS splits (
    split_id TEXT PRIMARY KEY,
    dataset_id TEXT NOT NULL,
    designation TEXT NOT NULL,
    manifest_sha256 TEXT,
    metadata_sha256 TEXT,
    FOREIGN KEY (dataset_id) REFERENCES datasets(dataset_id)
);

CREATE TABLE IF NOT EXISTS models (
    model_id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    architecture_json TEXT NOT NULL DEFAULT '{}',
    config_sha256 TEXT
);

CREATE TABLE IF NOT EXISTS runs (
    run_id TEXT PRIMARY KEY,
    experiment_name TEXT NOT NULL,
    status TEXT NOT NULL CHECK (
        status IN ('completed', 'planned', 'unverified')
    ),
    dataset_id TEXT,
    split_id TEXT,
    model_id TEXT,
    seed INTEGER,
    environment_json TEXT NOT NULL DEFAULT '{}',
    config_json TEXT NOT NULL DEFAULT '{}',
    started_at TEXT,
    completed_at TEXT,
    interpretation_limits TEXT,
    FOREIGN KEY (dataset_id) REFERENCES datasets(dataset_id),
    FOREIGN KEY (split_id) REFERENCES splits(split_id),
    FOREIGN KEY (model_id) REFERENCES models(model_id)
);

CREATE TABLE IF NOT EXISTS artifacts (
    artifact_id TEXT PRIMARY KEY,
    run_id TEXT,
    artifact_type TEXT NOT NULL,
    path TEXT NOT NULL,
    sha256 TEXT,
    metadata_json TEXT NOT NULL DEFAULT '{}',
    FOREIGN KEY (run_id) REFERENCES runs(run_id)
);

CREATE TABLE IF NOT EXISTS metrics (
    metric_id INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id TEXT NOT NULL,
    metric_name TEXT NOT NULL,
    metric_value REAL NOT NULL,
    evaluation_split TEXT,
    class_label TEXT,
    FOREIGN KEY (run_id) REFERENCES runs(run_id)
);

CREATE TABLE IF NOT EXISTS training_epochs (
    run_id TEXT NOT NULL,
    epoch INTEGER NOT NULL,
    train_loss REAL,
    train_accuracy REAL,
    validation_loss REAL,
    validation_accuracy REAL,
    validation_macro_f1 REAL,
    validation_balanced_accuracy REAL,
    epoch_seconds REAL,
    working_set_bytes INTEGER,
    peak_working_set_bytes INTEGER,
    learning_rate REAL,
    selected_as_best INTEGER NOT NULL DEFAULT 0,
    PRIMARY KEY (run_id, epoch),
    FOREIGN KEY (run_id) REFERENCES runs(run_id)
);

CREATE TABLE IF NOT EXISTS geographic_results (
    result_id INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id TEXT NOT NULL,
    component_id TEXT NOT NULL,
    sample_count INTEGER NOT NULL,
    accuracy REAL,
    macro_f1 REAL,
    status TEXT NOT NULL,
    FOREIGN KEY (run_id) REFERENCES runs(run_id)
);

CREATE TABLE IF NOT EXISTS calibration_results (
    calibration_id INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id TEXT NOT NULL,
    evaluation_split TEXT NOT NULL,
    ece REAL NOT NULL,
    brier_score REAL NOT NULL,
    num_bins INTEGER NOT NULL,
    sample_count INTEGER NOT NULL,
    calibration_bins_json TEXT NOT NULL DEFAULT '[]',
    FOREIGN KEY (run_id) REFERENCES runs(run_id)
);

CREATE TABLE IF NOT EXISTS uncertainty_results (
    uncertainty_id INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id TEXT NOT NULL,
    evaluation_split TEXT NOT NULL,
    mean_confidence REAL NOT NULL,
    median_confidence REAL NOT NULL,
    minimum_confidence REAL NOT NULL,
    maximum_confidence REAL NOT NULL,
    mean_predictive_entropy REAL NOT NULL,
    mean_normalized_entropy REAL NOT NULL,
    FOREIGN KEY (run_id) REFERENCES runs(run_id)
);

CREATE TABLE IF NOT EXISTS evidence_links (
    link_id INTEGER PRIMARY KEY AUTOINCREMENT,
    source_type TEXT NOT NULL,
    source_id TEXT NOT NULL,
    relationship TEXT NOT NULL,
    target_type TEXT NOT NULL,
    target_id TEXT NOT NULL,
    metadata_json TEXT NOT NULL DEFAULT '{}',
    UNIQUE (
        source_type, source_id, relationship,
        target_type, target_id
    )
);

CREATE INDEX IF NOT EXISTS idx_runs_status
    ON runs(status);

CREATE INDEX IF NOT EXISTS idx_artifacts_run
    ON artifacts(run_id);

CREATE INDEX IF NOT EXISTS idx_metrics_run
    ON metrics(run_id);

CREATE INDEX IF NOT EXISTS idx_evidence_source
    ON evidence_links(source_type, source_id);

"""


def initialize_database(database_path: str | Path) -> None:
    """Create the evidence graph schema at the supplied database path."""
    path = Path(database_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    with closing(sqlite3.connect(path)) as connection:
        connection.executescript(SCHEMA)


def register_dataset(
    database_path: str | Path,
    dataset_id: str,
    name: str,
    version: str,
    source: str,
    provenance: dict,
) -> None:
    """Register dataset identity and provenance in the evidence graph."""
    if not dataset_id.strip():
        raise ValueError("dataset_id must not be empty")

    if not name.strip():
        raise ValueError("name must not be empty")

    with closing(sqlite3.connect(database_path)) as connection:
        connection.execute(
            """
            INSERT INTO datasets (
                dataset_id, name, version, source, provenance_json
            )
            VALUES (?, ?, ?, ?, ?)
            """,
            (
                dataset_id,
                name,
                version,
                source,
                json.dumps(provenance, sort_keys=True),
            ),
        )
        connection.commit()


def register_split(
    database_path: str | Path,
    split_id: str,
    dataset_id: str,
    designation: str,
    manifest_sha256: str,
    metadata_sha256: str,
) -> None:
    """Register a dataset split and its provenance hashes."""
    if not split_id.strip():
        raise ValueError("split_id must not be empty")

    if not dataset_id.strip():
        raise ValueError("dataset_id must not be empty")

    if not designation.strip():
        raise ValueError("designation must not be empty")

    with closing(sqlite3.connect(database_path)) as connection:
        connection.execute("PRAGMA foreign_keys = ON")
        connection.execute(
            """
            INSERT INTO splits (
                split_id,
                dataset_id,
                designation,
                manifest_sha256,
                metadata_sha256
            )
            VALUES (?, ?, ?, ?, ?)
            """,
            (
                split_id,
                dataset_id,
                designation,
                manifest_sha256,
                metadata_sha256,
            ),
        )
        connection.commit()
def register_model(
    database_path: str | Path,
    model_id: str,
    name: str,
    architecture: dict,
    config_sha256: str,
) -> None:
    """Register model architecture and configuration provenance."""
    if not model_id.strip():
        raise ValueError("model_id must not be empty")

    if not name.strip():
        raise ValueError("name must not be empty")

    with closing(sqlite3.connect(database_path)) as connection:
        connection.execute(
            """
            INSERT INTO models (
                model_id, name, architecture_json, config_sha256
            )
            VALUES (?, ?, ?, ?)
            """,
            (
                model_id,
                name,
                json.dumps(architecture, sort_keys=True),
                config_sha256,
            ),
        )
        connection.commit()
def register_run(
    database_path: str | Path,
    run_id: str,
    experiment_name: str,
    status: str,
    dataset_id: str,
    split_id: str,
    model_id: str,
    seed: int,
    environment: dict,
    config: dict,
    started_at: str | None = None,
    completed_at: str | None = None,
    interpretation_limits: str = "",
) -> None:
    """Register an experiment run and its provenance."""
    if not run_id.strip():
        raise ValueError("run_id must not be empty")

    if not experiment_name.strip():
        raise ValueError("experiment_name must not be empty")

    with closing(sqlite3.connect(database_path)) as connection:
        connection.execute("PRAGMA foreign_keys = ON")
        connection.execute(
            """
            INSERT INTO runs (
                run_id,
                experiment_name,
                status,
                dataset_id,
                split_id,
                model_id,
                seed,
                environment_json,
                config_json,
                started_at,
                completed_at,
                interpretation_limits
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                run_id,
                experiment_name,
                status,
                dataset_id,
                split_id,
                model_id,
                seed,
                json.dumps(environment, sort_keys=True),
                json.dumps(config, sort_keys=True),
                started_at,
                completed_at,
                interpretation_limits,
            ),
        )
        connection.commit()
def register_artifact(
    database_path: str | Path,
    artifact_id: str,
    run_id: str | None,
    artifact_type: str,
    path: str,
    sha256: str,
    metadata: dict,
) -> None:
    """Register an artifact and its provenance metadata."""
    if not artifact_id.strip():
        raise ValueError("artifact_id must not be empty")

    if not artifact_type.strip():
        raise ValueError("artifact_type must not be empty")

    if not path.strip():
        raise ValueError("path must not be empty")

    if not sha256.strip():
        raise ValueError("sha256 must not be empty")

    with closing(sqlite3.connect(database_path)) as connection:
        connection.execute("PRAGMA foreign_keys = ON")
        connection.execute(
            """
            INSERT INTO artifacts (
                artifact_id,
                run_id,
                artifact_type,
                path,
                sha256,
                metadata_json
            )
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (
                artifact_id,
                run_id,
                artifact_type,
                path,
                sha256,
                json.dumps(metadata, sort_keys=True),
            ),
        )
        connection.commit()
def register_metric(
    database_path: str | Path,
    run_id: str,
    metric_name: str,
    metric_value: float,
    evaluation_split: str,
    class_label: str | None = None,
) -> None:
    """Register an evaluation metric for an experiment run."""
    if not run_id.strip():
        raise ValueError("run_id must not be empty")

    if not metric_name.strip():
        raise ValueError("metric_name must not be empty")

    if not evaluation_split.strip():
        raise ValueError("evaluation_split must not be empty")

    with closing(sqlite3.connect(database_path)) as connection:
        connection.execute("PRAGMA foreign_keys = ON")
        connection.execute(
            """
            INSERT INTO metrics (
                run_id,
                metric_name,
                metric_value,
                evaluation_split,
                class_label
            )
            VALUES (?, ?, ?, ?, ?)
            """,
            (
                run_id,
                metric_name,
                metric_value,
                evaluation_split,
                class_label,
            ),
        )
        connection.commit()

def register_geographic_result(
    database_path: str | Path,
    run_id: str,
    component_id: str,
    sample_count: int,
    accuracy: float | None,
    macro_f1: float | None,
    status: str,
) -> None:
    """Register geographic reliability metrics for a spatial component."""
    if not run_id.strip():
        raise ValueError("run_id must not be empty")

    if not component_id.strip():
        raise ValueError("component_id must not be empty")

    if sample_count < 0:
        raise ValueError("sample_count must not be negative")

    if status not in {"reliable", "unreliable", "insufficient_samples", "sufficient_samples"}:
        raise ValueError("invalid geographic reliability status")

    with closing(sqlite3.connect(database_path)) as connection:
        connection.execute("PRAGMA foreign_keys = ON")
        connection.execute(
            """
            INSERT INTO geographic_results (
                run_id,
                component_id,
                sample_count,
                accuracy,
                macro_f1,
                status
            )
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (
                run_id,
                component_id,
                sample_count,
                accuracy,
                macro_f1,
                status,
            ),
        )
        connection.commit()

def register_evidence_link(
    database_path: str | Path,
    source_type: str,
    source_id: str,
    relationship: str,
    target_type: str,
    target_id: str,
    metadata: dict | None = None,
) -> None:
    """Register a validated evidence-graph relationship."""
    if not all((source_type.strip(), source_id.strip(), relationship.strip(), target_type.strip(), target_id.strip())):
        raise ValueError("Evidence link types, IDs, and relationship must not be empty")
    with closing(sqlite3.connect(database_path)) as connection:
        connection.execute("PRAGMA foreign_keys = ON")
        connection.execute(
            """
            INSERT OR IGNORE INTO evidence_links (
                source_type, source_id, relationship,
                target_type, target_id, metadata_json
            ) VALUES (?, ?, ?, ?, ?, ?)
            """,
            (source_type, source_id, relationship, target_type, target_id, json.dumps(metadata or {}, sort_keys=True)),
        )
        connection.commit()


def register_calibration_result(
    database_path: str | Path,
    run_id: str,
    evaluation_split: str,
    ece: float,
    brier_score: float,
    num_bins: int,
    sample_count: int,
    calibration_bins: list[dict],
) -> None:
    with closing(sqlite3.connect(database_path)) as connection:
        connection.execute("PRAGMA foreign_keys = ON")
        connection.execute(
            """
            INSERT INTO calibration_results (
                run_id, evaluation_split, ece, brier_score, num_bins,
                sample_count, calibration_bins_json
            ) VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (run_id, evaluation_split, ece, brier_score, num_bins, sample_count, json.dumps(calibration_bins, sort_keys=True)),
        )
        connection.commit()


def register_uncertainty_result(
    database_path: str | Path,
    run_id: str,
    evaluation_split: str,
    summary: dict,
) -> None:
    with closing(sqlite3.connect(database_path)) as connection:
        connection.execute("PRAGMA foreign_keys = ON")
        connection.execute(
            """
            INSERT INTO uncertainty_results (
                run_id, evaluation_split, mean_confidence, median_confidence,
                minimum_confidence, maximum_confidence,
                mean_predictive_entropy, mean_normalized_entropy
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                run_id,
                evaluation_split,
                summary["mean_confidence"],
                summary["median_confidence"],
                summary["minimum_confidence"],
                summary["maximum_confidence"],
                summary["mean_predictive_entropy"],
                summary["mean_normalized_entropy"],
            ),
        )
        connection.commit()


def get_run_overview(database_path: str | Path, run_id: str) -> dict | None:
    if not run_id.strip():
        raise ValueError("run_id must not be empty")
    with closing(sqlite3.connect(database_path)) as connection:
        connection.row_factory = sqlite3.Row
        row = connection.execute(
            """
            SELECT r.run_id, r.experiment_name, r.status, r.seed,
                   r.environment_json, r.config_json, r.started_at,
                   r.completed_at, r.interpretation_limits,
                   d.dataset_id, d.name AS dataset_name, d.version AS dataset_version,
                   d.source AS dataset_source, d.provenance_json,
                   s.split_id, s.designation, s.manifest_sha256, s.metadata_sha256,
                   m.model_id, m.name AS model_name, m.architecture_json, m.config_sha256
            FROM runs r
            LEFT JOIN datasets d ON d.dataset_id = r.dataset_id
            LEFT JOIN splits s ON s.split_id = r.split_id
            LEFT JOIN models m ON m.model_id = r.model_id
            WHERE r.run_id = ?
            """,
            (run_id,),
        ).fetchone()
    if row is None:
        return None
    result = dict(row)
    for key in ("environment_json", "provenance_json", "architecture_json"):
        result[key] = json.loads(result[key] or "{}")
    result["config"] = json.loads(result.pop("config_json") or "{}")
    return result


def get_calibration_results(database_path: str | Path, run_id: str) -> list[dict]:
    with closing(sqlite3.connect(database_path)) as connection:
        connection.row_factory = sqlite3.Row
        rows = connection.execute(
            """
            SELECT evaluation_split, ece, brier_score, num_bins,
                   sample_count, calibration_bins_json
            FROM calibration_results WHERE run_id = ? ORDER BY evaluation_split
            """,
            (run_id,),
        ).fetchall()
    return [
        {
            **{key: value for key, value in dict(row).items() if key != "calibration_bins_json"},
            "calibration_bins": json.loads(row["calibration_bins_json"]),
        }
        for row in rows
    ]


def get_uncertainty_results(database_path: str | Path, run_id: str) -> list[dict]:
    with closing(sqlite3.connect(database_path)) as connection:
        connection.row_factory = sqlite3.Row
        rows = connection.execute(
            "SELECT evaluation_split, mean_confidence, median_confidence, minimum_confidence, maximum_confidence, mean_predictive_entropy, mean_normalized_entropy FROM uncertainty_results WHERE run_id = ?",
            (run_id,),
        ).fetchall()
    return [dict(row) for row in rows]


def get_geographic_results(
    database_path: str | Path,
    run_id: str,
) -> list[dict]:
    """Retrieve geographic reliability results for a specific run."""
    if not run_id.strip():
        raise ValueError("run_id must not be empty")

    with closing(sqlite3.connect(database_path)) as connection:
        connection.row_factory = sqlite3.Row
        rows = connection.execute(
            """
            SELECT
                component_id,
                sample_count,
                accuracy,
                macro_f1,
                status
            FROM geographic_results
            WHERE run_id = ?
            ORDER BY component_id
            """,
            (run_id,),
        ).fetchall()

    return [dict(row) for row in rows]
def get_run_metrics(
    database_path: str | Path,
    run_id: str,
) -> list[dict]:
    """Retrieve evaluation metrics for a specific experiment run."""
    if not run_id.strip():
        raise ValueError("run_id must not be empty")

    with closing(sqlite3.connect(database_path)) as connection:
        connection.row_factory = sqlite3.Row
        rows = connection.execute(
            """
            SELECT
                metric_name,
                metric_value,
                evaluation_split,
                class_label
            FROM metrics
            WHERE run_id = ?
            ORDER BY evaluation_split, metric_name, class_label
            """,
            (run_id,),
        ).fetchall()

    return [dict(row) for row in rows]

def get_run_artifacts(database_path, run_id: str):
    """Return registered artifacts associated with a run."""
    if not run_id:
        raise ValueError("run_id must not be empty")

    with closing(sqlite3.connect(database_path)) as connection:
        connection.row_factory = sqlite3.Row
        rows = connection.execute(
            """
            SELECT artifact_id, artifact_type, path, sha256, metadata_json
            FROM artifacts
            WHERE run_id = ?
            ORDER BY artifact_id
            """,
            (run_id,),
        ).fetchall()

    return [
        {
            **dict(row),
            "metadata": json.loads(row["metadata_json"]),
        }
        for row in rows
    ]

def get_evidence_graph(database_path: str | Path, run_id: str) -> dict:
    """Return the persisted evidence graph for a run, including linked entities.

    The graph is assembled from the run's registered dataset, split, model,
    artifacts and explicitly stored evidence_links. No synthetic edges are added.
    """
    if not run_id or not run_id.strip():
        raise ValueError("run_id must not be empty")
    with closing(sqlite3.connect(database_path)) as connection:
        connection.row_factory = sqlite3.Row
        run = connection.execute(
            """SELECT r.run_id, r.experiment_name, r.status,
                      r.dataset_id, r.split_id, r.model_id
               FROM runs r WHERE r.run_id = ?""", (run_id,)
        ).fetchone()
        if run is None:
            return {"run_id": run_id, "nodes": [], "edges": []}
        run = dict(run)
        nodes = [{"id": run_id, "type": "run", "label": run["experiment_name"], "status": run["status"]}]
        linked = [("dataset", run.get("dataset_id")), ("split", run.get("split_id")), ("model", run.get("model_id"))]
        for entity_type, entity_id in linked:
            if not entity_id:
                continue
            if entity_type == "dataset":
                row = connection.execute("SELECT name AS label, version FROM datasets WHERE dataset_id = ?", (entity_id,)).fetchone()
            elif entity_type == "split":
                row = connection.execute("SELECT designation AS label FROM splits WHERE split_id = ?", (entity_id,)).fetchone()
            else:
                row = connection.execute("SELECT name AS label FROM models WHERE model_id = ?", (entity_id,)).fetchone()
            if row:
                nodes.append({"id": entity_id, "type": entity_type, **dict(row)})
        artifact_rows = connection.execute(
            "SELECT artifact_id, artifact_type, path, sha256 FROM artifacts WHERE run_id = ? ORDER BY artifact_id",
            (run_id,),
        ).fetchall()
        for row in artifact_rows:
            item = dict(row)
            nodes.append({"id": item["artifact_id"], "type": "artifact", "label": item["artifact_type"], "path": item["path"], "sha256": item["sha256"]})
        edges = []
        for entity_type, entity_id in linked:
            if entity_id:
                edges.append({"source": run_id, "target": entity_id, "relationship": "uses"})
        for item in artifact_rows:
            edges.append({"source": run_id, "target": item["artifact_id"], "relationship": "produced"})
        explicit = connection.execute(
            """SELECT source_type, source_id, relationship, target_type, target_id, metadata_json
               FROM evidence_links
               WHERE (source_type = 'run' AND source_id = ?)
                  OR (target_type = 'run' AND target_id = ?)
                  OR source_id IN (SELECT artifact_id FROM artifacts WHERE run_id = ?)
                  OR target_id IN (SELECT artifact_id FROM artifacts WHERE run_id = ?)
               ORDER BY link_id""", (run_id, run_id, run_id, run_id)
        ).fetchall()
        for row in explicit:
            item = dict(row)
            edges.append({"source": item["source_id"], "source_type": item["source_type"],
                          "target": item["target_id"], "target_type": item["target_type"],
                          "relationship": item["relationship"],
                          "metadata": json.loads(item["metadata_json"] or "{}"),
                          "explicit": True})
            for key, kind in (("source_id", "source_type"), ("target_id", "target_type")):
                node_id = item[key]
                if not any(node["id"] == node_id for node in nodes):
                    nodes.append({"id": node_id, "type": item[kind], "label": node_id, "external": True})
    # Deduplicate equivalent structural and explicitly recorded edges.
    unique = {}
    for edge in edges:
        key = (edge.get("source"), edge.get("target"), edge.get("relationship"), edge.get("source_type"), edge.get("target_type"))
        unique[key] = edge
    return {"run_id": run_id, "node_count": len(nodes), "edge_count": len(unique),
            "nodes": nodes, "edges": list(unique.values()),
            "note": "Structural run relationships are derived from foreign keys; explicit edges come from evidence_links."}

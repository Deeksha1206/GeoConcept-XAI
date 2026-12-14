# Four-member team responsibility plan

This is a proposed division of work for a four-student team. Names and final assignments are pending. All members should review the final protocol and contribute to reproducibility and interpretation.

| Role | Primary responsibility | Expected outputs | Collaboration points |
|---|---|---|---|
| Member 1 — Data and geospatial audit | Dataset access/terms, spectral metadata, labels, quality checks, geographic split design | Verified audit record, split manifest, data lineage notes | Coordinate input requirements with modeling; independently review leakage checks |
| Member 2 — Modeling and evaluation | Compact spectral-spatial baseline, training configuration, CPU feasibility, predictive evaluation | Versioned model/configuration, run records, evaluation summaries | Agree on task/splits with data lead; expose model interfaces to XAI lead |
| Member 3 — Concepts, explanations, and counterfactuals | Candidate concept discovery, explanation methods and faithfulness checks, constrained counterfactual analysis | Method protocol, analyses, validity/failure records | Coordinate model access; review geographic stability with reliability lead |
| Member 4 — Reliability, evidence, and integration | Geographic reliability protocol, evidence-graph schema/provenance, report and test integration | Region-level summaries, traceability design, integrated documentation | Ensure claims trace to runs; coordinate final review and reproducibility |

## Shared working agreements

- Agree on dataset/task, definitions, and evaluation splits before modeling.
- Keep code, configs, split manifests, and reports versioned; do not commit data, credentials, or checkpoints by default.
- Record decisions and disagreements, especially when definitions affect results.
- Review claims for evidence and limitations; no member should present planned work as completed.
- Rotate peer review of data leakage, experiment reproducibility, and explanation/counterfactual validity.
- Rebalance responsibilities by team agreement if the selected dataset or workload changes.

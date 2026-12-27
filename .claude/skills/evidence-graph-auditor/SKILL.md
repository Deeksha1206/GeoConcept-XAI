---
name: evidence-graph-auditor
description: Audit run provenance and persisted evidence graph relationships.
---
# Evidence graph auditor
- Inspect persisted datasets, splits, models, runs, artifacts, metrics and evidence_links.
- Distinguish structural foreign-key relationships from explicitly registered evidence_links.
- Check referenced artifact existence and SHA-256 when the file is accessible.
- Report orphaned links, missing hashes, stale paths and mismatched provenance.
- Never fabricate graph edges or mark an artifact verified merely because it is registered.

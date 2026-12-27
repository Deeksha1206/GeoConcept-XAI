---
name: geoconcept-architecture
description: Understand and safely modify the GeoConcept-XAI spectral-spatial research system.
---
# GeoConcept-XAI architecture
- Trace the actual call path before editing: data -> preprocessing -> model -> feature extraction -> concepts -> XAI -> geography -> evidence.
- Treat `src/geoconcept_xai` as the Python package and `react-dashboard` as the frontend.
- Keep model, data, split and artifact provenance explicit. Never invent results or silently substitute checkpoints.
- Prefer small changes with tests. Preserve public APIs unless the change includes migration notes.
- Mark a UI capability live only when it invokes a real backend operation and displays returned data.

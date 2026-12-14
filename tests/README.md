# Tests

The current `unittest` suite checks split-manifest and component integrity, geometry leakage detection, TIFF reading and source hashes, train-only normalization and batch labels, CNN input/output shape, label order, reproducible initialization, metrics ordering, and checkpoint round-tripping.

Run the suite from the repository root with:

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

The tests do not train a model or require the full dataset for their focused synthetic-data cases.

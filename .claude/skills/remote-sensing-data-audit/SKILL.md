---
name: remote-sensing-data-audit
description: Audit multispectral raster inputs, EuroSAT band conventions, preprocessing and split provenance.
---
# Remote-sensing data audit
- Validate TIFF readability, dimensions, dtype, channel count, CRS/transform when present, and band order.
- For EuroSAT MS v2, expect 64x64 pixels and 13 bands; preserve the documented B01,B02,B03,B04,B05,B06,B07,B08,B8A,B09,B10,B11,B12 order.
- Verify normalization statistics were fitted on training data only and are linked to the exact split manifest and metadata hashes.
- Never rewrite source rasters during normalization. Report missing metadata rather than guessing.
- Distinguish sample-level spatial separation from source-scene-independent or geographic holdout evaluation.

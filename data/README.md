# Data directory

The selected dataset is EuroSAT Multispectral v2 from [Zenodo record 7711810](https://zenodo.org/records/7711810). The original archive and extracted TIFFs are stored locally and excluded from Git. Small reviewed reproducibility artifacts—the split manifest, split metadata, and train-only normalization configuration—are selectively versioned under `processed/`.

- `raw/` — original archive and TIFF files, kept unchanged and excluded from Git.
- `interim/` — temporary or partially transformed data products; excluded from Git.
- `processed/` — local derived outputs, generally excluded from Git; only specifically reviewed metadata artifacts are included.

The approved split is `spatially_separated_sample_level`, not a source-scene-independent split or contiguous unseen-region holdout. The normalization parameters are fit on training samples only. Do not commit the source archive, original TIFFs, generated image arrays, or credentials.

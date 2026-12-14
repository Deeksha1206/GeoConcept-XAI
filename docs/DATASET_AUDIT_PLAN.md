# Dataset audit plan

## Status

The Phase 1 audit selected and inspected the official EuroSAT Multispectral dataset, Zenodo version 2. The approved split manifest and its verification record are in `data/processed/splits/`. Phase 2 preprocessing uses the manifest and fits normalization statistics on training samples only. The conventional baseline is reported separately; this document records data findings, not model results.

## Verified EuroSAT-MS spectral and pixel findings

- The Zenodo v2 record describes EuroSAT-MS as containing all 13 Sentinel-2 bands in their original value range. Do not assume a fixed reflectance scale such as 0-10,000.
- TIFFs have 13 unsigned 16-bit channels and 64x64 pixels. TIFF band descriptions do not identify spectral bands.
- The project channel convention is the ordered Sentinel-2 MSI sequence: B01, B02, B03, B04, B05, B06, B07, B08, B8A, B09, B10, B11, B12. The official EuroSAT README documents RGB extraction as channels 4, 3, 2; this mapping is a source convention, not embedded TIFF metadata.
- A read-only scan found no explicit TIFF NoData tags or masks. Zero-valued samples occur rarely in some channels; zeros are retained as data, not treated as NoData.
- The dataset is not atmospherically corrected according to the EuroSAT paper. Training-only per-band standardization avoids assuming a physical scale factor.
- Sources: [Zenodo v2](https://zenodo.org/records/7711810), [official EuroSAT README](https://github.com/phelber/eurosat/blob/master/README.md), [EuroSAT paper](https://arxiv.org/abs/1709.00029).
- The selected archive's expected and verified MD5 is `091174add3c8e680a49244acf185b9f0`. The dataset has 27,000 TIFF samples across ten classes.
- The approved split uses connected components at a 1,280 m projected footprint-distance threshold. Its designation is `spatially_separated_sample_level`; source-scene IDs and acquisition dates are unavailable, so it is not source-scene-independent or a contiguous unseen-region holdout.

## Remaining study limitations

- Dataset source-scene provenance and acquisition dates are not available in the sample metadata.
- A sample-level spatial separation does not establish source-scene independence or contiguous unseen-region generalization.
- Review the source's terms and citation requirements before redistributing any dataset-derived content beyond the small metadata artifacts required to reproduce the project split.
- Continue to assess whether the dataset's labels and coverage support each future research question; do not infer broader deployment validity from the baseline.

## Audit checklist

### Provenance, access, and use

- Record dataset name, provider, source URL or access route, version/date, citation requirements, license/terms, and attribution requirements after selection.
- Determine whether redistribution is permitted; do not commit source data or access credentials.
- Record download completeness/integrity checks and any restrictions on derived data.

### Sensor and spectral data

- Obtain authoritative band names/identifiers, spectral ranges or response definitions, units, scale factors, acquisition properties, and quality masks from the selected source.
- Verify whether exactly 13 suitable channels exist. Record actual channel mapping and order; do not infer a sensor from the count.
- Identify missing, saturated, contaminated, or otherwise invalid observations and the documented handling procedure.
- Check spatial resolution, coordinate reference, grid alignment, and temporal/acquisition differences across bands. Document any resampling and its risks.

### Geography and labels

- Record geographic extent and spatial reference using verified source metadata.
- Inspect label definitions, annotation process, granularity, uncertainty, temporal alignment, and class support.
- Determine geographic grouping/blocking and feasible separation between partitions; detect overlapping patches or duplicate locations.
- Check whether labels or acquisition artifacts may encode geographic identity or other shortcuts.

### File and resource profile

- Record formats, dimensions, file counts, storage footprint, and representative read speed using a small sample.
- Confirm Python library support before dependency selection, especially for the existing Python 3.14 environment.
- Estimate patch, batch, and cache memory needs on the CPU-only development machine.
- Document any conversion or derived artifacts without modifying original source data.

## Audit outputs

The split metadata and preprocessing configuration record the dataset source/version, checksum, channel convention, label support, spatial split limitations, and preprocessing provenance. Keep source facts distinct from project conventions and assumptions. The source archive and TIFFs remain local and excluded from Git.

## Stop conditions

Pause model work if the data terms are unclear, labels do not support a defensible task, the claimed 13-band mapping cannot be verified, bands cannot be aligned adequately, or geographic partitions cannot support the intended evaluation claim. Revise the scope rather than filling gaps with invented metadata.

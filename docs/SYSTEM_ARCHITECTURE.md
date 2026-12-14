# Proposed system architecture

## Status and design principles

The GeoConceptNet and explainability architecture below is a proposed design, not an implemented system. The repository does implement the EuroSAT-MS data pipeline and a conventional CNN reference baseline. Preserve provenance between input data, preprocessing, model versions, predictions, and future explanation artifacts.

## Current implementation

The current pipeline reads the approved split manifest, validates source inventory and hashes, and streams 13x64x64 channel-first samples. It applies per-band z-score parameters fit on training pixels only. The reference classifier is a small three-stage Conv-BatchNorm-ReLU-MaxPool CNN followed by global average pooling, dropout, and a 10-class linear head. Training uses the training split, selects a checkpoint using validation macro-F1, and evaluates the test split after selection. See the [methodology](RESEARCH_METHODOLOGY.md) and saved run artifacts.

## Data flow

```text
EuroSAT-MS v2 source
        |
        v
Audited TIFFs and approved spatially separated sample-level manifest
        |
        v
Manifest validation -> train-only normalization -> streamed batches
        |
        v
13-channel 64x64 patch
        |
        v
Conventional CNN reference baseline
        |                                      |
        +---------------- prediction ----------+
                                               |
                 +---------------------+---------------------+
                         v                     v                     v
         Future concept         Future explanation   Future counterfactual
         analysis               checks               study
                         +---------------------+---------------------+
                                               v
                                  Provenance / evidence graph
                                               |
                                               v
                         Geographic and subgroup reliability analysis
```

## Proposed 13-band multispectral input

The audited samples have `C x H x W = 13 x 64 x 64`; batches use `N x C x H x W`. The project channel convention follows the documented Sentinel-2 MSI sequence `B01, B02, B03, B04, B05, B06, B07, B08, B8A, B09, B10, B11, B12`. These identifiers are a dataset convention, not embedded TIFF descriptions. The current baseline preserves all channels.

The audit confirmed 13 channels and 64x64 dimensions. The dataset source documentation describes the original value range; no fixed reflectance multiplier is assumed. The proposed architecture must continue to respect these remaining considerations:

- which bands are available and whether all 13 are appropriate for the task;
- each band's spectral definition, units, scaling, and quality/validity mask;
- spatial resolution and registration differences between bands;
- how missing, saturated, or invalid pixels are handled;
- whether resampling creates artifacts or changes the effective information content;
- how normalization parameters are fit using training data only.

If future data or task changes do not support this design, revise the channel count or scope and record why. Do not silently duplicate bands or treat derived indices as measured spectral bands.

## Proposed compact model

An initial model family to evaluate is:

1. **Input and validity handling:** standardized patches plus masks or documented exclusion rules.
2. **Spectral encoding:** a small per-pixel projection, such as a narrow pointwise convolution or compact multilayer perceptron across channels, to map channel vectors into a lower-dimensional feature space.
3. **Spatial encoding:** a shallow convolutional feature extractor over the projected maps to learn local spatial context. A compact residual-style block is an option, not a commitment.
4. **Fusion and prediction head:** pooled features and a small classification or task-specific head, to be set after task definition.
5. **Optional comparison:** a lightweight spectral-spatial attention variant may be tested only if it can be trained and evaluated within the CPU budget and compared fairly with the simpler baseline.

This design separates spectral feature formation from spatial context while keeping the first experiments computationally modest. Exact widths, depths, patch size, activation, loss, optimizer, and output semantics are undecided. A simpler spectral-only or conventional baseline should be considered to establish whether added spatial complexity helps.

## Explainability and evidence components

- **Concept discovery:** analyze learned features or activations to define candidate concepts. Concept labels should not be asserted without human or data-backed validation. Evaluate concept stability across seeds, samples, and geographic partitions.
- **Explanations:** generate local or concept-level attributions as candidate evidence. Check whether removal or controlled perturbation of cited evidence changes the prediction as expected; report limitations and sensitivity to the perturbation.
- **Counterfactuals:** seek changes associated with a different model output while preserving valid data ranges, spectral relationships, and relevant spatial context. A changed prediction alone is not proof of a plausible real-world intervention.
- **Evidence graph:** represent links among dataset/version, sample or tile, split, preprocessing configuration, model checkpoint, prediction, concept, explanation, counterfactual, and evaluation. Store identifiers and provenance rather than copying sensitive or bulky data into the graph. The graph technology and schema remain undecided.
- **Geographic reliability:** compute predictive and explanatory assessments by held-out geographic area and appropriate subgroups. Include uncertainty or calibration assessment only after a method and sufficient data are established.

## CPU and memory considerations

Start with small patches and shallow models, bound batch size, avoid loading the full raster collection into memory, and use deterministic, documented preprocessing. Cache only appropriately licensed derived data locally. Profile runtime and peak memory before scaling. No runtime target or model size is yet validated; set practical limits after a small pilot on the project machine.

## Failure modes to design against

Spatially neighboring train/test samples can inflate performance; resampling can misalign bands; normalization can leak test statistics; concepts can vary between runs; explanations can be unfaithful; counterfactuals can be invalid or implausible; region-level estimates can be noisy; and graph entries can lose lineage if identifiers are not versioned. The audit and experiment plans provide checks before interpreting results.

# Proposed system architecture

## Status and design principles

The repository contains the EuroSAT-MS data pipeline, conventional CNN baseline, GeoConceptNet architecture/training pipeline, concept-discovery components, explanation methods, and SQLite evidence-graph storage. Member 2's results and selected explanation experiments are documented, but raw concept-discovery outputs are absent from this checkout, so they are not independently reproducible here. Implemented methods are not automatically validated: concept meaning and general explanation faithfulness remain unvalidated, and counterfactual generation is not implemented. A supplied GeoConceptNet release checkpoint was evaluated separately, but its current-split metrics are unverified because its manifest, split-metadata, and normalization hashes mismatch current verified artifacts.

## Current implementation

The current pipeline reads the approved split manifest, validates source inventory and hashes, and streams 13x64x64 channel-first samples. It applies per-band z-score parameters fit on training pixels only. The reference classifier is a small three-stage Conv-BatchNorm-ReLU-MaxPool CNN followed by global average pooling, dropout, and a 10-class linear head. GeoConceptNet implements spectral and spatial branches, gated cross-attention, and a Transformer encoder, with a training entry point and strict checkpoint loading. A supplied trained checkpoint was evaluated against current test rows without retraining; provenance mismatches mean its metrics are not verified held-out performance. See the [methodology](RESEARCH_METHODOLOGY.md) and [evaluation guide](GEOCONCEPTNET_EVALUATION.md).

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
        +-------------------------------+
        |                               |
        v                               v
Conventional CNN reference       GeoConceptNet architecture
trained/evaluated               implemented, not trained
                                        |
                                        +-------------------+
                                                            |
                         +---------------------+------------+----------+
                         v                     v                       v
                Candidate concepts   Candidate explanations   Counterfactual study
                implemented;         and faithfulness         proposed; not
                Member 2 results     evaluation implemented;  implemented
                documented; raw      preliminary results
                outputs absent       only
                         +---------------------+---------------------+
                                               v
                                  SQLite evidence graph
                                  storage implemented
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

## Implemented GeoConceptNet architecture

The implementation is in `src/geoconcept_xai/models/geoconceptnet.py`; defaults are in `configs/geoconceptnet.json`. It is an architecture-only implementation. No dataset samples have been used for training or benchmark timing. The input contract is normalized `float32` with shape `(N, 13, 64, 64)`, preserving the channel sequence documented above.

### Spectral branch

Each pixel spectrum is rearranged from NCHW to `(N*64*64, 1, 13)`. Two stride-1 1D convolutions (`1 -> 16 -> 16`, kernel 3, padding 1) retain all 13 spectral positions. A learned 1x1 Conv1d score followed by softmax over the band axis produces per-pixel band weights `(N*4096, 1, 13)`. The weights multiply the encoded features; the band axis is kept through feature alignment rather than summed away. Features are pooled spatially to the shared 16x16 grid as `(N, 16, 13, 16, 16)`, flattened to 208 channels per grid location, and projected with a 1x1 Conv2d to 64 dimensions. Band attention is also returned on the 16x16 grid as `(N, 13, 16, 16)`.

### Spatial branch and feature alignment

The spatial branch receives all 13 input channels directly. A 3x3 stride-1 stem and four ResNet-18-inspired stages, each with two basic residual blocks, use widths `16, 32, 64, 96` and stage strides `1, 2, 2, 1`. The resulting map is `(N, 96, 16, 16)`. Spatial attention is computed from channel-average and channel-maximum maps using a 7x7 convolution and sigmoid, producing weights `(N, 1, 16, 16)`.

A 1x1 projection maps spatial features to `(N, 64, 16, 16)`. The spectral representation is pooled to the same grid; each raster-order token therefore corresponds to the same 4x4 input-pixel region in both branches. Flattening yields aligned spectral and spatial token tensors `(N, 256, 64)`.

### Gated cross-attention fusion

With four heads, each head dimension is `64 / 4 = 16`. Spectral queries attend to spatial keys/values and spatial queries attend to spectral keys/values. Each attention output has shape `(N, 256, 64)`; when requested, the corresponding attention weights have shape `(N, 4, 256, 256)`.

The feature-wise gate is:

```text
G = sigmoid(Wg([S; V]) + bg)        # (N, 256, 64)
F = LayerNorm(S + V + G * C_s + (1 - G) * C_v)
```

Here `S` and `V` are aligned spectral and spatial tokens; `C_s` is the output for spectral queries over spatial keys/values, and `C_v` is the output for spatial queries over spectral keys/values. The gate selects a mixture per token and embedding channel while retaining both residual inputs.

### Transformer and classification

A learned position table `(1, 256, 64)` encodes the row-major 16x16 location of each fused token. A configurable two-layer default Transformer encoder uses four heads, feed-forward width 256, GELU, and dropout 0.1. It preserves `(N, 256, 64)` token positions. Mean pooling over tokens gives `(N, 64)`, followed by dropout and a 10-class linear head. The output contains logits `(N, 10)` and softmax probabilities `(N, 10)`.

`return_features=True` exposes band-level spectral features, spectral/spatial tokens, band and spatial attention maps, the fusion gate, both cross-attention matrices, fused tokens, and Transformer output tokens. Diagnostic attention weights are not validated explanations, and probabilities are not calibrated.

The current default has 666,525 trainable parameters. Its synthetic CPU forward/backward smoke benchmark uses batch size 2, four Torch threads, and no optimizer steps; hardware, timings, and peak working set are recorded in `reports/geoconceptnet/architecture_benchmark.json`. This smoke run does not establish training throughput or feasibility for full training.

## Explainability and evidence components

- **Concept discovery:** feature extraction, clustering, prototype selection, CAV/TCAV-style analysis, and stability code are implemented. Member 2's report records experiments, but raw outputs are absent here; semantic validity is not established by code or reported metrics alone.
- **Explanations:** Integrated Gradients, Grad-CAM, LIME, SHAP, and evaluation utilities are implemented. Selected small-sample experiments are reported as preliminary; they do not establish general faithfulness. Attention remains diagnostic.
- **Counterfactuals:** no generation/validation implementation is present. Future work must preserve valid data ranges and context; a changed prediction alone would not establish a plausible real-world intervention.
- **Evidence graph:** SQLite schema and registration functions store dataset/run/model/artifact/metric records and typed relationships. The schema, existing data, and API tests demonstrate implementation, not complete or semantically validated graph coverage.
- **Geographic reliability:** the baseline and a separate GeoConceptNet report include component-level metrics. The GeoConceptNet evaluation is unverified due to checkpoint provenance mismatches; neither run establishes source-scene independence or broad unseen-region generalization.

## CPU and memory considerations

Use small batches for the full GeoConceptNet because the per-pixel spectral encoder and 256-token cross-attention increase activation memory. The synthetic benchmark is a smoke check, not an epoch-time estimate. Avoid loading the raster collection into memory, use the existing deterministic preprocessing, and profile a training-only pilot before any full run.

## Failure modes to design against

Spatially neighboring train/test samples can inflate performance; resampling can misalign bands; normalization can leak test statistics; concepts can vary between runs; explanations can be unfaithful; counterfactuals can be invalid or implausible; region-level estimates can be noisy; and graph entries can lose lineage if identifiers are not versioned. The audit and experiment plans provide checks before interpreting results.

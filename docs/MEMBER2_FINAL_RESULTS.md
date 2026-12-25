# Member 2 - Final Experiment Results

## Dataset
- Training: 18,796
- Validation: 4,103
- Test: 4,101
- Total: 27,000

## Clustering
- Representation: fused features
- Algorithms compared: K-Means, GMM, HDBSCAN
- Downstream algorithm: K-Means
- Concepts: 8
- PCA components: 64
- Silhouette score: 0.2358
- Davies-Bouldin index: 1.6122
- Calinski-Harabasz score: 811.8114

## Concept Prototypes
- 8 concepts
- 5 prototypes per concept
- 40 representative training samples

## CAV Analysis
- 24 concept-seed runs completed
- All 8 concepts met configured reliability thresholds
- Random controls achieved approximately chance accuracy

## Geographic Stability
- Mean seed ARI: 0.7380
- Mean spatial-resample ARI: 0.8209
- Stable concepts: 7 of 8
- Concept 5 was flagged as unstable

## Verification
- Checkpoint integration: ready
- Unit tests: 100 passed
- Training-only concept selection
- Validation and test excluded from model selection

## Limitations
- Real clustering comparison used fused features only.
- Cluster separation is modest.
- HDBSCAN has high noise and approximate held-out assignments.
- Concept 5 requires cautious interpretation.
- CAV and TCAV results do not establish causality.

## Status
Real experiments completed.
Final reviewer acceptance and PR update pending.

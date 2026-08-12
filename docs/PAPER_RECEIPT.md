# Paper analysis receipt

The camera-ready study uses corrected train-only normalization and matched method-specific latent coordinates for both evaluations.

## Shared protocol

1. Fit normalization statistics on training embeddings only and apply them unchanged to train and test.
2. Fit or construct one compressor per method, seed, and dimension without test-label access.
3. Produce one `Z_train` and `Z_test` pair.
4. Fit the logistic-regression scaler and classifier on `Z_train`; evaluate on `Z_test`.
5. Reconstruct the identical `Z_test`, pass it through the unchanged Histoscope SAE, and compute the feature-preservation metrics.
6. Compare AUC with direct logistic regression on the normalized 1,024-dimensional embeddings.

## Script map

| Paper component | Script |
| --- | --- |
| PCA matched-coordinate sweep | `run_006_h1_pca_preservation_sweep.py --stats-mode train-stats --matched-lr` |
| GRP matched-coordinate sweep | `run_009_grp_control_sweep.py --stats-mode train-stats --matched-z` |
| UMAP-AE matched-coordinate sweep | `run_013_parametric_umap_autoencoder_smoke.py --stats-mode train-stats --matched-z --epochs 20` |
| GRP/UMAP-AE seed aggregation | `run_023_matched_multiseed_synthesis.py` |
| Geometry, inactivity, and margin-aware diagnostics | `run_024_matched_fast_diagnostics.py` |
| PCA-47 SAE fine-tuning sanity arm | `run_018_pca48_reconstruction_finetune.py --dim 47 --stats-mode train-stats` |
| Feature-level heterogeneity | `run_021_feature_heterogeneity_figure.py` |
| Supplement S1 numerical receipts | `run_025_s3_receipts.py` |
| Six-metric recovery figure | `run_026_matched_z_figure_synthesis.py` |
| Threshold-crossing figure | `run_027_matched_z_threshold_figure.py` |

The `run_006`, `run_009`, `run_013`, and `run_018` filenames are retained from the internal experiment sequence so manuscript provenance remains traceable; the number or historical dimension in a filename is not a current default claim.

## Seeds and dimensions

- PCA: seed 42 where randomized decomposition is used.
- GRP: seeds 42, 43, 44, 45, and 46.
- UMAP-AE: seeds 42, 43, and 44.
- Dimensions: 1 through 50, then 64, 96, 128, 192, 256, 384, 512, 768, and 1024. UMAP-AE used 64, 128, 256, 512, 768, and 1024 beyond the dense 1--50 grid.

The paper runs used cuML logistic regression with the recorded per-dimension calibration and `max_iter=10000`. Every run directory records the resolved solver parameters and warnings. The portable README examples use scikit-learn without this external calibration receipt.

## Deliberate exclusions

The qualitative patch-panel montage depends on local SPIDER image paths and unreleased reviewed-feature inputs. Its generated panels and source-study metadata are not included. This repository releases the new compression analysis, not a duplicate of Histoscope's SAE training, checkpoint, dashboard, protocol, or expert-study artifacts.

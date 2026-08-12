# Interpretability Under Compression

Analysis code for **AUC Is Not Enough: Compression Can Preserve Classifier Performance While Altering Interpretable Structure in Pathology Embeddings**.

[Paper](https://openreview.net/forum?id=IkVmfqdxur) | [Histoscope](https://github.com/mnhcorp/histoscope) | [SAE checkpoint](https://huggingface.co/mnhcorp/histoscope-uni-spider-sae) | [SPIDER-colorectal](https://huggingface.co/datasets/histai/SPIDER-colorectal) | [UNI](https://huggingface.co/MahmoodLab/UNI)

The paper evaluates PCA, Gaussian random projection (GRP), and a UMAP-regularized autoencoder using matched compressed coordinates. For each method and dimension, the same `Z_train` and `Z_test` support logistic-regression evaluation; `Z_test` is also reconstructed and passed through the fixed Histoscope SAE to measure feature and patch-evidence preservation.

## Release scope

This repository contains the experiment and analysis scripts introduced for the compression study:

- matched-coordinate PCA, GRP, and UMAP-AE sweeps;
- downstream AUC and fixed-SAE preservation metrics;
- multi-seed aggregation and fast diagnostics;
- the PCA reconstruction-manifold fine-tuning check;
- feature-level heterogeneity analysis; and
- the numerical and plotting scripts used for the manuscript and Supplement S1.

It does **not** redistribute SPIDER images, UNI weights, generated embeddings, SAE weights, pathologist responses, reviewed-feature labels, or patch panels. The SAE implementation and checkpoint are maintained by [Histoscope](https://github.com/mnhcorp/histoscope) and are not duplicated here. Upstream data and model assets remain governed by their own access terms.

## Inputs

Complete execution requires four external inputs:

1. A local cache of 1,024-dimensional UNI embeddings for SPIDER-colorectal.
2. The released Histoscope TopK SAE checkpoint.
3. A local reviewed-feature metadata export compatible with the schema described in [`docs/INPUTS.md`](docs/INPUTS.md).
4. The Histoscope source tree, used only to import the exact `SparseAutoEncoder` implementation.

The public release deliberately stops at these boundaries. See [`docs/INPUTS.md`](docs/INPUTS.md) for paths and cache layout.

## Setup

```bash
git clone https://github.com/mnhcorp/interp-under-compress.git
cd interp-under-compress

python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

git clone https://github.com/mnhcorp/histoscope.git external/histoscope
export HISTOSCOPE_ROOT="$PWD/external/histoscope"
```

Download the gated upstream assets separately. Histoscope provides [checkpoint download and checksum instructions](https://github.com/mnhcorp/histoscope/blob/main/models/README.md) and documents the [embedding-cache contract](https://github.com/mnhcorp/histoscope/blob/main/pipeline/README.md).

Edit [`interp_under_compress/configs/spider_colorectal_uni_example.yaml`](interp_under_compress/configs/spider_colorectal_uni_example.yaml) so its paths resolve locally.

## Matched-coordinate runs

The paper dimension grid is `1..50, 64, 96, 128, 192, 256, 384, 512, 768, 1024`. Commands below abbreviate it as `$DIMS`.

```bash
CONFIG=interp_under_compress/configs/spider_colorectal_uni_example.yaml
DIMS="$(seq 1 50) 64 96 128 192 256 384 512 768 1024"

# PCA
python interp_under_compress/scripts/run_006_h1_pca_preservation_sweep.py \
  --config "$CONFIG" --slug pca-matched-z --stats-mode train-stats \
  --matched-lr --classifier-backend sklearn --no-lr-calibration --dims $DIMS

# GRP: repeat for seeds 42--46
python interp_under_compress/scripts/run_009_grp_control_sweep.py \
  --config "$CONFIG" --slug grp-matched-z-s42 --seed 42 \
  --stats-mode train-stats --matched-z \
  --classifier-backend sklearn --no-lr-calibration --dims $DIMS

# UMAP-AE: repeat for seeds 42--44
python interp_under_compress/scripts/run_013_parametric_umap_autoencoder_smoke.py \
  --config "$CONFIG" --slug umap-ae-matched-z-s42 --seed 42 \
  --stats-mode train-stats --matched-z --epochs 20 \
  --classifier-backend sklearn --no-lr-calibration --dims $DIMS
```

The camera-ready experiments used GPU-accelerated cuML logistic regression and a calibrated solver configuration inherited from the companion compression study. The open commands above select scikit-learn and no external calibration file for portability; the runner records the backend and complete solver parameters in every run directory. See [`docs/PAPER_RECEIPT.md`](docs/PAPER_RECEIPT.md) for the exact paper settings and seed protocol.

## Repository layout

```text
interp_under_compress/
  configs/     Sanitized example configuration
  scripts/     Experiment runners, metrics, aggregation, and figure synthesis
  tests/       Unit tests for metric definitions
docs/
  INPUTS.md          External-input contract and release boundary
  PAPER_RECEIPT.md   Mapping from paper analyses to scripts and settings
```

Each experiment creates a timestamped run directory containing its resolved config, command, Git state, input manifest, result tables, logs, and CPU/RAM/GPU telemetry. Generated runs and external assets are ignored by Git.

## Citation

Please cite the paper using [`CITATION.cff`](CITATION.cff). If you use the SAE checkpoint, dashboard, or expert-review protocol, also cite [Histoscope](https://github.com/mnhcorp/histoscope#citation).

## License

Code in this repository is released under the [GNU General Public License v3.0](LICENSE). Dataset, model, checkpoint, and image licenses are not changed or inherited by this repository.

# External inputs

This code release contains analysis logic only. It does not redistribute upstream or study-derived data.

## Embedding cache

Obtain SPIDER-colorectal and UNI from their gated upstream repositories and generate 1,024-dimensional UNI CLS-token embeddings. The expected cache layout is:

```text
cache-spider-colorectal-uni/
  label_map.json
  train/
    emb_0000.pt
    labels_0000.pt
    paths_0000.json
    emb_stats.pt
    ...
  test/
    emb_0000.pt
    labels_0000.pt
    paths_0000.json
    ...
```

`emb_*.pt` contains floating-point embeddings and `labels_*.pt` contains integer labels. Each `paths_*.json` is a list of objects with a `patch_path` field in embedding-row order. `train/emb_stats.pt` contains `mean` and `std`; the matched analysis applies these training statistics unchanged to both splits, then applies row-wise L2 normalization.

Embedding extraction and raw images are outside this repository. See the [Histoscope pipeline documentation](https://github.com/mnhcorp/histoscope/blob/main/pipeline/README.md).

## SAE implementation and checkpoint

Clone Histoscope and point `HISTOSCOPE_ROOT` at it:

```bash
git clone https://github.com/mnhcorp/histoscope.git external/histoscope
export HISTOSCOPE_ROOT="$PWD/external/histoscope"
```

Download the checkpoint separately from [`mnhcorp/histoscope-uni-spider-sae`](https://huggingface.co/mnhcorp/histoscope-uni-spider-sae). The analysis imports `pipeline/simple_sae_spider.py` from the Histoscope checkout and loads `model.pt` plus `metadata.json` from the configured checkpoint directory.

## Reviewed-feature metadata

The paper evaluates a fixed set of 100 features previously reviewed through Histoscope. Raw rater responses, the expert-label dataset, and reviewed patch panels are not released here.

The experiment runners consume local source-study metadata exports solely to obtain feature IDs and source-study fields. Each configured session directory must contain `metadata.json` with a `neurons` object whose values are lists of entries containing:

```json
{
  "neuron_id": 123,
  "classification": "...",
  "dominant_class": "...",
  "auprc_score": 0.0,
  "purity": 0.0
}
```

The public scripts can therefore be applied to another reviewed feature set with the same lightweight metadata contract. The original expert annotations remain outside this release, as stated in the Histoscope repository.

## Release boundary

The following paths are ignored by Git: `external/`, `data/`, `cache/`, `sae-models/`, `study-export/`, generated run directories, model checkpoints, tensor shards, and NumPy/HDF5 artifacts. Do not commit gated or derived assets to this repository.

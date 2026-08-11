"""Shared helpers for SAE preservation experiments."""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any, TYPE_CHECKING

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import average_precision_score

from common import REPO_ROOT, read_json


if TYPE_CHECKING:
    from simple_sae_spider import SparseAutoEncoder


def sparse_autoencoder_class() -> type:
    """Load the exact SAE implementation from an external Histoscope checkout."""
    histoscope_root = Path(
        os.environ.get("HISTOSCOPE_ROOT", REPO_ROOT / "external" / "histoscope")
    ).expanduser().resolve()
    pipeline_dir = histoscope_root / "pipeline"
    implementation = pipeline_dir / "simple_sae_spider.py"
    if not implementation.is_file():
        raise FileNotFoundError(
            "Histoscope SAE implementation not found. Clone "
            "https://github.com/mnhcorp/histoscope and set HISTOSCOPE_ROOT "
            f"(looked for {implementation})."
        )
    if str(pipeline_dir) not in sys.path:
        sys.path.insert(0, str(pipeline_dir))
    from simple_sae_spider import SparseAutoEncoder

    return SparseAutoEncoder


def stats_path_for_split(cache_root: Path, split: str, stats_mode: str) -> Path:
    if stats_mode == "train-stats":
        return cache_root / "train/emb_stats.pt"
    if stats_mode == "split-local":
        return cache_root / f"{split}/emb_stats.pt"
    raise ValueError(f"Unknown stats mode: {stats_mode}")


def load_preprocessed_split(
    cache_root: Path,
    split: str,
    stats_mode: str,
    eps: float = 1e-6,
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    split_dir = cache_root / split
    emb_files = sorted(split_dir.glob("emb_[0-9][0-9][0-9][0-9].pt"))
    emb_tensors = []
    label_tensors = []
    paths: list[str] = []
    for emb_path in emb_files:
        shard = emb_path.stem.split("_")[-1]
        emb_tensors.append(torch.load(emb_path, map_location="cpu").float())
        label_tensors.append(torch.load(split_dir / f"labels_{shard}.pt", map_location="cpu").long())
        for item in read_json(split_dir / f"paths_{shard}.json"):
            paths.append(item["patch_path"])

    emb = torch.cat(emb_tensors, dim=0)
    labels = torch.cat(label_tensors, dim=0)
    stats = torch.load(stats_path_for_split(cache_root, split, stats_mode), map_location="cpu")
    emb = (emb - stats["mean"].float()) / (stats["std"].float() + eps)
    emb = emb / emb.norm(dim=1, keepdim=True).clamp_min(eps)
    return emb.numpy().astype(np.float32, copy=False), labels.numpy(), paths


def extract_h1_features(session_paths: list[Path]) -> tuple[list[int], list[dict[str, Any]]]:
    by_feature: dict[int, dict[str, Any]] = {}
    for path in session_paths:
        metadata = read_json(path / "metadata.json")
        session = metadata.get("session", path.name)
        for export_group, entries in metadata.get("neurons", {}).items():
            for entry in entries:
                feature_id = int(entry["neuron_id"])
                row = by_feature.setdefault(
                    feature_id,
                    {
                        "feature_id": feature_id,
                        "sessions": set(),
                        "export_groups": set(),
                        "classifications": set(),
                        "dominant_classes": set(),
                        "auprc_scores": [],
                        "purities": [],
                    },
                )
                row["sessions"].add(session)
                row["export_groups"].add(export_group)
                row["classifications"].add(str(entry.get("classification", "")))
                row["dominant_classes"].add(str(entry.get("dominant_class", "")))
                if entry.get("auprc_score") is not None:
                    row["auprc_scores"].append(float(entry["auprc_score"]))
                if entry.get("purity") is not None:
                    row["purities"].append(float(entry["purity"]))

    rows: list[dict[str, Any]] = []
    for feature_id in sorted(by_feature):
        row = by_feature[feature_id]
        rows.append(
            {
                "feature_id": feature_id,
                "sessions": ";".join(sorted(row["sessions"])),
                "export_groups": ";".join(sorted(row["export_groups"])),
                "classifications": ";".join(sorted(x for x in row["classifications"] if x)),
                "dominant_classes": ";".join(sorted(x for x in row["dominant_classes"] if x)),
                "source_auprc_mean": float(np.mean(row["auprc_scores"])) if row["auprc_scores"] else None,
                "source_purity_mean": float(np.mean(row["purities"])) if row["purities"] else None,
            }
        )
    return [row["feature_id"] for row in rows], rows


def load_sae(model_dir: Path, device: torch.device) -> tuple[SparseAutoEncoder, dict[str, Any]]:
    metadata = read_json(model_dir / "metadata.json")
    hp = metadata["hyperparameters"]
    sae_class = sparse_autoencoder_class()
    model = sae_class(
        input_dim=int(hp["input_dim"]),
        hidden_dim=int(hp["hidden_dim"]),
        tie_weights=bool(hp.get("tie_weights", False)),
        use_pre_bias=bool(hp.get("use_pre_bias", False)),
        activation=str(hp.get("activation", "relu")),
        topk_k=hp.get("topk_k"),
    )
    state = torch.load(model_dir / "model.pt", map_location="cpu")
    model.load_state_dict(state)
    model.to(device)
    model.eval()
    return model, metadata


def sae_feature_directions(
    model: SparseAutoEncoder,
    feature_ids: list[int],
) -> tuple[np.ndarray, np.ndarray]:
    """Return input-side encoder and output-side decoder directions for SAE features."""
    with torch.no_grad():
        feature_index = torch.tensor(feature_ids, dtype=torch.long, device=model.encoder.weight.device)
        feature_in = model.encoder.weight.index_select(0, feature_index)
        if model.tie_weights:
            feature_out = feature_in
        else:
            if model.decoder is None:
                raise RuntimeError("Untied SAE is missing decoder weights")
            feature_out = model.decoder.weight.index_select(1, feature_index).transpose(0, 1)
    return (
        feature_in.detach().cpu().numpy().astype(np.float32, copy=False),
        feature_out.detach().cpu().numpy().astype(np.float32, copy=False),
    )


def sae_feature_activations(
    model: SparseAutoEncoder,
    embeddings: np.ndarray,
    feature_ids: list[int],
    batch_size: int,
    device: torch.device,
) -> np.ndarray:
    feature_index = torch.tensor(feature_ids, dtype=torch.long, device=device)
    chunks = []
    with torch.no_grad():
        for start in range(0, embeddings.shape[0], batch_size):
            batch_np = embeddings[start : start + batch_size]
            batch = torch.from_numpy(batch_np).to(device=device, dtype=torch.float32)
            _, h = model(batch)
            chunks.append(h.index_select(1, feature_index).cpu().numpy().astype(np.float32, copy=False))
            del batch, h
    return np.concatenate(chunks, axis=0)


def reconstructed_sae_activations_and_embedding_metrics(
    model: SparseAutoEncoder,
    original_embeddings: np.ndarray,
    pca_latents: np.ndarray,
    pca_components: np.ndarray,
    pca_mean: np.ndarray,
    dim: int,
    feature_ids: list[int],
    batch_size: int,
    device: torch.device,
) -> tuple[np.ndarray, dict[str, float]]:
    feature_index = torch.tensor(feature_ids, dtype=torch.long, device=device)
    components = torch.from_numpy(np.asarray(pca_components[:dim], dtype=np.float32)).to(device)
    mean = torch.from_numpy(np.asarray(pca_mean, dtype=np.float32)).to(device)
    chunks = []
    mse_sum = 0.0
    cosine_sum = 0.0
    row_count = 0

    with torch.no_grad():
        for start in range(0, original_embeddings.shape[0], batch_size):
            stop = min(start + batch_size, original_embeddings.shape[0])
            original = torch.from_numpy(original_embeddings[start:stop]).to(device=device, dtype=torch.float32)
            latents = torch.from_numpy(pca_latents[start:stop, :dim]).to(device=device, dtype=torch.float32)
            recon = latents.matmul(components) + mean
            mse_sum += float((recon - original).square().mean(dim=1).sum().item())
            cosine_sum += float(F.cosine_similarity(original, recon, dim=1).sum().item())
            row_count += stop - start
            _, h = model(recon)
            chunks.append(h.index_select(1, feature_index).cpu().numpy().astype(np.float32, copy=False))
            del original, latents, recon, h

    return (
        np.concatenate(chunks, axis=0),
        {
            "reconstruction_mse": mse_sum / row_count,
            "reconstruction_cosine": cosine_sum / row_count,
        },
    )


def pearson_or_none(x: np.ndarray, y: np.ndarray) -> float | None:
    x_std = float(np.std(x))
    y_std = float(np.std(y))
    if x_std <= 1e-12 or y_std <= 1e-12:
        return None
    return float(np.corrcoef(x, y)[0, 1])


def topk_overlap(x: np.ndarray, y: np.ndarray, k: int) -> float:
    k = min(k, x.shape[0], y.shape[0])
    if k <= 0:
        return 0.0
    x_idx = np.argpartition(-x, k - 1)[:k]
    y_idx = np.argpartition(-y, k - 1)[:k]
    return float(len(set(x_idx.tolist()) & set(y_idx.tolist())) / k)


def topk_retained_at_k(x: np.ndarray, y: np.ndarray, source_k: int, target_k: int) -> float:
    source_k = min(source_k, x.shape[0])
    target_k = min(target_k, y.shape[0])
    if source_k <= 0 or target_k <= 0:
        return 0.0
    x_idx = np.argpartition(-x, source_k - 1)[:source_k]
    y_idx = np.argpartition(-y, target_k - 1)[:target_k]
    return float(len(set(x_idx.tolist()) & set(y_idx.tolist())) / source_k)


def top_two_margin(values: np.ndarray) -> float:
    if values.size < 2:
        return 0.0
    top_two = np.partition(values, -2)[-2:]
    top_two.sort()
    return float(top_two[1] - top_two[0])


def projected_direction_cosines_pca(
    directions: np.ndarray,
    components: np.ndarray,
    dim: int,
    eps: float = 1e-12,
) -> np.ndarray:
    basis = np.asarray(components[:dim], dtype=np.float32)
    projected = directions @ basis.T @ basis
    denom = np.linalg.norm(directions, axis=1) * np.linalg.norm(projected, axis=1)
    out = np.zeros(directions.shape[0], dtype=np.float32)
    valid = denom > eps
    out[valid] = np.sum(directions[valid] * projected[valid], axis=1) / denom[valid]
    return out


def projected_direction_cosines_linear(
    directions: np.ndarray,
    components: np.ndarray,
    inverse: np.ndarray,
    eps: float = 1e-12,
) -> np.ndarray:
    projected = directions @ np.asarray(components, dtype=np.float32).T @ np.asarray(inverse, dtype=np.float32)
    denom = np.linalg.norm(directions, axis=1) * np.linalg.norm(projected, axis=1)
    out = np.zeros(directions.shape[0], dtype=np.float32)
    valid = denom > eps
    out[valid] = np.sum(directions[valid] * projected[valid], axis=1) / denom[valid]
    return out


def auprc_profile(labels: np.ndarray, scores: np.ndarray, class_ids: list[int]) -> np.ndarray:
    values = []
    for class_id in class_ids:
        target = (labels == class_id).astype(np.int32)
        values.append(float(average_precision_score(target, scores)))
    return np.asarray(values, dtype=np.float32)

#!/usr/bin/env python3
"""Run 13: parametric UMAP-style autoencoder feasibility smoke.

This run adds a nonlinear reconstructive compressor. It is intentionally
separate from PCA/GRP because it learns a decoder:

- compression lineage: raw embeddings -> encoder latent -> LR AUC recovery
- SAE lineage: split-local normalized embeddings -> encoder latent -> decoder
  reconstruction -> H1 SAE-preservation metrics

The training objective is a practical UMAP-regularized autoencoder: MSE/cosine
reconstruction plus a UMAP-style attractive/repulsive graph loss over a kNN
graph built from the training embeddings.
"""

from __future__ import annotations

import argparse
import gc
import math
import os
import shutil
import sys
import time
from pathlib import Path
from typing import Any

import matplotlib

os.environ.setdefault("PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION", "python")
os.environ.setdefault("TORCHDYNAMO_DISABLE", "1")

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
import torch.nn.functional as F  # noqa: E402


SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from auc_recovery import (  # noqa: E402
    DEFAULT_LR_CALIBRATION,
    classifier_lr_params,
    fit_predict_lr,
    load_lr_calibration,
    load_raw_split,
    lr_param_row,
)
from common import (  # noqa: E402
    DEFAULT_CONFIG,
    REPO_ROOT,
    create_run_dir,
    environment_payload,
    file_entry,
    git_info,
    load_config,
    read_json,
    resource_sample,
    summarize_resources,
    utc_now,
    write_csv,
    write_json,
)
from sae_preservation import (  # noqa: E402
    auprc_profile,
    extract_h1_features,
    load_preprocessed_split,
    load_sae,
    pearson_or_none,
    sae_feature_activations,
    stats_path_for_split,
    topk_overlap,
    topk_retained_at_k,
    top_two_margin,
)


DEFAULT_DIMS = [8, 32, 64]
ALIVE_COUNT_THRESHOLDS = [1, 5, 10, 50]
DOMINANT_MARGIN_THRESHOLD = 0.05
FIGURE_METRICS = [
    ("auc_recovery_ratio", "Downstream AUC recovery", "#1f77b4", 2.6),
    ("reconstruction_cosine", "Embedding recon. cosine", "#2ca02c", 2.0),
    ("activation_correlation_mean", "SAE activation corr.", "#d62728", 2.0),
    ("auprc_profile_correlation_mean", "AUPRC profile stability", "#9467bd", 2.0),
    ("dominant_class_stability_rate", "Dominant-class stability", "#ff7f0e", 2.0),
    ("top12_patch_overlap_mean", "Top-12 patch overlap", "#111111", 2.4),
    ("top12_retained_in_top100_mean", "Top-12 retained @100", "#8c564b", 2.2),
]


class UmapAutoencoder(nn.Module):
    def __init__(self, input_dim: int, latent_dim: int, hidden_dims: tuple[int, int] = (512, 256)) -> None:
        super().__init__()
        h1, h2 = hidden_dims
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, h1),
            nn.LayerNorm(h1),
            nn.GELU(),
            nn.Linear(h1, h2),
            nn.LayerNorm(h2),
            nn.GELU(),
            nn.Linear(h2, latent_dim),
        )
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, h2),
            nn.LayerNorm(h2),
            nn.GELU(),
            nn.Linear(h2, h1),
            nn.LayerNorm(h1),
            nn.GELU(),
            nn.Linear(h1, input_dim),
        )

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        z = self.encoder(x)
        recon = self.decoder(z)
        return z, recon


def classify_feature_groups(feature_row: dict[str, Any]) -> list[str]:
    groups = []
    classifications = set(str(feature_row.get("classifications", "")).split(";"))
    export_groups = set(str(feature_row.get("export_groups", "")).split(";"))
    if (
        "monosemantic" in classifications
        or "nearly-mono" in classifications
        or "monosemantic" in export_groups
        or "nearly-mono" in export_groups
    ):
        groups.append("histoscope_mono")
    if "polysemantic" in classifications or "polysemantic" in export_groups:
        groups.append("histoscope_poly")
    return groups or ["h1_unclassified"]


def choose_indices(n_rows: int, max_rows: int, seed: int) -> np.ndarray:
    if n_rows <= max_rows:
        return np.arange(n_rows)
    rng = np.random.default_rng(seed)
    return np.sort(rng.choice(n_rows, size=max_rows, replace=False))


def build_knn_edges(
    samples: torch.Tensor,
    n_neighbors: int,
    chunk_size: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    n_rows = samples.shape[0]
    sources = []
    targets = []
    for start in range(0, n_rows, chunk_size):
        stop = min(start + chunk_size, n_rows)
        chunk = samples[start:stop]
        dists = torch.cdist(chunk, samples)
        local = torch.arange(stop - start, device=device)
        dists[local, start + local] = float("inf")
        knn = torch.topk(dists, k=n_neighbors, largest=False).indices
        src = torch.arange(start, stop, device=device).repeat_interleave(n_neighbors)
        sources.append(src.cpu())
        targets.append(knn.reshape(-1).cpu())
        del dists, knn, src
    return torch.cat(sources).long(), torch.cat(targets).long()


def umap_cross_entropy_loss(z_src: torch.Tensor, z_dst: torch.Tensor, attractive: bool) -> torch.Tensor:
    dist_sq = (z_src - z_dst).square().sum(dim=1)
    prob = 1.0 / (1.0 + dist_sq)
    eps = 1e-4
    if attractive:
        return -torch.log(prob.clamp_min(eps)).mean()
    return -torch.log((1.0 - prob).clamp_min(eps)).mean()


def train_autoencoder(
    embeddings: np.ndarray,
    dim: int,
    lineage: str,
    run_dir: Path,
    device: torch.device,
    seed: int,
    epochs: int,
    batch_size: int,
    steps_per_epoch: int,
    train_subset_rows: int,
    graph_subset_rows: int,
    n_neighbors: int,
    edge_batch_size: int,
    negative_sample_rate: int,
    lr: float,
    weight_decay: float,
    umap_weight: float,
    cosine_weight: float,
    knn_chunk_size: int,
    save_model: bool,
) -> tuple[UmapAutoencoder, list[dict[str, Any]], dict[str, Any]]:
    torch.manual_seed(seed)
    np.random.seed(seed)
    train_idx = choose_indices(embeddings.shape[0], train_subset_rows, seed)
    graph_idx = choose_indices(train_idx.shape[0], graph_subset_rows, seed + 17)
    train_np = embeddings[train_idx]
    graph_np = train_np[graph_idx]
    train_tensor = torch.from_numpy(train_np).to(device=device, dtype=torch.float32)
    graph_tensor = torch.from_numpy(graph_np).to(device=device, dtype=torch.float32)
    edge_src_cpu, edge_dst_cpu = build_knn_edges(graph_tensor, n_neighbors, knn_chunk_size, device)
    edge_src = edge_src_cpu.to(device)
    edge_dst = edge_dst_cpu.to(device)

    model = UmapAutoencoder(input_dim=embeddings.shape[1], latent_dim=dim).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    history: list[dict[str, Any]] = []
    n_train = train_tensor.shape[0]
    n_graph = graph_tensor.shape[0]
    n_edges = edge_src.shape[0]

    model.train()
    for epoch in range(1, epochs + 1):
        rec_meter = 0.0
        cos_meter = 0.0
        pos_meter = 0.0
        neg_meter = 0.0
        total_meter = 0.0
        for _ in range(steps_per_epoch):
            rec_idx = torch.randint(0, n_train, (batch_size,), device=device)
            edge_idx = torch.randint(0, n_edges, (edge_batch_size,), device=device)
            neg_count = edge_batch_size * negative_sample_rate
            neg_src = torch.randint(0, n_graph, (neg_count,), device=device)
            neg_dst = torch.randint(0, n_graph, (neg_count,), device=device)

            rec_batch = train_tensor.index_select(0, rec_idx)
            z_rec, recon = model(rec_batch)
            rec_loss = F.mse_loss(recon, rec_batch)
            cos_loss = (1.0 - F.cosine_similarity(recon, rec_batch, dim=1)).mean()
            del z_rec

            pos_x = graph_tensor.index_select(0, edge_src.index_select(0, edge_idx))
            pos_y = graph_tensor.index_select(0, edge_dst.index_select(0, edge_idx))
            neg_x = graph_tensor.index_select(0, neg_src)
            neg_y = graph_tensor.index_select(0, neg_dst)
            z_pos_x = model.encoder(pos_x)
            z_pos_y = model.encoder(pos_y)
            z_neg_x = model.encoder(neg_x)
            z_neg_y = model.encoder(neg_y)
            pos_loss = umap_cross_entropy_loss(z_pos_x, z_pos_y, attractive=True)
            neg_loss = umap_cross_entropy_loss(z_neg_x, z_neg_y, attractive=False)
            graph_loss = pos_loss + neg_loss

            loss = rec_loss + cosine_weight * cos_loss + umap_weight * graph_loss
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()

            rec_meter += float(rec_loss.item())
            cos_meter += float(cos_loss.item())
            pos_meter += float(pos_loss.item())
            neg_meter += float(neg_loss.item())
            total_meter += float(loss.item())

        denom = float(steps_per_epoch)
        history.append(
            {
                "lineage": lineage,
                "dim": dim,
                "epoch": epoch,
                "loss_total": total_meter / denom,
                "loss_reconstruction_mse": rec_meter / denom,
                "loss_reconstruction_cosine": cos_meter / denom,
                "loss_umap_positive": pos_meter / denom,
                "loss_umap_negative": neg_meter / denom,
            }
        )

    model.eval()
    info = {
        "lineage": lineage,
        "dim": dim,
        "train_rows_available": int(embeddings.shape[0]),
        "train_subset_rows": int(n_train),
        "graph_subset_rows": int(n_graph),
        "knn_edges": int(n_edges),
        "n_neighbors": int(n_neighbors),
        "epochs": int(epochs),
        "steps_per_epoch": int(steps_per_epoch),
        "batch_size": int(batch_size),
        "edge_batch_size": int(edge_batch_size),
        "negative_sample_rate": int(negative_sample_rate),
        "lr": lr,
        "weight_decay": weight_decay,
        "umap_weight": umap_weight,
        "cosine_weight": cosine_weight,
    }
    if save_model:
        model_path = run_dir / f"compression/models/{lineage}_dim{dim}.pt"
        model_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"state_dict": model.cpu().state_dict(), "info": info}, model_path)
        model.to(device)
    del train_tensor, graph_tensor, edge_src, edge_dst
    return model, history, info


def encode_array(model: UmapAutoencoder, embeddings: np.ndarray, batch_size: int, device: torch.device) -> np.ndarray:
    chunks = []
    model.eval()
    with torch.no_grad():
        for start in range(0, embeddings.shape[0], batch_size):
            batch = torch.from_numpy(embeddings[start : start + batch_size]).to(device=device, dtype=torch.float32)
            z = model.encoder(batch)
            chunks.append(z.cpu().numpy().astype(np.float32, copy=False))
            del batch, z
    return np.concatenate(chunks, axis=0)


def reconstructed_sae_activations_and_embedding_metrics(
    model: torch.nn.Module,
    ae: UmapAutoencoder,
    original_embeddings: np.ndarray,
    feature_ids: list[int],
    batch_size: int,
    device: torch.device,
    latents: np.ndarray | None = None,
) -> tuple[np.ndarray, dict[str, float]]:
    feature_index = torch.tensor(feature_ids, dtype=torch.long, device=device)
    chunks = []
    mse_sum = 0.0
    cosine_sum = 0.0
    row_count = 0
    ae.eval()
    with torch.no_grad():
        for start in range(0, original_embeddings.shape[0], batch_size):
            stop = min(start + batch_size, original_embeddings.shape[0])
            original = torch.from_numpy(original_embeddings[start:stop]).to(device=device, dtype=torch.float32)
            if latents is None:
                _, recon = ae(original)
            else:
                z = torch.from_numpy(latents[start:stop]).to(device=device, dtype=torch.float32)
                recon = ae.decoder(z)
                del z
            mse_sum += float((recon - original).square().mean(dim=1).sum().item())
            cosine_sum += float(F.cosine_similarity(original, recon, dim=1).sum().item())
            row_count += stop - start
            _, h = model(recon)
            chunks.append(h.index_select(1, feature_index).cpu().numpy().astype(np.float32, copy=False))
            del original, recon, h
    return (
        np.concatenate(chunks, axis=0),
        {"reconstruction_mse": mse_sum / row_count, "reconstruction_cosine": cosine_sum / row_count},
    )


def summarize_feature_rows(
    dim: int,
    rows: list[dict[str, Any]],
    reconstruction_metrics: dict[str, float],
    topk_values: list[int],
) -> dict[str, Any]:
    corr_vals = [r["activation_correlation"] for r in rows if r["activation_correlation"] is not None]
    profile_vals = [r["auprc_profile_correlation"] for r in rows if r["auprc_profile_correlation"] is not None]
    summary = {
        "dim": dim,
        "feature_count": len(rows),
        "reconstruction_cosine": reconstruction_metrics["reconstruction_cosine"],
        "reconstruction_mse": reconstruction_metrics["reconstruction_mse"],
        "activation_correlation_mean": float(np.mean(corr_vals)) if corr_vals else None,
        "activation_correlation_median": float(np.median(corr_vals)) if corr_vals else None,
        "auprc_profile_correlation_mean": float(np.mean(profile_vals)) if profile_vals else None,
        "auprc_profile_correlation_median": float(np.median(profile_vals)) if profile_vals else None,
        "dominant_class_stability_rate": float(np.mean([r["dominant_class_stable"] for r in rows])),
        "dominant_class_margin_mean": float(np.mean([r["original_dominant_class_margin"] for r in rows])),
        "dominant_class_margin_median": float(np.median([r["original_dominant_class_margin"] for r in rows])),
        "dominant_class_margin_pass_rate": float(np.mean([r["dominant_class_margin_pass"] for r in rows])),
        "dominant_class_stability_margin_filtered_rate": (
            float(np.mean([r["dominant_class_stable"] for r in rows if r["dominant_class_margin_pass"]]))
            if any(r["dominant_class_margin_pass"] for r in rows)
            else None
        ),
        "active_rate_delta_mean": float(np.mean([r["active_rate_delta"] for r in rows])),
        "activation_mean_abs_diff_mean": float(np.mean([r["activation_mean_abs_diff"] for r in rows])),
        "top12_retained_in_top100_mean": float(np.mean([r["top12_retained_in_top100"] for r in rows])),
        "top12_retained_in_top100_median": float(np.median([r["top12_retained_in_top100"] for r in rows])),
    }
    for threshold in ALIVE_COUNT_THRESHOLDS:
        summary[f"alive_ge_{threshold}_original_count"] = int(
            np.sum([r[f"alive_ge_{threshold}_original"] for r in rows])
        )
        summary[f"alive_ge_{threshold}_reconstructed_count"] = int(
            np.sum([r[f"alive_ge_{threshold}_reconstructed"] for r in rows])
        )
        summary[f"dead_ge_{threshold}_count"] = int(np.sum([r[f"dead_ge_{threshold}"] for r in rows]))
        summary[f"awakened_ge_{threshold}_count"] = int(np.sum([r[f"awakened_ge_{threshold}"] for r in rows]))
        summary[f"dead_ge_{threshold}_rate"] = float(np.mean([r[f"dead_ge_{threshold}"] for r in rows]))
        summary[f"awakened_ge_{threshold}_rate"] = float(np.mean([r[f"awakened_ge_{threshold}"] for r in rows]))
    for k in topk_values:
        summary[f"top{k}_patch_overlap_mean"] = float(np.mean([r[f"top{k}_patch_overlap"] for r in rows]))
        summary[f"top{k}_patch_overlap_median"] = float(np.median([r[f"top{k}_patch_overlap"] for r in rows]))
    return summary


def summarize_group_rows(dim: int, rows: list[dict[str, Any]], topk_values: list[int]) -> list[dict[str, Any]]:
    by_group: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        for group in str(row["h1_preservation_groups"]).split(";"):
            by_group.setdefault(group, []).append(row)
    group_rows = []
    for group, group_features in sorted(by_group.items()):
        corr_vals = [r["activation_correlation"] for r in group_features if r["activation_correlation"] is not None]
        profile_vals = [r["auprc_profile_correlation"] for r in group_features if r["auprc_profile_correlation"] is not None]
        group_row = {
            "dim": dim,
            "group": group,
            "feature_count": len(group_features),
            "activation_correlation_mean": float(np.mean(corr_vals)) if corr_vals else None,
            "activation_correlation_median": float(np.median(corr_vals)) if corr_vals else None,
            "auprc_profile_correlation_mean": float(np.mean(profile_vals)) if profile_vals else None,
            "auprc_profile_correlation_median": float(np.median(profile_vals)) if profile_vals else None,
            "dominant_class_stability_rate": float(np.mean([r["dominant_class_stable"] for r in group_features])),
            "dominant_class_margin_pass_rate": float(
                np.mean([r["dominant_class_margin_pass"] for r in group_features])
            ),
            "dominant_class_stability_margin_filtered_rate": (
                float(
                    np.mean(
                        [r["dominant_class_stable"] for r in group_features if r["dominant_class_margin_pass"]]
                    )
                )
                if any(r["dominant_class_margin_pass"] for r in group_features)
                else None
            ),
            "active_rate_delta_mean": float(np.mean([r["active_rate_delta"] for r in group_features])),
            "top12_retained_in_top100_mean": float(
                np.mean([r["top12_retained_in_top100"] for r in group_features])
            ),
        }
        for threshold in ALIVE_COUNT_THRESHOLDS:
            group_row[f"dead_ge_{threshold}_rate"] = float(
                np.mean([r[f"dead_ge_{threshold}"] for r in group_features])
            )
            group_row[f"awakened_ge_{threshold}_rate"] = float(
                np.mean([r[f"awakened_ge_{threshold}"] for r in group_features])
            )
        for k in topk_values:
            group_row[f"top{k}_patch_overlap_mean"] = float(
                np.mean([r[f"top{k}_patch_overlap"] for r in group_features])
            )
        group_rows.append(group_row)
    return group_rows


def plot_combined_curves(rows: list[dict[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    dims = [row["dim"] for row in rows]
    fig, ax = plt.subplots(figsize=(8.8, 5.2))
    for metric, label, color, linewidth in FIGURE_METRICS:
        ax.plot(dims, [row[metric] for row in rows], marker="o", label=label, color=color, linewidth=linewidth)
    ax.set_xscale("log", base=2)
    ax.set_xticks(dims)
    ax.set_xticklabels([str(dim) for dim in dims])
    ax.set_ylim(0, 1.05)
    ax.set_xlabel("Parametric UMAP-AE dimension")
    ax.set_ylabel("Recovery / stability")
    ax.grid(True, which="major", axis="both", alpha=0.22)
    ax.legend(loc="lower right", frameon=False, fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=220)
    plt.close(fig)


def main() -> int:
    parser = argparse.ArgumentParser(description="Run 13 parametric UMAP autoencoder smoke.")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--slug", default="parametric-umap-ae-smoke")
    parser.add_argument("--dims", type=int, nargs="+", default=DEFAULT_DIMS)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--stats-mode", choices=["split-local", "train-stats"], default="split-local")
    parser.add_argument(
        "--matched-z",
        action="store_true",
        help="Train one corrected UMAP-AE per dimension and reuse its exact latents for LR and fixed-SAE reconstruction.",
    )
    parser.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--lr-calibration", type=Path, default=DEFAULT_LR_CALIBRATION)
    parser.add_argument("--no-lr-calibration", action="store_true")
    parser.add_argument("--classifier-backend", choices=["cuml", "sklearn"], default="cuml")
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--train-subset-rows", type=int, default=20000)
    parser.add_argument("--graph-subset-rows", type=int, default=12000)
    parser.add_argument("--n-neighbors", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=1024)
    parser.add_argument("--edge-batch-size", type=int, default=1024)
    parser.add_argument("--negative-sample-rate", type=int, default=2)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-5)
    parser.add_argument("--umap-weight", type=float, default=0.05)
    parser.add_argument("--cosine-weight", type=float, default=0.25)
    parser.add_argument("--encode-batch-size", type=int, default=2048)
    parser.add_argument("--knn-chunk-size", type=int, default=512)
    parser.add_argument("--no-save-models", action="store_true")
    args = parser.parse_args()

    start = time.perf_counter()
    resources: list[dict[str, Any]] = []
    resources.extend(resource_sample(start))

    config = load_config(args.config)
    run_id, run_dir = create_run_dir(config, args.slug)
    git = git_info()
    seed = int(args.seed if args.seed is not None else config.get("seed", 42))
    cache_root = REPO_ROOT / config["dataset"]["cache_root"]
    label_map_path = REPO_ROOT / config["dataset"]["label_map"]
    label_map = {int(k): v for k, v in read_json(label_map_path).items()}
    class_ids = sorted(label_map)
    dims = sorted(dict.fromkeys(args.dims))
    device = torch.device(args.device)
    calibration = load_lr_calibration(args.lr_calibration)
    use_calibration = not args.no_lr_calibration
    topk_values = [int(k) for k in config["sae_preservation"].get("topk_patches", [12, 20, 50, 100])]

    session_paths = [
        REPO_ROOT / config["pathologist_subset"]["ratings_path"],
        REPO_ROOT / config["pathologist_subset"]["session_b_path"],
    ]
    feature_ids, feature_metadata_rows = extract_h1_features(session_paths)
    if len(feature_ids) != 100:
        raise RuntimeError(f"Expected 100 unique H1 features, found {len(feature_ids)}")

    shutil.copy2(args.config, run_dir / "config.yaml")
    resolved_config = dict(config)
    resolved_config.update(
        {
            "run_id": run_id,
            "run_dir": run_dir.as_posix(),
            "created_at_utc": utc_now(),
            "sweep_dims": dims,
            "stats_mode": args.stats_mode,
            "analysis_role": "parametric_umap_autoencoder_matched_z_corrected" if args.matched_z else "parametric_umap_autoencoder_feasibility_smoke",
            "feature_scope": "h1_pathologist_rated_100",
            "device": args.device,
            "projector": "umap_regularized_autoencoder",
            "random_state": seed,
            "embedding_preprocessing_for_auc": args.stats_mode if args.matched_z else "raw",
            "embedding_preprocessing_for_sae": args.stats_mode,
            "matched_z": args.matched_z,
            "classifier_preprocessing": "train_fit_standard_scaler",
            "classifier_backend": args.classifier_backend,
            "lr_calibration_path": args.lr_calibration.as_posix(),
            "lr_calibration_enabled": use_calibration,
            "epochs": args.epochs,
            "train_subset_rows": args.train_subset_rows,
            "graph_subset_rows": args.graph_subset_rows,
            "n_neighbors": args.n_neighbors,
            "negative_sample_rate": args.negative_sample_rate,
            "shared_modules": ["common.py", "auc_recovery.py", "sae_preservation.py"],
        }
    )
    write_json(run_dir / "resolved_config.json", resolved_config)
    (run_dir / "config_diff_from_parent.patch").write_text(
        "No parent config change; Run 13 adds a nonlinear UMAP-regularized autoencoder smoke.\n",
        encoding="utf-8",
    )
    (run_dir / "git_commit.txt").write_text(git["commit"] + "\n", encoding="utf-8")
    (run_dir / "git_status.txt").write_text(git["status"] + "\n", encoding="utf-8")
    (run_dir / "commands.sh").write_text(
        "#!/usr/bin/env bash\n"
        f"python3 interp_under_compress/scripts/run_013_parametric_umap_autoencoder_smoke.py --config {args.config.as_posix()} --slug {args.slug} --stats-mode {args.stats_mode} --device {args.device} --lr-calibration {args.lr_calibration.as_posix()} --classifier-backend {args.classifier_backend} --dims {' '.join(str(d) for d in dims)} --epochs {args.epochs}\n",
        encoding="utf-8",
    )

    sae_dir = REPO_ROOT / config["sae_preservation"]["model_dir"]
    input_entries = [
        file_entry("config", args.config, "config"),
        file_entry("label_map", label_map_path, "label_map"),
        file_entry("lr_calibration", args.lr_calibration, "classifier_calibration"),
        file_entry("train_stats_used_for_train", stats_path_for_split(cache_root, "train", args.stats_mode), "preprocessing_stats", hash_file=False),
        file_entry("stats_used_for_test", stats_path_for_split(cache_root, "test", args.stats_mode), "preprocessing_stats", hash_file=False),
        file_entry("h1_session_a_metadata", session_paths[0] / "metadata.json", "pathologist_subset_metadata"),
        file_entry("h1_session_b_metadata", session_paths[1] / "metadata.json", "pathologist_subset_metadata"),
        file_entry("sae_metadata", sae_dir / "metadata.json", "sae_metadata"),
        file_entry("sae_checkpoint", sae_dir / "model.pt", "sae_checkpoint", hash_file=False),
        file_entry("common_module", SCRIPT_DIR / "common.py", "project_code"),
        file_entry("auc_recovery_module", SCRIPT_DIR / "auc_recovery.py", "project_code"),
        file_entry("sae_preservation_module", SCRIPT_DIR / "sae_preservation.py", "project_code"),
        file_entry("run13_script", SCRIPT_DIR / "run_013_parametric_umap_autoencoder_smoke.py", "project_code"),
    ]

    training_rows: list[dict[str, Any]] = []
    training_info_rows: list[dict[str, Any]] = []

    if args.matched_z:
        train_raw, y_train, _ = load_preprocessed_split(cache_root, "train", args.stats_mode)
        test_raw, y_test, _ = load_preprocessed_split(cache_root, "test", args.stats_mode)
    else:
        train_raw, y_train = load_raw_split(cache_root, "train")
        test_raw, y_test = load_raw_split(cache_root, "test")
    resources.extend(resource_sample(start))

    auc_rows: list[dict[str, Any]] = []
    per_class_rows: list[dict[str, Any]] = []
    lr_param_rows: list[dict[str, Any]] = []
    full_params_payload = classifier_lr_params(
        train_raw.shape[1],
        calibration,
        use_calibration,
        args.classifier_backend,
        None,
        None,
        None,
    )
    full_metrics, full_class_rows = fit_predict_lr(
        train_raw,
        y_train,
        test_raw,
        y_test,
        "full",
        full_params_payload["params"],
        args.classifier_backend,
    )
    full_metrics.update(
        {
            "dim": train_raw.shape[1],
            "projector": "original",
            "auc_recovery_ratio": 1.0,
            "lr_param_source": full_params_payload["source"],
        }
    )
    auc_rows.append(full_metrics)
    per_class_rows.extend(full_class_rows)
    lr_param_rows.append(
        lr_param_row("full", train_raw.shape[1], full_params_payload["source"], full_params_payload["params"], args.classifier_backend)
    )
    full_auc = full_metrics["macro_auc_ovr"]

    if not args.matched_z:
        for dim in dims:
            ae, history, info = train_autoencoder(
                embeddings=train_raw,
                dim=dim,
                lineage="auc_raw",
                run_dir=run_dir,
                device=device,
                seed=seed + dim,
                epochs=args.epochs,
                batch_size=args.batch_size,
                steps_per_epoch=max(1, math.ceil(min(train_raw.shape[0], args.train_subset_rows) / args.batch_size)),
                train_subset_rows=args.train_subset_rows,
                graph_subset_rows=args.graph_subset_rows,
                n_neighbors=args.n_neighbors,
                edge_batch_size=args.edge_batch_size,
                negative_sample_rate=args.negative_sample_rate,
                lr=args.lr,
                weight_decay=args.weight_decay,
                umap_weight=args.umap_weight,
                cosine_weight=args.cosine_weight,
                knn_chunk_size=args.knn_chunk_size,
                save_model=not args.no_save_models,
            )
            training_rows.extend(history)
            training_info_rows.append(info)
            z_train = encode_array(ae, train_raw, args.encode_batch_size, device)
            z_test = encode_array(ae, test_raw, args.encode_batch_size, device)
            params_payload = classifier_lr_params(dim, calibration, use_calibration, args.classifier_backend, None, None, None)
            dim_metrics, dim_class_rows = fit_predict_lr(
                z_train,
                y_train,
                z_test,
                y_test,
                f"pumap_ae_{dim}",
                params_payload["params"],
                args.classifier_backend,
            )
            dim_metrics.update(
                {
                    "dim": dim,
                    "projector": "parametric_umap_autoencoder",
                    "auc_recovery_ratio": float(dim_metrics["macro_auc_ovr"] / full_auc) if full_auc else None,
                    "lr_param_source": params_payload["source"],
                }
            )
            auc_rows.append(dim_metrics)
            per_class_rows.extend(dim_class_rows)
            lr_param_rows.append(
                lr_param_row(f"pumap_ae_{dim}", dim, params_payload["source"], params_payload["params"], args.classifier_backend)
            )
            del ae, z_train, z_test
            gc.collect()
            torch.cuda.empty_cache() if device.type == "cuda" else None
            resources.extend(resource_sample(start))

    for row in per_class_rows:
        row["class_name"] = label_map.get(int(row["class_id"]), str(row["class_id"]))
    write_csv(run_dir / "auc_recovery/auc_recovery_metrics.csv", auc_rows)
    write_csv(run_dir / "auc_recovery/per_class_auc.csv", per_class_rows)
    write_csv(run_dir / "auc_recovery/lr_params.csv", lr_param_rows)
    if args.matched_z:
        train_sae, test_sae, labels = train_raw, test_raw, y_test
    else:
        del train_raw, test_raw
        gc.collect()
        train_sae, _, _ = load_preprocessed_split(cache_root, "train", args.stats_mode)
        test_sae, labels, _ = load_preprocessed_split(cache_root, "test", args.stats_mode)
    model, _ = load_sae(sae_dir, device)
    batch_size = int(config["sae_preservation"].get("activation_batch_size", 1024))
    original_acts = sae_feature_activations(model, test_sae, feature_ids, batch_size, device)
    resources.extend(resource_sample(start))

    feature_meta_by_id = {row["feature_id"]: row for row in feature_metadata_rows}
    for row in feature_metadata_rows:
        row["preservation_groups"] = ";".join(classify_feature_groups(row))
    original_profiles = {
        feature_id: auprc_profile(labels, original_acts[:, col], class_ids)
        for col, feature_id in enumerate(feature_ids)
    }

    feature_rows: list[dict[str, Any]] = []
    auprc_rows: list[dict[str, Any]] = []
    summary_rows: list[dict[str, Any]] = []
    group_summary_rows: list[dict[str, Any]] = []

    for dim in dims:
        ae, history, info = train_autoencoder(
            embeddings=train_sae,
            dim=dim,
            lineage="matched_train_stats" if args.matched_z else "sae_split_local",
            run_dir=run_dir,
            device=device,
            seed=seed + dim if args.matched_z else seed + 1000 + dim,
            epochs=args.epochs,
            batch_size=args.batch_size,
            steps_per_epoch=max(1, math.ceil(min(train_sae.shape[0], args.train_subset_rows) / args.batch_size)),
            train_subset_rows=args.train_subset_rows,
            graph_subset_rows=args.graph_subset_rows,
            n_neighbors=args.n_neighbors,
            edge_batch_size=args.edge_batch_size,
            negative_sample_rate=args.negative_sample_rate,
            lr=args.lr,
            weight_decay=args.weight_decay,
            umap_weight=args.umap_weight,
            cosine_weight=args.cosine_weight,
            knn_chunk_size=args.knn_chunk_size,
            save_model=not args.no_save_models,
        )
        training_rows.extend(history)
        training_info_rows.append(info)
        if args.matched_z:
            z_train = encode_array(ae, train_sae, args.encode_batch_size, device)
            z_test = encode_array(ae, test_sae, args.encode_batch_size, device)
            params_payload = classifier_lr_params(dim, calibration, use_calibration, args.classifier_backend, None, None, None)
            dim_metrics, dim_class_rows = fit_predict_lr(
                z_train, y_train, z_test, y_test, f"matched_train_stats_pumap_ae_{dim}",
                params_payload["params"], args.classifier_backend,
            )
            dim_metrics.update({
                "dim": dim,
                "projector": "parametric_umap_autoencoder",
                "auc_recovery_ratio": float(dim_metrics["macro_auc_ovr"] / full_auc) if full_auc else None,
                "lr_param_source": params_payload["source"],
                "coordinate_lineage": "corrected_train_stats",
            })
            auc_rows.append(dim_metrics)
            per_class_rows.extend(dim_class_rows)
            lr_param_rows.append(lr_param_row(
                f"matched_train_stats_pumap_ae_{dim}", dim, params_payload["source"],
                params_payload["params"], args.classifier_backend,
            ))
        recon_acts, recon_metrics = reconstructed_sae_activations_and_embedding_metrics(
            model=model,
            ae=ae,
            original_embeddings=test_sae,
            feature_ids=feature_ids,
            batch_size=batch_size,
            device=device,
            latents=z_test if args.matched_z else None,
        )
        dim_feature_rows = []
        for col, feature_id in enumerate(feature_ids):
            orig = original_acts[:, col]
            recon = recon_acts[:, col]
            orig_profile = original_profiles[feature_id]
            recon_profile = auprc_profile(labels, recon, class_ids)
            orig_dom_idx = int(np.argmax(orig_profile))
            recon_dom_idx = int(np.argmax(recon_profile))
            orig_active_count = int(np.count_nonzero(orig))
            recon_active_count = int(np.count_nonzero(recon))
            original_margin = top_two_margin(orig_profile)
            metadata = feature_meta_by_id[feature_id]
            row = {
                "dim": dim,
                "feature_id": feature_id,
                "activation_correlation": pearson_or_none(orig, recon),
                "original_active_count": orig_active_count,
                "reconstructed_active_count": recon_active_count,
                "original_active_rate": float(np.mean(orig != 0.0)),
                "reconstructed_active_rate": float(np.mean(recon != 0.0)),
                "active_rate_delta": float(np.mean(recon != 0.0) - np.mean(orig != 0.0)),
                "activation_mean_abs_diff": float(np.mean(np.abs(orig - recon))),
                "original_dominant_class_id": class_ids[orig_dom_idx],
                "original_dominant_class": label_map[class_ids[orig_dom_idx]],
                "reconstructed_dominant_class_id": class_ids[recon_dom_idx],
                "reconstructed_dominant_class": label_map[class_ids[recon_dom_idx]],
                "dominant_class_stable": bool(orig_dom_idx == recon_dom_idx),
                "original_dominant_class_margin": original_margin,
                "dominant_class_margin_threshold": DOMINANT_MARGIN_THRESHOLD,
                "dominant_class_margin_pass": bool(original_margin > DOMINANT_MARGIN_THRESHOLD),
                "auprc_profile_correlation": pearson_or_none(orig_profile, recon_profile),
                "h1_preservation_groups": metadata["preservation_groups"],
            }
            for threshold in ALIVE_COUNT_THRESHOLDS:
                alive_before = orig_active_count >= threshold
                alive_after = recon_active_count >= threshold
                row[f"alive_ge_{threshold}_original"] = bool(alive_before)
                row[f"alive_ge_{threshold}_reconstructed"] = bool(alive_after)
                row[f"dead_ge_{threshold}"] = bool(alive_before and not alive_after)
                row[f"awakened_ge_{threshold}"] = bool(not alive_before and alive_after)
            for k in topk_values:
                row[f"top{k}_patch_overlap"] = topk_overlap(orig, recon, k)
            row["top12_retained_in_top100"] = topk_retained_at_k(orig, recon, 12, 100)
            row.update({f"h1_{key}": value for key, value in metadata.items() if key != "feature_id"})
            feature_rows.append(row)
            dim_feature_rows.append(row)
            for class_id, orig_ap, recon_ap in zip(class_ids, orig_profile, recon_profile):
                auprc_rows.append(
                    {
                        "dim": dim,
                        "feature_id": feature_id,
                        "class_id": class_id,
                        "class_name": label_map[class_id],
                        "original_auprc": float(orig_ap),
                        "reconstructed_auprc": float(recon_ap),
                        "delta_auprc": float(recon_ap - orig_ap),
                    }
                )
        summary_rows.append(summarize_feature_rows(dim, dim_feature_rows, recon_metrics, topk_values))
        group_summary_rows.extend(summarize_group_rows(dim, dim_feature_rows, topk_values))
        del ae, recon_acts
        gc.collect()
        torch.cuda.empty_cache() if device.type == "cuda" else None
        resources.extend(resource_sample(start))

    write_csv(run_dir / "sae_preservation/h1_feature_preservation.csv", feature_rows)
    write_csv(run_dir / "sae_preservation/h1_auprc_profiles.csv", auprc_rows)
    write_csv(run_dir / "tables/h1_sae_preservation_summary.csv", summary_rows)
    write_csv(run_dir / "tables/h1_sae_preservation_group_summary.csv", group_summary_rows)
    write_csv(run_dir / "tables/training_history.csv", training_rows)
    write_csv(run_dir / "tables/training_info.csv", training_info_rows)
    write_csv(run_dir / "inputs/h1_feature_subset.csv", feature_metadata_rows)

    if args.matched_z:
        for row in per_class_rows:
            row["class_name"] = label_map.get(int(row["class_id"]), str(row["class_id"]))
        # The matched AUC rows are produced in the shared-model loop above.
        write_csv(run_dir / "auc_recovery/auc_recovery_metrics.csv", auc_rows)
        write_csv(run_dir / "auc_recovery/per_class_auc.csv", per_class_rows)
        write_csv(run_dir / "auc_recovery/lr_params.csv", lr_param_rows)

    auc_by_dim = {row["dim"]: row for row in auc_rows if row["projector"] == "parametric_umap_autoencoder"}
    combined_rows = []
    for row in summary_rows:
        auc = auc_by_dim[row["dim"]]
        combined_rows.append(
            {
                "dim": row["dim"],
                "auc_recovery_ratio": auc["auc_recovery_ratio"],
                "macro_auc_ovr": auc["macro_auc_ovr"],
                "accuracy": auc["accuracy"],
                "reconstruction_cosine": row["reconstruction_cosine"],
                "reconstruction_mse": row["reconstruction_mse"],
                "activation_correlation_mean": row["activation_correlation_mean"],
                "activation_correlation_median": row["activation_correlation_median"],
                "top12_patch_overlap_mean": row["top12_patch_overlap_mean"],
                "top12_patch_overlap_median": row["top12_patch_overlap_median"],
                "top12_retained_in_top100_mean": row["top12_retained_in_top100_mean"],
                "top12_retained_in_top100_median": row["top12_retained_in_top100_median"],
                "top20_patch_overlap_mean": row["top20_patch_overlap_mean"],
                "top50_patch_overlap_mean": row["top50_patch_overlap_mean"],
                "top100_patch_overlap_mean": row["top100_patch_overlap_mean"],
                "auprc_profile_correlation_mean": row["auprc_profile_correlation_mean"],
                "auprc_profile_correlation_median": row["auprc_profile_correlation_median"],
                "dominant_class_stability_rate": row["dominant_class_stability_rate"],
                "dominant_class_margin_mean": row["dominant_class_margin_mean"],
                "dominant_class_margin_median": row["dominant_class_margin_median"],
                "dominant_class_margin_pass_rate": row["dominant_class_margin_pass_rate"],
                "dominant_class_stability_margin_filtered_rate": row[
                    "dominant_class_stability_margin_filtered_rate"
                ],
                "dead_ge_1_rate": row["dead_ge_1_rate"],
                "awakened_ge_1_rate": row["awakened_ge_1_rate"],
                "dead_ge_5_rate": row["dead_ge_5_rate"],
                "awakened_ge_5_rate": row["awakened_ge_5_rate"],
                "dead_ge_10_rate": row["dead_ge_10_rate"],
                "awakened_ge_10_rate": row["awakened_ge_10_rate"],
                "dead_ge_50_rate": row["dead_ge_50_rate"],
                "awakened_ge_50_rate": row["awakened_ge_50_rate"],
            }
        )
    write_csv(run_dir / "tables/parametric_umap_ae_auc_vs_sae_preservation.csv", combined_rows)
    plot_combined_curves(combined_rows, run_dir / "figures/parametric_umap_ae_auc_vs_sae_preservation.png")

    write_json(
        run_dir / "compression/parametric_umap_ae_summary.json",
        {
            "method": "umap_regularized_autoencoder",
            "dims": dims,
            "lineages": ["matched_train_stats"] if args.matched_z else ["auc_raw", "sae_split_local"],
            "objective": "MSE + cosine reconstruction + UMAP-style attractive/repulsive kNN graph loss",
            "models_saved_under": "compression/models",
            "models_saved": not args.no_save_models,
        },
    )
    write_json(run_dir / "inputs/input_manifest.json", input_entries)
    write_json(run_dir / "environment.json", environment_payload())
    wall_time = round(time.perf_counter() - start, 3)
    resources.extend(resource_sample(start))
    resource_summary = summarize_resources(resources, wall_time)
    write_csv(run_dir / "resource_usage.csv", resources)
    write_json(run_dir / "resource_summary.json", resource_summary)
    write_json(
        run_dir / "manifest.json",
        [
            file_entry("auc_metrics", run_dir / "auc_recovery/auc_recovery_metrics.csv", "result_table"),
            file_entry("h1_summary", run_dir / "tables/h1_sae_preservation_summary.csv", "result_table"),
            file_entry("combined_summary", run_dir / "tables/parametric_umap_ae_auc_vs_sae_preservation.csv", "result_table"),
            file_entry("training_history", run_dir / "tables/training_history.csv", "training_table"),
            file_entry("combined_figure", run_dir / "figures/parametric_umap_ae_auc_vs_sae_preservation.png", "figure"),
        ],
    )
    (run_dir / "stdout.log").write_text("Run completed successfully.\n", encoding="utf-8")
    (run_dir / "stderr.log").write_text("", encoding="utf-8")
    (run_dir / "README.md").write_text(f"# {run_id}\n\nRun 13 parametric UMAP-style autoencoder smoke.\n", encoding="utf-8")
    (run_dir / "rationale.md").write_text(
        "# Run 13 Rationale\n\n"
        "This smoke tests a nonlinear reconstructive compressor inspired by parametric UMAP. "
        "It is included because UMAP appeared in the anonymous companion compression lineage, "
        "but plain UMAP lacks a clean inverse for SAE-preservation metrics. The autoencoder "
        "decoder makes reconstructed-SAE evaluation possible while explicitly labeling the "
        "method as learned and nonlinear.\n",
        encoding="utf-8",
    )
    run_log = f"""# Run Log

## Run Metadata

- Run name: Run 13 parametric UMAP-style autoencoder smoke
- Run ID: {run_id}
- Date started: {created_at if (created_at := resolved_config["created_at_utc"]) else ""}
- Date finished: {utc_now()}
- Wall-clock time: {wall_time} sec
- Git commit: {git["commit"]}
- Git branch: {git["branch"]}
- Git status clean?: {'no' if git['status'] else 'yes'}
- Config file: {args.config.as_posix()}
- Analysis role: parametric UMAP autoencoder feasibility smoke
- Operator: Codex

## Scientific Purpose

- Question: Can a nonlinear UMAP-regularized autoencoder provide a useful reconstructive comparator?
- Expected result: produce preliminary AUC and H1 SAE-preservation metrics at dims {', '.join(str(d) for d in dims)}.

## Outputs

- AUC metrics: `auc_recovery/auc_recovery_metrics.csv`
- H1 SAE preservation: `tables/h1_sae_preservation_summary.csv`
- Combined table: `tables/parametric_umap_ae_auc_vs_sae_preservation.csv`
- Training history: `tables/training_history.csv`
- Model checkpoints: `compression/models/`
- Figure: `figures/parametric_umap_ae_auc_vs_sae_preservation.png`

## Resource Usage

- Telemetry file: `resource_usage.csv`
- Summary file: `resource_summary.json`
- Wall-clock time: {wall_time} sec
- Peak RSS memory: {resource_summary.get('rss_bytes_peak')}
- Peak GPU VRAM: {resource_summary.get('gpu_mem_used_bytes_peak')}

## Decision

- Keep: yes, as feasibility smoke only
- Promote to paper figure: no, not before tuning/replication
- Rerun: likely, with tuned objective and seeds if the smoke is promising
"""
    (run_dir / "run_log.md").write_text(run_log, encoding="utf-8")
    print(f"Run directory: {run_dir}")
    print("Completed Run 13 parametric UMAP-style autoencoder smoke.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

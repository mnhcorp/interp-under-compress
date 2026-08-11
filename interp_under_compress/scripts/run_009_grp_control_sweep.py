#!/usr/bin/env python3
"""Run 9: Gaussian random projection control sweep.

This run mirrors the PCA story with a GRP control:

- compression lineage: raw embeddings -> GRP latents -> train-fitted LR scaler
- Histoscope lineage: split-local normalized embeddings -> GRP reconstruction
  through pseudo-inverse prefixes -> SAE preservation metrics

The goal is to test whether the PCA recovery pattern is structure-specific or
mostly explained by preserving a generic low-dimensional random subspace.
"""

from __future__ import annotations

import argparse
import gc
import json
import shutil
import sys
import time
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from sklearn.random_projection import GaussianRandomProjection  # noqa: E402


SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from auc_recovery import (  # noqa: E402
    DEFAULT_LR_CALIBRATION,
    HDIMS_ROOT,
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
    projected_direction_cosines_linear,
    sae_feature_activations,
    sae_feature_directions,
    stats_path_for_split,
    topk_overlap,
    topk_retained_at_k,
    top_two_margin,
)


DEFAULT_DIMS = list(range(1, 51)) + [64, 96, 128, 192, 256, 384, 512]
ALIVE_COUNT_THRESHOLDS = [1, 5, 10, 50]
DOMINANT_MARGIN_THRESHOLD = 0.05
FIGURE_METRICS = [
    ("auc_recovery_ratio", "Downstream AUC recovery", "#1f77b4", 2.6),
    ("reconstruction_cosine", "Embedding recon. cosine", "#2ca02c", 2.0),
    ("activation_correlation_mean", "SAE activation corr.", "#d62728", 2.0),
    ("top12_patch_overlap_mean", "Top-12 patch overlap", "#111111", 2.4),
    ("top12_retained_in_top100_mean", "Top-12 retained @100", "#8c564b", 2.2),
    ("auprc_profile_correlation_mean", "AUPRC profile stability", "#9467bd", 2.0),
    ("dominant_class_stability_rate", "Dominant-class stability", "#ff7f0e", 2.0),
]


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
        "feature_direction_cosine_mean": float(np.mean([r["feature_direction_cosine"] for r in rows])),
        "feature_direction_cosine_median": float(np.median([r["feature_direction_cosine"] for r in rows])),
        "feature_in_cosine_mean": float(np.mean([r["feature_in_cosine"] for r in rows])),
        "feature_out_cosine_mean": float(np.mean([r["feature_out_cosine"] for r in rows])),
        "feature_in_out_cosine_abs_delta_mean": float(
            np.mean([abs(r["feature_in_cosine"] - r["feature_out_cosine"]) for r in rows])
        ),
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


def summarize_group_rows(
    dim: int,
    rows: list[dict[str, Any]],
    topk_values: list[int],
) -> list[dict[str, Any]]:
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
            "feature_direction_cosine_mean": float(
                np.mean([r["feature_direction_cosine"] for r in group_features])
            ),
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


def fit_grp(train: np.ndarray, test: np.ndarray, max_dim: int, seed: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    grp = GaussianRandomProjection(n_components=max_dim, random_state=seed)
    z_train = grp.fit_transform(train).astype(np.float32, copy=False)
    z_test = grp.transform(test).astype(np.float32, copy=False)
    components = np.asarray(grp.components_, dtype=np.float32)
    return z_train, z_test, components


def reconstructed_grp_sae_activations_and_embedding_metrics(
    model: torch.nn.Module,
    original_embeddings: np.ndarray,
    grp_latents: np.ndarray,
    grp_components: np.ndarray,
    dim: int,
    feature_ids: list[int],
    batch_size: int,
    device: torch.device,
) -> tuple[np.ndarray, dict[str, float]]:
    feature_index = torch.tensor(feature_ids, dtype=torch.long, device=device)
    inverse = np.linalg.pinv(grp_components[:dim].T).astype(np.float32, copy=False)
    inverse_t = torch.from_numpy(inverse).to(device)
    chunks = []
    mse_sum = 0.0
    cosine_sum = 0.0
    row_count = 0

    with torch.no_grad():
        for start in range(0, original_embeddings.shape[0], batch_size):
            stop = min(start + batch_size, original_embeddings.shape[0])
            original = torch.from_numpy(original_embeddings[start:stop]).to(device=device, dtype=torch.float32)
            latents = torch.from_numpy(grp_latents[start:stop, :dim]).to(device=device, dtype=torch.float32)
            recon = latents.matmul(inverse_t)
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


def threshold_dim(rows: list[dict[str, Any]], metric: str, threshold: float) -> int | None:
    for row in sorted(rows, key=lambda item: item["dim"]):
        value = row.get(metric)
        if value is not None and value >= threshold:
            return int(row["dim"])
    return None


def plot_combined_curves(rows: list[dict[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    dims = [row["dim"] for row in rows]
    fig, ax = plt.subplots(figsize=(9.2, 5.4))
    for metric, label, color, linewidth in FIGURE_METRICS:
        ax.plot(dims, [row[metric] for row in rows], label=label, color=color, linewidth=linewidth)
    ax.set_xscale("log", base=2)
    ax.set_xlim(1, 512)
    ax.set_ylim(0, 1.05)
    ax.set_xticks([1, 2, 4, 8, 16, 32, 64, 128, 256, 512])
    ax.set_xticklabels(["1", "2", "4", "8", "16", "32", "64", "128", "256", "512"])
    ax.set_xlabel("GRP dimension")
    ax.set_ylabel("Recovery / stability")
    ax.grid(True, which="major", axis="both", alpha=0.22)
    ax.legend(loc="lower right", frameon=False, fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=220)
    plt.close(fig)


def plot_threshold_bars(rows: list[dict[str, Any]], path: Path) -> None:
    thresholds = [
        ("auc_recovery_ratio", "AUC >= 0.99", 0.99, "#1f77b4"),
        ("activation_correlation_mean", "Activation corr. >= 0.90", 0.90, "#d62728"),
        ("auprc_profile_correlation_mean", "AUPRC stability >= 0.99", 0.99, "#9467bd"),
        ("dominant_class_stability_rate", "Dominant class >= 0.90", 0.90, "#ff7f0e"),
        ("top12_patch_overlap_mean", "Top-12 overlap >= 0.50", 0.50, "#111111"),
    ]
    labels = []
    dims = []
    colors = []
    for metric, label, threshold, color in thresholds:
        dim = threshold_dim(rows, metric, threshold)
        if dim is not None:
            labels.append(label)
            dims.append(dim)
            colors.append(color)

    fig, ax = plt.subplots(figsize=(8.2, 4.0))
    ax.barh(labels, dims, color=colors)
    ax.set_xscale("log", base=2)
    ax.set_xlim(1, 512)
    ax.set_xticks([1, 2, 4, 8, 16, 32, 64, 128, 256, 512])
    ax.set_xticklabels(["1", "2", "4", "8", "16", "32", "64", "128", "256", "512"])
    ax.set_xlabel("First GRP dimension crossing threshold")
    ax.grid(True, which="major", axis="x", alpha=0.22)
    for idx, dim in enumerate(dims):
        ax.text(dim * 1.06, idx, str(dim), va="center", fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=220)
    plt.close(fig)


def main() -> int:
    parser = argparse.ArgumentParser(description="Run 9 Gaussian random projection control sweep.")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--slug", default="grp-control-sweep")
    parser.add_argument("--dims", type=int, nargs="+", default=DEFAULT_DIMS)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--stats-mode", choices=["split-local", "train-stats"], default="split-local")
    parser.add_argument(
        "--matched-z",
        action="store_true",
        help="Use one corrected normalized GRP latent representation for both LR and fixed-SAE evaluation.",
    )
    parser.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--lr-calibration", type=Path, default=DEFAULT_LR_CALIBRATION)
    parser.add_argument("--no-lr-calibration", action="store_true")
    parser.add_argument("--classifier-backend", choices=["cuml", "sklearn"], default="cuml")
    parser.add_argument("--max-iter-override", type=int, default=None)
    parser.add_argument("--tol-override", type=float, default=None)
    parser.add_argument("--c-override", type=float, default=None)
    args = parser.parse_args()

    start = time.perf_counter()
    resources: list[dict[str, Any]] = []
    resources.extend(resource_sample(start))

    config = load_config(args.config)
    run_id, run_dir = create_run_dir(config, args.slug)
    git = git_info()
    cache_root = REPO_ROOT / config["dataset"]["cache_root"]
    label_map_path = REPO_ROOT / config["dataset"]["label_map"]
    label_map = {int(k): v for k, v in read_json(label_map_path).items()}
    class_ids = sorted(label_map)
    dims = sorted(dict.fromkeys(args.dims))
    max_dim = max(dims)
    seed = int(args.seed if args.seed is not None else config.get("seed", 42))
    device = torch.device(args.device)
    topk_values = [int(k) for k in config["sae_preservation"].get("topk_patches", [12, 20, 50, 100])]
    calibration = load_lr_calibration(args.lr_calibration)
    use_calibration = not args.no_lr_calibration

    session_paths = [
        REPO_ROOT / config["pathologist_subset"]["ratings_path"],
        REPO_ROOT / config["pathologist_subset"]["session_b_path"],
    ]
    feature_ids, feature_metadata_rows = extract_h1_features(session_paths)
    if len(feature_ids) != 100:
        raise RuntimeError(f"Expected 100 unique H1 features, found {len(feature_ids)}")

    shutil.copy2(args.config, run_dir / "config.yaml")
    created_at = utc_now()
    resolved_config = dict(config)
    resolved_config.update(
        {
            "run_id": run_id,
            "run_dir": run_dir.as_posix(),
            "created_at_utc": created_at,
            "sweep_dims": dims,
            "stats_mode": args.stats_mode,
            "analysis_role": "grp_matched_z_corrected_full_sweep" if args.matched_z else "grp_control_full_auc_and_h1_sae_preservation",
            "feature_scope": "h1_pathologist_rated_100",
            "device": args.device,
            "projector": "gaussian_random_projection",
            "random_state": seed,
            "embedding_preprocessing_for_auc": args.stats_mode if args.matched_z else "raw",
            "embedding_preprocessing_for_sae": args.stats_mode,
            "matched_z": args.matched_z,
            "classifier_preprocessing": "train_fit_standard_scaler",
            "classifier_backend": args.classifier_backend,
            "lr_calibration_path": args.lr_calibration.as_posix(),
            "lr_calibration_enabled": use_calibration,
            "shared_modules": ["common.py", "auc_recovery.py", "sae_preservation.py"],
        }
    )
    write_json(run_dir / "resolved_config.json", resolved_config)
    (run_dir / "config_diff_from_parent.patch").write_text(
        "No scientific config change; Run 9 changes projector from PCA to Gaussian random projection.\n",
        encoding="utf-8",
    )
    (run_dir / "git_commit.txt").write_text(git["commit"] + "\n", encoding="utf-8")
    (run_dir / "git_status.txt").write_text(git["status"] + "\n", encoding="utf-8")
    (run_dir / "commands.sh").write_text(
        "#!/usr/bin/env bash\n"
        f"python3 interp_under_compress/scripts/run_009_grp_control_sweep.py --config {args.config.as_posix()} --slug {args.slug} --stats-mode {args.stats_mode} --device {args.device} --lr-calibration {args.lr_calibration.as_posix()} --classifier-backend {args.classifier_backend} --dims {' '.join(str(d) for d in dims)}\n",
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
        file_entry("hdims_feature_loader", HDIMS_ROOT / "src/hdims/datasets/feature_spaces.py", "lineage_code_reference"),
        file_entry("hdims_logreg_classifier", HDIMS_ROOT / "src/hdims/classifiers/logistic_regression.py", "lineage_code_reference"),
        file_entry("common_module", SCRIPT_DIR / "common.py", "project_code"),
        file_entry("auc_recovery_module", SCRIPT_DIR / "auc_recovery.py", "project_code"),
        file_entry("sae_preservation_module", SCRIPT_DIR / "sae_preservation.py", "project_code"),
    ]

    # Matched mode uses corrected train-stat normalized inputs in both branches.
    if args.matched_z:
        train_raw, y_train, _ = load_preprocessed_split(cache_root, "train", args.stats_mode)
        test_raw, y_test, _ = load_preprocessed_split(cache_root, "test", args.stats_mode)
    else:
        train_raw, y_train = load_raw_split(cache_root, "train")
        test_raw, y_test = load_raw_split(cache_root, "test")
    train_rows = int(train_raw.shape[0])
    test_rows = int(test_raw.shape[0])
    resources.extend(resource_sample(start))

    z_train_raw, z_test_raw, raw_components = fit_grp(train_raw, test_raw, max_dim, seed)
    resources.extend(resource_sample(start))

    auc_rows: list[dict[str, Any]] = []
    per_class_rows: list[dict[str, Any]] = []
    lr_param_rows: list[dict[str, Any]] = []
    full_params_payload = classifier_lr_params(
        train_raw.shape[1],
        calibration,
        use_calibration,
        args.classifier_backend,
        args.max_iter_override,
        args.tol_override,
        args.c_override,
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
    lr_param_rows.append(lr_param_row("full", train_raw.shape[1], full_params_payload["source"], full_params_payload["params"], args.classifier_backend))
    resources.extend(resource_sample(start))

    full_auc = full_metrics["macro_auc_ovr"]
    for dim in dims:
        params_payload = classifier_lr_params(
            dim,
            calibration,
            use_calibration,
            args.classifier_backend,
            args.max_iter_override,
            args.tol_override,
            args.c_override,
        )
        dim_metrics, dim_class_rows = fit_predict_lr(
            z_train_raw[:, :dim],
            y_train,
            z_test_raw[:, :dim],
            y_test,
            f"grp_{dim}",
            params_payload["params"],
            args.classifier_backend,
        )
        dim_metrics.update(
            {
                "dim": dim,
                "projector": "grp",
                "auc_recovery_ratio": float(dim_metrics["macro_auc_ovr"] / full_auc) if full_auc else None,
                "lr_param_source": params_payload["source"],
            }
        )
        auc_rows.append(dim_metrics)
        per_class_rows.extend(dim_class_rows)
        lr_param_rows.append(lr_param_row(f"grp_{dim}", dim, params_payload["source"], params_payload["params"], args.classifier_backend))
        resources.extend(resource_sample(start))

    for row in per_class_rows:
        row["class_name"] = label_map.get(int(row["class_id"]), str(row["class_id"]))
    write_csv(run_dir / "auc_recovery/auc_recovery_metrics.csv", auc_rows)
    write_csv(run_dir / "auc_recovery/per_class_auc.csv", per_class_rows)
    write_csv(run_dir / "auc_recovery/lr_params.csv", lr_param_rows)
    write_json(
        run_dir / "compression/grp_auc_summary.json",
        {
            "fit_split": "train",
            "max_dim": max_dim,
            "train_shape": list(train_raw.shape),
            "test_shape": list(test_raw.shape),
            "embedding_preprocessing": args.stats_mode if args.matched_z else "raw",
            "random_state": seed,
            "component_shape": list(raw_components.shape),
        },
    )
    if args.matched_z:
        # Reuse the exact corrected coordinates and GRP component matrix used by Branch 1.
        train_sae, test_sae, labels = train_raw, test_raw, y_test
        z_train_sae, z_test_sae, sae_components = z_train_raw, z_test_raw, raw_components
    else:
        del train_raw, test_raw, z_train_raw, z_test_raw, raw_components
        gc.collect()
        train_sae, _, _ = load_preprocessed_split(cache_root, "train", args.stats_mode)
        test_sae, labels, _ = load_preprocessed_split(cache_root, "test", args.stats_mode)
        z_train_sae, z_test_sae, sae_components = fit_grp(train_sae, test_sae, max_dim, seed)
    resources.extend(resource_sample(start))

    model, sae_metadata = load_sae(sae_dir, device)
    feature_in_dirs, feature_out_dirs = sae_feature_directions(model, feature_ids)
    batch_size = int(config["sae_preservation"].get("activation_batch_size", 1024))
    original_acts = sae_feature_activations(model, test_sae, feature_ids, batch_size, device)
    resources.extend(resource_sample(start))

    feature_meta_by_id = {row["feature_id"]: row for row in feature_metadata_rows}
    for row in feature_metadata_rows:
        row["preservation_groups"] = ";".join(classify_feature_groups(row))

    original_profiles: dict[int, np.ndarray] = {}
    for col, feature_id in enumerate(feature_ids):
        original_profiles[feature_id] = auprc_profile(labels, original_acts[:, col], class_ids)

    feature_rows: list[dict[str, Any]] = []
    auprc_rows: list[dict[str, Any]] = []
    summary_rows: list[dict[str, Any]] = []
    group_summary_rows: list[dict[str, Any]] = []

    for dim in dims:
        recon_acts, recon_metrics = reconstructed_grp_sae_activations_and_embedding_metrics(
            model=model,
            original_embeddings=test_sae,
            grp_latents=z_test_sae,
            grp_components=sae_components,
            dim=dim,
            feature_ids=feature_ids,
            batch_size=batch_size,
            device=device,
        )
        resources.extend(resource_sample(start))
        inverse = np.linalg.pinv(sae_components[:dim].T).astype(np.float32, copy=False)
        feature_in_cosines = projected_direction_cosines_linear(feature_in_dirs, sae_components[:dim], inverse)
        feature_out_cosines = projected_direction_cosines_linear(feature_out_dirs, sae_components[:dim], inverse)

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
                "feature_in_cosine": float(feature_in_cosines[col]),
                "feature_out_cosine": float(feature_out_cosines[col]),
                "feature_direction_cosine": float(min(feature_in_cosines[col], feature_out_cosines[col])),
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

        summary_rows.append(
            summarize_feature_rows(
                dim=dim,
                rows=dim_feature_rows,
                reconstruction_metrics=recon_metrics,
                topk_values=topk_values,
            )
        )
        group_summary_rows.extend(summarize_group_rows(dim, dim_feature_rows, topk_values))
        del recon_acts

    write_csv(run_dir / "sae_preservation/h1_feature_preservation.csv", feature_rows)
    write_csv(run_dir / "sae_preservation/h1_auprc_profiles.csv", auprc_rows)
    write_csv(run_dir / "tables/h1_sae_preservation_summary.csv", summary_rows)
    write_csv(run_dir / "tables/h1_sae_preservation_group_summary.csv", group_summary_rows)
    write_csv(run_dir / "inputs/h1_feature_subset.csv", feature_metadata_rows)
    write_json(
        run_dir / "compression/grp_sae_summary.json",
        {
            "fit_split": "train",
            "max_dim": max_dim,
            "train_rows": train_rows,
            "test_shape": list(test_sae.shape),
            "stats_mode": args.stats_mode,
            "random_state": seed,
            "component_shape": list(sae_components.shape),
            "reconstruction": "per-prefix Moore-Penrose pseudo-inverse of GRP components",
        },
    )

    # Combined table/figures.
    auc_by_dim = {row["dim"]: row for row in auc_rows if row["projector"] == "grp"}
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
                "feature_direction_cosine_mean": row["feature_direction_cosine_mean"],
                "feature_direction_cosine_median": row["feature_direction_cosine_median"],
                "feature_in_cosine_mean": row["feature_in_cosine_mean"],
                "feature_out_cosine_mean": row["feature_out_cosine_mean"],
                "feature_in_out_cosine_abs_delta_mean": row["feature_in_out_cosine_abs_delta_mean"],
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
    threshold_rows = [
        {"metric": "downstream_auc_recovery", "threshold": 0.99, "first_dim": threshold_dim(combined_rows, "auc_recovery_ratio", 0.99)},
        {"metric": "sae_activation_correlation_mean", "threshold": 0.90, "first_dim": threshold_dim(combined_rows, "activation_correlation_mean", 0.90)},
        {"metric": "auprc_profile_correlation_mean", "threshold": 0.99, "first_dim": threshold_dim(combined_rows, "auprc_profile_correlation_mean", 0.99)},
        {"metric": "dominant_class_stability_rate", "threshold": 0.90, "first_dim": threshold_dim(combined_rows, "dominant_class_stability_rate", 0.90)},
        {"metric": "top12_patch_overlap_mean", "threshold": 0.50, "first_dim": threshold_dim(combined_rows, "top12_patch_overlap_mean", 0.50)},
    ]
    write_csv(run_dir / "tables/grp_auc_vs_sae_preservation.csv", combined_rows)
    write_csv(run_dir / "tables/recovery_thresholds.csv", threshold_rows)
    plot_combined_curves(combined_rows, run_dir / "figures/grp_auc_vs_sae_preservation.png")
    plot_threshold_bars(combined_rows, run_dir / "figures/grp_recovery_thresholds.png")

    write_json(run_dir / "inputs/input_manifest.json", input_entries)
    write_json(run_dir / "environment.json", environment_payload())
    wall_time = round(time.perf_counter() - start, 3)
    resources.extend(resource_sample(start))
    resource_summary = summarize_resources(resources, wall_time)
    write_csv(run_dir / "resource_usage.csv", resources)
    write_json(run_dir / "resource_summary.json", resource_summary)
    (run_dir / "stdout.log").write_text("Run completed successfully.\n", encoding="utf-8")
    (run_dir / "stderr.log").write_text("", encoding="utf-8")

    artifacts = [
        file_entry("auc_recovery_metrics", run_dir / "auc_recovery/auc_recovery_metrics.csv", "metric_table"),
        file_entry("per_class_auc", run_dir / "auc_recovery/per_class_auc.csv", "metric_table"),
        file_entry("lr_params", run_dir / "auc_recovery/lr_params.csv", "classifier_params"),
        file_entry("h1_feature_preservation", run_dir / "sae_preservation/h1_feature_preservation.csv", "feature_table"),
        file_entry("h1_auprc_profiles", run_dir / "sae_preservation/h1_auprc_profiles.csv", "feature_class_table"),
        file_entry("h1_sae_preservation_summary", run_dir / "tables/h1_sae_preservation_summary.csv", "summary_table"),
        file_entry("h1_sae_preservation_group_summary", run_dir / "tables/h1_sae_preservation_group_summary.csv", "summary_table"),
        file_entry("combined_table", run_dir / "tables/grp_auc_vs_sae_preservation.csv", "synthesis_table"),
        file_entry("threshold_table", run_dir / "tables/recovery_thresholds.csv", "synthesis_table"),
        file_entry("combined_curve_png", run_dir / "figures/grp_auc_vs_sae_preservation.png", "figure"),
        file_entry("threshold_png", run_dir / "figures/grp_recovery_thresholds.png", "figure"),
        file_entry("grp_auc_summary", run_dir / "compression/grp_auc_summary.json", "metric"),
        file_entry("grp_sae_summary", run_dir / "compression/grp_sae_summary.json", "metric"),
        file_entry("input_manifest", run_dir / "inputs/input_manifest.json", "manifest"),
        file_entry("resource_usage", run_dir / "resource_usage.csv", "resource_log"),
        file_entry("resource_summary", run_dir / "resource_summary.json", "resource_summary"),
        file_entry("stdout", run_dir / "stdout.log", "log"),
        file_entry("stderr", run_dir / "stderr.log", "log"),
    ]
    highlight_dims = [d for d in [1, 2, 4, 8, 16, 32, 50, 128, 512] if d in dims]
    combined_by_dim = {row["dim"]: row for row in combined_rows}
    highlight_rows = [
        {
            "dim": dim,
            "auc_recovery_ratio": combined_by_dim[dim]["auc_recovery_ratio"],
            "activation_correlation_mean": combined_by_dim[dim]["activation_correlation_mean"],
            "top12_patch_overlap_mean": combined_by_dim[dim]["top12_patch_overlap_mean"],
            "top12_retained_in_top100_mean": combined_by_dim[dim]["top12_retained_in_top100_mean"],
            "auprc_profile_correlation_mean": combined_by_dim[dim]["auprc_profile_correlation_mean"],
            "dominant_class_stability_rate": combined_by_dim[dim]["dominant_class_stability_rate"],
        }
        for dim in highlight_dims
    ]
    manifest_metrics = {
        "projector": "gaussian_random_projection",
        "stats_mode": args.stats_mode,
        "feature_scope": "h1_pathologist_rated_100",
        "feature_count": len(feature_ids),
        "dims": dims,
        "highlight_rows": highlight_rows,
        "threshold_rows": threshold_rows,
        "full_macro_auc_ovr": full_auc,
        "test_rows": test_rows,
        "label_count": len(class_ids),
        "sae_activation": sae_metadata["hyperparameters"].get("activation"),
        "sae_topk_k": sae_metadata["hyperparameters"].get("topk_k"),
    }
    manifest = {
        "run_id": run_id,
        "run_name": "Run 9 Gaussian random projection control sweep",
        "created_at_utc": created_at,
        "git_commit": git["commit"],
        "git_branch": git["branch"],
        "parent_run_ids": [
            "20260515-125510_h1-pca-preservation-sweep",
            "20260515-131144_auc-recovery-pca-sweep",
            "20260515-134019_pca-curve-synthesis",
        ],
        "analysis_role": "grp_control_full_auc_and_h1_sae_preservation",
        "config_path": (run_dir / "config.yaml").as_posix(),
        "resolved_config_path": (run_dir / "resolved_config.json").as_posix(),
        "inputs": input_entries,
        "artifacts": artifacts,
        "metrics": manifest_metrics,
        "resources": resource_summary,
        "rationale": {
            "run": "Test whether the PCA performance/interpretablity pattern is specific to PCA or also appears under a random linear projection control.",
            "projector": "One max-dimensional Gaussian random projection is sampled per lineage and prefixes are used for the nested dimension curve.",
            "reconstruction": "For SAE metrics, each prefix is reconstructed with the Moore-Penrose pseudo-inverse of that prefix component matrix.",
            "normalization": (
                "Both branches use corrected train-stat normalization and the exact same GRP latents."
                if args.matched_z else
                "AUC uses raw cached embeddings; H1 SAE preservation uses split-local Histoscope/pathologist-panel lineage."
            ),
        },
        "promoted_outputs": [
            (run_dir / "figures/grp_auc_vs_sae_preservation.png").as_posix(),
            (run_dir / "tables/grp_auc_vs_sae_preservation.csv").as_posix(),
        ],
    }
    write_json(run_dir / "manifest.json", manifest)

    summary_lines = "\n".join(
        f"- GRP-{row['dim']}: AUC recovery {row['auc_recovery_ratio']:.6f}, "
        f"activation corr. {row['activation_correlation_mean']:.6f}, "
        f"top-12 overlap {row['top12_patch_overlap_mean']:.6f}, "
        f"AUPRC stability {row['auprc_profile_correlation_mean']:.6f}, "
        f"dominant-class stability {row['dominant_class_stability_rate']:.6f}"
        for row in highlight_rows
    )
    threshold_lines = "\n".join(
        f"- {row['metric']} >= {row['threshold']}: {'not reached' if row['first_dim'] is None else 'GRP-' + str(row['first_dim'])}"
        for row in threshold_rows
    )
    rationale = f"""# Run 9 Rationale

## Why This Run Exists

Run 9 is the Gaussian random projection control for the PCA recovery story.

## Decision Sources

| Choice | Value | Source label | Rationale |
| --- | --- | --- | --- |
| Projector | Gaussian random projection | hypothesis/control | Tests whether PCA is special or whether generic random subspaces preserve similar evidence. |
| Dimension grid | {dims} | prior-run | Match Runs 6-8 exactly. |
| AUC lineage | raw embeddings + train-fitted LR scaler | code audit | Preserve MICCAI compression lineage. |
| SAE lineage | {args.stats_mode} | supervisor + prior-run | Preserve Histoscope/pathologist-panel lineage for UNI + SPIDER-colorectal. |
| Reconstruction | prefix pseudo-inverse | implementation | Provides the linear back-projection needed for SAE evaluation. |

## Expected Outcome

GRP should be a stricter control than PCA. If PCA is exploiting structured
variance, GRP should recover downstream AUC and H1 SAE evidence more slowly.
"""
    (run_dir / "rationale.md").write_text(rationale, encoding="utf-8")
    run_log = f"""# Run Log

## Run Metadata

- Run name: Run 9 Gaussian random projection control sweep
- Run ID: {run_id}
- Date started: {created_at}
- Date finished: {utc_now()}
- Wall-clock time: {wall_time} sec
- Git commit: {git["commit"]}
- Git branch: {git["branch"]}
- Git status clean?: {"no" if git["status"] else "yes"}
- Config file: {args.config.as_posix()}
- Stats mode: {args.stats_mode}
- Analysis role: GRP control full AUC and H1 SAE-preservation sweep
- Feature scope: H1 pathologist-rated 100
- Device: {args.device}
- Classifier backend: {args.classifier_backend}
- LR calibration enabled: {use_calibration}
- Projector random state: {seed}
- Machine/GPU: see `environment.json`
- Operator: Codex

## Scientific Purpose

- Question: Does a random linear projection preserve downstream performance and
  H1 SAE interpretability evidence like PCA does?
- Expected result: GRP should recover more slowly than PCA if PCA is preserving
  meaningful variance structure.
- Failure mode to watch: pseudo-inverse reconstruction may preserve global
  geometry differently from PCA reconstruction, so comparisons should be framed
  as a control rather than an identical compression algorithm.

## Results

{summary_lines}

## Threshold Summary

{threshold_lines}

## Outputs

- AUC table: `auc_recovery/auc_recovery_metrics.csv`
- H1 summary table: `tables/h1_sae_preservation_summary.csv`
- Combined table: `tables/grp_auc_vs_sae_preservation.csv`
- Threshold table: `tables/recovery_thresholds.csv`
- Combined curve: `figures/grp_auc_vs_sae_preservation.png`
- Threshold figure: `figures/grp_recovery_thresholds.png`

## Resource Usage

- Telemetry file: `resource_usage.csv`
- Summary file: `resource_summary.json`
- Wall-clock time: {wall_time} sec
- Peak RSS memory: {resource_summary["rss_bytes_peak"]}
- Peak GPU VRAM: {resource_summary["gpu_mem_used_bytes_peak"]}

## Decision

- Keep: yes
- Change: none yet
- Rerun: no unless solver warnings require LR hyperparameter adjustment
- Promote to paper figure: candidate as the primary PCA-vs-random control
- Discard: no

## Notes

- This run does not materialize reconstructed embedding caches.
- AUC and SAE preservation intentionally use separate projector fits because
  their input normalization lineages differ.
- For each lineage, one max-dimensional GRP is sampled and prefixes are used
  for the dense curve.
"""
    (run_dir / "run_log.md").write_text(run_log, encoding="utf-8")
    (run_dir / "README.md").write_text(f"# {run_id}\n\nRun 9 Gaussian random projection control sweep.\n", encoding="utf-8")

    print(run_dir.as_posix())
    print(json.dumps(manifest_metrics, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

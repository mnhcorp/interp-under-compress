#!/usr/bin/env python3
"""Run 6: full H1 PCA preservation sweep.

This run extends the Run 4 H1 SAE-preservation smoke test from a few dimensions
to a dense PCA curve. It keeps the UNI + SPIDER-colorectal expert-anchor
normalization regime explicit and uses shared project helpers for provenance.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from sklearn.decomposition import PCA


SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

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
from auc_recovery import (  # noqa: E402
    DEFAULT_LR_CALIBRATION,
    classifier_lr_params,
    fit_predict_lr,
    load_lr_calibration,
    lr_param_row,
)
from sae_preservation import (  # noqa: E402
    auprc_profile,
    extract_h1_features,
    load_preprocessed_split,
    load_sae,
    pearson_or_none,
    projected_direction_cosines_pca,
    reconstructed_sae_activations_and_embedding_metrics,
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
    pca_explained_variance: float,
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
        "explained_variance_ratio": pca_explained_variance,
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


def main() -> int:
    parser = argparse.ArgumentParser(description="Run 6 full H1 PCA preservation sweep.")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--slug", default="h1-pca-preservation-sweep")
    parser.add_argument("--dims", type=int, nargs="+", default=DEFAULT_DIMS)
    parser.add_argument("--stats-mode", choices=["split-local", "train-stats"], default="split-local")
    parser.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    parser.add_argument(
        "--matched-lr",
        action="store_true",
        help="Evaluate LR on the exact PCA coordinates used by the SAE reconstruction branch.",
    )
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
    session_paths = [
        REPO_ROOT / config["pathologist_subset"]["ratings_path"],
        REPO_ROOT / config["pathologist_subset"]["session_b_path"],
    ]
    feature_ids, feature_metadata_rows = extract_h1_features(session_paths)
    if len(feature_ids) != 100:
        raise RuntimeError(f"Expected 100 unique H1 features, found {len(feature_ids)}")

    dims = sorted(dict.fromkeys(args.dims))
    max_dim = max(dims)
    calibration = load_lr_calibration(args.lr_calibration)
    use_calibration = not args.no_lr_calibration
    topk_values = [int(k) for k in config["sae_preservation"].get("topk_patches", [12, 20, 50, 100])]
    device = torch.device(args.device)

    shutil.copy2(args.config, run_dir / "config.yaml")
    resolved_config = dict(config)
    resolved_config.update(
        {
            "run_id": run_id,
            "run_dir": run_dir.as_posix(),
            "created_at_utc": utc_now(),
            "sweep_dims": dims,
            "stats_mode": args.stats_mode,
            "analysis_role": "primary_baseline_aligned_full_h1_sweep",
            "feature_scope": "h1_pathologist_rated_100",
            "matched_lr": args.matched_lr,
            "classifier_preprocessing": "train_fit_standard_scaler" if args.matched_lr else None,
            "classifier_backend": args.classifier_backend if args.matched_lr else None,
            "lr_calibration_path": args.lr_calibration.as_posix() if args.matched_lr else None,
            "device": args.device,
            "shared_modules": ["common.py", "sae_preservation.py"],
        }
    )
    write_json(run_dir / "resolved_config.json", resolved_config)
    (run_dir / "config_diff_from_parent.patch").write_text(
        "No parent config diff; Run 6 derives from MVP config and expands Run 4 dimensions.\n",
        encoding="utf-8",
    )
    (run_dir / "git_commit.txt").write_text(git["commit"] + "\n", encoding="utf-8")
    (run_dir / "git_status.txt").write_text(git["status"] + "\n", encoding="utf-8")
    (run_dir / "commands.sh").write_text(
        "#!/usr/bin/env bash\n"
        f"python3 interp_under_compress/scripts/run_006_h1_pca_preservation_sweep.py --config {args.config.as_posix()} --slug {args.slug} --stats-mode {args.stats_mode} --device {args.device} --dims {' '.join(str(d) for d in dims)}\n",
        encoding="utf-8",
    )

    sae_dir = REPO_ROOT / config["sae_preservation"]["model_dir"]
    input_entries = [
        file_entry("config", args.config, "config"),
        file_entry("label_map", label_map_path, "label_map"),
        file_entry("train_stats_used_for_train", stats_path_for_split(cache_root, "train", args.stats_mode), "preprocessing_stats", hash_file=False),
        file_entry("stats_used_for_test", stats_path_for_split(cache_root, "test", args.stats_mode), "preprocessing_stats", hash_file=False),
        file_entry("h1_session_a_metadata", session_paths[0] / "metadata.json", "pathologist_subset_metadata"),
        file_entry("h1_session_b_metadata", session_paths[1] / "metadata.json", "pathologist_subset_metadata"),
        file_entry("sae_metadata", sae_dir / "metadata.json", "sae_metadata"),
        file_entry("sae_checkpoint", sae_dir / "model.pt", "sae_checkpoint", hash_file=False),
        file_entry("common_module", SCRIPT_DIR / "common.py", "project_code"),
        file_entry("sae_preservation_module", SCRIPT_DIR / "sae_preservation.py", "project_code"),
    ]
    if args.matched_lr:
        input_entries.extend(
            [
                file_entry("lr_calibration", args.lr_calibration, "classifier_calibration"),
                file_entry("auc_recovery_module", SCRIPT_DIR / "auc_recovery.py", "project_code"),
            ]
        )

    train, train_labels, _ = load_preprocessed_split(cache_root, "train", args.stats_mode)
    test, labels, _ = load_preprocessed_split(cache_root, "test", args.stats_mode)
    train_rows = int(train.shape[0])
    resources.extend(resource_sample(start))

    pca = PCA(n_components=max_dim, svd_solver="randomized", random_state=config.get("seed", 42))
    z_train = pca.fit_transform(train)
    z_test = pca.transform(test).astype(np.float32, copy=False)
    resources.extend(resource_sample(start))

    auc_rows: list[dict[str, Any]] = []
    auc_per_class_rows: list[dict[str, Any]] = []
    lr_param_rows: list[dict[str, Any]] = []
    full_auc: float | None = None
    if args.matched_lr:
        full_params_payload = classifier_lr_params(
            train.shape[1], calibration, use_calibration, args.classifier_backend,
            args.max_iter_override, args.tol_override, args.c_override,
        )
        full_metrics, full_class_rows = fit_predict_lr(
            train, train_labels, test, labels,
            "corrected_train_stats_no_compression", full_params_payload["params"], args.classifier_backend,
        )
        full_auc = full_metrics["macro_auc_ovr"]
        full_metrics.update({
            "dim": train.shape[1], "projector": "original", "auc_recovery_ratio": 1.0,
            "lr_param_source": full_params_payload["source"], "coordinate_lineage": "corrected_train_stats",
        })
        auc_rows.append(full_metrics)
        auc_per_class_rows.extend(full_class_rows)
        lr_param_rows.append(lr_param_row(
            "corrected_train_stats_no_compression", train.shape[1], full_params_payload["source"],
            full_params_payload["params"], args.classifier_backend,
        ))
        resources.extend(resource_sample(start))

    model, sae_metadata = load_sae(sae_dir, device)
    feature_in_dirs, feature_out_dirs = sae_feature_directions(model, feature_ids)
    batch_size = int(config["sae_preservation"].get("activation_batch_size", 1024))
    original_acts = sae_feature_activations(model, test, feature_ids, batch_size, device)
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
        if args.matched_lr:
            params_payload = classifier_lr_params(
                dim, calibration, use_calibration, args.classifier_backend,
                args.max_iter_override, args.tol_override, args.c_override,
            )
            dim_auc_metrics, dim_class_rows = fit_predict_lr(
                z_train[:, :dim], train_labels, z_test[:, :dim], labels,
                f"corrected_train_stats_pca_{dim}", params_payload["params"], args.classifier_backend,
            )
            dim_auc_metrics.update({
                "dim": dim,
                "projector": "pca",
                "explained_variance_ratio": float(np.sum(pca.explained_variance_ratio_[:dim])),
                "auc_recovery_ratio": float(dim_auc_metrics["macro_auc_ovr"] / full_auc) if full_auc else None,
                "lr_param_source": params_payload["source"],
                "coordinate_lineage": "corrected_train_stats",
            })
            auc_rows.append(dim_auc_metrics)
            auc_per_class_rows.extend(dim_class_rows)
            lr_param_rows.append(lr_param_row(
                f"corrected_train_stats_pca_{dim}", dim, params_payload["source"],
                params_payload["params"], args.classifier_backend,
            ))
            resources.extend(resource_sample(start))

        recon_acts, recon_metrics = reconstructed_sae_activations_and_embedding_metrics(
            model=model,
            original_embeddings=test,
            pca_latents=z_test,
            pca_components=pca.components_,
            pca_mean=pca.mean_,
            dim=dim,
            feature_ids=feature_ids,
            batch_size=batch_size,
            device=device,
        )
        resources.extend(resource_sample(start))
        feature_in_cosines = projected_direction_cosines_pca(feature_in_dirs, pca.components_, dim)
        feature_out_cosines = projected_direction_cosines_pca(feature_out_dirs, pca.components_, dim)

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
                pca_explained_variance=float(np.sum(pca.explained_variance_ratio_[:dim])),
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
    if args.matched_lr:
        for row in auc_per_class_rows:
            row["class_name"] = label_map.get(int(row["class_id"]), str(row["class_id"]))
        write_csv(run_dir / "auc_recovery/matched_z_auc_recovery_metrics.csv", auc_rows)
        write_csv(run_dir / "auc_recovery/matched_z_per_class_auc.csv", auc_per_class_rows)
        write_csv(run_dir / "auc_recovery/matched_z_lr_params.csv", lr_param_rows)
        summary_by_dim = {row["dim"]: row for row in summary_rows}
        auc_by_dim = {row["dim"]: row for row in auc_rows}
        landmark_rows = []
        for dim in [5, 9, 48]:
            if dim in summary_by_dim and dim in auc_by_dim:
                landmark_rows.append({
                    "dim": dim,
                    "matched_z_auc_ratio": auc_by_dim[dim]["auc_recovery_ratio"],
                    "matched_z_macro_auc_ovr": auc_by_dim[dim]["macro_auc_ovr"],
                    "strict_top12_overlap": summary_by_dim[dim]["top12_patch_overlap_mean"],
                    "top12_retained_at_100": summary_by_dim[dim]["top12_retained_in_top100_mean"],
                    "activation_correlation": summary_by_dim[dim]["activation_correlation_mean"],
                    "auprc_profile_correlation": summary_by_dim[dim]["auprc_profile_correlation_mean"],
                })
        write_csv(run_dir / "tables/matched_z_pca_s3_landmarks.csv", landmark_rows)
    write_json(
        run_dir / "compression/pca_summary.json",
        {
            "fit_split": "train",
            "max_dim": max_dim,
            "train_rows": train_rows,
            "test_shape": list(test.shape),
            "svd_solver": "randomized",
            "random_state": config.get("seed", 42),
            "stats_mode": args.stats_mode,
            "explained_variance_ratio_by_dim": {
                str(dim): float(np.sum(pca.explained_variance_ratio_[:dim])) for dim in dims
            },
        },
    )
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
        file_entry("h1_feature_preservation", run_dir / "sae_preservation/h1_feature_preservation.csv", "feature_table"),
        file_entry("h1_auprc_profiles", run_dir / "sae_preservation/h1_auprc_profiles.csv", "feature_class_table"),
        file_entry("h1_sae_preservation_summary", run_dir / "tables/h1_sae_preservation_summary.csv", "summary_table"),
        file_entry("h1_sae_preservation_group_summary", run_dir / "tables/h1_sae_preservation_group_summary.csv", "summary_table"),
        file_entry("h1_feature_subset", run_dir / "inputs/h1_feature_subset.csv", "input_table"),
        file_entry("pca_summary", run_dir / "compression/pca_summary.json", "metric"),
        file_entry("resource_usage", run_dir / "resource_usage.csv", "resource_log"),
        file_entry("resource_summary", run_dir / "resource_summary.json", "resource_summary"),
        file_entry("stdout", run_dir / "stdout.log", "log"),
        file_entry("stderr", run_dir / "stderr.log", "log"),
    ]
    if args.matched_lr:
        artifacts.extend([
            file_entry("matched_z_auc_metrics", run_dir / "auc_recovery/matched_z_auc_recovery_metrics.csv", "metric_table"),
            file_entry("matched_z_auc_per_class", run_dir / "auc_recovery/matched_z_per_class_auc.csv", "metric_table"),
            file_entry("matched_z_lr_params", run_dir / "auc_recovery/matched_z_lr_params.csv", "parameter_table"),
            file_entry("matched_z_s3_landmarks", run_dir / "tables/matched_z_pca_s3_landmarks.csv", "summary_table"),
        ])
    manifest_metrics = {
        "stats_mode": args.stats_mode,
        "feature_scope": "h1_pathologist_rated_100",
        "feature_count": len(feature_ids),
        "dims": dims,
        "summary_by_dim": summary_rows,
        "group_summary_by_dim": group_summary_rows,
        "test_rows": int(test.shape[0]),
        "label_count": len(class_ids),
        "sae_activation": sae_metadata["hyperparameters"].get("activation"),
        "sae_topk_k": sae_metadata["hyperparameters"].get("topk_k"),
    }
    if args.matched_lr:
        manifest_metrics["matched_z_auc_summary_by_dim"] = auc_rows
    manifest = {
        "run_id": run_id,
        "run_name": "Run 6 full H1 PCA preservation sweep",
        "created_at_utc": resolved_config["created_at_utc"],
        "git_commit": git["commit"],
        "git_branch": git["branch"],
        "parent_run_id": "20260514-225950_sae-preservation-smoke-h1",
        "analysis_role": "primary_baseline_aligned_full_h1_sweep",
        "config_path": (run_dir / "config.yaml").as_posix(),
        "resolved_config_path": (run_dir / "resolved_config.json").as_posix(),
        "inputs": input_entries,
        "artifacts": artifacts,
        "metrics": manifest_metrics,
        "resources": resource_summary,
        "rationale": {
            "run": "Scale the Run 4 H1 smoke test to a dense PCA dimension curve.",
            "stats_mode": (
                "train-stats is the corrected, leakage-free normalization regime: train statistics are fitted on train embeddings and applied to both train and test."
                if args.stats_mode == "train-stats"
                else "split-local reproduces the historical post-hoc panel-export sensitivity regime."
            ),
            "dims": "Use 1..50 plus selected larger dimensions to locate interpretability recovery thresholds and compare against AUC recovery.",
            "matched_lr": "LR is trained on the exact PCA coordinates used for reconstruction, with a train-fitted StandardScaler applied after PCA." if args.matched_lr else "Not enabled for this run.",
            "shared_code": "Use common.py for provenance utilities and sae_preservation.py for cache/SAE/metric helpers.",
        },
        "promoted_outputs": [],
    }
    write_json(run_dir / "manifest.json", manifest)

    highlight_dims = [d for d in [1, 2, 4, 8, 16, 32, 50, 128, 512] if d in dims]
    summary_by_dim = {row["dim"]: row for row in summary_rows}
    summary_lines = "\n".join(
        f"- PCA-{dim}: recon cosine {summary_by_dim[dim]['reconstruction_cosine']:.6f}, "
        f"activation corr mean {summary_by_dim[dim]['activation_correlation_mean']:.6f}, "
        f"top12 overlap mean {summary_by_dim[dim]['top12_patch_overlap_mean']:.6f}, "
        f"AUPRC profile corr mean {summary_by_dim[dim]['auprc_profile_correlation_mean']:.6f}, "
        f"dominant-class stability {summary_by_dim[dim]['dominant_class_stability_rate']:.6f}"
        for dim in highlight_dims
    )
    rationale = f"""# Run 6 Rationale

## Why This Run Exists

Run 6 turns the Run 4 H1 smoke test into a dense PCA preservation curve for the
100 pathologist-rated H1 features.

## Decision Sources

| Choice | Value | Source label | Rationale |
| --- | --- | --- | --- |
| Feature scope | H1 100 features | supervisor + prior-run | Expert-grounded subset anchors the MVP to pathologist-reviewed Histoscope features. |
| Normalization | {args.stats_mode} | correction audit | {'Corrected train-fitted statistics are applied to both train and test.' if args.stats_mode == 'train-stats' else 'Historical split-local export convention is reproduced only as a sensitivity regime.'} |
| Matched LR | {args.matched_lr} | reviewer control | {'Train LR on the exact PCA latents reconstructed for SAE evaluation.' if args.matched_lr else 'No matched-coordinate classifier control requested.'} |
| Dimensions | {dims} | prior-run + hypothesis | Dense low-dimensional curve plus selected high dimensions tests where interpretability recovers relative to AUC. |
| SAE activation | full TopK then H1 slice | implementation | Preserves actual TopK SAE behavior while keeping output tables focused. |
| Shared code | common.py + sae_preservation.py | engineering | Reduces provenance/metric boilerplate drift for future runs. |

## Expected Outcome

AUC recovery should be high early, while exact patch-level interpretability
evidence should recover more slowly.
"""
    (run_dir / "rationale.md").write_text(rationale, encoding="utf-8")
    run_log = f"""# Run Log

## Run Metadata

- Run name: Run 6 full H1 PCA preservation sweep
- Run ID: {run_id}
- Date started: {resolved_config["created_at_utc"]}
- Date finished: {utc_now()}
- Wall-clock time: {wall_time} sec
- Git commit: {git["commit"]}
- Git branch: {git["branch"]}
- Git status clean?: {"no" if git["status"] else "yes"}
- Config file: {args.config.as_posix()}
- Stats mode: {args.stats_mode}
- Matched-coordinate LR: {args.matched_lr}
- Analysis role: primary baseline-aligned full H1 PCA sweep
- Feature scope: H1 pathologist-rated 100
- Device: {args.device}
- Resolved config: {(run_dir / "resolved_config.json").as_posix()}
- Parent run ID: 20260514-225950_sae-preservation-smoke-h1
- Machine/GPU: see `environment.json`
- Operator: Codex

## Scientific Purpose

- Question: Across a dense PCA dimension grid, do the exact PCA coordinates used for fixed-SAE reconstruction retain classifier AUC before reviewed feature evidence?
- Expected result: preservation improves with dimension but patch overlap recovers later than matched-coordinate AUC.
- Failure mode to watch: apparent reconstruction recovery without top-patch or dominant-class stability.

## Results

{summary_lines}

## Resource Usage

- Telemetry file: `resource_usage.csv`
- Summary file: `resource_summary.json`
- Wall-clock time: {wall_time} sec
- Peak RSS memory: {resource_summary["rss_bytes_peak"]}
- Peak GPU VRAM: {resource_summary["gpu_mem_used_bytes_peak"]}

## Decision

- Keep: yes
- Change: none yet
- Rerun: no
- Promote to paper figure: candidate after plotting/CI
- Discard: no

## Notes

- This run does not materialize reconstructed embedding caches.
- When enabled, LR uses the exact train/test PCA latents used by the reconstruction branch; its StandardScaler is fit only on train latents.
- SAE activations are computed by applying the full TopK SAE and then slicing to H1 features.
- Reconstructed embeddings are generated per batch on the selected device to avoid repeated CPU materialization across the dense dimension grid.
- Shared helpers: `interp_under_compress/scripts/common.py` and `interp_under_compress/scripts/sae_preservation.py`.
"""
    (run_dir / "run_log.md").write_text(run_log, encoding="utf-8")
    (run_dir / "README.md").write_text(f"# {run_id}\n\nRun 6 full H1 PCA preservation sweep.\n", encoding="utf-8")

    print(run_dir.as_posix())
    print(json.dumps(manifest_metrics, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

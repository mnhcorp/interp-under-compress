#!/usr/bin/env python3
"""Run 18: PCA-48 SAE-on-reconstructions finetune sanity arm."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
os.environ.setdefault("PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION", "python")
import torch
import torch.nn.functional as F
from sklearn.decomposition import PCA
from torch.utils.data import DataLoader, TensorDataset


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
from run_006_h1_pca_preservation_sweep import classify_feature_groups  # noqa: E402
from sae_preservation import (  # noqa: E402
    auprc_profile,
    extract_h1_features,
    load_preprocessed_split,
    load_sae,
    pearson_or_none,
    sae_feature_activations,
    sae_feature_directions,
    stats_path_for_split,
    top_two_margin,
    topk_overlap,
    topk_retained_at_k,
)


DIM = 48
MAX_PCA_DIM = 512
ALIVE_COUNT_THRESHOLDS = [1, 5, 10, 50]
DOMINANT_MARGIN_THRESHOLD = 0.05


def reconstruct_from_pca(latents: np.ndarray, components: np.ndarray, mean: np.ndarray, dim: int) -> np.ndarray:
    return (latents[:, :dim] @ components[:dim] + mean).astype(np.float32, copy=False)


def direction_cosine(a: np.ndarray, b: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    denom = np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1)
    out = np.zeros(a.shape[0], dtype=np.float32)
    valid = denom > eps
    out[valid] = np.sum(a[valid] * b[valid], axis=1) / denom[valid]
    return out


def eval_reconstruction_loss(
    model: torch.nn.Module,
    embeddings: np.ndarray,
    batch_size: int,
    device: torch.device,
) -> float:
    total = 0.0
    count = 0
    model.eval()
    with torch.no_grad():
        for start in range(0, embeddings.shape[0], batch_size):
            stop = min(start + batch_size, embeddings.shape[0])
            batch = torch.from_numpy(embeddings[start:stop]).to(device=device, dtype=torch.float32)
            recon, _ = model(batch)
            total += float(F.mse_loss(recon, batch, reduction="sum").item())
            count += int(np.prod(batch.shape))
    return total / max(1, count)


def summarize_rows(label: str, rows: list[dict[str, Any]], reconstruction_loss: float | None) -> dict[str, Any]:
    corr_vals = [r["activation_correlation"] for r in rows if r["activation_correlation"] is not None]
    profile_vals = [r["auprc_profile_correlation"] for r in rows if r["auprc_profile_correlation"] is not None]
    out = {
        "condition": label,
        "feature_count": len(rows),
        f"reconstruction_loss_on_pca{DIM}_test": reconstruction_loss,
        "activation_correlation_mean": float(np.mean(corr_vals)) if corr_vals else None,
        "activation_correlation_median": float(np.median(corr_vals)) if corr_vals else None,
        "auprc_profile_correlation_mean": float(np.mean(profile_vals)) if profile_vals else None,
        "auprc_profile_correlation_median": float(np.median(profile_vals)) if profile_vals else None,
        "dominant_class_stability_rate": float(np.mean([r["dominant_class_stable"] for r in rows])),
        "dominant_class_margin_pass_rate": float(np.mean([r["dominant_class_margin_pass"] for r in rows])),
        "dominant_class_stability_margin_filtered_rate": (
            float(np.mean([r["dominant_class_stable"] for r in rows if r["dominant_class_margin_pass"]]))
            if any(r["dominant_class_margin_pass"] for r in rows)
            else None
        ),
        "top12_patch_overlap_mean": float(np.mean([r["top12_patch_overlap"] for r in rows])),
        "top12_retained_in_top100_mean": float(np.mean([r["top12_retained_in_top100"] for r in rows])),
        "active_rate_delta_mean": float(np.mean([r["active_rate_delta"] for r in rows])),
        "activation_mean_abs_diff_mean": float(np.mean([r["activation_mean_abs_diff"] for r in rows])),
        "h1_direction_cosine_to_original_mean": float(np.mean([r["h1_direction_cosine_to_original"] for r in rows])),
        "h1_direction_cosine_to_original_median": float(np.median([r["h1_direction_cosine_to_original"] for r in rows])),
    }
    for threshold in ALIVE_COUNT_THRESHOLDS:
        out[f"dead_ge_{threshold}_rate"] = float(np.mean([r[f"dead_ge_{threshold}"] for r in rows]))
        out[f"awakened_ge_{threshold}_rate"] = float(np.mean([r[f"awakened_ge_{threshold}"] for r in rows]))
    return out


def feature_metric_rows(
    condition: str,
    model,
    original_acts: np.ndarray,
    recon_embeddings: np.ndarray,
    labels: np.ndarray,
    class_ids: list[int],
    label_map: dict[int, str],
    feature_ids: list[int],
    feature_metadata_rows: list[dict[str, Any]],
    original_profiles: dict[int, np.ndarray],
    original_dirs: np.ndarray,
    batch_size: int,
    device: torch.device,
) -> list[dict[str, Any]]:
    acts = sae_feature_activations(model, recon_embeddings, feature_ids, batch_size, device)
    current_dirs, _ = sae_feature_directions(model, feature_ids)
    h1_dir_cos = direction_cosine(original_dirs, current_dirs)
    feature_meta_by_id = {row["feature_id"]: row for row in feature_metadata_rows}
    rows: list[dict[str, Any]] = []
    for col, feature_id in enumerate(feature_ids):
        orig = original_acts[:, col]
        recon = acts[:, col]
        orig_profile = original_profiles[feature_id]
        recon_profile = auprc_profile(labels, recon, class_ids)
        orig_dom_idx = int(np.argmax(orig_profile))
        recon_dom_idx = int(np.argmax(recon_profile))
        orig_active_count = int(np.count_nonzero(orig))
        recon_active_count = int(np.count_nonzero(recon))
        original_margin = top_two_margin(orig_profile)
        metadata = feature_meta_by_id[feature_id]
        row = {
            "condition": condition,
            "dim": DIM,
            "feature_id": feature_id,
            "h1_direction_cosine_to_original": float(h1_dir_cos[col]),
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
            "top12_patch_overlap": topk_overlap(orig, recon, 12),
            "top12_retained_in_top100": topk_retained_at_k(orig, recon, 12, 100),
            "h1_preservation_groups": metadata["preservation_groups"],
        }
        for threshold in ALIVE_COUNT_THRESHOLDS:
            alive_before = orig_active_count >= threshold
            alive_after = recon_active_count >= threshold
            row[f"alive_ge_{threshold}_original"] = bool(alive_before)
            row[f"alive_ge_{threshold}_reconstructed"] = bool(alive_after)
            row[f"dead_ge_{threshold}"] = bool(alive_before and not alive_after)
            row[f"awakened_ge_{threshold}"] = bool(not alive_before and alive_after)
        row.update({f"h1_{key}": value for key, value in metadata.items() if key != "feature_id"})
        rows.append(row)
    return rows


def main() -> int:
    global DIM
    parser = argparse.ArgumentParser(description="PCA SAE-on-reconstructions finetune sanity arm.")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--slug", default="pca-reconstruction-finetune")
    parser.add_argument("--dim", type=int, default=DIM)
    parser.add_argument("--stats-mode", choices=["split-local", "train-stats"], default="split-local")
    parser.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--learning-rate", type=float, default=1e-5)
    parser.add_argument("--weight-decay", type=float, default=0.0)
    args = parser.parse_args()
    DIM = args.dim
    if not 1 <= DIM <= MAX_PCA_DIM:
        raise ValueError(f"--dim must be in [1, {MAX_PCA_DIM}]")
    tag = f"pca{DIM}"

    start = time.perf_counter()
    resources: list[dict[str, Any]] = []
    resources.extend(resource_sample(start))

    config = load_config(args.config)
    run_id, run_dir = create_run_dir(config, args.slug)
    created_at = utc_now()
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
    for row in feature_metadata_rows:
        row["preservation_groups"] = ";".join(classify_feature_groups(row))

    shutil.copy2(args.config, run_dir / "config.yaml")
    resolved_config = dict(config)
    resolved_config.update(
        {
            "run_id": run_id,
            "run_dir": run_dir.as_posix(),
            "created_at_utc": created_at,
            "analysis_role": "pca_sae_on_reconstructions_finetune_sanity_arm",
            "stats_mode": args.stats_mode,
            "dim": DIM,
            "max_pca_dim": MAX_PCA_DIM,
            "epochs": args.epochs,
            "batch_size": args.batch_size,
            "learning_rate": args.learning_rate,
            "weight_decay": args.weight_decay,
            "device": args.device,
            "shared_modules": ["common.py", "sae_preservation.py"],
        }
    )
    write_json(run_dir / "resolved_config.json", resolved_config)
    (run_dir / "config_diff_from_parent.patch").write_text(
        f"Finetunes the original SAE on corrected PCA-{DIM} reconstructed train embeddings.\n",
        encoding="utf-8",
    )
    (run_dir / "git_commit.txt").write_text(git["commit"] + "\n", encoding="utf-8")
    (run_dir / "git_status.txt").write_text(git["status"] + "\n", encoding="utf-8")
    (run_dir / "commands.sh").write_text(
        "#!/usr/bin/env bash\n"
        f"python3 interp_under_compress/scripts/run_018_pca48_reconstruction_finetune.py --config {args.config.as_posix()} --slug {args.slug} --dim {DIM} --stats-mode {args.stats_mode} --device {args.device} --epochs {args.epochs} --batch-size {args.batch_size} --learning-rate {args.learning_rate} --weight-decay {args.weight_decay}\n",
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
        file_entry("finetune_script", SCRIPT_DIR / "run_018_pca48_reconstruction_finetune.py", "project_code"),
    ]

    train, _, _ = load_preprocessed_split(cache_root, "train", args.stats_mode)
    test, labels, _ = load_preprocessed_split(cache_root, "test", args.stats_mode)
    resources.extend(resource_sample(start))

    pca = PCA(n_components=MAX_PCA_DIM, svd_solver="randomized", random_state=config.get("seed", 42))
    z_train = pca.fit_transform(train)
    z_test = pca.transform(test)
    train_recon = reconstruct_from_pca(z_train, pca.components_, pca.mean_, DIM)
    test_recon = reconstruct_from_pca(z_test, pca.components_, pca.mean_, DIM)
    del z_train, z_test, train
    resources.extend(resource_sample(start))

    device = torch.device(args.device)
    original_model, sae_metadata = load_sae(sae_dir, device)
    finetune_model, _ = load_sae(sae_dir, device)
    original_dirs, _ = sae_feature_directions(original_model, feature_ids)
    activation_batch_size = int(config["sae_preservation"].get("activation_batch_size", 1024))
    original_acts = sae_feature_activations(original_model, test, feature_ids, activation_batch_size, device)
    original_profiles = {
        feature_id: auprc_profile(labels, original_acts[:, col], class_ids)
        for col, feature_id in enumerate(feature_ids)
    }
    resources.extend(resource_sample(start))

    baseline_loss = eval_reconstruction_loss(original_model, test_recon, activation_batch_size, device)
    baseline_rows = feature_metric_rows(
        condition=f"original_sae_on_pca{DIM}_recon",
        model=original_model,
        original_acts=original_acts,
        recon_embeddings=test_recon,
        labels=labels,
        class_ids=class_ids,
        label_map=label_map,
        feature_ids=feature_ids,
        feature_metadata_rows=feature_metadata_rows,
        original_profiles=original_profiles,
        original_dirs=original_dirs,
        batch_size=activation_batch_size,
        device=device,
    )

    loader = DataLoader(
        TensorDataset(torch.from_numpy(train_recon)),
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=0,
        pin_memory=device.type == "cuda",
    )
    optimizer = torch.optim.AdamW(finetune_model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay)
    finetune_model.train()
    train_log_rows: list[dict[str, Any]] = []
    for epoch in range(1, args.epochs + 1):
        running_loss = 0.0
        samples = 0
        epoch_start = time.perf_counter()
        for (batch_cpu,) in loader:
            batch = batch_cpu.to(device=device, dtype=torch.float32, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            reconstructed, _ = finetune_model(batch)
            loss = F.mse_loss(reconstructed, batch)
            loss.backward()
            optimizer.step()
            running_loss += float(loss.item()) * batch.shape[0]
            samples += batch.shape[0]
        train_log_rows.append(
            {
                "epoch": epoch,
                "train_reconstruction_loss": running_loss / max(1, samples),
                "samples": samples,
                "epoch_wall_time_sec": round(time.perf_counter() - epoch_start, 3),
            }
        )
        resources.extend(resource_sample(start))

    finetune_loss = eval_reconstruction_loss(finetune_model, test_recon, activation_batch_size, device)
    finetune_rows = feature_metric_rows(
        condition=f"finetuned_sae_on_pca{DIM}_recon",
        model=finetune_model,
        original_acts=original_acts,
        recon_embeddings=test_recon,
        labels=labels,
        class_ids=class_ids,
        label_map=label_map,
        feature_ids=feature_ids,
        feature_metadata_rows=feature_metadata_rows,
        original_profiles=original_profiles,
        original_dirs=original_dirs,
        batch_size=activation_batch_size,
        device=device,
    )
    resources.extend(resource_sample(start))

    summary_rows = [
        summarize_rows(f"original_sae_on_pca{DIM}_recon", baseline_rows, baseline_loss),
        summarize_rows(f"finetuned_sae_on_pca{DIM}_recon", finetune_rows, finetune_loss),
    ]
    feature_rows = baseline_rows + finetune_rows

    finetuned_model_dir = run_dir / "model"
    finetuned_model_dir.mkdir(parents=True, exist_ok=True)
    (finetuned_model_dir / ".gitignore").write_text("model.pt\n", encoding="utf-8")
    torch.save(finetune_model.state_dict(), finetuned_model_dir / "model.pt")
    finetune_metadata = {
        "model_name": f"pca{DIM}_reconstruction_finetuned_sae",
        "base_model_dir": sae_dir.as_posix(),
        "dataset_type": "spider",
        "dataset_split": f"train_reconstructed_pca{DIM}",
        "hyperparameters": sae_metadata["hyperparameters"],
        "finetune": {
            "dim": DIM,
            "epochs": args.epochs,
            "batch_size": args.batch_size,
            "learning_rate": args.learning_rate,
            "weight_decay": args.weight_decay,
            "target": f"PCA-{DIM} reconstructed {args.stats_mode} train embeddings",
        },
        "final_metrics": {
            f"baseline_reconstruction_loss_on_pca{DIM}_test": baseline_loss,
            f"finetuned_reconstruction_loss_on_pca{DIM}_test": finetune_loss,
            "train_log": train_log_rows,
        },
    }
    write_json(finetuned_model_dir / "metadata.json", finetune_metadata)

    write_csv(run_dir / f"tables/pca{DIM}_finetune_feature_metrics.csv", feature_rows)
    write_csv(run_dir / f"tables/pca{DIM}_finetune_summary.csv", summary_rows)
    write_csv(run_dir / f"tables/pca{DIM}_finetune_train_log.csv", train_log_rows)
    write_csv(run_dir / "inputs/h1_feature_subset.csv", feature_metadata_rows)
    write_json(
        run_dir / f"compression/pca{DIM}_summary.json",
        {
            "fit_split": "train",
            "max_pca_dim": MAX_PCA_DIM,
            "audited_dim": DIM,
            "svd_solver": "randomized",
            "random_state": config.get("seed", 42),
            "stats_mode": args.stats_mode,
            "explained_variance_ratio_at_48": float(np.sum(pca.explained_variance_ratio_[:DIM])),
            "train_reconstructed_shape": list(train_recon.shape),
            "test_reconstructed_shape": list(test_recon.shape),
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
        file_entry("feature_metrics", run_dir / f"tables/pca{DIM}_finetune_feature_metrics.csv", "feature_table"),
        file_entry("summary", run_dir / f"tables/pca{DIM}_finetune_summary.csv", "summary_table"),
        file_entry("train_log", run_dir / f"tables/pca{DIM}_finetune_train_log.csv", "training_log"),
        file_entry("pca_summary", run_dir / f"compression/pca{DIM}_summary.json", "metric"),
        file_entry("finetuned_model", finetuned_model_dir / "model.pt", "model_checkpoint", hash_file=False),
        file_entry("finetuned_model_metadata", finetuned_model_dir / "metadata.json", "model_metadata"),
        file_entry("h1_feature_subset", run_dir / "inputs/h1_feature_subset.csv", "input_table"),
        file_entry("input_manifest", run_dir / "inputs/input_manifest.json", "manifest"),
        file_entry("resource_usage", run_dir / "resource_usage.csv", "resource_log"),
        file_entry("resource_summary", run_dir / "resource_summary.json", "resource_summary"),
        file_entry("stdout", run_dir / "stdout.log", "log"),
        file_entry("stderr", run_dir / "stderr.log", "log"),
    ]
    manifest_metrics = {
        "dim": DIM,
        "summary_rows": summary_rows,
        "train_log": train_log_rows,
        "sae_activation": sae_metadata["hyperparameters"].get("activation"),
        "sae_topk_k": sae_metadata["hyperparameters"].get("topk_k"),
    }
    manifest = {
        "run_id": run_id,
        "run_name": f"PCA-{DIM} reconstruction finetune sanity arm",
        "created_at_utc": created_at,
        "git_commit": git["commit"],
        "git_branch": git["branch"],
        "analysis_role": "pca_sae_on_reconstructions_finetune_sanity_arm",
        "config_path": (run_dir / "config.yaml").as_posix(),
        "resolved_config_path": (run_dir / "resolved_config.json").as_posix(),
        "inputs": input_entries,
        "artifacts": artifacts,
        "metrics": manifest_metrics,
        "resources": resource_summary,
        "rationale": {
            "run": f"Separate compression information loss from SAE manifold/distribution shift at PCA-{DIM}.",
            "initialization": "Start from the original pathologist-anchor SAE so feature indices remain approximately aligned.",
            "identity_guardrail": "Report H1 direction cosine to original after finetuning.",
        },
        "promoted_outputs": [artifact["path"] for artifact in artifacts],
    }
    write_json(run_dir / "manifest.json", manifest)

    report_lines = [
        f"# PCA-{DIM} SAE-on-Reconstructions Finetune Sanity Arm",
        "",
        f"Run ID: `{run_id}`",
        "",
        "| Condition | Act. corr. | Top-12 overlap | Retained@100 | AUPRC stability | Dom. stable | Dir. cosine | Recon loss |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in summary_rows:
        report_lines.append(
            f"| {row['condition']} | {row['activation_correlation_mean']:.3f} | "
            f"{row['top12_patch_overlap_mean']:.3f} | {row['top12_retained_in_top100_mean']:.3f} | "
            f"{row['auprc_profile_correlation_mean']:.3f} | {row['dominant_class_stability_rate']:.3f} | "
            f"{row['h1_direction_cosine_to_original_mean']:.3f} | {row[f'reconstruction_loss_on_pca{DIM}_test']:.6f} |"
        )
    report_lines.extend(
        [
            "",
            "## Interpretation",
            "",
            "If finetuning improves H1 preservation while keeping H1 directions close to the original, distribution shift onto the PCA manifold is implicated.",
            f"If finetuning fails to improve metrics, the PCA-{DIM} gap is more consistent with information loss or unrecoverable evidence displacement.",
            "If finetuning improves metrics only by rotating H1 directions substantially, feature identity is no longer cleanly preserved.",
            "",
        ]
    )
    (run_dir / "FINETUNE_REPORT.md").write_text("\n".join(report_lines), encoding="utf-8")
    artifacts.append(file_entry("finetune_report", run_dir / "FINETUNE_REPORT.md", "report"))
    manifest["artifacts"] = artifacts
    manifest["promoted_outputs"] = [artifact["path"] for artifact in artifacts]
    write_json(run_dir / "manifest.json", manifest)

    run_log = f"""# Run Log

## Run Metadata

- Run name: PCA-{DIM} reconstruction finetune sanity arm
- Run ID: {run_id}
- Date started: {created_at}
- Date finished: {utc_now()}
- Wall-clock time: {wall_time} sec
- Git commit: {git["commit"]}
- Git branch: {git["branch"]}
- Git status clean?: {"no" if git["status"] else "yes"}
- Config file: {args.config.as_posix()}
- Stats mode: {args.stats_mode}
- Analysis role: PCA-{DIM} SAE-on-reconstructions finetune sanity arm
- Device: {args.device}
- Operator: Codex

## Scientific Purpose

Test whether H1 preservation gaps at PCA-{DIM} are due to compression information
loss or due to querying the original SAE on reconstructed embeddings from a
shifted PCA manifold.

## Outputs

- `tables/pca{DIM}_finetune_feature_metrics.csv`
- `tables/pca{DIM}_finetune_summary.csv`
- `tables/pca{DIM}_finetune_train_log.csv`
- `model/model.pt`
- `FINETUNE_REPORT.md`

## Resource Usage

- Telemetry file: `resource_usage.csv`
- Summary file: `resource_summary.json`
- Wall-clock time: {wall_time} sec
- Peak RSS memory: {resource_summary["rss_bytes_peak"]}
- Peak GPU VRAM: {resource_summary["gpu_mem_used_bytes_peak"]}

## Decision

- Keep: yes
- Rerun: consider longer/smaller-LR finetune if identity drift is large
- Promote to paper: discuss after interpreting direction-drift guardrail
"""
    (run_dir / "run_log.md").write_text(run_log, encoding="utf-8")
    (run_dir / "rationale.md").write_text(
        "# Run 18 Rationale\n\n"
        "The current metric stack cannot alone distinguish information loss from SAE distribution shift. "
        f"This run initializes from the original H1 SAE, finetunes briefly on corrected PCA-{DIM} reconstructed train embeddings, "
        "and evaluates whether preservation improves while H1 feature directions stay aligned.\n",
        encoding="utf-8",
    )
    (run_dir / "README.md").write_text(f"# {run_id}\n\nPCA-{DIM} reconstruction finetune sanity arm.\n", encoding="utf-8")

    print(run_dir.as_posix())
    print(json.dumps(manifest_metrics, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

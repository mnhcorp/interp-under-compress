#!/usr/bin/env python3
"""Derive reproducible S3 receipt tables from corrected matched-Z artifacts."""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from common import (  # noqa: E402
    DEFAULT_CONFIG, REPO_ROOT, create_run_dir, environment_payload, file_entry,
    git_info, load_config, resource_sample, summarize_resources, utc_now,
    write_csv, write_json,
)

PCA_RUN = REPO_ROOT / "interp_under_compress/runs/20260710-214744_corrected-trainstats-matched-z-full-pca-grid"
GRP_RUN = REPO_ROOT / "interp_under_compress/runs/20260712-150104_grp-matched-z-multiseed-synthesis"
UMAP_RUN = REPO_ROOT / "interp_under_compress/runs/20260712-150105_umap-matched-z-multiseed-synthesis"
UMAP_SEEDS = [
    REPO_ROOT / f"interp_under_compress/runs/20260712-145044_umap-matched-z-full-s{seed}"
    for seed in (42, 43, 44)
]
SUPPLEMENT_DIR = REPO_ROOT / "interp_under_compress/paper/mi4medfm_2026_lncs/supplementary"
TEST_PATCHES = 13_193


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def first_crossing(rows: list[dict[str, Any]], field: str, threshold: float) -> int | None:
    for row in sorted(rows, key=lambda row: int(row["dim"])):
        value = row.get(field)
        if value not in (None, "") and float(value) >= threshold:
            return int(row["dim"])
    return None


def normalise(row: dict[str, str]) -> dict[str, Any]:
    out: dict[str, Any] = {"dim": int(row["dim"])}
    for key, value in row.items():
        if key == "dim":
            continue
        try:
            out[key] = float(value)
        except (TypeError, ValueError):
            out[key] = value
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--slug", default="s3-receipts")
    parser.add_argument("--pca-run-dir", type=Path, required=True)
    parser.add_argument("--grp-run-dir", type=Path, required=True)
    parser.add_argument("--umap-run-dir", type=Path, required=True)
    parser.add_argument("--umap-seed-run-dirs", type=Path, nargs="+", required=True)
    parser.add_argument("--publish-tables-dir", type=Path)
    parser.add_argument("--test-patches", type=int, default=13_193)
    args = parser.parse_args()
    started = time.perf_counter()
    samples = resource_sample(started)
    config = load_config(args.config)
    run_id, run_dir = create_run_dir(config, args.slug)
    git = git_info()
    if args.publish_tables_dir:
        args.publish_tables_dir.mkdir(parents=True, exist_ok=True)

    pca_auc = [normalise(row) for row in read_csv(args.pca_run_dir / "auc_recovery/matched_z_auc_recovery_metrics.csv") if row["projector"] == "pca"]
    pca_summary = [normalise(row) for row in read_csv(args.pca_run_dir / "tables/h1_sae_preservation_summary.csv")]

    strict_rows = []
    for evidence in (0.25, 1 / 3, 0.50, 2 / 3):
        for auc in (0.95, 0.97, 0.99, 0.999):
            strict_rows.append({
                "evidence_metric": "strict_top12_overlap",
                "evidence_threshold": evidence,
                "auc_threshold": auc,
                "auc_first_dim": first_crossing(pca_auc, "auc_recovery_ratio", auc),
                "evidence_first_dim": first_crossing(pca_summary, "top12_patch_overlap_mean", evidence),
            })
    retained_rows = []
    for evidence in (0.50, 0.75, 0.90, 0.95):
        for auc in (0.95, 0.97, 0.99, 0.999):
            retained_rows.append({
                "evidence_metric": "top12_retained_at_100",
                "evidence_threshold": evidence,
                "auc_threshold": auc,
                "auc_first_dim": first_crossing(pca_auc, "auc_recovery_ratio", auc),
                "evidence_first_dim": first_crossing(pca_summary, "top12_retained_in_top100_mean", evidence),
            })

    pca_thresholds = [
        ("AUC recovery", pca_auc, "auc_recovery_ratio", 0.99),
        ("SAE activation correlation", pca_summary, "activation_correlation_mean", 0.90),
        ("Top-12 overlap", pca_summary, "top12_patch_overlap_mean", 0.50),
        ("Top-12 retained@100", pca_summary, "top12_retained_in_top100_mean", 0.90),
        ("AUPRC profile stability", pca_summary, "auprc_profile_correlation_mean", 0.99),
        ("Dominant-class stability", pca_summary, "dominant_class_stability_rate", 0.90),
    ]
    crossing_rows = [{
        "method": "PCA", "metric": label, "threshold": threshold,
        "first_dim_mean": first_crossing(rows, field, threshold),
        "first_dim_min": first_crossing(rows, field, threshold),
        "first_dim_max": first_crossing(rows, field, threshold),
        "seed_count": 1, "reached": first_crossing(rows, field, threshold) is not None,
    } for label, rows, field, threshold in pca_thresholds]
    labels = {
        "auc_recovery_ratio": "AUC recovery",
        "activation_correlation_mean": "SAE activation correlation",
        "top12_patch_overlap_mean": "Top-12 overlap",
        "top12_retained_in_top100_mean": "Top-12 retained@100",
        "auprc_profile_correlation_mean": "AUPRC profile stability",
        "dominant_class_stability_rate": "Dominant-class stability",
    }
    for method, run in (("GRP", args.grp_run_dir), ("UMAP-AE", args.umap_run_dir)):
        for row in read_csv(run / "tables/threshold_summary.csv"):
            crossing_rows.append({
                "method": method,
                "metric": labels[row["metric"]],
                "threshold": float(row["threshold"]),
                "first_dim_mean": float(row["first_dim_mean"]) if row["first_dim_mean"] else None,
                "first_dim_min": int(row["first_dim_min"]) if row["first_dim_min"] else None,
                "first_dim_max": int(row["first_dim_max"]) if row["first_dim_max"] else None,
                "seed_count": int(row["seed_count"]),
                "reached": int(row["reached_count"]) > 0,
            })

    identity = next(row for row in pca_summary if row["dim"] == 1024)
    identity_rows = [
        {"check": "Test patches", "value": args.test_patches, "definition": "SPIDER-colorectal corrected test split"},
        {"check": "Expected random strict top-12 overlap", "value": 12 / args.test_patches, "definition": "expected fraction of an original 12-patch set retained in an independent random 12-patch set"},
        {"check": "Expected random retained@100", "value": 100 / args.test_patches, "definition": "expected fraction of an original 12-patch set appearing in an independent random 100-patch set"},
        {"check": "PCA-1024 strict top-12 overlap", "value": identity["top12_patch_overlap_mean"], "definition": "identity/no-compression check"},
        {"check": "PCA-1024 retained@100", "value": identity["top12_retained_in_top100_mean"], "definition": "identity/no-compression check"},
        {"check": "PCA-1024 activation correlation", "value": identity["activation_correlation_mean"], "definition": "identity/no-compression check"},
    ]

    histories: dict[int, dict[int, dict[str, float]]] = {}
    for parent in args.umap_seed_run_dirs:
        seed = int(json.loads((parent / "resolved_config.json").read_text())["random_state"])
        rows = read_csv(parent / "tables/training_history.csv")
        last: dict[int, dict[str, float]] = {}
        for row in rows:
            dim = int(row["dim"])
            if dim in (2, 47, 512, 1024):
                last[dim] = {key: float(row[key]) for key in ("loss_total", "loss_reconstruction_mse", "loss_reconstruction_cosine", "loss_umap_positive", "loss_umap_negative")}
        histories[seed] = last
    umap_rows = []
    for dim in (2, 47, 512, 1024):
        values = [history[dim] for history in histories.values()]
        out: dict[str, Any] = {"dim": dim, "seed_count": len(values), "epoch": 20}
        for field in values[0]:
            out[f"{field}_mean"] = float(np.mean([value[field] for value in values]))
            out[f"{field}_min"] = float(np.min([value[field] for value in values]))
            out[f"{field}_max"] = float(np.max([value[field] for value in values]))
        umap_rows.append(out)

    outputs = {
        "s3_threshold_sensitivity_strict.csv": strict_rows,
        "s3_threshold_sensitivity_retained100.csv": retained_rows,
        "s3_all_method_threshold_crossings.csv": crossing_rows,
        "s3_identity_and_random_baselines.csv": identity_rows,
        "s3_umap_final_epoch_objectives.csv": umap_rows,
    }
    artifacts = []
    for name, rows in outputs.items():
        local = run_dir / "tables" / name
        write_csv(local, rows)
        artifacts.append(file_entry(name, local, "derived_result_table"))
        if args.publish_tables_dir:
            published = args.publish_tables_dir / name
            write_csv(published, rows)
            artifacts.append(file_entry(f"published_{name}", published, "supplement_table"))

    inputs = [
        file_entry("pca_auc", args.pca_run_dir / "auc_recovery/matched_z_auc_recovery_metrics.csv", "parent_result_table"),
        file_entry("pca_summary", args.pca_run_dir / "tables/h1_sae_preservation_summary.csv", "parent_result_table"),
        file_entry("grp_thresholds", args.grp_run_dir / "tables/threshold_summary.csv", "parent_result_table"),
        file_entry("umap_thresholds", args.umap_run_dir / "tables/threshold_summary.csv", "parent_result_table"),
        *[file_entry(f"umap_history_{parent.name}", parent / "tables/training_history.csv", "parent_training_log") for parent in args.umap_seed_run_dirs],
        file_entry("script", Path(__file__), "project_code"),
    ]
    write_json(run_dir / "inputs/input_manifest.json", inputs)
    write_json(run_dir / "environment.json", environment_payload())
    samples.extend(resource_sample(started))
    resources = summarize_resources(samples, round(time.perf_counter() - started, 3))
    write_csv(run_dir / "resource_usage.csv", samples)
    write_json(run_dir / "resource_summary.json", resources)
    write_json(run_dir / "resolved_config.json", {**config, "run_id": run_id, "run_dir": str(run_dir), "created_at_utc": utc_now(), "analysis_role": "s3_receipt_derivation", "stats_mode": "train-stats", "matched_z": True})
    write_json(run_dir / "manifest.json", {"run_id": run_id, "git_commit": git["commit"], "git_branch": git["branch"], "analysis_role": "s3_receipt_derivation", "inputs": inputs, "artifacts": artifacts, "resources": resources, "rationale": {"run": "Derive Supplement S3 tables solely from corrected matched-Z outputs.", "no_new_model_runs": True}})
    (run_dir / "commands.sh").write_text(f"#!/usr/bin/env bash\npython3 interp_under_compress/scripts/run_025_s3_receipts.py --config {args.config} --slug {args.slug}\n")
    (run_dir / "README.md").write_text(f"# {run_id}\n\nDeterministic S3 receipt tables from existing corrected artifacts.\n")
    (run_dir / "stdout.log").write_text("Run completed successfully.\n")
    (run_dir / "stderr.log").write_text("")
    print(run_dir)

if __name__ == "__main__":
    main()

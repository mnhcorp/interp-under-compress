#!/usr/bin/env python3
"""Aggregate corrected matched-coordinate compressor runs across random seeds."""

from __future__ import annotations

import argparse
import csv
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from common import (
    DEFAULT_CONFIG,
    REPO_ROOT,
    create_run_dir,
    environment_payload,
    file_entry,
    git_info,
    load_config,
    resource_sample,
    summarize_resources,
    utc_now,
    write_csv,
    write_json,
)

METRICS = [
    "auc_recovery_ratio",
    "reconstruction_cosine",
    "reconstruction_mse",
    "activation_correlation_mean",
    "top12_patch_overlap_mean",
    "top12_retained_in_top100_mean",
    "auprc_profile_correlation_mean",
    "dominant_class_stability_rate",
    "dominant_class_stability_margin_filtered_rate",
    "dead_ge_50_rate",
    "awakened_ge_50_rate",
]
THRESHOLDS = [
    ("auc_recovery_ratio", 0.99),
    ("activation_correlation_mean", 0.90),
    ("top12_patch_overlap_mean", 0.50),
    ("top12_retained_in_top100_mean", 0.90),
    ("auprc_profile_correlation_mean", 0.99),
    ("dominant_class_stability_rate", 0.90),
]


def read_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def as_float(value: str | None) -> float | None:
    if value in (None, ""):
        return None
    return float(value)


def first_dim(rows: list[dict[str, Any]], metric: str, threshold: float) -> int | None:
    for row in sorted(rows, key=lambda r: int(r["dim"])):
        value = row.get(metric)
        if value is not None and float(value) >= threshold:
            return int(row["dim"])
    return None


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--slug", required=True)
    parser.add_argument("--method", choices=["grp", "umap_ae"], required=True)
    parser.add_argument("--parent-run-dirs", type=Path, nargs="+", required=True)
    args = parser.parse_args()

    start = time.perf_counter()
    resources = resource_sample(start)
    config = load_config(args.config)
    run_id, run_dir = create_run_dir(config, args.slug)
    git = git_info()
    parents = [path.resolve() for path in args.parent_run_dirs]
    table_name = "grp_auc_vs_sae_preservation.csv" if args.method == "grp" else "parametric_umap_ae_auc_vs_sae_preservation.csv"

    seed_rows: list[dict[str, Any]] = []
    per_seed: dict[int, list[dict[str, Any]]] = {}
    for parent in parents:
        config_path = parent / "resolved_config.json"
        resolved = __import__("json").loads(config_path.read_text())
        if not resolved.get("matched_z") or resolved.get("stats_mode") != "train-stats":
            raise RuntimeError(f"Parent is not a corrected matched-Z run: {parent}")
        seed = int(resolved["random_state"])
        rows: list[dict[str, Any]] = []
        for raw in read_rows(parent / "tables" / table_name):
            out: dict[str, Any] = {"seed": seed, "dim": int(raw["dim"]), "parent_run_id": parent.name}
            for metric in METRICS:
                out[metric] = as_float(raw.get(metric))
            rows.append(out)
            seed_rows.append(out)
        per_seed[seed] = rows

    aggregate: list[dict[str, Any]] = []
    for dim in sorted({row["dim"] for row in seed_rows}):
        rows = [row for row in seed_rows if row["dim"] == dim]
        out: dict[str, Any] = {"dim": dim, "seed_count": len(rows)}
        for metric in METRICS:
            values = np.asarray([row[metric] for row in rows if row[metric] is not None], dtype=np.float64)
            out[f"{metric}_mean"] = float(np.mean(values)) if values.size else None
            out[f"{metric}_std"] = float(np.std(values, ddof=1)) if values.size > 1 else (0.0 if values.size else None)
            out[f"{metric}_min"] = float(np.min(values)) if values.size else None
            out[f"{metric}_max"] = float(np.max(values)) if values.size else None
        aggregate.append(out)

    threshold_rows = []
    for metric, threshold in THRESHOLDS:
        values = [first_dim(rows, metric, threshold) for rows in per_seed.values()]
        reached = [value for value in values if value is not None]
        threshold_rows.append({
            "metric": metric,
            "threshold": threshold,
            "seed_count": len(values),
            "reached_count": len(reached),
            "first_dim_mean": float(np.mean(reached)) if reached else None,
            "first_dim_std": float(np.std(reached, ddof=1)) if len(reached) > 1 else (0.0 if reached else None),
            "first_dim_min": min(reached) if reached else None,
            "first_dim_max": max(reached) if reached else None,
        })

    write_csv(run_dir / "tables/by_seed.csv", seed_rows)
    write_csv(run_dir / "tables/multiseed_aggregate.csv", aggregate)
    write_csv(run_dir / "tables/threshold_summary.csv", threshold_rows)
    write_json(run_dir / "resolved_config.json", {
        **config,
        "run_id": run_id,
        "run_dir": run_dir.as_posix(),
        "created_at_utc": utc_now(),
        "analysis_role": "corrected_matched_z_multiseed_synthesis",
        "method": args.method,
        "parent_run_dirs": [p.as_posix() for p in parents],
        "seeds": sorted(per_seed),
        "matched_z": True,
        "stats_mode": "train-stats",
    })
    write_json(run_dir / "inputs/input_manifest.json", [
        file_entry(f"parent_{parent.name}", parent / "tables" / table_name, "parent_result_table")
        for parent in parents
    ])
    resources.extend(resource_sample(start))
    summary = summarize_resources(resources, round(time.perf_counter() - start, 3))
    write_csv(run_dir / "resource_usage.csv", resources)
    write_json(run_dir / "resource_summary.json", summary)
    write_json(run_dir / "manifest.json", {
        "run_id": run_id,
        "git_commit": git["commit"],
        "method": args.method,
        "matched_z": True,
        "stats_mode": "train-stats",
        "parent_run_ids": [parent.name for parent in parents],
        "artifacts": [
            file_entry("by_seed", run_dir / "tables/by_seed.csv", "result_table"),
            file_entry("aggregate", run_dir / "tables/multiseed_aggregate.csv", "result_table"),
            file_entry("threshold_summary", run_dir / "tables/threshold_summary.csv", "result_table"),
        ],
        "resources": summary,
    })
    (run_dir / "commands.sh").write_text(
        "#!/usr/bin/env bash\npython3 interp_under_compress/scripts/run_023_matched_multiseed_synthesis.py "
        f"--config {args.config.as_posix()} --slug {args.slug} --method {args.method} --parent-run-dirs "
        + " ".join(parent.as_posix() for parent in parents) + "\n",
        encoding="utf-8",
    )
    (run_dir / "stdout.log").write_text("Run completed successfully.\n", encoding="utf-8")
    (run_dir / "stderr.log").write_text("", encoding="utf-8")
    (run_dir / "README.md").write_text(f"# {run_id}\n\nCorrected matched-Z {args.method} multiseed synthesis.\n", encoding="utf-8")
    print(run_dir)

if __name__ == "__main__":
    main()

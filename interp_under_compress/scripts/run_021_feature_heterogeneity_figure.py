#!/usr/bin/env python3
"""Render a corrected matched-PCA supplementary heterogeneity figure."""

from __future__ import annotations

import argparse
import csv
import json
import shutil
import sys
import time
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np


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
    resource_sample,
    summarize_resources,
    utc_now,
    write_csv,
    write_json,
)


DEFAULT_PCA_RUN = REPO_ROOT / "interp_under_compress/runs/20260710-214744_corrected-trainstats-matched-z-full-pca-grid"
PAPER_FIGURE = REPO_ROOT / "interp_under_compress/paper/mi4medfm_2026_lncs/supplementary/figures/figure_s3_feature_heterogeneity.pdf"
FIGURE_NAME = "figure_s3_feature_heterogeneity.pdf"
THRESHOLDS = {
    "activation_correlation": 0.90,
    "top12_patch_overlap": 0.50,
    "top12_retained_in_top100": 0.90,
    "auprc_profile_correlation": 0.99,
}
REFERENCE_DIM = 47
CENSORED_DIM = 1024


def read_csv_rows(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def to_float(value: str | None) -> float | None:
    if value is None or value == "":
        return None
    return float(value)


def group_label(row: dict[str, str]) -> str:
    groups = set(str(row.get("h1_preservation_groups", "")).split(";"))
    classes = set(str(row.get("h1_classifications", "")).split(";"))
    if "histoscope_mono" in groups or "monosemantic" in classes or "nearly-mono" in classes:
        return "mono"
    if "histoscope_poly" in groups or "polysemantic" in classes:
        return "poly"
    return "Other"


def summarize(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out = []
    for label in ["mono", "poly"]:
        group_rows = [row for row in rows if row["group"] == label]
        recovery = np.asarray([row["composite_recovery_dim"] for row in group_rows], dtype=float)
        source = np.asarray([row["h1_source_auprc_mean"] for row in group_rows], dtype=float)
        out.append(
            {
                "group": label,
                "feature_count": len(group_rows),
                "composite_recovery_dim_median": float(np.median(recovery)),
                "composite_recovery_dim_mean": float(np.mean(recovery)),
                "source_auprc_mean": float(np.mean(source)),
                "source_auprc_median": float(np.median(source)),
                "recover_by_pca47_count": int(np.sum(recovery <= REFERENCE_DIM)),
                "recover_by_pca47_rate": float(np.mean(recovery <= REFERENCE_DIM)),
                "recover_by_pca128_count": int(np.sum(recovery <= 128)),
                "recover_by_pca128_rate": float(np.mean(recovery <= 128)),
            }
        )
    return out


def make_figure(rows: list[dict[str, Any]], output: Path) -> None:
    colors = {"mono": "#0072B2", "poly": "#D55E00"}
    bins = [0, 16, 32, 48, 64, 96, 128, 192, 256, 384, 512, 1024]
    hist_tick_values = [16, 32, 64, 128, 512, 1024]
    recovery_tick_values = [16, 32, 48, 64, 128, 192, 512, 1024]
    fig, axes = plt.subplots(1, 2, figsize=(10.8, 4.0), constrained_layout=True)

    ax = axes[0]
    for label in ["mono", "poly"]:
        vals = [row["composite_recovery_dim"] for row in rows if row["group"] == label]
        ax.hist(
            vals,
            bins=bins,
            histtype="stepfilled",
            alpha=0.38,
            color=colors[label],
            edgecolor=colors[label],
            linewidth=1.5,
            label=f"source {label}",
        )
        ax.axvline(np.median(vals), color=colors[label], linewidth=1.8, linestyle="--")
    ax.axvline(REFERENCE_DIM, color="#333333", linewidth=1.2, linestyle=":", label="PCA-47")
    ax.set_xscale("symlog", linthresh=16, base=2)
    ax.set_xticks(hist_tick_values)
    ax.set_xticklabels([str(v) for v in hist_tick_values])
    ax.set_xlabel("Composite recovery dimension")
    ax.set_ylabel("Feature count", fontsize=12)
    ax.tick_params(axis="y", labelsize=12)
    ax.set_title("A. Recovery varies by feature")
    ax.legend(frameon=False, fontsize=8)

    ax = axes[1]
    for label in ["mono", "poly"]:
        group_rows = [row for row in rows if row["group"] == label]
        ax.scatter(
            [row["h1_source_auprc_mean"] for row in group_rows],
            [row["composite_recovery_dim"] for row in group_rows],
            s=28,
            alpha=0.78,
            color=colors[label],
            edgecolor="white",
            linewidth=0.35,
            label=f"source {label}",
        )
    ax.axhline(REFERENCE_DIM, color="#333333", linewidth=1.2, linestyle=":")
    ax.set_yscale("symlog", linthresh=16, base=2)
    ax.set_yticks(recovery_tick_values)
    ax.set_yticklabels([str(v) for v in recovery_tick_values])
    ax.set_xlabel("Source-study AUPRC")
    ax.set_ylabel("Composite recovery dimension", fontsize=12)
    ax.tick_params(axis="y", labelsize=12)
    ax.set_title("B. Source selectivity and recovery dimension")
    ax.grid(axis="y", alpha=0.18)

    for axis in axes:
        axis.spines["top"].set_visible(False)
        axis.spines["right"].set_visible(False)

    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, bbox_inches="tight")
    plt.close(fig)


def main() -> int:
    parser = argparse.ArgumentParser(description="Run 21 feature heterogeneity figure.")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--slug", default="feature-heterogeneity-figure")
    parser.add_argument("--pca-run-dir", type=Path, default=DEFAULT_PCA_RUN)
    parser.add_argument("--paper-figure", type=Path, default=PAPER_FIGURE)
    args = parser.parse_args()

    start = time.perf_counter()
    resources: list[dict[str, Any]] = []
    resources.extend(resource_sample(start))
    config = load_config(args.config)
    run_id, run_dir = create_run_dir(config, args.slug)
    created_at = utc_now()
    git = git_info()

    shutil.copy2(args.config, run_dir / "config.yaml")
    feature_table = args.pca_run_dir / "sae_preservation/h1_feature_preservation.csv"
    raw_rows = read_csv_rows(feature_table)
    by_feature: dict[int, list[dict[str, str]]] = {}
    for raw in raw_rows:
        by_feature.setdefault(int(raw["feature_id"]), []).append(raw)
    rows: list[dict[str, Any]] = []
    for feature_id, feature_rows in sorted(by_feature.items()):
        feature_rows = sorted(feature_rows, key=lambda row: int(row["dim"]))
        first = feature_rows[0]
        source_auprc = to_float(first.get("h1_source_auprc_mean"))
        first_crossings = []
        for metric, threshold in THRESHOLDS.items():
            crossed = next(
                (int(row["dim"]) for row in feature_rows
                 if to_float(row.get(metric)) is not None and float(row[metric]) >= threshold),
                None,
            )
            first_crossings.append(crossed)
        recovery_dim = max((dim if dim is not None else CENSORED_DIM) for dim in first_crossings)
        if source_auprc is None:
            continue
        rows.append(
            {
                "feature_id": feature_id,
                "group": group_label(first),
                "h1_source_auprc_mean": source_auprc,
                "composite_recovery_dim": recovery_dim,
                "composite_recovery_reached": all(dim is not None for dim in first_crossings),
            }
        )

    figure_path = run_dir / "figures" / FIGURE_NAME
    make_figure(rows, figure_path)
    args.paper_figure.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(figure_path, args.paper_figure)
    summary_rows = summarize(rows)
    write_csv(run_dir / "tables/feature_heterogeneity_summary.csv", summary_rows)
    write_json(run_dir / "environment.json", environment_payload())
    resources.extend(resource_sample(start))
    wall_time = round(time.perf_counter() - start, 3)
    resource_summary = summarize_resources(resources, wall_time)
    write_csv(run_dir / "resource_usage.csv", resources)
    write_json(run_dir / "resource_summary.json", resource_summary)

    resolved_config = dict(config)
    resolved_config.update(
        {
            "run_id": run_id,
            "run_dir": run_dir.as_posix(),
            "created_at_utc": created_at,
            "analysis_role": "paper_feature_heterogeneity_figure",
            "parent_run_id": args.pca_run_dir.name,
            "paper_figure": args.paper_figure.as_posix(),
        }
    )
    write_json(run_dir / "resolved_config.json", resolved_config)
    input_entries = [
        file_entry("config", args.config, "config"),
        file_entry("pca_feature_table", feature_table, "parent_feature_table"),
        file_entry("pca_manifest", args.pca_run_dir / "manifest.json", "parent_manifest"),
        file_entry("analysis_script", SCRIPT_DIR / "run_021_feature_heterogeneity_figure.py", "project_code"),
    ]
    write_json(run_dir / "inputs/input_manifest.json", input_entries)
    artifacts = [
        file_entry("feature_heterogeneity_figure", figure_path, "paper_figure"),
        file_entry("paper_feature_copy", args.paper_figure, "paper_figure"),
        file_entry("feature_heterogeneity_summary", run_dir / "tables/feature_heterogeneity_summary.csv", "summary_table"),
        file_entry("resource_usage", run_dir / "resource_usage.csv", "resource_log"),
        file_entry("resource_summary", run_dir / "resource_summary.json", "resource_summary"),
    ]
    write_json(
        run_dir / "manifest.json",
        {
            "run_id": run_id,
            "run_name": "Run 21 feature heterogeneity figure",
            "created_at_utc": created_at,
            "git_commit": git["commit"],
            "git_branch": git["branch"],
            "analysis_role": "paper_feature_heterogeneity_figure",
            "parent_run_ids": [args.pca_run_dir.name],
            "inputs": input_entries,
            "artifacts": artifacts,
            "metrics": {"summary": summary_rows},
            "resources": resource_summary,
            "rationale": {
                "run": "Render corrected matched-PCA feature-level recovery heterogeneity for Supplement S3.",
                "grouping": "Use original source-study mono/poly sampling-stratum labels, without treating them as pathologist-confirmed semantic labels.",
                "composite_recovery_dim": "Maximum first crossing among activation correlation >= 0.90, top-12 overlap >= 0.50, retained@100 >= 0.90, and AUPRC-profile correlation >= 0.99; unreached values are censored at 1024.",
            },
        },
    )
    (run_dir / "config_diff_from_parent.patch").write_text(
        "No new model run; this figure derives feature-level recovery from the corrected matched-PCA sweep.\n",
        encoding="utf-8",
    )
    (run_dir / "git_commit.txt").write_text(git["commit"] + "\n", encoding="utf-8")
    (run_dir / "git_status.txt").write_text(git["status"] + "\n", encoding="utf-8")
    (run_dir / "commands.sh").write_text(
        "#!/usr/bin/env bash\n"
        f"python3 interp_under_compress/scripts/run_021_feature_heterogeneity_figure.py --config {args.config.as_posix()} --slug {args.slug} --pca-run-dir {args.pca_run_dir.as_posix()} --paper-figure {args.paper_figure.as_posix()}\n",
        encoding="utf-8",
    )
    (run_dir / "stdout.log").write_text("Run completed successfully.\n", encoding="utf-8")
    (run_dir / "stderr.log").write_text("", encoding="utf-8")
    (run_dir / "rationale.md").write_text(
        """# Run 21 Rationale

## Why This Run Exists

This run converts the corrected matched-PCA sweep into a supplementary
two-panel figure: recovery-dimension distribution by source-study sampling
stratum and source AUPRC versus recovery dimension.

## Interpretation

Lower recovery dimension means a feature meets the pre-specified composite
criteria earlier. This exploratory figure shows that average curves hide a wide
spread. The source AUPRC association is descriptive and partly metric-coupled,
because composite recovery includes AUPRC-profile stability.
""",
        encoding="utf-8",
    )
    (run_dir / "run_log.md").write_text(
        f"""# Run Log

## Run Metadata

- Run name: Run 21 feature heterogeneity figure
- Run ID: {run_id}
- Date started: {created_at}
- Date finished: {utc_now()}
- Wall-clock time: {wall_time} sec
- Parent run: {args.pca_run_dir.name}
- Paper figure: {args.paper_figure.as_posix()}

## Results

{json.dumps(summary_rows, indent=2)}

## Verification

- Figure generated and copied to manuscript figure directory.
- Resource telemetry recorded.
""",
        encoding="utf-8",
    )
    (run_dir / "README.md").write_text(
        f"# {run_id}\n\nRun 21 feature heterogeneity paper figure.\n",
        encoding="utf-8",
    )

    print(run_dir.as_posix())
    print(json.dumps({"summary": summary_rows, "paper_figure": args.paper_figure.as_posix()}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

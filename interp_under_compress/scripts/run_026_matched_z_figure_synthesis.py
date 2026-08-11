#!/usr/bin/env python3
"""Render the six-panel matched-Z recovery figure from recorded result tables."""

from __future__ import annotations

import argparse
import csv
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

from common import (
    DEFAULT_CONFIG,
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

PCA_RUN = Path("interp_under_compress/runs/20260710-214744_corrected-trainstats-matched-z-full-pca-grid")
GRP_RUN = Path("interp_under_compress/runs/20260712-150104_grp-matched-z-multiseed-synthesis")
UMAP_RUN = Path("interp_under_compress/runs/20260712-150105_umap-matched-z-multiseed-synthesis")
PAPER_FIGURES = Path("interp_under_compress/paper/mi4medfm_2026_lncs/figures")

SERIES = [
    ("auc_recovery_ratio", "AUC recovery", "AUC ratio"),
    ("activation_correlation_mean", "SAE activation correlation", "Correlation"),
    ("top12_patch_overlap_mean", "Top-12 patch overlap", "Fraction"),
    ("top12_retained_in_top100_mean", "Top-12 retained @100", "Fraction"),
    ("auprc_profile_correlation_mean", "AUPRC profile stability", "Correlation"),
    ("dominant_class_stability_rate", "Dominant-class stability", "Fraction"),
]
COLORS = {"PCA": "#0072B2", "GRP": "#D55E00", "UMAP-AE": "#009E73"}
STYLES = {"PCA": "-", "GRP": "--", "UMAP-AE": "-."}


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def pca_rows(run: Path) -> dict[str, np.ndarray]:
    auc_rows = read_csv(run / "auc_recovery" / "matched_z_auc_recovery_metrics.csv")
    auc = {int(row["dim"]): float(row["auc_recovery_ratio"])
           for row in auc_rows if row["projector"] == "pca"}
    # At k=D, the representation is the recorded no-compression baseline. This
    # avoids numerical error from explicitly inverting the full-rank PCA fit.
    auc[1024] = next(float(row["auc_recovery_ratio"]) for row in auc_rows
                     if row["projector"] == "original" and int(row["dim"]) == 1024)
    records = read_csv(run / "sae_preservation" / "h1_feature_preservation.csv")
    by_dim: dict[int, list[dict[str, str]]] = {}
    for record in records:
        by_dim.setdefault(int(record["dim"]), []).append(record)
    dims = sorted(set(auc).intersection(by_dim))
    values: dict[str, list[float]] = {name: [] for name, _, _ in SERIES}
    for dim in dims:
        rows = by_dim[dim]
        values["auc_recovery_ratio"].append(auc[dim])
        values["activation_correlation_mean"].append(float(np.mean([float(row["activation_correlation"]) for row in rows if row["activation_correlation"]])))
        values["top12_patch_overlap_mean"].append(float(np.mean([float(row["top12_patch_overlap"]) for row in rows if row["top12_patch_overlap"]])))
        values["top12_retained_in_top100_mean"].append(float(np.mean([float(row["top12_retained_in_top100"]) for row in rows if row["top12_retained_in_top100"]])))
        values["auprc_profile_correlation_mean"].append(float(np.mean([float(row["auprc_profile_correlation"]) for row in rows if row["auprc_profile_correlation"]])))
        values["dominant_class_stability_rate"].append(float(np.mean([row["dominant_class_stable"] == "True" for row in rows])))
    return {"dim": np.asarray(dims, dtype=float), **{key: np.asarray(value) for key, value in values.items()}}


def multiseed_rows(run: Path) -> dict[str, np.ndarray]:
    rows = sorted(read_csv(run / "tables" / "multiseed_aggregate.csv"), key=lambda row: int(row["dim"]))
    out: dict[str, np.ndarray] = {"dim": np.asarray([float(row["dim"]) for row in rows])}
    for metric, _, _ in SERIES:
        mean_key = f"{metric}_mean"
        out[metric] = np.asarray([float(row[mean_key]) for row in rows])
        out[f"{metric}_min"] = np.asarray([float(row[f"{metric}_min"]) for row in rows])
        out[f"{metric}_max"] = np.asarray([float(row[f"{metric}_max"]) for row in rows])
    return out


def plot(all_rows: dict[str, dict[str, np.ndarray]], destination: Path) -> None:
    fig, axes = plt.subplots(2, 3, figsize=(10.2, 6.0), sharex=True, sharey=False)
    for index, (metric, title, y_label) in enumerate(SERIES):
        ax = axes.flat[index]
        for method in ("PCA", "GRP", "UMAP-AE"):
            rows = all_rows[method]
            dims = rows["dim"]
            values = rows[metric]
            if method != "PCA":
                ax.fill_between(dims, rows[f"{metric}_min"], rows[f"{metric}_max"],
                                color=COLORS[method], alpha=0.14, linewidth=0)
            ax.plot(dims, values, label=method, color=COLORS[method],
                    linestyle=STYLES[method], linewidth=2.4)
        ax.set_title(title, fontsize=12)
        ax.set_xscale("log", base=2)
        ax.set_xlim(1, 1024)
        ax.set_xticks([1, 4, 16, 64, 256, 1024], ["1", "4", "16", "64", "256", "1K"])
        ax.tick_params(axis="both", labelsize=9)
        if metric == "auc_recovery_ratio":
            ax.set_ylim(0, 1.02)
            ax.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
        else:
            ax.set_ylim(0, 1.0)
            ax.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
        ax.grid(True, alpha=0.18)
        ax.set_ylabel(y_label, fontsize=10)
        if index >= 3:
            ax.set_xlabel("Compressed dimension", fontsize=10)
    axes[0, 0].legend(loc="lower right", frameon=False, fontsize=10)
    fig.tight_layout(pad=0.8, w_pad=1.0, h_pad=1.0)
    fig.savefig(destination.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(destination.with_suffix(".png"), dpi=300, bbox_inches="tight")
    plt.close(fig)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--slug", required=True)
    parser.add_argument("--pca-run-dir", type=Path, required=True)
    parser.add_argument("--grp-run-dir", type=Path, required=True)
    parser.add_argument("--umap-run-dir", type=Path, required=True)
    parser.add_argument("--paper-figures-dir", type=Path)
    args = parser.parse_args()

    start = time.perf_counter()
    samples = resource_sample(start)
    config = load_config(args.config)
    run_id, run_dir = create_run_dir(config, args.slug)
    sources = {
        "pca_auc": args.pca_run_dir / "auc_recovery" / "matched_z_auc_recovery_metrics.csv",
        "pca_sae": args.pca_run_dir / "sae_preservation" / "h1_feature_preservation.csv",
        "grp": args.grp_run_dir / "tables" / "multiseed_aggregate.csv",
        "umap_ae": args.umap_run_dir / "tables" / "multiseed_aggregate.csv",
    }
    all_rows = {
        "PCA": pca_rows(args.pca_run_dir),
        "GRP": multiseed_rows(args.grp_run_dir),
        "UMAP-AE": multiseed_rows(args.umap_run_dir),
    }
    output = run_dir / "figures" / "figure1_pca_grp_umap_ae_overlays"
    output.parent.mkdir(parents=True, exist_ok=True)
    plot(all_rows, output)
    if args.paper_figures_dir:
        args.paper_figures_dir.mkdir(parents=True, exist_ok=True)
        for suffix in (".pdf", ".png"):
            shutil.copy2(output.with_suffix(suffix), args.paper_figures_dir / output.with_suffix(suffix).name)

    table_rows = []
    for method, rows in all_rows.items():
        for i, dim in enumerate(rows["dim"]):
            table_rows.append({"method": method, "dim": int(dim), **{metric: float(rows[metric][i]) for metric, _, _ in SERIES}})
    write_csv(run_dir / "tables" / "plotted_series.csv", table_rows)
    write_json(run_dir / "resolved_config.json", {
        **config, "run_id": run_id, "created_at_utc": utc_now(),
        "analysis_role": "matched_z_figure_synthesis", "matched_z": True,
        "stats_mode": "train-stats", "figure": "six_metric_recovery_curves",
        "x_ticks": [1, 4, 16, 64, 256, 1024], "auc_y_range": [0, 1.02],
        "remaining_y_range": [0, 1],
    })
    write_json(run_dir / "inputs" / "input_manifest.json", [
        file_entry(name, source, "result_table") for name, source in sources.items()
    ])
    samples.extend(resource_sample(start))
    summary = summarize_resources(samples, round(time.perf_counter() - start, 3))
    write_csv(run_dir / "resource_usage.csv", samples)
    write_json(run_dir / "resource_summary.json", summary)
    write_json(run_dir / "manifest.json", {
        "run_id": run_id, "git_commit": git_info()["commit"], "inputs": {name: str(source) for name, source in sources.items()},
        "artifacts": [file_entry("figure_pdf", output.with_suffix(".pdf"), "figure"), file_entry("figure_png", output.with_suffix(".png"), "figure"), file_entry("plotted_series", run_dir / "tables" / "plotted_series.csv", "result_table")],
        "resources": summary,
    })
    (run_dir / "commands.sh").write_text(
        "#!/usr/bin/env bash\npython3 interp_under_compress/scripts/run_026_matched_z_figure_synthesis.py "
        f"--slug {args.slug} --pca-run-dir {args.pca_run_dir} "
        f"--grp-run-dir {args.grp_run_dir} --umap-run-dir {args.umap_run_dir}\n",
        encoding="utf-8",
    )
    (run_dir / "stdout.log").write_text("Run completed successfully.\n", encoding="utf-8")
    (run_dir / "stderr.log").write_text("", encoding="utf-8")
    (run_dir / "README.md").write_text(f"# {run_id}\n\nPlot-only synthesis of corrected matched-Z recovery curves.\n", encoding="utf-8")
    print(run_dir)
    return 0

if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""Render the matched-Z threshold-crossing figure from recorded summary tables."""
from __future__ import annotations

import argparse
import csv
import shutil
import sys
import time
from pathlib import Path

import matplotlib.pyplot as plt

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))
from common import (DEFAULT_CONFIG, create_run_dir, file_entry, git_info, load_config,
                    resource_sample, summarize_resources, utc_now, write_csv, write_json)

PCA = Path('interp_under_compress/runs/20260710-214744_corrected-trainstats-matched-z-full-pca-grid')
GRP = Path('interp_under_compress/runs/20260712-150104_grp-matched-z-multiseed-synthesis/tables/threshold_summary.csv')
UMAP = Path('interp_under_compress/runs/20260712-150105_umap-matched-z-multiseed-synthesis/tables/threshold_summary.csv')
PAPER = Path('interp_under_compress/paper/mi4medfm_2026_lncs/figures')
METRICS = [
    ('auc_recovery_ratio', 0.99, 'AUC recovery >= 0.99'),
    ('top12_patch_overlap_mean', 0.50, 'Top-12 overlap >= 0.50'),
    ('top12_retained_in_top100_mean', 0.90, 'Top-12 retained @100 >= 0.90'),
    ('dominant_class_stability_rate', 0.90, 'Dominant-class stability >= 0.90'),
    ('auprc_profile_correlation_mean', 0.99, 'AUPRC stability >= 0.99'),
    ('activation_correlation_mean', 0.90, 'SAE activation correlation >= 0.90'),
]
COLORS = {'PCA': '#0072B2', 'GRP': '#D55E00', 'UMAP-AE': '#009E73'}


def rows(path: Path):
    with path.open(encoding='utf-8', newline='') as handle:
        return list(csv.DictReader(handle))


def pca_crossings(pca_run: Path):
    auc = {int(r['dim']): float(r['auc_recovery_ratio']) for r in rows(pca_run / 'auc_recovery/matched_z_auc_recovery_metrics.csv') if r['projector'] == 'pca'}
    feats = {}
    for r in rows(pca_run / 'sae_preservation/h1_feature_preservation.csv'):
        feats.setdefault(int(r['dim']), []).append(r)
    values = {}
    for dim, data in feats.items():
        values[dim] = {
            'auc_recovery_ratio': auc[dim],
            'activation_correlation_mean': sum(float(r['activation_correlation']) for r in data if r['activation_correlation']) / sum(bool(r['activation_correlation']) for r in data),
            'top12_patch_overlap_mean': sum(float(r['top12_patch_overlap']) for r in data) / len(data),
            'top12_retained_in_top100_mean': sum(float(r['top12_retained_in_top100']) for r in data) / len(data),
            'auprc_profile_correlation_mean': sum(float(r['auprc_profile_correlation']) for r in data if r['auprc_profile_correlation']) / sum(bool(r['auprc_profile_correlation']) for r in data),
            'dominant_class_stability_rate': sum(r['dominant_class_stable'] == 'True' for r in data) / len(data),
        }
    return {metric: next(dim for dim in sorted(values) if values[dim][metric] >= threshold) for metric, threshold, _ in METRICS}


def summary(path: Path):
    return {r['metric']: None if not r['reached_count'] or int(r['reached_count']) == 0 else float(r['first_dim_mean']) for r in rows(path)}


def label(value):
    if value is None:
        return 'NR'
    return str(int(round(value)))


def plot(data, destination: Path):
    height, cap = 0.24, 1024
    y = list(range(len(METRICS)))
    fig, ax = plt.subplots(figsize=(9.0, 4.05))
    methods = ('PCA', 'GRP', 'UMAP-AE')
    offsets = (-height, 0, height)
    for method, offset in zip(methods, offsets, strict=True):
        vals = [data[method][metric] for metric, _, _ in METRICS]
        bars = ax.barh([item + offset for item in y], [v if v is not None else cap for v in vals],
                       height=height, color=COLORS[method], label=method)
        for bar, value, yi in zip(bars, vals, [item + offset for item in y], strict=True):
            if value is None:
                bar.set_alpha(0.45)
                bar.set_hatch('//')
                ax.text(cap * 0.96, yi, 'NR', va='center', ha='right', fontsize=9)
            else:
                # Keep high-end numeric labels within the plotting boundary.
                near_right_edge = value >= 0.85 * cap
                ax.text(value * (0.96 if near_right_edge else 1.05), yi, label(value),
                        va='center', ha='right' if near_right_edge else 'left', fontsize=9)
    ax.set_xscale('log', base=2)
    ax.set_xlim(1, 1250)
    ax.set_xticks([1, 4, 16, 64, 256, 512, 1024], ['1', '4', '16', '64', '256', '512', '1K'])
    ax.set_yticks(y, [text for _, _, text in METRICS])
    ax.tick_params(axis='both', labelsize=9)
    ax.invert_yaxis()
    ax.set_xlabel('First dimension crossing threshold', fontsize=10)
    ax.grid(True, which='major', axis='x', alpha=0.2)
    ax.legend(frameon=False, loc='upper left', bbox_to_anchor=(1.01, 1.0), borderaxespad=0, fontsize=10)
    fig.tight_layout(pad=0.8, rect=(0, 0, 0.84, 1))
    fig.savefig(destination.with_suffix('.pdf'), bbox_inches='tight')
    fig.savefig(destination.with_suffix('.png'), dpi=300, bbox_inches='tight')
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=DEFAULT_CONFIG)
    parser.add_argument('--slug', required=True)
    parser.add_argument('--pca-run-dir', type=Path, required=True)
    parser.add_argument('--grp-thresholds', type=Path, required=True)
    parser.add_argument('--umap-thresholds', type=Path, required=True)
    parser.add_argument('--paper-figures-dir', type=Path)
    args = parser.parse_args()
    start = time.perf_counter(); samples = resource_sample(start); config = load_config(args.config)
    run_id, run_dir = create_run_dir(config, args.slug)
    data = {'PCA': pca_crossings(args.pca_run_dir), 'GRP': summary(args.grp_thresholds), 'UMAP-AE': summary(args.umap_thresholds)}
    out = run_dir / 'figures/figure2_threshold_comparison'; out.parent.mkdir(parents=True, exist_ok=True)
    plot(data, out)
    if args.paper_figures_dir:
        args.paper_figures_dir.mkdir(parents=True, exist_ok=True)
        for suffix in ('.pdf', '.png'):
            shutil.copy2(out.with_suffix(suffix), args.paper_figures_dir / out.with_suffix(suffix).name)
    table = [{'method': method, 'metric': metric, 'first_dim': value} for method, values in data.items() for metric, value in values.items()]
    write_csv(run_dir / 'tables/thresholds_plotted.csv', table)
    write_json(run_dir / 'resolved_config.json', {**config, 'run_id': run_id, 'created_at_utc': utc_now(), 'analysis_role': 'matched_z_threshold_figure_synthesis', 'matched_z': True, 'stats_mode': 'train-stats', 'axis_tick_fontsize_pt': 9, 'axis_label_fontsize_pt': 10, 'legend_fontsize_pt': 10, 'annotation_fontsize_pt': 9})
    sources = {'pca_auc': args.pca_run_dir / 'auc_recovery/matched_z_auc_recovery_metrics.csv', 'pca_sae': args.pca_run_dir / 'sae_preservation/h1_feature_preservation.csv', 'grp_thresholds': args.grp_thresholds, 'umap_thresholds': args.umap_thresholds}
    write_json(run_dir / 'inputs/input_manifest.json', [file_entry(n,p,'result_table') for n,p in sources.items()])
    samples.extend(resource_sample(start)); summary_data = summarize_resources(samples, round(time.perf_counter()-start,3))
    write_csv(run_dir / 'resource_usage.csv', samples); write_json(run_dir / 'resource_summary.json', summary_data)
    write_json(run_dir / 'manifest.json', {'run_id':run_id,'git_commit':git_info()['commit'],'inputs':{n:str(p) for n,p in sources.items()},'artifacts':[file_entry('figure_pdf',out.with_suffix('.pdf'),'figure'),file_entry('figure_png',out.with_suffix('.png'),'figure'),file_entry('thresholds_plotted',run_dir/'tables/thresholds_plotted.csv','result_table')],'resources':summary_data})
    (run_dir/'commands.sh').write_text(f'#!/usr/bin/env bash\npython3 interp_under_compress/scripts/{Path(__file__).name} --slug {args.slug} --pca-run-dir {args.pca_run_dir} --grp-thresholds {args.grp_thresholds} --umap-thresholds {args.umap_thresholds}\n')
    (run_dir/'stdout.log').write_text('Run completed successfully.\n'); (run_dir/'stderr.log').write_text('')
    (run_dir/'README.md').write_text(f'# {run_id}\n\nPresentation-only matched-Z threshold figure synthesis.\n')
    print(run_dir)

if __name__ == '__main__': main()

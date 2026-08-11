#!/usr/bin/env python3
"""Create matched PCA/GRP diagnostics for the manuscript fast-metrics table."""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from common import (
    DEFAULT_CONFIG, REPO_ROOT, create_run_dir, environment_payload, file_entry,
    git_info, load_config, resource_sample, summarize_resources, utc_now,
    write_csv, write_json,
)

PCA_DIMS = [9, 32, 50, 128, 512]
DEFAULT_PCA_RUN = REPO_ROOT / 'interp_under_compress/runs/20260710-214744_corrected-trainstats-matched-z-full-pca-grid'
DEFAULT_GRP_RUN = REPO_ROOT / 'interp_under_compress/runs/20260712-150104_grp-matched-z-multiseed-synthesis'


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline='', encoding='utf-8') as handle:
        return list(csv.DictReader(handle))


def as_bool(value: str) -> bool:
    return value.lower() == 'true'


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=DEFAULT_CONFIG)
    parser.add_argument('--slug', required=True)
    parser.add_argument('--pca-run-dir', type=Path, default=DEFAULT_PCA_RUN)
    parser.add_argument('--grp-run-dir', type=Path, default=DEFAULT_GRP_RUN)
    args = parser.parse_args()

    start = time.perf_counter()
    resources = resource_sample(start)
    config = load_config(args.config)
    run_id, run_dir = create_run_dir(config, args.slug)
    git = git_info()

    pca_rows = read_csv(args.pca_run_dir / 'sae_preservation/h1_feature_preservation.csv')
    synthesis = json.loads((args.grp_run_dir / 'resolved_config.json').read_text(encoding='utf-8'))
    grp_seed_rows: dict[int, list[dict[str, str]]] = {}
    for parent_text in synthesis['parent_run_dirs']:
        parent = Path(parent_text)
        for row in read_csv(parent / 'tables/grp_auc_vs_sae_preservation.csv'):
            grp_seed_rows.setdefault(int(row['dim']), []).append(row)

    table: list[dict[str, Any]] = []
    for dim in PCA_DIMS:
        rows = [row for row in pca_rows if int(row['dim']) == dim]
        grp_rows = grp_seed_rows.get(dim, [])
        if not rows or not grp_rows:
            raise RuntimeError(f'Missing matched diagnostics at dim {dim}')
        margin_rows = [row for row in rows if as_bool(row['dominant_class_margin_pass'])]
        table.append({
            'dim': dim,
            'pca_feature_direction_cosine_mean': float(np.mean([float(row['feature_direction_cosine']) for row in rows])),
            'grp_feature_direction_cosine_mean': float(np.mean([float(row['feature_direction_cosine_mean']) for row in grp_rows])),
            'pca_dead_ge_50_rate': float(np.mean([as_bool(row['dead_ge_50']) for row in rows])),
            'grp_dead_ge_50_rate': float(np.mean([float(row['dead_ge_50_rate']) for row in grp_rows])),
            'pca_margin_aware_dominant_stability': float(np.mean([as_bool(row['dominant_class_stable']) for row in margin_rows])),
            'grp_margin_aware_dominant_stability': float(np.mean([float(row['dominant_class_stability_margin_filtered_rate']) for row in grp_rows])),
            'margin_feature_count': len(margin_rows),
            'grp_seed_count': len(grp_rows),
        })

    write_csv(run_dir / 'tables/matched_fast_metric_summary.csv', table)
    write_json(run_dir / 'resolved_config.json', {
        **config, 'run_id': run_id, 'run_dir': run_dir.as_posix(), 'created_at_utc': utc_now(),
        'analysis_role': 'matched_fast_diagnostics', 'pca_run_dir': args.pca_run_dir.as_posix(),
        'grp_run_dir': args.grp_run_dir.as_posix(), 'stats_mode': 'train-stats', 'matched_z': True,
        'dims': PCA_DIMS,
    })
    write_json(run_dir / 'inputs/input_manifest.json', [
        file_entry('matched_pca_features', args.pca_run_dir / 'sae_preservation/h1_feature_preservation.csv', 'parent_feature_table'),
        file_entry('matched_grp_synthesis', args.grp_run_dir / 'resolved_config.json', 'parent_run_manifest'),
        file_entry('analysis_script', Path(__file__), 'project_code'),
    ])
    resources.extend(resource_sample(start))
    summary = summarize_resources(resources, round(time.perf_counter() - start, 3))
    write_csv(run_dir / 'resource_usage.csv', resources)
    write_json(run_dir / 'resource_summary.json', summary)
    write_json(run_dir / 'manifest.json', {
        'run_id': run_id, 'git_commit': git['commit'], 'analysis_role': 'matched_fast_diagnostics',
        'matched_z': True, 'stats_mode': 'train-stats',
        'artifacts': [
            file_entry('matched_fast_metric_summary', run_dir / 'tables/matched_fast_metric_summary.csv', 'paper_table'),
            file_entry('resource_usage', run_dir / 'resource_usage.csv', 'resource_log'),
            file_entry('resource_summary', run_dir / 'resource_summary.json', 'resource_summary'),
        ], 'resources': summary,
    })
    (run_dir / 'commands.sh').write_text(
        '#!/usr/bin/env bash\npython3 interp_under_compress/scripts/run_024_matched_fast_diagnostics.py '
        f'--config {args.config} --slug {args.slug} --pca-run-dir {args.pca_run_dir} --grp-run-dir {args.grp_run_dir}\n', encoding='utf-8')
    (run_dir / 'README.md').write_text(f'# {run_id}\n\nMatched PCA/GRP diagnostics for the manuscript table.\n', encoding='utf-8')
    (run_dir / 'stdout.log').write_text('Run completed successfully.\n', encoding='utf-8')
    (run_dir / 'stderr.log').write_text('', encoding='utf-8')
    print(run_dir)

if __name__ == '__main__':
    raise SystemExit(main())

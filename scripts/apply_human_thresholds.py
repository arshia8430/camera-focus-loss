"""Apply a human-view threshold profile to existing benchmark CSVs, without rendering."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from eval_framework.config import load_config
from eval_framework.evaluation.human_alignment import (apply_threshold_profile, load_threshold_profile,
                                                       summarize_threshold_predictions, validate_profile_metrics)
from eval_framework.metrics import build_selected_metrics


def apply_to_saved_run(run, profile_path, out):
    run, out = Path(run), Path(out)
    if out.exists():
        raise FileExistsError(f'Choose a fresh output directory: {out}')
    cfg = load_config(run / 'resolved_config.json')
    profile = load_threshold_profile(profile_path, cfg.image_size)
    validate_profile_metrics(profile, cfg, build_selected_metrics(cfg))
    out.mkdir(parents=True)
    (out / 'human_threshold_profile.json').write_text(json.dumps(profile, indent=2) + '\n')
    manifest_path = run / 'manifest.json'
    dataset_names = json.loads(manifest_path.read_text())['datasets'].keys() if manifest_path.is_file() else cfg.datasets
    summaries = []
    for dataset in dataset_names:
        frames = []
        for stage, filename in (('pairs', 'pairs_metrics.csv'), ('sensitivity', 'sensitivity_raw.csv'),
                                ('separability', 'separability_pairs.csv'), ('optimization', 'optimization_trajectory.csv')):
            path = run / dataset / filename
            if path.is_file() and path.stat().st_size > 1:
                predictions = apply_threshold_profile(pd.read_csv(path), profile)
                if not predictions.empty:
                    frames.append(predictions.assign(stage=stage, dataset=dataset))
        if not frames:
            continue
        dest = out / dataset
        dest.mkdir()
        scored = pd.concat(frames, ignore_index=True)
        scored.to_csv(dest / 'human_threshold_predictions.csv', index=False)
        summary = summarize_threshold_predictions(scored)
        summary.to_csv(dest / 'human_threshold_summary.csv', index=False)
        summaries.append(summary)
    if not summaries:
        raise ValueError('No saved metric scores match the human threshold profile')
    pd.concat(summaries, ignore_index=True).to_csv(out / 'cross_dataset_human_alignment.csv', index=False)
    print(f'Human-aligned results saved to {out}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--profile', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    apply_to_saved_run(args.run, args.profile, args.out)


if __name__ == '__main__':
    main()

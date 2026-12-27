"""Calibrate framework metrics against human-eye study ratings.

Use `python -m scripts.run_human_alignment --ratings ... --out results/eval_human_...`.
The original HTML and ratings are read-only. Add `--metrics all` on a GPU with model access.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
from zipfile import ZipFile

import numpy as np
import pandas as pd
from PIL import Image

from eval_framework.cache import CacheManager
from eval_framework.config import EvalConfig, load_config
from eval_framework.datasets.intergs import read_camera
from eval_framework.evaluation.human_alignment import (agreement_and_quality, calibrate_metrics, load_study_ratings,
                                                       validate_profile_metrics, write_threshold_profile)
from eval_framework.evaluation.human_ordinal import analyze_ordinal_alignment, human_ordinal_reliability
from eval_framework.evaluation.view_reference import depth_view_reference
from eval_framework.metrics import build_selected_metrics
from eval_framework.metrics.base import MetricContext
from eval_framework.reporting.report import _df_to_markdown
from eval_framework.visualization.human_ordinal import write_ordinal_report
from experiments.perturbations import compute_pose_errors_np
from experiments.protocols import evaluate_metric_suite


ROOT = Path(__file__).resolve().parents[1]
SIZE = 224
REFERENCE_DIRECTIONS = {'rot_deg': False, 'trans_m': False, 'logf': False, 'depth_alignment': True,
                        'depth_alignment_2pct': True, 'depth_alignment_10pct': True,
                        'surface_overlap': True, 'depth_correspondence_error': False}


def _study_metadata(html, views, *, render=False, workers=4):
    command = ['node', str(ROOT / 'scripts/export_human_eye_views.js'), str(html), str(views)]
    command.extend(['--workers', str(workers)] if render else ['--metadata-only'])
    subprocess.run(command, check=True)
    return json.loads((views / 'stimuli.json').read_text(encoding='utf-8'))


def _camera_batch(records, image_size):
    cams = [read_camera(record, image_size) for record in records]
    return {key: np.stack([cam[key] for cam in cams]) for key in ('K', 'R', 't')}


def _load_rgb(views, name):
    original = views / f'{name}.ppm'
    path = original if original.is_file() else views / f'{name}.png'
    with Image.open(path) as source:
        if path.suffix == '.png' and source.size != (SIZE, SIZE):
            raise ValueError(f'{path} must contain the prepared {SIZE}×{SIZE} RGB pixels')
        return np.asarray(source.convert('RGB').resize((SIZE, SIZE), Image.Resampling.BILINEAR))


def _load_view(views, name):
    rgb = _load_rgb(views, name)
    depth = np.fromfile(views / f'{name}.depth.f32', dtype='<f4').reshape(SIZE, SIZE)
    mask = np.fromfile(views / f'{name}.mask.i32', dtype='<i4').reshape(SIZE, SIZE)
    return rgb, depth, mask


def _reference_points(camera, depth):
    y, x = np.where(np.isfinite(depth) & (depth > 0))
    if len(x) < 1:
        return None
    pick = np.linspace(0, len(x) - 1, min(len(x), 512), dtype=int)
    xy = np.stack([x[pick], y[pick], np.ones(len(pick))], axis=1)
    rays = xy @ np.linalg.inv(camera['K'][0]).T
    return ((rays * depth[y[pick], x[pick], None]) @ camera['R'][0].T + camera['t'][0]).astype(np.float32)


def score_stimuli(metadata, views, metrics, out, *, pose_only=False, rgb_only=False, batch_size=12):
    """Use the original human stimuli and the existing framework metric formulas."""
    reference = _camera_batch([metadata['reference']], metadata['image_size'])
    base_rgb = base_depth = base_masks = points = None
    if rgb_only:
        base_rgb = _load_rgb(views, 'reference')
    elif not pose_only:
        base_rgb, base_depth, base_masks = _load_view(views, 'reference')
        points = _reference_points(reference, base_depth)
    else:
        # Plücker moments depend on the scene origin. Full mode uses the same scene points as Reprojection Error.
        metrics = [m for m in metrics if m.spec.required_inputs == ('cam',) and m.spec.name not in {'Ray-Plucker', 'DenseRay'}]
    cache = CacheManager(out / 'cache')
    frames, statuses = [], []
    for metric in metrics:
        print(f'Selected {metric.spec.name}', flush=True)
    trials = metadata['trials']
    valid_metrics = {m.spec.name: m for m in metrics}
    for start in range(0, len(trials), batch_size):
        block = trials[start:start + batch_size]
        n = len(block)
        cand = _camera_batch([item['camera'] for item in block], metadata['image_size'])
        target = {key: np.repeat(value, n, axis=0) for key, value in reference.items()}
        frame = pd.DataFrame({'trial': [item['trial'] for item in block], **compute_pose_errors_np(cand, target)})
        if rgb_only:
            cand_rgb = np.stack([_load_rgb(views, f"trial_{item['trial']:03d}") for item in block])
            target_rgb = np.repeat(base_rgb[None], n, axis=0)
            cand_masks = target_masks = None
        elif not pose_only:
            entries = [_load_view(views, f"trial_{item['trial']:03d}") for item in block]
            cand_rgb, cand_depth, cand_masks = (np.stack(items) for items in zip(*entries))
            target_rgb, target_depth, target_masks = (np.repeat(item[None], n, axis=0) for item in (base_rgb, base_depth, base_masks))
            for name, value in depth_view_reference(cand, target, cand_depth, target_depth).items():
                frame[name] = value
        else:
            cand_rgb = target_rgb = cand_masks = target_masks = None
        ctx = MetricContext('human_eye_study', 'room', target_cam=target, candidate_cam=cand,
                            target_rgb=target_rgb, candidate_rgb=cand_rgb,
                            target_masks=target_masks, candidate_masks=cand_masks, pts=points, cache=cache,
                            extra={'unit': 1.0})
        values, status = evaluate_metric_suite(metrics, ctx)
        for name, value in values.items():
            frame[name] = value
            statuses.append({'metric': name, 'start_trial': block[0]['trial'], **status[name]})
        frames.append(frame)
        print(f'Scored {start + n}/{len(trials)} stimuli', flush=True)
    scores = pd.concat(frames, ignore_index=True)
    pd.DataFrame(statuses).to_csv(out / 'metric_scoring_status.csv', index=False)
    return scores, {**REFERENCE_DIRECTIONS, **{name: m.spec.higher_is_better for name, m in valid_metrics.items()}}


def write_plots(out, quality, thresholds, cutoff):
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(8, 4))
    quality.set_index('participant_id')[[f'rating_{r}' for r in range(1, 5)]].plot.bar(stacked=True, ax=ax)
    ax.set_ylabel('Ratings'); ax.set_title('Human rating distribution'); fig.tight_layout()
    fig.savefig(out / 'ratings.png', dpi=140); plt.close(fig)
    for mode, group in thresholds[thresholds.max_rating == cutoff].groupby('mode'):
        plot = group.sort_values('cv_balanced_accuracy').set_index('metric')
        fig, ax = plt.subplots(figsize=(9, max(4, .36 * len(plot))))
        plot[['acceptability_auc', 'cv_balanced_accuracy']].plot.barh(ax=ax)
        ax.set_xlim(0, 1); ax.axvline(.5, linestyle='--', color='gray')
        ax.set_title(f'Human acceptance alignment ({mode}; ratings 1–{cutoff})')
        fig.tight_layout(); fig.savefig(out / f'alignment_{mode}.png', dpi=150); plt.close(fig)


def load_extension_scores(path, fingerprint, trial_ids, cfg, metrics):
    previous = pd.read_csv(path)
    if 'study_fingerprint' not in previous or not previous.study_fingerprint.eq(fingerprint).all():
        raise ValueError('Previous metric scores do not match the current human study')
    if not previous.trial.is_unique or set(previous.trial) != set(trial_ids):
        raise ValueError('Previous metric scores must contain one entry per study trial')
    settings_path = path.parent / 'score_manifest.json'
    if settings_path.is_file():
        saved = json.loads(settings_path.read_text())
        if saved.get('image_size', SIZE) != SIZE:
            raise ValueError('Previous scores use a different evaluation image size')
        # A recorded default checkpoint only matters if its scores are reused.
        reused = {m.spec.name: {'direction': '>=' if m.spec.higher_is_better else '<='}
                  for m in metrics if m.spec.name in previous and np.isfinite(previous[m.spec.name]).any()}
        validate_profile_metrics({'metrics': reused, 'metric_settings': saved.get('metric_settings')}, cfg, metrics)
    return previous.set_index('trial')


def load_saved_scores(path):
    """Read score data and provenance from a Kaggle result archive or a local CSV."""
    if path.suffix.lower() == '.zip':
        with ZipFile(path) as archive:
            scores = pd.read_csv(archive.open('results/metric_scores.csv'))
            manifest = json.loads(archive.read('results/score_manifest.json'))
    else:
        scores = pd.read_csv(path)
        settings_path = path.parent / 'score_manifest.json'
        manifest = json.loads(settings_path.read_text()) if settings_path.is_file() else {}
    return scores, manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--ratings', nargs='+', type=Path, required=True)
    parser.add_argument('--html', type=Path, default=ROOT / 'human_eye_test' / 'آزمایش ادراک تغییر دوربین.html')
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--views', type=Path, help='Reuse the exported stimulus files in this directory')
    score_options = parser.add_mutually_exclusive_group()
    score_options.add_argument('--scores', type=Path, help='Reuse metric_scores.csv or a Kaggle human-alignment ZIP')
    score_options.add_argument('--extend-scores', type=Path, help='Add newly evaluated metrics to previous scores for the same study')
    parser.add_argument('--config', type=Path, default=None)
    parser.add_argument('--metrics', nargs='+', default=['classical'], help='classical, all, or specific registered metric names')
    input_options = parser.add_mutually_exclusive_group()
    input_options.add_argument('--pose-only', action='store_true', help='Fast pose-only analysis without rendering RGB or geometry')
    input_options.add_argument('--rgb-only', action='store_true', help='Extend saved scores using prepared RGB images only')
    parser.add_argument('--max-acceptable-rating', type=int, choices=[1, 2, 3], default=2)
    parser.add_argument('--expected-participants', type=int, default=4)
    parser.add_argument('--include-catch', action='store_true')
    parser.add_argument('--ordinal-bootstrap-reps', type=int, default=1000,
                        help='Paired, within-block trial bootstrap draws for ordinal agreement (0 disables intervals)')
    parser.add_argument('--ordinal-seed', type=int, default=0)
    parser.add_argument('--ordinal-reference', default='DINOv2', help='Reference metric for the paired-difference plot')
    parser.add_argument('--workers', type=int, default=4)
    args = parser.parse_args()
    if args.rgb_only and (not args.views or not args.extend_scores):
        parser.error('--rgb-only requires --views and --extend-scores')
    if args.ordinal_bootstrap_reps < 0 or args.ordinal_seed < 0 or args.expected_participants < 1:
        parser.error('Use nonnegative ordinal bootstrap draws and seed, and at least one expected participant')
    if args.out.exists():
        parser.error('Choose a fresh --out directory')
    args.out.mkdir(parents=True)
    views = args.views or args.out / 'stimuli'
    metadata = _study_metadata(args.html, views)
    fingerprint = hashlib.sha256(json.dumps(metadata, sort_keys=True).encode()).hexdigest()
    ratings = load_study_ratings(args.ratings, metadata)
    ratings.to_csv(args.out / 'validated_ratings.csv', index=False)
    cfg = load_config(args.config) if args.config else EvalConfig()
    cfg.image_size = SIZE
    selected = build_selected_metrics(cfg)
    known = {m.spec.name: m.spec.higher_is_better for m in selected}
    saved = {}
    if args.scores:
        scores, saved = load_saved_scores(args.scores)
        if 'study_fingerprint' not in scores or not scores.study_fingerprint.eq(fingerprint).all():
            parser.error('Saved score table does not match the current human study')
        if saved.get('study_fingerprint', fingerprint) != fingerprint:
            parser.error('Saved score manifest does not match the current human study')
        if not scores['trial'].is_unique or not scores['trial'].isin([trial['trial'] for trial in metadata['trials']]).all():
            parser.error('Saved score table must contain unique trial IDs from the current study')
        if saved.get('image_size', SIZE) != SIZE:
            parser.error('Saved scores use a different evaluation image size')
        directions = {**REFERENCE_DIRECTIONS, **known}
    else:
        previous = None
        if args.extend_scores:
            try:
                previous = load_extension_scores(args.extend_scores, fingerprint,
                                                 [item['trial'] for item in metadata['trials']], cfg, selected)
            except ValueError as exc:
                parser.error(str(exc))
        if args.metrics == ['classical']:
            selected = [m for m in selected if m.spec.category != 'perceptual']
        elif args.metrics != ['all']:
            if unknown := set(args.metrics) - set(known):
                parser.error(f'Unknown or unselected metrics: {sorted(unknown)}')
            selected = [m for m in selected if m.spec.name in args.metrics]
        if args.rgb_only and (not selected or any(m.spec.required_inputs != ('rgb',) for m in selected)):
            parser.error('--rgb-only requires selecting RGB-only metrics')
        if not args.pose_only and not args.rgb_only:
            _study_metadata(args.html, views, render=True, workers=args.workers)
        scores, directions = score_stimuli(metadata, views, selected, args.out, pose_only=args.pose_only, rgb_only=args.rgb_only)
        scores['study_fingerprint'] = fingerprint
        if previous is not None:
            newly_scored = scores.set_index('trial')
            rescored = {metric.spec.name for metric in selected}
            for name in newly_scored:
                if name not in previous:
                    previous[name] = newly_scored[name]
                elif name in rescored:
                    previous[name] = newly_scored[name].combine_first(previous[name])
            scores = previous.reset_index()
            directions = {**REFERENCE_DIRECTIONS, **known}
    scores.to_csv(args.out / 'metric_scores.csv', index=False)
    metric_settings = saved.get("metric_settings", cfg.to_dict()["metrics"])
    (args.out / "score_manifest.json").write_text(json.dumps({"study_fingerprint": fingerprint, "image_size": SIZE,
        "metric_settings": metric_settings, "mask_policy": metadata["mask_policy"],
        "geometry_point_policy": "512 back-projected reference-view surface samples"}, indent=2) + "\n")
    quality, agreement = agreement_and_quality(ratings, args.max_acceptable_rating)
    quality.to_csv(args.out / 'participant_quality.csv', index=False)
    agreement.to_csv(args.out / 'participant_agreement.csv', index=False)
    ordinal = analyze_ordinal_alignment(
        ratings, scores, known, include_catch=args.include_catch, expected_participants=args.expected_participants,
        bootstrap_reps=args.ordinal_bootstrap_reps, seed=args.ordinal_seed,
        max_acceptable_rating=args.max_acceptable_rating,
    )
    reliability, human_reference = human_ordinal_reliability(ratings, include_catch=args.include_catch)
    _, ordinal_rater_agreement = agreement_and_quality(ratings, args.max_acceptable_rating,
                                                      include_catch=args.include_catch)
    ordinal_rater_agreement.to_csv(args.out / 'ordinal_human_pairwise_kappa.csv', index=False)
    write_ordinal_report(args.out, ordinal, reliability, human_reference, bootstrap_reps=args.ordinal_bootstrap_reps,
                         seed=args.ordinal_seed, reference=args.ordinal_reference, expected_participants=args.expected_participants)
    thresholds, folds, predictions = calibrate_metrics(ratings, scores, directions, args.max_acceptable_rating,
                                                        expected_participants=args.expected_participants, include_catch=args.include_catch)
    thresholds.to_csv(args.out / 'metric_thresholds.csv', index=False)
    folds.to_csv(args.out / 'heldout_block_validation.csv', index=False)
    predictions.to_csv(args.out / 'heldout_predictions.csv', index=False)
    if thresholds.empty:
        raise ValueError('No metric could be calibrated; check score availability and rating classes')
    if not args.include_catch:
        sensitivity, _, _ = calibrate_metrics(ratings, scores, directions, args.max_acceptable_rating,
                                              bootstrap_reps=0, expected_participants=args.expected_participants, include_catch=True)
        sensitivity.to_csv(args.out / 'thresholds_including_catch.csv', index=False)
    for mode in thresholds['mode'].unique():
        write_threshold_profile(args.out / f'human_thresholds_{mode}.json', thresholds, mode=mode,
                               max_acceptable_rating=args.max_acceptable_rating, source=fingerprint,
                               expected_participants=args.expected_participants, metric_settings=metric_settings,
                               mask_policy=metadata["mask_policy"])
    write_plots(args.out, quality, thresholds, args.max_acceptable_rating)
    primary = thresholds[thresholds.max_rating == args.max_acceptable_rating].sort_values('cv_balanced_accuracy', ascending=False)
    summary = primary[['mode', 'metric', 'direction', 'threshold', 'acceptability_auc', 'cv_balanced_accuracy', 'n_participants', 'n_trials']]
    (args.out / 'report.md').write_text('# Human-view threshold alignment\n\n'
        '[Ordinal agreement with human grades](ordinal_report.md)\n\n'
        f'Ratings 1–{args.max_acceptable_rating} define an acceptable change.\n\n'
        f'Ratings: {len(ratings)}; participants: {ratings.participant_id.nunique()}; catch trials excluded from fit: {not args.include_catch}.\n\n'
        'Cutoffs are fitted on training blocks and evaluated on held-out blocks. Participant-wise validation is added when multiple ratings are available. Region scores use stable primitive IDs, and this single scene requires independent validation before transfer.\n\n'
        + _df_to_markdown(summary, max_rows=len(summary)) + '\n', encoding='utf-8')
    print(f'Results: {args.out}', flush=True)


if __name__ == '__main__':
    main()

"""Compare saved optimization outputs on CPU without loading scenes or models."""
from __future__ import annotations

import argparse
from itertools import combinations
import json
from pathlib import Path

import numpy as np
import pandas as pd

from eval_framework.config import EvalConfig
from eval_framework.evaluation.saved_optimization import (
    CASE, THRESHOLDS, compare_checkpoints, convergence_from_trace, match_trajectories,
    summarize_convergence, summarize_threshold_sensitivity,
)
from eval_framework.metrics import build_selected_metrics
from eval_framework.reporting.report import _df_to_markdown


FOCUS_METHODS = ('Hard', 'Soft', 'SoftGrid', 'P-MSE', 'SE3-geo', 'MSE')
REPORT_METRICS = ['LPIPS', 'DINOv2', 'CLIP', 'IoU', 'Dice', 'Micro-IoU', 'depth_alignment',
                  'rot_deg', 'trans_m', 'logf', 'pose_success', 'valid_pose_success', 'view_valid']
DEPTH = {'depth_alignment': True, 'depth_alignment_2pct': True, 'depth_alignment_10pct': True,
         'surface_overlap': True, 'depth_correspondence_error': False}
POSE = {'rot_deg': False, 'trans_m': False, 'logf': False, 'pose_success': True, 'valid_pose_success': True,
        'view_valid': True}
DISPLAY = {'rot_deg': 'Rotation error (°)', 'trans_m': 'Translation error (m)', 'logf': 'Absolute log-focal error',
           'pose_success': 'Pose success', 'valid_pose_success': 'Pose success and valid view',
           'view_valid': 'Valid view rate', 'depth_alignment': 'Depth alignment'}


def _read_csv(path):
    return pd.read_csv(path, dtype={'scene': str, 'sample_uid': str}, low_memory=False)


def _read_json(path):
    return json.loads(path.read_text(encoding='utf-8')) if path.is_file() else {}


def _settings(path, dataset, data, requested, methods, steps, discarded):
    run = path.parent.parent
    config = _read_json(run / 'resolved_config.json')
    options = config.get('dataset_options', {}).get(dataset, {})
    record = _read_json(run / 'manifest.json').get('datasets', {}).get(dataset, {})
    status = _read_json(run / 'execution_status.json')
    tuning_path = path.with_name('optimization_tuning.csv')
    try:
        tuning = _read_csv(tuning_path) if tuning_path.is_file() else pd.DataFrame()
    except pd.errors.EmptyDataError:
        tuning = pd.DataFrame()
    tuning_selected = tuning.loc[tuning['selected']].reset_index(drop=True) if 'selected' in tuning else pd.DataFrame()
    revision = run / 'git_revision.txt'
    scenes = sorted(data['scene'].unique().tolist())
    return {
        'source': str(path), 'source_revision': revision.read_text().strip() if revision.is_file() else None,
        'dataset': dataset, 'split': options.get('split'), 'scenes': scenes,
        'configured_scenes': options.get('scenes', []), 'configured_max_scenes': options.get('max_scenes'),
        'tuning_scenes': options.get('tuning_scenes', []), 'tuning_status': record.get('tuning_status'),
        'n_selected_tuning_results': len(tuning_selected),
        'selected_tuning_optimizers': tuning_selected['optimizer'].tolist() if len(tuning_selected) else [],
        'dataset_status': record.get('status'), 'dataset_reason': record.get('reason'),
        'optimization_status': record.get('optimization_status'), 'saved_run_status': status.get('status'),
        'configured_steps': config.get('optimization', {}).get('steps'),
        'configured_optimizers': options.get('optimization_metrics') or config.get('optimization', {}).get('metrics', []),
        'requested_optimizers': list(requested), 'analyzed_optimizers': methods,
        'missing_requested_optimizers': [name for name in requested if name not in methods],
        'shared_steps': steps, 'n_matched_starts': len(data.drop_duplicates(CASE)),
        'n_start_ids_dropped_at_shared_steps': discarded, 'image_size': config.get('image_size'),
        'metric_checkpoints': config.get('metrics', {}).get('checkpoints', {}),
        'excluded_metrics': options.get('exclude_metrics', []),
        'threshold_min_max': {field: [float(data[field].min()), float(data[field].max())]
                              for field in THRESHOLDS if field in data},
    }


def _final_by_difficulty(cases):
    keys = ['metric', 'difficulty', 'optimizer']
    scene_values = cases.groupby([*keys, 'scene'], dropna=False)['score'].mean()
    table = scene_values.groupby(level=keys, dropna=False).agg(scene_mean='mean', n_scenes='size')
    table['n_starts'] = cases.groupby(keys, dropna=False).size()
    return table.reset_index()


def _disagreements(data, methods):
    """Keep concrete checkpoints whose evaluators prefer different methods."""
    evaluators = {'LPIPS': False, 'DINOv2': True, 'CLIP': True, 'IoU': True, 'Dice': True, 'Micro-IoU': True}
    names = [name for name in evaluators if name in data]
    columns = [*CASE, 'step', 'method_a', 'method_b', 'other_metric', 'lpips_a', 'lpips_b', 'other_a', 'other_b',
               'lpips_gain_a', 'other_gain_a']
    if 'LPIPS' not in names:
        return pd.DataFrame(columns=columns)
    scores = data.loc[data['view_valid'] & data['step'].gt(0)].set_index([*CASE, 'step', 'optimizer'])
    frames = []
    for a, b in combinations(methods, 2):
        pair = scores[names].unstack('optimizer').reindex(columns=pd.MultiIndex.from_product([names, [a, b]]))
        lpips_gain = pair['LPIPS'][b] - pair['LPIPS'][a]
        for name in names:
            if name == 'LPIPS':
                continue
            gain = pair[name][a] - pair[name][b]
            use = np.isfinite(lpips_gain) & np.isfinite(gain) & (lpips_gain * gain < 0)
            selected = pair.loc[use]
            if len(selected):
                frames.append(pd.DataFrame({'method_a': a, 'method_b': b, 'other_metric': name,
                                            'lpips_a': selected['LPIPS'][a], 'lpips_b': selected['LPIPS'][b],
                                            'other_a': selected[name][a], 'other_b': selected[name][b],
                                            'lpips_gain_a': lpips_gain[use], 'other_gain_a': gain[use]}).reset_index())
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=columns)


def _render_plots(out, label, summary, final, convergence, methods):
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator

    colors = dict(zip(methods, plt.get_cmap('tab10' if len(methods) <= 10 else 'tab20').colors))
    checkpoint_metrics = ['LPIPS', 'DINOv2', 'CLIP', 'Dice', 'depth_alignment', 'pose_success',
                          'rot_deg', 'trans_m', 'logf']
    fig, axes = plt.subplots(3, 3, figsize=(13, 9), layout='constrained')
    for ax, metric in zip(axes.flat, checkpoint_metrics):
        values = summary.loc[summary['metric'].eq(metric)]
        coverage = values['n_curve_starts'].max()
        ax.set_title(f'{DISPLAY.get(metric, metric)} · {coverage} common starts')
        if not coverage:
            ax.text(.5, .5, 'No shared finite curve', transform=ax.transAxes, ha='center', color='#526070')
            ax.set_xticks([])
            ax.set_yticks([])
            continue
        for method, group in values.groupby('optimizer', sort=False):
            ax.plot(group['step'], group['fixed_curve_scene_mean'], marker='o', ms=3, color=colors[method], label=method)
        ax.set_xlabel('Optimizer step')
        ax.xaxis.set_major_locator(MaxNLocator(integer=True, nbins=5))
        ax.grid(alpha=.22)
        if metric == 'pose_success':
            ax.set_ylim(-.04, 1.04)
    handles, labels = next((ax.get_legend_handles_labels() for ax in axes.flat if ax.lines), ([], []))
    fig.get_layout_engine().set(rect=(0, .08, 1, .92))
    fig.legend(handles, labels, loc='lower center', ncol=min(6, len(methods)))
    fig.suptitle(f'{label} · Checkpoint scores on fixed sets of shared starts\n'
                 'Means weight scenes equally; small cohorts can vary by evaluator')
    fig.savefig(out / 'checkpoint_curves.png', dpi=170)
    plt.close(fig)

    lpips = final.loc[final['metric'].eq('LPIPS')]
    if not lpips.empty:
        table = lpips.pivot(index=CASE, columns='optimizer', values='score').reindex(columns=methods)
        means = table.groupby(level='scene').mean().mean()
        fig, ax = plt.subplots(figsize=(max(8, len(methods) * .75), 4.8), layout='constrained')
        x = np.arange(len(methods))
        ax.plot(x, table.T.to_numpy(), color='#8b9aaa', alpha=.38, lw=1, marker='o', ms=3)
        ax.plot(x, means, marker='D', color='#125d79', lw=2, label='Mean with equal scene weight')
        ax.set_xticks(x, methods, rotation=28, ha='right')
        ax.set_ylabel('LPIPS ↓')
        ax.set_title(f'{label} · Final LPIPS on the same {len(table)} starts\nEach thin line connects one start')
        ax.grid(axis='y', alpha=.22)
        ax.legend()
        fig.savefig(out / 'final_lpips_paired.png', dpi=170)
        plt.close(fig)

    if not convergence.empty:
        _plot_convergence(out, label, convergence, colors)


def _plot_convergence(out, label, convergence, colors):
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter

    fig, axes = plt.subplots(1, 2, sharey=True, figsize=(11, 4.7), layout='constrained')
    for ax, field, title in zip(axes, ['first_hit_rate', 'stable_success_rate'],
                                ['First hit by this step', 'Within thresholds from this step to the end']):
        values = convergence.pivot(index='step', columns='optimizer', values=field)
        if {'Soft', 'SoftGrid'} <= set(values) and values['Soft'].equals(values['SoftGrid']):
            title += '\nSoft and SoftGrid overlap'
        for method, group in convergence.groupby('optimizer', sort=False):
            style = {'linewidth': 3, 'zorder': 3} if method == 'Soft' else {}
            if method == 'SoftGrid':
                style = {'linestyle': '--', 'linewidth': 1.6, 'zorder': 4}
            ax.step(group['step'], group[field], where='post', label=method, color=colors[method], **style)
        ax.set_title(title)
        ax.set_xlabel('Optimizer step')
        ax.set_ylim(-.04, 1.04)
        ax.yaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=0))
        ax.grid(alpha=.22)
    axes[0].set_ylabel('Percentage of shared starts')
    handles, labels = axes[0].get_legend_handles_labels()
    fig.get_layout_engine().set(rect=(0, .13, 1, .87))
    fig.legend(handles, labels, loc='lower center', ncol=min(6, len(colors)))
    fig.suptitle(f'{label} · Pose convergence from every saved optimizer step')
    fig.savefig(out / 'pose_convergence.png', dpi=170)
    plt.close(fig)


def analyze_dataset(path, out, requested, directions, require_view):
    trajectory = _read_csv(path)
    dataset, = trajectory['dataset'].unique()
    names = list(dict.fromkeys(trajectory['optimizer']))
    methods = [name for name in (names if requested == ['all'] else requested) if name in names and name != 'initial']
    data, steps, discarded = match_trajectories(trajectory, methods)
    if 'difficulty' not in data:
        data['difficulty'] = 'unspecified'
    out.mkdir()
    settings = _settings(path, dataset, data, requested, methods, steps, discarded)
    if requested == ['all']:
        settings['requested_optimizers'] = methods
        settings['missing_requested_optimizers'] = []
    summary, contrasts, final_cases = compare_checkpoints(data, steps, methods, directions, require_view)
    endpoint = summary.loc[summary['step'].eq(steps[-1])].copy()
    # Keep every selected case and all recorded evaluator columns available for audit.
    data.to_csv(out / 'matched_trajectory.csv', index=False)
    summary.to_csv(out / 'checkpoint_summary.csv', index=False)
    endpoint.to_csv(out / 'final_summary.csv', index=False)
    final_cases.to_csv(out / 'final_case_scores.csv', index=False)
    _final_by_difficulty(final_cases).to_csv(out / 'final_by_difficulty.csv', index=False)
    contrasts.to_csv(out / 'paired_differences.csv', index=False)
    _disagreements(data, methods).to_csv(out / 'metric_disagreements.csv', index=False)
    method_fields = [c for c in ['optimizer', 'loss_key', 'learning_rate', 'image_guard'] if c in data]
    method_settings = data[method_fields].drop_duplicates()
    method_settings.to_csv(out / 'optimizer_settings.csv', index=False)

    cases = convergence = pd.DataFrame()
    dense = path.with_name('optimization_objective_trace.csv')
    if dense.is_file():
        trace = _read_csv(dense)
        settings['dense_pose_source'] = 'saved flags' if 'pose_success' in trace else 'saved errors and pose thresholds'
        cases, convergence = convergence_from_trace(trace, data, steps, methods)
    if not cases.empty:
        cases.to_csv(out / 'convergence_cases.csv', index=False)
        convergence.to_csv(out / 'convergence_curves.csv', index=False)
        summarize_convergence(cases).to_csv(out / 'convergence_summary.csv', index=False)
    thresholds = path.with_name('optimization_thresholds.csv')
    if thresholds.is_file():
        summarize_threshold_sensitivity(_read_csv(thresholds), data, methods).to_csv(
            out / 'pose_threshold_sensitivity.csv', index=False)
    settings['n_dense_convergence_starts'] = len(cases.drop_duplicates(CASE)) if not cases.empty else 0
    settings['missing_final_metrics'] = endpoint.groupby('metric')['n_shared_finite'].max().loc[lambda n: n.eq(0)].index.tolist()
    (out / 'input_coverage.json').write_text(json.dumps(settings, indent=2) + '\n', encoding='utf-8')
    label = {'synth': 'Synthetic', 'hssd': 'HSSD', 'intergs': 'InteriorGS'}.get(dataset, dataset)
    _render_plots(out, label, summary, final_cases, convergence, methods)
    table = endpoint.loc[endpoint['metric'].isin(REPORT_METRICS)].pivot(
        index='optimizer', columns='metric', values='scene_mean').reindex(index=methods, columns=REPORT_METRICS)
    report = [
        f'# {label} · Saved optimization comparison',
        f'{settings["n_matched_starts"]} shared starts in {len(settings["scenes"])} scenes. '
        f'Common checkpoints are {", ".join(map(str, steps))}.',
        'Final means weight scenes equally and use the same finite cases for each evaluator. '
        'Metric-specific denominators and missing scores are recorded in the CSV. '
        'Pose success uses the saved rotation, translation and log-focal thresholds.',
        '[Run provenance and coverage](input_coverage.json) · [Final scores and coverage](final_summary.csv) · '
        '[All checkpoints](checkpoint_summary.csv) · [Per-start final scores](final_case_scores.csv) · '
        '[Paired differences](paired_differences.csv) · [Case-level evaluator disagreements](metric_disagreements.csv)',
        '## Final checkpoint', _df_to_markdown(table.reset_index()),
        '## Optimizer settings', _df_to_markdown(method_settings),
        '![Fixed-cohort checkpoint curves](checkpoint_curves.png)',
    ]
    if (out / 'final_lpips_paired.png').is_file():
        report.append('![Final LPIPS on matched starts](final_lpips_paired.png)')
    if not cases.empty:
        report.append('[Matched recovery counts and convergence times](convergence_summary.csv)')
        report.append('![First hit and stable convergence](pose_convergence.png)')
    if thresholds.is_file():
        report.append('[Pose success under half, default and double thresholds](pose_threshold_sensitivity.csv)')
    (out / 'report.md').write_text('\n\n'.join(report) + '\n', encoding='utf-8')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--trajectory', nargs='+', type=Path, required=True, help='One trajectory CSV per dataset')
    parser.add_argument('--out', type=Path, required=True, help='Fresh output directory')
    parser.add_argument('--methods', nargs='+', default=list(FOCUS_METHODS), help='Loss names, or all')
    args = parser.parse_args()
    if len(set(args.methods)) != len(args.methods) or ('all' in args.methods and args.methods != ['all']):
        parser.error('Choose unique optimizer names, or use all')

    specs = [metric.spec for metric in build_selected_metrics(EvalConfig())]
    directions = {**POSE, **DEPTH, **{spec.name: spec.higher_is_better for spec in specs}}
    require_view = set(DEPTH) | {spec.name for spec in specs if spec.category != 'geometric'}
    args.out.mkdir(parents=True)
    reports = []
    for path in args.trajectory:
        dataset, = pd.read_csv(path, usecols=['dataset'])['dataset'].unique()
        analyze_dataset(path, args.out / dataset, args.methods, directions, require_view)
        reports.append(f'- [{dataset}]({dataset}/report.md)')
    (args.out / 'report.md').write_text('# Saved optimization analysis\n\n' + '\n'.join(reports) + '\n', encoding='utf-8')
    print(f'Results: {args.out}', flush=True)


if __name__ == '__main__':
    main()

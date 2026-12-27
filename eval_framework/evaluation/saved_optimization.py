"""Paired CPU analysis of saved optimizer trajectories."""
from __future__ import annotations

from itertools import combinations

import numpy as np
import pandas as pd


CASE = ['scene', 'sample_uid']
THRESHOLDS = ['rotation_threshold_deg', 'translation_threshold_m', 'log_focal_threshold']


def match_trajectories(trajectory, methods):
    """Keep the same start/target IDs at every shared checkpoint and verify the start."""
    data = trajectory.loc[trajectory['optimizer'].isin(methods)].copy()
    if data.duplicated([*CASE, 'step', 'optimizer']).any():
        raise ValueError('Duplicate optimizer, case and checkpoint in saved trajectory')
    step_sets = data.groupby('optimizer')['step'].agg(set)
    if len(step_sets) < 2:
        raise ValueError('At least two recorded optimizers are required')
    steps = sorted(set.intersection(*step_sets))
    if len(steps) < 2 or steps[0] != 0:
        raise ValueError('At least two common checkpoints including step 0 are required')
    data = data.loc[data['step'].isin(steps)]
    sizes = data.groupby(CASE).size()
    complete = sizes[sizes.eq(len(steps) * len(methods))].index
    data = data.loc[pd.MultiIndex.from_frame(data[CASE]).isin(complete)].copy()
    if data.empty:
        raise ValueError('No common starts with all methods present at all shared checkpoints')
    # Saved camera fields are available in modern runs. Legacy tables still carry the pose errors.
    start_fields = [c for c in data if c.startswith('camera_')]
    start_fields += [c for c in ['rot_deg', 'trans_m', 'logf', 'view_valid'] if c in data]
    starts = data.loc[data['step'].eq(0)]
    initial = trajectory.loc[trajectory['optimizer'].eq('initial') & trajectory['step'].eq(0)]
    initial = initial.loc[pd.MultiIndex.from_frame(initial[CASE]).isin(complete)]
    if pd.concat([starts, initial]).groupby(CASE)[start_fields].nunique(dropna=False).gt(1).any().any():
        raise ValueError('Selected methods do not share the same initial camera')
    fixed_fields = [c for c in [*THRESHOLDS, 'difficulty', 'target_view_file'] if c in data]
    if data.groupby(CASE)[fixed_fields].nunique(dropna=False).gt(1).any().any():
        raise ValueError('Target identifiers, difficulty or pose thresholds change within a case')
    return data, steps, len(sizes) - len(complete)


def _scene_means(values):
    return values.groupby(level='scene').mean()


def _bootstrap_scene_mean(delta, replicates=1000):
    means = _scene_means(delta).to_numpy()
    if len(means) < 2:
        return np.nan, np.nan
    draws = np.random.default_rng(0).integers(len(means), size=(replicates, len(means)))
    return tuple(np.quantile(means[draws].mean(axis=1), [.025, .975]))


def _metrics_row(metric, step, method, values, start, n_finite, support, higher, curve_mean):
    mean = _scene_means(values).mean()
    improvement = (values - start) * (1 if higher else -1)
    return {'metric': metric, 'step': step, 'optimizer': method, 'higher_is_better': higher,
            'n_matched_starts': support, 'n_finite_method': n_finite, 'n_shared_finite': len(values),
            'n_scenes': values.index.get_level_values('scene').nunique(), 'scene_mean': mean,
            'sample_median': values.median(), 'mean_improvement_from_start': _scene_means(improvement).mean(),
            'n_start_comparable': improvement.count(), 'fixed_curve_scene_mean': curve_mean}


def compare_checkpoints(data, steps, methods, directions, require_view):
    """Summarize common finite scores and fixed-cohort learning curves separately."""
    data = data.copy()
    data['valid_pose_success'] = (data['pose_success'].eq(1) & data['view_valid']).astype(float)
    arranged = data.set_index([*CASE, 'step', 'optimizer']).sort_index()
    report, contrasts, final_cases = [], [], []
    for metric, higher in directions.items():
        scores = pd.to_numeric(arranged[metric], errors='raise').astype(float) if metric in arranged else pd.Series(
            np.nan, index=arranged.index)
        if metric in require_view:
            scores = scores.where(arranged['view_valid'])
        matrix = scores.where(np.isfinite(scores)).unstack(['step', 'optimizer'])
        fixed = matrix.dropna()
        start = matrix[0]
        for step in steps:
            at_step = matrix[step]
            paired = at_step.dropna()
            for method in methods:
                values = paired[method]
                start_values = start[method].reindex(values.index)
                report.append(_metrics_row(metric, step, method, values, start_values, at_step[method].count(),
                                           len(at_step), higher, _scene_means(fixed[step][method]).mean()))
            if paired.empty:
                continue
            for a, b in combinations(methods, 2):
                delta = (paired[a] - paired[b]) * (1 if higher else -1)
                low, high = _bootstrap_scene_mean(delta)
                contrasts.append({'metric': metric, 'step': step, 'method_a': a, 'method_b': b,
                                  'mean_gain_a': _scene_means(delta).mean(), 'ci_low': low, 'ci_high': high,
                                  'a_wins': int(delta.gt(0).sum()), 'ties': int(delta.eq(0).sum()),
                                  'b_wins': int(delta.lt(0).sum()), 'n_scenes': delta.index.get_level_values('scene').nunique(),
                                  'n_starts': len(delta)})
            if step == steps[-1]:
                final = paired.copy()
                final['difficulty'] = data.drop_duplicates(CASE).set_index(CASE)['difficulty']
                final = final.reset_index().melt([*CASE, 'difficulty'], methods, var_name='optimizer', value_name='score')
                final_cases.append(final.assign(metric=metric, higher_is_better=higher))
        for row in report[-len(steps) * len(methods):]:
            row['n_curve_starts'] = len(fixed)
    summary = pd.DataFrame(report)
    order_score = summary['scene_mean'].where(summary['higher_is_better'], -summary['scene_mean'])
    summary['rank'] = order_score.groupby([summary['step'], summary['metric']]).rank(ascending=False, method='min')
    return summary, pd.DataFrame(contrasts), pd.concat(final_cases, ignore_index=True)


def convergence_from_trace(trace, data, steps, methods):
    """Use every recorded optimizer step to find first and persistent pose success."""
    selected = data.drop_duplicates([*CASE, 'optimizer'])[[*CASE, 'optimizer', 'difficulty']]
    relevant = trace.merge(selected, on=[*CASE, 'optimizer'], how='inner', validate='many_to_one')
    if 'pose_success' not in relevant:
        # Older archives carry every error sample and save the thresholds alongside the checkpoints.
        limits = data.drop_duplicates(CASE)[[*CASE, *THRESHOLDS]]
        relevant = relevant.merge(limits, on=CASE, validate='many_to_one', suffixes=('_trace', ''))
        errors = relevant[['rot_deg', 'trans_m', 'logf']].to_numpy(dtype=float)
        thresholds = relevant[THRESHOLDS].to_numpy(dtype=float)
        relevant['pose_success'] = np.where(np.isfinite(errors).all(axis=1),
                                            (errors < thresholds).all(axis=1).astype(float), np.nan)
    ids = [*CASE, 'optimizer']
    if relevant.duplicated([*ids, 'step']).any():
        raise ValueError('Duplicate optimizer step in dense pose trace')
    last_step = steps[-1]
    relevant = relevant.loc[relevant['step'].between(0, last_step)]
    poses = relevant.pivot(index=ids, columns='step', values='pose_success').reindex(
        index=pd.MultiIndex.from_frame(selected[ids]), columns=range(last_step + 1))
    complete = poses.dropna()
    sizes = complete.groupby(level=CASE).size()
    complete = complete.loc[complete.index.droplevel('optimizer').isin(sizes[sizes.eq(len(methods))].index)]
    if complete.empty:
        return pd.DataFrame(), pd.DataFrame()
    if not complete.isin([True, False]).all().all():
        raise ValueError('Dense trace pose_success must contain boolean or 0/1 values')
    success = complete.to_numpy(dtype=bool)
    snapshots = data.set_index([*ids, 'step'])['pose_success'].unstack('step').loc[complete.index, steps]
    if not snapshots.eq(complete[steps]).all().all():
        raise ValueError('Dense and checkpoint pose success disagree on the analyzed cohort')
    stable = np.logical_and.accumulate(success[:, ::-1], axis=1)[:, ::-1]
    cases = complete.index.to_frame(index=False).assign(
        initial_pose_success=success[:, 0], final_pose_success=success[:, -1],
        first_hit_step=np.where(success.any(axis=1), success.argmax(axis=1), np.nan),
        stable_step=np.where(stable.any(axis=1), stable.argmax(axis=1), np.nan),
    )
    curves = []
    for method in methods:
        mask = cases['optimizer'].eq(method).to_numpy()
        if mask.any():
            curves.append(pd.DataFrame({'optimizer': method, 'step': complete.columns, 'n_starts': mask.sum(),
                                       'pose_success_rate': success[mask].mean(axis=0),
                                       'first_hit_rate': np.logical_or.accumulate(success[mask], axis=1).mean(axis=0),
                                       'stable_success_rate': stable[mask].mean(axis=0)}))
    return cases.merge(selected, on=ids, validate='one_to_one'), pd.concat(curves, ignore_index=True)


def summarize_convergence(cases):
    """Report recovery separately from maintenance, using a common success cohort for times."""
    outcomes = cases.pivot(index=CASE, columns='optimizer', values='stable_step')
    common = outcomes.dropna()
    initial = cases.drop_duplicates(CASE).set_index(CASE)['initial_pose_success']
    common_new = common.loc[~initial.reindex(common.index)]
    rows = []
    for method, group in cases.groupby('optimizer', sort=False):
        started_outside = ~group['initial_pose_success']
        recovered = group.loc[started_outside & group['final_pose_success']]
        rows.append({
            'optimizer': method, 'n_starts': len(group), 'n_initial_success': int((~started_outside).sum()),
            'n_final_success': int(group['final_pose_success'].sum()),
            'n_initial_failures': int(started_outside.sum()), 'n_new_recoveries': len(recovered),
            'n_lost_initial_success': int((~started_outside & ~group['final_pose_success']).sum()),
            'median_first_hit_newly_recovered': recovered['first_hit_step'].median(),
            'median_stable_step_newly_recovered': recovered['stable_step'].median(),
            'n_common_recovered': len(common_new),
            'median_stable_step_common_recovered': common_new[method].median(),
        })
    return pd.DataFrame(rows)


def summarize_threshold_sensitivity(thresholds, data, methods):
    """Use the benchmark's saved threshold sweeps on the same starts."""
    selected = data.drop_duplicates([*CASE, 'optimizer'])[[*CASE, 'optimizer']]
    relevant = thresholds.merge(selected, on=[*CASE, 'optimizer'], validate='many_to_one')
    rows = []
    for multiplier, group in relevant.groupby('threshold_multiplier'):
        values = group.pivot(index=CASE, columns='optimizer', values='pose_success').reindex(columns=methods).dropna()
        for method in methods:
            score = values[method].astype(float)
            rows.append({'threshold_multiplier': multiplier, 'optimizer': method, 'n_starts': len(score),
                         'n_success': int(score.sum()), 'scene_mean_success': _scene_means(score).mean()})
    return pd.DataFrame(rows)

"""Prepare and score blinded comparisons of saved optimizer views."""
from __future__ import annotations

from collections import Counter
from itertools import combinations
import json
from pathlib import Path
import random

import numpy as np
import pandas as pd


METRICS = {'LPIPS': False, 'Dice': True, 'IoU': True, 'DINOv2': True}
FOCUS = ('Hard', 'Soft', 'SoftGrid', 'P-MSE', 'SE3-geo', 'MSE')
PAIRS = (('Soft', 'MSE'), ('SoftGrid', 'P-MSE'), ('SoftGrid', 'SE3-geo'),
         ('SoftGrid', 'Hard'), ('Soft', 'SoftGrid'))
CAMERA_SHAPES = {'K': (3, 3), 'R': (3, 3), 't': (3,)}
CASE = ['scene', 'sample_uid']


def _read(path):
    return pd.read_csv(path, dtype={'scene': str, 'sample_uid': str}, low_memory=False)


def _camera(row, prefix):
    camera = {key: np.asarray([row[f'{prefix}_{key}_{i}'] for i in range(np.prod(shape))],
                             dtype=np.float64).reshape(shape) for key, shape in CAMERA_SHAPES.items()}
    if not all(np.isfinite(v).all() for v in camera.values()) or min(camera['K'][0, 0], camera['K'][1, 1]) <= 0:
        raise ValueError(f'Invalid {prefix} for {row["sample_uid"]}')
    return camera


def _check_pose(row, camera, target, unit):
    rel = camera['R'].T @ target['R']
    vee = np.array([rel[2, 1] - rel[1, 2], rel[0, 2] - rel[2, 0], rel[1, 0] - rel[0, 1]]) / 2
    theta = np.rad2deg(np.arctan2(np.sqrt(vee @ vee + 1e-12), (np.trace(rel) - 1) / 2))
    translation = np.linalg.norm(camera['t'] - target['t']) / unit
    focal = np.max(np.abs(np.log(np.diag(camera['K'])[:2]) - np.log(np.diag(target['K'])[:2])))
    recorded = row[['rot_deg', 'trans_m', 'logf']].to_numpy(dtype=float)
    if not np.allclose([theta, translation, focal], recorded, rtol=2e-5, atol=[2e-4, 2e-6, 2e-6]):
        raise ValueError(f'Target/camera do not reproduce the saved pose errors for {row["sample_uid"]}, step {row["step"]}')


def _score(row, metric):
    value = row.get(metric)
    return float(value) if value is not None and np.isfinite(value) else None


def metric_preference(a, b, higher, tolerance=1e-8):
    if a is None or b is None:
        return ''
    gain_a = (a - b) * (1 if higher else -1)
    return 'tie' if abs(gain_a) <= tolerance else ('A' if gain_a > 0 else 'B')


def _candidate_trials(cases, methods):
    pairs = [pair for pair in PAIRS if set(pair) <= set(methods)] or list(combinations(methods, 2))
    for case in cases:
        for step in case['steps']:
            by_method = {view['method']: view for view in step['outputs'] if view['view']}
            for a, b in pairs:
                if a not in by_method or b not in by_method:
                    continue
                av, bv = by_method[a], by_method[b]
                preferences = {m: metric_preference(av['scores'][m], bv['scores'][m], direction)
                               for m, direction in METRICS.items()}
                lpips = preferences['LPIPS']
                others = {p for name, p in preferences.items() if name != 'LPIPS' and p in ('A', 'B')}
                if lpips in ('A', 'B') and others:
                    yield {'case': case['id'], 'scene': case['scene'], 'sample_uid': case['sample_uid'],
                           'difficulty': case['difficulty'], 'step': step['step'], 'a': a, 'b': b,
                           'stratum': 'disagreement' if others - {lpips} else 'agreement'}


def _is_exemplar(trial):
    return (trial['sample_uid'], trial['step'], trial['a'], trial['b']) == ('synth_s11_023', 120, 'SoftGrid', 'P-MSE')


def _select_cases(pool, count, rng):
    by_case = {}
    for trial in pool:
        by_case.setdefault(trial['case'], []).append(trial)
    remaining = list(by_case)
    rng.shuffle(remaining)
    exemplar = next((trial['case'] for trial in pool if _is_exemplar(trial)), None)
    selected, scenes, difficulties = [], Counter(), Counter()
    while remaining and len(selected) < count:
        def priority(case):
            trial = by_case[case][0]
            coverage = {(x['a'], x['b']) for x in by_case[case]}
            strata = {x['stratum'] for x in by_case[case]}
            return (-scenes[trial['scene']], -difficulties[trial['difficulty']], len(strata), len(coverage))

        case = exemplar if exemplar is not None else max(remaining, key=priority)
        exemplar = None
        selected.append(case)
        remaining.remove(case)
        scenes[by_case[case][0]['scene']] += 1
        difficulties[by_case[case][0]['difficulty']] += 1
    return [trial for trial in pool if trial['case'] in selected]


def _select_trials(pool, count, rng):
    rng.shuffle(pool)
    selected, scenes, pairs, difficulties, starts, strata = [], Counter(), Counter(), Counter(), Counter(), Counter()
    exemplar = next((t for t in pool if _is_exemplar(t)), None)
    while pool and len(selected) < count:
        item = exemplar if exemplar is not None else min(pool, key=lambda x: (
            strata[x['stratum']], pairs[(x['a'], x['b'])], scenes[x['scene']],
            starts[x['case']], difficulties[x['difficulty']],
        ))
        exemplar = None
        selected.append(item)
        scenes[item['scene']] += 1
        pairs[item['a'], item['b']] += 1
        starts[item['case']] += 1
        difficulties[item['difficulty']] += 1
        strata[item['stratum']] += 1
        pool = [x for x in pool if (x['case'], x['a'], x['b']) != (item['case'], item['a'], item['b'])]
    return selected


def plan_review(paths, n_trials, seed, methods=FOCUS, max_cases=4):
    """Use archived camera rows and select at most one checkpoint per case/optimizer pair."""
    rng = random.Random(seed)
    plan = {'version': 1, 'seed': seed, 'datasets': {}, 'cases': [], 'views': {}, 'trials': []}
    for path in paths:
        path = Path(path)
        trajectory = _read(path)
        dataset, = trajectory['dataset'].unique()
        if dataset in plan['datasets'] or not trajectory['view_valid'].isin([True, False]).all():
            raise ValueError(f'Duplicate dataset or invalid view_valid in {path}')
        paired = _read(path.with_name('paired_cameras.csv')).set_index(CASE, verify_integrity=True)
        run = path.parent.parent
        config = json.loads((run / 'resolved_config.json').read_text())
        revision = (run / 'git_revision.txt').read_text().strip()
        options = config.get('dataset_options', {}).get(dataset, {})
        names = [name for name in methods if name in set(trajectory['optimizer'])]
        if len(names) < 2:
            raise ValueError(f'{path} needs at least two of the selected Losses')
        plan['datasets'][dataset] = {'revision': revision, 'image_size': config['image_size'],
                                     'split': options.get('split', 'test'), 'mode': options.get('mode', 'auto'),
                                     'methods': names, 'source': str(path)}
        by_camera, cases = {}, []

        def view(scene, camera, archive):
            key = scene, *(v.astype(np.float32).tobytes() for v in camera.values())
            if key not in by_camera:
                vid = f'v{len(plan["views"]) + 1:05d}'
                by_camera[key] = vid
                plan['views'][vid] = {'dataset': dataset, 'scene': scene,
                                      'camera': {k: v.tolist() for k, v in camera.items()}}
            vid = by_camera[key]
            if pd.notna(archive):
                plan['views'][vid].setdefault('archived_views', [])
                if str(archive) not in plan['views'][vid]['archived_views']:
                    plan['views'][vid]['archived_views'].append(str(archive))
            return vid

        for (scene, uid), group in trajectory.groupby(CASE, sort=True):
            group = group.set_index(['optimizer', 'step'], verify_integrity=True)
            if ('initial', 0) not in group.index or not set(names) <= set(group.index.get_level_values(0)):
                continue
            start = group.loc[('initial', 0)]
            if not start['view_valid']:
                continue
            start = start.copy()
            start['sample_uid'], start['step'] = uid, 0
            reference = paired.loc[(scene, uid)]
            unit = float(reference['scene_units_per_metre'])
            if not np.isfinite(unit) or unit <= 0:
                raise ValueError(f'Invalid scene scale for {uid}')
            target, initial = _camera(reference, 'target'), _camera(start, 'camera')
            _check_pose(start, initial, target, unit)
            for k, v in _camera(reference, 'candidate').items():
                if not np.allclose(initial[k], v, rtol=1e-6, atol=1e-6):
                    raise ValueError(f'Optimization and paired cameras disagree on the initial camera for {uid}')
            methods_at = [group.loc[name] for name in names]
            steps = sorted(set.intersection(*(set(df.index) for df in methods_at)))
            case = {'id': f'{dataset}/{scene}/{uid}', 'dataset': dataset, 'scene': scene, 'sample_uid': uid,
                    'difficulty': str(start.get('difficulty', 'unknown')),
                    'target': view(scene, target, start.get('target_view_file')),
                    'initial': view(scene, initial, start.get('candidate_view_file')),
                    'initial_scores': {m: _score(start, m) for m in ['MSE', *METRICS]}, 'steps': []}
            target_paths = group['target_view_file'].dropna().unique() if 'target_view_file' in group else []
            if len(target_paths) > 1:
                raise ValueError(f'Inconsistent reference views across the trajectory for {uid}')
            if len(target_paths):
                view(scene, target, target_paths[0])
            for step in steps:
                outputs = []
                for name in names:
                    row = group.loc[(name, step)].copy()
                    row['sample_uid'], row['step'] = uid, step
                    vid = None
                    if row['view_valid']:
                        camera = _camera(row, 'camera')
                        _check_pose(row, camera, target, unit)
                        if step == 0 and not all(np.allclose(camera[k], initial[k], rtol=1e-6, atol=1e-6)
                                                 for k in initial):
                            raise ValueError(f'{name} has a different start for {uid}')
                        vid = view(scene, camera, row.get('candidate_view_file'))
                    outputs.append({'method': name, 'view': vid, 'loss_key': str(row.get('loss_key', name)),
                                    'scores': {m: _score(row, m) if vid else None for m in ['MSE', *METRICS]}})
                case['steps'].append({'step': int(step), 'outputs': outputs})
            cases.append(case)
        pool = list(_candidate_trials(cases, names))
        trials = _select_trials(_select_cases(pool, max_cases, rng), n_trials, rng)
        if not trials:
            raise ValueError(f'No valid paired comparisons with LPIPS and a second evaluator in {path}')
        ids = {trial['case'] for trial in trials}
        plan['cases'].extend(case for case in cases if case['id'] in ids)
        plan['trials'].extend(trials)
        plan['datasets'][dataset]['n_assigned_trials'] = len(trials)
        plan['datasets'][dataset]['n_eligible_trials'] = len(pool)

    active_views = set()
    for case in plan['cases']:
        active_views.update([case['target'], case['initial']])
        active_views.update(v['view'] for step in case['steps'] for v in step['outputs'] if v['view'])
    plan['views'] = {key: view for key, view in plan['views'].items() if key in active_views}
    rng.shuffle(plan['trials'])
    for i, trial in enumerate(plan['trials'], 1):
        trial['id'] = f'T{i:03d}'
        if rng.randrange(2):
            trial['a'], trial['b'] = trial['b'], trial['a']
    return plan


def score_review(key_path, rating_paths):
    """Return decoded votes and per-rater metric agreement; keep human ties explicit."""
    key = pd.read_csv(key_path, dtype=str, keep_default_na=False).set_index('trial_id', verify_integrity=True)
    study_id, = key['study_id'].unique()
    votes = pd.concat([pd.read_csv(path, dtype=str, keep_default_na=False) for path in rating_paths], ignore_index=True)
    fields = ['study_id', 'participant_id', 'trial_id', 'choice']
    if votes.empty or not set(fields) <= set(votes.columns):
        raise ValueError('Provide nonempty CSV exports from the blind review')
    votes = votes[fields].copy()
    votes['participant_id'] = votes['participant_id'].str.strip()
    if (not votes['study_id'].eq(study_id).all() or not votes.trial_id.isin(key.index).all()
            or not votes['choice'].isin(['A', 'B', 'tie']).all()
            or not votes['participant_id'].str.fullmatch(r'[\w-]{1,40}').all()
            or votes.duplicated(['participant_id', 'trial_id']).any()):
        raise ValueError('Study ID, participant, trial, choice, or duplicate vote is invalid')
    decoded = votes.merge(key.reset_index(), on=['trial_id', 'study_id'], validate='many_to_one')
    decoded['preferred_loss'] = np.select([decoded.choice.eq('A'), decoded.choice.eq('B')],
                                          [decoded.loss_a, decoded.loss_b], default='tie')
    rows = []
    for (dataset, participant), group in decoded.groupby(['dataset', 'participant_id']):
        for stratum, part in [('all', group), *group.groupby('stratum')]:
            for metric in METRICS:
                choice, model = part['choice'], part[f'{metric}_choice']
                available = model.ne('')
                decisive = choice.ne('tie') & available
                credit = model.eq(choice).astype(float).where(model.ne('tie'), .5)
                rows.append({'dataset': dataset, 'participant_id': participant, 'stratum': stratum, 'metric': metric,
                             'n_votes': len(part), 'n_human_ties': int(choice.eq('tie').sum()),
                             'n_decisive_covered': int(decisive.sum()), 'n_scored': int(available.sum()),
                             'decisive_agreement': credit[decisive].mean(),
                             'three_way_agreement': model[available].eq(choice[available]).mean()})
    return decoded, pd.DataFrame(rows)

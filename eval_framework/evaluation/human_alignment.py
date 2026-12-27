"""Calibrate view-similarity decision thresholds against ordinal human ratings."""
from __future__ import annotations

from itertools import combinations
from pathlib import Path
import json
from typing import Dict

import numpy as np
import pandas as pd
from scipy.stats import spearmanr


DELTA_COLUMNS = ('tx_cm', 'ty_cm', 'tz_cm', 'yaw_deg', 'pitch_deg', 'roll_deg', 'f_pct')


def load_study_ratings(paths, metadata):
    """One exported CSV per participant; validate each stimulus against the study renderer."""
    paths = [Path(path) for path in paths]
    if len({path.resolve() for path in paths}) != len(paths):
        raise ValueError("Each participant CSV must be supplied only once")
    trials = {item['trial']: item for item in metadata['trials']}
    modes = {signature: mode for mode, signature in metadata['signatures'].items()}
    rows = []
    for i, path in enumerate(paths):
        path = Path(path)
        frame = pd.read_csv(path, dtype={'tester': str, 'sig': str})
        required = {'trial', 'tester', 'block', 'level', 'combo', 'n_params', 'rating', 'rt_sec', 'sig', *DELTA_COLUMNS}
        if missing := required - set(frame):
            raise ValueError(f'{path.name}: missing columns {sorted(missing)}')
        for column in ('trial', 'rating', 'block', 'level', 'n_params', 'rt_sec', *DELTA_COLUMNS):
            frame[column] = pd.to_numeric(frame[column], errors='raise')
            if not np.isfinite(frame[column]).all():
                raise ValueError(f'{path.name}: missing/nonfinite {column}')
        if not frame.rating.isin([1, 2, 3, 4]).all() or (frame.rt_sec < 0).any():
            raise ValueError(f'{path.name}: invalid rating or response time')
        if not frame.sig.isin(modes).all():
            raise ValueError(f'{path.name}: study signature does not match the supplied HTML')
        if frame[['tester', 'sig', 'trial']].duplicated().any():
            raise ValueError(f'{path.name}: duplicate ratings for the same trial')
        for row in frame.itertuples(index=False):
            trial = trials.get(row.trial)
            if trial is None or row.block != trial['block'] or row.combo != trial['combo'] or row.n_params != trial['n_params']:
                raise ValueError(f'{path.name}: trial {row.trial} has incompatible metadata')
            if not np.allclose([getattr(row, col) for col in DELTA_COLUMNS], trial['delta'], rtol=1e-8, atol=1e-8):
                raise ValueError(f'{path.name}: perturbation mismatch at trial {row.trial}')
            if not np.isclose(row.level, trial['level'], atol=1e-8):
                raise ValueError(f'{path.name}: trial {row.trial} has an incompatible level')
        # Filenames distinguish participants even when the HTML sanitizes their names identically.
        frame['participant_id'] = f'{i + 1:02d}_{path.stem}_' + frame.tester.fillna('anonymous')
        frame['presentation_mode'] = frame.sig.map(modes)
        frame['rating_file'] = path.name
        frame['trial'] = frame.trial.astype(int)
        frame['rating'] = frame.rating.astype(int)
        frame['catch_trial'] = frame.n_params == 0
        rows.append(frame)
    if not rows:
        raise ValueError('Provide at least one rating CSV')
    return pd.concat(rows, ignore_index=True)


def _binary_stats(probability, predicted):
    probability, predicted = np.asarray(probability, float), np.asarray(predicted, bool)
    positive, negative = probability.sum(), (1 - probability).sum()
    if positive <= 0 or negative <= 0:
        return {'balanced_accuracy': np.nan, 'false_accept_rate': np.nan, 'false_reject_rate': np.nan}
    tpr = probability[predicted].sum() / positive
    fpr = (1 - probability[predicted]).sum() / negative
    return {'balanced_accuracy': float((tpr + 1 - fpr) / 2), 'false_accept_rate': float(fpr),
            'false_reject_rate': float(1 - tpr)}


def fit_threshold(scores, probability, higher_is_better):
    """Choose a single score cutoff maximizing balanced accuracy against human votes.

    Equal trial weights are retained even when the number of ratings varies. Ties in
    balanced accuracy favor the stricter acceptance cutoff.
    """
    scores = np.asarray(scores, dtype=float)
    probability = np.asarray(probability, dtype=float)
    if not len(scores) or probability.sum() <= 0 or (1 - probability).sum() <= 0:
        return None
    distance = -scores if higher_is_better else scores
    order = np.argsort(distance, kind='stable')
    sorted_distance, p = distance[order], probability[order]
    splits = np.r_[0, np.flatnonzero(np.diff(sorted_distance)) + 1, len(p)]
    tpr = np.r_[0., np.cumsum(p)][splits] / p.sum()
    fpr = np.r_[0., np.cumsum(1 - p)][splits] / (1 - p).sum()
    accuracy = (tpr + 1 - fpr) / 2
    best = int(splits[np.flatnonzero(np.isclose(accuracy, accuracy.max(), atol=1e-12, rtol=0))[0]])
    if best == 0:
        cutoff = np.nextafter(sorted_distance[0], -np.inf)
    elif best == len(p):
        cutoff = sorted_distance[-1]
    else:
        cutoff = sorted_distance[best - 1] + (sorted_distance[best] - sorted_distance[best - 1]) / 2
    threshold = -cutoff if higher_is_better else cutoff
    return float(threshold), _binary_stats(probability, distance <= cutoff)


def _weighted_auc(scores, probability, higher_is_better):
    similarity = scores if higher_is_better else -scores
    group = pd.DataFrame({'score': similarity, 'positive': probability, 'negative': 1 - probability}).groupby('score').sum()
    pos, neg = group.positive.to_numpy(), group.negative.to_numpy()
    denom = pos.sum() * neg.sum()
    return float((pos * (np.cumsum(neg) - neg / 2)).sum() / denom) if denom else np.nan


def _predict(scores, threshold, higher_is_better):
    return scores >= threshold if higher_is_better else scores <= threshold


def aggregate_votes(ratings, cutoff):
    """Join all ratings of a stimulus, preserving split block and uncertainty."""
    voted = ratings.assign(acceptable=(ratings.rating <= cutoff).astype(float))
    return voted.groupby(['trial', 'block'], as_index=False).agg(
        probability=('acceptable', 'mean'), n_ratings=('rating', 'size'), mean_rating=('rating', 'mean'),
        median_rating=('rating', 'median'), catch_trial=('catch_trial', 'first'))


def calibrate_metrics(ratings, scores, metric_directions: Dict[str, bool], max_acceptable_rating=2,
                      bootstrap_reps=300, seed=0, expected_participants=4, include_catch=False):
    """Fit three independent ordinal boundaries with leave-one-block-out validation.

    By default unchanged catch trials are retained for quality analysis but excluded
    from calibration, since they test response reliability rather than a new view.
    """
    if max_acceptable_rating not in {1, 2, 3}:
        raise ValueError('max_acceptable_rating must be 1, 2, or 3')
    if scores.trial.duplicated().any():
        raise ValueError('Metric score table must have one row per stimulus')
    expected_trials = len(scores) - (0 if include_catch else ratings.loc[ratings.catch_trial, "trial"].nunique())
    if not include_catch:
        ratings = ratings.loc[~ratings.catch_trial]
    rows, folds, predictions = [], [], []
    rng = np.random.default_rng(seed)
    for mode, group in ratings.groupby('presentation_mode', sort=True):
        for cutoff in (1, 2, 3):
            votes = aggregate_votes(group, cutoff).merge(scores, on='trial', how='left', validate='one_to_one')
            for metric, higher in metric_directions.items():
                if metric not in votes:
                    continue
                usable = votes[np.isfinite(votes[metric])].reset_index(drop=True)
                x = usable[metric].to_numpy(dtype=float)
                p = usable.probability.to_numpy(dtype=float)
                fit = fit_threshold(x, p, higher)
                if fit is None:
                    continue
                threshold, stats = fit
                cv_pred = np.full(len(usable), np.nan)
                for block in sorted(usable.block.unique()):
                    test = (usable.block == block).to_numpy()
                    fold = fit_threshold(x[~test], p[~test], higher)
                    if fold is None:
                        continue
                    fold_threshold = fold[0]
                    predicted = _predict(x[test], fold_threshold, higher)
                    cv_pred[test] = predicted
                    folds.append({'mode': mode, 'max_rating': cutoff, 'metric': metric, 'held_out_block': block,
                                  'validation_type': 'block', 'threshold': fold_threshold, 'n_trials': int(test.sum()),
                                  **_binary_stats(p[test], predicted)})
                rater_validation = []
                for participant in group.participant_id.unique():
                    if group.participant_id.nunique() < 2:
                        break
                    train_votes = aggregate_votes(group[group.participant_id != participant], cutoff).merge(scores[['trial', metric]], on='trial')
                    test_votes = aggregate_votes(group[group.participant_id == participant], cutoff).merge(scores[['trial', metric]], on='trial')
                    train_votes = train_votes[np.isfinite(train_votes[metric])]
                    test_votes = test_votes[np.isfinite(test_votes[metric])]
                    rater_fit = fit_threshold(train_votes[metric], train_votes.probability, higher)
                    if rater_fit is None or test_votes.empty:
                        continue
                    rater_stats = _binary_stats(test_votes.probability, _predict(test_votes[metric].to_numpy(), rater_fit[0], higher))
                    if np.isfinite(rater_stats['balanced_accuracy']):
                        rater_validation.append(rater_stats)
                    folds.append({'mode': mode, 'max_rating': cutoff, 'metric': metric, 'validation_type': 'participant',
                                  'held_out_participant': participant, 'threshold': rater_fit[0], 'n_trials': len(test_votes), **rater_stats})
                finite = np.isfinite(cv_pred)
                cv = _binary_stats(p[finite], cv_pred[finite].astype(bool))
                boot = []
                for _ in range(bootstrap_reps):
                    indices = rng.integers(len(x), size=len(x))
                    fitted = fit_threshold(x[indices], p[indices], higher)
                    if fitted is not None:
                        boot.append(fitted[0])
                ci = np.percentile(boot, [2.5, 97.5]) if boot else [np.nan, np.nan]
                distance = -x if higher else x
                rho = spearmanr(distance, usable.mean_rating).statistic if np.unique(distance).size > 1 else np.nan
                n_participants = group.participant_id.nunique()
                rows.append({'mode': mode, 'max_rating': cutoff, 'metric': metric,
                             'direction': '>=' if higher else '<=', 'threshold': threshold,
                             'threshold_ci_low': float(ci[0]), 'threshold_ci_high': float(ci[1]),
                             'n_trials': len(usable), 'n_requested_trials': len(votes),
                             'n_ratings': int(usable.n_ratings.sum()), 'n_participants': n_participants,
                             'provisional': (n_participants < expected_participants or len(usable) < len(votes) or
                                             usable.n_ratings.min() < expected_participants or len(votes) < expected_trials),
                             'acceptability_auc': _weighted_auc(x, p, higher), 'ordinal_spearman': float(rho),
                             'cv_n_trials': int(finite.sum()), 'rater_cv_n_participants': len(rater_validation),
                             'rater_cv_balanced_accuracy': float(np.mean([r['balanced_accuracy'] for r in rater_validation])) if rater_validation else np.nan,
                             **{f'fit_{k}': v for k, v in stats.items()},
                             **{f'cv_{k}': v for k, v in cv.items()}})
                predictions.append(pd.DataFrame({'mode': mode, 'max_rating': cutoff, 'metric': metric,
                                                 'trial': usable.trial, 'block': usable.block,
                                                 'score': x, 'human_accept_fraction': p, 'mean_rating': usable.mean_rating,
                                                 'cv_acceptable': cv_pred}))
    return pd.DataFrame(rows), pd.DataFrame(folds), pd.concat(predictions, ignore_index=True) if predictions else pd.DataFrame()


def agreement_and_quality(ratings, max_rating=2, *, include_catch=True):
    """Report rater-level coverage, unchanged catches and pairwise weighted kappa."""
    quality, agreement = [], []
    for mode, group in ratings.groupby('presentation_mode', sort=True):
        for participant, part in group.groupby('participant_id'):
            catches = part[part.catch_trial]
            quality.append({'mode': mode, 'participant_id': participant, 'n_ratings': len(part),
                            'catch_trials': len(catches), 'catch_rating_1': int((catches.rating == 1).sum()),
                            'catch_acceptable': int((catches.rating <= max_rating).sum()),
                            'median_response_seconds': float(part.rt_sec.median()),
                            **{f'rating_{r}': int((part.rating == r).sum()) for r in (1, 2, 3, 4)}})
        agreement_ratings = group if include_catch else group.loc[~group['catch_trial']]
        pivot = agreement_ratings.pivot(index='trial', columns='participant_id', values='rating')
        for a, b in combinations(pivot.columns, 2):
            pair = pivot[[a, b]].dropna().to_numpy(dtype=int) - 1
            if not len(pair):
                continue
            observed = np.zeros((4, 4), dtype=float)
            np.add.at(observed, (pair[:, 0], pair[:, 1]), 1)
            observed /= len(pair)
            expected = np.outer(observed.sum(1), observed.sum(0))
            steps = np.abs(np.subtract.outer(np.arange(4), np.arange(4)))
            linear_expected = (steps * expected).sum()
            squared = steps ** 2
            quadratic_expected = (squared * expected).sum()
            agreement.append({'mode': mode, 'participant_a': a, 'participant_b': b,
                              'n_common_trials': len(pair), 'exact_agreement': float(np.trace(observed)),
                              'acceptable_agreement': float(((pair[:, 0] < max_rating) == (pair[:, 1] < max_rating)).mean()),
                              'quadratic_weighted_kappa': (1 - (squared * observed).sum() / quadratic_expected
                                                           if quadratic_expected else np.nan),
                              'linear_weighted_kappa': (1 - (steps * observed).sum() / linear_expected
                                                        if linear_expected else np.nan),
                              'n_differ_by_two_or_more': int((np.abs(pair[:, 0] - pair[:, 1]) >= 2).sum())})
    agreement_columns = ["mode", "participant_a", "participant_b", "n_common_trials", "exact_agreement",
                         "acceptable_agreement", "quadratic_weighted_kappa", "linear_weighted_kappa",
                         "n_differ_by_two_or_more"]
    return pd.DataFrame(quality), pd.DataFrame(agreement, columns=agreement_columns)


def write_threshold_profile(path, thresholds, *, mode, max_acceptable_rating, source, expected_participants, image_size=224,
                            metric_settings=None, mask_policy=None):
    subset = thresholds[(thresholds['mode'] == mode) & (thresholds.max_rating == max_acceptable_rating)]
    entries = subset.set_index('metric')[['direction', 'threshold', 'cv_balanced_accuracy', 'n_trials', 'n_participants', 'provisional']]
    profile = {'version': 1, 'source': source, 'presentation_mode': mode, 'max_acceptable_rating': max_acceptable_rating,
               'expected_participants': expected_participants, 'image_size': image_size,
               'scope': 'single procedural human-study scene; transfer to other datasets is exploratory',
               'metric_settings': metric_settings, 'mask_policy': mask_policy,
               'metrics': json.loads(entries.to_json(orient='index'))}
    Path(path).write_text(json.dumps(profile, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
    return profile


def load_threshold_profile(path, image_size):
    """Validate the version and score conventions of an explicit calibration profile."""
    profile = json.loads(Path(path).read_text(encoding="utf-8"))
    if profile.get("version") != 1 or profile.get("image_size") != image_size:
        raise ValueError("Human threshold profile version or evaluation image size does not match")
    if profile.get("max_acceptable_rating") not in {1, 2, 3} or not isinstance(profile.get("metrics"), dict):
        raise ValueError("Invalid human threshold profile")
    for name, spec in profile["metrics"].items():
        if spec.get("direction") not in {">=", "<="} or not isinstance(spec.get("threshold"), (int, float)) or not np.isfinite(spec["threshold"]):
            raise ValueError(f"Invalid threshold for {name}")
    return profile


def validate_profile_metrics(profile, cfg, metrics):
    """Prevent mixing thresholds with different score directions or encoder settings."""
    profile_settings = profile.get('metric_settings') or {}
    current_settings = cfg.to_dict()['metrics']
    checkpoints = {'LPIPS': ('lpips_net',), 'DINOv2': ('dinov2',), 'DINOv3': ('dinov3',),
                   'CLIP': ('clip',), 'SigLIP 2': ('siglip2',), 'Perception Encoder': ('perception_encoder',),
                   'Clipstral': ('clipstral', 'clipstral_revision', 'clipstral_image_size')}
    for metric in metrics:
        name = metric.spec.name
        entry = profile['metrics'].get(name)
        if not entry:
            continue
        if entry['direction'] != ('>=' if metric.spec.higher_is_better else '<='):
            raise ValueError(f'Human threshold direction does not match {name}')
        if profile_settings:
            for field in checkpoints.get(name, ()):
                if profile_settings.get('checkpoints', {}).get(field) != current_settings['checkpoints'][field]:
                    raise ValueError(f'Human threshold checkpoint settings differ for {name}')
            if name == 'Boundary F-score' and profile_settings.get('boundary_tolerance_px') != current_settings['boundary_tolerance_px']:
                raise ValueError('Human threshold boundary tolerance differs from selected metric')


def apply_threshold_profile(frame, profile):
    """Apply a saved human-derived threshold independently to each available metric."""
    rows = []
    identity = [name for name in ('dataset', 'scene', 'sample_uid', 'trial', 'optimizer', 'step', 'view_valid') if name in frame]
    for metric, spec in profile['metrics'].items():
        if metric not in frame or spec.get('threshold') is None:
            continue
        values = pd.to_numeric(frame[metric], errors='coerce')
        valid = np.isfinite(values)
        view = frame[identity].copy()
        view['metric'] = metric
        view['score'] = values
        view['threshold'] = spec['threshold']
        view['direction'] = spec['direction']
        accepted = values >= spec['threshold'] if spec['direction'] == '>=' else values <= spec['threshold']
        view['human_aligned_acceptable'] = np.where(valid, accepted.astype(float), np.nan)
        rows.append(view)
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()


def summarize_threshold_predictions(predictions):
    columns = [c for c in ('dataset', 'stage', 'optimizer', 'step', 'metric') if c in predictions]
    return predictions.groupby(columns, dropna=False).human_aligned_acceptable.agg(
        n_pairs='size', n_finite='count', acceptance_rate='mean').reset_index()

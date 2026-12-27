"""Compare view-metric orderings with independently collected ordinal ratings."""
from __future__ import annotations

from itertools import combinations

import numpy as np
import pandas as pd
from scipy.stats import kendalltau, spearmanr


GRADE_PAIRS = tuple(combinations(range(1, 5), 2))
STATISTICS = ('pairwise_concordance', 'kendall_tau_b', 'spearman_rho', 'ordinal_c_index')
RANK_STATISTICS = ('pairwise_concordance', 'kendall_tau_b', 'ordinal_c_index', 'spearman_rho', 'acceptability_auc')
_STUDY_COLUMNS = ['trial', 'participant_id', 'presentation_mode', 'block', 'level', 'rating', 'catch_trial']
_OUTPUT_COLUMNS = {
    'ordinal_summary': ['mode', 'scope', 'metric', *STATISTICS, 'acceptability_auc', 'max_acceptable_rating',
                        'ci_low', 'ci_high', 'n_bootstrap_valid', 'n_participants', 'n_ranked_participants',
                        'n_orc_participants', 'n_auc_participants', 'n_common_trials', 'n_comparable_pairs',
                        'incomplete_panel'],
    'ordinal_by_participant': ['mode', 'metric', 'participant_id', 'n_trials', 'n_comparable_pairs', 'n_concordant',
                               'n_discordant', 'n_metric_ties', *STATISTICS, 'acceptability_auc'],
    'ordinal_grade_pairs': ['mode', 'metric', 'grade_low', 'grade_high', 'n_pairs', 'n_participants',
                             'pairwise_concordance'],
    'ordinal_coverage': ['mode', 'metric', 'n_requested_trials', 'n_finite_trials', 'n_common_trials', 'eligible'],
    'ordinal_sensitivity': ['mode', 'scope', 'metric', 'n_common_trials', 'n_comparable_pairs', 'n_participants',
                             'pairwise_concordance'],
    'ordinal_contrasts': ['mode', 'metric_a', 'metric_b', 'delta', 'ci_low', 'ci_high', 'n_bootstrap_valid'],
}


def _concordance(order_agreement):
    """Credit agreeing orders and give half credit to metric ties."""
    if not len(order_agreement):
        return np.full(order_agreement.shape[1], np.nan)
    return (order_agreement.mean(axis=0) + 1) / 2


def _comparable_pairs(grades, distances):
    left, right = np.triu_indices(len(grades), k=1)
    comparable = grades[left] != grades[right]
    left, right = left[comparable], right[comparable]
    orders = np.sign(grades[left] - grades[right])[:, None] * np.sign(distances[left] - distances[right])
    return left, right, orders


def _bootstrap_concordance(weights, left, right, order_agreement):
    """Resample trials jointly, then rebuild the pairs in each replicate."""
    estimates = np.full((len(weights), order_agreement.shape[1]), np.nan)
    credit = (order_agreement + 1) / 2
    for start in range(0, len(weights), 64):
        chunk = weights[start:start + 64]
        pair_weights = chunk[:, left] * chunk[:, right]
        denominator = pair_weights.sum(axis=1)
        numerator = np.einsum('bp,pm->bm', pair_weights, credit)
        np.divide(numerator, denominator[:, None], out=estimates[start:start + len(chunk)],
                  where=denominator[:, None] > 0)
    return estimates


def _interval(samples):
    samples = samples[np.isfinite(samples)]
    return (*np.quantile(samples, [.025, .975]), len(samples)) if len(samples) else (np.nan, np.nan, 0)


def _case_table(ratings, scores, names):
    trials = ratings[['trial', 'block']].drop_duplicates().sort_values('trial')
    return trials.merge(scores[['trial', *names]], on='trial', how='left', validate='one_to_one')


def analyze_ordinal_alignment(ratings, scores, directions, *, include_catch=False, expected_participants=4,
                              bootstrap_reps=1000, seed=0, max_acceptable_rating=2):
    """Compare metrics on common scored trials, with equal weight per participant.

    All bootstrap estimates in a presentation mode share the same trial draws,
    stratified by block. The participant panel and the scene are held fixed.
    """
    if max_acceptable_rating not in {1, 2, 3}:
        raise ValueError('max_acceptable_rating must be 1, 2, or 3')
    rng = np.random.default_rng(seed)
    score_names = [name for name in directions if name in scores]
    primary_scope = 'including_controls' if include_catch else 'perturbed_only'
    summary, details, grade_pairs, coverage, sensitivity, contrasts = [], [], [], [], [], []

    for mode, all_ratings in ratings[_STUDY_COLUMNS].groupby('presentation_mode', sort=True):
        panel = all_ratings['participant_id'].nunique()
        primary = all_ratings if include_catch else all_ratings.loc[~all_ratings['catch_trial']]
        cases = _case_table(primary, scores, score_names)
        available = np.isfinite(cases[score_names])
        names = [name for name in score_names if available[name].any()]
        common = cases.loc[available[names].all(axis=1)] if names else cases.iloc[:0]
        coverage.extend({'mode': mode, 'metric': name, 'n_requested_trials': len(cases),
                         'n_finite_trials': int(available[name].sum()) if name in available else 0,
                         'n_common_trials': len(common) if name in names else 0,
                         'eligible': name in names} for name in directions)
        if common.empty:
            continue

        trial_index = pd.Index(common['trial'])
        weights = np.zeros((bootstrap_reps, len(common)), dtype=float)
        for indices in common.groupby('block', sort=True).indices.values():
            if bootstrap_reps:
                weights[:, indices] = rng.multinomial(len(indices), np.full(len(indices), 1 / len(indices)),
                                                      size=bootstrap_reps)

        direction = np.array([-1 if directions[name] else 1 for name in names])
        rater_results, rater_pairs, boot = [], [], []
        matched = primary.merge(common[['trial', *names]], on='trial', validate='many_to_one')
        for person, person_ratings in matched.groupby('participant_id', sort=True):
            grade = person_ratings['rating'].to_numpy()
            distances = person_ratings[names].to_numpy(dtype=float) * direction
            left, right, agreement = _comparable_pairs(grade, distances)
            concordance = _concordance(agreement)
            # ROC AUC is concordance restricted to pairs that cross the human acceptance boundary.
            crosses_cutoff = (grade[left] <= max_acceptable_rating) != (grade[right] <= max_acceptable_rating)
            auc = _concordance(agreement[crosses_cutoff])
            if len(left) and bootstrap_reps:
                boot.append(_bootstrap_concordance(weights[:, trial_index.get_indexer(person_ratings['trial'])],
                                                    left, right, agreement))

            pair_values = []
            for low, high in GRADE_PAIRS:
                mask = (np.minimum(grade[left], grade[right]) == low) & (np.maximum(grade[left], grade[right]) == high)
                values = _concordance(agreement[mask])
                pair_values.append(values)
                rater_pairs.extend({'mode': mode, 'participant_id': person, 'metric': name, 'grade_low': low,
                                    'grade_high': high, 'n_pairs': int(mask.sum()), 'pairwise_concordance': value}
                                   for name, value in zip(names, values))

            for j, name in enumerate(names):
                distance = distances[:, j]
                rankable = len(left) > 0 and np.unique(distance).size > 1
                rater_results.append({
                    'mode': mode, 'metric': name, 'participant_id': person, 'n_trials': len(grade),
                    'n_comparable_pairs': len(left), 'n_concordant': int((agreement[:, j] > 0).sum()),
                    'n_discordant': int((agreement[:, j] < 0).sum()), 'n_metric_ties': int((agreement[:, j] == 0).sum()),
                    'pairwise_concordance': concordance[j],
                    'kendall_tau_b': kendalltau(grade, distance, variant='b').statistic if rankable else np.nan,
                    'spearman_rho': spearmanr(grade, distance).statistic if rankable else np.nan,
                    'ordinal_c_index': np.mean(np.asarray(pair_values)[:, j]),
                    'acceptability_auc': auc[j],
                })

        details.extend(rater_results)
        mode_details = pd.DataFrame(rater_results).groupby('metric', sort=False)
        mean_boot = np.mean(boot, axis=0) if boot else np.full((bootstrap_reps, len(names)), np.nan)
        for j, name in enumerate(names):
            frame = mode_details.get_group(name)
            means = frame[list(RANK_STATISTICS)].mean()
            low, high, n_boot = _interval(mean_boot[:, j])
            summary.append({'mode': mode, 'scope': primary_scope, 'metric': name, **means.to_dict(),
                            'max_acceptable_rating': max_acceptable_rating,
                            'ci_low': low, 'ci_high': high, 'n_bootstrap_valid': n_boot,
                            'n_participants': panel, 'n_ranked_participants': frame[STATISTICS[0]].count(),
                            'n_orc_participants': frame[STATISTICS[3]].count(),
                            'n_auc_participants': frame['acceptability_auc'].count(), 'n_common_trials': len(common),
                            'n_comparable_pairs': frame['n_comparable_pairs'].sum(),
                            'incomplete_panel': (panel < expected_participants or len(common) < len(cases)
                                                 or frame[STATISTICS[0]].count() < panel
                                                 or frame['n_trials'].sum() < len(common) * panel)})
        mode_summary = {row['metric']: row['pairwise_concordance'] for row in summary if row['mode'] == mode}
        for i, j in combinations(range(len(names)), 2):
            low, high, n_boot = _interval(mean_boot[:, i] - mean_boot[:, j])
            contrasts.append({'mode': mode, 'metric_a': names[i], 'metric_b': names[j],
                              'delta': mode_summary[names[i]] - mode_summary[names[j]],
                              'ci_low': low, 'ci_high': high, 'n_bootstrap_valid': n_boot})

        for (name, low, high), frame in pd.DataFrame(rater_pairs).groupby(['metric', 'grade_low', 'grade_high']):
            grade_pairs.append({'mode': mode, 'metric': name, 'grade_low': low, 'grade_high': high,
                                'n_pairs': frame['n_pairs'].sum(),
                                'n_participants': frame['pairwise_concordance'].count(),
                                'pairwise_concordance': frame['pairwise_concordance'].mean()})
        sensitivity.extend(_sensitivity(all_ratings, scores, mode, names, direction))

    tables = {'ordinal_summary': summary, 'ordinal_by_participant': details, 'ordinal_grade_pairs': grade_pairs,
              'ordinal_coverage': coverage, 'ordinal_sensitivity': sensitivity, 'ordinal_contrasts': contrasts}
    tables = {name: pd.DataFrame(rows, columns=_OUTPUT_COLUMNS[name]) for name, rows in tables.items()}
    pairs = tables['ordinal_grade_pairs']
    pairs['rank_within_grade_pair'] = pairs.groupby(['mode', 'grade_low', 'grade_high'])[
        'pairwise_concordance'].rank(ascending=False, method='min').astype('Int64')
    return tables


def rank_ordinal_metrics(summary):
    """Rank each statistic independently within a presentation mode."""
    ranked = summary.copy()
    for statistic in RANK_STATISTICS:
        ranked[f'rank_{statistic}'] = ranked.groupby('mode')[statistic].rank(ascending=False, method='min').astype('Int64')
    return ranked.sort_values(['mode', 'rank_pairwise_concordance', 'metric'], ignore_index=True)


def _sensitivity(ratings, scores, mode, names, direction):
    scopes = {'including_controls': ratings, 'perturbed_only': ratings.loc[~ratings['catch_trial']]}
    results = []
    for scope, selected in scopes.items():
        cases = _case_table(selected, scores, names)
        common = cases.loc[np.isfinite(cases[names]).all(axis=1)]
        matched = selected.merge(common[['trial', *names]], on='trial', validate='many_to_one')
        rows = []
        for _, person in matched.groupby('participant_id', sort=True):
            grade = person['rating'].to_numpy()
            distances = person[names].to_numpy(dtype=float) * direction
            left, right, agreement = _comparable_pairs(grade, distances)
            subsets = {scope: np.ones(len(left), dtype=bool)}
            if scope == 'perturbed_only':
                block, level = person['block'].to_numpy(), person['level'].to_numpy()
                subsets['within_block'] = block[left] == block[right]
                subsets['same_nominal_level'] = level[left] == level[right]
            for subset, pairs in subsets.items():
                values = _concordance(agreement[pairs])
                rows.extend({'mode': mode, 'scope': subset, 'metric': name, 'n_pairs': int(pairs.sum()),
                             'pairwise_concordance': value} for name, value in zip(names, values))
        if rows:
            for (subset, name), frame in pd.DataFrame(rows).groupby(['scope', 'metric'], sort=False):
                results.append({'mode': mode, 'scope': subset, 'metric': name,
                                'n_common_trials': len(common), 'n_comparable_pairs': frame['n_pairs'].sum(),
                                'n_participants': frame['pairwise_concordance'].count(),
                                'pairwise_concordance': frame['pairwise_concordance'].mean()})
    return results


def human_ordinal_reliability(ratings, *, include_catch=False):
    """Ordinal Krippendorff alpha and each person's agreement with the other raters."""
    selected = ratings if include_catch else ratings.loc[~ratings['catch_trial']]
    summaries, references = [], []
    for mode, group in selected.groupby('presentation_mode', sort=True):
        panel = group.pivot(index='trial', columns='participant_id', values='rating')
        values = panel.to_numpy()
        counts = np.stack([(values == grade).sum(axis=1) for grade in range(1, 5)], axis=1)
        counts = counts[counts.sum(axis=1) > 1]
        alpha = np.nan
        if len(counts):
            totals = counts.sum(axis=1)
            observed = sum((np.outer(row, row) - np.diag(row)) / (total - 1)
                           for row, total in zip(counts, totals))
            marginal = observed.sum(axis=0)
            expected = (np.outer(marginal, marginal) - np.diag(marginal)) / (marginal.sum() - 1)
            midpoints = np.cumsum(marginal) - marginal / 2
            squared_distance = np.subtract.outer(midpoints, midpoints) ** 2
            expected_disagreement = (expected * squared_distance).sum()
            if expected_disagreement:
                alpha = 1 - (observed * squared_distance).sum() / expected_disagreement
        summaries.append({'mode': mode, 'n_participants': panel.shape[1], 'n_trials': len(panel),
                          'n_trials_with_multiple_ratings': len(counts), 'ordinal_krippendorff_alpha': alpha})
        if panel.shape[1] < 2:
            continue
        for person in panel:
            median = panel.drop(columns=person).median(axis=1)
            matched = panel[person].notna() & median.notna()
            own, other = panel.loc[matched, person].to_numpy(), median.loc[matched].to_numpy()
            left, right = np.triu_indices(len(own), k=1)
            order = np.sign(own[left] - own[right])
            agreement = order * np.sign(other[left] - other[right])
            references.append({'mode': mode, 'participant_id': person, 'n_trials': len(own),
                               'n_comparable_pairs': int((order != 0).sum()),
                               'pairwise_concordance': _concordance(agreement[order != 0, None])[0]})
    return (pd.DataFrame(summaries, columns=[
        'mode', 'n_participants', 'n_trials', 'n_trials_with_multiple_ratings', 'ordinal_krippendorff_alpha']),
        pd.DataFrame(references, columns=[
        'mode', 'participant_id', 'n_trials', 'n_comparable_pairs', 'pairwise_concordance']))

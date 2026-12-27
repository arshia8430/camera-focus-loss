import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from eval_framework.evaluation.human_alignment import (
    DELTA_COLUMNS, aggregate_votes, agreement_and_quality, apply_threshold_profile,
    calibrate_metrics, fit_threshold, load_study_ratings, load_threshold_profile, write_threshold_profile,
)
from eval_framework.evaluation.human_ordinal import analyze_ordinal_alignment, human_ordinal_reliability, rank_ordinal_metrics


def test_threshold_directions_and_soft_votes():
    p = np.array([1., 1., 0., 0.])
    x = np.arange(4.)
    low, stats = fit_threshold(x, p, False)
    high, stats_high = fit_threshold(-x, p, True)
    assert low == pytest.approx(1.5)
    assert high == pytest.approx(-1.5)
    assert stats['balanced_accuracy'] == stats_high['balanced_accuracy'] == 1
    assert fit_threshold(x, np.ones(4), False) is None
    assert fit_threshold(x, [1, .75, .25, 0], False)[1]['balanced_accuracy'] == pytest.approx(.875)


def test_rating_alignment_and_saved_profile(tmp_path):
    rows = []
    for person in ('a', 'b', 'c', 'd'):
        for block in range(5):
            for i, rating in enumerate((1, 2, 3, 4)):
                rows.append({'participant_id': person, 'presentation_mode': 'side', 'trial': 4*block+i,
                             'rating': rating, 'block': block, 'catch_trial': False, 'rt_sec': 1.0})
    ratings = pd.DataFrame(rows)
    scores = pd.DataFrame({'trial': np.arange(20), 'Hard': np.tile([0., .1, .2, .3], 5)})
    votes = aggregate_votes(ratings, 2)
    assert votes.n_ratings.eq(4).all()
    thresholds, folds, predictions = calibrate_metrics(ratings, scores, {'Hard': False}, bootstrap_reps=5)
    threshold = thresholds.loc[thresholds.max_rating == 2].iloc[0]
    assert threshold.threshold == pytest.approx(.15)
    assert threshold.cv_balanced_accuracy == pytest.approx(1)
    assert threshold.cv_n_trials == 20 and not threshold.provisional
    assert len(folds[folds.validation_type == "block"]) == 15 and len(predictions) == 60
    assert threshold.rater_cv_balanced_accuracy == pytest.approx(1)
    assert threshold.rater_cv_n_participants == 4
    quality, agreement = agreement_and_quality(ratings)
    assert len(quality) == 4 and len(agreement) == 6
    assert agreement.quadratic_weighted_kappa.eq(1).all()
    assert agreement.linear_weighted_kappa.eq(1).all()
    assert agreement.n_differ_by_two_or_more.eq(0).all()
    path = tmp_path / 'human.json'
    write_threshold_profile(path, thresholds, mode='side', max_acceptable_rating=2, source='study', expected_participants=4)
    profile = load_threshold_profile(path, 224)
    assert apply_threshold_profile(scores, profile).human_aligned_acceptable.tolist() == [1, 1, 0, 0] * 5
    with pytest.raises(ValueError):
        load_threshold_profile(path, 256)


def test_stimulus_validation_catches_mismatched_trials(tmp_path):
    delta = [0.] * 7
    metadata = {'signatures': {'side': 'example'}, 'trials': [{'trial': 0, 'block': 0, 'level': 0, 'combo': 'none', 'n_params': 0, 'delta': delta}]}
    csv = tmp_path / 'person.csv'
    row = {'tester': 'anon', 'trial': 0, 'block': 0, 'level': 0, 'combo': 'none', 'n_params': 0, 'rating': 1,
           'rt_sec': 1, 'sig': 'example', **dict(zip(DELTA_COLUMNS, delta))}
    pd.DataFrame([row]).to_csv(csv, index=False)
    assert load_study_ratings([csv], metadata).catch_trial.tolist() == [True]
    row['tx_cm'] = 1.
    pd.DataFrame([row]).to_csv(csv, index=False)
    with pytest.raises(ValueError, match='perturbation mismatch'):
        load_study_ratings([csv], metadata)


def _ordinal_ratings(grades, person='a'):
    return pd.DataFrame({'trial': range(len(grades)), 'rating': grades, 'participant_id': person,
                         'presentation_mode': 'side', 'block': np.arange(len(grades)) // 3,
                         'level': np.arange(len(grades)) % 3, 'catch_trial': False})


def test_ordinal_agreement_ties_directions_and_paired_bootstrap():
    ratings = _ordinal_ratings([1, 1, 2, 3, 4])
    distance = np.array([.10, .20, .40, .30, .40])
    scores = pd.DataFrame({'trial': range(len(distance)), 'distance': distance, 'similarity': -distance,
                           'constant': 1., 'missing': np.nan})
    result = analyze_ordinal_alignment(
        ratings, scores, {'distance': False, 'similarity': True, 'constant': True, 'missing': False},
        seed=15, bootstrap_reps=100,
    )
    summary = result['ordinal_summary'].set_index('metric')
    assert summary.loc['distance', 'pairwise_concordance'] == pytest.approx(7.5 / 9)
    assert summary.loc['distance', 'kendall_tau_b'] == pytest.approx(6 / 9)
    assert summary.loc['constant', 'pairwise_concordance'] == .5
    assert np.isnan(summary.loc['constant', 'kendall_tau_b'])
    assert summary.loc['constant', 'acceptability_auc'] == .5
    assert summary.loc['distance', 'acceptability_auc'] == pytest.approx(.75)
    fixed = result['ordinal_contrasts'].query("metric_a == 'distance' and metric_b == 'similarity'").iloc[0]
    assert fixed['delta'] == fixed['ci_low'] == fixed['ci_high'] == 0
    assert fixed['n_bootstrap_valid'] > 0
    coverage = result['ordinal_coverage'].set_index('metric')
    assert not coverage.loc['missing', 'eligible']
    pairs = result['ordinal_grade_pairs'].set_index(['metric', 'grade_low', 'grade_high'])
    assert pairs.loc[('distance', 2, 4), 'pairwise_concordance'] == .5
    assert pairs.loc[('distance', 2, 4), 'rank_within_grade_pair'] == 1
    assert pairs.loc[('distance', 2, 3), 'pairwise_concordance'] == 0
    assert pairs.loc['distance', 'n_pairs'].sum() == 9


def test_five_metric_rankings_share_ties_and_use_selected_auc_boundary():
    ratings = _ordinal_ratings([1, 1, 2, 3, 4])
    distance = np.array([.10, .20, .40, .30, .40])
    scores = pd.DataFrame({'trial': range(len(distance)), 'distance': distance, 'similarity': -distance,
                           'constant': 1.})
    result = analyze_ordinal_alignment(ratings, scores, {'distance': False, 'similarity': True, 'constant': True},
                                       bootstrap_reps=0, max_acceptable_rating=1)
    ranked = rank_ordinal_metrics(result['ordinal_summary']).set_index('metric')
    assert ranked['rank_pairwise_concordance'].to_dict() == {'distance': 1, 'similarity': 1, 'constant': 3}
    assert ranked.loc['distance', 'acceptability_auc'] == 1
    assert ranked.loc['distance', 'rank_acceptability_auc'] == 1
    assert ranked.loc['constant', 'rank_acceptability_auc'] == 3
    assert pd.isna(ranked.loc['constant', 'rank_kendall_tau_b'])
    assert ranked['max_acceptable_rating'].eq(1).all()

    unavailable = analyze_ordinal_alignment(ratings, scores, {'missing': False}, bootstrap_reps=0)
    assert rank_ordinal_metrics(unavailable['ordinal_summary']).empty


def test_ordinal_shared_trials_equal_voter_weights_and_catch_sensitivity():
    ratings = pd.concat([_ordinal_ratings([1, 2, 3, 4, 1, 1]), _ordinal_ratings([4, 1, 2], 'b')])
    ratings.loc[ratings['trial'].eq(5), 'catch_trial'] = True
    scores = pd.DataFrame({'trial': range(6), 'full': [0., 1., 2., 3., 4., 0.],
                           'partial': [0., 1., 2., 3., np.nan, 0.]})
    result = analyze_ordinal_alignment(ratings, scores, {'full': False, 'partial': False}, bootstrap_reps=0)
    details = result['ordinal_by_participant'].query("metric == 'full'").set_index('participant_id')
    assert details['n_trials'].to_dict() == {'a': 4, 'b': 3}
    assert details['n_comparable_pairs'].to_dict() == {'a': 6, 'b': 3}
    summary = result['ordinal_summary'].set_index('metric')
    assert summary.loc['full', 'pairwise_concordance'] == pytest.approx((1 + 1 / 3) / 2)
    assert summary.loc['full', 'n_orc_participants'] == 1
    assert summary.loc['full', 'ordinal_c_index'] == pytest.approx(1)
    assert summary.loc['full', 'incomplete_panel']
    assert summary.loc['full', 'n_bootstrap_valid'] == 0
    sensitivity = result['ordinal_sensitivity'].query("metric == 'full'").set_index('scope')
    assert sensitivity.loc['perturbed_only', 'n_common_trials'] == 4
    assert sensitivity.loc['including_controls', 'n_common_trials'] == 5


def test_ordinal_human_reliability_handles_missing_and_disagreeing_votes():
    first = _ordinal_ratings([1, 2, 3, 4])
    full_agreement = pd.concat([first, _ordinal_ratings([1, 2, 3], 'b'), _ordinal_ratings([1, 2, 3, 4], 'c')])
    alpha, references = human_ordinal_reliability(full_agreement)
    assert alpha.iloc[0]['ordinal_krippendorff_alpha'] == 1
    assert alpha.iloc[0]['n_trials_with_multiple_ratings'] == 4
    assert references['pairwise_concordance'].eq(1).all()
    opposite = pd.concat([first, _ordinal_ratings([4, 3, 2, 1], 'b')])
    alpha, references = human_ordinal_reliability(opposite)
    assert alpha.iloc[0]['ordinal_krippendorff_alpha'] == pytest.approx(-.75)
    assert references['pairwise_concordance'].eq(0).all()
    alpha, references = human_ordinal_reliability(first)
    assert np.isnan(alpha.iloc[0]['ordinal_krippendorff_alpha']) and references.empty

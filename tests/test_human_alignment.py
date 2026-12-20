import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from eval_framework.evaluation.human_alignment import (
    DELTA_COLUMNS, aggregate_votes, agreement_and_quality, apply_threshold_profile,
    calibrate_metrics, fit_threshold, load_study_ratings, load_threshold_profile, write_threshold_profile,
)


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

import numpy as np
import pandas as pd
import pytest
from scipy.stats import rankdata

from eval_framework.evaluation.correlation import paired_metric_agreement


def test_symmetric_agreement_counts_every_tie_and_excludes_missing_scores():
    scores = pd.DataFrame({
        'trial': range(7), 'A': [0, 1, 1, 3, 3, 4, 6], 'B': [0, -3, -2, -1, -1, -1, np.inf],
    })
    pairs, examples = paired_metric_agreement(scores, {'A': True, 'B': False}, examples_per_pair=2)
    row = pairs.iloc[0]
    assert row['n_shared_trials'] == 6 and row['n_trial_pairs'] == 15
    assert row[['n_concordant', 'n_discordant', 'n_ties_a_only', 'n_ties_b_only', 'n_ties_both']].tolist() == [5, 6, 1, 2, 1]
    assert row['n_comparable_pairs'] == 14
    assert row['pairwise_concordance'] == pytest.approx(6.5 / 14)
    assert row['kendall_tau_b'] == pytest.approx(-1 / np.sqrt(12 * 13))
    expected_rho = np.corrcoef(rankdata(scores.A[:6]), rankdata(-scores.B[:6]))[0, 1]
    assert row['spearman_rho'] == pytest.approx(expected_rho)
    reversed_pair, _ = paired_metric_agreement(scores, {'B': False, 'A': True})
    for stat in ['kendall_tau_b', 'spearman_rho', 'pairwise_concordance']:
        assert reversed_pair.iloc[0][stat] == pytest.approx(row[stat])
    assert reversed_pair.iloc[0]['n_ties_a_only'] == 2
    assert len(examples) == 2 and examples['a_more_similar'].ne(examples['b_more_similar']).all()
    assert (examples['a_score_i'] - examples['a_score_j']).mul(examples['b_score_i'] - examples['b_score_j']).gt(0).all()


def test_constant_missing_and_exactly_equivalent_metrics():
    scores = pd.DataFrame({'trial': [0, 1, 2], 'A': [0, 1, 1], 'inverse': [9, 6, 6], 'flat': 1})
    metrics = {'A': True, 'inverse': False, 'flat': True, 'missing': False}
    pairs, examples = paired_metric_agreement(scores, metrics)
    pairs = pairs.set_index(['metric_a', 'metric_b'])
    assert len(pairs) == 6 and examples.empty
    assert pairs.at[('A', 'inverse'), 'pairwise_concordance'] == 1
    assert pairs.at[('A', 'inverse'), 'n_ties_both'] == 1
    assert pairs.at[('A', 'flat'), 'pairwise_concordance'] == .5
    assert np.isnan(pairs.at[('A', 'flat'), 'kendall_tau_b'])
    assert pairs.at[('A', 'missing'), 'n_shared_trials'] == 0
    assert np.isnan(pairs.at[('A', 'missing'), 'pairwise_concordance'])

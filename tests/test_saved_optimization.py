import numpy as np
import pandas as pd
import pytest

from eval_framework.evaluation.saved_optimization import (
    compare_checkpoints, convergence_from_trace, match_trajectories, summarize_convergence,
)


METHODS = ['Soft', 'MSE']


def _saved_trajectory():
    rows = []
    for scene, uid in [('01', 'a'), ('01', 'b'), ('02', 'c'), ('02', 'd')]:
        for method in METHODS:
            for step in (0, 1, 2):
                if uid == 'd' and method == 'MSE' and step == 1:
                    continue
                valid = (uid, method, step) != ('b', 'MSE', 1)
                end_lpips = .2 if uid != 'c' else .8
                score = .8 if step == 0 else end_lpips + (.1 if method == 'MSE' and step == 1 else 0)
                rows.append(dict(scene=scene, sample_uid=uid, optimizer=method, step=step, difficulty='far',
                                 pose_success=step == 2, view_valid=valid, rot_deg=3 - step, trans_m=0., logf=0.,
                                 rotation_threshold_deg=2., translation_threshold_m=.1, log_focal_threshold=.02,
                                 LPIPS=score))
    return pd.DataFrame(rows)


def test_common_starts_curves_and_tied_final_metrics():
    matched, steps, discarded = match_trajectories(_saved_trajectory(), METHODS)
    assert steps == [0, 1, 2] and discarded == 1
    result, pairs, final = compare_checkpoints(
        matched, steps, METHODS, {'LPIPS': False, 'pose_success': True, 'DINOv3': True}, {'LPIPS', 'DINOv3'},
    )
    soft = result.query("metric == 'LPIPS' and optimizer == 'Soft'").set_index('step')
    assert soft['n_shared_finite'].tolist() == [3, 2, 3]
    assert soft['n_curve_starts'].eq(2).all()
    assert soft.loc[2, 'scene_mean'] == pytest.approx(.5)
    assert soft.loc[2, 'sample_median'] == pytest.approx(.2)
    assert pairs.query("metric == 'LPIPS' and step == 2")['ties'].item() == 3
    assert result.query("metric == 'DINOv3'")['n_shared_finite'].eq(0).all()
    assert result.query("metric == 'pose_success' and step == 1")['n_shared_finite'].eq(3).all()
    assert len(final.query("metric == 'LPIPS'")) == 6


def test_rejects_mismatched_start_and_duplicate_rows():
    data = _saved_trajectory()
    data.loc[0, 'rot_deg'] = 1
    with pytest.raises(ValueError, match='initial camera'):
        match_trajectories(data, METHODS)
    with pytest.raises(ValueError, match='Duplicate'):
        match_trajectories(pd.concat([data, data.iloc[:1]]), METHODS)


def test_convergence_from_legacy_errors_checks_dense_steps_and_first_hit():
    matched, _, _ = match_trajectories(_saved_trajectory(), METHODS)
    dense = matched.rename(columns={'step': 'old_step'}).assign(step=lambda df: 2 * df['old_step'])
    between = dense.loc[dense['step'].eq(0)].assign(step=1, rot_deg=.5)
    later = dense.loc[dense['step'].eq(2)].assign(step=3, rot_deg=1.5)
    # One method lacks a dense entry for one case. Both methods must drop that case.
    sparse = pd.concat([dense, between, later]).drop(columns=['pose_success', 'old_step'])
    sparse = sparse.loc[~((sparse['step'] == 3) & (sparse['sample_uid'] == 'b') & (sparse['optimizer'] == 'MSE'))]
    checkpoints = matched.assign(step=matched['step'] * 2)
    cases, curves = convergence_from_trace(sparse, checkpoints, [0, 2, 4], METHODS)
    np.testing.assert_array_equal(cases['first_hit_step'], 1)
    np.testing.assert_array_equal(cases['stable_step'], 3)
    assert curves['n_starts'].eq(2).all()
    assert summarize_convergence(cases)['n_common_recovered'].eq(2).all()

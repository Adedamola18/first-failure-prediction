"""Phase 3 tests: the history features use only outcomes known when the run is created (the two leakage tests)."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config import DATA_PATH  # noqa: E402
from data import add_labels, build, order_runs, pass_fail_runs  # noqa: E402
from features import (A_COLS, B_COLS, C_COLS, brute_force_history, build_features, history_features, ns,  # noqa: E402
                      repo_prior_onset, shuffled_label_check)
from test_data import make_raw  # noqa: E402

HIST = ['fail_rate_5', 'fail_rate_10', 'fail_rate_20', 'fail_ewma', 'log_runs_since_fail']


def test_unfinished_predecessor_is_not_in_the_history():
    # run 1 fails but finishes at minute 30; run 2 is created at minute 10, so it must not see that failure
    raw = make_raw([(1, 0, 1, 'failure', 20), (1, 10, 2, 'success', 11), (1, 40, 3, 'success', 40)])
    runs = add_labels(order_runs(pass_fail_runs(raw)))
    h = history_features(runs)
    assert h.loc[1, 'fail_rate_5'] == 0.0 and h.loc[1, 'prev_finished'] == 0.0
    assert h.loc[2, 'fail_rate_5'] == 0.5 and h.loc[2, 'prev_finished'] == 1.0


def test_no_feature_is_set_after_the_run():
    assert 'run_attempt' not in A_COLS + B_COLS + C_COLS
    assert len(set(A_COLS + B_COLS + C_COLS)) == len(A_COLS + B_COLS + C_COLS)


@pytest.fixture(scope='module')
def full():
    if not DATA_PATH.exists():
        pytest.skip('dataset not available')
    _, runs = build()
    return runs, build_features(runs)


def test_features_are_finite(full):
    _, feats = full
    assert np.isfinite(feats.to_numpy()).all()


def test_leakage_1_history_matches_a_brute_force_recount(full):
    runs, feats = full
    rng = np.random.default_rng(0)
    for i in rng.choice(runs.index[runs['eligible']], size=300, replace=False):
        assert np.allclose(feats.loc[i, HIST].to_numpy(dtype=float), brute_force_history(runs, i)), i


def test_leakage_1_changing_later_outcomes_does_not_change_a_row(full):
    runs, feats = full
    rng = np.random.default_rng(1)
    for i in rng.choice(runs.index[runs['eligible']], size=40, replace=False):
        wf = runs[runs['workflow_id'] == runs.loc[i, 'workflow_id']].copy()
        later = wf['updated_at'] >= runs.loc[i, 'created_at']   # outcomes nobody could know at creation
        wf.loc[later, 'fail'] = ~wf.loc[later, 'fail']
        again = history_features(add_labels(wf.drop(columns=['prev_fail', 'eligible', 'y', 'same_commit'])))
        cols = [c for c in C_COLS if not c.startswith('repo_') and c != 'log_repo_prior_eligible']
        assert np.allclose(again.loc[i, cols].to_numpy(dtype=float), feats.loc[i, cols].to_numpy(dtype=float)), i


def test_leakage_1_repository_features_ignore_outcomes_unknown_at_creation(full):
    """The two project-level features: flipping every outcome in the project that was unknown at creation changes nothing."""
    runs, feats = full
    rng = np.random.default_rng(2)
    cols = ['repo_prior_onset_rate', 'log_repo_prior_eligible']
    for i in rng.choice(runs.index[runs['eligible']], size=15, replace=False):
        repo = runs[runs['repo'] == runs.loc[i, 'repo']].copy()
        later = repo['updated_at'] >= runs.loc[i, 'created_at']
        repo.loc[later, 'fail'] = ~repo.loc[later, 'fail']
        repo = add_labels(repo.drop(columns=['prev_fail', 'eligible', 'y', 'same_commit']))
        again = repo_prior_onset(repo, ns(repo['created_at']), ns(repo['updated_at']))
        assert np.allclose(again[repo.index.get_loc(i)], feats.loc[i, cols].to_numpy(dtype=float)), i


def test_leakage_2_shuffled_labels_fall_to_the_prevalence(full):
    runs, feats = full
    r = shuffled_label_check(runs, feats)
    assert r['ap_shuffled_labels'] < 1.5 * r['prevalence'], r
    assert r['ap_true_labels'] > 5 * r['prevalence'], r

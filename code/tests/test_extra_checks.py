"""The extra checks: untrained networks see no label, and the recent-failure bands cover every run once."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from extra_checks import by_recent_failures, h4_drop_interval, model_agreement, untrained_scores  # noqa: E402


def test_untrained_scores_fill_every_row_and_repeat():
    X = np.random.default_rng(0).normal(size=(60, 4))
    folds = [(np.arange(30, 60), np.arange(30)), (np.arange(30), np.arange(30, 60))]
    s = untrained_scores(X, folds, (8, 4), 1)
    assert ((s > 0) & (s < 1)).all() and np.array_equal(s, untrained_scores(X, folds, (8, 4), 1))


def test_bands_cover_every_run_once():
    rate, y = np.array([0, .1, .3, 1, 0, .05, .2, .5]), np.ones(8, int)
    flag = np.array([0, 0, 1, 1, 0, 1, 0, 1], bool)
    out = by_recent_failures(rate, y, flag)
    assert [b['runs'] for b in out.values()] == [2, 2, 2, 2]
    assert [b['recall'] for b in out.values()] == [0, .5, .5, 1]


def test_h4_drop_is_zero_for_equal_lifts():
    r = h4_drop_interval([8, 8, 8], [8, 8, 8], n=100)
    assert r['drop'] == 0 and r['ci'] == [0, 0]


def test_model_agreement_counts_and_identical_models():
    y, fold = np.array([1, 1, 1, 0, 1, 0]), np.array([1, 1, 1, 1, 2, 2])
    s = np.array([.9, .8, .2, .1, .7, .3])
    a, b = np.array([1, 1, 0, 0, 1, 0], bool), np.array([1, 0, 0, 0, 1, 0], bool)
    out = model_agreement(y, fold, {'a': s, 'b': s}, {'a': a, 'b': b})
    assert out['onsets_caught_by_n_models'] == [1, 1, 2]
    assert abs(out['rank_correlation']['a_b'] - 1) < 1e-12 and out['average_rank_mean_ap'] == 1

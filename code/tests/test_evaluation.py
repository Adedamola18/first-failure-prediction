"""Phase 4 tests: metrics on hand-made cases, the significance tools, and the two split protocols."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from evaluation import (at_threshold, average_precision, bootstrap_ci, evaluate, holm, paired_wilcoxon,  # noqa: E402
                        per_repo_ap, precision_at_budget, threshold_for_budget, threshold_max_f1)
from splits import protocol_b, protocol_b_inner, time_folds, within_project_time_folds  # noqa: E402


def test_average_precision_perfect_and_random():
    y = np.array([0] * 97 + [1] * 3)
    assert average_precision(y, y.astype(float)) == 1.0
    rng = np.random.default_rng(0)
    y = (rng.random(200_000) < 0.03).astype(int)
    assert abs(average_precision(y, rng.random(len(y))) - 0.03) < 0.005   # random guessing scores the prevalence


def test_precision_at_budget_by_hand():
    y = np.array([1, 0, 1, 0, 0, 0, 0, 0, 0, 0])
    s = np.array([.9, .8, .7, .6, .5, .4, .3, .2, .1, .0])
    assert precision_at_budget(y, s, 0.1) == 1.0     # top 1 of 10
    assert precision_at_budget(y, s, 0.2) == 0.5     # top 2
    assert precision_at_budget(y, s, 0.3) == pytest.approx(2 / 3)


def test_thresholds_and_counts():
    y = np.array([1, 1, 0, 1, 0, 0])
    s = np.array([.9, .8, .7, .6, .2, .1])
    assert threshold_max_f1(y, s) == .6               # flags the top 4: precision 3/4, recall 1, F1 0.857
    m = at_threshold(y, s, .6)
    assert (m['precision'], m['recall'], m['flagged']) == (0.75, 1.0, 4)
    assert at_threshold(y, s, 2.0) == {'precision': 0.0, 'recall': 0.0, 'f1': 0.0, 'flagged': 0}
    assert threshold_for_budget(np.arange(100.0), 0.05) == pytest.approx(94.05)


def test_bootstrap_interval_contains_the_estimate_and_is_reproducible():
    rng = np.random.default_rng(1)
    y = (rng.random(5000) < 0.05).astype(int)
    s = y * 0.5 + rng.random(5000)
    lo, hi = bootstrap_ci(y, s, average_precision, n_boot=300, seed=3)
    assert lo < average_precision(y, s) < hi
    assert (lo, hi) == bootstrap_ci(y, s, average_precision, n_boot=300, seed=3)
    groups = np.repeat(np.arange(50), 100)
    glo, ghi = bootstrap_ci(y, s, average_precision, n_boot=300, seed=3, groups=groups)
    assert glo < average_precision(y, s) < ghi


def test_holm_matches_a_worked_example():
    # sorted p: .005, .01, .03, .04 -> 4*.005=.02, 3*.01=.03, 2*.03=.06, 1*.04=.04 -> monotone .06
    assert holm([0.01, 0.04, 0.03, 0.005]) == pytest.approx([0.03, 0.06, 0.06, 0.02])


def test_wilcoxon_and_per_repo():
    model = pd.Series(np.linspace(0.2, 0.6, 12), index=[f'r{i}' for i in range(12)])
    base = model - 0.1
    r = paired_wilcoxon(model, base)
    assert r['wins'] == 12 and r['p'] < 0.001
    assert paired_wilcoxon(model, model)['p'] == 1.0
    y = np.array([1, 0, 0, 1, 0, 0])
    s = np.array([.9, .1, .2, .3, .8, .1])
    ap = per_repo_ap(y, s, ['a', 'a', 'a', 'b', 'b', 'b'])
    assert ap['a'] == 1.0 and ap['b'] == 0.5


def test_evaluate_reports_every_metric():
    rng = np.random.default_rng(2)
    y = (rng.random(3000) < 0.04).astype(int)
    s = y * 0.3 + rng.random(3000)
    out = evaluate(y, s, thr=0.9, n_boot=100)
    for key in ('ap', 'ap_ci', 'prevalence', 'ap_over_prevalence', 'precision_top1', 'precision_top5', 'at_threshold'):
        assert key in out
    assert out['ap_ci'][0] <= out['ap'] <= out['ap_ci'][1]


def test_time_folds_never_test_on_the_past():
    rng = np.random.default_rng(4)
    times = rng.permutation(1000)
    folds = time_folds(times)
    assert len(folds) == 5
    for tr, te in folds:
        assert times[tr].max() < times[te].min()        # every test block comes after its training data
    tested = np.concatenate([te for _, te in folds])
    assert len(tested) == len(set(tested))             # no run is tested twice


def test_protocol_b_keeps_repositories_apart():
    groups = np.repeat([f'repo{i}' for i in range(30)], 20)
    outer = protocol_b(groups)
    assert len(outer) == 5
    held = []
    for tr, te in outer:
        assert not set(groups[tr]) & set(groups[te])
        held += list(set(groups[te]))
        for itr, iva in protocol_b_inner(tr, groups):
            assert not set(groups[itr]) & set(groups[iva])
            assert set(groups[iva]) <= set(groups[tr])  # tuning never sees the held-out repositories
    assert sorted(held) == sorted(set(groups))           # every repository is held out exactly once


def test_platt_scaling_fixes_inflated_scores_and_keeps_the_ranking():
    from evaluation import brier, expected_calibration_error, fit_platt
    rng = np.random.default_rng(3)
    true_p = rng.uniform(0.0, 0.1, 20000)
    y = (rng.random(20000) < true_p).astype(int)
    inflated = true_p ** 0.3                                             # same order, far too high
    f = fit_platt(y[:10000], inflated[:10000])
    after = f(inflated[10000:])
    assert expected_calibration_error(y[10000:], after) < 0.2 * expected_calibration_error(y[10000:], inflated[10000:])
    assert brier(y[10000:], after) < brier(y[10000:], inflated[10000:])
    assert average_precision(y[10000:], after) == average_precision(y[10000:], inflated[10000:])


def test_within_project_time_folds_test_only_later_runs_of_each_project():
    rng = np.random.default_rng(4)
    groups = rng.choice(['a', 'b', 'c'], 600)
    times = rng.random(600)
    seen = np.zeros(600, int)
    for tr, te in within_project_time_folds(times, groups):
        seen[te] += 1
        for g in 'abc':
            trg, teg = tr[groups[tr] == g], te[groups[te] == g]
            assert times[trg].max() < times[teg].min()          # every tested run is later than its project's training runs
    assert seen.max() == 1 and (seen == 0).sum() == sum(len(np.array_split(np.flatnonzero(groups == g), 6)[0]) for g in 'abc')

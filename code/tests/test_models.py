"""Phase 5 tests: the hand-written logistic regression is correct, and the baselines behave as defined."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from evaluation import average_precision  # noqa: E402
from models import (LogisticRegressionGD, always_pass, class_weights, persistence, prevalence_random,  # noqa: E402
                    sklearn_check)


def toy(n=4000, d=5, seed=0, rate=0.06):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, d)) * rng.uniform(0.5, 3, d) + rng.normal(size=d)
    z = X @ rng.normal(size=d) * 0.6 + np.log(rate / (1 - rate))
    y = (rng.random(n) < 1 / (1 + np.exp(-z))).astype(float)
    return X, y


def test_class_weights_split_the_loss_in_half():
    y = np.array([1, 0, 0, 0, 0, 0, 0, 0, 0, 0])
    c = class_weights(y)
    assert c[y == 1].sum() == c[y == 0].sum() == len(y) / 2


def test_gradient_matches_finite_differences():
    X, y = toy(500)
    m = LogisticRegressionGD(lam=0.05)
    Xd, yy, c = m._prepare(X, y)
    beta = np.random.default_rng(1).normal(size=Xd.shape[1]) * 0.3
    g = m.gradient(beta, Xd, yy, c)
    h = 1e-6
    num = np.array([(m.loss(beta + h * e, Xd, yy, c) - m.loss(beta - h * e, Xd, yy, c)) / (2 * h) for e in np.eye(len(beta))])
    assert np.allclose(g, num, atol=1e-6)


def test_loss_never_increases_during_gradient_descent():
    X, y = toy()
    m = LogisticRegressionGD(lam=1e-3, max_iter=400).fit(X, y)
    assert np.all(np.diff(m.history_) <= 1e-12)


def test_gradient_descent_newton_and_sklearn_reach_the_same_beta():
    X, y = toy()
    lam = 1e-2
    gd = LogisticRegressionGD(lam=lam).fit(X, y)          # default stopping rule: beta changes < 1e-6
    assert gd.converged_
    nr = LogisticRegressionGD(lam=lam).fit_newton(X, y)
    sk = sklearn_check(X, y, lam)
    assert np.allclose(gd.beta_, nr.beta_, atol=1e-4)
    assert np.allclose(nr.beta_, sk, atol=1e-4)
    assert nr.n_iter_ < 15            # Newton: a few big steps
    assert gd.n_iter_ > nr.n_iter_    # gradient descent: many small ones


def test_baselines():
    y = np.array([0] * 97 + [1] * 3)
    assert average_precision(y, always_pass(len(y))) == 0.03           # M0 scores exactly the prevalence
    rng_y = (np.random.default_rng(5).random(100_000) < 0.03).astype(int)
    assert abs(average_precision(rng_y, prevalence_random(len(rng_y))) - 0.03) < 0.005   # M2 about the prevalence
    f = pd.DataFrame({'log_runs_since_fail': [0.0, 0.0, np.log1p(3)], 'never_failed': [0.0, 1.0, 0.0]})
    assert persistence(f).tolist() == [1.0, 0.0, 0.0]                  # M1: latest known outcome was a failure

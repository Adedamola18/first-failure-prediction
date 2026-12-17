"""Model tests: the hand-written neural network is correct, and the baselines behave as defined."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from evaluation import average_precision  # noqa: E402
from models import MLP, LogisticRegressionGD, always_pass, class_weights, gradient_check, persistence, prevalence_random, xgboost  # noqa: E402


def toy(n=4000, d=5, seed=0, rate=0.06):
    """A curved (non-linear) rule, so a network has something to learn that a straight line misses."""
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, d))
    z = 1.5 * (X[:, 0] ** 2 - 1) - 1.0 * X[:, 1] * X[:, 2] + np.log(rate / (1 - rate))
    y = (rng.random(n) < 1 / (1 + np.exp(-z))).astype(float)
    return X, y


def test_class_weights_split_the_loss_in_half():
    y = np.array([1, 0, 0, 0, 0, 0, 0, 0, 0, 0])
    c = class_weights(y)
    assert c[y == 1].sum() == c[y == 0].sum() == len(y) / 2


def test_backpropagation_matches_finite_differences():
    X, y = toy(300)
    assert gradient_check(MLP(hidden=(8, 4), lam=0.05), X, y) < 1e-6


def test_training_lowers_the_loss_and_learns_a_curved_rule():
    X, y = toy()
    m = MLP(hidden=(16, 8), epochs=40, lr=3e-3).fit(X[:3000], y[:3000])
    assert m.history_[-1] < m.history_[0]
    assert average_precision(y[3000:], m.predict_proba(X[3000:])) > 2 * y[3000:].mean()


def test_logistic_regression_descends_and_matches_sklearn():
    rng = np.random.default_rng(1)
    X = rng.normal(size=(3000, 4))
    y = (rng.random(3000) < 1 / (1 + np.exp(-(X @ [1.0, -2.0, 0.5, 0.0] - 3)))).astype(float)
    m = LogisticRegressionGD(lam=0.01).fit(X, y)
    assert m.converged_ and all(b <= a + 1e-12 for a, b in zip(m.history_, m.history_[1:]))   # J never rises
    from sklearn.linear_model import LogisticRegression                 # same objective: C = 1 / (n * lambda), balanced weights
    sk = LogisticRegression(C=1 / (3000 * 0.01), class_weight='balanced', tol=1e-10, max_iter=10000).fit((X - m.mu_) / m.sd_, y)
    assert np.allclose(m.beta_, np.r_[sk.intercept_, sk.coef_[0]], atol=1e-3)


def test_xgboost_accepts_the_class_weights():
    X, y = toy()
    m = xgboost(n_estimators=50).fit(X[:3000], y[:3000], sample_weight=class_weights(y[:3000]))
    assert average_precision(y[3000:], m.predict_proba(X[3000:])[:, 1]) > 2 * y[3000:].mean()


def test_baselines():
    y = np.array([0] * 97 + [1] * 3)
    assert average_precision(y, always_pass(len(y))) == 0.03           # M0 scores exactly the prevalence
    rng_y = (np.random.default_rng(5).random(100_000) < 0.03).astype(int)
    assert abs(average_precision(rng_y, prevalence_random(len(rng_y))) - 0.03) < 0.005   # M2 about the prevalence
    f = pd.DataFrame({'log_runs_since_fail': [0.0, 0.0, np.log1p(3)], 'never_failed': [0.0, 1.0, 0.0]})
    assert persistence(f).tolist() == [1.0, 0.0, 0.0]                  # M1: latest known outcome was a failure

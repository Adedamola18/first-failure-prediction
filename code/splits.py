"""Phase 4: the two evaluation protocols. All splits return positions into the eligible-run arrays.

Protocol A (does it work tomorrow?): the final 15% of runs by creation time is the test set, used once.
  Lambda and the threshold are tuned by 5-fold forward-chaining cross-validation on the first 85%:
  each fold trains on earlier runs and validates on the block that follows.
Protocol B (does it work on a new project?): grouped 5-fold cross-validation with the repository as
  the group, so each fold holds out whole repositories. Tuning inside a fold uses the training
  repositories only, again grouped by repository.
No split shuffles runs, because a shuffled split puts future runs into training.
"""
import numpy as np
from sklearn.model_selection import GroupKFold, TimeSeriesSplit

from config import N_FOLDS, TEST_FRACTION


def time_order(times):
    return np.argsort(np.asarray(times), kind='mergesort')


def protocol_a(times, test_fraction=TEST_FRACTION, n_folds=N_FOLDS):
    """Return (dev, test, folds). folds = [(train, val), ...], forward-chaining inside dev."""
    order = time_order(times)
    cut = int(len(order) * (1 - test_fraction))
    dev, test = order[:cut], order[cut:]
    folds = [(dev[tr], dev[va]) for tr, va in TimeSeriesSplit(n_splits=n_folds).split(dev)]
    return dev, test, folds


def protocol_b(groups, n_folds=N_FOLDS):
    """Outer folds: [(train, test), ...], each test fold holds out whole repositories."""
    groups = np.asarray(groups)
    idx = np.arange(len(groups))
    return [(tr, te) for tr, te in GroupKFold(n_splits=n_folds).split(idx, groups=groups)]


def protocol_b_inner(train, groups, n_folds=N_FOLDS):
    """Tuning folds inside one Protocol B training set, grouped by repository."""
    groups = np.asarray(groups)
    return [(train[tr], train[va]) for tr, va in GroupKFold(n_splits=n_folds).split(train, groups=groups[train])]

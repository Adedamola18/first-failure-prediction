"""The cross-validation splits. All splits return positions into the eligible-run arrays.

There is no separate hold-out set: every evaluation is cross-validation over all eligible runs.
Main protocol (protocol_b): 5-fold cross-validation grouped by repository, so each fold holds out whole
  repositories and every run is tested exactly once. Tuning inside a fold uses only that fold's
  training repositories, again grouped by repository (protocol_b_inner).
Time check (time_folds): 5-fold forward-chaining over the whole timeline. Each fold trains on earlier
  runs and tests on the next block, so the earliest block is never tested.
Time check within projects (within_project_time_folds): the same, but the blocks are cut inside each project.
No split shuffles runs, because a shuffled split puts future runs and the same project into training.
"""
import numpy as np
from sklearn.model_selection import GroupKFold, TimeSeriesSplit

from config import N_FOLDS


def time_order(times):
    return np.argsort(np.asarray(times), kind='mergesort')


def time_folds(times, n_folds=N_FOLDS):
    """Forward-chaining folds over all runs: [(train, test), ...], each test block later than its training runs."""
    order = time_order(times)
    return [(order[tr], order[te]) for tr, te in TimeSeriesSplit(n_splits=n_folds).split(order)]


def within_project_time_folds(times, groups, n_folds=N_FOLDS):
    """Forward-chaining folds inside each project: [(train, test), ...].

    Each project's runs are cut, in time order, into n_folds + 1 equal blocks. Fold k tests block k of every
    project and trains on the earlier blocks of every project, so every tested run is later than its project's
    training runs, and the first block of each project is never tested.
    """
    times, groups = np.asarray(times), np.asarray(groups)
    block = np.zeros(len(times), int)
    for g in np.unique(groups):
        idx = np.flatnonzero(groups == g)
        for b, part in enumerate(np.array_split(idx[np.argsort(times[idx], kind='mergesort')], n_folds + 1)):
            block[part] = b
    return [(np.flatnonzero(block < k), np.flatnonzero(block == k)) for k in range(1, n_folds + 1)]


def protocol_b(groups, n_folds=N_FOLDS):
    """Outer folds: [(train, test), ...], each test fold holds out whole repositories."""
    groups = np.asarray(groups)
    idx = np.arange(len(groups))
    return [(tr, te) for tr, te in GroupKFold(n_splits=n_folds).split(idx, groups=groups)]


def protocol_b_inner(train, groups, n_folds=N_FOLDS):
    """Tuning folds inside one Protocol B training set, grouped by repository."""
    groups = np.asarray(groups)
    return [(train[tr], train[va]) for tr, va in GroupKFold(n_splits=n_folds).split(train, groups=groups[train])]

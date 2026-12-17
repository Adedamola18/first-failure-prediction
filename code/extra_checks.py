"""Checks behind seven statements of the report. Run after experiments.py. Writes results/extra_checks.json.

1. Untrained networks: random weights, no labels. Shows how high a random function of the features can score, which is the
   explanation given for the shuffled-label check.
2. Recall and alarms of the network by the failure rate of the workflow over its last 20 runs.
3. Gap between the network and XGBoost in each project.
4. Uncertainty of the H4 drop, by resampling the five folds of each test.
5. Agreement of the four models with history: do they miss the same first failures?
6. Learning curves of the network over 20 epochs (the only part that trains). They describe training and choose nothing.
7. Two example runs, picked by a fixed rule: the caught and the missed first failure with the median risk of their group.
"""
import json
from itertools import combinations

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from config import RESULTS
from evaluation import average_precision
from features import A_COLS, B_COLS, C_COLS
from models import MLP
from splits import protocol_b

N_NETWORKS = 200
HISTORY_MODELS = ('M4', 'M5', 'M7', 'M6')
CURVE_EPOCHS = 20
BANDS = {'no failure': (-1.0, 0.0), 'up to 10%': (0.0, 0.1), '10% to 30%': (0.1, 0.3), 'over 30%': (0.3, 1.0)}


def untrained_scores(X, folds, hidden, seed):
    """Out-of-fold scores of one network with its starting weights in every fold. It never sees a label."""
    s = np.zeros(len(X))
    for tr, te in folds:
        m = MLP(hidden=tuple(hidden), seed=seed)
        m.mu_, m.sd_ = X[tr].mean(axis=0), X[tr].std(axis=0)
        m.sd_[m.sd_ == 0] = 1.0
        m.params_ = m.init_params(X.shape[1], np.random.default_rng(seed))
        s[te] = m.predict_proba(X[te])
    return s


def by_recent_failures(rate, y, flag):
    out = {}
    for name, (lo, hi) in BANDS.items():
        b = (rate > lo) & (rate <= hi)
        n = int(y[b].sum())
        out[name] = {'runs': int(b.sum()), 'share_of_runs': float(b.mean()), 'onsets': n, 'share_of_onsets': float(n / y.sum()),
                     'alarms': int(flag[b].sum()), 'caught': int((flag & (y == 1) & b).sum()), 'recall': float(flag[b & (y == 1)].mean())}
    return out


def h4_drop_interval(unseen, later, n=100_000, seed=0):
    """Drop in mean lift, with a 95% interval from resampling the folds of each test. Five folds each, so it is rough."""
    rng = np.random.default_rng(seed)
    b = 1 - rng.choice(unseen, (n, len(unseen))).mean(axis=1) / rng.choice(later, (n, len(later))).mean(axis=1)
    return {'drop': float(1 - np.mean(unseen) / np.mean(later)), 'ci': np.percentile(b, [2.5, 97.5]).tolist()}



def model_agreement(y, fold, scores, flags):
    """How many of the models caught each first failure, how alike they rank the runs, and the AP of their average rank."""
    caught = np.sum([flags[m][y == 1] for m in scores], axis=0)
    counts = np.bincount(caught, minlength=len(scores) + 1)
    ks = np.unique(fold)
    rank = np.mean([pd.Series(s).groupby(fold).rank(pct=True).to_numpy() for s in scores.values()], axis=0)
    return {'onsets_caught_by_n_models': counts.tolist(), 'share_caught_by_n_models': (counts / counts.sum()).tolist(),
            'rank_correlation': {f'{a}_{b}': float(np.mean([spearmanr(scores[a][fold == k], scores[b][fold == k])[0] for k in ks]))
                                 for a, b in combinations(scores, 2)},
            'average_rank_mean_ap': float(np.mean([average_precision(y[fold == k], rank[fold == k]) for k in ks]))}


def learning_curves(X, y, folds, settings):
    """Training loss and AP on the held-out projects after every epoch, one network per fold."""
    out = {'epochs': CURVE_EPOCHS, 'train_loss': [], 'heldout_ap': []}
    for tr, te in folds:
        m = MLP(hidden=tuple(settings['hidden']), lam=settings['lam'], epochs=CURVE_EPOCHS)
        m.fit(X[tr], y[tr], X_val=X[te], checkpoints=range(1, CURVE_EPOCHS + 1))
        out['train_loss'].append([float(v) for v in m.history_])
        out['heldout_ap'].append([float(average_precision(y[te], m.val_scores_[e])) for e in range(1, CURVE_EPOCHS + 1)])
    return out


def median_case(d, group, risk):
    """The run of a group with the median risk (lower middle, ties by run id)."""
    g = d.loc[group].assign(risk=risk[group]).sort_values(['risk', 'run_id'])
    r = g.iloc[(len(g) - 1) // 2]
    return {'project': r['repo'], 'event': r['event'], 'created_at': str(r['created_at']), 'lines_changed': int(r['total_churn']),
            'files_changed': int(r['files_modified']), 'same_commit': bool(r['same_commit']), 'fail_rate_20': float(r['fail_rate_20']),
            'runs_since_fail': int(round(np.expm1(r['log_runs_since_fail']))), 'finished_runs': int(round(np.expm1(r['log_finished_runs']))),
            'never_failed': bool(r['never_failed']), 'calibrated_risk': float(r['risk'])}


if __name__ == '__main__':
    allf = pd.read_pickle(RESULTS / 'features.pkl')
    d = allf[allf['eligible']].reset_index(drop=True)
    y, X = d['y'].to_numpy(), d[A_COLS + B_COLS + C_COLS].to_numpy(dtype=float)
    cv = json.loads((RESULTS / 'cv_results.json').read_text())
    oof = dict(np.load(RESULTS / 'cv_oof.npz'))
    flags = {m: oof[f'flag_{m}'].astype(bool) for m in HISTORY_MODELS}
    flag = flags['M6']
    folds = protocol_b(d['repo'].to_numpy())
    ap = np.array([average_precision(y, untrained_scores(X, folds, cv['final_settings']['hidden'], s)) for s in range(N_NETWORKS)])
    missed = (y == 1) & ~flag
    rate = d['fail_rate_20'].to_numpy()
    gap = pd.Series(cv['per_repo_ap']['M6']) - pd.Series(cv['per_repo_ap']['M5'])
    lift = lambda folds_, get: [get(f) / f['prevalence'] for f in folds_]
    res = {'untrained_networks': {'networks': N_NETWORKS, 'mean': float(ap.mean()), 'min': float(ap.min()), 'max': float(ap.max())},
           'by_recent_failure_rate': by_recent_failures(rate, y, flag),
           'missed_onsets': {'onsets': int(missed.sum()), 'share_no_failure_in_last_20': float((rate[missed] == 0).mean()),
                             'share_at_most_10_percent': float((rate[missed] <= 0.1).mean())},
           'gap_to_xgboost_per_project': {'projects': len(gap), 'median': float(gap.median()), 'min': float(gap.min()), 'max': float(gap.max()),
                                          'within_0.01': int((gap.abs() <= 0.01).sum())},
           'h4_drop': h4_drop_interval(lift(cv['folds'], lambda f: f['M6']['ap']),
                                       lift(cv['time_check_within_projects']['folds'], lambda f: f['ap'])),
           'model_agreement': model_agreement(y, oof['fold'], {m: oof[f'score_{m}'] for m in HISTORY_MODELS}, flags),
           'learning_curves': learning_curves(X, y, folds, cv['final_settings']),
           'example_runs': {'caught': median_case(d, (y == 1) & flag, oof['platt_M6']), 'missed': median_case(d, missed, oof['platt_M6'])}}
    (RESULTS / 'extra_checks.json').write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))

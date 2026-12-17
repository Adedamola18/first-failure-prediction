"""Phase 3: build the three feature groups for every run, using only what is known when the run is created.

Prediction time is the run's creation time (created_at). A past run's outcome counts as known
only once that run has finished (updated_at earlier than the current run's created_at).
About a quarter of eligible runs start before their predecessor finishes, so history built
from the run order alone would leak outcomes that nobody had seen yet.

Group A, change:  the commit that triggered the run (log-scaled sizes, merge flag, same-commit flag).
Group B, trigger: event type, main-branch flag.
Group C, history: recent failure rates, EWMA, time and runs since the last failure, prior repository onset rate.

Excluded on purpose: run_attempt. The file stores the final attempt number, which is set when a
person reruns a run, usually after it failed (onset rate 8.1% for reruns against 2.7%).

Run: .venv/bin/python features.py   (writes results/features.pkl and results/phase3_leakage.json)
"""
import json
from collections import deque

import numpy as np
import pandas as pd

from config import RESULTS, SEED

EWMA_ALPHA = 0.3
WINDOWS = (5, 10, 20)
MAIN_BRANCHES = {'main', 'master', 'dev', 'develop', 'trunk'}
EVENTS = ['push', 'pull_request', 'schedule', 'status', 'dynamic', 'issue_comment', 'workflow_run', 'issues']
NO_FAILURE_HOURS = 24 * 365  # stands in for "this workflow has not failed yet"

A_COLS = ['log_additions', 'log_deletions', 'log_churn', 'log_files', 'log_churn_per_file', 'log_msg_len',
          'is_merge', 'log_time_since_last_commit', 'same_commit']
B_COLS = ['main_branch'] + [f'event_{e}' for e in EVENTS] + ['event_other']
C_COLS = [f'fail_rate_{k}' for k in WINDOWS] + ['fail_ewma', 'log_runs_since_fail', 'log_hours_since_fail',
          'never_failed', 'log_hours_since_prev_run', 'prev_finished', 'log_finished_runs',
          'repo_prior_onset_rate', 'log_repo_prior_eligible']


def change_features(runs):
    f = pd.DataFrame(index=runs.index)
    f['log_additions'] = np.log1p(runs['additions'])
    f['log_deletions'] = np.log1p(runs['deletions'])
    f['log_churn'] = np.log1p(runs['total_churn'])
    f['log_files'] = np.log1p(runs['files_modified'])
    f['log_churn_per_file'] = np.log1p(runs['total_churn'] / runs['files_modified'].clip(lower=1))
    f['log_msg_len'] = np.log1p(runs['msg_len'])
    f['is_merge'] = runs['is_merge'].astype(float)
    f['log_time_since_last_commit'] = np.log1p(runs['time_since_last_commit'].clip(lower=0))
    f['same_commit'] = runs['same_commit'].astype(float)
    return f


def trigger_features(runs):
    f = pd.DataFrame(index=runs.index)
    f['main_branch'] = runs['head_branch'].isin(MAIN_BRANCHES).astype(float)
    for e in EVENTS:
        f[f'event_{e}'] = runs['event'].eq(e).astype(float)
    f['event_other'] = (~runs['event'].isin(EVENTS)).astype(float)
    return f


def workflow_history(created, updated, fail):
    """History features for one workflow. Inputs are arrays in creation order.

    A run's outcome joins the history only once it has finished before the current run's creation,
    and the history is kept in the order in which outcomes became known (finish order).
    """
    n = len(created)
    out = np.zeros((n, 9))
    by_finish = np.argsort(updated, kind='mergesort')
    p = 0
    windows = {k: deque(maxlen=k) for k in WINDOWS}
    ewma = 0.0
    finished = 0
    runs_since_fail = 0
    last_fail_time = None
    for i in range(n):
        while p < n and updated[by_finish[p]] < created[i]:
            j = by_finish[p]
            outcome = float(fail[j])
            for k in WINDOWS:
                windows[k].append(outcome)
            ewma = outcome if finished == 0 else EWMA_ALPHA * outcome + (1 - EWMA_ALPHA) * ewma
            finished += 1
            if fail[j]:
                runs_since_fail = 0
                last_fail_time = updated[j] if last_fail_time is None else max(last_fail_time, updated[j])
            else:
                runs_since_fail += 1
            p += 1
        rates = [np.mean(windows[k]) if windows[k] else 0.0 for k in WINDOWS]
        hours_fail = NO_FAILURE_HOURS if last_fail_time is None else (created[i] - last_fail_time) / 3.6e12
        hours_prev = 0.0 if i == 0 else (created[i] - created[i - 1]) / 3.6e12
        prev_finished = 0.0 if i == 0 else float(updated[i - 1] < created[i])
        out[i] = rates + [ewma, np.log1p(runs_since_fail), np.log1p(hours_fail), float(last_fail_time is None),
                          np.log1p(hours_prev), prev_finished]
    return out, finished


def ns(series):
    """UTC timestamps as int64 nanoseconds."""
    return series.dt.tz_convert('UTC').dt.tz_localize(None).to_numpy().astype('datetime64[ns]').astype(np.int64)


def history_features(runs):
    """Group C for all runs. Expects runs ordered by workflow, then creation time (data.order_runs)."""
    created = ns(runs['created_at'])
    updated = ns(runs['updated_at'])
    fail = runs['fail'].to_numpy()
    cols = [f'fail_rate_{k}' for k in WINDOWS] + ['fail_ewma', 'log_runs_since_fail', 'log_hours_since_fail',
                                                  'never_failed', 'log_hours_since_prev_run', 'prev_finished']
    hist = np.zeros((len(runs), len(cols)))
    finished_counts = np.zeros(len(runs))
    for _, idx in runs.groupby('workflow_id', sort=False).indices.items():
        block, _ = workflow_history(created[idx], updated[idx], fail[idx])
        hist[idx] = block[:, :9]
        # finished runs before each creation time, counted with a sorted search
        finished_counts[idx] = np.searchsorted(np.sort(updated[idx]), created[idx], side='left')
    f = pd.DataFrame(hist, index=runs.index, columns=cols)
    f['log_finished_runs'] = np.log1p(finished_counts)
    f[['repo_prior_onset_rate', 'log_repo_prior_eligible']] = repo_prior_onset(runs, created, updated)
    return f


def repo_prior_onset(runs, created, updated):
    """Onset rate of earlier eligible runs in the same repository whose label was known before this run was created.

    A label is known once both the run and its predecessor have finished.
    """
    prev_updated = ns(runs.groupby('workflow_id')['updated_at'].shift().fillna(runs['updated_at']))
    known_at = np.where(runs['eligible'].to_numpy(), np.maximum(updated, prev_updated), np.iinfo(np.int64).max)
    out = np.zeros((len(runs), 2))
    elig = runs['eligible'].to_numpy()
    y = runs['y'].to_numpy()
    for _, idx in runs.groupby('repo', sort=False).indices.items():
        e = idx[elig[idx]]
        order = np.argsort(known_at[e], kind='mergesort')
        times = known_at[e][order]
        cum_onsets = np.concatenate([[0], np.cumsum(y[e][order] == 1)])
        k = np.searchsorted(times, created[idx], side='left')  # labels known strictly before creation
        cnt = k.astype(float)
        out[idx, 0] = np.where(cnt > 0, cum_onsets[k] / np.maximum(cnt, 1), 0.0)
        out[idx, 1] = np.log1p(cnt)
    return out


def build_features(runs):
    """All three groups for every run in `runs` (the ordered, labelled pass/fail runs from data.build)."""
    return pd.concat([change_features(runs), trigger_features(runs), history_features(runs)], axis=1)[A_COLS + B_COLS + C_COLS]


def brute_force_history(runs, i):
    """Recompute row i's workflow history from scratch, by filtering on finish time. Used by the leakage test."""
    r = runs.loc[i]
    wf = runs[runs['workflow_id'] == r['workflow_id']]
    seen = wf[wf['updated_at'] < r['created_at']].sort_values('updated_at', kind='mergesort')
    outcomes = seen['fail'].astype(float).to_numpy()
    rates = [outcomes[-k:].mean() if len(outcomes) else 0.0 for k in WINDOWS]
    ewma = 0.0
    for t, o in enumerate(outcomes):
        ewma = o if t == 0 else EWMA_ALPHA * o + (1 - EWMA_ALPHA) * ewma
    fails = np.flatnonzero(outcomes == 1)
    runs_since = len(outcomes) if len(fails) == 0 else len(outcomes) - 1 - fails[-1]
    return np.array(rates + [ewma, np.log1p(runs_since)])

 
def shuffled_label_check(runs, feats, seed=SEED):
    """Leakage test 2: grouped 5-fold cross-validation over all eligible runs, training labels permuted in every fold.

    With permuted labels the pooled average precision must fall to the prevalence; with the true labels it must not.
    """
    from evaluation import average_precision
    from models import class_weights, xgboost
    from splits import protocol_b

    elig = runs['eligible'].to_numpy()
    X, y, repo = feats.to_numpy(dtype=float)[elig], runs['y'].to_numpy()[elig], runs['repo'].to_numpy()[elig]
    rng = np.random.default_rng(seed)

    def cv_ap(shuffle):
        s = np.zeros(len(y))
        for tr, te in protocol_b(repo):
            labels = rng.permutation(y[tr]) if shuffle else y[tr]
            s[te] = xgboost(n_estimators=200).fit(X[tr], labels, sample_weight=class_weights(labels)).predict_proba(X[te])[:, 1]
        return average_precision(y, s)

    return {'model': 'XGBoost', 'protocol': 'grouped 5-fold cross-validation over all eligible runs',
            'prevalence': float(y.mean()), 'ap_shuffled_labels': cv_ap(True), 'ap_true_labels': cv_ap(False)}


if __name__ == '__main__':
    from data import build
    raw, runs = build()
    feats = build_features(runs)
    RESULTS.mkdir(exist_ok=True)
    pd.concat([runs.drop(columns=[c for c in feats.columns if c in runs.columns]), feats], axis=1).to_pickle(RESULTS / 'features.pkl')
    elig = runs['eligible']
    print('features', feats.shape[1], '| A', len(A_COLS), 'B', len(B_COLS), 'C', len(C_COLS))
    print('eligible runs whose predecessor had not finished at creation:', int((feats.loc[elig, 'prev_finished'] == 0).sum()))
    check = shuffled_label_check(runs, feats)
    (RESULTS / 'phase3_leakage.json').write_text(json.dumps(check, indent=2))
    print(json.dumps(check, indent=2))

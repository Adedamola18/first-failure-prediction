"""Phase 2: load the runs, order them within each workflow, and build the onset label.

A run is eligible when the previous pass/fail run of the same workflow passed.
Its label y is 1 when it fails (an onset) and 0 when it passes.

Runs are ordered by creation time, then run number. A rerun gets a new start time
but keeps its creation time and run number, so creation time is the order in which
the runs were triggered. Ordering by start time puts reruns out of place.

Run: .venv/bin/python data.py   (writes results/phase2_summary.json)
"""
import json

import numpy as np
import pandas as pd

from config import DATA_PATH, EXPECTED, RESULTS

COLUMNS = ['run_id', 'repo', 'workflow_id', 'head_sha', 'conclusion', 'event', 'head_branch',
           'run_number', 'run_attempt', 'created_at', 'run_started_at', 'updated_at',
           'additions', 'deletions', 'total_churn', 'files_modified', 'msg_len', 'is_merge',
           'num_parents', 'time_since_last_commit']
TIMES = ['created_at', 'run_started_at', 'updated_at']


def load_raw(path=DATA_PATH):
    return pd.read_csv(path, low_memory=False)


def pass_fail_runs(raw):
    """Runs that belong to a workflow and ended in success or failure; skipped and cancelled runs are dropped."""
    runs = raw.loc[raw['workflow_id'].notna() & raw['conclusion'].isin(['success', 'failure']), COLUMNS].copy()
    for col in TIMES:
        runs[col] = pd.to_datetime(runs[col], utc=True)
    runs['fail'] = runs['conclusion'].eq('failure')
    return runs


def order_runs(runs):
    """Sort within each workflow by creation time, then run number (stable sort), and number the runs."""
    runs = runs.sort_values(['workflow_id', 'created_at', 'run_number'], kind='mergesort').reset_index(drop=True)
    runs['seq'] = runs.groupby('workflow_id').cumcount()
    return runs


def add_labels(runs):
    """Mark eligible runs (previous run in the workflow passed) and the onset label y on them."""
    prev = runs.groupby('workflow_id')['fail'].shift()
    runs['prev_fail'] = prev
    runs['eligible'] = prev.eq(False)           # NaN (first run of a workflow) is not eligible
    runs['y'] = np.where(runs['eligible'], runs['fail'].astype(int), -1)  # -1 = not asked
    prev_sha = runs.groupby('workflow_id')['head_sha'].shift()
    runs['same_commit'] = runs['head_sha'].eq(prev_sha)
    return runs


def build(path=DATA_PATH):
    """Full pipeline: raw file -> ordered pass/fail runs with labels. Returns (raw, runs)."""
    raw = load_raw(path)
    return raw, add_labels(order_runs(pass_fail_runs(raw)))


def eligible_set(runs):
    return runs[runs['eligible']].copy()


def streak_lengths(runs):
    """Length of every failing streak (consecutive failures within a workflow)."""
    starts = runs['fail'] & ~runs['prev_fail'].eq(True)
    streak_id = starts.cumsum().where(runs['fail'])
    return runs.loc[runs['fail']].groupby(streak_id[runs['fail']]).size()


def summary(raw, runs):
    elig = eligible_set(runs)
    onsets = elig[elig['y'] == 1]
    lengths = streak_lengths(runs)
    after_fail = runs['prev_fail'].eq(True)
    rate = lambda m: float(elig.loc[m, 'y'].mean())
    # timing facts that Phase 3 must respect: is the previous outcome known when this run starts?
    prev_updated = runs.groupby('workflow_id')['updated_at'].shift()
    prev_started = runs.groupby('workflow_id')['run_started_at'].shift()
    return {
        'rows': int(len(raw)),
        'columns': int(raw.shape[1]),
        'runs_with_workflow': int(raw['workflow_id'].notna().sum()),
        'pass_fail_runs': int(len(runs)),
        'failed_runs': int(runs['fail'].sum()),
        'workflows': int(runs['workflow_id'].nunique()),
        'repositories': int(runs['repo'].nunique()),
        'eligible_runs': int(len(elig)),
        'onsets': int(len(onsets)),
        'prevalence': float(elig['y'].mean()),
        'failing_streaks': int(len(lengths)),
        'single_run_streak_share': float((lengths == 1).mean()),
        'p_fail_after_fail': float(runs.loc[after_fail, 'fail'].mean()),
        'onset_rate_push': rate(elig['event'].eq('push')),
        'onset_rate_pull_request': rate(elig['event'].eq('pull_request')),
        'onset_rate_schedule': rate(elig['event'].eq('schedule')),
        'same_commit_onset_share': float(onsets['same_commit'].mean()),
        'eligible_prev_started_later': int((elig.index.to_series().map(prev_started) > elig['run_started_at']).sum()),
        'eligible_prev_unfinished_at_start': int((elig.index.to_series().map(prev_updated) > elig['run_started_at']).sum()),
        'first_run': str(runs['created_at'].min()),
        'last_run': str(runs['created_at'].max()),
    }


def integrity(s):
    """Return the Deliverable 1 figures that the rebuilt data does not reproduce (empty dict = all match)."""
    return {k: (s[k], v) for k, v in EXPECTED.items() if s[k] != v}


if __name__ == '__main__':
    raw, runs = build()
    s = summary(raw, runs)
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / 'phase2_summary.json').write_text(json.dumps(s, indent=2))
    for k, v in s.items():
        print(f'{k:36s} {v:.4f}' if isinstance(v, float) else f'{k:36s} {v}')
    bad = integrity(s)
    print('integrity:', 'all Deliverable 1 counts reproduced' if not bad else f'MISMATCH {bad}')

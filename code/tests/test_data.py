"""Phase 2 tests: ordering, eligibility and the onset label."""
import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config import DATA_PATH  # noqa: E402
from data import add_labels, build, integrity, order_runs, pass_fail_runs, summary  # noqa: E402


def make_raw(rows):
    """rows: (workflow_id, created minute, run_number, conclusion[, started minute]) -> a raw-like frame."""
    t0 = pd.Timestamp('2026-01-01', tz='UTC')
    recs = []
    for i, r in enumerate(rows):
        wf, created, num, concl = r[:4]
        started = r[4] if len(r) > 4 else created
        recs.append({'run_id': i, 'repo': 'r/' + str(wf), 'workflow_id': wf, 'head_sha': f'sha{i}',
                     'conclusion': concl, 'event': 'push', 'head_branch': 'main', 'run_number': num,
                     'run_attempt': 1, 'created_at': t0 + pd.Timedelta(minutes=created),
                     'run_started_at': t0 + pd.Timedelta(minutes=started),
                     'updated_at': t0 + pd.Timedelta(minutes=started + 1),
                     'additions': 1, 'deletions': 1, 'total_churn': 2, 'files_modified': 1, 'msg_len': 10,
                     'is_merge': 0, 'num_parents': 1, 'time_since_last_commit': 60})
    return pd.DataFrame(recs)


def labelled(rows):
    return add_labels(order_runs(pass_fail_runs(make_raw(rows))))


def test_worked_example_from_deliverable_2():
    out = ['success', 'success', 'failure', 'failure', 'success', 'success']
    runs = labelled([(1, i, i + 1, c) for i, c in enumerate(out)])
    assert runs['eligible'].tolist() == [False, True, True, False, False, True]
    assert runs['y'].tolist() == [-1, 0, 1, -1, -1, 0]


def test_skipped_and_cancelled_runs_are_removed_before_the_predecessor_is_found():
    runs = labelled([(1, 0, 1, 'success'), (1, 1, 2, 'skipped'), (1, 2, 3, 'cancelled'), (1, 3, 4, 'failure')])
    assert len(runs) == 2
    assert runs['y'].tolist() == [-1, 1]


def test_workflows_do_not_share_predecessors():
    runs = labelled([(1, 0, 1, 'failure'), (2, 1, 1, 'success'), (1, 2, 2, 'failure'), (2, 3, 2, 'failure')])
    wf2 = runs[runs['workflow_id'] == 2]
    assert wf2['y'].tolist() == [-1, 1]          # the failure in workflow 1 does not make workflow 2 ineligible
    wf1 = runs[runs['workflow_id'] == 1]
    assert wf1['eligible'].tolist() == [False, False]


def test_run_number_breaks_ties_in_creation_time():
    runs = labelled([(1, 5, 2, 'failure'), (1, 5, 1, 'success')])
    assert runs['run_number'].tolist() == [1, 2]
    assert runs['y'].tolist() == [-1, 1]


def test_rerun_keeps_its_place_by_creation_time():
    # run 1 is created first but re-run later, so it starts after run 2; creation time still puts it first
    runs = labelled([(1, 0, 1, 'success', 30), (1, 10, 2, 'failure', 10)])
    assert runs['run_number'].tolist() == [1, 2]
    assert runs['y'].tolist() == [-1, 1]


@pytest.mark.skipif(not DATA_PATH.exists(), reason='dataset not available')
def test_full_data_reproduces_deliverable_1():
    raw, runs = build()
    s = summary(raw, runs)
    assert integrity(s) == {}
    assert round(s['p_fail_after_fail'], 3) == 0.561
    assert round(s['single_run_streak_share'], 2) == 0.68
    assert round(s['same_commit_onset_share'], 2) == 0.14
    assert runs.groupby('workflow_id')['created_at'].apply(lambda t: t.is_monotonic_increasing).all()

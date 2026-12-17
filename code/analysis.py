"""Error analysis of the final model: where it works, which first failures it misses, and which features it relies on.

1. Slices. Average precision and recall at the model's threshold inside groups of runs: trigger type, same commit,
   cold start (finished earlier runs of the workflow), earlier failures, unfinished predecessor, project size.
   Scores are the out-of-fold scores from experiments.py, so every run is scored by a model that never saw its project.
2. Caught against missed onsets: how the first failures that the model flagged differ from the ones it missed.
3. Permutation importance. In every outer fold the final network is retrained with that fold's settings and seeds
   (the scores must match experiments.py), then each feature, and each group as a block, is shuffled inside the
   test fold. The drop in average precision is that feature's importance. Three shuffles per feature and fold.

Run after experiments.py: .venv/bin/python analysis.py   (writes results/error_analysis.json and results/figures/error_analysis.png)
"""
import json
import time

import numpy as np
import pandas as pd

from config import RESULTS, SEED
from evaluation import average_precision
from experiments import MODELS, SEEDS, log
from features import A_COLS, B_COLS, C_COLS
from models import MLP
from splits import protocol_b

REPEATS = 3
LABELS = {'log_additions': 'additions', 'log_deletions': 'deletions', 'log_churn': 'churn', 'log_files': 'files changed',
          'log_churn_per_file': 'churn per file', 'log_msg_len': 'message length', 'is_merge': 'merge flag',
          'log_time_since_last_commit': 'time since last commit', 'same_commit': 'same commit as previous run',
          'main_branch': 'main branch', 'fail_rate_5': 'failure rate, last 5 runs', 'fail_rate_10': 'failure rate, last 10 runs',
          'fail_rate_20': 'failure rate, last 20 runs', 'fail_ewma': 'failure EWMA', 'log_runs_since_fail': 'runs since last failure',
          'log_hours_since_fail': 'hours since last failure', 'never_failed': 'never failed',
          'log_hours_since_prev_run': 'hours since previous run', 'prev_finished': 'previous run finished',
          'log_finished_runs': 'earlier finished runs', 'repo_prior_onset_rate': "project's earlier first-failure rate",
          'log_repo_prior_eligible': "project's earlier eligible runs"}
label = lambda c: LABELS.get(c, c.replace('event_', 'event: ').replace('_', ' '))
FINAL = 'M6'


def slices(d):
    """Named boolean masks over the eligible runs."""
    runs_before = np.expm1(d['log_finished_runs'].to_numpy())
    size = d.groupby('repo')['y'].transform('size').to_numpy()
    ev = d['event'].to_numpy()
    return {
        'trigger': {'push': ev == 'push', 'pull_request': ev == 'pull_request', 'schedule': ev == 'schedule',
                    'other': ~np.isin(ev, ['push', 'pull_request', 'schedule'])},
        'other triggers by event': {e: ev == e for e in ('workflow_run', 'dynamic', 'status', 'issue_comment', 'issues')}
                                   | {'remaining events': ~np.isin(ev, ['push', 'pull_request', 'schedule', 'workflow_run', 'dynamic',
                                                                         'status', 'issue_comment', 'issues'])},
        'commit': {'same commit as previous run': d['same_commit'].to_numpy() == 1, 'new commit': d['same_commit'].to_numpy() == 0},
        'earlier finished runs': {'under 20': runs_before < 20, '20 to 99': (runs_before >= 20) & (runs_before < 100),
                                  '100 to 499': (runs_before >= 100) & (runs_before < 500), '500 or more': runs_before >= 500},
        'earlier failures': {'workflow never failed before': d['never_failed'].to_numpy() == 1,
                             'workflow failed before': d['never_failed'].to_numpy() == 0},
        'previous run': {'finished at creation': d['prev_finished'].to_numpy() == 1, 'not finished at creation': d['prev_finished'].to_numpy() == 0},
        'project size (eligible runs)': {'under 2,000': size < 2000, '2,000 to 6,000': (size >= 2000) & (size <= 6000), 'over 6,000': size > 6000},
    }


def slice_table(d, y, oof):
    out = {}
    for dim, masks in slices(d).items():
        out[dim] = {}
        for name, m in masks.items():
            on = int(y[m].sum())
            row = {'runs': int(m.sum()), 'onsets': on, 'prevalence': float(y[m].mean()) if m.any() else 0.0,
                   'projects': int(d.loc[m, 'repo'].nunique())}
            if on:
                f = oof[f'flag_{FINAL}'][m]
                row.update({f'ap_{n}': average_precision(y[m], oof[f'score_{n}'][m]) for n in (FINAL, 'M5', 'M7', 'M1')})
                row['lift_' + FINAL] = row['ap_' + FINAL] / row['prevalence']
                row.update({'flagged': int(f.sum()), 'caught': int((f & (y[m] == 1)).sum()),
                            'recall': float((f & (y[m] == 1)).sum() / on), 'precision': float((f & (y[m] == 1)).sum() / max(f.sum(), 1))})
            out[dim][name] = row
    return out


def profile(d, m):
    """History and trigger profile of the runs selected by mask m."""
    return {
        'onsets': int(m.sum()),
        'share_never_failed_before': float(d['never_failed'].to_numpy()[m].mean()),
        'share_same_commit': float(d['same_commit'].to_numpy()[m].mean()),
        'share_previous_unfinished': float((d['prev_finished'].to_numpy()[m] == 0).mean()),
        'share_push': float((d['event'].to_numpy()[m] == 'push').mean()),
        'share_pull_request': float((d['event'].to_numpy()[m] == 'pull_request').mean()),
        'share_schedule': float((d['event'].to_numpy()[m] == 'schedule').mean()),
        'median_fail_rate_20': float(np.median(d['fail_rate_20'].to_numpy()[m])),
        'median_runs_since_fail': float(np.median(np.expm1(d['log_runs_since_fail'].to_numpy()[m]))),
        'median_earlier_finished_runs': float(np.median(np.expm1(d['log_finished_runs'].to_numpy()[m]))),
        'median_repo_prior_onset_rate': float(np.median(d['repo_prior_onset_rate'].to_numpy()[m])),
        'median_log_churn': float(np.median(d['log_churn'].to_numpy()[m])),
    }


def caught_vs_missed(d, y, flag):
    """Profile of the onsets the model flagged against the ones it missed."""
    on = y == 1
    return {'caught': profile(d, on & flag), 'missed': profile(d, on & ~flag)}


def permutation_importance(d, y, repo, folds, rows, oof_scores):
    cols = A_COLS + B_COLS + C_COLS
    assert MODELS[FINAL][1] == cols
    X = d[cols].to_numpy(dtype=float)
    blocks = {**{c: [i] for i, c in enumerate(cols)},
              'group A (change)': [cols.index(c) for c in A_COLS], 'group B (trigger)': [cols.index(c) for c in B_COLS],
              'group C (history)': [cols.index(c) for c in C_COLS]}
    drops = {b: [] for b in blocks}
    gap = 0.0
    rng = np.random.default_rng(SEED)
    for k, (tr, te) in enumerate(folds):
        p = {key: tuple(v) if isinstance(v, list) else v for key, v in rows[k][FINAL]['params'].items()}
        nets = [MLP(hidden=p['hidden'], lam=p['lam'], epochs=p['epochs'], seed=s).fit(X[tr], y[tr]) for s in SEEDS]
        score = lambda Z: np.mean([m.predict_proba(Z) for m in nets], axis=0)
        base_s = score(X[te])
        gap = max(gap, float(np.max(np.abs(base_s - oof_scores[te]))))
        base = average_precision(y[te], base_s)
        for b, idx in blocks.items():
            vals = []
            for _ in range(REPEATS):
                Z = X[te].copy()
                Z[:, idx] = Z[rng.permutation(len(te))][:, idx]          # one shuffle for the whole block keeps its rows intact
                vals.append(base - average_precision(y[te], score(Z)))
            drops[b].append(float(np.mean(vals)))
        log(f'fold {k + 1}: importance done')
    imp = {b: {'mean_ap_drop': float(np.mean(v)), 'sd_over_folds': float(np.std(v)), 'per_fold': v} for b, v in drops.items()}
    return dict(sorted(imp.items(), key=lambda kv: -kv[1]['mean_ap_drop'])), gap


def plot(imp, table, path, top=12):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    feats = [(b, v) for b, v in imp.items() if not b.startswith('group')][:top][::-1]
    groups = [(b, v) for b, v in imp.items() if b.startswith('group')][::-1]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 5.2), gridspec_kw={'width_ratios': [1, 1.1]})
    names = [b for b, _ in groups] + [label(b) for b, _ in feats]
    vals = [v['mean_ap_drop'] for _, v in groups] + [v['mean_ap_drop'] for _, v in feats]
    errs = [v['sd_over_folds'] for _, v in groups] + [v['sd_over_folds'] for _, v in feats]
    colors = ['#FF5A1F'] * len(groups) + ['#1F6BFF'] * len(feats)
    pos = np.r_[np.arange(len(groups)), np.arange(len(feats)) + len(groups) + 0.6]
    a1.barh(pos, vals, xerr=errs, color=colors, height=0.7, error_kw={'linewidth': 0.8, 'color': '#555555'})
    a1.set_yticks(pos, names, fontsize=9.5), a1.set_xlabel('Drop in average precision when shuffled', fontsize=10.5)
    a1.tick_params(axis='x', labelsize=9.5)
    a1.set_title('(a) Permutation importance, M6', loc='left', fontsize=12)
    rowsl = [(f'{dim}: {n}', r) for dim, masks in table.items() if dim != 'other triggers by event'
             for n, r in masks.items() if r['onsets'] >= 20][::-1]
    a2.barh(np.arange(len(rowsl)), [r['lift_' + FINAL] for _, r in rowsl], color='#1F6BFF', height=0.7)
    a2.axvline(1, color='#9A9A9A', linestyle='--', linewidth=1)
    a2.set_yticks(np.arange(len(rowsl)), [f'{n} ({r["onsets"]})' for n, r in rowsl], fontsize=8.5)
    a2.tick_params(axis='x', labelsize=9.5)
    a2.set_xlabel('Lift (AP / prevalence)', fontsize=10.5), a2.set_title('(b) Lift by slice, M6 (onsets)', loc='left', fontsize=12)
    for ax in (a1, a2):
        for side in ('top', 'right'):
            ax.spines[side].set_visible(False)
        ax.grid(True, axis='x', color='#E6E6E6', linewidth=0.6), ax.set_axisbelow(True)
    fig.tight_layout(), fig.savefig(path, dpi=200), plt.close(fig)


if __name__ == '__main__':
    t0 = time.time()
    allf = pd.read_pickle(RESULTS / 'features.pkl')
    d = allf[allf['eligible']].reset_index(drop=True)
    y, repo = d['y'].to_numpy(), d['repo'].to_numpy()
    oof = dict(np.load(RESULTS / 'cv_oof.npz'))
    cv = json.loads((RESULTS / 'cv_results.json').read_text())
    folds = protocol_b(repo)
    assert all((oof['fold'][te] == k + 1).all() for k, (_, te) in enumerate(folds)), 'folds differ from experiments.py'
    table = slice_table(d, y, oof)
    imp, gap = permutation_importance(d, y, repo, folds, cv['folds'], oof[f'score_{FINAL}'])
    same = d['same_commit'].to_numpy() == 1
    res = {'model': FINAL, 'slices': table, 'caught_vs_missed': caught_vs_missed(d, y, oof[f'flag_{FINAL}']),
           'onsets_same_vs_new_commit': {'same commit': profile(d, (y == 1) & same), 'new commit': profile(d, (y == 1) & ~same)},
           'onset_events_same_vs_new_commit': {'same commit': d.loc[(y == 1) & same, 'event'].value_counts().to_dict(),
                                               'new commit': d.loc[(y == 1) & ~same, 'event'].value_counts().to_dict()},
           'remaining_events': d.loc[~d['event'].isin(['push', 'pull_request', 'schedule', 'workflow_run', 'dynamic', 'status',
                                                        'issue_comment', 'issues']), 'event'].value_counts().to_dict(),
           'permutation_importance': imp, 'repeats': REPEATS, 'retrained_scores_max_gap_to_experiments': gap}
    (RESULTS / 'error_analysis.json').write_text(json.dumps(res, indent=2))
    plot(imp, table, RESULTS / 'figures' / 'error_analysis.png')
    log(f'done in {time.time() - t0:.0f}s (retrained scores differ from experiments.py by at most {gap:.2e})')

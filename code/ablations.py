"""Phase 7: the six ablations from Deliverable 2, all on the Protocol A split.

Each variant changes one thing about M5 (logistic regression on groups A, B and C). Lambda is tuned
the same way as in Phase 6 (forward-chaining cross-validation, Newton for the search, gradient
descent for the final fit), and every variant is scored on the same test runs.

1. Feature groups, added one at a time, with and without the prior repository onset rate
2. History window: failure rate over the last 5, 10 or 20 runs only
3. Class weighting on and off
4. The two threshold rules (highest F1, flag 5% of runs), read from Phase 6
5. Minimum history: only runs with at least 0, 5 or 10 earlier finished runs in the workflow
6. Same-commit subgroup against changed-commit runs (the M5 scores from Phase 6, no refitting)

Run: .venv/bin/python ablations.py   (writes results/phase7_ablations.json and results/figures/phase7_ablations.png)
"""
import json
import time

import numpy as np
import pandas as pd

from config import RESULTS
from evaluation import average_precision, bootstrap_ci
from experiments import final_lr, log, tune_lambda
from features import A_COLS, B_COLS, C_COLS
from splits import protocol_a

REPO_PRIOR = ['repo_prior_onset_rate', 'log_repo_prior_eligible']
WINDOW_COLS = ['fail_rate_5', 'fail_rate_10', 'fail_rate_20']


def score_variant(d, cols, dev, test, folds, weighted=True):
    X, y, repo = d[cols].to_numpy(), d['y'].to_numpy(), d['repo'].to_numpy()
    lam, _, _, _ = tune_lambda(X, y, folds, weighted=weighted)
    model, info = final_lr(X, y, dev, lam, weighted=weighted)
    s = model.predict_proba(X[test])
    ap, prev = average_precision(y[test], s), float(y[test].mean())
    return {'features': len(cols), 'lambda': lam, 'test_runs': int(len(test)), 'onsets': int(y[test].sum()),
            'prevalence': prev, 'ap': ap, 'ap_over_prevalence': ap / prev,
            'ap_ci_by_repository': bootstrap_ci(y[test], s, average_precision, groups=repo[test]),
            'gd_converged': info['gd_converged'], 'beta_gap_vs_newton': info['beta_gap_vs_newton']}


def restrict(idx, keep):
    return idx[keep[idx]]


def run(d):
    dev, test, folds = protocol_a(d['created_at'])
    out = {}
    c_wo_windows = [c for c in C_COLS if c not in WINDOW_COLS]
    variants = {
        '1 groups: A only': A_COLS,
        '1 groups: A+B': A_COLS + B_COLS,
        '1 groups: A+B+C (M5)': A_COLS + B_COLS + C_COLS,
        '1 groups: A+B+C without repository prior': A_COLS + B_COLS + [c for c in C_COLS if c not in REPO_PRIOR],
        '1 groups: C only': C_COLS,
        '2 window: none': A_COLS + B_COLS + c_wo_windows,
        '2 window: last 5 runs': A_COLS + B_COLS + c_wo_windows + ['fail_rate_5'],
        '2 window: last 10 runs': A_COLS + B_COLS + c_wo_windows + ['fail_rate_10'],
        '2 window: last 20 runs': A_COLS + B_COLS + c_wo_windows + ['fail_rate_20'],
    }
    full = A_COLS + B_COLS + C_COLS
    for name, cols in variants.items():
        out[name] = score_variant(d, cols, dev, test, folds)
        log(f"{name}: AP {out[name]['ap']:.3f}")
    out['3 weighting: off'] = score_variant(d, full, dev, test, folds, weighted=False)
    log(f"3 weighting off: AP {out['3 weighting: off']['ap']:.3f}")

    finished = np.expm1(d['log_finished_runs'].to_numpy()).round()
    for k in (0, 5, 10):
        keep = finished >= k
        f = [(restrict(tr, keep), restrict(va, keep)) for tr, va in folds]
        name = f'5 minimum history: {k} earlier runs'
        out[name] = score_variant(d, full, restrict(dev, keep), restrict(test, keep), f)
        log(f"{name}: AP {out[name]['ap']:.3f} on {out[name]['test_runs']} runs")

    a = json.loads((RESULTS / 'phase6_protocol_a.json').read_text())['models']['M5']
    out['4 threshold rules (Phase 6, M5)'] = {k: a[k] for k in ('threshold_max_f1', 'threshold_budget_5pct')}
    h5 = json.loads((RESULTS / 'phase6_protocol_a.json').read_text())['hypotheses']['H5_same_commit_onsets']
    out['6 same-commit subgroup (Phase 6, M5)'] = h5
    return out


def plot(out, path):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    rows = [(k, v) for k, v in out.items() if 'ap' in v and 'ap_ci_by_repository' in v]
    names = [k.split(' ', 1)[1] for k, _ in rows][::-1]   # drop the ablation number, keep its name
    ap = np.array([v['ap'] for _, v in rows])[::-1]
    lo = np.array([v['ap_ci_by_repository'][0] for _, v in rows])[::-1]
    hi = np.array([v['ap_ci_by_repository'][1] for _, v in rows])[::-1]
    prev = np.array([v['prevalence'] for _, v in rows])[::-1]
    group = [k.split(' ')[0] for k, _ in rows][::-1]
    colors = {'1': '#1F6BFF', '2': '#00A888', '3': '#D28E05', '5': '#6A4CE2'}
    fig, ax = plt.subplots(figsize=(7.2, 0.42 * len(rows) + 1.2))
    pos = np.arange(len(rows))
    ax.barh(pos, ap, color=[colors[g] for g in group], height=0.6)
    ax.errorbar(ap, pos, xerr=[ap - lo, hi - ap], fmt='none', ecolor='#111111', elinewidth=1, capsize=3)
    ax.scatter(prev, pos, marker='|', s=160, color='#FF5A1F', zorder=3, label='random guessing')
    ax.set_yticks(pos, names, fontsize=8)
    ax.set_xlabel('Test average precision (95% interval by repository)')
    ax.set_title('Ablations on the Protocol A test set', loc='left')
    for side in ('top', 'right'):
        ax.spines[side].set_visible(False)
    ax.grid(True, axis='x', color='#E6E6E6', linewidth=0.6), ax.set_axisbelow(True), ax.legend(frameon=False, fontsize=8)
    fig.tight_layout(), fig.savefig(path, dpi=200), plt.close(fig)


if __name__ == '__main__':
    t0 = time.time()
    allf = pd.read_pickle(RESULTS / 'features.pkl')
    d = allf[allf['eligible']].reset_index(drop=True)
    out = run(d)
    (RESULTS / 'phase7_ablations.json').write_text(json.dumps(out, indent=2, default=float))
    plot(out, RESULTS / 'figures' / 'phase7_ablations.png')
    log(f'done in {time.time() - t0:.0f}s')

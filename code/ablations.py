"""The ablations from Deliverable 2, on the final model, all under grouped 5-fold cross-validation over all runs.

Each variant changes one thing about the final model (read from results/cv_results.json, with its most often
chosen settings) and is scored by the same grouped cross-validation, so every run is tested once.

1. Feature groups, added one at a time, with and without the prior repository onset rate
2. History window: failure rate over the last 5, 10 or 20 runs only
3. Class weighting on and off
4. The threshold rule (highest F1), read from the cross-validation results
5. Minimum history: only runs with at least 0, 5 or 10 earlier finished runs in the workflow
6. Same-commit subgroup against changed-commit runs, read from the cross-validation results

Run: .venv/bin/python ablations.py   (writes results/ablations.json and results/figures/ablations.png)
"""
import json
import time

import numpy as np
import pandas as pd

from config import RESULTS, SEED
from evaluation import average_precision, bootstrap_ci
from experiments import MODELS, SEEDS, fit_predict, log
from features import A_COLS, B_COLS, C_COLS
from splits import protocol_b

REPO_PRIOR = ['repo_prior_onset_rate', 'log_repo_prior_eligible']
WINDOW_COLS = ['fail_rate_5', 'fail_rate_10', 'fail_rate_20']


def score_variant(d, kind, params, cols, keep=None, weighted=True):
    """Grouped 5-fold cross-validation of one variant; `keep` restricts the runs used for training and testing."""
    keep = np.ones(len(d), bool) if keep is None else keep
    X, y, repo = d[cols].to_numpy(dtype=float), d['y'].to_numpy(), d['repo'].to_numpy()
    s, aps, prevs = np.full(len(y), np.nan), [], []
    for tr, te in protocol_b(repo):
        tr, te = tr[keep[tr]], te[keep[te]]
        s[te] = fit_predict(kind, params, X[tr], y[tr], X[te], SEEDS if kind == 'mlp' else (SEED,), weighted)[0]
        aps.append(average_precision(y[te], s[te])), prevs.append(y[te].mean())
    k = keep
    return {'features': len(cols), 'runs': int(k.sum()), 'onsets': int(y[k].sum()), 'prevalence': float(y[k].mean()),
            'mean_ap': float(np.mean(aps)), 'mean_ap_over_prevalence': float(np.mean(np.array(aps) / np.array(prevs))),
            'pooled_ap': average_precision(y[k], s[k]), 'pooled_ap_ci_by_repository': bootstrap_ci(y[k], s[k], average_precision, groups=repo[k])}


def run(d, cv):
    final = cv['final_model']
    kind, full = MODELS[final]
    params = cv['final_settings']
    c_wo_windows = [c for c in C_COLS if c not in WINDOW_COLS]
    variants = {
        '1 groups: A only': A_COLS,
        '1 groups: A+B': A_COLS + B_COLS,
        '1 groups: A+B+C (final)': full,
        '1 groups: A+B+C without repository prior': A_COLS + B_COLS + [c for c in C_COLS if c not in REPO_PRIOR],
        '1 groups: C only': C_COLS,
        '2 window: none': A_COLS + B_COLS + c_wo_windows,
        '2 window: last 5 runs': A_COLS + B_COLS + c_wo_windows + ['fail_rate_5'],
        '2 window: last 10 runs': A_COLS + B_COLS + c_wo_windows + ['fail_rate_10'],
        '2 window: last 20 runs': A_COLS + B_COLS + c_wo_windows + ['fail_rate_20'],
    }
    out = {'final_model': final, 'settings': params}
    for name, cols in variants.items():
        out[name] = score_variant(d, kind, params, cols)
        log(f"{name}: mean AP {out[name]['mean_ap']:.3f}")
    out['3 weighting: off'] = score_variant(d, kind, params, full, weighted=False)
    log(f"3 weighting off: mean AP {out['3 weighting: off']['mean_ap']:.3f}")
    finished = np.expm1(d['log_finished_runs'].to_numpy()).round()
    for k in (0, 5, 10):
        name = f'5 minimum history: {k} earlier runs'
        out[name] = score_variant(d, kind, params, full, keep=finished >= k)
        log(f"{name}: mean AP {out[name]['mean_ap']:.3f} on {out[name]['runs']} runs")
    out['4 threshold rule (highest F1, cross-validation)'] = cv['summary'][final]['at_threshold']
    out['6 same-commit subgroup (cross-validation)'] = cv['hypotheses']['H5_same_commit_onsets']
    return out


def plot(out, path):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    rows = [(k, v) for k, v in out.items() if isinstance(v, dict) and 'pooled_ap_ci_by_repository' in v]
    names = [k.split(' ', 1)[1] for k, _ in rows][::-1]   # drop the ablation number, keep its name
    ap = np.array([v['pooled_ap'] for _, v in rows])[::-1]
    lo = np.array([v['pooled_ap_ci_by_repository'][0] for _, v in rows])[::-1]
    hi = np.array([v['pooled_ap_ci_by_repository'][1] for _, v in rows])[::-1]
    prev = np.array([v['prevalence'] for _, v in rows])[::-1]
    group = [k.split(' ')[0] for k, _ in rows][::-1]
    colors = {'1': '#1F6BFF', '2': '#00A888', '3': '#D28E05', '5': '#6A4CE2'}
    fig, ax = plt.subplots(figsize=(7.2, 0.42 * len(rows) + 1.2))
    pos = np.arange(len(rows))
    ax.barh(pos, ap, color=[colors[g] for g in group], height=0.6)
    ax.errorbar(ap, pos, xerr=[ap - lo, hi - ap], fmt='none', ecolor='#111111', elinewidth=1, capsize=3)
    ax.scatter(prev, pos, marker='|', s=160, color='#FF5A1F', zorder=3, label='random guessing')
    ax.set_yticks(pos, names, fontsize=10.5)
    ax.tick_params(axis='x', labelsize=10)
    ax.set_xlabel('Pooled average precision (95% interval by project)', fontsize=11)
    ax.set_title(f"Ablations of {out['final_model']}, grouped cross-validation", loc='left', fontsize=12)
    for side in ('top', 'right'):
        ax.spines[side].set_visible(False)
    ax.grid(True, axis='x', color='#E6E6E6', linewidth=0.6), ax.set_axisbelow(True), ax.legend(frameon=False, fontsize=10)
    fig.tight_layout(), fig.savefig(path, dpi=200), plt.close(fig)


if __name__ == '__main__':
    t0 = time.time()
    allf = pd.read_pickle(RESULTS / 'features.pkl')
    d = allf[allf['eligible']].reset_index(drop=True)
    cv = json.loads((RESULTS / 'cv_results.json').read_text())
    out = run(d, cv)
    (RESULTS / 'ablations.json').write_text(json.dumps(out, indent=2, default=float))
    plot(out, RESULTS / 'figures' / 'ablations.png')
    log(f'done in {time.time() - t0:.0f}s')

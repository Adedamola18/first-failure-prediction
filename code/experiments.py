"""Phase 6: cross-validation, the final tests, and hypotheses H1 to H5.

Tuning. Lambda is chosen from 1e-4 to 1e2 (7 values) by mean validation average precision.
  Protocol A uses 5-fold forward-chaining cross-validation on the first 85% of runs by time.
  Protocol B uses 5-fold cross-validation grouped by repository, inside each outer training set.
  The search fits each candidate with Newton-Raphson, which reaches the same beta as gradient
  descent (checked in Phase 5) in about 9 steps instead of thousands. Every final model is then
  trained with full-batch gradient descent, the main method, and compared with Newton again.
Thresholds. Chosen on the pooled out-of-fold validation scores, never on test data:
  the threshold with the highest F1, and the threshold that flags 5% of runs.
Test. Protocol A's final 15% is scored once. Protocol B scores each held-out group of repositories.

Run: .venv/bin/python experiments.py   (writes results/phase6_*.json and results/figures/phase6_*.png)
"""
import json
import time

import numpy as np
import pandas as pd

from config import RESULTS, SEED
from evaluation import (average_precision, bootstrap_ci, evaluate, holm, paired_wilcoxon, per_repo_ap,
                        plot_calibration, plot_per_repo, plot_pr_curves, threshold_for_budget, threshold_max_f1)
from features import A_COLS, B_COLS, C_COLS
from models import LogisticRegressionGD, always_pass, persistence, prevalence_random, random_forest
from splits import protocol_a, protocol_b, protocol_b_inner

GRID = np.logspace(-4, 2, 7)
MIN_ONSETS_PER_REPO = 5
LR_MODELS = {'M3': A_COLS + B_COLS, 'M5': A_COLS + B_COLS + C_COLS}
ALL = A_COLS + B_COLS + C_COLS


def log(msg):
    print(time.strftime('%H:%M:%S'), msg, flush=True)


def tune_lambda(X, y, folds, weighted=True):
    """Mean validation AP for each lambda; returns the best lambda, the table, and its out-of-fold scores."""
    table, oof = {}, {}
    for lam in GRID:
        aps, parts = [], []
        for tr, va in folds:
            m = LogisticRegressionGD(lam=lam, weighted=weighted).fit_newton(X[tr], y[tr])
            s = m.predict_proba(X[va])
            aps.append(average_precision(y[va], s))
            parts.append((va, s))
        table[float(lam)] = float(np.mean(aps))
        oof[float(lam)] = parts
    best = max(table, key=table.get)
    idx = np.concatenate([va for va, _ in oof[best]])
    return best, table, idx, np.concatenate([s for _, s in oof[best]])


def thresholds(y_oof, s_oof):
    return {'max_f1': threshold_max_f1(y_oof, s_oof), 'budget_5pct': threshold_for_budget(s_oof, 0.05)}


def final_lr(X, y, train, lam, weighted=True):
    """Gradient descent at the chosen lambda, plus the Newton comparison."""
    gd = LogisticRegressionGD(lam=lam, weighted=weighted).fit(X[train], y[train])
    nr = LogisticRegressionGD(lam=lam, weighted=weighted).fit_newton(X[train], y[train])
    gap = float(np.linalg.norm(gd.beta_ - nr.beta_) / np.linalg.norm(nr.beta_))
    return gd, {'lambda': lam, 'gd_steps': gd.n_iter_, 'gd_converged': gd.converged_, 'beta_gap_vs_newton': gap}


def rf_oof(X, y, folds):
    idx, scores = [], []
    for tr, va in folds:
        rf = random_forest().fit(X[tr], y[tr])
        idx.append(va)
        scores.append(rf.predict_proba(X[va])[:, 1])
    return np.concatenate(idx), np.concatenate(scores)


# ---------------------------------------------------------------- Protocol A
def run_protocol_a(d):
    y, repo = d['y'].to_numpy(), d['repo'].to_numpy()
    dev, test, folds = protocol_a(d['created_at'])
    scores, info, thr = {}, {}, {}
    for name, cols in LR_MODELS.items():
        X = d[cols].to_numpy()
        lam, table, oi, os_ = tune_lambda(X, y, folds)
        log(f'A {name}: best lambda {lam:g}')
        model, fit_info = final_lr(X, y, dev, lam)
        scores[name] = model.predict_proba(X[test])
        info[name] = {**fit_info, 'cv_mean_ap_by_lambda': table}
        thr[name] = thresholds(y[oi], os_)
    X = d[ALL].to_numpy()
    oi, os_ = rf_oof(X, y, folds)
    thr['M4'] = thresholds(y[oi], os_)
    scores['M4'] = random_forest().fit(X[dev], y[dev]).predict_proba(X[test])[:, 1]
    log('A M4 done')
    ft = d.iloc[test]
    scores['M0'] = always_pass(len(test))
    scores['M1'] = persistence(ft)
    scores['M2'] = prevalence_random(len(test))

    yt, rt = y[test], repo[test]
    results = {}
    for name in ['M0', 'M1', 'M2', 'M3', 'M4', 'M5']:
        r = evaluate(yt, scores[name])
        r['ap_ci_by_repository'] = bootstrap_ci(yt, scores[name], average_precision, groups=rt)
        for rule, t in thr.get(name, {}).items():
            from evaluation import at_threshold
            r[f'threshold_{rule}'] = {'threshold': t, **at_threshold(yt, scores[name], t)}
        results[name] = r

    per_repo = {n: per_repo_ap(yt, scores[n], rt, MIN_ONSETS_PER_REPO) for n in scores}
    tests = {f'M5_vs_{b}': paired_wilcoxon(per_repo['M5'], per_repo[b]) for b in ['M0', 'M1', 'M2', 'M3', 'M4']}
    adj = holm([t['p'] for t in tests.values()])
    for (k, t), a in zip(tests.items(), adj):
        t['p_holm'] = a
    from scipy.stats import wilcoxon
    pair = pd.concat([per_repo['M5'], per_repo['M4']], axis=1).dropna()
    tests['M5_vs_M4_two_sided'] = {'repos': int(len(pair)), 'M4_wins': int((pair.iloc[:, 1] > pair.iloc[:, 0]).sum()),
                                   'p': float(wilcoxon(pair.iloc[:, 0], pair.iloc[:, 1], alternative='two-sided').pvalue)}

    same = ft['same_commit'].to_numpy() == 1
    m5, m3 = results['M5'], results['M3']
    hyp = {
        'H2_onsets_predictable': {'ap': m5['ap'], 'twice_prevalence': 2 * m5['prevalence'],
                                  'ci_by_repository': m5['ap_ci_by_repository'], 'prevalence': m5['prevalence'],
                                  'supported': bool(m5['ap'] > 2 * m5['prevalence'] and m5['ap_ci_by_repository'][0] > m5['prevalence'])},
        'H3_history_adds_signal': {'ap_M3': m3['ap'], 'ap_M5': m5['ap'], 'relative_gain': m5['ap'] / m3['ap'] - 1,
                                   'wilcoxon_p_holm': tests['M5_vs_M3']['p_holm'],
                                   'supported': bool(m5['ap'] / m3['ap'] - 1 >= 0.20)},
        'H5_same_commit_onsets': {'runs': int(same.sum()), 'onsets': int(yt[same].sum()), 'prevalence': float(yt[same].mean()),
                                  'ap': average_precision(yt[same], scores['M5'][same]),
                                  'ci': bootstrap_ci(yt[same], scores['M5'][same], average_precision)},
    }
    h5 = hyp['H5_same_commit_onsets']
    h5['supported'] = bool(h5['ci'][0] <= h5['prevalence'])

    figs = RESULTS / 'figures'
    figs.mkdir(parents=True, exist_ok=True)
    plot_pr_curves({'M5 logistic regression, A+B+C': (yt, scores['M5']), 'M4 random forest, A+B+C': (yt, scores['M4']),
                    'M3 logistic regression, A+B': (yt, scores['M3']), 'M1 persistence': (yt, scores['M1'])},
                   figs / 'phase6_protocol_a_pr.png', title='Protocol A test set (final 15% of runs by time)')
    plot_calibration(yt, scores['M5'], figs / 'phase6_protocol_a_calibration_M5.png', title='M5 calibration, Protocol A test')
    plot_per_repo(per_repo['M5'], pd.Series(yt).groupby(rt).mean(), figs / 'phase6_protocol_a_per_repo_M5.png',
                  title=f'M5 average precision by repository (at least {MIN_ONSETS_PER_REPO} test onsets)')
    return {'models': results, 'fits': info, 'per_repo_tests': tests, 'hypotheses': hyp,
            'per_repo_ap': {k: v.to_dict() for k, v in per_repo.items()}}, scores


# ---------------------------------------------------------------- Protocol B
def run_protocol_b(d):
    y, repo = d['y'].to_numpy(), d['repo'].to_numpy()
    folds = []
    for k, (train, test) in enumerate(protocol_b(repo)):
        inner = protocol_b_inner(train, repo)
        row = {'fold': k, 'test_repos': sorted(set(repo[test])), 'test_runs': int(len(test)),
               'onsets': int(y[test].sum()), 'prevalence': float(y[test].mean())}
        for name, cols in LR_MODELS.items():
            X = d[cols].to_numpy()
            lam, _, _, _ = tune_lambda(X, y, inner)
            model, fit_info = final_lr(X, y, train, lam)
            row[name] = {'ap': average_precision(y[test], model.predict_proba(X[test])), **fit_info}
        X = d[ALL].to_numpy()
        row['M4'] = {'ap': average_precision(y[test], random_forest().fit(X[train], y[train]).predict_proba(X[test])[:, 1])}
        row['M1'] = {'ap': average_precision(y[test], persistence(d.iloc[test]))}
        folds.append(row)
        log(f"B fold {k}: M5 AP {row['M5']['ap']:.3f}, prevalence {row['prevalence']:.3f}")
    summary = {n: {'mean_ap': float(np.mean([f[n]['ap'] for f in folds])),
                   'mean_ap_over_prevalence': float(np.mean([f[n]['ap'] / f['prevalence'] for f in folds]))}
               for n in ['M1', 'M3', 'M4', 'M5']}
    return {'folds': folds, 'summary': summary}


def plot_protocol_b(res, path):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    f = res['folds']
    x = np.arange(len(f))
    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    for i, (n, c) in enumerate([('M3', '#9A9A9A'), ('M4', '#FF5A1F'), ('M5', '#1F6BFF')]):
        ax.bar(x + (i - 1) * 0.26, [r[n]['ap'] for r in f], width=0.24, color=c, label=n)
    ax.scatter(x, [r['prevalence'] for r in f], marker='_', s=400, color='#111111', label='random guessing', zorder=3)
    ax.set_xticks(x, [f'fold {r["fold"] + 1}' for r in f]), ax.set_ylabel('Average precision')
    ax.set_title('Protocol B: whole repositories held out', loc='left')
    for side in ('top', 'right'):
        ax.spines[side].set_visible(False)
    ax.grid(True, axis='y', color='#E6E6E6', linewidth=0.6), ax.set_axisbelow(True), ax.legend(frameon=False, fontsize=8)
    fig.tight_layout(), fig.savefig(path, dpi=200), plt.close(fig)


# ---------------------------------------------------------------- H1: the every-run task
def run_h1(all_runs):
    """Predict every pass/fail run (not only onsets). Persistence repeats the previous outcome in sequence."""
    d = all_runs[all_runs['prev_fail'].notna()].reset_index(drop=True)
    y = d['fail'].astype(int).to_numpy()
    dev, test, _ = protocol_a(d['created_at'])
    X = d[ALL].to_numpy()
    model = LogisticRegressionGD(lam=1e-3, weighted=False).fit(X[dev], y[dev])   # unweighted: aims at accuracy
    learned = model.predict_proba(X[test]) >= 0.5
    persist = d['prev_fail'].to_numpy()[test].astype(bool)
    yt = y[test].astype(bool)
    onset = (~d['prev_fail'].to_numpy()[test].astype(bool)) & yt
    acc_p, acc_l = float((persist == yt).mean()), float((learned == yt).mean())
    return {'test_runs': int(len(test)), 'persistence_accuracy': acc_p, 'learned_accuracy': acc_l,
            'always_pass_accuracy': float((~yt).mean()), 'gain_points': 100 * (acc_l - acc_p),
            'test_onsets': int(onset.sum()), 'onsets_caught_by_persistence': int((persist & onset).sum()),
            'onsets_caught_by_learned_model': int((learned & onset).sum()), 'gd_steps': model.n_iter_,
            'supported': bool(100 * (acc_l - acc_p) < 2 and (persist & onset).sum() == 0)}


if __name__ == '__main__':
    t0 = time.time()
    allf = pd.read_pickle(RESULTS / 'features.pkl')
    d = allf[allf['eligible']].reset_index(drop=True)
    log('Protocol A')
    res_a, _ = run_protocol_a(d)
    (RESULTS / 'phase6_protocol_a.json').write_text(json.dumps(res_a, indent=2, default=float))
    log('Protocol B')
    res_b = run_protocol_b(d)
    a5 = res_a['models']['M5']['ap']
    res_b['H4_drop_on_unseen_repositories'] = {'ap_protocol_a': a5, 'mean_ap_protocol_b': res_b['summary']['M5']['mean_ap'],
                                              'relative_drop': 1 - res_b['summary']['M5']['mean_ap'] / a5}
    res_b['H4_drop_on_unseen_repositories']['supported'] = bool(res_b['H4_drop_on_unseen_repositories']['relative_drop'] >= 0.25)
    (RESULTS / 'phase6_protocol_b.json').write_text(json.dumps(res_b, indent=2, default=float))
    plot_protocol_b(res_b, RESULTS / 'figures' / 'phase6_protocol_b.png')
    log('H1')
    res_h1 = run_h1(allf)
    (RESULTS / 'phase6_h1.json').write_text(json.dumps(res_h1, indent=2))
    log(f'done in {time.time() - t0:.0f}s')

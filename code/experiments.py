"""Cross-validation of every model over all eligible runs, the final-model choice, and hypotheses H1 to H5.

Protocol. 5-fold cross-validation grouped by repository over all eligible runs. Every run is tested once,
  by a model that never saw its repository. There is no hold-out set at any stage.
Tuning. Inside each outer fold, a 3-fold cross-validation grouped by repository on that fold's training
  repositories picks each model's settings by mean average precision. The alarm threshold is the one with
  the highest F1 on the pooled inner validation scores of the chosen settings.
Main model. M6, the neural network (the author's choice). M4, M5 and M6 are within 0.005 in mean average precision,
  and M6 overfits the least. Project by project, XGBoost is slightly ahead (two-sided test, recorded below).
Time checks (H4). The final model under 5 forward-chaining folds inside each project (the H4 reference: later
  runs of known projects), and under 5 forward-chaining folds over the whole timeline.
Baseline M7. Logistic regression, the first version's main model, tuned the same way (its original lambda grid).
Calibration. Platt scaling fitted on each fold's inner validation scores, applied to the outer fold.
Seed stability. The final network retrained with 5 seeds in every fold, each seed scored on its own.

Run: .venv/bin/python experiments.py   (writes results/cv_results.json and results/figures/cv_*.png)
"""
import json
import time
from collections import Counter

import numpy as np
import pandas as pd

from config import RESULTS, SEED
from evaluation import (average_precision, bootstrap_ci, brier, expected_calibration_error, fit_platt, holm,
                        paired_wilcoxon, per_repo_ap, plot_calibration, plot_per_repo, plot_pr_curves, precision_at_budget,
                        threshold_max_f1)
from features import A_COLS, B_COLS, C_COLS
from models import MLP, LogisticRegressionGD, always_pass, class_weights, gradient_check, persistence, prevalence_random, random_forest, xgboost
from splits import protocol_b, protocol_b_inner, time_folds, within_project_time_folds

ALL = A_COLS + B_COLS + C_COLS
MODELS = {'M3': ('mlp', A_COLS + B_COLS), 'M4': ('rf', ALL), 'M5': ('xgb', ALL), 'M6': ('mlp', ALL), 'M7': ('lr', ALL)}
NAMES = {'M0': 'always pass', 'M1': 'copy the last result', 'M2': 'random guess', 'M3': 'neural network, no history',
         'M4': 'random forest', 'M5': 'XGBoost', 'M6': 'neural network', 'M7': 'logistic regression'}
EPOCHS = (2, 5, 10, 20)                    # the network's epoch count is tuned from these checkpoints
GRIDS = {'mlp': [{'hidden': h, 'lam': lam} for h in [(32, 16), (64, 32)] for lam in (1e-3, 1e-2, 5e-2, 1e-1, 5e-1)],
         'rf': [{'min_samples_leaf': m} for m in (5, 20, 50)],
         'xgb': [{'max_depth': dd, 'n_estimators': n} for dd in (3, 6) for n in (200, 400)],
         'lr': [{'lam': lam} for lam in (1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0)]}   # original grid: logspace(-4, 2, 7)
INNER_FOLDS = 3
SEEDS = (SEED, SEED + 1, SEED + 2)         # the final network averages three training runs
EXTRA_SEEDS = (SEED + 3, SEED + 4)         # with SEEDS, five single-seed networks for the seed-stability check
MIN_ONSETS_PER_REPO = 5
FINAL = 'M6'                               # the main model


def log(msg):
    print(time.strftime('%H:%M:%S'), msg, flush=True)


def fit_predict(kind, params, Xtr, ytr, Xte, seeds=(SEED,), weighted=True, per_seed=None):
    """Train one model on (Xtr, ytr) and score Xte; also return its scores on Xtr (for the overfitting check).

    For the network, per_seed (a list) collects each seed's own test scores before they are averaged.
    """
    if kind == 'mlp':
        ms = [MLP(hidden=tuple(params['hidden']), lam=params['lam'], epochs=params['epochs'], seed=s, weighted=weighted).fit(Xtr, ytr) for s in seeds]
        te = [m.predict_proba(Xte) for m in ms]
        if per_seed is not None:
            per_seed.extend(te)
        return np.mean(te, axis=0), np.mean([m.predict_proba(Xtr) for m in ms], axis=0)
    if kind == 'lr':
        m = LogisticRegressionGD(lam=params['lam'], weighted=weighted).fit(Xtr, ytr)
        return m.predict_proba(Xte), m.predict_proba(Xtr)
    m = random_forest(**params) if kind == 'rf' else xgboost(**params)
    if kind == 'rf' and not weighted:
        m.set_params(class_weight=None)
    m.fit(Xtr, ytr, sample_weight=class_weights(ytr) if kind == 'xgb' and weighted else None)
    return m.predict_proba(Xte)[:, 1], m.predict_proba(Xtr)[:, 1]


def tune(kind, X, y, inner):
    """Mean inner validation AP for every candidate; returns the best settings and their pooled validation scores."""
    cands, scores = [], []
    for params in GRIDS[kind]:
        parts = {e: [] for e in EPOCHS} if kind == 'mlp' else {None: []}
        for tr, va in inner:
            if kind == 'mlp':
                m = MLP(hidden=params['hidden'], lam=params['lam'], epochs=max(EPOCHS)).fit(X[tr], y[tr], X_val=X[va], checkpoints=EPOCHS)
                for e in EPOCHS:
                    parts[e].append((va, m.val_scores_[e]))
            else:
                parts[None].append((va, fit_predict(kind, params, X[tr], y[tr], X[va])[0]))
        for e, p in parts.items():
            cands.append({**params, 'epochs': e} if kind == 'mlp' else params)
            scores.append((np.mean([average_precision(y[va], s) for va, s in p]), p))
    best = int(np.argmax([s for s, _ in scores]))
    idx = np.concatenate([va for va, _ in scores[best][1]])
    return cands[best], float(scores[best][0]), idx, np.concatenate([s for _, s in scores[best][1]])


def run_cv(d):
    y, repo = d['y'].to_numpy(), d['repo'].to_numpy()
    folds = protocol_b(repo)
    oof = {n: np.zeros(len(y)) for n in MODELS}
    cal = {n: np.zeros(len(y)) for n in MODELS}          # Platt-scaled out-of-fold scores
    flags = {n: np.zeros(len(y), bool) for n in MODELS}
    seed_oof = np.zeros((len(SEEDS) + len(EXTRA_SEEDS), len(y)))
    seed_flags = np.zeros(seed_oof.shape, bool)
    oof.update({'M0': always_pass(len(y)), 'M1': persistence(d), 'M2': prevalence_random(len(y))})
    rows = []
    for k, (train, test) in enumerate(folds):
        inner = protocol_b_inner(train, repo, n_folds=INNER_FOLDS)
        row = {'fold': k + 1, 'test_repos': sorted(set(repo[test])), 'test_runs': int(len(test)),
               'onsets': int(y[test].sum()), 'prevalence': float(y[test].mean())}
        for n in ('M0', 'M1', 'M2'):
            row[n] = {'ap': average_precision(y[test], oof[n][test])}
        for n, (kind, cols) in MODELS.items():
            X = d[cols].to_numpy(dtype=float)
            params, inner_ap, vidx, vs = tune(kind, X, y, inner)
            thr = threshold_max_f1(y[vidx], vs)
            per_seed = [] if n == FINAL else None
            s_te, s_tr = fit_predict(kind, params, X[train], y[train], X[test], SEEDS if kind == 'mlp' else (SEED,), per_seed=per_seed)
            oof[n][test], flags[n][test] = s_te, s_te >= thr
            cal[n][test] = fit_platt(y[vidx], vs)(s_te)
            row[n] = {'ap': average_precision(y[test], s_te), 'train_ap': average_precision(y[train], s_tr),
                      'inner_cv_ap': inner_ap, 'params': params, 'threshold': thr,
                      'ap_after_platt': average_precision(y[test], cal[n][test])}
            if n == FINAL:
                fit_predict(kind, params, X[train], y[train], X[test], EXTRA_SEEDS, per_seed=per_seed)
                for i, s in enumerate(per_seed):
                    seed_oof[i, test], seed_flags[i, test] = s, s >= thr
            log(f"fold {k + 1} {n}: AP {row[n]['ap']:.3f} (train {row[n]['train_ap']:.3f}) {params}")
        rows.append(row)
    return folds, rows, oof, cal, flags, seed_oof, seed_flags


def precision_of_flags(y, f):
    return float(y[f > 0].mean()) if (f > 0).any() else 0.0


def recall_of_flags(y, f):
    return float((f[y == 1] > 0).mean())


def flag_stats(y, f, repo):
    """Precision and recall of a set of alarms, with 95% bootstrap intervals that resample whole repositories."""
    tp = int((f & (y == 1)).sum())
    p, r = tp / max(int(f.sum()), 1), tp / int(y.sum())
    return {'flagged': int(f.sum()), 'caught': tp, 'precision': p, 'recall': r, 'f1': 2 * p * r / max(p + r, 1e-12),
            'precision_ci_by_repository': bootstrap_ci(y, f.astype(float), precision_of_flags, groups=repo),
            'recall_ci_by_repository': bootstrap_ci(y, f.astype(float), recall_of_flags, groups=repo)}


def calibration(y, rows, oof, cal, n):
    """Brier score and expected calibration error of the raw and the Platt-scaled scores; ranking must not change."""
    return {'brier_raw': brier(y, oof[n]), 'brier_platt': brier(y, cal[n]),
            'ece_raw': expected_calibration_error(y, oof[n]), 'ece_platt': expected_calibration_error(y, cal[n]),
            'brier_always_prevalence': brier(y, np.full(len(y), y.mean())),
            'pooled_ap_raw': average_precision(y, oof[n]), 'pooled_ap_platt': average_precision(y, cal[n]),
            'largest_fold_ap_change': float(max(abs(r[n]['ap_after_platt'] - r[n]['ap']) for r in rows))}


def seed_stability(y, folds, seed_oof, seed_flags):
    """Each single-seed network on its own: spread of AP, precision and recall over the five seeds."""
    per = []
    for s, f in zip(seed_oof, seed_flags):
        tp = int((f & (y == 1)).sum())
        per.append({'mean_fold_ap': float(np.mean([average_precision(y[te], s[te]) for _, te in folds])),
                    'pooled_ap': average_precision(y, s), 'precision': tp / max(int(f.sum()), 1), 'recall': tp / int(y.sum()),
                    'flagged': int(f.sum())})
    keys = per[0].keys()
    return {'seeds': [SEED + i for i in range(len(per))], 'per_seed': per,
            'mean': {k: float(np.mean([p[k] for p in per])) for k in keys},
            'sd': {k: float(np.std([p[k] for p in per], ddof=1)) for k in keys},
            'range': {k: [float(min(p[k] for p in per)), float(max(p[k] for p in per))] for k in keys}}


def alarm_load(d, y, oof, flags, n):
    """How many alarms a team would see: at the top 1% and 5% of runs by score, and at the model's own threshold."""
    t, repo = pd.to_datetime(d['created_at']), d['repo'].to_numpy()
    weeks = (t.max() - t.min()) / pd.Timedelta(days=7)
    span = t.groupby(repo).agg(lambda x: max((x.max() - x.min()) / pd.Timedelta(days=7), 1.0))
    order = np.argsort(-oof[n], kind='mergesort')
    out = {'weeks_in_data': float(weeks)}
    budget = lambda frac: np.isin(np.arange(len(y)), order[:round(frac * len(y))])
    for name, f in [('top1', budget(0.01)), ('top5', budget(0.05)), ('threshold', flags[n])]:
        per_repo_week = pd.Series(f).groupby(repo).sum() / span
        tp = int((f & (y == 1)).sum())
        out[name] = {'flagged': int(f.sum()), 'caught': tp, 'precision': tp / max(int(f.sum()), 1), 'recall': tp / int(y.sum()),
                     'alarms_per_week_all_projects': float(f.sum() / weeks),
                     'alarms_per_project_week_median': float(per_repo_week.median()),
                     'alarms_per_project_week_max': float(per_repo_week.max()), 'busiest_project': str(per_repo_week.idxmax())}
    return out


def summarise(d, rows, oof, flags):
    y, repo = d['y'].to_numpy(), d['repo'].to_numpy()
    out = {}
    for n in ['M0', 'M1', 'M2', *MODELS]:
        aps = [r[n]['ap'] for r in rows]
        s = {'name': NAMES[n], 'mean_ap': float(np.mean(aps)), 'sd_ap': float(np.std(aps)),
             'mean_ap_over_prevalence': float(np.mean([r[n]['ap'] / r['prevalence'] for r in rows])),
             'pooled_ap': average_precision(y, oof[n]), 'pooled_ap_ci_by_repository': bootstrap_ci(y, oof[n], average_precision, groups=repo),
             'precision_top1': precision_at_budget(y, oof[n], 0.01), 'precision_top5': precision_at_budget(y, oof[n], 0.05)}
        if n in MODELS:
            s['at_threshold'] = flag_stats(y, flags[n], repo)
            s['mean_train_ap'] = float(np.mean([r[n]['train_ap'] for r in rows]))
        out[n] = s
    return out


def run_h1(all_runs, kind, params):
    """H1 on the every-run task: the main model predicts every pass/fail run, grouped 5-fold by repository, unweighted (aims at accuracy)."""
    d = all_runs[all_runs['prev_fail'].notna()].reset_index(drop=True)
    y, repo = d['fail'].astype(int).to_numpy(), d['repo'].to_numpy()
    X = d[ALL].to_numpy(dtype=float)
    learned = np.zeros(len(y), bool)
    for tr, te in protocol_b(repo):
        learned[te] = fit_predict(kind, params, X[tr], y[tr], X[te], weighted=False)[0] >= 0.5
    persist, yt = d['prev_fail'].to_numpy().astype(bool), y.astype(bool)
    onset = ~persist & yt
    acc_p, acc_l = float((persist == yt).mean()), float((learned == yt).mean())
    return {'runs': int(len(y)), 'model': f'{kind}, unweighted', 'persistence_accuracy': acc_p, 'learned_accuracy': acc_l,
            'always_pass_accuracy': float((~yt).mean()), 'gain_points': 100 * (acc_l - acc_p), 'onsets': int(onset.sum()),
            'onsets_caught_by_persistence': int((persist & onset).sum()), 'onsets_caught_by_learned_model': int((learned & onset).sum()),
            'supported': bool(100 * (acc_l - acc_p) < 2 and (persist & onset).sum() == 0)}


def run_time_check(d, kind, cols, params, folds):
    """The final model under forward-chaining folds: does it work on later runs?"""
    y, X = d['y'].to_numpy(), d[cols].to_numpy(dtype=float)
    rows = []
    for k, (tr, te) in enumerate(folds):
        s, _ = fit_predict(kind, params, X[tr], y[tr], X[te], SEEDS if kind == 'mlp' else (SEED,))
        rows.append({'fold': k + 1, 'train_runs': int(len(tr)), 'test_runs': int(len(te)), 'prevalence': float(y[te].mean()),
                     'ap': average_precision(y[te], s)})
    return {'folds': rows, 'mean_ap': float(np.mean([r['ap'] for r in rows])),
            'mean_ap_over_prevalence': float(np.mean([r['ap'] / r['prevalence'] for r in rows]))}


SHUFFLES = 5


def run_shuffled(d, folds, kind, cols, params):
    """Leakage check with the final model: permute the training labels in every fold, five times; AP should fall to about the prevalence.

    One shuffle is one random draw: a network trained on noise is a random function of the features, and if it happens
    to rise with the failure-history features it can rank some projects' onsets well. The mean over shuffles is the result.
    """
    y, X = d['y'].to_numpy(), d[cols].to_numpy(dtype=float)
    rng, pooled, fold_mean = np.random.default_rng(SEED), [], []
    for _ in range(SHUFFLES):
        s = np.zeros(len(y))
        for tr, te in folds:
            s[te] = fit_predict(kind, params, X[tr], rng.permutation(y[tr]), X[te])[0]
        pooled.append(average_precision(y, s))
        fold_mean.append(float(np.mean([average_precision(y[te], s[te]) for _, te in folds])))
    return {'prevalence': float(y.mean()), 'shuffles': SHUFFLES, 'pooled_ap_shuffled_labels': float(np.mean(pooled)),
            'pooled_ap_each_shuffle': pooled, 'mean_fold_ap_each_shuffle': fold_mean, 'mean_fold_ap_shuffled_labels': float(np.mean(fold_mean))}


def two_sided_tests(per_repo, model, others):
    """Two-sided Wilcoxon test per repository: is there any difference, in either direction? Holm-corrected."""
    from scipy.stats import wilcoxon
    out = {}
    for b in others:
        both = pd.concat([per_repo[model].rename('m'), per_repo[b].rename('b')], axis=1).dropna()
        diff = both['m'] - both['b']
        out[f'{model}_vs_{b}'] = {'repos': int(len(both)), f'{model}_wins': int((diff > 0).sum()), 'median_diff': float(diff.median()),
                                  'p': float(wilcoxon(both['m'], both['b']).pvalue)}
    for t, a in zip(out.values(), holm([t['p'] for t in out.values()])):
        t['p_holm'] = a
    return out


def plot_folds(rows, names, path):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    x, w = np.arange(len(rows)), 0.8 / len(names)
    colors = ['#9A9A9A', '#D28E05', '#FF5A1F', '#00A888', '#1F6BFF']
    fig, ax = plt.subplots(figsize=(6.4, 4.0))
    for i, n in enumerate(names):
        ax.bar(x + (i - (len(names) - 1) / 2) * w, [r[n]['ap'] for r in rows], width=w * 0.92, color=colors[i], label=f'{n} {NAMES[n]}')
    ax.scatter(x, [r['prevalence'] for r in rows], marker='_', s=400, color='#111111', label='random guessing', zorder=3)
    ax.set_xticks(x, [f'fold {r["fold"]}' for r in rows], fontsize=11), ax.set_ylabel('Average precision', fontsize=12)
    ax.tick_params(axis='y', labelsize=11)
    ax.set_title('Grouped 5-fold cross-validation: whole repositories held out', loc='left', fontsize=12)
    for side in ('top', 'right'):
        ax.spines[side].set_visible(False)
    ax.grid(True, axis='y', color='#E6E6E6', linewidth=0.6), ax.set_axisbelow(True), ax.legend(frameon=False, fontsize=9)
    fig.tight_layout(), fig.savefig(path, dpi=200), plt.close(fig)


if __name__ == '__main__':
    t0 = time.time()
    allf = pd.read_pickle(RESULTS / 'features.pkl')
    d = allf[allf['eligible']].reset_index(drop=True)
    y, repo = d['y'].to_numpy(), d['repo'].to_numpy()
    log(f'grouped 5-fold cross-validation over {len(y):,} runs ({int(y.sum()):,} onsets)')
    folds, rows, oof, cal, flags, seed_oof, seed_flags = run_cv(d)
    summary = summarise(d, rows, oof, flags)
    extra = {'calibration': {n: calibration(y, rows, oof, cal, n) for n in MODELS},
             'seed_stability_' + FINAL: seed_stability(y, folds, seed_oof, seed_flags),
             'alarm_load': {n: alarm_load(d, y, oof, flags, n) for n in MODELS}}
    fold = np.zeros(len(y), int)
    for k, (_, te) in enumerate(folds):
        fold[te] = k + 1
    np.savez_compressed(RESULTS / 'cv_oof.npz', fold=fold, **{f'score_{n}': oof[n] for n in oof},  # read by analysis.py
                        **{f'flag_{n}': flags[n] for n in flags}, **{f'platt_{n}': cal[n] for n in cal})

    final = FINAL
    cv_best = max(('M4', 'M5', 'M6'), key=lambda n: summary[n]['mean_ap'])
    kind, cols = MODELS[final]
    common = Counter(json.dumps(r[final]['params'], sort_keys=True) for r in rows).most_common(1)[0][0]
    final_params = {k: tuple(v) if isinstance(v, list) else v for k, v in json.loads(common).items()}
    log(f'main model {final} ({NAMES[final]}), most chosen settings {final_params}; best CV score: {cv_best}')

    per_repo = {n: per_repo_ap(y, oof[n], repo, MIN_ONSETS_PER_REPO) for n in oof}
    tests = {f'{final}_vs_{b}': paired_wilcoxon(per_repo[final], per_repo[b]) for b in ['M0', 'M1', 'M2', 'M3', 'M4', 'M5', 'M6'] if b != final}
    for t, a in zip(tests.values(), holm([t['p'] for t in tests.values()])):
        t['p_holm'] = a
    tests['H3_M6_vs_M3'] = paired_wilcoxon(per_repo['M6'], per_repo['M3'])
    tests['two_sided_vs_comparison_models'] = two_sided_tests(per_repo, final, ['M4', 'M5', 'M7'])

    fs, same = summary[final], d['same_commit'].to_numpy() == 1
    log('H1, time check, shuffled-label check')
    hyp = {'H1_accuracy_from_copying': run_h1(allf, kind, final_params),
           'H2_onsets_predictable': {'model': final, 'pooled_ap': fs['pooled_ap'], 'prevalence': float(y.mean()),
                                     'ci_by_repository': fs['pooled_ap_ci_by_repository'],
                                     'supported': bool(fs['pooled_ap'] > 2 * y.mean() and fs['pooled_ap_ci_by_repository'][0] > y.mean())},
           'H3_history_adds_signal': {'mean_ap_M3': summary['M3']['mean_ap'], 'mean_ap_M6': summary['M6']['mean_ap'],
                                      'relative_gain': summary['M6']['mean_ap'] / summary['M3']['mean_ap'] - 1, 'wilcoxon_p': tests['H3_M6_vs_M3']['p'],
                                      'supported': bool(summary['M6']['mean_ap'] / summary['M3']['mean_ap'] - 1 >= 0.20)},
           'H5_same_commit_onsets': {'runs': int(same.sum()), 'onsets': int(y[same].sum()), 'prevalence': float(y[same].mean()),
                                     'ap': average_precision(y[same], oof[final][same]),
                                     'ci': bootstrap_ci(y[same], oof[final][same], average_precision)}}
    hyp['H5_same_commit_onsets']['supported'] = bool(hyp['H5_same_commit_onsets']['ci'][0] <= hyp['H5_same_commit_onsets']['prevalence'])
    time_check = run_time_check(d, kind, cols, final_params, time_folds(d['created_at']))
    time_within = run_time_check(d, kind, cols, final_params, within_project_time_folds(d['created_at'], repo))
    drop = 1 - fs['mean_ap_over_prevalence'] / time_within['mean_ap_over_prevalence']
    hyp['H4_worse_on_unseen_projects'] = {'lift_unseen_projects': fs['mean_ap_over_prevalence'],
                                          'lift_later_runs_within_projects': time_within['mean_ap_over_prevalence'],
                                          'lift_global_time_folds': time_check['mean_ap_over_prevalence'], 'relative_drop': drop,
                                          'relative_drop_vs_global_time_folds': 1 - fs['mean_ap_over_prevalence'] / time_check['mean_ap_over_prevalence'],
                                          'supported': bool(drop >= 0.25)}
    checks = {'gradient_check_worst_relative_gap': gradient_check(MLP(hidden=(32, 16), lam=1e-3), d[ALL].to_numpy(dtype=float)[:2000], y[:2000]),
              'shuffled_labels': run_shuffled(d, folds, kind, cols, final_params)}

    res = {'protocol': 'grouped 5-fold cross-validation by repository over all eligible runs; inner 3-fold grouped tuning',
           'runs': int(len(y)), 'onsets': int(y.sum()), 'final_model': final, 'final_settings': final_params, 'cv_best_model': cv_best,
           'summary': summary, **extra, 'folds': rows, 'per_repo_tests': tests, 'hypotheses': hyp, 'time_check': time_check, 'time_check_within_projects': time_within, 'checks': checks,
           'per_repo_ap': {k: v.to_dict() for k, v in per_repo.items()}}
    (RESULTS / 'cv_results.json').write_text(json.dumps(res, indent=2, default=float))

    figs = RESULTS / 'figures'
    figs.mkdir(parents=True, exist_ok=True)
    plot_folds(rows, ['M3', 'M7', 'M4', 'M5', 'M6'], figs / 'cv_folds.png')
    plot_pr_curves({f'{n} {NAMES[n]}': (y, oof[n]) for n in ['M6', 'M5', 'M4', 'M7', 'M3', 'M1']}, figs / 'cv_pr.png',
                   title='Precision-recall, all runs, grouped cross-validation')
    plot_calibration(y, oof[final], figs / f'cv_calibration_{final}.png', title=f'{final} calibration, grouped cross-validation')
    plot_calibration(y, cal[final], figs / f'cv_calibration_{final}_platt.png', title=f'{final} after Platt scaling')
    plot_per_repo(per_repo[final], pd.Series(y).groupby(repo).mean(), figs / f'cv_per_repo_{final}.png',
                  title=f'{final} average precision by repository (at least {MIN_ONSETS_PER_REPO} onsets)')
    log(f'done in {time.time() - t0:.0f}s')
